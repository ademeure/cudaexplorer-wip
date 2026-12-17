#!/usr/bin/env python3
"""Error budget checker: pass/fail against per-op/dtype/mode precision targets, for CI.

Absolute mode (default) bounds each op's RMS error vs f64; --relative bounds the fused
kernel's RMS error to Nx the unfused one at the same dtype, isolating fusion error from
dtype precision.

    python scripts/error_budget.py [--op rmsnorm] [--strict] [--csv-dir results/]
                                   [--relative] [--device cpu]
"""
import argparse
import math
import os
import sys

import torch

# kernelbox resolves through the KernelBox environment (uv sync in studio/kernelbox).
from kernelbox.error import compute_errors, error_summary, safe_cast, DTYPE_MAP, write_csv

# Compound-op table shared with sweep_precision / sweep_backward.
from _compound_ops import OPS


# Budgets: (op, dtype, direction) -> max RMS error, from sweep data plus a safety margin.

BUDGETS = {
    # Forward vs f64: f32 ~1e-7, bf16 ~4e-3, f16 ~1e-3.
    ('rmsnorm', 'f32', 'fwd'):          2e-7,
    ('rmsnorm', 'bf16', 'fwd'):         5e-3,
    ('rmsnorm', 'f16', 'fwd'):          2e-3,
    ('gelu_rmsnorm', 'f32', 'fwd'):     2e-7,
    ('gelu_rmsnorm', 'bf16', 'fwd'):    5e-3,
    ('gelu_rmsnorm', 'f16', 'fwd'):     2e-3,
    ('layernorm', 'f32', 'fwd'):        2e-7,
    ('layernorm', 'bf16', 'fwd'):       5e-3,
    ('layernorm', 'f16', 'fwd'):        2e-3,
    ('softmax', 'f32', 'fwd'):          2e-7,
    ('softmax', 'bf16', 'fwd'):         5e-3,
    ('softmax', 'f16', 'fwd'):          2e-3,
    ('gelu', 'f32', 'fwd'):             2e-7,
    ('gelu', 'bf16', 'fwd'):            8e-3,  # gelu has higher bf16 error (erf)
    ('gelu', 'f16', 'fwd'):             2e-3,
    # Backward gradients are 2-10x noisier, especially normalization.
    ('rmsnorm', 'f32', 'bwd'):          1e-6,
    ('rmsnorm', 'bf16', 'bwd'):         5e-2,
    ('gelu_rmsnorm', 'f32', 'bwd'):     1e-6,
    ('gelu_rmsnorm', 'bf16', 'bwd'):    5e-2,
    ('layernorm', 'f32', 'bwd'):        5e-7,
    ('layernorm', 'bf16', 'bwd'):       1e-2,
    ('softmax', 'f32', 'bwd'):          5e-7,
    ('softmax', 'bf16', 'bwd'):         1e-2,
    ('gelu', 'f32', 'bwd'):             5e-7,
    ('gelu', 'bf16', 'bwd'):            1e-2,
    ('attention', 'f32', 'fwd'):        5e-7,
    ('attention', 'bf16', 'fwd'):       8e-3,
    ('attention', 'f16', 'fwd'):        3e-3,
    ('attention', 'f32', 'bwd'):        2e-6,
    ('attention', 'bf16', 'bwd'):       5e-2,
    ('mlp', 'f32', 'fwd'):             5e-7,
    ('mlp', 'bf16', 'fwd'):            8e-3,
    ('mlp', 'f16', 'fwd'):             3e-3,
    ('mlp', 'f32', 'bwd'):             2e-6,
    ('mlp', 'bf16', 'bwd'):            5e-2,
    ('residual_ln', 'f32', 'fwd'):     2e-7,
    ('residual_ln', 'bf16', 'fwd'):    5e-3,
    ('residual_ln', 'f16', 'fwd'):     2e-3,
    ('residual_ln', 'f32', 'bwd'):     1e-6,
    ('residual_ln', 'bf16', 'bwd'):    5e-2,
    ('cross_entropy', 'f32', 'fwd'):   2e-7,
    ('cross_entropy', 'bf16', 'fwd'):  5e-3,
    ('cross_entropy', 'f16', 'fwd'):   2e-3,
    ('cross_entropy', 'f32', 'bwd'):   5e-7,
    ('cross_entropy', 'bf16', 'bwd'):  1e-2,
    ('adamw_step', 'f32', 'fwd'):      2e-7,
    ('adamw_step', 'bf16', 'fwd'):     5e-3,
    ('adamw_step', 'f16', 'fwd'):      2e-3,
}

# Strict mode: 2x tighter
STRICT_FACTOR = 0.5

# Relative budgets: max fused_rms / unfused_rms at
# the same dtype, isolating fusion-introduced error.
RELATIVE_BUDGETS = {
    ('gelu_rmsnorm', 'bf16', 'fwd'):    1.5,   # fused <= 1.5x unfused
    ('silu_rmsnorm', 'bf16', 'fwd'):    1.5,
    ('gelu_layernorm', 'bf16', 'fwd'):  1.5,
    ('gelu_rmsnorm', 'f16', 'fwd'):     1.5,
    ('silu_rmsnorm', 'f16', 'fwd'):     1.5,
    ('gelu_layernorm', 'f16', 'fwd'):   1.5,
    ('gelu_rmsnorm', 'f32', 'fwd'):     1.2,   # f32 should be very close
    ('silu_rmsnorm', 'f32', 'fwd'):     1.2,
    ('gelu_layernorm', 'f32', 'fwd'):   1.2,
    # Backward is noisier: allow 2x.
    ('gelu_rmsnorm', 'bf16', 'bwd'):    2.0,
    ('silu_rmsnorm', 'bf16', 'bwd'):    2.0,
    ('gelu_layernorm', 'bf16', 'bwd'):  2.0,
}


def _to_ref(t):
    """Cast a single input to f64 reference dtype, leaving int tensors and scalars alone."""
    if isinstance(t, torch.Tensor) and t.is_floating_point():
        return t.double()
    return t

def _to_test(t, dt):
    """Cast a single input to test dtype, leaving int tensors and scalars alone."""
    if isinstance(t, torch.Tensor) and t.is_floating_point():
        return safe_cast(t, dt)
    return t

def _to_test_grad(t, dt):
    """Cast to test dtype and enable grad, leaving int tensors and scalars alone."""
    if isinstance(t, torch.Tensor) and t.is_floating_point():
        return safe_cast(t, dt).detach().requires_grad_(True)
    return t

# Unfused writes each op's output in the working dtype; fused upcasts intermediates to f32.

from sweep_fusion import (
    _unfused_gelu_rmsnorm, _fused_gelu_rmsnorm,
    _unfused_silu_rmsnorm, _fused_silu_rmsnorm,
    _unfused_gelu_layernorm, _fused_gelu_layernorm,
)

FUSION_OPS = {
    'gelu_rmsnorm': {
        'fused': _fused_gelu_rmsnorm,
        'unfused': _unfused_gelu_rmsnorm,
        'make': lambda B,D,s,device='cuda': (
            torch.randn(B,D,device=device)*s,
            torch.ones(D,device=device)),
    },
    'silu_rmsnorm': {
        'fused': _fused_silu_rmsnorm,
        'unfused': _unfused_silu_rmsnorm,
        'make': lambda B,D,s,device='cuda': (
            torch.randn(B,D,device=device)*s,
            torch.ones(D,device=device)),
    },
    'gelu_layernorm': {
        'fused': _fused_gelu_layernorm,
        'unfused': _unfused_gelu_layernorm,
        'make': lambda B,D,s,device='cuda': (
            torch.randn(B,D,device=device)*s,
            torch.ones(D,device=device),
            torch.zeros(D,device=device)),
    },
}


def check_budget(op_name, dtype_name, direction, strict=False,
                 variances=None, hidden_dims=None, batch=64, device='cuda'):
    """Check if an op meets its error budget. Returns (passed, worst_rms, budget)."""
    key = (op_name, dtype_name, direction)
    budget = BUDGETS.get(key)
    if budget is None:
        return None, None, None  # no budget defined

    if strict:
        budget *= STRICT_FACTOR

    spec = OPS[op_name]
    fn = spec['fn']
    dt = DTYPE_MAP[dtype_name]

    if variances is None:
        variances = [0.1, 1.0, 5.0]
    if hidden_dims is None:
        hidden_dims = [128, 512, 2048]

    worst_rms = 0.0
    for std in variances:
        for D in hidden_dims:
            torch.manual_seed(42)
            ref_inputs = tuple(
                _to_ref(t) for t in spec['make'](batch, D, std, device))

            if direction == 'fwd':
                ref_out = fn(*ref_inputs)
                torch.manual_seed(42)
                test_inputs = tuple(
                    _to_test(t, dt)
                    for t in spec['make'](batch, D, std, device))
                test_out = fn(*test_inputs)
                ae, re = compute_errors(test_out, ref_out)
            else:  # bwd
                ref_inputs = tuple(
                    t.detach().requires_grad_(True) if isinstance(t, torch.Tensor) and t.is_floating_point() else t
                    for t in ref_inputs)
                ref_out = fn(*ref_inputs)
                ref_out.backward(torch.ones_like(ref_out))
                ref_grad = ref_inputs[0].grad

                torch.manual_seed(42)
                test_inputs = tuple(
                    _to_test_grad(t, dt)
                    for t in spec['make'](batch, D, std, device))
                test_out = fn(*test_inputs)
                test_out.backward(torch.ones_like(test_out))
                test_grad = test_inputs[0].grad
                ae, re = compute_errors(test_grad, ref_grad)

            s = error_summary(ae, re)
            point_rms = float('inf') if s['n_nan_mm'] else s['rms_abs']
            worst_rms = max(worst_rms, point_rms)

    passed = worst_rms <= budget
    return passed, worst_rms, budget


def _compute_rms_vs_f64(fn, spec, dt, direction, variances, hidden_dims, batch,
                        device):
    """Worst RMS of fn at dtype vs f64 over the variance x hidden_dim grid."""
    worst_rms = 0.0
    for std in variances:
        for D in hidden_dims:
            torch.manual_seed(42)
            ref_inputs = tuple(
                t.double().detach() if isinstance(t, torch.Tensor) and t.is_floating_point() else t
                for t in spec['make'](batch, D, std, device))

            if direction == 'fwd':
                # Unfused at f64 is the ground truth (as sweep_fusion).
                ref_out = spec['unfused'](*ref_inputs)
                torch.manual_seed(42)
                test_inputs = tuple(
                    safe_cast(t, dt)
                    for t in spec['make'](batch, D, std, device))
                test_out = fn(*test_inputs)
                ae, re = compute_errors(test_out, ref_out)
            else:  # bwd
                ref_inputs = tuple(
                    t.detach().requires_grad_(True) if isinstance(t, torch.Tensor) and t.is_floating_point() else t
                    for t in ref_inputs)
                ref_out = spec['unfused'](*ref_inputs)
                ref_out.backward(torch.ones_like(ref_out))
                ref_grad = ref_inputs[0].grad

                torch.manual_seed(42)
                test_inputs = tuple(
                    safe_cast(t, dt).detach().requires_grad_(True) if isinstance(t, torch.Tensor) and t.is_floating_point() else t
                    for t in spec['make'](batch, D, std, device))
                test_out = fn(*test_inputs)
                test_out.backward(torch.ones_like(test_out))
                test_grad = test_inputs[0].grad
                ae, re = compute_errors(test_grad, ref_grad)

            s = error_summary(ae, re)
            point_rms = float('inf') if s['n_nan_mm'] else s['rms_abs']
            worst_rms = max(worst_rms, point_rms)

    return worst_rms


def check_relative_budget(op_name, dtype_name, direction,
                          variances=None, hidden_dims=None, batch=64,
                          device='cuda'):
    """fused_rms / unfused_rms <= budget -> (passed, fused_rms, unfused_rms, ratio,
    budget), or all None without a budget.
    """
    key = (op_name, dtype_name, direction)
    budget = RELATIVE_BUDGETS.get(key)
    if budget is None:
        return None, None, None, None, None

    if op_name not in FUSION_OPS:
        return None, None, None, None, None

    spec = FUSION_OPS[op_name]
    dt = DTYPE_MAP[dtype_name]

    if variances is None:
        variances = [0.1, 1.0, 5.0]
    if hidden_dims is None:
        hidden_dims = [128, 512, 2048]

    fused_rms = _compute_rms_vs_f64(
        spec['fused'], spec, dt, direction, variances, hidden_dims, batch,
        device)
    unfused_rms = _compute_rms_vs_f64(
        spec['unfused'], spec, dt, direction, variances, hidden_dims, batch,
        device)

    if not math.isfinite(fused_rms) or not math.isfinite(unfused_rms):
        ratio = float('inf')
    elif unfused_rms > 0:
        ratio = fused_rms / unfused_rms
    else:
        ratio = 1.0 if fused_rms == 0 else float('inf')

    passed = ratio <= budget
    return passed, fused_rms, unfused_rms, ratio, budget


def _run_absolute_checks(args):
    """Run absolute budget checks (default mode)."""
    if args.op:
        checks = [(k, v) for k, v in BUDGETS.items() if k[0] == args.op]
    else:
        checks = list(BUDGETS.items())

    n_pass = n_fail = n_skip = 0
    results = []

    for (op, dtype, direction), budget in checks:
        if op not in OPS:
            n_skip += 1
            continue
        if dtype not in DTYPE_MAP:
            n_skip += 1
            continue

        try:
            passed, worst, effective_budget = check_budget(
                op, dtype, direction, strict=args.strict, device=args.device)
        except Exception as e:
            print(f"  ERROR {op}/{dtype}/{direction}: {e}")
            n_fail += 1
            continue

        if passed is None:
            n_skip += 1
            continue

        tag = "PASS" if passed else "FAIL"
        ratio = worst / effective_budget if effective_budget > 0 else 0
        print(f"  {tag} {op:20s} {dtype:5s} {direction:3s}  "
              f"rms={worst:.2e}  budget={effective_budget:.2e}  ({ratio:.0%})")

        if passed:
            n_pass += 1
        else:
            n_fail += 1

        results.append({
            'op': op, 'dtype': dtype, 'direction': direction,
            'passed': passed, 'worst_rms': worst,
            'budget': effective_budget, 'ratio': ratio,
        })

    return n_pass, n_fail, n_skip, results


def _run_relative_checks(args):
    """Run fusion-relative budget checks (--relative mode)."""
    if args.op:
        checks = [(k, v) for k, v in RELATIVE_BUDGETS.items() if k[0] == args.op]
    else:
        checks = list(RELATIVE_BUDGETS.items())

    n_pass = n_fail = n_skip = 0
    results = []

    for (op, dtype, direction), budget in checks:
        if op not in FUSION_OPS:
            n_skip += 1
            continue
        if dtype not in DTYPE_MAP:
            n_skip += 1
            continue

        try:
            passed, fused_rms, unfused_rms, ratio, effective_budget = \
                check_relative_budget(op, dtype, direction, device=args.device)
        except Exception as e:
            print(f"  ERROR {op}/{dtype}/{direction}: {e}")
            n_fail += 1
            continue

        if passed is None:
            n_skip += 1
            continue

        tag = "PASS" if passed else "FAIL"
        print(f"  {tag} {op:20s} {dtype:5s} {direction:3s}  "
              f"fused={fused_rms:.2e}  unfused={unfused_rms:.2e}  "
              f"ratio={ratio:.2f}  budget={effective_budget:.1f}x")

        if passed:
            n_pass += 1
        else:
            n_fail += 1

        results.append({
            'op': op, 'dtype': dtype, 'direction': direction,
            'passed': passed, 'fused_rms': fused_rms,
            'unfused_rms': unfused_rms, 'ratio': ratio,
            'budget': effective_budget,
        })

    return n_pass, n_fail, n_skip, results


def main():
    p = argparse.ArgumentParser(description='Error budget checker')
    p.add_argument('--op', help='Single op to check')
    p.add_argument('--strict', action='store_true', help='2x tighter bounds')
    p.add_argument('--relative', action='store_true',
                   help='Check fusion-relative budgets (fused/unfused ratio)')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--csv-dir', default=None)
    args = p.parse_args()

    if args.relative:
        n_pass, n_fail, n_skip, results = _run_relative_checks(args)
        csv_name = 'error_budget_relative.csv'
    else:
        n_pass, n_fail, n_skip, results = _run_absolute_checks(args)
        csv_name = 'error_budget.csv'

    print(f"\n  {n_pass} passed, {n_fail} failed, {n_skip} skipped")
    if args.csv_dir and results:
        write_csv(os.path.join(args.csv_dir, csv_name), results)

    sys.exit(1 if n_fail > 0 else 0)


if __name__ == '__main__':
    main()
