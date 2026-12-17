#!/usr/bin/env python3
"""Backward-pass precision sweep: gradients at f32/bf16/f16 against f64 across variance x
hidden_dim (normalization backward reduces differently from forward).

python scripts/sweep_backward.py rmsnorm [--dtype
bf16] [--device cpu] [--all-dtypes] | --list
"""
import argparse
import os

import torch

# kernelbox resolves through the KernelBox environment (uv sync in studio/kernelbox).
from kernelbox.error import compute_errors, error_summary, safe_cast, DTYPE_MAP, write_csv

# Compound-op table shared with sweep_precision / error_budget.
from _compound_ops import OPS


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


# Differentiable subset of the shared table (all but silu/swiglu/adamw_step).
BACKWARD_OPS = {
    k: OPS[k]
    for k in (
        'rmsnorm', 'gelu_rmsnorm', 'layernorm', 'softmax', 'gelu',
        'attention', 'mlp', 'residual_ln', 'cross_entropy',
    )
}


def _compute_grads(fn, inputs, grad_output=None):
    """Run forward + backward, return gradient of first input."""
    x = inputs[0].detach().requires_grad_(True)
    rest = tuple(t.detach() if isinstance(t, torch.Tensor) else t for t in inputs[1:])
    out = fn(x, *rest)
    if grad_output is None:
        grad_output = torch.ones_like(out)
    out.backward(grad_output)
    return x.grad.clone()


def sweep_backward(op_name, test_dtype='f32', variances=None, hidden_dims=None,
                   batch=64, device='cuda'):
    """Sweep backward pass: compare gradients at test_dtype vs f64."""
    spec = BACKWARD_OPS[op_name]
    fn = spec['fn']
    dt = DTYPE_MAP[test_dtype]

    if variances is None:
        variances = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    if hidden_dims is None:
        hidden_dims = [64, 128, 256, 512, 1024, 2048, 4096]

    results = []
    for std in variances:
        for D in hidden_dims:
            torch.manual_seed(42)
            ref_inputs = tuple(
                _to_ref(t) for t in spec['make'](batch, D, std, device))
            try:
                ref_grad = _compute_grads(fn, ref_inputs)
            except Exception as e:
                results.append({'op': op_name, 'dtype': test_dtype,
                                'input_std': std, 'hidden_dim': D,
                                'error': f'ref: {e}'})
                continue

            torch.manual_seed(42)
            test_inputs = tuple(
                _to_test(t, dt) for t in spec['make'](batch, D, std, device))
            try:
                test_grad = _compute_grads(fn, test_inputs)
            except Exception as e:
                results.append({'op': op_name, 'dtype': test_dtype,
                                'input_std': std, 'hidden_dim': D,
                                'error': f'test: {e}'})
                continue

            ae, re = compute_errors(test_grad, ref_grad)
            s = error_summary(ae, re)
            results.append({
                'op': op_name, 'dtype': test_dtype,
                'input_std': std, 'hidden_dim': D, 'batch': batch,
                'grad_max_rel': s['max_rel'],
                'grad_max_abs': s['max_abs'],
                'grad_rms': s['rms_abs'],
                'grad_p99_rel': s.get('p99_rel', float('inf')),
                'n_exact': s['n_exact'],
                'n_total': s['n_total'],
                'n_nan_mm': s['n_nan_mm'],
            })

    return results


def print_results(results):
    if not results:
        return
    op, dt = results[0]['op'], results[0]['dtype']
    print(f"\n  {op} ({dt}) — backward (gradient) vs f64:")
    print(f"  {'std':>8} {'dim':>5} {'grad_rel':>10} {'grad_rms':>10} "
          f"{'grad_abs':>10} {'p99_rel':>10}")
    for r in results:
        if 'error' in r:
            print(f"  {r['input_std']:>8.1e} {r['hidden_dim']:>5} ERROR: {r['error']}")
            continue
        print(f"  {r['input_std']:>8.1e} {r['hidden_dim']:>5} "
              f"{r['grad_max_rel']:>10.2e} {r['grad_rms']:>10.2e} "
              f"{r['grad_max_abs']:>10.2e} {r['grad_p99_rel']:>10.2e}")


def main():
    p = argparse.ArgumentParser(description='Backward pass precision sweep')
    p.add_argument('op', nargs='?', help=f'Op: {list(BACKWARD_OPS)}')
    p.add_argument('--dtype', default='f32')
    p.add_argument('--all-dtypes', action='store_true')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--list', action='store_true')
    p.add_argument('--csv-dir', default=None)
    args = p.parse_args()

    if args.list:
        for name in sorted(BACKWARD_OPS):
            print(f"  {name}")
        return

    if not args.op:
        p.print_help(); return
    if args.op not in BACKWARD_OPS:
        print(f"Unknown: '{args.op}'. Available: {list(BACKWARD_OPS)}"); return

    dtypes = ['f32', 'bf16', 'f16'] if args.all_dtypes else [args.dtype]
    for dt in dtypes:
        if dt not in DTYPE_MAP:
            print(f"  {dt}: not available"); continue
        results = sweep_backward(args.op, test_dtype=dt, device=args.device)
        print_results(results)
        if args.csv_dir and results:
            write_csv(os.path.join(args.csv_dir, f'backward_{args.op}_{dt}.csv'),
                      [r for r in results if 'error' not in r])


if __name__ == '__main__':
    main()
