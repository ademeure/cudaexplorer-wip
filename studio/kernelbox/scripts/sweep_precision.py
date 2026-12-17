#!/usr/bin/env python3
"""Statistical precision sweep: compound ops (RMSNorm, LayerNorm, GELU+RMSNorm, Softmax) at
f32/bf16/f16/fp8 against f64 truth across input variance and hidden dim.

python scripts/sweep_precision.py rmsnorm [--dtype bf16|fp8_e4m3] [--device cpu]
[--all-dtypes] [--csv-dir results/] | --list
"""
import argparse
import os

import torch

# kernelbox resolves through the KernelBox environment (uv sync in studio/kernelbox).
from kernelbox.error import compute_errors, error_summary, safe_cast, DTYPE_MAP, write_csv

# Compound-op table shared with sweep_backward / error_budget.
from _compound_ops import OPS as COMPOUND_OPS


def _to_ref(t):
    """Cast a single input to f64 reference dtype, leaving int tensors and scalars alone."""
    if isinstance(t, torch.Tensor) and t.is_floating_point():
        return t.double()
    return t

def _to_test(t, dt):
    """Cast a single input to test dtype, leaving int tensors and scalars alone."""
    if isinstance(t, torch.Tensor) and t.is_floating_point():
        is_fp8 = dt in (getattr(torch, 'float8_e4m3fn', None),
                        getattr(torch, 'float8_e5m2', None))
        if is_fp8:
            return safe_cast(t, dt).float()
        return safe_cast(t, dt)
    return t


ALL_DTYPES = ['f32', 'bf16', 'f16']
if 'fp8_e4m3' in DTYPE_MAP:
    ALL_DTYPES += ['fp8_e4m3', 'fp8_e5m2']


def sweep(op_name, test_dtype='f32', variances=None, hidden_dims=None, batch=64,
          device='cuda'):
    """Run compound op at test_dtype vs f64 reference across variance × dim grid."""
    spec = COMPOUND_OPS[op_name]
    fn = spec['fn']
    dt = DTYPE_MAP[test_dtype]

    if variances is None:
        variances = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]
    if hidden_dims is None:
        hidden_dims = [32, 64, 128, 256, 512, 1024, 2048, 4096]

    results = []
    for std in variances:
        for D in hidden_dims:
            torch.manual_seed(42)
            ref_inputs = tuple(
                _to_ref(t) for t in spec['make'](batch, D, std, device))
            ref_out = fn(*ref_inputs)

            # FP8: quantize inputs to fp8 and back (fp8 storage),
            # compute in f32; most PyTorch ops lack native fp8.
            torch.manual_seed(42)
            raw_inputs = spec['make'](batch, D, std, device)
            test_inputs = tuple(_to_test(t, dt) for t in raw_inputs)
            try:
                test_out = fn(*test_inputs)
            except Exception as e:
                results.append({'op': op_name, 'dtype': test_dtype,
                                'input_std': std, 'hidden_dim': D,
                                'error': str(e)[:80]})
                continue

            ae, re = compute_errors(test_out, ref_out)
            s = error_summary(ae, re)
            results.append({
                'op': op_name, 'dtype': test_dtype,
                'input_std': std, 'hidden_dim': D, 'batch': batch,
                **s,
            })

    return results


def print_results(results):
    if not results:
        return
    op, dt = results[0]['op'], results[0]['dtype']
    print(f"\n  {op} ({dt}) vs f64:")
    print(f"  {'std':>8} {'dim':>5} {'max_rel':>10} {'max_abs':>10} "
          f"{'rms':>10} {'exact%':>7}")
    for r in results:
        if 'error' in r:
            print(f"  {r['input_std']:>8.1e} {r['hidden_dim']:>5} ERROR: {r['error']}")
            continue
        pct = r['n_exact'] / max(r['n_total'], 1) * 100
        print(f"  {r['input_std']:>8.1e} {r['hidden_dim']:>5} "
              f"{r['max_rel']:>10.2e} {r['max_abs']:>10.2e} "
              f"{r['rms_abs']:>10.2e} {pct:>6.1f}%")


def main():
    p = argparse.ArgumentParser(
        description='Statistical precision sweep for compound ops')
    p.add_argument('op', nargs='?', help=f'Op name: {list(COMPOUND_OPS)}')
    p.add_argument('--dtype', default='f32',
                   help=f'Test dtype: {list(DTYPE_MAP)}')
    p.add_argument('--all-dtypes', action='store_true',
                   help='Sweep all available dtypes')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--list', action='store_true', help='List available ops')
    p.add_argument('--csv-dir', default=None)
    args = p.parse_args()

    if args.list:
        for name in sorted(COMPOUND_OPS):
            print(f"  {name}")
        print(f"\nDtypes: {list(DTYPE_MAP)}")
        return

    if not args.op:
        p.print_help()
        return

    if args.op not in COMPOUND_OPS:
        print(f"Unknown op '{args.op}'. Available: {list(COMPOUND_OPS)}")
        return

    dtypes = ALL_DTYPES if args.all_dtypes else [args.dtype]

    for dt in dtypes:
        if dt not in DTYPE_MAP:
            print(f"  {dt}: not available in this PyTorch build")
            continue
        results = sweep(args.op, test_dtype=dt, device=args.device)
        print_results(results)
        if args.csv_dir and results:
            write_csv(os.path.join(args.csv_dir, f'precision_{args.op}_{dt}.csv'),
                      [r for r in results if 'error' not in r])


if __name__ == '__main__':
    main()
