#!/usr/bin/env python3
"""Element-level error sweep for individual aten ops.

Sweeps unary ops over ~1800 float32 values (logarithmic plus critical points), GPU vs
CPU aten, and binary ops over a 2D grid, to show where an op loses precision. Compound
ops: sweep_precision.py; fusion: sweep_fusion.py.

python scripts/sweep_error.py [--op exp] [--csv-dir results/]
"""
import argparse, math, os, sys
import torch

# kernelbox resolves through the KernelBox environment (uv sync in studio/kernelbox).
from kernelbox.error import compute_errors, unary_sweep_points, binary_grid_points, write_csv


def sweep_unary(op_name, aten_fn, points):
    x_gpu = torch.tensor(points, dtype=torch.float32, device='cuda')
    x_cpu = torch.tensor(points, dtype=torch.float32, device='cpu')
    try:
        og = aten_fn([x_gpu]); og = og[0] if isinstance(og, (list, tuple)) else og
        oc = aten_fn([x_cpu]); oc = oc[0] if isinstance(oc, (list, tuple)) else oc
    except Exception as e:
        return [{'op': op_name, 'error': str(e)}]
    ae, re = compute_errors(og.cpu(), oc)
    return [{'op': op_name, 'input': p, 'gpu': og[i].item(), 'cpu': oc[i].item(),
             'abs_err': ae[i].item(), 'rel_err': re[i].item()}
            for i, p in enumerate(points)]


def sweep_binary(op_name, aten_fn, pts_a, pts_b):
    results = []
    for a_val in pts_a:
        a = torch.full((len(pts_b),), a_val, dtype=torch.float32, device='cuda')
        b = torch.tensor(pts_b, dtype=torch.float32, device='cuda')
        try:
            og = aten_fn([a, b]); og = og[0] if isinstance(og, (list, tuple)) else og
            oc = aten_fn([a.cpu(), b.cpu()]); oc = oc[0] if isinstance(oc, (list, tuple)) else oc
        except Exception as e:
            print(f"  {op_name}: skipping a={a_val} — {e}", file=sys.stderr)
            continue
        ae, re = compute_errors(og.cpu(), oc)
        for j, bv in enumerate(pts_b):
            results.append({'op': op_name, 'a': a_val, 'b': bv,
                            'gpu': og[j].item(), 'cpu': oc[j].item(),
                            'abs_err': ae[j].item(), 'rel_err': re[j].item()})
    return results


def print_summary(results, name):
    if not results or 'error' in results[0]:
        print(f"  {name}: ERROR"); return
    ae = [r['abs_err'] for r in results if math.isfinite(r['abs_err'])]
    re = [r['rel_err'] for r in results if math.isfinite(r['rel_err'])]
    nm = sum(1 for r in results if not math.isfinite(r['abs_err']))
    if not ae: print(f"  {name}: all nan-mismatch ({nm})"); return
    print(f"  {name}: max_abs={max(ae):.2e} max_rel={max(re):.2e} "
          f"exact={sum(1 for e in ae if e == 0)}/{len(results)} nan_mm={nm}")


TRANSCENDENTAL = ['exp', 'log', 'sqrt', 'rsqrt', 'sin', 'cos', 'tan',
    'asin', 'acos', 'atan', 'sinh', 'cosh', 'exp2', 'expm1', 'log2', 'log10',
    'log1p', 'erf', 'erfc', 'sigmoid', 'tanh', 'gelu', 'silu', 'softplus',
    'mish', 'log_sigmoid']

BINARY = ['add', 'sub', 'mul', 'div', 'pow', 'atan2', 'hypot',
          'maximum', 'minimum', 'fmod', 'remainder', 'copysign']


def main():
    from kernelbox.ref_kernels.registry import OPS
    p = argparse.ArgumentParser(description='Element-level error sweep for aten ops')
    p.add_argument('--op', help='Single op')
    p.add_argument('--binary', action='store_true', help='Sweep binary ops')
    p.add_argument('--csv-dir', default=None)
    args = p.parse_args()

    ops = [args.op] if args.op else (
        [o for o in BINARY if o in OPS] if args.binary
        else [o for o in TRANSCENDENTAL if o in OPS])

    pts = unary_sweep_points()
    bpts = binary_grid_points(40)
    print(f"Sweep: {len(pts)} unary points, {len(bpts)}x{len(bpts)} binary grid")

    for name in ops:
        if name not in OPS: continue
        if args.binary or name in BINARY:
            r = sweep_binary(name, OPS[name]['aten'], bpts, bpts)
        else:
            r = sweep_unary(name, OPS[name]['aten'], pts)
        print_summary(r, name)
        if args.csv_dir and r and 'error' not in r[0]:
            write_csv(os.path.join(args.csv_dir, f'{name}.csv'), r)


if __name__ == '__main__':
    main()
