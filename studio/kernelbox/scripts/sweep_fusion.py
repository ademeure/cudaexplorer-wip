#!/usr/bin/env python3
"""Fusion error analysis: compare a fused implementation with an unfused reference at the
same dtype, isolating error from fusion (accumulation order, intermediate precision,
fast-math) from the dtype's own precision, across variance x hidden_dim x dtype.

python scripts/sweep_fusion.py gelu_rmsnorm [--dtype bf16]
[--device cpu] [--all-dtypes --csv-dir results/] | --list
"""
import argparse
import os

import torch

# kernelbox resolves through the KernelBox environment (uv sync in studio/kernelbox).
from kernelbox.error import compute_errors, error_summary, safe_cast, DTYPE_MAP, write_csv


# Unfused: each op's output round-trips through memory
# in the working dtype, as separate CUDA kernels do.

def _unfused_gelu_rmsnorm(x, w, eps=1e-5):
    """GELU output quantized to working dtype (memory write), then RMSNorm."""
    h = torch.nn.functional.gelu(x)
    h = h.to(x.dtype)  # quantize intermediate to working dtype (no-op for f32)
    rms = h.pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
    return h * rms * w

def _unfused_silu_rmsnorm(x, w, eps=1e-5):
    h = torch.nn.functional.silu(x).to(x.dtype)
    rms = h.pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
    return h * rms * w

def _unfused_gelu_layernorm(x, w, b, eps=1e-5):
    h = torch.nn.functional.gelu(x).to(x.dtype)
    return torch.nn.functional.layer_norm(h, (h.shape[-1],), w, b, eps)

def _unfused_swiglu(x, w_gate, w_up):
    gate = (x @ w_gate.T).to(x.dtype)  # quantize gate to memory
    up = (x @ w_up.T).to(x.dtype)       # quantize up to memory
    return torch.nn.functional.silu(gate) * up

def _unfused_attention(q, k, v):
    scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    scores = scores.to(q.dtype)  # quantize scores to memory (after scaling)
    attn = torch.nn.functional.softmax(scores, dim=-1).to(q.dtype)  # quantize attn
    return attn @ v

def _unfused_mlp(x, w1, w2):
    h = (x @ w1.T).to(x.dtype)  # quantize hidden to memory
    h = torch.nn.functional.gelu(h).to(x.dtype)  # quantize gelu to memory
    return h @ w2.T

def _unfused_residual_ln(x, w_proj, w_ln, b_ln):
    h = (x @ w_proj.T).to(x.dtype)  # quantize projection to memory
    h = torch.nn.functional.layer_norm(h, (h.shape[-1],), w_ln, b_ln).to(x.dtype)
    return x + h


# Fused: intermediates in f32 registers, output downcast to the working dtype.

def _fused_gelu_rmsnorm(x, w, eps=1e-5):
    """All intermediates in f32 (register precision), output in working dtype."""
    xf = x.float()
    h = torch.nn.functional.gelu(xf)  # f32 intermediate in registers
    rms = h.pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
    return (h * rms * w.float()).to(x.dtype)

def _fused_silu_rmsnorm(x, w, eps=1e-5):
    xf = x.float()
    h = torch.nn.functional.silu(xf)
    rms = h.pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
    return (h * rms * w.float()).to(x.dtype)

def _fused_gelu_layernorm(x, w, b, eps=1e-5):
    xf = x.float()
    h = torch.nn.functional.gelu(xf)
    out = torch.nn.functional.layer_norm(h, (h.shape[-1],), w.float(), b.float(), eps)
    return out.to(x.dtype)

def _fused_swiglu(x, w_gate, w_up):
    xf = x.float()
    return (torch.nn.functional.silu(xf @ w_gate.T.float()) * (xf @ w_up.T.float())).to(x.dtype)

def _fused_attention(q, k, v):
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = (qf @ kf.transpose(-2, -1)) * (qf.shape[-1] ** -0.5)
    attn = torch.nn.functional.softmax(scores, dim=-1)
    return (attn @ vf).to(q.dtype)

def _fused_mlp(x, w1, w2):
    xf = x.float()
    h = torch.nn.functional.gelu(xf @ w1.T.float())
    return (h @ w2.T.float()).to(x.dtype)

def _fused_residual_ln(x, w_proj, w_ln, b_ln):
    xf = x.float()
    h = xf @ w_proj.T.float()
    h = torch.nn.functional.layer_norm(h, (h.shape[-1],), w_ln.float(), b_ln.float())
    return (xf + h).to(x.dtype)


# Mixed: elementwise in the working dtype, reductions accumulated in f32 (as Triton
# tl.sum(dtype=float32), cuDNN and Flash Attention do).

def _mixed_gelu_rmsnorm(x, w, eps=1e-5):
    """Elementwise in working dtype, reduction accumulated in f32."""
    h = torch.nn.functional.gelu(x)               # bf16 elementwise
    rms = h.float().pow(2).mean(-1, keepdim=True)  # f32 accumulation
    rms = rms.add(eps).rsqrt()
    return (h.float() * rms * w.float()).to(x.dtype)

def _mixed_silu_rmsnorm(x, w, eps=1e-5):
    h = torch.nn.functional.silu(x)
    rms = h.float().pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
    return (h.float() * rms * w.float()).to(x.dtype)

def _mixed_gelu_layernorm(x, w, b, eps=1e-5):
    h = torch.nn.functional.gelu(x)  # bf16 elementwise
    # layer_norm internally accumulates in f32 when input is bf16
    return torch.nn.functional.layer_norm(h, (h.shape[-1],), w, b, eps)

def _mixed_swiglu(x, w_gate, w_up):
    gate = x @ w_gate.T   # bf16 matmul with f32 accumulation (hardware default)
    up = x @ w_up.T
    return torch.nn.functional.silu(gate) * up

def _mixed_attention(q, k, v):
    # matmul in working dtype (tensor cores accumulate in f32), softmax reduction in f32
    scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    attn = torch.nn.functional.softmax(scores.float(), dim=-1).to(q.dtype)  # f32 softmax
    return attn @ v

def _mixed_mlp(x, w1, w2):
    h = torch.nn.functional.gelu(x @ w1.T)  # matmul in working dtype, gelu in working dtype
    return h @ w2.T

def _mixed_residual_ln(x, w_proj, w_ln, b_ln):
    h = x @ w_proj.T  # matmul in working dtype
    # layer_norm internally accumulates in f32 when input is bf16
    h = torch.nn.functional.layer_norm(h, (h.shape[-1],), w_ln, b_ln)
    return x + h


FUSION_PAIRS = {
    'gelu_rmsnorm': {
        'unfused': _unfused_gelu_rmsnorm,
        'fused': _fused_gelu_rmsnorm,
        'mixed': _mixed_gelu_rmsnorm,
        'make': lambda B, D, std, device: (
            torch.randn(B, D, device=device) * std,
            torch.ones(D, device=device),
        ),
    },
    'silu_rmsnorm': {
        'unfused': _unfused_silu_rmsnorm,
        'fused': _fused_silu_rmsnorm,
        'mixed': _mixed_silu_rmsnorm,
        'make': lambda B, D, std, device: (
            torch.randn(B, D, device=device) * std,
            torch.ones(D, device=device),
        ),
    },
    'gelu_layernorm': {
        'unfused': _unfused_gelu_layernorm,
        'fused': _fused_gelu_layernorm,
        'mixed': _mixed_gelu_layernorm,
        'make': lambda B, D, std, device: (
            torch.randn(B, D, device=device) * std,
            torch.ones(D, device=device),
            torch.zeros(D, device=device),
        ),
    },
    'swiglu': {
        'unfused': _unfused_swiglu,
        'fused': _fused_swiglu,
        'mixed': _mixed_swiglu,
        'make': lambda B, D, std, device: (
            torch.randn(B, D, device=device) * std,
            torch.randn(D, D, device=device) * (D ** -0.5),
            torch.randn(D, D, device=device) * (D ** -0.5),
        ),
    },
    'attention': {
        'unfused': _unfused_attention,
        'fused': _fused_attention,
        'mixed': _mixed_attention,
        'make': lambda B, D, std, device: (
            torch.randn(B, 8, 64, D, device=device) * std,
            torch.randn(B, 8, 64, D, device=device) * std,
            torch.randn(B, 8, 64, D, device=device) * std,
        ),
    },
    'mlp': {
        'unfused': _unfused_mlp,
        'fused': _fused_mlp,
        'mixed': _mixed_mlp,
        'make': lambda B, D, std, device: (
            torch.randn(B, D, device=device) * std,
            torch.randn(4 * D, D, device=device) * (D ** -0.5),
            torch.randn(D, 4 * D, device=device) * ((4 * D) ** -0.5),
        ),
    },
    'residual_ln': {
        'unfused': _unfused_residual_ln,
        'fused': _fused_residual_ln,
        'mixed': _mixed_residual_ln,
        'make': lambda B, D, std, device: (
            torch.randn(B, D, device=device) * std,
            torch.randn(D, D, device=device) * (D ** -0.5),
            torch.ones(D, device=device),
            torch.zeros(D, device=device),
        ),
    },
}


MODES = ['fused', 'mixed', 'unfused']  # all three accumulation strategies


def sweep_fusion(pair_name, dtype_name='f32', variances=None, hidden_dims=None,
                 batch=64, modes=None, device=None):
    """Compare fusion modes at one dtype, all against f64 truth: unfused
    (working dtype, memory round-trips), fused (f32 intermediates),
    mixed (elementwise in working dtype, f32 reductions).
    """
    pair = FUSION_PAIRS[pair_name]
    dt = DTYPE_MAP[dtype_name]
    if device in (None, 'auto'):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError("CUDA requested but is not available")
    if modes is None:
        modes = [m for m in MODES if m in pair]

    if variances is None:
        variances = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    if hidden_dims is None:
        hidden_dims = [64, 128, 256, 512, 1024, 2048, 4096]

    results = []
    for std in variances:
        for D in hidden_dims:
            torch.manual_seed(42)
            ref_inputs = tuple(t.double() for t in pair['make'](batch, D, std, device))
            ref_out = pair['unfused'](*ref_inputs)

            row = {'pair': pair_name, 'dtype': dtype_name,
                   'input_std': std, 'hidden_dim': D, 'batch': batch}

            for mode in modes:
                torch.manual_seed(42)
                inputs = tuple(safe_cast(t, dt) for t in pair['make'](batch, D, std, device))
                try:
                    out = pair[mode](*inputs)
                    ae, re = compute_errors(out, ref_out)
                    s = error_summary(ae, re)
                    row[f'{mode}_max_rel'] = s['max_rel']
                    row[f'{mode}_rms'] = s['rms_abs']
                    row[f'{mode}_n_nan_mm'] = s['n_nan_mm']
                except Exception as e:
                    row[f'{mode}_max_rel'] = float('nan')
                    row[f'{mode}_rms'] = float('nan')
                    row[f'{mode}_n_nan_mm'] = None
                    row['error'] = str(e)[:60]

            results.append(row)

    return results


def print_results(results):
    if not results:
        return
    name, dt = results[0]['pair'], results[0]['dtype']
    modes = [m for m in MODES if f'{m}_rms' in results[0]]
    print(f"\n  {name} ({dt}) — all vs f64 ground truth:")
    hdr = f"  {'std':>8} {'dim':>5}"
    for m in modes:
        hdr += f" {m+'_rel':>12} {m+'_rms':>10}"
    print(hdr)
    for r in results:
        line = f"  {r['input_std']:>8.1e} {r['hidden_dim']:>5}"
        for m in modes:
            mr = r.get(f'{m}_max_rel', float('nan'))
            ms = r.get(f'{m}_rms', float('nan'))
            line += f" {mr:>12.2e} {ms:>10.2e}"
        print(line)


ALL_DTYPES = ['f32', 'bf16', 'f16']

def main():
    p = argparse.ArgumentParser(
        description='Fusion error analysis — fused vs unfused at same dtype')
    p.add_argument('pair', nargs='?', help=f'Fusion pair: {list(FUSION_PAIRS)}')
    p.add_argument('--dtype', default='f32')
    p.add_argument('--all-dtypes', action='store_true')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--list', action='store_true')
    p.add_argument('--csv-dir', default=None)
    args = p.parse_args()

    if args.list:
        for name in sorted(FUSION_PAIRS):
            print(f"  {name}")
        return

    if not args.pair:
        p.print_help()
        return

    if args.pair not in FUSION_PAIRS:
        print(f"Unknown: '{args.pair}'. Available: {list(FUSION_PAIRS)}")
        return

    dtypes = ALL_DTYPES if args.all_dtypes else [args.dtype]
    for dt in dtypes:
        if dt not in DTYPE_MAP:
            print(f"  {dt}: not available")
            continue
        results = sweep_fusion(args.pair, dtype_name=dt, device=args.device)
        print_results(results)
        if args.csv_dir and results:
            write_csv(os.path.join(args.csv_dir, f'fusion_{args.pair}_{dt}.csv'),
                      [r for r in results if 'error' not in r])


if __name__ == '__main__':
    main()
