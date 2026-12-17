# CUDA Explorer plan for gemv_grouped (docs/LAUNCH_PLAN.md)
#
# Grouped bf16 GEMV + fused RMSNorm: y_g = W_g . (rmsnorm(x_g) * nw_g) for
# three groups in ONE launch. Twelve pointer parameters, compile-time shapes.
# The plan feeds every buffer BY NAME and computes the reference with torch
# (float32 math over the bf16 inputs, like the kernel does).
#
# Load it: set the launch pane's format to `python` and paste it in (or copy
# to <workdir>/gemv_grouped_live/plans/gemv_grouped.py). It is a PYTHON plan
# on purpose — the reference is computed with torch; the default plan format
# is the declarative toml (docs/LAUNCH_PLAN.md §1.0). Shapes here MUST match
# the constexprs in gemv_grouped.cu (grid.x = 112 blocks of 256).
import numpy as np
import torch

# (N, K) per group — same as the .cu
SHAPES = [(256, 1024), (128, 1024), (512, 256)]
WARPS_PER_BLOCK = 8
EPS = 1e-6


def init_once():
    g = torch.Generator().manual_seed(7)
    args, expected = {}, {}
    for i, (N, K) in enumerate(SHAPES):
        W = (torch.randn(N, K, generator=g) * 0.05).to(torch.bfloat16)
        x = torch.randn(K, generator=g).to(torch.bfloat16)
        nw = (1.0 + 0.1 * torch.randn(K, generator=g)).to(torch.float32)
        args[f"w{i}"] = W            # bf16, row-major N x K
        args[f"x{i}"] = x            # bf16, K
        args[f"nw{i}"] = nw          # f32, K
        args[f"y{i}"] = {"fill": "zero", "n": N}   # f32 output, N
        # reference: the kernel's exact formula in float32
        xf = x.to(torch.float32)
        scale = torch.rsqrt((xf * xf).mean() + EPS)
        expected[f"y{i}"] = (W.to(torch.float32) @ (xf * scale * nw)).numpy()
    args["eps"] = EPS
    blocks = sum((N + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK for N, _ in SHAPES)
    return {
        "args": args,
        "expected": expected,
        "grid": (blocks, 1, 1),          # 112
        "block": (32 * WARPS_PER_BLOCK, 1, 1),   # 256
        "smem": 0,
        # bf16 products accumulated in a different order than torch: loose-ish
        "atol": 2e-3, "rtol": 2e-2,
        "bench": False,
        "trace": {"warp": 0},
    }
