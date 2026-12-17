FUNCTION = "fp4_gemv_4096x4096"
# KernelScope plan TEMPLATE for fp4_gemv.cu (docs/LAUNCH_PLAN.md).
#
# The first line names the entry this plan launches. install.py rewrites it,
# one plan per entry, so all three shapes share this one file.
#
# What it feeds the kernel:
#   x  bf16      [K]           given as float32 values that are already
#                              exactly bf16; the run path narrows them
#   w  e2m1 u8   [N][K/2]      PACKED: even k in the LOW nibble of a byte
#   s  ue8m0 u8  [N][K/32]     one power-of-two scale per 32 k
#   y  bf16      [N]           zero-filled by RECIPE (no bytes uploaded)
# The reference dequantizes w with the SAME helpers the kernel decodes with,
# then does the dot product in float32.
import numpy as np

from lineinfo_split.quantref import (dequant_e2m1_blocks, quantize_e2m1_blocks,
                                     round_to_bf16)

# (N, K) per entry — the same numbers as the constexprs in fp4_gemv.cu.
# To add a shape: add an entry there AND here, and keep the names equal.
SHAPES = {
    "fp4_gemv_4096x4096": (4096, 4096),
    "fp4_gemv_7168x2048": (7168, 2048),
    "fp4_gemv_2048x7168": (2048, 7168),
}
WARPS_PER_BLOCK = 8          # fp4_gemv.cu: one warp per output row
WARP = 32
SCALE_BLOCK = 32             # fp4_gemv.cu: k values per ue8m0 scale
SEED = 20260819


def init_once():
    n, k = SHAPES[FUNCTION]
    rng = np.random.default_rng(SEED)

    # Realistic decode magnitudes: the activation is unit gaussian and a
    # weight row has 1/sqrt(K) scale, so every output lands near N(0, 1).
    x = round_to_bf16(rng.standard_normal(k, dtype=np.float32))
    w = rng.standard_normal((n, k), dtype=np.float32) / np.float32(np.sqrt(k))
    packed, scales = quantize_e2m1_blocks(w, SCALE_BLOCK)
    del w                                   # the codes are the weights now

    # the CPU reference: dequantize, then one float32 dot product per row
    y = (dequant_e2m1_blocks(packed, scales, SCALE_BLOCK) @ x).astype(np.float32)

    return {
        "args": {
            "x": x,                          # float32 values, bf16-exact
            "w": packed,                     # uint8 [N][K/2]
            "s": scales,                     # uint8 [N][K/32]
            "y": {"fill": "zero", "n": n},   # recipe: nothing is uploaded
        },
        "expected": {"y": y},
        # must equal blocks_for(N) and THREADS in fp4_gemv.cu (static_assert)
        "grid": ((n + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK, 1, 1),
        "block": (WARP * WARPS_PER_BLOCK, 1, 1),
        "smem": 0,
        # y is bf16, so it carries about 3 decimal digits: a relative error
        # near 2**-9 = 0.2% is normal. 2e-2 is a 10x margin over that, and
        # the absolute half covers outputs that land near zero.
        "atol": 2e-2, "rtol": 2e-2,
        "bench": True,
        "trace": {"warp": 0},
    }
