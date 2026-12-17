FUNCTION = "fp8_multi_gemv_t1"
# KernelScope plan TEMPLATE for fp8_multi_gemv.cu (docs/LAUNCH_PLAN.md).
#
# The first line names the entry this plan launches. install.py rewrites it,
# one plan per token count, so all three share this one file.
#
# Four independent GEMVs in one launch, T tokens each. Per group g:
#   x{g}  bf16      [T][K]        token-major activations, float32 here
#   w{g}  e4m3 u8   [N][K]        real block-quantized weights
#   s{g}  ue8m0 u8  [N][K/128]    one power-of-two scale per 128 k
#   y{g}  bf16      [T][N]        zero-filled by RECIPE
# The 2-D arrays keep their shape, so the values pane can show them as
# matrices instead of one long line. A zero RECIPE carries its shape the
# same way an array does, so y{g} says [T][N] as well. At T = 1 the shape
# is dropped: a dimension of 1 is noise, and the buffer reads better flat.
import numpy as np

from lineinfo_split.quantref import (dequant_e4m3_blocks, quantize_e4m3_blocks,
                                     round_to_bf16)

# token count per entry — T is a template argument in fp8_multi_gemv.cu.
SHAPES = {
    "fp8_multi_gemv_t1": 1,
    "fp8_multi_gemv_t4": 4,
    "fp8_multi_gemv_t8": 8,
}
# (N, K) per group — the same numbers as the constexprs in the .cu.
GROUPS = [(1536, 7168), (576, 7168), (4096, 1536), (7168, 2048)]
WARPS_PER_BLOCK = 8          # fp8_multi_gemv.cu: one warp per (group, row)
WARP = 32
SCALE_BLOCK = 128            # fp8_multi_gemv.cu: k values per ue8m0 scale
SEED = 20260819


def init_once():
    t = SHAPES[FUNCTION]
    rng = np.random.default_rng(SEED)
    args, expected = {}, {}
    for g, (n, k) in enumerate(GROUPS):
        # unit-gaussian tokens and 1/sqrt(K) weights, so outputs are near N(0, 1)
        x = round_to_bf16(rng.standard_normal((t, k), dtype=np.float32))
        w = rng.standard_normal((n, k), dtype=np.float32) / np.float32(np.sqrt(k))
        codes, scales = quantize_e4m3_blocks(w, SCALE_BLOCK)
        del w
        args[f"x{g}"] = x                            # float32, bf16-exact
        args[f"w{g}"] = codes                        # uint8 [N][K]
        args[f"s{g}"] = scales                       # uint8 [N][K/128]
        y_spec = {"fill": "zero", "n": t * n}         # recipe, token major
        if t > 1:
            y_spec["shape"] = [t, n]                 # the logical [T][N]
        args[f"y{g}"] = y_spec
        # the CPU reference: dequantize, then float32 dot products.
        # (x @ W.T) is [T][N], the same order the kernel writes y{g}.
        wq = dequant_e4m3_blocks(codes, scales, SCALE_BLOCK)
        expected[f"y{g}"] = (x @ wq.T).astype(np.float32).ravel()
        del wq

    blocks = sum((n + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK for n, _ in GROUPS)
    return {
        "args": args,
        "expected": expected,
        # must equal BLOCKS_TOTAL (1672) and THREADS in the .cu (static_assert)
        "grid": (blocks, 1, 1),
        "block": (WARP * WARPS_PER_BLOCK, 1, 1),
        "smem": 0,
        # every y is bf16: about 3 decimal digits, so a relative error near
        # 2**-9 = 0.2% is normal. 2e-2 is a 10x margin; the absolute half
        # covers outputs that land near zero.
        "atol": 2e-2, "rtol": 2e-2,
        "bench": True,
        "trace": {"warp": 0},
    }
