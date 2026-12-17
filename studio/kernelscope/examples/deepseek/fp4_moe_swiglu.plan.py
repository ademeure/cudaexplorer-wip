FUNCTION = "fp4_moe_swiglu_e6"
# KernelScope plan TEMPLATE for fp4_moe_swiglu.cu (docs/LAUNCH_PLAN.md).
#
# The first line names the entry this plan launches. install.py rewrites it,
# one plan per expert count, so both entries share this one file.
#
# What it feeds the kernel (H = 4096, D = 2048, E experts). The weight
# buffers are handed over with their LOGICAL 3-D shape, so the values and
# H5 panes show one expert at a time instead of one long line. The bytes are
# the same either way: a reshape does not move them.
#   x        bf16      [H]              float32 values that are bf16-exact
#   w_gate   e2m1 u8   [E][D][H/2]      PACKED FP4, even h in the LOW nibble
#   s_gate   ue8m0 u8  [E][D][H/32]     one power-of-two scale per 32 h
#   w_up / s_up : the same shapes
#   w_down   e2m1 u8   [E][H][D/2]
#   s_down   ue8m0 u8  [E][H][D/32]
#   rw       f32       [E]              routing weights, sum to 1
#   acc      f32       [H]              scratch, zero RECIPE
#   counter  u32       [1]              scratch, zero RECIPE
#   y        bf16      [H]              output, zero RECIPE
#
# acc and counter are given as zero recipes, so no bytes are uploaded for
# them. The kernel ZEROES both again before it exits, so a benchmark that
# launches it many times stays correct. Both are in `expected`, with an
# EXACT tolerance: the reset writes zeros, it does not approximate them.
import numpy as np

from lineinfo_split.quantref import (dequant_e2m1_blocks,
                                     quantize_e2m1_blocks, round_to_bf16,
                                     silu)

# expert count per entry — E is a template argument in fp4_moe_swiglu.cu.
SHAPES = {
    "fp4_moe_swiglu_e6": 6,
    "fp4_moe_swiglu_e2": 2,
}
H = 4096                     # model hidden size (same constexpr in the .cu)
D = 2048                     # expert hidden size
SCALE_BLOCK = 32             # values per ue8m0 scale
ROWS_PER_BLOCK = 8           # hidden rows per CUDA block
WARP = 32
WARPS_PER_BLOCK = 8
SAMPLE_ROWS = 1024           # the sample that is quantized FOR REAL is
SAMPLE_COLS = 2048           # 2 M values, so the pool holds 65536 blocks
SEED = 20260819


def _fp4_block_pool(rng, sigma):
    """Really quantize a small gaussian sample -> a pool of whole FP4 BLOCKS.

    Quantizing all 50 million weights of this plan costs several seconds,
    and the whole evaluation must stay well inside ten seconds. So one
    modest sample goes through the real quantizer (2 M values, about 0.05 s)
    and the big matrices are drawn from what comes out.

    The pool keeps each block's 16 packed bytes TOGETHER with its ue8m0
    scale, and `_fp4_weights` draws whole blocks. That reproduces the real
    JOINT distribution of codes and scales, so the dequantized weights come
    out with the standard deviation `sigma` asks for — measured within 0.5%.

    Drawing codes and scales apart does not work. The scales of gaussian
    blocks sit on one power of two: measured {119: 1.2%, 120: 90.4%,
    121: 8.4%} for sigma = 1/sqrt(4096). Drawing them 50/50 over two codes
    makes the weights 1.65x too big.
    """
    sample = (rng.standard_normal((SAMPLE_ROWS, SAMPLE_COLS), dtype=np.float32)
              * np.float32(sigma))
    packed, scales = quantize_e2m1_blocks(sample, SCALE_BLOCK)
    return packed.reshape(-1, SCALE_BLOCK // 2), scales.reshape(-1)


def _fp4_weights(rng, rows, cols, sigma):
    """Packed FP4 codes and ue8m0 scales for a [rows][cols] weight matrix.

    One block of `SCALE_BLOCK` values is drawn at a time out of the pool
    above, codes and scale together.
    """
    pool_bytes, pool_scales = _fp4_block_pool(rng, sigma)
    idx = rng.integers(0, pool_scales.size,
                       size=(rows, cols // SCALE_BLOCK), dtype=np.int32)
    return pool_bytes[idx].reshape(rows, cols // 2), pool_scales[idx]


def init_once():
    e = SHAPES[FUNCTION]
    rng = np.random.default_rng(SEED)

    x = round_to_bf16(rng.standard_normal(H, dtype=np.float32))
    w_gate, s_gate = _fp4_weights(rng, e * D, H, 1.0 / np.sqrt(H))
    w_up, s_up = _fp4_weights(rng, e * D, H, 1.0 / np.sqrt(H))
    w_down, s_down = _fp4_weights(rng, e * H, D, 1.0 / np.sqrt(D))

    # the expert axis is real, so the buffers carry it. Row major already
    # puts expert i first, so this reshape only renames the bytes.
    w_gate = w_gate.reshape(e, D, H // 2)
    s_gate = s_gate.reshape(e, D, H // SCALE_BLOCK)
    w_up = w_up.reshape(e, D, H // 2)
    s_up = s_up.reshape(e, D, H // SCALE_BLOCK)
    w_down = w_down.reshape(e, H, D // 2)
    s_down = s_down.reshape(e, H, D // SCALE_BLOCK)

    # routing weights: a softmax over E logits, so they are positive and
    # sum to 1 — what a real router hands the expert block.
    logits = rng.standard_normal(e, dtype=np.float32)
    rw = np.exp(logits - logits.max())
    rw = (rw / rw.sum()).astype(np.float32)

    # the CPU reference, one expert at a time so the float32 copies stay small
    y = np.zeros(H, dtype=np.float32)
    for i in range(e):
        wg = dequant_e2m1_blocks(w_gate[i], s_gate[i], SCALE_BLOCK)
        wu = dequant_e2m1_blocks(w_up[i], s_up[i], SCALE_BLOCK)
        hid = silu(wg @ x) * (wu @ x)             # [D], float32 all through
        del wg, wu
        wd = dequant_e2m1_blocks(w_down[i], s_down[i], SCALE_BLOCK)
        y += rw[i] * (wd @ hid)
        del wd

    return {
        "args": {
            "x": x,
            "w_gate": w_gate, "s_gate": s_gate,
            "w_up": w_up, "s_up": s_up,
            "w_down": w_down, "s_down": s_down,
            "rw": rw,
            "acc": {"fill": "zero", "n": H},        # scratch, recipe
            "counter": {"fill": "zero", "n": 1},    # scratch, recipe
            "y": {"fill": "zero", "n": H},
        },
        # The last block resets BOTH scratch buffers before it exits
        # (fp4_moe_swiglu.cu: `acc[n] = 0.0f` and `*counter = 0u`), so both
        # come back all zeros. That is a real check that the reset ran.
        "expected": {"y": y,
                     "acc": np.zeros(H, dtype=np.float32),
                     "counter": np.zeros(1, dtype=np.uint32)},
        # y is an approximation; the scratch reset is not. The contract says
        # EXACT zeros, so acc and counter are judged with no tolerance at
        # all, not with the bf16 tolerance below.
        "tol": {"acc": {"atol": 0.0, "rtol": 0.0},
                "counter": {"atol": 0.0, "rtol": 0.0}},
        # must equal E * BLOCKS_PER_EXPERT and THREADS in the .cu (static_assert)
        "grid": (e * (D // ROWS_PER_BLOCK), 1, 1),
        "block": (WARP * WARPS_PER_BLOCK, 1, 1),
        "smem": 0,
        # y is bf16: about 3 decimal digits, so a relative error near
        # 2**-9 = 0.2% is normal. The float32 atomics add a second, much
        # smaller error (about 2e-4 over the 1536 partial sums per element).
        # 2e-2 leaves a 10x margin; the absolute half covers outputs near zero.
        "atol": 2e-2, "rtol": 2e-2,
        "bench": True,
        "trace": {"warp": 0},
    }
