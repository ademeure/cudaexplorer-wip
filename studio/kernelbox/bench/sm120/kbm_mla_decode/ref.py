"""Reference: one MLA (multi-head latent attention) layer decoding one
token over its latent cache, in float64, with upstream's bf16 rounding
points (MLA.step).

x[2304] (the RMS-normed hidden) -> o[2304]; the cache [ctx + 1, 576]
bf16 holds per row the latent c_kv[512] and the roped k_rope[64]: rows
< ctx are the history, the step writes row ctx (position pos = ctx).

    q = bf16(x @ Wq) [32, 192];  kv = bf16(x @ Wkv_a) [576]
    q_rope = bf16(rope(q[:, 128:], pos));  k_rope = bf16(rope(kv[512:], pos))
    cache[ctx] = [kv[:512], k_rope]
    kvb = bf16(cache[:, :512] @ Wkv_b) [ctx + 1, 32, 256]   (k_nope | v)
    s[l, h] = (q[h, :128] . kvb[l, h, :128] + q_rope[h] . cache[l, 512:])
              * 192^-0.5
    o[h] = sum_l softmax_l(s)[l, h] kvb[l, h, 128:]
    o = bf16(bf16(o) @ Wo)

RoPE (theta 1e4, 64 dims) rotates interleaved pairs (2i, 2i + 1) by
pos * theta^(-2i / 64). Wq|Wkv_a is one AWQ triple of N = 6720 (q's 6144
columns, then kv_a's 576); kv_b's 8192 columns are per head 128 of k_nope
then 128 of v. A W4A16 weight is upstream's bf16(bf16(code - zero) *
scale); a kernel that dequantizes exactly ((code - zero) * scale in f32)
is just as right, and the tolerances admit both. A kernel may absorb kv_b
(q . W_kb^T against the latent cache, then W_vb on the
weighted latent sum): the check is on the outputs.

Adapted from KernelBench-Mega benchmarks/mega/problems/
02_kimi_linear_decode (reference.py: MLA, _apply_rope, QuantLinear),
rewritten in numpy.
github.com/Infatoshi/kernelbench.com at a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
import numpy as np

D, H, NOPE, ROPE, VH, LORA = 2304, 32, 128, 64, 128, 512
GROUP = 128
THETA = 10000.0
#: rows of the latent cache the reference projects through kv_b at once
BLOCK = 2048


def bf16(x):
    """Round to the nearest bf16 (ties to even), exactly from float64."""
    x = np.asarray(x, dtype=np.float64)
    m, e = np.frexp(x)
    with np.errstate(invalid="ignore"):
        r = np.ldexp(np.rint(m * 256.0), e - 8)
    return np.where(np.isfinite(x), r, x)


def dequant(w_q, scales, zeros, k, n):
    """A W4A16 triple's weights [k, n] as upstream's dequant makes them:
    bf16(bf16(code - zero) * scale) (bf16 tensor arithmetic)."""
    b = np.asarray(w_q, dtype=np.uint8).reshape(k // 2, n)
    q = np.empty((k, n))
    q[0::2] = b & 15
    q[1::2] = b >> 4
    s = np.repeat(np.asarray(scales, dtype=np.float64).reshape(k // GROUP, n), GROUP, 0)
    z = np.repeat(np.asarray(zeros, dtype=np.float64).reshape(k // GROUP, n), GROUP, 0)
    return bf16(bf16(q - z) * s)


def rope(v, pos):
    """Rotate interleaved pairs of the last axis (64 wide) to position pos,
    in float32 like upstream's _rope_cossin / _apply_rope."""
    inv = 1.0 / (np.float32(THETA) ** (np.arange(0, ROPE, 2, dtype=np.float32)
                                      / np.float32(ROPE)))
    ang = (np.float32(pos) * inv).astype(np.float32)
    cos, sin = np.cos(ang).astype(np.float64), np.sin(ang).astype(np.float64)
    ev, od = v[..., 0::2], v[..., 1::2]
    out = np.empty_like(v)
    out[..., 0::2] = ev * cos - od * sin
    out[..., 1::2] = od * cos + ev * sin
    return out


def mla_step(x, wqa, wkvb, wo, cache, ctx):
    """One MLA step on float64 arrays: cache is [ctx + 1, 576] (row ctx is
    overwritten). Returns (o [2304], the new cache)."""
    proj = bf16(x @ wqa)
    q = proj[:H * (NOPE + ROPE)].reshape(H, NOPE + ROPE)
    kv = proj[H * (NOPE + ROPE):]
    q_nope = q[:, :NOPE]
    q_rope = bf16(rope(q[:, NOPE:], ctx))
    cache = cache.copy()
    cache[ctx, :LORA] = kv[:LORA]
    cache[ctx, LORA:] = bf16(rope(kv[LORA:], ctx))
    L = ctx + 1
    scale = (NOPE + ROPE) ** -0.5
    wkvb = wkvb.reshape(LORA, H, NOPE + VH)
    wk = np.ascontiguousarray(wkvb[:, :, :NOPE]).reshape(LORA, H * NOPE)
    wv = np.ascontiguousarray(wkvb[:, :, NOPE:]).reshape(LORA, H * VH)
    s = np.empty((L, H))
    for b in range(0, L, BLOCK):
        k_nope = bf16(cache[b:b + BLOCK, :LORA] @ wk).reshape(-1, H, NOPE)
        s[b:b + BLOCK] = ((k_nope * q_nope[None]).sum(axis=2)
                          + cache[b:b + BLOCK, LORA:] @ q_rope.T) * scale
    p = np.exp(s - s.max(axis=0))
    p /= p.sum(axis=0)
    o = np.zeros((H, VH))
    for b in range(0, L, BLOCK):
        v = bf16(cache[b:b + BLOCK, :LORA] @ wv).reshape(-1, H, VH)
        o += (p[b:b + BLOCK, :, None] * v).sum(axis=0)
    out = bf16(bf16(o.reshape(H * VH)) @ wo)
    return out, cache


def kbm_mla_decode(args, p):
    (x, w_q, scales, zeros, kvb_w_q, kvb_scales, kvb_zeros, o_w_q, o_scales, o_zeros,
     cache, _o, _ws, ctx) = args
    ctx = int(ctx)
    nq = H * (NOPE + ROPE) + LORA + ROPE
    out, cache2 = mla_step(
        np.asarray(x, dtype=np.float64).reshape(D),
        dequant(w_q, scales, zeros, D, nq),
        dequant(kvb_w_q, kvb_scales, kvb_zeros, LORA, H * (NOPE + VH)),
        dequant(o_w_q, o_scales, o_zeros, H * VH, D),
        np.asarray(cache, dtype=np.float64).reshape(ctx + 1, LORA + ROPE), ctx)
    return [out, cache2.reshape(-1)]
