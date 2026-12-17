"""Reference: one KDA (Kimi Delta Attention) layer decoding one token, in
float64, with upstream's bf16 rounding points (KDA.step).

x[2304] (the RMS-normed hidden) -> o[2304], and the state updated in
place: S[32, 128, 128] f32 and the three short-conv windows [3, 3, 4096]
bf16 (q, k, v; oldest row first).

    q, k, v, g = bf16(x @ Wq), bf16(x @ Wk), bf16(x @ Wv), bf16(x @ Wg)
    win = [conv[i], q|k|v]  (4 rows);  conv[i] <- win[1:]
    q, k, v = bf16(silu(sum_t win[t] * conv_w[i][:, t]))   (q also * 128^-0.5)
    g = -softplus(g);  beta = sigmoid(bf16(x @ beta_w))
    S = S * exp(g)[:, :, None];  pred = sum_i S[h, i, :] k[h, i]
    S += beta[h] k[h, i] (v[h, :] - pred[h, :]);  o = sum_i S[h, i, :] q[h, i]
    o = bf16(bf16(o) @ Wo)

Wq|Wk|Wv|Wg is one AWQ triple of N = 16384 (four 4096-column blocks, in
that order); Wo is one of K = 4096. A W4A16 weight is upstream's
bf16(bf16(code - zero) * scale); a kernel that dequantizes exactly
((code - zero) * scale in f32) is just as right, and the tolerances admit
both.

Adapted from KernelBench-Mega benchmarks/mega/problems/
02_kimi_linear_decode (reference.py: KDA, QuantLinear), rewritten in numpy.
github.com/Infatoshi/kernelbench.com at a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
import numpy as np

D, H, DK, C = 2304, 32, 128, 4096
GROUP = 128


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


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus(x):
    # torch's: x itself above the threshold 20
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def kda_step(x, wqkvg, beta_w, conv_w, wo, S, conv):
    """One KDA step on float64 arrays. Returns (o, S, conv) (new arrays)."""
    proj = bf16(x @ wqkvg)                        # q | k | v | g, bf16
    qkv = proj[:3 * C].reshape(3, C)
    win = np.concatenate([conv, qkv[:, None, :]], axis=1)   # [3, 4, C]
    taps = np.transpose(conv_w, (0, 2, 1))                   # [3, 4, C]
    act = bf16(silu((win * taps).sum(axis=1)))               # [3, C]
    q = act[0].reshape(H, DK) * DK ** -0.5
    k = act[1].reshape(H, DK)
    v = act[2].reshape(H, DK)
    g = -softplus(proj[3 * C:]).reshape(H, DK)
    beta = 1.0 / (1.0 + np.exp(-bf16(x @ beta_w)))
    S = S * np.exp(g)[:, :, None]
    pred = np.einsum("hij,hi->hj", S, k)
    S = S + beta[:, None, None] * k[:, :, None] * (v - pred)[:, None, :]
    o = np.einsum("hij,hi->hj", S, q).reshape(H * DK)
    out = bf16(bf16(o) @ wo)
    return out, S, win[:, 1:, :]


def kbm_kda_decode_step(args, p):
    (x, w_q, scales, zeros, beta_w, conv_w, o_w_q, o_scales, o_zeros,
     S, conv, _o, _ws) = args
    f = lambda a: np.asarray(a, dtype=np.float64)
    out, S2, conv2 = kda_step(
        f(x).reshape(D), dequant(w_q, scales, zeros, D, 4 * C),
        f(beta_w).reshape(D, H), f(conv_w).reshape(3, C, 4),
        dequant(o_w_q, o_scales, o_zeros, C, D),
        f(S).reshape(H, DK, DK), f(conv).reshape(3, 3, C))
    return [out, S2.reshape(-1), conv2.reshape(-1)]
