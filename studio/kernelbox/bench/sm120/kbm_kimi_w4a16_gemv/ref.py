"""Reference: W4A16 weight-only GEMM, out = x @ W in float64, where
W[k, n] = (q[k, n] - zeros[k // 128, n]) * scales[k // 128, n] and q is
the 4-bit code, two per byte along K (w_q[k // 2, n], even k in the low
nibble).

Adapted from KernelBench-Hard benchmarks/hard/problems-rtxpro6000/
07_w4a16_gemm (reference.py) and benchmarks/mega/problems/
02_kimi_linear_decode (QuantLinear), rewritten in numpy.
github.com/Infatoshi/kernelbench.com at a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
import numpy as np

GROUP = 128


def kbm_kimi_w4a16_gemv(args, p):
    x, w_q, scales, zeros, _, M, N, K = args
    x = np.asarray(x, dtype=np.float64).reshape(M, K)
    b = np.asarray(w_q, dtype=np.uint8).reshape(K // 2, N)
    s = np.asarray(scales, dtype=np.float64).reshape(K // GROUP, N)
    z = np.asarray(zeros, dtype=np.float64).reshape(K // GROUP, N)
    out = np.zeros((M, N))
    for g in range(K // GROUP):                   # one group of 128 k at a time
        blk = b[g * GROUP // 2:(g + 1) * GROUP // 2]
        q = np.empty((GROUP, N))
        q[0::2] = blk & 15
        q[1::2] = blk >> 4
        w = (q - z[g][None, :]) * s[g][None, :]
        out += x[:, g * GROUP:(g + 1) * GROUP] @ w
    return [out.reshape(-1)]
