"""Reference: FP8 e4m3 GEMM with a per-output-channel weight scale,
y = (x @ w^T) * w_scale[n] in float64 (x and w decoded from their e4m3
codes).

Adapted from KernelBench-Hard benchmarks/hard/problems-rtxpro6000/
01_fp8_gemm (reference.py), rewritten in numpy.
github.com/Infatoshi/kernelbench.com at a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
import numpy as np


def _e4m3_table():
    t = np.zeros(256)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            t[b] = np.nan
        elif e == 0:
            t[b] = s * m * 2.0 ** -9
        else:
            t[b] = s * (1 + m / 8) * 2.0 ** (e - 7)
    return t


E4M3 = _e4m3_table()


def kbh01_fp8_gemm(args, p):
    x, w, w_scale, _, M, N, K = args
    xd = E4M3[np.asarray(x).reshape(M, K)]
    wd = E4M3[np.asarray(w).reshape(N, K)]
    y = (xd @ wd.T) * np.asarray(w_scale, dtype=np.float64)[None, :]
    return [y.reshape(-1)]
