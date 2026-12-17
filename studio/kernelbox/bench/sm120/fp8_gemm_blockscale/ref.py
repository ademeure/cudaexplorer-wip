"""Reference: block-scaled FP8 GEMM in float64, one 128-wide k block at a
time (the scales change per block)."""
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


def fp8_gemm_blockscale(args, p):
    a, a_s, b, b_s, _, M, N, K = args
    KB = K // 128
    a = E4M3[a.reshape(M, K)]
    b = E4M3[b.reshape(N, K)]
    sa = 2.0 ** (a_s.reshape(M, KB).astype(np.float64) - 127)
    sb = 2.0 ** (b_s.reshape(N // 128, KB).astype(np.float64) - 127)
    sb = np.repeat(sb, 128, axis=0)                              # [N, KB]
    c = np.zeros((M, N))
    for kb in range(KB):
        ks = slice(kb * 128, kb * 128 + 128)
        c += (a[:, ks] @ b[:, ks].T) * sa[:, kb:kb + 1] * sb[None, :, kb]
    return [c.reshape(-1)]
