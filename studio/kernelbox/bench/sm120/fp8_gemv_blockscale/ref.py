"""Reference: block-scaled FP8 GEMV in float64."""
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


def fp8_gemv_blockscale(args, p):
    x, w, ws, _, M, N, K = args
    x = x.reshape(M, K).astype(np.float64)
    w = w.reshape(N, K)
    scale = 2.0 ** (ws.reshape(N // 128, K // 128).astype(np.float64) - 127)
    y = np.empty((M, N))
    for nb in range(N // 128):                    # one 128-row weight block at a time
        wd = E4M3[w[nb * 128:(nb + 1) * 128]] * np.repeat(scale[nb], 128)[None, :]
        y[:, nb * 128:(nb + 1) * 128] = x @ wd.T
    return [y.reshape(-1)]
