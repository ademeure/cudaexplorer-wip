"""Reference: softmax along each row, computed in float64."""
import numpy as np


def softmax_vocab(args, p):
    x, _, T, V = args
    x = x.reshape(T, V)
    y = np.empty((T, V))
    for r0 in range(0, T, 64):                    # 64 rows at a time
        xr = x[r0:r0 + 64].astype(np.float64)
        e = np.exp(xr - xr.max(axis=1, keepdims=True))
        y[r0:r0 + 64] = e / e.sum(axis=1, keepdims=True)
    return [y.reshape(-1)]
