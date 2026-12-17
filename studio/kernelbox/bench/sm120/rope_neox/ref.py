"""Reference: NeoX-style rotary embedding in float64, into new buffers."""
import numpy as np


def _rotate(x, cos, sin):
    x1, x2 = x[..., :64], x[..., 64:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def rope_neox(args, p):
    pos, q, k, cs, _qo, _ko, T, HQ, HK = args
    cs = cs.reshape(-1, 128)
    q, k = q.reshape(T, HQ, 128), k.reshape(T, HK, 128)
    qo, ko = np.empty(q.shape), np.empty(k.shape)
    for t0 in range(0, T, 1024):                  # 1024 tokens at a time
        c = cs[pos[t0:t0 + 1024].astype(np.int64)].astype(np.float64)
        cos, sin = c[:, None, :64], c[:, None, 64:]
        qo[t0:t0 + 1024] = _rotate(q[t0:t0 + 1024].astype(np.float64), cos, sin)
        ko[t0:t0 + 1024] = _rotate(k[t0:t0 + 1024].astype(np.float64), cos, sin)
    return [qo.reshape(-1), ko.reshape(-1)]
