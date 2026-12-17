"""Reference: single-query softmax attention with GQA, float64, one kv head
at a time (no copy of K or V per q head)."""
import numpy as np


def decode_attention_gqa(args, p):
    q, k, v, _, B, S, HQ, HKV, scale = args
    G = HQ // HKV
    q = q.reshape(B, HKV, G, 128).astype(np.float64)
    k = k.reshape(B, S, HKV, 128)
    v = v.reshape(B, S, HKV, 128)
    o = np.empty((B, HKV, G, 128))
    for g in range(HKV):
        kg = k[:, :, g, :].astype(np.float64)             # [B, S, 128]
        s = np.einsum("bhd,bsd->bhs", q[:, g], kg) * scale
        s = np.exp(s - s.max(axis=2, keepdims=True))
        s /= s.sum(axis=2, keepdims=True)
        o[:, g] = np.einsum("bhs,bsd->bhd", s, v[:, :, g, :].astype(np.float64))
    return [o.reshape(-1)]
