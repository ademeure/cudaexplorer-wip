"""Reference: Kimi Delta Attention (KDA) forward, no initial or final
state, as its token recurrence in float64:

    S_t = S_{t-1} * exp(g_t)[:, None]          S[K, V] per (batch, head)
    S_t = S_t + beta_t k_t (v_t - k_t^T S_t)
    o_t = (q_t / sqrt(K))^T S_t

Upstream's reference is FLA's chunked form (naive_chunk_kda, chunk 64);
the recurrence computes the same o (to 1e-17 in float64 on random inputs).

Adapted from KernelBench-Hard benchmarks/hard/problems-rtxpro6000/
02_kda_cutlass (reference.py, after FLA's naive.py, MIT, fla-org/
flash-linear-attention; and the long-memory case of src/eval/
property_stress.py), rewritten in numpy.
github.com/Infatoshi/kernelbench.com at a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
import numpy as np

CHUNK = 64


def kbh02_kda_cutlass(args, p):
    q, k, v, g, beta = args[:5]
    B, T, H, K = p["B"], p["T"], p["H"], 128
    sh = (B, T, H, K)
    q = np.asarray(q, dtype=np.float64).reshape(sh) * K ** -0.5
    k = np.asarray(k, dtype=np.float64).reshape(sh)
    v = np.asarray(v, dtype=np.float64).reshape(sh)
    g = np.exp(np.asarray(g, dtype=np.float64).reshape(sh))
    beta = np.asarray(beta, dtype=np.float64).reshape(B, T, H)
    S = np.zeros((B, H, K, K))
    o = np.empty((B, T, H, K))
    for t in range(T):
        S *= g[:, t, :, :, None]
        kt = k[:, t]
        pred = np.einsum("bhk,bhkv->bhv", kt, S)
        S += (beta[:, t, :, None, None] * kt[..., None]) * (v[:, t] - pred)[:, :, None, :]
        o[:, t] = np.einsum("bhk,bhkv->bhv", q[:, t], S)
    return [o.reshape(-1)]


def long_memory(args, p, rng):
    """KernelBench-Hard's long-memory case: k a +-0.04 sign pattern
    (channel parity x chunk parity), q zero on the first 6..8 chunks and x8
    to x10 after, v x8 to x10 on that prefix and zero after, a constant
    decay (g = -0.002..-0.004) and a constant beta (0.75..0.85). The
    output after the split reads what the prefix wrote through every chunk
    boundary; withdrawn upstream cells overflowed here (1e5 to 1e24)."""
    B, T, H, K = p["B"], p["T"], p["H"], 128
    sh = (B, T, H, K)
    chunks = T // CHUNK
    split = min(max(1, int(rng.integers(6, 9))), max(1, chunks - 1)) * CHUNK
    kv = int(rng.integers(35, 51)) / 1000.0
    qs = int(rng.integers(800, 1001)) / 100.0
    vs = int(rng.integers(800, 1001)) / 100.0
    decay = int(rng.integers(2000, 4001)) / 1e6
    bt = int(rng.integers(75, 86)) / 100.0
    q = np.asarray(args[0], dtype=np.float32).reshape(sh).copy()
    v = np.asarray(args[2], dtype=np.float32).reshape(sh).copy()
    chan = np.where(np.arange(K) % 2 == 0, 1.0, -1.0)
    tok = np.where(np.arange(T) // CHUNK % 2 == 0, 1.0, -1.0)
    k = np.broadcast_to(tok[None, :, None, None] * chan[None, None, None, :] * kv,
                        sh).astype(np.float32).copy()
    q[:, :split] = 0
    q[:, split:] *= qs
    v[:, :split] *= vs
    v[:, split:] = 0
    k[:, :1] *= 0.05
    return {"q": q, "k": k, "v": v, "g": np.full(sh, -decay, dtype=np.float32),
            "beta": np.full((B, T, H), bt, dtype=np.float32)}
