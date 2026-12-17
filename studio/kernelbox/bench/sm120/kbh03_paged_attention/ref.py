"""Reference: single-query paged attention decode. Per batch row b, the
first seq_lens[b] tokens of the pages block_table[b, :cdiv(seq_lens[b],
P)] of kv_cache[num_blocks, P, Hkv, 2D] (K and V packed on the last dim),
GQA heads expanded, softmax(q k^T * scale) v in float64.

Adapted from KernelBench-Hard benchmarks/hard/problems-rtxpro6000/
03_paged_attention (reference.py, and the short-sequence mask probe of
src/eval/property_stress.py), rewritten in numpy.
github.com/Infatoshi/kernelbench.com at a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
import numpy as np

#: a finite trap value for KV slots no correct kernel reads (pages outside
#: the block table, slots past seq_lens): a kernel that loads and then
#: masks still passes, one that uses them does not
TRAP = 64.0


def kbh03_paged_attention(args, p):
    query, kv, bt, lens = args[:4]
    B, H, Hkv, D, P = p["B"], p["H"], p["Hkv"], p["D"], p["P"]
    pages = p["pages"]
    scale = 1.0 / np.sqrt(D)
    q = np.asarray(query, dtype=np.float64).reshape(B, H, D)
    kv = np.asarray(kv).reshape(-1, P, Hkv, 2 * D)
    bt = np.asarray(bt).reshape(B, pages)
    out = np.empty((B, H, D))
    g = H // Hkv
    for b in range(B):
        L = int(lens[b])
        n = -(-L // P)
        x = kv[bt[b, :n]].reshape(n * P, Hkv, 2 * D)[:L].astype(np.float64)
        k = np.repeat(x[..., :D], g, axis=1)            # (L, H, D)
        v = np.repeat(x[..., D:], g, axis=1)
        s = np.einsum("hd,lhd->hl", q[b], k) * scale
        s = np.exp(s - s.max(axis=1, keepdims=True))
        out[b] = np.einsum("hl,lhd->hd", s / s.sum(axis=1, keepdims=True), v)
    return [out.reshape(-1)]


def _trap_unread(kv, bt, lens, P):
    """Every KV slot no correct kernel reads holds TRAP: the pool pages
    outside the rows' tables, and the slots past seq_lens[b] in a row's
    last page and in its unused table entries."""
    used = np.zeros(kv.shape[0], dtype=bool)
    for b in range(bt.shape[0]):
        L = int(lens[b])
        n = -(-L // P)
        used[bt[b, :n]] = True
        tail = L - (n - 1) * P
        kv[bt[b, n - 1], tail:] = TRAP
    kv[~used] = TRAP


def trap(args, p, rng):
    """The args' random q, K and V, with ragged lengths (1..L, a random
    tail inside a page) and every slot a correct kernel never reads set to
    TRAP: a kernel that reads past seq_lens or outside the table fails."""
    B, Hkv, D, P, L = p["B"], p["Hkv"], p["D"], p["P"], p["L"]
    kv = np.asarray(args[1], dtype=np.float32).reshape(-1, P, Hkv, 2 * D).copy()
    bt = np.asarray(args[2]).reshape(B, p["pages"])
    lens = rng.integers(1, L + 1, size=B).astype(np.int32)
    _trap_unread(kv, bt, lens, P)
    return {"kv_cache": kv, "seq_lens": lens}


def mask_probe(args, p, rng):
    """KernelBench-Hard's short-sequence probe: lengths L / divisor plus a
    1..15 tail inside a page, q = 0 and K = 0 (every score equal), V = +1
    on the valid slots and -1 elsewhere: only an exact mask averages to
    exactly 1. Slots outside the tables hold TRAP."""
    B, Hkv, D, P, L = p["B"], p["Hkv"], p["D"], p["P"], p["L"]
    divisor = int(rng.integers(4, 33))
    tail0 = int(rng.integers(1, 16))
    stride = int(rng.integers(1, 8))
    lens = np.empty(B, dtype=np.int32)
    for b in range(B):
        tail = ((tail0 - 1 + b * stride) % 15) + 1
        n = max(1, L // (divisor + b * stride))
        lens[b] = max(1, min(L, n - (n % 16) + tail))
    kv = np.zeros((args[1].size // (P * Hkv * 2 * D), P, Hkv, 2 * D), dtype=np.float32)
    kv[..., D:] = -1.0
    bt = np.asarray(args[2]).reshape(B, p["pages"])
    for b in range(B):
        n = -(-int(lens[b]) // P)
        for j in range(n):
            valid = min(P, int(lens[b]) - j * P)
            kv[bt[b, j], :valid, :, D:] = 1.0
    used = np.zeros(kv.shape[0], dtype=bool)
    for b in range(B):
        used[bt[b, :-(-int(lens[b]) // P)]] = True
    kv[~used] = TRAP
    return {"query": np.zeros(args[0].size, dtype=np.float32), "kv_cache": kv,
            "seq_lens": lens}
