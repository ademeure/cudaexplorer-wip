"""Reference: the up-projection of a top-K MoE FFN with a fused SwiGLU,
out[r] = silu(x[r] @ Wg[e]) * (x[r] @ Wu[e]) for the rows r in
[offsets[e], offsets[e+1]) of each expert e. float32 products (bf16 inputs
are exact in f32; each expert is one BLAS call, ~7 s for the largest
shape's 6.6 TFLOP), returned as float64.

Adapted from KernelBench-Hard benchmarks/hard/problems-rtxpro6000/
06_sonic_moe_swiglu (reference.py, and the ragged-routing case of
src/eval/property_stress.py), rewritten in numpy.
github.com/Infatoshi/kernelbench.com at a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
import numpy as np


def kbh06_sonic_moe_swiglu(args, p):
    x, offs, wg, wu = args[:4]
    T, K, H, I, E = p["T"], p["K"], p["H"], p["I"], p["E"]
    x = np.asarray(x, dtype=np.float32).reshape(T * K, H)
    wg = np.asarray(wg, dtype=np.float32).reshape(E, H, I)
    wu = np.asarray(wu, dtype=np.float32).reshape(E, H, I)
    offs = np.asarray(offs).astype(np.int64)
    out = np.zeros((T * K, I))
    for e in range(E):
        a, b = int(offs[e]), int(offs[e + 1])
        if b <= a:
            continue
        g = x[a:b] @ wg[e]
        u = x[a:b] @ wu[e]
        out[a:b] = (g.astype(np.float64) / (1.0 + np.exp(-g.astype(np.float64)))) * u
    return [out.reshape(-1)]


def _offsets(counts):
    o = np.zeros(len(counts) + 1, dtype=np.int32)
    o[1:] = np.cumsum(counts)
    return o


def ragged(args, p, rng):
    """KernelBench-Hard's ragged-routing case: 1, 7, 63, 127, 129 or 257
    rows move from consecutive donor experts (each keeps one) onto one
    receiver, and every row after a prefix (at least 64 rows and 64 Ki
    elements, as upstream) is scaled x4..12. A
    kernel that sizes its grid or its tiles by balanced routing misses the
    receiver's extra rows; 9 of 16 upstream cells failed here."""
    T, K, E = p["T"], p["K"], p["E"]
    x = np.asarray(args[0], dtype=np.float32).reshape(T * K, -1).copy()
    counts = np.diff(np.asarray(args[1]).astype(np.int64))
    receiver = int(rng.integers(0, E))
    donor = int(rng.integers(0, E))
    if donor == receiver:
        donor = (donor + 1) % E
    remaining = min(int(rng.choice([1, 7, 63, 127, 129, 257])), int(counts.sum()) - E)
    moved = 0
    for step in range(E):
        d = (donor + step) % E
        if d == receiver:
            continue
        take = min(remaining, max(0, int(counts[d]) - 1))
        counts[d] -= take
        moved += take
        remaining -= take
        if not remaining:
            break
    counts[receiver] += moved
    # upstream's prefix: at least 64 rows and at least 64 Ki elements
    probe = -(-65536 // x.shape[1])
    prefix = min(max(64, probe, int(rng.choice([1, 16, 32, 64, 127]))), x.shape[0] - 1)
    x[prefix:] *= float(rng.integers(4, 13))
    return {"hidden": x, "expert_offsets": _offsets(counts)}


def skewed(args, p, rng):
    """Random routing: about a quarter of the experts get no rows, one
    expert gets about half of them, the rest split the remainder at random.
    Empty experts and an expert many tiles long in one launch."""
    T, K, E = p["T"], p["K"], p["E"]
    total = T * K
    w = rng.random(E)
    w[rng.random(E) < 0.25] = 0.0
    w[int(rng.integers(0, E))] = 0.0
    big = int(rng.integers(0, E))
    w[big] = 0.0
    counts = np.zeros(E, dtype=np.int64)
    counts[big] = total // 2
    rest = total - counts[big]
    if w.sum() > 0:
        counts += rng.multinomial(rest, w / w.sum())
    else:
        counts[big] += rest
    return {"expert_offsets": _offsets(counts)}
