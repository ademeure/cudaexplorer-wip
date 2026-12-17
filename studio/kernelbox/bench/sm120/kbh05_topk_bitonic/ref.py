"""Reference: top-k over the last dim (torch.topk(x, k, largest=True,
sorted=True)), values descending, ties to the lower index.

Adapted from KernelBench-Hard benchmarks/hard/problems-rtxpro6000/
05_topk_bitonic (reference.py, and the clustered-maxima case of
src/eval/property_stress.py), rewritten in numpy.
github.com/Infatoshi/kernelbench.com at a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
import numpy as np


def kbh05_topk_bitonic(args, p):
    x = args[0]
    B, N, K = p["B"], p["N"], p["K"]
    x = np.asarray(x, dtype=np.float32).reshape(B, N)
    pos = np.broadcast_to(np.arange(N), (B, N))
    # descending value, then ascending index; any tie order passes the
    # index check (topk_gather), this one is the strict reading
    order = np.lexsort((pos, -x), axis=1)[:, :K]
    vals = np.take_along_axis(x, order, axis=1)
    return [vals.reshape(-1), order.astype(np.int64).reshape(-1)]


def clustered(args, p, rng):
    """KernelBench-Hard's clustered-maxima case: every row is one constant
    baseline (0.5 to 1.5) except a contiguous run of k + 1..32 descending
    spikes (baseline + 1 down to baseline + 0.25) at a random offset inside
    one 1024-wide partition. A kernel that prunes a partition by a sample,
    or assumes the maxima are spread out, misses them."""
    B, N, K = p["B"], p["N"], p["K"]
    extra = int(rng.integers(1, 33))
    base = float(rng.integers(2, 7)) / 4.0
    spikes = min(N, K + extra)
    part = min(1024, N)
    parts = max(1, N // part)
    start = int(rng.integers(0, parts)) * part
    start += int(rng.integers(0, max(1, part - spikes + 1)))
    x = np.full((B, N), base, dtype=np.float32)
    x[:, start:start + spikes] = np.linspace(base + 1.0, base + 0.25, spikes,
                                             dtype=np.float32)
    return {"x": x}
