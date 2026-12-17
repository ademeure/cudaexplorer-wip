#!/usr/bin/env python3
"""Microbenchmarks for kernelbox IPC and GPU operation latencies: socket round trips, GPU sync, L2
flush and dispatch, plus checks that sync=False pipelines, that the flush evicts, and that reused
tensors skip re-SETUP. Each operation opens its own worker connection; the flush and sync=False
launches return before the GPU finishes, relying on stream order.

    python examples/dev/microbench.py
"""

import time
import torch
import kernelbox as kbox

def bench_wall(fn, warmup=50, iters=200, label="", print_result=True):
    """Wall-clock microbench -> sorted times in microseconds."""
    for _ in range(warmup):
        fn()
    times_us = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        times_us.append((time.perf_counter_ns() - t0) / 1e3)
    times_us.sort()
    n = len(times_us)
    mn  = times_us[0]
    p10 = times_us[n // 10]
    p50 = times_us[n // 2]
    p90 = times_us[9 * n // 10]
    if print_result:
        print(f"  {label:<52s}  min={mn:6.1f}us  p10={p10:6.1f}us"
              f"  p50={p50:6.1f}us  p90={p90:6.1f}us")
    return times_us


def bench_gpu(run_fn, session, warmup=20, iters=100, label="",
              flush=False, print_result=True):
    """GPU-event benchmark via start_timing/end_timing; inputs must be set up already."""
    for _ in range(warmup):
        if flush:
            session.l2_flush()
        run_fn()
        session.sync()
    times_ms = []
    for _ in range(iters):
        if flush:
            session.l2_flush()
        session.start_timing()
        run_fn()  # returns after the IPC ack, before the GPU is done
        elapsed = session.end_timing(sync=True)
        times_ms.append(elapsed)
    times_ms.sort()
    n = len(times_ms)
    mn  = times_ms[0]
    p50 = times_ms[n // 2]
    p90 = times_ms[9 * n // 10]
    if print_result:
        tag = " [cold]" if flush else " [warm]"
        print(f"  {label+tag:<52s}  min={mn:.4f}ms  p50={p50:.4f}ms  p90={p90:.4f}ms")
    return times_ms


SCALE_SRC = r"""
extern "C" __global__ void scale(const float *in0, float *out0, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out0[i] = in0[i] * 2.0f;
}
"""

print("=== Setup (inputs/VMM created once, reused across all benchmarks) ===")
print()

N_SMALL = 4096  # overhead-dominated
N_LARGE = 1 << 22  # 16 MiB: memory bandwidth and L2

x_small = torch.randn(N_SMALL, device="cuda")
x_large = torch.randn(N_LARGE, device="cuda")
x_alt   = torch.randn(N_SMALL, device="cuda")  # same size, different pointer

# Nonzero kernel_scratch_mib would prepend a scratch arg and break the kernel signature; the flush
# has its own 256 MiB scratch.
s = kbox.Session(kernel_source=SCALE_SRC)

# Set up now so timings exclude the first call.
_ = s(x_small)
s.sync()
print(f"  Session ready, VMM mappings established.")
print()

# 1. IPC round-trip overhead

print("=== 1. IPC round-trip latency (socket connect + send + recv) ===")
print("  These involve no GPU work (stream is idle). Pure Python↔worker IPC cost.\n")

bench_wall(lambda: s.sync(),
           label="sync() [idle stream]")

# end_timing(sync=False) leaves no orphaned timing state.
def _start_end_nosync():
    s.start_timing()
    s.end_timing(sync=False)

bench_wall(_start_end_nosync,
           label="start_timing + end_timing(sync=False) [2 round-trips]")

# On an idle stream: pure IPC and event cost.
def _start_end_sync():
    s.start_timing()
    s.end_timing(sync=True)

bench_wall(_start_end_sync,
           label="start_timing + end_timing(sync=True) [idle, 2 rt]")

print()

# 1b. Socket throughput

print("=== 1b. Socket throughput: noop() with varying payload ===")
print("  Config header is always 104 bytes. Extra payload tests send throughput.\n")

NOOP_ITERS = 10000
for payload in (0, 1024, 10240, 102400, 1024000):
    t0 = time.perf_counter()
    for _ in range(NOOP_ITERS):
        s.noop(payload_bytes=payload)
    wall_ms = (time.perf_counter() - t0) * 1000
    per_call = wall_ms / NOOP_ITERS * 1000
    total_bytes = (104 + payload + 8) * NOOP_ITERS  # header + payload + response
    bw_mbs = total_bytes / wall_ms / 1000
    label = f"noop({payload:>7d}B payload)"
    print(f"  {label:<30s}  per-call={per_call:7.1f}us  bw={bw_mbs:7.1f} MB/s")

print()

# 2. L2 flush overhead

print("=== 2. L2 flush overhead ===")
print("  l2_flush is ASYNCHRONOUS: GPU work is queued in-stream and CPU returns immediately.")
print("  Wall time is pure IPC overhead. Stream ordering ensures flush before next kernel.\n")

bench_wall(lambda: s.l2_flush(count=1),
           label="l2_flush(count=1) [memset+read (default), async]")
bench_wall(lambda: s.l2_flush(count=1, clean=True),
           label="l2_flush(count=1, clean=True) [memset+read, async]")
bench_wall(lambda: s.l2_flush(count=1, clean_only=True),
           label="l2_flush(clean_only=True) [read only, async]")
bench_wall(lambda: s.l2_flush(count=2),
           label="l2_flush(count=2) [2x memset, async]")

print()

# 3. Kernel dispatch latency

print("=== 3. Kernel dispatch latency (N=4096, trivially fast GPU work) ===")
print("  sync=True: full round-trip + GPU execution + sync.")
print("  sync=False: returns as soon as worker ACKs the launch (before GPU done).\n")

bench_wall(lambda: s(x_small, sync=True),
           label="kernel(sync=True) [IPC + GPU + sync]")
bench_wall(lambda: s(x_small, sync=False),
           label="kernel(sync=False) [IPC only, GPU runs in background]")

print()

# 4. Pipelining: with sync=False, N launches + 1 sync should cost about N x IPC + the
# GPU chain, not N x (IPC + GPU).

print("=== 4. Pipelining: N × async launches + sync() ===")
print("  Per-call cost should drop as N grows if GPU runs concurrently with IPC.\n")

for n in (1, 2, 4, 8, 16, 32):
    def _pipeline(n=n):
        for _ in range(n):
            s(x_small, sync=False)
        s.sync()
    times = bench_wall(_pipeline, warmup=30, iters=100,
                       label=f"pipeline({n:2d}×async + sync)", print_result=False)
    p50 = times[len(times) // 2]
    per = p50 / n
    print(f"  pipeline({n:2d}×async + sync):  p50={p50:6.1f}us  per-call={per:5.1f}us")

print()

# 5. VMM reuse: the same tensor skips the DtoD copy; another of the same size
# copies but does not re-SETUP.

print("=== 5. VMM / input reuse ===")
print("  Goal: same tensor → no copy, different same-size tensor → DtoD copy only,")
print("  never a full re-SETUP (which would be much more expensive).\n")

_ = s(x_small, sync=True)
bench_wall(lambda: s(x_small, sync=True),
           label="same tensor, repeated [no copy]")

_ = s(x_alt, sync=True)  # DtoD copy
bench_wall(lambda: s(x_alt, sync=True),
           label="different tensor, same size [DtoD copy]")

_ = s(x_small, sync=True)
bench_wall(lambda: s(x_small, sync=True),
           label="back to x_small [DtoD copy]")

print()

# 6. GPU time warm vs cold: 16 MiB exceeds typical L2s.

print("=== 6. GPU kernel time: warm vs cold L2 cache (N=4M, 16 MiB) ===")
print("  start_timing/end_timing measures GPU time only (IPC overhead excluded).")
print("  l2_flush is async but stream-ordered, so flush completes before kernel runs.\n")

_ = s(x_large, sync=True)
s.sync()

bench_gpu(lambda: s(x_large, sync=False), session=s, flush=False,
          label="scale 4M floats")
bench_gpu(lambda: s(x_large, sync=False), session=s, flush=True,
          label="scale 4M floats")

print()

# 7. benchmark() per iteration: flush, start, kernel, end = 4 round trips and 2 syncs.

print("=== 7. benchmark() method: wall-time per iteration ===")
print("  Small tensor (N=4096) so GPU work is negligible.")
print("  Shows cost of l2_flush and timing events per iteration.\n")

_ = s(x_small, sync=True)

configs = [
    dict(l2_flush=0, l2_flush_per_iter=0,
         label="no flush        [start+kernel+end = 3 IPC]"),
    dict(l2_flush=1, l2_flush_per_iter=0,
         label="pre-flush only  [start+kernel+end = 3 IPC]"),
    dict(l2_flush=1, l2_flush_per_iter=1,
         label="flush per iter  [flush+start+kernel+end = 4 IPC]"),
]

for cfg in configs:
    lbl = cfg.pop("label")
    t0  = time.perf_counter()
    r   = s.benchmark(x_small, warmup=20, iters=100, **cfg)
    wall_ms = (time.perf_counter() - t0) * 1000
    per_iter = wall_ms / 100
    print(f"  {lbl:<48s}  wall={wall_ms:6.1f}ms  per_iter={per_iter:5.2f}ms  "
          f"GPU p50={r['median_ms']:.4f}ms")

print()
print("Done.")
