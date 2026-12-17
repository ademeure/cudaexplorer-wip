#!/usr/bin/env python3
"""Benchmark ``kerneltools.quantize`` against the input-generation budget: it runs inside
``one_off_eval._generate_input`` on every case's critical path. Reports elements/sec, the share it
adds to generating the buffer, and the win over the retired argmin ``_q_e2m1`` (which materialized
``numel x 8`` floats).

    PYTHONPATH=python:../kerneltools/python python scripts/bench_quantize.py   # GPU + host
    PYTHONPATH=python:../kerneltools/python python scripts/bench_quantize.py --host-only
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time

# The median of this many timed reps after a warm-up: a mean is dragged by one scheduler hiccup,
# and the typical cost is what matters.
_REPS = 5


def _sync(torch, device):
    if device == "cuda":
        torch.cuda.synchronize()


def _time(fn, torch, device, *, iters=5, warmup=2):
    for _ in range(warmup):
        fn()
    _sync(torch, device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(torch, device)
    return (time.perf_counter() - t0) / iters


def bench_gpu(sizes, formats, dtype_name):
    import torch

    import kernelbox  # noqa: F401  (its import lends the SASS editor KernelBox's verbs, such as ab)
    from kerneltools import quantize as q

    if not torch.cuda.is_available():
        # Return False: a benchmark that silently measures nothing must not look green.
        print("no CUDA device — GPU benchmark SKIPPED (measured nothing)")
        return False
    device = "cuda"
    dtype = getattr(torch, dtype_name)
    print(f"\nGPU: {torch.cuda.get_device_name(0)}   dtype={dtype_name}")
    print(f"{'elems':>12} {'gen ms':>9} {'format':>10} {'xform ms':>9} "
          f"{'Gelem/s':>9} {'GB/s':>8} {'% of gen':>9}")
    for n in sizes:
        shape = (n // 4096, 4096) if n >= 4096 else (n,)
        gen = torch.Generator(device=device)

        def make():
            gen.manual_seed(11)
            return torch.randn(shape, device=device, generator=gen,
                               dtype=torch.float32).to(dtype)

        gen_s = _time(make, torch, device)
        x = make()
        nbytes = x.numel() * x.element_size()
        for fmt in formats:
            canon = q.normalize_transform({"format": fmt})
            try:
                q.apply_transform(x, canon)
            except ValueError as exc:
                print(f"{n:>12} {gen_s*1e3:>9.3f} {fmt:>10} skipped: {exc}")
                continue
            s = _time(lambda: q.apply_transform(x, canon), torch, device)
            print(f"{n:>12} {gen_s*1e3:>9.3f} {fmt:>10} {s*1e3:>9.3f} "
                  f"{n/s/1e9:>9.2f} {nbytes/s/1e9:>8.1f} "
                  f"{100.0*s/gen_s:>8.0f}%")

    # The trap this avoids: the argmin reference materializes numel x 8 floats.
    print("\nvs the argmin E2M1 reference (retired examples/blackwell/tasks.py):")
    _E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    def argmin_e2m1(x):
        s = torch.sign(x)
        lv = torch.tensor(_E2M1, device=x.device, dtype=x.dtype)
        idx = (x.abs().unsqueeze(-1) - lv).abs().argmin(dim=-1)
        return s * lv[idx]

    for n in sizes:
        x = torch.randn(n, device=device, dtype=torch.float32)
        canon = q.normalize_transform({"format": "fp8_e4m3"})
        mine = _time(lambda: q.apply_transform(x, canon), torch, device)
        try:
            torch.cuda.reset_peak_memory_stats()
            old = _time(lambda: argmin_e2m1(x), torch, device, iters=3)
            peak = torch.cuda.max_memory_allocated() / 2**20
        except torch.OutOfMemoryError:
            print(f"{n:>12}  argmin ref: CUDA OOM (numel x 8 temporaries)")
            torch.cuda.empty_cache()
            continue
        print(f"{n:>12}  argmin ref {old*1e3:>8.3f} ms (peak {peak:>7.0f} MiB) "
              f"vs searchsorted {mine*1e3:>7.3f} ms -> {old/mine:>5.1f}x")
        del x
        torch.cuda.empty_cache()


def bench_host(sizes, formats):
    import numpy as np

    from kerneltools import quantize as q

    print(f"\nHOST (numpy {np.__version__}, single-threaded searchsorted) — "
          f"median of {_REPS} timed reps after one warm-up")
    print(f"{'elems':>12} {'format':>10} {'xform ms':>9} {'Melem/s':>9} "
          f"{'min ms':>9}")
    for n in sizes:
        x = np.random.default_rng(3).standard_normal(
            (max(1, n // 4096), min(n, 4096))).astype(np.float32)
        for fmt in formats:
            canon = q.normalize_transform({"format": fmt})
            q.apply_transform(x, canon)          # warm-up, deliberately untimed
            ts = []
            for _ in range(_REPS):
                t0 = time.perf_counter()
                q.apply_transform(x, canon)
                ts.append(time.perf_counter() - t0)
            s = statistics.median(ts)
            # min beside the median: when they diverge the box was busy.
            print(f"{x.size:>12} {fmt:>10} {s*1e3:>9.3f} "
                  f"{x.size/s/1e6:>9.1f} {min(ts)*1e3:>9.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1048576,4194304,16777216,67108864")
    ap.add_argument("--formats", default="nvfp4,mxfp4,mxfp8,fp8_e4m3,bf16")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--host-only", action="store_true")
    ap.add_argument("--gpu-only", action="store_true")
    a = ap.parse_args(argv)
    sizes = [int(s) for s in a.sizes.split(",") if s]
    formats = [f for f in a.formats.split(",") if f]
    gpu_ran = True
    if not a.host_only:
        gpu_ran = bench_gpu(sizes, formats, a.dtype) is not False
    if not a.gpu_only:
        bench_host([min(s, 16 << 20) for s in sizes], formats)
    if not gpu_ran and a.gpu_only:
        # --gpu-only makes the GPU numbers the deliverable.
        print("FAIL: --gpu-only was asked for and no GPU benchmark ran",
              file=sys.stderr)
        return 2
    if not gpu_ran:
        print("\nNOTE: host numbers above are complete; the GPU half of this "
              "benchmark did not run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
