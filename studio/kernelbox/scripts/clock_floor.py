"""The clocks to fix a dedicated GPU at, measured on it (docs/FIXED_CLOCKS.md "Choosing the values").

    python clock_floor.py [--mma-s 60] [--other-s 10]          # measure, then recommend
    python clock_floor.py --check [--other-s 10]               # after the lock: did it hold?

It runs three loads on CUDA device 0 (a bf16 tensor-core MMA loop, the heaviest; an FFMA loop; a
DRAM copy), each its own small kernel compiled here with NVRTC, so it needs no cuBLAS (the GPU
install's torch has none). A thread samples NVML every 20 ms on the same board, found by UUID:
SM and memory clock, power, temperature and the clocks-event reasons. The recommendation is
kernelbox.clock_lock.recommend_lock: the highest supported SM clock at or below the heaviest
load's 10th-percentile clock, and the top memory clock. --check runs the loads again and says
whether every sample sat inside the lock KernelBox reads. It reads only and never sets a clock:
the admin locks them as root. One JSON document goes to stdout. Needs cuda-python, pynvml and
kernelbox (a GPU install's venv has them).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import threading
import time

from kernelbox.clock_lock import declared, judge, percentile, read_signals, recommend_lock

SAMPLE_S = 0.02
SETTLE_S = 2.0
LAUNCH_S = 0.05                 # aim for each launch to take about this long
REASONS = {0x1: "gpu_idle", 0x2: "applications_clocks", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
           0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake"}

SRC = r"""
extern "C" __global__ void mma_burn(float *out, int iters) {
    // four independent m16n8k16 bf16 chains per warp keep the tensor pipe full
    unsigned a = 0x3f803f80u, b = 0x3f803f80u;      // bf16 pairs of 1.0
    float c[4][4] = {};
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int k = 0; k < 4; ++k)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
                         : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
    }
    float s = 0.f;
    for (int k = 0; k < 4; ++k) s += c[k][0] + c[k][1] + c[k][2] + c[k][3];
    if (s == 1.2345f) out[0] = s;                    // keeps the loop alive, never true
}
extern "C" __global__ void ffma_burn(float *out, int iters) {
    float x[8];
    for (int k = 0; k < 8; ++k) x[k] = threadIdx.x + k;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = fmaf(x[k], 0.9999f, 0.5f);
    }
    float s = 0.f;
    for (int k = 0; k < 8; ++k) s += x[k];
    if (s == 1.2345f) out[0] = s;
}
extern "C" __global__ void copy_burn(const float4 *src, float4 *dst, unsigned long long n) {
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x)
        dst[i] = src[i];
}
"""


def _ok(res):
    err, *rest = res if isinstance(res, tuple) else (res,)
    if int(err) != 0:
        raise RuntimeError(f"CUDA call failed: {err}")
    return rest[0] if len(rest) == 1 else rest


class Gpu:
    """CUDA device 0 through the driver API, its UUID, and the three loads, compiled once."""

    def __init__(self):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc
        self.cu = cu
        _ok(cu.cuInit(0))
        self.dev = _ok(cu.cuDeviceGet(0))
        attr = cu.CUdevice_attribute
        major = _ok(cu.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, self.dev))
        minor = _ok(cu.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, self.dev))
        self.sms = _ok(cu.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, self.dev))
        raw = bytes(_ok(cu.cuDeviceGetUuid(self.dev)).bytes)
        h = raw.hex()
        self.uuid = f"GPU-{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"
        _ok(cu.cuCtxSetCurrent(_ok(cu.cuDevicePrimaryCtxRetain(self.dev))))
        prog = _ok(nvrtc.nvrtcCreateProgram(SRC.encode(), b"burn.cu", 0, [], []))
        opts = [f"--gpu-architecture=sm_{major}{minor}".encode()]
        if int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) != 0:
            size = _ok(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC: " + log.decode(errors="replace")[-2000:])
        cubin = b" " * _ok(nvrtc.nvrtcGetCUBINSize(prog))
        _ok(nvrtc.nvrtcGetCUBIN(prog, cubin))
        mod = _ok(cu.cuModuleLoadData(cubin))
        self.fn = {n: _ok(cu.cuModuleGetFunction(mod, n.encode()))
                   for n in ("mma_burn", "ffma_burn", "copy_burn")}
        self.n4 = 512 * 2 ** 20 // 16                 # 512 MiB of float4 each way
        self.src = _ok(cu.cuMemAlloc(self.n4 * 16))
        self.dst = _ok(cu.cuMemAlloc(self.n4 * 16))
        self.out = _ok(cu.cuMemAlloc(4))

    def launch(self, name: str, iters: int) -> float:
        cu = self.cu
        if name == "copy_burn":
            args = ((self.src, self.dst, self.n4), (None, None, ctypes.c_ulonglong))
        else:
            args = ((self.out, iters), (None, ctypes.c_int))
        t0 = time.monotonic()
        _ok(cu.cuLaunchKernel(self.fn[name], self.sms * 4, 1, 1, 256, 1, 1, 0, 0, args, 0))
        _ok(cu.cuCtxSynchronize())
        return time.monotonic() - t0

    def work(self, name: str):
        """A callable that runs ``name`` for about LAUNCH_S per call (the iterations calibrated)."""
        iters = 1 << 10
        if name != "copy_burn":
            while self.launch(name, iters) < LAUNCH_S / 4 and iters < 1 << 30:
                iters *= 4
        return lambda: self.launch(name, iters)


def supported(N, h) -> dict:
    out = {}
    for mem in N.nvmlDeviceGetSupportedMemoryClocks(h):
        out[int(mem)] = sorted(int(g) for g in N.nvmlDeviceGetSupportedGraphicsClocks(h, mem))
    return out


def sample_while(N, h, work, seconds: float) -> "tuple[list, str | None]":
    """The samples taken while ``work`` ran for ``seconds``, and why sampling stopped early (an
    NVML error kills only the sampling thread, so it is caught and reported, never lost)."""
    rows, stop, failed = [], threading.Event(), []

    def poll():
        t0 = time.monotonic()
        try:
            while not stop.is_set():
                rows.append({"t": round(time.monotonic() - t0, 3),
                             "sm": N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM),
                             "mem": N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM),
                             "w": round(N.nvmlDeviceGetPowerUsage(h) / 1000.0, 1),
                             "c": N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU),
                             "why": int(N.nvmlDeviceGetCurrentClocksEventReasons(h))})
                stop.wait(SAMPLE_S)
        except Exception as exc:                        # noqa: BLE001  (reported with the load)
            failed.append(f"{type(exc).__name__}: {exc}"[:200])
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        work()
    stop.set()
    th.join(2)
    return rows, (failed[0] if failed else None)


def summary(rows: list, seconds: float = 0.0, error: "str | None" = None) -> dict:
    settled = [r for r in rows if r["t"] >= SETTLE_S] or rows
    # a sampler that stopped early (an error, or starved) leaves the load unwatched
    want = max(1, int((seconds - SETTLE_S) / SAMPLE_S * 0.25))
    short = error or (f"{len(settled)} samples, fewer than {want}" if len(settled) < want else None)
    sm = [r["sm"] for r in settled]
    why = 0
    for r in settled:
        why |= r["why"]
    mem = [r["mem"] for r in settled]
    return {"n": len(settled), "sm_p10": percentile(sm, 10), "sm_p50": percentile(sm, 50),
            "sm_min": min(sm, default=None), "sm_max": max(sm, default=None),
            "mem_p50": percentile(mem, 50), "mem_min": min(mem, default=None),
            "mem_max": max(mem, default=None),
            "w_p50": percentile([r["w"] for r in settled], 50),
            "c_max": max((r["c"] for r in settled), default=None),
            "reasons": [n for b, n in REASONS.items() if why & b],
            **({"sampling_failed": short} if short else {})}


def held(loads: dict, lock: dict) -> bool:
    """Every load has samples, and every SM and memory sample sat inside the lock's ranges."""
    sm, mem = lock.get("sm_mhz"), lock.get("memory_mhz")
    if lock.get("state") != "locked" or not isinstance(sm, dict):
        return False

    def inside(s, lo, hi, rng):
        return rng is None or (s.get(lo) is not None and rng["min"] <= s[lo] and s[hi] <= rng["max"])
    return bool(loads) and all(
        s["n"] > 0 and not s.get("sampling_failed") and inside(s, "sm_min", "sm_max", sm)
        and inside(s, "mem_min", "mem_max", mem) for s in loads.values())


def recommend(loads: dict, settled: dict, table: dict) -> dict:
    """recommend_lock, unless NVML failed or settled nothing during a load: the floor of a load
    nobody measured is unknown, and the MMA one is the floor the lock must sit under."""
    lost = [f"{n} ({s.get('sampling_failed') or 'no settled sample'})"
            for n, s in loads.items() if s.get("sampling_failed") or not settled.get(n)]
    if lost:
        return {"ok": False, "why": f"no recommendation, because sampling fell short during "
                                    f"{', '.join(lost)}; rerun on a quiet GPU"}
    return recommend_lock(settled, table)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="report whether the admin's lock held")
    ap.add_argument("--mma-s", type=float, default=60.0, help="the tensor-core load's seconds (heat soaks)")
    ap.add_argument("--other-s", type=float, default=10.0, help="each other load's seconds")
    a = ap.parse_args(argv)
    import pynvml as N
    gpu = Gpu()
    N.nvmlInit()
    h = N.nvmlDeviceGetHandleByUUID(gpu.uuid.encode())           # the board the loads run on
    before = read_signals(N, h)
    out = {"name": str(N.nvmlDeviceGetName(h)), "uuid": gpu.uuid,
           "driver": str(N.nvmlSystemGetDriverVersion()),
           "lock_before": judge(before, declared()), "signals_before": before}
    table = supported(N, h)
    out["supported"] = {str(m): [g[0], g[-1], len(g)] for m, g in table.items()}
    out["loads"], settled = {}, {}
    for name, kernel in (("bf16_mma", "mma_burn"), ("ffma", "ffma_burn"), ("dram_copy", "copy_burn")):
        secs = a.mma_s if name == "bf16_mma" and not a.check else a.other_s
        rows, error = sample_while(N, h, gpu.work(kernel), secs)
        out["loads"][name] = summary(rows, secs, error)
        settled[name] = [r["sm"] for r in rows if r["t"] >= SETTLE_S]
    after = read_signals(N, h)                            # the context is still open here
    out["lock_after"], out["signals_after"] = judge(after, declared()), after
    if a.check:
        out["held"] = held(out["loads"], out["lock_after"])
    else:
        out["recommend"] = recommend(out["loads"], settled, table)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
