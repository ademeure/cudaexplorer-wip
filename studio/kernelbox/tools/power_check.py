#!/usr/bin/env python3
"""benchmark.power on real GPUs: what NVML serves, what the sampler gets, and
whether it moves the timings. An ephemeral Modal app from this checkout with the production GPU
image, one container per GPU type, calling ``evaluate_run_payloads_json``.

    power_check.py run [--gpus H100,L4] [--rounds 6] [--benchtime 0.3] [--out F] [--env ENV]
    power_check.py report F

The app runs in the Modal environment that --env or MODAL_ENVIRONMENT names, the same rule as
``uv run deploy.py`` (rsi_core.deploy_guard), and never in Modal's default environment.

Per GPU: NVML call costs and refresh cadence, idle and loaded; the sampler (a spin kernel against
an FMA burn: power must rise); and an interleaved power on/off A/B of ~5 us and ~1 ms burns. The
report gives each arm's median and the paired difference with a 95% interval.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

# This checkout's kernelbox, never an installed copy from another worktree.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "python"),
                str(Path(__file__).resolve().parents[2] / "kerneltools" / "python"),
                str(Path(__file__).resolve().parents[3] / "core")]

KSRC = r"""
extern "C" __global__ void fma_burn(float* out, unsigned iters) {
    float a = threadIdx.x * 1e-6f, b = 0.9999f, c = blockIdx.x * 1e-6f, d = 0.5f;
    float e = 0.25f, f = 0.125f, g = 0.0625f, h = 1e-3f;
    for (unsigned i = 0; i < iters; ++i) {
        a = fmaf(a, b, 1e-4f); c = fmaf(c, b, 1e-4f); d = fmaf(d, b, 1e-4f);
        e = fmaf(e, b, 1e-4f); f = fmaf(f, b, 1e-4f); g = fmaf(g, b, 1e-4f);
        h = fmaf(h, b, 1e-4f);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a + c + d + e + f + g + h;
}
extern "C" __global__ void spin(float* out, unsigned long long cycles) {
    long long t0 = clock64();
    while (clock64() - t0 < (long long)cycles) { }
    out[threadIdx.x] = 1.0f;
}
"""
N_OUT = 8 * 256 * 192


def _item(kernel, arg, *, grid, block, power=True, raw=False, benchtime=0.3,
          l2_start=None, launches=None):
    bench = {"benchtime": benchtime, "warmup": 5}
    if not power:
        bench["power"] = False
    if raw:
        bench["power"] = "raw"
    if l2_start:
        bench["l2_start"] = l2_start
    if launches is not None:
        bench["launches"] = launches
    scalar = ({"scalar": "uint32", "value": int(arg)} if kernel == "fma_burn"
              else {"scalar": "uint64", "value": int(arg)})
    return {"kernel_source": KSRC, "func_names": ["fma_burn", "spin"], "n": N_OUT,
            "plan": {"steps": [{"kernel": 0 if kernel == "fma_burn" else 1,
                                "grid": grid, "block": block,
                                "params": [{"ptr": "output", "idx": 0}, scalar]}]},
            "outputs": [{"spec": f"float32;n={N_OUT}", "return": {"mode": "none"}}],
            "benchmark": bench, "eval_timeout_s": 10}


# (label, kernel arg, extra bench keys)
CONFIGS = (
    ("fma ~5us", 120, {}),
    ("fma ~1ms", 26000, {}),
    ("fma ~5us warm chained", 120, {"l2_start": "warm", "launches": "auto"}),
)


def items_for(rounds: int, benchtime: float, only: str | None = None):
    """``(items, keys)``: the power check items, then the A/B rounds
    (labels containing ``only``)."""
    items, keys = [], []
    grid = ["8*num_sms", 1, 1]
    # Power must rise: a one-warp spin against the burn.
    items.append(_item("spin", 2_000_000, grid=[1, 1, 1], block=[32, 1, 1],
                       benchtime=0.5, l2_start="warm", launches=1))
    keys.append(("idle-ish spin", None, None))
    items.append(_item("fma_burn", 26000, grid=grid, block=[256, 1, 1],
                       benchtime=0.5, l2_start="warm", launches=1, raw=True))
    keys.append(("fma burn 1ms (raw)", None, None))
    for rnd in range(rounds):
        for label, arg, extra in CONFIGS:
            if only and only not in label:
                continue
            arms = (True, False) if rnd % 2 == 0 else (False, True)
            for on in arms:
                items.append(_item("fma_burn", arg, grid=grid, block=[256, 1, 1],
                                   power=on, benchtime=benchtime, **extra))
                keys.append((label, rnd, "on" if on else "off"))
    return items, keys


def probe():
    """NVML in this container: call costs, refresh cadence, the buffer's timestamp base, CPUs."""
    import os
    import subprocess
    import pynvml as N
    N.nvmlInit()
    h = N.nvmlDeviceGetHandleByIndex(0)
    out = {"name": N.nvmlDeviceGetName(h), "driver": N.nvmlSystemGetDriverVersion(),
           "cpus": os.cpu_count(), "affinity": len(os.sched_getaffinity(0))}
    try:
        out["limit_w"] = N.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3
    except Exception as e:                                  # noqa: BLE001
        out["limit_w"] = str(e)
    FI = [N.NVML_FI_DEV_POWER_INSTANT, N.NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION]

    def fv():
        v = N.nvmlDeviceGetFieldValues(h, FI)
        return [(int(x.nvmlReturn), int(x.timestamp),
                 x.value.uiVal if i == 0 else x.value.ullVal) for i, x in enumerate(v)]
    calls = {"field_power+energy": fv,
             "GetPowerUsage": lambda: N.nvmlDeviceGetPowerUsage(h),
             "GetTotalEnergyConsumption": lambda: N.nvmlDeviceGetTotalEnergyConsumption(h),
             "GetClockInfo_SM": lambda: N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM),
             "GetCurrentClocksEventReasons": lambda: N.nvmlDeviceGetCurrentClocksEventReasons(h),
             "GetSamples_TOTAL_POWER": lambda: N.nvmlDeviceGetSamples(
                 h, N.NVML_TOTAL_POWER_SAMPLES, 0)}
    cost = {}
    for k, f in calls.items():
        try:
            f()
            ts = []
            for _ in range(200):
                t = time.perf_counter()
                f()
                ts.append((time.perf_counter() - t) * 1e6)
            ts.sort()
            cost[k] = {"p50_us": round(ts[100], 1), "p90_us": round(ts[180], 1)}
        except Exception as e:                              # noqa: BLE001
            cost[k] = {"error": f"{type(e).__name__}: {e}"}
    out["call_cost"] = cost
    try:
        out["field_first"] = fv()
    except Exception as e:                                  # noqa: BLE001
        out["field_first"] = str(e)

    def poll(dur, period=0.0002):
        rows, t0 = [], time.monotonic()
        while time.monotonic() - t0 < dur:
            t = time.monotonic()
            try:
                f = fv()
            except Exception:                               # noqa: BLE001
                f = None
            rows.append((t, N.nvmlDeviceGetPowerUsage(h), f))
            time.sleep(period)
        return rows

    def cadence(rows, get):
        times, last = [], object()
        for r in rows:
            v = get(r)
            if v != last:
                times.append(r[0])
                last = v
        d = sorted(b - a for a, b in zip(times[1:], times[2:]))
        return ({"changes": len(times) - 1, "p50_ms": round(d[len(d) // 2] * 1e3, 2),
                 "min_ms": round(d[0] * 1e3, 2), "max_ms": round(d[-1] * 1e3, 2)}
                if d else {"changes": len(times) - 1})

    def summary(rows):
        s = {"polls": len(rows), "poll_hz": round(len(rows) / (rows[-1][0] - rows[0][0]))}
        s["GetPowerUsage"] = cadence(rows, lambda r: r[1])
        if rows[0][2]:
            s["POWER_INSTANT"] = cadence(rows, lambda r: r[2][0][2])
            s["POWER_INSTANT_ts"] = cadence(rows, lambda r: r[2][0][1])
            s["ENERGY"] = cadence(rows, lambda r: r[2][1][2])
            s["instant_w"] = [round(min(r[2][0][2] for r in rows) / 1e3, 1),
                              round(max(r[2][0][2] for r in rows) / 1e3, 1)]
            de = rows[-1][2][1][2] - rows[0][2][1][2]
            s["energy_w"] = round(de / ((rows[-1][0] - rows[0][0]) * 1e3), 1)
        s["usage_w"] = [round(min(r[1] for r in rows) / 1e3, 1),
                        round(max(r[1] for r in rows) / 1e3, 1)]
        return s

    out["idle"] = summary(poll(1.0))
    load = ("import time, torch\n"
            "a = torch.randn(8192, 8192, device='cuda', dtype=torch.float16)\n"
            "b = torch.randn(8192, 8192, device='cuda', dtype=torch.float16)\n"
            "torch.cuda.synchronize(); print('ready', flush=True)\n"
            "t0 = time.monotonic()\n"
            "while time.monotonic() - t0 < 3.0:\n"
            "    [a @ b for _ in range(20)]; torch.cuda.synchronize()\n")
    p = subprocess.Popen([sys.executable, "-c", load], stdout=subprocess.PIPE, text=True)
    p.stdout.readline()
    w_load = time.time()
    out["load"] = summary(poll(2.5))
    p.wait()
    try:
        _typ, samp = N.nvmlDeviceGetSamples(h, N.NVML_TOTAL_POWER_SAMPLES, 0)
        ts = [int(s.timeStamp) for s in samp]
        d = sorted(b - a for a, b in zip(ts, ts[1:]))
        now = time.time() * 1e6
        out["driver_buffer"] = {
            "n": len(ts), "first_minus_now_s": round((ts[0] - now) / 1e6, 3) if ts else None,
            "last_minus_now_s": round((ts[-1] - now) / 1e6, 3) if ts else None,
            "dt_p50_ms": round(d[len(d) // 2] / 1e3, 3) if d else None,
            "dt_min_ms": round(d[0] / 1e3, 3) if d else None,
            "in_load_window": sum(1 for t in ts if w_load * 1e6 <= t <= (w_load + 2.5) * 1e6),
            "tail_w": [round(s.sampleValue.uiVal / 1e3, 1) for s in samp[-8:]]}
    except Exception as e:                                  # noqa: BLE001
        out["driver_buffer"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def remote_body(payloads_json):
    out = {"probe": None, "results": None}
    try:
        out["probe"] = probe()
    except Exception as e:                                  # noqa: BLE001
        out["probe"] = {"error": f"{type(e).__name__}: {e}"}
    from kernelbox.one_off_run import evaluate_run_payloads_json
    t = time.monotonic()
    out["results"] = []
    for i in range(0, len(payloads_json), 60):  # the evaluator takes 64 at most
        out["results"] += [json.loads(r) for r in evaluate_run_payloads_json(
            payloads_json[i:i + 60], batch_session=True)]
    out["eval_s"] = round(time.monotonic() - t, 2)
    return out


def run_modal(gpus, payloads, wait_s, env):
    import modal
    from kernelbox import modal_sandbox as ms
    from kerneltools.gpu_arch import modal_gpu_request    # "H100" is Modal's strict "H100!", never an H200
    app = modal.App("kbox-power-check")
    fns = {}
    for g in gpus:
        fns[g] = app.function(image=ms.GPU_IMAGE, gpu=modal_gpu_request(g), timeout=900, serialized=True,
                              region=ms.GPU_REGION,
                              name="check_" + g.replace("-", "_").lower())(remote_body)
    res = {}
    with modal.enable_output():
        with app.run(environment_name=env):
            calls = {g: f.spawn([json.dumps(p) for p in payloads]) for g, f in fns.items()}
            deadline = time.monotonic() + wait_s
            for g, c in calls.items():
                try:
                    res[g] = c.get(timeout=max(1.0, deadline - time.monotonic()))
                except TimeoutError:
                    res[g] = {"error": f"no result within {wait_s:.0f} s (Modal capacity?)"}
                    try:
                        c.cancel()
                    except Exception:                       # noqa: BLE001
                        pass
                except Exception as e:                      # noqa: BLE001
                    res[g] = {"error": f"{type(e).__name__}: {e}"}
    return res


def _t95(df):
    table = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31,
             9: 2.26, 10: 2.23}
    return table.get(df, 2.0)


def report(doc) -> str:
    lines = []
    keys = [tuple(k) for k in doc["keys"]]
    for g, r in doc["gpus"].items():
        lines.append(f"== {g}")
        if r.get("error"):
            lines.append("  " + r["error"])
            continue
        p = r.get("probe") or {}
        lines.append("  probe: %s" % json.dumps(p, separators=(",", ":"))[:3000])
        res = r["results"]
        by = {}
        for k, x in zip(keys, res):
            by[k] = x
        for name in ("idle-ish spin", "fma burn 1ms (raw)"):
            x = by.get((name, None, None)) or {}
            b = x.get("benchmark") or {}
            pw = dict(b.get("power") or {})
            raw = pw.pop("raw", None)
            lines.append(f"  {name}: ok={x.get('ok')} median_us="
                         f"{round(b.get('median_ms', float('nan')) * 1e3, 2)} power="
                         f"{json.dumps(pw)} {x.get('error') or ''}"[:900])
            if isinstance(raw, dict) and raw.get("data"):
                from kernelbox.power_sampler import decode_raw
                body = decode_raw(raw)
                lines.append("    raw: polls %s poll_hz %s nvml_s %s rows %s/%s driver %s" % (
                    body.get("polls"), body.get("poll_hz"), body.get("nvml_s"),
                    body.get("rows"), body.get("rows_total"),
                    len((body.get("driver") or {}).get("t_us") or [])
                    if "t_us" in (body.get("driver") or {}) else body.get("driver")))
        for label, _arg, _x in CONFIGS:
            rounds = sorted({k[1] for k in keys if k[0] == label})
            if not rounds:
                continue
            on, off, rel, notes = [], [], [], set()
            for rnd in rounds:
                a = by.get((label, rnd, "on")) or {}
                b = by.get((label, rnd, "off")) or {}
                ba, bb = a.get("benchmark") or {}, b.get("benchmark") or {}
                if "median_ms" not in ba or "median_ms" not in bb:
                    notes.add("round %s: %s / %s" % (rnd, a.get("error"), b.get("error")))
                    continue
                on.append(ba["median_ms"] * 1e3)
                off.append(bb["median_ms"] * 1e3)
                rel.append((ba["median_ms"] - bb["median_ms"]) / bb["median_ms"])
                pw = ba.get("power") or {}
                notes.add("power n=%s counter=%s busy=%s mean_w=%s" % (
                    pw.get("n"), pw.get("counter"), pw.get("busy"), pw.get("mean_w")))
                if bb.get("power") != {"off": "benchmark.power is false"}:
                    notes.add("OFF ARM ECHO WRONG: %s" % bb.get("power"))
            if not rel:
                lines.append(f"  A/B {label}: no rounds ({'; '.join(sorted(notes))[:300]})")
                continue
            m = sum(rel) / len(rel)
            sd = math.sqrt(sum((x - m) ** 2 for x in rel) / max(1, len(rel) - 1))
            ci = _t95(len(rel) - 1) * sd / math.sqrt(len(rel))
            med = lambda v: sorted(v)[len(v) // 2]              # noqa: E731
            lines.append("  A/B %s: on median %.3f us, off %.3f us; on-off %+.2f%% +- %.2f%% "
                         "(95%%, %d rounds)" % (label, med(on), med(off), 100 * m, 100 * ci,
                                                len(rel)))
            for n in sorted(notes)[:4]:
                lines.append("    " + n[:300])
        lines.append("  eval_s %s" % r.get("eval_s"))
    return "\n".join(lines)


# The clock guard on Modal: (label, A's FMA iterations, B's). B does 5% less work, a real win
# ``--promote 1.02`` should keep.
GUARD_KERNELS = (("short ~10 us", 240, 228), ("long ~1 ms", 26000, 24700))


def guard_items(arg_a: int, arg_b: int, rounds: int, benchtime: float, power: bool):
    """The timed call of one ``kbox sass ab --remote --no-dither``: rounds of A,B then B,A."""
    items, keys = [], []
    for rnd in range(rounds):
        for arm in (("A", "B") if rnd % 2 == 0 else ("B", "A")):
            items.append(_item("fma_burn", arg_a if arm == "A" else arg_b,
                               grid=["8*num_sms", 1, 1], block=[256, 1, 1],
                               power=power, benchtime=benchtime))
            keys.append((arm, rnd))
    return items, keys


def guard_body(payloads_json):
    """One A/B's timed call as OneOffGpuEvaluator runs it (a fresh isolated session per item)."""
    from kernelbox.one_off_run import evaluate_run_payloads_json
    return [json.loads(r) for r in evaluate_run_payloads_json(payloads_json)]


def run_guard(gpus, sets, rounds, benchtime, wait_s, env, power=True):
    import modal
    from kernelbox import modal_sandbox as ms
    from kerneltools.gpu_arch import modal_gpu_request    # "H100" is Modal's strict "H100!", never an H200
    app = modal.App("kbox-power-guard")
    fns = {g: app.function(image=ms.GPU_IMAGE, gpu=modal_gpu_request(g), timeout=900, serialized=True,
                           region=ms.GPU_REGION, single_use_containers=True,
                           name="guard_" + g.replace("-", "_").lower())(guard_body)
           for g in gpus}
    calls, out = [], []
    with modal.enable_output():
        with app.run(environment_name=env):
            for g in gpus:
                for label, a, b in GUARD_KERNELS:
                    for k in range(sets):
                        items, keys = guard_items(a, b, rounds, benchtime, power)
                        calls.append(((g, label, k), keys, fns[g].spawn(
                            [json.dumps(x) for x in items])))
            deadline = time.monotonic() + wait_s
            for meta, keys, c in calls:
                try:
                    res = c.get(timeout=max(1.0, deadline - time.monotonic()))
                    out.append({"gpu": meta[0], "kernel": meta[1], "set": meta[2],
                                "keys": keys, "results": res})
                except Exception as e:                      # noqa: BLE001
                    out.append({"gpu": meta[0], "kernel": meta[1], "set": meta[2],
                                "error": f"{type(e).__name__}: {e}"[:300]})
    return out


def guard_report(doc) -> str:
    """What ``kbox sass ab --remote --promote 1.02`` would compute per
    A/B: guard, verdict, promotion."""
    from kernelbox import remote_run as rr
    lines, tally = [], {}
    for ab in doc["sets"]:
        tag = "%s %s #%d" % (ab["gpu"], ab["kernel"], ab["set"])
        if ab.get("error"):
            lines.append(tag + ": " + ab["error"])
            continue
        rounds = {"A": {}, "B": {}}
        bad = [r.get("error") for r in ab["results"] if not r.get("ok")]
        for (arm, rnd), r in zip(ab["keys"], ab["results"]):
            if r.get("ok") and isinstance(r.get("benchmark"), dict):
                rounds[arm][rnd] = r["benchmark"]
        idx = sorted(set(rounds["A"]) & set(rounds["B"]))
        ra, rb = [rounds["A"][i] for i in idx], [rounds["B"][i] for i in idx]
        if not idx:
            lines.append(tag + ": no rounds (%s)" % (bad[:1],))
            continue
        gpu = rr.gpu_of(ab["results"][0])
        tsum = rr.timer_summary(ra[0], rr.gpu_facts(gpu))
        q = (tsum["quantum_us"] / 1e3) if tsum.get("quantum_us") else None
        g = rr.clock_guard(ra, rb)
        v = rr.paired_verdict(ra, rb, quantum_ms=q)
        pv = rr.promote_verdict(ra, rb, min_speedup=1.02, quantum_ms=q,
                                guards={"clock": g})
        clocks = sorted({c for b_ in ra + rb for c in (
            (b_.get("sm_clock_mhz") or {}).get("before"),
            (b_.get("sm_clock_mhz") or {}).get("after")) if c is not None})
        t = tally.setdefault((ab["gpu"], ab["kernel"]), {"sets": 0, "flagged": 0,
                                                         "promoted": 0, "blocked_by_clock": 0,
                                                         "diffs": []})
        t["sets"] += 1
        t["flagged"] += bool(g.get("flagged"))
        t["promoted"] += bool(pv.get("promote"))
        t["blocked_by_clock"] += any("clock guard" in x for x in pv.get("blocked") or [])
        if g.get("available"):
            t["diffs"].append(g["diff_frac"])
        lines.append("%s: %d rounds; speedup %.4f (%s); clock guard %s (median gap %s, "
                     "max %s; sm clocks seen %s); promote %s: %s" % (
                         tag, len(idx), v.get("speedup_median") or float("nan"), v.get("call"),
                         "FLAGGED" if g.get("flagged") else "ok" if g.get("available")
                         else "unavailable",
                         "%.2f%%" % (100 * g["diff_frac"]) if g.get("available") else "-",
                         "%.2f%%" % (100 * g["max_diff_frac"]) if g.get("available") else "-",
                         clocks[:6], pv.get("promote"), str(pv.get("why"))[:220]))
    lines.append("summary:")
    for (gpu, k), t in sorted(tally.items()):
        d = sorted(t["diffs"])
        lines.append("  %s %s: %d A/Bs, clock guard flagged %d, promotion blocked by it %d, "
                     "promoted %d; median-round clock gap max over A/Bs %s" % (
                         gpu, k, t["sets"], t["flagged"], t["blocked_by_clock"],
                         t["promoted"], "%.2f%%" % (100 * d[-1]) if d else "-"))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--gpus", default="H100,L4")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--benchtime", type=float, default=0.3)
    p.add_argument("--wait", type=float, default=900.0)
    p.add_argument("--out", default="power_check.json")
    p.add_argument("--only", default=None, help="A/B only the configurations whose "
                   "label contains this (e.g. 'warm')")
    p.add_argument("--env", help="the Modal environment (default: MODAL_ENVIRONMENT)")
    p = sub.add_parser("report")
    p.add_argument("file")
    p = sub.add_parser("guard", help="the clock guard over Modal A/Bs (sm_clock_mhz now live)")
    p.add_argument("--gpus", default="L4,H100")
    p.add_argument("--sets", type=int, default=5, help="A/Bs per GPU and kernel")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--benchtime", type=float, default=0.1)
    p.add_argument("--wait", type=float, default=1500.0)
    p.add_argument("--out", default="power_guard.json")
    p.add_argument("--env", help="the Modal environment (default: MODAL_ENVIRONMENT)")
    p = sub.add_parser("guard-report")
    p.add_argument("file")
    a = ap.parse_args(argv)
    if a.cmd == "report":
        print(report(json.load(open(a.file))))
        return 0
    if a.cmd == "guard-report":
        print(guard_report(json.load(open(a.file))))
        return 0
    from rsi_core import deploy_guard
    try:
        env = deploy_guard.environment(a.env)
    except deploy_guard.Refused as exc:
        print(f"power_check: {exc}", file=sys.stderr)
        return 2
    if a.cmd == "guard":
        sets = run_guard([g.strip() for g in a.gpus.split(",") if g.strip()], a.sets,
                         a.rounds, a.benchtime, a.wait, env)
        doc = {"sets": sets, "argv": sys.argv[1:], "when": time.time()}
        with open(a.out, "w") as f:
            json.dump(doc, f)
        print(guard_report(doc))
        return 0
    items, keys = items_for(a.rounds, a.benchtime, a.only)
    res = run_modal([g.strip() for g in a.gpus.split(",") if g.strip()], items, a.wait, env)
    doc = {"keys": keys, "gpus": res, "argv": sys.argv[1:], "when": time.time()}
    with open(a.out, "w") as f:
        json.dump(doc, f)
    print(report(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
