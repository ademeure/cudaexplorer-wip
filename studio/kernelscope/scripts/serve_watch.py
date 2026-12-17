"""Watch a running serve's queues from its GET /api/status, without loading it.

    python3 scripts/serve_watch.py sample OUT.jsonl [--url URL] [--period 2] [--duration S]
                                   [--alert-wait S]
    python3 scripts/serve_watch.py report SAMPLES.jsonl ... [--since T] [--until T]
                                   [--skip-kernels a,b] [--out DIR]

``sample`` appends one JSON line per GET /api/status every ``--period`` seconds: the lanes (the ops
running and pending, each pending row with its stage), the GPU queue, and the recent-op log, whose
records carry each op's ``usage`` (dispatch.py: slot wait and hold, CPU seconds, GPU wait, peak MiB,
worker spawns). With ``--alert-wait S`` it exits 1 at the first sample where a person (an actor
``human:*``) has waited more than S seconds for a capacity slot.

``report`` attributes each pending request's sampled time to its admission stages and prints, per op
and actor kind (``human``, ``unknown`` for an unnamed agent, ``other``), the wall time and each stage's
p50/p95/max in seconds, then how often 0, 1, 2 or every slot was held and by which ops, then each op
kind's usage from the op log. ``T`` is epoch seconds or an ISO time such as 2026-11-09T19:55:00Z.
``--skip-kernels`` names kernels whose unknown requests are your own load (a page replay) and so are
not counted as agents. ``--out`` also writes requests.jsonl (one row per request) and summary.json.

How the attribution works: a request is a row of ``lanes.pending``, and its start is the sample's time
minus its ``elapsed_ms``, so rows of one request share a start to within half the status call's own
latency, and it is tracked by (actor, op, start). Each row's ``stage_ms`` dates its stage's start
exactly, so a stage that is seen is timed exactly, but a stage shorter than the sampling gap that falls
between two samples is charged to the stage before it. A request ends at the midpoint between its last
sample and the next, so each wall time is good to about one sampling gap. A request that came and went
between two samples is not seen at all; scripts/serve_page_replay.py measures short reads instead.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import datetime

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lineinfo_split.client import local_agent_token, loopback_opener      # noqa: E402

DEFAULT_URL = "http://127.0.0.1:8321/api/status"
TOL_S = 0.15
# stages that hold a capacity slot (serve/dispatch.py:_dispatch_on_lanes)
SLOT_STAGES = {"worker_spawn", "verify", "history", "running", "gpu_wait", "recording", "cleanup"}
STAGES = ["unobserved_start", "admitted", "server_gate", "lane_wait", "admitted_lane", "capacity",
          "worker_spawn", "verify", "history", "patch_wait", "running", "gpu_wait", "recording",
          "cleanup"]


def when(text: str) -> float:
    """Epoch seconds from epoch seconds or an ISO time (a trailing Z is UTC)."""
    try:
        return float(text)
    except ValueError:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def spread(xs, fmt="%.1f"):
    """``p50/p95/max`` of ``xs``, or ``-``."""
    return "-" if not xs else "/".join(fmt % v for v in (pct(xs, .5), pct(xs, .95), max(xs)))


def sample(args) -> int:
    end = time.time() + args.duration if args.duration else None
    opener = loopback_opener()
    while end is None or time.time() < end:
        t0 = time.time()
        try:
            # the owner's agent token for the box's own serve, read at each sample, so a watcher started before
            # the serve switched to personal retention (which answers no unnamed loopback caller) picks it up
            # the token goes straight, never through a proxy or on through a redirect; a sample without one is
            # the plain urlopen it always was
            token = local_agent_token(args.url)
            req = urllib.request.Request(args.url, headers={"Authorization": f"Bearer {token}"} if token else {})
            with (opener.open if token else urllib.request.urlopen)(req, timeout=20) as r:
                d = json.load(r)
            gq = d.get("gpu_queue") or {}
            rec = {"t": t0, "status_ms": int((time.time() - t0) * 1000), "lanes": d.get("lanes"),
                   "gpu_queue": {k: gq.get(k) for k in ("totals", "queue", "scheduler", "boundary",
                                                        "age_ms")},
                   "busy": d.get("busy"), "ops": d.get("ops")}
        except Exception as e:                  # noqa: BLE001 - a failed sample is a line too
            rec = {"t": t0, "error": f"{type(e).__name__}: {e}"[:300]}
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if args.alert_wait is not None:
            for p in (rec.get("lanes") or {}).get("pending") or []:
                if (str(p.get("actor", "")).startswith("human:")
                        and str(p.get("stage") or "").startswith("queued for capacity")
                        and (p.get("stage_ms") or 0) > args.alert_wait * 1000):
                    print(time.strftime("%H:%M:%SZ", time.gmtime(t0)), p.get("actor"), p.get("op"),
                          p.get("name"), "waited", p.get("stage_ms"), "ms for a slot")
                    return 1
        time.sleep(max(0.0, args.period - (time.time() - t0)))
    return 0


def classify(stage, lane, gpu_wait) -> str:
    """The admission class of a pending row's stage text (the words serve/dispatch.py sets)."""
    s = stage or ""
    if gpu_wait:
        return "gpu_wait"
    if s.startswith("waiting for the server gate"):
        return "server_gate"
    if s == "the server has the request":
        return "admitted" if lane is None else "admitted_lane"
    if s.startswith("queued behind ") or (s.startswith("waiting for ") and " — " in s):
        return "lane_wait"
    if s.startswith("queued for capacity"):
        return "capacity"
    if s.startswith("starting this kernel's worker") or s.startswith("waiting for the warm parent"):
        return "worker_spawn"
    if s.startswith("verifying the previous build"):
        return "verify"
    if s.startswith("reading this artifact's history"):
        return "history"
    if s.startswith("recording the result"):
        return "recording"
    if s.startswith("waiting for ") and " of " in s:
        return "patch_wait"
    if "cleaning up" in s or "cancel" in s:
        return "cleanup"
    return "running"


def actor_kind(actor, name, skip) -> str:
    a = str(actor or "")
    if a.startswith("human:"):
        return "human"
    if a == "unknown":
        return "replay" if name in skip else "unknown"
    return "other"


def load(paths, since=None, until=None) -> list:
    """The good samples of ``paths`` in the window, in time order."""
    out = []
    for path in paths:
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                t = r.get("t", 0)
                if r.get("lanes") and (since is None or t >= since) and (until is None or t < until):
                    out.append(r)
    return sorted(out, key=lambda r: r["t"])


def attribute(samples, skip=frozenset()):
    """-> (requests, slot series): one row per tracked request, and per sample who held a slot."""
    reqs, open_by = [], defaultdict(list)
    series = []
    for i, r in enumerate(samples):
        err = (r.get("status_ms") or 0) / 2000.0
        ts = r["t"] + err                      # the serve's clock: half the status call later
        nxt = samples[i + 1]["t"] if i + 1 < len(samples) else None
        holders = []
        for p in r["lanes"].get("pending") or []:
            t0 = ts - p["elapsed_ms"] / 1000.0
            key = (p.get("actor"), p.get("op"))
            cands = [c for c in open_by[key] if c["last_i"] == i - 1
                     and abs(c["t0"] - t0) <= TOL_S + err + c["t0_err"]
                     and (not p.get("lane") or not c["lane"] or c["lane"] == p["lane"])]
            if cands:
                q = min(cands, key=lambda c: abs(c["t0"] - t0))
                if err < q["t0_err"]:
                    q["t0"], q["t0_err"] = t0, err
            else:
                q = {"actor": p.get("actor"), "op": p.get("op"), "name": p.get("name"),
                     "lane": p.get("lane"), "t0": t0, "t0_err": err, "segs": [], "first_i": i,
                     "censored_start": i == 0}
                reqs.append(q)
                open_by[key].append(q)
            q.update(last_i=i, last_t=ts, next_t=nxt)
            q["name"] = p.get("name") or q["name"]
            q["lane"] = p.get("lane") or q["lane"]
            cls = classify(p.get("stage"), p.get("lane"), p.get("gpu_wait"))
            start = ts - (p.get("stage_ms") or 0) / 1000.0
            segs = q["segs"]
            if cls == "gpu_wait":                # gpu_wait does not reset stage_ms
                start = (segs[-1][0] if segs and segs[-1][1] == "gpu_wait"
                         else ts - float((p.get("gpu_wait") or {}).get("waited_s") or 0.0))
            if not segs or segs[-1][1] != cls:
                segs.append([max(start, segs[-1][0] if segs else q["t0"]), cls])
            if q["lane"] is not None and p.get("lane") is not None and cls in SLOT_STAGES:
                holders.append(f"{p.get('op')}|{actor_kind(p.get('actor'), q['name'], skip)}")
        for key in list(open_by):
            open_by[key] = [q for q in open_by[key] if q["last_i"] == i]
        series.append({"t": ts, "holders": holders, "max": r["lanes"].get("max_parallel_ops")})
    rows = []
    for q in reqs:
        censored_end = q["last_i"] == len(samples) - 1
        end = q["last_t"] if censored_end else (q["last_t"] + q["next_t"]) / 2.0
        stages = defaultdict(float)
        segs = q["segs"]
        if segs and segs[0][0] - q["t0"] > 0.05:
            stages["unobserved_start"] += segs[0][0] - q["t0"]
        for j, (s, cls) in enumerate(segs):
            stages[cls] += max(0.0, (segs[j + 1][0] if j + 1 < len(segs) else end) - s)
        slot_start = next((s for s, cls in segs if cls in SLOT_STAGES), None)
        rows.append({
            "actor": q["actor"], "kind": actor_kind(q["actor"], q["name"], skip), "op": q["op"],
            "name": q["name"], "lane": q["lane"], "t0": round(q["t0"], 2),
            "wall_s": round(end - q["t0"], 2), "censored": q["censored_start"] or censored_end,
            "slot_hold_s": (round(end - slot_start, 2)
                            if slot_start is not None and q["lane"] is not None else None),
            "stages": {k: round(v, 2) for k, v in stages.items()}})
    return rows, series


def slot_shares(series) -> dict:
    """The share of sampled time with each number of slot holders, ``full`` (every slot held), and
    the slot-seconds of each op|kind; a gap over 10 s between samples counts as no time."""
    occ, held, span, full = defaultdict(float), defaultdict(float), 0.0, 0.0
    for a, b in zip(series, series[1:]):
        dt = b["t"] - a["t"]
        if dt > 10:
            continue
        span += dt
        occ[len(a["holders"])] += dt
        full += dt if a["max"] and len(a["holders"]) >= a["max"] else 0.0
        for h in a["holders"]:
            held[h] += dt
    return {"span_s": round(span), "full": round(full / span, 3) if span else None,
            "by_holders": {k: round(v / span, 3) for k, v in sorted(occ.items())} if span else {},
            "slot_s": {k: round(v) for k, v in sorted(held.items(), key=lambda kv: -kv[1])}}


def op_usage(samples) -> dict:
    """Each op's usage from the samples' op logs, the last record seen of each op, because an op's slot
    hold is set once more at the end of its recording tail -> {op: [usage, ...]}. A record is the
    serve's ``seq`` with its time, which a restarted serve's new count cannot repeat."""
    last = {}
    for r in samples:
        for o in r.get("ops") or []:
            if isinstance(o, dict) and isinstance(o.get("usage"), dict) and "seq" in o:
                last[(o["seq"], o.get("time"))] = (o.get("op"), o["usage"])
    out = defaultdict(list)
    for op, u in last.values():
        out[op].append(u)
    return out


USAGE_KEYS = ("slot_wait_ms", "slot_hold_ms", "cpu_s", "gpu_wait_s", "peak_mb", "spawns")


def usage_lines(by_op: dict) -> list:
    """One line per op: n, then each usage field's p50/p95/max (a missing field counts as 0)."""
    return [f"  {op}: n={len(us)}; " + "; ".join(
        f"{k} {spread([float(u.get(k) or 0) for u in us], '%g')}" for k in USAGE_KEYS)
        for op, us in sorted(by_op.items())]


def report(args) -> int:
    skip = frozenset(k for k in (args.skip_kernels or "").split(",") if k)
    samples = load(args.samples, args.since and when(args.since), args.until and when(args.until))
    if not samples:
        print("no samples in the window")
        return 1
    rows, series = attribute(samples, skip)
    gaps = [b["t"] - a["t"] for a, b in zip(samples, samples[1:])]
    print(f"samples {len(samples)}, span {samples[-1]['t'] - samples[0]['t']:.0f} s, gap p50/p95/max "
          f"{spread(gaps, '%.2f')} s, requests {len(rows)}")
    print("op|actor kind: n (censored), wall p50/p95/max s, then each stage's [n nonzero]")
    by = defaultdict(list)
    for row in rows:
        by[f"{row['op']}|{row['kind']}"].append(row)
    for k, g in sorted(by.items()):
        parts = [f"{k}: n={len(g)} ({sum(r['censored'] for r in g)}) wall "
                 f"{spread([r['wall_s'] for r in g])}"]
        for st in STAGES:
            xs = [r["stages"].get(st, 0.0) for r in g]
            if any(xs):
                parts.append(f"{st} {spread(xs)} [{sum(1 for x in xs if x)}]")
        holds = [r["slot_hold_s"] for r in g if r["slot_hold_s"] is not None]
        if holds:
            parts.append(f"SLOT HOLD {spread(holds)} [{len(holds)}] sum {sum(holds):.0f}")
        print("  " + "; ".join(parts))
    shares = slot_shares(series)
    print(f"slots: span {shares['span_s']} s, every slot held {shares['full']}, share by holders "
          f"{shares['by_holders']}")
    print("slot-seconds by op|kind:", shares["slot_s"])
    usage = op_usage(samples)
    if usage:
        print("op usage from the op log (p50/p95/max):")
        print("\n".join(usage_lines(usage)))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "requests.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump({"samples": len(samples), "slots": shares,
                       "usage": {op: len(us) for op, us in usage.items()}}, f, indent=1)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("out")
    s.add_argument("--url", default=DEFAULT_URL)
    s.add_argument("--period", type=float, default=2.0)
    s.add_argument("--duration", type=float, default=None, help="seconds; default: until stopped")
    s.add_argument("--alert-wait", type=float, default=None)
    r = sub.add_parser("report")
    r.add_argument("samples", nargs="+")
    r.add_argument("--since")
    r.add_argument("--until")
    r.add_argument("--skip-kernels")
    r.add_argument("--out")
    args = ap.parse_args(argv)
    return sample(args) if args.cmd == "sample" else report(args)


if __name__ == "__main__":
    sys.exit(main())
