"""Replay the read-only requests a KernelScope page sends when a person opens a kernel, and time them.

    python3 scripts/serve_page_replay.py run OUT.jsonl --kernel NAME:FUNCTION:ARCH [--kernel ...]
                                         [--base URL] [--round 120] [--duration 1800]
    python3 scripts/serve_page_replay.py report OUT.jsonl [--since T] [--until T]

``run`` walks the kernels every ``--round`` seconds and sends each one's page-load sequence below one
request at a time, never in parallel (the real page sends several at once), until ``--duration``
seconds have passed. It writes one JSON line per request: the wall time, HTTP code, bytes, and the
serve's own timing blocks (``server_ms``, ``timings.total_ms``, ``timings.host`` from
serve/dispatch.py:_attach_host_timings). Nothing it sends writes, builds, runs on a GPU or cancels,
and the SASS editor's dump goes as a prefetch, which warms no edit lane. From loopback with no token
it resolves as actor ``unknown``, so it meets the queueing an agent's request meets, not a signed
person's slots; pass its kernels to ``serve_watch.py report --skip-kernels``.

``report`` prints, per request label, the wall time, the lane and gate wait (``queue_ms`` less the slot
wait), the slot wait (``queue_capacity_ms``), and the worker block (the op's run plus the pipe round
trip), each as p50/p95/max in ms, then a whole page load's wall time. A refusal carries no host timings.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict

from serve_watch import spread, when

DEFAULT_BASE = "http://127.0.0.1:8321/"


def page_load(name, fn, arch):
    """(label, method, path, body, headers) in the order a page load sends them. G is a GET the
    handler answers, D a static data file, R a serve read (no lane, no slot), and L a worker op that
    takes the kernel's lane and a capacity slot although it only reads."""
    q = urllib.parse.quote
    return [
        ("status", "GET", "api/status", None, {}),                                         # G
        ("sass_pipes", "POST", "api/sass_pipes", {"arch": arch, "name": name}, {}),        # R
        ("artifact", "GET", f"data/{q(name)}.json", None, {}),                             # D
        ("patches", "GET", f"api/patches?name={q(name)}", None, {}),                       # G
        ("ref_set", "POST", "api/ref_set", {"name": name}, {}),                            # R
        ("plan", "POST", "api/plan", {"comments": False, "name": name, "function": fn}, {}),  # L
        ("launch_spec", "POST", "api/launch_spec", {"name": name}, {}),                    # L
        ("runs", "POST", "api/runs", {"name": name, "function": fn, "format": "json",
                                      "kinds": ["sassrun", "ktime", "sasstrace", "profile"]}, {}),  # R
        ("ktime_get_list", "POST", "api/ktime_get", {"name": name, "warp_format": "columns-v1",
                                                     "function": fn, "list_only": True}, {}),  # R
        ("exp_tree", "POST", "api/exp_tree", {"name": name}, {}),                          # R
        ("undo_list", "POST", "api/undo_list", {"name": name}, {}),                        # R
        ("readback_preview", "POST", "api/readback_preview", {"name": name, "function": fn}, {}),  # L
        ("sass_dump", "POST", "api/sass_textedit", {"name": name, "function": fn, "dump_only": True,
                                                    "base": True}, {"X-KScope-Prefetch": "1"}),  # L
    ]


def send(base, method, path, body, headers, timeout) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method, headers={
        **({"Content-Type": "application/json"} if data else {}), **headers})
    t0, m0 = time.time(), time.monotonic()
    code, raw, err = None, b"", None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            code, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        code, raw = e.code, e.read()
    except Exception as e:                       # noqa: BLE001 - a timeout or refusal is a line too
        err = f"{type(e).__name__}: {e}"[:200]
    rec = {"t": round(t0, 3), "wall_ms": int((time.monotonic() - m0) * 1000), "code": code,
           "bytes": len(raw), **({"error": err} if err else {})}
    try:
        p = json.loads(raw) if raw else None
    except ValueError:
        p = None
    if isinstance(p, dict):
        t = p.get("timings") if isinstance(p.get("timings"), dict) else {}
        rec.update({k: v for k, v in (("server_ms", p.get("server_ms")),
                                      ("worker_total_ms", t.get("total_ms"))) if v is not None})
        if isinstance(t.get("host"), dict):
            rec["host"] = {k: v for k, v in t["host"].items() if k != "bar"}
        if p.get("ok") is False:
            rec["refusal"] = {k: str(p.get(k))[:160] for k in ("code", "stage", "error") if p.get(k)}
    return rec


def run(args) -> int:
    base = args.base.rstrip("/") + "/"
    kernels = [k.split(":") for k in args.kernel]
    end, rnd = time.time() + args.duration, 0
    while time.time() < end:
        rnd += 1
        r0 = time.time()
        for name, fn, arch in kernels:
            for label, method, path, body, headers in page_load(name, fn, arch):
                left = end - time.time()
                if left < 5:
                    return 0
                rec = send(base, method, path, body, headers, timeout=min(90.0, left - 2))
                rec.update(round=rnd, kernel=name, req=label)
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        time.sleep(max(0.0, min(args.round - (time.time() - r0), end - time.time())))
    return 0


def report(args) -> int:
    since, until = args.since and when(args.since), args.until and when(args.until)
    by = defaultdict(list)
    for line in open(args.file):
        r = json.loads(line)
        if "req" in r and (not since or r["t"] >= since) and (not until or r["t"] < until):
            by[r["req"]].append(r)
    order = [p[0] for p in page_load("", "", "")]
    print("request | n | codes | wall ms | lane+gate ms | slot wait ms | worker block ms")
    for label in order + sorted(set(by) - set(order)):
        rs = by.get(label)
        if not rs:
            continue
        codes = defaultdict(int)
        for r in rs:
            codes[str(r.get("code") or r.get("error", "error")[:20])] += 1
        hs = [r["host"] for r in rs if r.get("host")]
        work = [r.get("worker_total_ms", 0) + r["host"]["dispatch_ms"]
                for r in rs if "dispatch_ms" in (r.get("host") or {})]
        print(" | ".join([label, str(len(rs)), json.dumps(dict(codes)),
                          spread([r["wall_ms"] for r in rs], "%d"),
                          spread([h.get("queue_ms", 0) - h.get("queue_capacity_ms", 0) for h in hs], "%d"),
                          spread([h.get("queue_capacity_ms", 0) for h in hs], "%d"), spread(work, "%d")]))
    per = defaultdict(int)
    for rs in by.values():
        for r in rs:
            per[(r["round"], r["kernel"])] += r["wall_ms"]
    print("page load (one kernel, every request in sequence) wall ms p50/p95/max:",
          spread(list(per.values()), "%d"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--kernel", action="append", required=True, help="NAME:FUNCTION:ARCH")
    r.add_argument("--base", default=DEFAULT_BASE)
    r.add_argument("--round", type=float, default=120.0)
    r.add_argument("--duration", type=float, default=1800.0)
    p = sub.add_parser("report")
    p.add_argument("file")
    p.add_argument("--since")
    p.add_argument("--until")
    args = ap.parse_args(argv)
    return run(args) if args.cmd == "run" else report(args)


if __name__ == "__main__":
    sys.exit(main())
