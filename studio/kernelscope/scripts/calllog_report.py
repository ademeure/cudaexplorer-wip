#!/usr/bin/env python3
"""Summarise a KernelScope call log (serve/calllog.py): calls per op, transport and client with
their outcomes and p50/p95 ms, the refusal and error codes, calls per day and per actor, and the
MCP clients that opened a session.

    python3 scripts/calllog_report.py [PATH ...] [--json]

A PATH is a log directory (its rotated ``calls-*.jsonl`` oldest first, then ``calls.jsonl``) or
one file; the default is ``work/serve/.calllog``, the serve's own when it runs from
studio/kernelscope/. A studio hosted on Modal keeps its log on the app's data Volume, so fetch it first with
``modal volume get APP-data kscope/work/.calllog DIR``. Stdlib only; a line that does not parse (a torn last
write) is counted and skipped.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

DEFAULT = os.path.join("work", "serve", ".calllog")
TEXT_KEYS = ("time", "op", "transport", "tool", "client", "actor", "outcome", "code")
OUTCOMES = ("ok", "failed", "refused", "error", "pending")


def files_of(paths: list) -> list:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(glob.escape(p), "calls-*.jsonl")))
            p = os.path.join(p, "calls.jsonl")
        if os.path.isfile(p):
            out.append(p)
    return out


def read(files: list):
    """``(records, skipped)``: every line that is a record, in file order."""
    recs, skipped = [], 0
    for f in files:
        with open(f, "rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    r = None
                if (isinstance(r, dict) and r.get("time") and r.get("op")
                        and all(isinstance(r[k], str) for k in TEXT_KEYS if r.get(k) is not None)):
                    recs.append(r)
                else:
                    skipped += 1
    return recs, skipped


def _rank(ms: list, p: float):
    """The nearest-rank percentile of sorted ``ms``."""
    return ms[max(0, math.ceil(p * len(ms)) - 1)] if ms else None


def _ranked(counter: Counter) -> list:
    return sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))


def summarise(recs: list, skipped: int, nfiles: int) -> dict:
    groups = defaultdict(list)
    for r in recs:
        groups[(r["op"], r.get("transport") or "-", r.get("client") or "-")].append(r)
    by_op = []
    for (op, transport, client), rs in groups.items():
        ms = sorted(r["ms"] for r in rs if isinstance(r.get("ms"), int))
        by_op.append({"op": op, "transport": transport, "client": client, "calls": len(rs),
                      "outcomes": dict(Counter(r.get("outcome") or "-" for r in rs)),
                      "p50_ms": _rank(ms, 0.5), "p95_ms": _rank(ms, 0.95),
                      "tools": dict(Counter(r["tool"] for r in rs if r.get("tool")))})
    by_op.sort(key=lambda g: (-g["calls"], g["op"], g["transport"], g["client"]))
    bad = Counter((r["outcome"], r.get("code") or "-", r["op"], r.get("transport") or "-")
                  for r in recs if r.get("outcome") in ("failed", "refused", "error"))
    days = defaultdict(Counter)
    for r in recs:
        days[r["time"][:10]][r.get("transport") or "-"] += 1
    actors = Counter((r.get("actor") or "-", r.get("transport") or "-") for r in recs)
    sessions = Counter((r.get("client") or "-", r.get("actor") or "-") for r in recs
                       if r["op"] == "initialize" and r.get("transport") == "mcp")
    times = sorted(r["time"] for r in recs)
    return {"calls": len(recs), "skipped": skipped, "files": nfiles,
            "first": times[0] if times else None, "last": times[-1] if times else None,
            "by_op": by_op,
            "refusals": [{"outcome": o, "code": c, "op": op, "transport": t, "calls": n}
                         for (o, c, op, t), n in _ranked(bad)],
            "by_day": [{"day": d, "calls": sum(c.values()), "transports": dict(sorted(c.items()))}
                       for d, c in sorted(days.items())],
            "by_actor": [{"actor": a, "transport": t, "calls": n} for (a, t), n in _ranked(actors)],
            "mcp_clients": [{"client": c, "actor": a, "sessions": n}
                            for (c, a), n in _ranked(sessions)]}


def _table(title: str, cols: tuple, rows: list) -> str:
    cells = [[str("-" if v is None else v) for v in r] for r in rows]
    width = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(cols)]
    return "\n".join(["", title] + ["  ".join(v.ljust(w) for v, w in zip(r, width)).rstrip()
                                    for r in [list(cols)] + cells])


def render(rep: dict) -> str:
    tr = sorted({t for d in rep["by_day"] for t in d["transports"]})
    return "\n".join((
        f"{rep['calls']} calls, {rep['first']} to {rep['last']} ({rep['files']} files, "
        f"{rep['skipped']} unreadable lines skipped)",
        _table("calls by op, transport and client",
               ("op", "transport", "client", "calls") + OUTCOMES + ("p50_ms", "p95_ms", "tools"),
               [(g["op"], g["transport"], g["client"], g["calls"],
                 *(g["outcomes"].get(o, 0) for o in OUTCOMES), g["p50_ms"], g["p95_ms"],
                 ",".join(f"{t}:{n}" for t, n in sorted(g["tools"].items())) or "-")
                for g in rep["by_op"]]),
        _table("failure, refusal and error codes", ("outcome", "code", "op", "transport", "calls"),
               [tuple(r.values()) for r in rep["refusals"]]),
        _table("calls per day (UTC)", ("day", "calls", *tr),
               [(d["day"], d["calls"], *(d["transports"].get(t, 0) for t in tr))
                for d in rep["by_day"]]),
        _table("calls by actor and transport", ("actor", "transport", "calls"),
               [tuple(r.values()) for r in rep["by_actor"]]),
        _table("MCP sessions (initialize) by client and actor", ("client", "actor", "sessions"),
               [tuple(m.values()) for m in rep["mcp_clients"]])))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="*", default=[DEFAULT],
                    help="call log directories or files (default: %(default)s)")
    ap.add_argument("--json", action="store_true", help="the summary as JSON")
    a = ap.parse_args(argv)
    for _ in range(3):          # a live log may rotate or prune while it is read: read it again
        files = files_of(a.paths)
        if not files:
            print(f"no call log at {', '.join(a.paths)}", file=sys.stderr)
            return 1
        try:
            recs, skipped = read(files)
        except FileNotFoundError:
            continue
        if files_of(a.paths) == files:
            break
    else:
        print("the log kept changing while it was read: run the report again", file=sys.stderr)
        return 1
    rep = summarise(recs, skipped, len(files))
    print(json.dumps(rep, indent=1) if a.json else render(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
