#!/usr/bin/env python3
"""Play the agent's side of the pair protocol (docs/PAIR_LOOP.md "For agents"): write a request to
`go` in the agent folder, wait on kscope-state.json, and print what came back, each kind as it lands.
The code's version, the kinds the person allows, the mode and the history file come from kscope-extra.json.

    python3 scripts/pair_demo.py FOLDER [--want time,ktime] [--mode fast|cheap] [--plan launch.toml]
                                        [--get time,ktime,ncu] [--focus kernel.cu:87] [--edit kernel.cu]
                                        [--timeout 600]

FOLDER is the one picked in KernelScope (watch → Agent → Pair in a folder…). `--edit FILE` first appends a
comment line to FILE in the folder, as an agent's edit would, so the request builds. `--plan FILE` saves
that folder file as the launch plan first. `--get` fetches those results whole into kscope-results/, and
the demo prints each file (an outline names its pages). `--focus` points the person's view at a source
line or `sass:0x2f0`. Everything goes through the folder, so no MCP is needed. Stdlib only; exit 0 when
the request is done, 1 when it was refused, cancelled, stopped or superseded, 2 on a timeout or no state.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time

STATE, EXTRA = "kscope-state.json", "kscope-extra.json"
FINAL = ("done", "refused", "cancelled", "stopped", "superseded")


def read_state(folder: str, name: str = STATE):
    try:
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None          # not there yet, or caught between two writes (the page swaps it whole)


def read_extra(folder: str, state: dict) -> dict:
    """The extra file of the state's publication. Between the page's two writes the extra file is the next
    publication's (it goes first), so this reads both again for up to 2 s, then takes the newest extra file ({} when
    the page wrote none)."""
    for _ in range(20):
        x = read_state(folder, EXTRA) or {}
        if x.get("base") == state.get("base"):
            return x
        time.sleep(0.1)
        state = read_state(folder) or state
    return x


def write_atomic(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def line_of(kind: str, e: dict) -> str:
    if not e:
        return f"  {kind}: no result for this code"
    bits = ["ok" if e.get("ok") else "FAILED: " + str(e.get("why") or "")]
    if "median_us" in e:
        bits.append(f"{e['median_us']} us" + (f" ({e['vs_baseline']} vs baseline)" if e.get("vs_baseline") else "")
                    + (f" ({e['vs_original']} vs original)" if e.get("vs_original") else ""))
    if e.get("headline"):
        bits.append(e["headline"])
    for w in e.get("top_waits") or []:
        bits.append(f"wait {round(100 * (w.get('share') or 0))}% at {w.get('at') or w.get('pc')}: {w.get('sass')}")
    if e.get("registers"):
        bits.append("registers " + ", ".join(f"{k} {v}" for k, v in e["registers"].items()))
    return f"  {kind} ({e.get('by', '?')}): " + " · ".join(bits)


def file_line(folder: str, key: str, path: str, pages: int) -> str:
    """A fetched result's file: its size, and how many page files its outline has (the state's `pages`)."""
    try:
        with open(os.path.join(folder, path), encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        return f"  {key}: {path} cannot be read ({e})"
    doc = json.loads(text)
    head = "ok" if not isinstance(doc, dict) or doc.get("ok") is not False else "refused: " + str(doc.get("error"))
    return f"  {key}: {path} ({len(text)} bytes, {head})" + (f", an outline of {pages} pages" if pages else "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--want", default="time,ktime", help="kinds, comma-separated (build, time, ktime, ncu, ...)")
    ap.add_argument("--mode", choices=("fast", "cheap"), default=None, help="default: the person's setting")
    ap.add_argument("--plan", default=None, help="save this folder file as the launch plan first")
    ap.add_argument("--get", default="", help="fetch these whole, comma-separated (plan, time, ktime, ncu, ...)")
    ap.add_argument("--focus", default=None, help="kernel.cu:87 or sass:0x2f0")
    ap.add_argument("--edit", default=None, help="append a comment line to this file first")
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args(argv)

    s = read_state(a.folder)
    if not s:
        print(f"no {STATE} in {a.folder}: pick this folder in KernelScope (watch → Agent → Pair in a folder…)")
        return 2
    x = read_extra(a.folder, s)
    print(f"kernel {s.get('kernel')} · code {x.get('version')} · may run: {', '.join(x.get('allowed') or []) or 'nothing'}"
          f" · mode {x.get('mode')}")
    if s.get("edited_by") == "human" and s.get("human_diff"):
        print("the person edited the code since the agent's last request:\n" + s["human_diff"])
    if s.get("human_focus"):
        print(f"the person points at {s['human_focus']}")
    # Read the state first, then the files, and copy its base token into your request.
    # A refused stale request needs a new edit on human_diff and the files, with the current base.
    if a.edit:
        with open(os.path.join(a.folder, a.edit), "a", encoding="utf-8") as f:
            f.write(f"// pair demo {time.strftime('%H:%M:%S')}\n")
        print(f"edited {a.edit}")

    # a request runs once per id, so an id must never repeat: not two runs in one second, nor the
    # same clock time on another day; and it stays within the 24 characters a history file name keeps
    rid = f"demo-{time.strftime('%H%M%S')}-{secrets.token_hex(3)}"
    req = {"id": rid, "want": [w.strip() for w in a.want.split(",") if w.strip()], "base": s.get("base")}
    if a.mode:
        req["mode"] = a.mode
    if a.plan:
        req["plan"] = a.plan
    if a.get:
        req["get"] = [g.strip() for g in a.get.split(",") if g.strip()]
    if a.focus:
        req["focus"] = a.focus
    write_atomic(os.path.join(a.folder, "go"), json.dumps(req) + "\n")
    print("go: " + json.dumps(req))

    t0, seen, r = time.monotonic(), set(), None
    while time.monotonic() - t0 < a.timeout:
        s = read_state(a.folder) or {}
        r = (s.get("requests") or {}).get(rid)
        if r:
            for kind in r.get("done") or []:
                if kind not in seen:                     # each result as it lands
                    seen.add(kind)
                    print(f"{time.monotonic() - t0:6.1f} s" + line_of(kind, (s.get("latest") or {}).get(kind))[1:])
            if r.get("state") in FINAL:
                break
        time.sleep(0.2)
    else:
        print(f"no answer to {rid} in {a.timeout:g} s (is the page open and the folder picked?)")
        return 2
    if r.get("why"):
        print(r["why"])
        if r.get("state") == "refused" and s.get("human_diff"):
            print(s["human_diff"])
    b = (s.get("latest") or {}).get("build")
    if b and b.get("by") == "agent":
        print(line_of("build", b))
    if r.get("plan"):
        p = r["plan"]
        print(f"  plan: {'saved' if p.get('ok') else 'NOT saved: ' + str(p.get('why'))}"
              + (f" (the server's answer: {p['file']})" if p.get("file") else ""))
    for key, path in (r.get("files") or {}).items():
        print(file_line(a.folder, key, path, int((r.get("pages") or {}).get(key) or 0)))
    for key, why in (r.get("not_fetched") or {}).items():
        print(f"  {key}: not fetched, {why}")
    for kind, why in (r.get("refused") or {}).items():
        print(f"  {kind}: refused, {why}")
    if r.get("cancelled"):
        print("  cancelled: " + ", ".join(r["cancelled"]))
    if r.get("by"):
        print(f"  superseded by request {r['by']}, which came with newer code")
    print(f"{rid}: {r.get('state')} · newest history file {read_extra(a.folder, s).get('history')}")
    return 0 if r.get("state") == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
