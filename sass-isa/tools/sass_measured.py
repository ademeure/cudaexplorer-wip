#!/usr/bin/env python3
"""Measured-silicon lookups over the ISA census store measured/data/isa/<arch>/ (read-only, no server).

    python3 tools/sass_measured.py sm_103a [MUFU | MUFU_0908] [--json]

Prints every solo-warp cadence record (one row per timed spelling, never merged),
saturated aggregates, NCU pipe attributions, producer->consumer latency pairs, and
functional-law digests. Cadence is an issue interval, not a peak; latency is only ever
a pair; a missing axis prints as absent, never as zero; nothing transfers between SMs.
Store: $WIKI_ISA_DATA, else the nearest measured/data/isa above this file.
"""
from __future__ import annotations

import gzip
import json
import os
import sys


def configured_store_root() -> "str | None":
    env = os.environ.get("WIKI_ISA_DATA")
    if env is not None and env != "":
        stripped = env.strip()
        return os.path.expanduser(stripped) if stripped else env
    d = os.path.dirname(os.path.abspath(__file__))
    while True:
        cand = os.path.join(d, "measured", "data", "isa")
        if os.path.isdir(cand):
            return cand
        nd = os.path.dirname(d)
        if nd == d:
            return None
        d = nd


def store_root() -> "str | None":
    root = configured_store_root()
    return root if root and os.path.isdir(root) else None


def _load(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _base_of(rec: dict) -> str:
    b = rec.get("base")
    if isinstance(b, str) and b:
        return b
    t = str(rec.get("text") or "").strip()
    return t.split(".", 1)[0].split(" ", 1)[0]


def query(arch: str, what: "str | None") -> dict:
    """Everything the store holds for an arch, optionally one opcode or one exact variant key."""
    root = store_root()
    if not root:
        return {"ok": False, "error": "no measured/data/isa store found "
                                      "(set WIKI_ISA_DATA)"}
    d = os.path.join(root, arch)
    if not os.path.isdir(d):
        have = sorted(x for x in os.listdir(root)
                      if os.path.isdir(os.path.join(root, x)))
        return {"ok": False, "error": f"no census for {arch}",
                "measured_archs": have}
    summary = _load(os.path.join(d, "manifest.summary.json")) or {}
    out: dict = {"ok": True, "arch": arch, "store": d,
                 "schema_sha": summary.get("schema_sha"),
                 "note": ("cadence = solo-warp issue interval, NOT a peak; "
                          "latency is a producer->consumer pair; "
                          "measurements never transfer between SMs")}

    def _keep(rec: dict) -> bool:
        if not what:
            return True
        return rec.get("variant") == what or _base_of(rec) == what

    thr = _load(os.path.join(d, "throughput.json"))
    rows = []
    seen = set()
    if isinstance(thr, list):
        for rec in thr:
            if not isinstance(rec, dict) or rec.get("superseded_by"):
                continue
            if not _keep(rec):
                continue
            row = {k: rec.get(k) for k in
                   ("variant", "base", "text", "mode", "cyop", "r2",
                    "occ_cyop_agg", "occ_ops_per_cy", "n_warps",
                    "quality", "unit", "batch")}
            # Append-only store: identical re-measurements collapse.
            key = (row.get("variant"), str(row.get("text")).strip(),
                   row.get("mode"), row.get("cyop"), row.get("occ_cyop_agg"))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    out["throughput"] = rows

    pipe = _load(os.path.join(d, "pipeline.json"))
    prows = []
    if isinstance(pipe, list):
        for rec in pipe:
            if not isinstance(rec, dict) or rec.get("superseded_by"):
                continue
            if str(rec.get("base")) == "HARNESS-BASELINE" or not _keep(rec):
                continue
            prows.append({k: rec.get(k) for k in
                          ("variant", "base", "text", "attributed",
                           "attributed_ports", "prior", "prior_verdict",
                           "unit")})
    out["pipes"] = prows

    lrows = []
    lat_path = os.path.join(d, "latency.jsonl.gz")
    if os.path.exists(lat_path):
        try:
            with gzip.open(lat_path, "rt") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        continue
                    # Latency records name their opcode as `producer_op`, or opcode queries lose
                    # their pairs.
                    if what and _base_of(rec) != what \
                            and rec.get("producer") != what \
                            and rec.get("producer_op") != what:
                        continue
                    lrows.append({k: rec.get(k) for k in
                                  ("unit", "producer_op", "producer",
                                   "consumer", "dest", "latency_cy",
                                   "clean_cy", "method", "scoreboard")})
        except OSError:
            pass
    out["latency_pairs"] = lrows

    # One file per base; functional-digest.json is the legacy shape.
    digdir = os.path.join(d, "functional-digest")
    if os.path.isdir(digdir):
        bases = sorted(x[:-5] for x in os.listdir(digdir)
                       if x.endswith(".json"))
        out["law_digest_bases"] = ([b for b in bases if b == what]
                                   if what else bases)
    else:
        dig = _load(os.path.join(d, "functional-digest.json"))
        if isinstance(dig, dict):
            bases = sorted((dig.get("by_base") or dig.get("opcodes") or {}))
            out["law_digest_bases"] = ([b for b in bases if b == what]
                                       if what else bases)
    return out


def _print_human(r: dict) -> None:
    if not r.get("ok"):
        print("ERROR:", r.get("error"))
        if r.get("measured_archs"):
            print("archs with a census:", ", ".join(r["measured_archs"]))
        return
    print(f"# {r['arch']} · {r['store']} · schema_sha {r.get('schema_sha')}")
    print(f"# {r['note']}")
    if r["throughput"]:
        print(f"\ncadence ({len(r['throughput'])} records — one per timed "
              "spelling; solo mode = 1 warp):")
        for t in r["throughput"]:
            if t.get("mode") == "occ1024" or t.get("cyop") is None:
                lead = (f"{t.get('occ_cyop_agg')} cy/op aggregate "
                        f"[{t.get('n_warps') or 32} warps, per SM]")
            else:
                lead = f"{t.get('cyop')} cy/op [solo] r2={t.get('r2')}"
            print(f"  {lead}  {t.get('variant')}  "
                  f"{(t.get('text') or '').strip()}")
    else:
        print("\ncadence: none recorded for this query")
    if r["pipes"]:
        print(f"\nNCU pipe attributions ({len(r['pipes'])}):")
        for p in r["pipes"]:
            print(f"  {p.get('attributed')} (prior {p.get('prior')}, "
                  f"verdict {p.get('prior_verdict')})  {p.get('variant')}  "
                  f"{(p.get('text') or '').strip()}")
    else:
        print("\npipes: none recorded for this query")
    if r["latency_pairs"]:
        print(f"\nlatency pairs ({len(r['latency_pairs'])}):")
        for l in r["latency_pairs"]:
            print(f"  {l.get('producer')} -> {l.get('consumer')}"
                  f"{' (' + str(l.get('dest')) + ')' if l.get('dest') else ''}"
                  f" = {l.get('latency_cy')} cy [{l.get('method')}]")
    else:
        print("\nlatency pairs: none recorded for this query")
    lb = r.get("law_digest_bases")
    if lb:
        print(f"\nfunctional-law digest present for: {', '.join(lb)}")


def _main(argv: list) -> int:
    args = [a for a in argv if not a.startswith("-")]
    as_json = "--json" in argv
    if not args:
        print(__doc__)
        return 2
    arch = args[0]
    what = args[1] if len(args) > 1 else None
    r = query(arch, what)
    if as_json:
        json.dump(r, sys.stdout, indent=1)
        print()
    else:
        _print_human(r)
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
