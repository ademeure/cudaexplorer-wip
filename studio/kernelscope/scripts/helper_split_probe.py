#!/usr/bin/env python3
"""helper_split_probe: does the splitter reach inside an inlined helper?

The before/after instrument for splitting inside inlined helpers: for one SASS opcode in
one kernel, how many distinct split Parts do its instructions land on, and how deep in the inline
chain? Two attributions: ``own`` (the deepest inline frame joins a Part, as the SASS pane keys)
and ``chain`` (any frame of the ``nvdisasm -gi`` chain does; a one-``asm`` helper owns nothing
at depth 0 yet is on the path). It also runs verify_equivalence for the same configuration:
coverage on a split that changed the machine code is worthless.

    scripts/helper_split_probe.py --arch sm_120a --kernel gemv_v3 --op FHFMA \
        [-I DIR]... [--json out.json] FILE.cu
    scripts/helper_split_probe.py --compare before.json after.json

Each run splits under every ``--configs`` entry (default and ``inline_helpers``).
Compile-only: nvcc -lineinfo -cubin + nvdisasm -gi.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from lineinfo_split import clang_setup, cuda_shim, nvtools    # noqa: E402
from lineinfo_split.splitter import (                         # noqa: E402
    FUNC_KINDS, is_device_fn, is_global_fn, marked_inline_helper,
    walk_in_files, safe_kind, split_source)
from lineinfo_split.verify import verify_equivalence          # noqa: E402

SCHEMA = "helper_split_probe@1"

CONFIGS: Dict[str, dict] = {
    "default": {},
    "inline_helpers": {"split_inline_helpers": True},
}


def _key(part: dict, default_file: str) -> Tuple[str, int]:
    """The project's SASS<->part join key (pipeline.py's ``line_to_part``)."""
    return (os.path.basename(part.get("file") or default_file),
            part.get("logical_line") or part["out_line"])


def orig_functions(path: str, arch_num: int, includes: List[str],
                   parse_mode: str) -> List[Tuple[int, int, str, bool, bool]]:
    """``(start_line, end_line, name, is_marked_inline_helper, is_global)`` per device function
    defined in the original file, by the splitter's own predicates, in original-source lines
    (``Part.start_line``'s space)."""
    mode = clang_setup.resolve_parse_mode(parse_mode)
    args = (clang_setup.cuda_clang_args(arch_num, includes) if mode == "cuda"
            else cuda_shim.clang_args(includes, arch_num))
    with open(path, "rb") as fh:
        src = fh.read()
    tu = clang_setup.get_index().parse(path, args=args,
                                       unsaved_files=[(path, src)])
    abspath = os.path.realpath(path)
    out: List[Tuple[int, int, str, bool, bool]] = []
    seen = set()
    for cur in walk_in_files(tu, abspath.__eq__, {}):
        if not (safe_kind(cur) in FUNC_KINDS and cur.is_definition()
                and is_device_fn(cur)):
            continue
        f = cur.extent.start.file
        try:
            if f is None or os.path.realpath(f.name) != abspath:
                continue
        except Exception:                        # noqa: BLE001
            continue
        span = (cur.extent.start.line, cur.extent.end.line)
        if span in seen:
            continue
        seen.add(span)
        body = next((c for c in cur.get_children()
                     if safe_kind(c) == "COMPOUND_STMT"), None)
        marked = bool(body is not None
                      and marked_inline_helper(cur, body, src))
        out.append((span[0], span[1], cur.spelling or "?", marked,
                    is_global_fn(cur)))
    out.sort()
    return out


def probe_one(path: str, workdir: str, arch: str, includes: List[str],
              kernel: str, op: str, cfg_name: str, parse_mode: str) -> dict:
    name = os.path.basename(path)
    rec: dict = {"config": cfg_name, "file": os.path.abspath(path),
                 "name": name, "arch": arch, "kernel": kernel, "op": op}
    outdir = os.path.join(workdir, cfg_name)
    os.makedirs(outdir, exist_ok=True)
    # keep the basename: nvdisasm and the parts carry basenames, renaming zeroes every join
    out_cu = os.path.join(outdir, name)
    arch_num = int("".join(c for c in arch if c.isdigit())) * 10

    try:
        res = split_source(path, output_path=out_cu, arch=arch_num,
                           extra_includes=includes or None,
                           parse_mode=parse_mode, **CONFIGS[cfg_name])
    except Exception as e:                       # noqa: BLE001
        rec["error"] = f"split: {type(e).__name__}: {e}"
        return rec
    parts = [p.to_dict() for p in res.parts]
    rec["parse_mode"] = res.parse_mode
    rec["stmts_transformed"] = res.stmts_transformed
    rec["stmts_tracked"] = res.stmts_tracked
    rec["parts_total"] = len(parts)
    rec["notes"] = list(res.notes)

    try:
        fns = orig_functions(path, arch_num, includes, parse_mode)
    except Exception as e:                       # noqa: BLE001
        fns = []
        rec["error_fns"] = f"{type(e).__name__}: {e}"
    rec["helpers"] = [f[2] for f in fns if f[3]]

    extra: List[str] = []
    for d in includes:
        extra += ["-I", d]
    extra += ["-I", os.path.dirname(os.path.abspath(path))]

    # the contract: SASS identity, same configuration
    try:
        eq = verify_equivalence(path, out_cu, arch=arch, extra=extra)
        rec["identical"] = bool(eq.identical)
        rec["functions_identical"] = sum(1 for f in eq.functions if f.identical)
        rec["functions_total"] = len(eq.functions)
        rec["diverged"] = [f.func for f in eq.functions if not f.identical]
    except Exception as e:                       # noqa: BLE001
        rec["identical"] = None
        rec["error_verify"] = f"{type(e).__name__}: {e}"

    cubin = os.path.join(outdir, "split.cubin")
    cp = nvtools.compile_cubin(out_cu, cubin, arch=arch, lineinfo=True,
                               opt="-O3", extra=extra)
    if cp.returncode != 0:
        tail = [L for L in (cp.stderr or "").strip().splitlines() if L.strip()]
        rec["error"] = "nvcc: " + (tail[-1] if tail else "failed")
        return rec
    try:
        insns = nvtools.disasm(cubin, inline_info=True)
    except Exception as e:                       # noqa: BLE001
        rec["error"] = f"nvdisasm: {type(e).__name__}: {e}"
        return rec

    by_key: Dict[Tuple[str, int], List[int]] = {}
    for idx, p in enumerate(parts):
        by_key.setdefault(_key(p, name), []).append(idx)

    sel = [i for i in insns
           if i.idx >= 0 and (kernel in (i.func or ""))
           and (i.sass or "").split()[0].split(".")[0] == op]
    rec["op_count"] = len(sel)
    rec["kernel_insns"] = sum(1 for i in insns
                              if i.idx >= 0 and kernel in (i.func or ""))

    own_parts, chain_parts, own_lines, chain_depth = set(), set(), set(), {}
    own_hits = chain_hits = 0
    for i in sel:
        chain = i.chain or ([(i.file, i.line)] if i.file and i.line else [])
        if not chain:
            continue
        own_lines.add(chain[0])
        d0 = by_key.get(chain[0])
        if d0:
            own_hits += 1
            own_parts.update(d0)
        hit_depth = None
        for depth, fr in enumerate(chain):
            ids = by_key.get(fr)
            if ids:
                chain_parts.update(ids)
                if hit_depth is None:
                    hit_depth = depth
        if hit_depth is not None:
            chain_hits += 1
            chain_depth[hit_depth] = chain_depth.get(hit_depth, 0) + 1

    rec["op_own_part_hits"] = own_hits
    rec["op_own_distinct_parts"] = len(own_parts)
    rec["op_own_distinct_lines"] = len(own_lines)
    rec["op_chain_part_hits"] = chain_hits
    rec["op_chain_distinct_parts"] = len(chain_parts)
    rec["op_first_hit_depth"] = {str(k): v for k, v in sorted(chain_depth.items())}
    # temp: a real sub-expression Part; empty temp: a whole-statement tracking Part (not split)
    rec["op_own_parts_with_temp"] = sum(1 for i in own_parts if parts[i].get("temp"))
    rec["op_chain_parts_with_temp"] = sum(1 for i in chain_parts if parts[i].get("temp"))
    rec["op_own_part_detail"] = sorted(
        ({"idx": i, "line": parts[i].get("logical_line") or parts[i]["out_line"],
          "op": parts[i].get("op"), "temp": parts[i].get("temp", ""),
          "text": " ".join((parts[i].get("text") or "").split())[:60]}
         for i in own_parts), key=lambda d: d["line"])

    # Whole-kernel attribution, so a win that costs elsewhere shows. `chain_a_SUBEXPR_part`
    # separates a split helper body (temp'd Parts) from a merely tracked one; it is what
    # entering helpers buys and is invisible in `chain_a_part`.
    k_own = k_chain = k_chain_temp = 0
    per_op: Dict[str, dict] = {}
    for i in insns:
        if i.idx < 0 or kernel not in (i.func or ""):
            continue
        chain = i.chain or ([(i.file, i.line)] if i.file and i.line else [])
        if not chain:
            continue
        mnem = (i.sass or "").split()[0].split(".")[0] if i.sass else "?"
        e = per_op.setdefault(mnem, {"n": 0, "parts": set(), "temp_parts": set()})
        e["n"] += 1
        if by_key.get(chain[0]):
            k_own += 1
        hit = False
        hit_temp = False
        for fr in chain:
            for pi in by_key.get(fr, ()):  # noqa: PERF401
                hit = True
                e["parts"].add(pi)
                if parts[pi].get("temp"):
                    hit_temp = True
                    e["temp_parts"].add(pi)
        k_chain += int(hit)
        k_chain_temp += int(hit_temp)
    rec["kernel_insns_own_a_part"] = k_own
    rec["kernel_insns_chain_a_part"] = k_chain
    rec["kernel_insns_chain_a_subexpr_part"] = k_chain_temp
    rec["per_op"] = {k: {"n": v["n"], "parts": len(v["parts"]),
                         "subexpr_parts": len(v["temp_parts"])}
                     for k, v in sorted(per_op.items(),
                                        key=lambda kv: -kv[1]["n"])}

    # Per-helper ledger, charged by original-source Part.start_line: `pointable` owns an
    # instruction at the deepest frame, `chain_only` is only on some chain, `zero` neither.
    own_n: Dict[Tuple[str, int], int] = {}
    touch_n: Dict[Tuple[str, int], int] = {}
    for i in insns:
        if i.idx < 0:
            continue
        chain = i.chain or ([(i.file, i.line)] if i.file and i.line else [])
        if not chain:
            continue
        own_n[chain[0]] = own_n.get(chain[0], 0) + 1
        for fr in dict.fromkeys(chain):
            touch_n[fr] = touch_n.get(fr, 0) + 1
    # keyed by index: overloads share a name and a name key would merge them
    ledger: Dict[int, dict] = {}
    for i, (fs, fe, fname, marked, is_glob) in enumerate(fns):
        ledger[i] = {"name": fname, "lines": [fs, fe],
                     "marked_inline_helper": marked,
                     "global": is_glob, "subexpr_parts": 0,
                     "pointable": 0, "chain_only": 0, "zero": 0,
                     "insns_owned": 0}
    for p in parts:
        if not p.get("temp") or p.get("probe"):
            continue
        sl = p.get("start_line") or 0
        hit = None
        for i, (fs, fe, _n, _m, _g) in enumerate(fns):   # innermost wins
            if fs <= sl <= fe and (hit is None
                                   or (fe - fs) < (fns[hit][1] - fns[hit][0])):
                hit = i
        if hit is None:
            continue
        e = ledger[hit]
        k = _key(p, name)
        e["subexpr_parts"] += 1
        n_o, n_t = own_n.get(k, 0), touch_n.get(k, 0)
        e["insns_owned"] += n_o
        if n_o:
            e["pointable"] += 1
        elif n_t:
            e["chain_only"] += 1
        else:
            e["zero"] += 1
    rec["per_helper"] = {f"{v['name']}@{v['lines'][0]}": v
                         for v in ledger.values() if v["subexpr_parts"]}
    return rec


_COLS = (("config", 16), ("identical", 10), ("op_count", 9),
         ("op_own_distinct_parts", 10), ("op_own_parts_with_temp", 10),
         ("op_chain_distinct_parts", 12), ("op_chain_parts_with_temp", 12),
         ("kernel_insns_own_a_part", 10), ("kernel_insns_chain_a_part", 10),
         ("kernel_insns_chain_a_subexpr_part", 10))
_HDR = ("config", "identical", "op_n", "own_parts", "own_temp",
        "chain_parts", "chain_temp", "k_own", "k_chain", "k_chain_sub")


def _table(recs: List[dict]) -> str:
    out = ["  ".join(h.ljust(w) for h, (_, w) in zip(_HDR, _COLS))]
    out.append("-" * len(out[0]))
    for r in recs:
        if "error" in r:
            out.append(f"{r['config']:16}  ERROR: {r['error']}")
            continue
        out.append("  ".join(str(r.get(c, "")).ljust(w) for (c, w) in _COLS))
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--arch", default="sm_120a")
    ap.add_argument("--kernel", default="gemv_v3")
    ap.add_argument("--op", default="FHFMA")
    ap.add_argument("-I", dest="includes", action="append", default=[])
    ap.add_argument("--parse-mode", default="auto")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--json")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()

    if a.compare:
        before, after = (json.load(open(p)) for p in a.compare)
        b = {r["config"]: r for r in before["runs"]}
        for r in after["runs"]:
            o = b.get(r["config"])
            print(f"[{r['config']}]")
            for k in ("identical", "op_own_distinct_parts",
                      "op_own_parts_with_temp", "op_chain_distinct_parts",
                      "op_chain_parts_with_temp", "kernel_insns_own_a_part",
                      "kernel_insns_chain_a_part",
                      "kernel_insns_chain_a_subexpr_part", "parts_total"):
                ov, nv = (o or {}).get(k), r.get(k)
                flag = "" if ov == nv else "   <-- CHANGED"
                print(f"   {k:28} {ov} -> {nv}{flag}")
        return 0

    if not a.files:
        ap.error("need at least one FILE.cu")
    cfgs = [c for c in a.configs.split(",") if c]
    for c in cfgs:
        if c not in CONFIGS:
            ap.error(f"unknown config {c!r}; have {sorted(CONFIGS)}")
    runs: List[dict] = []
    with tempfile.TemporaryDirectory(prefix="hsprobe_") as td:
        for f in a.files:
            for c in cfgs:
                runs.append(probe_one(f, os.path.join(td, os.path.basename(f)),
                                      a.arch, a.includes, a.kernel, a.op, c,
                                      a.parse_mode))
    print(_table(runs))
    for r in runs:
        if r.get("per_helper"):
            print(f"\n[{r['config']}] per-function sub-expression ledger "
                  f"(H = __forceinline__ helper, G = __global__):")
            print("   fn                          lines      sub  point  chain0"
                  "  zero  insns")
            for fn, e in sorted(r["per_helper"].items(),
                                key=lambda kv: kv[1]["lines"]):
                tag = ("H" if e["marked_inline_helper"] else
                       ("G" if e["global"] else "d"))
                print(f"   {tag} {fn:24.24} {e['lines'][0]:4}-{e['lines'][1]:<4} "
                      f"{e['subexpr_parts']:5} {e['pointable']:5} "
                      f"{e['chain_only']:6} {e['zero']:5} {e['insns_owned']:6}")
    for r in runs:
        if r.get("op_own_part_detail"):
            print(f"\n[{r['config']}] Parts owned by {r['op']} "
                  f"({r['op_own_distinct_parts']} distinct):")
            for d in r["op_own_part_detail"]:
                print(f"   line {d['line']:4}  {d['op'] or '-':8} "
                      f"temp={d['temp'] or '-':8} {d['text']}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"schema": SCHEMA, "runs": runs}, fh, indent=1)
        print(f"\n[json] {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
