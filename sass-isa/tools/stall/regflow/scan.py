#!/usr/bin/env python3
"""Whole-kernel vectorization-candidate scanner.

Every same-block candidate goes to the real pair solvers: FFMA pairs with the
same guard and modifiers (pairs.pair_ffma2), and same-base LDG pairs one
element apart (pairs.merge_loads). Feasible candidates rank first by
issue-slot savings (``savings_estimate: "issue_slots"``; cycles would need
the scheduler on the rewritten kernel), then by distance. Refusals are kept,
capped, with their reasons.
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from regflow import pairs as rpairs  # noqa: E402

_ADDR_RE = rpairs._ADDR_RE

_LDG_WIDTH = {"": 4, "32": 4, "64": 8, "128": 16}


def _root_mods_guard(prog, i):
    inst = prog.insts[i]
    text = inst.text.strip()
    guard = ""
    if text.startswith("@"):
        guard, text = text.split(None, 1)
    opc = text.split(None, 1)[0]
    parts = opc.split(".")
    return guard, parts[0], tuple(sorted(parts[1:]))


def _ldg_shape(prog, i):
    """(base_text, offset, width_bytes) for a plain LDG, else None."""
    inst = prog.insts[i]
    guard, root, mods = _root_mods_guard(prog, i)
    if root != "LDG":
        return None
    width = None
    for m in mods:
        if m in ("32", "64", "128"):
            width = m
    if width in ("64", "128"):
        return None  # already wide; v1 pairs .32 only
    text = inst.text.split(None, 1)[1] if " " in inst.text else ""
    ops = [o.strip() for o in text.split(",", 1)]
    if len(ops) != 2:
        return None
    am = _ADDR_RE.match(ops[1])
    if not am:
        return None
    off = int(am.group(2).lstrip("+"), 16) if am.group(2) else 0
    return am.group(1), off, _LDG_WIDTH[width or ""]


def scan_kernel(ka, max_refused=40):
    """Candidate census + solver verdicts for one kernel."""
    prog = ka.program
    blocks = ka.liveness.cfg.blocks
    out = {"ffma2": [], "ldg": [], "savings_estimate": "issue_slots",
           "refusal_census": collections.Counter()}

    for s, e in blocks:
        idxs = range(s, e)
        # FFMA pairs: same guard and modifier set, adjacent first
        ffma = [i for i in idxs
                if _root_mods_guard(prog, i)[1] == "FFMA"]
        seen = set()
        for a_pos, i in enumerate(ffma):
            for j in ffma[a_pos + 1:]:
                gi, _ri, mi = _root_mods_guard(prog, i)
                gj, _rj, mj = _root_mods_guard(prog, j)
                if gi != gj or mi != mj or (i, j) in seen:
                    continue
                seen.add((i, j))
                r = rpairs.pair_ffma2(ka, i, j)
                row = {"insts": [i, j], "distance": j - i,
                       "feasible": not r["refused"],
                       "reasons": r["reasons"],
                       "merged_text": r["merged_text"],
                       "slots_saved": 1 if not r["refused"] else 0}
                out["ffma2"].append(row)
                for reason in r["reasons"]:
                    out["refusal_census"][reason] += 1

        # LDG pairs: same base text, offsets exactly one element apart
        by_base = collections.defaultdict(list)
        for i in idxs:
            shape = _ldg_shape(prog, i)
            if shape:
                by_base[shape[0]].append((shape[1], shape[2], i))
        for base, rows in by_base.items():
            rows.sort()
            for k in range(len(rows) - 1):
                (o1, w1, i), (o2, _w2, j) = rows[k], rows[k + 1]
                if o2 - o1 != w1:
                    continue
                r = rpairs.merge_loads(ka, (i, j), assume_aligned=True)
                row = {"insts": [i, j], "distance": abs(j - i),
                       "feasible": not r["refused"],
                       "reasons": r["reasons"],
                       "merged_text": r["merged_text"],
                       "alignment_assumption": r["alignment_assumption"],
                       "slots_saved": 1 if not r["refused"] else 0}
                out["ldg"].append(row)
                for reason in r["reasons"]:
                    out["refusal_census"][reason] += 1

    for key in ("ffma2", "ldg"):
        rows = out[key]
        rows.sort(key=lambda r: (-r["slots_saved"], r["distance"],
                                 r["insts"]))
        feas = [r for r in rows if r["feasible"]]
        refu = [r for r in rows if not r["feasible"]][:max_refused]
        out[key] = {"n_candidates": len(rows), "n_feasible": len(feas),
                    "feasible": feas, "refused_sample": refu}
    out["refusal_census"] = dict(sorted(out["refusal_census"].items()))
    return out
