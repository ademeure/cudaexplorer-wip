#!/usr/bin/env python3
"""regflow.depcheck: reaching-def-graph purity checker.

A pure rename must not add, remove or redirect a reaching-def edge (site,
unit@site, def, unit@def, kind), kind "use" for a read's reaching defs and
"merge" for the values a non-killing def merges through, def -1 = entry
state. The two unit columns are equal within a program but map separately
under a rename, so redirecting a use to another output of the same def still
mismatches. ``check_pure_rename`` compares the renamed original's edges with
an independent dataflow on the rewritten program; [] means pure.

The CLI is the FIX 4 differential: renames accepted under the new poison
semantics but refused under ``program.LEGACY_EXACT_POISON`` are applied and
checked; exit 1 on any break.

    PYTHONHASHSEED=0 python3 tools/stall/regflow/depcheck.py \
        --pool <pool.pkl> --index 19 \
        [--mode simple|full] [--limit N] [--learned PATH]
"""

import argparse
import json
import os
import re
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import sass_rw  # noqa: E402
from sass_sched.cfg import run_dataflow  # noqa: E402
from regflow import program as rprog  # noqa: E402
from regflow import regflow_native  # noqa: E402
from regflow.liveness import ENTRY, Liveness  # noqa: E402
from regflow.program import N_UNITS, Program, units_of  # noqa: E402

_NAME_RE = re.compile(r"^(UR|UP|R|P)(\d+)$")


def reaching_edges(program, cfg):
    """frozenset of (site, unit@site, def, unit@def, kind) edges: liveness.Webs'
    transfer semantics without its union-find, so an independent check.
    Hidden-descriptor arches refuse: text-only Programs here would miss the
    sm_8x descriptor UR reads.
    """
    from .program import is_hidden_desc_arch
    if is_hidden_desc_arch(getattr(program, "arch", None)):
        raise ValueError(
            f"reaching_edges unsupported on hidden-descriptor arch "
            f"{program.arch}: text-reconstructed Programs lose the encoded "
            f"descriptor UR reads (regflow/program.py hidden_desc_urs)")
    return regflow_native.run("reaching_edges", _reaching_edges_py, program, cfg)


def _reaching_edges_py(program, cfg):
    """LEGACY: reaching_edges' Python body."""
    insts = program.insts
    nu = N_UNITS
    init = tuple([frozenset((ENTRY,))] * nu)

    def transfer(b, in_val):
        s, e = cfg.blocks[b]
        lst = None
        for i in range(s, e):
            inst = insts[i]
            if not inst.writes:
                continue
            if lst is None:
                lst = list(in_val)
            for u in units_of(inst.writes):
                if (inst.kill >> u) & 1:
                    lst[u] = frozenset((i,))
                else:
                    lst[u] = lst[u] | frozenset((i,))
        return tuple(lst) if lst is not None else in_val

    def join(incoming):
        vals = [v for _src, _kind, v in incoming]
        if len(vals) == 1:
            return vals[0]
        out = []
        for cols in zip(*vals):
            s = cols[0]
            for c in cols[1:]:
                s = s | c
            out.append(s)
        return tuple(out)

    if not program.n:
        return frozenset()
    in_map, _out = run_dataflow(cfg, transfer, join, init,
                                direction="forward")
    edges = set()
    for b, (s, e) in enumerate(cfg.blocks):
        state = list(in_map[b])
        for i in range(s, e):
            inst = insts[i]
            for u in units_of(inst.reads):
                for d in state[u]:
                    edges.add((i, u, d, u, "use"))
            for u in units_of(inst.writes):
                if (inst.kill >> u) & 1:
                    state[u] = frozenset((i,))
                else:
                    for d in state[u]:
                        edges.add((i, u, d, u, "merge"))
                    state[u] = state[u] | frozenset((i,))
    return frozenset(edges)


def _occurrence_maps(program, query):
    """(use_map, def_map): {(inst, unit) -> renamed unit} over the query's web closure."""
    chosen = query["chosen"]
    m = _NAME_RE.match(chosen)
    inst = program.insts[query["inst"]]
    delta = int(m.group(2)) - inst.regs[query["reg"]].base
    use_map, def_map = {}, {}
    for j, rn in query["web"]["occs"]:
        attr = program.insts[j].regs[rn]
        for u in attr.read_units:
            use_map[(j, u)] = u + delta
        for u in attr.write_units:
            def_map[(j, u)] = u + delta
    return use_map, def_map


def check_pure_rename(texts, addrs, query, arch=None, base=None,
                      branch_targets=None):
    """Sorted edge differences ([] = pure). ``base`` may carry the original's
    precomputed (program, edges); ``branch_targets`` resolves BRX CFGs."""
    if base is None:
        p0 = Program(texts, addrs, arch=arch, branch_targets=branch_targets)
        e0 = reaching_edges(p0, Liveness(p0).cfg)
    else:
        p0, e0 = base
    new_texts = list(texts)
    for j, _old, new in query["rewrites"]:
        new_texts[j] = new
    p1 = Program(new_texts, addrs, arch=arch, branch_targets=branch_targets)
    e1 = reaching_edges(p1, Liveness(p1).cfg)
    use_map, def_map = _occurrence_maps(p0, query)
    expected = set()
    for (i, u, d, du, kind) in e0:
        mp = use_map if kind == "use" else def_map
        md = def_map.get((d, du), du)  # ENTRY (-1) never maps
        expected.add((i, mp.get((i, u), u), d, md, kind))
    return sorted(expected ^ set(e1))


def _renames(texts, addrs, arch, mode, legacy, branch_targets=None):
    """renames_all under the new or the legacy poison semantics; the hook is restored."""
    from regflow.rename import KernelAnalysis
    rprog.LEGACY_EXACT_POISON = legacy
    try:
        p = Program(texts, addrs, arch=arch, branch_targets=branch_targets)
        return p, KernelAnalysis(p, mode=mode).renames_all()
    finally:
        rprog.LEGACY_EXACT_POISON = False


def run_differential(texts, addrs, arch=None, mode="simple", limit=None,
                     branch_targets=None):
    """The FIX 4 differential on one kernel -> summary dict. Without
    ``branch_targets`` every BRX kernel refuses and the check is vacuous."""
    _p_old, old = _renames(texts, addrs, arch, mode, legacy=True,
                           branch_targets=branch_targets)
    p_new, new = _renames(texts, addrs, arch, mode, legacy=False,
                          branch_targets=branch_targets)
    old_refused = {(q["inst"], q["reg"]) for q in old if q["refused"]}
    accepted_new = [q for q in new if not q["refused"]]
    newly = [q for q in accepted_new
             if (q["inst"], q["reg"]) in old_refused]
    base = (p_new, reaching_edges(p_new, Liveness(p_new).cfg))
    checked, breaks = 0, []
    for q in newly if limit is None else newly[:limit]:
        diff = check_pure_rename(texts, addrs, q, arch=arch, base=base,
                                 branch_targets=branch_targets)
        checked += 1
        if diff:
            breaks.append({"inst": q["inst"], "reg": q["reg"],
                           "chosen": q["chosen"], "diff": diff[:20]})
    n_q = len(new)
    return {
        "mode": mode,
        "n_queries": n_q,
        "accepted_old": sum(1 for q in old if not q["refused"]),
        "accepted_new": len(accepted_new),
        "newly_accepted": len(newly),
        "checked": checked,
        "breaks": breaks,
        "exact_insts": sum(1 for x in p_new.insts if x.exact),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="FIX 4 dep-graph differential: newly-accepted renames "
                    "must be reaching-def-pure")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--mode", choices=("simple", "full"), default="simple")
    ap.add_argument("--limit", type=int, default=None,
                    help="max newly-accepted queries to check")
    from rsi_core import paths as rsi_paths
    ap.add_argument("--learned",
                    default=os.path.join(rsi_paths.sched_data_dir(),
                                         "learned_rw_v3.json"))
    ap.add_argument("--synth", default="",
                    help="synth-probed R/W table to layer on top")
    args = ap.parse_args(argv)
    if args.learned and os.path.exists(args.learned):
        sass_rw.load_learned(args.learned)
    if args.synth and os.path.exists(args.synth):
        sass_rw.load_synth(args.synth)
    k = rprog.select_kernel(rprog.load_pool(args.pool),
                            index=args.index, name=args.name)
    res = run_differential(k["texts"], k["addrs"], arch=k.get("arch"),
                           mode=args.mode, limit=args.limit,
                           branch_targets=k.get("branch_targets"))
    res["kernel"] = k.get("name")
    json.dump(res, sys.stdout, sort_keys=True, indent=1)
    sys.stdout.write("\n")
    return 1 if res["breaks"] else 0


if __name__ == "__main__":
    sys.exit(main())
