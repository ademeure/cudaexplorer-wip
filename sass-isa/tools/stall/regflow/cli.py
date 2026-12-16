#!/usr/bin/env python3
"""regflow CLI — renames, pair/merge solver, mobility, pressure.

  python3 tools/stall/regflow/cli.py rename      --pool C.pkl --index 0 \
      --inst 12 --reg R4 [--to R8] [--mode simple|full]
  python3 tools/stall/regflow/cli.py renames-all --pool C.pkl --index 0 \
      [--summary]                                # compact per-inst rows
  python3 tools/stall/regflow/cli.py pair-ffma2  --sass K.sass --insts 3,7
  python3 tools/stall/regflow/cli.py merge-loads --sass K.sass \
      --insts 3,5[,8,9] [--assume-aligned]
  python3 tools/stall/regflow/cli.py window      --sass K.sass --inst 4 \
      --which reads|writes|all [--align N]
  python3 tools/stall/regflow/cli.py mobility    --sass K.sass --inst 4 \
      [--regime 1|2|3] [--allow-load-over-store]
  python3 tools/stall/regflow/cli.py mobility-all --pool C.pkl --index 0 \
      [--regime N]                               # whole kernel, one pass
  python3 tools/stall/regflow/cli.py move        --pool C.pkl --index 0 \
      --inst 4 --to 1 [--regime 1|2|3] [--emit] [--arch sm_100a]
  python3 tools/stall/regflow/cli.py move-early  --sass K.sass --inst 6 \
      [--regime N] [--pin 3,4] [--no-move-memory] [--emit]
  python3 tools/stall/regflow/cli.py move-late   --sass K.sass --inst 6 ...
  python3 tools/stall/regflow/cli.py dual-path   --cubin K.cubin \
      --insts 7,8,9,10 [--mode predicated|branchy]
  python3 tools/stall/regflow/cli.py pressure    --sass file.sass
  python3 tools/stall/regflow/cli.py webs        --pool C.pkl --name K
  python3 tools/stall/regflow/cli.py scan        --sass K.sass
  python3 tools/stall/regflow/cli.py oracle-gate --corpus ~/corpus_build \
      [--glob '*.sm_120*.cubin'] [--limit N]     # liveness superset gate

`oracle-gate` hands over to oracle_gate.py. `pair-ffma2` is decode-verified
only (FFMA2 does not launch on sm_120a). `merge-loads` emits rewrites only under
--assume-aligned (alignment is not statically provable), and only at
feasibility level: control words are not recomputed. `mobility` reports, per
regime (1 current registers, 2 unlimited, 3 rename-assisted), how far a row can
move in its block and what stops it; `move` also runs the fail-closed scheduler
gate on both sequences. `move-early` / `move-late` move the dependence cone
(mover.py: fences are walls, --pin freezes). `dual-path` rewrites an LDG.32
group into one wide load behind a runtime alignment check (--mode is its
emission mode, --analysis-mode the web mode).

Input is a chunk-pool pickle (--index/--name) or --sass (addrs 16*i); --addr
may replace --inst. Output is JSON, deterministic under PYTHONHASHSEED=0. The
learned R/W table loads first: attribution caches key on it. Simple mode offers
block-local webs only, --mode full cross-block ones too.
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sass_rw                                    # noqa: E402
from regflow import program as rprog              # noqa: E402
from regflow.program import (CLASS_ORDER, R1_UNIT, names_of,  # noqa: E402
                             popcount_class)
from regflow.rename import KernelAnalysis         # noqa: E402
from regflow import mobility as rmob               # noqa: E402
from regflow import mover as rmover                 # noqa: E402
from regflow import pairs as rpairs                # noqa: E402
from rsi_core import paths as rsi_paths            # noqa: E402

DEFAULT_LEARNED = os.path.join(rsi_paths.sched_data_dir(),
                               "learned_rw_v3.json")


def _cubin_regcount(path):
    """Kernel regcount from cuobjdump (the hard budget ceiling); None when unavailable."""
    import subprocess
    import extract_dataset
    try:
        out = subprocess.run([extract_dataset.CUOBJDUMP,
                              "--dump-resource-usage", path],
                             capture_output=True, text=True, timeout=60)
        m = re.search(r"REG:\s*(\d+)", out.stdout)
        return int(m.group(1)) if m else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _cubin_arch(path):
    """sm_NNNa from nvdisasm's .target line; None when unavailable."""
    _tools = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    if _tools not in sys.path:
        sys.path.insert(0, _tools)
    try:
        from rsi_core import nvdisasm as nvd
        out = nvd.disasm(path, "-c", timeout=60)
    except Exception:
        return None
    for ln in out.splitlines()[:10]:
        if ".target" in ln:
            return ln.split()[-1].strip()
    return None


def _cubin_his(cubin, addrs):
    """Each row's real high control word, in extract_sass's order. A fence NOP (ptxas 13.5) is a fence
    only by its wait bits, so a move check on zeros would hoist a load above it: refuse instead."""
    from regflow import oracle
    enc, err = oracle.encodings_cubin(cubin)
    rows = [(a, w) for f in enc.values() for a, w in f.items()]
    if err or [a for a, _ in rows] != list(addrs):
        raise SystemExit("regflow: cannot read the control words of %s row for row (%s), and a move "
                         "check needs them (a waiting NOP is a fence)" % (cubin, err or "row mismatch"))
    return [w[1] for _, w in rows]


def _load_program(args):
    """(Program, his): pool and --cubin inputs keep their real high words; --sass gets zeros (its text
    has none, so a waiting NOP there is not seen as a fence)."""
    if getattr(args, "cubin", None):
        from regflow.emit_checks import extract_sass
        from regflow import brtargets
        addrs, texts = extract_sass(args.cubin)
        name = os.path.basename(args.cubin)
        arch = _cubin_arch(args.cubin)
        # extract_sass flattens every .text section, so BRX targets apply only
        # to a single-section cubin
        ct = brtargets.load_indirect_targets(args.cubin)
        bt = None
        if ct.n_text == 1 and len(ct.funcs) == 1:
            bt = next(iter(ct.funcs.values()))
        prog = rprog.Program(texts, addrs, name=name, arch=arch,
                             branch_targets=bt)
        if args.regcount is None:
            args.regcount = _cubin_regcount(args.cubin)
        return prog, _cubin_his(args.cubin, addrs)
    if args.sass:
        prog = rprog.from_sass(args.sass)
        return prog, [0] * prog.n
    if not args.pool:
        raise SystemExit("need --pool, --sass or --cubin")
    k = rprog.select_kernel(rprog.load_pool(args.pool),
                            index=args.index, name=args.name)
    # branch_targets ride load_pool's sidecar attach; absent -> the refusal stands
    prog = rprog.Program(k["texts"], k["addrs"], name=k.get("name"),
                         arch=k.get("arch"),
                         branch_targets=k.get("branch_targets"))
    return prog, list(k.get("his") or [0] * prog.n)


def _envelope(ka, cmd):
    p = ka.program
    return {
        "command": cmd,
        "kernel": p.name,
        "arch": p.arch,
        "n_insts": p.n,
        "mode": ka.mode,
        # both modes are covered by the oracle superset gate
        "validated": True,
        "budget": ka.budget,
        "cfg_unresolved": ka.liveness.unresolved,
        "n_blocks": len(ka.liveness.cfg.blocks),
        "opaque_insts": [i for i, x in enumerate(p.insts) if x.opaque],
        "barrier_insts": [i for i, x in enumerate(p.insts) if x.barrier],
        "assume_unknown_noncontrol": ka.assume_unknown_noncontrol,
        "unknown_roots": p.unknown_control_roots,
        "noncontrol_unknown_roots": p.noncontrol_unknown_roots,
        "indirect_roots": p.indirect_roots,
        "brx_resolved": ka.liveness.brx_resolved,
        "brx_refusal": p.brx_refusal,
    }


def _cmd_rename(ka, args):
    out = _envelope(ka, "rename")
    out["result"] = ka.rename_query(args.inst, args.reg, to=args.to)
    return out


def _cmd_renames_all(ka, args):
    out = _envelope(ka, "renames-all")
    results = ka.renames_all()
    if args.summary:
        # compact per-inst rows: no web dicts, no full target lists
        out["summary"] = True
        out["results"] = [
            {"inst": r["inst"], "reg": r["reg"], "refused": r["refused"],
             "reasons": r["reasons"], "n_targets": len(r["targets"]),
             "first_target": r["targets"][0] if r["targets"] else None}
            for r in results]
    else:
        out["results"] = results
    return out


def _resolve_inst(prog, args):
    """Resolve `--addr 0xNNNN` to `--inst`; a miss is an error."""
    if getattr(args, "addr", None) is None:
        if getattr(args, "inst", None) is None:
            raise SystemExit("need --inst or --addr")
        return
    if getattr(args, "inst", None) is not None:
        raise SystemExit("give --inst or --addr, not both")
    try:
        want = int(args.addr, 16)
    except ValueError:
        raise SystemExit("--addr must be a hex address like 0x1a0")
    matches = [i for i, a in enumerate(prog.addrs) if a == want]
    if not matches:
        lo = prog.addrs[0] if prog.addrs else 0
        hi = prog.addrs[-1] if prog.addrs else 0
        raise SystemExit(
            "--addr 0x%x matches no instruction of kernel %s "
            "(%d insts, addrs 0x%x..0x%x)"
            % (want, prog.name, prog.n, lo, hi))
    if len(matches) > 1:
        # section-relative addresses repeat in multi-function cubins
        raise SystemExit(
            "--addr 0x%x is ambiguous: instructions %s share it -- "
            "use --inst" % (want, matches))
    args.inst = matches[0]


def _cmd_pressure(ka, args):
    out = _envelope(ka, "pressure")
    hi = ka.budget["max_index"]
    points = []
    for i in range(ka.program.n):
        li = ka.liveness.live_in[i]
        free_r = sum(1 for u in range(0, hi + 1)
                     if u != R1_UNIT and not (li >> u) & 1)
        pt = {"idx": i, "addr": "0x%x" % ka.program.addrs[i],
              "text": ka.program.texts[i], "free_r": free_r,
              "live_in": names_of(li)}
        for kind in CLASS_ORDER:
            pt["live_%s" % kind.lower()] = popcount_class(li, kind)
        points.append(pt)
    out["points"] = points
    return out


def _parse_insts(spec, want=(2, 4)):
    try:
        idxs = [int(x) for x in spec.split(",")]
    except ValueError:
        raise SystemExit("--insts must be comma-separated integers")
    if len(idxs) not in want:
        raise SystemExit("--insts takes %s indices"
                         % " or ".join(str(w) for w in want))
    return idxs


def _cmd_pair_ffma2(ka, args):
    out = _envelope(ka, "pair-ffma2")
    i, j = _parse_insts(args.insts, want=(2,))
    out["result"] = rpairs.pair_ffma2(ka, i, j)
    return out


def _cmd_merge_loads(ka, args):
    out = _envelope(ka, "merge-loads")
    idxs = _parse_insts(args.insts, want=(2, 4))
    out["result"] = rpairs.merge_loads(
        ka, idxs, assume_aligned=args.assume_aligned)
    return out


def _cmd_window(ka, args):
    out = _envelope(ka, "window")
    out["result"] = rpairs.window_query(
        ka, args.inst, which=args.which, align=args.align)
    return out


def _relaxations(args):
    return (rmob.memdeps.RELAX_LOAD_OVER_STORE,) \
        if args.allow_load_over_store else ()


def _regimes(args):
    return (args.regime,) if args.regime else (1, 2, 3)


def _cmd_mobility(ka, args):
    out = _envelope(ka, "mobility")
    ma = rmob.MobilityAnalysis(ka, relaxations=_relaxations(args))
    out["result"] = ma.query(args.inst, regimes=_regimes(args))
    return out


def _cmd_mobility_all(ka, args):
    out = _envelope(ka, "mobility-all")
    ma = rmob.MobilityAnalysis(ka, relaxations=_relaxations(args))
    out["results"] = ma.query_all(regimes=_regimes(args))
    return out


def _cmd_move(ka, args):
    out = _envelope(ka, "move")
    out["result"] = rmob.request_move(
        ka, args.his, args.inst, args.to, regime=args.regime or 1,
        relaxations=_relaxations(args),
        arch=args.arch or ka.program.arch, emit=args.emit)
    return out


def _parse_pins(spec):
    if not spec:
        return ()
    try:
        return tuple(int(x) for x in spec.split(",") if x != "")
    except ValueError:
        raise SystemExit("--pin must be comma-separated integers")


def _cmd_move_early(ka, args):
    out = _envelope(ka, "move-early")
    out["result"] = rmover.move_cone(
        ka, args.his, args.inst, "earliest", regime=args.regime or 1,
        relaxations=_relaxations(args), pins=_parse_pins(args.pin),
        no_move_memory=args.no_move_memory,
        arch=args.arch or ka.program.arch, emit=args.emit)
    return out


def _cmd_move_late(ka, args):
    out = _envelope(ka, "move-late")
    out["result"] = rmover.move_cone(
        ka, args.his, args.inst, "latest", regime=args.regime or 1,
        relaxations=_relaxations(args), pins=_parse_pins(args.pin),
        no_move_memory=args.no_move_memory,
        arch=args.arch or ka.program.arch, emit=args.emit)
    return out


def _cmd_scan(ka, args):
    from regflow import scan as rscan
    out = _envelope(ka, "scan")
    out["scan"] = rscan.scan_kernel(ka)
    return out


def _cmd_dual_path(ka, args):
    from regflow import dualpath as rdual
    out = _envelope(ka, "dual-path")
    idxs = _parse_insts(args.insts, want=(2, 4))
    arch = args.arch or ka.program.arch
    rec = rdual.plan_dual_path(ka, args.his, idxs, mode=args.mode,
                               arch=arch)
    out["result"] = rec
    return out


def _cmd_webs(ka, args):
    out = _envelope(ka, "webs")
    ws = []
    for w in ka.webs.webs:
        ws.append({
            "id": w.id,
            "units": names_of(sum(1 << u for u in w.units)),
            "defs": [[j, names_of(1 << u)[0]] for (j, u) in w.defs],
            "uses": [[j, names_of(1 << u)[0]] for (j, u) in w.uses],
            "insts": sorted(w.insts),
            "entry": w.has_entry,
            "opaque": any(ka.program.insts[j].opaque for j in w.insts),
        })
    out["webs"] = ws
    return out


def query(argv):
    """The answer `main` prints for a command line, as a dict."""
    ap = argparse.ArgumentParser(
        description="regflow M1: register-freedom queries on SASS kernels")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--pool", help="chunk-pool pickle (.pkl / .pkl.gz)")
    common.add_argument("--index", type=int, help="kernel index in pool")
    common.add_argument("--name", help="kernel name in pool")
    common.add_argument("--sass", help="plain SASS text file (addrs 16*i)")
    common.add_argument("--cubin", help="cubin file: SASS extracted via "
                        "nvdisasm (labels resolved), arch + regcount "
                        "ceiling read from the ELF automatically")
    common.add_argument("--mode", choices=("simple", "full"),
                        default="simple")
    common.add_argument("--max-reg", type=int, default=None,
                        help="explicit max target R index")
    common.add_argument("--regcount", type=int, default=None,
                        help="kernel regcount (hard ceiling regcount-3)")
    common.add_argument("--learned", default=DEFAULT_LEARNED,
                        help="learned R/W table ('' to disable)")
    common.add_argument("--synth", default="auto",
                        help="synth-probed R/W table (rw_synth.json.gz; "
                             "'auto' resolves the program arch's committed "
                             "artifact, '' disables)")
    common.add_argument("--assume-unknown-noncontrol", action="store_true",
                        help="relax the unknown-root control-risk function "
                             "refusal (opaque full-fence register semantics "
                             "still apply); echoed in every result")
    common.add_argument("--json", action="store_true", default=True,
                        help="JSON output (default, only format)")
    # every single-instruction subcommand takes --inst or --addr
    inst_sel = argparse.ArgumentParser(add_help=False)
    inst_sel.add_argument("--inst", type=int, default=None,
                          help="instruction index")
    inst_sel.add_argument("--addr", default=None,
                          help="instruction address (hex, e.g. 0x1a0) — "
                               "alternative to --inst; a miss errors")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("rename", parents=[common, inst_sel],
                        help="one (inst, reg) rename query")
    sp.add_argument("--reg", required=True)
    sp.add_argument("--to", default=None)
    sp = sub.add_parser("renames-all", parents=[common],
                        help="every instruction's written webs")
    sp.add_argument("--summary", action="store_true",
                    help="compact per-inst rows (inst, reg, refused, "
                         "reasons, n_targets, first_target) instead of "
                         "full query results")
    sp = sub.add_parser("pair-ffma2", parents=[common],
                        help="map two FFMAs onto one FFMA2 (F2 layer 2)")
    sp.add_argument("--insts", required=True, help="i,j")
    sp = sub.add_parser("merge-loads", parents=[common],
                        help="widen 2/4 LDG.32 into LDG.64/.128 "
                             "(F2 layer 3)")
    sp.add_argument("--insts", required=True, help="i,j[,k,l]")
    sp.add_argument("--assume-aligned", action="store_true",
                    help="emit rewrites (merged-access alignment is not "
                         "statically provable; without this flag the "
                         "verdict + dual-path scaffold only)")
    sp = sub.add_parser("window", parents=[common, inst_sel],
                        help="contiguous-window feasibility for one "
                             "instruction's operands (F2 layer 1)")
    sp.add_argument("--which", choices=("reads", "writes", "all"),
                    default="all")
    sp.add_argument("--align", type=int, default=None,
                    help="window base alignment (default: pow2ceil of "
                         "the total width)")
    mob = argparse.ArgumentParser(add_help=False)
    mob.add_argument("--regime", type=int, choices=(1, 2, 3), default=None,
                     help="restrict to one regime (default: all three; "
                          "move defaults to regime 1)")
    mob.add_argument("--allow-load-over-store", action="store_true",
                     help="memory relaxation: plain loads may commute "
                          "with stores (never with atomics/fences/TMA/"
                          "opaque); echoed in every result")
    sp = sub.add_parser("mobility", parents=[common, mob, inst_sel],
                        help="F3: up/down slots + binding edge for one "
                             "instruction, per regime")
    sub.add_parser("mobility-all", parents=[common, mob],
                   help="F3: whole-kernel mobility batch (one analysis "
                        "pass)")
    sp = sub.add_parser("move", parents=[common, mob, inst_sel],
                        help="F3: requested move + fail-closed scheduler "
                             "gate + predicted cycle delta")
    sp.add_argument("--to", type=int, required=True,
                    help="destination slot (same basic block)")
    sp.add_argument("--emit", action="store_true",
                    help="include the full moved texts + packed his")
    sp.add_argument("--arch", default=None,
                    help="scheduler arch (default: the kernel's pool "
                         "arch; without either the gate degrades to "
                         "scheduler_unavailable)")
    cone = argparse.ArgumentParser(add_help=False)
    cone.add_argument("--pin", default=None,
                      help="comma-separated indices pinned (never move)")
    cone.add_argument("--no-move-memory", action="store_true",
                      help="memory-touching instructions may not move "
                           "(their ordering edges still bind)")
    cone.add_argument("--emit", action="store_true",
                      help="include the full moved texts + packed his")
    cone.add_argument("--arch", default=None,
                      help="scheduler arch (default: the kernel's arch)")
    sub.add_parser("move-early", parents=[common, mob, cone, inst_sel],
                   help="F4: place --inst as EARLY as the dependence cone "
                        "allows (producers pulled up with it)")
    sub.add_parser("move-late", parents=[common, mob, cone, inst_sel],
                   help="F4: place --inst as LATE as the dependence cone "
                        "allows (consumers pushed down with it)")
    sp = sub.add_parser("dual-path", parents=[common],
                        conflict_handler="resolve",
                        help="M6: LDG.32 group -> wide load behind a "
                             "runtime alignment check (dual-path); this "
                             "plans it, and `python -m "
                             "kerneltools.regflow_emit dual-path` emits it")
    sp.add_argument("--insts", required=True, help="load group i,j[,k,l]")
    sp.add_argument("--mode", choices=("predicated", "branchy"),
                    default="predicated",
                    help="emission mode (for THIS subcommand --mode is "
                         "the dual-path form; analysis mode is "
                         "--analysis-mode)")
    sp.add_argument("--analysis-mode", choices=("simple", "full"),
                    default="full",
                    help="KernelAnalysis web mode (default full)")
    sp.add_argument("--arch", default=None,
                    help="scheduler arch (default: the kernel's arch)")
    sub.add_parser("pressure", parents=[common],
                   help="per-point free-count timeline + live sets")
    sub.add_parser("webs", parents=[common], help="dump the web partition")
    sub.add_parser("scan", parents=[common],
                   help="whole-kernel merge-candidate scanner: every "
                        "same-block FFMA/LDG pair through the M3 solvers, "
                        "ranked; refusal census included")
    sub.add_parser(
        "oracle-gate", add_help=False,
        help="M2 liveness superset gate vs nvdisasm -plr (dispatched "
             "before parsing — own argument set, see oracle_gate.py)")
    args = ap.parse_args(argv)

    if args.cmd in ("move", "move-early", "move-late") \
            and getattr(args, "emit", False) and args.regime == 2:
        # regime 2 renames nothing it dropped, so an emitted reorder corrupts
        # values; the engines refuse too, this fails sooner
        raise SystemExit(
            "--emit is refused under --regime 2: regime-2 verdicts are "
            "hypothetical (WAR/WAW dropped on the promise renames could "
            "fix them, but none are computed) — use --regime 3 "
            "(discharged renames) or --regime 1")

    if args.learned and os.path.exists(args.learned):
        sass_rw.load_learned(args.learned)
    prog, args.his = _load_program(args)
    # the arch is known only after load
    synth = getattr(args, "synth", "")
    if synth == "auto":
        from sass_sched.api import rw_synth_path
        synth = rw_synth_path(getattr(prog, "arch", None) or "")
    if synth and os.path.exists(synth):
        sass_rw.load_synth(synth, expect_arch=getattr(prog, "arch", None))
    if args.cmd in ("rename", "window", "mobility", "move",
                    "move-early", "move-late"):
        _resolve_inst(prog, args)
    # dual-path uses --mode for emission; the web mode rides --analysis-mode
    ka_mode = getattr(args, "analysis_mode", None) or args.mode
    ka = KernelAnalysis(
        prog, mode=ka_mode, max_reg=args.max_reg,
        regcount=args.regcount,
        assume_unknown_noncontrol=args.assume_unknown_noncontrol)
    fn = {"rename": _cmd_rename, "renames-all": _cmd_renames_all,
          "pair-ffma2": _cmd_pair_ffma2, "merge-loads": _cmd_merge_loads,
          "window": _cmd_window, "mobility": _cmd_mobility,
          "mobility-all": _cmd_mobility_all, "move": _cmd_move,
          "move-early": _cmd_move_early, "move-late": _cmd_move_late,
          "pressure": _cmd_pressure, "webs": _cmd_webs,
          "scan": _cmd_scan, "dual-path": _cmd_dual_path}[args.cmd]
    return fn(ka, args)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["oracle-gate"]:
        # its own argument set and exit semantics
        from regflow import oracle_gate
        return oracle_gate.main(argv[1:])
    json.dump(query(argv), sys.stdout, sort_keys=True, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
