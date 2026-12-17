#!/usr/bin/env python3
"""Fill the stall fields of a cubin: predict bits 105-108 of every instruction
from everything else and optionally patch them into a copy of the ELF.

Usage:
  fill_stalls.py --cubin K.cubin [--mode exact|conservative]
                 [--patch OUT.cubin] [--diff] \
                 [--tables tables.json --learned learned.json --bump bump.json]

--diff compares against the stall bits in the file; that prediction is a report, from Tables
this tool builds itself (the arch-less pipe catalog, no synth R/W tier). ``--patch`` writes
through the scheduler of record instead: ``sass_sched.fill_cubin`` with ``want_yield=False``, so
only the stalls change, the file's yields and scoreboard plan ride, and fill_cubin's own gates
decide (its bundle and verify, ``exact`` only under SASS_SCHED_WRITE_EXACT=1).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_io
import extract_dataset
import sass_rw
import predict_stall
import analyze_deps
import kernel_predict
from analyze_deps import load_pipes, classify_cached, decode_ctrl, refine_metas
from mine_floors_strict import full_sig as _full_sig
from rsi_core import paths as rsi_paths
from rsi_core.elf_sections import sections as elf_sections
import verify_schedule

# keep these defaults aligned with ArtifactBundle, or repair and verify read different floors
DEFAULT_DATA = rsi_paths.sched_data_dir()


def elf_text_sections(path):
    """[(name, file_offset, size)] for .text.* sections; ValueError when the section table, or a
    section's name, does not read (fill_cubin skips a kernel this list lacks)."""
    with open(path, "rb") as f:
        data = f.read()
    return [(s.name[len(".text."):], s.offset, s.size)
            for s in elf_sections(data, named=True) if s.name.startswith(".text.")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubin", required=True)
    ap.add_argument("--mode", choices=["exact", "conservative"], default="exact")
    ap.add_argument("--tables", default=os.path.join(
        DEFAULT_DATA, os.environ.get("SASS_SCHED_TABLES", "tables_v10.json")))
    ap.add_argument("--learned", default=os.path.join(DEFAULT_DATA, "learned_rw_v3.json"))
    ap.add_argument("--bump", default=None,
                    help="OPT-IN legacy bump-table overlay (superseded by the floor tiers, off by default)")
    ap.add_argument("--patch", default=None, help="write patched cubin here")
    ap.add_argument("--diff", action="store_true",
                    help="compare predictions vs stall bits present in file")
    ap.add_argument("--list", action="store_true", help="print per-instruction")
    ap.add_argument("--no-verify", action="store_true",
                    help="skip this tool's own verify report (--patch always verifies, "
                         "through sass_sched.fill_cubin)")
    args = ap.parse_args()
    if args.patch:
        sys.exit(_patch(args))

    sass_rw.load_learned(args.learned)
    load_pipes(analyze_deps.DEFAULT_PIPES)

    path, kernels, err = extract_dataset.parse_cubin(args.cubin)
    if err:
        sys.exit(f"disassembly failed: {err}")

    conservative = args.mode == "conservative"
    tbl_cache = {}
    all_preds = {}
    n_tot = n_match = n_under = 0
    for k in kernels:
        arch = k["arch"]
        tbl = tbl_cache.get(arch)
        if tbl is None:
            tbl = predict_stall.Tables(args.tables, arch, conservative)
            # its verify runs the contract guard, so the repair spaces to it
            tbl.contract_guard = True
            if conservative and args.bump:
                if not os.path.exists(args.bump):
                    sys.exit(f"--bump {args.bump}: not found")
                print(f"WARNING: applying SUPERSEDED bump overlay "
                      f"{args.bump} (raise-only; not part of the pinned "
                      f"battery)", file=sys.stderr)
                tbl.load_bump(args.bump)
            tbl_cache[arch] = tbl
        preds = kernel_predict.predict_kernel(tbl, k["addrs"], k["texts"], k["his"])
        all_preds[k["name"]] = preds
        for i, (text, hi) in enumerate(zip(k["texts"], k["his"])):
            act = (hi >> 41) & 0xF
            n_tot += 1
            if preds[i] == act:
                n_match += 1
            elif preds[i] < act:
                n_under += 1
            if args.list:
                mark = " " if preds[i] == act else ("<" if preds[i] < act else ">")
                print(f"{k['name'][:40]:40s} {k['addrs'][i]:#07x} "
                      f"pred={preds[i]:2d} file={act:2d}{mark} {text[:60]}")

    if args.diff:
        print(f"{args.cubin}: {n_tot} instructions, exact {n_match} "
              f"({100*n_match/max(n_tot,1):.2f}%), under {n_under} "
              f"({100*n_under/max(n_tot,1):.3f}%)")

    # fail closed: never emit a schedule below the evidence floors (linear and loop-carried)
    if not args.no_verify:
        # the floors repair enforced, through the bundle path
        ffp = predict_stall._bundle_path(predict_stall.FLOORS_FULL_DEFAULT)
        if not artifact_io.exists(ffp):
            # every mode fails closed without the bundle
            sys.exit(f"VERIFY: floors artifact missing: {ffp} - the "
                     f"fail-closed gate cannot run; set SASS_SCHED_DATA "
                     f"or pass --no-verify to skip explicitly")
        else:
            # the PairFloors chain repair enforced; exact mode without the strict
            # artifact keeps the legacy pooled-dict check
            fsp = predict_stall._bundle_path(predict_stall.FLOORS_STRICT_DEFAULT)
            if predict_stall.SAFEFIX and artifact_io.exists(fsp):
                floors = predict_stall._pair_floors_cached(ffp, fsp)
            else:
                floors = artifact_io.load_pickle(ffp)
            total_haz = 0
            for k in kernels:
                preds = all_preds[k["name"]]
                # the scheduler's dependency view (D58: a bank move reads its whole bank)
                metas = refine_metas(
                    k["texts"], [classify_cached(t) for t in k["texts"]])
                ctrls = [list(decode_ctrl(h)) for h in k["his"]]
                for i in range(len(preds)):
                    ctrls[i][0] = preds[i]
                fsig = [_full_sig(t) for t in k["texts"]]
                haz = verify_schedule.verify_kernel(
                    k["arch"], metas, k["addrs"], preds, ctrls, fsig,
                    floors, k["texts"], contract_guard=True)
                if haz:
                    total_haz += len(haz)
                    for h in haz[:6]:
                        print(f"  HAZARD {k['name'][:30]} {h[0]} @{h[1]:#x} "
                              f"{h[2]}->{h[3]} {h[4]} spacing={h[5]} floor={h[6]}",
                              file=sys.stderr)
            if total_haz:
                print(f"VERIFY: {total_haz} hazard sites", file=sys.stderr)
            else:
                print(f"VERIFY: clean ({n_tot} instructions, 0 floor "
                      f"violations, straight-line + loop-carried)")


def _patch(args):
    """--patch: the stalls sass_sched.fill_cubin writes. Its Scheduler reads the bundle, the
    arch's own pipe catalog and synth R/W tier and verifies its words, so the options that pick
    this tool's own Tables refuse rather than be ignored."""
    from sass_sched import ArtifactBundle, fill_cubin
    a = ArtifactBundle()
    own = [flag for flag, got, want in (("--tables", args.tables, a.tables),
                                        ("--learned", args.learned, a.learned_rw))
           if os.path.abspath(got) != os.path.abspath(want)]
    own += [flag for flag, on in (("--bump", args.bump), ("--no-verify", args.no_verify),
                                  ("--list", args.list)) if on]
    if own:
        return ("fill_stalls --patch writes through sass_sched.fill_cubin, which reads the "
                "bundle (SASS_SCHED_DATA), always verifies and lists nothing (--diff prints its "
                "summary); drop %s" % ", ".join(own))
    try:
        rep = fill_cubin(args.cubin, args.patch, mode=args.mode, want_yield=False)
    except (RuntimeError, ValueError, AssertionError) as e:
        return "refused: %s; nothing written" % e
    if args.diff:
        print(rep.summary())
    print(f"patched {rep.n_patched} stall fields -> {args.patch}")
    return 0


if __name__ == "__main__":
    main()
