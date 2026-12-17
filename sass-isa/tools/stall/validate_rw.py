#!/usr/bin/env python3
"""Validate the shipped sass_rw.classify stack against nvdisasm
--print-life-ranges: sample cubins, compare per-instruction read/write sets
and cluster disagreements by opcode signature. The per-arch rw_synth tier
loads per kernel (``--synth auto``; a path pins one, ``0`` disables). The
W-/R- clusters, units nvdisasm claims and classify drops, gate the exit
code (``--max-under``, default 0).

Usage: validate_rw.py --cubins FILE_LIST | --sample-root DIR --n 40 [--seed 0]
"""

import argparse
import collections
import os
import random
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]   # stall/, then sass-isa/tools for rsi_core
import extract_dataset
import liferange
import sass_rw

ZERO = {"RZ", "PT", "URZ", "UPT"}

# "auto" resolves each kernel arch's committed artifact, a path pins one,
# "0"/"none" disables; tracked so a mixed sample reloads only on arch change
_SYNTH_MODE = "auto"
_SYNTH_LOADED = object()  # sentinel: force the first resolution


def _ensure_synth_for(arch):
    global _SYNTH_LOADED
    if _SYNTH_MODE in ("0", "none", ""):
        want = None
    elif _SYNTH_MODE == "auto":
        want = sass_rw.synth_path_for_arch(arch)
    else:
        want = _SYNTH_MODE
    if want == _SYNTH_LOADED:
        return
    if want:
        n = sass_rw.load_synth(
            want, expect_arch=arch if _SYNTH_MODE == "auto" else None)
        print(f"synth tier for {arch}: {want} ({n} keys)", file=sys.stderr)
    else:
        sass_rw.clear_synth()
        if _SYNTH_MODE == "auto":
            print(f"NOTE: no rw_synth artifact for arch {arch!r} — "
                  f"auditing rules+learned only for its kernels",
                  file=sys.stderr)
    _SYNTH_LOADED = want


def opcode_sig(text):
    t = re.sub(r"^@!?U?P(\d+|T)\s+", "", text.strip())
    parts = t.split()
    opc = parts[0] if parts else "?"
    return opc


def compare_cubin(path, stats, examples, max_ex=3):
    try:
        lr = liferange.parse_cubin(path)
    except Exception:
        stats["_nvdisasm_err"] += 1
        return
    _, kernels, err = extract_dataset.parse_cubin(path)
    if err:
        stats["_cuobjdump_err"] += 1
        return
    for k in kernels:
        stats["_kernel"] += 1
        _ensure_synth_for(k.get("arch"))
        lrk = lr.get(k["name"])
        if lrk is None:
            stats["_kernel_unmatched"] += 1
            continue
        cols = lrk["cols"]
        for addr, text in zip(k["addrs"], k["texts"]):
            got = lrk["insts"].get(addr)
            if got is None:
                # life ranges omit NOP lines, which carry no register claims:
                # census them apart from the real attrition
                if opcode_sig(text) == "NOP":
                    stats["_addr_unmatched_nop"] += 1
                else:
                    stats["_addr_unmatched"] += 1
                continue
            lr_reads, lr_writes = got
            rw = sass_rw.classify(text, allow_guess=True)  # validation counts the guesses
            if rw.barrier:
                stats["_barrier_skipped"] += 1
                continue
            stats["_inst"] += 1
            sig = opcode_sig(text)
            diffs = []
            # registers without a column are dead everywhere: inconclusive
            for reg in rw.writes - lr_writes:
                if reg in cols:
                    diffs.append(("W+", reg))
            for reg in lr_writes - rw.writes:
                diffs.append(("W-", reg))
            for reg in rw.reads - lr_reads:
                if reg in cols:
                    diffs.append(("R+", reg))
            for reg in lr_reads - rw.reads:
                diffs.append(("R-", reg))
            if not diffs:
                stats["_match"] += 1
                continue
            for kind, reg in diffs:
                key = (sig, kind)
                stats[key] += 1
                if len(examples[key]) < max_ex:
                    examples[key].append(
                        f"{os.path.basename(path)}:{k['name'][:40]}@{addr:#x} "
                        f"{text[:90]}  [{kind} {reg}] "
                        f"lrR={sorted(lr_reads)} lrW={sorted(lr_writes)} "
                        f"myR={sorted(rw.reads)} myW={sorted(rw.writes)}"
                    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-root", action="append", default=[])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cubin", action="append", default=[])
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--learned", default=None)
    ap.add_argument("--synth", default="auto",
                    help="rw_synth tier: 'auto' (default) resolves the "
                         "committed per-arch artifact per kernel arch; a "
                         "path pins one artifact; '0' disables")
    ap.add_argument("--max-under", type=int, default=0,
                    help="max tolerated W-/R- under-claims (nvdisasm "
                         "claims a unit classify does not = a DROPPED "
                         "dependency edge) before a nonzero exit")
    args = ap.parse_args()
    global _SYNTH_MODE
    _SYNTH_MODE = args.synth
    if args.learned:
        n = sass_rw.load_learned(args.learned)
        print(f"loaded {n} learned signatures", file=sys.stderr)

    paths = list(args.cubin)
    rng = random.Random(args.seed)
    for root in args.sample_root:
        found = []
        for dirpath, _d, fns in os.walk(root):
            for fn in fns:
                if fn.endswith(".cubin"):
                    found.append(os.path.join(dirpath, fn))
        found.sort()
        rng.shuffle(found)
        paths.extend(found[: args.n])

    stats = collections.Counter()
    examples = collections.defaultdict(list)
    for i, p in enumerate(paths):
        compare_cubin(p, stats, examples)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(paths)} cubins...", file=sys.stderr, flush=True)

    total = stats["_inst"]
    match = stats["_match"]
    print(f"\ninstructions compared: {total}, full match: {match} "
          f"({100.0*match/max(total,1):.3f}%)")
    for k in ("_nvdisasm_err", "_cuobjdump_err", "_kernel_unmatched",
              "_addr_unmatched", "_addr_unmatched_nop"):
        if stats[k]:
            print(f"  {k}: {stats[k]}")

    clusters = [(v, k) for k, v in stats.items() if isinstance(k, tuple)]
    clusters.sort(reverse=True)
    print(f"\ntop disagreement clusters (of {len(clusters)}):")
    for v, key in clusters[: args.top]:
        sig, kind = key
        print(f"\n[{v:6d}] {sig}  {kind}")
        for ex in examples[key]:
            print(f"    {ex}")

    # zero comparisons or silent attrition must never certify anything
    n_cubins = len(paths)
    err_cubin = stats["_nvdisasm_err"] + stats["_cuobjdump_err"]
    n_kern = stats["_kernel"]
    print(f"\ncensus: cubins={n_cubins} (err={err_cubin}), "
          f"kernels={n_kern} (unmatched={stats['_kernel_unmatched']}), "
          f"addr_unmatched={stats['_addr_unmatched']} "
          f"(+{stats['_addr_unmatched_nop']} NOP-pad, benign), "
          f"compared={total}")
    # gate the dropped-dependency direction: units nvdisasm claims and
    # classify does not
    under = sum(v for kk, v in stats.items()
                if isinstance(kk, tuple) and kk[1] in ("W-", "R-"))
    print(f"under-claims (W-/R- vs life-ranges): {under} "
          f"(--max-under {args.max_under})")
    fail = []
    if under > args.max_under:
        fail.append(f"{under} W-/R- under-claim(s) exceed --max-under "
                    f"{args.max_under} — each is a dropped dependency "
                    f"edge (under-stall risk); fix the rule/tier or "
                    f"raise the bound explicitly")
    if total == 0:
        fail.append("ZERO instructions compared — nothing was validated")
    if err_cubin > 0.005 * max(n_cubins, 1):
        fail.append(f"{err_cubin}/{n_cubins} cubins failed "
                    f"nvdisasm/cuobjdump (>0.5%)")
    if stats["_kernel_unmatched"] > 0.005 * max(n_kern, 1):
        fail.append(f"{stats['_kernel_unmatched']}/{n_kern} kernels "
                    f"unmatched in life-ranges (>0.5%)")
    if stats["_addr_unmatched"] > 0.005 * max(
            total + stats["_addr_unmatched"], 1):
        fail.append(f"{stats['_addr_unmatched']} addresses unmatched "
                    f"(>0.5% of compared)")
    if fail:
        sys.exit("FAIL-OPEN GUARD: " + "; ".join(fail))


if __name__ == "__main__":
    main()
