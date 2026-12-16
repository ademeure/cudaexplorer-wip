"""sass_sched.fill_partial — constrained partial-fill CLI.

Fills stalls and barriers for the edited (free) rows while every other row
keeps its stall and scoreboard set and no wait is removed, or names the rows
that cannot be made legal. A thin CLI over ``Scheduler.fill_partial``: every
row is pinned by default (a round-trip check); --free marks the edited rows,
and --reference (the unedited cubin) gives conservative mode tight floors for
their pairs.

Usage:
    python3 -m sass_sched.fill_partial KERNEL.cubin
        [--free I,J,K] [--free-stalls ...] [--free-bars ...]
        [--reference ORIGINAL.cubin] [--arch sm_100a] [--kernel NAME]

Exits non-zero when any kernel's fill is infeasible under its pins.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _idx_set(spec, n):
    if not spec:
        return set()
    return {int(x) for x in spec.replace(" ", "").split(",") if x != ""} & set(
        range(n))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sass_sched.fill_partial",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("cubin")
    ap.add_argument("--free", default="",
                    help="comma indices to free BOTH stall+barrier (edited)")
    ap.add_argument("--free-stalls", default="",
                    help="comma indices whose STALL is free (overrides --free)")
    ap.add_argument("--free-bars", default="",
                    help="comma indices whose scoreboard SET is free")
    ap.add_argument("--reference", help="ORIGINAL cubin for tight ref floors")
    ap.add_argument("--arch", help="only fill kernels of this arch")
    ap.add_argument("--kernel", help="only this kernel name (substring)")
    args = ap.parse_args(argv)

    import extract_dataset
    from sass_sched import Scheduler

    _, kernels, err = extract_dataset.parse_cubin(args.cubin)
    if err:
        print("disassembly failed: %s" % err, file=sys.stderr)
        return 2
    refk = {}
    if args.reference:
        _, rk, rerr = extract_dataset.parse_cubin(args.reference)
        if rerr:
            print("reference disassembly failed: %s" % rerr, file=sys.stderr)
            return 2
        refk = {k["name"]: k for k in rk}

    scheds = {}
    any_infeasible = False
    for k in kernels:
        if args.arch and k["arch"] != args.arch:
            continue
        if args.kernel and args.kernel not in k["name"]:
            continue
        n = len(k["texts"])
        free = _idx_set(args.free, n)
        fs = _idx_set(args.free_stalls, n) or free
        fb = _idx_set(args.free_bars, n) or free
        stall_pin = [i not in fs for i in range(n)]
        bar_pin = [i not in fb for i in range(n)]
        sch = scheds.get(k["arch"])
        if sch is None:
            sch = scheds[k["arch"]] = Scheduler(k["arch"], mode="conservative", python=True)
        reference = None
        if k["name"] in refk:
            r = refk[k["name"]]
            reference = (r["texts"], r["his"], r["addrs"])
        res = sch.fill_partial(k["texts"], k["his"], k["addrs"],
                               stall_pin=stall_pin, bar_pin=bar_pin,
                               reference=reference)
        print("\n=== %s [%s] (%d instr, %d free stall / %d free bar) ===" % (
            k["name"], k["arch"], n, len(fs), len(fb)))
        print(res.report())
        if not res.ok:
            any_infeasible = True
    return 1 if any_infeasible else 0


if __name__ == "__main__":
    raise SystemExit(main())
