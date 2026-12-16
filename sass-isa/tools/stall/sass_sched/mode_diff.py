"""sass_sched.mode_diff — see exactly where risky and conservative scheduling
disagree, per instruction, for a whole cubin.

Risky (the functional minimum) and conservative (never below NVIDIA's tightest
observed spacing) differ only by the evidence lift: each kernel is scheduled
once per mode, and the rows whose control word changes are printed with the
stall conservative adds.

Usage:
    python3 -m sass_sched.mode_diff KERNEL.cubin [--primary risky|conservative]
        [--barriers] [--arch sm_100a] [--limit N] [--all]

    --barriers   also diff the scoreboard fields (slower; co-solves barriers)
    --limit N    show at most N differing instructions per kernel (default 40)
    --all        show every differing instruction
    --quiet      one summary line per kernel, no per-instruction rows

Always exits 0 (read-only).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sass_sched.mode_diff",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("cubin", help="path to a .cubin")
    ap.add_argument("--primary", choices=("risky", "conservative"),
                    default="risky", help="the mode you would ship (default risky)")
    ap.add_argument("--barriers", action="store_true",
                    help="also co-solve + diff the scoreboard barrier fields")
    ap.add_argument("--arch", help="only kernels of this arch")
    ap.add_argument("--limit", type=int, default=40,
                    help="max differing instructions shown per kernel")
    ap.add_argument("--all", action="store_true", help="show all differences")
    ap.add_argument("--quiet", action="store_true",
                    help="one summary line per kernel")
    args = ap.parse_args(argv)

    import extract_dataset
    from sass_sched import Scheduler

    _, kernels, err = extract_dataset.parse_cubin(args.cubin)
    if err:
        print("disassembly failed: %s" % err, file=sys.stderr)
        return 2

    scheds = {}
    tot_risky = tot_cons = tot_diff = 0
    for k in kernels:
        if args.arch and k["arch"] != args.arch:
            continue
        sch = scheds.get(k["arch"])
        if sch is None:
            sch = scheds[k["arch"]] = Scheduler(k["arch"], mode="conservative", python=True)
        md = sch.schedule_kernel_diff(
            k["texts"], k["his"], k["addrs"],
            want_barriers=args.barriers, primary=args.primary)
        tot_risky += md.risky_cycles
        tot_cons += md.cons_cycles
        tot_diff += md.n_diff
        print("\n=== %s [%s] ===" % (k["name"], k["arch"]))
        if args.quiet:
            print(md.summary())
        else:
            print(md.render(limit=None if args.all else args.limit))

    if tot_risky:
        print("\n=== TOTAL across kernels ===")
        print("risky %d cyc, conservative %d cyc (+%d, %.1f%% more); "
              "%d instructions differ" % (
                  tot_risky, tot_cons, tot_cons - tot_risky,
                  100 * (tot_cons - tot_risky) / tot_risky, tot_diff))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
