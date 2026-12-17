"""What one scheduler costs, Python's or Rust's, on the same corpus kernels sched_rs_parity.py draws.

Run one side per process, so each process's peak memory is that side's alone:

  PYTHONHASHSEED=0 python3 sched_rs_cost.py py|rs ARCH PRESET N[:LO:HI] OUT.jsonl \\
      --corpus DIR --lib SO --bundle DIR [--min-rows N] [--max-rows N]
  python3 sched_rs_cost.py summary PY.jsonl RS.jsonl

Each kernel of the draw is scheduled once, as sched_rs_parity.py's Measure 2 schedules it, and written as one
JSON line with its status and its wall and CPU seconds, unrounded. The first line holds the setup: for "py" the
Scheduler's build and its prediction floors (sass_sched.loader.prewarm), for "rs" opening the library and
building the Rust context (sched_rs_bridge.prewarm), which today exports its tables from a Python Scheduler.
After a cold build, the bridge builds that context again on its first call, so on a cold arm the first
Rust kernel's time holds that rebuild, as it does for every caller. The last line holds the totals and the
process's peak resident memory (ru_maxrss).

A cold arm and a warm arm differ only in their caches, which the job sets up: a cold run gets a bundle folder
whose _fastload is empty and an empty XDG_CACHE_HOME (Rust's schema images), and a warm run repeats it on the
same folders. The setup line names the fast-load folder this process uses (artifact_io.fastload_dir) and how
many entries it held at the start, so a cold arm shows that it was cold. The operating system's file cache is
not dropped, so a cold arm here is cold in CUDA Explorer's own caches only. The native walks run as they do in
production, unlike sched_rs_parity.py, which runs Python's own.

``summary`` compares two OUT files of the same draw: total wall and CPU seconds with the setup over every kernel
both measured, refusals included, peak memory, and the kernels on which Rust took longer, which the cutover
needs to be none beyond noise. A kernel Python scheduled and Rust did not, and a kernel whose Rust call failed,
raised or timed out where Python's did not, are each a "NO" by themselves, so a fast failure never reads as
speed. Kernels both refused, or only Rust scheduled, are counted, and sched_rs_parity.py judges who was right.
Python's "unverified" counts as scheduled, so a kernel where Rust rightly refuses an unverified Python schedule
reads as a NO here until the parity run shows it.
"""
import argparse
import json
import os
import resource
import signal
import sys
import time

import sched_rs_parity as parity
from rsi_core import arches, sched_presets


def run(args):
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("sched_rs_cost: run with PYTHONHASHSEED=0, as the scheduler's tables need")
    parity.refuse_switches("sched_rs_cost")
    preset = sched_presets.parse(args.preset)
    if preset.spelling not in parity.PRESETS:
        sys.exit(f"sched_rs_cost: {args.preset!r} is not one of the Rust scheduler's presets {parity.PRESETS}")
    arch = arches.canonical_arch(args.arch)
    if arch is None:
        sys.exit(f"sched_rs_cost: {args.arch!r} is not an arch")
    if os.path.exists(args.out):
        sys.exit(f"sched_rs_cost: {args.out} exists; each run writes a new OUT")
    os.environ["SASS_SCHED_DATA"] = os.path.abspath(args.bundle)   # before sass_sched is imported
    n, lo, hi = parity.parse_draw(args.draw)
    picked, pool = parity.draw(args.corpus, arch, n, args.max_rows, args.min_rows)
    picked = picked[lo:hi]

    import artifact_io
    fastload = artifact_io.fastload_dir()
    fastload_entries = len(os.listdir(fastload)) if os.path.isdir(fastload) else 0
    t0, c0 = time.time(), time.process_time()
    sched = None
    if args.side == "py":
        from sass_sched import loader
        sched = loader.prewarm(arch, preset.engine)
    else:
        import sched_rs_bridge as bridge
        bridge.use_library(args.lib)
        bridge.prewarm(arch, preset.spelling)
    setup = {"side": args.side, "arch": arch, "preset": preset.spelling, "corpus": os.path.abspath(args.corpus),
             "draw": args.draw,
             "kernels": len(picked), "pool": pool, "max_rows": args.max_rows, "min_rows": args.min_rows,
             "fastload": fastload, "fastload_entries": fastload_entries,
             "setup_seconds": time.time() - t0, "setup_cpu": time.process_time() - c0}
    signal.signal(signal.SIGALRM, parity.raise_timeout)
    totals = {"seconds": 0.0, "cpu": 0.0}
    with open(args.out, "w") as f:
        f.write(json.dumps(setup) + "\n")
        for kid, cubin, function, rows in picked:
            row = {"id": kid, "arch": arch, "preset": preset.spelling, "cubin": cubin, "function": function,
                   "rows": rows}
            try:
                inputs, err = parity.read_inputs(args.corpus, row)
            except Exception as e:
                inputs, err = None, "inputs: " + parity.refusal_text(e)
            out = {"id": kid, "rows": rows}
            if err:
                out["error"] = err
            else:
                w0, c0 = time.time(), time.process_time()
                if args.side == "py":
                    got = parity.timed(lambda: {"status": parity.python_schedule(sched, inputs)[0]})
                else:
                    got = parity.timed(lambda: {"status": parity.rust_schedule(inputs)[0]})
                # timed() rounds to 0.01 s, too coarse to add up over millisecond kernels
                got["seconds"], got["cpu"] = time.time() - w0, time.process_time() - c0
                out.update(got)
                totals["seconds"] += got["seconds"]
                totals["cpu"] += got["cpu"]
            f.write(json.dumps(out) + "\n")
            f.flush()
        end = {"end": True, "kernel_seconds": round(totals["seconds"], 2), "kernel_cpu": round(totals["cpu"], 2),
               "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        f.write(json.dumps(end) + "\n")
    print(f"END {args.side} {arch} {preset.spelling}: {len(picked)} kernels, setup {setup['setup_seconds']:.2f} s, "
          f"kernels {end['kernel_seconds']} s wall and {end['kernel_cpu']} s CPU, peak {end['maxrss_kib']} KiB",
          flush=True)


def read_out(path):
    """(setup line, {id: kernel line}, end line or None) of one OUT file."""
    lines = []
    with open(path) as f:
        for line in f:
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:   # the last line of a killed run is cut off
                break
    if not lines or "side" not in lines[0]:
        sys.exit(f"sched_rs_cost: {path} holds no setup line")
    end = lines[-1] if lines[-1].get("end") else None
    kernels = {r["id"]: r for r in lines[1:] if "id" in r}
    return lines[0], kernels, end


#: a kernel counts as slower in Rust only beyond this much more wall time, a share and seconds, so timer noise
#: on millisecond kernels is not counted
SLOWER_SHARE, SLOWER_SECONDS = 0.10, 0.02


def scheduled(kernel):
    """Whether a kernel line is a schedule the side accepted ("unverified" is Python's accept outside
    conservative mode, which does not re-check its floors)."""
    return "error" not in kernel and kernel.get("status") in ("accepted", "unverified")


def call_failed(kernel):
    """Whether a kernel's call failed rather than answered: an error or a timeout (parity.timed's "error"), or a
    Rust library call that raised, which parity.rust_schedule writes as "refused: <exception>" (Rust's own
    refusal is "refused" alone)."""
    return "error" in kernel or str(kernel.get("status", "")).startswith("refused: ")


#: the setup fields that must match for two OUT files to measure the same work
SAME_DRAW = ("arch", "preset", "corpus", "draw", "pool", "max_rows", "min_rows")


def summary(py_path, rs_path):
    """Print both sides' totals over every kernel both measured. True when Python scheduled no kernel that Rust
    did not, no Rust call failed where Python's did not, Rust's totals (setup included) are no higher than
    Python's in wall time, CPU time and peak memory, and no kernel is slower beyond noise."""
    py_setup, py, py_end = read_out(py_path)
    rs_setup, rs, rs_end = read_out(rs_path)
    if (py_setup["side"], rs_setup["side"]) != ("py", "rs"):
        sys.exit("sched_rs_cost: summary takes the py OUT, then the rs OUT")
    differ = [what for what in SAME_DRAW if py_setup.get(what) != rs_setup.get(what)]
    if differ:
        sys.exit(f"sched_rs_cost: the two OUT files measure different draws ({', '.join(differ)})")
    measured = py.keys() & rs.keys()
    missed = sorted(k for k in measured if scheduled(py[k]) and not scheduled(rs[k]))
    failed = sorted(k for k in measured if call_failed(rs[k]) and "error" not in py[k])
    both = sorted(k for k in measured if scheduled(py[k]) and scheduled(rs[k]))
    neither = sum(1 for k in measured if not scheduled(py[k]) and not scheduled(rs[k]))
    rust_only = sum(1 for k in measured if scheduled(rs[k]) and not scheduled(py[k]))
    # every kernel both timed, refusals included, since a refusal costs a caller time too; a fast failure is a
    # NO above, so it never buys speed here
    timed = sorted(k for k in measured if "seconds" in py[k] and "seconds" in rs[k])
    tot = {side: {"seconds": setup["setup_seconds"] + sum(kernels[k]["seconds"] for k in timed),
                  "cpu": setup["setup_cpu"] + sum(kernels[k]["cpu"] for k in timed)}
           for side, setup, kernels in (("py", py_setup, py), ("rs", rs_setup, rs))}
    slower = sorted(((rs[k]["seconds"] - py[k]["seconds"], k) for k in timed
                     if rs[k]["seconds"] > py[k]["seconds"] * (1 + SLOWER_SHARE) + SLOWER_SECONDS), reverse=True)
    mem = {"py": py_end and py_end["maxrss_kib"], "rs": rs_end and rs_end["maxrss_kib"]}
    print(f"{py_setup['arch']} {py_setup['preset']}: {len(timed)} kernels both timed, {len(both)} both scheduled "
          f"({len(py)} python, {len(rs)} rust, {len(measured)} measured by both; {neither} neither scheduled, "
          f"{rust_only} only rust scheduled)")
    for side, setup in (("py", py_setup), ("rs", rs_setup)):
        print(f"  {side}: setup {setup['setup_seconds']:.2f} s ({setup.get('fastload_entries')} fast-load entries "
              f"at the start), total {tot[side]['seconds']:.2f} s wall, {tot[side]['cpu']:.2f} s CPU, "
              f"peak {mem[side]} KiB")
    print(f"  kernels python scheduled and rust did not: {len(missed)}"
          + (f" ({', '.join(str(k) for k in missed[:10])})" if missed else ""))
    print(f"  kernels whose rust call failed or timed out and python's did not: {len(failed)}"
          + (f" ({', '.join(str(k) for k in failed[:10])})" if failed else ""))
    print(f"  kernels slower in rust beyond {SLOWER_SHARE:.0%} + {SLOWER_SECONDS} s: {len(slower)}"
          + (f" (worst: {', '.join(f'{k} +{d:.2f} s' for d, k in slower[:10])})" if slower else ""))
    fine = (bool(both) and not missed and not failed and None not in mem.values() and mem["rs"] <= mem["py"] and not slower
            and all(tot["rs"][what] <= tot["py"][what] for what in ("seconds", "cpu")))
    print(f"  rust same or better: {'yes' if fine else 'NO'}")
    return fine


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["summary"]:
        if len(argv) != 3:
            sys.exit("usage: sched_rs_cost.py summary PY.jsonl RS.jsonl")
        sys.exit(0 if summary(argv[1], argv[2]) else 1)
    p = argparse.ArgumentParser(description="What one scheduler costs on corpus kernels.")
    p.add_argument("side", choices=("py", "rs"))
    p.add_argument("arch")
    p.add_argument("preset", help=", ".join(parity.PRESETS))
    p.add_argument("draw", help="N, or N:LO:HI for the slice [LO:HI] of the same N-kernel draw")
    p.add_argument("out", help="the JSONL output, which must not exist")
    p.add_argument("--corpus", required=True, help="the compact corpus, with index/ and cubins/")
    p.add_argument("--lib", required=True, help="the libsass_sched_rs.so to load (the rs side)")
    p.add_argument("--bundle", required=True, help="the scheduler's bundle, set as SASS_SCHED_DATA")
    p.add_argument("--max-rows", type=int, default=10 ** 9, help="only kernels of at most this many rows")
    p.add_argument("--min-rows", type=int, default=0, help="only kernels of at least this many rows")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
