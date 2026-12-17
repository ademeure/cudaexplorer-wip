#!/usr/bin/env python3
"""Check the scheduler's native walks where they are deployed: libstallwalk, libcfgwalk and libsassrw
load and are stamped, and on a fixed kernel set the native walks give the Python walks' answers exactly.
libsassrw (sass_rw's classify and operand_roles) follows SASSRW_NATIVE, which the runs set with the
other two knobs. Its count is the process's, not the kernel's: the scheduler keeps each text's
classification and roles (analyze_deps' memos) across kernels and knob settings, so a warm run can
schedule a kernel without a new call. So two things are asked of it. It must answer one classify call
that the smoke makes itself at its start, with the knobs as deployed (probe), which is what tells a
deployment with SASSRW_NATIVE=0 from a healthy one in a process that is already warm. And it must
have answered at least one of the scheduler's calls with the knobs as deployed, in the run (the
loads, prewarms and deployed runs of every kernel, never the forced runs) or before the run in this
process, as when the smoke runs twice in one interpreter.

usage: python3 sass-isa/tools/stall/native_smoke.py [--data DIR] [--arch A,B] [--demos DIR]

The kernels come from the shipped KernelScope demos (studio/kernelscope/demos/starting): every demo
written in plain CUDA is compiled with the toolkit's nvcc for each arch, read back with cuobjdump
(extract_dataset.parse_cubin), and the arch's largest kernel is the one checked. For each arch that
has a scheduler in the bundle (--data, default SASS_SCHED_DATA), it runs fill_partial
with a seeded 70% of the rows pinned, which runs repair_schedule, verify_kernel and verify_barriers,
and then verify_barriers on the words as written. It does that with both knobs as its environment
has them (run it in the service's environment: unset is the native default), then natively
(SASS_NATIVE_WALK=1, VB_NATIVE_WALK=1) and in Python (both 0), timing the last two, and compares
every field of the answers. It prints each
library's state, each kernel's two times and a verdict, and exits 1 when a library is missing or
stale, no kernel ran, a native walk never answered (as deployed or when asked), or an answer differs.

Those memos are not cleared between the runs. They follow sass_rw.rw_generation(), but nothing
moves that generation except a reload of the classifier's tiers (load_synth and load_learned, which
cost seconds and replace the tier under test) and tests that bump RW_GEN by hand, so the Python run
may reuse classifications the native run made. The smoke therefore proves that the libraries load
and that the walks give identical answers; the parity of classification
itself is proven by the sassrw parity tests and by the shadow runs (SASSRW_NATIVE=shadow).
"""
from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):           # tools/stall, and tools (its rsi_core link)
    if os.fspath(p) not in sys.path:
        sys.path.insert(0, os.fspath(p))

DEMOS = HERE.parents[2] / "studio" / "kernelscope" / "demos" / "starting"
ARCHES = ("sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a")
KNOBS = ("SASS_NATIVE_WALK", "VB_NATIVE_WALK", "SASSRW_NATIVE")


def libraries() -> list:
    """(name, loaded, line) for each native walk library."""
    import cfgwalk_native
    import sass_rw  # noqa: F401 -- the modules sassrw_native's stamp reads
    import sassrw_native
    import stallwalk_native
    import verify_barriers
    out = []
    for name, (lib, why), path, sha in (
            ("libstallwalk", stallwalk_native.LIB.load(), stallwalk_native.LIB.path(),
             stallwalk_native.CRATE / "REF_SHA"),
            ("libcfgwalk", cfgwalk_native.library(verify_barriers), cfgwalk_native.lib_path(),
             cfgwalk_native.CRATE / "REF_SHA"),
            ("libsassrw", sassrw_native.load_status(), sassrw_native.lib_path(),
             sassrw_native._CRATE_DIR / "REF_SHA")):
        stamp = sha.read_text().strip()[:12] if sha.is_file() else "?"
        line = (f"{name}: loaded and stamped {stamp} ({path})" if lib is not None
                else f"{name}: NOT LOADED, so its walks would run in Python: {why}")
        out.append((name, lib is not None, line))
    return out


def demo_kernel(arch, demos):
    """(kernel, None) for the largest kernel the plain-CUDA demos compile to for ``arch``, or
    (None, why). A demo with an inline __sass__ block needs KernelScope's own build, so it is left out,
    and so is a demo this arch cannot compile."""
    import extract_dataset
    from rsi_core import toolkit
    nvcc = toolkit.cuda_tool("nvcc")
    if nvcc is None:
        return None, "no nvcc found (set CUDA_HOME or put the CUDA 13.5 toolkit on PATH)"
    sources = sorted(p for p in demos.glob("*/*.cu") if "__sass__" not in p.read_text())
    if not sources:
        return None, f"no plain-CUDA demo under {demos}"
    best, errors = None, []
    with tempfile.TemporaryDirectory() as tmp:
        for src in sources:
            cubin = os.path.join(tmp, src.stem + ".cubin")
            proc = subprocess.run([nvcc, "-cubin", f"-arch={arch}", "-O3", "-o", cubin, os.fspath(src)],
                                  capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                errors.append(f"{src.name}: nvcc failed")
                continue
            _path, kernels, err = extract_dataset.parse_cubin(cubin)
            if err:
                errors.append(f"{src.name}: {err}")
            for k in kernels:
                if best is None or len(k["texts"]) > len(best["texts"]):
                    best = k
    return (best, None) if best is not None else (None, "; ".join(errors) or "no kernel in any demo")


COUNTED = ("libstallwalk", "libcfgwalk", "libsassrw")


def answered() -> tuple:
    """How many calls each native walk has answered in this process so far, in COUNTED's order."""
    import cfgwalk_native
    import sassrw_native
    import stallwalk_native
    return (sum(c["answered"] for c in stallwalk_native.STATS.sites.values()),
            cfgwalk_native.STATS["answered"],
            sum(c["answered"] for c in sassrw_native.STATS.sites.values()))


def probe() -> bool:
    """Whether libsassrw answers a classify call right now, with the knobs as the environment has
    them: the port is on for sass_rw (as sass_rw.classify asks before every call) and the library
    answers a text that has an analytic rule. The call reads no tier, so what the process loaded
    before does not change it, and it is not counted in answered()."""
    import sass_rw
    import sassrw_native
    try:
        lib = sass_rw._native_lib()
    except RuntimeError:    # an explicit SASSRW_NATIVE_LIB that refuses, which libraries() prints
        return False
    if lib is None or not (sassrw_native.MODULES_OK and sass_rw.RULES.intact):
        return False
    return sassrw_native.classify(lib, None, "IADD3 R1, R2, R3, RZ", True, False)[0] is not None


def run(sched, k, mode):
    """Both calls under one knob setting, None for the environment's own: (answer, seconds)."""
    n = len(k["texts"])
    rng = random.Random(k["name"])
    pins = [rng.random() < 0.7 for _ in range(n)]
    saved = {v: os.environ.get(v) for v in KNOBS}
    if mode is not None:
        os.environ.update({v: mode for v in KNOBS})
    try:
        t0 = time.perf_counter()
        r = sched.fill_partial(k["texts"], k["his"], k["addrs"], stall_pin=pins, bar_pin=pins)
        hz = sched.verify_barriers(k["texts"], k["his"], k["addrs"])
        dt = time.perf_counter() - t0
    finally:
        for v, old in saved.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old
    got = (bool(r.ok), list(r.stalls), list(r.yields), list(r.wrtdb), list(r.readb),
           list(r.watdb), list(r.warnings()), [tuple(h) for h in hz])
    return repr(got), dt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=None, help="the scheduler bundle (default SASS_SCHED_DATA)")
    ap.add_argument("--arch", default=None, help="only these arches (comma separated)")
    ap.add_argument("--demos", default=os.fspath(DEMOS), help="the folder of demos to compile")
    a = ap.parse_args(argv)
    bad = []
    print("knobs as deployed: " + ", ".join(
        f"{v}={os.environ[v]!r}" if v in os.environ else f"{v} unset" for v in KNOBS))
    for name, ok, line in libraries():
        print(line)
        if not ok:
            bad.append(f"{name} is not loaded")
    import sass_sched
    ran = 0
    # libsassrw's calls before this run (the process's earlier work), and those of this run's loads,
    # prewarms and runs with the knobs as deployed, never the forced runs
    rw_before_run, rw_deployed = answered()[2], 0
    rw_probe = probe()
    total = [0.0, 0.0]
    for arch in a.arch.split(",") if a.arch else ARCHES:
        rw_load = answered()[2]
        try:
            sched = sass_sched.load(arch, "conservative", a.data)
            sched.prewarm()
        except sass_sched.Unavailable as e:
            print(f"{arch}: no scheduler in this bundle, skipped ({e})")
            continue
        k, why = demo_kernel(arch, Path(a.demos))
        if k is None:
            bad.append(f"{arch}: no demo kernel to check: {why}")
            continue
        # untimed, and as deployed: the first call's lazy loads would land on one side
        before = answered()
        dflt, _t = run(sched, k, None)
        mid = answered()
        rw_deployed += mid[2] - rw_load
        nat, t_nat = run(sched, k, "1")
        after = answered()
        py, t_py = run(sched, k, "0")
        ran += 1
        total[0] += t_nat
        total[1] += t_py
        same = nat == py == dflt
        print(f"{arch} {k['name'][:48]} ({len(k['texts'])} rows): native {t_nat:.2f} s, "
              f"Python {t_py:.2f} s, {'identical' if same else 'DIFFERENT'} "
              f"(native answers: stallwalk {after[0] - mid[0]}, cfgwalk {after[1] - mid[1]}, "
              f"sassrw {after[2] - mid[2]}; as deployed {mid[0] - before[0]}, "
              f"{mid[1] - before[1]} and {mid[2] - before[2]})")
        if not same:
            bad.append(f"{arch} {k['name'][:48]}: the native or deployed answer differs "
                       "from Python's")
        # libstallwalk and libcfgwalk walk every kernel afresh, so each must answer for each kernel
        for name, n_before, n_mid in zip(COUNTED[:2], before, mid):
            if n_mid == n_before:
                bad.append(f"{arch} {k['name'][:48]}: {name} answered nothing with the knobs "
                           "as deployed, so this deployment runs that walk in Python")
    if not ran:
        bad.append("no kernel ran: no arch of the run has both a scheduler in this bundle and a demo kernel")
    elif not rw_probe:
        bad.append("libsassrw answered nothing with the knobs as deployed (the port is off, or it "
                   "handed the smoke's own classify call to Python), so this deployment runs that "
                   "walk in Python")
    elif not rw_before_run + rw_deployed:
        bad.append("libsassrw answered nothing with the knobs as deployed (no call of the scheduler "
                   "in this process before the run, nor in the run's loads and runs as deployed), "
                   "so this deployment runs that walk in Python; a run whose every synth tier is "
                   "Python tables, for artifacts Rust does not take, fails here too, as it should")
    final = answered()
    for name, n in zip(COUNTED, final):
        if ran and not n:
            bad.append(f"{name} answered no call")
    if bad:
        for b in bad:
            print("FAIL " + b)
        return 1
    print(f"native walks: OK, {ran} kernel(s) identical, native {total[0]:.2f} s against "
          f"Python {total[1]:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
