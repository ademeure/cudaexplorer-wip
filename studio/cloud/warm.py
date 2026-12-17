"""Bake one architecture's scheduler caches at image build time.
Tables-only mode leaves floors untouched; no GPU execution occurs here.
Under SASS_SCHED_RS=1 it bakes the same Python tables, which the serve's edits still
load, and then warms the Rust scheduler's context for the default preset; a failure
there, or a context the cache does not hold afterwards, ends the bake with an error.
--fleet prepares the shared row evidence. Pass --jobs=N to build independent
parts in parallel. `warm.py ARCH [ARCH ...] --check` builds nothing. It
exits 1, with one line naming the entries missing, unless the cache holds every entry
a serve's first loads of those archs look up, each found as that load finds it, and
under SASS_SCHED_RS=1 each arch's Rust context too."""
import gc
import os
import sys
import time

R = os.environ.get("KG_REPO", "/opt/kg/repo")
sys.path[:0] = [os.path.join(R, "sass-isa/tools/stall"), os.path.join(R, "sass-isa/tools"),
                os.path.join(R, "core")]

arch = sys.argv[1]
t = time.time()
MODES = ("conservative", "exact")
#: printed when a bake starts on the Rust scheduler's context (SASS_SCHED_RS=1). app.py's WARM_RUST_PHASE is the
#: same words: an error exit or a crash after this line stops the image build, while a timeout or a SIGKILL does not
RUST_PHASE = "now the Rust scheduler's context"
if "--keys" in sys.argv[2:]:
    import json  # noqa: E402
    from sass_sched.api import fastload_keys  # noqa: E402
    print(json.dumps({m: {k: repr(v) for k, v in fastload_keys(arch, m).items()}
                      for m in MODES}))
    sys.exit(0)
if "--check" in sys.argv[2:]:
    from sass_sched import rs_backend  # noqa: E402
    from sass_sched.api import fastload_missing  # noqa: E402
    archs = [a for a in sys.argv[1:] if not a.startswith("--")]
    missing = fastload_missing(archs, MODES)
    if rs_backend.enabled():
        # the context the bake below warms under SASS_SCHED_RS=1, looked up as a load looks it up
        from rsi_core import sched_presets  # noqa: E402
        rs_backend.ensure_ready()
        missing += [f"{a}'s Rust scheduler context" for a in archs
                    if not rs_backend.baked(a, sched_presets.DEFAULT)]
    if missing:
        sys.exit(f"warm: the fast-load cache misses {', '.join(missing)}")
elif "--fleet" in sys.argv[2:]:
    # A placeholder modifier forces a lookup in the shared evidence. Check
    # that a fresh process can use the result without rebuilding it.
    from sass_sched import bake_row_evidence, row_rw  # noqa: E402
    jobs = next((int(arg[7:]) for arg in sys.argv[2:] if arg.startswith("--jobs=")), 1)
    if not bake_row_evidence(jobs=jobs):
        sys.exit("warm: could not build the shared register evidence")
    row_rw(arch, baked_only=True)("FFMA.INVALID7.???3 R1, R2, R3, R4;")
elif "--rw-only" in sys.argv[2:]:
    import sass_rw  # noqa: E402
    path = sass_rw.synth_path_for_arch(arch)
    if not path:
        sys.exit(f"warm {arch}: no rw_synth artifact for this arch")
    sass_rw.load_synth(path, expect_arch=arch)
else:
    from sass_sched import rs_backend  # noqa: E402
    from sass_sched.api import Scheduler  # noqa: E402

    warm = "--tables-only" not in sys.argv[2:]
    for mode in MODES:
        s = Scheduler(arch, mode, python=True)  # writes the fast-load tables, Python's under SASS_SCHED_RS=1 too
        if warm:
            s.prewarm(want_yield=True)
            s.prewarm(want_yield=False)
        # one build in memory at a time, so a bake's memory cap need cover one: the next mode's
        # build starts only once this one's tables are freed, a collection included in case its
        # parts refer to each other
        del s
        gc.collect()
    if warm and rs_backend.enabled():
        # Under SASS_SCHED_RS=1 the serve's edits still load the Python Scheduler baked above. What
        # runs on the Rust scheduler is fill_cubin and a Scheduler built directly, and this warms the
        # one context that fill_ctrl.py and the assembler's --sched ask for when no preset is named
        # (the default preset's): the Rust scheduler exports it from a Python Scheduler on its first
        # use and keeps it in the fast-load cache. A row that routes another call to Rust adds that
        # call's context here. Whatever fails from here on (the presets' import, no library, a stale
        # one, a failed export) ends the bake with an error, and the image's bake (app.py
        # _bake_caches) knows this phase by the line below, which comes first
        print(f"warm {arch}: {RUST_PHASE}", flush=True)
        from rsi_core import sched_presets  # noqa: E402

        rs_backend.ensure_ready()
        rs_backend.prewarm(arch, sched_presets.DEFAULT)
        # the prewarm builds the context even when it can keep none in the cache (no code identity,
        # an unwritable folder), and a bake that kept none has baked nothing for a serve
        if not rs_backend.baked(arch, sched_presets.DEFAULT):
            sys.exit(f"warm {arch}: the Rust scheduler's context was built, but the fast-load cache "
                     "does not hold it, so a serve would build it again")
print(f"warm {arch}: {time.time() - t:.1f}s", flush=True)
