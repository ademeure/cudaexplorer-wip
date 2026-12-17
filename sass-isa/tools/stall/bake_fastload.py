#!/usr/bin/env python3
"""Prepare the scheduler caches in KernelBox's Modal router image.

    python bake_fastload.py [--data-dir DIR] [--jobs N] [--fleet] [ARCH ...]

Each process builds the Python Scheduler in the exact_safe mode used for
edits, including the register analysis and both yield choices. The cache
keys bind the inputs, code and scheduler settings. A changed input triggers
a fresh build when the scheduler runs.

With no ARCH arguments, bake every architecture covered by the bundle.
The default uses one process. The personal router image uses four. A partial
bake normally reports the failed targets and succeeds if any target passed.
Use --fleet for a complete image build. It requires all targets to pass
and verifies the shared evidence used for rows that need a second check.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.append(os.path.dirname(HERE))  # tools/ holds the rsi_core link, so a run with no venv finds it


def arches_of(data_dir):
    """The architectures to bake: the tables' arches, within SLIM.json's."""
    from sass_sched.api import ArtifactBundle
    have = list(ArtifactBundle(data_dir).supported_arches())
    slim = os.path.join(data_dir, "SLIM.json")
    if os.path.isfile(slim):
        with open(slim) as f:
            keep = set(json.load(f).get("arches") or ())
        have = [a for a in have if a in keep]
    return have


def bake(arch, data_dir):
    """Construct and prewarm; raise unless the tables were a fast-load hit or
    a tables entry for ``arch`` is on disk afterwards in the folder this
    process writes (fastload_put swallows write errors). A lane's hit may come
    from the shared folder, which it never writes (artifact_io.fastload_dir)."""
    import glob
    import artifact_io
    from sass_sched.api import ArtifactBundle, Scheduler
    # The fast-load tables are the Python Scheduler's, so the bake builds it under SASS_SCHED_RS=1 too.
    s = Scheduler(arch, "exact_safe", ArtifactBundle(data_dir), python=True)
    s.prewarm(want_yield=True)
    s.prewarm(want_yield=False)
    if s.fastload["tables"] != "hit" and not glob.glob(
            os.path.join(artifact_io.fastload_dir(data_dir), "tables-%s-*.pkl" % arch)):
        raise RuntimeError("no fast-load tables entry was written for %s (a full or "
                           "read-only %s?)" % (arch, artifact_io.fastload_dir(data_dir)))


def _timed(arch, data):
    start = time.monotonic()
    try:
        bake(arch, data)
    except Exception as exc:  # Report individual failures even if another architecture succeeded.
        return arch, time.monotonic() - start, f"{type(exc).__name__}: {exc}"
    return arch, time.monotonic() - start, None


def _work_size(arch):
    # Every architecture has some fixed startup cost. The remaining work
    # tracks the size of its register table. Start the longest loads first.
    import sass_rw
    name = sass_rw.synth_path_for_arch(arch)
    try:
        return os.path.getsize(name) if name else 0
    except OSError:
        return 0


def _results(arches, data, jobs):
    if jobs == 1 or len(arches) < 2:
        for arch in arches:
            yield _timed(arch, data)
        return

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    # Each architecture writes its own content-keyed files. Spawn clean
    # interpreters and release the scheduler's memory after each target.
    with ProcessPoolExecutor(max_workers=min(jobs, len(arches)), max_tasks_per_child=1,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        order = sorted(arches, key=_work_size, reverse=True)
        pending = [pool.submit(_timed, arch, data) for arch in order]
        for future in as_completed(pending):
            yield future.result()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=None,
                    help="the bundle (default $SASS_SCHED_DATA, else the checkout's scheduler/)")
    ap.add_argument("--jobs", type=int, default=1, help="build at most N architectures at once")
    ap.add_argument("--fleet", action="store_true",
                    help="require every cache and prepare cross-architecture register evidence")
    ap.add_argument("arch", nargs="*")
    a = ap.parse_args(argv)
    if a.jobs < 1:
        ap.error("--jobs must be positive")
    if a.fleet and a.arch:
        ap.error("--fleet requires the full bundle. Omit ARCH arguments.")
    from rsi_core import paths as rsi_paths
    data = os.path.expanduser(a.data_dir or rsi_paths.sched_data_dir())
    os.environ["SASS_SCHED_DATA"] = data  # fastload_dir() reads it
    arches = list(dict.fromkeys(a.arch or arches_of(data)))
    failed, t0 = [], time.time()
    for arch, elapsed, error in _results(arches, data, a.jobs):
        if error is None:
            print(f"bake {arch}: {elapsed:.1f}s", flush=True)
        else:
            failed.append(arch)
            print(f"bake {arch}: FAILED after {elapsed:.1f}s: {error}", flush=True)
    print("bake: %d of %d arches baked in %.1fs%s" % (
        len(arches) - len(failed), len(arches), time.time() - t0,
        "; FAILED (paid at run time instead): " + ", ".join(failed) if failed else ""),
        flush=True)
    if not a.fleet:
        return 1 if len(failed) == len(arches) else 0
    # The evidence builder reopens the register tables. Starting it before
    # the last writer finishes can make the two processes build them twice.
    if failed or not arches:
        return 1
    from sass_sched import bake_row_evidence
    start = time.monotonic()
    if not bake_row_evidence(jobs=a.jobs):
        print("bake: the shared register evidence is unavailable", file=sys.stderr)
        return 1
    print(f"bake: register evidence ready in {time.monotonic() - start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
