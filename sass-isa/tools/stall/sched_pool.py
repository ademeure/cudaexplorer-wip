#!/usr/bin/env python3
"""Copy-on-write Tables sharing for the fork-pool eval harnesses.

preload() builds the learned-RW table, the pipe map and one Tables per (arch,
mode), exact twins included, in the parent before the fork; freeze() moves
them to the permanent GC generation, so workers share them as COW pages
instead of ~3.3 GB each. The constructor calls are the ones workers used to
make, so predictions are bit-identical; workers only write per-kernel scratch.

    tbls = sched_pool.preload(tables_path, learned, modes=(True,))
    sched_pool.freeze()
    ... get_context("fork").Pool(workers) ...   # no learned-loading init
    tbl = sched_pool.get_tables(arch, conservative)   # in a worker
"""

import gc
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict_stall
import analyze_deps
import stall_knobs  # installs the sass_rw.load_learned purge
import sass_rw
import sched_cache
from analyze_deps import DEFAULT_PIPES, load_pipes

# (canonical_arch, conservative) -> Tables, built in the parent before the fork
_TBLS = {}
_PRELOADED = False


def preload(tables_path, learned, modes=(True,), arches=None,
            build_twins=True, warm_arches=()):
    """Load learned/pipes and build Tables for every arch of the tables json
    and each mode in ``modes``, with the conservative tables' exact twins
    (shared with the exact instance when False is also in ``modes``).
    Load the lazy prediction floors for ``warm_arches`` in the parent so
    forked workers share the same verified slices."""
    global _PRELOADED, _FALLBACK_PATH
    _FALLBACK_PATH = tables_path
    sched_cache.load_learned_purged(learned)
    load_pipes(analyze_deps.DEFAULT_PIPES)
    if arches is None:
        arches = sorted(predict_stall._load_json_cached(tables_path)
                        ["raw_pair"])
    for arch in arches:
        exact = None
        if False in modes or (True in modes and build_twins):
            exact = predict_stall.Tables(tables_path, arch, False)
        if False in modes:
            _TBLS[(arch, False)] = exact
        if True in modes:
            tbl = predict_stall.Tables(tables_path, arch, True)
            if build_twins:
                assert exact._bra_path == tbl._bra_path
                tbl._exact_twin = exact
            _TBLS[(arch, True)] = tbl
    if True in modes and not predict_stall.LIFT_OFF:
        for arch in warm_arches:
            _ = get_tables(arch, True).pred_floors
    _PRELOADED = True
    return _TBLS


def freeze():
    """Move everything loaded so far to the permanent GC generation."""
    gc.collect()
    gc.freeze()


def get_tables(arch, conservative):
    """Worker-side lookup; builds in the worker if the arch was not preloaded."""
    canon = stall_knobs.ARCH_ALIAS.get(arch, arch)
    tbl = _TBLS.get((canon, conservative))
    if tbl is None:
        tbl = predict_stall.Tables(_FALLBACK_PATH, arch, conservative)
        _TBLS[(canon, conservative)] = tbl
    return tbl


_FALLBACK_PATH = None


def worker_init(learned, pipes=None):
    """The Pool initializer for the fan-out harnesses: learned-RW table and pipe
    map (``pipes=None`` = DEFAULT_PIPES)."""
    if learned:
        sass_rw.load_learned(learned)
    p = DEFAULT_PIPES if pipes is None else pipes
    if p and os.path.exists(p):
        load_pipes(p)


def mem_available_kb():
    """MemAvailable in kB, or 0 when unknown (a system with no /proc, such as macOS)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1])
    except FileNotFoundError:
        pass
    return 0


def clamp_workers(n, per_worker_gb=3.0, parent_gb=4.0):
    """Clamp a fork pool of ``n`` workers: MemAvailable < 30 GB halves it, and
    inside a cgroup limit it must fit ``parent_gb`` plus ``per_worker_gb`` per
    worker (measured ~3.5 GB parent, 1-2 GB per worker in a 32G scope), since
    an overflowing pool has a worker OOM-killed."""
    if n < 1:
        raise ValueError(f"a pool needs at least one worker, got {n}")
    avail_kb = mem_available_kb()
    if avail_kb and avail_kb < 30 * 1024 * 1024:
        n2 = max(1, n // 2)
        print(f"[sched_pool] MemAvailable {avail_kb/1048576:.1f}GB < 30GB: "
              f"workers {n} -> {n2}", file=sys.stderr)
        n = n2
    from rsi_core import proc
    # the tightest limit, ceiling or request over this process less its working set
    head = proc.container_headroom_bytes(0)
    if head is not None:
        what = f"the cgroup's {head/2**30:.1f}GB free memory"
        # 90% of the free memory: the per-worker figure is an estimate
        budget = 0.9 * head / 2**30 - parent_gb
        fit = int(budget // per_worker_gb) if budget > 0 else 0
        if fit < 1:
            # the parent plus one worker would be OOM-killed: refuse up front
            sys.exit(f"[sched_pool] {what} cannot hold the {parent_gb}GB "
                     f"parent plus one {per_worker_gb}GB worker (90% budget): run "
                     f"this in a larger scope, or, if the scope is large enough, let "
                     f"this process read its cgroup's memory files, since one that "
                     f"does not read counts as 0 free")
        if fit < n:
            print(f"[sched_pool] {what}: workers {n} -> {fit} "
                  f"({per_worker_gb}GB each + {parent_gb}GB parent, 90% of "
                  f"the free memory)", file=sys.stderr)
            n = fit
    return n


def _run_job(fn, job):
    """Keep the preloaded tables but release the last chunk's instruction text."""
    try:
        return fn(job)
    finally:
        # A worker can outlive thousands of kernels across multiple pools.
        # The next job needs the tables but none of this chunk's text keys.
        analyze_deps.clear_text_memos()


def run_pool(fn, jobs, workers):
    """Yield ``fn(job)`` for every job, in completion order, from a fork pool.

    multiprocessing.Pool waits forever for a worker that died (an OOM kill);
    ProcessPoolExecutor raises, which this turns into a RuntimeError."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    from multiprocessing import get_context

    if workers < 1:
        raise ValueError(f"run_pool needs at least one worker, got {workers}")
    jobs = list(jobs)
    if not jobs:
        return
    ex = ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))),
                             mp_context=get_context("fork"))
    done = False
    try:
        # inside the try: a worker can die while the queue fills
        futures = [ex.submit(_run_job, fn, job) for job in jobs]
        for fut in as_completed(futures):
            yield fut.result()
        done = True
    except BrokenProcessPool as e:
        raise RuntimeError(
            "a pool worker died before finishing its job (killed? an "
            "OOM kill inside a MemoryMax scope?); the run is incomplete"
        ) from e
    finally:
        if not done:
            # results still pending are discarded: kill rather than wait
            _kill_workers(ex)
        # nothing outlives the call, so no later fork happens multi-threaded
        ex.shutdown(wait=True, cancel_futures=not done)


def _kill_workers(ex, join_s=10):
    """SIGKILL and reap every worker so none keeps holding the scope's memory."""
    procs = list((getattr(ex, "_processes", None) or {}).values())
    if not procs:  # an executor without the 3.12 process table
        kill = getattr(ex, "kill_workers", None)
        if kill is not None:
            kill()
        return
    for p in procs:
        try:
            p.kill()
        except Exception:  # noqa: BLE001 - already gone
            pass
    for p in procs:
        p.join(join_s)
