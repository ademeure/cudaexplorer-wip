#!/usr/bin/env python3
"""Slack-aware (placement-adjusted) under metric.

A raw under (our stall < NVIDIA's at one row) overstates the deficit when it is
only pad placement: the greedy sim front-loads a residual NVIDIA back-loads.
A focal under at i may borrow positive surplus from i-1 when i+1 and i-1
are both unrelated to it (no register overlap in any direction, different
pipe); the borrow reaches i-2, i-3 only while each is unrelated to the focal
and everything between. Control and barrier rows never take part. The raw
count is always reported beside the adjusted one.

Usage (the standard eval crib):

  PYTHONHASHSEED=0 python3 slack_under.py \
      --tables "$SASS_SCHED_DATA/tables_v10.json" \
      --learned "$SASS_SCHED_DATA/learned_rw_v3.json" \
      --chunk-dir POOL --conservative

--chunk-dir repeats (one worker queue, results per pool). --dump PATH writes
every raw under site as a JSON line, for diffing runs. --sample PCT strides
kernels; --sample-stride K evaluates one of K byte-balanced slices,
--sample-budget BYTES picks K, --sample-seed N picks the slice (seeds cover
disjoint slices). Sampled output is labeled SAMPLE: a smoke number only.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tools/ holds the rsi_core link, so a run with no venv finds it
import artifact_io  # noqa: E402
from analyze_deps import pipe_of  # noqa: E402

MAX_BACK = 3

_CTRLISH = {"BRA", "BRX", "BRXU", "JMP", "JMX", "EXIT", "RET", "CALL",
            "KILL", "BREAK", "WARPSYNC", "NANOSLEEP", "YIELD", "BAR",
            "BSYNC", "BSSY", "NOP"}


def _unrelated(ma, mb):
    """True iff a and b share no register and dispatch to different pipes."""
    ra, wa, _ska, roota, _ba = ma
    rb, wb, _skb, rootb, _bb = mb
    if roota in _CTRLISH or rootb in _CTRLISH:
        return False
    if (wa & rb) or (wa & wb) or (ra & wb):
        return False
    return pipe_of(roota) != pipe_of(rootb)


def adjusted_short(i, preds, acts, metas, max_back=MAX_BACK):
    """(adjusted_shortfall, depth_used) for focal i: 0 when unrelated
    predecessor surplus explains the raw under."""
    short = acts[i] - preds[i]
    if short <= 0:
        return 0, 0
    n = len(preds)
    if i + 1 >= n or i == 0:
        return short, 0
    if not _unrelated(metas[i], metas[i + 1]):
        return short, 0
    borrow = 0
    chain = [metas[i]]  # deeper predecessors must be unrelated to all of these
    for k in range(1, max_back + 1):
        j = i - k
        if j < 0:
            break
        if not all(_unrelated(metas[j], m) for m in chain):
            break
        chain.append(metas[j])
        borrow += max(0, preds[j] - acts[j])
        if borrow >= short:
            return 0, k
    return max(0, short - borrow), 0


def _keep(ki, m, phases):
    """Is kernel ``ki`` sampled: ``ki % m`` in ``phases`` (``m`` = KERNELS:
    ``phases`` are the indices themselves)."""
    if m == KERNELS:
        return ki in phases
    return m <= 1 or ki % m in phases


#: _keep's ``m`` for a job that names its kernel indices
KERNELS = -1


def _bins(per, workers):
    """How the pool runs kernels: ``per`` ([(job, {ki: cost})], one job per
    chunk) packed into bins, a kernel of at least half a worker's share (cap)
    alone, the rest first fit, largest first, within one job (a bin never
    spans chunks). [(cost, job, [ki])], longest first. _split_by_cost runs
    these bins, and _part_estimate times them, so the two agree."""
    cap = sum(sum(c.values()) for _, c in per) / (2 * workers)
    out = []
    for job, c in per:
        bins = []
        for ki in sorted(c, key=lambda k: (-c[k], k)):
            if c[ki] >= cap or not bins:
                bins.append([c[ki], [ki]])
                continue
            for b in bins:          # first fit, largest kernels first
                if b[0] + c[ki] <= cap:
                    b[0] += c[ki]
                    b[1].append(ki)
                    break
            else:
                bins.append([c[ki], [ki]])
        out += [(cost, job, kis) for cost, kis in bins]
    out.sort(key=lambda x: -x[0])
    return out


def _split_by_cost(jobs, workers, costs):
    """Split jobs by kernel cost (``costs(job)``) into _bins, whatever their
    count (one chunk can hold most of the work). Every kernel stays
    in one job, so the output is the unsplit run's. Returns (jobs, the number
    split from), longest first."""
    if not jobs:
        return jobs, 0
    per = [(job, costs(job)) for job in jobs]
    if sum(sum(c.values()) for _, c in per) <= 0:   # no cost to balance
        return jobs, len(jobs)
    return [(pool, chunk, cons, (KERNELS, frozenset(kis)))
            for _cost, (pool, chunk, cons, _keep_spec), kis in _bins(per, workers)], len(jobs)


#: which stall walks this run's kernels take: "python" or "native" (_walk_engine)
_ENGINE = "python"


def _walk_engine():
    """("native", None) when repair_schedule's walks run in libstallwalk
    (SASS_NATIVE_WALK 1 or auto, a stamped library that loads), else ("python",
    why not). A shadow mode runs both walks, so it costs what Python costs."""
    import native_lib
    m = native_lib.mode(os.environ.get("SASS_NATIVE_WALK"))
    if m not in ("1", "auto"):
        return "python", None if m == "0" else f"SASS_NATIVE_WALK={m} runs both walks"
    import stallwalk_native
    lib, why = stallwalk_native.LIB.load()
    if lib is None:
        return "python", why
    if not stallwalk_native.LIB.live_ok():
        return "python", "patched: a ported function changed"
    return "native", None


def _cpu_path(engine=None):
    """Where runs record each kernel's CPU seconds (machine-local), one record
    per walk engine (default this run's): the native walks take a tenth of the
    Python walks' CPU on a slow kernel, so either's seconds would misprice the
    other's runs."""
    engine = engine or _ENGINE
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    name = "stall_kernel_cpu.json" if engine == "python" else f"stall_kernel_cpu.{engine}.json"
    return os.path.join(base, "sass_sched", name)


def _chunk_key(path):
    """A chunk's record key: real path, size and mtime."""
    st = os.stat(path)
    return "%s|%d|%d" % (os.path.realpath(path), st.st_size, st.st_mtime_ns)


def _kernel_cpu(engine=None):
    """{chunk key: {kernel index: CPU seconds}} of earlier runs, or {}."""
    import json
    try:
        with open(_cpu_path(engine)) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _record_cpu(cpu, lower=None):
    """Merge into _cpu_path atomically, under a lock on its directory, so
    concurrent runs and workers merge and never replace each other's records:
    ``cpu`` ({chunk: {kernel index: CPU seconds}}) are finished kernels, whose
    seconds replace the entry; ``lower`` are kernels still running, whose CPU
    so far only raises it, so a stale bound never undercuts a finished
    kernel's seconds. Best-effort, failures logged."""
    import fcntl
    from rsi_core.io import atomic_write_json
    lower = lower or {}
    if not any(cpu.values()) and not any(lower.values()):
        return
    lock = None
    try:
        d = os.path.dirname(_cpu_path())
        os.makedirs(d, exist_ok=True)
        lock = os.open(d, os.O_RDONLY)      # flock the directory: no lock file
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = _kernel_cpu()

        def entry(path):
            key = _chunk_key(path)
            if not isinstance(old.get(key), dict):
                old[key] = {}
            return old[key]
        for path, ks in cpu.items():
            if ks:
                entry(path).update({str(ki): round(v, 3) for ki, v in ks.items()})
        for path, ks in lower.items():
            if ks:
                e = entry(path)
                for ki, v in ks.items():
                    was = _secs(e.get(str(ki)))
                    if was is None or was < v:
                        e[str(ki)] = round(v, 3)
        # renamed under the lock; a hint, so no fsync, and mode 0600 under the umask as mkstemp
        # made it before
        atomic_write_json(_cpu_path(), old, fsync=False, create_mode=0o600)
    except Exception as e:  # noqa: BLE001  a hint: never fail the run
        print(f"[slack_under] kernel CPU record not written ({e!r})",
              file=sys.stderr)
    finally:
        if lock is not None:
            os.close(lock)


def _secs(v):
    """A record entry's (or a plan's) CPU seconds as a float, or None:
    anything but a finite nonnegative number is none, 10**400 too (JSON holds
    it as an integer no float can; a hint never stops a run)."""
    import math
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        v = float(v)
    except OverflowError:
        return None
    return v if math.isfinite(v) and v >= 0 else None


#: how often (s) a worker writes its record (--record-every)
RECORD_EVERY_S = 60


class _Beat:
    """A job's own CPU record, written by a thread every ``every`` seconds:
    the kernels finished since the last write (their seconds) and the kernel
    still running (its CPU so far, a lower bound), then once more when the
    job ends. The gate's timeout SIGKILLs the run, which then leaves at least
    that for the kernel in flight, so a retry plans it higher or defers it.
    One write per beat, not one per kernel: every write rewrites
    the whole record under one lock, and workers finishing millisecond stub
    kernels would queue on it."""

    def __init__(self, chunk, every):
        import threading
        self.chunk, self.every = chunk, every
        self.lock = threading.Lock()
        self.done, self.cur = {}, None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def start(self, ki, c0):
        with self.lock:
            self.cur = (ki, c0)

    def end(self, ki, cpu):
        with self.lock:
            self.cur = None
            self.done[ki] = cpu

    def _write(self):
        import time
        with self.lock:
            done, self.done = self.done, {}
            lower = {self.cur[0]: time.process_time() - self.cur[1]} if self.cur else {}
        _record_cpu({self.chunk: done}, lower={self.chunk: lower})

    def _run(self):
        while not self.stopped.wait(self.every):
            self._write()

    def stop(self):
        self.stopped.set()
        self.thread.join()
        self._write()


#: the least a record must sum to (CPU s) for the split to trust it
_MIN_RECORD_S = 1.0


def _records():
    """This run's walk engine's CPU record, and the Python walks' record when
    the engine is another ({} else): its seconds stand in for a kernel the
    engine's own record lacks."""
    return _kernel_cpu(), (_kernel_cpu("python") if _ENGINE != "python" else {})


def _job_costs(jobs, measured=None):
    """(costs(job), what they are): recorded CPU seconds, else the Python
    walks' seconds (a native run's estimate: the slower walks' seconds), else
    rows squared scaled by the recorded median, else rows squared.
    ``measured`` (a set) gains (pool, chunk, ki) of each kernel whose cost
    this engine's record holds; every other cost is an estimate."""
    import statistics
    known, other = _records()
    per, ratios, alts, n_alt = {}, [], [], 0
    for job in jobs:
        pool, chunk_path, _cons, (m, phases) = job
        try:
            key = _chunk_key(chunk_path)
            rec, orec = known.get(key) or {}, other.get(key) or {}
        except OSError:
            rec = orec = {}
        chunk = artifact_io.load_pickle(chunk_path)
        rows = {ki: len(k["texts"]) ** 2 for ki, k in enumerate(chunk)
                if _keep(ki, m, phases)}
        if not isinstance(rec, dict):
            rec = {}
        if not isinstance(orec, dict):
            orec = {}
        got = {ki: _secs(rec.get(str(ki))) for ki in rows}
        if measured is not None:
            measured.update((pool, chunk_path, ki) for ki, v in got.items() if v is not None)
        alt = {ki: _secs(orec.get(str(ki))) for ki in rows if got[ki] is None}
        ratios += [got[ki] / r for ki, r in rows.items()
                   if got[ki] is not None and r]
        alt = {ki: v for ki, v in alt.items() if v is not None}
        alts += [alt[ki] / r for ki, r in rows.items() if ki in alt and r]
        n_alt += len(alt)
        got.update(alt)
        per[id(job)] = (rows, got)
    ratios = ratios or alts
    if not ratios or sum(v for _, got in per.values() for v in got.values()
                         if v is not None) < _MIN_RECORD_S:
        # nothing measurable recorded: per-kernel jobs would only reread chunks
        return (lambda job: per[id(job)][0]), "rows squared"
    scale = statistics.median(ratios)
    out = {k: {ki: (v if v is not None else rows[ki] * scale)
               for ki, v in got.items()} for k, (rows, got) in per.items()}
    n = sum(v is None for _, got in per.values() for v in got.values())
    what = "an earlier run's CPU seconds" + (
        f", {n_alt} kernels at the Python walks' seconds" if n_alt else "") + (
        f", {n} kernels estimated" if n else "")
    return (lambda job: out[id(job)]), what


def _kernel_costs(jobs, measured=None):
    """([(pool, chunk, ki, cost)] of every kernel ``jobs`` keep, what the costs
    are): _job_costs over all of them, so estimated kernels take their scale
    from the whole slice (``measured``: _job_costs')."""
    costs, what = _job_costs(jobs, measured)
    return [(pool, chunk, ki, cost) for job in jobs for pool, chunk, _c, _k in [job]
            for ki, cost in costs(job).items()], what


def _chunk_phase(ordinal, stride, seed):
    """The stride phase of the chunk at ``ordinal``: seed + ordinal, so every
    phase gets chunks even when chunks are shorter than the stride."""
    return (seed + ordinal) % max(1, stride)


def _odd(s):
    """Forced odd: chunks alternate 16-row stub kernels with real ones, so an
    even stride samples only stubs, or none."""
    s = max(1, s)
    return s + 1 if s > 1 and s % 2 == 0 else s


def _stride(sample_pct):
    """Deterministic odd kernel stride for --sample PCT (1 = every kernel)."""
    if not sample_pct:
        return 1
    return _odd(round(100 / sample_pct))


def _chunk_bytes(path):
    """Bytes a chunk unpickles to (raw size, or its counted zstd stream)."""
    physical = artifact_io.resolve(path)
    with open(physical, "rb") as f:
        raw = f.read(4) != artifact_io._ZSTD_MAGIC
    if raw:
        return os.path.getsize(physical)
    total = 0
    with artifact_io.open_artifact(path) as stream:
        while True:
            block = stream.read(1 << 22)
            if not block:
                return total
            total += len(block)


def _balanced_slices(items, sizes, k):
    """Split ``items`` into ``k`` near-equal-byte slices, largest first into the
    lightest (deterministic). Returns (slices, totals)."""
    k = max(1, min(k, len(items)))
    order = sorted(range(len(items)), key=lambda i: (-sizes[i], i))
    slices = [[] for _ in range(k)]
    totals = [0] * k
    for i in order:
        j = min(range(k), key=lambda s: (totals[s], s))
        slices[j].append(i)
        totals[j] += sizes[i]
    return [[items[i] for i in sorted(sl)] for sl in slices], totals


def _units(chunks, sizes, budget=None):
    """A pool's pieces: whole chunks, except that a chunk over the budget splits
    into m odd kernel phases (it still loads whole; the budget bounds kernels).
    Returns ([(chunk, m, phase)], weights)."""
    units, weights = [], []
    for c, b in zip(chunks, sizes):
        m = _odd(-(-b // budget)) if budget and b > budget else 1
        for phase in range(m):
            units.append((c, m, phase))
            weights.append(-(-b // m))
    return units, weights


def _spread(jobs, workers):  # -> (jobs, f)
    """With fewer jobs than workers, split each job f ways by kernel index, f
    the largest odd count whose parts all fit the workers at once (9 parts on 8
    workers ran the ninth alone)."""
    f = workers // max(1, len(jobs))
    f -= 1 - f % 2
    if not jobs or f <= 1:
        return jobs, 1
    out = []
    for pool, chunk, cons, (m, phases) in jobs:
        if m == KERNELS:
            # a job naming its kernels: each part takes every f-th of them
            kis = sorted(phases)
            out += [(pool, chunk, cons, (KERNELS, frozenset(kis[j::f])))
                    for j in range(f) if kis[j::f]]
        else:
            out += [(pool, chunk, cons, (m * f, frozenset(p + m * j for p in phases)))
                    for j in range(f)]
    return out, f


def _index(key):
    """A record key's kernel index, or None: a hint never stops a run ("²"
    passes isdigit, and int() refuses it)."""
    try:
        return int(key) if isinstance(key, str) and key.isdecimal() else None
    except ValueError:
        return None


def _recorded(jobs):
    """Does the CPU record hold seconds _job_costs would trust (_MIN_RECORD_S
    over the kernels ``jobs`` keep)? No chunk is loaded: the no-record shaping
    never loads one."""
    total = 0.0
    for known in _records():
        for _pool, chunk, _cons, (m, phases) in jobs:
            try:
                rec = known.get(_chunk_key(chunk))
            except OSError:
                continue
            if not isinstance(rec, dict):
                continue
            if m == KERNELS:        # the kept kernels' entries only
                got = (rec.get(str(ki)) for ki in phases)
            else:
                got = (v for key, v in rec.items()
                       if (ki := _index(key)) is not None and _keep(ki, m, phases))
            total += sum(_secs(v) or 0.0 for v in got)
    return total >= _MIN_RECORD_S


def _shared_arches(jobs):
    """Find architectures that more than one job can use. Read each chunk
    once even when the planner split it across several workers."""
    from stall_knobs import ARCH_ALIAS

    selections = {}
    for _, path, conservative, selection in jobs:
        if conservative:
            selections.setdefault(path, []).append(selection)
    seen, shared = set(), set()
    for path, parts in selections.items():
        chunk = artifact_io.load_pickle(path)
        for m, phases in parts:
            arches = {ARCH_ALIAS.get(k["arch"], k["arch"]) for ki, k in enumerate(chunk)
                      if _keep(ki, m, phases) and k["arch"]}
            shared.update(seen & arches)
            seen.update(arches)
        del chunk
    yield from sorted(shared)


def _shape_jobs(jobs, workers, plan_costs=None):
    """(the jobs as the pool runs them, the line that says how). With CPU
    seconds they split into _bins by kernel cost whatever their count, as
    _part_estimate times them (once, 7 chunk jobs on 7 workers ran a chunk
    holding 92% of the slice's seconds as one 8,982 CPU-s job): a planned
    part with its plan's ``plan_costs`` ({(pool, chunk, ki): cost}, what),
    other runs with their own. With none, by kernel index when few, by rows
    squared when fewer than the workers, else as they are."""
    if not jobs or workers <= 1:        # one worker runs them all in turn
        return jobs, None
    if plan_costs is not None:
        by = {}
        for (pool, chunk, ki), v in plan_costs[0].items():
            by.setdefault((pool, chunk), {})[ki] = v

        def costs(job):
            pool, chunk, _cons, (m, phases) = job
            got = by.get((pool, chunk), {})
            if m == KERNELS:        # every one priced (_plan_jobs checked)
                return {ki: got[ki] for ki in phases}
            return {ki: v for ki, v in got.items() if _keep(ki, m, phases)}
        what = plan_costs[1]
    elif _recorded(jobs):
        costs, what = _job_costs(jobs)
    else:
        costs, what = None, "rows squared"
    if what == "rows squared":
        spread, f = _spread(jobs, workers)
        if f > 1:
            return spread, (f"=== {len(jobs)} chunk job(s) split {f} ways by kernel "
                            f"index over {workers} workers: each part unpickles its "
                            f"chunk, so the SAMPLE line's loaded bytes are read {f} "
                            f"times ===")
        if len(jobs) >= workers:
            return jobs, None
        costs = costs or _job_costs(jobs)[0]
    n0 = len(jobs)
    jobs, _ = _split_by_cost(jobs, workers, costs)
    return jobs, (f"=== {n0} chunk job(s) split by kernel cost ({what}) into "
                  f"{len(jobs)} over {workers} workers, longest first: each job "
                  f"unpickles its chunk ===")


def _budget_stride(units, weights, budget):
    """--sample-budget: the fewest byte-balanced slices that each fit ``budget``."""
    n = max(1, len(units))
    k = max(1, -(-sum(weights) // max(1, budget)))
    while k < n and max(_balanced_slices(units, weights, k)[1]) > budget:
        k += 1
    return min(k, n)


def _sample_chunks(chunks, stride, seed, sizes=None, budget=None):
    """Chunk sampling: slice ``seed`` mod K of the pool's byte-balanced split.
    Returns (jobs, K, bytes); jobs are (chunk, (m, phases))."""
    if sizes is None:
        sizes = [_chunk_bytes(c) for c in chunks]
    units, weights = _units(chunks, sizes, budget)
    slices, totals = _balanced_slices(units, weights, stride)
    k = len(slices)
    picked = {}
    for c, m, phase in slices[seed % k]:
        picked.setdefault(c, (m, set()))[1].add(phase)
    jobs = [(c, (m, frozenset(ph))) for c, (m, ph) in picked.items()]
    return jobs, k, totals[seed % k]


#: a stall_pool slice's wall seconds per CPU second of its longest worker (c42's
#: gate: 3,429 s for a 1,784 CPU-s makespan), and its fixed cost
WALL_PER_CPU = 2.0
WALL_FIXED_S = 120
#: the most parts a slice is split into across runs
MAX_PARTS = 4
#: the least share of a slice's estimated cost a native run's own record must
#: hold before the slice is split into parts on it
MIN_MEASURED_SHARE = 0.5


def _lpt(costs, workers):
    """Longest-first makespan of ``costs`` on ``workers``."""
    import heapq
    load = [0.0] * max(1, workers)
    for c in sorted(costs, reverse=True):
        heapq.heapreplace(load, load[0] + c)
    return max(load)


def _wall(cpu):
    """Estimated wall seconds of a run whose longest worker has ``cpu`` CPU
    seconds."""
    return cpu * WALL_PER_CPU + WALL_FIXED_S


def _part_estimate(kernels, n, workers):
    """Estimated wall seconds of the heaviest of ``n`` _plan_parts parts of
    ``kernels`` ([(pool, chunk, ki, cost)]), each part run as the pool runs
    it: its _bins, longest first, on ``workers`` (a coarse bin can hold more
    than a worker's share)."""
    if not kernels:
        return _wall(0)
    cost = {(p, c, ki): v for p, c, ki, v in kernels}
    worst = 0.0
    for part in _plan_parts(kernels, n)["parts"]:
        per = {}
        for p, c, ki in part:
            per.setdefault((p, c), {})[ki] = cost[(p, c, ki)]
        if per:
            worst = max(worst, _lpt([b[0] for b in _bins(sorted(per.items()), workers)],
                                    workers))
    return _wall(worst)


def _defer(kernels, budget, measured=None):
    """(kept, deferred) of ``kernels`` ([(pool, chunk, ki, cost)]): a kernel
    runs on one worker, so one whose own wall is over ``budget`` fits no
    part of any split, and only wedges its slice.  The full-pool runs, which
    have no budget, run it.  Only a cost the record holds defers a kernel
    (``measured``: (pool, chunk, ki); None: every cost): an estimate is rows
    squared, and one 112,296-row kernel, estimated at ~16 k CPU-s and
    deferred from every sampled run, takes 15 CPU-s. A kernel too slow for
    its run leaves a lower bound when the run is killed (_Beat), which defers
    it from the retry.  A deferred entry is {pool, chunk, ki, rows, cpu,
    wall}; test_gates prints them from the plan."""
    def over(k):
        return _wall(k[3]) > budget and (measured is None or tuple(k[:3]) in measured)
    kept = [k for k in kernels if not over(k)]
    deferred, loaded = [], {}
    for pool, chunk, ki, cost in sorted(k for k in kernels if over(k)):
        if chunk not in loaded:
            loaded = {chunk: artifact_io.load_pickle(chunk)}    # one chunk at a time
        deferred.append({"pool": pool, "chunk": chunk, "ki": ki,
                         "rows": len(loaded[chunk][ki]["texts"]), "cpu": round(cost, 3),
                         "wall": round(_wall(cost), 3)})
    return kept, deferred


def _deferred_line(d, budget):
    """A deferred kernel's line."""
    name = os.path.join(os.path.basename(os.path.dirname(d["chunk"])),
                        os.path.basename(d["chunk"]))
    return (f"=== DEFERRED to the full-pool run: {name} ki={d['ki']}, {d['rows']} rows, "
            f"est {d['cpu']:.0f} CPU-s, {d['wall']:.0f} s on one worker > budget "
            f"{budget:.0f} s ===")


def _choose_parts(kernels, workers, budget):
    """The fewest parts (<= MAX_PARTS) of ``kernels`` ([(pool, chunk, ki,
    cost)]) whose heaviest fits ``budget``, else the fewest within 1% of the
    best estimate."""
    est = {n: _part_estimate(kernels, n, workers) for n in range(1, MAX_PARTS + 1)}
    for n in sorted(est):
        if est[n] <= budget:
            return n, est
    best = min(est.values())
    return min(n for n, e in est.items() if e <= best * 1.01), est


def _plan_parts(kernels, n):
    """Split ``kernels`` ([(pool, chunk, ki, cost)]) into ``n`` near-equal-cost
    parts, deterministically. Returns a JSON-able plan."""
    parts = [[] for _ in range(n)]
    load = [0.0] * n
    for pool, chunk, ki, cost in sorted(kernels, key=lambda k: (-k[3], k[0], k[1], k[2])):
        j = min(range(n), key=lambda p: (load[p], p))
        parts[j].append([pool, chunk, ki])
        load[j] += cost
    return {"version": 1, "n": n,
            "parts": [sorted(p) for p in parts], "cost": [round(x, 3) for x in load]}


def _plan_costs(plan):
    """A plan's kernel costs ({(pool, chunk, ki): CPU s}, what), or None;
    refusing a damaged one (a cost that is no finite nonnegative number would
    only crash the bins)."""
    if "costs" not in plan:
        return None
    out = {}
    for entry in plan["costs"]:
        if not (isinstance(entry, list) and len(entry) == 4 and _secs(entry[3]) is not None):
            sys.exit(f"INVALID PART PLAN: a kernel cost is damaged ({entry!r}): refusing")
        out[tuple(entry[:3])] = _secs(entry[3])
    return out, "the plan's costs"


def _plan_jobs(jobs, plan, i):
    """The jobs of part ``i`` (1-based), refusing a plan whose parts and
    deferred kernels no longer partition the kernels ``jobs`` keep."""
    import collections
    want = set()
    for pool, chunk, _cons, (m, phases) in jobs:
        n = len(artifact_io.load_pickle(chunk))
        want |= {(pool, chunk, ki) for ki in range(n) if _keep(ki, m, phases)}
    got = collections.Counter(tuple(k) for p in plan["parts"] for k in p)
    got.update((d["pool"], d["chunk"], d["ki"]) for d in plan.get("deferred", ()))
    if set(got) != want or any(v != 1 for v in got.values()):
        sys.exit(f"STALE PART PLAN: its {plan['n']} parts and "
                 f"{len(plan.get('deferred', ()))} deferred kernels do not partition "
                 f"this slice's {len(want)} kernels (the pool changed?): refusing")
    if "costs" in plan and not {tuple(k) for p in plan["parts"] for k in p} <= {
            tuple(k[:3]) for k in plan["costs"]}:
        sys.exit("STALE PART PLAN: a planned kernel has no cost in it: refusing")
    cons = {(pool, chunk): c for pool, chunk, c, _ in jobs}
    by = {}
    for pool, chunk, ki in plan["parts"][i - 1]:
        by.setdefault((pool, chunk), set()).add(ki)
    return [(pool, chunk, cons[(pool, chunk)], (KERNELS, frozenset(kis)))
            for (pool, chunk), kis in sorted(by.items())]


def _part_note(i, n, kernels, total, done=None):
    """The run's part line ('half 1/2 ... (half 2 pending)'); the last part says
    'all n ... run' only once ``done``."""
    word = "half" if n == 2 else "part"
    if done is False:
        rest = f"failed: {word} {i} pending"
    elif i < n:
        rest = (f"{word} {n} pending" if i + 1 == n
                else f"{word}s {i + 1}-{n} pending")
    elif done:
        rest = f"all {n} {'halves' if n == 2 else 'parts'} run"
    else:
        rest = f"{word} {i} pending: the last"
    return (f"{word} {i}/{n} of the slice, {kernels} of {total} kernels "
            f"({rest})")


def main():
    import argparse
    import collections

    import sched_pool

    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument(
        "--chunk-dir", action="append", required=True, metavar="DIR",
        help="chunk pool (repeat to dynamically share one worker pool)",
    )
    ap.add_argument("--learned", required=True)
    ap.add_argument("--conservative", action="store_true")
    # 12 workers: Tables are built once in the parent and shared COW
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dump", metavar="PATH",
                    help="write every raw under site as one JSON line "
                         "(pool, chunk, kernel, site, NVIDIA's word, ours, "
                         "the adjusted shortfall) — the per-site record "
                         "behind the counts, for A/B attribution")
    ap.add_argument("--sample-stride", type=int, default=0, metavar="K",
                    help="evaluate one slice of the pool's byte-balanced "
                         "split into K slices (K capped at the chunk count): "
                         "bounds bytes loaded and kernels evaluated")
    ap.add_argument("--sample-budget", type=int, default=None, metavar="BYTES",
                    help="like --sample-stride, with K the fewest slices that "
                         "each fit BYTES of unpickled chunks, computed from the "
                         "chunks this run lists (a chunk over BYTES splits by "
                         "kernel index); a pool within BYTES runs whole")
    ap.add_argument("--sample-seed", type=int, default=0, metavar="N",
                    help="with --sample, --sample-stride or --sample-budget: "
                         "the slice is N "
                         "mod K, so successive seeds cover disjoint slices")
    ap.add_argument("--sample", type=int, default=0, metavar="PCT",
                    help="evaluate ~PCT%% of kernels (deterministic "
                         "stride, kernel-level, phased by --sample-seed; not "
                         "with chunk sampling); output is "
                         "labeled SAMPLE — never quote it as a full run")
    ap.add_argument("--wall-budget", type=float, default=None, metavar="S",
                    help="split a slice whose estimated wall (by kernel cost, "
                         "at the worker count) exceeds S seconds into parts "
                         "run one per invocation: run part 1 and write the "
                         "plan to --parts-out. A kernel whose own wall on "
                         "one worker exceeds S fits no part: it is left out "
                         "and named on a DEFERRED line (a run without "
                         "--wall-budget runs it; --parts defers nothing)")
    ap.add_argument("--parts", type=int, default=None, metavar="N",
                    help="with --parts-out: split into N parts whatever the "
                         "estimate")
    ap.add_argument("--parts-out", metavar="PATH",
                    help="where --wall-budget / --parts writes the part plan")
    ap.add_argument("--parts-in", metavar="PATH",
                    help="run part --part of this plan (written by --parts-out)")
    ap.add_argument("--part", type=int, default=None, metavar="I",
                    help="with --parts-in: the part to run (1-based)")
    ap.add_argument("--plan-only", action="store_true",
                    help="with --parts-out: write the part plan and stop (no "
                         "tables, no predictions)")
    ap.add_argument("--record-every", type=float, default=RECORD_EVERY_S, metavar="S",
                    help="each worker writes the machine-local kernel CPU record "
                         "every S seconds: the kernels it finished, and the CPU "
                         "so far of the one still running as a lower bound, so a "
                         "killed run leaves at least that (0: only finished "
                         "jobs, as they end)")
    args = ap.parse_args()

    global _ARGS, _ENGINE
    _ARGS = args
    _ENGINE, why_not = _walk_engine()
    if _ENGINE == "native":
        print("=== stall walks: native (libstallwalk), CPU record "
              f"{os.path.basename(_cpu_path())} ===")
    elif why_not:
        print(f"=== stall walks: Python, the native walk is off ({why_not}) ===")
    if args.workers < 1:
        ap.error("--workers must be positive")
    if args.record_every < 0:
        ap.error("--record-every takes nonnegative seconds")
    if not 0 <= args.sample <= 100:
        ap.error("--sample takes a percentage in 0..100")
    if args.sample_stride < 0 or args.sample_seed < 0:
        ap.error("--sample-stride and --sample-seed take nonnegative integers")
    if args.sample_budget is not None and args.sample_budget <= 0:
        ap.error("--sample-budget takes a positive byte count")
    if args.sample_stride and args.sample_budget:
        ap.error("--sample-stride and --sample-budget are exclusive")
    if args.sample and (args.sample_stride or args.sample_budget):
        # a kernel phase follows the chunk's ordinal among the chunks run
        ap.error("--sample (kernels) and chunk sampling are exclusive")
    if (args.wall_budget is not None or args.parts) and not args.parts_out:
        ap.error("--wall-budget and --parts need --parts-out")
    if args.parts_in and not args.part:
        ap.error("--parts-in needs --part")
    if args.parts_in and (args.wall_budget is not None or args.parts):
        ap.error("--parts-in runs a saved plan: no --wall-budget / --parts")
    if not args.plan_only:
        # a plan only sizes no pool: --workers is the scope it plans for
        args.workers = sched_pool.clamp_workers(args.workers)
    canonical_dirs = [os.path.realpath(os.path.expanduser(d)) for d in args.chunk_dir]
    if len(canonical_dirs) != len(set(canonical_dirs)):
        ap.error("--chunk-dir entries must be distinct")
    pool_chunks = [artifact_io.paths(d, ".pkl") for d in args.chunk_dir]
    empty = [d for d, chunks in zip(args.chunk_dir, pool_chunks) if not chunks]
    if empty:
        sys.exit("FAIL-OPEN GUARD: no chunk inputs in " + ", ".join(empty))
    stride = _stride(args.sample)
    # one job per chunk: (pool, chunk, conservative, (m, phases))
    pool_jobs = [[(c, (stride, frozenset({_chunk_phase(o, stride, args.sample_seed)})))
                  for o, c in enumerate(chunks)] for chunks in pool_chunks]
    labels = ["SAMPLE " if stride > 1 else ""] * len(pool_chunks)
    chunk_slices = []
    if args.sample_stride > 1 or args.sample_budget:
        for p, (d, chunks) in enumerate(zip(args.chunk_dir, pool_chunks)):
            sizes = [_chunk_bytes(c) for c in chunks]
            want = (_budget_stride(*_units(chunks, sizes, args.sample_budget),
                                   args.sample_budget)
                    if args.sample_budget else args.sample_stride)
            jobs, k, got = _sample_chunks(chunks, want, args.sample_seed, sizes,
                                          args.sample_budget)
            if k <= 1:
                within = (f" within the {args.sample_budget / 2**20:.0f} MiB budget"
                          if args.sample_budget else "")
                print(f"=== {d}: whole pool, {len(chunks)} chunks, "
                      f"{sum(sizes) / 2**20:.0f} MiB{within} ===")
                continue
            split = sum(1 for _, (m, _) in jobs if m > 1)
            part = f" ({split} by kernel phase)" if split else ""
            size = dict(zip(chunks, sizes))
            loaded = sum(size[c] for c, _ in jobs)
            chunk_slices.append(f"{d}: chunks slice {args.sample_seed % k} of "
                                f"{k} (seed {args.sample_seed}), {len(jobs)} of "
                                f"{len(chunks)} chunks{part}, {got / 2**20:.0f} of "
                                f"{sum(sizes) / 2**20:.0f} MiB of kernels, "
                                f"{loaded / 2**20:.0f} MiB loaded")
            pool_jobs[p] = jobs
            labels[p] = "SAMPLE "
    totals = [collections.Counter() for _ in pool_chunks]
    jobs = [(pool_index, chunk, args.conservative, keep)
            for pool_index, chunk_jobs in enumerate(pool_jobs)
            for chunk, keep in chunk_jobs]
    part_note = part_args = None
    deferred, budget = [], args.wall_budget
    plan_costs = None   # (cost by kernel, what): a planned part's jobs run in its bins
    if args.parts_in:
        import json
        with open(args.parts_in) as f:
            plan = json.load(f)
        n = plan["n"]
        if not 1 <= args.part <= n:
            ap.error(f"--part {args.part} of a {n}-part plan")
        total = sum(len(p) for p in plan["parts"])
        plan_costs = _plan_costs(plan)
        if plan_costs is None:
            # a plan from before its costs were kept: price the slice as its
            # planner did, every kernel (the deferred too), never the part alone
            kernels, what = _kernel_costs(jobs)
            if what != "rows squared":
                plan_costs = ({k[:3]: k[3] for k in kernels}, what)
        slice_jobs, jobs = jobs, _plan_jobs(jobs, plan, args.part)
        here = len(plan["parts"][args.part - 1])
        # every part names the slice's deferred kernels, from the plan
        deferred, budget = plan.get("deferred", []), plan.get("wall_budget")
        planned = plan.get("engine", "python")
        if deferred and planned != _ENGINE:
            # Deferred on the other walks' seconds, while a run defers only on its
            # own engine's: the last part runs every deferred kernel
            # this engine's record does not put over the line, and the plan file
            # the gate reads names only the ones that stay out.
            measured = set()
            kernels, _what = _kernel_costs(slice_jobs, measured)
            cost = {tuple(k[:3]): k[3] for k in kernels}
            key = lambda d: (d["pool"], d["chunk"], d["ki"])    # noqa: E731
            still = [d for d in deferred if key(d) in measured and _wall(cost[key(d)]) > budget]
            back = [d for d in deferred if d not in still]
            if back and args.part == n:
                by = {}
                for d in back:
                    by.setdefault((d["pool"], d["chunk"]), set()).add(d["ki"])
                cons = {(p, c): x for p, c, x, _k in slice_jobs}
                jobs += [(p, c, cons[(p, c)], (KERNELS, frozenset(kis)))
                         for (p, c), kis in sorted(by.items())]
                if plan_costs is not None:
                    plan_costs[0].update({key(d): d["cpu"] for d in back})
                here += len(back)
                deferred = still
                with open(args.parts_in, "w") as f:
                    json.dump(dict(plan, deferred=still), f)
                print(f"=== PART PLAN made on the {planned} walks' CPU record: this last part "
                      f"also runs its {len(back)} deferred kernel(s) the {_ENGINE} walks' record "
                      f"does not defer ===")
            elif back:
                print(f"=== PART PLAN made on the {planned} walks' CPU record: its last part "
                      f"runs its {len(back)} deferred kernel(s) the {_ENGINE} walks' record does "
                      f"not defer ===")
        part_args = (args.part, n, here, total)
        part_note = _part_note(*part_args)
    elif args.parts_out:
        import json
        measured = set()
        kernels, what = _kernel_costs(jobs, measured)
        if budget is not None and not args.parts and what != "rows squared":
            # rows squared are no seconds: a slice with no record runs whole;
            # --parts splits whatever the estimate (a deferral could empty a part)
            kernels, deferred = _defer(kernels, budget, measured)
        if args.parts:
            n = args.parts
            if what == "rows squared":
                # Row weights can balance the parts but have no time scale.
                est = {}
                print("=== no kernel CPU record for this slice. "
                      "The split uses squared row counts and has no time estimate. ===")
            else:
                est = {n: _part_estimate(kernels, n, args.workers)}
        elif what == "rows squared":
            # no CPU record: the slice runs whole, and this run's record splits
            # a retry
            n, est = 1, {}
            print("=== no kernel CPU record for this slice: it runs whole ===")
        elif _ENGINE != "python" and \
                (own := sum(k[3] for k in kernels if tuple(k[:3]) in measured)) < \
                MIN_MEASURED_SHARE * sum(k[3] for k in kernels):
            # A native run priced mostly by estimates: the Python walks' seconds
            # price a native kernel up to ~15x high, and rows squared put an
            # 82,040-row kernel that takes 29 CPU-s at 1,995, so a split on them
            # is a part run the slice need not take (at 2 workers, all seed 6
            # split in two). It runs whole, and this run's record plans the next.
            n, est = 1, {}
            share = own / max(sum(k[3] for k in kernels), 1e-9)
            print(f"=== {what}: the {_ENGINE} walks' own seconds are {100 * share:.0f}% of "
                  f"this slice's estimated cost: it runs whole ===")
        else:
            n, est = _choose_parts(kernels, args.workers, args.wall_budget)
        if est:
            print("=== slice wall estimate (" + what + f", {args.workers} workers): "
                  + ", ".join(f"{k} part(s) {v:.0f} s" for k, v in sorted(est.items()))
                  + (f"; budget {args.wall_budget:.0f} s" if args.wall_budget else "")
                  + " ===")
        plan = _plan_parts(kernels, n)
        # the walks whose seconds deferred the plan's kernels and priced its bins
        plan["engine"] = _ENGINE
        if deferred:
            plan.update(deferred=deferred, wall_budget=budget)
        if what != "rows squared":
            # every part, part 1 too, runs in the bins of these costs: none is
            # priced again from a record that changes between parts (re-priced
            # after deferral, the bins would drift)
            plan["costs"] = sorted([p, c, ki, v] for p, c, ki, v in kernels)
            plan_costs = _plan_costs(plan)
        with open(args.parts_out, "w") as f:
            json.dump(plan, f)
        if n > 1 or deferred:
            jobs = _plan_jobs(jobs, plan, 1)
        if n > 1:
            part_args = (1, n, len(plan["parts"][0]), len(kernels))
            part_note = _part_note(*part_args)
    for d in deferred:
        print(_deferred_line(d, budget))
    if part_note:
        print(f"=== PART RUN: {part_note} ===")
    if args.plan_only:
        if not args.parts_out:
            ap.error("--plan-only needs --wall-budget / --parts and --parts-out")
        for line in chunk_slices:
            print(f"=== SAMPLE {line} ===")
        return
    jobs, line = _shape_jobs(jobs, args.workers, plan_costs)
    if line:
        print(line)
    # The prediction floors can occupy several GiB per worker if the
    # first access to the shared Tables happens after the fork.
    warm = args.conservative and args.workers > 1 and len(jobs) > 1
    sched_pool.preload(args.tables, args.learned, modes=(args.conservative,),
                       warm_arches=_shared_arches(jobs) if warm else ())
    sched_pool.freeze()
    sites = []
    cpu = {}
    for pool_index, st, under_sites, kcpu in sched_pool.run_pool(
            _work, jobs, args.workers):
        totals[pool_index].update(st)
        sites.extend(under_sites)
        for path, ks in kcpu.items():
            cpu.setdefault(path, {}).update(ks)
        # as each job ends: the gate's timeout SIGKILLs the run, and a killed
        # run that recorded nothing was retried as the same run
        _record_cpu(kcpu)
    if args.dump:
        import json
        sites.sort(key=lambda r: (r["pool"], r["chunk"], r["ki"], r["i"]))
        with open(args.dump, "w") as f:
            for r in sites:
                f.write(json.dumps(r) + "\n")
        print(f"dumped {len(sites)} raw under sites to {args.dump}")
    for line in chunk_slices:
        print(f"=== SAMPLE {line} — smoke numbers, NOT a full run ===")
    if stride > 1:
        print(f"=== SAMPLE ~{100/stride:.1f}% of kernels (deterministic "
              f"stride {stride}, seed {args.sample_seed} -> slice "
              f"{args.sample_seed % stride} of {stride}) — smoke numbers, "
              f"NOT a full run ===")

    failures = []
    for pool_index, (chunk_dir, tot) in enumerate(zip(args.chunk_dir, totals)):
        if len(totals) > 1:
            if pool_index:
                print()
            print(f"=== pool {chunk_dir} ===")
        failure = _report(tot, labels[pool_index])
        if failure:
            failures.append(
                f"{chunk_dir}: {failure}" if len(totals) > 1 else failure
            )
    if _ENGINE == "native":
        nat = collections.Counter()
        for tot in totals:
            nat.update({k: v for k, v in tot.items() if k.startswith("native ")})
        calls = nat["native answered"] + nat["native refused"]
        why = "; ".join(f"{k[len('native refused: '):]} ({v})" for k, v in sorted(nat.items())
                        if k.startswith("native refused: "))
        print(f"=== stall walks: native answered {nat['native answered']} of {calls} "
              f"repair calls{'; Python ran the rest: ' + why if why else ''} ===")
    if part_args:
        # after the report: complete only if it passed, else still pending
        print(f"=== PART RUN: {_part_note(*part_args, done=not failures)} ===")
    # the whole run's record once more, last: it heals a job's write that
    # failed or lost a race with another run, and the output never waits on it
    _record_cpu(cpu)
    if failures:
        sys.exit("; ".join(failures))


def _report(tot, label=""):
    """Print one pool's metrics and return its fail-open error, if any."""
    n = tot["n"]
    if tot["kern"] == 0 or n == 0:
        return (f"FAIL-OPEN GUARD: zero kernels/instructions evaluated "
                f"(kernels={tot['kern']}, n={n}, err={tot['err']}) — "
                f"refusing to exit 0.")
    print(f"{label}n={n}  exact {100*tot['exact']/n:.2f}%  "
          f"inflation {tot['psum']/max(tot['asum'],1):.4f}")
    print(f"{label}raw under      : {tot['under']:5d} "
          f"({100*tot['under']/n:.4f}%)")
    print(f"{label}adjusted under : {tot['adj_under']:5d} "
          f"({100*tot['adj_under']/n:.4f}%)  "
          f"[{tot['under']-tot['adj_under']} reclassified as "
          f"placement artifacts: depth1={tot['re1']} depth2={tot['re2']} "
          f"depth3={tot['re3']}]")
    print(f"{label}kernels={tot['kern']}  err={tot['err']} predict "
          f"exceptions ({100*tot['err']/tot['kern']:.4f}%)")
    if tot["err"] > 0.005 * tot["kern"]:
        return (f"FAIL-OPEN GUARD: {tot['err']}/{tot['kern']} kernels "
                f"raised in predict (>0.5%) — the gate population was "
                f"silently shrunk; investigate before trusting this run.")
    return None


def _work(job):
    """A pool job: its kernels' counts, under sites and CPU seconds, with its
    own CPU record as it runs (_Beat) when main asked for one."""
    every = getattr(_ARGS, "record_every", 0)
    beat = _Beat(job[1], every) if every else None
    try:
        return _evaluate(job, beat)
    finally:
        if beat is not None:
            beat.stop()


def _evaluate(job, beat):
    import collections
    import kernel_predict
    import stall_laws
    import sched_cache
    import sched_pool
    import time
    pool_index, chunk_path, conservative, (m, phases) = job
    chunk = artifact_io.load_pickle(chunk_path)
    st = collections.Counter()
    nat = None
    if _ENGINE == "native":     # this job's repair calls the native walk answered
        import stallwalk_native
        nat = stallwalk_native.STATS.sites["repair_schedule"]
        nrd = stallwalk_native.STATS.sites["repair_schedule:round"]
        nat0, nrd0 = collections.Counter(nat), collections.Counter(nrd)
    kcpu = {}  # kernel index -> CPU seconds (_record_cpu)
    sites = []  # raw under sites for --dump
    for ki, k in enumerate(chunk):
        if not _keep(ki, m, phases):
            continue
        st["kern"] += 1
        arch = k["arch"] or "?"
        tbl = sched_pool.get_tables(arch, conservative)
        # schedule-invariant rows from the sidecar cache when fresh, else live
        inv = sched_cache.load_kernel_invariants(
            chunk_path, ki, chunk=chunk, learned=_ARGS.learned)
        metas, ctrls, acts = inv["metas"], inv["ctrls"], inv["acts"]
        fil = [stall_laws.is_train_filler(t) for t in k["texts"]]
        c0 = time.process_time()
        if beat is not None:
            beat.start(ki, c0)
        try:
            preds = kernel_predict.predict_kernel(
                tbl, k["addrs"], k["texts"], k["his"],
                _pre=(metas, ctrls, fil))
        except Exception:
            st["err"] += 1  # counted; budget-gated in main (fail-open)
            continue
        finally:
            kcpu[ki] = time.process_time() - c0
            if beat is not None:
                beat.end(ki, kcpu[ki])
        for i in range(len(preds)):
            st["n"] += 1
            st["psum"] += preds[i]
            st["asum"] += acts[i]
            if preds[i] == acts[i]:
                st["exact"] += 1
            elif preds[i] < acts[i]:
                st["under"] += 1
                adj, depth = adjusted_short(i, preds, acts, metas)
                if adj > 0:
                    st["adj_under"] += 1
                else:
                    st[f"re{depth}"] += 1
                if _ARGS.dump:
                    sites.append({
                        "pool": pool_index,
                        "chunk": os.path.basename(chunk_path), "ki": ki,
                        "kernel": k.get("name", ""), "arch": arch, "i": i,
                        "addr": k["addrs"][i], "text": k["texts"][i],
                        "nv": acts[i], "ours": preds[i],
                        "adj": adj, "depth": depth})
    if nat is not None:
        for k, v in (collections.Counter(nat) - nat0).items():
            st["native " + k] += v
        # a round that refuses hands the rest of its call to Python: the call
        # started natively, but it was not answered natively
        mid = collections.Counter(nrd) - nrd0
        st["native answered"] -= mid["refused"]
        st["native refused"] += mid["refused"]
        for k, v in mid.items():
            if k.startswith("refused: "):
                st["native refused: mid-call, " + k[len("refused: "):]] += v
    return pool_index, st, sites, {chunk_path: kcpu}


if __name__ == "__main__":
    main()
