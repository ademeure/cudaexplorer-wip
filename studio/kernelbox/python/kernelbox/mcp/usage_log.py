"""The cost log: one JSON line per GPU operation on a Modal KernelBox, and one line for the router
itself every ten minutes, so that a reader can see what really cost money (docs/USAGE_LOG.md).

Both Modal modes write it: our own deploy, and a person's own KernelBox in their own workspace,
where the log is theirs to read. The router writes it into the Volume ``kbox-usage``, which only
the router mounts, as ``<UTC day>.<router>.jsonl``: one file per router container, because two
routers overlap during a deploy. A line holds seconds and counts only. It names no kernel, source,
label, path, token or person, and it gives the operation's time rounded down to the minute.
``python -m kernelbox.usage`` reads the files and prints the tables in USD.

Recording costs the calling tool one small dict and a list append. One thread writes the lines
every FLUSH_S seconds, each day's lines in one write. A write that fails keeps its lines for the
next flush, and a line it left whole is read once by its seq. A commit of the Volume then runs
on a thread of its own, because the SDK's commit has no deadline, and a failed one is retried at
the next flush. A failure here never reaches a tool."""
from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import logging
import os
import threading
import time
from types import MappingProxyType

from kernelbox import _container_usage

log = logging.getLogger("kbox.mcp")

VERSION = 1
#: The router's Volume and where it mounts it (mcp/modal.py).
VOLUME = "kbox-usage"
MOUNT = "/var/kbox-usage"
#: How often the lines reach the file, and the router's use is sampled, in seconds.
FLUSH_S = 30.0
#: The router writes its own line at each multiple of this on the UTC clock, so that a line never
#: spans two hours or two days.
TICK_S = 600.0
#: Lines kept while the file cannot be written; past this the oldest are dropped.
MAX_PENDING = 100_000
#: Containers whose last CPU count the log keeps; past this the longest unseen is forgotten.
MAX_CONTAINERS = 4096
#: How long a router's exit waits for a flush in progress, and then for its commit, in seconds.
CLOSE_WAIT_S = 10.0
#: A Volume commit running longer than this is named once in the router's log.
COMMIT_WARN_S = 300.0

#: The kind of each GPU tool; another tool is "other".
KINDS = MappingProxyType({
    "run_cubin": "run", "run_cubin_batch": "run", "submit_cubin_batch": "run",
    "profile_cubin": "ncu", "profile_cubin_batch": "ncu", "run_harness": "harness"})
#: The GPU counts a Modal container can hold, as a gpu_type's ``:N`` suffix spells them.
_GPU_COUNTS = frozenset("12345678")
#: The file calls a write can fail in, named here so a test can fail them for the log alone.
_write, _ftruncate, _close = os.write, os.ftruncate, os.close


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def known_gpu_type(gpu_type) -> str | None:
    """``gpu_type`` in the GPU catalog's spelling (``h100:4`` is ``H100:4``) when the catalog
    names it, with an optional ``:N`` count, else None, so a typo, a pasted token or a kernel's
    name passed as a GPU type never reaches the log."""
    if not isinstance(gpu_type, str):
        return None
    name, sep, count = gpu_type.strip().partition(":")
    if sep and count not in _GPU_COUNTS:
        return None
    try:
        from kerneltools.gpu_catalog import catalog_gpu_types
        spelled = {known.upper(): known for known in catalog_gpu_types()}
    except Exception:                                # noqa: BLE001 — no catalog: not logged
        return None
    known = spelled.get(name.upper())
    return None if known is None else known + sep + count


def short_id(container_id: str) -> str:
    """A container's name in the log: 8 hex of the sha256 of Modal's container id."""
    return hashlib.sha256(container_id.encode()).hexdigest()[:8]


def minute(epoch: float) -> str:
    """``epoch`` rounded down to the minute, as ``2026-12-06T04:10Z``."""
    return time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(epoch))


def _put(rec: dict, key: str, value, digits: int) -> None:
    """Set ``rec[key]`` when ``value`` is a number; an absent key means unknown, never 0."""
    if _num(value) and value == value and abs(value) != float("inf"):
        rec[key] = round(max(0.0, float(value)), digits)


def dispatches(results) -> list[dict]:
    """One entry per GPU container call behind ``results``: the container (short_id), the call's
    start and end in seconds since that container booted (c_start_s, c_end_s), the seconds it held
    the GPU (gpu_s) and how many GPUs (gpus, when more than one), whether it paid the container's
    start (cold) and how long that start took (boot_s), and the container's CPU-seconds so far and
    memory at the call's end. The GPU container stamps these on its results
    (modal_sandbox._stamp_fn_epochs, _gpu_client)."""
    from kernelbox._gpu_client import _container_first_epoch
    seen: dict = {}
    for r in results or ():
        t = r.get("timings") if isinstance(r, dict) else None
        c = t.get("container") if isinstance(t, dict) else None
        if not isinstance(c, dict) or not isinstance(c.get("id"), str):
            continue
        start, end = t.get("fn_start_epoch"), t.get("fn_end_epoch")
        if not (_num(start) and _num(end)) or (c["id"], start) in seen:
            continue
        d = {"container": short_id(c["id"]), "gpu_s": round(max(0.0, end - start), 3)}
        booted = _container_first_epoch(t)
        if booted is not None:
            _put(d, "c_start_s", start - booted, 2)
            _put(d, "c_end_s", end - booted, 2)
        if isinstance(c.get("cold"), bool):
            d["cold"] = c["cold"]
            if c["cold"] and "c_start_s" in d:
                d["boot_s"] = d["c_start_s"]
        for key in ("gpus", "call_index"):
            if _num(c.get(key)) and 1 <= c[key] < 2**31:
                d[key] = int(c[key])
        _put(d, "cpu_total_s", c.get("cpu_total_s"), 2)
        _put(d, "mem_gib", c.get("mem_gib"), 3)
        if c.get("mem_src") in ("cgroup", "proc"):
            d["mem_src"] = c["mem_src"]
        seen[(c["id"], start)] = d
    return list(seen.values())


def _pool(results, posture) -> str:
    """Where the calls ran: ``warm`` (TrustedGpu) or ``single`` (a single-use container), from the
    results' own ``security.container`` labels, because a trusted profile can run single-use
    (_gpu_client.warm_profiles_off). The caller's posture decides only when no result says."""
    pools = set()
    for r in results or ():
        security = r.get("security") if isinstance(r, dict) else None
        label = security.get("container") if isinstance(security, dict) else None
        if label == "warm_trusted_modal_gpu":
            pools.add("warm")
        elif label == "single_use_restricted_modal_gpu":
            pools.add("single")
    if len(pools) == 1:
        return pools.pop()
    return "warm" if posture == "trusted" else "single"


def op_record(tool: str, envelope: dict | None, results, *, gpu_type, posture,
              outcome: str | None = None, end_s=None, now: float | None = None) -> dict:
    """The line for one GPU operation, from its envelope's time split
    (docs/BATCH_ENVELOPE_TIMING.md) and its results' container stamps (``dispatches``)."""
    env = envelope if isinstance(envelope, dict) else {}
    end_s = env.get("total_s", env.get("handler_duration_s")) if end_s is None else end_s
    now = time.time() if now is None else now
    rec = {"v": VERSION, "where": "modal", "kind": KINDS.get(tool, "other"),
           "tool": tool if tool in KINDS else "other",
           "at": minute(now - (end_s if _num(end_s) else 0.0)),
           "outcome": outcome or ("ok" if env.get("ok") else "failed"),
           "pool": _pool(results, posture)}
    spelled = known_gpu_type(gpu_type)
    if spelled:
        rec["gpu_type"] = spelled
    if results is not None:
        rec["items"] = len(results)
    _put(rec, "end_s", end_s, 3)
    _put(rec, "start_s", env.get("kbox_queue_s", env.get("queue_wait_s")), 3)
    _put(rec, "kbox_queue_s", env.get("kbox_queue_s"), 3)
    _put(rec, "modal_queue_s", env.get("modal_queue_s"), 3)
    _put(rec, "setup_s", env.get("setup_s"), 3)
    _put(rec, "kernel_s", env.get("gpu_active_s"), 6)
    _put(rec, "bench_s", env.get("bench_overhead_s"), 3)
    ds = dispatches(results)
    if ds:
        rec["gpu_s"] = round(sum(d["gpu_s"] for d in ds), 3)
        if all("cold" in d for d in ds):
            rec["cold"] = any(d["cold"] for d in ds)
        boots = [d["boot_s"] for d in ds if "boot_s" in d]
        if boots:
            rec["boot_s"] = round(sum(boots), 3)
        rec["dispatches"] = ds
    return rec


def outcome_of(exc: BaseException) -> str:
    """The outcome of an operation that raised ``exc``."""
    from kernelbox.mcp.gpu_queue import GPURefusal
    from kernelbox.mcp.sched import EvaluationTimeout
    if isinstance(exc, (EvaluationTimeout, TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled"
    if isinstance(exc, GPURefusal):
        return "refused"
    return "failed"


class UsageLog:
    """The lines of one router (or a test), written to ``<directory>/<UTC day>.<writer>.jsonl``.
    ``commit`` runs after a write that added lines (the Volume's commit on Modal). ``router``,
    when given, holds what Modal bills the router on (its CPU and memory requests, region and
    nonpreemptible), and makes the log sample the router's use at each flush and write the router's
    own line at each multiple of ``tick_s``."""

    def __init__(self, directory: str, *, writer: str, commit=None, router: dict | None = None,
                 flush_s: float = FLUSH_S, tick_s: float = TICK_S, usage=None,
                 started_at: float | None = None):
        self.directory, self.writer, self.commit = directory, writer, commit
        # whole seconds, so each boundary is exact and adding one always moves past the last
        self.router, self.flush_s, self.tick_s = router, flush_s, max(1, int(tick_s))
        self._seq = 0                                # each line's number in this router's files
        self._cpu_gap_s = 0.0                        # seconds since the last good CPU reading
        self._usage = usage or _container_usage.container_usage
        self._lock = threading.Lock()                # the queued lines and the CPU baselines
        # One writer at a time: the log thread's sample, router line and flush, or the exit's.
        self._flush_lock = threading.RLock()
        self._torn: set[str] = set()                 # files a failed write may have left mid-line
        self._pending: list[dict] = []
        self._cpu_seen: dict[str, tuple[int, float]] = {}   # container -> (call_index, its CPU)
        self._dropped = 0
        self._dirty = False                          # written lines no commit has carried yet
        self._committing: threading.Thread | None = None
        self._commit_at, self._commit_warned = 0.0, False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # The router's first line counts from its container's start (``started_at``), boot and
        # all, because Modal bills that too; a later line counts from the line before it.
        self._tick_at = time.time() if started_at is None else started_at
        self._sample_at = self._tick_at
        self._sample_cpu = 0.0 if started_at is not None else self._usage().get("cpu_total_s")
        self._tick = self._new_tick()

    @staticmethod
    def _new_tick() -> dict:
        return {"cpu_s": 0.0, "cpu_billed_s": 0.0, "mem_gib_s": 0.0, "mem_billed_gib_s": 0.0,
                "mem_gib_max": 0.0, "unread_s": 0.0, "mem_src": None}

    def start(self) -> "UsageLog":
        self._thread = threading.Thread(target=self._run, name="kbox-usage-log", daemon=True)
        self._thread.start()
        atexit.register(self.close)
        return self

    def add(self, rec: dict) -> None:
        """Queue one line. Each dispatch gets its own CPU-seconds (cpu_s): the container's count
        at this call less its count at the latest earlier call seen on it, or, at the first call
        seen on a container, its whole count (its boot and any calls not seen included). A call
        older than one already seen (a result that arrived late) gets none, because the later
        call's count holds it. So a container's calls add up to its count in any arrival order."""
        with self._lock:
            ds = rec.get("dispatches") or ()
            total, known = 0.0, bool(ds)
            for d in ds:
                cpu, index = d.get("cpu_total_s"), d.get("call_index")
                last = self._cpu_seen.pop(d["container"], None)   # back in as the newest below
                if cpu is None or index is None or (last is not None and index <= last[0]):
                    known = False
                    if last is not None:
                        self._cpu_seen[d["container"]] = last
                    continue
                d["cpu_s"] = cpu if last is None else round(max(0.0, cpu - last[1]), 2)
                self._cpu_seen[d["container"]] = (index, cpu)
                total += d["cpu_s"]
            if known:
                rec["cpu_s"] = round(total, 2)
            while len(self._cpu_seen) > MAX_CONTAINERS:     # forget the longest unseen
                del self._cpu_seen[next(iter(self._cpu_seen))]
            # A write that failed may have left whole lines behind, and the retry writes them
            # again; the reader keeps one line per number (kernelbox.usage).
            rec["seq"], self._seq = self._seq, self._seq + 1
            self._pending.append(rec)
            if len(self._pending) > MAX_PENDING:
                self._dropped += len(self._pending) - MAX_PENDING
                del self._pending[:len(self._pending) - MAX_PENDING]

    def sample(self, now: float | None = None) -> None:
        """Count the router's use since the last sample. Modal bills each second the larger of
        the request and the use, so each sample adds the larger of the two to the billed sums, and
        a sample with no reading still bills the request (its seconds go in unread_s). A router
        line ends at each multiple of tick_s on the UTC clock that the sample reaches, however
        many after a stall, with the sample's sums shared out by time, so no line spans two hours
        and nothing is sampled twice."""
        # a clock stepped back counts as no time, so no line starts before the one it follows
        now = max(time.time() if now is None else now, self._sample_at)
        use = self._usage()
        start, dt = self._sample_at, now - self._sample_at
        req = self.router or {}
        cpu, mem = use.get("cpu_total_s"), use.get("mem_gib")
        cpu_read = _num(cpu) and _num(self._sample_cpu)
        used = max(0.0, cpu - self._sample_cpu) if cpu_read else 0.0
        cpu_req = req.get("cpu_req", 0.0)
        if cpu_read:
            # the CPU used since the last good reading, floored over that whole span, less the
            # floor the unread samples in it already billed
            cpu_billed = max(used, cpu_req * (self._cpu_gap_s + dt)) - cpu_req * self._cpu_gap_s
            self._cpu_gap_s = 0.0
        else:
            cpu_billed = cpu_req * dt
            # a first reading starts the count; until then each sample bills the floor alone
            self._cpu_gap_s = 0.0 if _num(cpu) else self._cpu_gap_s + dt
        gained = {"cpu_s": used, "cpu_billed_s": cpu_billed,
                  "mem_gib_s": mem * dt if _num(mem) else 0.0,
                  "mem_billed_gib_s": max(mem if _num(mem) else 0.0,
                                          req.get("mem_req_gib", 0.0)) * dt,
                  "unread_s": 0.0 if cpu_read and _num(mem) else dt}
        cuts = []
        if self.router is not None:
            boundary = (int(start) // self.tick_s + 1) * self.tick_s       # an int, past start
            while boundary <= now:
                cuts.append(boundary)
                boundary += self.tick_s
        prev = start
        for i, end in enumerate([*cuts, now]):
            share = (end - prev) / dt if dt > 0 else 1.0
            for key, value in gained.items():
                self._tick[key] += value * share
            if _num(mem) and (end > prev or dt == 0):
                self._tick["mem_gib_max"] = max(self._tick["mem_gib_max"], mem)
                self._tick["mem_src"] = use.get("mem_src")
            if i < len(cuts):
                self.add(self._end_line(end))
            prev = end
        self._sample_at, self._sample_cpu = now, cpu if _num(cpu) else self._sample_cpu

    def _end_line(self, at: float) -> dict:
        """The router's line from the last one to ``at``: its wall, the CPU-seconds and
        GiB-seconds it used, and what Modal bills for them, beside its requests. ``at`` in the
        line is the interval's start."""
        t = self._tick
        rec = {"v": VERSION, "where": "modal", "kind": "router", "at": minute(self._tick_at),
               "router": self.writer, **(self.router or {}),
               "wall_s": round(max(0.0, at - self._tick_at), 1)}
        for key in ("cpu_s", "cpu_billed_s", "mem_gib_s", "mem_billed_gib_s", "mem_gib_max"):
            rec[key] = round(t[key], 3)
        if t["unread_s"]:
            rec["unread_s"] = round(t["unread_s"], 1)
        if t["mem_src"]:
            rec["mem_src"] = t["mem_src"]
        self._tick_at, self._tick = at, self._new_tick()
        return rec

    def router_line(self, now: float | None = None) -> dict | None:
        """The router's last line, up to ``now`` (its exit), after sample() has queued those that
        end at a tick boundary before it; None when one just ended at ``now``."""
        self.sample(now)
        # the sample's own time: a clock stepped back since the last sample counts as no time
        end = self._sample_at
        return self._end_line(end) if end > self._tick_at else None

    def flush(self) -> None:
        """Append the queued lines to their day's file, each day in one write that is undone when
        it fails, so a day's lines are written whole or kept for the next flush. Then start a
        commit when lines were written since the last good one and none is running."""
        with self._flush_lock:
            with self._lock:
                pending, self._pending = self._pending, []
                dropped, self._dropped = self._dropped, 0
            if dropped:
                log.warning("usage log: dropped %d lines the file could not take", dropped)
            days: dict[str, list[dict]] = {}
            for rec in pending:
                days.setdefault(rec["at"][:10], []).append(rec)
            failed: list[dict] = []
            for day, recs in days.items():
                path = os.path.join(self.directory, f"{day}.{self.writer}.jsonl")
                try:
                    written = self._append(path, "".join(
                        json.dumps(r, separators=(",", ":")) + "\n" for r in recs))
                except Exception:                    # noqa: BLE001 — keep the lines, whatever broke
                    log.exception("usage log: %s not written; kept for the next flush", path)
                    written = False
                if written:
                    self._dirty = True
                else:
                    failed.extend(recs)
            if failed:
                with self._lock:
                    self._pending[:0] = failed
            self._start_commit()

    def _append(self, path: str, text: str) -> bool:
        """Append ``text`` to ``path`` and return True, or return False to keep its lines for the
        next flush. A failed write is cut back to where it began; when the cut fails too, or the
        close reports an error after the write, the lines go again at the next flush. Lines a
        failed write left whole then appear twice, and the reader keeps one of each by its
        ``seq``; a torn line, or one a delayed close error may have cut, is followed by a new
        line, so only it is lost."""
        data = (("\n" if path in self._torn else "") + text).encode("utf-8")
        try:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        except OSError as exc:
            log.warning("usage log: %s not opened (%s); kept for the next flush", path, exc)
            return False
        written = False
        try:
            size = os.fstat(fd).st_size
            try:
                view = memoryview(data)
                while view:
                    view = view[_write(fd, view):]
                written = True
                self._torn.discard(path)
            except OSError as exc:
                log.warning("usage log: %s not written (%s); kept for the next flush", path, exc)
                try:
                    _ftruncate(fd, size)            # no half line, and no line twice
                except OSError:
                    self._torn.add(path)
                    log.warning("usage log: %s may hold a partial line", path)
        except OSError as exc:
            log.warning("usage log: %s not written (%s); kept for the next flush", path, exc)
        finally:
            try:
                _close(fd)
            except OSError as exc:                   # a delayed write error: written again
                log.warning("usage log: %s not closed cleanly (%s); kept for the next flush",
                            path, exc)
                written = False
                # the write may have landed only in part, so the retry starts on a line of its own
                self._torn.add(path)
        return written

    def _start_commit(self) -> bool:
        """Start a commit on a thread of its own when lines wait for one and none is running.
        False when no thread can start: at interpreter shutdown, which is where the router's
        exit runs (atexit, and Python 3.12 refuses new threads there)."""
        if self.commit is None or not self._dirty:
            return True
        if self._committing is not None and self._committing.is_alive():
            # a slow commit carries these too, or the next one does; say so once if it hangs
            if not self._commit_warned and time.time() - self._commit_at > COMMIT_WARN_S:
                self._commit_warned = True
                log.warning("usage log: a Volume commit has run %.0f s; new lines wait for it",
                            time.time() - self._commit_at)
            return True
        thread = threading.Thread(target=self._commit_once, daemon=True, name="kbox-usage-commit")
        # cleared before the start, so a commit that fails at once marks the lines again
        self._dirty, self._commit_at, self._commit_warned = False, time.time(), False
        try:
            thread.start()
        except RuntimeError:
            self._dirty = True
            return False
        self._committing = thread
        return True

    def _commit_once(self) -> None:
        try:
            self.commit()
        except Exception as exc:                     # noqa: BLE001 — retried at the next flush
            self._dirty = True
            log.warning("usage log: commit failed (%s: %s)", type(exc).__name__, exc)

    def _run(self) -> None:
        while not self._stop.wait(self.flush_s):
            try:
                with self._flush_lock:
                    if self._stop.is_set():
                        return                       # the exit writes the last lines
                    if self.router is not None:
                        self.sample()                # and the router's line at a boundary
                    self.flush()
            except Exception:                        # noqa: BLE001 — the log must outlive a bug
                log.exception("usage log: flush failed")

    def close(self) -> None:
        """Write the router's last line and everything queued, and commit them (the router's
        exit). Nothing shows that Modal's own commit at a container's exit comes after this, so
        the exit commits too. Each wait, for a flush in progress and for a commit thread, is at
        most CLOSE_WAIT_S. At interpreter shutdown no thread can start, so the commit runs in the
        exit's own thread with no deadline. It never raises."""
        if self._stop.is_set():
            return
        self._stop.set()
        try:
            self._close()
        except Exception:                            # noqa: BLE001 — the exit goes on
            log.exception("usage log: exit failed; %d lines not written", len(self._pending))

    def _close(self) -> None:
        if not self._flush_lock.acquire(timeout=CLOSE_WAIT_S):
            log.warning("usage log: a flush is stuck; %d lines not written at exit",
                        len(self._pending))
            return
        try:
            last = self.router_line() if self.router is not None else None
            if last is not None:
                self.add(last)
            self.flush()
        finally:
            self._flush_lock.release()
        for attempt in range(2):     # a commit that was already running may predate these lines
            running = self._committing
            if running is not None:
                running.join(timeout=CLOSE_WAIT_S)
                if running.is_alive():
                    log.warning("usage log: the exit's commit did not end in %.0f s",
                                CLOSE_WAIT_S)
                    return
            if not self._dirty or attempt == 1:
                return
            if not self._start_commit():
                # No thread starts at interpreter shutdown, where the router's exit runs
                # (atexit), so the exit commits here; a wedged Volume then holds it until Modal
                # stops the container, which loses nothing that a timeout would have saved.
                self._commit_once()
                return


def open_router(st, directory: str = MOUNT, *, commit=None, router: dict | None = None,
                started_at: float | None = None):
    """Start the router's log in its Volume's mount; ``st.usage_log`` stays None when the mount is
    missing, so the router serves on without it."""
    if not os.path.isdir(directory):
        log.warning("usage log: %s is not mounted; no cost log", directory)
        return None
    writer = short_id(_container_usage.task_id() or f"pid-{os.getpid()}")
    st.usage_log = UsageLog(directory, writer=writer, commit=commit, router=router,
                            started_at=started_at).start()
    return st.usage_log


def _default_gpu_type(gpu_type):
    if gpu_type:
        return gpu_type
    try:
        from kernelbox.backends import get_config
        return get_config().modal_gpu_type
    except Exception:                                # noqa: BLE001 — unknown, then
        return None


def record_op(st, tool: str, envelope: dict, results, *, gpu_type, posture) -> None:
    """Log one finished GPU operation (a tool's envelope with its time split stamped)."""
    sink = getattr(st, "usage_log", None)
    if sink is None:
        return
    try:
        sink.add(op_record(tool, envelope, results, gpu_type=_default_gpu_type(gpu_type),
                           posture=posture))
    except Exception:                                # noqa: BLE001 — never the tool's failure
        log.exception("usage log: %s not recorded", tool)


def record_failure(st, tool: str, exc: BaseException, *, end_s: float, gpu_type,
                   posture) -> None:
    """Log one GPU operation that raised: its outcome and wall, and nothing it did not measure."""
    sink = getattr(st, "usage_log", None)
    if sink is None:
        return
    try:
        sink.add(op_record(tool, None, None, gpu_type=_default_gpu_type(gpu_type),
                           posture=posture, outcome=outcome_of(exc), end_s=end_s))
    except Exception:                                # noqa: BLE001 — never the tool's failure
        log.exception("usage log: %s not recorded", tool)
