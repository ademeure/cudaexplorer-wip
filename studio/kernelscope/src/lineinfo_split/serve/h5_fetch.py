"""Each run's full buffers, fetched in the background right after the run (docs/HEAD_READBACK.md).

An API or MCP run stores a glimpse of each buffer in its .h5 and parks the whole buffer on
KernelBox, which deletes it at its first sweep after ``KBOX_RETURNS_TTL_S`` (300 s by default).
This serve's fetch thread pages those buffers into the run's own .h5 right after the run
(:func:`run_h5.maybe_fetch_full`), so a later read finds the whole buffer and an H5 read rarely
waits on the network. Once a file is whole, KernelBox's copy is deleted.

- **Which files.** The .h5 of each kernel's :data:`FETCH_RUNS` newest runs, among the files
  run_h5's rule keeps (two runs per kernel by default), that still say ``full_pending``. A run whose .h5
  the rule removed is never fetched, so a burst of runs downloads at most two runs' buffers per kernel.
  With a larger "Keep previous H5" count, an older file is fetched only when a read opens it. A fetch
  writes an output only up to its "Saved outputs" cap (run_h5._full_dataset). A run still in flight is
  left to the look after its op.
- **Restart.** The queue is the files themselves: a file that still says ``full_pending`` is still
  to fetch. The serve looks when it starts (:func:`install`), after each op whose reply names a
  run .h5 (:func:`after_op`), and after a run whose finish gave no reply of its own left at
  KernelBox the buffers its .h5 names (:func:`look`, serve/run_follow.py), so a fetch a restart cut
  short starts again. Its half-fetched copy
  was never put in place (a look sweeps it away once its process is gone, run_h5.sweep_upgrades),
  and KernelBox's copy is deleted only after it was.
- **Retries.** A look fetches one file, then looks again, so a read's file never waits behind a
  whole look and a run that arrived meanwhile takes the place of an older one. A file a fetch
  left waiting (its budget ran out, or its run was stored while it paged, which moved the file)
  is tried again every :data:`_RELOOK_S`, up to :data:`_TRIES` times, while KernelBox can still
  hold its copy (:data:`_GIVE_UP_S` after the run). A look that raised, or that a newest run's .h5
  refused an open, looks again after each of :data:`_FAILED_LOOK_S`, since a follow job's look may
  be the only one an idle serve makes.
- **Reads.** The H5 ops of local .h5 files run in the serve (serve/op_reads.py) and never page a
  buffer themselves. A read that meets a waiting file hands it to this thread and waits for it, up
  to :data:`READ_WAIT_S` for the whole op (:func:`full`); past that it reads what the file holds,
  and its reply says which buffers are still on the way (``full_fetch_deferred``). In a process
  without this thread, such as an op worker, :func:`full` fetches the file itself, as every read
  did before.
- **A person's private serve** has no thread: each of its ops talks to KernelBox in a session of
  its own (serve/private_remote.py), which nothing here could join, so it pages as before.
- **Offline.** A look makes no call while KernelBox is offline (``KBOX_MCP_OFFLINE``) or on a
  cpu-only serve, because a failed fetch marks a buffer lost for good. A read's own file is still
  tried, as before, and run_h5 answers it on a cpu-only serve without a call.
"""
from __future__ import annotations

import contextlib
import os
import threading
from rsi_core import forksafe
import time
import weakref
from typing import Optional
from rsi_core import mcp as _mcp

__all__ = ["READ_WAIT_S", "after_op", "deadline", "full", "install", "installed", "look",
           "offline_reason"]

# An H5 op waits this long, for all its files together, for the fetch of those still waiting. The
# 32 MiB fetch of one buffer from Modal took 8.6 s. A read holds the server's shared read
# gate and cannot be cancelled in the serve, so the wait is kept well under the old worst case of a
# read's own fetch (80 s), and past it the reply says what is still on the way.
READ_WAIT_S = 30.0
# A look that left a newest run's file waiting looks again this soon, at most _TRIES times a file,
# and never for a file written more than _GIVE_UP_S ago: KernelBox's sweep removes its copy any
# time after KBOX_RETURNS_TTL_S (300 s).
_RELOOK_S = 5.0
_TRIES = 5
_GIVE_UP_S = 900.0
# After a fetch whose file went (its run was stored, which moves the file into a stage that
# publishes a moment later) or stayed waiting, looks go on this long even when one finds nothing.
_WATCH_S = 120.0
# A look opens at most this many stored run .h5, the newest by creation, to find the newest runs.
# A store that keeps every run's .h5 ("Keep previous H5") holds thousands.
_LOOK_ROWS = 8
# A look fetches the waiting .h5 of each kernel's this many newest runs: the two that the default "Keep
# previous H5" count keeps (run_h5.DEFAULT_KEEP_PREVIOUS)
FETCH_RUNS = 2
# The thread ends after this long with nothing to do, and the next look or read starts it again.
_IDLE_S = 60.0
# A look that raised, on a store error a moment may clear, or that a newest run's .h5 refused an open, looks again
# after each of these in turn: 60 s in all, well inside KernelBox's sweep (KBOX_RETURNS_TTL_S, 300 s). A follow job
# asks for one look when its lookup of the run's .h5 could not finish (run_follow._Returns), which may be the only
# look an idle serve makes, so a look that failed must not end it (round 11, EB). Each look asked for counts again,
# but a file that refuses an open leaves looks unsure only for these 60 s from its first refusal, until it changes
# (round 14, HB; round 15, IA).
_FAILED_LOOK_S = (2.0, 4.0, 8.0, 16.0, 30.0)

_cv = forksafe.fresh(threading.Condition())
_spaces: dict = {}           # workdir realpath -> {"cfg": weak config maker, "look": bool}
_wanted: dict = {}           # file realpath -> (workdir key, [_Job, ...])
_thread: list = [None]


class _Job:
    __slots__ = ("done", "report")

    def __init__(self):
        self.done = threading.Event()
        self.report = None


def _key(workdir) -> Optional[str]:
    return os.path.realpath(workdir) if isinstance(workdir, str) and workdir else None


def install(srv) -> None:
    """Fetch the workspace of serve ``srv`` (its ``workdir`` and ``_op_config``) from now on, and
    look at it once, which resumes whatever a restart cut short. The thread holds the serve
    weakly, so a test's serve that goes away takes its workspace with it."""
    key = _key(getattr(srv, "workdir", None))
    if key is None:
        return
    with contextlib.suppress(Exception):
        if srv.personal_client():
            return
    ref = weakref.ref(srv)

    def cfg():
        s = ref()
        return None if s is None else s._op_config("h5-fetch")
    with _cv:
        _spaces[key] = {"cfg": cfg, "look": True, "next": None, "tried": {}, "watch": None, "failed": 0,
                        "unsure": {}}
        _start()


def installed(cfg) -> bool:
    """Whether this process fetches ``cfg``'s workspace in the background."""
    with _cv:
        return _key(getattr(cfg, "workdir", None)) in _spaces


def after_op(workdir, payload) -> None:
    """Look at the workspace once an op whose reply names a run .h5 (``h5_path``, at the top or on
    a side) has stored its run."""
    if not isinstance(payload, dict):
        return
    if "h5_path" not in payload and not any(isinstance(v, dict) and "h5_path" in v
                                            for v in payload.values()):
        return
    look(workdir)


def look(workdir) -> None:
    """Look at the workspace soon, when this process fetches it. :func:`after_op` asks for each reply
    that names a run .h5. A follow job asks when its finish op gave no report and the run's
    published .h5 still names full buffers, which it left at KernelBox (run_follow._Returns.left):
    the op's reply names no .h5 then, so nothing else would page them before KernelBox's sweep
    removed them (eighth review, CA)."""
    with _cv:
        space = _spaces.get(_key(workdir))
        if space is None:
            return
        space["look"], space["failed"] = True, 0
        _start()


def deadline() -> float:
    """The end of an H5 op's wait for its files' fetches (time.monotonic)."""
    return time.monotonic() + READ_WAIT_S


def full(path: str, cfg, until: Optional[float] = None) -> Optional[dict]:
    """A read's upgrade of run file ``path``: None when it needs none, else the report
    (``maybe_fetch_full``'s), with ``deferred`` naming the buffers still on the way when the
    fetch is not done by ``until`` (:func:`deadline`, which an op with several files shares). The
    caller reads the file through its item again after.

    A read past ``until`` starts no fetch: it answers with every buffer still on the way. Where
    no fetch thread serves the workspace (an op worker, a private serve) the read fetches the
    file itself, bounded by ``until`` as the thread's wait is."""
    from . import run_h5
    if not run_h5.full_pending(path):
        return None
    if until is not None and time.monotonic() >= until:
        return {"upgraded": [], "failed": {}, "deferred": run_h5.pending_keys(path)}
    key = _key(getattr(cfg, "workdir", None))
    job = _Job()
    with _cv:
        if key not in _spaces:
            job = None
        else:
            _wanted.setdefault(os.path.realpath(path), (key, []))[1].append(job)
            _start()
    if job is None:
        return run_h5.maybe_fetch_full(path, cfg, until=until)
    if job.done.wait(max(0.0, (until if until is not None else deadline()) - time.monotonic())):
        return job.report
    return {"upgraded": [], "failed": {}, "deferred": run_h5.pending_keys(path)}


def _start() -> None:
    """Under ``_cv``: wake the thread, or start it."""
    if _thread[0] is None or not _thread[0].is_alive():
        t = threading.Thread(target=_loop, daemon=True, name="kscope-h5-fetch")
        _thread[0] = t
        t.start()
    _cv.notify_all()


def _due(space, now) -> bool:
    return space["look"] or (space["next"] is not None and space["next"] <= now)


def _loop() -> None:
    while True:
        with _cv:
            while True:
                now = time.monotonic()
                if _wanted or any(_due(sp, now) for sp in _spaces.values()):
                    break
                nexts = [sp["next"] for sp in _spaces.values() if sp["next"] is not None]
                timeout = min(nexts) - now if nexts else _IDLE_S
                if not _cv.wait(timeout=max(0.01, timeout)) and not nexts and not _wanted \
                        and not any(_due(sp, time.monotonic()) for sp in _spaces.values()):
                    _thread[0] = None
                    return
            if _wanted:
                path, (key, _jobs) = next(iter(_wanted.items()))
                space = _spaces.get(key)
            else:
                path = None
                key, space = next((k, sp) for k, sp in _spaces.items() if _due(sp, now))
                space["look"], space["next"] = False, None
            maker = (space or {}).get("cfg")
        cfg = _config(maker)
        if cfg is None:
            with _cv:
                _spaces.pop(key, None)
                if path is not None:
                    _finish(path, None)
            continue
        if path is not None:
            _watch_after(space, path, _fetch(path, cfg))
            continue
        try:
            sure = _look(space, cfg)
        except Exception:                          # noqa: BLE001 - a store error a moment may clear
            sure = False
        _looked(space, sure)


def _look(space: dict, cfg) -> bool:
    """Fetch the first waiting file of the newest runs that may be tried now, then ask for another
    look at once; with none to try now, a look again when the next may be -> False when a newest
    run's .h5 refused an open, so the look could not tell whether it waits."""
    from . import run_h5
    run_h5.sweep_upgrades(cfg.workdir)
    if offline_reason() is not None:
        return True
    now, wall = time.monotonic(), time.time()
    tried, later, refused = space["tried"], None, []
    # forget the files no look will try again, so the record stays the newest runs' size
    for p in [p for p, (_c, t) in tried.items() if now - t > _GIVE_UP_S]:
        tried.pop(p, None)
    for path, written in _newest_pending(cfg, refused):
        count, last = tried.get(path, (0, None))
        if count >= _TRIES or (written and wall - written > _GIVE_UP_S):
            continue
        if last is not None and now - last < _RELOOK_S:
            later = min(later or float("inf"), last + _RELOOK_S)
            continue
        tried[path] = (count + 1, now)
        _watch_after(space, path, _fetch(path, cfg))
        with _cv:
            space["look"] = True
            _cv.notify_all()
        return True
    with _cv:
        if space["watch"] is not None and space["watch"] > now:
            later = min(later or float("inf"), now + _RELOOK_S)
        if later is not None:
            space["next"] = later
    return not _unsure(space, refused)


def _unsure(space: dict, refused: list) -> list:
    """The files of ``refused`` that leave a look unsure: each for the sum of :data:`_FAILED_LOOK_S` (60 s) from the
    first look it refused while its inode and mtime stay the same, and not again until they change. So a file that
    never opens, a corrupt one, costs one look request its retries and each later one a single look (round 14, HB),
    while a lock keeps its whole 60 s of retries however often looks are asked for: a cap on the count of looks let
    a burst of requests spend it in a second (round 15, IA). One gone since stays unsure, as a store may have moved
    it. The record keeps only the files still refused."""
    now, window = time.monotonic(), sum(_FAILED_LOOK_S)
    seen, kept, out = space["unsure"], {}, []
    for p in refused:
        try:
            st = os.lstat(p)
        except OSError:
            out.append(p)
            continue
        from ..statkey import from_stat
        key = from_stat(st)
        was, since = seen.get(p, (key, now))
        since = since if was == key else now
        kept[p] = (key, since)
        if now - since < window:
            out.append(p)
    seen.clear()
    seen.update(kept)
    return out


def _looked(space: dict, sure: bool) -> None:
    """After a look: one that failed (``sure`` False) looks again after the next of :data:`_FAILED_LOOK_S`, until
    they run out, and one that finished starts that count again."""
    with _cv:
        space["failed"] = 0 if sure else space.get("failed", 0) + 1
        if 0 < space["failed"] <= len(_FAILED_LOOK_S):
            at = time.monotonic() + _FAILED_LOOK_S[space["failed"] - 1]
            space["next"] = at if space["next"] is None else min(space["next"], at)


def _watch_after(space, path: str, rep) -> None:
    """After a fetch (a look's or a read's) whose file went or stays waiting, keep looking for
    :data:`_WATCH_S` from now, when the fetch ended: a store may have moved the file into a stage
    that publishes a moment later."""
    from . import run_h5
    if space is None:
        return
    if isinstance(rep, dict) and not rep.get("gone") and not rep.get("deferred") \
            and not run_h5.full_pending(path):
        return
    with _cv:
        space["watch"] = time.monotonic() + _WATCH_S
        if space["next"] is None:
            space["next"] = time.monotonic() + _RELOOK_S
        _cv.notify_all()


def _config(maker):
    try:
        return maker() if maker is not None else None
    except Exception:                              # noqa: BLE001 - a serve going away
        return None


def _fetch(path: str, cfg):
    """Upgrade one file, then answer every read that waits for it: the reads that arrived while it
    ran included, because the file they wait for is now whole or has said why not."""
    from . import run_h5
    rep = None
    with contextlib.suppress(Exception):
        rep = run_h5.maybe_fetch_full(path, cfg)
    with _cv:
        _finish(path, rep)
    return rep


def _finish(path: str, rep) -> None:
    """Under ``_cv``: hand ``rep`` to the reads that wait for ``path``."""
    _key_jobs = _wanted.pop(os.path.realpath(path), None)
    for job in (_key_jobs[1] if _key_jobs else ()):
        job.report = rep
        job.done.set()


def offline_reason() -> Optional[str]:
    """Why a look, or a load that waits for a run's whole buffers (launch/inputs.py), may call no
    KernelBox now, or None."""
    from rsi_core import serve_mode
    try:
        if serve_mode.cpu_only():
            return "cpu-only serve"
        return _mcp.offline_reason()
    except Exception as e:                         # noqa: BLE001 - unknown means do not call
        return f"{type(e).__name__}: {e}"


def _newest_pending(cfg, refused: Optional[list] = None) -> list:
    """``(path, written time in s)`` of each waiting .h5 of each kernel's ``FETCH_RUNS`` newest runs
    (a pair's sides count as one run), newest first, leaving out a run in flight. Per kernel, as
    run_h5's rule keeps them: ranked over the workspace, a kept run of a quiet kernel was
    never fetched and lost its buffers when KernelBox's copy expired. The path of each
    of those .h5 that refused an open goes on ``refused``, and so does that of any .h5 whose
    written time could not be read, whatever its rank, when it still refuses an open or now opens,
    waits and has a time (round 12, FA; round 13, GA; round 14, HA)."""
    from .. import items
    from . import run_h5
    from .power_store import payload_kind
    from lineinfo_split.items import run_payloads, summaries
    data_dir, workdir = getattr(cfg, "data_dir", None), cfg.workdir
    found = []                                     # (run key, path, kernel)
    if data_dir:
        rows = summaries.payload_rows(data_dir, run_payloads.H5)
        rows.sort(key=lambda r: r[2] if isinstance(r[2], int) else 0, reverse=True)
        base = os.path.join(items.root(data_dir), run_payloads.KIND)
        for _iid, rid, _created, publication, file, kern in rows[:_LOOK_ROWS]:
            with contextlib.suppress(TypeError, items.ItemError):
                found.append((rid, run_payloads.file_path(
                    data_dir, {"id": _iid, "meta": {"file": file}},
                    directory=os.path.join(base, publication)), kern))
    flying = run_h5._in_flight(workdir)
    for kernel in run_h5._listdir(workdir):
        runs_dir = os.path.join(workdir, kernel, "runs")
        if os.path.islink(os.path.join(workdir, kernel)) or os.path.islink(runs_dir):
            continue
        for fn in run_h5._listdir(runs_dir):
            got = payload_kind(fn)
            path = os.path.join(runs_dir, fn)
            if got is None or got[1] != "h5" or got[0] in flying or os.path.islink(path):
                continue
            found.append((got[0], path, kernel))
    ranked, unread = {}, []
    for rid, path, kern in found:
        t, pair = run_h5._written(path)
        if not t:
            unread.append(path)                    # ranked as the oldest: refused an open, or an old copy
        r = ranked.setdefault((kern, pair or rid), [0.0, []])
        r[0] = max(r[0], t)
        r[1].append(path)
    per_kernel: dict = {}
    for (kern, _run), r in ranked.items():
        per_kernel.setdefault(kern, []).append(r)
    newest = sorted((r for rs in per_kernel.values()
                     for r in sorted(rs, key=lambda r: r[0], reverse=True)[:FETCH_RUNS]),
                    key=lambda r: r[0], reverse=True)
    waiting, checked = [], set()
    for t, paths in newest:
        for p in paths:
            checked.add(p)
            state = run_h5.full_pending_state(p)
            if state:
                waiting.append((p, t))
            elif state is None and refused is not None:
                refused.append(p)
    if refused is not None:
        # a newest run's .h5 that refused an open read as the oldest, below a kernel's FETCH_RUNS newest when it has
        # two more runs (Keep previous H5 on, a run a saved plan names, a pair's other side), so it was never checked
        # and its look counted as sure, which no failed look's retry then followed (round 12, FA). One that opens by
        # now and waits with a time, which the retry ranks, needs that retry as much (round 13, GA). One that opens
        # with no time, written before written_ns, stays off: it ranks as the oldest at every look, and would cost
        # every look request its retries (round 14, HA).
        for p in unread:
            if p not in checked:
                got = run_h5.full_pending_written(p)
                if got is None or (got[0] and got[1]):
                    refused.append(p)
    return waiting
