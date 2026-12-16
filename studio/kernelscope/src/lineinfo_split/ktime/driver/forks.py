"""Forked planning trials: speculative and parallel register-plan searches."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from ... import operation_budget as budget_clock
from .. import membound as membound_mod
from .. import plan as plan_mod
from ...inline_sass import regflow_edge as _rfe
from ..model import LOOP_IMMEDIATE, LOOP_LAST, KtimeError
from . import workflow
from .workflow import _explicit_jobs


# One forked planning child's own memory, well above the Llama decode megakernel's measured
# ~0.14 GiB per child at 8.4k rows.
PLAN_CHILD_BASE_BYTES = 256 << 20
PLAN_CHILD_ROW_BYTES = 32 << 10
PLAN_RESERVE_BYTES = 1 << 30


def _die_with_parent(parent: int) -> None:
    """A forked planning child dies with its parent (PR_SET_PDEATHSIG); a no-op without
    prctl."""
    try:
        import ctypes
        ctypes.CDLL(None).prctl(1, 9, 0, 0, 0)
    except Exception:  # noqa: BLE001 - not Linux
        pass
    if os.getppid() != parent:  # it died before the prctl
        os._exit(1)


def _plan_children_cap(rows: int) -> Optional[int]:
    """Planning children that fit the memory headroom, at least 1; None when unknown.

    The reserve is 1 GiB, not the container default of 8: under an 8 GB kg-memgate scope that
    left no room and turned the parallel trials off."""
    room = membound_mod.headroom_bytes(reserve_bytes=PLAN_RESERVE_BYTES)
    if room is None:
        return None
    one = PLAN_CHILD_BASE_BYTES + PLAN_CHILD_ROW_BYTES * max(0, int(rows))
    return max(1, int(room // one))


def _plan_jobs(tasks: int, row_points: int, rows: int = 0) -> int:
    """Forked planning children; ``KTIME_PLAN_JOBS=1`` plans in line. An explicit value is not
    capped by memory."""
    want = _explicit_jobs(os.environ.get("KTIME_PLAN_JOBS"))
    if want > 0:
        return min(want, max(1, tasks))
    # Below this work estimate forks usually cost more than the search; placement only.
    if row_points < 20_000:
        return 1
    jobs = max(1, min(tasks, workflow._default_plan_jobs(workflow._cpu_count())))
    cap = _plan_children_cap(rows)
    return jobs if cap is None else min(jobs, cap)


def _planner_refusal(exc: BaseException, function: str, loops: str,
                     declared: int, prefer_r: bool) -> KtimeError:
    """The coded refusal for a crashed planning trial (D13), with the traceback's last frames."""
    import traceback
    frames = traceback.format_exception(type(exc), exc, exc.__traceback__)
    code = ("ktime_loop_immediate_budget" if loops == LOOP_IMMEDIATE else "ktime_selection")
    order = "R-first" if prefer_r else "UR-first"
    err = f"{type(exc).__name__}: {exc}"
    fix = ("use loops='last' (the default) for this kernel and report "
           "the detail" if loops != LOOP_LAST else "report the detail")
    return KtimeError(code,
                      f"{function}: the register planner failed under loops={loops!r} (declared "
                      f"{declared}, {order} homes): {err}. Fix: {fix}",
                      {"function": function, "loops": loops, "declared": declared, "order": order,
                       "error": err, "traceback": frames[-6:]})


# THE SPECULATIVE TRIALS: a big search with at most SPECULATE_MAX trials plans them all at once
# in forked children, with and without the entry timer; the walk then reads their answers.
# KTIME_PLAN_SPECULATE=0 plans in line.
SPECULATE_MAX = 8
SPECULATE_MIN_WORK = 20_000  # rows x points under which a search plans in line
SPECULATE_ENV = "KTIME_PLAN_SPECULATE"
_SPEC_ET_WHY = "(speculative trial: the reader sets the reason)"


def _prewarm_before_fork(arch: str) -> None:
    """Load per-process solver tables before forking: a child could otherwise block forever on
    rsi_core's import lock held by another parent thread, and every child would reload them."""
    from .. import model as _model
    for fn in (lambda: plan_mod.stall_modules("predict_stall", "api", "silicon_rules",
                                              "verify_barriers", "analyze_deps", "sass_rw"),
               lambda: _rfe.stall_mods(), lambda: _model.paced_roots(arch),
               lambda: _model.depbar_floors(arch), lambda: _model.bar_release_floor(arch)):
        try:
            fn()
        except Exception:  # noqa: BLE001 - the child asks
            pass


class _SpecPool:
    """The speculative trials' children, read on demand.

    ``get(key)`` waits only for that key's child, bounded by the budget (None: plan in line), so
    an unused slow trial never spends the budget a finished plan needed. ``close`` kills and
    reaps every child."""

    def __init__(self):
        self.of_key: Dict[Any, int] = {}  # key -> its child's read fd
        self.pids: Dict[int, int] = {}  # read fd -> pid
        self.data: Dict[int, list] = {}
        self.results: Dict[Any, bytes] = {}
        self.sel = None

    def has(self, key) -> bool:
        return key in self.of_key or key in self.results

    def start(self, run, keys, jobs: int, *, speculative: bool = False) -> None:
        """Fork up to ``jobs`` children for ``keys``. ``speculative`` children plan trials the walk may
        throw away, so each asks the fork words in force right at its fork (fair forks); a refused or
        failed fork leaves its keys and the rest to be planned in line. Where no speculation can run
        (speculate.available: a child there could not drop what it inherited), it forks none."""
        from rsi_core import serve_mode, speculate
        if not keys or jobs < 1 or not speculate.available():
            return
        import pickle
        import selectors

        def run_slice(mine, f) -> None:
            # Each answer goes back as its own frame once planned (_take_frames), so the walk
            # never waits on a key this child plans after the one it asks for.
            for key in mine:
                try:
                    rec = run(key)
                except budget_clock.BudgetExpired:
                    break
                except BaseException:  # noqa: BLE001 - in line
                    continue
                try:
                    frame = pickle.dumps((key, pickle.dumps(rec, protocol=pickle.HIGHEST_PROTOCOL)),
                                         protocol=pickle.HIGHEST_PROTOCOL)
                except BaseException:  # noqa: BLE001 - in line
                    continue
                f.write(len(frame).to_bytes(8, "little") + frame)
                f.flush()

        self.sel = selectors.DefaultSelector()
        for i in range(min(jobs, len(keys))):
            mine = keys[i::jobs]
            if not mine:
                continue
            rfd, wfd = os.pipe()
            try:
                parent = os.getpid()
                with _rfe.TIER_LOCK:
                    pid = speculate.speculative_fork() if speculative else os.fork()
            except OSError:
                os.close(rfd)
                os.close(wfd)
                break  # the keys left: in line
            except BaseException:
                os.close(rfd)
                os.close(wfd)
                raise
            if pid is None:  # a fork word said no (fair forks): the keys left plan in line
                os.close(rfd)
                os.close(wfd)
                break
            if pid == 0:  # child
                try:
                    _die_with_parent(parent)
                    speculate.drop_inherited_fds((wfd,))    # its answer goes back through wfd alone
                    serve_mode.forked_child()               # or a served op's child memoizes nothing
                    with os.fdopen(wfd, "wb") as f:
                        try:
                            run_slice(mine, f)
                        except BaseException:  # noqa: BLE001 - parent computes the rest
                            pass
                finally:
                    os._exit(0)
            os.close(wfd)
            self.pids[rfd] = pid
            self.data[rfd] = bytearray()
            self.sel.register(rfd, selectors.EVENT_READ)
            for key in mine:
                self.of_key[key] = rfd

    def get(self, key) -> Optional[bytes]:
        """The pickled answer for ``key``, or None; raises BudgetExpired like an inline trial.
        Waits only until that answer's frame arrives, or its child ends without it."""
        if key in self.results:
            return self.results[key]
        rfd = self.of_key.get(key)
        if rfd is None:
            return None
        while (key not in self.results and rfd in self.pids and self.sel is not None
               and rfd in self.sel.get_map()):
            ready = self.sel.select(budget_clock.left())
            if not ready:
                budget_clock.left()  # expired: raises
            for k, _events in ready:
                chunk = os.read(k.fd, 1 << 20)
                if chunk:
                    self._take_frames(k.fd, chunk)
                    continue
                self.sel.unregister(k.fd)
                self.data[k.fd] = bytearray()  # a torn last frame: planned in line
                for kk in [x for x, fd in self.of_key.items() if fd == k.fd]:
                    del self.of_key[kk]
        self.of_key.pop(key, None)
        return self.results.get(key)

    def _take_frames(self, fd: int, chunk: bytes) -> None:
        """Keep each whole ``(key, answer)`` frame a child sent (8-byte length, then the
        pickle) for a key assigned to it; a part frame waits for the rest."""
        import pickle
        buf = self.data[fd]
        buf += chunk
        while len(buf) >= 8:
            n = int.from_bytes(buf[:8], "little")
            if len(buf) < 8 + n:
                break
            frame = bytes(buf[8:8 + n])
            del buf[:8 + n]
            try:
                kk, raw = pickle.loads(frame)
            except Exception:  # noqa: BLE001 - in line
                continue
            if self.of_key.get(kk) == fd and isinstance(raw, bytes):
                self.results[kk] = raw

    def close(self) -> None:
        import signal
        if self.sel is not None:
            self.sel.close()
            self.sel = None
        for rfd, pid in list(self.pids.items()):
            try:
                os.close(rfd)
            except OSError:
                pass
            try:
                os.kill(pid, signal.SIGKILL)  # a finished child is a no-op
            except ProcessLookupError:
                pass
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
        self.pids.clear()
        self.of_key.clear()


def _finished_trial(plan_under, finish, declared, prefer_r, regcount) -> dict:
    """A candidate's transport record; liveness is restored in the parent. Finish refusals stay
    on the candidate, which the search ranks before reading its refusal. The failures it noted
    (operation_budget.transient) ride along as ``transient``: a forked child's notes stay in its
    own memory, so the parent notes them again as it takes the record (planner._take)."""
    with budget_clock.noting_transient() as noted:
        rec = _trial_record(plan_under, finish, declared, prefer_r, regcount)
    if noted:
        rec["transient"] = list(noted)
    return rec


def _trial_record(plan_under, finish, declared, prefer_r, regcount) -> dict:
    try:
        cand = plan_under(False, prefer_r, declared_regcount=declared)
    except KtimeError as exc:
        return {"error": (exc.code, str(exc), exc.detail)}
    cand.update(prefer_r=prefer_r, grow=declared > regcount)
    try:
        finish(cand)
    except KtimeError as exc:
        cand["_finish_error"] = (exc.code, str(exc), exc.detail)
        for key in ("register_plan", "notes", "anchors"):
            cand.pop(key, None)
    cand["_prefinished"] = True
    cand.pop("lv", None)
    return {"candidate": cand}


def _trial_pool(plan_under, finish, analysis, tasks, regcount, *, row_points: int) -> _SpecPool:
    """Bounded trials started in forked children and read on demand (``_SpecPool.get``); an
    empty pool when the search is too small to fork, so every trial is planned in line."""
    pool = _SpecPool()
    # Fair forks don't gate this: its children plan trials the op needs, so they burn no extra CPU, and
    # a serve counts their number in the op's demand (workflow.cpu_demand).
    jobs = _plan_jobs(len(tasks), row_points, getattr(analysis, "n", 0))
    if len(tasks) < 4 or jobs < 2 or not hasattr(os, "fork"):
        return pool
    _prewarm_before_fork(getattr(analysis, "arch", None))
    try:
        pool.start(lambda key: _finished_trial(plan_under, finish, *key, regcount), tasks, jobs)
    except BaseException:
        pool.close()
        raise
    return pool


def _plan_trials_parallel(plan_under, finish, analysis, tasks, regcount, *,
                          row_points: int) -> dict:
    """Collect every bounded trial in forked children; missing answers are planned inline."""
    import pickle
    pool = _trial_pool(plan_under, finish, analysis, tasks, regcount, row_points=row_points)
    try:
        trials = {}
        for key in tasks:
            raw = pool.get(key)
            if raw is not None:
                trials[key] = pickle.loads(raw)
        return trials
    finally:
        pool.close()
