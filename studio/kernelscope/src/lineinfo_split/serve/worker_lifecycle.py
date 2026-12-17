"""The lane workers' life in the serve: the reap that retires idle ones (:func:`_reap_pass`) and the
retires it starts, the shared lanes' starts, and :class:`WorkerPoolMixin`, LiveServer's side of its
workers (spawn, warm, hold, retire, kill and the shutdown). serve/worker_pool.py re-exports every name
here.

Tests patch some of these names on serve/worker_pool.py, so the code here reads each name a test patches
(``_EDIT_WARM_WAIT_S``, ``_REAP_ASK_WAIT_S``, ``_SHUTDOWN_DETACHED_S``, ``_cancel_worker_journal``,
``_freeze_group``, ``_held_lane``, ``_kill_process_tree``, ``_max_workers``, ``_prewarm_profile``,
``_reap_pass``, ``_sweep_ptx_groups``, ``_worker_main``, ``ask_workers`` and the ``time`` module), and
``_cgroup_pressure_bytes``, which stays in worker_pool.py, through :func:`_wp` when it runs.
"""
from __future__ import annotations

import contextlib
import multiprocessing
import os
import signal
import socket
import sys
import threading
from typing import List, Optional, Tuple

from .. import box_level, product_cache
from ..names import twin_name
from . import phased
from . import sched_setting as _sched_setting
from . import textedit as _textedit
from . import person_cgroups as _person_cgroups
from . import zygote as _zygote
from .lanes import (GUEST_ARCH_LANES, GUEST_LANES, GUEST_SLOTS, _LANE_SASSDUMP, _PAGE_LANE_SUFFIX, _SHARED_LANES,
                    _LaneRun, _SpawnRefused, _fan_out, _is_live_run, _lane_artifact)
from .op_worker import HOLDS_BUILD, _PREWARM_FULL
from .validate import _sanitize_name
from .worker_memory import (
    _EDIT_WARM_POLL_S, _PHASE_B_BOUND_S, _WARM_WORKER_BYTES, _ask_fresh, _ask_together, _box_short_of_warm_room,
    _drain_last, _exact_sizes, _idle_keep_s, _lane_bytes, _lane_idle_reap_s, _lane_marker, _live_lanes,
    _live_phase_b, _owes_background_work, _person_used, _retire_why, _sample_workers, _unsure, _usable,
    _warm_note, _warm_refusal, _warm_slot, _worker_bytes_over_budget, _zygote_idle_s,
)
from .worker_sessions import _begin_hand_over, _cancel_left_at_shutdown, _log, _new_journal_path, _wait_stopped


def _wp():
    """serve/worker_pool.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import worker_pool
    return worker_pool


def _reap_pass(srv, keep: Optional[dict], incoming: int, shed: int = 0,
               first: bool = True) -> Tuple[list, list]:
    """One pass of _reap_idle_lanes, ``shed`` workers beyond the cap -> ``(asks, retiring)``: the workers it
    would have retired but for their word on their background work, which a fresh answer may change, and the
    threads still retiring the workers it took for the count alone (_retire_beside). Past the first such
    worker the ``first`` pass still lists every other such worker but chooses no count or byte victim, so the
    second, with all their answers, keeps the least recently used order rather than retiring a warmer worker
    in its place or leaving the need unmet."""
    # a zygote warm on an arch the serve has left goes first, decided under its own lock, which a sweep
    # holding _lanes_lock could not take (zygote._retire_arch_left)
    _zygote._retire_arch_left(srv)
    now = _wp().time.monotonic()
    sizes = _exact_sizes(srv)
    with srv._lanes_lock:
        if getattr(srv, "_closing", False):
            return [], []              # the shutdown retires every worker
        live = _live_lanes(srv._lanes)
        # least recently used by a person first (_person_used); of lanes no person has used, the one whose
        # last op ended first
        idle = sorted(
            (ln for ln in live
             if ln is not keep and ln.get("busy") is None
             and not ln["lock"].locked()),
            key=lambda ln: (_person_used(ln), ln.get("last", 0.0)))
        victims, ask = [], []
        # the shared lanes are not per-kernel workers: the count cap ignores them
        over = (sum(1 for ln in live if ln["key"] not in _SHARED_LANES)
                + int(incoming) - _wp()._max_workers())
        over = max(over, 0) + shed          # the box's memory asks for these beyond the cap (shed_warm)
        # The serve may pass its budget by the bytes of the worker it holds (_held_lane) and by nothing else, so
        # everything below, the zygote first, is judged as if that worker were not there.
        zygote_rss = _zygote.rss_bytes(srv)
        zygote_pid = _zygote.pid_of(srv)
        before = _worker_bytes_over_budget(live, zygote_rss, sizes=sizes, zygote_pid=zygote_pid)
        held = _wp()._held_lane(srv, idle, now, over, shed, sizes) if before > 0 else None
        held_bytes = _lane_bytes(held, sizes) if held is not None else 0
        # The zygote retires once unused for its own idle time (longer than a worker's), and
        # the next spawn starts another. Over the byte budget it goes after a worker's idle
        # time, and first, so the workers below are judged without its memory.
        zygote_idle_s = _lane_idle_reap_s() if before - held_bytes > 0 else _zygote_idle_s()
        retired = _zygote.take_idle(srv, zygote_idle_s)
        # bytes too: eight warm workers that served real artifacts are 16-20 GB, and the
        # zygote's warm 1.3 GB counts with them
        # a retired zygote still counts in the cgroup until stop_taken below
        # a zygote retired here no longer counts as a worker's bytes, its PSS included
        parts: dict = {}
        remaining_rss = _zygote.rss_bytes(srv)
        excess = _worker_bytes_over_budget(live, remaining_rss,
                                           freed=max(0, zygote_rss - remaining_rss),
                                           sizes=sizes,
                                           zygote_pid=_zygote.pid_of(srv), parts=parts) - held_bytes
        waiting = False      # the first pass has asked an older count or byte victim: younger ones wait
        for ln in idle:
            if ln is held:
                continue
            idle_s = now - ln.get("last", now)
            # a serve that keeps the guest lanes warm renews their workers by age instead (tend_guest_lanes)
            stale = (idle_s > _idle_keep_s(srv)
                     and not (ln["key"] in GUEST_LANES and getattr(srv, "guest_lanes_warm", False)))
            shared = ln["key"] in _SHARED_LANES
            if (over <= 0 or shared) and excess <= 0 and not stale:
                continue
            if ln["key"] in GUEST_LANES and not stale and _lane_bytes(ln, sizes) <= 0:
                continue                       # a guest worker that holds nothing yet frees nothing the budget counts
            if srv._parks_build(ln):
                # its early run may take a hold before the build ends, after any answer so far
                (ln.get("worker") or {})["background"] = None
                continue
            if _owes_background_work(ln, now):
                if (ln.get("worker") or {}).get("ctl") is not None:
                    ask.append(ln["worker"])     # its word may be old, or its work done since
                    waiting = waiting or first
                continue
            if waiting and not stale:
                continue             # judged in the second pass, once the older ones have answered
            capped = over > 0 and not shared
            # one retired for the count alone, to make room for a worker about to start, may exit beside
            # that start (_take_for_beside); one retired for memory (its bytes, a shed) or for its idle
            # time is gone before it
            beside = capped and incoming > 0 and shed == 0 and excess <= 0 and not stale
            victims.append((ln, _retire_why(capped, excess, stale, idle_s, ln, sizes, parts), beside))
            if not shared:
                over -= 1
            excess -= _lane_bytes(ln, sizes)
    _zygote.stop_taken(retired, zygote_idle_s, srv)
    return ask, _retire_victims(srv, victims)


def _claim_victim(srv, ln: dict) -> bool:
    """Take the lane of a worker the reap chose, for its retire: the lane's lock, and its ``retiring`` mark,
    so a request blocked on the lane is not told it waits for a finishing op's tail -> False, holding
    nothing, when the lane went active since, or its worker has started background work, or a phase-A build
    has parked meanwhile."""
    if not ln["lock"].acquire(blocking=False):
        return False
    try:
        with srv._lanes_lock:
            # an op that ran since selection may have started background work
            taken = ln.get("busy") is not None or _owes_background_work(ln, _wp().time.monotonic())
        taken = taken or srv._parks_build(ln)
    except BaseException:
        ln["lock"].release()
        raise
    if taken:
        ln["lock"].release()
        return False
    ln["retiring"] = True
    return True


def _retire_victims(srv, victims: list) -> list:
    """Retire the reap's victims, ``(lane, why, beside)`` each, in order. One marked ``beside`` may leave
    its lane here and end its exit on a thread (_take_for_beside, _retire_beside) -> those threads."""
    threads = []
    for ln, why, beside in victims:
        if not _claim_victim(srv, ln):
            continue
        handed = False
        try:
            w = _take_for_beside(srv, ln) if beside else None
            if w is not None:
                handed = True            # _retire_beside lets the lane go, on its thread or in line
                threads += _retire_beside(srv, ln, why, w)
            else:
                srv._discard_lane_worker(ln, kill=False, reason=why)
        finally:
            if not handed:
                ln["retiring"] = False
                ln["lock"].release()
    return threads


def _take_for_beside(srv, ln: dict) -> Optional[dict]:
    """Take a count victim off its claimed lane, to end its exit beside the reap's caller -> its worker, or
    None when another still does so, serve-wide (or the lane has lost its worker): it retires in line then.
    A worker off its lane is seen by neither the count nor the byte budget (_live_lanes), so one at a time
    keeps the count's overshoot to the one worker _max_workers allows, and the budget misses only its bytes.
    Off its lane its slot is free and no op can reach it; marked retiring in the same hold, it is waited for
    by the shutdown (_discard_worker) and asked by no sample."""
    with srv._lanes_lock:
        w = ln.get("worker")
        if w is None or getattr(srv, "_beside_retire", None) is not None:
            return None
        ln["worker"] = None
        w["retiring"] = True
        srv._beside_retire = w
        return w


def _retire_beside(srv, ln: dict, why: str, w: dict) -> list:
    """Retire ``w``, which _take_for_beside took off ``ln``, on a thread beside the reap's caller -> ``[that
    thread]``, or [] when no thread could start and it retired in line. A spawn past the count cap waited
    for its victim's orderly exit (its item store flush, WAL checkpoint and exit hooks): 841-959 ms of
    timings.host.dispatch_ms on each rebuild of "Rebuild all" (a picker button since removed) over 20
    kernels, a memo hit whose worker time was 0.1 s. The lane stays locked and marked ``retiring`` until the retire is over, so a request for it
    waits as for a retire in line; the retire then frees the serve's one place beside a caller and lets the
    lane go (a plain Lock, which any thread may release)."""
    def run():
        try:
            srv._discard_lane_worker(ln, kill=False, reason=why, worker=w)
        except Exception as exc:  # noqa: BLE001 -- nobody waits for it; a failed retire keeps its worker
            _log(f"[serve] lane {ln.get('key')}: the retire of its idle worker failed: "
                 f"{type(exc).__name__}: {exc}")
        finally:
            with srv._lanes_lock:
                srv._beside_retire = None
            ln["retiring"] = False
            ln["lock"].release()

    try:
        t = threading.Thread(target=run, daemon=True, name="kscope-count-retire")
        t.start()
    except Exception:  # noqa: BLE001 -- no thread to be had (a pids limit, no memory): retire in line
        run()
        return []
    return [t]


def _spawn_lane_worker(srv, key: str, what: str, wait_s: float = 0.0, room: bool = False) -> None:
    """Start lane ``key``'s worker under that lane's lock (waiting at most ``wait_s`` for it; an op
    holding it spawns the worker itself), and say so as ``what``. ``room``: only while a warm-up may
    load one (_warm_room), for a lane that counts against the worker cap and budget.  Best effort."""
    lane = srv.lane_by_key(key)
    if not lane["lock"].acquire(timeout=wait_s) if wait_s > 0 \
            else not lane["lock"].acquire(blocking=False):
        return
    try:
        with srv._lanes_lock:
            w = lane.get("worker")
            warm = w is not None and w["proc"].is_alive()
        why = srv._warm_room(lane) if room and not warm else None
        if why is not None:
            print(f"[serve] {what} not started: {why}", flush=True)
        elif not warm:
            srv._ensure_worker(lane)
            print(f"[serve] {what} started", flush=True)
    except Exception:
        pass
    finally:
        lane["lock"].release()


def _spawn_sassdump_worker(srv, wait_s: float = 0.0) -> None:
    """Start the shared dump lane's worker (_spawn_lane_worker)."""
    _spawn_lane_worker(srv, _LANE_SASSDUMP, "shared SASS dump lane", wait_s)


class WorkerPoolMixin:
    """LiveServer's lane workers."""

    def kick_edit_warm(self, name, actor: str = "unknown", from_loopback: bool = False,
                       inline_sass: bool = False, person: bool = False) -> bool:
        """After the shared dump lane served ``name``'s dump (the editor opened), warm the
        artifact's own lane for the check and apply that come next, in the background and
        once per worker and scheduling preset (the serve setting's, which the warm loads).
        ``person``: a person opened the editor (DispatchRequest.person_op), which counts as their use of the
        kernel's lane (_person_used) and as its last use (``last``), though the warm-up is the serve's own op
       .
        ``inline_sass``: a restart's warm-up of the kernel's first inline-SASS patch instead
        (textedit._op_sass_edit_warm), which loads nothing past the count cap, the memory budget
        or the box's free memory (_warm_room). True when a kick started."""
        if not self.allow_run or not isinstance(name, str) or not name:
            return False
        if self._edit_warm_closing():
            return False
        nm = _sanitize_name(name)
        if not nm:
            return False
        lane = self.lane_by_key("artifact:" + nm)
        if person:
            # both clocks, so the lane the person opened never goes stale under their newer use, which would end the
            # hold of the one they used before
            with self._lanes_lock:
                lane["person_last"] = lane["last"] = _wp().time.monotonic()
        if box_level.holds_optional(box_level.current()):
            # a busy box starts no work ahead of need: the check and apply load what they need themselves
            if inline_sass:
                _warm_note("skipped", name=nm, why=f"the machine is {box_level.current()}")
            return False
        # a changed setting asks a warm worker again, for its new preset's engine
        preset = _sched_setting.warm_preset(getattr(self, "data_dir", None))
        room = self._warm_room(lane) if inline_sass else None
        if room is not None:
            _warm_note("skipped", name=nm, why=f"no room: {room}")
            return False
        slot = _warm_slot(inline_sass)
        with self._lanes_lock:
            w = lane.get("worker")
            pid = (w["proc"].pid if w is not None and w["proc"].is_alive() else None)
            done = lane.get(slot)
            if done == "pending" or (done is not None and done == (pid, preset)):
                return False
            lane[slot] = "pending"
        try:
            # said before the thread starts, so none of the thread's own notes comes first in the receipt;
            # inside the try, so a note that raises frees the slot rather than leaving it pending for good
            if inline_sass:
                _warm_note("kicked", name=nm)
            threading.Thread(target=self._edit_warm_run,
                             args=(lane, nm, actor, from_loopback, preset, inline_sass),
                             daemon=True, name="edit-warm").start()
        except Exception as e:
            with self._lanes_lock:
                lane[slot] = None
            if inline_sass:
                _warm_note("skipped", name=nm, why=f"the kick failed: {type(e).__name__}")
            return False
        return True

    def _edit_warm_closing(self) -> bool:
        stop = getattr(self, "_idle_stop", None)
        return bool(stop is not None and stop.is_set())

    def _edit_warm_take(self, lane: dict, families) -> bool:
        """Try the gate, family, lane and capacity without waiting or retaining a partial take."""
        from ..items import family
        with self._lanes_lock:
            if lane["lock"].locked() or lane.get("busy") is not None:
                return False
        if not self.op_lock.acquire_read(timeout=0):
            return False
        try:
            families.enter_context(family.hold(self.data_dir, [_lane_artifact(lane['key'])],
                                               what='the edit warm-up', blocking=False))
        except family.ItemError:
            self.op_lock.release_read()
            return False
        if not lane["lock"].acquire(blocking=False):
            families.close()
            self.op_lock.release_read()
            return False
        if not self._active_ops.acquire(blocking=False):
            lane["lock"].release()
            families.close()
            self.op_lock.release_read()
            return False
        return True

    def _warm_room(self, lane: dict) -> Optional[str]:
        """Why a warm-up may not load ``lane``'s worker now, or None. A new worker must fit under the
        count cap. The worker, new or already up, must fit under the memory budget, and leave the
        cgroup its free share, once it holds what a warm-up loads, or the next reap would retire
        another kernel's warm worker to make room. The budget is judged without the worker a person used
        most recently, while _held_lane would still hold it with this warm-up's bytes in, as the reap after
        the warm-up judges it. And the box must have two such workers' worth of memory free
        (rsi_core.speculate.mem_available, which reads 0 when it cannot tell)."""
        if _box_short_of_warm_room():
            return "the box's free memory"
        sizes = _exact_sizes(self)
        with self._lanes_lock:
            w = lane.get("worker")
            alive = w is not None and w["proc"].is_alive()
            live = _live_lanes(self._lanes)
            # a worker another op is starting counts too: it is not installed yet, so no reap sees it
            starting = sum(1 for ln in self._lanes.values() if ln is not lane and ln.get("spawning")
                           and ln["key"] not in _SHARED_LANES)
            count = (sum(1 for ln in live if ln["key"] not in _SHARED_LANES) + starting
                     + (0 if alive else 1))
            if not alive and count > _wp()._max_workers():
                return "the worker count cap"
            # what the warm-up adds: a new worker's whole size, or what an up one still lacks of it. A
            # private worker's peak RSS starts at its template's, so it says nothing of what that worker
            # lacks, and it reserves the whole size
            loaded = _lane_bytes(lane, sizes) if alive and not w.get("private") else 0
            grows = max(0, _WARM_WORKER_BYTES - loaded)
            # The reap after the warm-up judges the budget without the worker it holds (_held_lane), this lane's
            # own once its warm-up ends included, so this rule does too.
            after = [ln for ln in live if ln is lane or (ln.get("busy") is None and not ln["lock"].locked())]
            kept = _wp()._held_lane(self, after, _wp().time.monotonic(), max(0, count - _wp()._max_workers()), 0, sizes, grows, lane)
            spared = 0 if kept is None else _lane_bytes(kept, sizes) + (grows if kept is lane else 0)
            if _worker_bytes_over_budget(live, _zygote.rss_bytes(self), sizes=sizes,
                                         zygote_pid=_zygote.pid_of(self), pending=grows) - spared > 0:
                return "the worker memory budget"
        if _wp()._cgroup_pressure_bytes(grows) > 0:
            return "the cgroup's free memory"
        if _person_cgroups.people_short(grows):
            return "the people's shared memory"
        return None

    def _edit_warm_run(self, lane: dict, nm: str, actor: str, from_loopback: bool,
                       preset: Optional[str] = None, inline_sass: bool = False) -> None:
        """kick_edit_warm's thread: poll, holding nothing (a waiting share of the gate
        would stall the idle warm-up, a waiting lane hold would queue the kernel's own ops),
        then run one internal op on the lane's worker as a run like any other.  The lane
        remembers the worker and the ``preset`` it warmed, in the editor's slot or, for
        ``inline_sass``, the restart warm-up's (_warm_slot)."""
        warmed = None
        taken = False
        families = contextlib.ExitStack()
        try:
            deadline = _wp().time.monotonic() + _wp()._EDIT_WARM_WAIT_S
            while True:
                if self._edit_warm_closing():
                    return
                try:
                    # an outstanding phase B gates every edit op: nothing to warm for
                    if phased.read_pending(self.lane_workdir(lane), nm) is not None:
                        if inline_sass:
                            _warm_note("skipped", name=nm, why="a phased build is pending")
                        return
                except Exception:
                    pass
                if self._edit_warm_take(lane, families):
                    taken = True
                    break
                if _wp().time.monotonic() >= deadline:
                    if inline_sass:
                        _warm_note("skipped", name=nm,
                                   why=f"the lane was busy for {_wp()._EDIT_WARM_WAIT_S:.0f} s")
                    return
                _wp().time.sleep(_EDIT_WARM_POLL_S)
            from .. import items
            if self._edit_warm_closing() or not items.heads.alive(self.data_dir, nm):
                return
            # asked again now: another kernel's worker may have started while this one waited
            room = self._warm_room(lane) if inline_sass else None
            if room is not None:
                _warm_note("skipped", name=nm, why=f"no room: {room}")
                return
            run = self._run_register([lane], "sass_edit_warm", nm, actor, lane)
            run.restart_warm_up = inline_sass
            try:
                code, payload = self._run_op(
                    "sass_edit_warm", _textedit._op_sass_edit_warm,
                    {"name": nm, **({"inline_sass": True} if inline_sass else {})}, lane, actor=actor,
                    from_loopback=from_loopback, run=run)
            finally:
                self._run_end(run)
            with self._lanes_lock:
                w = lane.get("worker")
                pid = (w["proc"].pid if w is not None and w["proc"].is_alive() else None)
            # an inline-SASS kick that scheduled nothing warmed nothing, so it may come again
            if (isinstance(payload, dict) and payload.get("ok") and pid is not None
                    and (not inline_sass or payload.get("inline_sass") is True)):
                warmed = (pid, preset)
                if inline_sass:
                    _warm_note("started", name=nm)
            elif inline_sass:
                p = payload if isinstance(payload, dict) else {}
                _warm_note("skipped", name=nm, why="the warm op started nothing",
                           code=p.get("code") or (None if p.get("ok") else str(code)))
        except Exception as e:
            if inline_sass:
                _warm_note("skipped", name=nm, why=f"the kick failed: {type(e).__name__}")
        finally:
            if taken:
                self._active_ops.release()
                lane["lock"].release()
                families.close()
                self.op_lock.release_read()
            with self._lanes_lock:
                lane[_warm_slot(inline_sass)] = warmed

    @property
    def _op_worker(self):
        """Back-compat probe (tests): some live worker record, or None."""
        with self._lanes_lock:
            for lane in self._lanes.values():
                w = lane.get("worker")
                if w is not None and w["proc"].is_alive():
                    return w
        return None

    def shed_warm(self, n: int = 1) -> int:
        """The front's ask to give up ``n`` idle warm workers for the box's memory (people.py:_shed_warm) ->
        how many idle workers this serve has, at once. When it has any, a reap that counts ``n`` workers over
        the cap runs in a thread of its own, so the least recently used go first and a worker that still owes
        its person background work stays (_owes_background_work)."""
        if not isinstance(n, int) or isinstance(n, bool) or not 0 < n <= 8:
            return 0
        with self._lanes_lock:
            # not one that holds a parked build, which the reap keeps; one that last said it runs work for its
            # person counts, since the reap asks it again and its work may be done
            idle = sum(1 for ln in _live_lanes(self._lanes)
                       if ln.get("busy") is None and not ln["lock"].locked() and ln["key"] not in _SHARED_LANES
                       and not self._parks_build(ln))
        if idle:
            threading.Thread(target=self._reap_idle_lanes, kwargs={"keep": None, "incoming": 0, "shed": n},
                             daemon=True, name="shed-warm").start()
        return idle

    def _reap_idle_lanes(self, keep: Optional[dict], incoming: int = 1, shed: int = 0) -> list:
        """Retire surplus, over-budget or stale idle workers, the least recently used by a person first
        (_person_used); never the lane in hand, a busy lane, or one whose worker may still hold a parked phase-B
        build (_parks_build) or still owes its person background work (_owes_background_work), and not for the
        byte budget the worker it holds past it (_held_lane).  ``incoming`` is how many workers the caller is
        about to add, and ``shed`` how many more the box's memory asks it to give up (shed_warm).

        A worker the reap would retire but for its word on its background work (an answer older than its
        last op, or one that said work was out) is asked, and the reap judges again once with the answers.
        Only those are waited on, so a reap that would retire nobody, as a person's spawn on a box with
        room, waits for no answer (else a busy or booting worker would hold a spawn for the whole
        wait).

        A worker retired for the count alone, to make room for the ``incoming`` ones, is off its lane when
        this returns and, unless another still does so serve-wide (_take_for_beside), ends its orderly exit
        beside the caller (_retire_beside) -> the threads running those exits, which a caller need not wait
        for: the shutdown waits for the retires they run."""
        ask, retiring = _wp()._reap_pass(self, keep, incoming, shed=shed)
        if ask:
            _ask_together(ask, _wp()._REAP_ASK_WAIT_S)
            retiring += _wp()._reap_pass(self, keep, incoming, shed=shed, first=False)[1]
        # every worker's waiting answers, and a new ask where none is out, for the next reap's sizes and
        # words; never waited on here
        _sample_workers(self)
        return retiring

    def background_owed(self) -> int:
        """How many of this serve's workers may still run work for their person past their last op's reply
        (serve/background_work.py), which a stop of the serve would cut off as the idle reap never does.
        A worker whose word is older than its last op, or said work was out, is asked again first, as the reap
        asks one it would retire (_ask_together); one that does not answer in time counts."""
        with self._lanes_lock:
            lanes = _live_lanes(self._lanes)
            now = _wp().time.monotonic()
            ask = [ln["worker"] for ln in lanes
                   if _owes_background_work(ln, now) and (ln.get("worker") or {}).get("ctl") is not None]
        if ask:
            _ask_together(ask, _wp()._REAP_ASK_WAIT_S)
        with self._lanes_lock:
            now = _wp().time.monotonic()
            return sum(_owes_background_work(ln, now) for ln in lanes)

    def note_phase_b(self, worker: Optional[dict], body: dict, payload: dict, collected: bool) -> None:
        """Keep this serve's own record of each phased build its page has not collected, from what its
        worker ops answer. A build's reply that carries an ``upgrade_token`` starts one (dispatch's tail), keyed
        by that token, with ``worker``, the worker that answered, the monotonic time and the kernel the reply
        names (parked_kernel). A collect's answer (``collected``), a Verify's or one an op runs first, is noted
        as ``worker``, the worker that ran the collect, gives it, before a cancel may answer for it
        (op_runner._run_op). That worker says on it whether it still holds the build parked once the collect
        has ended (op_worker.HOLDS_BUILD), and on such an answer the record follows the word of the worker that
        parked the build: it ends when that worker says it holds the build no more, whatever else the answer
        says, a cancelled collect's ``upgrade_pending`` included, and stays through a refusal before the take,
        such as a bad request or a project collect that named another target of the same
        worker. A collect that found its build's side build busy put the build back with a fresh lifetime
        (``build_busy``, phased.repark), so its record starts again from then, and so lasts as long as that
        worker may still give the build to a collect (_PHASE_B_BOUND_S). Another worker's word, and an answer
        no worker gave (a cancel before the collect was sent), leave the record as it was, as the build lives
        only in the worker that parked it. A build its worker closes with no collect, as a newer build of its
        kernel, the worker's reap of old builds or its cap on parked builds closes it (phased.py), stays in the
        record until that worker ends or the bound passes, as no answer says so.
        parked_builds counts them."""
        book = self.__dict__.setdefault("_phase_b_book", {})
        proc = (worker or {}).get("proc")
        with self._lanes_lock:
            if collected:
                token = body.get("upgrade_token") if isinstance(body.get("upgrade_token"), str) else None
                kept, holds = book.get(token), payload.get(HOLDS_BUILD)
                if kept is None or kept[0] is not proc or holds is None:
                    return
                if not holds:
                    del book[token]
                elif payload.get("stage") == "build_busy":
                    book[token] = (proc, _wp().time.monotonic(), kept[2])
                return
            token = payload.get("upgrade_token")
            if isinstance(token, str) and token and proc is not None:
                from ..items import family
                now = _wp().time.monotonic()
                # only a personal backend's "running" reply calls parked_builds, so lapsed records also
                # go here, which keeps the record bounded in every serve mode
                for old in [t for t, (_proc, started, _kernel) in book.items() if now - started > _PHASE_B_BOUND_S]:
                    del book[old]
                name = payload.get("name")
                book[token] = (proc, now, name if family.kernel_ok(name) else None)

    def parked_builds(self) -> int:
        """How many phased builds this serve's page has not collected (note_phase_b), each while its worker
        lives and for at most _PHASE_B_BOUND_S from its start, for a personal backend's "running" reply, so
        the front's idle stops never lose a proof (upgrade_lost). It reads only this process's own record,
        never a file in the person's tree, and asks no worker, so it answers at once however many lanes."""
        with self._lanes_lock:
            return len(_live_phase_b(self.__dict__.get("_phase_b_book", {})))

    def holds_parked(self, token) -> bool:
        """Whether this serve's own record holds the phased build parked under ``token``, as parked_builds counts
        it: while its worker lives, and for at most _PHASE_B_BOUND_S from its start. A person's serve asks it of an
        op that would collect that build's proof, before it answers pending or begins a stream
        (dispatch.proof_unadmitted). Like parked_builds it reads no file and asks no worker."""
        with self._lanes_lock:
            return isinstance(token, str) and token in _live_phase_b(self.__dict__.get("_phase_b_book", {}))

    def parked_kernel(self, token) -> Optional[str]:
        """The kernel of the phased build this serve's own record holds parked under ``token``, as the build's reply
        named it when it was recorded (note_phase_b), while holds_parked would say it holds that build, else None. A
        person's serve names it to its front in PARKED_BUILD_HEADER (handler.end_headers), so the header names the
        token's own build, whatever kernel the request that sent the token named."""
        with self._lanes_lock:
            kept = _live_phase_b(self.__dict__.get("_phase_b_book", {})).get(token) if isinstance(token, str) else None
            return None if kept is None else kept[2]

    def _lane_pin(self, lane: dict, known: Optional[tuple] = None, read=()) -> Optional[tuple]:
        """A worker's stamp: ``(the stored pin of the lane kernel's reference, the other kernels
        its operations may have read)``, or None for a lane about no one kernel. The spawn stamps
        a worker with the kernels holding the version its pin names, and op_runner, after each
        operation, adds those of the pin then and the other kernels the operation named
        (``read``, such as an explicit ``ref``), to ``known``, the stamp so far. A stamp only
        grows, so kernel_delete.py's _stop_workers stops every worker that may keep memos of the
        deleted family, even after its pin moved on. The kernel's own versions and its
        twin's are its own data and name no other kernel. While the stored pin has not moved and
        the operation named no new kernel, ``known`` comes back as it is after one head read."""
        kernel = _lane_artifact(lane.get("key") or "")
        if not kernel or not getattr(self, "data_dir", None):
            return None
        from .. import versions
        from .op_kernels import _alias_owner
        try:
            stored = versions.alias_version_id(self.data_dir, "ref:" + kernel)
        except Exception:           # noqa: BLE001 -- an unreadable head matches no stamp
            stored = object()
        had = known[1] if known is not None else ()
        pinned = (_alias_owner(self.data_dir, "ref:" + kernel)
                  if known is None or known[0] != stored else ())
        new = {k for k in (*pinned, *read) if k not in (kernel, twin_name(kernel))} - set(had)
        if known is not None and known[0] == stored and not new:
            return known
        return stored, tuple(sorted(set(had) | new))

    def _parks_build(self, ln: dict) -> bool:
        """Whether the lane's worker may still hold a parked phase-B build (a side lane never does): its
        kernel's pending marker is on disk and under the parked build's lifetime old (phased.pending_is_young).
        Past that lifetime the worker closes the build as its next op starts (phased.reap_expired), so the
        idle reap judges the worker as any idle one, and the marker still gates the kernel's ops."""
        return _lane_marker(self, ln, phased.pending_is_young)

    def _has_pending_marker(self, ln: dict) -> bool:
        """Whether the lane's kernel has a pending build marker on disk, however old; always False for a side
        lane, which never parks a build. The zygote's quiet check and a big read's choice of where to run read
        this, as they always did, so the parked build's lifetime changes only what the idle reap keeps
        (_parks_build)."""
        return _lane_marker(self, ln, lambda workdir, nm: phased.read_pending(workdir, nm) is not None)

    # when an op's worker spawn first asked for the zygote it did not start (_ensure_worker), or None, and how old
    # an ask may grow while requests, runs, taken lanes, parked builds or warming or busy workers keep the serve
    # busy (pending GPU runs and MCP calls count for their whole length)
    _zygote_asked = None
    _ZYGOTE_ASK_WAIT_S = 300.0
    # the one worker whose count retire still ends beside a reap's caller (_take_for_beside), or None;
    # guarded by _lanes_lock
    _beside_retire = None

    def _start_zygote_when_quiet(self) -> None:
        """Start the zygote a full lane's op spawn asked for, at a turn of the maintenance loop (server.py:
        _idle_capture_loop, about every 10 s) once nothing would load beside it (_quiet_for_zygote), or at any
        turn once the ask is _ZYGOTE_ASK_WAIT_S old, but never while a release drains the serve, which ends it.
        Started with the op, it warmed beside the op's spawned worker and the serve held the engine twice
       . Only a started zygote ends the ask, so a start that raises, one under way on another thread,
        or a quiet check that raises, is asked again at the next turn, and the maintenance loop that calls
        this goes on. A zygote another path started (a spawn with no run, a person's lane, an op's workflow
        helpers) ends it at once, with no quiet check to ask the workers for, even if that zygote fails later:
        once the idle sweep detaches a failed one (zygote.take_idle), the next full lane's spawn asks again."""
        from . import drain
        asked = self._zygote_asked
        if asked is None:
            return
        try:
            if _zygote.started(self) is not None:
                self._zygote_asked = None
                return
            if _wp().time.monotonic() - asked < self._ZYGOTE_ASK_WAIT_S and not self._quiet_for_zygote():
                return
            if drain.draining(getattr(self, "workdir", None)):     # read last: a drain may begin while workers answer
                return
            if _zygote.zygote_for(self) is not None:    # None: off, closing, or another thread's start under way
                self._zygote_asked = None
        except Exception as exc:                # noqa: BLE001 - asked again at the next turn
            print(f"[serve] the worker zygote did not start: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)

    def _replace_partial_zygote(self) -> None:
        """At a turn of the maintenance loop: start, once the serve is quiet, the successor of a zygote that loaded
        one arch alone, and fork from it once it is ready (zygote.replace_partial). Never raises: asked again at
        the next turn."""
        try:
            _zygote.replace_partial(self, self._quiet_for_zygote, self._room_for_successor, self._idle_since_op)
        except Exception as exc:                # noqa: BLE001 - asked again at the next turn
            print(f"[serve] the worker zygote's successor: {type(exc).__name__}: {exc}", file=sys.stderr,
                  flush=True)

    def _room_for_successor(self, extra: int) -> bool:
        """Whether a warm parent of ``extra`` bytes more fits: the box keeps two warm workers' worth free once it
        is in (_box_short_of_warm_room), the cgroup keeps its free share once it is in (_cgroup_pressure_bytes,
        asked with ``extra`` as a warm-up's admission asks with its growth), and the workers, the parents and it
        stay under the worker budget (_worker_bytes_over_budget, which judges parents by PSS past the budget)."""
        if _box_short_of_warm_room(extra) or _wp()._cgroup_pressure_bytes(extra) > 0:
            return False
        sizes = _exact_sizes(self)
        with self._lanes_lock:
            live = _live_lanes(self._lanes)
            return _worker_bytes_over_budget(live, _zygote.rss_bytes(self), sizes=sizes,
                                             zygote_pid=_zygote.pid_of(self), pending=extra) <= 0

    def _idle_since_op(self) -> float:
        """Seconds since the last op of any lane ended: 0 while a dispatch or an op runs, infinite before the first
        op ends (zygote.replace_partial)."""
        with self._lanes_lock:
            if self._dispatching.n or any(ln["lock"].locked() for ln in self._lanes.values()):
                return 0.0
            last = max((ln.get("last") or 0.0 for ln in self._lanes.values()), default=0.0)
        return _wp().time.monotonic() - last if last else float("inf")

    def _quiet_for_zygote(self) -> bool:
        """Whether, at this check's last look under the lock and at the build markers read just after it, nothing
        that would load beside a zygote started now had begun:
        - no request in flight;
        - no registered run, which covers the editor warm-up, whose op runs from a thread no request counts
          (item 1), and no lane taken, since that warm-up takes its lane before it registers its run;
        - each live worker's newest answer, asked for after its lane's last op, says it runs no warm-up and no
          background work (item 6), and its lane has no pending build marker on disk, however old
          (_has_pending_marker), since a parked build's phase B compiles and proves after the op's reply
          (phased.py). A marker that outlives its build holds a young ask back until _ZYGOTE_ASK_WAIT_S.
        The workers are asked here first, and a worker whose answer does not come within ask_workers' wait may
        still be warming. The requests, runs and lanes are read again after that wait, under the lock the
        lanes' workers change under, since one may have begun in it."""
        with self._lanes_lock:
            if self._dispatching.n or self._live_runs_locked():
                return False
        _wp().ask_workers(self)
        with self._lanes_lock:
            if self._dispatching.n or self._live_runs_locked():
                return False
            if any(ln["lock"].locked() for ln in self._lanes.values()):
                return False
            live = _live_lanes(self._lanes)
            for lane in live:
                seen = lane["worker"].get("background")
                if _unsure(lane) or (seen is not None and (seen.held or seen.warming)):
                    return False
        # read outside the lock: it reads a file, and it reads only the lane's key
        return not any(self._has_pending_marker(lane) for lane in live)

    def _ensure_worker(self, lane: dict, run: Optional["_LaneRun"] = None) -> dict:
        """The lane's warm worker, spawned lazily and replaced after a timeout, crash,
        cancel or KERNELSCOPE_OP_FRESH.  Called only by the lane-lock holder.

        A spawn is tracked: ``lane["spawning"]`` is set under _lanes_lock before the
        process starts and cleared, with its ``done`` set, on every way out.  It is refused
        (_SpawnRefused) once the serve is closing or ``run`` left ``starting``.  A worker
        started but not installed is killed here before the marker clears, so the shutdown
        never returns with it alive."""
        with self._lanes_lock:
            previous = lane.get('worker')
            pending = previous.get('workflow') if previous is not None else None
        if pending is not None:
            from . import workflow_workers
            workflow_workers.retire(pending)
            previous.pop('workflow', None)
        with self._lanes_lock:
            if run is not None and getattr(self, "_closing", False):
                w = None
                closing = True
            else:
                closing = False
                w = lane.get("worker")
                if _usable(lane, w):
                    return w
        if closing:
            raise _SpawnRefused("the serve is shutting down")
        with self._lanes_lock:
            w = lane.get("worker")
            if _usable(lane, w):
                return w
            if w is not None:                  # died idle, or a guest worker too old: taken off here
                lane["worker"] = None
        if w is not None:                      # ...and reaped + closed
            try:
                _killed, problems = self._discard_lane_worker(
                    lane, reason=("a guest worker too old for another build" if w["proc"].is_alive()
                                  else "its worker ended"), worker=w)
            except Exception as exc:
                if lane.get("key") not in GUEST_ARCH_LANES:
                    raise
                # answered as the visitor's busy refusal (op_runner), as guest_arch_worker's own failed retire is
                _log(f"[serve] lane {lane.get('key')}: the previous worker did not retire: {type(exc).__name__}: {exc}")
                raise _SpawnRefused(f"the previous worker did not retire: {type(exc).__name__}") from exc
            if problems:
                raise _SpawnRefused('the previous worker is still confirming tool cleanup')
            if lane.get("key") in GUEST_ARCH_LANES and w["proc"].is_alive():
                # it holds its arch's scheduler, which the guests' cap counts once a lane
                raise _SpawnRefused("the previous worker outlived its kill")
        # a shared lane's worker is outside the count cap: it makes no room
        self._reap_idle_lanes(keep=lane, incoming=0 if lane.get("key") in _SHARED_LANES else 1)
        marker = {"by": run if run is not None else "prewarm",
                  "done": threading.Event(), "proc": None, "thread": threading.current_thread(),
                  "lane": lane}
        with self._lanes_lock:
            if getattr(self, "_closing", False):
                refusal = "the serve is shutting down"
            elif run is not None and run.state != "starting":
                refusal = "the op was cancelled before its worker started"
            elif lane.get("spawning") is not None:
                refusal = "another worker is starting on this lane"
            else:
                refusal = None
                lane["spawning"] = marker
        if refusal is not None:
            raise _SpawnRefused(refusal)
        w, installed, journal = None, False, None
        try:
            self._hook("slot.spawn", lane=lane, marker=marker)
            born = _wp().time.monotonic()            # before the fork, so the serve never counts a worker younger than it is
            ctx = multiprocessing.get_context("spawn")
            parent, child = ctx.Pipe()
            ctl_parent, ctl_child = ctx.Pipe()
            profile = _wp()._prewarm_profile(lane.get("key"))
            # a guest build's worker sandboxes its tools on every serve (serve/guest_build.py)
            guest = lane.get("key") in GUEST_LANES
            forked = profile == _PREWARM_FULL or guest
            arch, open_kw = self._open_warm(lane, profile)
            if getattr(run, "restart_warm_up", False):
                # a restart's warm-up loads what it may in the kernel's scope (inline_sass_warm.py:
                # _warm_steps); the worker's own open warm-up would hold the kernel's family through
                # the dump and keep its bundle in the kernel's storage, for a kernel nobody opened
                # yet. So when the guess was right, the first patch dumps and matches itself (25 ms
                # on demo_saxpy_fma); the rest of the worker's own warm-up still runs after 5 s quiet.
                open_kw = {}
            # the file the worker records its KernelBox runs in, read here once it is dead
            journal = _new_journal_path(self)
            # A lane about one kernel is stopped and retired by that kernel's delete
            # (kernel_delete.py's _stop_workers, by the same _lane_artifact), so its worker may
            # keep that kernel's memos warm between operations (rsi_core.serve_mode.reside).
            lane_kernel, workdir = _lane_artifact(lane.get("key") or ""), getattr(self, "workdir", None)
            # read before the worker starts, so nothing it reads predates its stamp
            pin = self._lane_pin(lane)
            kwargs = {"data_dir": getattr(self, "data_dir", None), "journal": journal,
                      "lane_products": (product_cache.owner_directory(workdir, lane_kernel)
                                        if workdir else None), **open_kw}
            if guest:
                kwargs["guest"] = True
            personal = getattr(self, "personal_client", lambda: False)()
            if personal:
                kwargs["memo_root"] = self.workdir
                kwargs["personal_reads"] = self.person.read_roots
            page = (lane.get("key") or "").endswith(_PAGE_LANE_SUFFIX)
            if page:
                # A page worker reaches KernelBox only through this socket (serve/own_gpu.py). Only
                # a stamped op makes one, so on a serve other than a person's backend only an
                # admin's (own_gpu.relays).
                relay_serve, relay_child = socket.socketpair()
                kwargs["relay"] = _zygote.FdSlot(2)
            proc = None
            # Started by a spawn with no run (the boot's dump lane, a cancel's respawn), so it is warm
            # by a kernel's first open, and by a person's lane, which forks from nothing else. A full
            # lane's op spawn only asks for it, which _start_zygote_when_quiet answers. Apart from a person's
            # lanes, only a fully warmed worker and a guest build's are forked: a dump or light one
            # spawns in 0.2 GB, where a fork holds the zygote's 1 GB of warm pages, which the RSS budget would
            # count against it, so a light lane asks for nothing. A guest worker holds what a plain build needs.
            # A shared worker never waits for it: while it warms (16-22 s after a restart on the host)
            # the worker spawns, as on main, where waiting made a first kernel_new take 18.6 s.
            z = _zygote.zygote_for(self) if run is None or personal else _zygote.started(self)
            # (no ask with the zygote off: none would ever be answered, and each turn would ask the workers)
            if z is None and self._zygote_asked is None and forked and _zygote.enabled():
                self._zygote_asked = _wp().time.monotonic()
            if personal:
                # The first private lane pays for one public warm parent. Every subsequent lane,
                # including light/dump lanes, adopts that state without a cold interpreter.
                until = _wp().time.monotonic() + 150.0
                if run is not None and run.job_deadline is not None:
                    until = min(until, run.job_deadline)
                def cancelled():
                    with self._lanes_lock:
                        return (getattr(self, "_closing", False)
                                or (run is not None and run.state != "starting"))
                while (z is None and _zygote.enabled() and _zygote._pidfd.available()
                       and _wp().time.monotonic() < until):
                    if cancelled():
                        break
                    _wp().time.sleep(0.02)
                    z = _zygote.zygote_for(self)
                if z is None or not z.wait_ready(max(0.0, until - _wp().time.monotonic()), cancelled):
                    for end in (parent, child, ctl_parent, ctl_child):
                        end.close()
                    raise _SpawnRefused(_warm_refusal(z))
            # a zygote warm on an arch the serve has left forks no more shared workers, so that it can retire
            # and the next one warm the serve's arch (zygote._arch_left); a person's inherited parent still does
            if z is not None and (personal or (forked and not _zygote._arch_left(self, z))):
                proc = z.fork(_wp()._worker_main,
                              (_zygote.FdSlot(0), self._worker_arch(arch, z), _zygote.FdSlot(1),
                               self.default_boundary, profile), kwargs,
                              (child.fileno(), ctl_child.fileno())
                              + ((relay_child.fileno(),) if page else ()))
                if proc is None and z.state == "failed":
                    for end in (parent, child, ctl_parent, ctl_child):
                        end.close()
                    parent, child = ctx.Pipe()
                    ctl_parent, ctl_child = ctx.Pipe()
            if proc is None and personal:
                for end in (parent, child, ctl_parent, ctl_child):
                    end.close()
                if page:
                    relay_serve.close()
                    relay_child.close()
                raise _SpawnRefused(_warm_refusal(z))
            if proc is None:
                if page:
                    kwargs["relay"] = relay_child      # spawn passes the socket's descriptor along
                if profile == _PREWARM_FULL:
                    # no template to inherit them from, as while it warms: the worker builds the template's
                    # memos for its own arch at the end of its own prewarm (zygote.warm_worker_memos)
                    kwargs["build_memos"] = True
                proc = ctx.Process(target=_wp()._worker_main,
                                   args=(child, self._worker_arch(arch, None), ctl_child,
                                         self.default_boundary, profile),
                                   kwargs=kwargs, daemon=True)
                proc.start()
            marker["proc"] = proc
            if guest:
                # a guest build's worker may be a visitor's source's by now: what it sends is read as JSON, never
                # unpickled (serve/guests.py ServeEnd)
                from .guests import ServeEnd
                parent, ctl_parent = ServeEnd(parent), ServeEnd(ctl_parent)
            # a guest worker's own pages, until its replies say more, and the arch it warmed, which an arch lane's
            # build checks (guest_arch_worker)
            w = {"conn": parent, "proc": proc, "ctl": ctl_parent, "ctl_lock": threading.Lock(),
                 "lane": lane, "journal": journal, "private": personal, "pin": pin, "born": born,
                 **({"private_bytes": 0, "guest_arch": arch} if guest else {})}
            if page:
                from .own_gpu import PageRelay
                relay_child.close()            # the worker holds its end; EOF here once it is gone
                w["relay"] = PageRelay(relay_serve).start()
            if personal:
                w['peak_rss_bytes'] = z.peak_rss_bytes
            child.close()                      # parent keeps only its ends
            ctl_child.close()
            with self._lanes_lock:
                counts = self.__dict__.setdefault("_worker_start_counts", {
                    "spawned": 0, "forked": 0, "personal_spawned": 0, "personal_forked": 0})
                method = "forked" if isinstance(proc, _zygote.ForkedWorker) else "spawned"
                counts[method] += 1
                if personal:
                    counts["personal_" + method] += 1
                # the ones the starting install's own thread starts, which its import must start none of: the page
                # opens the start kernel while the rest is laid (personal_backend._install_starting)
                if getattr(self, "_starting_import_thread", None) is threading.current_thread():
                    counts["starting_import"] = counts.get("starting_import", 0) + 1
            self._hook("slot.install", lane=lane, worker=w)
            with self._lanes_lock:
                if not getattr(self, "_closing", False):
                    lane["worker"] = w
                    self._worker_registry()[proc] = w
                    installed = True
        finally:
            try:
                if not installed and marker["proc"] is not None:
                    self._discard_lane_worker(
                        lane, kill=True, reason="the worker did not finish installation",
                        worker=w or {"proc": marker["proc"], "journal": journal, "lane": lane})
            finally:
                with self._lanes_lock:
                    if lane.get("spawning") is marker:
                        lane["spawning"] = None
                marker["done"].set()
        if not installed:
            raise _SpawnRefused("the serve is shutting down")
        return w

    def tend_guest_lanes(self) -> None:
        """The guest lanes' upkeep at each turn of the maintenance loop (server.py): the serve's own
        (guest_build.upkeep), a worker that ended by itself (past its memory budget, or at its alarm) taken off with
        its scratch root, and an idle guest worker guest_build.RENEW_AGE_S old renewed, one a turn, so the two never go
        at once. On a serve that keeps the lanes warm (guest_lanes_warm, the guest serve), a slot's replacement is
        forked before its old worker goes, and a slot with none gets one, so no build waits for a fork; elsewhere a
        slot forks at its next build. An arch lane forks only at a build, for the arch it asks for (guest_arch_worker),
        so one that loses its worker here holds nothing until then. Its worker holds a scheduler of its own, so it
        also goes once idle past the lanes' idle time (_idle_keep_s, 15 minutes), which the idle reap, sparing the
        lanes of a serve that keeps them warm, never does, and it is retired under the lane's lock: no build forks
        another arch's worker beside it before it is gone. Never raises."""
        from .guest_build import RENEW_AGE_S, upkeep
        renewed, warm = False, getattr(self, "guest_lanes_warm", False)
        try:
            upkeep(getattr(self, "arch", None), warm)
            for key in GUEST_SLOTS + GUEST_ARCH_LANES[:getattr(self, "guest_extra_arches", 0)]:
                lane = self.lane_by_key(key)
                if not lane["lock"].acquire(blocking=False):
                    continue                   # a build runs on it: a later turn renews it
                w = None
                try:
                    try:
                        with self._lanes_lock:
                            w = lane.get("worker")
                            alive = w is not None and w["proc"].is_alive()
                            now = _wp().time.monotonic()
                            old = alive and not renewed and now - w.get("born", 0.0) >= RENEW_AGE_S
                            idle = (alive and key in GUEST_ARCH_LANES
                                    and now - lane.get("last", now) > _idle_keep_s(self))
                            if old or idle or not alive:
                                lane["worker"] = None
                                renewed = renewed or old
                            else:
                                w = None
                        why = ("a guest worker is renewed at %.0f minutes" % (RENEW_AGE_S / 60) if old
                               else "its arch lane was idle past the lanes' idle time" if idle
                               else "its worker ended")
                        if w is not None and key in GUEST_ARCH_LANES:
                            gone, w = w, None
                            self._discard_lane_worker(lane, kill=False, worker=gone, reason=why)
                        if warm and (old or not alive) and key in GUEST_SLOTS:
                            self._ensure_worker(lane)
                    finally:
                        lane["lock"].release()
                finally:
                    if w is not None:          # a slot's, off its lane, so a build that wants the lane need not wait
                        self._discard_lane_worker(lane, kill=False, worker=w, reason=why)
        except Exception as exc:
            _log(f"[serve] guest lanes' upkeep: {type(exc).__name__}: {exc}")

    def guest_arch_worker(self, lane: dict, arch: str, run: Optional["_LaneRun"] = None) -> dict:
        """The worker of guest arch lane ``lane`` for a build of inline SASS for ``arch``, called by the build that
        holds the lane's lock, so the lane's worker is idle. A worker of another arch, the one used longest ago of
        those dispatch could take (guest_build.arch_lanes), retires first, and the new one forks only once it is gone,
        so the lanes never hold more arches than their cap counts. A retire that fails refuses this build
        (_SpawnRefused, which op_runner answers as the visitor's busy refusal) and forks nothing. Its worker stays on
        the lane: one whose retire failed before its kill (_retire_worker) still serves its arch, and one that outlived
        its kill serves nothing (_usable) until a later retire finds it gone. A fork that fails after a retire leaves
        the lane empty, and the next build forks again."""
        with self._lanes_lock:
            w = lane.get("worker")
            lane["guest_used"] = _wp().time.monotonic()
        if w is not None and w.get("guest_arch") != arch:
            refused = f"the {w.get('guest_arch')} worker did not retire for {arch}"
            try:
                self._discard_worker_of(lane, w, reason=f"its guest arch lane takes {arch} in place of "
                                                        f"{w.get('guest_arch')}, the arch built longest ago")
            except Exception as exc:
                refused = f"{refused}: {type(exc).__name__}: {exc}"
                _log(f"[serve] lane {lane.get('key')}: {refused}")
                raise _SpawnRefused(refused) from exc
            if w["proc"].is_alive():
                _log(f"[serve] lane {lane.get('key')}: {refused}")
                raise _SpawnRefused(refused)
        with self._lanes_lock:
            lane["guest_want"] = arch
        return self._ensure_worker(lane, run=run)

    def _open_warm(self, lane: dict, profile: Tuple[str, ...]) -> Tuple[Optional[str], dict]:
        """``(arch, kwargs)`` for a new lane worker's warm-up.  An artifact lane whose stored build holds
        __sass__ blocks warms that build's arch and readies the artifact's first patch; a guest arch lane warms
        the arch its build asked for (guest_arch_worker); every other lane warms the serve's own arch, given as
        None and chosen at the fork or start (_worker_arch)."""
        key = str(lane.get("key") or "")
        if key in GUEST_ARCH_LANES:
            return lane.get("guest_want"), {}
        # only an artifact lane runs inline_sass; a project target's build lane never patches
        nm = _lane_artifact(key) if key.startswith("artifact:") else None
        workdir = getattr(self, "workdir", None)
        if "scheduler" not in profile or not nm or not workdir:
            return None, {}
        try:
            from .inline_sass_warm import open_arch
            arch = open_arch(workdir, nm)
        except Exception:
            arch = None
        if arch is None:
            return None, {}
        try:
            cfg = self._op_config()
        except Exception:
            return arch, {}
        return arch, {"open_cfg": cfg, "open_name": nm}

    def _worker_arch(self, arch: Optional[str], z) -> Optional[str]:
        """The arch a new lane worker warms: its artifact build's (``arch`` from _open_warm); else the arch
        of the zygote ``z`` it forks from, so a worker on the serve's arch loads no engine its parent lacks;
        else, for a worker started cold, the serve's arch after one more read of the cached catalog, since a
        serve that fell back to sm_89 may have taken its GPU's since it started (arch_from_catalog)."""
        if arch or getattr(z, "arch", None):
            # a parent that warmed one arch (zygote.partial_arch) holds that arch's engine, not the serve's own
            return arch or getattr(z, "only", None) or z.arch
        fix = getattr(self, "arch_from_catalog", None)
        if callable(fix):
            fix()
        return self.arch

    def _discard_worker_of(self, lane: dict, w: Optional[dict],
                           kill: bool = True, reason: str = "") -> None:
        """Retire ``w`` if it is still ``lane``'s worker; one another path took is its."""
        if w is None:
            return
        with self._lanes_lock:
            if lane.get("worker") is not w:
                return
            lane["worker"] = None
        self._discard_lane_worker(lane, kill=kill, reason=reason, worker=w)

    def _discard_worker(self, kill: bool = True) -> Tuple[list, list]:
        """The shutdown -> the merged PTX sweeps.

        1. One hold of _lanes_lock sets ``closing`` and decides every live run by
           "shutdown" with the ordinary moves; from then no run registers live and no
           hold, job, send or spawn goes through.
        2. The workers those moves claimed are killed and swept, in parallel.
        3. Every run that may still touch a worker is waited for, and every spawn marker
           (a marker whose thread died is taken over: its process is killed).
        4. Every lane worker no live run holds is retired (no lane lock needed now).
        5. 3 and 4 again until no lane has a worker or a marker; then workers another
           path took off their lanes are waited for, bounded, and retired here."""
        killed, problems = [], []
        started = _wp().time.monotonic()
        # a failed __init__ (port in use) runs this before the attributes exist
        if getattr(self, "_lanes", None) is None:
            return killed, problems
        claims = []
        with self._lanes_lock:
            self._closing = True
            _begin_hand_over(self)             # under the lock: no worker starts after it looked
            for r in self._live_runs_locked():
                st = r.state
                if st in ("queued", "admitted", "starting", "running"):
                    after, claimed = self._run_move(r, "cancel", by="shutdown")
                elif st == "stopping":
                    after, claimed = self._run_move(r, "escalate", by="shutdown")
                elif st == "finishing" and not r.final:
                    # a prelude with its answer would go on to its own job
                    after, claimed = self._run_move(r, "cancel", by="shutdown")
                else:
                    continue                 # left to their owner, waited for
                r.cancel = dict(r.cancel or {}, by="shutdown")
                if after == "cancelling":
                    claims.append((r, claimed, r.send_done, r.job_lane))

        out: List[Tuple[list, list]] = []

        def _clean(_i, r, claimed, send_done, lane):
            k, p = [], []
            try:
                if send_done is not None:
                    send_done.wait(1.0)
                if claimed is not None:
                    # a worker mid-job reads no orderly sentinel: it is killed
                    k, p = self._discard_lane_worker(
                        lane, kill=True, reason="server shutdown", worker=claimed)
            finally:
                self._run_step(r, "cleaned", sweep=(k, p))
                out.append((k, p))
        _fan_out(_clean, claims, "shutdown-cleanup")

        def _retire(_i, ln, w):
            try:
                out.append(self._discard_lane_worker(ln, kill=kill, reason="server shutdown",
                                                     worker=w))
            except Exception:
                # the retire took it off the registry, so nothing later would see it alive
                if w["proc"].is_alive():
                    out.append(_wp()._kill_process_tree(w["proc"], workdir=self.lane_workdir(ln)))
                raise
        while True:
            with self._lanes_lock:
                ends = []
                for r in self._live_runs_locked():
                    if r.state in ("finishing", "cancelling", "running", "stopping", "starting"):
                        ends.append(r.ended)
                    elif r.job_exited is not None:
                        ends.append(r.job_exited)
                markers = [ln["spawning"] for ln in self._lanes.values()
                           if ln.get("spawning") is not None]
            for ev in ends:
                ev.wait()
            for m in markers:
                if m["thread"].is_alive():
                    m["done"].wait()
                    continue
                # its spawner died: nobody else will retire what it started
                proc = m.get("proc")
                if proc is not None and proc.is_alive():
                    _wp()._kill_process_tree(proc, workdir=self.lane_workdir(m.get("lane")))
                with self._lanes_lock:
                    for ln in self._lanes.values():
                        if ln.get("spawning") is m:
                            ln["spawning"] = None
                m["done"].set()
            victims = []
            with self._lanes_lock:
                for ln in self._lanes.values():
                    b = ln.get("busy")
                    if _is_live_run(b) and b.state != "cancelled":
                        continue
                    w = ln.get("worker")
                    if w is not None:
                        ln["worker"] = None
                        victims.append((ln, w))
                again = (any(ln.get("spawning") is not None
                             for ln in self._lanes.values())
                         or any(r.state != "cancelled"
                                or (r.job_exited is not None
                                    and not r.job_exited.is_set())
                                for r in self._live_runs_locked()))
            # side by side: an orderly retire waits up to 3 s for a busy worker, and a
            # supervisor's stop budget (the hosted studio gives 10 s) covers every lane
            _fan_out(_retire, victims, "shutdown-retire")
            if not again:
                break
        deadline = _wp().time.monotonic() + _wp()._SHUTDOWN_DETACHED_S
        while True:
            with self._lanes_lock:
                busy = [w for w in self._worker_registry().values()
                        if w.get("retiring") or w["proc"].is_alive()]
            if not busy or _wp().time.monotonic() >= deadline:
                break
            _wp().time.sleep(0.05)
        with self._lanes_lock:
            reg = self._worker_registry()
            left = [w for w in list(reg.values()) if not w.get("retiring")]
            for w in left:
                reg.pop(w["proc"], None)
            stuck = [w for w in reg.values() if w.get("retiring")]
        for w in left:
            out.append(self._retire_worker(
                {"key": "(detached)"}, w, True, "server shutdown: its claimant never retired it"))
        for w in stuck:
            _log(f"[serve] shutdown: the retire of worker pid={getattr(w['proc'], 'pid', None)} "
                 f"is still running after {_wp()._SHUTDOWN_DETACHED_S:.0f} s")
        # never return with one alive: a retire still running past the wait, or one a
        # claimant started after the pop above
        for w in left + stuck:
            if w["proc"].is_alive():
                out.append(_wp()._kill_process_tree(w["proc"], workdir=self.lane_workdir(w.get("lane")),
                                              term=not w.get("stopped")))
        # every worker is dead: one pass cancels the runs their journals name, side by side
        problems.extend(_cancel_left_at_shutdown(self, started))
        # last: no worker is alive to need it, and no spawn starts once ``closing`` is set
        _zygote.stop_for(self)
        for k, p in out:
            killed.extend(k)
            problems.extend(p)
        return killed, problems

    def _discard_lane_worker(self, lane: dict,
                             kill: bool = True, reason: str = "unspecified",
                             worker: Optional[dict] = None) -> Tuple[list, list]:
        """Retire a lane's worker -> the PTX sweep's ``(killed_pgids, problems)``.

        ``reason`` is logged: a vanished worker is the difference between a warm next op and
        one that reloads the world.  The sweep runs on the kill path, which includes a
        worker already dead (nothing ran its ExitStack).  ``worker``: one the caller already
        took off the lane under _lanes_lock.  Never called with that lock held."""
        if worker is not None:
            w = worker
        else:
            with self._lanes_lock:
                w, lane["worker"] = lane.get("worker"), None
        if w is None:
            return [], []
        with self._lanes_lock:
            w["retiring"] = True            # the shutdown waits for it
        try:
            return self._retire_worker(lane, w, kill, reason)
        finally:
            with self._lanes_lock:
                w['retiring'] = False
                if w.get('retired'):
                    self._worker_registry().pop(w["proc"], None)
                else:
                    self._worker_registry()[w['proc']] = w
                    if lane.get('worker') is None and not w.get('stopped'):
                        lane['worker'] = w  # The next same-lane request retries pending cleanup.

    def stop_lane_worker(self, lane: dict) -> Optional[dict]:
        """Take an idle lane's worker off the lane and stop its process group where it stands
        (SIGSTOP) -> that worker, for ``_discard_lane_worker(lane, worker=w)`` to kill, or None
        when the lane has none. The caller holds the lane's lock and has seen it idle. From here
        the worker runs none of its own code again: no request reaches it, it never goes back on a
        lane, and its retire kills it without SIGTERM, so no handler or exit hook of it writes
        anything after this call returns. The shutdown waits for its retire."""
        with self._lanes_lock:
            w, lane["worker"] = lane.get("worker"), None
            if w is None:
                return None
            w["retiring"] = True
            w["stopped"] = True
        proc = w["proc"]
        if not _wp()._freeze_group(proc) and proc.is_alive():
            try:                       # not its group's leader: stop the worker alone
                os.kill(proc.pid, signal.SIGSTOP)
            except (OSError, TypeError):
                pass
        _wait_stopped(proc.pid)
        return w

    def _worker_registry(self) -> dict:
        """proc -> worker, every installed worker until its retire is over.  Caller holds
        _lanes_lock."""
        reg = getattr(self, "_workers_live", None)
        if reg is None:
            reg = self._workers_live = {}
        return reg

    def _retire_worker(self, lane: dict, w: dict, kill: bool, reason: str) -> Tuple[list, list]:
        """Once per worker: a second retire would sweep by a pid the OS may have reused. Once the
        worker is dead, the GPU runs it left at KernelBox (an op's, or an early run's in the
        background) are cancelled from its in-flight journal, so none waits at Modal for nobody;
        their ids go on ``w["batches_cancelled"]``, and a run that could not be cancelled is one
        of the problems returned."""
        with self._lanes_lock:
            if w.get("retired"):
                return [], []
        from . import workflow_workers
        try:
            helper_problems = workflow_workers.retire(w.get('workflow'))
        except Exception as exc:
            if not w.get("stopped"):
                raise
            # a stopped worker is killed all the same; its helpers are its retire's problem
            helper_problems = [f"its workflow helpers: {type(exc).__name__}: {exc}"]
        with self._lanes_lock:
            if w.get('retired'):
                return [], []
            w['retired'] = True
        if w.get("relay") is not None:
            w["relay"].stop()                  # no call of a retired page worker reaches the page
        worker_pid = getattr(w["proc"], "pid", None)
        if self.personal_client():
            _log(f"[serve] retiring private worker pid={worker_pid} ({'kill' if kill else 'orderly'})")
        else:
            _log(f"[serve] lane {lane.get('key')}: retiring worker "
                 f"pid={worker_pid} ({'kill' if kill else 'orderly'}): {reason}")
        # one already dead never returned in order: it takes the kill path's sweep
        dead_first = not w["proc"].is_alive()
        kill = kill or bool(w.get("stopped"))     # a stopped worker reads no sentinel
        if not kill and not dead_first:
            if w.get("private"):
                # its last notes (the warm-up's outcome) ride the answer, read below once it is gone
                _ask_fresh(w)
            try:
                w["conn"].send(None)           # orderly-shutdown sentinel
            except (OSError, ValueError, KeyError):
                pass
            w["proc"].join(3)
        swept: Tuple[list, list] = ([], [])
        try:
            if w["proc"].is_alive():
                swept = _wp()._kill_process_tree(w["proc"], workdir=self.lane_workdir(lane),
                                           term=not w.get("stopped"))
            elif kill or dead_first:
                swept = _wp()._sweep_ptx_groups(self.lane_workdir(lane), owner_pid=worker_pid)
        except BaseException:
            # out of descriptors, say: a stopped worker is killed all the same (it holds locks the
            # delete beside it may wait for), and one still alive stays registered, so a later
            # retire or the shutdown's ends it
            if w.get("stopped"):
                with contextlib.suppress(OSError, ValueError, AttributeError):
                    w["proc"].kill()       # through its pidfd where it has one: never a reused pid
            if w["proc"].is_alive():
                with self._lanes_lock:
                    w["retired"] = False
            raise
        if w.get("private") and w.get("ctl") is not None:
            # an answer the worker sent before it went (its warm-up's outcome): taken, not dropped
            _drain_last(w)
        for end in ("conn", "ctl"):
            try:
                if w.get(end) is not None:
                    w[end].close()
            except Exception:
                pass
        # after the kill: nothing the worker's session ran can record a run any more. At the
        # shutdown the cancels wait for one pass over every worker's journal, within its budget.
        w["batches_cancelled"], left = _wp()._cancel_worker_journal(
            self, w, defer=bool(getattr(self, "_closing", False)))
        if w['proc'].is_alive():
            with self._lanes_lock:
                w['retired'] = False
        elif lane.get("key") in GUEST_LANES:
            from .guest_build import remove_scratch
            remove_scratch(worker_pid)          # its scratch root, with what a build it was stopped in left
        return swept[0], list(swept[1]) + left + helper_problems
