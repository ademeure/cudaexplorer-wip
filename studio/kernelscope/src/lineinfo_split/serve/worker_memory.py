"""What the lane workers may hold and what they hold: the op slots and the worker count cap, the
resident-byte budget and the cgroup's room, each worker's measured bytes and its word on its background
work, and the rules the reap judges an idle worker by (_idle_keep_s, _held_lane). serve/worker_pool.py
re-exports every name here.

Tests patch some of these names on serve/worker_pool.py, so the code here reads each name a test patches
(``_HOLD_S``, ``_SAID_UNREADABLE``, ``_accept_status``, ``_cgroup_short_bytes``, ``_max_workers``,
``_send_status_ask``, ``_worker_mem_budget_bytes``, ``_worker_rss_bytes``, ``_worker_shared_mem`` and the
``time`` module), and each name that stays in worker_pool.py (``_PERSON_CAP``, ``_cgroup_limit_rules``,
``_cgroup_pressure_bytes``, ``_worker_budget_env``, which would otherwise be a circular import), through
:func:`_wp` when it runs.
"""
from __future__ import annotations

import dataclasses
import multiprocessing
import os
import sys
from typing import List, Optional

from . import background_work
from . import person_cgroups as _person_cgroups
from . import zygote as _zygote
from .lanes import GUEST_ARCH_LANES, GUEST_LANES, _SIDE_LANE_SUFFIXES, WARM_UNAVAILABLE, _lane_artifact


def _wp():
    """serve/worker_pool.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import worker_pool
    return worker_pool


def _max_parallel_ops() -> int:
    """How many ops may run at once across all lanes: a warm worker costs 2-3 GB."""
    try:
        n = int(os.environ.get("KSCOPE_MAX_PARALLEL_OPS", "3"))
    except ValueError:
        n = 3
    return max(1, n)


_SAID_UNREADABLE: set = set()       # the KSCOPE_PERSON_OPS values _person_ops_wanted said it cannot read


def _person_ops_wanted(personal: bool = False) -> int:
    """KSCOPE_PERSON_OPS (default 2) on a serve that can tell a person from their agents: one a
    gateway or door fronts (KSCOPE_ACTOR_KEY), or a person's own serve (``personal``), whose front
    names the person or their agent on every request; 0 on every other serve."""
    if not (personal or os.environ.get("KSCOPE_ACTOR_KEY")):
        return 0
    raw = os.environ.get("KSCOPE_PERSON_OPS", "2")
    try:
        n = int(raw)
    except ValueError:
        if raw not in _wp()._SAID_UNREADABLE:     # once per value: status reads ask on every poll (_max_workers)
            _wp()._SAID_UNREADABLE.add(raw)
            print(f"[serve] KSCOPE_PERSON_OPS={raw!r} is not a whole number, so the serve keeps 2 slots for "
                  "people; set 0 to keep none", file=sys.stderr, flush=True)
        n = 2
    return max(0, n)


def _person_ops(personal: bool = False) -> int:
    """How many ops beyond KSCOPE_MAX_PARALLEL_OPS only signed people may run, so a person
    never waits for a slot behind agents' work (principal.takes_person_slots says who): what
    _person_ops_wanted asks, within the workers KSCOPE_MAX_WORKERS leaves beyond the parallel cap."""
    return min(_person_ops_wanted(personal), max(0, _wp()._max_workers() - _max_parallel_ops()))


def _gate_sizes(personal: bool) -> "tuple[int, int]":
    """(shared, reserved) slots of the serve's capacity gate: KSCOPE_MAX_PARALLEL_OPS for everyone and
    _person_ops more for people, except in a person's own serve, which keeps at most one of its own
    slots for the person, so its op count, and the memory its capped cgroup must hold, stay the same."""
    shared, reserved = _max_parallel_ops(), _person_ops(personal)
    if personal:
        reserved = min(reserved, 1, shared - 1)
        shared -= reserved
    return shared, reserved


# Warm workers kept beyond the parallel cap, sized by subjects: at parallel_ops + 1 a
# 6-target project build evicted its own lane and paid a 1945 ms respawn for 180 ms of work.
# A person's serve in its own cgroup keeps fewer warm workers (_PERSON_WARM_WORKER_FLOOR) so
# the seated people do not hoard idle worker trees across the shared people/ cgroup.
_WARM_WORKER_FLOOR = 8
_PERSON_WARM_WORKER_FLOOR = 4


def _max_workers() -> int:
    """How many workers may exist at once (KSCOPE_MAX_WORKERS).  Soft: two simultaneous
    first ops can overshoot by one until the next reap. On a person's capped serve,
    _PERSON_WARM_WORKER_FLOOR is a minimum floor (max(KSCOPE_MAX_PARALLEL_OPS + 1, 4))."""
    if _wp()._PERSON_CAP:
        default = max(_max_parallel_ops() + 1, _PERSON_WARM_WORKER_FLOOR)
    else:
        default = max(_max_parallel_ops() + _person_ops_wanted() + 1, _WARM_WORKER_FLOOR)
    try:
        n = int(os.environ.get("KSCOPE_MAX_WORKERS", str(default)))
    except ValueError:
        n = default
    return max(1, n)


# What a cgroup-limited serve holds outside the lane workers (viewer, serve, transient
# compiles): measured on a 32 GiB Modal studio, limit/8 alone left only a ~4 GB margin.
_CGROUP_FIXED_RESERVE = 8 << 30
_CGROUP_BUDGET_FLOOR = 1 << 30
# Idle workers go while the cgroup's free room is under bound / this, whatever their own
# bytes: the room counts what the per-worker sum cannot see.
_CGROUP_PRESSURE_SHARE = 8
# A person's serve keeps warm workers up to its cgroup's cap / this (_worker_mem_budget_bytes).
# On an 8 GiB public cap this gives ~2.67 GiB: enough for 2 warm COW workers (1.2-2.6 GiB charged
# on the hosted box) while cutting per-user idle hoarding across the active seats.
_PERSON_BUDGET_SHARE = 3


def _worker_mem_budget_bytes() -> int:
    """Total resident bytes the warm workers may hold between them (0 = no byte rule).

    A fresh worker is ~192 MB and a used one ~2 GB, so a count cap alone is fine on small
    kernels and ~20 GB on big ones.  Default: RAM/8 on a box; under a cgroup limit
    (limit - _CGROUP_FIXED_RESERVE)/8, at least _CGROUP_BUDGET_FLOOR, because inside a
    container physical RAM is the host's (a 32 GiB studio read 377 GiB and evicted
    nothing).

    A person's serve in a cgroup of its own gets cap // _PERSON_BUDGET_SHARE instead
    (set_person_cap), against what the kernel charges that cgroup (person_cgroups.charged,
    _worker_bytes_over_budget). That cgroup holds nothing but this serve's tree. The container rule gave
    the host's 16 GB cap its 1 GiB floor, under the 2.8 GB the serve and its parent count there, so every
    build after a kernel switch started a worker. The remaining share is room for a running op's compilers
    and growth. The template's pages were touched before the serve joined its cgroup, so they stay
    charged to the front's: a serve with 4 warm workers counted 8.9 GiB of peak RSS while its cgroup was
    charged 0.57 GiB. The people's shared cap is the front's to keep
    (people.py:PersonalFront._relieve_shared_cap), and the restart warm-up stays under its mark
    (person_cgroups.people_short)."""
    env = _wp()._worker_budget_env()
    if env is not None:
        return env
    if _wp()._PERSON_CAP:
        return _wp()._PERSON_CAP // _PERSON_BUDGET_SHARE
    lim = _wp()._cgroup_limit_rules()
    if lim is not None:
        return max(_CGROUP_BUDGET_FLOOR, (lim - _CGROUP_FIXED_RESERVE) // 8)
    try:
        from rsi_core import proc as _rproc
        return _rproc.effective_ram_bytes() // 8
    except Exception:       # a broken read must not take the reaper down
        return 0


def _cgroup_short_bytes(extra: int = 0) -> int:
    """Bytes by which the cgroup's free room falls short of bound / _CGROUP_PRESSURE_SHARE
    once ``extra`` more bytes are in use (0 with no cgroup rule). The hold reads it whatever
    KSCOPE_WORKER_MEM_BUDGET_GB says (_held_lane), since that setting sizes the
    workers' budget and not the room the cgroup has left."""
    lim = _wp()._cgroup_limit_rules()
    if lim is None:
        return 0
    try:
        from rsi_core import proc as _rproc
        # signed: a container already past its request owes that overrun too
        room = _rproc.cgroup_memory_headroom(request=True, signed=True)
    except Exception:
        return 0
    if room is None:
        return 0
    return max(0, lim // _CGROUP_PRESSURE_SHARE - (room - extra))


def _pid_rss_bytes(pid: int) -> int:
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


_RSS_TREE_MAX = 64


def _worker_rss_bytes(lane: dict) -> int:
    """Shared process-tree VmRSS, or confined lane/helper self-reported peak RSS.

    Shared PSS costs a full address-space walk and is sampled only over budget.
    Unreadable shared RSS is 0: the rule can fail to evict, never evict the wrong worker.
    """
    w = lane.get("worker")
    if w is None:
        return 0
    if "private_bytes" in w:
        return w["private_bytes"]       # a guest worker, which no other process may read, by what it last said
    roots = _worker_roots(w)
    if w.get('private'):
        helpers = 0
        for child in (w.get('workflow') or {}).get('children', ()):
            try:
                if child.is_alive():
                    helpers += child.peak_rss_bytes
            except ValueError:
                pass
        return w.get('peak_rss_bytes', 0) + helpers
    return _memory_tree(roots)


def _worker_roots(w):
    roots = []
    proc = w.get('proc')
    if proc is not None and isinstance(getattr(proc, 'pid', None), int):
        try:
            if proc.is_alive():
                roots.append(proc.pid)
        except ValueError:
            pass  # A pending helper can outlive its already-closed lane handle.
    for child in (w.get('workflow') or {}).get('children', ()):
        try:
            if child.is_alive():
                roots.append(child.pid)
        except ValueError:
            pass  # Retirement already proved exit and closed this exact handle.
    return tuple(roots)


def _memory_tree(roots, *, exact=False, descendants=True):
    from rsi_core import proc as _rproc
    total = 0
    tree = [*dict.fromkeys(roots), *(_rproc.descendants(*roots) if descendants else ())]
    for p in tree[:_RSS_TREE_MAX]:
        size = _pid_pss_bytes(p) if exact else _pid_rss_bytes(p)
        if size is None:
            if p in roots:
                return None
            size = 0
        total += size
    return total


def _pid_pss_bytes(pid: int) -> Optional[int]:
    """The Pss of one process from /proc/<pid>/smaps_rollup; None when unreadable."""
    try:
        with open("/proc/%d/smaps_rollup" % pid) as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def _worker_shared_mem(pid: int) -> Optional[int]:
    """The PSS of worker ``pid`` and its descendants. PSS counts the pages a zygote fork still
    shares with the zygote and its siblings once among them, where VmRSS counts them in every
    worker. A walk of each process's page tables (about 60 ms for a 3.6 GB worker), so the reaper
    asks only once VmRSS passes the budget (_exact_sizes). None when the worker's own is
    unreadable, and the caller keeps its VmRSS figure; a descendant unreadable counts 0, as in
    _worker_rss_bytes. That 0 is the one known bound on "never retire one too many": under cgroup
    pressure, a worker credited 0 for a large unreadable descendant can leave others to go that
    retiring it would have spared, as VmRSS did before."""
    return _memory_tree([pid], exact=True)




@dataclasses.dataclass(frozen=True, slots=True)
class _BackgroundAnswer:
    """A worker's word on its background work and its warm-ups (serve/background_work.py), true at or
    after ``asked``, the serve's monotonic time when it sent the ask."""
    asked: float
    held: int            # holds out
    held_s: float        # how long the oldest of those holds has been out
    warming: int = 0     # warm-ups running (background_work.WARMING), which the zygote's quiet start waits out


def _accept_status(worker, reply):
    """Recognize a worker's status answer (its peak RSS, its warm-up notes, its background work, its
    warm-ups running) without consuming another control command's answer."""
    if not isinstance(reply, dict) or not isinstance(reply.get('peak_rss_bytes'), int):
        return False
    worker['peak_rss_pending'] = False
    worker['peak_rss_bytes'] = max(worker.get('peak_rss_bytes', 0), reply['peak_rss_bytes'])
    asked, held, held_s = reply.get('asked'), reply.get('background_work'), reply.get('background_held_s')
    warming = reply.get('warming', 0)
    if (isinstance(asked, float) and isinstance(held, int) and isinstance(held_s, (int, float))
            and isinstance(warming, int)):
        # answers come in the order of their asks, so this one is the newest
        worker['background'] = _BackgroundAnswer(asked, held, float(held_s), warming)
    if worker.get('private') and reply.get('inline_warm'):
        from .inline_sass_warm import keep
        keep(reply['inline_warm'])     # the restart warm-up's outcome in the worker, for the receipt
    peaks = reply.get('helper_peak_rss_bytes')
    peaks = peaks if isinstance(peaks, dict) else {}
    for child in (worker.get('workflow') or {}).get('children', ()):
        value = peaks.get(child.pid)
        if isinstance(value, int) and value > 0:
            child.peak_rss_bytes = max(child.peak_rss_bytes, value)
    return True


def ask_workers(srv, wait_s: float = 0.5) -> None:
    """Ask each worker for its status (_accept_status), and wait up to ``wait_s`` in all for the answers
    just asked for. A private worker's answer keeps the restart warm-up's outcome with the serve's own
    notes (inline_sass_warm.keep): a person's receipt then shows whether the warm-up ran in the lane
    worker, not only that it started there. The worker's control thread answers mid-op; without
    the wait an owner who reads a quiet person's row once sees the answer to the read before, and the
    idle reap would judge a worker's background work by an answer from before its last op. A worker
    asked earlier that never answered is not waited on again."""
    end = _wp().time.monotonic() + wait_s
    for worker, _sent in _sample_workers(srv):
        ctl, lock = worker['ctl'], worker['ctl_lock']
        if not lock.acquire(timeout=max(0.0, end - _wp().time.monotonic())):
            continue
        try:
            while worker.get('peak_rss_pending') and ctl.poll(max(0.0, end - _wp().time.monotonic())):
                _drain_one(worker, ctl.recv())
        except (OSError, EOFError, ValueError):
            pass
        finally:
            lock.release()


def _ask_fresh(worker, wait_s: float = 0.5) -> None:
    """Ask a worker for its status now and read the answer (up to ``wait_s``). An ask still out from before
    is answered first and this one sent after it, so what is kept is the newest word: a private worker about
    to stop gives its last notes (its control thread is a daemon that an orderly exit ends, and an older
    answer may hold notes from before its warm-up finished), and the idle reap reads the
    background work of a worker it would retire. It never sends an ask behind one still unanswered,
    so a worker that has stopped reading cannot fill its pipe and block the next send under the channel's
    lock, which a cancel waits on."""
    ctl, lock = worker.get('ctl'), worker.get('ctl_lock')
    end = _wp().time.monotonic() + wait_s
    if ctl is None or lock is None or not lock.acquire(timeout=wait_s):
        return
    try:
        if worker.get('peak_rss_pending') and not _await_status(worker, ctl, end):
            return                 # the older ask is still out: read after the worker exits (_drain_last)
        _wp()._send_status_ask(worker, ctl)
        worker['peak_rss_pending'] = not _await_status(worker, ctl, end)
    except Exception:              # noqa: BLE001 - a retire goes on whatever the channel does
        pass
    finally:
        lock.release()


def _ask_together(workers, wait_s: float) -> None:
    """The idle reap's ask of the workers it would retire but for their word. Each is asked
    at once (_sample_workers' drain and ask, a channel busy with another reader skipped), then one wait over
    all their pipes reads the answers as they come, within ``wait_s`` in all, so one worker that does not
    answer never spends the others' wait. A worker still silent on an ask older than ``wait_s`` is not waited
    on, and one whose answer was on its way is asked again once it comes, while time is left, so the word
    kept is from now. A worker whose answer another reader took (its ask no longer pending) is not waited on:
    that reader kept the word. No ask is sent after the deadline."""
    end = _wp().time.monotonic() + wait_s
    waiting = {}                         # pipe -> (worker, whether its ask went out in this call)
    for worker, sent_now in _sample_workers(None, workers, recent_s=wait_s):
        waiting[worker['ctl']] = (worker, sent_now)
    while waiting and _wp().time.monotonic() < end:
        for ctl in list(waiting):
            if not waiting[ctl][0].get('peak_rss_pending'):
                del waiting[ctl]         # another reader took its answer
        if not waiting:
            break
        # a retire elsewhere may close a pipe without its lock (_retire_worker): it has nothing to wait for
        open_pipes = [c for c in waiting if not c.closed]
        if not open_pipes:
            break
        try:
            ready = multiprocessing.connection.wait(open_pipes, timeout=max(0.0, end - _wp().time.monotonic()))
        except (OSError, ValueError):
            break
        for ctl in ready:
            worker, sent_now = waiting.pop(ctl)
            lock = worker['ctl_lock']
            if not lock.acquire(blocking=False):
                continue                 # another reader is reading it: that reader keeps the word
            try:
                while ctl.poll(0):
                    reply = ctl.recv()
                    if not _wp()._accept_status(worker, reply):
                        _drain_one(worker, reply)        # another kind of answer
                        continue
                    if not sent_now and _wp().time.monotonic() < end:
                        _wp()._send_status_ask(worker, ctl)
                        waiting[ctl] = (worker, True)
                    break
                else:
                    if worker.get('peak_rss_pending'):
                        waiting[ctl] = (worker, sent_now)
            except (OSError, EOFError, ValueError):
                pass
            finally:
                lock.release()


def _await_status(worker, ctl, end: float) -> bool:
    """Read the channel until a status answer comes (True) or ``end`` passes (False), taking the other
    answers on the way. The caller holds the channel's lock."""
    while ctl.poll(max(0.0, end - _wp().time.monotonic())):
        reply = ctl.recv()
        if _wp()._accept_status(worker, reply):
            return True
        _drain_one(worker, reply)
    return False


def _drain_last(worker) -> None:
    """Take the answers a stopped private worker left in its channel, under the channel's lock."""
    ctl, lock = worker.get('ctl'), worker.get('ctl_lock')
    if lock is not None and not lock.acquire(timeout=0.5):
        return
    try:
        while ctl.poll(0):
            _drain_one(worker, ctl.recv())
    except Exception:              # noqa: BLE001 - a retire goes on whatever the channel held
        pass
    finally:
        if lock is not None:
            lock.release()


def _drain_one(worker, reply):
    """Take one control reply that nobody waits on: a peak report, or a cold-start answer."""
    if not _wp()._accept_status(worker, reply):
        from . import fastload_status as _memory_status
        if _memory_status.is_answer(reply):
            worker[_memory_status.PENDING] = False


def _send_status_ask(worker, ctl) -> None:
    """Ask for the worker's status, stamped with when, which its answer echoes (_BackgroundAnswer)."""
    worker['status_asked'] = _wp().time.monotonic()
    ctl.send({'peak_rss': True, 'asked': worker['status_asked']})
    worker['peak_rss_pending'] = True


def _sample_workers(srv, workers=None, recent_s=None):
    """Take each worker's waiting answers (of ``workers``, else every live one of ``srv`` whose retire has
    not begun) and ask again where none is pending, skipping a channel another reader holds.
    -> ``(worker, True)`` for each asked now and, with ``recent_s``, ``(worker, False)`` for each whose ask
    still out is younger than that."""
    if workers is None:
        with srv._lanes_lock:
            # a retire closes its worker's channel without the channel's lock (_retire_worker)
            workers = [w for w in getattr(srv, '_workers_live', {}).values() if not w.get('retiring')]
    asked = []
    for worker in workers:
        ctl, lock = worker.get('ctl'), worker.get('ctl_lock')
        if ctl is None or lock is None or not lock.acquire(blocking=False):
            continue
        try:
            while ctl.poll(0):
                _drain_one(worker, ctl.recv())
            if not worker.get('peak_rss_pending'):
                _wp()._send_status_ask(worker, ctl)
                asked.append((worker, True))
            elif recent_s is not None and _wp().time.monotonic() - worker.get('status_asked', 0.0) <= recent_s:
                asked.append((worker, False))
        except (OSError, EOFError, ValueError):
            pass  # Sampling never retires a busy lane's cooperative control channel.
        finally:
            lock.release()
    return asked


def _record_pss(w):
    roots = _worker_roots(w)
    if w.get('private'):
        return None  # A private peak-RSS report is never represented as a PSS sample.
    values = [_wp()._worker_shared_mem(p) for p in roots]
    return sum(values) if all(p is not None for p in values) else None




def _lane_pid(lane: dict) -> Optional[int]:
    try:
        return int(lane["worker"]["proc"].pid)
    except (KeyError, TypeError, AttributeError, ValueError):
        return None


def _lane_bytes(lane: dict, sizes: Optional[dict]) -> int:
    """The lane's worker's PSS from ``sizes`` (_exact_sizes) when that very worker was measured,
    else its VmRSS. It is also what a victim is credited: the PSS of the workers a sweep retires
    is at least what they free (a page they share with a worker left stays, and moves its share
    there), so the sweep can stop short of the budget, and the next one measures again, but it
    never retires a worker it did not need to (a credit of private bytes did)."""
    got = sizes["workers"].get(_lane_pid(lane)) if sizes else None
    return _wp()._worker_rss_bytes(lane) if got is None else got


def _exact_sizes(srv) -> Optional[dict]:
    """``{"workers": {pid: PSS}, "zygote": (pid, PSS) or None}`` for the live
    workers and the zygote, measured outside ``_lanes_lock`` and only when their VmRSS with the
    zygote's passes the budget; None when it does not, or once the serve is closing. Each figure
    names the process it was read from, so a worker replaced or a zygote retired meanwhile is
    judged by its VmRSS (or not at all), never by a departed process's PSS. VmRSS counts the pages
    each zygote fork shares once per worker, so past the cheap bound it overstated the room taken,
    and a second megakernel lane's build retired the warm inline SASS worker: the next patch forked
    a fresh one and took 12-16 s more."""
    if getattr(srv, "_closing", False):
        return None
    budget = _wp()._worker_mem_budget_bytes()
    if budget <= 0:
        return None
    with srv._lanes_lock:
        live = _live_lanes(srv._lanes)
        if sum(_wp()._worker_rss_bytes(ln) for ln in live) + _zygote.rss_bytes(srv) <= budget:
            return None
        records = [ln['worker'] for ln in live if _lane_pid(ln) is not None]
    workers: dict = {}
    for w in records:
        pid = w['proc'].pid
        got = _record_pss(w)
        if got is not None:
            workers[pid] = got
    return {"workers": workers, "zygote": _zygote.shared_mem(srv)}


def _retire_why(capped: bool, excess: int, stale: bool, idle_s: float, lane: dict,
                sizes: Optional[dict], parts: Optional[dict] = None) -> str:
    """Why the reaper retires an idle lane's worker, for the serve's log: over the worker cap, over the
    memory budget or short of the cgroup's free room (by how much, and whether this worker counted by
    PSS or VmRSS), stale, or several of them, so a log can tell budget churn from the idle timer."""
    why = []
    if capped:
        why.append("over the worker cap of %d" % _wp()._max_workers())
    if excess > 0:
        got = sizes["workers"].get(_lane_pid(lane)) if sizes else None
        rss = _wp()._worker_rss_bytes(lane) / 2**30
        metric = "peak RSS" if (lane.get('worker') or {}).get('private') else "VmRSS"
        mine = ("this worker counted by PSS %.2f GB (VmRSS %.2f GB)" % (got / 2**30, rss)
                if got is not None else "this worker counted by %s %.2f GB" % (metric, rss))
        if parts and parts.get("cgroup", 0) > parts.get("budget", 0):
            why.append("the cgroup's free room is %.2f GB short; %s" % (excess / 2**30, mine))
        else:
            why.append("over the memory budget by %.2f GB of %.2f GB; %s"
                       % (excess / 2**30, _wp()._worker_mem_budget_bytes() / 2**30, mine))
    if stale:
        why.append("stale, unused for %.0f s" % idle_s)
    return "idle: " + "; ".join(why)


def _usable(lane: dict, w: Optional[dict]) -> bool:
    """Whether ``w`` may take ``lane``'s next op: it is alive and, on a guest lane, younger than
    guest_build.LAST_BUILD_AGE_S, so no build starts on a guest worker that old. On a guest arch lane it also
    still has its pipe: one whose retire closed it but which outlived its kill (_retire_worker) can serve nothing."""
    if w is None or not w["proc"].is_alive():
        return False
    key = lane.get("key")
    if key not in GUEST_LANES:
        return True
    from .guest_build import LAST_BUILD_AGE_S
    if key in GUEST_ARCH_LANES and getattr(w.get("conn"), "closed", False):
        return False
    return _wp().time.monotonic() - w.get("born", 0.0) < LAST_BUILD_AGE_S


def _live_lanes(lanes: dict) -> List[dict]:
    """The lanes whose worker is alive; the caller holds ``_lanes_lock``."""
    return [ln for ln in lanes.values()
            if ln.get("worker") is not None and ln["worker"]["proc"].is_alive()]


def _worker_bytes_over_budget(live: List[dict], extra: int = 0, freed: int = 0,
                              sizes: Optional[dict] = None,
                              zygote_pid: Optional[int] = None,
                              parts: Optional[dict] = None, pending: int = 0) -> int:
    """Bytes by which the live workers, and ``extra`` (the zygote), exceed the budget (<=0 =
    under). ``freed`` is what a process about to stop (a retired zygote) still holds in the
    cgroup's count. ``sizes`` (_exact_sizes) replaces VmRSS with PSS for each worker it measured,
    and for the zygote when that is still ``zygote_pid`` and ``extra``, read just now, still sees
    it: a zygote that failed after its pid was read counts nothing. ``parts``, when
    given, gets the two terms: ``budget`` (the workers over the budget) and ``cgroup`` (the
    cgroup's free room short of its share), so a log can say which one retired a worker."""
    budget = _wp()._worker_mem_budget_bytes()
    if budget <= 0:
        return 0
    z = sizes.get("zygote") if sizes else None
    zygote = extra
    if z is not None and zygote_pid is not None and extra > 0:
        by_pid = getattr(z, "by_pid", None)
        current = zygote_pid if isinstance(zygote_pid, tuple) else (zygote_pid,)
        if by_pid is not None and all(pid in by_pid for pid in current):
            zygote = sum(by_pid[pid] for pid in current)
        elif z[0] == zygote_pid:
            zygote = z[1]
    used = _person_cgroups.charged() if _wp()._PERSON_CAP else None
    if used is not None:
        # a person's serve in a cgroup of its own: what the kernel charges it. Each of its forks reports
        # a peak RSS that holds its template's 1.4 GB again, so their sum put a person with two workers
        # at 6-8 GB against a 4 GiB budget while the cgroup was charged 1.2-2.6 GB, and the restart
        # warm-up never had room
        over = used + pending - budget
    else:
        over = sum(_lane_bytes(ln, sizes) for ln in live) + zygote + pending - budget
    pressure = _wp()._cgroup_pressure_bytes() - freed
    if parts is not None:
        parts.update(budget=over, cgroup=pressure)
    return max(over, pressure)


_LANE_IDLE_REAP_S = 900.0
_PERSON_IDLE_REAP_S = 300.0
# A phased build counts as at work this long from its reply, or from the answer of the last collect that put it back
# for a retry, while no collect has taken it from its worker (note_phase_b, parked_builds): a slow proof is protected,
# and one its page never collects lapses. Its worker closes it sooner, once it is phased._MAX_LIVE_AGE_S past its
# park or that put-back, each of which comes just before its reply, as the worker's next op starts
# (phased.reap_expired). So once a reply has recorded a build, no collect can take that build after this record lapses.
_PHASE_B_BOUND_S = 30 * 60.0
_ZYGOTE_IDLE_S = 7200.0


#: How long an idle warm worker is kept while the people's memory is pressed (design section 8: warm idle workers
#: are given up as memory is needed). It outlasts the gap between two steps of one action, so a worker is not
#: retired between a person's clicks. A box very busy on CPU alone keeps its workers, because warming them again
#: costs the CPU it is short of and slows the person's next edit.
_PRESSED_KEEP_S = 10.0

#: How long past the byte budget the reap keeps the idle inline-SASS worker a person used most recently, counted from
#: their last use of it (_person_used, _held_lane): a person who comes back to that kernel within it meets a warm
#: worker, where a cold one cost an inline-SASS patch 1.7 s of scheduler load.
_HOLD_S = 600.0


def _idle_keep_s(srv) -> float:
    """How long an idle worker is kept before the reap retires it: _PRESSED_KEEP_S while the personal front says
    the people's memory is pressed (srv.memory_pressed, personal_backend.take_pressure), else _lane_idle_reap_s().
    A worker that owes its person background work is kept either way (_owes_background_work)."""
    if getattr(srv, "memory_pressed", False):
        return _PRESSED_KEEP_S
    return _lane_idle_reap_s()


def _lane_idle_reap_s() -> float:
    """How long an idle worker may sit before it is retired for its memory (KSCOPE_WORKER_IDLE_REAP_S, 15 min on
    shared serves and 5 min on a person's capped serve): its replacement forks from the zygote while that lives."""
    default = _PERSON_IDLE_REAP_S if _wp()._PERSON_CAP else _LANE_IDLE_REAP_S
    raw = os.environ.get("KSCOPE_WORKER_IDLE_REAP_S")
    if not raw:
        return default
    try:
        return max(30.0, float(raw))
    except ValueError:
        return default


#: how long the reaper waits in all for the workers' status answers it just asked for (they come in
#: milliseconds from an idle worker's control thread)
_REAP_ASK_WAIT_S = 1.0


def _person_used(lane: dict) -> float:
    """When a person last used the lane's worker: the end of the last op a person ran on the lane
    (lanes.py:_free_lane) or of their opening its kernel's SASS editor (kick_edit_warm), or 0.0 when none has. An
    agent's op, a warm-up and a background prewarm never move it, so none of them makes a worker look recently
    used: the reap orders its victims by it, least recently used
    first."""
    return lane.get("person_last", 0.0)


def _live_phase_b(book: dict) -> dict:
    """``book``, the serve's record of its parked phased builds (note_phase_b), less each build whose worker has
    ended or whose _PHASE_B_BOUND_S has passed. The caller holds the serve's _lanes_lock."""
    now = _wp().time.monotonic()
    for token, (proc, started, _kernel) in list(book.items()):
        try:
            alive = proc.is_alive()
        except ValueError:                  # its handle is closed: the worker was retired
            alive = False
        if not alive or now - started > _PHASE_B_BOUND_S:
            del book[token]
    return book


def _owes_background_work(lane: dict, now: float) -> bool:
    """Whether the lane's worker may still run work for its person after its last op
    (serve/background_work.py). An answer that said a hold was out protects the worker until that hold
    would have been out for background_work.STUCK_S, whether or not the worker answers again or keeps its
    control channel. Otherwise a worker that can answer and has no word from after its last op
    (_unsure) owes, for at most STUCK_S after that op. A worker with no control channel and no word is
    judged as before the count."""
    w = lane.get("worker") or {}
    seen = w.get("background")
    if seen is not None and seen.held > 0 and now - seen.asked + seen.held_s <= background_work.STUCK_S:
        return True
    # a lapsed answer of work out says nothing of an op since it
    return _unsure(lane) and now - lane.get("last", now) <= background_work.STUCK_S


def _lane_marker(srv, lane: dict, test) -> bool:
    """``test(workdir, name)`` on the pending build marker of the lane's kernel, or False for a lane that
    serves no kernel, a side lane (which never parks a build), or a test that raises."""
    nm = _lane_artifact(lane["key"])
    if nm is None or lane["key"].endswith(_SIDE_LANE_SUFFIXES):
        return False
    try:
        return test(srv.lane_workdir(lane), nm)
    except Exception:
        return False


def _unsure(lane: dict) -> bool:
    """Whether the lane's worker can answer but has given no word on its background work from after its
    last op: no answer yet, or one asked for before the op ended. A parked build's lane drops its answer
    (_reap_pass), since an early run takes its hold after the phase-A reply."""
    w = lane.get("worker") or {}
    seen = w.get("background")
    return w.get("ctl") is not None and (seen is None or seen.asked <= lane.get("last", 0.0))


def _owners_own_serve(srv) -> bool:
    """Whether ``srv`` is its owner's own serve: one person's alone (principal.one_person: not public, and behind no
    gateway or door that may sign several people), and neither a person's serve, whose cgroup the people's front
    shares out (a person's serve holds no worker past its budget), nor a personal front."""
    from .principal import one_person
    return (getattr(srv, "person", None) is None and _wp()._PERSON_CAP is None
            and getattr(srv, "retention", "shared") == "shared" and one_person(srv))


def _inline_sass_lane(key: str) -> bool:
    """Whether ``key`` is an artifact's own lane, whose worker runs its inline-SASS patches: none of its side lanes
    (#run, #check, #page) and no project's lane, which never patches (_open_warm), though a #page lane and a
    project's lane warm as fully (op_worker._prewarm_profile)."""
    return key.startswith("artifact:") and not key.endswith(_SIDE_LANE_SUFFIXES)


def _held_lane(srv, idle: List[dict], now: float, over: int, shed: int, sizes: Optional[dict],
               pending: int = 0, growing: Optional[dict] = None) -> Optional[dict]:
    """The idle lane whose worker this reap pass keeps past the byte budget, or None.
    Only the owner's own serve holds one (_owners_own_serve). Of the idle workers of artifacts' own
    lanes (_inline_sass_lane), it is the one a person used most recently (_person_used), while that use is under
    _HOLD_S old and the worker is not stale (_idle_keep_s). It holds off the byte budget alone, and only while
    nothing else asks for memory: none on a shed (``shed``) or over the worker-count cap (``over``, the shed
    included), and none unless a warm worker could still start for the memory, as _warm_room asks it: the box has
    two warm workers' worth free (_box_short_of_warm_room) and the cgroup its free share with one more
    (_cgroup_short_bytes, whatever KSCOPE_WORKER_MEM_BUDGET_GB says). The serve then passes its budget by that
    worker's bytes and by nothing else (_reap_pass), so none whose own bytes (``sizes``, _lane_bytes) pass the whole
    budget is held. No thread watches the hold: every reap judges it again, so once a hold ends, the next spawn's
    reap, shed or periodic sweep judges its worker like any other idle one, in the person's order (_person_used),
    as every retirement is judged. A warm-up about to load ``pending`` bytes more into
    ``growing``'s worker (_warm_room) asks for the hold with those bytes in: room beside them, and ``growing`` no
    bigger than the budget with them. Its idle time is still judged from its last op
    before the warm-up, so under an idle limit below _HOLD_S a warm-up may be refused that the reap after it would
    hold."""
    if shed > 0 or over > 0 or not _owners_own_serve(srv):
        return None
    used = [ln for ln in idle if _inline_sass_lane(ln["key"]) and _person_used(ln) > 0]
    if not used:
        return None
    ln = max(used, key=_person_used)
    if now - _person_used(ln) >= _wp()._HOLD_S or now - ln.get("last", now) > _idle_keep_s(srv):
        return None
    if _lane_bytes(ln, sizes) + (pending if ln is growing else 0) > _wp()._worker_mem_budget_bytes():
        return None
    if _box_short_of_warm_room(pending) or _wp()._cgroup_short_bytes(_WARM_WORKER_BYTES + pending) > 0:
        return None
    return ln


def _zygote_idle_s() -> float:
    """How long the zygote may sit unused before it retires (KSCOPE_ZYGOTE_IDLE_S, 2 h), never
    sooner than the workers: a reaped worker's replacement forks from it in about 0.06 s, where a
    new zygote warms for 7-11 s first."""
    try:
        z = float(os.environ.get("KSCOPE_ZYGOTE_IDLE_S", "7200") or _ZYGOTE_IDLE_S)
    except ValueError:
        z = _ZYGOTE_IDLE_S
    return max(z, _lane_idle_reap_s())
# The edit warm-up after an editor open looks for its lane free this long, holding nothing
# while it looks; giving up only costs the first check/apply its loads.
_EDIT_WARM_WAIT_S = 30.0
_EDIT_WARM_POLL_S = 0.25
# What a restart's inline-SASS warm-up leaves its lane worker holding: one warmed for
# demo_saxpy_fma held 786 MB PSS (1.34 GB RSS), its tool processes aside, on the dev serve
# (sm_120a).
_WARM_WORKER_BYTES = 1 << 30


def _box_short_of_warm_room(pending: int = 0) -> bool:
    """Whether the box has less than two warm workers' worth of memory free (rsi_core.speculate.mem_available, which
    reads 0 when it cannot tell), once ``pending`` bytes more are in use: a warm-up then loads no worker
    (_warm_room), and no worker is held past the byte budget (_held_lane)."""
    from rsi_core import speculate
    return speculate.mem_available() - pending < 2 * _WARM_WORKER_BYTES


def _warm_note(outcome: str, **facts) -> None:
    """A restart warm-up's step, kept for the person's receipt (inline_sass_warm.note)."""
    from .inline_sass_warm import note
    note(outcome, **facts)


def _warm_slot(inline_sass: bool) -> str:
    """The lane field that remembers a warm-up kick: the SASS editor's and a restart's inline-SASS
    warm-up each have their own, so a pending one never turns the other away."""
    return "inline_warm" if inline_sass else "edit_warm"
# The shutdown waits this long for a worker another path took off its lane to be retired
# by it, then retires what is left itself.
_SHUTDOWN_DETACHED_S = 15.0


def _warm_refusal(z) -> str:
    """What _SpawnRefused says when a person's serve forked no worker from its warm parent ``z`` (None: it has none).
    WARM_UNAVAILABLE, which dispatch answers 429 busy and the front gives the count back for, only while the parent may
    still fork one: it warms, or one fork was refused (the tasks cap: Zygote.fork returns None and the parent stays).
    A failed parent, or a box whose warm parent is off, forks none for the life of the serve, since a person's parent
    is inherited and never replaced (zygote.take_idle), so either is a fault, answered 500 internal with the count
    spent, as before the busy answer: never "press it again" for good."""
    if z is None and not (_zygote.enabled() and _zygote._pidfd.available()):
        return "personal_warm_parent_off"
    if z is not None and z.state == "failed":
        return "personal_warm_parent_failed"
    return WARM_UNAVAILABLE

