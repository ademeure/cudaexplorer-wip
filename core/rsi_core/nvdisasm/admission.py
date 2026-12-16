"""Admission: the box-wide flock slots, cancellation, and what a thread's last call cost."""
from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import os
import sys
import threading
import time

from rsi_core import proc as _proc
from rsi_core import spans as _spans

from . import nvbinary


_line = threading.local()


_cancel = threading.local()     # this thread's cancel event (cancelled_by), or none


_answer = threading.local()     # how this thread's last disasm() call was answered (answered_by)


_spent = threading.local()      # this thread's ms waiting for and running nvdisasm, by span name (thread_ms)


_held: set = set()              # slot descriptors this process holds


# ---- admission: box-wide flock slots, one reserved for a person waiting ------------------------

@contextlib.contextmanager
def interactive(on: bool = True):
    """This thread's calls are for a person waiting: try the reserved slot first (whatever
    NVDISASM_PRIORITY says, so a thread outliving its request keeps the request's line)."""
    old = getattr(_line, "on", None)
    _line.on = on
    try:
        yield
    finally:
        _line.on = old


@contextlib.contextmanager
def cancelled_by(event):
    """This thread's calls stop when ``event`` (a threading.Event, or any object whose is_set() says
    so) is set: a wait for a slot or for another call of the same input ends, and a running nvdisasm
    is killed and reaped, each raising Cancelled. Set before a call, the call
    raises before it spawns. With no event (the default) nothing here changes how a call runs."""
    old = getattr(_cancel, "event", None)
    _cancel.event = event
    try:
        yield
    finally:
        _cancel.event = old


def cancel_event():
    """The calling thread's cancel event (cancelled_by), set or not, or None: what a thread that does
    part of this call's work takes with it."""
    return getattr(_cancel, "event", None)


def _cancelled():
    """The calling thread's cancel event when it is set, else None."""
    ev = getattr(_cancel, "event", None)
    return ev if ev is not None and ev.is_set() else None


def is_interactive() -> bool:
    on = getattr(_line, "on", None)
    if on is None:
        return os.environ.get("NVDISASM_PRIORITY", "").strip().lower() == "interactive"
    return bool(on)


def _box_dir() -> str:
    return os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/nvdisasm-{os.getuid()}"


def slot_dir() -> str:
    """Where this process's nvdisasm slot files live: $NVDISASM_SLOT_DIR, a process tree's own pool
    (a corpus campaign's, so it neither waits behind the live serve nor starves it), else the box's
    ($XDG_RUNTIME_DIR, else /tmp/nvdisasm-<uid>). A bounded cgroup's tokens always stay in the
    box's directory, because the bound they hold is the cgroup's, whichever pool its processes use."""
    return os.environ.get("NVDISASM_SLOT_DIR") or _box_dir()


def slots() -> int:
    """How many nvdisasm this process may run at once: one per 4 GiB of MemAvailable (at most half
    the container's bound, rsi_core.proc.container_memory_bound, so a container is not read as its
    host), 2..8; $NVDISASM_SLOTS overrides."""
    return _slots(bounded=True)


def box_slots() -> int:
    """How many slot names every process sharing the slot directory polls: :func:`slots`, but a
    memory bound below the cgroup namespace's root (a systemd unit's MemoryMax on a host) bounds only
    that cgroup (:func:`_slot`'s tokens), because the directory is the host's. A process at its
    namespace's root (a container) or one that cannot read /proc/self/cgroup keeps the bound, as
    every process sharing its directory has it. $NVDISASM_SLOTS sets both counts."""
    if os.environ.get("NVDISASM_SLOTS", "").strip():
        return slots()
    path = _cgroup_path()
    if path in (None, "/"):
        return slots()
    # A bound on the namespace's root is a container's, shared by every process under it;
    # a tighter child under it bounds only its own cgroup, through its tokens.
    root = [lim for d, lim in _bounded_levels(path) if d == "/"]
    return _slot_count(_avail_gb(), root[0]) if root else _slots(bounded=False)


def _cgroup_path():
    """This process's cgroup v2 path, or None when /proc/self/cgroup names none or does not read."""
    try:
        with open("/proc/self/cgroup") as f:
            return next((ln.split(":", 2)[2].strip() for ln in f if ln.startswith("0::")), None)
    except (OSError, IndexError):
        return None


def _bounded_levels(path):
    """``(cgroup, its tightest memory.max or memory.high)`` for each level of ``path`` (this process's
    cgroup v2 path) that has one, innermost first; empty when none reads."""
    out, d = [], path
    if not d or not d.startswith("/"):
        return out
    while True:
        lims = []
        # through rsi_core.proc, which maps a subtree mount and systemd's hybrid layout
        where = _proc.cgroup_v2_dir(d)
        for f in ("memory.max", "memory.high") if where else ():
            try:
                with open(os.path.join(where, f)) as fh:
                    lims.append(int(fh.read().strip()))
            except (OSError, ValueError):
                continue
        if lims:
            out.append((d, min(lims)))
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    return out


def _token_pools(n: int, own: int) -> list:
    """The token names a shared slot needs, one pool per bounded cgroup on this process's path whose
    own count is under the box's ``n``, innermost first: as many tokens as main's prefix gave that
    bound (its count less the reserved slot it carved out above 2). Every process under one bound
    shares its pool however its leaves split, and a tighter child keeps its parent's bound too."""
    def pool(where, k):
        tag = hashlib.sha256(where.encode()).hexdigest()[:12]
        return [f"nvdisasm.cgslot.{tag}.{i}" for i in range(k - 1 if k > 2 else k)]
    path = _cgroup_path()
    pools = []
    for where, lim in _bounded_levels(path):
        k = _slot_count(_avail_gb(), lim)
        if k < n:
            pools.append(pool(where, k))
    # a bound no level names (RSI_MEMORY_MAX, files that do not read) still bounds this cgroup
    return pools or [pool(path or "", own)]


def _flock_any(base, names):
    """The descriptor of the first of ``names`` this call could flock now, else None."""
    for name in names:
        # read-only: a flock needs no write access. A person's serve has a slot directory of its
        # own (lineinfo_split/toolbox.py:confine_workspace), which that person can write: a FIFO or
        # a link put there must neither block this open nor lead it elsewhere
        cand = os.open(os.path.join(base, name),
                       os.O_CREAT | os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(cand, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException as e:
            os.close(cand)
            if not isinstance(e, OSError) or e.errno not in (errno.EAGAIN, errno.EACCES):
                raise
        else:
            _held.add(cand)
            return cand
    return None


def _release(fd) -> None:
    _held.discard(fd)
    os.close(fd)                            # closing releases the flock


def _slots(bounded: bool) -> int:
    raw = os.environ.get("NVDISASM_SLOTS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    try:
        lim = _proc.container_memory_bound() if bounded else None
    except (OSError, ValueError):
        lim = None if sys.platform == "darwin" else 0
    return _slot_count(_avail_gb(), lim)


def _avail_gb() -> int:
    try:
        got = _proc.mem_available_bytes()
        if got is None:
            raise OSError("no MemAvailable")
        return got >> 30
    except (OSError, ValueError):
        if sys.platform == "darwin":        # no MemAvailable: half of RAM
            with contextlib.suppress(ValueError, OSError):
                return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // (2 << 30)
        return 0


def _slot_count(avail_gb: int, lim) -> int:
    """One slot per 4 GiB of MemAvailable, at most half the bound ``lim`` (bytes) when there is one, 2..8."""
    gb = avail_gb if lim is None else min(avail_gb, (lim // 2) >> 30)
    return max(2, min(8, gb // 4))


@contextlib.contextmanager
def _slot(timeout, wait=True):
    """Hold a box-wide slot; yield the budget left of `timeout` (admission + run share it).
    wait=False takes one only if one is free now, else _NotReady (an optional call never waits)."""
    began = time.monotonic()
    deadline = _proc.Deadline(timeout)      # a campaign PAUSE does not use it up
    fd, toks = None, []
    try:
        try:
            n, own = box_slots(), slots()
            reserved = 1 if n > 2 else 0
            shared = n - reserved
            base, box = slot_dir(), _box_dir()
            os.makedirs(base, exist_ok=True)
            # a process whose own count is 2 had no reserved slot on main, and its bound keeps it so
            mine = [f"nvdisasm.islot.{i}" for i in range(reserved)] if is_interactive() and own > 2 else []
            start = os.getpid() % shared
            names = [f"nvdisasm.slot.{(start + i) % shared}" for i in range(shared)]
            # Every caller polls the same shared names. A cgroup under a smaller bound than the box's
            # used to poll a prefix of them, which the whole box shared, and waited behind it.
            # Its bound now holds through tokens: a shared slot needs one from each bounded level's
            # pool, taken innermost first. Every caller takes them in strictly falling depth, so no two
            # wait on each other's in a cycle, and a tighter child's waiters hold only its own pool.
            pools = _token_pools(n, own) if own < n else []
            while fd is None:
                fd = _flock_any(base, mine)
                if fd is not None:
                    while toks:
                        _release(toks.pop())        # the reserved slot needs no token
                while fd is None and len(toks) < len(pools):
                    if box != base:
                        os.makedirs(box, exist_ok=True)
                    t = _flock_any(box, pools[len(toks)])
                    if t is None:
                        break
                    toks.append(t)
                if fd is None and len(toks) == len(pools):
                    fd = _flock_any(base, names)
                if fd is None:
                    if not wait:
                        raise _NotReady
                    if _cancelled() is not None:
                        raise nvbinary.Cancelled("cancelled while waiting for an nvdisasm slot")
                    left = deadline.left()
                    if left is not None and left <= 0:
                        _waited("nvdisasm:slot_wait", began)
                        raise nvbinary.Timeout("no nvdisasm slot freed before the deadline",
                                      tag="admission-timeout", timeout=timeout)
                    time.sleep(0.02 if left is None else min(0.02, left))
        except OSError as e:
            raise nvbinary.Unavailable(f"cannot establish the nvdisasm concurrency limit: {e}; check "
                              "NVDISASM_SLOT_DIR or XDG_RUNTIME_DIR and nvdisasm.slot.* permissions",
                              tag="admission") from e
        # a box-wide wait, shared by every process on it: an op's timings name it apart from the run
        # (a wait that timed out is reported as well, just before its Timeout)
        _waited("nvdisasm:slot_wait", began)
        left = deadline.left()
        if left is not None and left <= 0:
            raise nvbinary.Timeout("no nvdisasm slot freed before the deadline", tag="admission-timeout",
                          timeout=timeout)
        with _timed("nvdisasm:run"):
            yield left
    finally:
        for d in ([fd] if fd is not None else []) + toks:
            _release(d)


def answered_by() -> str | None:
    """How this thread's last disasm() call was answered: "run" when nvdisasm ran for it, "made"
    when its producer (``make``) answered it instead, "memo"
    when this process's memo (or an op's) held the listing, or an op's run it waited on handed it
    over, "store" when the store did, "failed" when nvdisasm ran but the call raised (it exited
    non-zero, was killed or cancelled, ran past a cap, printed error lines, or its input changed
    while it read it), and None when the call raised before nvdisasm started (no slot before the
    deadline, an input it could not open, a cancel) or this thread made none. A caller reports
    it, so a build can say which passes ran."""
    return getattr(_answer, "by", None)


def kept_listing() -> bool:
    """Whether this thread's last disasm() call could keep its listing in the store and this
    process's memo (cache_on when it began). A caller that keeps state of its own only where the
    door keeps listings asks this after its call rather than cache_on again, which in a serve
    owner's scope resolves four store paths (most of a gate's 0.05 to
    0.11 ms over main's on a memo hit)."""
    return getattr(_answer, "kept", False)


def thread_ms() -> dict[str, float]:
    """The ms this thread has spent in the door so far, by span name: waiting for a slot
    (``nvdisasm:slot_wait``), waiting for another call's run of the same input
    (``nvdisasm:same_input_wait``), running nvdisasm under a slot (``nvdisasm:run``), and reading and
    writing the listing store, its lock waits included (``nvdisasm:store_read``, ``nvdisasm:store_write``).
    The spans add these up over every thread of an op, so a caller that runs a pass on a thread of its own
    (the apply's oracle gate) reads its own share here once that thread's work is done."""
    return dict(getattr(_spent, "ms", None) or {})


def _spend(name: str, ms: float) -> None:
    totals = getattr(_spent, "ms", None)
    if totals is None:
        totals = _spent.ms = {}
    totals[name] = totals.get(name, 0.0) + ms


@contextlib.contextmanager
def _timed(name: str):
    """A door step, as an op's span and in this thread's totals."""
    began = time.monotonic()
    try:
        with _spans.span(name):
            yield
    finally:
        _spend(name, (time.monotonic() - began) * 1000.0)


def _waited(name: str, since: float) -> None:
    """A wait that began at ``since`` (time.monotonic), as an op's span and in this thread's totals."""
    ms = (time.monotonic() - since) * 1000.0
    _spans.add(name, ms)
    _spend(name, ms)


def _ran() -> None:
    _answer.by = "failed"       # nvdisasm ran for this call; the call's success makes it "run"


_CANCEL_POLL_S = 0.05   # how often a wait looks at a cancel event, as _run_cancellable does


class _NotReady(Exception):
    """A ready_only call that no fork-server decoder already running could take (_run_bytes)."""
