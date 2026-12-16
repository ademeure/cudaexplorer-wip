"""The GPU admission queues (FIFO ``GPUQueue``, two-line ``_PriorityGPUQueue``),
the lease shared with a co-tenant, and the ``gpu_queue`` job rows."""
import asyncio
import contextlib
import contextvars
import fcntl
import hashlib
import logging
import os
import threading
import time
from collections import defaultdict, deque

from kernelbox.mcp import auth
from kernelbox.mcp.gpu_broker import BrokerLease
from kernelbox.mcp.settings import env_value as _setting

log = logging.getLogger("kbox.mcp")

#: the wait a GPU queue or task-timeout refusal suggests before a retry; the
#: server keeps no cheap per-item time to scale it by the queue position
RETRY_AFTER_S = 30


class GPURefusal(RuntimeError):
    """A call refused or cut by the GPU queue or the task deadline. The text
    ends with one '(operator: ...)' sentence naming the knob; ``queued_id`` is
    the pollable submission id (None: nothing stays queued)."""

    _failure_code = "gpu_refusal"

    def __init__(self, message: str, *, queued_id: str | None = None,
                 retry_after_s: float = RETRY_AFTER_S):
        super().__init__(message)
        self.queued_id = queued_id
        self.retry_after_s = retry_after_s


def _in_batch_job() -> bool:
    """Whether this dispatch runs inside a submit_cubin_batch job. A blocking
    call's job (mcp/pending.py) is marked ``blocking`` and keeps a blocking
    call's rules, so detaching never extends its deadline."""
    from kernelbox import _progress
    cb = _progress.PROGRESS.get()
    return cb is not None and not getattr(cb, "blocking", False)


def _retry_advice(retry_after_s: float) -> str:
    if _in_batch_job():
        return (f"Submit it again in {retry_after_s:.0f} s "
                f"(submit_cubin_batch), then read batch_status.")
    return (f"Retry in {retry_after_s:.0f} s, or send it with "
            f"submit_cubin_batch and read batch_status: that waits in line "
            f"without holding your call open.")


class _AgentGPULimitExceeded(GPURefusal):
    """The per-agent cap, apart from a full queue: a full queue refunds the
    rate-limit token, this does not (a refund would let the agent re-hit the
    cap at once). ``all_people``: the person token's cap, which counts every
    person together (the GPU line for all people), whose refusal gives the
    token's own charge back but not the person's (sched._admit_gpu), and which
    refuses a person's submission before its job takes a slot in the job table
    (sched.refuse_while_line_full)."""

    _failure_code = "agent_gpu_limit_exceeded"

    def __init__(self, message: str, *, all_people: bool = False, **kw):
        super().__init__(message, **kw)
        self.all_people = all_people


_MAX_GPU_CONCURRENCY = 10


def _gpu_per_agent_cap_from_env(default: int = 4) -> int:
    value = _setting("gpu_per_agent_cap")
    if value < 1:
        raise ValueError(
            f"KBOX_MCP_GPU_PER_AGENT_CAP (or the legacy "
            f"KBOX_GPU_QUEUE_PER_AGENT_CAP, or --gpu-per-agent-cap) is {value}: "
            f"below 1 it would refuse every GPU request. Set it to 1 or more, "
            f"or unset it for the default (4).")
    return value


#: How long a caller keeps its place in line while none of its calls is sent again (:class:`_PlaceLine`).
#: KernelScope sends a waiting call again every 2 to 4 s (kbox_client.LINE_RETRY_S), so a caller silent this
#: long has stopped waiting.
LINE_KEEP_S = 15.0
#: How long after a call was last sent its place holds a free place for it (:class:`_PlaceLine`): longer than
#: KernelScope's pause between sends and the send itself, so a call still being sent keeps a place that frees for
#: it, and short enough that a caller that stopped sending leaves a free place empty no longer than this. Were
#: a place to hold a free place for all of LINE_KEEP_S, a hog's ids would keep dozens of such places ahead of every
#: newcomer, so each fair call would wait about 10 s while the GPU idled.
LINE_HOLD_S = 8.0

#: This request's call among the calls of its caller in a :class:`_PlaceLine` (:func:`set_line_call`); None: the
#: caller's one call. A job copies it from the request that starts it, so the job's admission names the same call.
_line_call_var: contextvars.ContextVar = contextvars.ContextVar("kbox_line_call", default=None)


def _hash_call_value(h, obj) -> None:
    """Stream typed, length-prefixed value bytes into ``h`` without materializing repr(obj)."""
    if obj is None:
        h.update(b"N")
        return
    if isinstance(obj, bool):
        h.update(b"T" if obj else b"F")
        return
    if isinstance(obj, int):
        raw = str(obj).encode("ascii")
        h.update(b"I" + len(raw).to_bytes(8, "little"))
        h.update(raw)
        return
    if isinstance(obj, float):
        raw = repr(obj).encode("ascii")
        h.update(b"D" + len(raw).to_bytes(8, "little"))
        h.update(raw)
        return
    if isinstance(obj, str):
        raw = obj.encode("utf-8", errors="surrogatepass")
        h.update(b"S" + len(raw).to_bytes(8, "little"))
        h.update(raw)
        return
    if isinstance(obj, (bytes, bytearray, memoryview)):
        view = memoryview(obj)
        h.update(b"B" + view.nbytes.to_bytes(8, "little"))
        h.update(view if view.c_contiguous else view.tobytes())
        return
    if isinstance(obj, list):
        h.update(b"L" + len(obj).to_bytes(8, "little"))
        for item in obj:
            _hash_call_value(h, item)
        return
    if isinstance(obj, tuple):
        h.update(b"U" + len(obj).to_bytes(8, "little"))
        for item in obj:
            _hash_call_value(h, item)
        return
    if isinstance(obj, dict):
        items = []
        for k, v in obj.items():
            kh = hashlib.blake2b(digest_size=8)
            _hash_call_value(kh, k)
            vh = hashlib.blake2b(digest_size=8)
            _hash_call_value(vh, v)
            items.append((kh.digest(), vh.digest()))
        items.sort()
        h.update(b"M" + len(items).to_bytes(8, "little"))
        for kd, vd in items:
            h.update(kd)
            h.update(vd)
        return
    if isinstance(obj, (set, frozenset)):
        tag = b"Z" if isinstance(obj, frozenset) else b"E"
        sub = []
        for item in obj:
            sh = hashlib.blake2b(digest_size=8)
            _hash_call_value(sh, item)
            sub.append(sh.digest())
        sub.sort()
        h.update(tag + len(sub).to_bytes(8, "little"))
        for d in sub:
            h.update(d)
        return
    raw = f"{type(obj).__qualname__}:{obj!r}".encode("utf-8", errors="replace")
    h.update(b"R" + len(raw).to_bytes(8, "little"))
    h.update(raw)


def compute_line_call_digest(*args) -> bytes:
    """Compute the deterministic 8-byte call digest without touching the ContextVar."""
    h = hashlib.blake2b(digest_size=8)
    _hash_call_value(h, args)
    return h.digest()


def set_line_call(*args) -> None:
    """Name this request's call in the line (:class:`_PlaceLine`) by its tool and validated arguments ``args``,
    which each resend of the call repeats, so a resend keeps the call's place and another call of the same
    caller waits behind it. A tool names its call only once validation passed, so a call that validation
    refuses never takes or keeps a place (else a person resending an empty batch every 10 s
    would keep a place that its own refusal never gave up)."""
    _line_call_var.set(compute_line_call_digest(*args))


async def async_set_line_call(*args, cpu_pool=None, size_bytes: "int | None" = None) -> None:
    """Offload large call-identity hashing to ``cpu_pool`` and apply to this task's ContextVar."""
    if cpu_pool is None or getattr(cpu_pool, "_closed", False):
        _line_call_var.set(compute_line_call_digest(*args))
        return
    from kernelbox.mcp.cpu_pool import approx_payload_bytes
    est = approx_payload_bytes(args) if size_bytes is None else size_bytes
    digest = await cpu_pool.run_if_large(est, compute_line_call_digest, *args)
    _line_call_var.set(digest)


class _PlaceLine:
    """The callers waiting for a place, in one line for every room a person's call can be refused for, the GPU
    line for all people and the job table (batch_jobs.py), so a caller keeps one place in the order it joined
    whichever room refuses it, and a place that frees goes to the caller that has waited
    longest. A caller is its (agent, sub-client) pair, which each of its resends carries, so a resend
    keeps its place and a fresh sub-client id joins at the back. Each caller has one place however many calls
    it has waiting (the GPU priority design note): its oldest call is judged at its place, and a newer
    one behind that call and every other place, so the line serves people in turn, not calls.

    A room judges a call with the places it has free (:meth:`turn`). The call is let in while fewer places ahead
    of it hold one: a place holds one only for the room its oldest call waits for, and only while that call was
    sent within ``hold_s``, so a call waiting for a slot in the job table holds no free GPU place, and a caller
    that stopped sending holds a place at most that long. A refused call keeps its caller's place while one of
    its calls is sent again within ``keep_s``. A call let in keeps the place while it goes on to the next room
    (``after``), and gives it up once it is admitted to the GPU or ends before that (:meth:`done`), after which
    its caller's other calls wait at the back."""

    def __init__(self, keep_s: float = LINE_KEEP_S, hold_s: float = LINE_HOLD_S):
        self.keep_s, self.hold_s = keep_s, hold_s
        # caller -> {call: [the room it waits for, when it was last sent]}: callers in the order they joined (one
        # its place served goes to the back), each one's calls oldest first
        self._places: dict = {}

    def _head(self, calls: dict, now: float):
        """(call, the room it waits for) of the oldest of one caller's ``calls`` sent within ``hold_s``, which its
        place serves, else None. A call can be None itself (:data:`_line_call_var`), hence the pair."""
        return next(((k, room) for k, (room, seen) in calls.items() if now - seen <= self.hold_s), None)

    def turn(self, caller: tuple, call, room: str, free: int, now: float, *, after=None, first=None) -> int:
        """0 when ``call`` of ``caller`` may take one of the ``free`` places of ``room`` now: it then waits in its
        caller's place for the room ``after`` (its admission to the GPU), or with no ``after`` leaves the line.
        Else its number in line (1: the next): it waits for ``room``, its caller joining at the back when it had
        no place. ``first(c)``: whether caller ``c`` goes ahead of every caller for whom it is false, in the same
        order among themselves (the job table puts callers that hold no unread result first); None keeps the
        order alone."""
        for c in list(self._places):
            calls = self._places[c]
            for k in [k for k, (_room, seen) in calls.items() if now - seen > self.keep_s]:
                del calls[k]
            if not calls:
                del self._places[c]
        mine = self._places.get(caller, {})
        older = list(mine)[:list(mine).index(call)] if call in mine else list(mine)
        own = sum(1 for k in older if now - mine[k][1] <= self.hold_s)

        def holds_here(calls) -> bool:
            head = self._head(calls, now)
            return head is not None and head[1] == room
        holding = [c for c, calls in self._places.items() if c != caller and holds_here(calls)]
        if own:
            ahead = own + len(holding)       # behind its caller's older calls, after every other place
        else:
            group = (lambda c: 0) if first is None else (lambda c: 0 if first(c) else 1)
            order = {c: i for i, c in enumerate(self._places)}
            at = (group(caller), order.get(caller, len(order)))
            ahead = sum(1 for c in holding if (group(c), order[c]) < at)
        if ahead < free:
            if after is None:
                self.done(caller, call, now)
            else:
                self._places.setdefault(caller, {})[call] = [after, now]
            return 0
        self._places.setdefault(caller, {})[call] = [room, now]     # a resend keeps its caller's first place
        return ahead + 1

    def done(self, caller: tuple, call, now: float | None = None) -> None:
        """``call`` of ``caller`` was admitted to the GPU or ended before it, so it waits for nothing more. When it
        was the call its caller's place served, the caller's other calls go to the back of the line, so each caller
        is served in turn. ``now``: this module's clock when None. Were all of a caller's calls
        to share one entry, which the first one admitted removed, a call that had waited longest would lose its place to a
        newer one of the same caller."""
        now = time.monotonic() if now is None else now
        calls = self._places.get(caller)
        if calls is None or call not in calls:
            return
        head = self._head(calls, now)
        served = head is None or head[0] == call
        del calls[call]
        if not calls:
            del self._places[caller]
        elif served:
            self._places[caller] = self._places.pop(caller)


def _line_caller(agent_id: str) -> tuple:
    """This request as a caller of a :class:`_PlaceLine`: ``agent_id``, and its sub-client when that agent is the
    request's own token."""
    return agent_id, (auth._client_sub_var.get() if agent_id == auth.agent_id_var.get() else None)


def _check_queue_admission(q, agent_id: str, requeue: bool) -> None:
    """The per-agent cap and max_depth of both queues. Admins bypass the cap, but
    never a studio's token (one KernelScope serve for many users: capped at
    KBOX_MCP_STUDIO_GPU_CAP at any tier); max_depth holds every caller; a
    ``requeue`` (a preempted job's re-admission) is exempt from both. A person's call
    let in gives up its place in the line here (:func:`_check_agent_cap`), whether
    max_depth then admits it or not."""
    if _check_agent_cap(q, agent_id, requeue):
        q._people_line.done(_line_caller(agent_id), _line_call_var.get())
    depth = q._admission_depth(agent_id)
    if not requeue and depth >= q._max_depth:
        raise GPURefusal(
            f"GPU queue full ({depth} waiting; the cap is {q._max_depth}). The "
            f"GPU was busy: this call was not queued. Poll "
            f"gpu_queue() for the depth and who holds the GPU. "
            f"{_retry_advice(RETRY_AFTER_S)} "
            f"(operator: KBOX_MCP_MAX_QUEUE sets the cap.)")


def _check_agent_cap(q, agent_id: str, requeue: bool) -> bool:
    """The per-agent cap of :func:`_check_queue_admission`, which a person's submission also meets
    before its job is made (sched.refuse_while_line_full). Under the person token the cap is the GPU
    line for all people, and a place in it that frees goes to the person who has waited longest for
    one (``q._people_line``), never to whichever call comes first. -> whether that line let
    the call in, which then keeps its place until its admission."""
    studio_cap = auth._studio_cap_var.get()
    try:
        is_admin = auth._is_admin() and studio_cap is None
    except Exception:
        is_admin = False
    cap = studio_cap or q._per_agent_cap
    capped = not requeue and not is_admin
    in_flight = q._agent_in_flight(agent_id) if capped else 0
    if capped and not studio_cap and auth._is_person():
        # every person shares the person token, so its count is everyone's, not theirs, and they
        # may have none of those runs to cancel
        place = q._people_line.turn(_line_caller(agent_id), _line_call_var.get(), "gpu", cap - in_flight,
                                    time.monotonic(), after="gpu")
        if not place:
            return True
        held = "" if in_flight >= cap else (
            f" Its {cap - in_flight} free place(s) are held for calls that have waited longer.")
        raise _AgentGPULimitExceeded(
            f"Per-agent GPU cap exceeded for '{agent_id}' (cap={cap}): the GPU line for all people "
            f"on this machine is full, as everyone together has {in_flight} GPU request(s) running "
            f"or waiting; this one was not queued.{held} It is number {place} in line for a place, "
            f"and keeps its place in line while it is sent again within {q._people_line.keep_s:.0f} s. "
            f"(operator: KBOX_MCP_GPU_PER_AGENT_CAP sets the cap.)", all_people=True)
    if capped and in_flight >= cap:
        who, knob = (("this studio's users together have", "KBOX_MCP_STUDIO_GPU_CAP")
                     if studio_cap else ("you have", "KBOX_MCP_GPU_PER_AGENT_CAP"))
        advice = (f"Cancel one of yours with gpu_queue_cancel {{id}}, where id is "
                  f"a gpu_queue() row with cancellable: true unless the operator hid "
                  f"the queue (in KernelScope, press Cancel on your row in the GPU "
                  f"chip's queue), or wait for one to finish. One run_cubin_batch "
                  f"call runs many items in a single slot. "
                  f"{_retry_advice(RETRY_AFTER_S)}")
        raise _AgentGPULimitExceeded(
            f"Per-agent GPU cap exceeded for '{agent_id}' "
            f"(cap={cap}): {who} {in_flight} GPU "
            f"request(s) running or waiting; this one was not queued. "
            f"{advice} (operator: {knob} sets the cap.)")
    return False


def _check_person_share(rows, row: dict, cap: int | None) -> None:
    """A person's share inside its token's caps: one person, a person-tier sub-client, may
    have at most ``cap`` GPU jobs running or waiting. Its jobs are its open ``_GpuJobs`` rows, so
    parked and stopping ones count too, as they still hold the GPU or a place; ``row`` is the one
    about to open. Every person shares one token, so without a share a few people would fill the
    token's caps for everyone. A preempted job's requeue opens no row, so it is never refused here;
    nor is any other caller, or a table built with no ``cap``."""
    if cap is None or row["client"] is None or not auth._is_person():
        return
    mine = sum(1 for r in rows if r["agent"] == row["agent"] and r.get("client") == row["client"])
    if mine >= cap:
        jobs = "GPU job" if mine == 1 else "GPU jobs"
        raise _AgentGPULimitExceeded(
            f"GPU limit per person reached (limit={cap}): you already have {mine} {jobs} running "
            f"or waiting on this shared machine, and {cap} is the limit per person, so this one "
            f"was not queued. Wait for one of them to finish, or cancel one in the GPU queue: "
            f"gpu_queue_cancel {{id}}, where id is a gpu_queue() row with cancellable: true (in "
            f"KernelScope, press Cancel on your row in the GPU chip's queue). Your own Modal GPU "
            f"has no such limit. (operator: KBOX_MCP_PERSON_GPU_CAP sets the limit per person.)")


async def _tracked_queue_wait(q, agent_id: str, acquire_awaitable):
    """Count the caller as waiting while it is parked; zero entries are evicted
    so agent-id churn cannot grow the dict."""
    q._waiting += 1
    q._waiting_per_agent[agent_id] += 1
    try:
        return await acquire_awaitable
    finally:
        q._waiting -= 1
        q._waiting_per_agent[agent_id] = max(
            0, q._waiting_per_agent[agent_id] - 1)
        if q._waiting_per_agent[agent_id] == 0:
            del q._waiting_per_agent[agent_id]


class _QueueBase:
    """The bookkeeping both GPU queues share; subclasses supply the slot
    mechanism (``acquire``/``release``) and ``_active_count``/``_active_snapshot``.

    ``per_type`` (Modal: KBOX_MODAL_GPU_MAX_CONTAINERS) caps the calls of one GPU type: an
    ``acquire`` that names a ``gpu_type`` waits, holding no slot, while that many calls of the type
    hold a place, and its place is given back by ``release_type``, not by ``release``, so a call
    that gives its slot up for a while (a parked job) keeps its type."""

    def __init__(self, *, concurrency, max_depth, per_agent_cap, pool_size=None, per_type=None):
        self.per_type = per_type
        self._concurrency = concurrency
        # the waiting pool's size: the GPU concurrency, which the priority queue's slots may not be
        self._pool_size = concurrency if pool_size is None else pool_size
        self._max_depth = max_depth
        if per_agent_cap is None:
            per_agent_cap = _gpu_per_agent_cap_from_env()
        self._per_agent_cap = per_agent_cap
        self._waiting = 0
        self._waiting_per_agent: dict[str, int] = defaultdict(int)
        # submit_cubin_batch jobs that gave their slot back while Modal has them on no GPU
        # (sched._wait_parked), per agent, at most ``_pool_size`` in all
        self._parked: dict[str, int] = defaultdict(int)
        # the persons' calls waiting for a place in the GPU line for all people (_check_agent_cap), in the one
        # line the server's job table orders its slots by too (state.py hands this queue the table's)
        self._people_line = _PlaceLine()
        self._total_served = 0

    def _active_count(self, agent_id: str) -> int:
        raise NotImplementedError

    def _active_snapshot(self) -> dict:
        raise NotImplementedError

    def type_busy(self, gpu_type: str) -> bool:
        raise NotImplementedError

    def release_type(self, gpu_type: str) -> None:
        raise NotImplementedError

    def _agent_in_flight(self, agent_id: str) -> int:
        """Its running, waiting and parked calls: a parked job's Modal call is still live, so it
        counts against the per-agent and studio caps until it ends."""
        return (self._active_count(agent_id) +
                self._waiting_per_agent.get(agent_id, 0) +
                self._parked.get(agent_id, 0))

    def has_waiters(self) -> bool:
        """Whether a call waits for a GPU slot, so the next slot freed goes to it."""
        return self._waiting > 0

    def _admission_depth(self, agent_id: str) -> int:
        """Waiters counted against ``max_depth`` for this caller: all of them
        on the one-line FIFO queue."""
        return self._waiting

    def park(self, agent_id: str) -> bool:
        """Take a place in the waiting pool, which holds at most ``_pool_size`` jobs, for a
        job whose caller then releases its slot. -> False when the pool is full."""
        if sum(self._parked.values()) >= self._pool_size:
            return False
        self._parked[agent_id] += 1
        return True

    def unpark(self, agent_id: str) -> None:
        """A parked job's dispatch has really ended."""
        self._parked[agent_id] -= 1
        if self._parked[agent_id] <= 0:
            del self._parked[agent_id]

    async def _acquire_admitted(self, agent_id: str, requeue: bool,
                                make_awaitable):
        # A factory, so a refused caller never creates a coroutine it would leak unawaited.
        _check_queue_admission(self, agent_id, requeue)
        return await _tracked_queue_wait(self, agent_id, make_awaitable())

    @property
    def status(self) -> dict:
        waiting = self._waiting
        active_snapshot = self._active_snapshot()
        total_served = self._total_served
        return {
            "concurrency": self._concurrency,
            "max_queue_depth": self._max_depth,
            "per_agent_cap": self._per_agent_cap,
            "waiting": waiting,
            "active": active_snapshot,
            "total_served": total_served,
            # only while a job is parked, so an idle queue's status reads as before
            **({"parked": dict(self._parked)} if self._parked else {}),
        }


class _GPULease:
    """Cooperative GPU handover with a lower-priority co-tenant (nanochat's
    ``GPUYield``). ``KBOX_GPU_LEASE`` names two files: ``.want`` is touched
    while any slot is held (the tenant drains and stays off until its mtime is
    zeroed or goes stale), and
    ``hold(wait=True)`` waits for the ``.busy`` flock the tenant holds while
    its kernels run. The wait is bounded (``KBOX_GPU_LEASE_DRAIN_MAX_S``):
    ``hold`` returns False when it ran out (``lease_undrained``)."""

    def __init__(self, path: str | None, drain_max_s: float = 10.0):
        self._held, self._beat, self._warned = 0, None, False
        self._handoff_until = 0.0  # until then .want stays asked for: a successor is taking it
        self._drain_max_s = drain_max_s
        self._want = self._busy = None
        if path:
            try:
                self._want = open(path + ".want", "a")
                self._busy = open(path + ".busy", "a")
            except OSError as exc:
                raise RuntimeError(
                    f"KBOX_GPU_LEASE={path!r}: cannot open {path}.want or "
                    f"{path}.busy ({exc}). Create that directory, writable "
                    f"by this server and the co-tenant, or unset "
                    f"KBOX_GPU_LEASE.") from exc

    def _utime(self, times=None) -> None:
        # Logged once, never raised into a GPU dispatch or its release.
        try:
            os.utime(self._want.fileno(), times)
        except OSError as exc:
            if not self._warned:
                self._warned = True
                log.warning("GPU lease: cannot update %s (%s); the co-tenant "
                            "may not see this server's requests",
                            self._want.name, exc)

    def take(self) -> None:
        """Count one more holder at once, with no wait for the co-tenant (``hold(wait=False)``
        for a caller that cannot suspend)."""
        if self._want is None:
            return
        if not self._held:
            # Before the first probe: a tenant between two micro-steps must
            # see the request before it starts the next one.
            self._utime()
            if self._beat is None or self._beat.done() or self._beat.cancelling():
                self._beat = asyncio.ensure_future(self._heartbeat())
        self._held += 1

    async def hold(self, wait: bool = True) -> bool:
        if self._want is None:
            return True
        self.take()
        drained = False
        deadline = time.monotonic() + self._drain_max_s
        while wait:
            try:
                fcntl.flock(self._busy, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(self._busy, fcntl.LOCK_UN)
                break
            except BlockingIOError:  # polled, not a thread: a cancelled caller just stops
                if time.monotonic() >= deadline:
                    log.warning("GPU lease: the co-tenant did not drain within "
                                "%.1f s; running anyway", self._drain_max_s)
                    return False
                drained = True
                await asyncio.sleep(0.002)
        if drained:  # power-capped SM clocks take ~120 ms to come back once the tenant's load stops
            await asyncio.sleep(0.15)
        return True

    async def _heartbeat(self) -> None:
        from kernelbox._undead_workers import undead_worker_ages_s
        # A killed worker can outlive its dispatch and still own a CUDA context.
        # Keep the co-tenants out until poll() has observed that worker exit.
        while self._held or time.monotonic() < self._handoff_until or undead_worker_ages_s():
            self._utime()
            await asyncio.sleep(1.0)
        self._utime((0, 0))

    def drop(self, successor: bool = False) -> None:
        """One holder fewer. With a ``successor`` (a dispatch waiting for the freed slot) the last
        drop leaves ``.want`` asked for, and the heartbeat keeps it so for a second: cleared until
        the successor takes the lease, it would let the co-tenant start a step the successor then
        waits out. If the successor never comes, the heartbeat clears it within two seconds."""
        if self._want is None:
            return
        self._held -= 1
        if not self._held and successor:
            self._handoff_until = time.monotonic() + 1.0
        elif not self._held:
            from kernelbox._undead_workers import undead_worker_ages_s
            if not undead_worker_ages_s():
                self._beat.cancel()
                self._utime((0, 0))

    async def prefetch(self, seconds: float) -> None:
        await self.hold(wait=False)
        try:
            await asyncio.sleep(min(max(seconds, 0.0), 10.0))
        finally:
            self.drop()

    @property
    def prefetches(self) -> bool:
        """Whether gpu_lease_prefetch asks the co-tenant to drain ahead of a run."""
        return self._want is not None

    def item_done(self, more: bool) -> bool:
        """An item finished: a file-lease co-tenant never asks for a turn, so the run goes on."""
        return True

    #: item_done never waits: the file lease hands nothing over between items
    hands_over = False

    def turn_kept(self) -> bool:
        """The end of a dispatch: a file lease has no turn to lose."""
        return True

    def progress_window_s(self, configured: float) -> float:
        """A dispatch's progress deadline: the file lease has no deadline of its own to fit in."""
        return configured


def co_tenant_lease(s):
    """The lease this server shares its local GPU with: the broker's, the file lease, or none
    (a ``_GPULease`` without a path). A bad combination stops the server at start-up."""
    if s.gpu_broker or s.gpu_broker_sdk:
        if s.gpu_lease:
            raise RuntimeError("KBOX_GPU_BROKER and KBOX_GPU_LEASE are two ways to share the GPU "
                               "with a co-tenant. Set one of them.")
        if not (s.gpu_broker and s.gpu_broker_sdk):
            raise RuntimeError("KBOX_GPU_BROKER (the broker's socket) and KBOX_GPU_BROKER_SDK "
                               "(the cuda-queue checkout that holds its Python client) go together.")
        return BrokerLease(s.gpu_broker, s.gpu_broker_sdk, drain_max_s=s.gpu_lease_drain_max_s)
    return _GPULease(s.gpu_lease, drain_max_s=s.gpu_lease_drain_max_s)


class GPUQueue(_QueueBase):
    """FIFO GPU queue on a count of held slots and a line of waiters. Without the per-agent cap
    one agent bursting ``max_depth`` requests would make every other agent's call "queue full".
    A parked job that may now run takes a slot without waiting (``take_placed``), so the count
    may sit above the concurrency; nobody is admitted until it is back under."""

    def __init__(self, concurrency=1, max_depth=20,
                 per_agent_cap: int | None = None, pool_size: int | None = None,
                 per_type: int | None = None):
        super().__init__(concurrency=concurrency, max_depth=max_depth,
                         per_agent_cap=per_agent_cap, pool_size=pool_size, per_type=per_type)
        self._held = 0                  # slots held, granted waiters that have not resumed included
        self._line: deque = deque()     # waiters' (future, gpu type), first come first served
        self._active: dict[str, int] = defaultdict(int)
        self._type_held: dict[str, int] = {}    # places held per GPU type (per_type)

    def _active_count(self, agent_id: str) -> int:
        return self._active.get(agent_id, 0)

    def _active_snapshot(self) -> dict:
        # A copy: a concurrent mutation would break the comprehension.
        return {k: v for k, v in dict(self._active).items() if v}

    def type_busy(self, gpu_type: str | None) -> bool:
        return (gpu_type is not None and self.per_type is not None
                and self._type_held.get(gpu_type, 0) >= self.per_type)

    def release_type(self, gpu_type: str | None) -> None:
        if gpu_type is None or gpu_type not in self._type_held:
            return
        self._type_held[gpu_type] -= 1
        if self._type_held[gpu_type] <= 0:
            del self._type_held[gpu_type]
        self._grant()

    def _take(self, gpu_type: str | None) -> None:
        self._held += 1
        if gpu_type is not None and self.per_type is not None:
            self._type_held[gpu_type] = self._type_held.get(gpu_type, 0) + 1

    async def _take_slot(self, gpu_type: str | None = None) -> None:
        fut = asyncio.get_running_loop().create_future()
        entry = (fut, gpu_type)
        self._line.append(entry)
        self._grant()
        try:
            await fut                   # _grant counted the slot and the type as held for it
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self._held -= 1         # granted, then cancelled before it resumed
                self.release_type(gpu_type)
                self._grant()
            elif entry in self._line:   # a cancelled waiter _grant has not passed over yet
                self._line.remove(entry)
            raise

    def _grant(self) -> None:
        """Admit waiters in order while slots are free, passing over one whose GPU type is busy."""
        for entry in list(self._line):
            if self._held >= self._concurrency:
                return
            fut, gpu_type = entry
            if fut.done():
                self._line.remove(entry)
            elif not self.type_busy(gpu_type):
                self._line.remove(entry)
                self._take(gpu_type)
                fut.set_result(None)

    async def acquire(self, agent_id: str, *, requeue: bool = False,
                      gpu_type: str | None = None):
        # The cap applies when no tier is set (a non-MCP entry): fail closed.
        # ``requeue`` re-admits a preempted job; a same-agent submit in the
        # preempt cooldown must not make that re-acquire error out.
        await self._acquire_admitted(agent_id, requeue, lambda: self._take_slot(gpu_type))
        self._active[agent_id] += 1
        return None

    def take_placed(self, agent_id: str):
        """A slot for a parked job that may now run, at once, past the concurrency if need be.
        -> its ticket (None here)."""
        self._held += 1
        self._active[agent_id] += 1
        return None

    def release(self, agent_id: str, ticket=None):
        self._active[agent_id] = max(0, self._active[agent_id] - 1)
        if self._active[agent_id] == 0:
            del self._active[agent_id]
        self._total_served += 1
        self._held -= 1
        self._grant()


def modal_gpus_per_type() -> int:
    """How many Modal GPUs of one type KernelBox runs at once: KBOX_MODAL_GPU_MAX_CONTAINERS
    (modal_shared.GPU_MAX_CONTAINERS, 1 by default), which is also each GPU class's
    max_containers."""
    from kernelbox.modal_shared import GPU_MAX_CONTAINERS
    return GPU_MAX_CONTAINERS


def _priority_sched_config(s, *, gpu_concurrency: int):
    """The priority scheduler's config when ``KBOX_MCP_PRIORITY_SCHED`` is on, else None."""
    if not s.priority_sched:
        return None
    # The slots may not pass the backend's real execution ceiling: the Modal account's GPU cap
    # (one type's own limit is the queue's per_type), or the local gpu_concurrency. Extra "phantom"
    # slots would admit a human onto a GPU every background job shares, defeating human
    # priority. They default to gpu_concurrency.
    from kernelbox.backends import get_config
    _backend = get_config().gpu
    if _backend == "modal":
        _gpu_ceiling = _MAX_GPU_CONCURRENCY
    else:
        _gpu_ceiling = max(1, int(gpu_concurrency))
    slots = s.sched_slots
    if slots is None:
        slots = max(1, int(gpu_concurrency))
    if slots > _gpu_ceiling:
        log.warning(
            "KBOX_MCP_SCHED_SLOTS=%d exceeds the %s backend's execution "
            "ceiling %d; clamping (phantom slots would defeat human priority)",
            slots, _backend, _gpu_ceiling)
    slots = max(1, min(slots, _gpu_ceiling))
    return {
        "total_slots": slots,
        # 0/0 by default: humans get absolute priority, and LLM parallelism
        # comes from scaling the pool, not from reserved slots.
        "min_llm_share": max(0.0, min(1.0, s.llm_min_share)),
        "min_llm_slots": max(0, min(s.llm_min_slots, slots)),
        "human_headroom": max(0, min(s.human_headroom, slots)),
        "window_sec": max(1.0, s.sched_window_s),
        "reserve_headroom_idle": s.sched_reserve_idle,
        # docs/MCP_QUEUE.md "Queue policy".
        "short_items": max(0, s.sched_short_items),
        "short_starve_s": max(0.0, s.sched_short_starve_s),
    }


#: A profile (NCU replays the kernel) is never short, whatever its size.
_SHORT_LANE_TOOLS = frozenset({"run_cubin", "run_cubin_batch"})


def _short_job(short_items: int) -> bool:
    """Whether this admission takes the short lane: the caller declared the
    call its whole step and it runs 1..``short_items`` items. The count alone
    cannot tell one step from a slice of a larger one."""
    if short_items <= 0 or auth._submit_whole_step_var.get() is not True:
        return False
    desc = _gpu_job_desc_var.get() or {}
    items = desc.get("items")
    return (desc.get("tool") in _SHORT_LANE_TOOLS and isinstance(items, int)
            and not isinstance(items, bool) and 1 <= items <= short_items)


class _PriorityGPUQueue(_QueueBase):
    """Drop-in for ``GPUQueue`` over ``FairShareScheduler``: human work bursts
    ahead, llm work keeps a guaranteed floor, agents round-robin. The actor
    class comes from the request contextvar. State is process-local, so the
    single MCP container (``max_containers=1``) is load-bearing."""

    def __init__(self, *, total_slots, max_depth=20, per_agent_cap=None,
                 min_llm_share=0.0, min_llm_slots=0, human_headroom=1,
                 window_sec=30.0, reserve_headroom_idle=False,
                 short_items=0, short_starve_s=5.0,
                 cost_hint=0.5, clock=None, bg_yields=None, pool_size=None, per_type=None):
        from kernelbox.priority_scheduler import (
            AsyncFairShareGate, FairShareScheduler, SchedulerConfig)
        if per_type is not None:
            # No short lane under a per-type limit: its bulk starvation clock cannot tell bulk
            # work held back by a busy type from bulk work passed over, so either short or bulk
            # jobs of one type could wait for good. Agents then take plain round-robin turns.
            short_items = 0
        cfg = SchedulerConfig(
            total_slots=total_slots, min_llm_share=min_llm_share,
            min_llm_slots=min_llm_slots, human_headroom=human_headroom,
            window_sec=window_sec, reserve_headroom_idle=reserve_headroom_idle,
            short_first=short_items > 0, short_starve_s=short_starve_s, per_type=per_type)
        self._short_items = max(0, int(short_items))
        self._human_waiters_lock = threading.Lock()
        self._human_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []
        self._sched = FairShareScheduler(cfg)
        self._sched._on_human_submit = self._notify_human_waiters
        self._gate = AsyncFairShareGate(
            self._sched, clock=clock or time.monotonic)
        super().__init__(concurrency=total_slots, max_depth=max_depth,
                         per_agent_cap=per_agent_cap, pool_size=pool_size, per_type=per_type)
        self._cost_hint = cost_hint
        # Per agent, a LIFO stack: slots of one agent and class are fungible.
        self._tickets: dict[str, list[str]] = defaultdict(list)
        self._bg_yields = _new_bg_yields() if bg_yields is None else bg_yields

    def _notify_human_waiters(self) -> None:
        with self._human_waiters_lock:
            if not self._human_waiters:
                return
            waiters, self._human_waiters = self._human_waiters, []
        for loop, fut in waiters:
            if not fut.done():
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_resolve_future, fut)

    def watch_human_waiting(self) -> asyncio.Future:
        """Return a Future resolved when a human job is waiting in the scheduler queue."""
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        if self.human_waiting():
            fut.set_result(None)
            return fut
        with self._human_waiters_lock:
            if self.human_waiting():
                fut.set_result(None)
                return fut
            self._human_waiters.append((loop, fut))
        return fut

    def unwatch_human_waiting(self, fut: asyncio.Future) -> None:
        if not fut.done():
            fut.cancel()
        with self._human_waiters_lock:
            self._human_waiters = [e for e in self._human_waiters if e[1] is not fut]

    def _active_count(self, agent_id: str) -> int:
        return len(self._tickets.get(agent_id, ()))

    def _active_snapshot(self) -> dict:
        return {k: len(v) for k, v in self._tickets.items() if v}

    def _admission_depth(self, agent_id: str) -> int:
        # One max_depth per line: parked background batches never make "queue
        # full" for the person at the keyboard, nor a human burst for a
        # campaign. The class read here is the one acquire records a moment
        # later (no suspension in between).
        return self._sched.pending_counts()[auth._effective_actor_class()]

    def type_busy(self, gpu_type: str | None) -> bool:
        return gpu_type is not None and self._sched.type_busy(gpu_type)

    def release_type(self, gpu_type: str | None) -> None:
        self._gate.release_type(gpu_type)

    async def acquire(self, agent_id: str, *, requeue: bool = False,
                      gpu_type: str | None = None):
        # A requeue waits behind the human and any short job it yielded to,
        # but ahead of fresh work of its class (``resumed``): a batch that
        # handed its slot over keeps its place.
        short = _short_job(self._short_items)
        own, fair_key = self._fair_key(agent_id)
        # A fair token's sub-clients take weighted turns inside each class (priority_scheduler
        # "Fair groups"); other tokens pass the defaults, which change nothing.
        fair = own and auth._is_fair()
        ticket = await self._acquire_admitted(
            agent_id, requeue,
            lambda: self._gate.acquire(
                fair_key, auth._effective_actor_class(),
                cost_hint=self._cost_hint, label=fair_key,
                short=short, resumed=requeue, fair=fair,
                weight=auth._client_weight() if fair else 1,
                background=fair and auth._background_hint(), gpu_type=gpu_type))
        self._tickets[agent_id].append(ticket)
        return ticket

    @staticmethod
    def _fair_key(agent_id: str) -> tuple:
        """-> (whether ``agent_id`` is this request's token, the key its turns are taken on):
        round-robin on the client key, so the agents behind one shared token alternate; the
        cap, depth and tickets stay on the token's agent id."""
        own = agent_id == auth.agent_id_var.get()
        return own, (auth._client_key() if own else agent_id)

    def take_placed(self, agent_id: str):
        """A ticket for a parked job that may now run, at once: the scheduler counts it as
        running, past its slots if they are full, and admits nothing new until the running
        count is back under them (``AsyncFairShareGate.admit_now``)."""
        key = self._fair_key(agent_id)[1]
        ticket = self._gate.admit_now(key, auth._effective_actor_class(),
                                      cost_hint=self._cost_hint, label=key)
        self._tickets[agent_id].append(ticket)
        return ticket

    def yield_reason(self, ticket) -> str | None:
        """Why the batch holding ``ticket`` should hand its slot over now:
        "human", "short" (it is bulk and a short run waits) or None."""
        if self.human_waiting():
            return "human"
        job = self._sched._running.get(ticket)
        if job is not None and self._sched._is_bulk_llm(job) \
                and self._sched.short_waiting():
            return "short"
        return None

    def is_short(self, ticket) -> bool:
        job = self._sched._running.get(ticket)
        return job is not None and bool(getattr(job, "short", False))

    def human_waiting(self) -> bool:
        return self._sched.pending_counts()["human"] > 0

    def release(self, agent_id: str, ticket=None):
        # Release the exact ticket: the class comes from that job, never from
        # the contextvar, which reflects the latest acquire.
        lst = self._tickets.get(agent_id)
        if not lst:
            return
        if ticket is not None:
            if ticket not in lst:
                # A stale or duplicate release: a LIFO fallback would free another running job.
                return
            lst.remove(ticket)
            chosen = ticket
        else:
            chosen = lst.pop()
        if not lst:
            del self._tickets[agent_id]
        self._gate.release(chosen)
        self._total_served += 1

    @property
    def status(self) -> dict:
        status = super().status
        status["priority_scheduler"] = True
        status["scheduler"] = self._sched.stats()
        status["bg_batch_yields"] = dict(self._bg_yields)
        return status


def _new_bg_yields() -> dict:
    return {"batches": 0, "yields": 0, "wait_s": 0.0,
            "preempts": 0, "preempt_wasted_s": 0.0}


#: Set by a tool handler so its GPU admission has a name a person recognises:
#: {"tool": str, "submission_id": str, "items": int}, and where the dispatch goes, so a stop of a
#: warm pool (mcp/pool_stop.py) can tell the rows on it: {"gpu_type": str | None (None: the
#: server's default), "posture": "trusted" | "untrusted"}. A row with no posture is single-use.
_gpu_job_desc_var: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_gpu_job_desc", default=None)

#: Set by whatever waits on a call's GPU work, so ``gpu_queue_cancel`` can stop it: a callable
#: ``stop(why) -> bool`` (whether a live caller was reached), which ends that call with ``why``
#: as its refusal. The MCP app sets one per request (app.py ``call_tool``) and a batch job one
#: for its dispatch (batch_jobs.py ``BatchJob.stop``).
_gpu_stop_var: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_gpu_stop", default=None)

#: Set by a submit_cubin_batch job for its dispatch (batch_jobs.py ``BatchJob.run``): the job,
#: whose ``no_container_at()`` says when Modal has no container of its GPU type up, so the
#: dispatch moves from its GPU slot to the waiting pool (sched.py ``_wait_parked``). None for a
#: blocking call's job.
_batch_job_var: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_batch_job", default=None)
#: Set by a batch job for its dispatch (batch_jobs.py ``BatchJob.placement_wait``): a callable that
#: returns ``{gpu_type, waited_s, ...}`` while Modal's counters say no GPU has taken the call, else
#: None, so ``gpu_queue`` shows such a row as waiting for placement, not running.
_gpu_placement_var: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_gpu_placement", default=None)
#: Set by a batch job, blocking or submit-style, for its dispatch (batch_jobs.py ``BatchJob.run``):
#: the job, for the row's ``ended_why`` (sched.py ``_ended_why``). Its ``abandoned`` marks a caller
#: who left, and its ``cancelled`` otherwise a stop of the job (``BatchJob.stop``, batch_cancel);
#: a caller who left sets both. Unlike ``_batch_job_var`` it is set for a blocking call's job too.
_gpu_job_var: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_gpu_job", default=None)

#: A dict of what the co-tenant lease noted about a dispatch, which sched sets for every dispatch
#: (``_watch_local_lease``) and the tool's envelope carries (``run_tools._batch_envelope``):
#: ``lease_undrained`` counts admissions onto a GPU the co-tenant had not drained, items that ran
#: without the broker turn, and dispatches or chunks that ended without it.
_lease_notes_var: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_lease_notes", default=None)


def client_tag(client: str) -> str:
    """A sub-client id as other callers see it in ``gpu_queue``: a hash that tells rows of one
    client apart and lets the client's own serve match its rows, but never gives a caller the id
    to send as its own. KernelScope restates it (serve/gpu_queue_ops.py ``client_tag``)."""
    raw = b"kbox-client-tag\0" + client.encode("utf-8", "replace")
    return hashlib.sha256(raw).hexdigest()[:16]


def _mine(row: dict, viewer: str | None, viewer_client: str | None) -> bool:
    """Whether ``row`` is the viewer's for ``gpu_queue``'s ``mine``: the same agent
    (token), and the same sub-client when the viewer is one. A read-only label: a
    viewer with no sub-client sees every row of its token as its own."""
    return viewer is not None and row["agent"] == viewer and (
        viewer_client is None or row.get("client") == viewer_client)


#: The client states (auth._client_state_var) in which a request is the sub-client it named.
_OWNING_STATES = frozenset({"used"})


def cancel_owner() -> tuple:
    """This request as the owner ``gpu_queue_cancel`` tests: (agent, client, subclients). On a
    token with sub-clients a request owns rows only as the sub-client it named and was given
    (state used); with no header, an invalid or self one, its client is None
    and it owns no row, since one shared token's sub-clients are separate people."""
    sub = auth._client_sub_var.get()
    subclients = bool(auth._agent_subclients_var.get())
    if subclients and auth._client_state_var.get() not in _OWNING_STATES:
        sub = None
    return auth.agent_id_var.get(), sub, subclients


def _cancellable(row: dict, owner: tuple | None) -> bool:
    """Whether ``owner`` (``cancel_owner``) may cancel ``row``: exactly its agent and client. A
    token with sub-clients needs a client; a token without them has none on any row."""
    if owner is None:
        return False
    agent, client, subclients = owner
    if agent is None or row["agent"] != agent:
        return False
    if subclients:
        return client is not None and row.get("client") == client
    return row.get("client") is None


def _cancel_block(row: dict) -> str | None:
    """Why ``gpu_queue_cancel`` cannot take ``row``, or None. A row being cancelled is None (its
    second cancel changes nothing), and so is one whose caller left: its stop was asked then, and
    its slot stays on its owner's cap until that work has ended. ``not_cancellable``: no call
    waiting on it left a stop. ``not_stoppable``: its running GPU work has no kill switch, so a
    stop would only give up the wait while the work goes on in its slot."""
    if row.get("cancelled") or row.get("abandoned"):
        return None
    if row.get("_stop") is None:
        return "not_cancellable"
    if row["state"] == "running" and not row.get("_killable"):
        return "not_stoppable"
    return None


def _resolve_future(fut: asyncio.Future) -> None:
    if not fut.done():
        fut.set_result(None)


class _GpuJobs:
    """Who holds or wants the GPU, across all clients of this server: every
    admission keeps a row from waiting to gone, for ``gpu_queue``. A row also
    keeps how ``gpu_queue_cancel`` stops its call (``_stop``) and whether its
    running GPU work can be killed (``_killable``); ``entries`` never shows
    them. Ids start from the boot's clock in ms, so an id a page kept from
    before a restart never names a later row."""

    def __init__(self, person_cap: int | None = None):
        self.rows: dict = {}
        self._lock = threading.Lock()
        self._seq = int(time.time() * 1000)
        self.person_cap = person_cap        # KBOX_MCP_PERSON_GPU_CAP (_check_person_share)
        self._row_waiters: dict[object, list[tuple[asyncio.AbstractEventLoop, asyncio.Future]]] = {}
        self._sid_waiters: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Future]]] = {}

    def over_share(self, agent: str) -> bool:
        """Whether this request's person already holds their share, so the next row they open is
        refused with their own words (:func:`_check_person_share`)."""
        row = {"agent": agent or "unknown",
               "client": auth._client_sub_var.get() if agent == auth.agent_id_var.get() else None}
        with self._lock:
            try:
                _check_person_share(self.rows.values(), row, self.person_cap)
            except _AgentGPULimitExceeded:
                return True
        return False

    def open(self, agent: str) -> dict:
        desc = _gpu_job_desc_var.get() or {}
        row = {
            "agent": agent or "unknown",
            "client": auth._client_sub_var.get()
                      if agent == auth.agent_id_var.get() else None,
            "actor": auth._effective_actor_class(),
            "tool": desc.get("tool") or "gpu",
            "submission_id": desc.get("submission_id"),
            "items": desc.get("items"),
            "gpu_type": desc.get("gpu_type"),
            "posture": desc.get("posture") or "untrusted",
            "state": "waiting",
            "t_queued": time.monotonic(),
            "t_started": None,
            "yields": 0,
            "preempts": 0,
            "_stop": _gpu_stop_var.get(),
            "_placement": _gpu_placement_var.get(),
            "_job": _gpu_job_var.get(),
        }
        with self._lock:
            # before the row exists, so a refusal leaves no row and takes no GPU slot
            _check_person_share(self.rows.values(), row, self.person_cap)
            self._seq += 1
            row["id"] = self._seq
            self.rows[row["id"]] = row
        return row

    def running(self, row, *, restart: bool = False) -> None:
        if not row:
            return
        with self._lock:
            for key in ("waiting_for", "t_line"):
                row.pop(key, None)
            row["state"] = "running"
            if row.get("t_started") is None or restart:
                row["t_started"] = time.monotonic()

    def waiting(self, row, what: str | None = None) -> None:
        """The call waits again, for ``what`` when given (waiting_for), set in the same hold: a
        reader under the lock (wait_state) never sees it waiting for what it waited for before."""
        if not row:
            return
        with self._lock:
            if what is not None:
                self._join_line_locked(row, what)
            row["state"] = "waiting"
            row["t_queued"] = time.monotonic()

    def waiting_for(self, row, what: str) -> None:
        """A call joined a line: what it waits for. Its place is counted when the rows are read:
        first come, first served."""
        if not row:
            return
        with self._lock:
            self._join_line_locked(row, what)

    @staticmethod
    def _join_line_locked(row, what: str) -> None:
        if row.get("waiting_for") != what:
            row["t_line"] = time.monotonic()
        row["waiting_for"] = what

    def wait_state(self, row) -> tuple:
        """-> (whether the row waits, what for), read in one hold, as a deadline reads them."""
        with self._lock:
            return row.get("state") == "waiting", row.get("waiting_for")

    def note(self, row, key: str) -> None:
        if not row:
            return
        with self._lock:
            row[key] = int(row.get(key) or 0) + 1

    def killable(self, row, can: bool) -> None:
        """Whether the GPU work the row runs now has a kill switch (a local worker's preempt
        event or a Modal call's cancel scope), so a cancel can stop it."""
        if not row:
            return
        with self._lock:
            row["_killable"] = bool(can)

    def abandoned(self, row, why: str | None = None) -> None:
        """Its caller's call ended (``why``: cut, cancelled, failed) while the work may still run:
        the row stays, holding its slot, until that work has ended."""
        if not row:
            return
        with self._lock:
            row["abandoned"] = True
            row["ended_why"] = why or "its caller left"

    def claim_cancel(self, row_id, owner: tuple) -> tuple:
        """Mark row ``row_id`` cancelled for ``gpu_queue_cancel``. -> (row, None, first), or
        (None, code, False) with code ``unknown_id``, for an id that names no row of ``owner``'s
        own (``_cancellable``, whatever its tier), so a refusal never tells whether someone else's
        row has that id, or a ``_cancel_block`` code. ``first`` is False for a row being cancelled
        already, whose cancel changes nothing."""
        with self._lock:
            row = self.rows.get(row_id)
            if row is None or not _cancellable(row, owner):
                return None, "unknown_id", False
            block = _cancel_block(row)
            if block is not None:
                return None, block, False
            first = not row.get("cancelled")
            row["cancelled"] = True
            return row, None, first

    def unclaim_cancel(self, row) -> None:
        """A cancel that reached nothing leaves the row as it was."""
        with self._lock:
            row.pop("cancelled", None)

    def close(self, row) -> None:
        if not row:
            return
        to_wake: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []
        with self._lock:
            row_id = row.get("id")
            sid = row.get("submission_id")
            self.rows.pop(row_id, None)
            if row_id is not None and self._row_waiters:
                to_wake.extend(self._row_waiters.pop(row_id, ()))
            if sid and self._sid_waiters and not any(
                r.get("submission_id") == sid for r in self.rows.values()
            ):
                to_wake.extend(self._sid_waiters.pop(sid, ()))
        for loop, fut in to_wake:
            if not fut.done():
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_resolve_future, fut)

    async def wait_row_closed(self, row_id, timeout_s: float) -> bool:
        """Wait until ``row_id`` is removed from ``self.rows``, or ``timeout_s`` expires."""
        with self._lock:
            if row_id not in self.rows:
                return True
            if timeout_s <= 0:
                return False
            loop = asyncio.get_running_loop()
            fut = loop.create_future()
            entry = (loop, fut)
            self._row_waiters.setdefault(row_id, []).append(entry)
        try:
            await asyncio.wait_for(fut, timeout=timeout_s)
            return True
        except asyncio.TimeoutError:
            with self._lock:
                return row_id not in self.rows
        finally:
            if not fut.done():
                fut.cancel()
            with self._lock:
                waiters = self._row_waiters.get(row_id)
                if waiters is not None:
                    with contextlib.suppress(ValueError):
                        waiters.remove(entry)
                    if not waiters:
                        self._row_waiters.pop(row_id, None)

    async def wait_submission_free(self, submission_id: str, timeout_s: float) -> bool:
        """Wait until no row of ``submission_id`` remains in ``self.rows``, or ``timeout_s``."""
        t_end = time.monotonic() + max(0.0, timeout_s)
        loop = asyncio.get_running_loop()
        while True:
            with self._lock:
                if not any(r.get("submission_id") == submission_id for r in self.rows.values()):
                    return True
                rem = t_end - time.monotonic()
                if rem <= 0:
                    return False
                fut = loop.create_future()
                entry = (loop, fut)
                self._sid_waiters.setdefault(submission_id, []).append(entry)
            try:
                await asyncio.wait_for(fut, timeout=rem)
            except asyncio.TimeoutError:
                with self._lock:
                    return not any(
                        r.get("submission_id") == submission_id for r in self.rows.values()
                    )
            finally:
                if not fut.done():
                    fut.cancel()
                with self._lock:
                    waiters = self._sid_waiters.get(submission_id)
                    if waiters is not None:
                        with contextlib.suppress(ValueError):
                            waiters.remove(entry)
                        if not waiters:
                            self._sid_waiters.pop(submission_id, None)

    def held_by(self, submission_id: str) -> bool:
        """Whether a row of batch job ``submission_id`` is still here: its GPU work, a Modal call
        or a local worker, has not ended yet, so it still holds a GPU."""
        with self._lock:
            return any(r.get("submission_id") == submission_id for r in self.rows.values())

    def owners(self) -> list:
        """(row id, agent) of every row, oldest first."""
        with self._lock:
            return sorted((r["id"], r["agent"]) for r in self.rows.values())

    def owned_rows(self, take) -> list:
        """(row id, its own owner as cancel_owner's tuple, its state) of every row ``take(row)``
        is true of, oldest first, so a stop that cancels rows for their owners (tools/gpu.py
        stop_row) passes _cancellable for each. ``take`` gets the row itself and must only read
        it."""
        with self._lock:
            rows = [r for r in sorted(self.rows.values(), key=lambda r: r["id"]) if take(r)]
            return [(r["id"], (r["agent"], r.get("client"), r.get("client") is not None),
                     r["state"]) for r in rows]

    def entries(self, *, viewer: str | None = None, is_admin: bool = False,
                visibility: str = "all", viewer_client: str | None = None,
                owner: tuple | None = None) -> dict:
        """One row per piece of GPU work, oldest first. The viewer's own rows
        are always named (``mine``; ``viewer_client`` narrows it to one
        sub-client); others show what ``visibility`` allows a non-admin.
        ``stoppable`` marks the rows a cancel by their owner would stop now,
        ``cancellable`` those of them ``owner`` (``cancel_owner``) may cancel,
        and ``cancelling`` a row whose cancel waits for its work to end. A row that holds a slot
        while Modal has placed its call on no GPU shows ``state: "waiting_for_placement"``: it
        waits, so ``waiting_ms`` and ``totals.waiting`` count it too, as clients that know only
        running and waiting read it, and ``totals.waiting_for_placement`` counts it apart. A row
        whose call has ended (cut, cancelled, failed: ``abandoned``) while Modal had not placed it
        shows ``state: "stopping"`` instead, with ``ended_why``, ``stoppable`` and ``cancellable``
        false, and counts in ``totals.stopping``
        (present only while one is): it still holds its slot until its Modal call's wait ends,
        because a stop can fail and Modal can still place it. Every abandoned row has
        ``ended_why``."""
        vis = "all" if is_admin else visibility
        now = time.monotonic()
        with self._lock:
            rows = [dict(r) for r in sorted(self.rows.values(), key=lambda r: r["id"])]
        for r in rows:
            # outside this table's lock: the job's read takes no lock of its own (a snapshot of
            # a few fields, at worst one probe old)
            if r["state"] == "running" and r.get("_placement") is not None:
                try:
                    wait = r["_placement"]()
                except Exception:  # noqa: BLE001 — the view never fails on a job's read
                    wait = None
                if wait is not None:
                    r["_placement_wait"] = wait
        out = []
        hidden = 0
        lines: dict = defaultdict(list)
        for r in rows:
            if r["state"] == "waiting" and r.get("waiting_for"):
                lines[r["waiting_for"]].append((r["t_line"], r["id"]))
        for r in rows:
            mine = _mine(r, viewer, viewer_client)
            if vis == "off" or (vis == "self" and not mine):
                hidden += 1
                continue
            started = r.get("t_started")
            stopping = bool(r.get("abandoned") and r.get("_placement_wait"))
            entry = {
                "id": r["id"],
                "actor": r["actor"],
                "tool": r["tool"],
                "state": "stopping" if stopping else
                         "waiting_for_placement" if r.get("_placement_wait") else r["state"],
                "items": r.get("items"),
                "mine": bool(mine),
                "waiting_ms": int(max(0.0, now - r["t_queued"]) * 1000)
                              if r["state"] == "waiting" else
                              int(float(r["_placement_wait"].get("waited_s") or 0.0) * 1000)
                              if r.get("_placement_wait") else 0,
                "running_ms": int(max(0.0, now - started) * 1000)
                              if (started is not None and r["state"] == "running"
                                  and not r.get("_placement_wait")) else 0,
                "age_ms": int(max(0.0, now - r["t_queued"]) * 1000),
                "yields": r.get("yields") or 0,
                "preempts": r.get("preempts") or 0,
            }
            # stoppable: a cancel by its owner would stop it now; cancellable: by this viewer. A
            # stopping row's stop was asked when its call ended, so a cancel changes nothing: it
            # is neither (its cancel is still taken, as a no-op, by claim_cancel)
            entry["stoppable"] = (not r.get("cancelled") and not stopping
                                  and _cancel_block(r) is None)
            entry["cancellable"] = entry["stoppable"] and _cancellable(r, owner)
            if r.get("cancelled"):
                entry["cancelling"] = True
            if r.get("abandoned"):
                entry["abandoned"] = True
                entry["ended_why"] = (f"{r.get('ended_why') or 'its caller left'}; its GPU slot "
                                      + ("is held until Modal confirms the call ended" if stopping
                                         else "is held until its work on the GPU ends"))
            if r["state"] == "waiting" and r.get("waiting_for"):
                entry["position"] = sorted(lines[r["waiting_for"]]).index((r["t_line"], r["id"])) + 1
                entry["waiting_for"] = r["waiting_for"]
            wait = r.get("_placement_wait")
            if stopping:
                entry["waiting_ms"] = 0
            elif wait:
                from kernelbox.mcp.batch_jobs import _a_gpu
                entry["waiting_for"] = f"Modal to place it on {_a_gpu(wait.get('gpu_type'))}"
                entry["placement_wait_ms"] = int(float(wait.get("waited_s") or 0.0) * 1000)
            if vis == "all" or mine:
                entry["agent"] = r["agent"]
                entry["submission_id"] = r.get("submission_id")
                # within one token a client id is asserted, not authenticated, so a caller sees
                # only its own client's id; another's shows as a tag it cannot send
                if r.get("client") and viewer_client is not None \
                        and r["client"] == viewer_client:
                    entry["client"] = r["client"]
                elif r.get("client"):
                    entry["client_tag"] = client_tag(r["client"])
            out.append(entry)
        stopping = sum(1 for r in rows if r.get("_placement_wait") and r.get("abandoned"))
        placing = sum(1 for r in rows if r.get("_placement_wait")) - stopping
        running = sum(1 for r in rows if r["state"] == "running") - placing - stopping
        totals = {"running": running, "waiting_for_placement": placing,
                  "waiting": len(rows) - running - stopping, "total": len(rows)}
        if stopping:
            totals["stopping"] = stopping
        return {
            "visibility": vis,
            "entries": out,
            "hidden": hidden,
            "totals": totals,
        }
