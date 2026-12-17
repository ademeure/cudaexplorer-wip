"""Priority broker for the shared KernelBox GPU pool: a pure, deterministic policy core (the caller
supplies the clock) and its asyncio gate. docs/MCP_QUEUE.md has the queue policy.

When a slot frees, pick in order: (1) an LLM job while fewer than ``min_llm_slots`` run; (2) an
LLM job while the LLM class's projected GPU-second share is below ``min_llm_share`` and human
headroom holds; (3) a human job; (4) any LLM job; else idle. Within a class, groups
(``<group>/<member>`` agent ids) then agents go round-robin; a resumed job keeps its place, and
with ``short_first`` a short llm job goes before bulk work until bulk has waited
``short_starve_s``. Steps 1-4 make the policy work-conserving, and KernelBox evals are short and
not preemptible mid-flight, so a job is the right quantum.

Fair groups. A group whose jobs are ``fair`` (a KernelBox token marked ``"fair": true``: one serve
sending each of its users as a sub-client) still takes one turn against the other groups, but
inside it the fresh job is chosen by ``rsi_core.fairq.pick``: a job waiting ``fairq.AGE_S`` or more
first, else the sub-client next by weighted stride (``Job.weight``), and within that sub-client its
interactive jobs before its ``background`` ones, oldest first. The flag never changes a job's class
here: KernelBox already put a fair token's background request in the llm class
(``mcp/auth.py:_effective_actor_class``), so the flag orders a sub-client's jobs only inside one class.
The other paths are left as they are, because each is already bounded and none
picks between people: a resumed job (a batch that yielded or was preempted) keeps its place
ahead of fresh work and is not charged a stride turn, and the short lane picks among a fair group's
short jobs by the same ``pick``."""
from __future__ import annotations

import asyncio
import enum
import itertools
import logging
import time
from collections import OrderedDict, deque
from dataclasses import dataclass

from rsi_core import fairq

log = logging.getLogger(__name__)


class ActorClass(enum.Enum):
    HUMAN = "human"
    LLM = "llm"

    @classmethod
    def coerce(cls, value: "ActorClass | str") -> "ActorClass":
        if isinstance(value, ActorClass):
            return value
        v = str(value).strip().lower()
        if v in ("human", "h", "user", "interactive"):
            return cls.HUMAN
        if v in ("llm", "agent", "bot", "background", "ai"):
            return cls.LLM
        raise ValueError(f"unknown actor class: {value!r}")


@dataclass
class SchedulerConfig:
    """Tunables for :class:`FairShareScheduler`.

    Both LLM floors default to 0: humans get absolute priority and LLM work earns parallelism by
    scaling the pool up (``max_gpus``), not by reserving a share of a contended GPU. A floor of
    1 on a single-GPU pool would block the human."""
    total_slots: int = 4
    min_llm_share: float = 0.0           # optional LLM GPU-time floor (0 = humans absolute priority)
    min_llm_slots: int = 0               # optional unconditional LLM concurrency floor
    human_headroom: int = 1              # slots kept available to humans
    window_sec: float = 30.0             # half-life of the share-accounting decay
    # True keeps ``human_headroom`` slots idle-ready while a human was active within
    # ``headroom_hold_sec``: near-zero human queueing for a little LLM throughput.
    reserve_headroom_idle: bool = False
    headroom_hold_sec: float = 3.0
    # The MCP turns the short lane on from KBOX_MCP_SCHED_SHORT_ITEMS.
    short_first: bool = False
    short_starve_s: float = 5.0          # longest bulk llm wait before bulk goes first
    # At most this many jobs of one GPU type (Job.gpu_type) hold a place at once; None: no limit.
    # A place is taken at admission and given back by release_type, not by release, so a call that
    # gives its slot up for a while keeps its type (KernelBox on Modal: KBOX_MODAL_GPU_MAX_CONTAINERS).
    per_type: int | None = None

    def __post_init__(self) -> None:
        self.total_slots = max(1, int(self.total_slots))
        if self.per_type is not None:
            self.per_type = max(1, int(self.per_type))
        self.min_llm_share = min(1.0, max(0.0, float(self.min_llm_share)))
        # The unconditional LLM floor must not take the last slot, or human priority (step 3)
        # becomes unreachable: cap it at total_slots - 1.
        requested = max(0, int(self.min_llm_slots))
        self.min_llm_slots = min(requested, max(0, self.total_slots - 1))
        if requested > self.min_llm_slots:
            log.warning(
                "min_llm_slots=%d >= total_slots=%d would starve humans "
                "(no slot left for human burst); clamped to %d",
                requested, self.total_slots, self.min_llm_slots)
        # Symmetric guard: headroom == total_slots makes the share floor unreachable, so sustained
        # human load would starve LLM work. Cap at total_slots - 1.
        req_hr = max(0, int(self.human_headroom))
        self.human_headroom = min(req_hr, max(0, self.total_slots - 1))
        if req_hr > self.human_headroom:
            # Headroom acts only through the share floor and the idle reservation; with both off
            # the clamp changes nothing, so do not warn.
            headroom_matters = self.min_llm_share > 0 or self.reserve_headroom_idle
            (log.warning if headroom_matters else log.debug)(
                "human_headroom=%d >= total_slots=%d would starve LLM work "
                "(LLM share floor unreachable); clamped to %d",
                req_hr, self.total_slots, self.human_headroom)
        if self.window_sec <= 0:
            self.window_sec = 1.0
        if self.headroom_hold_sec < 0:
            self.headroom_hold_sec = 0.0
        self.short_first = bool(self.short_first)
        self.short_starve_s = max(0.0, float(self.short_starve_s))


@dataclass
class Job:
    """A unit of GPU work awaiting (or holding) a slot."""
    job_id: str
    agent_id: str
    actor: ActorClass
    cost_hint: float = 0.5               # estimated eval seconds (for accounting/ETA)
    enqueue_time: float = 0.0
    label: str = ""
    payload: object = None               # opaque (e.g. the submit_plan kwargs)
    short: bool = False                  # the llm short lane (cfg.short_first)
    resumed: bool = False                # re-queued after handing its slot over
    prev_bulk_served_at: float | None = None   # clock before this admission
    vanished: bool = False               # admitted, but its waiter was gone
    fair: bool = False                   # its group takes fair turns (module docstring)
    weight: int = 1                      # its turn's weight in a fair group
    background: bool = False             # in a fair group: after its key's interactive jobs
    gpu_type: str | None = None          # counted against cfg.per_type; None: never limited
    start_time: float | None = None
    finish_time: float | None = None
    gpu_sec: float | None = None


_counter = itertools.count(1)


# The MCP keys an X-Kbox-Client sub-client ``<token agent id>/<sub>``; ``/`` is outside the MCP's
# agent-id rule, so a plain id is a group of its own.
GROUP_SEP = "/"


def _group(agent_id: str) -> str:
    return agent_id.split(GROUP_SEP, 1)[0]


class FairShareScheduler:
    """Synchronous, deterministic priority broker: :meth:`submit`, :meth:`acquire` when a slot
    frees, :meth:`release` when a job finishes; every call takes an explicit ``now``."""

    def __init__(self, config: SchedulerConfig | None = None):
        self.cfg = config or SchedulerConfig()
        self._queues: dict[ActorClass, "OrderedDict[str, deque[Job]]"] = {
            ActorClass.HUMAN: OrderedDict(),
            ActorClass.LLM: OrderedDict(),
        }
        # Round-robin of the groups with queued agents: a token's sub-clients share one turn.
        self._turns: dict[ActorClass, "OrderedDict[str, None]"] = {
            ActorClass.HUMAN: OrderedDict(),
            ActorClass.LLM: OrderedDict(),
        }
        self._running: dict[str, Job] = {}
        self._running_by_class: dict[ActorClass, int] = {
            ActorClass.HUMAN: 0, ActorClass.LLM: 0}
        self._credit: dict[ActorClass, float] = {
            ActorClass.HUMAN: 0.0, ActorClass.LLM: 0.0}
        # In-flight cost_hint per class: the share floor counts it so a cold acquire_all() pump
        # does not over-admit LLM before any job releases credit.
        self._inflight_cost: dict[ActorClass, float] = {
            ActorClass.HUMAN: 0.0, ActorClass.LLM: 0.0}
        self._last_decay: float = 0.0
        # Short-lane dispatches stay out of stats(): the server_status golden pins its shape.
        self._short_dispatched: int = 0
        self._dispatched: dict[ActorClass, int] = {
            ActorClass.HUMAN: 0, ActorClass.LLM: 0}
        self._wait_total: dict[ActorClass, float] = {
            ActorClass.HUMAN: 0.0, ActorClass.LLM: 0.0}
        self._wait_max: dict[ActorClass, float] = {
            ActorClass.HUMAN: 0.0, ActorClass.LLM: 0.0}
        self._last_human_seen: float = float("-inf")
        self._idle_reserved_total: int = 0   # diagnostic: idle-reserve decisions
        # When a bulk llm job was last admitted or gave its slot up: the bulk starvation clock.
        self._bulk_llm_served_at: float = float("-inf")
        # One fairq.FairState per (class, fair group) with queued jobs, dropped when that group's
        # line empties. Like every other field it is touched only from the gate's one event loop
        # (or a synchronous caller), which serializes the scheduler; no thread reaches it.
        self._fair_states: dict[tuple, fairq.FairState] = {}
        # Places held per GPU type (cfg.per_type), from admission to release_type.
        self._type_held: dict[str, int] = {}

    def _type_free(self, job: Job) -> bool:
        """Whether ``job``'s GPU type has a place free; a job with no type always has."""
        return (job.gpu_type is None or self.cfg.per_type is None
                or self._type_held.get(job.gpu_type, 0) < self.cfg.per_type)

    def type_busy(self, gpu_type: str) -> bool:
        return (self.cfg.per_type is not None
                and self._type_held.get(gpu_type, 0) >= self.cfg.per_type)

    def release_type(self, gpu_type: str | None) -> None:
        """Give back a place of ``gpu_type`` that an admission took."""
        if gpu_type is None or gpu_type not in self._type_held:
            return
        self._type_held[gpu_type] -= 1
        if self._type_held[gpu_type] <= 0:
            del self._type_held[gpu_type]

    def submit(self, job: Job) -> Job:
        if job.job_id is None or job.job_id == "":
            job.job_id = f"j{next(_counter)}"
        if job.actor is ActorClass.HUMAN and job.enqueue_time > self._last_human_seen:
            self._last_human_seen = job.enqueue_time
        q = self._queues[job.actor]
        q.setdefault(job.agent_id, deque()).append(job)
        self._turns[job.actor].setdefault(_group(job.agent_id), None)
        if job.actor is ActorClass.HUMAN:
            cb = getattr(self, "_on_human_submit", None)
            if cb is not None:
                cb()
        return job

    def make_job(self, agent_id: str, actor: ActorClass | str, *,
                 now: float, cost_hint: float = 0.5, label: str = "",
                 payload: object = None, job_id: str | None = None,
                 short: bool = False, resumed: bool = False,
                 fair: bool = False, weight: int = 1, background: bool = False,
                 gpu_type: str | None = None) -> Job:
        return Job(
            job_id=job_id or f"j{next(_counter)}",
            agent_id=agent_id, actor=ActorClass.coerce(actor),
            cost_hint=max(1e-3, float(cost_hint)), enqueue_time=now,
            label=label, payload=payload, short=bool(short),
            resumed=bool(resumed), fair=bool(fair),
            weight=max(1, int(weight)) if fair else 1,
            background=bool(background) and bool(fair), gpu_type=gpu_type)

    def _is_bulk_llm(self, job: Job) -> bool:
        return job.actor is ActorClass.LLM and not job.short

    def _decay(self, now: float) -> None:
        dt = now - self._last_decay
        if dt <= 0:
            return
        factor = 0.5 ** (dt / self.cfg.window_sec)
        self._credit[ActorClass.HUMAN] *= factor
        self._credit[ActorClass.LLM] *= factor
        self._last_decay = now

    def _llm_share(self) -> float:
        h = self._credit[ActorClass.HUMAN]
        l = self._credit[ActorClass.LLM]
        total = h + l
        if total <= 0:
            return 0.0
        return l / total

    def _projected_llm_share(self) -> float:
        """The share floor admits on this: a cold pump cannot over-grant LLM before a release."""
        h = self._credit[ActorClass.HUMAN] + self._inflight_cost[ActorClass.HUMAN]
        l = self._credit[ActorClass.LLM] + self._inflight_cost[ActorClass.LLM]
        total = h + l
        if total <= 0:
            return 0.0
        return l / total

    def _pending(self, actor: ActorClass) -> bool:
        """A queued ``actor`` job that may start now: its GPU type has a place free."""
        return any(self._type_free(j) for dq in self._queues[actor].values() for j in dq)

    def is_running(self, job_id: str) -> bool:
        return job_id in self._running

    def _unqueue(self, actor: ActorClass, agent_id: str) -> None:
        """Drop the agent's empty line, and its group's turn when it was the group's last agent."""
        q = self._queues[actor]
        del q[agent_id]
        g = _group(agent_id)
        if not any(_group(k) == g for k in q):
            self._turns[actor].pop(g, None)
            self._fair_states.pop((actor, g), None)

    def cancel_queued(self, job_id: str) -> bool:
        """Remove a still-queued job; True if found. Running jobs go through :meth:`release`."""
        for actor in (ActorClass.HUMAN, ActorClass.LLM):
            q = self._queues[actor]
            for agent_id, dq in list(q.items()):
                for i, job in enumerate(dq):
                    if job.job_id == job_id:
                        del dq[i]
                        if not dq:
                            self._unqueue(actor, agent_id)
                        return True
        return False

    def _pop_fair(self, actor: ActorClass, g: str, agents: list, want, now: float) -> Job | None:
        """The fresh job of fair group ``g`` that ``fairq.pick`` names among those ``want``
        accepts, charging the group's stride state; None when it accepts none."""
        q = self._queues[actor]
        cands = [(agent_id, j) for agent_id in agents for j in q[agent_id]
                 if want is None or want(j)]
        if not cands:
            return None
        state = self._fair_states.setdefault((actor, g), fairq.FairState())
        waiters = [fairq.Waiter(agent_id, j.weight, j.enqueue_time, j.background)
                   for agent_id, j in cands]
        # a sub-client whose jobs the filter left out still waits: keep its place in the turns
        offered = {agent_id for agent_id, _ in cands}
        rest = [a for a in agents if q[a] and a not in offered]
        agent_id, job = cands[fairq.pick(waiters, state, now, also_waiting=rest)]
        dq = q[agent_id]
        dq.remove(job)
        if not dq:
            self._unqueue(actor, agent_id)
        return job

    def _pop_round_robin(self, actor: ActorClass, want=None,
                         now: float = 0.0) -> Job | None:
        """Pop the next job for ``actor``, group by group then agent by agent (a fair group by
        ``_pop_fair``); ``want`` filters."""
        q = self._queues[actor]
        turns = self._turns[actor]
        for g in list(turns):
            agents = [k for k in q if _group(k) == g]
            if any(j.fair for k in agents for j in q[k]):
                job = self._pop_fair(actor, g, agents, want, now)
                if job is None:
                    continue
                if g in turns:
                    turns.move_to_end(g)
                return job
            for agent_id in agents:
                dq = q[agent_id]
                if not dq:
                    self._unqueue(actor, agent_id)
                    continue
                if want is None:
                    job = dq.popleft()
                else:
                    job = next((j for j in dq if want(j)), None)
                    if job is None:
                        continue
                    dq.remove(job)
                if dq:
                    del q[agent_id]
                    q[agent_id] = dq
                else:
                    self._unqueue(actor, agent_id)
                if g in turns:
                    turns.move_to_end(g)
                return job
        return None

    def _take_oldest(self, actor: ActorClass, want) -> Job | None:
        """The oldest queued ``actor`` job ``want`` accepts, a resumed job first."""
        q = self._queues[actor]
        best = None

        def key(j):
            return (not j.resumed, j.enqueue_time)
        for agent_id, dq in q.items():
            for j in dq:
                if want(j) and (best is None or key(j) < key(best[1])):
                    best = (agent_id, j)
        if best is None:
            return None
        agent_id, job = best
        dq = q[agent_id]
        dq.remove(job)
        if not dq:
            self._unqueue(actor, agent_id)
        return job

    def _bulk_llm_starved(self, now: float) -> bool:
        """Queued bulk llm work has gone ``short_starve_s`` without a slot. Bulk running on
        another slot does not count, or short jobs could hold the remaining slots forever. Nor
        does bulk whose GPU type is busy, which no free slot could start, or it would hold the
        short jobs of other types back."""
        oldest = None
        for dq in self._queues[ActorClass.LLM].values():
            for j in dq:
                if (not j.short and self._type_free(j)
                        and (oldest is None or j.enqueue_time < oldest)):
                    oldest = j.enqueue_time
        if oldest is None:
            return False
        since = max(self._bulk_llm_served_at, oldest)
        return now - since >= self.cfg.short_starve_s

    def _pop_next(self, actor: ActorClass, now: float) -> Job | None:
        """A short llm job while bulk is not starved, then a resumed job, then round-robin. Only
        jobs whose GPU type has a place free are taken."""
        free = self._type_free
        want = free
        if actor is ActorClass.LLM and self.cfg.short_first:
            if not self._bulk_llm_starved(now):
                # Fresh short jobs go round-robin: one client's burst cannot block another.
                job = self._take_oldest(actor, lambda j: j.short and j.resumed and free(j))
                if job is None:
                    job = self._pop_round_robin(actor, lambda j: j.short and free(j), now)
                if job is not None:
                    return job
            else:
                want = (lambda j: not j.short and free(j))      # starved: bulk first
        resumed = self._take_oldest(actor, lambda j: j.resumed and want(j))
        if resumed is not None:
            return resumed
        return self._pop_round_robin(actor, want, now)

    def short_waiting(self) -> bool:
        """A short llm job is queued. With a zero starvation budget bulk would always take the
        freed slot, so never ask for a yield then."""
        if not self.cfg.short_first or self.cfg.short_starve_s <= 0:
            return False
        return any(j.short for dq in self._queues[ActorClass.LLM].values()
                   for j in dq)

    def _choose(self, now: float) -> ActorClass | None:
        """The class to dispatch next per the module policy, or None; does not mutate queues."""
        cfg = self.cfg
        n_h = self._running_by_class[ActorClass.HUMAN]
        n_l = self._running_by_class[ActorClass.LLM]
        if n_h + n_l >= cfg.total_slots:
            return None
        has_h = self._pending(ActorClass.HUMAN)
        has_l = self._pending(ActorClass.LLM)
        if not has_h and not has_l:
            return None

        if has_l and n_l < cfg.min_llm_slots:
            return ActorClass.LLM

        # The projected share stops a cold acquire_all() pump at the floor.
        if has_l and self._projected_llm_share() < cfg.min_llm_share:
            breaches_headroom = has_h and (
                n_l >= cfg.total_slots - cfg.human_headroom)
            if not breaches_headroom:
                return ActorClass.LLM

        if has_h:
            return ActorClass.HUMAN

        # Optionally hold human headroom idle-ready while a human was recently active.
        if has_l:
            if cfg.reserve_headroom_idle and cfg.human_headroom > 0:
                human_recent = (now - self._last_human_seen) <= cfg.headroom_hold_sec
                if human_recent and n_l >= cfg.total_slots - cfg.human_headroom:
                    self._idle_reserved_total += 1
                    return None
            return ActorClass.LLM
        return None

    def acquire(self, now: float) -> Job | None:
        self._decay(now)
        cls = self._choose(now)
        if cls is None:
            return None
        job = self._pop_next(cls, now)
        if job is None:
            return None
        if job.gpu_type is not None and self.cfg.per_type is not None:
            self._type_held[job.gpu_type] = self._type_held.get(job.gpu_type, 0) + 1
        self._start(job, now)
        if self._is_bulk_llm(job):
            job.prev_bulk_served_at = self._bulk_llm_served_at
            self._bulk_llm_served_at = now
        elif job.short and cls is ActorClass.LLM:
            self._short_dispatched += 1
        wait = now - job.enqueue_time
        self._dispatched[cls] += 1
        self._wait_total[cls] += wait
        if wait > self._wait_max[cls]:
            self._wait_max[cls] = wait
        return job

    def admit_now(self, job: Job, now: float) -> None:
        """Count ``job`` as running at once, past ``total_slots`` if they are full: a call that
        may already be on a GPU (a parked batch job Modal may now run). ``_choose`` then admits
        nothing until the running count is back under ``total_slots``."""
        self._start(job, now)

    def _start(self, job: Job, now: float) -> None:
        job.start_time = now
        self._running[job.job_id] = job
        self._running_by_class[job.actor] += 1
        self._inflight_cost[job.actor] += max(0.0, float(job.cost_hint or 0.0))

    def acquire_all(self, now: float) -> list[Job]:
        out: list[Job] = []
        while True:
            job = self.acquire(now)
            if job is None:
                return out
            out.append(job)

    def unaccount_dispatch(self, job: Job, now: float) -> None:
        """Undo ``acquire``'s dispatch metrics for a job that never ran; ``_wait_max`` is not
        invertible and is left as a bounded glitch."""
        cls = job.actor
        self.forget_admission(job)
        self._dispatched[cls] = max(0, self._dispatched[cls] - 1)
        self._wait_total[cls] = max(
            0.0, self._wait_total[cls] - max(0.0, now - job.enqueue_time))

    def forget_admission(self, job: Job) -> None:
        """An admitted job never ran: restore the bulk starvation clock and keep its release
        from restarting it."""
        if self._is_bulk_llm(job) and job.prev_bulk_served_at is not None \
                and self._bulk_llm_served_at == job.start_time:
            self._bulk_llm_served_at = job.prev_bulk_served_at
        job.vanished = True

    def release(self, job_id: str, now: float, gpu_sec: float | None = None) -> Job | None:
        job = self._running.pop(job_id, None)
        if job is None:
            return None
        self._decay(now)
        used = gpu_sec if gpu_sec is not None else (
            (now - job.start_time) if job.start_time is not None else job.cost_hint)
        used = max(0.0, float(used))
        job.finish_time = now
        job.gpu_sec = used
        self._running_by_class[job.actor] -= 1
        self._bulk_llm_released(job, now)
        self._inflight_cost[job.actor] = max(
            0.0, self._inflight_cost[job.actor] - max(0.0, float(job.cost_hint or 0.0)))
        self._credit[job.actor] += used
        return job

    def _bulk_llm_released(self, job: Job, now: float) -> None:
        """A bulk llm job gave its slot up: the bulk starvation clock starts now."""
        if self._is_bulk_llm(job) and not job.vanished:
            self._bulk_llm_served_at = max(self._bulk_llm_served_at, now)

    def pending_counts(self) -> dict[str, int]:
        return {
            "human": sum(len(dq) for dq in self._queues[ActorClass.HUMAN].values()),
            "llm": sum(len(dq) for dq in self._queues[ActorClass.LLM].values()),
        }

    def stats(self, now: float | None = None) -> dict:
        if now is not None:
            self._decay(now)
        pend = self.pending_counts()
        disp_h = self._dispatched[ActorClass.HUMAN]
        disp_l = self._dispatched[ActorClass.LLM]
        return {
            "config": {
                "total_slots": self.cfg.total_slots,
                "min_llm_share": self.cfg.min_llm_share,
                "min_llm_slots": self.cfg.min_llm_slots,
                "human_headroom": self.cfg.human_headroom,
                "window_sec": self.cfg.window_sec,
            },
            "running": {
                "human": self._running_by_class[ActorClass.HUMAN],
                "llm": self._running_by_class[ActorClass.LLM],
                "free": max(0, self.cfg.total_slots - len(self._running)),
                # parked batch jobs counted again past the slots (admit_now), only while there are
                **({"over": len(self._running) - self.cfg.total_slots}
                   if len(self._running) > self.cfg.total_slots else {}),
            },
            "pending": pend,
            "recent_gpu_share": {
                "human": round(1.0 - self._llm_share(), 4),
                "llm": round(self._llm_share(), 4),
                "llm_floor": self.cfg.min_llm_share,
                "llm_floor_met": self._llm_share() >= self.cfg.min_llm_share
                or pend["llm"] == 0,
            },
            "dispatched": {"human": disp_h, "llm": disp_l},
            "mean_wait_sec": {
                "human": round(self._wait_total[ActorClass.HUMAN] / disp_h, 4) if disp_h else 0.0,
                "llm": round(self._wait_total[ActorClass.LLM] / disp_l, 4) if disp_l else 0.0,
            },
            "max_wait_sec": {
                "human": round(self._wait_max[ActorClass.HUMAN], 4),
                "llm": round(self._wait_max[ActorClass.LLM], 4),
            },
        }


@dataclass
class Arrival:
    time: float
    agent_id: str
    actor: ActorClass
    cost: float
    label: str = ""


@dataclass
class SimResult:
    completed: list[Job]
    human_waits: list[float]
    llm_waits: list[float]
    llm_gpu_share: float
    makespan: float
    sched: FairShareScheduler

    def pct(self, waits: list[float], q: float) -> float:
        if not waits:
            return 0.0
        s = sorted(waits)
        idx = min(len(s) - 1, int(q * len(s)))
        return s[idx]


def simulate(arrivals: list[Arrival], config: SchedulerConfig,
             tick: float = 0.01) -> SimResult:
    """Feed ``arrivals`` into the scheduler on a fixed-step clock until all work drains; returns
    per-class waits and the realized LLM share for the invariant tests."""
    sched = FairShareScheduler(config)
    pending = sorted(arrivals, key=lambda a: a.time)
    ai = 0
    now = 0.0
    completed: list[Job] = []
    finish_at: dict[str, float] = {}
    human_waits: list[float] = []
    llm_waits: list[float] = []
    last_arrival = pending[-1].time if pending else 0.0
    guard = 0
    max_iters = int((last_arrival + sum(a.cost for a in arrivals) + 10) / tick) + 100000
    while guard < max_iters:
        guard += 1
        while ai < len(pending) and pending[ai].time <= now + 1e-9:
            a = pending[ai]
            ai += 1
            sched.submit(sched.make_job(
                a.agent_id, a.actor, now=a.time, cost_hint=a.cost, label=a.label))
        for jid in [j for j, t in finish_at.items() if t <= now + 1e-9]:
            t = finish_at.pop(jid)
            job = sched.release(jid, t)
            if job is not None:
                completed.append(job)
                # start_time can be 0.0, which is falsy.
                started = job.start_time if job.start_time is not None else 0.0
                w = started - job.enqueue_time
                (human_waits if job.actor is ActorClass.HUMAN else llm_waits).append(w)
        for job in sched.acquire_all(now):
            finish_at[job.job_id] = now + job.cost_hint
        if ai >= len(pending) and not finish_at and not sched._running \
                and sched.pending_counts() == {"human": 0, "llm": 0}:
            break
        now = round(now + tick, 6)

    h_gpu = sum(j.gpu_sec or 0 for j in completed if j.actor is ActorClass.HUMAN)
    l_gpu = sum(j.gpu_sec or 0 for j in completed if j.actor is ActorClass.LLM)
    total = h_gpu + l_gpu
    return SimResult(
        completed=completed, human_waits=human_waits, llm_waits=llm_waits,
        llm_gpu_share=(l_gpu / total if total else 0.0),
        makespan=now, sched=sched)


class AsyncFairShareGate:
    """Asyncio admission gate over :class:`FairShareScheduler`: each ``acquire`` awaits a future
    that ``_pump`` resolves in policy order. Cancellation before or after admission never leaks
    a slot; the caller releases when its work completes."""

    def __init__(self, scheduler: FairShareScheduler, clock=time.monotonic):
        self._sched = scheduler
        self._clock = clock

    @property
    def scheduler(self) -> FairShareScheduler:
        return self._sched

    def _pump(self, now: float) -> None:
        while True:
            job = self._sched.acquire(now)
            if job is None:
                break
            fut: asyncio.Future = job.payload
            if fut is None or fut.cancelled() or fut.done():
                # The waiter vanished between submit and admission: undo the dispatch metrics and
                # give the slot and its GPU type's place straight back.
                self._sched.unaccount_dispatch(job, now)
                self._sched.release(job.job_id, now)
                self._sched.release_type(job.gpu_type)
                continue
            fut.set_result(job.job_id)

    async def acquire(self, agent_id: str, actor: ActorClass | str, *,
                      cost_hint: float = 0.5, label: str = "",
                      short: bool = False, resumed: bool = False,
                      fair: bool = False, weight: int = 1,
                      background: bool = False, gpu_type: str | None = None) -> str:
        """Block until policy admits this caller; returns the ticket (job_id). With a
        ``gpu_type`` the admission also takes a place of that type, which the caller gives back
        with :meth:`release_type`."""
        now = self._clock()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        job = self._sched.make_job(
            agent_id, actor, now=now, cost_hint=cost_hint, label=label,
            payload=fut, short=short, resumed=resumed, fair=fair,
            weight=weight, background=background, gpu_type=gpu_type)
        self._sched.submit(job)
        self._pump(now)
        try:
            await fut
        except asyncio.CancelledError:
            now2 = self._clock()
            if self._sched.is_running(job.job_id):
                # admitted, but this caller never took the ticket
                self._sched.forget_admission(job)
                self._sched.release(job.job_id, now2)   # admitted → free slot
                self._sched.release_type(job.gpu_type)
                self._pump(now2)
            else:
                self._sched.cancel_queued(job.job_id)   # still queued → drop
            raise
        return job.job_id

    def admit_now(self, agent_id: str, actor: ActorClass | str, *,
                  cost_hint: float = 0.5, label: str = "") -> str:
        """Count a call already on a GPU as running at once (``FairShareScheduler.admit_now``);
        returns its ticket."""
        now = self._clock()
        job = self._sched.make_job(agent_id, actor, now=now, cost_hint=cost_hint, label=label)
        self._sched.admit_now(job, now)
        return job.job_id

    def release(self, ticket: str, *, gpu_sec: float | None = None) -> None:
        now = self._clock()
        self._sched.release(ticket, now, gpu_sec=gpu_sec)
        self._pump(now)

    def release_type(self, gpu_type: str | None) -> None:
        self._sched.release_type(gpu_type)
        self._pump(self._clock())

    def stats(self) -> dict:
        return self._sched.stats(self._clock())
