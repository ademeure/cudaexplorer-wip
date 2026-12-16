"""Fair turns between people wherever one person's work waits behind another's.

Every point where users queue picks its next waiter by the same rule:
- KernelScope's capacity slot (serve/lanes.py);
- KernelBox's GPU turn on a token marked fair (kernelbox.priority_scheduler).

The rule:
- Aging comes first. A person who has waited ``AGE_S`` seconds or more since their own last turn (or
  since they began to wait) goes next, the longest-waiting first. A person whose turns keep coming never
  ages, however deep their queue, so a flood cannot turn the order into first come, first served.
- Otherwise people take turns by stride scheduling. Each key has a pass value, a grant adds
  ``1 / weight`` to it, and the waiting key with the smallest pass goes next, a tie to whoever was served
  least recently. An admin weighs ``ADMIN_WEIGHT`` and everyone else ``USER_WEIGHT``. So while a key keeps
  waiting it gets at least ``weight / sum(weights)`` of the turns, however much the others send.
- A key that starts waiting begins at the current virtual time, or at its own pass if that is later: a
  key whose queue just emptied after a turn keeps its charge, so sending one request at a time buys no
  extra turns. Nothing is remembered once the whole queue is empty.
- Within one key, a waiter that has waited ``AGE_S`` goes first; then its interactive waiters go before
  its background ones (an agent's work, which counts against its owner's share), oldest first.

Stdlib only: every unit may import it.
"""
from __future__ import annotations

import ipaddress
import threading
from fractions import Fraction
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ADMIN_WEIGHT = 3
USER_WEIGHT = 1
AGE_S = 10.0


def fair_key(person: Optional[str], role: Optional[str] = None,
             addr: Optional[str] = None, sid: Optional[str] = None) -> Tuple[str, int]:
    """-> (key, weight) for one request, by the first rule that applies: the person it is for
    (``"p:<person>"``, an admin weighing ADMIN_WEIGHT), else its trusted client address
    (``"a:<addr>"``, IPv6 per /64, so new session keys from one address buy no extra turns), else
    its session id (``"s:<sid>"``), else one shared anonymous key. Only a person can be an admin."""
    if person:
        return "p:" + str(person), (ADMIN_WEIGHT if role == "admin" else USER_WEIGHT)
    if addr:
        return "a:" + _addr_key(addr), USER_WEIGHT
    if sid:
        return "s:" + str(sid), USER_WEIGHT
    return "s:", USER_WEIGHT


def _addr_key(addr: str) -> str:
    raw = str(addr).strip()
    try:
        ip = ipaddress.ip_address(raw.strip("[]"))
    except ValueError:
        return raw
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


@dataclass(frozen=True)
class Waiter:
    """One waiter: its key and weight (``fair_key``), when it began to wait (``time.monotonic()``),
    and whether it is background work, which waits only behind its own key's interactive work."""
    key: str
    weight: int
    enqueued_at: float
    background: bool = False


# A key whose queue emptied is remembered while its pass is still ahead of the virtual time (it had
# its turn), and at most this many such keys are kept, the furthest ahead first.
_REMEMBER_MAX = 1024


class FairState:
    """One point's turns: each key's pass, when each was last served, which keys were waiting after the
    last grant, and the virtual time. Its owner keeps one per point and touches it only under that
    point's own lock. It holds no waiters; it is bounded by the queue plus ``_REMEMBER_MAX`` keys whose
    queue just emptied, and it is cleared whenever the queue empties."""
    __slots__ = ("passes", "served", "waiting", "vtime")

    # passes are exact fractions: in floats, three turns of 1/3 fall short of one turn of 1, and the
    # tie between them would never be seen as one
    def __init__(self) -> None:
        self.passes: Dict[str, Fraction] = {}
        self.served: Dict[str, float] = {}
        self.waiting: set = set()
        self.vtime = Fraction(0)

    def clear(self) -> None:
        self.passes.clear()
        self.served.clear()
        self.waiting.clear()
        self.vtime = Fraction(0)


def pick(waiters: Sequence[Waiter], state: FairState, now: float,
         also_waiting: Iterable[str] = ()) -> int:
    """-> the index in ``waiters`` of the one to grant next (the module's rule), charging its key in
    ``state``. A caller that grants a reservation outside the fair order leaves that waiter out.
    ``also_waiting`` names keys with work still queued that this pick may not choose (a filter left
    it out): they keep their place, neither losing it nor banking turns while hidden."""
    if not waiters:
        raise ValueError("pick needs at least one waiter")
    weight: Dict[str, int] = {}
    oldest: Dict[str, Tuple[float, int]] = {}
    for i, w in enumerate(waiters):
        weight[w.key] = max(weight.get(w.key, 1), max(1, int(w.weight)))
        mark = (w.enqueued_at, i)
        if w.key not in oldest or mark < oldest[w.key]:
            oldest[w.key] = mark
    held = {k for k in also_waiting if k in state.waiting and k in state.passes}
    steady = [state.passes[k] for k in set(weight) | held if k in state.waiting and k in state.passes]
    vtime = max(state.vtime, min(steady)) if steady else state.vtime
    for k in weight:
        if k not in state.waiting:            # new, or back after its queue emptied
            state.passes[k] = max(state.passes.get(k, vtime), vtime)
    never = float("-inf")

    def waited(k: str) -> float:              # since its last turn, or since it began to wait
        return now - max(oldest[k][0], state.served.get(k, never))
    aged = [k for k in weight if waited(k) >= AGE_S]
    if aged:
        key = max(aged, key=lambda k: (waited(k), -oldest[k][1]))
    else:
        key = min(weight, key=lambda k: (state.passes[k], state.served.get(k, never), oldest[k]))
    mine = [i for i, w in enumerate(waiters) if w.key == key]
    chosen = min(mine, key=lambda i: (now - waiters[i].enqueued_at < AGE_S,
                                      waiters[i].background, waiters[i].enqueued_at, i))
    state.passes[key] += Fraction(1, weight[key])
    state.served[key] = now
    left = {w.key for i, w in enumerate(waiters) if i != chosen} | held
    state.waiting = left
    if not left:
        state.clear()
        return chosen
    state.vtime = max(vtime, min(state.passes[k] for k in left))
    gone = [k for k in state.passes if k not in left]
    for k in gone:
        if state.passes[k] <= state.vtime:
            del state.passes[k]
    ahead = sorted((k for k in state.passes if k not in left), key=lambda k: state.passes[k])
    for k in ahead[:max(0, len(ahead) - _REMEMBER_MAX)]:
        del state.passes[k]
    for k in [k for k in state.served if k not in state.passes]:
        del state.served[k]
    return chosen


class _Ticket:
    __slots__ = ("waiter", "demand", "person", "granted", "event")

    def __init__(self, waiter: Waiter, demand: int, person: bool) -> None:
        self.waiter = waiter
        self.demand = demand
        self.person = person
        self.granted = False
        self.event = threading.Event()


class FairGate:
    """At most ``slots`` holders at once among threads, plus ``reserved`` slots that only a person's
    request may take (``acquire(person=True)``). A freed slot goes straight to the waiter ``pick``
    names, so a free slot never sits beside a waiter it could serve. ``acquire`` and ``release``
    behave as a semaphore's for a caller with no key, which waits as the shared anonymous key.

    A person goes before everyone else: a person's waiter takes any free slot before a waiter who is
    not a person, and a request that is not a person's takes a slot only while fewer than ``slots`` of
    them hold one, so the ``reserved`` slots stay free for people however much other work waits. Fair
    turns (``pick``) decide among the people, and among the rest.

    Each holder also counts for its ``demand`` (acquire's, 1 by default) in ``demand()`` while it holds
    its slot, and its ``release`` passes the same ``demand`` and ``person`` back: the serve's fork gate
    publishes the demand as the CPUs its running ops keep busy."""

    def __init__(self, slots: int, *, reserved: int = 0, clock: Callable[[], float] = time.monotonic,
                 on_change: Optional[Callable[[], None]] = None) -> None:
        self._lock = threading.Lock()
        self._shared = max(1, int(slots))
        self._slots = self._shared + max(0, int(reserved))
        self._free = self._slots
        self._others = 0                       # holders that are not a person's
        self._demand = 0
        # called outside the lock after every take and give-back, so a reader of in_use() or demand()
        # (the serve's fork gate) sees each change; it must not raise
        self._on_change = on_change
        self._state = FairState()
        self._waiting: List[_Ticket] = []
        self._clock = clock

    def _may_take_locked(self, person: bool) -> bool:
        return self._free > 0 and (person or self._others < self._shared)

    def _take_locked(self, demand: int, person: bool) -> None:
        self._free -= 1
        self._demand += demand
        if not person:
            self._others += 1

    def _give_back_locked(self, demand: int, person: bool) -> None:
        self._free += 1
        self._demand -= int(demand)
        if not person:
            self._others -= 1

    def acquire(self, blocking: bool = True, timeout: Optional[float] = None, *,
                key: str = "s:", weight: int = USER_WEIGHT, background: bool = False,
                cancelled: Optional[Callable[[], bool]] = None, poll_s: float = 0.25,
                demand: int = 1, person: bool = False):
        """Take a slot -> True, or False when ``timeout`` ran out (or, not ``blocking``, none was
        free), or None when ``cancelled()`` turned true first (checked every ``poll_s``). A taken slot
        counts for ``demand`` in ``demand()`` until ``release(demand, person=person)``. ``person``
        lets the request take a reserved slot and go before every waiter who is not a person."""
        demand, person = int(demand), bool(person)
        with self._lock:
            # a waiter this request may not pass: any person's, and for the rest anyone's
            ahead = any(t.person for t in self._waiting) if person else bool(self._waiting)
            took = self._may_take_locked(person) and not ahead
            if took:
                self._take_locked(demand, person)
            elif not blocking:
                return False
            else:
                ticket = _Ticket(Waiter(key, weight, self._clock(), background), demand, person)
                self._waiting.append(ticket)
        if took:
            self._changed()
            return True
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        try:
            while True:
                left = None if deadline is None else deadline - time.monotonic()
                if ticket.event.wait(poll_s if left is None else max(0.0, min(poll_s, left))):
                    break
                if cancelled is not None and cancelled():
                    outcome = None
                elif deadline is not None and time.monotonic() >= deadline:
                    outcome = False
                else:
                    continue
                with self._lock:
                    if not ticket.granted:
                        self._waiting.remove(ticket)
                        return outcome
                break                          # granted just as it gave up: the slot is its own
            if cancelled is not None and cancelled():
                self.release(demand, person=person)   # it was cancelled while the grant arrived
                return None
            # the releaser tells on_change only after the grant woke this holder, so a reader this
            # holder asks next (the serve's fork gate) must already count it: tell it here first
            self._changed()
            return True
        except BaseException:
            # a raising cancel check (or an interrupt) leaves no ticket queued and no slot taken
            with self._lock:
                gave_back = ticket.granted
                if gave_back:
                    self._give_back_locked(demand, person)
                    self._grant_locked()
                elif ticket in self._waiting:
                    self._waiting.remove(ticket)
            if gave_back:
                self._changed()
            raise

    def release(self, demand: int = 1, *, person: bool = False) -> None:
        """Give back a slot taken with ``demand`` and ``person``."""
        with self._lock:
            self._give_back_locked(demand, bool(person))
            self._grant_locked()
        self._changed()

    def grow(self, slots: int) -> None:
        """Add ``slots`` shared slots, which waiters take at once (a serve that gains lanes after it made its
        gate: KernelScope's guest serve, one slot for each of its arch lanes)."""
        slots = max(0, int(slots))
        with self._lock:
            self._shared += slots
            self._slots += slots
            self._free += slots
            self._grant_locked()
        self._changed()

    def in_use(self) -> int:
        """The slots held now, a slot just granted to a waiter included."""
        with self._lock:
            return self._slots - self._free

    def demand(self) -> int:
        """The holders' demand now: the sum of each held slot's ``demand``."""
        with self._lock:
            return self._demand

    def _changed(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:                  # noqa: BLE001 - a reader's view, never the gate's turn
                pass

    def _grant_locked(self) -> None:
        while self._free > 0 and self._waiting:
            # people first, then the rest while a shared slot is free; fair turns within each
            people = [t for t in self._waiting if t.person]
            cands = people or (list(self._waiting) if self._may_take_locked(False) else [])
            if not cands:
                return
            hidden = [t.waiter.key for t in self._waiting if t not in cands]
            ticket = cands[pick([t.waiter for t in cands], self._state, self._clock(), hidden)]
            self._waiting.remove(ticket)
            self._take_locked(ticket.demand, ticket.person)
            ticket.granted = True
            ticket.event.set()

    def waiting(self) -> List[Waiter]:
        """The waiters now queued, oldest first."""
        with self._lock:
            return sorted((t.waiter for t in self._waiting), key=lambda w: w.enqueued_at)
