"""The door's seats: at most ``seats`` people work at once, and everyone else waits in line for one.

A seat belongs to a person, the person id of a door session (door_people.py), never to an address or a connection,
so one person holds one seat or one place however many tabs, browsers or agents they use, and a cookie the door does
not take for a person is no one here. Each person the room knows is in one of four states:

    seated   their requests go on to their serve
    waiting  in line; place 1 is next. The place is kept while their page asks at least every LINE_KEEP_S
    turn     a seat is held for them for ``turn_s``, and is theirs once they take it (Room.take)
    away     they lost their seat while someone waited, because they did nothing for ``idle_s`` or held it past
             ``limit_s``, or they missed their turn, or a newcomer of their network took back their seat idle for
             ``idle_s`` (below). They join the line again when they ask to (Room.join), by their agent's work, or by
             any visit AWAY_KEEP_S after their line page last asked

A seat is taken back only for a person who is waiting, so nobody is moved while nobody waits, except that a newcomer
of a network that holds its share takes back that network's idle seats (below). For the people waiting, idle seats
go first, the longest idle first. For the people still short of a seat after that, the seats held longest that are
within WARN_S of ``limit_s`` are warned, each goes WARN_S after its first warning, and a warning clears once nobody
is short of that seat any more (Room._limit). So a seat goes at its limit only after a warning WARN_S ahead, which
the door repeats LAST_WARN_S ahead, and only while someone still waits for it. A person the room does not know is
seated at once when a seat is free (no one sits in it or holds it as a turn) and nobody waits, and otherwise joins
the end of the line (Room._arrive). Only a request that does something keeps a seat: a page's own polls keep a place
in line but never a seat, and a poll that finds a free seat takes it as idle already, so it goes to the first person
who comes to wait. A line page that is shown and finds its person seated loads their workspace (kernelscope
webui/line.js), and that load counts as doing something, as any page load does.

Where the door is told client addresses, the people of one network (door_logins.wide_network_of: an IPv4 address or
an IPv6 /48) hold at most ``per_network`` seats, turns and places in line together, PER_NETWORK unless the install
sets another number. A newcomer from a network that holds its share takes back the seats of that network's people
that have been idle for ``idle_s``, the longest idle first, as someone waiting would, so seats its people walked away
from never keep the next of them out. Their holders are away for NETWORK, which their line says in its own words.
When there are not enough such seats, the newcomer is told so (NETWORK_FULL)
and kept nowhere, so one client with many accounts holds no more of the room than one network may. Every seat counts
toward the share, idle or not, because a held person is never checked against it again: a share that skipped idle
seats would let their holders come back past it. Who is held and working is never moved for the share, and a person
with no network ('', a client the door cannot place) is never counted (Room._arrive).

The room's settings are the install's (ROOM_SETTINGS, read by settings()): the three times and one network's share.
SEAT_IDLE_S, TURN_S, SEAT_LIMIT_S and PER_NETWORK are what they are when unset.

The seats and the line live in memory and are written to ``room.json`` beside the person registry within
SAVE_AFTER_S of each change, so a restart of the door keeps who is seated and the order of the line. Every clock
starts again at the load, as if each person had just asked or just taken their seat. The networks are kept in memory
only, never in room.json, so after a restart each person counts for the network of their next request.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import door_people

SEAT_IDLE_S = 3 * 60        # a seat with no action this long goes to someone waiting
TURN_S = 90                 # how long the first in line has to take a seat that freed
SEAT_LIMIT_S = 60 * 60      # a seat held this long goes to someone waiting, after the warnings (0: never)
PER_NETWORK = 2             # seats, turns and places in line one network's people hold together (0: no cap)
WARN_S = 10 * 60            # a seat at its limit goes this long after its first warning
LAST_WARN_S = 60            # and the door warns again this long before it goes (frontdoor.py SEAT_LAST)
LINE_KEEP_S = 2 * 60
AWAY_KEEP_S = 30 * 60
TEND_EVERY_S = 1.0          # the line's clocks are looked at no more often than this
SAVE_AFTER_S = 1.0          # a change reaches room.json within this long
FILE = "room.json"
SCHEMA = "kernelgod-door-room@1"
MAX_BYTES = 4 << 20         # far above what the registry's PEOPLE_MAX people can make

SEATED, WAITING, TURN, AWAY = "seated", "waiting", "turn", "away"
# why a person is away: their idle seat went to someone waiting, their turn passed, their seat went at its limit, or
# their idle seat went to a newcomer of their own network (the share, Room._arrive)
IDLE, MISSED, LIMIT, NETWORK = "idle", "missed", "limit", "network"
NETWORK_FULL = "network_full"   # the answer to a newcomer whose network holds its share: nothing of them is kept

# The install's settings of the room (install.json, which a re-install keeps: selfhost/installer.py SEATS_KEYS): each
# setting's name, what one of its units is in the Room argument's own (seconds for a time, 1 for a count), the least
# it may be, and the Room argument it sets.
ROOM_SETTINGS = {"seat_idle_minutes": (60, 1, "idle_s"), "turn_seconds": (1, 1, "turn_s"),
                 "seat_limit_minutes": (60, 0, "limit_s"), "seats_per_network": (1, 0, "per_network")}


def settings(install: dict) -> "tuple[dict, list]":
    """The Room arguments an install's settings give: each ROOM_SETTINGS name ``install`` sets to a whole number at or
    above that setting's least, in the Room argument's unit. Also the names it sets to anything else, which keep their
    defaults."""
    given, wrong = {}, []
    for name, (unit, least, arg) in ROOM_SETTINGS.items():
        if name not in install:
            continue
        value = install[name]
        if isinstance(value, int) and not isinstance(value, bool) and value >= least:
            given[arg] = value * unit
        else:
            wrong.append(name)
    return given, wrong


class Room:
    def __init__(self, seats: int, directory: "Path | None" = None, present=lambda pid: True, clock=time.monotonic,
                 idle_s: float = SEAT_IDLE_S, turn_s: float = TURN_S, limit_s: float = SEAT_LIMIT_S,
                 per_network: int = PER_NETWORK):
        """``seats`` people at most; ``directory`` holds room.json (None keeps nothing on disk); ``present`` says
        whether a person id is still someone the door lets in (in the registry and not suspended). Whoever is not
        is dropped from the room at its next look (_tend), so a delete, a forget or a suspension frees a seat
        within TEND_EVERY_S without the door telling the room. ``idle_s``, ``turn_s``, ``limit_s`` and
        ``per_network`` are the install's settings (settings()); a ``limit_s`` of 0 lets a working person keep their
        seat however long, and a ``per_network`` of 0 lets one network hold any number."""
        self.seats = seats
        self.idle_s, self.turn_s, self.limit_s, self.per_network = idle_s, turn_s, limit_s, per_network
        self.path = None if directory is None else Path(directory) / FILE
        self._present = present
        self._clock = clock
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._seated = {}       # person id -> when they last did something
        self._since = {}        # person id -> when they took their seat
        self._notice = {}       # person id -> when their seat goes at its limit, while they are warned
        self._turns = {}        # person id -> when their turn began
        self._waiting = {}      # person id -> when their page last asked, in the order they joined
        self._away = {}         # person id -> (since when, IDLE, MISSED, LIMIT or NETWORK)
        self._network = {}      # person id -> the network they last arrived from ('' for none), in memory only
        # person id -> the idle people its in-flight temporary-account seat reservation unseated, as (pid, when they
        # last acted, since when seated): skipped by _present, and given their seats back if the reservation fails
        self._reserving = {}
        self._tended = float("-inf")
        self._saver = None      # the timer that writes room.json, while one is due
        self._load()

    # ------------------------------------------------------------------ what the door asks

    def enter(self, pid: str, acted: bool = True, network: str = "") -> dict:
        """A request of ``pid``'s for their workspace, from ``network`` (door_logins.wide_network_of, '' for none),
        ``acted`` unless it is their page's own poll: their state after it (state_of)."""
        with self._lock:
            now = self._clock()
            self._tend(now)
            if pid in self._seated:
                if acted:
                    self._seated[pid] = now
            elif pid in self._waiting:
                self._waiting[pid] = now
            # away or at their turn: they come back by a press (join, take)
            elif not self._holds(pid) and not self._arrive(pid, now, acted, network):
                return {"state": NETWORK_FULL}
            self._note(pid, network)
            return self._state(pid, now)

    def ask(self, pid: str, network: str = "") -> dict:
        """The line page's poll: it keeps a waiting place, and brings in a person the room does not hold (one
        whose place lapsed while their tab slept) as a poll does (_arrive), but it seats nobody it holds. It keeps
        an away person away too, so their open tab does not join the line by itself and take a turn from people
        who wait. They come back by their press (join) or their agent's work, which the tab then shows.
        A tab whose device slept past AWAY_KEEP_S comes back as anyone new."""
        with self._lock:
            now = self._clock()
            self._tend(now)
            if pid in self._waiting:
                self._waiting[pid] = now
            elif pid in self._away:
                self._away[pid] = (now, self._away[pid][1])
            elif not self._holds(pid) and not self._arrive(pid, now, False, network):
                return {"state": NETWORK_FULL}
            self._note(pid, network)
            return self._state(pid, now)

    def take(self, pid: str, network: str = "") -> dict:
        """``pid`` takes the seat held for them (their turn): seated from now. A person the room no longer holds
        (their turn and then their time away lapsed) comes in as anyone new does; anyone else is as they were."""
        with self._lock:
            now = self._clock()
            self._tend(now)
            if self._turns.pop(pid, None) is not None:
                self._seat(pid, now, now)
                self._changed()
            elif not self._holds(pid) and not self._arrive(pid, now, True, network):
                return {"state": NETWORK_FULL}
            self._note(pid, network)
            return self._state(pid, now)

    def join(self, pid: str, network: str = "") -> dict:
        """``pid``, away, asks to wait again: the end of the line, or a seat at once when one is free and nobody
        waits. A person the room no longer holds comes in the same way (their time away lapsed just
        before the press); anyone else is as they were. A join is a newcomer's arrival for their network's share,
        so one past it leaves them held nowhere, and their page's asks bring them in once the share frees."""
        with self._lock:
            now = self._clock()
            self._tend(now)
            if self._away.pop(pid, None) is not None:
                self._changed()
            if not self._holds(pid) and not self._arrive(pid, now, True, network):
                return {"state": NETWORK_FULL}
            self._note(pid, network)
            return self._state(pid, now)

    def leave(self, pid: str, flush: bool = False) -> None:
        """``pid`` is gone: signed out, deleted, suspended or forgotten. Their seat, turn or place is free at once.
        A reservation never confirmed (reserve_seat: the account could not be made) gives the idle people it
        unseated their seats back while one is free, so a failed sign-up sends nobody away.
        When ``flush`` is True, any pending room.json write is flushed immediately so no deleted person
        id stays persisted on disk."""
        with self._lock:
            unseated = self._reserving.pop(pid, ())
            for others in self._reserving.values():   # and no other reservation keeps their id
                others[:] = [u for u in others if u[0] != pid]
            gone = [table.pop(pid, None) for table in (self._seated, self._turns, self._waiting, self._away)]
            self._since.pop(pid, None)
            self._notice.pop(pid, None)
            self._network.pop(pid, None)
            self._give_back(unseated)
            if any(g is not None for g in gone):
                self._changed()
                self._tended = float("-inf")        # a freed seat goes to the next person now, not in a second
                self._tend(self._clock())
        if flush:
            self.flush()

    def counts(self) -> dict:
        with self._lock:
            return {"seats": self.seats, SEATED: len(self._seated), TURN: len(self._turns),
                    WAITING: len(self._waiting), AWAY: len(self._away)}

    def _can_seat_locked(self, now: float, network: str = "") -> "str | None":
        """Under self._lock after _tend(now): None if a newcomer from ``network`` can be seated immediately,
        else NETWORK_FULL or 'seats_full'."""
        if self.seats <= 0:
            return None
        over = self._held_by(network) - self.per_network + 1 if network and self.per_network else 0
        if over > 0:
            net_idle = [held for held, last in self._seated.items()
                        if self._network.get(held) == network and last + self.idle_s <= now]
            if len(net_idle) < over:
                return NETWORK_FULL
        if self._waiting:
            return "seats_full"
        if self._free() > 0 or over > 0:
            return None
        if any(acted + self.idle_s <= now for acted in self._seated.values()):
            return None
        return "seats_full"

    def can_seat_now(self, network: str = "") -> "str | None":
        """Whether a newcomer from ``network`` can get an active seat immediately (None), or why not
        ('seats_full' or NETWORK_FULL). Matches the admission rules of reserve_seat()."""
        with self._lock:
            now = self._clock()
            self._tend(now)
            return self._can_seat_locked(now, network)

    def reserve_seat(self, pid: str, network: str = "") -> "str | None":
        """Atomically reserve an active seat for a brand-new temporary account ``pid`` from ``network`` before its
        registry entry is written -> None on success, or 'seats_full' / NETWORK_FULL if it cannot be seated now.
        Caller must call confirm_seat(pid) once registered or leave(pid) if account creation fails."""
        with self._lock:
            now = self._clock()
            self._tend(now)
            if self.seats <= 0:
                return None
            why = self._can_seat_locked(now, network)
            if why is not None:
                return why
            over = self._held_by(network) - self.per_network + 1 if network and self.per_network else 0
            unseated = []
            if over > 0:
                net_idle = sorted((last, held) for held, last in self._seated.items()
                                  if self._network.get(held) == network and last + self.idle_s <= now)
                for _, held in net_idle[:over]:
                    unseated.append((held, self._seated[held], self._since.get(held, now)))
                    self._unseat(held, NETWORK, now)
            if self._free() <= 0:
                idle = sorted((acted, held) for held, acted in self._seated.items() if acted + self.idle_s <= now)
                if not idle:
                    # a room over its seats (fewer since a restart): it moves nobody after all
                    for held, acted, since in unseated:
                        del self._away[held]
                        self._seated[held], self._since[held] = acted, since
                    return "seats_full"
                unseated.append((idle[0][1], idle[0][0], self._since.get(idle[0][1], now)))
                self._unseat(idle[0][1], IDLE, now)
            self._reserving[pid] = unseated
            self._network[pid] = network
            self._seat(pid, now, now)
            self._changed()
            return None

    def confirm_seat(self, pid: str) -> None:
        """End the pre-registration reservation hold for ``pid`` once its registry entry exists."""
        with self._lock:
            self._reserving.pop(pid, None)

    def full(self) -> bool:
        """Whether every active seat is in use or someone is already waiting in line, so a new temporary account would
        not get a seat right away. A seat that has been idle for ``idle_s`` with nobody waiting is reclaimable, so it
        does not count as full."""
        return self.can_seat_now() is not None

    def flush(self) -> None:
        """Write room.json now if a change is due, as the door's close does, and return only once room.json holds
        every change made before the call. When the timer's write has already taken the last change, the flush waits
        for that write to end (a flush that found the timer had just fired returned before its write, and
        room.json was not there yet, at a load of 30 on 24 cores)."""
        with self._lock:
            due = self._saver is not None
        if due:
            self._save()
        else:
            with self._write_lock:          # the timer's write of the last change, if one runs, ends first
                pass

    # ------------------------------------------------------------------ the rules

    def _free(self) -> int:
        return max(0, self.seats - len(self._seated) - len(self._turns))

    def _holds(self, pid: str) -> bool:
        return pid in self._seated or pid in self._turns or pid in self._waiting or pid in self._away

    def _give_back(self, unseated) -> None:
        """Seat again, idle as before, the people a reservation that failed had moved away (reserve_seat), each while
        a seat is free and their network is within its share, and still away for it."""
        for held, acted, since in unseated:
            network = self._network.get(held, "")
            if (held in self._away and self._free() > 0
                    and not (network and self.per_network and self._held_by(network) >= self.per_network)):
                del self._away[held]
                self._seated[held], self._since[held] = acted, since

    def _held_by(self, network: str) -> int:
        """How many seats, turns and places in line the people of ``network`` hold."""
        return sum(1 for pid, net in self._network.items()
                   if net == network and (pid in self._seated or pid in self._turns or pid in self._waiting))

    def _note(self, pid: str, network: str) -> None:
        """A held person whose network is not known, as nobody's is after a restart (room.json keeps none), counts for
        ``network`` from now on. Nobody is moved for it, even past their network's share."""
        if network and not self._network.get(pid) and self._holds(pid):
            self._network[pid] = network

    def _seat(self, pid: str, acted: float, now: float) -> None:
        """``pid`` takes a seat now, as if they last did something at ``acted``."""
        self._seated[pid] = acted
        self._since[pid] = now

    def _unseat(self, pid: str, why: str, now: float) -> None:
        """``pid`` loses their seat to someone waiting or to a newcomer of their network, and is away for ``why``
        (IDLE, LIMIT or NETWORK)."""
        del self._seated[pid]
        self._since.pop(pid, None)
        self._notice.pop(pid, None)
        self._away[pid] = (now, why)

    def _arrive(self, pid: str, now: float, acted: bool, network: str) -> bool:
        """A person the room does not hold now: a seat when one is free that nobody waits for, else the end of the
        line (a seat free while someone waits goes to them, at the next _tend). A poll (not ``acted``) takes such a
        seat as idle since ``idle_s`` ago, so it is the first to go to someone who comes to wait: an open tab that
        polls after a restart never gets a turn to press while seats stand free, nor keeps a seat
        from anyone until its page loads the workspace, which counts as doing something (the module's note).
        When ``network`` already holds ``per_network`` seats, turns and places, the newcomer first takes back as many
        of that network's seats idle for ``idle_s`` as bring it under its share, the longest idle first, as someone
        waiting would (otherwise two seats left idle on a quiet studio kept their network
        out until a sign-out). False, with nothing of them kept and nobody moved, when there are not enough."""
        over = self._held_by(network) - self.per_network + 1 if network and self.per_network else 0
        if over > 0:
            idle = sorted((last, held) for held, last in self._seated.items()
                          if self._network.get(held) == network and last + self.idle_s <= now)
            if len(idle) < over:
                return False
            for _, held in idle[:over]:
                self._unseat(held, NETWORK, now)
        self._network[pid] = network
        if self._free() > 0 and not self._waiting:
            self._seat(pid, now if acted else now - self.idle_s, now)
        else:
            self._waiting[pid] = now
            self._tended = float("-inf")             # a free seat goes to the line at once
            self._tend(now)
        self._changed()
        return True

    def _tend(self, now: float) -> None:
        """Let lapse what has lapsed, take back idle seats for the people waiting, and give each free seat to the
        first person in line as their turn. At most once in TEND_EVERY_S, unless a change asks for it now."""
        if now < self._tended + TEND_EVERY_S:
            return
        self._tended = now
        before = (len(self._seated), len(self._turns), len(self._waiting), len(self._away))
        # who is gone is asked once, so a person who comes back during the sweep never stays in _since or _notice
        # without a seat
        tables = (self._seated, self._since, self._notice, self._turns, self._waiting, self._away)
        gone = {p for p in set().union(*tables) if p not in self._reserving and not self._present(p)}
        for table in tables:
            for pid in gone.intersection(table):
                del table[pid]
        for pid in [p for p, asked in self._waiting.items() if asked + LINE_KEEP_S <= now]:
            del self._waiting[pid]
        for pid in [p for p, began in self._turns.items() if began + self.turn_s <= now]:
            del self._turns[pid]
            self._away[pid] = (now, MISSED)
        for pid in [p for p, (since, _) in self._away.items() if since + AWAY_KEEP_S <= now]:
            del self._away[pid]
        short = len(self._waiting) - self._free()
        if short > 0:
            idle = sorted((acted, pid) for pid, acted in self._seated.items() if acted + self.idle_s <= now)[:short]
            for _, pid in idle:
                self._unseat(pid, IDLE, now)
            short -= len(idle)
        self._limit(now, short)
        while self._waiting and self._free() > 0:
            pid = next(iter(self._waiting))
            del self._waiting[pid]
            self._turns[pid] = now
        for pid in [p for p in self._network if not self._holds(p)]:
            del self._network[pid]          # memory only, so this changes nothing room.json holds
        if before != (len(self._seated), len(self._turns), len(self._waiting), len(self._away)):
            self._changed()

    def _limit(self, now: float, short: int) -> None:
        """Under the lock, once the idle seats went: for the ``short`` people still short of a seat, warn the seats
        held longest of those within WARN_S of ``limit_s`` that each goes WARN_S from now, and take back each whose
        time has come. A warning clears when its seat is no longer among them, so nobody keeps one while nobody is
        short of their seat, and a later wait warns afresh."""
        due = [] if short <= 0 or not self.limit_s else \
            sorted((since, pid) for pid, since in self._since.items() if since + self.limit_s - WARN_S <= now)[:short]
        held = {pid for _, pid in due}
        for pid in [p for p in self._notice if p not in held]:
            del self._notice[pid]
        for _, pid in due:
            if self._notice.setdefault(pid, now + WARN_S) <= now:
                self._unseat(pid, LIMIT, now)

    def _state(self, pid: str, now: float) -> dict:
        if pid in self._seated:
            if pid in self._notice:         # warned: how long until the seat goes, and how long they have had it
                return {"state": SEATED, "ends_s": max(0, round(self._notice[pid] - now)),
                        "held_s": round(now - self._since[pid])}
            return {"state": SEATED}
        if pid in self._turns:
            return {"state": TURN, "left_s": max(0, round(self._turns[pid] + self.turn_s - now))}
        if pid in self._waiting:
            return {"state": WAITING, "place": list(self._waiting).index(pid) + 1, "waiting": len(self._waiting)}
        if pid in self._away:
            return {"state": AWAY, "why": self._away[pid][1]}
        return {"state": None}

    # ------------------------------------------------------------------ room.json

    def _changed(self) -> None:
        """Under the lock: room.json is written within SAVE_AFTER_S."""
        if self.path is not None and self._saver is None:
            self._saver = threading.Timer(SAVE_AFTER_S, self._save_due)
            self._saver.daemon = True
            self._saver.start()

    def _save_due(self) -> None:
        """The timer's write, which runs in the timer's own thread."""
        self._save(due=threading.current_thread())

    def _save(self, due: "threading.Timer | None" = None) -> None:
        # one write at a time, each of the state as it is when it starts, so a later state is never overwritten
        # by an earlier one. The due timer is let go only here, inside the write lock, as the state is taken, so a
        # flush that finds none due can wait on that lock for the write of the last change (flush). This write takes
        # every change so far, so it cancels the timer that is due. A timer that had fired already writes nothing
        # once it is no longer the one due, so no timer is left that the door's close could not stop
        with self._write_lock:
            with self._lock:
                if due is not None and self._saver is not due:
                    return
                pending, self._saver = self._saver, None
                if pending is not None and pending is not due:
                    pending.cancel()
                doc = {"schema": SCHEMA, SEATED: list(self._seated), TURN: list(self._turns),
                       WAITING: list(self._waiting), AWAY: [[pid, why] for pid, (_, why) in self._away.items()]}
            try:
                from rsi_core.io import atomic_write_json
                atomic_write_json(self.path, doc, create_mode=0o600, fsync_dir=True)
            except OSError as exc:
                # the room goes on in memory; only a restart before the next good write loses places
                print(f"[door] the seats could not be written to {self.path} ({type(exc).__name__}: {exc}); "
                      "they are kept in memory", file=sys.stderr, flush=True)

    def _load(self) -> None:
        """Read room.json back: every person still in the registry gets their state again, with a fresh clock.
        A file that is missing starts an empty room, and one that is unreadable or not as _save writes it starts
        an empty room and says why once, so a bad file costs places, never anyone's account or workspace."""
        if self.path is None:
            return
        try:
            with open(self.path, "rb") as f:
                raw = f.read(MAX_BYTES + 1)
        except FileNotFoundError:
            return
        except OSError as exc:
            return self._unread(f"it cannot be read ({type(exc).__name__}: {exc})")
        try:
            doc = json.loads(raw) if len(raw) <= MAX_BYTES else None
        except (ValueError, RecursionError):
            doc = None
        if not (isinstance(doc, dict) and doc.get("schema") == SCHEMA
                and all(isinstance(doc.get(k), list) for k in (SEATED, TURN, WAITING, AWAY))):
            return self._unread(f"it is not a {SCHEMA} file")
        now = self._clock()
        seen = set()

        def person(pid):
            if not (isinstance(pid, str) and door_people.PERSON_ID_RE.fullmatch(pid)) or pid in seen:
                return False
            seen.add(pid)
            return self._present(pid)

        seated, turns, waiting = ([pid for pid in doc[k] if person(pid)] for k in (SEATED, TURN, WAITING))
        # a door restarted with fewer seats seats the first of its people again and puts the others at the front
        # of the line, in their order, so the room never holds more than its seats
        kept = seated[:self.seats]
        held = turns[:max(0, self.seats - len(kept))]
        for pid in kept:
            self._seat(pid, now, now)
        self._turns.update((pid, now) for pid in held)
        self._waiting.update((pid, now) for pid in seated[len(kept):] + turns[len(held):] + waiting)
        for row in doc[AWAY]:
            if isinstance(row, list) and len(row) == 2 and row[1] in (IDLE, MISSED, LIMIT, NETWORK) \
                    and person(row[0]):
                self._away[row[0]] = (now, row[1])
        # If any deleted/invalid person was filtered out of room.json on load, rewrite it immediately so deleted
        # person ids do not linger on disk.
        raw_total = sum(len(doc[k]) for k in (SEATED, TURN, WAITING, AWAY))
        loaded_total = len(self._seated) + len(self._turns) + len(self._waiting) + len(self._away)
        if loaded_total != raw_total:
            self._save()

    def _unread(self, why: str) -> None:
        print(f"[door] the seats in {self.path} were not read back, so the room starts empty: {why}",
              file=sys.stderr, flush=True)
