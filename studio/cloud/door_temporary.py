"""Temporary accounts at the front door (studio/cloud/docs/PERSON_DATA.md, "Temporary accounts").

A visitor who presses "Try it with a temporary account" gets a person of their own, with no username and no password,
signed in in that one browser (frontdoor.py: Door._temporary). It is an ordinary registry person (door_people.py) with
an empty label, so the serve gives it a workspace of its own as it does anyone's. This module marks it temporary: the
file TEMPORARY_FILE beside the registry lists each temporary person's id. IDLE_S after their last action the door
deletes them with the erase a person's own "Delete my account" runs (door_erase.py), which removes everything the
studio keeps for them, or POLLING_IDLE_S after it while a tab of theirs stays open. Setting a username and a password
on the account page makes the account permanent: a person with a login is never temporary (frontdoor.py:
Door._temporary_of), and their row here goes once the login is written.

An open tab, visible or hidden, sends the door a presence ping every PRESENCE_EVERY_S (frontdoor.py: Door._presence),
and a tab counts as open while the door has seen one from that person in the last PRESENCE_FRESH_S. A ping is no
action: the two hours still count from the last action, so pings never keep an account past it, and a tab that closes
or that the browser freezes stops them, after which the hour applies again.

The row is written before the registry entry, so a door that stops between the two leaves a row that names nobody,
which a later sweep drops, and never a person who is not marked. The time of each one's last action and last ping is
kept in memory only, on a clock that no step of the wall clock moves and that counts on while the host sleeps
(_clock), so neither moves a deadline (the wall clock gives only the words of the audit). A door that starts gives
each one a whole IDLE_S from its start, and pings can hold an account up to POLLING_IDLE_S from it. So a restart
never deletes anyone early, even when the disk failed meanwhile: a deletion comes up to SWEEP_EVERY_S after its time,
or, when the door restarted in that time, up to IDLE_S later, or up to POLLING_IDLE_S later while a tab stays open.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import door_load
import door_people

TEMPORARY_FILE = "temporary.json"
# Door snapshots skip hidden files, so a restore leaves the install's live choice alone.
CAPTCHA_FILE = ".temporary-captcha"
SCHEMA = "kernelgod-temporary@1"
#: a temporary account goes this long after its last action
IDLE_S = 3600
#: or this long after it while a tab of it stays open (the maintainer, 2026-12-04: "2 hours for background polling")
POLLING_IDLE_S = 7200
#: how often an open tab of a temporary account pings the door, visible or hidden (the page reads it from the door)
PRESENCE_EVERY_S = 60
#: a tab counts as open while the door has had a ping from its person this recently
PRESENCE_FRESH_S = 300
#: how often the door looks for accounts whose time is over
SWEEP_EVERY_S = 60


def challenge_switch(people: door_people.People | None) -> "tuple[str, tuple[float, float] | None]":
    """The captcha switch as the install's user set it, in a private file beside the registry: ("on", None) for "on";
    ("load", None) for "load", which asks for the captcha while the box is loaded (door_load.pressed); ("load", (GiB,
    load5)) for "load <GiB> <load5>", such as "load 75 12", with its own two lines; and ("off", None) for any other
    word or a file that is missing, unreadable or unsafe."""
    from rsi_core.secrets import read_secret_file
    if people is None:
        return "off", None
    try:
        text = read_secret_file(people.path.parent / CAPTCHA_FILE, max_bytes=16).strip()
    except (OSError, ValueError):
        return "off", None
    words = text.split()
    if text == "on" or words == ["load"]:
        return text, None
    if len(words) != 3 or words[0] != "load":
        return "off", None
    try:
        used_gib, load5 = float(words[1]), float(words[2])
    except ValueError:
        return "off", None
    if not (0 < used_gib < float("inf") and 0 < load5 < float("inf")):
        return "off", None
    return "load", (used_gib, load5)


def challenge_asked(mode: str, lines: "tuple[float, float] | None") -> bool:
    """Whether a temporary account takes the captcha now, by its challenge_switch."""
    return mode == "on" or (mode == "load" and door_load.pressed(*(lines or ())))


def challenge_required(people: door_people.People | None) -> bool:
    """Whether a temporary account takes the captcha first (challenge_switch, challenge_asked)."""
    return challenge_asked(*challenge_switch(people))


def _clock() -> float:
    """Seconds on the clock the deadlines count on: CLOCK_BOOTTIME where the platform has it (Linux), which no step of
    the wall clock moves and which counts on while the host sleeps, so a box that was suspended keeps nobody past
    their time, else the monotonic clock."""
    if hasattr(time, "CLOCK_BOOTTIME"):
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    return time.monotonic()


class Temporary:
    """The temporary people of one door's registry, by id, with the time of each one's last action and of the last
    ping from an open tab of theirs, in seconds on _clock, and the wall-clock time of the last action for the audit's
    words."""

    def __init__(self, directory: Path):
        self.path = Path(directory) / TEMPORARY_FILE
        self._lock = threading.Lock()        # guards _last, _wall, _pinged, _going and every write of the file
        self._stopped = threading.Event()
        self._thread: "threading.Thread | None" = None
        now, wall = _clock(), time.time()
        # each one's last action as this door knows it; the file lists the same ids
        self._last: "dict[str, float]" = {pid: now for pid in self._read()}
        # the same, on the wall clock (unix seconds), for the words alone
        self._wall: "dict[str, float]" = {pid: wall for pid in self._last}
        # each one's last presence ping, for those this door has had one from; its keys are among _last's
        self._pinged: "dict[str, float]" = {}
        # those whose delete the sweep is recording or has recorded (expire_if_due), until their row goes: a ping of
        # theirs no longer counts
        self._going: "set[str]" = set()

    def _read(self) -> "list[str]":
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except (OSError, UnicodeDecodeError) as exc:
            raise door_people.PeopleRefusal("temporary_unreadable", f"{self.path} cannot be read ({exc})") from None
        try:
            doc = json.loads(text)
        except ValueError:
            doc = None
        ids = doc.get("people") if isinstance(doc, dict) and doc.get("schema") == SCHEMA else None
        if not isinstance(ids, list) or not all(isinstance(pid, str) and door_people.PERSON_ID_RE.fullmatch(pid)
                                                for pid in ids):
            # A door that started without the file would never delete the accounts it names, so it does not start.
            raise door_people.PeopleRefusal("temporary_malformed", f"{self.path} is not a {SCHEMA} list of person ids")
        return ids

    def _write(self, ids) -> None:
        """Write ``ids`` whole (callers hold _lock); an OSError leaves the old file standing."""
        from rsi_core.io import atomic_write_json
        atomic_write_json(self.path, {"schema": SCHEMA, "people": sorted(ids)},
                          create_mode=0o600, fsync=True, fsync_dir=True)

    def add(self, pid: str) -> None:
        """Mark ``pid`` temporary, its last action now, written before this returns; PeopleRefusal if it cannot be."""
        with self._lock:
            try:
                self._write({*self._last, pid})
            except OSError as exc:
                raise door_people.PeopleRefusal("temporary_unwritable", f"{self.path} could not be written "
                                                f"({exc.strerror}), so no account was made. Try again in a minute.",
                                                500) from None
            self._last[pid], self._wall[pid] = _clock(), time.time()

    def drop(self, pid: str) -> bool:
        """Unmark ``pid``: True once the file no longer names them, False when it could not be written, and they stay
        marked here too, so the sweep comes back to them."""
        with self._lock:
            if pid not in self._last:
                return True
            try:
                self._write(set(self._last) - {pid})
            except OSError:
                return False
            del self._last[pid], self._wall[pid]
            self._pinged.pop(pid, None)
            self._going.discard(pid)
            return True

    def holds(self, pid: "str | None") -> bool:
        with self._lock:
            return pid in self._last

    def touch(self, pid: str) -> None:
        """An action of ``pid``'s, if they are temporary: their hour, and the two hours an open tab gives, start
        again. Not once the sweep has marked them going (expire_if_due): their delete is recorded, and a later
        action must not take them off the due list while it finishes."""
        with self._lock:
            now = _clock()                     # read under the lock, so a later writer never writes an older time
            if pid in self._last and pid not in self._going and now > self._last[pid]:
                self._last[pid], self._wall[pid] = now, time.time()

    def pinged(self, pid: str) -> bool:
        """A presence ping from an open tab of ``pid``'s: whether it counts, which it does while they are temporary,
        their time is not over (_is_due) and the sweep is not recording their delete (expire_if_due). A ping that
        comes once their time is over keeps nothing, so the account goes at the sweep's next look, however late that
        look comes. It is no action, so their last action stays where it was."""
        with self._lock:
            # read under the lock, so a ping of one tab kept waiting never writes a time older than another tab's
            now = _clock()
            if pid not in self._last or pid in self._going or self._is_due(pid, now):
                return False
            self._pinged[pid] = now
            return True

    def _is_due(self, pid: str, now: float) -> bool:
        """Whether ``pid``'s time is over at ``now`` (callers hold _lock): IDLE_S after their last action, or
        POLLING_IDLE_S after it while a tab of theirs counts as open."""
        ping = self._pinged.get(pid)
        tab_open = ping is not None and now - ping < PRESENCE_FRESH_S
        return now - self._last[pid] >= (POLLING_IDLE_S if tab_open else IDLE_S)

    def due(self, now: "float | None" = None) -> "list[str]":
        """The temporary people whose time is over (_is_due) at the time ``now`` on _clock."""
        now = _clock() if now is None else now
        with self._lock:
            return sorted(p for p in self._last if self._is_due(p, now))

    def expire_if_due(self, pid: str, record) -> "float | None":
        """If ``pid`` is temporary and their time is over now (_is_due), call ``record()``, which records their
        delete, and give the wall-clock time (unix seconds) of their last action, or of the door's start when that
        came later; else None. The look marks them going under the lock a ping takes, so a ping either counts before
        the look, as the look then judges it, or is refused from then on (pinged), and none gets a yes once the sweep
        has decided the account goes, even when a real action has come since. The record, which writes to disk, runs
        after the lock is let go, so no ping waits on its writes; a record that fails unmarks them, and the next sweep
        looks again. add and drop still write temporary.json under the lock, so a ping can wait on a sign-up's or a
        delete's write of that file."""
        with self._lock:
            if pid not in self._last or pid in self._going or not self._is_due(pid, _clock()):
                return None
            self._going.add(pid)
            wall = self._wall[pid]
        try:
            record()
        except BaseException:
            with self._lock:
                self._going.discard(pid)
            raise
        return wall

    def last_action(self, pid: str) -> "float | None":
        """The time on _clock of ``pid``'s last action, or of the door's start when that came later. The door reads
        it through expire_if_due; this is the tests' view of it, which they check after each request that should
        move it and each that should not."""
        with self._lock:
            return self._last.get(pid)

    def start(self, expire, audit) -> None:
        """Every SWEEP_EVERY_S, call ``expire(pid)`` for each person due; ``audit`` says a call that failed."""
        def loop():
            while not self._stopped.wait(SWEEP_EVERY_S):
                for pid in self.due():
                    if self._stopped.is_set():
                        break
                    try:
                        expire(pid)
                    except Exception as exc:          # noqa: BLE001 - the sweep must outlive one bad account
                        audit(f"a temporary account's deletion failed ({type(exc).__name__}: {exc}); the next sweep "
                              "tries again")
        self._thread = threading.Thread(target=loop, daemon=True, name="door-temporary")
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()
