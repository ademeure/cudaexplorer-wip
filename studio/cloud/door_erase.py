"""A person's erase at the front door (studio/cloud/docs/PERSON_DATA.md).

There are two modes. A "reset" removes everything of the person's and keeps their account, so they sign in as before
and land where a new sign-up lands. A "delete" removes the account too: the agent tokens they own, the login, which
frees the username, and the registry entry, which signs out every cookie of theirs at once. The person asks for
either from the door's account page with their password (frontdoor.py:Door._erase_own), and the owner's forget is
a delete.

An erase is written down before its first step, as one small file in the registry's directory, ``erasing/<pid>.json``,
which holds the mode and nothing else. The file goes only once every step is done, and the erase counts as done only
once the file is gone. Each step is safe to repeat, so a door that stops in the middle, or a serve that does not
answer while a release reloads it, leaves the file, and the erase thread does the rest: at a start, then
every RETRY_S while anything is pending. While a person's erase is pending the door answers them, and their agents,
only that it is finishing, so nothing of theirs is written back.

A workspace whose id the registry does not hold (an older door's failed forget) is erased only when the
owner asks (Erasing.orphans, `kernelgod people --erase-orphans`), never at a start: a registry moved aside, or a
second registry in front of the same serve, would make every live person look like one.
"""
from __future__ import annotations

import collections
import json
import os
import threading
import time

import door_people

ERASING_DIR = "erasing"
ERASING_SCHEMA = "kernelgod-erasing@1"
MODES = ("reset", "delete")
RECORD_MODES = ("reset", "delete", "expire")
_MODE_RANK = {"reset": 0, "expire": 1, "delete": 2}
RETRY_S = 30.0
# how long a door's close waits for an erase pass already under way: as long as the serve's own call may take
# (selfhost/kernelgod.py _console_call), so a pass never writes after a newer door over the same records began
STOP_WAIT_S = 120.0


def _say(msg: str) -> None:
    import frontdoor          # imported by now: it imports this module; its record is the one that is rotated
    frontdoor.audit(msg)


class Erasing:
    """The pending erases of one door's registry, and the thread that finishes them.

    ``hooks`` is the door's (frontdoor.py:Hooks): ``remove_person_workspace(pid, erase=mode)`` removes the workspace
    and every mark the serve keeps of it, ``revoke_agents(pid)`` the agent tokens the person owns from the
    studio's settings (``tokens``, the door's Tokens, drops them from its own table), and
    ``person_homes()`` lists the ids the serve keeps a workspace for. ``forget_invites(pid)`` drops the id from the
    door's invite list, ``forget_fails(username)`` its failed sign-in count, and ``prepare(pid)`` builds a reset
    person's starting kernels, as a new sign-up's are."""

    def __init__(self, people: door_people.People, logins, hooks, tokens, forget_invites, forget_fails, prepare):
        self.dir = people.path.parent / ERASING_DIR
        self.people, self.logins, self.hooks, self.tokens = people, logins, hooks, tokens
        self.forget_invites, self.forget_fails, self.prepare = forget_invites, forget_fails, prepare
        self._lock = threading.Lock()                  # guards pending, _steps and the records
        self._steps: "dict[str, threading.Lock]" = {}  # one person's steps at a time, others' alongside
        # the agents' revoke alone runs one at a time: two at once would each rewrite studio.json without the
        # other's revoked agents, and a slow serve call of one person's holds nobody else's
        self._settings = threading.Lock()
        self._wake = threading.Event()
        self._stopped = threading.Event()  # the door closed: the loop ends (stop)
        self._thread: "threading.Thread | None" = None
        self._passes = 0                   # passes under way, the loop's and the requests' (stop waits for them)
        self._quiet = threading.Condition(self._lock)
        self._expiring: "set[str]" = set()           # pids whose expire remove_person_workspace is in flight
        self._expired_ring: "collections.deque[str]" = collections.deque()
        self._expired_committed: "set[str]" = set()  # pids whose expire committed (bounded at 4096)
        # pids whose expire call may have reached the serve, not yet committed: their links may be detached already,
        # where no delete finds them again (person_links.py detach_all), so a delete is answered as after the expire.
        # Their records say so too (reached), as a person's cookie can still ask for a delete after a restart.
        self._expire_reached: "set[str]" = set()
        self.pending: "dict[str, str]" = {}
        if self.dir.is_dir():
            for f in sorted(self.dir.iterdir()):
                pid = f.name.removesuffix(".json")
                try:
                    doc = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    doc = None
                raw_mode = doc.get("mode") if isinstance(doc, dict) else None
                if door_people.PERSON_ID_RE.fullmatch(pid) and raw_mode in RECORD_MODES:
                    # Rollback-compatible persistence: expire is stored as mode="delete", keep_links=True so an
                    # older door that only recognizes MODES ("reset", "delete") still finishes deleting on rollback.
                    mode = "expire" if (raw_mode == "delete" and doc.get("keep_links") is True) else raw_mode
                    self.pending[pid] = mode
                    if mode == "expire" and doc.get("reached") is True:
                        self._expire_reached.add(pid)
                else:
                    _say(f"{f.name} in {self.dir} is not an erase this door wrote, so it is left as it is")

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True, name="door-erasing")
        self._thread.start()

    def stop(self) -> None:
        """End the loop, as its door closes, once a pass under way has finished; an erase still pending stays on
        disk for the next start, and a stopped loop writes no record and no audit line. Without it a closed
        door's loop retried a refused erase for ever and wrote into whatever ran next in its process."""
        self._stopped.set()
        self._wake.set()
        end = time.monotonic() + STOP_WAIT_S
        with self._lock:
            self._quiet.notify_all()
            # a request's pass as well as the loop's: one finishing after a newer door began could
            # remove that door's record
            self._quiet.wait_for(lambda: self._passes == 0, timeout=STOP_WAIT_S)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(max(0.0, end - time.monotonic()))

    def begin(self, pid: str, mode: str) -> dict:
        """Write down ``pid``'s erase, then do it: {"done": True}, or {"done": False, "error"} when a step must wait
        for the thread's next pass. A delete has signed the person out and freed their username before this returns,
        done or not. A refusal to write the record (PeopleRefusal) means nothing was done."""
        done = self.record(pid, mode)
        return done if done is not None else self.run(pid)

    def record(self, pid: str, mode: str) -> "dict | None":
        """Write down ``pid``'s erase, for :meth:`run` or the thread's next pass to do: None, or {"done": True} for a
        reset of someone already deleted. From then on the person is pending, which a caller that decides under a
        lock of its own uses to record there and run after (frontdoor.py Door.keeping). A refusal to write the
        record (PeopleRefusal) means nothing was done."""
        if mode not in RECORD_MODES or not door_people.PERSON_ID_RE.fullmatch(pid):
            raise ValueError(f"an erase is one of {RECORD_MODES} of a person id")
        from rsi_core.io import atomic_write_json
        with self._lock:
            if mode == "delete" and pid in self._expiring:
                # Wait (releasing self._lock) for the in-flight expiry serve call to settle so we neither race link
                # detachment nor hold the global lock across an HTTP call.
                self._quiet.wait_for(lambda: pid not in self._expiring or self._stopped.is_set(), timeout=STOP_WAIT_S)
            if self._stopped.is_set():
                # a request still in its handler as the door closes: a record written now could overwrite the
                # next door's, a delete's with a reset
                raise door_people.PeopleRefusal("door_closing", "the door is restarting, so nothing was removed. "
                                                "Try again in a minute.", 503)
            if mode == "delete" and (pid in self._expired_committed or pid in self._expire_reached
                                     or pid in self._expiring):
                # also one whose expire's answer was lost, or is still out past the wait: its call may have detached
                # the links already, where this delete would find none
                raise door_people.PeopleRefusal(
                    "already_expired",
                    "This temporary account already expired, so any public share links it created remain live until "
                    "they expire.",
                    409,
                )
            # a delete outranks an expire and a reset, and an expire outranks a reset
            prev = self.pending.get(pid)
            if prev is not None and _MODE_RANK[prev] > _MODE_RANK[mode]:
                mode = prev
            if mode == "reset" and self.people.get(pid) is None:
                return {"done": True}                  # deleted meanwhile: nobody is left to reset
            doc = self._record_doc(pid, mode)
            try:
                os.makedirs(self.dir, mode=0o700, exist_ok=True)
                atomic_write_json(self.dir / f"{pid}.json", doc,
                                  create_mode=0o600, fsync=True, fsync_dir=True)
            except OSError as exc:
                raise door_people.PeopleRefusal("erase_unwritable", f"the erase could not be written down "
                                                f"({exc.strerror}), so nothing was removed. Try again in a minute.",
                                                500) from None
            self.pending[pid] = mode
        self._wake.set()
        return None

    def _record_doc(self, pid: str, mode: str) -> dict:
        """The record of ``pid``'s pending erase. An expire is written as a delete that keeps links, so an older door
        that knows only MODES still finishes it after a rollback, and once its call may have reached the serve it says
        so (reached), which a start reads back."""
        if mode != "expire":
            return {"schema": ERASING_SCHEMA, "mode": mode}
        return {"schema": ERASING_SCHEMA, "mode": "delete", "keep_links": True,
                **({"reached": True} if pid in self._expire_reached else {})}

    def _mark_reached_locked(self, pid: str) -> None:
        """``pid``'s pending expire call may have reached the serve: so in memory at once, and on its record for the
        next start, best effort, as the record stands either way. Call under _lock."""
        from rsi_core.io import atomic_write_json
        self._expire_reached.add(pid)
        try:
            atomic_write_json(self.dir / f"{pid}.json", self._record_doc(pid, "expire"),
                              create_mode=0o600, fsync=True, fsync_dir=True)
        except OSError as exc:
            _say(f"guest-{pid}'s expire could not be marked on its record ({exc.strerror}); it holds until a restart")

    def run(self, pid: str) -> dict:
        """One pass of ``pid``'s pending erase, its steps under the person's own lock; none once the door closed."""
        with self._lock:
            if self._stopped.is_set():
                return {"done": False, "error": "the door closed"}
            self._passes += 1
            steps = self._steps.setdefault(pid, threading.Lock())
        try:
            return self._pass(pid, steps)
        finally:
            with self._lock:
                self._passes -= 1
                self._quiet.notify_all()

    def _pass(self, pid: str, steps: threading.Lock) -> dict:
        with steps:
            while True:
                with self._lock:
                    if self._stopped.is_set():
                        return {"done": False, "error": "the door closed"}   # waited for steps past the close
                    mode = self.pending.get(pid)
                if mode is None:
                    return {"done": True}
                try:
                    if mode in ("delete", "expire"):
                        # the agent tokens first, so studio.json keeps none of theirs (a start already leaves out every
                        # agent token a person owns, _kg_proc.py:without_person_agents)
                        with self._settings:
                            revoked = self.hooks.revoke_agents(pid)
                            # and from the door's own table, every pass: a pass at a start may revoke them on
                            # disk before the supervisor hands the door its hooks
                            self.tokens.drop_agents_of(pid)
                        if revoked:
                            _say(f"revoked {len(revoked)} agent token(s) of guest-{pid}")
                        # The person goes before their login. A copy of the door's folder taken between the two
                        # writes (door_backup.py) then holds a login of nobody, which a start drops
                        # (frontdoor._logins_of), never a person with no login, whom a restore would bring back
                        # with their old session still good.
                        username = self.logins.username_of(pid) if self.logins is not None else None
                        if self.people.get(pid) is not None:
                            self.people.remove(pid)
                        if username is not None:
                            self.logins.remove(pid)
                            self.forget_fails(username)
                        self.forget_invites(pid)
                    expiring_now = False
                    with self._lock:
                        if self._stopped.is_set():
                            return {"done": False, "error": "the door closed"}
                        cur_mode = self.pending.get(pid)
                        if cur_mode is None:
                            return {"done": True}
                        if cur_mode != mode:
                            # a delete or expire came after this pass read a reset: start again, so the account's own
                            # steps above run before its workspace goes
                            continue
                        if mode == "expire":
                            self._expiring.add(pid)
                            expiring_now = True
                    reached = True                     # whether the serve may have detached the links
                    try:
                        try:
                            got = self.hooks.remove_person_workspace(pid, erase=mode)
                        except door_people.PeopleRefusal as exc:
                            reached = exc.code != "serve_not_ready"
                            raise
                        if not (isinstance(got, dict) and got.get("ok")):
                            raise ValueError((got or {}).get("error") or "the serve did not say the workspace was removed")
                        # the erase is done once its record is gone: a record left behind would erase again at the next
                        # start, by then newer work after a reset. Under _lock, so a begin meanwhile writes its record
                        # after this one goes, or sees this erase still pending
                        with self._lock:
                            if self._stopped.is_set():
                                # its door closed during the serve call: the record is the next door's now, which
                                # redoes the steps (each can be repeated)
                                return {"done": False, "error": "the door closed"}
                            if self.pending.get(pid) != mode:
                                continue                   # a delete came meanwhile: do it now
                            try:
                                os.unlink(self.dir / f"{pid}.json")
                            except FileNotFoundError:
                                pass
                            fd = os.open(self.dir, os.O_RDONLY | os.O_DIRECTORY)
                            try:
                                os.fsync(fd)
                            finally:
                                os.close(fd)
                            del self.pending[pid]
                            self._expire_reached.discard(pid)
                            if mode == "expire":
                                self._expired_committed.add(pid)
                                self._expired_ring.append(pid)
                                while len(self._expired_ring) > 4096:
                                    self._expired_committed.discard(self._expired_ring.popleft())
                    finally:
                        if expiring_now:
                            with self._lock:
                                if (reached and self.pending.get(pid) == "expire" and pid not in self._expire_reached
                                        and not self._stopped.is_set()):
                                    self._mark_reached_locked(pid)   # before a waiting delete reads it (record)
                                self._expiring.discard(pid)
                                self._quiet.notify_all()
                except (ValueError, OSError) as exc:   # PeopleRefusal is a ValueError
                    if not self._stopped.is_set():
                        _say(f"guest-{pid}'s {mode} waits for the next pass: {exc}")
                    return {"done": False, "error": str(exc)}
                break
        if mode == "reset":
            threading.Thread(target=self._prepare, args=(pid,), daemon=True, name="prepare-person").start()
        return {"done": True}

    def _prepare(self, pid: str) -> None:
        # a delete that came after the reset wins: the serve refuses a deleted id too (people.py:PersonalFront.remove)
        with self._lock:
            gone = pid in self.pending or self.people.get(pid) is None or self._stopped.is_set()
        if not gone:
            self.prepare(pid)

    def orphans(self) -> "list[str] | None":
        """The ids the serve keeps a workspace for that the registry does not hold and no erase is pending for, or
        None when the serve cannot say now. The homes are listed before the registry is read, so a person who signs
        up meanwhile is in the registry read."""
        homes = self.hooks.person_homes()
        if homes is None:
            return None
        known = {p.id for p in self.people.listing()}
        with self._lock:
            pending = set(self.pending)
        return sorted(p for p in homes if door_people.PERSON_ID_RE.fullmatch(p) and p not in known | pending)

    def _loop(self) -> None:
        while not self._stopped.is_set():
            try:
                for pid in list(self.pending):
                    if self._stopped.is_set():
                        break
                    self.run(pid)
            except Exception as exc:                   # noqa: BLE001 - the thread must outlive one bad pass
                if self._stopped.is_set():
                    break
                _say(f"an erase pass failed ({type(exc).__name__}: {exc}); the next one tries again")
            self._wake.wait(RETRY_S if self.pending else None)
            self._wake.clear()
