"""A person's own sign-up invites (install.json person_invites).

Each person may have ``person_invites`` invites open or used, plus what the owner added for them alone (``more``) or
for everyone (``everyone``, which also counts for people who sign up later). An invite a person makes is one use for
seven days, a sign-up invite like the owner's (frontdoor.py Door._person_invite).

The ledger, PERSON_INVITES beside the person registry, is the door's count, kept per person on the server: the invites
of theirs that made an account (``used``, which never comes back) and the codes still open (``open``, the sha256 of
each code and its expiry). An open code counts against its person only while it is open. A withdrawn code is spent
in INVITES_USED (frontdoor.py), and an unused code drops out at its expiry, so either gives its place back, once,
because nothing counts it again. The ledger also names a code's inviter, so the door refuses a code whose inviter is
suspended or gone (frontdoor.py Door._invite_state).

The door holds its used_lock around every call here. A change is written first and kept in memory only once it is
on disk, so a door that stops between the two has the file's word, never one it did not write."""
import json
import time
from pathlib import Path

PERSON_INVITES = "person_invites.json"
SCHEMA = "kernelgod-person-invites@1"
MOST = 100                  # the most install.json's person_invites gives, and one raise adds


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _parsed(raw) -> "tuple[int, dict] | None":
    """(everyone, {pid: row}) from the file's bytes or text, or None when it is not a whole SCHEMA file."""
    try:
        doc = json.loads(raw)
    except (TypeError, ValueError):
        return None
    rows = doc.get("people") if isinstance(doc, dict) and doc.get("schema") == SCHEMA else None
    if not isinstance(rows, dict) or not _count(doc.get("everyone", 0)):
        return None
    people = {}
    for pid, r in rows.items():
        if not (isinstance(r, dict) and _count(r.get("more", 0)) and _count(r.get("used", 0))
                and isinstance(r.get("open", {}), dict)
                and all(isinstance(d, str) and _count(e) for d, e in r.get("open", {}).items())):
            return None
        people[str(pid)] = {"more": r.get("more", 0), "used": r.get("used", 0), "open": dict(r.get("open", {}))}
    return doc.get("everyone", 0), people


def merged(snapshot: "bytes | None", current: "bytes | None") -> "bytes | None":
    """The ledger a door snapshot's restore writes (door_backup.restore): the snapshot's joined with the folder's own,
    as the record of spent codes is joined, because a restore never gives back a used invite and never forgets who
    made a code that may still be open. Each count is the higher of the two, and the open codes are both sides'. A side
    that cannot be read as the door writes it counts as empty; None when neither can, and the snapshot's file is then
    restored as it is."""
    sides = [side for side in (_parsed(snapshot), _parsed(current)) if side is not None]
    if not sides:
        return None
    people = {}
    for _, rows in sides:
        for pid, r in rows.items():
            had = people.get(pid, {"more": 0, "used": 0, "open": {}})
            people[pid] = {"more": max(had["more"], r["more"]), "used": max(had["used"], r["used"]),
                           "open": {d: max(e, had["open"].get(d, e)) for d, e in {**had["open"], **r["open"]}.items()}}
    everyone = max(e for e, _ in sides)
    return (json.dumps({"schema": SCHEMA, "everyone": everyone, "people": people}) + "\n").encode()


class Ledger:
    """PERSON_INVITES, read when the door starts and written whole at each change. ``known(pid)`` says whether the
    registry still holds a person: a gone person's row is dropped once no code of theirs is open (PERSON_DATA.md)."""

    def __init__(self, folder: Path, known):
        self.path, self.known = Path(folder) / PERSON_INVITES, known
        self.everyone, self.people = 0, {}
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        except OSError as exc:
            raw, why = None, str(exc)
        got = _parsed(raw) if raw is not None else None
        if got is None:
            # forgetting it would give every person their invites back and lose which code is whose
            raise SystemExit(f"{self.path} cannot be read" + (f" ({why})" if raw is None else f" as a {SCHEMA} file")
                             + "; move it aside only if no person's invite is open")
        self.everyone, self.people = got

    def row(self, pid: str) -> dict:
        return self.people.get(pid) or {"more": 0, "used": 0, "open": {}}

    def open_now(self, pid: str, spent, now: float) -> dict:
        """A person's codes still open: not expired, and not spent (``spent``, INVITES_USED's codes)."""
        return {d: e for d, e in self.row(pid)["open"].items() if e >= now and d not in spent}

    def allowance(self, pid: str, base: int) -> int:
        return base + self.everyone + self.row(pid)["more"]

    def left(self, pid: str, base: int, spent, now: float) -> int:
        """How many more invites a person may make now, with ``base`` the install's person_invites."""
        r = self.row(pid)
        return max(0, self.allowance(pid, base) - r["used"] - len(self.open_now(pid, spent, now)))

    def inviter_of(self, digest: str) -> "str | None":
        return next((pid for pid, r in self.people.items() if digest in r["open"]), None)

    def opened(self, pid: str, digest: str, exp: int, spent) -> None:
        """A code a person just made. OSError, with nothing changed, when the file cannot be written."""
        r = self.row(pid)
        self._save(self.everyone, {**self.people, pid: dict(r, open={**r["open"], digest: exp})}, spent)

    def unopened(self, pid: str, digest: str, spent) -> None:
        """A code made but never handed out (its row could not be listed)."""
        r = self.row(pid)
        self._save(self.everyone, {**self.people, pid: dict(r, open={d: e for d, e in r["open"].items()
                                                                     if d != digest})}, spent)

    def used(self, digest: str, spent) -> None:
        """A sign-up with ``digest``, a person's code: it moves from their open codes to their used ones."""
        pid = self.inviter_of(digest)
        r = self.row(pid)
        self._save(self.everyone, {**self.people, pid: {"more": r["more"], "used": r["used"] + 1,
                                                        "open": {d: e for d, e in r["open"].items() if d != digest}}},
                   spent)

    def raised(self, pid: "str | None", more: int, spent) -> None:
        """The owner's raise of one person's allowance, or of everyone's (``pid`` None)."""
        if pid is None:
            self._save(self.everyone + more, self.people, spent)
        else:
            r = self.row(pid)
            self._save(self.everyone, {**self.people, pid: dict(r, more=r["more"] + more)}, spent)

    def prune(self, spent) -> None:
        """Write the ledger again, which drops expired codes and the rows of gone people with no open code."""
        self._save(self.everyone, self.people, spent)

    def state(self) -> tuple:
        return self.everyone, {pid: dict(r, open=dict(r["open"])) for pid, r in self.people.items()}

    def restore(self, state: tuple, spent) -> None:
        self._save(*state, spent)

    def _save(self, everyone: int, people: dict, spent) -> None:
        from rsi_core.io import atomic_write_json      # as frontdoor.py writes the door's other files
        now, kept = time.time(), {}
        for pid, r in people.items():
            still = {d: e for d, e in r["open"].items() if e >= now}
            if not self.known(pid) and all(d in spent for d in still):
                continue
            kept[pid] = dict(r, open=still)
        atomic_write_json(self.path, {"schema": SCHEMA, "everyone": everyone, "people": kept}, create_mode=0o600,
                          fsync_dir=True)
        self.everyone, self.people = everyone, kept
