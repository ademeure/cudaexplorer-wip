"""The front door's person registry.

A person is who a guest is across sign-in codes, cookies and restarts: an id the door draws, a
label the owner chose, and when it was made. Nothing else about a person is kept, and the serve
never reads this file. The door signs a person as the user ``guest-<id>``, so their actor at the
serve is ``human:guest-<id>``.

The registry is one JSON file, ``people.json``, in the door's own state directory (mode 700). It
is written whole by an atomic replace (mode 600), so a crash leaves the old file or the new one.
A registry that cannot be read as this module wrote it refuses to load with a named reason,
because starting empty would hand every person a new id and orphan their workspaces.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import stat
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PEOPLE_FILE = "people.json"
PEOPLE_SCHEMA = "kernelgod-people@1"
#: the door's own key beside the registry, which goes into the key of its sessions (door_key; Tokens.use_door_key)
SESSION_KEY_FILE = "session.key"
#: the door's record of the window in which it still takes a session cookie the owner token's key alone signed before
#: the door made SESSION_KEY_FILE (door_session_key), made with that key and removed when the window ends
OLD_KEY_WINDOW_FILE = "old-key-window.json"
OLD_KEY_WINDOW_SCHEMA = "kernelgod-old-key-window@1"
#: the door's lasting mark that it moved to its own key, and when: it holds no key, and it stays after the window ends,
#: so a later start that finds no SESSION_KEY_FILE (one moved aside to replace it) opens no window again
OWN_KEY_FILE = "own-key.json"
OWN_KEY_SCHEMA = "kernelgod-own-key@1"
PERSON_ALPHABET = "abcdefghijklmnopqrstuvwxyz234567"     # lowercase base 32 (RFC 4648's letters)
PERSON_ID_RE = re.compile(r"p[a-z2-7]{12}")
PERSON_LABEL_MAX = 80
# One install shares a box among a team, not the public; the bound keeps the file and the
# console's list small, and an owner who meets it has a runaway script, not a team.
PEOPLE_MAX = 10000
ENTRY_KEYS = ("id", "label", "created")


class PeopleRefusal(ValueError):
    """A refusal with a stable code: a bad request (``http_status`` 400 or 404) or a registry
    that cannot be used."""

    def __init__(self, code: str, message: str, http_status: int = 400):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


@dataclass(frozen=True, slots=True)
class Person:
    id: str
    label: str
    created: int                 # unix seconds

    def as_json(self) -> dict:
        return {"id": self.id, "label": self.label, "created": self.created}


def check_label(label) -> str:
    """The label as stored: a string of at most PERSON_LABEL_MAX characters with no control
    characters, stripped of surrounding spaces. Anything else is refused."""
    if not isinstance(label, str):
        raise PeopleRefusal("bad_label", "label is a string")
    text = label.strip()
    if len(text) > PERSON_LABEL_MAX:
        raise PeopleRefusal("bad_label", f"a label is at most {PERSON_LABEL_MAX} characters")
    if any(unicodedata.category(c).startswith("C") for c in text):
        raise PeopleRefusal("bad_label", "a label holds no control characters")
    return text


def _entry(raw, where: str) -> Person:
    if not isinstance(raw, dict) or tuple(sorted(raw)) != tuple(sorted(ENTRY_KEYS)):
        raise PeopleRefusal("people_malformed", f"{where} is not an object of exactly {', '.join(ENTRY_KEYS)}")
    pid, label, created = raw["id"], raw["label"], raw["created"]
    if not isinstance(pid, str) or not PERSON_ID_RE.fullmatch(pid):
        raise PeopleRefusal("people_malformed", f"{where} has an id that is not p and 12 base-32 letters")
    try:
        if check_label(label) != label:
            raise PeopleRefusal("bad_label", "it has surrounding spaces")
    except PeopleRefusal as exc:
        raise PeopleRefusal("people_malformed", f"{where} has a bad label: {exc}") from None
    if not isinstance(created, int) or isinstance(created, bool) or created < 0:
        raise PeopleRefusal("people_malformed", f"{where} has a created time that is not whole seconds")
    return Person(pid, label, created)


def parse_people(text: str, source: str) -> "dict[str, Person]":
    """The people a registry file's ``text`` holds, by id, or a refusal (code people_malformed)
    that names ``source`` and the first thing wrong."""
    try:
        doc = json.loads(text)
    except ValueError as exc:
        raise PeopleRefusal("people_malformed", f"{source} is not JSON ({exc})") from None
    if not isinstance(doc, dict) or set(doc) != {"schema", "people"}:
        raise PeopleRefusal("people_malformed", f"{source} is not an object of exactly schema and people")
    if doc["schema"] != PEOPLE_SCHEMA:
        raise PeopleRefusal("people_malformed",
                            f"{source} names schema {doc['schema']!r}, not {PEOPLE_SCHEMA!r}")
    if not isinstance(doc["people"], list) or len(doc["people"]) > PEOPLE_MAX:
        raise PeopleRefusal("people_malformed", f"{source}'s people is not a list of at most {PEOPLE_MAX}")
    out: "dict[str, Person]" = {}
    for i, raw in enumerate(doc["people"]):
        person = _entry(raw, f"{source} entry {i}")
        if person.id in out:
            raise PeopleRefusal("people_malformed", f"{source} lists {person.id} twice")
        out[person.id] = person
    return out


def render_people(people: "dict[str, Person]") -> str:
    rows = sorted(people.values(), key=lambda p: (p.created, p.id))
    return json.dumps({"schema": PEOPLE_SCHEMA, "people": [p.as_json() for p in rows]}, indent=1) + "\n"


def new_person_id() -> str:
    return "p" + "".join(secrets.choice(PERSON_ALPHABET) for _ in range(12))


def person_owned(rec) -> bool:
    """Whether an agent token's entry (studio.json's ``agents``) names a person as its owner, ``"owner": "guest-<id>"``.
    No such token is honoured, because whoever holds it, the studio's owner included, would work in that person's
    workspace: the supervisor gives none to its children (selfhost/_kg_proc.py:without_person_agents), the door signs
    nothing in with it (frontdoor.Tokens), and KernelScope's serve takes it for nobody (serve/principal.py)."""
    owner = rec.get("owner") if isinstance(rec, dict) else None
    return isinstance(owner, str) and owner.strip().startswith("guest-")


def door_key(directory: Path, name: str, create: bool = True) -> "bytes | None":
    """A key only the door holds: 32 random bytes in the file ``name`` (mode 600) in the registry's private
    ``directory``, made once, or None when it is missing and ``create`` is false (a smoke's read-only door). A file that
    is not a private 32-byte file of this user's refuses (ValueError), because a key anyone else could read or write
    would sign for them."""
    path = Path(directory) / name
    if create and not path.exists():
        from rsi_core.io import atomic_write_bytes
        os.makedirs(directory, mode=0o700, exist_ok=True)
        # Written whole under another name and linked into place, so a crash never leaves an
        # empty key, and two doors starting at once keep the same one. The folder is synced too, because a
        # session key lost in a crash would sign everyone out again at the next start.
        try:
            atomic_write_bytes(path, secrets.token_bytes(32), create_mode=0o600, fsync=True, overwrite=False,
                               fsync_dir=True)
        except FileExistsError:
            pass
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        if create:
            raise
        return None
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) & 0o077:
            raise ValueError(f"{path} is not a private file of this user's")
        key = f.read()
    if len(key) != 32:
        raise ValueError(f"{path} does not hold a 32-byte key")
    return key


def door_session_key(directory: Path, now: float, window_s: int,
                     create: bool = True) -> "tuple[bytes | None, tuple[int, int] | None]":
    """The door's own session key (door_key of SESSION_KEY_FILE) and, while it lasts, the window ``(since, until)`` in
    which the door still takes a session cookie that the owner token's key alone signed before ``since``, so the door's
    move to its own key signs nobody out. The window opens only at the move itself, the door's first start with no
    key, no window and no OWN_KEY_FILE, and lasts ``window_s``. The window's record is written first, then the key,
    then the lasting mark of the move, so a crash between them keeps the window and the next start finishes the rest.
    Once the mark is there, a start that finds no key is the key's replacement (docs/release/CREDENTIALS.md), which
    ends every session, so it ends the window too and never opens one. A window that has ended is removed here, so
    nothing takes such a cookie again, and a record that is not a private, well-formed file of this user's counts as
    no window, so such cookies are refused. A read-only door (``create`` false, a smoke's) reads the key and the
    window and makes or removes nothing."""
    directory = Path(directory)
    record, mark = directory / OLD_KEY_WINDOW_FILE, directory / OWN_KEY_FILE
    moved, keyed = os.path.lexists(mark), (directory / SESSION_KEY_FILE).exists()
    if create and not moved and not keyed and not record.exists():
        os.makedirs(directory, mode=0o700, exist_ok=True)
        _write_new(record, {"schema": OLD_KEY_WINDOW_SCHEMA, "since": int(now), "until": int(now) + window_s})
    if create and moved and not keyed:
        end_old_key_window(directory)
    key = door_key(directory, SESSION_KEY_FILE, create=create)
    window = _read_window(record, window_s)
    if create and _mark_since(directory) is None:
        # The move's second is the window's, also when a door that stopped after the record finishes the move now. A
        # folder that holds a key but no window and no good mark may have lost both, so it takes this start's second,
        # or the key's own if the clock has gone back since the key was made, which
        # refuses a login to every session from before the move rather than to none: failing closed.
        # A mark that is there but unreadable (damaged, or loosened to 644 by a copy) is replaced the
        # same way, since reading it as no move at all would let in a session the owner token made in the window
        #, but not if another door starting at once has made it good meanwhile. Only
        # installs of this row's first commits, which no release carried, reach a key with no window and no mark
        # otherwise.
        made = int(os.lstat(directory / SESSION_KEY_FILE).st_mtime)
        _write_new(mark, {"schema": OWN_KEY_SCHEMA, "since": window[0] if window else max(int(now), made)},
                   replace=(lambda: _mark_since(directory) is None) if moved else None)
    if window is not None and now >= window[1]:
        if create:
            end_old_key_window(directory)
        window = None
    return key, window


class _GoodMeanwhile(Exception):
    """The file _write_new was to replace has become a good one meanwhile, so it stays."""


def _write_new(path: Path, doc: dict, replace: Callable[[], bool] | None = None) -> None:
    """``doc`` as a new private JSON file at ``path``, on disk with its folder before this returns. One already there,
    from another door starting at once, is kept, unless ``replace`` is given and still says, just before the rename,
    that it is to be replaced (a bad mark of the move, which another door may be making good too: door_session_key)."""
    from rsi_core.io import atomic_write_bytes

    def still_to_replace():
        if not replace():
            raise _GoodMeanwhile

    try:
        atomic_write_bytes(path, (json.dumps(doc) + "\n").encode(), create_mode=0o600, fsync=True,
                           overwrite=replace is not None, fsync_dir=True,
                           before_replace=still_to_replace if replace else None)
    except (FileExistsError, _GoodMeanwhile):
        pass


def door_moved_at(directory: Path) -> int:
    """The second the door moved to its own key, by its lasting mark (OWN_KEY_FILE), or 0 when it has no good one,
    which only a read-only door meets, because a door that writes makes or replaces the mark at its start
    (door_session_key). A session whose sign-in is before it sets no login (Tokens.before_move), even once the
    window's record is gone."""
    return _mark_since(directory) or 0


def _mark_since(directory: Path) -> "int | None":
    """The second in the mark of the move (OWN_KEY_FILE), or None when there is none or it is not a private,
    well-formed file of this user's holding a second after 0."""
    doc = _read_private_json(Path(directory) / OWN_KEY_FILE, OWN_KEY_SCHEMA)
    since = doc.get("since") if doc else None
    return since if isinstance(since, int) and not isinstance(since, bool) and since > 0 else None


def _read_window(path: Path, window_s: int) -> "tuple[int, int] | None":
    """The (since, until) the record at ``path`` holds, or None: a window longer than ``window_s`` is no window."""
    doc = _read_private_json(path, OLD_KEY_WINDOW_SCHEMA)
    if doc is None:
        return None
    since, until = doc.get("since"), doc.get("until")
    whole = all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in (since, until))
    return (since, until) if whole and since < until <= since + window_s else None


def _read_private_json(path: Path, schema: str) -> "dict | None":
    """The JSON object at ``path`` if it is a private regular file of this user's with ``schema``, else None."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) & 0o077:
            return None
        try:
            doc = json.loads(f.read(4096))
        except ValueError:
            return None
    return doc if isinstance(doc, dict) and doc.get("schema") == schema else None


def end_old_key_window(directory: Path) -> None:
    """Remove the record of the window (door_session_key), so the door takes no session cookie the owner token's key
    alone signed, at this start or any later one."""
    try:
        os.unlink(Path(directory) / OLD_KEY_WINDOW_FILE)
    except FileNotFoundError:
        pass


def secure_people_dir(directory: Path, create: bool) -> bool:
    """Make ``directory`` the registry's private home: created mode 700 when ``create`` and it is
    missing, and when it exists, a directory of this user's whose mode is tightened to 700 and whose
    people.json is tightened to 600. False when it is missing and not created. Anything that cannot
    be made private refuses (people_dir_unsafe), because the registry never lives in a loose one."""
    d = Path(directory)
    try:
        st = d.lstat()
    except FileNotFoundError:
        if not create:
            return False
        d.mkdir(parents=True, mode=0o700)
        st = d.lstat()
    except OSError as exc:
        raise PeopleRefusal("people_dir_unsafe", f"{d} cannot be read ({exc})") from None
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise PeopleRefusal("people_dir_unsafe", f"{d} is not a directory of this user's (a link, a "
                                                 "file or someone else's), so the registry is not kept there")
    try:
        if stat.S_IMODE(st.st_mode) != 0o700:
            d.chmod(0o700)
        f = d / PEOPLE_FILE
        fst = f.lstat() if f.exists() or f.is_symlink() else None
        if fst is not None:
            if not stat.S_ISREG(fst.st_mode) or fst.st_uid != os.getuid():
                raise PeopleRefusal("people_dir_unsafe", f"{f} is not a file of this user's")
            if stat.S_IMODE(fst.st_mode) != 0o600:
                f.chmod(0o600)
    except OSError as exc:
        raise PeopleRefusal("people_dir_unsafe", f"{d} could not be made private ({exc})") from None
    return True


class People:
    """The registry in ``directory``. Loading refuses (PeopleRefusal) a file that is not as this
    class writes it; a directory with no file yet is a registry with nobody in it. ``read_only``
    registries (a smoke's view of the studio's own) refuse every change."""

    def __init__(self, directory: Path, read_only: bool = False):
        self.path = Path(directory) / PEOPLE_FILE
        self.read_only = read_only
        # guards _people and every write of the file, so two mints never lose one another's person
        self._lock = threading.Lock()
        self._people = self._load()

    def _load(self) -> "dict[str, Person]":
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except (OSError, UnicodeDecodeError) as exc:
            raise PeopleRefusal("people_unreadable", f"{self.path} cannot be read ({exc})") from None
        return parse_people(text, str(self.path))

    def get(self, pid: str) -> "Person | None":
        if not isinstance(pid, str):
            return None
        with self._lock:
            return self._people.get(pid)

    def labelled(self, label: str) -> bool:
        """Whether a person has exactly this label (add refuses a second one)."""
        with self._lock:
            return any(p.label == label for p in self._people.values())

    def listing(self) -> "list[Person]":
        with self._lock:
            return sorted(self._people.values(), key=lambda p: (p.created, p.id))

    def count(self, since: float = 0) -> int:
        """How many people the registry holds, or with ``since`` how many were made at or after that time."""
        with self._lock:
            return sum(p.created >= since for p in self._people.values()) if since else len(self._people)

    def add(self, label: str = "", pid: "str | None" = None) -> Person:
        """A new person with ``label``, written to the file before it is returned. A label another
        person already has is refused, so the owner who means that person names their id. ``pid`` is an
        id the caller drew already (new_person_id), for a temporary account that is marked before it exists
        (door_temporary.py); one the registry holds is refused."""
        text = check_label(label)
        self._writable()
        with self._lock:
            if len(self._people) >= PEOPLE_MAX:
                raise PeopleRefusal("people_full", f"the registry holds {PEOPLE_MAX} people, its limit")
            if text:
                same = [p.id for p in self._people.values() if p.label == text]
                if same:
                    raise PeopleRefusal("label_taken", f"{same[0]} already has the label {text!r}: "
                                                       "name that person by id, or choose another label", 409)
            if pid is not None and (not PERSON_ID_RE.fullmatch(pid) or pid in self._people):
                raise PeopleRefusal("bad_id", "a new person's id is p and 12 base-32 letters that nobody has")
            while pid is None or pid in self._people:
                pid = new_person_id()
            person = Person(pid, text, int(time.time()))
            self._commit(dict(self._people, **{pid: person}), "so no person was made")
            return person

    def remove(self, pid: str) -> Person:
        """Forget person ``pid``: the entry goes from the file, so the door signs their cookies and
        codes in as nobody from now on. The id is not reserved afterwards, because a new draw
        meets it with odds of 1 in 32**12."""
        self._writable()
        with self._lock:
            person = self._people.get(pid) if isinstance(pid, str) else None
            if person is None:
                raise PeopleRefusal("unknown_person", f"no person {str(pid)[:40]!r} in this door's registry", 404)
            self._commit({k: v for k, v in self._people.items() if k != pid}, "so the person is still listed")
            return person

    def _writable(self) -> None:
        if self.read_only:
            raise PeopleRefusal("people_read_only", "this registry is a read-only view (a smoke's), "
                                                    "so it changes nothing", 409)

    def _commit(self, people: "dict[str, Person]", unchanged: str) -> None:
        """Write ``people`` and only then take it as the registry (callers hold _lock)."""
        try:
            self._write(render_people(people))
        except OSError as exc:
            # the old file still stands, so memory keeps matching it. 500, not 503: the console
            # retries a 503 as a restart, and a full or read-only disk is no restart
            raise PeopleRefusal("people_unwritable", f"{self.path} could not be written ({exc}), "
                                                     f"{unchanged}", 500) from None
        self._people = people

    def _write(self, text: str) -> None:
        """The whole file through a temp file beside it (mode 600 before any byte lands), synced,
        renamed over the old one, and the directory synced, so the new name survives a crash."""
        from rsi_core.io import atomic_write_text
        d = self.path.parent
        if not d.is_dir():
            d.mkdir(parents=True, mode=0o700)
            d.chmod(0o700)
        atomic_write_text(self.path, text, encoding="utf-8", create_mode=0o600, fsync=True,
                          fsync_dir=True)


SUSPENDED_FILE, SUSPENDED_SCHEMA = "suspended.json", "kernelgod-suspended@1"


class Suspended:
    """The people the studio's owner suspended, as {person id: when, in unix seconds}, in
    ``suspended.json`` beside the registry. A suspended person stays in the registry with their login
    and their data; the door signs them in nowhere until the owner resumes them. It is a file of its
    own, so the registry's file keeps its exact form, which an older door also reads. A file that is
    missing or cannot be read means nobody is suspended: the door starts all the same, because one damaged
    file must not close the studio to everyone, and says so in one line (``unread``), so the owner can
    suspend again. A delete of the person removes their entry (door_erase.py)."""

    def __init__(self, directory: Path, read_only: bool = False):
        self.path, self.read_only = Path(directory) / SUSPENDED_FILE, read_only
        self._lock = threading.Lock()
        self.unread: "str | None" = None              # why the file on disk was not read, for the start's log line
        self._since = self._load()

    def _load(self) -> "dict[str, int]":
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, RecursionError) as exc:     # a file nested too deep to parse is damaged too
            self.unread = f"{self.path} cannot be read ({type(exc).__name__})"
            return {}
        since = doc.get("suspended") if isinstance(doc, dict) and doc.get("schema") == SUSPENDED_SCHEMA else None
        if not isinstance(since, dict) or not all(
                isinstance(pid, str) and PERSON_ID_RE.fullmatch(pid) and isinstance(when, int)
                and not isinstance(when, bool) for pid, when in since.items()):
            self.unread = f"{self.path} is not a {SUSPENDED_SCHEMA} file"
            return {}
        return since

    def since(self, pid: str) -> "int | None":
        """When ``pid`` was suspended, or None: one dict read, at every request of a signed-in person."""
        return self._since.get(pid)

    def set(self, pid: str, when: "int | None") -> "int | None":
        """Suspend ``pid`` from ``when`` (kept if they already are), or with None resume them; written before
        it takes effect. Answers since when they are suspended now."""
        if self.read_only:
            raise PeopleRefusal("people_read_only", "this registry is a read-only view, so it changes nothing", 409)
        from rsi_core.io import atomic_write_json
        with self._lock:
            since = dict(self._since)
            if when is None:
                since.pop(pid, None)
            else:
                since.setdefault(pid, when)
            if since != self._since:
                try:
                    atomic_write_json(self.path, {"schema": SUSPENDED_SCHEMA, "suspended": since},
                                      create_mode=0o600, fsync_dir=True)
                except OSError as exc:
                    raise PeopleRefusal("people_unwritable", f"{self.path} could not be written ({exc}), "
                                                             "so nothing changed", 500) from None
                self._since = since
            return since.get(pid)
