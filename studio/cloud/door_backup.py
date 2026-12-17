"""Rotating snapshots of the front door's state folder, kept on the same box.

The door's folder (``KG_HOME/door``) holds every account: the people, their usernames and password
hashes, the invites, and the record of spent invite codes. Nothing else holds a copy, so losing a
file there loses every account, and losing the record of spent codes makes used and withdrawn invite
links work again. The supervisor therefore copies the folder's files to
``KG_HOME/door-snapshots/<UTC time>/`` when it starts and then every ``door_snapshot_hours``.

- A snapshot is the folder's regular files, each read whole while the door's sign-up lock is held,
  so a sign-up is in all of them or in none. The pending erases in ``erasing/`` are not copied.
- It is written to a hidden folder first and renamed into place once every file is on disk, so a
  snapshot is whole or absent. Folders are mode 700 and files mode 600, as the door's own are,
  because they hold password hashes and the key of the door's network tags.
- A folder that has not changed since the newest snapshot gets no new one, so the snapshots kept
  are different states of the door.
- At most ``door_snapshots_keep`` are kept, and none older than that many periods except the
  newest. So a damaged folder has to be noticed within that time (two days by default), and a
  person the owner forgot is gone from every snapshot within it while the studio runs.
- A restore never brings a spent invite back: the record of spent codes only grows, so the
  restored record is the snapshot's joined with the one the folder held and with what the
  folder's list of invites says was used or withdrawn (``merged_spent``). The count of each
  person's own invites is joined the same way (door_invites.merged), so no used one comes back.
- A restore keeps what ended after the snapshot ended. The record of ended sessions is joined with the
  folder's (``merged_signed_out``), so a sign-out holds; so is the list of suspended people
  (``merged_suspended``), so a suspension holds, and a person resumed after the snapshot is suspended again
  and named to the owner; the owner's pause of sign-ups stays while either side has it; and the owner's
  login is the folder's (``kept_owner_login``), so an older password of theirs signs nobody in and the
  sessions its last setting ended stay ended.
- A restore keeps the door's session key (door_people.SESSION_KEY_FILE) as the folder holds it, and takes the
  snapshot's only into an empty folder, one restored from nothing: in any other folder a missing key was moved aside
  to replace it. A snapshot from before the door had its own key, or from before the key was replaced, would
  otherwise sign everyone out again or bring a replaced key back. The folder's mark stays too, and a folder with none
  takes the snapshot's, since no person's session from before it counts. The record of the old key's window
  (OLD_KEY_WINDOW_FILE), which has ended for good, is never restored, and a folder's own goes.
- A file that is not JSON was damaged. A copy holds that file as the newest copy has it, so one
  damaged file never stops the copies of the others and never pushes out its own last good state.
- Nothing here prints or logs a file's content, and nothing copies a snapshot anywhere else (``kernelgod backup``
  went on 2026-12-08 with the owner's other ways into a person's workspace).

``kernelgod door-snapshots`` lists them and ``kernelgod door-snapshots --restore NAME`` puts one
back (docs/SELFHOST.md).
"""
from __future__ import annotations

import calendar
import contextlib
import json
import os
import re
import stat
import time
from pathlib import Path

import door_invites
import door_logins
import door_people

SNAPSHOTS = "door-snapshots"
#: install.json's settings and their defaults: a snapshot every hour, 48 kept
DEFAULTS = {"door_snapshot_hours": 1, "door_snapshots_keep": 48}
#: the door's record of spent invite codes (frontdoor.INVITES_USED), which a restore joins
SPENT = "invites_used.json"
SPENT_SCHEMA = "kernelgod-invites-used@1"
#: the door's list of invites (frontdoor.INVITES), whose used and withdrawn rows are spent codes too
LISTED = "invites.json"
#: the door's record of ended sessions (frontdoor.SIGNED_OUT), which a restore joins
SIGNED_OUT = "signed_out.json"
SIGNED_OUT_SCHEMA = "kernelgod-signed-out@1"
#: the owner's pause of sign-ups (frontdoor.PAUSED_FILE), an empty file, which a restore keeps while either side has it
PAUSED = "signups_paused"
#: the door's logins, whose owner row a restore keeps as the folder has it
LOGINS, LOGINS_SCHEMA, OWNER = door_logins.LOGINS_FILE, door_logins.LOGINS_SCHEMA, door_logins.OWNER
#: no file of the door's is near this size, so a larger one is not read into memory or copied
MAX_BYTES = 64 << 20
#: the most a setting may say: a year between snapshots, ten thousand kept
_MOST = {"door_snapshot_hours": 24 * 366, "door_snapshots_keep": 10_000}
_NAME = re.compile(r"[0-9]{8}T[0-9]{6}Z")


def settings(cfg) -> "tuple[int, int]":
    """(hours between snapshots, snapshots kept) from an install's settings. A value that is not a
    whole number of at least 1 leaves the default, so a mistyped setting never turns the copies off."""
    cfg = cfg if isinstance(cfg, dict) else {}
    got = {k: min(v, _MOST[k]) if isinstance(v := cfg.get(k), int) and not isinstance(v, bool) and v >= 1 else d
           for k, d in DEFAULTS.items()}
    return got["door_snapshot_hours"], got["door_snapshots_keep"]


def _is_own_dir(path: Path) -> bool:
    """Whether ``path`` is a real folder of this user's: never a link to one."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()


def _private(directory: Path) -> None:
    """``directory`` as a folder only this user reads, or OSError: made mode 700, or tightened to it."""
    with contextlib.suppress(FileExistsError):
        os.mkdir(directory, 0o700)
    if not _is_own_dir(directory):
        raise OSError(f"{directory} is not a folder of this user's")
    if stat.S_IMODE(os.lstat(directory).st_mode) != 0o700:
        os.chmod(directory, 0o700)


def _read(directory: Path) -> "dict[str, bytes]":
    """The regular files of this user's directly in ``directory`` by name, without the hidden ones
    (a write in progress). A link is never followed. OSError for a file past MAX_BYTES."""
    out = {}
    for name in sorted(os.listdir(directory)):
        if name.startswith("."):
            continue
        try:
            fd = os.open(directory / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            continue                               # a link, or a file that went while we listed
        try:
            st = os.fstat(fd)
            if stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid():
                if st.st_size > MAX_BYTES:
                    raise OSError(f"{name} is larger than any file of the door's")
                with open(fd, "rb", closefd=False) as f:
                    out[name] = f.read(MAX_BYTES + 1)
        finally:
            os.close(fd)
    return out


def _write_one(path: Path, raw: bytes) -> None:
    """``raw`` as a new file at ``path``, mode 600 whatever the umask, on disk before this returns."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def _sync(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _remove(snapshot: Path) -> None:
    """Remove one snapshot folder: its files, then itself. Only a real folder of this user's is
    touched, and what cannot be removed is left for the next pass."""
    if not _is_own_dir(snapshot):
        return
    with contextlib.suppress(OSError):
        for name in os.listdir(snapshot):
            os.unlink(snapshot / name)
        os.rmdir(snapshot)


def _seconds(name: str) -> "float | None":
    try:
        return calendar.timegm(time.strptime(name, "%Y%m%dT%H%M%SZ"))
    except ValueError:
        return None


def listing(root: Path) -> "list[str]":
    """The snapshots under ``root`` by name, oldest first. A name is its UTC time; a folder whose
    name is no time, a link, and a root that is not a real folder of this user's hold none."""
    root = Path(root)
    if not _is_own_dir(root):
        return []
    try:
        names = os.listdir(root)
    except OSError:
        return []
    return sorted(n for n in names if _NAME.fullmatch(n) and _seconds(n) is not None and _is_own_dir(root / n))


def _rotate(root: Path, keep: int, hours: int, now: float) -> None:
    """Drop the snapshots past ``keep`` and those older than ``keep`` periods of ``hours``, never
    the newest, and what a stopped supervisor left half written."""
    kept = listing(root)
    old = [n for n in kept[:-1] if _seconds(n) < now - keep * hours * 3600]
    for name in dict.fromkeys(old + kept[:max(0, len(kept) - keep)]):
        _remove(root / name)
    if not _is_own_dir(root):
        return
    from rsi_core import pidreclaim
    if not pidreclaim.sees_all_processes():
        return              # a pid this process cannot see is not a writer that stopped: its half snapshot stays
    with contextlib.suppress(OSError):
        for name in os.listdir(root):
            # .<time>.<pid>.tmp: one whose writer still runs is that writer's, in progress
            writer = name.split(".")[-2] if name.startswith(".") and name.endswith(".tmp") else ""
            if writer.isdigit() and not _alive(int(writer)):
                _remove(root / name)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def _is_json(raw: bytes) -> bool:
    try:
        json.loads(raw)
    except ValueError:
        return False
    return True


def _damaged(files: "dict[str, bytes]") -> "list[str]":
    """The .json files that are not JSON: the door writes each of its files whole, so one that does
    not parse was damaged, and a copy of it must never push out a good one."""
    return sorted(name for name, raw in files.items() if name.endswith(".json") and not _is_json(raw))


def take(door: Path, root: Path, keep: int = DEFAULTS["door_snapshots_keep"],
         hours: int = DEFAULTS["door_snapshot_hours"], lock=None, now: "float | None" = None,
         damaged_too: bool = False, damaged: "list[str] | None" = None) -> "str | None":
    """Snapshot ``door`` under ``root``, then drop the snapshots past ``keep`` or older than ``keep``
    periods of ``hours`` (never the newest), whether or not a new one was made. The new snapshot's
    name, or None when the folder holds no file or is as the newest snapshot has it. ``lock`` is
    held while the files are read (the door's sign-up lock). OSError when it cannot be written,
    with no part of a snapshot left behind. A file of the folder that is damaged (not JSON) is
    copied as the newest snapshot with a good state of it has it, or left out when none has, and
    its name is added to ``damaged``: the door goes on without its list of invites, so refusing
    the whole folder would leave new accounts in no copy. A restore keeps the folder it replaces
    whatever its state (``damaged_too``)."""
    door, root = Path(door), Path(root)
    now = time.time() if now is None else now
    try:
        with lock or contextlib.nullcontext():
            try:
                files = _read(door)
            except FileNotFoundError:
                return None
        if _is_own_dir(root):
            _private(root)                         # tightened even when no new snapshot is made
        kept = listing(root)
        newest = _read(root / kept[-1]) if kept else {}
        for fname in [] if damaged_too else _damaged(files):
            if damaged is not None:
                damaged.append(fname)
            # its last good state, which need not be the newest copy's: a restore keeps the folder it
            # replaces, damaged files and all, as a copy
            good = next((raw for raw in (newest.get(fname) if name == kept[-1] else _read(root / name).get(fname)
                                         for name in reversed(kept)) if raw is not None and _is_json(raw)), None)
            if good is None:
                del files[fname]
            else:
                files[fname] = good
        if not files or files == newest:
            return None
        _private(root)
        # a snapshot made within the second of the newest one, or before it by the clock, takes the next name
        stamp = max(int(now), int(_seconds(kept[-1])) + 1 if kept else 0)
        name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(stamp))
        tmp = root / f".{name}.{os.getpid()}.tmp"
        _private(tmp)
        try:
            for fname, raw in files.items():
                _write_one(tmp / fname, raw)
            _sync(tmp)
            os.rename(tmp, root / name)
        except OSError:
            _remove(tmp)
            raise
        _sync(root)
        return name
    finally:
        _rotate(root, keep, hours, now)


def _number(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _listed_spent(raw: "bytes | None") -> "tuple[dict, dict]":
    """What the door's list of invites alone says is spent, as (used, counts) of the spent record:
    a row marked used or withdrawn, and the people a sign-up invite's row says it made. The door
    reads the list this way at its start (frontdoor._spent_and_listed), so a code stays spent while
    either file survives, and a restore replaces both."""
    used, counts = {}, {}
    try:
        rows = json.loads(raw)["invites"]
    except (TypeError, ValueError, KeyError):
        return used, counts
    for r in rows.values() if isinstance(rows, dict) else ():
        if not isinstance(r, dict) or not isinstance(r.get("digest"), str) or not _number(r.get("exp")):
            continue
        made = len(r["people"]) if isinstance(r.get("people"), list) else 0
        if r.get("revoked") or r.get("used") or (made and _number(r.get("uses")) and made >= r["uses"]):
            used[r["digest"]] = r["exp"]
        elif made:
            counts[r["digest"]] = [made, r["exp"]]
    return used, counts


def merged_spent(snapshot: "bytes | None", current: "bytes | None",
                 listed: "bytes | None" = None) -> "bytes | None":
    """The record of spent invites a restore writes: the snapshot's, joined with the one the folder
    holds now and with what the folder's list of invites (``listed``) says is spent. A code spent
    or withdrawn after the snapshot stays spent, and an invite with uses left keeps the highest
    count, because a use is never given back by a restore. A side that cannot be read as the door
    writes it counts as empty; None when nothing can, and the snapshot's file is then restored as it is."""
    number = _number

    def parsed(raw):
        # entry by entry, as the door's readers do (frontdoor.load_invites_used, load_invite_counts): one bad
        # entry never hides the others, and only whole numbers count
        try:
            doc = json.loads(raw)
        except (TypeError, ValueError):
            return None
        if not isinstance(doc, dict) or not isinstance(doc.get("used"), dict):
            return None
        counts = doc.get("counts") if isinstance(doc.get("counts"), dict) else {}
        return (doc, {d: e for d, e in doc["used"].items() if number(e)},
                {d: v for d, v in counts.items() if isinstance(v, list) and len(v) == 2 and all(map(number, v))})
    old, new, extra = parsed(snapshot), parsed(current), _listed_spent(listed)
    if not any(extra) and old is None and new is None:
        return None
    sides = [(side[1], side[2]) for side in (old, new) if side is not None] + [extra]
    used, counts = {}, {}
    for side_used, _ in sides:
        for digest, exp in side_used.items():
            used[digest] = max(exp, used.get(digest, exp))
    for _, side_counts in sides:
        for digest, count in side_counts.items():
            if digest not in used:
                # the highest count, and the latest end, at which the door forgets the count: a public invite's end
                # moves (frontdoor.py Door._keep_public_open), and its count must not end before it
                counts[digest] = [max(of) for of in zip(count, counts.get(digest, count))]
    # the schema is the door's own, whatever the snapshot's file said: a wrong one refuses the door's start
    base = (new or old or ({},))[0]
    return (json.dumps(dict(base, schema=SPENT_SCHEMA, used=used, counts=dict(sorted(counts.items())))) + "\n").encode()


def _entries(raw: "bytes | None", schema: str, key: str) -> "dict | None":
    """The ``key`` object of a door file of ``schema``, or None when ``raw`` is no such file (missing or damaged)."""
    try:
        doc = json.loads(raw)
    except (TypeError, ValueError, RecursionError):        # a file nested too deep to parse is damaged too
        return None
    entries = doc.get(key) if isinstance(doc, dict) and doc.get("schema") == schema else None
    return entries if isinstance(entries, dict) else None


def merged_signed_out(snapshot: "bytes | None", current: "bytes | None") -> "bytes | None":
    """The record of ended sessions a restore writes (frontdoor.SIGNED_OUT): every session either side ended,
    each forgotten at the later of its two times, so a sign-out made after the snapshot still holds. Entry by
    entry, as the door reads it (frontdoor.load_signed_out), and only whole numbers count. A side that cannot be
    read counts as empty; None when neither can, and the snapshot's file is then restored as it is."""
    sides = [side for side in (_entries(snapshot, SIGNED_OUT_SCHEMA, "sessions"),
                               _entries(current, SIGNED_OUT_SCHEMA, "sessions")) if side is not None]
    if not sides:
        return None
    ended = {}
    for side in sides:
        for digest, forget in side.items():
            if _number(forget):
                ended[digest] = max(forget, ended.get(digest, forget))
    return (json.dumps({"schema": SIGNED_OUT_SCHEMA, "sessions": dict(sorted(ended.items()))}) + "\n").encode()


def merged_suspended(snapshot: "bytes | None", current: "bytes | None") -> "tuple[bytes | None, list[str]]":
    """The list of suspended people a restore writes (door_people.Suspended), and the people in it whom
    ``current`` does not suspend, sorted. It holds everyone either side suspends, from the earlier time, so a
    suspension made after the snapshot holds, and a person resumed after it is suspended again. The door reads
    the list whole or not at all, so a side with one bad entry counts as empty, as does one that cannot be read;
    (None, []) when neither can be read, and the snapshot's file is then restored as it is."""
    def parsed(raw):
        since = _entries(raw, door_people.SUSPENDED_SCHEMA, "suspended")
        good = since is not None and all(isinstance(pid, str) and door_people.PERSON_ID_RE.fullmatch(pid)
                                         and _number(when) for pid, when in since.items())
        return since if good else None
    old, new = parsed(snapshot), parsed(current)
    if old is None and new is None:
        return None, []
    since = dict(new or {})
    for pid, when in (old or {}).items():
        since[pid] = min(when, since.get(pid, when))
    raw = json.dumps({"schema": door_people.SUSPENDED_SCHEMA, "suspended": dict(sorted(since.items()))}) + "\n"
    return raw.encode(), sorted(set(since) - set(new or {}))


def _login_rows(raw: "bytes | None", owner: "bool | None" = None) -> "list | None":
    """The rows of a logins file as the door loads it (door_logins.parse_logins), or None for one that is missing or
    that the door would refuse to start on, one bad row being enough. ``owner`` True or False judges only the owner's
    row, or only the people's, as a file that held nothing else: a restore takes the folder's owner row and the
    snapshot's people, so a bad row it does not take costs nothing, and it never writes one the door refuses."""
    if raw is None:
        return None
    try:
        doc = json.loads(raw.decode("utf-8"))
        if owner is not None and isinstance(doc, dict) and isinstance(doc.get("logins"), list):
            doc["logins"] = [r for r in doc["logins"] if (isinstance(r, dict) and r.get("subject") == OWNER) == owner]
        return list(door_logins.parse_logins(json.dumps(doc), LOGINS).values())
    except (ValueError, RecursionError, door_people.PeopleRefusal):
        return None


def _owner_row(raw: "bytes | None") -> "dict | None":
    rows = _login_rows(raw, owner=True)
    return rows[0] if rows else None


def kept_owner_login(snapshot: "bytes | None", current: "bytes | None") -> "bytes | None":
    """The logins a restore writes (door_logins.Logins): the snapshot's people's rows, and the owner's row as the
    folder holds it now. So the password the owner set last is the one that signs them in, and the owner
    sessions its setting ended stay ended (Logins.owner_since). A snapshot with no logins file gets the owner's
    row alone. None when the folder holds no owner row the door would load, or the snapshot's people's rows are not
    (_login_rows), and the snapshot's file is then restored as it is. ValueError when a person of the snapshot holds
    the owner's username, which the door would refuse to start on; it names the person, never the username."""
    mine = _owner_row(current)
    people = [] if snapshot is None else _login_rows(snapshot, owner=False)
    if mine is None or people is None:
        return None
    name = door_logins.fold(mine["username"])
    clash = next((r for r in people if door_logins.fold(r["username"]) == name), None)
    if clash is not None:
        raise ValueError(f"guest-{clash['subject']} held your username in this snapshot: start the studio, "
                         "give yourself another username on your account page, stop it and restore again")
    return (json.dumps({"schema": LOGINS_SCHEMA, "logins": people + [mine]}, indent=1) + "\n").encode()


def restore(root: Path, name: str, door: Path) -> "tuple[str | None, list[str], dict]":
    """Make ``door``'s files those of snapshot ``name``, with the studio stopped, except what ended since: the
    record of spent invites is joined with the folder's own (merged_spent), and so are the count of each person's
    own invites (door_invites.merged), the record of ended sessions (merged_signed_out) and the list of suspended
    people (merged_suspended); the pause of sign-ups stays while either side has it; the owner's login is the
    folder's (kept_owner_login); and the door's session key stays as the folder holds it. The folder as it was is
    snapshotted first, so a restore can itself be undone: (that snapshot's name, or None when the folder was already
    kept as it is or held nothing; the files put back; what the restore brings back that the folder did not have, for
    its caller to say: "suspended", the people it suspends whom the folder's list did not, sorted; "paused", whether
    it pauses sign-ups the folder let in; "login", "older" when the owner's login is the snapshot's, because the
    folder's logins file held none or could not be read, "none" when that file could not be read and the snapshot's
    holds no owner login either, "kept" when the snapshot's logins file could not be read and the folder's is kept
    whole, "damaged" when the snapshot's could not be read and the folder held none
    that could, so the snapshot's is written as it is and the start refuses it, else None). Every file is written
    beside its place first and only then moved in by a rename, so a restore that cannot write changes nothing; a
    file the snapshot does not hold is removed last, and a move that fails puts back the files already moved.
    ValueError for a name that is no snapshot here, or for a person of the snapshot who holds the owner's
    username."""
    root, door = Path(root), Path(door)
    if not _NAME.fullmatch(name) or name not in listing(root):
        raise ValueError(f"{name} is not a snapshot in {root}")
    files = _read(root / name)
    if not files:
        raise ValueError(f"the snapshot {name} holds no file")
    before = take(door, root, keep=10 ** 9, hours=10 ** 6, damaged_too=True)       # the restore drops no snapshot
    _private(door)
    have = _read(door)
    spent = merged_spent(files.get(SPENT), have.get(SPENT), have.get(LISTED))
    if spent is not None:
        files[SPENT] = spent
    counted = door_invites.merged(files.get(door_invites.PERSON_INVITES), have.get(door_invites.PERSON_INVITES))
    if counted is not None:
        files[door_invites.PERSON_INVITES] = counted
    # what ended after the snapshot stays ended: a sign-out, a suspension, the pause of sign-ups, the owner's login
    ended = merged_signed_out(files.get(SIGNED_OUT), have.get(SIGNED_OUT))
    if ended is not None:
        files[SIGNED_OUT] = ended
    suspended, again = merged_suspended(files.get(door_people.SUSPENDED_FILE), have.get(door_people.SUSPENDED_FILE))
    if suspended is not None:
        files[door_people.SUSPENDED_FILE] = suspended
    paused = PAUSED in files and PAUSED not in have
    if PAUSED in have:
        files[PAUSED] = have[PAUSED]
    logins = kept_owner_login(files.get(LOGINS), have.get(LOGINS))
    if logins is not None:
        files[LOGINS] = logins
    # The owner's login comes from the snapshot when the folder's could not be taken: its older password, or none. A
    # snapshot's logins file that cannot be read never replaces a folder's that can: the folder's stays whole. One
    # that replaces a folder's damaged one, or none, is written as it is, and the start then refuses it and says so.
    unread = LOGINS in have and _login_rows(have[LOGINS]) is None
    damaged = LOGINS in files and _login_rows(files[LOGINS]) is None
    if damaged and LOGINS in have and not unread:
        files[LOGINS] = have[LOGINS]
        login = "kept"
    elif damaged:
        login = "damaged"
    elif logins is None and _owner_row(files.get(LOGINS)) is not None:
        login = "older"
    else:
        login = "none" if unread and logins is None else None
    back = {"suspended": again, "paused": paused, "login": login}
    # The folder's session key stays as the folder holds it, so a snapshot from before the key was made, or before it
    # was replaced, signs no one out and brings no replaced key back. A folder with any file and no key had its key
    # moved aside to replace it, and the next start makes a new one; only an empty folder takes the snapshot's. The
    # mark of the move stays as the folder holds it, or comes from the snapshot when the folder has none, and the old
    # key's window never comes back (door_people.OLD_KEY_WINDOW_FILE).
    key, mark = door_people.SESSION_KEY_FILE, door_people.OWN_KEY_FILE
    files.pop(door_people.OLD_KEY_WINDOW_FILE, None)
    if mark in have:
        files[mark] = have[mark]
    if key in have:
        files[key] = have[key]
    elif have:
        files.pop(key, None)
    staged = {fname: door / f".{fname}.{os.getpid()}.tmp" for fname in files}
    try:
        for fname, tmp in staged.items():
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            _write_one(tmp, files[fname])
    except OSError:
        for tmp in staged.values():
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        raise
    moved = []
    try:
        for fname, tmp in staged.items():
            os.replace(tmp, door / fname)
            moved.append(fname)
        for known in have:
            if known not in files:
                os.unlink(door / known)
                moved.append(known)
    except OSError:
        # half moved in: put back what was moved, as far as the disk allows, so the door never starts on the
        # logins of one time and the people of another
        for fname in moved:
            tmp = door / f".{fname}.{os.getpid()}.tmp"
            with contextlib.suppress(OSError):
                if fname in have:
                    _write_one(tmp, have[fname])
                    os.replace(tmp, door / fname)
                else:
                    os.unlink(door / fname)
        for tmp in staged.values():
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        raise
    _sync(door)
    return before, sorted(files), back
