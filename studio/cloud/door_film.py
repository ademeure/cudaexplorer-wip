"""The Welcome's films at the front door.

The Welcome offers the tutorial and two versions of the Overview. Each has an AV1 WebM, an H.264 MP4 and a WebVTT
file (the tutorial's chapters or one cue for an Overview). The operator delivers them to one folder outside git,
KG_HOME/film, or the absolute folder install.json's welcome_film names (Supervisor.film_folder). The door serves them to
every reader, signed in or not, at FILM/<name>, and FILM names them (frontdoor.py Door._film). "The film" below is what
one check found in the folder, which may be any combination of the three films.

- The check (Check.check) runs on a thread of its own, at the door's start and then CHECK_EVERY_S after each check
  ends, never on a request. So a delivery shows once the first check that starts after it has hashed and copied it.
  The film is on only when the folder is a real folder of the door's user that group and others cannot write, holding
  exactly one regular file of each kind for every film present. Each file is named <prefix>.<16 hex>.<webm|mp4|vtt>
  with a prefix from FILMS. Each must be a file of the door's user, of at most MAX_BYTES and not
  writable by group or others, whose sha256 begins with the 16 hex digits of its name. Other names are ignored,
  because a delivery leaves .part files there. Anything else, a half-delivered Overview beside a whole tutorial included,
  leaves no film, with one log line that names the failed check. A pass that finds the folder as the last one did does
  nothing more. A folder the operator never named that does not exist is an install with no film, which logs nothing
  about it.
- The copy. The check copies each file into a folder of the door's own (mode 700, files mode 400), hashing the bytes
  as it copies them, under a temporary name that becomes the file's name only when the hash matches. Answers read only
  those copies, each through a descriptor it opens itself, so a name the door ever serves maps to bytes that hash to
  it, whatever happens to the delivered files afterwards, and `immutable` caching stays true. The check copies only
  while the copies' disk keeps FREE_FLOOR free besides them, or the door's own floor where that is higher and guards
  the same disk (Check._floor). A copy that runs out of room all the same tries again ROOM_RETRY_PASSES passes later,
  and the copies of a film that has been off for OFF_PASSES passes in a row go. A film's folder that is the copies'
  folder, lies inside it or holds it is no film, and nothing is copied there or removed from there (_apart), so the
  door never takes a delivered file for a copy of its own.
- No text of a request is ever joined into a path: a request's name is only a key in the table (Film) that
  the last passing check made, and a miss is 404.
- The turns (Turns) keep the film's answers to at most AT_ONCE sending at once, PER_NETWORK of them for one client
  network, and WAITING more waiting up to WAIT_S for a turn, WAITING_PER_NETWORK of them for one network, and readers
  the door cannot place in a network share one. A 206 carries at most RANGE_MAX bytes. An answer that has run
  PACE_AFTER_S and averaged under PACE_MIN bytes a second is closed, and so is every answer, a whole file's 200 too,
  once it has run TURN_MAX_S (send). So a turn lasts at most TURN_MAX_S and one socket timeout (SEND_TIMEOUT_S). These
  bounds stand by themselves: the proxy in front of a public door may limit nothing (2026-12-11, the public site's
  running nginx file had looser connection limits than the repo's template and none of its request-rate limits). They
  bound what the film costs the door, not what one client with many networks can take from the film's other readers.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import re
import stat
import threading
import time
from pathlib import Path

#: The tutorial, then Chiptune and Not Chiptune. The player mutes either cut for Blissful Silence.
FILMS = ("welcome", "promo", "promo-plain")
#: a film file's name: <its film>.<the first 16 hex digits of the file's sha256>.<its kind>
NAME = re.compile("(" + "|".join(map(re.escape, FILMS)) + r")\.([0-9a-f]{16})\.(webm|mp4|vtt)")
#: the kinds, in the order FILM and the page's mark name each film's files, with each one's Content-Type
KINDS = {"webm": "video/webm", "mp4": "video/mp4", "vtt": "text/vtt; charset=utf-8"}
MAX_BYTES = 256 << 20            # the most one file of the film may hold
PIECE = 1 << 20                  # the check reads, hashes and copies in pieces of this size
CHECK_EVERY_S = 60.0             # the check's period: from the end of one check to the start of the next
#: the door's own copies: a folder in its state (KG_HOME/door) that door-snapshots does not copy, as it copies the
#: folder's files alone (door_backup.py)
COPIES = "film-copies"
#: the bytes the check leaves free on the copies' disk besides the copies it makes, because that disk holds the door's
#: state too (people.json, its logins and invites), whose writes must never meet a full disk. Where the door keeps a
#: higher floor of its own on that disk, under which it makes no new account (signup_free_gib), a copy keeps
#: that one (Check._floor), so a film never stops sign-ups.
FREE_FLOOR = 1 << 30
#: the passes in a row a film may be off before its copies go, ten minutes at CHECK_EVERY_S: a film that comes back on
#: sooner, such as a delivery seen half done or a mode set back, is not copied again
OFF_PASSES = 10
#: the passes a copy that ran out of room waits before it tries again, five minutes at CHECK_EVERY_S, whatever the disk
#: says: statvfs knows nothing of a quota, and another writer's fill may pass, yet no pass fills the disk each minute
ROOM_RETRY_PASSES = 5

AT_ONCE = 24                     # the film's answers that send at once, on one door
PER_NETWORK = 4                  # of them for one client network (door_seen.client_network: an IPv4 address or a /64)
WAITING = 24                     # the answers that may wait for a turn besides
WAITING_PER_NETWORK = 4          # of them for one client network, so that one network never holds every waiting place
WAIT_S = 3.0                     # how long one waits, after which it is told 503
RANGE_MAX = 4 << 20              # the most bytes one 206 carries: a player asks again for the next part
SEND_TIMEOUT_S = 20.0            # a film answer's socket timeout, which bounds each piece it sends
SEND_PIECE = 64 << 10            # an answer sends in pieces this small, so its pace is judged often
PACE_AFTER_S = 20.0              # an answer that has run this long
PACE_MIN = 32 << 10              # and averaged under this many bytes a second is closed
#: and any answer that has run this long is closed, whatever its pace, so no turn is a long loan, a whole file's 200
#: included, which a client gets by sending no Range. A 206 of RANGE_MAX at the slowest pace allowed (PACE_MIN) ends
#: in 128 s, so an honest range reader never meets this, and a browser's player or a download manager asks again with
#: a Range.
TURN_MAX_S = 130.0
#: a film answer's Cache-Control: the bytes behind a name never change (the copy), so any cache may keep them
CACHE = "public, max-age=31536000, immutable"
#: one byte range, its unit matched without regard to case, since RFC 9110 14.1 makes range unit names case-insensitive
_RANGE = re.compile(r"bytes=([0-9]{1,19})-([0-9]{0,19})|bytes=-([0-9]{1,19})", re.IGNORECASE)


class Refused(Exception):
    """A check's verdict that the folder holds no film, with the one line that says why."""


class Film:
    """What one passing check found: each file's name and size, film by film in the order of FILMS and each film's
    files in the order of KINDS, and the door's folder that holds their copies. It never changes once made: a check that
    finds another film makes another, and the door swaps it in by one assignment (frontdoor.py show_film), so an answer
    that reads the door's film once has one whole table."""

    def __init__(self, copies: Path, files: dict):
        self.copies, self.files = Path(copies), dict(files)      # files: name -> size

    def line(self) -> str:
        """The names as FILM and the page's mark (door_preview.FILM_MARK) give them: "<webm> <mp4> <vtt>" for each film
        the folder holds, in FILMS order with absent films skipped."""
        return " ".join(self.files)


def content_type(name: str) -> str:
    return KINDS[NAME.fullmatch(name).group(3)]


def etag(name: str) -> str:
    """The strong ETag of the film's file ``name``: its name's 16 hex digits in quotes, the start of its sha256."""
    return f'"{NAME.fullmatch(name).group(2)}"'


def not_modified(if_none_match: "list[str]", tag: str) -> bool:
    """Whether a GET with these If-None-Match headers (headers.get_all's list) gets 304: one entity tag in their lists
    matches ``tag`` by the weak comparison RFC 9110 13.1.2 asks for, which ignores a W/ (nginx makes one as it
    compresses the vtt), or one is "*", which any file there is matches."""
    for value in if_none_match:
        for one in value.split(","):
            one = one.strip()
            if one == "*" or one.removeprefix("W/") == tag:
                return True
    return False


def answer_range(ranges: "list[str]", if_range: "list[str]", size: int, tag: str) -> "tuple[int, int, int]":
    """What a GET of a file of ``size`` bytes whose ETag is ``tag`` gets, by its Range and If-Range headers
    (headers.get_all's lists): (200, 0, size - 1) for the whole file, (206, first, last) for one range, cut to RANGE_MAX
    bytes from its first, which RFC 9110 15.3.7 allows and players follow with the next request, or (416, 0, -1) for
    a range that starts past the end. Several ranges, an inverted one, one that does not parse, two Range headers and an
    If-Range that is not ``tag`` get the whole file."""
    whole = (200, 0, size - 1)
    if len(ranges) != 1 or (if_range and [value.strip() for value in if_range] != [tag]):
        return whole
    m = _RANGE.fullmatch(ranges[0].strip())
    if m is None:
        return whole
    if m.group(3) is not None:                   # bytes=-n, the last n bytes
        if int(m.group(3)) == 0 or size == 0:
            return (416, 0, -1)
        first, last = max(0, size - int(m.group(3))), size - 1
    else:                                        # bytes=a-b or bytes=a-
        first = int(m.group(1))
        last = int(m.group(2)) if m.group(2) else size - 1
        if m.group(2) and last < first:          # an inverted range
            return whole
        if first >= size:
            return (416, 0, -1)
    return (206, first, min(last, size - 1, first + RANGE_MAX - 1))


def send(write, fd: int, first: int, last: int, clock=time.monotonic) -> bool:
    """Send bytes ``first`` to ``last`` of the open copy ``fd`` through ``write`` (the answer's socket), SEND_PIECE at a
    time, each read with pread, so no file position is shared and an answer holds one piece of memory -> whether it all
    went. It stops early, and the caller closes the connection, when the copy ends sooner than its table said, when the
    answer has run PACE_AFTER_S and averaged under PACE_MIN bytes a second, and when it has run TURN_MAX_S whatever its
    pace, so no turn is a long loan. The socket's timeout (SEND_TIMEOUT_S) bounds each piece, so an answer runs at most
    TURN_MAX_S and one timeout. A reader that left or stalled raises OSError from ``write``."""
    started, at = clock(), first
    while at <= last:
        piece = os.pread(fd, min(SEND_PIECE, last + 1 - at), at)
        if not piece:
            return False
        write(piece)
        at += len(piece)
        took = clock() - started
        if at <= last and (took >= TURN_MAX_S or took >= PACE_AFTER_S and at - first < PACE_MIN * took):
            return False
    return True


class Turns:
    """The film's turns on one door: at most AT_ONCE answers send at once, at most PER_NETWORK of them for one client
    network, and at most WAITING more wait up to WAIT_S for a turn, at most WAITING_PER_NETWORK of them for one network.
    A door keeps its own (make_server), never in the Film a check replaces, so a swap never lets more answers send. A
    network of None, where the door cannot tell clients apart (door_seen.client_network), is one network that all such
    readers share, so an address that reads as no network never gets more turns than one network does. Modelled on the
    visitors' turns at the ISA viewer (frontdoor.py Door._visitor_isa)."""

    def __init__(self):
        self.cond = threading.Condition()        # notified as a turn comes back
        self.sending = 0
        self.by_network: dict = {}               # network -> its answers sending, none kept at 0
        self.waiting = 0
        self.waiting_by_network: dict = {}       # network -> its answers waiting, none kept at 0

    def _free(self, network: "str | None") -> bool:
        return self.sending < AT_ONCE and self.by_network.get(network, 0) < PER_NETWORK

    def take(self, network: "str | None") -> bool:
        """Take a turn for an answer to ``network``, waiting up to WAIT_S when none is free -> whether it holds one,
        which give() hands back. It waits not at all, and says False, while WAITING answers wait already, or
        WAITING_PER_NETWORK of ``network``'s."""
        with self.cond:
            if not self._free(network):
                if self.waiting >= WAITING or self.waiting_by_network.get(network, 0) >= WAITING_PER_NETWORK:
                    return False
                self.waiting += 1
                _count(self.waiting_by_network, network, 1)
                try:
                    if not self.cond.wait_for(lambda: self._free(network), WAIT_S):
                        return False
                finally:
                    self.waiting -= 1
                    _count(self.waiting_by_network, network, -1)
            self.sending += 1
            _count(self.by_network, network, 1)
            return True

    def give(self, network: "str | None") -> None:
        with self.cond:
            self.sending -= 1
            _count(self.by_network, network, -1)
            self.cond.notify_all()


def _count(counts: dict, network: "str | None", step: int) -> None:
    """Add ``step`` to ``network``'s count in ``counts``, which keeps no count of 0; None counts as one network."""
    left = counts.get(network, 0) + step
    if left:
        counts[network] = left
    else:
        del counts[network]


class Check:
    """The check of one door's film folder ``folder``, which copies a passing film into ``copies``, and its thread. Each
    pass gives ``show`` the new Film when one passes, or None when the film goes off, and gives ``say`` a line when what
    it found changes. The thread runs a pass at start() and then ``period`` seconds after each pass ends (CHECK_EVERY_S
    unless given) until stop(). ``named`` says whether the operator named the folder (install.json's welcome_film): a
    folder they did not name that does not exist is an install with no film, which says nothing until something about
    the film has been said. The folder and its files must belong to ``uid``, the door's own user unless a test names
    another. ``door_floor`` is the door's own floor, where it has one: the folder whose disk it guards and the bytes it
    keeps free there (_floor)."""

    def __init__(self, folder: Path, copies: Path, show, say, period: "float | None" = None, named: bool = True,
                 uid: "int | None" = None, door_floor: "tuple[Path, int] | None" = None):
        self.folder, self.copies, self.show, self.say = Path(folder), Path(copies), show, say
        self.period = CHECK_EVERY_S if period is None else period
        self.named = named
        self.uid = os.getuid() if uid is None else uid
        self.door_floor = door_floor
        self.film: "Film | None" = None          # the film shown now
        self.look = None                         # what the last pass that reached a verdict found (_look), or None
        self.room: "int | None" = None           # the free bytes a pass that found too few waits for (_film_of)
        self.retry_at: "int | None" = None       # the pass at which a copy that ran out of room tries again
        self.off_passes = 0                      # the passes in a row that ended with no film
        self.said = None                         # the last line said, so each state is said once
        self.passes = 0                          # the passes run, under ``ran``, which a test may wait on
        self.ran = threading.Condition()
        self.one_pass = threading.Lock()         # the thread's pass and a test's never overlap
        self.stopping = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, name="door-film", daemon=True).start()

    def stop(self) -> None:
        self.stopping.set()

    def _run(self) -> None:
        # Nothing a pass meets ends this thread, so a change to the folder always shows at a later pass.
        while True:
            try:
                self.check()
            except Exception as exc:                     # noqa: BLE001 - see above
                self.say(f"the film: a check met {type(exc).__name__}, and the next one tries again")
            if self.stopping.wait(self.period):
                return

    def check(self) -> None:
        """One pass: the film the folder holds now is shown, or no film, and a change is said in one line. A pass that
        could not finish (a read that failed) shows no film either, and the next pass does all its work again, never
        taking the folder for unchanged. One that found no descriptor to be had (EMFILE, ENFILE), a state of the whole
        door that passes and says nothing of the folder, leaves the film as it was until the next pass, which does all
        its work again too. A film off for OFF_PASSES passes in a row loses its copies."""
        with self.one_pass:
            try:
                film = self._pass()
                if film is not self.film:
                    self.show(film)                      # the swap, by one assignment (show_film)
                    self.film = film
                    with contextlib.suppress(OSError):
                        self._remove_copies(keep=film)   # only now, so no answer reads a table that names them
                    self._say(f"on, {film.line()}")
            except Refused as exc:
                self._off(str(exc))
            except Exception as exc:                     # noqa: BLE001 - see the docstring
                self.look = None
                why = type(exc).__name__
                if isinstance(exc, OSError) and exc.strerror:
                    why += f": {exc.strerror}" + (f", {exc.filename}" if exc.filename is not None else "")
                if isinstance(exc, OSError) and exc.errno in (errno.EMFILE, errno.ENFILE):
                    self._say(f"the check could not finish ({why}), so the film stays as it was until the next one")
                else:
                    self._off(f"the check could not finish ({why})")
            finally:
                self.off_passes = 0 if self.film is not None else self.off_passes + 1
                if self.off_passes >= OFF_PASSES:
                    with contextlib.suppress(OSError):
                        self._remove_copies(keep=None)
                with self.ran:
                    self.passes += 1
                    self.ran.notify_all()

    def _off(self, why: str) -> None:
        """No film from now on. Its copies stay for OFF_PASSES passes (check), so a film that comes back on soon, such
        as a delivery seen half done or a mode set back, is not copied again."""
        was, self.film = self.film, None
        if was is not None:
            self.show(None)
        self._say(f"off: {why}")

    def _say(self, line: str) -> None:
        if line != self.said:
            self.said = line
            self.say(f"the film: {line}")

    def _pass(self) -> "Film | None":
        """The film the folder holds; or the film shown now, when the folder is as the last verdict found it, the
        copies are all there, and no copy that waits for room may try again yet (_room_now). Refused for a
        folder that holds no film, or that is the copies' folder, lies inside it or holds it; any other exception for a
        pass that could not finish."""
        if not _apart(self.folder, self.copies):
            self.look = None                             # so the first pass after they are apart does all its work
            raise Refused(f"{self.folder} must not be the door's copies folder {self.copies}, lie inside it or hold it")
        try:
            folder = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError as exc:
            if exc.errno in (errno.EMFILE, errno.ENFILE):
                raise                                    # nothing about the folder: check() leaves the film as it was
            look = ("unopened", exc.errno)
            if look == self.look:
                return self.film
            self.look = look
            if exc.errno == errno.ENOENT and not self.named and self.said is None:
                return None                              # an install with no film, which says nothing of it
            raise Refused(f"{self.folder} cannot be opened as a folder ({exc.strerror})") from None
        try:
            look = _look(folder)
            if look == self.look and self._copies_whole() and not self._room_now():
                return self.film                         # while a copy waits for room, a pass does no more
            self.look = look                             # a verdict below keeps it; check() drops it on an error
            return self._film_of(folder, look)
        finally:
            os.close(folder)

    def _room_now(self) -> bool:
        """Whether a copy that waits for room may try again now: a copy that ran out of room has waited its
        ROOM_RETRY_PASSES passes (``retry_at``), or the disk now has the room a pass that found too little asked for
        (``room``)."""
        if self.retry_at is not None:
            return self.passes >= self.retry_at
        return self.room is not None and free_bytes(self.copies) >= self.room

    def _floor(self, copies: int) -> int:
        """The bytes a copy leaves free on the disk of the open ``copies`` folder: FREE_FLOOR, or the door's own floor
        (``door_floor``) where that is higher and guards the same disk, as it does for copies in the door's state
        folder, beside the registry whose disk the sign-up floor guards. A disk that cannot be told apart counts as
        the same one."""
        if self.door_floor is None:
            return FREE_FLOOR
        where, floor = self.door_floor
        try:
            same = os.stat(where).st_dev == os.fstat(copies).st_dev
        except OSError:
            same = True
        return max(FREE_FLOOR, floor) if same else FREE_FLOOR

    def _film_of(self, folder: int, look: tuple) -> Film:
        """The film the open ``folder`` holds, each of its files copied into the door's own folder, in the condition's
        order (its design point 4), or Refused naming the check that failed. Before it writes a byte it asks the
        copies' disk for the bytes it must copy and the floor besides (_floor). Short of them, it writes nothing and
        the film stays off until a later pass finds them (``room``, _pass). A copy that runs out of room all the same
        (a quota, another writer) tries again ROOM_RETRY_PASSES passes later, whatever the disk says (``retry_at``)."""
        self.room = self.retry_at = None
        (_dev, _ino, mode, uid), files = look
        if not stat.S_ISDIR(mode) or uid != self.uid or mode & 0o022:
            raise Refused(f"{self.folder} must be a folder of the door's user that group and others cannot write")
        names: dict = {}                         # (film, kind) -> its file's name
        listed: dict = {}                        # name -> its size in the listing, which the room is counted by
        for name, _mode, _uid, _ino, size, *_ in files:
            m = NAME.fullmatch(name)
            film, kind = m.group(1), m.group(3)
            if (film, kind) in names:
                raise Refused(f"{self.folder} holds two {kind} files, {names[film, kind]} and {name}")
            names[film, kind], listed[name] = name, size
        # each film the folder holds a file of must be whole; a folder that holds none is told what the tutorial needs
        held = [film for film in FILMS if any((film, kind) in names for kind in KINDS)] or ["welcome"]
        for film in held:
            missing = [kind for kind in KINDS if (film, kind) not in names]
            if missing:
                raise Refused(f"{self.folder} holds no {' and no '.join(missing)} file named {film}.<16 hex>.<kind>")
        order = [names[film, kind] for film in held for kind in KINDS]
        copies = _own_folder(self.copies)
        try:
            # the most each file not copied yet may write: a bigger one is refused as it is copied, and so is one whose
            # size is not its listed size by then (_copied), so a copy writes no byte that was not counted here
            need = sum(min(size, MAX_BYTES) for name, size in listed.items() if not _is_copy(copies, name, size))
            free, floor = free_bytes(copies), self._floor(copies)
            if need and free < need + floor:
                self.room = need + floor
                raise Refused(f"{self.copies} is {_mib(need + floor - free)} MiB short of room: the film's copies need "
                              f"{_mib(need)} MiB, and {floor >> 30} GiB stays free besides")
            try:
                sizes = {name: self._copied(folder, copies, name, listed[name]) for name in order}
                os.fsync(copies)                         # the renames last, as the copies' bytes do
            except OSError as exc:
                if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                    raise
                self.retry_at = self.passes + ROOM_RETRY_PASSES
                # the same words at every try that fails the same way, so the log says it once
                raise Refused(f"{self.copies} ran out of room for the film's copies ({exc.strerror}), so the check "
                              f"tries again {ROOM_RETRY_PASSES} passes later") from None
        finally:
            os.close(copies)
        return Film(self.copies, sizes)

    def _copied(self, folder: int, copies: int, name: str, size: int) -> int:
        """Copy the delivered file ``name``, ``size`` bytes when the folder was listed, into the door's own folder,
        hashing it as it is read -> its size; or Refused when it is no regular file of ``uid``'s, is writable by group
        or others, holds more than MAX_BYTES, is not ``size`` bytes when opened or changed while it was read, or does
        not hash to its name. It reads no more than ``size`` bytes, which the room was counted by (_film_of), so a file
        that grew after the listing never takes the room kept free. A copy already there under that name is kept, and
        the delivered file is hashed all the same. Opened without following a link and without waiting, so a FIFO named
        like a film's file cannot hang the check. The copy is written by rsi_core.io's atomic_open, under a temporary
        name that is flushed, made mode 400 and renamed to ``name`` only when the block ends with no refusal, and is
        removed when it does not; _film_of syncs the folder once, after every film's files."""
        from rsi_core.io import atomic_open
        try:
            src = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=folder)
        except OSError as exc:
            # A link, a socket or a device with nothing behind it, no leave to read it, or gone since the listing: the
            # file itself is wrong until the folder changes. Any other error (EMFILE, ENOMEM, EIO) is a pass that
            # could not finish, which the next pass tries again, and one short of descriptors leaves the film as it
            # was meanwhile (check).
            if exc.errno not in (errno.ELOOP, errno.ENXIO, errno.ENODEV, errno.EACCES, errno.EPERM, errno.ENOENT):
                raise
            raise Refused(f"{name} cannot be opened as a file ({exc.strerror})") from None
        try:
            before = os.fstat(src)
            if not stat.S_ISREG(before.st_mode) or before.st_uid != self.uid or before.st_mode & 0o022:
                raise Refused(f"{name} must be a regular file of the door's user that group and others cannot write")
            if before.st_size > MAX_BYTES:
                raise Refused(f"{name} holds more than {MAX_BYTES >> 20} MiB")
            if before.st_size != size:
                raise Refused(f"{name} changed while it was read")
            kept = _is_copy(copies, name, size)
            with (contextlib.nullcontext() if kept else atomic_open(name, mode=0o400, dir_fd=copies)) as out:
                digest, read = hashlib.sha256(), 0
                while read < size:
                    piece = os.read(src, min(PIECE, size - read))
                    if not piece:
                        break
                    digest.update(piece)
                    read += len(piece)
                    if out is not None:
                        _write_all(out.fileno(), piece)     # by its descriptor, so no byte waits in a buffer
                # a file cut short ends the reads early, and one that grew has another size in its stamp
                if read != size or _stamp(os.fstat(src)) != _stamp(before):
                    raise Refused(f"{name} changed while it was read")
                if not digest.hexdigest().startswith(NAME.fullmatch(name).group(2)):
                    raise Refused(f"{name} does not hash to its name")
            return size
        finally:
            os.close(src)

    def _copies_whole(self) -> bool:
        """Whether every copy of the film shown is still in the door's folder at its size (none shown: True)."""
        if self.film is None:
            return True
        try:
            return all(os.stat(self.film.copies / name, follow_symlinks=False).st_size == size
                       for name, size in self.film.files.items())
        except OSError:
            return False

    def _remove_copies(self, keep: "Film | None") -> None:
        """Remove what the door's folder holds besides ``keep``'s copies, all of it for None: an older film's, a
        temporary file a pass left (a crash), and the copies of a film off for OFF_PASSES passes. An answer that holds
        a removed copy open still reads it whole, so no removal cuts an answer short. Nothing goes while the film's
        folder is the copies' folder, lies inside it or holds it, whatever a pass found."""
        if not _apart(self.folder, self.copies):
            return
        fd = os.open(self.copies, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            for name in os.listdir(fd):
                if keep is None or name not in keep.files:
                    with contextlib.suppress(OSError):
                        os.unlink(name, dir_fd=fd)
        finally:
            os.close(fd)


def free_bytes(folder) -> int:
    """The bytes this user may still write on the disk that holds ``folder``, a path or an open folder (statvfs)."""
    st = os.statvfs(folder)
    return st.f_bavail * st.f_frsize


def _mib(n: int) -> int:
    """``n`` bytes in MiB, rounded up, so a line never calls a shortfall 0 MiB."""
    return -(-n >> 20)


def _apart(folder: Path, copies: Path) -> bool:
    """Whether the film's ``folder`` and the door's ``copies`` folder are two folders, neither inside the other, by
    their real paths and by the device and inode of each and of every folder above each, which a second path to one
    of them, such as a bind mount, cannot hide. A folder that does not exist yet is compared by its real path alone."""
    one, other = Path(os.path.realpath(folder)), Path(os.path.realpath(copies))
    if one.is_relative_to(other) or other.is_relative_to(one):
        return False
    above_one, above_other = _identities(one), _identities(other)     # each folder's own first
    return ((above_one[0] is None or above_one[0] not in above_other)
            and (above_other[0] is None or above_other[0] not in above_one))


def _identities(path: Path) -> list:
    """The device and inode of ``path`` and of each folder above it, in that order, None for one that cannot be read."""
    out = []
    for each in (path, *path.parents):
        try:
            st = os.stat(each)
        except OSError:
            out.append(None)
            continue
        out.append((st.st_dev, st.st_ino))
    return out


def _look(folder: int) -> tuple:
    """What a pass compares with the last one: the open folder's identity, mode and owner, and each fully matching
    name's mode, owner, inode, size and times, read without following a link. The ctime is among them, which no writer
    can set back, so a file rewritten in place with its mtime put back is seen, and so is a change of mode or owner."""
    st = os.fstat(folder)
    files = []
    for name in sorted(n for n in os.listdir(folder) if NAME.fullmatch(n)):
        try:
            s = os.stat(name, dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:
            continue                                     # gone since the listing: the next pass sees the folder anew
        files.append((name, s.st_mode, s.st_uid, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return (st.st_dev, st.st_ino, st.st_mode, st.st_uid), tuple(files)


def _stamp(st: os.stat_result) -> tuple:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_mode, st.st_uid


def _own_folder(path: Path) -> int:
    """``path`` opened as a folder of this user's that nobody else may enter (made mode 700, or tightened to it), or an
    OSError that names it. Its parent, the door's state folder, is made too (mode 700) where it is missing, as on an
    owner-only install, which keeps no people."""
    for folder in (path.parent, path):
        with contextlib.suppress(FileExistsError):
            os.mkdir(folder, 0o700)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if st.st_uid != os.getuid():
            raise OSError(errno.EPERM, "the film's copies folder is not the door's user's", str(path))
        if stat.S_IMODE(st.st_mode) != 0o700:
            os.fchmod(fd, 0o700)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _is_copy(copies: int, name: str, size: int) -> bool:
    """Whether the door's folder holds a copy of ``name`` already: a regular file of this user's, mode 400, of ``size``
    bytes, which a pass wrote only after its bytes hashed to the name."""
    try:
        st = os.stat(name, dir_fd=copies, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return (stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o400
            and st.st_size == size)


def _write_all(fd: int, data: bytes) -> None:
    """Write all of ``data`` to the descriptor ``fd``, past any short write."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]
