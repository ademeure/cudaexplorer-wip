"""On-disk person homes, locks, activity clocks, retention, erasure, and owner workspace operations."""
from __future__ import annotations

import concurrent.futures
import contextlib
import errno
import fcntl
import hashlib
import http.client
import io
import json
import math
import os
import re
import socket
import stat
import sys
import time
from pathlib import Path

from .. import box_level
from . import activity_log, admission, likely, person_budget, person_usage


def _people():
    from . import people
    return people


_FREE_REPLY_MAX = 1 << 22
_FREE_COUNT_MAX = 1 << 53
_FREE_HOP_MAX = _FREE_REPLY_MAX + (1 << 20)
_FREE_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_GUEST_RE = re.compile(r"human:guest-([A-Za-z0-9_-]{1,64})\Z")
#: what the owner's workspaces listing shows of a person's restart warm-up note (inline_sass_warm.note): when, how it
#: ended, and which of its fixed steps ran, failed or took how long, never the kernel's name or a reason in words
WARM_KEYS = ("t", "outcome", "steps", "failed", "step", "s")


def guest_id(actor):
    match = _GUEST_RE.fullmatch(str(actor or ""))
    return match.group(1) if match else None


def _install_record(data_dir):
    """A person's starting-install record (starting_kernels.read_record), or None when there is none or it cannot
    be read: read as the front reads any file a serve writes, opening nothing but a regular file and following no
    link."""
    from .. import starting_kernels
    from ..nofollow import read_regular
    try:
        record = json.loads(read_regular(starting_kernels._record_path(data_dir), max_bytes=1 << 16))
    except (OSError, ValueError, RecursionError):  # nested deeper than the parser goes, within 64 KiB: no record
        return None
    return record if isinstance(record, dict) else None


def _read_capped(response, cap):
    """``response``'s body as one bytearray, read a buffer at a time: ValueError once it passes ``cap`` bytes. The
    hop's deadline is the socket's (_FreeHop). read(cap) trusted the reply's framing: a chunk size of -1 read on to the
    end of the connection, past any cap, and one past 64 bits raised OverflowError. Each part goes
    into the one buffer as it comes, as a list of the parts held about 57 bytes for each byte of a reply that came 2
    bytes at a time. It asks for no more than one byte past the cap, where a buffer at a time read up
    to 64 KiB past it."""
    body = bytearray()
    while part := response.read1(min(1 << 16, cap + 1 - len(body))):
        if len(body) + len(part) > cap:
            raise ValueError(f"the reply is over {cap} bytes")
        body += part
    return body


class _FreeHop(io.RawIOBase):
    """The owner's free's connection to one person's serve, in the place of the socket http.client would open: every
    connect, send and receive ends by the hop's one deadline ``until`` (time.monotonic()), and the receives end past
    ``cap`` bytes in all, framing, trailers and 100 Continue lines included. A socket timeout bounds a
    single receive, and http.client reads a line, the trailer lines and the 100 Continue answers with as many
    receives as they take, so a serve that sent those without end, or a line a byte at a time, kept one http.client
    call, and the owner's free, going for good. Each socket call here waits only for what is left before the
    deadline, http.client's buffered reader refilling through readinto too, so a hop needs no thread to end it."""

    def __init__(self, port, cap, until):
        super().__init__()
        self.cap, self.until, self.received = cap, until, 0
        # an address, so nothing is looked up, and the connect too waits only for what is left
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=self._left())

    def _left(self):
        left = self.until - _people().time.monotonic()
        if left <= 0:
            raise TimeoutError("the serve did not answer in time")
        return left

    def sendall(self, data):
        self.sock.settimeout(self._left())
        self.sock.sendall(data)

    def makefile(self, mode):
        return io.BufferedReader(self)

    def readable(self):
        return True

    def readinto(self, buffer):
        self.sock.settimeout(self._left())
        got = self.sock.recv_into(buffer)
        self.received += got
        if self.received > self.cap:
            raise ValueError(f"the serve sent over {self.cap} bytes")
        return got

    def close(self):
        """Nothing: http.client closes its connection before it reads a reply that ends with it, and the reply's
        buffered reader closes this once read. The front ends the hop with end()."""

    def end(self):
        self.sock.close()


def _a_count(value):
    """Whether ``value`` is a count the owner's free may add up: a whole number from 0 to _FREE_COUNT_MAX, and no
    bool, float, NaN or infinity."""
    return type(value) is int and 0 <= value <= _FREE_COUNT_MAX


def _free_answer(doc):
    """Of a serve's free answer ``doc``, the fields the owner's free adds up (usage.add_free), as space.free_old
    answers them: freed_bytes, would_free_bytes and kept_bytes each a count, and parts, counts, kinds and kept each a
    mapping of names to counts, and ``stopped`` (a release stopped the free) and ``free_running`` (a real free runs
    beside a dry run) when true. None when one present is not of its kind, and nothing else of the serve's is passed
    on."""
    got = {}
    for key in ("stopped", "free_running"):
        if key in doc and not isinstance(doc[key], bool):
            return None
        if doc.get(key) is True:
            got[key] = True
    for key in ("freed_bytes", "would_free_bytes", "kept_bytes", "parts", "counts", "kinds", "kept"):
        if key not in doc:
            continue
        value = doc[key]
        if not (_a_count(value) if key.endswith("_bytes") else
                isinstance(value, dict) and all(_a_count(count) for count in value.values())):
            return None
        got[key] = value
    return got


def _read_tally(path):
    """The tally a front before this one wrote, or None. The file sits in the people's directory, so it is read as
    the front reads any file there, a regular one of at most 64 KiB and never through a link, and only its counts
    and times by known kind, as numbers, are kept (_clean_tally): nothing else in it reaches the owner or the
    release's log."""
    from ..nofollow import read_regular
    try:
        return _clean_tally(json.loads(read_regular(path, max_bytes=1 << 16)))
    except (OSError, ValueError, RecursionError):
        return None


def _clean_tally(doc):
    """A tally's known counts and times (admission.Tally.report), each a finite number, by known kind; or None."""
    if not isinstance(doc, dict):
        return None
    p = _people()
    tally_bound = p.TALLY_BOUND
    req_codes = p.REQUEST_REFUSAL_CODES

    def number(value):
        # a count or seconds a front wrote: a bound, not math.isfinite, which raised on 10**400
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and -tally_bound < value < tally_bound
        return value if ok else None

    def by_name(value, names):
        value = value if isinstance(value, dict) else {}
        return {name: value[name] for name in names if number(value.get(name)) is not None}
    return {**{key: number(doc.get(key)) for key in ("since", "until", "shown", "mark_p50", "mark_max")},
            **{key: by_name(doc.get(key), admission.KINDS)
               for key in ("lets", "waited", "refused", "wait_p50_s", "wait_p95_s")},
            # a front from before requests_refused counted these codes under refused, so the first restart after it
            # reads them from there too
            "requests_refused": {**by_name(doc.get("refused"), req_codes),
                                 **by_name(doc.get("requests_refused"), req_codes)}}


def pressed(front):
    """Whether the people's memory is pressed: over their mark, or an action waited short of memory, within the last
    box_level.FALL_AFTER_S (PersonalFront._tell_level notes it each second; a front that never did is not), or a heavy
    compiler was stopped for room within the last people.HEAVY_PRESSED_HOLD_S."""
    p = _people()
    now = p.time.monotonic()
    return (now - getattr(front, "_pressed_at", float("-inf")) < box_level.FALL_AFTER_S
            or now - getattr(front, "_heavy_stopped_at", float("-inf")) < p.HEAVY_PRESSED_HOLD_S)


def person_dir_ok(name):
    return isinstance(name, str) and guest_id("human:guest-" + name) is not None


def policy_refusal(policy):
    if policy == "personal" and os.environ.get("MODAL_IS_REMOTE") == "1":
        return "personal retention requires persistent self-hosted storage; hosted personal is unsupported"
    return None


def person_agents(key):
    """The agents the person ``key`` owns, each with only the owner principal.person_of reads, for
    that person's serve alone (its start config, personal_backend.confine_person), so no person's
    process learns another person's agents or any field of their records."""
    from .principal import _actor_tokens, agent_owner
    return {aid: {"owner": rec["owner"]} for aid, rec in _actor_tokens().items()
            if guest_id(agent_owner(rec)) == key}


def public_links() -> dict:
    """The two links every page shows, for a person's serve, which gets neither variable through its
    environment: the repo link in the checked form the About box shows
    (build_info.repo_url), and the ISA viewer's URL (status.isa_viewer_url) only when it names no
    user, password, query or fragment, any of which may carry a credential. The serve sets each
    from its start config (personal_backend._bootstrap)."""
    from urllib.parse import urlsplit
    from .. import build_info
    from .status import isa_viewer_url
    links = {"KSCOPE_REPO_URL": build_info.repo_url()}
    viewer = isa_viewer_url()
    if viewer:
        u = urlsplit(viewer)
        if not ("@" in u.netloc or u.query or u.fragment):
            links["KSCOPE_ISA_VIEWER_URL"] = viewer
    return {name: value for name, value in links.items() if value}


def person_actor(headers, boot_key):
    """The principal a person's serve acts for: the one its front names in PERSON_ACTOR_HEADER,
    trusted only when the request also carries this serve's boot key, which the front sends with
    every request it hands over; "unknown" otherwise. The front sends it as a JSON string, so every
    name the token registry holds crosses exactly as it is, and a serve takes only a named human or
    agent, never the loopback human or an anonymous one. The key is compared as bytes, because
    compare_digest refuses a str that is not ASCII, as a header can be."""
    import hmac
    p = _people()
    sent = headers.get(p.BOOT_HEADER, "").encode("utf-8", "replace")
    if not boot_key or not hmac.compare_digest(sent, boot_key.encode()):
        return "unknown"
    try:
        actor = json.loads(headers.get(p.PERSON_ACTOR_HEADER))
    except (TypeError, ValueError):
        return "unknown"
    named = isinstance(actor, str) and actor.startswith(("human:", "agent:")) and len(actor) > len("agent:")
    return actor if named and actor not in ("human:local", "human:public", "human:session") else "unknown"


def check_people_policy(policy, directory):
    p = _people()
    if policy == "personal":
        from .. import toolbox
        from .landlock_probe import personal_refusal
        refusal = personal_refusal(toolbox.landlock_abi())
        if refusal is not None:
            raise ValueError(refusal)
        if os.path.realpath(directory) != os.path.abspath(directory):
            raise ValueError('personal_home_symlink: the people directory cannot be a symbolic link')
    elif personal_data_present(directory):
        raise ValueError("personal_workspaces_present: use retention personal or remove the workspaces first")
    else:
        import shutil
        shutil.rmtree(os.path.join(directory, p.REMOVED_DIR), ignore_errors=True)   # notes mean nothing outside personal
        with contextlib.suppress(FileNotFoundError):
            os.unlink(os.path.join(directory, person_budget.BUDGET_FILE))      # nor do the budget's times and keys
        with contextlib.suppress(FileNotFoundError):
            os.unlink(os.path.join(directory, person_usage.USAGE_FILE))        # nor does the access log
        try:
            names = os.listdir(directory)
        except FileNotFoundError:                           # a fresh serve has no people directory yet
            names = []
        for name in names:
            if activity_log.OWN_FILE_RE.fullmatch(name):    # nor the owner's activity log, no front left to age it
                with contextlib.suppress(FileNotFoundError, IsADirectoryError):
                    os.unlink(os.path.join(directory, name))
        shutil.rmtree(os.path.join(directory, p.STARTING_DIR), ignore_errors=True)      # nor does the starting bake


def personal_data_present(directory):
    """Whether a people directory holds a person's bytes or an erasure only a personal front finishes.

    Only an empty `.trash` or `.remote-sessions` directory, an empty lifetime lock, the `.removed` notes, the
    front's tally (TALLY_FILE), its hourly budget (person_budget.BUDGET_FILE), its access log
    (person_usage.USAGE_FILE), the owner's activity log's files (activity_log.OWN_FILE_RE), its empty clock floors
    (CLOCKS_FILE, and PERSON_FLOOR's for each person) and front
    lock (FRONT_LOCK), its `.kbox-client-key` (private_remote.front_secret), and the starting kernels' bake
    (STARTING_DIR) hold nothing, so anything else
    counts, a home parked in `.trash` after a failed erase included. The installer runs standalone from install.sh
    and cannot import this, so selfhost/installer.py restates it as personal_workspaces_present, and
    studio/cloud/tests/test_personal_policy_cleanup.py holds both to the same answers.
    """
    p = _people()
    try:
        names = os.listdir(directory)
    except FileNotFoundError:
        return False
    for name in names:
        path = os.path.join(directory, name)
        try:
            st = os.lstat(path)
            if name in ('.trash', '.remote-sessions') and stat.S_ISDIR(st.st_mode) and not os.listdir(path):
                continue
            if re.fullmatch(r'\.lifetime-[0-9a-f]{24}\.lock', name) and stat.S_ISREG(st.st_mode) and not st.st_size:
                continue
            if name == p.REMOVED_DIR and stat.S_ISDIR(st.st_mode):
                continue    # removal notes say only why a workspace went (PersonalFront._note_removed)
            if name == p.TALLY_FILE and stat.S_ISREG(st.st_mode):
                continue    # the front's counts and times, no person's (PersonalFront._write_tally)
            if name == person_budget.BUDGET_FILE and stat.S_ISREG(st.st_mode):
                continue    # keys and an hour's times, which the switch away from personal removes (check_people_policy)
            if name == person_usage.USAGE_FILE and stat.S_ISREG(st.st_mode):
                continue    # keys and their totals, which that switch removes too
            if activity_log.OWN_FILE_RE.fullmatch(name) and stat.S_ISREG(st.st_mode):
                continue    # the owner's activity log, a day of operations or the ones under way, naming nobody
            if name in (p.CLOCKS_FILE, p.FRONT_LOCK) and stat.S_ISREG(st.st_mode) and not st.st_size:
                continue    # a failed clock write's use, and the front's hold on the directory, no person's
            if re.fullmatch(r'\.clock-floor-[A-Za-z0-9_-]{1,64}', name) and stat.S_ISREG(st.st_mode) and not st.st_size:
                continue    # when a person's use whose clock write failed was (PERSON_FLOOR), no bytes of theirs
            if name == '.kbox-client-key' and stat.S_ISREG(st.st_mode):
                continue    # the front's key for people's KernelBox client ids, no person's bytes
            if name == p.STARTING_DIR and stat.S_ISDIR(st.st_mode):
                continue    # the release's build of the starting kernels, which the switch away from personal removes
        except FileNotFoundError:
            pass  # Only a home being parked into .trash vanishes mid-scan, so count it as present.
        return True
    return False


def _person_keys(directory):
    """Every person id with a home in ``directory`` or parked in its ``.trash``."""
    names = set(os.listdir(directory))
    trash = Path(directory, '.trash')
    if trash.is_dir() and not trash.is_symlink():
        names.update(os.listdir(trash))
    return sorted(name for name in names if person_dir_ok(name))


def _busy_homes(directory):
    """The people whose homes a process from before this front still holds (their lifetime lock), as their keys. A new
    front asks once it holds its own lock and has ended the cgroups of fronts that are gone (PersonalFront.__init__),
    and each person named waits alone: their serve's start and an erase of their workspace are refused
    personal_processes_alive until the process ends (_home_lock), while everyone else's work goes on."""
    if not os.path.isdir(directory):
        return []
    return [key for key in _person_keys(directory) if not _home_quiet(os.path.join(directory, key))]


def _home_quiet(home) -> bool:
    """Whether no process holds ``home``'s lifetime lock. A dead native guard may keep an anchor past its front's exit,
    so a held lock first sweeps the home's failed guards only, leaving live ones alone, and is tried once more."""
    p = _people()
    try:
        with _home_exclusive(home):
            return True
    except p.Unavailable:
        from .worker_pool import _sweep_ptx_groups
        _sweep_ptx_groups(_own_work(os.path.join(home, 'work')), failed_only=True, capped=True)
    try:
        with _home_exclusive(home):
            return True
    except p.Unavailable:
        return False


def _own_work(work):
    """A home's work directory for the front's PTX sweep, or None when the person put a link there.

    The sweep signals the live compiles it finds, so through a link to another person's work
    it would end theirs. Removal still waits on the home's lifetime lock for the person's own."""
    return None if os.path.islink(work) else work


def _home_lock_path(home):
    name = hashlib.sha256(os.fsencode(os.path.abspath(home))).hexdigest()[:24]
    return os.path.join(os.path.dirname(home), '.lifetime-' + name + '.lock')


def _home_lock(home):
    """A fixed parent-side flock outlives home renames and process supervisors."""
    fd = None
    try:
        path = _home_lock_path(home)
        # The person's serve holds this file open, and a descriptor is enough to change a file's
        # mode. So the front gives the file its owner's bits back before each open, and opens it
        # for reading only, which is all a flock needs.
        with contextlib.suppress(FileNotFoundError):
            os.chmod(path, 0o600, follow_symlinks=False)
        fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError('the lifetime lock is not a regular file')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except OSError as exc:
        if fd is not None:
            os.close(fd)
        raise _people().Unavailable('personal_processes_alive',
                                    'the workspace process lifetime cannot yet be retired') from exc


@contextlib.contextmanager
def _home_exclusive(home):
    fd = _people()._home_lock(home)
    try:
        yield
    finally:
        os.close(fd)


def _own_home(home):
    """Give the front's owner bits back on a person's home, which the person can chmod. The home is
    under people_dir, which only the front writes, so it is never a link; lstat checks that anyway."""
    st = os.lstat(home)
    if stat.S_ISDIR(st.st_mode) and st.st_mode & 0o700 != 0o700:
        os.chmod(home, stat.S_IMODE(st.st_mode) | 0o700)


def _restart_clock(home, key, why, *, kernel=None, seen=None, usage=None):
    """Now, written over an activity record the person broke, after repairing what they can break: the
    home's owner bits, and a record that is a FIFO or a link. A record that is a folder is erased on the
    front's pool (_repair_record), never here under the front's lock; one that turned into a folder since
    the load looked is left, and the write fails. A clock that still cannot be written (a full disk, EIO,
    that folder) restarts in memory only, so that never deletes a live person's data."""
    p = _people()
    now = p.time.time()
    path = os.path.join(home, p.ACTIVITY_FILE)
    try:
        _own_home(home)
        with contextlib.suppress(FileNotFoundError):
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode) and not stat.S_ISDIR(st.st_mode):
                os.unlink(path)
        p._write_clock(home, now, kernel, seen, usage)
        print(f"[people] {key}'s activity record was unreadable ({type(why).__name__}); its clock restarts now",
              file=sys.stderr, flush=True)
    except OSError as exc:
        print(f"[people] {key}'s activity record was unreadable ({type(why).__name__}) and could not be "
              f"rewritten ({exc}); its clock restarts now in memory only", file=sys.stderr, flush=True)
    return now


def _repair_record(entry, why):
    """The front's pool job for a person whose activity record is a folder (backend): erase it and write their clock
    again, under ``entry.mu``, so no write of their clock and no removal of their home runs meanwhile. Their own
    requests wait for it, and nobody else's do. The clock written is the later of now and the one in memory, with
    what the entry knows (_keep_clock), so it never puts back an earlier use than one written before it. Nothing is
    done once a removal took the home or a write already put a file back, or while a process of the person's holds
    their home (_home_exclusive): it could keep adding to the folder, and the next load with none repairs it."""
    p = _people()
    with entry.mu:
        record = os.path.join(entry.home, p.ACTIVITY_FILE)
        if entry.failure is not None or os.path.islink(record) or not os.path.isdir(record):
            return
        try:
            with _home_exclusive(entry.home):
                _own_home(entry.home)
                from .. import items
                items.erase_tree(record)            # never follows a link, and unlocks what the person locked
        except p.Unavailable:
            print(f"[people] {entry.key}'s activity record is a folder, and a process of theirs holds their home, so "
                  "it is left until a load finds none; its clock restarts now in memory only", file=sys.stderr,
                  flush=True)
            return
        except (OSError, RuntimeError) as exc:      # items.ItemError is a RuntimeError
            print(f"[people] {entry.key}'s activity record was unreadable ({type(why).__name__}) and could not be "
                  f"erased ({exc}); its clock restarts now in memory only", file=sys.stderr, flush=True)
            return
        entry.last = max(entry.last or 0, _people().time.time())
        if _keep_clock(entry, entry.last, entry.kernel):
            print(f"[people] {entry.key}'s activity record was unreadable ({type(why).__name__}); its clock restarts "
                  "now", file=sys.stderr, flush=True)


def _write_clock(home, last, kernel, seen=None, usage=None):
    """Record every reset atomically so a process restart reads the admitted activity. The door's
    tags with their last sightings and the last usage a backend reported ride along (likely.py),
    so a restarted front knows a stopped serve's size without starting it; both go with the home."""
    from rsi_core.io import atomic_write_json
    p = _people()
    doc = {"schema": p.ACTIVITY_SCHEMA, "last": last, "kernel": kernel}
    if seen:
        doc["seen"] = seen
    if usage is not None:
        doc["usage"] = usage
    atomic_write_json(os.path.join(home, p.ACTIVITY_FILE), doc, mode=0o600, fsync=False, fsync_dir=False)


def _keep_clock(entry, last, kernel):
    """_write_clock of ``entry``'s clock at ``last`` for a caller that goes on without it: a person's request, a
    serve's stop, or the lifetime loop's retry. A clock that cannot be written (a full disk, EIO) stays in memory,
    marked for that retry (``clock_unwritten``), so a full disk neither drops every person's every request nor keeps
    an idle serve from being stopped, and a clock floor says so (_clock_failed). A write that puts a clock no earlier
    than the person's own floor on disk removes that floor. The caller holds ``entry.mu``. -> whether it was
    written."""
    try:
        _people()._write_clock(entry.home, last, kernel, entry.seen, entry.usage)
    except OSError as exc:
        _clock_failed(entry, last)
        _note_unwritten_clocks((entry.key, exc))
        return False
    entry.clock_unwritten = entry.on_box_floor = False
    if entry.own_floor and last >= entry.own_floor:     # the disk holds a use as late as the floor's
        _drop_own_floor(entry)
    return True


def _clock_failed(entry, last):
    """Mark ``entry``'s clock unwritten and set its person's own clock floor to ``last``, the use that is not on disk,
    so a front that restarts before the lifetime loop writes the clock again puts the clock it reads off to that use.
    When their floor cannot be made (no inode left, or no file descriptor) the box's (CLOCKS_FILE) goes forward to
    ``last`` instead, which puts every clock off, and never back, so the loop's retries of that one use leave it there
   . A request goes on to its serve only after this returns (admit), so a crash before a floor is set
    loses no use of the workspace. On a read-only filesystem no floor can be set: docs/design/PERSONAL_RETENTION.md
    section 4. The caller holds ``entry.mu``, as every write of this person's clock and floor does."""
    p = _people()
    entry.clock_unwritten = True
    floor = max(entry.own_floor, last)
    try:
        _set_floor(_own_floor_path(entry.home, entry.key), floor)
        entry.own_floor = floor
        return
    except OSError:
        pass
    with p._clock_floor_mu:                             # the loop's look at the clocks sees this, or sets after it
        entry.on_box_floor = True
        with contextlib.suppress(OSError):
            _raise_floor(os.path.join(os.path.dirname(entry.home), p.CLOCKS_FILE), last)


def _raise_floor(path, at):
    """Move the clock floor at ``path`` forward to ``at``, never back. One that is there moves by its times alone,
    which opens nothing, so neither a full disk nor a front out of file descriptors keeps the failure off
    it; a missing one is made (_set_floor). Raises OSError."""
    try:
        if os.lstat(path).st_mtime >= at:
            return
    except FileNotFoundError:
        _set_floor(path, at)
        return
    os.utime(path, (at, at), follow_symlinks=False)


def _own_floor_path(home, key):
    return os.path.join(os.path.dirname(home), _people().PERSON_FLOOR + key)


def _own_floor(home, key, now):
    """The own clock floor (_clock_failed) of the person ``key`` whose home is ``home``, as a front loads them: its
    time, no later than ``now``, or 0 for none. One that cannot be read, or is not a file, is ``now``, as a write may
    have failed."""
    try:
        st = os.lstat(_own_floor_path(home, key))
    except FileNotFoundError:
        return 0
    except OSError:
        return now
    return max(0, min(st.st_mtime, now)) if stat.S_ISREG(st.st_mode) else now


def _drop_own_floor(entry):
    """Remove ``entry``'s own clock floor, once its use is on disk or its workspace is gone. One that cannot be
    removed now stays, which only keeps the workspace longer, and the next write that goes tries again."""
    try:
        os.unlink(_own_floor_path(entry.home, entry.key))
    except FileNotFoundError:
        pass
    except OSError:
        return
    entry.own_floor = 0


def _set_floor(path, at):
    """Give the clock floor at ``path`` the time ``at`` (None: 0), making the empty file when it is missing, which
    needs an inode. Raises OSError."""
    with contextlib.suppress(FileExistsError):
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600))
    os.utime(path, (at or 0, at or 0), follow_symlinks=False)


def _missing(path):
    """Whether nothing is at ``path``: only ENOENT says so, and a look that fails otherwise (EIO) says nothing."""
    try:
        os.lstat(path)
    except OSError as exc:
        return exc.errno == errno.ENOENT
    return False


def _clock_floor(people_dir, started, from_main=False):
    """The time before which no activity clock that a front started at ``started`` reads from disk runs
    (_expires_at), or None: the box's clock floor's time (CLOCKS_FILE), no later than ``started``, and None while it
    is 0. It is the latest use whose clock write failed with no own floor for its person and was not written again,
    or the start of the first front that found the floor missing, so restarts after such a failure keep that
    time rather than take their own. A missing floor is made here: with ``started`` when the people directory holds a
    home, as a clock write may have failed with no floor to say so, else with 0. With ``from_main`` it is made with 0
    too: a release from before the clock guard served the directory, and it left no use off the
    disk.
    A people directory on a read-only filesystem gets ``started``, as a write may have failed there with no trace, and
    so does a floor that is not a file."""
    path = os.path.join(people_dir, _people().CLOCKS_FILE)
    try:
        if os.statvfs(people_dir).f_flag & os.ST_RDONLY:
            return started
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            return started
        return min(st.st_mtime, started) if st.st_mtime > 0 else None
    except FileNotFoundError:
        pass
    except OSError:
        return started
    floor = started if _person_keys(people_dir) and not from_main else None
    with contextlib.suppress(OSError):              # the lifetime loop makes it (PersonalFront._mark_clocks_clean)
        _set_floor(path, floor)
    return floor


def _front_lock(people_dir):
    """Hold the people directory for this front: a POSIX lock on FRONT_LOCK, which a forked child does not inherit,
    so it goes with this process however it ends. Two fronts on one people directory would each look only at their
    own people's clocks, so one could set the clock floor back over the other's failed write.
    systemd's restart of the serve's unit stops one before it starts the next (studio/cloud/selfhost/kernelgod.py),
    and a second front waits FRONT_LOCK_WAIT_S for the first to exit, then refuses to start. When the lock file cannot
    be opened (no inode left at the very first start, or a read-only filesystem) the front goes on without it, and
    never sets the clock floor back (PersonalFront._mark_clocks_clean). -> the lock's descriptor, or None."""
    p = _people()
    try:
        fd = os.open(os.path.join(people_dir, p.FRONT_LOCK), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError as exc:
        if exc.errno not in (errno.ENOSPC, errno.EDQUOT, errno.EROFS):
            raise
        print(f"[people] the front lock could not be made ({exc}); this front goes on without it", file=sys.stderr,
              flush=True)
        return None
    deadline = p.time.monotonic() + p.FRONT_LOCK_WAIT_S
    while True:
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN) or p.time.monotonic() >= deadline:
                os.close(fd)
                raise ValueError("personal_front_running: another front serves this people directory") from exc
            p.time.sleep(0.1)


def _hold_people_dir(people_dir):
    """Make the people directory and hold it for this front (_front_lock). The serve does this before it opens or
    clears anything of the root's work and data (server.py), so a second front started by mistake refuses before it
    touches the first one's runs or a release's drain. -> (the lock's descriptor or None, from_main): from_main when
    the directory has neither FRONT_LOCK nor CLOCKS_FILE, as main left it, which put no use off the disk, so a front
    upgraded from it puts no clock off (_clock_floor)."""
    p = _people()
    os.makedirs(people_dir, mode=0o700, exist_ok=True)
    from_main = all(_missing(os.path.join(people_dir, name)) for name in (p.FRONT_LOCK, p.CLOCKS_FILE))
    return _front_lock(people_dir), from_main


def _note_unwritten_clocks(failed=None):
    """Count a clock write that failed (``failed``: the person's key and the error) and say how many failed since
    this was last said, at most once a CLOCK_NOTE_S: at a failure, and from the lifetime loop (``failed`` None), so
    the last window's count is said once the failures stop too."""
    p = _people()
    unwritten = p._unwritten_clocks
    with p._unwritten_clocks_mu:
        if failed is not None:
            key, exc = failed
            unwritten["since"] += 1
            unwritten["latest"] = f"{key}'s ({errno.errorcode.get(exc.errno) or type(exc).__name__}: {exc})"
        now = p.time.monotonic()
        if not unwritten["since"] or now - unwritten["said"] < p.CLOCK_NOTE_S:
            return
        count, latest = unwritten["since"], unwritten["latest"]
        unwritten["said"], unwritten["since"] = now, 0
    with contextlib.suppress(OSError, ValueError):  # a note that cannot be written fails no request and no stop
        print(f"[people] {count} activity clock write(s) failed since this was last said, the latest {latest}; "
              f"those clocks are kept in memory and written again every {p.CLOCK_RETRY_S:.0f} s", file=sys.stderr,
              flush=True)


def _compile_mark(entry, kernel):
    """What identifies the compile record a person's serve keeps beside ``kernel`` (serve/compile_cost.py), which it
    rewrites after every build that compiles: (mtime in ns, inode), (0, 0) when there is none yet, or None when it
    cannot be read. The record is in the person's own tree, which they may change at any moment, so the front walks
    to it from their home one directory at a time, never following a link (O_NOFOLLOW), and stats it there."""
    from .compile_cost import FILE
    parts = ["work", *(kernel or "").split("/")]
    if not kernel or any(part in ("", ".", "..") for part in parts):
        return None
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    fds = []
    try:
        fds.append(os.open(entry.home, flags))
        for part in parts:
            fds.append(os.open(part, flags, dir_fd=fds[-1]))
        st = os.stat(FILE, dir_fd=fds[-1], follow_symlinks=False)
    except FileNotFoundError:
        return (0, 0)
    except OSError:
        return None
    finally:
        for fd in fds:
            os.close(fd)
    return (st.st_mtime_ns, st.st_ino) if stat.S_ISREG(st.st_mode) else None


def _expires_at(entry, ttl_s, floor=None):
    """When ``entry``'s workspace expires after ``ttl_s`` seconds without use, or None when it never does: it has no
    clock, or the owner holds it (PersonalFront.hold), which pauses the clock, so a suspension never becomes a silent
    delete. Every expiry check and the owner's listing read this one rule.

    A clock still as this front read it from the activity record runs from no earlier than the box's ``floor``
    (PersonalFront.clock_floor) or the person's own (Backend.own_floor). A clock write can fail, on a full disk, with no
    inode left, on a read-only filesystem, or in a home whose person took the front's bits off it, and the front then
    keeps the clock in memory and writes it again every CLOCK_RETRY_S (_keep_clock). A front that restarts before a
    write goes reads an older clock, and a write that failed before its temporary file was made leaves no trace of it,
    so a workspace in use the whole time could expire at once. The failed write set the person's own floor to that use,
    or moved the box's forward to it when the person's could not be made (_clock_failed), and the front after it reads
    them as they are: nobody used the workspace after that use without a write that went or a later failure that moved
    a floor, so one lifetime after the floor is the soonest the workspace can be unused for a whole lifetime. A clock
    this front moved is its own, kept in memory when its write failed, and is never put off. While no write fails no
    floor is set, so a front that restarts for each release puts no clock off, and an idle workspace expires on time
    however often it restarts."""
    last = entry.last
    if last is None or entry.held:
        return None
    if last == entry.clock_on_load:
        last = max(last, floor or 0, entry.own_floor)
    return last + ttl_s


def _expired(entry, ttl_s, now, floor=None):
    """Whether ``entry``'s workspace has gone ``ttl_s`` seconds without use by ``now`` (_expires_at)."""
    at = _expires_at(entry, ttl_s, floor)
    return at is not None and at <= now


def _removable(entry, ttl_s, now, floor=None):
    """Whether the lifetime loop removes ``entry``'s workspace now: its lifetime ran out, or an earlier removal of
    it failed and is tried again. Never while the owner holds it, whatever state it was held in."""
    return not entry.held and bool(entry.failure or _expired(entry, ttl_s, now, floor))


def _keep_held_clock(entry, ttl_s):
    """Move a held workspace's clock to now once half its lifetime has gone, on disk too; the caller holds
    ``entry.mu``. The hold already stops its expiry here. This is for a serve from before holds (a rollback),
    which reads no hold mark and removes a workspace whose clock ran out: it finds at least half a lifetime left.
    One write per held person per half lifetime."""
    p = _people()
    if entry.held and entry.failure is None and entry.last is not None and entry.last + ttl_s / 2 <= p.time.time() \
            and os.path.isdir(entry.home):
        now = p.time.time()                           # written before it counts, so a write that fails is tried again
        p._write_clock(entry.home, now, entry.kernel, entry.seen, entry.usage)
        entry.last = now


def _busy_requests(entry):
    """``entry``'s open requests that keep its serve busy: all of them but a page's own polls (Backend.polls), so an
    open tab's long poll, which an imported kernel's follow nearly always holds, keeps off none of the checks of an
    idle serve: its idle stop, the shared-cap relief, admission's count of idle memory (_idle_held, _check_idle) and
    the shed of warm workers."""
    return entry.connections - entry.polls


def _stoppable_since(entry, now):
    """``entry``'s last activity when its serve may be stopped for room now (PersonalFront._relieve_shared_cap):
    it runs, holds no open request but a page's own polls (_busy_requests) and no action waiting at the front, and
    neither its person (since their last
    request came and ended, a page's own polls aside) nor a run of theirs did anything for RESTING_S, or for
    PRESSED_IDLE_S once an agent of theirs made a request in the last AGENT_KEEP_S. -> their rest clock. Else None. Each field is read once, because a removal clears them without the front's lock."""
    p = _people()
    last, acted, busy, hold, proc = entry.last, entry.acted, entry.busy, entry.pool_hold, entry.proc
    idle_s = p.PRESSED_IDLE_S if entry.agent_at + p.AGENT_KEEP_S > now else p.RESTING_S
    stoppable = proc is not None and not _busy_requests(entry) and not entry.waiting and last is not None \
        and acted + idle_s <= now and busy + idle_s <= now and hold <= p.time.monotonic()
    return acted if stoppable else None


def _idle_since(entry, front_start):
    """When ``entry``'s idle window began, for its idle stop: their last request, a page's own poll included, but a
    poll counts only up to POLL_KEEPS_S after their last real action, or after ``front_start`` (the front's start)
    when they have not acted since, as their rest clock is 0 then. ``entry.last`` is read once, because a
    removal clears it without the front's lock after the caller's check, and a cleared clock is never idle. A use that
    a failed clock write left off the disk counts as their last request when the person's own floor took it
    (Backend.own_floor, _clock_failed), so on a front that restarted before the clock was written again their window
    starts no sooner than that use; in the front that kept the clock in memory the floor is never later than it. One
    that only the box's floor took (Backend.on_box_floor) counts for expiry (_expires_at) but not here, as on main, so
    after such a restart the window runs from the older clock on disk."""
    last = entry.last
    if last is None:
        return float("inf")
    return min(max(last, entry.own_floor), max(entry.acted, front_start) + _people().POLL_KEEPS_S)


class PeopleStoreMixin:
    """Mixin for :class:`PersonalFront` managing person homes, retention clocks, holds, frees, and listings."""

    def backend(self, key):
        p = _people()
        if not person_dir_ok(key):
            raise p.Unavailable("principal_required", "the person identity is invalid")
        repair = None
        with self._mu:
            if key not in self._backends:
                home = os.path.join(self.people_dir, key)
                if os.path.lexists(home) and (os.path.islink(home) or not os.path.isdir(home)):
                    raise p.Unavailable("personal_home_symlink", "a person's home must be an ordinary directory")
                entry = p.Backend(key, home)
                entry.held = os.path.lexists(self._held_path(key))     # read once here, so no request pays for it
                if os.path.isdir(home) and os.path.lexists(self._note_path(key)):
                    # A removal wrote its note and stopped before parking the home, and the front restarted:
                    # finish it before anything, Start included, may open that home again. It needs no clock.
                    entry.last = 0
                    entry.failure = {"code": "workspace_cleanup", "error": "workspace cleanup is pending"}
                elif os.path.isdir(home):
                    entry.own_floor = _own_floor(home, key, p.time.time())    # a use a failed write left off the disk
                    try:
                        from ..nofollow import read_regular
                        doc = json.loads(read_regular(os.path.join(home, p.ACTIVITY_FILE), max_bytes=1 << 16))
                        last = doc["last"]
                        if doc.get("schema") != p.ACTIVITY_SCHEMA or isinstance(last, bool) \
                                or not isinstance(last, (int, float)) or not math.isfinite(last) or last < 0:
                            raise ValueError()
                        # A clock in the future would keep the home from expiring or idling out.
                        entry.last, entry.kernel = last, doc.get("kernel")
                        entry.clock_on_load = last
                        entry.seen = likely.loaded(doc.get("seen"))
                        used = doc.get("usage")
                        entry.usage = used if isinstance(used, int) and not isinstance(used, bool) and used >= 0 else None
                        if entry.last > p.time.time():
                            # Persist the repair too: another front must not restart this clock again.
                            entry.last = _restart_clock(home, key, ValueError("activity clock is in the future"),
                                                        kernel=entry.kernel, seen=entry.seen, usage=entry.usage)
                    except Exception as exc:            # noqa: BLE001 - the person writes this file
                        # A missing, linked or malformed record (deep nesting and huge numbers included)
                        # restarts the clock now, which is never earlier than the real last activity, so
                        # the home still expires one TTL later and never early.
                        entry.kernel, entry.seen, entry.usage = None, {}, None
                        record = os.path.join(home, p.ACTIVITY_FILE)
                        if os.path.isdir(record) and not os.path.islink(record):
                            # A folder there may hold any number of names, and every request of every person
                            # waits on self._mu, so it is erased on the pool (_repair_record). The clock restarts
                            # in memory now.
                            entry.last, repair = p.time.time(), exc
                        else:
                            entry.last = _restart_clock(home, key, exc)
                if os.path.isdir(os.path.join(self.people_dir, ".trash", key)):
                    entry.last = 0
                    entry.failure = {"code": "workspace_cleanup", "error": "workspace cleanup is pending"}
                self._backends[key] = entry
            entry = self._backends[key]
        if repair is not None:
            with contextlib.suppress(RuntimeError):     # a closed front's pool: the next start's load repairs it
                self._pool.submit(_repair_record, entry, repair)
        return entry

    def _prepared_path(self, key):
        return os.path.join(self.people_dir, _people().PREPARED_DIR, key)

    def _held_path(self, key):
        return os.path.join(self.people_dir, _people().HELD_DIR, key)

    def _note_path(self, key):
        return os.path.join(self.people_dir, _people().REMOVED_DIR, key + ".json")

    def _removed_why(self, key):
        """Why ``key``'s workspace was removed ("owner" or "expired"), or None when it was not."""
        try:
            doc = json.loads(Path(self._note_path(key)).read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            doc = None
        return doc["why"] if isinstance(doc, dict) and doc.get("why") in ("owner", "expired") else "expired"

    def _note_removed(self, entry, why):
        """Before a removal starts, so a person who returns while it is pending is told too. The first
        reason stands: a retry of the owner's blocked removal does not turn it into an expiry."""
        if os.path.lexists(self._note_path(entry.key)):
            return
        from rsi_core.io import atomic_write_json
        p = _people()
        os.makedirs(os.path.join(self.people_dir, p.REMOVED_DIR), mode=0o700, exist_ok=True)
        atomic_write_json(self._note_path(entry.key), {"schema": p.REMOVED_SCHEMA, "why": why},
                          mode=0o600, fsync=True, fsync_dir=True)

    def _sweep_notes(self):
        """Age out notes, but never one whose removal left a home or a parked home behind: that note is what
        makes the front finish the removal before Start may open the home again."""
        p = _people()
        folder = os.path.join(self.people_dir, p.REMOVED_DIR)
        with contextlib.suppress(FileNotFoundError):
            for name in os.listdir(folder):
                key = name.removesuffix(".json")
                if any(os.path.lexists(os.path.join(self.people_dir, *parts, key)) for parts in ((), (".trash",))):
                    continue
                path = os.path.join(folder, name)
                with contextlib.suppress(OSError):
                    if os.lstat(path).st_mtime + p.REMOVED_NOTE_S <= p.time.time():
                        os.unlink(path)

    def _remove(self, entry, why="expired"):
        p = _people()
        self.admission.forget(entry.key)        # what their kernels' builds added goes with them
        self._presses.forget(entry.key)
        self._set_due(entry.key, None)          # and so does their upkeep's due time (people_backends.py:_set_due)
        trash = os.path.join(self.people_dir, ".trash")
        parked = os.path.join(trash, entry.key)
        if not os.path.isdir(entry.home) and not os.path.lexists(parked):
            if entry.failure is None:
                return {"removed": False, "reason": "no_workspace"}
            entry.last, entry.kernel, entry.failure = None, None, None
            entry.seen, entry.usage, entry.plan = {}, None, None
            return {"removed": True}
        # a home prepare() made that its person never opened (PREPARED_DIR): once it is gone, nothing
        # tells them it was, and their first open builds a new one
        # its person never opened. An owner's removal, and a retry of one, keeps its note (_removed_why).
        unopened = (why == "expired" and os.path.lexists(self._prepared_path(entry.key))
                    and self._removed_why(entry.key) in (None, "expired"))
        try:
            self._note_removed(entry, why)
            self._stop_backend(entry)
            with _home_exclusive(entry.home):
                if os.path.isdir(entry.home):
                    if os.path.lexists(parked):
                        raise p.Unavailable("workspace_cleanup", "the person has both an active and a parked home")
                    from . import private_remote
                    from .principal import kbox_client_id
                    private_remote.park(entry.workdir, Path(self.people_dir, ".remote-sessions"),
                                        kbox_client_id("human:guest-" + entry.key), base=self.people_dir)
                    from .. import items
                    items.forget_index(data_dir=entry.data_dir)
                    os.makedirs(trash, mode=0o700, exist_ok=True)
                    if os.path.islink(trash):
                        raise p.Unavailable("workspace_cleanup", "the trash root is not an ordinary directory")
                    _own_home(entry.home)            # moving a directory needs write on it
                    os.rename(entry.home, parked)
                    items.sync_files([], [self.people_dir, trash])
                if not os.path.isdir(parked) or os.path.islink(parked):
                    raise p.Unavailable('workspace_cleanup', 'the parked home is not an ordinary directory')
                from .. import items
                items.erase_workspace(os.path.join(parked, 'data'), os.path.join(parked, 'work'))
                items.erase_tree(parked)
                items.sync_files([], [trash])
            entry.last, entry.kernel, entry.failure = None, None, None
            entry.seen, entry.usage, entry.plan = {}, None, None
            if unopened:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(self._note_path(entry.key))
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self._prepared_path(entry.key))
            _drop_own_floor(entry)                  # no clock of theirs is left to put off
            return {"removed": True}
        except Exception as exc:
            code = getattr(exc, "code", "workspace_cleanup")
            entry.failure = {"code": code, "error": "workspace cleanup is pending; restore access and retry"}
            entry.retry_at = p.time.monotonic() + 1
            return {"removed": False, "reason": code, "error": entry.failure["error"]}

    def keys(self):
        return _person_keys(self.people_dir)

    def remove(self, key, *, erase=False, deleted=False, keep_links=False, **_unused):
        """The owner's removal (people_ops.py); the person is told so (Removed).

        With ``erase``, a person's own reset or delete (frontdoor.py:Door._erase, studio/cloud/docs/PERSON_DATA.md):
        once the workspace is gone, so is every mark the front keeps of it (the removal note, the prepared mark and
        the lifetime lock), so nothing in the people directory names them, and after a reset their next visit
        opens as a new person's first one does. A person with no workspace is erased too. Safe to repeat, which
        the door does until it is told removed. With ``deleted`` the person deleted their account: their entry
        stays, marked, so a request or a build that was waiting on it meanwhile refuses rather than making the
        home again, until the front restarts, by when the door holds no one of that id. A delete ends the owner's
        hold too (hold), as nobody is left to hold. A reset or a removal of the workspace alone keeps it: the
        person is still suspended at the door, so nothing may prepare or start a workspace for them."""
        p = _people()
        self._unqueue(key)                           # not built for someone the owner removed
        entry = self.backend(key)
        with entry.mu:
            if deleted:
                entry.deleted = True                 # before the removal, so nothing waiting on mu opens it again
            got = self._remove(entry, "owner")
            gone = got["removed"] or (erase and got.get("reason") == "no_workspace")
            if (erase or deleted) and self.links is not None:
                # their share links open nothing from now (person_links.py): after the removal, so a link begun since
                # finds no kernel to copy, and one begun before is refused by its epoch (the confirm
                # read). On automatic temporary-account expiry (keep_links=True), defer detachment until workspace
                # removal succeeds (gone) so a failed removal never detaches links prematurely before a retry or a
                # stronger explicit delete arrives.
                if keep_links and deleted:
                    if gone:
                        self.links.detach_all(key)
                else:
                    self.links.revoke_all(key)
            if gone and deleted:
                self._clear_hold(entry)
            if deleted:
                # Only a deleted account's hourly counts and access log go: a reset of the person's data keeps them, or
                # it would refill both budgets for a password, and they hold an opaque key, an hour's times and the
                # owner's totals of their use (PERSON_DATA.md)
                self.budget.forget(key)
                self.usage.forget(key)
                self.activity.forget(key)
                if self.rate is not None:
                    self.rate.forget(key)
                self.refusals.forget(key)
            if not erase or not gone:
                return got
            for path in (self._note_path(key), self._prepared_path(key), _own_floor_path(entry.home, key)):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
            try:
                lock = p._home_lock(entry.home)        # held, so no start of this home is under way
            except p.Unavailable as exc:
                return {"removed": False, "reason": exc.code, "error": str(exc)}
            try:
                os.unlink(_home_lock_path(entry.home))
            finally:
                os.close(lock)
            return {"removed": True}

    def hold(self, key):
        """The owner's suspension of ``key`` (people_ops.py ``workspaces {hold}``): their serve is
        stopped, and none starts again until release(), whoever asks (_spawn, admit); their workspace is kept whole,
        and its lifetime clock is paused (_expires_at), so a suspension never becomes a silent delete. The mark is a
        file in HELD_DIR, written before the stop, so it outlasts a stop that fails and a restart of the front.

        The stop is the owner's removal's (_stop_backend under entry.mu), not the idle stop, which waits for the serve
        to be idle: the owner is stopping someone, so their open requests are cut off, and their runs and builds,
        queued or under way, end with their serve, but a workspace upkeep whose ask is still open ends first, for
        UPKEEP_WAIT_S at most (_upkeep_stop_wait_s), so the hold never cuts its deletions partway. A request still
        waiting for its turn at the front is refused workspace_held at once, so it holds nobody else's back
        (Admission.end_waits). The serve's size is asked first, so the owner's listing shows what the held workspace
        keeps. Safe to repeat. -> ``{"held": key, "stopped": whether a serve was running}``."""
        p = _people()
        self._unqueue(key)
        entry = self.backend(key)
        with entry.mu:
            if entry.deleted:                           # nobody is left to hold, and nothing would release it
                raise p.Unavailable("principal_required", "this person deleted their account")
            folder = os.path.join(self.people_dir, p.HELD_DIR)
            os.makedirs(folder, mode=0o700, exist_ok=True)
            os.close(os.open(self._held_path(key), os.O_WRONLY | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600))
            from .. import items
            items.sync_files([self._held_path(key)], [folder, self.people_dir])
            entry.held = True
            self.admission.end_waits(key, admission.Refused("workspace_held", p.HELD_SENTENCE))
            if entry.load is not None and entry.load.refusal is not None:
                entry.load = None                   # a start it ended: after release() a request enters a new one
            running = entry.proc is not None and entry.proc.is_alive()
            if running:
                with contextlib.suppress(p.Unavailable):
                    self._measure(entry)            # a serve that does not answer is stopped all the same
            if entry.proc is not None:              # a serve that died is cleared up as a stop clears it
                # a workspace upkeep that may be under way ends first, as the serve's own stop waits for it, so the
                # hold never cuts its deletions partway (personal_backend.py:stopper)
                self._stop_backend(entry, wait_s=self._upkeep_stop_wait_s(entry))
            if self.links is not None:
                # a suspended person's share links open nothing: once held, so a link begun since is refused at its
                # admit, and one begun before by its epoch (the confirm read). After the stop, so a
                # revoke that fails (a store it cannot remove, person_links.py) fails the hold with the serve stopped
                # already, and the owner repeats it (the confirm of the unreadable index's erasure)
                self.links.revoke_all(key)
            if running and entry.usage is not None and entry.last is not None and entry.failure is None:
                # so the size outlasts a restart of the front, which reads it from the activity record
                p._write_clock(entry.home, entry.last, entry.kernel, entry.seen, entry.usage)
            # a clock that cannot be written fails the hold, which the owner repeats: the mark is down already
            _keep_held_clock(entry, self.srv.personal_settings()["ttl_hours"] * 3600)
        return {"held": key, "stopped": running}

    def release(self, key):
        """The owner's end of a hold (people_ops.py ``workspaces {release}``): the person may start their serve
        again, and their workspace's lifetime starts again from now, so a release never leaves them a lifetime
        that ran out while they were held. Releasing someone not held changes nothing.
        -> ``{"released": key, "was_held": whether they were held}``."""
        p = _people()
        entry = self.backend(key)
        with entry.mu:
            was_held = entry.held
            if was_held and entry.failure is None and os.path.isdir(entry.home):
                # the fresh clock first: if it cannot be written the hold stays, and no restart reads an old
                # clock with no hold beside it
                now = p.time.time()
                p._write_clock(entry.home, now, entry.kernel, entry.seen, entry.usage)
                entry.last = now
            self._clear_hold(entry)
        return {"released": key, "was_held": was_held}

    def _clear_hold(self, entry):
        """Under entry.mu: ``entry``'s person is no longer held, on disk and in memory."""
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self._held_path(entry.key))
        entry.held = False

    def free_each(self, older_than_days, dry_run, deadline=None, lines=None):
        """The owner's free of old data (usage.py:_op_workspace_free) in every person's workspace whose
        serve is running -> ``{person: outcome}``. An outcome is the answer serve/space.py:free_old
        gives for that workspace, ``{"not_running": True}`` for a person whose serve is not running,
        ``{"unknown": code}`` when their serve was asked but did not answer in time, so it may have
        freed (a dry run's: not measured), or ``{"skipped": code}`` when it could not be reached or
        refused.

        Only a running serve frees, and only its own workspace: the front hands it the same request
        the person's own page sends, over the hop it uses for their requests, without admitting it,
        so the person's inactivity clock does not move. That serve acts inside its own confinement.
        This process never opens a person's files, because any path in their home, their item
        store's database among them, may be a link they planted to another person's. So a stopped
        workspace is left as it is, and it goes whole when its lifetime ends (``ttl_hours``).

        People are freed :data:`FREE_AT_ONCE` at a time, and a hop waits at most
        :data:`FREE_DRY_HOP_S` for a dry run, which every open of the owner's popover asks, and
        :data:`FREE_HOP_S` for a free. A dry run also ends by ``deadline`` (``time.monotonic()``), so
        a person asked late, or not yet asked then, is ``unknown``. After a free each serve is told to
        measure its size again."""
        keys = list(self.keys())
        if not keys:
            return {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=_people().FREE_AT_ONCE,
                                                   thread_name_prefix="people-free") as pool:
            done = pool.map(lambda key: self._free_one(key, older_than_days, dry_run, deadline, lines), keys)
            return dict(zip(keys, done))

    def _free_one(self, key, older_than_days, dry_run, deadline=None, lines=None):
        p = _people()
        try:
            entry = self.backend(key)
        except p.Unavailable as exc:
            return {"skipped": exc.code}
        with entry.mu:
            if entry.failure is not None:
                return {"skipped": entry.failure.get("code") or "workspace_cleanup"}
            live = (entry.control is not None and entry.proc is not None and entry.proc.is_alive()
                    and entry.listener is not None and entry.boot_key)
            if not live:
                return {"not_running": True}
            hop = (entry.listener, entry.boot_key,
                   json.dumps({"last_activity": entry.last, "kernel": entry.kernel}))
        got = self._free_running(key, hop, older_than_days, dry_run, deadline, lines)
        if not dry_run and "skipped" not in got:
            with entry.mu:
                if entry.control is not None:
                    self._note_usage(entry)          # the serve measures what is left
        return got

    def _free_running(self, key, hop, older_than_days, dry_run, deadline=None, lines=None):
        """Ask a person's running serve to free its own workspace, as their page would. A serve
        that took the request and did not answer in time may have freed, so it is ``unknown``, and
        so is a dry run with no time left before ``deadline``."""
        p = _people()
        listener, boot_key, activity = hop
        port = p.listening_port(listener)
        if port is None:
            return {"skipped": "personal_backend_unavailable"}
        wait = p.FREE_DRY_HOP_S if dry_run else p.FREE_HOP_S
        if dry_run and deadline is not None:
            wait = min(wait, deadline - p.time.monotonic())
            if wait <= 0:
                return {"unknown": "personal_free_timeout"}
        until = p.time.monotonic() + wait             # the whole hop's: connect, request, headers and body
        ask = {"older_than_days": older_than_days, "dry_run": bool(dry_run)}
        if lines is not None:                         # the optional lines the owner ticked (usage.py:free_lines)
            ask["lines"] = list(lines)
        body = json.dumps(ask).encode()
        connection = http.client.HTTPConnection("127.0.0.1", port)
        wire, sent = None, False
        try:
            connection.sock = wire = _FreeHop(port, _FREE_HOP_MAX, until)
            # only to the socket the front bound for this serve, as proxy() sends
            if p.listening_port(listener) != port:
                return {"skipped": "personal_backend_unavailable"}
            connection.putrequest("POST", "/api/workspace_free", skip_host=True, skip_accept_encoding=True)
            for name, value in (("Host", f"127.0.0.1:{port}"), ("Connection", "close"),
                                ("Content-Type", "application/json"), ("Content-Length", str(len(body))),
                                (p.BOOT_HEADER, boot_key),
                                (p.PERSON_ACTOR_HEADER, json.dumps("human:guest-" + key)),
                                (p.POLICY_HEADER, json.dumps(self.srv.personal_settings(), separators=(",", ":"))),
                                (p.ACTIVITY_HEADER, activity), (p.FRONT_HEADER, self._front_word(key))):
                connection.putheader(name, value)
            connection.endheaders()
            connection.send(body)
            sent = True
            response = connection.getresponse()
            # Only a 200 answers, and a 4xx refuses before the serve frees anything. A serve that answers anything
            # else, such as a 500 after it freed part of its workspace, may have freed, whatever its body says.
            refused = 400 <= response.status < 500
            if response.status != 200 and not refused:
                return {"unknown": "personal_free_unanswered"}
            doc = json.loads(_read_capped(response, _FREE_REPLY_MAX) or b"null")
        except TimeoutError:
            return {"unknown": "personal_free_timeout"} if sent else {"skipped": "personal_backend_unavailable"}
        # any reply, however framed or nested (RecursionError, OverflowError, MemoryError)
        except Exception:                           # noqa: BLE001 - one person's reply never fails everyone's free
            return {"unknown": "personal_free_unanswered"} if sent else {"skipped": "personal_backend_unavailable"}
        finally:
            connection.close()
            if wire is not None:
                wire.end()
        if refused or not (isinstance(doc, dict) and doc.get("ok") is True and isinstance(doc.get("parts"), dict)):
            code = doc.get("code") if isinstance(doc, dict) else None
            return {"skipped": code if isinstance(code, str) and _FREE_CODE_RE.fullmatch(code) else
                    "personal_free_refused"}
        got = _free_answer(doc)
        return {"unknown": "personal_free_unanswered"} if got is None else got

    def listing(self):
        """The owner's rows, one per workspace. ``usage_bytes`` is what a running serve reports now, or else the
        last size the front knew (Backend.usage, kept in the activity record), so a stopped or held workspace shows
        its size too; None when it was never measured. A held one says so, and has no ``expires_at``. The owner's
        browser and agents read these rows, so a row names nothing the person works on: not the kernel they opened
        last, and of the restart warm-up's last step only its words of a fixed set (WARM_KEYS), not its kernel's
        name or a reason in free text."""
        ttl = self.srv.personal_settings()["ttl_hours"] * 3600
        rows = []
        for key in self.keys():
            entry = self.backend(key)
            with entry.mu:
                receipt = self._measure(entry)
                warm = receipt.get("inline_warm") if receipt is not None else None
                last = warm[-1] if isinstance(warm, list) and warm and isinstance(warm[-1], dict) else None
                rows.append({"person": key, "last_activity": entry.last,
                             "expires_at": _expires_at(entry, ttl, self.clock_floor),
                             "usage_bytes": entry.usage,
                             **({"held": True} if entry.held else {}),
                             # the restart warm-up's last step, since the person's stderr goes
                             # nowhere (inline_sass_warm.note)
                             **({"inline_warm": {k: last[k] for k in WARM_KEYS if k in last}} if last else {}),
                             **({"cleanup_error": dict(entry.failure)} if entry.failure else {})})
        return rows

    def _measure(self, entry):
        """Under entry.mu: the live serve's receipt (_receipt), or None, with the usage it reports kept as the
        entry's last known size (Backend.usage)."""
        receipt = self._receipt(entry)
        usage = receipt.get("usage") if receipt is not None else None
        used = usage.get("usage_bytes") if isinstance(usage, dict) else None
        if isinstance(used, int):
            entry.usage = used
        return receipt

    def _receipt(self, entry):
        """Read the live backend's report, retiring a timed-out control channel."""
        if entry.control is None or entry.proc is None or not entry.proc.is_alive():
            return None
        result = self._ask(entry, "receipt", 5)
        if not isinstance(result, dict):
            # a pass that may be under way ends first, as at a hold (_upkeep_stop_wait_s)
            self._stop_backend(entry, wait_s=self._upkeep_stop_wait_s(entry))
            raise _people().Unavailable("personal_receipt_timeout", "a backend receipt did not arrive")
        return result

    def receipt(self):
        """Fixture/operator receipt on owned control pipes; no public product endpoint."""
        rows = {}
        for key, entry in list(self._backends.items()):
            with entry.mu:
                result = self._receipt(entry)
                if result is not None:
                    rows[key] = result
        return rows

    def _rewrite_clocks(self):
        """Write again each activity clock whose last write failed (Backend.clock_unwritten), so a front that restarts
        reads the person's latest use rather than an older clock that could expire their workspace early, and say
        the failures' count once they stop (_note_unwritten_clocks). Each person's lock is only tried: one that a
        request or a job holds is written by that holder, or at the next pass."""
        with self._mu:
            unwritten = [entry for entry in self._backends.values() if entry.clock_unwritten]
        for entry in unwritten:
            if not entry.mu.acquire(blocking=False):
                continue
            try:
                if entry.clock_unwritten and entry.last is not None and entry.failure is None \
                        and not _missing(entry.home):
                    _keep_clock(entry, entry.last, entry.kernel)
                else:
                    entry.clock_unwritten = entry.on_box_floor = False  # removed or emptied since: nothing to write
            finally:
                entry.mu.release()
        _note_unwritten_clocks()
        self._mark_clocks_clean()

    def _mark_clocks_clean(self):
        """Set the box's clock floor (CLOCKS_FILE) back to this front's own floor (clock_floor, 0 for none) once no
        clock this front keeps is unwritten with its failure on the box's floor (Backend.on_box_floor): every clock on
        disk is then its person's last use, one put off by its person's own floor, or one this front read, which runs
        from no earlier than that floor. A person whose writes keep failing with an own floor holds nobody else's
        clock. Under the lock a failed write sets the box's floor under (_clock_failed), so no failure
        falls between this look and this set. A floor that is missing is made here. While the floor already holds that
        time this costs one stat a CLOCK_RETRY_S. A front without the front lock only moves the floor forward to its
        own, or makes a missing one, and never sets it back, as another front may serve the directory beside it with a
        failure on the floor."""
        p = _people()
        path = os.path.join(self.people_dir, p.CLOCKS_FILE)
        floor = self.clock_floor or 0
        with p._clock_floor_mu:
            # list() reads the dict in one step; self._mu is not taken under this lock
            if any(entry.clock_unwritten and entry.on_box_floor for entry in list(self._backends.values())):
                return
            if self._front_lock is None:  # without the lock another front may serve here, with a failure on the floor
                with contextlib.suppress(OSError):      # the next pass tries again
                    _raise_floor(path, floor)
                return
            try:
                st = os.lstat(path)
                if stat.S_ISREG(st.st_mode) and abs(st.st_mtime - floor) <= 0.001:
                    return
            except FileNotFoundError:
                pass
            except OSError:
                return
            with contextlib.suppress(OSError):          # the next pass tries again
                _set_floor(path, self.clock_floor)

    def _retry_remote(self):
        import random
        from . import private_remote
        from .principal import kbox_client_id
        # A person can write the pins in their home, so the owner's credential ends only their own sessions.
        # The pass starts at a random person, so no one whose key sorts first can spend everyone's 10 s.
        p = _people()
        keys = self.keys()
        start = random.randrange(len(keys)) if keys else 0
        deadline = p.time.monotonic() + 10
        private_remote.retry(Path(self.people_dir, ".remote-sessions"), parked=True, timeout_s=10)
        for key in keys[start:] + keys[:start]:
            if p.time.monotonic() >= deadline:
                break
            private_remote.retry(Path(self.people_dir, key, "work", ".remote-sessions"),
                                 principal=kbox_client_id("human:guest-" + key), base=self.people_dir,
                                 timeout_s=max(0, deadline - p.time.monotonic()))
