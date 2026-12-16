"""Resident workflow workers, isolated by tool identity and cgroup scope.

Clients hold one slot lock and verify hello before sending a JSON-line plan. Before send, an
unusable worker returns None for per-process fallback; after send, failures raise WorkerError,
since plan side effects forbid replay. Retirement uses the kernel peer PID and kills only the
worker's own session group.

Identity covers tools, schemas, scheduler artifacts, source, interpreter and relevant
environment; workers check it before and after each batch and while idle. Warm slots precede
short slots; container memory bounds trim the short tier first. A batch takes a live worker first;
while its sibling batches hold every live one, it waits about one cold start before it spawns.
Scope directories include the caller's cgroup namespace and path; a worker leaves when its cgroup
moves, disappears or has no owners. KBOX_WORKFLOW_POOL disables reuse, KBOX_WORKFLOW_POOL_DIR
selects storage, and the other KBOX_WORKFLOW_* knobs set tiers, idle times, warm arch, memory
limits and the wait.

A process that can neither bind nor connect a socket (a jail) gets workers on inherited socket
pairs instead: spawn_fd_workers starts them and KBOX_WORKFLOW_FDS names them, and a batch then goes
to one of them even with the path pool off."""
from __future__ import annotations

import argparse
import contextlib
import contextvars
import errno
import faulthandler
import fcntl
import hashlib
import json
import os
import re
import resource
import secrets
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

from kerneltools import sass_verbs as _sass_verbs
from kerneltools.knobs import env_float, env_int
from kerneltools.sassedit import session as _session
from rsi_core import forksafe, pidfd, pidreclaim, serve_mode, treewalk
from rsi_core.proc import RESIDENT_HELPER_ENV
from rsi_core.io import LockRefused, atomic_write_text, locked

PROTOCOL = "kbox-workflow-v1"
_ENV_PREFIXES = ("SASS_", "SYNTH_", "CONS_", "QRC_", "KBOX_")
# KG_SCHED_DEFAULT: the global scheduling preset, which a worker reads from the environment it was
# spawned with (rsi_core.sched_presets reads it through a constant the scan does not see).
# FP64LAWS, V3LAWS and V3PLACE switch the scheduler's floor laws, and sass-isa's stall_knobs.py
# reads each through _law_tokens(var, ...), a helper the scan's regular expression does not see.
_ENV_NAMES = ("NVDISASM", "NVDISASM_CACHE_DB", "CUDA_EDIT", "SAFEFIX", "KG_SCHED_DEFAULT",
              "FP64LAWS", "V3LAWS", "V3PLACE")
# Pool and boundary knobs, and the oracle's cgroup placement: not output.
_ENV_SKIP_PREFIXES = ("KBOX_WORKFLOW_", "KBOX_MCP_", "SYNTH_ORACLE_SLICE")
# PYTHONPATH is rewritten by the spawn (the package dir is keyed instead), NVDISASM_PRIORITY rides
# each plan, and SYNTH_ARCH is reselected by every schema load.
_ENV_SKIP_NAMES = ("PYTHONPATH", "NVDISASM_PRIORITY", "SYNTH_ARCH", "SYNTH_ORACLE_SCOPE",
                   # Who and where this process is, not what its tools compute: keying them split
                   # the pool and missed every build memo per Modal container.
                   "HOSTNAME", "CLAUDE_CODE_SESSION_ID", "XDG_RUNTIME_DIR",
                   "TMPDIR", "EDITOR", "VISUAL",
                   # where sass_sched's file-digest memo lives, not what any tool computes
                   "SASS_SCHED_DIGEST_DIR",
                   # where rsi_core.identity's file-digest memo lives, likewise
                   "RSI_IDENTITY_DIR")
# and every Modal-set name (task id, token id and secret)
_ENV_SKIP_IDENTITY_PREFIXES = ("MODAL_",)
# The engines a worker loads before it serves: ktime fills in exact mode, and the read-only
# nvidia_mimicry ladder audits every exact fill (and is the edit verbs' default).
_WARM_SCHED_MODES = ("exact", "nvidia_mimicry")
# How long a client waits for a resident worker before it runs the batch in a plain process. A worker it
# spawned gets SPAWN_WAIT_S to bind its socket, which is also how old another client's unfinished spawn
# must be before it counts as abandoned. A worker it reached gets HELLO_TIMEOUT_S to say its hello, and a
# wait for a busy worker ends HELLO_TIMEOUT_S before the batch's deadline. An inherited worker
# (spawn_fd_workers, KBOX_WORKFLOW_FDS) gets their sum for its hello, or half of what is left of the
# budget if that is less. Public (docs/PUBLIC_API.md), so a test on a loaded box may lengthen them.
HELLO_TIMEOUT_S = 15.0
SPAWN_WAIT_S = 30.0
_LIVE_POLL_S = 0.05
_IDLE_TICK_S = 5.0
_PEER_POLL_S = 0.25
_LINE_MAX = 64 << 20
_STALE_DIR_AGE_S = 120.0

_children: list = []
_children_lock = threading.Lock()
_ENV_GET_RE = re.compile(r"""(?:os\.environ\.get|os\.getenv|os\.environ)\s*[\(\[]\s*["']([A-Z][A-Z0-9_]+)["']""")


class WorkerError(RuntimeError):
    """The worker took the plan and sent no report. Its side effects may exist, so this is a
    refusal, never a fallback: the caller must not run the plan again."""


class WorkerTimeout(WorkerError, TimeoutError):
    """The worker missed the request's budget and was retired."""


class WorkerCancelled(WorkerError):
    """The caller's ``cancel`` said stop: mid-plan (the worker was retired with its group), or
    before the plan was sent (nothing was sent; the worker stays)."""


# The full key costs ~0.2 s and is asked per shard batch and per request: memoize it on the stat
# shadow and env. Past this age it is recomputed anyway, so a git ref that moved without a file
# change is seen within a minute.
_KEY_MEMO_TTL_S = 60.0
# Tests point this, rsi_core.proc.PROC_SELF_CGROUP and CGROUP_ROOT at fake trees.
_PROC_ROOT = "/proc"


def _send_line(conn: socket.socket, obj: dict) -> None:
    conn.sendall(json.dumps(obj, separators=(",", ":")).encode() + b"\n")


class _Lines:
    """A line reader: bytes past the first newline stay, so two messages in one chunk stay two."""

    def __init__(self, conn: socket.socket):
        self.conn = conn
        self.buf = bytearray()

    def line(self, deadline: float) -> Optional[dict]:
        """One JSON line before the monotonic ``deadline``, or None on EOF or garbage. The
        budget is total: socket.timeout at the deadline."""
        while b"\n" not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise socket.timeout("deadline")
            self.conn.settimeout(left)
            chunk = self.conn.recv(1 << 16)
            if not chunk:
                return None
            self.buf += chunk
            if len(self.buf) > _LINE_MAX:
                return None
        line, _, rest = bytes(self.buf).partition(b"\n")
        self.buf = bytearray(rest)
        try:
            obj = json.loads(line.decode())
        except (ValueError, UnicodeDecodeError, RecursionError):   # deep nesting is garbage too
            return None
        return obj if isinstance(obj, dict) else None


class _Cancelled(Exception):
    pass


_CANCEL_POLL_S = 0.1


def _reply(rd: "_Lines", deadline: float, cancel=None) -> Optional[dict]:
    """``rd.line`` that raises _Cancelled when ``cancel`` says stop."""
    if cancel is None:
        return rd.line(deadline)
    while True:
        if cancel():
            raise _Cancelled()
        step = min(deadline, time.monotonic() + _CANCEL_POLL_S)
        try:
            return rd.line(step)
        except socket.timeout:
            if time.monotonic() >= deadline:
                raise


def _peer_pid(conn: socket.socket) -> Optional[int]:
    """The peer's pid from the kernel (SO_PEERCRED, or LOCAL_PEERPID on macOS), same uid only."""
    if sys.platform == "darwin":
        try:
            # <sys/un.h>: SOL_LOCAL 0, LOCAL_PEERCRED 1, LOCAL_PEERPID 2
            pid = struct.unpack("i", conn.getsockopt(0, 2, 4))[0]
            _ver, uid = struct.unpack_from("Ii", conn.getsockopt(0, 1, 76))
        except (OSError, struct.error):
            return None
        return pid if uid == os.getuid() and pid > 1 else None
    try:
        pid, uid, _gid = struct.unpack("3i", conn.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
    except (OSError, AttributeError, struct.error):
        return None
    if uid != os.getuid() or pid <= 1:
        return None
    return pid


def _reap_children() -> None:
    with _children_lock:                       # parallel build groups reap too
        for p in list(_children):
            try:
                gone = p.poll() is not None
            except Exception:                  # noqa: BLE001 — best effort
                gone = True
            if gone:
                with contextlib.suppress(ValueError):
                    _children.remove(p)


# Workers on inherited socket pairs. A jail refuses bind and connect, so the path sockets above
# cannot serve there; a socket pair needs neither. spawn_fd_workers starts the workers and names
# the client ends in KBOX_WORKFLOW_FDS as fd:pid:start:inode:lockfd:lockinode entries, the lock fd
# being an unlinked file that the processes sharing the channel take turns on. A process that holds
# no socket or file of those inodes at those fds (an exec'd child keeps the variable but not the
# fds) skips the entry. Every exchange carries a nonce that the hello and the report echo, because
# a forked client shares its end with the process it was forked from: a report a killed client
# never read is skipped by the next one, never taken for its own.


class _FdSendFailed(OSError):
    """A channel write failed; ``partial`` says some of the line went out first, ``timed_out``
    that the deadline came first (the worker is not reading: busy, not broken)."""

    def __init__(self, cause: BaseException, partial: bool):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.partial = partial
        self.timed_out = isinstance(cause, socket.timeout)


class _FdLines(_Lines):
    """``_Lines`` for a channel: a line that does not parse is ``{}`` (skipped as another
    exchange's), not the end. A client killed while it read a line leaves its rest behind, and a
    client killed while it wrote one leaves a prefix that glues onto the next line."""

    def line(self, deadline: float) -> Optional[dict]:
        while (end := self.buf.find(b"\n")) < 0:
            left = deadline - time.monotonic()
            if left <= 0:
                raise socket.timeout("deadline")
            self.conn.settimeout(left)
            chunk = self.conn.recv(1 << 16)
            if not chunk:
                return None
            self.buf += chunk
            if len(self.buf) > _LINE_MAX:
                return None
        line = bytes(self.buf[:end])
        # dropped in place, so a buffer of many short stale lines costs linear time, not a copy
        # of the rest per line
        del self.buf[:end + 1]
        try:
            obj = json.loads(line.decode())
        except (ValueError, UnicodeDecodeError, RecursionError):
            return {}
        return obj if isinstance(obj, dict) else {}


def _fd_send(conn: socket.socket, obj: dict, deadline: float, lead: bytes = b"",
             drain: bool = False, cancel=None) -> None:
    """``_send_line`` with write(2) instead of send(2): the jail's seccomp filter refuses the send
    family (sendto, sendmsg) but not a write on an inherited socket, as the KernelBox relay does.
    The socket may be non-blocking (it has a timeout), so a full buffer waits in poll. ``lead``
    goes first, as part of the same line.

    ``drain`` (a client) reads and drops what arrives while the line is not all written. A worker
    still writing the report of a client killed mid-plan waits for a reader, so a client that only
    wrote would wait for it while it waited for the client. Nothing dropped is this line's answer,
    since the worker answers a line only once it has all of it; a line cut short by the drop reads
    as garbage, which the channel skips.

    ``cancel`` is asked between polls, as ``_reply`` asks it, and raises _Cancelled: a write that
    waits for a busy worker to read is no reason to hold a cancelled caller until its deadline."""
    view = memoryview(lead + json.dumps(obj, separators=(",", ":")).encode() + b"\n")
    fd = conn.fileno()
    # non-blocking, so the deadline holds for a write the buffer cannot take whole (every reader
    # sets a timeout, which leaves the shared file description non-blocking anyway)
    os.set_blocking(fd, False)
    poller = select.poll()
    poller.register(fd, select.POLLOUT | (select.POLLIN if drain else 0))
    total = len(view)
    try:
        while view:
            if cancel is not None and cancel():
                raise _Cancelled()
            left = deadline - time.monotonic()
            if left <= 0:
                raise socket.timeout("deadline")
            ready = poller.poll(min(left, 1.0 if cancel is None else _CANCEL_POLL_S) * 1000)
            if not ready:
                continue
            events = ready[0][1]
            if events & (select.POLLOUT | select.POLLERR | select.POLLHUP):
                try:
                    view = view[os.write(fd, view):]
                except BlockingIOError:
                    pass
            if view and drain and events & select.POLLIN:
                try:
                    if not os.read(fd, 1 << 16):
                        raise BrokenPipeError("the resident workflow worker closed its connection")
                except BlockingIOError:
                    pass
    except OSError as exc:                      # socket.timeout is an OSError too
        raise _FdSendFailed(exc, partial=len(view) < total) from exc
    finally:
        view = obj = None


class _FdChannel:
    """One inherited connection to one resident worker. ``lock`` serializes this process's
    threads; ``hold`` serializes processes, because a forked client shares the connection with
    the process it was forked from, and two exchanges at once would interleave on one stream."""

    def __init__(self, fd: int, pid: int, start: str, ino: int, lock_fd: int, lock_ino: int,
                 pidfd: Optional[int] = None):
        self.fd, self.pid, self.start, self.ino = fd, pid, start, ino
        self.lock_fd, self.lock_ino = lock_fd, lock_ino
        self.pidfd = pidfd
        self.lock = threading.Lock()
        self.dead = False
        self._retirement_started = False
        self.peak_rss_bytes = 0
        self._sock: Optional[socket.socket] = None
        self._rd: Optional[_Lines] = None

    def usable(self) -> bool:
        if self.dead:
            return False
        try:
            st, lk = os.fstat(self.fd), os.fstat(self.lock_fd)
        except OSError:
            return False
        return (stat.S_ISSOCK(st.st_mode) and st.st_ino == self.ino
                and stat.S_ISREG(lk.st_mode) and lk.st_ino == self.lock_ino)

    def hold(self) -> bool:
        """Take the channel from every other process without waiting. False while another
        process holds it. The lock is a POSIX record lock on the inherited lock file, which
        belongs to this process alone: a fork does not inherit it, and it goes when its holder
        dies, so a client killed mid-exchange never wedges the channel for a fork that outlives
        it (a flock would be shared with every fork made while it was held). A lock that fails
        any other way leaves the channel unusable in this process; the worker is left alone."""
        try:
            fcntl.lockf(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES):
                self.dead = True
            return False

    def release(self) -> None:
        with contextlib.suppress(OSError):
            fcntl.lockf(self.lock_fd, fcntl.LOCK_UN)

    def sock(self) -> socket.socket:
        if self._sock is None:                  # a copy of this process's own: closing it is safe
            self._sock = socket.socket(fileno=os.dup(self.fd))
            self._rd = _FdLines(self._sock)
        return self._sock

    def until(self, nonce: str, deadline: float, cancel=None) -> dict:
        """The next line that names ``nonce``. The lines of an exchange whose client was killed
        before it read them are skipped, however many, until the deadline. EOF or garbage raises
        OSError, the deadline socket.timeout, a cancel _Cancelled."""
        while True:
            got = _reply(self._rd, deadline, cancel)
            if got is None:
                raise OSError("the resident workflow worker closed its connection")
            if got.get("nonce") == nonce:
                peak = got.get('peak_rss_bytes')
                if got.get('pid') == self.pid and isinstance(peak, int) and peak > 0:
                    self.peak_rss_bytes = max(self.peak_rss_bytes, peak)
                return got

    def _close_local(self) -> None:
        """Discard this process's duplicate socket and buffered private reply."""
        self.dead = True
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
        if self._rd is not None:
            self._rd.buf.clear()

    def retire(self) -> bool:
        """Stop using the channel and request exit; False means native cleanup is pending.

        The factory's owner still owns the process and its admission while it exits.
        A slow exit must not replace an exchange's result (including an unsent plan's
        fallback, cancellation or error) with a different failure. Keep the exact
        descriptors until the owner closes them or a later retirement proves exit.
        """
        self._close_local()
        if self.pidfd is not None:
            # The factory's owner keeps its leader alive through session cleanup.
            # A native exit, rather than a signalled numeric PID, certifies retirement.
            with pidfd.PidFd.from_fd(self.pidfd, pid=self.pid, own=False) as pfd:
                # strict: a poll that fails must not pass for an exit, which would let the owner close what
                # a live worker still uses; the error goes to the caller, which keeps the descriptors and retries
                if not pfd.poll_exit(0.0, strict=True) and not self._retirement_started:
                    with contextlib.suppress(ProcessLookupError):
                        pfd.send_signal(signal.SIGTERM)
                    self._retirement_started = True
                return pfd.poll_exit(2.0, strict=True)
        now = pidreclaim.start_time(self.pid)
        if now != "x" and now == self.start:
            with contextlib.suppress(OSError, pidreclaim.SignalRefused):
                if os.getpgid(self.pid) == self.pid:
                    pidreclaim.signal_group(self.pid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            os.waitpid(self.pid, os.WNOHANG)    # reaped when it is our own child
        return True


_fd_lock = forksafe.fresh(threading.Lock())
_fd_cache: dict = {}


def _fd_after_fork() -> None:
    # At the fork, because it closes this process's duplicate sockets: parent channel read buffers
    # belong to threads absent after fork, and the child rebuilds its channels from the original
    # inherited descriptors.
    for channels in _fd_cache.values():
        for channel in channels:
            channel._close_local()
    _fd_cache.clear()


os.register_at_fork(after_in_child=_fd_after_fork)


def _fd_channels() -> list:
    """This process's channels from ``KBOX_WORKFLOW_FDS`` (none: empty). Entries are kept per
    process and per value until the owning value closes. A closing owner waits for
    an exchange's existing lock before dropping its channel and private read buffer."""
    raw = (os.environ.get("KBOX_WORKFLOW_FDS") or "").strip()
    if not raw:
        return []
    k = (os.getpid(), raw)                      # a fork reads its own copy of the sockets
    with _fd_lock:
        got = _fd_cache.get(k)
        if got is None:
            got = []
            for part in raw.split(","):
                try:
                    ch = _fd_channel(part)
                except ValueError:
                    continue
                if ch.usable():
                    got.append(ch)
            if got:
                _fd_cache[k] = got
    return got


def _fd_channel(part):
    fields = part.split(':')
    if len(fields) not in (6, 7):
        raise ValueError('bad workflow FD channel')
    fd, pid, start, ino, lock_fd, lock_ino = fields[:6]
    return _FdChannel(int(fd), int(pid), start, int(ino), int(lock_fd), int(lock_ino),
                      int(fields[6]) if len(fields) == 7 else None)


def fd_worker_fds(value):
    """Descriptors of an existing FD-worker value, in stable transfer order."""
    out = []
    for part in (value or '').split(','):
        if part:
            ch = _fd_channel(part)
            out.extend((ch.fd, ch.lock_fd))
            if ch.pidfd is not None:
                out.append(ch.pidfd)
    return tuple(out)


def fd_worker_peak_rss():
    """Own-process peak RSS reported by each current helper on its native channel."""
    return {channel.pid: channel.peak_rss_bytes for channel in _fd_channels()}


def _peak_rss_bytes():
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == 'darwin' else value * 1024


def remap_fd_workers(value, descriptors):
    """Rebind the existing channel value after native descriptor transfer."""
    descriptors = iter(descriptors)
    out = []
    for part in (value or '').split(','):
        if part:
            fields = part.split(':')
            _fd_channel(part)  # Validate before consuming transferred descriptors.
            for index in (0, 4, 6) if len(fields) == 7 else (0, 4):
                fields[index] = str(next(descriptors))
            out.append(':'.join(fields))
    if next(descriptors, None) is not None:
        raise ValueError('too many workflow descriptors')
    return ','.join(out)


def close_fd_workers(value, *, retire=True):
    """Close owned channels; retain pending native retirements for an exact-handle retry.

    ``retire=False`` drops only this process's descriptors: its caller must keep
    the native process owner until cleanup completes.
    """
    raw = (value or '').strip()
    channels = [_fd_channel(part) for part in raw.split(',') if part]
    key = (os.getpid(), raw)
    with contextlib.ExitStack() as held:
        locked = set()
        while True:
            with _fd_lock:
                if key not in _fd_cache:
                    _fd_cache[key] = [channel for channel in channels if channel.usable()]
                cached = tuple(_fd_cache.get(key, ()))
                missing = [channel for channel in cached if channel not in locked]
                if not missing:
                    by_fd = {channel.fd: channel for channel in cached}
                    owned = [by_fd.get(channel.fd, channel)
                             for channel in channels if channel.usable()]
                    for channel in cached:
                        channel._close_local()
                    break
            # Keep cache readers free while an existing exchange finishes. Recheck
            # afterward in case the first channel was created during this close.
            for channel in missing:
                held.enter_context(channel.lock)
                locked.add(channel)
        pending, problems = [], []
        for channel in owned:
            try:
                if retire and not channel.retire():
                    pending.append(channel)
                    continue
            except BaseException as exc:
                pending.append(channel)
                problems.append(exc)
                continue
            channel._close_local()
            for fd in (channel.fd, channel.lock_fd, channel.pidfd):
                if fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(fd)
        with _fd_lock:
            if pending:
                _fd_cache[key] = pending
            else:
                _fd_cache.pop(key, None)
        if problems:
            raise problems[0]
        if pending:
            raise WorkerError('the owned workflow worker is still confirming tool exit')


def _run_on_fds(chans: list, plan: dict, root: str, deadline: float,
                cancel=None) -> Optional[dict]:
    """``run_batch`` on inherited channels: a free live one (free in this process and in every
    other), waiting about one cold start for a busy one; None before the send when there is none."""
    key = identity_key()
    if key is None:
        return None
    wait_until = min(deadline - HELLO_TIMEOUT_S, time.monotonic() + _live_wait_s())
    busy: set = set()                           # opened, but too busy to say hello in time
    while True:
        for ch in chans:
            if ch in busy or not ch.usable() or not ch.lock.acquire(blocking=False):
                continue
            try:
                if not ch.hold():
                    continue
                try:
                    if ch.usable():
                        report = _exchange_fd(ch, key, plan, root, deadline, cancel)
                        if report is not None:
                            return report
                        busy.add(ch)
                finally:
                    ch.release()
            finally:
                ch.lock.release()
        live = [ch for ch in chans if ch.usable() and ch not in busy]
        if not live or time.monotonic() >= wait_until:
            return None
        if cancel is not None and cancel():
            raise WorkerCancelled("its caller cancelled the plan while it waited for a busy "
                                  "resident workflow worker; nothing was sent")
        time.sleep(_LIVE_POLL_S)


def _exchange_fd(ch: _FdChannel, key: str, plan: dict, root: str, deadline: float,
                 cancel=None) -> Optional[dict]:
    try:
        return _exchange_fd_held(ch, key, plan, root, deadline, cancel)
    finally:
        if ch._rd is not None:
            ch._rd.buf.clear()


def _exchange_fd_held(ch, key, plan, root, deadline, cancel):
    """One open, hello, batch and report on ``ch``. None before the send (the channel is retired);
    after it, the same refusals as a path-socket worker."""
    nonce = secrets.token_hex(8)
    try:
        conn = ch.sock()
    except OSError:                             # no fd for a copy here: the worker is fine
        return None
    try:
        # The newline ends any prefix a client killed mid-write left, so the worker skips that
        # line as garbage instead of gluing this open onto it; the same goes for the part of
        # this open a timeout leaves behind.
        _fd_send(conn, {"format": PROTOCOL, "kind": "open", "nonce": nonce}, deadline, lead=b"\n",
                 drain=True, cancel=cancel)
    except _Cancelled:
        # part of the open may have gone out: the next open's leading newline makes it garbage
        raise WorkerCancelled(f"its caller cancelled the plan while resident workflow worker "
                              f"{ch.pid} was busy; nothing was sent")
    except _FdSendFailed as exc:
        if not exc.timed_out:                   # a full buffer is a busy worker, left alone
            ch.retire()
        return None
    # A worker spawned just before this process got its request may still be warming up, or one
    # may still run the plan of a client killed before its report: it reads the open only then.
    # Wait at most half the budget, so a process still has the rest; a worker that does not answer
    # in time is busy, not broken, so it is left alone, and its late hello is a stale line the
    # next exchange skips.
    now = time.monotonic()                      # one reading, so the half is exactly half
    try:
        hello = ch.until(nonce, min(now + (deadline - now) / 2, now + SPAWN_WAIT_S + HELLO_TIMEOUT_S),
                         cancel)
    except _Cancelled:
        raise WorkerCancelled(f"its caller cancelled the plan while resident workflow worker "
                              f"{ch.pid} was busy; nothing was sent")
    except socket.timeout:
        return None
    except OSError:
        ch.retire()
        return None
    if hello.get("format") != PROTOCOL or hello.get("kind") != "hello":
        ch.retire()
        return None
    if hello.get("key") != key:
        # Either its tools changed, and it leaves after this hello by itself, or this process's
        # tools differ from the ones the other clients share it with: never kill it for them.
        return None
    if cancel is not None and cancel():
        raise WorkerCancelled(f"its caller cancelled the plan before resident workflow worker "
                              f"{ch.pid} took it; nothing was sent")
    try:
        _fd_send(conn, {"format": PROTOCOL, "kind": "batch", "key": key, "cwd": root,
                        "plan": plan, "nonce": nonce}, deadline, drain=True)
    except _FdSendFailed as exc:
        if exc.partial:                         # part of the plan reached it: never repeat it
            ch.retire()
            raise WorkerError(f"resident workflow worker {ch.pid} took part of the plan before "
                              f"the write failed ({exc}); the plan is not repeated") from exc
        if not exc.timed_out:
            ch.retire()
        return None                             # nothing sent: a process may run it
    # From here the plan is the worker's: nothing below repeats it.
    try:
        reply = ch.until(nonce, deadline, cancel)
    except _Cancelled:
        ch.retire()
        raise WorkerCancelled(f"resident workflow worker {ch.pid} stopped: its caller "
                              f"cancelled the plan")
    except socket.timeout:
        ch.retire()
        raise WorkerTimeout(f"resident workflow worker {ch.pid} exceeded its budget")
    except OSError as exc:
        ch.retire()
        raise WorkerError(f"resident workflow worker {ch.pid} went away while the plan ran "
                          f"({exc}); the plan is not repeated") from exc
    if reply.get("format") == PROTOCOL and reply.get("kind") == "error":
        ch.retire()
        raise WorkerError(f"resident workflow worker {ch.pid}: {reply.get('error') or 'error'}; "
                          f"the plan is not repeated")
    if (reply.get("format") != PROTOCOL or reply.get("kind") != "report"
            or reply.get("key") != key or not isinstance(reply.get("report"), dict)):
        ch.retire()
        raise WorkerError(_no_report_words(ch.pid, reply, key))
    return reply["report"]


def spawn_fd_workers(count: int, *, root: str, arch: Optional[str] = None,
                     log_dir: Optional[str] = None, idle: float = 3600.0,
                     factory=None, key: Optional[str] = None) -> Optional[str]:
    """Start ``count`` resident workers on socket pairs, warmed for ``arch``, for a process that
    can neither bind nor connect a socket (a jail). -> the ``KBOX_WORKFLOW_FDS`` value naming the
    client ends, which this process and its forks hold (the caller puts it in ``os.environ``), or
    None when none started. Each worker lives in its own session and leaves at EOF, after ``idle``
    seconds without a batch, or when its tools change; ``log_dir`` keeps each one's stderr.

    An optional factory receives (socket_fd, key, idle, log_fd) and returns
    (pid, owned_pidfd), or None. It must bind SIGTERM to complete process-tree
    cleanup before native exit. The caller owns that factory's processes and
    transfers its returned channel descriptors with fd_worker_fds/remap_fd_workers.

    ``key`` is the identity key each worker must compute at its start (serve_fd), for a factory
    whose workers run in an environment other than this process's: a serve's helpers fork from its
    warm parent, whose tool sandbox changed its environment, and a fork of that parent computed the
    key (kernelscope's serve/workflow_workers.py). None, the default, is this process's own key.
    """
    key = identity_key() if key is None else key
    if key is None or count <= 0:
        return None
    from rsi_core.paths import child_pythonpath
    env = dict(os.environ)
    env["PYTHONPATH"] = child_pythonpath(("kerneltools",), env.get("PYTHONPATH", ""))
    env[_MEMBER_ENV] = "1"
    env.pop("KBOX_WORKFLOW_FDS", None)
    parts = []
    for i in range(count):
        try:                                    # the lock the clients take turns on (hold)
            lock_fd, lock_name = tempfile.mkstemp(prefix="kbox-wf-", suffix=".lock")
            os.unlink(lock_name)
        except OSError:
            continue
        mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        log = None
        try:
            log = (open(os.path.join(log_dir, f"fdw{i}.log"), "ab") if log_dir
                   else open(os.devnull, "wb"))
            # -P keeps the worker's directory off sys.path and -s the user's site directory, so a
            # module an op plants in a jail's writable home never runs in a worker that serves later
            # ops; PYTHONPATH above still names this kerneltools, which -I would drop
            pidfd = None
            if factory is not None:
                owned = factory(theirs.fileno(), key, idle, log.fileno())
                if owned is None:
                    mine.close()
                    os.close(lock_fd)
                    continue
                pid, pidfd = owned
            else:
                proc = subprocess.Popen(
                    [sys.executable, "-s", "-P", "-m", WORKER_MODULE, "serve-fd",
                     "--fd", str(theirs.fileno()),
                     "--key", key, "--idle", str(idle)] + (["--warm-arch", arch] if arch else []),
                    cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    pass_fds=(theirs.fileno(),), start_new_session=True)
                pid = proc.pid
        except OSError:
            mine.close()
            os.close(lock_fd)
            continue
        finally:
            theirs.close()
            if log is not None:
                log.close()
        if factory is None:
            with _children_lock:
                _children.append(proc)
        fd = mine.detach()                      # both held for this process's life, and its forks'
        part = (f"{fd}:{pid}:{pidreclaim.start_time(pid)}:{os.fstat(fd).st_ino}:"
                f"{lock_fd}:{os.fstat(lock_fd).st_ino}")
        if pidfd is not None:
            part += ':' + str(pidfd)
        parts.append(part)
    return ",".join(parts) or None


def run_batch(plan: dict, *, root: str, timeout: float,
              spawn: bool = True, cancel=None) -> Optional[dict]:
    """Run a batch within one total budget for identity, spawn, hello and plan.

    A free slot whose worker is up comes first. While this process's own batches hold every live
    worker the batch waits up to ``_live_wait_s()`` for one to free (while a hello timeout of its
    budget is left), then takes the first free slot (spawning there); otherwise it does so at
    once. Return None only before the plan is sent: every slot busy, no worker, or a step that runs
    a verb an app lends the editor, which a worker is not promised (``sass_verbs.needs_lending``).
    A cancel seen before the send raises WorkerCancelled with nothing sent. After send,
    error/malformed/EOF raises WorkerError without replay; timeout or cancellation retires the
    worker group and raises WorkerTimeout or WorkerCancelled.
    """
    owner = serve_mode.local_memo_owner()
    if owner is not None and owner[0] is None:
        return None  # No sole owner can keep a resident helper's private input.
    chans = _fd_channels()
    if (not enabled() and not chans) or not isinstance(plan, dict):
        return None
    if _sass_verbs.needs_lending(plan, root):
        # A worker is promised only the editor's own verbs, not the ones an app lends it (ab), and
        # one identity key covers workers with and without them. So the plan goes to the caller's
        # batch process, which has every verb its entry point lent. Nothing was sent.
        return None
    # The caller's nvdisasm line rides every plan: the resident worker was spawned by some other
    # client and would otherwise run on the spawner's line.
    plan = _stamped(plan)
    # One budget for identity, spawn, hello and plan.
    deadline = time.monotonic() + max(0.05, float(timeout))
    if chans:                                   # inherited workers, never a path socket
        return _run_on_fds(chans, plan, root, deadline, cancel)
    if serve_mode.local_memo_owner() is not None:
        return None  # An owned serve never starts an unowned detached path daemon.
    kd = _key_dir()
    if kd is None:
        return None
    key, d = kd
    warm_arch = _warm_arch_for(plan) if spawn else None
    # A worker taken after the wait still has a full hello timeout of the budget to say hello in.
    wait_until = min(deadline - HELLO_TIMEOUT_S, time.monotonic() + _live_wait_s())
    while True:
        free, busy_live = [], False
        for i in range(_total_slots()):
            with _slot(d, i) as held:
                if held is None:
                    return None                 # the lock file is unusable
                live = _slot_live(d, i)
                if held and live:
                    return _run_held(d, i, key, plan, root, deadline, spawn, warm_arch, cancel)
            if held:
                free.append(i)
            busy_live = busy_live or (live and not held and (d, i) in _session.current().pool_held)
        if not busy_live or time.monotonic() >= wait_until:
            break
        time.sleep(_LIVE_POLL_S)
        if cancel is not None and cancel():
            raise WorkerCancelled("its caller cancelled the plan while it waited for a busy "
                                  "resident workflow worker; nothing was sent")
    for i in free:                              # a cold start: a spawn, or one still warming up
        with _slot(d, i) as held:
            if held is None:
                return None                     # the lock file is unusable
            if held:
                return _run_held(d, i, key, plan, root, deadline, spawn, warm_arch, cancel)
    return None


def _stamped(plan: dict) -> dict:
    """``plan`` with the caller's per-op words a worker spawned by another client cannot know: its
    nvdisasm line (a line the plan sets stays), and whether its steps may fork (fair forks:
    rsi_core.speculate.carrier), the caller's fork words added to the plan's own, so a plan's fields
    never loosen them. None of them is in the worker's identity (identity_key)."""
    prio = (os.environ.get("NVDISASM_PRIORITY") or "").strip().lower()
    if "nvdisasm_priority" not in plan:
        plan = dict(plan, nvdisasm_priority=("interactive" if prio == "interactive"
                                             else "background"))
    from rsi_core import speculate
    words = speculate.carrier(plan)
    if words:
        plan = dict(plan, **words)
    local = serve_mode.local_memo_owner()
    if local is not None:
        plan = dict(plan, local_memo={"directory": local[0], "max_bytes": local[1]})
    return plan


def _run_held(d: Path, i: int, *args) -> Optional[dict]:
    """``_run_on_slot`` with slot ``i`` marked as this session's while it runs."""
    held = _session.current().pool_held
    held.add((d, i))
    try:
        return _run_on_slot(d, i, *args)
    finally:
        held.discard((d, i))


def _key_dir() -> Optional[tuple]:
    """(identity key, its pool directory for this cgroup), created, or None when the pool cannot
    serve. ``k<key16>s<cgroup tag>`` keeps another cgroup's jobs away, so a worker always counts
    against the cgroup it serves; without a readable cgroup it is ``k<key16>``."""
    _reap_children()
    key = identity_key()
    base = pool_dir()
    if key is None or base is None:
        return None
    d = base / _dir_name(key)
    try:
        d.mkdir(exist_ok=True, mode=0o700)
    except OSError:
        return None
    if len(str(d / f"w{_total_slots() - 1}.sock")) > 100:   # sun_path limit
        return None
    return key, d


def _dir_name(key: str) -> str:
    tag = _scope_tag(_own_cgroup())
    return f"k{key[:16]}s{tag}" if tag else f"k{key[:16]}"


@contextlib.contextmanager
def _locked_paths(paths):
    """Acquire a whole nonblocking lock set (``<path>.lock`` each) and release it on every exit:
    None when a lock cannot be opened, False on contention."""
    with contextlib.ExitStack() as stack:
        for path in paths:
            try:
                stack.enter_context(locked(path, mkdir=False, blocking=False))
            except OSError as e:
                yield None if isinstance(e, LockRefused) else False
                return
        yield True


def _slot(d: Path, i: int):
    """Hold slot i, or yield False (busy) / None (unopenable)."""
    return _locked_paths((d / f"w{i}",))


def prewarm(*, root: str, arch: Optional[str] = None,
            count: Optional[int] = None) -> list:
    """Spawn the missing warm-tier workers for ``arch`` without waiting, so the first batch
    after a serve start or a release meets a warmed worker; returns the slots spawned."""
    if not enabled():
        return []
    kd = _key_dir()
    if kd is None:
        return []
    key, d = kd
    want = _warm_workers() if count is None else max(0, int(count))
    spawned: list = []
    for i in range(min(want, _total_slots())):
        with _slot(d, i) as held:
            if held is None:
                break
            if not held:
                continue                        # busy: a worker is there
            conn = _connect(d / f"w{i}.sock", time.monotonic() + 1.0)
            if conn is not None:
                conn.close()                    # alive already
                continue
            if _spawn_in_progress(d, i):
                continue                        # still importing / warming
            if _spawn(d, i, key, root, warm_arch=arch) is not None:
                spawned.append(i)
    return spawned


def _connect(sock_path: Path, deadline: float = float("inf")) -> Optional[socket.socket]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.settimeout(max(0.01, min(2.0, deadline - time.monotonic())))
        s.connect(str(sock_path))
        return s
    except OSError:
        s.close()
        return None


def _no_report_words(pid, reply, key: str = "", death: str = "") -> str:
    """Words for a worker that took a plan and sent no report, naming the case."""
    if not reply:
        why = ("closed the connection without a report (it exited or was "
               "killed while the plan ran)") + (f"; {death}" if death else "")
    elif reply.get("format") != PROTOCOL or reply.get("kind") != "report":
        why = f"answered {reply.get('kind') or 'something'} that is not a report"
    elif reply.get("key") != key:
        why = "answered a report for another key"
    else:
        why = "answered a report with no report body"
    return (f"resident workflow worker {pid} {why}; the plan is not repeated")


def _exit_words(status: int) -> str:
    """A wait status as words: "exit 1", "signal 11 (SIGSEGV)"."""
    if os.WIFSIGNALED(status):
        sig = os.WTERMSIG(status)
        with contextlib.suppress(ValueError):
            return f"signal {sig} ({signal.Signals(sig).name})"
        return f"signal {sig}"
    return f"exit {os.WEXITSTATUS(status)}" if os.WIFEXITED(status) else f"status {status}"


def _log_tail(log: Path, lines: int = 3, cap: int = 400) -> str:
    try:
        with open(log, "rb") as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - 4096))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    tail = " | ".join([s.strip() for s in text.splitlines() if s.strip()][-lines:])
    return tail[-cap:]


def _death_words(status: Optional[int], sock_path: Path) -> str:
    """How a silent child worker ended, if known, and its log's end."""
    parts = [f"it ended with {_exit_words(status)}"] if status is not None else []
    tail = _log_tail(sock_path.with_suffix(".log"))
    if tail:
        parts.append(f"its log ({sock_path.with_suffix('.log')}) ends: {tail}")
    return "; ".join(parts)


def _retire(conn: Optional[socket.socket], sock_path: Path) -> Optional[int]:
    """Kill the worker behind ``conn`` by the kernel's peer pid (never a number it wrote), with
    its whole process group, and remove the socket. Returns the wait status of a child that had
    already died before the kill, else None."""
    pid = _peer_pid(conn) if conn is not None else None
    ended = None
    if pid is not None:
        # A worker is a session leader; anything else is not ours. Read the pgid before the reap: a
        # reaped leader has none, and its children would outlive the retire.
        try:
            leader = os.getpgid(pid) == pid
        except OSError:
            leader = False
        with contextlib.suppress(OSError):
            done, status = os.waitpid(pid, os.WNOHANG)
            if done == pid:
                ended = status
        if leader:
            with contextlib.suppress(OSError):
                pidreclaim.signal_group(pid, signal.SIGKILL)
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            try:
                done, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                break                           # not our child: nothing to reap
            if done == pid:
                break
            time.sleep(0.02)
    for path in (sock_path, sock_path.with_suffix(".pid")):
        with contextlib.suppress(OSError):
            path.unlink()
    return ended


@contextlib.contextmanager
def _dir_held(other: Path):
    """Hold every slot lock together while checking/removing a directory."""
    with _locked_paths(sorted(p.with_suffix("") for p in other.glob("w*.lock"))) as held:
        yield bool(held)


def _dir_in_use(other: Path) -> bool:
    """Live: a held slot lock, a connectable socket, or a live worker in a pid file."""
    with _dir_held(other) as held:
        if not held:
            return True
        return _dir_has_worker(other)


def _dir_has_worker(other: Path) -> bool:
    for sock in other.glob("w*.sock"):
        c = _connect(sock, time.monotonic() + 1.0)
        if c is not None:
            c.close()
            return True
    for pid_file in other.glob("w*.pid"):
        try:
            if _is_pool_worker(int(pid_file.read_text())):
                return True
        except (OSError, ValueError):
            continue
    return False


def _prune_stale_dirs(base: Path, keep: Path) -> None:
    """Remove identity dirs with no live worker (older than two minutes), with every slot lock
    held so no client can take a slot between the check and the removal."""
    now = time.time()
    for other in base.glob("k*"):
        if other == keep or not other.is_dir():
            continue
        try:
            if now - other.stat().st_mtime < _STALE_DIR_AGE_S:
                continue
            with _dir_held(other) as held:
                if held and not _dir_has_worker(other):
                    shutil.rmtree(other, ignore_errors=True)
        except OSError:
            continue


_SLOT_LOG_KEEP_BYTES = 1 << 20


def _open_slot_log(path: Path):
    """Appended across spawns so a dead worker's last words reach the client; one
    rotation bounds it."""
    with contextlib.suppress(OSError):
        if path.stat().st_size > _SLOT_LOG_KEEP_BYTES:
            os.replace(path, path.with_name(path.name + ".1"))
    log = open(path, "ab")
    log.write(f"--- spawn {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
              f"by pid {os.getpid()}\n".encode())
    log.flush()
    return log


def _spawn(d: Path, i: int, key: str, root: str,
           warm_arch: Optional[str] = None) -> Optional[subprocess.Popen]:
    """Start a worker on slot ``i``; its pid file lets other clients see a live spawn."""
    sock_path = d / f"w{i}.sock"
    with contextlib.suppress(OSError):
        sock_path.unlink()
    try:
        log = _open_slot_log(d / f"w{i}.log")
    except OSError:
        return None
    # The worker is library-only (-m kerneltools.workflow_pool), so it must import this kerneltools, not
    # one an ambient PYTHONPATH names first; a worker that resolved another checkout answers a
    # different key. The library never resolves an app package, not even for a child's path.
    from rsi_core.paths import child_pythonpath
    env = dict(os.environ)
    env["PYTHONPATH"] = child_pythonpath(("kerneltools",), env.get("PYTHONPATH", ""))
    # A pool process, never an owner (_owners).
    env[_MEMBER_ENV] = "1"
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", WORKER_MODULE, "serve",
             "--socket", str(sock_path), "--key", key,
             "--idle", str(_slot_idle_s(i)),
             "--pressure-grace", str(_slot_pressure_grace_s(i))]
            + (["--warm-arch", str(warm_arch)] if warm_arch else []),
            cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log,
            stderr=log, start_new_session=True, close_fds=True)
    except OSError:
        return None
    finally:
        log.close()
    with _children_lock:
        _children.append(proc)
    with contextlib.suppress(OSError):
        (d / f"w{i}.pid").write_text(str(proc.pid))
    with contextlib.suppress(OSError):
        _prune_stale_dirs(d.parent, d)
    return proc


def _hello(rd: _Lines, deadline: float = float("inf")) -> Optional[dict]:
    try:
        h = rd.line(min(deadline, time.monotonic() + HELLO_TIMEOUT_S))
    except OSError:                             # timeout, reset: not a worker
        return None
    if not h or h.get("format") != PROTOCOL or h.get("kind") != "hello":
        return None
    return h


def _run_on_slot(d: Path, i: int, key: str, plan: dict, root: str,
                 deadline: float, spawn: bool,
                 warm_arch: Optional[str] = None, cancel=None) -> Optional[dict]:
    sock_path = d / f"w{i}.sock"
    spawned = False
    for _attempt in range(3):
        conn = _connect(sock_path, deadline)
        if conn is None:
            # One fresh spawn per attempt series, unless a spawn on this slot is still warming up:
            # then wait for its socket.
            if not spawn or spawned:
                return None
            proc = None
            if not _spawn_in_progress(d, i):
                proc = _spawn(d, i, key, root, warm_arch)
                if proc is None:
                    return None
                spawned = True
            # Wait while the spawn is alive: ours by its Popen, another client's by its pid file.
            until = min(deadline, time.monotonic() + SPAWN_WAIT_S)
            died = False
            while conn is None and time.monotonic() < until:
                if (proc.poll() is not None if proc is not None
                        else not (sock_path.exists()
                                  or _spawn_in_progress(d, i))):
                    died = True
                    break
                time.sleep(0.05)
                conn = _connect(sock_path, deadline)
            if conn is None:
                if died and not spawned:
                    continue                    # theirs died: spawn our own
                return None
        with conn:
            rd = _Lines(conn)
            hello = _hello(rd, deadline)
            if hello is None:
                _retire(conn, sock_path)
                continue                        # a stale or foreign socket
            if hello.get("key") != key:
                # Its tools changed underneath it, or another identity: retire it and spawn once.
                _retire(conn, sock_path)
                continue
            pid = _peer_pid(conn)
            if cancel is not None and cancel():
                raise WorkerCancelled(f"its caller cancelled the plan before resident workflow "
                                      f"worker {pid} took it; nothing was sent")
            try:
                _send_line(conn, {"format": PROTOCOL, "kind": "batch",
                                  "key": key, "cwd": root, "plan": plan})
            except OSError:
                _retire(conn, sock_path)
                return None                     # nothing sent: a process may run it
            # From here the plan is the worker's: nothing below repeats it.
            try:
                reply = _reply(rd, deadline, cancel)
            except _Cancelled:
                _retire(conn, sock_path)
                raise WorkerCancelled(
                    f"resident workflow worker {pid} stopped: its caller "
                    f"cancelled the plan")
            except socket.timeout:
                _retire(conn, sock_path)
                raise WorkerTimeout(
                    f"resident workflow worker {pid} exceeded its budget")
            except OSError as exc:
                _retire(conn, sock_path)
                raise WorkerError(
                    f"resident workflow worker {pid} went away while the "
                    f"plan ran ({exc}); the plan is not repeated") from exc
            if (isinstance(reply, dict) and reply.get("format") == PROTOCOL
                    and reply.get("kind") == "error"):
                _retire(conn, sock_path)
                raise WorkerError(
                    f"resident workflow worker {pid}: "
                    f"{reply.get('error') or 'error'}; the plan is not "
                    f"repeated")
            if (not reply or reply.get("format") != PROTOCOL
                    or reply.get("kind") != "report"
                    or reply.get("key") != key
                    or not isinstance(reply.get("report"), dict)):
                ended = _retire(conn, sock_path)
                raise WorkerError(_no_report_words(
                    pid, reply, key, _death_words(ended, sock_path) if not reply else ""))
            return reply["report"]
    return None


# The identity key, the scope and the worker loops moved to _workflow_pool_identity, _scope and
# _serve. Each forwarder below keeps its name a patch target here: this module, outside callers and
# the moved code (through _wp()) all call it by this module, so a test's patch reaches them all.
def _scan(*args, **kwargs):
    return _wpi._scan(*args, **kwargs)

def _dir_sig(*args, **kwargs):
    return _wpi._dir_sig(*args, **kwargs)

def _scanned_env_names(*args, **kwargs):
    return _wpi._scanned_env_names(*args, **kwargs)

def _env_names_of(*args, **kwargs):
    return _wpi._env_names_of(*args, **kwargs)

def _code_trees(*args, **kwargs):
    return _wpi._code_trees(*args, **kwargs)

def fix_server_trees(*args, **kwargs):
    return _wpi.fix_server_trees(*args, **kwargs)

def walk_server_trees(*args, **kwargs):
    return _wpi.walk_server_trees(*args, **kwargs)

def _stat_key(*args, **kwargs):
    return _wpi._stat_key(*args, **kwargs)

def identity_key(*args, **kwargs):
    return _wpi.identity_key(*args, **kwargs)

def pool_dir(*args, **kwargs):
    return _wps.pool_dir(*args, **kwargs)

def enabled(*args, **kwargs):
    return _wps.enabled(*args, **kwargs)

def _memory_pressed(*args, **kwargs):
    return _wps._memory_pressed(*args, **kwargs)

def _total_slots(*args, **kwargs):
    return _wps._total_slots(*args, **kwargs)

def capacity(*args, **kwargs):
    return _wps.capacity(*args, **kwargs)

def _is_pool_worker(*args, **kwargs):
    return _wps._is_pool_worker(*args, **kwargs)

def _own_cgroup(*args, **kwargs):
    return _wps._own_cgroup(*args, **kwargs)

def _cgroup_ns(*args, **kwargs):
    return _wps._cgroup_ns(*args, **kwargs)

def _peer_gone(*args, **kwargs):
    return _wpv._peer_gone(*args, **kwargs)

def _run_watched(*args, **kwargs):
    return _wpv._run_watched(*args, **kwargs)

def serve_fd(*args, **kwargs):
    return _wpv.serve_fd(*args, **kwargs)

def serve(*args, **kwargs):
    return _wpv.serve(*args, **kwargs)

def main(*args, **kwargs):
    return _wpv.main(*args, **kwargs)

from . import _workflow_pool_identity as _wpi  # noqa: E402
from . import _workflow_pool_scope as _wps  # noqa: E402
from . import _workflow_pool_serve as _wpv  # noqa: E402
from ._workflow_pool_identity import (  # noqa: E402, F401
    _DATA_SUFFIXES,
    _ENV_CACHE_NAMES,
    _ENV_NAMES_KEEP,
    _Listings,
    _OWNED_PER_CHECK,
    _WALKING,
    _Yield,
    _bundle_paths,
    _check,
    _content_key,
    _covered_paths,
    _env_paths,
    _env_signature,
    _link_row,
    _listing,
    _owned_in_server_trees,
    _records,
    _resolves_to,
    _rsi_core_dirs,
    _site_paths,
    _stat_sig,
    preload_git_identity,
)
from ._workflow_pool_scope import (  # noqa: E402, F401
    WORKER_MODULE,
    _HELPER_MARK,
    _MEMBER_ENV,
    _MEMBER_MARK,
    _PRESSURE_SHARE,
    _SCOPED_DIR_RE,
    _SLOT_GB_DEFAULT,
    _WARM_PRESSURE_GRACE_S,
    _WORKER_MODULES,
    _WORKER_MODULE_BYTES,
    _Scope,
    _cgroup_pids,
    _container_limit,
    _cubin_arch,
    _env_float,
    _env_int,
    _idle_s,
    _live_wait_s,
    _memory_slots,
    _owners,
    _plan_arch,
    _proc_state,
    _read_file,
    _scope_tag,
    _slot_gb,
    _slot_idle_s,
    _slot_live,
    _slot_pressure_grace_s,
    _spawn_in_progress,
    _tier_counts,
    _warm_arch_for,
    _warm_idle_s,
    _warm_workers,
    _workers_cap,
)
from ._workflow_pool_serve import (  # noqa: E402, F401
    _SASS_CLIENT_MODULE,
    _die_with_group,
    _drop_other_arches,
    _fd_batch,
    _rss_mb,
    _serve_one,
    _warm_up,
)

if __name__ == "__main__":
    # A worker runs this module as __main__ (-m WORKER_MODULE). The moved code finds it by that name
    # (_wp), so it is registered there, and the worker serves on this one copy instead of a second.
    sys.modules.setdefault(WORKER_MODULE, sys.modules[__name__])
    sys.exit(main())
