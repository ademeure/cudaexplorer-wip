"""Lane workers forked from one warm process (the zygote) instead of spawned cold.

A spawned lane worker starts a new interpreter, imports the serve and loads the scheduler, the
inline-SASS engine and ktime's tables by itself: 5-9 s of wall time and as much CPU each, and a
kernel's first open starts several (its artifact, project, misc and dump lanes). Its first editing
op also pays whatever load its prewarm had not finished. The zygote is spawned once per serve,
warms the way a worker does, joins every thread it started, and then forks each new worker from
that warm, single-threaded state. It forks through multiprocessing's fork context, so the child
runs the bootstrap a forked Process runs. A forked worker is running in under 0.1 s, its warm
pages are shared copy-on-write, and its own prewarm finds the loads done.

Where the serve warms more than its own arch (extra_archs), the first parent it starts loads one arch
alone, the arch of the workspace's newest inline-SASS kernel (partial_arch), so it is ready sooner. Once
the serve is quiet it starts a successor that loads every arch, and forks from that one once it is ready;
the first leaves once no worker it forked is alive (replace_partial). A parent never forks while it warms,
and once ready it loads no engine: the one thing it still reads is the fleet's row evidence its warm-up
skipped while the front baked it, once, on its one thread, before the first fork after that bake
(_read_skipped_rows, about 0.5 s), so a fork is answered at once and never from a half-loaded engine.

The zygote is the worker's parent, so it reaps the worker and writes its exit status on a pipe
that the serve reads. The serve holds a pidfd of each worker, so it signals the process itself and
never a pid the system reused. A worker is forked only while the serve's environment, sys.path and
interpreter are the ones the zygote imported under, because modules read some of them at import.
Owner/shared workers may spawn while that parent warms. Personal backends fork their own confined parent before threads start and always
fork workers from it; a missing safe warm parent refuses the operation.
"""
from __future__ import annotations

import atexit
import contextlib
import errno
import fcntl
import gc
import hashlib
import json
import multiprocessing
import os
import re
import resource
import select
import signal
import socket
import stat
import struct
import sys
import threading
from rsi_core import forksafe
import time
import weakref
from multiprocessing import reduction
from multiprocessing.connection import Connection, wait as _conn_wait
from typing import Any, Callable, List, Optional, Sequence, Tuple

from rsi_core import fdpull, fdwait, pidfd as _pidfd, proc as _proc

from . import person_view

#: The largest message a parent reads from a process it started (wire_recv).
WIRE_MAX_BYTES = 1 << 20


class WireRefused(ValueError):
    """A message from a child process that is not plain JSON within WIRE_MAX_BYTES."""


class WireBlocked(WireRefused):
    """A message the other end did not take in time. ``started`` says whether part of it went
    out, which leaves the stream mid-message, so the connection must close."""

    def __init__(self, message, started):
        super().__init__(message)
        self.started = started


def _ready(fd: int, event: int, timeout: Optional[float]) -> bool:
    """Whether ``fd`` is ready for ``event`` (POLLIN or POLLOUT), or hung up or failed, so the read
    or write that follows answers rather than blocks, within ``timeout`` s (None: wait). poll, not
    select, because a busy front's descriptors pass select's FD_SETSIZE (1024), where select
    raises ValueError and would leave a reply unread on the channel (rsi_core.fdwait)."""
    return bool(fdwait.ready([fd], event, timeout))


def send_frame(conn, data, timeout=None) -> None:
    """Write ``data`` as one multiprocessing.Connection frame (a 4-byte big-endian length, then
    the bytes) to ``conn``, whole within ``timeout`` seconds (None waits), else raise
    :class:`WireBlocked` by name: a parent's send to a child that stops reading must not block
    the parent. The writes do not block, so a deadline holds however large ``data`` is: the descriptor is
    non-blocking for the send, and blocking again after it if it was, since macOS blocks a send on a blocking
    socket whose peer reads nothing, MSG_DONTWAIT or not."""
    frame = memoryview(struct.pack("!i", len(data)) + bytes(data))
    deadline = None if timeout is None else time.monotonic() + timeout
    sent = 0
    blocking = os.get_blocking(conn.fileno())
    os.set_blocking(conn.fileno(), False)
    try:
        with socket.fromfd(conn.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            while sent < len(frame):
                try:
                    sent += stream.send(frame[sent:], socket.MSG_DONTWAIT)
                    continue
                except BlockingIOError:
                    pass
                left = None if deadline is None else max(0.0, deadline - time.monotonic())
                if not _ready(stream.fileno(), select.POLLOUT, left):
                    raise WireBlocked(f"wire_send_timeout: the other end took no {len(frame)}-byte "
                                      f"message within {timeout:g} s", started=sent > 0)
    finally:
        os.set_blocking(conn.fileno(), blocking)


def _send_fds(stream, fds: list, timeout: float) -> None:
    """multiprocessing.reduction.sendfds within ``timeout`` s, else WireBlocked: the socket must take the message,
    and the receiver's acknowledgement must come where multiprocessing waits for one (reduction.ACKNOWLEDGE, which
    later Pythons set on Linux too; a Python without the name acknowledges, as _recv_fds reads it), which
    reduction.sendfds waits for without a limit."""
    import array
    deadline = time.monotonic() + timeout
    if not _ready(stream.fileno(), select.POLLOUT, timeout):
        raise WireBlocked(f"wire_send_timeout: the other end took no descriptors within {timeout:g} s", started=False)
    stream.sendmsg([bytes([len(fds) % 256])], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))])
    if getattr(reduction, "ACKNOWLEDGE", True):
        left = max(0.0, deadline - time.monotonic())
        if not _ready(stream.fileno(), select.POLLIN, left) or stream.recv(1) != b"A":
            raise WireBlocked(f"wire_send_timeout: no acknowledgement of the descriptors within {timeout:g} s",
                              started=True)


def _ready_report(msg) -> bool:
    """Whether ``msg`` is a warm parent's ready report: ["ready", seconds, its sys.path, and
    optionally its public files and peak RSS]. Anything else retires it as a failed warm-up."""
    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return (isinstance(msg, list) and 3 <= len(msg) <= 5 and msg[0] == "ready" and number(msg[1])
            and all(isinstance(m, list) and all(isinstance(p, str) for p in m) for m in msg[2:4])
            and (len(msg) < 5 or number(msg[4])))


def wire_send(conn, value, timeout=None) -> None:
    """Send ``value`` as JSON, the one form a parent reads from a process it started
    (:func:`wire_recv`). A pickle would run whatever code it names in the parent, and the front
    runs outside every person's jail."""
    send_frame(conn, json.dumps(value, separators=(",", ":")).encode(), timeout)


def wire_recv(conn, limit: int = WIRE_MAX_BYTES, timeout: float = 30.0):
    """The JSON value the other end sent with :func:`wire_send`, as data: lists, dicts, strings,
    numbers. A message that is not whole within ``timeout`` seconds, longer than ``limit`` bytes,
    or not JSON raises :class:`WireRefused` by name. The caller then closes the connection, whose
    stream may stop mid-message. The whole message has one deadline, so a child that sends part of
    one and stalls holds its parent no longer than that."""
    fd, deadline = conn.fileno(), time.monotonic() + timeout

    def read(n):
        parts = []
        while n:
            left = max(0.0, deadline - time.monotonic())
            if not _ready(fd, select.POLLIN, left):
                raise WireRefused(f"wire_message_timeout: a child's message was not whole within "
                                  f"{timeout:g} s")
            part = os.read(fd, n)
            if not part:
                raise EOFError("the child closed its end mid-message")
            parts.append(part)
            n -= len(part)
        return b"".join(parts)
    # multiprocessing.Connection's frame: a 4-byte big-endian length, -1 for a longer one
    size = struct.unpack("!i", read(4))[0]
    if size < 0 or size > limit:
        raise WireRefused(f"wire_message_too_large: a child's message is over {limit} bytes")
    data = read(size)
    try:
        return json.loads(data)
    except (ValueError, RecursionError):
        raise WireRefused(f"wire_message_malformed: a child sent {len(data)} bytes that are not "
                          f"JSON, such as a pickle, which is never read") from None

# a fork round trip is milliseconds; past this the zygote is taken for hung and retired
_FORK_REPLY_S = 10.0
#: how long the front waits for a personal warm parent started from its copy of the interpreter to make its
#: first ctypes callback before the copy's name goes (_ExecParent); it takes about a tenth of a second
PRIMED_WAIT_S = 10.0
# a warm-up thread still running this long after the warm-up is one the zygote cannot fork past. The scheduler's
# prewarm of a second preset can outlast 120 s on a busy box with its fast-load cache cold, which failed the warm
# template on the host and leaves the people's serves cold: waiting longer only keeps the template warming,
# while a person's start falls back to the cold one after people.WARM_WAIT_S
_THREAD_JOIN_S = 600.0
_STATUS = struct.Struct("i")
# The warm-up's phase ends, as (name, time.monotonic()) in order. _zygote_main says the seconds of each phase in one
# stderr line, so a slow warm-up names the phase that took its time.
_WARM_MARKS: list = []


def _mark(phase: str) -> None:
    """End the warm-up's current phase, which is called ``phase``."""
    _WARM_MARKS.append((phase, time.monotonic()))


def _phase_line(t0: float, marks, end: float) -> str:
    """Each phase from ``t0`` to ``end`` with its seconds, in order: "load 1.2 s, scheduler:sm_120a 9.9 s, ...".
    The time after the last mark is "rest"."""
    parts, last = [], t0
    for phase, at in marks:
        parts.append(f"{phase} {at - last:.1f} s")
        last = at
    parts.append(f"rest {end - last:.1f} s")
    return ", ".join(parts)


def enabled() -> bool:
    return os.environ.get("KSCOPE_WORKER_ZYGOTE", "1").strip().lower() not in (
        "0", "false", "no", "off")


def _env_key() -> str:
    """What a forked worker shares with the zygote that a spawned one would read afresh: the
    environment and the interpreter. sys.path is checked apart (Zygote._path_ok)."""
    blob = repr((sorted(os.environ.items()), sys.executable, sys.flags))
    return hashlib.sha256(blob.encode("utf-8", "surrogateescape")).hexdigest()


def _readable(fd: int, timeout: Optional[float]) -> bool:
    """Is ``fd`` readable (or hung up) within ``timeout`` s (None: wait)? poll, not select:
    a busy serve's descriptors pass select's FD_SETSIZE (1024) (rsi_core.fdwait)."""
    try:
        return fdwait.readable(fd, timeout)
    except (OSError, ValueError):
        return True


def _pipe_descriptors():
    """Public/bootstrap pipe ends that a later private fork has no reason to inherit."""
    descriptors = []
    for name in os.listdir('/proc/self/fd'):
        fd = int(name)
        if fd < 3:
            continue
        try:
            if os.readlink('/proc/self/fd/' + name).startswith('pipe:'):
                descriptors.append(fd)
        except FileNotFoundError:
            pass
    return descriptors


class FdSlot:
    """Stands in, in a forked worker's arguments, for the ``index``-th descriptor sent with it."""

    def __init__(self, index: int):
        self.index = index


class ForkedWorker:
    """The part of multiprocessing.Process that the lane pool calls (pid, is_alive, join,
    terminate, kill, exitcode, close), for a worker the zygote forked."""

    def __init__(self, pid: int, status_fd: int, parent: Optional[int] = None, *, personal=False):
        self.pid = pid
        self.parent = parent                   # the zygote's pid, which reaps it
        self.personal = personal
        self._status = status_fd
        self._pidfd = _pidfd.PidFd(pid).detach()
        self._exitcode: Optional[int] = None
        self._exited = False
        self._lock = threading.Lock()

    def _own_pidfd(self) -> Optional[_pidfd.PidFd]:
        """A copy of the pidfd (os.dup, taken under _lock) for one wait, which the caller closes; None once close()
        let it go. A wait can block, so it never holds _lock, and the copy keeps another thread's close() from
        letting the number be reused under it."""
        with self._lock:
            return None if self._pidfd < 0 else _pidfd.PidFd.from_fd(os.dup(self._pidfd), self.pid)

    def _poll_held(self, timeout: Optional[float]) -> bool:
        """_wait's way when the pidfd cannot be copied: poll the handle's own pidfd under _lock, 50 ms at a time so a
        close() on another thread never waits long, until it shows an exit (True) or ``timeout`` runs out (False).
        A worker is never taken for exited only because no descriptor was free."""
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                if self._pidfd < 0:
                    return True
                if _pidfd.PidFd.from_fd(self._pidfd, self.pid, own=False).poll_exit(0):
                    return True
            if end is not None and time.monotonic() >= end:
                return False
            time.sleep(0.05 if end is None else max(0.0, min(0.05, end - time.monotonic())))

    def _wait(self, timeout: Optional[float]) -> bool:
        """Has the worker exited, waiting at most ``timeout`` s (None: until it does)?"""
        if self._exited:
            return True
        try:
            pidfd = self._own_pidfd()
        except OSError:                        # no descriptor free for the copy (EMFILE, ENFILE)
            if not self._poll_held(timeout):
                return False
        else:
            if pidfd is None:                  # closed: retired already
                return True
            with pidfd:
                if not pidfd.poll_exit(timeout):
                    return False
        with self._lock:
            if not self._exited:
                self._exitcode = self._read_status()
                self._exited = True
        return True

    def _read_status(self, wait_s: float = 2.0) -> Optional[int]:
        """The exit status the zygote writes once it reaps the worker, waiting ``wait_s`` for it; None when the
        zygote is gone, so nobody can tell, or has not written it yet (exitcode reads again)."""
        try:
            data = os.read(self._status, _STATUS.size) if _readable(self._status, wait_s) else b""
        except (OSError, ValueError):
            data = b""
        return _STATUS.unpack(data)[0] if len(data) == _STATUS.size else None

    @property
    def exitcode(self) -> Optional[int]:
        self._wait(0)
        if self._exited and self._exitcode is None and self._status >= 0:
            # its parent was busy (a fork) past _read_status's 2 s: the status may have come since
            with self._lock:
                if self._exitcode is None and self._status >= 0:
                    self._exitcode = self._read_status(0.0)
        return self._exitcode

    def is_alive(self) -> bool:
        return not self._wait(0)

    def join(self, timeout: Optional[float] = None) -> None:
        self._wait(timeout)

    def _signal(self, sig: int) -> None:
        # under _lock, which close() takes to let the pidfd go, so the number signalled is still this worker's;
        # a pidfd signal never blocks
        with self._lock:
            try:
                _pidfd.PidFd.from_fd(self._pidfd, self.pid, own=False).send_signal(sig)
            except (ProcessLookupError, OSError, ValueError):
                pass                              # exited (and maybe reaped) already, or closed

    def terminate(self) -> None:
        self._signal(signal.SIGTERM)

    def kill(self) -> None:
        self._signal(signal.SIGKILL)

    def close(self) -> None:
        # under _lock, and the descriptors cleared before they are closed, so exitcode's read of _status under the
        # same lock never reads a number that another thread's open has reused meanwhile
        with self._lock:
            fds, self._pidfd, self._status = (self._pidfd, self._status), -1, -1
        for fd in fds:
            if fd < 0:
                continue
            try:
                os.close(fd)
            except OSError:
                pass

    def __del__(self):
        if getattr(self, "_pidfd", -1) >= 0:
            self.close()


# The interpreter's own names, each by its full name (python3.12 --help-env, and what 3.13 adds), so a
# person's process starts as the serve's interpreter does and a PYTHON_* name an operator invents stays out
_INTERPRETER_NAMES = frozenset({
    "PYTHONSTARTUP", "PYTHONPATH", "PYTHONHOME", "PYTHONPLATLIBDIR", "PYTHONCASEOK", "PYTHONIOENCODING",
    "PYTHONHASHSEED", "PYTHONMALLOC", "PYTHONCOERCECLOCALE", "PYTHONBREAKPOINT", "PYTHONDEBUG", "PYTHONDEVMODE",
    "PYTHONDONTWRITEBYTECODE", "PYTHONFAULTHANDLER", "PYTHONINSPECT", "PYTHONINTMAXSTRDIGITS",
    "PYTHONNODEBUGRANGES", "PYTHONNOUSERSITE", "PYTHONOPTIMIZE", "PYTHONPERFSUPPORT", "PYTHONPROFILEIMPORTTIME",
    "PYTHONPYCACHEPREFIX", "PYTHONSAFEPATH", "PYTHONTRACEMALLOC", "PYTHONUNBUFFERED", "PYTHONUTF8",
    "PYTHONVERBOSE", "PYTHONWARNDEFAULTENCODING", "PYTHONWARNINGS", "PYTHON_BASIC_REPL", "PYTHON_COLORS",
    "PYTHON_CPU_COUNT", "PYTHON_FROZEN_MODULES", "PYTHON_GIL", "PYTHON_HISTORY", "PYTHON_JIT",
    "PYTHON_PERF_JIT_SUPPORT"})
# The locale's categories, which the C library, Python and the host compiler read, each by its full name
_LOCALE_NAMES = frozenset({"LC_ALL", "LC_ADDRESS", "LC_COLLATE", "LC_CTYPE", "LC_IDENTIFICATION",
                           "LC_MEASUREMENT", "LC_MESSAGES", "LC_MONETARY", "LC_NAME", "LC_NUMERIC", "LC_PAPER",
                           "LC_TELEPHONE", "LC_TIME"})


# The certificate settings the HTTP clients read, which cross as they are, like every proxy setting
# (network_name), so a person's KernelBox calls take the serve's way
_CA_NAMES = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")
# What a person's fork says when the proxy the serve reaches the people's KernelBox through could
# not cross (person_proxy_refusal)
PROXY_CREDENTIALS = ("GPU runs aren't available to guests on this server: the proxy to their KernelBox "
                     "carries credentials, which never reach a guest's process")
PROXY_UNCHECKED = ("GPU runs aren't available to guests on this server: a proxy setting on the way to "
                   "their KernelBox holds a query, a fragment, a control character or credentials in "
                   "NO_PROXY, which a guest's process does not get")
PROXY_HINT = ("Its operator can give the guests' KernelBox a proxy that needs no credentials, or reach it "
              "without one by naming its host in NO_PROXY")
# [(reason, hint)] when this warm parent's forks are GPU-off for their proxy (_exec_parent_main)
_PROXY_REFUSED: list = []


def _printable(value) -> bool:
    return isinstance(value, str) and not any(ord(c) < 32 or ord(c) == 127 for c in value)


# The proxy names httpx reads, in any case: the http, https, all and no entries of
# urllib.request.getproxies_environment's table (httpx._utils.get_environment_proxies). Another
# ``*_proxy`` name never changes its way, so it does not cross.
_PROXY_KEYS = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


def network_name(name: str) -> bool:
    """Whether a name is one the HTTP clients read for their way to a host: a proxy name httpx
    reads (_PROXY_KEYS) in any case, REQUEST_METHOD, which turns HTTP_PROXY off there, and the
    certificate settings."""
    return name.lower() in _PROXY_KEYS or name == "REQUEST_METHOD" or name in _CA_NAMES


def proxy_withheld(name: str, value) -> bool:
    """Whether a proxy setting stays out of a person's environment: one with credentials (any "@"),
    a query or a fragment, which may carry a token, or a control character, no_proxy included,
    whose URL-form entries may hold any of these too. The other network names cross as they are."""
    return name.lower() in _PROXY_KEYS and (any(c in str(value) for c in "@?#") or not _printable(value))


def person_proxy_refusal() -> Optional[tuple]:
    """(reason, hint) when the proxy this serve's HTTP client takes to the people's KernelBox
    (KSCOPE_PERSONAL_KBOX_URL) stays out of a person's environment (proxy_withheld), so a person's
    forks are GPU-off with these words (person_kernelbox) rather than reaching it another way; else
    None. It reads this process's own environment, as the serve's calls do."""
    url = str(os.environ.get("KSCOPE_PERSONAL_KBOX_URL") or "").strip()
    if not url:
        return None
    if any(n.lower() == "no_proxy" and proxy_withheld(n, v) for n, v in os.environ.items()):
        # a withheld bypass list may be what takes the serve around a proxy: refuse rather than guess
        return PROXY_UNCHECKED, PROXY_HINT
    from rsi_core import mcp
    try:
        proxy = mcp.route_proxy(url)
    except Exception:                               # noqa: BLE001 - httpx cannot say its way here
        # so a withheld proxy may be the way: refuse rather than guess (root AGENTS.md, "What breaks the product")
        if any(proxy_withheld(n, v) for n, v in os.environ.items()):
            return PROXY_UNCHECKED, PROXY_HINT
        return None
    # Every network setting but the withheld proxies crosses as it is, so dropping a value that is
    # not this route's proxy cannot change which proxy wins, and only a withheld winner changes the way.
    if proxy is None or not proxy_withheld("https_proxy", proxy):
        return None
    return (PROXY_CREDENTIALS if "@" in proxy else PROXY_UNCHECKED), PROXY_HINT


def person_environment(environ) -> dict:
    """The environment the personal warm parent starts with, and so every person's process forked
    from it. Crossing is opt-in: it keeps the names the env registry
    marks as read by a person's process (rsi_core.env.Var.personal), the toolchain's fixed names
    (rsi_core.proc.TOOL_ENV_ALLOW) but the Modal client's, the interpreter's and the locale's own
    (_INTERPRETER_NAMES, _LOCALE_NAMES), and the proxy and certificate settings as they are
    (network_name) but a proxy that may carry a credential (proxy_withheld). Nothing else crosses,
    whatever its name or value, so the root's KernelBox names, the people's KernelBox token, the
    door's key and agent table and a secret in any other name stay in the serve, and discovery is
    off. The warm parent therefore holds no secret, nor does the guest serve forked from it for
    visitors (serve/guests.py). A backend takes its principal on its front's word
    (people.person_actor), its own person's agents (people.person_agents), the people's KernelBox
    (people_kbox) and the page's links (people.public_links) from its start config, so it needs the
    door's key, the agents' table, the people's token and the links' variables for nothing."""
    from rsi_core.env import registry
    from rsi_core.proc import TOOL_ENV_ALLOW
    kept = {name for name, var in registry().items() if var.personal}
    # MODAL_CONFIG_PATH and the profile and environment it is read with point at the operator's
    # Modal credential file, and a person's process runs no Modal client
    kept |= {name for name in TOOL_ENV_ALLOW if not name.startswith("MODAL_")}
    kept |= _INTERPRETER_NAMES | _LOCALE_NAMES
    env = {k: v for k, v in environ.items()
           if (not proxy_withheld(k, v) if network_name(k) else k in kept)}
    env["KBOX_MCP_DISCOVER"] = "0"
    # A person's process opens no UDP socket (personal_backend.syscall_filter), so glibc asks the
    # resolver over TCP, on the port personal_backend.kernelbox_reach grants for a named KernelBox
    env["RES_OPTIONS"] = "use-vc"
    return env


class _ExecParent:
    """The personal warm parent, started as a new interpreter with person_environment, since a
    multiprocessing spawn always passes the serve's own environment and changing that around the
    spawn would race the serve's other threads. It offers what Zygote uses of a Process. It is
    killed at the serve's shutdown (PersonalFront.close, Zygote.stop), and it ends when its pipe
    closes, once any warm-up in progress is done, at the serve's death."""

    def __init__(self, target: Callable, args: Tuple):
        """``target(*args)`` in the new interpreter, ``args[0]`` the child's end of the pipe and the
        rest plain values. The target goes by its module-level name, as a spawn pickles it, so a
        test's stand-in for _zygote_main runs there too."""
        import subprocess
        from multiprocessing import spawn
        child = args[0]
        env = person_environment(os.environ)
        primed_r, primed_w = os.pipe()
        spec = json.dumps({"fd": child.fileno(), "target": [target.__module__, target.__name__],
                           "args": list(args[1:]), "path": list(sys.path), "parent": os.getpid(),
                           "proxy_refused": person_proxy_refusal(),
                           "open_files_started": _STARTED_SOFT[0],
                           "program": os.fsdecode(spawn.get_executable()), "primed": primed_w})
        # The parent's first act is one ctypes callback, and then it closes ``primed``. The interpreter
        # links libffi in, and libffi 3.4 maps its callbacks' trampolines from the file that holds its
        # own code, which it finds in /proc/self/maps and opens read-only. Once that file's name is gone
        # it cannot, and it writes them to an unlinked file in $TMPDIR or /tmp, kept open read-write for
        # good, which every fork would inherit and the private-fork guard refuses (_writable_file_state).
        code = ("import ctypes, json, os, sys; spec = json.loads(sys.argv[1]); "
                "ctypes.CFUNCTYPE(None)(lambda: None); os.close(spec['primed']); sys.path[:] = spec['path']; "
                "from lineinfo_split.serve.zygote import _exec_parent_main; _exec_parent_main(spec)")
        # Where the box gives people's serves their own view of the filesystem, this parent starts
        # from a fresh copy of the interpreter that nothing else is ever started from, and the copy's
        # name goes once it runs (person_view.parent_program): every serve is a fork of this parent
        # and keeps a reference to its program's file, through which that file's mode can be changed.
        # The name goes once the parent made its callback, so libffi holds the copy read-only.
        def start(program):
            return subprocess.Popen(
                [program, *subprocess._args_from_interpreter_flags(), "-c", code, spec],
                env=env, pass_fds=(child.fileno(), primed_w), stdin=subprocess.DEVNULL)
        own = person_view.parent_program()
        #: whether this parent runs from a copy of its own, so that its forks may enter a view
        self.from_copy = False
        #: why the copy's name went before the parent made its first callback, if it did (Zygote fails it)
        self.unprimed: Optional[str] = None
        try:
            if own is not None:
                try:
                    self._popen = person_view.start_copy(own, start)
                except OSError as exc:
                    # a copy the kernel will not run: said, and this one parent starts from the ordinary
                    # interpreter, so the serves forked from it get no view (from_copy stays False)
                    person_view.failed(own, exc)
                    own = None
                else:
                    os.close(primed_w)
                    primed_w = -1
                    if not _ready(primed_r, select.POLLIN, PRIMED_WAIT_S):
                        self.unprimed = (f"its copy of the interpreter lost its name before it set up ctypes' "
                                         f"callbacks, which it had not done {PRIMED_WAIT_S:.0f} s after it started")
                finally:
                    person_view.started(own)
            if own is None:
                self._popen = start(spawn.get_executable())
            else:
                self.from_copy = True
        finally:
            for fd in (primed_r, primed_w):
                if fd >= 0:
                    os.close(fd)
        self.pid = self._popen.pid

    def is_alive(self) -> bool:
        return self._popen.poll() is None

    @property
    def exitcode(self) -> Optional[int]:
        return self._popen.poll()

    def kill(self) -> None:
        if self._popen.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                self._popen.kill()

    def join(self, timeout: Optional[float] = None) -> None:
        import subprocess
        with contextlib.suppress(subprocess.TimeoutExpired):
            self._popen.wait(timeout)


def _exec_parent_main(spec: dict) -> None:
    """The personal warm parent's start in its new interpreter (_ExecParent)."""
    import importlib
    from multiprocessing.connection import Connection
    if os.getppid() != spec["parent"]:
        os._exit(1)
    # this process may have been started from a copy of the interpreter made for it alone: what it
    # and its forks start is the front's ordinary one
    person_view.use_ordinary_program(spec["program"])
    if spec.get("proxy_refused"):
        _PROXY_REFUSED[:] = [tuple(spec["proxy_refused"])]   # every fork inherits it (person_kernelbox)
    _STARTED_SOFT[0] = spec.get("open_files_started")       # what a person's serve takes back
    module, name = spec["target"]
    getattr(importlib.import_module(module), name)(Connection(spec["fd"]), *spec["args"])


class Zygote:
    """The serve side: one spawned zygote and the round trip that forks a worker from it."""

    #: whether descriptors go to this zygote by rsi_core.fdpull and not over its socket
    _pull = False

    def __init__(self, arch: Optional[str], data_dir: Optional[str], lanes_lock=None, *, personal=False,
                 inherited=False, close=(), optional_warm=True, skip_cold_rows=False, only=None):
        """``skip_cold_rows``: the serve's front bakes the fleet's row evidence (start_row_evidence_bake), so this
        zygote's warm-up reads no rows while that bake is pending (_warm). Only zygote_for passes it, with the
        front's own answer; every other zygote reads its rows at warm-up. ``only``: the one arch this zygote
        loads, where it warms no other (partial_arch), so a successor replaces it (replace_partial)."""
        self.personal, self.inherited = personal, inherited
        self.arch = arch                        # what it warms; a forked worker warms the same (worker_pool)
        # a person's serve and the zygote it forks hand descriptors over without a socket send
        self._pull = inherited and fdpull.on()
        self.optional_warm = optional_warm
        self.peak_rss_bytes = 0
        self.on_failure = None
        self._key = _env_key()
        # the serve's _lanes_lock, under which _fail flips the state (None: no serve, as in tests)
        self._lanes_lock = lanes_lock
        ctx = multiprocessing.get_context("fork" if inherited else "spawn")
        # a duplex Pipe is a socketpair on POSIX: it carries descriptors too
        self._conn, child = ctx.Pipe()
        args = (child, arch, None, True) if personal else (child, arch, data_dir)
        self.only = only
        if not optional_warm or skip_cold_rows or only:
            # the long form only where a setting differs from _zygote_main's default, so a test's stand-in for
            # _zygote_main with the short signature still starts
            args = (child, arch, None if personal else data_dir, personal, optional_warm) + (
                (skip_cold_rows, only) if only else (True,) if skip_cold_rows else ())
        target = _inherited_main if inherited else _zygote_main
        if personal and not inherited:
            # every person's backend is forked from this parent, so it starts with an environment
            # of its own rather than the serve's (person_environment)
            self._proc = _ExecParent(target, args)
        else:
            if inherited:
                args = (child, self._conn, tuple(set(close) | set(_pipe_descriptors())), os.getpid())
            self._proc = ctx.Process(target=target, args=args,
                                     daemon=True, name="kscope-zygote")
            self._proc.start()
        child.close()
        self._lock = threading.Lock()
        self.state = "warming"                   # -> ready | failed
        self.why: Optional[str] = None
        self.pid = self._proc.pid
        self.used = self.started = time.monotonic()  # its start, then its last fork: an idle one retires
        self.ready_at = None                     # when its ready report was read (_settle)
        self._path: frozenset = frozenset()      # its sys.path once warm
        self._said: set = set()                  # why a worker was spawned, each said once
        # the workers it forked that a caller still holds (_retire_arch_left), never keeping one open itself
        self._forked: "weakref.WeakSet[ForkedWorker]" = weakref.WeakSet()
        if getattr(self._proc, "unprimed", None):
            # its first callback would put libffi's trampolines in a writable file that every fork inherits
            self._fail(self._proc.unprimed)

    def _spawn_because(self, why: str) -> None:
        """Say once why workers are spawned while this zygote is ready. Caller holds _lock."""
        if why not in self._said:
            self._said.add(why)
            print(f"[serve] worker zygote pid={self.pid}: spawning instead, {why}",
                  file=sys.stderr, flush=True)

    def _path_ok(self) -> bool:
        """Every entry on the serve's sys.path is on the zygote's: a spawned worker starts with
        the serve's path, so a module it would find there a forked one finds too. The entries a
        module adds when it is first imported (sass_sched's, many times over) are the zygote's
        too once it imported it, and their order and repeats do not matter."""
        return set(sys.path) <= self._path

    def _fail(self, why: str) -> None:
        """Retire the zygote; every later worker is spawned. Caller holds _lock. The state flips
        under the serve's _lanes_lock, which the reaper holds while it reads the zygote's size
        twice in one sweep (worker_pool._reap_idle_lanes), so a fork failing on another thread
        cannot change what it counts half way. The kill and the join stay outside it, since
        _lanes_lock never waits on a process (docs/CONCURRENCY.md); the order is _lock, then
        _lanes_lock, and nothing takes _lock while it holds _lanes_lock."""
        if self.state != "failed":
            print(f"[serve] worker zygote pid={self.pid} retired: {why}", file=sys.stderr,
                  flush=True)
        lanes_lock = getattr(self, "_lanes_lock", None)
        with lanes_lock if lanes_lock is not None else contextlib.nullcontext():
            self.state, self.why = "failed", why
        try:
            self._conn.close()
        except OSError:
            pass
        if self._proc.is_alive():
            self._proc.kill()
        self._proc.join(3)
        if self.on_failure is not None:
            self.on_failure()

    def _settle(self) -> bool:
        """Read the zygote's warm-up report if it came; True once it is ready. Caller holds
        _lock."""
        if self.state == "ready" and not self._proc.is_alive():
            self._fail("the warm parent exited")
        if self.state == "warming":
            try:
                if self._conn.poll(0):
                    msg = wire_recv(self._conn, timeout=_FORK_REPLY_S)
                    if _ready_report(msg) and not self._proc.is_alive():
                        # a report sent just before the process died: such a parent is never ready
                        self._fail(f"it exited after its ready report (exitcode={self._proc.exitcode})")
                    elif _ready_report(msg):
                        self.state, self.ready_at = "ready", time.monotonic()
                        self._path = frozenset(msg[2] if len(msg) > 2 else ())
                        self.public_files = tuple(msg[3] if len(msg) > 3 else ())
                        self.peak_rss_bytes = msg[4] if len(msg) > 4 else 0
                        print(f"[serve] worker zygote pid={self.pid} warm in "
                              f"{msg[1]:.1f} s", file=sys.stderr, flush=True)
                    else:
                        self._fail(f"its warm-up failed: {msg[1] if isinstance(msg, list) and len(msg) > 1 else msg!r}")
                elif not self._proc.is_alive():
                    self._fail(f"it exited while warming (exitcode={self._proc.exitcode})")
            except (OSError, EOFError, ValueError) as e:
                self._fail(f"its pipe failed while warming ({type(e).__name__}: {e})")
        return self.state == "ready"

    def warming_s(self) -> float:
        """Seconds since this zygote started (a successor's deadline, replace_partial)."""
        return time.monotonic() - self.started

    def alive(self) -> bool:
        """Whether it is ready and its process runs, read now (a successor before it takes over)."""
        with self._lock:
            return self._settle() and self._proc.is_alive()

    def fork(self, target: Callable, args: Sequence[Any], kwargs: dict,
             fds: Sequence[int], *, workflow=False) -> Optional[ForkedWorker]:
        """A worker running ``target(*args, **kwargs)``, each FdSlot in ``args`` and ``kwargs``
        a Connection over the matching descriptor of ``fds`` (the zygote's copies; the caller
        keeps and closes its own), or None when the caller must spawn it itself. After a None
        the caller spawns over new pipes: a fork that failed half way may have left a child
        holding these, which ends once their other ends close."""
        with self._lock:
            if not self._settle():
                return None
            if _env_key() != self._key:
                why = "the serve's environment changed since it started"
                if self.personal:
                    self._fail(why)
                else:
                    self._spawn_because(why)
                return None
            if not self._path_ok():
                why = f"the serve's sys.path has entries it lacks: {sorted(set(sys.path) - self._path)}"
                if self.personal:
                    self._fail(why)
                else:
                    self._spawn_because(why)
                return None
            self.used = time.monotonic()
            try:
                # every send has a deadline, so a parent that stops reading cannot hold this lock, which stop()
                # takes too: the request goes out whole within _FORK_REPLY_S (send_frame), and so do the
                # descriptors and their acknowledgement where multiprocessing asks for one (_send_fds)
                send_frame(self._conn, reduction.ForkingPickler.dumps(
                    ("fork", target, tuple(args), dict(kwargs), len(fds), workflow)), _FORK_REPLY_S)
                with socket.fromfd(self._conn.fileno(), socket.AF_UNIX,
                                   socket.SOCK_STREAM) as s:
                    try:
                        if self._pull:
                            if not _ready(s.fileno(), select.POLLOUT, _FORK_REPLY_S):
                                raise WireBlocked("its socket took no descriptors in time", started=False)
                            fdpull.send(s, fds)
                        else:
                            with room_to_pass():
                                _send_fds(s, list(fds), _FORK_REPLY_S)
                    except OSError as exc:
                        if exc.errno != errno.ETOOMANYREFS:
                            raise
                        # The kernel refused the transfer and sent nothing: it counts descriptors in
                        # flight for the whole Unix user, and that count is over this process's
                        # limit. That is not this zygote's fault and it passes. One byte
                        # tells the zygote no descriptors are coming, so it answers and goes on, and
                        # only this fork fails. Retiring a person-serving parent here ended every
                        # person's serve, since they are its children.
                        s.send(_NO_FDS)
                        reply = wire_recv(self._conn, timeout=_FORK_REPLY_S)
                        print(f"[serve] worker zygote pid={self.pid}: one fork refused, the kernel "
                              f"would not pass its descriptors ({exc.strerror}); the zygote stays "
                              f"({reply!r})", file=sys.stderr, flush=True)
                        return None
                    if not self._conn.poll(_FORK_REPLY_S):
                        self._fail(f"no reply to a fork in {_FORK_REPLY_S:.0f} s")
                        return None
                    reply = wire_recv(self._conn, timeout=_FORK_REPLY_S)
                    if not (isinstance(reply, list) and len(reply) > 1 and reply[0] == "forked"):
                        print(f"[serve] worker zygote could not fork: {reply!r}",
                              file=sys.stderr, flush=True)
                        return None
                    pid = int(reply[1])
                    self.peak_rss_bytes = max(self.peak_rss_bytes, reply[2] if len(reply) > 2 else 0)
                    if not _readable(s.fileno(), _FORK_REPLY_S):
                        # forked but never handed over: not reaped (no ack), so still its pid
                        os.kill(pid, signal.SIGKILL)
                        self._fail(f"no status pipe for worker {pid} in {_FORK_REPLY_S:.0f} s")
                        return None
                    status_fd = (fdpull.recv(s, 1, from_pid=self.pid) if self._pull
                                 else reduction.recvfds(s, 1))[0]
                try:
                    w = ForkedWorker(pid, status_fd, parent=self.pid, personal=self.personal)
                except OSError:
                    # not reaped before the ack, so the pid is still the worker it forked
                    os.kill(pid, signal.SIGKILL)
                    os.close(status_fd)
                    raise
                finally:
                    # the zygote reaps no worker before this: the pidfd is of the process it forked
                    send_frame(self._conn, reduction.ForkingPickler.dumps(("ack",)), _FORK_REPLY_S)
                self._forked.add(w)
                return w
            except (OSError, EOFError, ValueError, TypeError, AttributeError, RuntimeError) as e:
                self._fail(f"a fork failed ({type(e).__name__}: {e})")
                return None


    def wait_ready(self, timeout_s: float = 150.0, cancelled=None) -> bool:
        """Wait for the warm-up, at most ``timeout_s`` or until ``cancelled()``: True once ready. A
        person's first worker waits here, as does an operation's first warm workflow helper."""
        until = time.monotonic() + timeout_s
        while True:
            if cancelled is not None and cancelled():
                return False
            with self._lock:
                if self._settle():
                    return True
                if self.state == "failed":
                    return False
            if time.monotonic() >= until:
                return False
            time.sleep(0.02)



    def stop(self, why: str = "the serve is shutting down") -> None:
        """Kill it, ready or still warming, with ``why`` in the serve's log. A warming zygote reads its
        pipe only after its warm-up, so asking it to leave waited out a join for a warm-up no worker
        will use, and a ready one's exit does nothing a kill does not (its main ends in os._exit;
        forked workers get their parent-death signal either way)."""
        with self._lock:
            if self.state != "failed":
                self._fail(why)


#: What a serve's front runs with ``python -c`` to bake the fleet's row evidence beside its warm parent
#: (start_row_evidence_bake). Its argument names the module that holds row_evidence_pending and
#: bake_row_evidence: kerneltools.sassedit, or a test's stand-in. Its first lines are rowrw's _DIE_WITH_READER:
#: the child leads a process group of its own, and a thread kills that group once fd 0 ends, which is a pipe the
#: front holds open until the child ends. The kill takes only the child, because rowrw's baker leads a session of
#: its own; the baker ends because its own stdin, a pipe from the child, ends with the child (_DIE_WITH_READER
#: again). So the bake ends with the front however the front ends. The child prints one phrase for the front to
#: relay: "nothing to bake" when no bake is pending (the evidence is there, or a record refuses its bake),
#: "baked" when its bake left the evidence there, and "not baked" when it did not (rowrw says why).
_BAKE_CHILD = ("import importlib, os, signal, sys, threading\n"
               "def _die_with_front():\n"
               "    while os.read(0, 4096):\n"
               "        pass\n"
               "    os.killpg(0, signal.SIGKILL)\n"
               "threading.Thread(target=_die_with_front, daemon=True).start()\n"
               "evidence = importlib.import_module(sys.argv[1])\n"
               "if not evidence.row_evidence_pending():\n"
               "    print('nothing to bake')\n"
               "else:\n"
               "    print('baked' if evidence.bake_row_evidence() else 'not baked')\n")

#: whether this serve process's bake of the fleet's row evidence is running now (start_row_evidence_bake)
_ROW_EVIDENCE_BAKE_RUNNING = [False]
_ROW_EVIDENCE_BAKE_LOCK = forksafe.fresh(threading.Lock())


def start_row_evidence_bake(srv) -> bool:
    """Bake the fleet's row evidence (rowrw-ev-*.sqlite in the scheduler bundle's _fastload) on a daemon thread,
    as each of the owner's warm parents starts, unless one is still running. -> whether this serve's front bakes
    it now: zygote_for passes that answer to the warm parent (Zygote's skip_cold_rows), whose scheduler prewarm
    then reads no rows while that bake is pending (_warm), so after a release it no longer joins a bake of 58 to
    143 s before it can fork (87 s of a 101 s warm-up on the host). The warm parent reads them before
    its first fork after this bake ends (_read_skipped_rows). A warm parent whose front bakes nothing reads them
    at warm-up, so the bake never moves into each forked worker. It costs the front a thread that waits for a
    child (_bake_row_evidence), and the front imports no scheduler module. Nothing starts, and it answers False, in a
    person's own serve, when the warm parent is turned off, or when prewarm_refusal gives a reason
    (KERNELSCOPE_NO_PREWARM, which every test tier sets, or KBOX_MCP_OFFLINE, as a page-only deploy or a corpus
    leg sets). Where no bake is pending, as where a self-host install baked the evidence before its switch, the
    child starts no bake. It never raises, since a worker's spawn may be what starts the warm parent, and a
    failure answers False. It starts a bake for each warm parent, not one per serve, because a warm parent that
    starts again after an idle one retired may find the evidence gone, removed by the fast-load sweep's age limit
    (artifact_io._fastload_sweep: three days unused), and only a new bake gives its workers the reader again.
    Where nothing is pending, that bake is one child that says "nothing to bake"."""
    try:
        from .inline_sass_warm import prewarm_refusal
        if getattr(srv, "person", None) is not None or not enabled() or prewarm_refusal():
            return False
        with _ROW_EVIDENCE_BAKE_LOCK:
            if not _ROW_EVIDENCE_BAKE_RUNNING[0]:
                threading.Thread(target=_run_row_evidence_bake, daemon=True, name="row-evidence-bake").start()
                _ROW_EVIDENCE_BAKE_RUNNING[0] = True
        return True
    except Exception as e:                      # noqa: BLE001 - a worker's first row reading bakes it instead
        print(f"[serve] fleet row evidence: no bake from the front ({type(e).__name__}: {e})",
              file=sys.stderr, flush=True)
        return False


def _run_row_evidence_bake() -> None:
    """The bake's thread: _bake_row_evidence, then the serve may start another for its next warm parent."""
    try:
        _bake_row_evidence()
    finally:
        with _ROW_EVIDENCE_BAKE_LOCK:
            _ROW_EVIDENCE_BAKE_RUNNING[0] = False


def _bake_row_evidence(module: str = "kerneltools.sassedit") -> None:
    """Run _BAKE_CHILD with ``module`` in the front's own interpreter and environment, and with the front's import
    path as its PYTHONPATH, as rowrw's _child_env gives its own children and multiprocessing gives the warm
    parent. So the child imports the tree the warm parent imports, finds the bundle the serve's workers find and
    keys the evidence as they do. Say on stderr how it ended and after how many seconds: that line is how a box's
    first release reports what the bake took."""
    import subprocess
    t0 = time.monotonic()
    try:
        child = subprocess.Popen([sys.executable, "-c", _BAKE_CHILD, module], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, start_new_session=True,
                                 env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)))
    except OSError as e:
        print(f"[serve] fleet row evidence: its bake did not start ({e})", file=sys.stderr, flush=True)
        return
    # the pipe to the child's fd 0 closes only once the child has ended: closing it earlier kills the bake
    with child.stdin, child.stdout:
        said = child.stdout.read().decode(errors="replace").strip().splitlines()
        rc = child.wait()
    print(f"[serve] fleet row evidence: {said[-1] if said else 'no answer'} in {time.monotonic() - t0:.1f} s "
          f"(rc {rc})", file=sys.stderr, flush=True)


def zygote_for(srv) -> Optional[Zygote]:
    """``srv``'s zygote, started on the first call (again after an idle one retired): a worker spawn with
    no run or on a person's lane, an op's workflow helpers, or the serve once an op's spawn asked for it
    (worker_pool._start_zygote_when_quiet); None when it is turned off, or while another thread starts it."""
    if not enabled() or not _pidfd.available() or not hasattr(socket, "AF_UNIX"):
        return None
    _retire_arch_left(srv)
    attr = "_zygote"
    starting = attr + "_starting"
    with srv._lanes_lock:
        z = getattr(srv, attr, None)
        if z is not None or getattr(srv, "_closing", False) or getattr(srv, starting, False):
            return z
        setattr(srv, starting, True)
    # started outside _lanes_lock, which never waits on a process start (docs/CONCURRENCY.md)
    z = None
    try:
        # a serve that fell back to sm_89 takes its GPU's arch if the catalog has answered since
        fix = getattr(srv, "arch_from_catalog", None)
        if callable(fix):
            fix()
        # the fleet's row evidence bakes beside the zygote, which skips its rows only if this front bakes them
        front_bakes = start_row_evidence_bake(srv)
        z = Zygote(getattr(srv, "arch", None), getattr(srv, "data_dir", None),
                   lanes_lock=getattr(srv, "_lanes_lock", None), skip_cold_rows=front_bakes,
                   only=partial_arch(srv))
    finally:
        with srv._lanes_lock:
            setattr(srv, starting, False)
            closing = getattr(srv, "_closing", False)
            if z is not None and not closing:
                setattr(srv, attr, z)
    if z is not None and closing:
        z.stop()
        return None
    return z


#: a name first_arch takes from a manifest, as rsi_core.arches spells an arch
_ARCH_NAME = re.compile(r"sm_[0-9]{2,3}[a-z]?")


def first_arch(srv) -> Optional[str]:
    """The arch of the kernel the person most likely patches first: the one whose stored build with __sass__
    blocks is the newest in ``srv``'s workspace (inline_sass_warm.latest_open), which a restored workspace holds
    before the serve starts. None when there is none or its name is no arch's; never raises."""
    try:
        from .inline_sass_warm import latest_open, open_arch
        workdir = getattr(srv, "workdir", None)
        name = latest_open(workdir) if workdir else None
        arch = open_arch(workdir, name) if name else None
        return arch if arch and _ARCH_NAME.fullmatch(arch) else None
    except Exception:                           # noqa: BLE001 - the serve's own arch goes first
        return None


def partial_arch(srv) -> Optional[str]:
    """The one arch a serve's first zygote loads, where the serve warms more than its own (extra_archs): the
    workspace's newest inline-SASS kernel's (first_arch) where it is one of them, else the serve's own. Loading
    one arch makes it ready sooner (9.5 to 11 s against 21.6 s for three on a 2-CPU Modal container, measured
    2026-12-17), and a successor that loads them all replaces it once the serve is quiet (replace_partial).
    None where the serve warms its own arch alone; never raises."""
    try:
        arch = getattr(srv, "arch", None)
        if not extra_archs(arch):
            return None
        return warm_order(arch, first=first_arch(srv))[0]
    except Exception:                           # noqa: BLE001 - a zygote that warms them all
        return None


#: how long a successor may warm, in wall time from its start (Zygote.warming_s), before it is killed as a failed
#: try. Nothing pauses a successor: a forced one warms beside the ops, and a slow warm-up there counts as a try
_SUCCESSOR_WARM_S = 180.0
#: failed successors a one-arch parent tries before it stays as it is, and the pause after the first, doubling
_SUCCESSOR_TRIES, _SUCCESSOR_RETRY_S = 3, 60.0
#: a successor starts only once no op of any lane ended in this long, as well as when the serve is quiet: a person's
#: or an agent's calls come 2 to 8 s apart (measured on cold runs on Modal), so 20 s ends a burst
_SUCCESSOR_AFTER_OP_S = 20.0
#: a one-arch parent this long ready gets its successor on a busy serve too, which then warms beside the ops, as
#: worker_lifecycle._ZYGOTE_ASK_WAIT_S lets a busy serve start its parent at all
_SUCCESSOR_FORCE_S = 300.0
#: what each arch's engine adds to a parent (extra_archs), for the room a successor needs
_ENGINE_BYTES = 850 << 20


def replace_partial(srv, quiet: Callable[[], bool], room: Callable[[int], bool],
                    idle_s: Callable[[], float]) -> None:
    """At a turn of the serve's maintenance loop: replace a ready zygote that loaded one arch (partial_arch) by
    one that loads them all. The successor starts once no release drains the serve, ``room(bytes)`` says the box,
    the cgroup and the worker budget have room for it, and ``idle_s()`` (seconds since any lane's last op ended)
    and ``quiet()`` (worker_lifecycle._quiet_for_zygote) say nothing would run beside it; or, once the parent has
    been ready for _SUCCESSOR_FORCE_S, whether or not the serve is quiet. Until then an op that starts kills it
    (back_off), and it starts again later. A successor that fails, dies, or is not warm in _SUCCESSOR_WARM_S
    counts as a failed try: the parent tries _SUCCESSOR_TRIES times, after a pause that doubles from
    _SUCCESSOR_RETRY_S. A ready, live successor becomes ``srv``'s zygote, whatever became of the parent meanwhile.
    A replaced zygote forks no more workers and leaves once none it forked is alive (_retire_left)."""
    from . import drain
    _retire_left(srv)
    with srv._lanes_lock:
        z, nxt = getattr(srv, "_zygote", None), getattr(srv, "_zygote_next", None)
        closing = getattr(srv, "_closing", False)
    if nxt is not None:
        _tend_successor(srv, z, nxt, closing)
        return
    now = time.monotonic()
    if (closing or z is None or not getattr(z, "only", None) or not z.wait_ready(0.0)
            or getattr(z, "successor_fails", 0) >= _SUCCESSOR_TRIES or now < getattr(z, "successor_retry_at", 0.0)
            or drain.draining(getattr(srv, "workdir", None))):
        return
    forced = now - getattr(z, "ready_at", now) >= _SUCCESSOR_FORCE_S
    if not forced and (idle_s() < _SUCCESSOR_AFTER_OP_S or not quiet()):
        return
    if not room(rss_bytes_of(z) + len(extra_archs(z.arch)) * _ENGINE_BYTES):
        return                                  # no try spent: asked again at the next turn
    try:
        nxt = Zygote(getattr(srv, "arch", None), getattr(srv, "data_dir", None),
                     lanes_lock=getattr(srv, "_lanes_lock", None), skip_cold_rows=start_row_evidence_bake(srv))
    except Exception as e:                      # noqa: BLE001 - a failed try, retried after its pause
        _successor_failed(z, f"it did not start ({type(e).__name__}: {e})")
        return
    nxt.forced = forced
    with srv._lanes_lock:
        keep = not getattr(srv, "_closing", False) and getattr(srv, "_zygote", None) is z
        if keep:
            srv._zygote_next = nxt
    if not keep:
        nxt.stop()
    else:
        print(f"[serve] worker zygote pid={nxt.pid} warms every arch to replace pid={z.pid}"
              + (", forced on a busy serve" if forced else ""), file=sys.stderr, flush=True)


def _tend_successor(srv, z, nxt, closing: bool) -> None:
    """replace_partial's turn for the successor ``nxt`` of ``z`` (None once the idle sweep took it): drop it when
    it failed, died, outlived _SUCCESSOR_WARM_S or warmed an arch the serve has left, counting a failed try unless
    an op backed it off; promote it once it is ready and alive."""
    ready = nxt.wait_ready(0.0)
    why = None
    if closing:
        why = "the serve is shutting down"
    elif _arch_left(srv, nxt):
        why = f"it warmed {nxt.arch}, and the serve's arch is now {srv.arch}"
    elif not ready and nxt.state != "failed":
        if nxt.warming_s() <= _SUCCESSOR_WARM_S:
            return                              # still warming
        why = f"it was not warm in {_SUCCESSOR_WARM_S:.0f} s"
    elif not nxt.alive():
        why = nxt.why or "it exited"
    if why is None:
        with srv._lanes_lock:
            cur = getattr(srv, "_zygote", None)
            promoted = getattr(srv, "_zygote_next", None) is nxt
            if promoted:
                srv._zygote, srv._zygote_next = nxt, None
                if cur is not None and cur is not nxt:
                    srv.__dict__.setdefault("_zygotes_left", []).append(cur)
        if promoted:
            print(f"[serve] worker zygote pid={nxt.pid} takes over from "
                  f"{f'pid={cur.pid}, which leaves once no worker it forked is alive' if cur else 'none'}",
                  file=sys.stderr, flush=True)
        return
    with srv._lanes_lock:
        if getattr(srv, "_zygote_next", None) is nxt:
            srv._zygote_next = None
    nxt.stop(f"dropped as successor: {why}")
    if not closing and z is not None and not getattr(nxt, "backed_off", False):
        _successor_failed(z, why)


def _successor_failed(z, why: str) -> None:
    """Count a failed successor of ``z`` and set the pause before the next try (replace_partial)."""
    z.successor_fails = getattr(z, "successor_fails", 0) + 1
    z.successor_retry_at = time.monotonic() + _SUCCESSOR_RETRY_S * 2 ** (z.successor_fails - 1)
    left = _SUCCESSOR_TRIES - z.successor_fails
    print(f"[serve] worker zygote pid={getattr(z, 'pid', None)}'s successor failed: {why}; "
          + (f"{left} more tries, the next in {_SUCCESSOR_RETRY_S * 2 ** (z.successor_fails - 1):.0f} s" if left
             else "it stays on its one arch"), file=sys.stderr, flush=True)


def back_off(srv) -> None:
    """On a dispatch's start (drain.InFlight.on_enter): kill a successor that is still warming, unless it was
    forced (_SUCCESSOR_FORCE_S) or its ready report is already in, so the op does not share the CPUs with its
    warm-up; replace_partial starts another once the serve is quiet again. A signal and no wait, on the request's
    thread; replace_partial reaps it.

    The decision holds the successor's _lock, under which _settle reads the ready report, so an empty pipe with the
    state still "warming" means no report came, rather than one that maintenance has read but not yet recorded. It
    holds _lanes_lock too, under which _tend_successor promotes, and checks there that ``srv._zygote_next`` is still
    this successor, so a successor that is ready or promoted is never killed. A successor whose _lock is busy is
    left alone: whoever holds it may be reading its ready report, and the request thread never waits for it."""
    nxt = getattr(srv, "_zygote_next", None)
    if nxt is None or nxt.state != "warming" or getattr(nxt, "forced", False):
        return
    if not nxt._lock.acquire(blocking=False):
        return
    try:
        with srv._lanes_lock:
            if getattr(srv, "_zygote_next", None) is not nxt or nxt.state != "warming":
                return
            with contextlib.suppress(OSError, ValueError):
                if not _readable(nxt._conn.fileno(), 0):
                    nxt.backed_off = True
                    os.kill(nxt.pid, signal.SIGKILL)
    finally:
        nxt._lock.release()


def _retire_left(srv) -> None:
    """Stop each zygote a successor replaced (replace_partial) once no worker it forked is alive. A fork under
    way holds the zygote's lock until its worker is in ``_forked``, so one that is forking is passed."""
    with srv._lanes_lock:
        left = list(srv.__dict__.get("_zygotes_left") or ())
    for z in left:
        if not z._lock.acquire(blocking=False):
            continue
        try:
            if any(_alive(w) for w in list(z._forked)):
                continue
            with srv._lanes_lock:
                srv._zygotes_left.remove(z)
            z._fail("replaced, and no worker it forked is alive")
        finally:
            z._lock.release()


def started(srv) -> Optional[Zygote]:
    """``srv``'s zygote once another path has started it, without starting one as zygote_for
    does: None while there is none, or while its start is still under way."""
    with srv._lanes_lock:
        return getattr(srv, "_zygote", None)


def stop_for(srv) -> None:
    with srv._lanes_lock:
        pools = _pools(srv)
    for z in pools:
        z.stop()


def retire_idle(srv, idle_s: float) -> None:
    """Stop ``srv``'s zygote when :func:`take_idle` says it is idle."""
    with srv._lanes_lock:
        z = take_idle(srv, idle_s)
    stop_taken(z, idle_s, srv)


def _pools(srv):
    pools = []
    front = getattr(srv, 'people', None)
    for z in (getattr(srv, '_zygote', None), getattr(srv, '_zygote_next', None),
              *(srv.__dict__.get('_zygotes_left') or ()), getattr(front, 'warm', None), getattr(front, 'cold', None)):
        if z is not None and z not in pools:
            pools.append(z)
    return pools


def _arch_left(srv, z) -> bool:
    """Whether ``z`` warmed an arch that is no longer ``srv``'s: a cold serve's sm_89 fallback after
    the catalog answered, or a settings save that changed the GPU. Such a zygote forks no shared
    worker (worker_pool._ensure_worker), so that it can retire (_retire_arch_left)."""
    arch, now = getattr(z, "arch", None), getattr(srv, "arch", None)
    return bool(arch and now and arch != now)


def _alive(w) -> bool:
    """Whether a worker the zygote forked is alive; one whose handle is being closed meanwhile has
    exited (worker_pool._worker_roots)."""
    try:
        return w.is_alive()
    except (ValueError, OSError):
        return False


def _retire_arch_left(srv) -> None:
    """Retire ``srv``'s zygote once its arch is no longer the serve's (_arch_left) and no worker or
    workflow helper it forked is alive, so the next start warms the serve's arch. zygote_for calls
    it before it starts one, and the idle sweep (worker_pool._reap_pass) before take_idle. It
    decides under the zygote's _lock, which a fork holds until its worker is in ``_forked``, and
    passes a zygote that is forking; a caller already holding this zygote gets None from its next
    fork and spawns, as from any retired one. A warming zygote and a person's inherited parent stay."""
    with srv._lanes_lock:
        z = getattr(srv, "_zygote", None)
    if z is None or getattr(z, "inherited", False) or not _arch_left(srv, z):
        return
    why = f"it is warm on {z.arch}, and the serve's arch is now {srv.arch}"
    if not z._lock.acquire(blocking=False):
        return                                   # a fork is under way: it is in use
    try:
        if not z._settle() or any(_alive(w) for w in list(z._forked)):
            return
        with srv._lanes_lock:
            ours = getattr(srv, "_zygote", None) is z
            if ours:
                srv._zygote = None
        if ours:
            z._fail(why)
    finally:
        z._lock.release()


def take_idle(srv, idle_s: float):
    """Detach idle public/owner warm parents; adopted workers keep their own parent alive."""
    retired = []
    for attr in ("_zygote",):
        z = getattr(srv, attr, None)
        if z is None:
            continue
        # A confined backend cannot fork a replacement after its threads start.
        # The front's ordinary backend idle stop owns this parent's lifetime too.
        if getattr(z, 'inherited', False):
            continue
        if z.state != "failed":
            if any(isinstance((ln.get("worker") or {}).get("proc"), ForkedWorker)
                   and getattr(ln["worker"]["proc"], "parent", None) in (None, z.pid)
                   and ln["worker"]["proc"].is_alive() for ln in srv._lanes.values()):
                z.used = time.monotonic()
                continue
            if time.monotonic() - z.used <= idle_s:
                continue
        setattr(srv, attr, None)
        retired.append(z)
    return None if not retired else retired[0] if len(retired) == 1 else tuple(retired)


def stop_taken(z, idle_s: float, srv=None) -> None:
    """Stop detached parents outside the lane lock, preserving each live worker's parent. A request that read the
    parent before take_idle detached it may still have forked from it; such a parent, with a live worker it forked,
    goes to ``srv``'s replaced parents instead, which leave once no worker they forked is alive (_retire_left), so
    the worker keeps the parent that reaps it and reports its exit status."""
    for parent in z if isinstance(z, tuple) else (() if z is None else (z,)):
        with parent._lock:
            if srv is not None and parent.state != "failed" and any(_alive(w) for w in list(parent._forked)):
                with srv._lanes_lock:
                    srv.__dict__.setdefault("_zygotes_left", []).append(parent)
                continue
            parent._fail(f"idle: unused for {idle_s:.0f} s")


def rss_bytes_of(z) -> int:
    """One warm parent's resident bytes (VmRSS), 0 when it cannot be read."""
    try:
        with open("/proc/%d/status" % z.pid) as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, TypeError):
        pass
    return 0


def rss_bytes(srv) -> int:
    """Shared parent resident bytes, or private backend/fork-server peak RSS. Where the workers' and parents'
    bytes pass the budget the reap judges every parent by its PSS instead (worker_memory._exact_sizes, shared_mem):
    a replaced parent's pages are mostly shared with the workers it forked, which PSS splits between them."""
    total = 0
    for z in _pools(srv):
        if z.state == "failed":
            continue
        if getattr(z, "inherited", False):
            total += z.peak_rss_bytes
            continue
        total += rss_bytes_of(z)
    if getattr(srv, "person", None):
        total += peak_rss_bytes()
    return total


def pid_of(srv):
    """The live warm parent identity used by shared PSS sampling."""
    pids = tuple(z.pid for z in _pools(srv)
                 if z.state != "failed" and isinstance(getattr(z, "pid", None), int))
    return None if not pids else pids[0] if len(pids) == 1 else pids


class _MemorySample(tuple):
    def __new__(cls, identity, by_pid):
        result = super().__new__(cls, (identity, sum(by_pid.values())))
        result.by_pid = by_pid
        return result


def shared_mem(srv):
    """Parent PSS by process identity, so retiring one does not invalidate the other's sample."""
    identity = pid_of(srv)
    if any(getattr(z, "inherited", False) for z in _pools(srv)):
        return None  # Confined private processes report peak RSS, never another PID's PSS.
    if identity is None:
        return None
    pids = identity if isinstance(identity, tuple) else (identity,)
    sizes = {}
    try:
        for pid in pids:
            with open("/proc/%d/smaps_rollup" % pid) as stream:
                for line in stream:
                    if line.startswith("Pss:"):
                        sizes[pid] = int(line.split()[1]) * 1024
                        break
            if pid not in sizes:
                return None
    except (OSError, ValueError):
        return None
    return _MemorySample(identity, sizes)


# ---------------------------------------------------------------------------------------------
# The zygote process

#: the assembler client's module, looked up in sys.modules rather than imported: sass-isa/tools'
#: sass_client.py, under the name its importers give it
_CLIENT_MODULE = "sass_client"
#: the assembler's augmented-schema memo, sass-isa/tools' sass_assemble_reserved.py, which a personal
#: template's forks inherit (_personal_public_files)
_RESERVED_MODULE = "sass_assemble_reserved"


def _writable_file_state() -> Optional[str]:
    """A private child cannot revoke a regular file descriptor or shared writable mapping. The refusal names each
    such file, for the operator's log alone (Zygote._fail prints it), and a template holds public files only."""
    try:
        writable = []
        for name in os.listdir("/proc/self/fd"):
            fd = int(name)
            if fd <= 2:
                continue
            try:
                mode = os.fstat(fd).st_mode
                flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            except OSError:                    # the directory iterator has closed its own fd
                continue
            if stat.S_ISREG(mode) and flags & os.O_ACCMODE != os.O_RDONLY:
                # the name is only for the log: a descriptor whose name cannot be read is refused all the same
                try:
                    target = os.readlink(f"/proc/self/fd/{fd}")
                except OSError:
                    target = "its name unreadable"
                writable.append(f"{fd} ({target})")
        if writable:
            return f"writable regular descriptors remain before the private fork: {', '.join(writable)}"
        with open("/proc/self/maps") as stream:
            for line in stream:
                fields = line.split(None, 5)
                if len(fields) >= 2 and "w" in fields[1] and fields[1].endswith("s"):
                    where = fields[5].strip() if len(fields) > 5 else "anonymous"
                    return f"a shared writable mapping ({where}) remains before the private fork"
    except (OSError, ValueError):
        return "the private fork could not verify its inherited file state"
    return None


def extra_archs(arch: Optional[str], personal=False) -> tuple:
    """The archs the zygote warms beside its serve's own: for the owner's serve, each that
    KSCOPE_ZYGOTE_EXTRA_ARCHS names (comma or space separated). A worker forked from the zygote shares
    a warmed arch's inline-SASS engine, about 850 MiB that a worker on that arch would otherwise load
    itself, and the zygote holds that much more. the host's serve names sm_100a beside its own sm_103a.
    A person's zygote warms its own arch alone, so a person's serve holds no more. Names are canonical
    (``sm_100`` is ``sm_100a``), so no arch warms twice; one that is no arch is tried, fails and is said."""
    from rsi_core.arches import canonical_arch
    named = "" if personal else os.environ.get("KSCOPE_ZYGOTE_EXTRA_ARCHS", "")
    own = canonical_arch(arch, alias=True) or arch
    archs = (canonical_arch(a, alias=True) or a for a in named.replace(",", " ").split())
    return tuple(dict.fromkeys(a for a in archs if a != own))


def warm_order(arch: Optional[str], personal=False, first: Optional[str] = None) -> tuple:
    """The archs a zygote warms (extra_archs and the serve's own): ``first`` where it is one of them, else the
    serve's own, then the rest in extra_archs' order with the serve's own last."""
    from rsi_core.arches import canonical_arch
    archs = (*extra_archs(arch, personal), arch)

    def canon(a):
        return canonical_arch(a, alias=True) or a
    lead = next((a for a in archs if first and canon(a) == canon(first)), arch)
    return (lead, *(a for a in archs if a != lead))


def _warm_code_identity() -> None:
    """The code identity the disk tiers record (code_identity): a forked worker inherits the module digests,
    which its first read would otherwise take (25-30 ms of a kernel open)."""
    try:
        from rsi_core import identity
        identity.code()
    except Exception:                       # noqa: BLE001 - the worker computes its own
        pass


def _warm_code_digest() -> None:
    """latency_recompute's code by content (pipe_memo.content_digest), whose first call would hash ~900 files."""
    try:
        from .pipe_memo import code_digest
        code_digest()
    except Exception:                       # noqa: BLE001 - the worker computes its own
        pass


def _warm_static(arch: str) -> None:
    """The build memo's product-only key fields for ``arch`` (buildmemo.static_material), which every build reads:
    a forked worker inherits them and only re-stats their files, where its first build computed them itself
    (0.5-0.8 s with a warm page cache, 24 s cold, so every kernel opened paid it). A build for an arch not warmed
    here computes that arch's latency tables itself."""
    try:
        from .buildmemo import forget_unreadable, static_material
        static_material(arch)
        forget_unreadable()                 # a tool this warm could not read: each build tries it
    except (Exception, SystemExit):         # noqa: BLE001 - the worker computes its own
        pass


def _warm_first_fill(arch: str, data_dir: Optional[str], required: bool) -> None:
    """``arch``'s first fill in the serve's preset: its own tables and the verifier's checks of the modules it
    loads (0.6-0.7 s of any kernel's first inline-SASS apply on sm_120a), none of which lands in a person's storage
    (sched.warm_first_fill). It loads ``arch``'s engine if this process has not, and holds the engine's lock for
    about a second. The refusal (SystemExit) of a ``required`` arch is raised."""
    try:
        import kerneltools.sassedit as se
        from .sched_setting import warm_preset
        se.warm_first_fill(arch, warm_preset(data_dir))
    except Exception:                       # noqa: BLE001 - the first fill loads it itself
        pass
    except SystemExit:
        if required:                        # the own arch's refusal fails the warm-up, as it did
            raise


def warm_memos(archs: tuple, data_dir: Optional[str], required: Optional[str] = None) -> None:
    """The memos a worker's first ops read, built in the template once it has warmed (_warm), so every worker it
    forks inherits them: the module digests, latency_recompute's code digest, each arch's build-memo static
    fields, then each arch's first fill. ``archs`` (each of extra_archs, then the serve's own) ends with the
    serve's own arch, whose first fill comes last, since sass_rw keeps the R/W tiers of the last arch loaded, and
    whose refusal fails the warm-up, as it always did. Every other step is best effort: a memo this cannot build,
    the op that reads it builds itself. A full worker spawned cold builds its share of them itself
    (warm_worker_memos). ``required`` names the serve's own arch where ``archs`` may not end with it, as in a
    zygote that loads one arch alone (partial_arch): only that arch's refusal fails the warm-up."""
    own = archs[-1] if archs else None
    required = required or own
    _warm_code_identity()
    _mark("code identity")
    _warm_code_digest()
    _mark("code digest")
    for a in filter(None, archs):
        _warm_static(a)
        _mark(f"static:{a}")
    if own:
        for a in archs:
            _warm_first_fill(a, data_dir, required=a == required)
            _mark(f"first fill:{a}")


def warm_worker_memos(arch: Optional[str], data_dir: Optional[str], quiet: Callable[[], None]) -> None:
    """The memos a forked worker inherits from its template (warm_memos), for this worker's own ``arch`` only, built
    by a full worker spawned cold on any serve but a person's, as while the template still warms, at the end of its
    own background prewarm (op_worker._prewarm_phases), with the serve's ``data_dir``: the module digests, the code
    digest, then ``arch``'s static fields and first fill, so its ops read what a forked worker's would. It never
    takes another arch's steps: a first fill loads its arch's engine, about 850 MiB a worker on that arch holds
    (extra_archs) and seconds of a held GIL, into a worker that never serves that
    arch. ``quiet`` (op_worker._wait_for_quiet: no op of this worker in flight, none ended in the last
    5 s) is waited for before each step.

    An op that starts while a step runs waits for that one step at most, and only where the two share a lock,
    so the wait is bounded by one step: the first fill holds the engine's lock for about a second, where that op
    would otherwise have paid its own first fill; the code digest holds its lock for one pass over ~900 files,
    which that op's first latency read would otherwise have made itself and now reuses; the static fields and
    the module digests take only brief dictionary locks."""
    steps = [_warm_code_identity, _warm_code_digest]
    if arch:
        steps += [lambda: _warm_static(arch), lambda: _warm_first_fill(arch, data_dir, required=False)]
    for step in steps:
        quiet()
        step()


def _warm_pipes(arch: Optional[str]) -> None:
    """The SASS pane's pipeline model (the bank and lat columns, the SM Latency Model), loaded once in a person's
    template so every serve it forks has it: the timing law, NVIDIA's floors and the schema port maps of each arch a
    person's first kernels show (pipe_ops.starting_archs). Our own tables only, nothing of a person. A fresh serve's
    first POST /api/sass_pipe otherwise loaded them while the listing's first draw waited: 3.0 s on demo_saxpy_fma and
    5.5 s on the megakernel (measured 2026-12-16). Best effort: a serve without them loads them at its boot
    (pipe_ops.start_prewarm_pipes) or at its first ask, and an arch whose warm-up failed is not marked warm, so a forked
    serve's boot tries it again."""
    try:
        from . import pipe_ops
        out = pipe_ops.prewarm_pipes(archs=pipe_ops.starting_archs(arch))
    except Exception as e:                  # noqa: BLE001 - the serve loads its own
        out = {"error": f"{type(e).__name__}: {e}"}
    if out.get("error"):
        print(f"[serve] warm template: pipeline model not loaded ({out['error']}); each serve loads its own",
              file=sys.stderr, flush=True)


def _warm(arch: Optional[str], data_dir: Optional[str], *, personal=False, optional_warm=True,
          skip_cold_rows=False, archs: Optional[tuple] = None) -> Optional[str]:
    """Warm as a lane worker does, without its network half; why it cannot fork, or None. ``skip_cold_rows``:
    Zygote's, whether the serve's front bakes the fleet's row evidence. ``archs``: the inline-SASS engines it
    loads, by default each extra arch and then the serve's own ``arch``."""
    from . import load_server
    from .startup import tune_gc
    load_server()
    tune_gc()
    _mark("load")
    from . import op_worker
    # the tool sandbox a public serve's worker installs before its prewarm, which turns nvdisasm's fork
    # server off: the verifier's first snapshot is taken here, and a forked worker that changed the setting
    # after it found the fork server's binaries gone and recorded nothing verified
    # A separate public-only parent never loads the owner's settings or artifacts. Its children
    # adopt the forced tool sandbox before their own namespace is opened.
    if personal:
        data_dir = None
    op_worker._enable_tool_sandbox(force=personal)
    # A guest build's worker forked from here sandboxes on every serve (op_worker._worker_main), so the launcher is
    # proved once here and the worker inherits the proof rather than spending about 50 ms of each build on it. A host
    # that cannot sandbox fails each guest build closed instead.
    from .. import toolbox
    with contextlib.suppress(toolbox.ToolboxUnavailable):
        toolbox.build()
    # The schema loader adds this resolved public root on its first miss. Include
    # it in the warm template before a backend's later schema read extends sys.path.
    from .. import _extern
    root = _extern.solver_root()
    if root not in sys.path:
        sys.path.append(root)
    from kerneltools import workflow_pool
    if workflow_pool.enabled():
        # Establish the verified tool import paths before freezing sys.path.
        # Workflow identity belongs to admission, rather than public warm-up.
        from .. import _extern, schedule
        _extern.import_from_tools(_extern.tools_dir(), "sass_client", ImportError)
        schedule.stall_modules("sass_rw")
    # The serve's own arch warms last, here and in its first fill (warm_memos): sass_rw keeps the R/W tiers of
    # one arch live, the last one loaded, and a worker on another arch loads its own again (about
    # 200 MiB and 0.5 s of its first inline-SASS op, measured).
    if archs is None:
        archs = (*extra_archs(arch, personal), arch)
    _mark("sandbox and tools")
    if optional_warm and not os.environ.get("KERNELSCOPE_NO_PREWARM"):
        op_worker._FIRST_OP_DONE.set()          # no op will come: the warm-up waits for none
        # This template joins every thread below before it forks, so where its serve's front bakes the fleet's
        # row evidence (skip_cold_rows, start_row_evidence_bake's answer), its scheduler prewarm reads no rows while
        # that bake is pending. The template reads them before its first fork after the bake
        # (_read_skipped_rows), and a worker forked before that reads them in its own prewarm. Every other
        # template, a person's among them, reads them here, as its forks inherit its reader and no front bakes
        # for them. The switch is best effort: without it, the prewarm reads them as before.
        if skip_cold_rows:
            with contextlib.suppress(Exception):
                import kerneltools.sassedit as se
                se.prewarm_skips_cold_row_rw()
        try:
            for a in archs:
                # An extra arch is optional: its workers load their own engine, as without the setting.
                # The scheduler's R/W loader refuses an arch its tables do not fit with SystemExit.
                try:
                    loaded = op_worker._worker_prewarm(a, ("scheduler",), data_dir)
                except (Exception, SystemExit) as e:    # noqa: BLE001
                    if a == arch:
                        raise
                    loaded = f"{type(e).__name__}: {e}"
                if a != arch and loaded is not True:
                    print(f"[zygote] {a}'s inline-SASS engine did not warm ({loaded}); its "
                          f"workers load their own", file=sys.stderr, flush=True)
                _mark(f"scheduler:{a}")
        finally:
            op_worker._FIRST_OP_DONE.clear()
        # the digests, the build memo's static fields and the first fills; a full worker spawned cold builds
        # its share of them itself, by the same steps (warm_worker_memos)
        warm_memos(archs, data_dir, required=arch)
        if personal:
            _warm_pipes(arch)
            _mark("pipes")
    deadline = time.monotonic() + _THREAD_JOIN_S
    for t in threading.enumerate():
        if t is not threading.main_thread():
            t.join(max(0.0, deadline - time.monotonic()))
    _mark("threads")
    left = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
    if left:
        return f"threads still running after the warm-up: {left}"
    if optional_warm and arch and not os.environ.get("KERNELSCOPE_NO_PREWARM"):
        # the toolkit's header precompile of a split parse, here in the install's own cache, held for the
        # forks (clang_setup.warm_public_pch): a person's first build otherwise built its own copy in their
        # storage (0.6 s and 11 MB on sm_120a), and the front adds its files to their read jail; the owner's
        # first build after the PCH's key changed otherwise built it inside the request (1.5 s)
        # A personal template, which the guest serve forks from, also holds the PCH of each arch a guest may build for
        # (guest_build.GUEST_ARCHES): a guest build keeps nothing, so a worker that held none built one for each quick
        # split of such an arch and cut it (0.9 s and 11 MB an arch, 4.6 s for five, measured)
        from .. import clang_setup
        from ..tutorial_bundle import arch_number
        from .guest_build import GUEST_ARCHES
        # and the PCH of the arch it loads first, which a person's next build most likely targets (partial_arch)
        for a in dict.fromkeys((archs[0] if archs else arch, arch, *(GUEST_ARCHES if personal else ()))):
            number = arch_number(a)
            if number is not None:
                clang_setup.warm_public_pch(number * 10)
        _mark("pch")
        # nothing above may leave a thread for the forks to lose
        left = [t.name for t in threading.enumerate() if t is not threading.main_thread()]
        if left:
            return f"threads still running after the first-fill warm-up: {left}"
    # its `sass serve`s (0.5-2 GB each): a forked worker drops them at fork (sass_client's
    # at-fork hook) and starts its own, so here they would only hold memory
    park = getattr(sys.modules.get(_CLIENT_MODULE), "park_idle", None)
    if park is not None:
        try:
            park(0)
        except Exception:                       # noqa: BLE001 - memory only
            pass
    if personal:
        from rsi_core import nvdisasm
        from .. import items
        nvdisasm.park_store()
        items.forget_index()
        gc.collect()
        why = _writable_file_state()
        if why:
            return why
    gc.collect()
    gc.freeze()                                 # a collection in a worker never touches these pages
    return None


def _zygote_main(conn, arch: Optional[str], data_dir: Optional[str], personal=False, optional_warm=True,
                 skip_cold_rows=False, only=None) -> None:
    """The zygote: warm (``only`` that arch, where it is given: partial_arch), report ready, then fork workers
    until the serve's end of ``conn`` closes."""
    t0 = time.monotonic()
    _WARM_MARKS.clear()
    try:
        why = _warm(arch, data_dir, personal=personal, optional_warm=optional_warm, skip_cold_rows=skip_cold_rows,
                    archs=(only,) if only else None)
    except BaseException as e:                  # noqa: BLE001 - reported, then spawned instead
        why = f"{type(e).__name__}: {e}"
    with contextlib.suppress(OSError):          # a closed stderr must not cost the report below
        print(f"[zygote] warm-up phases: {_phase_line(t0, _WARM_MARKS, time.monotonic())}",
              file=sys.stderr, flush=True)
    if why is not None:
        try:
            wire_send(conn, ["failed", why])
        finally:
            os._exit(1)
    # the workers it forks are daemonic, as spawned ones are, and only a non-daemon may fork them
    multiprocessing.current_process().daemon = False
    # A terminal's Ctrl-C reaches the serve, which stops everything; here it would only end the
    # loop below. Each forked worker takes back the default handler (_forked).
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Every way out is os._exit: an exception unwinding into multiprocessing's bootstrap would run
    # its exit function, which kills every daemonic child, so every worker, mid-op or not. Its
    # workers run on until their own pipes close, and the serve sees the zygote gone.
    try:
        public_files = _personal_public_files() if personal else []
        wire_send(conn, ["ready", time.monotonic() - t0, list(sys.path), public_files])
        _serve(conn, _client_id(), personal=personal)
    except BaseException as e:                  # noqa: BLE001
        try:
            print(f"[zygote] stopped: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        finally:
            os._exit(1)
    os._exit(0)


def _personal_public_files() -> list:
    """The files a personal template's forks read outside their person's own roots, which the front
    adds to each person's read jail: the toolbox launcher, and the augmented schemas the warm-up's
    assembler memoized under the install's own cache (sass_assemble_reserved.held_entries). A fork
    inherits that memo and starts its `sass serve` on those files, which the jail otherwise denies,
    so every person's inline SASS build failed. They hold public schema data only. Also the
    toolkit header precompile the warm-up built (clang_setup.warm_public_pch), which holds toolkit
    headers only."""
    from .. import clang_setup, toolbox
    held = getattr(sys.modules.get(_RESERVED_MODULE), "held_entries", None)
    return [os.path.join(toolbox.build(), "toolbox"), *(held() if held is not None else ()),
            *clang_setup.held_public_files()]


def _client_id() -> Optional[str]:
    """The KernelBox client id a spawned worker sends: <host>-<its parent's pid> names the serve,
    the zygote's parent, so a forked worker sends the zygote's own (_forked)."""
    try:
        from rsi_core.mcp import client_id
        return client_id()
    except Exception:                           # noqa: BLE001 - the worker computes its own
        return None




# the high-water mark before reset_peak_rss last began a new one, so peak_rss_bytes stays the whole life's
_PEAK_BEFORE_RESET = [0]


def peak_rss_bytes():
    """This process's peak resident bytes over its life, across reset_peak_rss's new marks, without
    opening another process's metadata."""
    import resource
    return max(int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024, _PEAK_BEFORE_RESET[0])


def hwm_bytes():
    """This process's own high-water mark since the last reset_peak_rss (VmHWM), or None. Unlike
    ru_maxrss it has no floor from the image an exec replaced, which for a spawned worker is its
    parent's peak: the serve's."""
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmHWM:"):
                    return int(ln.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def reset_peak_rss() -> bool:
    """Begin a new high-water mark for this process (Linux's clear_refs 5, which resets only the
    mark and walks no pages), keeping the old one for peak_rss_bytes; False where it cannot."""
    _PEAK_BEFORE_RESET[0] = peak_rss_bytes()
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def _inherited_main(conn, parent, close, owner_pid):
    """Fork the already warm, confined backend before it starts any threads."""
    parent.close()
    for fd in close:
        os.close(fd)
    os.setsid()
    personal_shutdown()
    try:
        _proc.set_pdeathsig(signal.SIGTERM, expected_ppid=owner_pid)
    except OSError:                         # the tie was refused, or the owner died before it was made
        os._exit(1)
    multiprocessing.current_process().daemon = False
    try:
        multiprocessing.current_process().confined_fork_server = True
        wire_send(conn, ["ready", 0.0, list(sys.path), [], peak_rss_bytes()])
        _serve(conn, _client_id(), personal=True)
    finally:
        os._exit(0)


def _serve(conn, client: Optional[str], *, personal=False) -> None:
    ctx = multiprocessing.get_context("fork")
    children = {}
    sig_r, sig_w = os.pipe()
    for fd in (sig_r, sig_w):
        os.set_blocking(fd, False)
    signal.set_wakeup_fd(sig_w)
    signal.signal(signal.SIGCHLD, lambda *_a: None)
    while True:
        ready = _conn_wait([conn, sig_r])
        if sig_r in ready:
            try:
                while os.read(sig_r, 512):
                    pass
            except BlockingIOError:
                pass
        for pid, (process, status) in list(children.items()):
            code = process.exitcode
            if code is not None:
                with contextlib.suppress(OSError):
                    os.write(status, _STATUS.pack(code))
                os.close(status)
                process.close()
                del children[pid]
        if conn in ready:
            try:
                if not _serve_request(conn, children, ctx, sig_r, sig_w, client, personal=personal):
                    return
            except (EOFError, OSError):
                return


# What a person's serve may have open, as a hard limit it cannot raise again (limit_person_files).
PERSON_OPEN_FILES = 65536
# What a serve may have open, as the soft limit it raises its own to at its start (raise_serve_open_files).
SERVE_OPEN_FILES = 65536
# [the soft open-file limit the serve started with], recorded before raise_serve_open_files raised it:
# a person's serve takes it back (limit_person_files). The personal warm parent, a new interpreter, is
# told it in its spec (_ExecParent), and everything forked inherits it.
_STARTED_SOFT: list = [None]


def raise_serve_open_files() -> None:
    """Raise this serve's soft open-file limit, at its start, to its hard limit or SERVE_OPEN_FILES,
    whichever is smaller, and record the soft limit it started with. A serve at the usual soft limit
    of 1,024 ran out of descriptors under load. Its waits use poll (rsi_core.fdwait), which a
    descriptor numbered 1,024 or more does not break, as it breaks select. A person's serve takes the
    started limit back (limit_person_files), so a person's code runs under the limit it always had."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if _STARTED_SOFT[0] is None:
        _STARTED_SOFT[0] = soft
    want = SERVE_OPEN_FILES if hard == resource.RLIM_INFINITY else min(SERVE_OPEN_FILES, hard)
    if soft != resource.RLIM_INFINITY and soft < want:
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))


def limit_person_files() -> None:
    """Lower this process's hard open-file limit, for a person's serve at its start, to
    PERSON_OPEN_FILES or half the limit it inherited, whichever is smaller. The kernel refuses to
    pass descriptors over a UNIX socket once the Unix user's count of descriptors in flight passes
    the sender's own limit, and a process can push that count to about its hard limit and no
    further (measured under a user of its own: a hard limit of 2,048 reached 2,200). Every person's
    serve runs as one user, so with this a person cannot reach the limit the front and its warm
    parent pass descriptors under (room_to_pass), and so cannot stop a new serve from starting
   . The soft limit goes back to the one the serve started with, before it raised its own
    (raise_serve_open_files). Everything the serve forks inherits both limits."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    cap = PERSON_OPEN_FILES if hard == resource.RLIM_INFINITY else min(PERSON_OPEN_FILES, hard // 2)
    started = _STARTED_SOFT[0]
    if started is not None and started != resource.RLIM_INFINITY:
        soft = min(soft, started)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(soft, cap), cap))


#: kept under this name for the fork exchange and its tests; every other sender uses it too
room_to_pass = fdpull.room_to_pass


# In place of a transfer's length byte: the sender's kernel refused to pass the descriptors
# (Zygote.fork). A real transfer of up to 254 descriptors never starts with it.
_NO_FDS = b"\xff"


def _recv_fds(stream, nfds: int) -> "Optional[list]":
    """``reduction.recvfds(stream, nfds)``, or None when the sender says its kernel refused the
    transfer (_NO_FDS, with no descriptors). Anything else that is not a transfer raises, as
    recvfds does."""
    import array
    fds = array.array("i")
    msg, ancdata, _flags, _addr = stream.recvmsg(1, socket.CMSG_SPACE(fds.itemsize * nfds))
    if not msg and not ancdata:
        raise EOFError
    if msg == _NO_FDS and not ancdata:
        return None
    if getattr(reduction, "ACKNOWLEDGE", True):
        stream.send(b"A")                     # where reduction.sendfds waits for an acknowledgement
    if len(ancdata) == 1:
        level, kind, data = ancdata[0]
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS and len(data) % fds.itemsize == 0:
            fds.frombytes(data)
            if len(fds) % 256 == msg[0]:
                return list(fds)
    raise RuntimeError("Invalid data received")


def _serve_request(conn, children, ctx, sig_r, sig_w, client, *, personal=False):
    """One serve owns this fork channel and its process tree."""
    msg = conn.recv()
    if not (isinstance(msg, tuple) and msg and msg[0] == "fork"):
        return False
    _tag, target, args, kwargs, nfds, *_kind = msg
    if not personal:
        _read_skipped_rows()                    # so this worker inherits the row reader, once it can be read
    # the zygote a person's serve forked for itself (_inherited_main): see Zygote._pull
    pull = fdpull.on() and getattr(multiprocessing.current_process(), "confined_fork_server", False)
    with socket.fromfd(conn.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        fds = fdpull.recv(stream, nfds, from_pid=os.getppid()) if pull else _recv_fds(stream, nfds)
        if fds is None:
            wire_send(conn, ["failed", "the caller's kernel refused to pass the fork's descriptors"])
            return True
        read_status, write_status = os.pipe()
        close = [sig_r, sig_w, read_status] + [status for _process, status in children.values()]
        if personal and not getattr(multiprocessing.current_process(), 'confined_fork_server', False):
            close.extend(fd for fd in _pipe_descriptors() if fd not in fds)
        # multiprocessing keeps two sentinel pipe ends per previous fork. Neither
        # may cross into a later person's backend or another worker.
        for process, _status in children.values():
            close.extend(process._popen.finalizer._args)
        try:
            process = ctx.Process(target=_forked,
                args=(target, args, kwargs, fds, close, (conn, stream), client, personal, os.getpid()),
                daemon=True, name="kscope-worker")
            process.personal = personal
            process.start()
        except BaseException as exc:
            os.close(read_status)
            os.close(write_status)
            wire_send(conn, ["failed", f"{type(exc).__name__}: {exc}"])
            return True
        finally:
            for fd in fds:
                os.close(fd)
        children[process.pid] = process, write_status
        try:
            wire_send(conn, ["forked", process.pid, peak_rss_bytes()])
            if pull:
                fdpull.send(stream, [read_status])
            else:
                with room_to_pass():
                    reduction.sendfds(stream, [read_status])
        finally:
            os.close(read_status)
    conn.recv()  # The serve holds the child's pidfd before its parent may reap it.
    return True


def _read_skipped_rows() -> None:
    """Read the rows this zygote's warm-up skipped while a bake of the fleet's row evidence was pending (_warm), once
    none is, here on the zygote's one thread before a fork, so this worker and every later one inherit the row
    reader, as all did when the warm-up read the rows. The first fork after the bake waits for the read (about
    0.5 s); while the bake is pending each fork pays a check that builds nothing (sched.read_skipped_rows says what
    it reads, with row_rw's bake off), and afterwards a dictionary check. It starts no bake and no
    thread. A failure leaves the rows for the next fork. If the front's bake fails without leaving a record (a
    part killed at a memory cap, say), a bake stays pending, so this reads nothing, and each worker forked from
    then on tries the bake itself in its own prewarm: each starts a baker that waits for the box-wide lock of the
    evidence file and then finds it baked or bakes it. Before this change the warm parent tried it once, and its
    workers inherited a reader that loaded the fleet on its first untrusted row. The next warm parent's start
    gives the front another try (start_row_evidence_bake)."""
    try:
        import kerneltools.sassedit as se
        if se.read_skipped_rows():
            # as at the warm-up's end: a worker's garbage collection never touches the reader's pages
            gc.collect()
            gc.freeze()
    except Exception:                           # noqa: BLE001 - the next fork tries again
        pass


def _fill(value, conns: List[Connection]):
    if isinstance(value, FdSlot):
        return conns[value.index]
    if isinstance(value, tuple):
        return tuple(_fill(v, conns) for v in value)
    if isinstance(value, dict):
        return {k: _fill(v, conns) for k, v in value.items()}
    return value


def personal_shutdown(handler=None):
    """Keep the personal fork's terminating signal bound through target setup.

    A backend supplies its ordinary graceful stop. Lane workers unwind their
    operation, whose tool contexts cancel owned process groups before returning
    to the fork wrapper's final session cleanup.
    """
    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if handler is not None:
            handler(signum, frame)
            return
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)


# The root serve's KernelBox names, which never stay in a person's environment: its KernelBox's
# URL, its token (which reaches every user's jobs there), the registries and files that name others,
# and that token's client name. rsi_core.live_optin.BOUNDARY_VARS adds the rest of KernelBox's own.
_ROOT_KBOX_NAMES = ("KBOX_MCP_URL", "KBOX_MCP_TOKEN", "KBOX_MCP_TOKEN_FILE", "KBOX_MCP_BOUNDARY",
                    "KBOX_MCP_AGENT", "KBOX_MCP_CLIENT_ID", "KSCOPE_KBOX_TOKEN_NAME")
# The supervisor's names for the people's KernelBox (selfhost/kernelgod.py:personal_kbox_env),
# which checks the persons' token before the serve starts (selfhost/installer.py:person_token). The
# front reads them and hands each person's serve the URL and that person's own credential in its start
# config (private_remote.person_kbox), so the token never reaches the warm parent's environment
# (person_environment) nor any person's serve.
_PEOPLE_NAMES = ("KSCOPE_PERSONAL_KBOX_URL", "KSCOPE_PERSONAL_KBOX_TOKEN")


def people_kbox() -> tuple:
    """(url, persons' token) of the people's KernelBox, from the root serve's environment, from which
    the front makes each person's start config pair (private_remote.person_kbox): ("", "") when the
    install names none, which leaves every person's serve GPU-off."""
    return tuple(os.environ.get(name, "").strip() for name in _PEOPLE_NAMES)
# A personal fork's own KernelBox client id, which it sends on its calls outside an operation (the
# status's GPU queue) in place of the root's name; KernelBox runs every call that bears the person's
# own credential as that credential's id all the same.
PERSON_CLIENT_PREFIX = "person-"
# [(url, credential)] of the people's KernelBox, which a person's serve takes from its start config
# (personal_backend._bootstrap) and its own forks inherit
_PEOPLE: list = []
# [(reason, hint)] of a personal fork that person_kernelbox left GPU-off, which its forks inherit
_GPU_OFF: list = []
# [whether KBOX_MCP_OFFLINE was set before the first personal fork set it]
_STARTER_OFFLINE: list = []


def person_kernelbox(people: Optional[tuple] = None) -> None:
    """In a personal fork (a person's backend, or a process that backend forks), drop the root
    serve's KernelBox names, from os.environ and from the start-up copy /proc/self/environ shows
    (personal_backend.scrub_environment), and send KernelBox calls to the KernelBox the install names
    for people, KSCOPE_PERSONAL_KBOX_URL with its token KSCOPE_PERSONAL_KBOX_TOKEN.
   A person's serve calls it first with ``people``,
    the pair its front sent in its start config: that KernelBox's URL and the person's own credential,
    which the front makes from the persons' token (private_remote.person_kbox) and which KernelBox runs
    only as that person. Each later fork of that serve calls it with none and keeps the pair it
    inherited; a process with no pair yet reads the two names from its own environment, as one started
    from the root serve's environment has them. It must keep nothing of a person's GPU work: a storeless
    KernelBox (the install's own, shared with the root serve). Only personal forks read the two, so the
    root serve keeps its own token. The pair becomes the fork's KBOX_MCP_URL and KBOX_MCP_TOKEN, so its
    own forks and the tools they start have them too, and a helper that drops KBOX_MCP_TOKEN
    (personal_backend.without_kernelbox) has none; whoever holds the credential acts at KernelBox only
    as that person. Calls outside an operation send a client id of the fork's own, which its forks
    inherit and which keeps the root's name out of their environment.

    Without both names set, the fork is GPU-off with the plain refusal's words, so a person's GPU
    work is refused without contacting any KernelBox. It is GPU-off with its own words too when a
    proxy the serve reaches that KernelBox through stays out (person_proxy_refusal), so a
    person's call never takes another way. Running it again in a fork of a fork changes nothing."""
    from rsi_core.live_optin import BOUNDARY_VARS
    from .personal_backend import scrub_environment
    first = not _PEOPLE
    if first:
        _PEOPLE.append(people_kbox() if people is None else tuple(people))
        # whether whoever started the serve set KBOX_MCP_OFFLINE, before this sets it (person_offline)
        _STARTER_OFFLINE[:] = [(os.environ.get("KBOX_MCP_OFFLINE") or "").strip().lower()
                               not in ("", "0", "false", "no", "off")]
    url, token = _PEOPLE[0]
    client = os.environ.get("KBOX_MCP_CLIENT_ID", "")
    scrub_environment(tuple(dict.fromkeys((*_ROOT_KBOX_NAMES, *BOUNDARY_VARS, *_PEOPLE_NAMES))))
    import secrets
    os.environ.update(
        # nor a KernelBox found in a config directory
        KBOX_MCP_DISCOVER="0",
        # set here, so _forked never gives a person's fork the zygote's own, the root's name
        KBOX_MCP_CLIENT_ID=client if client.startswith(PERSON_CLIENT_PREFIX)
        else PERSON_CLIENT_PREFIX + secrets.token_hex(8))
    from .. import kbox_client
    if url and token and not _PROXY_REFUSED:
        os.environ.update(KBOX_MCP_URL=url, KBOX_MCP_TOKEN=token)
        _GPU_OFF.clear()
        if first:
            # The people's KernelBox may be the root's own, under another token, and some of the
            # client's caches are keyed by the endpoint alone, so the first personal fork forgets
            # what the root heard; its own forks keep what it learns.
            kbox_client.reset_probe_cache()
        return
    from rsi_core import mcp
    os.environ["KBOX_MCP_OFFLINE"] = "1"           # a process it spawns stays GPU-off too
    # a proxy that could not cross names its own words (person_proxy_refusal)
    _GPU_OFF[:] = [_PROXY_REFUSED[0] if _PROXY_REFUSED
                   else (kbox_client.GPU_OFF_HERE, kbox_client.GPU_OFF_HINT)]
    mcp.set_offline(*_GPU_OFF[0])


def person_offline() -> bool:
    """Whether person_kernelbox set KBOX_MCP_OFFLINE in this process itself, for a person with no
    people's KernelBox, rather than whoever started the serve (the cpu tier, an offline smoke)."""
    return bool(_GPU_OFF) and not any(_STARTER_OFFLINE)


def person_gpu_off_words() -> tuple:
    """(reason, hint) of a personal fork left GPU-off, else (None, None): one without a people's
    KernelBox, or one whose KernelBox turned out storeless under a token that is not person-tier
    (kbox_client.private_refusal). Each operation sets the process's offline words afresh
    (op_worker.run_op_here), so it takes these when it has none."""
    if _GPU_OFF:
        return _GPU_OFF[0]
    from ..kbox_client import private_refusal
    return private_refusal()


def _forked(target: Callable, args: Tuple, kwargs: dict, fds: List[int],
            close: List[int], objects: Tuple, client: Optional[str] = None,
            die_with_parent=False, parent_pid=None) -> None:
    """A worker's first moments in the child: drop the zygote's descriptors (its pipe and socket
    through their own objects, which would otherwise close those numbers again later), its
    SIGCHLD wakeup and its Ctrl-C, then run as a spawned worker would, exit handlers included."""
    for fd in close:
        try:
            os.close(fd)
        except OSError:
            pass
    for obj in objects:
        try:
            obj.close()
        except OSError:
            pass
    signal.set_wakeup_fd(-1)
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    if die_with_parent:
        # Personal forks use their own fork context. They do not own the public
        # spawn context's shared resource-tracker pipe.
        from multiprocessing import resource_tracker
        tracker = resource_tracker._resource_tracker
        tracker._fd, tracker._pid = None, None
        os.setsid()
        personal_shutdown()
        try:
            _proc.set_pdeathsig(signal.SIGTERM, expected_ppid=parent_pid)
        except _proc.ParentGoneError:
            os._exit(1)
        except OSError:
            raise RuntimeError("personal_parent_death_signal_unavailable") from None
        if _PEOPLE:
            # a fork of a person's serve; the serve itself, the warm parent's first fork, takes the people's
            # KernelBox from its start config first thing (personal_backend._bootstrap)
            person_kernelbox()
    signal.signal(signal.SIGINT, signal.default_int_handler)
    # A forked Process clears the exit handlers it inherits and ends in os._exit, which runs none,
    # where a spawned worker's sys.exit runs them all: the nvdisasm memo's prune and count flush
    # (registered at its import, in the zygote) and the worker's own, such as the patch pointer
    # drain. So the inherited one is registered again and all of them run when the worker ends.
    nvd = sys.modules.get("rsi_core.nvdisasm")
    if callable(getattr(nvd, "at_exit", None)):
        atexit.register(nvd.at_exit)
    from . import op_worker
    op_worker._FIRST_OP_DONE.clear()
    conns = [Connection(fd) for fd in fds]
    try:
        if die_with_parent:
            from kerneltools import workflow_pool
            if workflow_pool.enabled():
                # This public phase has not received any person's configuration.
                # Preserve only the Git control facts the confined identity needs.
                workflow_pool.preload_git_identity()
        if client and not os.environ.get("KBOX_MCP_CLIENT_ID"):
            os.environ["KBOX_MCP_CLIENT_ID"] = client
        target(*_fill(tuple(args), conns), **_fill(dict(kwargs), conns))
    finally:
        if die_with_parent:
            from .worker_pool import finish_personal_session
            finish_personal_session()
        atexit._run_exitfuncs()
