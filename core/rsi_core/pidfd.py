"""Linux pidfd wrapper and process-session pin/stop/kill helpers.

Standard library only (Python >= 3.11).
"""
from __future__ import annotations

import contextlib
import errno
import os
import signal
import sys
from typing import Callable, Iterable, List, Optional, Tuple

from . import fdwait

__all__ = [
    "PidFd",
    "available",
    "session_of",
    "session_members",
    "pin_member",
    "unpin",
    "pin_session",
    "stop_session",
    "kill_pinned",
    "kill_session",
]


#: the system calls' numbers, the same on every Linux arch that has them (the shared table new calls are given,
#: x86-64 and arm64 included)
_SYS_PIDFD_SEND_SIGNAL, _SYS_PIDFD_OPEN = 424, 434
#: [libc's syscall(2) through ctypes, or None off Linux], looked up once (_syscall)
_LIBC_SYSCALL: list = []
#: [whether pidfd_open works here], asked once (available)
_AVAILABLE: list = []


def _syscall():
    """libc's ``syscall`` function, or None off Linux or where ctypes cannot reach it. It makes no callback, so
    ctypes writes no trampoline (serve/zygote.py _ExecParent)."""
    if not _LIBC_SYSCALL:
        fn = None
        if sys.platform.startswith("linux"):
            try:
                import ctypes
                fn = ctypes.CDLL(None, use_errno=True).syscall
                fn.restype = ctypes.c_long
            except (OSError, AttributeError, ImportError):
                fn = None
        _LIBC_SYSCALL.append(fn)
    return _LIBC_SYSCALL[0]


def _call(number: int, *args) -> int:
    """System call ``number`` with C int ``args`` through libc; its result, or OSError with its errno."""
    import ctypes
    fn = _syscall()
    if fn is None:
        raise OSError(errno.ENOSYS, "pidfd system calls are unavailable here")
    out = fn(number, *(ctypes.c_int(a) if isinstance(a, int) else a for a in args))
    if out < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return out


def pidfd_open(pid: int, flags: int = 0) -> int:
    """``os.pidfd_open``, or the system call itself where Python was built without it, as uv's managed CPython for
    Linux is. A kernel without it (before 5.3) refuses with ENOSYS either way."""
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid, flags)
    return _call(_SYS_PIDFD_OPEN, int(pid), int(flags))


def pidfd_send_signal(fd: int, sig: int) -> None:
    """``signal.pidfd_send_signal``, or the system call itself where Python lacks it (pidfd_open)."""
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(fd, sig)
        return
    import ctypes
    _call(_SYS_PIDFD_SEND_SIGNAL, int(fd), int(sig), ctypes.c_void_p(None), 0)


#: errors of a probe that say nothing of the kernel: out of descriptors or memory for now. Such a probe answers
#: False and is not kept, so the next call asks again
_PASSING = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EAGAIN, errno.EINTR})


def available() -> bool:
    """Whether pidfds work here, proved once by opening one on this process and sending it signal 0 through it
    (pidfd_open, pidfd_send_signal: Python's, or the system calls themselves where Python lacks them). A kernel
    without either answers False for good; a probe that failed for want of descriptors or memory answers False
    and is asked again next time."""
    if not _AVAILABLE:
        try:
            fd = pidfd_open(os.getpid())
            try:
                pidfd_send_signal(fd, 0)
            finally:
                os.close(fd)
            ok = True
        except OSError as e:
            if e.errno in _PASSING:
                return False
            ok = False
        _AVAILABLE.append(ok)
    return _AVAILABLE[0]


class PidFd:
    """RAII wrapper around a Linux process file descriptor (``pidfd_open``)."""

    def __init__(self, pid: Optional[int] = None, *, fd: Optional[int] = None,
                 own: bool = True) -> None:
        self._own = bool(own)
        if fd is not None:
            self.pid = int(pid) if pid is not None else None
            self._fd = int(fd)
            return
        if pid is None:
            raise ValueError("PidFd requires pid or fd")
        self.pid = int(pid)
        self._fd = pidfd_open(self.pid)

    @classmethod
    def from_fd(cls, fd: int, pid: Optional[int] = None, *, own: bool = True) -> "PidFd":
        """Wrap an existing pidfd integer without calling ``os.pidfd_open``."""
        return cls(pid, fd=fd, own=own)

    @property
    def fd(self) -> int:
        return self._fd

    @property
    def closed(self) -> bool:
        return self._fd < 0

    def fileno(self) -> int:
        if self._fd < 0:
            raise ValueError("I/O operation on closed PidFd")
        return self._fd

    def poll_exit(self, timeout_s: Optional[float] = 0.0, *, strict: bool = False) -> bool:
        """Whether the process has exited (or the fd is closed/invalid) within ``timeout_s``.

        A poll that fails reads as "exited", which suits a caller that goes on to signal through the same
        handle and learns the truth there. With ``strict`` the failure raises, for a caller that takes "exited"
        as proof and acts on it (closing what it still holds for the process, say), and so does a closed or
        negative handle, which polls nothing and proves nothing (ValueError, as poll gives for it)."""
        if self._fd < 0:
            if strict:
                raise ValueError("a closed PidFd cannot show that its process has exited")
            return True
        try:
            return fdwait.readable(self._fd, timeout_s)
        except (OSError, ValueError):
            if strict:
                raise
            return True

    def send_signal(self, sig: int) -> None:
        """Send ``sig`` to the pinned process (pidfd_send_signal)."""
        if self._fd < 0:
            raise ProcessLookupError("pidfd is closed")
        pidfd_send_signal(self._fd, sig)

    def detach(self) -> int:
        """Relinquish ownership of the underlying descriptor and return it."""
        fd = self._fd
        self._fd = -1
        self._own = False
        return fd

    def close(self) -> None:
        """Close the underlying descriptor if owned and open."""
        fd = self._fd
        if fd >= 0:
            self._fd = -1
            if self._own:
                with contextlib.suppress(OSError):
                    os.close(fd)

    def __enter__(self) -> "PidFd":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_own", False) and getattr(self, "_fd", -1) >= 0:
            self.close()


def _as_handle(handle: object) -> PidFd:
    return handle if isinstance(handle, PidFd) else PidFd.from_fd(int(handle), own=False)


def _proc_pid_and_alive(proc, is_alive: Optional[Callable[[], bool]] = None
                        ) -> Tuple[Optional[int], Callable[[], bool]]:
    """``(pid, alive)`` of ``proc``: a pid, or an object with ``pid`` and ``is_alive()``.

    A bare pid given without ``is_alive`` counts as alive at every look, so the caller holds the proof
    that it is. An object with no ``is_alive`` raises AttributeError at the first look, as
    ``proc.is_alive()`` does, and is never taken for a live one."""
    if isinstance(proc, int):
        return proc, (is_alive if is_alive is not None else (lambda: True))
    pid = getattr(proc, "pid", None)
    return pid, (is_alive if is_alive is not None else (lambda: proc.is_alive()))


def session_of(pid: int) -> Optional[int]:
    """Return ``os.getsid(pid)`` or ``None`` if the process has exited. Public kernel session metadata,
    read without reading another process's body. Any other failure raises: a session that cannot be
    read is not an empty one."""
    try:
        return os.getsid(pid)
    except ProcessLookupError:
        return None


def session_members(sid: int) -> List[int]:
    """Return live PIDs in session ``sid`` other than its leader, from ``/proc`` (``[]`` where there is
    none). A ``/proc`` that cannot be listed raises, because an unread session must never pass for an
    empty one: a caller that kills to quiescence would then report a tree as gone that it never saw."""
    names = os.listdir("/proc")
    return [int(n) for n in names
            if n.isdigit() and int(n) != sid and session_of(int(n)) == sid]


def pin_member(member: int, sid: int) -> Optional[PidFd]:
    """Open a ``PidFd`` for ``member`` and verify it is alive and still in session ``sid``.

    The pidfd is taken before the session is read, so a pid recycled in between is never pinned. None
    only when the process is gone or in another session. Every other failure to open the pidfd (no
    descriptors left, for one) raises, so that a caller never reads "could not look" as "dead"."""
    try:
        pfd = PidFd(member)
    except ProcessLookupError:
        return None
    try:
        if not pfd.poll_exit(0) and session_of(member) == sid:
            return pfd
    except BaseException:
        pfd.close()
        raise
    pfd.close()
    return None


def unpin(pins: Iterable[Tuple[int, object]]) -> None:
    """Close every pinned handle in ``pins``."""
    for _pid, handle in pins:
        if isinstance(handle, PidFd):
            handle.close()
        else:
            with contextlib.suppress(OSError):
                os.close(int(handle))


def pin_session(proc, *, is_alive: Optional[Callable[[], bool]] = None) -> List[Tuple[int, PidFd]]:
    """Return ``[(pid, PidFd)]`` for every live non-leader member of ``proc``'s session, read while
    ``proc`` is provably alive, or ``[]`` when that cannot be shown.

    While a session leader runs, its pid is its session's id and no other session's. A leader seen
    alive before and after the read held that pid throughout, so every process read then with that
    session id is the leader's. Each pidfd is taken before its process's session is read, so a pid
    recycled in between is never pinned. A leader already dead proves nothing: its number may name a
    new session by now, so its leftovers are not pinned."""
    pid, alive = _proc_pid_and_alive(proc, is_alive)
    if not isinstance(pid, int) or pid <= 1 or not available():
        return []
    try:
        if not alive() or os.getsid(pid) != pid:
            return []
    except (ProcessLookupError, AttributeError):
        return []
    pins: List[Tuple[int, PidFd]] = []
    try:
        for member in session_members(pid):
            pfd = pin_member(member, pid)
            if pfd is not None:
                pins.append((member, pfd))
    except BaseException:
        unpin(pins)
        raise
    if not alive():
        unpin(pins)
        return []
    return pins


def stop_session(proc, pins: List[Tuple[int, object]], *,
                 is_alive: Optional[Callable[[], bool]] = None,
                 max_rounds: int = 64) -> List[Tuple[int, object]]:
    """SIGSTOP every pinned member, then pin and stop the members that appeared meanwhile, until a
    read finds none new -> all the pins.

    A tool in its own process group is not stopped with the leader's group, so it could start a child
    after the first read; a stopped process starts nothing. Only while ``proc`` is provably alive, as
    :func:`pin_session` reads it. Each new pin goes into ``pins`` at once, so a raise anywhere leaves
    it to the caller's kill or unpin."""
    sid, alive = _proc_pid_and_alive(proc, is_alive)
    if not pins or not isinstance(sid, int):
        return pins
    seen = {pid for pid, _h in pins}
    start = 0
    for _round in range(max_rounds):
        for _pid, handle in pins[start:]:
            with contextlib.suppress(OSError):
                _as_handle(handle).send_signal(signal.SIGSTOP)
        start = len(pins)
        for member in session_members(sid):
            if member in seen:
                continue
            pfd = pin_member(member, sid)
            if pfd is not None:
                pins.append((member, pfd))
                seen.add(member)
        if not alive():
            unpin(pins[start:])        # read after the leader died: its number proves nothing now
            del pins[start:]
            return pins
        if len(pins) == start:
            return pins
    return pins


def kill_pinned(pins: Iterable[Tuple[int, object]], *, sig: int = signal.SIGKILL,
                on_killed: Optional[Callable[[List[int]], None]] = None) -> List[int]:
    """Send ``sig`` to each pinned process still alive, close all handles, and return signalled PIDs."""
    pin_list = list(pins)
    killed: List[int] = []
    try:
        for pid, handle in pin_list:
            pfd = _as_handle(handle)
            if pfd.poll_exit(0):
                continue                      # gone, or a zombie its parent will reap
            try:
                pfd.send_signal(sig)
                killed.append(pid)
            except OSError:
                pass
    finally:
        unpin(pin_list)
    if killed and on_killed is not None:
        on_killed(killed)
    return killed


def kill_session(proc, pins: List[Tuple[int, object]], *,
                 is_alive: Optional[Callable[[], bool]] = None,
                 max_rounds: int = 64,
                 on_killed: Optional[Callable[[List[int]], None]] = None,
                 kill: Optional[Callable[[List[Tuple[int, object]]], object]] = None) -> bool:
    """SIGKILL ``pins``, then read ``proc``'s session again and kill whatever appeared, until a read
    finds no one new -> whether it got there within ``max_rounds``.

    A process with a SIGKILL pending forks no more, and one forked just before its parent's kill is
    read in the next round. Only while ``proc`` is provably alive, as :func:`pin_session` reads it. A
    session that cannot be read raises and is never reported as at rest. ``kill`` replaces
    :func:`kill_pinned` for each batch (it must close the handles it is given), for a caller that
    kills through its own function."""
    if kill is None:
        def kill(batch):
            return kill_pinned(batch, on_killed=on_killed)
    sid, alive = _proc_pid_and_alive(proc, is_alive)
    seen = {pid for pid, _h in pins}
    batch: List[Tuple[int, object]] = pins
    for _round in range(max_rounds):
        kill(batch)
        if not isinstance(sid, int):
            return True
        batch = []
        try:
            for member in session_members(sid):
                if member in seen:
                    continue
                pfd = pin_member(member, sid)
                if pfd is not None:
                    batch.append((member, pfd))
                    seen.add(member)
        except BaseException:
            unpin(batch)
            raise
        if not alive():
            unpin(batch)               # read after the leader died: its number proves nothing now
            return True
        if not batch:
            return True
    kill(batch)
    return False
