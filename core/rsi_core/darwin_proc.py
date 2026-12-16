"""Which pids exist, a pid's session and its argv, answered on macOS (libproc, getsid, KERN_PROCARGS2)
where Linux reads /proc. Another user's argv reads as [] only when the BSD info proves another
uid; EPERM alone never does. Every other failure raises OSError, so a sweep never reads
"could not look" as "nothing there"."""
from __future__ import annotations

import ctypes
import errno
import os
import struct
import sys
from typing import List, Optional

__all__ = ["AVAILABLE", "list_pids", "session_id", "parent_pid", "cmdline_args",
           "rss_bytes", "start_time_ns"]

#: True where this module can answer (macOS).
AVAILABLE = sys.platform == "darwin"

_libproc = None
_libc = None

_PROC_PIDTASKINFO = 4
_PROC_PIDTBSDINFO = 3
_PROC_PIDT_SHORTBSDINFO = 13
_SHORTBSDINFO_SIZE = 64     # sizeof(struct proc_bsdshortinfo); pbsi_uid at 36
_TASKINFO_SIZE = 96         # sizeof(struct proc_taskinfo); resident size at 8
_BSDINFO_SIZE = 136         # sizeof(struct proc_bsdinfo)
_SZOMB = 5                  # proc_bsdinfo.pbi_status of a zombie
_CTL_KERN, _KERN_ARGMAX, _KERN_PROCARGS2 = 1, 8, 49


def _libs():
    global _libproc, _libc
    if _libproc is None:
        _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        _libc = ctypes.CDLL(None, use_errno=True)
    return _libproc, _libc


def list_pids() -> List[int]:
    lib, _ = _libs()
    for _ in range(4):
        n = lib.proc_listallpids(None, 0)
        if n < 0:
            e = ctypes.get_errno()
            raise OSError(e, "proc_listallpids: %s" % os.strerror(e))
        buf = (ctypes.c_int * (n + 512))()
        got = lib.proc_listallpids(buf, ctypes.sizeof(buf))
        if got <= 0:
            # a refused listing returns 0 with EPERM (a sandbox): never "none"
            e = ctypes.get_errno() or errno.EPERM
            raise OSError(e, "proc_listallpids: %s" % os.strerror(e))
        if got < len(buf):          # a full buffer may have been cut short
            return [p for p in buf[:got] if p > 0]
    raise OSError(errno.EAGAIN, "proc_listallpids kept outgrowing its buffer")


def session_id(pid: int) -> Optional[int]:
    try:
        return os.getsid(pid)
    except ProcessLookupError:
        return None


def _bsdinfo(pid: int):
    lib, _ = _libs()
    buf = ctypes.create_string_buffer(_BSDINFO_SIZE)
    r = lib.proc_pidinfo(pid, _PROC_PIDTBSDINFO, ctypes.c_uint64(0), buf,
                         _BSDINFO_SIZE)
    return (buf.raw, 0) if r > 0 else (None, ctypes.get_errno())


def parent_pid(pid: int) -> Optional[int]:
    """The parent of one of this user's processes; None when gone, a zombie, or another user's."""
    raw, e = _bsdinfo(pid)
    if raw is None:
        if e == errno.ESRCH:
            return None
        if e == errno.EPERM and _is_foreign(pid) is not False:
            return None          # gone, or proven another user's
        raise OSError(e, "proc_pidinfo(%d): %s" % (pid, os.strerror(e)))
    status, ppid = struct.unpack_from("<I", raw, 4)[0], struct.unpack_from("<I", raw, 16)[0]
    return None if status == _SZOMB else ppid


def start_time_ns(pid: int) -> Optional[int]:
    """When a process began (its fork; an exec keeps it), in time.time_ns() units and never later
    than the truth (proc_bsdinfo's pbi_start_tvsec and pbi_start_tvusec); None when it is gone or
    cannot be read."""
    raw, _e = _bsdinfo(pid)
    if raw is None:
        return None
    sec, usec = struct.unpack_from("<QQ", raw, 120)
    return sec * 1_000_000_000 + usec * 1_000


def _is_foreign(pid: int) -> Optional[bool]:
    raw, e = _bsdinfo(pid)
    if raw is not None:
        return False
    if e == errno.ESRCH:
        return None
    if e == errno.EPERM:
        uid = _uid(pid)
        if uid is None:
            return None
        if uid != os.geteuid():
            return True
        raise OSError(e, "proc_pidinfo(%d) refused for a process of this user "
                         "(a sandbox?): cannot read the process table" % pid)
    raise OSError(e, "proc_pidinfo(%d): %s" % (pid, os.strerror(e)))


def _uid(pid: int) -> Optional[int]:
    """Raises when refused (a sandbox), so nothing is assumed."""
    lib, _ = _libs()
    buf = ctypes.create_string_buffer(_SHORTBSDINFO_SIZE)
    r = lib.proc_pidinfo(pid, _PROC_PIDT_SHORTBSDINFO, ctypes.c_uint64(0), buf,
                         _SHORTBSDINFO_SIZE)
    if r > 0:
        return struct.unpack_from("<I", buf.raw, 36)[0]
    e = ctypes.get_errno()
    if e == errno.ESRCH:
        return None
    raise OSError(e, "proc_pidinfo(%d, SHORTBSDINFO): %s" % (pid, os.strerror(e)))


def rss_bytes(pid: int) -> Optional[int]:
    """Resident size of one of this user's processes (None when refused/gone)."""
    lib, _ = _libs()
    buf = ctypes.create_string_buffer(_TASKINFO_SIZE)
    r = lib.proc_pidinfo(pid, _PROC_PIDTASKINFO, ctypes.c_uint64(0), buf,
                         _TASKINFO_SIZE)
    return struct.unpack_from("<Q", buf.raw, 8)[0] if r > 0 else None


def cmdline_args(pid: int, errors: str = "surrogateescape") -> Optional[List[str]]:
    foreign = _is_foreign(pid)
    if foreign is None:
        return None
    if foreign:
        return []
    _, libc = _libs()
    argmax = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(argmax))
    if libc.sysctl((ctypes.c_int * 2)(_CTL_KERN, _KERN_ARGMAX), 2,
                   ctypes.byref(argmax), ctypes.byref(size), None, 0) != 0:
        e = ctypes.get_errno()
        raise OSError(e, "sysctl(KERN_ARGMAX): %s" % os.strerror(e))
    buf = ctypes.create_string_buffer(argmax.value)
    size = ctypes.c_size_t(argmax.value)
    if libc.sysctl((ctypes.c_int * 3)(_CTL_KERN, _KERN_PROCARGS2, pid), 3,
                   buf, ctypes.byref(size), None, 0) != 0:
        e = ctypes.get_errno()
        if session_id(pid) is None:        # exited (or a zombie) meanwhile
            return None
        raise OSError(e, "sysctl(KERN_PROCARGS2, %d): %s" % (pid, os.strerror(e)))
    raw = buf.raw[:size.value]
    if len(raw) < 4:
        raise OSError(errno.EIO, "KERN_PROCARGS2 for %d is %d bytes" % (pid, len(raw)))
    (argc,) = struct.unpack_from("<i", raw)
    rest = raw[4:]
    cut = rest.find(b"\0")                 # the executable path, then padding
    rest = rest[cut:].lstrip(b"\0") if cut >= 0 else b""
    return [a.decode("utf-8", errors) for a in rest.split(b"\0")[:argc]]
