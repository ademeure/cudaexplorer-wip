"""Scratch directories owned by a process, reclaimed once it is gone: $TMPDIR/<purpose>-<uid>/
<pid>-<start>-*, and siblings whose creator no longer runs are removed before a new one is made.
Only from the initial pid namespace; never a live creator's dir, a foreign name, a
symlink or anything under a foreign parent. Also the guarded signal helpers."""
from __future__ import annotations

import os
import re
import shutil
import stat
import sys
import tempfile

#: ``<pid>-<start>-<mkdtemp suffix>``; ``start`` is ``x`` where it is unknown
NAME = re.compile(r"(\d{1,10})-(\d{1,20}|x)-[A-Za-z0-9_]+")
#: the initial pid namespace: the kernel's fixed PROC_PID_INIT_INO
INIT_PID_NS = "pid:[4026531836]"


#: where /proc's mount options are read (a test points it elsewhere)
MOUNTINFO = "/proc/self/mountinfo"


#: the hidepid answer keep_proc_view read before a read jail; empty until then
_KEPT_HIDDEN: list = []


def keep_proc_view() -> None:
    """Read /proc's mount options now and keep the answer for every later sees_all_processes call. A
    process about to lose read access to its own mountinfo calls it first (a person's serve, in
    studio/kernelscope/src/lineinfo_split/serve/personal_backend.py:confine_reads), so it and the workers it
    forks still reclaim and still name their dirs as the host's: a fork's own mountinfo is outside the jail
    its parent made. A read that fails keeps the answer a jailed parent handed down (a worker that confines
    again), and with none kept the next call reads again and fails closed. Never raises."""
    hidden = _read_proc_hides_processes()
    if hidden is not None:
        _KEPT_HIDDEN[:] = [hidden]


def _proc_hides_processes() -> bool:
    if _KEPT_HIDDEN:
        return _KEPT_HIDDEN[0]
    hidden = _read_proc_hides_processes()
    return True if hidden is None else hidden


def _read_proc_hides_processes() -> "bool | None":
    """Is /proc mounted with a hidepid option? hidepid=4 (ptraceable) hides even a live process of this
    user that made itself undumpable, as a sandbox does. None when mountinfo cannot be read."""
    try:
        with open(MOUNTINFO, "rb") as f:
            text = f.read()                    # whole: a /proc mount past any cut would be missed
    except OSError:
        return None
    hidden = False
    for ln in text.split(b"\n"):
        head, sep, tail = ln.partition(b" - ")
        fields, rest = head.split(), tail.split()
        if sep and len(fields) > 4 and fields[4] == b"/proc" and rest[:1] == [b"proc"]:
            opts = rest[2].split(b",") if len(rest) > 2 else []
            hidden = any(o.startswith(b"hidepid=") and o not in (b"hidepid=0", b"hidepid=off") for o in opts)
    return hidden


def sees_all_processes() -> bool:
    """Is this process in the initial pid namespace, with a /proc that hides no process? The one rule
    for every check that removes or kills on a "that pid is gone" verdict; read on every call, except the
    mount options a jailed process kept before its jail (keep_proc_view)."""
    try:
        if os.readlink("/proc/self/ns/pid") != INIT_PID_NS:
            return False
    except OSError:
        return False
    return not _proc_hides_processes()


def _uid() -> str:
    return str(os.getuid()) if hasattr(os, "getuid") else "u"


def start_time(pid: int) -> str:
    """The process start time in clock ticks since boot, or ``x``: with the pid it names one
    process."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
    except OSError:
        return "x"
    # field 22; the command (field 2) may hold spaces and parentheses
    fields = data[data.rfind(b")") + 2:].split()
    return fields[19].decode() if len(fields) > 19 else "x"


def alive(pid: int, start: str) -> bool:
    """Whether pid, started at start, still runs; when it cannot tell, yes."""
    if pid == os.getpid():
        now = start_time(pid)
        return start == "x" or now == "x" or now == start
    if not sees_all_processes():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass            # it exists; another user's process
    except (OSError, OverflowError, ValueError):
        return True     # cannot tell: keep the directory
    if start == "x":
        return True
    now = start_time(pid)
    return now == "x" or now == start


def pid_namespace() -> str:
    """This process's pid namespace (``pid:[<inode>]``), or "" when /proc cannot tell."""
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return ""


def alive_in(pid: int, start: str, namespace: str) -> bool:
    """alive() for a pid recorded with its start time in the pid ``namespace``: from a process of that
    namespace, whichever it is (a container's serve and its workers), the pair names one process when /proc
    hides none, so a pid a later process reuses reads as gone. From another namespace the pid is a number
    of that one's, so it cannot tell: yes. Without a namespace recorded it is alive()."""
    if not namespace:
        return alive(pid, start)
    if namespace != pid_namespace() or _proc_hides_processes():
        return True
    if pid == os.getpid():
        return start == "x" or start_time(pid) in ("x", start)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass            # it exists; another user's process
    except (OSError, OverflowError, ValueError):
        return True     # cannot tell
    if start == "x":
        return True
    now = start_time(pid)
    return now == "x" or now == start


def _own(st) -> bool:
    if not stat.S_ISDIR(st.st_mode):
        return False
    return not hasattr(os, "getuid") or st.st_uid == os.getuid()


def own_dir(path: str, *, dir_fd=None) -> bool:
    """A real directory (not a symlink) this user owns."""
    try:
        st = os.lstat(path, dir_fd=dir_fd) if dir_fd is not None else os.lstat(path)
    except OSError:
        return False
    return _own(st)


def _private(path: str) -> bool:
    try:
        st = os.lstat(path)
        if not _own(st):
            return False
        if stat.S_IMODE(st.st_mode) & 0o077:
            from .private_tmp import refuse_if_others_wrote
            refuse_if_others_wrote(path)    # never chmod a dir others may have written into
            os.chmod(path, 0o700, follow_symlinks=False)
            return own_dir(path) and not stat.S_IMODE(os.lstat(path).st_mode) & 0o077
    except (OSError, NotImplementedError):
        return False
    return True


def parent_path(purpose: str, base=None) -> str:
    """The producer's process-scratch parent, without creating or reclaiming it."""
    return os.path.join(base or tempfile.gettempdir(), f"{purpose}-{_uid()}")


def parent(purpose: str, base=None):
    """``<base>/<purpose>-<uid>``, ``base`` defaulting to ``$TMPDIR``, made 0700; None when that
    path is not a directory this user owns (a symlink or another user's entry), or is one others
    could have written into (rsi_core.private_tmp.refuse_if_others_wrote)."""
    path = parent_path(purpose, base)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError:
        return None
    return path if _private(path) else None


def prefix(pid=None) -> str:
    """``<pid>-<start>-``, or ``ns-<pid>-<start>-`` where this process cannot see every process (a pid
    namespace of its own, or a /proc mounted with hidepid): a name no reclaimer judges."""
    pid = os.getpid() if pid is None else pid
    tag = "" if sees_all_processes() else "ns-"
    return f"{tag}{pid}-{start_time(pid)}-"


#: open a directory without following a symlink at its last component
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)


def _open_walked(path: str) -> int:
    """A handle of the directory ``path``, opened one component at a time from ``/`` without following a
    symlink at any of them, so a parent or any ancestor swapped for a link is refused (OSError). The steps
    on the way are O_PATH handles, which a read jail allows where it refuses reading ``/`` (a person's
    serve, studio/kernelscope/src/lineinfo_split/serve/personal_backend.py:confine_reads); only ``path``
    itself is opened for reading."""
    parts = [p for p in os.path.abspath(path).split("/") if p]
    step = _DIR_FLAGS & ~os.O_RDONLY | getattr(os, "O_PATH", os.O_RDONLY)
    fd = os.open("/", step if parts else _DIR_FLAGS)
    try:
        for i, part in enumerate(parts):
            nxt = os.open(part, _DIR_FLAGS if i == len(parts) - 1 else step, dir_fd=fd)
            os.close(fd)
            fd = nxt
    except BaseException:
        os.close(fd)
        raise
    return fd


def _remove_at(fd: int, name: str, files: bool = False) -> bool:
    """Remove the directory ``name`` this user owns under the open directory ``fd``, or with ``files`` a
    regular file it owns, never following a symlink; True when it is gone. rmtree(dir_fd=) is 3.11+, and
    without it or without fd-based removal nothing is removed (a leak, never a wrong removal)."""
    if sys.version_info < (3, 11) or not shutil.rmtree.avoids_symlink_attacks:
        return False
    if not name or "/" in name or name in (".", ".."):   # one entry of fd, never a path through a link
        return False
    try:
        st = os.lstat(name, dir_fd=fd)
    except OSError:
        return False
    if files and stat.S_ISREG(st.st_mode) and (not hasattr(os, "getuid") or st.st_uid == os.getuid()):
        try:
            os.unlink(name, dir_fd=fd)
        except OSError:
            return False
        return True
    if not _own(st):                   # a symlink is never followed or removed
        return False
    shutil.rmtree(name, dir_fd=fd, ignore_errors=True)
    try:
        os.lstat(name, dir_fd=fd)
    except FileNotFoundError:
        return True
    except OSError:
        pass
    return False


def remove(parent_dir: str, name: str) -> bool:
    """Remove the directory or regular file ``parent_dir/name`` this user owns through one handle of
    ``parent_dir``, opened without following a symlink at any component, so a parent or an ancestor swapped
    for a link after the caller's checks is never walked into; True when it is gone. The caller passes a
    path it resolved itself (a symlink in it is refused, never followed)."""
    try:
        fd = _open_walked(parent_dir)
    except OSError:
        return False                   # missing, or a symlink on the way
    try:
        return _remove_at(fd, name, files=True)
    except OSError:
        return False
    finally:
        os.close(fd)


def reclaim(parent_dir) -> list:
    """Remove the <pid>-<start>-* directories of parent_dir whose creator has exited; return their
    paths."""
    gone = []
    if not parent_dir or not sees_all_processes():
        return gone
    # Everything below works on one open handle of the parent, so a parent
    # swapped for a symlink after the check is never walked into.
    try:
        # its base resolved now, then walked without following a link (the temp dir may be one)
        fd = _open_walked(os.path.join(os.path.realpath(os.path.dirname(os.path.abspath(parent_dir))),
                                       os.path.basename(os.path.abspath(parent_dir))))
    except OSError:
        return gone                    # missing, or a symlink on the way
    try:
        if not _own(os.fstat(fd)):
            return gone
        for name in os.listdir(fd):
            m = NAME.fullmatch(name)
            if m and not alive(int(m.group(1)), m.group(2)) and _remove_at(fd, name):
                gone.append(os.path.join(parent_dir, name))
    except OSError:
        pass
    finally:
        os.close(fd)
    return gone


def make(purpose: str, *, flat_prefix: str, base=None) -> str:
    """A new directory this process owns under parent(purpose, base), after reclaiming dead
    siblings; else a flat <base>/<flat_prefix>*. A directory the process keeps across tasks passes
    ``base=private_tmp.lasting_tempdir()``."""
    p = parent(purpose, base)
    if p is None:
        return tempfile.mkdtemp(prefix=flat_prefix, dir=base)
    reclaim(p)
    return tempfile.mkdtemp(prefix=prefix(), dir=p)


# Guarded signals: a test's killpg(1) once SIGKILLed every process of the user (killpg(1) is kill(-1)).

class SignalRefused(ProcessLookupError, PermissionError):
    """A guarded signal that was not sent: both ProcessLookupError and PermissionError, so existing
    handlers read it as nothing signalled."""


def signal_group(pgid, sig, *, own_ok: bool = False) -> None:
    """os.killpg, refused unless pgid is an int above 1 (killpg(1) is kill(-1)) and not the
    caller's own group (unless own_ok)."""
    if not isinstance(pgid, int) or isinstance(pgid, bool) or pgid <= 1:
        raise SignalRefused(f"refused to signal process group {pgid!r}: "
                            "not a real group (<= 1 means every process)")
    if pgid == os.getpgrp() and not own_ok:
        raise SignalRefused(f"refused to signal process group {pgid}: it is "
                            "this process's own group")
    os.killpg(pgid, sig)


def signal_popen(proc, sig) -> None:
    """proc.send_signal(sig) through signal_pid: Popen.kill() would signal a group for a half-
    mocked pid of 0 or -1. Nothing once it has a returncode."""
    if getattr(proc, "returncode", None) is not None:
        return
    poll = getattr(proc, "poll", None)
    if callable(poll) and poll() is not None:
        return
    signal_pid(getattr(proc, "pid", None), sig)


def signal_pid(pid, sig) -> None:
    """os.kill, refused unless pid is an int above 1 (0 and negatives signal groups, 1 is init)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        raise SignalRefused(f"refused to signal pid {pid!r}: not a single "
                            "process (<= 1 reaches groups or init)")
    os.kill(pid, sig)
