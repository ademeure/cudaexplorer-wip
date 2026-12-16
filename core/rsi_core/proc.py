"""A hard address-space cap for child processes, a capped runner, timeouts that a campaign PAUSE
does not use up, and the container's (not the host's) RAM, memory request and CPUs read from its
cgroups. The cap is a shell wrapper: a
Python preexec_fn can deadlock under callers' thread pools. NVDISASM_MEM_CAP sets it (0/none/off
turn it off), else 60% of RAM clamped to [4 GiB, 32 GiB]."""
from __future__ import annotations

import contextlib
import errno
import math
import os
import re
import select
import shlex
import signal
import stat
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple


__all__ = ["MEM_CAP_DEFAULT", "MEM_CAP_FLOOR", "MEM_CAP_RAM_SHARE", "OOM_SCORE_ADJ",
           "mem_cap_bytes", "capped_argv", "data_capped_argv", "run_capped", "OutputCapExceeded", "Cancelled",
           "FREEZE_LOG_ENV", "WAIT_SLICE_S", "frozen_seconds", "open_freeze", "Deadline",
           "communicate_unpaused",
           "run_unpaused",
           "CGROUP_ROOT", "PROC_SELF_CGROUP", "cgroup_memory_limit",
           "cgroup_memory_headroom", "effective_ram_bytes", "effective_cpu_count", "cgroup_v2_dir",
           "cgroup_oom_kills",
           "cgroup_events", "cgroup_procs", "cgroup_populated", "cgroup_kill_and_wait",
           "cgroup_memory_stats",
           "PR_SET_PDEATHSIG", "ParentGoneError", "set_pdeathsig",
           "PROC_PRESSURE_CPU", "cpu_pressure", "cpu_pressure_path",
           "cgroup_memory_request", "container_memory_bound",
           "container_headroom_bytes", "CONTAINER_RESERVE_DEFAULT",
           "TOOL_ENV_ALLOW", "TOOL_ENV_PREFIXES", "TOOL_ENV_NEVER", "TOOL_ENV_PASS_VAR", "tool_env",
           "descendants"]

MEM_CAP_DEFAULT = 32 << 30
MEM_CAP_FLOOR = 4 << 30
MEM_CAP_RAM_SHARE = 0.6
OOM_SCORE_ADJ = 800
CAP_ENV = "NVDISASM_MEM_CAP"
#: Set (to 1) in the environment of a resident helper daemon that a job may leave running in its
#: cgroup, the warm nvdisasm fork server, so kerneltools.workflow_pool's idle workers count it as no
#: owner of that cgroup and leave at their next tick rather than wait for its idle exit.
RESIDENT_HELPER_ENV = "RSI_RESIDENT_HELPER"

#: The only environment names a compile-like child of POSTED code inherits: what the toolchain
#: needs to find and run (its tools, libraries, scratch and locale), and nothing that holds a
#: credential (KBOX_MCP_TOKEN*, KSCOPE_ACTOR_*). A child that can #include or echo a file then
#: has no secret to read. The operator widens it with TOOL_ENV_PASS_VAR.
TOOL_ENV_ALLOW = frozenset({
    "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "PWD", "USER", "LOGNAME", "SHELL", "TERM",
    "LD_LIBRARY_PATH", "LIBRARY_PATH", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH",
    "LANG", "LANGUAGE", "NVDISASM_MEM_CAP",
    # the server's public mode (rsi_core.serve_mode), so a child never runs without it
    "KG_CPU_ONLY",
    # the toolkit epoch and the nvdisasm slot pool, so a child's tools are the same release and
    # pool as its parent's (rsi_core.toolkit, rsi_core.nvdisasm.slot_dir)
    "KG_TOOLKIT_EPOCH", "NVDISASM_SLOT_DIR",
    # a Mac's nvcc is a remote-CUDA shim: it must reach the same Modal profile and environment
    # (selectors and a path, no secret; MODAL_TOKEN_* stays out)
    "MODAL_PROFILE", "MODAL_ENVIRONMENT", "MODAL_CONFIG_PATH",
})
#: Env-name prefixes the toolchain reads (CUDA_*, NVCC_*, PTXAS_*, CUDAFE_*, the C/C++ locale
#: LC_*, KBOX_CUDA_* toolkit pins and the remote-CUDA shims' KG_REMOTE_CUDA_* settings).
#: KBOX_MCP_* is deliberately absent.
TOOL_ENV_PREFIXES = ("CUDA_", "NVCC_", "PTXAS_", "CUDAFE_", "NVVM_", "LC_", "KBOX_CUDA_", "KG_REMOTE_CUDA_")
#: The serve's credentials (the KernelBox boundary's config and tokens, the actor keys): no
#: caller's extra_allow / extra_prefixes passes one, only the operator's TOOL_ENV_PASS_VAR.
TOOL_ENV_NEVER = ("KBOX_MCP_", "KSCOPE_ACTOR_")
#: An operator opt-in: a ``os.pathsep``-separated list of extra names to pass through.
TOOL_ENV_PASS_VAR = "RSI_TOOL_ENV_PASS"


def tool_env(base=None, extra=None, *, extra_allow=(), extra_prefixes=()):
    """The allowlisted environment for a subprocess that compiles or preprocesses POSTED code.

    Keeps only ``TOOL_ENV_ALLOW`` (+ ``extra_allow``), the ``TOOL_ENV_PREFIXES`` (+
    ``extra_prefixes``) and whatever ``TOOL_ENV_PASS_VAR`` names, from ``base`` (``os.environ``
    by default); ``extra`` (a mapping) is overlaid last, so a caller can add what a specific tool
    needs. A twin for a unit whose toolchain reads more config passes ``extra_allow`` /
    ``extra_prefixes``. However a caller widens it, it never carries a credential the serve holds
    (``TOOL_ENV_NEVER``); only the operator's ``TOOL_ENV_PASS_VAR`` can name one."""
    src = os.environ if base is None else base
    allow = set(TOOL_ENV_ALLOW) | set(extra_allow)
    passthru = {n for n in src.get(TOOL_ENV_PASS_VAR, "").split(os.pathsep) if n}
    prefixes = TOOL_ENV_PREFIXES + tuple(extra_prefixes)
    out = {k: v for k, v in src.items()
           if k in passthru or ((k in allow or k.startswith(prefixes)) and not k.startswith(TOOL_ENV_NEVER))}
    if extra:
        out.update(extra)
    return out

CGROUP_ROOT = "/sys/fs/cgroup"
PROC_SELF_CGROUP = "/proc/self/cgroup"
#: A cgroup v1 limit at or above this is the kernel's "unlimited" sentinel
#: (PAGE_COUNTER_MAX pages: 0x7ffffffffffff000 on 4 KiB pages).
_V1_UNLIMITED = 1 << 60
#: Fixed memory outside sized work: KernelScope's measured Modal share
#: (viewer, serve and in-flight op; _CGROUP_FIXED_RESERVE).
CONTAINER_RESERVE_DEFAULT = 8 << 30


#: /proc/meminfo, opened once and kept (keep_meminfo), so a process whose read jail later hides /proc
#: (a person's serve, studio/kernelscope/src/lineinfo_split/serve/personal_backend.py) and the forks it
#: makes still read the box's free memory, re-read each time from offset 0
_MEMINFO_FD: list = []
_MEMINFO_LOCK = threading.Lock()


def descendants(*roots: int) -> List[int]:
    """Every live process under ``roots``, parents before their children.

    Each process's children come from its threads' task/<tid>/children lists, read twice between
    two listings of its threads. Those lists alone can miss a child. A child is listed under
    the thread that forked it and moves to the main thread when that thread exits, and the kernel
    walks a list by position (fs/proc/array.c:get_children_pid), so a sibling that exits mid-read
    can hide the next one. Either makes the two reads or the two listings differ, and a process
    that vanishes mid-walk may have handed its children to a process the walk has read already. In
    any of these cases the walk is tried again, and after three tries the whole tree comes from the
    parent pid in every /proc/<pid>/stat instead, as it does where there are no such lists (gVisor).
    On a build box on 2026-11-10 the lists took 0.07 ms for a process with four children, and the
    parent-pid pass 32 ms at 2,643 processes.

    A process that is exiting or a zombie is walked like any other, which keeps the children of the
    live threads of a process whose main thread has exited. It hands its own children to its
    nearest subreaper ancestor, which the walk has visited already, so once the walk has met such a
    process (one read of each process's stat tells), it reads the lists of every process it found
    again, and walks any pid it had not seen, until no new pid turns up. After four rounds that
    still turn up new pids beside an exiting process, the walk is tried again.

    One corner remains: a thread that starts after the first listing, forks, and exits after the
    main thread's second read but before the second listing can hide its child. In a read jail
    that shows only this process's own /proc entries, a process the jail hides counts as having no
    children, and a walk that falls back to the parent-pid pass finds no children at all."""
    for _ in range(3):
        exiting: set = set()
        tree = _walk(roots, lambda pid: _thread_children(pid, exiting))
        for _round in range(4):
            if tree is None or not exiting:
                break
            exiting.clear()
            again, known = _walk(roots, lambda pid: _thread_children(pid, exiting)), set(tree)
            new = [pid for pid in again or () if pid not in known]
            tree = None if again is None else tree + new
            if not new:
                break
        else:
            if exiting:
                tree = None                     # still moving after four rounds: try again
        if tree is not None:
            return tree
    kids = _children_by_parent()
    return _walk(roots, lambda pid: kids.get(pid, ()))


def _stat_row(pid) -> Optional[tuple]:
    """(parent pid, start time) from /proc/<pid>/stat, or None once it has exited."""
    try:
        with open("/proc/%s/stat" % pid, "rb") as f:
            fields = f.read().rsplit(b")", 1)[1].split()
        return int(fields[1]), int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _children_by_parent() -> dict:
    """{parent pid: [child pids]} from every process's /proc/<pid>/stat. A child whose parent
    exited mid-pass is read again, to find where the kernel moved it. A child counts only when it
    started no earlier than the process now under its parent's pid, because a parent can exit
    mid-pass and its pid go to a newer process, which must not adopt the child."""
    try:
        names = os.listdir("/proc")
    except OSError:
        names = []
    rows = {int(name): row for name in names if name.isdigit()
            for row in [_stat_row(name)] if row is not None}
    for pid, (ppid, _start) in list(rows.items()):
        if ppid and ppid not in rows:
            rows[pid] = _stat_row(pid) or rows[pid]
    kids: dict = {}
    for pid, (ppid, start) in rows.items():
        if ppid in rows and rows[ppid][1] <= start:
            kids.setdefault(ppid, []).append(pid)
    return kids


def _walk(roots, children_of) -> Optional[List[int]]:
    order, seen = list(roots), set(roots)
    for pid in order:                           # grows as it goes
        kids = children_of(pid)
        if kids is None:
            return None
        for kid in kids:
            if kid not in seen:
                seen.add(kid)
                order.append(kid)
    return order[len(roots):]


def _thread_children(pid: int, exiting: set):
    """``pid``'s children from its threads' lists, or None when those may have missed one. A
    process that is exiting or a zombie joins ``exiting``."""
    task = "/proc/%d/task" % pid
    try:
        tids = sorted(os.listdir(task))
    except PermissionError:
        return ()                               # a read jail hides it
    except OSError:
        return None                             # it exited, so its children moved
    reads = []
    for _ in range(2):
        kids: set = set()
        for tid in tids:
            try:
                with open("%s/%s/children" % (task, tid), "rb") as f:
                    kids.update(int(k) for k in f.read().split())
            except PermissionError:
                return ()                       # a read jail
            except (OSError, ValueError):
                return None                     # a thread exited, or no such list (gVisor)
        reads.append(kids)
    try:
        if sorted(os.listdir(task)) != tids or reads[0] != reads[1]:
            return None
        with open("/proc/%d/stat" % pid, "rb") as f:
            fields = f.read().rsplit(b")", 1)[1].split()
        if fields[0] in (b"Z", b"X") or int(fields[6]) & 0x4:   # PF_EXITING
            exiting.add(pid)
    except PermissionError:
        pass                                    # a read jail that shows the lists only
    except (OSError, ValueError, IndexError):
        return None
    return sorted(reads[0])


def keep_meminfo() -> None:
    """Open /proc/meminfo now and keep the descriptor for mem_available_bytes. A process that is about
    to lose read access to /proc calls it first; its forks inherit the descriptor, and O_CLOEXEC keeps
    it out of every program they run. Never raises."""
    with _MEMINFO_LOCK:
        if not _MEMINFO_FD:
            try:
                _MEMINFO_FD.append(os.open("/proc/meminfo", os.O_RDONLY | os.O_CLOEXEC))
            except OSError:
                pass


def mem_available_bytes() -> Optional[int]:
    """The box's MemAvailable in bytes, through the descriptor keep_meminfo kept when there is one, else
    a fresh open; None when it cannot be read."""
    text = None
    if _MEMINFO_FD:
        try:
            text = os.pread(_MEMINFO_FD[0], 1 << 15, 0).decode("ascii", "replace")
        except OSError:
            text = None
    if text is None:
        try:
            with open("/proc/meminfo") as f:
                text = f.read()
        except OSError:
            return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            try:
                return int(line.split()[1]) * 1024
            except (IndexError, ValueError):
                return None
    return None


def physical_ram_bytes() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


class _Unreadable(Exception):
    """A file a sizing question needs is there but does not read (a mode, a FIFO, an I/O error)."""


#: Errors that say this cgroupfs does not provide a file (gVisor's answers some with EINVAL or
#: EOPNOTSUPP): the file counts as absent, so an odd cgroupfs never reads as a full container.
_ABSENT = frozenset({errno.ENOENT, errno.ENOTDIR, errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS})


def _failed(path: str, exc: Optional[BaseException], strict: bool) -> None:
    """A read of ``path`` failed with ``exc``: None, or with ``strict`` _Unreadable unless it is absent."""
    if strict and getattr(exc, "errno", None) not in _ABSENT:
        raise _Unreadable(path)
    return None


def _read_small(path: str, limit: int, strict: bool = False) -> Optional[bytes]:
    """Non-blocking, looping to EOF or limit (procfs seq_file returns partial pages); FIFOs and
    devices refused so a reaper cannot hang. None when it does not read (``strict``: _failed)."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except (OSError, ValueError) as exc:
        return _failed(path, exc, strict)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return _failed(path, None, strict)
        out = b""
        while len(out) < limit:
            chunk = os.read(fd, limit - len(out))
            if not chunk:
                break
            out += chunk
        return out
    except OSError as exc:
        return _failed(path, exc, strict)
    finally:
        os.close(fd)


def _read_first(path: str, strict: bool = False) -> Optional[str]:
    raw = _read_small(path, 256, strict)
    if raw is None:
        return None
    try:
        return raw.decode("ascii").splitlines()[0].strip() if raw else ""
    except (UnicodeDecodeError, IndexError):
        return None


def _read_int(path: str, strict: bool = False) -> Optional[int]:
    text = _read_first(path, strict)
    if not text or not text.isdigit():
        return None
    return int(text)


def _self_cgroups(proc_self_cgroup: str, strict: bool = False) -> Tuple[Optional[str], dict]:
    v2: Optional[str] = None
    v1: dict = {}
    raw = _read_small(proc_self_cgroup, 1 << 16, strict)
    if raw is None:
        return None, {}
    try:
        lines = raw.decode().splitlines()
    except UnicodeDecodeError:
        return None, {}
    for ln in lines:
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        hid, ctrls, path = parts
        if hid == "0" and ctrls == "":
            v2 = path
        else:
            for c in ctrls.split(","):
                if c:
                    v1[c] = path
    return v2, v1


def _unescape(field: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def _mount_roots(proc_self_cgroup: str, strict: bool = False) -> dict:
    """Cgroup mount roots from mountinfo: / is the whole hierarchy, a host path a subtree mount; {}
    when unreadable."""
    raw = _read_small(os.path.join(os.path.dirname(proc_self_cgroup), "mountinfo"), 1 << 20, strict)
    out: dict = {}
    if raw is None:
        return out
    # Split bytes on ASCII space only: U+00A0 is a path character.
    # Decode each path with surrogateescape so odd bytes lose no other line.
    for ln in raw.split(b"\n"):
        head, sep, tail = ln.partition(b" - ")
        fields = [f for f in head.split(b" ") if f]
        rest = [f for f in tail.split(b" ") if f]
        if not sep or len(fields) < 5 or not rest or rest[0] not in (b"cgroup", b"cgroup2"):
            continue
        out[os.path.normpath(_unescape(os.fsdecode(fields[4])))] = _unescape(os.fsdecode(fields[3]))
    return out


def _under_mount(base: str, path: Optional[str], mounts: Optional[dict]) -> Optional[str]:
    """Map a host cgroup path under a subtree mount's root; left alone for /, unknown mounts or
    paths outside it."""
    mroot = (mounts or {}).get(os.path.normpath(base))
    if not path or not mroot or mroot == "/" or ".." in mroot.split("/"):
        return path
    mroot = mroot.rstrip("/")
    if path == mroot:
        return "/"
    if path.startswith(mroot + "/"):
        return path[len(mroot):]
    return path


def _ancestors(root: str, path: Optional[str], mounts: Optional[dict] = None) -> Iterator[str]:
    """Outermost first; a path with . or .. yields nothing, since it escapes the known namespace."""
    path = _under_mount(root, path, mounts)
    parts = [p for p in (path or "").split("/") if p]
    if any(p in (".", "..") for p in parts):
        return
    yield root
    cur = root
    for p in parts:
        cur = os.path.join(cur, p)
        yield cur


def _v2_root(root: str) -> str:
    """The v2 tree under ``root``: the mount itself, or on systemd's hybrid layout, whose root is a
    tmpfs of v1 hierarchies with no cgroup.controllers, ``unified/`` alone. On a v2 host ``unified/``
    would be an unrelated child cgroup, and on a hybrid host the root's children are v1 hierarchies,
    so neither may bound this process."""
    unified = os.path.join(root, "unified")
    if not os.path.isfile(os.path.join(root, "cgroup.controllers")) \
            and os.path.isfile(os.path.join(unified, "cgroup.controllers")):
        return unified
    return root


def cgroup_v2_dir(path: Optional[str] = None, root: Optional[str] = None,
                  proc_self_cgroup: Optional[str] = None) -> Optional[str]:
    """The directory of cgroup v2 ``path`` as /proc/self/cgroup names it (this process's own by
    default), for a caller that reads another of its files: mapped through a subtree mount's root
    in mountinfo, under the v2 tree (_v2_root: the mount, or ``unified/`` on systemd's hybrid
    layout). None when that directory is missing or holds no cgroup.controllers (a v1-only host), or
    when the path escapes the namespace (. or ..)."""
    proc_self_cgroup = proc_self_cgroup or PROC_SELF_CGROUP
    if path is None:
        path = _self_cgroups(proc_self_cgroup)[0]
    if not path or not path.startswith("/"):
        return None
    mounts = _mount_roots(proc_self_cgroup)
    found = list(_ancestors(_v2_root(root or CGROUP_ROOT), path, mounts))
    if found and os.path.isfile(os.path.join(found[-1], "cgroup.controllers")):
        return found[-1]
    return None


def cgroup_oom_kills(cg_dir: Optional[str] = None) -> Optional[int]:
    """The processes of cgroup v2 directory ``cg_dir`` (this process's own, cgroup_v2_dir, by default) and its
    children that any OOM killer killed: memory.events' oom_kill, which counts a kill an ancestor's limit or the
    box's shortage caused too. None without cgroup v2 or a memory.events that reads."""
    cg_dir = cg_dir if cg_dir is not None else cgroup_v2_dir()
    if cg_dir is None:
        return None
    try:
        with open(os.path.join(cg_dir, "memory.events")) as fh:
            return next((int(ln.split()[1]) for ln in fh if ln.startswith("oom_kill ")), 0)
    except (OSError, ValueError, IndexError):
        return None


PR_SET_PDEATHSIG = 1


class ParentGoneError(OSError):
    """set_pdeathsig's parent was no longer the expected process once the tie was made."""


def set_pdeathsig(sig: int = signal.SIGKILL, expected_ppid: Optional[int] = None) -> None:
    """Have the kernel send this process ``sig`` when its parent dies (prctl PR_SET_PDEATHSIG) and, when
    ``expected_ppid`` is given, check afterwards that the parent is still that process. The tie comes before
    the look at the parent: a parent that died before the tie is gone at the look, and one that dies later
    kills this process.

    Raises OSError when the kernel refuses the tie, or where there is no such tie (anything but Linux), and
    ParentGoneError, which is an OSError too, when the parent is not ``expected_ppid``. A refused tie raises
    before the look, so a caller that goes on untied looks at its parent itself."""
    if not sys.platform.startswith("linux"):
        raise OSError(errno.ENOSYS, "PR_SET_PDEATHSIG is a Linux prctl")
    import ctypes
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, int(sig), 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, "PR_SET_PDEATHSIG was refused: " + os.strerror(err))
    if expected_ppid is not None and os.getppid() != expected_ppid:
        raise ParentGoneError(errno.ESRCH, f"the parent {expected_ppid} died before PR_SET_PDEATHSIG was set")


def _read_kv_ints(path: str, limit: int = 1 << 20) -> Optional[Dict[str, int]]:
    """Read a flat ``key value`` cgroup v2 file into a dict of ints, or None when unreadable. A file
    with a line that is not one key and one integer, or one that does not fit in ``limit`` bytes (its
    last number could be cut short), is unreadable as a whole, never read in part."""
    raw = _read_small(path, limit)
    if raw is None or len(raw) >= limit:
        return None
    try:
        out: Dict[str, int] = {}
        for line in raw.decode("ascii").splitlines():
            key, value = line.split()
            out[key] = int(value)
        return out
    except (UnicodeDecodeError, ValueError):
        return None


def cgroup_events(cg_dir: str | os.PathLike[str], name: str = "cgroup.events") -> Dict[str, int]:
    """Return ``{key: int}`` from a flat-keyed cgroup v2 events file, or ``{}`` when unreadable."""
    got = _read_kv_ints(os.path.join(os.fspath(cg_dir), name))
    return {} if got is None else got


def cgroup_procs(cg_dir: str | os.PathLike[str]) -> Set[int]:
    """Return the set of PIDs listed in ``<cg_dir>/cgroup.procs`` (empty when unreadable), as this
    process's pid namespace numbers them. The file is read whole, so no pid is cut short."""
    try:
        with open(os.path.join(os.fspath(cg_dir), "cgroup.procs"), encoding="ascii") as stream:
            return {int(tok) for tok in stream.read().split()}
    except (OSError, ValueError):
        return set()


def cgroup_populated(cg_dir: str | os.PathLike[str]) -> Optional[bool]:
    """Whether cgroup v2 directory ``cg_dir`` holds processes, as its ``cgroup.events`` says: True for
    ``populated 1``, False for ``populated 0`` and for a cgroup that is gone (the file does not
    exist), None when the file names neither. A read that fails any other way raises OSError, so a
    cgroup that could not be read never passes for an empty one."""
    try:
        with open(os.path.join(os.fspath(cg_dir), "cgroup.events"), encoding="ascii", errors="replace") as stream:
            lines = stream.read().splitlines()
    except FileNotFoundError:
        return False
    if "populated 1" in lines:
        return True
    return False if "populated 0" in lines else None


def cgroup_kill_and_wait(*paths: str | os.PathLike[str],
                         timeout_s: float = 2.0,
                         poll_s: float = 0.01,
                         only_if_populated: bool = False,
                         write: Optional[Callable[[str, str, str], None]] = None) -> bool:
    """Write ``1`` to ``cgroup.kill`` for ``paths`` and wait up to ``timeout_s`` until each is empty
    -> whether they all were in time.

    Empty is what :func:`cgroup_populated` reports as False: ``populated 0``, or a cgroup that is
    gone. One whose state cannot be told is waited for, and a read that fails raises, as there.
    A refused write is ignored, since the wait that follows tells. With ``only_if_populated=True``
    a cgroup already empty is not written to, and a refused write to any other returns False at
    once, because nothing else will empty it."""
    target_paths = [os.fspath(p) for p in paths]
    if not target_paths:
        return True
    writer = write or (lambda p, name, val: _write_cgroup_file(os.path.join(p, name), val))
    for path in target_paths:
        if only_if_populated and cgroup_populated(path) is False:
            continue
        try:
            writer(path, "cgroup.kill", "1")
        except OSError:
            if only_if_populated:
                return False
    deadline = time.monotonic() + timeout_s
    while any(cgroup_populated(p) is not False for p in target_paths):
        if time.monotonic() >= deadline:
            return False
        time.sleep(poll_s)
    return True


def _write_cgroup_file(path: str, value: str) -> None:
    with open(path, "w", encoding="ascii") as stream:
        stream.write(value)


def _read_cgroup_int(path: str) -> Optional[int]:
    """The one integer a cgroup v2 file holds, as ``int()`` reads its whole text, or None when the file cannot be
    read or holds anything else (``max``, say)."""
    raw = _read_small(path, 1 << 20)
    if raw is not None and len(raw) >= 1 << 20:      # cut short by the limit: not the whole text
        return None
    try:
        return None if raw is None else int(raw)
    except ValueError:
        return None


_MEMORY_FIELDS = ("current", "max", "stat", "events")


def cgroup_memory_stats(cg_dir: str | os.PathLike[str],
                        fields: Sequence[str] = _MEMORY_FIELDS) -> Dict[str, object]:
    """Read cgroup v2 ``memory.current``, ``memory.max``, ``memory.stat`` and ``memory.events`` ->
    ``{"current": int, "max": int, "stat": {key: int}, "events": {key: int}}``.

    A value is None when its file cannot be read, and ``max`` is None too where there is no cap.
    Only the files named in ``fields`` are read, and the others are None, so a caller on a hot
    path pays for what it uses."""
    base = os.fspath(cg_dir)
    out: Dict[str, object] = dict.fromkeys(_MEMORY_FIELDS)
    if "current" in fields:
        out["current"] = _read_cgroup_int(os.path.join(base, "memory.current"))
    if "max" in fields:
        out["max"] = _read_cgroup_int(os.path.join(base, "memory.max"))
    if "stat" in fields:
        out["stat"] = _read_kv_ints(os.path.join(base, "memory.stat"))
    if "events" in fields:
        out["events"] = _read_kv_ints(os.path.join(base, "memory.events"))
    return out


def _v1_dir(root: str, v1: dict, controller: str, mounts: Optional[dict] = None,
            strict: bool = False) -> List[str]:
    out: List[str] = []
    path = v1.get(controller)
    try:
        names = sorted(os.listdir(root))
    except (OSError, ValueError) as exc:
        return _failed(root, exc, strict) or out
    for name in names:
        if controller not in name.split(","):
            continue
        out.extend(_ancestors(os.path.join(root, name), path, mounts))
    return out


def _stat_field(path: str, name: str) -> int:
    raw = _read_small(path, 1 << 16)
    if raw is None:
        return 0
    try:
        for ln in raw.decode().splitlines():
            k, _, v = ln.partition(" ")
            if k == name and v.strip().isdigit():
                return int(v)
    except UnicodeDecodeError:
        pass
    return 0


def _working_set(usage: Optional[int], stat_path: str, field: str,
                 protected_under: Optional[str] = None) -> Optional[int]:
    """Usage less the inactive page cache the kernel may reclaim. With ``protected_under`` (a v2 level),
    the cache its children keep with memory.min or memory.low stays counted (_protected_cache), read
    only when the level holds inactive cache at all."""
    if usage is None:
        return None
    inactive = _stat_field(stat_path, field)
    if inactive and protected_under:
        inactive -= _protected_cache(protected_under, inactive)
    return max(0, usage - max(0, inactive))


def _protection(c: str) -> Optional[int]:
    """The larger of cgroup ``c``'s memory.min and memory.low in bytes, None for "max" (all of its
    usage), 0 when neither reads."""
    best = 0
    for name in ("memory.min", "memory.low"):
        text = _read_first(os.path.join(c, name))
        if text == "max":
            return None
        if text and text.isdigit():
            best = max(best, int(text))
    return best


def _protected_cache(d: str, enough: int) -> int:
    """Inactive page cache under cgroup ``d`` that its children may keep from reclaim,
    up to ``enough``: the sum over every child of min(protection, inactive_file), all of a child's
    cache for a protection of "max".

    Reclaim rooted at ``d`` gives each direct child its own memory.min or memory.low, and that child's
    children share no more than it, so no child keeps more cache than this. It may keep less, so the
    room errs low and never high: a child's anon memory may fill its protection first, and the
    child on this process's path, which this process's own allocations fill, keeps its cache only
    while its usage stays below its protection. The exact answer for that child is a step that
    depends on the room itself, and offsetting anon memory counts a grandchild's protected cache as
    free when a sibling grandchild holds the anon (the round-2 reviews). Counting memory.low, which
    reclaim breaches before an OOM, is a policy: room that leans on a neighbour's protection is not
    counted. No deployment sets either today.

    The scan reads two small files per child (memory.min and memory.low), and memory.stat as well
    for a protected child, and stops once the total reaches ``enough``. A listing
    or a child that does not read counts as no protection, which is the reading before this rule: a
    strict scan would let a sibling that vanishes mid-scan, or whose owner makes it unreadable, turn
    every reader's room into none."""
    total = 0
    try:
        with os.scandir(d) as it:
            for e in it:
                if total >= enough:
                    break
                if not e.is_dir(follow_symlinks=False):
                    continue
                prot = _protection(e.path)
                if prot != 0:
                    inactive = _stat_field(os.path.join(e.path, "memory.stat"), "inactive_file")
                    total += inactive if prot is None else min(prot, inactive)
    except OSError:
        pass
    return total


def _memory_limits(root: str, proc_self_cgroup: str, *, soft: bool, usage: bool,
                   strict: bool) -> List[Tuple[int, Optional[int]]]:
    """(limit, working set or None) per limited level; with ``strict`` a file that is there but
    does not read raises _Unreadable."""
    v2, v1 = _self_cgroups(proc_self_cgroup, strict)
    mounts = _mount_roots(proc_self_cgroup, strict)
    out: List[Tuple[int, Optional[int]]] = []
    names = ("memory.max", "memory.high") if soft else ("memory.max",)
    for d in _ancestors(_v2_root(root), v2, mounts):
        # a limit of 0 is a limit (no room), not "no limit"
        lim = [v for v in (_read_int(os.path.join(d, n), strict) for n in names) if v is not None]
        if lim:
            out.append((min(lim), _working_set(
                _read_int(os.path.join(d, "memory.current"), strict),
                os.path.join(d, "memory.stat"), "inactive_file", d) if usage else None))
    if out:
        return out
    # v1 is this process's own only when /proc/self/cgroup names a memory controller; else it is a probe
    sure = strict and "memory" in v1
    for d in _v1_dir(root, v1, "memory", mounts, sure):
        v = _read_int(os.path.join(d, "memory.limit_in_bytes"), sure)
        if v is not None and v < _V1_UNLIMITED:
            out.append((v, _working_set(
                _read_int(os.path.join(d, "memory.usage_in_bytes"), sure),
                os.path.join(d, "memory.stat"), "total_inactive_file") if usage else None))
    return out


def _memory_requests(root: str, proc_self_cgroup: str, *, usage: bool,
                     strict: bool) -> List[Tuple[int, Optional[int]]]:
    """A positive memory.low on the cgroup tree's own root, below RAM and that root's soft ceilings.
    That root is a container's cgroup namespace, where Modal puts the request (``0::/``). Below it, as
    in a systemd box's slices and units, memory.low is MemoryLow=, reclaim protection rather than a
    request. v1's soft limit is a reclaim hint, not a request. ``strict`` as in _memory_limits."""
    v2, _ = _self_cgroups(proc_self_cgroup, strict)
    d = next(_ancestors(_v2_root(root), v2, _mount_roots(proc_self_cgroup, strict)), None)
    if d is None:  # the path escapes the namespace
        return []
    ceilings = [v for v in (physical_ram_bytes() or None,
                            *(_read_int(os.path.join(d, n), strict) for n in ("memory.max", "memory.high")))
                if v is not None]
    low = _read_int(os.path.join(d, "memory.low"), strict)
    if not low or any(low >= c for c in ceilings):
        return []
    # the request is no limit, so reclaim against it is rooted above d: the children's protection
    # there is approximate, and like the limits' it only lowers the room
    return [(low, _working_set(
        _read_int(os.path.join(d, "memory.current"), strict),
        os.path.join(d, "memory.stat"), "inactive_file", d) if usage else None)]


def _told_memory_max() -> Optional[int]:
    """RSI_MEMORY_MAX: the memory cap in bytes that the parent placed this process under, for a process
    that cannot read its own cgroup. A person's confined KernelScope serve is one, because its read jail
    hides /sys/fs/cgroup (serve/person_cgroups.py). It bounds this process's own limits only: it says nothing
    of usage, so headroom stays as the readable cgroups say, and a question about another cgroup tree ignores it."""
    raw = os.environ.get("RSI_MEMORY_MAX", "")
    return int(raw) if raw.isdigit() and int(raw) > 0 else None


def _memory_bounds(root: Optional[str], proc_self_cgroup: Optional[str], *,
                   soft: bool, usage: bool, request: bool,
                   strict: bool = False) -> List[Tuple[int, Optional[int]]]:
    """The (limit, working set) pairs over this process. A sizing question (``strict``, and every
    usage question) reads a cgroup file that is there but does not read as no room."""
    if request and not soft:
        raise ValueError("request=True needs soft=True: a request bounds no address space")
    told = _told_memory_max() if root is None and proc_self_cgroup is None and not usage else None
    root = root or CGROUP_ROOT
    proc_self_cgroup = proc_self_cgroup or PROC_SELF_CGROUP
    strict = strict or usage
    try:
        lims = _memory_limits(root, proc_self_cgroup, soft=soft, usage=usage, strict=strict)
        if request:
            lims = lims + _memory_requests(root, proc_self_cgroup, usage=usage, strict=strict)
    except _Unreadable:
        # A failed measurement must not authorize work. A tree a read jail hides whole (a person's
        # serve, serve/person_cgroups.py) is unknown instead, as on a plain box, so that serve still
        # forks and keeps its workers; its parent names its cap (RSI_MEMORY_MAX).
        lims = [] if _hidden(root) else [(0, 0)]
    if told:
        lims = [(told, None), *lims]
    return lims


def _hidden(root: str) -> bool:
    """Whether a read jail hides the cgroup tree at ``root``: opening the directory itself is refused
    (EACCES or EPERM, as Landlock refuses it). Any other failure (EMFILE, EIO) is no jail."""
    try:
        os.close(os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)))
    except OSError as exc:
        return exc.errno in (errno.EACCES, errno.EPERM)
    return False


def cgroup_memory_limit(root: Optional[str] = None,
                        proc_self_cgroup: Optional[str] = None, *,
                        soft: bool = True, request: bool = False) -> Optional[int]:
    """The tightest cgroup memory limit over this process in bytes, or None. soft=False leaves
    memory.high out (for an address-space cap); request=True counts the request as a limit too."""
    lims = _memory_bounds(root, proc_self_cgroup, soft=soft, usage=False,
                          request=request)
    return min(v for v, _ in lims) if lims else None


def cgroup_memory_request(root: Optional[str] = None,
                          proc_self_cgroup: Optional[str] = None) -> Optional[int]:
    """The container's memory request: a positive v2 memory.low on the cgroup tree's root, below RAM
    and that root's soft limits, or None. Above it a Modal container's memory is lent and killable."""
    root = root or CGROUP_ROOT
    proc_self_cgroup = proc_self_cgroup or PROC_SELF_CGROUP
    reqs = _memory_requests(root, proc_self_cgroup, usage=False, strict=False)
    return min(v for v, _ in reqs) if reqs else None


def cgroup_memory_headroom(root: Optional[str] = None,
                           proc_self_cgroup: Optional[str] = None, *,
                           request: bool = False, signed: bool = False) -> Optional[int]:
    """The least free memory (limit - working set) under any limited cgroup over this process, or
    None. Host MemAvailable is blind to it inside a container. A file it needs that is there but
    does not read leaves no room (0), unless a read jail hides the whole tree (None)."""
    lims = _memory_bounds(root, proc_self_cgroup, soft=True, usage=True,
                          request=request)
    free = [v - u if signed else max(0, v - u) for v, u in lims if u is not None]
    return min(free) if free else None


def effective_ram_bytes(root: Optional[str] = None,
                        proc_self_cgroup: Optional[str] = None, *,
                        soft: bool = True, request: bool = False) -> int:
    """min(physical RAM, the cgroup memory limit); 0 when neither reads."""
    ram = physical_ram_bytes()
    lim = cgroup_memory_limit(root, proc_self_cgroup, soft=soft, request=request)
    if lim is None:
        return ram
    return min(ram, lim) if ram else lim


def container_memory_bound(root: Optional[str] = None,
                           proc_self_cgroup: Optional[str] = None) -> Optional[int]:
    """How much memory this container may use safely: min(memory.max, memory.high, the request), or
    None on a plain box. A file that is there but does not read bounds it at 0, as in the headroom
    readers. Size residency and concurrency by this; hard address-space caps read
    cgroup_memory_limit(soft=False)."""
    lims = _memory_bounds(root, proc_self_cgroup, soft=True, usage=False, request=True, strict=True)
    lim = min(v for v, _ in lims) if lims else None
    if lim is None:
        return None
    ram = physical_ram_bytes()
    return lim if not ram or lim <= ram else None


def container_headroom_bytes(reserve_bytes: int = CONTAINER_RESERVE_DEFAULT,
                             root: Optional[str] = None,
                             proc_self_cgroup: Optional[str] = None) -> Optional[int]:
    """Bytes this container may still use now: the bound less reserve_bytes less the working set,
    floored at 0; None on a plain box. A usage, limit or /proc/self/cgroup that is there but does
    not read counts as full (0), since a failed measurement must not authorize work; a tree that a
    read jail hides whole (a person's serve) reads as a plain box."""
    lims = _memory_bounds(root, proc_self_cgroup, soft=True, usage=True, request=True)
    if not lims:
        return None
    ram = physical_ram_bytes()
    if ram and min(v for v, _ in lims) > ram:
        return None
    room = min((v - u) if u is not None else 0 for v, u in lims)
    return max(0, room - max(0, int(reserve_bytes)))


def affinity_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _cpu_quota(root: str, proc_self_cgroup: str) -> Optional[float]:
    v2, v1 = _self_cgroups(proc_self_cgroup)
    mounts = _mount_roots(proc_self_cgroup)
    quotas: List[float] = []
    for d in _ancestors(_v2_root(root), v2, mounts):
        text = _read_first(os.path.join(d, "cpu.max"))
        parts = (text or "").split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
            quotas.append(int(parts[0]) / int(parts[1]))
    if not quotas:
        for d in _v1_dir(root, v1, "cpu", mounts):
            q = _read_first(os.path.join(d, "cpu.cfs_quota_us"))
            p = _read_int(os.path.join(d, "cpu.cfs_period_us"))
            if q and q.isdigit() and p:
                quotas.append(int(q) / p)
    return min(quotas) if quotas else None


def effective_cpu_count(root: Optional[str] = None,
                        proc_self_cgroup: Optional[str] = None) -> int:
    """min(the CPUs this process may run on, the cgroup CPU quota rounded up), at least 1."""
    n = affinity_cpus()
    q = _cpu_quota(root or CGROUP_ROOT, proc_self_cgroup or PROC_SELF_CGROUP)
    if q is not None:
        n = min(n, math.ceil(q)) if n > 0 else math.ceil(q)
    return max(1, n)


#: the whole box's CPU pressure (PSI), where a process's own cgroup file does not read
PROC_PRESSURE_CPU = "/proc/pressure/cpu"


def cpu_pressure(path: str, read=None) -> Optional[float]:
    """The "some avg10" of the PSI file at ``path``: the share of the last 10 s, in percent, in which
    at least one runnable task waited for a CPU. None when it does not read or parse. ``read(path)``
    returns the file's bytes or None (a test's stand-in)."""
    raw = (read or (lambda p: _read_small(p, 4096)))(path)
    try:
        lines = raw.decode("ascii").splitlines() if raw else []
    except (AttributeError, UnicodeDecodeError):
        return None
    for ln in lines:
        kind, *fields = ln.split() or [""]
        if kind != "some":
            continue
        for field in fields:
            name, _, value = field.partition("=")
            if name == "avg10":
                try:
                    got = float(value)
                except ValueError:
                    return None
                return got if 0.0 <= got <= 100.0 else None
    return None


def cpu_pressure_path(root: Optional[str] = None,
                      proc_self_cgroup: Optional[str] = None) -> Optional[str]:
    """The PSI file that says how long this process's tasks wait for a CPU: its own cgroup v2's
    cpu.pressure when that reads, else the box's /proc/pressure/cpu, else None (no PSI here)."""
    root = root or CGROUP_ROOT
    proc_self_cgroup = proc_self_cgroup or PROC_SELF_CGROUP
    v2, _ = _self_cgroups(proc_self_cgroup)
    if v2 is not None:
        mounts = _mount_roots(proc_self_cgroup)
        own = list(_ancestors(_v2_root(root), v2, mounts))
        if own and cpu_pressure(os.path.join(own[-1], "cpu.pressure")) is not None:
            return os.path.join(own[-1], "cpu.pressure")
    return PROC_PRESSURE_CPU if cpu_pressure(PROC_PRESSURE_CPU) is not None else None


def _total_ram_bytes() -> int:
    """RAM capped by the container's hard limit; memory.high bounds no reservation."""
    return effective_ram_bytes(soft=False)


def mem_cap_bytes(ram: Optional[int] = None) -> int:
    """The cap in bytes, or 0 when the environment turned it off."""
    raw = os.environ.get(CAP_ENV)
    if raw is not None:
        raw = raw.strip().lower()
        if raw in ("", "0", "none", "off"):
            return 0
        try:
            return max(0, int(raw, 0))
        except ValueError:
            pass
    ram = _total_ram_bytes() if ram is None else ram
    if not ram:
        return MEM_CAP_DEFAULT
    return max(MEM_CAP_FLOOR, min(MEM_CAP_DEFAULT, int(ram * MEM_CAP_RAM_SHARE)))


def capped_argv(argv: Sequence[str], cap: Optional[int] = None) -> list:
    """argv wrapped so the child cannot grow past cap bytes; unchanged when the cap is off, or off
    Linux (no RLIMIT_AS, no oom_score_adj)."""
    cap = mem_cap_bytes() if cap is None else cap
    if not cap or not sys.platform.startswith("linux"):
        return list(argv)
    quoted = " ".join(shlex.quote(a) for a in argv)
    # The oom bump is best effort, and a sandbox may refuse it (a person's serve,
    # serve/personal_backend.py). The shell reports a refused redirect on the stderr it had before
    # that command's own 2>/dev/null applies, so only a group's redirect keeps the line out of the
    # tool's stderr, where it once sat on top of nvdisasm's real error.
    return ["/bin/sh", "-c",
            f"ulimit -v {cap // 1024}; "
            f"{{ echo {OOM_SCORE_ADJ} > /proc/self/oom_score_adj; }} 2>/dev/null; "
            f"exec {quoted}"]


def data_capped_argv(argv: Sequence[str], cap: Optional[int]) -> list:
    """argv wrapped so the child and what it starts cannot each hold more than ``cap`` bytes of data
    (RLIMIT_DATA: the heap and every private writable mapping, touched or not, so it also counts a file a
    compiler maps that way, as gcc maps a precompiled header). Unchanged with no cap, or off Linux. It
    counts less than :func:`capped_argv`'s address-space cap, which also counts read-only and shared maps."""
    if not cap or not sys.platform.startswith("linux"):
        return list(argv)
    return ["/bin/sh", "-c", f"ulimit -d {cap // 1024}; exec " + " ".join(shlex.quote(a) for a in argv)]


FREEZE_LOG_ENV = "CAMPAIGN_FREEZE_LOG"
WAIT_SLICE_S = 1.0      # the longest a timed wait blocks before it looks at its Deadline again

_freezes: tuple = (None, ())     # (the log's path, size and mtime, its freeze intervals) last parsed
_warned: set = set()
OPEN_FREEZE_STALE_S = 30.0       # an open freeze a running process keeps seeing this long has no thaw
_open_seen = [None, 0.0, 0.0]    # that freeze's start, the first and the last look of the unbroken run


def _open_freeze_end(begin: float, now: float) -> float:
    """Where an open freeze ends for this process. The watcher logs a thaw a moment after the
    stage thaws, so an open freeze counts up to now. But a process that looks at it, open, again
    and again for OPEN_FREEZE_STALE_S with no break that long is running, so no thaw will come (a
    reboot or a thaw by hand left it open), and the freeze ends where that run of looks began."""
    seen = _open_seen
    if seen[0] != begin or now - seen[2] > OPEN_FREEZE_STALE_S:   # a new freeze, or frozen since
        seen[:] = [begin, now, now]
    seen[2] = now
    return now if now - seen[1] <= OPEN_FREEZE_STALE_S else seen[1]


def _freeze_intervals(path: str) -> list:
    """The [freeze, thaw] intervals in epoch seconds that a campaign's freeze log holds (lines
    "freeze<TAB>t" and "thaw<TAB>t" that ops/campaign/campaign.sh's watcher appends), an open
    freeze ending at None. Raises ValueError on a line it cannot read."""
    out, start = [], None
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            what, _, when = line.rstrip("\n").partition("\t")
            if what not in ("freeze", "thaw"):
                raise ValueError(f"line {n} is neither freeze nor thaw: {line.strip()[:80]!r}")
            t = float(when)
            if what == "freeze" and start is None:
                start = t
            elif what == "thaw" and start is not None:
                out.append((start, t))
                start = None
    return out + ([(start, None)] if start is not None else [])


def _freeze_log() -> list:
    """The freeze intervals of the log $CAMPAIGN_FREEZE_LOG names, read again when it changes: []
    with no log (no campaign, or no freeze yet), and [] and a warning, once per log state, for a
    log that does not parse, so a timeout is then a plain wall-clock one."""
    global _freezes
    path = os.environ.get("CAMPAIGN_FREEZE_LOG")      # FREEZE_LOG_ENV, spelled out for env.tsv
    if not path:
        return []
    try:
        st = os.stat(path)
    except OSError:
        return []
    key = (path, st.st_size, st.st_mtime_ns)
    if _freezes[0] != key:
        try:
            intervals = _freeze_intervals(path)
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            intervals = []
            if key not in _warned:
                _warned.add(key)
                import warnings
                warnings.warn(f"{FREEZE_LOG_ENV}={path} does not parse ({exc}), so timeouts count "
                              "the time a campaign PAUSE froze too", RuntimeWarning, stacklevel=3)
        _freezes = (key, intervals)
    return _freezes[1]


def open_freeze() -> Optional[float]:
    """When the open freeze the freeze log ends with began (epoch seconds), or None."""
    return next((begin for begin, stop in _freeze_log() if stop is None), None)


def frozen_seconds(start: float, end: float, *, open_since: Optional[float] = None) -> float:
    """How many seconds of [start, end] (epoch seconds) the stage was frozen by a campaign PAUSE,
    from the freeze log (_freeze_log; 0 without one), an open freeze counting up to ``end`` (or
    less once it is stale, _open_freeze_end). ``open_since`` counts an open freeze only from then:
    a caller that looked at the log at that time was running, so the stage was not frozen then,
    and an open freeze that began earlier is stale (a reboot or a thaw by hand left it open), but
    a PAUSE since, whose freeze line the log merges into it, still counts."""
    total = 0.0
    for begin, stop in _freeze_log():
        if stop is None:
            stop = _open_freeze_end(begin, end)
            begin = begin if open_since is None else max(begin, open_since)
        total += max(0.0, min(end, stop) - max(start, begin))
    return total


class Deadline:
    """A timeout of ``timeout`` seconds (None never ends) counted in time the stage was not frozen:
    a campaign PAUSE freezes a stage's whole cgroup, the process timing a child included, while
    the clocks run on, so without this every timed wait fails at once when the cgroup thaws. Its
    elapsed time is the monotonic time since it began less frozen_seconds() over that stretch.
    A wait blocks at most ``slice()`` before it looks again."""

    def __init__(self, timeout: Optional[float]):
        self.timeout = timeout
        self._mono, self._wall = time.monotonic(), time.time()

    def elapsed(self) -> float:
        mono, wall = time.monotonic(), time.time()
        return max(0.0, mono - self._mono - frozen_seconds(self._wall, wall))

    def left(self) -> Optional[float]:
        """The seconds left (None: no deadline)."""
        if self.timeout is None:
            return None
        return max(0.0, self.timeout - self.elapsed())

    def expired(self) -> bool:
        return self.left() == 0.0

    def slice(self, cap: float = WAIT_SLICE_S) -> float:
        """How long the next wait may block: at most ``cap``, WAIT_SLICE_S and what is left."""
        left = self.left()
        step = min(cap, WAIT_SLICE_S)
        return step if left is None else min(step, left)


def communicate_unpaused(process, input=None, timeout: Optional[float] = None):
    """``process.communicate(input, timeout)`` with the timeout counted by a Deadline. It raises
    TimeoutExpired as Popen.communicate does: the child still runs, and a later call reads on."""
    if timeout is None:
        return process.communicate(input)
    deadline = Deadline(timeout)
    while True:
        try:
            return process.communicate(input, timeout=deadline.slice())
        except subprocess.TimeoutExpired as exc:
            input = None                # communicate keeps what it has not written yet
            if deadline.expired():
                exc.timeout = timeout
                raise


def _wait_unreaped(process, timeout: float) -> None:
    """Wait for ``process`` to exit and leave it a zombie, so its pid still names its process group.
    Raises TimeoutExpired past the timeout, counted by a Deadline."""
    deadline = Deadline(timeout)
    pidfd = os.pidfd_open(process.pid)
    try:
        poller = select.poll()
        poller.register(pidfd, select.POLLIN)
        while not poller.poll(deadline.slice() * 1000):
            if deadline.expired():
                raise subprocess.TimeoutExpired(process.args, timeout)
    finally:
        os.close(pidfd)


def run_unpaused(args, *, input=None, timeout: Optional[float] = None, check: bool = False,
                 capture_output: bool = False, **kwargs) -> subprocess.CompletedProcess:
    """subprocess.run with its timeout counted by a Deadline, so a campaign PAUSE does not use it
    up. Everything else is subprocess.run's: the child is killed and reaped past the timeout, and
    check raises CalledProcessError. With start_new_session=True the kill reaches the child's whole
    process group, so a driver's stuck children do not outlive it. When the child also has no pipe
    (stdout and stderr go to a file or nothing), the group is killed the moment the child exits, so
    a child it left running cannot outlive it either."""
    if timeout is None:
        return subprocess.run(args, input=input, timeout=timeout, check=check,
                              capture_output=capture_output, **kwargs)
    if input is not None:
        if kwargs.get("stdin") is not None:
            raise ValueError("stdin and input arguments may not both be used.")
        kwargs["stdin"] = subprocess.PIPE
    if capture_output:
        if kwargs.get("stdout") is not None or kwargs.get("stderr") is not None:
            raise ValueError("stdout and stderr arguments may not be used with capture_output.")
        kwargs["stdout"] = kwargs["stderr"] = subprocess.PIPE
    def kill() -> None:
        # The group goes first, because process.kill() can reap an exited leader. An unreaped leader, even a zombie,
        # keeps its pid and so its group id; once it is reaped, that pid may name someone else's group.
        if kwargs.get("start_new_session") and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        process.kill()

    with subprocess.Popen(args, **kwargs) as process:
        try:
            if kwargs.get("start_new_session") and subprocess.PIPE not in map(kwargs.get, ("stdin", "stdout", "stderr")):
                _wait_unreaped(process, timeout)
                kill()
            stdout, stderr = communicate_unpaused(process, input, timeout)
        except subprocess.TimeoutExpired:
            kill()
            process.wait()      # not communicate: a grandchild may hold the pipes (subprocess.run)
            raise
        except BaseException:
            kill()
            raise
        retcode = process.poll()
        if check and retcode:
            raise subprocess.CalledProcessError(retcode, process.args, output=stdout,
                                                stderr=stderr)
    return subprocess.CompletedProcess(process.args, retcode, stdout, stderr)


class OutputCapExceeded(RuntimeError):
    """The child wrote more than the output cap; it was killed."""

    def __init__(self, msg: str, output: str, stderr: str, returncode):
        super().__init__(msg)
        self.output, self.stderr, self.returncode = output, stderr, returncode
        self.truncated = True


class Cancelled(RuntimeError):
    """run_capped's cancel event was set: the child was killed and reaped."""


def _wait_or_cancel(proc, timeout: Optional[float], cancel) -> bool:
    """proc.wait(timeout) that also ends when ``cancel`` (None: never) is set: True when it did
    (the child is killed and reaped), False when the child exited; TimeoutExpired past ``timeout``,
    counted by a Deadline."""
    deadline = Deadline(timeout)
    while True:
        try:
            proc.wait(timeout=deadline.slice(0.05 if cancel is not None else WAIT_SLICE_S))
            return False
        except subprocess.TimeoutExpired:
            if cancel is not None and cancel.is_set():
                proc.kill()
                proc.wait()
                return True
            if deadline.expired():
                raise


def run_capped(argv: Sequence[str], timeout: Optional[float], cap: int, *,
               pass_fds: Tuple[int, ...] = (), mem_cap: Optional[int] = None, cancel=None
               ) -> Tuple[str, str, int]:
    """Run argv under capped_argv; return (stdout, stderr, rc). cap bounds stdout+stderr as the
    bytes arrive (OutputCapExceeded); timeout bounds the process (TimeoutExpired with what was
    read). ``cancel``, a threading.Event, kills and reaps the child once set (Cancelled)."""
    proc = subprocess.Popen(capped_argv(argv, mem_cap), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, pass_fds=pass_fds)
    out, err = bytearray(), bytearray()
    breach = threading.Event()

    err_seen = [0]

    def drain(pipe, captured, block_size, *, stderr=False):
        # Both streams count toward the cap; stderr retains only its first
        # cap bytes, while stdout keeps the chunk that crosses the cap.
        try:
            while True:
                chunk = pipe.read1(block_size)
                if not chunk:
                    return
                if stderr:
                    err_seen[0] += len(chunk)
                    captured.extend(chunk[:max(0, cap - len(captured))])
                else:
                    captured.extend(chunk)
                if len(out) + err_seen[0] > cap:
                    breach.set()
                    proc.kill()
                    return
        except (OSError, ValueError):
            return

    readers = [
        threading.Thread(target=drain, args=(proc.stdout, out, 1 << 20), daemon=True),
        threading.Thread(target=drain, args=(proc.stderr, err, 1 << 16),
                         kwargs={"stderr": True}, daemon=True),
    ]
    for r in readers:
        r.start()
    timed_out = cancelled = False
    try:
        cancelled = _wait_or_cancel(proc, timeout, cancel)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        # close only a pipe whose reader finished: close() under a live
        # reader waits for it, and a leaked grandchild can hold it forever
        for reader, pipe in zip(readers, (proc.stdout, proc.stderr)):
            reader.join(timeout=5)
            if reader.is_alive() or pipe is None:
                continue
            try:
                pipe.close()
            except OSError:
                pass
    if cancelled:
        raise Cancelled(f"{argv[0] if argv else '?'}: cancelled; killed")
    out_text = bytes(out).decode("utf-8", "replace")
    err_text = bytes(err).decode("utf-8", "replace")
    if timed_out:
        exc = subprocess.TimeoutExpired(list(argv), timeout, output=out_text, stderr=err_text)
        exc.truncated = breach.is_set()
        raise exc
    if breach.is_set():
        raise OutputCapExceeded(f"{argv[0] if argv else '?'}: output exceeded {cap} bytes; "
                                "killed", out_text, err_text, proc.returncode)
    return out_text, err_text, proc.returncode
