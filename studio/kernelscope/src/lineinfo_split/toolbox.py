"""The sandbox each compiler and tool a KernelScope worker starts runs in.

A worker that compiles a user's kernel runs as the serve's user, so it can read the files the
worker's own code needs. A compiler the worker starts could otherwise ``#include`` KernelScope's own source, another user's kernel, a token file or any
other path the user, and show it in an error, the preprocessed source or the line table. So every tool
the worker starts runs under ``toolbox`` (toolbox.c), a launcher that Landlocks itself and then execs
the tool: the tool can read only the CUDA toolkit with its Nsight Compute, the system's compiler
directories, our shipped probe headers and the one kernel the op is about, and can write only that
kernel's own directory. Every process the tool starts (nvcc's cicc, ptxas and the host compiler)
inherits that. Landlock is used because it stacks inside bwrap, which refuses a nested namespace, and it
costs about 2 ms a start.
Landlock does not govern a file's mode, owner or ACL, so the launcher also installs a seccomp filter
under which a tool's chmod, chown, umask or xattr write does nothing and returns 0, and runs the tool
with umask 077: no tool can open a dir the serve relies on to other users, or lock the serve out of one,
and what a tool makes is as closed to other users as what the serve makes beside it (a default ACL the
operator gave the dir decides for both).

Our own programs run unwrapped, because they are our code and need the repo and the venv: the worker's
interpreter, the Rust ``sass`` engine and ``cuda-edit``. A Python child of ours that starts tools
installs the same hook from the environment (:func:`install_from_env`). Our own code reads a file a
kernel names (a header the line table cites, which a ``#line`` can point anywhere) only inside what
the build may read (pipeline_rows._collect_library_files, given :func:`base_read_roots` and the
kernel's own tree), whether or not the sandbox is on.

A personal workspace also confines the worker itself with :func:`confine_workspace` before starting
any threads. This write restriction reaches every helper, including our own programs, so a missed
cache resolver cannot leave a person's inputs in a shared cache. The existing tool sandbox still
decides what a compiler may read.

A public serve's op worker calls :func:`enable_local` once, then :func:`op_scope` narrows the read and
write roots to the one kernel each op is about, because one serve's work dir holds every user's
kernels. A Python child that a sandboxed tool starts calls :func:`install_from_env`, whose roots are the
ones its parent exported and are not narrowed again. nvdisasm's warm word decoders (rsi_core.nvdisasm's
pipe daemons) are such tools too, and they outlive an op: each keeps the roots it started under and
serves only later calls made under the same roots (:func:`_pipe_scope`).
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import functools
import inspect
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import types
from typing import Dict, List, Mapping, Optional

from rsi_core import forksafe, toolkit

# The environment name that carries the sandbox's settings to any Python child of a sandboxed
# worker. A sandboxed process sets it for its children (op_scope, wrap). "EPH" is left from the
# no-retention jails that also set it; renaming it is a registry change (core/rsi_core/env.tsv).
ENV = "KSCOPE_EPH_TOOLBOX"

# What a tool may read beyond the toolkit: the host compiler, its headers and the shared libraries
# every program loads. /usr/local, /usr/share, /opt, /etc and /home stay out, so nothing installed there
# (a release tree, a token, a config) is visible. The toolkit's own roots, which the caller passes, add
# the CUDA toolkit and its Nsight Compute under /opt/nvidia (serve/tool_roots.py).
SYSTEM_READ = ("/usr/include", "/usr/lib", "/usr/lib64", "/usr/libexec", "/usr/bin",
               "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/alternatives")

# Our shipped probe headers, the one part of the repo a user compile legitimately includes (ktime and
# the CUDA value trace pre-include runtime/*.cuh). They are shipped to users anyway, so exposing them is
# no leak, and exposing only this directory keeps the rest of the repo unreadable.
REPO_HEADER_DIRS = (os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime"),)

# The device files a tool may read and write, and the one /proc file rsi_core.proc.capped_argv's
# shell writes (it resolves to the launcher's own pid, which the tool keeps when the launcher execs it).
# confine_workspace grants the same list to a person's serve, where /proc/self is the serve's own pid,
# which none of its tools keeps. So that layer refuses a tool's write, the tool keeps the serve's oom
# score, and capped_argv's shell drops the refusal without a word.
DEV_WRITE = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom",
             "/proc/self/oom_score_adj")
# The ones a read of which ends: what a tool compiling a stranger's source may open (serve/guest_build.py), whose macro
# can aim a toolkit header's computed include at a device, which the compiler reads until memory runs out.
DEV_FINITE = ("/dev/null", "/proc/self/oom_score_adj")

_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "toolbox.c")
_BUILT: Optional[str] = None
_SANDBOX_PROVED: Optional[str] = None
_LIFETIME = None


def retain_lifetime(lifetime) -> None:
    """Keep the backend's inherited home lease through guarded native compilers."""
    global _LIFETIME
    _LIFETIME = lifetime


def lifetime_descriptors() -> tuple:
    return (_LIFETIME.fileno(),) if _LIFETIME is not None else ()
_WORKSPACE_SCRATCH: Optional[tuple[str, str]] = None


class ToolboxUnavailable(RuntimeError):
    """This host cannot sandbox a worker's tools (no C compiler for the launcher, or no Landlock), so a
    public serve must not start."""


def confine_workspace(data_dir: str, workdir: str, *, home: Optional[str] = None) -> list[str]:
    """Permanently limit this worker and its descendants to this person's writable roots.

    Call before starting any threads. Reads remain available to our trusted engines. Nothing
    outside the namespace and its reclaimed compiler scratch is writable. The nvdisasm admission
    files are this person's own, in their work root ($NVDISASM_SLOT_DIR, set here for this process
    and its tools), and never the box's: a slot is an exclusive flock, which needs only a read
    descriptor, so with one directory for the box any person could hold every slot and stall
    everyone's decodes. A person's nvdisasm runs are bounded by their own cgroup's memory and CPU
    share instead, where the box gives each person a cgroup. The directory is made anew here at
    each start, before the jail, so whatever a person left in it (a byte, a FIFO, a link) is gone
    and can only ever have troubled their own serve. The two tool scratch names lie in the work
    root, whose write rule covers them, so they get no rule of their own, which a link left at
    either name would have carried outside the person's home; whatever a person left at either name
    that is not a directory is replaced by a private directory at each start.

    A process of the person's that outlived their last serve (one with no cgroup to end it) may
    rename and link names in their home while this runs. So the home, data and work roots are each
    opened once, one name at a time and never through a link (_open_dir), every step inside the work
    root goes through its descriptor, and the write rules are made from those descriptors: a link
    swapped in at ``work`` or at the slot directory while the slot directory is emptied cannot move a
    rule outside the home. The slot files are made through the slot directory's descriptor, and the
    read layer grants them from the descriptors kept here (admission_descriptors), not by their
    paths again. Return the admission paths for the read-confinement layer.
    """
    import ctypes
    from rsi_core import nvdisasm
    global _WORKSPACE_SCRATCH

    if landlock_abi() < 3:
        raise ToolboxUnavailable("personal workspace writes require Landlock ABI 3 or newer")
    roots = [os.path.realpath(data_dir), os.path.realpath(workdir)]
    if any(p == os.path.sep for p in roots):
        raise ToolboxUnavailable("a personal workspace cannot use the filesystem root")
    scratch = os.path.join(roots[1], ".tool-scratch")
    # Changing generic TMPDIR must not change the stable source directory. Private scratch
    # remains inside the work root, where quota and namespace expiry can account for it.
    _WORKSPACE_SCRATCH = (roots[1], scratch)
    held = []                    # the roots' descriptors, which the write rules are made from
    try:
        if home is not None:
            owned = os.path.realpath(home)
            if owned == os.path.sep or any(os.path.commonpath((owned, p)) != owned for p in roots[:2]):
                raise ToolboxUnavailable("the person home must own both data and work roots")
            # the home's own parents are the box's, which the person cannot change; data and work are
            # reached from the home's descriptor
            held.append(_open_dir(owned, make=True))
            for p in roots[:2]:
                held.append(_open_dir(os.path.relpath(p, owned), held[0], make=True))
        else:
            for p in roots[:2]:
                held.append(_open_dir(p, make=True))
        for fd in held:
            st = os.fstat(fd)
            if st.st_uid != os.getuid():
                raise ToolboxUnavailable("a personal workspace root must belong to this user")
        work = held[2] if home is not None else held[1]
        # Inside the work root, whose rule covers them, so no rule of their own: a rule made from a
        # link left at the name would grant writes wherever it leads. Whatever a person left there
        # that is not a directory goes, as with the slot directory below, so their tools find a
        # scratch directory again.
        for name in (".tool-scratch", ".tool-scratch.locks", ".worker-tmp"):
            _private_dir(name, work)
        own_tmp = os.path.join(roots[1], ".worker-tmp")
        os.environ["TMPDIR"] = own_tmp
        tempfile.tempdir = own_tmp

        base = os.environ["NVDISASM_SLOT_DIR"] = os.path.join(roots[1], ".nvdisasm-slots")
        _private_dir(".nvdisasm-slots", work, empty=True)
        slots = []
        close_admission()
        count = max(8, nvdisasm.slots())
        _make_room(2 * count)
        slot_dir = _open_dir(".nvdisasm-slots", work)
        try:
            for stem in ("nvdisasm.slot", "nvdisasm.islot"):
                for i in range(count):
                    leaf = f"{stem}.{i}"
                    fd = os.open(leaf, os.O_CREAT | os.O_EXCL | os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600,
                                 dir_fd=slot_dir)
                    _ADMISSION_FDS[os.path.join(base, leaf)] = fd
                    slots.append(os.path.join(base, leaf))
        finally:
            os.close(slot_dir)

        class PathRule(ctypes.Structure):
            _pack_ = 1
            _fields_ = [("allowed", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

        # Handle every creation/removal right, cross-directory rename, file write and truncation.
        # ABI 3 is required because an unhandled TRUNCATE would permit modifying outside files.
        writes = (1 << 1) | (((1 << 15) - 1) & ~((1 << 4) - 1))
        file_writes = (1 << 1) | (1 << 14)
        libc = ctypes.CDLL(None, use_errno=True)

        def checked(result):
            if result < 0:
                err = ctypes.get_errno()
                raise ToolboxUnavailable(f"personal workspace write confinement failed: {os.strerror(err)}")
            return result

        attr = ctypes.c_uint64(writes)
        ruleset = checked(libc.syscall(444, ctypes.byref(attr), ctypes.c_size_t(8), 0))
        try:
            for fd in held:
                checked(libc.syscall(445, ruleset, 1, ctypes.byref(PathRule(writes, fd)), 0))
            for path in DEV_WRITE:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    rights = writes if stat.S_ISDIR(os.fstat(fd).st_mode) else file_writes
                    checked(libc.syscall(445, ruleset, 1, ctypes.byref(PathRule(rights, fd)), 0))
                finally:
                    os.close(fd)
            checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS must precede restriction.
            checked(libc.syscall(446, ruleset, 0))
        finally:
            os.close(ruleset)
    except BaseException:
        close_admission()           # a start that fails leaves no slot descriptor open
        raise
    finally:
        for fd in held:
            os.close(fd)
    return slots


# The descriptors of this person's nvdisasm slot files, by the paths confine_workspace returned, which
# the read layer grants them from (serve/personal_backend.py:confine_reads) and then closes.
_ADMISSION_FDS: dict = {}


def admission_descriptors() -> dict:
    """The slot files' descriptors that confine_workspace kept, by path, for landlock.restrict's ``held``."""
    return dict(_ADMISSION_FDS)


def close_admission() -> None:
    """Close the slot files' descriptors once the read layer holds them (or before they are made again)."""
    while _ADMISSION_FDS:
        os.close(_ADMISSION_FDS.popitem()[1])


def _make_room(extra: int) -> None:
    """Make room under this process's open-file limit for ``extra`` more descriptors (the slot files') beside those
    open now and the few the jail's own steps open: raise the soft limit as far as the hard limit allows when it
    must, and refuse the start, naming NVDISASM_SLOTS, when they still do not fit."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need = len(os.listdir("/proc/self/fd")) + extra + 64
    if soft == resource.RLIM_INFINITY or soft >= need:
        return
    raised = need if hard == resource.RLIM_INFINITY else min(need, hard)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (raised, hard))
    except (OSError, ValueError):
        raised = soft
    if raised < need:
        raise ToolboxUnavailable(f"NVDISASM_SLOTS asks for {extra // 2} nvdisasm slots, whose {extra} slot files do "
                                 f"not fit under this process's open-file limit of {raised}; lower NVDISASM_SLOTS "
                                 "or raise the limit")


def _open_dir(path: str, dir_fd: Optional[int] = None, *, make: bool = False) -> int:
    """A descriptor of the directory ``path``, absolute or relative to ``dir_fd``, reached one name at a time and
    never through a link: each step is opened with O_PATH | O_DIRECTORY | O_NOFOLLOW, which fails (ENOTDIR or
    ELOOP) on a link rather than following it or giving the link itself. ``make`` makes a missing step, mode 700."""
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    if os.path.isabs(path):
        fd = os.open(os.sep, flags)
    elif dir_fd is not None:
        fd = os.open(".", flags, dir_fd=dir_fd)
    else:
        raise ValueError("a relative path needs a directory descriptor")
    try:
        for name in path.split(os.sep):
            if name in ("", "."):
                continue
            if name == "..":
                raise ToolboxUnavailable("a personal workspace path cannot climb with '..'")
            if make:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(name, 0o700, dir_fd=fd)
            step = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = step
    except BaseException:
        os.close(fd)
        raise
    return fd


def _private_dir(name: str, dir_fd: int, *, empty: bool = False) -> None:
    """Make ``name`` in the directory ``dir_fd`` a directory again, through the descriptor: whatever is there that is
    not a directory (a file, a FIFO, a link) is removed first, and with ``empty`` a directory is removed too, by
    descriptors (remove_tree, which never follows a link and empties a mode-0 directory a tool left), so the new one
    starts empty. ToolboxUnavailable, naming the folder, when ``empty`` and it could not be emptied."""
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        st = None
    if st is not None and stat.S_ISDIR(st.st_mode) and empty:
        remove_tree(name, dir_fd)
    elif st is not None and not stat.S_ISDIR(st.st_mode):
        os.unlink(name, dir_fd=dir_fd)
    with contextlib.suppress(FileExistsError):
        os.mkdir(name, 0o700, dir_fd=dir_fd)
    if empty and not _is_empty_dir(name, dir_fd):
        raise ToolboxUnavailable(f"the folder {name} in the personal work root could not be emptied, so the serve "
                                 "does not start with what was left in it")


def _is_empty_dir(name: str, dir_fd: int) -> bool:
    """Whether ``name`` in the directory ``dir_fd`` is a directory this user can list, with nothing in it."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
    except OSError:
        return False
    try:
        return not os.listdir(fd)
    finally:
        os.close(fd)


# Each read-confinement layer this process applied (serve/personal_backend.py:confine_reads), as the
# set of roots it grants, each as given and as its real path; empty outside a person's backend.
_READ_LAYERS: List[frozenset] = []


def note_read_layer(roots) -> None:
    """Record one read layer's granted roots, after confine_reads applied it."""
    granted = set()
    for root in roots:
        granted.update((os.path.abspath(root), os.path.realpath(root)))
    _READ_LAYERS.append(frozenset(granted))


def read_layers() -> tuple:
    """This process's read layers as they stand, for a cache of what :func:`visible_path` said."""
    return tuple(_READ_LAYERS)


def _granted(path: str) -> bool:
    return all(any(path == root or path.startswith(root + os.sep) for root in layer)
               for layer in _READ_LAYERS)


def _may_look(path: str) -> bool:
    """Whether every read layer grants a root that ``path`` lies in or above, so a lookup of it
    shows nothing of anyone else's."""
    above = path.rstrip(os.sep) + os.sep
    return all(any(path == root or path.startswith(root + os.sep) or root.startswith(above)
                   for root in layer) for layer in _READ_LAYERS)


def _walk(path: str, real: str, memo: dict):
    """The real path ("" for the root) reached by walking ``path``'s components from the real
    directory ``real``, as the kernel walks them, so a link is followed before a ``..`` after it;
    False as soon as a component would lie outside the read jail's roots and the directories above
    them, before anything there is looked at. A name that cannot be looked up is taken as written,
    as realpath takes it. ``memo`` keeps what each looked-at name was, for the paths of one call,
    which share most of their directories."""
    todo = path.split(os.sep)[::-1]
    hops = 0
    while todo:
        name = todo.pop()
        if name in ("", "."):
            continue
        if name == "..":
            real = real.rpartition(os.sep)[0]
            continue
        step = real + os.sep + name
        target = memo.get(step, memo)
        if target is memo:
            target = memo[step] = _look(real or os.sep, step, memo)
        if target is None:
            real = step
            continue
        if target is False:
            return False
        hops += 1
        if hops > 40:
            return False
        if target.startswith(os.sep):
            real = ""
        todo.extend(target.split(os.sep)[::-1])
    return real


def _look(real: str, step: str, memo: dict):
    """What ``step``, a name in the real directory ``real``, is to _walk: False outside the jail,
    unlooked-at, or a link that cannot be read; a link's target; None for anything else, as for
    realpath a name that cannot be looked up."""
    if not (_granted_dir(real, memo) or _may_look(step)):
        return False
    try:
        if not stat.S_ISLNK(os.lstat(step).st_mode):
            return None
    except (OSError, ValueError):
        return None
    try:
        return os.readlink(step)
    except (OSError, ValueError):
        return False


def visible_path(path: str, memo: Optional[dict] = None) -> Optional[str]:
    """``path``'s real path when this process's read jail lets it be read, else None; plainly its
    real path outside a person's backend, or None where resolving it raises. It never raises, and
    it is the one rule for a path a request or a compiler names.

    The path is resolved as the kernel resolves it (a link in it before a ``..`` after it), and
    nothing outside the jail is looked at: a component that leaves the granted roots and the
    directories above them makes it None before any stat of it. Landlock refuses the open of
    another person's file but not its lookup, so a caller that treats None as a missing file shows
    a person nothing of whether another person's file, or the owner's, exists (ISO-2: a #line
    names any path). A caller resolving many paths at once may pass one ``memo`` dict to them all,
    which keeps each path's answer and, in a jail, each directory's walk, so that each is worked
    out once. A path holding a NUL byte names no file, so it is None."""
    if memo is not None:
        key = ("path", path)
        if key in memo:
            return memo[key]
    try:
        spelled = os.fsdecode(path)
        if "\0" in spelled:
            got = None
        elif not _READ_LAYERS:
            got = os.path.realpath(spelled)
        else:
            got = _visible(os.path.join(os.getcwd(), spelled), {} if memo is None else memo)
    except (OSError, ValueError):
        got = None
    if memo is not None:
        memo[key] = got
    return got


def _visible(path: str, memo: dict) -> Optional[str]:
    """visible_path of the absolute ``path``, its directory's walk kept in ``memo`` too."""
    head, _, name = path.rpartition(os.sep)
    key = ("dir", head)
    real = memo.get(key)
    if real is None:
        real = memo[key] = _walk(head, "", memo)
    if real is not False:
        real = _walk(name, real, memo)
    if real is False:
        return None
    real = real or os.sep
    # the walk let every component through as in a root or above one, and a path that ends above
    # one (/usr where only /usr/lib is granted) is a directory the jail does not let be read
    if not (_granted_dir(os.path.dirname(real), memo) or _granted(real)):
        return None
    return real


def _granted_dir(real: str, memo: dict) -> bool:
    """_granted of the real directory ``real``, which then holds for all it contains, kept in
    ``memo`` under a key no path has."""
    key = (real,)
    got = memo.get(key)
    if got is None:
        got = memo[key] = _granted(real)
    return got


def spelled_path(path) -> str:
    """``path`` as a compiler was given it, made absolute but never normalised. Removing ".." by
    text names another file when the path follows a link ("link/../dep.cuh" is where the link
    leads, then up), so a record keys on this spelling and opens it, and the kernel resolves it at
    each read: a changed header behind a link and a link repointed later both show."""
    return os.path.join(os.getcwd(), os.fsdecode(path))


def visible_only(paths) -> list:
    """``paths`` in their order and spelling, less each one this process's read jail hides
    (visible_path is None); all of them outside a person's backend.

    A #line names any path, and nvcc -M and a cubin's line table list it, but no tool in the jail
    can read a file outside it, so such a path is neither a dependency nor where code came from.
    The producers of those lists filter them here once, so that no consumer resolves a path that
    raises or answers differently for another person's live and dead /proc/<pid> (ISO-2, ISO-4)."""
    if not _READ_LAYERS:
        return list(paths)
    memo: dict = {}
    return [p for p in paths if visible_path(p, memo) is not None]


# The lowest Landlock ABI the sandbox needs: ABI 1 gives the filesystem read/execute restriction the
# sandbox rests on. The network rule (ABI 4) and the signal/abstract-socket scope (ABI 6) are added
# when the host has them, but are not required, so ABI 1 is the hard floor.
MIN_LANDLOCK_ABI = 1


def landlock_abi() -> int:
    """The host kernel's Landlock ABI version, or 0 when it has none (landlock.py:abi)."""
    from .landlock import abi
    return abi()


def build(*, guard_only=False) -> str:
    """The directory holding this process's native launcher, with the requested facility proved.

    The Linux ownership guard needs subreaper/seccomp support, independently of
    Landlock. A tool sandbox additionally proves its file and chmod confinement.

    Only an unconfined process compiles the launcher, once. The process that later forks confined
    workers builds it first (the serve or the public warm parent), and a
    forked worker inherits that build. A confined process never compiles it, because its compiler
    cannot read toolbox.c and the confinement must not widen so it can (:func:`_given_launcher`).
    """
    global _BUILT, _SANDBOX_PROVED
    present = _BUILT and os.path.exists(os.path.join(_BUILT, "toolbox"))
    if present and (guard_only or _SANDBOX_PROVED == _BUILT):
        return _BUILT
    if _FROM_ENV or _WORKSPACE_SCRATCH is not None:
        return _given_launcher(guard_only)
    if not guard_only:
        abi = landlock_abi()
        if abi < MIN_LANDLOCK_ABI:
            raise ToolboxUnavailable(
                f"this host's kernel has no Landlock (needs ABI >= {MIN_LANDLOCK_ABI}, found {abi}); this "
                f"serve sandboxes the tools its ops start (it is public, or KSCOPE_TOOL_SANDBOX asks for it), "
                f"so it refuses to start here")
    if present:
        out_dir = _BUILT
    else:
        out_dir = _shared_launcher()
        try:
            _prove_guard(os.path.join(out_dir, "toolbox"))
        except (ToolboxUnavailable, OSError):   # a launcher that fails or does not even exec
            # a cached launcher that fails here is never trusted again in this process: build one of
            # its own, which must pass the same proof
            out_dir = _shared_launcher(fresh=True)
            _prove_guard(os.path.join(out_dir, "toolbox"))
        _BUILT = out_dir
    if guard_only:
        return out_dir
    exe = os.path.join(out_dir, "toolbox")
    reads = [a for d in SYSTEM_READ for a in ("--read", d)]
    ok = subprocess.run([exe, "--exec", "/bin/true", *reads, "--", "true"], capture_output=True,
                        text=True, timeout=60)
    if ok.returncode != 0:
        raise ToolboxUnavailable(f"the tool sandbox cannot start here: {ok.stderr.strip()[-300:]}")
    leak = subprocess.run([exe, "--exec", "/bin/cat", *reads, "--", "cat", _SOURCE],
                          capture_output=True, timeout=60)
    if leak.returncode == 0:
        raise ToolboxUnavailable("the tool sandbox did not stop a read outside its roots")
    # A name of its own, because other processes prove the same shared launcher directory at once.
    fd, probe = tempfile.mkstemp(prefix="mode-probe-", dir=out_dir)
    os.close(fd)
    try:
        os.chmod(probe, 0o600)
        held = subprocess.run([exe, "--exec", "/bin/chmod", *reads, "--write", out_dir, "--", "chmod",
                               "0777", probe], capture_output=True, text=True, timeout=60)
        if held.returncode != 0 or stat.S_IMODE(os.stat(probe).st_mode) != 0o600:
            raise ToolboxUnavailable("the tool sandbox did not hold a file's mode against a tool's chmod "
                                     f"(rc {held.returncode}: {held.stderr.strip()[-300:]})")
    finally:
        os.unlink(probe)
    _SANDBOX_PROVED = out_dir
    return out_dir


_CFLAGS = ("-O2",)


def _launcher_root() -> str:
    from rsi_core.private_tmp import lasting_tempdir    # never one op's tool-writable tmp
    return os.path.join(lasting_tempdir(), f"kscope-toolbox-u{os.getuid()}")


def _shared_launcher(fresh: bool = False) -> str:
    """The directory of a launcher built from toolbox.c, shared by every process of this user.

    A process passes its launcher's path to everything it starts (:data:`ENV`), and a detached
    child such as a workflow pool worker can outlive it, so the launcher must outlive the process
    that built it. It lives in ``$TMPDIR/kscope-toolbox-u<uid>/<key>/toolbox``, where the key is the
    sha256 of what the compile reads: the preprocessed source (toolbox.c and every header it
    includes), the flags, and the bytes of the compiler driver, cc1, as and ld. A changed header or
    compiler gets a new directory and the old one stays, and the /tmp retention rule leaves the
    root alone (ops/host/retention/retain_tmp.py LEFT_ALONE). Every process still proves the
    launcher it uses (:func:`build`), so the cache only saves the compile; ``fresh`` builds one of
    the process's own, for a cached launcher that failed its proof. When the per-user directory is
    not this user's own and private, the launcher is built in a directory of its own, as before.
    """
    try:
        return _shared_launcher_at(_launcher_root(), fresh)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise ToolboxUnavailable(f"the tool launcher could not be built: {type(e).__name__}: {e}") from e


def _shared_launcher_at(root: str, fresh: bool) -> str:
    import hashlib
    from rsi_core import identity
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise ToolboxUnavailable("no C compiler (cc or gcc) to build the native tool launcher")
    pre = subprocess.run([cc, *_CFLAGS, "-E", "-P", _SOURCE], capture_output=True, timeout=120)
    if pre.returncode != 0:
        raise ToolboxUnavailable("the tool launcher's source did not preprocess: "
                                 + pre.stderr.decode(errors="replace").strip()[-500:])
    tools = [os.path.realpath(cc)]
    for prog in ("cc1", "as", "ld"):
        q = subprocess.run([cc, f"-print-prog-name={prog}"], capture_output=True, text=True, timeout=60)
        found = shutil.which(q.stdout.strip()) if q.returncode == 0 else None
        tools.append(os.path.realpath(found) if found else f"<{prog}: not found>")
    key = hashlib.sha256(json.dumps([[t, identity.digest(t) if t.startswith("/") else None] for t in tools]
                                    + [list(_CFLAGS)]).encode() + b"\0" + pre.stdout).hexdigest()[:32]
    try:
        os.mkdir(root, 0o700)
    except FileExistsError:
        pass
    st = os.lstat(root)
    private = stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077
    leaf = os.path.join(root, key)
    if private and not fresh and os.path.isfile(os.path.join(leaf, "toolbox")):
        return leaf
    if not private:
        with contextlib.suppress(OSError):
            print(f"kscope toolbox: {root} is not this user's private directory, so the launcher is "
                  "built for this process alone", file=sys.stderr)
    else:
        _sweep_builds(root)
    from rsi_core.private_tmp import lasting_tempdir
    out_dir = tempfile.mkdtemp(prefix=".build-" if private else "kscope-toolbox-",
                               dir=root if private else lasting_tempdir())
    try:
        exe, dst = os.path.join(out_dir, "toolbox"), os.path.join(leaf, "toolbox")
        p = subprocess.run([cc, *_CFLAGS, "-o", exe, _SOURCE], capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            raise ToolboxUnavailable(f"the tool launcher did not build: {p.stderr.strip()[-500:]}")
        if not private:
            return out_dir
        if fresh:
            # The cached launcher failed its proof. A published launcher is never replaced, because a
            # person's read jail grants its inode (zygote._personal_public_files): this build proves
            # itself first, then goes beside it under its own bytes' name, which the next process
            # that finds the cached one failing builds again and reuses.
            _prove_guard(exe)
            import hashlib
            with open(exe, "rb") as f:
                leaf = os.path.join(root, key + "-" + hashlib.sha256(f.read()).hexdigest()[:12])
            dst = os.path.join(leaf, "toolbox")
        os.makedirs(leaf, 0o700, exist_ok=True)
        try:
            # A hard link publishes the whole binary at once and never replaces one another process
            # published first, which is then the one used.
            os.link(exe, dst)
        except FileExistsError:
            pass
        except OSError:
            # no hard link here: this process's own build, as before, out of the sweep's reach
            own = os.path.join(root, ".own-" + os.path.basename(out_dir)[len(".build-"):])
            os.rename(out_dir, own)
            return own
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    shutil.rmtree(out_dir, ignore_errors=True)
    return leaf


_BUILD_STALE_S = 24 * 3600


def _sweep_builds(root: str) -> None:
    """Remove build directories a day old in the shared root: a builder killed in its compile leaves
    one, and the /tmp retention rule leaves the whole root alone."""
    import time
    now = time.time()
    with contextlib.suppress(OSError):
        for e in os.scandir(root):
            if e.name.startswith(".build-") and now - e.stat(follow_symlinks=False).st_mtime > _BUILD_STALE_S:
                shutil.rmtree(e.path, ignore_errors=True)


def _prove_guard(exe: str) -> None:
    guarded = subprocess.run([exe, "--guard", str(os.getpid()), "-", "--", "/bin/true"],
                             capture_output=True, text=True, timeout=60)
    if guarded.returncode != 0:
        raise ToolboxUnavailable("native_compiler_guard_unavailable: this host cannot prove compiler ownership: "
                                 + guarded.stderr.strip()[-300:])


def _given_launcher(guard_only: bool) -> str:
    """:func:`build` in a confined process, which only runs a launcher it was given. A process whose
    sandbox came from its environment (a Python child of a sandboxed worker) runs
    the launcher named there for the guard, which it proves once here, under its own confinement, as
    a compile will run it. A process confined by :func:`confine_workspace` has only the proved launcher
    it inherited, so reaching here means it inherited none. Anything else is refused by name."""
    global _BUILT
    given = _SETTINGS["launcher"] if _FROM_ENV and guard_only else ""
    if os.path.basename(given) != "toolbox" or not os.path.isfile(given):
        raise ToolboxUnavailable(f"toolbox_launcher_missing: this confined process has no proved tool launcher "
                                 f"({given or 'none was inherited'}), and it cannot build one, because its "
                                 f"compiler cannot read toolbox.c")
    out_dir = os.path.dirname(given)
    if _BUILT != out_dir:
        _prove_guard(given)
        _BUILT = out_dir
    return out_dir


# The tags of a POSIX ACL's entries that may give someone other than the owner access (linux/posix_acl.h):
# a named user, the owning group and a named group, which the mask caps, and everyone else, which it does not
_ACL_USER, _ACL_GROUP_OBJ, _ACL_GROUP, _ACL_MASK, _ACL_OTHER = 0x02, 0x04, 0x08, 0x10, 0x20


def default_acl_warning(workdir: str) -> Optional[str]:
    """The serve's start-up warning when ``workdir`` carries a default ACL that gives anyone but its owner
    access, else None. Linux then takes a new file's permissions there from that ACL, capped by the mode
    that the call making it asks for, for the serve's own files and a sandboxed tool's alike, and not from the
    umask 077 that the launcher runs each tool with."""
    try:
        raw = os.getxattr(workdir, "system.posix_acl_default")
    except (OSError, AttributeError):               # no default ACL, no POSIX ACLs here, or no xattrs on this OS
        return None
    # a 4-byte version, then 8-byte entries, each a tag, its permission bits and an id, little-endian
    # (linux/posix_acl_xattr.h); a torn tail is left out, so no xattr stops a serve's start
    body = raw[4:4 + (len(raw) - 4) // 8 * 8] if len(raw) > 4 else b""
    entries = list(struct.iter_unpack("<HHI", body))
    mask = next((perm for tag, perm, _id in entries if tag == _ACL_MASK), 0o7)
    # a named entry for the serve's own account gives no one else access: the serve owns the files it makes there
    others = [perm & mask for tag, perm, uid in entries
              if tag in (_ACL_GROUP_OBJ, _ACL_GROUP) or (tag == _ACL_USER and uid != os.geteuid())]
    others += [perm for tag, perm, _id in entries if tag == _ACL_OTHER]
    if not any(others):
        return None
    return (f"[serve] WARNING: {workdir} carries a default ACL that gives users other than its owner access, so "
            "the files that this serve and its tools make there take their permissions from that ACL, not from "
            "the tools' umask 077")


def base_read_roots(toolkit_roots) -> List[str]:
    """What every tool may read regardless of the op: the toolkit, the system compiler dirs and our
    shipped probe headers."""
    return sorted(set(toolkit_roots)) + list(SYSTEM_READ) + list(REPO_HEADER_DIRS)


def _toolkit_dirs() -> List[str]:
    """The CUDA toolkit's directories a normal serve's tools may read, as real paths."""
    out = set()
    for p in (toolkit.ROOT, toolkit.ORACLE_ROOT, "/usr/local/cuda", os.environ.get("CUDA_HOME", ""),
              os.environ.get("CUDA_BIN", "")):
        if p and os.path.exists(p):
            # CUDA_BIN is the toolkit's bin dir; its parent is the toolkit root (os.path.dirname, not
            # rstrip, which would strip the character set {/,b,i,n} from the end)
            out.add(os.path.realpath(os.path.dirname(p) if p.rstrip("/").endswith("/bin") else p))
    # the other releases a person may pick for the first compile, and the math-header shim the
    # oldest of them need here (rsi_core.toolkit.named_frontends, host_math_shim)
    frontends = toolkit.named_frontends()
    out.update(frontends.values())
    out.update(filter(None, (toolkit.host_math_shim(r) for r in frontends if r in toolkit.RSQRT_CLASH)))
    return sorted(out)


def _trusted_set() -> frozenset:
    """The programs that run unwrapped: our interpreter, the Rust ``sass`` engine and ``cuda-edit``.
    Each is our own code and reads the repo and its data; resolving one is best effort, because a tool
    we cannot resolve is simply wrapped (and a wrong wrap shows as a clear refusal, never a silent
    leak). In a guest build's worker (serve_mode.guest_worker), cuda-edit runs wrapped too, under the
    build's roots, since it parses a cubin that a stranger's source made (serve/guest_build.py)."""
    from rsi_core import serve_mode
    out = {os.path.realpath(sys.executable)}
    try:
        from rsi_core import paths
        for fn in (paths.sass_bin,) if serve_mode.guest_worker() else (paths.sass_bin, paths.cuda_edit):
            try:
                out.add(os.path.realpath(fn()))
            except Exception:
                pass
    except Exception:
        pass
    return frozenset(out)


# the roots the tools this process starts get (_settings): op_scope replaces the mapping whole and never
# changes one, so a thread that reads it once (wrap, carry, _pipe_scope) has one op's launcher, roots,
# TMPDIR and raw form together, never one op's read roots with another's write roots
_SETTINGS: Optional[Mapping] = None
_TRUSTED: frozenset = frozenset()
_FROM_ENV = False
_BASE_READ: List[str] = []
_ORIG_INIT = subprocess.Popen.__init__
_SIG = inspect.signature(_ORIG_INIT)
# a carried op's settings (carry): a context variable, so a thread started with
# contextvars.copy_context().run (kerneltools' oracle gate and scheduler side threads) inherits them,
# and so does each pool call a carried thread submits (_carried_submit) and each future callback it
# adds (_carried_add_done_callback)
_CARRIED: contextvars.ContextVar = contextvars.ContextVar("toolbox_carried", default=None)
_ORIG_SUBMIT = concurrent.futures.ThreadPoolExecutor.submit
_ORIG_ADD_DONE = concurrent.futures.Future.add_done_callback


def install_from_env() -> bool:
    """Install the hook from :data:`ENV` when it is set (a Python child of a sandboxed process); False when unset. Its roots are fixed, so :func:`op_scope` does not narrow
    them."""
    raw = os.environ.get(ENV)
    if not raw:
        return False
    install(json.loads(raw))
    return True


def install(cfg: dict) -> None:
    """From now on, every tool this process starts runs under the launcher with ``cfg``'s roots,
    except our own programs (:func:`_trusted_set`), which run unwrapped and carry ``cfg`` on so their
    own tools are wrapped. Used by a Python child of a sandboxed process; the roots are its parent's,
    so they are not narrowed per op."""
    global _SETTINGS, _TRUSTED, _FROM_ENV
    _TRUSTED = _trusted_set()
    _SETTINGS = _settings(cfg["launcher"], cfg["read"], cfg["write"],
                          raw=json.dumps(cfg, separators=(",", ":")))
    _FROM_ENV = True
    subprocess.Popen.__init__ = _sandboxed_init


def enable_local(toolkit_roots=None, *, own_roots=()) -> None:
    """Install the hook in a normal serve's op worker: build the launcher here and wrap every tool with
    the base read roots (``toolkit_roots``, the deployment's toolkit and toolchain dirs, plus the system
    and probe dirs) and no write root, which :func:`op_scope` then narrows to the op's one kernel.
    ``own_roots`` join the read roots outside any op's scope in a process whose files all belong to one
    person (a person's serve, serve/personal_backend.py). That serve's own ops run tools outside any
    op's scope, as ktime_marks runs nvdisasm on a kernel's cubin, and without these roots such a tool
    could read none of the person's kernels. They stay out of the base, so an op's scope still
    narrows its tools to its one kernel, as in a shared serve.
    :class:`ToolboxUnavailable` when the host cannot sandbox, so a public serve refuses to serve."""
    global _SETTINGS, _TRUSTED, _FROM_ENV, _BASE_READ
    launcher = os.path.join(build(), "toolbox")
    _TRUSTED = _trusted_set()
    _BASE_READ = base_read_roots(_toolkit_dirs() if toolkit_roots is None else toolkit_roots)
    own = [os.path.realpath(r) for r in own_roots]
    _SETTINGS = _settings(launcher, [*_BASE_READ, *own], DEV_WRITE)
    _FROM_ENV = False
    # the hooks before anything else that can fail: a process that reads as sandboxed must never
    # start a tool unwrapped
    tempfile.gettempdir, tempfile.gettempdirb = _op_gettempdir, _op_gettempdirb
    concurrent.futures.ThreadPoolExecutor.submit = _carried_submit
    concurrent.futures.Future.add_done_callback = _carried_add_done_callback
    subprocess.Popen.__init__ = _sandboxed_init
    # nvdisasm's small word calls run warm on two pipes (rsi_core.nvdisasm's pipe mode), never
    # through the fork server's socket, which this sandbox refuses (no UNIX socket) and whose daemon,
    # started outside it, would read files an op's roots do not grant. A pipe daemon is an nvdisasm
    # that a call of this process starts like any tool, in that call's thread and slot, under the roots
    # that thread's tools get, and it keeps them for its life, so rsi_core.nvdisasm keys it on those
    # roots, read once with the pin that starts it under them (_pipe_scope), and hands it only the
    # calls made under the same roots, through pipes this process alone holds. It is in this process's
    # session, so whatever stops the worker's tools stops it. What it is granted beyond a tool's own
    # roots is the fork server's nvfs.so, our own build, which holds no user data and which the
    # launcher grants as a preload, a single file it can only read (toolbox.c), as it would for any
    # tool's preload. An operator's off stays off, and a directory, which names a socket server's build,
    # runs cold. The tools and Python children get off, as before: the pipes are this process's own,
    # and set_pipe_scope alone tells rsi_core.nvdisasm that this process runs on them. The first
    # enable_local of a process line reads the operator's setting; a worker forked from a zygote that
    # enabled the sandbox finds the zygote's off and keeps the choice it inherited with the scope.
    from rsi_core import nvdisasm
    setting = os.environ.get("NVDISASM_WARM", "").strip().lower()
    if setting != "off":
        nvdisasm.set_pipe_scope(_pipe_scope if setting in ("", "pipe") else None)
    os.environ["NVDISASM_WARM"] = "off"


def _raw(s: Mapping) -> str:
    return json.dumps({"launcher": s["launcher"], "read": list(s["read"]), "write": list(s["write"])},
                      separators=(",", ":"))


def _settings(launcher, read, write, tmpdir=None, raw=None) -> Mapping:
    """One set of tool roots as an immutable mapping (:data:`_SETTINGS`, a carried op's): the
    launcher, the read and write roots, the tools' TMPDIR and ``raw``, the form :data:`ENV` carries
    to a Python child (made from the roots unless given)."""
    s = {"launcher": launcher, "read": tuple(read), "write": tuple(write), "tmpdir": tmpdir}
    s["raw"] = raw if raw is not None else _raw(s)
    return types.MappingProxyType(s)


@contextlib.contextmanager
def _pinned(held):
    """The tools this thread starts, and its temp files (:func:`tool_tmpdir`), take ``held``'s roots
    for the duration (None: the process's own), whatever op runs meanwhile."""
    token = _CARRIED.set(held)
    try:
        yield
    finally:
        _CARRIED.reset(token)


def _pipe_scope() -> tuple:
    """``(roots, pin)`` for rsi_core.nvdisasm's pipe daemons (set_pipe_scope), from one read of the
    roots a tool this thread starts gets (:func:`wrap`'s: a carried op's, else the process's, each one
    immutable mapping): the daemons are keyed on ``roots``, and ``pin()`` holds this thread to those
    same roots while nvdisasm starts a daemon and makes the call's request files, so a daemon's key,
    the roots it runs under and the files it is asked to open cannot disagree, even when the op
    running now changes meanwhile. LookupError, and the call runs cold, when those roots cannot write
    the temp dir the files go to (tempfile's, :func:`_op_gettempdir`), as outside an op's scope, where
    a daemon could open none of them."""
    held = _CARRIED.get() or _SETTINGS
    pin = functools.partial(_pinned, held)
    with pin():
        tmp = os.path.realpath(tempfile.gettempdir())
    if not any(tmp == w or tmp.startswith(w + os.sep) for w in held["write"]):
        raise LookupError(f"no write root of this thread's tools holds {tmp}")
    return held["raw"], pin


@contextlib.contextmanager
def op_scope(read_dirs=(), write_dirs=(), tmpdir=None, own_tmp=None, devices=DEV_WRITE):
    """Narrow a normal worker's sandbox to one op's kernel for the duration: a tool may read the base
    roots plus ``read_dirs`` and write ``write_dirs`` and ``devices``, with ``tmpdir`` (under a write dir) as the tools'
    TMPDIR and as tempfile's default dir in this process (:func:`_op_gettempdir`), and a Python child
    inherits the same through :data:`ENV`. ``own_tmp``, a kernel dir, gives the op that kernel's temp
    dir instead (:func:`_op_tmp`), which the tools may read and write. A no-op in a Python child whose
    sandbox came from its environment (its parent already narrowed the roots) and when the sandbox is
    off."""
    global _SETTINGS
    if _SETTINGS is None or _FROM_ENV:
        yield
        return
    prev = _SETTINGS
    saved_env, saved_tmp = os.environ.get(ENV), os.environ.get("TMPDIR")
    held = None
    if own_tmp is not None:
        tmpdir, held = _open_op_tmp(own_tmp)
    # the settings and the lock go back on every path: a lock left held would keep the kernel's dir from ever
    # being swept again in this worker
    try:
        if held is not None:
            read_dirs, write_dirs = [*read_dirs, tmpdir], [*write_dirs, tmpdir]
        read = list(_BASE_READ) + [os.path.realpath(d) for d in read_dirs if d]
        write = [os.path.realpath(d) for d in write_dirs if d] + list(devices)
        _SETTINGS = _settings(prev["launcher"], read, write, tmpdir)
        os.environ[ENV] = _SETTINGS["raw"]
        if tmpdir:
            os.environ["TMPDIR"] = tmpdir
        yield
    finally:
        _SETTINGS = prev
        for name, val in ((ENV, saved_env), ("TMPDIR", saved_tmp)):
            if val is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = val
        if held is not None:
            _release(held)


@contextlib.contextmanager
def tools_write(d: str):
    """In the block, the tools this thread starts may also write ``d``, which is their TMPDIR: for a tool that a
    process runs outside any op's scope and that needs a temp dir of its own (toolchain_identity's nvcc dry run, in a
    person's serve or the guest serve), where their roots grant none. Nothing when the sandbox is off."""
    cfg = _CARRIED.get() or _SETTINGS
    if cfg is None:
        yield
        return
    d = os.path.realpath(d)
    with _pinned(_settings(cfg["launcher"], cfg["read"], (d, *cfg["write"]), d)):
        yield


def carry(fn):
    """``fn``, bound to the tool roots of the op running now, for a thread that outlives the op (an
    inline-SASS patch's verification tail, a build's phase B). Inside it, the tools this thread starts
    get those roots and that TMPDIR, and so do the pool calls it submits, while every other thread keeps
    the process's own, so the next op, which may run beside it, is neither widened nor narrowed. A
    thread it starts gets them only when its target is carried too, as the threads that do an op's own
    work are (verify.py, inline_sass/driver.py, mode_diff.py), because a thread that outlives this work
    (a pool's worker, a shared lane) must serve later ops with theirs. ``fn`` itself outside a per-op
    sandbox."""
    from . import box_level, product_cache
    fn = box_level.carry(product_cache.carry(fn))      # and the op's own record of its compiles
    if not per_op():
        return fn
    # a thread that is itself carried hands on its own op's roots, never the op running now
    return functools.wraps(fn)(_with_carried(_CARRIED.get() or _SETTINGS, fn))


_OP_CANCEL: contextvars.ContextVar = contextvars.ContextVar("toolbox_op_cancel", default=None)


class _OpCancel:
    """The cancel event an op's joined threads take (carry_op): set once the op's ``cancel()`` says
    stop or the event it was under is set. rsi_core.nvdisasm looks only at is_set()."""

    def __init__(self, cancel, outer):
        self._cancel, self._outer = cancel, outer

    def is_set(self) -> bool:
        return bool(self._cancel()) or (self._outer is not None and self._outer.is_set())


@contextlib.contextmanager
def op_cancel(cancel):
    """In this block the threads that do part of the op's work (carry_op) stop their nvdisasm calls
    once ``cancel()`` (a build's cancel callable; None changes nothing) says stop, as they would
    under rsi_core.nvdisasm.cancelled_by. No KernelScope build binds its cancel there. The
    op's own thread keeps its calls: it checks its cancel between stages and raises BuildCancelled,
    where a listing killed under it would fail the build as nvdisasm's own failure."""
    outer = _OP_CANCEL.get()
    if cancel is None or (outer is not None and outer._cancel == cancel):   # bound already
        yield
        return
    from rsi_core import nvdisasm
    token = _OP_CANCEL.set(_OpCancel(cancel, outer or nvdisasm.cancel_event()))
    try:
        yield
    finally:
        _OP_CANCEL.reset(token)


def op_cancelled() -> bool:
    """Whether the stop that carry_op hands this op's threads is set: the op's cancel (op_cancel),
    else this thread's nvdisasm cancel event."""
    from rsi_core import nvdisasm
    stop = _OP_CANCEL.get() or nvdisasm.cancel_event()
    return stop is not None and stop.is_set()


def carry_op(fn):
    """``fn``, for a thread that does part of the calling op's own work and that the op joins: carried
    (carry), run in a copy of the op's context (its budget, nvtools.tighter_bounds, its owner), and
    with the calling thread's nvdisasm line and cancel event, which are thread-locals that no context
    copy takes, or the op's cancel (op_cancel) in place of that event. So the pass of a cancelled or
    out-of-budget op ends with the op instead of holding its join (a
    0.2 s budget raised only after the thread's 2 s pass). Call it in the thread that starts the new
    one, and once per thread, since two threads cannot run in one context."""
    from rsi_core import nvdisasm
    fn = carry(fn)
    ctx = contextvars.copy_context()
    line, cancel = nvdisasm.is_interactive(), _OP_CANCEL.get() or nvdisasm.cancel_event()

    @functools.wraps(fn)
    def run(*args, **kwargs):
        with nvdisasm.interactive(line), nvdisasm.cancelled_by(cancel):
            return ctx.run(fn, *args, **kwargs)
    return run


def _with_carried(held, fn):
    """``fn``, run with ``held`` (a carried op's settings, or None) as its thread's carried roots."""
    def run(*args, **kwargs):
        with _pinned(held):
            return fn(*args, **kwargs)
    return run


def _carried_submit(self, fn, /, *args, **kwargs):
    """ThreadPoolExecutor.submit in a per-op sandbox: each call runs with its submitter's carried
    roots, or with none, for that call only. A new thread's context starts empty on this Python, so
    without this a carried phase B's verify pools would take the roots of whichever op runs now. The
    worker thread itself keeps none, so another caller's work and the future's callbacks never run
    with them."""
    from . import box_level
    return _ORIG_SUBMIT(self, _with_carried(_CARRIED.get(), box_level.carry(fn)), *args, **kwargs)


def _carried_add_done_callback(self, fn):
    """Future.add_done_callback in a per-op sandbox: the callback runs with the carried roots of
    the thread that added it, or with none, wherever the future finishes. A carried phase B's
    when_done callback on its original compile starts that op's own threads, which must not take
    the roots of the op running when the compile ends."""
    return _ORIG_ADD_DONE(self, _with_carried(_CARRIED.get(), fn))


def tool_tmpdir() -> Optional[str]:
    """The directory for a file this process writes for a tool to read (a temp copy of a cubin that
    nvdisasm lists): in a per-op sandbox, the op's own TMPDIR, which its roots grant, or a carried
    thread's; else None, which leaves tempfile's default."""
    if not per_op():
        return None
    cfg = _CARRIED.get() or _SETTINGS
    d = cfg.get("tmpdir")
    return d if d and os.path.isdir(d) else None


@contextlib.contextmanager
def tool_copy(data: bytes, *, prefix: str, suffix: str = ""):
    """A private temp copy of ``data`` that this process's tools may read, in a public serve's tool sandbox too
    (tool_tmpdir), removed when the block ends; -> its path. A tool that needs a file name (nvdisasm, ncu) reads it."""
    fd, path = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=tool_tmpdir())
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        yield path
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


#: an entry of a kernel's temp dir older than this was left by a tool or a worker that was stopped (a
#: cancelled nvcc, a worker killed mid-op): the sweep runs only while no op on the kernel is at work
#: (_open_op_tmp), but work an op hands to a thread that outlives it (a patch's verification tail, a build's
#: phase B, parked for at most 15 minutes) holds no lock, and none of it runs anywhere near this long. A kernel
#: made again under a deleted one's name clears its dir of everything, the deleted kernel's carried work too
_OP_TMP_KEEP_S = 24 * 3600
#: inline_sass/srcdir.py's stable sources, which prune themselves
_SRCDIR_PREFIX = "inline_sass_src-"
_RECLAIMED = False


class _Held:
    """One kernel lock this process holds: its fd, which :func:`_release` closes only while :data:`_HELD_LOCKS`
    still maps that fd to this very lock, so a number a fork closed and reused names another lock."""
    __slots__ = ("fd",)

    def __init__(self, fd: int) -> None:
        self.fd = fd


#: the kernel locks this process holds (_open_op_tmp), by fd. A forked child closes its copies as it starts,
#: before it runs anything else, without unlocking, so the lock ends with the op in the parent: a child that
#: outlives the op (a Speculation) would otherwise keep it, and a kernel made again under the name would skip its
#: sweep and build with what the old one left. Such a child's work then holds no
#: lock, as an op's carried thread's does not
_HELD_LOCKS: Dict[int, _Held] = {}
#: held while a lock fd is opened and recorded, or forgotten and closed, and by every fork, so a fork never copies
#: an fd the record does not name
_LOCKS_MU = forksafe.held(threading.Lock())


def _forked() -> None:
    # at the fork, because it closes the child's copies of the kernel locks
    for fd in list(_HELD_LOCKS):
        with contextlib.suppress(OSError):
            os.close(fd)
    _HELD_LOCKS.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forked)


def _release(held: _Held) -> None:
    """Let go of a lock :func:`_open_op_tmp` took, unless a fork has closed this process's copy already."""
    with _LOCKS_MU:
        if _HELD_LOCKS.get(held.fd) is held:
            del _HELD_LOCKS[held.fd]
            os.close(held.fd)


def workspace_tmp_path(workdir: str, *, create=True) -> str:
    """The tool scratch root of one work directory, without making it.

    Personal workspace expiry removes this root as well as data and work, because temporary
    compiler sources belong to the same person even though the compiler needs a separate tree.
    """
    import hashlib
    from rsi_core import private_tmp, serve_mode
    local = serve_mode.local_memo_owner()
    if local is not None and local[0] is not None:
        return serve_mode.session_memo_dir("tool-scratch")
    if _WORKSPACE_SCRATCH and os.path.realpath(workdir) == _WORKSPACE_SCRATCH[0]:
        return _WORKSPACE_SCRATCH[1]
    return os.path.join(private_tmp.private_tmp_dir("kscope-optmp", create=create),
                        hashlib.sha256(os.fsencode(os.path.realpath(workdir))).hexdigest()[:16])


def op_tmp_path(kdir: str) -> str:
    """The temp dir of the ops on the kernel in ``kdir`` (:func:`_op_tmp`), named the same way but not
    made. It holds the kernel's sources (an inline-SASS build's stable source, a block trace's copy), so
    a delete of the kernel removes it (serve/kernel_delete.py:delete) through this one name."""
    work, key = os.path.split(os.path.realpath(kdir))
    if not key:
        raise ValueError(f"an op temp dir needs a kernel dir, not {kdir!r}")
    return os.path.join(workspace_tmp_path(work), key)


def _op_tmp(kdir: str) -> str:
    """The temp dir of the ops on the kernel in ``kdir``, swept as an op's start sweeps it, without holding it
    (:func:`_open_op_tmp`)."""
    d, held = _open_op_tmp(kdir)
    _release(held)
    return d


def _open_op_tmp(kdir: str) -> tuple:
    """``(dir, lock)``. ``dir`` is ``<base>/<work dir digest>/<kernel>``, each made 0700: the temp dir of
    the ops on the kernel in ``kdir``, outside that dir, so nvcc's passing files never sit in the tree a
    build's freshness record and the include guards list. ``base`` is this user's private temp dir
    (rsi_core.private_tmp), and no root grants a tool any parent of it, so a tool can write in the dir
    but cannot move it or put a link in its place, and this process's own temp files land in it. The path
    is the same in every worker and after every restart, because an inline-SASS build's stable source
    (inline_sass/srcdir.py) lives here and nvcc writes its dir into the cubin's line table, so the cubin's
    bytes, and every cache keyed by them, depend on it. A tool cannot change the mode of any of these dirs
    either, because the launcher's seccomp filter makes a chmod, a chown or an ACL do nothing
    (toolbox.c), so a dir that is not 0700 was changed outside the sandbox, and is refused.

    The lock holds a shared flock on the kernel's lock file for the op, which the caller lets go of
    (:func:`_release`) when the op ends. The file is in ``<base>/<work dir digest>.locks``, which no root
    grants a tool, so no tool can hold it. The dir is swept (:func:`_sweep_old`) only when the exclusive lock
    is free, that is when no op on the kernel, in this serve or another on the work dir, is at work, so the
    sweep never takes what a live op is making and never races another op's
    sweep. An op that finds another at work leaves the dir to a later op."""
    import fcntl
    from rsi_core import serve_mode
    global _RECLAIMED
    d = op_tmp_path(kdir)
    local = serve_mode.local_memo_owner()
    if local is not None and local[0] is None:
        d = os.path.join(serve_mode.session_memo_dir("tool-scratch"), os.path.basename(kdir))
    serve, key = os.path.split(d)
    base = os.path.dirname(serve)
    if local is not None:
        os.makedirs(base, mode=0o700, exist_ok=True)
    if not _RECLAIMED:
        _RECLAIMED = True
        with contextlib.suppress(Exception):
            from rsi_core import pidreclaim
            # the per-worker roots (<pid>-<start>-*) an older serve made here go once their worker has exited
            if local is None and os.path.basename(serve) != ".tool-scratch":
                pidreclaim.reclaim(base)
    locks = serve + ".locks"
    for p in (serve, d, locks):
        try:
            os.mkdir(p, 0o700)
        except FileExistsError:
            pass
        st = os.lstat(p)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
            raise PermissionError(f"refusing the op temp dir {p}: it is not a directory only this user can reach")
    with _LOCKS_MU:
        fd = os.open(os.path.join(locks, key), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        held = _HELD_LOCKS[fd] = _Held(fd)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            # a kernel dir that does not exist yet is a new kernel's, whose first op runs before its build
            # makes the dir (op_worker._op_tool_scope), so a kernel made again under a deleted one's name
            # never sees what the old one left
            _sweep_old(d, new_kernel=not os.path.isdir(kdir))
        fcntl.flock(fd, fcntl.LOCK_SH)
    except BaseException:
        _release(held)
        raise
    return d, held


def _sweep_old(d: str, new_kernel: bool = False, now: Optional[float] = None) -> None:
    """Remove what stopped tools left in ``d``: every entry older than :data:`_OP_TMP_KEEP_S` (a dir by its
    newest entry) but srcdir's stable sources, which prune themselves, whatever its name, since a cancelled
    nvcc leaves dirs such as kscope-device-deps.* too. For a ``new_kernel``,
    every entry. An entry's age is its ctime's, which only a change to the entry sets: a tool can set an
    mtime to any time (touch -d), so by mtime a tool of one op could have another live op's files on the
    kernel taken. Never follows a link."""
    import time
    old = (time.time() if now is None else now) - _OP_TMP_KEEP_S

    def newest(path: str, st: os.stat_result) -> float:
        if not stat.S_ISDIR(st.st_mode):
            return st.st_ctime
        top = st.st_ctime
        for root, dirs, files in os.walk(path):
            for n in dirs + files:
                with contextlib.suppress(OSError):
                    top = max(top, os.lstat(os.path.join(root, n)).st_ctime)
        return top

    with contextlib.suppress(OSError), os.scandir(d) as it:
        for e in it:
            with contextlib.suppress(OSError):
                st = e.stat(follow_symlinks=False)
                if not new_kernel and (e.name.startswith(_SRCDIR_PREFIX) or newest(e.path, st) >= old):
                    continue
                if stat.S_ISDIR(st.st_mode):
                    remove_tree(e.path)
                else:
                    os.unlink(e.path)


def remove_tree(path: str, dir_fd: Optional[int] = None) -> bool:
    """Remove the tree at ``path`` (relative to the directory ``dir_fd`` when one is given), however it was left
    -> whether it is gone. A tool can leave a dir that defeats
    shutil.rmtree: one whose mode gives this user no access (``mkdir -m 0000``, which the seccomp filter cannot
    stop), or a chain of dirs deeper than the open-file limit, since rmtree holds a descriptor a
    level. So this holds three at most: it empties one dir below the top at a time, first
    moving each dir it finds there up to the top, and gives this user its access back to a dir before it opens or moves
    it, where it may (a guest worker's filter makes that do nothing, and refuses its tools such a mode in the first
    place, serve/guests.py): a dir moves to another parent only with its own write bit, since its ".."
    changes. A tool of another op may still be at work in the tree, so every dir is reached through its
    parent's descriptor and opened with O_NOFOLLOW, and its mode set through a descriptor: a link a tool swaps in for
    any part of the path is never followed."""
    def owned(name: str, dir_fd: Optional[int] = None) -> None:
        with contextlib.suppress(OSError):
            fd = os.open(name, os.O_PATH | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC, dir_fd=dir_fd)
            try:
                if stat.S_IMODE(os.fstat(fd).st_mode) & 0o700 != 0o700:
                    os.chmod(f"/proc/self/fd/{fd}", 0o700)
            finally:
                os.close(fd)

    def opened(name: str, dir_fd: Optional[int] = None) -> int:
        owned(name, dir_fd)
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)

    def gone() -> bool:
        try:
            os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
        except (OSError, ValueError):
            return True
        return False

    try:
        top = opened(path, dir_fd)
    except FileNotFoundError:
        return True
    except OSError:                                 # a file or a link
        with contextlib.suppress(OSError):
            os.unlink(path, dir_fd=dir_fd)
        return gone()
    lifted, moved = 0, True
    try:
        while moved:                                # until a pass changes nothing
            moved = False
            for name in os.listdir(top):
                try:
                    sub = opened(name, top)
                except OSError:                     # a file or a link
                    with contextlib.suppress(OSError):
                        os.unlink(name, dir_fd=top)
                        moved = True
                    continue
                try:
                    for inner in os.listdir(sub):
                        try:
                            os.unlink(inner, dir_fd=sub)
                        except IsADirectoryError:
                            lifted += 1
                            owned(inner, sub)
                            os.rename(inner, f"{lifted}.lifted", src_dir_fd=sub, dst_dir_fd=top)
                        moved = True
                    os.rmdir(name, dir_fd=top)
                    moved = True
                except OSError:
                    pass
                finally:
                    os.close(sub)
    except OSError:
        pass
    finally:
        os.close(top)
    with contextlib.suppress(OSError):
        os.rmdir(path, dir_fd=dir_fd)
    return gone()


_ORIG_GETTEMPDIR, _ORIG_GETTEMPDIRB = tempfile.gettempdir, tempfile.gettempdirb


def _op_gettempdir() -> str:
    """tempfile's default dir in a per-op sandbox: :func:`tool_tmpdir`, so every temp copy the
    worker hands a tool lands where that tool may read it, whichever of the many tempfile calls
    made it. A directory the process keeps across ops asks ``.lasting`` instead
    (rsi_core.private_tmp.lasting_tempdir), so it never lands in one op's kernel dir."""
    d = tool_tmpdir()
    return d if d is not None else _ORIG_GETTEMPDIR()


def _op_gettempdirb() -> bytes:
    return os.fsencode(_op_gettempdir())


_op_gettempdir.lasting = _ORIG_GETTEMPDIR          # type: ignore[attr-defined]
_op_gettempdirb.lasting = _ORIG_GETTEMPDIRB        # type: ignore[attr-defined]


def _sandboxed_init(self, *args, **kwargs):
    from rsi_core import serve_mode
    bound = _SIG.bind(self, *args, **kwargs)
    a = bound.arguments
    argv, executable, env = wrap(a["args"], a.get("executable"), a.get("shell", False), a.get("env"),
                                 cwd=a.get("cwd"))
    guard = serve_mode.guest_worker() and not _a_guard(a["args"])
    if guard:
        argv, executable = _guarded(argv, executable)
    a["args"], a["executable"], a["shell"] = argv, executable, False
    if env is not None:
        a["env"] = env
    _ORIG_INIT(*bound.args, **bound.kwargs)
    if guard:
        _GUARDED.append(self)


def _guarded(argv, executable) -> tuple:
    """``(argv, executable)`` for Popen so the child runs under the launcher's compiler guard (toolbox.c --guard), as
    every child of a guest build's worker does (rsi_core.serve_mode.guest_worker), our own programs too: no process the
    child starts can leave the guard's process group (setsid, setpgid, unshare, setns and CLONE_PARENT are refused) or
    signal outside it (a Landlock layer that scopes signals, so none can kill the guard and its anchor and stay), and
    the guard ends that group once the child ends, once this process ends (not the thread that started the child, so
    an engine a short-lived thread started stays), or once anything kills the guard, so nothing a visitor's build
    starts outlives the tool that started it. The guard's own process
    group, which a caller's kill of the child's group reaches, holds the guard alone."""
    cfg = _CARRIED.get() or _SETTINGS
    child = [os.fsdecode(executable), *argv[1:]] if executable is not None else argv
    return [cfg["launcher"], "--guard", str(os.getpid()), "-", "--", *child], None


def _a_guard(args) -> bool:
    """Whether ``args`` start the compiler guard already (ptxjob's), which refuses to run under another."""
    return isinstance(args, (list, tuple)) and len(args) > 1 and os.fsdecode(args[1]) == "--guard"


#: the children this process started under the guard (_guarded) and has not yet seen end (stop_guarded)
_GUARDED: list = []


def stop_guarded(keep=()) -> bool:
    """Stop each child this process started under the guard that still runs, but those whose pids ``keep`` names ->
    whether one still ran. Its guard's death ends the child's whole process group (toolbox.c), so nothing the child
    started is left. A guest build's worker calls it as each build ends (serve/guest_build.py), keeping the engines
    and nvdisasm pipe daemons that serve its later builds; it cannot list its children in /proc, where the guest
    serve's read layer grants the serve's own entry only."""
    running = False
    for proc in list(_GUARDED):
        if proc.pid in keep:
            continue
        if proc.poll() is None:
            running = True
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(5)
        _GUARDED.remove(proc)
    return running


#: the name a compile's own scratch directory starts with (nvtools.scratch_dir), which a carried op's
#: child keeps as its TMPDIR, so nvcc's intermediates go with the compile
SCRATCH_TMP_PREFIX = ".nvcc_out_"


def _own_scratch_tmp(tmp, cfg) -> bool:
    """Is ``tmp`` a compile's own scratch directory inside one of the op's write roots?"""
    if not tmp or not os.path.basename(tmp).startswith(SCRATCH_TMP_PREFIX):
        return False
    tmp = os.path.realpath(tmp)             # the write roots are real paths (op_scope)
    return any(tmp.startswith(w + os.sep) for w in cfg.get("write") or ())


def wrap(args, executable=None, shell=False, env=None, cwd=None, **kwargs):
    """``(argv, executable, env)`` for Popen so the child runs under the launcher. ``env`` is None when
    the caller's is kept as it is."""
    kwargs["cwd"] = cwd
    held = _CARRIED.get()                   # a carried op's roots (carry), in this context only
    cfg = held or _SETTINGS
    if held is not None:
        # the carried op's settings and TMPDIR reach this child even where the caller's env names
        # another op's: nvtools' tool env copies os.environ, which the op running now (or none) set
        env = dict(os.environ if env is None else env)
        env[ENV] = cfg["raw"]
        if cfg.get("tmpdir") and not _own_scratch_tmp(env.get("TMPDIR"), cfg):
            env["TMPDIR"] = cfg["tmpdir"]
    if isinstance(args, (str, bytes, os.PathLike)):
        args = [args]
    argv = [os.fsdecode(x) for x in args]
    if shell:
        # what Popen itself runs for shell=True, where ``executable`` names the shell
        argv = ["/bin/sh", "-c", *argv]
        if executable is not None:
            argv[0] = os.fsdecode(executable)
        executable = None
    program = os.fsdecode(executable) if executable is not None else argv[0]
    # Resolve the program the way the child will, so the trust check sees the file the child will run:
    # a relative program (and a relative PATH hit) resolves against the child's cwd, not ours, and an
    # unresolved name is treated as untrusted (wrapped), never exempted.
    cwd = kwargs.get("cwd")
    cwd = os.fsdecode(cwd) if cwd is not None else None
    if os.path.dirname(program):
        found = program if os.path.isabs(program) or cwd is None else os.path.join(cwd, program)
    else:
        found = shutil.which(program, path=os.pathsep.join(os.get_exec_path(env)))
        if found and not os.path.isabs(found) and cwd is not None:
            found = os.path.join(cwd, found)
    if found and os.path.realpath(found) in _TRUSTED:
        # our own program: unwrapped, and it carries the settings so its own tools are wrapped
        if held is not None:
            return argv, executable, env
        if env is not None and env.get(ENV) != cfg["raw"]:
            env = dict(env)
            env[ENV] = cfg["raw"]
            return argv, executable, env
        return argv, executable, None
    # the resolved path, so the launcher can let the program itself run wherever it is installed
    out = [cfg["launcher"], "--exec", found or program]
    for d in cfg["read"]:
        out += ["--read", d]
    for d in cfg["write"]:
        out += ["--write", d]
    return out + ["--"] + argv, None, env if held is not None else None


def sandboxed() -> bool:
    """Whether this process starts its tools in the sandbox."""
    return _SETTINGS is not None


def per_op() -> bool:
    """Whether this process's tools are narrowed to one kernel per op (a normal serve's sandboxed
    worker), so a tool started outside an op's :func:`op_scope`, as a background warmer's is, can
    read no kernel at all."""
    return _SETTINGS is not None and not _FROM_ENV
