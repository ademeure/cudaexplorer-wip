"""A person's serve's own view of the filesystem: read-only everywhere but that person's home, with
no other person's home in it at all.

Every person's serve runs as one Unix user, and the kernel lets a process change the mode, owner
and times of any file its user owns without opening it. Landlock governs opens, and a system call
filter cannot read a path, so nothing refused a person's serve `chmod` or `utime` on another
person's files or on the release's own code (the first owed row).
A read-only mount refuses those calls as a class, and a file that is not in the view cannot be
named.

The view is a user namespace and a mount namespace the serve makes for itself at its start,
before its Landlock layers and its system call filter (personal_backend._bootstrap):

  - the whole mount tree is cloned and made read-only, `/proc` excepted (the serve writes its own
    oom_score_adj there, and the kernel's own rules govern the rest of it);
  - an empty directory stands where the people's directory is, holding only this person's home,
    which stays writable;
  - the serve then gives up every capability it has in the new namespace, so it cannot change
    the view, and its filter refuses the calls that make a further namespace.

Making a user namespace needs no privilege, but Ubuntu's AppArmor refuses it to a program without
a profile that allows it (kernel.apparmor_restrict_unprivileged_userns). So a box may not be able
to: :func:`off_reason` says why, the front says so once at its start, and people's serves then
start as they did before the view existed, unless the front requires person isolation
(KSCOPE_REQUIRE_PERSON_ISOLATION=1, which a fresh self-host install with a workspace per person
sets), where none of them starts until the box can give the view.

Measured on the host, 2026-11-12, with a scratch profile: entering the view takes 2.7 ms; inside,
chmod, utime and a write on a release file answer EROFS and another person's file ENOENT; nvcc
takes the same time as outside; the front still opens a waiting child's descriptors through
/proc; Landlock, the filter and rsi_core.fdpull's take all work inside.
"""
from __future__ import annotations

import contextlib
import ctypes
import errno
import itertools
import os
import shutil
import sys
import time
from typing import Optional

CLONE_NEWNS, CLONE_NEWUSER = 0x00020000, 0x10000000
_MS_RDONLY, _MS_NOSUID, _MS_NODEV, _MS_REMOUNT, _MS_REC, _MS_PRIVATE = 1, 2, 4, 0x20, 0x4000, 1 << 18
_OPEN_TREE_CLONE, _O_CLOEXEC, _AT_RECURSIVE, _AT_EMPTY_PATH = 1, 0x80000, 0x8000, 0x1000
_MOVE_MOUNT_F_EMPTY_PATH = 4
_MOUNT_ATTR_RDONLY = 1
_MNT_DETACH = 2
_AT_FDCWD = -100
# x86_64 and every newer arch number these the same; pivot_root and capset are x86_64's
_NR_OPEN_TREE, _NR_MOVE_MOUNT, _NR_MOUNT_SETATTR = 428, 429, 442
_NR_PIVOT_ROOT, _NR_CAPSET = 155, 126
_PR_SET_NO_NEW_PRIVS, _PR_CAPBSET_DROP = 38, 24
#: directories that exist on every Linux box and that nothing a serve needs lives under: the cloned
#: tree is attached to the first one found, only to become the root a moment later
_STAGING = ("/mnt", "/media", "/srv", "/opt")


#: whether this process (a person's serve, and everything it forks) is inside its view
_inside = False


def inside() -> bool:
    return _inside


#: The start of the name of the interpreter copy a personal warm parent is started from, beside the
#: front's own interpreter. It is the one name pattern the box's AppArmor profile lets make a user
#: namespace.
PARENT_PREFIX = "kscope-warm-python."
#: why this front's people get no view (None: they do), as probe() found once at the front's start
_off: Optional[str] = "the front has not looked yet"
_copies = itertools.count(1)


def off_reason() -> Optional[str]:
    """None when this front gives each person's serve its own view, else why not."""
    return _off


def _program_dir() -> str:
    """The directory this process's interpreter is named in: a release's or a venv's own bin, never
    the base interpreter's directory that name may be a link into, which other installs share."""
    return os.path.realpath(os.path.dirname(os.path.abspath(sys.executable)))


def _fresh_copy() -> str:
    """A new copy of this process's interpreter under a name of PARENT_PREFIX, never started before.

    Every person's serve is a fork of the warm parent and keeps, as its own program, a reference to
    the file that parent was started from, on the box's own mount; through it a person can change
    that file's mode, though not its content, and the kernel will not let a process re-name its
    program. So the file must be one nothing else is ever started from. A fresh copy for each start
    is that: no serve was forked from it before it ran, and the caller removes its name once the
    parent has made its first ctypes callback (:func:`started`, zygote._ExecParent). The release's
    ordinary interpreter is then in no person's reach, and it is what the warm parent and every
    serve start their own programs from (:func:`use_ordinary_program`).

    The copy finds its library as the venv's own interpreter does, through the venv's pyvenv.cfg one
    directory up, so it is made only in a venv's (or a release's venv's) bin: any other directory
    is refused, a base interpreter's above all, which other installs share."""
    directory = _program_dir()
    base = os.path.realpath(sys.executable)
    if not os.path.isfile(os.path.join(os.path.dirname(directory), "pyvenv.cfg")):
        raise OSError(f"{directory} is not a venv's bin, so no interpreter copy is made there")
    # Copies of fronts that are gone; ours go in started(). Only where this process can see every
    # pid: from a pid namespace of its own a live front looks dead (rsi_core.pidreclaim). The import
    # is here because the probe process loads this file alone and never makes a copy.
    from rsi_core.pidreclaim import sees_all_processes
    for name in (os.listdir(directory) if sees_all_processes() else ()):
        if name.startswith(PARENT_PREFIX):
            owner = name[len(PARENT_PREFIX):].split(".")[0]
            if not owner.isdigit() or not os.path.exists(f"/proc/{owner}"):
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(directory, name))
    # Parallel starts in this process must share neither the staging file
    # nor the destination. Reserve one number for both names before copying.
    suffix = f"{os.getpid()}.{next(_copies)}"
    path = os.path.join(directory, PARENT_PREFIX + suffix)
    part = os.path.join(directory, f".kscope-warm.{suffix}.part")
    try:
        shutil.copyfile(base, part)
        os.chmod(part, 0o700)
        os.replace(part, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(part)
        raise
    return path


def parent_program() -> Optional[str]:
    """The program to start a personal warm parent from: a fresh copy when this front gives views,
    else None (the front's own interpreter, as before the view existed). A copy that cannot be made
    is said with its reason, and only this parent starts from the ordinary interpreter, so the serves
    forked from it get no view (zygote._ExecParent.from_copy); the next parent tries a copy again."""
    if _off is not None:
        return None
    try:
        return _fresh_copy()
    except OSError as exc:
        print(f"[serve] WARNING: the warm parent's own interpreter copy could not be made ({exc}), so the "
              "serves forked from this parent get no view of their own", file=sys.stderr, flush=True)
        return None


def start_copy(program: str, launch):
    """Start the new copy once the kernel lets it run.

    A concurrent fork can briefly inherit the copy's write descriptor.
    ETXTBSY means the program never ran. Other errors propagate immediately.
    """
    for delay in (0.005, 0.025, 0.125):
        try:
            return launch(program)
        except OSError as exc:
            if exc.errno != errno.ETXTBSY:
                raise
            time.sleep(delay)
    return launch(program)


def failed(program: str, exc: BaseException) -> None:
    """The copy ``program`` could not be started: said with the reason, and the caller starts only
    this parent from the ordinary interpreter, so the serves forked from it get no view; the next
    parent tries a copy again."""
    print(f"[serve] WARNING: the warm parent's own interpreter copy could not be started ({exc}), so the "
          "serves forked from this parent get no view of their own", file=sys.stderr, flush=True)
    started(program)


def started(program: Optional[str]) -> None:
    """The warm parent started from ``program`` is running: its name goes, so nothing is ever
    started from that file again. The parent keeps running from the file itself."""
    if program:
        with contextlib.suppress(OSError):
            os.unlink(program)


def use_ordinary_program(program: str) -> None:
    """In a warm parent started from a copy: name the release's ordinary interpreter as the one this
    process, and every serve forked from it, starts its own programs from (workers, the NVRTC
    server, probes, multiprocessing). No default can then pick the copy."""
    import multiprocessing
    sys.executable = program
    multiprocessing.set_executable(program)


class ViewUnavailable(RuntimeError):
    """This process could not enter its view; the message names the step and the kernel's reason."""


class _MountAttr(ctypes.Structure):
    _fields_ = [("attr_set", ctypes.c_uint64), ("attr_clr", ctypes.c_uint64),
                ("propagation", ctypes.c_uint64), ("userns_fd", ctypes.c_uint64)]


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def _check(result: int, what: str) -> int:
    if result < 0:
        err = ctypes.get_errno()
        raise ViewUnavailable(f"{what}: {os.strerror(err)} ({errno.errorcode.get(err, err)})")
    return result


#: the probe's time limit
PROBE_S = 20.0
# The probe process loads this one file by its path and nothing else of the package: this module needs
# only the standard library, and a front's start should not wait for more (56 ms through the package,
# about 25 ms this way, measured 2026-11-12).
_PROBE = ("import importlib.util, json, sys; spec = json.loads(sys.argv[1])\n"
          "found = importlib.util.spec_from_file_location('person_view', spec['module'])\n"
          "person_view = importlib.util.module_from_spec(found); found.loader.exec_module(person_view)\n"
          "try:\n    person_view.enter(spec['people'], spec['home']); print('ok')\n"
          "except person_view.ViewUnavailable as exc:\n    print(str(exc)[:400])\n")


def probe() -> Optional[str]:
    """Find out, once at a front's start, whether this box gives a person's serve its own view, and
    remember it (:func:`off_reason`) -> None, or why not, in words for an operator.

    It does what a serve would: a fresh interpreter copy is started as a new process, which builds a
    whole view around an empty stand-in home in a scratch directory and exits. So a box where any
    step fails (no AppArmor profile for the copy's name, no directory to attach at, a mount call
    refused) says so here, and never in a person's serve. A separate process and a time limit: the
    front may have threads, and a probe that hangs must not hang its start."""
    global _off
    import json
    import subprocess
    import tempfile
    scratch, program, why, ran = tempfile.mkdtemp(prefix="kscope-view-probe-"), None, None, False
    try:
        home = os.path.join(scratch, "home")
        os.mkdir(home, 0o700)
        program = _fresh_copy()
        spec = json.dumps({"module": os.path.abspath(__file__), "people": scratch, "home": home})
        said = subprocess.run([program, "-I", "-S", "-c", _PROBE, spec], capture_output=True, text=True, timeout=PROBE_S,
                              stdin=subprocess.DEVNULL, cwd="/")
        ran = True
        answer = said.stdout.strip().splitlines()[-1:] or [said.stderr.strip()[-300:] or "the probe said nothing"]
        why = None if answer[0] == "ok" else answer[0]
    except subprocess.TimeoutExpired:
        why = f"the probe gave no answer in {PROBE_S:.0f} s"
    except OSError as exc:
        why = f"the probe could not run: {exc}"
    finally:
        started(program)
        shutil.rmtree(scratch, ignore_errors=True)
    if why is not None:
        hint = ""
        if ran and ("EPERM" in why or "EACCES" in why or "Permission denied" in why):
            hint = (": this box gives a user namespace no capability unless the program has an AppArmor profile "
                    "that allows one (kernel.apparmor_restrict_unprivileged_userns); "
                    "the box's operator installs that profile from the host's install files")
        why = f"this box cannot give a serve its own view of the filesystem ({why}){hint}"
    _off = why
    return why


def _tree(libc, path: str, *, recursive: bool) -> int:
    flags = _OPEN_TREE_CLONE | _O_CLOEXEC | (_AT_RECURSIVE if recursive else 0)
    return _check(libc.syscall(_NR_OPEN_TREE, _AT_FDCWD, path.encode(), flags), f"clone the mounts under {path}")


def _attach(libc, tree: int, to: str) -> None:
    try:
        _check(libc.syscall(_NR_MOVE_MOUNT, tree, b"", _AT_FDCWD, to.encode(), _MOVE_MOUNT_F_EMPTY_PATH),
               f"attach the cloned mounts at {to}")
    finally:
        os.close(tree)


def _set_read_only(libc, tree: int, path: bytes, on: bool, flags: int, what: str) -> None:
    attr = _MountAttr(_MOUNT_ATTR_RDONLY if on else 0, 0 if on else _MOUNT_ATTR_RDONLY, 0, 0)
    _check(libc.syscall(_NR_MOUNT_SETATTR, tree, path, flags, ctypes.byref(attr), ctypes.sizeof(attr)), what)


def enter(people_dir: str, home: str) -> None:
    """See :func:`_enter`; any OSError of a step that names no reason of its own becomes ViewUnavailable."""
    try:
        _enter(people_dir, home)
    except OSError as exc:
        raise ViewUnavailable(f"build the view: {exc} ({errno.errorcode.get(exc.errno, exc.errno)})") from exc


def _enter(people_dir: str, home: str) -> None:
    """Put the calling process, which must have one thread, into its view: every mount read-only
    but `/proc` and ``home``, and ``people_dir`` holding ``home`` alone. ``home`` is a directory
    directly under ``people_dir``. ViewUnavailable, naming the step, when the kernel refuses one;
    the process may then be in a new namespace and should not go on as a serve."""
    people_dir, home = os.path.realpath(people_dir), os.path.realpath(home)
    if os.path.dirname(home) != people_dir:
        raise ViewUnavailable(f"{home} is not a directory directly under {people_dir}")
    staging = next((d for d in _STAGING if os.path.isdir(d) and not os.path.ismount(d)), None)
    if staging is None:
        raise ViewUnavailable(f"none of {', '.join(_STAGING)} is a plain directory to attach the view at")
    libc = _libc()
    uid, gid = os.getuid(), os.getgid()
    was_in = os.getcwd()
    _check(libc.unshare(CLONE_NEWUSER | CLONE_NEWNS), "make a user and a mount namespace")
    try:
        # the same user and group inside as outside, so the person's files are still their owner's
        with open("/proc/self/setgroups", "w") as stream:
            stream.write("deny")
        with open("/proc/self/uid_map", "w") as stream:
            stream.write(f"{uid} {uid} 1")
        with open("/proc/self/gid_map", "w") as stream:
            stream.write(f"{gid} {gid} 1")
    except OSError as exc:
        raise ViewUnavailable(f"map this user into its namespace: {exc} "
                              f"({errno.errorcode.get(exc.errno, exc.errno)})") from exc
    _check(libc.mount(None, b"/", None, _MS_REC | _MS_PRIVATE, None), "keep this namespace's mounts to itself")
    own = _tree(libc, home, recursive=True)                      # the person's home, still writable
    root = _tree(libc, "/", recursive=True)
    _set_read_only(libc, root, b"", True, _AT_EMPTY_PATH | _AT_RECURSIVE, "make every mount read-only")
    _attach(libc, root, staging)
    proc = os.open(staging + "/proc", os.O_PATH | os.O_CLOEXEC)
    try:
        _set_read_only(libc, proc, b"", False, _AT_EMPTY_PATH, "leave /proc as it was")
    finally:
        os.close(proc)
    inside = staging + people_dir
    _check(libc.mount(b"tmpfs", inside.encode(), b"tmpfs", _MS_NOSUID | _MS_NODEV, b"mode=0711,size=64k"),
           "put an empty directory where the people's is")
    os.mkdir(os.path.join(inside, os.path.basename(home)), 0o700)
    _attach(libc, own, os.path.join(inside, os.path.basename(home)))
    _check(libc.mount(None, inside.encode(), None, _MS_REMOUNT | _MS_RDONLY | _MS_NOSUID | _MS_NODEV, None),
           "make the people's directory read-only")
    os.chdir(staging)
    _check(libc.syscall(_NR_PIVOT_ROOT, b".", b"."), "make the view this process's root")
    _check(libc.umount2(b".", _MNT_DETACH), "let go of the box's own root")
    try:
        os.chdir(was_in)                 # the same directory, now by the view's own mounts
    except OSError:
        os.chdir("/")                    # it was in another person's home, which is not in the view
    # Give up every capability in the new namespace, for good: with them this process could remount
    # the view. The filter installed after this refuses the calls that make a further namespace,
    # where it would hold capabilities again.
    _check(libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "refuse new privileges")
    for cap in range(64):
        libc.prctl(_PR_CAPBSET_DROP, cap, 0, 0, 0)
    header = (ctypes.c_uint32 * 2)(0x20080522, 0)                # _LINUX_CAPABILITY_VERSION_3, this thread
    none = (ctypes.c_uint32 * 6)()
    _check(libc.syscall(_NR_CAPSET, ctypes.byref(header), ctypes.byref(none)), "give up every capability")
    global _inside
    _inside = True
