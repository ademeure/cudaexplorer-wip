"""Run a call in a forked child beside other work, keeping its answer only when the caller needs it.
Any doubt (the child printed, no fork, too little room, no spare CPU, an error or a stall) and the parent
runs fn() itself, so speculation changes when the work happens, never its result or output.

Fair forks: a shared serve says whether its ops may fork (``allowed``, ``refusal``). A speculating exact
apply uses about 1.8 cores, so a fork that takes cores another op needs slows that op more than it speeds
this one (two 8,731-row applies on 2 cores took 31 s each with forks and 24 s each without). The serve
publishes the CPUs its running ops keep busy and the CPUs they may use in a gate record it keeps
rewriting (``write_gate``), and every speculation fork (``speculative_fork``) reads it right at the fork,
together with the serve's CPU pressure where that reads (``gate_admit``, ``fork_room``)."""
from __future__ import annotations

import contextlib
import ctypes
import fcntl
import math
import os
import platform
import stat
import struct
import sys
import threading
import time
import weakref

from . import forksafe

#: Minimum fork room; default need is max(this, parent RSS).
MIN_FREE = 1 << 30
#: a child with no CPU progress this long is stuck (seconds)
STALL_S = 20.0


def available() -> bool:
    """Can this process fork a speculation at all."""
    return hasattr(os, "fork") and os.path.isdir("/proc/self")


def mem_available() -> int:
    """The memory a child may still dirty: MemAvailable, capped by a bounded container's room; 0
    when unreadable."""
    from rsi_core import proc
    got = proc.mem_available_bytes() or 0
    if not got:
        return 0
    try:
        room = proc.container_headroom_bytes(reserve_bytes=0)
    except Exception:                       # noqa: BLE001 - no fork, then
        return 0
    return got if room is None else min(got, room)


#: this process's live speculation children, and how many speculation
#: levels sit above it (0 in the original process)
_LIVE: set = set()
_DEPTH = 0
#: the room check, the fork and the reservation are one step across threads
_ADMIT = forksafe.fresh(threading.Lock())


# ---- fair forks: whether this op may fork now ---------------------------------------------------

#: the cores one speculating op takes: a speculating exact apply used 30.2 CPU-s in 16.9 s on 2 cores
#: and 28.7 CPU-s in 15.7 s unpinned, about 1.8 each time, where a serial one uses 1
FORK_CORES = 2
#: the gate file's format; any other content means no fork
GATE_FORMAT = "rsi-fork-gate@1"
#: a serve rewrites its gate record this often (seconds) when nothing changed, and on every change
REFRESH_S = 2.0
#: a gate record older than this (seconds), or stamped later than now, means no fork: its serve died or
#: can no longer write it, so the count it holds may be long gone
LEASE_S = 10.0
#: the largest gate file a reader takes (bytes); a record is about 300
GATE_MAX_BYTES = 4096
#: no fork while the serve's CPU pressure ("some avg10", percent) is at or above this. A box with idle
#: cores shows a few percent from bursts; at 10 a runnable task already waits for a CPU a tenth of the
#: time, so a speculation's extra core would come out of work that is waiting for one
PRESSURE_MAX = 10.0

# the words in force in this process, outermost first: False (no fork) or a check asked at every fork.
# allow() adds to them and takes back only its own, so a nested block can only tighten them, and they
# hold for every thread, one started without this context's copy included
_HELD: list = []
_HELD_LOCK = forksafe.fresh(threading.Lock())


def _words() -> list:
    """The words in force now, each once."""
    with _HELD_LOCK:
        held = list(_HELD)
    out: list = []
    for w in held:
        if not any(w is o or (w is not False and o is not False and w == o) for o in out):
            out.append(w)
    return out


def refusal() -> str | None:
    """Why this process may not fork a speculation now, or None when it may: the first word in force
    that says no. A check that raises or answers falsy says no."""
    for w in _words():
        if w is False:
            return "no fork: a caller said speculate=false"
        try:
            why_not = getattr(w, "why_not", None)
            if why_not is not None:
                why = why_not()
            else:
                why = None if w() else "no fork: its check said no"
        except Exception as exc:            # noqa: BLE001 - serial is always correct
            why = f"no fork: its check raised {type(exc).__name__}: {exc}"
        if why is not None:
            return why
    return None


def allowed() -> bool:
    """May this process fork a speculation now: every word in force says yes (``refusal``)."""
    return refusal() is None


@contextlib.contextmanager
def allow(flag=None, admit=None):
    """Tighten whether this process may fork speculations while the block runs: ``flag`` False forbids
    every fork, and ``admit``, a check asked at every fork, must answer yes. Both add to the words
    already in force, so nothing here loosens an enclosing block's (True or None adds nothing), and
    they hold for the whole process, threads that did not copy this context included."""
    mine = ([False] if flag is False else []) + ([admit] if admit is not None else [])
    with _HELD_LOCK:
        _HELD.extend(mine)
    try:
        yield
    finally:
        with _HELD_LOCK:
            for w in mine:
                for i in range(len(_HELD) - 1, -1, -1):
                    if _HELD[i] is w:
                        del _HELD[i]
                        break


def carrier(plan: dict | None = None) -> dict:
    """The words in force, with ``plan``'s own fields, as workflow batch plan fields for a process
    that cannot see this one's: ``fork_gate``, the gate file a gate_admit check reads, and ``speculate``
    False for a no, or for a word no plan field can carry (another kind of check, or a second gate
    file). Empty when nothing is in force and ``plan`` sets neither."""
    plan = plan if isinstance(plan, dict) else {}
    no = plan.get("speculate") is False
    gates = [plan["fork_gate"]] if isinstance(plan.get("fork_gate"), str) and plan["fork_gate"] else []
    for w in _words():
        if isinstance(w, _GateFile):
            if w.path not in gates:
                gates.append(w.path)
        else:
            no = True
    out: dict = {}
    if no or len(gates) > 1:
        out["speculate"] = False
    if gates:
        out["fork_gate"] = gates[0]
    return out


def fork_room(demand: int, cpus: int) -> bool:
    """Room for one more speculation: FORK_CORES for each of the ``demand`` CPUs a serve's running ops
    keep busy (one for most ops), within the ``cpus`` its ops may use."""
    return FORK_CORES * max(0, int(demand)) <= int(cpus)


def speculative_fork() -> int | None:
    """``os.fork()`` for a speculation child, with every word in force asked right at the fork: 0 in
    the child, the child's pid in the parent, or None when a word says no and nothing forked (the caller
    then runs the work itself, which gives the same answer)."""
    if refusal() is not None:
        return None
    return os.fork()


def write_gate(path: str, demand: int, cpus: int | None, *, pressure: str | None = None,
               refused: str | None = None) -> None:
    """Publish a serve's gate record at ``path`` in one rename: ``demand``, the CPUs its running ops
    keep busy; ``cpus``, the CPUs its ops may use; ``pressure``, the PSI file a fork asks (None: none
    reads here); or ``refused``, why every fork says no. Stamped with the time, so a reader refuses the
    record once it is LEASE_S old: the serve must keep rewriting it (REFRESH_S)."""
    from rsi_core import io as _io
    record = {"format": GATE_FORMAT, "demand": int(demand),
              "cpus": None if cpus is None else int(cpus), "pressure": pressure,
              "refused": refused, "written_at": time.time()}
    _io.atomic_write_json(path, record, fsync=False)


def _count(v, low: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= low


class _GateFile:
    """The check of a serve's gate file (write_gate), read at every fork: a fresh record with room for
    one more speculation (fork_room) and, where its PSI file reads, CPU pressure under PRESSURE_MAX. A
    missing, malformed, oversized, stale or future record says no."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __eq__(self, other) -> bool:
        return isinstance(other, _GateFile) and other.path == self.path

    def __hash__(self) -> int:
        return hash((_GateFile, self.path))

    def __call__(self) -> bool:
        return self.why_not() is None

    def why_not(self) -> str | None:
        from rsi_core import io as _io
        from rsi_core import proc
        if not (isinstance(self.path, str) and os.path.isabs(self.path)):
            return f"no fork: the gate file {self.path!r} is not an absolute path"
        try:
            got = _io.read_json_object(self.path, max_bytes=GATE_MAX_BYTES, label="fork gate")
        except ValueError as exc:
            return f"no fork: {exc}"
        demand, cpus, at = got.get("demand"), got.get("cpus"), got.get("written_at")
        psi, said = got.get("pressure"), got.get("refused")
        if (got.get("format") != GATE_FORMAT or not _count(demand, 0)
                or not (cpus is None or _count(cpus, 1))
                or not (isinstance(at, (int, float)) and not isinstance(at, bool) and math.isfinite(at))
                or not (psi is None or (isinstance(psi, str) and os.path.isabs(psi)))
                or not (said is None or isinstance(said, str)) or (cpus is None and said is None)):
            return f"no fork: {self.path} is not a {GATE_FORMAT} record"
        age = time.time() - at
        if age < 0:
            return f"no fork: {self.path} is stamped {-age:.1f} s in the future"
        if age > LEASE_S:
            return (f"no fork: {self.path} is {age:.0f} s old, past its {LEASE_S:g} s lease (its serve "
                    "stopped rewriting it)")
        if said is not None:
            return f"no fork: {said}"
        if not fork_room(demand, cpus):
            return (f"no fork: the serve's running ops keep {demand} CPU(s) busy, so a fork needs "
                    f"{FORK_CORES * demand} CPUs and the serve's ops may use {cpus}")
        some = proc.cpu_pressure(psi) if psi is not None else None
        if some is not None and some >= PRESSURE_MAX:
            return f"no fork: CPU pressure is {some:g}% (some avg10 in {psi}), at or above {PRESSURE_MAX:g}%"
        return None


def gate_admit(path: str):
    """The check ``allow`` takes for the serve's gate file at ``path``."""
    return _GateFile(path)


def live_children() -> frozenset:
    """The pids of this process's speculation children whose memory reservation has not ended. A
    child killed by ``_kill_and_reap`` leaves it once it has exited, before it is reaped; one that
    ``Speculation._wait`` reaps itself leaves it in ``answer()``, just after the reap."""
    return frozenset(_LIVE)


def room_needed() -> int:
    """The room a new child may need: one parent resident size (at least MIN_FREE) per copy-on-
    write copy not yet charged. A grandchild is not seen, so this can count one copy short."""
    try:
        with open("/proc/self/statm") as f:
            rss = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 1 << 62
    return max(MIN_FREE, rss) * (1 + len(_LIVE) + _DEPTH)


def cpu_ticks(pid: int):
    from rsi_core import proc
    total = None
    for p in [pid, *proc.descendants(pid)]:
        try:
            with open("/proc/%d/stat" % p) as f:
                fields = f.read().rsplit(")", 1)[1].split()
            ticks = sum(int(f) for f in fields[11:15])   # its own and its reaped children's
        except (OSError, ValueError, IndexError):
            if p == pid:
                return None
            continue                        # a descendant that just exited
        total = (total or 0) + ticks
    return total


#: descriptors every later speculation child keeps (keep_in_children): number -> (st_dev, st_ino)
_KEEP_IN_CHILDREN: dict = {}


def _names(fd: int, ident) -> bool:
    try:
        st = os.fstat(fd)
    except OSError:
        return False
    return (st.st_dev, st.st_ino) == ident


def keep_in_children(fd: int) -> None:
    """Every speculation child forked from now on keeps ``fd``, a socket or pipe it would drop otherwise, such
    as a channel each process forked from this one must hold, for as long as the number names that object: a
    channel closed and its number reused is dropped as any other."""
    st = os.fstat(fd)
    _KEEP_IN_CHILDREN[fd] = (st.st_dev, st.st_ino)


def _reopened(fd: int):
    """``fd``'s regular file opened again (a new open file, at the same offset), or None for anything else or a
    file this process cannot open again."""
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        # with its own flags, but O_NOFOLLOW (SQLite's), which refuses the /proc link itself, and the bits
        # of O_TMPFILE (a temporary file's), which would make a new file
        flags = fcntl.fcntl(fd, fcntl.F_GETFL) & ~(os.O_NOFOLLOW | getattr(os, "O_TMPFILE", 0))
        new = os.open(f"/proc/self/fd/{fd}", flags | os.O_CLOEXEC)
    except OSError:
        return None
    with contextlib.suppress(OSError):
        os.lseek(new, os.lseek(fd, 0, os.SEEK_CUR), os.SEEK_SET)
    return new


def drop_inherited_fds(keep=()) -> None:
    """In a forked speculation child: it shares no open file with its parent but 0 to 2, ``keep`` and what
    keep_in_children names. A flock or an open-file lock belongs to the open file, so each regular file is
    opened again onto its own number: the same file, with no lock, so a lock file a parent thread closes is
    free though the child lives on. The file stays, because SQLite keeps a record of every file a connection
    opened, which the child's own connection to the same store shares: a dropped WAL store's shared memory
    made every read there fail after 10 s. Anything else, or a file the child cannot open again (a read
    jail's), becomes the write end of a pipe nobody reads, so a read or write of one fails rather than reaching
    the parent's. Each number stays taken, so an object that still owns one closes that copy, never a file the
    child opened since. Two corners stay open, which no speculating caller meets: descriptors dup'd
    from one another no longer share an offset, and a mapping of a flocked file keeps the lock."""
    r, dead = os.pipe()
    os.close(r)
    keep = {0, 1, 2, dead, *keep, *(n for n, ident in _KEEP_IN_CHILDREN.items() if _names(n, ident))}
    for fd in map(int, os.listdir("/proc/self/fd")):
        if fd in keep:
            continue
        new = _reopened(fd)
        with contextlib.suppress(OSError):
            os.dup2(dead if new is None else new, fd, inheritable=False)
        if new is not None:
            os.close(new)
    os.close(dead)


def _said(fd: int) -> bool:
    """Whether the child wrote its answer byte to ``fd``, the pipe's non-blocking read end: False
    while it has not, and once it closed the pipe without it."""
    try:
        return bool(os.read(fd, 1))
    except BlockingIOError:
        return False


def _kill_and_reap(pid: int, owner: int | None = None) -> None:
    if owner is not None and os.getpid() != owner:
        return                              # a forked copy: not its child
    with contextlib.suppress(OSError):
        os.kill(pid, 9)
    # Wait for the exit without reaping (WNOWAIT), then end the reservation, then reap. An exited
    # child's memory is already gone, and a child this reaps, on the reaper thread of
    # Speculation._wait too, is never seen reaped while still in live_children().
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
    _LIVE.discard(pid)
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, 0)


def _die_with_forking_thread(parent: int) -> None:
    """In a forked child: die by SIGKILL with the thread that forked it (PR_SET_PDEATHSIG), or at once when that
    thread's process is already gone."""
    try:
        ctypes.CDLL(None).prctl(1, 9, 0, 0, 0)
    except Exception:                       # noqa: BLE001 - not Linux
        pass
    if os.getppid() != parent:
        os._exit(1)


# ---- system call filters: what a child that runs a stranger's input may not do ------------------

#: per machine: its AUDIT_ARCH and the number of seccomp (_install_filter)
_FILTER_MACHINES = {"x86_64": (0xC000003E, 317), "aarch64": (0xC00000B7, 277)}
#: per machine: the numbers of clone and clone3, and of the calls that can only start a process
#: (forbid_new_processes)
_PROCESS_CALLS = {"x86_64": (56, 435, (57, 58)),            # fork, vfork
                  "aarch64": (220, 435, ())}
#: what a filter answers: SECCOMP_RET_ALLOW, and SECCOMP_RET_ERRNO with EPERM or with ENOSYS
_ALLOW, _EPERM, _ENOSYS = 0x7FFF0000, 0x00050000 | 1, 0x00050000 | 38
#: the BPF codes a filter uses: load a word of struct seccomp_data, jump if equal, if at least or if any
#: bit is set, and return
_LD, _JEQ, _JGE, _JSET, _RET = 0x20, 0x15, 0x35, 0x45, 0x06


def forbid_new_processes() -> None:
    """Make this process, and every thread it has or starts, unable to start another process: fork and vfork fail with
    EPERM, and so does a clone without CLONE_THREAD, while clone3, whose flags a filter cannot read, fails with ENOSYS,
    so that glibc starts a thread with clone instead. A thread still starts. It is for a child that runs input a
    stranger wrote through a parser or a compiler that input might take over (:func:`json_in_child`'s, and the
    NVRTC server's in kerneltools.nvrtc_compile), so that nothing such a takeover starts outlives the child. It sets
    no_new_privs, which a filter needs, and imports nothing, so it runs under a jail that reads no file. OSError when
    the kernel refuses it, or on a machine whose numbers it lacks."""
    nr_clone, nr_clone3, starts = _this_machines(_PROCESS_CALLS)
    # a clone without CLONE_THREAD (0x10000) in the low half of its first argument, at 16 in struct seccomp_data
    clone = [_step(_JEQ, nr_clone, 0, 3), _step(_LD, 16), _step(_JSET, 0x10000, 1, 0), _step(_RET, _EPERM)]
    _install_filter({**dict.fromkeys(starts, _EPERM), nr_clone3: _ENOSYS}, clone,
                    "the filter that forbids new processes")


def forbid_calls(calls: dict, what: str) -> None:
    """Make this process, and every thread it has or starts, fail with EPERM each system call whose number ``calls``
    lists for this machine (it maps platform.machine() to a tuple of numbers), and every call made for another
    machine, as :func:`forbid_new_processes` does for its own calls. It sets no_new_privs and imports nothing, so it
    runs under a jail that reads no file (kerneltools.include_jail.forbid_sockets). Its filter stacks on any this
    process has already: the kernel runs every filter on each call and takes the strictest answer. OSError naming
    the filter, ``what``, when the kernel refuses it, or naming the machine where ``calls`` or the filter has no
    numbers for it."""
    _install_filter(dict.fromkeys(_this_machines(calls), _EPERM), [], what)


def _this_machines(table: dict):
    """``table``'s entry for this machine; OSError (ENOSYS) on a machine it has none for."""
    if platform.machine() not in table:
        raise OSError(38, f"no system call numbers for {platform.machine()}")       # ENOSYS
    return table[platform.machine()]


def _step(code: int, k: int, jt: int = 0, jf: int = 0) -> bytes:
    """One step of a filter (struct sock_filter); jt and jf skip that many steps."""
    return struct.pack("HBBI", code, jt, jf, k)


def _install_filter(answers: dict, more: list, what: str) -> None:
    """Install a seccomp filter on this process and every thread it has or starts (SECCOMP_FILTER_FLAG_TSYNC: every
    thread, or none). It answers a call made for another machine (another AUDIT_ARCH, or an x32 call) with EPERM and
    each call number in ``answers`` with its answer. ``more``, steps run with the call's number loaded, may answer
    any other call, and the filter lets through what they leave. It sets no_new_privs first, which a filter needs."""
    arch, nr_seccomp = _this_machines(_FILTER_MACHINES)
    # the arch at 4 and the call's number at 0 (struct seccomp_data)
    program = [_step(_LD, 4), _step(_JEQ, arch, 1, 0), _step(_RET, _EPERM), _step(_LD, 0)]
    if platform.machine() == "x86_64":
        program += [_step(_JGE, 0x40000000, 0, 1), _step(_RET, _EPERM)]                  # an x32 call
    for nr, answer in answers.items():
        program += [_step(_JEQ, nr, 0, 1), _step(_RET, answer)]
    program += [*more, _step(_RET, _ALLOW)]
    code = b"".join(program)
    buffer = ctypes.create_string_buffer(code, len(code))

    class Program(ctypes.Structure):                # struct sock_fprog
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:                                                 # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), f"{what} did not install: " + os.strerror(ctypes.get_errno()))
    # SECCOMP_SET_MODE_FILTER with SECCOMP_FILTER_FLAG_TSYNC: every thread, or none
    got = libc.syscall(nr_seccomp, 1, 1, ctypes.byref(Program(len(program), ctypes.cast(buffer, ctypes.c_void_p))))
    if got > 0:
        # the id of a thread that could not take the filter with the others; the call set no errno
        raise OSError(f"{what} did not install: thread {got} could not take it with the others")
    if got != 0:
        raise OSError(ctypes.get_errno(), f"{what} did not install: " + os.strerror(ctypes.get_errno()))


def json_in_child(fn, stop=None, max_bytes: int = 8 << 20):
    """``fn()`` run in a child forked for this one call, which sends its value back as JSON -> that value, or None
    when the child gave none: it raised or died, sent more than ``max_bytes`` or bytes that are not JSON, or ``stop()``
    (asked every 20 ms) said True first, which kills it. Unlike :class:`Speculation`, whose pickle the parent loads,
    nothing the child sends can run code here, so it serves a call over input a stranger wrote whose parser that
    input might take over: a guest build's libclang parse (lineinfo_split/verify.py ``_tree_in_child``). The child
    shares no open file with this process but its answer's pipe (drop_inherited_fds), memoizes for itself alone
    (serve_mode.forked_child), can start no process (:func:`forbid_new_processes`), says on stderr why its call
    raised, and dies with the thread that forked it. It runs whatever this process allows, with no fair-forks word or
    room check, so it is for a short call its caller would otherwise run in line."""
    import json
    import select
    import warnings
    r, w = os.pipe()
    parent = os.getpid()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)        # a fork of a process with threads
        pid = os.fork()
    if pid == 0:
        code = 1
        try:
            _die_with_forking_thread(parent)
            drop_inherited_fds((w,))
            from . import serve_mode
            serve_mode.forked_child()
            forbid_new_processes()
            view = memoryview(json.dumps(fn(), separators=(",", ":")).encode())
            while view:
                view = view[os.write(w, view):]
            code = 0
        except BaseException as exc:            # noqa: BLE001 the parent answers without it; its log says why
            with contextlib.suppress(Exception):
                sys.stderr.write(f"json_in_child: the call raised {type(exc).__name__}: {str(exc)[:300]}\n")
                sys.stderr.flush()
        finally:
            os._exit(code)
    os.close(w)
    data, poller = bytearray(), select.poll()
    poller.register(r, select.POLLIN)
    try:
        while not (stop is not None and stop()):
            if not poller.poll(20):
                continue
            chunk = os.read(r, 1 << 20)
            if not chunk:
                _pid, status = os.waitpid(pid, 0)
                pid = None
                return json.loads(data) if os.waitstatus_to_exitcode(status) == 0 else None
            data += chunk
            if len(data) > max_bytes:
                return None
        return None
    except (OSError, ValueError, RecursionError):
        return None
    finally:
        os.close(r)
        if pid is not None:
            _kill_and_reap(pid)


class Speculation:
    """``fn()`` started in a forked child; ``result()`` is its return value when it printed
    nothing, or ``fn()`` run here when the child cannot give one. The child shares no open file with
    this process but the descriptors ``keep_fds`` names (drop_inherited_fds), such as a file it sends answers
    through."""

    def __init__(self, fn, *, enabled: bool = True, min_free: int | None = None,
                 stall_s: float | None = None, keep_fds=()):
        import tempfile
        self.fn = fn
        self.keep_fds = tuple(keep_fds)
        self.pid = None
        self.box = None
        self.done = self._done_w = None
        self._reaping = False               # a thread reaps the child, which answered (_wait)
        self._finalizer = None
        self.stall_s = STALL_S if stall_s is None else stall_s
        if not enabled or not available():
            return
        try:
            self.box = tempfile.TemporaryFile()
            # the child writes a byte to _done_w once its answer is whole in the box (_answered); the
            # read end is a file, so a Speculation dropped without cancel() still closes it
            r, self._done_w = os.pipe()
            os.set_blocking(r, False)       # another fork may hold the write end too (_said)
            self.done = os.fdopen(r, "rb", buffering=0)
        except OSError:
            self.cancel()
            return
        for s in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                s.flush()
        import warnings
        self._parent = os.getpid()
        with _ADMIT:
            if mem_available() < (room_needed() if min_free is None
                                  else min_free):
                self.cancel()
                return
            try:
                with warnings.catch_warnings():
                    # (a worker thread forks: only this thread runs in the child)
                    warnings.simplefilter("ignore", DeprecationWarning)
                    pid = speculative_fork()
            except OSError:
                self.cancel()
                return
            if pid is None:                 # no CPU to spare for it (fair forks): as with no room
                self.cancel()
                return
            if pid == 0:                    # the child: never returns
                self._child()
            os.close(self._done_w)
            self._done_w = None
            self.pid = pid
            _LIVE.add(pid)
        # a Speculation dropped on an exception path still kills and reaps
        # its child (no zombie, no leftover work)
        self._finalizer = weakref.finalize(self, _kill_and_reap, pid, os.getpid())

    def _child(self):
        import io
        import pickle
        import tempfile
        global _DEPTH
        code = 1
        # this copy and the parent's other live children are not charged yet
        _DEPTH += 1 + len(_LIVE)
        _LIVE.clear()
        try:
            # Child dies with its forking thread, including nested cancellation;
            # inherited parent descriptors cannot outlive it.
            _die_with_forking_thread(self._parent)
            drop_inherited_fds((self.box.fileno(), self._done_w, *self.keep_fds))
            # Capture both streams: the parent accepts only a silent answer.
            cap = [tempfile.TemporaryFile() for _ in (1, 2)]
            for fd, f in zip((1, 2), cap):
                os.dup2(f.fileno(), fd)
            sys.stdout, sys.stderr = (
                io.TextIOWrapper(io.FileIO(fd, "w", closefd=False),
                                 encoding="utf-8", errors="surrogateescape",
                                 line_buffering=True)
                for fd in (1, 2))
            from . import serve_mode
            serve_mode.forked_child()       # or a served op's child memoizes nothing
            got = self.fn()
            texts = []
            for s, f in zip((sys.stdout, sys.stderr), cap):
                s.flush()
                f.seek(0)
                texts.append(f.read().decode("utf-8", "surrogateescape"))
            data = pickle.dumps((got, texts[0], texts[1]),
                                protocol=pickle.HIGHEST_PROTOCOL)
            fd = self.box.fileno()
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            self._answered()
            code = 0
        except BaseException:               # noqa: BLE001 - the parent reruns
            code = 1
        finally:
            os._exit(code)

    def _answered(self) -> None:
        """In the child: say the answer is whole in the box, so the parent reads it without
        waiting for this process's exit, which unmaps the copy of the parent's memory (about 76
        ms after a fill of a 728-row sm_103a kernel on a loaded box)."""
        os.write(self._done_w, b"\1")

    def _wait(self, stop=None) -> int:
        """0 once the child said its answer is whole (_answered), whatever it does after, its exit
        included; else its exit status once it ends, or -1 when it is gone, stopped or stalled. A
        ``stop`` that says True before the child ends wins over an answer it gave. A child that
        answered and still runs is reaped by a thread of its own (_kill_and_reap), so the caller does
        not wait for its exit."""
        import select
        from .pidfd import pidfd_open
        try:
            pidfd = pidfd_open(self.pid)
        except (AttributeError, OSError):
            pidfd = None
        done = self.done.fileno()
        last, idle, ready = None, time.monotonic(), ()
        try:
            # poll supports server fds above select's FD_SETSIZE (1024).
            poller = select.poll()
            poller.register(done, select.POLLIN)
            if pidfd is not None:
                poller.register(pidfd, select.POLLIN)
            while True:
                try:
                    pid, status = os.waitpid(self.pid, os.WNOHANG)
                except ChildProcessError:
                    return -1
                if pid:
                    return 0 if status and done is not None and _said(done) else status
                if stop is not None and stop():
                    self.cancel()
                    return -1
                if done in ready:
                    if _said(done):
                        self._reaping = True
                        threading.Thread(target=_kill_and_reap, args=(self.pid, os.getpid()),
                                         name="speculate-reap", daemon=True).start()
                        return 0
                    poller.unregister(done)        # it closed without a word: its exit decides
                    done = None
                ticks = cpu_ticks(self.pid)
                now = time.monotonic()
                if ticks is None or ticks != last:
                    last, idle = ticks, now
                elif now - idle > self.stall_s:
                    self.cancel()
                    return -1
                ready = [fd for fd, _ in poller.poll(1000 if pidfd is not None else 10)]
        finally:
            if pidfd is not None:
                os.close(pidfd)

    def cancel(self) -> None:
        if self.pid is not None:
            _kill_and_reap(self.pid)
            self.pid = None
        if getattr(self, "_finalizer", None) is not None:
            self._finalizer.detach()
        if self.box is not None:
            self.box.close()
            self.box = None
        if self.done is not None:
            self.done.close()
            self.done = None
        if self._done_w is not None:
            os.close(self._done_w)
            self._done_w = None

    def answer(self, stop=None):
        """``(value, stdout, stderr)`` of the child, or None when it gave none (no child, a
        failure, a stall): never runs ``fn`` here and replays nothing; the caller decides what
        the output means. ``stop`` is asked about once a second while the child runs; once it
        says True the child is killed and the answer is None."""
        got = None
        if self.pid is not None:
            try:
                status = self._wait(stop)
            except Exception:               # noqa: BLE001 - any doubt: serial
                self.cancel()
                return None
            if not self._reaping:           # else the reaper drops it once the child is gone, so
                _LIVE.discard(self.pid)     # room_needed counts its memory until then
            self.pid = None
            if self._finalizer is not None:
                self._finalizer.detach()
            if status == 0:
                import pickle
                try:
                    self.box.seek(0)
                    got = pickle.load(self.box)
                except Exception:           # noqa: BLE001 - no answer
                    got = None
        self.cancel()
        return got

    def result(self):
        """The child's value when it printed nothing; else fn() run here. Output is never replayed:
        a replay loses the serial interleaving, and printing may have set warn-once state."""
        got = self.answer()
        if got is None or got[1] or got[2]:
            return self.fn()
        return got[0]
