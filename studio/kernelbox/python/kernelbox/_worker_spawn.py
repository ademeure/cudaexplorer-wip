"""Starting, connecting to and stopping a KernelBox worker daemon, and the
shared-memory arenas a session hands it."""
from __future__ import annotations

import atexit
import collections
import contextlib
import errno
import os
import shutil
import signal
import socket
import stat
import struct
import subprocess
import tempfile
import threading
import time
import uuid

from rsi_core import fdwait, forksafe, pidreclaim
from rsi_core.proc import OOM_SCORE_ADJ

from . import _arena_pool, locality
# Imported here and not in _LeftInGroup's poll, where an import could fail for want of a descriptor (EMFILE), or wait
# in a forked child on an import lock that another thread held at the fork
from . import _warm_profile_guard
from kerneltools.knobs import env_float as _env_float, env_int as _env_int
from ._runtime_paths import _find_worker_daemon, _worker_preexec_noop
from ._undead_workers import (note_survivor, note_undead_worker, reap_killed_worker,
                              wait_out_undead_workers)
from ._worker_ipc import (PAGEABLE_ACCESS_ENV, WorkerStartError, _ipc_recv_all, _ipc_send_all,
                          _ipc_send_and_close_fds, _ipc_send_fd, _ipc_send_fds,
                          _note_started_without_switch, _say, _start_error, _worker_marks)
# How a worker confines itself, which a storeless server's start sets without importing this module
from ._worker_ipc import (CONFINE_ENV, CONFINE_REFUSED_EXIT, CONFINE_REFUSED_SAID,  # noqa: F401
                          _confine_word, require_confinement)
# The worker's default watchdog lives in _worker_ipc, which never imports torch; a caller
# that still imports it from here gets the same function.
from ._worker_ipc import _default_kernel_timeout_s  # noqa: F401
from ._worker_proto import (
    _ARENA_COUNT, _MAX_BUFS, _SIDE_ARENA_COUNT, _V21_SOCK_PATHS, _WORKER_REQ_ARENA_SETUP,
    _WORKER_SETUP_LAYOUT_FMT, WORKER_STATUS_PAGEABLE_ACCESS, _arena_slot_domain, _handshake,
    _pack_worker_cfg,
)


# What a process that runs a person's kernel asks for as its first act, as an nvdisasm run does
# (rsi_core.proc.capped_argv): the kernel stops it first when KernelBox's memory runs out, so that one
# run ends and never KernelBox's server with everyone's runs. The group's redirect keeps a
# refused write (a sandbox) silent; the process then keeps the default score.
_OOM_FIRST_SH = f'{{ echo {OOM_SCORE_ADJ} > /proc/self/oom_score_adj; }} 2>/dev/null; exec "$@"'

# A worker starts only on a GPU whose kernels reach device memory alone (cuda_check.c
# cu_device_memory_only), which it makes so for its own process where the driver lets it
# (src/worker/worker_uvm.c). Where the driver says a kernel reaches host memory, the worker exits with
# PAGEABLE_ACCESS_EXIT (cuda_check.h KBOX_EXIT_PAGEABLE_ACCESS) after a stderr line that starts with
# PAGEABLE_ACCESS_SAID, which tells the refusal under a profiler or a sanitizer too, whose exit
# status is its own. Where the driver does not answer, the worker's line starts with
# PAGEABLE_UNKNOWN_SAID and it exits as any failed start does. So the first code is only ever said
# of a driver that answered, which its readers rely on (the self-host install's check passes on it).
# The operator's setting PAGEABLE_ACCESS_ENV reaches the worker through _worker_spawn_env, and a
# root profiler's worker through its sudo command line (_ncu_profile.build_ncu_worker_command).
PAGEABLE_ACCESS_EXIT = 78
PAGEABLE_ACCESS_SAID = "[worker] refused, pageable_host_memory:"
PAGEABLE_ACCESS_UNKNOWN = "pageable_access_unknown"
PAGEABLE_UNKNOWN_SAID = f"[worker] {PAGEABLE_ACCESS_UNKNOWN}:"


# What the start error adds for a GPU refused at an arena setup, where "did not start" would
# mislead: the worker was up on its first GPU, and the one it refused came after
FURTHER_GPU_REFUSED = ("\n  the worker was up on its first GPU, and the GPU it refused is a further one "
                       "that this run asked for")


def _pageable_refusal(detail: str = "", *, spawn_s=None) -> WorkerStartError:
    """The start error for a GPU a worker refuses because its driver says a kernel reaches host
    memory: its first at the start, or a further one at an arena setup
    (WORKER_STATUS_PAGEABLE_ACCESS, whose callers add FURTHER_GPU_REFUSED). No retry starts a worker
    there, because the host's operator has to change the driver's setting or allow it. The words
    name the code too, for a caller that is handed only the words."""
    why = ("it refused a GPU whose driver lets a kernel reach the worker's own host memory "
           "(pageable_host_memory: pageable memory access, HMM). The host's operator loads "
           f"nvidia_uvm with uvm_disable_hmm=1, or sets {PAGEABLE_ACCESS_ENV}=allow on a box that "
           "runs only its owner's kernels")
    return _start_error(why, "pageable_host_memory", False, detail, spawn_s=spawn_s)


def _stderr_detail(stderr: str) -> str:
    """Keep the end of a failed start's scrubbed stderr or profiler log."""
    from ._gpu_verification import _MAX_TRACEBACK_BYTES
    if len(stderr) > _MAX_TRACEBACK_BYTES:
        stderr = stderr[-_MAX_TRACEBACK_BYTES:] + "..."
    return f"\n  stderr: {stderr}"


def _confine_refusal(stderr: str = "", *, spawn_s=None, wrapped: bool = False, reason: str = "") -> WorkerStartError:
    """The start error of a worker that KBOX_WORKER_CONFINE=required stopped, because the kernel could not
    apply its rule set to every thread, or its system call filter, or, for a worker under ncu or
    compute-sanitizer (``wrapped``), the outer layer its exec wrapper applies before the tool starts. No retry
    starts one there: the host's operator moves to a kernel with Landlock version 8, or sets the word "on" on
    a box that runs only its owner's kernels. The words name the code too, for a caller that is handed only
    the words."""
    # The release log keeps only the first 260 characters. Find the worker's line before a tool's later
    # output can push it out of the stderr tail. The worker's own line comes before any tool output, so the first
    # marker is the real one, and a tool or kernel that writes the marker later cannot replace the reason.
    _, marker, line = stderr.partition(CONFINE_REFUSED_SAID)
    if marker:
        reason = line[:512].partition("\n")[0].partition(f"; {CONFINE_ENV}=")[0].strip()
        reason = reason or "the worker's confinement refusal gave no reason"
    elif not reason:
        reason = f"exit {CONFINE_REFUSED_EXIT} without a recorded worker refusal"
    what = ("The profiled or sanitized worker starts only under its Landlock rule set, applied before NCU or "
            "compute-sanitizer starts" if wrapped else
            "The worker needs its Landlock rule set on every thread and its system call filter")
    why = (f"confinement_unavailable ({reason}). {what}. Where the kernel's Landlock is older than version 8, "
           "the host's operator moves to a newer kernel. On a box that runs only its owner's kernels, "
           f"{CONFINE_ENV}=on or off in the server's environment is the recovery setting. A shared studio "
           "that runs other people's kernels requires confinement")
    detail = _stderr_detail(stderr) if stderr else ""
    return _start_error(why, "confinement_unavailable", False, detail, spawn_s=spawn_s)


def _root_profile_refusal() -> WorkerStartError:
    """The start error of an NCU profile run as root through sudo (KBOX_NCU_SUDO, or ``sudo`` in its config)
    on a server that requires the worker's rule set. A root ncu's worker binds its socket in /tmp and chowns
    it by path, and a confined root keeps every capability, so it cannot run under the rule set; it is refused
    before anything starts, and no retry starts it."""
    why = ("an NCU profile run as root through sudo cannot run under the worker's rule set "
           "(confinement_unavailable). On an install whose people run kernels, let the driver allow profiling "
           "without root (NVreg_RestrictProfilingToAdminUsers=0) and unset KBOX_NCU_SUDO")
    return _start_error(why, "confinement_unavailable", False)


def _pageable_unknown(detail: str = "", *, spawn_s=None) -> WorkerStartError:
    """The start error for a first GPU whose driver does not answer whether a kernel reaches host
    memory. Its code is its own, and neither the code nor these words name _pageable_refusal's, so a
    caller that finds that one knows the driver answered. No retry starts a worker there either."""
    why = ("it refused a GPU whose driver does not say whether a kernel reaches the worker's own "
           f"host memory ({PAGEABLE_ACCESS_UNKNOWN}: the read of pageable memory access failed). A "
           "worker starts there once the driver answers that a kernel does not, or the host's "
           f"operator sets {PAGEABLE_ACCESS_ENV}=allow on a box that runs only its owner's kernels")
    return _start_error(why, PAGEABLE_ACCESS_UNKNOWN, False, detail, spawn_s=spawn_s)


def _stderr_so_far(stream) -> bytes:
    """What a worker's stderr pipe ``stream`` holds now, read without waiting for more."""
    raw = []
    while fdwait.readable(stream, 0):
        data = stream.read1(4096)
        if not data:
            break
        raw.append(data)
    return b"".join(raw)


def _gpu_refusal_said(proc) -> str:
    """The worker's line that refuses a GPU over the host's memory (PAGEABLE_ACCESS_SAID or
    PAGEABLE_UNKNOWN_SAID), from what its stderr pipe holds now, without the "[worker] " before it,
    else "". The worker writes the line before its reply, so a caller that has the reply finds it. A
    worker whose stderr is no pipe has none here: a profiler's writes to the profiler's log."""
    stream = getattr(proc, "stderr", None)
    if stream is None:
        return ""
    for line in _stderr_so_far(stream).decode(errors="replace").splitlines():
        line = line.strip()
        if line.startswith((PAGEABLE_ACCESS_SAID, PAGEABLE_UNKNOWN_SAID)):
            return line.split("] ", 1)[-1]
    return ""


def _arena_setup_error(status, proc) -> RuntimeError:
    """The error for a status other than 0 to the spawner's ARENA_SETUP. A further GPU the worker
    refuses over the host's memory gets the start error its first GPU would get: by the reply's
    status where the driver said a kernel reaches host memory, and by the worker's line where the
    driver did not answer, which replies as any failure does. Either ends with that line, which
    names the GPU, where ``proc``'s stderr is a pipe."""
    said = _gpu_refusal_said(proc)
    detail = FURTHER_GPU_REFUSED + (f"\n  {said}" if said else "")
    if status == WORKER_STATUS_PAGEABLE_ACCESS:
        return _pageable_refusal(detail)
    if said.startswith(f"{PAGEABLE_ACCESS_UNKNOWN}:"):
        return _pageable_unknown(detail)
    return RuntimeError("worker arena pre-setup failed")


def oom_first_argv(argv: list) -> list:
    """``argv`` started through /bin/sh, which raises its own score and then execs ``argv`` in its
    place, so the process and everything it starts carry the score from their first instruction
    (a run_harness child raises its own the same way, harness_eval._child_run_batch)."""
    return ["/bin/sh", "-c", _OOM_FIRST_SH, "kbox-worker", *argv]


# idle_deadline: the monotonic time by which an unconnected daemon has exited on its own
_WorkerHandle = collections.namedtuple(
    "_WorkerHandle",
    ("proc", "sock_path", "spawn_s", "profile_ncu", "arena_state",
     "stdout_tail", "idle_deadline", "sock", "fits_path", "caps"),
    defaults=(None, None, None, None, None, None, None))


class _WorkerStdoutTail:
    """Drains worker stdout continuously: CUDA printf blocks stream sync on a
    full pipe. The cap bounds the kept tail, not what is read."""

    CAP = 65536

    def __init__(self, pipe):
        self._pipe = pipe
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._dropped = False          # the cap ate bytes since the last take
        self._eof = threading.Event()
        threading.Thread(target=self._run, daemon=True,
                         name="kbox-worker-stdout").start()

    def _run(self):
        # a failed reader would close the pipe under its writer
        read = getattr(self._pipe, "read1", None) or self._pipe.read
        try:
            while True:
                data = read(65536)
                if not data:
                    break
                with self._lock:
                    self._buf += data
                    if len(self._buf) > self.CAP:
                        del self._buf[:len(self._buf) - self.CAP]
                        self._dropped = True
        except Exception:  # noqa: S110 - a dead pipe ends the tail; take() reads what arrived
            pass
        finally:
            # Popen owns the pipe: closing it here races communicate() into EBADF
            self._eof.set()

    def take(self, settle_s=0.05):
        """``(text, truncated)`` printed since the last take.

        The worker prints before it replies, but the reader thread may not
        have run yet: wait while the pipe still has bytes, then for two stable
        buffer reads, or this run's output lands in the next take."""
        deadline = time.monotonic() + settle_s
        while not self._eof.is_set() and time.monotonic() < deadline:
            try:
                if not fdwait.readable(self._pipe.fileno(), 0):
                    break                      # kernel pipe drained
            except Exception:                  # no fd, or it is gone: the reader owns the rest
                break
            time.sleep(0.001)
        with self._lock:
            prev = len(self._buf)
        while time.monotonic() < deadline and not self._eof.is_set():
            time.sleep(0.002)
            with self._lock:
                cur = len(self._buf)
            if cur == prev:
                break
            prev = cur
        with self._lock:
            text = self._buf.decode("utf-8", errors="replace")
            self._buf.clear()
            truncated, self._dropped = self._dropped, False
        return text, truncated


def _worker_stdout_mode():
    """capture (default), inherit (QuickRunCUDA) or devnull."""
    raw = os.environ.get("KBOX_WORKER_STDOUT", "capture").strip().lower()
    if raw == "inherit":
        return "inherit"
    if raw in ("0", "off", "false", "devnull", "discard", "none"):
        return "devnull"
    return "capture"


def _worker_start_timeout_s():
    # before its socket exists the daemon runs cuInit, makes its context and compiles the
    # L2 helper with NVRTC. That takes 0.3-1.7 s on L4 and B200, but past 5 s now and then on RTX
    # PRO 6000 and B300, where a retry then starts fine. A late worker is healthy,
    # and a dead one usually exits early, so the larger budget only slows the report of a stuck one.
    return _env_float("KBOX_WORKER_START_TIMEOUT_S", 30.0,
                      low=0.0, low_exclusive=True, high=120.0)


def _worker_connect_timeout_s():
    """Connect, handshake and arena-setup budget, for a worker whose socket already exists: the
    old 5 s, or an operator's smaller start budget. Kept apart from the 30 s ready budget so a
    stuck refill cannot hold a pool's close past Modal's 30 s exit window."""
    return min(_worker_start_timeout_s(), 5.0)


def _kill_worker_group(proc):
    """SIGKILL the worker's own process group (sanitizer children too), else the worker. Nothing once ``proc`` is
    reaped, because its ids may name other processes then, and a sanitizer's group only through its own group kill,
    which signals it under its poll's lock while the sanitizer is not reaped (_stop_its_group_before_reaping)."""
    if getattr(proc, '_kbox_profiler_cancel', None) is not None:
        from .profiler_lock import stop
        stop(proc, signal.SIGKILL)
        return
    if getattr(proc, "returncode", None) is not None:
        return
    kill_group = getattr(proc, "_kbox_kill_group", None)
    if kill_group is not None:
        kill_group()
        return
    try:
        # only a group we created may be signalled: our own group holds the server
        if os.getpgid(proc.pid) == proc.pid:
            pidreclaim.signal_group(proc.pid, signal.SIGKILL)
            return
    except pidreclaim.SignalRefused:
        return                             # never fall back past a refusal
    except (OSError, AttributeError):
        pass                               # no group of its own, or it is gone: signal the process
    with contextlib.suppress(OSError):
        pidreclaim.signal_popen(proc, signal.SIGKILL)   # Popen.kill() is unguarded


def _worker_checkout_wait_s():
    """A refill wait this long, then the synchronous spawn."""
    return _env_float("KBOX_WORKER_CHECKOUT_WAIT_S", 1.0,
                      low=0.0, high=30.0)


def _worker_prealloc_wait_s():
    return _env_float("KBOX_WORKER_PREALLOC_WAIT_S", 0.20,
                      low=0.0, high=5.0)


def _terminate_worker_handle(handle, *, force=True):
    """Stop the worker (SIGKILL its group with ``force``, else SIGTERM it first), close any
    adopted socket, and unlink its files. One still alive after its SIGKILL's wait is noted
    undead (reap_killed_worker)."""
    proc = getattr(handle, "proc", None)
    sock_path = getattr(handle, "sock_path", None)
    fits_file = getattr(handle, "fits_path", None)
    sock = getattr(handle, "sock", None)
    try:
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        if proc is not None and proc.poll() is None:
            if not force:
                proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=3.0)
            if proc.poll() is None:
                # under compute-sanitizer the daemon is a child: kill the group
                killed_at = time.monotonic()
                _kill_worker_group(proc)
                # 4 s in all, or 1 s after a SIGTERM's 3 s
                reap_killed_worker(proc, 4.0 if force else 1.0, killed_at)
    finally:
        if sock_path or fits_file:
            unlink_worker_files(sock_path, fits_file)


# One lock for every _LeftInGroup's poll, so that none reads a pidfd another poll closed. A poll is short (a pidfd
# read without waiting, or a few /proc reads), and the lock is free in a forked child, which may inherit the list of
# killed workers while another thread polled one of them.
_LEFT_POLL_LOCK = forksafe.fresh(threading.Lock())


class _LeftInGroup:
    """A process left in the process group of a tool that has exited (compute-sanitizer's worker, its child),
    which this server did not start: poll() and wait() as Popen's, for the list of killed workers that have not
    exited (_undead_workers). It is held by a pidfd, so that its id never names another process, and reaped through
    it where this server is its parent now (PID 1 in a container, or a subreaper); the poll that sees it exit closes
    the pidfd. Where no pidfd could be had (EMFILE, or a kernel or sandbox without pidfd_open) it is held by its id
    and its start time, and lives while a process with both is there and has a thread that has not exited
    (_warm_profile_guard._alive: a leader that called pthread_exit is a zombie while its other threads run); where
    /proc could not be listed, the whole group is held by its id (``whole_group``), and lives while any process is
    in it. Neither reads as gone while it cannot tell. Its exit status is not this server's to read, so it reads as
    -SIGKILL."""

    def __init__(self, pid: int, pidfd=None, start: str = "x", whole_group: bool = False):
        self.pid, self.returncode = pid, None
        self._pidfd, self._start, self._whole_group = pidfd, start, whole_group

    def _exited(self) -> bool:
        if self._pidfd is not None:
            if not fdwait.readable(self._pidfd, 0):     # a pidfd reads once its process exits
                return False
            with contextlib.suppress(OSError):          # not this server's child: its own parent reaps it
                os.waitid(os.P_PIDFD, self._pidfd, os.WEXITED | os.WNOHANG)
            return True
        if self._whole_group:
            try:
                pidreclaim.signal_group(self.pid, 0)    # signal 0 sends nothing: is any process in the group?
            except pidreclaim.SignalRefused:
                return False
            except ProcessLookupError:
                return True
            except OSError:
                return False                            # one is there (EPERM), or it cannot tell
            return False
        try:
            fields = _warm_profile_guard._fields(f"/proc/{self.pid}/stat")
        except OSError:
            return False                                # it cannot tell
        if fields is None:
            return True                                 # gone, and reaped
        # another start time (field 22, as pidreclaim.start_time reads it) is another process
        if self._start != "x" and len(fields) > 19 and fields[19].decode() != self._start:
            return True
        try:
            return not _warm_profile_guard._alive("/proc", str(self.pid), fields)
        except OSError:
            return False                                # its threads cannot be read (EMFILE): it cannot tell

    def poll(self):
        with _LEFT_POLL_LOCK:
            if self.returncode is None and self._exited():
                self.returncode = -signal.SIGKILL
                self._close_pidfd()
            return self.returncode

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(f"pid {self.pid}", timeout)
            time.sleep(0.01)
        return self.returncode

    def _close_pidfd(self) -> None:
        pidfd, self._pidfd = self._pidfd, None
        if pidfd is not None:
            os.close(pidfd)

    def __del__(self):
        try:
            self._close_pidfd()
        except Exception:  # noqa: BLE001, S110 - at interpreter shutdown os may be gone
            pass


def _processes_in_group(pgid: int) -> list:
    """Every process in the process group ``pgid`` but its leader, each held as a _LeftInGroup, as /proc lists them:
    by a pidfd, else by its id and start time where pidfd_open fails for a reason other than its exit, and the whole
    group by its id where /proc cannot be listed or a process's group cannot be read, so a failure never reads as
    nobody left: only ESRCH reads as a process gone. Only for a group whose leader has exited and is not reaped,
    which keeps the group's id from any other group; a process that exits or leaves the group on the way is left
    out."""
    try:
        names = os.listdir("/proc")
    except OSError:
        return [_LeftInGroup(pgid, whole_group=True)]
    found, unsure = [], False
    for name in names:
        if not name.isdigit() or int(name) == pgid:
            continue
        pid = int(name)
        try:
            if os.getpgid(pid) != pgid:
                continue
        except ProcessLookupError:              # it exited on the way
            continue
        except OSError:                         # its group cannot be read: the whole group is held below
            unsure = True
            continue
        start = pidreclaim.start_time(pid)
        try:
            pidfd = os.pidfd_open(pid)
        except ProcessLookupError:              # it exited on the way
            continue
        except OSError:                         # EMFILE, or no pidfd_open here: held by its id and start time
            pidfd = None
        # held now: asked again, its group says whether it is still the one
        try:
            member = os.getpgid(pid) == pgid
        except ProcessLookupError:
            member = False
        except OSError:                         # it cannot tell: held all the same, and the whole group below too
            member = unsure = True
        if member:
            found.append(_LeftInGroup(pid, pidfd, start))
        elif pidfd is not None:
            os.close(pidfd)
    if unsure:
        found.append(_LeftInGroup(pgid, whole_group=True))
    return found


def _stop_group_of_exited_tool(pgid: int) -> list:
    """SIGKILL what is left of the process group ``pgid`` of a tool that has exited and is not reaped, whose exit
    keeps the group's id from any other group -> each process that was left (_processes_in_group), for the caller to
    note as a killed worker that has not exited: compute-sanitizer's worker is its child, outlives a sanitizer that
    exits first, and may still hold its CUDA context."""
    left = _processes_in_group(pgid)
    with contextlib.suppress(OSError):          # SignalRefused, or nobody was left
        pidreclaim.signal_group(pgid, signal.SIGKILL)
    return left


def _stop_its_group_before_reaping(proc) -> None:
    """Make whatever reaps ``proc``, a tool started in a process group of its own (compute-sanitizer), first stop
    what is left of its group (_stop_group_of_exited_tool), while the tool's unreaped exit still keeps the group's id
    from any other group. Its poll and wait are wrapped on the object itself, so Popen's own communicate, terminate,
    kill and context exit, which reap through them, do it too, and its group kill (``proc._kbox_kill_group``, which
    _kill_worker_group calls) signals the group only while the tool is not reaped.

    The tool is reaped only right after waitid has seen it exit, under the wrapper's lock, and only once the
    processes left in its group are killed and noted: a poll that finds it alive returns None and reaps nothing, so
    a tool that exits meanwhile is still unreaped at the next poll. Those processes are noted as killed workers that
    have not exited (_undead_workers.note_survivor, whose alarm names one still alive a minute on) with the wrapper's
    lock let go, because the list's own poll may reach this tool: nothing takes the list's lock while holding this
    one. Once noted they are the list's alone, with their pidfds. Where waitid says the tool is not this process's
    child (a test's stand-in, or a parent whose children are reaped for it), its exit keeps no id, so nothing is
    signalled and Popen's poll only reads it. Popen's finalizer, which a handle dropped without a stop reaches, reaps
    without this, because it may run with any lock held.

    The wrappers refer to the object that holds them, a cycle that only a cyclic collection frees. So they come off
    the object once the tool is reaped, and Popen's own poll and wait serve it from then on: the object, and the
    pipes it holds, then go with its last reference, as a plain Popen's do, however late the collector runs."""
    poll, lock = proc.poll, threading.Lock()
    left, noted = None, False       # what its group held at the stop, and whether that is noted

    def exited_unreaped():
        """True once the tool has exited unreaped, False while it lives, None where it is not this process's child."""
        try:
            return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:
            return None

    def reaped(code):
        """``code``, the tool's exit status or None while it lives, with the wrappers taken off a reaped tool."""
        if code is not None:
            for name in ("poll", "wait", "_kbox_kill_group"):
                vars(proc).pop(name, None)
        return code

    def poll_after_its_group():
        nonlocal left, noted
        while True:
            with lock:
                if proc.returncode is not None:
                    return reaped(proc.returncode)
                exited = exited_unreaped()
                if exited is None or (exited and noted):
                    return reaped(poll())   # not this process's child, or its group stopped and noted: reap it
                if not exited or left is not None:
                    return None             # alive, or another poll is noting what its group held
                killed_at, left = time.monotonic(), _stop_group_of_exited_tool(proc.pid)
            try:
                for process in left:
                    note_survivor(process, killed_at)
            finally:
                with lock:
                    noted, left = True, ()  # the list holds what was left now, so this closure lets it go
            # round again, now to reap it: a call of itself would hold the object in one more cycle

    def wait_after_its_group(timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while poll_after_its_group() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(proc.args, timeout)
            time.sleep(0.01)
        return proc.returncode

    def kill_group():
        with lock:
            if proc.returncode is None and exited_unreaped() is not None:
                with contextlib.suppress(OSError):      # SignalRefused, or the group is gone
                    pidreclaim.signal_group(proc.pid, signal.SIGKILL)

    proc.poll, proc.wait, proc._kbox_kill_group = poll_after_its_group, wait_after_its_group, kill_group


def unlink_worker_files(sock_path: str | None = None, fits_file: str | None = None) -> None:
    """Remove a stopped worker's socket and, for an exec_side worker, its fits file. A worker under ncu or
    compute-sanitizer has its socket in its run folder (_new_run_folder), which goes too, with whatever the
    tool left there, once ncu's own logs are copied out of it (_keep_ncu_own_logs)."""
    paths = []
    if sock_path:
        _V21_SOCK_PATHS.discard(sock_path)
        paths.extend((sock_path, fits_path(sock_path)))
    if fits_file:
        paths.append(fits_file)
    for path in paths:
        with contextlib.suppress(OSError):
            os.unlink(path)
    run_folder = os.path.dirname(sock_path or "")
    if run_folder in _RUN_FOLDERS:
        ncu_logs = _RUN_FOLDERS.pop(run_folder, None)
        if ncu_logs is not None:
            _keep_ncu_own_logs(run_folder, *ncu_logs)
        shutil.rmtree(run_folder, ignore_errors=True)        # never through a link (avoids_symlink_attacks)


class _KeptNcuLogs(dict):
    """One NCU profile's copies of ncu's own logs, {the log's path in its run folder, which ncu's error names: its
    copy} (_keep_ncu_own_logs), and ``temp_too``: whether a launch of the profile had a run folder without the
    wrapper's mark, so that its ncu may have written its own logs in the temp folder, which ncu_capture then reads
    too. A plain dict, as a test hands ncu_capture, is a profile whose every launch was confined."""

    temp_too = False


def _keep_ncu_own_logs(run_folder: str, log_path: str, target: str) -> None:
    """Copy ncu's own logs (``nsight-compute-*.log``, which ncu writes in its TMPDIR) out of an NCU profile's run
    folder that is about to go, into ``target``, the temp folder an unconfined ncu would have written them in, and
    note each copy under the profile's profiler log ``log_path`` (_take_kept_ncu_logs). So the profile's verdict
    still quotes the log ncu's error names, and a clock lock the host refused (LockingClocksFailed) still gets its
    retry with unlocked clocks, from this profile's logs alone. At most the newest _KEPT_PER_RUN logs of a run
    folder are copied, each its last _KEPT_COPY_MAX bytes, a regular file opened without following a link or
    blocking (_copy_log_tail).

    The wrapper leaves its mark (_CONFINED_MARK) in the run folder once the outer layer holds, and only then did ncu
    write its own logs there alone. A run folder without it is of the "on" fallback, which started ncu with the
    server's own TMPDIR, of a start that failed first, or of a wrapper that could not make the mark: what logs it
    holds are copied all the same, and the profile's own logs are read in the temp folder too (temp_too), as for an
    ncu without the wrapper. A later launch of the profile (a respawn) keeps both, the copies so far and the flag. A
    kernel under the fallback that forges the mark or plants a log changes only its own profile's reading. The
    newest _KEPT_MAX profiles are kept, and the copies of one that drops out are removed."""
    try:
        confined = stat.S_ISREG(os.lstat(os.path.join(run_folder, _CONFINED_MARK)).st_mode)
    except OSError:
        confined = False
    try:
        logs = [e for e in os.scandir(run_folder) if e.is_file(follow_symlinks=False)
                and e.name.startswith("nsight-compute-") and e.name.endswith(".log")]
    except OSError:
        logs = []
    copies = {}
    for entry in sorted(logs, key=_mtime_ns)[-_KEPT_PER_RUN:]:
        copy = _copy_log_tail(entry.path, target, entry.name)
        if copy is not None:
            copies[entry.path] = copy
    with _KEPT_LOCK:
        kept = _KEPT_NCU_LOGS.pop(log_path, None)
        if kept is None:
            kept = _KeptNcuLogs()
        kept.update(copies)
        kept.temp_too = kept.temp_too or not confined
        _KEPT_NCU_LOGS[log_path] = kept                # the newest last
        dropped = []
        while len(_KEPT_NCU_LOGS) > _KEPT_MAX:
            dropped.append(_KEPT_NCU_LOGS.pop(next(iter(_KEPT_NCU_LOGS))))
    for old in dropped:
        _remove_kept_copies(old)


def _mtime_ns(entry) -> int:
    """A directory entry's modification time, 0 where it cannot be read."""
    try:
        return entry.stat(follow_symlinks=False).st_mtime_ns
    except OSError:
        return 0


def _copy_log_tail(src_path: str, target: str, name: str) -> "str | None":
    """Copy the last _KEPT_COPY_MAX bytes of the regular file ``src_path``, opened without following a link or
    blocking, into the folder ``target`` as ``kbox-kept-<12 hex>-<name>`` -> the copy's path, or None where it could
    not be copied. It is written through rsi_core.io's atomic_open, so a copy that fails leaves no file, and each
    copy's name is its own, which ncu's own logs' glob does not match (ncu_capture._ncu_own_logs). A copy is not
    flushed to disk, because it serves only this run's verdict."""
    from rsi_core.io import atomic_open
    copy = os.path.join(target, f"kbox-kept-{uuid.uuid4().hex[:12]}-{name}")
    try:
        src = os.open(src_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            st = os.fstat(src)
            if not stat.S_ISREG(st.st_mode):           # swapped for a FIFO or a device since the scan
                return None
            os.lseek(src, max(0, st.st_size - _KEPT_COPY_MAX), os.SEEK_SET)
            with atomic_open(copy, mode=0o600, overwrite=False, fsync=False) as out:
                left = _KEPT_COPY_MAX
                while left > 0:
                    data = os.read(src, min(left, 1 << 16))
                    if not data:
                        break
                    out.write(data)
                    left -= len(data)
        finally:
            os.close(src)
        return copy
    except OSError:
        return None


def _take_kept_ncu_logs(log_path) -> "_KeptNcuLogs | None":
    """The copies of ncu's own logs kept from the run folders of the profile whose profiler log is ``log_path``
    (_KeptNcuLogs), taken once, or None for a profile without a run folder, whose ncu wrote its own logs in the temp
    folder. The taker removes the copies once it has read them (_remove_kept_copies)."""
    with _KEPT_LOCK:
        return _KEPT_NCU_LOGS.pop(log_path, None)


def _remove_kept_copies(kept) -> None:
    """Remove the copies in ``kept`` (_take_kept_ncu_logs), once their profile has read them or dropped out."""
    for copy in (kept or {}).values():
        with contextlib.suppress(OSError):
            os.unlink(copy)


# A Unix socket's path must fit sockaddr_un.sun_path with its NUL: the worker refuses one of 108 bytes
# or more (kbox_worker_daemon.c, before its bind).
_SOCK_PATH_MAX = 107
_SOCK_IN_TMP_SAID: list = []     # (pid, why) for each reason a socket of this process went in /tmp


def _new_sock_path(as_root: bool = False) -> str:
    """A new worker's socket path, absolute, in this user's private directory (``kbox-sock-<euid>``,
    0700, checked at every spawn by rsi_core.private_tmp) in the process's lasting temp dir, the temp
    dir the worker's no-MPS directory follows. So a host that points TMPDIR at its own folder finds none
    of a worker's files in /tmp. The socket goes in /tmp as it did before, and the first such
    spawn of a process for each reason says why, when the worker runs as root (ncu under sudo: it chowns
    its socket by path, and in our own directory we could swap the socket for a link to a root file
    first), the directory is refused, another user could swap it or a directory above it
    (_why_others_could_swap), the path would not fit a Unix socket, or the folder's name is not UTF-8
    (the worker's stderr, decoded as UTF-8, would spell it otherwise, so _hide_sock_dirs could not find
    it). A note names no folder, since a remote caller may read the process's stderr.
    """
    from rsi_core.private_tmp import private_tmp_dir
    name = f"kbox_session_{os.getpid()}_{uuid.uuid4().hex[:12]}.sock"
    if as_root:
        why = "a worker run as root (ncu under sudo) chowns its socket by path"
    else:
        try:
            folder = os.path.realpath(private_tmp_dir("kbox-sock"))
            why = _why_others_could_swap(folder)
        except OSError as e:            # PrivateDirRefused: a planted or open directory, never used
            said = getattr(e, "reason", None) or e.strerror or type(e).__name__
            why = f"its private folder was refused ({said})"
        else:
            path = os.path.join(folder, name)
            if why is None and len(os.fsencode(path)) > _SOCK_PATH_MAX:
                why = f"its path would be over a Unix socket's {_SOCK_PATH_MAX} bytes"
            if why is None and os.fsencode(folder).decode("utf-8", "replace") != folder:
                why = "its folder's name is not UTF-8"
            if why is None:
                from .nvrtc import _SOCK_DIRS
                _SOCK_DIRS.add(folder)          # every scrubbed text shows it as <sock-dir>
                return path
    # each reason once (a note names no path, so its words are the reason), and a forked child again
    if (os.getpid(), why) not in _SOCK_IN_TMP_SAID:
        _SOCK_IN_TMP_SAID.append((os.getpid(), why))
        _say(f"a worker socket goes in /tmp: {why}")
    return os.path.join("/tmp", name)


def _why_others_could_swap(folder: str):
    """Why another user could swap ``folder`` or a directory above it for their own, and so receive the
    worker's session, or None. ``folder`` is the realpath of the folder rsi_core.private_tmp checked,
    and a user who can rename a directory on the way could have swapped in a link between that check
    and the realpath, so the real path is checked whole:

    - the folder must be a directory of ours alone (our own, and no group or other bit);
    - each directory above it must be a directory, read without following a link, and root's or ours,
      as /tmp is root's;
    - and none may be writable by others, its group included, without the sticky bit.
      rsi_core.private_tmp allows a group-writable parent of our own (a user-private group), which a
      shared group would open, so under a umask of 002 the socket keeps /tmp, as before.

    Once these hold, nobody but root and this user can rename anything on the path. The owner rule is
    the one rsi_core.private_tmp's private _check_ancestors applies to its own fallback folder; the write
    rule is stricter, since private_tmp allows a group-writable folder whose group is ours alone,
    so such a host keeps /tmp, as before this fix."""
    st = os.lstat(folder)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
        return "its private folder is not this user's alone"
    d = os.path.dirname(folder)
    while True:
        # never through a link: one swapped in for a folder above after the realpath, which os.stat
        # would follow to a folder of root's, is refused
        st = os.lstat(d)
        if not stat.S_ISDIR(st.st_mode):
            return "a folder above it is a link, which could be swapped"
        if st.st_uid not in (0, os.geteuid()):
            return "a folder above it belongs to another user"
        if st.st_mode & 0o022 and not st.st_mode & 0o1000:
            return "a folder above it is writable by others without the sticky bit, so they could rename it"
        if d == os.path.dirname(d):
            return None
        d = os.path.dirname(d)


def fits_path(sock_path: str) -> str:
    """An exec_side worker's cluster fits file, beside its socket: the parent makes it before the
    spawn and empties it at each run item's start, and the worker appends a line per cluster shape
    a RUN or a START_TIMING window launched (worker_launch_attrs.c exec_fits_flush)."""
    return f"{sock_path}.fits"


def _new_fits_path() -> str:
    """Path for an inherited-socketpair exec_side worker's fits file (private temp dir or /tmp)."""
    from rsi_core.private_tmp import private_tmp_dir
    from .nvrtc import _SOCK_DIRS
    name = f"kbox_session_{os.getpid()}_{uuid.uuid4().hex[:12]}.fits"
    try:
        folder = os.path.realpath(private_tmp_dir("kbox-sock"))
        candidate = os.path.join(folder, name)
        if _why_others_could_swap(folder) is None and len(os.fsencode(candidate)) < 4000:
            _SOCK_DIRS.add(folder)
            return candidate
    except OSError:
        pass
    return os.path.join("/tmp", name)


def _make_fits_file_path(path: str) -> None:
    """Create an empty fits file at ``path``, mode 0600, never through a link."""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
    except OSError as exc:
        raise _sock_dir_error(exc, path) from None


def _make_fits_file(sock_path: str) -> None:
    """The exec_side worker's empty fits file, mode 0600, never through a link."""
    _make_fits_file_path(fits_path(sock_path))


def _sock_dir_error(exc: OSError, path: str) -> OSError:
    """``exc`` about a worker file at ``path``, naming its folder as <sock-dir>: _run_launch returns an
    OSError's text unscrubbed."""
    from .nvrtc import _hide_sock_dirs
    return OSError(exc.errno, exc.strerror, _hide_sock_dirs(path))


# A worker under ncu or compute-sanitizer starts through the worker binary's exec wrapper,
# `kbox_worker_daemon --confine-exec RUN_FOLDER ... -- TOOL...` (confine.c kbox_confine_exec), which applies
# the outer layer of its rule set before the tool starts, unless the word is off. Each such worker gets a
# private run folder, which is the tool's TMPDIR, HOME and working folder once the layer holds, and which holds
# the worker's socket.
# The run folders this process made, each removed with its worker's socket: for an NCU profile's, (the profile's
# profiler log, the temp folder an unconfined ncu would write its own logs in), for _keep_ncu_own_logs; None for
# compute-sanitizer's.
_RUN_FOLDERS: dict = {}
# ncu's own logs kept from NCU profiles' run folders: the profiler log -> _KeptNcuLogs (_keep_ncu_own_logs).
# ncu_capture takes its profile's own (_take_kept_ncu_logs), so its verdict and its clock-lock retry read no other
# profile's log, and removes the copies once it has read them; the newest _KEPT_MAX profiles are kept for a caller
# that never takes them, and the copies of one that drops out are removed. A forked child starts with none, its lock
# free, as ncu_capture's failed report dirs do.
_KEPT_NCU_LOGS: dict = forksafe.fresh({})
_KEPT_MAX = 64
_KEPT_LOCK = forksafe.fresh(threading.Lock())
# The most of one of ncu's own logs a copy keeps, its last MiB (ncu_capture reads only its last 64 KiB), and the
# most logs copied from one run folder, its newest
_KEPT_COPY_MAX = 1 << 20
_KEPT_PER_RUN = 16
# The empty file the exec wrapper leaves in its run folder once the outer layer holds (confine.c CONFINED_MARK)
_CONFINED_MARK = ".kbox-confined"
# What a tool under the outer layer needs set, which the wrapper sets only once the layer holds (its --env): ncu
# deploys no section files into its home folder (the run folder), and neither tool falls back to TCP between its
# front end and its worker, which the rule set refuses. A tool the wrapper starts without the layer gets none.
_CONFINED_TOOL_ENV = {
    "NV_COMPUTE_PROFILER_DISABLE_STOCK_FILE_DEPLOYMENT": "1",
    "NV_COMPUTE_PROFILER_LOCAL_CONNECTION_OVERRIDE": "uds",
    "NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE": "uds",
}
# What a refusal adds for a worker binary from before the wrapper, a release swap's other half (_worker_marks)
_NO_WRAPPER_SAID = "its worker binary predates the exec wrapper (it has no --confine-exec)"


def _new_run_folder(ncu_logs=None) -> str:
    """A new run folder for a worker under a tool (mode 0700, a name nobody can guess), made where a plain
    worker's socket would go (_new_sock_path), so that its socket ``w.sock`` there gets the same checks.
    ``ncu_logs`` is an NCU profile's (profiler log, temp folder), for _keep_ncu_own_logs."""
    folder = tempfile.mkdtemp(prefix="kbox-wrap-", dir=os.path.dirname(_new_sock_path()))
    _RUN_FOLDERS[folder] = ncu_logs
    return folder


def _ncu_temp_dir(env: dict) -> str:
    """The temp folder of an ncu started without the wrapper in the worker environment ``env``, where it keeps its
    lock folder and its own logs, by its real path: TMPDIR where it names an absolute folder that exists, else /tmp.
    ncu reads TMP, TEMP and TEMPDIR after TMPDIR (Nsight Compute Profiling Guide 2.6.1, as _warm_profile_guard
    notes), but a worker's environment holds none of them (_isolated_env.build_child_env passes TMPDIR alone), so an
    ncu under a worker sees TMPDIR alone too. What ncu does with a TMPDIR that names a missing folder is not
    documented; this takes /tmp, as Python's tempfile passes over a folder it cannot use."""
    tmpdir = env.get("TMPDIR", "")
    return os.path.realpath(tmpdir if os.path.isabs(tmpdir) and os.path.isdir(tmpdir) else "/tmp")


def _ncu_lock_dir(run_folder: str) -> str:
    """Make this profile's private ``nvidia/nsight_compute`` in the run folder, a confined ncu's TMPDIR.
    The tool and its worker can both take locks there until the run folder goes. Open each level without
    following a link. If a folder is missing, the wrapper names it and follows the server's confinement
    setting (confine.c add_lock_folder). An unconfined ncu keeps its own TMPDIR."""
    with contextlib.suppress(OSError):
        fd = os.open(run_folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            for name in ("nvidia", "nsight_compute"):
                os.mkdir(name, 0o700, dir_fd=fd)
                below = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
                os.close(fd)
                fd = below
                os.fchmod(fd, 0o700)
        finally:
            os.close(fd)
    return os.path.join(run_folder, "nvidia", "nsight_compute")


def _in_working_folder(path):
    """``path`` as the server's working folder names it: a relative path joined to that folder, by a join that never
    shortens the text, so the kernel follows any link on the way as it would from there (``current/../x`` is what
    lies beside ``current``'s target); an absolute path as it is, without asking for the working folder, which may
    have been removed. A tool under the exec wrapper starts in its run folder, so a path it gets must not be
    relative."""
    return path if os.path.isabs(path) else os.path.join(os.getcwd(), path)


def _tool_path(tool_bin: "str | os.PathLike", env=None) -> str:
    """The absolute path of the tool ``tool_bin`` names, the one its start would run without the wrapper: a bare
    name along PATH (the worker environment ``env``'s, else this process's), and a relative path, or a bare name
    that a relative PATH entry finds, as the server's working folder names it (_in_working_folder). The tool's own
    name is kept, so a launcher that picks its target from $0 picks the same one. The wrapper starts the tool in its
    run folder, where neither a relative path nor a relative PATH entry finds it. A bare name nothing finds stays as
    it is, so the start fails as it did. ``tool_bin`` may be any path-like value, such as the ``pathlib.Path`` a
    direct caller names a sanitizer's binary by, which the start without the wrapper took as Popen takes it.
    ncu_capture asks ncu's version of the same path."""
    tool_bin = os.fspath(tool_bin)
    if os.sep in tool_bin:
        return _in_working_folder(tool_bin)
    found = shutil.which(tool_bin, path=os.pathsep.join(os.get_exec_path(env)))
    return _in_working_folder(found) if found else tool_bin


def _install_folder(tool_path: str) -> str:
    """The folder a tool is installed in, by the real path of its binary: the folder above a ``bin`` folder
    other than /bin, because a toolkit's bin/ncu runs the newest Nsight Compute beside it, else the binary's
    own folder."""
    folder = os.path.dirname(os.path.realpath(tool_path))
    above = os.path.dirname(folder)
    return above if os.path.basename(folder) == "bin" and above != "/" else folder


# Where a .deb or .rpm install puts Nsight Compute. A toolkit's bin/ncu is a shell launcher that runs the newest
# version it finds in the toolkit or beneath this folder, and where it finds none, as under the outer layer without
# this folder, says "nsight-compute directory is not found" and exits (the reported case; KernelScope's
# tool_roots.NSIGHT_COMPUTE_PACKAGE_ROOT is the same folder).
NSIGHT_COMPUTE_PACKAGE_ROOT = "/opt/nvidia/nsight-compute"


def _confine_exec_prefix(daemon_bin, run_folder, tool_path, write_folders=(), lock_folder=None,
                         exec_folders=()) -> list:
    """The exec wrapper's part of a wrapped worker's command, before the tool's: the worker binary in its
    --confine-exec mode with the run folder, the tool's install folder and any further folders it runs code
    from, the folders the tool writes its report or log into, ncu's lock folder, and the settings only a tool
    under the outer layer gets."""
    cmd = [daemon_bin, "--confine-exec", run_folder, "--exec-dir", _install_folder(tool_path)]
    for folder in exec_folders:
        cmd += ["--exec-dir", folder]
    for folder in write_folders:
        cmd += ["--write-dir", folder]
    if lock_folder:
        cmd += ["--lock-dir", lock_folder]
    for name, value in _CONFINED_TOOL_ENV.items():
        cmd += ["--env", f"{name}={value}"]
    return cmd + ["--"]


def _arena_mib_env(name, default_mib):
    return _env_int(name, default_mib, low=0, low_mode="clamp") * 1024 * 1024


def _pack_worker_setup_layout(input_arena_size, output_arena_size,
                              input_offsets=(), input_sizes=(),
                              output_offsets=(), output_sizes=(), *,
                              side_arena_sizes=(0, 0, 0, 0)):
    sides = [int(v) for v in side_arena_sizes]
    if len(sides) != _SIDE_ARENA_COUNT:
        raise ValueError(f"side_arena_sizes must have {_SIDE_ARENA_COUNT} entries, got {len(sides)}")

    def _pad(values):
        out = [int(v) for v in values]
        if len(out) > _MAX_BUFS:
            raise ValueError(f"worker layout has {len(out)} buffers > {_MAX_BUFS}")
        return out + [0] * (_MAX_BUFS - len(out))

    return struct.pack(
        _WORKER_SETUP_LAYOUT_FMT,
        int(input_arena_size),
        int(output_arena_size),
        *sides,
        *_pad(input_offsets),
        *_pad(input_sizes),
        *_pad(output_offsets),
        *_pad(output_sizes),
    )


def _zero_arenas(arenas):
    """Device pages may hold a previous payload's bytes; a failed memset refuses. Each arena triple
    (``handle``, ``size``, ptr) is cleared over its whole mapping, ``size``."""
    from cuda.bindings import driver as cu
    from . import vmm
    for _handle, size, ptr in arenas:
        vmm._check(cu.cuMemsetD8(ptr, 0, int(size)), "cuMemsetD8")
    # a memset still queued when the worker maps it would overwrite kernel output
    vmm.wait_null_stream()


def _zero_before_free(arenas, placed=()):
    """Zero arenas whose context has drained, just before they are unmapped, so the device memory
    they give back holds nothing of the runs that used them until the driver hands it out again;
    allocation zeroes them too (``_zero_arenas``). A placed buffer (``placed``, (buffer, ptr)
    pairs) is zeroed the same way over its whole chunk-rounded size. -> None, or why the zeroing
    failed, and the caller then leaks them rather than free them unzeroed.

    What this cannot reach: the worker's loaded module code and constant banks, its local memory
    and device heap (the driver frees those with the worker's context), and the torch caching
    allocator's blocks in this process, which held a run's CUDA input tensors before their copy
    into the arena.

    With several GPUs, the arenas are device 0's: the worker's replicas on the other GPUs are its
    own allocations, which it zeroes before it releases them."""
    try:
        _zero_arenas(list(arenas) + [(None, arena.size, ptr) for arena, ptr in placed])
    except Exception as exc:                    # noqa: BLE001
        return f"zeroing the arenas before their free failed ({type(exc).__name__}: {exc})"
    return None


def _zero_new_placed(buf):
    """Zero a placed buffer just made, over its whole chunk-rounded size, in this thread's
    context, as at its free (``_zero_before_free``), because cuMemCreate promises no zeroed pages.
    -> None, or why it could not; then no run gets the buffer and it is released unused."""
    from . import vmm
    try:
        vmm.ensure_context()
    except Exception as exc:                    # noqa: BLE001
        why = f"no CUDA context to zero it in ({type(exc).__name__}: {exc})"
    else:
        why = _zero_before_free((), [(buf, buf.ptr)])
    if why is None:
        return None
    _give_back_placed(buf)
    return (f"the placed buffer {buf.name!r} could not be zeroed before its first use, so no "
            f"run gets it: {why}")


def drain_arena_pool() -> int:
    """Drain the parent-owned VMM handle pool, binding each slab's allocation context."""
    def _unmap_in_ctx(ctx, arenas):
        with _bound(ctx) as ok:
            if ok or ctx is None:
                _unmap_arenas(arenas)
    return _arena_pool.drain(unmap_in_ctx=_unmap_in_ctx)


def _allocate_arena_slots(slots_and_sizes, *, want_sides: bool):
    """Allocate or reuse VMM arenas for explicit ``(slot, size)`` pairs."""
    from cuda.bindings import driver as cu
    from . import vmm

    device = vmm.ensure_context()   # this thread may have nothing current
    dev_gran = vmm.get_granularity(device)
    ctx = _current_ctx()
    ctx_key = _ctx_key(ctx) if ctx is not None else None

    names = None
    side_gran = dev_gran
    has_side_alloc = want_sides and any(slot >= 2 and int(sz) > 0 for slot, sz in slots_and_sizes)
    if has_side_alloc:
        _api, names, _count = locality.domains(cu, vmm, device)
        side_gran = max(dev_gran, locality._granularity(
            cu, vmm, locality._prop(cu, names, device, 0, shareable=True)))

    rounded = []
    for slot, raw_sz in slots_and_sizes:
        gran = dev_gran if slot < 2 else side_gran
        if slot < 2:
            rounded.append((slot, vmm.round_up(max(1, int(raw_sz)), gran), gran))
        else:
            sz = vmm.round_up(int(raw_sz), gran) if int(raw_sz) > 0 else 0
            rounded.append((slot, sz, gran))

    arenas = []
    domains = []
    newly_created = []
    from_pool = []
    try:
        for slot, size, gran in rounded:
            domain = _arena_slot_domain(slot)
            if size <= 0:
                arenas.append(None)
                domains.append(None)
                continue
            pooled = _arena_pool.acquire(ctx_key, int(device), domain, size) if ctx is not None else None
            if pooled is not None:
                handle, actual_size, ptr, read_back_dom = pooled
                from_pool.append((handle, actual_size, ptr, domain, read_back_dom))
                _note_origin([ptr])
                arenas.append((handle, actual_size, ptr))
                domains.append(read_back_dom)
                continue

            prop = (vmm._alloc_prop(device) if domain is None
                    else locality._prop(cu, names, device, domain, shareable=True))
            err, handle = cu.cuMemCreate(size, prop, 0)
            if int(err) == 2 and drain_arena_pool() > 0:
                err, handle = cu.cuMemCreate(size, prop, 0)
            vmm._check(err, f"cuMemCreate(slot {slot})")
            try:
                ptr = vmm._map_handle(device, handle, size, gran)
            except BaseException:
                with contextlib.suppress(Exception):
                    cu.cuMemRelease(handle)
                raise
            read_back_dom = None
            if domain is not None:
                perr, got = locality.pointer_domain(ptr, names[2])
                if perr or got != domain:
                    with contextlib.suppress(Exception):
                        cu.cuMemUnmap(ptr, size)
                        cu.cuMemAddressFree(ptr, size)
                        cu.cuMemRelease(handle)
                    raise locality.LocalityUnavailable(
                        f"side arena slot {slot} asked for locality domain {domain} reports "
                        f"{'CUDA error ' + str(perr) if perr else got}, so placement would not hold")
                read_back_dom = int(got)
            _arena_pool.register_arena(
                ptr, device=int(device), domain=domain, ctx=ctx,
                ctx_key=ctx_key, read_back_domain=read_back_dom)
            _note_origin([ptr])
            triple = (handle, size, ptr)
            newly_created.append(triple)
            arenas.append(triple)
            domains.append(read_back_dom)
        if newly_created:
            _zero_arenas(newly_created)
    except Exception:
        evicted_pool = []
        for handle, actual_size, ptr, domain, read_back_dom in from_pool:
            ret = _arena_pool.put_clean(
                handle, actual_size, ptr, device=int(device), domain=domain,
                ctx=ctx, ctx_key=ctx_key, read_back_domain=read_back_dom)
            if not ret or all(r[2] != ptr for r in ret):
                _forget_origin([ptr])
            evicted_pool.extend(ret)
        # No run has used them, so there is nothing to zero: a zeroing that failed here must not
        # make the free try again and leak them.
        _free_arenas(newly_created + evicted_pool, zero=False)
        raise
    return arenas, domains


def _allocate_parent_arenas(input_arena_size, output_arena_size, side_arena_sizes=(0, 0, 0, 0)):
    """Allocate or reuse VMM arenas for slots 0..1 (and optional 2..5 side arenas).

    Returns ``(arenas, domains)`` where ``arenas`` is 2 entries when all side sizes are zero
    and 6 entries otherwise (``None`` for unallocated zero-size slots).
    """
    side_req = [int(s) for s in side_arena_sizes]
    if len(side_req) != _SIDE_ARENA_COUNT:
        raise ValueError(f"side_arena_sizes must have {_SIDE_ARENA_COUNT} entries, got {len(side_req)}")
    want_sides = any(side_req)
    pairs = [(0, input_arena_size), (1, output_arena_size)]
    if want_sides:
        pairs.extend((2 + k, side_req[k]) for k in range(_SIDE_ARENA_COUNT))
    arenas, domains = _allocate_arena_slots(pairs, want_sides=want_sides)
    while len(domains) < _ARENA_COUNT:
        domains.append(None)
    return arenas, tuple(domains)


def _allocate_parent_side_slots(side_arena_sizes):
    """Allocate or reuse only requested non-zero side arena slots (2..5)."""
    side_req = [int(s) for s in side_arena_sizes]
    if len(side_req) != _SIDE_ARENA_COUNT:
        raise ValueError(f"side_arena_sizes must have {_SIDE_ARENA_COUNT} entries, got {len(side_req)}")
    if not any(side_req):
        return [None] * _SIDE_ARENA_COUNT, (None,) * _SIDE_ARENA_COUNT
    arenas, domains = _allocate_arena_slots(
        [(2 + k, side_req[k]) for k in range(_SIDE_ARENA_COUNT)], want_sides=True)
    return arenas, tuple(domains)


def _allocate_parent_arena_pair(input_arena_size, output_arena_size):
    arenas, _domains = _allocate_parent_arenas(input_arena_size, output_arena_size)
    return arenas


def _export_arena_fds(arenas):
    from cuda.bindings import driver as cu
    from . import vmm

    fds = []
    try:
        for entry in arenas:
            if entry is None:
                continue
            handle, _size, _ptr = entry
            err, fd = cu.cuMemExportToShareableHandle(
                handle, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)
            vmm._check(err, "cuMemExportToShareableHandle")
            fds.append(int(fd))
    except BaseException:
        _close_fds_safe(fds)        # the fds exported before the failure are ours to close
        raise
    return fds


_CONNECT_RETRY_S = 0.02
# How long a failed connect waits for a worker's refusal: one that refused its confinement writes its line, closes
# its listening socket, and exits with CONFINE_REFUSED_EXIT a moment later
_REFUSED_EXIT_WAIT_S = 0.5


def _open_profiler_log(path):
    """The profiler's log at ``path``, opened to append, unbuffered, as ``open(path, "ab", buffering=0)`` opens it,
    but without waiting for a reader: a caller may name a named pipe as the log, and where nothing reads it, an open
    that waits would hold the start for good. Such a pipe fails the start at once, with worker_spawn_failed, not
    retryable, as a log the server cannot open does, and words that name it. Once open, the descriptor waits again
    as before, so ncu and the worker write into a pipe that is read, or a file, as they did."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NONBLOCK | os.O_CLOEXEC, 0o666)
    except OSError as exc:
        try:
            # ENXIO is also a UNIX socket's, or a device file's without its device
            pipe = exc.errno == errno.ENXIO and stat.S_ISFIFO(os.stat(path).st_mode)
        except OSError:
            pipe = False
        if not pipe:
            raise
        raise _start_error(f"its profiler log {path} is a named pipe with no reader", "worker_spawn_failed",
                           False) from exc
    try:
        os.set_blocking(fd, True)
        return open(fd, "ab", buffering=0)
    except BaseException:
        os.close(fd)
        raise


def _profiler_log_tail(path, start):
    """One start's part of the profiler's log at ``path``, from ``start`` where its lines begin, of which the last
    64 KiB, or None where the log cannot be read or is not a regular file. A caller may name a named pipe or a
    device as the log: it is opened without waiting for a writer and then not read, because a read could wait for
    ever, or take what the caller's own reader of it waits for."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        os.lseek(fd, max(start, st.st_size - 65536), os.SEEK_SET)
        with open(fd, "rb", closefd=False) as f:
            return f.read()
    except OSError:
        return None
    finally:
        os.close(fd)


def _confinement_refused(proc, wait_s=0.0):
    """The start error of a socket-path worker that refused its confinement, for a connect to it that
    failed, else None. Its socket file appears before it confines itself, and stays once its rule set holds
    it, so the spawner hands the worker out and only the connect finds it gone. ``proc``'s exit status
    CONFINE_REFUSED_EXIT decides, or the worker's refusal line (CONFINE_REFUSED_SAID) on the stderr pipe the
    spawner holds, which a kernel's printf never reaches, because that goes to stdout. The driver's message for a
    failed device-side assert does reach that pipe, and its words are the kernel module's, so a kernel can still
    spell the line there for its own run. For a worker under a tool, ``proc`` is the tool, whose exit status is
    the worker's only where the tool passes it on. The line, or that exit, is waited for up to ``wait_s`` seconds
    while ``proc`` lives. A worker under ncu has no such pipe: its stderr goes to the profiler's log with its
    stdout, where a kernel's printf could write the same line, and which its caller may name as a named pipe,
    whose open would wait for a writer for ever; so that log is never read here, and the exit status alone tells
    (profiler_lock's supervisor exits with its tool's). Either gives the refusal an inherited socket pair's start
    gives (_start_failure_error), with the worker's own line where the pipe holds it."""
    if proc is None:
        return None
    stream = getattr(proc, "stderr", None)
    piped = []

    def refusal_line():
        if stream is None:
            return ""
        piped.append(_stderr_so_far(stream))
        lines = b"".join(piped).decode("utf-8", errors="replace").splitlines()
        return next((ln for ln in lines if CONFINE_REFUSED_SAID in ln), "")

    deadline = time.monotonic() + wait_s
    line = refusal_line()
    while not line and proc.poll() is None and time.monotonic() < deadline:
        time.sleep(_CONNECT_RETRY_S)
        line = refusal_line()
    if not line and proc.poll() is not None:
        line = refusal_line()               # what it wrote just before it exited
    if not line and proc.poll() != CONFINE_REFUSED_EXIT:
        return None
    from .nvrtc import _scrub_paths_in_text
    return _confine_refusal(_scrub_paths_in_text(line))


def _verify_peer_cred(sock, sock_path):
    """Refuse a Unix worker socket whose peer uid is neither ours nor root."""
    if not hasattr(socket, "SO_PEERCRED"):
        return
    raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("i2I"))
    _pid, peer_uid, _peer_gid = struct.unpack("i2I", raw)
    euid = os.geteuid()
    if peer_uid not in (euid, 0):
        raise _start_error(
            f"worker socket {sock_path} is owned by uid {peer_uid}, expected uid {euid} or 0",
            "worker_connect_failed",
        )


def _connect_worker(sock_path, timeout, proc=None):
    """Connect and handshake, retrying refusals until the start deadline or the
    worker's exit. Failures are WorkerStartError, except a version mismatch from a
    worker that did not refuse its confinement (_confinement_refused)."""
    start_s = _worker_connect_timeout_s()
    deadline = time.monotonic() + start_s
    sock = None
    try:
        while True:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            try:
                sock.connect(sock_path)
                break
            except (ConnectionRefusedError, FileNotFoundError) as exc:
                sock.close()
                sock = None
                exited = proc is not None and proc.poll() is not None
                if exited or time.monotonic() >= deadline:
                    since = " (it exited)" if exited else f" for {start_s:g} s"
                    raise _confinement_refused(proc) or _start_error(
                        f"its socket refused the connection{since} ({type(exc).__name__})",
                        "worker_connect_failed") from exc
                time.sleep(_CONNECT_RETRY_S)
        _verify_peer_cred(sock, sock_path)
        _handshake(sock)
        return sock
    except BaseException as exc:
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        # a worker that refused its confinement while the connect or the handshake ran resets or ends it
        if isinstance(exc, Exception) and not isinstance(exc, (socket.timeout, WorkerStartError)):
            refused = _confinement_refused(proc, _REFUSED_EXIT_WAIT_S)
            if refused is not None:
                raise refused from exc
        if not isinstance(exc, OSError):
            raise
        if isinstance(exc, socket.timeout):
            code, why = ("worker_handshake_timeout",
                         f"it did not answer the version handshake within {timeout:g} s")
        else:
            code, why = ("worker_connect_failed",
                         f"the connection to it failed before any request ({type(exc).__name__}: {exc})")
        raise _start_error(why, code) from exc


def _send_arena_request_on_sock(sock, request_type, extra_data, fds,
                                chunk_size, *, n=0, timeout_s=None, proc=None):
    """Send an arena payload and fds on an open ``sock`` and require status 0; closes sent fds.
    ``proc`` is the worker's process, whose stderr names a GPU it refuses (_arena_setup_error)."""
    try:
        cfg = _pack_worker_cfg(request_type, n=n, chunk_size=chunk_size)
        if timeout_s is not None:
            sock.settimeout(timeout_s)
        _ipc_send_all(sock, cfg)
        for data in extra_data:
            _ipc_send_all(sock, data)
        from ._worker_proto import _WORKER_CAP_BATCH_SCM_RIGHTS, worker_caps
        batch_cap = bool(worker_caps(sock) & _WORKER_CAP_BATCH_SCM_RIGHTS)
        _ipc_send_and_close_fds(sock, fds, batch_cap=batch_cap,
                                send_fd_fn=_ipc_send_fd, send_fds_fn=_ipc_send_fds)
        status, _elapsed_ms = struct.unpack('<If', _ipc_recv_all(sock, 8))
        if status != 0:
            raise _arena_setup_error(status, proc)
    finally:
        _close_fds_safe(fds)


def _send_arena_request_once(sock_path, request_type, extra_data, fds,
                             chunk_size, *, n=0, timeout_s=None, proc=None):
    """Connect, handshake, send the arena payload and fds, require status 0; every fd gets closed.
    ``n`` is ARENA_SETUP's device count (0 and 1 both mean one device), ``timeout_s`` the budget
    for the request and its reply, and ``proc`` the worker's process (_arena_setup_error)."""
    try:
        sock = _connect_worker(sock_path, _worker_connect_timeout_s(), proc)
    except BaseException:
        _close_fds_safe(fds)
        raise
    try:
        _send_arena_request_on_sock(sock, request_type, extra_data, fds, chunk_size,
                                    n=n, timeout_s=timeout_s, proc=proc)
    finally:
        with contextlib.suppress(OSError):
            sock.close()


# Each other device's context took 0.22 to 0.79 s in ARENA_SETUP on 2xB200 (gpu-snap2),
# made one after another, so an 8-GPU worker could pass the one-GPU reply budget while healthy.
_PRELOAD_S_PER_OTHER_DEVICE = 2.0


def _preload_reply_budget_s(gpu_count):
    return _worker_connect_timeout_s() + _PRELOAD_S_PER_OTHER_DEVICE * (gpu_count - 1)


def _preload_worker_arenas(sock_path, input_arena_size, output_arena_size,
                           *, gpu_count=1, side_arena_sizes=None, sock=None, proc=None):
    """Give a never-used worker its arenas before any payload. With ``gpu_count`` above 1 the
    worker makes its other devices' contexts and maps a replica of each arena on every device,
    as a session's own ARENA_SETUP does (dev.py), so the arenas are plain VMM sent by fd. ``proc``
    is the worker's process, whose stderr names a further GPU it refuses (_arena_setup_error)."""
    gpu_count = int(gpu_count)
    want_sides = bool(side_arena_sizes) and any(int(s) > 0 for s in side_arena_sizes)
    if want_sides:
        from . import vmm
        try:
            vmm.ensure_context()
            sides_ok = locality.available() is None
        except Exception:                       # noqa: BLE001
            sides_ok = False
        if not sides_ok:
            want_sides = False

    if want_sides:
        arenas, arena_domains = _allocate_parent_arenas(
            input_arena_size, output_arena_size, side_arena_sizes=side_arena_sizes)
        actual_in = arenas[0][1]
        actual_out = arenas[1][1]
        actual_sides = tuple(arenas[2 + k][1] if arenas[2 + k] is not None else 0 for k in range(_SIDE_ARENA_COUNT))
    else:
        arenas = _allocate_parent_arena_pair(input_arena_size, output_arena_size)
        arena_domains = (None,) * _ARENA_COUNT
        actual_in = arenas[0][1]
        actual_out = arenas[1][1]
        actual_sides = (0,) * _SIDE_ARENA_COUNT

    layout = _pack_worker_setup_layout(actual_in, actual_out, side_arena_sizes=actual_sides)
    chunk_size = max(actual_in, actual_out, *actual_sides)
    try:
        req_args = (_WORKER_REQ_ARENA_SETUP, [layout], _export_arena_fds(arenas), chunk_size)
        req_kw = {"n": gpu_count if gpu_count > 1 else 0,
                  "timeout_s": _preload_reply_budget_s(gpu_count), "proc": proc}
        if sock is not None:
            _send_arena_request_on_sock(sock, *req_args, **req_kw)
        else:
            _send_arena_request_once(sock_path, *req_args, **req_kw)
    except BaseException as exc:
        exc._kbox_arenas = [a for a in arenas if a is not None]
        raise
    # a session takes these mapped arenas only for its own device count (_session_worker)
    return {
        "arenas": arenas,
        "input_arena_size": actual_in,
        "output_arena_size": actual_out,
        "side_arena_sizes": actual_sides,
        "arena_domains": arena_domains,
        "gpu_count": gpu_count,
    }


def _close_fds_safe(fds):
    for fd in list(fds):
        with contextlib.suppress(OSError):
            os.close(fd)


# Teardown is bounded: undrained work or a live worker keeps memory mapped as a
# leak record, reclaimed by a later successful drain once that worker is dead.
_ARENA_DRAIN_TIMEOUT_S = 60.0


_WORKER_KILL_WAIT_S = 10.0


_LEAKED: list = []


_LEAK_LOCK = threading.Lock()


# a drain reclaims only records numbered before it began
_LEAK_SEQ = [0]


# each pointer's allocation context: reapers may run with another one current
_ARENA_ORIGIN: dict = {}


def _ctx_key(ctx):
    try:
        return int(ctx)
    except Exception:                           # noqa: BLE001 (fakes)
        return ctx


def _current_ctx():
    try:
        from cuda.bindings import driver as cu
        from . import vmm
        vmm.ensure_context()
        err, ctx = cu.cuCtxGetCurrent()
        return ctx if int(err) == 0 else None
    except Exception:                           # noqa: BLE001
        return None


def _note_origin(ptrs):
    ctx = _current_ctx()
    if ctx is not None:
        for ptr in ptrs:
            if ptr:
                _ARENA_ORIGIN[int(ptr)] = ctx


def _origin_of(ptrs):
    for ptr in ptrs:
        ctx = _ARENA_ORIGIN.get(int(ptr)) if ptr else None
        if ctx is not None:
            return ctx
    return None


def _forget_origin(ptrs):
    for ptr in ptrs:
        if ptr:
            _ARENA_ORIGIN.pop(int(ptr), None)


def _origin_ctx(ptrs):
    return _origin_of(ptrs) or _current_ctx()


@contextlib.contextmanager
def _bound(ctx):
    """Push ``ctx`` for the block -> whether it was pushed. Unmaps must run in
    the allocating context, not whatever a reaper thread has current."""
    from cuda.bindings import driver as cu
    pushed = False
    with contextlib.suppress(Exception):        # a failed push leaves pushed False
        if ctx is not None:
            res = cu.cuCtxPushCurrent(ctx)
            pushed = int(res[0] if isinstance(res, tuple) else res) == 0
    try:
        yield pushed
    finally:
        if pushed:
            with contextlib.suppress(Exception):
                cu.cuCtxPopCurrent()


def _drain_parent_context(ctx=None):
    """Bounded sync of the allocation context -> (refusal or None, context,
    leak number before the sync)."""
    with _LEAK_LOCK:
        seq = _LEAK_SEQ[0]
    try:
        from cuda.bindings import driver as cu
        from . import vmm
        if ctx is None:
            vmm.ensure_context()
            err, ctx = cu.cuCtxGetCurrent()
            vmm._check(err, "cuCtxGetCurrent")
    except Exception as exc:                    # noqa: BLE001
        return (f"no CUDA context to drain ({type(exc).__name__}: {exc})",
                None, seq)
    box = {}

    def drain():
        try:
            vmm._check(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            vmm._check(cu.cuCtxSynchronize(), "cuCtxSynchronize")
            box["ok"] = True
        except BaseException as exc:            # noqa: BLE001
            box["error"] = f"{type(exc).__name__}: {exc}"

    try:
        thread = threading.Thread(target=drain, name="kbox-arena-drain",
                                  daemon=True)
        thread.start()
    except Exception as exc:                    # noqa: BLE001 (shutdown)
        return (f"could not start the drain ({type(exc).__name__}: {exc})",
                ctx, seq)
    thread.join(_ARENA_DRAIN_TIMEOUT_S)
    if thread.is_alive():
        return (f"cuCtxSynchronize did not return within "
                f"{_ARENA_DRAIN_TIMEOUT_S:g} s"), ctx, seq
    if not box.get("ok"):
        return (f"the context did not drain "
                f"({box.get('error', 'no result')})"), ctx, seq
    return None, ctx, seq


def _leak(*, arenas=(), placed=(), proc=None, why="", ctx=None):
    """Keep memory mapped instead of freeing it -> the reason (logged). It is
    reclaimed only once ``proc`` is dead and a drain of ``ctx`` succeeds;
    without a known context, never."""
    arenas, placed = list(arenas), list(placed)
    with _LEAK_LOCK:
        _LEAKED.append({"arenas": arenas, "placed": placed, "proc": proc,
                        "why": why, "ctx": ctx, "seq": _LEAK_SEQ[0]})
        _LEAK_SEQ[0] += 1
    nbytes = sum(int(size) for _h, size, _p in arenas)
    msg = (f"{why}; leaked {len(arenas)} arena(s), {nbytes} bytes, and "
           f"{len(placed)} placed allocation(s) rather than free memory "
           f"that queued GPU work or a live worker may still use (freed at "
           f"a later teardown once that is no longer so)")
    _say(f"arena teardown: {msg}")
    return msg


def _unmap_arenas(arenas, placed=()):
    """Unmap ``arenas`` and release the ``placed`` (buffer, ptr) allocations."""
    from cuda.bindings import driver as cu
    arenas = [a for a in arenas if a is not None]
    _forget_origin([ptr for _h, _s, ptr in arenas] + [ptr for _a, ptr in placed])
    for handle, size, ptr in arenas:
        _arena_pool.forget_arena(ptr)
        with contextlib.suppress(Exception):  # an already released handle: nothing left to free
            if ptr:
                cu.cuMemUnmap(ptr, size)
                cu.cuMemAddressFree(ptr, size)
            cu.cuMemRelease(handle)
    for arena, _ptr in placed:
        _give_back_placed(arena)


def _give_back_placed(buf):
    """Release a placed buffer (a ``locality.LocalBuffer``)."""
    with contextlib.suppress(Exception):        # an already released chunk: nothing left to free
        buf.release()


def _reclaim_leaks(ctx, seq):
    """After a successful drain of ``ctx``: free its records leaked before
    ``seq`` whose worker is dead. A record stays on ``_LEAKED``, marked as being
    reclaimed, until its new zeroing has succeeded and it is unmapped."""
    if ctx is None:
        return
    key = _ctx_key(ctx)
    with _LEAK_LOCK:
        ready = [r for r in _LEAKED
                 if r.get("ctx") is not None and _ctx_key(r["ctx"]) == key
                 and r["seq"] < seq
                 and (r["proc"] is None or r["proc"].poll() is not None)
                 and not r.get("reclaiming")]
        for r in ready:
            r["reclaiming"] = True
    freed = 0
    for r in ready:
        why = _zero_before_free(r["arenas"], r["placed"])
        if why is not None:
            with _LEAK_LOCK:                    # still leaked: a later drain tries again
                r["reclaiming"] = False
            _say(f"teardown: a leaked record stays leaked: {why}")
            continue
        _unmap_arenas(r["arenas"], r["placed"])
        with _LEAK_LOCK:
            _LEAKED.remove(r)
        freed += 1
    if freed:
        _say(f"teardown: reclaimed {freed} leaked record(s) after a "
             f"successful drain")


def _free_arenas(arenas=(), placed=(), *, zero=True, pool=False):
    """Drain the allocation context, then zero and unmap ``arenas`` and zero and free the
    ``placed`` (arena, ptr) allocations; a failed drain or zeroing leaks them and returns the
    reason. ``zero=False`` only for arenas no run has used (a failed allocation).

    ``pool=True`` returns the zeroed arenas to the parent's handle pool (``_arena_pool``) instead
    of unmapping them, and is only for arenas whose one importer, a bare worker daemon, is
    confirmed dead (``_discard_ready_handle``). The pool hands a slab to the next worker without
    zeroing it again, and the driver no longer protects it once we keep the handle, so a worker
    that is alive, undead, or a wrapper's child that may outlive the wrapper could still write
    into it after this zeroing. Every other free gives the memory back to the driver, which never
    reuses pages that any process still maps."""
    arenas = [a for a in (arenas or ()) if a is not None]
    if not arenas and not placed:
        return None
    ptrs = [ptr for _h, _s, ptr in arenas] + [ptr for _a, ptr in placed]
    why, ctx, seq = _drain_parent_context(_origin_of(ptrs))
    if why is not None:
        return _leak(arenas=arenas, placed=placed, why=why, ctx=ctx)
    with _bound(ctx) as ok:
        if not ok:
            return _leak(arenas=arenas, placed=placed, ctx=ctx,
                         why="could not make the %s' context current"
                         % ("arenas" if arenas else "placed buffers"))
        _reclaim_leaks(ctx, seq)
        why = _zero_before_free(list(arenas), list(placed)) if zero else None
        if why is not None:
            return _leak(arenas=arenas, placed=placed, ctx=ctx, why=why)
        if zero and pool:
            to_unmap = []
            ctx_key = _ctx_key(ctx)
            for handle, size, ptr in arenas:
                returned = _arena_pool.release_or_collect(handle, size, ptr, ctx_key)
                if not returned or all(r[2] != ptr for r in returned):
                    # Retained in the pool: drop origin until evicted or drained.
                    _forget_origin([ptr])
                to_unmap.extend(returned)
            _unmap_arenas(to_unmap, placed)
        else:
            _unmap_arenas(arenas, placed)
    return None


def _free_arenas_once_dead(proc, arenas, why="arena preload failed: worker pid {pid} is still alive",
                           *, pool=False):
    """Free once ``proc`` is dead, else leak until it is, saying ``why`` (its ``{pid}`` filled in).
    ``pool`` as in :func:`_free_arenas`."""
    arenas = [a for a in (arenas or ()) if a is not None]   # unused side slots are None
    if not arenas:
        return None
    if proc is not None and proc.poll() is None:
        return _leak(arenas=arenas, proc=proc, ctx=_origin_ctx([p for _h, _s, p in arenas]),
                     why=why.format(pid=getattr(proc, "pid", "?")))
    if pool and proc is not None:
        return _free_arenas(arenas, pool=True)
    return _free_arenas(arenas)


def _is_bare_daemon(proc) -> bool:
    """True when ``proc`` is the worker daemon itself, perhaps behind the exec-ing out-of-memory
    prefix (``oom_first_argv``), and not a compute-sanitizer or profiler that started the daemon
    as a child, nor the daemon's exec wrapper, which becomes such a tool: only then does ``proc``'s
    confirmed death mean no process maps its arenas."""
    args = [str(a) for a in (getattr(proc, "args", None) or ())]
    prefix = oom_first_argv([])
    if args[:len(prefix)] == prefix:
        args = args[len(prefix):]
    return (bool(args) and os.path.basename(args[0]) == "kbox_worker_daemon"
            and args[1:2] != ["--confine-exec"])


def _discard_ready_handle(handle):
    """Force-kill a pooled worker, then free its arenas if it really died (a
    D-state worker can survive SIGKILL still mapping them). Only here do freed arenas go back to
    the handle pool, and only a bare daemon's (_is_bare_daemon)."""
    _terminate_worker_handle(handle, force=True)
    proc = getattr(handle, "proc", None)
    _free_arenas_once_dead(proc, (getattr(handle, "arena_state", None) or {}).get("arenas"),
                           "pooled worker pid {pid} refused to die", pool=_is_bare_daemon(proc))


def _worker_spawn_env() -> dict:
    """The clean child env of a worker spawn; a pool captures it once, so
    refills keep the env frozen at install time."""
    from ._isolated_env import build_child_env
    env = build_child_env(
        gpu_hidden=False,
        extra_allowlist=(
            "KBOX_ALLOW_POSIX_SPAWN",
            "CUDA_MPS_PIPE_DIRECTORY",
            "CUDA_VISIBLE_DEVICES",
            "CUDA_DEVICE_ORDER",
            PAGEABLE_ACCESS_ENV,
            CONFINE_ENV,
        ))
    # A refuse-to-join guard, not MLOPart code: a worker must never become a client of a host MPS
    # server (shared SMs, one fault domain), so it gets an empty private pipe directory unless the
    # host set its own (Modal's image sets /tmp/no-mps-bypass); an empty value counts as unset.
    if not env.get("CUDA_MPS_PIPE_DIRECTORY"):
        env["CUDA_MPS_PIPE_DIRECTORY"] = _no_mps_pipe_dir()
    return env


_NO_MPS_DIR: list = []          # every directory this process made, the one in use last


def _no_mps_pipe_dir() -> str:
    """This process's empty CUDA_MPS_PIPE_DIRECTORY: a mkdtemp directory (0700, a name nobody can
    guess or plant first) made at the first spawn, checked again at every spawn, a pool refill's
    frozen env included (:func:`_own_mps_dir`), made again at the same path when it is gone,
    and made afresh when it is no longer private (rsi_core.private_tmp.still_private). The process removes them, empty, at exit."""
    from rsi_core.private_tmp import lasting_tempdir, still_private
    if _NO_MPS_DIR:
        last = _NO_MPS_DIR[-1]
        try:
            if still_private(last):
                return last
            # swept (a /tmp cleaner): made again at the same path, so a pool keyed on its frozen
            # env keeps its key and its warm workers; mkdir fails if someone planted it first
            os.mkdir(last, 0o700)
            if still_private(last):
                return last
        except OSError:                         # PrivateDirRefused, or planted: a fresh name
            pass
    if not _NO_MPS_DIR:
        atexit.register(_drop_no_mps_dirs, os.getpid())
    _NO_MPS_DIR.append(tempfile.mkdtemp(prefix="kbox-no-mps-", dir=lasting_tempdir()))
    return _NO_MPS_DIR[-1]


def _own_mps_dir(env: dict) -> dict:
    """A refill's frozen env, with the pipe directory checked again when this process made it."""
    if env.get("CUDA_MPS_PIPE_DIRECTORY") in _NO_MPS_DIR:
        env["CUDA_MPS_PIPE_DIRECTORY"] = _no_mps_pipe_dir()
    return env


def _drop_no_mps_dirs(owner: int) -> None:
    if os.getpid() != owner:                    # a forked child's exit leaves its parent's alone
        return
    for d in _NO_MPS_DIR:
        try:
            os.rmdir(d)                         # only empty, as made: never what is in it
        except OSError:
            pass


def _speaks_v21_only(daemon_bin) -> bool:
    """True when ``daemon_bin`` is a kbox worker built before protocol 22, which has no --fd and wants
    the v21 hello. Anything else, an unreadable file included, starts the usual way."""
    return _worker_marks(daemon_bin)[0]


def _spawn_worker_daemon(profile_ncu=None, prealloc_arenas=None, *,
                         env_override=None, allow_posix_spawn=False,
                         sanitizer=None, coredump=None,
                         exec_side=None, idle_timeout_s=3600,
                         use_socketpair=None):
    """Start a clean daemon and wait for it to accept work.

    Plain POSIX workers default to an inherited anonymous ``socketpair``
    (``--fd``) so no socket file is exposed in the filesystem. Wrapped workers
    (ncu, compute-sanitizer), callers passing ``use_socketpair=False`` and a
    protocol-21 worker (``_speaks_v21_only``) use ``--sock`` with UID-verified
    ``SO_PEERCRED``; a wrapped worker under its exec wrapper has that socket in its
    run folder. ``env_override`` freezes a
    refill's env; ``exec_side`` (the session's block) makes the worker's context
    a green context on that locality domain's SMs."""
    try:
        # the file itself, not a release link that a swap can repoint between the check below and the start
        daemon_bin = os.path.realpath(_find_worker_daemon())
    except (OSError, RuntimeError) as exc:
        # a missing binary is infrastructure: a retry cannot build it
        raise _start_error(f"its binary is not installed ({exc})", "worker_spawn_failed", False) from exc
    ncu_cfg = ncu_log_f = None
    ncu_log_start = 0           # where this start's lines begin in the profiler's log
    if profile_ncu:
        from ._ncu_profile import build_ncu_worker_command, normalize_ncu_config
        ncu_cfg = normalize_ncu_config(profile_ncu)
    sanitizer = sanitizer or {}
    sanitizer_bin = sanitizer.get("binary") or (None if coredump else os.environ.get("KBOX_WORKER_SANITIZER"))
    if use_socketpair is None:
        use_socketpair = (os.name == "posix" and not ncu_cfg and not sanitizer_bin)
    else:
        use_socketpair = (bool(use_socketpair) and os.name == "posix")
    # a worker from before protocol 22 has no --fd: a socket path, and the v21 hello on it
    v21_only, has_wrapper, switch = _worker_marks(daemon_bin)
    if not switch:
        _note_started_without_switch()      # before the start, so a person's check made meanwhile sees it too
    if v21_only:
        use_socketpair = False

    stdout_mode = _worker_stdout_mode()
    popen_kwargs = {
        "stdout": {"inherit": None, "capture": subprocess.PIPE}.get(stdout_mode, subprocess.DEVNULL),
        "stderr": subprocess.PIPE,
        # Workers inherit the MPS bypass: without it a host's MPS server would take them as
        # clients, sharing one fatal-fault domain with its other work.
        "env": (_own_mps_dir(dict(env_override)) if env_override is not None
                else _worker_spawn_env()),
    }
    if (os.name == "posix" and not allow_posix_spawn
            and os.environ.get("KBOX_ALLOW_POSIX_SPAWN") != "1"):
        popen_kwargs["preexec_fn"] = _worker_preexec_noop
    if coredump:
        popen_kwargs["env"] = {**popen_kwargs["env"], **coredump["env"]}
    if exec_side is not None:
        popen_kwargs["env"] = {**popen_kwargs["env"], locality.EXEC_SIDE_ENV: locality.exec_side_env(
            exec_side["domain"], exec_side["supplemental"], exec_side.get("sm_count_asked"),
            exec_side.get("coschedule"))}
    # Every spawn, a pool's frozen env and an override included: how the worker confines itself, and no
    # JIT cache, which lives in the server user's home and would carry one client's JIT output to the
    # next client's worker. A worker under ncu or compute-sanitizer gets the same word, and the tool starts
    # under the exec wrapper, which applies the outer layer of the rule set first (_confine_exec_prefix). A
    # root ncu cannot run under it (_root_profile_refusal), nor can a worker binary from before the wrapper:
    # where the word is required they are refused, and elsewhere they run without the rule set, as before.
    root_ncu = bool(ncu_cfg and ncu_cfg.get("sudo"))
    wrapped = bool(ncu_cfg or sanitizer_bin)
    word = _confine_word(popen_kwargs["env"].get(CONFINE_ENV))
    if wrapped and word != "off" and (root_ncu or not has_wrapper):
        if word == "required":
            raise _root_profile_refusal() if root_ncu else _confine_refusal(reason=_NO_WRAPPER_SAID, wrapped=True)
        word = "off"
    confine_exec = wrapped and word != "off"
    popen_kwargs["env"] = {**popen_kwargs["env"], "CUDA_CACHE_DISABLE": "1", CONFINE_ENV: word}
    tool_path = None
    if confine_exec:
        use_socketpair = False              # its socket goes in its run folder, removed with it
        tool_path = _tool_path(ncu_cfg["bin"] if ncu_cfg else sanitizer_bin, popen_kwargs["env"])

    parent_sock = child_sock = None
    sock_path = run_folder = None
    fits_file = None
    idle_timeout_s = int(idle_timeout_s)
    try:
        if use_socketpair:
            parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            child_sock.setblocking(True)
            if exec_side is not None:
                candidate = _new_fits_path()
                _make_fits_file_path(candidate)
                fits_file = candidate
            popen_kwargs["pass_fds"] = (child_sock.fileno(),)
            cmd = [daemon_bin, "--fd", str(child_sock.fileno()),
                   "--sock", "",
                   "--idle-timeout", str(idle_timeout_s),
                   "--parent-pid", str(os.getpid())]
            if fits_file:
                cmd.extend(["--fits-path", fits_file])
        else:
            if confine_exec:
                # ncu's own logs are copied out of an NCU profile's run folder before it goes (_keep_ncu_own_logs)
                run_folder = _new_run_folder(
                    (ncu_cfg["log_path"], _ncu_temp_dir(popen_kwargs["env"])) if ncu_cfg else None)
                sock_path = os.path.join(run_folder, "w.sock")
            else:
                sock_path = _new_sock_path(as_root=root_ncu)
            if os.path.exists(sock_path):
                os.unlink(sock_path)
            if v21_only:
                _V21_SOCK_PATHS.add(sock_path)
            if exec_side is not None:
                _make_fits_file(sock_path)
            cmd = [daemon_bin, "--sock", sock_path, "--idle-timeout", str(idle_timeout_s),
                   "--parent-pid", str(os.getpid())]
        if ncu_cfg:
            os.makedirs(os.path.dirname(ncu_cfg["log_path"]) or ".", exist_ok=True)
            ncu_log_f = _open_profiler_log(ncu_cfg["log_path"])
            # a log its caller names again keeps every earlier start's lines, which say nothing of this one
            ncu_log_start = os.fstat(ncu_log_f.fileno()).st_size
            popen_kwargs.update(stdout=ncu_log_f, stderr=subprocess.STDOUT)
            # sudo drops the worker's environment, so a root worker gets the operator's setting on
            # its command line
            kept = {name: value for name, value in popen_kwargs["env"].items() if name == PAGEABLE_ACCESS_ENV}
            prefix, tool_cfg = None, ncu_cfg
            if confine_exec:
                report_folders = () if ncu_cfg.get("log_only") else (os.path.dirname(ncu_cfg["report_base"]),)
                lock_folder = _ncu_lock_dir(run_folder)
                packaged = (NSIGHT_COMPUTE_PACKAGE_ROOT,) if os.path.isdir(NSIGHT_COMPUTE_PACKAGE_ROOT) else ()
                prefix = _confine_exec_prefix(daemon_bin, run_folder, tool_path, report_folders, lock_folder,
                                              packaged)
                tool_cfg = {**ncu_cfg, "bin": tool_path}
            cmd = build_ncu_worker_command(tool_cfg, cmd, sudo_env=kept, confine_exec=prefix)
        if sanitizer_bin and not ncu_cfg:
            tool = sanitizer.get("tool") or os.environ.get("KBOX_WORKER_SANITIZER_TOOL", "memcheck")
            log = sanitizer.get("log") or os.environ.get("KBOX_WORKER_SANITIZER_LOG")
            # as the server's working folder names it, because the exec wrapper starts the tool in its run folder
            log = log and _in_working_folder(log)
            prefix = (_confine_exec_prefix(daemon_bin, run_folder, tool_path,
                                           (os.path.dirname(log),) if log else ()) if confine_exec else [])
            cmd = [*prefix, tool_path or sanitizer_bin,
                   "--tool", tool if tool in ("memcheck", "racecheck", "synccheck", "initcheck") else "memcheck",
                   "--target-processes", "application-only", "--require-cuda-init", "no",
                   "--report-api-errors", "no", "--error-exitcode", "0", "--launch-timeout", "0",
                   *(["--log-file", log] if log else []), *cmd]
            if os.name == "posix":
                # a private process group lets the watchdog kill sanitizer and daemon together
                popen_kwargs["process_group"] = 0
        if not ncu_cfg and os.name == "posix":
            # a worker goes first at the memory cap, and a sanitizer passes the score on to the daemon it
            # starts; a profiler's keeps the default, because profiler_lock.spawn reads its command's start
            cmd = oom_first_argv(cmd)
        # last before the start, so a kill noted while this one got ready counts too: a killed
        # worker that has not exited may still run its kernel, so start none beside it (a pool's
        # refill, a checkout's own spawn or expect() as for a session)
        wait_out_undead_workers()
        spawn_t0 = time.monotonic()
        if ncu_cfg:
            from .profiler_lock import spawn
            popen_kwargs['process_group'] = 0
            proc = spawn(cmd, **popen_kwargs)
        else:
            proc = subprocess.Popen(cmd, **popen_kwargs)
            if "process_group" in popen_kwargs:
                # a sanitizer's group: its worker outlives a sanitizer that exits first
                _stop_its_group_before_reaping(proc)
    except BaseException as exc:
        if child_sock is not None:
            with contextlib.suppress(OSError):
                child_sock.close()
        if parent_sock is not None:
            with contextlib.suppress(OSError):
                parent_sock.close()
        unlink_worker_files(sock_path, fits_file)
        if not isinstance(exc, OSError):
            raise
        # resource exhaustion can retry; an unexecutable binary needs a host fix
        transient = exc.errno in (errno.EAGAIN, errno.ENOMEM, errno.EMFILE, errno.ENFILE)
        raise _start_error(f"the system refused to start it ({exc.strerror or exc})", "worker_spawn_failed",
                           transient) from exc
    finally:
        if ncu_log_f is not None:
            ncu_log_f.close()
        if child_sock is not None:
            with contextlib.suppress(OSError):
                child_sock.close()

    try:
        stdout_tail = _WorkerStdoutTail(proc.stdout) if proc.stdout is not None else None
        from . import run_sanitizer
        # the deploy-wide wrap has no payload config: it gets a payload sanitizer's startup allowance
        san_start_timeout = sanitizer.get("start_timeout_s") or (
            run_sanitizer.START_TIMEOUT_S if sanitizer_bin else None)
        start_timeout_s = (
            float(ncu_cfg["start_timeout_s"]) if ncu_cfg
            # sanitized startup may take longer; never lower an operator's deadline
            else max(_worker_start_timeout_s(), float(san_start_timeout))
            if san_start_timeout else _worker_start_timeout_s())
    except BaseException:
        _terminate_worker_handle(
            _WorkerHandle(proc, sock_path, None, sock=parent_sock, fits_path=fits_file), force=True)
        raise
    idle_deadline = (spawn_t0 + idle_timeout_s) if idle_timeout_s > 0 else None

    if use_socketpair:
        exited_rc = None
        caps = None
        try:
            parent_sock.settimeout(start_timeout_s)
            caps = _handshake(parent_sock)
        except BaseException as exc:
            with contextlib.suppress(OSError):
                parent_sock.close()
            if isinstance(exc, (EOFError, OSError)) and not isinstance(exc, socket.timeout):
                exited_rc = proc.poll()
                if exited_rc is None:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        exited_rc = proc.wait(timeout=0.5)
            elif not isinstance(exc, socket.timeout):
                _terminate_worker_handle(_WorkerHandle(proc, None, None, fits_path=fits_file), force=False)
                raise
            raise _start_failure(proc, ncu_cfg, exited_rc, start_timeout_s,
                                 spawn_s=round(time.monotonic() - spawn_t0, 4),
                                 fits_file=fits_file, log_start=ncu_log_start) from None
        arena_state = None
        if prealloc_arenas:
            try:
                prealloc_sides = prealloc_arenas.get("side_arena_sizes")
                prealloc_kw = {"gpu_count": prealloc_arenas.get("gpu_count", 1)}
                if prealloc_sides and any(prealloc_sides):
                    prealloc_kw["side_arena_sizes"] = prealloc_sides
                arena_state = _preload_worker_arenas(
                    None, prealloc_arenas.get("input_arena_size", 0),
                    prealloc_arenas.get("output_arena_size", 0),
                    sock=parent_sock, proc=proc, **prealloc_kw)
            except BaseException as exc:
                _terminate_worker_handle(
                    _WorkerHandle(proc, None, None, sock=parent_sock, fits_path=fits_file), force=False)
                _free_arenas_once_dead(proc, getattr(exc, "_kbox_arenas", None))
                raise
        return _WorkerHandle(proc=proc, sock_path=None,
                             spawn_s=round(time.monotonic() - spawn_t0, 4), profile_ncu=ncu_cfg,
                             arena_state=arena_state, stdout_tail=stdout_tail,
                             idle_deadline=idle_deadline,
                             sock=parent_sock, fits_path=fits_file, caps=caps)

    deadline = time.monotonic() + start_timeout_s
    exited_rc = None
    while True:
        if os.path.exists(sock_path):
            arena_state = None
            if prealloc_arenas:
                try:
                    prealloc_sides = prealloc_arenas.get("side_arena_sizes")
                    prealloc_kw = {"gpu_count": prealloc_arenas.get("gpu_count", 1)}
                    if prealloc_sides and any(prealloc_sides):
                        prealloc_kw["side_arena_sizes"] = prealloc_sides
                    arena_state = _preload_worker_arenas(
                        sock_path, prealloc_arenas.get("input_arena_size", 0),
                        prealloc_arenas.get("output_arena_size", 0), proc=proc,
                        **prealloc_kw)
                except BaseException as exc:
                    _terminate_worker_handle(_WorkerHandle(proc, sock_path, None), force=False)
                    _free_arenas_once_dead(proc, getattr(exc, "_kbox_arenas", None))
                    raise
            # the daemon starts its idle clock after spawn_t0, so this deadline is never late
            return _WorkerHandle(proc=proc, sock_path=sock_path,
                                 spawn_s=round(time.monotonic() - spawn_t0, 4), profile_ncu=ncu_cfg,
                                 arena_state=arena_state, stdout_tail=stdout_tail,
                                 idle_deadline=idle_deadline)
        # an exited process cannot bind; wrappers exit only after their daemon
        rc = proc.poll()
        if rc is not None and not os.path.exists(sock_path):
            exited_rc = rc
            break
        # after the socket test, so a parent descheduled past the deadline still takes a worker
        # that bound meanwhile
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    raise _start_failure(proc, ncu_cfg, exited_rc, start_timeout_s,
                         spawn_s=round(time.monotonic() - spawn_t0, 4), sock_path=sock_path,
                         log_start=ncu_log_start, wrapped=confine_exec)


def _start_failure(proc, ncu_cfg, exited_rc, start_timeout_s, *, spawn_s=None,
                   sock_path=None, fits_file=None, log_start=0, wrapped=False) -> WorkerStartError:
    """Stop a worker that never got ready, and say why from its stderr (or from ncu's log, read from
    ``log_start``, where this start's lines begin). ``wrapped``: it started under the exec wrapper."""
    try:
        return _start_failure_error(proc, ncu_cfg, exited_rc, start_timeout_s, spawn_s, log_start, wrapped)
    finally:
        # The daemon's SIGTERM handler only sets a flag, so a worker that was merely late binds
        # during the waits below and prints "Listening": unlink its socket.
        if sock_path or fits_file:
            unlink_worker_files(sock_path, fits_file)


def _start_failure_error(proc, ncu_cfg, exited_rc, start_timeout_s, spawn_s, log_start=0,
                         wrapped=False) -> WorkerStartError:
    with contextlib.suppress(Exception):
        proc.terminate()
    try:
        # the capture reader races communicate() on stdout; only stderr is used
        _stdout_bytes, stderr_bytes = proc.communicate(timeout=2.0)
    except subprocess.TimeoutExpired:
        # kill the group so a sanitizer child cannot outlive the failed start
        killed_at = time.monotonic()
        _kill_worker_group(proc)
        # noted at the kill, whatever ends the wait below: nothing starts beside it while it lives
        note_undead_worker(proc, killed_at)
        try:
            _stdout_bytes, stderr_bytes = proc.communicate(timeout=1.0)
        except subprocess.TimeoutExpired as exc:
            # alive after SIGKILL means stuck in the kernel (the driver, or a page-in); its stage
            # lines so far say where, and the timeout carries everything read until now
            so_far = (exc.stderr or b"").rstrip(b"\n")
            # empty when the pipe closed before the process died: the bytes are not on hand then
            stderr_bytes = (so_far + b"\n<worker unresponsive after SIGKILL; its stderr so far is above>"
                            if so_far else b"<worker unresponsive after SIGKILL; no stderr captured>")
        except Exception:
            stderr_bytes = b"<worker unresponsive; stderr unavailable>"
        if proc.poll() is None:             # outlived its death wait: the alarm is armed too
            note_survivor(proc, killed_at)
    except Exception as e:
        stderr_bytes = f"<communicate failed: {type(e).__name__}: {e}>".encode()
    tail = _profiler_log_tail(ncu_cfg["log_path"], log_start) if ncu_cfg else None
    if tail is not None:
        stderr_bytes = tail
    from .nvrtc import _scrub_paths_in_text
    stderr = _scrub_paths_in_text((stderr_bytes or b"").decode("utf-8", errors="replace"))
    # the later of the worker's two lines decides, should what was read hold both
    said_yes, unknown = stderr.rfind(PAGEABLE_ACCESS_SAID), stderr.rfind(PAGEABLE_UNKNOWN_SAID)
    if exited_rc == PAGEABLE_ACCESS_EXIT or said_yes > unknown:
        return _pageable_refusal(_stderr_detail(stderr), spawn_s=spawn_s)
    if exited_rc == CONFINE_REFUSED_EXIT or CONFINE_REFUSED_SAID in stderr:
        return _confine_refusal(stderr, spawn_s=spawn_s, wrapped=wrapped)
    if unknown >= 0:
        return _pageable_unknown(_stderr_detail(stderr), spawn_s=spawn_s)
    retryable = True
    if exited_rc is not None:
        code, why = "worker_exited_early", f"it exited (exit code {exited_rc}) before it was ready"
        # 126/127: exec or load failure (missing libcuda), not worth a retry
        retryable = exited_rc not in (126, 127)
    else:
        code, why = "worker_start_timeout", f"it was not ready within {start_timeout_s:g} s"
    return _start_error(why, code, retryable, _stderr_detail(stderr), spawn_s=spawn_s)
