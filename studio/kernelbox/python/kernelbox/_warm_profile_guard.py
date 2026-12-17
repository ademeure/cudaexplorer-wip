"""The cleanup a warm TrustedGpu container makes after each NCU profile batch it serves, and the
switch that ends the container's service when that cleanup cannot show that the next input will
see nothing of the profile.

What it defends against. A trusted warm profile is posted as JSON and runs no host-side code of
its caller's: its cubin runs on the GPU, under ncu, KernelBox's own worker and CUDA's driver. The
guard defends against what those leave behind in the container (files, processes, clock
settings), and against accidents. It does not defend against an adversarial process on the host
side inside the container, which none of them is; the leftovers only such a process could make
are listed under "What the looks leave out".

Which profiles come here. A profile goes to the warm TrustedGpu class only when the MCP boundary
trusts its caller, by the one decision that sends a trusted run there (mcp/tools/run.py
``resolve_posture``: a server-authenticated agent on KBOX_TRUSTED_POSTURE_AGENTS, or the page
link's own agent). Every other profile keeps the route it always took, to the single-use,
network-blocked OneOffGpuEvaluator, whose container ends with its one input. A warm container
saves a profile the 2 to 3 s of GPU wait, snapshot restore, driver and context that a cold one
pays (84 B300 profiles on 2026-11-17, median 16.9 s end to end), but it serves the next trusted
caller's input as well, so a profile must leave nothing behind in it.

What ``ProfileGuard.run`` does around each batch, with the worker pool's refills held
(``KernelWorkerPool.hold_refills``) so that no reserve worker starts or is reaped while it
compares:

1. It makes the batch a fresh private temp dir (``kbox-warm-profile-*``, a new random name each
   time, mode 0700) in the container's temp dir, so no profile inherits a dir that another could
   have written into. Then it takes a look: the processes with a compute context on the GPU (NVML), every
   live process the container can see (/proc), the shared temp roots (the container's temp dir,
   /tmp and /dev/shm) and every entry under them except what is inside the private dir, each
   with its ``signature`` (inode, mode, owner, extended attributes, and for an entry under a root
   also its link count, size and three times), and the clock settings a profile can change
   (the graphics and memory application clocks' targets, ``nvml_clock_state``).
2. The batch runs with TMPDIR, TMP, TEMP and TEMPDIR set to the private dir, and with Python's own
   temp dir there too (``TempVars``). The ncu child gets TMPDIR through _isolated_env's
   allowlist, and ncu reads TMPDIR first (Nsight Compute Profiling Guide 2.6.1: TMPDIR, TMP, TEMP,
   TEMPDIR), so its lock, ``$TMPDIR/nvidia/nsight_compute/lock.<GPU UUID>`` on Linux, and its own
   log land there. So do the NCU scratch directories (``$TMPDIR/kbox-ncu-<uid>``, where a failed
   capture keeps the kernel's printf output) and every temp file the batch's Python makes.
3. After the batch it waits up to SETTLE_S for the processes the batch started to end (ncu ends
   after its worker). A process counts as alive while any of its threads is, and a process is
   known by its id and start time, so one that reuses an id from before still counts
   (``proc_live_processes``).
4. Then it looks at the shared temp roots again. They must be exactly as they were: no new entry,
   no entry gone and no entry changed, with one exception. A ready pool worker whose daemon was
   alive when the hold began and exits on its own idle timeout during it removes its socket
   (/tmp/kbox_session_*.sock), so that socket may be gone, when the look before saw a socket there
   and its inode is not in the private dir (``_socket_may_go``, asked as each comparison looks).
   The daemon exits just after it unlinks its socket, so a comparison waits up to
   SOCKET_EXIT_WAIT_S, all told, for such daemons to exit before it refuses the excuse. An
   exiting daemon could change another shared entry after the scan, so a comparison that excused
   a socket and found nothing else scans and compares once more, excusing only those sockets.
   A trade-off that fails safe: a second ready worker that idle-exits between the scan and the
   rescan retires a sound container, because an excuse new in the rescan would need a wait that
   the rescan's own scan came before, the gap the rescan closes.
   A file from before that the batch moved into the private dir is gone from where it was, so the
   look finds it, whatever the file system does to inodes on a rename. The excused socket is the
   exception: one the batch moved into the private dir is found only by its (device, inode)
   there (``_holds_inode``), which a rename within one file system keeps. Only when that holds
   and no process of the batch is left does it remove the private dir, whole, by fd and without
   following a symlink (``shutil.rmtree``; an entry that something else, such as the profiler's
   watch thread, removes under it is no error, but the dir must be gone after). Otherwise it
   removes nothing, the private dir stays with all in it, and the container retires. If ncu wrote
   a file outside the private temp dir on some path, that file is new in a shared root, and the
   container retires, which is safe.
5. It looks once more: the shared roots must still be as they were before the batch (with the same
   exception), the private dir gone, and the clock settings as they read before.

A look that finds anything new, gone or changed, or that cannot be taken, retires the container
(``Retirement``). The batch that ran keeps its results, and each result says how the cleanup went
(``security.warm_cleanup``). The container asks Modal to stop it gracefully, which is the request
its idle stop and a wedged commit make (modal_sandbox._stop_this_container), and it refuses every
later input, a run or a profile, in the words the router reads as a call that ran nothing
(_gpu_cancel.refused), because an input that Modal hands over after a graceful stop request still
runs here. The refusal names no reason, because that input may be another caller's and the reason
names the earlier profile's leftovers; the reason goes to the container's log and to the retiring
profile's own results. The router sends a refused call once more, to another container
(_gpu_client._spawn_get_modal_call_with_retries, on the TrustedGpu routes only, since posted
harness code could forge the mark on its own replies), and the results then name the first send in
``timings.modal_retired_call_id``. A graceful stop does not end the container at once: a call
Modal hands it before it exits is still delivered here and refused. If the router's second send
lands on a retired container too, the caller gets ``cancelled_before_start`` for a call they
never cancelled, which is the price of never running a call on a container that may hold an
earlier profile's leftovers.

A look cannot be taken when NVML does not answer or cannot read one of the clock settings (on a
board that refuses one, with NOT_SUPPORTED, every warm profile retires its container), when its
process list does not show the container's own CUDA context (a list that sees nothing proves
nothing), when it lists a process this container's /proc does not show (ids from another pid
namespace cannot be matched against the container's own processes, so such a list could not show
a leftover either), when /proc cannot say whether a process has ended, when the temp roots hold
more than MAX_ENTRIES entries, or when one entry's extended attributes come to more than
XATTR_MAX bytes. A cleanup that is interrupted, as by a cancel of the input, retires the
container too.

What the looks leave out:
- a change to an existing entry that leaves its inode, link count, size, mode, owner, extended
  attributes and its three times as they were. The change time cannot be set back, so only a
  write in the same tick of the kernel's file clock (a few milliseconds at most) as a change made
  just before the look could do that;
- the times of the temp roots themselves, which making and removing the private dir moves. A
  batch could still move them a little further, as a few bits for the next input; reading or
  setting them takes code of the profile's own on the host side, which a trusted profile, posted
  as JSON, does not run today;
- what only an adversarial host-side process could do, out of scope by the model at the top: a
  write through a shared mapping of a temp file whose page was already dirtied before the look,
  which moves no time the looks compare; and a directory swapped in at the private dir's path
  between the inode check and the rmtree (``remove_private``), which takes a process that is
  still alive after the settle and is not one of the batch's;
- a file outside the temp roots (ncu's settings under the home directory, which hold no profile
  data). One that the batch moved from there into the private dir is removed with it, which the
  batch could have done itself;
- the volume sink's report on the task store, which is the result itself and which the router
  adopts;
- System V IPC objects (shared memory segments, semaphores and message queues, /proc/sysvipc),
  which a profile could create and the next input could open;
- a clock lock that ncu holds. NVML has no call that returns locked clocks (clock_lock.py's
  docstring), and the reads here, the application clocks' targets, need not change under ncu's
  ``--clock-control base`` lock. Three other NVML answers that
  studio/kernelbox/docs/FIXED_CLOCKS.md lists as possible signs of a lock are not compared: the
  performance level's clock limits (nvclockmin and nvclockmax), the P-state's range, and the
  clocks-event reasons. FIXED_CLOCKS.md records a locked board's answers as still unmeasured, so
  the guard does not rely on them. The reasons word reports why the clocks are limited at that
  moment, not what is set. The M3c dispatches in studio/kernelbox/docs/BENCH_POWER.md saw it
  change about once a load edge on GetPowerUsage's 100 ms tick on an RTX PRO 6000 Server Edition,
  and FIXED_CLOCKS.md read it at 0 under load on an RTX PRO 6000 Server Edition and a B200
  (driver 610.57.04). Its ApplicationsClocksSetting bit (0x2) has not been examined on its own on
  any board, so whether that bit can differ between the idle look and the look just after a batch
  is unknown. Modal's hosts refuse ncu's clock lock today (LockingClocksFailed), so a profile
  there takes none; on a host that took it, ncu restores it when it exits, but an ncu killed at
  its timeout could not.

Which build vouches. The router sends every warm profile with ``warm_guard=VERSION``, a keyword
that TrustedGpu.profile_batch requires. A GPU app of an older build, whose profile_batch has no
such keyword (a rollback while the router drains, or a dropped deploy record), fails the call
when Modal binds its arguments, before any of its body runs. A build whose cleanup is another
version refuses the call (``refuse_version``), and every verdict names its version. The router
runs such a profile single-use instead and sends every later trusted profile there
(_gpu_client.trusted_profile_batch_on_modal_gpu). Raise VERSION with any change to this file or
to the code it relies on that tests/test_warm_profile_guard.py pins with it: that test pins each
version to a hash of this file's source together with TrustedGpu.profile_batch and
_trusted_refusal (modal_sandbox.py) and KernelWorkerPool.ready_sockets (_worker_pool.py). Before
the first deploy of version 3, its pin was rewritten in place through the branch's review
rounds, because no build of it had run anywhere; once a build is deployed, the next change to
any of these raises VERSION.

What the hold costs: ``hold_refills`` first waits, up to 30 s, for the pool's spawns, preallocations
and reaps in flight, so a profile that follows a trusted run at once may wait for the refill that
run started before its own look.

Not proven yet: tests/test_warm_profile_guard.py runs these steps against a fake NVML, a fake
/proc and real temp directories. Whether NVML in a Modal container lists the container's own
processes by the ids its /proc shows, whether ncu's lock and log land in the private temp dir,
whether ncu or anything else in the container writes to a shared temp root while a profile runs
(which would retire every warm container), whether O_NOATIME works there (the fallback covers a
kernel that refuses the flag, not one that takes it and ignores it, as gVisor might: then each
look's own listing of a subdirectory moves its access time, every warm profile retires its
container and the breaker opens, which is safe but loses the gain), whether a pool daemon's idle
exit inside a hold changes nothing in /tmp, /dev/shm or the container's temp dir but its own
socket (its code removes only that, but the CUDA driver's teardown in it is unchecked, and
anything else it adds or removes retires the container, which is safe but loses the gain; a pool
worker with a short --idle-timeout that idle-exits inside a hold, with a diff of /tmp and /dev/shm
around it, settles this), whether SOCKET_EXIT_WAIT_S's 2 s covers a daemon's exit after its
unlink, which includes the process teardown that closes its /dev/nvidia* files and has not been
timed on Modal (the same run should record the time from the unlink to the reap; a daemon slower
than that retires the container, which is safe but loses the gain), whether NVML reads every clock
setting on each Modal GPU type, whether every compared clock value holds still between an idle
look and a look just after a batch (one that follows the load retires sound containers on that
GPU type, which is safe but loses the gain), and how a clock lock would show, needs one real-GPU
run, and that run waits for a go-ahead.

Stdlib only at import: the router imports modal_sandbox, and modal_sandbox imports this."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass

from . import _gpu_cancel

#: the version of this cleanup, which the router sends as ``warm_guard`` and every verdict names.
#: 3: each batch gets a private temp dir, the shared temp roots must be exactly as they were, a
#: process lives while any of its threads does, and extended attributes count. A build of version
#: 2 lacks them, so it no longer vouches.
#: 4: the cleanup is version 3's, but the wiring the pin covers changed: TrustedGpu.profile_batch
#: spills a reply past 8 KiB to the task store and commits it before the reply leaves, since the
#: class runs with block_network, and a version refusal of many items says only its code after the
#: first item (_gpu_cancel.one_per_item).
#: 5: the module docstring dropped an attribution. The pin covers the whole file, even though
#: the cleanup and its wiring are unchanged.
#: 6: the cleanup is version 3's, but TrustedGpu.profile_batch takes ``reply_budget``, which the
#: router sends with a SYNC call, so a reply within it leaves inline (kernelbox.result_spill).
VERSION = 6
#: how long the look after a batch waits for the processes the batch started to end
SETTLE_S = 5.0
_SETTLE_POLL_S = 0.1
#: how long, at most, one comparison of the shared temp roots waits for the daemons of ready
#: workers whose socket is gone to exit: on its idle exit a daemon unlinks its socket, then writes
#: its last log line to a pipe and exits (kbox_worker_daemon.c), so a comparison can fall between
#: the two. Two comparisons follow a batch, so the cleanup waits at most twice this. The scan
#: that a comparison repeats after excusing a socket waits for nothing.
SOCKET_EXIT_WAIT_S = 2.0
#: the most temp-root entries one look reads; past it, the look proves nothing
MAX_ENTRIES = 20_000
#: the most bytes of extended attribute names and values one entry may hold; past it, the look
#: proves nothing
XATTR_MAX = 4096
#: the temp roots besides the container's temp dir
_FIXED_ROOTS = ("/tmp", "/dev/shm")
#: what ncu reads for its temp dir, in its order (Nsight Compute Profiling Guide 2.6.1), and Python
#: reads too
TEMP_VARS = ("TMPDIR", "TMP", "TEMP", "TEMPDIR")
#: the start of a batch's private temp dir's name
PRIVATE_PREFIX = "kbox-warm-profile-"
#: the longest cleanup reason a result or a refusal quotes
_WHY_MAX = 600


def _stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _short(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def _cut(text: str) -> str:
    return text if len(text) <= _WHY_MAX else text[:_WHY_MAX - 3] + "..."


def _some(paths: list) -> str:
    return ", ".join(paths[:3])


def _pids(processes) -> list:
    """The sorted ids of (pid, start time) pairs."""
    return sorted({pid for pid, _start in processes})


def _ready_sockets(pool) -> dict:
    """{resolved socket path: daemon process} of ``pool``'s ready workers whose daemon was alive
    when it was read (KernelWorkerPool.ready_sockets), or {} without a pool that tells."""
    read = getattr(pool, "ready_sockets", None)
    if read is None:
        return {}
    return {os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path)): proc
            for path, proc in read().items() if proc.poll() is None}


def _holds_inode(directory: str, ino: tuple) -> bool:
    """Whether ``directory``, or any entry under it, has the inode ``ino``; False when it is
    gone."""
    if not os.path.lexists(directory):
        return False
    return any(inode(sig) == ino for sig in temp_entries([directory]).values())


def _exited(proc, wait_s: float) -> bool:
    """Whether the daemon ``proc`` (a Popen) has exited, waiting up to ``wait_s`` for it."""
    if proc.poll() is not None:
        return True
    try:
        proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        return False
    return True


def _socket_may_go(path: str, before: dict, ready: dict, private: str, wait_s: float) -> bool:
    """Whether the shared entry ``path``, gone since the look before, is a ready worker's socket
    that its daemon removed on its own idle exit, and so may be gone. All three must hold: the
    look before saw a socket at that path; the daemon that ``ready`` listed for that path when
    the hold began has exited since; and the socket's inode is not in the private dir, where the
    batch could have moved it. Any other kind of entry at that path is never excused (the excuse
    once took any entry there). The daemon unlinks its socket and only then writes its last log
    line and exits, so once everything else holds, this waits up to ``wait_s`` for that exit."""
    proc, sig = ready.get(path), before.get(path)
    return (proc is not None and sig is not None and stat.S_ISSOCK(sig[2])
            and not _holds_inode(private, inode(sig)) and _exited(proc, wait_s))


# ── the container's reads; a test hands ProfileGuard the same reads over fakes ──────────────────

def nvml_compute_pids(lib) -> frozenset:
    """The ids of the processes with a compute context on any GPU that NVML (``lib``, pynvml)
    shows. Raises when NVML does not answer."""
    pids = set()
    for i in range(int(lib.nvmlDeviceGetCount())):
        handle = lib.nvmlDeviceGetHandleByIndex(i)
        pids.update(int(p.pid) for p in lib.nvmlDeviceGetComputeRunningProcesses(handle))
    return frozenset(pids)


def nvml_clock_state(lib) -> dict:
    """{GPU index: {setting: value}} for the clock settings a profile can leave changed: the
    graphics and memory application clocks' targets, read as clock_lock.read_signals reads them
    (nvmlDeviceGetClock with NVML_CLOCK_ID_APP_CLOCK_TARGET, which
    studio/kernelbox/docs/FIXED_CLOCKS.md records answering on B200 and RTX PRO 6000 under a
    driver that reports application clocks as deprecated). Raises when NVML shows no GPU or cannot
    read any one setting (NOT_SUPPORTED included), because a setting it cannot read could not show
    a change.

    The clocks-event reasons are never read. The word reports why the clocks are limited at that
    moment, not what is set, and its ApplicationsClocksSetting bit (0x2) has not been examined on
    its own on any board (see the module docstring)."""
    target = getattr(lib, "NVML_CLOCK_ID_APP_CLOCK_TARGET", 1)
    out = {}
    for i in range(int(lib.nvmlDeviceGetCount())):
        handle = lib.nvmlDeviceGetHandleByIndex(i)
        out[i] = {
            "app_graphics_mhz": int(lib.nvmlDeviceGetClock(handle, lib.NVML_CLOCK_GRAPHICS,
                                                            target)),
            "app_memory_mhz": int(lib.nvmlDeviceGetClock(handle, lib.NVML_CLOCK_MEM, target)),
        }
    if not out:
        raise RuntimeError("NVML shows no GPU, so no clock setting could be read")
    return out


def _fields(stat_path: str) -> "list | None":
    """The fields of a /proc stat file after the command name, the state first, or None when the
    process or thread has ended."""
    try:
        with open(stat_path, "rb") as f:
            line = f.read()
    except (FileNotFoundError, ProcessLookupError):   # ENOENT, ESRCH: it ended meanwhile
        return None
    # "pid (comm) state ...": comm may hold spaces and parentheses, so the fields start after the
    # last ")"
    return line[line.rfind(b")") + 2:].split()


def _start_time(fields: list) -> int:
    """A process's start time, in clock ticks since boot: stat's field 22, the 20th after the
    command name. Raises when the line is too short to hold it."""
    if len(fields) < 20:
        raise ValueError(f"a /proc stat line with {len(fields) + 2} fields has no start time")
    return int(fields[19])


def _alive(proc_root: str, pid: str, leader: list) -> bool:
    """Whether process ``pid``, whose leader's stat fields are ``leader``, has a thread that has
    not exited. A leader that called pthread_exit is a zombie while its other threads still run,
    so a zombie leader counts as gone only when every thread in its task directory is a zombie or
    dead too."""
    if leader[:1] not in ([b"Z"], [b"X"]):
        return True
    task = os.path.join(proc_root, pid, "task")
    try:
        tids = os.listdir(task)
    except (FileNotFoundError, ProcessLookupError):
        return False
    for tid in tids:
        if tid != pid:
            fields = _fields(os.path.join(task, tid, "stat"))
            if fields is not None and fields[:1] not in ([b"Z"], [b"X"]):
                return True
    return False


def proc_live_processes(proc_root: str = "/proc") -> frozenset:
    """(pid, start time) of every process under ``proc_root`` that has a thread that has not
    exited (``_alive``). A zombie holds no file, memory or GPU context, only its exit status, so it
    is left out. The start time tells a process from a later one that reuses its id. Raises when
    ``proc_root`` cannot be listed, or when a status cannot be read for any reason but its process
    or thread having ended, because a process whose status cannot be read may still be running."""
    out = set()
    for name in os.listdir(proc_root):
        if not name.isdigit():
            continue
        fields = _fields(os.path.join(proc_root, name, "stat"))
        if fields is not None and _alive(proc_root, name, fields):
            out.add((int(name), _start_time(fields)))
    return frozenset(out)


def temp_dirs() -> list:
    """The shared directories a profile's temp files could go in: the container's temp dir, /tmp
    and /dev/shm, resolved, each once."""
    return sorted({os.path.realpath(p) for p in (tempfile.gettempdir(), *_FIXED_ROOTS)
                   if os.path.isdir(p)})


def scan_roots(dirs) -> list:
    """``dirs`` without any that lies inside another, so that one scan reads each entry once."""
    roots: list = []
    for path in sorted(dirs, key=len):
        if not any(path.startswith(r.rstrip("/") + "/") for r in roots):
            roots.append(path)
    return roots


class LookFailed(RuntimeError):
    """The temp roots hold more entries, or one entry more extended attributes, than a look
    reads."""


def xattrs_digest(path: str) -> str:
    """A sha256 over the names and values of the extended attributes of ``path``, read without
    following a symlink; "" when it has none or its file system keeps none. Raises past XATTR_MAX
    bytes of names and values. A profile could leave data in a ``user.*`` attribute of a directory
    from before, which no other part of a signature shows."""
    try:
        names = sorted(os.listxattr(path, follow_symlinks=False))
    except OSError as exc:
        if exc.errno in (errno.ENOTSUP, errno.EOPNOTSUPP):
            return ""
        raise
    if not names:
        return ""
    h, total = hashlib.sha256(), 0
    for name in names:
        value = os.getxattr(path, name, follow_symlinks=False)
        total += len(name.encode()) + len(value)
        if total > XATTR_MAX:
            raise LookFailed(f"{path} holds more than {XATTR_MAX} bytes of extended attributes")
        h.update(name.encode() + b"\0" + len(value).to_bytes(4, "big") + value)
    return h.hexdigest()


def signature(st: os.stat_result, xattrs: str, *, times: bool = True) -> tuple:
    """What a look compares of one temp entry, from its ``lstat`` and its :func:`xattrs_digest`:
    first its inode, as (device, inode number) (:func:`inode`), then its type and mode, owner and
    extended attributes, and, with ``times``, its link count, size and access, modify and change
    times. A directory keeps its times too, since an entry made and removed inside it during the
    batch leaves only those. The change time cannot be set back the way utime sets back
    the other two. A temp root and the private temp dir are compared without ``times``, because
    making and removing the private dir moves the root's times, and the batch writes in its own
    dir."""
    sig = (st.st_dev, st.st_ino, st.st_mode, st.st_uid, st.st_gid, xattrs)
    if not times:
        return sig
    return sig + (st.st_nlink, st.st_size, st.st_atime_ns, st.st_mtime_ns, st.st_ctime_ns)


def inode(sig: tuple) -> tuple:
    """(device, inode number) of an entry, from its :func:`signature`."""
    return sig[:2]


def _without_atime(sig: tuple) -> tuple:
    """A timed :func:`signature` with its access time left out; any other as it was."""
    return sig[:8] + (None,) + sig[9:] if len(sig) == 11 else sig


def _list_dir(path: str) -> tuple:
    """([(name, lstat)] of the entries of the directory at ``path``, whether it was read with
    O_NOATIME). It is read through an fd opened with O_NOATIME where the kernel allows it (the
    owner, or root), so that a look does not move the access time the next look compares; where
    the kernel refuses it, for any reason, the read may move it. An entry that went away
    meanwhile is left out."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    noatime = True
    try:
        fd = os.open(path, flags | os.O_NOATIME)
    except FileNotFoundError:
        raise
    except OSError:
        fd, noatime = os.open(path, flags), False
    out = []
    try:
        for name in os.listdir(fd):
            try:
                out.append((name, os.stat(name, dir_fd=fd, follow_symlinks=False)))
            except FileNotFoundError:
                continue
    finally:
        os.close(fd)
    return out, noatime


def temp_entries(dirs, limit: int = MAX_ENTRIES, *, skip=()) -> dict:
    """{path: :func:`signature`} for each temp dir in ``dirs`` and every path under them,
    directories included, never following a symlink. The temp dirs themselves and the directories
    in ``skip`` are compared without their times, a directory the kernel would not read with
    O_NOATIME without its access time (reading it moves that time, so the look would change its
    own baseline), and what is inside a directory in ``skip`` is not listed. An entry or
    directory that went away meanwhile is left out; one that cannot be read raises, and so does a
    count over ``limit``."""
    roots = scan_roots(dirs)
    untimed = set(dirs) | set(skip)
    seen = {root: signature(os.lstat(root), xattrs_digest(root), times=False) for root in roots}
    stack = list(roots)
    while stack:
        top = stack.pop()
        try:
            entries, noatime = _list_dir(top)
        except FileNotFoundError:
            continue
        if not noatime and top in seen:
            seen[top] = _without_atime(seen[top])
        for name, st in entries:
            path = os.path.join(top, name)
            try:
                seen[path] = signature(st, xattrs_digest(path), times=path not in untimed)
            except FileNotFoundError:
                continue
            if len(seen) > limit:
                raise LookFailed(f"the temp roots hold more than {limit} entries")
            if stat.S_ISDIR(st.st_mode) and path not in skip:
                stack.append(path)
    return seen


def differences(before: dict, after: dict, may_go=lambda path: False) -> list:
    """What differs between two scans (:func:`temp_entries`), in words: new entries, entries gone
    (but for those that ``may_go(path)``, asked of each when this compares), and entries whose
    signature changed. Empty when they are the same."""
    new = sorted(p for p in after if p not in before)
    gone = sorted(p for p in before if p not in after and not may_go(p))
    changed = sorted(p for p in after if p in before and after[p] != before[p])
    out = []
    for paths, what in ((new, "new"), (gone, "gone"), (changed, "changed")):
        if paths:
            out.append(f"{len(paths)} temp entr{'y' if len(paths) == 1 else 'ies'} {what}, "
                       f"such as {_some(paths)}")
    return out


def clock_changes(before: dict, after: dict) -> list:
    """What changed in the clock settings (:func:`nvml_clock_state`) between two looks, in words.
    A GPU or a setting that only one look has counts as changed."""
    out = []
    for gpu in sorted(set(before) | set(after)):
        was, now = before.get(gpu, {}), after.get(gpu, {})
        for name in sorted(set(was) | set(now)):
            if now.get(name, "missing") != was.get(name, "missing"):
                out.append(f"GPU {gpu}'s {name} was {was.get(name, 'missing')} before the "
                           f"batch and is {now.get(name, 'missing')} after it")
    return out


_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_dir(path: str) -> int:
    """An fd of the directory at the absolute ``path``, opened one component at a time without
    following a symlink at any of them."""
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in path.strip("/").split("/"):
            if part:
                below = os.open(part, _DIR_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = below
    except BaseException:
        os.close(fd)
        raise
    return fd


def _already_gone_is_fine(func, path, exc) -> None:
    """rmtree's error hook: an entry that something else removed first is no error; any other
    error goes on. Python 3.12's ``onexc`` passes the exception and 3.11's ``onerror`` passes
    ``sys.exc_info()``, so both are read."""
    if isinstance(exc, tuple):
        exc = exc[1]
    if not isinstance(exc, FileNotFoundError):
        raise exc


def _rmtree_hook_keyword(version: tuple) -> str:
    """rmtree's error-hook keyword on Python ``version``: ``onexc`` from 3.12, which deprecates
    ``onerror``, and ``onerror`` on 3.11, the kernelbox package's declared floor
    (python/pyproject.toml), which has no ``onexc``."""
    return "onexc" if tuple(version[:2]) >= (3, 12) else "onerror"


#: the keyword ``remove_private`` passes its hook under. It is passed as a mapping, not as a
#: literal ``onexc=``, only because scripts/python_floor.py reads no ``sys.version_info`` branch
#: and would count a literal ``onexc=`` as a 3.12 requirement even behind one. When the
#: lint reads such a branch, the call goes back to a literal keyword behind it.
_RMTREE_HOOK = _rmtree_hook_keyword(sys.version_info)


def remove_private(path: str, sig: tuple) -> "str | None":
    """Remove the private temp dir at ``path``, which the looks saw as ``sig``, with all in it:
    through an fd of its parent, only while it is still that directory (the same inode), and by
    shutil.rmtree's fd-based walk, which never follows a symlink. -> what went wrong, in words, or
    None when it is gone."""
    if not shutil.rmtree.avoids_symlink_attacks:
        return f"this platform's rmtree could follow a symlink, so {path} was kept"
    parent, name = os.path.split(path)
    try:
        pfd = _open_dir(parent)
        try:
            st = os.stat(name, dir_fd=pfd, follow_symlinks=False)
            if not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != inode(sig):
                return f"{path} is no longer the private temp dir the looks saw, so it was kept"
            # the profiler's watch thread may still be removing its own
            # kbox-profiler-admission-* dir in there, so an entry already gone is no error; the
            # dir must be gone afterwards all the same
            # the keyword this Python's rmtree has, as a mapping only for python_floor
            shutil.rmtree(name, dir_fd=pfd, **{_RMTREE_HOOK: _already_gone_is_fine})
            try:
                os.stat(name, dir_fd=pfd, follow_symlinks=False)
            except FileNotFoundError:
                return None
            return f"the private temp dir {path} was still there after its removal"
        finally:
            os.close(pfd)
    except OSError as exc:
        return f"the private temp dir {path} could not be removed ({_short(exc)})"


class TempVars:
    """TMPDIR, TMP, TEMP and TEMPDIR, and Python's temp dir (``tempfile.tempdir``), as they were
    when it was made. ``point_at(path)`` sets them all to ``path`` for this process and the
    children it starts from then on, ``put_back()`` sets each back, and ``put_back_whole()`` says
    whether each now reads as it was (a cancel during the putting back could leave one on the
    private dir). A TrustedGpu container serves one input at a time, so nothing else of it
    runs meanwhile."""

    def __init__(self):
        self._env = {name: os.environ.get(name) for name in TEMP_VARS}
        self._tempdir = tempfile.tempdir

    def point_at(self, path: str) -> None:
        for name in TEMP_VARS:
            os.environ[name] = path
        tempfile.tempdir = path

    def put_back(self) -> None:
        tempfile.tempdir = self._tempdir
        for name, value in self._env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def put_back_whole(self) -> bool:
        return (tempfile.tempdir == self._tempdir
                and all(os.environ.get(name) == value for name, value in self._env.items()))


def stamp(results: list, verdict: dict, end_epoch: "float | None" = None) -> list:
    """Each JSON object result with ``security.warm_cleanup`` set to ``verdict`` and, when it has
    a ``timings.fn_end_epoch``, that moved to ``end_epoch``, since the cleanup is part of the
    function's time and not of Modal's return; any other result as it was."""
    out = []
    for r in results:
        parsed = None
        if isinstance(r, (str, bytes)):
            try:
                parsed = json.loads(r)
            except ValueError:
                pass
        if not isinstance(parsed, dict):
            out.append(r)
            continue
        security = parsed.get("security")
        if not isinstance(security, dict):
            security = parsed["security"] = {}
        security["warm_cleanup"] = dict(verdict)
        timings = parsed.get("timings")
        if end_epoch is not None and isinstance(timings, dict) and "fn_end_epoch" in timings:
            timings["fn_end_epoch"] = round(end_epoch, 4)
        out.append(json.dumps(parsed))
    return out


def refuse_version(payloads_json, asked) -> list:
    """One reply per item of a call whose router asked for cleanup version ``asked``, which is not
    this build's VERSION. Nothing ran, and the replies carry no cleanup verdict, so the router runs
    the profile single-use instead (_gpu_client.trusted_profile_batch_on_modal_gpu). Past a few
    items, the items after the first carry only the code (_gpu_cancel.one_per_item). A direct
    caller may send any value, so the reply shows at most 40 characters of it, written by reprlib
    (which cuts a long string or container before it writes it), and names by its type a value
    whose repr raises, such as an int past Python's digit limit."""
    import reprlib
    try:
        shown = reprlib.repr(asked)
    except Exception:  # noqa: BLE001 - the refusal must leave, whatever the value
        shown = f"<{type(asked).__name__}>"
    if len(shown) > 40:
        shown = shown[:37] + "..."
    error = (f"this warm container's profile cleanup is version {VERSION}, not the {shown} the "
             "router asked for, so nothing ran here")
    return _gpu_cancel.one_per_item(payloads_json, {"ok": False, "code": "warm_guard_version",
                                                    "error": error, "timings": {}})


@dataclass(frozen=True)
class Look:
    """What one look saw: the processes on the GPU and the live ones, each as (pid, start time),
    a GPU process that /proc does not show with None for its start time; the shared temp entries
    with their signatures (the private temp dir itself among them, but nothing inside it); and
    the clock settings."""
    gpu: frozenset
    live: frozenset
    entries: dict
    clocks: dict


class ProfileGuard:
    """The cleanup around each profile batch on a warm container, and the check that nothing of
    the batch is left (module docstring).

    Every read is a plain callable, so a test drives the same steps over fakes: ``gpu_pids()``
    returns a set of process ids, ``live_processes()`` a set of (pid, start time)
    (:func:`proc_live_processes`), ``clock_state()`` the clock settings by GPU
    (:func:`nvml_clock_state`), and each raises when it cannot read. ``dirs`` are the shared temp
    directories (:func:`temp_dirs`), resolved, which the looks scan. ``private_parent``, one of
    them, is where each batch's private temp dir is made."""

    def __init__(self, *, gpu_pids, live_processes, clock_state, dirs, private_parent,
                 settle_s: float = SETTLE_S, max_entries: int = MAX_ENTRIES,
                 clock=time.monotonic, sleep=time.sleep):
        if private_parent not in dirs:
            raise ValueError(f"the private temp dirs' parent {private_parent} is not one of the "
                             f"temp dirs the looks scan ({sorted(dirs)})")
        self._gpu_pids, self._live_processes = gpu_pids, live_processes
        self._clock_state = clock_state
        self._dirs = frozenset(dirs)
        self._private_parent = private_parent
        self.settle_s, self.max_entries = settle_s, max_entries
        self._clock, self._sleep = clock, sleep

    def _processes(self) -> tuple:
        """(GPU processes, live processes), each as a set of (pid, start time). NVML gives only
        ids, so a GPU process takes the start time its id has in /proc, or None without one."""
        live = frozenset(self._live_processes())
        starts = dict(live)
        return frozenset((pid, starts.get(pid)) for pid in self._gpu_pids()), live

    def look(self, private: str) -> Look:
        gpu, live = self._processes()
        return Look(gpu=gpu, live=live, entries=self._shared_entries(private),
                    clocks=self._clock_state())

    def _shared_entries(self, private: str) -> dict:
        return temp_entries(self._dirs, self.max_entries, skip={private})

    def run(self, batch, *, retire, pool=None) -> list:
        """``batch()``'s results, each stamped with how the cleanup went
        (``security.warm_cleanup``), with the batch's temp files in a private temp dir, the
        cleanup around the batch, and ``pool``'s refills held. A cleanup that finds anything, or
        cannot look, calls ``retire(why)``. A batch that raises is cleaned up and checked the same
        way before its exception goes on. Anything that interrupts the steps after the batch
        (Modal's InputCancellation is a BaseException, and it can land on any line) retires the
        container before it goes on, so every way out after the batch started either cleaned and
        checked or retired. Without a private temp dir or a look before, the batch still runs,
        with the container's own temp dir, and the container retires."""
        t0 = self._clock()
        problems: list = []
        held = pool.hold_refills() if pool is not None else contextlib.nullcontext()
        with held:
            private = before = None
            ready = _ready_sockets(pool)
            try:
                private = os.path.realpath(
                    tempfile.mkdtemp(prefix=PRIVATE_PREFIX, dir=self._private_parent))
                before = self.look(private)
            except Exception as exc:  # noqa: BLE001 - no look before, no check after: retire
                problems.append(f"the look before the batch failed ({_short(exc)})")
            temp_vars = TempVars()
            t_batch = self._clock()
            try:
                if private is not None:
                    temp_vars.point_at(private)
                results = batch()
            finally:
                try:
                    temp_vars.put_back()
                    batch_s = self._clock() - t_batch
                    if not temp_vars.put_back_whole():
                        problems.append(f"the temp variables did not all read as they were "
                                        f"after the batch, so the private temp dir {private} "
                                        f"was kept")
                    elif before is not None:
                        problems += self.clean_and_check(before, private, ready)
                    if problems:
                        retire("; ".join(problems))
                except BaseException as exc:  # noqa: BLE001 - nothing was shown clean
                    problems.append(f"the steps after the batch were interrupted "
                                    f"({_short(exc)})")
                    retire("; ".join(problems))
                    raise
        # s: the guard's own time, the looks and the cleanup, without the batch's
        verdict: dict = {"ok": not problems, "s": round(self._clock() - t0 - batch_s, 3),
                         "version": VERSION}
        if problems:
            verdict["retired"] = _cut("; ".join(problems))
        return stamp(results, verdict, end_epoch=time.time())

    def clean_and_check(self, before: Look, private: str, ready=None) -> list:
        """Wait for the batch's processes to end, check that the shared temp roots are as they
        were, remove the private temp dir ``private`` only then, and look again -> what is left,
        gone or changed, in words; empty when nothing is. ``ready`` is the pool's ready workers
        whose daemon was alive when the hold began (``_ready_sockets``): an entry gone from one's
        socket path may be gone only when the look before saw a socket there, its daemon has
        exited since and its inode is not in the private dir (``_socket_may_go``). Each
        comparison waits up to SOCKET_EXIT_WAIT_S, in all, for such daemons to exit, and one
        that excused a socket and found nothing else scans and compares once more."""
        problems = []
        try:
            if not before.gpu:
                problems.append("NVML lists no GPU process, not even this container's own CUDA "
                                "context, so its list could not show one that a profile left")
            unseen = _pids(p for p in before.gpu if p[1] is None)
            if unseen:
                # host-side ids (another pid namespace), or another tenant's processes: either
                # way its list cannot be matched against this container's own processes
                problems.append(f"NVML lists GPU process(es) {sorted(unseen)} that this "
                                "container's /proc does not show, so its list could not show "
                                "one that a profile left")
            gpu, live = self._settle(before)
            if gpu:
                problems.append(f"GPU process(es) {_pids(gpu)} still held a context "
                                f"{self.settle_s:g} s after the batch")
            if live:
                problems.append(f"process(es) {_pids(live)} that the batch started still ran "
                                f"{self.settle_s:g} s after it")
            # A file from before moved into the private dir is gone from its shared root, so the
            # roots are compared before the private dir is removed, and with anything left, gone
            # or changed it stays whole for the retired container.
            ready = ready or {}

            def compare(earlier: dict, scan) -> list:
                # The excuse is asked of each entry gone after the scan, so a daemon that exits
                # between the settle and a scan still has its socket excused, and the waits for
                # those daemons to exit share one SOCKET_EXIT_WAIT_S. An exiting daemon can change
                # a shared entry after the scan, so a clean comparison that excused a socket scans
                # once more, with those daemons gone, and compares again with only those sockets
                # excused.
                entries, excused = scan(), set()
                deadline = self._clock() + SOCKET_EXIT_WAIT_S

                def may_go(path):
                    wait_s = max(0.0, deadline - self._clock())
                    ok = _socket_may_go(path, before.entries, ready, private, wait_s)
                    if ok:
                        excused.add(path)
                    return ok
                found = differences(earlier, entries, may_go)
                if found or not excused:
                    return found
                return differences(earlier, scan(), lambda path: path in excused)
            problems += compare(before.entries, lambda: self._shared_entries(private))
            if gpu or live:
                # a process of the batch could still move files about, so nothing is removed
                # while one is there
                problems.append(f"so the private temp dir {private} was kept")
            elif problems:
                problems.append(f"so the private temp dir {private} was kept, with all in it")
            else:
                gone = remove_private(private, before.entries[private])
                if gone is not None:
                    problems.append(gone)
                else:
                    after = {p: s for p, s in before.entries.items() if p != private}
                    problems += compare(after, lambda: temp_entries(self._dirs, self.max_entries))
            problems += clock_changes(before.clocks, self._clock_state())
        except Exception as exc:  # noqa: BLE001 - a look that fails proves nothing: retire
            problems.append(f"the look after the batch failed ({_short(exc)})")
        return problems

    def _settle(self, before: Look) -> tuple:
        """The GPU and live processes the batch started that are still there, once they are all
        gone or SETTLE_S has passed. A process is known by (pid, start time), so one that reuses
        the id of a process from before is still the batch's."""
        deadline = self._clock() + self.settle_s
        while True:
            gpu, live = self._processes()
            gpu, live = gpu - before.gpu, live - before.live
            if not (gpu or live) or self._clock() >= deadline:
                return gpu, live
            self._sleep(_SETTLE_POLL_S)


class Retirement:
    """A warm container's one-way switch. Once ``retire`` is called, ``refusal`` refuses every
    later input, and the container asks Modal to stop it, again at each refused input for as long
    as the request has not gone through. ``stop()`` sends the request."""

    def __init__(self, stop, log=_stderr):
        self._stop, self._log = stop, log
        self._lock = threading.Lock()
        self.why = None
        self._stop_sent = False

    def retire(self, why: str) -> None:
        with self._lock:
            first = self.why is None
            if first:
                self.why = _cut(why)
        if first:
            self._log(f"[trusted_gpu] retired after a profile: {self.why}; this container takes "
                      "no other input")
        self._ask_stop()

    def refusal(self, payloads_json) -> "list | None":
        """One refusal per item once the container is retired, else None."""
        with self._lock:
            why = self.why
        if why is None:
            return None
        self._log(f"[trusted_gpu] refused an input: this container was retired after a profile "
                  f"({why})")
        self._ask_stop()
        # The reason stays in this log and in the retiring profile's own result: this input may
        # be another caller's, and the reason names the earlier profile's leftovers.
        return _gpu_cancel.refused(
            payloads_json, "the warm GPU container it reached was retired after an earlier "
                           "profile", retired=True)

    def _ask_stop(self) -> None:
        with self._lock:
            if self._stop_sent:
                return
            self._stop_sent = True
        try:
            self._stop()
        except BaseException as exc:  # noqa: BLE001 - the refusals hold; a later input asks again
            with self._lock:
                self._stop_sent = False
            if not isinstance(exc, Exception):
                raise                    # a cancellation (InputCancellation, CancelledError) goes on
            self._log(f"[trusted_gpu] the stop request after the retirement failed "
                      f"({_short(exc)}); every input is still refused")


def container_guard() -> ProfileGuard:
    """The guard a TrustedGpu container uses: NVML through the run path's one initialised pynvml
    (kernelbox._run_gpu, under its lock), this container's /proc, its temp roots, and its own temp
    dir as the private temp dirs' parent. It reads nothing until its first batch."""
    def nvml(read):
        from . import _run_gpu
        with _run_gpu._NVML_LOCK:
            lib = _run_gpu._nvml_lib()
            if lib is None:
                raise RuntimeError(f"NVML is unavailable ({_run_gpu._NVML['unavailable']})")
            return read(lib)
    return ProfileGuard(
        gpu_pids=lambda: nvml(nvml_compute_pids), live_processes=proc_live_processes,
        clock_state=lambda: nvml(nvml_clock_state), dirs=temp_dirs(),
        private_parent=os.path.realpath(tempfile.gettempdir()))
