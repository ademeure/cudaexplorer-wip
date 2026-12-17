"""Host-wide exclusion for live NVIDIA performance-counter sessions.

The root-owned files contain no data and are never replaced or removed. Administrators may provision
/run/lock/kernelgod-profiler; root GPU containers can provision it directly. Without usable
locks, profiling continues and the administrator gets a host capability notice.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import signal
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time

LOCK_DIR = Path('/run/lock/kernelgod-profiler')
WAIT_S = 120.0
_UUID = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')


# Run in the profiler's actual child environment: the worker's allowlist can change CUDA's
# visible devices and order. ctypes keeps the probe independent of Python CUDA packages.
_DEVICE_PROBE = """
import ctypes, json, sys, uuid
cu = ctypes.CDLL('libcuda.so.1')
nvml = ctypes.CDLL('libnvidia-ml.so.1')
def check(code, api='CUDA'):
    if code:
        raise RuntimeError(api + ' GPU identity probe failed with code ' + str(code))
check(cu.cuInit(0))
count = ctypes.c_int()
check(cu.cuDeviceGetCount(ctypes.byref(count)))
if not count.value:
    raise RuntimeError('No GPU is visible to the profiler.')
physical = []
check(nvml.nvmlInit_v2(), 'NVML')
try:
    for ordinal in range(count.value if sys.argv[1] == 'all' else 1):
        dev, raw = ctypes.c_int(), (ctypes.c_ubyte * 16)()
        check(cu.cuDeviceGet(ctypes.byref(dev), ordinal))
        check(cu.cuDeviceGetUuid_v2(ctypes.byref(raw), dev))
        selected = str(uuid.UUID(bytes=bytes(raw)))
        handle = ctypes.c_void_p()
        # CUDA v2 names the selected compute instance on MIG. NVML accepts its MIG UUID,
        # then resolves that instance's parent; ordinary devices keep their physical handle.
        for prefix in ('GPU-', 'MIG-'):
            code = nvml.nvmlDeviceGetHandleByUUID((prefix + selected).encode(), ctypes.byref(handle))
            if code == 0:
                break
        check(code, 'NVML')
        name = ctypes.create_string_buffer(96)
        check(nvml.nvmlDeviceGetUUID(handle, name, len(name)), 'NVML')
        if name.value.startswith(b'MIG-'):
            parent = ctypes.c_void_p()
            check(nvml.nvmlDeviceGetDeviceHandleFromMigDeviceHandle(handle, ctypes.byref(parent)), 'NVML')
            check(nvml.nvmlDeviceGetUUID(parent, name, len(name)), 'NVML')
        physical.append(name.value.decode())
finally:
    nvml.nvmlShutdown()
print(json.dumps(physical))
"""


def gpu_uuids(*, all_visible=False, env=None, sudo=False):
    """Physical UUIDs selected by the exact environment and privilege wrapper NCU will use."""
    import json
    prefix = ['sudo', '-n'] if sudo else []
    try:
        probe = subprocess.run([*prefix, sys.executable, '-I', '-c', _DEVICE_PROBE,
                                'all' if all_visible else 'first'], env=env, check=True,
                               capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('Cannot identify the physical GPU for profiling. The NVIDIA driver '
                           'and its device inventory must be available to the profiler.') from exc
    uuids = json.loads(probe.stdout)
    if not isinstance(uuids, list) or any(not isinstance(u, str) or not _UUID.fullmatch(u) for u in uuids):
        raise RuntimeError('Cannot identify the physical GPU for the profiler lock.')
    if not uuids:
        raise RuntimeError('No GPU is visible to the profiler.')
    return sorted(set(uuids))


def _open_lock(uuid):
    if not _UUID.fullmatch(uuid):
        raise ValueError('The profiler lock requires a physical GPU UUID.')
    path = LOCK_DIR / (uuid.lower() + '.lock')
    try:
        if os.geteuid() == 0:
            LOCK_DIR.mkdir(mode=0o755, parents=True, exist_ok=True)
            try:
                made = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDONLY | os.O_NOFOLLOW, 0o644)
            except FileExistsError:
                pass
            else:
                os.fchmod(made, 0o644)
                os.close(made)
        parent = LOCK_DIR.stat()
        if parent.st_uid != 0 or parent.st_mode & 0o022:
            raise RuntimeError('The GPU profiler lock directory must be owned by root and writable only by root.')
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise RuntimeError('The GPU profiler lock is unavailable. The host administrator must '
                           'install the shared profiler locks for this GPU.') from exc
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1
            or info.st_size or info.st_mode & 0o022):
        os.close(fd)
        raise RuntimeError('The GPU profiler lock must be an empty, root-owned regular file.')
    return fd


# The scheduler supplies a context manager that lends its slot back while admission waits.
WAIT_SCOPE = contextvars.ContextVar('kbox_profiler_wait_scope',
                                    default=lambda deadline: contextlib.nullcontext())
_status_lock = threading.Lock()
_status = {'available': None, 'reason': 'No profile has checked the shared locks yet.'}
_warned = False


def serialization_status():
    """Host capability for the administrator, never part of a user's profile result."""
    with _status_lock:
        return dict(_status)


def _serialization(available, reason=''):
    global _warned
    with _status_lock:
        _status.update(available=available, reason=reason)
        if not available and not _warned:
            logging.getLogger('kbox.profiler').warning(
                'Cross-instance GPU profiler serialization is unavailable; profiling will '
                'continue without it. %s', reason)
            _warned = True


# Run inside the same privilege wrapper as NCU. The caller can revoke its private admission
# directory even when it cannot signal a root process. No payload bytes live in that directory.
# This supervisor alone owns the locks and releases them only after the process tree is gone.
_SUPERVISOR = r"""
import ctypes, fcntl, json, os, pathlib, signal, subprocess, sys, time
scratch = pathlib.Path(sys.argv[1])
parent = int(sys.argv[2])
paths = json.loads(sys.argv[3])
cmd = sys.argv[4:]
fds = []
child = None
_libc = ctypes.CDLL(None, use_errno=True)
_libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
_libc.prctl.restype = ctypes.c_int
_libc.prctl(36, 1, 0, 0, 0)  # Linux child subreaper: collect orphan grandchildren.
def revoked():
    if not scratch.is_dir() or (scratch / 'cancel').exists():
        return True
    try:
        os.kill(parent, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass
    return False
def release():
    for fd in fds:
        fcntl.flock(fd, fcntl.LOCK_UN)
def acquire():
    try:
        for fd in fds:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        release()
        return False
    return True
def signal_child(sig):
    if child is not None:
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass
try:
    fds = [os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC) for p in paths]
    attempt = 0
    while True:
        # Probe availability while the caller lends its slot and co-tenant lease. Release
        # every probe before announcing readiness, so no shared lock survives a slot wait.
        while True:
            if revoked():
                sys.exit(125)
            if acquire():
                release()
                (scratch / ('ready-' + str(attempt))).mkdir()
                break
            (scratch / ('waiting-' + str(attempt))).mkdir(exist_ok=True)
            time.sleep(0.02)
        request = scratch / ('attempt-' + str(attempt))
        while not request.is_dir():
            if revoked():
                sys.exit(125)
            time.sleep(0.01)
        if revoked():
            sys.exit(125)
        if acquire():
            (scratch / 'acquired').mkdir()
            break
        # Another instance may have taken the lock while the caller resumed its slot.
        (scratch / ('busy-' + str(attempt))).mkdir()
        attempt += 1
    while not (scratch / 'go').is_dir():
        if revoked():
            sys.exit(125)
        time.sleep(0.01)
    if revoked():
        sys.exit(125)
    child = subprocess.Popen(cmd, start_new_session=True)
    while child.poll() is None and not revoked():
        time.sleep(0.02)
    # TERM first, then KILL after a short grace, including descendants of an exited timeout.
    signal_child(signal.SIGTERM)
    until = time.monotonic() + 0.1
    while time.monotonic() < until:
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.01)
    signal_child(signal.SIGKILL)
    result = child.wait()
    # Reclaim adopted children even if a tool detached into another process group. A direct
    # child cannot have its PID reused until this supervisor has reaped it.
    while True:
        adopted = []
        try:
            children = pathlib.Path('/proc/self/task') / str(os.getpid()) / 'children'
            adopted = [int(pid) for pid in children.read_text().split()]
        except (OSError, ValueError):
            # gVisor and kernels without CONFIG_PROC_CHILDREN still expose each PID's stat.
            # These are our unreaped children, so their PIDs cannot be reused while we signal them.
            try:
                entries = list(pathlib.Path('/proc').iterdir())
            except OSError:
                entries = []
            for entry in entries:
                if not entry.name.isdecimal():
                    continue
                try:
                    fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
                    if int(fields[1]) == os.getpid():
                        adopted.append(int(entry.name))
                except (OSError, ValueError, IndexError):
                    continue
        if not adopted:
            break
        for pid in adopted:
            if pid <= 1 or pid == os.getpid():
                raise RuntimeError('Refusing an invalid profiler descendant PID.')
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid in adopted:
            os.waitpid(pid, 0)
    sys.exit(result if result >= 0 else 128 - result)
finally:
    for fd in fds:
        os.close(fd)
"""


def spawn(cmd, *, all_visible=False, cancel_check=None, **kwargs):
    """Wait without a GPU slot, then launch NCU under a cancellable lock supervisor."""
    import json
    from . import _progress
    from ._undead_workers import wait_out_undead_workers
    from ._worker_ipc import PREEMPT_EVENT, WorkerPreemptedError, WorkerStartError
    event = PREEMPT_EVENT.get()

    def cancelled():
        return (event is not None and event.is_set()) or (cancel_check and cancel_check())

    def check_cancelled():
        if cancelled():
            raise WorkerPreemptedError('Cancelled while waiting for the GPU profiler.')

    admission = tempfile.TemporaryDirectory(prefix='kbox-profiler-admission-')
    scratch = Path(admission.name)
    proc = None
    granted = False
    waiting = False
    profiler_waiting = False
    deadline = time.monotonic() + WAIT_S

    def check_wait():
        check_cancelled()
        if time.monotonic() >= deadline:
            raise WorkerStartError(
                f"Timed out after {WAIT_S:g} s waiting for the GPU's profiler or a GPU slot. "
                'Nothing ran; retry profiling shortly.', code='profiler_busy', retryable=True)

    def note_wait():
        nonlocal waiting, profiler_waiting
        waiting = True
        if not profiler_waiting:
            profiler_waiting = True
            _progress.note('profiler_wait', waiting_for="the GPU's profiler")

    def wait_ready(attempt):
        nonlocal profiler_waiting
        while not (scratch / ('ready-' + str(attempt))).is_dir():
            check_wait()
            if (scratch / ('waiting-' + str(attempt))).is_dir():
                note_wait()
            if proc.poll() is not None:
                raise RuntimeError('The GPU profiler launcher exited before admission '
                                   '(exit ' + str(proc.returncode) + ').')
            time.sleep(0.01)
        # A lock lost during local slot admission starts a new profiler wait.
        profiler_waiting = False

    scope = WAIT_SCOPE.get()
    try:
        with scope(deadline) as slot_wait:
            check_wait()
            sudo = cmd[:2] == ['sudo', '-n']
            paths = []
            # A missing or unusable lock installation must not disable an existing profiler.
            try:
                uuids = gpu_uuids(all_visible=all_visible, env=kwargs.get('env'), sudo=sudo)
                for uuid in uuids:
                    os.close(_open_lock(uuid))
                    paths.append(str(LOCK_DIR / (uuid.lower() + '.lock')))
            except (OSError, RuntimeError) as exc:
                paths = []
                _serialization(False, str(exc))
            else:
                _serialization(True)
            check_wait()
            wrapped = (['sudo', '-n'] if sudo else []) + [
                sys.executable, '-I', '-c', _SUPERVISOR, str(scratch), str(os.getpid()),
                json.dumps(paths), *(cmd[2:] if sudo else cmd)]
            proc = subprocess.Popen(wrapped, **kwargs)
            proc._kbox_profiler_cancel = scratch / 'cancel'
            proc.terminate = lambda: stop(proc, signal.SIGTERM)
            proc.kill = lambda: stop(proc, signal.SIGKILL)
            wait_ready(0)
        waiting = waiting or bool(slot_wait and slot_wait['waited'])
        attempt = 0
        while True:
            check_wait()
            # The scheduler owns its slot before the supervisor can take any shared lock.
            (scratch / ('attempt-' + str(attempt))).mkdir()
            while not (scratch / 'acquired').is_dir():
                check_wait()
                if (scratch / ('busy-' + str(attempt))).is_dir():
                    note_wait()
                    break
                if proc.poll() is not None:
                    raise RuntimeError('The GPU profiler launcher exited before admission '
                                       '(exit ' + str(proc.returncode) + ').')
                time.sleep(0.01)
            else:
                break
            with scope(deadline):
                attempt += 1
                wait_ready(attempt)
        # The slot lent above may come back after another run's worker was killed: start no
        # profiled worker beside one that has not exited (_spawn_worker_daemon waited before).
        wait_out_undead_workers()
        check_cancelled()
        (scratch / 'go').mkdir()
        granted = True
        if waiting:
            _progress.note('profiler_acquired')

        def watch():
            try:
                while proc.poll() is None:
                    if event is not None and event.is_set():
                        stop(proc, signal.SIGTERM)
                    time.sleep(0.02)
            finally:
                admission.cleanup()
        threading.Thread(target=watch, daemon=True, name='kbox-profiler-watch').start()
        return proc
    finally:
        if not granted:
            if proc is not None:
                stop(proc, signal.SIGTERM)
                proc.wait(timeout=2)
            admission.cleanup()


def stop(proc, sig=signal.SIGTERM):
    """Revoke this launch. Its privileged supervisor terminates and then kills the tree."""
    if proc.poll() is None:
        try:
            proc._kbox_profiler_cancel.mkdir(exist_ok=True)
        except FileNotFoundError:
            pass
