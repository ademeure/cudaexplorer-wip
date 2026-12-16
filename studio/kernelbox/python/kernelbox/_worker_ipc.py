"""Unix worker framing, SCM_RIGHTS handoff and the sender cubin cache (FNV hashes match the C
daemon). Worker reads honor explicit preemption; planner reads never inherit it. Also the
worker-start errors and the serve's journal line, which torch-free modules share."""
from __future__ import annotations

import contextlib
import contextvars
import ctypes
import os
import socket
import sys
import threading
import time

from kerneltools.knobs import env_float as _env_float


class WorkerPreemptedError(Exception):
    """Caller preemption, not a timeout or kernel failure: the session kills the worker, and
    item envelopes must not absorb it."""


# A retryable start failure's suggested wait (a box short of processes or memory, a race).
WORKER_START_RETRY_AFTER_S = 10

# A worker confines itself with a Landlock rule set once it is ready to serve (src/confine.c). CONFINE_ENV
# says how: "off", "on" (it goes on unconfined where the kernel cannot apply the rule set) or "required"
# (it does not start without it: it exits with CONFINE_REFUSED_EXIT, confine.h KBOX_EXIT_CONFINE_REFUSED,
# after a stderr line that starts with CONFINE_REFUSED_SAID). _confine_word picks the word of each spawn. A
# worker under ncu or compute-sanitizer gets the same word, which the exec wrapper the tool starts under obeys
# too (confine.c kbox_confine_exec), with the same exit status and line. They live here, with no torch,
# because a storeless server asks for "required" as it starts (storeless.start), and its start imports
# neither torch nor the GPU's driver.
CONFINE_ENV = "KBOX_WORKER_CONFINE"
CONFINE_REFUSED_EXIT = 77
CONFINE_REFUSED_SAID = "[worker] refused, confinement_unavailable:"
# the word of a spawn whose server environment gave none: "required" once storeless.start ran
# (require_confinement), else "on"
_confine_default = "on"


def require_confinement() -> None:
    """Every worker this process starts from now on runs under its rule set or does not start, unless the
    server's environment says exactly "on" or "off". Only a storeless server asks this (storeless.start),
    so a server on Modal, whose sandbox has no Landlock, never starts a worker that refuses for want of it."""
    global _confine_default
    _confine_default = "required"


def _confine_word(asked) -> str:
    """The KBOX_WORKER_CONFINE word of one spawn, a worker's under ncu or compute-sanitizer included, from
    the server environment's ``asked``: the exact word "on" or "off" where it gave one, else
    _confine_default. Any other word, "required" included, reads as the default, so only
    require_confinement ever makes a worker's word "required"."""
    if asked in ("on", "off"):
        return asked
    return _confine_default


# What a parent reads from a worker binary before it starts or trusts one (_worker_marks). It lives here, with
# no torch, because the person check on the server's event loop reads it too (mcp/sched.py,
# person_kernels_stay_on_device).
# - A protocol-21 worker (a release swap's other half) has the line every kbox worker with a hello prints, and
#   neither kbox_worker_daemon.c's kbox_worker_protocol_mark nor the --fd flag. The first protocol-22 builds (the
#   KernelBox v2 branch before the mark) know --fd and speak 22, so they count as current.
# - A worker built before the exec wrapper has no --confine-exec flag either, and a wrapper command would start it
#   as a plain worker on the tool's own --sock, with no tool.
# - A worker that turns the driver's HMM off for its own process, and runs a kernel only once the driver confirms
#   it on every UVM file it holds (src/worker/worker_uvm.c), carries kbox_worker_hmm_switch_mark.
_PROTOCOL_MARK = b"kbox-worker-protocol="
_WORKER_LINE = b"[worker] handshake: "
_FD_FLAG = b"--fd\x00"
_CONFINE_EXEC_FLAG = b"--confine-exec\x00"
_HMM_SWITCH_MARK = b"kbox-worker-hmm-switch=1"
_MARKS: dict = {}


def _worker_marks(daemon_bin) -> tuple:
    """``(speaks v21 only, has the exec wrapper, turns HMM off for itself)`` for the worker binary ``daemon_bin``,
    read once for each version of the file. An unreadable file reads as a current worker, which starts the usual
    way, and the third is None for it: unknown, so never trusted with a person's kernel where the driver's HMM is
    on."""
    try:
        st = os.stat(daemon_bin)
        key = (daemon_bin, st.st_ino, st.st_size, st.st_mtime_ns)
        if key not in _MARKS:
            with open(daemon_bin, "rb") as f:
                data = f.read()
            _MARKS[key] = (_WORKER_LINE in data and _PROTOCOL_MARK not in data and _FD_FLAG not in data,
                           _CONFINE_EXEC_FLAG in data, _HMM_SWITCH_MARK in data)
        return _MARKS[key]
    except OSError:
        return False, True, None


# The operator's setting under which a worker runs kernels where a kernel reaches its host memory, for a box that
# runs only its owner's kernels. The spawner passes it on to each worker (_worker_spawn._worker_spawn_env).
PAGEABLE_ACCESS_ENV = "KBOX_WORKER_PAGEABLE_ACCESS"


def _pageable_access_allowed() -> bool:
    """Whether the operator has set PAGEABLE_ACCESS_ENV to ``allow`` in this server's environment."""
    return os.environ.get(PAGEABLE_ACCESS_ENV) == "allow"


# Whether this server has started, or begun to start, a worker from a binary without that switch (or one it could not
# read). The spawner sets it as it reads the binary's marks (_spawn_worker_daemon), before the start and whether or
# not the start then succeeds, so a person's check made meanwhile sees it too. From then until the server restarts,
# the person rule (mcp/sched.py) runs no person's kernel on a GPU with HMM on, because a pool may still hold such a
# worker after the binary on disk has gained the switch.
_STARTED_WITHOUT_SWITCH = False


def _note_started_without_switch() -> None:
    global _STARTED_WITHOUT_SWITCH
    _STARTED_WITHOUT_SWITCH = True


def _started_without_switch() -> bool:
    return _STARTED_WITHOUT_SWITCH


class WorkerStartError(RuntimeError):
    """Infrastructure startup failure: nothing ran. ``code`` names timeout, early exit,
    spawn, connect or handshake; ``retryable``/``retry_after_s`` guide retries (126/127
    binary failures are not retryable). ``spawn_s`` is how long the spawn waited, when known."""

    _kbox_worker_start_error = True

    def __init__(self, message: str, *, code: str, retryable: bool = True,
                 retry_after_s: "float | None" = WORKER_START_RETRY_AFTER_S,
                 spawn_s: "float | None" = None):
        super().__init__(message)
        self.code = code
        self.retryable = bool(retryable)
        self.retry_after_s = retry_after_s if self.retryable else None
        self.spawn_s = spawn_s

    def __reduce__(self):
        # pickle and deepcopy rebuild through __init__, which requires ``code``.
        return (_rebuild_worker_start_error,
                (str(self), self.code, self.retryable, self.retry_after_s, self.spawn_s))


def _rebuild_worker_start_error(message, code, retryable, retry_after_s, spawn_s=None):
    return WorkerStartError(message, code=code, retryable=retryable,
                            retry_after_s=retry_after_s, spawn_s=spawn_s)


def _start_error(why: str, code: str, retryable: bool = True, detail: str = "", *,
                 spawn_s=None) -> WorkerStartError:
    """A worker-start failure, led by the sentence every one shares: infrastructure, nothing ran,
    and whether a retry helps."""
    advice = (f"Retry in {WORKER_START_RETRY_AFTER_S} s." if retryable else
              "A plain retry will not help until the host is fixed.")
    return WorkerStartError(f"the GPU worker process did not start: {why}. Nothing ran; "
                            f"this is not a problem with your kernel. {advice}{detail}",
                            code=code, retryable=retryable, spawn_s=spawn_s)


def _say(msg):
    """One line in the serve's journal (its stderr)."""
    with contextlib.suppress(Exception):        # stderr may be gone at shutdown
        print(f"[kbox] {msg}", file=sys.stderr, flush=True)


def infra_error_fields(exc: BaseException) -> dict:
    """The envelope fields for an infrastructure failure (:class:`WorkerStartError`); {}
    otherwise, so a kernel's own failure keeps its shape."""
    from kernelbox.failures import failure_from_exception
    return failure_from_exception(exc).to_infra_fields()


# The MCP dispatch installs a ``threading.Event`` here; worker reads then raise
# ``WorkerPreemptedError`` once it is set.
PREEMPT_EVENT: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_preempt_event", default=None)
_PREEMPT_POLL_S = 0.1


def _default_kernel_timeout_s():
    """How long a worker read waits for a run whose caller named no timeout: KBOX_KERNEL_TIMEOUT_S,
    0.75 s by default (shared hosts may delay replies past it), at most 120 s. It lives here, in a
    module that never imports torch, because the MCP server reads it on its event loop
    (sched._hold_person_launches), where the worker spawner's import of torch froze every caller
   ."""
    return _env_float("KBOX_KERNEL_TIMEOUT_S", 0.75,
                      low=0.0, low_exclusive=True,
                      high=120.0, high_mode="clamp")


_FNV_MEMO: dict = {}
_FNV_MEMO_MAX_BYTES = 64 << 20  # all entries together
_FNV_OFFSET = 0xcbf29ce484222325
_FNV_PRIME = 0x100000001b3
_MASK64 = 0xFFFFFFFFFFFFFFFF
try:
    from rsi_core import forksafe as _forksafe
    _FNV_NATIVE_LOCK = _forksafe.fresh(threading.Lock())
except Exception:
    _FNV_NATIVE_LOCK = threading.Lock()
_FNV_NATIVE = False  # False = unprobed, None = unavailable, callable = native C fn
_FNV_NATIVE_KEY = ""  # "" = default auto-discovery, else last validated KBOX_SEEDMIX_LIB path


def _py_fnv1a(data) -> int:
    h = _FNV_OFFSET
    for b in data:
        h = ((h ^ b) * _FNV_PRIME) & _MASK64
    return h


def _load_seedmix_symbol(path: str):
    """Load and self-check ``kbox_fnv1a64`` from ``path``; raises RuntimeError on failure."""
    if not os.path.isfile(path):
        raise RuntimeError(f"library file does not exist: {path!r}")
    try:
        lib = ctypes.CDLL(path)
        fn = lib.kbox_fnv1a64
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_uint64
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"failed to load kbox_fnv1a64 from {path!r}: {exc}") from exc
    probe = b"\x00a\xffhello"
    got = int(fn(ctypes.c_char_p(probe), len(probe)))
    want = _py_fnv1a(probe)
    if got != want:
        raise RuntimeError(f"kbox_fnv1a64 self-check failed in {path!r}: {got:#x} != {want:#x}")
    return fn


def _load_native_fnv1a():
    """Load and self-check ``kbox_fnv1a64`` from libkbox_seedmix.so, or None on fallback.

    An explicit ``KBOX_SEEDMIX_LIB`` override refuses missing/invalid libraries rather than
    silently falling back to Python (Cross-Unit Rule 2).
    """
    global _FNV_NATIVE, _FNV_NATIVE_KEY
    override = os.environ.get("KBOX_SEEDMIX_LIB") or ""
    if override:
        with _FNV_NATIVE_LOCK:
            if _FNV_NATIVE not in (False, None) and _FNV_NATIVE_KEY == override:
                return _FNV_NATIVE
            try:
                fn = _load_seedmix_symbol(override)
            except RuntimeError as exc:
                raise RuntimeError(f"KBOX_SEEDMIX_LIB={override!r} is unusable: {exc}") from exc
            _FNV_NATIVE = fn
            _FNV_NATIVE_KEY = override
            return fn
    with _FNV_NATIVE_LOCK:
        if _FNV_NATIVE is not False and _FNV_NATIVE_KEY == "":
            return _FNV_NATIVE
        candidates = []
        try:
            from kerneltools import data_files
            candidates.append(os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(data_files.__file__)))),
                "build", "lib", "libkbox_seedmix.so"))
        except Exception:
            pass
        for path in candidates:
            if not path:
                continue
            try:
                fn = _load_seedmix_symbol(path)
                _FNV_NATIVE = fn
                _FNV_NATIVE_KEY = ""
                return fn
            except RuntimeError:
                continue
        _FNV_NATIVE = None
        _FNV_NATIVE_KEY = ""
        return None


def _fnv1a_unmemoized(data) -> int:
    fn = _load_native_fnv1a()
    if fn is not None:
        if isinstance(data, bytes):
            n = len(data)
            return _FNV_OFFSET if n == 0 else int(fn(ctypes.c_char_p(data), n))
        if isinstance(data, bytearray):
            n = len(data)
            if n == 0:
                return _FNV_OFFSET
            buf = (ctypes.c_char * n).from_buffer(data)
            return int(fn(ctypes.addressof(buf), n))
        if isinstance(data, memoryview):
            n = data.nbytes
            if n == 0:
                return _FNV_OFFSET
            if data.c_contiguous and data.itemsize == 1 and data.format == "B" and not data.readonly:
                buf = (ctypes.c_char * n).from_buffer(data)
                return int(fn(ctypes.addressof(buf), n))
            if data.format == "B":
                raw = data.tobytes()
                return int(fn(ctypes.c_char_p(raw), len(raw)))
    return _py_fnv1a(data)


def _fnv1a(data) -> int:
    """FNV-1a 64, byte-identical to the C worker; bytes memoized by value (32 entries, 64 MiB)."""
    key = data if isinstance(data, bytes) and len(data) <= _FNV_MEMO_MAX_BYTES else None
    if key is not None:
        got = _FNV_MEMO.get(key)
        if got is not None:
            return got
    h = _fnv1a_unmemoized(data)
    if key is not None:
        if (len(_FNV_MEMO) >= 32 or sum(map(len, _FNV_MEMO)) + len(key)
                > _FNV_MEMO_MAX_BYTES):
            _FNV_MEMO.clear()
        _FNV_MEMO[key] = h
    return h


# Smaller than the worker's 64-slot cache, so a sender hit means the worker still has it.
_SENDER_CACHE_SIZE = 32


class _SenderCache:
    __slots__ = ('_order',)

    def __init__(self):
        self._order = []

    def contains(self, h):
        try:
            self._order.remove(h)
            self._order.append(h)
            return True
        except ValueError:
            return False

    def insert(self, h):
        try:
            self._order.remove(h)
        except ValueError:
            pass
        self._order.append(h)
        if len(self._order) > _SENDER_CACHE_SIZE:
            self._order.pop(0)

    def clear(self):
        self._order.clear()


def _ipc_send_all(sock, data):
    mv = memoryview(data)
    sent = 0
    while sent < len(mv):
        n = sock.send(mv[sent:])
        if n == 0:
            raise ConnectionError("Socket closed during send")
        sent += n


def _ipc_recv_all(sock, nbytes):
    return _receive_exact(sock, nbytes, event=PREEMPT_EVENT.get())


def _ipc_recv_all_preemptible(sock, nbytes, evt):
    """A worker read with explicit preemption (compatibility entry)."""
    return _receive_exact(sock, nbytes, event=evt)


def _receive_exact(sock, nbytes, *, event=None, disconnected=ConnectionError,
                   message="Socket closed during recv", preallocate=True, deadline=None):
    """The one exact-read owner for worker and planner frames. An explicit event adds a total
    watchdog and sliced preemption, restoring the timeout on exit; otherwise the socket's own
    timeout applies. ``deadline`` (a ``time.monotonic()`` time) holds every receive of the
    read to it together, so bytes that trickle in cannot stretch it, and a read past it raises
    ``socket.timeout``. Planners supply their disconnect error and never inherit the worker's
    ContextVar, and read incrementally rather than reserving a whole advertised frame."""
    buf = bytearray(nbytes if preallocate else 0)
    mv = memoryview(buf) if preallocate else None
    received = 0
    held = event is not None or deadline is not None
    total = sock.gettimeout() if held else None
    if deadline is None and event is not None and total is not None:
        deadline = time.monotonic() + total
    try:
        while received < nbytes:
            if event is not None and event.is_set():
                raise WorkerPreemptedError("preempted while waiting on the worker")
            remaining = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise socket.timeout("timed out")
            if event is not None:
                sock.settimeout(_PREEMPT_POLL_S if remaining is None
                                else min(_PREEMPT_POLL_S, remaining))
            elif remaining is not None:
                sock.settimeout(remaining)
            try:
                if preallocate:
                    n = sock.recv_into(mv[received:])
                else:
                    chunk = sock.recv(nbytes - received)
                    n = len(chunk)
                    buf.extend(chunk)
            except socket.timeout:
                if not held:
                    raise
                continue            # the loop's head checks the deadline and the event
            if n == 0:
                raise disconnected(message)
            received += n
        return bytes(buf)
    finally:
        if held:
            sock.settimeout(total)


def _ipc_send_fd(sock, fd):
    """Send a file descriptor over SCM_RIGHTS, as the C ipc_send_fd. The kernel refuses the send
    once the Unix user's descriptors in flight pass this process's soft open-file limit, and on a
    box that serves people one of them can hold that count above the default 1,024, so
    the send goes out under the hard limit (rsi_core.fdpull.send_fds_checked)."""
    from rsi_core import fdpull
    fdpull.send_fds_checked(sock, [b'F'], [fd])


def _ipc_send_fds(sock, fds):
    """Send one or more file descriptors over SCM_RIGHTS, batched in chunks up to _IPC_FD_BATCH_MAX."""
    from rsi_core import fdpull
    from ._worker_proto_gen import _IPC_FD_BATCH_MAX
    seq = list(fds)
    if not seq:
        return
    for i in range(0, len(seq), _IPC_FD_BATCH_MAX):
        chunk = seq[i:i + _IPC_FD_BATCH_MAX]
        fdpull.send_fds_checked(sock, [b'F'], chunk)


def _ipc_send_and_close_fds(sock, unsent_fds, *, batch_cap: bool | None = None,
                            send_fd_fn=None, send_fds_fn=None):
    """Send ``unsent_fds`` over SCM_RIGHTS (batched when supported) and close each sent fd.

    Mutates ``unsent_fds`` in place so a caller's ``finally`` handler closes only descriptors that
    were not sent. If a chunk fails partway through, remaining unsent descriptors stay in
    ``unsent_fds`` for the caller to close safely."""
    if not unsent_fds:
        return
    if send_fd_fn is None:
        send_fd_fn = _ipc_send_fd
    if send_fds_fn is None:
        send_fds_fn = _ipc_send_fds
    if batch_cap is None:
        from ._worker_proto import _WORKER_CAP_BATCH_SCM_RIGHTS, worker_caps
        batch_cap = bool(worker_caps(sock) & _WORKER_CAP_BATCH_SCM_RIGHTS)
    from ._worker_proto_gen import _IPC_FD_BATCH_MAX
    while unsent_fds:
        if not batch_cap or len(unsent_fds) == 1:
            fd = unsent_fds[0]
            send_fd_fn(sock, fd)
            unsent_fds.pop(0)
            os.close(fd)
        else:
            chunk = unsent_fds[:_IPC_FD_BATCH_MAX]
            send_fds_fn(sock, chunk)
            for _ in range(len(chunk)):
                fd = unsent_fds.pop(0)
                os.close(fd)
