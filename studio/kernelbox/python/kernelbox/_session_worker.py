"""A KernelSession's worker process: start, adopt, stop, salvage hooks and exec_side."""
from __future__ import annotations

import atexit
import contextlib
import os
import re
import socket
import subprocess
import sys
import time

from ._bench_format import WorkerTimeoutError
from ._display import _DIM, _log
from ._session_state import WORKER_STATE_ATTRS, _StateSlot, _WorkerTransport, bind_state
from .run_sanitizer import WORKER_SHUTDOWN_S
from ._worker_ipc import WorkerPreemptedError, WorkerStartError, _ipc_send_all
from ._worker_proto import (
    WORKER_STATUS_PAGEABLE_ACCESS, WORKER_STATUS_TIMEOUT, _WORKER_SHUTDOWN_N, _handshake,
    _pack_worker_cfg, worker_caps,
)
from ._undead_workers import note_undead_worker, reap_killed_worker, wait_out_undead_workers
from ._worker_spawn import (
    FURTHER_GPU_REFUSED, PAGEABLE_ACCESS_SAID, PAGEABLE_ACCESS_UNKNOWN, PAGEABLE_UNKNOWN_SAID,
    _WORKER_KILL_WAIT_S, _WorkerHandle, _kill_worker_group, _pageable_refusal, _say,
    _sock_dir_error, _spawn_worker_daemon, _stderr_so_far, _verify_peer_cred, fits_path,
    unlink_worker_files,
)

# An exec_side worker's line in its fits file (worker_launch_attrs.c exec_fits_flush): a cluster
# shape that fits its green context, written outside every timed span before the request's reply
_CLUSTER_FIT = re.compile(
    r"cluster (\d+)x(\d+)x(\d+) block (\d+)x(\d+)x(\d+) smem (\d+) "
    r"max_active_clusters (\d+) sm_count (\d+)$")
# ... and its refusal, on stderr, of a cluster that fits nowhere there
EXEC_SIDE_CLUSTER = "exec_side_cluster"
# The worker's refusal, on stderr, of a cooperative cluster grid with more clusters than the GPU holds
# at once (worker_launch_attrs.c cluster_coresidency_check), which would hang
CLUSTER_CORESIDENCY = "cluster_coresidency"
# the worker's named refusals, by the code each line starts with
_NAMED_REFUSALS = (EXEC_SIDE_CLUSTER, CLUSTER_CORESIDENCY)
# How each line the drain returns as a refusal starts: a named one, or the worker's refusal of a
# GPU over the host's memory (cuda_check.c cu_device_memory_only), which names that GPU: a further
# GPU of an arena setup, or the first GPU again at a context reset. Where a further GPU's driver
# says a kernel reaches host memory, the reply's status says so too (status_error). Where the
# driver does not answer, the reply is a plain failure and the line alone carries the code
# (_handle_worker_status_error)
_REFUSAL_STARTS = (*(f"[worker] {code}:" for code in _NAMED_REFUSALS),
                   PAGEABLE_ACCESS_SAID, PAGEABLE_UNKNOWN_SAID)
# How the worker's line starts when a kernel missed its deadline (worker_sync.c wait_stream_poll).
# The worker then resets its context. A reset that works replies WORKER_STATUS_TIMEOUT, and one
# that fails replies as to any failure, so there this line alone says a deadline passed
_DEADLINE_SAID = "[worker] Stream sync timeout after "
# How the worker's refusal of a placed buffer at BIND_LAYOUT starts on stderr (worker_arena.c:
# "placed slot N: <why>", or "placed buffers not detached: <why>"). The line names slots, counts and
# GPUs, nothing of the user's kernel.
PLACED_REFUSAL = "[worker] placed "
# The worker's stderr lines, each a whole line, when it cannot reset its CUDA context
# (worker_arena.c context_reset). After a failed stream wait the reset runs before the reply,
# so the line is drained with it. After a failed PHASED run the reset runs after the ERROR record,
# and the session stops that worker before it drains stderr, so the phased error says it in its own
# words (_session_phased._reset_words). Either line ends the worker: a one-GPU worker's handler
# returns -1 and the worker exits after its reply, and a multi-GPU session stops its worker on any
# failure.
_CONTEXT_LOST = ("[worker] Failed to recreate CUDA context",
                 "[worker] multi-GPU context fault requires a fresh worker")
# What the failed run's error then says, so the cold start of the next run is explained
_WORKER_REPLACED = ("the worker could not reset its CUDA context after this error, so it exits and "
                    "a new worker takes its place")


def status_error(status, message) -> RuntimeError:
    """The exception for a failed worker reply: a :class:`WorkerTimeoutError` when the worker
    says its stream wait missed the deadline (WORKER_STATUS_TIMEOUT), else a RuntimeError. The
    stream holds only the launched kernels, so that deadline was a kernel's, which the envelope's
    ``worker_request`` of RUN says. A worker that refuses a further GPU of an arena setup
    because its driver says a kernel reaches host memory (WORKER_STATUS_PAGEABLE_ACCESS) gets the
    start error its refusal of the first GPU gets, with ``message`` under it. Where a session
    drains the worker's stderr, its message ends with the worker's own line, which names the GPU
    (_drain_worker_stderr). A profiler's worker writes that line to the profiler's log instead."""
    if status == WORKER_STATUS_PAGEABLE_ACCESS:
        return _pageable_refusal(f"{FURTHER_GPU_REFUSED}\n  {message}")
    if status != WORKER_STATUS_TIMEOUT:
        return RuntimeError(message)
    exc = WorkerTimeoutError(message)
    exc._kbox_worker_request = "RUN"
    return exc


def _worker_line(text: str) -> str:
    """The words of the line of the worker's stderr ``text`` that say why a request failed: its CUDA
    status line or its refusal by name (of a cluster, or of a further GPU over the host's memory; the
    first of any), else its first refusal of a placed buffer, else "". A placed line comes last as a
    precaution: the worker also prints one when a release finds the background stream running, and
    no path is known to leave that line unread, but if one did, a later launch failure should still
    name its CUDA status."""
    placed = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(_REFUSAL_STARTS):
            return line.split("] ", 1)[-1]
        if "Stream failure:" in line or "Launch failed:" in line:
            # e.g. "[worker] Stream failure: CUDA_ERROR_ILLEGAL_ADDRESS"
            return line.split(":", 1)[-1].strip()
        if line.startswith(PLACED_REFUSAL) and not placed:
            placed = line.split("] ", 1)[-1]
    return placed


class _WorkerMixin:
    """Worker process lifecycle."""

    _transport = _StateSlot("_transport", _WorkerTransport)

    def _handle_worker_status_error(self, status, message):
        self._worker_stderr_seen = ""
        detail = self._drain_worker_stderr()
        # the worker's own line, which is the detail itself except under a sanitizer, whose whole
        # report the detail then is
        unknown = _worker_line(self._worker_stderr_seen).startswith(f"{PAGEABLE_ACCESS_UNKNOWN}:")
        if unknown:
            # The reset after a kernel's missed deadline asks the driver again, and a driver that
            # does not answer then is refused in the line the drain returned. The deadline is why
            # this request failed, so the error names it first and takes no code from the refusal
            missed = self._deadline_said_first()
            if missed:
                detail = f"{missed}, and the reset after it was refused: {detail}"
                unknown = False
        err_msg = f"{message} (status={status})"
        # whole lines: another line, such as a missing function's diagnostic, can quote these words
        if (any(line in _CONTEXT_LOST for line in self._worker_stderr_seen.splitlines())
                and not self._a_kernel_name_holds_a_line_break()):
            # before the detail, which a sanitized worker's full report can make long
            err_msg += f" [{_WORKER_REPLACED}]"
        if detail:
            err_msg += f": {detail}"
        # salvage reads the failed launch's outputs before cached state goes
        self._fire_error_hook(err_msg)
        self._invalidate_persistent_state()
        self._invalidate_worker_cache()
        context_lost = (any(line in _CONTEXT_LOST for line in self._worker_stderr_seen.splitlines())
                        and not self._a_kernel_name_holds_a_line_break())
        from . import _cuda_hints
        fault = any(_cuda_hints.device_exception(t)
                    for t in (err_msg, self._worker_stderr_seen))
        keep_socketpair = (
            self._sock is not None
            and self._worker_sock_path is None
            and getattr(self, "gpu_count", 1) == 1
            and status != WORKER_STATUS_TIMEOUT
            and not context_lost
            and not fault
            and not self._send_queue
            and not self._recv_queue
        )
        if not keep_socketpair:
            self._close_connection()
        if getattr(self, "gpu_count", 1) > 1:
            # Its helper GPUs hold replicas of the run's inputs and outputs and parts of the
            # scratch, all the worker's own allocations, which only its graceful shutdown zeroes.
            # So an error that is not a device fault (a refused size, a bad layout, a parameter
            # image per device that does not divide) asks for that shutdown, with its bounded wait,
            # and kills only if it fails or times out.
            # A device fault leaves the worker unable to clear anything, so it is killed.
            self._stop_worker(force=fault)
        exc = status_error(status, err_msg)
        for code in _NAMED_REFUSALS:
            if f"[worker] {code}:" in self._worker_stderr_seen:
                exc.kbox_error_code = code              # the envelope's error_code names it
                break
        else:
            # The worker's refusal of a GPU whose driver does not answer, but only where its line is
            # why this request failed: a context reset after a kernel's own failure asks the driver
            # again and can print the line too. After a fault the worker's line is the fault's, and
            # after a missed deadline the deadline is why (above)
            if unknown:
                exc.kbox_error_code = PAGEABLE_ACCESS_UNKNOWN
        # PTX-JIT hints need the daemon's module-load lines, which detail lacks; its startup
        # stage lines carry no CUDA status, so they stay out of what the hints match
        daemon = "\n".join(line.strip() for line in self._worker_stderr_seen.splitlines()
                           if line.startswith("[worker]")
                           and not line.startswith("[worker] starting:"))
        if daemon:
            exc._kbox_worker_stderr = daemon[-4096:]
        raise exc

    def _deadline_said_first(self) -> str:
        """The worker's words for a kernel's missed deadline, where the stderr drained for this
        request holds that line before any refusal by name, else ""."""
        for line in self._worker_stderr_seen.splitlines():
            line = line.strip()
            if line.startswith(_REFUSAL_STARTS):
                return ""
            if line.startswith(_DEADLINE_SAID):
                return line.split("] ", 1)[-1]
        return ""

    def _a_kernel_name_holds_a_line_break(self) -> bool:
        """The worker prints a name it cannot find unescaped (worker_cache.c "Function '%s'
        not found"), so a kernel name with a line break (any that str.splitlines splits on, as the
        lost-context match above does) can put any line on its stderr, a lost-context line among
        them. The MCP server refuses such a name; a direct caller may not. This covers kernel names
        only: a direct caller's __device__ global name is printed unescaped too, and only the MCP
        server's name check keeps such a name out."""
        entries = getattr(self, "_entries", ())
        for i in range(len(entries)):
            name = self._entry_func_name(i) or ""
            if name != "".join(name.splitlines()):      # splitlines drops exactly the line breaks
                return True
        return False

    def _drain_worker_stderr(self):
        """Read the worker's available stderr, kept whole as ``_worker_stderr_seen``, and return its
        line that says why the request failed (_worker_line), or under a sanitizer the whole
        report."""
        proc = self._worker_proc
        if proc is None or proc.stderr is None:
            return ""
        raw = _stderr_so_far(proc.stderr)
        if not raw:
            return ""
        from .nvrtc import _hide_sock_dirs
        # a sanitizer's full report reaches the caller's error unscrubbed, and its "Listening on" line
        # names the socket's host folder
        # decoded once, whole: a character of its name that two reads split would not match
        text = _hide_sock_dirs(raw.decode(errors="replace"))
        self._worker_stderr_seen = text
        # echoed for operators (KBOX_WORKER_STDERR_ECHO=0 silences it), never for a request that
        # keeps nothing: a worker line can name the user's kernel, and stderr is kbox.log
        from rsi_core import serve_mode
        if (os.environ.get("KBOX_WORKER_STDERR_ECHO", "1") not in ("0", "", "false")
                and not serve_mode.keep_nothing()):
            for _line in text.splitlines():
                if _line.startswith("[worker]") or "==ERROR==" in _line:
                    print(_line, file=sys.stderr, flush=True)
        if (os.environ.get("KBOX_WORKER_SANITIZER")
                or getattr(self, "_worker_sanitizer", None)):
            # sanitizer reruns need the full report; the caller caps and scrubs it
            return text
        return _worker_line(text)

    def take_worker_stdout(self):
        """Kernel printf output since the last take, ``(text, truncated)``, or
        None when stdout is not captured (inherit, off, or ncu). Keep None
        ("unavailable") apart from "" ("printed nothing")."""
        tail = getattr(self, "_worker_stdout_tail", None)
        return None if tail is None else tail.take()

    def _check_worker_results(self, results, message):
        for result in results:
            if result[0] != 0:
                self._handle_worker_status_error(result[0], message)
        return results

    def _adopt_worker_handle(self, handle):
        self._close_connection()
        self._worker_proc = handle.proc
        self._worker_sock_path = handle.sock_path
        self._worker_fits_path = getattr(handle, "fits_path", None)
        self._last_worker_spawn_s = handle.spawn_s
        self._worker_stdout_tail = getattr(handle, "stdout_tail", None)
        adopted_sock = getattr(handle, "sock", None)
        if adopted_sock is not None:
            from ._kernel_time import note_new_connection
            if self._timeout:
                adopted_sock.settimeout(self._timeout)
            else:
                adopted_sock.settimeout(None)
            self._sock = adopted_sock
            self._worker_caps = getattr(handle, "caps", None)
            if self._worker_caps is None:
                self._worker_caps = worker_caps(adopted_sock)
            note_new_connection(self)
        else:
            self._worker_caps = getattr(handle, "caps", None)
        self._invalidate_persistent_state()
        self._invalidate_worker_cache()
        arena_state = getattr(handle, "arena_state", None)
        if arena_state:
            # parent arenas outlive the worker: free them before adopting
            # preallocated ones, or a crash/respawn cycle leaks them
            self._free_vmm_chunks()
            self._vmm_chunks = list(arena_state["arenas"])
            self._input_arena_size = int(arena_state["input_arena_size"])
            self._output_arena_size = int(arena_state["output_arena_size"])
            self._side_arena_sizes = tuple(
                int(s) for s in (arena_state.get("side_arena_sizes") or (0, 0, 0, 0)))
            self._arena_domains = tuple(arena_state.get("arena_domains") or (None,) * 6)
            self._vmm_chunk_size = max(
                self._input_arena_size, self._output_arena_size, *self._side_arena_sizes)
            self._pending_append_slots = ()
            self._pending_replace_slots = ()
        elif self._vmm_chunks:
            # kept for the new worker, but an earlier one, perhaps still living, may map them too:
            # they must never ride this worker's handle into the handle pool (_detach_worker_handle)
            self._arenas_crossed_workers = True
            self._pending_append_slots = ()
            self._pending_replace_slots = ()
        # only a worker preallocated for this device count maps the arenas (with a replica on each
        # device): a fresh one, or a retired handle's, needs them exported again
        self._worker_arenas_ready = bool(arena_state) and (
            arena_state.get("gpu_count", 1) == getattr(self, "gpu_count", 1))

    def _detach_worker_handle(self):
        if self._worker_proc is None:
            return None
        if getattr(self, "_arenas_crossed_workers", False):
            # back to the driver now, which keeps them until no process maps them: this worker's
            # confirmed death does not cover the earlier one, so its reaper must not pool them
            self._free_vmm_chunks()
        side_sizes = getattr(self, "_side_arena_sizes", (0, 0, 0, 0))
        domains = getattr(self, "_arena_domains", (None,) * 6)
        # the pool reads a retired worker's process, socket and arenas only
        handle = _WorkerHandle(
            proc=self._worker_proc, sock_path=self._worker_sock_path, spawn_s=self._last_worker_spawn_s,
            arena_state={
                "arenas": list(self._vmm_chunks),
                "input_arena_size": self._input_arena_size,
                "output_arena_size": self._output_arena_size,
                **({"side_arena_sizes": side_sizes} if any(side_sizes) else {}),
                **({"arena_domains": domains} if any(d is not None for d in domains) else {}),
            } if self._vmm_chunks else None,
            fits_path=getattr(self, "_worker_fits_path", None))
        self._worker_stdout_tail = None
        from ._session_state import reset_arenas as _reset_session_arenas
        _reset_session_arenas(self)
        self._replaced_pending_free = []
        self._forget_worker()
        return handle

    def _forget_worker(self):
        """Drop the worker, its connection and every state bound to it; the arenas it mapped need SETUP
        in the next worker."""
        from ._session_state import reset_transport as _reset_session_transport
        self._close_connection()
        _reset_session_transport(self)
        self._worker_arenas_ready = False
        self._invalidate_persistent_state()
        if getattr(self, "_atexit_stop_worker", None) is not None:
            # at interpreter shutdown atexit may refuse; harmless
            with contextlib.suppress(Exception):
                atexit.unregister(self._atexit_stop_worker)
            self._atexit_stop_worker = None

    def _init_exec_side(self, domain, supplemental, *, worker_pool, profile_ncu, sm_count=None,
                        coschedule=None):
        """Resolve an ``exec_side`` worker's locality domain (0, 1 or "any") and the SM count its
        split grants (``sm_count`` and ``coschedule`` ask the split for fewer SMs and set its
        coscheduling) before num_sms expressions see it. The worker runs in a green context on
        those SMs (cuda_check.c), so a pooled full-GPU worker, an NCU-profiled one and a
        multi-GPU session refuse it."""
        from . import locality
        self._exec_side = None
        self._exec_side_started = False
        if domain is None:
            for key, value in (("exec_supplemental", supplemental), ("exec_sm_count", sm_count),
                               ("exec_coschedule", coschedule)):
                if value:
                    raise ValueError(f"{key} needs exec_side")
            return
        if isinstance(domain, bool) or domain not in (0, 1, locality.EXEC_ANY):
            raise ValueError(f"exec_side must be 0 or 1 (a locality domain) or \"any\", got "
                             f"{domain!r}")
        for key, value in (("exec_sm_count", sm_count), ("exec_coschedule", coschedule)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)
                                      or value < 2 or value % 2):
                raise ValueError(f"{key} must be an even count of at least 2 SMs, got {value!r}")
        for what, present in (("a multi-GPU session, because it runs on one GPU's domain",
                               getattr(self, "gpu_count", 1) > 1),
                              ("a pooled worker, which was made on the whole GPU",
                               worker_pool is not None),
                              ("NCU profiling", bool(profile_ncu))):
            if present:
                raise ValueError(f"exec_side {domain} cannot run with {what}")
        try:
            granted = locality.domain_sm_count(domain, bool(supplemental), sm_count=sm_count,
                                               coschedule=coschedule)
        except locality.LocalityUnavailable as exc:
            exc.kbox_error_code = exc.code      # the envelope's error_code names the refusal
            raise
        self._exec_side = {"domain": domain, "sm_count": granted,
                           "supplemental": bool(supplemental), "smid": "physical",
                           **({"sm_count_asked": sm_count} if sm_count else {}),
                           **({"coschedule": coschedule} if coschedule else {})}

    def exec_side_echo(self):
        """The ``exec_side`` result block, only once a worker really started on the domain (a
        worker whose green context failed exits before its socket appears). ``clusters`` lists
        each cluster shape this run item launched there, with the clusters that fit at once
        (cuOccupancyMaxActiveClusters inside the green context), from the worker's fits file."""
        side = getattr(self, "_exec_side", None)
        if side is None or not self._exec_side_started:
            return None
        out = dict(side)
        fits = self._exec_side_fits()
        if fits:
            out["clusters"] = fits
        return out

    def exec_side_item_start(self):
        """A run item starts on this session: empty the worker's fits file, so the item's echo
        names only the cluster fits its own launches used (the worker writes each shape again for
        each RUN or timing window that launches it, outside every timed span)."""
        path = self._exec_side_fits_path()
        if path is not None:
            try:
                os.truncate(path, 0)
            except FileNotFoundError:
                pass
            except OSError as exc:
                raise _sock_dir_error(exc, path) from None

    def _exec_side_fits_path(self):
        if getattr(self, "_exec_side", None) is None:
            return None
        explicit = getattr(self, "_worker_fits_path", None)
        if explicit:
            return explicit
        sock = getattr(self, "_worker_sock_path", None)
        return fits_path(sock) if sock else None

    def _exec_side_fits(self) -> list:
        """The fits file's cluster fits, once each, in the order the worker wrote them. The file
        holds a line per shape for each RUN or timing window that launched it, so it is read
        whole, a line at a time."""
        path = self._exec_side_fits_path()
        fits = {}
        try:
            with open(path, encoding="ascii", errors="replace") as fh:
                for line in fh:
                    m = _CLUSTER_FIT.match(line)
                    if m:
                        n = [int(g) for g in m.groups()]
                        fits.setdefault(tuple(n), {
                            "cluster": n[0:3], "block": n[3:6], "smem": n[6],
                            "max_active_clusters": n[7], "sm_count": n[8]})
        except (TypeError, OSError):
            return []
        return list(fits.values())

    @property
    def worker_num_sms(self):
        """The worker's SM count when it is not the whole GPU's (an exec_side domain), else
        None."""
        side = getattr(self, "_exec_side", None)
        return side["sm_count"] if side is not None else None

    def _start_worker(self):
        # a respawn that fails ran nothing on the domain: no error envelope may echo the old worker's
        self._exec_side_started = False
        handle = _spawn_worker_daemon(profile_ncu=self._profile_ncu, sanitizer=self._worker_sanitizer,
                                      coredump=getattr(self, "_worker_coredump", None),
                                      exec_side=getattr(self, "_exec_side", None))
        if getattr(self, "_exec_side", None) is not None:
            self._exec_side_started = True
        self._adopt_worker_handle(handle)

    def _worker_timeout_ms(self):
        """With salvage armed, the worker deadline sits past the parent watchdog
        plus read time, so the hook reads before the worker's context dies."""
        timeout_s = float(self._timeout or 0.0)
        if timeout_s <= 0.0:
            return 0
        extra = float(getattr(getattr(self, "_hang_hook", None), "worker_extra_s", 0.0) or 0.0)
        return min(int((timeout_s + max(0.0, extra)) * 1000.0), 0xFFFFFFFF)

    def _fire_hang_hook(self, phase, **kw):
        """Salvage reads before the kill and after confirmed death (``after_error``: the stopped
        kernel's arena bytes); a hook failure never replaces the timeout or the error."""
        hook = getattr(self, "_hang_hook", None)
        if hook is None:
            return
        try:
            hook(phase, **(kw or {"timeout_s": self._timeout}))
        except Exception as e:
            _log(f"Warning: hang hook ({phase}) failed: {type(e).__name__}: {e}", _DIM)

    def _fire_error_hook(self, message):
        self._fire_hang_hook("after_error", error=message)

    def _stop_worker(self, force=False):
        if self._worker_proc is None:
            return
        try:
            if self._worker_proc.poll() is None:
                if force:
                    self._kill_and_reap(self._worker_proc)
                else:
                    try:
                        sock = self._sock
                        if sock is None and self._worker_sock_path:
                            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                            sock.settimeout(2.0)
                            sock.connect(self._worker_sock_path)
                            try:
                                _verify_peer_cred(sock, self._worker_sock_path)
                            except BaseException:
                                with contextlib.suppress(OSError):
                                    sock.close()
                                raise
                            # a fresh socket needs the handshake
                            _handshake(sock)
                        if sock is not None:
                            # v3 shutdown sentinel: n=0xDEAD with request_type 0
                            _ipc_send_all(sock, _pack_worker_cfg(0, n=_WORKER_SHUTDOWN_N))
                            sock.close()
                            self._sock = None
                    except (FileNotFoundError, ConnectionRefusedError):
                        pass
                    except Exception as e:
                        _log(f"Warning: graceful shutdown failed: {type(e).__name__}: {e}", _DIM)
                    # compute-sanitizer (per payload or deploy-wide) writes its summary after exit;
                    # 3 s truncates it
                    sanitized = self._worker_sanitizer or os.environ.get("KBOX_WORKER_SANITIZER")
                    self._worker_proc.wait(timeout=WORKER_SHUTDOWN_S if sanitized else 3)
        except subprocess.TimeoutExpired:
            _log("Warning: worker shutdown timed out, killing", _DIM)
            self._kill_and_reap(self._worker_proc)
        except Exception as e:
            _log(f"Warning: worker cleanup error: {type(e).__name__}: {e}", _DIM)
        finally:
            if self._worker_sock_path or getattr(self, "_worker_fits_path", None):
                unlink_worker_files(self._worker_sock_path, getattr(self, "_worker_fits_path", None))
            self._forget_worker()

    def _ensure_worker(self, required_input_arena_size=None, required_output_arena_size=None,
                       required_side_arena_sizes=None):
        self._refuse_if_poisoned()
        if self._worker_proc is not None and self._worker_proc.poll() is None:
            if self._sock is not None or (self._worker_sock_path and os.path.exists(self._worker_sock_path)):
                return
        # The old worker is stopped and forgotten before the respawn limit below can refuse, so nothing of its
        # launch is left for a later close to stop: by then another process could hold its ids.
        if self._worker_proc is not None:
            self._stop_worker(force=self._worker_proc.poll() is None)
            self._refuse_if_poisoned()          # the stop may have left this worker undead
        now = time.monotonic()
        self._respawn_times = [t for t in getattr(self, "_respawn_times", [])
                               if now - t < self._RESPAWN_WINDOW_S]
        if len(self._respawn_times) >= self._RESPAWN_WINDOW_CAP:
            raise RuntimeError(
                f"KernelSession worker respawn rate-limited: "
                f"{len(self._respawn_times)} respawns within "
                f"{self._RESPAWN_WINDOW_S:.0f}s. The kernel likely "
                "crashes deterministically — fix the CUDA error "
                "(illegal address, OOM, device-side assert) before "
                "retrying. If this is a legitimate rapid-iteration "
                "session, restart the Python session.")
        # a killed worker that has not exited may still run its kernel: start none beside it, nor
        # hand out a pool's pre-started one
        wait_out_undead_workers()
        self._respawn_times.append(now)         # after the wait: a refused wait is no respawn
        try:
            if self._worker_pool is not None:
                checkout_kw = dict(
                    required_input_arena_size=required_input_arena_size,
                    required_output_arena_size=required_output_arena_size,
                )
                if required_side_arena_sizes and any(required_side_arena_sizes):
                    checkout_kw["required_side_arena_sizes"] = required_side_arena_sizes
                handle = self._worker_pool.checkout(**checkout_kw)
                try:
                    wait_out_undead_workers()   # again: a kill noted while checkout waited
                except BaseException:
                    # never used: reaped on the pool's thread, so the refusal comes at once
                    self._worker_pool.retire_unused(handle)
                    raise
                self._adopt_worker_handle(handle)
            else:
                self._start_worker()
        except (WorkerStartError, WorkerPreemptedError) as exc:
            # nor is one refused or stopped later, in checkout's own spawn or the start's
            if isinstance(exc, WorkerPreemptedError) or exc.code == "gpu_recovering":
                self._respawn_times.pop()
            raise

    def _kill_and_reap(self, proc):
        """SIGKILL the worker's group, then a bounded death wait -> whether it exited. Nothing
        starts beside it from the kill on, while it lives (note_undead_worker), and a worker
        SIGKILL cannot wake from the driver retires the session and leaks its arenas."""
        killed_at = time.monotonic()
        _kill_worker_group(proc)
        note_undead_worker(proc, killed_at)     # at the kill: a pool refill during the wait waits
        if reap_killed_worker(proc, _WORKER_KILL_WAIT_S, killed_at):
            return True
        self._undead_proc = proc
        self._poisoned = (
            f"worker pid {proc.pid} did not exit within "
            f"{_WORKER_KILL_WAIT_S:g} s of SIGKILL (stuck in the driver?); "
            f"its memory stays mapped until it exits")
        _say(self._poisoned)
        return False


bind_state(_WorkerMixin, "_transport", WORKER_STATE_ATTRS)
