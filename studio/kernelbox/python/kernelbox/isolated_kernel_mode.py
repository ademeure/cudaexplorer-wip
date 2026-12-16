"""Isolated kernel_mode planning via a pre-fork daemon with subprocess fallback."""
from __future__ import annotations

import atexit
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback

import torch

# Re-exported for ``from .isolated_kernel_mode import tensor_metadata`` and tests.
from ._isolated_serde import (  # noqa: F401  (re-export)
    IsolatedKernelModeError,
    _recv_exact,
    _recv_json,
    _send_json,
    tensor_metadata,
)


# The ``_Isolated*`` aliases keep the early planner API that tests import.
from ._worker_helpers import (
    _Ptr as _IsolatedWorkerPtr,
    _bind_kernel_mode_kwargs,
    _TMADescBuilder as _IsolatedTMADescBuilder,
    _KernelHandle as _SharedKernelHandle,
    _read_ptr as _shared_read_ptr,
    _ser_param as _serialize_param,
    _ser_step as _serialize_step,
)


class _IsolatedKernelHandle(_SharedKernelHandle):
    """Defaults tma_desc's dtype to ``torch.float32``: Mode A has torch, while the shared handle
    uses the string "float32" to stay torch-free in Mode E's container."""

    def tma_desc(self, index, shape, box_shape, dtype=None, **kwargs):
        if dtype is None:
            dtype = torch.float32
        return super().tma_desc(
            index, shape, box_shape, dtype=dtype, **kwargs)


from ._isolated_serde import (  # noqa: F401  (re-export)
    _deserialize_steps,
    _kernel_descriptors,
    _serialize_ptr,
)


from ._isolated_env import (  # noqa: F401  (re-export)
    _planner_env,
    _planner_script_path,
)


# Shared request execution, for the one-shot and fork paths.

def _execute_kernel_mode_request(request):
    """Run a request's kernel_mode file -> ``{"ok": True, "steps": [...]}``. Raises
    IsolatedKernelModeError for a missing ``kernel_mode``, an unknown required parameter or a
    non-list return, and whatever the user's body raises; the socket wrappers turn that into
    ``{"ok": False, "error": ...}``."""
    kernel_mode_path = request["kernel_mode_path"]
    kernel_mode_fn = _load_kernel_mode(kernel_mode_path)

    scratch_ptr = _shared_read_ptr(request["scratch_ptr"])
    input_ptrs = [_shared_read_ptr(p) for p in request["input_ptrs"]]
    output_ptrs = [_shared_read_ptr(p) for p in request["output_ptrs"]]
    kernels = [
        _IsolatedKernelHandle(desc, input_ptrs, output_ptrs, scratch_ptr)
        for desc in request["kernels"]
    ]

    kwargs = _bind_kernel_mode_kwargs(
        kernel_mode_fn, kernels, scratch_ptr, input_ptrs, output_ptrs,
        request["inputs_meta"], request["outputs_meta"], request["n"],
        error_cls=IsolatedKernelModeError)

    steps = kernel_mode_fn(**kwargs)
    if not isinstance(steps, (list, tuple)):
        raise IsolatedKernelModeError(
            "kernel_mode() must return a list/tuple of step specs")

    return {"ok": True, "steps": [_serialize_step(step) for step in steps]}


# Pre-fork planner daemon.

from ._isolated_env import _prune_kernelbox_imports_all  # noqa: F401
from rsi_core import pidreclaim


def _planner_fork_child(conn, saved_sys_path):
    """Handle one request in a forked child. sys.path is restored from the pre-prune snapshot so
    user code can import kernelbox tasks: isolation comes from the fork and no-GPU env, not the
    pruning. A 35 s SIGALRM (past the parent's 30 s socket timeout) stops a runaway body from
    orphaning a CPU-burning child."""
    sys.path[:] = saved_sys_path
    conn.settimeout(30.0)

    def _alarm_handler(signum, frame):
        raise TimeoutError(
            "planner child wall-clock timeout (35s) — "
            "kernel_mode() likely has a tight loop")
    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(35)

    try:
        request = _recv_json(conn)
        reply = _execute_kernel_mode_request(request)
        _send_json(conn, reply)
    except Exception as exc:
        # Cap and scrub the traceback.
        from ._gpu_verification import _MAX_TRACEBACK_BYTES
        from .nvrtc import _scrub_paths_in_text
        _tb_capped = _scrub_paths_in_text(
            traceback.format_exc())[-_MAX_TRACEBACK_BYTES:]
        detail = f"{exc}\n{_tb_capped}"
        try:
            _send_json(conn, {"ok": False, "error": detail})
        except Exception as _reply_exc:
            # Broad on purpose, but named and logged so socket errors stay visible.
            print(
                f"[planner_daemon] error-reply send failed: "
                f"{type(_reply_exc).__name__}: {_reply_exc}",
                file=sys.stderr, flush=True)
            print(detail, file=sys.stderr, end="")
    finally:
        # A fast request must not take SIGALRM during close.
        signal.alarm(0)
        conn.close()


def _planner_daemon_main(sock_path, idle_timeout=300.0):
    """Pre-fork planner daemon: imports numpy/torch once, prunes kernelbox, then forks a child
    per request, so each kernel_mode runs on a warm interpreter in its own process."""
    # Reap every exited child (WNOHANG loop) and log nonzero exits.
    import os as _os
    def _sigchld_handler(signum, frame):
        while True:
            try:
                pid, status = _os.waitpid(-1, _os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            if _os.WIFSIGNALED(status):
                sig = _os.WTERMSIG(status)
                print(
                    f"[planner] child pid={pid} killed by "
                    f"signal {sig} (SIGSEGV=11, SIGKILL=9, "
                    f"SIGALRM=14, SIGTERM=15)",
                    file=sys.stderr, flush=True)
            elif _os.WIFEXITED(status) \
                    and _os.WEXITSTATUS(status) != 0:
                print(
                    f"[planner] child pid={pid} exited with "
                    f"rc={_os.WEXITSTATUS(status)}",
                    file=sys.stderr, flush=True)
    signal.signal(signal.SIGCHLD, _sigchld_handler)

    # Fork children restore this so user code can import kernelbox.task_defs.
    saved_sys_path = list(sys.path)

    _prune_kernelbox_imports_all()

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(sock_path)
        os.chmod(sock_path, 0o600)
        server.listen(4)

        while True:
            server.settimeout(idle_timeout)
            try:
                conn, _ = server.accept()
            except socket.timeout:
                break  # idle timeout → exit cleanly

            pid = os.fork()
            if pid == 0:
                server.close()
                try:
                    _planner_fork_child(conn, saved_sys_path)
                except Exception as _child_exc:
                    # The child's own reply failed too: log it, but exit 0
                    # so the accept loop survives.
                    print(f"[planner_daemon] child handler raised: "
                          f"{type(_child_exc).__name__}: "
                          f"{_child_exc}",
                          file=sys.stderr, flush=True)
                os._exit(0)
            else:
                conn.close()
    finally:
        server.close()
        try:
            os.unlink(sock_path)
        except OSError:
            pass
    return 0


class _PlannerDaemon:
    def __init__(self):
        self._proc = None
        self._sock_dir = None
        self._sock_path = None

    # Every spawn-path wait is bounded: a forked child holding stderr open or ignoring
    # SIGKILL must never hang the parent.
    _SPAWN_WALLCLOCK_CAP_S = 5.0

    def _spawn(self):
        self._sock_dir = tempfile.mkdtemp(prefix="kbox_planner_")
        self._sock_path = os.path.join(self._sock_dir, "planner.sock")
        cmd = [
            sys.executable,
            str(_planner_script_path()),
            "--sock", self._sock_path,
            "--daemon",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            close_fds=True,
            start_new_session=True,
            env=_planner_env(),
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if os.path.exists(self._sock_path):
                return
            if self._leader_exited():
                # Bounded drain: a forked child may still hold the stderr pipe
                # after the Popen parent exited, so keep the leader unreaped
                # until group signalling finishes.
                try:
                    _out, stderr_bytes = self._proc.communicate(
                        timeout=self._SPAWN_WALLCLOCK_CAP_S)
                    stderr = (stderr_bytes.decode(errors="replace")
                              if stderr_bytes else "")
                except subprocess.TimeoutExpired:
                    # A child still holds stderr: kill the session
                    # (start_new_session) only if leader is still unreaped.
                    if self._proc.returncode is None:
                        try:
                            pidreclaim.signal_group(self._proc.pid, signal.SIGKILL)
                        except (OSError, pidreclaim.SignalRefused):
                            pass
                    try:
                        _out, stderr_bytes = self._proc.communicate(
                            timeout=self._SPAWN_WALLCLOCK_CAP_S)
                        stderr = (stderr_bytes.decode(errors="replace")
                                  if stderr_bytes else "")
                    except subprocess.TimeoutExpired:
                        if self._proc.returncode is None:
                            self._proc.poll()
                        stderr = (
                            "<planner daemon stderr drain timed "
                            "out after session SIGKILL; forked "
                            "child likely still alive>")
                if self._proc.returncode is None:
                    self._proc.poll()
                raise IsolatedKernelModeError(
                    f"planner daemon exited during startup "
                    f"(rc={self._proc.returncode})\n{stderr}")
            time.sleep(0.05)
        # Socket deadline passed: recheck liveness without reaping zombies, then kill if still unreaped.
        self._leader_exited()
        if self._proc.returncode is None:
            try:
                pidreclaim.signal_group(self._proc.pid, signal.SIGKILL)
            except pidreclaim.SignalRefused:
                pass                           # never fall back past a refusal
            except OSError:
                # The group is gone or not ours to signal: kill the process alone.
                try:
                    pidreclaim.signal_popen(self._proc, signal.SIGKILL)   # Popen.kill() is unguarded
                except OSError:
                    pass
        try:
            self._proc.communicate(
                timeout=self._SPAWN_WALLCLOCK_CAP_S)
        except subprocess.TimeoutExpired:
            if self._proc.returncode is None:
                self._proc.poll()
            # Still unresponsive: report the leaked process rather than hang the caller.
            print(
                f"[planner_daemon] spawn kill+communicate "
                f"timed out after "
                f"{self._SPAWN_WALLCLOCK_CAP_S}s; "
                f"pid={self._proc.pid} may be leaked",
                file=sys.stderr, flush=True)
        raise IsolatedKernelModeError(
            "planner daemon did not create socket within 10s")

    def is_alive(self):
        return self._proc is not None and not self._leader_exited()

    def _leader_exited(self):
        """Whether the daemon has exited, without reaping it. Unreaped, its pid, which is its session's
        group id (start_new_session), cannot be reused, so shutdown can still kill the children it
        leaves in that group; a reaped pid is never signalled."""
        if self._proc.returncode is not None:
            return True
        if not hasattr(os, "waitid"):
            return self._proc.poll() is not None
        try:
            return os.waitid(os.P_PID, self._proc.pid,
                             os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:
            # Reaped already, not by us (a host that ignores SIGCHLD has the kernel reap it at exit):
            # its pid may be another's by now. poll() records it as reaped (returncode 0 on ECHILD),
            # so shutdown signals nothing.
            self._proc.poll()
            return True

    def request(self, context, timeout=10.0):
        """Send a planning request to the daemon and return the reply dict."""
        for attempt in range(2):
            if not self.is_alive():
                self.shutdown()
                self._spawn()
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(timeout)
                try:
                    sock.connect(self._sock_path)
                    _send_json(sock, context)
                    return _recv_json(sock)
                finally:
                    sock.close()
            except (ConnectionRefusedError, BrokenPipeError,
                    FileNotFoundError, socket.timeout,
                    IsolatedKernelModeError):
                if attempt == 0:
                    self.shutdown()
                    continue
                raise
        raise IsolatedKernelModeError("planner daemon failed after retry")

    def shutdown(self):
        if self._proc is not None:
            try:
                # Not reaped yet, whether it is still running or has exited: its pid still names its
                # group, so the group goes, children included. A reaped pid may be another's by now.
                if self._proc.returncode is None:
                    try:
                        pidreclaim.signal_group(self._proc.pid, signal.SIGKILL)
                    except pidreclaim.SignalRefused:
                        pass
                    except OSError:
                        pidreclaim.signal_popen(self._proc, signal.SIGKILL)
                    self._proc.wait(timeout=5)
            except Exception as exc:
                # Best effort, but a failed kill leaves a zombie that collides
                # with the next spawn: log it.
                print(f"[planner_daemon] proc.kill failed: "
                      f"{type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)
            self._proc = None
        if self._sock_path is not None:
            try:
                os.unlink(self._sock_path)
            except OSError as exc:
                # ENOENT is fine; anything else is worth a log line.
                import errno as _errno
                if exc.errno != _errno.ENOENT:
                    print(f"[planner_daemon] sock_path unlink "
                          f"failed ({self._sock_path}): "
                          f"{type(exc).__name__}: {exc}",
                          file=sys.stderr, flush=True)
        if self._sock_dir is not None:
            try:
                shutil.rmtree(self._sock_dir, ignore_errors=True)
            except Exception as exc:
                # ignore_errors=True should be silent; log the unusual case.
                print(f"[planner_daemon] sock_dir rmtree failed "
                      f"({self._sock_dir}): "
                      f"{type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)
            self._sock_dir = None
            self._sock_path = None


_planner_daemon: _PlannerDaemon | None = None
_atexit_registered = False


def _cleanup_planner_daemon():
    global _planner_daemon
    if _planner_daemon is not None:
        _planner_daemon.shutdown()
        _planner_daemon = None


def _get_planner_daemon():
    """Return a running planner daemon, spawning one if needed."""
    global _planner_daemon, _atexit_registered
    if not _atexit_registered:
        atexit.register(_cleanup_planner_daemon)
        _atexit_registered = True
    if _planner_daemon is not None and _planner_daemon.is_alive():
        return _planner_daemon
    if _planner_daemon is not None:
        _planner_daemon.shutdown()
    _planner_daemon = _PlannerDaemon()
    _planner_daemon._spawn()
    return _planner_daemon


def build_isolated_kernel_mode_plan(session, kernel_mode_path, run_inputs,
                                    out_dtype=None, timeout=10.0):
    """Build a kernel_mode() launch plan in the pre-forked planner daemon (no GPU, no network,
    fresh sys.path); the entry point for iterate and harness_eval. Returns ``(norm_inputs,
    out_specs, n, steps)`` with ``run_steps``-ready steps; raises IsolatedKernelModeError when
    the daemon failed, timed out or replied with an error."""
    norm_inputs, out_specs, n, _, _, _, _ = \
        session._resolve_inputs_and_outputs(run_inputs, out_dtype=out_dtype)
    session._ensure_persistent_layout(
        list(norm_inputs), out_specs, n,
        scratch_mib=session._user_scratch_mib)
    inputs_meta, outputs_meta = tensor_metadata(norm_inputs, out_specs)

    context = {
        "kernel_mode_path": os.path.abspath(kernel_mode_path),
        "kernels": _kernel_descriptors(session),
        "scratch_ptr": _serialize_ptr(session.scratch_ptr),
        "input_ptrs": [_serialize_ptr(ptr) for ptr in session.input_ptrs],
        "output_ptrs": [_serialize_ptr(ptr) for ptr in session.output_ptrs],
        "inputs_meta": inputs_meta,
        "outputs_meta": outputs_meta,
        "n": n,
    }

    daemon = _get_planner_daemon()
    reply = daemon.request(context, timeout=timeout)

    if reply.get("ok") is not True:
        raise IsolatedKernelModeError(
            reply.get("error", "isolated planner failed"))
    steps = _deserialize_steps(reply["steps"], session)
    return norm_inputs, out_specs, n, steps


# One-shot subprocess path, for the --kernel-mode CLI.

def _load_kernel_mode(path):
    path = os.path.abspath(path)
    sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location("_kbox_isolated_kernel_mode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "kernel_mode") or not callable(mod.kernel_mode):
        raise IsolatedKernelModeError(
            f"{path} does not define callable kernel_mode()")
    return mod.kernel_mode


from ._isolated_env import _prune_kernelbox_imports  # noqa: F401


def isolated_planner_main(sock_path, kernel_mode_path):
    """Entry point for the one-shot isolated planner subprocess."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(sock_path)
        request = _recv_json(sock)
        _prune_kernelbox_imports(kernel_mode_path)
        request["kernel_mode_path"] = kernel_mode_path
        reply = _execute_kernel_mode_request(request)
        _send_json(sock, reply)
        return 0
    except Exception as exc:
        from ._gpu_verification import _MAX_TRACEBACK_BYTES
        from .nvrtc import _scrub_paths_in_text
        _tb_capped = _scrub_paths_in_text(
            traceback.format_exc())[-_MAX_TRACEBACK_BYTES:]
        detail = f"{exc}\n{_tb_capped}"
        try:
            _send_json(sock, {"ok": False, "error": detail})
        except Exception as _send_exc:
            # Name the send failure: it tells a dropped connection from a parent
            # that crashed after the reply.
            print(f"[isolated_planner] reply send failed: "
                  f"{type(_send_exc).__name__}: {_send_exc}",
                  file=sys.stderr, flush=True)
        print(detail, file=sys.stderr, end="")
        return 1
    finally:
        sock.close()


def main(argv=None):
    """CLI for ``kbox_isolated_kernel_mode.py``: one-shot (``--kernel-mode <file>``) or the
    pre-fork daemon (``--daemon``); exits with the subprocess return code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sock", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--kernel-mode", help="One-shot mode: plan for a single file")
    group.add_argument("--daemon", action="store_true",
                       help="Daemon mode: accept requests in a fork loop")
    parser.add_argument("--idle-timeout", type=float, default=300.0,
                        help="Daemon idle timeout in seconds (default: 300)")
    args = parser.parse_args(argv)
    if args.daemon:
        raise SystemExit(_planner_daemon_main(args.sock, args.idle_timeout))
    raise SystemExit(isolated_planner_main(args.sock, args.kernel_mode))


if __name__ == "__main__":
    main()
