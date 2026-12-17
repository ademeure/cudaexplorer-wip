"""A per-user relay keeping the Modal client warm for the shims: a shim is a fresh process, and
importing modal plus the lookup costs about a second, several times per KernelScope build.

It listens on a Unix socket in ``<home>/.remote-cuda/`` (0700 dir, 0600 socket), one thread per
connection, exiting after ``IDLE_EXIT_S`` idle. Frames are a 4-byte big-endian length and a
pickle; shims verify the directory and socket are this user's, so pickle crosses no trust
boundary. Election is under an flock and a relay removes only its own socket. A shim that cannot
connect calls Modal itself and spawns a relay: an optimisation, never a dependency."""
from __future__ import annotations

import fcntl
import os
import pickle
import socket
import struct
import subprocess
import sys
import threading
import time

from . import APP_NAME, FUNCTION_NAME, READONLY_FUNCTION_NAME

# run_readonly's refusal of a call it does not class as read-only.
READONLY_REFUSAL = "is not a read-only call"

IDLE_EXIT_S = float(os.environ.get("KG_REMOTE_CUDA_RELAY_IDLE_S", "1800"))
_HDR = struct.Struct(">I")
_MAX_FRAME_BYTES = 1536 * 1024 * 1024


_SUN_PATH_MAX = 103 if sys.platform == "darwin" else 107


def socket_path(home: str) -> str:
    """One relay per app and Modal profile/environment: it forwards with the
    credentials it started with. The name is short, as a Unix socket's whole path must fit in
    about 100 bytes."""
    import hashlib
    who = APP_NAME + "\0" + "\0".join(os.environ.get(k, "") for k in (
        "MODAL_PROFILE", "MODAL_ENVIRONMENT", "MODAL_CONFIG_PATH",
        "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"))       # hashed, never stored
    # The config file's identity too: a rotated token or switched profile needs a fresh relay.
    cfg = os.environ.get("MODAL_CONFIG_PATH") or os.path.expanduser("~/.modal.toml")
    try:
        st = os.stat(cfg)
        who += f"\0{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        pass
    tag = hashlib.sha256(who.encode()).hexdigest()[:8]
    return os.path.join(home, ".remote-cuda", f"relay-{tag}.sock")


def usable(home: str) -> bool:
    """False when the socket path is too long to bind (deep CUDA homes)."""
    return len(os.fsencode(socket_path(home))) <= _SUN_PATH_MAX


class RelayUnavailable(ConnectionError):
    """No relay was reached; nothing was sent, so a direct call is safe."""


def _private(path: str, want_dir: bool) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if st.st_uid != os.getuid():
        return False
    if want_dir:
        import stat as _st
        return _st.S_ISDIR(st.st_mode) and (st.st_mode & 0o077) == 0
    return True


def _private_dir(home: str) -> str:
    d = os.path.dirname(socket_path(home))
    os.makedirs(d, mode=0o700, exist_ok=True)
    if _private(d, True):
        return d
    st = os.lstat(d)
    if st.st_uid == os.getuid() and not os.path.islink(d):
        os.chmod(d, 0o700)           # ours but too open (an older install)
        return d
    raise PermissionError(f"{d} is not a directory private to this user")


def _recv_exact(conn, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("relay connection closed early")
        buf += chunk
    return bytes(buf)


def send_frame(conn, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if len(data) > _MAX_FRAME_BYTES:
        raise ValueError(f"relay frame {len(data)} bytes exceeds limit {_MAX_FRAME_BYTES}")
    conn.sendall(_HDR.pack(len(data)) + data)


def recv_frame(conn):
    from rsi_core import plain_pickle

    (n,) = _HDR.unpack(_recv_exact(conn, _HDR.size))
    if n > _MAX_FRAME_BYTES:
        raise pickle.UnpicklingError(f"relay frame too large: {n} > {_MAX_FRAME_BYTES}")
    return plain_pickle.loads(_recv_exact(conn, n))


def call(home: str, req: dict, timeout_s: float):
    """The reply through a running relay. RelayUnavailable when none was reached (nothing sent);
    RuntimeError after the request went out (the tool may have run)."""
    path = socket_path(home)
    if not usable(home):
        raise RelayUnavailable("the relay socket path is too long; calling directly")
    if not (_private(os.path.dirname(path), True) and _private(path, False)):
        raise RelayUnavailable("no private relay socket")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.settimeout(5.0)
        try:
            s.connect(path)
        except OSError as exc:
            raise RelayUnavailable(f"relay not answering: {exc}") from exc
        s.settimeout(timeout_s)
        try:
            send_frame(s, req)
            kind, payload = recv_frame(s)
        except (OSError, EOFError, pickle.UnpicklingError, struct.error) as exc:
            raise RuntimeError(
                f"the relay took the request but lost the reply ({exc}); the "
                "tool's outcome is unknown, so it is not run again") from exc
    finally:
        s.close()
    if kind == "error":
        raise RuntimeError(payload)
    return payload


def spawn(home: str) -> None:
    """Start a relay in the background (its own session; output to a log). It runs in its private
    directory with ``-P``, so the build directory a shim spawned it from is never on its
    ``sys.path``, where a project's ``modal.py`` would serve every later build."""
    if not usable(home):
        return
    d = _private_dir(home)
    with open(os.path.join(d, "relay.log"), "ab") as log:
        subprocess.Popen([sys.executable, "-P", "-m", "kernelbox.remote_cuda._daemon", home],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=d,
                         start_new_session=True, close_fds=True)


def invoke(req: dict, fn, fn_ro):
    """Run REQ: read-only calls on ``run_readonly``, falling back to ``run_tool`` on an older
    deployment. Only a failed lookup falls back."""
    if req.get("readonly"):
        import modal
        try:
            fn_ro.hydrate()          # the lookup alone: nothing has run yet
        except modal.exception.NotFoundError:
            return fn.remote(req)
        try:
            return fn_ro.remote(req)
        except Exception as exc:
            # An older run_readonly refusing what this shim calls read-only (``ncu -i``) refuses
            # before staging: nothing ran.
            if READONLY_REFUSAL not in str(exc):
                raise
        return fn.remote(req)
    return fn.remote(req)


def serve(home: str) -> int:
    import modal
    d = _private_dir(home)
    path = socket_path(home)
    # Probe, unlink a dead socket, bind, all under the lock, or two relays could
    # unlink each other's live socket.
    with open(os.path.join(d, "relay.lock"), "a") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(path)
            return 0            # another relay already answers
        except OSError:
            pass
        finally:
            probe.close()
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            srv.bind(path)
        finally:
            os.umask(old)
        mine = os.lstat(path).st_ino
        srv.listen(64)  # before the lock drops, so a prober sees it live
    srv.settimeout(5.0)
    fn = modal.Function.from_name(APP_NAME, FUNCTION_NAME)
    fn_ro = modal.Function.from_name(APP_NAME, READONLY_FUNCTION_NAME)
    last = [time.monotonic()]
    print(f"relay: {path} -> {APP_NAME}.{FUNCTION_NAME} (pid {os.getpid()})", flush=True)

    def handle(conn):
        with conn:
            try:
                conn.settimeout(30.0)
                req = recv_frame(conn)
                conn.settimeout(None)
                try:
                    send_frame(conn, ("ok", invoke(req, fn, fn_ro)))
                except Exception as exc:
                    send_frame(conn, ("error", f"{type(exc).__name__}: {exc}"))
            except Exception as exc:
                print(f"relay: dropped a connection: {exc}", flush=True)
            finally:
                last[0] = time.monotonic()

    try:
        while time.monotonic() - last[0] < IDLE_EXIT_S:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            if hasattr(socket, "SO_PEERCRED"):
                try:
                    _pid, peer_uid, _gid = struct.unpack(
                        "i2I", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("i2I"))
                    )
                    if peer_uid != os.getuid():
                        conn.close()
                        continue
                except OSError:
                    conn.close()
                    continue
            last[0] = time.monotonic()
            threading.Thread(target=handle, args=(conn,), daemon=True).start()
    finally:
        srv.close()
        with open(os.path.join(d, "relay.lock"), "a") as lockf:
            fcntl.flock(lockf, fcntl.LOCK_EX)
            try:
                if os.lstat(path).st_ino == mine:   # only the socket we bound
                    os.unlink(path)
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(serve(sys.argv[1]))
