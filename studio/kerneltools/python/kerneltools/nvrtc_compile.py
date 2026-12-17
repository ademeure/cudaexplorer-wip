"""NVRTC compiles that both apps share: one compile in this process, and a warm fork server that
runs each compile in its own forked, jailed child, so a caller starts no process per compile.

:func:`compile_in_process` is the one NVRTC call sequence (KernelBox's ``nvrtc`` and the include
jail's child use it too). :func:`compile_warm` sends a compile to the fork server, starting it first when
none answers. One server per interpreter and NVRTC code serves every process of this user, over a
Unix socket in a private directory, and the first caller that needs it starts it under a lock, as
the library's own child (``python -m kerneltools.nvrtc_compile``, the way the workflow pool starts
its workers). A person's serve may not make a Unix socket at all, so its server, which
:func:`start_ahead` starts, takes connections over a channel instead (see "the channel" below).

The server loads the pinned NVRTC (``cuda_toolchain.ensure_nvrtc``), which maps the builtins
library before a jail could refuse its dlopen. Where no CUDA driver is installed it also warms
NVRTC with one empty compile per arch. Where one is, it does not, because NVRTC's first compile
opens the driver and calls cuInit, which starts a driver thread (:func:`_driver_library`).
Then it waits, single-threaded, on the socket and never reads a request. Each connection forks one child,
which turns off core dumps and ptrace, caps its address space and CPU time, reads one request, then
Landlocks itself so it can read no file at all (``include_jail.restrict_to([])``: a source sent here
includes nothing, not even a toolkit header) or, for a request that says ``trusted_includes``, only
the directories of its ``-I`` options (KernelScope's NVRTC preview names the toolkit's include
directories, as KernelBox's jailed compiles do), makes itself unable to start a process
(``rsi_core.speculate.forbid_new_processes``) or to make a socket or use io_uring
(``include_jail.forbid_sockets``), compiles, replies and exits. A child whose
client hangs up first (a cancel, or a timeout) exits at once, so a compile nobody waits for stops.

Wire, one request per connection, each message a 4-byte big-endian length and UTF-8 JSON: request
``{"src": <base64>, "filename": str, "opts": [str], "trusted_includes": bool}``; reply ``{"rc", "log", "code": <base64>,
"is_cubin", "ptx"}``, or ``{"refused": why}`` (an option the server does not take), ``{"unavailable":
why}`` (the child could not jail itself) or ``{"error": why}``. Once warm the server prints one JSON
line on stdout, ``{"ready": pid, "nvrtc": {...}, "jailed": bool, "warm_up": "compile" | "load"}``
(and the code it runs), and then writes nothing more.
It exits when its owner exits, or after an idle spell with no connection.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import errno
import fcntl
import gc
import hashlib
import json
import os
import re
import resource
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

from rsi_core import fdpull, fdwait, forksafe, pidfd, proc, speculate

from .include_jail import (
    CHROOT_DIR_ENV,
    JAIL_ENV,
    JailUnavailable,
    forbid_sockets,
    include_dirs,
    jail_available,
    jail_backend,
    jail_required,
    landlock_abi,
    restrict_to,
)

#: what one message may hold; a longer one is refused before it is read
MAX_MESSAGE = 64 << 20
START_TIMEOUT_S = 180.0
COMPILE_TIMEOUT_S = 900.0
#: how long a forked child waits for its request before it exits
REQUEST_TIMEOUT_S = 30.0
#: how long a client waits to connect and to send its request
CONNECT_TIMEOUT_S = 30.0
#: a failed start is not retried for this long, so a broken host costs one try a minute
RETRY_AFTER_S = 60.0


def compile_in_process(nvrtc, src, filename, opts, *, keep_log=False):
    """NVRTC in this process -> ``(rc, log, code, is_cubin, ptx_text)``; success logs are read
    only when the jailed child asks."""
    err, prog = nvrtc.nvrtcCreateProgram(src, filename.encode(), 0, [], [])
    (rc,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    log_text = ""
    if rc != 0 or keep_log:
        err, log_size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b"\0" * log_size
        nvrtc.nvrtcGetProgramLog(prog, log)
        log_text = log.decode(errors="replace")
    if rc != 0:
        nvrtc.nvrtcDestroyProgram(prog)
        return rc, log_text, b"", False, None

    # Read PTX before destroying the program; it costs little beside the compile.
    ptx_raw = b""
    ptx_text: str | None = None
    err, ptx_size = nvrtc.nvrtcGetPTXSize(prog)
    if err == 0 and ptx_size > 0:
        ptx_buf = b"\0" * ptx_size
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        ptx_raw = bytes(ptx_buf)
        ptx_text = ptx_buf.rstrip(b"\0").decode(errors="replace")

    # Driver PTX loading needs the NUL terminator.
    err, cubin_size = nvrtc.nvrtcGetCUBINSize(prog)
    if err == 0 and cubin_size > 0:
        cubin = b"\0" * cubin_size
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        code, is_cubin = bytes(cubin), True
    else:
        code, is_cubin = ptx_raw, False
    nvrtc.nvrtcDestroyProgram(prog)
    return rc, log_text, code, is_cubin, ptx_text


def compile_here(src: bytes, filename: str, opts: List[str]) -> dict:
    """One compile in this process with the pinned NVRTC, as the server's reply (``code`` as
    bytes). For a caller whose own process is already a single-use jail; it applies none."""
    from .cuda_toolchain import ensure_nvrtc
    ensure_nvrtc()
    from cuda.bindings import nvrtc
    rc, log, code, is_cubin, ptx = compile_in_process(nvrtc, src, filename,
                                                      [o.encode() for o in opts], keep_log=True)
    return {"rc": int(rc), "log": log.rstrip("\0"), "code": code, "is_cubin": bool(is_cubin),
            "ptx": ptx}


# --- the wire -----------------------------------------------------------------------------------

#: the options a request may pass. None names a file, a directory or another program: an include
#: path, a pre-include or a trace file would widen what a compile reads or writes.
_ALLOWED_EXACT = frozenset({
    "--generate-line-info", "-lineinfo", "--use_fast_math", "-use_fast_math", "--restrict",
    "-restrict", "--extra-device-vectorization", "-extra-device-vectorization",
    "--relocatable-device-code=false", "-rdc=false",
    # KernelScope's builds: no quoted source line under a message (lineinfo_split/requote.py)
    "--brief-diagnostics=true",
    # KernelBox's KBOX_DEBUG_COMPILE builds, which an operator turns on: device code with debug info
    "--device-debug",
})
_ALLOWED_PREFIX = (
    "--gpu-architecture=", "-arch=", "--ftz=", "-ftz=", "--prec-div=", "-prec-div=",
    "--prec-sqrt=", "-prec-sqrt=", "--fmad=", "-fmad=", "--maxrregcount=", "-maxrregcount=",
    "-D", "--define-macro=", "-U", "--undefine-macro=",
    "-std=", "--std=", "-dopt=", "--dopt=",
)


#: ptxas switches a request may forward: code-generation only (an options or output file would
#: be a read or a write the server's own options never make)
_ALLOWED_PTXAS = re.compile(r"-O[0-3]|-v|--verbose|--?maxrregcount=[0-9]+"
                            r"|--?allow-expensive-optimizations(?:=(?:true|false))?"
                            r"|-dlcm=c[ag]|-dscm=(?:cg|wt)|--?warn-on-[a-z-]+")


def refused_option(opts) -> Optional[str]:
    """The first option the server does not take, or None."""
    for o in opts:
        if not isinstance(o, str):
            return repr(o)
        if o.startswith(("--ptxas-options=", "-Xptxas=")):
            if _ALLOWED_PTXAS.fullmatch(o.split("=", 1)[1]):
                continue
            return o
        if o in _ALLOWED_EXACT or o.startswith(_ALLOWED_PREFIX):
            continue
        return o
    return None


def send_msg(sock: socket.socket, obj) -> None:
    data = json.dumps(obj).encode()
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_msg(sock: socket.socket):
    """One message, or None at a clean end of stream."""
    head = _recv_exact(sock, 4)
    if head is None:
        return None
    (n,) = struct.unpack(">I", head)
    if n > MAX_MESSAGE:
        raise ValueError(f"a message of {n} bytes is over the {MAX_MESSAGE}-byte limit")
    body = _recv_exact(sock, n)
    if body is None or len(body) < n:
        raise ValueError("the stream ended inside a message")
    return json.loads(body.decode())


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            return bytes(buf) if buf else None
        buf += chunk
    return bytes(buf)


# --- the server ---------------------------------------------------------------------------------

_PR_SET_DUMPABLE = 4
#: what one compile may use, by default: address space added to its process's (MiB), and CPU seconds
MEM_MB = 8192
CPU_S = 600


def limit_compile(*, cpu_s: int = CPU_S) -> None:
    """This process will compile a stranger's source: no core file, not dumpable, and at most
    ``cpu_s`` CPU seconds, as each warm server child is. The address-space cap
    (:func:`cap_address_space`) comes after NVRTC has loaded."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0)
    _cap(resource.RLIMIT_CPU, cpu_s)


def cap_address_space(mem_mb: int = MEM_MB) -> None:
    """At most ``mem_mb`` MiB of address space more than this process holds now."""
    _cap(resource.RLIMIT_AS, _vm_size() + (mem_mb << 20))


def _cap(kind: int, value: int) -> None:
    """Hold the ``kind`` limit at ``value``, or at the hard limit this process was started under when that is
    lower: a process cannot raise its own hard limit (setrlimit raises ValueError), and the lower one holds a
    compile tighter still (an operator's LimitAS= or ulimit -t)."""
    hard = resource.getrlimit(kind)[1]
    if hard != resource.RLIM_INFINITY:
        value = min(value, hard)
    resource.setrlimit(kind, (value, value))


def _warm(nvrtc, archs) -> None:
    for arch in archs:
        rc = compile_in_process(nvrtc, b'extern "C" __global__ void kt_rtc_warm() {}\n',
                                "warm.cu", [f"--gpu-architecture={arch}".encode()])[0]
        if rc != 0:
            raise RuntimeError(f"NVRTC could not compile an empty kernel for {arch}")


#: the CUDA driver library, by the name NVRTC opens it under
_DRIVER_SONAME = "libcuda.so.1"


def _driver_library() -> Optional[str]:
    """The CUDA driver library that NVRTC's first compile would open, or None. NVRTC opens it to
    serve its driver-backed compile cache and calls cuInit, which starts a driver thread, so a
    server that compiled while one is installed could not fork safely.

    It is found without loading it, because loading it would map the driver into every child.
    ``ctypes.util.find_library`` is not used either, because it runs ldconfig and then a C
    compiler, and it reads LD_LIBRARY_PATH only through binutils. So this looks where the dynamic
    loader looks for a name opened from a library with no RUNPATH, as libnvrtc is: each
    LD_LIBRARY_PATH directory, the paths the loader's cache lists under that name
    (:func:`_cache_paths`), and the system directories. Finding a library NVRTC would not use
    costs only the warm-up compile, while missing one leaves the thread, which serve then refuses
    as before."""
    dirs = [d for d in re.split(r"[:;]", os.environ.get("LD_LIBRARY_PATH", "")) if d]
    paths = [os.path.join(d, _DRIVER_SONAME) for d in dirs]
    try:
        with open(_LD_CACHE, "rb") as fh:
            paths += _cache_paths(fh.read(), _DRIVER_SONAME.encode())
    except OSError:
        pass
    paths += [os.path.join(d, _DRIVER_SONAME) for d in _SYSTEM_LIB_DIRS]
    return next((p for p in paths if os.path.isfile(p)), None)


#: the dynamic loader's cache, which ldconfig writes
_LD_CACHE = "/etc/ld.so.cache"
_SYSTEM_LIB_DIRS = tuple(f"{root}/{os.uname().machine}-linux-gnu" for root in ("/lib", "/usr/lib")
                         ) + ("/lib64", "/usr/lib64", "/lib", "/usr/lib")
_CACHE_OLD = b"ld.so-1.7.0"
_CACHE_NEW = b"glibc-ld.so.cache1.1"


#: the longest path the loader takes (PATH_MAX), so a cache string longer than this is no path
_PATH_MAX = 4096


def _cache_paths(cache: bytes, name: bytes) -> List[str]:
    """The paths the dynamic loader's cache (the bytes of ``/etc/ld.so.cache``) lists under the
    library name ``name``, in the cache's order, or [] for a cache it cannot read. It matches
    the entry's name, not its path, because a name may map to a file of another name, as in a
    glibc-hwcaps directory. It reads the layouts glibc's dl-cache.h declares: the new format
    (a 48-byte header, then 24-byte entries whose string offsets count from that header), the old
    one (a 16-byte header, then 12-byte entries whose offsets count from the end of the entries),
    and the two together, where the loader reads only the new part, which follows the old
    entries at the next multiple of 8 bytes."""
    want = name + b"\0"

    def text(at):
        # a path is at most PATH_MAX bytes, so no entry scans further, whatever the cache holds
        end = cache.find(b"\0", at, at + _PATH_MAX) if 0 <= at < len(cache) else -1
        return cache[at:end] if end >= 0 else None

    def listed(base, first, count, size, layout):
        if first + count * size > len(cache):
            return []
        out, seen = [], set()
        for i in range(count):
            _flags, key, value = struct.unpack_from(layout, cache, first + i * size)[:3]
            # the name is compared in place, in len(name) + 1 bytes: no scan for the entries that
            # are not the driver, which are nearly all of them
            if not 0 <= base + key < len(cache) or cache[base + key:base + key + len(want)] != want:
                continue
            path = text(base + value)
            if path and path not in seen:       # a set: many entries cost linear time, not quadratic
                seen.add(path)
                out.append(os.fsdecode(path))
        return out

    new = 0
    if cache.startswith(_CACHE_OLD) and len(cache) >= 16:
        (count,) = struct.unpack_from("=I", cache, 12)
        end = 16 + count * 12
        new = (end + 7) & ~7
        if not cache.startswith(_CACHE_NEW, new):
            return listed(end, 16, count, 12, "=iII")
    if not cache.startswith(_CACHE_NEW, new) or len(cache) < new + 48:
        return []
    (count,) = struct.unpack_from("=I", cache, new + 20)
    return listed(new, new + 48, count, 24, "=iIIIQ")


def _vm_size() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")


def _exit_on_hangup(conn: socket.socket) -> None:
    """End this child once its client hangs up. The client sends one request and then only reads,
    so its socket turning readable, or closed, means the client gave up (``compile_warm``'s cancel
    or timeout closes it), and the compile it no longer waits for stops with the child instead of
    running to its CPU cap."""
    fd = conn.fileno()

    def watch():
        poller = select.poll()
        poller.register(fd, select.POLLIN | getattr(select, "POLLRDHUP", 0))
        while True:
            try:
                if poller.poll():
                    os._exit(0)
            except InterruptedError:
                continue
            except OSError:
                return

    try:
        threading.Thread(target=watch, daemon=True, name="nvrtc-hangup").start()
    except Exception:       # no thread to spare under the address-space cap: the compile runs out
        pass


def _child(conn: socket.socket, nvrtc, *, jailed: bool, as_bytes: int, cpu_s: int,
           made_by: Optional[dict] = None) -> None:
    """One compile, then exit; never returns. ``made_by`` (the server's code and NVRTC, as
    identity() names them) goes with every reply, so a caller can tell which server compiled."""
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0)
        resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        conn.settimeout(REQUEST_TIMEOUT_S)
        req = recv_msg(conn)
        if req is None:
            return
        opts = req.get("opts") or []
        # a caller's own -I options (trusted_includes: KernelScope's preview names the toolkit's
        # include directories) name the directories the jail below lets this child read, so they
        # widen no read; every other option meets the allowlist
        read_dirs = include_dirs(opts) if req.get("trusted_includes") is True else []
        bad = refused_option([o for o in opts if not (read_dirs and include_dirs([o]))])
        if bad is not None:
            send_msg(conn, {"refused": f"the NVRTC server does not take the option {bad}"})
            return
        if jailed:
            try:
                restrict_to(read_dirs)
                # NVRTC never starts a process, so one that a source took over can leave none behind: this child is
                # its server's, so no build that sent it the source could stop what it left
                speculate.forbid_new_processes()
                # nor may it make a socket or a socket pair, connect, bind, listen or use io_uring
                # (include_jail.forbid_sockets); the connection this child replies on keeps working
                forbid_sockets()
            except (JailUnavailable, OSError) as exc:
                send_msg(conn, {"unavailable": str(exc)})
                return
        _exit_on_hangup(conn)
        rc, log, code, is_cubin, ptx = compile_in_process(
            nvrtc, base64.b64decode(req["src"]), str(req.get("filename") or "kernel.cu"),
            [o.encode() for o in opts], keep_log=True)
        send_msg(conn, {"rc": int(rc), "log": log.rstrip("\0"),
                        "code": base64.b64encode(code).decode(), "is_cubin": bool(is_cubin),
                        "ptx": ptx, "made_by": made_by})
    except BaseException as exc:             # the reply is the only channel back
        with contextlib.suppress(OSError):
            send_msg(conn, {"error": f"{type(exc).__name__}: {exc}"})
    finally:
        os._exit(0)


def serve(sock_path: str, archs, *, owner_pid: Optional[int], idle_exit_s: float,
          mem_mb: int, cpu_s: int, max_children: int, channel_fd: Optional[int] = None,
          channel_pull: bool = False) -> int:
    """Run the fork server on ``sock_path`` until its owner exits or it idles out. With
    ``channel_fd`` it binds nothing and takes each connection a client sends over that channel
    (:func:`_received`), and it also exits once no client holds the channel."""
    from .cuda_toolchain import ensure_nvrtc, nvrtc_identity
    rep = ensure_nvrtc()
    from cuda.bindings import nvrtc
    jailed = jail_required()
    if jailed and not jail_available():
        print(json.dumps({
            "unavailable": "this host has neither Landlock nor a valid chroot directory "
            f"({CHROOT_DIR_ENV}), so a compile cannot be jailed (the operator can set "
            f"{JAIL_ENV}=off)"
        }), flush=True)
        return 3
    if _driver_library() is None:
        _warm(nvrtc, archs)
        warm_up = "compile"
    else:
        # A compile here would start the driver's thread (_driver_library), so the server only
        # loads NVRTC, and the builtins library is mapped already (ensure_nvrtc, and
        # nvrtc_identity below). Each child then makes NVRTC's first compile itself, which cost
        # about 1 ms more than under a compile-warmed parent on a GPU box (a median of 18.7
        # against 17.7 ms, 4 runs of 25 jailed compiles of a small kernel each). A jailed child
        # cannot read the driver, so its compile skips the driver cache and logs nothing.
        nvrtc.nvrtcVersion()
        warm_up = "load"
    if len(os.listdir("/proc/self/task")) != 1:
        # a fork copies only the forking thread, so another thread's held lock would hang a child
        print(json.dumps({"unavailable": "NVRTC left threads running after its warm-up, so "
                          "this process cannot fork compiles safely"}), flush=True)
        return 3
    owner_fd = None
    if owner_pid:
        try:
            owner_fd = pidfd.PidFd(owner_pid)
        except OSError:
            return 4                          # the owner is gone already
    bound = None
    if channel_fd is not None:
        listener = socket.socket(fileno=channel_fd)
    else:
        old_umask = os.umask(0o077)
        try:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(sock_path)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(sock_path)
        finally:
            os.umask(old_umask)
        listener.listen(64)
        bound = os.stat(sock_path)
    as_bytes = _vm_size() + (mem_mb << 20)
    nvrtc_lib = {k: rep.get(k) for k in ("version", "path", "source")}
    # what compiles here, by content: a build memo keys on it
    nvrtc_lib["identity"] = nvrtc_identity()
    # the code this server loaded, so a caller reuses it only while a new one would load the same
    # (rsi_core.identity.would_load); None when it cannot be named, and then no caller reuses it
    from rsi_core import identity
    loaded = identity.code()
    code = None if loaded is None else {"sha": loaded.sha, "modules": loaded.modules,
                                        "files": loaded.files, "search": loaded.search}
    ready = {"ready": os.getpid(), "jailed": jailed, "nvrtc": nvrtc_lib, "code": code,
             "warm_up": warm_up}
    if channel_pull:
        # every client of this channel names its connection for the server to take, one started
        # afresh included, which was never told the pull is on (_connect_channel)
        ready["channel_pull"] = True
    if loaded is None:
        # what the process that started it checks before reusing it: no file it loaded changed
        # after this line
        ready["unnamed"] = {"at": time.time_ns(), "files": sorted(
            {f for m in list(sys.modules.values())
             if isinstance(f := getattr(m, "__file__", None), str)})}
    print(json.dumps(ready), flush=True)
    made_by = {"code": _named(code, os.getpid()), "nvrtc": nvrtc_lib}
    devnull = os.open(os.devnull, os.O_RDWR)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    os.close(devnull)
    # children share the warm heap copy-on-write: keep the collector off its pages
    gc.freeze()

    children: set = set()
    last = time.monotonic()
    watch = [listener] + ([owner_fd] if owner_fd is not None else [])
    try:
        while True:
            _reap(children, block=False)
            # at the cap, wait only for the owner: the backlog holds new connections meanwhile
            full = len(children) >= max_children
            ready = fdwait.ready(watch[1:] if full else watch, fdwait.READ, 0.05 if full else 1.0)
            if owner_fd is not None and owner_fd in ready:
                return 0
            if full or listener not in ready:
                if not children and time.monotonic() - last > idle_exit_s:
                    return 0
                continue
            if bound is None:
                conn = _received(listener, pull=channel_pull)
                if conn is None:
                    continue
            else:
                conn, _ = listener.accept()
            last = time.monotonic()
            pid = os.fork()
            if pid == 0:
                listener.close()
                if owner_fd is not None:
                    owner_fd.close()
                _child(conn, nvrtc, jailed=jailed, as_bytes=as_bytes, cpu_s=cpu_s,
                       made_by=made_by)
            conn.close()
            children.add(pid)
    except EOFError:
        return 0                              # no client holds the channel any more
    finally:
        if owner_fd is not None:
            owner_fd.close()
        # the ready line stays: a memo key reads the library from it without starting a server.
        # A server retired for old code finds its replacement's socket there, which it leaves.
        with contextlib.suppress(OSError):
            now = os.stat(sock_path)
            if bound is not None and (now.st_dev, now.st_ino) == (bound.st_dev, bound.st_ino):
                os.unlink(sock_path)


#: what the server writes on a connection it took by rsi_core.fdpull, so its client may close its copy
_TAKEN = b"T"


def _received(channel: socket.socket, pull: bool = False) -> Optional[socket.socket]:
    """The connection one client sent over ``channel`` (:func:`_connect_channel`), or None for a
    message that brought no socket. EOFError once no process holds the channel's client end.
    With ``pull`` the client named its end and this process takes it (rsi_core.fdpull): a person's
    serve passes no descriptor over a socket."""
    if pull:
        from rsi_core import fdpull
        try:
            (fd,) = fdpull.taken_without_answer(channel, 1)
        except (BlockingIOError, InterruptedError):
            return None
        except EOFError:
            if _hung_up(channel):
                raise
            return None
        except (OSError, ValueError, struct.error):    # not a hand-over, or the kernel refused the take
            return None
        conn = socket.socket(fileno=fd)
        try:
            conn.sendall(_TAKEN)
            return conn
        except OSError:
            conn.close()
            return None
    try:
        msg, fds, _flags, _addr = socket.recv_fds(channel, 16, 1)
    except (BlockingIOError, InterruptedError):
        return None
    if not msg and not fds:
        # An empty record reads just like the end of the stream, and any client can send one, so
        # only a hang-up ends the server; a hung-up channel also stays readable, so it must end.
        if _hung_up(channel):
            raise EOFError
        return None
    for fd in fds[1:]:
        os.close(fd)
    if not fds:
        return None
    try:
        return socket.socket(fileno=fds[0])
    except OSError:                           # not a socket
        os.close(fds[0])
        return None


def _reap(children: set, *, block: bool) -> None:
    while children:
        try:
            pid, _status = os.waitpid(-1, 0 if block else os.WNOHANG)
        except ChildProcessError:
            children.clear()
            return
        if pid == 0:
            return
        children.discard(pid)
        if block:
            return


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kerneltools.nvrtc_compile",
                                 description="The warm NVRTC compile server: one jailed, forked "
                                             "child per compile.")
    ap.add_argument("--socket", required=True,
                    help="the Unix socket path to listen on; with --channel-fd, only the name the "
                         "server's lock and ready line go by, and nothing is bound there")
    ap.add_argument("--channel-fd", type=int, default=None,
                    help="take connections over this inherited SOCK_SEQPACKET socket instead "
                         "(start_ahead's, in a process that may not make a Unix socket)")
    ap.add_argument("--channel-pull", action="store_true",
                    help="clients name their connection and the server takes it (rsi_core.fdpull), "
                         "where a person's serve may pass no descriptor over a socket")
    ap.add_argument("--arch", action="append", default=[],
                    help="an arch to warm (repeatable; default sm_100a)")
    ap.add_argument("--owner-pid", type=int, default=None, help="exit when this process exits")
    ap.add_argument("--idle-exit", type=float, default=1800.0,
                    help="exit after this many seconds with no connection (default 1800)")
    ap.add_argument("--mem-mb", type=int, default=MEM_MB,
                    help="address space one compile may add to the warm server's (default 8192)")
    ap.add_argument("--cpu-s", type=int, default=CPU_S,
                    help="CPU seconds one compile may use (default 600)")
    ap.add_argument("--max-children", type=int, default=8,
                    help="compiles that may run at once (default 8)")
    ap.add_argument("--die-with-parent", action="store_true",
                    help="die with the process that started it, the warm-up included, which the "
                         "owner watch does not cover (start_ahead's server, whose owner it is)")
    a = ap.parse_args(argv)
    if a.die_with_parent:
        try:
            proc.set_pdeathsig(signal.SIGKILL, expected_ppid=a.owner_pid)
        except OSError:
            return 4                          # the tie was refused, or the owner is gone already
    return serve(a.socket, a.arch or ["sm_100a"], owner_pid=a.owner_pid,
                 idle_exit_s=a.idle_exit, mem_mb=a.mem_mb, cpu_s=a.cpu_s,
                 max_children=max(1, a.max_children), channel_fd=a.channel_fd,
                 channel_pull=a.channel_pull)


# --- the client ---------------------------------------------------------------------------------

# a fork taken while another thread held the start lock must not inherit it held, and a forked
# worker's servers are its parent's, not its own to reap
_lock = forksafe.fresh(threading.Lock())
_failed: Optional[Tuple[float, str]] = None
_started: Dict[str, subprocess.Popen] = forksafe.fresh({})
#: the channel's client end and its inode, once start_ahead started a server on one; every process
#: forked from this one keeps it (see "the channel" below)
_channel: Optional[Tuple[socket.socket, int]] = None
#: the socket path beside which the channel's server writes its ready line
_channel_path: Optional[str] = None


def _identity() -> str:
    """The socket's name: the interpreter, the jail mode and backend, and the environment a
    server starts with, so a caller never reaches a server that compiles differently (an
    unjailed one above all). The code it runs is checked on top (_holds)."""
    h = hashlib.sha256(os.path.realpath(sys.executable).encode())
    h.update(f"\0jail={int(jail_required())}\0backend={jail_backend()}\0".encode())
    env = _server_env()
    for k in sorted(env):
        if k.startswith(("KBOX_NVRTC_", "KBOX_CUDA_", "CUDA_", "NVRTC_", "LD_")) or \
                k in ("PATH", "PYTHONPATH"):
            h.update(f"{k}={env[k]}\0".encode())
    return h.hexdigest()[:16]


def _holds(info: dict) -> Optional[bool]:
    """Whether the server whose ready line is ``info`` runs the code a server started now would
    load: the modules it reported, each the same on disk now with nothing shadowing it (an edit
    to anything it imports starts a new server). None when it could not name its code (a file it
    loaded changed as it started), which a restart need not cure."""
    from rsi_core import identity
    code = info.get("code")
    if code is None and "ready" in info:
        return None
    return isinstance(code, dict) and isinstance(code.get("modules"), dict) and \
        isinstance(code.get("files"), dict) and isinstance(code.get("search"), list) and \
        identity.would_load(code["modules"], code["files"], code["search"])


def _usable(sock_path: str, info: Optional[dict] = None) -> bool:
    """A server to send compiles to: one whose code holds, or one this process started whose
    code it could not name (a restart would most likely give another such) while no file it
    loaded has changed since it became ready. ``info``: its ready line, read once by a caller
    that keys on it."""
    info = server_info(sock_path) if info is None else info
    holds = _holds(info)
    if holds is None:
        proc = _started.get(sock_path)
        unnamed = info.get("unnamed") or {}
        at, files = unnamed.get("at"), unnamed.get("files")
        if proc is None or proc.poll() is not None or not isinstance(at, int) or \
                not isinstance(files, list):
            return False
        for f in files:
            try:
                st = os.stat(f)
            except OSError:
                return False
            if max(st.st_mtime_ns, st.st_ctime_ns) >= at:
                return False
        return True
    return holds


def _alive(sock_path: str) -> bool:
    """Whether the server whose ready line is beside ``sock_path`` still holds its socket: one
    that exits removes it. A killed server leaves its socket, and the next compile, which cannot
    connect, starts another, whose replies name it (made_by). On a channel: whether the server
    still holds the channel's other end."""
    if not isinstance(server_info(sock_path).get("ready"), int):
        return False
    return _channel_open() if _channel is not None else os.path.exists(sock_path)


def _retire(sock_path: str) -> None:
    """Take a server whose code is out of date off its socket, so the next start binds there; it
    finishes what it runs and idles out."""
    for path in (sock_path, sock_path + ".json"):
        with contextlib.suppress(OSError):
            os.unlink(path)


#: a socket directory set by the process's owner (private_link), used instead of the shared one
SOCKET_DIR_ENV = "KBOX_NVRTC_SOCKET_DIR"


def _private_dir() -> str:
    """A directory only this user can reach, short enough for a socket path (sun_path holds 108
    bytes, which a test runner's deep TMPDIR overflows, so the fallback is /tmp itself), or the
    one :data:`SOCKET_DIR_ENV` names, which must already be such a directory."""
    named = os.environ.get(SOCKET_DIR_ENV)
    if named:
        st = os.stat(named)                 # through its link (private_link)
        if st.st_uid != os.getuid() or (st.st_mode & 0o077) or not stat.S_ISDIR(st.st_mode):
            raise OSError(f"{named} is not a private directory of this user")
        return named
    d = _shared_dir()
    os.makedirs(d, mode=0o700, exist_ok=True)
    st = os.lstat(d)
    if st.st_uid != os.getuid() or (st.st_mode & 0o077) or not os.path.isdir(d):
        raise OSError(f"{d} is not a private directory of this user")
    return d


def _shared_dir() -> str:
    base = os.environ.get("XDG_RUNTIME_DIR") or ""
    if not (base and len(base) < 40 and os.path.isdir(base)
            and os.stat(base).st_uid == os.getuid()):
        base = "/tmp"
    return os.path.join(base, f"kt-nvrtc-{os.getuid()}")


def link_path(real_dir: str) -> str:
    """Where :func:`private_link` puts the short link to ``real_dir``."""
    tag = hashlib.sha256(os.path.realpath(real_dir).encode()).hexdigest()[:16]
    return os.path.join(_shared_dir(), f"p-{tag}")


def private_link(real_dir: str) -> str:
    """Make ``real_dir`` (0700) and a short link to it in this user's private socket directory
    -> the link, for :data:`SOCKET_DIR_ENV`. A process that may write only inside its own deep
    directory (a person's confined serve) keeps its server's socket, lock and ready line there,
    and reaches them through the link, which fits sun_path; following a link needs no right on the
    directory that holds it. Links whose directory is gone are removed, under one lock with every
    link's making, so a returning caller's new directory never loses its link to the sweep."""
    link = link_path(real_dir)
    d = os.path.dirname(link)
    os.makedirs(d, mode=0o700, exist_ok=True)
    st = os.lstat(d)
    if st.st_uid != os.getuid() or (st.st_mode & 0o077) or not stat.S_ISDIR(st.st_mode):
        raise OSError(f"{d} is not a private directory of this user")
    lock_fd = os.open(os.path.join(d, "links.lock"), os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        os.makedirs(real_dir, mode=0o700, exist_ok=True)
        real = os.path.realpath(real_dir)
        if os.stat(real).st_uid == os.getuid():
            os.chmod(real, 0o700)           # a directory that was there already closes too
        for name in os.listdir(d):
            path = os.path.join(d, name)
            if name.startswith("p-") and os.path.islink(path) and not os.path.exists(path):
                with contextlib.suppress(OSError):
                    os.unlink(path)
        try:
            if os.readlink(link) == real:
                return link
        except OSError:
            pass
        tmp = f"{link}.{os.getpid()}.tmp"
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        os.symlink(real, tmp)
        os.replace(tmp, link)
        return link
    finally:
        os.close(lock_fd)


def _server_env() -> Dict[str, str]:
    from rsi_core.paths import child_pythonpath
    from rsi_core.proc import tool_env
    env = tool_env(extra_prefixes=("KBOX_NVRTC_", "KBOX_CUDA_"),
                   extra_allow=("NVRTC_DEBUG", "XDG_CACHE_HOME", "VIRTUAL_ENV"))
    env["PYTHONPATH"] = child_pythonpath(["kerneltools", "rsi_core"],
                                         os.environ.get("PYTHONPATH", ""))
    return env


def server(archs=("sm_100a",), owner_pid: Optional[int] = None
           ) -> Tuple[Optional[str], Optional[str]]:
    """``(socket path, None)`` of a running server, starting one when none answers, or
    ``(None, why)``. ``owner_pid``: whose exit ends a server this call starts (this process by
    default); ``archs``: what a new server warms."""
    global _failed
    for path, proc in list(_started.items()):
        if proc.poll() is not None:            # it exited (idle or owner gone): reap it
            _started.pop(path, None)
    if _failed is not None and time.monotonic() < _failed[0]:
        return None, _failed[1]
    try:
        sock_path = _sock_path()
    except OSError as exc:
        return None, f"no private directory for the NVRTC socket ({exc})"
    try:
        if _connects(sock_path) and _usable(sock_path):
            return sock_path, None
    except PermissionError:
        # a process under a person's system call filter that holds no channel (one that was
        # exec'd): a server it started could not bind either, so it starts none
        return None, ("this process may not make a Unix socket, and it holds no channel to an "
                      "NVRTC compiler")
    from rsi_core import serve_mode
    if serve_mode.keep_nothing():
        # a server started now would outlive a request that keeps nothing, so such a request compiles only
        # through one already running (a channel this process holds, or a server another request started)
        return None, "this request keeps nothing, so it starts no NVRTC compiler, and none is running"
    with _lock:
        try:
            lock_fd = _open_lock(sock_path)
        except OSError as exc:
            return None, f"the NVRTC socket's lock could not be opened ({exc.strerror})"
        try:
            # start_ahead holds this lock until its server is ready, so this waits for it
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if _connects(sock_path) and _usable(sock_path):
                why = None
            elif _channel is not None:
                # One server per channel: a server started now, inside this process's jail, could
                # not name its code, and no process forked before it could reach it.
                failed = server_info(sock_path).get("unavailable")
                why = (f"{failed.rstrip('.')}, and this serve starts no other"
                       if isinstance(failed, str) else
                       "the NVRTC compiler this serve started is gone or runs other code, and "
                       "this serve starts no other")
            else:
                _retire(sock_path)
                why = _start(sock_path, owner_pid or os.getpid(), archs)
        finally:
            os.close(lock_fd)
        if why:
            _failed = (time.monotonic() + RETRY_AFTER_S, why)
            return None, why
    return sock_path, None


def _connects(sock_path: str) -> bool:
    """Whether the server answers: a connect to ``sock_path``, or on a channel whether the server
    still holds its end. PermissionError where this process may not make a Unix socket."""
    if _channel is not None:
        return _channel_open()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(sock_path)
        return True
    except OSError:
        return False
    finally:
        s.close()


def _start(sock_path: str, owner_pid: int, archs) -> Optional[str]:
    try:
        proc = _spawn(sock_path, owner_pid, archs)
    except OSError as exc:
        return f"the NVRTC compiler could not start ({exc.strerror})"
    return _await_ready(sock_path, proc)


def _spawn(sock_path: str, owner_pid: int, archs, idle_exit_s: Optional[float] = None,
           die_with_parent: bool = False, channel: Optional[socket.socket] = None):
    argv = [sys.executable, "-m", "kerneltools.nvrtc_compile", "--socket", sock_path,
            "--owner-pid", str(owner_pid)]
    for a in archs:
        argv += ["--arch", a]
    if idle_exit_s is not None:
        argv += ["--idle-exit", str(idle_exit_s)]
    if die_with_parent:
        argv.append("--die-with-parent")
    if channel is not None:
        argv += ["--channel-fd", str(channel.fileno())]
        from rsi_core import fdpull
        if fdpull.on():
            argv.append("--channel-pull")
    return subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=_server_env(), cwd="/",
                            start_new_session=True,
                            pass_fds=() if channel is None else (channel.fileno(),))


#: how long start_ahead waits for another holder of its socket's lock before it starts no server
START_LOCK_WAIT_S = 5.0


def _open_lock(sock_path: str) -> int:
    """The socket's lock file, opened only as a regular file, never through a link and never by waiting for a FIFO's
    writer: a person's serve keeps it in its own folder (private_link), where the person's code can put anything at this
    name before the serve's file layers are on (start_ahead)."""
    path = sock_path + ".lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "the NVRTC socket's lock is not a regular file", path)
        return fd
    except BaseException:
        os.close(fd)
        raise


def start_ahead(archs):
    """Start the warm server now, for a caller about to confine itself -> the function that waits
    for it to be ready -> None, or why it did not start. A server started inside a person's read
    jail could not read its own /proc files, so it could not name its code or its NVRTC library
    for a build memo's key; this one starts before the jail, as a shared serve's does, and lives
    while the caller does: it dies with the caller's process, even during its warm-up, so call
    this from the thread that lives as long as the process (its main thread). Its socket's lock is held until the function returns,
    so a compile meanwhile waits for this server (:func:`server`) instead of starting its own; another
    holder of that lock is waited for START_LOCK_WAIT_S at most, and then BlockingIOError is raised.
    Call the function after confining, on a thread of its own. None, starting nothing, where
    compiles are not jailed (jail_required): outside the caller's confinement, such a server's
    compiles could read whatever this user can.

    The server takes its connections over a channel, not a socket path, because a person's serve
    may not make a Unix socket (personal_backend.syscall_filter), and this process and every
    process it forks after this call reach it there and start no other (:func:`server`)."""
    global _channel, _channel_path
    if not jail_required():
        return None
    sock_path = os.path.join(_private_dir(), _identity() + ".sock")
    mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    lock_fd = None
    try:
        lock_fd = _open_lock(sock_path)
        deadline = time.monotonic() + START_LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        _retire(sock_path)
        # the caller's thread lives as long as it does: a server stuck in its warm-up dies with it
        proc = _spawn(sock_path, os.getpid(), archs, idle_exit_s=float("inf"),
                      die_with_parent=True, channel=theirs)
    except BaseException:
        if lock_fd is not None:
            os.close(lock_fd)
        mine.close()
        raise
    finally:
        theirs.close()                     # the server's end is the server's alone
    # a full channel (a server at its cap) holds a sender no longer than a full backlog would
    mine.settimeout(CONNECT_TIMEOUT_S)
    if _channel is not None:
        _channel[0].close()
    _channel, _channel_path = (mine, os.fstat(mine.fileno()).st_ino), sock_path
    speculate.keep_in_children(mine.fileno())       # a speculation child compiles there too

    def ready() -> Optional[str]:
        try:
            why = _await_ready(sock_path, proc)
            if why:
                # where its ready line would be, so that every process holding the channel names
                # it (server), because a caller may drop this answer, as a person's serve does
                with contextlib.suppress(OSError):
                    with open(sock_path + ".json", "w") as fh:
                        json.dump({"unavailable": why}, fh)
            return why
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)     # a forked child's copy must not keep it held
            os.close(lock_fd)
    return ready


# --- the channel ---------------------------------------------------------------------------------
# A person's serve runs under a system call filter that refuses socket() in the Unix domain,
# because Landlock does not govern a connect to a path socket such as the owner's user manager
# (personal_backend.syscall_filter). A stream or seqpacket socketpair() stays. So start_ahead
# starts its server on a channel: a SOCK_SEQPACKET socket pair whose one end the server inherits,
# and whose other end this process and every process it forks later hold. A compile makes a socket
# pair and sends one end over the channel, one end per message, which arrives whole, so concurrent
# senders never mix. The server takes each end it receives as an accepted connection, and the
# exchange after that, a cancel by closing it included, is the one a path socket carries.


def _held_channel() -> Optional[socket.socket]:
    """This process's channel, when it still holds it where start_ahead put it (a descriptor that
    something closed and that now names another file is not it)."""
    if _channel is None:
        return None
    sock, ino = _channel
    try:
        st = os.fstat(sock.fileno())
    except (OSError, ValueError):
        return None
    return sock if stat.S_ISSOCK(st.st_mode) and st.st_ino == ino else None


def held_channel() -> Optional[Tuple[int, str]]:
    """(the descriptor of this process's channel, its server's socket path), for a child it starts with
    exec (``pass_fds``) that adopts them (:func:`adopt_channel`), or None when it holds none. A child
    under the same system call filter makes no Unix socket of its own, so without them the child
    compiles with nvcc."""
    ch = _held_channel()
    return None if ch is None or _channel_path is None else (ch.fileno(), _channel_path)


def adopt_channel(fd: int, sock_path: str) -> None:
    """Reach the server over the channel descriptor ``fd`` the parent passed (:func:`held_channel`),
    as a process forked after :func:`start_ahead` does, and read its ready line beside ``sock_path``,
    the parent's name for it: a child whose environment differs would name another."""
    global _channel, _channel_path
    sock = socket.socket(fileno=fd)
    sock.settimeout(CONNECT_TIMEOUT_S)
    _channel, _channel_path = (sock, os.fstat(fd).st_ino), sock_path
    speculate.keep_in_children(fd)


def _sock_path() -> str:
    """The server's socket path: the channel's, else this process's own name for one."""
    return _channel_path or os.path.join(_private_dir(), _identity() + ".sock")


def _hung_up(sock: socket.socket) -> bool:
    """Whether every holder of ``sock``'s other end has closed it."""
    poller = select.poll()
    poller.register(sock.fileno(), select.POLLIN)
    return any(ev & (select.POLLHUP | select.POLLERR | select.POLLNVAL) for _fd, ev in poller.poll(0))


def _channel_open() -> bool:
    """Whether this process holds its channel and the server still holds the other end: a server
    that exited shows as a hang-up."""
    ch = _held_channel()
    return ch is not None and not _hung_up(ch)


def _connect_channel() -> socket.socket:
    """A connection to the server over this process's channel: a socket pair whose other end
    travels to the server, which forks one compile for it as it would for an accepted socket."""
    ch = _held_channel()
    if ch is None:
        raise ConnectionRefusedError("this process no longer holds its NVRTC channel")
    from rsi_core import fdpull
    mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        if fdpull.on() or server_info(_sock_path()).get("channel_pull"):
            # The server takes ``theirs`` out of this process when it has a free child, and says so
            # with one byte on the pair itself, which the reply's reader waits for under the
            # caller's own cancel and timeout (_recv_reply). Until then this process keeps
            # ``theirs`` open. If it gives up first and closes it, the server refuses the stale
            # name (fdpull names a file, not only a number).
            fdpull.offer(ch, [theirs.fileno()])
            _offered[mine.fileno()] = theirs
            return mine
        fdpull.send_fds_checked(ch, [b"c"], [theirs.fileno()])
    except BaseException:
        mine.close()
        theirs.close()
        raise
    theirs.close()
    return mine


#: connection's descriptor -> the other end this process still holds for the server to take
_offered: dict = {}


def _drop_offer(s: socket.socket) -> None:
    """Close the end of ``s`` this process kept for the server, taken or not."""
    theirs = _offered.pop(s.fileno(), None) if s.fileno() >= 0 else None
    if theirs is not None:
        theirs.close()


def _await_ready(sock_path: str, proc) -> Optional[str]:
    line = b""
    deadline = time.monotonic() + START_TIMEOUT_S
    while not line.endswith(b"\n") and time.monotonic() < deadline:
        if fdwait.readable(proc.stdout, 0.5):
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            line += chunk
    try:
        ready = json.loads(line.decode() or "null")
    except ValueError:
        ready = None
    if not isinstance(ready, dict) or "ready" not in ready:
        err = b""
        with contextlib.suppress(Exception):
            proc.kill()
            proc.wait(timeout=10)
            err = proc.stderr.read()[-600:]
        why = ready.get("unavailable") if isinstance(ready, dict) else None
        if not why:
            lines = err.decode(errors="replace").strip().splitlines()
            why = lines[-1] if lines else "it printed no ready line"
        return "the NVRTC compiler did not start: " + why
    proc.stdout.close()
    proc.stderr.close()
    _started[sock_path] = proc
    with contextlib.suppress(OSError):
        with open(sock_path + ".json", "w") as fh:
            json.dump(ready, fh)
    return None


def server_info(sock_path: str) -> dict:
    """What the server said when it became ready (its pid, NVRTC version and path, whether it
    jails), ``{"unavailable": why}`` for a server start_ahead started that did not become ready,
    or {}."""
    try:
        with open(sock_path + ".json") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def identity(archs=("sm_100a",)) -> Optional[dict]:
    """What decides a warm compile's bytes besides its request, for a build memo's key: the code
    the server loaded (rsi_core.identity.code, by its sha) and the NVRTC library it compiles with
    (path, version, and its content identity with its builtins, cuda_toolchain.nvrtc_identity),
    or None when no server runs or can start, or either cannot be named. A server that started
    before left its ready line beside the socket, so that is read without reaching it (a probe
    costs the server a fork)."""
    try:
        sock_path = _sock_path()
    except OSError:
        return None
    info = server_info(sock_path)
    # a server that is gone answers nothing: the next compile starts one, which may load other
    # files, so it is started now and named. The ready line checked is the one keyed on; a
    # server replaced after that is caught by the compile's made_by.
    if not info.get("nvrtc") or not _alive(sock_path) or not _usable(sock_path, info):
        sock_path, why = server(archs)
        if why:
            return None
        info = server_info(sock_path)
    code, lib = info.get("code"), dict(info.get("nvrtc") or {})
    if not lib:
        return None
    return {"code": _named(code, info.get("ready")), "nvrtc": lib}


def _named(code, pid) -> str:
    """The name a build memo keys a server's code on: its code sha, or for a server that could
    not name its code, the server itself, so nothing another server made answers for it."""
    return code["sha"] if isinstance(code, dict) and code.get("sha") else f"unnamed:{pid}"


def compile_warm(src: bytes, filename: str, opts: List[str], *, cancel=None,
                 owner_pid: Optional[int] = None, timeout: Optional[float] = None,
                 trusted_includes: bool = False) -> Tuple[Optional[dict], Optional[str]]:
    """``(reply, None)`` from the warm server (``rc``, ``log``, ``code`` as bytes, ``is_cubin``,
    ``ptx``, and ``made_by``: the server's code and NVRTC as :func:`identity` names them, which a
    build memo compares with its key), or ``(None, why)`` when NVRTC did not run (``"cancelled"`` when ``cancel()`` turned
    true first, ``"timed out"`` past ``timeout`` seconds, default :data:`COMPILE_TIMEOUT_S`).
    ``trusted_includes``: the caller built every ``-I`` option itself, and the child may read
    those directories alone. ``opts`` lead with ``--gpu-architecture=``, which a new server warms."""
    archs = tuple(o.split("=", 1)[1] for o in opts if o.startswith("--gpu-architecture="))
    s = None
    # a running server answers the connect itself (a separate probe would cost it a fork); one
    # that is gone, or idled out since, is started again once
    for attempt in range(2):
        try:
            sock_path = _sock_path()
            if not _usable(sock_path):
                raise ConnectionRefusedError("the server's code is not what a start loads now")
            if _channel is not None:
                s = _connect_channel()
                s.settimeout(CONNECT_TIMEOUT_S)  # a full socket buffer blocks no longer
                break
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(CONNECT_TIMEOUT_S)     # a full backlog or socket buffer blocks no longer
            s.connect(sock_path)
            break
        except OSError:
            if s is not None:
                s.close()
                s = None
            if attempt:
                return None, "the NVRTC compiler does not answer on its socket"
            _, why = server(archs or ("sm_100a",), owner_pid)
            if why:
                return None, why
    try:
        send_msg(s, {"src": base64.b64encode(src).decode(), "filename": filename, "opts": opts,
                     **({"trusted_includes": True} if trusted_includes else {})})
        reply = _recv_reply(s, cancel, COMPILE_TIMEOUT_S if timeout is None else timeout)
    except (OSError, ValueError) as exc:
        return None, f"the NVRTC compiler stopped answering ({exc})"
    finally:
        _drop_offer(s)
        s.close()
    if reply in ("cancelled", "timed out"):
        return None, reply
    if not isinstance(reply, dict):
        return None, "the NVRTC compiler sent no reply"
    for key in ("refused", "unavailable", "error"):
        if key in reply:
            return None, f"the NVRTC compiler {key}: {reply[key]}"
    reply["code"] = base64.b64decode(reply.get("code") or "")
    return reply, None


def _recv_reply(s: socket.socket, cancel, timeout: float):
    buf = bytearray()
    need = None
    deadline = time.monotonic() + timeout
    while True:
        if cancel is not None and cancel():
            return "cancelled"
        if time.monotonic() > deadline:
            return "timed out"
        if not fdwait.readable(s, 0.05):
            if s.fileno() in _offered:
                # the server has not taken this connection yet, and this process holds its other
                # end itself, so a server that died shows only on the channel
                ch = _held_channel()
                if ch is None or _hung_up(ch):
                    return None
            continue
        chunk = s.recv(1 << 20)
        if not chunk:
            return None
        if s.fileno() in _offered:
            # the first byte is the server's word that it took this connection
            if chunk[:1] != _TAKEN:
                return None
            _drop_offer(s)
            chunk = chunk[1:]
        buf += chunk
        if need is None and len(buf) >= 4:
            need = 4 + struct.unpack(">I", bytes(buf[:4]))[0]
            if need - 4 > MAX_MESSAGE:
                return None
        if need is not None and len(buf) >= need:
            return json.loads(bytes(buf[4:need]).decode())


if __name__ == "__main__":
    sys.exit(main())
