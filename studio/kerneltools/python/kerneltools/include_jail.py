"""Process isolation for local NVRTC source-string compiles (Landlock + static RO chroot).

The real preprocessor can read arbitrary paths through macros and alternate
include spellings, so text scanning cannot enforce isolation. Warm NVRTC before
confining the child either via Linux Landlock (when ABI >= 1: read-only toolkit
includes, no writes, TCP sockets, or cross-domain IPC) or, on container runtimes
without Landlock, via a pre-staged static read-only chroot and unprivileged user
with PR_SET_NO_NEW_PRIVS and PR_SET_DUMPABLE=0. Under either, the child then
makes itself unable to make a socket or use io_uring (forbid_sockets), which
neither stops. Named caller files retain
sibling includes; single-use Modal containers also confine posted harnesses.
Unsupported hosts refuse unless the operator explicitly disables the jail.
Import is stdlib-only."""
from __future__ import annotations

import base64
import contextvars
import ctypes
import json
import os
import pwd
import stat
import struct
import subprocess
import sys
import tempfile
import time

# What a jail refusal says to do instead.
JAIL_HINT = ("A kernel_source string may include only the CUDA toolkit's "
             "headers (<cuda_fp16.h>, <cuda/std/...>, <cooperative_groups.h>): "
             "paste your own header's text into the source.")

# "off" compiles source strings unjailed.
JAIL_ENV = "KBOX_NVRTC_INCLUDE_JAIL"
# Backend B (when Landlock is absent, e.g. container runtimes): static RO chroot + unprivileged user.
CHROOT_DIR_ENV = "KBOX_NVRTC_CHROOT_DIR"
CHROOT_USER_ENV = "KBOX_NVRTC_CHROOT_USER"
DEFAULT_CHROOT_USER = "kboxuser"

# The longest a jailed compile may take (CUTLASS-sized sources take about a minute).
CHILD_TIMEOUT_S = 900

#: An event that stops a jailed compile when set: the child is killed within STOP_POLL_S and
#: compile_jailed raises CompileStopped, and a compile asked for after it is set starts no child.
#: KernelBox sets it, in the compiling thread's context, to a person-tier call's preempt event, so
#: a compile ends with the call's deadline. KernelBox's other tools on the compile's output
#: (nvdisasm, cuobjdump) stop on it too.
STOP = contextvars.ContextVar("kbox_compile_stop", default=None)
STOP_POLL_S = 0.1

# linux/landlock.h; the generic syscall table's numbers.
_SYS_CREATE_RULESET, _SYS_ADD_RULE, _SYS_RESTRICT_SELF = 444, 445, 446
_CREATE_RULESET_VERSION = 1
_RESTRICT_SELF_TSYNC = 1 << 3                   # ABI 8: every thread of the process, not just the caller
_RULE_PATH_BENEATH = 1
_ACCESS_FS_READ_FILE = 1 << 2
_ACCESS_FS_READ_DIR = 1 << 3
_PR_SET_DUMPABLE = 4
_PR_SET_NO_NEW_PRIVS = 38


class JailUnavailable(RuntimeError):
    """This host cannot jail a compile (no Landlock or valid chroot)."""


class CompileStopped(RuntimeError):
    """The STOP event was set: the child was killed, or never started."""


def jail_required() -> bool:
    """True when a source-string compile must run jailed here."""
    return (os.environ.get(JAIL_ENV) or "").strip().lower() != "off"


def chroot_dir() -> str:
    """Configured static read-only chroot root for NVRTC compiles, or ''."""
    return (os.environ.get(CHROOT_DIR_ENV) or "").strip()


def chroot_user() -> str:
    """Unprivileged user name to drop to inside the NVRTC chroot jail."""
    return (os.environ.get(CHROOT_USER_ENV) or "").strip() or DEFAULT_CHROOT_USER


_CAP_SETGID_BIT = 1 << 6
_CAP_SETUID_BIT = 1 << 7
_CAP_SYS_CHROOT_BIT = 1 << 18
_CHROOT_CAPS_MASK = _CAP_SETGID_BIT | _CAP_SETUID_BIT | _CAP_SYS_CHROOT_BIT


def _validate_chroot_dir(path: str) -> str:
    """Ensure ``path`` and every ancestor prefix are root-owned, non-symlink, non-writable dirs."""
    if (
        not path
        or path == "/"
        or path.startswith("//")
        or not os.path.isabs(path)
        or os.path.normpath(path) != path
    ):
        raise JailUnavailable(
            f"{CHROOT_DIR_ENV} must be a non-root canonical absolute directory, got {path!r}"
        )
    parts = [p for p in path.split("/") if p]
    cur = "/"
    for prefix in ["/", *("/" + "/".join(parts[:i + 1]) for i in range(len(parts)))]:
        try:
            st = os.lstat(prefix)
        except OSError as exc:
            raise JailUnavailable(f"chroot path {prefix!r} is unreachable: {exc.strerror}") from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise JailUnavailable(f"chroot path {prefix!r} must be a real directory, not a symlink")
        if st.st_uid != 0 or (st.st_mode & 0o022) != 0:
            raise JailUnavailable(f"chroot path {prefix!r} must be root-owned and not group/world-writable")
        cur = prefix
    return cur


def _chroot_include_path(d: str) -> str:
    """Resolve an NVRTC ``-I`` directory against ``/`` inside the chroot, rejecting ``..``."""
    if ".." in d.replace("\\", "/").split("/"):
        raise JailUnavailable(f"chroot include dir cannot contain '..': {d!r}")
    return os.path.normpath(d if os.path.isabs(d) else "/" + d)


def _select_chroot_target(read_dirs) -> str:
    """Pick `<root>-empty` strictly when no include dirs are given, else `<root>`."""
    root = chroot_dir()
    if not root:
        raise JailUnavailable("this kernel has no Landlock and KBOX_NVRTC_CHROOT_DIR is unset")
    if read_dirs:
        validated = _validate_chroot_dir(root)
        for d in read_dirs:
            d_abs = _chroot_include_path(d)
            sub = validated if d_abs == "/" else os.path.join(validated, d_abs.lstrip("/"))
            _validate_chroot_dir(sub)
        return validated
    empty = _validate_chroot_dir(root + "-empty")
    try:
        if os.listdir(empty):
            raise JailUnavailable(f"empty chroot {empty!r} must contain no entries")
    except OSError as exc:
        raise JailUnavailable(f"empty chroot {empty!r} cannot be listed: {exc.strerror}") from exc
    return empty


def _cap_eff() -> int | None:
    """Hex CapEff mask on Linux, or None on non-Linux hosts."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("CapEff:"):
                    return int(line.split(":", 1)[1].strip(), 16)
    except (OSError, ValueError):
        return 0
    return 0


def _has_cap_sys_chroot() -> bool:
    """True when this Linux process holds CAP_SYS_CHROOT in CapEff (or on non-Linux)."""
    eff = _cap_eff()
    return True if eff is None else (eff & _CAP_SYS_CHROOT_BIT) != 0


def _setgroups_allowed() -> bool:
    """True unless Linux `/proc/self/setgroups` denies `setgroups([])` (e.g. unprivileged userns)."""
    if not sys.platform.startswith("linux"):
        return True
    try:
        with open("/proc/self/setgroups", "r", encoding="utf-8") as fh:
            return fh.read().strip() != "deny"
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _has_chroot_caps() -> bool:
    """True when this Linux process holds chroot/uid/gid drop capabilities and may drop groups."""
    eff = _cap_eff()
    if eff is not None and (eff & _CHROOT_CAPS_MASK) != _CHROOT_CAPS_MASK:
        return False
    if not _setgroups_allowed():
        return False
    return _has_cap_sys_chroot()


def _lookup_chroot_pw():
    """Validate uid/gid 0 privilege, chroot drop capabilities, and unprivileged user metadata."""
    if os.geteuid() != 0:
        raise JailUnavailable("chroot include jail requires root (euid 0) to chroot and drop uid")
    if not _has_chroot_caps():
        raise JailUnavailable(
            "chroot include jail requires CAP_SYS_CHROOT, CAP_SETGID, and CAP_SETUID"
        )
    user = chroot_user()
    try:
        pw = pwd.getpwnam(user)
    except KeyError as exc:
        raise JailUnavailable(f"chroot jail user {user!r} does not exist") from exc
    if pw.pw_uid == 0 or pw.pw_gid == 0:
        raise JailUnavailable(f"chroot jail user {user!r} must have non-zero uid and gid")
    return pw


def _resolve_chroot(read_dirs=()):
    """Validate chroot target, ancestor permissions, capabilities, and unprivileged user."""
    target = _select_chroot_target(read_dirs)
    pw = _lookup_chroot_pw()
    return target, pw


def jail_backend(read_dirs=()) -> str:
    """Return active include-jail mechanism: 'landlock', 'chroot', or 'unavailable'."""
    if landlock_abi() >= 1:
        return "landlock"
    if chroot_dir():
        try:
            _resolve_chroot(read_dirs)
            return "chroot"
        except JailUnavailable:
            return "unavailable"
    return "unavailable"


def jail_available() -> bool:
    """True when at least one include-jail backend can confine a child compile here."""
    return jail_backend() != "unavailable"


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def landlock_abi() -> int:
    """The kernel's Landlock ABI version, 0 when it has none."""
    if not sys.platform.startswith("linux"):
        return 0
    try:
        v = _libc().syscall(_SYS_CREATE_RULESET, None, ctypes.c_size_t(0),
                            _CREATE_RULESET_VERSION)
    except (OSError, AttributeError):
        return 0
    return v if v > 0 else 0


def _fs_rights(abi: int) -> int:
    """Landlock rights: ABI1 has 13; ABI2 adds REFER, ABI3 TRUNCATE, ABI5 IOCTL_DEV."""
    bits = 13 + (abi >= 2) + (abi >= 3)
    rights = (1 << bits) - 1
    if abi >= 5:
        rights |= 1 << 15
    return rights


def _restrict_landlock(read_dirs) -> None:
    """Landlock this process to reading ``read_dirs``. From ABI 8 the rule set holds every thread, the
    driver's thread that NVRTC's warm-up compile started (cuInit) included; below it, only this thread and
    the threads it starts later. JailUnavailable when any step fails, and then nothing is enforced."""
    abi = landlock_abi()
    if abi < 1:
        raise JailUnavailable("this kernel has no Landlock")
    libc = _libc()
    handled_fs = _fs_rights(abi)
    handled_net = 3 if abi >= 4 else 0          # BIND_TCP | CONNECT_TCP
    scoped = 3 if abi >= 6 else 0               # abstract unix | signal
    attr = struct.pack("QQQ", handled_fs, handled_net, scoped)
    size = 24 if abi >= 6 else (16 if abi >= 4 else 8)
    buf = ctypes.create_string_buffer(attr[:size], size)
    fd = libc.syscall(_SYS_CREATE_RULESET, buf, ctypes.c_size_t(size), 0)
    if fd < 0:
        raise JailUnavailable(f"landlock_create_ruleset: errno {ctypes.get_errno()}")
    try:
        for d in read_dirs:
            dfd = os.open(os.path.realpath(d), os.O_PATH | os.O_CLOEXEC)
            try:
                rule = ctypes.create_string_buffer(
                    struct.pack("=Qi", _ACCESS_FS_READ_FILE | _ACCESS_FS_READ_DIR,
                                dfd), 12)
                if libc.syscall(_SYS_ADD_RULE, fd, _RULE_PATH_BENEATH, rule, 0):
                    raise JailUnavailable(
                        f"landlock_add_rule({d}): errno {ctypes.get_errno()}")
            finally:
                os.close(dfd)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
            raise JailUnavailable(f"no_new_privs: errno {ctypes.get_errno()}")
        if libc.syscall(_SYS_RESTRICT_SELF, fd, _RESTRICT_SELF_TSYNC if abi >= 8 else 0):
            raise JailUnavailable(
                f"landlock_restrict_self: errno {ctypes.get_errno()}")
    finally:
        os.close(fd)


def _restrict_chroot(read_dirs) -> None:
    """Confine this process via static RO chroot, group/uid drop, NO_NEW_PRIVS, and non-dumpable."""
    target, pw = _resolve_chroot(read_dirs)
    libc = _libc()
    try:
        os.chroot(target)
        os.chdir("/")
        os.setgroups([])
        os.setgid(pw.pw_gid)
        os.setuid(pw.pw_uid)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
            raise JailUnavailable(f"no_new_privs: errno {ctypes.get_errno()}")
        if libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0):
            raise JailUnavailable(f"prctl(PR_SET_DUMPABLE): errno {ctypes.get_errno()}")
    except OSError as exc:
        raise JailUnavailable(f"chroot jail setup failed: {exc}") from exc
    if os.getuid() != pw.pw_uid or os.geteuid() != pw.pw_uid or os.getegid() != pw.pw_gid:
        raise JailUnavailable("chroot jail failed to drop privileges cleanly")


def restrict_to(read_dirs) -> None:
    """Restrict this process via Landlock (every thread from ABI 8) or static RO chroot. Fail closed with
    JailUnavailable."""
    if landlock_abi() >= 1:
        _restrict_landlock(read_dirs)
        return
    if chroot_dir():
        _restrict_chroot(read_dirs)
        return
    raise JailUnavailable("this kernel has no Landlock and KBOX_NVRTC_CHROOT_DIR is unset")


#: per machine: the numbers of socket, socketpair, connect, bind and listen, then of io_uring_setup,
#: io_uring_enter and io_uring_register (forbid_sockets)
_SOCKET_CALLS = {"x86_64": (41, 53, 42, 49, 50, 425, 426, 427),
                 "aarch64": (198, 199, 203, 200, 201, 425, 426, 427)}


def forbid_sockets() -> None:
    """Make this process, and every thread it has or starts, unable to make a socket or a socket pair, connect,
    bind or listen, or use io_uring, whose requests can make and connect a socket without those calls: each fails
    with EPERM. Neither jail stops them (Landlock leaves a path socket's connect and every UDP socket open), and no
    compile needs them. A socket the process already holds still sends and receives, so the fork server's child
    still replies on its connection. It imports rsi_core.speculate (forbid_calls), so a caller under a jail that
    reads no file imports that first, as kerneltools.nvrtc_compile does. OSError when the kernel refuses the
    filter, or on a machine whose numbers it lacks."""
    from rsi_core import speculate
    speculate.forbid_calls(_SOCKET_CALLS, "the filter that forbids sockets")


def jail_tag(opts) -> str:
    """A jailed compile's cache tag, naming backend and allowed dirs."""
    import hashlib
    inc = include_dirs(opts)
    if landlock_abi() < 1 and chroot_dir():
        parts = []
        for d in inc:
            try:
                parts.append(_chroot_include_path(d))
            except JailUnavailable:
                parts.append(f"..:{d}")
        dirs = "\0".join(parts)
        key = f"{os.path.abspath(chroot_dir())}\0{chroot_user()}\0{dirs}"
        return "-jail2-" + hashlib.sha256(key.encode()).hexdigest()[:8]
    dirs = "\0".join(os.path.abspath(d) for d in inc)
    return "-jail1-" + hashlib.sha256(dirs.encode()).hexdigest()[:8]


def include_dirs(opts) -> list:
    """The directories of a compile's ``-I`` options (str or bytes)."""
    out = []
    for o in opts:
        o = o.decode() if isinstance(o, bytes) else o
        for flag in ("--include-path=", "-I"):
            if o.startswith(flag) and len(o) > len(flag):
                out.append(o[len(flag):])
                break
    return out


def child_env() -> dict:
    """The jailed NVRTC child's environment: the toolchain's allowlist plus the NVRTC/toolkit
    config it reads (``KBOX_NVRTC_*``, ``KBOX_CUDA_*``, ``NVRTC_DEBUG``, ``XDG_CACHE_HOME``),
    and nothing else — never the MCP credentials the server holds. Landlock already blocks the
    child from reading a credential file; a clean env is the second lock."""
    from rsi_core.proc import tool_env
    # PYTHONPATH/VIRTUAL_ENV so the child interpreter still finds kerneltools + rsi_core.
    return tool_env(extra_prefixes=("KBOX_NVRTC_", "KBOX_DEBUG_", "KBOX_CUDA_"),
                    extra_allow=("NVRTC_DEBUG", "XDG_CACHE_HOME", "PYTHONPATH", "VIRTUAL_ENV"))


def compile_jailed(src: bytes, filename: str, opts, *, env: dict | None = None, limited: bool = False,
                   trusted_includes: bool = False) -> dict:
    """Compile ``src`` with NVRTC in a Landlocked child -> ``{rc, log, code, is_cubin, ptx,
    nvrtc}``, where ``nvrtc`` names the files of the NVRTC the child compiled with
    (cuda_toolchain.nvrtc_files; None when it could not tell). ``env`` is added to the child's
    environment (cuda_toolchain.install_nvrtc_env: another release's NVRTC). ``limited`` gives the
    child the warm server's per-compile limits (nvrtc_compile: no core, not dumpable, CPU and
    address-space caps, no new process, its option allowlist; a refused option raises ValueError).
    ``trusted_includes``: the caller built every ``-I`` option itself (KernelBox's toolkit
    headers), so a limited child does not hold those to the allowlist; they name exactly the
    directories the jail lets it read. Without it a limited child refuses any ``-I``, so a caller
    whose options come from a request reads no file through one.
    :class:`JailUnavailable`
    when it could not jail (nothing compiled), RuntimeError when it died."""
    opts = [o.decode() if isinstance(o, bytes) else o for o in opts]
    # No toolkit include dir (a wheel NVRTC): no file is allowed, and include-free sources compile.
    # Pass raw include_dirs: Landlock resolves against cwd in realpath(); chroot resolves against "/".
    dirs = include_dirs(opts)
    request = json.dumps({"src": base64.b64encode(src).decode(),
                          "filename": filename, "opts": opts,
                          "dirs": dirs, **({"limited": True} if limited else {}),
                          **({"trusted_includes": True} if trusted_includes else {})}).encode()
    try:
        stdout, stderr, returncode = run_stoppable(child_argv(), request, STOP.get(),
                                                   CHILD_TIMEOUT_S, env={**child_env(), **(env or {})})
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"the jailed NVRTC compile ran past {CHILD_TIMEOUT_S} s") from None
    try:
        out = json.loads(stdout.decode())
    except ValueError:
        tail = stderr.decode(errors="replace")[-1500:]
        raise RuntimeError(f"the jailed NVRTC compile died (exit "
                           f"{returncode}): {tail}") from None
    if out.get("refused"):
        raise ValueError(out["refused"])
    if out.get("unavailable"):
        raise JailUnavailable(out["unavailable"])
    out["code"] = base64.b64decode(out.get("code") or "")
    return out


def child_argv() -> list:
    """The jailed child's command line. cwd-dependent line info stays identical, but cwd is
    excluded from child imports. The child imports this kerneltools from where this process does,
    whatever its PYTHONPATH holds."""
    roots = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    return [sys.executable, "-c",
            "import os, sys; cwd = os.getcwd(); "
            "sys.path[:] = [p for p in sys.path "
            "if p and os.path.abspath(p) != cwd]; "
            f"sys.path[:0] = {roots!r}; import runpy; "
            "runpy.run_module('kerneltools.include_jail', run_name='__main__')"]


def run_stoppable(argv: list, request, stop, timeout: float, *, env=None) -> tuple:
    """Run ``argv`` to its end, ``request`` on its stdin, at most ``timeout`` s
    (subprocess.TimeoutExpired), killing it as soon as ``stop`` (an event, or None) is set
    (CompileStopped). A set ``stop`` starts nothing. -> (stdout, stderr, returncode), as bytes."""
    if stop is not None and stop.is_set():
        raise CompileStopped("stopped with its call before it started")
    # The request is the child's stdin as a file, not a pipe: communicate() in slices writes its
    # input only in the first slice (a retry may not pass it again), so a request past the pipe's
    # 64 KiB that the child had not yet read stayed unwritten, and the child waited for the stop.
    with tempfile.TemporaryFile() as stdin:
        if request:
            stdin.write(request)
            stdin.seek(0)
        proc = subprocess.Popen(argv, stdin=stdin, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env)
    deadline = time.monotonic() + timeout
    try:
        while True:
            left = deadline - time.monotonic()
            try:
                stdout, stderr = proc.communicate(
                    timeout=max(0.0, left if stop is None else min(left, STOP_POLL_S)))
                return stdout, stderr, proc.returncode
            except subprocess.TimeoutExpired:
                if stop is not None and stop.is_set():
                    raise CompileStopped("stopped with its call") from None
                if time.monotonic() >= deadline:
                    raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()


def _child() -> None:
    """Read the posted request, warm NVRTC, restrict the process, emit compile JSON."""
    req = json.loads(sys.stdin.buffer.read())
    from kerneltools import nvrtc_compile
    limited = bool(req.get("limited"))
    if limited:
        nvrtc_compile.limit_compile()
        # a caller's own -I options (trusted_includes) name the directories the jail below lets this
        # child read, so they widen no read; every other option meets the allowlist
        held = req["opts"]
        if req.get("trusted_includes"):
            held = [o for o in held if not include_dirs([o])]
        bad = nvrtc_compile.refused_option(held)
        if bad is not None:
            sys.stdout.write(json.dumps({"refused": f"the NVRTC compile does not take the option {bad}"}))
            return
    from kerneltools.cuda_toolchain import ensure_nvrtc, nvrtc_files
    ensure_nvrtc()
    from cuda.bindings import nvrtc

    _compile_in_process = nvrtc_compile.compile_in_process

    # Warm builtins before Landlock refuses their dlopen.
    arch = [o for o in req["opts"] if o.startswith("--gpu-architecture=")]
    _compile_in_process(nvrtc, b'extern "C" __global__ void kbox_jail_warm() {}\n',
                        "warm.cu", [o.encode() for o in arch])
    # which library and builtins compile here, read before the jail hides /proc
    files = nvrtc_files()
    def unavailable(why) -> None:
        sys.stdout.write(json.dumps({"unavailable": str(why)}))

    if limited:
        # NVRTC loaded and warm: from here the source alone grows this process. Capped before the jail,
        # which hides /proc/self/statm, the size the cap adds to.
        try:
            nvrtc_compile.cap_address_space()
        except OSError as exc:
            return unavailable(f"the per-compile limits could not be set: {exc}")
    try:
        restrict_to(req["dirs"])
    except (JailUnavailable, OSError) as exc:
        if not (limited or isinstance(exc, JailUnavailable)):
            raise                               # as an unlimited compile always has: the child died
        return unavailable(exc)
    try:
        forbid_sockets()                        # limited or not, it makes no socket and uses no io_uring
    except OSError as exc:
        return unavailable(exc)
    if limited:
        from rsi_core import speculate
        try:
            speculate.forbid_new_processes()      # and it starts no process
        except OSError as exc:
            return unavailable(f"the per-compile limits could not be set: {exc}")
    rc, log, code, is_cubin, ptx = _compile_in_process(
        nvrtc, base64.b64decode(req["src"]), req["filename"],
        [o.encode() for o in req["opts"]], keep_log=True)
    out = {"rc": int(rc), "log": log, "nvrtc": files,
           "code": base64.b64encode(code).decode(), "is_cubin": is_cubin, "ptx": ptx}
    sys.stdout.write(json.dumps(out))


if __name__ == "__main__":
    _child()
