"""GPU coredumps for the ``run_cubin@1`` path, opt-in per item.

The twin of ``run_sanitizer``, one level simpler: the CUDA driver writes the core. An item that
asks for ``coredump`` gets a fresh worker whose environment arms coredump-on-exception:
``normalize`` checks the config, ``begin`` arms the spawn for this payload only, ``finish`` (after
the session closes) finds, hashes and summarizes the core with one bounded ``cuda-gdb -batch`` call
and optionally keeps it, and ``end`` cleans up.

CUDA_COREDUMP_GENERATION_FLAGS always has skip_abort, so the run fails with its ordinary CUDA
error, not as a dead worker. ``memory: false`` adds NVIDIA's lightweight set minus
skip_constbank_memory: the constant banks hold the kernel's parameters (a null pointer argument
is the usual first clue). Newer flags are not used: a host's driver can be older than the
toolkit (Modal runs 580). The summary's ``pc_offset`` maps to one SASS row and ``address`` is
rebuilt from the core's registers (exact, or null with a why)."""
from __future__ import annotations

import contextlib
import contextvars
import ctypes
import glob
import grp
import hashlib
import os
import pwd
import re
import resource
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import MappingProxyType

# cuda-gdb's preexec_fn (_gdb_preexec) runs in the forked child past its Landlock rule set, where no module
# file need be readable, so what it calls is loaded here: forbid_sockets, and the rsi_core.speculate it imports
from rsi_core import speculate  # noqa: F401

from kerneltools.include_jail import forbid_sockets

from ._worker_ipc import CONFINE_ENV, _confine_word

KEYS = ("memory", "keep_file")
# A full dump of a GPU with tens of GB in use is that big; the returns volume is sized for outputs.
KEEP_MAX_BYTES = 256 * 1024 * 1024
# The whole dispatch must still fit gpu_task_timeout_s (120 s by default).
GDB_TIMEOUT_S = 30.0
_MAX_GDB_OUTPUT = 256 * 1024
# ``_MAX_GDB_OUTPUT`` bounds only the read: a watcher kills cuda-gdb when its output file passes
# this, so a huge disassembly cannot fill the tmp mount. Useful sections come first. The dump,
# last, is read up to this too: the address needs every row of the function, and a function over
# about 5,000 rows passed the read cap. Past about 65,000 rows the dump is still cut and
# the address null ("cut short").
_MAX_GDB_FILE = 4 * 1024 * 1024
_MAX_TAIL = 4096
# Operator-gated: a device-memory dump of a kernel with many GB allocated fills the worker's tmp
# mount before any retention cap applies (the driver writes the core, not us).
ALLOW_MEMORY_ENV = "KBOX_COREDUMP_ALLOW_MEMORY"
# The driver writes the core before the failing call returns; this covers a slow disk.
_SETTLE_S = 3.0
# cuda-gdb's own account, which nothing else may run as (see _gdb_child_identity). Without it a
# root server runs cuda-gdb as root.
GDB_USER = "kboxgdb"

# A ContextVar, not os.environ (see ``run_sanitizer._ACTIVE``): the MCP server runs several
# dispatches in one process, and a process-wide setting would arm another caller's worker.
_ACTIVE: contextvars.ContextVar = contextvars.ContextVar(
    "kbox_run_coredump", default=None)

_LIGHT_FLAGS = ("skip_nonrelocated_elf_images", "skip_global_memory",
                "skip_shared_memory", "skip_local_memory")

_USAGE = ('coredump must be true, false or {"memory": false|true, '
          '"keep_file": false|true}')


def _memory_allowed():
    return os.environ.get(ALLOW_MEMORY_ENV, "") not in ("", "0", "false")


def normalize(spec):
    """``payload["coredump"]`` -> ``{"memory": bool, "keep_file": bool}`` or None (absent, null,
    false). Anything else not understood raises: a silently skipped dump would read as "no
    fault". ``memory: true`` needs ``ALLOW_MEMORY_ENV``."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return {"memory": False, "keep_file": False}
    if not isinstance(spec, dict):
        raise ValueError(f"{_USAGE}, got {spec!r}")
    unknown = sorted(k for k in spec if k not in KEYS)
    if unknown:
        raise ValueError(
            f"coredump has unknown keys {unknown}: the keys are {list(KEYS)} "
            f"({_USAGE})")
    out = {}
    for key in KEYS:
        val = spec.get(key, False)
        if not isinstance(val, bool):
            raise ValueError(
                f"coredump.{key} must be true or false, got {val!r} "
                f"({_USAGE})")
        out[key] = val
    if out["memory"] and not _memory_allowed():
        raise ValueError(
            "coredump.memory: true is not enabled on this server (it can "
            "dump many GB of device memory and fill the worker's tmp mount). "
            "Use coredump: true (a small lightweight core: constant banks and "
            "warp state, the faulting kernel, PC and coordinates), with "
            '"keep_file": true to fetch the raw core. The operator enables '
            f"full-memory cores with {ALLOW_MEMORY_ENV}=1")
    return out


def spawn_env(cfg, pattern):
    flags = ["skip_abort"]
    if not cfg.get("memory"):
        flags += list(_LIGHT_FLAGS)
    return {
        "CUDA_ENABLE_COREDUMP_ON_EXCEPTION": "1",
        "CUDA_ENABLE_CPU_COREDUMP_ON_EXCEPTION": "0",
        "CUDA_COREDUMP_FILE": pattern,
        "CUDA_COREDUMP_GENERATION_FLAGS": ",".join(flags),
    }


def _capture_parent(drop_ids):
    """Where the capture folders go: ``/tmp`` when cuda-gdb drops to ``drop_ids``, because the
    server's TMPDIR can be a root-only 0700 folder that account cannot pass through (harness_eval
    does the same), else None, the server's TMPDIR. mkdtemp still makes each folder 0700 and
    this server's."""
    return "/tmp" if drop_ids is not None and os.path.isdir("/tmp") else None


def begin(cfg):
    d = tempfile.mkdtemp(prefix="kbox_coredump_",
                         dir=_capture_parent(_gdb_child_identity()))
    # %p: a worker respawned after a fault must not reuse the first one's file.
    pattern = os.path.join(d, "core.%p")
    ctx = {"cfg": dict(cfg), "dir": d, "pattern": pattern, "token": None}
    ctx["token"] = _ACTIVE.set({"env": spawn_env(cfg, pattern), "dir": d})
    return ctx


def active():
    """This task's spawn config, or None; _worker_spawn._spawn_worker_daemon adds its ``env``."""
    return _ACTIVE.get()


def end(ctx):
    token = ctx.get("token")
    if token is not None:
        try:
            _ACTIVE.reset(token)
        except ValueError:
            # A token from another context: clearing beats staying armed.
            _ACTIVE.set(None)
        ctx["token"] = None
    d = ctx.get("dir")
    if d:
        shutil.rmtree(d, ignore_errors=True)


def find_cuda_gdb():
    """The cuda-gdb executable, or None; ``cuda-gdb-minimal`` first (it needs no Python)."""
    homes = [os.environ.get("CUDA_HOME") or "", "/usr/local/cuda"]
    for name in ("cuda-gdb-minimal", "cuda-gdb"):
        found = shutil.which(name)
        if found:
            return found
        for home in homes:
            cand = os.path.join(home, "bin", name) if home else ""
            if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    return None


def finish(ctx, *, error=None, device_exception=False, cuda_gdb=None,
           keep_writer=None, timeout_s=GDB_TIMEOUT_S):
    """The ``coredump`` result block, after the session closed. ``device_exception`` words
    ``why`` when no core was written; ``cuda_gdb`` and ``keep_writer`` are test seams."""
    cfg = ctx.get("cfg") or {}
    block = {"requested": True, "memory": bool(cfg.get("memory")),
             "captured": False, "cores": 0, "file_bytes": None,
             "sha256": None, "exception": None, "kernel": None,
             "function": None, "pc": None, "pc_from": None,
             "pc_offset": None, "sass": None, "source": None,
             "coordinates": None, **dict.fromkeys(ADDRESS_KEYS),
             "summary": None, "summary_tail": None, "kept": None, "why": None}
    cores = _settled_cores(ctx.get("dir"))
    block["cores"] = len(cores)
    if not cores:
        if error is None:
            block["why"] = "the kernel raised no device exception"
        elif device_exception:
            block["why"] = ("the run hit a device exception but the driver "
                            "wrote no core (this GPU host's driver may not "
                            "support GPU coredumps)")
        else:
            block["why"] = (f"no core: the run failed "
                            f"({type(error).__name__}) without a device "
                            "exception")
        return block
    core = cores[0]          # the first fault; a respawned worker's comes later
    block["captured"] = True
    try:
        block["file_bytes"] = os.path.getsize(core)
        block["sha256"] = _sha256_file(core)
    except OSError as exc:
        block["why"] = f"the core could not be read ({exc.strerror or exc})"
        return block
    whys = []
    gdb = find_cuda_gdb() if cuda_gdb is None else (cuda_gdb or None)
    if not gdb:
        whys.append("this GPU image has no cuda-gdb, so the core was not "
                    "summarized; keep_file: true returns it for a local "
                    "`cuda-gdb` (target cudacore <file>)")
    else:
        try:
            text, timed_out = _run_gdb(gdb, core, timeout_s)
        except _GdbNotStarted as exc:
            whys.append(str(exc))
        else:
            block["summary_tail"] = _tail(text, core)
            if timed_out:
                whys.append(f"cuda-gdb did not finish within {timeout_s:g} s; "
                            "summary_tail is what it printed")
            else:
                summary = parse(text)
                block.update({k: summary[k] for k in (
                    "exception", "kernel", "function", "pc", "pc_from",
                    "pc_offset", "sass", "source", "coordinates",
                    *ADDRESS_KEYS)})
                block["summary"] = summary["line"]
                if summary["why"]:
                    whys.append(summary["why"])
    if cfg.get("keep_file"):
        kept, why = _keep(core, block["file_bytes"], block["sha256"], keep_writer)
        block["kept"] = kept
        if why:
            whys.append(why)
    if block["address"] is None and not block["address_why"]:
        block["address_why"] = "the core was not summarized (see why)"
    block["why"] = "; ".join(whys) or None
    return block


def _settled_cores(d):
    """Core files in ``d``, oldest first, once their sizes stop growing."""
    if not d or not os.path.isdir(d):
        return []

    def snap():
        out = []
        for p in glob.glob(os.path.join(d, "core*")):
            try:
                st = os.stat(p)
            except OSError:
                continue
            out.append((st.st_mtime, p, st.st_size))
        return sorted(out)
    deadline = time.monotonic() + _SETTLE_S
    prev = snap()
    while prev and time.monotonic() < deadline:
        time.sleep(0.2)
        cur = snap()
        if cur == prev:
            break
        prev = cur
    return [p for _t, p, _s in prev]


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _keep(core, nbytes, sha256, writer):
    """Keep the core that was measured (``nbytes``, ``sha256``) before cuda-gdb ran, or say why
    not. cuda-gdb's account may have grown or rewritten it since, so the read stops past the cap
    and the bytes must still hash to ``sha256``."""
    if nbytes is None or nbytes > KEEP_MAX_BYTES:
        return None, (f"the core is {nbytes} bytes, over the keep cap of "
                      f"{KEEP_MAX_BYTES} bytes (256 MiB), so it was not "
                      "kept; memory: false makes a small one")
    try:
        with open(core, "rb") as fh:
            raw = fh.read(KEEP_MAX_BYTES + 1)
    except OSError as exc:
        return None, f"the core could not be kept ({exc})"
    if len(raw) > KEEP_MAX_BYTES:
        return None, (f"the core grew past the keep cap of {KEEP_MAX_BYTES} "
                      "bytes after it was measured, so it was not kept")
    if hashlib.sha256(raw).hexdigest() != sha256:
        return None, ("the core changed after it was measured, so it was "
                      "not kept")
    try:
        if writer is None:
            from .result_spill import _root
            from .returns_store import write_return
            ref = write_return(raw, _root())
        else:
            ref = writer(raw)
    except (OSError, ValueError) as exc:
        return None, f"the core could not be kept ({exc})"
    if isinstance(ref, dict) and isinstance(ref.get("file"), str):
        from ._receipts import ArtifactReceipt, emit_receipt
        emit_receipt(ArtifactReceipt(
            relpath=ref["file"], sha256=str(ref.get("sha256", "")),
            nbytes=int(ref.get("bytes", len(raw))),
            kind="coredump", commit_policy="now",
        ))
    return ({"encoding": "volume", "file": ref["file"],
             "sha256": ref["sha256"], "returned_bytes": ref["bytes"]}, None)


# One section per command, split by an echoed marker. cuda-gdb runs every -ex even after one fails
# (checked with 13.4's cuda-gdb-minimal), so a missing $errorpc costs one section.
_SCRIPT = (
    ("open", "target cudacore {core}"),
    ("kernels", "info cuda kernels"),
    ("focus", "cuda kernel grid block thread device sm warp lane"),
    ("errorpc", "print/x $errorpc"),
    ("pc", "print/x $pc"),
    ("symbol", "info symbol $errorpc"),
    ("symbol_pc", "info symbol $pc"),
    ("sass", "x/1i $errorpc"),
    ("sass_pc", "x/1i $pc"),
    # cuda-gdb 13.4 prints no fault address for a core: ``_address`` rebuilds it from the focused
    # thread's lanes and registers.
    ("lanes", "info cuda lanes"),
    ("regs", "info registers"),
    # Last, and function-scoped: ``disassemble`` labels rows relative to the containing function
    # (``info symbol`` measures from an interior label), and its size is what the watcher trims.
    ("disas", "disassemble $errorpc"),
)
_MARK = "==kbox:{}=="
_MARK_RE = re.compile(r"^==kbox:(\w+)==$")

# Both the substitute-path target and the only source search directory.
_NO_SOURCE_DIR = "/nonexistent-kbox-no-source"
# Stop cuda-gdb opening any host source file: a caller's ``#line 1 "/etc/passwd"`` would be read
# and echoed on a stop. substitute-path catches absolute paths, an empty search path and an empty
# cwd catch relative ones, and listsize 0 keeps source out of the transcript.
_NO_SOURCE = (
    f"set substitute-path / {_NO_SOURCE_DIR}",
    f"set directories {_NO_SOURCE_DIR}",
    "set listsize 0",
)


_PR_SET_NO_NEW_PRIVS = 38

# Landlock, which confines cuda-gdb's file access, TCP and signals (see _gdb_preexec): its syscalls
# and access bits.
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_RULE_PATH_BENEATH = 1

_LL_FILE_RO = (1 << 0) | (1 << 2)                          # EXECUTE | READ_FILE
_LL_DIR_RO = _LL_FILE_RO | (1 << 3)                       # + READ_DIR
_LL_FILE_RW = _LL_FILE_RO | (1 << 1)                      # + WRITE_FILE
_LL_DIR_RW = (
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
    | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 12)
)


def _gdb_landlock_abi() -> int:
    """Return the kernel Landlock ABI version (>= 1) on Linux, else 0."""
    if not sys.platform.startswith("linux"):
        return 0
    from kerneltools.include_jail import landlock_abi
    return landlock_abi()


def _ll_handled_fs(abi: int) -> int:
    bits = 13 + (abi >= 2) + (abi >= 3)
    rights = (1 << bits) - 1
    if abi >= 5:
        rights |= 1 << 15
    return rights


def _gdb_landlock_ruleset(abi: int) -> bytes:
    """The ``landlock_ruleset_attr`` for cuda-gdb, packed as kerneltools.include_jail's
    _restrict_landlock packs it (that one is private, and grants read rules only): every file
    right ``abi`` knows, TCP bind and connect from ABI 4 (handled_access_net), and abstract unix
    sockets and signals from ABI 6 (scoped). No rule grants a network right, so cuda-gdb may not
    bind or connect TCP, nor reach an abstract socket or signal a process outside its domain."""
    net = 3 if abi >= 4 else 0              # BIND_TCP | CONNECT_TCP
    scoped = 3 if abi >= 6 else 0           # abstract unix socket | signal
    size = 24 if abi >= 6 else (16 if abi >= 4 else 8)
    return struct.pack("QQQ", _ll_handled_fs(abi), net, scoped)[:size]


def _apply_gdb_landlock(
    abi: int,
    ro_paths: tuple[str, ...],
    rw_paths: tuple[str, ...],
) -> None:
    """Confine the cuda-gdb child to read-only system/core paths and RW scratch."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    handled = _ll_handled_fs(abi)
    attr = _gdb_landlock_ruleset(abi)
    ruleset_fd = libc.syscall(
        _SYS_LANDLOCK_CREATE_RULESET, ctypes.c_char_p(attr), ctypes.c_size_t(len(attr)), 0
    )
    if ruleset_fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    try:
        trunc = (1 << 14) if abi >= 3 else 0
        rw_dir_rights = (_LL_DIR_RW | trunc) & handled
        for is_rw, paths in ((False, ro_paths), (True, rw_paths)):
            for path in paths:
                try:
                    dfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                except OSError:
                    continue
                try:
                    is_dir = stat.S_ISDIR(os.fstat(dfd).st_mode)
                    if is_rw:
                        access = rw_dir_rights if is_dir else ((_LL_FILE_RW | trunc) & handled)
                    else:
                        access = (_LL_DIR_RO if is_dir else _LL_FILE_RO) & handled
                    rule = struct.pack("=Qi", access, dfd)
                    if libc.syscall(
                        _SYS_LANDLOCK_ADD_RULE, ruleset_fd,
                        _LANDLOCK_RULE_PATH_BENEATH, ctypes.c_char_p(rule), 0,
                    ) != 0:
                        err = ctypes.get_errno()
                        raise OSError(err, os.strerror(err))
                finally:
                    os.close(dfd)
        if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
    finally:
        os.close(ruleset_fd)


def _gdb_landlock_paths(gdb: str, core: str, cwd_dir: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Collect deduplicated read-only and read-write realpaths for the cuda-gdb child."""
    gdb_real = os.path.realpath(gdb)
    gdb_dir = os.path.dirname(gdb_real)
    candidates = [
        "/usr", "/lib", "/lib64", "/bin",
        "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/localtime",
        "/proc", "/dev/urandom", "/dev/zero",
        gdb_dir,
        os.path.dirname(os.path.realpath(core)),
        os.environ.get("CUDA_HOME") or "",
    ]
    if os.path.basename(gdb_dir) == "bin":
        prefix = os.path.dirname(gdb_dir)
        candidates.extend(os.path.join(prefix, sub) for sub in ("lib", "lib64", "share"))
    ro = tuple(dict.fromkeys(
        os.path.realpath(p) for p in candidates if p and os.path.exists(p)
    ))
    rw = tuple(dict.fromkeys(
        os.path.realpath(p) for p in ("/dev/null", cwd_dir) if os.path.exists(p)
    ))
    return ro, rw


def gdb_command(gdb, core):
    """The argv of the one cuda-gdb call."""
    if any(ch in core for ch in "\x00\r\n"):
        raise ValueError(f"unsafe core path: {core!r}")
    argv = [gdb, "-batch", "-nx", "-q",
            "-ex", "set pagination off", "-ex", "set width 0",
            "-ex", "set height 0", "-ex", "set confirm off",
            "-nh",
            "-iex", "set auto-load off",
            "-iex", f"set auto-load safe-path {_NO_SOURCE_DIR}",
            "-iex", f"set auto-load scripts-directory {_NO_SOURCE_DIR}",
            "-iex", f"set debug-file-directory {_NO_SOURCE_DIR}",
            "-iex", "set debuginfod enabled off",
            "-iex", "set history save off",
            "-iex", "set style enabled off"]
    for setting in _NO_SOURCE:
        argv += ["-ex", setting]
    for name, cmd in _SCRIPT:
        argv += ["-ex", f"echo {_MARK.format(name)}\\n",
                 "-ex", cmd.format(core=core)]
    argv += ["-ex", f"echo {_MARK.format('end')}\\n"]
    return argv


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        proc.kill()


def _gdb_child_identity():
    """``(uid, gid)`` of ``GDB_USER`` for cuda-gdb to drop to when this server runs as root, else
    None, and cuda-gdb then runs as root. Whoever holds that uid or that group can read
    the core, so both must be cuda-gdb's alone. The account must exist and not be root. Its group
    must be named after it and list no other member, because ``gr_mem`` never names the accounts
    whose primary group it is. No other account may have its uid or take its group as primary.
    Neither may be the harness account's (``harness_eval._harness_child_identity``), which runs
    every person's run_harness code."""
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return None
    from .harness_eval import _harness_child_identity
    try:
        harness = _harness_child_identity()
    except RuntimeError:
        # The harness refuses to run, so no person's code runs as its account.
        harness = None
    try:
        pw = pwd.getpwnam(GDB_USER)
        group = grp.getgrgid(pw.pw_gid)
    except KeyError:
        return None
    if pw.pw_uid == 0 or pw.pw_gid == 0:
        return None
    if harness is not None and (pw.pw_uid == harness[0] or pw.pw_gid == harness[1]):
        return None
    if group.gr_name != GDB_USER or any(name != GDB_USER for name in group.gr_mem):
        return None
    if any(other.pw_name != GDB_USER and (other.pw_uid == pw.pw_uid or other.pw_gid == pw.pw_gid)
           for other in pwd.getpwall()):
        return None
    return pw.pw_uid, pw.pw_gid


# The line a cuda-gdb child writes ahead of cuda-gdb's own output where its system call filter did not
# install and the worker's word lets it go on (_gdb_preexec); _run_gdb takes it out and says it on stderr
_NO_FILTER_SAID = "[kbox] cuda-gdb runs without its system call filter:"


def _gdb_preexec(drop_ids, landlock, filter_required=True):
    """Subprocess hardening for cuda-gdb, run in the child before exec: zero core limit,
    NO_NEW_PRIVS, the uid drop, then Landlock (``landlock`` is ``(abi, read-only paths, read-write
    paths)``, abi 0 for none), then a system call filter under which cuda-gdb may make no socket or
    socket pair, connect, bind, listen or use io_uring (kerneltools' forbid_sockets): decoding a core
    needs none of them, and Landlock leaves a UNIX socket reached by its path and every UDP socket
    open. It sets no PR_SET_DUMPABLE: a uid change resets that flag and execve
    sets it again, so cuda-gdb is dumpable whatever this does, and root or another cuda-gdb under
    the same account may trace it. No person's code runs as that account (see
    _gdb_child_identity). Every step but the core limit and the filter fails closed: a failed
    setgroups would leave cuda-gdb the server's supplementary groups, root's gid 0 among them, and a
    failed NO_NEW_PRIVS or Landlock would leave it unconfined. ``_run_gdb`` then reports that
    cuda-gdb could not start. The filter follows the worker's word, as _run_gdb reads it: where it
    does not install (seccomp's TSYNC refused, or a machine it has no numbers for), it fails closed
    when ``filter_required``, as a worker under required does not start, and otherwise cuda-gdb goes
    on without it after one _NO_FILTER_SAID line, so a coredump is summarized wherever a worker runs."""
    with contextlib.suppress(OSError, ValueError):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
    if drop_ids is not None:
        uid, gid = drop_ids
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
    abi, ro_paths, rw_paths = landlock
    if abi >= 1:
        _apply_gdb_landlock(abi, ro_paths, rw_paths)
    if sys.platform.startswith("linux"):
        try:
            forbid_sockets()
        except OSError as exc:
            if filter_required:
                raise
            os.write(2, f"{_NO_FILTER_SAID} {exc}\n".encode())


def _share_core_with(core, gid):
    """Let the dropped cuda-gdb, through group ``gid`` that only ``GDB_USER`` holds, read ``core``,
    and let no other account read it: a core holds a person's kernel images and parameters, and
    with ``memory: true`` device memory too. The core becomes this server's with group ``gid`` and
    mode 0o440, so cuda-gdb may read it but neither write it nor change its mode. Its folder keeps
    its owner and takes group ``gid`` with mode 0o710, so only that group may pass through it and
    none may list it. The core is changed through a descriptor opened without following a symbolic
    link, and is closed to others before the folder opens, so the driver's own mode on the core is
    never reachable. A missing core, or anything but a regular file, is left alone."""
    try:
        fd = os.open(core, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return
        os.fchmod(fd, 0o440)
        os.fchown(fd, os.geteuid(), gid)
    finally:
        os.close(fd)
    parent = os.path.dirname(core)
    if parent:
        os.chown(parent, -1, gid)
        os.chmod(parent, 0o710)


class _GdbNotStarted(Exception):
    """cuda-gdb could not be started. The message is the block's ``why`` and names no host path."""


def _not_started(cwd_dir, exc):
    """Remove cuda-gdb's working folder, if it was made, and return the ``_GdbNotStarted`` that
    says ``exc`` stopped it, naming only the error's type."""
    if cwd_dir:
        shutil.rmtree(cwd_dir, ignore_errors=True)
    return _GdbNotStarted(f"cuda-gdb could not start ({type(exc).__name__}), so the core "
                          "was not summarized")


def _run_gdb(gdb, core, timeout_s):
    """(output text, timed_out). Output goes to a file read back capped; a watcher kills the
    group past ``_MAX_GDB_FILE``, and a timeout kills it too. Raises ``_GdbNotStarted`` when
    cuda-gdb cannot start, a failed uid drop or an unsafe core path included."""
    from ._isolated_env import build_child_env
    try:
        argv = gdb_command(gdb, core)
    except ValueError as exc:
        raise _not_started(None, exc) from exc
    drop_ids = _gdb_child_identity()
    # A fresh empty cwd: gdb resolves a relative ``#line`` path against it.
    cwd_dir = tempfile.mkdtemp(prefix="kbox_gdbcwd_", dir=_capture_parent(drop_ids))
    child_env = build_child_env()
    child_env["HOME"] = cwd_dir
    # cuda-gdb keeps scratch and a lock under $TMPDIR/cuda-dbg. Its own private folder, never the
    # server's TMPDIR, which a dropped cuda-gdb may not write, nor a shared /tmp/cuda-dbg that
    # another account could make first.
    child_env["TMPDIR"] = cwd_dir
    if drop_ids is not None:
        uid, gid = drop_ids
        # mkdtemp made it 0700, and nothing changes it by path once cuda-gdb's account owns it.
        try:
            os.chown(cwd_dir, uid, gid)
        except OSError as exc:
            raise _not_started(cwd_dir, exc) from exc
        with contextlib.suppress(OSError):
            _share_core_with(core, gid)
    # Landlock lets cuda-gdb read only system folders, its own install and the core's folder, and
    # write only its working folder and /dev/null; from ABI 4 it may use no TCP, and from ABI 6 it
    # may signal or reach an abstract socket only inside its own domain. The filter after it lets
    # cuda-gdb make no socket at all (_gdb_preexec), and it must install where a worker's must: under
    # the word required.
    abi = _gdb_landlock_abi()
    landlock = (abi, *_gdb_landlock_paths(gdb, core, cwd_dir)) if abi >= 1 else (0, (), ())
    filter_required = _confine_word(os.environ.get(CONFINE_ENV)) == "required"
    with tempfile.TemporaryFile() as out:
        try:
            proc = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL,
                stdout=out, stderr=subprocess.STDOUT,
                cwd=cwd_dir, env=child_env, start_new_session=True,
                preexec_fn=lambda: _gdb_preexec(drop_ids, landlock, filter_required))
        except (OSError, subprocess.SubprocessError) as exc:
            # A setgroups, setgid, setuid, NO_NEW_PRIVS, Landlock or filter step that fails in
            # the preexec_fn arrives as SubprocessError.
            raise _not_started(cwd_dir, exc) from exc
        size_capped = threading.Event()
        stop = threading.Event()

        def watch():
            while not stop.wait(0.2):
                try:
                    if os.fstat(out.fileno()).st_size > _MAX_GDB_FILE:
                        size_capped.set()
                        _kill_group(proc)
                        return
                except OSError:
                    return
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            proc.wait()
        finally:
            stop.set()
            watcher.join(timeout=1.0)
            shutil.rmtree(cwd_dir, ignore_errors=True)
        out.seek(0)
        raw = out.read(_MAX_GDB_FILE + 1)
    if raw.startswith(_NO_FILTER_SAID.encode()):
        said, _, raw = raw.partition(b"\n")
        print(said.decode("utf-8", "replace"), file=sys.stderr)
    at = raw.find(_MARK.format("disas").encode())
    cap = _MAX_GDB_FILE if 0 <= at < _MAX_GDB_OUTPUT else _MAX_GDB_OUTPUT
    text = raw[:cap].decode("utf-8", "replace")
    if len(raw) > cap:
        text += "\n[... cuda-gdb output cut at %d bytes ...]\n" % cap
    elif size_capped.is_set():
        text += ("\n[... cuda-gdb output stopped: file grew past "
                 f"{_MAX_GDB_FILE} bytes ...]\n")
    # A size cap truncates; the earlier sections are whole and still parse.
    return text, timed_out


# Transcript shapes (cuda-gdb guide, "GPU core dump support"): ``CUDA Exception: Warp Illegal
# Address``, ``The exception was triggered at PC 0x7fffd7a6e2e0 (k.cu:5)``, ``$1 =
# 0x7fffd7a6e2e0``, ``_Z10null_writePf + 112 in section .text._Z10null_writePf``.

_EXC_RE = re.compile(r"CUDA Exception:\s*(.+?)\s*$", re.M)
_SIGNAL_RE = re.compile(
    r"received signal (CUDA_EXCEPTION_\d+),\s*(.+?)\.?\s*$", re.M)
_TRIGGER_RE = re.compile(
    r"exception was triggered at PC (0x[0-9a-fA-F]+)(?:\s*\(([^)]*)\))?")
_FRAME_RE = re.compile(
    r"^#0\s+(?:(0x[0-9a-fA-F]+)\s+in\s+)?(.+?)<<<\(([\d,]+)\),\(([\d,]+)\)>>>"
    r"(?:.*?\sat\s+(\S+):(\d+))?", re.M)
_COORD_SCALAR_RE = re.compile(r"\b(kernel|grid|device|sm|warp|lane)\s+(\d+)")
_COORD_VEC_RE = re.compile(r"\b(block|thread)\s+\((\d+),\s*(\d+),\s*(\d+)\)")
# A pointer value can carry a cast before the hex; ``$1 = void`` has none.
_VALUE_RE = re.compile(r"^\$\d+\s*=\s*[^\n]*?\b(0x[0-9a-fA-F]+)", re.M)
_KROW_RE = re.compile(r"\(\d+,\d+,\d+\)\s+\(\d+,\d+,\d+\)\s+(\S.*?)\s*$")
# Leading whitespace is allowed so an indented local label is still read and refused.
_SYMBOL_RE = re.compile(
    r"^\s*(\S.*?)(?:\s\+\s(\d+))?\s+in section\s+(\S+)", re.M)
_INSN_RE = re.compile(
    r"^\s*(?:[*=]>|\*=>|=\*>)?\s*(0x[0-9a-fA-F]+)\s*"
    r"(?:<(.*?)(?:\+(\d+))?>)?:\s*(.+?)\s*$", re.M)
_OPEN_FAIL_RE = re.compile(r"^(Failed to read core file:.*)$", re.M)
_DISAS_FUNC_RE = re.compile(
    r"Dump of assembler code for function\s+(.+?)\s*:", re.M)
# The symbol annotation lets the first row be proven the function base: gdb can anchor a dump on an
# interior minimal symbol.
_DISAS_ROW_RE = re.compile(
    r"^\s*(?:[*=]>|\*=>|=\*>)?\s*(0x[0-9a-fA-F]+)\s*"
    r"(?:<(.*?)(?:\+(\d+))?>)?:\s*(.+?)\s*$",
    re.M)
# A gdb source-line echo, dropped from the tail as a belt (host-file disclosure).
_SOURCE_ECHO_RE = re.compile(r"^\s*\d+\t")


def _disas_locate(disas_text, pc_int, func_base=None):
    """(function, offset, sass, base) from a ``disassemble`` dump. ``base`` is used only when
    the first row is proven to be the function start (``func_base``, the ``.text.<fn>``
    section's function, at offset 0): a dump anchored on an interior label would give a wrong
    offset. Unproven, ``base`` is None and the caller falls back, never to a wrong number."""
    if not disas_text:
        return None, None, None, None
    fn_m = _DISAS_FUNC_RE.search(disas_text)
    function = fn_m.group(1).strip() if fn_m else None
    if function:
        function = re.split(r"[\s(]", function, maxsplit=1)[0] or None
    rows = _DISAS_ROW_RE.findall(disas_text)   # (addr, sym, symoff, text)
    if not rows:
        return function, None, None, None
    f_addr, f_sym, f_symoff, _ = rows[0]
    # Without the section's function we cannot tell a function-start dump from an interior anchor
    # (both show ``<+0>`` first), so refuse rather than measure a wrong offset.
    base = None
    if (f_symoff in (None, "0") and func_base is not None
            and function == func_base
            and (not f_sym or f_sym == func_base)):
        base = int(f_addr, 16)
    offset = sass = None
    for addr, sym, symoff, text in rows:
        if int(addr, 16) == pc_int:
            if base is not None:
                offset = int(addr, 16) - base
            sass = text.rstrip(" ;").strip() or None
            break
    return function, offset, sass, base


def _sections(text):
    # Split on "\n" only: splitlines() also breaks on U+0085/U+2028/U+2029 and would orphan the
    # tail of a source-echo line past the ``_tail`` belt.
    out, name = {}, None
    for line in (text or "").split("\n"):
        m = _MARK_RE.match(line.strip())
        if m:
            name = m.group(1)
            out.setdefault(name, [])
            continue
        if name is not None:
            out[name].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def _coords(text):
    if not text:
        return None
    got = {}
    for key, val in _COORD_SCALAR_RE.findall(text):
        got.setdefault(key, int(val))
    for key, x, y, z in _COORD_VEC_RE.findall(text):
        got.setdefault(key, [int(x), int(y), int(z)])
    return got or None


def parse(text):
    """cuda-gdb's transcript -> the summary fields, with ``why`` for what could not be read.
    Never raises: an exception would lose the whole coredump block."""
    try:
        return _parse(text)
    except Exception as exc:
        return {"exception": None, "kernel": None, "function": None,
                "pc": None, "pc_from": None, "pc_offset": None, "sass": None,
                "source": None, "coordinates": None, "line": None,
                **dict.fromkeys(ADDRESS_KEYS),
                "why": ("cuda-gdb's transcript could not be parsed "
                        f"({type(exc).__name__}); summary_tail is its end")}


def _parse(text):
    sec = _sections(text)
    opened_raw = sec.get("open", text or "")
    # Strip source-echo lines before parsing any field, so a host file's text can never be matched
    # into a returned field. Split on "\n" only (see _sections).
    opened = "\n".join(ln for ln in opened_raw.split("\n")
                       if not _SOURCE_ECHO_RE.match(ln))
    out = {"exception": None, "kernel": None, "function": None, "pc": None,
           "pc_from": None, "pc_offset": None, "sass": None, "source": None,
           "coordinates": None, "line": None, "why": None,
           **dict.fromkeys(ADDRESS_KEYS)}
    fail = _OPEN_FAIL_RE.search(opened)
    if fail:
        out["why"] = f"cuda-gdb could not open the core: {fail.group(1)}"
        return out
    m = _EXC_RE.search(opened)
    if m:
        out["exception"] = m.group(1)
    else:
        m = _SIGNAL_RE.search(opened)
        if m:
            out["exception"] = f"{m.group(2)} ({m.group(1)})"
    frame = _FRAME_RE.search(opened)
    if frame:
        out["kernel"] = frame.group(2).strip()
        if frame.group(5):
            out["source"] = {"file": frame.group(5), "line": int(frame.group(6))}
    trig = _TRIGGER_RE.search(opened)
    if trig and trig.group(2) and out["source"] is None:
        fl = trig.group(2).rsplit(":", 1)
        # isdigit() accepts non-ASCII digits int() rejects: a crafted trigger must not crash.
        if len(fl) == 2 and fl[1].isascii() and fl[1].isdigit():
            out["source"] = {"file": fl[0], "line": int(fl[1])}
    # the focus query first, the open banner's focus line as the fallback
    out["coordinates"] = _coords(sec.get("focus")) or _coords(
        "\n".join(ln for ln in opened.split("\n") if "focus" in ln))

    # $errorpc is the faulting instruction; $pc can be past it. $pc only without an error PC.
    for which, val_key, sym_key, insn_key in (
            ("errorpc", "errorpc", "symbol", "sass"),
            ("pc", "pc", "symbol_pc", "sass_pc")):
        v = _VALUE_RE.search(sec.get(val_key, ""))
        if not v and which == "errorpc" and trig:
            v_text = trig.group(1)
        elif v:
            v_text = v.group(1)
        else:
            continue
        pc_int = int(v_text, 16)
        out["pc"] = hex(pc_int)
        out["pc_from"] = which
        # The function base is the ``.text.<fn>`` section name only: info symbol and x/i report the
        # nearest symbol, which can be an interior label.
        sym = _SYMBOL_RE.search(sec.get(sym_key, ""))
        func_base = None
        if sym and sym.group(3) and sym.group(3).startswith(".text."):
            func_base = sym.group(3)[len(".text."):] or None
        # The function-base disassembly first: _disas_locate rejects an interior anchor.
        if which == "errorpc":
            _fn, off, sass, base = _disas_locate(
                sec.get("disas", ""), pc_int, func_base)
            out["_disas_base"] = base
            if off is None and base is not None:
                off = pc_int - base
            if off is not None:
                out["pc_offset"] = off
            if sass:
                out["sass"] = sass
        # Then info symbol / x/i as the fallback; an offset only when the symbol is that function.
        if out["function"] is None:
            out["function"] = func_base or out["kernel"]
        insn = _INSN_RE.search(sec.get(insn_key, ""))
        if insn and out["sass"] is None:
            out["sass"] = insn.group(4).rstrip(" ;").strip() or None
        if out["pc_offset"] is None:
            if sym and func_base is not None and sym.group(1) == func_base:
                out["pc_offset"] = int(sym.group(2) or 0)
            elif (insn and insn.group(2) and func_base is not None
                  and insn.group(2) == func_base):
                out["pc_offset"] = int(insn.group(3) or 0)
            elif sym or insn:
                out["_offset_unreliable"] = (
                    "offset measured from an interior label, not the "
                    "function base; disassemble the cubin to place it")
        break
    if out["kernel"] is None:
        # The focused row is starred; its last column is ``name(args)`` (older: ``name args``).
        rows = [ln for ln in sec.get("kernels", "").splitlines()
                if _KROW_RE.search(ln)]
        focused = [ln for ln in rows if ln.lstrip().startswith("*")]
        for ln in (focused or (rows if len(rows) == 1 else [])):
            inv = _KROW_RE.search(ln).group(1)
            out["kernel"] = re.split(r"[\s(]", inv, maxsplit=1)[0] or None
            break

    offset_unreliable = out.pop("_offset_unreliable", None)
    missing = [k for k in ("exception", "kernel", "pc", "pc_offset", "sass")
               if out[k] is None]
    if out["exception"] is None:
        out["why"] = ("cuda-gdb opened the core but named no exception; "
                      "summary_tail is its transcript")
    elif offset_unreliable and out["pc_offset"] is None:
        # A wrong offset is worse than none: name what is missing and why.
        extra = [m for m in missing if m != "pc_offset"]
        out["why"] = offset_unreliable + (
            f"; also no {', '.join(extra)}" if extra else "")
    elif missing:
        out["why"] = f"cuda-gdb did not give {', '.join(missing)}"
    out.update(_address(sec, out))
    out.pop("_disas_base", None)
    parts = [out["exception"] or "no exception named"]
    if out["kernel"]:
        parts.append(f"in {out['kernel']}")
    if out["pc_offset"] is not None:
        parts.append(f"at +{out['pc_offset']:#x}")
    if out["sass"]:
        parts.append(f"({out['sass']})")
    if out["address"]:
        parts.append(f"address {out['address']} "
                     f"({out['address_space']}, focused thread)")
    c = out["coordinates"] or {}
    if "block" in c and "thread" in c:
        parts.append("block ({},{},{}) thread ({},{},{})".format(
            *c["block"], *c["thread"]))
    out["line"] = " ".join(parts)
    return out


# The fault address. cuda-gdb 13.4 prints none for a core (checked on Modal L4 cores, driver 580),
# and cudacoredump.h stores no error address. So it is rebuilt from the faulting row's address
# operand and the focused thread's registers, and is exact or null with a why. The registers are
# those at $pc, which can be past $errorpc, so it refuses when: the faulting row writes its own
# address registers; a row between $errorpc and $pc is a control op or names a register at or below
# the highest one the address reads; the dump is not the whole function; a row at or after $pc
# branches back to $pc or before; a jump lands between $errorpc and $pc; or the thread is inactive,
# elsewhere, or guarded off (for UR/UP, any lane).

# ``address_why`` says why ``address`` is null; operand and space ride even then.
ADDRESS_KEYS = ("address", "address_space", "address_operand",
                "address_from", "address_why")
# Opcodes (before the first '.') whose address is read, and their space; global and generic take
# one 64-bit base register.
_ADDR_OPS = MappingProxyType({
    "LDG": "global", "STG": "global", "ATOMG": "global", "REDG": "global",
    "LD": "generic", "ST": "generic", "ATOM": "generic", "RED": "generic",
    "LDS": "shared", "STS": "shared", "ATOMS": "shared",
    "LDL": "local", "STL": "local"})
_WIDE_SPACES = frozenset({"global", "generic"})
_CONTROL_OPS = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT",
    "KILL", "BSSY", "BSYNC", "BREAK", "BPT", "WARPSYNC", "RTT", "BMOV",
    "SSY", "SYNC", "PBK", "BRK", "PCNT", "CONT", "PRET", "PEXIT", "JCAL",
    "YIELD", "ENDCOLLECTIVE", "PREEXIT"})
# At or after $pc: jumps whose target is not in the row, and calls (a callee can come back).
_INDIRECT_OPS = frozenset({"BRX", "BRXU", "JMX", "JMXU", "RET", "RTT",
                           "SYNC", "BRK", "CONT", "PRET", "CALL", "JCAL"})
_DIRECT_OPS = frozenset({"BRA", "JMP"})
# Destination registers per size modifier (``LDG.E.128 R4`` writes R4-R7). Any other digit-bearing
# modifier is an unknown size, taken to run from the first register up.
_WIDTH_REGS = MappingProxyType({"64": 2, "128": 4, "256": 8,
                                "F64": 2, "S64": 2, "U64": 2})
_ONE_REG = frozenset({"U8", "S8", "U16", "S16", "32", "U32", "S32", "F32",
                      "F16x2", "BF16x2"})
#: ``[@[!]Pn ]OPCODE[.MOD...] operands``
_ROW_PARSE_RE = re.compile(
    r"^\s*(?:@(!?)(U?P[0-6T])\s+)?([A-Z][A-Z0-9_]*)((?:\.[A-Za-z0-9_]+)*)"
    r"(?:\s+(.*))?$")
# Bracket groups that are not an address: ``c[..][..]`` banks and ``desc[URn]`` policy.
_NOT_ADDR_RE = re.compile(r"\bc\[[^\[\]]*\]\[[^\[\]]*\]|\b\w*desc\[[^\[\]]*\]")
_BRACKET_RE = re.compile(r"\[([^\[\]]*)\]")
#: one term of an address: a register (``R2.64``, ``R7.X4``, ``UR4``) or an
#: immediate, after a ``+``/``-`` separator (none for the first)
_TERM_RE = re.compile(
    r"([+-]?)(-?)(?:(U?R(?:\d{1,3}|Z))((?:\.[A-Z0-9]+)*)|(0x[0-9a-fA-F]+))")
_SCALES = MappingProxyType({"": 1, ".X4": 4, ".X8": 8, ".X16": 16})
#: an ``info registers`` row with a value (``RPC.LO <unavailable>`` has none)
_REG_ROW_RE = re.compile(
    r"^(U?R\d+|U?P[0-6]|RZ|URZ|PT|UPT)\s+(0x[0-9a-fA-F]+)\b", re.M)
#: the focused (starred) row of ``info cuda lanes``: lane, state, its PC
_LANE_ROW_RE = re.compile(r"^\*\s*(\d+)\s+(\S+)(?:\s+(0x[0-9a-fA-F]+))?", re.M)
_GPR_RE = re.compile(r"\bR(\d{1,3})\b")
_UR_RE = re.compile(r"\bUR(\d{1,3})\b")
#: a register name too long to be one (no file has 1000 registers): refuse
_ODD_REG_RE = re.compile(r"\bU?R\d{4,}")
_LANES_RE = re.compile(r"^\s*\*?\s*(\d{1,3})\s+(\S+)", re.M)
# Rows of every fleet arch (sm_70 on) are this far apart; a gap is a row this did not read.
_INSN_BYTES = 16
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")


def _mask(text, pattern):
    """Blank every match to spaces, keeping positions so later offsets still index the original."""
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def _parse_row(text):
    """(negate, guard, op, mods, operands) of one SASS row, or None."""
    # rstripped first: ``\s*;?\s*$`` after ``.*?`` was cubic on a long operand run.
    m = _ROW_PARSE_RE.match((text or "").rstrip(" ;\t"))
    if not m:
        return None
    return (m.group(1) == "!", m.group(2), m.group(3),
            [t for t in (m.group(4) or "").split(".") if t], m.group(5) or "")


def _terms(text):
    """[(sign, register or None, suffix, immediate)] of an address operand, or None."""
    s = re.sub(r"\s+", "", text)
    pos, out = 0, []
    while pos < len(s):
        m = _TERM_RE.match(s, pos)
        if not m or m.end() == pos or (pos == 0) != (m.group(1) == ""):
            return None
        sign = -1 if (m.group(1) == "-") != (m.group(2) == "-") else 1
        if m.group(3):
            if sign < 0:
                return None          # a subtracted register is no SASS form
            out.append((1, m.group(3), m.group(4), None))
        else:
            out.append((sign, None, "", int(m.group(5), 16)))
        pos = m.end()
    return out or None


def _reg_index(name):
    """(file, index) of ``R7`` / ``UR4``; RZ/URZ are (file, None)."""
    file = "UR" if name.startswith("UR") else "R"
    tail = name[len(file):]
    return file, (None if tail == "Z" else int(tail))


def _address(sec, out):
    """The ``ADDRESS_KEYS`` fields for ``out``. Never raises: an unforeseen input refuses."""
    try:
        return _address_checked(sec, out)
    except Exception as exc:          # pragma: no cover - the belt
        return {**dict.fromkeys(ADDRESS_KEYS), "address_why": (
            f"the transcript could not be decoded ({type(exc).__name__})")}


def _address_checked(sec, out):
    res = dict.fromkeys(ADDRESS_KEYS)

    def refuse(why):
        res["address_why"] = why
        return res
    if out.get("pc") is None or out.get("pc_from") != "errorpc":
        return refuse("no $errorpc: without it the faulting row is unknown "
                      "($pc can be past it)")
    errorpc = int(out["pc"], 16)
    row = _parse_row(out.get("sass"))
    if row is None:
        return refuse("the faulting row could not be read")
    neg, guard, op, mods, operands = row
    space = _ADDR_OPS.get(op)
    if space is None:
        return refuse(f"the faulting instruction ({op}) is not a load, store "
                      "or atomic whose address this reads")
    masked = _mask(operands, _NOT_ADDR_RE)
    groups = list(_BRACKET_RE.finditer(masked))
    if len(groups) != 1:
        return refuse(f"{op} has {len(groups)} address operands, not one")
    res["address_space"] = space
    res["address_operand"] = groups[0].group(0)
    terms = _terms(groups[0].group(1))
    wide = space in _WIDE_SPACES
    regs = [t for t in (terms or []) if t[1] is not None]
    imms = [t for t in (terms or []) if t[1] is None]
    form_ok = terms is not None and len(imms) <= 1
    if form_ok and wide:
        # exactly one 64-bit base register (``R2.64`` / ``UR4.64``)
        form_ok = len(regs) == 1 and regs[0][2] == ".64"
    elif form_ok:
        # shared / local: at most one R (scaled or not), one UR, 32-bit
        r = [t for t in regs if not t[1].startswith("UR")]
        u = [t for t in regs if t[1].startswith("UR")]
        form_ok = (len(r) <= 1 and len(u) <= 1
                   and all(t[2] in _SCALES for t in r)
                   and all(t[2] == "" for t in u))
    if not form_ok:
        return refuse(f"the address operand {res['address_operand']} is not "
                      "a form this decodes")
    need = []
    for _s, name, suffix, _i in regs:
        file, idx = _reg_index(name)
        if idx is not None:
            need += [(file, idx), (file, idx + 1)] if suffix == ".64" else [
                (file, idx)]
    reg_vals = {m.group(1): int(m.group(2), 16)
                for m in _REG_ROW_RE.finditer(sec.get("regs", ""))}
    if not reg_vals:
        return refuse("cuda-gdb printed no registers for the focused thread")
    lane = _LANE_ROW_RE.search(sec.get("lanes", ""))
    if not lane:
        return refuse("cuda-gdb did not list the focused lane")
    if lane.group(2) != "active":
        return refuse(f"the focused lane is not active ({lane.group(2)})")
    pc_m = _VALUE_RE.search(sec.get("pc", ""))
    if not pc_m:
        return refuse("cuda-gdb gave no $pc")
    pc = int(pc_m.group(1), 16)
    if lane.group(3) is None or int(lane.group(3), 16) != pc:
        return refuse("the focused lane's PC is not $pc, so its registers "
                      "cannot be placed")
    for file, idx in need:
        if f"{file}{idx}" not in reg_vals:
            return refuse(f"the core gave no value for {file}{idx}")
    if (any(f == "UR" for f, _i in need)
            or (guard or "").startswith("UP")):
        # UR / UP belong to the warp: a diverged lane group could have rewritten them.
        states = {st for _ln, st in _LANES_RE.findall(sec.get("lanes", ""))}
        if states != {"active"}:
            return refuse("the address reads a uniform register and not "
                          "every lane of the warp is active at $pc")
    # The guard: did this thread run the access?
    if guard is not None:
        if guard in ("PT", "UPT"):
            ran = True
        elif guard not in reg_vals:
            return refuse(f"the core gave no value for the guard {guard}")
        else:
            ran = reg_vals[guard] != 0
        if ran == neg:
            return refuse(f"the guard @{'!' if neg else ''}{guard} is false "
                          "for the focused thread: it did not run this access")
    base_text = "+".join(t[1] + t[2] for t in regs)
    sizes = [t for t in mods if any(c.isdigit() for c in t)]
    if all(t in _WIDTH_REGS or t in _ONE_REG for t in sizes):
        width = max([_WIDTH_REGS.get(t, 1) for t in sizes] or [1])
    else:
        width = 1 << 10               # an unknown size: from the first up
    dest_part = masked[:groups[0].start()]
    if _ODD_REG_RE.search(dest_part):
        return refuse(f"the faulting {op} names a register this cannot read")
    for file, rx in (("R", _GPR_RE), ("UR", _UR_RE)):
        for m in rx.finditer(dest_part):
            k = int(m.group(1))
            hit = [i for f, i in need if f == file and k <= i < k + width]
            if hit:
                return refuse(
                    f"the faulting {op} writes {file}{k}"
                    + ("" if width == 1 else " and up" if width > 8
                       else f"-{file}{k + width - 1}")
                    + f", part of its own address {base_text}, so the core "
                    "no longer holds the address")
    if guard and re.search(rf"\b{guard}\b|\bU?PR\b", dest_part):
        return refuse(f"the faulting {op} writes its own guard {guard}")
    disas = sec.get("disas", "")
    if "End of assembler dump." not in disas:
        return refuse("the disassembly is cut short, so the rows after the "
                      "fault cannot be checked")
    found = _DISAS_ROW_RE.findall(disas)
    rows = {int(a, 16): t.rstrip(" ;").strip() for a, _s, _o, t in found}
    if len(rows) != len(found):
        return refuse("the disassembly lists one address twice, so its rows "
                      "cannot all be checked")
    if errorpc not in rows or pc not in rows or pc < errorpc:
        return refuse("$pc is not after $errorpc in the faulting function's "
                      "disassembly")
    # The dump must be the whole function: an interior anchor hides rows that could jump.
    base = out.get("_disas_base")
    if base is None or base != min(rows):
        return refuse("the disassembly is not proven to start at the "
                      "function base, so its jumps cannot all be checked")
    # Every line must be a row this read, back to back: an unread row is an unchecked row.
    body = disas.split("Dump of assembler code", 1)[-1].split(
        "End of assembler dump.", 1)[0].split("\n")[1:]
    unread = [ln for ln in body if ln.strip() and not _DISAS_ROW_RE.match(ln)]
    addrs = sorted(rows)
    if unread or any(b - a != _INSN_BYTES for a, b in zip(addrs, addrs[1:])):
        return refuse("the disassembly has a row this could not read, so "
                      "the rows after the fault cannot all be checked")
    last = addrs[-1]
    # A BSYNC / BREAK / WARPSYNC after $pc can resume at or before it: a loop back.
    bssy_back = any(
        r is not None and r[2] == "BSSY" and (
            not _HEX_RE.findall(_mask(r[4], _BRACKET_RE))
            or int(_HEX_RE.findall(_mask(r[4], _BRACKET_RE))[-1], 16) <= pc)
        for r in (_parse_row(t) for t in rows.values()))
    parsed = {a: _parse_row(t) for a, t in rows.items()}
    if any(_ODD_REG_RE.search(t) for t in rows.values()):
        return refuse("a row names a register this cannot read")
    # $pc past $errorpc: the thread ran the access only if nothing jumps into the rows after it.
    for addr, r in sorted(parsed.items()):
        if pc == errorpc:
            break
        if r is None:
            return refuse(f"the row at {addr:#x} could not be read")
        rop, ropnds = r[2], r[4]
        if rop in ("BRX", "BRXU", "JMX", "JMXU"):
            return refuse(f"the {rop} at {addr:#x} can land anywhere, so the "
                          "focused thread may not have run the access")
        hexes = _HEX_RE.findall(_mask(ropnds, _BRACKET_RE))
        if rop in _DIRECT_OPS and not hexes:
            return refuse(f"the {rop} at {addr:#x} has no target this reads, "
                          "so the focused thread may not have run the access")
        if any(errorpc < int(h, 16) <= pc for h in hexes):
            return refuse(f"the {rop} at {addr:#x} lands between the fault and "
                          "$pc, so the focused thread may not have run the "
                          "access")
    gmax = max([i for f, i in need if f == "R"], default=-1)
    umax = max([i for f, i in need if f == "UR"], default=-1)
    for addr in sorted(rows):
        if addr <= errorpc:
            continue
        r = parsed[addr]
        if r is None:
            return refuse(f"the row at {addr:#x} after the fault could not be "
                          "read")
        _n, _g, rop, _m, ropnds = r
        if addr < pc and rop in _CONTROL_OPS:
            return refuse(f"a {rop} runs between the fault and $pc, so "
                          "the path there is unknown")
        if addr < pc and ("MAXREG" in rop or any(
                "ALLOC" in t for t in r[3])):
            # USETMAXREG changes the register count while naming no register itself.
            return refuse(f"a {rop} between the fault and $pc changes the "
                          "warp's register count, so the address register's "
                          "value cannot be trusted")
        if addr <= pc:
            # A row's text does not say what it writes or how wide: any register outside brackets
            # at or below the highest address register refuses. The row at $pc is checked too.
            outside = _mask(ropnds, _BRACKET_RE)
            for rx, top, file in ((_GPR_RE, gmax, "R"), (_UR_RE, umax, "UR")):
                low = [int(m.group(1)) for m in rx.finditer(outside)
                       if int(m.group(1)) <= top]
                if low:
                    return refuse(
                        f"the {rop} between the fault and $pc may write "
                        f"{file}{low[0]} and up, which the address "
                        f"{base_text} reads")
            if guard and re.search(rf"\b{guard}\b|\bU?PR\b", ropnds):
                return refuse(f"the {rop} between the fault and $pc may "
                              f"write the guard {guard}")
            if addr < pc:
                continue
        if rop in _INDIRECT_OPS:
            return refuse(f"a {rop} at or after $pc can jump back, so a loop "
                          "could have run the access again with newer "
                          "registers")
        hexes = _HEX_RE.findall(_mask(ropnds, _BRACKET_RE))
        if rop in _DIRECT_OPS and not hexes:
            return refuse(f"the {rop} at {addr:#x} has no target this "
                          "reads, so a loop cannot be ruled out")
        if bssy_back and rop in ("BSYNC", "BREAK", "WARPSYNC"):
            return refuse(f"the {rop} at {addr:#x} can resume at a BSSY "
                          "target at or before $pc: a loop could have run "
                          "the access again with newer registers")
        # A code address at or before $pc in a later row means a loop could have rerun the access,
        # and a control target outside the dump was never checked.
        back = [h for h in hexes if base <= int(h, 16) <= pc
                or rop in _CONTROL_OPS and not pc < int(h, 16) <= last]
        if back:
            return refuse(f"the {rop} at {addr:#x} goes back to {back[0]}: a "
                          "loop could have run the access again with newer "
                          "registers")
    total = 0
    for sign, name, suffix, imm in terms:
        if name is None:
            total += sign * imm
            continue
        file, idx = _reg_index(name)
        if idx is None:
            continue
        val = reg_vals[f"{file}{idx}"]
        if suffix == ".64":
            val |= reg_vals[f"{file}{idx + 1}"] << 32
        total += val * _SCALES.get(suffix, 1)
    total &= (1 << 64) - 1 if wide else (1 << 32) - 1
    res.update(address=hex(total), address_from="registers")
    return res


# The ``open`` region holds ``target cudacore``'s uncontrolled output, including gdb's stop-frame
# source echo: only its parsed fields ride the wire. ``lanes`` and ``regs`` are parsed into the
# address and too long for the tail.
_TAIL_SKIP_SECTIONS = frozenset({"open", "lanes", "regs"})


def _tail(text, core):
    """``summary_tail``: only the text of our ``==kbox:<marker>==`` sections, never the
    free-form ``open`` region where gdb echoes source. That is the guarantee no host source
    reaches the wire; the path lockdown is defence in depth."""
    from .nvrtc import _scrub_paths_in_text
    sec = _sections(text or "")
    chunks = []
    for name, body in sec.items():       # insertion order = marker order
        if name in _TAIL_SKIP_SECTIONS:
            continue
        chunks.append(f"==kbox:{name}==\n{body}".rstrip())
    out = "\n".join(chunks)
    out = out.replace(core, "<core>").replace(os.path.dirname(core), "<coredir>")
    # A belt only: drop any ``<lineno>\t`` echo in a kept section (split on "\n" only).
    out = "\n".join(ln for ln in out.split("\n")
                    if not _SOURCE_ECHO_RE.match(ln))
    if len(out) > _MAX_TAIL:
        out = "...\n" + out[-_MAX_TAIL:]
    return _scrub_paths_in_text(out)
