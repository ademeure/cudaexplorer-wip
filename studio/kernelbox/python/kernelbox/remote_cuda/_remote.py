"""The remote half of a shim call: stage files, run one tool, collect outputs (stdlib only;
``app.py`` wraps :func:`execute`). A ``remote-cuda@1`` request names the tool, argv, cwd,
files, watched dirs, the caller's CUDA home alias, allowlisted env, stdin, a timeout and the
tool sha256 this end must run. Paths are checked after resolving symlinks, so nothing
touches system dirs or the toolkit, and every file is removed afterwards so a warm container
carries nothing between calls."""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
import time

from . import PROTOCOL, TOOLS

ENV_ALLOW = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")

#: Outputs larger than this in total are left out and named in ``truncated``.
MAX_RETURN_BYTES = 1 << 30

_SYSTEM_ROOTS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/proc",
                 "/sys", "/dev", "/opt", "/root", "/boot", "/run")


class RequestError(ValueError):
    """A request this end refuses before running anything."""


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _is_system_path(path: str) -> bool:
    real = os.path.normpath(path)
    return any(_under(real, r) for r in _SYSTEM_ROOTS)


def _resolved(path: str) -> str:
    """``path`` with directory symlinks resolved; a final symlink is replaced, never followed."""
    head, tail = os.path.split(os.path.normpath(path))
    return os.path.join(os.path.realpath(head), tail)


def _forbidden(path: str, cuda_home: str) -> bool:
    """A system path or the toolkit, before or after resolving symlinks."""
    toolkit = os.path.realpath(cuda_home)
    return any(_is_system_path(p) or _under(p, toolkit)
               for p in (os.path.normpath(path), _resolved(path)))


_TOOL_SHA: dict = {}


def tool_sha256(path: str) -> str:
    real = os.path.realpath(path)
    if real not in _TOOL_SHA:
        h = hashlib.sha256()
        with open(real, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _TOOL_SHA[real] = h.hexdigest()
    return _TOOL_SHA[real]


def _snapshot(dirs, cuda_home: str = "/usr/local/cuda") -> dict:
    """(mtime_ns, size) of every file under ``dirs``, links not
    followed, system dirs never entered."""
    seen = {}
    for top in dirs:
        if not os.path.isdir(top):
            continue
        shallow = os.path.normpath(top).count("/") < 2
        for root, subdirs, names in os.walk(top):
            if shallow:
                subdirs[:] = []
            subdirs[:] = [d for d in subdirs
                          if not os.path.islink(os.path.join(root, d))
                          and not _forbidden(os.path.join(root, d), cuda_home)]
            for n in names:
                p = os.path.join(root, n)
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                if stat.S_ISREG(st.st_mode):
                    seen[p] = (st.st_mtime_ns, st.st_size)
    return seen


def _alias_cuda_home(alias: str, real: str) -> None:
    if not alias or not os.path.isabs(alias) or _is_system_path(alias):
        return
    if os.path.islink(alias):
        if os.readlink(alias) == real:
            return
        os.unlink(alias)
    elif os.path.exists(alias):
        return
    os.makedirs(os.path.dirname(alias), exist_ok=True)
    os.symlink(real, alias)


class _SignalRefused(ProcessLookupError, PermissionError):
    """A guarded signal not sent; "gone" and "may not" handlers treat it as nothing signalled."""


def _signal_checked(fn, target, sig) -> None:
    """``fn(target, sig)`` only for an int above 1 that is not our
    group (killpg(1) is kill(-1))."""
    if not isinstance(target, int) or isinstance(target, bool) or target <= 1 \
            or (fn is os.killpg and target == os.getpgrp()):
        raise _SignalRefused(f"refused to signal {target!r}")
    fn(target, sig)


def _kill_group(pgid: int) -> None:
    import signal
    try:
        _signal_checked(os.killpg, pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


_SUBREAPER = []


def _become_subreaper() -> bool:
    """Linux: orphaned descendants reparent here, so _kill_descendants finds them."""
    if not _SUBREAPER:
        ok = False
        if sys.platform.startswith("linux"):
            import ctypes
            try:
                libc = ctypes.CDLL(None, use_errno=True)
                ok = libc.prctl(36, 1, 0, 0, 0) == 0      # PR_SET_CHILD_SUBREAPER
            except (OSError, AttributeError):
                ok = False
        _SUBREAPER.append(ok)
    return _SUBREAPER[0]


def _descendants() -> list:
    """Pids whose parent chain reaches this process (Linux /proc)."""
    me, parent = os.getpid(), {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    for n in names:
        if not n.isdigit():
            continue
        try:
            with open(f"/proc/{n}/stat", "rb") as f:
                parent[int(n)] = int(f.read().rsplit(b")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
    out = []
    for pid in parent:
        p, seen = pid, 0
        while p in parent and p != me and seen < 64:
            p, seen = parent[p], seen + 1
        if p == me and pid != me:
            out.append(pid)
    return out


def _kill_descendants() -> None:
    """Kill and reap every descendant, so nothing writes after the reply or holds its pipes."""
    import signal
    for _ in range(20):
        pids = _descendants()
        if not pids:
            break
        for pid in pids:
            try:
                _signal_checked(os.kill, pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(0.05)
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG) == (0, 0):
                break
        except ChildProcessError:
            break


def _prepare_request(req, cuda_bin, cuda_home, *, readonly=False):
    if req.get("protocol") != PROTOCOL:
        raise RequestError(f"protocol {req.get('protocol')!r}, this end speaks {PROTOCOL}")
    tool = req.get("tool")
    if readonly and (tool not in TOOLS or not is_readonly(tool, req.get("argv") or [])):
        argv = [str(a) for a in req.get("argv") or []]
        raise RequestError(f"{tool} {' '.join(argv[:3])} is not a read-only call")
    if tool not in TOOLS:
        raise RequestError(f"tool {tool!r} is not one of {', '.join(TOOLS)}")
    argv = [str(a) for a in req.get("argv") or []]
    cwd = req.get("cwd") or "/tmp"
    if not os.path.isabs(cwd) or _forbidden(cwd, cuda_home):
        raise RequestError(f"cwd {cwd!r} must be an absolute non-system path")
    env_extra = req.get("env") or {}
    if readonly:
        if any(k not in ENV_ALLOW for k in env_extra):
            raise RequestError("environment names not allowed")
    else:
        bad = sorted(k for k in env_extra if k not in ENV_ALLOW)
        if bad:
            raise RequestError(f"environment names not allowed: {', '.join(bad)}")
    exe = os.path.join(cuda_bin, tool)
    sha = tool_sha256(exe)
    want = req.get("expect_sha256")
    if want and want != sha:
        advice = ("run `python -m kernelbox.remote_cuda install` again" if readonly else
                  "the remote toolkit changed since `python -m kernelbox.remote_cuda "
                  "install`; run install again (its identity feeds the disasm caches)")
        raise RequestError(
            f"this end's {tool} is sha256 {sha[:12]}, the shim expects {want[:12]}: "
            + advice)

    if readonly:
        with _STAGE_LOCK:
            _alias_cuda_home(req.get("cuda_home_alias") or "", cuda_home)
    else:
        _alias_cuda_home(req.get("cuda_home_alias") or "", cuda_home)
    # A cwd at the alias would resolve into the toolkit, and the tool would write there.
    if _forbidden(os.path.realpath(cwd), cuda_home):
        raise RequestError(f"cwd {cwd!r} resolves into the toolkit or a system directory")
    return tool, argv, cwd, env_extra, exe, sha


def _run_tool(req, tool, argv, cwd, env_extra, exe, sha, *, timeout_s,
              isolated: bool) -> dict:
    """Capture one tool, stopping its writers first. Isolated containers own every descendant;
    concurrent read-only calls only their group."""
    env = dict(os.environ)
    env.update({k: str(v) for k, v in env_extra.items()})
    t0 = time.monotonic()
    subreaper = isolated and _become_subreaper()
    proc = subprocess.Popen([exe, *argv], cwd=cwd, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True)
    try:
        try:
            out, err = proc.communicate(req.get("stdin") or b"", timeout=timeout_s)
            rc = proc.returncode
        finally:
            _kill_group(proc.pid)
            if subreaper:
                _kill_descendants()
    except subprocess.TimeoutExpired:
        try:
            out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = b"", b""
        rc = 124
        message = (f"{tool} exceeded {req.get('timeout_s')} s and was killed" if isolated
                   else f"{tool} exceeded the timeout")
        err = (err or b"") + f"\nremote-cuda: {message}\n".encode()
    return {"protocol": PROTOCOL, "rc": rc, "stdout": out, "stderr": err,
            "files": [], "truncated": [], "tool_sha256": sha,
            "elapsed_s": round(time.monotonic() - t0, 3)}


def execute(req: dict, *, cuda_bin: str = "/usr/local/cuda/bin",
            cuda_home: str = "/usr/local/cuda") -> dict:
    tool, argv, cwd, env_extra, exe, sha = _prepare_request(req, cuda_bin, cuda_home)
    staged = []
    try:
        os.makedirs(cwd, exist_ok=True)
        for path, data, mode in req.get("files") or []:
            if not os.path.isabs(path) or _forbidden(path, cuda_home):
                raise RequestError(f"refusing to stage {path!r}")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            real = _resolved(path)
            if _forbidden(real, cuda_home):
                raise RequestError(f"refusing to stage {path!r} (resolves to {real!r})")
            if os.path.islink(real):
                os.unlink(real)
            fd = os.open(real, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
                         mode & 0o777)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.chmod(real, mode & 0o777)
            staged.append(real)
        watch = []
        for d in req.get("watch") or []:
            if os.path.isabs(d) and not _forbidden(d, cuda_home):
                os.makedirs(d, exist_ok=True)
                if not _forbidden(os.path.realpath(d), cuda_home):
                    watch.append(d)
        before = _snapshot(watch, cuda_home)

        reply = _run_tool(req, tool, argv, cwd, env_extra, exe, sha,
                          timeout_s=float(req.get("timeout_s") or 900), isolated=True)

        after = _snapshot(watch, cuda_home)
        files, truncated, total = [], [], 0
        for p in sorted(after):
            if before.get(p) == after[p]:
                continue
            size = after[p][1]
            if total + size > MAX_RETURN_BYTES:
                truncated.append(p)
                staged.append(_resolved(p))      # still cleaned up
                continue
            if _forbidden(p, cuda_home):
                continue
            fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as f:
                files.append([p, f.read(), os.fstat(f.fileno()).st_mode & 0o777])
            total += size
            staged.append(_resolved(p))
        reply.update(files=files, truncated=truncated)
        return reply
    finally:
        for p in staged:
            try:
                os.unlink(p)
            except OSError:
                pass


__all__ = ["execute", "RequestError", "ENV_ALLOW", "MAX_RETURN_BYTES"]


# Tools that write no files may share a warm container; options files can carry any
# flag, so they disqualify a call.
_WRITE_FLAGS = {
    "cuobjdump": ("-x", "--extract"),
    "ncu": ("-o", "--export", "--log-file", "--config-file"),
}


def is_readonly(tool: str, argv) -> bool:
    argv = [str(a) for a in argv]
    if any(a.startswith("@") or a.startswith(("-optf", "--options-file")) for a in argv):
        return False
    if tool in ("nvdisasm", "cu++filt"):
        return True
    if tool == "cuobjdump":
        return not any(a.startswith(_WRITE_FLAGS[tool]) for a in argv)
    if tool == "ncu":
        return any(a in ("--import", "-i") or a.startswith("--import=") for a in argv) \
            and not any(a.startswith(_WRITE_FLAGS[tool]) for a in argv)
    return False


import threading as _threading

_STAGE_LOCK = _threading.Condition()
_STAGED: dict = {}          # resolved path -> [sha256, users]
_WAITING: dict = {}         # ticket -> {path: sha256} of a call not yet staged
_TICKETS = __import__("itertools").count()


def _clash(a: dict, b: dict) -> bool:
    """Do two calls need different bytes (or absence) at one path?"""
    return any(r in b and b[r] != d for r, d in a.items())


# A path a call names but did not send must stay absent while it runs.
_ABSENT = "absent"


def _stage_shared(files, cuda_home: str, deadline: float, absent=()) -> list:
    """Write ``files``, sharing paths with concurrent calls staging the same bytes, and
    reserve ``absent`` paths; a clash waits. All paths are taken at once under the lock,
    or two calls could deadlock."""
    want = []
    for path, data, mode in files:
        if not os.path.isabs(path) or _forbidden(path, cuda_home):
            raise RequestError(f"refusing to stage {path!r}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        real = _resolved(path)
        if _forbidden(real, cuda_home):
            raise RequestError(f"refusing to stage {path!r} (resolves to {real!r})")
        want.append((real, hashlib.sha256(data).hexdigest(), data, mode))
    digests = {}
    for real, digest, _, _ in want:
        if digests.setdefault(real, digest) != digest:
            raise RequestError(f"two different files for {real!r} in one call")
    for real in absent:
        if real not in digests:
            digests[real] = _ABSENT
            want.append((real, _ABSENT, None, 0))
    taken = []
    with _STAGE_LOCK:
        # First come, first served, so matching calls cannot starve an earlier waiter.
        me = next(_TICKETS)
        _WAITING[me] = digests
        try:
            while (any(r in _STAGED and _STAGED[r][0] != d for r, d in digests.items())
                   or any(t < me and _clash(w, digests) for t, w in _WAITING.items())):
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RequestError("timed out waiting for a concurrent call that "
                                       "holds other bytes at the same path")
                _STAGE_LOCK.wait(timeout=min(left, 5))
        finally:
            del _WAITING[me]
            _STAGE_LOCK.notify_all()
        try:
            for real, digest, data, mode in want:
                if real in _STAGED:
                    _STAGED[real][1] += 1
                elif digest == _ABSENT:
                    _STAGED[real] = [_ABSENT, 1]
                else:
                    if os.path.islink(real):
                        os.unlink(real)
                    fd = os.open(real, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
                                 mode & 0o777)
                    try:
                        with os.fdopen(fd, "wb") as f:
                            f.write(data)
                    except BaseException:
                        os.unlink(real)          # never leave a partial input behind
                        raise
                    _STAGED[real] = [digest, 1]
                taken.append(real)
        except BaseException:
            for real in taken:
                _unstage_shared(real)
            raise
    return taken


def _named_paths(argv, cwd: str, cuda_home: str) -> set:
    """Every path an argument could name, resolved from ``cwd``, minus toolkit and system paths."""
    out = set()
    for a in argv:
        v = a.split("=", 1)[1] if a.startswith("-") and "=" in a else a
        if not v or v.startswith("-") or "\0" in v:
            continue
        p = _resolved(os.path.join(cwd, v))
        if not _forbidden(p, cuda_home):
            out.add(p)
    return out


def _unstage_shared(real: str) -> None:
    with _STAGE_LOCK:
        entry = _STAGED.get(real)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            del _STAGED[real]
            if entry[0] != _ABSENT:
                try:
                    os.unlink(real)
                except OSError:
                    pass
            _STAGE_LOCK.notify_all()


def execute_readonly(req: dict, *, cuda_bin: str = "/usr/local/cuda/bin",
                     cuda_home: str = "/usr/local/cuda") -> dict:
    """``execute`` for a read-only tool: nothing watched, inputs shared,
    only this call's group killed."""
    tool, argv, cwd, env_extra, exe, sha = _prepare_request(
        req, cuda_bin, cuda_home, readonly=True)
    staged = []
    timeout_s = float(req.get("timeout_s") or 900)
    try:
        os.makedirs(cwd, exist_ok=True)
        files = req.get("files") or []
        sent = {_resolved(p) for p, _, _ in files if os.path.isabs(p)}
        deadline = time.monotonic() + timeout_s      # staging and the run share it
        staged = _stage_shared(files, cuda_home, deadline,
                               absent=sorted(_named_paths(argv, cwd, cuda_home) - sent))
        return _run_tool(req, tool, argv, cwd, env_extra, exe, sha,
                         timeout_s=max(1.0, deadline - time.monotonic()), isolated=False)
    finally:
        for real in staged:
            _unstage_shared(real)
