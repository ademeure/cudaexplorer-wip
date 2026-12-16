"""The stable directory nvcc compiles an inline-SASS source from. nvcc writes the source's directory into the
cubin's DWARF, so a fresh temp dir per build gave one source two sha256s and every sha-keyed cache missed."""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import tempfile
import time
from typing import Dict, List, Optional

from rsi_core import io as _rio
from rsi_core import private_tmp as _private_tmp

from .errors import InlineSassError


# <src_root()>/<key>/<name>, default $TMPDIR/inline_sass_src-<uid> (no user name in a shared cubin)
SRC_ROOT_ENV = "INLINE_SASS_SRC_ROOT"
SRC_MAX_AGE_S = 86400.0  # a source dir untouched this long is pruned, at most hourly per process
_SRC_PRUNE_EVERY_S = 3600.0
_src_pruned_at: Dict[str, float] = {}


def src_root() -> str:
    from rsi_core import serve_mode
    if serve_mode.owned_memos():
        return serve_mode.session_memo_dir("inline-sass-source")
    root = os.environ.get("INLINE_SASS_SRC_ROOT", "").strip()   # SRC_ROOT_ENV
    if not root:
        root = os.path.join(tempfile.gettempdir(), f"inline_sass_src-{os.getuid()}")
    return os.path.abspath(root)


def _own_root(root: str) -> None:
    """Make ``root`` (0700) or check the one there is this user's real dir. Refuse a parent that lets other
    users rename it (writable without the sticky bit): nvcc reads the source by path. A loose mode is set
    back to 0700, unless other users could have written into it (rsi_core.private_tmp)."""
    import stat as _stat
    os.makedirs(root, mode=0o700, exist_ok=True)
    st = os.lstat(root)
    if not _stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise OSError(f"{root} is not a directory of this user's")
    up = os.stat(os.path.dirname(root))
    if up.st_mode & 0o022 and not up.st_mode & _stat.S_ISVTX and up.st_uid != os.getuid():
        raise OSError(f"{os.path.dirname(root)} lets other users rename {root}: "
                      "not sticky, and writable by them")
    if st.st_mode & 0o022 or st.st_mode & 0o700 != 0o700:
        _private_tmp.refuse_if_others_wrote(root)
        _set_0700(root)


def _set_0700(d: str) -> None:
    """Set ``d``'s mode to 0700. On a sandboxed serve the root sits in an op's temp dir, where a tool may
    remove it and make it again with ``mkdir -m 0500`` (the launcher stops a chmod, not a mkdir's mode), and
    a root or source dir this user cannot write would refuse every later build of the kernel.
    Through a descriptor of ``d`` itself where Linux has one, so a link a tool puts in its place
    is never followed."""
    o_path = getattr(os, "O_PATH", 0)
    if not o_path or not os.path.isdir("/proc/self/fd"):
        os.chmod(d, 0o700)
        return
    fd = os.open(d, o_path | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.chmod(f"/proc/self/fd/{fd}", 0o700)
    finally:
        os.close(fd)


def _prune_sources(root: str, now: float) -> None:
    """Remove source dirs untouched for SRC_MAX_AGE_S, each only under a non-blocking exclusive lock;
    never raises."""
    import fcntl
    if now - _src_pruned_at.get(root, 0.0) < _SRC_PRUNE_EVERY_S:
        return
    _src_pruned_at[root] = now
    try:
        entries = list(os.scandir(root))
    except OSError:
        return
    for e in entries:
        try:
            if (not e.is_dir(follow_symlinks=False)
                    or now - e.stat(follow_symlinks=False).st_mtime < SRC_MAX_AGE_S):
                continue
            fd = os.open(e.path, os.O_RDONLY | os.O_DIRECTORY)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # under the lock: still old, and the path still names this dir (another pruner may have raced a build)
            if (now - os.fstat(fd).st_mtime >= SRC_MAX_AGE_S
                    and os.path.samestat(os.fstat(fd), os.stat(e.path, follow_symlinks=False))):
                shutil.rmtree(e.path, ignore_errors=True)
        except OSError:                          # a build holds it, or it is gone: it stays
            pass
        finally:
            os.close(fd)


def _quote_dir(workdir: str) -> List[str]:
    """``-iquote workdir`` for nvcc, as if the marked source were compiled from there; [] for a path outside
    ``[A-Za-z0-9_./+-]``: nvcc passes -Xcompiler values to a shell unquoted and splits them at commas."""
    path = os.path.abspath(workdir)
    if not re.fullmatch(r"[A-Za-z0-9_./+-]+", path):
        return []
    return ["-Xcompiler", "-iquote", "-Xcompiler", path]


class stable_source:
    """``with stable_source(name, text) as path:`` the file nvcc compiles, ``<src_root()>/<key>/<name>``
    keyed by name and text. A fresh temp dir per build put a fresh path in the DWARF, so two builds of one
    source had two sha256s and every sha-keyed cache missed. Concurrent builds share the dir under a shared
    lock and write by atomic rename; the prune takes an exclusive lock."""

    def __init__(self, name: str, text: bytes):
        self.name = name if name not in ("", ".", "..") else "marked.cu"
        self.text = bytes(text)
        self.fd: Optional[int] = None

    def __enter__(self) -> str:
        import fcntl
        root = src_root()
        key = hashlib.sha256(self.name.encode("utf-8") + b"\0" + self.text).hexdigest()[:24]
        d = os.path.join(root, key)
        _own_root(root)
        _prune_sources(root, time.time())
        for _attempt in range(8):
            os.makedirs(d, mode=0o700, exist_ok=True)
            try:
                fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except FileNotFoundError:            # pruned since the makedirs
                continue
            except PermissionError:              # made without this user's read (_set_0700)
                with contextlib.suppress(FileNotFoundError):
                    _set_0700(d)
                continue
            try:
                st = os.fstat(fd)
                if st.st_uid != os.getuid():
                    raise OSError(f"{d} is not a directory of this user's")
                if st.st_mode & 0o022 or st.st_mode & 0o700 != 0o700:
                    os.fchmod(fd, 0o700)
                fcntl.flock(fd, fcntl.LOCK_SH)
                if not os.path.samestat(os.fstat(fd), os.stat(d)):
                    raise FileNotFoundError(d)  # pruned before the lock: a new dir
                # 0600 as before, unflushed (a build input rebuilt from the text); the rename
                # also refreshes the dir's mtime, so the prune spares it
                _rio.atomic_write_bytes(os.path.join(d, self.name), self.text, fsync=False,
                                        create_mode=0o600)
            except FileNotFoundError:
                os.close(fd)
                continue
            except BaseException:
                os.close(fd)
                raise
            self.fd = fd
            return os.path.join(d, self.name)
        raise InlineSassError("compile", f"the source dir {d} kept vanishing "
                              "(something prunes it as it is made)")

    def __exit__(self, *exc) -> None:
        if self.fd is not None:
            os.close(self.fd)                    # the shared lock goes with it
            self.fd = None
