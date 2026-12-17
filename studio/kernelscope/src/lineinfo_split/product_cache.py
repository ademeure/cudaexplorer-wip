"""Ownership of source-derived products made by a serve operation, separate from GPU policy."""
from __future__ import annotations

import contextlib
import contextvars
import functools
from dataclasses import dataclass, field
import os
import stat

from rsi_core import serve_mode


@dataclass(frozen=True)
class Owner:
    data_dir: str
    directory: str | None
    pid: int = field(default_factory=os.getpid)


_OWNER = contextvars.ContextVar("pipeline_product_owner", default=None)
# The name of a kernel's derivative directory, beside its source. It holds no header a source
# includes and every operation adds to it, so the include-names fingerprints of the parse caches
# leave a directory of this name out (clang_setup, depscache, entries).
DIRNAME = ".products"
# The build memo's dependency records beside the source (serve/buildmemo.py), which a new source adds
# to; here rather than there so the parser reads the name without importing the serve (clang_setup).
DEPS_DIR = "build_memo_deps"
# The directory beside the kernels, never inside one, where a serve keeps the memos it reads back as
# pickles (ktime's attempt memo and pristine cache), one directory per kernel, each mode 0700. A
# kernel's tools may write the kernel's own directory (toolbox.py), its .products included, so these
# stay out of it. A kernel's delete removes its directory here too (serve/kernel_delete.py).
SERVE_MEMOS = ".serve-memos"


def owner_directory(workdir: str, kernel: str | None):
    """The kernel's derivative root when neither it nor its parent is aliased."""
    directory = None
    if kernel and os.path.basename(kernel) == kernel and kernel not in (".", ".."):
        candidate = os.path.join(os.path.realpath(workdir), kernel, DIRNAME)
        if (os.path.realpath(candidate) == candidate
                and not os.path.islink(os.path.dirname(candidate)) and not os.path.islink(candidate)):
            directory = candidate
    return directory


@contextlib.contextmanager
def scope(data_dir: str, workdir: str, kernel: str | None):
    directory = owner_directory(workdir, kernel)
    token = _OWNER.set(Owner(os.path.realpath(data_dir), directory))
    try:
        with serve_mode.local_memo_scope(directory):
            yield
    finally:
        _OWNER.reset(token)


def current():
    owner = _OWNER.get()
    local = serve_mode.local_memo_owner()
    invalid = owner is not None and (owner.pid != os.getpid()
              or (local is not None and local[0] != owner.directory))
    return Owner(owner.data_dir, None) if invalid else owner


class MemoDirRefused(OSError):
    """The serve's memo directory beside the kernels cannot be made, or a link or a file stands in its place,
    so the memo that asked for it is off for this operation (ktime/memo.py:attempt,
    ktime/pristine_cache.py:cache_dir)."""


def pickle_memo_dir(name: str) -> str | None:
    """Where the current serve owner keeps the pickled memo ``name``. For a kernel's .products it is
    ``<workdir>/.serve-memos/<kernel>/<name>``, whose two directories are made mode 0700 and refused
    when a link or a file stands in their place (``name`` itself is its memo's to make), and whatever
    the kernel's tools left at ``.products/<name>`` is never looked at. For a scope with no sole owner,
    or a request that keeps nothing, it is ``<name>`` in the session's directory (a temporary one), and
    for an owner that is not a kernel's .products it is ``<owner>/<name>`` (serve_mode.session_memo_dir
    for both). Outside a serve owner's scope it is None. Raises OSError once the scope has ended, as
    session_memo_dir does, and MemoDirRefused when its directories cannot be made or a link or a file
    stands in their place. The message names the place relative to the work directory, never by its
    absolute path."""
    if serve_mode.session_memo_dir() is None:
        return None
    local = serve_mode.local_memo_owner()
    owner = local[0] if local else None
    if serve_mode.keep_nothing() or owner is None or os.path.basename(owner) != DIRNAME:
        return serve_mode.session_memo_dir(name)
    kernel = os.path.dirname(owner)
    workdir = path = os.path.dirname(kernel)
    try:
        for part in (SERVE_MEMOS, os.path.basename(kernel)):
            path = os.path.join(path, part)
            with contextlib.suppress(FileExistsError):
                os.mkdir(path, 0o700)
            st = os.lstat(path)
            if not stat.S_ISDIR(st.st_mode):
                raise MemoDirRefused(f"{os.path.relpath(path, workdir)} is not a directory: a link or a file "
                                     "stands in its place")
            if stat.S_IMODE(st.st_mode) != 0o700:
                os.chmod(path, 0o700)
    except MemoDirRefused:
        raise
    except OSError as exc:
        raise MemoDirRefused(f"{os.path.relpath(path, workdir)} could not be made ({type(exc).__name__})") from exc
    return os.path.join(path, name)


def memory_key(key):
    owner = current()
    if owner is None:
        return key
    if owner.directory is None:
        return None
    return ("workspace", owner.data_dir, owner.directory, key)


def memory_memo(name, shared):
    """Ordinary process-local memos stay warm; an op that keeps nothing keeps its fills in its own batch."""
    return serve_mode.memo(name, shared) if serve_mode.keep_nothing() else shared


def carry(fn):
    fn = serve_mode.carry_local_memos(fn)
    from rsi_core import mcp
    fn = mcp.carry_calls(fn)
    owner = current()
    if owner is None:
        return fn

    @functools.wraps(fn)
    def run(*args, **kwargs):
        token = _OWNER.set(Owner(owner.data_dir, owner.directory))
        try:
            return fn(*args, **kwargs)
        finally:
            _OWNER.reset(token)
    return run
