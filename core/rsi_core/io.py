"""sha256, atomic writes and file locks, every output format an explicit argument; JSON defaults
match json.dump."""
from __future__ import annotations

import errno
import functools
import hashlib
import io as _stdio
import json
import os
import re
import stat
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, BinaryIO, Callable, ContextManager, Optional, Tuple, Type, Union

from . import forksafe

__all__ = ["sha256_file", "sha256_bytes", "sha256_stream", "is_sha256", "read_json",
           "read_json_object", "atomic_open", "atomic_path", "atomic_write_bytes",
           "atomic_write_text", "atomic_write_json", "atomic_publish_json", "json_bytes",
           "stage_files", "staging_path", "put_in_place", "start_writeback", "sync_dir",
           "note_rename", "dir_syncs",
           "is_temp_name", "temp_target", "sweep_temps", "locked", "LockRefused",
           "watching", "watchers", "unwatched", "note_written"]

PathLike = Union[str, "os.PathLike[str]"]
_CHUNK = 1 << 20


def sha256_bytes(data: bytes) -> str:
    """Hex sha256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: PathLike, *, chunk: int = _CHUNK) -> str:
    """Hex sha256 of the file's bytes, read in ``chunk``-sized pieces."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_stream(stream: BinaryIO, *, chunk: int = _CHUNK) -> Tuple[str, int]:
    """(hex sha256, byte count) of what ``stream`` yields until EOF."""
    h = hashlib.sha256()
    total = 0
    for block in iter(lambda: stream.read(chunk), b""):
        h.update(block)
        total += len(block)
    return h.hexdigest(), total


_HEX64 = re.compile(r"[0-9a-f]{64}")


def is_sha256(value: object) -> bool:
    """True for a lowercase 64-digit hex string (a sha256 as manifests spell it)."""
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def read_json(path: PathLike, *, encoding: str = "utf-8") -> Any:
    """The parsed JSON document at ``path``."""
    with open(path, encoding=encoding) as f:
        return json.load(f)


def read_json_object(path: PathLike, *, max_bytes: int, label: str = "JSON document",
                     error: Type[Exception] = ValueError) -> dict:
    """The JSON object at path: a regular non-symlink file, at most max_bytes, UTF-8. Refusals
    raise ``error``."""
    if max_bytes < 0:
        raise error(f"{label} max_bytes must be non-negative: {max_bytes}")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow:                   # no O_NOFOLLOW (Windows), so refuse a symlink by its name first
        try:
            st = os.lstat(path)
        except OSError as exc:
            raise error(f"cannot stat {path}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise error(f"not a regular non-symlink file: {path}")
    flags = os.O_RDONLY | nofollow | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise error(f"not a regular non-symlink file: {path}") from exc
        raise error(f"cannot open {path}: {exc}") from exc
    f = None
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise error(f"cannot stat {path}: {exc}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise error(f"not a regular non-symlink file: {path}")
        if st.st_size > max_bytes:
            raise error(f"{label} exceeds {max_bytes:,} bytes: {path}")
        f = os.fdopen(fd, "rb")
        fd = -1
        # Read bounded chunks incrementally so a large max_bytes cap never allocates max_bytes on a small file.
        chunks = []
        total = 0
        while True:
            chunk = f.read(min(65536, (max_bytes + 1) - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise error(f"{label} exceeds {max_bytes:,} bytes: {path}")
        raw = b"".join(chunks).decode("utf-8")
        parsed = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise error(f"invalid {label} {path}: {exc}") from exc
    finally:
        if f is not None:
            f.close()
        elif fd >= 0:
            os.close(fd)
    if not isinstance(parsed, dict):
        raise error(f"{label} is not an object: {path}")
    return parsed


# Atomic writes. Every module that publishes a whole file goes through this family, and
# scripts/atomic_writer_lint.py refuses a module that pairs its own temp file with a rename.
#
#   atomic_open          a file object; on a clean exit the file appears whole at its path
#   atomic_path          a temp path, for a tool that writes by name (a compiler, sqlite, numpy)
#   atomic_write_bytes   bytes in memory, in one call (and _text, _json)
#   stage_files          several files flushed with one journal commit, renamed later
#   put_in_place         the rename of one staged file
#   sync_dir             a directory's entries made durable now
#   note_rename          the same, or at the end of an enclosing dir_syncs block
#   sweep_temps          the temp files a killed writer left behind
#
# A reader sees the old file or the new one, never a mix: the bytes go to a temp file in the same
# directory (O_CREAT|O_EXCL|O_NOFOLLOW, so a planted symlink is refused rather than followed),
# are flushed with fsync, and os.replace renames the temp over the target, which replaces a
# symlink there rather than following it. ``fsync_dir`` also makes the rename itself durable.

# bytes of the target's name kept in a temp name: "." + 200 + "." + 12 hex + ".tmp" + a 32-byte
# suffix is 250, under NAME_MAX (255), and a name up to 200 bytes is kept whole, so a reader that
# parses its own names (a returns holder's tag, say) can still read them in its temps
_NAME_KEEP = 200
_TEMP_RE = re.compile(r"\.(.*)\.[0-9a-f]{12}\.tmp(?:\.[^/]*)?", re.S)
_BATCH = forksafe.fresh(threading.local())   # a child forked inside a block never reaches its end


_SUFFIX_MAX = 32     # bytes, so the whole temp name stays under NAME_MAX


def _cut(base: str) -> str:
    """``base`` cut to _NAME_KEEP bytes on whole characters, so the name stays UTF-8."""
    stem = base[:_NAME_KEEP]
    while len(os.fsencode(stem)) > _NAME_KEEP:
        stem = stem[:-1]
    return stem


def _temp_name(base: str, suffix: str = "") -> str:
    return f".{_cut(base)}.{os.urandom(6).hex()}.tmp{suffix}"


def is_temp_name(name: str) -> bool:
    """True for a name this family gives its temp files (``.<target>.<12 hex>.tmp[suffix]``)."""
    return temp_target(name) is not None


def temp_target(name: str) -> Optional[str]:
    """The target name kept in one of this family's temp names, or None for any other name. A target
    name longer than 200 bytes comes back as its first 200 bytes (``_NAME_KEEP``), as the temp holds
    no more of it."""
    m = _TEMP_RE.fullmatch(name)
    return m.group(1) if m is not None else None


def sync_dir(path: PathLike) -> None:
    """fsync the directory ``path`` now, so the renames and creations already made in it last.
    Every directory sync of this family goes through this name, so a test can count them."""
    fd = os.open(os.fspath(path),
                 os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


#: the callbacks that hear of each whole file this context puts in place (:func:`watching`)
_WATCHERS: "ContextVar[tuple]" = ContextVar("rsi_core_io_watchers", default=())


@contextmanager
def watching(*callbacks: Callable[[str], None]):
    """Call each ``callback(absolute path)`` once a whole file this context writes is in place
    (every writer here: :func:`atomic_open`, :func:`atomic_path`, the ``atomic_write_*`` and
    :func:`put_in_place`), in this thread and in what carries its context
    (:func:`watchers`). A callback that raises is ignored, so it never fails the write."""
    token = _WATCHERS.set(_WATCHERS.get() + tuple(callbacks))
    try:
        yield
    finally:
        _WATCHERS.reset(token)


def watchers() -> tuple:
    """This context's :func:`watching` callbacks, for a helper thread to watch with."""
    return _WATCHERS.get()


@contextmanager
def unwatched():
    """No :func:`watching` callback hears of a file written in the block (a housekeeping write)."""
    token = _WATCHERS.set(())
    try:
        yield
    finally:
        _WATCHERS.reset(token)


def note_written(path: PathLike) -> None:
    """Tell this context's :func:`watching` callbacks of a whole file put in place by other means
    (a child process, a library's own writer)."""
    _written(os.fspath(path))


def _written(path: str, dir_fd: Optional[int] = None) -> None:
    callbacks = _WATCHERS.get()
    if not callbacks:
        return
    try:
        if dir_fd is not None and not os.path.isabs(path):
            path = os.path.join(os.readlink(f"/proc/self/fd/{dir_fd}"), path)
        path = os.path.abspath(path)
    except OSError:
        return
    for callback in callbacks:
        try:
            callback(path)
        except Exception:                    # noqa: BLE001 — a watcher never fails the write
            pass


def note_rename(path: PathLike) -> None:
    """Make durable the rename that put an already flushed file at ``path``: only its directory
    entry is left to sync, now, or inside :func:`dir_syncs` at that block's end."""
    parent = os.path.dirname(os.path.abspath(os.fspath(path)))
    pending = getattr(_BATCH, "dirs", None)
    if pending is not None:
        if parent not in pending:
            pending.append(parent)
    else:
        sync_dir(parent)


@contextmanager
def dir_syncs(*dirs: PathLike, timer: Optional[Callable[[], ContextManager]] = None):
    """Sync the directories of the renames made in this block (note_rename, ``fsync_dir=True``)
    once each, at its end, in this thread, inside ``timer()`` when one is given. A block that
    renames into more than one directory tree names them in ``dirs``, so it can be checked that
    they share a filesystem; with none or one, the caller vouches that its renames do.

    Each fsync waits for a journal commit, and under other writers' traffic one commit can take
    hundreds of ms. An ext4 or XFS filesystem has one journal, so the first directory sync at the
    end commits every rename the block made there, in the order they were made, and each later
    one waits only for a device cache flush. Across filesystems a deferred sync would lose that
    order (a crash could keep a later rename on one and lose an earlier one on the other), so
    when the directories are on more than one filesystem, nothing is deferred and each rename
    syncs its directory at once. (On btrfs each sync waits for its own log commit even within
    one filesystem.) Blocks do not nest, since an inner one could not keep that rule for the
    outer one's renames. The syncs run even when the block raises, since its renames happened;
    the block's own error wins."""
    if getattr(_BATCH, "dirs", None) is not None:
        raise RuntimeError("rsi_core.io.dir_syncs blocks do not nest")
    if len(dirs) > 1 and len({os.stat(d).st_dev for d in dirs}) > 1:
        yield
        return
    _BATCH.dirs = pending = []
    done = False
    try:
        yield
        done = True
    finally:
        _BATCH.dirs = None
        first = None
        with timer() if timer is not None and pending else nullcontext():
            for parent in pending:      # each one, even after another failed
                try:
                    sync_dir(parent)
                except OSError as e:
                    first = first or e
        if first is not None and done:
            raise first


def _at(dir_fd: Optional[int], *names: str) -> dict:
    """The dir_fd keywords of an os call, none when there is no directory descriptor."""
    return {} if dir_fd is None else {n: dir_fd for n in names}


def _keep_mode(path: str, keep_mode: Optional[int], dir_fd: Optional[int]) -> Optional[int]:
    """The permission bits of the regular file at path, else keep_mode."""
    try:
        st = os.stat(path, follow_symlinks=False, **_at(dir_fd, "dir_fd"))
    except FileNotFoundError:
        return keep_mode
    return st.st_mode & 0o777 if stat.S_ISREG(st.st_mode) else keep_mode    # never setuid


def _create_temp(d: str, base: str, *, create_mode: int, mkdir: bool, suffix: str,
                 dir_fd: Optional[int]) -> Tuple[int, str]:
    """(descriptor, path) of a new temp file in d, made with O_EXCL and O_NOFOLLOW."""
    # O_EXCL with 0o666 lets the kernel apply the umask: reading the umask
    # with os.umask() would briefly clear it for every thread in the process
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0))
    for _ in range(100):
        name = _temp_name(base, suffix)
        tmp = os.path.join(d, name) if d else name
        try:
            return os.open(tmp, flags, create_mode, **_at(dir_fd, "dir_fd")), tmp
        except FileExistsError:
            continue
        except FileNotFoundError:
            if not mkdir or dir_fd is not None:
                raise
            os.makedirs(d, exist_ok=True)   # first write here, or a sweep removed the empty dir
    raise FileExistsError(f"no free temp name in {d} for {base}")


def _unlink_quietly(path: str, dir_fd: Optional[int]) -> None:
    try:
        os.unlink(path, **_at(dir_fd, "dir_fd"))
    except OSError:
        pass


def _publish(tmp: str, path: str, *, overwrite: bool, fsync_dir: bool,
             dir_fd: Optional[int]) -> None:
    """Rename tmp over path (or link it to a path that must not exist yet), then sync the
    directory when asked."""
    if overwrite:
        os.replace(tmp, path, **_at(dir_fd, "src_dir_fd", "dst_dir_fd"))
    else:
        try:
            os.link(tmp, path, follow_symlinks=False, **_at(dir_fd, "src_dir_fd", "dst_dir_fd"))
        finally:
            _unlink_quietly(tmp, dir_fd)
    if fsync_dir:
        if dir_fd is not None:
            os.fsync(dir_fd)
        else:
            note_rename(path)
    _written(path, dir_fd)


def _is_family_name(name: str) -> bool:
    return is_temp_name(name) or _is_staging_name(name)


def _is_staging_name(name: str) -> bool:
    return name.startswith(".") and name.endswith((".staged.tmp", ".staged-h.tmp"))


class _Target:
    """Where an atomic write lands and the options it was given, resolved once."""

    def __init__(self, path, *, mode, keep_mode, create_mode, mkdir, tmp_dir, dir_fd):
        self.path = os.fspath(path)
        if _is_family_name(os.path.basename(self.path)):
            # sweep_temps removes such names, so a file published under one would not last
            raise ValueError(f"{self.path} is named like an atomic writer's temp file")
        self.dir = os.path.dirname(self.path) or "."
        if dir_fd is not None:
            if os.sep in self.path or tmp_dir is not None or mkdir:
                raise ValueError("dir_fd takes a plain name in that directory, "
                                 "without tmp_dir or mkdir")
            self.dir = ""
        self.tmp_dir = os.fspath(tmp_dir) if tmp_dir is not None else self.dir
        # mkdir costs nothing while the directory exists: the temp's create makes it on ENOENT
        if mkdir and tmp_dir is not None:
            os.makedirs(self.dir, exist_ok=True)
        self.mode = mode
        if mode is None and keep_mode is not None:
            self.mode = _keep_mode(self.path, keep_mode, dir_fd)
        # the temp is born with the final bits plus the owner's read and write (a tool that reopens
        # it by name must write it, even for a 0444 file), so a secret is never readable by anyone
        # else in its temp; fchmod sets the exact bits before the rename
        self.create_mode = create_mode if self.mode is None else ((self.mode & 0o777) | 0o600)


@contextmanager
def atomic_open(path: PathLike, *, text: bool = False, encoding: str = "utf-8",
                newline: Optional[str] = None, mode: Optional[int] = None,
                keep_mode: Optional[int] = None, create_mode: int = 0o666, fsync: bool = True,
                fsync_dir: bool = False, mkdir: bool = False, overwrite: bool = True,
                tmp_dir: Optional[PathLike] = None, dir_fd: Optional[int] = None,
                before_replace: Optional[Callable[[], None]] = None):
    """Yield a file open for writing; when the block ends without an error, the file is renamed
    over ``path`` whole, and when it raises, the temp file is removed and ``path`` is untouched.

    ``text`` opens it in text mode with ``encoding`` and ``newline``. ``mode`` sets the
    permission bits exactly; ``keep_mode`` keeps the rwx bits of the regular file being replaced
    (never setuid, setgid or sticky), and gives them when there is none; otherwise ``create_mode`` minus the umask. ``fsync`` flushes
    the bytes before the rename, so a crash leaves the old file or the new one whole; turn it off
    only for a file that can be rebuilt. ``fsync_dir`` makes the rename itself durable, at once or
    at the end of an enclosing :func:`dir_syncs` block (inside a block, write only to the
    filesystem the block names, since a deferred sync elsewhere loses its rename order). ``mkdir``
    makes the directory.
    ``overwrite=False`` links the file into place instead and raises FileExistsError when
    ``path`` exists, so an existing file is never replaced. ``tmp_dir`` puts the temp file in
    another directory of the same filesystem (one whose listing readers skip). ``dir_fd`` reads
    ``path`` as a plain name in that open directory, which ``fsync_dir`` then syncs at once.
    ``before_replace`` runs after the flush and just before the rename; when it raises, nothing
    is published (a deadline that a slow fsync overran, say)."""
    t = _Target(path, mode=mode, keep_mode=keep_mode, create_mode=create_mode, mkdir=mkdir,
                tmp_dir=tmp_dir, dir_fd=dir_fd)
    fd, tmp = _create_temp(t.tmp_dir, os.path.basename(t.path), create_mode=t.create_mode,
                           mkdir=mkdir, suffix="", dir_fd=dir_fd)
    try:
        f = os.fdopen(fd, "wb")
    except BaseException:
        os.close(fd)
        _unlink_quietly(tmp, dir_fd)
        raise
    if text:
        try:
            f = _stdio.TextIOWrapper(f, encoding=encoding, newline=newline)
        except BaseException:
            f.close()               # closes the descriptor, once
            _unlink_quietly(tmp, dir_fd)
            raise
    try:
        with f:
            yield f
            f.flush()
            if t.mode is not None:
                os.fchmod(f.fileno(), t.mode)
            if fsync:
                os.fsync(f.fileno())
        if before_replace is not None:
            before_replace()
        _publish(tmp, t.path, overwrite=overwrite, fsync_dir=fsync_dir, dir_fd=dir_fd)
    except BaseException:
        _unlink_quietly(tmp, dir_fd)
        raise


@contextmanager
def atomic_path(path: PathLike, *, suffix: str = "", mode: Optional[int] = None,
                keep_mode: Optional[int] = None, create_mode: int = 0o666, fsync: bool = True,
                fsync_dir: bool = False, mkdir: bool = False, overwrite: bool = True,
                tmp_dir: Optional[PathLike] = None, allow_empty: bool = False,
                before_replace: Optional[Callable[[], None]] = None):
    """Yield the path of a new empty temp file beside ``path``, for a tool that writes a file by
    name; when the block ends without an error, the regular file at that temp path is flushed and
    renamed over ``path``, with the options of :func:`atomic_open`. ``suffix`` (``.npz``, say)
    ends the temp name, for a tool that reads the output's kind from its extension. A temp path
    that is no longer a regular file (the tool left a symlink or a directory there) is refused,
    and so is an empty one unless ``allow_empty``, because a tool that wrote somewhere else
    (numpy adds ``.npy`` to a name without it) would otherwise publish nothing over the old file."""
    if suffix and (not suffix.startswith(".") or "/" in suffix
                   or len(os.fsencode(suffix)) > _SUFFIX_MAX):
        raise ValueError(f"suffix must start with '.', name no directory and be at most "
                         f"{_SUFFIX_MAX} bytes: {suffix!r}")
    if suffix.endswith((".staged.tmp", ".staged-h.tmp")):
        # such a temp would look like stage_files' fixed names, which no sweep removes
        raise ValueError(f"suffix must not end like a staging name: {suffix!r}")
    t = _Target(path, mode=mode, keep_mode=keep_mode, create_mode=create_mode, mkdir=mkdir,
                tmp_dir=tmp_dir, dir_fd=None)
    fd, tmp = _create_temp(t.tmp_dir, os.path.basename(t.path), create_mode=t.create_mode,
                           mkdir=mkdir, suffix=suffix, dir_fd=None)
    os.close(fd)
    try:
        yield tmp
        fd = os.open(tmp, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_CLOEXEC", 0))     # O_NONBLOCK: a FIFO there cannot hang us
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(f"{tmp} is not a regular file; refused")
            if st.st_size == 0 and not allow_empty:
                raise OSError(f"{tmp} is empty, so the tool wrote nothing there; refused")
            if t.mode is not None:
                os.fchmod(fd, t.mode)
            if fsync:
                os.fsync(fd)
        finally:
            os.close(fd)
        if before_replace is not None:
            before_replace()
        _publish(tmp, t.path, overwrite=overwrite, fsync_dir=fsync_dir, dir_fd=None)
    except BaseException:
        _unlink_quietly(tmp, None)
        raise


def atomic_write_bytes(path: PathLike, data: bytes, *, mode: Optional[int] = None,
                       fsync: bool = True, create_mode: int = 0o666,
                       keep_mode: Optional[int] = None, mkdir: bool = False,
                       fsync_dir: bool = False, overwrite: bool = True,
                       tmp_dir: Optional[PathLike] = None, dir_fd: Optional[int] = None,
                       before_replace: Optional[Callable[[], None]] = None) -> None:
    """Write data so a reader sees the old file or the new one, with the options of
    :func:`atomic_open`."""
    with atomic_open(path, mode=mode, keep_mode=keep_mode, create_mode=create_mode, fsync=fsync,
                     fsync_dir=fsync_dir, mkdir=mkdir, overwrite=overwrite, tmp_dir=tmp_dir,
                     dir_fd=dir_fd, before_replace=before_replace) as f:
        f.write(data)


def staging_path(path: PathLike) -> str:
    """The one name :func:`stage_files` stages ``path`` under, so a delete can name it too:
    ``.<name>.staged.tmp``. A name longer than _NAME_KEEP keeps its first bytes plus a hash of the
    whole name, under a suffix of its own (``.staged-h.tmp``) that no short name's staging name
    ends in, so it stays under NAME_MAX and two targets never share one staging name."""
    path = os.fspath(path)
    base = os.path.basename(path)
    raw = os.fsencode(base)
    if len(raw) > _NAME_KEEP:
        name = f".{_cut(base)}.{hashlib.sha256(raw).hexdigest()[:16]}.staged-h.tmp"
    else:
        name = f".{base}.staged.tmp"
    return os.path.join(os.path.dirname(path), name)


@functools.lru_cache(maxsize=None)
def _writeback_call():
    """libc's sync_file_range(fd, 0, 0, SYNC_FILE_RANGE_WRITE), which starts a file's writeback
    without waiting, or None where there is none."""
    try:
        import ctypes
        call = ctypes.CDLL(None, use_errno=True).sync_file_range
    except (OSError, AttributeError):
        return None
    call.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_uint]
    return lambda fd: call(fd, 0, 0, 2)


def start_writeback(fd: int) -> None:
    """Start writing the file's dirty pages back without waiting for them, where the platform
    can (stage_files does it for every file after the first, so one fsync commits them all)."""
    call = _writeback_call()
    if call is not None:
        call(fd)


def stage_files(staged: dict, writes: dict, *, mode: int = 0o644) -> None:
    """Write each of ``writes`` (final path -> bytes) to the staging file ``.<name>.staged.tmp``
    beside its path, permission bits ``mode``, then flush them all with one journal commit instead
    of one each, and no thread. The caller must hold a lock that covers every path, and renames
    each into place with :func:`put_in_place`.

    Under that lock a staging file that already exists is one a killed earlier call left (Python
    never unwound to remove it), so it is removed first: a kill leaves at most one staging file per
    path, and the next call clears it. Nothing else uses these names. The file is created with
    O_EXCL and O_NOFOLLOW, so a symlink planted in between is refused, not followed.

    Each staging file is recorded in ``staged`` (final path -> staging path) from its creation on,
    so the caller's cleanup removes it however this ends. The writeback of every file after the
    first starts before any flush, so its blocks are allocated in the journal's running
    transaction: the first fsync allocates its own and commits them all, and the rest find their
    data written and their transaction committed. (On a build box's ext4 the second of two 96 KB
    fsyncs took 0.001 ms with the hint and 0.04 ms without it, which is a commit of its own, and
    under other writers' traffic a commit can take hundreds of ms.)"""
    files = []
    try:
        for path, blob in writes.items():
            tmp = staging_path(path)
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                         mode)
            staged[path] = tmp
            files.append(os.fdopen(fd, "wb"))
            os.fchmod(fd, mode)
            files[-1].write(blob)
            files[-1].flush()
        for f in files[1:]:
            start_writeback(f.fileno())
        for f in files:
            os.fsync(f.fileno())
    finally:
        for f in files:
            f.close()


def put_in_place(staged: dict, path: PathLike) -> None:
    """Install the flushed file ``staged[path]`` and make the rename durable."""
    os.replace(staged[path], path)
    del staged[path]
    note_rename(path)
    _written(os.fspath(path))


def sweep_temps(directory: PathLike, *, older_than_s: float) -> int:
    """Remove the temp files this family's writers left in ``directory`` when they were killed
    between creating and renaming them (atomic_open and atomic_path names; stage_files replaces its
    own fixed staging names under its caller's lock, so a sweep never touches them), each a
    regular file whose content and inode both last changed more than ``older_than_s`` ago (ctime
    too, since a copy that keeps an old mtime still made a fresh inode), and return how many. A
    live writer's temp is younger than any sane ``older_than_s``; nothing else is touched,
    symlinks included, and no writer of this family publishes a file under such a name."""
    now = time.time()
    removed = 0
    try:
        entries = list(os.scandir(directory))
    except FileNotFoundError:
        return 0
    for entry in entries:
        name = entry.name
        # a staging name can also look like a temp (a target named x.0123456789ab.tmp.bin)
        if _is_staging_name(name) or not is_temp_name(name):
            continue
        try:
            st = entry.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode) and now - max(st.st_mtime, st.st_ctime) > older_than_s:
            try:
                os.unlink(entry.path)
                removed += 1
            except FileNotFoundError:
                pass
    return removed


def atomic_write_text(path: PathLike, text: str, *, encoding: str = "utf-8", **options) -> None:
    """atomic_write_bytes of text encoded with encoding, with no newline translation."""
    atomic_write_bytes(path, text.encode(encoding), **options)


def json_bytes(obj: Any, *, indent: Optional[int] = None, sort_keys: bool = False,
               separators: Optional[Tuple[str, str]] = None, ensure_ascii: bool = True,
               newline: bool = False, encoding: str = "utf-8") -> bytes:
    """The exact bytes ``atomic_write_json`` writes for these arguments."""
    text = json.dumps(obj, indent=indent, sort_keys=sort_keys, separators=separators,
                      ensure_ascii=ensure_ascii)
    return (text + ("\n" if newline else "")).encode(encoding)


def atomic_write_json(path: PathLike, obj: Any, *, indent: Optional[int] = None,
                      sort_keys: bool = False,
                      separators: Optional[Tuple[str, str]] = None,
                      ensure_ascii: bool = True, newline: bool = False, **options) -> None:
    """Atomically write ``obj`` as JSON (the bytes of :func:`json_bytes`), with the options of
    :func:`atomic_open`."""
    atomic_write_bytes(path, json_bytes(obj, indent=indent, sort_keys=sort_keys,
                                        separators=separators, ensure_ascii=ensure_ascii,
                                        newline=newline), **options)


def atomic_publish_json(source: PathLike, destination: PathLike, *, max_bytes: int,
                        **options) -> None:
    """Publish source's exact bytes at destination after proving them bounded UTF-8 JSON."""
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    with open(source, "rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"JSON exceeds {max_bytes} byte publication limit")
    text = data.decode("utf-8")
    del data
    json.loads(text)
    atomic_write_text(destination, text, **options)


class LockRefused(OSError, ValueError):
    """A lock file that cannot be opened (a planted symlink, a directory, no permission). It is an
    OSError and a ValueError, so a store that refuses with either keeps doing so. Permission
    failures also remain PermissionError, with their original errno and filename."""


class _PermissionLockRefused(LockRefused, PermissionError):
    """A lock refusal that preserves the original permission exception contract."""


class LockBusy(BlockingIOError):
    """``locked(..., blocking=False)`` found the lock held. Catch it around the lock's entry only
    (``ExitStack.enter_context``), never around the body, because a LockBusy or BlockingIOError
    the body raises (another lock it takes, say) would read as this lock being busy."""


@contextmanager
def locked(path: PathLike, *, shared: bool = False, mkdir: bool = True, blocking: bool = True,
           mode: int = 0o666):
    """Hold an flock on ``<path>.lock`` for the body, exclusive unless ``shared``, and yield its fd.

    The lock file is opened with O_NOFOLLOW, so a planted symlink is refused (LockRefused), and
    made with ``mode`` less the umask. The default 0o666 lets a group that shares the directory
    open it, and 0o600 keeps any other user from opening (and so holding) it. A flock belongs
    to the open file, which a child forked inside the body shares, so the process that took the
    lock unlocks it before closing (a close alone would leave it held until the child exits), and
    a forked child that leaves the body only closes its copy (an unlock would free its parent's
    lock). ``mkdir`` makes a missing parent directory; without it a missing one refuses. With
    ``blocking=False`` a lock held elsewhere raises LockBusy instead of waiting."""
    import fcntl                               # POSIX only, so a Windows import of io still works
    lock = os.fspath(path) + ".lock"
    if mkdir:
        os.makedirs(os.path.dirname(lock) or ".", exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), mode)
    except PermissionError as e:
        raise _PermissionLockRefused(
            e.errno, f"refusing lock sidecar {lock}: {e.strerror}", e.filename) from None
    except OSError as e:
        raise LockRefused(f"refusing lock sidecar {lock}: {e}") from None
    owner = os.getpid()
    try:
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
                        | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as e:
            raise LockBusy(e.errno, os.strerror(e.errno), lock) from None
        try:
            yield fd
        finally:
            if os.getpid() == owner:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
