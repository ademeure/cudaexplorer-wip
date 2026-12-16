"""Open a file and refuse a symlink at its last path part.

Serve-written cache and sidecar files (ktime memo, snapshot proofs, idle stat cache) open through
here: ``O_NOFOLLOW`` stops a planted same-uid symlink in the open itself, with no check-then-open
window. The bench ledger has its own copy; this one is for layers that cannot import the serve.
atomic_output writes a whole file the same way: through a temp file and a rename, so a planted
symlink at the target is replaced rather than followed.
"""
from __future__ import annotations

import errno
import itertools
import os
import stat
from contextlib import contextmanager, suppress
from typing import Optional

from rsi_core import io as _rio

# os.open(O_NOFOLLOW) on a final symlink: ELOOP on Linux, EMLINK/EFTYPE on the BSDs
_SYMLINK_ERRNOS = frozenset(
    e for e in (errno.ELOOP, getattr(errno, "EMLINK", None),
                getattr(errno, "EFTYPE", None)) if e is not None)


class SymlinkRefused(OSError):
    """The path is a symlink; an ``OSError`` so absent-cache handling needs no new branch."""


def open_nofollow(path: str, flags: int, mode: int = 0o644, *, dir_fd: Optional[int] = None) -> int:
    """``os.open`` that refuses a symlink at the final component."""
    try:
        return os.open(path, flags | os.O_NOFOLLOW, mode, dir_fd=dir_fd)
    except OSError as e:
        if e.errno in _SYMLINK_ERRNOS:
            raise SymlinkRefused(
                e.errno, f"{path} is a symlink; refused", path) from e
        raise


def read_bytes_nofollow(path: str) -> bytes:
    """The whole file, never through a symlink."""
    fd = open_nofollow(path, os.O_RDONLY)
    with os.fdopen(fd, "rb") as f:
        return f.read()


class RefusedFile(OSError):
    """The path is a FIFO, device, socket or directory, or is larger than its cap."""


def open_regular(path, *, max_bytes: int, dir_fd=None) -> int:
    """A read-only descriptor of the regular file at ``path``, for a file that a less trusted
    process can write, such as one in a person's home that the unconfined front reads.

    The open never follows a final symlink and never waits for a FIFO's writer (O_NONBLOCK), and
    fstat on the open descriptor refuses anything but a regular file of at most ``max_bytes``."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dir_fd)
    except OSError as e:
        if e.errno in _SYMLINK_ERRNOS:
            raise SymlinkRefused(e.errno, f"{path} is a symlink; refused", path) from e
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RefusedFile(errno.EINVAL, f"{path} is not a regular file; refused", path)
        if st.st_size > max_bytes:
            raise RefusedFile(errno.EFBIG, f"{path} is larger than {max_bytes} bytes; refused", path)
        return fd
    except BaseException:
        os.close(fd)
        raise


def read_regular(path, *, max_bytes: int, dir_fd=None) -> bytes:
    """The bytes of the regular file at ``path``, opened as ``open_regular`` does. A file that grows
    past ``max_bytes`` after the open is refused too."""
    with os.fdopen(open_regular(path, max_bytes=max_bytes, dir_fd=dir_fd), "rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise RefusedFile(errno.EFBIG, f"{path} is larger than {max_bytes} bytes; refused", path)
    return data


def write_beneath(top: str, parts, data: bytes, mode: int = 0o644) -> None:
    """Create or truncate the file ``top/<parts...>`` and write ``data``, making missing
    directories on the way. Each directory is made and opened from its parent's descriptor with
    O_NOFOLLOW, so a symlink swapped in for any part below ``top`` is refused rather than followed,
    with no window between a check and the open. ``top`` itself is trusted and may be a link."""
    os.makedirs(top, exist_ok=True)
    dfd = os.open(top, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        *dirs, name = parts
        for part in dirs:
            with suppress(FileExistsError):
                os.mkdir(part, dir_fd=dfd)
            try:
                nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                              dir_fd=dfd)
            except OSError as e:
                if e.errno in _SYMLINK_ERRNOS or e.errno == errno.ENOTDIR:
                    raise SymlinkRefused(e.errno, f"{part} under {top} is not a directory; refused",
                                         os.path.join(top, *parts)) from e
                raise
            os.close(dfd)
            dfd = nfd
        fd = open_nofollow(name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, mode,
                           dir_fd=dfd)
    finally:
        os.close(dfd)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def _dir_beneath(top: str, dirs) -> int:
    """A descriptor of the directory ``top/<dirs...>``, each part opened from its parent's
    descriptor with O_NOFOLLOW, as :func:`write_beneath` opens them, so a symlink swapped in for any
    part below ``top`` is refused (OSError) rather than followed. ``top`` itself is trusted."""
    dfd = os.open(top, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    for part in dirs:
        try:
            nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dfd)
        finally:
            os.close(dfd)
        dfd = nfd
    return dfd


def open_beneath(top: str, parts, flags: int, mode: int = 0o644) -> int:
    """``os.open`` of ``top/<parts...>`` with no link followed at any part below ``top``
    (:func:`_dir_beneath`, and O_NOFOLLOW at the last part), so even an ``O_CREAT`` never creates a
    file outside ``top``."""
    *dirs, name = parts
    dfd = _dir_beneath(top, dirs)
    try:
        return os.open(name, flags | os.O_NOFOLLOW | os.O_CLOEXEC, mode, dir_fd=dfd)
    finally:
        os.close(dfd)


def _is_judged(st: os.stat_result, judged: os.stat_result) -> bool:
    return stat.S_ISREG(st.st_mode) and (st.st_ino, st.st_dev, st.st_size, st.st_mtime_ns) == (
        judged.st_ino, judged.st_dev, judged.st_size, judged.st_mtime_ns)


# the name unlink_beneath moves a file to before it checks and removes it; a crash, or a put-back that
# found a newer file at the name, leaves one, which stays
ASIDE_PREFIX = ".unlink-beneath."
_SET_ASIDE = itertools.count()


def _aside_name() -> str:
    """A set-aside name no file holds yet: the pid, a counter and 48 random bits, so a leftover of an
    earlier process with the same pid never shares it."""
    return f"{ASIDE_PREFIX}{os.getpid()}.{next(_SET_ASIDE)}.{os.urandom(6).hex()}"


def _put_back(dfd: int, aside: str, name: str) -> None:
    """Move the file at ``aside`` back to ``name`` in directory ``dfd`` by a hard link, which never
    replaces a file. Where a newer file has taken the name, or the file system has no hard links, the
    file keeps its set-aside name."""
    try:
        os.link(aside, name, src_dir_fd=dfd, dst_dir_fd=dfd, follow_symlinks=False)
    except OSError:
        return
    os.unlink(aside, dir_fd=dfd)


def unlink_beneath(top: str, parts, judged: os.stat_result) -> bool:
    """Delete the regular file ``top/<parts...>`` if it is still the file ``judged`` describes (its
    inode, device, size and modification time), and say whether it was deleted. The directories
    below ``top`` are opened with no link followed (:func:`_dir_beneath`). The file is first moved,
    within its own directory, to a name only this call uses, and checked and unlinked there, so a
    file another process puts in its place at any moment is never the one deleted: a moved file that
    is not the judged one goes back to its name by a hard link (unless a newer file took the name, or
    the file system has no hard links, when it keeps the set-aside name). The set-aside name is checked
    to be free first and carries 48 random bits, so the move never replaces another file. A directory a process moves out of ``top`` after it was opened
    takes the judged file with it, and still only that very file goes."""
    *dirs, name = parts
    try:
        dfd = _dir_beneath(top, dirs)
    except OSError:
        return False
    try:
        try:
            if not _is_judged(os.stat(name, dir_fd=dfd, follow_symlinks=False), judged):
                return False
            aside = _aside_name()
            try:
                os.stat(aside, dir_fd=dfd, follow_symlinks=False)
                return False                         # taken: the rename would replace that file unchecked
            except FileNotFoundError:
                pass
            os.rename(name, aside, src_dir_fd=dfd, dst_dir_fd=dfd)
        except OSError:
            return False
        try:
            if _is_judged(os.stat(aside, dir_fd=dfd, follow_symlinks=False), judged):
                os.unlink(aside, dir_fd=dfd)
                return True
            # another process's file took the name just before the move: it goes back, never over a newer one
            _put_back(dfd, aside, name)
        except OSError:
            pass
        return False
    finally:
        os.close(dfd)


def write_bytes_nofollow(path: str, data: bytes, mode: int = 0o644) -> None:
    """Create or truncate ``path`` and write ``data``, never through a symlink (not atomic)."""
    fd = open_nofollow(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


# The atomic writes are rsi_core.io's; these names keep the serve's spelling of them.
note_rename = _rio.note_rename
staging_path = _rio.staging_path
stage_files = _rio.stage_files
put_in_place = _rio.put_in_place


@contextmanager
def dir_syncs(*dirs: str, span: Optional[str] = None):
    """rsi_core.io.dir_syncs, its syncs timed as the stage ``span`` when one is named."""
    from . import stages
    with _rio.dir_syncs(*dirs, timer=(lambda: stages.span(span)) if span is not None else None):
        yield


@contextmanager
def atomic_output(path: str, mode: str = "w", *, fsync: bool = True, **options):
    """Write ``path`` through rsi_core.io.atomic_open at mode 0644 (``mode`` "w" or "wb"), so no
    planted symlink is followed, and publish nothing once the operation's budget is spent (checked
    after the flush, so a slow fsync that overran it publishes nothing either).

    Ordinary authored outputs retain fsync unless the caller marks them as derived
    with ``fsync=False``: the bytes before the rename, so a crash leaves the old file or
    the new one whole, then the directory entry (:func:`note_rename`). Item payloads
    use their own parallel preparation wave.
    """
    if "keep_mode" in options or "create_mode" in options:
        raise TypeError("atomic_output publishes 0644; call rsi_core.io.atomic_open for other bits")
    from .operation_budget import left
    with _rio.atomic_open(path, text="b" not in mode, mode=0o644, fsync=fsync, fsync_dir=fsync,
                          before_replace=left, **options) as f:
        yield f
