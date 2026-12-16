"""Checked reading and writing of local secret files (tokens, keys).

Stdlib only. Secret files must be regular non-symlinks owned by the current
effective user and inaccessible to group or others (``st_mode & 0o077 == 0``).
"""
from __future__ import annotations

import errno
import os
import stat
from pathlib import Path
from typing import Union

from . import io as _io

PathLike = Union[str, "os.PathLike[str]"]

__all__ = ["SecretFileError", "read_secret_file", "write_secret_file"]


class SecretFileError(ValueError):
    """Raised when a secret file is missing, symlinked, wrong owner, too open, or too large."""


def read_secret_file(path: PathLike, *, max_bytes: int = 65536, label: str = "secret file") -> str:
    """Read a UTF-8 secret file after verifying type, ownership, permissions, and size."""
    if max_bytes < 0:
        raise SecretFileError(f"{label} max_bytes must be non-negative: {max_bytes}")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if not nofollow:
        try:
            lst = os.lstat(path)
        except OSError as exc:
            raise SecretFileError(f"cannot stat {label} {path}: {exc}") from exc
        if stat.S_ISLNK(lst.st_mode):
            raise SecretFileError(f"{label} must not be a symlink: {path}")
    flags = os.O_RDONLY | nofollow | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise SecretFileError(f"{label} must not be a symlink: {path}") from exc
        raise SecretFileError(f"cannot open {label} {path}: {exc}") from exc
    fh = None
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise SecretFileError(f"cannot stat {label} {path}: {exc}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise SecretFileError(f"{label} is not a regular file: {path}")
        if hasattr(os, "geteuid"):
            euid = os.geteuid()
            if st.st_uid != euid:
                raise SecretFileError(
                    f"{label} is owned by uid {st.st_uid}, expected uid {euid}: {path}"
                )
        if st.st_mode & 0o077:
            raise SecretFileError(
                f"{label} has unsafe permissions {stat.S_IMODE(st.st_mode):04o} "
                f"(must be 0600 or stricter): {path}"
            )
        if st.st_size > max_bytes:
            raise SecretFileError(f"{label} exceeds {max_bytes:,} bytes: {path}")
        fh = os.fdopen(fd, "rb")
        fd = -1
        chunks = []
        total = 0
        while True:
            chunk = fh.read(min(65536, (max_bytes + 1) - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise SecretFileError(f"{label} exceeds {max_bytes:,} bytes: {path}")
        try:
            return b"".join(chunks).decode("utf-8")
        except UnicodeError as exc:
            raise SecretFileError(f"{label} is not valid UTF-8: {path}: {exc}") from exc
    finally:
        if fh is not None:
            fh.close()
        elif fd >= 0:
            os.close(fd)


def write_secret_file(
    path: PathLike,
    data: Union[bytes, str],
    *,
    mode: int = 0o600,
    mkdir: bool = True,
    fsync_dir: bool = True,
) -> Path:
    """Atomically write ``data`` to ``path`` with private permissions (``mode & 0o077 == 0``).
    The atomic writer sets ``mode`` on the temp file's descriptor before the rename, so nothing
    changes the mode by path afterwards, where a swapped symbolic link would be followed."""
    if mode & 0o077:
        raise SecretFileError(
            f"secret file mode {mode:04o} must not allow group/other access"
        )
    dest = Path(path)
    if mkdir:
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    _io.atomic_write_bytes(
        dest,
        payload,
        create_mode=mode,
        mode=mode,
        mkdir=False,
        fsync_dir=fsync_dir,
    )
    return dest
