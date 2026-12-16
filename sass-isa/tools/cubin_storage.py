"""Safe raw/``.zst`` storage for logical ``*.cubin`` files."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import rowcache_io as RC


MAX_CUBIN_BYTES = 512 << 20


def _file_key(path: Path) -> tuple[int, int, int, int, int]:
    value = os.lstat(path)
    if not stat.S_ISREG(value.st_mode):
        raise RuntimeError(f"cubin is not a regular non-symlink file: {path}")
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def logical_cubin_path(path: str | os.PathLike[str]) -> Path:
    """Return the canonical ``.cubin`` identity without its storage suffix."""

    value = RC.logical_bin_path(path)
    if value.suffix != ".cubin":
        raise ValueError(f"invalid cubin path: {path}")
    return value


def resolve_cubin(
    path: str | os.PathLike[str], root: str | os.PathLike[str] | None = None
) -> Path | None:
    """Resolve exactly one safe physical spelling for a logical cubin."""

    logical = logical_cubin_path(path)
    raw = logical if logical.is_absolute() or root is None else Path(root) / logical
    raw = Path(os.path.abspath(raw))
    if root is not None:
        corpus_root = os.path.realpath(root)
        try:
            contained = (
                os.path.commonpath((corpus_root, os.path.realpath(raw))) == corpus_root
            )
        except ValueError:
            contained = False
        if not contained:
            raise RuntimeError(f"cubin escapes corpus root: {path}")

    compressed = Path(f"{raw}.zst")
    present = [
        candidate for candidate in (raw, compressed) if os.path.lexists(candidate)
    ]
    if len(present) > 1:
        raise RuntimeError(f"dual raw/zstd cubin storage: {raw}")
    if not present:
        return None
    physical = present[0]
    _file_key(physical)
    if physical == raw and RC.is_zstd(physical):
        raise RuntimeError(f"compressed cubin has raw spelling: {physical}")
    return physical


def discover_cubins(
    roots: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    *,
    recursive: bool = True,
    exclude_dir_prefixes: tuple[str, ...] = (),
) -> list[Path]:
    """Discover one physical file per canonical cubin identity."""

    if isinstance(roots, (str, os.PathLike)):
        roots = (roots,)
    found: dict[Path, Path] = {}
    for requested in roots:
        root = Path(os.path.abspath(os.path.expandvars(os.path.expanduser(requested))))
        if root.is_symlink():
            if root.is_dir():
                continue
            raise RuntimeError(f"cubin is not a regular non-symlink file: {root}")
        if not root.is_dir():
            try:
                logical = logical_cubin_path(root)
            except ValueError:
                continue
            physical = resolve_cubin(logical)
            if physical is not None:
                found[logical] = physical
            continue
        for directory, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = (
                sorted(
                    name
                    for name in dirnames
                    if not name.startswith(exclude_dir_prefixes)
                    and not os.path.islink(os.path.join(directory, name))
                )
                if recursive
                else []
            )
            for name in sorted(filenames):
                if not (name.endswith(".cubin") or name.endswith(".cubin.zst")):
                    continue
                logical = logical_cubin_path(Path(directory) / name)
                physical = resolve_cubin(logical, root)
                assert physical is not None
                found[logical] = physical
    return [found[logical] for logical in sorted(found, key=os.fspath)]


@contextmanager
def materialized_cubin(
    path: str | os.PathLike[str], *, max_output_bytes: int = MAX_CUBIN_BYTES,
    tmp_dir: str | os.PathLike[str] | None = None,
) -> Iterator[str]:
    """Yield a bounded raw cubin path, removing any temporary on exit. A
    compressed cubin is decompressed into `tmp_dir` (default: tempfile's)."""

    if max_output_bytes < 0:
        raise ValueError("max_output_bytes must be nonnegative")
    physical = resolve_cubin(path)
    if physical is None:
        raise FileNotFoundError(path)
    key = _file_key(physical)
    if RC.file_key(physical) != key:
        raise RuntimeError(f"cubin {physical} changed while resolving")
    if physical.suffix != ".zst":
        if key[2] > max_output_bytes:
            raise RuntimeError(
                f"cubin {physical} exceeds {max_output_bytes:,} logical bytes"
            )
        try:
            yield os.fspath(physical)
        finally:
            if _file_key(physical) != key:
                raise RuntimeError(f"cubin {physical} changed while open")
        return

    descriptor, temporary = tempfile.mkstemp(prefix="cubin_", suffix=".cubin", dir=tmp_dir)
    try:
        with (
            os.fdopen(descriptor, "wb") as target,
            RC.open_logical_binary(
                physical,
                expected_key=key,
                max_output_bytes=max_output_bytes,
                label=f"cubin {physical}",
            ) as source,
        ):
            shutil.copyfileobj(source, target, 1 << 20)
        if _file_key(physical) != key:
            raise RuntimeError(f"cubin {physical} changed while open")
        yield temporary
    finally:
        with suppress(OSError):
            os.unlink(temporary)
