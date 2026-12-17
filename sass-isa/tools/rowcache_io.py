"""Read and verify the compiler's evidence files."""

from __future__ import annotations

import functools

import hashlib

import io

import json

import os

import shutil

import stat

import struct

import subprocess

import time

from contextlib import contextmanager

from pathlib import Path

from typing import Any, BinaryIO, Iterator

from rsi_core import identity, io as rio

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

_MAX_LOGICAL_BYTES = 16 << 30

_CHUNK = 1 << 20

_MAX_ROWS = 250_000_000

_MAX_ROW_TEXT_BYTES = 1 << 20

_MAX_ZSTD_BLOCK_BYTES = 128 << 10

_ZSTD_BLOCK_SLACK = 1024

class _LimitedPipeReader(io.RawIOBase):
    def __init__(self, pipe: BinaryIO, max_bytes: int, label: str,
                 exc: type[Exception] = RuntimeError) -> None:
        super().__init__()
        self.pipe = pipe
        self.max_bytes = max_bytes
        self.label = label
        self.exc = exc
        self.total = 0
        self.eof = False

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            raise ValueError(f"{self.label} requires bounded reads")
        if size == 0:
            return b""
        remaining = self.max_bytes - self.total
        data = self.pipe.read(min(size, remaining + 1))
        if not data:
            self.eof = True
            return b""
        self.total += len(data)
        if self.total > self.max_bytes:
            raise self.exc(f"{self.label} exceeds {self.max_bytes:,} logical bytes")
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        memoryview(buffer)[: len(data)] = data
        return len(data)

def resolved_bin_path(path: str | os.PathLike[str]) -> Path:
    """The physical cache, raw then `path + '.zst'`; a dangling symlink stays broken, never hidden
    by a sibling."""

    requested = Path(path)
    if os.path.lexists(requested) or requested.suffix == ".zst":
        return requested
    compressed = Path(f"{requested}.zst")
    return compressed if compressed.exists() else requested

def logical_bin_path(path: str | os.PathLike[str]) -> Path:
    """Return the stable logical name (strip one storage-only ``.zst``)."""

    value = Path(path)
    return Path(os.fspath(value)[:-4]) if value.suffix == ".zst" else value

def _stat_key(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

def file_key(path: str | os.PathLike[str]) -> tuple[int, int, int, int, int]:
    return _stat_key(os.stat(path))

@contextmanager
def _open_regular(
    path: Path,
    label: str,
    expected_key: tuple[int, int, int, int, int] | None = None,
) -> Iterator[tuple[BinaryIO, tuple[int, int, int, int, int]]]:
    """Open one stable regular file; intentional symlink aliases are followed."""

    before = file_key(path)
    if expected_key is not None and before != expected_key:
        raise RuntimeError(f"{label} changed before opening")
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb", buffering=0) as stream:
        opened = os.fstat(stream.fileno())
        key = _stat_key(opened)
        if not stat.S_ISREG(opened.st_mode):
            raise RuntimeError(f"{label} is not a regular file")
        if key != before:
            raise RuntimeError(f"{label} changed while opening")
        yield stream, key
    if file_key(path) != before:
        raise RuntimeError(f"{label} changed while open")

def is_zstd(path: str | os.PathLike[str]) -> bool:
    """Detect zstd by explicit suffix or bytes (for a ``.bin`` symlink alias)."""

    value = Path(path)
    if value.suffix == ".zst":
        return True
    with _open_regular(value, f"row cache {value}") as (stream, _key):
        return stream.read(len(_ZSTD_MAGIC)) == _ZSTD_MAGIC

def _zstd_read(stream: BinaryIO, size: int, label: str) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise RuntimeError(f"{label} has a truncated zstd frame")
    return data

def _inspect_zstd_header(
    stream: BinaryIO, max_output_bytes: int, label: str
) -> None:
    if _zstd_read(stream, 4, label) != _ZSTD_MAGIC:
        raise RuntimeError(f"{label} has invalid zstd magic")
    descriptor = _zstd_read(stream, 1, label)[0]
    if descriptor & 0x08:
        raise RuntimeError(f"{label} has an invalid zstd frame descriptor")
    single_segment = bool(descriptor & 0x20)
    if not descriptor & 0x04:
        raise RuntimeError(f"{label} zstd frame has no content checksum")
    if not single_segment:
        _zstd_read(stream, 1, label)  # zstd -M128MB bounds the window.
    _zstd_read(stream, (0, 1, 2, 4)[descriptor & 0x03], label)  # Dictionary ID.
    content_size_bytes = (1 if single_segment else 0, 2, 4, 8)[descriptor >> 6]
    content_size = int.from_bytes(
        _zstd_read(stream, content_size_bytes, label), "little"
    )
    if content_size_bytes == 2:
        content_size += 256
    if content_size_bytes and content_size > max_output_bytes:
        raise RuntimeError(f"{label} exceeds {max_output_bytes:,} logical bytes")

def _inspect_zstd_blocks(
    stream: BinaryIO, physical_bytes: int, max_blocks: int, label: str
) -> None:
    for _ in range(max_blocks):
        block = int.from_bytes(_zstd_read(stream, 3, label), "little")
        last, block_type, block_size = block & 1, (block >> 1) & 3, block >> 3
        if block_type == 3 or block_size > _MAX_ZSTD_BLOCK_BYTES:
            raise RuntimeError(f"{label} has an invalid zstd block")
        if stream.seek(1 if block_type == 1 else block_size, os.SEEK_CUR) > physical_bytes:
            raise RuntimeError(f"{label} has a truncated zstd frame")
        if last:
            return
    raise RuntimeError(f"{label} has excessive zstd block count")

def inspect_zstd_frame(
    stream: BinaryIO, physical_bytes: int, max_output_bytes: int, label: str
) -> None:
    """Exactly one complete, checksummed ordinary zstd frame, from headers only; the CLI decode then
    checks the content checksum and the 128 MiB bound."""

    stream.seek(0)
    _inspect_zstd_header(stream, max_output_bytes, label)
    max_blocks = max_output_bytes // _MAX_ZSTD_BLOCK_BYTES + _ZSTD_BLOCK_SLACK
    _inspect_zstd_blocks(stream, physical_bytes, max_blocks, label)
    _zstd_read(stream, 4, label)  # XXH64; the decoder validates it.
    if stream.tell() != physical_bytes:
        raise RuntimeError(f"{label} has trailing data or multiple zstd frames")
    stream.seek(0)

@contextmanager
def _open_zstd_cli(
    source: BinaryIO, path: Path, physical_bytes: int,
    max_output_bytes: int, label: str,
    exc: type[Exception] = RuntimeError,
) -> Iterator[_LimitedPipeReader]:
    """Bounded zstd-CLI decompression of an open descriptor (one physical file from magic check to
    decode)."""
    binary = shutil.which("zstd")
    if binary is None:
        raise RuntimeError("compressed row caches require the zstd CLI")
    try:
        inspect_zstd_frame(source, physical_bytes, max_output_bytes, label)
    except RuntimeError as err:
        raise exc(str(err)) from err
    proc = subprocess.Popen(
        [binary, "-q", "-d", "-c", "-M128MB"],
        stdin=source,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    reader = _LimitedPipeReader(proc.stdout, max_output_bytes, label, exc=exc)
    try:
        yield reader
    finally:
        if reader.eof:
            stderr = proc.stderr.read(1 << 20)
            rc = proc.wait()
        else:
            proc.kill()
            proc.wait()
            stderr = b""
            rc = 0
        proc.stdout.close()
        proc.stderr.close()
    if rc:
        detail = stderr.decode("utf-8", "replace").strip()
        raise exc(f"zstd failed for {path} (rc={rc}): {detail}")

@contextmanager
def open_logical_binary(
    path: str | os.PathLike[str],
    *,
    expected_key: tuple[int, int, int, int, int] | None = None,
    max_output_bytes: int = _MAX_LOGICAL_BYTES,
    label: str = "row cache",
) -> Iterator[BinaryIO]:
    """The raw logical stream behind a raw or `.zst` cache. Full consumers get strict validation;
    early stoppers do not drain the stream; physical identity is checked around the context."""

    if max_output_bytes < 0:
        raise ValueError("max_output_bytes must be nonnegative")
    physical = resolved_bin_path(path)
    with _open_regular(physical, label, expected_key) as (source, key):
        compressed = physical.suffix == ".zst" or (
            source.read(len(_ZSTD_MAGIC)) == _ZSTD_MAGIC
        )
        source.seek(0)
        if not compressed and key[2] > max_output_bytes:
            raise RuntimeError(f"{label} exceeds {max_output_bytes:,} logical bytes")
        if not compressed:
            yield source
        else:
            with _open_zstd_cli(
                source, physical, key[2], max_output_bytes, label
            ) as reader:
                yield reader

def _read_row_count(stream: BinaryIO, path: str | os.PathLike[str]) -> int:
    header = stream.read(4)
    if len(header) != 4:
        raise RuntimeError(f"row cache {path} has a short header ({len(header)}/4)")
    count = struct.unpack("<I", header)[0]
    if count > _MAX_ROWS:
        raise RuntimeError(
            f"row cache {path} declares {count:,} rows; limit is {_MAX_ROWS:,}"
        )
    return count

def _iter_binary_stream(
    stream: BinaryIO,
    path: str | os.PathLike[str],
    with_sass: bool,
    chunk_size: int,
) -> Iterator[tuple[int, bytes | None]]:
    unpack_record = struct.Struct("<QQI").unpack_from
    count = _read_row_count(stream, path)
    buffer = bytearray()
    position = produced = 0
    while produced < count:
        if len(buffer) - position < 20:
            more = stream.read(chunk_size)
            if not more:
                raise RuntimeError(
                    f"row cache {path} is truncated at row "
                    f"{produced:,}/{count:,} (short record header)"
                )
            if position:
                del buffer[:position]
                position = 0
            buffer += more
            continue
        lo, hi, sass_len = unpack_record(buffer, position)
        if sass_len > _MAX_ROW_TEXT_BYTES:
            raise RuntimeError(
                f"row cache {path} row {produced:,} declares an invalid "
                f"{sass_len:,}-byte SASS string"
            )
        record_size = 20 + sass_len
        if len(buffer) - position < record_size:
            more = stream.read(max(chunk_size, record_size))
            if not more:
                raise RuntimeError(
                    f"row cache {path} is truncated at row "
                    f"{produced:,}/{count:,} (short SASS payload)"
                )
            if position:
                del buffer[:position]
                position = 0
            buffer += more
            continue
        start = position + 20
        sass = bytes(buffer[start : start + sass_len]) if with_sass else None
        position += record_size
        produced += 1
        yield lo | (hi << 64), sass
    if len(buffer) != position or stream.read(1):
        raise RuntimeError(f"row cache {path} has trailing bytes after {count:,} rows")

def iter_binary_rows(
    path: str | os.PathLike[str],
    *,
    with_sass: bool = True,
    chunk_size: int = _CHUNK,
) -> Iterator[tuple[int, bytes | None]]:
    """Strict logical (ic, sass_bytes) rows; a fully consumed iterator validates count, boundaries,
    trailing bytes and zstd frame completion."""

    if chunk_size < 20:
        raise ValueError("chunk_size must be at least 20 bytes")
    with open_logical_binary(path, label="row cache") as stream:
        yield from _iter_binary_stream(stream, path, with_sass, chunk_size)

_RECEIPT_FORMAT = "rowcache-receipt-v1"

_RECEIPT_FIELDS = {
    "logical_inspect": (("sha256", str), ("bytes", int), ("rows", int)),
    "logical_sha256": (("sha256", str), ("bytes", int)),
}

_PHYSICAL_MEMO: dict[tuple[int, int, int, int, int], str] = {}

def _receipts_enabled() -> bool:
    return bool(os.environ.get("ROWCACHE_RECEIPT_DIR"))

def _receipt_path(root: str, physical_sha: str, physical_bytes: int,
                  storage: str) -> Path:
    # Storage interpretation is identity: the same bytes are a stream raw, but must decompress as
    # `.zst`.
    return Path(root) / f"receipt-{physical_sha}-{physical_bytes}-{storage}.json"

def _receipt_record(kind: str, physical_sha: str, physical_bytes: int,
                    storage: str) -> dict | None:
    root = os.environ.get("ROWCACHE_RECEIPT_DIR")
    if not root:
        return None
    try:
        value = json.loads(_receipt_path(
            root, physical_sha, physical_bytes, storage
        ).read_text())
    except (OSError, ValueError):
        return None
    if (not isinstance(value, dict) or value.get("format") != _RECEIPT_FORMAT
            or value.get("physical_sha256") != physical_sha
            or value.get("physical_bytes") != physical_bytes
            or value.get("storage") != storage):
        return None
    record = value.get(kind)
    fields = _RECEIPT_FIELDS[kind]
    if (not isinstance(record, dict)
            or set(record) != {name for name, _ in fields}):
        return None
    for name, field_type in fields:
        item = record[name]
        if type(item) is not field_type:
            return None
        if field_type is int and item < 0:
            return None
        if field_type is str and (
                len(item) != 64
                or any(c not in "0123456789abcdef" for c in item)):
            return None
    return record

def _store_receipt(kind: str, physical_sha: str, physical_bytes: int,
                   storage: str, physical: Path, record: dict) -> None:
    root = os.environ.get("ROWCACHE_RECEIPT_DIR")
    if not root:
        return
    path = _receipt_path(root, physical_sha, physical_bytes, storage)
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        value = None
    if (not isinstance(value, dict) or value.get("format") != _RECEIPT_FORMAT
            or value.get("physical_sha256") != physical_sha
            or value.get("physical_bytes") != physical_bytes
            or value.get("storage") != storage):
        value = {
            "format": _RECEIPT_FORMAT,
            "physical_bytes": physical_bytes,
            "physical_sha256": physical_sha,
            "storage": storage,
        }
    value["path"] = os.fspath(physical)
    value[kind] = record
    try:
        atomic_write_json(path, value)
    except OSError:
        pass  # Best effort; correctness never depends on it.

def logical_sha256_stable(
    path: str | os.PathLike[str],
    *,
    expected_key: tuple[int, int, int, int, int] | None = None,
    label: str = "row cache",
) -> tuple[str, int, tuple[int, int, int, int, int], Path]:
    """Hash one immutable logical stream and return digest, bytes, key, path."""

    physical = resolved_bin_path(path)
    key = file_key(physical)
    if expected_key is not None and key != expected_key:
        raise RuntimeError(f"{label} changed before hashing")
    physical_sha = None
    if _receipts_enabled():
        storage = "zstd" if is_zstd(physical) else "raw"
        physical_sha, key = physical_sha256_stable(
            physical, expected_key=key, label=label
        )
        record = (
            _receipt_record("logical_inspect", physical_sha, key[2], storage)
            or _receipt_record("logical_sha256", physical_sha, key[2], storage)
        )
        if record is not None:
            if file_key(physical) != key:
                raise RuntimeError(f"{label} changed while consulting receipts")
            return record["sha256"], record["bytes"], key, physical
        if storage == "raw":
            # Raw: the physical bytes are the logical stream, under the same ceiling.
            if key[2] > _MAX_LOGICAL_BYTES:
                raise RuntimeError(
                    f"{label} exceeds {_MAX_LOGICAL_BYTES:,} logical bytes"
                )
            record = {"bytes": key[2], "sha256": physical_sha}
            _store_receipt("logical_sha256", physical_sha, key[2], storage,
                           physical, record)
            return physical_sha, key[2], key, physical
    hasher = hashlib.sha256()
    total = 0
    with open_logical_binary(
        physical, expected_key=key,
        max_output_bytes=_MAX_LOGICAL_BYTES, label=label,
    ) as stream:
        for chunk in iter(lambda: stream.read(_CHUNK), b""):
            hasher.update(chunk)
            total += len(chunk)
    digest = hasher.hexdigest()
    if physical_sha is not None:
        _store_receipt("logical_sha256", physical_sha, key[2], storage,
                       physical, {"bytes": total, "sha256": digest})
    return digest, total, key, physical

_RAW_SHA_MEMO_DIR = "rowcache-sha256"

def _raw_sha_memo() -> identity.Store | None:
    """The dated memo's store, or None while RSI_IDENTITY_DIR turns identity's memos off."""
    root = identity.cache_root()
    return None if root is None else identity.Store(os.path.join(root, _RAW_SHA_MEMO_DIR),
                                                    code=False)

def _raw_sha_memo_key(physical: Path, key: tuple[int, int, int, int, int]) -> str:
    """The memo's key: the file's path and its full stat signature (dev, ino, size, mtime_ns,
    ctime_ns), so every write, which moves the ctime, misses. The stat stands in the key, and the
    entry's read set is empty, because a read set over the file would hash it a second time,
    through identity's digest memo, on every fill."""
    return json.dumps({"file": os.path.abspath(physical), "stat": list(key)}, sort_keys=True)

def _memoized_sha(store: identity.Store, memo_key: str, max_age_s: float) -> str | None:
    """The sha256 the memo holds under memo_key while its full hash began at most max_age_s ago,
    else None: an entry that is missing, unreadable, of another shape or dated in the future
    vouches for nothing."""
    value = store.get(memo_key)
    if not isinstance(value, dict):
        return None
    sha, hashed_ns = value.get("sha256"), value.get("hashed_ns")
    if not rio.is_sha256(sha) or type(hashed_ns) is not int:
        return None
    # The age is measured on the wall clock, so a backward step of the clock can stretch the bound
    # by at most the step, and an entry dated in the future is refused.
    return sha if 0 <= time.time_ns() - hashed_ns <= max_age_s * 1e9 else None

def physical_sha256_stable(
    path: str | os.PathLike[str],
    *,
    expected_key: tuple[int, int, int, int, int] | None = None,
    label: str = "row-cache storage",
    memo_max_age_s: float | None = None,
) -> tuple[str, tuple[int, int, int, int, int]]:
    """Hash wrapper bytes without confusing them with canonical identity.

    With ``memo_max_age_s`` (the viewer's raw verify), a full hash that began at most that many
    seconds ago is served from the dated memo above, never from the in-process receipts memo
    (_PHYSICAL_MEMO), and only once the opened file has passed _open_regular's checks (a regular
    file, the expected key) and its stat names the entry; its stat is checked again as the file
    closes. Any other case hashes the file in full and refreshes the entry, unless the file
    changed within identity.RACY_NS before the hash began, when a second write in the same clock
    tick could keep its stat. A failed hash raises and stores nothing."""

    physical = resolved_bin_path(path)
    # the in-process memo has no age, so a caller that bounds the age neither reads nor fills it
    if memo_max_age_s is None and _receipts_enabled():
        key = file_key(physical) if expected_key is None else expected_key
        digest = _PHYSICAL_MEMO.get(key)
        if digest is not None and file_key(physical) == key:
            return digest, key
    store = None if memo_max_age_s is None else _raw_sha_memo()
    with _open_regular(physical, label, expected_key) as (stream, key):
        memo_key = None if store is None else _raw_sha_memo_key(physical, key)
        if memo_key is not None:
            memoized = _memoized_sha(store, memo_key, memo_max_age_s)
            if memoized is not None:
                return memoized, key
        began = time.time_ns()
        digest = rio.sha256_stream(stream)[0]
    if memo_key is not None and began - key[4] >= identity.RACY_NS:
        store.put(memo_key, identity.Reads.EMPTY, {"sha256": digest, "hashed_ns": began})
    if memo_max_age_s is None and _receipts_enabled():
        _PHYSICAL_MEMO[key] = digest
    return digest, key

atomic_write_text = functools.partial(rio.atomic_write_text, keep_mode=0o644, mkdir=True,
                                      fsync_dir=True)

def atomic_write_json(
    path: str | os.PathLike[str],
    obj: object,
    *,
    indent: int | None = 1,
    sort_keys: bool = True,
    trailing_newline: bool = True,
) -> None:
    """Atomic JSON, sorted by default: a named adapter (its keywords are the synth tools' API)
    writing through atomic_write_text (a test patch point)."""

    text = json.dumps(obj, indent=indent, sort_keys=sort_keys)
    atomic_write_text(path, text + ("\n" if trailing_newline else ""))


def mem_available_gb(default: float = 1e9) -> float:
    """MemAvailable in GiB; `default` when unreadable (1e9 never blocks; 0.0 fails closed)."""

    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) / (1 << 20)
    except OSError:
        pass
    return default
