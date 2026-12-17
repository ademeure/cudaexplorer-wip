"""Dependency-light readers for raw or zstd-compressed corpus map JSON."""

from __future__ import annotations

import glob
import io
import json
import os
import subprocess  # noqa: F401  (test seam: mocked via map_io.subprocess.Popen)
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, TextIO

# Self-bootstrap tools/ so a file-path load still finds rowcache_io.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from rowcache_io import _LimitedPipeReader, _open_zstd_cli, _stat_key  # noqa: E402

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_MAX_MAP_BYTES = 8 << 30


def map_paths(pattern: str | os.PathLike[str]) -> list[str]:
    """Glob maps, discover ``.zst`` siblings, and prefer compressed copies."""

    value = os.path.expanduser(os.fspath(pattern))
    matches = glob.glob(value, recursive=True)
    if not value.endswith(".zst"):
        matches.extend(glob.glob(f"{value}.zst", recursive=True))
    preferred: dict[str, str] = {}
    for match in sorted(set(matches)):
        key = match[:-4] if match.endswith(".zst") else match
        if key not in preferred or match.endswith(".zst"):
            preferred[key] = match
    return sorted(preferred.values())


@contextmanager
def open_map(path: str | os.PathLike[str]) -> Iterator[TextIO]:
    """Open one complete map as UTF-8 text without materializing decompressed bytes."""

    path = Path(path)

    # One unbuffered descriptor from magic check to zstd, so a path swap cannot change the file (a
    # buffered magic read may read ahead to EOF); zstd checks the frame and window, the reader
    # bounds output.
    with path.open("rb", buffering=0) as physical:
        before = _stat_key(os.fstat(physical.fileno()))
        try:
            compressed = physical.read(len(_ZSTD_MAGIC)) == _ZSTD_MAGIC
            physical.seek(0)
            if path.suffix == ".zst" and not compressed:
                raise ValueError(f"compressed map has invalid zstd magic: {path}")
            if compressed:
                with _open_zstd_cli(physical, path, before[2], _MAX_MAP_BYTES,
                                    f"map {path}", exc=ValueError) as raw:
                    text = io.TextIOWrapper(io.BufferedReader(raw),
                                            encoding="utf-8")
                    try:
                        yield text
                    finally:
                        text.detach()
                return
            if before[2] > _MAX_MAP_BYTES:
                raise ValueError(
                    f"map {path} exceeds {_MAX_MAP_BYTES:,} decompressed bytes"
                )
            reader = io.BufferedReader(
                _LimitedPipeReader(physical, _MAX_MAP_BYTES, f"map {path}",
                                   exc=ValueError)
            )
            text = io.TextIOWrapper(reader, encoding="utf-8")
            try:
                yield text
            finally:
                text.detach()
                reader.close()
        finally:
            try:
                descriptor_key = _stat_key(os.fstat(physical.fileno()))
                path_key = _stat_key(path.stat())
            except OSError as exc:
                raise RuntimeError(f"map {path} changed while open") from exc
            if descriptor_key != before or path_key != before:
                raise RuntimeError(f"map {path} changed while open")


def load_map(path: str | os.PathLike[str]) -> Any:
    with open_map(path) as stream:
        return json.load(stream)
