"""Additional representations of static files in the Studio image.

Build these beside the Python module, outside the served tree. The server
still resolves each request and packs the page normally. On the first use
of a coding it checks the proposed bytes against that exact result. Local
servers and edited assets keep the regular encoder.
"""
from __future__ import annotations

from pathlib import Path
import zlib

from rsi_core.io import sha256_bytes

_DIRECTORY = Path(__file__).with_name("_page_assets")
_MIN = 128 * 1024


def _asset(raw: bytes, coding: str) -> Path:
    return _DIRECTORY / f"{sha256_bytes(raw)}.{coding}"


def read(raw: bytes, coding: str) -> bytes | None:
    """Accept exactly one complete frame or gzip member for these bytes."""
    if len(raw) < _MIN or coding not in ("gzip", "zstd"):
        return None
    try:
        if not _DIRECTORY.is_dir():
            return None
        with _asset(raw, coding).open("rb") as f:
            data = f.read(len(raw) + 1)
    except OSError:
        return None
    if len(data) >= len(raw):
        return None
    if coding == "gzip":
        stream = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            valid = stream.decompress(data, len(raw) + 1) == raw and stream.eof and not stream.unused_data
        except zlib.error:
            return None
    else:
        import zstandard as zstd
        try:
            frame = zstd.get_frame_parameters(data)
            if frame.content_size != len(raw) or frame.window_size > 8 * 1024 * 1024:
                return None
            valid = zstd.ZstdDecompressor().decompress(data, allow_extra_data=False) == raw
        except zstd.ZstdError:
            return None
    return data if valid else None


def _sources(root: Path):
    from . import shellpack

    for names in shellpack.runs((root / "index.html").read_bytes()):
        yield shellpack.pack(names, lambda name: (root / name).read_bytes())[0]
    for path in sorted((root / "vendor" / "monaco").rglob("*")):
        if path.suffix in (".js", ".css") and path.stat().st_size >= _MIN:
            yield path.read_bytes()


def build(root: Path) -> None:
    """Compress the entry page's packs and large editor assets once per image."""
    import gzip
    import zstandard as zstd

    _DIRECTORY.mkdir(exist_ok=True)
    compressor = zstd.ZstdCompressor(level=19)
    for raw in _sources(root):
        if len(raw) < _MIN:
            continue
        for coding, data in (("zstd", compressor.compress(raw)), ("gzip", gzip.compress(raw, 9, mtime=0))):
            if len(data) >= len(raw):
                continue
            path = _asset(raw, coding)
            path.write_bytes(data)
            if read(raw, coding) != data:
                raise ValueError(f"Cannot read back {path.name}")


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
