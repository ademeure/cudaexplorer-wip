"""Neutral inline binary codec; callers own envelopes, limits and refusals."""
import base64
import zlib


def encode_bytes(raw: bytes, *, compressed: bool = False, level: int = 6) -> str:
    """The inline binary wire: base64, optionally compressed at the caller's zlib level."""
    return base64.b64encode(zlib.compress(raw, level) if compressed else raw).decode()


def decode_bytes(data, *, encoding=None, max_bytes=None, validate=False) -> bytes:
    """Decode inline wire bytes; enforce a caller's protocol byte ceiling."""
    raw = base64.b64decode(data, validate=validate)
    if encoding == "zlib+b64":
        if max_bytes is None:
            return zlib.decompress(raw)
        decoder = zlib.decompressobj()
        raw = decoder.decompress(raw, max_bytes + 1)
        if len(raw) <= max_bytes and not decoder.eof:
            raise zlib.error("incomplete or truncated compressed stream")
    if max_bytes is not None and len(raw) > max_bytes:
        raise ValueError(f"decoded payload exceeds {max_bytes} bytes")
    return raw
