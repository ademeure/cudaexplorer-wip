"""File and directory names built from kernel symbols, which may exceed the 255-byte component limit:
stems over STEM_MAX become STEM_PREFIX bytes, ``_`` and an FNV-1a hash of the full symbol. Twin of
cudaparsers' kernel_file_stem (same golden values)."""
from __future__ import annotations

#: a stem longer than this many UTF-8 bytes is capped; suffixes such as
#: ``.bin``, ``.ktime-plan.json`` or temp names still fit under 255
STEM_MAX = 128
#: bytes of the stem a capped name keeps before ``_<hash8>``
STEM_PREFIX = 80

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK64 = 0xFFFFFFFFFFFFFFFF


def fnv1a64(data: bytes) -> int:
    """FNV-1a 64 of ``data`` (the twin of cudaparsers' ``toolchain::fnv1a``)."""
    h = _FNV_OFFSET
    for b in data:
        h = ((h ^ b) * _FNV_PRIME) & _MASK64
    return h


def symbol_hash8(name: str) -> str:
    """8 hex digits naming ``name``: the low 32 bits of its FNV-1a 64."""
    return f"{fnv1a64(name.encode('utf-8')) & 0xFFFFFFFF:08x}"


def cap_stem(stem: str, key: str | None = None, *, max_bytes: int = STEM_MAX,
             prefix: int = STEM_PREFIX) -> str:
    """stem when it fits in max_bytes, else its first prefix bytes, ``_`` and symbol_hash8(key);
    key defaults to stem."""
    raw = stem.encode("utf-8")
    if len(raw) <= max_bytes:
        return stem
    head = raw[:prefix].decode("utf-8", errors="ignore")
    return f"{head}_{symbol_hash8(stem if key is None else key)}"


def sanitize(name: str) -> str:
    """``cuda-edit dump``'s sanitizer: every character that is not alphanumeric, ``_``, ``.`` or
    ``-`` becomes ``_``."""
    return "".join(c if (c.isalnum() or c in "_.-") else "_" for c in name)


def kernel_file_stem(name: str) -> str:
    """The stem ``cuda-edit dump`` gives kernel ``name``'s files: the capped sanitized name, hashed
    over the full symbol."""
    return cap_stem(sanitize(name), name)
