"""Digests that name their algorithm, ``"<alg>:<hex>"`` (sha256 or blake3), and the readers of the
seed-fill records that carry them, old bare-sha256 keys included. blake3 is imported on first use."""
from __future__ import annotations

import hashlib
import re
from typing import Iterable, Optional, Tuple

__all__ = ["ALGS", "SPEED_ORDER", "available", "blake3_available", "preferred",
           "parse", "is_digest", "make", "from_sha256", "sha256_hex",
           "hasher", "of_bytes", "of_chunks", "of_zeros", "recipe_digest", "recipe_wire",
           "row_digest", "echo_digest", "unavailable_words"]

#: the algorithms a digest may name
ALGS = ("sha256", "blake3")
#: fastest first: what :func:`preferred` picks among those both sides have
SPEED_ORDER = ("blake3", "sha256")
_HEX = re.compile(r"[0-9a-f]{64}")
_DIGEST = re.compile(r"(sha256|blake3):([0-9a-f]{64})")

_BLAKE3 = []                        # [module or None], once imported


def blake3_module():
    if not _BLAKE3:
        try:
            import blake3            # noqa: PLC0415 -- optional, lazy
        except Exception:            # noqa: BLE001 -- absent or broken: no blake3
            blake3 = None
        _BLAKE3.append(blake3)
    return _BLAKE3[0]


def blake3_available() -> bool:
    return blake3_module() is not None


def available() -> Tuple[str, ...]:
    """The algorithms this process can compute, in :data:`ALGS` order."""
    return ("sha256", "blake3") if blake3_module() is not None else ("sha256",)


def preferred(peer: Optional[Iterable[str]] = None) -> Optional[str]:
    """The fastest algorithm this process can compute that peer also lists (None = any), or None."""
    mine = available()
    theirs = None if peer is None else {str(a) for a in peer}
    for alg in SPEED_ORDER:
        if alg in mine and (theirs is None or alg in theirs):
            return alg
    return None


def unavailable_words(alg: str) -> str:
    """Why this process cannot compute ``alg``."""
    if alg == "blake3":
        return ("the blake3 package is not installed in this Python "
                "(pip install blake3)")
    return f"{alg!r} is not a digest algorithm (known: {list(ALGS)})"


def parse(text) -> Tuple[str, str]:
    """``(alg, hex)`` of a digest string; ValueError in words otherwise."""
    m = _DIGEST.fullmatch(text) if isinstance(text, str) else None
    if m is None:
        raise ValueError(f"{str(text)[:90]!r} is not a digest: one string "
                         f"'<alg>:<64 lowercase hex>' with alg in {list(ALGS)}")
    return m.group(1), m.group(2)


def is_digest(text) -> bool:
    return isinstance(text, str) and _DIGEST.fullmatch(text) is not None


def make(alg: str, hexdigest: str) -> str:
    return f"{alg}:{hexdigest}"


def from_sha256(hexdigest: str) -> str:
    """The digest of an old record's bare sha256 hex."""
    h = hexdigest.lower() if isinstance(hexdigest, str) else hexdigest
    if not isinstance(h, str) or _HEX.fullmatch(h) is None:
        raise ValueError(f"{str(hexdigest)[:90]!r} is not a sha256 "
                         "(64 hex digits)")
    return "sha256:" + h


def sha256_hex(digest: str) -> Optional[str]:
    """The bare hex of a sha256 digest, None for another algorithm."""
    alg, h = parse(digest)
    return h if alg == "sha256" else None


class _Hasher:
    def __init__(self, alg: str):
        if alg == "sha256":
            self._h = hashlib.sha256()
        elif alg == "blake3":
            mod = blake3_module()
            if mod is None:
                raise ValueError("cannot compute a blake3 digest: "
                                 + unavailable_words("blake3"))
            self._h = mod.blake3(max_threads=mod.blake3.AUTO)
        else:
            raise ValueError(unavailable_words(alg))
        self.alg = alg

    def update(self, data) -> "_Hasher":
        self._h.update(data)
        return self

    def hexdigest(self) -> str:
        return self._h.hexdigest()

    def digest(self) -> str:
        return f"{self.alg}:{self._h.hexdigest()}"


def hasher(alg: str) -> _Hasher:
    return _Hasher(alg)


def of_bytes(data, alg: str) -> str:
    return _Hasher(alg).update(data).digest()


def of_chunks(chunks: Iterable, alg: str) -> str:
    h = _Hasher(alg)
    for c in chunks:
        h.update(c)
    return h.digest()


def of_zeros(nbytes: int, alg: str) -> str:
    """The digest of ``nbytes`` zero bytes, in bounded memory (a zero fill's recorded digest is
    checked against it before the zero shortcut)."""
    h = _Hasher(alg)
    block = bytes(min(int(nbytes), 1 << 22))
    left = int(nbytes)
    while left > 0:
        n = min(left, len(block))
        h.update(memoryview(block)[:n])
        left -= n
    return h.digest()


def recipe_digest(spec: dict) -> Optional[str]:
    """The digest a seed recipe asks for (``digest``, else the old ``sha256``), or None. A present
    but malformed key, or both keys, raises ValueError."""
    has_d, has_s = "digest" in spec, "sha256" in spec
    if has_d and has_s:
        raise ValueError("a recipe states one digest: both 'digest' and "
                         "'sha256' are set")
    if has_d:
        parse(spec["digest"])
        return spec["digest"]
    if has_s:
        s = spec["sha256"]
        if not isinstance(s, str) or _HEX.fullmatch(s.lower()) is None:
            raise ValueError(f"recipe 'sha256' {str(s)[:90]!r} is not 64 hex "
                             "digits (a digest that names its algorithm "
                             "rides on 'digest')")
        return "sha256:" + s.lower()
    return None


def recipe_wire(digest: str) -> dict:
    """The recipe key(s) carrying digest: sha256 on the old key, so every worker checks it; another
    algorithm on ``digest``."""
    alg, h = parse(digest)
    return {"sha256": h} if alg == "sha256" else {"digest": digest}


def row_digest(row: dict) -> Optional[str]:
    """A plan row's fill digest (``fill_digest``, else ``fill_sha256``), or None; malformed or
    disagreeing keys raise ValueError."""
    has_d, has_s = "fill_digest" in row, "fill_sha256" in row
    if has_d:
        d = row["fill_digest"]
        try:
            parse(d)
        except ValueError as e:
            raise ValueError(f"fill_digest: {e}") from None
        if has_s and from_sha256(row["fill_sha256"]) != d:
            raise ValueError("the row's fill_digest and fill_sha256 disagree")
        return d
    if has_s:
        try:
            return from_sha256(row["fill_sha256"])
        except ValueError as e:
            raise ValueError(f"fill_sha256: {e}") from None
    return None


def echo_digest(echo) -> Optional[str]:
    """The digest a worker's seed echo names, or None (also for a malformed or contradictory one)."""
    if not isinstance(echo, dict):
        return None
    d, s = echo.get("digest"), echo.get("sha256")
    if d is not None:
        if not is_digest(d):
            return None
        if s is not None and ("sha256:" + str(s)) != d:
            return None
        return d
    if isinstance(s, str) and _HEX.fullmatch(s):
        return "sha256:" + s
    return None
