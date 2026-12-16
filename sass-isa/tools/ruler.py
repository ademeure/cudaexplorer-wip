"""Assembler identity."""

import hashlib

import re

class RulerError(RuntimeError):
    """The ruler could not be established; never a warning: every number downstream would be
    unattributable."""

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def hashes_match(recorded, actual):
    """Registry values may be full or declared-prefix hashes, but two full digests must be equal:
    truncating the actual digest once resolved a typo as the superseded generation and accepted
    an unrelated digest."""
    if len(recorded) == 64 and len(actual) == 64:
        return recorded == actual  # Full digests: exact equality only.
    short, long_ = ((recorded, actual) if len(recorded) <= len(actual)
                    else (actual, recorded))
    return len(short) >= 16 and long_.startswith(short)

_FULL = re.compile(r"[0-9a-f]{64}")

GENERATIONS = {"source": {"sass": "727db681a04d46aa47079b387a90694cc684113cba7aed141f48f957561a8d90", "where": None}}
ACCEPTED = ("source",)


def binds(bound_sha, served_sha, kind="sass", arch=None):
    return isinstance(bound_sha, str) and bool(_FULL.fullmatch(bound_sha)) and bound_sha == served_sha


def inheritance(bound_sha, served_sha, kind="sass", arch=None):
    """A build cannot inherit proofs about another binary."""
    return None
