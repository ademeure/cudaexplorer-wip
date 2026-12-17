"""Whose staged blob a path names.

The staging store is content-addressed, so before this a sha256 was all anyone needed to read a
blob another client uploaded, and ``stage_blob_status`` told anyone whether given content was
there. Now every blob a client stages lives in a directory of its own, ``staging/own-<tag>/``,
where the tag is a hash of the client key (``auth._client_key``: the token's agent, and its
sub-client when it names one). A client still names a blob as ``staging/blob-<sha256>.bin``,
exactly as ``stage_blob`` and ``promote_blob`` give it, and the server resolves that name inside
the caller's own directory, so another client's copy of the same content is never found.

What the key separates. Two tokens never see each other's blobs. The sub-clients of one token
are kept apart as the token's other stores keep them (MCP_AUTH.md): the X-Kbox-Client header is
the token holder's to choose, so whoever holds the token can name any of its sub-clients, and a
request without the header has a directory of its own, the token's bare one.

Handing a blob on. ``share_blob`` copies a blob its client staged to
``staging/share-<nonce>/blob-<sha256>.bin``, where the nonce is 128 bits of an HMAC of the store's
secret, the client key and the sha256 (:func:`share_dir`), so the path is the capability, as a
``returns/`` name's nonce is: anyone the path is given to can run on it or fetch it, and nobody can
find it without it. The name is stable, not random: one client sharing one blob again gets the
same path and copy back, renewed, so a path once given out cannot be revoked while its owner keeps
sharing that blob; it goes only when the copy ages out of the staging cache. KernelScope hands the
cubins and staged seeds of an item it exports for an agent to run this way.

The tag is not a secret and needs not be one: a caller can never name an owner directory but its
own. A run item that names ``staging/own-<tag>/...`` for another tag is refused, and the router
rewrites every blob name a run item carries before the GPU worker sees it (:func:`scope_path`).
Files an operator put at the top of ``staging/`` under other names (``modal volume put``) keep
their names and stay readable by every standard token, as before. Blobs staged before this change
at the top of ``staging/`` are no longer reachable by name, and expire with the store's TTL.

Torch-free and free of the MCP server, so the GPU worker (one_off_eval) and the Modal committer
read the same names."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets

_TAG_INFO = b"kernelbox/staging-owner\0"
_SHARE_INFO = b"kernelbox/staging-share\0"
#: an owner directory's name: "own-" and 32 hex digits (128 bits) of a hash of the client key
OWN_DIR_RE = re.compile(r"own-[0-9a-f]{32}")
#: a shared copy's directory: "share-" and 32 hex digits nobody can guess (share_dir), its capability
SHARE_DIR_RE = re.compile(r"share-[0-9a-f]{32}")
#: a blob path as clients name it, as the server stores it in an owner directory, and a shared copy
PUBLIC_BLOB_RE = re.compile(r"staging/(blob-[0-9a-f]{64}\.bin)")
OWNED_BLOB_RE = re.compile(r"staging/(own-[0-9a-f]{32})/(blob-[0-9a-f]{64}\.bin)")
SHARED_BLOB_RE = re.compile(r"staging/(share-[0-9a-f]{32})/(blob-[0-9a-f]{64}\.bin)")
#: the prefixes of the directories the server makes; any other spelling of one is refused
_SERVER_DIRS = ("own-", "share-")


def owner_dir(key: str) -> str:
    """The name of ``key``'s directory under ``staging/``."""
    return "own-" + hashlib.sha256(_TAG_INFO + key.encode("utf-8", "replace")).hexdigest()[:32]


def share_dir(secret: str | None, key: str, sha256: str) -> str:
    """A shared copy's directory name: 128 bits nobody can guess. Keyed by the store's own random
    secret (read once by blobs.init_staging_store), it is the same for one client's every share of
    one blob, so sharing again reuses the copy instead of making another; without a secret, random."""
    if not secret:
        return "share-" + secrets.token_hex(16)
    mac = hmac.new(secret.encode("utf-8"), _SHARE_INFO + key.encode("utf-8", "replace")
                   + b"\0" + sha256.encode("ascii"), hashlib.sha256)
    return "share-" + mac.hexdigest()[:32]


def public_path(path: str) -> str:
    """The name a client gave for a path the router scoped: ``staging/own-<tag>/blob-<sha>.bin``
    reads ``staging/blob-<sha>.bin``, so a refusal names what the client sent (KernelScope's
    re-stage reads that form, mcp_dispatch._STALE_STAGED_RE). Any other path is returned as is."""
    m = OWNED_BLOB_RE.fullmatch(path) if isinstance(path, str) else None
    return f"staging/{m.group(2)}" if m else path


def is_blob_name(path) -> bool:
    """Whether ``path`` names a staged blob as a client may (its own, or a shared copy), so a
    miss means stage it again, not put a file on the volume."""
    return isinstance(path, str) and bool(
        PUBLIC_BLOB_RE.fullmatch(path) or SHARED_BLOB_RE.fullmatch(path))


def staged_fields(payload):
    """``(the dict, its key, where)`` of every field of a run_cubin@1 or ncu_profile@1 payload that
    names a staged path: a cubin's ``file``, a file input's ``path``, an output's seed or expected
    ``file``, and an artifact seed's handle. These are the fields the router points at its caller's
    own directory (mcp/ephemeral_stores.py), so a staged path anywhere else in a payload may name
    another client's blob. ``where`` is the field's place in the payload, as ``cubins[0].file``."""
    def dicts(seq):
        return [(i, x) for i, x in enumerate(seq or ()) if isinstance(x, dict)]
    if not isinstance(payload, dict):
        return
    for j, c in dicts(payload.get("cubins_b64")):
        if "file" in c:
            yield c, "file", f"cubins[{j}].file"
    for j, s in dicts(payload.get("inputs")):
        if str(s.get("distribution", "")).lower() == "file" and "path" in s:
            yield s, "path", f"inputs[{j}].path"
    for j, o in dicts(payload.get("outputs")):
        for name in ("seed", "expected"):
            spec = o.get(name)
            if isinstance(spec, dict) and spec.get("file") is not None:
                yield spec, "file", f"outputs[{j}].{name}.file"
        seed = o.get("seed")
        if isinstance(seed, dict) and seed.get("artifact") is not None:
            yield seed, "artifact", f"outputs[{j}].seed.artifact"


def scope_artifact(value, key: str, label: str):
    """The staged path of the manifest an ``{"artifact"}`` seed names, as ``key`` (kernelbox/
    _artifact_seed.py): the handle, 64 lowercase hex digits, moves into ``key``'s own directory, and
    a path already there stays. An artifact is its owner's alone, so a shared copy and another
    owner's directory never name one. A value that is no string is left for the validators."""
    if not isinstance(value, str):
        return value
    if re.fullmatch(r"[0-9a-f]{64}", value):
        return f"staging/{owner_dir(key)}/blob-{value}.bin"
    m = OWNED_BLOB_RE.fullmatch(value)
    if m is None or m.group(1) != owner_dir(key):
        raise ValueError(f"{label} must be the handle put_artifact gave, 64 lowercase hex digits; "
                         "an artifact resolves only in its owner's own staging directory")
    return value


def scope_path(path, key: str, label: str):
    """The path the worker reads for a staged path a run item names, as ``key``: a blob name moves
    into ``key``'s own directory, a path into that directory or a shared copy stays, a path into
    any other owner directory refuses, and a name that is not a blob's (an operator's file) stays.
    The owner directory's prefix (the second part) is matched in any case, because a worker's file
    system may ignore it. Any other spelling is left as it is for the validators: a path whose first
    part is not exactly ``staging``, or that holds an empty, ``.`` or ``..`` part, is refused by
    one_off_eval.check_staged_path at the router and again in the worker before it reads anything,
    and so is a value that is not a string."""
    if not isinstance(path, str):
        return path
    parts = path.split("/")
    if len(parts) < 2 or parts[0] != "staging":
        return path
    if PUBLIC_BLOB_RE.fullmatch(path):
        return f"staging/{owner_dir(key)}/{parts[1]}"
    if SHARED_BLOB_RE.fullmatch(path):
        return path
    if parts[1].lower().startswith(_SERVER_DIRS) and parts[1] != owner_dir(key):
        raise ValueError(
            f"{label} names another client's staging directory ({parts[1]}); name a blob as "
            "stage_blob or promote_blob gave it, staging/blob-<sha256>.bin, or a shared copy as "
            "share_blob gave it")
    if parts[1].lower().startswith("blob-") and len(parts) == 2:
        raise ValueError(
            f"{label} {path!r} is not a staged blob's name: write it as stage_blob gave it, "
            "staging/blob-<sha256>.bin with the sha256 in lowercase hex")
    return path
