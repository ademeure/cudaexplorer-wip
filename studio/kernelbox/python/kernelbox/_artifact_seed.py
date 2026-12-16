"""The ``{"artifact": <sha256>}`` output seed: a weight staged once, bound on the worker.

KernelScope's put_artifact stages a weight as shards, each a staged blob of at most 256 MiB, and a
manifest that lists them (rsi_core.run_cubin_schema.artifact_manifest), and gives the manifest's
sha256 as the artifact's handle. A run names the handle instead of sending the bytes again. The
router moves it into the caller's own staging directory, as it moves every staged name
(staging_owner.scope_artifact), so one client's handle never reaches another client's blobs. That
one field, an output's ``seed``, is the only place a worker reads an artifact from: anywhere else
(an expected, a profile's buffer) it is refused by name (:func:`refuse_elsewhere`), because no
router scoped it there and the worker cannot tell one client's directory from another's. A GPU
container whose mount lacks the manifest or a shard reloads the task store first
(:func:`staged_paths`, _modal_committer._reload_refs). The worker then reads the manifest and every
shard, holds the manifest to the handle, its element type to the buffer's and each shard to its
sha256, and fills the buffer with their bytes in order, zero-padded past them as a file seed is.
Every bind reads and hashes the whole artifact again; a manifest lists each shard once, so that is
never more than the bytes staged.

KernelBox keeps an artifact apart from other staged blobs: a blob is an artifact's when a manifest
in its own directory names it, and an artifact counts toward its client's 1 GiB, expires 72 h
after its last use and is evicted whole, the manifest first (mcp/tools/blobs.py). A run that binds
the handle is a use: its dispatch renews the manifest's and every shard's age, as a
stage_blob_status hit renews one blob's (blobs.renew). While a job that names the handle is queued
or running, the router holds the manifest and every shard it lists from eviction (blobs.hold).

Torch-free, so the router checks a seed in the worker's words."""
from __future__ import annotations

import hashlib
import json
import os

from rsi_core.run_cubin_schema import (ARTIFACT_MANIFEST_MAX_BYTES, SHA256_HEX_RE,
                                       parse_artifact_manifest)

from .staging_owner import OWNED_BLOB_RE

#: the keys an artifact seed takes: the handle, the element type the caller expects, and the NaN
#: and Inf edits every seed takes
SEED_KEYS = frozenset({"artifact", "elem", "nonfinite"})
_GONE = ("is not staged by this client (expired 72 h after its last use, removed to keep the "
         "client's artifacts under its cap or the staging store under its limit, or never put); "
         "put the artifact again with put_artifact")


def check_seed(seed: dict, *, elem, label: str) -> dict:
    """An artifact seed, as the client sends it (a handle) or as the router passes it on (its
    owner's path), on an output whose spec names the element ``elem`` (short spelled, or None) ->
    the seed with the buffer's element type, to which the worker holds the manifest's. That is the
    seed's own ``elem`` when it names one as wide as the spec's (bf16 riding an int16 spec, as
    KernelScope sends it), else the spec's."""
    unknown = sorted(set(seed) - SEED_KEYS)
    if unknown:
        raise ValueError(f"{label}: an artifact seed takes only artifact and elem (and nonfinite), "
                         f"not {unknown}: the handle names all of its bytes")
    value = seed.get("artifact")
    if not (isinstance(value, str) and (SHA256_HEX_RE.fullmatch(value)
                                        or OWNED_BLOB_RE.fullmatch(value))):
        raise ValueError(f"{label}.artifact must be the handle put_artifact gave, 64 lowercase hex "
                         f"digits, got {str(value)[:80]!r}")
    from kerneltools.run_echoes import ELEM_BYTES
    named = seed.get("elem")
    if named is not None and named not in ELEM_BYTES:
        raise ValueError(f"{label}.elem must be the buffer's element type, one of "
                         f"{sorted(ELEM_BYTES)}, got {str(named)[:40]!r}")
    if named is not None and elem is not None and ELEM_BYTES[named] != ELEM_BYTES[elem]:
        raise ValueError(f"{label}.elem {named} is {ELEM_BYTES[named]} bytes an element and the "
                         f"output's spec holds {elem}, {ELEM_BYTES[elem]} bytes: an artifact fills "
                         "only a buffer of its own element type")
    buffer = named or elem
    if buffer is None:
        raise ValueError(f"{label}: an artifact fills a buffer of one element type, and neither "
                         "the seed's elem nor the output's spec names it: give the spec one, such "
                         "as 'bfloat16;n=4096'")
    return dict(seed, elem=buffer)


def refuse_elsewhere(label: str) -> None:
    """Refuse an ``artifact`` named anywhere but an output's seed: the router points only that
    field at its caller's own staging directory, so read anywhere else it could name another
    client's."""
    raise ValueError(f"{label}.artifact: only an output's seed binds an artifact "
                     "(outputs[i].seed = {artifact: <handle>}); send this one inline, as a pattern "
                     "or as a staged file")


def _shard_paths(manifest_path: str, manifest: dict) -> list:
    """The staged path of each shard: beside the manifest, in its owner's directory."""
    own = OWNED_BLOB_RE.fullmatch(manifest_path).group(1)
    return [f"staging/{own}/blob-{s['sha256']}.bin" for s in manifest["shards"]]


def shard_names(file: str) -> list:
    """The blob names (``blob-<sha256>.bin``) of the shards the artifact manifest in ``file`` lists,
    in order; none when ``file`` is not there or holds no manifest. A manifest is a JSON object,
    so the first byte rules out most blobs unread."""
    try:
        with open(file, "rb") as fh:
            raw = fh.read(1)
            if raw not in (b"{", b" ", b"\t", b"\n", b"\r"):
                return []
            manifest = parse_artifact_manifest(raw + fh.read(ARTIFACT_MANIFEST_MAX_BYTES))
    except (OSError, ValueError):
        return []
    return [f"blob-{s['sha256']}.bin" for s in manifest["shards"]]


def manifest_shards(path: str, mount: str) -> list:
    """The staged paths of the shards the manifest at staged ``path`` lists, beside it in its
    owner's directory, read on a mount at ``mount``; none when it is not there or is no
    manifest."""
    return [f"{os.path.dirname(path)}/{name}" for name in shard_names(os.path.join(mount, path))]


def staged_paths(payload_json: str, mount: str) -> list:
    """Every staged path the artifact seeds of the run payload in ``payload_json`` read on a mount
    at ``mount``: each one's manifest, named by an output's ``seed.artifact``, the one field the
    router scopes and the worker reads, and the shards of each manifest the mount shows. No other
    field counts, so the reload a payload causes tells it nothing of another client's files. A
    manifest that is not there, or that cannot be read, stands for itself, so a reload still comes
    first."""
    if '"artifact"' not in payload_json:
        return []
    try:
        payload = json.loads(payload_json)
    except (ValueError, RecursionError):
        return []
    outputs = payload.get("outputs") if isinstance(payload, dict) else None
    out = []
    for o in outputs if isinstance(outputs, list) else ():
        seed = o.get("seed") if isinstance(o, dict) else None
        path = seed.get("artifact") if isinstance(seed, dict) else None
        if isinstance(path, str) and OWNED_BLOB_RE.fullmatch(path):
            out.append(path)
            out.extend(manifest_shards(path, mount))
    return out


def _root() -> str:
    from .one_off_eval import _FILE_INPUT_DEFAULT_ROOT, _FILE_INPUT_ROOT_ENV
    return os.environ.get(_FILE_INPUT_ROOT_ENV) or _FILE_INPUT_DEFAULT_ROOT


def _staged(path: str, *, label: str, what: str) -> str:
    """The real path of staged ``path``, confined to staging/ (one_off_eval's gate), refused in
    the artifact's words when it is not there."""
    from .one_off_eval import _resolve_file_input_path
    if not os.path.isfile(os.path.join(_root(), path)):
        raise ValueError(f"{label}.artifact: {what} {_GONE}")
    return _resolve_file_input_path(path, label=label, field="artifact")


def _read_exact(fh, dst) -> int:
    got = 0
    while got < len(dst):
        n = fh.readinto(dst[got:])
        if not n:
            break
        got += n
    return got


def artifact_bytes(seed: dict, *, nbytes: int, label: str):
    """(the buffer's start bytes, echo) of an artifact seed the router scoped: a bytearray of
    ``nbytes``, the shards' bytes in order and zeros past them."""
    path = seed.get("artifact")
    if not (isinstance(path, str) and OWNED_BLOB_RE.fullmatch(path)):
        raise ValueError(f"{label}.artifact reached the worker as {str(path)[:80]!r}, not its "
                         "owner's staged path: an artifact binds only through the KernelBox MCP "
                         "server, which names the caller's own staging directory")
    handle = OWNED_BLOB_RE.fullmatch(path).group(2)[5:69]
    short = f"{handle[:16]}…"
    # the buffer's element type, which the worker's own check of its outputs filled in from the
    # output's spec (check_seed)
    want = seed.get("elem")
    if want is None:
        raise ValueError(f"{label}.artifact {short} reached the worker with no element type: its "
                         "output's spec must name the buffer's")
    with open(_staged(path, label=label, what=f"artifact {short}"), "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        if size > ARTIFACT_MANIFEST_MAX_BYTES:
            raise ValueError(f"{label}.artifact {short} names a staged blob of {size} bytes, which "
                             f"is no artifact's manifest (at most {ARTIFACT_MANIFEST_MAX_BYTES} "
                             "bytes): name the handle put_artifact gave")
        raw = fh.read(ARTIFACT_MANIFEST_MAX_BYTES + 1)
    if hashlib.sha256(raw).hexdigest() != handle:
        raise ValueError(f"{label}.artifact {short}: its manifest's bytes do not hash to its "
                         "handle (changed or damaged on the volume); put the artifact again")
    man = parse_artifact_manifest(raw, where=f"{label}.artifact {short}")
    if man["elem"] is not None and want != man["elem"]:
        raise ValueError(f"{label}.artifact {short} holds {man['elem']} values and the buffer is "
                         f"{want}: put the dataset again with elem {want!r}")
    if man["bytes"] > nbytes:
        raise ValueError(f"{label}.artifact {short} is {man['bytes']} bytes and the buffer holds "
                         f"{nbytes}: raise the buffer's count, or bind it to a larger buffer")
    paths = _shard_paths(path, man)
    buf = bytearray(nbytes)
    view = memoryview(buf)
    off = 0
    for i, (shard, spath) in enumerate(zip(man["shards"], paths)):
        what = f"shard {i} of {len(paths)} of artifact {short}"
        n = shard["bytes"]
        with open(_staged(spath, label=label, what=what), "rb") as fh:
            got = _read_exact(fh, view[off:off + n])
            extra = fh.read(1)
        if got != n or extra or hashlib.sha256(view[off:off + n]).hexdigest() != shard["sha256"]:
            raise ValueError(f"{label}.artifact: {what} does not hold the bytes its sha256 names "
                             "(changed or damaged on the volume); put the artifact again")
        off += n
    return buf, {"source": "artifact", "artifact": handle, "bytes": man["bytes"]}
