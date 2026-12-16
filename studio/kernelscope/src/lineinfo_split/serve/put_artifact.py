"""put_artifact: one dataset of an allowed .h5 file staged on KernelBox once, as an artifact a run binds
by its handle (``input.per_buffer {<buffer>: {artifact: <handle>}}``), so a check of many steps stops
sending a weight's bytes with every run.

The dataset is read as a run's h5 binding reads it (launch/inputs.py h5_dataset_bytes), as the bytes
of an ``elem`` buffer (the dataset's own element type unless asked), cut into 256 MiB shards and
staged content-addressed with kbox_client.stage_blob, which sends nothing KernelBox already holds.
A run's selection of a larger buffer is refused, as an h5 binding refuses it, and so is a dataset
whose stored bytes or buffer bytes pass the client's artifact cap, before it is read. Then the
manifest naming the shards (rsi_core.run_cubin_schema.artifact_manifest) is staged, each
shard is confirmed again (until the manifest is there, the shards are plain staged blobs), the
manifest is confirmed last (an eviction takes it before its shards), and the handle is the
manifest's sha256. KernelBox keeps each client's artifacts its own and evicts each
whole: past the client's ``blob_store_policy.staging_owner_max_bytes`` (1 GiB of artifacts, its
least recently used first), 72 h after its last use (a run that binds it renews it), or under the
store's 2 GiB limit, which takes the store's least recently used blobs, whichever client's; never
while a queued or running job names it. Its worker checks every shard's sha256 before it fills a
buffer (KernelBox's stage_blob help), so every run that binds an artifact reads and hashes all of
its bytes again.

The owner is the KernelBox client a call goes as, not the person. A serve sends a person as a
client of their own only where it runs per person (op_worker.per_person_ids), and even then only
the first 16 people on each lane worker (op_worker._op_client); everyone else goes as the serve and
shares its one staging directory and its 1 GiB. A put and a run that land on different workers can
go as different clients, and then the run answers that the artifact is not staged.

A serve that keeps nothing remote (a person's private workspace) refuses it here, and a KernelBox
without the binding (capability ``run_cubin_seed_artifact``: an older or storeless server, or a
person-tier token) refuses it before anything is read or sent. A public serve answers only the
page's own ops (page_surface.py), which this is not.
"""
from __future__ import annotations

import hashlib
import time
from typing import Tuple

from rsi_core import run_cubin_schema as _schema, serve_mode
from rsi_core.mcp import redact_urls
from rsi_core.run_cubin_schema import ARTIFACT_MANIFEST_MAX_BYTES, artifact_manifest

from .. import kbox_client
from ..abi import ELEM_BYTES
from ..kbox_client import KboxMcpError
from ..kbox_shapes import STORELESS_KEY
from ..launch.inputs import h5_dataset_bytes, h5_loads, run_selection_of, whole_rerun
from ..launch.roots import confined
from .validate import refuse

PUT_ARTIFACT_KEYS = frozenset({"h5", "dataset", "elem"})

# a dataset's own element type as a buffer's, by numpy's dtype name (bf16 has none: ask for it)
_ELEM_OF_DTYPE = {"float16": "f16", "float32": "f32", "float64": "f64", "int8": "i8", "uint8": "u8",
                  "int16": "i16", "uint16": "u16", "int32": "i32", "uint32": "u32",
                  "int64": "i64", "uint64": "u64"}

# what KernelBox keeps of one client's staged blobs when its server_status does not say
_OWNER_CAP_FALLBACK = 1 << 30


def _staging_off(caps: dict) -> Tuple[int, dict]:
    if not caps:
        return refuse(502, "kernelbox-mcp", "kbox_unreachable",
                      "KernelBox did not answer its capabilities, so nothing was read or sent",
                      hint="check status's kernelbox block, then call again")
    if caps.get(STORELESS_KEY):
        why = "it keeps no store (storeless)"
    elif not caps.get("stage_blob"):
        why = "it stages nothing for this caller (no staging store, or a person-tier token)"
    else:
        why = "it does not bind artifacts (capability run_cubin_seed_artifact): redeploy it"
    return refuse(409, "request", "artifact_staging_off", f"KernelBox cannot keep an artifact: {why}",
                  hint="bind the dataset itself: input.per_buffer {<buffer>: "
                       "{pattern: \"h5\", path, dataset}}")


def _dataset_size(rp: str, dataset: str) -> Tuple[int, str, int]:
    """``(values, numpy dtype name, bytes a value as stored)`` of ``dataset`` in ``rp``, read from
    its header alone."""
    import h5py
    from ..h5x import find_h5_dataset
    with h5py.File(rp, "r") as f:
        ds = find_h5_dataset(f, dataset)
        return int(ds.size), ds.dtype.name, int(ds.dtype.itemsize)


def _too_big(what: str, cap: int) -> Tuple[int, dict]:
    return refuse(413, "request", "artifact_too_big",
                  f"{what}, more than KernelBox keeps of one client's artifacts ({cap} bytes, "
                  "blob_store_policy.staging_owner_max_bytes)",
                  hint="bind a smaller dataset, or bind this one as {pattern: \"h5\", path, dataset}")


def _op_put_artifact(cfg, body: dict) -> Tuple[int, dict]:
    """Stage one dataset of an .h5 file on KernelBox once -> its handle."""
    t0 = time.monotonic()
    dataset, elem = body.get("dataset"), body.get("elem")
    if not isinstance(dataset, str) or not dataset:
        return refuse(400, "request", "bad_request", "'dataset' must be a non-empty string")
    if elem is not None and elem not in ELEM_BYTES:
        return refuse(400, "request", "bad_request",
                      f"'elem' must be one of {sorted(ELEM_BYTES)}: the buffer's element type")
    if serve_mode.remote_keep_nothing():
        return 403, dict(serve_mode.refusal(
            "put_artifact", "bind the dataset itself: {pattern: \"h5\", path, dataset}"),
            stage="request")
    caps = kbox_client.capabilities() or {}
    if not caps.get("run_cubin_seed_artifact"):
        return _staging_off(caps)
    policy = caps.get("blob_store_policy") or {}
    cap = int(policy.get("staging_owner_max_bytes") or _OWNER_CAP_FALLBACK)
    rp, err = confined(cfg, "h5", body.get("h5"))
    if err is not None:
        return err
    from ..h5x import NotFound, Refused
    try:
        values, dtype, itemsize = _dataset_size(rp, dataset)
    except NotFound as e:
        return refuse(404, "request", "not_found", f"'dataset': {e}")
    except Refused as e:
        return refuse(400, "request", "bad_request", f"'dataset': {e}")
    except (OSError, ImportError) as e:
        return refuse(400, "request", "bad_request", f"'h5': cannot read it as an .h5 file ({e})")
    elem = elem or _ELEM_OF_DTYPE.get(dtype)
    if elem is None:
        return refuse(400, "request", "bad_request",
                      f"dataset {dataset!r} is {dtype}, which names no buffer element type: "
                      f"say which with 'elem' (one of {sorted(ELEM_BYTES)})")
    size = values * ELEM_BYTES[elem] + ARTIFACT_MANIFEST_MAX_BYTES
    if size > cap:
        return _too_big(f"the artifact would be {size} bytes with its manifest", cap)
    if values * itemsize > cap:
        # the loader reads the whole dataset as stored before it converts it to the buffer's elem
        return _too_big(f"dataset {dataset!r} holds {values * itemsize} bytes as stored ({dtype}), "
                        f"which are read whole before they become {elem} values", cap)
    from . import h5_fetch
    info: dict = {}
    with h5_loads(inspect=False, fetch=h5_fetch):
        raw, values, err = h5_dataset_bytes(cfg, body.get("h5"), dataset, elem, "h5", info)
    if err is not None:
        return err
    whole = run_selection_of(info, values)
    if whole is not None:
        # a run's selection of a larger buffer is not that buffer, which an artifact of it would
        # fill only in part, zero-padded: an h5 binding refuses it too (launch/inputs.py)
        return refuse(400, "request", "h5_count_mismatch",
                      f"dataset {dataset!r} is a run's selection, {values} of its {whole} values, "
                      "not the whole buffer. " + whole_rerun(info, whole, "the run that wrote it",
                                                              "put that run's .h5"))
    if not raw:
        return refuse(400, "request", "bad_request", f"dataset {dataset!r} holds no values")
    if len(raw) + ARTIFACT_MANIFEST_MAX_BYTES > cap:    # a run file's whole buffer, paged home
        return _too_big(f"the artifact would be {len(raw) + ARTIFACT_MANIFEST_MAX_BYTES} bytes "
                        "with its manifest", cap)
    step = _schema.ARTIFACT_SHARD_BYTES         # read here, so a test can shrink it
    offsets = range(0, len(raw), step)
    shards = [(hashlib.sha256(raw[o:o + step]).hexdigest(), min(step, len(raw) - o))
              for o in offsets]
    if len({sha for sha, _n in shards}) < len(shards):
        # a manifest lists each shard once, so a bind never reads more than is staged
        return refuse(400, "request", "bad_request",
                      f"dataset {dataset!r} repeats a whole {step}-byte piece of its bytes, and an "
                      "artifact lists each shard once",
                      hint="bind it as {pattern: \"h5\", path, dataset}")
    manifest = artifact_manifest(shards, elem=elem)
    handle = hashlib.sha256(manifest).hexdigest()

    def stage(sha: str, data: bytes) -> None:
        kbox_client.forget_staged(sha)          # past the memo: KernelBox's status renews its age
        kbox_client.stage_blob(data, sha256=sha)

    try:
        for (sha, _n), o in zip(shards, offsets):
            stage(sha, raw[o:o + step])
        stage(handle, manifest)
        # Until the manifest is staged its shards are plain staged blobs, which the store-wide
        # limit may take as any other; confirmed again after it (and sent again if one went),
        # the handle names a whole artifact.
        for (sha, _n), o in zip(shards, offsets):
            stage(sha, raw[o:o + step])
        # A shard sent again runs KernelBox's sweep, which may take the manifest and keep that
        # shard when another of this client's manifests names it, and another client's upload may
        # take the whole artifact. An eviction takes a manifest before its shards, so a manifest
        # still there names shards that were all there after it.
        gone = not kbox_client.call_throttled("stage_blob_status", {"sha256": handle}).get("staged")
    except KboxMcpError as e:
        return 502, dict(redact_urls(e.to_payload()),
                         code=getattr(e, "code", None) or "artifact_stage_failed")
    if gone:
        kbox_client.forget_staged(handle)
        return refuse(503, "kernelbox-mcp", "artifact_evicted",
                      "KernelBox's staging store evicted the artifact as it was put, so no handle "
                      "names it: the store is over its limit with blobs that queued or running "
                      "jobs hold and uploads in flight",
                      hint="put it again once those jobs finish")
    return 200, {"ok": True, "stage": "done", "artifact": handle, "elem": elem, "values": values,
                 "bytes": len(raw), "shards": len(shards), "dataset": dataset,
                 "store_id": policy.get("store_id"),
                 "input": {"artifact": handle},
                 "next": "run {..., input: {per_buffer: {<buffer>: {artifact: <this handle>}}}}: "
                         "KernelBox fills the buffer from it, zero-padded, while it keeps it (72 h "
                         "after its last run, within this client's newest 1 GiB of artifacts and "
                         "the store's 2 GiB, every client's together); put it again when a run "
                         "says it is not staged",
                 "elapsed_ms": int((time.monotonic() - t0) * 1000)}
