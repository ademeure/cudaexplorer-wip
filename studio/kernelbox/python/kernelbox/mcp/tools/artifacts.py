"""The artifact store (opaque ids, owner-gated, in a server-configured
directory: not a filesystem API) and the artifact_* tools.

On Modal the directory is on the task-store volume, so every file operation runs inside the
task-store gate and every commit outside it (kernelbox/volume_gate.py), and the tools
that may wait there run off the event loop."""
import json
import os
import re
import time
import uuid
from pathlib import Path

from rsi_core.io import atomic_write_bytes, sweep_temps

from kernelbox.mcp import auth
from kernelbox.mcp import ephemeral_stores
from kernelbox.mcp.tools.registry import tool
from kernelbox.volume_gate import GATE


_MAX_ARTIFACT_BYTES = 32 * 1024 * 1024
_MAX_ARTIFACT_READ_BYTES = 4 * 1024 * 1024
_ARTIFACT_ID_RE = re.compile(r"^[0-9a-f]{24}$")
_MAX_ARTIFACT_RAW_CACHE_ITEMS = 128
# The router holds at most this much of the cache's bytes: 128 artifacts of up to 32 MiB (72 MiB for an NCU
# report) could otherwise take more than its 2 GiB.
_MAX_ARTIFACT_RAW_CACHE_BYTES = 256 * 1024 * 1024
# The meta cache revalidates by a fresh stat: a rewrite (tmp + os.replace)
# gets a new inode even inside one mtime tick, so eviction is always safe.
_MAX_ARTIFACT_META_CACHE_ITEMS = 4096
#: A temp file this old is a killed writer's: a live one renames within a second.
_TEMP_MAX_AGE_S = 3600
#: How long artifact_list reads in one gate entry: a reload or a commit that queues behind it
#: holds back every other request's file work until the entry ends.
_LIST_BATCH_S = 0.25


#: errors.md quotes the first clause; keep it as the prefix
_STORE_OFF = ("MCP artifact store is not configured: this server has no "
              "artifact directory, so the artifact_* tools are off "
              "(server_status().artifact_store.enabled is false)")


def _short(value, limit: int = 80) -> str:
    r = repr(value)
    return r if len(r) <= limit else r[:limit - 1] + "…"


def init_artifact_store(st, path: str | os.PathLike | None,
                         post_write_hook=None) -> None:
    if not path:
        st.artifact_dir = None
        st.artifact_post_write_hook = None
    else:
        with GATE.inside():
            root = Path(path).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            # the temp file of a writer killed before its rename has a random name nothing reuses
            sweep_temps(root, older_than_s=_TEMP_MAX_AGE_S)
        st.artifact_dir = root
        st.artifact_post_write_hook = post_write_hook
    with st.artifact_cache_lock:
        st.artifact_raw_cache.clear()
        st.artifact_meta_cache.clear()


def _artifact_path(st, artifact_id: str) -> Path:
    if not isinstance(artifact_id, str) or not _ARTIFACT_ID_RE.fullmatch(
            artifact_id):
        raise ValueError("artifact_id must be a 24-character hex string, "
                         f"got {_short(artifact_id)}; copy the 'id' from "
                         "artifact_list or from the tool that stored it")
    if st.artifact_dir is None:
        raise RuntimeError(_STORE_OFF)
    # resolved inside the caller's gate entry: a missing mount would resolve no link
    path = (st.artifact_dir / f"{artifact_id}.json").resolve()
    root = st.artifact_dir.resolve()
    if path.parent != root:
        raise PermissionError("artifact_id resolves outside the artifact "
                              "store; use an id from artifact_list")
    return path


def _artifact_visible(meta: dict) -> bool:
    if auth._is_admin():
        return True
    owner = str(meta.get("owner") or "")
    me = auth.agent_id_var.get()
    return owner == me


def _artifact_cache_put(st, artifact_id: str, raw: bytes) -> None:
    """Cache ``raw`` only while its file is there: a delete holds artifact_cache_lock across its
    unlink and its eviction, so a fill that comes after a delete finds no file. A writer looks
    outside a gate entry, where a reload can only hide the file, which skips the fill. One artifact bigger than
    the whole cache is never cached, so the bound holds."""
    if len(raw) > _MAX_ARTIFACT_RAW_CACHE_BYTES:
        return
    raw_copy = bytes(raw)
    with st.artifact_cache_lock:
        if not (st.artifact_dir / f"{artifact_id}.json").exists():
            return
        st.artifact_raw_cache[artifact_id] = (time.time(), raw_copy)
        while len(st.artifact_raw_cache) > _MAX_ARTIFACT_RAW_CACHE_ITEMS or (
                sum(len(raw) for _t, raw in st.artifact_raw_cache.values()) > _MAX_ARTIFACT_RAW_CACHE_BYTES):
            oldest = min(
                st.artifact_raw_cache.items(),
                key=lambda item: item[1][0],
            )[0]
            st.artifact_raw_cache.pop(oldest, None)


def _artifact_meta_cache_put(st, artifact_id: str, fst: os.stat_result,
                             meta: dict) -> None:
    with st.artifact_cache_lock:
        st.artifact_meta_cache[artifact_id] = (
            fst.st_mtime_ns, fst.st_size, fst.st_ino, meta)
        # Oldest file first: list traffic concentrates on recent artifacts.
        while len(st.artifact_meta_cache) > _MAX_ARTIFACT_META_CACHE_ITEMS:
            oldest = min(
                st.artifact_meta_cache.items(),
                key=lambda item: item[1][0],
            )[0]
            st.artifact_meta_cache.pop(oldest, None)


def _artifact_raw_from_store(st, path: Path) -> tuple[bytes, str]:
    artifact_id = path.stem
    with st.artifact_cache_lock:
        cached = st.artifact_raw_cache.get(artifact_id)
        if cached is not None:
            st.artifact_raw_cache[artifact_id] = (time.time(), cached[1])
    if cached is not None:
        return cached[1], "memory"
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"unknown artifact_id {artifact_id!r}: no artifact "
                         "with that id on this server (deleted, or never "
                         "stored); artifact_list shows the ones you can "
                         "read") from exc
    _artifact_cache_put(st, artifact_id, raw)
    return raw, "volume"


def _parse_artifact_json(raw: bytes, path: Path) -> dict:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"artifact store contains malformed JSON: {path.name} is damaged "
            "on disk and cannot be read or deleted through MCP; ask the "
            "server operator to remove it") from exc
    if not isinstance(data, dict) or not isinstance(
            data.get("metadata"), dict):
        raise RuntimeError(
            f"artifact store contains malformed artifact: {path.name} has no "
            "metadata object and cannot be read or deleted through MCP; ask "
            "the server operator to remove it")
    if not _artifact_visible(data["metadata"]):
        raise PermissionError(
            f"unknown or inaccessible artifact_id {path.stem!r}: only its "
            "owner or an admin can read it; artifact_list shows the ones "
            "you can read")
    return data


def _write_artifact_json(st, *,
                         owner: str,
                         kind: str,
                         label: str,
                         payload: dict,
                         max_bytes: "int | None" = None) -> dict:
    """File ``payload`` and return its record; refused past ``max_bytes`` (the store's own cap by default)."""
    max_bytes = _MAX_ARTIFACT_BYTES if max_bytes is None else max_bytes
    if ephemeral_stores.stores_off(st):
        # Nothing of a storeless server's or a person token's is stored: its tools keep the bytes
        # in their reply, and this is the backstop for one that did not.
        return ephemeral_stores.not_stored(st)
    if st.artifact_dir is None:
        return {
            "stored": False,
            "error": _STORE_OFF,
        }
    artifact_id = uuid.uuid4().hex[:24]
    created_ts = time.time()
    metadata = {
        "id": artifact_id,
        "owner": owner,
        "kind": str(kind)[:80],
        "label": str(label)[:160],
        "created_ts": round(created_ts, 3),
        "created_iso": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(created_ts)),
        "schema": "kernelbox.mcp_artifact.v1",
    }
    body = {"metadata": metadata, "payload": payload}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode(
        "utf-8")
    if len(raw) > max_bytes:
        return {
            "stored": False,
            "error": (
                f"artifact is {len(raw)} bytes, "
                f"{len(raw) - max_bytes} bytes over the "
                f"{max_bytes / (1 << 20):g} MiB store limit; it "
                "was not stored. Lower the debug caps or request fewer "
                "cases."),
            "size_bytes": len(raw),
            "max_bytes": max_bytes,
        }
    with GATE.inside():
        path = _artifact_path(st, artifact_id)
        atomic_write_bytes(path, raw, fsync=False)
        size = path.stat().st_size
    _artifact_cache_put(st, artifact_id, raw)
    if st.artifact_post_write_hook is not None:
        st.artifact_post_write_hook()
    return {
        "stored": True,
        "id": artifact_id,
        "kind": metadata["kind"],
        "label": metadata["label"],
        "owner": owner,
        "size_bytes": size,
        "read_tool": "artifact_read",
    }


@tool(name="artifact_list", structured_output=True, off_loop=True)
def artifact_list_tool(st, limit: int = 50,
                       include_all: bool = False,
                       kind: str | None = None) -> dict[str, object]:
    """List MCP-owned debug artifacts you can read, newest first. limit is
    1 to 200 (default 50); kind keeps one kind; include_all=True (admin
    only) lists every owner's. See kbox_help('artifact_list').

    List MCP-owned debug artifacts visible to you, newest first.
    Standard agents see only their own; admins see all with
    include_all=True. Returns {enabled, count, artifacts}; each
    entry has {id, kind, label, owner, created_iso, size_bytes}.
    enabled=false means this server has no artifact store.
    """
    if st.artifact_dir is None:
        return {"enabled": False, "count": 0, "artifacts": []}
    if include_all:
        auth._require_admin()
    try:
        limit_i = int(limit)
    except (TypeError, ValueError) as exc:
        raise ValueError("limit must be an int (1 to 200), got "
                         f"{_short(limit)}") from exc
    limit_i = max(1, min(limit_i, 200))
    wanted_kind = str(kind) if kind else ""
    entries, stats = [], []
    with GATE.inside():
        for e in os.scandir(st.artifact_dir):
            if e.name.endswith(".json") and not e.name.startswith("."):
                try:
                    stats.append((e, e.stat()))
                except FileNotFoundError:   # deleted since the scan listed it
                    pass
    stats.sort(key=lambda t: t[1].st_mtime, reverse=True)
    # The reads go in batches of at most _LIST_BATCH_S, one gate entry each, so a reload waits
    # for one batch, not the whole listing. A busy gate is the caller's refusal, and a file
    # deleted since the scan is skipped, so a listing is whole but for what was deleted during it.
    i = 0
    while i < len(stats) and len(entries) < limit_i:
        with GATE.inside():
            batch_end = time.monotonic() + _LIST_BATCH_S
            while i < len(stats) and len(entries) < limit_i and time.monotonic() < batch_end:
                entry, fst = stats[i]
                i += 1
                artifact_id = entry.name[:-len(".json")]
                with st.artifact_cache_lock:
                    cached = st.artifact_meta_cache.get(artifact_id)
                if (cached is not None and cached[0] == fst.st_mtime_ns
                        and cached[1] == fst.st_size and cached[2] == fst.st_ino):
                    meta = cached[3]
                else:
                    try:
                        meta = json.loads(Path(entry.path).read_text()).get("metadata")
                    except Exception:   # deleted since the scan, or damaged
                        continue
                    if not isinstance(meta, dict):
                        continue
                    _artifact_meta_cache_put(st, artifact_id, fst, meta)
                if wanted_kind and meta.get("kind") != wanted_kind:
                    continue
                if not include_all and not _artifact_visible(meta):
                    continue
                row = dict(meta)
                row["size_bytes"] = fst.st_size
                entries.append(row)
    # Another container's deletes would otherwise pin metadata forever;
    # ``stats`` is the whole scan.
    scanned_ids = {entry.name[:-len(".json")] for entry, _st in stats}
    with st.artifact_cache_lock:
        for stale in set(st.artifact_meta_cache) - scanned_ids:
            st.artifact_meta_cache.pop(stale, None)
    return {
        "enabled": True,
        "count": len(entries),
        "artifacts": entries,
    }


@tool(name="artifact_read", structured_output=True, off_loop=True)
def artifact_read_tool(st, artifact_id: str,
                       offset: int = 0,
                       max_bytes: int = 256 * 1024,
                       decode_json: bool = True,
                       client_sent_ts: float | None = None) -> dict[str, object]:
    """Read one artifact by its 24-hex id (from artifact_list or the tool
    that stored it). Page its raw JSON with offset/max_bytes: max_bytes
    defaults to 256 KiB, at most 4 MiB per call. decode_json=True (default)
    also returns the parsed body as json when one page holds all of it. See
    kbox_help('artifact_read').

    Read an MCP-owned artifact by id. Standard agents may read
    only their own; admins may read any. Returns {metadata,
    content (UTF-8 text of this page), offset, bytes,
    total_bytes, eof, server_timings} and, with
    ``decode_json=True`` (default) and the whole artifact in one
    page (offset 0, max_bytes >= total_bytes), the parsed body as
    ``json``. Page a large artifact with offset/max_bytes (bytes;
    default 256 KiB, capped at 4 MiB per call) until eof.
    client_sent_ts (optional, Unix seconds) adds
    client_to_tool_start_s to server_timings.
    """
    tool_t0 = time.monotonic()
    tool_start_wall = time.time()
    with GATE.inside():
        path = _artifact_path(st, artifact_id)
        path_s = time.monotonic() - tool_t0
        raw_t0 = time.monotonic()
        raw, storage_source = _artifact_raw_from_store(st, path)
    raw_read_s = time.monotonic() - raw_t0
    parse_t0 = time.monotonic()
    data = _parse_artifact_json(raw, path)
    parse_s = time.monotonic() - parse_t0
    meta = data["metadata"]
    try:
        offset_i = int(offset)
        max_bytes_i = int(max_bytes)
    except (TypeError, ValueError) as exc:
        raise ValueError("offset and max_bytes must be ints, got "
                         f"offset={_short(offset)}, "
                         f"max_bytes={_short(max_bytes)}") from exc
    if offset_i < 0:
        raise ValueError("offset must be an int >= 0 (a byte position in "
                         f"the artifact), got {offset_i}")
    max_bytes_i = max(1, min(max_bytes_i, _MAX_ARTIFACT_READ_BYTES))
    slice_t0 = time.monotonic()
    chunk = raw[offset_i:offset_i + max_bytes_i]
    slice_s = time.monotonic() - slice_t0
    decode_t0 = time.monotonic()
    content = chunk.decode("utf-8", errors="replace")
    decode_s = time.monotonic() - decode_t0
    timings: dict[str, object] = {
        "server_tool_start_wall_ts": round(tool_start_wall, 6),
        "path_s": round(path_s, 6),
        "raw_read_s": round(raw_read_s, 6),
        "json_parse_s": round(parse_s, 6),
        "slice_s": round(slice_s, 6),
        "decode_s": round(decode_s, 6),
        "storage_source": storage_source,
        "raw_cache_items": len(st.artifact_raw_cache),
    }
    if client_sent_ts is not None:
        try:
            timings["client_to_tool_start_s"] = round(
                tool_start_wall - float(client_sent_ts), 6)
        except (TypeError, ValueError):
            timings["client_to_tool_start_s"] = None
    out: dict[str, object] = {
        "metadata": meta,
        "offset": offset_i,
        "bytes": len(chunk),
        "total_bytes": len(raw),
        "eof": offset_i + len(chunk) >= len(raw),
        "content": content,
        "server_timings": timings,
    }
    if decode_json and offset_i == 0 and len(chunk) == len(raw):
        out["json"] = data
    timings["total_s"] = round(time.monotonic() - tool_t0, 6)
    return out


@tool(name="artifact_delete", structured_output=True, off_loop=True)
def artifact_delete_tool(st, artifact_id: str) -> dict[str, object]:
    """Delete one artifact by id; only its owner or an admin may. Returns
    {deleted, artifact_id}. See kbox_help('artifact_delete').

    Delete one MCP-owned artifact by id. Standard agents delete
    only their own; admins may delete any. The delete cannot be
    undone.
    """
    with GATE.inside():
        path = _artifact_path(st, artifact_id)
        raw, _source = _artifact_raw_from_store(st, path)
        meta = _parse_artifact_json(raw, path).get("metadata")
        owner = str(meta.get("owner") or "") if isinstance(meta, dict) else ""
        if not auth._is_admin() and owner != auth.agent_id_var.get():
            raise PermissionError(f"artifact {artifact_id} belongs to another "
                                  "agent; only its owner or an admin can delete "
                                  "it")
        with st.artifact_cache_lock:            # no fill between the unlink and the eviction
            path.unlink(missing_ok=True)        # another container's delete still evicts here
            st.artifact_raw_cache.pop(artifact_id, None)
            st.artifact_meta_cache.pop(artifact_id, None)
    if st.artifact_post_write_hook is not None:
        st.artifact_post_write_hook()
    return {"deleted": True, "artifact_id": artifact_id}
