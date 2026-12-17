"""A built cubin handed to KernelBox BY REF: staged once, named by sha256.

``get_version {include: ["cubin_ref"]}`` and ``run {dry_run: "submit",
cubins: "ref"}`` answer ``{file: <a staged path>, sha256}`` (WHO CAN READ IT), the
cubin reference KernelBox's run_cubin / run_cubin_batch / submit_cubin_batch
/ profile_cubin take in ``cubins[i]`` (capability ``run_cubin_cubin_file``),
in place of about 12 KB of base64 per cubin (first-run study s10, friction 5).

No cross-server id: KernelBox never reads KernelScope's store (root rules 1
and 3). The sha256 names bytes; KernelBox's worker re-reads and re-hashes
them, fail-closed, before it loads them.

THE STORE IS A CACHE. A ref holds while the blob stays staged on the
boundary it was staged on: KernelBox keeps staged blobs in an LRU (2 GiB by
default) with a TTL (7 days; a status hit renews it). A miss fails closed on
the worker ("... not found on the task-store volume"); the remedy is to
export again (:func:`restage_message`).

WHERE IT LIVES. A ref is only good on the KernelBox store it was staged on.
Every export says which: ``boundary`` (this serve's name for it),
``kbox_url`` (redacted) and ``store_id`` (KernelBox's
``capabilities.blob_store_policy.store_id``: an opaque ``sb-<hex>`` that
names the staging store, null when staging is off, absent on an older
server). Two stores are the same when both store_ids are known and equal;
when either is unknown the boundary URLs decide (:func:`same_store`). Refs
of one item must share a store and an arch (:func:`check_one_item`).

WHO CAN READ IT. A KernelBox that keeps each client's staged blobs its own
(capability ``share_blob``) would not let an agent run on a blob
this serve staged, so the ref names a shared copy instead,
``staging/share-<nonce>/blob-<sha>.bin``: anyone given the ref can fetch
those bytes with ``fetch_blob`` or run them, and nobody can find them
without it. On an older KernelBox the ref is ``staging/blob-<sha>.bin``,
which every client of that server reads, so there a ref is as private as
its sha.
"""
from __future__ import annotations

import hashlib
import re
from typing import List, Optional, Tuple

from .. import kbox_client
from rsi_core import mcp as _mcp
from ..kbox_client import KboxMcpError
from ..mcp_exec import restage_message
from .validate import refuse

__all__ = ["export_refs", "restage_message", "same_store",
           "check_one_item", "ref_path"]


def ref_path(sha256: str) -> str:
    """The staged path KernelBox derives from a sha (it refuses any other spelling)."""
    return f"staging/blob-{sha256}.bin"


def _store_id(caps: dict) -> Optional[str]:
    """capabilities.blob_store_policy.store_id; anything but a non-empty string is unknown."""
    pol = caps.get("blob_store_policy") if isinstance(caps, dict) else None
    sid = pol.get("store_id") if isinstance(pol, dict) else None
    return sid if isinstance(sid, str) and sid else None


def same_store(a: dict, b: dict) -> bool:
    """Do two exports name one staging store? Known store_ids decide by
    equality; otherwise the boundary URLs decide."""
    sa, sb = a.get("store_id"), b.get("store_id")
    if sa and sb:
        return sa == sb
    return bool(a.get("_url")) and a.get("_url") == b.get("_url")


def _where(rec: dict) -> str:
    return (f"{rec.get('boundary') or rec.get('kbox_url') or '?'}"
            f" (store_id {rec.get('store_id') or 'unknown'})")


def check_one_item(records: List[dict]) -> Optional[Tuple[int, dict]]:
    """The refusal when one item's refs name different stores or arches, else None."""
    for r in records[1:]:
        if not same_store(records[0], r):
            return refuse(409, "request", "cubin_ref_store_mismatch",
                          f"cubin refs from different KernelBox stores: "
                          f"{_where(records[0])} and {_where(r)}; one item "
                          "runs on one server, which can read only its own store",
                          hint="export every cubin of the item on one boundary")
    arches = sorted({r.get("arch") or "unknown" for r in records})
    if len(arches) > 1:
        return refuse(409, "request", "cubin_ref_arch_mismatch",
                      f"cubins of different arches in one item: "
                      f"{', '.join(arches)}; one GPU runs the whole item",
                      hint="rebuild every target for one arch")
    return None


def _server_status() -> dict:
    """A fresh server_status: store_id must name the store the worker reads now."""
    st = _mcp.call("server_status", {}, timeout_s=30.0)
    return st if isinstance(st, dict) else {}


def _boundary_url() -> str:
    return _mcp.resolve_boundary()[0]


def _arch(cubin: bytes) -> Optional[str]:
    """``sm_NN`` or ``sm_NNa`` as run reads it (``.nv.compat`` included):
    e_flags alone calls an sm_100a cubin sm_100."""
    import os
    import tempfile
    from .run import cubin_arch
    fd, path = tempfile.mkstemp(prefix="kscope_cubin_arch_", suffix=".cubin")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(cubin)
        return cubin_arch(path)
    finally:
        os.unlink(path)


def _refusal_of(e: KboxMcpError, code: str, boundary) -> Tuple[int, dict]:
    """A transport failure as a reply, redacted: its text may carry the URL's credentials."""
    from rsi_core.mcp import redact_urls
    p = redact_urls(e.to_payload())
    p.update(code=code, boundary=boundary)
    return 502, p


def export_refs(cubins: List[bytes], *, boundary: Optional[str], share: bool = False
                ) -> Tuple[Optional[List[dict]], Optional[Tuple[int, dict]]]:
    """Stage each cubin on the current boundary -> one export record per cubin,
    or a refusal. The staged memo is forgotten first so the status call proves
    the blob is there now; a store that changed during staging refuses. ``share``
    names a shared copy where KernelBox keeps each client's staged blobs its own:
    True when the refs go to an agent (get_version's cubin_ref, an agent's run
    {dry_run: "submit"}), never in this serve's own runs, which would pay a copy
    per blob and lose the re-stage of a missing one (mcp_dispatch.heal_staging
    reads only staging/blob-<sha>.bin names)."""
    from rsi_core.mcp import redact_urls
    try:
        url = _boundary_url()
        caps = (_server_status().get("capabilities") or {})
        if _boundary_url() != url:
            return None, _moved(boundary)
    except KboxMcpError as e:
        return None, _refusal_of(e, "kbox_unreachable", boundary)
    if not caps.get("stage_blob") or not caps.get("run_cubin_cubin_file"):
        why = ("it has no staging store (capabilities.stage_blob is false)"
               if not caps.get("stage_blob") else
               "it does not take staged cubin refs "
               "(capabilities.run_cubin_cubin_file is false)")
        return None, refuse(409, "request", "cubin_ref_staging_off",
                            f"KernelBox {boundary or '(default)'} cannot take a "
                            f"cubin by ref: {why}",
                            hint='take the bytes instead: get_version {include: '
                                 '["cubin"]} or run {dry_run: "submit"}')
    sid0 = _store_id(caps)
    out: List[dict] = []
    for data in cubins:
        sha = hashlib.sha256(data).hexdigest()
        kbox_client.forget_staged(sha)
        try:
            path = kbox_client.stage_blob(data, sha256=sha)
        except KboxMcpError as e:
            return None, _refusal_of(e, "cubin_ref_stage_failed", boundary)
        if path != ref_path(sha):
            return None, refuse(502, "kernelbox-mcp", "cubin_ref_stage_failed",
                                f"stage_blob answered path {path!r}, not the "
                                f"content-addressed {ref_path(sha)!r}")
        if share and caps.get("share_blob"):
            # this serve's staged blobs are its own: the agent runs on a shared copy
            try:
                path = _share_staged(sha, {sha: data})
            except KboxMcpError as e:
                return None, _refusal_of(e, "cubin_ref_stage_failed", boundary)
        out.append({"sha256": sha, "bytes": len(data), "arch": _arch(data),
                    "ref": {"file": path, "sha256": sha}, "staged": True,
                    "boundary": boundary, "kbox_url": redact_urls(url),
                    "store_id": sid0, "_url": url})
    try:
        sid1 = _store_id(_server_status().get("capabilities") or {})
        url1 = _boundary_url()
    except KboxMcpError as e:
        return None, _refusal_of(e, "kbox_unreachable", boundary)
    if url1 != url:
        # the boundary moved under the call: which server holds the blobs is no longer one answer
        return None, _moved(boundary)
    after = {"boundary": boundary, "kbox_url": redact_urls(url1),
             "store_id": sid1, "_url": url1}
    for rec in out:
        if not same_store(rec, after):
            return None, refuse(409, "kernelbox-mcp", "cubin_ref_store_mismatch",
                                f"the KernelBox store changed while staging: "
                                f"{_where(rec)} before, {_where(after)} after",
                                hint="call again: the ref is staged on the new "
                                     "store then")
    return out, None


_STAGED_RE = re.compile(r"staging/blob-([0-9a-f]{64})\.bin")


def _staged_fields(item: dict):
    """``(holder, key, sha)`` for every staged blob a run item names by its plain name: a cubin
    ref's file, a file input's path, an output's seed or expected file."""
    def dicts(v):
        return [d for d in v if isinstance(d, dict)] if isinstance(v, list) else []
    for c in dicts(item.get("cubins")):
        yield c, "file"
    for s in dicts(item.get("inputs")):
        if str(s.get("distribution", "")).lower() == "file":
            yield s, "path"
    for o in dicts(item.get("outputs")):
        for name in ("seed", "expected"):
            if isinstance(o.get(name), dict):
                yield o[name], "file"


def share_item_refs(item: dict, *, boundary: Optional[str],
                    blobs: Optional[dict] = None) -> Optional[Tuple[int, dict]]:
    """Point every staged blob an item exported for an agent names at a shared copy, in place, or
    a refusal. This serve staged them as its own client, and a KernelBox that keeps each client's
    staged blobs its own (capability share_blob) would not let the agent read them; an older one
    shares every staged blob, and nothing changes. ``blobs``: ``{sha256: bytes or None}`` of what
    the item's encoder staged (kbox_client._recording_staged_blobs), which stages a blob again
    when KernelBox evicted it while the staged memo still named it."""
    found = [(d, k, m.group(1)) for d, k in _staged_fields(item)
             for m in [_STAGED_RE.fullmatch(str(d.get(k)))] if m]
    if not found:
        return None
    try:
        if not (_server_status().get("capabilities") or {}).get("share_blob"):
            return None
        shared = {}
        for holder, key, sha in found:
            if sha not in shared:
                shared[sha] = _share_staged(sha, blobs or {})
            holder[key] = shared[sha]
    except KboxMcpError as e:
        return _refusal_of(e, "staged_share_failed", boundary)
    return None


#: KernelBox's share_blob words for a blob it does not hold: evicted under the staged memo, which
#: vouches for a blob for up to an hour after the LRU took it, or found damaged and removed
_RESTAGE_SHARE_RE = re.compile(r"not staged by this client|damaged blob was removed")


def _share_staged(sha: str, blobs: dict) -> str:
    """kbox_client.share_blob, once more after staging the blob again when KernelBox no longer
    holds it (_RESTAGE_SHARE_RE). The staged memo is forgotten then, so the next export stages it
    afresh either way."""
    try:
        return kbox_client.share_blob(sha)
    except KboxMcpError as e:
        if not _RESTAGE_SHARE_RE.search(str(e)):
            raise
        kbox_client.forget_staged(sha)
        data = blobs.get(sha)
        if data is None:
            raise KboxMcpError(
                "mcp-tool", f"KernelBox no longer holds the staged blob {sha[:16]}…, and its bytes "
                            "are not at hand here to stage it again; export the item again") from e
    kbox_client.stage_blob(data, sha256=sha)
    return kbox_client.share_blob(sha)


def _moved(boundary) -> Tuple[int, dict]:
    return refuse(409, "kernelbox-mcp", "cubin_ref_store_mismatch",
                  "the KernelBox boundary changed while staging "
                  f"({boundary or 'the default'} moved to another server)",
                  hint="call again: the ref is staged where it then points")


def public(rec: dict) -> dict:
    """An export record as a reply shows it (the raw URL stays here)."""
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def how(sha256: str, boundary: Optional[str]) -> str:
    return ("pass ref as cubins[i] of a KernelBox run_cubin / run_cubin_batch / "
            "submit_cubin_batch / profile_cubin item, with its func_names[i], on "
            "the server whose server_status shows this store_id (unknown: this "
            "kbox_url). The store is a cache (LRU, 7-day TTL, renewed by each export): if "
            "KernelBox answers 'not found on the task-store volume', "
            + restage_message(sha256, boundary)
            + ". Anyone given this ref can fetch those bytes from that server.")


# An inline SASS build reports "floor-checked" while later replies say
# "unverified ... outside nvidia_mimicry's fill" (exact_safe's, in KernelBox's older words); both are
# true, and this says how they fit.
INLINE_FLOOR_NEXT = (
    "This is an inline SASS build: its block's rows were kept as written and "
    "checked against the floor tables (the build's verification.schedule: "
    "floor-checked), not placed by nvidia_mimicry's fill, so the verdict store "
    "holds no verified record of these words. That is the normal state of an "
    "inline SASS build, not a contradiction, and nothing refuses to run it; a "
    "control span is not the cause.")


def inline_floor_note(verdict, kind, sched=None, unverified=None) -> dict:
    """An inline apply's ``unverified`` verdict with ``next`` explaining it and
    ``inline_sass: "floor-checked"``, only when the build's effective sched was
    floor-checked, nothing forced it and the store holds nothing about the bytes;
    anything else comes back unchanged."""
    from .edit_base import INLINE_SASS_KIND
    from ..inline_sass.driver import verification_scope
    floor = isinstance(sched, dict) and verification_scope(
        "passed", sched).get("schedule") == "floor-checked"
    if kind == INLINE_SASS_KIND and floor \
            and not unverified and isinstance(verdict, dict) \
            and verdict.get("state") == "unverified" \
            and _outside_default_fill(str(verdict.get("why") or "")) \
            and _store_holds_nothing(verdict):
        return dict(verdict, next=INLINE_FLOOR_NEXT, inline_sass="floor-checked")
    return verdict


_STORE_REASON_RE = re.compile(r"; (kinds|why)=")


def _store_holds_nothing(verdict: dict) -> bool:
    """The store's own words are a plain "unverified" (verdict.plain_unverified_line). A full or unreadable
    store (``kinds=unreadable``) and a record verified under other tools put their reason in ``line`` and
    ``header``, while the apply's ``why`` hides it, so neither is the normal floor-checked state."""
    from .verdict import plain_unverified_line
    return plain_unverified_line(verdict.get("line")) \
        and not _STORE_REASON_RE.search(str(verdict.get("header") or ""))


_OUTSIDE_FILL_RE = re.compile(r"outside (\w+)'s fill")


def _outside_default_fill(why: str) -> bool:
    """KernelBox's "changed outside <preset>'s fill" naming the default preset by any of its names: a
    record written before the presets says exact_safe."""
    from ..inline_sass.syntax import DEFAULT_SCHED_MODE, canonical_mode
    return any(canonical_mode(m) == DEFAULT_SCHED_MODE for m in _OUTSIDE_FILL_RE.findall(why))


def schedule_of(cfg, name: Optional[str], patch_id, data: bytes) -> dict:
    """What sassrun says about the schedule of the bytes it dispatches:
    ``schedule_verdict`` (looked up now) and, for a recorded patch carrying
    one, ``unverified_schedule``."""
    rec = None
    if name and patch_id:
        from .patches import _load_patches
        rec = (_load_patches(cfg.workdir, name).get("patches") or {}).get(
            str(patch_id))
    return schedule_fields(data, rec)


def schedule_fields(data: bytes, rec: Optional[dict], *, frozen=False) -> dict:
    """The verdict and any warning for one side of a run or export."""
    from . import verdict_brief
    from .verdict import schedule_warning
    data = bytes(data)
    sha = rec.get("sha256") if isinstance(rec, dict) else None
    matches = sha and str(sha).lower() == hashlib.sha256(data).hexdigest()
    # Frozen versions already passed their snapshot check. Patch history can move after dispatch.
    warning = schedule_warning(rec) if frozen or matches else {}
    verdict = verdict_brief(data, **warning)
    if matches:
        verdict = inline_floor_note(verdict, rec.get("kind"), rec.get("sched"), rec.get("unverified_schedule"))
    return {"schedule_verdict": verdict, **warning}


def schedule_verified(sched: dict) -> bool:
    """Only ``verified`` with no unverified_schedule marker counts; unknown does not."""
    v = (sched or {}).get("schedule_verdict") or {}
    return v.get("state") == "verified" and not (sched or {}).get("unverified_schedule")
