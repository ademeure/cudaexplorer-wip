"""``run {dry_run: "submit"}``: a built kernel and its launch plan as the
``run_cubin`` item KernelBox's ``submit_cubin_batch`` takes verbatim
(``submit: {items: [item], gpu_type}``), so an agent with only the two MCP
servers can hand a launch to KernelBox (``kbox run --emit-request`` is a shell
verb). A mode of ``run`` rather than a tool, since tools/list is every session's
cost.

The item comes from the full sassrun resolver as a dry run via
``run.export_launch`` and ``mcp_exec.build_run_item``: the item ``run`` would
dispatch, plan evaluated first when stale (a pending one refuses), with the
timeout, bench, expected outputs and readback a run sends, every buffer hashed
whole (readback_storage "full", whatever a run's default); ``patch_id`` ships
that patch's verified bytes, inline as base64 (a staged reference would not
outlive its lease). Over KernelBox's per-item cap it refuses
``item_too_large``. Large fills may be staged seeds on this serve's
``boundary``, so submit to that server. KernelBox's ``ok`` only says it ran; the
expected-output verdicts say it is right. Nothing runs, but a python plan's
evaluation is user code.
"""
from __future__ import annotations

import contextlib
import contextvars
import time
from typing import Tuple

from ..context_policy import _item_cubin_bytes as _item_cubin_bytes
from .validate import _ms, refuse, unknown_keys
from rsi_core import mcp as _mcp

__all__ = ["export_request", "LAUNCH_REQUEST_KEYS", "SUBMIT_SHARES"]

#: Whether run's dry_run "submit" names its item's staged blobs by shared copies: yes for an agent,
#: which sends the item as its own client; no while a program run exports its steps
#: (program_ops._export_step), because this serve sends those items itself, as the client that
#: staged the blobs, and stages a missing one again only by its own name (mcp_dispatch's
#: _STALE_STAGED_RE).
SUBMIT_SHARES: "contextvars.ContextVar[bool]" = contextvars.ContextVar("submit_shares", default=True)

# the subject and the launch layer every GPU verb accepts, plus bench
LAUNCH_REQUEST_KEYS = frozenset({
    "name", "function", "patch_id", "stored_launch", "plan", "shape", "grid", "block",
    # a saved state's frozen build (look_measure): the sweep's reference side
    "version_id",
    "shmem", "dims", "args", "input", "gpu_type", "timeout", "cooperative",
    "bench", "cubins",
    # the determinism check rides the item (KernelBox's repeat): a sweep's swept points, an agent's submit
    "repeat"})


def export_request(cfg, body: dict, *, context=None, share: bool = False) -> Tuple[int, dict]:
    """A built kernel's resolved launch (its plan, the stored launch and these overrides) as the run_cubin item KernelBox submit_cubin_batch takes verbatim: submit = {items: [item], gpu_type}. Nothing runs.

    ``share``: the item is for an agent, another KernelBox client (run's dry_run "submit"), so
    every blob this serve staged for it is named by a shared copy (cubin_ref.share_item_refs). A
    sweep or bench_pair runs the item itself, as the client that staged its blobs, and leaves it."""
    bad = unknown_keys(body, LAUNCH_REQUEST_KEYS, 'run {dry_run: "submit"}')
    if bad is not None:
        return bad
    t0 = time.monotonic()
    cubins_mode = body.get("cubins", "inline")
    if cubins_mode not in ("inline", "ref"):
        return refuse(400, "request", "bad_request",
                      "'cubins' must be \"ref\" (each cubin staged on this "
                      "serve's KernelBox and named by sha256) or \"inline\" "
                      "(base64, the default)")
    for key in ("name", "function"):
        if not isinstance(body.get(key), str) or not body[key]:
            return refuse(400, "request", "bad_request",
                          f"'{key}' is required: the built artifact and its kernel")
    from .run import export_launch
    request = {k: v for k, v in body.items()
               if k in LAUNCH_REQUEST_KEYS and k != "cubins"}
    request.setdefault("plan", True)
    # The item hashes every buffer whole, as before a run's storage defaulted to "auto": no caller
    # here can name another (an agent's own submit, bench_pair's sides, and a sweep's
    # points, whose rows are judged against a reference row by these digests).
    request["readback_storage"] = "full"
    from .. import kbox_client
    # an item for an agent keeps the bytes its encoder stages, so a blob KernelBox evicted while
    # the staged memo still named it is staged again before it is shared (share_item_refs)
    recording = kbox_client._recording_staged_blobs() if share else contextlib.nullcontext({})
    with recording as staged_blobs:
        got, refusal = export_launch(cfg, request, kind="launch_request",
                                     context=context)
    if refusal is not None:
        return refusal
    item = dict(got["item"])
    injected = got.get("cluster_injected")
    gpu_type = got.get("gpu_type")
    if gpu_type:
        # run's arch gate, which a dry run skips, in run's words
        bad = _arch_refusal(item, gpu_type)
        if bad is not None:
            return bad
    sent_cubins = list(item.get("cubins") or [])     # before any ref swap
    refs = None
    exp_refs, exp_note = None, None
    from rsi_core import serve_mode
    inline_only = kbox_client.inline_only()
    # a private workspace's words, else those of the owner's storeless KernelBox (kbox_client)
    private = serve_mode.remote_keep_nothing()
    off_code = serve_mode.EPHEMERAL_CODE if private else kbox_client.STORELESS_CODE
    if cubins_mode == "ref" and inline_only:
        # a staged ref lives on KernelBox's Volume, which a private workspace and a storeless
        # KernelBox never write
        what, hint = "Staged cubin refs (cubins: \"ref\")", "leave cubins out: they ride inline"
        return 403, (serve_mode.refusal(what, hint) if private
                     else kbox_client.storeless_refusal(what, hint))
    if cubins_mode == "ref":
        # stage every cubin (and big expected values) on this serve's boundary
        # by sha256 (cubin_ref.py) so the item stays small; the reply says where
        code, refs = _cubins_as_refs(cfg, item, share=share)
        if code != 200:
            return code, refs
        refs, exp_refs, exp_note = refs
    if share and not inline_only:
        # seeds and expected values the item's encoder staged are this serve's own too
        from . import cubin_ref
        from .compileiq_ops import _boundary_name
        with _mcp.using(getattr(cfg, "boundary", None)):
            bad = cubin_ref.share_item_refs(item, boundary=_boundary_name(cfg),
                                            blobs=staged_blobs)
        if bad is not None:
            return bad
    # KernelBox refuses an oversized item at the transport, and staging is a
    # shell step an MCP-only agent cannot take: say so now
    from ..mcp_exec import max_item_bytes
    import json
    size, cap = len(json.dumps(item, separators=(",", ":"))), max_item_bytes()
    if size > cap:
        return refuse(413, "request", "item_too_large",
                      f"the run_cubin item is {size} bytes encoded (the cubin "
                      f"inline), over KernelBox's per-item cap {cap}",
                      hint=("shrink the buffers the item carries inline: nothing is "
                            "staged on this server" if inline_only
                            else "run it here (run {name, function}), which stages "
                                 "the cubin on the boundary first"))
    submit = {"items": [item]}
    if gpu_type:
        submit["gpu_type"] = gpu_type
    if inline_only:
        # nothing is staged, so the whole request rides inline and must fit KernelBox's body cap
        from ..mcp_exec import request_budget
        sent, budget = len(json.dumps(submit, separators=(",", ":"))), request_budget()
        if sent > budget:
            return refuse(403, "request", off_code,
                          f"the run_cubin request is {sent:,} bytes with its envelope (the "
                          f"cubin and seeds inline), over the {budget:,}-byte request budget "
                          "(KBOX_MCP_MAX_REQUEST_MIB), and nothing is staged on "
                          + ("this server" if private else "this serve's storeless KernelBox"),
                          hint="shrink the buffers the item carries inline")
    # each shipped cubin's schedule (cubin_ref.schedule_of): cubins[0] is the
    # kernel, a later one the uninstrumented warm kernel
    from . import cubin_ref as _cref
    from .validate import _sanitize_name
    blobs, _odd = _item_cubin_bytes(dict(item, cubins=sent_cubins))
    # the artifact run resolved, not the raw request name
    art = _sanitize_name(body["name"])
    scheds = [_cref.schedule_fields(b, got, frozen=True) if i == 0 and "unverified_schedule" in got else
              _cref.schedule_of(cfg, art, got.get("patch_id") if i == 0 else 0, b)
              for i, b in enumerate(blobs or [])]
    if refs is not None:
        for r, sc in zip(refs, scheds):
            r.update(sc)
    unverified = [i for i, sc in enumerate(scheds) if not _cref.schedule_verified(sc)]
    from .compileiq_ops import _boundary_name
    boundary = _boundary_name(cfg)
    expected = got.get("expected") or []
    out = {
        "ok": True, "stage": "done", "name": body["name"],
        "function": body["function"], "patch_id": got.get("patch_id", 0),
        "submit": submit, "gpu_type": gpu_type, "boundary": boundary,
        "launch": got.get("launch"), "params": got.get("params"),
        **({"cluster_injected": injected} if injected else {}),
        **({"bench_note": got["bench_note"]} if got.get("bench_note") else {}),
        "item_bytes": size,
        # a submit names no storage, so its item takes the export's own: every buffer whole
        **({"readback_storage": dict(got["readback_storage"], default=True, note=(
            "an exported item reads every buffer back whole and hashes it, whatever a run's "
            "default, because a sweep or bench_pair judges its rows by these digests"))}
           if isinstance(got.get("readback_storage"), dict) else {}),
        **({"cubin_refs": refs} if refs is not None else {}),
        # outputs whose expected values ride as staged refs, or why not
        **({"expected_refs": exp_refs} if exp_refs else {}),
        **({"expected_note": exp_note} if exp_note else {}),
        # sassrun's carriers for the bytes; an unverified schedule is never clean
        **(scheds[0] if scheds else {}),
        "schedule": "verified" if scheds and not unverified else "unverified",
        **({"schedule_unverified": unverified} if unverified else {}),
        "compare_outputs": got.get("compare_outputs"),
        "expected_outputs": expected,
        **({"_judge": got["_judge"]} if isinstance(got.get("_judge"), dict)
           else {}),
        "how": (
            "pass submit as KernelBox submit_cubin_batch's arguments (items, "
            "gpu_type) unchanged, or items[0] to run_cubin; the cubin is "
            + ("the original build" if not got.get("patch_id") else
               f"patch p{got.get('patch_id')}")
            + (", inline base64" if refs is None else
               ", a staged ref (cubin_refs: " + _cref_how(refs, boundary) + ")")
            + ". A KernelBox ok means it ran, not that it is "
            "right: " + ("the item carries the plan's expected outputs, so read "
                         "each output's expected verdict" if expected else
                         "this plan names no expected outputs, so nothing is "
                         "checked")
            + ". Staged seeds live only on this serve's boundary"
            + (f" ({boundary})" if boundary else "")
            + ": submit there."),
        "elapsed_ms": _ms(t0)}
    for k in ("plan_evaluated", "plan_launch", "launch_plan", "patch_note"):
        if got.get(k) is not None:
            out[k] = got[k]
    if isinstance(got.get("default_launch"), dict):
        # the built-in default launch, said first as a run says it
        from .run import warning_first
        out = warning_first(dict(out, default_launch=got["default_launch"]))
    return 200, out


def _cref_how(refs: list, boundary) -> str:
    from . import cubin_ref
    return cubin_ref.how(refs[0]["sha256"], boundary)


def _arch_refusal(item: dict, gpu_type: str):
    """run's cache-only preflight (``preflight_refusal``) over every cubin, or
    None when each loads or nobody can tell."""
    import os
    import tempfile
    from .run import preflight_refusal
    blobs, _odd = _item_cubin_bytes(item)
    for i, data in enumerate(blobs or []):
        fd, path = tempfile.mkstemp(prefix="kscope_preflight_", suffix=".cubin")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            why = preflight_refusal(gpu_type, path,
                                     what="this cubin" if i == 0 else f"cubins[{i}]")
        finally:
            os.unlink(path)
        if why is not None:
            return 409, dict(why, code="arch_mismatch", stage="request")
    return None


def _inline_expected(item: dict) -> list:
    """``[(output index, bytes)]`` of inline expected values big enough to stage."""
    import base64
    import zlib
    from ..mcp_exec import _SEED_STAGE_MIN_BYTES
    out = []
    for oi, o in enumerate(item.get("outputs") or []):
        ex = o.get("expected") if isinstance(o, dict) else None
        if not (isinstance(ex, dict) and isinstance(ex.get("data_b64"), str)
                and ex.get("encoding") == "zlib+b64"):
            continue
        raw = zlib.decompress(base64.b64decode(ex["data_b64"], validate=True))
        if len(raw) >= _SEED_STAGE_MIN_BYTES:
            out.append((oi, raw))
    return out


def _cubins_as_refs(cfg, item: dict, *, share: bool):
    """Swap ``item["cubins"]`` in place for staged refs on the request's
    boundary, with big inline expected values when the worker reads expected
    files -> ``(200, (cubin export records, expected indices, note))`` or a
    refusal. One item's refs share one store and arch."""
    from . import cubin_ref
    from .. import mcp_exec
    from .compileiq_ops import _boundary_name
    blobs, odd = _item_cubin_bytes(item)
    if odd is not None:
        return refuse(500, "request", "cubin_ref_unexpected",
                      f"item cubins[{odd[0]}] is neither base64 nor z64: "
                      f"{type(odd[1]).__name__}")
    exp, note = _inline_expected(item), None
    with _mcp.using(getattr(cfg, "boundary", None)):
        where = _boundary_name(cfg)
        if exp and not mcp_exec._seed_caps().get("expected_file"):
            note = ("expected values ride inline: KernelBox"
                    + (f" {where}" if where else "") + " reads no expected file")
            exp = []
        recs, bad = cubin_ref.export_refs(blobs + [raw for _oi, raw in exp],
                                          boundary=where, share=share)
    if bad is not None:
        return bad
    recs, exp_recs = recs[:len(blobs)], recs[len(blobs):]
    bad = cubin_ref.check_one_item(recs)
    if bad is not None:
        return bad
    item["cubins"] = [r["ref"] for r in recs]
    for (oi, _raw), r in zip(exp, exp_recs):
        old = item["outputs"][oi]["expected"]
        item["outputs"][oi]["expected"] = {
            **r["ref"], **{k: v for k, v in old.items()
                           if k not in ("data_b64", "encoding")}}
    return 200, ([cubin_ref.public(r) for r in recs],
                 [oi for oi, _raw in exp], note)
