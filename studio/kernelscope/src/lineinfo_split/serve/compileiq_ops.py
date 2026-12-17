"""CompileIQ campaigns, run entirely through the selected KernelBox boundary
(the CompileIQ package never runs here). Campaigns are owned by actor plus
credential route, and winners are retained as inactive patches before activation.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import threading
from rsi_core import forksafe
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Tuple

from rsi_core.io import atomic_write_json, locked

from .. import kbox_client
from rsi_core import mcp as _rsi_mcp
from ..versions import resolve_snapshot
from .validate import _artifact_subdir, _atomic_output, _req_name, unknown_keys

# answer reuse: a positive answer goes stale only by a redeploy, an error briefly
_CAPS_TTL_S = 300.0
_CAPS_ERR_TTL_S = 20.0
_CAPS: dict = {}                       # boundary key -> (monotonic, row)
_CAPS_LOCK = forksafe.fresh(threading.Lock())

_CAMPAIGN_RE = re.compile(r"ciq_[0-9a-f]{24}")
_SETUP_HINT = ("compileiq_servers {} lists the KernelBox servers that offer "
               "CompileIQ; an operator enables it on one (KBOX_MCP_COMPILEIQ=1).")
_PRIVATE_CAMPAIGN_WHY = ("CompileIQ campaigns are unavailable in personal workspaces because they "
                         "require remote data to remain between operations.")


def _private_campaign_refusal(cfg):
    if not getattr(cfg, "private_workspace", False):
        return None
    return 409, {"ok": False, "stage": "request", "code": "private_campaign_lifetime",
                 "error": _PRIVATE_CAMPAIGN_WHY, "hint": "Use a shared workspace for CompileIQ."}

PREPARE_KEYS = frozenset({"name", "function", "version_id", "gpu_type", "budget",
                          "search_space", "bandwidth"})          # prepare and start
SERVERS_KEYS = frozenset({"fresh"})
CAPABILITIES_KEYS = frozenset({"fresh"})
STATUS_KEYS = frozenset({"campaign_id", "after"})
LIST_KEYS = frozenset({"limit"})
RESULT_KEYS = frozenset({"campaign_id", "include_request"})
CANCEL_KEYS = frozenset({"campaign_id"})
VALIDATE_KEYS = frozenset({"campaign_id", "budget"})
APPLY_KEYS = frozenset({"name", "function", "campaign_id"})


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


def _bool(body: dict, key: str) -> Optional[Tuple[int, dict]]:
    v = body.get(key, False)
    if not isinstance(v, bool):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": f"'{key}' must be a boolean or absent"}
    return None


def _boundary_name(cfg) -> Optional[str]:
    """The request's server by name (None on the unnamed single-boundary path)."""
    b = getattr(cfg, "boundary", None)
    if b:
        return b
    with _rsi_mcp.using(None):
        return _rsi_mcp.current_boundary_name()


# why a storeless KernelBox (server_status storeless: true) offers no CompileIQ: it keeps no store
# for a campaign's trials, so it lists no compileiq_* tool and nothing is sent. Only what is already
# known counts here (storeless_server(ask=False)): a probe would keep a session, and a storeless
# server that is asked anyway answers CompileIQ's own call as an unknown tool.
_STORELESS_REASON = "this server is storeless, so it keeps no CompileIQ campaigns"
_STORELESS_HINT = "run CompileIQ on a KernelBox server that keeps an artifact store"


def _mcp(cfg, tool: str, args: dict, *,
         timeout_s: float = 120.0) -> Tuple[Optional[dict], Optional[dict]]:
    """Call the boundary with no cached session, telling a call failure from a
    reported campaign failure; an unknown tool, or a storeless server, means CompileIQ is not
    offered."""
    try:
        with _rsi_mcp.using(getattr(cfg, "boundary", None)):
            if kbox_client.storeless_server(ask=False):
                where = _boundary_name(cfg)
                return None, {"ok": False, "stage": "mcp-tool", "code": "compileiq_not_offered",
                              "boundary": where,
                              "error": f"the KernelBox server {where or '(default)'} has no "
                                       f"CompileIQ tools: {_STORELESS_REASON}",
                              "hint": _STORELESS_HINT}
            reply = _rsi_mcp.call("compileiq_" + tool, args,
                                  timeout_s=timeout_s, keep_open=False)
    except kbox_client.KboxMcpError as exc:
        out = exc.to_payload()
        where = _boundary_name(cfg)
        out["boundary"] = where
        if _unknown_tool(exc):
            out.update(code="compileiq_not_offered",
                       error=f"the KernelBox server {where or '(default)'} "
                             "has no CompileIQ tools",
                       hint=_SETUP_HINT)
        return None, out
    if not isinstance(reply, dict):
        return None, {"ok": False, "stage": "kernelbox-mcp",
                      "error": f"compileiq_{tool} returned a non-object reply"}
    return reply, None


def _call(cfg, tool: str, args: dict, *, timeout_s: float = 120.0):
    reply, refusal = _mcp(cfg, tool, args, timeout_s=timeout_s)
    return 200, (reply if refusal is None else refusal)


def _posture(cfg) -> Optional[str]:
    """The request boundary's posture, sent with every campaign start."""
    with _rsi_mcp.using(getattr(cfg, "boundary", None)):
        return _rsi_mcp.posture()


def _unknown_tool(exc: "kbox_client.KboxMcpError") -> bool:
    """FastMCP's ``Unknown tool``: CompileIQ not offered, not unreachable."""
    return exc.stage == "mcp-tool" and "unknown tool" in str(exc).lower()


def _campaign_id(body: dict) -> Tuple[Optional[str], Optional[Tuple[int, dict]]]:
    cid = body.get("campaign_id")
    if not isinstance(cid, str) or not _CAMPAIGN_RE.fullmatch(cid):
        return None, (400, {"ok": False, "stage": "request",
                            "code": "bad_campaign_id",
                            "error": "'campaign_id' must be a CompileIQ campaign "
                                     "id (ciq_ + 24 hex)"})
    return cid, None


# The serve shares one boundary credential across users, hence actor plus route.
# The ledger lives in the workdir because data/*.json is served publicly.
LEDGER_FILE = "compileiq_campaigns.json"
LEDGER_SCHEMA = "lineinfo-split/compileiq-campaigns@1"
# campaigns kept (a KernelBox server keeps 256)
_LEDGER_MAX = 1024
_ELSEWHERE = ("A campaign started elsewhere (the kbox compileiq CLI, another "
              "serve or another user) is not reachable from here; `kbox "
              "compileiq list` shows the campaigns of your own KernelBox "
              "credential.")


class _LedgerUnreadable(RuntimeError):
    """The ledger exists but is not a compileiq-campaigns document."""


def _ledger_path(workdir: str) -> str:
    return os.path.join(workdir, LEDGER_FILE)


def _ledger_doc(path: str) -> dict:
    try:
        with open(path) as f:
            doc = json.load(f)
    except FileNotFoundError:
        return {"schema": LEDGER_SCHEMA, "campaigns": {}}
    except (OSError, ValueError) as exc:
        raise _LedgerUnreadable(f"{path} is unreadable "
                                f"({type(exc).__name__})") from None
    if not (isinstance(doc, dict) and doc.get("schema") == LEDGER_SCHEMA
            and isinstance(doc.get("campaigns"), dict)):
        raise _LedgerUnreadable(f"{path} is not a {LEDGER_SCHEMA} document")
    return doc


def _ledger(workdir: str) -> dict:
    """``{campaign_id: row}``; raises _LedgerUnreadable."""
    return _ledger_doc(_ledger_path(workdir))["campaigns"]


@contextlib.contextmanager
def _ledger_locked(workdir: str):
    """Exclusive read-modify-write of the ledger; an exception in the body skips the write."""
    path = _ledger_path(workdir)
    with locked(path):
        doc = _ledger_doc(path)
        yield doc["campaigns"]
        atomic_write_json(path, doc, indent=1, sort_keys=True, mode=0o644, fsync_dir=True)


def _route(cfg) -> Optional[str]:
    """The credential route owning campaigns; a matching single-boundary URL never borrows a registry credential."""
    b = getattr(cfg, "boundary", None)
    if b:
        return b
    with _rsi_mcp.using(None):
        return (_rsi_mcp.current_boundary_name()
                if _rsi_mcp.is_named_boundary() else None)


def _principal(cfg) -> Optional[str]:
    """The request's verified actor, or None."""
    who = getattr(cfg, "actor", None)
    return who if isinstance(who, str) and who and who != "unknown" else None


def _no_principal() -> Tuple[int, dict]:
    return 403, {"ok": False, "stage": "request", "code": "no_principal",
                 "error": "a CompileIQ campaign belongs to the user who "
                          "started it, and this request names no verified user",
                 "hint": "open CUDA Explorer through its gateway, or from the "
                         "serve's own machine"}


def _ledger_refusal(exc: Exception) -> Tuple[int, dict]:
    return 409, {"ok": False, "stage": "ledger", "code": "ledger_unreadable",
                 "error": f"{exc}, so no campaign can be matched to its user",
                 "hint": f"repair the serve workdir's {LEDGER_FILE}; removing "
                         "it forgets every campaign this serve started"}


def _record(cfg, cid: str, name: str, function: str, **extra) -> None:
    """Record ``cid`` for the request's actor and server; raises OSError or _LedgerUnreadable."""
    row = {"actor": _principal(cfg), "boundary": _route(cfg),
           "name": name, "function": function,
           "started_ns": time.time_ns(), **extra}
    with _ledger_locked(cfg.workdir) as campaigns:
        campaigns[cid] = row
        started = {k: r.get("started_ns") if isinstance(r, dict) else None
                   for k, r in campaigns.items()}
        oldest = sorted((k for k in campaigns if k != cid),
                        key=lambda k: started[k] if isinstance(started[k], int) else 0)
        for k in oldest[:max(0, len(campaigns) - _LEDGER_MAX)]:
            del campaigns[k]


def _owned(cfg, cid: str) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    """``(row, None)`` when this serve started ``cid`` for this actor and server, else ``(None, refusal)``."""
    who = _principal(cfg)
    if who is None:
        return None, _no_principal()
    try:
        row = _ledger(cfg.workdir).get(cid)
    except _LedgerUnreadable as exc:
        return None, _ledger_refusal(exc)
    route = _route(cfg)
    if isinstance(row, dict) and row.get("actor") == who \
            and row.get("boundary") == route:
        return row, None
    here = route or "the serve's default KernelBox server"
    if isinstance(row, dict) and row.get("actor") == who:
        error = (f"campaign {cid} runs on "
                 f"{row.get('boundary') or 'the default KernelBox server'}, "
                 f"not on {here}")
    else:
        error = f"this serve started no CompileIQ campaign {cid} for you on {here}"
    return None, (404, {"ok": False, "stage": "request", "code": "unknown_campaign",
                        "campaign_id": cid, "boundary": route, "error": error,
                        "hint": _ELSEWHERE})


def _mine(cfg) -> Tuple[Optional[set], Optional[Tuple[int, dict]]]:
    """Ids this serve started for the request's actor on its server."""
    who = _principal(cfg)
    if who is None:
        return None, _no_principal()
    try:
        ledger = _ledger(cfg.workdir)
    except _LedgerUnreadable as exc:
        return None, _ledger_refusal(exc)
    route = _route(cfg)
    return {cid for cid, row in ledger.items() if isinstance(row, dict)
            and row.get("actor") == who and row.get("boundary") == route}, None


def _recorded(cfg, reply: dict, name: str, function: str, **extra):
    """Record a started campaign, cancelling it if its owner cannot be recorded."""
    cid = reply.get("campaign_id")
    if not isinstance(cid, str) or not _CAMPAIGN_RE.fullmatch(cid):
        return 200, {"ok": False, "stage": "kernelbox-mcp",
                     "error": "the KernelBox server started a campaign but "
                              "returned no campaign id"}
    try:
        _record(cfg, cid, name, function, **extra)
    except (OSError, _LedgerUnreadable) as exc:
        _call(cfg, "cancel", {"campaign_id": cid})
        return 409, {"ok": False, "stage": "ledger", "code": "ledger_write",
                     "campaign_id": cid,
                     "error": f"campaign {cid} could not be recorded for you "
                              f"({exc}); it was cancelled"}
    return 200, reply


class _NotOffered(Exception):
    """A server that offers no CompileIQ, known without asking it."""


def _probe(name: Optional[str], fresh: bool) -> dict:
    """One server's row: ``offered``, ``available`` (engine, ptxas, artifact store), else why not."""
    key = name or ""
    now = time.monotonic()
    with _CAPS_LOCK:
        hit = _CAPS.get(key)
    if hit is not None and not fresh:
        age = now - hit[0]
        ttl = _CAPS_ERR_TTL_S if hit[1].get("error") else _CAPS_TTL_S
        if age < ttl:
            return dict(hit[1], cached_s=round(age, 1))
    row: dict = {"offered": None, "available": False}
    try:
        # None: the single-boundary path, pinned even with a named default (rsi_core.mcp.UNNAMED)
        with _rsi_mcp.using(name if name else _rsi_mcp.UNNAMED):
            if kbox_client.storeless_server(ask=False):
                raise _NotOffered(_STORELESS_REASON)
            # probing every named server must leave no session (or heartbeat) behind
            r = _rsi_mcp.call("compileiq_capabilities", {}, timeout_s=45,
                              keep_open=False)
        store = r.get("artifact_store")
        row = {"offered": True,
               "available": bool(r.get("available")) and store is not False,
               "version": r.get("version"),
               "objectives": r.get("objectives"),
               "artifact_store": store}
        if not r.get("available"):
            row["reason"] = r.get("reason") or "CompileIQ is not installed"
            if r.get("hint"):
                row["hint"] = r["hint"]
        elif store is False:
            row["reason"] = ("the server has no MCP artifact store, which "
                             "CompileIQ campaigns need")
    except _NotOffered as exc:
        row = {"offered": False, "available": False, "reason": str(exc)}
    except kbox_client.KboxMcpError as exc:
        if _unknown_tool(exc):
            row = {"offered": False, "available": False,
                   "reason": "this server has no CompileIQ tools"}
        else:
            row = {"offered": None, "available": False,
                   "error": str(exc)[:400], "stage": exc.stage}
    except Exception as exc:                     # a probe must never 500
        row = {"offered": None, "available": False,
               "error": f"{type(exc).__name__}: {exc}"[:400],
               "stage": "internal"}
    with _CAPS_LOCK:
        _CAPS[key] = (time.monotonic(), row)
    return dict(row)


def _op_compileiq_servers(cfg, body: dict) -> Tuple[int, dict]:
    """Which of this serve's KernelBox servers offer CompileIQ: one row per
    named server (``offered``, ``available``, ``version`` or why not), and a
    ``suggested`` server — the request's own when it offers CompileIQ, else
    the first that does.  Answers are cached for five minutes; ``fresh``
    asks again.  No GPU work."""
    t0 = time.monotonic()
    bad = unknown_keys(body, SERVERS_KEYS, "compileiq_servers") or _bool(body, "fresh")
    if bad is not None:
        return bad
    private = _private_campaign_refusal(cfg)
    if private is not None:
        return 200, {"ok": True, "servers": [{"name": None, "label": "Personal workspace",
            "offered": True, "available": False, "reason": _PRIVATE_CAMPAIGN_WHY,
            "code": "private_campaign_lifetime"}], "suggested": None, "default_boundary": None,
            "hint": private[1]["hint"], "elapsed_ms": _ms(t0)}
    fresh = bool(body.get("fresh", False))
    reg = _rsi_mcp.boundaries()
    named = [(b.get("name"), b.get("label") or b.get("name"))
             for b in reg.get("boundaries") or [] if b.get("name")]
    # the single-boundary path is a server too, reached by requests without a boundary
    with _rsi_mcp.using(getattr(cfg, "boundary", None)):
        unnamed_default = (not _rsi_mcp.is_named_boundary()
                           and _rsi_mcp.endpoint_url() is not None)
    targets = list(named)
    if not named or unnamed_default:
        targets.append((None, "this serve's KernelBox server"))
    with ThreadPoolExecutor(max_workers=min(8, len(targets)),
                            thread_name_prefix="ciq-probe") as ex:
        rows = list(ex.map(lambda t: _probe(t[0], fresh), targets))
    servers = [{"name": n, "label": label, **row}
               for (n, label), row in zip(targets, rows)]
    mine = _boundary_name(cfg)
    ready = [s["name"] for s in servers if s.get("available")]
    suggested = mine if mine in ready else (ready[0] if ready else None)
    return 200, {"ok": True, "servers": servers, "suggested": suggested,
                 "default_boundary": mine,
                 **({"registry_error": reg["error"]} if reg.get("error") else {}),
                 "hint": None if ready else _SETUP_HINT,
                 "elapsed_ms": _ms(t0)}


def _op_compileiq_capabilities(cfg, body: dict) -> Tuple[int, dict]:
    """CompileIQ on the request's KernelBox server: the engine, ptxas and the
    artifact store, or why not (``offered: false`` when the server has no
    CompileIQ tools at all).  No GPU work."""
    bad = unknown_keys(body, CAPABILITIES_KEYS, "compileiq_capabilities") or _bool(body, "fresh")
    if bad is not None:
        return bad
    if _private_campaign_refusal(cfg) is not None:
        return 200, {"ok": True, "offered": True, "available": False,
                     "code": "private_campaign_lifetime", "reason": _PRIVATE_CAMPAIGN_WHY,
                     "boundary": getattr(cfg, "boundary", None)}
    where = _boundary_name(cfg)
    row = _probe(where, bool(body.get("fresh", False)))
    if row.get("error"):
        return 200, {"ok": False, "stage": row.get("stage") or "kernelbox-mcp",
                     "error": row["error"], "boundary": where}
    return 200, {"ok": True, "boundary": where, **row}


# the ptxas options the engine accepts (kernelbox/compileiq.py); -v only reports
_PTXAS_KEEP = re.compile(r"--?maxrregcount=[1-9][0-9]{0,2}|--?fmad=(?:true|false)"
                         r"|--?allow-expensive-optimizations=(?:true|false)")


def _ptxas_flags(art: dict):
    """The ptxas flags reproducing the artifact's ptxas step (the last -O wins;
    register cap and fmad carry over), or a refusal for anything else."""
    level = art.get("ptxas_opt") or "-O3"
    keep: dict = {}                       # option -> flag, last one wins
    forwarded = []
    toks = [str(t) for t in art.get("nvcc_flags") or []]
    i = 0
    while i < len(toks):
        f = toks[i]
        i += 1
        if f in ("-Xptxas", "--ptxas-options", "-Xptxas=", "--ptxas-options="):
            if i >= len(toks):
                return None, f"{f} ends the build's flags without a value"
            forwarded.extend(toks[i].split(","))
            i += 1
            continue
        m = re.fullmatch(r"(?:-Xptxas|--ptxas-options)=(.+)", f)
        if m:
            forwarded.extend(m.group(1).split(","))
            continue
        if f in ("-G", "--device-debug"):
            return None, ("this is a device-debug build (-G); tune a build "
                          "without it")
        if f.startswith("--apply-controls"):
            return None, "this build already applies ptxas controls"
        m = re.fullmatch(r"--?(maxrregcount|fmad)=(.+)", f)
        if m and _PTXAS_KEEP.fullmatch(f):
            keep[m.group(1)] = f"--{m.group(1)}={m.group(2)}"
    for opt in (o.strip() for o in forwarded):
        if not opt or opt in ("-v", "--verbose"):
            continue
        m = re.fullmatch(r"-O([0-3])|--opt-level=([0-3])", opt)
        if m:
            level = "-O" + (m.group(1) or m.group(2))
            continue
        if _PTXAS_KEEP.fullmatch(opt):
            name, value = opt.lstrip("-").split("=", 1)
            keep[name] = f"--{name}={value}"
            continue
        return None, (f"this build forwards the ptxas option {opt!r}, which a "
                      "campaign cannot reproduce; export the campaign through "
                      "the CLI (kbox compileiq) to decide its flags yourself")
    return [level, *keep.values()], None


def _inline_sass_refusal(cfg, name: str) -> Optional[Tuple[int, dict]]:
    """Inline SASS builds cannot be tuned: their PTX is the marker twin's, so a
    winner would drop the __sass__ blocks."""
    from .edit_base import build_blocks
    blocks = build_blocks(cfg, name)
    if blocks <= 0:
        return None
    return 409, {"ok": False, "stage": "resolve", "code": "inline_sass_build",
                 "blocks": blocks,
                 "error": "CompileIQ tunes ptxas on this build's PTX, and an "
                          "inline SASS build's PTX is its marker twin: the "
                          f"{blocks} __sass__ block(s) are patched in after "
                          "ptxas, so every winner would be a program without "
                          "them. Tune a build without __sass__ blocks."}


def _prepare(cfg, body: dict, *, share: bool = False) -> Tuple[int, dict]:
    """The frozen campaign request. ``share``: it goes to an agent's own ``kbox compileiq start
    --request``, another KernelBox client than this serve, so every blob this serve staged for its
    case is named by a shared copy (cubin_ref.share_item_refs), as run's dry_run "submit" names
    them. A campaign this serve starts runs as the client that staged them, and leaves them."""
    name, err = _req_name(body)
    if err:
        return err
    refusal = _inline_sass_refusal(cfg, name)
    if refusal is not None:
        return refusal
    vid = body.get("version_id")
    if vid is not None and (not isinstance(vid, str) or not vid):
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "'version_id' must be a version id string or absent"}
    token = vid or name + ".json"
    desc, art = resolve_snapshot(cfg.data_dir, token, kernel=name)
    if not desc or not art:
        return 409, {"ok": False, "stage": "resolve", "code": "no_snapshot",
                     "error": "the selected version has no intact snapshot — "
                              "build the kernel first"}
    ptx = art.get("ptx_source")
    if not isinstance(ptx, str) or not ptx.strip():
        return 409, {"ok": False, "stage": "resolve", "code": "no_ptx",
                     "error": "this version kept no PTX — rebuild it from its "
                              "CUDA source before tuning"}
    function = body.get("function")
    if not isinstance(function, str) or function not in (art.get("functions") or {}):
        return 400, {"ok": False, "stage": "request", "code": "bad_function",
                     "error": "'function' must name a compiled kernel of this "
                              "version"}
    for key in ("budget", "search_space", "bandwidth"):
        v = body.get(key)
        if v is not None and not isinstance(v, dict):
            return 400, {"ok": False, "stage": "request", "code": "bad_request",
                         "error": f"'{key}' must be an object"}
    flags, why = _ptxas_flags(art)
    if why is not None:
        return 409, {"ok": False, "stage": "resolve", "code": "ptxas_options",
                     "error": why}
    # freeze the launch tab's whole resolved contract through the ordinary resolver
    from .run import export_launch
    run_body = {"name": name, "function": function, "plan": True,
                "readback_elements": {"inputs": "0", "outputs": "0"}}
    if body.get("gpu_type") is not None:
        run_body["gpu_type"] = body["gpu_type"]
    # a request to share keeps the bytes its encoder stages, so a blob KernelBox evicted while the
    # staged memo still named it is staged again before it is shared
    recording = kbox_client._recording_staged_blobs() if share else contextlib.nullcontext({})
    with recording as staged_blobs:
        launch, refusal = export_launch(cfg, run_body, kind="compileiq")
    if refusal is not None:
        return refusal
    raw = base64.b64decode(launch["item"]["cubins"][0], validate=True)
    sha = hashlib.sha256(raw).hexdigest()
    if sha != (desc.get("hashes") or {}).get("cubin_sha256"):
        return 409, {"ok": False, "stage": "resolve", "code": "stale_version",
                     "error": "the selected version is not the kernel's current "
                              "build — select the current version before "
                              "tuning"}
    if share:
        from . import cubin_ref
        with _rsi_mcp.using(getattr(cfg, "boundary", None)):
            bad = cubin_ref.share_item_refs(launch["item"], boundary=_boundary_name(cfg),
                                            blobs=staged_blobs)
        if bad is not None:
            return bad
    provenance = {"artifact_name": name, "function": function,
                  "version_id": desc["id"], "baseline_cubin_sha256": sha,
                  "boundary": _boundary_name(cfg),
                  "nvcc_flags": art.get("nvcc_flags"),
                  "correctness": "byte-exact comparison of every writable "
                                 "buffer against the selected baseline"}
    request = {"ptx": ptx, "arch": art["arch"], "ptxas_flags": flags,
               "cases": [{"item": launch["item"],
                          "compare_outputs": launch["compare_outputs"],
                          **({"host_sm_count": launch["host_sm_count"]}
                             if launch.get("host_sm_count") else {})}],
               "label": function, "provenance": provenance,
               "budget": body.get("budget") or {},
               "search_space": body.get("search_space") or {}}
    if body.get("bandwidth") is not None:
        request["bandwidth"] = body["bandwidth"]
    return 200, {"ok": True, "name": name, "request": request,
                 "gpu_type": launch["gpu_type"], "launch": launch["launch"],
                 "params": launch["params"], "version_id": desc["id"],
                 "boundary": provenance["boundary"]}


def _op_compileiq_prepare(cfg, body: dict) -> Tuple[int, dict]:
    """Freeze a CompileIQ campaign request from the selected version's
    retained PTX and the kernel's saved launch plan, without starting it:
    what ``kbox compileiq start --request`` takes.  No GPU work."""
    bad = unknown_keys(body, PREPARE_KEYS, "compileiq_prepare")
    if bad is not None:
        return bad
    return _prepare(cfg, body, share=True)


def _op_compileiq_start(cfg, body: dict) -> Tuple[int, dict]:
    """Start and record the prepared campaign for this actor and boundary.
    """
    bad = unknown_keys(body, PREPARE_KEYS, "compileiq_start")
    if bad is not None:
        return bad
    private = _private_campaign_refusal(cfg)
    if private is not None:
        return private
    if _principal(cfg) is None:
        return _no_principal()
    try:
        _ledger(cfg.workdir)       # an unrecordable campaign is not started
    except _LedgerUnreadable as exc:
        return _ledger_refusal(exc)
    code, prepared = _prepare(cfg, body)
    if not prepared.get("ok"):
        return code, prepared
    args = {"request": prepared["request"], "gpu_type": prepared["gpu_type"]}
    posture = _posture(cfg)
    if posture:
        args["posture"] = posture
    code, result = _call(cfg, "start", args)
    if not result.get("ok"):
        return code, result
    code, result = _recorded(cfg, result, prepared["name"],
                             prepared["request"]["provenance"]["function"])
    if result.get("ok"):
        result.update(name=prepared["name"], version_id=prepared["version_id"],
                      boundary=prepared["boundary"])
    return code, result


def _op_compileiq_list(cfg, body: dict) -> Tuple[int, dict]:
    """Show this actor and route within the boundary credential newest 100 campaigns.
    """
    bad = unknown_keys(body, LIST_KEYS, "compileiq_list")
    if bad is not None:
        return bad
    limit = body.get("limit", 100)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        return 400, {"ok": False, "stage": "request", "code": "bad_request",
                     "error": "'limit' must be 1..100"}
    mine, refusal = _mine(cfg)
    if refusal is not None:
        return refusal
    if not mine:
        return 200, {"ok": True, "campaigns": []}
    code, reply = _call(cfg, "list", {"limit": 100}, timeout_s=60)
    if not reply.get("ok"):
        return code, reply
    rows = [c for c in reply.get("campaigns") or []
            if isinstance(c, dict) and c.get("campaign_id") in mine]
    return code, dict(reply, campaigns=rows[:limit])


_CAMPAIGN_KEYS = {
    "status": STATUS_KEYS, "result": RESULT_KEYS, "cancel": CANCEL_KEYS,
    "validate": VALIDATE_KEYS, "apply": APPLY_KEYS,
}


def _campaign(cfg, body: dict, verb: str) -> Tuple[int, dict]:
    """Validate a closed campaign request and match actor and credential route.
    Validation may start a new campaign; apply imports retained bytes only after
    ownership and baseline checks."""
    bad = unknown_keys(body, _CAMPAIGN_KEYS[verb], "compileiq_" + verb)
    if bad is not None:
        return bad
    if verb == "result":
        bad = _bool(body, "include_request")
        if bad is not None:
            return bad
    if verb == "apply":
        name, bad = _req_name(body)
        if bad:
            return bad
    cid, bad = _campaign_id(body)
    if bad:
        return bad
    if verb == "status":
        after = body.get("after", 0)
        if isinstance(after, bool) or not isinstance(after, int) or not 0 <= after <= 512:
            return 400, {"ok": False, "stage": "request", "code": "bad_request",
                         "error": "'after' must be a trial cursor 0..512"}
    if verb == "validate":
        budget = body.get("budget")
        if budget is None:
            budget = {}
        if not isinstance(budget, dict):
            return 400, {"ok": False, "stage": "request", "code": "bad_request",
                         "error": "'budget' must be an object or absent"}
    row, refusal = _owned(cfg, cid)
    if refusal is not None:
        return refusal
    if verb == "status":
        return _call(cfg, "status", {"campaign_id": cid, "after": after}, timeout_s=60)
    if verb == "cancel":
        return _call(cfg, "cancel", {"campaign_id": cid}, timeout_s=120)
    if verb == "apply":
        return _apply(cfg, body, cid, name, row)
    if verb == "validate":
        args = {"validate_campaign_id": cid, "request": {"budget": budget}}
        posture = _posture(cfg)
        if posture:
            args["posture"] = posture
        code, result = _call(cfg, "start", args)
        if not result.get("ok"):
            return code, result
        return _recorded(cfg, result, row.get("name"), row.get("function"),
                         validates=cid)

    code, res = _call(cfg, "result", {"campaign_id": cid,
                                      "include_request": bool(body.get("include_request",
                                                                       False))},
                      timeout_s=90)
    win = res.get("winner") if isinstance(res, dict) else None
    if isinstance(win, dict) and isinstance(win.get("cubin_b64"), str):
        # cubin bytes always carry their verdict (a server-built winner: unverified)
        from . import cubin_verdict
        try:
            win["verdict"] = cubin_verdict(base64.b64decode(win["cubin_b64"], validate=True))
        except ValueError:
            win["verdict"] = {"state": "unverified", "line": "unverified (unreadable bytes)"}
    return code, res


def _op_compileiq_status(cfg, body: dict) -> Tuple[int, dict]:
    """Read campaign progress and up to 64 trials after the requested cursor."""
    return _campaign(cfg, body, "status")


def _op_compileiq_result(cfg, body: dict) -> Tuple[int, dict]:
    """Read full campaign evidence and the validated improvement's winner bytes."""
    return _campaign(cfg, body, "result")


def _op_compileiq_cancel(cfg, body: dict) -> Tuple[int, dict]:
    """Stop a campaign and drain its compiler, search and GPU work."""
    return _campaign(cfg, body, "cancel")


def _op_compileiq_validate(cfg, body: dict) -> Tuple[int, dict]:
    """Start fresh validation on the same server with pinned campaign inputs."""
    private = _private_campaign_refusal(cfg)
    if private is not None:
        return private
    return _campaign(cfg, body, "validate")


def _op_compileiq_apply(cfg, body: dict) -> Tuple[int, dict]:
    """Retain and activate a validated winner; refuse foreign or changed bases."""
    return _campaign(cfg, body, "apply")


def _apply(cfg, body: dict, cid: str, name: str, row: dict) -> Tuple[int, dict]:
    """Retain the validated winner, pinned, before activating it; rebuilds refuse
    and remote call failures keep their own error rather than "no_winner"."""
    if row.get("name") != name or row.get("function") != body.get("function"):
        return 409, {"ok": False, "stage": "apply", "code": "other_kernel",
                     "error": "the campaign belongs to a different kernel"}
    result, failure = _mcp(cfg, "result", {"campaign_id": cid}, timeout_s=90)
    if failure is not None:
        # the call failed (auth, connect, refusal): its own stage, code and hint
        return 200, dict(failure, campaign_id=cid, name=name,
                         function=body.get("function"))
    winner = result.get("winner")
    if (not result.get("ok") or not isinstance(winner, dict)
            or not (result.get("validation") or {}).get("validated")):
        return 409, {"ok": False, "stage": "apply", "code": "no_winner",
                     "campaign_id": cid,
                     "error": result.get("error")
                     or "this campaign has no validated improvement to apply"}
    provenance = result.get("provenance") or {}
    if (provenance.get("artifact_name") != name
            or provenance.get("function") != body.get("function")):
        return 409, {"ok": False, "stage": "apply", "code": "other_kernel",
                     "error": "the campaign belongs to a different kernel"}
    refusal = _inline_sass_refusal(cfg, name)
    if refusal is not None:
        return refusal
    base_sha = provenance.get("baseline_cubin_sha256")
    if not isinstance(base_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", base_sha):
        return 409, {"ok": False, "stage": "apply", "code": "no_baseline",
                     "error": "the campaign does not record the base cubin it "
                              "measured, so its winner cannot be tied to this "
                              "build"}
    try:
        cubin = base64.b64decode(winner["cubin_b64"], validate=True)
        acf = base64.b64decode(winner["acf_b64"], validate=True)
        if (hashlib.sha256(cubin).hexdigest() != winner["cubin_sha256"]
                or hashlib.sha256(acf).hexdigest() != winner["acf_sha256"]):
            raise ValueError("winner SHA256 mismatch")
        if not cubin.startswith(b"\x7fELF"):
            raise ValueError("the winner is not an ELF cubin")
        from .edit import _snapshot_cubin_variant, reused_version
        from .patches import (_find_cubin, _generation, _load_patches,
                              _locked_patches_update, _op_patch_history,
                              _record_prebuilt_patch, _sha256_file)

        def rebuilt():
            """Whether the base cubin is still the measured one, in this import's generation."""
            base_now = _find_cubin(cfg, name)
            return (base_now is None or _sha256_file(base_now) != base_sha
                    or _generation(_load_patches(cfg.workdir, name)) != base_gen)
        base_gen = _generation(_load_patches(cfg.workdir, name))
        if rebuilt():
            return 409, {"ok": False, "stage": "apply", "code": "rebuilt",
                         "error": "the kernel was rebuilt after the campaign "
                                  "measured it — its winner belongs to the old "
                                  "build; start a new campaign on this one"}
        directory, err = _artifact_subdir(cfg.workdir, name, "compileiq")
        if err:
            raise ValueError(err)
        stem = hashlib.sha256(cubin).hexdigest()
        for suffix, raw in ((".cubin", cubin), (".acf", acf)):
            with _atomic_output(os.path.join(directory, stem + suffix), "wb") as stream:
                stream.write(raw)
        with _atomic_output(os.path.join(directory, stem + ".json")) as stream:
            json.dump({k: v for k, v in result.items() if k != "winner"}, stream)
        entry = {"kind": "compileiq", "function": body["function"],
                 "requested_sass": "<compileiq>",
                 "canonical_sass": "NVIDIA CompileIQ validated ptxas controls",
                 "campaign_id": result.get("campaign_id"),
                 "boundary": _boundary_name(cfg),
                 "validation": result["validation"],
                 "acf_sha256": winner["acf_sha256"],
                 "verification": "passed"}
        # retained inactive first: the version snapshot must succeed before activation
        _history, patch = _record_prebuilt_patch(
            cfg, name, entry, os.path.join("compileiq", stem + ".cubin"),
            based_on=0, expect_base_sha=base_sha, expect_generation=base_gen,
            expect_source_sha=stem, activate=False)
        pid = patch["id"]
        alias = f"patch:{name}:p{pid}"
        if patch.get("reused"):
            # bytes this kernel already holds: the reply names their existing version, and no version is saved
            version, evidence = reused_version(cfg, name, patch)
            alias = patch.get("version_alias") or alias
        else:
            version, evidence = _snapshot_cubin_variant(
                cfg, name, os.path.join(cfg.workdir, name, patch["cubin"]),
                label=f"{body['function']} · CompileIQ", alias=alias,
                lineage={"kind": "sass-patch", "engine": "NVIDIA CompileIQ",
                         "parent_id": provenance.get("version_id"),
                         "base_alias": f"current:{name}", "patch_ids": [pid],
                         "patch_id": pid, "campaign_id": result.get("campaign_id")})
            fields = {"version_id": version["id"], "version_alias": alias,
                      "version_attribution": evidence}

            def stamp(current):
                rec = (current.get("patches") or {}).get(str(pid))
                if not isinstance(rec, dict):
                    return False
                rec.update(fields)
                return True
            _locked_patches_update(cfg.workdir, name, stamp, cfg)
        # a rebuild in between emptied the history: keep the snapshot, never run it
        if rebuilt():
            return 409, {"ok": False, "stage": "apply", "code": "rebuilt",
                         "version_id": version["id"],
                         "error": "the kernel was rebuilt while the winner was "
                                  "being imported; its version was kept but "
                                  "nothing was activated"}
        code, activated = _op_patch_history(
            cfg, {"name": name, "op": "activate", "patch_id": pid})
        if not activated.get("ok"):
            return code, activated
        return 200, {"ok": True, "stage": "done", "name": name, "applied": True,
                     "patch_id": pid, "version_id": version["id"],
                     **({"reused": True} if patch.get("reused") else {}),
                     "version_alias": alias, "version_attribution": evidence,
                     "campaign_id": result.get("campaign_id"),
                     **{k: activated[k] for k in
                        ("stack", "patches", "active_patch", "history",
                         "sass_blocks")
                        if k in activated}}
    except (ValueError, OSError, KeyError) as exc:
        return 409, {"ok": False, "stage": "apply", "code": "apply_refused",
                     "error": str(exc)}
    except Exception as exc:
        return 409, {"ok": False, "stage": "apply", "code": "apply_refused",
                     "error": f"{type(exc).__name__}: {exc}"}
