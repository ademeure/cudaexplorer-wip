"""The call log: one JSON line per call the serve answers, at ``<workdir>/.calllog/calls.jsonl``,
so the owner sees which surface, tool and client every call comes from
(``scripts/calllog_report.py`` summarises one).

A call is a POST of an op or route under ``/api/`` (an unknown endpoint is not one), an MCP
``initialize`` or ``tools/call`` (a malformed one too), or an import the inbox dispatches. Not
calls: GETs (the web UI's polls), pings, tool lists, and QUIET_OPS, the ones nobody sends on purpose
(the web UI's launch preview on every subject or verb switch, its idle lint, the edit-warm kick, the
ledger's read: the ops the stage ledger skips too; and the CompileIQ status the UI polls every
1.5 s), which would crowd every other call out. A record holds the call's facts, never what it
carried (no body, source, token, header value or file; a tool name the caller made up is logged as
op ``unknown``):

    {"time": "2026-10-14T06:40:01Z", "op": "sassrun", "transport": "mcp", "tool": "run",
     "client": "claude-code", "actor": "agent:kscope", "ms": 45012, "outcome": "pending"}

``transport``: ``mcp`` (POST /mcp); ``ui`` (a browser, the serve's own test,
``principal._is_browser``: the serve sends no CORS headers, so a browser posts JSON only from the
web UI's origin); ``cli`` (KernelScope's own command-line clients: a User-Agent product starting
``kscope-``, as kscope_capture sends, or the import inbox its directory sink fills); ``http`` (any
other client). ``client``: the MCP clientInfo name on ``initialize``, else the User-Agent's product
without its version (``browser`` for a browser); absent when the request names none. ``actor``:
``principal.resolve_actor``. ``outcome``: ``ok``, ``pending`` (a run past its wait_s), ``failed``
(a finished negative answer, ``ok: false`` at stage ``done``, which dispatch does not count as a
refusal either), ``refused`` (any other ``ok: false``; ``code`` is the refusal's), ``error`` (HTTP
5xx or an internal failure).

The writer, its rotation and the outcome rule are ``rsi_core.calllog``, which keeps the log at
``<workdir>/.calllog/`` under 8 MB and never fails a call. ``KSCOPE_CALLLOG=0`` turns the log off.
"""
from __future__ import annotations

import os
from typing import Optional

from rsi_core import calllog as _log

from .principal import _is_browser
from .stage_ledger import _SKIP_OPS as _LEDGER_SKIPS

ENV = "KSCOPE_CALLLOG"
DIR = ".calllog"
QUIET_OPS = _LEDGER_SKIPS | {"compileiq_status"}
_token = _log.token


def client_of(headers) -> Optional[str]:
    """The client the User-Agent names: ``browser``, or its first product without the version."""
    if _is_browser(headers):
        return "browser"
    ua = (headers.get("User-Agent") or "").strip()
    return _token(ua.split()[0].split("/")[0]) if ua else None


def transport_of(path: str, client: Optional[str]) -> str:
    if path == "/mcp":
        return "mcp"
    if client == "browser":
        return "ui"
    return "cli" if (client or "").startswith("kscope-") else "http"


def record(workdir: str, op: str, transport: str, code: int, payload, *, t0=None, actor=None,
           tool=None, client=None) -> None:
    """Append one call's record to ``workdir``'s log: ``t0`` is its ``time.monotonic()`` start.
    Never raises."""
    if os.environ.get("KSCOPE_CALLLOG", "").strip() == "0":
        return
    _log.record(os.path.join(workdir, DIR), op, transport, code, payload, t0=t0, actor=actor,
                tool=tool, client=client, quiet=QUIET_OPS, off_hint=f"{ENV}=0")


def note(handler, code: int, payload) -> None:
    """Log the POST ``handler`` is answering with ``(code, payload)``, once: a reply whose send
    failed is followed by a 500 that is the same call. An MCP call is what the binding put in
    ``handler._call`` ({op, tool?, client?, code?, payload?}); /mcp without it is not a call.
    Never raises."""
    try:
        if handler.command != "POST" or getattr(handler, "_noted", False):
            return
        handler._noted = True
        path = handler.path.split("?", 1)[0]
        call = getattr(handler, "_call", None) or {}
        if path == "/mcp":
            if not call:
                return
            code, payload, op = call.get("code", code), call.get("payload", payload), call["op"]
        else:
            op = path[len("/api/"):] if path.startswith("/api/") else ""
            if not op or (isinstance(payload, dict) and payload.get("code") == "unknown_endpoint"):
                return
        client = _token(call.get("client")) or client_of(handler.headers)
        # in the caller's own workspace, so a person's call records go with their workspace
        record(handler.server.workdir, op, transport_of(path, client), code, payload,
               t0=getattr(handler, "_t_recv", None), actor=getattr(handler, "_actor", None),
               tool=call.get("tool"), client=client)
    except Exception:                          # noqa: BLE001 — an odd request is not a call
        pass
