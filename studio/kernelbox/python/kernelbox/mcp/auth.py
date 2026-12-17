"""Authentication: bearer tokens (this module and settings.py are the only
readers of ``os.environ``; tokens never enter ``Settings``, whose repr can reach
a log), the ASGI wrappers, the per-request identity contextvars, sub-clients,
and the path allowlist."""
from __future__ import annotations

import contextvars
import hashlib
import hmac
import importlib.metadata
import inspect
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from rsi_core import http_guard

from kernelbox.mcp.settings import env_value as _setting

log = logging.getLogger("kbox.mcp")


#: The token variables, in the order ``state._load_tokens`` consults them:
#: a JSON table, a comma list of ``token[:agent]``, one admin token, and a
#: JSON table merged on top of whichever of the first three applied.
TOKEN_ENV = ("KBOX_MCP_TOKENS_JSON", "KBOX_MCP_TOKENS", "KBOX_MCP_TOKEN",
             "KBOX_MCP_EXTRA_TOKENS_JSON")


def env_tokens(env=None) -> dict[str, str | None]:
    env = os.environ if env is None else env
    return {name: env.get(name) for name in TOKEN_ENV}


def tokens_configured(env=None) -> bool:
    """Whether the environment names a token source (else Mode C makes a local admin token)."""
    raw = env_tokens(env)
    return bool(raw["KBOX_MCP_TOKEN"] or raw["KBOX_MCP_TOKENS"]
                or raw["KBOX_MCP_TOKENS_JSON"])


def _mcp_authenticated_user(owner_key: str, tier: str, *, required: bool = False):
    """Build an MCP SDK AuthenticatedUser when the optional mcp extra is installed.

    When ``required`` is True (stateful HTTP/SSE sessions), missing SDK owner
    support raises instead of failing open with ``None``.
    """
    try:
        from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
        from mcp.server.auth.provider import AccessToken
        return AuthenticatedUser(AccessToken(token="", client_id=owner_key, scopes=[tier]))
    except (ImportError, AttributeError) as exc:
        if required:
            raise RuntimeError(
                "Stateful MCP sessions require mcp>=1.30.0 with AuthenticatedUser "
                "and AccessToken to enforce per-token session ownership"
            ) from exc
        return None


def _code_has_name(code, target: str) -> bool:
    """Return True when ``code`` or any nested code object references ``target``."""
    names = getattr(code, "co_names", ()) + getattr(code, "co_varnames", ()) + getattr(code, "co_freevars", ()) + getattr(code, "co_cellvars", ())
    if target in names:
        return True
    for const in getattr(code, "co_consts", ()):
        if getattr(const, "co_code", None) is not None and _code_has_name(const, target):
            return True
    return False


def _attr_has_code_name(obj, target: str) -> bool:
    """Inspect a function, bound/classmethod/staticmethod, or property for a code reference."""
    candidates = (obj.fget, obj.fset, obj.fdel) if isinstance(obj, property) else (getattr(obj, "__func__", obj),)
    for fn in candidates:
        if fn is None:
            continue
        try:
            fn = inspect.unwrap(fn)
        except Exception:
            pass
        code = getattr(fn, "__code__", None)
        if code is not None and _code_has_name(code, target):
            return True
    return False


def _module_has_code_name(mod, target: str) -> bool:
    """Fail-closed bytecode fallback when inspect.getsource() is unavailable (sourceless/wheel)."""
    for val in vars(mod).values():
        if _attr_has_code_name(val, target):
            return True
        if isinstance(val, type):
            for attr in vars(val).values():
                if _attr_has_code_name(attr, target):
                    return True
    return False


def _require_mcp_owner_sdk() -> None:
    """Fail closed at startup if the installed MCP SDK lacks session-owner support."""
    _mcp_authenticated_user("startup-probe", "standard", required=True)
    try:
        import mcp.server.sse as _sse
        import mcp.server.streamable_http_manager as _shm
    except ImportError as exc:
        raise RuntimeError(
            "Stateful MCP sessions require mcp.server session management modules"
        ) from exc
    try:
        ver_str = importlib.metadata.version("mcp")
        parts = tuple(int(p) for p in re.findall(r"\d+", ver_str)[:3])
        if parts and parts < (1, 30, 0):
            raise RuntimeError(
                f"Stateful MCP sessions require mcp>=1.30.0 (found {ver_str})"
            )
    except importlib.metadata.PackageNotFoundError:
        pass
    for mod in (_shm, _sse):
        try:
            src = inspect.getsource(mod)
        except OSError:
            if not _module_has_code_name(mod, "_session_owners"):
                raise RuntimeError(
                    f"Stateful MCP sessions require _session_owners enforcement in {mod.__name__}"
                )
            continue
        if "_session_owners" not in src:
            raise RuntimeError(
                f"Stateful MCP sessions require _session_owners enforcement in {mod.__name__}"
            )


async def _reject_dup_security_header(scope, receive, send, extra_single: frozenset[str]) -> bool:
    """Reject HTTP or WebSocket requests with duplicate single-value security headers."""
    raw_headers = [
        (bytes(k).decode("latin-1"), bytes(v).decode("latin-1"))
        for k, v in (scope.get("headers") or ())
    ]
    dup = http_guard.duplicate_security_header(raw_headers, extra_single=extra_single)
    if dup is None:
        return False
    if scope.get("type") == "http":
        from starlette.responses import JSONResponse
        resp = JSONResponse({"error": f"Duplicate security header: {dup}"}, status_code=400)
        await resp(scope, receive, send)
    else:
        await send({"type": "websocket.close", "code": 4000,
                    "reason": f"Duplicate security header: {dup}"})
    return True


def make_auth_app(st, app, tokens: dict[str, dict[str, str]],
                   subclients: "_SubClients | None" = None, *, stateful: bool = False,
                   allow_query_token: bool = False):
    """ASGI middleware: a Bearer header (or ``?token=`` when explicitly opted in) sets the
    request's identity. GET /health and the /.well-known/ OAuth discovery
    paths need none; the latter answer a JSON 404, which clients that probe
    for OAuth before static bearer auth can parse. A ``stateful`` server (SSE,
    or streamable-http without stateless JSON) runs a session's calls in the
    context of the request that opened it, so a later request's identity
    never reaches its tool: it refuses every request of a person-tier token
    (whose sub-client is its person)."""
    from starlette.responses import JSONResponse
    if stateful:
        _require_mcp_owner_sdk()
    if subclients is None:
        subclients = _SubClients(max_live=st.settings.subclient_max)
    extra_single = frozenset({
        CLIENT_HEADER.decode(),
        CLIENT_WEIGHT_HEADER.lower(),
        SESSION_END_HEADER.decode(),
        RETIRED_KEEP_NOTHING_HEADER.decode(),
        "mcp-session-id",
    })
    # (token, entry) of each person-tier token that keeps sub-clients apart, whose people may each
    # bear a credential of their own (_person_credential)
    person_tokens = [(token, info) for token, info in tokens.items()
                     if info.get("tier") == PERSON_TIER and info.get("subclients")]

    async def _auth_app(scope, receive, send):
        agent_info = None
        if scope.get("type") in ("http", "websocket"):
            if await _reject_dup_security_header(scope, receive, send, extra_single):
                return
        if scope["type"] == "http":
            path = scope.get("path", "")
            # Only GET/HEAD bypass auth, so a later POST handler on these paths cannot.
            method = scope.get("method", "GET").upper()

            if path == "/health" and method in ("GET", "HEAD"):
                # 503 "starting" until ServerState.open() fills server_config,
                # so the LB waits; "degraded" stays 200 so it does not pull the
                # container mid-redeploy. Unauthenticated: no names, and whole
                # seconds of uptime, so nothing to fingerprint.
                _uptime_s = int(time.time() - st.start_time)
                if not st.server_config:
                    body = {"status": "starting",
                            "uptime_s": _uptime_s}
                    code = 503
                else:
                    missing = [name for name, val in (
                        ("gpu_queue", st.gpu_queue),
                        ("tracker", st.tracker),
                    ) if val is None]
                    if missing:
                        body = {"status": "degraded",
                                "uptime_s": _uptime_s}
                        code = 200
                    else:
                        body = {"status": "ok",
                                "uptime_s": _uptime_s}
                        code = 200
                resp = JSONResponse(body, status_code=code)
                await resp(scope, receive, send)
                return

            if path.startswith("/.well-known/") and method in ("GET", "HEAD"):
                resp = JSONResponse(
                    {"error": "not_found",
                     "hint": "This server uses static Bearer tokens, not "
                             "OAuth: send 'Authorization: Bearer <token>' "
                             "on every request."},
                    status_code=404)
                await resp(scope, receive, send)
                return

        if scope["type"] in ("http", "websocket"):
            agent_info = None
            raw_token = None
            # the sub-client a person's own credential names, which no header changes
            credential_sub = None
            # a person's own credential whose date has passed or lies too far ahead, which gets a 401 that says so
            expired = False
            # Modal's runtime hands headers over as (unhashable) bytearray.
            headers = {bytes(k).lower(): bytes(v)
                       for k, v in scope.get("headers", [])}
            try:
                auth = headers.get(b"authorization", b"").decode("utf-8")
            except UnicodeDecodeError:
                auth = ""
            if auth.startswith("Bearer "):
                cand = auth[7:]
                agent_info = tokens.get(cand)
                if agent_info is None:
                    agent_info, credential_sub, expired = _person_credential(
                        person_tokens, cand, undated=st.settings.person_undated_credentials)
                if agent_info is not None:
                    raw_token = cand

            # ?token= for SSE EventSource clients only (GET /sse), never other paths.
            is_sse_get = (
                scope["type"] == "http"
                and (scope.get("method") or "GET").upper() == "GET"
                and scope.get("path", "").rstrip("/") == "/sse"
            )
            if agent_info is None and allow_query_token and is_sse_get:
                from urllib.parse import parse_qs
                try:
                    raw_qs = scope.get("query_string", b"").decode("utf-8")
                except UnicodeDecodeError:
                    raw_qs = ""
                qs = parse_qs(raw_qs)
                for tok in qs.get("token", []):
                    agent_info = tokens.get(tok)
                    if agent_info is not None:
                        raw_token = tok
                        break

            # ASGI lets a server send no client address (None), which must not stop the 401 below
            client_host = (scope.get("client") or ("?",))[0]
            if agent_info is None and expired:
                log.warning("auth: 401 %s %s path=%s client=%s", PERSON_EXPIRED_CODE, scope["type"],
                            scope.get("path", ""), client_host)
                if scope["type"] == "http":
                    resp = JSONResponse(
                        {"error": "Unauthorized", "code": PERSON_EXPIRED_CODE,
                         "hint": "This person's own credential is past its date, or names a date more than "
                                 f"{(PERSON_CREDENTIAL_LIFE_S + PERSON_CLOCK_STEP_S) // 3600} hours ahead: the "
                                 f"{PERSON_CREDENTIAL_LIFE_S // 3600} hours a front's credential lasts, and "
                                 f"{PERSON_CLOCK_STEP_S // 3600} for a clock set back since. The serve that holds it "
                                 "is given a new one when it starts again."},
                        status_code=401,
                        headers={
                            "WWW-Authenticate": 'Bearer realm="kernelbox"'})
                    await resp(scope, receive, send)
                else:
                    await send({"type": "websocket.close", "code": 4001,
                                "reason": PERSON_EXPIRED_CODE})
                return

            if agent_info is None:
                log.warning(
                    "auth: 401 unauthenticated %s path=%s "
                    "client=%s",
                    scope["type"], scope.get("path", ""),
                    client_host)
                if scope["type"] == "http":
                    how = (
                        "Send the header 'Authorization: Bearer <token>' "
                        "(or, on GET /sse only, the query parameter ?token=<token>) with a "
                        "token this server issued"
                        if allow_query_token
                        else "Send the header 'Authorization: Bearer <token>' "
                        "with a token this server issued"
                    )
                    resp = JSONResponse(
                        {"error": "Unauthorized",
                         "hint": f"The token is missing or not known to this "
                                 f"server. {how}; its operator gives them out."},
                        status_code=401,
                        headers={
                            "WWW-Authenticate": 'Bearer realm="kernelbox"'})
                    await resp(scope, receive, send)
                else:
                    await send({"type": "websocket.close", "code": 4001,
                                "reason": "Unauthorized"})
                return

            agent_id_var.set(agent_info["agent_id"])
            _page_caller_var.set(False)      # only page_link's dispatcher sets it
            _agent_tier_var.set(agent_info.get("tier", "standard"))
            _agent_class_var.set(
                agent_info.get("class") or st.settings.default_class)
            # Per request, no carryover: an unhonoured or missing weight is 1 (client_weight).
            _agent_fair_var.set(bool(agent_info.get("fair")))
            _client_weight_var.set(1)
            _studio_cap_var.set(st.settings.studio_gpu_cap
                                if agent_info["agent_id"] in st.settings.studio_agents else None)
            _submit_priority_var.set(None)   # per-request, no carryover
            _submit_whole_step_var.set(False)
            _request_id_var.set(uuid.uuid4().hex[:8])
            # the persons' token itself, on an entry whose people each bear their own credential
            _persons_token_itself_var.set(credential_sub is None and bool(agent_info.get("person_credentials")))
            person = agent_info.get("tier") == PERSON_TIER
            refused = None
            if _retired_mark_refused(st, headers):
                state = "unread (a removed keep-nothing mark)"
                refused = _retired_mark_refusal()
            elif person and stateful:
                state = "unread (a stateful server)"
                refused = _person_stateful_refusal()
            else:
                # a person's own credential names its sub-client, whatever X-Kbox-Client says
                client = headers.get(CLIENT_HEADER) if credential_sub is None else credential_sub
                if headers.get(SESSION_END_HEADER, b"").strip() == b"1":
                    # A request that only ends its session (app.py lets it call session_end
                    # alone) is never admitted: it takes no live slot.
                    sub, state = subclients.end_only(agent_info, client)
                else:
                    # After tier and class, and touching neither: only the key inside the token.
                    sub, state = subclients.resolve(agent_info, client)
                _agent_subclients_var.set(bool(agent_info.get("subclients")))
                _client_sub_var.set(sub)
                _client_state_var.set(state)
                _client_weight_var.set(_honoured_weight(
                    agent_info, sub, headers.get(CLIENT_WEIGHT_HEADER_B)))
                if person:
                    refused = _person_session_refusal(agent_info, state)
            if refused is not None:
                status, body = refused
                log.warning("auth: %d %s request agent=%s client header %s", status, body["code"],
                            agent_info["agent_id"], state)
                if scope["type"] == "http":
                    await JSONResponse(body, status_code=status)(scope, receive, send)
                else:
                    await send({"type": "websocket.close", "code": 4003, "reason": body["code"]})
                return

        # A person-tier request keeps nothing: its guest's data lives only as long as the guest's
        # serve keeps it, so it must not reach a cache or log that every caller shares (the NVRTC
        # disk cache, the nvdisasm store, kbox.log), which would outlive it. Code that cannot see
        # this request (kerneltools, the scheduler, rsi_core.nvdisasm) asks
        # rsi_core.serve_mode.keep_nothing(), which reads this scope; it follows asyncio.to_thread.
        from rsi_core import serve_mode
        # A guest may still use the process's RAM memos: they go with the process, and without
        # them each guest listing ran nvdisasm again.
        if agent_info is not None:
            tier = agent_info.get("tier", "standard")
            tok_tag = hashlib.sha256((raw_token or "").encode("utf-8")).hexdigest()[:16]
            owner_key = f"{tier}:{_client_key()}:{tok_tag}"
            user = _mcp_authenticated_user(owner_key, tier, required=stateful)
            if user is not None:
                scope = dict(scope)
                scope["user"] = user
        with serve_mode.request_scope(_is_person(), memory=_is_person()):
            await app(scope, receive, send)

    return _auth_app


class _RejectStreamGetApp:
    """Answers 405 to the long-lived streamable-http GET stream: in stateless
    JSON mode an open GET lasted until Modal's per-input timeout and blocked
    POST tool calls in the one server container. ``mcp_only`` (Modal) refuses
    only GETs on /mcp; otherwise every GET but health and OAuth discovery."""

    _OPEN_PATHS = frozenset({
        "/health", "/.well-known/oauth-authorization-server",
        "/.well-known/oauth-protected-resource",
        "/.well-known/openid-configuration"})

    def __init__(self, app, *, mcp_only: bool = False,
                 who: bytes = b"kernelbox MCP is running in stateless JSON-RPC mode"):
        self.app = app
        self.mcp_only = mcp_only
        self.body = (who + b"; long-lived stream GETs are disabled."
                     b" Send each MCP request as a POST.\n")

    def _refuses(self, path: str) -> bool:
        if self.mcp_only:
            return path == "/mcp" or path.startswith("/mcp/")
        return path not in self._OPEN_PATHS

    async def __call__(self, scope, receive, send):
        if (scope.get("type") == "http"
                and scope.get("method", "").upper() == "GET"
                and self._refuses(scope.get("path", ""))):
            await send({
                "type": "http.response.start",
                "status": 405,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"allow", b"POST, OPTIONS"),
                    (b"content-length", str(len(self.body)).encode("ascii")),
                ],
            })
            await send({"type": "http.response.body", "body": self.body})
            return
        await self.app(scope, receive, send)


class _CancelOnDisconnectApp:
    """Cancel a tool whose client leaves before its complete response arrives.

    The SDK runs tools in its session task group. Cancelling the HTTP handler alone
    does not reach that group, and an SSE response starts before the tool runs.
    The request's scope carries the tool's cancellation scope so both transports stop it.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method", "").upper() != "POST":
            await self.app(scope, receive, send)
            return
        import anyio
        scope = dict(scope)
        owner = scope["kbox.disconnect"] = {"cancel": None, "gone": False}
        finished = False
        writer, reader = anyio.create_memory_object_stream(1)

        async def app_receive():
            return await reader.receive()

        async def app_send(msg):
            nonlocal finished
            if msg.get("type") == "http.response.body" and not msg.get("more_body", False):
                finished = True
            await send(msg)

        async with anyio.create_task_group() as tg:
            async def watch():
                # One reader of ASGI receive, including when the SDK's SSE response also
                # watches for disconnect. Forward body chunks with bounded backpressure.
                while True:
                    msg = await receive()
                    if msg.get("type") == "http.disconnect":
                        if not finished:
                            owner["gone"] = True
                            cancellation = owner["cancel"]
                            if cancellation is not None:
                                cancellation.cancel()
                                log.info("the client of %s left before its reply: request "
                                         "cancelled%s", scope.get("path", ""), _client_log_suffix())
                            tg.cancel_scope.cancel()
                        return
                    await writer.send(msg)
            tg.start_soon(watch)
            try:
                await self.app(scope, app_receive, app_send)
            finally:
                tg.cancel_scope.cancel()
                await writer.aclose()
                await reader.aclose()


agent_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "agent_id", default="anonymous")
_agent_tier_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "agent_tier", default="standard")
_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default="")
# The scheduling class, apart from the tier (authorization): 'human' work
# bursts ahead, 'llm' work runs in the background line with a guaranteed floor
# (studio/kernelbox/docs/KBOX_SCHEDULER_INTERNALS.md). Inert without the priority scheduler.
_agent_class_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "agent_class", default="human")
# A studio's own token (KBOX_MCP_STUDIO_AGENTS: one KernelScope serve for many
# users): its GPU cap, whatever its tier; None for every other caller.
_studio_cap_var: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "studio_cap", default=None)
# A request's voluntary downgrade to background, never an upgrade.
_submit_priority_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "submit_priority", default=None)
# ``whole_step``: this call's results alone let the caller resume (the short lane).
_submit_whole_step_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "submit_whole_step", default=False)

# Sub-clients: every agent on one host shares one token, so to the scheduler,
# the rate limiter and gpu_queue they were one agent. A ``"subclients": true``
# token may name a sub-client per request with X-Kbox-Client. The sub-id is a
# key, never a credential: it picks the fair-share line, rate bucket and owner
# inside the token, whose tier and class it never changes (MCP_AUTH.md). A
# person token's people each bear a credential that names theirs instead
# (_person_credential), and the header is then ignored.
CLIENT_HEADER = b"x-kbox-client"
#: A request that only ends its session (rsi_core.mcp sends it with session_end): it is admitted
#: to no live slot and may call session_end alone.
SESSION_END_HEADER = b"x-kbox-session-end"
#: GUARD FOR CLIENTS FROM BEFORE THIS HEADER WAS RETIRED. Such a client sends this as "1" to ask that a
#: request's work be kept nowhere, and it may still believe this server honours that. Delete this name,
#: _retired_mark_refusal and their one check in make_auth_app once no install runs such a client.
RETIRED_KEEP_NOTHING_HEADER = b"x-kbox-ephemeral"
#: Live sub-ids per token unless the server's settings say otherwise (subclient_max,
#: KBOX_MCP_SUBCLIENT_MAX); at the cap a new id takes the place of the least recently seen one.
SUBCLIENT_MAX = 64
#: A sub-id unseen this long leaves the live table.
SUBCLIENT_IDLE_S = 3600.0
#: The token-wide rate cap, in per-client limits: fresh ids cannot flood the server.
TOKEN_RATE_MULT = 10
#: Outside _AGENT_ID_RE, so a sub-client key never equals another token's agent id.
_SUB_SEP = "/"

# Fair turns: a ``"fair": true`` token (which needs ``"subclients": true``) is one serve sending
# each of its users as a sub-client. Its sub-clients take turns by weighted stride
# (rsi_core.fairq, priority_scheduler.FairShareScheduler) rather than plain round robin, and a
# background hint orders only that sub-client's own jobs instead of moving them into the llm class.
#: The weight of a sub-client's turn; the twin of rsi_core.mcp.CLIENT_WEIGHT_HEADER.
CLIENT_WEIGHT_HEADER = "X-Kbox-Client-Weight"
CLIENT_WEIGHT_HEADER_B = CLIENT_WEIGHT_HEADER.lower().encode()
CLIENT_WEIGHT_MAX = 100
_WEIGHT_RE = re.compile(r"^[0-9]{1,3}$")

_client_sub_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "client_sub", default=None)
#: What became of the header: none, used, ignored (no subclients), invalid,
#: end (a request that only ends its session: session_end_only) or self (the token's own id).
_client_state_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "client_state", default="none")
#: The token opted in, so the token-wide rate cap applies, header or not.
_agent_subclients_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "agent_subclients", default=False)
#: The token is fair (its entry has "fair" and "subclients"): see CLIENT_WEIGHT_HEADER.
_agent_fair_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "agent_fair", default=False)
#: This request's weight in its fair token's turns; 1 unless _honoured_weight took the header.
_client_weight_var: contextvars.ContextVar[int] = contextvars.ContextVar(
    "client_weight", default=1)
#: The persons' token itself, sent on an entry marked "person_credentials": its people each bear
#: their own credential instead, so it may only ask about the server
#: (ephemeral_stores.PERSONS_TOKEN_TOOLS).
_persons_token_itself_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "persons_token_itself", default=False)


def persons_token_itself() -> bool:
    return _persons_token_itself_var.get()


#: A call made by the page link (mcp/page_link.py) for a browser key it verified: its synthetic agent
#: runs in the trusted posture (tools/run.py:trusted_posture_granted). No header or token sets it.
_page_caller_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "page_caller", default=False)


def page_caller() -> bool:
    return _page_caller_var.get()


def enter_page_identity(agent_id: str) -> None:
    """This request's identity, as the auth middleware sets a token's: the page link's synthetic
    agent ``agent_id``, standard tier (so no admin tool), human class, no sub-client. Every
    per-request variable is set here, so nothing of another caller carries over."""
    agent_id_var.set(agent_id)
    _page_caller_var.set(True)
    _agent_tier_var.set("standard")
    _agent_class_var.set("human")
    _agent_fair_var.set(False)
    _client_weight_var.set(1)
    _studio_cap_var.set(None)
    _submit_priority_var.set(None)
    _submit_whole_step_var.set(False)
    _request_id_var.set(uuid.uuid4().hex[:8])
    _agent_subclients_var.set(False)
    _client_sub_var.set(None)
    _client_state_var.set("none")
    _persons_token_itself_var.set(False)


def _honoured_weight(agent_info: dict, sub: str | None, raw) -> int:
    """The weight header's value when this request is a sub-client of a fair admin-tier token,
    else 1. Only such a token is a serve that its operator trusts to weigh its own users, so a
    user's own token, or a call without a sub-client, cannot buy extra turns. A value that is not
    a whole number from 1 to CLIENT_WEIGHT_MAX is refused, and the weight is then 1: clamping a
    garbled 1000 to the maximum would reward the garble."""
    if raw is None or sub is None or not agent_info.get("fair") \
            or agent_info.get("tier") != "admin":
        return 1
    try:
        text = bytes(raw).decode("ascii").strip()
    except (UnicodeDecodeError, TypeError):
        return 1
    if not _WEIGHT_RE.fullmatch(text):
        return 1
    value = int(text)
    return value if 1 <= value <= CLIENT_WEIGHT_MAX else 1


def _client_weight() -> int:
    return _client_weight_var.get()


def _is_fair() -> bool:
    return _agent_fair_var.get()


def _normalize_subclient(raw) -> str | None:
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > 256:
            return None
        try:
            raw = bytes(raw).decode("ascii")
        except UnicodeDecodeError:
            return None
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    return s if _AGENT_ID_RE.fullmatch(s) else None


class _SubClients:
    """The live sub-ids of each token, least recently seen first; at most ``max_live`` of them, so
    a client minting ids cannot grow this table. ``resolve`` -> (sub, state).

    At the cap a new id always takes the place of the least recently seen one. Leaving the table
    costs an id nothing: nothing else reads the table, and the id's next request comes back in the
    same way under the same key, so its jobs and rate bucket stay its own. A place held for a while
    (60 s until the reported case) let one caller who kept enough ids busy, or sent fresh ones fast enough, get
    every new person of a person token refused."""

    def __init__(self, max_live: int = SUBCLIENT_MAX,
                 idle_s: float = SUBCLIENT_IDLE_S, clock=time.monotonic):
        self.max_live = max(1, int(max_live))
        self.idle_s = float(idle_s)
        self._clock = clock
        self._live: dict[str, "OrderedDict[str, float]"] = {}
        self._lock = threading.Lock()
        self._warned: dict[tuple, float] = {}

    def _warn_once_a_minute(self, what: str, agent_id: str, now: float) -> bool:
        with self._lock:
            last = self._warned.get((what, agent_id))
            if last is not None and now - last < 60.0:
                return False
            if len(self._warned) > 4096:
                self._warned.clear()
            self._warned[(what, agent_id)] = now
            return True

    def end_only(self, agent_info: dict, raw) -> tuple[str | None, str]:
        """``resolve`` for a request that only ends its session: the sub-id is checked as resolve
        checks it, and admitted to no slot -> (sub, "end"), or (None, why not)."""
        if raw is None:
            return None, "none"
        if not agent_info.get("subclients"):
            return None, "ignored"
        sub = _normalize_subclient(raw)
        if sub is None:
            return None, "invalid"
        if sub == agent_info["agent_id"]:
            return None, "self"
        return sub, "end"

    def _drop(self, agent_id: str, sub: str) -> None:
        # under self._lock: ``sub`` leaves the token's live table
        live = self._live.get(agent_id)
        if live is not None:
            live.pop(sub, None)
            if not live:
                del self._live[agent_id]

    def live(self, agent_id: str) -> list[str]:
        with self._lock:
            self._expire(agent_id, self._clock())
            return list(self._live.get(agent_id, ()))

    def _expire(self, agent_id: str, now: float) -> None:
        live = self._live.get(agent_id)
        while live:
            sub, seen = next(iter(live.items()))
            if now - seen <= self.idle_s:
                break
            self._drop(agent_id, sub)

    def resolve(self, agent_info: dict, raw) -> tuple[str | None, str]:
        if raw is None:
            return None, "none"
        agent_id = agent_info["agent_id"]
        if not agent_info.get("subclients"):
            return None, "ignored"
        sub = _normalize_subclient(raw)
        now = self._clock()
        if sub is None:
            if self._warn_once_a_minute("invalid", agent_id, now):
                log.warning("auth: invalid %s header for agent=%s; keyed by "
                            "the token's own id", CLIENT_HEADER.decode(),
                            agent_id)
            return None, "invalid"
        if sub == agent_id:
            return None, "self"
        gave_way = False
        with self._lock:
            self._expire(agent_id, now)
            live = self._live.setdefault(agent_id, OrderedDict())
            if sub in live:
                live.move_to_end(sub)
            elif len(live) >= self.max_live:
                live.popitem(last=False)
                gave_way = True
            live[sub] = now
        # info, not a warning: ordinary churn fills the table (an id stays live for an hour),
        # and a full one harms nobody
        if gave_way and self._warn_once_a_minute("full", agent_id, now):
            log.info("auth: agent=%s is at its cap of %d live sub-clients; the least recently "
                     "seen gives way to a new one", agent_id, self.max_live)
        return sub, "used"


def session_end_only() -> bool:
    """Whether this request may call session_end alone (its state is "end")."""
    return _client_state_var.get() == "end"


def named_subclient() -> bool:
    """Whether this request named a sub-client of a token that keeps sub-clients apart, whatever
    became of the id: used, invalid, or a request that only ends its session. A header naming the
    token itself ("self") names no sub-client, and a token without sub-clients ignores the header,
    so neither counts."""
    return _agent_subclients_var.get() and _client_state_var.get() in ("used", "invalid", "end")


def _client_key() -> str:
    """This request's fair-share, rate-bucket and ownership key."""
    agent = agent_id_var.get()
    sub = _client_sub_var.get()
    return f"{agent}{_SUB_SEP}{sub}" if sub else agent


def _client_log_suffix() -> str:
    sub = _client_sub_var.get()
    return f" client={sub}" if sub else ""


#: The tier of a token that one serve uses for many people, each as a sub-client of its own
#: (MCP_AUTH.md "Person tier"). It compiles, runs and profiles, reaches only its own sub-client's
#: jobs, and reaches no store (ephemeral_stores.PERSON_REFUSED_TOOLS).
PERSON_TIER = "person"
#: The code of every refusal a person-tier request gets for being one.
PERSON_CODE = "person_tier"
#: The code of the 401 a person's own credential gets once its date has passed, or when its date lies further
#: ahead than a front makes one (_person_credential).
PERSON_EXPIRED_CODE = "person_credential_expired"
#: How long a person's own credential lasts from its serve's start, in seconds; the twin of KernelScope's
#: serve/private_remote.py:CREDENTIAL_LIFE_S. A date more than this and PERSON_CLOCK_STEP_S ahead was not made by a
#: front, so it is refused like a past one.
PERSON_CREDENTIAL_LIFE_S = 86400
#: How far the machine's clock may have stepped back since a front made a credential (time set again after a resume,
#: or a clock that ran fast at boot) for that credential still to pass: six hours
#: (one hour refused live credentials after a larger step).
PERSON_CLOCK_STEP_S = 6 * 3600

# A person's own credential for a person-tier token that keeps sub-clients apart: kp-<id>.<until>.<mac>, whose
# <id> is an agent id (_AGENT_ID_RE), <until> the Unix time it lasts until, in 10 digits, and <mac>
# person_dated_mac's. The form without a date, kp-<id>.<mac> (person_credential_mac), which a front older than
# dated credentials makes and which never ends, passes only where the operator's switch takes it
# (Settings.person_undated_credentials, KBOX_MCP_PERSON_UNDATED_CREDENTIALS), and goes the release after.
_DATED_CREDENTIAL_RE = re.compile(r"kp-(?P<sub>[A-Za-z0-9_.@-]{1,64})\.(?P<until>[0-9]{10})\.(?P<mac>[0-9a-f]{32})")
_PERSON_CREDENTIAL_RE = re.compile(r"kp-(?P<sub>[A-Za-z0-9_.@-]{1,64})\.(?P<mac>[0-9a-f]{32})")


def person_dated_mac(token: str, sub: str, until) -> str:
    """The mac of the credential ``kp-<sub>.<until>.<mac>`` that names person ``sub`` of person-tier ``token``
    until the Unix time ``until``: the first 32 hex digits of HMAC-SHA256 of ``kbox-person-until``, a zero byte,
    ``sub``, a zero byte and ``until`` in 10 digits, keyed by the token. Its label keeps it apart from the undated
    form's mac (person_credential_mac). The serve that holds the token makes one for each of its people (its twin
    is KernelScope's serve/private_remote.py:person_credential), so a person's process holds a credential that
    names only that person, and only until its date (MCP_AUTH.md, "A person's own credential")."""
    stamp = f"{int(until):010d}".encode("ascii")
    return hmac.new(token.encode("utf-8"), b"kbox-person-until\0" + sub.encode("ascii") + b"\0" + stamp,
                    hashlib.sha256).hexdigest()[:32]


def person_credential_mac(token: str, sub: str) -> str:
    """The mac of the undated credential ``kp-<sub>.<mac>``, as a front older than dated credentials makes it:
    the first 32 hex digits of HMAC-SHA256 of ``kbox-person``, a zero byte and ``sub``, keyed by the token. It
    passes only where Settings.person_undated_credentials takes it (_person_credential)."""
    return hmac.new(token.encode("utf-8"), b"kbox-person\0" + sub.encode("ascii"),
                    hashlib.sha256).hexdigest()[:32]


def _person_credential(person_tokens: list, bearer: str, undated: bool = False) -> tuple:
    """(token entry, sub, expired) for ``bearer`` against ``person_tokens`` ((token, entry) pairs): (entry, sub,
    False) for a person's own credential whose date has not passed and lies at most PERSON_CREDENTIAL_LIFE_S and
    PERSON_CLOCK_STEP_S ahead, (None, None, True) for one whose date has passed or lies further ahead, which
    make_auth_app refuses by name (PERSON_EXPIRED_CODE), and (None, None, False) for anything else. The undated form
    counts only with ``undated``. A sub equal to the token's own agent id names no person. The mac is checked before
    the date, so a made-up credential reads as unknown whatever date it names."""
    dated = _DATED_CREDENTIAL_RE.fullmatch(bearer)
    if dated is not None:
        sub, until, mac = dated.group("sub", "until", "mac")
        for token, info in person_tokens:
            if sub != info["agent_id"] and hmac.compare_digest(mac, person_dated_mac(token, sub, until)):
                now = time.time()
                if not now < int(until) <= now + PERSON_CREDENTIAL_LIFE_S + PERSON_CLOCK_STEP_S:
                    return None, None, True
                return info, sub, False
    match = _PERSON_CREDENTIAL_RE.fullmatch(bearer) if undated else None
    if match is not None:
        sub, mac = match.group("sub", "mac")
        for token, info in person_tokens:
            if sub != info["agent_id"] and hmac.compare_digest(mac, person_credential_mac(token, sub)):
                return info, sub, False
    return None, None, False


def _retired_mark_refused(st, headers: dict) -> bool:
    """Whether this request carries the removed keep-nothing mark on a server that retains."""
    return headers.get(RETIRED_KEEP_NOTHING_HEADER, b"").strip() == b"1" and not st.settings.storeless


class RetiredMarkApp:
    """The removed keep-nothing mark's refusal where make_auth_app does not see the request: the page
    routes (page_link.serve_routes), which sit in front of the bearer auth, so an older client's
    marked work would otherwise be saved there too."""

    def __init__(self, st, app):
        self.st, self.app = st, app

    async def __call__(self, scope, receive, send):
        # Modal's runtime may hand header pairs over as bytearray, which cannot be a dict key (make_auth_app).
        if scope.get("type") in ("http", "websocket"):
            if await _reject_dup_security_header(
                    scope, receive, send,
                    frozenset({RETIRED_KEEP_NOTHING_HEADER.decode(), "mcp-session-id"})):
                return
            if _retired_mark_refused(
                    self.st, {bytes(k).lower(): bytes(v) for k, v in scope.get("headers") or ()}):
                from starlette.responses import JSONResponse
                status, body = _retired_mark_refusal()
                log.warning("auth: %d %s request to %s, before the bearer auth", status, body["code"],
                            scope.get("path", "?"))
                if scope["type"] == "http":
                    await JSONResponse(body, status_code=status)(scope, receive, send)
                else:
                    await send({"type": "websocket.close", "code": 4003, "reason": body["code"]})
                return
        await self.app(scope, receive, send)


def _retired_mark_refusal():
    """(status, body) for a request marked keep-nothing on a server that retains, which would otherwise
    save the work its client believes is kept nowhere. A storeless server keeps nothing of anyone's,
    so it needs no such refusal and still serves an older serve's marked request."""
    return 403, {"error": "This server keeps runs, and the keep-nothing marked request form is gone",
                 "code": "keep_nothing_form_removed",
                 "hint": "Nothing of this request ran or was saved. Update the client, because a "
                         "release this old asks for a form that no server honours now."}


def _person_session_refusal(agent_info: dict, state: str):
    """(status, body) when a person-tier request names no sub-client of its own, else None. Its
    token serves many people, so a request under the token's own id would share a key, its jobs
    and its rate bucket with every other person's."""
    if state in ("used", "end"):
        return None
    if state == "ignored":
        hint = ("This person token does not allow sub-clients, so it cannot keep people apart; "
                "its operator writes it with \"subclients\": true.")
    else:
        hint = (f"Send this person's own id in the {CLIENT_HEADER.decode()} header (letters, "
                "digits, '.', '_', '@' or '-'), other than the token's own agent id.")
    return 403, {"error": "A person-tier request needs a sub-client of its own",
                 "code": PERSON_CODE, "hint": hint}


def _person_stateful_refusal():
    """(status, body) for a person-tier request to a stateful server, whose tools run as the
    request that opened the MCP session, so this request's sub-client never reaches them."""
    return 403, {"error": "This server cannot keep a person's requests apart",
                 "code": PERSON_CODE,
                 "hint": "Its MCP sessions are stateful; use a server run with --stateless-json "
                         "(--storeless serves streamable-http that way)."}


def _may_act_on(owner_agent, owner_sub) -> bool:
    """Whether this caller may read or cancel a job of (owner_agent, owner_sub).
    A sub-client never reaches another sub-client's jobs, admin or not: they
    are separate sessions. Another token's job needs admin. A person reaches
    only its own sub-client's jobs, never the token's own ones."""
    if _is_person():
        sub = _client_sub_var.get()
        return sub is not None and (owner_agent, owner_sub) == (agent_id_var.get(), sub)
    if owner_agent == agent_id_var.get():
        sub = _client_sub_var.get()
        return sub is None or owner_sub is None or owner_sub == sub
    return _is_admin()


def _reset_request_gpu_prefs() -> None:
    # Also covers stdio, where no middleware resets them per request.
    _submit_priority_var.set(None)
    _submit_whole_step_var.set(False)


def _is_admin() -> bool:
    return _agent_tier_var.get() == "admin"


def _is_person() -> bool:
    return _agent_tier_var.get() == PERSON_TIER


def _require_admin():
    tier = _agent_tier_var.get()
    if tier != "admin":
        log.warning("tier: admin tool rejected for agent=%s tier=%s",
                     agent_id_var.get(), tier)
        raise PermissionError(
            f"Admin access required (your tier: '{tier}'). This call needs "
            "an admin token: ask the server operator for one. "
            "server_status().capabilities lists what your tier can call.")


def _check_path_allowed(st, path_str: str):
    # Never echo the allowlist: it would fingerprint the operator's filesystem.
    if path_allowed(path_str, st.allowed_paths):
        return
    raise PermissionError(
        f"Access denied: {path_str!r} is outside the directories this "
        f"server may read or write; use a path inside them (the server "
        f"operator sets the list).")


def path_allowed(path_str: str, allowed) -> bool:
    """Whether ``path_str`` resolves inside one of ``allowed`` (None: no limit)."""
    if allowed is None:
        return True
    try:
        resolved = Path(path_str).expanduser().resolve()
    except Exception:
        return False
    for root in allowed:
        if resolved == root or str(resolved).startswith(str(root) + os.sep):
            return True
    return False


# A new tier also needs _is_admin and _require_admin updated. A person is not admin, so every
# admin-only tool refuses it; ephemeral_stores.PERSON_REFUSED_TOOLS lists what it may not call besides.
_VALID_TIERS = frozenset({"admin", "standard", PERSON_TIER})


def _normalize_tier(raw, unknown: str = "standard") -> str:
    """Case- and space-insensitive; an unknown tier warns and is ``unknown``
    (else "Admin" silently granted standard while it read as admin). That is
    standard on a server that keeps stores, and the lowest tier, person, on a
    stores-off one (storeless), where standard is MORE than a
    person: a misspelt person token must not run without its sub-client."""
    coerced = str(raw).strip().lower()
    if coerced in _VALID_TIERS:
        return coerced
    log.warning(
        "unknown tier %r — defaulting to %r "
        "(fail-closed). Valid tiers: %s",
        raw, unknown, sorted(_VALID_TIERS))
    return unknown


_VALID_CLASSES = frozenset({"human", "llm"})


def _default_actor_class() -> str:
    # 'human' unless KBOX_MCP_DEFAULT_CLASS says otherwise: an untagged caller is never starved.
    return _setting("default_class")


def _normalize_class(raw) -> str:
    if raw is None:
        return _default_actor_class()
    coerced = str(raw).strip().lower()
    if coerced in _VALID_CLASSES:
        return coerced
    # ActorClass.coerce's aliases.
    if coerced in ("user", "interactive", "h"):
        return "human"
    if coerced in ("agent", "bot", "background", "ai", "l"):
        return "llm"
    log.warning("unknown actor class %r — defaulting to %r. Valid: %s",
                raw, _default_actor_class(), sorted(_VALID_CLASSES))
    return _default_actor_class()


_BACKGROUND_HINTS = ("background", "llm", "low", "defer")


def _background_hint() -> bool:
    """This request asked for the background line."""
    hint = _submit_priority_var.get()
    return hint is not None and str(hint).strip().lower() in _BACKGROUND_HINTS


def _effective_actor_class() -> str:
    """The token's class, unless this request downgraded itself to background. A fair token's
    background request is an agent's too, so it waits behind every person's work and its batch
    runs in chunks that hand the GPU to a person who arrives (MCP_AUTH.md, "Fair turns")."""
    if _background_hint():
        return "llm"
    return _agent_class_var.get()


_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9_.@-]{1,64}$")


def _normalize_agent_id(raw) -> str | None:
    """The stripped id, or None: control characters, colons and slashes would
    break log lines and cache keys."""
    if raw is None:
        return None
    coerced = str(raw).strip()
    # fullmatch: ``$`` alone matches before a trailing newline.
    if not _AGENT_ID_RE.fullmatch(coerced):
        log.warning(
            "invalid agent_id %r — dropping token. "
            "agent_ids must match [A-Za-z0-9_.@-]{1,64} "
            "(no whitespace, colons, slashes, newlines, "
            "or other control chars).",
            raw)
        return None
    return coerced


def _normalize_token(raw) -> str | None:
    if raw is None:
        return None
    token = str(raw).strip()
    if not token:
        log.warning("empty MCP auth token — dropping token entry")
        return None
    return token


def _normalize_subclients(raw, name: str = "subclients") -> bool:
    """Only JSON true turns sub-clients (or ``name``) on; a near miss ("true", 1) warns and stays
    off."""
    if raw is True:
        return True
    if raw is not None and raw is not False:
        log.warning("%s value %r is not JSON true — %s stays "
                    "off (use true or false)", name, raw, name)
    return False


def _add_token(tokens: dict[str, dict[str, str]], token, agent_id, *,
               tier: str = "standard", cls: str | None = None,
               subclients: bool = False, fair: bool = False,
               person_credentials: bool = False) -> bool:
    token_s = _normalize_token(token)
    agent_s = _normalize_agent_id(agent_id)
    if token_s is None or agent_s is None:
        return False
    entry = {
        "agent_id": agent_s,
        "tier": tier,
        "class": cls if cls is not None else _default_actor_class(),
    }
    if subclients:
        entry["subclients"] = True
        if fair:
            entry["fair"] = True
    elif fair:
        log.warning("agent %r: \"fair\" needs \"subclients\": true — fair turns stay off",
                    agent_s)
    if person_credentials:
        if tier == PERSON_TIER and subclients:
            entry["person_credentials"] = True
        else:
            log.warning("agent %r: \"person_credentials\" needs tier \"person\" and \"subclients\": "
                        "true — it stays off", agent_s)
    tokens[token_s] = entry
    return True


def _tokens_json_entry_count(data) -> int:
    """The configured entries of any parsed shape: a wrong shape counts at
    least 1, so it never starts the server tokenless; only {} and
    {"agents": {}} count 0."""
    if isinstance(data, dict) and "agents" in data:
        agents = data.get("agents")
        if isinstance(agents, dict):
            return len(agents)
        if isinstance(agents, (list, tuple)):
            return max(len(agents), 1)
        return 1
    if isinstance(data, dict):
        return len(data)
    if isinstance(data, (list, tuple)):
        return max(len(data), 1)
    return 1


def _fail_empty_configured_tokens(source: str, configured_count: int,
                                  tokens: dict[str, dict[str, str]],
                                  shapes: str = "") -> None:
    """Abort startup when a configured source yields no token, naming both
    the entry rule and the accepted ``shapes``."""
    if configured_count > 0 and not tokens:
        print(
            f"[kbox_mcp] {source} has no usable token. Each entry needs a "
            "non-empty token and an agent_id of 1-64 of "
            "A-Z a-z 0-9 _ . @ -." + (f" {shapes}" if shapes else ""),
            file=sys.stderr,
            flush=True)
        raise SystemExit(1)


def parse_tokens_json(data, *, unknown_tier: str = "standard") -> dict[str, dict[str, str]]:
    """A decoded tokens JSON (either format of ``_load_tokens``) -> the tokens map;
    ``unknown_tier`` is what a tier this server does not know becomes (_normalize_tier)."""
    tokens: dict[str, dict[str, str]] = {}
    if isinstance(data, dict) and "agents" in data:
        agents = data["agents"]
        if not isinstance(agents, dict):
            # Empty, so _fail_empty_configured_tokens aborts startup cleanly.
            log.warning(
                '"agents" must be a dict of agent_id -> info, got %s '
                "— no tokens loaded from this source",
                type(agents).__name__)
            return tokens
        for agent_id, info in agents.items():
            normalized = _normalize_agent_id(agent_id)
            if normalized is None:
                continue
            if isinstance(info, str):
                _add_token(tokens, info, normalized)
            elif isinstance(info, dict):
                tok = info.get("token", "")
                tier = _normalize_tier(info.get("tier", "standard"), unknown_tier)
                cls = _normalize_class(info.get("class"))
                subs = _normalize_subclients(info.get("subclients"))
                fair = _normalize_subclients(info.get("fair"), "fair")
                credentials = _normalize_subclients(info.get("person_credentials"), "person_credentials")
                _add_token(tokens, tok, normalized, tier=tier, cls=cls,
                           subclients=subs, fair=fair, person_credentials=credentials)
            else:
                # Dropped, but still counted for the fail-loud check.
                log.warning(
                    "agent %r token info must be a string or dict, got %s "
                    "— dropping token entry",
                    normalized, type(info).__name__)
    elif isinstance(data, dict):
        for tok, agent_id in data.items():
            _add_token(tokens, tok, agent_id)
    return tokens


#: The accepted tokens-JSON shapes, for a parse or no-token message.
_TOKENS_JSON_SHAPES = ('Expected {"<token>": "<agent_id>", ...} or '
                       '{"agents": {"<agent_id>": {"token": "<token>", '
                       '"tier": "admin"}}}.')

#: The accepted KBOX_MCP_TOKENS shape, for its no-token message.
_TOKENS_LIST_SHAPE = ("Expected comma-separated <token>:<agent_id> pairs "
                      "(a bare <token> gets agent_id 'default').")


def _load_tokens(token_arg=None, tokens_file=None, *, unknown_tier: str = "standard"):
    """-> {token: {agent_id, tier, class, subclients?, fair?, person_credentials?}}, from the first of
    --tokens-file, ``token_arg`` (admin: a token the server holds in its settings, such as the
    one --mode-c makes; the command line takes none), KBOX_MCP_TOKENS_JSON, KBOX_MCP_TOKENS
    (token:agent_id pairs, standard) and KBOX_MCP_TOKEN (admin);
    KBOX_MCP_EXTRA_TOKENS_JSON merges on top of the env sources only.

    JSON formats: {"token": "agent_id", ...} (standard tier), or
    {"agents": {"agent_id": {"token", "tier", "class", "subclients", "fair", "person_credentials"}}}.
    A tier this server does not know becomes ``unknown_tier`` (_normalize_tier)."""
    tokens: dict[str, dict[str, str]] = {}

    if tokens_file:
        from rsi_core.secrets import SecretFileError, read_secret_file
        path = Path(tokens_file).expanduser()
        if not path.exists() and not path.is_symlink():
            print(f"[kbox_mcp] tokens file not found: {path}",
                  file=sys.stderr, flush=True)
            raise SystemExit(1)
        try:
            raw = read_secret_file(path, label="tokens file")
        except SecretFileError as exc:
            print(f"[kbox_mcp] {exc}", file=sys.stderr, flush=True)
            raise SystemExit(1) from exc
        data = json.loads(raw)
        tokens = parse_tokens_json(data, unknown_tier=unknown_tier)
        _fail_empty_configured_tokens(
            str(path), _tokens_json_entry_count(data), tokens,
            _TOKENS_JSON_SHAPES)
        return tokens

    if token_arg is not None:
        if not _add_token(tokens, token_arg, "default", tier="admin"):
            print("[kbox_mcp] the server's single admin token is empty; give the tokens in a "
                  "tokens file (--tokens-file PATH) or the KBOX_MCP_TOKEN* variables",
                  file=sys.stderr, flush=True)
            raise SystemExit(1)
        return tokens

    env = env_tokens()
    env_json = (env["KBOX_MCP_TOKENS_JSON"] or "").strip()
    if env_json:
        try:
            data = json.loads(env_json)
            tokens = parse_tokens_json(data, unknown_tier=unknown_tier)
        except json.JSONDecodeError as exc:
            print(f"[kbox_mcp] KBOX_MCP_TOKENS_JSON is not valid JSON: {exc}. "
                  f"{_TOKENS_JSON_SHAPES}",
                  file=sys.stderr, flush=True)
            raise SystemExit(1)
        _fail_empty_configured_tokens(
            "KBOX_MCP_TOKENS_JSON", _tokens_json_entry_count(data), tokens,
            _TOKENS_JSON_SHAPES)
    else:
        # Stripped first: a blank value must not shadow KBOX_MCP_TOKEN.
        token_list = (env["KBOX_MCP_TOKENS"] or "").strip()
        if token_list:
            configured_count = 0
            for pair in token_list.split(","):
                pair = pair.strip()
                if not pair:
                    continue
                configured_count += 1
                if ":" in pair:
                    tok, agent_id = pair.split(":", 1)
                    _add_token(tokens, tok, agent_id)
                elif pair:
                    _add_token(tokens, pair, "default")
            # "," still counts as configured: no valid token aborts.
            _fail_empty_configured_tokens(
                "KBOX_MCP_TOKENS", max(configured_count, 1), tokens,
                _TOKENS_LIST_SHAPE)
        else:
            env_token = env["KBOX_MCP_TOKEN"]
            if env_token is not None:
                if not _add_token(tokens, env_token, "default", tier="admin"):
                    print(
                        "[kbox_mcp] KBOX_MCP_TOKEN is set but empty; set it "
                        "to a token or unset it",
                        file=sys.stderr,
                        flush=True)
                    raise SystemExit(1)

    extra_json = (env["KBOX_MCP_EXTRA_TOKENS_JSON"] or "").strip()
    if extra_json:
        try:
            data = json.loads(extra_json)
            extra_tokens = parse_tokens_json(data, unknown_tier=unknown_tier)
        except json.JSONDecodeError as exc:
            print(
                "[kbox_mcp] KBOX_MCP_EXTRA_TOKENS_JSON is not valid JSON: "
                f"{exc}. {_TOKENS_JSON_SHAPES}",
                file=sys.stderr, flush=True)
            raise SystemExit(1)
        _fail_empty_configured_tokens(
            "KBOX_MCP_EXTRA_TOKENS_JSON",
            _tokens_json_entry_count(data),
            extra_tokens, _TOKENS_JSON_SHAPES)
        tokens.update(extra_tokens)
    return tokens
