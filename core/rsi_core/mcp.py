"""The KernelBox MCP client transport: the one way this repo talks to a KernelBox MCP server.

Standard library only at import; the mcp SDK is imported inside the functions that connect.
The KBOX_MCP_* names are rows in env.tsv. A blocking GPU tool's pending reply is followed
through batch_result, and cancelled when the caller stops following."""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import time
import urllib.parse
import zlib
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from typing import Callable, Optional, Tuple

from ._mcp_outputs import _check_run_outputs
from ._mcp_outputs import fetch_output  # noqa: F401  (handed on: public here)
# Each split-out module's names come in two statements: the ones this module reads, and the ones
# it only hands on. make quick's test selection (testing/depgraph.py) follows a statement through
# to its importers only when this module reads none of its names, so mixing them would hide every
# test of the moved code that imports it through here.
from ._mcp_error import KboxMcpError
from ._mcp_error import stage_hint  # noqa: F401  (this module's surface)
# Boundary configuration lives in _mcp_boundaries, and this module re-exports all of its public
# names. Tests patch those names here, so this module calls them as its own names, and
# _mcp_boundaries calls them through this module: a patch here reaches both.
from ._mcp_boundaries import (
    boundary_chosen_by, boundary_names, load_boundaries, redact_urls, refuse_cpu_only,
    refuse_offline, resolve_boundary, resolve_config, token_file_path)
from ._mcp_boundaries import (  # noqa: F401  (this module's surface)
    BOUNDARIES_ENV, BOUNDARIES_SCHEMA, BOUNDARY_ENV, CONFIG_DIR_ENV, DEFAULT_CONFIG_DIR,
    DISCOVER_ENV, NO_REGISTRY, OFFLINE_ENV, PENDING_HOST, REASON_NO_ADDRESS, REASON_PENDING,
    SETUP_REASONS, UNNAMED, boundaries, boundaries_path, config_dir, configured, configured_urls,
    current_boundary_name, default_boundary, discover, discovery_enabled, endpoint_url,
    is_named_boundary, offline_reason, offline_setting, posture, recorded_config,
    resolve_agent, selected_boundary, set_default_boundary, set_offline, set_setup_words,
    token_fingerprint, url_pending, using)
# The relay through a person's browser tab lives in _mcp_relay, and the in-flight journal and a
# pending run's follow loops in _mcp_journal. This module calls each through the module, so a
# test's patch of a name there reaches these calls too, and re-exports only the public names its
# callers use.
from . import _mcp_relay as _relay
from ._mcp_relay import (  # noqa: F401  (this module's surface)
    RELAY_FD_ENV, RELAY_URL, relay_broken, relay_send_check, relayed)
from . import _mcp_journal as _journal
from ._mcp_journal import (  # noqa: F401  (this module's surface)
    HANDOVER_SUFFIX, JOURNAL_ENV, JOURNAL_SCHEMA, STOPPED_WORDS, cancel_batch, cancel_handed,
    cancel_journal, cancel_labels, cancel_unfinished, collecting_handed, follow_handed,
    hand_off_run, handing_over, journal_label, journal_stopped, pending_watch, read_journal,
    run_ended, taken_over)

_log = logging.getLogger(__name__)


class _NoBudgetExpired(Exception):
    """Never raised: the default clock has no deadline to expire."""


class _NoBudget:
    """The default budget clock: no deadline."""
    BudgetExpired = _NoBudgetExpired

    @staticmethod
    def left(limit=None):
        return limit

    @staticmethod
    def sleep(seconds):
        time.sleep(seconds)


budget_clock = _NoBudget


def set_budget_clock(clock):
    """Make every call honour clock's deadline and return the clock it replaces. There is one clock
    per process: restore what this returned rather than passing None."""
    global budget_clock
    prev = budget_clock
    budget_clock = clock if clock is not None else _NoBudget
    return prev


_DEFAULT_CALL_TIMEOUT_S = 240.0


# Prefer admin credentials for exactly these deployed admin-gated tools.
_ADMIN_TOOLS = {"profile_cubin", "profile_cubin_batch",
                # Remote precompile always requires admin routing.
                "precompile_kernels"}


def _tier_hint() -> str:
    """The server accepted the token and named its tier, so this hint must never say 'deploy the
    server'."""
    base = ("the server is deployed and the token authenticated — this is a "
            "TIER refusal, not a config problem; do NOT redeploy")
    path = token_file_path()
    admins: list = []
    if path:
        try:
            with open(path) as f:
                agents = json.load(f).get("agents") or {}
            admins = sorted(a for a, i in agents.items()
                            if isinstance(i, dict) and i.get("tier") == "admin"
                            and i.get("token"))
        except Exception:
            pass
    if admins:
        return (base + f" — the token file already carries admin agent(s) "
                f"{admins}; set KBOX_MCP_AGENT={admins[0]}")
    return (base + " — no admin-tier agent in the token file; the operator "
            "must add one to the server's kbox-mcp-tokens secret")


FALSEY_FLAG_VALUES = frozenset({"0", "false", "no", "off"})


def parse_env_flag(raw: Optional[str], default: bool = True, *, empty_false: bool = False) -> bool:
    """Parse an optional environment flag string, falling back to ``default`` when unset."""
    if raw is None:
        return default
    norm = raw.strip().lower()
    if not norm:
        return False if empty_false else default
    return norm not in FALSEY_FLAG_VALUES


def env_flag(name: str, default: bool = True, *, empty_false: bool = False) -> bool:
    """Return whether environment flag ``name`` is enabled, falling back to ``default`` when unset."""
    return parse_env_flag(os.environ.get(name), default, empty_false=empty_false)


def _env_number(name: str, default, *, cast=float, lo=None, hi=None):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = cast(raw)
    except ValueError:
        return default
    if hi is not None:
        value = min(hi, value)
    if lo is not None:
        value = max(lo, value)
    return value


def call_timeout_s() -> float:
    return _env_number("KBOX_MCP_CALL_TIMEOUT_S", _DEFAULT_CALL_TIMEOUT_S, lo=10.0)


# Placement and return traffic precede/follow the server task clock; keep their timeout margin.
_TASK_WAIT_MARGIN_S = 120.0


def call_timeout_for_task_s(task_timeout_s, placement_s=None) -> float:
    """The wait for one GPU dispatch: KBOX_MCP_CALL_TIMEOUT_S when set, else the larger of
    call_timeout_s() and task + placement + margin, so a 300 s task outlasts the router's own
    refusal."""
    base = call_timeout_s()
    if os.environ.get("KBOX_MCP_CALL_TIMEOUT_S", "").strip():
        return base
    if isinstance(task_timeout_s, bool) \
            or not isinstance(task_timeout_s, (int, float)) \
            or not 0 < task_timeout_s < float("inf"):
        return base
    extra = 0.0
    if isinstance(placement_s, (int, float)) and not isinstance(placement_s, bool) \
            and 0 < placement_s < float("inf"):
        extra = float(placement_s)
    return max(base, float(task_timeout_s) + extra + _TASK_WAIT_MARGIN_S)


# X-Kbox-Client isolates opted-in fair share; it never grants privilege or carries a raw secret.

#: The request header (kernelbox.mcp.auth.CLIENT_HEADER).
CLIENT_HEADER = "X-Kbox-Client"
#: Sent on every request of a session_end call (kernelbox.mcp.auth.SESSION_END_HEADER): a router
#: admits such a request to no live slot and lets it call session_end alone.
SESSION_END_HEADER = "X-Kbox-Session-End"
_ENDING: "contextvars.ContextVar[bool]" = contextvars.ContextVar("rsi_mcp_ending", default=False)
CLIENT_ID_ENV = "KBOX_MCP_CLIENT_ID"
#: The server's agent-id rule; an id outside it is folded server-side.
_CLIENT_ID_RE = re.compile(r"[A-Za-z0-9_.@-]{1,64}")
_CLIENT_HASH_INFO = b"kernelbox-mcp/client-id\0"


def _short_hash(value: str) -> str:
    return hashlib.sha256(
        _CLIENT_HASH_INFO + value.encode("utf-8", "replace")).hexdigest()[:12]


# Memoize identity across reparenting: a changed parent PID must not lose existing submissions.
_client_identity_memo: dict = {}

# A serve whose token allows sub-clients sends each user's calls as that user's own sub-client
# (``user_client``), with the weight of their turn there, and each user keeps a cached session of
# their own.
_USER_CLIENT: "contextvars.ContextVar[Tuple[str, Optional[int]]]" = contextvars.ContextVar(
    "rsi_mcp_user_client", default=("", None))
#: The request header that carries a user's weight in KernelBox's turns; KernelBox honours it only
#: from a token marked fair (kernelbox.mcp.auth.CLIENT_WEIGHT_HEADER).
CLIENT_WEIGHT_HEADER = "X-Kbox-Client-Weight"

_CALL_OBSERVER = contextvars.ContextVar("rsi_mcp_call_observer", default=None)


@contextmanager
def observing_calls(observer):
    """Record a private caller's boundary before a call can send any input there."""
    token = _CALL_OBSERVER.set(observer)
    try:
        yield
    finally:
        _CALL_OBSERVER.reset(token)


def carry_calls(fn):
    """Carry a private operation's boundary recorder and client identity to its helper."""
    observer, user = _CALL_OBSERVER.get(), _USER_CLIENT.get()
    if observer is None:
        return fn
    if getattr(fn, "_rsi_call_observer", None) is observer:
        return fn
    carry = getattr(observer, "carry", None)
    if carry is not None:
        run = carry(fn, user)
    else:
        def run(*args, **kwargs):
            with observing_calls(observer), user_client(*user):
                return fn(*args, **kwargs)
    run._rsi_call_observer = observer
    return run


def _observe_call(tool, url, token):
    observer = _CALL_OBSERVER.get()
    if observer is not None:
        observer(tool, url, token, client_id())


@contextmanager
def user_client(client_id: str, weight: Optional[int] = None):
    """Send this context's calls as ``client_id``, one user of this process's own token, so a
    KernelBox token with sub-clients gives that user a rate bucket and a turn of their own, and a
    fair token weighs the turn by ``weight`` (rsi_core.fairq). The id is this context's only: a
    thread started inside the block goes as the process unless it enters the block itself. An
    empty id changes nothing."""
    if client_id and not _CLIENT_ID_RE.fullmatch(client_id):
        raise KboxMcpError("mcp-config", "user_client needs a client id of 1 to 64 letters, "
                           "digits or _.@- characters")
    if weight is not None and (isinstance(weight, bool) or not isinstance(weight, int)
                               or not 1 <= weight <= 100):
        raise KboxMcpError("mcp-config", "user_client needs a weight from 1 to 100")
    token = _USER_CLIENT.set((client_id, weight)) if client_id else None
    try:
        yield
    finally:
        if token is not None:
            _USER_CLIENT.reset(token)


def current_user_client() -> Tuple[str, Optional[int]]:
    """(id, weight) ``user_client`` sends this context's calls as, or ("", None) for the process's
    own; ``user_client(*current_user_client())`` carries it to another thread."""
    return _USER_CLIENT.get()


def client_identity() -> Tuple[str, str]:
    """(id, source): the id a recorded run went as, for its cancel (:func:`cancel_journal`), else
    the ``user_client`` this context runs as, else KBOX_MCP_CLIENT_ID (hashed when malformed), else
    a hash of CLAUDE_CODE_SESSION_ID, else <hostname>-<ppid>."""
    sent_as = _journal._SENT_AS.get()
    if sent_as is not None:
        return sent_as[0], "journal"
    user = _USER_CLIENT.get()[0]
    if user:
        return user, "user_client"
    key = (os.environ.get("KBOX_MCP_CLIENT_ID", ""),
           os.environ.get("CLAUDE_CODE_SESSION_ID", ""), os.getpid())
    got = _client_identity_memo.get(key)
    if got is None:
        if len(_client_identity_memo) > 64:
            _client_identity_memo.clear()
        got = _client_identity_memo[key] = _client_identity_now()
    return got


def _client_identity_now() -> Tuple[str, str]:
    raw = os.environ.get("KBOX_MCP_CLIENT_ID", "").strip()
    if raw:
        if _CLIENT_ID_RE.fullmatch(raw):
            return raw, CLIENT_ID_ENV
        return "h-" + _short_hash(raw), CLIENT_ID_ENV + " (not a valid id: hashed)"
    sid = os.environ.get("CLAUDE_CODE_SESSION_ID", "").strip()
    if sid:
        return "s-" + _short_hash(sid), "CLAUDE_CODE_SESSION_ID (hashed)"
    import socket
    host = re.sub(r"[^A-Za-z0-9_.@-]", "-", socket.gethostname() or "host")
    tail = f"-{os.getppid()}"
    return (host[:64 - len(tail)] or "host") + tail, "hostname-ppid"


def client_id() -> str:
    """The X-Kbox-Client value this process sends (:func:`client_identity`)."""
    return client_identity()[0]


def auth_headers(token: str) -> dict:
    sent_as = _journal._SENT_AS.get()
    if sent_as is not None:
        # the cancel of a recorded run carries the headers the run went with, so KernelBox finds
        # it under the same owner
        client, weight = sent_as
    else:
        client, weight = client_id(), _USER_CLIENT.get()[1]
    headers = {"Authorization": f"Bearer {token}", CLIENT_HEADER: client}
    if weight is not None:
        headers[CLIENT_WEIGHT_HEADER] = str(weight)
    if _ENDING.get():
        headers[SESSION_END_HEADER] = "1"
    return headers


# Drain only completed SSE bodies for pooling, bounded by time/events; incomplete streams still reconnect.
_SSE_DRAIN_ENV = "KBOX_MCP_SSE_DRAIN"
_SSE_DRAIN_S = 2.0
_SSE_DRAIN_MAX_EVENTS = 64
_sse_drain = {"state": None}          # None = not tried, str = why/ok


def _sse_drain_enabled() -> bool:
    return env_flag(_SSE_DRAIN_ENV, True)


async def _drain_finished_sse(agen, response) -> None:
    """Read the rest of a completed SSE body so httpx pools the connection."""
    import anyio
    try:
        with anyio.move_on_after(_SSE_DRAIN_S):
            for _ in range(_SSE_DRAIN_MAX_EVENTS):
                try:
                    await agen.__anext__()
                except StopAsyncIteration:
                    return             # fully read: the connection is pooled
    except Exception:                  # noqa: BLE001 — advisory
        pass
    try:
        await response.aclose()        # unbounded or broken: the old path
    except Exception:                  # noqa: BLE001
        pass


def _install_sse_drain() -> str:
    """Idempotent; refuses unless every piece it rewrites is where mcp 1.x puts it (a shape check,
    never a version). The method below is a copy of the SDK's, so test_mcp_sse_drain.py fails when
    the SDK's own changes, and that is the time to compare the two again."""
    if _sse_drain["state"] is not None:
        return _sse_drain["state"]
    if not _sse_drain_enabled():
        _sse_drain["state"] = f"off ({_SSE_DRAIN_ENV})"
        return _sse_drain["state"]
    try:
        from mcp.client import streamable_http as _sh
        cls = _sh.StreamableHTTPTransport
        event_source = _sh.EventSource
        for name in ("_handle_sse_response", "_handle_sse_event",
                     "_handle_reconnection"):
            if not callable(getattr(cls, name, None)):
                raise AttributeError(name)
        if getattr(cls._handle_sse_response, "_kbox_drain", False):
            _sse_drain["state"] = "installed"
            return _sse_drain["state"]

        async def _handle_sse_response(self, response, ctx,
                                       is_initialization: bool = False):
            last_event_id = None
            retry_interval_ms = None
            complete = False
            agen = None
            try:
                agen = event_source(response).aiter_sse()
                async for sse in agen:
                    if sse.id:
                        last_event_id = sse.id
                    if sse.retry is not None:
                        retry_interval_ms = sse.retry
                    if await self._handle_sse_event(
                            sse, ctx.read_stream_writer,
                            resumption_callback=(
                                ctx.metadata.on_resumption_token_update
                                if ctx.metadata else None),
                            is_initialization=is_initialization):
                        complete = True
                        break
            except Exception as e:                 # noqa: BLE001
                _log.debug("SSE stream ended: %s", e)
            if complete:
                await _drain_finished_sse(agen, response)
                return
            # unchanged: a stream that ended WITHOUT the result reconnects
            if last_event_id is not None:
                await self._handle_reconnection(ctx, last_event_id,
                                                retry_interval_ms)

        _handle_sse_response._kbox_drain = True
        cls._handle_sse_response = _handle_sse_response
        _sse_drain["state"] = "installed"
    except Exception as e:                         # noqa: BLE001 — advisory
        _sse_drain["state"] = f"not installed ({type(e).__name__}: {e})"
        _log.info("kbox MCP SSE drain not installed (%s); every call opens a "
                  "fresh connection", e)
    return _sse_drain["state"]


@asynccontextmanager
async def open_streams(url: str, headers: dict,
                        timeout_s: Optional[float] = None, read_timeout_s: Optional[float] = None):
    """Open streamable-http as (read, write) on mcp 1.x and 2.x, told apart by shape: 2.x renamed
    the client, moved auth onto http_client= and yields two values. Not shared with kernelbox:
    this module imports only mcp."""
    if _relay.relay_env():
        # the one network door of this module: a relayed process, and any it started, opens none
        raise KboxMcpError("mcp-config", f"this process makes its KernelBox calls through the page "
                           f"relay ({_relay.RELAY_FD_ENV}), so it opens no connection to "
                           f"{redact_urls(url)}")
    if not _ENDING.get():
        refuse_cpu_only()             # only session_end may drain an earlier process's GPU state
    _install_sse_drain()               # pooled connections; see above
    try:
        from mcp.client.streamable_http import streamablehttp_client as shc
    except ImportError:                                    # mcp >= 2.0
        from mcp.client.streamable_http import (
            streamable_http_client as shc,
        )
    if "http_client" in inspect.signature(shc).parameters:  # mcp >= 2.0
        import httpx2
        kw = {}
        if hasattr(httpx2, "Limits"):
            kw["limits"] = httpx2.Limits(keepalive_expiry=None)
        if timeout_s is not None:
            kw["timeout"] = timeout_s
        if "event_hooks" in inspect.signature(httpx2.AsyncClient).parameters:
            kw["event_hooks"] = {"response": [_read_refusal_body]}
        async with httpx2.AsyncClient(headers=headers, **kw) as hc:
            async with shc(url, http_client=hc) as st:
                yield st[0], st[1]
    else:                                                   # mcp 1.x
        kw = {}
        if "httpx_client_factory" in inspect.signature(shc).parameters:
            kw["httpx_client_factory"] = _httpx_keepalive_factory
        if timeout_s is not None:
            kw["timeout"] = timeout_s
        if read_timeout_s is not None:
            kw["sse_read_timeout"] = read_timeout_s   # mcp 1.x reads the stream for 300 s else
        async with shc(url, headers=headers, **kw) as st:
            yield st[0], st[1]


def _httpx_keepalive_factory(headers=None, timeout=None, auth=None):
    """The SDK's factory without httpx's 5 s keepalive expiry, which cost every human-paced run a
    fresh TLS handshake (~+160 ms)."""
    import httpx
    return httpx.AsyncClient(
        headers=headers,
        timeout=timeout if timeout is not None else httpx.Timeout(30.0),
        auth=auth,
        follow_redirects=True,
        limits=httpx.Limits(keepalive_expiry=None),
        event_hooks={"response": [_refuse_cross_origin_redirect, _read_refusal_body]})


_DEFAULT_PORTS = {"http": 80, "https": 443}


async def _refuse_cross_origin_redirect(response) -> None:
    """Refuse, by name, a redirect to another scheme, host or port. Its way may take another proxy
    than the first request's, which a person's process, holding no proxy with credentials, cannot
    take, and httpx drops the token on such a redirect anyway. A redirect within the
    origin, such as /mcp to /mcp/, is followed."""
    if not response.has_redirect_location:
        return
    here = response.request.url
    there = here.join(response.headers["location"])
    if (there.scheme, there.host, there.port or _DEFAULT_PORTS.get(there.scheme)) != \
            (here.scheme, here.host, here.port or _DEFAULT_PORTS.get(here.scheme)):
        raise KboxMcpError(
            "mcp-connect", f"the KernelBox MCP server at {here.scheme}://{here.host} redirected to another "
            f"origin ({there.scheme}://{there.host}), which a KernelBox client never follows",
            hint="Name the URL the server redirects to as the boundary's URL itself.")


#: the largest refusal body read for its words, before and after decoding; KernelBox's are
#: under 1 KiB
_REFUSAL_BODY_MAX = 16384
#: how long a refusal's body may take to arrive; past it the error goes without its words
_REFUSAL_READ_S = 2.0
#: how much of a refusal's words an error quotes
_REFUSAL_WORDS_MAX = 400
_REFUSAL_CODE_RE = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")
#: where _read_refusal_body leaves a refusal's (code, words), in its response's extensions
_REFUSAL_KEY = "kbox_refusal_words"


async def _read_refusal_body(response) -> None:
    """Read a small JSON error body before the SDK raises on its status, and leave its code and
    words on the response for :func:`_refusal_words`. The SDK streams every response and never
    reads an error's body. This reads the raw bytes, so the body is no more readable as text than
    before: only the words parsed here reach an error, and none of a server's text reaches
    _exception_detail, which decides retries and the down memo. The read is bounded in size, in
    decoded size and in time, so a refusal never costs more than the error it explains."""
    if response.status_code < 400:
        return
    if not response.headers.get("content-type", "").startswith("application/json"):
        return
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("identity", "gzip"):
        return
    try:
        import anyio
        size = response.headers.get("content-length")
        if size is not None and int(size) > _REFUSAL_BODY_MAX:
            return
        raw = b""
        with anyio.move_on_after(_REFUSAL_READ_S):
            async for chunk in response.aiter_raw():
                raw += chunk
                if len(raw) > _REFUSAL_BODY_MAX:
                    return                         # a chunked body past the cap
            if encoding == "gzip":
                unzip = zlib.decompressobj(zlib.MAX_WBITS | 16)
                raw = unzip.decompress(raw, _REFUSAL_BODY_MAX + 1)
                if len(raw) > _REFUSAL_BODY_MAX:
                    return
            words = _words_of(raw)
            if words is not None:
                response.extensions[_REFUSAL_KEY] = words
    except Exception:                              # noqa: BLE001 - only the error's words are lost
        pass


def _words_of(body: bytes) -> Optional[Tuple[str, str]]:
    """(code, '<error>. <hint>') from a KernelBox refusal's JSON body (the {error, code, hint}
    that kernelbox/mcp/auth.py refuses with), or None for any other body."""
    try:
        said = json.loads(body)
    except ValueError:
        return None
    if not isinstance(said, dict):
        return None
    code = said.get("code")
    if not isinstance(code, str) or not _REFUSAL_CODE_RE.fullmatch(code):
        return None                                # not a KernelBox refusal
    # one line of printable text: no control character of the server's reaches a terminal
    text = ". ".join(" ".join("".join(c if c.isprintable() else " " for c in v).split()).rstrip(".")
                     for v in (said.get("error"), said.get("hint"))
                     if isinstance(v, str) and v.strip())
    return code, text


def _error_responses(exc: BaseException):
    """Every HTTP error response inside ``exc``, a failed attempt's error, in order: those of the
    error that ended a kept session under it (_EndedUnder), those of an exception group's members,
    then its own."""
    if isinstance(exc, _EndedUnder):
        if exc.ended_by is not None:
            yield from _error_responses(exc.ended_by)
        return
    for child in getattr(exc, "exceptions", None) or ():
        yield from _error_responses(child)
    response = getattr(exc, "response", None)
    if response is not None:
        yield response


def _refusal_words(exc: BaseException, token: str = "") -> str:
    """' <code>: <words>' from what :func:`_read_refusal_body` found on the error response inside
    ``exc``, or ''. Any credential in them is redacted: ``token``, a bearer token and a URL's
    userinfo and query. They go only into an error's text, never into what decides a retry or the
    down memo."""
    for response in _error_responses(exc):
        found = getattr(response, "extensions", None) or {}
        found = found.get(_REFUSAL_KEY) if isinstance(found, dict) else None
        if isinstance(found, tuple):
            break
    else:
        return ""
    code, text = found
    if token:                                      # the whole token, never a word that holds it
        text = re.sub(rf"(?<![A-Za-z0-9_-]){re.escape(token)}(?![A-Za-z0-9_-])", "<token>", text)
    text = redact_urls(_BEARER_RE.sub("Bearer <redacted>", text))[:_REFUSAL_WORDS_MAX]
    return f" {code}" + (f": {text}" if text else "")


#: The longest a call waits out a busy answer before it sends its request again (s). KernelBox asks
#: for 2 s when it holds as many request bodies as it takes at once.
BUSY_WAIT_MAX_S = 30.0


def _busy_wait_s(exc: BaseException) -> Optional[float]:
    """The wait a busy answer inside ``exc`` asks for (s), at most BUSY_WAIT_MAX_S, or None when
    it holds none. A busy answer is KernelBox's own: an HTTP 503 with the header X-Kbox-Busy: 1
    and a Retry-After header that gives a number of seconds. The server refused the request before
    it read it, so nothing ran, and any tool may be sent again after that wait (kernelbox/mcp/
    app.py, _BodyLimitMiddleware._send_busy). A 503 with Retry-After from any other hop is not
    one: a proxy in front of a Modal KernelBox may send it after the call ran, and sending a GPU
    verb again would run and bill it twice. A Retry-After that names a date, and a 503 without
    one, are not busy answers either. The status and the headers decide, never the words of the
    body."""
    for response in _error_responses(exc):
        if getattr(response, "status_code", None) != 503:
            continue
        try:
            if response.headers.get("x-kbox-busy") != "1":
                continue
            wait = float(response.headers.get("retry-after", ""))
        except (AttributeError, TypeError, ValueError):
            continue
        if 0.0 <= wait < float("inf"):             # NaN fails both
            return min(wait, BUSY_WAIT_MAX_S)
    return None


_BUSY_HINT = (
    "the KernelBox MCP server was reached and answered busy (HTTP 503 with X-Kbox-Busy and "
    "Retry-After) before it read the request, so nothing ran: send the call again after that "
    "wait. The endpoint and the token are not the problem.")


def _client_session_cls():
    """Resolved lazily through one seam, so the session-reuse tests can substitute a fake."""
    from mcp import ClientSession
    return ClientSession


async def _tool_names(session) -> list:
    res = await session.list_tools()
    return [t.name for t in getattr(res, "tools", None) or []]


async def _list_tools_async(url: str, token: str, timeout_s: float) -> list:
    async with asyncio.timeout(timeout_s):
        return await _session_once(url, token, _tool_names)


#: How long a one-shot call under a deadline may take to unwind once it was answered or its deadline
#: fired, its transport's teardown included: the deadline's only overshoot. A teardown cut short
#: after an answer costs nothing, since the call was answered.
TEARDOWN_S = 2.0


async def call_async(url: str, token: str, tool: str, args: dict,
                      timeout_s: float, bounded: bool = False,
                      before_send: Optional[Callable[[], None]] = None) -> dict:
    """One call on a connection of its own, waited for ``timeout_s``. ``bounded``: once the answer
    is in, or the deadline fired, what is left of the call, its transport's teardown included,
    gets at most :data:`TEARDOWN_S` more, under a cancel scope that cancels every wait past it
    (asyncio's own timeout cancels once, and a teardown may wait again after that). A teardown
    cut short after the answer still returns the answer and never notes the boundary down.
    ``before_send`` (call()'s) runs once the connection is open and initialized, right before
    the request is written."""
    _observe_call(tool, url, token)
    deadline = asyncio.timeout(timeout_s)
    got: dict = {}
    hard: list = []                                # the bounded call's cancel scope
    ending = _ENDING.set(tool == "session_end")    # the header on this call's own requests

    async def answer(s):
        if before_send is not None:
            loop = asyncio.get_running_loop()
            _before_sending(before_send, lambda: loop.time() >= deadline.when())
        # read by _parse_result below, so the text copy is not needed
        got["res"] = await _call_tool(s, tool, args, structured_only=True)
        if hard:
            import anyio
            hard[0].deadline = min(hard[0].deadline, anyio.current_time() + TEARDOWN_S)
        return got["res"]
    try:
        try:
            if bounded:
                import anyio
                try:
                    with anyio.CancelScope(deadline=anyio.current_time() + timeout_s
                                           + TEARDOWN_S) as scope:
                        hard.append(scope)
                        async with deadline:
                            # httpx's connect, read, write and pool timeouts end at the deadline
                            res = await _session_once(url, token, answer, timeout_s,
                                                      read_timeout_s=timeout_s)
                except asyncio.CancelledError:
                    # A bounded call runs on a loop of its own (_run_bounded), so a cancel can
                    # only be its own deadline's: a loop blocked past the deadline and the bound
                    # delivers both at once, and neither scope then takes the cancel as its own.
                    if "res" not in got:
                        raise TimeoutError("the call's deadline passed") from None
                    res = got["res"]
                    scope = None
                if scope is not None and scope.cancelled_caught:
                    if "res" not in got:
                        raise TimeoutError("the call's deadline passed")
                    res = got["res"]               # answered: only the teardown was cut short
            else:
                async with deadline:
                    res = await _session_once(url, token, answer)
        except TimeoutError:
            if "res" not in got:
                raise
            res = got["res"]                       # answered: only the teardown was cut short
    finally:
        _ENDING.reset(ending)
        if "res" not in got and (deadline.expired() or (hard and hard[0].cancel_called)):
            # The call stopped waiting when its deadline fired, though the cancelled request and
            # session may unwind for long after it and end in an error of their own.
            late = asyncio.get_running_loop().time() - deadline.when()
            _saw_failure(time.monotonic() - max(0.0, late))
    return _parse_result(res, tool)


_NO_PAYLOAD = object()


def _decoded_payload(res):
    payload = getattr(res, "structuredContent", None)
    if isinstance(payload, dict):
        return payload
    for item in getattr(res, "content", None) or []:
        text = getattr(item, "text", None)
        if text:
            return json.loads(text)
    return _NO_PAYLOAD


class _Undecoded(dict):
    """The ``{ok: false, error}`` a reply that was not JSON reads as: equal to a tool's own such
    answer, but known apart from it, so it never reads as a run's end (:func:`run_ended`)."""


def _parse_result(res, tool: str) -> dict:
    """One reading of a tool result for both dispatch paths; the error taxonomy is load-bearing."""
    if getattr(res, "isError", False):
        text = ""
        for item in getattr(res, "content", None) or []:
            text = getattr(item, "text", "") or text
        low = text.lower()
        # A tool's arbitrary text (including a CUDA case number or bare
        # outbound 401) does not establish an HTTP/auth or payload-size cause.
        if "unauthorized" in low or "invalid token" in low:
            raise KboxMcpError(
                "mcp-auth", f"MCP auth failed for {tool}: {text[:300]}")
        if "admin access required" in low or "your tier" in low:
            # Tier refusal is authorization, classified as mcp-auth so callers attach tier remedies.
            raise KboxMcpError(
                "mcp-auth", f"MCP tool {tool} refused on tier: {text[:300]}",
                hint=_tier_hint())
        raise KboxMcpError("mcp-tool", f"MCP tool {tool} failed: "
                                       f"{text[:1000]}")
    try:
        payload = _decoded_payload(res)
    except json.JSONDecodeError as e:
        return _Undecoded(ok=False, error=e.doc[:1000])
    if payload is _NO_PAYLOAD:
        raise KboxMcpError("mcp-tool", f"MCP tool {tool} returned no payload")
    return payload


# Reconnect once only after proven session rejection; post-dispatch replay belongs solely to the outer retry policy.

_SESSION_REUSE_ENV = "KBOX_MCP_SESSION_REUSE"


def session_reuse_enabled() -> bool:
    return env_flag(_SESSION_REUSE_ENV, True)


# Session rejection marks remain narrower than transients; text cannot prove pre-dispatch, so recovery never widens outer replay policy.
_SESSION_REJECT_MARKS = ("session terminated", "session manager",
                         "no valid session", "missing session id",
                         "session not found")


def _is_session_rejection(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(s in text for s in _SESSION_REJECT_MARKS)


class _SessionDied(Exception):
    def __init__(self, inner: BaseException):
        super().__init__(str(inner))
        self.inner = inner


class _EndedUnder(Exception):
    """A kept session ended while this request was in flight, so the request may have run. It is
    never taken for a failure before sending (a resend), for a stale session (a reconnect and a
    resend) or for proof the boundary is down, whatever ended the session: that may have been
    another request's failure, so its words cannot judge this one. The one
    exception is a busy answer (_busy_wait_s), judged by its status and header alone: a kept
    session sends one request at a time (its lock, which its pings wait for too), so a busy answer
    that ended it while this request was in flight answered this request, and said nothing ran."""

    def __init__(self, ended_by: Optional[BaseException]):
        super().__init__("the MCP session ended under the request")
        self.ended_by = ended_by


#: how long a request cancelled under a call may take to unwind before the call goes on
_CANCEL_JOIN_S = 2.0


def _retrieved(task) -> None:
    # a cancelled request may still fail as it unwinds, after its call stopped waiting for it
    if not task.cancelled():
        task.exception()


async def _cancelled(task) -> None:
    task.cancel()
    await asyncio.wait((task,), timeout=_CANCEL_JOIN_S)


# The down memo judges how long a failed call waited for an answer, never how long it then spent on
# cleanup: a short wait and a slow cleanup prove nothing about the boundary. call() takes the
# smallest of three measures of an attempt's wait (_attempt_wait), because each sees what the others
# miss.
#
# First, each thread adds up the seconds it spends closing MCP sessions, and call() leaves out what
# it added during the call. That covers sessions closed before an attempt's last failure (a dead kept
# session dropped before its retry, a stale one, an earlier attempt's). It is per thread because a
# kept session is closed on the calling thread and a one-shot session's event loop runs there too.
_teardown_clock = threading.local()


def _teardown_s() -> float:
    """The seconds this thread has spent closing MCP sessions."""
    return getattr(_teardown_clock, "s", 0.0)


def _count_teardown(seconds: float) -> None:
    _teardown_clock.s = _teardown_s() + max(0.0, seconds)


def _waited_s(started: float, torn: float) -> float:
    """The seconds since ``started`` this thread spent other than closing sessions; ``torn`` is
    _teardown_s() as it read at ``started``."""
    return time.monotonic() - started - (_teardown_s() - torn)


# Second, each attempt notes the moment its wait for an answer ended in a failure: the setup failed,
# the request failed, the session ended under it, or its deadline fired. Nothing after that moment
# counts, whatever the cleanup then does: unwinds, closes, raises, or outlasts the deadline. The
# places that see the failure run on the caller's context (a one-shot session's event loop and a
# kept session's request both run in a copy of it), so they reach the attempt's cell through this
# variable. A kept session's own task keeps a cell of its own for its setup, which connect() hands
# on. The third measure is the attempt's own timeout (call()).
_FAILED_AT: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar(
    "rsi_mcp_failed_at", default=None)

# Each measure leaves out the time call()'s before_send ran: that is the caller's own time, not a
# wait for the boundary. _before_sending notes when each run of it
# began and ended in the call's list, which every attempt reaches through this variable as it
# reaches _FAILED_AT's. A measure leaves out only the part of a run inside its own span: a wait cut
# short at a failure that came while the hook ran, or that a one-shot call's deadline dates back
# (call_async), holds only the part before it.
_HOOKS: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar(
    "rsi_mcp_hooks", default=None)


def _saw_failure(at: Optional[float] = None) -> None:
    """Note that the running attempt's wait ended in a failure at ``at`` (now by default). The
    earliest note wins, since a cleanup can report the failure after the moment it happened."""
    cell = _FAILED_AT.get()
    if cell is not None:
        at = time.monotonic() if at is None else at
        cell[0] = at if cell[0] is None else min(cell[0], at)


def _hooked_s(hooks, start: float, end: float) -> float:
    """The seconds between ``start`` and ``end`` in which call()'s before_send ran: ``hooks`` holds
    the (began, ended) of each run (_HOOKS)."""
    return sum(max(0.0, min(ended, end) - max(began, start)) for began, ended in hooks)


def _attempt_wait(started: float, torn: float, failed: list,
                  cap: Optional[float] = None, hooks=()) -> float:
    """How long a failed call waited for an answer: the time since ``started`` less the sessions it
    closed, no later than its attempt's failure (``failed``, the cell _saw_failure fills), and then
    no more than ``cap``. Each measure leaves out the time before_send ran within it (``hooks``,
    _HOOKS), and the cap comes last, because it bounds the wait alone. A hook longer than what was
    left of the attempt erased the real wait before it when its time came off after the cap, and
    again when its whole time came off a wait cut short at a failure
    dated before the hook ended."""
    waited = _waited_s(started, torn) - _hooked_s(hooks, started, time.monotonic())
    if failed[0] is not None:
        waited = min(waited, failed[0] - started - _hooked_s(hooks, started, failed[0]))
    waited = max(0.0, waited)
    return waited if cap is None else min(waited, cap)


def _deadline_passed(ran: bool) -> str:
    return f"MCP call deadline expired {'while' if ran else 'before'} its before_send ran"


def _before_sending(before_send: Callable[[], None], expired: Callable[[], bool],
                    refusal: Callable[[bool], str] = _deadline_passed) -> None:
    """Run call()'s ``before_send`` where a transport is about to write the tools/call request: it
    has connected, initialized and taken its session, and nothing but the write is left. What the
    hook raises is dropped. The hook runs only while the attempt's
    deadline (``expired``) has not passed, and the deadline is read again after it, because its
    time is the call's too. A deadline that passed before or during it raises TimeoutError, as one
    that passes in the session's queue does, with nothing written. ``refusal(ran)`` words it,
    ``ran`` saying whether the hook had run; the relay, whose deadline counts as passed at its
    floor, passes one that says what was left. A hook that itself outlasts the deadline has still
    done what it does: a Run's stamp stays, though no request goes.
    When it ran goes in the call's _HOOKS, whose time the down memo leaves out, so a slow hook never
    notes the boundary down."""
    if expired():
        raise TimeoutError(refusal(False))
    began = time.monotonic()
    try:
        before_send()
    except Exception:                              # noqa: BLE001 - the caller's, never the call's
        pass
    hooks = _HOOKS.get()
    if hooks is not None:
        hooks.append((began, time.monotonic()))
    if expired():
        raise TimeoutError(refusal(True))


def _keepalive_s() -> float:
    return _env_number("KBOX_MCP_KEEPALIVE_S", 30.0, lo=0.0, hi=300.0)


class _SessionHolder:
    """One transport + ClientSession on a private loop. anyio scopes must exit in the task that
    entered them, so one long-lived task owns the lifetime and calls run beside it; lane keeps
    status calls apart from long ones."""

    def __init__(self, url: str, token: str, lane: str = ""):
        self.url = url
        self.token = token
        self.lane = lane
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self.loop.run_forever, daemon=True,
            name="kbox-mcp-session")
        self._thread.start()
        self.session = None
        self._lock: Optional[asyncio.Lock] = None
        self._ready: Optional[asyncio.Future] = None
        self._shutdown: Optional[asyncio.Event] = None
        self._task: Optional[asyncio.Future] = None
        self.dead: Optional[BaseException] = None
        self._setup_failed: list = [None]          # when the setup failed (_saw_failure's cell)

    async def _session_task(self):
        self._shutdown = asyncio.Event()
        self._lock = asyncio.Lock()
        try:
            # Setup errors must resolve readiness rather than leave connect waiting for a timeout.
            async with _initialized_session(self.url, self.token) as session:
                self.session = session
                if not self._ready.done():
                    self._ready.set_result(None)
                # Heartbeat and pooled keepalive are both required; failed pings poison before the next dispatch.
                interval = _keepalive_s()
                while True:
                    try:
                        await asyncio.wait_for(self._shutdown.wait(),
                                               timeout=interval or None)
                        break                      # orderly shutdown
                    except asyncio.TimeoutError:
                        if self._lock.locked():
                            continue               # traffic keeps it warm
                        async with self._lock:
                            # Poison inside the lock and bound ping time, so queued calls cannot dispatch into teardown.
                            try:
                                await asyncio.wait_for(
                                    self.session.send_ping(), timeout=10.0)
                            except BaseException as pe:  # noqa: BLE001
                                self.dead = pe
                                raise
        except BaseException as e:                 # noqa: BLE001
            # Retain the first poison; teardown may raise a less specific error.
            if self.dead is None:
                self.dead = e
            if not self._ready.done():
                self._ready.set_exception(e)
            # An idle transport failure is observed by the next call and rebuilt.

    async def _unless_ended(self, request):
        """Await ``request`` on this session unless the session task ends first, and then raise
        what ended it. When the transport fails under a request (a 403 on tools/call after a good
        initialize), the SDK cancels its receive loop, whose last words to the requests still
        waiting are cancelled with it, so without this a request waits out its whole deadline."""
        req = asyncio.ensure_future(request)
        req.add_done_callback(_retrieved)
        try:
            done, _ = await asyncio.wait((req, self._task), return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            _saw_failure()                         # the call's deadline, before the unwind
            await _cancelled(req)
            raise
        if req in done:
            if req.cancelled() or req.exception() is not None:
                _saw_failure()
            return req.result()
        _saw_failure()
        await _cancelled(req)
        raise _EndedUnder(self.dead)

    def connect(self, timeout_s: float) -> None:
        async def _start():
            self._ready = asyncio.get_running_loop().create_future()
            # connect can time out before setup fails on shutdown. Retrieve that
            # late exception even after wait_for has dropped the shield.
            self._ready.add_done_callback(_retrieved)
            # The session task outlives the call that opens it and runs in a copy of that call's
            # context, so give it a failure cell of its own, which only its setup's failure is read
            # from.
            _FAILED_AT.set(self._setup_failed)
            self._task = asyncio.ensure_future(self._session_task())
            await asyncio.wait_for(asyncio.shield(self._ready), timeout_s)
        fut = asyncio.run_coroutine_threadsafe(_start(), self.loop)
        try:
            fut.result(timeout=budget_clock.left(timeout_s + 10.0))
        except BaseException:
            # A setup that failed is heard of only after its cleanup, or not at all when connect()
            # stops waiting while that cleanup still runs, so the failure's own moment goes on.
            if self._setup_failed[0] is not None:
                _saw_failure(self._setup_failed[0])
            self.close()
            raise

    @staticmethod
    def _run_translating_rejection(fn):
        try:
            return fn()
        except (_SessionDied, _EndedUnder):
            raise
        except BaseException as e:                 # noqa: BLE001
            if _is_session_rejection(e):
                raise _SessionDied(e) from e
            raise

    def call_tool_sync(self, tool: str, args: dict, timeout_s: float,
                       before_send: Optional[Callable[[], None]] = None,
                       until: float = float("inf")):
        """Raises _SessionDied for the provably-not-executed rejections; in-flight failures poison
        the holder. ``before_send`` (call()'s) runs once the call holds the session and may go,
        right before its request is written, and only before both this call's deadline and
        ``until``, the caller's own on time.monotonic(). ``timeout_s`` is never under 50 ms
        (_call_via_cache), which must not give a hook time its caller no longer
        has."""
        if self.dead is not None:
            raise _SessionDied(self.dead)
        admission = threading.Lock()
        dispatched = abandoned = False
        deadline = self.loop.time() + timeout_s

        async def _do():
            nonlocal dispatched
            async with asyncio.timeout_at(deadline):
                async with self._lock:
                    if self.dead is not None:
                        raise _SessionDied(self.dead)
                    with admission:
                        if abandoned:
                            raise asyncio.CancelledError
                        if self.loop.time() >= deadline:
                            raise TimeoutError("MCP call deadline expired")
                        budget_clock.left()
                        if before_send is not None:
                            _before_sending(before_send, lambda: self.loop.time() >= deadline
                                            or time.monotonic() >= until)
                        dispatched = True
                    try:
                        # its one caller, _call_via_cache, reads the result with _parse_result
                        return await self._unless_ended(_call_tool(self.session, tool, args,
                                                                   structured_only=True))
                    except BaseException as e:     # noqa: BLE001
                        # Poison before unlocking so queued calls see death before admission.
                        self.dead = self.dead or e
                        raise

        def _await_call():
            nonlocal abandoned
            fut = asyncio.run_coroutine_threadsafe(_do(), self.loop)
            try:
                return fut.result(timeout=budget_clock.left(timeout_s + 10.0))
            except TimeoutError:
                # Serialize abandonment with admission; queue expiry must not poison another active request.
                with admission:
                    abandoned = True
                    if dispatched:
                        self.dead = self.dead or TimeoutError("MCP call deadline expired")
                fut.cancel()
                budget_clock.left()
                raise

        return self._run_translating_rejection(_await_call)

    def _request_sync(self, request, timeout_s: float, *, poison: bool):
        if self.dead is not None:
            raise _SessionDied(self.dead)
        deadline = self.loop.time() + timeout_s

        async def _do():
            async with asyncio.timeout_at(deadline):
                async with self._lock:
                    if self.dead is not None:
                        raise _SessionDied(self.dead)
                    try:
                        return await self._unless_ended(request(self.session))
                    except BaseException as e:
                        if poison:
                            self.dead = self.dead or e
                        raise
        fut = asyncio.run_coroutine_threadsafe(_do(), self.loop)
        return fut.result(timeout=budget_clock.left(timeout_s + 10.0))

    def list_tools_sync(self, timeout_s: float) -> list:
        return self._run_translating_rejection(
            lambda: self._request_sync(_tool_names, timeout_s, poison=False))

    def ping_sync(self, timeout_s: float) -> None:
        self._request_sync(lambda s: s.send_ping(), timeout_s, poison=True)

    def close(self, timeout_s: float = 5.0) -> None:
        """Bounded and idempotent: a dead transport can hang its own aclose."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        began = time.monotonic()
        try:
            if self._shutdown is not None:
                self.loop.call_soon_threadsafe(self._shutdown.set)
            if self._task is not None:
                async def _join():
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(self._task), timeout_s)
                    except BaseException:          # noqa: BLE001
                        self._task.cancel()
                        # Await bounded cancellation unwind before stopping the loop or anyio contexts remain live.
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(self._task), 2.0)
                        except BaseException:      # noqa: BLE001
                            pass
                    # A call in flight unwinds its request (_unless_ended) before the loop stops,
                    # or it waits out its whole timeout on a loop that no longer runs.
                    if self._lock is not None:
                        try:
                            await asyncio.wait_for(self._lock.acquire(), _CANCEL_JOIN_S + 0.5)
                            self._lock.release()
                        except BaseException:      # noqa: BLE001
                            pass
                asyncio.run_coroutine_threadsafe(
                    _join(), self.loop).result(timeout=timeout_s + 5.0)
        except BaseException:                      # noqa: BLE001
            pass
        finally:
            try:
                self.loop.call_soon_threadsafe(self.loop.stop)
                self._thread.join(timeout=5.0)
            except BaseException:                  # noqa: BLE001
                pass
            _count_teardown(time.monotonic() - began)


_session_cache_lock = threading.Lock()
_session_cache: dict = {}
_session_cache_pid: Optional[int] = None

# Short read-only status tools use a separate session; long calls must never enter this lane.
_STATUS_LANE = "status"
_STATUS_LANE_TOOLS = frozenset({"server_status", "gpu_queue", "gpu_catalog"})


# A block may pin its other calls to a cached session of their own (session_lane): a session admits
# one call at a time, so pages fetched together need one each (kernelscope's kbox_client.fetch_blobs).
_PINNED_LANE: "contextvars.ContextVar[str]" = contextvars.ContextVar("rsi_mcp_lane", default="")


def _lane_of(tool: str) -> str:
    return _STATUS_LANE if tool in _STATUS_LANE_TOOLS else _PINNED_LANE.get()


@contextmanager
def session_lane(name: str):
    """Run the block's calls (the status tools aside) on the cached session ``name``."""
    token = _PINNED_LANE.set(str(name or ""))
    try:
        yield
    finally:
        _PINNED_LANE.reset(token)


def pinned_lane() -> str:
    """The cached session that session_lane() pinned this context's calls to, or "" for the
    main one."""
    return _PINNED_LANE.get()


def open_session(lane: str, timeout_s: float = 30.0) -> bool:
    """Open the selected boundary's cached session ``lane`` now (before the calls that use it);
    False when sessions are not reused here or it cannot be opened."""
    if not session_reuse_enabled() or _relay.relayed():
        return False
    try:
        url, token, _agent = resolve_boundary()
        get_session(url, token, timeout_s, lane)
        return True
    except Exception:                          # noqa: BLE001 - the calls open it then
        return False


def _cache_key(url: str, token: str, lane: str = "") -> tuple:
    # never hold the token itself as a dict key an introspection could dump; the client id and its
    # weight are part of the key because the session's headers carry them
    weight = _USER_CLIENT.get()[1]
    who = client_id() if weight is None else f"{client_id()}#{weight}"
    key = (url, hashlib.sha256(token.encode()).hexdigest()[:16], who)
    return key + (lane,) if lane else key


def get_session(url: str, token: str, timeout_s: float,
                 lane: str = "") -> _SessionHolder:
    """A forked child inherits entries whose loops do not exist here; the pid check drops them
    without closing."""
    global _session_cache_pid
    key = _cache_key(url, token, lane)
    stale = None
    with _session_cache_lock:
        if _session_cache_pid != os.getpid():
            _session_cache.clear()          # inherited: never close (parent's)
            _session_cache_pid = os.getpid()
        holder = _session_cache.get(key)
        if holder is not None and holder.dead is None:
            return holder
        if holder is not None:
            stale = _session_cache.pop(key, None)
    if stale is not None:
        stale.close()
    # Connect outside the cache mutex; unrelated credentials must not wait. Close the losing racing holder.
    fresh = _SessionHolder(url, token, lane)
    fresh.connect(timeout_s)
    with _session_cache_lock:
        cur = _session_cache.get(key)
        if cur is not None and cur.dead is None:
            winner, loser = cur, fresh
        else:
            _session_cache[key] = fresh
            winner, loser = fresh, None
    if loser is not None:
        loser.close()
    return winner


def _drop_session(url: str, token: str, holder: _SessionHolder) -> None:
    """Close the holder a caller broke, and forget it unless another one replaced it already: a
    stale caller must not pop the holder that replaced its own."""
    with _session_cache_lock:
        key = _cache_key(url, token, holder.lane)
        if _session_cache.get(key) is holder:
            del _session_cache[key]
    holder.close()


def reset_session_cache() -> None:
    """Close and forget every cached session (tests; config changes)."""
    with _session_cache_lock:
        holders = list(_session_cache.values())
        _session_cache.clear()
    for h in holders:
        h.close()


def _call_via_cache(url: str, token: str, tool: str, args: dict,
                    timeout_s: float, resend: bool = True,
                    before_send: Optional[Callable[[], None]] = None) -> dict:
    """Connect failures go straight to call()'s retry loop; retrying here too would double the
    attempts. A request a dead session rejected is sent once more on a fresh session, unless
    ``resend`` is False (call()'s): then that rejection is final. ``before_send``: call()'s, run
    as each request is written (_SessionHolder.call_tool_sync), and only before this call's own
    deadline, which _left()'s 50 ms floor never stretches for it."""
    deadline = time.monotonic() + timeout_s

    def _left() -> float:
        # Never pass a zero wait: spent budgets must raise timeout rather than ValueError.
        return budget_clock.left(max(0.05, deadline - time.monotonic()))
    lane = _lane_of(tool)
    failed = _FAILED_AT.get()
    tries = 2 if resend else 1
    for attempt in range(tries):
        if failed is not None:
            failed[0] = None        # the retry after a dead session waits afresh (_saw_failure)
        holder = get_session(url, token, _left(), lane)
        try:
            res = holder.call_tool_sync(tool, args, _left(), before_send, until=deadline)
        except _SessionDied as died:
            _drop_session(url, token, holder)
            if attempt + 1 == tries:
                raise died.inner
        except BaseException as exc:               # noqa: BLE001
            # A healthy queue timeout belongs to this caller, not the holder.
            if not isinstance(exc, TimeoutError) or holder.dead is not None:
                _drop_session(url, token, holder)
            raise
        else:
            return _parse_result(res, tool)


# The relay's frame limit, which the worker's side (_mcp_relay) and the serve's side
# (studio/kernelscope/src/lineinfo_split/serve/own_gpu.py) both read here.
#: A reply larger than this is refused rather than read into memory.
RELAY_MAX_FRAME_BYTES = 256 << 20


def dispatch(url: str, token: str, tool: str, args: dict,
              timeout_s: float, keep_open: bool = True, bounded: bool = False,
              resend: bool = True, before_send: Optional[Callable[[], None]] = None) -> dict:
    """One attempt of call()'s on its transport. ``before_send`` runs right before the tools/call
    request is written (_before_sending), and a stand-in for this function runs it where it would
    write one."""
    # five arguments otherwise, a seam tests replace
    sending = {} if before_send is None else {"before_send": before_send}
    if url == _relay.RELAY_URL or _relay.relay_env():
        # a relayed process's every call goes through the relay, whatever URL a caller passed
        # (``config=``); in a process it started, relay_fd refuses
        return _relay.relay_call(tool, args, timeout_s, **sending)
    # One-shot dispatch owns no cached session or heartbeat. A session_end always goes on a
    # connection of its own, whose requests carry SESSION_END_HEADER (call_async).
    if keep_open and session_reuse_enabled() and tool != "session_end":
        if not resend:
            return _call_via_cache(url, token, tool, args, timeout_s, resend=False, **sending)
        return _call_via_cache(url, token, tool, args, timeout_s, **sending)
    if bounded:
        return _run_bounded(call_async(url, token, tool, args, timeout_s, bounded=True, **sending),
                            time.monotonic() + timeout_s + TEARDOWN_S)
    return asyncio.run(call_async(url, token, tool, args, timeout_s, **sending))


def _run_bounded(coro, until: float):
    """``asyncio.run(coro)`` whose close waits for nothing past ``until``. ``asyncio.run`` and a
    Runner wait up to 300 s for the loop's default executor, where a stalled name lookup runs and
    no cancel reaches: here what is left of the loop's tasks and its executor get until ``until``,
    and a lookup still stalled is left to finish on its thread."""
    import warnings
    loop = asyncio.new_event_loop()
    try:
        try:
            return loop.run_until_complete(coro)
        except asyncio.CancelledError:
            # this loop is the call's own, so nothing else cancelled it: its deadline did
            raise TimeoutError("the call's deadline passed") from None
    finally:
        try:
            rest = [t for t in asyncio.all_tasks(loop) if not t.done()]
            for t in rest:
                t.cancel()
            if rest:
                loop.run_until_complete(asyncio.wait(rest, timeout=max(0.05, until - time.monotonic())))
            loop.run_until_complete(asyncio.wait_for(loop.shutdown_asyncgens(),
                                                     max(0.05, until - time.monotonic())))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # "did not finish joining"
                loop.run_until_complete(loop.shutdown_default_executor(
                    timeout=max(0.05, until - time.monotonic())))
        except Exception:                          # noqa: BLE001 - the call's answer stands
            pass
        finally:
            loop.close()


def _exception_detail(exc: BaseException) -> str:
    if isinstance(exc, _EndedUnder):
        if exc.ended_by is None or isinstance(exc.ended_by, asyncio.CancelledError):
            return "the session was closed under the call"
        return _exception_detail(exc.ended_by)
    children = getattr(exc, "exceptions", None)
    if children:
        return "; ".join(dict.fromkeys(_exception_detail(e) for e in children))
    response = getattr(exc, "response", None)
    if response is not None and hasattr(response, "status_code"):
        detail = f"HTTP {response.status_code}"
        # Do not expose gateway HTML, request headers or secrets in operation errors.
        try:
            body = response.text.strip()
            if body.startswith("modal-http:"):
                detail += ": " + " ".join(body.split())[:300]
        except Exception:
            pass  # streaming error responses may not have a readable body
        return detail
    return f"{type(exc).__name__}: {exc}"


#: Failure texts that prove nothing reached the tool: the connection never
#: opened, or the session died during initialize (a cold container).
_PRE_SEND_MARKERS = ("session terminated", "session manager", "connecterror",
                     "connect error")
# Mid-stream loss proves the boundary answered and must never establish absence.
_DROP_MARKS = ("remoteprotocolerror", "server disconnected",
               "connection reset", "incomplete", "peer closed",
               "session terminated", "session manager")


def _is_transient(exc: BaseException) -> bool:
    """A cold-container hiccup ('Session terminated' while the ASGI app boots) worth one retry: a
    failure before sending, or a drop mid-stream."""
    text = _exception_detail(exc).lower()
    return any(s in text for s in _PRE_SEND_MARKERS + _DROP_MARKS)


# Only read-only tools may replay an ambiguous post-dispatch failure; GPU verbs cannot.
_RESEND_SAFE_TOOLS = frozenset({"server_status", "gpu_catalog", "kbox_orient",
                                "kbox_help"})


def _timeout_inside(exc: BaseException) -> bool:
    """anyio raises exception groups, which except TimeoutError does not catch."""
    if isinstance(exc, TimeoutError) or any(
            "Timeout" in c.__name__ for c in type(exc).__mro__
            if c not in (BaseException, Exception)):
        return True
    # SDK request timeout may be McpError 408 rather than a Timeout subclass.
    if type(exc).__name__ == "McpError" \
            and getattr(getattr(exc, "error", None), "code", None) == 408:
        return True
    return any(_timeout_inside(e) for e in getattr(exc, "exceptions", ()) or ()
               if isinstance(e, BaseException))


def _may_resend(tool: str, exc: BaseException) -> bool:
    """Re-send only a failure proven before sending, or a cold-start transient of a side-effect-
    free tool."""
    if isinstance(exc, _EndedUnder):
        return tool in _RESEND_SAFE_TOOLS           # sent, so only a tool that may run twice
    text = _exception_detail(exc).lower()
    if any(s in text for s in _PRE_SEND_MARKERS):
        return True
    return tool in _RESEND_SAFE_TOOLS and _is_transient(exc)


def _retries() -> int:
    return _env_number("KBOX_MCP_RETRIES", 2, cast=int, lo=0, hi=5)


# Memoize only proven absence, never auth/tool answers or mid-stream loss; clear on answers and match failed-probe TTL.
DOWN_MEMO_S = 30.0
#: A wait this long with no answer is evidence; anything shorter is not.
DOWN_MIN_WAIT_S = 20.0
#: …or the transport said outright that it could not connect.
_DOWN_MARKS = ("connecterror", "connect error", "connection refused",
               "all connection attempts failed", "no route to host",
               "network is unreachable", "name or service not known",
               "temporary failure in name resolution")
_down_lock = threading.Lock()
_down: dict = {"url": None, "at": 0.0, "err": None}
# A wait overlapping any answer, including the status lane, cannot establish absence.
_answered: dict = {}


def _down_window_s() -> float:
    return _env_number("KBOX_MCP_DOWN_MEMO_S", DOWN_MEMO_S, lo=0.0, hi=120.0)


def _down_note(url: str, err: "KboxMcpError", waited_s: float,
               started: Optional[float] = None, said: Optional[str] = None) -> None:
    """Remember a failure that proves the boundary did not answer; an answer since started voids
    it. ``said`` is the failure's text to judge when ``err`` also quotes a server's words."""
    if started is None:
        started = time.monotonic() - waited_s
    if err.stage not in ("mcp-connect", "mcp-timeout") or not _down_window_s():
        return
    if url == _relay.RELAY_URL:
        return                    # one page call's failure says nothing about a KernelBox's health
    text = (said if said is not None else str(err)).lower()
    if any(m in text for m in _DROP_MARKS):
        return                    # a mid-stream drop: something answered
    if waited_s < DOWN_MIN_WAIT_S and not any(m in text
                                               for m in _DOWN_MARKS):
        return
    with _down_lock:
        if _answered.get(url, float("-inf")) >= started:
            return                # it answered another call meanwhile
        _down.update({"url": url, "at": time.monotonic(), "err": err})


def forget_down(url: Optional[str] = None, answered: bool = False) -> None:
    with _down_lock:
        if url is None:
            _answered.clear()
        elif answered:
            _answered[url] = time.monotonic()
        if url is None or _down["url"] == url:
            _down.update({"url": None, "at": 0.0, "err": None})


def clear_down_memos() -> None:
    """Forget every boundary this process marked down and every one it saw answer, so the next
    call to each tries it afresh. Tests outside core call it between cases."""
    forget_down()


def _down_hit(url: str) -> Optional["KboxMcpError"]:
    window = _down_window_s()
    if not window:
        return None
    with _down_lock:
        if _down["url"] != url or _down["err"] is None:
            return None
        age = time.monotonic() - _down["at"]
        if age >= window:
            _down.update({"url": None, "at": 0.0, "err": None})
            return None
        err = _down["err"]
    return KboxMcpError(
        err.stage, f"{err}  (measured {age:.0f}s ago; this request was not "
        f"sent — the boundary is retried {window:.0f}s after the failure)",
        hint=err.hint)


# 48 MiB leaves headroom below measured Modal resets at 64 MiB; this limit is not established for other hosts.
HOSTED_REQUEST_CEILING_BYTES = 48 * 1024 * 1024
#: the JSON-RPC envelope around a tool's arguments (method, id, name)
_REQUEST_ENVELOPE_BYTES = 1024


def modal_hosted(url: str) -> bool:
    """Whether ``url`` names a Modal-hosted server, whose web front limits request and reply sizes."""
    host = (urllib.parse.urlparse(url).hostname or "").lower().rstrip(".")
    return host.endswith(".modal.run")


def request_size_problem(url: str, tool: str, args) -> Optional[str]:
    """Why ``tool(args)`` would not reach a Modal-hosted server, or None."""
    if not modal_hosted(url):
        return None
    try:
        size = len(json.dumps(args, separators=(",", ":"), ensure_ascii=False,
                              default=str).encode("utf-8")) + _REQUEST_ENVELOPE_BYTES
    except (TypeError, ValueError):
        return None                  # the dispatch reports what cannot encode
    if size <= HOSTED_REQUEST_CEILING_BYTES:
        return None
    return (f"{tool}'s request is about {size:,} bytes, over the "
            f"{HOSTED_REQUEST_CEILING_BYTES:,}-byte limit of a Modal-hosted "
            "KernelBox: Modal's proxy resets a larger request (it would read as "
            "'cannot reach the server'). Nothing was sent")


_REQUEST_SIZE_HINT = (
    "send fewer bytes per call: split the batch into calls under the limit; "
    "upload large inputs once with stage_blob (chunked; kbox_help('stage_blob')) "
    "and name the staging/ file where the tool takes one; return big outputs "
    "with return.mode 'volume'")


def _check_request_size(url: str, tool: str, args) -> None:
    why = request_size_problem(url, tool, args)
    if why is not None:
        raise KboxMcpError("mcp-tool", why, hint=_REQUEST_SIZE_HINT)


# A billed boundary refuses unless the caller chose it: an agent that forgot to select one must not
# start paid work on the registry's default. The rule is Remote.preflight's, enforced here at the door.
_STATUS_TOOL = "server_status"
#: tools an unchosen boundary may still be sent, because none of them can start billed work: the
#: reads a caller needs before it can choose anything (the backend, the arch), CompileIQ's list
#: and cancel, because cancel is how a user stops spending (45), and session_end, which
#: stops a session's work and must go with SESSION_END_HEADER alone, never after a server_status
UNCHECKED_TOOLS = frozenset({_STATUS_TOOL, "gpu_catalog", "compileiq_list", "compileiq_cancel",
                             "session_end"})


#: KboxMcpError.reason of :func:`unchosen_billed_error`, whose detail names the default and defined
#: boundaries, so a caller can tell this refusal from another boundary one without reading its words
REASON_UNCHOSEN_BILLED = "unchosen-billed"


def unchosen_billed_hint(name: Optional[str], names, backend: Optional[str] = None) -> str:
    """The way past a billed boundary nothing chose, in words both its readers can follow: an MCP or
    /api call names it in its boundary key, a shell with --boundary (the hint said only "export
    KBOX_MCP_BOUNDARY=NAME", which an agent cannot do). It names a boundary only when the registry
    defines it, and with no registry a call cannot name one, since the serve refuses the key then."""
    if not names:
        return ("no named boundaries are defined, so a call cannot choose one: whoever starts this "
                "chooses its KernelBox by exporting KBOX_MCP_URL")
    defined = " (defined: %s)" % ", ".join(names)
    if name in names:
        bills = "bills per run" if backend else "counts as billed"
        return ('name it on the call, which sends the work there and %s: boundary: "%s" on '
                "an MCP or /api call, --boundary %s in a shell%s" % (bills, name, name, defined))
    return ('name one of the defined boundaries on the call: boundary: "NAME" on an MCP or /api call, '
            "--boundary NAME in a shell%s" % defined)


def unchosen_billed_error(name: Optional[str], backend: Optional[str]) -> KboxMcpError:
    """The refusal of a billed boundary nothing chose; ``backend`` None means the server named
    none, which counts as billed."""
    names = boundary_names()
    runs_on = ("the %s backend, which bills per run" % backend if backend else
               "a GPU backend its server does not name, which counts as billed per run")
    return KboxMcpError(
        "boundary",
        "nothing selected a boundary, and the default one (%s) runs on %s; refusing to send GPU "
        "work there unasked" % (name, runs_on),
        hint=unchosen_billed_hint(name, names, backend),
        detail={"default": name, "defined": list(names), "backend": backend},
        reason=REASON_UNCHOSEN_BILLED)


def gpu_backend(status) -> Optional[str]:
    """Return the GPU backend name from a ``server_status`` dict, or None."""
    be = status.get("backends") if isinstance(status, dict) else None
    be = be.get("gpu") if isinstance(be, dict) else None
    return be if isinstance(be, str) and be else None


_gpu_backend = gpu_backend


def refuse_unchosen_billed(url: str, tool: str, ask_status,
                           chosen_by: Optional[str] = None) -> bool:
    """Refuse ``tool`` before it is sent when nothing chose the boundary and ``url``'s GPU backend
    is not "local"; True when it asked. ``ask_status()`` reads server_status every time: a server
    behind one URL may change, and an unchosen call can only go out to a local backend."""
    if tool in UNCHECKED_TOOLS or chosen_by or boundary_chosen_by() is not None:
        return False
    return refuse_billed(url, tool, ask_status)


def refuse_billed(url: str, tool: str, ask_status) -> bool:
    """:func:`refuse_unchosen_billed` for a caller that already knows nothing chose ``url``:
    ``kbox compileiq`` resolves its server once and keeps an MCP session of its own, so a selection
    made after that lookup must not count. True when it asked."""
    if tool in UNCHECKED_TOOLS:
        return False
    try:
        status = ask_status()
    except KboxMcpError as e:                # anything else (a caller's BudgetExpired) as it is
        raise KboxMcpError(e.stage, "the boundary check before %s could not read server_status: "
                           "%s" % (tool, e), hint=e.hint, detail=e.detail, reason=e.reason) from None
    backend = _gpu_backend(status)
    if backend == "local":
        return True
    try:
        named = [n for n, s in load_boundaries()[0].items() if s["url"] == url]
    except KboxMcpError:
        named = []
    raise unchosen_billed_error(named[0] if named else "unnamed: %s" % redact_urls(url),
                                backend)


def route_proxy(url: str) -> Optional[str]:
    """The environment proxy that httpx, as this module's client uses it (trust_env, no proxy of
    its own), picks for ``url`` in this process, or None for a direct connection: httpx's own
    reading of the environment and its own pattern order (httpx.Client's mounts). urllib's reading
    differs, because it takes the proxy for a "*" among other NO_PROXY entries or for a URL-form
    entry."""
    import httpx
    from httpx._utils import URLPattern, get_environment_proxies
    target = httpx.URL(url)
    mounts = [(URLPattern(key), proxy) for key, proxy in get_environment_proxies().items()]
    for pattern, proxy in sorted(mounts, key=lambda mount: mount[0]):
        if pattern.matches(target):
            return proxy
    return None


def connect_target(url: str) -> Optional[Tuple[str, int, bool]]:
    """``(host, port, via_proxy)`` of the TCP peer a call to ``url`` connects to: the URL's own
    host and port, or those of the proxy the HTTP client takes to it (:func:`route_proxy`). None
    for a URL that names no http or https host, or one httpx refuses, which no call connects to."""
    import httpx

    def host_port(text: str):
        try:
            parts = urllib.parse.urlsplit(text.strip())
            port = parts.port or {"https": 443, "http": 80}.get(parts.scheme)
        except ValueError:
            return None
        return (parts.hostname, port) if parts.hostname and port else None
    own = host_port(url)
    if own is None or urllib.parse.urlsplit(url.strip()).scheme not in ("http", "https"):
        return None
    try:
        proxy = route_proxy(url.strip())
    except httpx.InvalidURL:
        return None
    through = host_port(proxy) if proxy else None
    if through is not None:
        return through[0], through[1], True
    return own[0], own[1], False


#: The TCP ports this process may connect to, when a sandbox limits them (a person's serve,
#: lineinfo_split serve/personal_backend.py:confine_reach), else None.
_REACHABLE_PORTS: Optional[frozenset] = None


def limit_ports(ports) -> None:
    """From now on refuse, by name, a call whose TCP peer (connect_target) is on none of ``ports``,
    where it would otherwise fail with a bare EACCES from the sandbox. None lifts the limit."""
    global _REACHABLE_PORTS
    _REACHABLE_PORTS = None if ports is None else frozenset(int(p) for p in ports)


def limited_ports() -> Optional[list]:
    """The ports :func:`limit_ports` allows, sorted, or None when none are limited."""
    return None if _REACHABLE_PORTS is None else sorted(_REACHABLE_PORTS)


def _check_reachable(url: str) -> None:
    if _REACHABLE_PORTS is None:
        return
    target = connect_target(url)
    if target is not None and target[1] not in _REACHABLE_PORTS:
        raise KboxMcpError(
            "mcp-config",
            f"personal_boundary_unreachable: this person's serve may connect only to the KernelBox "
            f"ports it found when it started ({', '.join(map(str, sorted(_REACHABLE_PORTS))) or 'none'}), "
            f"and this boundary's port {target[1]} is not one of them, because the boundary was "
            f"added or moved after that, so the call was not sent",
            hint="this serve picks the boundary up when it next starts, after 15 idle minutes, or "
                 "at once when the owner restarts the front")


def _prepare_call(tool: str, args: dict, timeout_s: Optional[float],
                  config: Optional[Tuple[str, str]], keep_open: bool,
                  deadline: Optional[float], mark_down: bool) -> Tuple[str, str, float, float, float, float]:
    """Run pre-flight checks, resolve config, and enforce any unchosen billed-boundary gate."""
    # Ending a recorded session starts no GPU work, and a restarted CPU-only serve may still
    # need to erase the remote state its previous process created.
    if tool != "session_end":
        refuse_cpu_only()
    if tool in _journal._RUN_TOOLS:
        if _journal.journal_stopped():
            raise KboxMcpError("mcp-tool", _journal.STOPPED_WORDS)
        _journal._journal_path()  # a journal this process cannot name refuses before a run goes out
    url, token = (config if config is not None
                  else resolve_config(prefer_admin=tool in _ADMIN_TOOLS))
    _check_reachable(url)
    _check_request_size(url, tool, args)
    known_down = _down_hit(url)
    if known_down is not None:
        raise known_down
    t_start = time.monotonic()
    torn = _teardown_s()          # the down memo leaves out the sessions this call closes
    t = timeout_s if timeout_s is not None else call_timeout_s()
    if deadline is not None:
        t = min(t, deadline - time.monotonic())
        if t <= 0:
            raise KboxMcpError("mcp-timeout", f"MCP call {tool} was not sent: its deadline passed")
    t_total = t
    # server_status is never checked, so this read cannot recurse; it retries, and answers or
    # notes the down memo, as any call does
    if refuse_unchosen_billed(url, tool, lambda: call(
            _STATUS_TOOL, {}, timeout_s=t_total, config=(url, token), keep_open=keep_open,
            deadline=deadline, mark_down=mark_down)):
        t = t_total - (time.monotonic() - t_start)      # one deadline for the check and the call
        if t <= 0:
            raise KboxMcpError("mcp-timeout", f"MCP call {tool} was not sent: the boundary check "
                               f"before it used its whole {t_total:.1f}s")
    return url, token, t_start, torn, t, t_total


def _dispatch_call(url: str, token: str, tool: str, args: dict, t: float,
                   keep_open: bool, deadline: Optional[float], resend: bool,
                   sending: dict) -> dict:
    """Invoke ``dispatch`` while preserving its five-argument test-seam signature."""
    if keep_open and not resend:
        return dispatch(url, token, tool, args, t, resend=False, **sending)
    if keep_open:
        return dispatch(url, token, tool, args, t, **sending)
    if deadline is not None:
        # its transport's teardown is cut at TEARDOWN_S once the answer is in
        return dispatch(url, token, tool, args, t, keep_open=False, bounded=True, **sending)
    return dispatch(url, token, tool, args, t, keep_open=False, **sending)


def _handle_call_error(e: Exception, url: str, token: str, tool: str, t: float,
                       attempt: int, attempts: int, since: float, torn: float,
                       waited_before: float, failed: list, hooks: list,
                       mark_down: bool, deadline: Optional[float]) -> None:
    """Classify a failed call attempt, sleep before retrying when allowed, or raise KboxMcpError.
    ``since`` is when the call's wait for an answer began, for the down memo (call), and ``torn``
    is _teardown_s() as it read then."""
    if _timeout_inside(e):                 # a timeout, or one in a group
        err = KboxMcpError(
            "mcp-timeout", f"MCP call {tool} exceeded {t:.0f}s "
            f"(KBOX_MCP_CALL_TIMEOUT_S) against {url}")
        if mark_down:
            _down_note(url, err, _attempt_wait(since, torn, failed, waited_before + t, hooks),
                       since)
        raise err from e
    busy_s = _busy_wait_s(e)
    if busy_s is not None:
        # The server answered busy before it read the request, so it is up and nothing ran: the
        # call waits as asked and sends the request again, whatever the tool, within its attempts
        # and its deadline. The answer counts as one, so no failure that began before it, another
        # call's included, marks the boundary down; call() judges this call's later attempts from
        # their own start.
        forget_down(url, answered=True)
        if attempt + 1 < attempts and (deadline is None or time.monotonic() + busy_s < deadline):
            budget_clock.sleep(busy_s)
            return
        raise KboxMcpError("mcp-connect", _refusal_words(e, token).join((
            f"the KernelBox MCP server at {url} is busy and ran nothing: {_exception_detail(e)}",
            f" (it asked for a wait of {busy_s:g} s"
            + (f"; {attempt + 1} attempts)" if attempt > 0 else ")"))), hint=_BUSY_HINT)
    if attempt + 1 < attempts and _may_resend(tool, e):
        pause = 1.5 * (attempt + 1)                      # 1.5s, 3.0s, ...
        if deadline is not None:
            pause = min(pause, max(0.0, deadline - time.monotonic()))
        budget_clock.sleep(pause)
        return
    plain = (f"cannot reach the KernelBox MCP server at {url}: {_exception_detail(e)}",
             f" (after {attempt + 1} attempts)" if attempt > 0 else "")
    err = KboxMcpError("mcp-connect", _refusal_words(e, token).join(plain))
    # the memo judges the transport's words, never a server's, and a session that ended
    # under a call had answered, so it proves nothing about the boundary being down
    if mark_down and not isinstance(e, _EndedUnder):
        _down_note(url, err, _attempt_wait(since, torn, failed, hooks=hooks),
                   since, said="".join(plain))
    raise err


def call(tool: str, args: dict, *, timeout_s: Optional[float] = None,
         config: Optional[Tuple[str, str]] = None,
         keep_open: bool = True, deadline: Optional[float] = None, resend: bool = True,
         mark_down: bool = True, before_send: Optional[Callable[[], None]] = None) -> dict:
    """Synchronous MCP tool call; every failure raises KboxMcpError. keep_open=False uses a
    connection of its own and leaves no session or heartbeat behind. A GPU run KernelBox takes is
    recorded in the in-flight journal before anything waits for it, and forgotten once an answer
    says it ended. ``deadline`` (time.monotonic) bounds every attempt and the waits between them
    together, where ``timeout_s`` bounds each attempt; an attempt's bound covers its connect, its
    MCP initialize and its tools/call alike.

    ``resend=False`` sends the tools/call once on every path: no retry here, and on a kept session
    none on a fresh session after a rejection (_call_via_cache). It is for a caller that checks
    before each send whether it may still go (a Run's GPU boot), where a resend 1.5 s or 3 s later
    would skip those checks. ``mark_down=False``: a failure never marks the boundary down (the down
    memo, DOWN_MEMO_S), for a call that only saves time (that boot), whose failure would otherwise
    refuse the next 30 s of this process's calls unsent, the Run it boots for among them.

    ``before_send()`` runs right before the transport writes the tools/call request: after the
    checks this call makes before it connects, and after the attempt has connected, initialized and
    taken its session (_before_sending). The checks are the CPU-only rule, the journal's stop and
    path, the offline switch and the boundary's resolution, its reachability, the request's size,
    the down memo, the deadline, the billed-boundary check with its server_status read, the private
    call observer and the operation budget. Whatever stops a call or an attempt before that point
    runs no before_send: one of those checks, a wait in a kept session's or the relay's queue past
    the deadline, or a connect or initialize that fails, say. Over the relay, a deadline with less
    than _mcp_relay.RELAY_MIN_CALL_S left counts as passed, before before_send, after it and before
    the write alike.

    Whatever stops the request from reaching KernelBox once before_send has run leaves what it did
    (a Run's dispatch stamp) with no request sent. The main causes, as examples and not a complete
    list, are the deadline, read again after before_send, or the relay's floor; a request that
    cannot be encoded or is too large for the relay's frame; on the HTTP transports, the journal's
    stop, which a run of one of _journal._PENDING_TOOLS (such as run_cubin_batch and
    profile_cubin) inside a journal_label that has a stop reads every 20 ms up to its reply
    (_await_tool), and which, after its first read, keeps the request back only while the
    transport has not yet written it (over the relay, the serve can instead refuse a written frame
    after the stamp, as with page_gpu_ended); and a write, connection or session that fails,
    including a request a kept session's server rejects because the session is gone, which, unless
    resend=False, is sent once more on a fresh session and runs before_send again. For
    KernelScope's GPU boot such a stamp stops the boots of that kernel, pool and KernelBox begun
    before it, in every worker of the serve, so the Run may start cold if a retry or a resend
    sends it again, and otherwise the next Run may. A stamp from a Run that named no pool stops
    every pool's boots of that kernel and KernelBox, and only a later Run that names no pool
    replaces it. A stamp from a Run on a GPU label can be replaced before a boot reads it by a
    later Run on another label that shares its stamp file, because the two labels differ only in
    characters other than letters, digits, ``-`` and ``_`` (``h100!`` and ``h100?``, say), and
    the later stamp then names the other pool. KernelScope's serve/run_preboot.py (its module
    docstring and stamping_send), kbox_client._hearing_run_send and studio/kernelscope/docs/COMPILE_LATENCY.md
    (twice), and _mcp_relay._relay_call_held point here rather than restate this.

    It runs once for each request the transport is about to write with its deadline not yet passed,
    so a request sent again, by this call's retry or by a kept session's resend, runs it again. Its
    time is never taken for a wait for the boundary (the down memo). What it raises is dropped, so
    it can neither stop nor fail the call. It runs on a kept session's event-loop thread while it
    holds that session's lock, on a one-shot call's event loop, or under the relay's call lock
    before the relay's write lock is taken, and each of them waits for it, so it must not block and
    must never make an MCP call. A Run's batch stamps its dispatch through it (KernelScope's
    kbox_client.call_throttled)."""
    url, token, t_start, torn, t, t_total = _prepare_call(
        tool, args, timeout_s, config, keep_open, deadline, mark_down)
    attempts = _retries() + 1 if resend else 1
    last: Optional[BaseException] = None
    # recorded before it goes, so a kill before its reply is recorded is reported, not lost
    send = _journal._journal_sending(tool, url) if tool in _journal._RUN_TOOLS else None
    # the transport runs it as each attempt is about to write its request (_before_sending)
    sending = {} if before_send is None else {"before_send": before_send}
    hooks: list = []              # when before_send ran in each attempt, (began, ended) (_HOOKS)
    hook_seen = _HOOKS.set(hooks)
    # When the call's wait for an answer began, for the down memo, with _teardown_s() then: the
    # call's start, and after a busy answer the next attempt's start, so a failure after one is
    # judged by its own attempts alone.
    since, since_torn = t_start, torn
    try:
        _observe_call(tool, url, token)
        for i in range(attempts):
            t = budget_clock.left(t)
            if deadline is not None:
                t = min(t, deadline - time.monotonic())
                if t <= 0:
                    raise KboxMcpError("mcp-timeout", f"MCP call {tool} ran out of its deadline "
                                       f"after {i} attempt(s) against {url}")
            waited_before = (_waited_s(since, since_torn)
                             - _hooked_s(hooks, since, time.monotonic()))
            failed: list = [None]                      # when this attempt's wait ended in a failure
            try:
                seen = _FAILED_AT.set(failed)
                try:
                    result = _dispatch_call(url, token, tool, args, t, keep_open,
                                            deadline, resend, sending)
                finally:
                    _FAILED_AT.reset(seen)
                # recorded before the budget check and anything that waits for the run, so no kill
                # from here on orphans it
                opened = _journal._journal_reply(tool, args, result, url, token, send)
                sid = _journal._pending_sid(tool, result)
                try:
                    budget_clock.left()
                except budget_clock.BudgetExpired:
                    # a run whose id the caller never gets is cancelled, or it runs for nobody
                    if opened is not None:
                        _journal._batch_cancel_quiet(url, token, opened)
                    raise
                forget_down(url, answered=True)        # it answered
                if sid is not None:
                    # OUTSIDE this loop's handlers: a failed poll must never
                    # re-send the GPU verb, which is running
                    break
                _check_run_outputs(tool, args, result)
                return result
            except (budget_clock.BudgetExpired, KboxMcpError):
                raise
            except Exception as e:                     # noqa: BLE001
                last = e
                _handle_call_error(e, url, token, tool, t, i, attempts, since, since_torn,
                                   waited_before, failed, hooks, mark_down, deadline)
                if _busy_wait_s(e) is not None:        # answered busy, waited, and sent again
                    since, since_torn = time.monotonic(), _teardown_s()
        else:
            raise KboxMcpError(  # pragma: no cover — loop always returns/raises
                "mcp-connect", f"cannot reach {url}: {last}")
    finally:
        try:
            _journal._journal_sent(send)
        finally:
            _HOOKS.reset(hook_seen)               # even when the journal's write fails
    result = _journal._follow_pending(url, token, tool, sid, deadline=t_start + t_total,
                                      total_s=t_total, keep_open=keep_open, first=result)
    _check_run_outputs(tool, args, result)
    return result


def dispatch_list_tools(url: str, token: str, timeout_s: float) -> list:
    if not session_reuse_enabled():
        return asyncio.run(_list_tools_async(url, token, timeout_s))
    for attempt in range(2):
        holder = get_session(url, token, timeout_s)
        try:
            return holder.list_tools_sync(timeout_s)
        except _SessionDied as sd:
            _drop_session(url, token, holder)
            if attempt == 1:
                raise sd.inner


def list_tools(*, timeout_s: Optional[float] = None,
               config: Optional[Tuple[str, str]] = None,
               keep_open: bool = True) -> list:
    """The resolved boundary's tool names in server order; no retry or down memo, since callers
    treat a failure as unknown."""
    refuse_cpu_only()
    url, token = config if config is not None else resolve_config()
    if url == _relay.RELAY_URL or _relay.relay_env():
        raise KboxMcpError("mcp-tool", "list_tools is not relayed: a relayed worker reaches only "
                           "the tools the page's KernelBox offers a page (kbox_client.RELAYED_TOOLS)")
    t = budget_clock.left(timeout_s if timeout_s is not None
                          else min(30.0, call_timeout_s()))
    if keep_open:
        return dispatch_list_tools(url, token, t)
    return asyncio.run(_list_tools_async(url, token, t))


def probe(*, config: Optional[Tuple[str, str]] = None,
          timeout_s: float = 45.0) -> dict:
    """Live ``server_status`` + ``gpu_catalog`` on ONE credential, uncached: ``{"ok": True,
    "server_status": ..., "gpu_catalog": ...}``, or the :class:`KboxMcpError` payload."""
    try:
        cfg = config if config is not None else resolve_config()
        status = call("server_status", {}, timeout_s=timeout_s, config=cfg)
        catalog = call("gpu_catalog", {}, timeout_s=timeout_s, config=cfg)
    except KboxMcpError as e:
        return e.to_payload()
    return {"ok": True, "server_status": status, "gpu_catalog": catalog}


@asynccontextmanager
async def installation_probe(url: str, token: str, *, timeout_s: float):
    """Yield a read-only call(tool, args) on one installation's explicit endpoint.

    The timeout covers initialization and every check together. Nothing is retried
    or kept open after verification, so the CPU server can scale back to zero.
    """
    async with asyncio.timeout(timeout_s):
        async with _initialized_session(url, token, timeout_s, read_timeout_s=timeout_s) as session:
            async def ask(tool: str, args: dict) -> dict:
                if tool not in ("server_status", "gpu_catalog", "status", "list_kernels"):
                    raise ValueError("Only read-only installation checks can use this session.")
                _observe_call(tool, url, token)
                result = await _call_tool(session, tool, args, structured_only=True)
                return _parse_result(result, tool)

            yield ask


# One-shot callers own result interpretation: no retries, cache, memo or parsing.

def _read_timeout_kw(read_timeout_s: Optional[float]) -> dict:
    """A timedelta on mcp 1.x, float seconds on 2.0 (where a timedelta raises inside
    anyio.fail_after)."""
    if read_timeout_s is None:
        return {}
    params = inspect.signature(_client_session_cls().call_tool).parameters
    if "read_timeout_seconds" not in params:
        return {}
    if "timedelta" in str(params["read_timeout_seconds"].annotation):
        from datetime import timedelta
        return {"read_timeout_seconds": timedelta(seconds=read_timeout_s)}
    return {"read_timeout_seconds": read_timeout_s}


@asynccontextmanager
async def _initialized_session(url: str, token: str,
                               http_timeout_s: Optional[float] = None, **streams):
    ClientSession = _client_session_cls()
    ended = None            # when the setup failed or the session's use ended: the exits are teardown
    try:
        # An exit stack rather than nested blocks, so that a failure entering the session is seen
        # before the streams' exit runs, not after it.
        async with AsyncExitStack() as stack:
            try:
                r, w = await stack.enter_async_context(
                    open_streams(url, auth_headers(token), timeout_s=http_timeout_s, **streams))
                session = await stack.enter_async_context(ClientSession(r, w))
                await session.initialize()
            except BaseException:
                ended = time.monotonic()
                _saw_failure(ended)
                raise
            try:
                yield session
            except BaseException:
                _saw_failure()
                raise
            finally:
                ended = time.monotonic()
    finally:
        if ended is not None:
            _count_teardown(time.monotonic() - ended)


#: The tools/call ``_meta`` key that asks KernelBox for a structured result alone, without the
#: indented text copy of it that the SDK adds (kernelbox.mcp.app.STRUCTURED_ONLY_META). The copy is
#: more than half of a run's reply, and over a tunnel a reply that size takes another round trip.
#: Only the calls whose result _parse_result reads ask for it, because _parse_result reads
#: structuredContent first. call_once hands its caller the SDK's result unread, and some callers
#: read its text, so call_once never asks.
STRUCTURED_ONLY_META = "kbox_structured_only"


async def _call_tool(session, tool: str, args: dict, read_timeout_seconds=None, *,
                     structured_only: bool = False):
    """``session.call_tool`` without the SDK's check of an answered call's result against the
    tool's output schema. To check it, the SDK lists the tools after the call whenever the tool is
    not in the session's cache (its first call, or a tool the listing left out), and a failure of
    that listing read as the call's own, so an answered GPU verb was sent again, up to six times
    after a 404. Callers parse the result themselves (_parse_result).
    ``structured_only`` asks for the result without its text copy (:data:`STRUCTURED_ONLY_META`);
    a server that does not know the key sends both, as before. Only mcp 1.x's request path asks:
    a 2.x result names its structured part ``structured_content``, which _decoded_payload does not
    read, so there the text copy is the only payload rsi_core sees."""
    kw = {} if read_timeout_seconds is None else {"read_timeout_seconds": read_timeout_seconds}
    meta = {STRUCTURED_ONLY_META: True} if structured_only else None
    send = getattr(session, "send_request", None)
    if send is not None:
        from mcp import types
        # mcp 1.x's request class; 2.x keeps the name for a union of the request types
        if isinstance(getattr(types, "ClientRequest", None), type):
            if meta and "structuredContent" not in (
                    getattr(types.CallToolResult, "model_fields", None) or {}):
                # the result alone is asked for only where _decoded_payload can read it
                meta = None
            return await _await_tool(send(
                types.ClientRequest(types.CallToolRequest(
                    params=types.CallToolRequestParams(
                        name=tool, arguments=args, **({"_meta": meta} if meta else {})))),
                types.CallToolResult,
                **({"request_read_timeout_seconds": read_timeout_seconds}
                   if read_timeout_seconds is not None else {})), tool)
    return await _await_tool(session.call_tool(tool, args, **kw), tool)


async def _await_tool(request, tool):
    """Stop a blocking run or result poll while allowing cancellation and submit replies.

    A submit can already have started a batch. Its reply must reach _journal_opened,
    which records the id and cancels it if the caller stopped during submission.
    """
    if (tool not in _journal._PENDING_TOOLS and tool != "batch_result") \
            or _journal._JOURNAL_LABEL.get()[1] is None:
        return await request
    task = asyncio.ensure_future(request)
    task.add_done_callback(_retrieved)
    try:
        while True:
            if _journal.journal_stopped():
                raise KboxMcpError("mcp-tool", _journal.STOPPED_WORDS)
            done, _ = await asyncio.wait({task}, timeout=0.02)
            if done:
                return task.result()
    finally:
        if not task.done():
            await _cancelled(task)


async def _session_once(url: str, token: str, fn,
                        http_timeout_s: Optional[float] = None, **streams):
    async with _initialized_session(url, token, http_timeout_s, **streams) as session:
        return await fn(session)


def _structured(res):
    try:
        payload = _decoded_payload(res)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def call_once(url: str, token: str, tool: str, args: dict, *,
              read_timeout_s: Optional[float] = None,
              http_timeout_s: Optional[float] = None,
              chosen_by: Optional[str] = None):
    """One tool call on a connection of its own; returns the CallToolResult unread, a pending run
    followed on the same session. ``chosen_by`` names how the caller chose ``url`` when the
    environment does not say; set, it counts as a choice."""
    refuse_offline()
    _check_request_size(url, tool, args)
    t0 = time.monotonic()
    if refuse_unchosen_billed(url, tool, lambda: _parse_result(call_once(
            url, token, _STATUS_TOOL, {}, read_timeout_s=read_timeout_s,
            http_timeout_s=http_timeout_s), _STATUS_TOOL), chosen_by):
        # one deadline for the check and the call, for each timeout the caller gave
        used = time.monotonic() - t0
        for name, given in (("read", read_timeout_s), ("HTTP", http_timeout_s)):
            if given is not None and float(given) - used <= 0:
                raise TimeoutError(f"{tool} was not sent: the boundary check before it used its "
                                   f"whole {float(given):.1f}s {name} timeout")
        read_timeout_s = None if read_timeout_s is None else float(read_timeout_s) - used
        http_timeout_s = None if http_timeout_s is None else float(http_timeout_s) - used
    rt = _read_timeout_kw(read_timeout_s)

    if tool in _journal._RUN_TOOLS:
        if _journal.journal_stopped():
            raise KboxMcpError("mcp-tool", _journal.STOPPED_WORDS)
        _journal._journal_path()

    async def _do(s):
        t0 = time.monotonic()
        res = await _call_tool(s, tool, args, **rt)
        got = None if getattr(res, "isError", False) else _structured(res)
        _journal._journal_reply(tool, args, got, url, token, send)
        sid = _journal._pending_sid(tool, got)
        if sid is None:
            return res
        return await _journal._follow_pending_once(
            s, tool, sid, read_timeout_s,
            None if read_timeout_s is None else t0 + float(read_timeout_s))
    send = _journal._journal_sending(tool, url) if tool in _journal._RUN_TOOLS else None

    async def _once():
        ending = _ENDING.set(tool == "session_end")    # the header on this call's requests
        try:
            return await _session_once(url, token, _do, http_timeout_s)
        finally:
            _ENDING.reset(ending)
    try:
        return asyncio.run(_once())
    finally:
        _journal._journal_sent(send)


def list_tools_once(url: str, token: str, *,
                    http_timeout_s: Optional[float] = None) -> list:
    """The server's tool names on a connection of its own."""
    refuse_offline()

    return asyncio.run(_session_once(url, token, _tool_names, http_timeout_s))


@contextmanager
def answered_by(reply):
    """Inside the block, answer each tool call that call() and call_once() would
    send with ``reply(url, tool, args)``, a dict, instead of a server. The boundary check's
    server_status goes through it too, so a test sees every request in order. A test outside core
    fakes a boundary with this, because the session lane it also stands in for is private
    (api-check's PRIVATE rule). It swaps module globals, as monkeypatch would, so it is for tests
    only. A call's ``before_send`` runs where a transport would write the request, right before
    ``reply``, as dispatch's docstring promises of a stand-in, and under
    the attempt's deadline as a transport's: a hook that outlasts it ends the call as a timeout
    with no reply."""
    import types
    global dispatch, _session_once
    saved = dispatch, _session_once

    def fake_dispatch(url, token, tool, args, timeout_s, before_send=None, **_how):
        if before_send is not None:
            until = time.monotonic() + timeout_s           # the attempt's deadline
            _before_sending(before_send, lambda: time.monotonic() >= until)
        return reply(url, tool, args)

    class _Session:
        def __init__(self, url):
            self.url = url

        async def call_tool(self, tool, args, **_kw):
            got = reply(self.url, tool, args)
            return types.SimpleNamespace(isError=False, structuredContent=got,
                                         content=[types.SimpleNamespace(text=json.dumps(got))])

    async def session_once(url, token, fn, http_timeout_s=None, **_streams):
        return await fn(_Session(url))
    dispatch, _session_once = fake_dispatch, session_once
    try:
        yield
    finally:
        dispatch, _session_once = saved
