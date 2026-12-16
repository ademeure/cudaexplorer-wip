"""Build one ServerState and register the tools, refusing undeclared top-level
arguments; ``serve`` owns transport, authentication and durable stores."""
import asyncio
import contextlib
import difflib
import functools
import importlib
import inspect
import logging
import os
import stat
import sys
import time
from pathlib import Path

from rsi_core import calllog
from rsi_core import exact_ints
from rsi_core import private_tmp

from kernelbox import served_catalog
from kernelbox.mcp import auth
from kernelbox.mcp import cpu_pool
from kernelbox.mcp import ephemeral_stores
from kernelbox.mcp import gpu_queue
from kernelbox.mcp import limits
from kernelbox.mcp import persist
from kernelbox.mcp import profile_items
from kernelbox.mcp import slot
from kernelbox.mcp import state
from kernelbox.mcp import validate
from kernelbox.mcp.settings import Settings, trusted_posture_refusal
from kernelbox.mcp.tools import registry
from kernelbox.mcp.tools import artifacts as artifact_tools
from kernelbox.mcp.tools import blobs as blob_tools

# How long an idle client connection stays open. rsi_core.mcp keeps its pooled connection with no
# expiry and pings an idle session every KBOX_MCP_KEEPALIVE_S (30 s, at most 300 s), but uvicorn's
# default closes an idle connection after 5 s, so a call could go out on a connection the server
# was closing and fail with "Server disconnected without sending a response" (a REFUSED_RUN
# through an ssh tunnel). Above the client's longest ping interval, the server never closes a
# pinged connection first; a client that turns pings off (KBOX_MCP_KEEPALIVE_S=0) can still meet
# a close after 330 s idle.
KEEP_ALIVE_S = 330


log = logging.getLogger("kbox.mcp")


def _missing_mcp(exc):
    if exc.name and exc.name.split(".")[0] == "mcp":
        msg = (
            "[kbox_mcp] requires the optional 'mcp' dependency. "
            "Install it with 'uv sync' or 'pip install \"kernelbox[mcp]\"'.")
        if __name__ == "__main__":
            print(msg, file=sys.stderr, flush=True)
            raise SystemExit(1) from exc
        raise ImportError(msg) from exc
    raise exc


try:
    from mcp.server.fastmcp import FastMCP          # mcp 1.x
except ModuleNotFoundError as _exc_1x:
    # mcp 2.0 renamed the server class with the same surface. Every pyproject caps mcp below 2,
    # so this branch runs only in a venv that installed 2.x by hand.
    try:
        from mcp.server.mcpserver import MCPServer as FastMCP   # mcp >= 2.0
    except ModuleNotFoundError:
        _missing_mcp(_exc_1x)
from mcp.types import ToolAnnotations


_INSTRUCTIONS = (
    "KernelBox runs CUDA kernels on GPUs. Start with kbox_help() (every topic) "
    "and kbox_help('overview') (the tool tour); server_status gives your tier, "
    "capabilities and limits, gpu_catalog the selectable GPUs, gpu_queue who "
    "holds the GPU now. To run a cubin: run_cubin / run_cubin_batch "
    "(kbox_help('run_cubin') "
    "is the item schema, kbox_help('plan') the launch plan grammar), or "
    "submit_cubin_batch -> batch_status -> batch_result to fire and poll. "
    "Refusals are Python exceptions whose text names the fix; kbox_help('errors') "
    "lists the stable ones and kbox_help('traps') the known footguns. "
    "Writing or editing SASS by hand: read kbox_help('sass') first. "
    "priority='background' queues your GPU work behind interactive users."
)


def _refuse_unknown_tool_args(name: str, arguments: object,
                              known: frozenset[str]) -> None:
    """Refuse undeclared top-level arguments: no private keyword is injectable."""
    if not isinstance(arguments, dict):
        return
    unknown = sorted(k for k in arguments if k not in known)
    if not unknown:
        return
    hints = []
    item_keys = (profile_items._PROFILE_ITEM_KEYS if name == "profile_cubin_batch"
                 else validate._RUN_CUBIN_ITEM_KEYS)
    for k in unknown:
        near = difflib.get_close_matches(k, known, n=1)
        if near:
            hints.append(f"{k!r} -> {near[0]!r}?")
        elif k in item_keys and "items" in known:
            hints.append(f"{k!r} is an item key: put it inside each item")
    raise ValueError(
        f"{name}: unknown argument(s) {unknown}"
        + (f" ({'; '.join(hints)})" if hints else "")
        + f"; {name} takes {sorted(known)}")


#: The tools/call ``_meta`` key with which a client asks for a structured result alone
#: (rsi_core.mcp.STRUCTURED_ONLY_META). The SDK otherwise sends the result twice, once as
#: structuredContent and once as an indented JSON text copy, and the copy is more than half of a
#: run's reply: 106 KB of 181 KB for a five-input-set run, which over an ssh tunnel to a GPU box took
#: two more round trips after an idle second. Only a client that reads structuredContent asks.
STRUCTURED_ONLY_META = "kbox_structured_only"


def _without_text_copy(result):
    """A tool's successful (content, structured) answer with the text copy left out. Anything else
    (a text-only tool, an error) is sent as it was."""
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return [], result[1]
    return result


class _Stopped(Exception):
    """Marks the ToolError of a call its client's disconnect or gpu_queue_cancel stopped."""


def _outcome(op: str, call: dict) -> tuple:
    """The call log's ``(outcome, code)`` for a finished call, named by its refusal code or its
    exception's type and never its words. KernelBox refuses by raising, and the SDK wraps a tool's
    own exception in a ToolError, so the cause decides: an unknown tool and KernelBox's refusals
    are refused, a stopped or cancelled call is ``cancelled``, anything else an error. A returned
    ``ok: false`` or ``cancelled: false`` (a run whose outputs mismatched, a cancel of no row) is
    a finished negative answer."""
    raised = call.get("raised")
    if raised is None:
        answer = call.get("answer")
        if not isinstance(answer, dict):
            return "ok", None
        if answer.get("pending") is True:
            return "pending", None
        if answer.get("ok") is False or answer.get("cancelled") is False:
            return "failed", answer.get("code")
        return "ok", None
    cause = raised.__cause__ if isinstance(raised.__cause__, BaseException) else raised
    if isinstance(cause, _Stopped) or not isinstance(cause, Exception):
        return "refused", "cancelled"
    from kernelbox.mcp.limits import RateLimitExceeded
    code = getattr(cause, "code", None)
    if op == "unknown" or isinstance(cause, (ValueError, PermissionError, RateLimitExceeded,
                                             gpu_queue.GPURefusal, ephemeral_stores.StoreRefusal,
                                             slot.Busy)):
        return "refused", code if isinstance(code, str) else type(cause).__name__
    return "error", type(cause).__name__


class _StrictArgsMCP(FastMCP):
    """Accepts only the tool's advertised inputSchema properties."""

    _tool_args: dict[str, frozenset[str]] | None = None

    async def _declared_args(self, name: str) -> frozenset[str] | None:
        if self._tool_args is None or name not in self._tool_args:
            self._tool_args = {
                t.name: frozenset((t.inputSchema or {}).get("properties") or ())
                for t in await super().list_tools()}
        return self._tool_args.get(name)

    async def list_tools(self):
        """The tools a client sees. An optional tool that cannot work here is left out, and it
        stays callable (registry.unlisted)."""
        hidden = registry.unlisted(getattr(self, "kbox_state", None))
        return [t for t in await super().list_tools() if t.name not in hidden]

    async def call_tool(self, name, arguments, *args, **kwargs):
        known = await self._declared_args(name)
        with self._logged(name if known is not None else "unknown") as call:
            result = await self._call_tool(name, arguments, known, *args, **kwargs)
            call["answer"] = result[1] if isinstance(result, tuple) and len(result) == 2 else result
            return result

    @contextlib.contextmanager
    def _logged(self, op: str, transport: str = ""):
        """Write one payload-free call-log line (rsi_core.calllog) for the call in the body, on a
        local server with a log. The body sets ``call["answer"]`` to the tool's answer, and a
        made-up tool name is logged as ``unknown``, so a client's string never lands in the log."""
        st, t0, call = getattr(self, "kbox_state", None), time.monotonic(), {}
        try:
            yield call
        except BaseException as e:
            call["raised"] = e
            raise
        finally:
            log_dir = getattr(st, "calllog_dir", None)
            if log_dir:
                try:
                    client = self.get_context().session.client_params.clientInfo.name
                except (AttributeError, LookupError, ValueError):
                    client = None
                calllog.record(log_dir, op, transport or st.settings.transport, 0, None, t0=t0,
                               actor=auth.agent_id_var.get(), client=calllog.token(client), outcome=_outcome(op, call))

    async def _call_tool(self, name, arguments, known, *args, **kwargs):
        # a request sent only to end its session owns no row, so it may only end it
        if auth.session_end_only() and name != "session_end":
            raise ValueError(
                "busy: too many sessions are live on this token, so this request may only end "
                "its session (session_end); retry in a minute")
        if known is not None:        # an unknown tool: the SDK refuses it
            _refuse_unknown_tool_args(name, arguments, known)
        import anyio
        try:
            request = self.get_context().request_context.request
        except ValueError:
            request = None
        owner = request.scope.get("kbox.disconnect") if request is not None else None
        # Swallow only this request's stop inside the tool. An escaping CancelledError
        # would cancel the SDK's shared session task group and its sibling requests. The stop
        # is a disconnect (HTTP: the owner) or gpu_queue_cancel's (every transport).
        live, why = [True], []
        with anyio.CancelScope() as cancellation:
            if owner is not None:
                owner["cancel"] = cancellation

            def stop(words: str) -> bool:
                # gpu_queue_cancel, on this loop: this request ends with ``words``
                if not live[0]:
                    return False
                why.append(words)
                cancellation.cancel()
                return True
            stop_token = gpu_queue._gpu_stop_var.set(stop)
            try:
                if owner is not None and owner["gone"]:
                    cancellation.cancel()
                result = await super().call_tool(name, arguments, *args, **kwargs)
                return _without_text_copy(result) if self._structured_only() else result
            finally:
                live[0] = False
                if owner is not None:
                    owner["cancel"] = None
                gpu_queue._gpu_stop_var.reset(stop_token)
        from mcp.server.fastmcp.exceptions import ToolError
        raise ToolError(why[0] if why
                        else 'The request was cancelled when its client disconnected.'
                        ) from _Stopped()

    def _structured_only(self) -> bool:
        """Whether this tools/call asked for its structured result alone (STRUCTURED_ONLY_META)."""
        try:
            meta = self.get_context().request_context.meta
        except (AttributeError, LookupError, ValueError):
            return False
        if isinstance(meta, dict):
            return meta.get(STRUCTURED_ONLY_META) is True
        extra = getattr(meta, "model_extra", None) or {}
        return extra.get(STRUCTURED_ONLY_META) is True

    async def call_tool_value(self, name: str, arguments: dict):
        """``call_tool`` for an in-process caller (the page link): the same argument checks and
        validation, then the tool's own return value rather than MCP content blocks. A tool's
        exception comes back as the SDK's ToolError, with the tool's own as its cause."""
        known = await self._declared_args(name)
        with self._logged(name if known is not None else "unknown", transport="page") as call:
            if known is None:
                raise ValueError(f"unknown tool {name!r}")
            _refuse_unknown_tool_args(name, arguments, known)
            call["answer"] = await self._tool_manager.call_tool(name, arguments,
                                                                context=self.get_context(),
                                                                convert_result=False)
            return call["answer"]


def _bind(fn, st):
    """``fn`` with ``st`` bound and gone from its signature (Settings defaults
    filled in). Replies pass exact_reply: a JavaScript client rounds an
    integer past 2**53 - 1. A tool this request may not call here (a storeless server's, a
    person token's: ephemeral_stores.refuse_tool) is refused before it runs."""
    name = fn.__kbox_tool__["name"]
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    lead = (st,) if params and params[0].name == "st" else ()
    if lead:
        defaults = getattr(fn, "__kbox_defaults__", {})
        params = [p.replace(default=getattr(st.settings, defaults[p.name]))
                  if p.name in defaults else p for p in params][1:]
    prepare = getattr(fn, "__kbox_prepare__", None)
    # A call of a tool that takes a gpu_type may name one, place a buffer or seed one page_side.
    # validate then reads the local GPU's facts on the event loop, where the driver is never
    # probed, so such a call probes it first, off the loop, and for no longer than the call's own
    # time limit when the tool names one (registry.tool's probe_wait_arg). A tool that reads those
    # facts as it runs says when (registry.tool's probe_when), and its call waits for the probe on
    # the loop first, so that its read there gets the probe's answer, not an older one.
    takes_gpu_type = "gpu_type" in sig.parameters
    probe_wait_arg = getattr(fn, "__kbox_probe_wait_arg__", None)
    probe_when = getattr(fn, "__kbox_probe_when__", None)

    async def before(arguments):
        registry.mark_call_start()      # the tool's own time limit counts from here
        ephemeral_stores.refuse_tool(st, name)
        if takes_gpu_type and validate.reads_local_gpu_facts(arguments):
            await served_catalog.probe_device_off_loop(most=_seconds(arguments.get(probe_wait_arg)))
        elif probe_when is not None and probe_when(arguments):
            # the tool answers for a driver that does not answer, as it did before this wait
            with contextlib.suppress(RuntimeError):
                await served_catalog.probe_device_off_loop()
        if prepare is not None:
            await prepare(st)

    async def _exact_reply_async(value):
        pool = getattr(st, "cpu_pool", None)
        if pool is not None and not getattr(pool, "_closed", False) and isinstance(value, dict):
            results = value.get("results") or value.get("items")
            if (isinstance(results, list) and len(results) >= 3) or \
                    cpu_pool.approx_payload_bytes(value) >= cpu_pool.INLINE_THRESHOLD_BYTES:
                try:
                    return await pool.run(exact_ints.exact_reply, value)
                except cpu_pool.CpuPoolBusy:
                    pass
        return exact_ints.exact_reply(value)

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def bound(*args, **kwargs):
            await before(kwargs)
            return await _exact_reply_async(await fn(*lead, *args, **kwargs))
    elif getattr(fn, "__kbox_off_loop__", False):
        @functools.wraps(fn)
        async def bound(*args, **kwargs):
            await before(kwargs)
            return await _exact_reply_async(await asyncio.to_thread(fn, *lead, *args, **kwargs))
    elif prepare is not None or takes_gpu_type or probe_when is not None:
        @functools.wraps(fn)
        async def bound(*args, **kwargs):
            await before(kwargs)
            return await _exact_reply_async(fn(*lead, *args, **kwargs))
    else:
        @functools.wraps(fn)
        def bound(*args, **kwargs):
            ephemeral_stores.refuse_tool(st, name)
            return exact_ints.exact_reply(fn(*lead, *args, **kwargs))
    bound.__signature__ = sig.replace(parameters=params)
    return bound


def _seconds(value) -> "float | None":
    """A positive number of seconds that a call names, else None."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


def _tool_functions() -> list:
    return registry.tool_functions()


def _tool_descriptions() -> dict[str, str]:
    return {fn.__kbox_tool__["name"]: registry.description(fn)
            for fn in _tool_functions()}


def _accepts_body_limit() -> bool:
    try:
        params = inspect.signature(FastMCP.__init__).parameters
    except (TypeError, ValueError):
        return False
    return "max_request_body_size" in params


#: Modules that calls import on the event loop the first time they need them: NVRTC's, which a run
#: item's validation (check_wire_math) and a disassemble's math flags import (0.47 s cold on the build box),
#: the math records those read (rsi_core.mathmode), and the compiled view that a disassemble and
#: every run item's validation read (kernelbox._compiled_view). create_app imports them, so that
#: no call pays for their first import there: every server builds its app before it serves, the
#: local one (serve) and the Modal router (modal._build_fastmcp_app) alike.
_LOOP_MODULES = ("kernelbox.nvrtc", "rsi_core.mathmode", "kernelbox._compiled_view")


def _import_loop_modules() -> None:
    """Import _LOOP_MODULES. One that fails to import is logged, and the calls that need it fail
    as they did before, each with its own import's error: a server always starts. None of them
    needs CUDA to import (NVRTC's bindings load with the first compile)."""
    for name in _LOOP_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:                        # noqa: BLE001 - the calls that need it raise it
            log.warning("could not import %s with the app, so the first call that needs it will "
                        "import it on the event loop: %s: %s", name, type(exc).__name__, exc)


def create_app(settings: Settings | None = None,
               st: "state.ServerState | None" = None) -> _StrictArgsMCP:
    """The app over one ServerState (built unopened from ``settings`` if not
    given). The body cap is raised: mcp's 4 MiB 413 never reaches its client."""
    if st is None:
        st = state.ServerState(settings)
    _import_loop_modules()
    kw = {}
    if _accepts_body_limit():
        kw["max_request_body_size"] = st.settings.max_request_body_bytes
    else:
        # An older mcp: serve with its 4 MiB limit rather than crash-loop.
        try:
            from importlib.metadata import version as _version
            ver = _version("mcp")
        except Exception:                               # noqa: BLE001
            ver = "?"
        log.warning("mcp %s has no max_request_body_size: request bodies "
                    "above its 4 MiB default are refused", ver)
    app = _StrictArgsMCP(name="KernelBox", instructions=_INSTRUCTIONS, **kw)
    for fn in _tool_functions():
        name = fn.__kbox_tool__["name"]
        app.add_tool(_bind(fn, st), description=registry.gpu_note(name) + registry.description(fn),
                     annotations=ToolAnnotations(**registry.annotations(name)), **fn.__kbox_tool__)
    _trim_schemas(app)
    app.kbox_state = st
    return app


def _trim_schemas(app) -> None:
    """Remove what pydantic adds to each advertised input schema and an agent does not need:
    the titles it derives from the names ("Kernel Source" for kernel_source) and "default":
    null on optional arguments. Every agent reads tools/list. Calls are validated against the
    functions, and each type is unchanged, so nothing else changes."""
    def strip(node):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items()
                    if not (k == "title" and isinstance(v, str)) and not (k == "default" and v is None)}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node
    for info in getattr(getattr(app, "_tool_manager", None), "_tools", {}).values():
        if isinstance(getattr(info, "parameters", None), dict):
            info.parameters = strip(info.parameters)


def _exceeds_decimal_cap(text: str, cap: int) -> bool | None:
    """Return None when ``text`` is not ASCII digits, else whether it exceeds ``cap``."""
    if not (text and text.isascii() and text.isdigit()):
        return None
    stripped = text.lstrip("0") or "0"
    cap_s = str(max(0, int(cap)))
    return len(stripped) > len(cap_s) or (len(stripped) == len(cap_s) and stripped > cap_s)


class _BodyTooLarge(Exception):
    """Internal signal raised when a streaming HTTP request body exceeds max_bytes."""


class _BodyLimitMiddleware:
    """Enforce max_request_body_bytes on both declared Content-Length and streaming bodies, and hold
    every body's bytes against ``bodies`` (limits.BodyBytes), the bytes all requests together may
    hold: past it the request is refused busy (503, Retry-After)."""

    def __init__(self, app, max_bytes: int, bodies: "limits.BodyBytes | None" = None):
        self.app = app
        self.max_bytes = int(max_bytes)
        self.bodies = limits.BodyBytes(0) if bodies is None else bodies

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return
        for raw_k, raw_v in scope.get("headers") or ():
            if bytes(raw_k).lower() == b"content-length":
                text = bytes(raw_v).decode("latin-1").strip()
                over = _exceeds_decimal_cap(text, self.max_bytes)
                if over is None:
                    await self._send_json(scope, receive, send, 400,
                                          {"error": "Invalid Content-Length header"})
                    return
                if over:
                    await self._send_413(scope, receive, send)
                    return
        total = 0
        refused = None          # the answer to a refused body: _send_413 or _send_busy
        response_started = False

        async def limited_receive():
            nonlocal total, refused
            msg = await receive()
            if msg.get("type") == "http.request":
                total += len(msg.get("body", b""))
                if total > self.max_bytes:
                    refused = self._send_413
                    raise _BodyTooLarge()
            return msg

        def busy():
            nonlocal refused
            refused = self._send_busy
            return _BodyTooLarge()

        # The request's own cap is checked first, so a body too large for any request gets 413,
        # never a busy refusal that asks for a retry.
        held_receive, give_back = self.bodies.hold(limited_receive, busy)

        async def tracked_send(msg):
            nonlocal response_started
            # Suppress downstream 500 error responses emitted for our own _BodyTooLarge signal.
            if refused is not None and not response_started:
                return
            if msg.get("type") == "http.response.start":
                response_started = True
            await send(msg)

        try:
            await self.app(scope, held_receive, tracked_send)
        except Exception:
            if refused is not None and not response_started:
                await refused(scope, receive, send)
                return
            raise
        finally:
            give_back()
        if refused is not None and not response_started:
            await refused(scope, receive, send)

    async def _send_json(self, scope, receive, send, status_code: int, body: dict, headers=None):
        from starlette.responses import JSONResponse
        resp = JSONResponse(body, status_code=status_code, headers=headers)
        await resp(scope, receive, send)

    async def _send_413(self, scope, receive, send):
        await self._send_json(
            scope, receive, send, 413,
            {"error": "Request body too large", "max_bytes": self.max_bytes})

    async def _send_busy(self, scope, receive, send):
        wait = limits.BODY_BUSY_RETRY_S
        await self._send_json(
            scope, receive, send, 503,
            # the code and hint are a KernelBox refusal's, which rsi_core.mcp quotes in its error
            {"error": "Server busy: it holds as many request bodies as it takes at once",
             "code": "busy", "hint": f"Nothing ran; send the request again in {wait} s.",
             "retry_after_s": wait},
            # X-Kbox-Busy tells rsi_core.mcp this is KernelBox's own answer, so nothing ran and any
            # call may be sent again; a proxy's 503 with Retry-After may come after the call ran
            headers={"Retry-After": str(wait), "X-Kbox-Busy": "1"})


def _private_store_root(path) -> None:
    """Make a store folder this user's alone (0700), or raise private_tmp.PrivateDirRefused. A
    folder of ours with a loose mode (a umask's) is set back to 0700, unless another user could
    already have written into it. Returned outputs, staged inputs and artifacts live here, and a
    0755 folder lets every user of the host list and read them."""
    path = os.path.abspath(os.path.expanduser(str(path)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        st = os.lstat(path)
        if (stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid()
                and stat.S_IMODE(st.st_mode) & 0o077):
            private_tmp.refuse_if_others_wrote(path)
            os.chmod(path, 0o700)
            log.info("store folder %s was mode %04o: set to 0700", path, stat.S_IMODE(st.st_mode))
    private_tmp.check_private(path)


def _private_stores(s, artifact_store) -> None:
    """The task store and the artifact store made private before any store opens them."""
    for path in dict.fromkeys(p for p in (s.task_store, artifact_store) if p):
        try:
            _private_store_root(path)
        except private_tmp.PrivateDirRefused as exc:
            raise SystemExit(f"kbox mcp: refusing the store folder {exc.path} ({exc.reason}): "
                             f"{exc.detail}; name a folder only this user can reach") from None


def _ncu_report_dir(s) -> str:
    from kernelbox.ncu_capture import REPORT_VOLUME_ROOT, REPORT_VOLUME_SUBDIR
    root = getattr(s, "one_off_file_root", None)
    if (s.ncu_report_dir != f"{REPORT_VOLUME_ROOT}/{REPORT_VOLUME_SUBDIR}"
            or "ncu_report_dir" in getattr(s, "env_set", ())
            or not root or not Path(root).is_absolute()):
        return s.ncu_report_dir
    return str(Path(root) / REPORT_VOLUME_SUBDIR)


def _start_tokens(s) -> dict:
    """The server's tokens, or a refusal to start. Without a token every caller that reaches a
    network port, another user of this host included, would be the one agent "anonymous", which
    may read and cancel every other caller's jobs. A stdio server's one caller is the process that
    started it, so it may start without one (a token it is given is still loaded, and a bad one
    still stops it), and a page-only server serves no MCP, so it loads none."""
    if s.page_only:
        return {}
    # On a stores-off server a misspelt tier is the lowest one, person, never standard.
    tokens = auth._load_tokens(s.token, s.tokens_file,
                               unknown_tier=auth.PERSON_TIER if s.storeless else "standard")
    if s.transport != "stdio" and not tokens:
        raise SystemExit(
            f"kbox mcp: --transport {s.transport} needs a token: without one every caller that "
            "reaches the port, another user of this host included, is the same agent and may read "
            "and cancel the others' jobs. Give it --tokens-file FILE (a JSON file with permissions 0600) or "
            "KBOX_MCP_TOKENS_JSON. Run kbox mcp --generate-token to generate a token. "
            "Alternatively, start it with --mode-c, which makes and keeps a token but sends GPU work to Modal, "
            "billed, unless you also name --gpu-backend local, or use --transport stdio")
    return tokens


def serve(s) -> None:
    from kernelbox.backends import configure as configure_backends
    s.check_gpu_function_timeout()        # Modal only
    why = trusted_posture_refusal(s)
    if why:
        raise SystemExit(f"kbox mcp: {why}")
    tokens = _start_tokens(s)             # before any backend, store or thread starts
    configure_backends(gpu=s.gpu_backend, modal_gpu_type=s.modal_gpu,
                       modal_timeout=s.modal_client_timeout_s)
    log.info("Backends: gpu=%s", s.gpu_backend)
    st = state.ServerState(s)
    # beside the server's other local state, at most 8 MB; a Modal router writes none
    from kernelbox.mcp import page_link
    st.calllog_dir = str(page_link.local_root(s) / ".calllog")
    if st.allowed_paths is not None:
        log.info("File access restricted to: %s", [str(p) for p in st.allowed_paths])

    artifact_store = s.artifact_store
    if artifact_store is None and s.task_store:
        artifact_store = str(Path(s.task_store) / "artifacts")
    _private_stores(s, artifact_store)
    if artifact_store:
        artifact_tools.init_artifact_store(st, artifact_store)
        log.info("MCP artifact store: %s", artifact_store)
    if s.task_store:
        # A local worker sees it only with KBOX_ONE_OFF_FILE_ROOT at the task store.
        blob_tools.init_staging_store(st, str(Path(s.task_store) / "staging"))
        log.info("MCP staging store: %s/staging", s.task_store)
    try:
        from kernelbox.harness_ext_cache import store_from_settings
        st.ext_cache_store = store_from_settings(s, s.task_store)
    except OSError as exc:
        log.warning("run_harness build cache off: %s", exc)
    if st.ext_cache_store is not None:
        log.info("run_harness build cache: %s", st.ext_cache_store.root)
    st.ncu_report_dir = _ncu_report_dir(s)

    persistence_kwargs = persist._local_persistence_handles(s.persistence_store)
    if s.persistence_store:
        log.info("MCP local persistence store: %s",
                 Path(s.persistence_store).expanduser())
    st.open(**persistence_kwargs)

    # The local GPU's one-time costs at boot, not on the first request.
    from kernelbox.backends import kick_local_prewarm
    if kick_local_prewarm(log=log) is not None:
        log.info("local GPU prewarm started (KBOX_LOCAL_PREWARM=0 disables)")
    # server_status's slow first-call work (the SASS tools with sass_sched's bundle, NumPy) on a
    # thread of its own: the port opens meanwhile, and a status that comes first waits for it off
    # the event loop
    from kernelbox.mcp.tools import meta
    meta.start_status_warmup(st)

    from kernelbox.mcp import page_link
    why = page_link.check(s) or page_link.check_runtime(s)
    if why is None and s.page_origins and s.transport != "streamable-http":
        why = "the page link needs --transport streamable-http"
    if why:
        raise SystemExit(f"kbox mcp: {why}")
    if s.gpu_usd_per_day is not None:
        from kernelbox.mcp import spend
        # The day's spend outlasts a restart, beside the server's other local state.
        spend_dir = page_link.local_root(s) / "gpu-spend"
        spend.attach(st, page_link.FileStore(spend_dir), st.persister,
                     router_id=f"local-{s.port}")
        log.info("GPU spend cap: %g USD a day, counted in %s", s.gpu_usd_per_day, spend_dir)
    if s.page_only:
        # No MCP at all, so no tokens: the page routes alone, whose tools run in this process.
        import uvicorn
        link_store, keys_store = page_link.local_stores(s)
        asgi = page_link.serve_routes(st, create_app(s, st), None, link_store=link_store,
                                      keys_store=keys_store)
        log.info("Page only: serving /page/v1/ on %s:%d for %s (a code: python -m "
                 "kernelbox.mcp.page_link code)", s.host, s.port, sorted(s.page_origins))
        uvicorn.run(asgi, host=s.host, port=s.port, access_log=False, log_config=None,
                    timeout_keep_alive=KEEP_ALIVE_S)
        return
    if s.storeless:
        log.info("Storeless: no task, artifact or persistence store, no staging and no CompileIQ; "
                 "NCU reports and power series stay in their replies")
    app = create_app(s, st)

    if s.transport == "stdio":
        if tokens:
            log.warning("Token auth ignored with stdio transport")
        app.run(transport="stdio")
        return
    import uvicorn

    if s.transport == "sse":
        asgi = app.sse_app()
    else:
        if s.stateless_json:
            app.settings.stateless_http = True
            app.settings.json_response = True
        asgi = app.streamable_http_app()
        asgi = auth._CancelOnDisconnectApp(asgi)
    # a network server has tokens: _start_tokens refused one without
    asgi = auth.make_auth_app(
        st, asgi, tokens,
        stateful=not (s.transport == "streamable-http" and s.stateless_json),
        allow_query_token=False)
    log.info("Auth enabled: %d token(s) configured", len(tokens))
    if s.transport == "streamable-http" and s.stateless_json:
        asgi = auth._RejectStreamGetApp(asgi)
        log.info("Transport parity: stateless JSON-RPC enabled")
    asgi = _BodyLimitMiddleware(asgi, s.max_request_body_bytes, st.body_bytes)
    if s.page_origins:
        # In front of the bearer auth: a page signs each request with its linked key instead.
        link_store, keys_store = page_link.local_stores(s)
        asgi = page_link.serve_routes(st, app, asgi, link_store=link_store, keys_store=keys_store)
        log.info("Page link: /page/v1/ for %s", sorted(s.page_origins))

    log.info("Starting KernelBox MCP (%s) on %s:%d", s.transport, s.host, s.port)
    log.info("Config: rpm=%d burst=%d storage_rpm=%d storage_burst=%d "
             "gpu_concurrency=%d max_queue=%d gpu_per_agent_cap=%d timeout=%.0fs",
             s.rpm, s.burst, s.storage_rpm, s.storage_burst, s.effective_gpu_concurrency,
             s.max_queue, s.gpu_per_agent_cap, s.timeout)
    # No access log: its request line would print a ?token=<bearer> query.
    # log_config=None: uvicorn's lines print once, through the root handler.
    uvicorn.run(asgi, host=s.host, port=s.port, access_log=False,
                log_config=None, timeout_keep_alive=KEEP_ALIVE_S)
