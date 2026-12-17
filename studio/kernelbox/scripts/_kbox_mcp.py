#!/usr/bin/env python
"""Shared MCP-client plumbing for the kbox operator scripts: the server URL, token, Bearer auth,
the streamable-HTTP handshake and payload extraction, with the progress- and timeout-instrumented
``_MCPClient`` used by ``kbox_status.py`` and ``kbox_mcp_artifact.py``.

    from _kbox_mcp import DEFAULT_MCP_URL, _MCPClient, _mcp_token_from_env
    async with _MCPClient(DEFAULT_MCP_URL, _mcp_token_from_env()) as c:
        raw, _t = await c.call_tool("server_status", {}, label="status")
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from _repo_paths import KERNELBOX_ROOT

# Always empty, kept for importers: no host lives in this repo, and :func:`require_mcp_url`
# resolves per call so KBOX_MCP_OFFLINE holds for every source.
DEFAULT_MCP_URL = ""
DEFAULT_TOKEN_FILE = KERNELBOX_ROOT / ".kbox_mcp_token"


def require_mcp_url(url: str = "") -> str:
    """The URL to connect to: the typed flag, else KBOX_MCP_URL, else the standard config's
    (``rsi_core.mcp.endpoint_url``); SystemExit naming the overrides otherwise.
    KBOX_MCP_OFFLINE=1 refuses all but a typed flag; never a live fallback (root rule 2)."""
    url = (url or "").strip()
    if url:
        return url
    import sys
    from _repo_paths import MONOREPO_ROOT
    core = str(MONOREPO_ROOT / "core")
    if core not in sys.path:
        sys.path.append(core)
    try:
        from rsi_core import mcp as _mcp
        off = _mcp.offline_reason()  # false/no/off are off
    except Exception:  # noqa: BLE001 - a missing rsi_core: fall back to the plain flag
        _mcp, off = None, ("KBOX_MCP_OFFLINE" if os.environ.get("KBOX_MCP_OFFLINE", "").strip()
                           not in ("", "0", "false", "no", "off") else None)
    if off is not None:
        raise SystemExit("KBOX_MCP_OFFLINE is set: no KernelBox MCP endpoint is used; pass --mcp-url "
                         "to name one on purpose")
    url = os.environ.get("KBOX_MCP_URL", "").strip()
    if not url and _mcp is not None:
        try:
            url = (_mcp.endpoint_url() or "").strip()
        except Exception:  # noqa: BLE001 - a bad config is "not configured"
            url = ""
        from urllib.parse import urlsplit
        parts = urlsplit(url)
        if parts.username or parts.password or parts.query or parts.fragment:
            raise SystemExit("the configured KernelBox MCP URL carries credentials (userinfo or a "
                             "query); put the token in the token file, not in the URL")
    if not url:
        raise SystemExit("no KernelBox MCP URL: pass --mcp-url, set KBOX_MCP_URL, select a boundary "
                         "(KBOX_MCP_BOUNDARY, boundaries.json) or put a url in the config directory "
                         "(KBOX_MCP_CONFIG_DIR); KBOX_MCP_OFFLINE=1 forces it absent")
    return url


def _mcp_token_from_env() -> str:
    token = os.environ.get("KBOX_MCP_TOKEN", "").strip()
    if token:
        return token
    tokens = os.environ.get("KBOX_MCP_TOKENS", "").strip()
    if tokens:
        first = tokens.split(",", 1)[0].strip()
        return first.split(":", 1)[0].strip()
    tokens_json = os.environ.get("KBOX_MCP_TOKENS_JSON", "").strip()
    if tokens_json:
        try:
            parsed = json.loads(tokens_json)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"KBOX_MCP_TOKENS_JSON is not valid JSON: {exc}") from exc
        agents = parsed.get("agents") if isinstance(parsed, dict) else None
        if isinstance(agents, dict):
            for info in agents.values():
                if isinstance(info, dict) and info.get("tier") == "admin":
                    token = str(info.get("token") or "").strip()
                    if token:
                        return token
            for info in agents.values():
                if isinstance(info, dict):
                    token = str(info.get("token") or "").strip()
                    if token:
                        return token
    token_file = os.environ.get("KBOX_MCP_TOKEN_FILE", "").strip()
    if token_file:
        try:
            token = Path(token_file).read_text().strip()
        except OSError as exc:
            raise RuntimeError(f"KBOX_MCP_TOKEN_FILE could not be read: {token_file}: {exc}") from exc
        if not token:
            raise RuntimeError(f"KBOX_MCP_TOKEN_FILE is empty: {token_file}")
        return token
    try:
        token = DEFAULT_TOKEN_FILE.read_text().strip()
    except OSError:
        return ""
    return token


def _mcp_headers(token: str) -> dict[str, str] | None:
    token = token.strip()
    return {"Authorization": f"Bearer {token}"} if token else None


async def _poll_task(task, *, t0, timeout_s, progress_interval_s,
                     waiting_line, timeout_error):
    """Poll a shielded task with progress lines and a hard timeout. ``timeout_error`` is built
    after the cancelled task is awaited; callers clamp the intervals."""
    while True:
        elapsed = time.monotonic() - t0
        if timeout_s > 0.0:
            remaining = timeout_s - elapsed
            if remaining <= 0.0:
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
                raise timeout_error(elapsed)
            wait_s = min(progress_interval_s, remaining)
        else:
            wait_s = progress_interval_s
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=wait_s)
        except asyncio.TimeoutError:
            elapsed = time.monotonic() - t0
            print(waiting_line(elapsed), flush=True)


class _MCPClient:
    def __init__(self,
                 url: str,
                 token: str,
                 *,
                 open_timeout_s: float = 60.0,
                 progress_interval_s: float = 10.0):
        self.url = url
        self.token = token
        self.open_timeout_s = max(0.0, float(open_timeout_s or 0.0))
        self.progress_interval_s = max(1.0, float(progress_interval_s or 1.0))
        self.timings: dict[str, float] = {}
        self._stack: contextlib.AsyncExitStack | None = None
        self._session = None

    async def _await_with_progress(self, awaitable, *, phase: str):
        t0 = time.monotonic()
        stop = threading.Event()

        def _progress() -> None:
            while not stop.wait(self.progress_interval_s):
                elapsed = time.monotonic() - t0
                timeout_part = (
                    f" timeout={self.open_timeout_s:.1f}s"
                    if self.open_timeout_s > 0.0 else " timeout=disabled"
                )
                print(
                    f"[mcp] waiting phase={phase} elapsed={elapsed:.1f}s"
                    f"{timeout_part}",
                    flush=True,
                )

        thread = threading.Thread(target=_progress, daemon=True)
        thread.start()
        try:
            if self.open_timeout_s > 0.0:
                try:
                    async with asyncio.timeout(self.open_timeout_s):
                        return await awaitable
                except TimeoutError as exc:
                    elapsed = time.monotonic() - t0
                    raise TimeoutError(
                        f"MCP {phase} timed out after {elapsed:.1f}s "
                        f"url={self.url!r}"
                    ) from exc
            return await awaitable
        finally:
            stop.set()

    async def __aenter__(self):
        from mcp import ClientSession
        from mcp_compat import open_streams   # sibling; mcp 1.x/2.0 transport

        t0 = time.monotonic()
        self._stack = contextlib.AsyncExitStack()
        headers = _mcp_headers(self.token)
        # Two values on both mcp generations.
        read_stream, write_stream = await self._await_with_progress(
            self._stack.enter_async_context(
                open_streams(self.url, headers=headers or None)),
            phase="stream_open",
        )
        t_stream = time.monotonic()
        self.timings["stream_open_s"] = round(t_stream - t0, 4)
        self._session = await self._await_with_progress(
            self._stack.enter_async_context(
                ClientSession(read_stream, write_stream)),
            phase="session_open",
        )
        t_session = time.monotonic()
        self.timings["session_open_s"] = round(t_session - t_stream, 4)
        await self._await_with_progress(
            self._session.initialize(), phase="initialize")
        t_init = time.monotonic()
        self.timings["initialize_s"] = round(t_init - t_session, 4)
        self.timings["total_s"] = round(t_init - t0, 4)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._session = None

    async def call_tool(self,
                        name: str,
                        payload: dict[str, Any],
                        *,
                        timeout_s: float = 180.0,
                        progress_interval_s: float = 10.0,
                        label: str = "",
                        request_bytes: int | None = None) -> tuple[object, dict[str, float]]:
        if self._session is None:
            raise RuntimeError("MCP session is not open")
        timings: dict[str, float] = {}
        t0 = time.monotonic()
        timeout_s = max(0.0, float(timeout_s or 0.0))
        progress_interval_s = max(1.0, float(progress_interval_s or 1.0))
        request_part = (
            f" request_bytes={request_bytes}"
            if request_bytes is not None else ""
        )
        task = asyncio.create_task(self._session.call_tool(name, payload))

        def _waiting_line(elapsed: float) -> str:
            timeout_part = (
                f" timeout={timeout_s:.1f}s" if timeout_s > 0.0
                else " timeout=disabled"
            )
            return (
                f"[mcp] waiting tool={name} label={label} "
                f"elapsed={elapsed:.1f}s{timeout_part}{request_part}"
            )

        def _timeout_error(elapsed: float) -> Exception:
            timings["call_tool_s"] = round(time.monotonic() - t0, 4)
            timings["total_s"] = timings["call_tool_s"]
            timings["timeout_s"] = round(timeout_s, 4)
            return TimeoutError(
                f"MCP tool {name!r} timed out after "
                f"{timings['call_tool_s']:.1f}s label={label!r}"
            )

        result = await _poll_task(
            task, t0=t0, timeout_s=timeout_s,
            progress_interval_s=progress_interval_s,
            waiting_line=_waiting_line, timeout_error=_timeout_error)
        timings["call_tool_s"] = round(time.monotonic() - t0, 4)
        timings["total_s"] = timings["call_tool_s"]
        return result, timings


def _extract_mcp_payload(result) -> dict[str, Any]:
    if isinstance(result, dict):
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        content = result.get("content") or []
        if content and isinstance(content[0], dict):
            text = content[0].get("text")
            if text:
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return {"ok": False, "error": text}
        if result:
            return result
        return {"ok": False, "error": "empty MCP payload"}
    if getattr(result, "structuredContent", None):
        return result.structuredContent
    content = getattr(result, "content", None) or []
    if content:
        text = getattr(content[0], "text", None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"ok": False, "error": text}
    return {
        "ok": False,
        "error": "empty MCP payload",
        "is_error": bool(getattr(result, "isError", False)),
        "raw_content": [repr(item) for item in content],
    }
