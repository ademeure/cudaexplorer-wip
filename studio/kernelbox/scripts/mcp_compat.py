"""mcp 1.x / 2.0 streamable-http transport compatibility for the kbox clients.

Every pyproject now caps mcp below 2, so this shim's 2.x branch runs only in a venv that installed
2.x by hand. That release broke every MCP path three ways: ``streamablehttp_client`` became ``streamable_http_client``; ``headers``/``timeout`` moved
onto a caller's ``httpx2.AsyncClient`` (``http_client=``); and the transport yields 2 values,
not 3. Detected by signature, never version. A fourth break, ``read_timeout_seconds`` as a
float, is unhandled because no caller here passes it (``measured/tools/kbox_client.py`` does and
handles it). The mcp import stays lazy: ``KBOX_LOCAL=1`` runs need no mcp."""
from __future__ import annotations

import inspect
from contextlib import asynccontextmanager

__all__ = ["open_streams", "transport_flavour"]


def _transport():
    """(callable, takes_http_client) for whichever mcp generation is installed."""
    try:
        from mcp.client.streamable_http import streamablehttp_client as shc
    except ImportError:                                    # mcp >= 2.0
        from mcp.client.streamable_http import (
            streamable_http_client as shc,
        )
    return shc, "http_client" in inspect.signature(shc).parameters


def transport_flavour() -> str:
    """'mcp2' or 'mcp1', for logs and tests. Imports mcp."""
    _, takes_http_client = _transport()
    return "mcp2" if takes_http_client else "mcp1"


@asynccontextmanager
async def open_streams(url: str, headers: dict | None = None,
                       timeout_s: float | None = None):
    """Open the transport and yield exactly ``(read, write)`` on both generations, dropping
    1.x's ``get_session_id`` here rather than at every caller."""
    shc, takes_http_client = _transport()
    if takes_http_client:                                  # mcp >= 2.0
        import httpx2
        async with httpx2.AsyncClient(headers=headers or {},
                                      timeout=timeout_s) as hc:
            async with shc(url, http_client=hc) as st:
                yield st[0], st[1]
    else:                                                  # mcp 1.x
        kwargs: dict = {}
        if headers:
            kwargs["headers"] = headers
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s
        async with shc(url, **kwargs) as st:
            yield st[0], st[1]
