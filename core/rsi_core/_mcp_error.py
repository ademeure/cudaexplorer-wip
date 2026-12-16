"""KboxMcpError, the transport's one exception, and the default hint of each failure stage. It is a
leaf: the boundaries, relay and journal modules import it at their top, because rsi_core.mcp
imports them before its own body runs. Every caller reads KboxMcpError as rsi_core.mcp's, which
re-exports it, and its __module__ stays rsi_core.mcp, so tracebacks and pickles name it there."""
from __future__ import annotations

from typing import Optional


_ENDPOINT_COMMAND = "use uv run deploy.py info with your installation options"
_HINT = (
    "Check the installation with uv run cx.py status. For a local Linux server, "
    'use uv run cx.py --config "$CX_CONFIG" status with the current session path. '
    "See docs/local.md or docs/modal.md.")


# Tool failures prove endpoint/auth worked; report tool remedies rather than setup advice.
_TOOL_HINT = (
    "the KernelBox MCP server was reached and ran the tool; the error text "
    "is the server's own. The endpoint and the token are not the problem: "
    "read the message, then retry or change the request.")

# Call-level timeout does not establish that the boundary is absent.
_TIMEOUT_HINT = (
    "Modal cold starts can take tens of seconds; raise KBOX_MCP_CALL_TIMEOUT_S "
    "or check `modal app list` for the deployment.")


def stage_hint(stage: str) -> str:
    """The endpoint recipe fits only configuration and connection failures."""
    if stage in ("mcp-config", "mcp-connect"):
        return _HINT
    if stage == "mcp-timeout":
        return _TIMEOUT_HINT
    if stage == "mcp-auth":
        return ("Check that the client uses the current installation file. "
                "On a local server, copy the latest CX_CONFIG line. "
                "For Modal, see docs/clients.md.")
    return _TOOL_HINT


class KboxMcpError(RuntimeError):
    """Structured boundary failure."""

    def __init__(self, stage: str, message: str, *,
                 hint: Optional[str] = None,
                 detail: Optional[dict] = None,
                 reason: Optional[str] = None):
        super().__init__(message)
        self.stage = stage
        self.hint = hint if hint is not None else stage_hint(stage)
        self.detail = detail or {}
        self.reason = reason
        self.operator_words: Optional[dict] = None

    def to_payload(self) -> dict:
        return {"ok": False, "stage": self.stage, "error": str(self),
                "hint": self.hint, **({"detail": self.detail}
                                      if self.detail else {})}


KboxMcpError.__module__ = "rsi_core.mcp"
