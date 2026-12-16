"""The one opt-in that lets a test reach a real KernelBox MCP boundary: KG_LIVE=1 and a boundary named
explicitly (KBOX_MCP_URL or KBOX_MCP_BOUNDARY). Otherwise live tests skip and the session is made
blind to every boundary; an open one may reach only the named choice (misrouted refuses)."""
from __future__ import annotations

import os
from typing import MutableMapping, Optional

#: the variable that opts a test run in to real boundary work
OPT_IN_ENV = "KG_LIVE"
#: the pytest marker of a test that dispatches to a real boundary
MARKER = "live_gpu"
HOW = (f"export {OPT_IN_ENV}=1 and name the boundary explicitly: KBOX_MCP_URL=<endpoint> "
       "(or KBOX_MCP_BOUNDARY=<a boundaries.json name>); the registry's default is never used")

#: what a closed session removes: every variable that selects a boundary or
#: carries a credential for one
BOUNDARY_VARS = ("KBOX_MCP_URL", "KBOX_MCP_BOUNDARY", "KBOX_MCP_BOUNDARIES", "KBOX_MCP_TOKEN",
                 "KBOX_MCP_TOKEN_FILE", "KBOX_MCP_TOKENS", "KBOX_MCP_TOKENS_JSON", "KBOX_MCP_AGENT")


def _env(environ) -> MutableMapping:
    return os.environ if environ is None else environ


def _opted_in(environ) -> bool:
    return _env(environ).get(OPT_IN_ENV, "").strip() == "1"


def selection(environ=None) -> Optional[tuple]:
    """("boundary", name) or ("url", url): the environment's explicit choice, name first; the
    installer's placeholder URL is none."""
    env = _env(environ)
    name = env.get("KBOX_MCP_BOUNDARY", "").strip()
    if name:
        return ("boundary", name)
    url = env.get("KBOX_MCP_URL", "").strip()
    if url:
        from rsi_core import mcp
        if not mcp.url_pending(url):   # the installer's placeholder names no server
            return ("url", url)
    return None


def closed_reason(environ=None) -> Optional[str]:
    """Why a live test may not run in this environment, naming the opt-in; None when the gate is
    open."""
    if not _opted_in(environ):
        return f"a live GPU test, and {OPT_IN_ENV}=1 is not set: {HOW}"
    if selection(environ) is None:
        return (f"{OPT_IN_ENV}=1 but no boundary is named (neither KBOX_MCP_URL nor "
                f"KBOX_MCP_BOUNDARY is set): {HOW}")
    return None


def blind(environ=None, *, empty_config_dir: str) -> bool:
    """Make a closed session see no boundary: remove BOUNDARY_VARS and use an empty config dir.
    Returns whether it did."""
    env = _env(environ)
    if closed_reason(env) is None:
        return False
    for k in BOUNDARY_VARS:
        env.pop(k, None)
    env["KBOX_MCP_CONFIG_DIR"] = empty_config_dir
    return True


def live_env(environ=None) -> dict:
    """The variables an open live test runs with: discovery on, and with a URL alone no registry at
    all."""
    out = {"KBOX_MCP_DISCOVER": "1"}
    sel = selection(environ)
    if sel is not None and sel[0] == "url":
        out["KBOX_MCP_BOUNDARIES"] = "none"
    return out


def misrouted(environ=None) -> Optional[str]:
    """Why the boundary rsi_core.mcp would use now is not the explicit choice (the test must fail),
    or None."""
    from rsi_core import mcp
    sel = selection(environ)
    if sel is None:
        return closed_reason(environ)
    kind, want = sel
    try:
        got_name = mcp.selected_boundary()
        named = mcp.is_named_boundary()
        url = mcp.endpoint_url()
    except mcp.KboxMcpError as e:     # pragma: no cover - the accessors do not raise today
        return f"the boundary does not resolve: {e}"
    if kind == "boundary":
        if got_name != want or not named:
            return (f"KBOX_MCP_BOUNDARY={want!r} was named, but the next call would go to "
                    f"{mcp.redact_urls(url)!r} (selected {got_name!r}): refusing")
        return None
    if named or url != want:
        return (f"KBOX_MCP_URL={mcp.redact_urls(want)!r} was named, but the next call would go to "
                f"{mcp.redact_urls(url)!r}"
                + (" (a boundaries.json entry)" if named else "") + ": refusing")
    return None
