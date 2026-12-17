"""Who reads KernelScope's words for a missing GPU server.

rsi_core.mcp words a missing boundary for an operator with a checkout (env vars, flags, docs,
shell commands); a studio installed on someone's Modal account has none of those. :func:`install`
(run by ``kbox_client`` at import) gives rsi_core this process's words for the two causes a
studio user repairs with the installer (no GPU server address, the installer's placeholder),
keeping rsi_core's as ``operator_words``. Every other cause, and every checkout, keeps rsi_core's
words. Stdlib only.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

#: set only on the hosted studio's functions (studio/cloud/app.py DEPLOYMENT_FN_SECRETS), unlike
#: KG_STUDIO_APP, which an operator may export to deploy
HOSTED_ENV = "KG_STUDIO_DEPLOY_ENV"


def audience() -> str:
    """``"hosted"`` inside the studio's Modal containers, else ``"repo"``."""
    return "hosted" if os.environ.get(HOSTED_ENV, "").strip() else "repo"


_AGAIN = ("run the install cell again (an update: your tokens and kernels "
          "stay)")

UNCONFIGURED = (
    "This studio is not connected to its GPU server (KernelBox), which "
    "runs, times and traces your kernels.",
    f"Every install comes with one: {_AGAIN} to reconnect it, then try "
    "again.")
PENDING = (
    "The studio's GPU server (KernelBox) was still deploying when the "
    "studio started, so its address is not known yet.",
    "Wait a few seconds and try again: the studio asks for the address on "
    f"every call. If this lasts, {_AGAIN}.")
#: the studio's own KernelBox did not answer (kbox_client.user_refusal's hint)
CONNECT_HINT = (
    "KernelBox, the studio's GPU server, did not answer: it may be starting "
    f"or redeploying. Retry in a minute; if it keeps failing, {_AGAIN}.")


def hosted_setup_words(*, pending: bool) -> Tuple[str, str]:
    """``(why, hint)`` for a hosted studio without a GPU server: mid-install (``pending``, the
    placeholder address) or broken, repaired by the installer."""
    return PENDING if pending else UNCONFIGURED


def setup_words(reason: str) -> Optional[Tuple[str, str]]:
    """``rsi_core.mcp.set_setup_words``'s hook: ``(message, hint)`` for the two installer-repaired
    causes in a hosted studio, else None (rsi_core's words)."""
    from rsi_core import mcp
    if audience() != "hosted":
        return None
    if reason == mcp.REASON_NO_ADDRESS:
        return UNCONFIGURED
    if reason == mcp.REASON_PENDING:
        return PENDING
    return None


def install(mcp_module) -> None:
    """Install these words into rsi_core.mcp once; in a checkout this changes nothing."""
    mcp_module.set_setup_words(setup_words)
