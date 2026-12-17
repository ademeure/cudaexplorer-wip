"""Terminal output: ANSI colour constants, ``_log`` (a flushed ``[kbox]`` line on stderr) and
``_preview`` (head and tail values, dtype and shape, safe on VMM tensors). The bench and iterate
helpers log through ``_display._log``, so a test patches it here."""
from __future__ import annotations

import sys


_BOLD = "\033[1m"
_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"
_DIM = "\033[2m"
_UNDERLINE = "\033[4m"
_RESET = "\033[0m"


def _log(msg, style=""):
    """One ``[kbox]`` line on stderr. While nothing may be kept (a person-tier guest's request, or
    any time in an ephemeral process) the line can quote what a request sent (a kernel name, a
    path), and a server's stderr is kbox.log, which outlives the request, so its text is
    withheld."""
    from rsi_core import serve_mode
    if serve_mode.keep_nothing():
        msg = "(a message withheld: the request keeps nothing)"
    sys.stderr.write(f"{style}[kbox] {msg}{_RESET}\n")
    sys.stderr.flush()


def _preview(tensor, head=3, tail=3):
    flat = tensor.detach().cpu().flatten()
    n = flat.numel()
    fmt = ".4f" if tensor.is_floating_point() else ""
    if n <= head + tail:
        parts = [f"{v:{fmt}}" for v in flat.tolist()]
        s = "[" + ", ".join(parts) + "]"
    else:
        head_parts = [f"{v:{fmt}}" for v in flat[:head].tolist()]
        tail_parts = [f"{v:{fmt}}" for v in flat[-tail:].tolist()]
        s = ("[" + ", ".join(head_parts) + ", ..., "
             + ", ".join(tail_parts) + "]")
    dt = str(tensor.dtype).replace("torch.", "")
    shape = list(tensor.shape)
    if len(shape) > 1:
        s += f" {dt} {shape}"
    else:
        s += f" {dt} ({n} elements)"
    return s
