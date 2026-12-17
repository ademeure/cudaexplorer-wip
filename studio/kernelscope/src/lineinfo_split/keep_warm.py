"""``--keep-warm-s SECONDS``: the GPU idle window a command asks KernelBox for, and its cost line.

``lineinfo-split serve`` sets the serve's ``gpu_keep_warm_s`` setting with it at start, and the
capture verbs that dispatch (ktime, sass-trace, trace) send it as ``keep_warm_s`` with their batch
(``kbox_client.set_keep_warm_s``). Either way the command prints, once on stderr, what one run's idle
tail costs, in the words of the one formatter KernelBox and the page use
(``kerneltools.gpu_catalog.idle_tail_cost``). The range is KernelBox's: 0..MAX_S, where 0 and 1
apply as Modal's 2 s floor, and anything else is refused before anything is sent.
"""
from __future__ import annotations

import argparse
import contextlib
import sys
from typing import Optional
from rsi_core import mcp as _mcp

#: the longest window KernelBox takes (modal_sandbox.GPU_WARM_MAX_S)
MAX_S = 600


def seconds(text: str) -> int:
    """argparse type: a whole number of seconds from 0 to MAX_S."""
    t = str(text).strip()
    if not t.isdigit() or int(t) > MAX_S:
        raise argparse.ArgumentTypeError(
            f"must be a whole number of seconds from 0 to {MAX_S}, got {text!r}")
    return int(t)


def help_text(what: str) -> str:
    from kerneltools.gpu_catalog import IDLE_STOP_NOTE
    return (f"keep the GPU warm this many seconds after each run, 0..{MAX_S} (0 and 1 let it go at "
            f"once: Modal keeps it about 2 s); {what}. Idle time is billed at the GPU's price, and "
            f"the command prints one run's cost on stderr. {IDLE_STOP_NOTE}")


def add_argument(p, what: str) -> None:
    p.add_argument("--keep-warm-s", dest="keep_warm_s", type=seconds, default=None,
                   metavar="SECONDS", help=help_text(what))


def gpu_of(args) -> Optional[str]:
    """The GPU a command's batch lands on as far as it is known without a network call: its
    --gpu-type, else the boundary's default from the cached catalog (kbox_client.cached_probe),
    else None (the line then says the price is unknown)."""
    if getattr(args, "gpu_type", None):
        return args.gpu_type
    from . import kbox_client
    try:
        boundary = getattr(args, "boundary", None)
        with (_mcp.using(boundary) if boundary else contextlib.nullcontext()):
            p = kbox_client.cached_probe()
    except Exception:                       # noqa: BLE001 - words only: the run decides
        return None
    cat = p.get("gpu_catalog") if isinstance(p, dict) else None
    gt = cat.get("default_gpu_type") if isinstance(cat, dict) else None
    return gt if isinstance(gt, str) and gt else None


def cost_line(gpu_type: Optional[str], keep_warm_s: int) -> str:
    """``--keep-warm-s N keeps the GPU warm ...: about X USD each time on GPU, ...``."""
    from kerneltools.gpu_catalog import idle_tail_cost
    return f"--keep-warm-s {keep_warm_s} {idle_tail_cost(gpu_type, keep_warm_s)[1]}."


def announce(prog: str, gpu_type: Optional[str], keep_warm_s: int, stream=None) -> None:
    print(f"{prog}: {cost_line(gpu_type, keep_warm_s)}", file=stream or sys.stderr, flush=True)
