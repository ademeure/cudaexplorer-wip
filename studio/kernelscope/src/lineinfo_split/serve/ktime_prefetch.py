"""The planning decode started early: the plain ``nvdisasm -g`` pass runs beside launch resolution.

The decode lands in the door's content-keyed nvdisasm store (rsi_core.nvdisasm), which planning's
own decode of the same bytes reads back (plan.function_rows asks the same plain pass;
docs/KTIME_PLAN.md 3a). ``KTIME_DECODE_PREFETCH=0`` turns it off.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import threading
from rsi_core import forksafe
import time
from typing import Iterator, List, Optional

from .. import operation_budget as budget_clock

# The op's prefetch threads (op_prefetches sets the list); each gets a short last wait.
_PREFETCHES: "contextvars.ContextVar[Optional[list]]" = \
    contextvars.ContextVar("ktime_decode_prefetches", default=None)
# An op that ends before planning waits this long for its prefetch: enough for a running decode
# to land, never the op's whole budget for one queued on a busy slot gate.
_PREFETCH_LAST_WAIT_S = 1.0
# a refused op's decode can run on past it, and a run of refusals must not pile them up
_PREFETCH_MAX_LIVE = 1
_PREFETCH_LIVE: "set" = set()
_PREFETCH_LIVE_LOCK = forksafe.fresh(threading.Lock())   # guards _PREFETCH_LIVE


def _pinned_line(line: Optional[str]):
    """The nvdisasm line ``line`` pinned to the calling thread."""
    from rsi_core import nvdisasm as nvd
    return nvd.interactive(str(line or "").strip().lower() == "interactive")


def prefetch_decode(cubin_path: str) -> Optional[threading.Thread]:
    """Start the planning decode of ``cubin_path`` (~1 s on llm.c), or None.

    The thread decodes on the op's own pinned nvdisasm line (the lane worker re-sets
    NVDISASM_PRIORITY per op); a decode still queued when the op ends runs on and fills the cache
    the next press reads. Failures are left for planning to report.
    """
    if os.environ.get("KTIME_DECODE_PREFETCH", "1") == "0":
        return None
    from .. import nvtools
    # the one-function decode's pass (nvtools.disasm with only=): plain, not the -hex twin
    flags = nvtools.disasm_flags()
    line = os.environ.get("NVDISASM_PRIORITY")

    def _warm():
        # a failure is planning's to report: its own decode of the same bytes says why
        with contextlib.suppress(Exception), _pinned_line(line):
            nvtools.nvdisasm_raw(cubin_path, flags, twin=False)
    with _PREFETCH_LIVE_LOCK:
        for old in [t for t in _PREFETCH_LIVE if not t.is_alive()]:
            _PREFETCH_LIVE.discard(old)
        if len(_PREFETCH_LIVE) >= _PREFETCH_MAX_LIVE:
            return None                     # an earlier op's still runs: planning decodes itself
        try:
            from .. import items
            carried = items.heads.carried(_warm, "the planning decode prefetch")
            t = threading.Thread(target=contextvars.copy_context().run,
                                 args=(carried,), daemon=True,
                                 name="ktime-decode-prefetch")
            t.start()
        except RuntimeError:
            return None
        _PREFETCH_LIVE.add(t)
    held = _PREFETCHES.get()
    if held is not None:
        held.append(t)
    return t


def join_prefetch(thread: Optional[threading.Thread], *, final: bool = False) -> None:
    """Wait for the prefetch so planning never runs nvdisasm twice; ``final`` waits only briefly."""
    if thread is None or not thread.is_alive():
        return
    if not final:
        thread.join(budget_clock.left())
        return
    wait = _PREFETCH_LAST_WAIT_S
    end = budget_clock.current()
    if end is not None:
        wait = max(0.0, min(wait, end - time.monotonic()))
    thread.join(wait)


@contextlib.contextmanager
def op_prefetches() -> Iterator[List[threading.Thread]]:
    """The prefetches started inside: each gets its short last wait when the block ends.

    Enter it inside the op's budget scope, so the last wait never outlives the op's deadline.
    """
    threads: list = []
    token = _PREFETCHES.set(threads)
    try:
        yield threads
    finally:
        try:
            for t in threads:
                join_prefetch(t, final=True)
        finally:
            _PREFETCHES.reset(token)
