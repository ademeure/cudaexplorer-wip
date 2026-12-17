"""Dispatch progress: where a GPU dispatch is right now.

A ContextVar holds an optional callback that the Modal client and the MCP GPU queue :func:`note`
at state changes; without one every call is a no-op. The async batch tools install it, and
``to_thread`` carries it to the dispatch thread. Event names are the contract, ``info``
advisory: ``profiler_wait`` (waiting for exclusive GPU counters), ``profiler_acquired``,
``gpu_recovering`` (``waiting_for``: a killed worker has not left the GPU yet) and
``gpu_recovering_end`` (that wait ended, whether the run then starts, is refused or is preempted),
``gpu_app`` (waiting for the GPU app to import), ``admitted``, ``running``,
``spawning``, ``spawned`` (``call_id``, ``fc``, ``fn``), ``session``, ``collecting`` and
``item_done`` (``done`` of ``total``, local backend only; chunked batches report whole-batch
counts), and under a spend cap ``queued`` (``waiting_for``, and ``position`` in that line when it
joined). Imports nothing from Modal."""
from __future__ import annotations

import contextvars
from typing import Any, Callable, Optional

PROGRESS: "contextvars.ContextVar[Optional[Callable[..., None]]]" = \
    contextvars.ContextVar("kbox_dispatch_progress", default=None)


def note(event: str, **info: Any) -> None:
    """Report a state change to the installed callback. It never raises, except WorkerPreemptedError:
    a callback stops its dispatch with it between two items (mcp/gpu_broker.BrokerLease.item_done),
    so the next item is never sent."""
    cb = PROGRESS.get()
    if cb is None:
        return
    try:
        cb(event, **info)
    except Exception as exc:
        from ._worker_ipc import WorkerPreemptedError    # only on a failure: keeps this import-free
        if isinstance(exc, WorkerPreemptedError):
            raise
