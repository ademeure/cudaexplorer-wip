"""Which kernels this context writes in the item store, for whoever listens (serve/kernel_marks.py:
the marks of who touched a kernel).

Every write of a kernel's metadata names its kernel: a publication's row, a head, the kernel's
claim. A removal is none: a trim, a prune or a retention run is housekeeping, and a request that
removes a kernel's item names that kernel (serve/kernel_marks.py marks it by name). Those sites
:func:`note` the kernel while their transaction is open, and
:func:`flush` hands the noted kernels to the listener once the outermost write transaction has
ended (items.writing), so the listener may read the store and write files. A context with no
listener notes nothing. A cache publication (a build memo's key) is no write of the kernel's.
"""
from __future__ import annotations

import contextlib
import threading
from contextvars import ContextVar
from typing import Callable, Optional

#: kinds whose publications are caches a build makes again, not a write of the kernel
CACHE_KINDS = frozenset({"memokey"})

#: the listener: ``listener(kernel, created)`` for each kernel noted, once its transaction ended
_LISTENER: "ContextVar[Optional[Callable[[str, bool], None]]]" = ContextVar(
    "kernel_writes", default=None)
_PENDING = threading.local()
#: set while a pack's kernels are claimed (items/pack.py:import_pack)
_IMPORTING: "ContextVar[bool]" = ContextVar("kernel_writes_importing", default=False)


@contextlib.contextmanager
def watching(listener: Optional[Callable[[str, bool], None]]):
    """Hand this context's kernel writes to ``listener`` (None: to nobody). A note no write
    transaction handed on is handed to it at the block's end, so none reaches another listener."""
    token = _LISTENER.set(listener)
    outer = getattr(_PENDING, "kernels", None)
    _PENDING.kernels = None
    try:
        yield
    finally:
        try:
            flush()
        finally:
            _LISTENER.reset(token)
            _PENDING.kernels = outer


@contextlib.contextmanager
def importing():
    """A pack's kernels are claimed in the block, but a pack carries none of their marks
    (items/pack.py), so a claim here makes no kernel its importer's own: it notes the kernel
    written, never ``created``."""
    token = _IMPORTING.set(True)
    try:
        yield
    finally:
        _IMPORTING.reset(token)


@contextlib.contextmanager
def housekeeping():
    """A write in the block is housekeeping, nobody's edit (a held run's settle, its tombstone):
    neither this listener nor rsi_core.io's watchers hear of it (serve/kernel_marks.py)."""
    from rsi_core import io as rio
    with rio.unwatched(), watching(None):
        yield


def current() -> Optional[Callable[[str, bool], None]]:
    """This context's listener, for a helper thread to carry (items.heads.carried)."""
    return _LISTENER.get()


def note(kernel, *, created: bool = False, kind: Optional[str] = None) -> None:
    """In a write transaction: ``kernel``'s metadata changes (``created``: its claim is new)."""
    if _LISTENER.get() is None or not isinstance(kernel, str) or kind in CACHE_KINDS:
        return
    pending = getattr(_PENDING, "kernels", None)
    if pending is None:
        pending = _PENDING.kernels = {}
    pending[kernel] = pending.get(kernel, False) or (created and not _IMPORTING.get())


def flush() -> None:
    """Once the outermost write transaction ended: hand the noted kernels to the listener."""
    pending = getattr(_PENDING, "kernels", None)
    _PENDING.kernels = None
    listener = _LISTENER.get()
    if not pending or listener is None:
        return
    for kernel, created in pending.items():
        try:
            listener(kernel, created)
        except Exception:                    # noqa: BLE001 — a listener never fails the write
            pass
