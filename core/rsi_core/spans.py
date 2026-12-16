"""Named timing spans that library code marks and a host application may record.

A library marks a step with ``with spans.span("name"):`` and reports a wait it measured itself with
``spans.add("name", ms)``. Nothing is recorded until the host installs a sink with ``set_sink``, and
with none a span costs one global read and hands back a shared null context, so marking hot code is
cheap. KernelScope's op timings (``lineinfo_split.stages``) install one, so a step inside the SASS
editor, the scheduler or the nvdisasm door shows up in an op's rollup under its own name.

A step whose wall alone cannot say whether it computed or waited also reports its CPU, as the row
``<name>:cpu`` beside its wall: ``with spans.span("name", cpu=True):``, or, for a step reported with
``add``, ``since = spans.cpu_now()`` before it and ``spans.add_cpu("name", since, ms)`` after it. The
row is the whole process's CPU over the step, at most the step's wall: a thread's own clock would miss
work that libclang does on a helper thread of its own for each parse. So a row near the wall says the
step's time went to compute (the step's, or another thread's beside it), and a row well under the wall
says it waited, on the disk or a lock.

A sink never breaks the code it times: if it raises, the step runs unrecorded.
"""

from __future__ import annotations

import contextlib
import time
from typing import Callable, ContextManager, Optional

__all__ = ["span", "add", "set_sink", "cpu_now", "add_cpu"]

_NULL = contextlib.nullcontext()
_span: Optional[Callable[[str], ContextManager]] = None
_add: Optional[Callable[[str, float], None]] = None


def set_sink(span: Optional[Callable[[str], ContextManager]] = None,
             add: Optional[Callable[[str, float], None]] = None) -> None:
    """Record this process's spans with ``span(name)`` (a context manager) and its measured waits
    with ``add(name, ms)``; None for either stops recording it."""
    global _span, _add
    _span, _add = span, add


class _Guarded:
    """A sink's context with its enter and exit guarded: it times the step and can neither fail it
    nor see, swallow or replace the step's own exception."""

    __slots__ = ("_cm", "_on")

    def __init__(self, cm) -> None:
        self._cm, self._on = cm, False

    def __enter__(self) -> None:
        try:
            self._cm.__enter__()
            self._on = True
        except Exception:
            pass
        return None

    def __exit__(self, exc_type, *_exc) -> bool:
        if self._on:
            try:
                self._cm.__exit__(None, None, None)
            except Exception:
                pass
            except BaseException:
                # the step's own exception, a cancellation included, always wins; with none, an
                # interrupt that lands in the sink still goes through
                if exc_type is None:
                    raise
        return False


def span(name: str, cpu: bool = False) -> ContextManager:
    """A context that times ``name`` when a sink is installed, and does nothing otherwise. With
    ``cpu``, the sink also reports the CPU over the step as ``<name>:cpu`` (above); a sink that
    takes no ``cpu`` times the step alone."""
    sink = _span
    if sink is None:
        return _NULL
    try:
        if cpu:
            try:
                return _Guarded(sink(name, cpu=True))
            except TypeError:
                pass
        return _Guarded(sink(name))
    except Exception:
        return _NULL


def add(name: str, ms: float) -> None:
    """Report ``ms`` milliseconds spent in ``name``, measured by the caller, when a sink is
    installed."""
    sink = _add
    if sink is None:
        return
    try:
        sink(name, ms)
    except Exception:
        pass


def cpu_now() -> Optional[float]:
    """This process's CPU seconds so far, for ``add_cpu``; None when no sink records waits, so an
    unrecorded step reads no clock."""
    if _add is None:
        return None
    try:
        return time.process_time()
    except Exception:
        return None


def add_cpu(name: str, since: Optional[float], ms: float) -> None:
    """Report the CPU this process spent since ``since`` (``cpu_now()``), at most the step's wall
    ``ms``, as the row ``<name>:cpu`` beside the wall that ``add(name, ms)`` reported for it."""
    if since is None:
        return
    try:
        used = min(max(time.process_time() - since, 0.0) * 1000, float(ms))
    except Exception:
        return
    add(f"{name}:cpu", used)
