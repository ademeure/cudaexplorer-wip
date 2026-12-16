"""Shared KernelBox capability probe and cooldown-bounded cache-forget reprobe helper."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

from rsi_core import forksafe

REPROBE_COOLDOWN_S = 60.0

_CAPS_LOCK = forksafe.fresh(threading.Lock())
_DEFAULT_SALVAGE_CLOCK = [float("-inf")]
_DEFAULT_CAP_CLOCKS: Dict[str, list] = forksafe.fresh({})


class ResettableDict(dict):
    """A dict whose ``clear()`` restores a fixed initial template for ``forksafe.fresh``."""

    def __init__(self, template: dict):
        super().__init__(template)
        self._template = dict(template)

    def clear(self) -> None:
        super().clear()
        super().update(self._template)


class ResettableClock(list):
    """A single-element reprobe timestamp list whose ``clear()`` resets to ``-inf`` on fork."""

    def __init__(self, value: float = float("-inf")):
        super().__init__([value])
        self._init = value

    def clear(self) -> None:
        self[:] = [self._init]


def asks(
    clock: list,
    *,
    forget_fn: Optional[Callable[[], Any]] = None,
    cooldown_s: float = REPROBE_COOLDOWN_S,
) -> Iterator[None]:
    """Yield once for a cached capability read, then once more after forgetting the cache at most
    once per ``cooldown_s`` on ``clock``."""
    yield
    with _CAPS_LOCK:
        if not clock:
            clock.append(float("-inf"))
        now = time.monotonic()
        if now - clock[0] < cooldown_s:
            return
        clock[0] = now
    if forget_fn is None:
        from . import kbox_client
        kbox_client.forget_caps()
    else:
        forget_fn()
    yield


def caps_answer(caps_fn: Optional[Callable[[], Any]] = None) -> Tuple[dict, Optional[str]]:
    """Query capabilities -> ``(caps, None)`` or ``({}, error_text)``."""
    try:
        if caps_fn is None:
            from . import kbox_client
            caps = kbox_client.capabilities()
        else:
            caps = caps_fn()
    except Exception as e:  # noqa: BLE001
        return {}, f"{type(e).__name__}: {e}"
    return (caps if isinstance(caps, dict) else {}), None


def clock_for(
    cap: str,
    *,
    clock_map: Optional[Dict[str, list]] = None,
    salvage_clock: Optional[list] = None,
) -> list:
    """Return the per-capability reprobe clock list, sharing one clock across salvage caps."""
    if cap.startswith("run_cubin_salvage"):
        return salvage_clock if salvage_clock is not None else _DEFAULT_SALVAGE_CLOCK
    table = clock_map if clock_map is not None else _DEFAULT_CAP_CLOCKS
    return table.setdefault(cap, [float("-inf")])


def require_capability(
    cap: str,
    *,
    clock_map: Optional[Dict[str, list]] = None,
    salvage_clock: Optional[list] = None,
    caps_fn: Optional[Callable[[], Any]] = None,
    forget_fn: Optional[Callable[[], Any]] = None,
    mcp_error_cls: Optional[type] = None,
) -> Tuple[bool, Optional[str]]:
    """Return ``(supported, probe_error_why)``, forgetting stale cached caps once per cooldown
    when ``cap`` is absent."""
    clock = clock_for(cap, clock_map=clock_map, salvage_clock=salvage_clock)
    for _ in asks(clock, forget_fn=forget_fn):
        try:
            if caps_fn is None:
                from . import kbox_client
                caps = kbox_client.capabilities()
            else:
                caps = caps_fn()
        except Exception as e:  # noqa: BLE001
            if mcp_error_cls is not None and isinstance(e, mcp_error_cls):
                return False, f"the KernelBox server did not answer: {e}"
            return False, f"the KernelBox capability probe failed: {e}"
        if isinstance(caps, dict) and caps.get(cap) is True:
            return True, None
    return False, None
