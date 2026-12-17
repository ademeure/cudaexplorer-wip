"""Wall-clock polling helper for tests waiting on asynchronous state."""
from __future__ import annotations

import time
from typing import Callable


def wait_until(pred, *, timeout_s: float = 5.0, poll_s: float = 0.01,
               msg: str | Callable[[], str] = ""):
    """Poll ``pred()`` with real ``time.monotonic()`` until truthy, or raise ``TimeoutError``."""
    deadline = time.monotonic() + timeout_s
    while True:
        value = pred()
        if value:
            return value
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            detail = msg() if callable(msg) else msg
            raise TimeoutError(detail or f"condition did not become truthy within {timeout_s:g} s")
        time.sleep(min(poll_s, remaining))
