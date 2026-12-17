"""Wait for descriptors with poll(2), never select(2).

select refuses a descriptor numbered FD_SETSIZE (1,024) or above with ValueError. A process holds such a
descriptor as soon as it has more than 1,024 open, which a busy front or serve does once its soft
open-file limit is above 1,024. Waiting there with select would raise instead of answering, and
could leave a reply unread on a channel. poll has no such bound.
"""
from __future__ import annotations

import math
import select
from typing import Iterable, List, Optional

READ = select.POLLIN
WRITE = select.POLLOUT


def ready(objs: Iterable, event: int, timeout: Optional[float]) -> List:
    """The ones of ``objs`` (descriptors, or objects with ``fileno()``) that are ready for ``event``
    (READ or WRITE), hung up or failed, within ``timeout`` seconds (None waits): the read or write that
    follows answers rather than blocks. One that is not an open descriptor counts as ready, so its read
    or write raises, where select would have raised at once."""
    objs = list(objs)
    # each descriptor read once, so an object closed while poll waits is still matched to what fired
    fds = [obj if isinstance(obj, int) else obj.fileno() for obj in objs]
    poller = select.poll()
    for fd in fds:
        poller.register(fd, event | select.POLLHUP | select.POLLERR)
    # ceil, so a short wait never rounds down to a busy loop of zero-millisecond polls
    fired = {fd for fd, _events in poller.poll(None if timeout is None else max(0, math.ceil(timeout * 1000)))}
    return [obj for obj, fd in zip(objs, fds) if fd in fired]


def readable(obj, timeout: Optional[float]) -> bool:
    """Whether ``obj`` can be read (or is hung up or failed) within ``timeout`` seconds (None waits)."""
    return bool(ready([obj], READ, timeout))


def writable(obj, timeout: Optional[float]) -> bool:
    """Whether ``obj`` can be written (or is hung up or failed) within ``timeout`` seconds (None waits)."""
    return bool(ready([obj], WRITE, timeout))
