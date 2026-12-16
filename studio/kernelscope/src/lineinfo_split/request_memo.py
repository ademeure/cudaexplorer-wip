"""Memos that last one request (one op), so a check that a hit needs runs once per request.

A warm hit of a memo that holds to files (a unit's preprocessed text, a code map another process
saved) checks those files every time, which a request that reads many units or entries pays many
times over. Inside :func:`scope` such a site keeps what it checked in :func:`memo`, and answers
the next hit in the same request from it. A change between two requests is seen by the next one;
a change during a request is first seen by the next. The serve opens a scope around every op
(``serve/op_worker.py`` for lane ops, ``serve/dispatch.py`` for ops in the serve). Outside a scope,
as a library caller, every hit checks; the CLI opens one per command. A thread that the request
starts sees the scope only when it runs in a copy of the request's context, and once the request
ends such a thread finds the scope closed and checks again.
"""
from __future__ import annotations

import contextlib
import contextvars
from typing import Iterator, Optional


class _Sites(dict):
    """One request's memos by site; ``closed`` once the request ended, for a context copied inside
    it (a thread that outlives the op) that still holds this object."""

    __slots__ = ("closed",)

    def __init__(self):
        super().__init__()
        self.closed = False


_OPEN: "contextvars.ContextVar[Optional[_Sites]]" = contextvars.ContextVar(
    "lineinfo_split_request_memo", default=None)


@contextlib.contextmanager
def scope() -> Iterator[None]:
    """One request. A scope opened inside another shares the outer one."""
    outer = _OPEN.get()
    if outer is not None and not outer.closed:
        yield
        return
    sites = _Sites()
    token = _OPEN.set(sites)
    try:
        yield
    finally:
        sites.closed = True
        _OPEN.reset(token)
        sites.clear()


def memo(site: str) -> Optional[dict]:
    """The open request's memo for ``site``, or None outside a request (check every time)."""
    sites = _OPEN.get()
    return None if sites is None or sites.closed else sites.setdefault(site, {})
