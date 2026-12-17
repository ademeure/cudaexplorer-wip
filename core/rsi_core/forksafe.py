"""Module state a forked child must not inherit as it was, renewed by this module's at-fork hooks.

A fork copies every lock and cache but only the forking thread, so a lock another thread held stays
held in the child for good, and a cache keeps what the parent's threads were in the middle of. Module
state says so where it is made, instead of in an ``os.register_at_fork`` reset of its own::

    _LOCK = forksafe.fresh(threading.Lock())           # free in a forked child
    _MEMO = forksafe.fresh({})                         # empty in a forked child
    ARCH_LOCK = forksafe.held(threading.RLock())       # every fork takes it, so what it guards is whole

``fresh`` takes a lock, a condition or an event (free and unset in the child), a container with
``clear()`` (empty) or a ``threading.local`` (the forking thread's values dropped). ``held`` takes a
lock; the parent gets it back after the fork and the child gets it free. Both return their argument
and keep it for the life of the process, so they are for module state, not per-instance state. A
module keeps an ``os.register_at_fork`` hook of its own only for work its child must do at once, such
as closing a descriptor, and says why beside it (``core/tests/test_fork_hook_ratchet.py`` counts them).
This module's renewal runs before every such hook in the child, so a hook that walks what a container
holds, to close it, keeps that container plain and empties it itself.

A forked child is kept from closing a SQLite connection it inherited (``abandon``, and ``Owned`` for one a thread keeps
in a local), because closing it takes locks that only SQLite knows.

A child forked from anywhere but a thread holding one of these locks is safe, because every fork site
ends its child with ``os._exit`` and never returns into the parent's frames. A lock that a forking
thread holds across ``os.fork()`` and releases in the child is not one of these: it stays a plain lock.
"""
from __future__ import annotations

import os
import threading

_FRESH: list = []      # renewed in a forked child, in the order they were made
_ABANDONED: list = []  # what a forked child inherited and leaves open until it ends


def fresh(obj):
    """``obj``, renewed in every forked child: a lock free, a container empty, a local's values gone."""
    if not (hasattr(obj, "_at_fork_reinit") or hasattr(obj, "clear")
            or isinstance(obj, threading.local)):
        raise TypeError(f"forksafe.fresh takes a lock, a container or a threading.local, "
                        f"not a {type(obj).__name__}")
    _FRESH.append(obj)
    return obj


def held(lock):
    """``lock``, taken by every fork before it forks, given back to the parent, and free in the child. Each one
    registers its own hook as it is made, so a fork takes it where its module's own hook stood: before the
    locks of modules imported earlier, such as rsi_core.nvdisasm's store lock, which a thread inside a held
    region may be waiting for."""
    if not hasattr(lock, "_at_fork_reinit"):
        raise TypeError(f"forksafe.held takes a lock, not a {type(lock).__name__}")
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(before=lock.acquire, after_in_parent=lock.release,
                            after_in_child=lock._at_fork_reinit)
    return lock


def abandon(obj) -> None:
    """In a forked child: keep ``obj``, a SQLite connection its parent opened, unused and open until the child execs or
    ends (with ``os._exit``, as above). Closing it would take SQLite's process-wide locks, and one that another thread
    of the parent held at the fork is held in the child for good."""
    _ABANDONED.append(obj)


class Owned:
    """Holds ``obj``, a SQLite connection, for the process that opened it. It closes there when the thread that opened
    it drops it. (``sqlite3`` refuses a close on another thread, whose drop leaves it to the collector.) A forked child
    abandons its copy instead. CPython drops the other threads' locals in the child before any at-fork hook runs, so a
    hook would be too late for those, and ``fresh`` then drops the forking thread's. A connection dropped without this
    is in a reference cycle: a child closes the one it inherited at a later garbage collection, where it waits for ever
    if another thread held the SQLite lock it needs at the fork. The finalizer reads the pid through a default,
    because a module's names may be gone at the process's end."""

    __slots__ = ("obj", "_pid")

    def __init__(self, obj, _getpid=os.getpid):
        self.obj = obj
        self._pid = _getpid()

    def __del__(self, _getpid=os.getpid, _keep=_ABANDONED.append):
        if _getpid() != self._pid:
            _keep(self.obj)
            return
        try:
            self.obj.close()
        except Exception:               # noqa: BLE001 - dropped on a thread sqlite3 refuses it on: the collector's
            pass


def _renew_in_child() -> None:
    for obj in _FRESH:
        if hasattr(obj, "_at_fork_reinit"):
            obj._at_fork_reinit()
        if isinstance(obj, threading.local):
            obj.__dict__.clear()
        elif hasattr(obj, "clear"):     # an event is unset as well as free
            obj.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew_in_child)
