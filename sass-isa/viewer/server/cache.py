"""The viewer's two cache shapes (VIEWER plan P2). LRU: a bounded OrderedDict (count and/or byte
budget, optional TTL, on_evict). FileMemo: path -> value, recomputed when (device, inode, size,
mtime_ns, ctime_ns) changes, so same-second replaces and mtime rollbacks are seen. Remaining
dicts in the State classes are state, not caches."""
from __future__ import annotations

import collections
import os
import threading
import time

from rsi_core.arches import ALL_ARCHS

_MISS = object()


def stat_identity(st) -> tuple:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def path_identity(path: str) -> tuple:
    """stat_identity of the file at `path`; raises OSError like os.stat."""
    return stat_identity(os.stat(path))


def file_identity(path: "str | None") -> "tuple | None":
    """The file's identity, or None (no path, or no stat)."""
    if not path:
        return None
    try:
        return stat_identity(os.stat(path))
    except OSError:
        return None


# The bound of a memo keyed by arch: more entries than the fleet has arches, so it never drops one
# in use, and a bound all the same (every viewer memo has one: tests/test_viewer_memory.py).
PER_ARCH = 4 * len(ALL_ARCHS)


class LRU(collections.OrderedDict):
    """Bounded (maxsize; None = unbounded) LRU map. `ttl`: older entries miss and drop.
    `weigh`/`maxweight`: oldest leave while over budget, the newest always stays. on_evict(key,
    value) runs under the lock for bound drops only. A key `keep(key)` names is never dropped for
    the bound, which then waits until it may drop it."""

    def __init__(self, maxsize: "int | None" = None, ttl: "float | None" = None,
                 *, on_evict=None, weigh=None, maxweight: "int | None" = None, keep=None):
        super().__init__()
        self.maxsize, self.ttl = maxsize, ttl
        self.on_evict, self.weigh, self.maxweight, self.keep = on_evict, weigh, maxweight, keep
        self.weight = 0
        self.lock = threading.RLock()
        self._born: dict = {}

    def lookup(self, key, default=None):
        with self.lock:
            if key not in self:
                return default
            if self.ttl is not None and time.monotonic() - self._born.get(key, 0.0) > self.ttl:
                self.pop(key, None)
                return default
            self.move_to_end(key)
            return self[key]

    def __setitem__(self, key, value):
        with self.lock:
            if self.weigh is not None:
                if key in self:
                    self.weight -= self.weigh(self[key])
                self.weight += self.weigh(value)
            super().__setitem__(key, value)
            # `memo[k] = v` is a use and holds the bound as put() does: the key is the newest, so
            # the trim never drops it
            super().move_to_end(key)
            self.trim()

    def move_to_end(self, key, last=True):
        """As OrderedDict's, but a key another thread dropped since its reader's get() is left
        dropped: the reader keeps the value it got."""
        with self.lock:
            if key in self:
                super().move_to_end(key, last)

    def __delitem__(self, key):
        with self.lock:
            if self.weigh is not None and key in self:
                self.weight -= self.weigh(self[key])
            super().__delitem__(key)
            self._born.pop(key, None)

    def pop(self, key, *default):
        with self.lock:
            if key in self:
                value = self[key]
                del self[key]
                return value
            if default:
                return default[0]
            raise KeyError(key)

    def popitem(self, last=True):
        with self.lock:
            key = next(reversed(self)) if last else next(iter(self))
            return key, self.pop(key)

    def put(self, key, value):
        with self.lock:
            self[key] = value
            self.move_to_end(key)
            if self.ttl is not None:
                self._born[key] = time.monotonic()
            self.trim()
        return value

    def trim(self):
        """Drop the oldest entries `keep` does not name until the bound holds."""
        with self.lock:
            while self and ((self.maxsize is not None and len(self) > self.maxsize)
                            or (self.maxweight is not None and len(self) > 1
                                and self.weight > self.maxweight)):
                if self.keep is None:
                    old, value = self.popitem(last=False)
                else:
                    # the newest stays too, as it does under a byte budget
                    old = next((k for k in list(self)[:-1] if not self.keep(k)), _MISS)
                    if old is _MISS:
                        return
                    value = self.pop(old)
                if self.on_evict is not None:
                    self.on_evict(old, value)

    def get_or_compute(self, key, compute):
        """The cached value, or compute() stored; compute runs unlocked, so cold keys may compute
        twice (last wins)."""
        hit = self.lookup(key, _MISS)
        if hit is not _MISS:
            return hit
        return self.put(key, compute())

    def clear(self):
        with self.lock:
            super().clear()
            self._born.clear()
            self.weight = 0


class FileMemo:
    """path -> load(path), reloaded on identity change; an unstat-able file loads every time,
    uncached."""

    def __init__(self, maxsize: "int | None" = None):
        self._lru = LRU(maxsize)

    def get(self, path: str, load):
        ident = file_identity(path)
        if ident is None:
            return load(path)
        hit = self._lru.lookup(path)
        if hit is not None and hit[0] == ident:
            return hit[1]
        value = load(path)
        self._lru.put(path, (ident, value))
        return value

    def clear(self):
        self._lru.clear()
