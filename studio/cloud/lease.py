"""Single-writer fencing using immutable lease:<n> grants and atomic put-if-absent.
The hint may lag or lead; grant keys are authoritative and never deleted.
A newer grant permanently fences its predecessor. Writes require a fresh
heartbeat;
beats and release serialize so a late beat cannot undo release."""
from __future__ import annotations

import threading
import time

class LeaseLost(RuntimeError):
    pass


class Lease:
    def __init__(self, store, me: str, stale_s: float = 45.0, clock=time.time,
                 fresh_s: float = 25.0):
        self.store, self.me, self.stale_s, self.clock = store, me, stale_s, clock
        self.fresh_s = fresh_s
        self.n = None
        self.last_beat = None
        self.predecessor = None
        self.extra = {}
        # Serialize beats and release; a late beat must not resurrect a released lease.
        self._write_lock = threading.Lock()
        self.released = False

    def _key(self, n: int) -> str:
        return f"lease:{n}"

    def head(self):
        """(n, record) of the newest grant; (0, None) when there is none."""
        n = int(self.store.get("lease_n") or 0)
        while n > 0 and self.store.get(self._key(n)) is None:
            n -= 1                               # a hint written ahead of its key
        while self.store.get(self._key(n + 1)) is not None:
            n += 1                               # grants are never deleted: walk up
        return n, (self.store.get(self._key(n)) if n else None)

    def free(self, rec) -> bool:
        return rec is None or rec.get("released") or self.clock() - rec.get("ts", 0) > self.stale_s

    def try_acquire(self) -> "str | None":
        """Take the lease if it is free: None on success, else who holds it."""
        n, rec = self.head()
        if rec is not None and rec.get("holder") == self.me and not rec.get("released"):
            self.n, self.last_beat = n, self.clock()
            return None
        if not self.free(rec):
            return rec.get("holder", "?")
        if self.store.put(self._key(n + 1), {"holder": self.me, "ts": self.clock()},
                          skip_if_exists=True):
            self.predecessor = (n, rec)
            self.n = n + 1
            self.last_beat = self.clock()
            self.store.put("lease_n", self.n)
            return None
        return "a concurrent starter"

    def acquire(self, wait_s: float = 120.0, sleep=time.sleep) -> None:
        end = self.clock() + wait_s
        while True:
            holder = self.try_acquire()
            if holder is None:
                return
            if self.clock() > end:
                raise LeaseLost(f"the data Volume is held by {holder}; not starting a "
                                "second writer")
            sleep(1.0)

    def lost(self) -> bool:
        """A newer grant exists: this holder is fenced for good."""
        return self.n is None or self.store.get(self._key(self.n + 1)) is not None

    def fresh(self) -> bool:
        """The last heartbeat landed within fresh_s (a late beat is not a
        loss: writes wait for the next one)."""
        return self.last_beat is not None and self.clock() - self.last_beat <= self.fresh_s

    def still_held(self) -> bool:
        """No newer grant (lease:<n+1>), and the last heartbeat landed within
        fresh_s: a holder whose beats stopped landing may already look
        stale to the others."""
        return (self.n is not None and self.last_beat is not None
                and self.clock() - self.last_beat <= self.fresh_s
                and self.store.get(self._key(self.n + 1)) is None)

    def beat(self) -> bool:
        """Renew; False (and nothing written) once the lease is lost or released."""
        with self._write_lock:
            if self.released or self.n is None or self.store.get(self._key(self.n + 1)) is not None:
                return False
            now = self.clock()
            self.store.put(self._key(self.n), {**self._extras(), "holder": self.me, "ts": now})
            self.last_beat = now
            return True

    def release(self, note: "dict | None" = None) -> None:
        """Mark the grant released, with ``note`` (and ``extra``) beside it;
        after a beat in flight lands, and no beat after it."""
        with self._write_lock:
            if self.still_held():
                self.store.put(self._key(self.n), {**self._extras(), **self._extras(note or {}),
                                                   "holder": self.me, "ts": self.clock(),
                                                   "released": True})
            self.released = True

    # Caller extras cannot override fencing record fields.
    OWN = ("holder", "ts", "released")

    def _extras(self, d: "dict | None" = None) -> dict:
        d = self.extra if d is None else d
        return {k: v for k, v in (d or {}).items() if k not in self.OWN}
