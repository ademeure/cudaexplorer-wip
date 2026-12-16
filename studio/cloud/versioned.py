"""Compare-and-set settings using immutable <name>:<n> revisions.
Atomic put-if-absent grants one writer each revision; losers reread and retry.
The head hint is advisory. Reads never replace a newer adopted revision.
The legacy unversioned key is revision zero; the Volume restores expired Dict
state."""
from __future__ import annotations


class Conflict(RuntimeError):
    pass


class Versioned:
    def __init__(self, store, name: str):
        self.store, self.name = store, name

    def _key(self, n: int) -> str:
        return f"{self.name}:{n}"

    def head(self):
        """(n, value) of the newest revision; (0, the legacy key or None)."""
        n = int(self.store.get(f"{self.name}_n") or 0)
        cur = self.store.get(self._key(n)) if n else None
        while n > 0 and cur is None:
            n -= 1                               # a hint written ahead of its key
            cur = self.store.get(self._key(n)) if n else None
        while (nxt := self.store.get(self._key(n + 1))) is not None:
            n, cur = n + 1, nxt                  # revisions are never deleted: walk up
        return n, (cur if n else self.store.get(self.name))

    def update(self, change, tries: int = 50):
        """Write ``change(current, its revision)`` as the next revision; on a lost
        race, re-read and apply ``change`` again (it may raise to refuse)."""
        for _ in range(tries):
            n, cur = self.head()
            new = change(cur, n)
            if self.store.put(self._key(n + 1), new, skip_if_exists=True):
                self.store.put(f"{self.name}_n", n + 1)
                return n + 1, new
        raise Conflict(f"{self.name}: {tries} concurrent writers in a row; retry")
