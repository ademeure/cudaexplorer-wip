"""Zero-mutation transactional wrapper for KernelDoc and parallel program lists."""
from __future__ import annotations

from typing import Optional, Sequence

from kerneltools.sassedit.ir import KernelDoc


class EditTxn:
    """Atomic edit transaction that rolls back on any exception or refusal.

    Use ``with EditTxn(doc) as work:`` to mutate a working copy of ``doc``; on clean exit the
    changes commit into ``doc`` in place, and on any exception ``doc`` remains untouched.
    ``EditTxn.on_lists(words, origins, attrs)`` wraps legacy parallel lists the same way.
    """

    def __init__(
        self,
        doc: Optional[KernelDoc] = None,
        *,
        lists: Optional[tuple[list[int], list[str], list[str]]] = None,
        decoded: Optional[Sequence[Optional[str]]] = None,
    ) -> None:
        if doc is None and lists is None:
            raise ValueError("EditTxn requires either a KernelDoc or parallel lists")
        self._target_doc = doc
        self._lists = lists
        if doc is not None:
            self._work = doc.clone()
        else:
            words, origins, attrs = lists  # type: ignore[misc]
            self._work = KernelDoc.from_lists(words, origins, attrs, decoded=decoded)
        self._committed = False
        self._rolled_back = False

    @classmethod
    def on_lists(
        cls,
        words: list[int],
        origins: list[str],
        attrs: list[str],
        *,
        decoded: Optional[Sequence[Optional[str]]] = None,
    ) -> "EditTxn":
        return cls(lists=(words, origins, attrs), decoded=decoded)

    @property
    def doc(self) -> KernelDoc:
        return self._work

    def commit(self) -> KernelDoc:
        if self._rolled_back:
            raise RuntimeError("cannot commit a rolled-back EditTxn")
        if self._committed:
            return self._work
        if self._target_doc is not None:
            self._target_doc.rows[:] = self._work.rows
            self._target_doc.labels = dict(self._work.labels)
            self._target_doc.source_meta = dict(self._work.source_meta)
            self._target_doc._next_id = self._work._next_id
        if self._lists is not None:
            words, origins, attrs = self._lists
            self._work.write_into_lists(words, origins, attrs)
        self._committed = True
        return self._work

    def rollback(self) -> None:
        self._rolled_back = True

    def __enter__(self) -> KernelDoc:
        return self._work

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None and not self._rolled_back:
            self.commit()
        else:
            self._rolled_back = True
