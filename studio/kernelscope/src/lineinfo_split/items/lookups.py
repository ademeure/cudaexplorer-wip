"""Direct, bounded reads of authoritative item rows."""
from __future__ import annotations

import json
from typing import Iterator, List, Optional

from . import ItemError, KINDS
from .database import connection

_ID_CEILING = "\x7f"


def _kind(kind):
    if kind not in KINDS:
        raise ItemError("bad_item_kind", f"Unknown item kind: {kind!r}.")
    return kind


def _selected(data_dir, sql, values):
    """Decode matching rows once; ownership and deletion are committed with those rows."""
    with connection(data_dir) as db:
        rows = db.execute(sql + " ORDER BY p.published_ns,p.iid", values).fetchall()
    try:
        return [json.loads(raw) for (raw,) in rows]
    except (TypeError, ValueError) as exc:
        raise ItemError("store_corrupt", "An authoritative item row is not JSON.") from exc


def ids_with_prefix(data_dir: str, kind: str, prefix: str, *, after: Optional[str] = None,
                    batch: int = 256, rows=None) -> Iterator[str]:
    """Yield matching IDs in order, fetching only the batches the caller consumes. ``rows`` is a
    :class:`Prefetched` that answers for a prefix it read."""
    kind = _kind(kind)
    if rows is not None and after is None and rows.has_prefix(kind, prefix):
        yield from rows.ids(kind, prefix)
        return
    cursor = after
    while True:
        predicate = "iid>=? AND iid<?" if cursor is None else "iid>? AND iid<?"
        with connection(data_dir) as db:
            found = db.execute(
                "SELECT iid FROM pubs WHERE kind=? AND " + predicate + " ORDER BY iid LIMIT ?",
                (kind, prefix if cursor is None else cursor, prefix + _ID_CEILING, batch)).fetchall()
        yield from (iid for (iid,) in found)
        if len(found) < batch:
            return
        cursor = found[-1][0]


def listed_documents(data_dir, kind, ids, rows=None) -> List[dict]:
    """Return selected current documents in publication order, without item-file reads. ``rows`` is
    a :class:`Prefetched` that answers when it read every one of ``ids``."""
    kind = _kind(kind)
    wanted = sorted({iid for iid in ids if isinstance(iid, str)})
    if not wanted:
        return []
    if rows is not None and all(rows.covers(kind, iid) for iid in wanted):
        return rows.documents(kind, wanted)
    return _selected(data_dir, "SELECT p.document FROM json_each(?) AS wanted CROSS JOIN pubs AS p "
                     "ON p.kind=? AND p.iid=wanted.value", [json.dumps(wanted), kind])


def owned_documents(data_dir: str, kind: str, owner_kind: str, owner_ids) -> List[dict]:
    """Read the selected owners' children together, including each child's current nonce."""
    kind, owner_kind = _kind(kind), _kind(owner_kind)
    wanted = sorted({iid for iid in owner_ids if isinstance(iid, str)})
    if not wanted:
        return []
    return _selected(data_dir, "SELECT p.document FROM json_each(?) AS wanted "
                     "CROSS JOIN pubs AS p INDEXED BY pubs_owner "
                     "ON p.owner_kind=? AND p.owner_id=wanted.value WHERE p.kind=?",
                     [json.dumps(wanted), owner_kind, kind])


class Prefetched:
    """Rows of one answer read in bulk, for the readers that take ``rows=`` (items.get, locate,
    path and resolve, heads.read, ids_with_prefix and listed_documents) to answer from in place of
    one store round trip each. A row outside what was read is read from the store, so a reader
    answers the same with these rows or without them. Read and use them inside one read snapshot."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self._heads = {}          # head name -> {kernel: document text}, for the kernels read
        self._pubs = {}           # kind -> {iid: (publication name, published_ns, document text)}
        self._ids = {}            # kind -> {id prefix read: the ids in its range, in order}
        self._lengths = {}        # kind -> the lengths of those prefixes

    def read_heads(self, name: str, kernels) -> None:
        """Read head ``name`` of every one of ``kernels`` in one query."""
        from . import heads
        wanted = sorted(set(kernels))
        for kernel in wanted:
            heads._check(kernel, name)
        from . import reading       # a directory with no store reads as an empty one
        with reading(self.data_dir) as db:
            found = dict(db.execute("SELECT h.kernel,h.document FROM json_each(?) AS wanted "
                                    "CROSS JOIN heads AS h ON h.kernel=wanted.value AND h.name=?",
                                    (json.dumps(wanted), name)).fetchall())
        self._heads.setdefault(name, {}).update({kernel: found.get(kernel) for kernel in wanted})

    def read_prefixes(self, kind: str, prefixes) -> None:
        """Read every ``kind`` row whose id one of ``prefixes`` starts, as ids_with_prefix ranges
        them, in one query."""
        kind = _kind(kind)
        wanted = sorted({p for p in prefixes if isinstance(p, str) and p})
        from . import reading       # a directory with no store reads as an empty one
        with reading(self.data_dir) as db:
            found = db.execute("SELECT wanted.value,p.iid,p.name,p.published_ns,p.document FROM json_each(?) "
                               "AS wanted CROSS JOIN pubs AS p ON p.kind=? AND p.iid>=wanted.value "
                               "AND p.iid<wanted.value||? ORDER BY wanted.value,p.iid",
                               (json.dumps(wanted), kind, _ID_CEILING)).fetchall()
        pubs, ids = self._pubs.setdefault(kind, {}), self._ids.setdefault(kind, {})
        for prefix in wanted:
            ids[prefix] = []
        for prefix, iid, name, ns, doc in found:
            pubs[iid] = (name, ns, doc)
            ids[prefix].append(iid)
        self._lengths.setdefault(kind, set()).update(len(p) for p in wanted)

    def has_prefix(self, kind: str, prefix: str) -> bool:
        return prefix in self._ids.get(kind, ())

    def covers(self, kind: str, iid: str) -> bool:
        """Whether a read prefix's range holds ``iid``, so its row, or its absence, was read."""
        read = self._ids.get(kind, ())
        return any(iid[:n] in read for n in self._lengths.get(kind, ()))

    def row(self, kind: str, iid: str):
        """``(publication name, document text)`` as items._row reads it, or None."""
        if not self.covers(kind, iid):
            from . import _row
            return _row(self.data_dir, kind, iid)
        found = self._pubs[kind].get(iid)
        return (found[0], found[2]) if found else None

    def head(self, kernel: str, name: str) -> dict:
        """The head's document as heads.read reads it."""
        read = self._heads.get(name, {})
        if kernel not in read:
            from . import heads
            return heads.read(self.data_dir, kernel, name)
        return json.loads(read[kernel]) if read[kernel] else {}

    def ids(self, kind: str, prefix: str) -> List[str]:
        return list(self._ids[kind][prefix])

    def documents(self, kind: str, ids) -> List[dict]:
        pubs = self._pubs.get(kind, {})
        found = sorted((pubs[iid][1], iid) for iid in ids if iid in pubs)
        try:
            return [json.loads(pubs[iid][2]) for _ns, iid in found]
        except (TypeError, ValueError) as exc:
            raise ItemError("store_corrupt", "An authoritative item row is not JSON.") from exc


__all__ = ["ids_with_prefix", "owned_documents", "listed_documents", "Prefetched"]
