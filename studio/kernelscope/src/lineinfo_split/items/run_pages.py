"""Newest-first pages of canonical publications.

The ``rindex`` view lays runs out in publication order (``published_ns``, then id), and a listing
reads them newest first. A page of that listing needs only the newest ``offset + limit`` rows, so
this module streams the index's ``pubs_view`` order backwards in bounded batches instead of
listing the kind: the work is the rows read up to the page's end, never the size of the kind.
Each row comes with the document the index holds for its latest publication, the bytes a view
render lays out, so no item file is opened.
"""
from __future__ import annotations

import os
from typing import Iterator, Optional, Tuple

from . import _check_kind, reading

_BATCH = 256


def newest_first(data_dir: str, kind: str, *, batch: int = _BATCH) -> Iterator[Tuple[str, int, str]]:
    """``(id, published_ns, raw document)`` of each id's latest readable publication of ``kind``,
    newest first: by ``published_ns`` descending, then by id descending, the reverse of the order a
    view lays rows out in. A publication whose document the index marks damaged (``'{}'``) is left
    out, as a view leaves it out. Rows are read ``batch`` at a time from where the last batch
    ended, so a caller that stops after a page reads no further."""
    kind = _check_kind(kind)
    seen, cursor = set(), None
    while True:
        with reading(data_dir) as db:
            suffix, args = "", [kind]
            if cursor is not None:
                suffix = " AND (published_ns,iid,name)<(?,?,?)"
                args += list(cursor)
            rows = db.execute("SELECT iid,name,published_ns,document FROM pubs INDEXED BY pubs_page_order "
                              "WHERE kind=? AND document!='{}'" + suffix
                              + " ORDER BY published_ns DESC,iid DESC,name DESC LIMIT ?",
                              (*args, batch)).fetchall()
        for iid, name, clock, document in rows:
            if iid not in seen:
                seen.add(iid)
                yield iid, clock, document
        if len(rows) < batch:
            return
        cursor = rows[-1][2], rows[-1][0], rows[-1][1]


def count(data_dir: str, kind: str) -> int:
    """The native maintained row count (publication and removal keep owner closure)."""
    kind = _check_kind(kind)
    with reading(data_dir) as db:
        row = db.execute('SELECT total FROM kind_counts WHERE kind=?',(kind,)).fetchone()
    return int(row[0]) if row else 0


def any_published(data_dir: str, kind: str) -> bool:
    """Whether any id of ``kind`` has a readable publication: one indexed row, never a listing."""
    kind = _check_kind(kind)
    with reading(data_dir) as db:
        return db.execute("SELECT 1 FROM pubs WHERE kind=? AND document!='{}' "
                          "LIMIT 1", (kind,)).fetchone() is not None


def is_store(data_dir: str) -> bool:
    """Whether ``data_dir`` holds an item store, judged as ``views.ensure_file`` judges it: only
    then is a view file rendered from items. A data dir without one has no runs but may carry a
    plain ``rindex.json`` written by hand (a test fixture), which its readers read as a file."""
    return any(os.path.exists(os.path.join(data_dir, part))
               for part in ("format.json", "items", "heads"))


__all__ = ["any_published", "count", "is_store", "newest_first"]


_SAFE = "document"
_ARTIFACT = f"json_extract({_SAFE},'$.meta.artifact')"
_KIND = f"json_extract({_SAFE},'$.meta.kind')"
_FUNCTION = f"json_extract({_SAFE},'$.meta.function')"
_ORDINARY = f"COALESCE(json_extract({_SAFE},'$.meta.measured_from'),'')!='look'"


def newest_kind(data_dir, kernel, artifact, kind, function=None, *, plain=False):
    """The exact newest non-look run of this kind and artifact, or None.

    A positions pane asks for a fixed set of kinds, so each lookup seeks one index row instead
    of formatting every historical run. Notes can change a run's kind; callers with notes fall
    back to the merged-row path.
    """
    filters = f"kind='run' AND kernel=? AND {_ARTIFACT}=? AND {_KIND}=? AND ({_ORDINARY})=1"
    args = [kernel, artifact, kind]
    if function is not None:
        filters += f' AND {_FUNCTION}=?'
        args.append(function)
    if plain:
        from .database import _PLAIN_RUN
        filters += " AND " + _PLAIN_RUN
    source = "pubs"
    if plain:
        source += " INDEXED BY " + ("pubs_newest_plain_function_kind" if function is not None
                                    else "pubs_newest_plain_kind")
    with reading(data_dir) as db:
        row = db.execute(f'SELECT document FROM {source} WHERE {filters} '
                         'ORDER BY published_ns DESC,iid DESC LIMIT 1', args).fetchone()
    if row is None:
        return None
    import json
    return json.loads(row[0])['meta']


def kernel_has_notes(data_dir, kernel):
    with reading(data_dir) as db:
        return db.execute("SELECT 1 FROM pubs INDEXED BY pubs_kernel_time WHERE kind='runnote' "
                          "AND kernel=? LIMIT 1", (kernel,)).fetchone() is not None


def window_start(data_dir, limit):
    """Publication-order boundary of the newest bounded run window, without decoding its rows."""
    if limit <= 0:
        return None
    with reading(data_dir) as db:
        row = db.execute("SELECT published_ns,iid FROM pubs INDEXED BY pubs_page_order "
                         "WHERE kind='run' AND document!='{}' "
                         "ORDER BY published_ns DESC,iid DESC,name DESC LIMIT 1 OFFSET ?",
                         (limit - 1,)).fetchone()
    return tuple(row) if row is not None else None
