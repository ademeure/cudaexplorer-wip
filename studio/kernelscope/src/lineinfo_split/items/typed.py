"""Capture and comparison selectors over canonical publication rows."""
from __future__ import annotations
import json
import os
from . import ItemError, reading


def located(data_dir, kind, typ, *, kernel=None, role=None):
    """Live ``(document, publication directory)`` rows matching these selectors, oldest first.

    No unrelated item document is decoded. A replacement between the indexed selection and its
    point read is checked again against the selectors, and the returned nonce names exactly the
    publication that the caller judged.
    """
    if kind not in ('capture', 'compare'):
        raise ItemError('bad_item_kind', 'a typed capture read needs capture or compare items')
    sql = "SELECT document,name FROM pubs WHERE kind=? AND json_extract(document,'$.meta.type')=?"
    args = [kind, typ]
    if role is not None:
        sql += " AND json_extract(document,'$.meta.role')=?"
        args.append(role)
    if kernel is not None:
        sql += ' AND kernel=?'
        args.append(kernel)
    with reading(data_dir) as db:
        rows = db.execute(sql + ' ORDER BY published_ns,iid', args).fetchall()
    return [(json.loads(raw), os.path.join(data_dir,'items',kind,name)) for raw,name in rows]
