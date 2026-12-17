"""The event log's items: sequence bounds and oldest events read directly from canonical
publication rows, and the ``xindex`` view rendered from them (items/views.py names the renderer)."""
import json
import os

from . import reading

SEQ_KERNEL, SEQ_HEAD = "xindex", "seq"
XINDEX_SCHEMA = "lineinfo-split/xindex@1"

_SEQ = "json_extract(document,'$.meta.seq')"


def bounds(data_dir):
    with reading(data_dir) as db:
        row = db.execute(f"SELECT MAX(CASE WHEN typeof({_SEQ})='integer' THEN {_SEQ} END),"
                         "COUNT(*) FROM pubs WHERE kind='event'").fetchone()
    return row[0] or 0, row[1]


def oldest(data_dir, limit):
    if limit <= 0:
        return []
    with reading(data_dir) as db:
        return [row[0] for row in db.execute(f"SELECT iid FROM pubs WHERE kind='event' "
            f"ORDER BY CAST({_SEQ} AS INTEGER),published_ns,iid LIMIT ?", (limit,))]


def _seq_or_none(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _event_order(doc: dict) -> tuple:
    """An event item's place in the log: its ``seq``, then its publication, then its id."""
    meta = doc.get("meta") if isinstance(doc.get("meta"), dict) else {}
    return (_seq_or_none(meta.get("seq")) or 0, doc.get("published_ns") or 0, doc.get("id") or "")


def render_xindex(data_dir: str) -> bytes:
    from . import list_located
    from .views import encoding
    with encoding(data_dir,'event') as encode:
        documents = list_located(data_dir,'event')
        rows = [encode(os.path.basename(directory),
                       lambda doc=doc:json.dumps(doc['meta'],separators=(',',':')).encode('utf-8'))
                for doc,directory in sorted(documents,key=lambda row:_event_order(row[0]))]
        return b'{"schema":' + json.dumps(XINDEX_SCHEMA).encode() + b',"events":[' + b','.join(rows) + b']}'
