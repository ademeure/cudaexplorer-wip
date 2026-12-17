"""Retention's selected fields from canonical publication rows.

Each reader reads the whole store, or with a scope only the rows that scope can concern (the owner's free judges a
batch of versions inside its store write so, serve/space.py:_versions_stay). A scoped read may come through a
prefilter on the raw document text, which can only let more rows through to the exact rule than reach it unscoped,
never fewer: every rule below still runs on each row it lets through."""
import json
from . import reading, list_items


def versions(data_dir, iids=None):
    """Every version's document with its stored size, oldest publication first; only the item ids ``iids`` when
    given."""
    sql, args = "SELECT document,byte_size FROM pubs WHERE kind='version'", ()
    if iids is not None:
        sql, args = sql + " AND iid IN (SELECT value FROM json_each(?))", (json.dumps(sorted(iids)),)
    with reading(data_dir) as db:
        return [{**json.loads(raw), 'byte_size': size} for raw, size in db.execute(sql + " ORDER BY published_ns,iid",
                                                                                     args)]


def runs(data_dir, names=None):
    """Every run's document with its meta compact (:func:`_compact_meta`), oldest publication first. With ``names``
    (version ids and instance ids), only the runs whose own or measured version is one of them or that have sides,
    the only runs :func:`references` can find one of them in."""
    if names is None:
        docs = list_items(data_dir, 'run')
    else:
        names = json.dumps(sorted(names))
        with reading(data_dir) as db:
            # the two indexed fields (items/database.py: pubs_meta_version_id, pubs_meta_measured_version_id) and
            # a prefilter on the raw text for the sides, which only widens
            docs = [json.loads(raw) for (raw,) in db.execute(
                "SELECT document FROM pubs WHERE kind='run' AND iid IN ("
                " SELECT iid FROM pubs WHERE kind='run' AND json_extract(document,'$.meta.version_id') IN"
                " (SELECT value FROM json_each(:n))"
                " UNION SELECT iid FROM pubs WHERE kind='run' AND json_extract(document,'$.meta.measured_version_id')"
                " IN (SELECT value FROM json_each(:n))"
                " UNION SELECT iid FROM pubs WHERE kind='run' AND instr(document,'\"sides\"')>0)"
                " ORDER BY published_ns,iid", {"n": names})]
    return [{**doc, 'meta': _compact_meta(doc['meta'])} for doc in docs]


def references(meta):
    """``(version ids, carries a verdict)`` of a run's meta, whole or compact: the row and measured
    versions of the run and of each side, and whether its row carries an acceptance or a review."""
    meta = meta if isinstance(meta, dict) else {}
    sides = meta.get('sides') if isinstance(meta.get('sides'), dict) else {}
    holders = [meta] + [side for side in sides.values() if isinstance(side, dict)]
    refs = tuple(value for holder in holders for field in ('version_id','measured_version_id')
                 for value in [holder.get(field)] if isinstance(value,str))
    return refs, meta.get('acceptance') is not None or meta.get('review') is not None


def run_references(data_dir, names=None):
    """``(run id, kernel, version ids, carries a verdict)`` of every run, or of those :func:`runs` reads for
    ``names``."""
    for doc in runs(data_dir, names):
        refs, carries = references(doc['meta'])
        yield doc['id'], doc.get('kernel'), refs, carries


def note_evidence(data_dir, runs=None):
    """The runs a note gives an acceptance or a review, of every run or of the run ids ``runs`` only."""
    sql, args = ("SELECT owner_id FROM pubs WHERE kind='runnote' AND owner_kind='run' "
                 "AND (json_type(document,'$.meta.fields.acceptance') NOT IN ('null') "
                 "OR json_type(document,'$.meta.fields.review') NOT IN ('null'))"), ()
    if runs is not None:
        sql, args = sql + " AND owner_id IN (SELECT value FROM json_each(?))", (json.dumps(sorted(runs)),)
    with reading(data_dir) as db:
        return {row[0] for row in db.execute(sql, args)}


def _compact_meta(meta) -> dict:
    meta = meta if isinstance(meta, dict) else {}
    out = {key: meta.get(key) for key in ("version_id", "measured_version_id")
           if isinstance(meta.get(key), str)}
    if meta.get("acceptance") is not None or meta.get("review") is not None:
        out["acceptance"] = True
    sides = meta.get("sides")
    if isinstance(sides, dict):
        out["sides"] = {str(i): {key: side.get(key) for key in ("version_id", "measured_version_id")
                                 if isinstance(side.get(key), str)}
                        for i, side in enumerate(sides.values()) if isinstance(side, dict)}
    return out
