"""Named history queries over the authoritative item documents.

SQLite maintains ordinary indexes on these JSON expressions. No parallel key tables,
triggers, schema producers or rebuilds stand between a publication and its reader.
"""
from __future__ import annotations
import collections
import json
import os
import threading
from rsi_core import forksafe
from . import reading
from .database import _file_ident, filename

_RUN_PATHS = {'vid': ('version_id','measured_version_id'), 'sha': ('cubin_sha256',),
              'artifact': ('artifact',)}
_EVENT_PATHS = {'vid': ('version_id',), 'parent': ('parent_event_id',),
                'merged': ('merged_from',), 'event_name': ('name',)}


def _targets(data_dir, kinds, key_kind, keys):
    keys = sorted({value for value in keys if isinstance(value, str) and value})
    if not keys:
        return set()
    out = set()
    with reading(data_dir) as db:
        for kind in kinds:
            fields = (_RUN_PATHS if kind in ('run','runnote') else _EVENT_PATHS).get(key_kind, ())
            base = '$.meta.fields.' if kind == 'runnote' else '$.meta.'
            for field in fields:
                target = 'owner_id' if kind == 'runnote' else 'iid'
                out.update(row[0] for row in db.execute(
                    f"SELECT {target} FROM pubs WHERE kind=? AND json_extract(document,'{base + field}') "
                    "IN (SELECT value FROM json_each(?))", (kind, json.dumps(keys))))
    return out


def runs_naming(data_dir, vids=(), shas=()):
    return _targets(data_dir, ('run','runnote'), 'vid', vids) | _targets(data_dir, ('run','runnote'), 'sha', shas)


def children_of_many(data_dir, event_ids):
    return _targets(data_dir, ('event',), 'parent', event_ids)


def versions_for_artifacts(data_dir, names, *, state=False):
    names = sorted({name for name in names if isinstance(name,str)})
    if not names:
        return set()
    with reading(data_dir) as db:
        # A version's canonical kernel is its root owner, including focus/ref lanes.
        return {row[0] for row in db.execute("SELECT iid FROM pubs WHERE kind='version' "
                "AND kernel IN (SELECT value FROM json_each(?))", (json.dumps(names),))}


def versions_with_cubin(data_dir, kernel, sha):
    """The content ids of kernel ``kernel``'s versions whose cubin is the bytes ``sha`` names, read through the
    pubs_version_sha index, so the cost is the matches and never the kernel's whole history."""
    if not (isinstance(kernel, str) and isinstance(sha, str)):
        return set()
    with reading(data_dir) as db:
        return {row[0] for row in db.execute(
            "SELECT json_extract(document,'$.meta.id') FROM pubs WHERE kind='version' "
            "AND json_extract(document,'$.meta.hashes.cubin_sha256')=? AND kernel=?", (sha, kernel))
            if isinstance(row[0], str)}


def instances_of(data_dir, vids):
    out = set()
    with reading(data_dir) as db:
        for vid in set(vids):
            if isinstance(vid,str):
                out.update(row[0] for row in db.execute("SELECT iid FROM pubs WHERE kind='version' AND iid=? UNION ALL "
                    "SELECT iid FROM pubs WHERE kind='version' AND iid>=? AND iid<?", (vid, vid+'.', vid+'/')))
    return out


def events_of_versions(data_dir, vids):
    return _targets(data_dir, ('event',), 'vid', vids)


def events_for_names(data_dir, names):
    return _targets(data_dir, ('event',), 'event_name', names)


def runs_for_artifacts(data_dir, names):
    return _targets(data_dir, ('run','runnote'), 'artifact', names)


# The selected set drives each recursive step, because SQLite keeps the left table of a CROSS JOIN
# outside, so a step searches the merged_from index and the primary key instead of every event.
# Both steps name their index, because statistics could bring the scan back: after an ANALYZE of
# a store with no merges the planner scanned for the edge step (392 ms against 0.7 ms on 2,000
# events), and after one taken while the store held one event it scanned for the primary-key
# step. Every prepare lays the first index under its name (items/database.py:_reconcile), and the
# second is the primary key's own.
_MERGE_CLOSURE = ("WITH RECURSIVE selected(iid) AS "
    "(SELECT value FROM json_each(?) UNION SELECT p.iid FROM selected s CROSS JOIN pubs p "
    "INDEXED BY pubs_meta_merged_from ON json_extract(p.document,'$.meta.merged_from')=s.iid WHERE p.kind='event' "
    "UNION SELECT json_extract(p.document,'$.meta.merged_from') FROM selected s CROSS JOIN pubs p "
    "INDEXED BY sqlite_autoindex_pubs_1 ON p.iid=s.iid WHERE p.kind='event' AND json_type(p.document,'$.meta.merged_from')='text') "
    "SELECT iid FROM selected")


def merge_closure(data_dir, event_ids):
    selected = {iid for iid in event_ids if isinstance(iid,str) and iid}
    with reading(data_dir) as db:
        return {row[0] for row in db.execute(_MERGE_CLOSURE, (json.dumps(sorted(selected)),))}


# What a person or an agent wrote, per version: the source for a version compiled from it (a plain
# build, a variant, inline SASS, whose edit lives in the source), and the cubin for one edited below it
# (a SASS text edit or patch, a length edit, an import). A rebuild of the same source keeps the key.
_FROM_SOURCE = ("source-build", "variant", "inline-sass")
_J = "json_extract(document,'$.%s')"
_FIELDS = ("meta.lineage.kind", "meta.hashes.source_sha256", "meta.hashes.cubin_sha256", "meta.compile.ptxas_opt",
           "meta.origin.kind", "meta.origin.parent_version_id", "meta.lineage.parent_id")
# A version's time is its descriptor's ``created_at``, stamped when the build made it. The item's
# ``created_ns`` is not: a pack import restamps it, and retention's log keeps only the descriptor.
_VERSIONS = ("SELECT kernel,iid," + _J % "meta.created_at" + "," + ",".join(_J % f for f in _FIELDS)
             + " FROM pubs WHERE kind='version' AND kernel IS NOT NULL")
# A version retention removed: its ``thinned`` log item, ``<version item id>.<run>``, keeps the version's
# descriptor, so its content and time stay in the history (retention.py ``_remove``).
_THINNED = ("SELECT kernel,iid," + _J % "meta.version.created_at" + ","
            + ",".join(_J % f.replace("meta.", "meta.version.", 1) for f in _FIELDS)
            + " FROM pubs WHERE kind='thinned' AND kernel IS NOT NULL")


def _iso_ns(text):
    """An ISO ``created_at`` ("2026-10-16T05:40:19Z") as epoch nanoseconds, or None."""
    import datetime
    try:
        return int(datetime.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()) * 10 ** 9
    except (AttributeError, TypeError, ValueError):
        return None

def _wrote(lineage, source, cubin, ptxas):
    if lineage == "variant":       # the variants CLI records its first build as a plain one, the serve as a variant
        lineage = "source-build"
    return (lineage, source, ptxas) if lineage in _FROM_SOURCE else (lineage, cubin)


def kernel_times(data_dir):
    """``{kernel: {"created_ns"?, "modified_ns"?}}`` for every kernel with a version, each key only when known.

    Both dates come from versions' ``created_at`` (whole seconds, as nanoseconds), a version retention
    removed included (its ``thinned`` log keeps its descriptor), so a run, a checkout or a migration (which rewrote only
    ``published_ns``) never moves them. ``created_ns`` is the first version's, known only when that
    version starts the kernel's history (no parent, or a parent still stored, as a copy's is) rather than
    being what retention left. ``modified_ns`` is the newest version whose content (``_wrote``) the kernel
    never had before, so a rebuild of the same source (a recompile, a toolchain upgrade's, another GPU's)
    never counts. A date may be older than the last change, never newer: an edit outside the main file
    (its cubin also changes with the build directory and the compiler's patch release, so it cannot tell)
    and a return to content the kernel had (which reuses the old version) are not seen. A version a copy
    made (a carry-over, or an instance whose id holds a dot) and a version whose parent is gone (its content
    may have come with that parent) are dated by something other than the edit, so they date nothing: a kernel that starts with one has no known
    creation, and one whose newest content came with one has no known modification.

    The answer is kept per store while the store's file, its incarnation and its generation (which every
    publication and removal bumps, ``store_state``) are what they were, so a picker listing on an
    unchanged store reads no versions.
    """
    with reading(data_dir) as db:
        nested = db.in_transaction
        if not nested:
            db.execute("BEGIN")             # the token and the rows from one snapshot
        try:
            # What the answer read, as the store itself names it (root CLAUDE.md's cache rule): the
            # incarnation and generation, which every write to pubs bumps (items/database.py), the
            # file's device and inode for a store laid anew or restored by rename, and the newest
            # row's rowid and name (a fresh uuid each), so a backup copied over the file in place,
            # whose later writes can climb back to a kept generation, is another store.
            # A caller's own open transaction may roll back, so what it reads is never kept.
            token = None if nested else (_file_ident(filename(data_dir)),) + tuple(db.execute(
                "SELECT s.identity,s.generation,p.rid,p.name FROM store_state s LEFT JOIN "
                "(SELECT rowid AS rid,name FROM pubs ORDER BY rowid DESC LIMIT 1) p ON 1 "
                "WHERE s.singleton=1").fetchone())
            key = os.path.realpath(data_dir)
            with _TIMES_LOCK:
                hit = _TIMES.get(key)
                if hit is not None and token is not None and hit[0] == token:
                    _TIMES.move_to_end(key)
                    return {kernel: dict(times) for kernel, times in hit[1].items()}
            rows = db.execute(_VERSIONS).fetchall()
            rows += [(k, iid.rsplit('.', 1)[0]) + tuple(rest) for k, iid, *rest in db.execute(_THINNED).fetchall()]
        finally:
            if not nested:
                db.rollback()
    out = _times(rows)
    if token is not None and token[0] is not None:
        with _TIMES_LOCK:
            _TIMES[key] = token, {kernel: dict(times) for kernel, times in out.items()}
            _TIMES.move_to_end(key)
            while len(_TIMES) > _TIMES_KEEP:
                _TIMES.popitem(last=False)
    return out


# kernel_times' answers, per store path: ``(token, answer)``, the few stores a process lists
# both fresh in a forked child, so a fork while another thread holds the lock never blocks it
_TIMES = forksafe.fresh(collections.OrderedDict())
_TIMES_LOCK, _TIMES_KEEP = forksafe.fresh(threading.Lock()), 8


def _times(rows):
    versions = sorted(((k, iid, _iso_ns(at)) + tuple(rest) for k, iid, at, *rest in rows),
                      key=lambda r: (r[0], r[2] or 0, r[1]))
    stored = {row[1] for row in versions}
    out, seen = {}, {}
    for kernel, iid, ns, lineage, source, cubin, ptxas, origin, parent, edited_from in versions:
        key = _wrote(lineage, source, cubin, ptxas)
        parent = parent or edited_from
        # a copy's version, or one whose parent retention took (its content may have come with that parent)
        when = (ns if type(ns) is int and ns > 0 and origin != 'carry-over' and '.' not in iid
                and (parent is None or parent in stored) else None)
        times = out.get(kernel)
        if times is None:
            times = out[kernel] = {}
            seen[kernel] = set()
            if when is not None:
                times['created_ns'] = when
        if key not in seen[kernel]:
            seen[kernel].add(key)
            if when is None:
                times.pop('modified_ns', None)          # unknown, until a later dated change
            else:
                times['modified_ns'] = when
    return out
