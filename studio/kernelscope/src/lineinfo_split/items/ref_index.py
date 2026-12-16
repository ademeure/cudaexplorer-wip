"""Native ownership queries and comparison edges maintained with their publications."""
from . import reading, _selected


def item_kernel(db, kind, iid):
    """The kernel the stored item ``(kind, iid)`` is of: its own, else its owner's, transitively;
    None for no such item."""
    for _ in range(16):
        if not (isinstance(kind, str) and isinstance(iid, str)):
            return None
        row = db.execute("SELECT kernel,owner_kind,owner_id FROM pubs WHERE kind=? AND iid=?",
                         (kind, iid)).fetchone()
        if not row:
            return None
        if row[0]:
            return row[0]
        kind, iid = row[1], row[2]
    return None


def referencing(data_dir, references):
    found = set()
    with reading(data_dir) as db:
        for reference in set(references):
            found.update(db.execute("SELECT 'compare',compare_id FROM comparison_refs WHERE kind=? AND iid=?", reference))
    return sorted(found)


def removal(data_dir, refs, known=frozenset(), db=None):
    """What ``remove(refs, references=True)`` takes now, as ``{(kind, iid): (kernel, byte_size)}``:
    the items, everything they own and every comparison naming any of them. The walk stops at
    ``known`` items, whose own closures the caller already holds. ``db`` is the caller's open read of
    the store (``reading``'s), for a caller that asks many in a row."""
    if db is None:
        with reading(data_dir) as db:
            return removal(data_dir, refs, known, db)
    out = {}
    for ref in _selected(db, refs, references=True, known=known):
        row = db.execute("SELECT kernel,byte_size FROM pubs WHERE kind=? AND iid=?", ref).fetchone()
        if row is not None:                 # removed since the walk read it
            out[ref] = tuple(row)
    return out


def owned_tree(data_dir, ref):
    """``ref`` and everything it owns, as a set of ``(kind, iid)``."""
    with reading(data_dir) as db:
        return set(_selected(db, [ref]))


def mark(data_dir):
    """What a judgment of a removal reads first: the store's stamp and its newest publication, in
    one statement. The final check inside the removal's write then reads only the publications
    that came after it (``since``), not every document in the store. Heads have no rowid to mark,
    so a check that needs them (a loose payload's names, a version's) still reads them all."""
    with reading(data_dir) as db:
        return tuple(db.execute(
            "SELECT s.identity,s.generation,p.rid,p.name FROM store_state s LEFT JOIN "
            "(SELECT rowid AS rid,name FROM pubs ORDER BY rowid DESC LIMIT 1) p ON 1 "
            "WHERE s.singleton=1").fetchone())


def since(data_dir, token):
    """Where what was written after ``token`` (``mark``) starts: None when nothing at all was
    written since, else the rowid above which every publication is new, which is the mark's own
    while its row is there. Once that row has gone (replaced or removed), a new row can take its
    rowid or one below it, so nothing tells the new rows apart, and this answers 0."""
    identity, generation, rowid, name = token
    with reading(data_dir) as db:
        if tuple(db.execute("SELECT identity,generation FROM store_state WHERE singleton=1").fetchone()) \
                == (identity, generation):
            return None
        if rowid is not None and db.execute("SELECT 1 FROM pubs WHERE rowid=? AND name=?",
                                            (rowid, name)).fetchone():
            return rowid
        return 0


def touching(data_dir, after, refs):
    """Whether a publication above rowid ``after`` (``since``) is one of ``refs``, is owned by one
    or is a comparison naming one, any of which changes what a removal of ``refs`` takes. One of
    ``refs`` itself can be new because another kernel's writer, whose family the caller does not
    hold, replaced it under the same id after the judgment."""
    refs = set(refs)
    with reading(data_dir) as db:
        if any((kind, iid) in refs or (owner_kind, owner_id) in refs for kind, iid, owner_kind, owner_id
               in db.execute("SELECT kind,iid,owner_kind,owner_id FROM pubs WHERE rowid>?", (after,))):
            return True
        return any(tuple(r) in refs for r in db.execute(
            "SELECT r.kind,r.iid FROM pubs p JOIN comparison_refs r ON r.compare_id=p.iid "
            "WHERE p.kind='compare' AND p.rowid>?", (after,)))


def reaching(data_dir, refs):
    """Every item whose removal with references would take one of ``refs``: each of them, their
    owners and the items a comparison among them names, followed back as far as they go. It is
    the reverse of ``removal``, walked once for the whole set."""
    with reading(data_dir) as db:
        pending, found = [tuple(r) for r in refs], set()
        while pending:
            ref = pending.pop()
            if ref in found:
                continue
            row = db.execute("SELECT owner_kind,owner_id FROM pubs WHERE kind=? AND iid=?", ref).fetchone()
            if row is None:
                continue
            found.add(ref)
            if row[0]:
                pending.append((row[0], row[1]))
            if ref[0] == "compare":
                pending.extend(tuple(r) for r in db.execute(
                    "SELECT kind,iid FROM comparison_refs WHERE compare_id=?", (ref[1],)))
        return found


def kernel_names(data_dir, *, exact, prefixes=()):
    with reading(data_dir) as db:
        found = {name for name in exact if db.execute("SELECT 1 FROM kernels WHERE kernel=?", (name,)).fetchone()}
        for prefix in prefixes:
            found.update(r[0] for r in db.execute("SELECT kernel FROM kernels WHERE kernel>=? AND kernel<?",
                                                (prefix, prefix + '\x7f')))
        return found


def select(data_dir, kernels):
    with reading(data_dir) as db:
        refs = []
        for kernel in set(kernels):
            refs.extend(db.execute("SELECT kind,iid FROM pubs WHERE kernel=?", (kernel,)))
        selected = _selected(db, refs, references=True)
        return {ref: db.execute("SELECT * FROM pubs WHERE kind=? AND iid=?", ref).fetchone() for ref in selected}
