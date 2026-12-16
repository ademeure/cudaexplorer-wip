"""Bookmark candidates read from the actual positions heads."""
import contextlib
import json
import threading
from . import reading
from ..marks import KIND, SHARED_ACTOR, _clean

# the positions heads' bookmarks read once inside one store write (read_once), for this thread only
_write = threading.local()


@contextlib.contextmanager
def read_once():
    """Inside one store write (items.held, serve/space.py:_in_write): every :func:`selected` of this thread reads the
    positions heads' bookmarks once and answers from that read until the write ends, when it is dropped. That is
    exact, because no other writer can change a head while the write is held; it is never kept across writes."""
    before = getattr(_write, "heads", None)
    _write.heads = []
    try:
        yield
    finally:
        _write.heads = before


def _starring(db) -> list:
    """``[(kernel, its bookmarks as JSON text)]`` of every positions head that has any: sqlite keeps the heads whose
    text holds the key ``"bookmarks"`` and takes out only that object, so no undo list is parsed in Python. The
    prefilter can only widen, because the heads are written by items/database.py:encode (json.dumps, ASCII), which
    never escapes a letter of the key."""
    memo = getattr(_write, "heads", None)
    if memo:
        return memo[0]
    got = db.execute("SELECT kernel,json_extract(document,?) FROM heads WHERE name='positions' "
                     "AND instr(document,?)>0", ("$." + KIND, json.dumps(KIND))).fetchall()
    if memo is not None:
        memo.append(got)
    return got


def selected(data_dir, states=None, shas=()):
    """``(kernel, state, None)`` of each person's or shared star on one of ``states``, or on a version whose cubin
    sha is one of ``shas`` (every such star when ``states`` is None), in any kernel's positions head: a star counts
    for its state wherever that state's instance lives. So each state is answered on its own, and the other states
    asked with it never change its answer; a free's batch judged alone and the whole store judged at once agree
    (tests/test_workspace_free_all.py, the scoped and the whole judgments). Until 2026-12-04 only the heads of the
    kernels holding an instance of an asked state were read, so a star on a state its kernel held no instance of
    counted only when another state asked with it was a version of that kernel. No index names the stars, so every
    positions head is read (:func:`_starring`), once per call, or once per store write inside :func:`read_once`."""
    wanted = None if states is None else {value for value in states if isinstance(value, str)}
    hashes = {value for value in shas if isinstance(value, str)}
    with reading(data_dir) as db:
        if hashes and wanted is not None:
            wanted.update(state for (state,) in db.execute(
                "SELECT json_extract(document,'$.meta.id') FROM pubs WHERE kind='version' "
                "AND json_extract(document,'$.meta.hashes.cubin_sha256') IN (SELECT value FROM json_each(?))",
                (json.dumps(sorted(hashes)),)) if isinstance(state, str))
        if wanted is not None and not wanted:
            return []
        candidates = _starring(db)
    out = set()
    for kernel, raw in candidates:
        people = json.loads(raw) if isinstance(raw, str) else None
        for actor, document in people.items() if isinstance(people, dict) else ():
            if actor.startswith('human:') or actor == SHARED_ACTOR:
                for mark in _clean(document):
                    state = mark['state']
                    if wanted is None or state in wanted:
                        out.add((kernel, state, None))
    return sorted(out)
