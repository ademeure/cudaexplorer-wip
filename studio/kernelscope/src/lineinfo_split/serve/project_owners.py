"""Project ownership comes from authoring files, with one process-local indexed read."""
from __future__ import annotations
import contextlib
import json
import os
import threading

from rsi_core import forksafe, fswatch, identity, serve_mode
from .. import items
from ..items import ItemError
from ..names import artifact_name
from ..items.workspace_records import (locked_projects, project_filename as _filename,
                                       project_lock as _raw_lock)

_LOCK = forksafe.fresh(threading.RLock())
_INDEX = forksafe.fresh({})


def _state():
    return _INDEX, _LOCK


def _unchanged(entry):
    return entry[2] == tuple(identity.file_sig(p) for p in entry[1])


def invalidate(data_dir=None, *, recheck=False):
    """Drop the index of ``data_dir``, or of every one without it. With ``recheck`` every index is
    checked: one whose files all keep their stat signatures stays, and is served again only after
    they are checked once more."""
    cache, lock = _state()
    with lock:
        keys = list(cache) if data_dir is None or recheck else [os.path.realpath(data_dir)]
        for key in keys:
            old = cache.pop(key, None)
            if old is not None and recheck and _unchanged(old):
                cache[key] = old[:4] + (True,)
            elif old is not None:
                old[0].close()


# The store forgets on every replacing publish, so on every build, but this index reads only the
# authoring files, so dropping it made every run's stale-build check read every project again. A
# forget also follows an erasure, which must not leave a deleted project's names in memory, and may
# follow a swap of the whole data directory, which the watch on the old one cannot see, so the
# signatures decide, both now and at the next read. Every index is checked, because a forget after
# an erasure names a path that no longer resolves to the one an index was kept under.
items.on_forget_scope(lambda _data_dir: invalidate(recheck=True))


def _read(path):
    # These files contain private source and build state. Use the registered, unbuffered
    # input lifetime so even an idle fork child cannot retain an open native reader.
    from ..items.views import input_file
    try:
        with input_file(path) as stream:
            value = json.loads(stream.read().decode('utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _project(data_dir, filename):
    directory = os.path.join(data_dir, 'projects')
    path = os.path.join(directory, filename)
    resolved = os.path.realpath(path)
    if not _filename(filename) or os.path.dirname(resolved) != os.path.realpath(directory):
        return {}
    return _read(resolved)


def _index(data_dir, pid):
    from .project2_store import PINDEX_SCHEMA
    directory = os.path.join(data_dir, 'projects')
    path = os.path.join(directory, pid + '.index.json')
    if os.path.dirname(os.path.realpath(path)) != os.path.realpath(directory) or os.path.islink(path):
        return {}
    value = _read(path)
    return value if value.get('schema') == PINDEX_SCHEMA else {}


def claims(data_dir, filename):
    project = _project(data_dir, filename)
    if not project:
        return [], []
    pid = project.get('id') if isinstance(project.get('id'), str) else filename[:-5]
    targets = _index(data_dir, pid).get('targets') or {}
    recorded = [(row['artifact_name'], (pid, tid)) for tid, row in targets.items()
                if isinstance(row, dict) and isinstance(row.get('artifact_name'), str)]
    derived = [(artifact_name(pid, target['id']), (pid, target['id']))
               for target in project.get('targets') or []
               if isinstance(target, dict) and isinstance(target.get('id'), str)]
    return recorded, derived


def _owners(data_dir):
    cache, lock = _state()
    root = os.path.realpath(data_dir)
    directory = os.path.join(root, 'projects')
    with lock:
        old = cache.get(root)
        if old is not None:
            watch, paths, signature, maps, recheck = old
            quiet = watch.quiet()
            if (quiet and not recheck) or ((quiet or watch.failed) and _unchanged(old)):
                cache[root] = watch, paths, signature, maps, False
                return maps
            watch.close()
        for _attempt in range(3):
            directory_before = identity.file_sig(directory)
            try:
                names = sorted(os.listdir(directory))
            except FileNotFoundError:
                names = []
            paths = tuple(os.path.join(directory, n) for n in names if n.endswith('.json')) + (directory,)
            watch = fswatch.Watch(lookups=paths, listings=(directory,))
            watch.quiet()
            before = tuple(identity.file_sig(p) for p in paths)
            normal, derived_only, built, groups = {}, {}, {}, []
            for filename in names:
                if not _filename(filename):
                    continue
                recorded, derived = claims(root, filename)
                groups.append((recorded, derived))
                for name, pair in recorded + derived:
                    normal.setdefault(name, pair)
                for name, pair in derived:
                    derived_only.setdefault(name, pair)
                    built.setdefault(name, pair if (name, pair) in recorded else None)
            if directory_before == identity.file_sig(directory) and before == tuple(identity.file_sig(p) for p in paths):
                maps = normal, derived_only, built, groups
                if not serve_mode.keep_nothing():
                    if len(cache) >= 64:
                        invalidate()
                    cache[root] = watch, paths, before, maps, False
                else:
                    watch.close()
                return maps
            watch.close()
        raise ItemError('project_busy', 'The project definitions changed while ownership was read.')


def claims_all(data_dir, *, cached=True):
    """Every project's recorded and derived claims, in authoring-file order."""
    if not cached:
        invalidate(data_dir)
    return _owners(data_dir)[3]


def owner(data_dir, name, *, built=False, derived=False):
    normal, derived_only, recorded, _groups = _owners(data_dir)
    return (recorded if built else derived_only if derived else normal).get(name)


@contextlib.contextmanager
def writing(path, value, *, index=False):
    directory = os.path.dirname(os.path.abspath(path))
    data_dir = os.path.dirname(directory)
    if index:
        pid = os.path.basename(path).removesuffix('.index.json')
        try:
            found = any(_project(data_dir, filename).get('id', filename[:-5]) == pid
                        for filename in os.listdir(directory) if _filename(filename))
        except FileNotFoundError:
            found = False
        if not found:
            raise ItemError('project_gone', 'The project was removed before its build index could be written.')
    yield
    invalidate(data_dir)






@contextlib.contextmanager
def deleting(data_dir, pid):
    directory = os.path.join(data_dir, 'projects')
    lock = _raw_lock(os.path.join(directory, pid + '.index.json.lock')) if os.path.isdir(directory) else contextlib.nullcontext()
    with lock:
        native = os.path.isfile(os.path.join(data_dir, items.FORMAT_FILE))
        if native and os.path.isfile(os.path.join(directory, pid + '.json')):
            # Invalidate older readers before unlink. The completion below also invalidates
            # calls admitted during this removal, before they can publish a lasting page.
            with items.writing(data_dir, destructive=True) as db:
                items.database.note_retirement(db)
        yield
        invalidate(data_dir)
        if native and not os.path.exists(
                os.path.join(directory, pid + '.json')):
            with items.writing(data_dir, destructive=True) as db:
                items.database.note_retirement(db)
                db.execute('UPDATE store_state SET generation=generation+1,erase_generation=erase_generation+1 WHERE singleton=1')
            items.sync_files([], [directory])
            items.forget_index(data_dir=data_dir)
