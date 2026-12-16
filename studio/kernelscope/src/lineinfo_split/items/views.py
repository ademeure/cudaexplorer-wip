"""Catalog responses rendered explicitly from the native metadata authority.

Whole catalogs exist only as response bytes or an explicit static export. A bounded
process memo can reuse encoded immutable rows by publication nonce. Deletion clears
that memo through the store's canonical erasure signal; there are no view files,
patch journals, row hints, source projections or candidate publications to recover.
"""
from __future__ import annotations
import collections
import contextlib
import importlib
import io
import json
import os
import stat
import threading
import time

from rsi_core import forksafe

from ..nofollow import open_nofollow
from ..served_lifetimes import note_kernels

VIEWS = {
    "rindex": ("rindex.json", "items.run_items:render_rindex", ("run", "runnote"), ()),
    "vindex": ("vindex.json", "versions:render_vindex", ("version",), ("aliases", "current")),
    "xindex": ("xindex.json", "items.event_keys:render_xindex", ("event",), ()),
    "tindex": ("tindex.json", "captures:render_tindex", ("capture", "compare"), ()),
    "sindex": ("sindex.json", "captures:render_sindex", ("capture",), ()),
    "mindex": ("mindex.json", "captures:render_mindex", ("compare",), ()),
    "index": ("index.json", "catalog_heads:render_index", (), ("picker",)),
    "kernel_meta": ("kernel_meta.json", "catalog_heads:render_kernel_meta", (), ("meta",)),
    "tutorials_offered": ("tutorials_offered.json", "items.workspace_records:render_tutorials", (), ("tutorials",)),
}

#: The one deadline of a catalog's request, from its start: the wait for the store's gate, SQLite's
#: wait for another connection's lock, and its reads again after a response that a delete cut off
#: before its first byte (serve/handler.py). Past it the serve answers 503 with a Retry-After. The
#: kernel listing reads in 0.2 to 0.7 s on a store of 1,800 kernels.
SNAPSHOT_WAIT_S = 3.0
#: The refusals of a store busy for a moment, which the serve answers 503 with a Retry-After of
#: RETRY_AFTER_S seconds, as its other busy refusals are.
BUSY = frozenset({"catalog_busy", "store_busy", "kernel_busy"})
RETRY_AFTER_S = 2
#: The one catalog that watches only the claims of the kernels it lists, because each of its rows is
#: the listed kernel's own picker head, naming no other kernel and no publication, so a cap trim
#: never cuts it off. Every other catalog watches every claimed kernel by its claim and its
#: first and last publication, as it did under the family leases: its rows may name any kernel, as
#: the tutorial record names each installed kernel's upgrade history.
CLAIMS_WATCHED = frozenset({"index"})

_ROWS = forksafe.fresh(collections.OrderedDict())
_BYTES = forksafe.fresh(collections.Counter())    # "rows": the bytes _ROWS holds, emptied with it
_ROW_EPOCH = 0
#: The memo's budget (_row_budget): at least the floor, and enough for every catalog's rows as its last render encoded
#: them, plus a quarter for growth, up to the ceiling. A catalog's rows are encoded in the same order each render, so a
#: memo of B bytes under a catalog of C keeps only about B/C of its rows from one render to the next: the host's run catalog
#: was 177 MB of 26,873 rows on 2026-11-14, and under a fixed 64 MiB each read re-encoded about two thirds of them, 9 s
#: before the first byte.
_ROW_FLOOR_BYTES = 64 * 1024 * 1024
_ROW_CEILING_BYTES = 1024 * 1024 * 1024
_RENDERED = forksafe.fresh({})      # (root, kind): the bytes that catalog's last render encoded
_ROW_LOCK = forksafe.fresh(threading.RLock())
_SNAPSHOT_EPOCH = threading.local()   # .value: the row epoch render() read before its snapshot began


def _row_budget():
    return min(_ROW_CEILING_BYTES, max(_ROW_FLOOR_BYTES, sum(_RENDERED.values()) * 5 // 4))


def _clear_rows(scope=None):
    global _ROW_EPOCH
    # resolved once, not once per row: the memo holds tens of thousands of rows, and a kernel delete
    # clears it while it holds the family exclusively, at one lstat per path component each
    root = None if scope is None else os.path.realpath(scope)
    with _ROW_LOCK:
        _ROW_EPOCH += 1
        selected = [key for key in _ROWS if root is None or key[0] == root]
        for key in selected:
            _BYTES["rows"] -= len(_ROWS.pop(key))
        # and their sizes, so a removed store no longer counts toward the budget; its next render records it again
        for key in [key for key in _RENDERED if root is None or key[0] == root]:
            del _RENDERED[key]


@contextlib.contextmanager
def input_file(file_path, *, nonblocking=False):
    """Read one confined ordinary file without following a leaf symlink."""
    fd = open_nofollow(file_path,os.O_RDONLY | (os.O_NONBLOCK if nonblocking else 0))
    with os.fdopen(fd,'rb',buffering=0) as stream:
        yield stream


def read_json_stat(path: str, cap: int):
    """(parsed JSON, the stat it was read from), or (None, None) when absent,
    unreadable, a symlink, not a regular file or over ``cap``. Never raises.

    ``O_NOFOLLOW`` stops a planted symlink choosing what we parse, the cap
    applies to the open descriptor (no TOCTOU), and a fifo is refused rather
    than read forever. The stat lets callers cache by the bytes actually read."""
    try:
        # O_NONBLOCK refuses a FIFO without waiting; registration owns the native FD across fork.
        with input_file(path, nonblocking=True) as stream:
            st = os.fstat(stream.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_size > cap:
                return None, None
            chunks, size = [], 0
            while size <= cap:
                chunk = stream.read(cap + 1 - size)
                if not chunk:
                    break
                size += len(chunk)
                chunks.append(chunk)
        if size > cap:
            return None, None
        return json.loads(b''.join(chunks).decode('utf-8')), st
    except (OSError, ValueError, TypeError):
        return None, None


@contextlib.contextmanager
def encoding(data_dir, kind):
    """Reuse a successful row encoding while its exact publication is still live. A row is named by its store, its
    kind and its publication's nonce, never by a code identity: the memo is this process's own, and the code cannot
    change under a running process. A process's code identity changes with
    each lazy import, so keying on it missed every row."""
    root = os.path.realpath(data_dir)
    with _ROW_LOCK:
        # A catalog's epoch is the one render() read before its snapshot began, so a delete that
        # commits between that snapshot's first read and this call keeps its rows out.
        epoch = getattr(_SNAPSHOT_EPOCH, 'value', None)
        epoch = _ROW_EPOCH if epoch is None else epoch
        cap = _row_budget()
    pending, encoded = {}, [0]
    def encode(nonce, build):
        key = root, kind, nonce
        with _ROW_LOCK:
            hit = _ROWS.get(key) if epoch == _ROW_EPOCH else None
            if hit is not None:
                _ROWS.move_to_end(key)
                encoded[0] += len(hit)
                return hit
        result = build()
        encoded[0] += len(result)
        if len(result) <= cap:
            pending[key] = result
        return result
    yield encode
    with _ROW_LOCK:
        # a render that a delete cut off since its snapshot keeps neither its rows nor its size
        if epoch != _ROW_EPOCH:
            return
        _RENDERED[(root, kind)] = encoded[0]
        for key, value in pending.items():
            old = _ROWS.pop(key, None)
            _BYTES["rows"] += len(value) - (len(old) if old is not None else 0)
            _ROWS[key] = value
        budget = _row_budget()
        while _BYTES["rows"] > budget:
            _key, value = _ROWS.popitem(last=False)
            _BYTES["rows"] -= len(value)


def names():
    return sorted(VIEWS)


def path(data_dir, name):
    return os.path.join(data_dir, VIEWS[name][0])


def catalog_name(file_path):
    filename = os.path.basename(file_path)
    return next((name for name, spec in VIEWS.items() if spec[0] == filename), None)


def render(data_dir, name, *, deadline=None):
    """``name``'s response bytes, or None, read from one SQLite snapshot under the store's gate
    alone, never a family lease. ``deadline`` (a time.monotonic(), SNAPSHOT_WAIT_S from now by
    default) bounds the waits for the gate and for SQLite, after which a store still busy refuses
    (BUSY).

    Catalogs took every claimed kernel's family shared until the reported case, one open flocked descriptor
    each, so a store with more kernels than the serve's open-file limit rendered none, and a family
    held exclusively for long held them all up. They need no lease. A renderer reads only
    the snapshot's rows, never a payload file, so a delete or a cap trim committed meanwhile
    changes nothing it reads (the one other file, the tutorial record's legacy file, is watched
    by its inode), and restore still waits for the gate. The response watches the
    snapshot's kernels (note_kernels) as under the leases: every claimed kernel by its claim and its
    first and last publication, or, for the kernel listing (CLAIMS_WATCHED), the claims of the
    kernels it lists. A delete before its first byte makes the serve read it again, and one after
    it stops the response within 30 s. What changed is that a catalog may show the committed
    rows of a kernel whose family another request holds exclusively, such as kernel_new's build
    after its claim, as the kernel listing has since the reported case."""
    from . import reading, family, database, ItemError, _readable
    mod, fn = VIEWS[name][1].split(':')
    renderer = getattr(importlib.import_module('..' + mod, __package__), fn)
    if not _readable(data_dir):
        return renderer(data_dir)       # no store: it reads as empty
    listing = name in CLAIMS_WATCHED
    left = SNAPSHOT_WAIT_S if deadline is None else max(0.0, deadline - time.monotonic())
    with _ROW_LOCK:
        _SNAPSHOT_EPOCH.value = _ROW_EPOCH
    try:
        with family.hold(data_dir, [], what='render a catalog', wait_s=left), \
                database.waiting_at_most(left), reading(data_dir) as db:
            outer = db.in_transaction
            if not outer:
                db.execute('BEGIN')
            try:
                if listing:
                    watched = [row[0] for row in db.execute(
                        'SELECT DISTINCT kernel FROM heads WHERE name IN (SELECT value FROM json_each(?))',
                        (json.dumps(list(VIEWS[name][3])),))]
                else:
                    watched = [row[0] for row in db.execute('SELECT kernel FROM kernels')]
                data = renderer(data_dir)
                note_kernels(data_dir, db, watched, publications=not listing)
                return data
            finally:
                if not outer:
                    db.rollback()
    except family.FamilyBusy as exc:            # only the gate: a restore or a start holds the store whole
        raise ItemError('catalog_busy', 'The store is held whole (a restore, or a serve\'s start), so '
                        'its catalog could not be read before its deadline.') from exc
    finally:
        _SNAPSHOT_EPOCH.value = None


def busy_refusal(name, error):
    """The 503 for catalog ``name`` refused as busy (``error.code`` in BUSY), to ask again after
    RETRY_AFTER_S seconds: what the serve answers for the catalog, and an op that reads one whole."""
    return 503, {'ok': False, 'stage': 'catalog', 'code': error.code, 'retry': True,
                 'retry_after_s': RETRY_AFTER_S, 'error': f'{name} is busy: {error}'}


def document(data_dir, name):
    data = render(data_dir, name)
    return None if data is None else json.loads(data)


@contextlib.contextmanager
def open_file(file_path, mode='r', *, encoding='utf-8'):
    from .run_pages import is_store
    name = catalog_name(file_path)
    if name is not None and is_store(os.path.dirname(file_path)):
        data = render(os.path.dirname(file_path), name)
        if data is None:
            raise FileNotFoundError(file_path)
        with io.BytesIO(data) if 'b' in mode else io.StringIO(data.decode(encoding)) as stream:
            yield stream
    else:
        with input_file(file_path, nonblocking=True) as stream:
            if 'b' in mode:
                yield stream
            else:
                with io.TextIOWrapper(stream, encoding=encoding) as text:
                    yield text


def read_json(file_path):
    with open_file(file_path) as stream:
        return json.load(stream)


def export_file(data_dir, name, destination=None):
    """Write an explicit static export; ordinary requests use render/open_file instead."""
    data = render(data_dir, name)
    destination = destination or path(data_dir, name)
    if data is None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(destination)
    else:
        from ..nofollow import atomic_output
        with atomic_output(destination, mode='wb') as stream:
            stream.write(data)
    return destination


from . import on_forget_scope
on_forget_scope(_clear_rows)
