"""Kernel claims and mutable JSON heads in the authoritative SQLite store.

Per-kernel writer locks protect preparation. The final short native transaction checks
references and updates every selected head together. Family leases protect liveness.
A claim's immutable lifetime head distinguishes a deleted name from its later reuse.
"""
from __future__ import annotations

import contextlib
import copy
import fcntl
import json
import os
import re
import threading
import time
import uuid
import weakref

from rsi_core import forksafe

from . import ItemError, reading, writing, database, family, retire_kernels

_KERNEL = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}")
_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_KLOCKS = forksafe.fresh(threading.local())
_PREPARING = forksafe.fresh(threading.local())
_LOCK_FILES = weakref.WeakSet()
LOCKS_DIR = family.LOCKS_DIR
LIFETIME = 'lifetime'


def lifetime(document):
    """The claim identity in a metadata snapshot; absence is the legacy lifetime."""
    if document is None:
        return None
    if (not isinstance(document, dict) or set(document) != {'id'}
            or not isinstance(document['id'], str) or not re.fullmatch('[0-9a-f]{32}', document['id'])):
        raise ItemError('kernel_lifetime', 'The kernel lifetime metadata is invalid.')
    return document['id']


def _claim(db, kernel, document):
    if db.execute("INSERT OR IGNORE INTO kernels(kernel) VALUES(?)", (kernel,)).rowcount:
        db.execute('INSERT INTO heads(kernel,name,document,generation) VALUES(?,?,?,1)', (kernel, LIFETIME, document))
        from . import written
        written.note(kernel, created=True)


def _check(kernel, name="picker"):
    if not isinstance(kernel, str) or not _KERNEL.fullmatch(kernel):
        raise ItemError("bad_head", f"bad kernel name {kernel!r}")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ItemError("bad_head", f"bad head name {name!r}")


def root(data_dir):
    """The directory containing stable writer locks, never head documents."""
    return os.path.join(os.path.abspath(data_dir), "heads")


def read(data_dir, kernel, name, rows=None):
    """One head's document, {} when it has none. ``rows`` is a lookups.Prefetched read in bulk."""
    _check(kernel, name)
    if rows is not None:
        return rows.head(kernel, name)
    with reading(data_dir) as db:
        row = db.execute("SELECT document FROM heads WHERE kernel=? AND name=?", (kernel, name)).fetchone()
    return json.loads(row[0]) if row else {}


def read_snapshots(data_dir, names, *, selected=None, skip_unreadable=False):
    names = tuple(names)
    for name in names:
        _check("kernel", name)
    with reading(data_dir) as db:
        result = {}
        # One SQLite snapshot covers the complete read, including absent heads.
        outer = db.in_transaction
        if not outer:
            db.execute("BEGIN")
        try:
            if selected is None:
                selected = [row[0] for row in db.execute("SELECT kernel FROM kernels ORDER BY kernel")]
            for kernel in selected:
                result[kernel] = {name: read(data_dir, kernel, name) for name in names}
        finally:
            if not outer:
                db.rollback()
        return result


def read_all(data_dir, name):
    _check("kernel", name)
    with reading(data_dir) as db:
        return {kernel: json.loads(document) for kernel, document in db.execute(
            "SELECT kernel,document FROM heads WHERE name=? ORDER BY kernel", (name,))}


def names(data_dir, kernel):
    with reading(data_dir) as db:
        return [r[0] for r in db.execute("SELECT name FROM heads WHERE kernel=? ORDER BY name", (kernel,))]


def kernels(data_dir):
    with reading(data_dir) as db:
        return [r[0] for r in db.execute("SELECT kernel FROM kernels ORDER BY kernel")]


def alive(data_dir, kernel):
    _check(kernel)
    with reading(data_dir) as db:
        return db.execute("SELECT 1 FROM kernels WHERE kernel=?", (kernel,)).fetchone() is not None


def claim(data_dir, kernel):
    """Explicitly create a liveness fact while holding the family's lease.

    A shared lease is enough, because it already excludes a delete and a restore. A claim
    that already holds the family uses that hold, which a creator took exclusively. Any
    erasure left by the name's previous incarnation is finished first, under its own
    bounded exclusive lease, so the claim never waits for an exclusive lease itself."""
    _check(kernel)
    was_alive = False
    if not family.held_here(data_dir, kernel):
        was_alive = alive(data_dir, kernel)
        if not was_alive:
            _retire_pending(data_dir, [kernel])
    with family.ensure(data_dir, kernel):
        if alive(data_dir, kernel):
            return
        if was_alive:
            raise ItemError("kernel_gone", f"kernel {kernel!r} was deleted while claiming it")
        _retire_pending(data_dir, [kernel])
        document = database.encode({'id': uuid.uuid4().hex})
        with writing(data_dir) as db:
            _claim(db, kernel, document)


def claim_many(data_dir, subjects, *, documents=None):
    """Claim ``subjects``, writing ``documents`` (``write``'s map) in the same transaction."""
    subjects = sorted(set(subjects))
    for kernel in subjects:
        _check(kernel)
    lifetimes = {kernel: database.encode({'id': uuid.uuid4().hex}) for kernel in subjects}
    with family.hold(data_dir, subjects,
                     exclusive=[kernel for kernel in subjects if not family.held_here(data_dir, kernel)]):
        _retire_pending(data_dir, subjects)
        with writing(data_dir) as db:
            for kernel in subjects:
                _claim(db, kernel, lifetimes[kernel])
            write(db, documents or {})


def _retire_pending(data_dir, subjects):
    if not subjects:
        return
    with reading(data_dir) as db:
        pending = db.execute('SELECT 1 FROM erase_queue WHERE kernel IN ('
                             + ','.join('?' for _ in subjects) + ') LIMIT 1', subjects).fetchone()
    if pending:
        from . import drain_erasure
        with family.exclusive(data_dir, subjects, what='finish previous kernel erasure'):
            drain_erasure(data_dir, kernels=subjects)


def _states():
    if not hasattr(_PREPARING, "roots"):
        _PREPARING.roots = {}
    return _PREPARING.roots


@contextlib.contextmanager
def preparing(data_dir, subjects, *, wait_s=None):
    key = os.path.abspath(data_dir)
    state = _states().get(key)
    deadline = state.get('deadline') if state else None
    previous_deadline = deadline
    if wait_s is not None:
        requested = time.monotonic() + max(0, wait_s)
        deadline = requested if deadline is None else min(deadline, requested)
    with contextlib.ExitStack() as stack:
        for kernel in sorted(set(subjects)):
            while True:
                try:
                    stack.enter_context(kernel_lock(data_dir, kernel, blocking=deadline is None))
                    break
                except ItemError as exc:
                    if exc.code != 'kernel_busy' or deadline is None:
                        raise
                    if time.monotonic() >= deadline:
                        raise ItemError('head_busy', 'The head writer is busy.') from exc
                    time.sleep(min(0.01, max(0, deadline - time.monotonic())))
        if state is None:
            state = _states()[key] = {"guards": [], "depth": 0}
        state['deadline'] = deadline
        state["depth"] += 1
        try:
            yield
        finally:
            state["depth"] -= 1
            if not state["depth"]:
                _states().pop(key, None)
            else:
                state['deadline'] = previous_deadline


def _require(data_dir, guard):
    state = _states().get(os.path.abspath(data_dir))
    if state is None:
        raise ItemError("head_preparation", "Register final head checks inside heads.preparing.")
    state["guards"].append(guard)


def require_versions(data_dir, references):
    from ..versions import version_item
    selected = []
    for kernel, value in references:
        doc = version_item(data_dir, value, kernel=kernel)
        if doc is None:
            raise ItemError("version_gone", f"version {value} is gone")
        selected.append((doc["id"], doc["kernel"]))
    def check():
        with reading(data_dir) as db:
            for iid, kernel in selected:
                if not db.execute("SELECT 1 FROM pubs WHERE kind='version' AND iid=? AND kernel=?", (iid, kernel)).fetchone():
                    raise ItemError("version_gone", "A head's version was removed while preparing it.")
    _require(data_dir, check)


def require_unthinned(data_dir, kernel, value):
    from ..versions import content_id, version_item
    cid = content_id(value)
    if cid is None:
        raise ItemError("version_gone", "A bookmark needs a known version.")
    def check():
        if version_item(data_dir, value, kernel=kernel):
            return
        with reading(data_dir) as db:
            if db.execute("SELECT 1 FROM pubs WHERE kind='thinned' AND kernel=? AND iid>=? AND iid<? LIMIT 1",
                          (kernel, cid + ".", cid + "/")).fetchone():
                raise ItemError("thinned", f"version {value} was thinned")
    _require(data_dir, check)


@contextlib.contextmanager
def updates(data_dir, refs, *, guard=None, wait_s=None):
    refs = sorted(set(refs))
    for kernel, name in refs:
        _check(kernel, name)
    with preparing(data_dir, {kernel for kernel, _ in refs}, wait_s=wait_s):
        before = {ref: read(data_dir, *ref) for ref in refs}
        documents = copy.deepcopy(before)
        yield documents
        if set(documents) != set(before):
            raise ValueError("A grouped head update cannot change its selected keys.")
        changed = {ref: doc for ref, doc in documents.items() if doc != before[ref]}
        if not changed:
            return
        destructive = any(not doc for doc in changed.values())
        with _head_transaction(data_dir, destructive=destructive) as db:
            if guard is not None:
                guard()
            for check in _states()[os.path.abspath(data_dir)]["guards"]:
                check()
            write(db, changed)
        if destructive:
            with database.connection(data_dir) as current:
                if not current.in_transaction:
                    database.try_flush(data_dir)


def write(db, documents):
    """Write ``{(kernel, name): document}`` in the caller's open transaction; an empty document
    deletes its head."""
    for (kernel, name), document in documents.items():
        _check(kernel, name)
        if name == LIFETIME:
            raise ItemError('head_reserved', 'Kernel lifetimes belong to their claims.')
        if not db.execute("SELECT 1 FROM kernels WHERE kernel=?", (kernel,)).fetchone():
            raise ItemError("kernel_gone", f"kernel {kernel!r} is gone")
        if document:
            from . import written
            written.note(kernel)            # a removal is no write of the kernel (items/written.py)
            db.execute("INSERT INTO heads(kernel,name,document,generation) VALUES(?,?,?,1) ON CONFLICT(kernel,name) DO UPDATE "
                       "SET document=excluded.document,generation=heads.generation+1",
                       (kernel, name, database.encode(document)))
        else:
            db.execute("DELETE FROM heads WHERE kernel=? AND name=?", (kernel, name))


@contextlib.contextmanager
def update(data_dir, kernel, name, *, guard=None, wait_s=None):
    with updates(data_dir, [(kernel, name)], guard=guard, wait_s=wait_s) as documents:
        yield documents[kernel, name]


@contextlib.contextmanager
def _head_transaction(data_dir, *, destructive):
    deadline = _states()[os.path.abspath(data_dir)].get('deadline')
    wait_s = None if deadline is None else max(0, deadline - time.monotonic())
    try:
        with writing(data_dir, destructive=destructive, wait_s=wait_s) as db:
            yield db
    except ItemError as exc:
        if deadline is not None and exc.code == 'store_busy':
            raise ItemError('head_busy', 'The metadata writer is busy.') from exc
        raise


def retire(data_dir, refs):
    refs = list(refs)
    with updates(data_dir, refs) as documents:
        for ref in refs:
            documents[ref].clear()


def drop_kernel(data_dir, kernel):
    """Remove the claim, heads and all owned item rows in one FULL transaction."""
    with family.exclusive(data_dir, [kernel], what="delete kernel"):
        retire_kernels(data_dir, [kernel])


class _KHold:
    def __init__(self):
        self.depth = 0


def _holds_here():
    if not hasattr(_KLOCKS, "held"):
        _KLOCKS.held = {}
    return _KLOCKS.held


def kernel_lock_path(data_dir, kernel):
    _check(kernel)
    return os.path.join(root(data_dir), LOCKS_DIR, f".{kernel}.buildlock")


def kernel_lock_held(path):
    return path in _holds_here()


@contextlib.contextmanager
def kernel_lock_hold(path):
    hold = _holds_here().setdefault(path, _KHold())
    hold.depth += 1
    try:
        yield hold
    finally:
        hold.depth -= 1
        if not hold.depth:
            _holds_here().pop(path, None)


@contextlib.contextmanager
def kernel_lock_reused(path):
    if kernel_lock_held(path):
        with kernel_lock_hold(path) as hold:
            yield hold
    else:
        yield None


def kernel_flock(path, blocking=True, shared=False):
    family._place(os.path.dirname(os.path.dirname(os.path.dirname(path))))
    handle = None
    try:
        handle = open(path, "a+b")
        _LOCK_FILES.add(handle)
        os.chmod(path, 0o600)
        fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if blocking else fcntl.LOCK_NB))
        return handle, "locked"
    except BlockingIOError:
        if handle:
            handle.close()
        return None, "busy"
    except OSError as exc:
        if handle:
            handle.close()
        # a failed flock names no file of its own, so the refusal names the lock it could not take
        raise ItemError("kernel_lock_unavailable",
                        f"The kernel writer lock {path} is unavailable: {exc.strerror or exc}") from exc


@contextlib.contextmanager
def kernel_lock(data_dir, kernel, *, blocking=True):
    path = kernel_lock_path(data_dir, kernel)
    admission = family.ensure(data_dir, kernel, what="write") if blocking else family.hold(data_dir, [kernel], what='write', blocking=False)
    with admission:
        with kernel_lock_reused(path) as hold:
            if hold is not None:
                yield hold
                return
        handle, state = kernel_flock(path, blocking)
        if state == "busy":
            raise ItemError("kernel_busy", f"kernel {kernel!r} is being written")
        try:
            with kernel_lock_hold(path) as hold:
                yield hold
        finally:
            handle.close()


def source_lock_path(data_dir, kernel):
    _check(kernel)
    return os.path.join(root(data_dir), LOCKS_DIR, f".{kernel}.sourcelock")


@contextlib.contextmanager
def source_lock(data_dir, kernels):
    """The kernels' source locks, exclusive, for the moment of one check-and-write of a working
    source (``<workdir>/<name>/<name>.cu``, its ``.orig`` twin, a tree file) and never across a
    compile, so a save waits at most milliseconds for a build. Every writer of a
    kernel's working source takes it: the watch sync, a build's materialize and its inline-SASS
    put-back, and the build's check, before it persists, that the files it wrote are still its own.

    ``kernels`` is one name or several, taken in sorted order. Re-entrant within a thread, as the
    kernel lock is: a nested take of a lock this thread holds takes nothing more. It takes no
    family hold, so the caller holds the kernels' families (a build its build lock, the watch sync
    its family hold)."""
    names = sorted({kernels} if isinstance(kernels, str) else set(kernels))
    with contextlib.ExitStack() as stack:
        for kernel in names:
            path = source_lock_path(data_dir, kernel)
            if kernel_lock_held(path):
                stack.enter_context(kernel_lock_hold(path))
                continue
            handle, _state = kernel_flock(path)
            stack.callback(handle.close)
            stack.enter_context(kernel_lock_hold(path))
        yield


@contextlib.contextmanager
def kernel_write(data_dir, kernel, *, maker=False, blocking=True):
    with kernel_lock(data_dir, kernel, blocking=blocking):
        if maker:
            claim(data_dir, kernel)
        elif not alive(data_dir, kernel):
            raise ItemError("kernel_gone", f"kernel {kernel!r} is gone")
        yield


def carried(fn, what=None):
    """Take the helper's family leases at scheduling, and keep them through its final write, with
    the scheduler's listeners of what it writes (items/written.py, rsi_core.io.watching)."""
    from rsi_core import io as rio
    from .. import product_cache
    from . import written
    fn = product_cache.carry(fn)
    lent = family.lend(what or getattr(fn, "__name__", "helper"))
    listener, watchers = written.current(), rio.watchers()
    def run(*args, **kwargs):
        with lent.adopted(), written.watching(listener), rio.watching(*watchers):
            return fn(*args, **kwargs)
    return run


def _after_fork():
    # at the fork, because it closes the child's copies of the kernel lock files
    for handle in list(_LOCK_FILES):
        handle.close()  # Closing the child's copy does not unlock the parent.
    _LOCK_FILES.clear()


os.register_at_fork(after_in_child=_after_fork)
