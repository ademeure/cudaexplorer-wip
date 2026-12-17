"""One parse of an artifact file per version, shared by the serve's readers.

A megakernel open asked ``artifact_slice`` for its descriptor, its function's slice and each pane's
sections, ``sass_pipes`` for its forms and ``ktime_marks`` for its marks, and each parsed the same
50 MB file again, holding the serve's GIL for 1.1-2.4 s every time. :func:`load` parses a file once
per version (its stat identity) and keeps the parse while it is asked for: up to ``_KEEP`` files,
each dropped ``_IDLE_S`` after its last use. Readers only read what it returns, never write into it.
A kept megakernel parse is about 290 MB of the serve's memory. A lane worker keeps none past the op
that read it (op_worker clears it), and a forked child starts with none.

``json.loads`` holds the interpreter lock for the whole file, so a cold parse of a big artifact in the
serve stops every other request for about 9 ms per MiB. :func:`parses_big` names that case, and the
dispatcher then sends the reads it can (``op_table._PARSES_ARTIFACT_OPS``) to the kernel's warm worker.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict

from rsi_core import forksafe

from .. import items as _items
from ..share_store import open_served_file
from ..statkey import stat_key

_KEEP = 2                       # files kept parsed
_KEEP_MAX_BYTES = 64 << 20      # a bigger file is parsed for each reader, as before
_IDLE_S = 90.0                  # a parse nobody asked for since is dropped
BIG_PARSE_BYTES = 16 << 20      # a parse this long (about 150 ms) is felt by every serve request

_PARSE = forksafe.fresh(threading.Lock())   # one parse at a time: a big one costs hundreds of MB
_LOCK = forksafe.fresh(threading.Lock())
_KEPT: "OrderedDict[str, tuple]" = forksafe.fresh(OrderedDict())   # realpath -> (stat key, parse, last use)
_sweeper = [None]               # the sweeper thread; a forked child's copy of its parent's is not alive
_wake = forksafe.fresh(threading.Event())   # clear() wakes the sweeper, which then ends
_EPOCH = 0


def _current(path: str) -> str:
    """The file that holds the artifact at ``path``: a store's working head names it."""
    real = os.path.realpath(path)
    parent = os.path.dirname(real)
    if os.path.isfile(os.path.join(parent,_items.FORMAT_FILE)):
        from ..versions import current_artifact_path
        real = current_artifact_path(parent,os.path.basename(real))
    return real


def parses_big(path: str) -> bool:
    """Would :func:`load` have to parse a big file for ``path`` now? A file it cannot size is not
    big, so its reader refuses it in the reader's own words."""
    try:
        real = _current(path)
        key = stat_key(real)
        return (key is not None and os.path.isfile(real) and _kept(real, key) is None
                and _items.payload_claimed_size(real) >= BIG_PARSE_BYTES)
    except (OSError, ValueError, _items.ItemError):
        return False


def load(path: str):
    """The parsed JSON at ``path``, decoded when it is stored gzip-encoded, shared: the caller must
    not change it. Raises OSError or ValueError as ``json.load`` does."""
    real = _current(path)
    hit = _kept(real, stat_key(real))
    if hit is not None:
        return hit
    with _PARSE:
        # a reader that waited for this parse takes it
        key = stat_key(real)
        hit = _kept(real, key)
        if hit is not None:
            return hit
        with _LOCK:
            epoch = _EPOCH
        with open_served_file(real) as f:
            # a version's artifact is stored gzip-encoded, and the limit is of the JSON's size
            data = _items.decode_payload(f.read())
        doc = json.loads(data)
        # kept only when the file did not change while it was read
        if key is not None and len(data) <= _KEEP_MAX_BYTES and stat_key(real) == key:
            with _LOCK:
                if epoch == _EPOCH:
                    _KEPT[real] = (key, doc, time.monotonic())
                    _KEPT.move_to_end(real)
                    while len(_KEPT) > _KEEP:
                        _KEPT.popitem(last=False)
                    _sweep_soon()
    return doc


def _kept(real: str, key):
    if key is None:
        return None
    with _LOCK:
        hit = _KEPT.get(real)
        if hit is None or hit[0] != key:
            return None
        _KEPT[real] = (key, hit[1], time.monotonic())
        _KEPT.move_to_end(real)
        return hit[1]


def _sweep_soon() -> None:
    """Start the sweeper unless it runs; it ends once nothing is kept. Caller holds _LOCK."""
    t = _sweeper[0]
    if t is not None and t.is_alive():
        return
    t = threading.Thread(target=_sweep, name="artifact-parse-sweep", daemon=True)
    _sweeper[0] = t
    t.start()


def _sweep() -> None:
    while True:
        _wake.wait(_IDLE_S / 3)
        _wake.clear()
        now = time.monotonic()
        with _LOCK:
            for real in [r for r, (_k, _d, used) in _KEPT.items() if now - used > _IDLE_S]:
                del _KEPT[real]
            if not _KEPT:
                _sweeper[0] = None
                return


def clear() -> None:
    """Drop every kept parse after any parse in flight finishes (op end, deletion, tests)."""
    global _EPOCH
    with _PARSE, _LOCK:
        _EPOCH += 1
        _KEPT.clear()
    _wake.set()


def prune(data_dir=None) -> None:
    """Forget changed or removed files, keeping unchanged parses warm across idle ticks."""
    global _EPOCH
    root = os.path.realpath(data_dir) if data_dir else None
    with _LOCK:
        entries = [(path, entry) for path, entry in _KEPT.items()
                   if root is None or path == root or path.startswith(root + os.sep)]
        _EPOCH += 1
    stale = [(path, entry) for path, entry in entries if stat_key(path) != entry[0]]
    with _LOCK:
        for path, entry in stale:
            if _KEPT.get(path) is entry:
                del _KEPT[path]


def _forget_scope(data_dir) -> None:
    if data_dir is None:
        clear()
    else:
        # A work root can be anywhere. Inspect only this bounded cache's file identities;
        # a valid parse in any other workspace stays warm.
        prune()


_items.on_forget_scope(_forget_scope)
