"""``POST /api/sass_sb_queues``: the in-order scoreboard queues of SASS forms,
for the scoreboard focus (sbfocus.py, which the page asks through sass_pane_ops.py and an
agent through sass_deps; docs/SASS_COLUMNS.md).

A wait on a scoreboard an unguarded row set also covers the earlier rows of that
row's in-order queue. Queues come from the scheduler of record's cover model
(sass_sched ``barriers.py``), called, never copied: ``w`` is ``cover_token``
(the write-completion queue: XU, FP64, LDS, LDSM, SHFL, LDTM, arch-gated) and
``r`` is ``read_cover_token`` (the operand-read queue: MIO, TMEM); null means no
proven order. Hermetic.

The arch must be in the fleet (``rsi_core.arches``) and in the bundle's
``supported_arches``, since the cover model defaults unnamed arches to another
arch's answer. Refusals: ``bad_request``; ``unavailable`` (HTTP 200) for an
unloadable solver or bundle; ``unsupported_arch``. The focus then lights direct
setters only and says why.
"""
from __future__ import annotations

import os
import threading
from rsi_core import forksafe
import time
from typing import Tuple

from rsi_core.arches import ALL_ARCHS, canonical_arch

from .validate import _OpConfig, _ms, refuse, unknown_keys

SCHEMA = "kernelscope/sass_sb_queues@1"
_KEYS = frozenset({"arch", "ops"})
_MAX_OPS = 4096
_MAX_OP = 128


def _barriers():
    """sass_sched.barriers from the resolved solver checkout."""
    from ..ktime.plan import stall_modules
    return stall_modules("barriers")["barriers"]


_BUNDLE: dict = {}                 # tables path -> ((mtime_ns, size), arches)
_BUNDLE_LOCK = forksafe.fresh(threading.Lock())


def _bundle_arches() -> Tuple[str, Tuple[str, ...]]:
    """(the bundle's tables file, its ``supported_arches()``), read once per file version."""
    from ..ktime.plan import stall_modules
    bundle = stall_modules("api")["api"].ArtifactBundle()
    path = bundle.tables
    from ..statkey import from_stat
    ident = from_stat(os.stat(path))
    with _BUNDLE_LOCK:
        hit = _BUNDLE.get(path)
        if hit is not None and hit[0] == ident:
            return path, hit[1]
    arches = tuple(bundle.supported_arches())
    with _BUNDLE_LOCK:
        _BUNDLE[path] = (ident, arches)
    return path, arches


def _op_sass_sb_queues(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The in-order scoreboard queues of each posted form (``ops``: the
    mnemonics with their modifiers, ``MUFU.RCP``) on ``arch``, from the
    scheduler of record's cover model: ``w`` (write-completion queue) and
    ``r`` (operand-read queue) per op, a token or null."""
    t0 = time.monotonic()
    err = unknown_keys(body, _KEYS, "sass_sb_queues")
    if err:
        return err
    arch = body.get("arch")
    canon = canonical_arch(arch, alias=True) if isinstance(arch, str) else None
    if canon not in ALL_ARCHS:
        return refuse(400, "request", "bad_request",
                      f"'arch' must name an arch of the sass-isa fleet ({', '.join(ALL_ARCHS)}), "
                      f"got {arch!r}")
    ops = body.get("ops")
    if not isinstance(ops, list) or not 0 < len(ops) <= _MAX_OPS or not all(
            isinstance(o, str) and 0 < len(o.strip()) <= _MAX_OP and " " not in o.strip()
            for o in ops):
        return refuse(400, "request", "bad_request",
                      f"'ops' must be a list of 1..{_MAX_OPS} forms (a mnemonic with its "
                      f"modifiers, at most {_MAX_OP} characters, no operands), "
                      "e.g. [\"MUFU.RCP\", \"LDS.U.128\"]")
    try:
        b = _barriers()
    except Exception as e:
        return refuse(200, "sched", "unavailable",
                      f"the scheduler of record's cover model could not load: {e}",
                      hint="point SASS_ISA_STALL at a sass-isa checkout's tools/stall")
    try:
        tables, arches = _bundle_arches()
    except Exception as e:
        return refuse(200, "sched", "unavailable",
                      f"the scheduler bundle could not be read: {type(e).__name__}: {e}",
                      hint="point SASS_SCHED_DATA at the scheduler bundle (default: the checkout's scheduler/)")
    if canon not in arches:
        return refuse(200, "sched", "unsupported_arch",
                      f"the scheduler bundle ({tables}) carries no tables for {canon}; "
                      f"it has {', '.join(arches) or 'none'}")
    w, r = [], []
    try:
        for o in ops:
            form = o.strip()
            root = form.split(".", 1)[0]
            w.append(b.cover_token(canon, root, form))
            r.append(b.read_cover_token(root))
    except Exception as e:
        return refuse(200, "sched", "unavailable",
                      f"the cover model failed on {canon}: {type(e).__name__}: {e}")
    return 200, {"ok": True, "schema": SCHEMA, "arch": canon,
                 "source": "sass_sched.barriers cover_token / read_cover_token",
                 "ops": [o.strip() for o in ops], "w": w, "r": r,
                 "elapsed_ms": _ms(t0)}
