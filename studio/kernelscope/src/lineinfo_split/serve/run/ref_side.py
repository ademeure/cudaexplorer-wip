"""Side 0 of an untimed compare, kept for the next compare that sends it the same bytes.

A compare runs side 0 (the pinned reference's frozen cubin, or the build's base) and side 1 (the patch) in one
dispatch. After each SASS edit only side 1 changes: the reference, its launch and its inputs are what they were, so
side 0 would compute the same outputs again (about half of a reference-checked Run's GPU time on the host).

The lane worker (one per kernel, serve/worker_pool.py) keeps its last side 0, keyed by what side 0 sends: its cubin's
bytes, its symbol, its launch, its argument spec (each input's contents, or the recipe and seed the KernelBox worker
builds it from, after the reference's parameter order), the expected outputs, the readback storage, the GPU type
and the pinned predicate (which buffers the compare judges).
The key omits the reference version. A SASS edit can change the source of the next requested twin (it blanks
the edited block with spaces) while its cubin stays byte for byte the same. A build that changes what side 0
runs changes the cubin, the launch or the arguments.

A compare that finds its key dispatches side 1 alone. The kept side 0 joins it only when side 1 ran on the same chip
through the same boundary and endpoint, and the KernelBox worker built every input both sides share into the same
bytes (the seed echo the batch checks, mcp_result._worker_seed_disagreement); otherwise both sides run again in one
dispatch. A kept side serves for TTL_S after it ran; a timer drops its outputs even if no compare follows.
Nothing is kept for a side 0 that read back more than KEEP_MAX_VALUES, a timed or sanitized compare, inputs
KernelBox measures from each dispatch's own buffers (L2 page sides), a side that failed, or a side 0 that did not
come back whole for a buffer the compare judges (under a pin, a written "input" too): KernelBox compares every
element of side 1 with side 0 only when both run in one dispatch (run_cubin_batch_mcp's whole_compare), so a kept
side 0 stands in only where the read-back window already covers every element. A ``compare: "summary"`` run
neither keeps nor takes one, because it judges on the GPU server what nothing reads back and adds each buffer's
rms_err and row argmax, all from that whole compare.

Only the run that rides a SASS patch (the inline SASS or text-edit op's own run, subject.pending) keeps its side 0,
and never a reference twin's. Those ops queue on the kernel's own lane, ``artifact:<name>``, which is where the
kernel's delete runs, so the delete forgets it (serve/artifact_ops.py); a project's run or a run by the twin's name
would keep it in a worker no delete reaches. Any compare may still be served what such a run kept.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
from typing import Optional

from rsi_core import forksafe

#: how long a kept side 0 serves, from when it ran
TTL_S = 600.0
#: the most values a kept side 0 may hold read back, over every buffer: each is a Python number,
#: 8 bytes in its list and up to 32 with its object, whatever its element type, and each lane
#: worker keeps one for TTL_S, so 8M values (32 MiB of f32) hold up to 0.25 GiB for ten minutes. A
#: compare's two sides share the readback budget, so this binds where an operator raised it
#: (KSCOPE_READBACK_TOTAL_BYTES), or a side of 1- or 2-byte values. A larger side 0 runs again
#: beside side 1.
KEEP_MAX_VALUES = 8 << 20

_KEPT: Optional[tuple] = None        # (key, RunResult, ran at)
_MU = forksafe.fresh(threading.Lock())
_TIMER: Optional[threading.Timer] = None
_EXPIRY_TOKEN: Optional[object] = None


def _forget_locked() -> None:
    """Drop the result and its pending expiry while the caller holds _MU."""
    global _KEPT, _TIMER, _EXPIRY_TOKEN
    _KEPT = None
    _EXPIRY_TOKEN = None
    if _TIMER is not None:
        _TIMER.cancel()
        _TIMER = None


def _expire(token: object) -> None:
    # A canceled timer may already be waiting for _MU. It owns only its token,
    # never the result, and must not delete a replacement entry.
    with _MU:
        if _EXPIRY_TOKEN is token:
            _forget_locked()


def _after_fork_in_child() -> None:
    # Plan and ktime work can fork from a populated lane worker. The kept result is the parent's, and
    # its timer thread does not survive.
    global _KEPT, _TIMER, _EXPIRY_TOKEN
    _KEPT, _TIMER, _EXPIRY_TOKEN = None, None, None


os.register_at_fork(after_in_child=_after_fork_in_child)


def _canon(value):
    """``value`` as JSON-able data with bytes as their digest, or a TypeError for anything else."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"sha256": hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, dict):
        return {str(k): _canon(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    tobytes = getattr(value, "tobytes", None)        # a numpy array
    if callable(tobytes):
        return {"array": str(getattr(value, "dtype", "")), "shape": list(getattr(value, "shape", ())),
                "sha256": hashlib.sha256(tobytes()).hexdigest()}
    raise TypeError(f"cannot key a {type(value).__name__}")


def key(prepared, side0_bytes: bytes, symbol: str, side0_args) -> Optional[str]:
    """The key of side 0 as this compare sends it, or None when it may not be kept or served."""
    from ...page_side import FILLS
    if not prepared.compare or prepared.bench or prepared.sanitize is not None:
        return None
    if prepared.resolution.body.get("compare") == "summary":
        return None                                  # its whole compare needs side 0 in the same dispatch
    if any(isinstance(a, dict) and a.get("init") in FILLS for a in (*side0_args, *prepared.args)):
        return None                                  # measured from the dispatch's own buffers
    try:
        # the predicate decides which buffers keep() needs whole: one kept under no pin never serves a pinned run
        sent = _canon({"serve": prepared.cfg.data_dir, "cubin": side0_bytes, "symbol": symbol,
                       "launch": prepared.reference_wire, "args": side0_args,
                       "expected": prepared.expected or None, "readback_storage": prepared.readback_storage,
                       "gpu_type": prepared.gpu_type, "predicate": prepared.predicate})
    except TypeError:
        return None                                  # what it sends cannot be keyed: nothing is kept
    return hashlib.sha256(json.dumps(sent, sort_keys=True).encode()).hexdigest()


def _copy(rr):
    """A copy whose lists and dicts are its own: a caller may rebind them (ref_signature.remap_result); the
    values they hold are never written."""
    rr = copy.copy(rr)
    rr.outputs = [dict(o) if isinstance(o, dict) else o for o in (rr.outputs or [])]
    rr.detail = dict(rr.detail or {})
    if isinstance(getattr(rr, "output_params", None), dict):
        rr.output_params = {k: list(v) for k, v in rr.output_params.items()}
    return rr


def take(k: Optional[str]):
    """The kept side 0 for key ``k``, as a copy whose ``kept_at`` is when it ran, or None."""
    if k is None:
        return None
    with _MU:
        if _KEPT is not None and time.time() - _KEPT[2] >= TTL_S:
            _forget_locked()
        if _KEPT is None or _KEPT[0] != k:
            return None
        _k, rr, at = _KEPT
    rr = _copy(rr)
    rr.kept_at = at
    return rr


def keep(k: Optional[str], rr, prepared, meta: Optional[list] = None) -> None:
    """Keep side 0's result ``rr`` under ``k``, in place of the last one, when it ran, names its chip, rode a
    SASS patch on the kernel's own lane, and came back whole for every buffer of ``meta`` (side 0's params in its
    own order) the compare judges."""
    global _KEPT, _TIMER, _EXPIRY_TOKEN
    from ...names import is_twin
    from .verdict import AS_PINNED
    if k is None or not getattr(rr, "ok", False) or _chip(rr) is None \
            or prepared.subject.pending is None or is_twin(prepared.subject.name) \
            or not _read_back_whole(rr, meta, getattr(prepared, "predicate", AS_PINNED)) \
            or read_back_values(rr) > KEEP_MAX_VALUES:
        return
    with _MU:
        _forget_locked()
        token = object()
        timer = threading.Timer(max(0.0, TTL_S), _expire, args=(token,))
        timer.daemon = True
        _KEPT = (k, _copy(rr), time.time())
        _TIMER, _EXPIRY_TOKEN = timer, token
        try:
            timer.start()
        except RuntimeError:
            # The cache is optional: without a runnable expiry, keep no outputs.
            _forget_locked()


def read_back_values(rr) -> int:
    """The values ``rr`` read back over every buffer (each output's read_back)."""
    return sum(int(o["read_back"]) for o in getattr(rr, "outputs", None) or ()
               if isinstance(o, dict) and isinstance(o.get("read_back"), int))


def _read_back_whole(rr, meta: Optional[list], predicate) -> bool:
    """Whether every buffer of ``meta`` a compare under ``predicate`` judges came back in full (a pin judges a
    written "input" too; verdict.py judged_row): only then does the window compare judge every element without
    side 0 beside side 1."""
    from .verdict import _readback_count, judged_row
    outs = list(getattr(rr, "outputs", None) or ())
    for i, m in enumerate(meta or ()):
        if not isinstance(m, dict) or m.get("kind", "buffer") != "buffer" or not judged_row(m, predicate):
            continue
        o = outs[i] if i < len(outs) else None
        if not isinstance(o, dict):
            return False                       # nothing read back: not judged by any window
        count = _readback_count(m, o)
        if count is None or len(o["values"]) != count:
            return False
    return True


def forget() -> None:
    """Drop what this worker keeps (its kernel was deleted)."""
    with _MU:
        _forget_locked()


def note(rr) -> dict:
    """The reply's word that side 0 did not run now: ``{"kept": {"ran_at": ...}}``, or nothing."""
    at = getattr(rr, "kept_at", None)
    return {"kept": {"ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at))}} if at else {}


def _chip(rr) -> Optional[tuple]:
    """The chip a result ran on and the boundary it went through, or None when it does not say."""
    res = getattr(rr, "mcp_result", None)
    gpu = res.get("gpu") if isinstance(res, dict) else None
    uuid = gpu.get("uuid") if isinstance(gpu, dict) else None
    if not (isinstance(uuid, str) and uuid):
        return None
    env = res.get("_envelope") if isinstance(res.get("_envelope"), dict) else res
    return (uuid, env.get("boundary"), env.get("endpoint_id"))


def joins(kept, rr1) -> bool:
    """Whether side 1 ran where the kept side 0 did, on inputs the worker built into the same bytes."""
    from ...mcp_result import _worker_seed_disagreement
    a = _chip(kept)
    if a is None or a != _chip(rr1):
        return False
    sides = (kept, rr1)
    return not _worker_seed_disagreement([getattr(r, "mcp_result", None) for r in sides],
                                         [(None, None, {"seed_expects": getattr(r, "seed_expects", None) or []})
                                          for r in sides])
