"""The run .h5: /api/sassrun writes its buffers to ``<workdir>/<name>/runs/<run_id>.h5``
(docs/OUTPUT_PANE.md), which becomes the run's ``h5`` payload item once the run is stored
(items/run_payloads.py).

Flat, one dataset per buffer (``convention = "kscope-run@2"``): ``<param>`` (an
input as read back), ``out_<param>`` (an output), ``ref_<param>`` (the other compare side),
``expected_<param>`` (the plan's expected array),
``diff_abs_<param>`` and ``diff_rel_<param>``. ``ref_`` and ``expected_`` use the out dtype, ``elem`` and
the out/expected element count, because that is what the verdict compared. A multi-GPU run whose plan
says ``h5_every_gpu`` also holds every buffer as each GPU held it, ``<param>_<gpu>`` (an input
before the first launch, an output after it), beside GPU zero's datasets above, which do not
change; :func:`per_gpu_names` settles a name another dataset already has. A HEAD run
(docs/HEAD_READBACK.md) stores a glimpse; opening or saving pages the full
bytes home (``maybe_fetch_full``) without recomputing ``ref_``/``diff_``.
A stored run's .h5 never changes, so a full-length fetch publishes a new payload in its place. The serve
fetches each new run's full buffers in the background right after the run (serve/h5_fetch.py), so an H5
read rarely pages anything itself, and KernelBox's parked copy is deleted once the full file is in place.
A fetch never brings back a .h5 that the rule below removed while it ran: a stored run's publishes only
while its payload is still the one it copied, and a scratch file is replaced only while it is still there.
What a file keeps of each output is capped by "Saved outputs" (``saved_outputs``, :func:`saved_caps`):
the first 256 values by default, the ``ref_`` and ``diff_`` datasets beside it alike, and a fetch of its
staged rest stops there too. Only the file is capped: the run reads back, judges and replies as before.
Retention, per kernel: a new run's .h5 removes every older .h5 of the same kernel but those of the
newest runs before it that the workspace's "Keep previous H5" count keeps (:func:`keep_count`, one by
default, so each kernel keeps the .h5 of two runs), and a run of one kernel never removes another
kernel's .h5 (with many agents in one workspace a per-workspace
count lost a run's file within a minute). A count of every run turns the rule off, and a run a saved
launch plan's path names is spared. A run in flight (:func:`in_flight`) is passed over while its op
writes and stores it. A
kernel with many older .h5 sheds them a batch per run (``_PRUNE_BATCH``), the oldest first, and each
pass opens only the files it may keep or remove. A person's size limit (serve/usage.py) counts what
stays, so it bounds a person's storage however many runs each kernel keeps. When a lane
worker's op writes a run on the loop's own thread, the worker runs that run's prune right after it
sends the op's reply and before it takes its next job (:func:`prunes_after_reply`), so the
plan walk and the removals never hold up the reply. A run that a background thread writes, such as
an early run's, and every run of a test or the CLI, prunes inside write_run_h5.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
from rsi_core import forksafe
import time
import json
from types import SimpleNamespace
from typing import Optional, Tuple

from rsi_core.identity import RACY_NS, stat_sig
from rsi_core.io import atomic_path, sweep_temps

from .. import items, saved_endpoint, stages
from ..h5_keep import (  # noqa: F401 - the "Keep previous H5" readers, shared with launch/roots.py
    DEFAULT_KEEP_PREVIOUS, KEEP_PREVIOUS_SETTING, MOST_COUNT as _MOST_COUNT, bounded as _bounded,
    ceiling_of as _ceiling, is_count as _is_count, keep_count, keep_limit, settings_of as _settings)
from ..h5x import RUN_CONVENTION, full_pending_attrs
from ..stamps import utc_stamp
from .validate import _OpConfig, _artifact_subdir, _checked_dir
from rsi_core import mcp as _mcp

# settings.json key of the server's ceiling on a person's count: a count, or true for none. Unset, it is
# PUBLIC_KEEP_PREVIOUS_MAX on a public serve (a page-only studio) and none on any other (keep_ceiling).
# Only the owner sets it, and the owner may always choose none.
KEEP_PREVIOUS_MAX_SETTING = "keep_previous_h5_max"
PUBLIC_KEEP_PREVIOUS_MAX = 3
# settings.json key, "Saved outputs": how many leading values of each output a run's .h5 keeps, a count
# from 1, or true for all of them (saved_outputs). It caps only what the file writes: the run reads back,
# judges and replies as before. A person may choose less than the server, never more.
SAVED_OUTPUTS_SETTING = "saved_outputs"
DEFAULT_SAVED_OUTPUTS = 256
_RUN_ID_RE = re.compile(r"^rn_[0-9a-f]{24}$")
# the workdir directory where a run in flight marks each of its .h5 file ids (in_flight), as
# <file id>.lock; the kernel releases a dead operation's held flock.
IN_FLIGHT_DIR = ".h5-in-flight"
_MARK_SUFFIX = ".lock"
# At most this many runs' .h5 go in one prune, oldest first. Removing one costs about 6 ms of the
# item store's erasure, so a store that kept many before this rule (the old per-target cap kept 50
# each) sheds them over its next runs rather than making one run wait a minute for all of them.
# A prune also opens only this many of the oldest stored runs' files, plus the newest ones
# (_prune_h5), so a pass costs about the same however many .h5 wait.
_PRUNE_BATCH = 32

_NP_DTYPE = {"f32": "float32", "f64": "float64", "i32": "int32",
             "u32": "uint32", "i64": "int64", "u64": "uint64",
             "f16": "float16",
             # bf16 values arrive widened to exact f32 (mcp_exec)
             "bf16": "float32",
             "i16": "int16", "u16": "uint16", "i8": "int8", "u8": "uint8"}


def _prod(dims) -> int:
    p = 1
    for x in dims:
        p *= int(x)
    return p


def _to_array(values, elem: str):
    import numpy as np
    dt = _NP_DTYPE.get(elem, "float64")
    try:
        if dt != "float32":
            return np.asarray(values, dtype=dt)
        # A float32 readback arrives widened with each NaN's bits kept (mcp_result._widen_f32),
        # and a hardware narrowing quiets a signalling NaN, so a NaN's bits are put back by hand:
        # a float32 buffer may hold FP64 halves or u32 sentinels.
        wide = np.asarray(values, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            out = wide.astype(np.float32)
        nan = np.isnan(wide)
        bits = wide.view(np.uint64)[nan]
        payload = (bits >> np.uint64(29)) & np.uint64(0x7FFFFF)
        # a NaN with no payload in the kept bits would read as infinity, so it is made quiet
        payload[payload == 0] = np.uint64(0x400000)
        out.view(np.uint32)[nan] = (((bits >> np.uint64(63)) << np.uint64(31)) | np.uint64(0x7F800000) | payload)
        return out
    except (TypeError, ValueError, OverflowError):
        # json_sanitize turns NaN/Inf into strings for the wire
        return np.asarray([float(v) if not isinstance(v, str)
                           else float(v.replace("Infinity", "inf"))
                           for v in values], dtype="float64")


def ref_dtype(exp_dtype, arr_dtype):
    """The dtype the file keeps a reference at beside an output of ``arr_dtype``: a float output's
    own, because the verdict compared the reference cast to it (an expected 2049 is 2048
    to an f16 output), else the reference's own. The readback preview sizes ref_* by it."""
    import numpy as np
    exp, arr = np.dtype(exp_dtype), np.dtype(arr_dtype)
    return arr if exp.kind in "fiu" and arr.kind == "f" else exp


def _exact_in_f64(dt) -> bool:
    """Whether float64 holds every value of ``dt`` exactly: a float of at most 64 bits, or an integer
    of at most 32."""
    return dt.kind == "f" and dt.itemsize <= 8 or dt.kind in "iub" and dt.itemsize <= 4


def _ints_differ(a, b):
    """Where two integer arrays differ, exactly and without a Python number a value: in int64 when
    neither is uint64, in uint64 when both are unsigned, and for uint64 beside a signed type a
    negative value differs and the rest compare in uint64."""
    import numpy as np
    u64 = np.dtype(np.uint64)
    if a.dtype != u64 and b.dtype != u64:
        return np.asarray(a.astype(np.int64) != b.astype(np.int64), dtype=bool)
    if a.dtype.kind in "ub" and b.dtype.kind in "ub":
        return np.asarray(a.astype(np.uint64) != b.astype(np.uint64), dtype=bool)
    u, s = (a, b) if a.dtype == u64 else (b, a)
    return np.asarray((s < 0) | (u != s.astype(np.uint64)), dtype=bool)


def diff_abs_dtype(arr_dtype, ref_dtype_):
    """diff_abs_*'s dtype: float64 for 64-bit values, which float32 would round, else float32."""
    import numpy as np
    a, r = np.dtype(arr_dtype), np.dtype(ref_dtype_)
    wide = a == np.float64 or r == np.float64 or (a.kind in "iu" and a.itemsize >= 8)
    return np.dtype(np.float64 if wide else np.float32)


def _prep_ref_arr(raw, arr_dtype, elem: str, arr_size: int):
    """Convert and round ``raw`` (expected or compare side 0) to the output's comparison dtype
    (``ref_dtype``, rounding bf16 through bf16 with NaN bits preserved) and truncate to
    ``min(flat.size, arr_size)`` -> ``(truncated_1d_array, full_flat_size)``."""
    import numpy as np
    arr_dt = raw.astype(ref_dtype(raw.dtype, arr_dtype), copy=False)
    if elem == "bf16" and arr_dt.dtype.kind == "f":
        # bf16 widens to exact f32 on readback, and the verdict
        # rounds the expected through bf16 first
        try:
            from ..mcp_seeds import (_bf16_bits_from_f32,
                                     _f32_from_bf16_bits)
            f32 = arr_dt.astype(np.float32)
            # a NaN keeps its own bits, which bf16 rounding would make canonical
            # rather than keep
            arr_dt = np.where(np.isnan(f32), f32,
                              _f32_from_bf16_bits(_bf16_bits_from_f32(f32)))
        except ImportError:      # pragma: no cover
            pass
    flat = arr_dt.reshape(-1)
    n = min(int(flat.size), int(arr_size))
    return flat[:n], int(flat.size)


def _expected_array(spec_entry: dict, elem: str):
    """The plan's expected array for one buffer; None when it is unusable."""
    import numpy as np
    exp = spec_entry.get("expected") if isinstance(spec_entry, dict) else None
    if exp is None:
        return None
    try:
        if isinstance(exp, dict) and "values" in exp:
            exp = exp["values"]
        elif isinstance(exp, dict) and exp.get("dataset"):
            # the plan's wire shape {path, dataset, atol, rtol}: the array is in its inputs.h5
            import h5py
            path = exp.get("path")
            if not path or os.path.islink(path) or not os.path.isfile(path):
                return None
            with h5py.File(path, "r") as pf:
                if exp["dataset"] not in pf:
                    return None
                return np.asarray(pf[exp["dataset"]][()])
        elif isinstance(exp, dict):
            return None
        if isinstance(exp, (bytes, bytearray, memoryview)):
            return np.frombuffer(bytes(exp), dtype=_NP_DTYPE.get(elem, "float32"))
        arr = np.asarray(exp)
        return None if arr.dtype == object else arr
    except (TypeError, ValueError, OSError, KeyError):
        return None


def per_gpu_names(taken, bufs: list, n: int) -> Tuple[dict, dict]:
    """``({(param, gpu): dataset}, {buffer name: why it was renamed}`` for every GPU's copy of
    each buffer in ``bufs`` (``[(param, name)]`` in param order), none of them in ``taken``.

    A buffer's copies are ``<name>_0`` to ``<name>_<n-1>``. When any of those is taken (a
    buffer already called ``out_1`` beside one called ``out``, or another buffer's copy), all of
    that buffer's copies take ``<name>__p<param>_<gpu>`` instead, with ``__<k>`` after it for the
    first k that frees all n. An output's bare name counts as taken too, because ``a_1`` reads
    ``out_a_1`` wherever no dataset is called ``a_1`` (h5x.resolve_dataset), and a copy of that
    name would silently take the lookup over. Deterministic: the same buffers always get the
    same names, so two runs' files line up, and the reply's ``per_gpu_h5.renamed`` says why."""
    used = set(taken) | {k[4:] for k in taken if k.startswith("out_")}
    names: dict = {}
    renamed: dict = {}
    for pi, pname in bufs:
        cands = [f"{pname}_{g}" for g in range(n)]
        k = 0
        while any(c in used for c in cands):
            k += 1
            tail = "" if k == 1 else f"__{k - 1}"
            cands = [f"{pname}__p{pi}_{g}{tail}" for g in range(n)]
        if k:
            renamed[pname] = (f"{pname}_0 to {pname}_{n - 1} would collide with a dataset of "
                              f"this file, so its copies are {cands[0]} to {cands[-1]}")
        for g, c in enumerate(cands):
            names[(pi, g)] = c
            used.add(c)
    return names, renamed


def input_set_words(label, others="") -> str:
    """The words a report's header uses for the input set a run's data comes from, "" when the
    file does not say (a run from before input sets, or a plain run on its own inputs)."""
    if not label:
        return ""
    n = others.count(", ") + 1 if others else 0
    return f"data from {label}" + (f"; the {n} other input {'set was' if n == 1 else 'sets were'} "
                                   "judged and not saved" if n else "")


def write_run_h5(cfg: _OpConfig, name: str, run_id: str, meta: list,
                 sides: list, args_spec: Optional[list] = None,
                 attrs: Optional[dict] = None, *, per_gpu: Optional[list] = None,
                 per_gpu_report: Optional[dict] = None,
                 held: Optional[set] = None,
                 same_run: tuple = (),
                 saved: Optional[dict] = None) -> Tuple[Optional[str], Optional[str]]:
    """Write the run file. ``sides`` is ``[(label, outputs)]``, the last being
    the run under test. Returns ``(relative_path, None)`` or ``(None, reason)``;
    advisory, never fails the run.

    ``saved`` (:func:`saved_caps`) is ``{param: the most values kept}`` of each capped output: its
    ``out_``, ``ref_`` and ``diff_`` datasets keep at most that many leading values, its ``saved``
    attribute names the cap, and a staged rest is fetched only up to it. ``held`` is decided before
    the cap, from what the run read back, so the reply the run sends is the same at any cap.

    ``per_gpu`` (``RunResult.per_gpu``) adds every GPU's copies; ``per_gpu_report``, a dict,
    then receives what they added: ``gpus``, ``datasets`` per buffer, ``bytes`` and ``renamed``.
    ``held``, when given, gets each ``("got" | "ref",
    param)`` whose values the file stores whole: the last side's buffers, and the first side's
    outputs when present in a compare run. It is filled only once the
    file is written, as no reply may cut values a failed write never kept. ``same_run`` names the
    file ids of the run's other .h5 files (a pair's sides), which the .h5 rule (:func:`_prune`)
    counts as this one run."""
    try:
        import h5py  # noqa: F401
        import numpy as np  # noqa: F401
    except ImportError as e:               # pragma: no cover
        return None, f"h5py unavailable: {e}"
    if not sides:
        return None, "no executed side to write"
    rid = str(run_id or "")
    if not _RUN_ID_RE.fullmatch(rid):
        return None, "invalid run id"
    d, err = _artifact_subdir(cfg.workdir, name, "runs")
    if err is not None:
        return None, err
    got_label, got_outputs = sides[-1]
    ref_label, ref_outputs = (sides[0] if len(sides) > 1 else (None, None))
    by_ref = {o["param"]: o for o in (ref_outputs or []) if o}
    path = os.path.join(d, rid + ".h5")
    written = []
    kept: set = set()
    # the head outputs' whole buffers a pending run's follow job kept, by KernelBox name (run_follow.py), and those
    # the file names to fetch later (serve/h5_fetch.py), which a pending run's finish reports (mcp_result.note_return)
    from .. import mcp_result
    kept_heads = mcp_result.paged_now()
    published: list = []
    try:
        import h5py
        import numpy as np
        # owner-only, as it always was; no fsync, because every run writes one
        with atomic_path(path, create_mode=0o600, fsync=False) as tmp, h5py.File(tmp, "w") as f:
            def _uniq(key, pi):
                # flat names can collide (input `out_y` beside output `y`), and so can the first
                # other name (an input named `expected_y__p2`): the first free one is taken
                if key not in f:
                    return key
                alt, n = f"{key}__p{pi}", 2
                while alt in f:
                    alt, n = f"{key}__p{pi}_{n}", n + 1
                return alt

            def _put(key, data, shape, count, **attrs):
                """ND when the values cover the whole buffer and a shape is
                known, else flat with a `shape` attr."""
                arr_ = data
                nd = bool(shape) and int(arr_.size) == int(count) \
                    and _prod(shape) == int(arr_.size)
                if nd:
                    arr_ = arr_.reshape([int(x) for x in shape])
                ds_ = f.create_dataset(key, data=arr_)
                for k_, v_ in attrs.items():
                    ds_.attrs[k_] = v_
                ds_.attrs["count"] = int(count)
                ds_.attrs["read_back"] = int(data.size)
                if shape and not nd:
                    ds_.attrs["shape"] = [int(x) for x in shape]
                written.append(key)
                return ds_

            any_full = []

            def _mark_full(ds_, o_):
                # a store short of the buffer: marked, and no `full_` prefix,
                # so the upgrade keeps it
                if isinstance(o_, dict) and o_.get("full_truncated"):
                    ds_.attrs["truncated"] = 1
                    fe = o_.get("full_elements")
                    if isinstance(fe, int) and not isinstance(fe, bool):
                        ds_.attrs["stored_elements"] = int(fe)
                # a HEAD glimpse: maybe_fetch_full() reads these attrs
                fl = o_.get("full") if isinstance(o_, dict) else None
                if not (isinstance(fl, dict) and fl.get("file")):
                    return
                raw = kept_heads.get(str(fl["file"]))
                if isinstance(raw, bytes):
                    # a pending run's finish, whose follow job kept this whole buffer in the run's
                    # snapshot and deleted KernelBox's copy (serve/run_follow.py): the file is
                    # published whole, so no fetch (serve/h5_fetch.py) looks for it at KernelBox
                    key = key_of(ds_)
                    glimpse = {k: ds_.attrs[k] for k in ds_.attrs.keys()}
                    del f[key]
                    _full_dataset(f, key, _full_array(raw, str(glimpse.get("elem") or "f32")), glimpse)
                    return
                ds_.attrs["full_file"] = str(fl["file"])
                published.append(str(fl["file"]))
                if fl.get("sha256"):
                    ds_.attrs["full_sha256"] = str(fl["sha256"])
                if fl.get("nbytes"):
                    ds_.attrs["full_nbytes"] = int(fl["nbytes"])
                any_full.append(key_of(ds_))

            def key_of(ds_):
                return ds_.name.lstrip("/")

            for o in got_outputs or []:
                if not o or not o.get("values"):
                    continue
                pi = o["param"]
                m = meta[pi] if pi < len(meta) else {}
                pname = str(o.get("name") or m.get("name") or f"p{pi}")
                elem = str(o.get("elem") or m.get("elem") or "f32")
                role = m.get("role") or "output"
                shape = o.get("shape") or m.get("shape")
                arr = _to_array(o["values"], elem)
                count = int(o.get("count") or arr.size)
                if role == "input":
                    _mark_full(_put(_uniq(pname, pi), arr, shape, count,
                                    param=int(pi), elem=elem, role="input"),
                               o)
                    kept.add(("got", pi))
                    continue
                # separate compare side 0 (ref_<pname>) from plan expected (expected_<pname>)
                spec = (args_spec[pi] if args_spec and pi < len(args_spec)
                        else None)
                exp_plan = _expected_array(spec, elem) if spec is not None else None
                exp_side0 = (_to_array(by_ref[pi]["values"], elem)
                             if pi in by_ref and by_ref[pi].get("values") else None)
                ref_arr = None
                exp_arr = None
                exp_count = count
                set_row = None
                if exp_side0 is not None:
                    # both sides to the shorter, so a diff never refuses; the file
                    # keeps every value the run read back, which the readback
                    # preview promises (serve/run/readback.py:saves_of)
                    ref_arr, _ = _prep_ref_arr(exp_side0, arr.dtype, elem, arr.size)
                    arr = arr[:ref_arr.size]
                if exp_plan is not None:
                    exp_arr, exp_count = _prep_ref_arr(exp_plan, arr.dtype, elem, arr.size)
                    if ref_arr is None:
                        arr = arr[:exp_arr.size]
                    exp_facts = spec.get("expected") if isinstance(spec, dict) else None
                    set_row = (exp_facts.get("set_row") if isinstance(exp_facts, dict)
                               else None)
                # held as read back, before "Saved outputs" caps what the file keeps
                if arr.size == len(o["values"]):
                    kept.add(("got", pi))
                if ref_arr is not None and ref_arr.size == len(by_ref[pi]["values"]):
                    kept.add(("ref", pi))
                cap = (saved or {}).get(pi)
                ds = _put(_uniq("out_" + pname, pi), _capped(arr, cap), shape, count, param=int(pi),
                          elem=elem, role="output", **_saved_attrs(cap, o, count, pname, arr.size))
                # the reference and differences beside the output are cut to the same cap, but only out_
                # ever fetches a staged rest, so their attrs count only the values read back: a cap that cut
                # none of those gives them no saved_cut or note, and their saved still names the cap that a
                # rerun must lift too (launch/inputs.py whole_rerun)
                cut = _saved_attrs(cap, {}, count, pname, arr.size)
                # a staged rest is fetched only while the cap lets the file keep more than it holds
                if cap is None or cap > arr.size:
                    _mark_full(ds, o)
                # the buffer's elem too: a bf16 reference is float32 like its
                # output, and readers name both bfloat16 by it (h5x.held)
                if ref_arr is not None:
                    _put(_uniq("ref_" + pname, pi), _capped(ref_arr, cap), shape, count,
                         param=int(pi), elem=elem, expected_from=str(ref_label or "original"),
                         role="ref", **cut)
                if exp_arr is not None:
                    exp_cut = _saved_attrs(cap, {}, count, pname, exp_arr.size)
                    _put(_uniq("expected_" + pname, pi), _capped(exp_arr, cap), shape, exp_count,
                         param=int(pi), elem=elem, expected_from="plan",
                         role="expected", **({"set_row": int(set_row)} if set_row else {}),
                         **exp_cut)
                # diff_abs_ and diff_rel_ compare against ref_<pname> in compare mode,
                # else against expected_<pname> in solo runs (unless set_row is set)
                ref = ref_arr if ref_arr is not None else (
                    exp_arr if exp_arr is not None and not set_row else None)
                if ref is None:
                    continue
                # NaN on both sides agrees (NaN), the same infinity agrees (0),
                # any other non-finite disagreement is infinite
                with np.errstate(invalid="ignore"):     # a signalling NaN widens quietly here
                    a64 = arr.astype(np.float64)
                    r64 = ref.astype(np.float64)
                fin = np.isfinite(a64) & np.isfinite(r64)
                both_nan = np.isnan(a64) & np.isnan(r64)
                same = (a64 == r64) | both_nan
                dabs = np.zeros(a64.size, dtype=np.float64)
                dabs[fin] = np.abs(a64[fin] - r64[fin])
                dabs[~fin & both_nan] = np.nan
                dabs[~fin & ~both_nan & ~same] = np.inf
                if arr.dtype.kind in "iu" or ref.dtype.kind in "iu":
                    # float64 keeps 53 bits, so distinct 64-bit ints (or a 64-bit
                    # int and a float) can compare equal: any differing position
                    # reports at least 1
                    if arr.dtype == ref.dtype:
                        ne_i = np.asarray(arr != ref, dtype=bool)
                    elif arr.dtype.kind in "iub" and ref.dtype.kind in "iub":
                        # both integers (an int16 output beside an int64 expected, numpy's
                        # default), compared exactly in integers without Python numbers
                        ne_i = _ints_differ(arr, ref)
                    elif _exact_in_f64(arr.dtype) and _exact_in_f64(ref.dtype):
                        # both convert to float64 exactly (an int8 output with a float32
                        # reference), so a64 and r64 compare exactly, without the object
                        # arrays that cost a Python number a value
                        ne_i = np.asarray(a64 != r64, dtype=bool)
                    else:
                        # a 64-bit integer beside a float, which float64 cannot hold
                        # exactly: Python numbers compare exactly
                        ne_i = np.asarray(np.not_equal(arr.astype(object),
                                                       ref.astype(object)),
                                          dtype=bool)
                    dabs[ne_i & (dabs == 0.0)] = 1.0
                # |Δ| / |ref| by the real reference (a subnormal one too); a difference from a
                # zero reference is inf and an equal zero 0, as verdict._rel words them
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    rel = np.where(dabs == 0.0, 0.0, dabs / np.abs(r64))
                # identical: every value equals its reference (a NaN only where both are), so
                # the H5 Explorer opens the values rather than an all-zero |Δ| (h5view.js viewOf);
                # decided over every value compared, before the cap
                _put(_uniq("diff_abs_" + pname, pi),
                     _capped(dabs, cap).astype(diff_abs_dtype(arr.dtype, ref.dtype)), shape,
                     count, param=int(pi), role="diff_abs",
                     identical=int(bool(np.all((dabs == 0.0) | both_nan))), **cut)
                _put(_uniq("diff_rel_" + pname, pi),
                     _capped(rel, cap).astype(np.float32), shape, count,
                     param=int(pi), role="diff_rel", **cut)
            if per_gpu:
                _write_per_gpu(f, per_gpu, meta, _put, per_gpu_report, saved)
            if any_full:
                f.attrs["full_pending"] = 1
                # The boundary that holds the blobs (task-store volumes are per
                # boundary, and the default moves). current_boundary_name(), not
                # selected_boundary(), which is None when the name comes from
                # the registry's own default; "" is the single-boundary path.
                try:
                    f.attrs["full_boundary"] = _mcp.current_boundary_name() or ""
                except Exception:
                    pass
            import json
            f.attrs["buffer_manifest"] = json.dumps([
                {"param": i, "name": str(m.get("name") or f"p{i}"),
                 "role": "input" if m.get("role") == "input" else "output"}
                for i, m in enumerate(meta) if isinstance(m, dict) and m.get("kind") == "buffer"
            ])
            f.attrs["convention"] = RUN_CONVENTION
            f.attrs["producer"] = "kernelscope sassrun"
            f.attrs["run_id"] = rid
            f.attrs["artifact"] = str(name)
            f.attrs["written_at"] = utc_stamp()
            # UTC ns: what orders runs. Never the mtime, which an open rewrites.
            f.attrs["written_ns"] = np.int64(time.time_ns())
            if got_label:
                f.attrs["got_side"] = str(got_label)
            if ref_label:
                f.attrs["ref_side"] = str(ref_label)
            for k, v in (attrs or {}).items():
                if v is None:
                    continue
                if isinstance(v, (str, int, float, bool)):
                    f.attrs[k] = v
                else:
                    import json
                    f.attrs[k] = json.dumps(v)
    except BaseException as e:
        return None, f"{type(e).__name__}: {e}"
    if held is not None:
        held |= kept
    for ref in published:
        mcp_result.note_return("published", ref)
    # the directories alone, so a prune left for after the reply keeps nothing else of the op
    prune = (d, SimpleNamespace(data_dir=getattr(cfg, "data_dir", None), workdir=cfg.workdir),
             (run_id, *same_run))
    if _DEFERRING is threading.current_thread():
        _AFTER_REPLY.append(prune)
    else:
        with stages.span("h5:prune"):
            run_prunes([prune])
    rel = os.path.relpath(path, os.path.realpath(cfg.workdir))
    return rel, None


# The thread of a lane worker's loop while it runs one op (prunes_after_reply), or None. Only a
# write_run_h5 on that thread leaves its prune in _AFTER_REPLY, which the loop takes before it sends
# the op's reply and runs once the reply has gone (op_worker._worker_loop). Every other write prunes
# inside write_run_h5: a test's or the CLI's, and a background thread's in a worker, such as an early
# run's daemon thread (serve/early_run.py) or a fork's run that outlives its join
# (serve/inline_sass_apply.py:_Fork), since no reply of their own would ever run a queued prune. A
# thread, not a contextvar: asyncio.to_thread and run/execute.py:_beside, which runs its thread in
# contextvars.copy_context(), carry a contextvar into another thread, and such a thread's write could
# land after the loop's take. (A plain ThreadPoolExecutor copies none.)
_DEFERRING: Optional[threading.Thread] = None
# Each entry is ``(runs directory, its data dir and workdir, the file ids to spare)``. Only the
# loop's thread adds to it or takes from it.
_AFTER_REPLY: list = []


@contextlib.contextmanager
def prunes_after_reply():
    """While the block runs, a write_run_h5 on this thread leaves its prune for take_prunes. The lane
    worker's loop puts this around each op it runs (op_worker._worker_loop), and it ends with the op,
    so nothing of it outlives the op, a test that runs the loop in its own process included."""
    global _DEFERRING
    _DEFERRING = threading.current_thread()
    try:
        yield
    finally:
        _DEFERRING = None


def take_prunes() -> list:
    """The prunes the op left (prunes_after_reply), oldest first, which the caller now runs with
    run_prunes; [] when it left none."""
    taken = list(_AFTER_REPLY)
    _AFTER_REPLY.clear()
    return taken


def run_prunes(prunes: list) -> None:
    """Run each of ``prunes`` (write_run_h5's entries) in order. A prune that fails is said in one
    line (_say_prune_failed), and the next one still runs, so a failure never reaches a reply."""
    for d, cfg, spare in prunes:
        try:
            _prune(d, cfg, spare)
        except Exception as e:                  # noqa: BLE001 - best-effort, as the rule always was
            _say_prune_failed(d, e)


def _say_prune_failed(d: str, e: BaseException) -> None:
    """One line on stderr about a prune of ``d`` that failed. In the box's own serve a lane worker's
    stderr is the serve's own, which every worker inherits, so the line lands in the serve's log beside
    the worker's other lines. A person's serve has no such log: its backend and each of its workers
    point their stdout and stderr at /dev/null (serve/personal_backend.py:confine_worker), and no other
    route carries a worker's own lines anywhere, so there the line is lost. That is a limit of a
    person's serve, not a channel this adds."""
    print(f"[run-h5] the .h5 prune of {d} failed, so some older .h5 may stay until the kernel's next "
          f"run: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def in_flight(cfg: _OpConfig, file_ids):
    """Mark a run's .h5 files (their ``file_ids``: both of a pair's sides, else the run's id) as in
    flight for the block. The caller opens it before the first .h5 is written, and the single-run
    path before its power files too, because an early run's thread may hold no lease of its
    kernel's family. A pair's and a ktime run's power files are written under the op's
    family lease, which the size rule's scratch tier also waits for. The caller closes it after
    the step where this op stores the run: the publish of a run or a pair, or the hold of a phase-A
    run whose build's verify has already landed (run/execute.py, pair_ops.py). From then on the run
    is ranked like any other, and so is one this op leaves unstored: a phase-A run still waiting for
    its verify or a pending apply. Other runs' .h5 rule passes over a run in
    flight (:func:`_prune_h5`). Each mark is a file ``<id>.lock`` under the workdir's
    :data:`IN_FLIGHT_DIR`, which this op holds with flock, so an op that dies, however it dies, lets
    its marks go, and the next prune applies the rule to its files. Its mark stays behind as an
    empty file that nothing reads as held. Best-effort, as the rule is: a mark that cannot be made
    leaves its file unmarked."""
    held = []
    # a link planted at IN_FLIGHT_DIR is never followed: the marks are not made, and every prune
    # refuses to remove anything while it stands (_in_flight)
    d, _why = _checked_dir(cfg.workdir, IN_FLIGHT_DIR, "in-flight directory", "the server workdir")
    if d is not None:
        with contextlib.suppress(OSError):
            os.chmod(d, 0o700)
    for fid in file_ids:
        if d is None or not (isinstance(fid, str) and _RUN_ID_RE.fullmatch(fid)):
            continue
        path, fd = os.path.join(d, fid + _MARK_SUFFIX), None
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            # a prune's probe holds it for a moment at most, and no op marks one id twice
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            if fd is not None:
                os.close(fd)
            continue
        held.append((path, fd))
    try:
        yield
    finally:
        for path, fd in held:
            with contextlib.suppress(OSError):
                os.unlink(path)
            os.close(fd)


def _in_flight(workdir: str) -> set:
    """The file ids of the workspace's runs in flight: each id whose mark (:func:`in_flight`) a live
    op holds, or whose mark cannot be opened, which keeps its files. A mark nobody holds is a
    finished or dead op's, so its run faces the rule. A directory that cannot be listed raises
    OSError, so the rule removes nothing, and so does a directory that is a link or resolves
    outside the workdir."""
    d, why = _checked_dir(workdir, IN_FLIGHT_DIR, "in-flight directory", "the server workdir",
                          create=False)
    if d is None:
        raise OSError(why)
    try:
        names = os.listdir(d)
    except FileNotFoundError:
        return set()
    out = set()
    for name in names:
        fid = name[:-len(_MARK_SUFFIX)]
        if not (name.endswith(_MARK_SUFFIX) and _RUN_ID_RE.fullmatch(fid)):
            continue
        path = os.path.join(d, name)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except FileNotFoundError:
            continue                            # its op finished since the listing
        except OSError:
            out.add(fid)
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            out.add(fid)                        # held: the run is in flight
        finally:
            os.close(fd)
    return out


def _capped(arr, cap: Optional[int]):
    """The leading ``cap`` values of ``arr`` that "Saved outputs" lets a run's .h5 keep (None: all)."""
    return arr if cap is None else arr[:cap]


def _saved_attrs(cap: Optional[int], o: dict, count: int, name: str, held: int) -> dict:
    """The attrs of output ``name``'s dataset that "Saved outputs" caps at ``cap`` (None: no cap,
    :func:`saved_caps`): ``saved`` names the cap and ``saved_by`` what set it, where not Saved
    outputs below the server's most ("ceiling" or "plan"). Where the cap itself left out values the
    file would hold without it (``held``, of what the run read back) or would fetch (a staged rest
    reaches ``count``, or the store's own ``full_elements``), ``saved_cut`` is how many values that
    is (always more than ``saved``, so an [expected] or seed refusal knows whether the read-back
    was short too: launch/inputs.py whole_rerun) and ``saved_note`` is the sentence the page shows
    (:func:`saved_words`), so an output that only read back less gets no note. write_run_h5 passes an
    empty ``o`` for an output's ref_ and diff_ datasets, which no fetch fills, so theirs count only
    ``held``."""
    if cap is None:
        return {}
    by = "plan" if isinstance(cap, PlanCap) else "ceiling" if isinstance(cap, CeilingCap) else None
    reach = int(held)
    if isinstance(o.get("full"), dict) and o["full"].get("file"):
        stored = o.get("full_elements") if o.get("full_truncated") else None
        reach = max(reach, int(stored) if isinstance(stored, int) else int(count))
    return {"saved": int(cap), **({"saved_by": by} if by else {}),
            **({"saved_cut": reach, "saved_note": saved_words(int(cap), name, by)} if cap < reach else {})}


def _write_per_gpu(f, per_gpu: list, meta: list, put, report: Optional[dict],
                   saved: Optional[dict] = None) -> None:
    """Every GPU's copies into the open run file ``f`` (``put`` is write_run_h5's dataset
    writer), each with attrs ``gpu``, ``param``, ``buffer``, ``role`` and ``captured``, and
    ``report``. An output's copies keep only what "Saved outputs" lets its own dataset keep
    (``saved``, :func:`saved_caps`)."""
    n = len(per_gpu)
    bufs = []
    for pi, m in enumerate(meta):
        if isinstance(m, dict) and m.get("kind") == "buffer" and any(
                (b["outputs"][pi] or {}).get("values") for b in per_gpu):
            bufs.append((pi, str(m.get("name") or f"p{pi}")))
    names, renamed = per_gpu_names(set(f.keys()), bufs, n)
    by_buffer, total = {}, 0
    for pi, pname in bufs:
        m = meta[pi]
        role = "input" if m.get("role") == "input" else "output"
        for b in per_gpu:
            g = int(b["gpu"])
            # mcp_result.per_gpu_readback lists every param, with captured on each copy
            o = b["outputs"][pi]
            if not o or not o.get("values"):
                continue
            elem = str(o.get("elem") or m.get("elem") or "f32")
            arr = _to_array(o["values"], elem)
            count = int(o.get("count") or arr.size)
            cap = (saved or {}).get(pi) if role == "output" else None
            attrs = _saved_attrs(cap, o, count, pname, arr.size)
            arr = _capped(arr, cap)
            key = names[(pi, g)]
            put(key, arr, m.get("shape"), count, param=int(pi),
                elem=elem, role=role, gpu=g, buffer=pname, captured=o["captured"], **attrs)
            total += int(arr.nbytes)
            by_buffer.setdefault(pname, []).append(key)
    if report is not None:
        report.update({"gpus": n, "datasets": by_buffer, "bytes": total,
                       **({"renamed": renamed} if renamed else {})})


def reply_fields(cfg: _OpConfig, rel: Optional[str], error: Optional[str]) -> dict:
    """What a run's reply says of the file :func:`write_run_h5` returned (``rel``, or None and
    ``error``): ``h5_path``, or ``h5_note`` when it was not written."""
    if not rel:
        return {"h5_note": f"run .h5 not written: {error}"} if error else {}
    return {"h5_path": rel}


# Serializes upgrades in this process when no workdir names a cross-process lock
# (_upgrade_locked); the tmp copy plus os.replace keeps any one rewrite whole.
_FETCH_LOCK = forksafe.fresh(threading.Lock())
# How many lock files a workdir's upgrades share (_upgrade_locked): fixed names, so no lock file is
# left behind per run, and enough of them that two unrelated runs rarely wait on each other's fetch
# (an upgrade may take its whole budget, which would stall a lane worker's read).
_UPGRADE_STRIPES = 256

# fetch_blob's wait for a blob the GPU container has not committed (a sub-second race).
_COMMIT_WAIT_S = 20.0
# Past this age a file cannot be racing that commit: no wait, or a stale file
# hung for minutes.
_COMMIT_RACE_S = 120.0
# Whole-upgrade fetch budget; leftovers keep ``full_pending`` and a later open
# resumes. The rewrite runs after it within the op's 300 s bulk tier, so the
# budget must stay well under the tier.
_UPGRADE_BUDGET_S = 60.0
# Only a "not there" failure stops the commit wait: a transport or hash error
# says nothing about the commit.
_MISSING_BLOB_RE = re.compile(r"not on the task-store volume|no such blob"
                              r"|not found", re.I)


def full_pending(path: str) -> bool:
    """Whether ``path`` is a run .h5 that holds only a head of some buffer, so opening it asks
    KernelBox for the rest (:func:`maybe_fetch_full`). It reads only the file's attributes, and a
    file h5py cannot open has nothing to page home."""
    return bool(full_pending_state(path))


def full_pending_state(path: str) -> Optional[bool]:
    """:func:`full_pending`, or None when ``path`` is there but refuses an open, as under another process's HDF5
    lock, so whether it waits is unknown."""
    got = full_pending_written(path)
    return None if got is None else got[0]


def full_pending_written(path: str) -> Optional[Tuple[bool, float]]:
    """``(`` :func:`full_pending` ``, its written time in s, 0.0 with none)`` of ``path`` from one open of its
    attributes, or None when it is there but refuses an open. The time is :func:`_written`'s."""
    try:
        import h5py
    except ImportError:
        return False, 0.0
    try:
        with h5py.File(path, "r") as f:
            waits = full_pending_attrs(f.attrs)
            ns = f.attrs.get("written_ns")
    except OSError:
        return None if os.path.lexists(path) else (False, 0.0)
    except (KeyError, ValueError):
        return False, 0.0
    return waits, _ns_seconds(ns)


def pending_keys(path: str) -> list:
    """The datasets of ``path`` whose full copy waits on KernelBox (their ``full_file``)."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            return [k for k in f.keys() if str(f[k].attrs.get("full_file") or "")]
    except (ImportError, OSError, KeyError, ValueError):
        return []


def pending_files(cfg, name: str, run_id: str) -> Optional[list]:
    """The KernelBox names (``full_file``) of the full buffers that run ``run_id``'s published .h5 of kernel ``name``
    waits to fetch (:func:`maybe_fetch_full`), [] when there is no such file or it waits for none, or None when a
    lookup could not finish, so the caller drops nothing. The .h5 is the scratch file in the kernel's runs directory,
    or, once the run is stored, its payload item, into which records.attach_run_payload moves that file: a finish
    whose worker died after the move published the run's .h5 there alone. A payload item the
    store refuses, a stored .h5 that cannot be read, or one a fetch kept replacing on every read leaves the lookup
    unfinished: it would have found nothing, and the caller would have dropped buffers the .h5 still
    names, as an error on one payload item skipped the items after it. So does a scratch .h5 that is there but
    refuses an open, as one under another process's HDF5 lock does."""
    if not _RUN_ID_RE.fullmatch(str(run_id)):
        return []
    refs = set()
    d, err = _artifact_subdir(cfg.workdir, name, "runs", create=False)
    if err is None:
        scratch = os.path.join(d, f"{run_id}.h5")
        found = _waiting_files(scratch)
        if found is None and os.path.lexists(scratch):
            return None
        refs.update(found or ())                  # None: no scratch file, as once its run is stored
    if getattr(cfg, "data_dir", None):
        from lineinfo_split.items import run_payloads
        try:
            for doc in run_payloads.of_run(cfg.data_dir, run_id, run_payloads.H5):
                found = _item_waiting_files(cfg.data_dir, doc["id"])
                if found is None:
                    return None
                refs.update(found)
        except (items.ItemError, OSError):
            return None
    return sorted(refs)


# How many times pending_files reads a stored run's .h5 whose publication a fetch keeps replacing while it reads
_REREADS = 5


def _item_waiting_files(data_dir: str, iid: str) -> Optional[list]:
    """:func:`_waiting_files` of payload item ``iid``'s live .h5, [] when the item is gone, or None when it cannot be
    read. A background fetch that publishes an upgrade replaces the item's publication and removes the one before it
    (:func:`_fetch_full_item`), so a file found gone when it is opened is read again from the item's new publication:
    an upgrade the fetch's budget cut short still names the buffers it left at KernelBox, which the follow job would
    otherwise drop. A file opened before the replacement names those and the ones the upgrade
    landed, whose copies the fetch deletes anyway, so either read keeps every buffer still to fetch. A file that
    cannot be read though no fetch replaced it, or a publication replaced on all :data:`_REREADS` reads, is None."""
    from lineinfo_split.items import run_payloads
    for _ in range(_REREADS):
        found = items.locate(data_dir, run_payloads.KIND, iid)
        if found is None:
            return []                          # the run rule removed it
        directory, doc = found
        refs = _waiting_files(run_payloads.file_path(data_dir, doc, directory=directory))
        if refs is not None:
            return refs
        if items.publication_name(data_dir, run_payloads.KIND, iid) == os.path.basename(directory):
            return None                        # unreadable, and no fetch replaced it
    return None


def _waiting_files(path: str) -> Optional[list]:
    """The ``full_file`` of each dataset of run .h5 ``path`` whose full buffer waits at KernelBox, [] when the file
    waits for none (:func:`full_pending`), read in one open, or None when it cannot be opened."""
    try:
        import h5py
    except ImportError:
        return []
    try:
        with h5py.File(path, "r") as f:
            if not full_pending_attrs(f.attrs):
                return []
            return [str(f[k].attrs["full_file"]) for k in f.keys() if str(f[k].attrs.get("full_file") or "")]
    except (OSError, KeyError, ValueError):
        return None


def maybe_fetch_full(path: str, cfg=None, *, until: Optional[float] = None):
    """Page a HEAD run .h5 up to full length from the boundary. Never raises:
    the report ({"upgraded", "failed"}, ``gone`` when the file was removed or replaced meanwhile),
    or None when nothing is needed. A stored run's .h5 (a payload item, which never changes) is
    upgraded by republishing its payload under the same id (:func:`_fetch_full_item`), so its
    reference reads the full file afterwards; any other file of the item store is never rewritten.
    It removes no run's .h5: only a new run's write does. Once the full file is in place, KernelBox's
    copy of each buffer it holds is deleted (:func:`_drop_copies`). ``until`` (time.monotonic) ends
    the upgrade's waits for its locks and its fetches, as a read's deadline (serve/h5_fetch.py full):
    a buffer not fetched by then is ``deferred``, and None follows a lock still held elsewhere."""
    if not full_pending(path):
        return None
    from rsi_core import serve_mode as _serve_mode
    try:
        cpu_only = _serve_mode.cpu_only()
    except ValueError:
        cpu_only = True
    if cpu_only:
        # a cpu-only server calls no KernelBox: the file stays as it is, its full_* references
        # kept for a server that can page them home
        return {"upgraded": [], "failed": {"full": "the full data is on KernelBox, and this "
                                                    "server runs nothing on a GPU"}}
    item = None
    if getattr(cfg, "data_dir", None):
        from ..launch.roots import item_ref
        from lineinfo_split.items import run_payloads
        item = run_payloads.owning_item(cfg.data_dir, path)
        if item is None and item_ref(cfg, path) is not None:
            return None                        # an item's file, never rewritten in place
    try:
        with _upgrade_locked(cfg, item["id"] if item is not None else os.path.realpath(path),
                             until=until):
            if item is not None:
                out = _fetch_full_item(cfg, item, until=until)
            else:
                out = _fetch_full(path, data_dir=getattr(cfg, "data_dir", None), until=until)
    except Exception:
        return None                            # a failed upgrade never fails the open
    _drop_copies(out.pop("_landed", None))
    return out


@contextlib.contextmanager
def _upgrade_locked(cfg, key: str, until: Optional[float] = None):
    """Hold the upgrade lock of run ``key`` across processes (a lane worker's read and the serve's
    background fetch are two), so a second upgrade waits and then reads the first one's result
    instead of fetching the same buffers again and writing its own marks. An flock, so
    threads of one process wait on it too. Without a workdir only _FETCH_LOCK serializes. With
    ``until`` (time.monotonic) it waits no longer than that, then raises rsi_core.io.LockBusy."""
    workdir = getattr(cfg, "workdir", None)
    if not workdir:
        yield
        return
    from rsi_core.io import LockBusy, locked
    d = os.path.join(workdir, FETCH_DIR)
    os.makedirs(d, mode=0o700, exist_ok=True)
    import zlib
    lock = os.path.join(d, "upgrade-%x" % (zlib.crc32(key.encode()) % _UPGRADE_STRIPES))
    if until is None:
        with locked(lock):
            yield
        return
    with contextlib.ExitStack() as held:
        while True:
            try:
                held.enter_context(locked(lock, blocking=False))
                break
            except LockBusy:
                if time.monotonic() >= until:
                    raise
                time.sleep(0.05)
        yield


@contextlib.contextmanager
def _held(lock, until: Optional[float]):
    """``lock`` (a threading lock) held for the block -> whether it was got, waiting no longer
    than ``until`` (time.monotonic; None: as long as it takes)."""
    got = lock.acquire() if until is None else lock.acquire(
        timeout=max(0.0, until - time.monotonic()))
    try:
        yield got
    finally:
        if got:
            lock.release()


def _drop_copies(landed) -> None:
    """Delete KernelBox's parked copies (``landed``: ``(boundary pin, [(returns/ path, bytes)])``)
    of buffers whose full data is now in the run's file, best-effort: the age sweep removes any
    that stays. A returns/ name carries a nonce per write, so no other run's buffer shares one."""
    if not landed or not landed[1]:
        return
    import contextlib
    from .. import kbox_client
    pin, refs = landed
    with contextlib.suppress(Exception), \
            (_mcp.using(pin) if pin is not None else contextlib.nullcontext()):
        for ref, nbytes in refs:
            with contextlib.suppress(Exception):
                kbox_client.delete_blob(ref, nbytes)


def _fetch_full_item(cfg, item: dict, until: Optional[float] = None) -> Optional[dict]:
    """The upgrade of a payload's .h5, which never changes: it is written to a copy that replaces
    the payload under the same id, in one step, so its reference reads the full file and two
    upgrades at once leave one of theirs -> the report, with the new file's ``path``. The copy
    keeps the payload's owner and age, so an upgrade never renews a run. It publishes only while
    the payload is still the publication it copied: one the run rule removed meanwhile stays
    removed, and one another upgrade replaced keeps that upgrade (the report says ``gone``). The
    buffers are paged into a file of the workdir's :data:`FETCH_DIR` first, so the item stage, which
    holds the kernel's family and the store's gate, lives only for the copy and the publish: a
    kernel delete or a store import never waits out a fetch."""
    from lineinfo_split.items import run_payloads
    found = items.locate(cfg.data_dir, run_payloads.KIND, item["id"])
    if found is None:
        return {"upgraded": [], "failed": {}, "gone": True}
    directory, item = found
    path, copied = run_payloads.file_path(cfg.data_dir, item, directory=directory), \
        os.path.basename(directory)

    def still_copied():
        if items.publication_name(cfg.data_dir, run_payloads.KIND, item["id"]) != copied:
            raise items.ItemError("item_gone", "the run's .h5 was removed or replaced while its "
                                  "full buffers were fetched")
    meta = item["meta"]
    owner = item.get("owner") or None
    tmp_dir = os.path.join(cfg.workdir, FETCH_DIR)
    os.makedirs(tmp_dir, mode=0o700, exist_ok=True)
    fd, work = tempfile.mkstemp(prefix=_fetch_tmp_prefix(), suffix=".h5", dir=tmp_dir)
    os.close(fd)
    try:
        # copy2 keeps the time the commit-race wait reads
        shutil.copy2(path, work, follow_symlinks=False)
        ino = os.stat(work).st_ino
        out = _fetch_full(work, until=until)
        if os.stat(work).st_ino == ino:
            return out                         # nothing was rewritten
        st = items.Stage(cfg.data_dir, run_payloads.KIND, item["id"], dict(meta), item.get("kernel"),
                         (owner["kind"], owner["id"]) if owner else None, item.get("created_ns"),
                         role=items.role(item))
        try:
            shutil.copy2(work, st.file(meta["file"]), follow_symlinks=False)
            try:
                st.publish(replace=True, guard=still_copied)
            except items.ItemError as e:
                if e.code != "item_gone":
                    raise
                out.pop("_landed", None)
                return {"upgraded": [], "failed": {}, "gone": True}
        finally:
            st.close()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(work)
    return dict(out, path=run_payloads.file_path(cfg.data_dir, st.doc))


# The workdir directory where a stored run's upgrade pages its buffers before it publishes
# (_fetch_full_item), and the prefix of every upgrade's temporary file, there and in a runs
# directory (_fetch_full). The name carries its writer's pid (_fetch_tmp_prefix), so a sweep removes
# only the files of a process that is gone (sweep_upgrades).
FETCH_DIR = ".h5-fetch"
_FETCH_TMP_PREFIX = ".upg."
_FETCH_TMP_RE = re.compile(r"^\.upg\.(\d+)\..*\.h5$")


def _fetch_tmp_prefix() -> str:
    return f"{_FETCH_TMP_PREFIX}{os.getpid()}."


def _alive(pid: int) -> bool:
    """Whether process ``pid`` still runs on this host (its /proc entry; a pid this process cannot
    see counts as running, so its file stays)."""
    try:
        os.stat(f"/proc/{pid}")
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return True


# An upgrade runs at most a few minutes, so an upgrade file older than a day is a dead one's even
# when its pid now names another process, and one whose name says no pid (written before names
# carried it) goes after an hour, as the run rule's other temporary files do.
_FETCH_TMP_MAX_S = 86400.0
_FETCH_TMP_NOPID_S = 3600.0


def sweep_upgrades(workdir: str) -> None:
    """Remove the upgrades' temporary files a killed fetch left in ``workdir`` (its FETCH_DIR and
    each kernel's runs directory): each one whose writing process is gone, or that is older than
    a day, and an old-style one with no pid once it is an hour old. The pid rule applies only where
    this process sees every process (rsi_core.pidreclaim), since a writer in another pid namespace
    would look gone; there only the age rules do."""
    from rsi_core import pidreclaim
    by_pid = pidreclaim.sees_all_processes()
    dirs = [os.path.join(workdir, FETCH_DIR)] + [
        os.path.join(workdir, k, "runs") for k in _listdir(workdir)
        if not os.path.islink(os.path.join(workdir, k))]
    for d in dirs:
        if os.path.islink(d):
            continue
        now = time.time()
        for fn in _listdir(d):
            if not (fn.startswith(_FETCH_TMP_PREFIX) and fn.endswith(".h5")):
                continue
            p = os.path.join(d, fn)
            with contextlib.suppress(OSError):
                st = os.lstat(p)
                if not stat.S_ISREG(st.st_mode):
                    continue
                m, age = _FETCH_TMP_RE.match(fn), now - st.st_ctime
                if m is None:
                    gone = age > _FETCH_TMP_NOPID_S
                else:
                    pid = int(m.group(1))
                    gone = age > _FETCH_TMP_MAX_S or (by_pid and pid != os.getpid()
                                                      and not _alive(pid))
                if gone:
                    os.unlink(p)


def _pin(attr) -> Tuple[Optional[str], Optional[str]]:
    """``(boundary override, refusal)`` for a file's ``full_boundary``. None:
    an older file, so the selected boundary is the only guess. A boundary the
    registry no longer defines refuses."""
    if attr is None:
        return None, None
    name = str(attr)
    if not name:
        return _mcp.UNNAMED, None       # the single-boundary path
    if name not in _mcp.boundary_names():
        return None, (f"the run's buffers were left on boundary {name!r}, "
                      "which this server no longer defines — its task-store "
                      "volume is not reachable from here")
    return name, None


class _Gone(Exception):
    """The run file changed or went while its upgrade was written (:func:`_fetch_full`)."""


class _GoneBox:
    """A ``with`` block that ends quietly on :class:`_Gone` and says so in ``gone``."""

    def __init__(self):
        self.gone = False

    def __enter__(self):
        return self

    def __exit__(self, kind, _value, _tb):
        self.gone = kind is _Gone
        return self.gone


def _full_array(raw: bytes, elem: str):
    """A whole buffer's bytes as the array its dataset holds: bf16 bits widen to exact f32, as the glimpse stored."""
    import numpy as np
    if elem == "bf16":
        from ..mcp_seeds import _f32_from_bf16_bits
        n = (len(raw) // 2) * 2
        return _f32_from_bf16_bits(np.frombuffer(raw[:n], dtype="<u2"))
    dt = np.dtype(_NP_DTYPE.get(elem, "float32"))
    n = (len(raw) // dt.itemsize) * dt.itemsize
    return np.frombuffer(raw[:n], dtype=dt)


def _full_dataset(f, key: str, arr, attrs: dict):
    """Create dataset ``key`` of the open h5 file ``f`` from the whole buffer ``arr``, with the attrs of the glimpse
    it replaces (``attrs``) as the upgrade rewrites them: no ``full_`` reference, the buffer's own shape when it is
    whole, and its truncation decided by the blob's length, not by the wire."""
    keep = {k: v for k, v in attrs.items() if not k.startswith("full_")}
    if keep.get("saved") is not None:
        arr = arr[:int(keep["saved"])]           # "Saved outputs" caps the fetch as it capped the write
    shape = keep.pop("shape", None)
    count = int(keep.get("count") or 0)
    nd = shape is not None and int(arr.size) == count and _prod(shape) == int(arr.size)
    ds = f.create_dataset(key, data=arr.reshape([int(x) for x in shape]) if nd else arr)
    if shape is not None and not nd:
        keep["shape"] = [int(x) for x in shape]
    keep["read_back"] = int(arr.size)
    keep.pop("truncated", None)
    keep.pop("stored_elements", None)
    if int(arr.size) < count:
        keep["truncated"] = 1
        keep["stored_elements"] = int(arr.size)
    for k, v in keep.items():
        ds.attrs[k] = v
    return ds


def _fetch_full(path: str, data_dir: Optional[str] = None,
                until: Optional[float] = None) -> dict:
    """The transactional upgrade: blobs fetched without delete, the file
    rewritten beside the original and replaced. ``ref_``/``diff_`` are left
    alone. A failed fetch marks ``full_error`` and drops the reference; a
    refused boundary or a spent budget keeps it and ``full_pending``, and so
    does a blob not there yet whose commit wait ``until`` cut short. The
    replace happens only while ``path`` is still the file that was read, under
    the runs lock the run rule's removal also takes (``data_dir``), so a file
    the rule removed meanwhile is never written back (``gone``). The report's
    ``_landed`` names the KernelBox copies the new file made redundant. The
    budget ends at ``until`` when that is sooner (a read's deadline), and so
    does the wait for another upgrade in this process."""
    import contextlib

    import h5py
    from .. import kbox_client
    from .. import operation_budget as budget_clock
    from .power_store import runs_locked
    out = {"upgraded": [], "failed": {}}
    with _held(_FETCH_LOCK, until) as got:
        if not got:
            return dict(out, deferred=pending_keys(path))
        new_data = {}
        errors = {}                       # key -> why, marked in the copy
        refs = {}                         # key -> (its KernelBox copy, bytes paged)
        try:
            ino = os.lstat(path).st_ino
        except OSError:
            return dict(out, gone=True)
        with h5py.File(path, "r") as f:
            if not f.attrs.get("full_pending"):
                return out
            pin, pin_error = _pin(f.attrs.get("full_boundary"))
            # The commit race is per container: an old file never races one,
            # and once one blob is missing after the wait, the rest are too.
            try:
                age = time.time() - os.path.getmtime(path)
            except OSError:
                age = _COMMIT_RACE_S
            wait = _COMMIT_WAIT_S if age < _COMMIT_RACE_S else 0.0
            deadline = time.monotonic() + _UPGRADE_BUDGET_S
            if until is not None:
                deadline = min(deadline, until)
            for key in list(f.keys()):
                ds = f[key]
                ref = ds.attrs.get("full_file")
                if ref is None or not str(ref):
                    continue
                if pin_error is not None:
                    # An unreachable boundary is not a lost blob: keep the
                    # reference, since a boundary can come back.
                    out["failed"][key] = pin_error
                    continue
                if time.monotonic() >= deadline:
                    # out of budget: keep full_file so a later open resumes
                    out.setdefault("deferred", []).append(key)
                    continue
                elem = str(ds.attrs.get("elem") or "f32")
                sha = ds.attrs.get("full_sha256")
                # the commit race's wait ends with the budget too
                wait_s = min(wait, max(0.0, deadline - time.monotonic()))
                try:
                    # The budget is checked between blobs, so one blob's chunk
                    # loop gets it as a deadline (rsi_core.mcp.call clamps to it).
                    with budget_clock.scope(deadline), \
                            (_mcp.using(pin) if pin is not None
                             else contextlib.nullcontext()):
                        raw = kbox_client.fetch_blob(
                            str(ref),
                            sha256=(str(sha) if sha is not None else None),
                            wait_s=wait_s)
                    arr = _full_array(raw, elem)
                except budget_clock.BudgetExpired:
                    # out of budget mid-blob: defer, keeping the reference
                    out.setdefault("deferred", []).append(key)
                    continue
                except Exception as e:
                    if until is not None and wait_s < wait and _MISSING_BLOB_RE.search(str(e)):
                        # a read's deadline cut the commit race's wait short, so a blob not
                        # there yet may still land: defer, keeping the reference until
                        # a later read finds it
                        out.setdefault("deferred", []).append(key)
                        continue
                    out["failed"][key] = str(e)[:300]
                    # the .h5 keeps it as its full_error, and an exported .h5 is shared: without a
                    # KernelBox URL (saved_endpoint.py), cut after the redaction
                    errors[key] = saved_endpoint.redact_text(str(e))[:300]
                    if _MISSING_BLOB_RE.search(out["failed"][key]):
                        wait = 0.0        # the per-container rule above
                    continue
                new_data[key] = arr
                refs[key] = (str(ref), len(raw))
                out["upgraded"].append(key)
        if not new_data and not errors:
            return out
        try:
            if os.lstat(path).st_ino != ino:
                return {"upgraded": [], "failed": {}, "gone": True}
        except FileNotFoundError:
            return {"upgraded": [], "failed": {}, "gone": True}

        def unchanged():
            try:
                same = os.lstat(path).st_ino == ino
            except FileNotFoundError:
                same = False
            if not same:
                raise _Gone()
        # owner-only and unflushed, as write_run_h5 writes the run's .h5. Under the scratch lock and
        # only while the file is the one read, so a file the run rule removed or a store moved
        # meanwhile is never written back.
        gone = _GoneBox()
        with runs_locked(data_dir), gone, \
                atomic_path(path, create_mode=0o600, fsync=False, before_replace=unchanged) as tmp:
            with h5py.File(path, "r") as src, h5py.File(tmp, "w") as dst:
                for key in src.keys():
                    ds = src[key]
                    keep = {k: ds.attrs[k] for k in ds.attrs.keys()}
                    if key in new_data:
                        _full_dataset(dst, key, new_data[key], keep)
                        continue
                    d2 = dst.create_dataset(key, data=ds[()])
                    if key in errors:
                        # the store is gone: drop the stored_elements claim
                        keep = {k: v for k, v in keep.items()
                                if not k.startswith("full_")
                                and k != "stored_elements"}
                        keep["full_error"] = errors[key]
                    for k, v in keep.items():
                        d2.attrs[k] = v
                for k in src.attrs.keys():
                    if k != "full_pending":
                        dst.attrs[k] = src.attrs[k]
                still = any(str(dst[k].attrs.get("full_file") or "")
                            for k in dst.keys())
                dst.attrs["full_pending"] = 1 if still else 0
            st0 = os.stat(path)
        if gone.gone:
            return {"upgraded": [], "failed": {}, "gone": True}
        # the same run: keep its file time for retention and the race age
        with contextlib.suppress(OSError):
            os.utime(path, ns=(st0.st_atime_ns, st0.st_mtime_ns))
    landed = [refs[k] for k in out["upgraded"] if refs[k][0].startswith("returns/")]
    if landed:
        out["_landed"] = (pin, landed)
    return out


def _refuse_past_most(key: str, v) -> None:
    """ValueError naming the most ``key`` takes, where ``v`` is a count past _MOST_COUNT."""
    if _is_count(v) and v > _MOST_COUNT:
        raise ValueError(f"'{key}' takes a count of at most {_MOST_COUNT:,} (2**53 - 1), the most the page "
                         "shows exactly")


def coerce_keep_previous(v):
    """A "Keep previous H5" value to store: a count from 0 to _MOST_COUNT, true for every run's, or false,
    which an older page sends and which reads as the default. ValueError for anything else."""
    _refuse_past_most(KEEP_PREVIOUS_SETTING, v)
    if isinstance(v, bool) or _is_count(v):
        return v
    raise ValueError(f"'{KEEP_PREVIOUS_SETTING}' must be a count of previous runs from 0, true for "
                     "every run's, or null for the default (1)")


def coerce_keep_previous_max(v):
    """The server's ceiling on a person's count, to store: a count from 0 to _MOST_COUNT, or true for none."""
    _refuse_past_most(KEEP_PREVIOUS_MAX_SETTING, v)
    if v is True or _is_count(v):
        return v
    raise ValueError(f"'{KEEP_PREVIOUS_MAX_SETTING}' must be a count of previous runs from 0, true "
                     "for no ceiling, or null for the default (3 on a public serve, else none)")


def coerce_saved_outputs(v):
    """A "Saved outputs" value to store: a count from 1 to _MOST_COUNT, or true for every value."""
    _refuse_past_most(SAVED_OUTPUTS_SETTING, v)
    if v is True or _is_count(v, 1):
        return v
    raise ValueError(f"'{SAVED_OUTPUTS_SETTING}' must be a count of values from 1, true for every "
                     f"value, or null for the default ({DEFAULT_SAVED_OUTPUTS})")


def keep_ceiling(stored, public: bool):
    """The server's ceiling on a person's count -> a count, or True for none: the owner's stored one,
    else PUBLIC_KEEP_PREVIOUS_MAX on a public serve (the root's ``public``) and none on any other. A count
    stored past MOST_COUNT reads as that most (h5_keep.bounded)."""
    if stored is True or _is_count(stored):
        return _bounded(stored)
    return PUBLIC_KEEP_PREVIOUS_MAX if public else True


def saved_value(stored):
    """A stored "Saved outputs" value as it applies -> a count, or True for every value. A count stored
    past MOST_COUNT reads as that most (h5_keep.bounded)."""
    return _bounded(stored) if stored is True or _is_count(stored, 1) else DEFAULT_SAVED_OUTPUTS


def saved_outputs(data_dir: Optional[str] = None) -> Optional[int]:
    """How many leading values of each output a run's .h5 keeps, or None for every value: the
    workspace's "Saved outputs", and on a person's serve never more than the server's."""
    d = _settings(data_dir)
    own = saved_value(d.get(SAVED_OUTPUTS_SETTING))
    mine = None if own is True else own
    cap = _ceiling(d, SAVED_OUTPUTS_SETTING)
    if cap is None or (mine is not None and mine <= cap):
        return mine
    return cap


class PlanCap(int):
    """A cap from the plan's own ``saved`` count, larger than "Saved outputs" (:func:`saved_caps`)."""


class CeilingCap(int):
    """A "Saved outputs" cap that is the most this server saves (the person's ceiling)."""


def saved_caps(data_dir: Optional[str], meta: list, plan_saved=None) -> dict:
    """``{param: the most values the run's .h5 keeps of that output}`` for each output of ``meta``
    (an input keeps what it read back, as before): the workspace's "Saved outputs" (a
    :class:`CeilingCap` where that is the most the person's server saves), or the plan's own ``saved``
    count for that buffer where it is larger (a :class:`PlanCap`, its author's choice,
    plan_launch.py), which keeps no more than the run reads back. An output the setting keeps whole
    has no entry."""
    setting = saved_outputs(data_dir)
    if setting is None:
        return {}
    top = _ceiling(_settings(data_dir), SAVED_OUTPUTS_SETTING)
    base = CeilingCap(setting) if top is not None and setting >= top else setting
    caps = {}
    for pi, m in enumerate(meta or ()):
        if not isinstance(m, dict) or m.get("kind") != "buffer" or m.get("role") == "input":
            continue
        own = plan_saved.get(m.get("name")) if isinstance(plan_saved, dict) else plan_saved
        caps[pi] = PlanCap(own) if _is_count(own) and own > setting else base
    return caps


def saved_words(cap: int, what: str, by: Optional[str] = None) -> str:
    """The sentence a person reads where a run's .h5 keeps less of an output than the run read back
    or would fetch, because of "Saved outputs": ``what`` is "each output" or one output's name, and
    ``by`` says what set the cap (write_run_h5's ``saved_by``): "ceiling", Saved outputs at the
    most this server saves, so choosing more does nothing; "plan", the plan's own saved count."""
    if by == "ceiling":
        return f"This run saved the first {cap:,} values of {what} (Saved outputs, the most this server saves)."
    if by == "plan":
        return (f"This run saved the first {cap:,} values of {what} (the plan's saved count). Raise it "
                "and run again to see the rest.")
    return (f"This run saved the first {cap:,} values of {what} (Saved outputs). Choose more and run "
            "again to see the rest.")


def _attr_str(v) -> Optional[str]:
    return v.decode() if isinstance(v, bytes) else None if v is None else str(v)


def saved_note(path: str, key: str) -> Optional[str]:
    """:func:`saved_words` for dataset ``key`` of run file ``path`` (an output's out_, ref_ or diff_
    dataset, or one GPU's copy) when "Saved outputs" cut that dataset short (its own
    ``saved_cut``, write_run_h5). It says "each output" when the cap cut every output of the file
    alike, else it names the output. None for any other dataset (an input, a dataset the cap did not
    cut, such as a staged output's reference, which holds only what the run read back), or a file
    it cannot read."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            own = f[key].attrs if key in f else {}
            param = own.get("param")
            if param is None or own.get("role") == "input" or not own.get("saved_cut"):
                return None
            outputs, cuts, mine = set(), set(), None
            for k in f.keys():
                a = f[k].attrs
                if a.get("role") != "output" or a.get("param") is None:
                    continue
                outputs.add(int(a["param"]))
                if not a.get("saved_cut") or a.get("saved") is None:
                    continue
                cut = (int(a["saved"]), _attr_str(a.get("saved_by")))
                cuts.add((int(a["param"]),) + cut)
                if int(a["param"]) == int(param) and (mine is None or "gpu" not in a):
                    name = _attr_str(a.get("buffer")) if "gpu" in a else (
                        k[len("out_"):] if k.startswith("out_") else k)
                    mine = (name,) + cut
    except Exception:                      # noqa: BLE001 - no file, no words
        return None
    if mine is None:
        return None
    alike = {c[0] for c in cuts} == outputs and len({c[1:] for c in cuts}) == 1
    return saved_words(mine[1], "each output" if alike else mine[0], mine[2])


def saved_notes(path: str) -> Optional[str]:
    """Every :func:`saved_note` of run file ``path``'s outputs, each sentence once (a read of the
    whole file, such as numscope_diff, covers them all), or None."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            keys = [k for k in f.keys() if f[k].attrs.get("role") == "output"
                    and f[k].attrs.get("saved_cut") and "gpu" not in f[k].attrs]
    except Exception:                      # noqa: BLE001 - no file, no words
        return None
    notes = [n for k in keys for n in [saved_note(path, k)] if n]
    return " ".join(dict.fromkeys(notes)) or None


def not_kept_words(data_dir: Optional[str]) -> str:
    """What a person reads when a compare or accuracy check names an earlier run whose .h5 is gone,
    for this workspace's count and ceiling."""
    n = keep_count(data_dir)
    if n is None:
        return "That run's H5 is not kept. Run it again to compare."
    limit = keep_limit(data_dir)
    if limit is not None and n >= limit:
        return (f"That run's H5 is not kept (Keep up to {n:,} previous H5, the most this server keeps). "
                "Run it again to compare.")
    if n >= _MOST_COUNT:
        # no count past it is taken (coerce_keep_previous), so only every run's keeps more
        return (f"That run's H5 is not kept (Keep up to {n:,} previous H5). Choose every run's and run it again "
                "to compare.")
    return (f"That run's H5 is not kept (Keep up to {n:,} previous H5). Choose {n + 1:,} or more and run "
            "it again to compare.")


def _prune(d: str, cfg=None, spare=()) -> None:
    """After a new run's .h5 is written in ``d`` (a kernel's ``W/<name>/runs``), keep the .h5 of the
    new run (``spare``: its file ids, both of a pair's sides) and of the newest runs of kernel
    ``<name>`` before it that the workspace's count keeps (:func:`keep_count`), and remove every other
    .h5 of that kernel's runs, stored or scratch, unless the count keeps every one. Other kernels'
    runs are not looked at. A file is only ever removed whole. A run in flight
    (:func:`in_flight`) is passed over. Only the .h5 goes: a run's row, verdict and power files
    stay, a run with no row yet included, because a held phase-A run or a pair being stored gets
    its row later and moves its scratch files in then. A person's size rule removes the scratch
    files of a run that nothing can store any more (serve/usage.py:scratch_tier). Best-effort: a
    failure is said in one line and removes nothing more.

    For a run that a lane worker's op writes on the loop's own thread, it runs after the op's reply
    (prunes_after_reply). A run that another worker writes meanwhile cannot lose its .h5 to it,
    because :func:`_prune_h5` lists the kernel's runs first, walks the plan files after that, and
    removes only what it listed. A run listed before that is passed over only while its mark is held.
    An unmarked one is ranked like any other, whether it is stored or not: a phase-A run that waits for
    its build's verify, or a pending apply's run, can be unmarked and still a scratch file
    (:func:`in_flight`)."""
    from .power_store import payload_kind, stale_tmp
    data_dir = getattr(cfg, "data_dir", None)
    workdir = getattr(cfg, "workdir", None) or os.path.dirname(os.path.dirname(os.path.abspath(d)))
    try:
        for fn in _listdir(d):
            path = os.path.join(d, fn)
            if payload_kind(fn) is None and stale_tmp(path):
                with contextlib.suppress(OSError):
                    os.unlink(path)
        previous = keep_count(data_dir)
        if previous is None:
            return
        _prune_h5(workdir, data_dir, set(spare), os.path.basename(os.path.dirname(os.path.abspath(d))),
                  1 + previous)
    except (OSError, items.ItemError) as e:
        _say_prune_failed(d, e)


def _written(path: str) -> Tuple[float, Optional[str]]:
    """``(when the run file was written, in s; the pair it is a side of, or None)`` from its own
    attrs: ``written_ns``, because an open rewrites the file and its mtime but never this, and
    ``pair_id``. A file that cannot be read, or says no time (one written before written_ns, such
    as an old saved copy), counts as the oldest: any other clock (an op's start, a copy's save, an
    mtime) could outrank the real previous run."""
    try:
        import h5py
        with h5py.File(path, "r") as f:
            ns, pair = f.attrs.get("written_ns"), f.attrs.get("pair_id")
    except Exception:                      # noqa: BLE001 - not a readable run file
        return 0.0, None
    if isinstance(pair, bytes):
        pair = pair.decode("utf-8", "replace")
    return _ns_seconds(ns), (pair if isinstance(pair, str) and pair else None)


def _ns_seconds(ns) -> float:
    """A run file's ``written_ns`` attribute in s, or 0.0 when it has none or it is not a number."""
    try:
        return int(ns) / 1e9
    except (TypeError, ValueError):
        return 0.0


_OWN = object()                            # the caller's own run among the ranked ones


def _prune_h5(workdir: str, data_dir: Optional[str], spare: set, kernel: str, keep_runs: int) -> None:
    """:func:`_prune`'s rule over the runs of ``kernel`` alone: its stored .h5 payloads, whose rows
    the index lists by kernel, and its scratch files under ``W/<kernel>/runs``. The .h5 of its
    ``keep_runs`` newest runs stay, the caller's own among them."""
    from .power_store import payload_kind
    from lineinfo_split.items import run_payloads, summaries
    # run -> [newest written time (s) of its files read, {.h5 payload id: its file}, scratch .h5
    # paths, file ids, newest .h5 payload's creation (ns)]
    runs: dict = {}
    expected = {}

    def run(key):
        return runs.setdefault(key, [0.0, {}, [], set(), 0])
    if data_dir:
        # A row names its publication, so its file needs no lookup of its own, and the index files
        # it under its kernel, so no file is opened to learn whose run it is. A row whose kernel
        # column is empty is no kernel's, so no pass removes it: the store refuses an item without
        # a kernel, so there are only ever as many as an old store brought, and the person's size
        # limit counts them.
        base = os.path.join(items.root(data_dir), run_payloads.KIND)
        for iid, rid, created, publication, file, _k in summaries.payload_rows(
                data_dir, run_payloads.H5, kernel=kernel):
            try:
                path = run_payloads.file_path(data_dir, {"id": iid, "meta": {"file": file}},
                                              directory=os.path.join(base, publication))
            except (TypeError, items.ItemError):
                continue                        # gone since the listing, or names no file
            r = run(rid)
            r[1][iid] = path
            r[4] = max(r[4], created if isinstance(created, int) else 0)
            expected[run_payloads.KIND, iid] = publication
    runs_dir = os.path.join(workdir, kernel, "runs")
    # a linked kernel or runs directory is someone else's files, never this workspace's runs
    linked = os.path.islink(os.path.join(workdir, kernel)) or os.path.islink(runs_dir)
    for fn in [] if linked else _listdir(runs_dir):
        got = payload_kind(fn)
        if got is None:
            continue
        path = os.path.join(runs_dir, fn)
        try:
            st = os.lstat(path)
        except OSError:                      # gone since the listing
            continue
        if got[1] != "h5" or not stat.S_ISREG(st.st_mode):
            continue
        t, pair = _written(path)
        r = run(pair or got[0])
        r[0] = max(r[0], t)
        r[2].append(path)
        r[3].add(got[0])
    # Another run in flight is passed over and not counted, so it never pushes out a finished
    # run's file, and its files wait until its op lets the mark go. Read after the listing: a run
    # listed above took its mark before writing its first file, so it still holds it unless its op
    # has let it go.
    flying = _in_flight(workdir)

    def names(key, r, ids):
        return key in ids or bool(r[3] & ids)
    own = {key for key, r in runs.items() if names(key, r, spare)}
    others = [key for key, r in runs.items() if key not in own and not names(key, r, flying)]
    if len(others) >= keep_runs:
        # a run a saved plan names is neither removed nor ranked, so any number of them never
        # holds the rule back
        named = _plan_named_runs(workdir, data_dir)
        others = [key for key in others if not names(key, runs[key], named)]
    # Reading a file's written_ns opens it, which for a store's thousands of old .h5 took seconds
    # a pass. So of the runs whose files are all stored, a pass reads only those it may keep or
    # remove: the keep_runs newest and the _PRUNE_BATCH oldest by creation, which their rows give.
    # The rest wait for a later pass, and a store of fewer such runs is read whole. Creation never
    # outranks a written time: a run goes only below keep_runs runs read in the same pass.
    stored = sorted((key for key in others if not runs[key][2]), key=lambda key: runs[key][4])
    unread = set(stored[_PRUNE_BATCH:len(stored) - keep_runs])
    for key in (own | set(others)) - unread:
        r = runs[key]
        for path in r[1].values():
            r[0] = max(r[0], _written(path)[0])
    # the newest keep_runs runs stay, the caller's own files counting as one, and the caller's own
    # however old: with runs in flight at once, an older writer's own file never pushes out a
    # newer run. Of two runs written at the same time (two files that say no time, say), the one
    # created later counts as newer.
    ranked = {key: (runs[key][0], runs[key][4]) for key in others if key not in unread}
    if own:
        ranked[_OWN] = max((runs[key][0], runs[key][4]) for key in own)
    newest = set(sorted(ranked, key=ranked.get, reverse=True)[:keep_runs])
    doomed = sorted((key for key in ranked if key is not _OWN and key not in newest),
                    key=ranked.get)[:_PRUNE_BATCH]
    refs = [(run_payloads.KIND, i) for key in doomed for i in runs[key][1]]
    removed = set(items.remove(data_dir, refs, expected=expected, retire_readers=False)) \
        if refs else set()
    # A payload republished after the listing is the run's newer file, unless it is the same
    # run's file upgraded by a background fetch (serve/h5_fetch.py), which keeps the run's written
    # time: that one goes too, at the publication it has now, rather than outlive the rule.
    again = {}
    for key in doomed:
        for iid in runs[key][1]:
            ref = (run_payloads.KIND, iid)
            found = None if ref in removed else items.locate(data_dir, *ref)
            if found is None or os.path.basename(found[0]) == expected.get(ref):
                continue
            with contextlib.suppress(TypeError, items.ItemError):
                if _written(run_payloads.file_path(data_dir, found[1], directory=found[0]))[0] \
                        <= runs[key][0]:
                    again[ref] = os.path.basename(found[0])
    if again:
        removed |= set(items.remove(data_dir, list(again), expected=again, retire_readers=False))
    from .power_store import runs_locked
    # under the lock a background fetch replaces a scratch file under (_fetch_full), so a fetch
    # that read the file before this removal never writes it back
    with runs_locked(data_dir):
        for key in doomed:
            if any((run_payloads.KIND, iid) not in removed for iid in runs[key][1]):
                continue                    # a re-published payload is the run's newer file
            for p in runs[key][2]:
                with contextlib.suppress(OSError):
                    os.unlink(p)


# workdir -> {path: (its stat signature, the run ids it names)} for each plan file read and found
# unchanged while it was read (_plan_named_runs). It is also saved in the workdir (PLAN_NAMES_DIR),
# because a run's lane worker is spawned, not forked from a warm process, and its first prune would
# read every plan file again. The saved memo holds to the code that read it (code_identity), so the
# first prune after a release reads every plan file once.
_NAMED_BY_FILE: dict = {}
PLAN_NAMES_DIR = ".h5-plan-names"           # memo.json, and code_identity's _code maps
_MEMO_MAX_BYTES = 256 << 20
# workdir -> plan files read since its memo was last saved: a save rewrites the whole memo (3.6 MB
# for a live workspace's 28,570 files), so it waits for this many, and a new process
# reads at most about that many files again, a few ms
_UNSAVED: dict = {}
_SAVE_AFTER_READS = 200


def _plan_named_runs(workdir: str, data_dir: Optional[str]) -> set:
    """The run ids a plan scope's text files name (serve/space.py:_plan_scope, the scan a free
    keeps them by), but for each kernel's bench ledger and plan history, which name every run they
    ever measured: a run id anywhere in a plan, its resolved form, a header or a project document,
    matched in the raw bytes, so no plan is parsed on a run's write.

    A file whose stat signature (rsi_core.identity.stat_sig, which any write moves) is the one it
    had when it was last read names the same runs, so only new and changed files are read. In
    one measurement a live workspace held 28,570 such files (316 MB read) for 6,499 kernels, and
    reading them all took 1.1 s of a run with a warm page cache and 4.8 s with a cold one; a pass
    that only stats them took about 0.2 s."""
    from ..nofollow import open_regular
    from .space import _MAX_READ, _RUN_ID, _plan_scope
    out: set = set()
    known = _NAMED_BY_FILE.get(workdir)
    if known is None:
        known = _load_plan_names(workdir)
    kept, reads = {}, 0
    kernels = _listdir(workdir)
    every_run = {os.path.join(workdir, k, f) for k in kernels
                 for f in ("bench_ledger.json", "plan_versions.json")}
    # no data dir (a bare workdir): its kernels' plans alone
    for path in _plan_scope(data_dir or os.devnull, workdir, kernels):
        if path in every_run:
            continue
        try:
            hit = known.get(path)
            if hit is not None and hit[0] == stat_sig(os.lstat(path)):
                kept[path] = hit
                out |= hit[1]
                continue
            began = time.time_ns()
            with os.fdopen(open_regular(path, max_bytes=1 << 62), "rb") as f:
                opened = stat_sig(os.fstat(f.fileno()))
                names = frozenset(m.decode() for m in _RUN_ID.findall(f.read(_MAX_READ)))
                read = stat_sig(os.fstat(f.fileno()))
        except OSError:
            continue                    # gone, a link or not a file: names nothing a plan reads
        out |= names
        # kept only when the file did not change while it was read, and its last change came at
        # least RACY_NS before the read began, so a write after the read moves its ctime (the clock
        # read after the read would vouch for a write in the read's own clock tick)
        if opened == read and began - read[4] >= RACY_NS:
            kept[path] = (read, names)
            reads += 1
    _NAMED_BY_FILE[workdir] = kept
    unsaved = _UNSAVED.get(workdir, 0) + reads
    if unsaved >= _SAVE_AFTER_READS and _save_plan_names(workdir, kept):
        unsaved = 0
    _UNSAVED[workdir] = unsaved
    return out


def _load_plan_names(workdir: str) -> dict:
    """The plan memo saved in ``workdir``, or {} when there is none, it is not one, its directory is
    a link, or code other than this process's made it. Each entry is kept only when all of it is well
    formed and is checked against its file's stat signature before it is used, so an old or damaged
    file costs reads, never a wrong answer. (A process that can write the workdir could forge an entry
    with a file's current signature, but it can delete the runs themselves just as well.)"""
    from .. import code_identity
    from ..nofollow import read_regular
    d, _why = _checked_dir(workdir, PLAN_NAMES_DIR, "plan memo directory", "the server workdir",
                           create=False)
    if d is None:
        return {}
    memo = {}
    try:
        doc = json.loads(read_regular(os.path.join(d, "memo.json"), max_bytes=_MEMO_MAX_BYTES))
        if not code_identity.holds(d, doc.get("code")):
            return {}
        files = doc["files"].items()
    except Exception:                       # noqa: BLE001 - a file that is not a memo is no memo
        return {}
    for path, entry in files:
        if not (isinstance(entry, list) and len(entry) == 2):
            continue
        sig, names = entry
        if (isinstance(sig, list) and len(sig) == 5 and all(type(x) is int for x in sig)
                and isinstance(names, list)
                and all(isinstance(n, str) and _RUN_ID_RE.fullmatch(n) for n in names)):
            memo[path] = (tuple(sig), frozenset(names))
    return memo


def _save_plan_names(workdir: str, memo: dict) -> bool:
    """Replace ``workdir``'s saved plan memo with ``memo``, under this process's code, and say
    whether it was saved (best-effort: a memo that cannot be saved, whose code is unknown or whose
    directory is a link is read again by the next process)."""
    from .. import code_identity
    d, _why = _checked_dir(workdir, PLAN_NAMES_DIR, "plan memo directory", "the server workdir")
    if d is None:
        return False
    try:
        os.chmod(d, 0o700)
        # a save killed between its temp file and the rename leaves the temp behind
        sweep_temps(d, older_than_s=3600)
        code = code_identity.record(d)
        if code is None:
            return False
        doc = {"code": code,
               "files": {path: [list(sig), sorted(names)] for path, (sig, names) in memo.items()}}
        with atomic_path(os.path.join(d, "memo.json"), create_mode=0o600, fsync=False) as tmp, \
                open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
    except OSError:
        return False
    return True


def _listdir(d: str) -> list:
    try:
        return os.listdir(d)
    except OSError:
        return []
