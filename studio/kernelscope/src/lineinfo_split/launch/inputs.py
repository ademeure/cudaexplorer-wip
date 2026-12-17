"""The run input model: fills, h5 bindings and the allocation cap.

The sm_side map's GPU step (measuring the map on the run's GPU) is the serve's
(serve/run/inputs.py): here an sm_side fill resolves to its sentinel bytes."""
from __future__ import annotations

import contextlib
import contextvars
import math
import os
import sys
from typing import Optional, Tuple

from rsi_core import digest as _dg

from .. import page_side as _page_side, sasspatch
from ..abi import ELEM_BYTES as _RUN_ELEM_BYTES
from ..plan_eval import (SM_MAP_FILLS as _SM_MAP_FILLS, names_unknown_note as _names_unknown_note,
                         SM_SIDE_BYTES as _SM_SIDE_BYTES, SM_SIDE_FILL as _SM_SIDE_FILL,
                         _VALUE_FILLS as _RUN_VALUE_PATTERNS)
from ..sasspatch import (ARTIFACT_INIT, _FAST_PATTERNS as _RUN_FAST_PATTERNS,
                         _FILL_PATTERNS as _RUN_PATTERNS,
                         _QUANT_BOOL_KEYS as _RUN_QUANT_BOOL_KEYS,
                         _QUANT_FILL_KEYS as _RUN_QUANT_KEYS,
                         _QUANT_FILL_PATTERNS as _RUN_QUANT_PATTERNS,
                         _RANDN_FILL_KEYS as _RUN_RANDN_KEYS,
                         _SEEDED_PATTERNS as _RUN_SEEDED_PATTERNS,
                         _U8_ONLY_PATTERNS as _RUN_U8_ONLY_PATTERNS,
                         _WRAP_PATTERNS as _RUN_WRAP_PATTERNS,
                         _seed_patterns as _run_seed_patterns)
from ..seed_policy import default_fast, fill_salt
from .base import RUN_MAX_TOTAL_BYTES, RUN_MAX_TOTAL_BYTES_BY_BOUNDARY, PLAN_EXACT_MARK
from .refusal import req400


def per_buffer_named_twice(layers, meta):
    """The refusal when one layer's `input.per_buffer` names a buffer twice, else None."""
    for lname, raw in layers or ():
        pb = raw.get("per_buffer") if isinstance(raw, dict) else None
        if not isinstance(pb, dict):
            continue
        seen: dict = {}
        for k in pb:
            pi, why = arg_index(k, meta)
            if why is not None:
                continue
            if pi in seen:
                name = (meta[pi].get("name") if 0 <= pi < len(meta)
                        and isinstance(meta[pi], dict) else None)
                where = f" in the {lname}'s input" if lname else ""
                return (f"'input.per_buffer' names buffer {pi}{f' ({name!r})' if name else ''} "
                        f"twice{where}: {seen[pi]!r} and {k!r}; name each buffer once")
            seen[pi] = k
    return None


def parse_fill(d: dict, where: str):
    """Validate one fill spec -> (cfg, refusal); every rejected field names its constraint."""
    if not isinstance(d, dict):
        return None, req400(f"{where} must be an object {{pattern, seed?, value?}}")
    if d.get("pattern") in _SM_MAP_FILLS:
        # The measured SM->die-side or supplemental-SM map: no host arithmetic exists for it,
        # so it resolves to bytes in apply_sm_side once the GPU is known.
        unknown = set(d) - {"pattern", "count"}
        if unknown:
            return None, req400(f"{where}: unknown keys {sorted(unknown)} (an {d['pattern']!r} "
                                 "fill takes no options)")
        return {"pattern": d["pattern"]}, None
    if d.get("pattern") in _page_side.FILLS:
        # A table the worker measures on this run's own buffers: no host bytes exist.
        fill = d["pattern"]
        allowed = ({"pattern", "buffer"} if fill == _page_side.PAGE_SIDE else {"pattern"})
        unknown = set(d) - allowed
        if unknown:
            return None, req400(f"{where}: unknown keys {sorted(unknown)} (a {fill!r} fill takes "
                                 f"only {sorted(allowed)})")
        if fill == _page_side.SIDE_HASH:
            return {"pattern": fill}, None
        tgt = d.get("buffer")
        if not isinstance(tgt, str) or not tgt:
            return None, req400(f"{where}: a 'page_side' fill needs 'buffer', the NAME of the "
                                 "buffer parameter it describes")
        return {"pattern": fill, "buffer": tgt}, None
    if "artifact" in d:
        # A weight put_artifact staged on KernelBox: its worker fills the buffer from it, so no
        # byte of it is here (mcp_seeds.SeedRow.wire).
        handle = d.get("artifact")
        if set(d) != {"artifact"} or not (isinstance(handle, str)
                                          and len(handle) == 64
                                          and all(c in "0123456789abcdef" for c in handle)):
            return None, req400(f"{where} must be {{artifact: <handle>}} alone, the 64 lowercase "
                                 "hex digits put_artifact gave")
        return {"pattern": ARTIFACT_INIT, "artifact": handle}, None
    if d.get("pattern") == "h5":
        # Real data: confined to the H5-explorer roots, converted before any GPU work.
        unknown = set(d) - {"pattern", "path", "dataset", "exact",
                            # plan_exact_input's marker: not a request key
                            "_exact_from"}
        if unknown:
            return None, req400(f"{where}: unknown keys {sorted(unknown)} (an h5 fill accepts: "
                                 "pattern, path, dataset, exact)")
        if "_exact_from" in d and d["_exact_from"] != PLAN_EXACT_MARK:
            return None, req400(f"{where}: unknown keys ['_exact_from'] (an h5 fill accepts: "
                                 "pattern, path, dataset, exact)")
        if not isinstance(d.get("exact", False), bool):
            return None, req400(f"{where}.exact must be a boolean (true: the dataset must fill "
                                 "the buffer exactly; a plan's h5 bindings say true)")
        path, ds = d.get("path"), d.get("dataset")
        if not isinstance(path, str) or not path or len(path) > 512:
            return None, req400(f"{where}.path must be a non-empty string (an H5-explorer path)")
        if not isinstance(ds, str) or not ds or len(ds) > 256:
            return None, req400(f"{where}.dataset must be a non-empty dataset name")
        return {"pattern": "h5", "path": path, "dataset": ds,
                **({"exact": True} if d.get("exact") else {})}, None
    unknown = set(d) - {"pattern", "seed", "salt", "value", "sha256",
                        "digest", "count", "elem", "fast", "wrap",
                        *_RUN_QUANT_KEYS, *_RUN_RANDN_KEYS}
    if unknown:
        return None, req400(f"{where}: unknown keys {sorted(unknown)} (accepted: pattern, seed, "
                             "salt, value, digest (or the old sha256), count, fast, wrap, a "
                             f"quantized fill's layout params {list(_RUN_QUANT_KEYS)}; or pattern "
                             "'h5' with path + dataset)")
    pattern = d.get("pattern", "lis")
    if pattern not in _RUN_PATTERNS:
        return None, req400(f"{where}.pattern must be one of {sorted(_RUN_PATTERNS)} (or 'h5')")
    qparams = {k: d[k] for k in (*_RUN_QUANT_KEYS, *_RUN_RANDN_KEYS) if k in d}
    if pattern == "randn" and set(qparams) <= set(_RUN_RANDN_KEYS):
        # randn's params: z * std + mean over the same N(0, 1) draws
        pass
    elif qparams and pattern not in _RUN_QUANT_PATTERNS:
        return None, req400(f"{where}: {sorted(qparams)} only mean something with a quantized "
                             f"fill pattern ({list(_RUN_QUANT_PATTERNS)})")
    for k, v in qparams.items():
        ok = (isinstance(v, bool) if k in _RUN_QUANT_BOOL_KEYS else
              (isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v)))
        if not ok:
            return None, req400(f"{where}.{k} must be a "
                                 f"{'bool' if k in _RUN_QUANT_BOOL_KEYS else 'finite number'}")
    for k, allowed in (("fast", _RUN_FAST_PATTERNS), ("wrap", _RUN_WRAP_PATTERNS)):
        if d.get(k) is None:
            continue
        if pattern not in allowed:
            return None, req400(f"{where}.{k} has no meaning for pattern {pattern!r} (patterns "
                                 f"that take it: {list(allowed)})")
        try:
            sp = _run_seed_patterns()
            check = sp.check_fast if k == "fast" else sp.wrap_period
            check(pattern, d[k], where)
        except ValueError as e:
            return None, req400(str(e))
    # The plan's eval-computed fill sha: the dispatch ships the recipe with it;
    # `count` is the buffer size it was computed for.
    sha = d.get("sha256")
    if sha is not None and not (isinstance(sha, str) and len(sha) == 64
                                and all(c in "0123456789abcdef"
                                        for c in sha)):
        return None, req400(f"{where}.sha256 must be 64 lowercase hex "
                             "chars (the eval-computed fill sha)")
    dig = d.get("digest")
    if dig is not None:
        if sha is not None:
            return None, req400(f"{where}: one fill digest — 'digest' or "
                                 "the old 'sha256', not both")
        if not _dg.is_digest(dig):
            return None, req400(f"{where}.digest must be '<alg>:<64 lowercase hex>' with alg in "
                                 f"{list(_dg.ALGS)} (the eval-computed fill digest)")
    cnt = d.get("count")
    if cnt is not None:
        if sha is None and dig is None:
            return None, req400(f"{where}.count only rides beside digest or sha256 (it binds the "
                                 "digest to a buffer size)")
        if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 1:
            return None, req400(f"{where}.count must be a positive int")
    fel = d.get("elem")
    if fel is not None and (sha is None and dig is None or fel not in _RUN_ELEM_BYTES):
        return None, req400(f"{where}.elem only rides beside digest or sha256, as an element type "
                             "(it binds the digest to the plan's [args] dtype)")
    if "seed" in d:
        if pattern not in _RUN_SEEDED_PATTERNS:
            return None, req400(f"{where}.seed is only valid with pattern "
                                 "'randn', 'randbytes' or a quantized fill")
        seed = d["seed"]
        if not (isinstance(seed, int) and not isinstance(seed, bool)
                and 0 <= seed <= (1 << 31) - 1):
            return None, req400(f"{where}.seed must be an int 0..{(1 << 31) - 1}")
    seed = d.get("seed", 1)
    if pattern == "constant":
        v = d.get("value")
        if (not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)):
            return None, req400(f"{where}.value must be a finite number for pattern 'constant'")
    elif pattern == "bits":
        # the 32-bit word this fill repeats over the storage bytes
        v = d.get("value")
        if isinstance(v, bool) or not isinstance(v, int):
            return None, req400(f"{where}.value must be an integer for "
                                 "pattern 'bits' (the 32-bit word to repeat)")
        if not (-(1 << 31) <= v <= 0xFFFFFFFF):
            return None, req400(f"{where}.value {v} is not a 32-bit word (0..4294967295, or "
                                 "-2147483648..-1 for the same bits)")
    elif "value" in d:
        return None, req400(f"{where}.value is only valid with pattern 'constant' or 'bits'")
    cfg = {"pattern": pattern, "seed": seed, "value": d.get("value")}
    # randn/rand/randbytes draw the mix fill unless fast = false; a fill carrying
    # an eval sha without `fast` was hashed as the full draw.
    if sha is None and dig is None:
        fast = default_fast(pattern, d.get("fast"))
        if fast is not None:
            d = dict(d, fast=fast)
    if "salt" in d:
        try:
            cfg["salt"] = fill_salt(pattern, d, 0)
        except ValueError as e:
            return None, req400(f"{where}: {e}")
    if qparams:
        cfg["params"] = qparams
    for k in ("fast", "wrap"):
        if d.get(k) is not None:
            cfg[k] = d[k]
    if sha is not None:
        cfg["sha256"] = sha
    if dig is not None:
        cfg["digest"] = dig
    if (sha is not None or dig is not None) and cnt is not None:
        cfg["count"] = int(cnt)
    if (sha is not None or dig is not None) and fel is not None:
        cfg["elem"] = fel
    return cfg, None


class H5Loads:
    """One request's loads of run .h5 bindings (:func:`h5_loads`, prepare_launch's). ``inspect`` is
    a dry run or the readback preview, which fetch nothing and wait for nothing. ``until`` ends
    every wait of the request for a run's whole buffers, h5_fetch.READ_WAIT_S after the first in
    all. ``pending`` holds each dataset an inspection bound while its whole buffer was still on
    its way, which its reply names (``h5_pending``). ``fetch`` is the serve's serve/h5_fetch.py,
    which the serve hands in, since launch/ imports no serve module; with none, nothing here
    fetches from KernelBox, and a glimpse whose whole buffer is still there is refused."""

    def __init__(self, inspect: bool, fetch=None):
        self.inspect = bool(inspect)
        self.fetch = fetch
        self.until: Optional[float] = None
        self.pending: list = []


_H5_LOADS: "contextvars.ContextVar[Optional[H5Loads]]" = contextvars.ContextVar(
    "kscope_h5_loads", default=None)


@contextlib.contextmanager
def h5_loads(*, inspect: bool, fetch=None):
    """The scope of one request's run .h5 loads -> its :class:`H5Loads`, whose whole buffers
    ``fetch`` (serve/h5_fetch.py) brings home. A scope inside another is the outer one, so all of
    a request's loads share one wait."""
    outer = _H5_LOADS.get()
    if outer is not None:
        yield outer
        return
    loads = H5Loads(inspect, fetch)
    token = _H5_LOADS.set(loads)
    try:
        yield loads
    finally:
        _H5_LOADS.reset(token)


def _inspecting() -> bool:
    """Whether this load is an inspection that never runs: a dry run or the readback preview
    (:class:`H5Loads` ``inspect``, or code inside abi.caps_from_cache). An export runs its items,
    so it is none (serve/run/prepare.py prepare_launch)."""
    from .. import abi
    loads = _H5_LOADS.get()
    return (loads is not None and loads.inspect) or abi.caps_cache_only()


def _short_seed(where: str, c: dict, raw: bytes, n: int, elem: str):
    """The refusal of an h5 seed whose bytes hold fewer values than the ``n`` it stands for, or
    None. Only an inspection lets a glimpse stand for its whole buffer (:func:`_await_full_fetch`);
    anywhere else the encoder would pad it with zeros into a buffer it is not."""
    from ..abi import ELEM_BYTES
    got = len(raw) // ELEM_BYTES[elem]
    if got >= n or _inspecting():
        return None
    return req400(
        f"{where}: dataset {c['dataset']!r} of {c['path']!r} holds {got} values but stands for "
        f"{n}: a glimpse whose whole buffer is not here, which is never sent as that buffer. "
        "Bind it once its whole buffer has arrived (opening the .h5 in the H5 view fetches it), "
        'or rerun the run that wrote it with readback_storage: "full"', code="h5_full_missing")


def _pending_of(path: str, dataset) -> Optional[str]:
    """The name of the dataset a binding of ``dataset`` reads in run .h5 ``path`` when it is a
    glimpse whose whole buffer is still on KernelBox (its ``full_file``), else None: a whole one,
    a file that waits for none, or a dataset the read reports as missing."""
    if not str(path).endswith(".h5"):
        return None
    from ..h5x import NotFound, Refused, find_h5_dataset, full_pending_attrs
    try:
        import h5py
        with h5py.File(path, "r") as f:
            if not full_pending_attrs(f.attrs):
                return None
            ds = find_h5_dataset(f, dataset)
            return ds.name.lstrip("/") if str(ds.attrs.get("full_file") or "") else None
    except (ImportError, OSError, KeyError, ValueError, NotFound, Refused):
        return None


_TTL_WORDS = "300 s after the run by default, KBOX_RETURNS_TTL_S"


def _await_full_fetch(cfg, path: str, where: str, dataset) -> Tuple[Optional[tuple], bool]:
    """``(refusal or None, glimpse)`` for a binding of ``dataset`` of run .h5 ``path``.

    A run's file holds a glimpse of a buffer until the serve's fetch pages its rest home right
    after the run (serve/h5_fetch.py). A seed or an [expected] that reads one waits for that
    fetch as an H5 read does, all of one request's loads together for at most
    h5_fetch.READ_WAIT_S (:func:`h5_loads`), and never reads the glimpse as the buffer: it is
    refused when the whole buffer never arrives, in words that say whether it is lost or still
    on its way, which is so of any buffer the file still holds a glimpse of after the fetch. A
    load past the request's deadline starts no fetch (serve/h5_fetch.py full). Another dataset of
    the file still on its way neither refuses this one.
    A serve that calls no KernelBox (KBOX_MCP_OFFLINE, a cpu-only serve) fetches nothing and
    refuses, and so does a load whose scope has no fetch (:func:`h5_loads`), such as the CLI's.
    A dry run or the readback preview (an inspection) fetches nothing and waits for nothing: it
    notes the dataset for its reply, and its glimpse stands for the whole buffer (``glimpse``)."""
    key = _pending_of(path, dataset)
    if key is None:
        return None, False
    loads = _H5_LOADS.get()
    fetch = loads.fetch if loads is not None else None
    name = os.path.basename(str(path))
    if _inspecting():
        if loads is not None:
            waits = f"up to {fetch.READ_WAIT_S:g} s " if fetch is not None else ""
            loads.pending.append({
                "where": where, "path": name, "dataset": key,
                "note": (f"{where}: {key!r} of {name!r} is a glimpse whose whole buffer is still "
                         f"on its way from KernelBox; a run waits {waits}for it, and is refused if "
                         "it never arrives")})
        return None, True
    if fetch is None:
        return req400(
            f"{where}: {name!r} holds only a glimpse of {key!r}, whose whole buffer is still on "
            "KernelBox, and nothing here fetches from KernelBox: only the serve does. Wait until "
            "the serve's fetch thread has paged that .h5's whole buffers home, or open the .h5 in "
            f"the H5 view, which fetches them, then run this again; KernelBox holds them "
            f"{_TTL_WORDS}, and past that, rerun the run that wrote it",
            code="h5_full_missing"), False
    offline = fetch.offline_reason()
    if offline is not None:
        return req400(
            f"{where}: {name!r} holds only a glimpse of {key!r}, whose whole buffer is on "
            f"KernelBox, and this serve calls no KernelBox ({offline}), so it is not here. Load "
            f"it on a serve that reaches KernelBox while KernelBox still holds it ({_TTL_WORDS}), "
            "or rerun the run that wrote it", code="h5_full_missing"), False
    if loads.until is None:
        loads.until = fetch.deadline()
    rep = fetch.full(path, cfg, loads.until) or {}
    failed = (rep.get("failed") or {}).get(key)
    if failed is not None and _pending_of(path, dataset) is not None:
        # the fetch kept its reference, so the bytes are not lost: a boundary this serve no
        # longer defines is unreachable from here, and can come back (run_h5._pin)
        return req400(
            f"{where}: {name!r} holds only a glimpse of {key!r}, whose whole buffer is on "
            f"KernelBox, and this serve cannot fetch it now ({failed}). Load it on a serve that "
            f"reaches that KernelBox while KernelBox still holds it ({_TTL_WORDS}), or rerun the "
            "run that wrote it", code="h5_full_missing"), False
    if failed is not None:
        return req400(
            f"{where}: {name!r} holds only a glimpse of {key!r}, and its whole buffer could not "
            f"be fetched from KernelBox ({failed}), so its whole bytes are lost. Rerun the run "
            'that wrote it with readback_storage: "full", and bind that run\'s .h5',
            code="h5_full_missing"), False
    # still a glimpse after the fetch, whatever its report said (one that met the deadline, or a
    # lock another upgrade held to the end), it is on its way still
    if key in (rep.get("deferred") or ()) or _pending_of(path, dataset) is not None:
        return req400(
            f"{where}: {name!r} holds only a glimpse of {key!r}, whose whole buffer is still on "
            f"its way from KernelBox after {fetch.READ_WAIT_S:g} s. Open that .h5 in the H5 "
            f"view to fetch it again while KernelBox still holds it ({_TTL_WORDS}), or rerun the "
            "run that wrote it", code="h5_full_missing"), False
    return None, False


def run_selection_of(info: dict, n: int) -> Optional[int]:
    """The count of the buffer of which a run's .h5 dataset holding ``n`` values kept only a
    selection, a preview or a capped store (``info``: the dataset's count, read_back and
    stored_elements attributes, as run_h5 writes them, and ``run_file``, whether its file bears a
    run's own marker or a run's other marks, :func:`_load_h5_seed`), or None: a whole buffer, or a
    dataset no run's readback cut. A file with neither is a person's, whose ``count`` attribute
    says nothing of a run. [expected] and an
    h5 seed refuse such a dataset as the buffer (launch/layers.py load_expected,
    :func:`resolve_inputs`)."""
    if not info.get("run_file"):
        return None
    count = info.get("count")
    if not isinstance(count, int) or count <= n:
        return None
    return count if n in (info.get("read_back", n), info.get("stored_elements")) else None


# the datasets beside an output that hold what the run read back and that no fetch fills (serve/run_h5.py)
_READ_BACK_ONLY = ("ref", "diff_abs", "diff_rel")


def whole_rerun(info: dict, count: int, who: str, then: str) -> str:
    """How to get a run's .h5 that holds all ``count`` values of a buffer of which a dataset
    (``info``: its role, ``saved`` and ``saved_cut``) kept a selection: rerun ``who`` with a pick that
    covers the buffer, then ``then``. Past the run's readback budget the pick is cut unless
    readback_storage "full" stages the buffer whole behind a head return; "full" alone is no fix,
    since a pick past the 4,096-byte head return (mcp_exec._HEAD_WIRE_MAX_BYTES) comes back as just
    its window. Only the output's own out_ dataset stages its rest, so its reference and differences
    hold what the run read back, and past the budget no rerun fills them. Where the run wrote under a
    "Saved outputs" cap below ``count`` (serve/run_h5.py ``saved``), a rerun under it keeps no more,
    so the rerun needs it set to all or the plan's own saved count; it needs the pick only where the
    run's read-back was short of the buffer too, which is so unless the cap itself cut the dataset
    and the file would have held ``count`` values without it (``saved_cut``)."""
    side = "inputs" if info.get("role") == "input" else "outputs"
    one = side[:-1]
    read = f"readback_elements {{\"{side}\": \"100%\"}} (at least {count} values of this {one})"
    if info.get("role") in _READ_BACK_ONLY:
        budget = (" A reference or difference past that run's readback budget holds only what fits it (its "
                  "reply's readback_cut), whatever readback_storage says, because only the output's out_ "
                  "dataset stages its rest.")
    else:
        budget = (f" An {one} past that run's readback budget is cut to fit it (its reply's readback_cut) "
                  'unless the rerun also sends readback_storage: "full", which stages it whole behind a '
                  "head return.")
    saved, cut = info.get("saved"), info.get("saved_cut")
    if saved is None or saved >= count:
        return f"Rerun {who} with {read}, so that its .h5 holds every value, and {then}." + budget
    keep = (f"Saved outputs set to all (saved_outputs: true) or the plan's saved count for this {one} "
            f"at {count} or more")
    if cut and cut >= count:
        return f"Rerun {who} with {keep}, so that its .h5 holds every value, and {then}."
    return f"Rerun {who} with {keep}, and with {read}, so that its .h5 holds every value, and {then}." + budget


def _load_h5_seed(cfg, c: dict, a: dict, where: str, info: Optional[dict] = None,
                  size_code: Optional[str] = None):
    """An h5-bound seed -> (raw_bytes, n_elems, refusal). ``info`` gets the dataset's dtype, its
    count, read_back, stored_elements, saved, saved_cut and role attributes and whether its file is a run's
    (``run_file``: run_h5's, :func:`run_selection_of`).
    In a dry run or the preview a glimpse whose whole buffer is still on its way stands for that
    buffer, so ``n_elems`` is its count (:func:`_await_full_fetch`); anywhere else bytes short of
    ``n_elems`` are refused (:func:`_short_seed`)."""
    import numpy as np
    from .roots import confined as _h5_confined
    from ..abi import ELEM_BYTES
    if cfg is None:
        return None, 0, req400(f"{where}: h5 fills need server context")
    info = info if info is not None else {}
    glimpse = False
    rp, err = _h5_confined(cfg, f"{where}.path", c["path"])
    if err is None:
        err, glimpse = _await_full_fetch(cfg, rp, where, c["dataset"])
    if err is None:
        # a stored run's fetch republishes its payload, so the path is read through it again
        rp, err = _h5_confined(cfg, f"{where}.path", c["path"])
    if err is not None:
        return None, 0, err
    # The explorer's self-containment gates (external links, external storage,
    # virtual datasets), and the size gate before materialization.
    from ..h5x import NotFound, Refused, find_h5_dataset
    try:
        import h5py
    except ImportError:
        return None, 0, req400(
            f"{where}: h5py is not installed in this Python ({sys.executable}),"
            " so the h5 dataset cannot be read: pip install h5py there")
    try:
        with h5py.File(rp, "r") as f:
            try:
                ds = find_h5_dataset(f, c["dataset"])
            except (Refused, NotFound) as e:
                return None, 0, req400(f"{where}: {e}")
            n_elems = int(ds.size)
            info["dtype"] = ds.dtype.str      # the run's .h5 keeps an expected at it (run_h5)
            for k in ("count", "read_back", "stored_elements", "saved", "saved_cut"):
                v = ds.attrs.get(k)
                if v is not None and np.ndim(v) == 0:
                    info[k] = int(v)
            role = ds.attrs.get("role")
            if role is not None:
                info["role"] = role.decode() if isinstance(role, bytes) else str(role)
            # a run's .h5 says so (run_h5's convention, "kscope-run@2"): run_selection_of's marker.
            # One written before run_h5 wrote it, or stripped of it, still bears a run's other
            # marks: the root's full_pending, or the dataset's full_file, or its read_back
            # beside its count
            conv = f.attrs.get("convention")
            conv = conv.decode() if isinstance(conv, bytes) else str(conv or "")
            info["run_file"] = (conv.startswith("kscope-run") or "full_pending" in f.attrs
                                or "full_file" in ds.attrs
                                or ("read_back" in ds.attrs and "count" in ds.attrs))
            if glimpse and isinstance(info.get("count"), int):
                n_elems = info["count"]
            if n_elems > a["count"]:
                return None, 0, req400(
                    f"{where}: dataset {c['dataset']!r} has {n_elems} elements but the buffer "
                    f"holds {a['count']} — raise args[i].count (or bind a slice)",
                    code=size_code or ("h5_count_mismatch" if c.get("exact")
                                       else "bad_request"))
            if c.get("exact") and n_elems != a["count"]:
                # A plan sized the buffer to its point: a shorter dataset is a substitution.
                return None, 0, req400(
                    f"{where}: dataset {c['dataset']!r} of {c['path']} has {n_elems} elements and "
                    f"the buffer holds {a['count']}: a plan's h5 binding must fill its buffer "
                    "exactly (the file changed since the plan's evaluation?) — re-evaluate the "
                    "plan, or bind the dataset of this size", code="h5_count_mismatch")
            arr = np.asarray(ds[()]).reshape(-1)
    except OSError as e:
        return None, 0, req400(f"{where}: cannot read {c['path']!r}: {e}")
    elem = a["elem"]
    raw = h5_seed_bytes(arr, elem)
    if raw is None:
        return None, 0, req400(f"{where}: buffer elem {elem!r} cannot take an h5 binding")
    assert len(raw) <= a["count"] * ELEM_BYTES[elem]
    short = _short_seed(where, c, raw, n_elems, elem)
    if short is not None:
        return None, 0, short
    return raw, n_elems, None


def h5_seed_bytes(arr, elem: str) -> Optional[bytes]:
    """A dataset's values (a flat array) as the bytes of a buffer of ``elem``, or None for an element type an h5
    binding cannot fill. A run snapshot reads its inputs back through here too (serve/run_snapshots.py)."""
    import numpy as np
    if elem == "bf16":
        from kerneltools.seed_patterns import bf16_bits_from_f32
        return bf16_bits_from_f32(np.asarray(arr, np.float32)).tobytes()
    if elem in ("f16", "f32", "f64"):
        return arr.astype({"f16": np.float16, "f32": np.float32, "f64": np.float64}[elem]).tobytes()
    if elem in ("i32", "u32", "i64", "u64", "i16", "u16", "i8", "u8"):
        return arr.astype({"i32": np.int32, "u32": np.uint32, "i64": np.int64, "u64": np.uint64,
                           "i16": np.int16, "u16": np.uint16, "i8": np.int8,
                           "u8": np.uint8}[elem]).tobytes()
    return None


def h5_dataset_bytes(cfg, path: str, dataset: str, elem: str, where: str, info: dict):
    """One dataset of an allowed .h5 file as the bytes of an ``elem`` buffer, read as a run's h5
    binding reads it (confined to the H5 roots, a run file's whole buffer awaited inside
    :func:`h5_loads`, the explorer's self-containment gates) -> (raw, values, refusal), with the
    dataset's attributes in ``info`` (:func:`_load_h5_seed`), so :func:`run_selection_of` can say
    whether it is a run's selection of a larger buffer. For put_artifact (serve/put_artifact.py),
    which stages them on KernelBox."""
    return _load_h5_seed(cfg, {"path": path, "dataset": dataset},
                         {"elem": elem, "count": 1 << 62}, where, info)


# What a buffer's previous fill left on its spec; a new fill replaces all of it.
_SPEC_FILL_KEYS = ("seed", "salt", "value", "fill_sha256", "fill_digest", "fast", "wrap",
                   "artifact")


def resolve_inputs(args_spec: list, meta: list, input_body, cfg=None, layers=None):
    """Apply `input` (global fill, per-buffer overrides) -> (args_spec2, effective, refusal).

    `effective` records every buffer's resolved fill, with no hidden defaults."""
    if input_body is None:
        input_body = {}
    if not isinstance(input_body, dict):
        return None, None, req400("'input' must be an object "
                                   "{seed?, salt?, pattern?, value?, per_buffer?}")
    unknown = set(input_body) - {"seed", "salt", "pattern", "value", "fast", "wrap", "per_buffer"}
    if unknown:
        return None, None, req400(f"'input': unknown keys {sorted(unknown)} (accepted: seed, "
                                   "salt, pattern, value, fast, wrap, per_buffer)")
    gcfg, err = parse_fill({k: input_body[k] for k in
                             ("seed", "salt", "pattern", "value", "fast", "wrap")
                             if k in input_body},
                            "input")
    if err is not None:
        return None, None, err
    per: dict = {}
    pb = input_body.get("per_buffer")
    if pb is not None:
        if not isinstance(pb, dict):
            return None, None, req400("'input.per_buffer' must be an object "
                                       "{parameter-index: {pattern,...}}")
        # A buffer by index or name; one buffer named twice across merged layers takes
        # the later entry whole, but one layer may name a buffer once (`layers`).
        why = per_buffer_named_twice(layers if layers is not None else [(None, input_body)], meta)
        if why is not None:
            return None, None, req400(why)
        named: dict = {}
        for k, v in pb.items():
            pi, why = arg_index(k, meta, what="'input.per_buffer'", noun="buffer parameter index")
            if why is not None:
                return None, None, req400(why)
            named[pi] = v
        for pi, v in named.items():
            if not (0 <= pi < len(args_spec)) or args_spec[pi]["kind"] != "buffer":
                return None, None, req400(f"'input.per_buffer' index {pi} is "
                                           "not a buffer parameter of this kernel")
            pcfg, err = parse_fill(v, f"input.per_buffer[{pi}]")
            if err is not None:
                return None, None, err
            per[pi] = pcfg
    # An unnamed buffer keeps its derived fill unless a global fill is set: the
    # deriver zero-seeds integer buffers on purpose.
    has_global = any(k in input_body for k in ("pattern", "seed", "salt", "value", "fast", "wrap"))
    spec2 = [dict(a) for a in args_spec]
    effective = []
    for pi, a in enumerate(spec2):
        if a["kind"] != "buffer":
            continue
        c = per.get(pi) or (gcfg if has_global else None)
        if c is None:
            kept = {"param": pi, "name": meta[pi]["name"], "pattern": a.get("init", "zero")}
            for k in ("seed", "salt", "value", "fast", "wrap"):
                if a.get(k) is not None:
                    kept[k] = a[k]
            effective.append(kept)
            continue
        if c["pattern"] in _SM_MAP_FILLS:
            if a.get("elem") != "u8":
                return None, None, req400(
                    f"input.per_buffer[{pi}]: an {c['pattern']!r} fill is u8 only — buffer "
                    f"{meta[pi]['name']!r} is {a.get('elem')}; the map is one byte per SM")
            if int(a.get("count") or 0) != _SM_SIDE_BYTES:
                return None, None, req400(
                    f"input.per_buffer[{pi}]: an {c['pattern']!r} buffer is exactly "
                    f"{_SM_SIDE_BYTES} bytes (the map format's ceiling, so one buffer fits any "
                    f"chip) — this run sized it {a.get('count')}")
            # A sentinel until apply_sm_side knows the GPU: 0xFF is "not an SM on this
            # chip", which a kernel can detect if the measurement step was skipped.
            a["init"] = "bytes"
            a["seed_bytes"] = b"\xff" * _SM_SIDE_BYTES
            for k in _SPEC_FILL_KEYS:
                a.pop(k, None)
            effective.append({"param": pi, "name": meta[pi]["name"], "pattern": c["pattern"]})
            continue
        if c["pattern"] in _page_side.FILLS:
            fill = c["pattern"]
            want = _page_side.ELEM[fill]
            if a.get("elem") != want:
                return None, None, req400(
                    f"input.per_buffer[{pi}]: a {fill!r} table is {want} — "
                    f"buffer {meta[pi]['name']!r} is {a.get('elem')}")
            rec = {"param": pi, "name": meta[pi]["name"], "pattern": fill}
            if fill == _page_side.PAGE_SIDE:
                bufs = {meta[j]["name"]: j for j, b in enumerate(spec2)
                        if b.get("kind") == "buffer"}
                tpi = bufs.get(c["buffer"])
                if tpi is None:
                    return None, None, req400(
                        f"input.per_buffer[{pi}]: page_side of {c['buffer']!r}, which is not a "
                        f"buffer parameter of this kernel (buffers: {sorted(bufs)})")
                if tpi == pi:
                    return None, None, req400(
                        f"input.per_buffer[{pi}]: a page_side table cannot describe itself")
                a["page_side_of"] = tpi
                rec["buffer"] = c["buffer"]
            # the count is derived in _settle_page_side, once every row is final
            a["init"] = fill
            for k in _SPEC_FILL_KEYS + ("fill_params", "seed_bytes"):
                a.pop(k, None)
            effective.append(rec)
            continue
        if c["pattern"] == ARTIFACT_INIT:
            a["init"] = ARTIFACT_INIT
            for k in _SPEC_FILL_KEYS + ("fill_params", "seed_bytes"):
                a.pop(k, None)
            a["artifact"] = c["artifact"]
            effective.append({"param": pi, "name": meta[pi]["name"], "pattern": ARTIFACT_INIT,
                              "artifact": c["artifact"]})
            continue
        if c["pattern"] == "h5":
            h5info: dict = {}
            raw, n, err = _load_h5_seed(cfg, c, a, f"input.per_buffer[{pi}]", h5info)
            # a seed never pads a glimpse into the buffer it stands for (the loader holds it too)
            err = err or _short_seed(f"input.per_buffer[{pi}]", c, raw, n, a["elem"])
            if err is not None:
                return None, None, err
            whole = run_selection_of(h5info, n) if n != a["count"] else None
            if whole is not None:
                # a run's selection of a larger buffer is not that buffer, which the seed would
                # fill only in part, as [expected] refuses it (launch/layers.py load_expected)
                return None, None, req400(
                    f"input.per_buffer[{pi}] for {meta[pi]['name']!r}: dataset "
                    f"{c['dataset']!r} of {c['path']!r} is a run's selection, {n} of its {whole} "
                    "values, not the whole buffer. " + whole_rerun(
                        h5info, a["count"], "the run that wrote it", "bind that run's .h5"),
                    code="h5_count_mismatch")
            a["init"] = "bytes"
            a["seed_bytes"] = raw
            for k in _SPEC_FILL_KEYS:
                a.pop(k, None)
            effective.append({"param": pi, "name": meta[pi]["name"], "pattern": "h5",
                              "path": c["path"], "dataset": c["dataset"], "elems": n})
            continue
        if c["pattern"] in _RUN_U8_ONLY_PATTERNS and a.get("elem") != "u8":
            return None, None, req400(
                f"input.per_buffer[{pi}]: pattern {c['pattern']!r} is u8 only — buffer "
                f"{meta[pi]['name']!r} is {a.get('elem')}; use 'randn' for a numeric fill")
        a["init"] = c["pattern"]
        for k in _SPEC_FILL_KEYS + ("fill_params",):
            a.pop(k, None)
        if c.get("params"):
            a["fill_params"] = dict(c["params"])
        if (c.get("sha256") or c.get("digest")) and (
                c.get("count") is None
                or int(c["count"]) == int(a.get("count") or -1)) and (
                c.get("elem") is None or c["elem"] == a.get("elem")):
            # The plan's eval-computed fill digest, dropped when the request re-sized the
            # buffer, so the run expands the fill instead of shipping a digest of other bytes.
            if c.get("digest"):
                a["fill_digest"] = c["digest"]
            else:
                a["fill_sha256"] = c["sha256"]
        rec = {"param": pi, "name": meta[pi]["name"], "pattern": c["pattern"]}
        if c["pattern"] in _RUN_SEEDED_PATTERNS:
            a["seed"] = c["seed"]
            rec["seed"] = c["seed"]
        if "salt" in c:
            a["salt"] = rec["salt"] = c["salt"]
        if c.get("params"):
            rec.update(c["params"])
        if c["pattern"] in _RUN_VALUE_PATTERNS:
            a["value"] = c["value"]
            rec["value"] = c["value"]
        for k in ("fast", "wrap"):
            if c.get(k) is not None:
                a[k] = c[k]
                rec[k] = c[k]
        effective.append(rec)
    err = _settle_page_side(spec2, meta, effective)
    if err is not None:
        return None, None, err
    return spec2, effective, None


def _settle_page_side(spec2: list, meta: list, effective) -> Optional[tuple]:
    """Settle the page_side / side_hash rows once every row is resolved -> refusal or None.

    A table's length is derived from its target's final size, and a table never
    describes another table."""
    requested = {pi: a.pop("_count_requested") for pi, a in enumerate(spec2)
                 if "_count_requested" in a}
    rows = _page_side.tables(spec2)
    if not rows:
        return None
    for pi in rows:
        a = spec2[pi]
        t = a.get("page_side_of")
        if t is not None and _page_side.is_table(spec2[t]):
            return req400(
                f"input.per_buffer[{pi}]: page_side of {meta[t]['name']!r}, which is itself a "
                "page_side/side_hash table")
        if isinstance(spec2[t].get("pack") if t is not None else None, dict):
            return req400(
                f"input.per_buffer[{pi}]: page_side of {meta[t]['name']!r}, "
                "a pack-group member — a group ships as ONE buffer, so the "
                "member has no allocation of its own to measure")
    for pi in rows:
        a = spec2[pi]
        derived = _page_side.derived_count(spec2, pi)
        if pi in requested and int(requested[pi]) != derived:
            # a verb's own sizing meets the derived length: the derived wins, and the effective
            # input says so
            for rec in effective or ():
                if isinstance(rec, dict) and rec.get("param") == pi:
                    rec["count_requested"] = int(requested[pi])
                    rec["count"] = derived
        a["count"] = derived
        # Measured per item, so a table is the kernel's input, never a compared output.
        meta[pi]["role"] = "input"
        meta[pi].pop("sig_role", None)  # a pin never judges it either
        meta[pi]["measured"] = a["init"]
        if int(a.get("read_back") or 0) > a["count"]:
            a["read_back"] = a["count"]
        if "count" in meta[pi]:
            meta[pi]["count"] = a["count"]
        if "read_back" in meta[pi]:
            meta[pi]["read_back"] = a.get("read_back", 0)
        if sm_side_in_effective(effective):
            a["page_side_labels"] = "absolute"
    return None


def page_side_in_effective(effective) -> bool:
    return any(isinstance(e, dict) and e.get("pattern") in _page_side.FILLS
               for e in (effective or []))


# A placed buffer is its own allocation on a locality domain (kernelbox.locality.alloc): one domain
# rounds up to the allocation granularity (2 MiB on a B200), and a stripe alternates 16 MiB chunks
# (locality.STRIPE_CHUNK), two at least. Mirrored, not imported (no kernelbox import here), so it is
# a floor; a GPU with a coarser granularity refuses in the worker.
PLACED_GRANULARITY_BYTES = 2 << 20
STRIPE_CHUNK_BYTES = 16 << 20


def _placed_bytes(nbytes: int, a: dict) -> int:
    if not a.get("place") or nbytes <= 0:
        return nbytes
    if a.get("place") == "stripe":
        return max(2, -(-nbytes // STRIPE_CHUNK_BYTES)) * STRIPE_CHUNK_BYTES
    return -(-nbytes // PLACED_GRANULARITY_BYTES) * PLACED_GRANULARITY_BYTES


def alloc_total_bytes(args_spec: list) -> int:
    """Allocated bytes: each pack group once at its stated size (gaps too), plus unpacked ones."""
    total = 0
    seen_groups = set()
    for a in args_spec:
        if a.get("kind") != "buffer":
            continue
        pk = a.get("pack")
        if isinstance(pk, dict) and pk.get("group") is not None:
            g = pk["group"]
            if g not in seen_groups:
                seen_groups.add(g)
                total += _placed_bytes(int(pk.get("bytes") or 0), a)
            continue
        total += _placed_bytes(int(a.get("count") or 0) * _RUN_ELEM_BYTES.get(a.get("elem"), 8), a)
    return total


def run_total_cap() -> Tuple[int, str]:
    """``(bytes, setting)``: the all-buffers cap of a run and the setting that set it. A run whose
    KernelBox boundary KSCOPE_RUN_MAX_TOTAL_BYTES_BY_BOUNDARY names gets that boundary's cap, and
    every other run KSCOPE_RUN_MAX_TOTAL_BYTES, or the operator's larger
    KSCOPE_OPERATOR_RUN_MAX_TOTAL_BYTES in the serve that works for an install's owner
    (sasspatch.operator_limits_apply). The boundary is the one the run's dispatch goes
    to (rsi_core.mcp.current_boundary_name), which an op worker selects from the request's
    ``boundary`` or the serve's default, so the gate, the pair's gate and a reply's ``limits``
    read one value."""
    if RUN_MAX_TOTAL_BYTES_BY_BOUNDARY:
        from rsi_core import mcp as _mcp
        b = _mcp.current_boundary_name()
        if b in RUN_MAX_TOTAL_BYTES_BY_BOUNDARY:
            return (RUN_MAX_TOTAL_BYTES_BY_BOUNDARY[b],
                    f"KSCOPE_RUN_MAX_TOTAL_BYTES_BY_BOUNDARY for boundary {b!r}")
    if sasspatch.OPERATOR_RUN_MAX_TOTAL_BYTES > RUN_MAX_TOTAL_BYTES and sasspatch.operator_limits_apply():
        return sasspatch.OPERATOR_RUN_MAX_TOTAL_BYTES, "KSCOPE_OPERATOR_RUN_MAX_TOTAL_BYTES"
    return RUN_MAX_TOTAL_BYTES, "KSCOPE_RUN_MAX_TOTAL_BYTES"


def total_alloc_refusal(args_spec: list, meta: list, caps=None):
    """The all-buffers allocation gate -> refusal or None; re-run once the plan's pack layout lands.

    `caps` replaces the serve's cap (plan_file's worker-caps mode)."""
    total = alloc_total_bytes(args_spec)
    if "total_bytes" in (caps or {}):
        limit, setting = caps["total_bytes"], "the worker's cap"
    else:
        limit, setting = run_total_cap()
        setting = "this serve's " + setting
    if total <= limit:
        return None
    sizes = ", ".join(f"{m.get('name')}[{a['count']}]:{a['elem']}"
                      for a, m in zip(args_spec, meta)
                      if a.get("kind") == "buffer")
    groups = {}
    for a in args_spec:
        pk = a.get("pack") if a.get("kind") == "buffer" else None
        if isinstance(pk, dict) and pk.get("group") is not None:
            groups[pk["group"]] = int(pk.get("bytes") or 0)
    gnote = ("; pack groups allocate their stated bytes once, gaps "
             "included: " + ", ".join(f"{g}={b:,}"
                                      for g, b in sorted(groups.items()))
             if groups else "")
    return req400(
        f"buffers would total {total:,} bytes ({sizes}{gnote}) — over the /api/sassrun cap of "
        f"{limit:,} ({setting}); make the buffers smaller (a plan "
        "fill's n, or args[i].count), since a run here checks and times kernels, it is not a "
        "full-size workload runner")


# fill-table keys an agent sends to run.args meaning the plan's [args]
_PLAN_FILL_KEYS = frozenset({"fill", "n", "seed", "fast", "salt", "lo", "hi", "elem", "pattern"})


def param_listing(meta: list) -> str:
    """A kernel's parameters as a refusal lists them: "0 a, 1 b, ..." (the first 24), and why
    their names are the p<i> placeholders when the source could not be parsed."""
    return (", ".join(f"{i} {m.get('name')}" for i, m in enumerate(meta[:24])
                      if isinstance(m, dict)) + (", ..." if len(meta) > 24 else "")
            + _names_unknown_note(meta))


def arg_index(k, meta: list, what: str = "'args'", noun: str = "parameter index"):
    """An `args` key (an index or a parameter's unique name) -> (index, None) or (None, why)."""
    try:
        return int(k), None
    except (TypeError, ValueError):
        pass
    hits = [i for i, m in enumerate(meta) if isinstance(m, dict) and m.get("name") == k]
    if len(hits) == 1:
        return hits[0], None
    listing = param_listing(meta)
    if hits:
        return None, (f"{what} key {k!r} is ambiguous: parameters {hits} "
                      f"share that name; use the index ({listing})")
    return None, (f"{what} key {k!r} is neither a {noun} nor a "
                  f"parameter name; this kernel's parameters: {listing}")


def normalize_arg_keys(args_body, meta: list):
    """`args` keyed by index -> (args, None) or (None, why); a param named twice merges."""
    if not isinstance(args_body, dict):
        return args_body, None
    out: dict = {}
    for k, v in args_body.items():
        pi, why = arg_index(k, meta)
        if why is not None:
            return None, why
        key = str(pi)
        if key in out and isinstance(out[key], dict) and isinstance(v, dict):
            v = {**out[key], **v}
        out[key] = v
    return out, None


def sm_side_in_effective(effective) -> bool:
    """Did an sm_side fill survive resolution? Raw layers miss some, or refuse shadowed ones."""
    return any(isinstance(e, dict) and e.get("pattern") == _SM_SIDE_FILL for e in (effective or []))


def sm_map_in_effective(effective) -> bool:
    """Did an sm_side or sm_supplemental fill (a map the serve measures per chip) survive?"""
    return any(isinstance(e, dict) and e.get("pattern") in _SM_MAP_FILLS for e in (effective or []))


