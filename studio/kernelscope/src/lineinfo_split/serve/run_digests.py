"""Output digests on every run reply, and ``same_as``: is this run's output the
bytes of an earlier run's?

``digests`` is ``{output: sha256[:16]}`` of each whole buffer as the worker
hashed it (inputs too: a role word does not decide what a kernel writes).
``run {same_as: <run_id>}`` compares against a stored run, and run_outcome uses
it as the expected verdict when the plan has none. Outputs compare only when
``inputs_key`` matches (sizes, types, fills and scalars, not geometry);
otherwise the answer is ``not_comparable``, never a match.

Readback_storage "full" hashes every buffer whole. A single run that reads back only the selected
elements ("selected", or "auto", the default, once its buffers total 1 MiB) still has the worker
hash each output buffer up to OUTPUT_DIGEST_MAX_BYTES whole (:func:`digest_outputs`), and its other
digests are null. A same_as run takes "full" unless it names another storage (one that selects is
refused), and a baseline whose every digest is null is refused before the GPU (:func:`check_request`).

``same_as: "auto"`` (the page's Run when the plan has no expected outputs) picks its baseline after
the run (:func:`auto_baseline`): the newest earlier run of the same function whose shared inputs
print the same and that kept a digest of every output this run hashed. That run is the last one,
never one known to be right, so its answer is "same as" or "changed" and never a pass or a fail
(run_outcome.py). It keeps the default storage and is never refused: with no baseline it says so.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
from typing import Optional, Tuple

# digest hex digits a reply shows (the row keeps all 64)
SHORT = 16
# fill fields that decide a buffer's bytes (mcp_exec._seed_bytes)
_FILL_KEYS = ("elem", "count", "init", "seed", "salt", "value", "fill_sha256",
              "fill_digest", "fill_params", "fast", "wrap", "lanes", "page_side_of",
              "page_side_labels", "nonfinite", "artifact")
# inputs the worker measures at run time: no host-side print proves two runs alike
UNFINGERPRINTABLE = "unfingerprintable"
_MEASURED_FILLS = ("page_side", "side_hash")
_RUN_ID = re.compile(r"rn_[0-9a-f]{24}")
STATES = ("identical", "differ", "incomplete", "not_comparable")
# same_as "auto": the baseline is the last comparable run (auto_baseline), and "none" says there was none
AUTO = "auto"
NO_BASELINE = "none"
# a selecting single run's worker hashes each output buffer up to this size whole (one pass over its
# bytes; nothing more comes back), so a later run's same_as can judge it
OUTPUT_DIGEST_MAX_BYTES = 64 << 20
# a plain rindex.json in a data dir without an item store is read whole only below exp_tree's
# catalog cap (exptree.MAX_JSON_BYTES)
_LEGACY_MAX_BYTES = 64 * 1024 * 1024
# one run's rindex lookups, parsed once for the pre-GPU check and the block after
_RUN_ROWS: "contextvars.ContextVar[Optional[dict]]" = \
    contextvars.ContextVar("same_as_rows", default=None)


def output_digests(outputs, params=None) -> dict:
    """``{name: sha256 (64 hex) or None}`` of every buffer read back (``params`` is unused)."""
    out = {}
    for o in outputs or []:
        if not isinstance(o, dict):
            continue
        d = o.get("digest")
        sha = d.get("sha256") if isinstance(d, dict) else None
        ok = isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)
        out[str(o.get("name"))] = sha if ok else None
    return out


def short(digests: dict) -> dict:
    return {k: (v[:SHORT] if isinstance(v, str) else None) for k, v in digests.items()}


def _input_row(a):
    """What decides one argument's input bytes, as JSON-able data."""
    if not isinstance(a, dict):
        return None
    kind = a.get("kind")
    if kind == "buffer":
        r = {k: a.get(k) for k in _FILL_KEYS if a.get(k) is not None}
        if r.get("fast") is False:
            # fast = false is the full draw: the bytes an absent key draws
            r.pop("fast")
        sb = a.get("seed_bytes")
        if sb is not None:
            r["bytes"] = hashlib.sha256(bytes(sb)).hexdigest()
        return ["b", r]
    if kind == "scalar":
        ct = a.get("ctype") or a.get("elem")
        return ["s", ct, _scalar_bytes(ct, a.get("value"))]
    # any other argument (param_bytes, tensor_map, ...): all of it, so any difference never compares
    return ["o", {k: (hashlib.sha256(bytes(v)).hexdigest()
                      if isinstance(v, (bytes, bytearray)) else v)
                  for k, v in a.items()}]


def _sha16(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:SHORT]


def inputs_key(args_spec) -> Optional[str]:
    """sha256[:16] of each buffer's fill and size and each scalar, in order; None for a non-list."""
    if not isinstance(args_spec, list):
        return None
    return _sha16([_input_row(a) for a in args_spec])


def input_fingerprints(args_spec, meta) -> Optional[dict]:
    """``{argument: sha256[:16]}`` of what decides its bytes; None for missing or repeated names."""
    if not isinstance(args_spec, list) or not isinstance(meta, list):
        return None
    from ..seed_policy import position_dependent
    out = {}
    for pi, a in enumerate(args_spec):
        m = meta[pi] if pi < len(meta) else None
        name = (m or {}).get("name")
        if not isinstance(name, str) or not name or name in out:
            return None
        if isinstance(a, dict) and a.get("init") in _MEASURED_FILLS:
            out[name] = UNFINGERPRINTABLE
            continue
        row = _input_row(a)
        if isinstance(a, dict) and a.get("kind") == "buffer" \
                and position_dependent(str(a.get("init", "zero")), a):
            row = [row, pi]
        out[name] = _sha16(row)
    return out


# a scalar's ABI type -> the numpy type the launch narrows it to
_SCALAR_NP = {"f32": "float32", "f64": "float64", "f16": "float16",
              "i8": "int8", "u8": "uint8", "i16": "int16", "u16": "uint16",
              "i32": "int32", "u32": "uint32", "i64": "int64", "u64": "uint64"}


def _scalar_bytes(ctype, value):
    """The value as launched (narrowed to its ABI type), so identical bits hash the same."""
    np_t = _SCALAR_NP.get(ctype)
    if np_t is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    try:
        import numpy as np
        if isinstance(value, int) and np_t.startswith(("i", "u")):
            info = np.iinfo(np_t)
            if not info.min <= value <= info.max:
                return value
        return np.asarray(value, dtype=np_t).tobytes().hex()
    except (OverflowError, ValueError, TypeError):
        return value


class run_memo:
    """``with run_memo():`` one run's rindex lookups, read once."""

    def __enter__(self):
        self._tok = _RUN_ROWS.set({})
        return self

    def __exit__(self, *exc):
        _RUN_ROWS.reset(self._tok)
        return False


def _row(data_dir: str, run_id: str) -> Tuple[Optional[dict], str]:
    """The rindex row of ``run_id`` or ``(None, why)``; memoized inside ``run_memo``."""
    memo = _RUN_ROWS.get()
    if memo is None:
        return _read_row(data_dir, run_id)
    key = (data_dir, run_id)
    if key not in memo:
        memo[key] = _read_row(data_dir, run_id)
    return memo[key]


def _read_row(data_dir: str, run_id: str) -> Tuple[Optional[dict], str]:
    """The stored run's row as the rindex view shows it. In an item store only that run and its
    own notes are read (run_items.row), never the whole run index, so the cost does not grow with
    the runs stored. A data dir with no item store has no run items, only perhaps a plain
    rindex.json (a hand-written fixture), which is read as a file, up to the catalog cap."""
    from ..items import run_pages
    if run_pages.is_store(data_dir):
        from .. import items
        from lineinfo_split.items import run_items
        try:
            row = run_items.row(data_dir, run_id)
        except items.ItemError as e:
            if e.code != "item_unreadable":
                return None, f"the stored run is unreadable: {e.code}"
            row = None               # a damaged run is no stored run, as the view leaves it out
        if row is not None:
            return row, ""
        if not run_pages.any_published(data_dir, "run"):
            return None, "no runs are stored on this serve"
        return None, f"no stored run {run_id!r} (runs lists them)"
    path = os.path.join(data_dir, "rindex.json")
    try:
        if os.path.getsize(path) > _LEGACY_MAX_BYTES:
            return None, "the run index is unreadable: it is over 64 MB"
        with open(path) as f:
            idx = json.load(f)
    except FileNotFoundError:
        return None, "no runs are stored on this serve"
    except (OSError, ValueError) as e:
        return None, f"the run index is unreadable: {type(e).__name__}"
    runs = idx.get("runs") if isinstance(idx, dict) else None
    for r in reversed(runs if isinstance(runs, list) else []):
        if isinstance(r, dict) and r.get("id") == run_id:
            return r, ""
    return None, f"no stored run {run_id!r} (runs lists them)"


def check_request(body: dict, data_dir: str) -> Optional[str]:
    """Why ``same_as`` cannot be honoured, before anything is spent, or None."""
    rid = body.get("same_as")
    if rid is None:
        if body.get("same_as_outputs") is not None:
            return "'same_as_outputs' names outputs of a 'same_as' compare: pass same_as too"
        return None
    if rid == AUTO:
        # an early run's collected result is judged as it finishes, so a token passes (the page sends
        # its Run's body, auto included, to collect one)
        if body.get("same_as_outputs") is not None:
            return ("'same_as_outputs' names a 'same_as' run's outputs; same_as \"auto\" compares every "
                    "output this run hashes")
        if body.get("compare"):
            return "same_as \"auto\" judges a single run against the last one; a compare judges side 1 by side 0"
        return None
    if not isinstance(rid, str) or not _RUN_ID.fullmatch(rid):
        return ("'same_as' must be a stored run's run_id (rn_ + 24 hex; runs lists them), or \"auto\" "
                "for the last comparable run")
    names = body.get("same_as_outputs")
    if names is not None and (not isinstance(names, list) or not names or not all(
            isinstance(n, str) and n for n in names)):
        return ("'same_as_outputs' must be a non-empty list of output names "
                "(the outputs to compare; inputs both runs share must match)")
    if body.get("compare"):
        return ("'same_as' judges a single run; a compare already judges its "
                "outputs against side 0")
    if body.get("early_run_token") is not None:
        return ("'same_as' judges an ordinary run; an early run's collected "
                "result is the early job's own")
    if not data_dir:
        return "same_as: this serve has no data dir to read stored runs from"
    row, why = _row(data_dir, rid)
    if row is None:
        return f"same_as: {why}"
    if row.get("kind") != "sassrun":
        return f"same_as: {rid} is a {row.get('kind')} run, not a run of outputs"
    if row.get("mode") == "compare":
        return (f"same_as: {rid} is a compare run, whose digests are its "
                "patched side's; name a single run of the version you trust")
    if not isinstance(row.get("digests"), dict):
        return (f"same_as: {rid} recorded no output digests (stored before runs "
                "kept them); run the baseline again and use that run_id")
    return _no_whole_digests(rid, row, names)


def asks_digests(body: dict) -> bool:
    """Whether a run request compares whole-buffer digests of a named run (``same_as``,
    ``same_as_outputs``), so its own run must take them: absent, its readback_storage is "full"
    (serve/run/prepare.py). same_as "auto" keeps the default storage, whose output digests it reads."""
    return (body.get("same_as") is not None and body.get("same_as") != AUTO) or \
        body.get("same_as_outputs") is not None


def digest_outputs(args_spec, meta) -> list:
    """``args_spec`` with ``digest: True`` on each output buffer up to OUTPUT_DIGEST_MAX_BYTES, which
    the item builder turns into a whole-buffer hash on the worker however little of the buffer comes
    back (mcp_item_build._plain). An output is a buffer the plan does not name an input, and that is
    not read-only, a probe, a pack member or a table the worker measures; one that reads nothing back
    keeps its return as it is (mode "none", which asks no hash)."""
    from ..abi import ELEM_BYTES
    out = []
    for pi, a in enumerate(args_spec if isinstance(args_spec, list) else []):
        m = meta[pi] if isinstance(meta, list) and pi < len(meta) and isinstance(meta[pi], dict) else {}
        n = int(a.get("count") or 0) * ELEM_BYTES.get(a.get("elem"), 0) if isinstance(a, dict) else 0
        if (isinstance(a, dict) and a.get("kind") == "buffer" and m.get("role") != "input"
                and a.get("read_only") is not True and not a.get("probe") and not m.get("probe")
                and not isinstance(a.get("pack"), dict) and a.get("init") not in _MEASURED_FILLS
                and int(a.get("read_back") or 0) > 0 and 0 < n <= OUTPUT_DIGEST_MAX_BYTES):
            a = dict(a, digest=True)
        out.append(a)
    return out


def output_cover(wire_args, meta, digests) -> Tuple[list, list]:
    """``(hashed, unhashed)``: the names of this run's outputs that came back with a whole-buffer digest
    (digest_outputs' mark, or whole storage, a restored window included), and of the others (over
    OUTPUT_DIGEST_MAX_BYTES, a pack member, a window the readback budget cut, or not read back at all). ``wire_args`` is the spec the item builder took (run/entry._wire_args: a const buffer is read-only
    there whatever the plan's role), so an input or a probe is in neither list. Digests are keyed by name,
    so a name two parameters share (an unnamed one's fallback, say) is never compared."""
    wire = wire_args if isinstance(wire_args, list) else []
    names = [m.get("name") if isinstance(m, dict) else None for m in (meta if isinstance(meta, list) else [])]
    hashed, unhashed = [], []
    for pi, a in enumerate(wire):
        m = meta[pi] if pi < len(names) and isinstance(meta[pi], dict) else {}
        name = m.get("name")
        if (not isinstance(a, dict) or a.get("kind") != "buffer" or not isinstance(name, str)
                or m.get("role") == "input" or a.get("read_only") is True or a.get("probe") or m.get("probe")
                or a.get("init") in _MEASURED_FILLS):
            continue
        d = (digests or {}).get(name)
        if isinstance(d, str) and d and names.count(name) == 1:
            hashed.append(name)
        else:
            # read back without a whole digest, or not read back at all: either way never compared
            unhashed.append(name)
    return sorted(hashed), sorted(set(unhashed))


def auto_baseline(data_dir: str, kernel: str, function: str, outputs: list, inputs, ikey, *,
                  run_id: Optional[str] = None, measured: bool = False) -> Tuple[Optional[dict], str]:
    """same_as "auto"'s baseline: ``(row, "")`` for the newest earlier single run of ``kernel``'s
    ``function``, other than ``run_id`` (a resumed run is filed again under its own id), that kept a
    whole-buffer digest of every one of ``outputs`` (output_cover's hashed names) and whose inputs have the
    same names and print the same (``_named_inputs_block``), or ``(None, why)``. Only that kernel's runs are read
    (run_items.kernel_rows), and a store that cannot be read is no baseline, never a failed run."""
    if not outputs:
        return None, "this run kept no whole-buffer digest of any output"
    if not isinstance(inputs, dict):
        # digests and prints are keyed by name, so a kernel that repeats or leaves out one has neither
        return None, "this kernel repeats or leaves out a parameter name, so its buffers cannot be told apart"
    from ..items import run_items, run_pages
    try:
        if not data_dir or not run_pages.is_store(data_dir):
            return None, "this serve keeps no run store to find an earlier run in"
        rows = list(reversed(run_items.kernel_rows(data_dir, kernel)))
    except Exception as e:                                  # noqa: BLE001 - the run itself stands
        return None, f"the earlier runs could not be read ({type(e).__name__})"
    # newest first; sorted is stable, so rows with the same stamp keep the index's newest-first order
    for row in sorted(rows, key=lambda r: str(r.get("created_at") or ""), reverse=True):
        theirs = row.get("digests")
        # an earlier run with per-input prints only: one without them repeated a name, so its digests
        # may be another buffer's
        if (row.get("kind") != "sassrun" or row.get("mode") != "single" or row.get("ok") is False
                or (run_id is not None and row.get("id") == run_id)
                or row.get("function") != function or not isinstance(theirs, dict)
                or not (isinstance(row.get("inputs"), dict) or not inputs)   # a row stores none when empty
                or not all(isinstance(theirs.get(n), str) and theirs[n] for n in outputs)):
            continue
        # every input on both sides, by name: one renamed (scale=2 then factor=3) is another input
        seen = {}
        if _named_inputs_block(seen, row, inputs, ikey, measured) is None and "inputs_only_in" not in seen:
            return row, ""
    if measured:
        # a table both runs share has no print to match (_named_inputs_block), so none ever will
        return None, "a page_side or side_hash table is measured on the worker, and no print can match it"
    return None, ("no earlier run of this function with the same inputs kept these outputs' digests, so the "
                  "next run compares with this one")


def _no_whole_digests(rid: str, row: dict, names) -> Optional[str]:
    """Why baseline ``row`` holds nothing to compare, or None: every digest it kept is null (every
    named one, under ``same_as_outputs``). Such a run read back only selected elements, which
    hashes nothing, so this run would spend its GPU time to come back "incomplete". A name the
    baseline lacks is left to the verdict, which says so."""
    from .. import mcp_exec
    from ..launch.base import size_text
    digests = row["digests"]
    kept = [digests[n] for n in (names if names is not None else digests) if n in digests]
    if not kept or any(isinstance(d, str) and d for d in kept):
        return None
    which = "named outputs" if names is not None else "buffers"
    auto = (f"readback_storage \"selected\", or \"auto\" once a run's buffers total "
            f"{size_text(mcp_exec.AUTO_WHOLE_BYTES)}")
    if row.get("readback_storage") == "selected":
        why = f"it read back only the selected elements ({auto}), which hashes nothing"
        fix = "readback_storage: \"full\""
    else:
        # a row stored before runs said their storage, or one whose buffers were never hashed
        why = (f"it read back only the selected elements ({auto}), or none of its {which} was "
               "hashed whole (capture off, or a pack group)")
        fix = "readback_storage: \"full\" and those buffers read back"
    return (f"same_as: {rid} kept no whole-buffer digest of its {which}, because {why}, so there "
            f"is nothing to compare this run with and nothing was run. Run the baseline again with "
            f"{fix}, then point same_as at that run")


def storage_refusal(storage: str, buffer_bytes: int) -> str:
    """Why a same_as run that asked for storage which keeps only the selected elements of its
    buffers is refused before the GPU: it would take no digest to compare."""
    from .. import mcp_exec
    from ..launch.base import size_text
    asked = ("readback_storage \"selected\"" if storage == "selected" else
             f"readback_storage \"auto\" over {buffer_bytes:,} bytes of buffers (it keeps them "
             f"whole only below {size_text(mcp_exec.AUTO_WHOLE_BYTES)})")
    return (f"same_as compares whole-buffer digests, and {asked} reads back only the selected "
            "elements, unhashed, so this run may have no digest to compare; nothing was run. "
            "Send readback_storage: \"full\", or leave it out: a same_as run then takes "
            "\"full\"")


def position_salted(args_spec, meta=None) -> list:
    """Names (else ``param <i>``) of buffers whose fill draws by position."""
    from ..seed_policy import position_dependent
    out = []
    for pi, a in enumerate(args_spec if isinstance(args_spec, list) else []):
        if not isinstance(a, dict) or a.get("kind") != "buffer":
            continue
        if position_dependent(str(a.get("init", "zero")), a):
            m = meta[pi] if isinstance(meta, list) and pi < len(meta) else None
            out.append((m or {}).get("name") or f"param {pi}")
    return out


# why the same fill can give other bytes in another kernel
POSITION_HINT = ("{names}: this fill mixes the parameter's position into its bytes "
                 "(lis always; a random fill at seed 0 or 1, the default), so at "
                 "another position it draws other bytes. For bytes that match across "
                 "kernels, state salt = K on both sides (a random fill: or seed >= 2).")


def has_measured_input(args_spec) -> bool:
    """Whether a launch has a page_side/side_hash table, whose bytes the worker measures."""
    return any(isinstance(a, dict) and a.get("init") in _MEASURED_FILLS
               for a in (args_spec if isinstance(args_spec, list) else []))


def _named_inputs_block(out: dict, row: dict, inputs, ikey, measured) -> Optional[dict]:
    """``same_as_outputs``' input rule: the not_comparable answer, or None.
    Shared inputs must print the same; one-sided inputs do not block."""
    there = row.get("inputs")
    if not isinstance(there, dict) or not isinstance(inputs, dict):
        # no prints on one side (a row stored before rows kept them, or a kernel that repeats
        # or leaves out a parameter name): the whole inputs key decides, which never covered a
        # page_side/side_hash table's measured bytes, so not with one of those
        why = ("a run kept no per-input prints (stored before same_as_outputs, or its "
               "kernel repeats or leaves out a parameter name), so the whole inputs key "
               "decides")
        if measured:
            return dict(out, state="not_comparable",
                        why=why + ", and it cannot see this run's page_side/side_hash "
                                  "table's measured bytes")
        if ikey and row.get("inputs_key") == ikey:
            return None
        return dict(out, state="not_comparable", why=why + ", and the inputs differ")
    shared = sorted(set(there) & set(inputs))
    blind = [n for n in shared if UNFINGERPRINTABLE in (there[n], inputs[n])]
    if blind:
        return dict(out, state="not_comparable",
                    why=f"shared input(s) {', '.join(blind)} are measured by the "
                        "worker at run time (page_side/side_hash): no print can "
                        "say both runs had the same bytes")
    bad = [n for n in shared if there[n] != inputs[n]]
    if bad:
        return dict(out, state="not_comparable",
                    why=f"shared input(s) differ: {', '.join(bad)}; outputs of "
                        "other inputs say nothing")
    only = {k: v for k, v in (("this run", sorted(set(inputs) - set(there))),
                              ("that run", sorted(set(there) - set(inputs)))) if v}
    if only:
        out["inputs_only_in"] = only
    return None


def same_as_block(data_dir: str, run_id: str, digests: dict,
                  ikey: Optional[str], position_salted=(), probes=(),
                  outputs=None, inputs=None, measured=False) -> dict:
    """This run's outputs against stored run ``run_id``'s; plan probe buffers
    are left out as ``ignored_probes``."""
    row, why = _row(data_dir, run_id)
    return same_as_verdict({"run_id": run_id}, row, digests, ikey,
                           missing_why=why or f"{run_id} recorded no output digests",
                           position_salted=position_salted, probes=probes,
                           outputs=outputs, inputs=inputs, measured=measured)


def same_as_verdict(out: dict, row: Optional[dict], digests: dict, ikey: Optional[str], *,
                    missing_why: str, position_salted=(), probes=(), outputs=None,
                    inputs=None, measured=False, named_hint: bool = True) -> dict:
    """``same_as``'s rule with the other run's row in hand (``{digests, inputs_key, inputs}``):
    ``out`` plus the state and why. The sweep's reference row uses it as run's same_as does,
    with no ``named_hint`` (a sweep takes no same_as_outputs)."""
    out = dict(out)
    probes = sorted(k for k in probes if k in digests)
    if probes:
        out["ignored_probes"] = probes
        digests = {k: v for k, v in digests.items() if k not in probes}
    theirs = row.get("digests") if isinstance(row, dict) else None
    if not isinstance(theirs, dict):
        return dict(out, state="not_comparable", why=missing_why)
    out["of"] = {k: row.get(k) for k in ("artifact", "function", "version_id")
                 if row.get(k) is not None}
    if outputs is not None:
        blocked = _named_inputs_block(out, row, inputs, ikey, measured)
        if blocked is not None:
            return blocked
        names = sorted(set(outputs))
        lack = [n for n in names if n not in digests or n not in theirs]
        if lack:
            return dict(out, state="not_comparable",
                        why=f"no output named {', '.join(lack)} in "
                            + ("both runs" if all(n not in theirs for n in lack)
                               else "one of the runs")
                            + f" (here: {sorted(digests)}, there: {sorted(theirs)})")
        out["compared"] = names
        digests = {k: digests[k] for k in names}
        theirs = {k: theirs[k] for k in names}
    elif not ikey or row.get("inputs_key") != ikey:
        out = dict(out, state="not_comparable",
                   why="the inputs differ (buffer sizes, fills or scalar values): "
                       "outputs of other inputs say nothing"
                       + ("; to compare named outputs whose inputs both runs share, pass "
                          "same_as_outputs: [names]" if named_hint else ""))
        if position_salted:
            out["hint"] = POSITION_HINT.format(names=", ".join(map(str, position_salted)))
        return out
    if probes:
        theirs = {k: v for k, v in theirs.items() if k not in probes}
    if set(theirs) != set(digests):
        return dict(out, state="not_comparable",
                    why=f"other outputs: {sorted(theirs)} there, {sorted(digests)} here")
    if not digests:
        return dict(out, state="not_comparable",
                    why="no output buffers to compare (every buffer is an "
                        "input" + (" or a probe" if probes else "") + ")")
    differ = sorted(k for k in digests
                    if digests[k] and theirs[k] and digests[k] != theirs[k])
    unknown = sorted(k for k in digests if not (digests[k] and theirs[k]))
    out["n"] = len(digests)
    if differ:
        out.update(state="differ", differ=differ)
    elif unknown:
        out.update(state="incomplete",
                   why=f"no whole-buffer digest for {unknown} (capture off?)")
    else:
        out["state"] = "identical"
    if differ and unknown:
        out["unknown"] = unknown
    return out


def to_front(payload: dict) -> dict:
    """``payload`` with ``digests`` and ``same_as`` right after its head, where a cut reply keeps them."""
    lead = [k for k in ("ok", "stage", "name", "function") if k in payload]
    mine = [k for k in ("digests", "same_as") if k in payload]
    if not mine:
        return payload
    order = lead + mine + [k for k in payload if k not in lead and k not in mine]
    return {k: payload[k] for k in order}
