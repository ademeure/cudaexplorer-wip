"""The kernel axis and the reference row of a sweep (docs/PLAN_DEFINES.md §6).

A sweep may run several kernels of one artifact build (``functions``), each at its own plan's
points, and compare every row with one reference row (``reference: {function?, point?}``). This
module owns the two request keys, the reply's ``axes`` with each row's ``at``, and the judging of
a row against the reference row: the speedup from the two rows' times (only on one board, with
the same inputs and the same bench method), and whether their outputs are the same bytes, by
run's own ``same_as`` rule (``run_digests.same_as_verdict``). What the judging needs is each
row's ``basis`` in the record: its board, dims, bench method, digests and input prints. The
judging reads only stored rows, so ``sweep_get`` judges a stored sweep against another
reference row with no GPU run, or against a row of another stored sweep of the same artifact
(``judge_against_sweep``, the before and after of two builds). ``serve/sweep_ops.py`` runs the
sweep.
"""
from __future__ import annotations

import json
import math
import re
import time
from typing import Dict, List, Optional, Tuple

from . import run_digests
from .validate import refuse

REFERENCE_UNKNOWN = "sweep_reference_unknown"
RECORD_MALFORMED = "sweep_record_malformed"
REFERENCE_KEYS = frozenset({"function", "point"})
#: a row's record-only block (its own board, dims, bench method, digests and input prints),
#: never in a reply
BASIS = "basis"
#: marks a reference row the request's points or the plan's sweep did not name: it runs, and stays
#: out of the aggregate and the record's points
REFERENCE_ONLY = "reference_only"
#: the kernels one sweep may name
FUNCTIONS_MAX = 16
#: the name of a plan's one point when it declares no [shapes] (PLAN_SWEEPS.md §1, "base")
BASE_POINT = "base"


def _req(msg: str):
    return refuse(400, "request", "bad_request", msg)


def request_kernels(body: dict) -> Tuple[Optional[List[str]], Optional[tuple]]:
    """The kernels a sweep runs, from ``function`` or ``functions`` -> (kernels, refusal)."""
    fn, fns = body.get("function"), body.get("functions")
    if fns is None:
        if not isinstance(fn, str) or not fn:
            return None, _req("'name' and 'function' are required: the built artifact and its "
                              "kernel ('functions: [k1, k2]' sweeps several kernels of it)")
        return [fn], None
    if fn is not None:
        return None, _req("give 'function' (one kernel) or 'functions' (several kernels of the "
                          "artifact), not both")
    if not isinstance(fns, list) or not fns or any(not isinstance(x, str) or not x for x in fns):
        return None, _req("'functions' must be a nonempty list of the artifact's kernel names "
                          "(a list even for one kernel; 'function' takes a single name)")
    if len(set(fns)) != len(fns):
        return None, _req("'functions' names a kernel twice")
    if len(fns) > FUNCTIONS_MAX:
        return None, _req(f"'functions' names {len(fns)} kernels, over {FUNCTIONS_MAX}")
    return list(fns), None


def unknown_kernel(fn: str, name: str, art_fns: List[str]) -> tuple:
    """The refusal of a ``functions`` entry the artifact's build does not have."""
    return refuse(404, "request", "unknown_function",
                  f"{fn!r} is not a kernel of {name}'s build (its kernels: "
                  f"{', '.join(art_fns[:16])}" + (", ..." if len(art_fns) > 16 else "")
                  + "); nothing was run",
                  hint="name kernels of the one build: every kernel of a sweep ships one cubin")


def request_reference(body: dict) -> Tuple[Optional[dict], Optional[tuple]]:
    """The request's ``reference`` as a dict, None when absent -> (reference, refusal)."""
    reference = body.get("reference")
    if reference is None:
        return None, None
    if not isinstance(reference, dict) or set(reference) - REFERENCE_KEYS or any(
            not isinstance(v, str) or not v for v in reference.values()):
        return None, _req("'reference' must be {function?, point?}: the row every other row is "
                          "compared with (function defaults to the first kernel, point to its "
                          "plan's default point)")
    return dict(reference), None


def pick_reference(reference: dict, kernels: List[str], points_of: Dict[str, List[str]],
                   default_of: Dict[str, str], whose: str
                   ) -> Tuple[Optional[Tuple[str, str]], Optional[tuple]]:
    """The reference row's ``(function, point)`` -> (row, refusal). ``points_of`` holds the points
    each kernel may name, ``whose`` says where they come from (the plans, a stored sweep)."""
    fn = reference.get("function") or kernels[0]
    if fn not in kernels:
        return None, refuse(409, "plan", REFERENCE_UNKNOWN,
                            f"the reference kernel {fn!r} is not a kernel of {whose} (its "
                            f"kernels: {', '.join(kernels)}); nothing was run",
                            hint="name one of the sweep's kernels, or leave 'function' out for "
                                 "the first one")
    point = reference.get("point") or default_of.get(fn)
    have = points_of.get(fn) or []
    if point is None:
        return None, refuse(409, "plan", REFERENCE_UNKNOWN,
                            f"{whose} keeps no default point for {fn!r}; nothing was run",
                            hint="name the reference's point: one of " + ", ".join(have[:16]))
    if point not in have:
        return None, refuse(409, "plan", REFERENCE_UNKNOWN,
                            f"the reference point {point!r} is not a point of {fn!r} in {whose} "
                            f"(its points: {', '.join(have[:16])}"
                            + (", ..." if len(have) > 16 else "") + "); nothing was run",
                            hint="name one of its points, or leave 'point' out for its default")
    return (fn, point), None


def row_basis(rr, judge, *, dispatch: int, board: Optional[str], bench) -> dict:
    """What judging a row against a reference row needs: the full uuid of the board it ran on,
    the dispatch, its resolved dims and bench method, and, for a result that ran, each buffer's
    whole-buffer digest and the prints of its inputs, as a run's record keeps them
    (serve/run/execute.py)."""
    judge = judge if isinstance(judge, dict) else {}
    basis = {"dispatch": dispatch, "board": board, "dims": judge.get("dims"),
             "bench": bench if isinstance(bench, dict) else None}
    if rr is None or not getattr(rr, "ok", False):
        return basis
    from .run.plan_layers import probe_names   # lazy: the serve process loads run only to run
    meta, spec = judge.get("meta") or [], judge.get("args_spec") or []
    outs = []
    for i, o in enumerate(rr.outputs or []):
        m = meta[i] if i < len(meta) else {}
        if o is None:
            if m.get("kind") == "buffer":
                outs.append({"name": m.get("name")})      # capture off: a buffer with no digest
            continue
        outs.append({"name": m.get("name"), "digest": o.get("digest")})
    prints = run_digests.input_fingerprints(spec, meta)
    basis.update(digests=run_digests.output_digests(outs),
                 inputs_key=run_digests.inputs_key(spec),
                 **({"inputs": prints} if prints else {}),
                 probes=probe_names(spec, meta),
                 position_salted=run_digests.position_salted(spec, meta),
                 measured=run_digests.has_measured_input(spec))
    return basis


def board_of(uuid) -> Optional[str]:
    """A GPU uuid as replies show a board: its first 8 hex digits past a GPU- or MIG- prefix, or
    its own text (at most 16 characters) when it has no hex digit; None only for no uuid.
    Display only: two rows are on one board when their full uuids (the basis) are equal."""
    if not isinstance(uuid, str) or not uuid.strip():
        return None
    u = uuid.strip()
    if u[:4].upper() in ("GPU-", "MIG-"):
        u = u[4:]
    return re.sub(r"[^0-9a-fA-F]", "", u)[:8].lower() or (u or uuid.strip())[:16]


def _identity(v) -> tuple:
    """A value's identity on an axis: True is never 1, and 64 never "64"."""
    return type(v).__name__, json.dumps(v, sort_keys=True, default=str)


def _axis_order(v) -> tuple:
    if v is None:
        return (4, "")
    if isinstance(v, bool):
        return (1, int(v))
    if isinstance(v, (int, float)):
        return (0, v)
    return (2, v) if isinstance(v, str) else (3, _identity(v)[1])


def _axis_values(values) -> list:
    """Each distinct value once, as the rows hold it: numbers ascending, then booleans, words,
    anything else, and null last."""
    seen: dict = {}
    for v in values:
        seen.setdefault(_identity(v), v)
    return sorted(seen.values(), key=_axis_order)


def _sass_number(text) -> Optional[float]:
    """The number a SASS define's value text stands for, which orders an axis's values; None for no number."""
    try:
        return float(text) if "." in text else float(int(text, 0))
    except (TypeError, ValueError):
        return None


def _sass_values(values) -> list:
    """Each distinct SASS value text once, as the plan's [sass_defines] check wrote it (the immediate's own
    text): ordered by the number it stands for, then by its text, and null last for a row with no table."""
    texts = sorted({v for v in values if isinstance(v, str)},
                   key=lambda v: (_sass_number(v) is None, _sass_number(v) or 0.0, v))
    return texts + ([None] if None in values else [])


def set_axes(rows: List[dict], kernels: List[str], dims_of: List[Optional[dict]],
             sass_of: Optional[List[Optional[dict]]] = None) -> List[dict]:
    """The sweep's axes, and each row's ``at`` (its value on every axis). The kernel is an axis
    when two or more kernels have rows (``points`` may leave one none), a dim is one when its
    value differs between rows whose dims are known (a row whose point never resolved has none,
    and its values are null), and so is a SASS define (``sass_of``, each row's ``[sass_defines]``
    values, given when some point runs on a variant; docs/PLAN_DEFINES.md §5.2), whose values are
    the define's text, one canonical text for each value."""
    ran = [k for k in kernels if any(row.get("function") == k for row in rows)]
    axes = [{"key": "function", "values": ran}] if len(ran) > 1 else []
    sass_of = sass_of or [None] * len(rows)
    for prefix, each, ordered in (("dims.", dims_of, _axis_values), ("sass.", sass_of, _sass_values)):
        known = [d for d in each if isinstance(d, dict)]
        for name in sorted({k for d in known for k in d}):
            values = [d.get(name) for d in known]
            if len({_identity(v) for v in values}) > 1:
                axes.append({"key": prefix + name, "values": ordered(values)})
    for row, dims, sass in zip(rows, dims_of, sass_of):
        at = {}
        for ax in axes:
            key = ax["key"]
            if key == "function":
                at["function"] = row.get("function")
            elif key.startswith("dims."):
                at[key] = dims.get(key[len("dims."):]) if isinstance(dims, dict) else None
            elif key.startswith("sass."):
                at[key] = sass.get(key[len("sass."):]) if isinstance(sass, dict) else None
        row["at"] = at
    return axes


def _time(row: dict) -> Optional[float]:
    t = row.get("time_us")
    if row.get("state") in ("error", "refused") or isinstance(t, bool) \
            or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0:
        return None
    return float(t)


def _ran(row: dict) -> bool:
    return row.get("state") in ("pass", "fail", "unverified")


def _label(row: dict) -> str:
    return f"{row.get('function')} · {row.get('point')}"


_SHA256 = re.compile(r"[0-9a-f]{64}")


def is_names(v, *, nonempty: bool = False) -> bool:
    """Whether ``v`` is a list of strings; with ``nonempty``, a nonempty list of nonempty ones."""
    return isinstance(v, list) and all(isinstance(x, str) for x in v) and (
        not nonempty or (bool(v) and all(v)))


def _basis_problem(basis: dict) -> Optional[str]:
    """Why a stored basis cannot be read as row_basis writes it, or None. A digest may be null
    (a buffer whose capture was off), never anything but a 64-hex sha256."""
    checks = (
        ("dispatch", lambda v: v is None or (isinstance(v, int) and not isinstance(v, bool))),
        ("board", lambda v: v is None or isinstance(v, str)),
        ("dims", lambda v: v is None or isinstance(v, dict)),
        ("bench", lambda v: v is None or isinstance(v, dict)),
        ("digests", lambda v: isinstance(v, dict) and all(
            isinstance(k, str) and (d is None or (isinstance(d, str) and _SHA256.fullmatch(d)))
            for k, d in v.items())),
        ("inputs_key", lambda v: v is None or isinstance(v, str)),
        ("inputs", lambda v: v is None or isinstance(v, dict) and all(
            isinstance(k, str) and isinstance(x, str) for k, x in v.items())),
        ("probes", is_names),
        ("position_salted", is_names),
        ("measured", lambda v: isinstance(v, bool)))
    bad = [k for k, ok in checks if k in basis and not ok(basis[k])]
    return f"its {BASIS} holds a malformed {', '.join(bad)}" if bad else None


def _malformed(row: dict) -> Optional[str]:
    """Why a stored row cannot be judged at all, or None."""
    if not isinstance(row.get("function"), str) or not isinstance(row.get("point"), str):
        return "its function or point is not a name"
    if BASIS not in row:
        return None
    if not isinstance(row[BASIS], dict):
        return f"its {BASIS} is not a table"
    return _basis_problem(row[BASIS])


def _other_inputs(mine: dict, theirs: dict) -> Optional[str]:
    """Why two rows did not have the same inputs, or None. The input prints decide: the same
    names, every print equal. When either row has none, the whole inputs keys decide, and only
    when neither row recorded prints or a key do the dims. Dims that only shape the launch
    never matter once the prints agree."""
    d1, d0 = mine.get("dims"), theirs.get("dims")
    dims = isinstance(d0, dict) and isinstance(d1, dict)
    diff = sorted(k for k in set(d0) | set(d1)
                  if _identity(d0.get(k)) != _identity(d1.get(k))) if dims else []
    # the dims that differ, said first because they usually explain the prints
    sizes = [f"{k} = {d1.get(k)} here, {d0.get(k)} in the reference" for k in diff[:4]]
    p1, p0 = mine.get("inputs"), theirs.get("inputs")
    if isinstance(p0, dict) and isinstance(p1, dict):
        bad = [k for k in sorted(set(p0) | set(p1)) if p0.get(k) != p1.get(k)]
        if not bad:
            return None
        only = [k for k in bad if (k in p0) != (k in p1)]
        return ("other inputs: " + "; ".join(sizes + [
            ", ".join(bad[:4]) + " differ from the reference's (a fill, a size or a scalar "
            "value)" + (f", and {', '.join(only[:4])} only on one side" if only else "")]))
    k1, k0 = mine.get("inputs_key"), theirs.get("inputs_key")
    if isinstance(k0, str) or isinstance(k1, str):
        return None if k0 == k1 else "other inputs: " + "; ".join(
            sizes + ["the whole inputs keys differ (buffer sizes, fills or scalar values)"])
    if not dims:
        return "the record keeps no inputs or dims for a row, so the same inputs are not shown"
    return ("other inputs: " + ", ".join(sizes)) if diff else None


def _timing_method(row: dict) -> str:
    """How the row was timed, in words: its benchmark settings and the method the worker
    reported (bench_dither's dithered, or the timer tick it stayed on)."""
    if row.get("dithered") is True:
        return "dithered below the timer tick"
    if isinstance(row.get("on_the_tick"), str):
        return f"on the timer tick ({row['on_the_tick']})"
    return "at the timer's resolution"


def _other_timing(row: dict, mine: dict, reference: dict, theirs: dict) -> Optional[str]:
    """Why two rows' times were taken another way (the bench settings asked, or the method the
    worker reported), or None."""
    b1, b0 = mine.get("bench"), theirs.get("bench")
    if _identity(b1) != _identity(b0):
        keys = sorted(k for k in set(b0 or {}) | set(b1 or {})
                      if _identity((b0 or {}).get(k)) != _identity((b1 or {}).get(k)))
        return ("another bench method: " + (", ".join(keys[:6]) or "benchmark")
                + " differ from the reference's")
    m1, m0 = _timing_method(row), _timing_method(reference)
    if m1 != m0:
        return f"timed another way: {m1} here, {m0} in the reference"
    return None


def _outputs(mine: dict, theirs: dict) -> Tuple[str, Optional[str]]:
    """``same``, ``differ`` or ``not_compared`` with its why, by run's same_as rule: the row is
    this run and the reference row the stored one. Bit equality only."""
    if "digests" not in mine or "digests" not in theirs:
        whose = "this row" if "digests" not in mine else "the reference row"
        return "not_compared", f"the record keeps no output digests for {whose}"
    # every buffer by name, as the inputs were judged by name (_other_inputs): same_as's named
    # form, whose prints rule is the one that decided the inputs match
    probes = set(mine.get("probes") or ()) | set(theirs.get("probes") or ())
    names = sorted((set(mine["digests"]) | set(theirs["digests"])) - probes)
    v = run_digests.same_as_verdict(
        {}, theirs, mine["digests"], mine.get("inputs_key"),
        missing_why="the reference row recorded no output digests",
        position_salted=mine.get("position_salted") or (), probes=sorted(probes),
        outputs=names, inputs=mine.get("inputs"), measured=bool(mine.get("measured")),
        named_hint=False)
    state = v.get("state")
    if state == "identical":
        return "same", None
    if state == "differ":
        return "differ", ("bit equality: the bytes of " + ", ".join(v.get("differ") or [])
                          + " differ from the reference row's (a reordered reduction differs "
                          "too)")
    why = v.get("why") or f"same_as says {state}"
    return "not_compared", why + (f" ({v['hint']})" if v.get("hint") else "")


def _not_judged(why: str) -> dict:
    return {"speedup": None, "outputs": "not_compared", "same_board": False, "why": why}


def record_time(t) -> Optional[float]:
    """A record's ``t`` (seconds since the epoch) when it falls in the years 1 to 9999, else None:
    a field an older or damaged record holds as anything else, an out-of-range 1e300 among them."""
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        return None
    try:
        year = time.gmtime(t).tm_year
    except (OverflowError, OSError, ValueError):
        return None
    return t if 1 <= year <= 9999 else None


#: the cross-sweep reference block's note: what every row judged against another sweep shares
OTHER_SWEEP_NOTE = ("The reference row is from another sweep (another dispatch), so times on the "
                    "shared box may have drifted between the two.")


def _measured_inputs(basis: dict) -> Optional[List[str]]:
    """The inputs of a row the worker fills on the GPU at run time (page_side/side_hash), whose
    bytes no print shows: those printed unfingerprintable, [] when the row kept no prints but has
    one, None when it has none."""
    prints = basis.get("inputs")
    if isinstance(prints, dict):
        return sorted(k for k, v in prints.items() if v == run_digests.UNFINGERPRINTABLE) or None
    return [] if basis.get("measured") is True else None


def _blind_words(names: List[str]) -> str:
    if not names:
        return ("an input is filled on the GPU at run time, so its bytes cannot be shown to match "
                "the reference's across two sweeps")
    one = len(names) == 1
    return (f"{', '.join(names[:4])} {'is an input' if one else 'are inputs'} filled on the GPU at "
            f"run time, so {'its' if one else 'their'} bytes cannot be shown to match the "
            "reference's across two sweeps")


def _vs_ref(row: dict, reference: dict, across_sweeps: bool = False) -> dict:
    """``row`` judged against ``reference``. ``across_sweeps`` says the reference row is a row of
    another stored sweep: its dispatch indices count another sweep's dispatches, and what every
    row shares then is the reference block's note (OTHER_SWEEP_NOTE), never a row's why."""
    if _malformed(row) is not None:
        return _not_judged(f"this row is not judged: {_malformed(row)}")
    if _malformed(reference) is not None:
        return _not_judged(f"the reference row is not judged: {_malformed(reference)}")
    if not _ran(reference):
        return _not_judged(f"the reference row {_label(reference)} did not run cleanly "
                           f"({reference.get('state')}"
                           + (f": {reference['why']}" if reference.get("why") else "") + ")")
    if not _ran(row):
        return _not_judged(f"this row did not run cleanly ({row.get('state')})")
    mine, theirs = row.get(BASIS), reference.get(BASIS)
    if not isinstance(mine, dict) or not isinstance(theirs, dict):
        return _not_judged("the record keeps no board, inputs or digests for "
                           + ("this row" if not isinstance(mine, dict) else "the reference row")
                           + " (a sweep stored before rows kept them)")
    whys: List[str] = []
    u1, u0 = mine.get("board"), theirs.get("board")
    same_board = isinstance(u0, str) and isinstance(u1, str) and u0 == u1
    if not (isinstance(u0, str) and isinstance(u1, str)):
        whys.append("a row reported no GPU uuid, so one board is not shown")
    elif u0 != u1:
        whys.append(f"the reference ran on board {board_of(u0)} and this row on {board_of(u1)}: "
                    "times from two boards are not compared")
    d0, d1 = theirs.get("dispatch"), mine.get("dispatch")
    if not across_sweeps and same_board and isinstance(d0, int) and isinstance(d1, int) \
            and d0 != d1:
        whys.append(f"the reference ran in dispatch {d0 + 1} and this row in dispatch {d1 + 1}, "
                    "on the same board (the sweep did not fit one dispatch)")
    other = _other_inputs(mine, theirs)
    # across two sweeps only, inputs the worker fills at run time are two runs' bytes: the rows of
    # one sweep are judged as they always were
    sides = [m for m in (_measured_inputs(mine), _measured_inputs(theirs)) if m is not None] \
        if other is None and across_sweeps else []
    blind = _blind_words(sorted(set().union(*sides))) if sides else None
    timing = _other_timing(row, mine, reference, theirs) if other is None else None
    t0, t1 = _time(reference), _time(row)
    speedup = None
    if other is not None:
        whys.append(other)
    elif blind:
        whys.append(blind)
    elif timing is not None:
        whys.append(timing)
    elif not (t0 and t1):
        whys.append(("the reference row" if not t0 else "this row") + " has no time")
    elif same_board:
        speedup = round(t0 / t1, 4)
    # outputs of other inputs say nothing, so they are compared only when the inputs are shown
    # to match (blind inputs are not: the sentence above says why, once)
    outputs, owhy = ("not_compared", None) if other is not None or blind \
        else _outputs(mine, theirs)
    if owhy and owhy not in whys:
        whys.append(owhy)
    return {"speedup": speedup, "outputs": outputs, "same_board": same_board,
            "why": "; ".join(whys) or None}


def _reference_block(reference: dict) -> dict:
    return {"function": reference.get("function"), "point": reference.get("point"),
            "time_us": _time(reference), "state": reference.get("state")}


def judge_rows(rows: List[dict], reference_index: int) -> Tuple[dict, List[Optional[dict]]]:
    """The reply's ``reference`` block and each row's ``vs_ref`` against row
    ``reference_index``, from the stored rows alone. The reference row's own ``vs_ref`` is
    None."""
    reference = rows[reference_index]
    return _reference_block(reference), [None if i == reference_index else _vs_ref(row, reference)
                                         for i, row in enumerate(rows)]


def _build(row: dict, record: dict) -> tuple:
    """The build a row ran: its cubin sha256 and patch id, else its record's (a row refused before
    its export names neither)."""
    sha = row.get("cubin_sha256") or record.get("cubin_sha256")
    return (sha.lower() if isinstance(sha, str) else None,
            row["patch_id"] if "patch_id" in row else record.get("patch_id"))


def _patch_words(patch_id) -> str:
    return ("no SASS patch" if patch_id == 0 else "no patch id" if patch_id is None
            else f"patch {patch_id}")


def _other_build_words(build: tuple, ref_build: tuple) -> str:
    """A row's build beside the reference's, never in the same words on both sides: by patch, and
    by the cubin's first 8 hex digits too when the patches read alike (a rebuild)."""
    mine, theirs = _patch_words(build[1]), _patch_words(ref_build[1])
    if mine == theirs:
        mine, theirs = (f"{'cubin ' + sha[:8] if sha else 'an unknown cubin'}, {words}"
                        for sha, words in ((build[0], mine), (ref_build[0], theirs)))
    return f"a different build ({mine}) from the reference ({theirs})"


def judge_against_sweep(rows: List[dict], record: dict, reference: dict, ref_record: dict,
                        ref_sweep_id: str) -> Tuple[dict, List[dict]]:
    """The reply's ``reference`` block and each row's ``vs_ref`` against ``reference``, a row of
    another stored sweep (``ref_record``), from the two records alone. Every row ran in another
    dispatch than the reference (``same_dispatch: false``), and a row of another build than the
    reference's says so, because that before and after is what a person compares two sweeps for.
    What every row shares is said once, in the block's ``note``; the block carries the two
    builds' bytes and the other sweep's ``t``, so no why names a sweep id, a time or a fill."""
    ref_build = _build(reference, ref_record)
    vs = []
    for row in rows:
        v = _vs_ref(row, reference, across_sweeps=True)
        whys = [v["why"]] if v["why"] else []
        build = _build(row, record)
        if build != ref_build:
            whys.insert(0, _other_build_words(build, ref_build))
        vs.append({"speedup": v["speedup"], "outputs": v["outputs"],
                   "same_board": v["same_board"], "same_dispatch": False,
                   "why": "; ".join(whys) or None})
    block = {**_reference_block(reference), "sweep_id": ref_sweep_id,
             "t": record_time(ref_record.get("t")),
             "patch_id": ref_build[1], "cubin_sha256": ref_build[0],
             **{k: ref_record.get(k) for k in ("version_id", "plan", "gpu_type")},
             "note": OTHER_SWEEP_NOTE}
    return block, vs


def record_judgeable(rows) -> Tuple[bool, Optional[str]]:
    """Whether a stored sweep's rows can be judged against a reference row (sweep_get's
    ``reference``), and why not: every row that ran must keep its basis."""
    if not isinstance(rows, list) or not rows:
        return False, "the record keeps no rows"
    ran = [row for row in rows if isinstance(row, dict) and _ran(row)]
    if not ran:
        return False, "no row of it ran cleanly"
    if any(not isinstance(row.get(BASIS), dict) for row in ran):
        return False, ("the record keeps no board, inputs or digests for its rows (a sweep "
                       "stored before rows kept them)")
    return True, None


#: the record-only keys a reply leaves out: the basis, and its name before review round 1
_RECORD_ONLY = (BASIS, "ref_basis")


def public_row(row: dict) -> dict:
    """A row as a reply shows it: the record-only basis left out."""
    return {k: v for k, v in row.items() if k not in _RECORD_ONLY} \
        if any(k in row for k in _RECORD_ONLY) else row
