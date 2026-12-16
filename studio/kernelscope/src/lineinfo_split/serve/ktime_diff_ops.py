"""POST /api/ktime_diff: a stored ktime capture against an earlier one (the Warp
Timeline's "vs previous"). Side A is ``run_a`` (or ``run_id``), else the newest run of
``name``; side B is ``run_b`` (or ``ref_run_id``), else the newest earlier capture whose
``COMPARABLE_FACTS`` all agree; a missing fact is "can't tell" and never auto-picked.
``normalize`` adds each point's figure in µs at each side's own SM clock ("clock") or as a
share of its own run's kernel cycles ("total"). Hermetic.
"""
from __future__ import annotations

import re
import time
from typing import Optional, Tuple

from .. import ktime_digest as digest
from .. import ktime_lens
from ..ktime_activity import clock_ghz
from ..stamps import stamp_epoch
import json

from .ktime_docs import _load_doc
from .run_gpu import with_capture_gpu
from .ktime_get_ops import LATEST, RUNS_HINT, ktime_rows, resolve_run, run_filters
from .math_ab import lead_with_math_warning, version_nvcc_flags
from .run import req400, load_runs
from .validate import (_OpConfig, _ms, checked, raise_bad_request, raise_refusal, refuse,
                       returns_refusals, same_value, unknown_keys)

__all__ = ["_op_ktime_diff", "KTIME_DIFF_KEYS", "COMPARABLE_FACTS", "SCHEMA", "NORMALIZE",
           "facts_of", "schedule_kernel", "schedule_lead", "schedule_refusal", "comparable",
           "diff_docs", "normalized"]

SCHEMA = "kernelscope/ktime_diff@1"
KTIME_DIFF_KEYS = frozenset({"name", "function", "run_id", "ref_run_id", "run_a", "run_b",
                             "vs", "normalize"})
# each side's two spellings: the first is the page's and the older one
SIDE_KEYS = {"A": ("run_id", "run_a"), "B": ("ref_run_id", "run_b")}
NORMALIZE = ("none", "clock", "total")
# what makes two captures measure the same thing; "schedule" is the kernel the run timed
# (schedule_kernel), so a run on a changed or unverified build pairs only with one built the
# same way, never with your kernel's
COMPARABLE_FACTS = ("function", "grid", "block", "shmem", "gpu_type", "device_name", "gpu_state",
                    "capture_mode", "inputs_key", "quick", "loops", "latency",
                    "timebase", "l2_start", "register_mode", "max_registers", "schedule")
# the documents' measured SM clocks, a fact of the A/B pair (the rows do not record it): two
# clocks further apart than this share differ, so their cycles are not one time
CLOCK_FACT = "clock_ghz"
CLOCK_TOLERANCE = 0.02
# a fact a row lacks, or records as a null meaning "not known", is "can't tell"
MISSING = "<not recorded>"
NULL_IS_A_VALUE = ("l2_start", "max_registers")    # null: no L2 prep / no cap
# earlier captures listed for a picker
PREVIOUS_LISTED = 8


def facts_of(row: dict) -> dict:
    """The row's capture facts, missing where unrecorded (a recorded null can be a value)."""
    launch = row.get("launch") if isinstance(row.get("launch"), dict) else {}
    out = {"function": row.get("symbol") or row.get("function"),
           "grid": launch.get("grid"), "block": launch.get("block"),
           "shmem": launch.get("shmem", MISSING)}
    for k in COMPARABLE_FACTS[4:]:
        out[k] = row.get(k, MISSING)
    out["schedule"] = schedule_kernel(row)
    gpu = row.get("gpu") if isinstance(row.get("gpu"), dict) else {}
    name = gpu.get("device_name")
    out["device_name"] = name.strip().casefold() if isinstance(name, str) and name.strip() else MISSING
    if out["gpu_state"] is MISSING:
        # captures from before gpu_state ran with nothing applied: "off"
        out["gpu_state"] = {"mode": "off"}
    return {k: (MISSING if v is None and k not in NULL_IS_A_VALUE else v)
            for k, v in out.items()}


def schedule_kernel(row: dict):
    """The kernel a run timed (ktime_lens.schedule_kernel), MISSING when not known."""
    kernel = ktime_lens.schedule_kernel(row)
    return MISSING if kernel is None else kernel


def _kernel_words(kernel) -> str:
    if kernel == "yours":
        return "your kernel"
    used = kernel[0]
    return (f"an unverified build (schedule {used})" if used == "force"
            else f"a changed kernel (schedule {used})")


def schedule_refusal(a_row: dict, b_row: dict) -> Optional[str]:
    """The words of a pair ktime_diff does not compare because its two runs timed two kernels
    (their ``schedule`` facts differ), which the page shows in place of the deltas; None when the
    two timed one kernel, or when either is not known."""
    a, b = schedule_kernel(a_row), schedule_kernel(b_row)
    if a is MISSING or b is MISSING or a == b:
        return None
    if a != "yours" and b != "yours" and a[0] == b[0]:
        kinds = "unverified builds" if a[0] == "force" else "changed kernels"
        what = (f"A and B were measured on two {kinds} (schedule {a[0]}) whose changed rows or "
                f"forced pairs differ")
    else:
        what = f"A was measured on {_kernel_words(a)} and B on {_kernel_words(b)}"
    return f"{what}, so their cycles are of two different kernels: not compared."


def schedule_lead(a_row: dict, b_row: Optional[dict] = None) -> dict:
    """The reply's leading ``schedule_label``: each side's label, named by side and run, when
    its kernel changed or its build is unverified; {} when neither side has one."""
    named = [f"side {side} ({row.get('id')}): {row['schedule_label']}"
             for side, row in (("A", a_row), ("B", b_row))
             if isinstance(row, dict) and row.get("schedule_label")]
    return {"schedule_label": " ".join(named)} if named else {}


def comparable(a: dict, b: dict) -> Tuple[Optional[bool], list, list]:
    """``(verdict, differs, unknown)``: True all known and equal, False one differs, None one missing."""
    fa, fb = facts_of(a), facts_of(b)
    differs = [k for k in COMPARABLE_FACTS
               if fa[k] is not MISSING and fb[k] is not MISSING and fa[k] != fb[k]]
    unknown = [k for k in COMPARABLE_FACTS if fa[k] is MISSING or fb[k] is MISSING]
    if differs:
        return False, differs, unknown
    return (None if unknown else True), differs, unknown


def _side(row: dict) -> dict:
    vid = row.get("measured_version_id")
    return {"run_id": row.get("id"), "created_at": row.get("created_at"),
            "function": row.get("function"), "patch_id": row.get("patch_id"),
            "stack_version": row.get("stack_version"),
            "version_id": row.get("version_id"), "measured_version_id": vid,
            "cubin_sha256": row.get("cubin_sha256"),
            # exact only with the run's recorded version; else probable by build id and stack
            "match": _match(row),
            **({"seeded": _seeded(row)} if row.get("seeded") else {}),
            # a saved state's measure-only capture keeps its tag
            **({"measured_from": row["measured_from"]}
               if row.get("measured_from") else {}),
            "gpu_type": row.get("gpu_type"), "gpu": row.get("gpu"),
            "capture_mode": row.get("capture_mode"),
            # a side measured on a changed kernel or an unverified build says so
            **({"schedule": row.get("schedule"), "schedule_label": row["schedule_label"]}
               if row.get("schedule_label") else {}),
            "headline": row.get("headline")}


def _seeded(row: dict) -> dict:
    sd = row.get("seeded") if isinstance(row.get("seeded"), dict) else {}
    return {"build_match": sd.get("build_match"), "recorded_at": sd.get("recorded_at")}


def _match(row: dict) -> str:
    """exact, unknown (another build's recording) or probable (§2.6)."""
    if row.get("measured_version_id"):
        return "exact"
    if row.get("seeded") and _seeded(row)["build_match"] is not True:
        return "unknown"
    return "probable" if row.get("version_id") else "unknown"


_OPCODE = re.compile(r"^(?:@!?U?P[T0-9]+\s+)?([A-Z0-9_]+)")


def _opcode(text) -> str:
    m = _OPCODE.match(text.strip()) if isinstance(text, str) else None
    return m.group(1) if m else ""


def _cycles(r: dict) -> Tuple[Optional[float], Optional[str]]:
    if r.get("med") is not None:
        return r["med"], "wait"
    span = r.get("span") or {}
    if span.get("med") is not None:
        return span["med"], "span"
    return None, None


def _span_id(point: dict, by_pc: bool) -> str:
    """A span point's extent beyond its first pc: by name across builds, whole within one."""
    if not point or not (point.get("bracket") or point.get("sass_block") or point.get("span")):
        return ""
    if by_pc:
        return json.dumps([point.get("bracket"), point.get("sass_block"), point.get("span")],
                          sort_keys=True, default=str)
    # across builds a span is its name: addresses and rows move
    blk = point.get("sass_block") if isinstance(point.get("sass_block"), dict) else {}
    br = point.get("bracket") if isinstance(point.get("bracket"), dict) else {}
    name = {k: v for k, v in br.items() if "pc" not in k and "row" not in k}
    return json.dumps([name, blk.get("label")], sort_keys=True, default=str)


def _pc_int(r) -> int:
    pc = str(r.get("pc") or "")
    try:
        return int(pc, 16) if pc.startswith("0x") else 0
    except ValueError:
        return 0


def _keyed(table: list, points: dict, by_pc: bool) -> dict:
    """Each point's pairing key: kind and pc within one listing, else kind, opcode and order."""
    out, seen = {}, {}
    for r in sorted(table, key=lambda r: (_pc_int(r), r.get("id") or 0)):
        span = _span_id(points.get(r.get("id")) or {}, by_pc)
        if by_pc:
            k = (r.get("kind"), r.get("pc"), span)
        else:
            base = (r.get("kind"), _opcode(r.get("text")), span)
            seen[base] = seen.get(base, 0) + 1
            k = base + (seen[base],)
        out.setdefault(k, r)
    return out


def _pct(a, b) -> Optional[float]:
    return round(100.0 * (a - b) / b, 1) if a is not None and b else None


def diff_docs(a_doc: dict, b_doc: dict) -> dict:
    """Point-by-point delta of capture A against B (A − B). Pure."""
    ia, ib = a_doc.get("sass_identity"), b_doc.get("sass_identity")
    by_pc = bool(ia) and ia == ib
    def pts(doc):
        return {p.get("id"): p for p in (doc.get("points") or []) if isinstance(p, dict)}
    ka = _keyed(digest.point_table(a_doc), pts(a_doc), by_pc)
    kb = _keyed(digest.point_table(b_doc), pts(b_doc), by_pc)
    points, only_a, only_b = [], [], []
    for k, ra in ka.items():
        rb = kb.get(k)
        if rb is None:
            only_a.append({"id": ra.get("id"), "kind": ra.get("kind"),
                           "pc": ra.get("pc"), "text": ra.get("text")})
            continue
        a, metric = _cycles(ra)
        b, metric_b = _cycles(rb)
        if a is None and b is None:
            continue                    # entry, exit: no cycles on either side
        # the side that names the producer's line also names its file
        named = ra if ra.get("producer_line") else rb
        points.append({
            "kind": ra.get("kind"), "metric": metric or metric_b,
            "a": {"id": ra.get("id"), "pc": ra.get("pc"), "row": ra.get("row"),
                  "text": ra.get("text"), "cycles": a, "share": ra.get("share")},
            "b": {"id": rb.get("id"), "pc": rb.get("pc"), "row": rb.get("row"),
                  "text": rb.get("text"), "cycles": b, "share": rb.get("share")},
            "producer_line": ra.get("producer_line") or rb.get("producer_line"),
            **{k: named[k] for k in ("producer_file", "producer_inlined_from")
               if named.get(k) is not None},
            "delta": (a - b) if a is not None and b is not None else None,
            "pct": _pct(a, b)})
    for k, rb in kb.items():
        if k not in ka:
            only_b.append({"id": rb.get("id"), "kind": rb.get("kind"),
                           "pc": rb.get("pc"), "text": rb.get("text")})
    points.sort(key=lambda p: (p["delta"] is None, -abs(p["delta"] or 0)))

    def total(doc):
        tc = (doc.get("summary") or {}).get("total_cycles")
        return tc.get("med") if isinstance(tc, dict) else None
    ta, tb = total(a_doc), total(b_doc)
    kernel = {"a": ta, "b": tb, "delta": (ta - tb) if ta is not None and tb is not None
              else None, "pct": _pct(ta, tb)}
    head = []
    if kernel["delta"] is not None:
        head.append(f"kernel cycles {tb:,.0f} → {ta:,.0f} ({kernel['pct']:+.1f}%)")
    moved = next((p for p in points if p["delta"]), None)
    if moved:
        head.append(f"biggest move: {moved['kind']} {_opcode(moved['a']['text'])} "
                    f"{moved['a']['pc']} {moved['delta']:+,.0f} cy")
    return {"paired_by": "pc" if by_pc else "kind+opcode+order",
            "kernel_cycles": kernel, "points": points,
            "only_a": only_a, "only_b": only_b,
            "headline": " · ".join(head) or "no point has cycles on both sides"}


# normalize's figure per side: its key beside "cycles" and its decimals
_NORMALIZED = {"clock": ("us", 3), "total": ("of_kernel", 4)}


def normalized(diff: dict, how: str, scale_a: float, scale_b: float) -> dict:
    """``diff`` (diff_docs) with each side's figure divided by its own scale, beside its cycles:
    µs for ``how`` "clock" (the scale is the side's clock in cycles per µs) or the share of the
    kernel for "total" (the side's kernel cycles). Points are ordered by the normalized delta,
    and "clock" adds the kernel's µs as ``kernel_us``."""
    key, places = _NORMALIZED[how]

    def scaled(cycles, scale):
        return None if cycles is None else round(cycles / scale, places)
    for p in diff["points"]:
        a, b = scaled(p["a"]["cycles"], scale_a), scaled(p["b"]["cycles"], scale_b)
        p["a"][key], p["b"][key] = a, b
        p["delta_" + key] = None if a is None or b is None else round(a - b, places)
    diff["points"].sort(key=lambda p: (p["delta_" + key] is None, -abs(p["delta_" + key] or 0)))
    if how == "clock":
        k = diff["kernel_cycles"]
        ka, kb = scaled(k["a"], scale_a), scaled(k["b"], scale_b)
        us = {"a": ka, "b": kb, "delta": None if ka is None or kb is None else round(ka - kb, 3),
              "pct": _pct(ka, kb)}
        diff["kernel_us"] = us
        if us["delta"] is not None and us["pct"] is not None:
            diff["headline"] += f" · kernel {kb:,.3f} → {ka:,.3f} us ({us['pct']:+.1f}%)"
    return diff


def clocks_differ(ghz_a, ghz_b) -> bool:
    """Two measured SM clocks further apart than CLOCK_TOLERANCE of the lower one."""
    return (ghz_a is not None and ghz_b is not None
            and abs(ghz_a - ghz_b) > CLOCK_TOLERANCE * min(ghz_a, ghz_b))


def _doc_of(cfg, row: dict, docs: dict) -> dict:
    """``row``'s stored ktime document, read once per op."""
    if row["id"] not in docs:
        docs[row["id"]] = _load_doc(cfg, row)
    return docs[row["id"]]


def _same_clock(cfg, a_row: dict, by_rows, docs: dict) -> Optional[dict]:
    """Side B when the caller names none: the newest earlier capture comparable by its row's
    facts whose measured SM clock is also within CLOCK_TOLERANCE of side A's, so the pick
    is comparable by every fact the reply checks. The clock sits in the documents, so it
    reads at most PREVIOUS_LISTED of them; with none at A's clock, the newest comparable by
    its row (the reply then names the clocks in ``differs``)."""
    first = next(by_rows, None)
    try:
        ga = clock_ghz(_doc_of(cfg, a_row, docs))
    except (OSError, ValueError):
        return first  # the reply refuses the unreadable side A by name
    candidates = ([first] if first is not None else []) + [
        r for _k, r in zip(range(PREVIOUS_LISTED - 1), by_rows)]
    for row in candidates:
        try:
            if not clocks_differ(ga, clock_ghz(_doc_of(cfg, row, docs))):
                return row
        except (OSError, ValueError):
            continue
    return first


def _side_run(body: dict, side: str) -> Tuple[str, Optional[str]]:
    """``(key, value)`` naming side ``side``'s run: either spelling, which must agree when both
    are given."""
    old, new = SIDE_KEYS[side]
    if old in body and new in body and not same_value(body[old], body[new]):
        raise_bad_request(f"'{new}' and '{old}' both name side {side} and differ "
                          f"({body[new]!r} vs {body[old]!r}): send one of them")
    key = new if new in body else old
    return key, body.get(key)


#: normalize's figure of a side: (refusal code, what it is, where the document keeps it)
_SCALE_OF = {"clock": ("no_clock", "a measured SM clock", "summary.clock_ghz"),
             "total": ("no_kernel_cycles", "its kernel cycles", "summary.total_cycles")}


def _scales(how: str, diff: dict, ghz: dict, rows: dict) -> Tuple[float, float]:
    """Each side's scale for ``normalized``; a side without its figure refuses by name."""
    code, what, where = _SCALE_OF[how]
    scales = []
    for side in ("A", "B"):
        if how == "clock":
            scale = None if ghz[side] is None else ghz[side] * 1000.0     # cycles per µs
        else:
            scale = diff["kernel_cycles"][side.lower()]
        if not scale:
            raise_refusal(refuse(400, "ktime-diff", code,
                                 f"normalize \"{how}\" needs {what} on each side, and side "
                                 f"{side} ({rows[side].get('id')}) records none ({where})",
                                 hint="normalize \"none\" compares the cycles as they are"))
        scales.append(scale)
    return scales[0], scales[1]


def earlier_rows(rows: list, a_row: dict) -> list:
    """Rows captured before ``a_row``, newest first by recorded time; untimed rows are never earlier."""
    t = stamp_epoch(a_row.get("created_at"))
    if t is None:
        ids = [r.get("id") for r in rows]
        return rows[ids.index(a_row.get("id")) + 1:] if a_row.get("id") in ids else []
    # by the moment each stamp names: a UTC row and an older zone-less one compare as times
    out = [(rt, r) for r in rows if r.get("id") != a_row.get("id")
           and (rt := stamp_epoch(r.get("created_at"))) is not None and rt < t]
    return [r for _rt, r in sorted(out, key=lambda p: p[0], reverse=True)]


def _verdict(a_row: dict, row: dict) -> dict:
    ok, differs, unknown = comparable(a_row, row)
    fa, fb = facts_of(a_row), facts_of(row)
    return {**_side(row), "comparable": ok,
            "differs": [{"fact": k, "a": fa[k], "b": fb[k]} for k in differs],
            "unknown": unknown}


@returns_refusals
def _op_ktime_diff(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A stored ktime capture vs an earlier one (run_b, else the previous comparable capture of the same kernel): kernel cycles and every point's cycles on both sides with the delta, normalized on request (kernelscope/ktime_diff@1). Hermetic."""
    err = unknown_keys(body, KTIME_DIFF_KEYS, "ktime_diff")
    if err is not None:
        return err
    t_op = time.monotonic()
    a_key = _side_run(body, "A")[0]
    b_key, ref_run_id = _side_run(body, "B")
    # side A is found as every ktime read finds its run: by name, function and its run_id forms
    a_filters = run_filters(body, a_key)
    # side B may be another artifact's run; "latest" is the newest other capture of side A's
    # own kernel (its artifact and function), comparable or not
    b_filters = None if ref_run_id in (None, LATEST) else run_filters({b_key: ref_run_id}, b_key)
    vs = body.get("vs", "previous")
    if vs != "previous":
        return req400("'vs' must be \"previous\" (the default), or name "
                      f"the other side with '{b_key}'")
    how = body.get("normalize", "none")
    if how not in NORMALIZE:
        return req400(f"'normalize' must be one of {list(NORMALIZE)}: \"none\" compares cycles, "
                      "\"clock\" each side's us at its own SM clock, \"total\" each point's "
                      "share of its own run's kernel cycles")
    runs = load_runs(cfg, a_filters.name)
    if ref_run_id and ref_run_id.startswith("rn_") \
            and not any(row.get('id') == ref_run_id for row in runs):
        from lineinfo_split.items import run_items
        reference = run_items.row(cfg.data_dir, ref_run_id)
        if reference is not None:
            runs.append(reference)
    a_row = checked(*resolve_run(cfg, a_filters, runs))
    a_row = with_capture_gpu(cfg, a_row)
    same = ktime_rows(cfg, a_row.get("artifact"), a_row.get("function"), None, runs)
    earlier = earlier_rows(same, a_row)
    hydrated = {}
    docs: dict = {}  # run id -> its stored document, read once (_same_clock reads some first)

    def identity(row):
        rid = row["id"]
        if rid not in hydrated:
            hydrated[rid] = with_capture_gpu(cfg, row)
        return hydrated[rid]

    previous = [_verdict(a_row, identity(r)) for r in earlier[:PREVIOUS_LISTED]]
    reply = {"schema": SCHEMA, "a": _side(a_row), "previous": previous}
    if b_filters is not None:
        b_row = with_capture_gpu(cfg, checked(*resolve_run(cfg, b_filters, runs)))
        if b_row["id"] == a_row["id"]:
            return req400(f"'{b_key}' is the same capture as side A")
        selected_by = "explicit_ref_run_id"
    elif ref_run_id == LATEST:
        newest = next((r for r in same if r.get("id") != a_row.get("id")), None)
        if newest is None:
            return refuse(404, "ktime-diff", "unknown_run",
                          f"{b_key} \"latest\" is the newest other capture of side A's kernel "
                          f"({a_row.get('artifact')} {a_row.get('function')}), and there is "
                          "none", hint=RUNS_HINT)
        b_row = identity(newest)
        selected_by = "explicit_ref_run_id"
    else:
        by_rows = (identity(r) for r in earlier if comparable(a_row, identity(r))[0] is True)
        b_row = _same_clock(cfg, a_row, by_rows, docs)
        selected_by = "previous_comparable"
        if b_row is None:
            why = ("no earlier ktime of this kernel" if not earlier else
                   f"none of the {len(earlier)} earlier ktime capture(s) of this "
                   "kernel matches its launch, GPU, inputs and capture settings"
                   # and the kernel it timed
                   + (", and the changed kernel or unverified build it was measured on"
                      if a_row.get("schedule_label") else ""))
            return 200, {**schedule_lead(a_row), **reply, "ok": False, "stage": "ktime-diff",
                         "code": "no_previous_comparable", "error": why,
                         "elapsed_ms": _ms(t_op)}
    ok, differs, unknown = comparable(a_row, b_row)
    try:
        a_doc, b_doc = _doc_of(cfg, a_row, docs), _doc_of(cfg, b_row, docs)
    except (OSError, ValueError) as e:
        return 200, {**schedule_lead(a_row, b_row), **reply, "ok": False, "stage": "ktime-diff",
                     "code": "capture_unreadable",
                     "error": f"a stored ktime document is unreadable: {e}",
                     "hint": "the capture's file is gone (evicted or deleted): its "
                             "row's headline still stands"}
    fa, fb = facts_of(a_row), facts_of(b_row)
    differs = [{"fact": k, "a": fa[k], "b": fb[k]} for k in differs]
    ghz = {"A": clock_ghz(a_doc), "B": clock_ghz(b_doc)}
    if clocks_differ(ghz["A"], ghz["B"]):
        differs.append({"fact": CLOCK_FACT, "a": ghz["A"], "b": ghz["B"]})
        ok = False
    diff = diff_docs(a_doc, b_doc)
    if how != "none":
        diff = normalized(diff, how, *_scales(how, diff, ghz, {"A": a_row, "B": b_row}))
    refusal = schedule_refusal(a_row, b_row)
    led = lead_with_math_warning({**reply, "ok": True, "stage": "ktime-diff",
                 "a": {**reply["a"], CLOCK_FACT: ghz["A"]},
                 "b": {**_side(b_row), CLOCK_FACT: ghz["B"]}, "selected_by": selected_by,
                 "comparable": ok,
                 # two kernels' cycles: the page shows these words, not the deltas
                 **({"schedule_refusal": refusal} if refusal else {}),
                 "differs": differs, "unknown": unknown,
                 **({"normalize": how} if how != "none" else {}), **diff,
                 "elapsed_ms": _ms(t_op)},
        *(version_nvcc_flags(cfg.data_dir, r.get("measured_version_id") or r.get("version_id"))
          for r in (a_row, b_row)))
    # a side measured on a changed kernel or an unverified build leads the whole reply
    return 200, {**schedule_lead(a_row, b_row), **led}
