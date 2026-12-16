"""Plan sweeps: one shared build dispatched across a plan's declared points.
Refused points stay in the denominator."""
from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import stat
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from .validate import (_OpConfig, _artifact_subdir, _ms,
                       _req_name, refuse, unknown_keys)
from rsi_core import mcp as _mcp
from rsi_core.io import atomic_write_bytes

from .. import saved_endpoint, stages
from ..kbox_shapes import sum_batch_timing
from . import sweep_reference, sweep_sass
from .run.records import version_of_build

__all__ = ["SWEEP_KEYS", "SWEEP_GET_KEYS", "SWEEP_LIST_KEYS", "_op_sweep", "_op_sweep_get",
           "_op_sweep_list"]

SWEEP_KEYS = frozenset({
    "name", "function", "functions", "reference", "patch_id", "plan", "points", "compare",
    "ref", "bench", "gpu_type", "timeout", "limit", "sol", "placement_wait_s",
    # every swept point's determinism check (run's repeat); the reference side never repeats
    "repeat"})
SWEEP_GET_KEYS = frozenset({"name", "sweep_id", "offset", "limit", "reference"})
SWEEP_LIST_KEYS = frozenset({"name", "function", "limit", "before"})
ROWS_DEFAULT = 16
ROWS_MAX = 64
LIST_DEFAULT = 20
LIST_MAX = 50
#: the sweeps kept per artifact (all its kernels together): in a folder the cap manages, a sweep's
#: write removes the oldest past this, and a folder past it from before the cap keeps every record
#: (PERSON_DATA.md)
SWEEPS_KEPT = 200
#: marks a sweeps folder the cap manages: made by the first write that finds 200 or fewer records,
#: and only a regular file holding exactly CAP_MARK_LINE's text marks it
CAP_MARKER = ".cap200"
CAP_MARK_LINE = re.compile(rb"cap200 v1 marked_at_count=[0-9]{1,9}\n")
#: how long a sweep waits for its sweeps folder's lock before it answers with its rows unsaved
STORE_LOCK_WAIT_S = 5.0
#: the stored records one filtered sweep_list parses at most: max(this, limit x 3)
LIST_SCAN_MIN = 50
#: a stored record past this many bytes is not read (a 256-point record is well under 1 MiB)
RECORD_READ_MAX = 8 << 20
SWEEP_MIXED_BUILDS = "sweep_mixed_builds"
SWEEP_NOT_FOUND = "sweep_not_found"
SWEEPS_UNREADABLE = "sweeps_unreadable"
SWEEP_GRAMMAR_HINT = ('help {topic: "plans"} has the plan grammar and a whole '
                      'example; plan {name, function, source} saves it')
SWEEP_EXAMPLE = ('[shapes.small]\nn = 1024\n\n[shapes.big]\nn = 65536\n\n'
                 '[sweep]\nproduct = { n = [3000, 70000] }   # one point per value')
# @2 adds version_id. Every reader takes @1 too, whose version_id reads as null.
SCHEMA = "lineinfo-split/sweep@2"
_SWEEP_ID_RE = re.compile(r"sw_[0-9a-f]{16}")
_SWEEP_FILE_RE = re.compile(r"sw_[0-9a-f]{16}\.json")


def _req(msg: str, code: str = "bad_request", **extra):
    return refuse(400, "request", code, msg, **extra)


# A public serve's only door is its page, and every sweep there shares one KernelBox with everyone on
# it, so a sweep there goes out as one dispatch of at most 17 items, or of the KernelBox's own item cap
# when that is lower. Each side of a point is an item (two with a compare), and a timed dispatch carries
# one more, the timing dither's reference (bench_dither), so that is 16 points, or 8 with a compare:
# about 4 s of the shared GPU, where the 64 items a dispatch can hold were about 16 s.
# Two small things may still reach the GPU beside that one dispatch: the first
# export of a plan with an sm_side fill measures the chip's map once (one probe), and a dispatch that
# lands on a GPU model the dither's memo does not name measures its reference alone. A private serve
# keeps the plan's max_points.
SWEEP_PUBLIC_CAP = "sweep_public_cap"
PUBLIC_DISPATCH_ITEMS = 17


def public_cap_refusal(points: int, items_per_point: int, dispatches: int = 1):
    """On a public serve (KSCOPE_PUBLIC=1), the refusal of a sweep over its one-dispatch cap, else None.
    ``items_per_point`` is what each point sends, as _chunks groups them. Asked with the point count
    before any point is exported, and with the dispatch count before the first dispatch, since a large
    request or readback can split even a short sweep."""
    from .server import public_switch
    if not public_switch():
        return None
    from .. import mcp_exec
    items = min(PUBLIC_DISPATCH_ITEMS, mcp_exec.dispatch_item_cap())
    with_compare = " with a compare" if items_per_point > 1 else ""
    most = (items - 1) // items_per_point
    hint = "switch some points off in the Sweep tab and run the rest as a second sweep"
    if most < 1:
        return refuse(400, "request", SWEEP_PUBLIC_CAP,
                      f"the Included GPU takes {items} item{'s' if items != 1 else ''} a call, too few for "
                      f"one timed point{with_compare} and its timing reference: nothing was run",
                      detail={"points": points, "most": 0})
    if points > most:
        return refuse(400, "request", SWEEP_PUBLIC_CAP,
                      f"a sweep on this server runs at most {most} point{'s' if most != 1 else ''}"
                      f"{with_compare}, and this one has {points}: nothing was run", hint=hint,
                      detail={"points": points, "most": most})
    if dispatches > 1:
        return refuse(400, "request", SWEEP_PUBLIC_CAP,
                      f"these {points} points{with_compare} need {dispatches} GPU dispatches, because "
                      "their inputs or outputs are too large for one, and a sweep on this server runs as "
                      "one: the points were not run", hint=hint,
                      detail={"points": points, "dispatches": dispatches})
    return None


def _item_sha(item: dict, got: dict) -> Optional[str]:
    refs = got.get("cubin_refs")
    if isinstance(refs, list) and refs and isinstance(refs[0], dict) \
            and refs[0].get("sha256"):
        return str(refs[0]["sha256"])
    cubins = item.get("cubins") or []
    if cubins and isinstance(cubins[0], str):
        try:
            return hashlib.sha256(base64.b64decode(cubins[0])).hexdigest()
        except (ValueError, TypeError):
            return None
    if cubins and isinstance(cubins[0], dict) and cubins[0].get("sha256"):
        return str(cubins[0]["sha256"])
    return None


# a row's reason stays whole up to here: acceptance.py's longest, a window that cannot vouch for the
# whole buffer, names its cause and its fix past 400 characters, and a cut there hid both
WHY_MAX = 640


def _why(code, text) -> str:
    words = " ".join(str(text or "").split())
    line = f"{code}: {words}" if code else words
    line = line or "no reason given"
    return line if len(line) <= WHY_MAX else line[:WHY_MAX - 1] + "…"


_STATE_OF_OUTCOME = {"pass": "pass", "identical": "pass", "fail": "fail",
                     "differ": "fail", "error": "error"}


#: what a sweep row keeps of a point's span (KernelBox's benchmark.span, bench.span): the
#: kernel's own time from its CTAs' stamps, its spread and timer, or why it was withheld
_SPAN_ROW_KEYS = ("median_us", "min_us", "max_us", "mean_us", "cv", "iters", "ctas",
                  "entry_spread_us", "tick_ns", "withheld")


def _span_row(span: dict) -> dict:
    """A row's ``span`` (or ``ref_span``): :data:`_SPAN_ROW_KEYS` of the block's span."""
    return {k: span[k] for k in _SPAN_ROW_KEYS if k in span}


def _read(rr, judge: dict) -> Tuple[str, Optional[float], dict]:
    from .run import judge_run_result
    jr = judge_run_result(rr, judge)
    o = jr.get("outcome") or {}
    state = _STATE_OF_OUTCOME.get(o.get("state"), "unverified")
    extra = {}
    if not jr.get("ok"):
        extra["error"] = str(jr.get("error") or "the item did not run")[:400]
        extra["why"] = _why(jr.get("code"), extra["error"])
        return "error", None, extra
    if state == "fail" and (jr.get("repeat") or {}).get("stable") is False:
        # run's determinism check: a later run's bytes moved
        extra["why"] = _why("not_deterministic", str(o.get("note") or "").replace(
            "not deterministic: ", "", 1))
    elif state == "fail":
        extra["why"] = _why("expected_fail", (o.get("note") or "")
                            + (f" worst: {o['worst'].get('name')}"
                               if isinstance(o.get("worst"), dict) else ""))
    elif state == "unverified":
        extra["why"] = _why("unverified", f"the run's outcome is "
                            f"{o.get('state')!r}"
                            + (f": {o['note']}" if o.get("note") else ""))
    tb = jr.get("timing") if isinstance(jr.get("timing"), dict) else {}
    t = tb.get("median_us") if isinstance(tb.get("median_us"), (int, float)) \
        else None
    if jr.get("timings_withheld"):
        # a failed post-timing check invalidates both the timing and the pass
        t = None
        if state == "pass":
            state = "unverified"
        extra["why"] = _why("timings_withheld", jr["timings_withheld"])
    if tb.get("discounted"):
        t = None
    raw_b = jr.get("benchmark") if isinstance(jr.get("benchmark"), dict) else {}
    raw_t = raw_b.get("median_us", raw_b.get("median_ms"))
    if raw_t is not None and not (
            isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool)
            and math.isfinite(raw_t) and raw_t > 0):
        extra["why"] = _why("invalid_timing", f"median {raw_t!r} is not a "
                            "positive finite time")
        return "error", None, extra
    if state == "unverified" and o.get("state") == "ran" \
            and not jr.get("timings_withheld"):
        # a clean run with no expected values: a compare pair may still judge it
        extra["_ran"] = True
    extra["gpu"] = ((jr.get("execution") or {}).get("gpu") or {})
    # whether the point's time resolves below the timer tick (bench_dither), so points timed
    # both ways never mix silently
    if raw_b.get("dithered") is True:
        extra["dithered"] = True
    elif isinstance(raw_b.get("on_the_tick"), str):
        extra["on_the_tick"] = raw_b["on_the_tick"]
    # the kernel's own time beside the event time, as run {bench} reports it (reported
    # 2026-11-24: a sweep's rows carried the event times only)
    if isinstance((raw_b.get("pre_steps") or {}).get("launches"), int):
        # how often the pre-phase ran before this point's launches (KernelBox counts them)
        extra["pre_launches"] = raw_b["pre_steps"]["launches"]
    if isinstance(raw_b.get("span"), dict):
        extra["span"] = _span_row(raw_b["span"])
        # bench_dither withholds the event time alone when its reference is missing (it says
        # so in on_the_tick), which also discounts the outcome; the span ran before the dither
        # and outside it, so it stays, unless the outputs failed too
        dither_only = (isinstance(raw_b.get("on_the_tick"), str) and "withheld" in raw_b
                       and not jr.get("timings_withheld") and state not in ("fail", "error"))
        if jr.get("timings_withheld") or (tb.get("discounted") and not dither_only):
            # the run's times were thrown away, the span's with them
            extra["span"] = {k: v for k, v in extra["span"].items() if k == "ctas"}
            block_why = raw_b.get("withheld") if isinstance(raw_b.get("withheld"), str) else None
            extra["span"]["withheld"] = str(jr.get("timings_withheld") or block_why
                                            or tb.get("discounted"))[:WHY_MAX]
        elif "median_us" not in extra["span"] and "withheld" not in extra["span"] \
                and isinstance(raw_b.get("withheld"), str):
            # KernelBox withheld the whole block and kept only the span's identity
            extra["span"]["withheld"] = raw_b["withheld"][:WHY_MAX]
    return state, t, extra


SWEEP_INLINE_ITEM_MAX = 256 * 1024


def _request_budget() -> int:
    """The bytes one dispatch's request may carry (mcp_exec.request_budget), in both modes."""
    from ..mcp_exec import request_budget
    return request_budget()


def _item_bytes(item: dict) -> int:
    return len(json.dumps(item, separators=(",", ":"), default=str))


def export_item(cfg: _OpConfig, req: dict, *, context) -> Tuple[int, dict, dict]:
    """``launch_request_ops.export_request`` for an item that joins a batch ->
    ``(code, reply, the request that made it)``. An item over
    SWEEP_INLINE_ITEM_MAX inline, or over KernelBox's per-item cap, is
    exported again with ``cubins: "ref"`` (staged once, named by sha256),
    because many inline cubins would fill the dispatch. A server that takes
    no staged cubin keeps an inline item that fits the per-item cap, and so
    does the private remote transport or a storeless KernelBox, which stage nothing
    (kbox_client.inline_only)."""
    from . import launch_request_ops
    code, got = launch_request_ops.export_request(cfg, req, context=context)
    from .. import kbox_client
    if kbox_client.inline_only():
        return code, got, req
    big = (isinstance(got, dict) and got.get("ok") and _item_bytes(
        got["submit"]["items"][0]) > SWEEP_INLINE_ITEM_MAX) or (
        isinstance(got, dict) and got.get("code") == "item_too_large")
    if big:
        rcode, rgot = launch_request_ops.export_request(
            cfg, dict(req, cubins="ref"), context=context)
        if got.get("ok") and isinstance(rgot, dict) \
                and rgot.get("code") == "cubin_ref_staging_off":
            # export_request already held the inline item to the per-item cap
            return code, got, req
        code, got, req = rcode, rgot, dict(req, cubins="ref")
    return code, got, req


#: The inline readback one sweep dispatch gathers from several points: a sweep holds every point's
#: result until it ends, and the serve's peak while it reads one reply is about 19 times the reply's
#: readback, so groups stay at 32 MiB (0.7 GiB) even where one run may bring back 64 MiB. A point
#: whose own runs need more still goes alone, up to the run budget.
SWEEP_GROUP_INLINE_BYTES = 32 << 20


def _chunks(items: List[dict], pairs: int):
    """Keep point pairs together within item/request/readback limits; oversized units refuse before
    dispatch. Units join a group only while its inline readback stays within SWEEP_GROUP_INLINE_BYTES."""
    from .. import mcp_exec
    budget = _request_budget()

    def limit(idx, reference=False):
        group = [items[i] for i in idx]
        why = mcp_exec.dispatch_limit_refusal(group)
        if why is None and reference and any(
                isinstance(it, dict) and isinstance(it.get("benchmark"), dict) for it in group):
            # a group grows only while it leaves room for the phase dither's reference item,
            # which bench_dither appends to a timed group; one filled to the item cap would go
            # out on the tick ("limits"). A unit alone still goes out, on the tick if it must.
            why = mcp_exec.dispatch_count_refusal(len(group) + 1)
        if why is None:
            nbytes = sum(_item_bytes(items[i]) for i in idx)
            if nbytes > budget:
                why = (f"the request would carry {nbytes} bytes, over the "
                       f"budget {budget} (KBOX_MCP_MAX_REQUEST_MIB)")
        return why

    def full(idx):
        return mcp_exec.dispatch_inline_bytes([items[i] for i in idx]) > SWEEP_GROUP_INLINE_BYTES
    units = [list(range(i, min(i + pairs, len(items))))
             for i in range(0, len(items), pairs)]
    out: List[List[int]] = []
    too_big = []
    cur: List[int] = []
    for u in units:
        why = limit(u)
        if why is not None:
            too_big.append((u, why))
            continue
        trial = cur + u
        if cur and (full(trial) or limit(trial, reference=True) is not None):
            out.append(cur)
            cur = list(u)
        else:
            cur = trial
    if cur:
        out.append(cur)
    return out, too_big


def _got_first(entry):
    """A whole-buffer compare entry (``_run_returns._judge``) judged the other way round, with
    the got and want of its first and worst elements swapped back. Its max_rel divides by the
    candidate, q = max d/|cur|, so it becomes the bound d/|ref| <= q/(1-q) (d <= q|cur| <=
    q(|ref| + d)), infinite from q = 1/2 on (where q's own rounding could make q/(1-q) read low, and
    a relative error of 1 or more is a fail anyway): never less than the run's own, which a pinned
    max_rel may decide on alone. Where that maximum sits is then unknown."""
    if not isinstance(entry, dict) or "error" in entry:
        return entry

    def swap(es):
        return [dict(e, got=e.get("want"), want=e.get("got")) if isinstance(e, dict) else e
                for e in es] if isinstance(es, list) else es
    # Equal values have zero relative error even when the worker omitted the maximum.
    q = entry.get("max_rel", 0.0 if entry.get("n_diff") == 0 else None)
    ok = isinstance(q, (int, float)) and not isinstance(q, bool) and 0 <= q < 0.5
    # zero_ref_diffs counted where the candidate is 0, each a true relative error of 1, so the
    # bound is infinite; where the true reference is 0 the window's own count stands
    zero_cur = entry.get("zero_ref_diffs")
    ok = ok and not zero_cur
    out = dict(entry, max_rel=q / (1 - q) if ok else float("inf"))
    out.pop("zero_ref_diffs", None)
    # Older workers omit optional lists. An explicit null is a malformed list.
    for key in ("first", "worst"):
        if key in entry:
            out[key] = swap(entry[key])
    out.pop("max_rel_index", None)
    return out


def _sweep_dir(cfg: _OpConfig, name: str):
    return _artifact_subdir(cfg.workdir, name, "sweeps")


def _other_function(cfg: _OpConfig, name: str, function: str, kernels) -> bool:
    """Whether a swept kernel is not the function ``function`` that name's reference pin names: neither that symbol
    nor a name the pinned version's entries resolve to it as a launch resolves one (entries.resolve_symbol: a whole
    spelling such as ``k<float>``, a qualified or bare name)."""
    from ..entries import entry_catalog, resolve_symbol
    from ..versions import alias_descriptor, resource_path
    catalog = None
    for k in kernels:
        if k == function:
            continue
        if catalog is None:
            try:
                path = resource_path(cfg.data_dir, alias_descriptor(cfg.data_dir, f"ref:{name}"), "cubin")
                with open(path, "rb") as f:
                    catalog = entry_catalog(f.read())
            except (OSError, TypeError, ValueError):     # no pinned cubin to read: no name can be shown to match
                catalog = []
        entry, _why = resolve_symbol(catalog, k)
        if not entry or entry.get("symbol") != function:
            return True
    return False


def _ref_version(cfg: _OpConfig, name: str, ref, kernels=()) -> Tuple[Optional[dict],
                                                                       Optional[tuple]]:
    if ref is None:
        return {"patch_id": 0}, None
    if not isinstance(ref, str) or not ref:
        return None, _req("'ref' must be \"ref\" (the pinned reference), \"stated\" "
                          "(the source's stated reference), a saved state's version id "
                          "v_..., or absent (the original build)")
    if ref == "stated":
        from .ref_blocks_build import ensure_stated_twin, stated_version_id
        rec, err = ensure_stated_twin(cfg, name)
        if err is not None:
            return None, err
        return {"version_id": stated_version_id(cfg, rec)}, None
    if ref.startswith("patch:"):
        # a patch alias names a saved instance, which the export takes by its id (as a pinned patch is)
        from ..versions import alias_descriptor, instance_of
        from .ref_ops import patch_gate
        gate = patch_gate(cfg, ref, action="sweep against")
        if gate is not None:
            return None, gate
        desc = alias_descriptor(cfg.data_dir, ref)
        if not isinstance(desc, dict):
            return None, refuse(404, "resolve", "unknown_version", f"unknown reference version {ref!r}")
        return {"version_id": instance_of(desc) or desc.get("id")}, None
    vid = ref
    if ref == "ref":
        from ..versions import ref_pin
        # the pin exactly as name's heads store it (an instance id names another kernel's build)
        vid, _rc, function = ref_pin(cfg.data_dir, name)
        if not vid:
            return None, refuse(409, "request", "no_reference",
                                f"no reference pinned for {name!r}",
                                hint=f"ref_set {{name: {json.dumps(name)}, "
                                     "version: \"current\"} pins one")
        # a sweep times the swept function on both sides, so a pin of another function (ref_set's `function`) would
        # time the pinned version's namesake instead, or nothing; a pin of the
        # swept function itself is that same compare, by its symbol or by the name ref_set resolves to it
        # in the pinned version (the pin stores a C++ function's mangled symbol)
        if function and _other_function(cfg, name, function, kernels):
            return None, refuse(409, "request", "ref_function_sweep",
                                f"the reference pin of {name!r} names function {function!r}, and a sweep "
                                "compares the swept function with the same function of the reference, so it "
                                "cannot sweep against that pin",
                                hint="pin a version without a function (ref_set {name, version}), or name the "
                                     "reference by its version id (ref: \"v_...\")")
    return {"version_id": vid}, None


def _op_sweep(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Every point of the plan's [sweep] (absent: every shape) in one batch dispatch: one cubin for all points, a verdict per point and an aggregate (compare: true adds the geomean speedup vs a reference build); the rows are capped and sweep_get pages the stored record."""
    from .. import kbox_client
    with kbox_client._recording_staged_blobs() as staged_blobs:
        return _sweep(cfg, body, staged_blobs)


def _uuid_of(gpu) -> Optional[str]:
    u = gpu.get("uuid") if isinstance(gpu, dict) else None
    return u.strip() if isinstance(u, str) and u.strip() else None


def _sol_refusal(sol) -> Optional[str]:
    """Why a sweep's ``sol`` is malformed, or None: run's ``sol`` (sol_ops.check_request), whose
    ``bytes`` and ``flops`` may also be a dims expression worked out at each point."""
    from . import sol_ops
    if not isinstance(sol, dict):
        return sol_ops.check_request(sol)
    return sol_ops.check_request({k: 1 if k in ("bytes", "flops") and isinstance(v, str) else v
                                  for k, v in sol.items()})


def _point_sol(sol: dict, dims) -> Tuple[Optional[dict], Optional[str]]:
    """``sol`` at one point, its expressions worked out over the point's dims -> (sol, why). A count
    that is 0 here is dropped (with gbps, its roof), so a point with neither gets no SOL fields."""
    from ..abi import eval_dim, resolve_dims
    from . import sol_ops
    out, ints = dict(sol), None
    for k in ("bytes", "flops"):
        if isinstance(sol.get(k), str):
            try:
                if ints is None:
                    # a point's dims may still hold expressions ("2*n"): resolved once
                    ints = resolve_dims(dims if isinstance(dims, dict) else {})
                out[k] = eval_dim(sol[k], ints, bound=1 << 62)
            except ValueError as e:                 # abi.DimError is one
                return None, f"{k} {sol[k]!r}: {e}"
            if out[k] == 0:
                del out[k]
                if k == "bytes":
                    out.pop("gbps", None)
    if not (out.get("bytes") or out.get("flops")):
        return None, None
    return out, sol_ops.check_request(out)


def _sol_row(row: dict, gpu_type) -> None:
    """A swept row's bytes and achieved rates, as run's ``timing.sol`` works them out
    (sol_ops.sol_block), with the roof's percentage: the row stays small."""
    sol, gpu = row.pop("_sol", None), row.pop("_gpu", None)
    if sol is None:
        return
    from . import sol_ops
    if sol.get("bytes"):
        row["bytes"] = sol["bytes"]
    t = row.get("time_us")
    if not isinstance(t, float):
        return
    try:
        blk = sol_ops.sol_block(sol, t, gpu, gpu_type)
    except Exception:                               # noqa: BLE001 - advisory: the GPU already ran
        return
    for src, key in (("achieved_gbps", "gbps"), ("achieved_tflops", "tflops")):
        if isinstance(blk.get(src), float):
            row[key] = round(blk[src], 2)
    pct = (blk.get("roof") or {}).get("sol_pct")
    if isinstance(pct, float):
        row["roof_pct"] = round(pct, 1)


def _gpu_held(held: List[dict], dispatches: int) -> dict:
    """``gpu_held_ms`` (each dispatch's wall time after KernelBox admission, summed) and
    ``queue_ms`` (the admission waits), from the KernelBox envelope (BATCH_ENVELOPE_TIMING.md:
    duration_s = queue_wait_s + handoff_s + backend_s); {} unless every dispatch said both."""
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
    pairs = [(p.get("duration_s"), p.get("queue_wait_s")) for p in held]
    if not dispatches or len(pairs) != dispatches or not all(num(d) and num(q)
                                                             for d, q in pairs):
        return {}
    return {"gpu_held_ms": round(sum(max(d - q, 0.0) for d, q in pairs) * 1000.0, 1),
            "queue_ms": round(sum(q for _d, q in pairs) * 1000.0, 1)}


def _reference_is_candidate(where: str, sha) -> Tuple[int, dict]:
    return refuse(409, "plan", "sweep_reference_is_candidate",
                  f"{where}the reference build resolves to the swept build's own cubin "
                  f"({str(sha)[:12]}): a comparison with itself is no comparison; nothing was run",
                  hint="sweep a patch (patch_id) against the original, or name ref: \"ref\" / a "
                       "saved state that differs")


def _same_build(cfg: _OpConfig, name: str, cur_req: dict, ref_keys: dict) -> Optional[str]:
    """#2276: the cubin sha256 a compare sweep's candidate and reference share, from their records
    alone, else None (they differ, or either is unknown and each point's own check decides). It
    exports nothing, so no sm_side probe, staging or upload happens before the refusal."""
    from . import look_measure
    from .patches import _history_load_refusal, _load_patches
    from .run import gate_base
    pj = _load_patches(cfg.workdir, name)
    if _history_load_refusal(pj, name) is not None:
        return None

    def sha_of(req, promote):
        # the subject run's own gate picks (an absent patch_id may mean the active inline SASS apply)
        pid = req.get("patch_id")
        pid = 0 if pid is None else pid
        if isinstance(pid, bool) or not isinstance(pid, int) or pid < 0:
            return None             # the export refuses it in its own words
        pid, refusal, judged = gate_base(cfg, name, pj, req, pid, promote=promote)
        if refusal is not None:
            return None
        return judged if pid == 0 else ((pj.get("patches") or {}).get(str(pid)) or {}).get("sha256")
    cur = sha_of(cur_req, True)
    if "version_id" in ref_keys:
        look, _why = look_measure.resolve(cfg, name, dict(ref_keys, function=cur_req.get("function")))
        ref = look.sha if look is not None else None
    else:   # the original, gated as the reference side's export gates it
        ref = sha_of(dict(cur_req, patch_id=0, compare=True), False)
    return cur if cur and ref and str(cur).lower() == str(ref).lower() else None


def _restage_bytes(blobs: dict, sha: str) -> Optional[bytes]:
    return blobs.get(sha)


def _restaged(item: dict, blobs: dict, caps: Optional[dict] = None):
    """Restage referenced blobs from held bytes, inlining cubins when current caps reject references; never rebuild."""
    import copy
    from .. import kbox_client, mcp_exec
    out = copy.deepcopy(item)

    def bytes_of(sha):
        if sha in blobs and blobs[sha] is None:
            return None, (f"the staged blob {sha[:12]} is gone, and the "
                          "sweep kept only its sha (its recorded bytes "
                          "passed the cap kbox_client._RECORD_MAX_BYTES): "
                          "nothing is rebuilt; sweep again")
        data = _restage_bytes(blobs, sha)
        if data is None or hashlib.sha256(data).hexdigest() != sha:
            return None, (f"the staged blob {sha[:12]} is gone and its "
                          "bytes are not the ones this sweep staged: "
                          "nothing is rebuilt; sweep again")
        return data, None
    if caps is not None and not caps.get("cubin_file"):
        cubins = out.get("cubins") or []
        for i, c in enumerate(cubins):
            if isinstance(c, dict) and isinstance(c.get("file"), str):
                data, why = bytes_of(str(c.get("sha256")))
                if why is not None:
                    return None, why
                cubins[i] = mcp_exec.cubin_wire(data, caps=caps)
    todo = [out]
    while todo:
        x = todo.pop()
        if isinstance(x, list):
            todo.extend(x)
            continue
        if not isinstance(x, dict):
            continue
        sha = x.get("sha256")
        if isinstance(x.get("file"), str) and isinstance(sha, str) \
                and re.fullmatch(r"[0-9a-f]{64}", sha):
            data, why = bytes_of(sha)
            if why is not None:
                return None, why
            # restage every blob: one reported miss does not prove the others exist
            kbox_client.forget_staged(sha)
            x["file"] = kbox_client.stage_blob(data, sha256=sha)
        todo.extend(v for v in x.values() if isinstance(v, (dict, list)))
    return out, None


@dataclass
class KernelPoints:
    """One swept kernel's plan and the points it runs (its rows, in order)."""
    function: str
    doc: dict
    points: List[str]
    shapes: List[str]           # every point its plan has; [BASE_POINT] for a plan without shapes
    swept: List[str]            # the points its plan's sweep names: its [sweep] points, else its shapes
    shaped: bool                # whether the plan declares shapes, so a point rides as `shape`
    default: str                # the plan's default point, a reference's default
    generated: dict
    info: Optional[dict]
    subject: dict
    cap: int                    # the plan's max_points
    inserted: Optional[str] = None      # a reference point the sweep did not name

    def shape_of(self, point: str) -> Optional[str]:
        return point if self.shaped else None

    def sass_table(self) -> Optional[dict]:
        """The plan's ``[sass_defines]`` as its evaluation holds them, None when it has no such table."""
        sass = (self.doc.get("defines") or {}).get("sass")
        return sass if isinstance(sass, dict) else None

    def generated_dims(self, point: str) -> dict:
        """A generated point's dims: its values, less the SASS defines it sets, as the evaluation read its sweep
        keys (``sweep.sass_keys``, plan_task.expand_sweep); an evaluation from before it kept them by the
        plan's rule that a key naming a dim stays a dim (plan_task.sass_point_key, docs/PLAN_DEFINES.md §5.2)."""
        sw = self.doc.get("sweep") if isinstance(self.doc.get("sweep"), dict) else {}
        if isinstance(sw.get("sass_keys"), list):
            sass = set(sw["sass_keys"])
            return {k: v for k, v in self.generated[point].items() if k not in sass}
        from ..plan_task import sass_point_key
        names = {"dims": self.doc.get("dims") if isinstance(self.doc.get("dims"), dict) else {},
                 "sass_defines": self.sass_table() or {}}
        return {k: v for k, v in self.generated[point].items() if not sass_point_key(k, names)}


def _kernel_points(cfg: _OpConfig, name: str, fn: str, pref, art_fns, want, *,
                   alone: bool, ceiling: int
                   ) -> Tuple[Optional[KernelPoints], Optional[tuple]]:
    """``fn``'s plan and the points it sweeps -> (points, refusal). A kernel swept ``alone``
    needs points of its own and every name of ``want``, any shape of its plan; beside other
    kernels, a plan without [shapes] or [sweep] runs its one point (``base``), and ``want`` keeps
    the names its own sweep names, so a kernel never gains a row its sweep does not name."""
    from . import plan_lookup, plan_names
    subject: dict = {}
    doc, _pdir, refusal, info = plan_lookup.plan_for_launch(
        cfg, name, fn, pref, art_fns=art_fns, evaluate=True, subject_out=subject)
    if refusal is not None:
        return None, refusal
    if doc is None:
        missing = plan_names.named_plan_missing(pref, fn)
        if missing is not None:
            return None, missing
        return None, refuse(409, "plan", "sweep_empty",
                            f"{fn!r} has no launch plan, so it has no points to "
                            "sweep", hint="save a plan with [shapes.<name>] tables "
                            "(and a [sweep] for generated points): "
                            + SWEEP_GRAMMAR_HINT, detail={"example": SWEEP_EXAMPLE})
    shapes = list(doc.get("shapes") or [])
    sw = doc.get("sweep") if isinstance(doc.get("sweep"), dict) else {}
    declared = list(sw.get("points") or shapes)
    default = doc.get("shape_name") or sweep_reference.BASE_POINT
    if not declared and alone:
        return None, refuse(409, "plan", "sweep_empty",
                            "the plan has no [shapes] and no [sweep]: one point is "
                            "a run, not a sweep", hint="add [shapes.<name>] tables "
                            "or a [sweep] product/draw, or use run; "
                            + SWEEP_GRAMMAR_HINT, detail={"example": SWEEP_EXAMPLE})
    known = shapes or [default]
    swept = declared or [default]
    if want is None:
        points = list(swept)
    elif alone:
        points = list(want)
        unknown = [p for p in points if p not in known]
        if unknown:
            return None, plan_names.shape_not_found(
                unknown[0], shapes, f"the plan of {name} · {fn}", sweep=sw)
    else:
        points = [p for p in want if p in swept]
    if len(set(points)) != len(points):
        return None, _req("'points' names a point twice")
    cap = min(sw["max_points"] if isinstance(sw.get("max_points"), int) else ceiling, ceiling)
    if len(points) > cap:
        return None, refuse(400, "request", "sweep_too_large",
                            f"{len(points)} points, over the plan's max_points "
                            f"{cap}: nothing was run")
    gen = sw.get("generated") if isinstance(sw.get("generated"), dict) else {}
    return KernelPoints(fn, doc, points, known, swept, bool(shapes), default, gen, info, subject,
                        cap), None


def _point_dims(cfg: _OpConfig, name: str, kp: KernelPoints, point: str, plan,
                art_fns) -> Optional[dict]:
    """A point's resolved dims from its plan's stored evaluation, else a generated point's
    values over the plan's own dims, else None (a row refused at export still has its place on
    the axes). Reads only: nothing is evaluated."""
    from ..abi import resolve_dims
    from . import plan_lookup
    from .run import normalize_plan_ref
    pdoc, _d, perr, _i = plan_lookup.plan_for_launch(
        cfg, name, kp.function, normalize_plan_ref(plan, kp.shape_of(point))[0],
        art_fns=art_fns, evaluate=False)
    dims = pdoc.get("dims") if perr is None and isinstance(pdoc, dict) else None
    if not isinstance(dims, dict) and point in kp.generated and isinstance(kp.doc.get("dims"),
                                                                          dict):
        dims = dict(kp.doc["dims"], **kp.generated_dims(point))
    if not isinstance(dims, dict):
        return None
    try:
        return resolve_dims(dims)
    except ValueError:                              # abi.DimError is one
        return dict(dims)


def _builds(rows: List[dict], kernels: List[str]) -> Dict[str, List[str]]:
    """``{build: its rows}`` of the rows exported cleanly. A variant row counts as the apply it varies
    (``_build``), so points that differ only by SASS values share one build, and each row keeps its own
    cubin_sha256."""
    built: Dict[str, List[str]] = {}
    for row in rows:
        if row.get("state") is None:
            built.setdefault(row.get("_build") or row.get("cubin_sha256"), []).append(
                row["point"] if len(kernels) == 1 else f"{row['function']} · {row['point']}")
    return built


def _mixed_builds(built: Dict[str, List[str]]) -> Optional[tuple]:
    if len(built) <= 1:
        return None
    return refuse(409, "plan", SWEEP_MIXED_BUILDS,
                  "the sweep's points do not share one build: "
                  + "; ".join(f"cubin {str(k)[:12]}: {v}"
                              for k, v in built.items())
                  + ". A sweep times one cubin at every point (sizes "
                  "reach the kernel only as runtime scalars); nothing "
                  "was run",
                  hint="give every point the same cluster dims and build "
                       "flags, or sweep them separately",
                  builds={str(k): v for k, v in built.items()})


def _mixed_gpus(gpus: set) -> Optional[tuple]:
    if len(gpus) <= 1:
        return None
    return refuse(409, "plan", "sweep_mixed_gpus",
                  f"the points ask for different GPUs {sorted(gpus)}: one "
                  "sweep runs on one GPU; nothing was run")


def _sweep(cfg: _OpConfig, body: dict, staged_blobs: dict) -> Tuple[int, dict]:
    t0 = time.monotonic()
    if not isinstance(body, dict):
        return _req("the request body must be a JSON object")
    bad = unknown_keys(body, SWEEP_KEYS, "sweep")
    if bad is not None:
        return bad
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    if not body.get("name"):
        return _req("'name' and 'function' are required: the built artifact "
                    "and its kernel")
    kernels, why = sweep_reference.request_kernels(body)
    if why is not None:
        return why
    fn = kernels[0]
    reference_req, why = sweep_reference.request_reference(body)
    if why is not None:
        return why
    limit = body.get("limit", ROWS_DEFAULT)
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= ROWS_MAX:
        return _req(f"'limit' must be an int in [1, {ROWS_MAX}] (rows kept "
                    "in the reply; sweep_get pages the rest)")
    compare = body.get("compare", False)
    from .run.prepare import compare_flag_refusal, repeat_request
    why = compare_flag_refusal(compare)
    if why is not None:
        return _req(why)
    _runs, why = repeat_request(body)
    if why is not None:
        # said once, before any point is exported
        return _req(why)
    if body.get("ref") is not None and not compare:
        return _req("'ref' picks the reference build of compare: true")
    sol = body.get("sol")
    why = _sol_refusal(sol) if sol is not None else None
    if why is not None:
        return _req(why)
    want = body.get("points")
    if want is not None and (not isinstance(want, list) or not want or any(
            not isinstance(x, str) for x in want)):
        return _req("'points' must be a nonempty list of the plan's shape "
                    "names (absent: the plan's [sweep])")
    from . import plan_lookup, plan_names, plan_wire
    from .run import artifact_function_names, normalize_plan_ref
    ref, why = normalize_plan_ref(body.get("plan", True))
    if why is not None:
        return why
    if ref is False:
        return refuse(409, "plan", "sweep_empty",
                      "a sweep runs the points of a launch plan, and "
                      "plan: false runs without one",
                      hint="drop 'plan', or name a plan with [shapes]; "
                      + SWEEP_GRAMMAR_HINT, detail={"example": SWEEP_EXAMPLE})
    pref = None if ref is True else ref
    art_fns = artifact_function_names(cfg, name)
    if "functions" in body and art_fns:
        # every kernel of the build's one cubin, before any plan is read (a stale plan file may
        # outlive its kernel); a build whose names cannot be read leaves it to the plan lookup
        from .run import launch_spec_key
        for k in kernels:
            if k not in art_fns and launch_spec_key({}, art_fns, k) not in art_fns:
                return sweep_reference.unknown_kernel(k, name, list(art_fns))
    from ..plan_eval import SWEEP_MAX_POINTS
    plans: Dict[str, KernelPoints] = {}
    for k in kernels:
        plans[k], why = _kernel_points(cfg, name, k, pref, art_fns, want,
                                       alone=len(kernels) == 1, ceiling=SWEEP_MAX_POINTS)
        if why is not None:
            return why
    if len(kernels) > 1 and want is not None:
        # a name no kernel's sweep names, even one that is a shape of some plan, is no point here
        known = sorted({p for kp in plans.values() for p in kp.swept})
        unknown = [p for p in want if p not in known]
        if unknown:
            return plan_names.shape_not_found(
                unknown[0], known, f"the plans of {name} · {', '.join(kernels)}",
                why=f"no sweep of {', '.join(kernels)} names it, and beside other kernels a kernel runs only "
                    "the points its own [sweep] names (its [shapes] when it has no [sweep])")
    reference_row = None
    if reference_req is not None:
        reference_row, why = sweep_reference.pick_reference(
            reference_req, kernels, {k: kp.shapes for k, kp in plans.items()},
            {k: kp.default for k, kp in plans.items()}, "this sweep's plans")
        if why is not None:
            return why
        kp = plans[reference_row[0]]
        if reference_row[1] not in kp.points:
            if len(kp.points) + 1 > kp.cap:
                return refuse(400, "request", "sweep_too_large",
                              f"the reference row {reference_row[1]!r} of {kp.function!r} "
                              f"would make {len(kp.points) + 1} points, over the plan's "
                              f"max_points {kp.cap}: nothing was run",
                              hint="name the reference's point in 'points' (with as many "
                                   "others as fit), or raise the plan's [sweep] max_points")
            # the reference row runs whether or not the sweep names its point, out of the
            # aggregate and the record's points (it still counts as GPU work)
            kp.points.insert(0, reference_row[1])
            kp.inserted = reference_row[1]
    targets = [(k, p) for k in kernels for p in plans[k].points]
    if len(targets) > SWEEP_MAX_POINTS:
        return refuse(400, "request", "sweep_too_large",
                      f"{len(targets)} rows over the kernels, over {SWEEP_MAX_POINTS}: "
                      "nothing was run")
    items_per_point = 2 if compare else 1
    over = public_cap_refusal(len(targets), items_per_point)
    if over is not None:
        return over
    # each point's plan, read once before the first export: its sol, and for a kernel whose plan has
    # [sass_defines], its SASS values and the ones its sweep key or shape sets (a SASS point)
    point_sols: dict = {}
    sass_of: Dict[Tuple[str, str], Optional[dict]] = {}
    sass_sets: Dict[Tuple[str, str], dict] = {}
    for k, p in targets:
        if sol is None and plans[k].sass_table() is None:
            continue
        pdoc, _d, perr, _i = plan_lookup.plan_for_launch(
            cfg, name, k, normalize_plan_ref(body.get("plan", True), plans[k].shape_of(p))[0],
            art_fns=art_fns)
        if perr is not None or not isinstance(pdoc, dict):
            continue                                # the point's export refuses its row
        if sol is not None:
            # every point's sol before the first export, which may dispatch the sm_side probe
            point_sols[k, p], why = _point_sol(sol, pdoc.get("dims"))
            if why is not None:
                return _req(f"'sol' at point {p!r}" + (f" of {k!r}" if len(kernels) > 1 else "")
                            + f": {why}; nothing was run")
        sass_of[k, p], sets = sweep_sass.point_values(pdoc)
        if sets:
            sass_sets[k, p] = sets
    # a SASS point whose values the patch the sweep runs did not bind runs on a variant of it
    # (serve/sweep_sass.py); a sweep with no SASS point reads no patch here
    swept = want_variants = None
    if sass_sets:
        swept = sweep_sass.swept_patch(cfg, name, body.get("patch_id"))
        want_variants = sweep_sass.wanted(sass_sets, swept)
        why = sweep_sass.refusal(name, body, sass_sets, swept, want_variants)
        if why is not None:
            return why
    variant_points = {(key[0], p) for key, points in (want_variants or {}).items() for p in points}
    from .. import kbox_client
    ok, cfg_why = _mcp.configured()
    if not ok:
        cfg_why, cfg_hint = kbox_client.unconfigured_words(cfg_why)
        return refuse(200, "mcp-config", "no_boundary",
                      "a sweep runs on a GPU through the KernelBox MCP "
                      f"boundary, which is not configured: {cfg_why}",
                      hint=cfg_hint)
    ref_keys = None
    if compare:
        ref_keys, why = _ref_version(cfg, name, body.get("ref"), kernels)
        if why is not None:
            return why
        if ref_keys == {"patch_id": 0} and not body.get("patch_id"):
            return _req("compare: true compares the swept build with a "
                        "reference: sweep a patch (patch_id) against the "
                        "original, or name ref: \"ref\" / a saved state")
    from .run import LaunchContext, SWEEP_COMPARE_SEAM, SWEEP_SEAM
    judge_seam = SWEEP_COMPARE_SEAM if compare else SWEEP_SEAM
    base_req = {k: body[k] for k in ("patch_id", "plan", "bench", "gpu_type",
                                     "timeout", "repeat")
                if k in body}
    if compare and "bench" not in base_req:
        base_req["bench"] = True
    # the reference side is the baseline, never under the determinism check
    ref_req = ({k: v for k, v in base_req.items() if k not in ("patch_id", "repeat")}
               if ref_keys and "version_id" in ref_keys
               else {k: v for k, v in base_req.items() if k != "repeat"})
    # one sm_side map for every point and both sides, measured at the first export that needs it
    sm_side: dict = {}
    # the pin's stored predicate judges a pair only when the pin is its reference (ref: "ref")
    against_pin = bool(compare) and body.get("ref") == "ref"
    judge_context = LaunchContext(judge=judge_seam, sm_side=sm_side, against_pin=against_pin)
    reference_context = LaunchContext(
        judge=judge_seam, sm_side=sm_side, against_pin=against_pin,
        reference_side=(SWEEP_SEAM if ref_keys and ref_keys.get("patch_id") == 0
                        else None))
    def _export(req, *, context):
        return export_item(cfg, req, context=context)
    same = _same_build(cfg, name, dict(base_req, function=fn), ref_keys) if compare else None
    if same is not None:
        return _reference_is_candidate("", same)
    variant_of: dict = {}
    rows: List[dict] = []
    items: List[dict] = []
    owners: List[Tuple[int, str]] = []          # (row index, "cur"|"ref")
    item_judges: List[dict] = []                # run context per item
    # what the plan's phases did to the points' bench (each export's bench_note), said once
    bench_notes: Dict[str, None] = {}
    gpus = set()
    # the points that run on a variant are exported last, so the one-build and one-GPU refusals come before
    # any variant is patched; their rows go back to the targets' order after the loop
    for i in sorted(range(len(targets)), key=lambda i: targets[i] in variant_points):
        k, p = targets[i]
        if (k, p) in variant_points and not variant_of:
            built = _builds(rows, kernels)
            built.setdefault(swept.rec.get("sha256"), []).extend(
                vp if len(kernels) == 1 else f"{vk} · {vp}" for vk, vp in sorted(variant_points, key=targets.index))
            why = _mixed_builds(built) or _mixed_gpus(gpus)
            if why is not None:
                return why
            variants, why = sweep_sass.build(cfg, name, want_variants, swept)
            if why is not None:
                return why
            variant_of = {(key[0], p_): variants[key] for key, points in want_variants.items() for p_ in points}
        kp = plans[k]
        row = {"point": p, "function": k}
        if kp.inserted == p:
            row[sweep_reference.REFERENCE_ONLY] = True
        if p in kp.generated:
            row["dims"] = kp.generated_dims(p)
        at = {"name": body["name"], "function": k,
              **({"shape": p} if kp.shaped else {})}
        cur_req = dict(base_req, **at)
        if kp.inserted == p:
            # a row only the others' vs_ref compare with is no swept point: no determinism check
            cur_req.pop("repeat", None)
        variant = variant_of.get((k, p))
        code, got, cur_req = _export(cur_req, context=judge_context if variant is None else replace(
            judge_context, pending=variant.cubin, pending_patch=variant.facts))
        if not isinstance(got, dict) or not got.get("ok"):
            got = got if isinstance(got, dict) else {}
            # its place on the axes, from its plan's evaluation when there is one
            row["_dims"] = _point_dims(cfg, name, kp, p, body.get("plan", True), art_fns)
            row.update(state="refused", code=got.get("code"),
                       error=str(got.get("error") or "refused")[:400],
                       why=_why(got.get("code"), got.get("error")
                                or "refused"))
            rows.append(row)
            continue
        item = got["submit"]["items"][0]
        # the point's resolved dims: the axes and the row's place on them
        row["_dims"] = (got.get("_judge") or {}).get("dims")
        if got.get("bench_note"):
            bench_notes[got["bench_note"]] = None
        cap = (got.get("_judge") or {}).get("capture_off") \
            if compare else None
        if isinstance(cap, dict):
            row.update(state="refused", code=cap.get("code"),
                       error=str(cap.get("error"))[:400],
                       why=_why(cap.get("code"), cap.get("error")))
            rows.append(row)
            continue
        row["patch_id"] = got.get("patch_id", body.get("patch_id", 0))
        if sol is not None:
            row["_sol"] = point_sols.get((k, p))
        row["cubin_sha256"] = _item_sha(item, got)
        if variant is not None:
            # its own bytes, of the one build: the apply it varies, whose patch id it keeps
            row["patch_id"], row["_build"] = variant.apply_id, variant.apply_sha256
        row["expected_outputs"] = list(got.get("expected_outputs") or [])
        if isinstance(got.get("launch"), dict):
            # launch_attrs (smem_carveout, the cluster and L2 keys) ride every point's launch, so
            # the row says so as a run's launch does
            # and so do the GPU count and the other launch settings a time depends on
            from .timing_verdict import LAUNCH_VIEW_KEYS
            row["launch"] = {k: got["launch"].get(k)
                             for k in LAUNCH_VIEW_KEYS + ("gpu_count",)
                             if got["launch"].get(k) is not None}
        if got.get("gpu_type"):
            gpus.add(got["gpu_type"])
        ref_item = ref_judge = ref_req_p = None
        if compare:
            ref_req_p = dict(ref_req, **at, **ref_keys)
            code, rgot, ref_req_p = _export(ref_req_p, context=reference_context)
            if not isinstance(rgot, dict) or not rgot.get("ok"):
                rgot = rgot if isinstance(rgot, dict) else {}
                row.update(state="refused", code=rgot.get("code"),
                           error="the reference side: " + str(
                               rgot.get("error") or "refused")[:380],
                           why=_why(rgot.get("code"), "the reference side: "
                                    + str(rgot.get("error") or "refused")))
                rows.append(row)
                continue
            ref_item = rgot["submit"]["items"][0]
            row["ref_cubin_sha256"] = _item_sha(ref_item, rgot)
            if row["ref_cubin_sha256"] == row["cubin_sha256"]:
                return _reference_is_candidate(f"at point {p!r} " + (
                    f"of {k!r} " if len(kernels) > 1 else ""), row["cubin_sha256"])
            ref_judge = rgot.get("_judge")
            if rgot.get("gpu_type"):
                gpus.add(rgot["gpu_type"])
        r = len(rows)
        rows.append(row)
        sides = [("cur", item)] + ([("ref", ref_item)] if compare else [])
        if compare and i % 2:
            sides.reverse()
        for side, it in sides:
            cur_side = side.startswith("cur")
            items.append(it)
            owners.append((r, side))
            item_judges.append(got.get("_judge") if cur_side else ref_judge)
    if variant_of:
        # the rows and their items in the targets' order, as a sweep with no variant exports them
        place = {t: n for n, t in enumerate(targets)}
        by_target = sorted(range(len(rows)), key=lambda r: place[rows[r]["function"], rows[r]["point"]])
        new_row = {r: n for n, r in enumerate(by_target)}
        rows = [rows[r] for r in by_target]
        owners = [(new_row[r], side) for r, side in owners]
        order = sorted(range(len(items)), key=lambda j: owners[j][0])
        items, owners, item_judges = ([xs[j] for j in order] for xs in (items, owners, item_judges))
    reference_index = None if reference_row is None else next(
        r for r, row in enumerate(rows) if (row["function"], row["point"]) == reference_row)
    if reference_index is not None:
        # the reference row's items go out first, so they share the first dispatch with as many
        # rows as fit, and the rows after it say when they ran in another
        order = sorted(range(len(items)), key=lambda i: owners[i][0] != reference_index)
        items, owners, item_judges = ([xs[i] for i in order]
                                      for xs in (items, owners, item_judges))
    built = _builds(rows, kernels)
    for row in rows:
        row.pop("_build", None)
    why = _mixed_builds(built)
    if why is not None:
        return why
    if compare:
        rbuilt = {row.get("ref_cubin_sha256") for row in rows
                  if row.get("state") is None}
        if len(rbuilt) > 1:
            return refuse(409, "plan", SWEEP_MIXED_BUILDS,
                          "the reference side's points do not share one "
                          "build; nothing was run")
    why = _mixed_gpus(gpus) or (sweep_sass.changed(cfg, name, swept) if variant_of else None)
    if why is not None:
        return why
    gpu_type = next(iter(gpus)) if gpus else body.get("gpu_type")
    results: List[Optional[dict]] = [None] * len(items)
    judges = [jctx for jctx in item_judges]
    groups, too_big = _chunks(items, items_per_point) if items else ([], [])
    over = public_cap_refusal(len(rows), items_per_point, len(groups))
    if over is not None:
        return over
    dispatch_of = {i: n for n, g in enumerate(groups) for i in g}
    skipped = set()
    for unit, why in too_big:
        row = rows[owners[unit[0]][0]]
        row.update(state="refused", code="dispatch_too_large",
                   error=str(why)[:400],
                   why=_why("dispatch_too_large", "this point's items do "
                            f"not fit one dispatch: {why}"))
        skipped.update(unit)
    dispatch_errors, unsent = [], 0
    held: List[dict] = []                       # each dispatch's envelope timings
    from .. import mcp_exec
    from types import SimpleNamespace
    groups_gpus = []
    scored_gpus: List[set] = []
    gpu_seen = set()
    from .run import judge_run_pair
    from . import smside_ops
    speedups = {}
    maps_of_row: Dict[int, dict] = {}            # row -> side -> the maps it read

    def _maps_why(r, side, res, j) -> Optional[str]:
        """Why the item's sm_side maps do not hold, as run checks them, or None. A map measured
        in place becomes the point's buffer bytes; a compare point's two sides must have read
        one map on one chip."""
        rec = smside_ops.check_maps(getattr(cfg, "data_dir", None), gpu_type,
                                    (j or {}).get("sm_side_uuid"), smside_ops.launches([res]))
        if rec is None:
            return None
        if rec["why"]:
            return _why(smside_ops.refusal_code(rec), rec["why"])
        smside_ops.adopt((j or {}).get("args_spec"), rec["read"])
        both = maps_of_row.setdefault(r, {})
        both[side] = rec
        agg = smside_ops.batch_maps(list(both.values()))
        return _why(smside_ops.SM_SIDE_WRONG_CHIP, agg["why"]) if agg["why"] else None

    def _take(idxs):
        for i in idxs:
            (r, side), res = owners[i], results[i]
            if i in skipped:
                continue
            row = rows[r]
            state, t, extra = _read(res, judges[i])
            ran = extra.pop("_ran", False)
            g = extra.pop("gpu", None) or {}
            wrong = _maps_why(r, side, res, judges[i]) if state != "error" else None
            if wrong is not None:
                state, t, ran = "error", None, False
                extra = {"why": wrong}
                if side == "ref" and "cur" in maps_of_row.get(r, {}):
                    # the candidate read another map than its reference: the point is no compare
                    row.update(state="error", why=wrong, _cur_ran=False)
                    row.pop("time_us", None)
                    row.pop("_t", None)
                    row.pop("span", None)
            if g:
                gpu_seen.add(_uuid_of(g) or str(g.get("device_name") or ""))
            row.setdefault("_pair", {})[side] = (res, judges[i], g)
            if side == "cur":
                # the board, inputs and digests that judge the row against a reference row
                row["gpu"] = sweep_reference.board_of(_uuid_of(g))
                row[sweep_reference.BASIS] = sweep_reference.row_basis(
                    res, judges[i], dispatch=dispatch_of[i], board=_uuid_of(g),
                    bench=items[i].get("benchmark"))
                row["state"] = state
                row["_cur_ran"] = ran
                row.update(extra)
                if "_sol" in row:
                    row["_gpu"] = g
                if t is not None:
                    row["time_us"] = round(t, 4)
                    row["_t"] = t
            else:
                if t is not None:
                    row["ref_time_us"] = round(t, 4)
                    row["_ref_t"] = t
                if "span" in extra:
                    row["ref_span"] = extra["span"]
                row["ref_state"] = state
                row["_ref_ran"] = ran
                if state != "pass":
                    row["_ref_why"] = extra.get("why") or state

    def _judge_rows(row_idxs):
        for i in row_idxs:
            row = rows[i]
            pair = row.pop("_pair", None) or {}
            back = row.pop("_whole_back", None)
            cur_ran = row.pop("_cur_ran", False)
            ref_ran = row.pop("_ref_ran", False)
            # A side that ran cleanly with no expected values (outcome "ran") is
            # judged by the pair, as a compare run judges it. The pair
            # verdict compares the two sides' outputs and applies the candidate's
            # own expected outputs, so when only one side was checked against
            # [expected], the point passes only if the pair passes too, never on
            # that one side's check. A side that errored, failed, had its timing
            # withheld or was left unknown is never judged by the pair here.
            tried = compare and "cur" in pair and "ref" in pair and (
                row.get("state") == "pass" or cur_ran and (
                    ref_ran or row.get("ref_state") == "pass"))
            if tried:
                (rr1, j1, g1), (rr0, j0, g0) = pair["cur"], pair["ref"]
                if back is not None:
                    # the reference was judged against the candidate (_ask_whole): each verdict
                    # is the candidate's with got and want put back (_got_first)
                    wc = getattr(rr0, "whole_compare", None) or {}
                    rr1.whole_compare = {
                        **{pi: {"error": "its rtol is too large to judge the reference against "
                                         "the candidate, which this point timed first"}
                           for pi in back[1]},
                        **{pi: _got_first(wc[pi0]) for pi0, pi in back[0].items() if pi0 in wc}
                    } or None
                    rr0.whole_compare = None
                u0, u1 = _uuid_of(g0), _uuid_of(g1)
                if not (u0 and u1):
                    # unknown UUIDs cannot establish one-board timings
                    row["state"] = "unverified"
                    row["why"] = _why("pair_gpu_unknown", "a side reported no "
                                      "GPU uuid, so the pair is not known to "
                                      "have run on one board")
                elif u0 != u1:
                    # ratios need both launches on one board
                    row["state"] = "error"
                    row["why"] = _why("pair_gpu_mixed", f"the pair ran on two "
                                      f"GPUs ({u1} and {u0})")
                else:
                    # independent expected-output passes do not prove pair agreement
                    pj = judge_run_pair(rr0, rr1, j0, j1)
                    ps = _STATE_OF_OUTCOME.get((pj.get("outcome") or {})
                                               .get("state"), "unverified")
                    if ps != "pass":
                        row["state"] = ps
                        v = pj.get("verdict") if isinstance(pj.get("verdict"),
                                                            dict) else {}
                        row["why"] = _why("pair_" + ps, "the swept and reference "
                                          "outputs, compared as run compares "
                                          "them: " + ("; ".join(
                                              str(x) for x in (v.get("reasons")
                                                               or [])[:2])
                                              or str((pj.get("outcome") or {})
                                                     .get("note") or ps)))
                    elif cur_ran:
                        # the pair is this point's only check, and it passed
                        row["state"] = "pass"
                        row["judged_by"] = "pair"
                        row.pop("why", None)
            rs = row.pop("ref_state", None) if compare else None
            rwhy = row.pop("_ref_why", None)
            if ref_ran:
                # a reference that ran cleanly is judged only by the pair: when the pair
                # ran, its state and why stand, and when the candidate failed or errored
                # first, the candidate's own reason stands
                rs = None
            if compare and rs is not None and rs != "pass" \
                    and row.get("state") not in ("refused", None):
                # failed references invalidate judging; unverified ones yield no speedup
                row["cur_state"] = row.get("state")
                row["ref_state"] = rs
                row["state"] = "error" if rs in ("error", "fail") else (
                    "unverified" if row.get("state") == "pass" else row["state"])
                row["why"] = _why(None, "the reference side: " + str(rwhy))
                row.pop("_ref_t", None)
            t, rt = row.pop("_t", None), row.pop("_ref_t", None)
            bad_t = [x for x in (t, rt) if x is not None and not (
                isinstance(x, (int, float)) and math.isfinite(x) and x > 0)]
            if bad_t and row.get("state") == "pass":
                row["state"] = "error"
                row["why"] = _why("invalid_timing", f"median {bad_t[0]!r} us is "
                                  "not a positive finite time")
            if t and rt and row.get("state") == "pass":
                speedups[i] = rt / t
                row["speedup"] = round(rt / t, 4)

    def _ask_whole(batch, g):
        """Each point asks KernelBox to judge every element of its candidate's outputs against
        its reference's on the GPU, as run {compare: true} asks, so the point is judged over each
        whole buffer and not only its read-back window. Both are the timed launches."""
        from .run.execute import whole_compare_params
        at = {owners[i]: pos for pos, i in enumerate(g)}
        ctxs = [judges[i]["ctx"] for i in g]
        for (r, side), pos in at.items():
            ref = at.get((r, "ref"))
            if side != "cur" or ref is None:
                continue
            j = judges[g[pos]]
            params = whole_compare_params(j["args_spec"], j["meta"], j.get("tol_by_param"),
                                          j.get("predicate"))
            if pos < ref:
                # KernelBox compares an item only with an EARLIER one, so where the candidate is
                # timed first the reference is judged against it, with |cur - ref| <= atol' +
                # rtol'|cur| (atol' = atol/(1+rtol), rtol' = rtol/(1+rtol)). That implies the run's
                # |cur - ref| <= atol + rtol|ref| for every dtype and both NaN and inf rules
                # (_run_returns._judge), so it can only be stricter: a candidate nearer zero than
                # its reference that passes by less than about 2*rtol of the bound (2*rtol**2*|ref|
                # when atol is 0) may read as a fail. _judge_rows reads each verdict back onto
                # the candidate.
                # past rtol 1e6, rtol' = rtol/(1+rtol) is so near 1 that its rounding loosens the
                # reversed bound (at rtol 1e15 it passed 10% past atol), so that buffer is not
                # asked and says why, as a compare run says why it cannot ask
                wide = {pi for pi, t in params.items() if not (math.isfinite(t[2]) and t[2] <= 1e6)}
                params = {pi0: (pi, atol / (1 + rtol), rtol / (1 + rtol), elem, row)
                          for pi, (pi0, atol, rtol, elem, row) in params.items() if pi not in wide}
                rows[r]["_whole_back"] = ({pi0: t[0] for pi0, t in params.items()}, wide)
                pos, ref = ref, pos
            if params:
                mcp_exec._ask_whole_compare(batch, ctxs, {"reference": ref, "run": pos,
                                                          "params": params})

    # A row is judged as soon as every item it sent has come back, and its RunResults are then
    # let go: a sweep held every point's read-back values until its last group, and five 128 MiB
    # points peaked at 6.9 GB. A row with a refused item waits for the end.
    items_of: dict = {}
    for i, (r, _side) in enumerate(owners):
        items_of.setdefault(r, set()).add(i)
    back: set = set()
    judged: set = set()
    from .run.input_checks import item_runs, keep_apart, mark_apart
    for g in groups:
        batch = [items[i] for i in g]
        # a point's candidate and reference may not share a context their state outlives;
        # _restaged deep-copies an item, so a retry keeps the key
        if compare:
            mark_apart(keep_apart(item_runs(batch, staged_blobs)), batch,
                       [judges[i]["ctx"] for i in g])
            _ask_whole(batch, g)

        def _rebuild(g=g, batch=batch):
            # a retry keeps items and judging contexts; current caps choose reference or inline transport
            caps = mcp_exec._seed_caps()
            for pos in range(len(g)):
                again, why = _restaged(batch[pos], staged_blobs, caps)
                if why is not None:
                    return SimpleNamespace(reason=why, detail={})
                batch[pos] = again
            return None
        try:
            # the GPU's share of a sweep: the stage row splits it into queue, gpu and transport
            with stages.span(stages.MCP) as mcp_span:
                got = list(mcp_exec._dispatch_with_restage(
                    batch, _rebuild, gpu_type, None) or [])
        except Exception as e:   # one group's failure keeps the others
            why = f"{type(e).__name__}: {e}"
            if getattr(e, "stage", None) == "staging_capacity":   # refused here, so no GPU was asked
                unsent += 1
                why = f"staging_capacity: {e} {e.hint}"
            dispatch_errors.append(why[:400])
            got = [{"ok": False, "error": f"the dispatch failed: {e}"}] * len(g)
        else:
            # advisory timings: a malformed telemetry block never discards the group's results
            with contextlib.suppress(Exception):
                if got and isinstance(got[-1], dict):
                    prov = mcp_exec.run_provenance(got[-1])
                    held.append(prov)
                    mcp_exec.fold_remote(prov, mcp_span)
        groups_gpus.append({u for r in got if isinstance(r, dict)
                            for u in [_uuid_of(r.get("gpu"))] if u})
        # the boards a score rests on: a reference row the sweep did not name is no point of it
        # (a result past the group's items, the dither's reference, belongs to its group)
        point_of = [not rows[owners[i][0]].get(sweep_reference.REFERENCE_ONLY) for i in g]
        scored_gpus.append({u for pos, r in enumerate(got)
                            if isinstance(r, dict)
                            and (point_of[pos] if pos < len(g) else any(point_of))
                            for u in [_uuid_of(r.get("gpu"))] if u})
        got = got[:len(g)] + [None] * (len(g) - len(got))
        with stages.span(stages.DECODE):
            rrs = mcp_exec.decode_results(
                got, [(judges[i]["symbol"], judges[i]["wire_args"],
                       judges[i]["ctx"]) for i in g])
        for i, rr in zip(g, rrs):
            results[i] = rr
            echo = (getattr(rr, "launch", None) or {}).get("gpu_count_echo")
            if echo is not None:
                # an "auto" count ran on the GPUs the worker echoed (mcp_result), which the row keeps
                rows[owners[i][0]].setdefault("launch", {})["gpu_count_echo"] = echo
        with stages.span("judge"):
            _take(g)
            back.update(g)
            ready = sorted(r for r in {owners[i][0] for i in g}
                           if r not in judged and items_of[r] <= back and not items_of[r] & skipped)
            _judge_rows(ready)
        judged.update(ready)
        for r in ready:
            for i in items_of[r]:
                results[i] = None
        got = rrs = rr = None             # nor do these hold a judged group while the next one runs
    _judge_rows([r for r in range(len(rows)) if r not in judged])
    for row in rows:
        _sol_row(row, gpu_type)
    agg = _aggregate(rows, compare, speedups, kernels=len(kernels) > 1)
    boards = set().union(*groups_gpus) if groups_gpus else set()
    scored = set().union(*scored_gpus) if scored_gpus else set()
    if compare and len(scored) > 1:
        # a geomean cannot combine dispatches on different boards
        agg["score"] = None
        agg.setdefault("score_why", []).append(
            f"the dispatches ran on {len(scored)} GPUs ({', '.join(sorted(scored))}): "
            "one score needs one board")
    dims_of = [row.pop("_dims", None) for row in rows]
    reference = None
    for row in rows:
        row.setdefault("gpu", None)
    # the SASS values are an axis only when some point runs on a variant: a sweep with none
    # answers as it did before stage 4a
    axes = sweep_reference.set_axes(rows, kernels, dims_of, [
        sass_of.get((row["function"], row["point"])) for row in rows] if variant_of else None)
    if reference_index is not None:
        reference, vs = sweep_reference.judge_rows(rows, reference_index)
        for row, v in zip(rows, vs):
            row["vs_ref"] = v
    first = plans[fn]
    plan_id = plan_wire.plan_ident(first.doc, plan_names.ref_plan_name(pref),
                                  first.subject or None)
    patch_id = (ran_pids.pop() if len(ran_pids := {
        r.get("patch_id") for r in rows if "patch_id" in r}) == 1
        else body.get("patch_id", 0))
    cubin_sha256 = next(iter(built), None)
    record = {
        "schema": SCHEMA, "name": body["name"], "function": fn,
        "patch_id": patch_id,
        "plan": ({k: plan_id[k] for k in ("name", "hash8", "project",
                                          "target") if k in plan_id}
                 if plan_id else None),
        "cubin_sha256": cubin_sha256,
        # the saved version these bytes are, as a capture names the one it measured
        "version_id": version_of_build(cfg, name, patch_id, cubin_sha256),
        "gpu_type": gpu_type, "rows": rows,
        "points": [row["point"] for row in rows if not row.get(sweep_reference.REFERENCE_ONLY)],
        "aggregate": agg, "dispatches": len(groups) - unsent,
        **({"bench_note": "; ".join(bench_notes)} if bench_notes else {}),
        **({"compare": {"ref": body.get("ref") or "original"}}
           if compare else {}),
        **({"dispatch_errors": dispatch_errors} if dispatch_errors else {}),
        **({"gpus": sorted(x for x in gpu_seen if x)} if gpu_seen else {}),
        **({"sol": sol} if sol is not None else {}),
        **_gpu_held(held, len(groups) - unsent),
        **sum_batch_timing(held, len(groups) - unsent),
        **({"functions": kernels} if len(kernels) > 1 else {}),
        "default_points": {k: kp.default for k, kp in plans.items()},
        **({"axes": axes} if axes is not None else {}),
        **({"reference": reference} if reference is not None else {}),
        "t": round(time.time(), 3)}
    sweep_id = "sw_" + secrets.token_hex(8)
    record["sweep_id"] = sweep_id
    _d, derr = _sweep_dir(cfg, name)           # makes the folder; the write goes through its fd
    stored, pruned, store_note, prune_error = (
        _store_sweep(cfg.workdir, name, sweep_id, record) if derr is None
        else (False, 0, derr, None))
    out = {"ok": True, "stage": "done", "sweep_id": sweep_id if stored
           else None, **{k: record[k] for k in (
               "name", "function", "patch_id", "plan", "cubin_sha256",
               "gpu_type", "dispatches", "aggregate")},
           **({"compare": record["compare"]} if compare else {}),
           **({"bench_note": record["bench_note"]} if "bench_note" in record else {}),
           **({"dispatch_errors": dispatch_errors} if dispatch_errors
              else {}),
           **{k: record[k] for k in ("sol", "gpu_held_ms", "queue_ms", "batch_timing") if k in record},
           "axes": axes, **({"reference": reference} if reference is not None else {}),
           "gpus": sorted({b for u in boards for b in [sweep_reference.board_of(u)] if b}),
           "rows": [sweep_reference.public_row(row) for row in rows[:limit]],
           "rows_total": len(rows), "elapsed_ms": _ms(t0)}
    if len(rows) > limit:
        out["rows_cut"] = len(rows) - limit
        out["next"] = (f"sweep_get {{name: {json.dumps(body['name'])}, "
                       f"sweep_id: \"{sweep_id}\", offset: {limit}}}"
                       if stored else "the record could not be stored: "
                       "ask with a larger limit")
    if not stored:
        out["stored"] = False
        out["store_note"] = store_note
    if pruned:
        out["pruned"] = pruned
        out["pruned_note"] = (
            (f"The oldest {pruned} of this artifact's saved sweeps were removed"
             if pruned > 1 else "The oldest of this artifact's saved sweeps was removed")
            + f" to keep {SWEEPS_KEPT} per artifact (all its kernels together).")
    if prune_error:
        out["prune_error"] = prune_error
    evaluated = [kp.info["evaluated"] for kp in plans.values()
                 if kp.info and kp.info.get("evaluated")]
    if evaluated:
        out["plan_evaluated"] = evaluated
    return 200, out


def _aggregate(rows: List[dict], compare: bool,
               speedups: Optional[dict] = None, kernels: bool = False) -> dict:
    """Score only declared, passing, verified points timed on both sides; failures stay in the
    denominator. A reference row the sweep did not name is no point of it. With several
    ``kernels``, a named point says its function too."""
    members = [(i, r) for i, r in enumerate(rows) if not r.get(sweep_reference.REFERENCE_ONLY)]

    def named(r, **more):
        return {"point": r["point"], **({"function": r.get("function")} if kernels else {}),
                **more}
    counts = {s: 0 for s in ("pass", "fail", "refused", "error",
                             "unverified")}
    for _i, row in members:
        state = row.get("state")
        counts[state if state in counts else "error"] += 1
    bad = counts["fail"] + counts["refused"] + counts["error"]
    state = ("fail" if bad else "unverified" if not members or counts["unverified"]
             else "pass")
    out = {"state": state, "points": len(members), **counts}
    failed = [r for _i, r in members if r.get("state") in ("fail", "refused", "error")]
    if failed:
        out["worst"] = named(failed[0], state=failed[0]["state"])
    else:
        timed = [r for _i, r in members if isinstance(r.get("time_us"), float)]
        if timed:
            w = max(timed, key=lambda r: r["time_us"])
            out["worst"] = named(w, time_us=w["time_us"])
    if not compare:
        return out
    sp = {i: speedups[i] for i, _r in members
          if speedups and i in speedups
          and isinstance(speedups[i], (int, float))
          and not isinstance(speedups[i], bool)
          and math.isfinite(speedups[i]) and speedups[i] > 0}
    why = []
    if not members:
        why.append("no points")
    if bad:
        why.append(f"{bad} point(s) failed, refused or errored")
    if counts["unverified"]:
        why.append(f"{counts['unverified']} point(s) unverified")
    # a point that failed or stayed unverified is counted above with its reason, whatever its times
    untimed = [(f"{r.get('function')} · " if kernels else "") + str(r["point"])
               for i, r in members if i not in sp and r.get("state") == "pass"]
    if untimed:
        why.append(f"{len(untimed)} point(s) without both sides timed: "
                   + ", ".join(untimed[:8]))
    if why:
        out["score"] = None
        out["score_why"] = why
        return out
    wi = min(sp, key=lambda i: sp[i])
    out["score"] = {
        "geomean_speedup": round(math.exp(
            sum(math.log(v) for v in sp.values()) / len(sp)), 6),
        "timed_points": len(sp),
        "worst": named(rows[wi], speedup=rows[wi].get("speedup"))}
    return out


# ---------------------------------------------------------------------------
# the stored sweeps: <workdir>/<name>/sweeps/sw_<16 hex>.json
# ---------------------------------------------------------------------------

# O_NOFOLLOW at every component, so a symlink swapped in cannot lead a read or a removal out of the
# artifact's folder (a record is also opened O_NONBLOCK, so a FIFO under its name cannot hang the serve)
_O_READ = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_O_DIR = _O_READ | getattr(os, "O_DIRECTORY", 0)


def _open_artifact_dir(workdir: str, name: str) -> int:
    """``<workdir>/<name>`` as a directory fd, through an O_NOFOLLOW open. Raises OSError."""
    top = os.open(workdir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        return os.open(name, _O_DIR, dir_fd=top)
    finally:
        os.close(top)


def _open_sweeps_dir(workdir: str, name: str) -> int:
    """``<workdir>/<name>/sweeps`` as a directory fd, opened one component at a time through
    O_NOFOLLOW directory fds. Raises OSError (FileNotFoundError when it was never made)."""
    artifact = _open_artifact_dir(workdir, name)
    try:
        return os.open("sweeps", _O_DIR, dir_fd=artifact)
    finally:
        os.close(artifact)


def _names_the_folder(workdir: str, name: str, sweeps_fd: int) -> bool:
    """Whether ``<workdir>/<name>/sweeps`` still names the folder ``sweeps_fd`` holds open (the
    same device and inode, by a no-follow stat through the artifact's folder)."""
    try:
        artifact = _open_artifact_dir(workdir, name)
    except OSError:
        return False
    try:
        st = os.stat("sweeps", dir_fd=artifact, follow_symlinks=False)
    except OSError:
        return False
    finally:
        os.close(artifact)
    from ..statkey import inode_key
    mine = os.fstat(sweeps_fd)
    return inode_key(st) == inode_key(mine)


def _read_record_at(sweeps_fd: int, sid: str):
    """One stored record, from the sweeps folder's fd, read at most RECORD_READ_MAX bytes ->
    (record, why it could not be read)."""
    try:
        fd = os.open(sid + ".json", _O_READ | getattr(os, "O_NONBLOCK", 0), dir_fd=sweeps_fd)
    except OSError as e:
        return None, f"not readable: {e.strerror or e}"
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, "not readable: not a regular file"
        data = f.read(RECORD_READ_MAX + 1)
    if len(data) > RECORD_READ_MAX:
        return None, f"not readable: over {RECORD_READ_MAX >> 20} MiB"
    try:
        rec = json.loads(data)
    except ValueError as e:
        return None, f"unreadable: {e}"
    except RecursionError:
        return None, "unreadable: nested too deeply to parse"
    if not isinstance(rec, dict):
        return None, "not a sweep record"
    return rec, None


def _read_record(workdir: str, name: str, sid: str):
    """Read components through O_NOFOLLOW directory fds: symlink swaps must not escape confinement."""
    try:
        sweeps_fd = _open_sweeps_dir(workdir, name)
    except OSError as e:
        return None, f"not readable: {e.strerror or e}"
    try:
        return _read_record_at(sweeps_fd, sid)
    finally:
        os.close(sweeps_fd)


def _stored_sweeps(sweeps_fd: int) -> List[str]:
    """The ids of the stored records, newest first by file mtime: only regular files named
    exactly ``sw_<16 hex>.json``, never a symlink or any other name (CAP_MARKER among them).
    Raises OSError when a record cannot be looked at, so the count is not known; one that
    vanished meanwhile is left out."""
    found = []
    with os.scandir(sweeps_fd) as entries:
        for entry in entries:
            if not _SWEEP_FILE_RE.fullmatch(entry.name):
                continue
            try:
                st = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                found.append((st.st_mtime_ns, entry.name[:-len(".json")]))
    return [sid for _mtime, sid in sorted(found, reverse=True)]


def _cap_failed(what: str, e: OSError) -> str:
    """A prune_error: only ever said of a sweep that was saved."""
    return (f"the sweep was saved, but {what} failed ({e.strerror or e}), so the folder may "
            f"hold more than {SWEEPS_KEPT} sweeps")


def _not_saved(why: str) -> str:
    return (f"the sweep was not saved ({why}): its rows are shown here, but it cannot be reopened "
            "later")


def _locked(sweeps_fd: int) -> bool:
    """The folder's flock, taken within STORE_LOCK_WAIT_S -> whether it was. A holder that died
    released it; one that is stuck keeps it, and this sweep then goes unsaved, never waits on."""
    deadline = time.monotonic() + STORE_LOCK_WAIT_S
    while True:
        try:
            fcntl.flock(sweeps_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)


def _publish_at(sweeps_fd: int, final: str, data: bytes) -> None:
    """``data`` as the file ``final`` of the folder ``sweeps_fd``, through rsi_core.io's atomic
    writer on that same descriptor: a temp name made O_EXCL|O_NOFOLLOW there, fsynced, and renamed
    over within it, so the folder that was locked and counted is the one written. Raises OSError."""
    atomic_write_bytes(final, data, dir_fd=sweeps_fd, create_mode=0o644)


def _store_sweep(workdir: str, name: str, sweep_id: str, record: dict
                 ) -> Tuple[bool, int, Optional[str], Optional[str]]:
    """Save a sweep's record and keep the cap -> (stored, how many old records went, why it was not
    saved, why the cap could not be kept). The count before the write, the write and the prune
    all act on one open folder (its fd, never its path again) while holding its flock, so for
    every writer that keeps the cap the count is exact, and a folder swapped in meanwhile is never
    written."""
    sweeps_fd, why_not = _open_locked(workdir, name)
    if why_not is not None:
        return False, 0, _not_saved(why_not), None
    try:
        try:
            before: Optional[List[str]] = _stored_sweeps(sweeps_fd)
            count_error = None
        except OSError as e:
            before, count_error = None, e
        try:
            # a dispatch error's words keep a KernelBox URL as its endpoint's digest (saved_endpoint.py)
            _publish_at(sweeps_fd, sweep_id + ".json",
                        json.dumps(saved_endpoint.saved(record), separators=(",", ":")).encode())
        except OSError as e:
            return False, 0, _not_saved(f"its record could not be written: {e.strerror or e}"), None
        if count_error is not None:  # the count is not known, so nothing is removed
            return True, 0, None, _cap_failed("counting this artifact's saved sweeps", count_error)
        removed, why = _keep_cap(sweeps_fd, len(before), sweep_id)
        return True, removed, None, why
    finally:
        os.close(sweeps_fd)          # and the lock with it


def _open_locked(workdir: str, name: str) -> Tuple[Optional[int], Optional[str]]:
    """The artifact's sweeps folder opened and locked, and still the folder its path names once
    locked -> (fd, why not). A folder renamed away while this waited for its lock is let go and
    the path opened again, once."""
    for _attempt in range(2):
        try:
            sweeps_fd = _open_sweeps_dir(workdir, name)
        except OSError as e:
            return None, f"this artifact's saved sweeps could not be opened: {e.strerror or e}"
        try:
            if not _locked(sweeps_fd):
                os.close(sweeps_fd)
                return None, (f"another sweep held this artifact's saved sweeps for over "
                              f"{STORE_LOCK_WAIT_S:g} s; sweep again to save one")
        except OSError as e:
            os.close(sweeps_fd)
            return None, f"this artifact's saved sweeps could not be locked: {e.strerror or e}"
        if _names_the_folder(workdir, name, sweeps_fd):
            return sweeps_fd, None
        os.close(sweeps_fd)          # and the lock with it
    return None, ("this artifact's saved sweeps were moved twice while this sweep waited to "
                  "save; sweep again to save one")


def _cap_mark(sweeps_fd: int) -> Optional[bool]:
    """Whether CAP_MARKER marks the folder: True for a regular file of exactly the line this
    code writes, False when nothing has the name, None for anything else there (left alone, and
    the folder reads as unmarked). Raises OSError."""
    try:
        st = os.stat(CAP_MARKER, dir_fd=sweeps_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(st.st_mode) or st.st_size > 64:
        return None
    fd = os.open(CAP_MARKER, _O_READ | getattr(os, "O_NONBLOCK", 0), dir_fd=sweeps_fd)
    with os.fdopen(fd, "rb") as f:
        ok = stat.S_ISREG(os.fstat(fd).st_mode) and CAP_MARK_LINE.fullmatch(f.read(65))
    return True if ok else None


def _keep_cap(sweeps_fd: int, count_before: int, written: str) -> Tuple[int, Optional[str]]:
    """After a write, under the folder's lock, the oldest records past SWEEPS_KEPT removed, from a
    count taken after the write -> (how many went, why the cap could not be kept). Only a folder
    CAP_MARKER marks is cut, so one from before the cap that holds more keeps every record; a
    write that found SWEEPS_KEPT or fewer before it marks it. In a marked folder a write removes
    every record past the cap, so one a failed prune left over heals on the next write. Each
    name is unlinked only when it is a regular file just then."""
    why = None
    try:
        mark = _cap_mark(sweeps_fd)
    except OSError as e:
        return 0, _cap_failed("reading the cap's mark in the artifact's sweeps folder", e)
    if mark is None:
        return 0, None               # something else holds the mark's name: unmarked, untouched
    if mark is False:
        if count_before > SWEEPS_KEPT:
            return 0, None           # from before the cap: nothing a person has goes
        try:
            # the final name itself, O_EXCL: an entry made there since the look above is never
            # replaced (a crash that leaves the line short leaves a mark that reads as invalid)
            fd = os.open(CAP_MARKER, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                         | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0), 0o644,
                         dir_fd=sweeps_fd)
        except FileExistsError:
            return 0, None           # someone else's entry: unmarked for this write, untouched
        except OSError as e:         # this write still keeps the cap: it found 200 or fewer
            fd, why = None, _cap_failed("marking the artifact's sweeps folder for the cap", e)
        if fd is not None:
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(f"cap200 v1 marked_at_count={count_before}\n".encode())
                    f.flush()
                    os.fsync(f.fileno())
            except OSError as e:
                why = _cap_failed("marking the artifact's sweeps folder for the cap", e)
    try:
        others = [sid for sid in _stored_sweeps(sweeps_fd) if sid != written]
    except OSError as e:
        return 0, _cap_failed("counting this artifact's saved sweeps after the write", e)
    removed = 0
    for sid in others[SWEEPS_KEPT - 1:]:
        try:
            if not stat.S_ISREG(os.stat(sid + ".json", dir_fd=sweeps_fd,
                                        follow_symlinks=False).st_mode):
                continue             # a symlink, FIFO or folder swapped in: never removed
            os.unlink(sid + ".json", dir_fd=sweeps_fd)
            removed += 1
        except FileNotFoundError:
            pass                     # someone else removed it first
        except OSError as e:
            return removed, _cap_failed("removing the oldest of this artifact's saved sweeps", e)
    return removed, why


def _record_malformed(sid: str, what: str) -> tuple:
    return refuse(409, "request", sweep_reference.RECORD_MALFORMED,
                  f"stored sweep {sid}'s {what}, so it cannot be judged against another "
                  "reference; nothing was changed",
                  hint="sweep again with the reference to get a judged record")


def _record_rows(rec: dict, sid: str) -> Tuple[Optional[tuple], Optional[tuple]]:
    """A stored sweep's kernels, rows and default points as judging reads them, each checked ->
    ((kernels, rows, defaults), refusal). A row of a record from before rows kept a function
    takes the record's, and one that cannot be read stays as an empty row (judged not_compared,
    with a why)."""
    fns, defaults = rec.get("functions"), rec.get("default_points")
    if fns is not None and not sweep_reference.is_names(fns, nonempty=True):
        return None, _record_malformed(sid, "functions is not a list of kernel names")
    if defaults is not None and not (isinstance(defaults, dict) and all(
            isinstance(k, str) and isinstance(v, str) for k, v in defaults.items())):
        return None, _record_malformed(sid, "default_points is not a table of point names")
    kernels = fns or [rec.get("function")]
    if not sweep_reference.is_names(kernels, nonempty=True):
        return None, _record_malformed(sid, "function is not a kernel name")
    if not isinstance(rec.get("rows"), list):
        return None, _record_malformed(sid, "rows is not a list")
    rows = []
    for r in rec["rows"]:
        r = dict(r) if isinstance(r, dict) else {}
        if "function" not in r:
            r["function"] = kernels[0]
        rows.append(r)
    return (kernels, rows, defaults or {}), None


def _picked_row(kernels: List[str], rows: List[dict], defaults: Dict[str, str],
                reference_req: dict, sid: str) -> Tuple[Optional[int], Optional[tuple]]:
    """The index of the row ``reference_req`` names in a stored sweep, from the kernels, rows and
    default points ``_record_rows`` checked -> (index, refusal). A kernel with no default point
    falls back to its first row."""
    points_of: Dict[str, List[str]] = {}
    for r in rows:
        if isinstance(r.get("function"), str) and isinstance(r.get("point"), str):
            points_of.setdefault(r["function"], []).append(r["point"])
    default_of = {k: v[0] for k, v in points_of.items()}
    default_of.update(defaults)
    pick, why = sweep_reference.pick_reference(
        reference_req, kernels, points_of, default_of,
        f"stored sweep {sid} (sweep again with this reference to run it)")
    if why is not None:
        return None, why
    return next(i for i, r in enumerate(rows) if (r.get("function"), r.get("point")) == pick), None


def _rejudged(rec: dict, reference_req: dict, sid: str, ref_rec: Optional[dict] = None,
              ref_sid: Optional[str] = None) -> Tuple[Optional[tuple], Optional[tuple]]:
    """A stored sweep's rows judged against another reference row, from the records alone (no
    GPU run) -> ((reference, rows), refusal). The row is one of the same record, or with
    ``ref_rec`` one of that other stored sweep ``ref_sid``."""
    got, why = _record_rows(rec, sid)
    if why is not None:
        return None, why
    rows = got[1]
    if ref_rec is None:
        index, why = _picked_row(*got, reference_req, sid)
        if why is not None:
            return None, why
        reference, vs = sweep_reference.judge_rows(rows, index)
    else:
        ref_got, why = _record_rows(ref_rec, ref_sid)
        if why is not None:
            return None, why
        ref_rows = ref_got[1]
        index, why = _picked_row(*ref_got, reference_req, ref_sid)
        if why is not None:
            return None, why
        reference, vs = sweep_reference.judge_against_sweep(rows, rec, ref_rows[index], ref_rec,
                                                            ref_sid)
    for row, v in zip(rows, vs):
        row["vs_ref"] = v
    return (reference, rows), None


def _reference_sweep_id(body: dict) -> Tuple[Optional[str], dict, Optional[tuple]]:
    """``reference.sweep_id`` of a sweep_get, checked before any path is built -> (the id or
    None, the body with the reference's other keys, refusal)."""
    reference = body.get("reference")
    if not isinstance(reference, dict) or "sweep_id" not in reference:
        return None, body, None
    ref_sid = reference["sweep_id"]
    if not isinstance(ref_sid, str) or not _SWEEP_ID_RE.fullmatch(ref_sid):
        return None, body, _req("'reference.sweep_id' must be a stored sweep's id (sw_ + 16 hex "
                                "digits)")
    rest = {k: v for k, v in reference.items() if k != "sweep_id"}
    return ref_sid, dict(body, reference=rest), None


def _op_sweep_get(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A stored sweep's rows, paged: ``{name, sweep_id, offset?, limit?, reference?}``; a
    ``reference`` judges every row against that stored row, with no GPU run, and a
    ``reference.sweep_id`` against a row of that other stored sweep of the same artifact."""
    if not isinstance(body, dict):
        return _req("the request body must be a JSON object")
    bad = unknown_keys(body, SWEEP_GET_KEYS, "sweep_get")
    if bad is not None:
        return bad
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    sid = body.get("sweep_id")
    if not isinstance(sid, str) or not _SWEEP_ID_RE.fullmatch(sid):
        return _req("'sweep_id' must be a sweep's id (sw_ + 16 hex digits)")
    offset = body.get("offset", 0)
    limit = body.get("limit", ROWS_DEFAULT)
    for k, v, lo, hi in (("offset", offset, 0, 10 ** 6),
                         ("limit", limit, 1, ROWS_MAX)):
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            return _req(f"'{k}' must be an int in [{lo}, {hi}]")
    ref_sid, body, why = _reference_sweep_id(body)
    if why is not None:
        return why
    if ref_sid == sid:
        ref_sid = None               # a row of the sweep itself: judged as within one sweep
    reference_req, why = sweep_reference.request_reference(body)
    if why is not None:
        return why
    rec, why = _read_record(cfg.workdir, name, sid)
    if why is not None:
        return refuse(404, "request", SWEEP_NOT_FOUND,
                      f"no sweep {sid!r} of {name!r} on this serve ({why})")
    ref_rec = None
    if ref_sid is not None:
        ref_rec, why = _read_record(cfg.workdir, name, ref_sid)
        if why is not None:
            return refuse(404, "request", SWEEP_NOT_FOUND,
                          f"no reference sweep {ref_sid!r} of {name!r} on this serve ({why})",
                          hint=f"an artifact keeps its newest {SWEEPS_KEPT} sweeps, all its "
                               f"kernels together; sweep_list "
                               f"{{name: {json.dumps(name)}}} lists them")
    rows, reference = rec.get("rows") or [], rec.get("reference")
    if reference_req is not None:
        got, why = _rejudged(rec, reference_req, sid, ref_rec, ref_sid)
        if why is not None:
            return why
        reference, rows = got
    page = [sweep_reference.public_row(r) if isinstance(r, dict) else r
            for r in rows[offset:offset + limit]]
    out = {"ok": True, "stage": "done", "sweep_id": sid,
           **{k: rec.get(k) for k in ("name", "function", "plan",
                                      "cubin_sha256", "aggregate")},
           **{k: rec[k] for k in ("dispatches", "gpu_held_ms", "queue_ms", "batch_timing") if k in rec},
           **({"bench_note": rec["bench_note"]} if rec.get("bench_note") else {}),
           **({"axes": rec["axes"]} if isinstance(rec.get("axes"), list) else {}),
           **({"reference": reference} if reference is not None else {}),
           # the boards of all its rows (each row's own `gpu`, which the GPU column shows), the same on
           # every page; the sweep's own reply also counted the original side of a compare, which no
           # row shows, so a reopened compare whose original ran elsewhere names one board fewer
           "gpus": sorted({r["gpu"] for r in rows if isinstance(r, dict)
                           and isinstance(r.get("gpu"), str) and r["gpu"]}),
           "rows": page, "offset": offset, "rows_total": len(rows)}
    if offset + len(page) < len(rows):
        # the next page is judged against the same reference
        asked = reference_req if ref_sid is None else {"sweep_id": ref_sid, **reference_req}
        again = (f", reference: {json.dumps(asked)}" if reference_req is not None
                 else "")
        out["next"] = (f"sweep_get {{name: {json.dumps(name)}, sweep_id: "
                       f"\"{sid}\", offset: {offset + len(page)}{again}}}")
    return 200, out


def _list_entry(sid: str, rec: dict) -> dict:
    """One stored sweep as sweep_list shows it, without its rows. A field an older record lacks
    reads as null."""
    rows, plan, reference, axes = (rec.get(k) for k in ("rows", "plan", "reference", "axes"))
    functions = list(rec["functions"]) if sweep_reference.is_names(rec.get("functions")) else None
    if functions is None and "functions" not in rec and isinstance(rec.get("function"), str):
        functions = [rec["function"]]
    judgeable, why = sweep_reference.record_judgeable(rows)
    return {"sweep_id": sid, "t": sweep_reference.record_time(rec.get("t")),
            "functions": functions,
            "points": len(rec["points"]) if isinstance(rec.get("points"), list) else None,
            "rows_total": len(rows) if isinstance(rows, list) else None,
            "plan": ({"name": plan.get("name"), "hash8": plan.get("hash8")}
                     if isinstance(plan, dict) else None),
            **{k: rec.get(k) for k in ("patch_id", "cubin_sha256", "version_id", "gpu_type",
                                       "dispatches", "aggregate")},
            **({"compare": rec["compare"]} if "compare" in rec else {}),
            "reference": ({k: reference.get(k) for k in ("function", "point", "time_us")}
                          if isinstance(reference, dict) else None),
            "axes": ([ax.get("key") for ax in axes if isinstance(ax, dict)]
                     if isinstance(axes, list) else None),
            "judgeable": judgeable, **({"why": why} if why else {})}


def _op_sweep_list(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """An artifact's stored sweeps, newest first: ``{name, function?, limit?, before?}``. Only
    the page's records are read, and none of their rows is sent: sweep_get opens one. A
    ``function`` filter must parse records to know their kernels, so it parses at most
    max(LIST_SCAN_MIN, limit x 3) of them, and when that stops the scan, ``next`` is where it
    stopped. ``next`` is null only when no record past the page matches."""
    if not isinstance(body, dict):
        return _req("the request body must be a JSON object")
    bad = unknown_keys(body, SWEEP_LIST_KEYS, "sweep_list")
    if bad is not None:
        return bad
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    function, limit, before = body.get("function"), body.get("limit", LIST_DEFAULT), body.get("before")
    if function is not None and (not isinstance(function, str) or not function):
        return _req("'function' must be a kernel's name: only its sweeps are listed")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= LIST_MAX:
        return _req(f"'limit' must be an int in [1, {LIST_MAX}]")
    if before is not None and (not isinstance(before, str) or not _SWEEP_ID_RE.fullmatch(before)):
        return _req("'before' must be a sweep's id (sw_ + 16 hex digits), the 'next' of the "
                    "page before")
    try:
        sweeps_fd = _open_sweeps_dir(cfg.workdir, name)
    except FileNotFoundError:
        sweeps_fd = None             # nothing swept yet
    except OSError as e:
        return refuse(503, "request", SWEEPS_UNREADABLE,
                      "this artifact's sweep folder gave an error "
                      f"({e.strerror or e})")
    scan_max = limit if function is None else max(LIST_SCAN_MIN, limit * 3)
    stored: List[str] = []
    mark: Optional[bool] = False
    page: List[dict] = []
    parsed = 0
    next_sid = None
    try:
        if sweeps_fd is not None:
            try:
                stored = _stored_sweeps(sweeps_fd)
            except OSError as e:
                return refuse(503, "request", SWEEPS_UNREADABLE,
                              "this artifact's sweep folder gave an error "
                              f"({e.strerror or e})")
            try:
                mark = _cap_mark(sweeps_fd)
            except OSError:
                mark = None          # an unreadable mark: as an invalid one (unmarked, and the next
                #                      write cannot mark it either), never a refusal
        newer = stored
        if before is not None:
            if before not in stored:
                return refuse(404, "request", SWEEP_NOT_FOUND,
                              f"no sweep {before!r} of {name!r} on this serve to list from (an "
                              f"artifact keeps its newest {SWEEPS_KEPT}, all its kernels "
                              "together)",
                              hint="list again from the newest, without 'before'")
            newer = stored[stored.index(before) + 1:]
        for i, sid in enumerate(newer):
            if function is None and len(page) == limit:
                next_sid = page[-1]["sweep_id"]   # more records past a full page
                break
            if parsed == scan_max:
                next_sid = newer[i - 1]           # the scan stopped here: list on from it
                break
            parsed += 1
            rec, _why = _read_record_at(sweeps_fd, sid)
            if rec is None:
                if function is None:  # under a filter its kernels are unknown, so it is left out
                    page.append({"sweep_id": sid, "t": None, "unreadable": True})
                continue
            entry = _list_entry(sid, rec)
            if function is not None and function not in (entry["functions"] or ()):
                continue
            if len(page) == limit:
                next_sid = page[-1]["sweep_id"]   # a match past a full page
                break
            page.append(entry)
    finally:
        if sweeps_fd is not None:
            os.close(sweeps_fd)
    # capped: the mark manages the folder. prunes: the next sweep removes a record, by _keep_cap's
    # rule (a marked folder at the cap or past it, or an unmarked one at exactly the cap, which
    # that sweep marks); a folder past the cap with no mark is from before it and keeps them all
    n = len(stored)
    prunes = (mark is True and n >= SWEEPS_KEPT) or (mark is False and n == SWEEPS_KEPT)
    return 200, {"ok": True, "name": name, "sweeps": page, "next": next_sid,
                 "cap": SWEEPS_KEPT, "count": n, "at_cap": n >= SWEEPS_KEPT,
                 "over_cap": n > SWEEPS_KEPT, "capped": mark is True, "prunes": prunes}
