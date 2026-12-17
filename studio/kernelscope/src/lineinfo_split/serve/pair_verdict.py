"""bench_pair's verdict: one dispatch's :class:`serve.pair_ops.PairBatch` judged and
shaped as the reply (docs/SAME_BOARD_COMPARE.md, whose section
numbers the comments cite).

Nothing here reads or writes a file: serve/pair_ops.py stores what :func:`judge`
returns. Each side is read as a single run of it would be (its outputs, its own
expected verdict, its benchmark pooled over the rounds it ran). Under ``outputs:
"same"`` b's round-0 outputs are also judged against a's by name, with b's tolerances
(section 6.2). The timing call is ``timing_verdict.same_dispatch`` over the kept ABBA
rounds, and the gates of section 6.1 sit on top of it: each one that fires leaves the
call null or INCONCLUSIVE and names itself in ``timing.why_code`` and, in words, in
``timing.why``.
"""
from __future__ import annotations

from kerneltools.gpu_catalog import result_gpu_name

import json
import re
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

from . import timing_verdict as tv
from .ledger_ops import input_layers_of
from .pair_ops import SIDES, PairBatch, PairSide, _bounded, _buffers, _canonical, _where

__all__ = ["judge", "text_line", "work_key", "work_key_of", "work_params_differ",
           "work_differs", "clock_report",
           "WORK_DIFFERS_OPT_IN"] + ["PAIR_VOUCH", "vouch_block", "vouch_words"]  # PAIR_VOUCH

# why_code of each gate (section 7, the last table), in the order they are checked
PAIR_GPU_UNKNOWN = "pair_gpu_unknown"
PAIR_TIMING_WITHHELD = "pair_timing_withheld"
PAIR_OUTPUTS_NOT_CORRECT = "pair_outputs_not_correct"
PAIR_OUTPUTS_UNCHECKED = "pair_outputs_unchecked"
PAIR_OUTPUTS_DISAGREE = "pair_outputs_disagree"
PAIR_WORK_DIFFERS = "pair_work_differs"
PAIR_LAUNCHES_DIFFER = "pair_launches_differ"
PAIR_PHASED_DIFFERS = "pair_phased_differs"    # a side phased and the other not, or other phases
PAIR_VOUCH_NOT_RUN = "pair_vouch_not_run"      # PAIR_VOUCH: a vouch the side needed never ran

# ``work: "differs"`` times two sides whose work keys differ (section 12, question 3). It
# may still be dropped, so every line it touches carries the
# marker WORK_DIFFERS_OPT_IN: here, the constants below, the branch in pair_timing and the
# words of pair_work_differs; serve/pair_ops.py's PAIR_KEYS, its check and _KEYS_HINT;
# serve/op_schemas_measure.py's "work" key; serve/mcp_brief.py:_brief_pair's work_caveat.
# Dropping it removes those lines, tests/test_bench_pair_work.py (every test of it lives
# there), its lines in docs/SAME_BOARD_COMPARE.md, and shrinks tools/list.
WORK_DIFFERS_OPT_IN = "differs"
WORK_CAVEAT = ("the two sides do different work ({params} differ), and the request said "
               "work: \"differs\": the call compares two whole-kernel times on one board, "
               "not one task done two ways")
# KernelBox's benchmark.l2_note says a side's time is not a DRAM figure; at one launch per
# sample an L2 effect can then decide the call, as a 3.9 % FASTER that read PARITY at 4 did
L2_CAVEAT = ("side {sides}'s benchmark.l2_note says its time is not a DRAM figure, and with one "
             "launch per sample an L2 effect can decide this {call}: before you keep it, time the "
             "pair again with bench: {{launches: 4}} and also at a [shapes] point whose buffers "
             "are larger than the L2, because chained launches still re-read buffers that fit it")

# ``vouch`` (section 13.2) checks a side's own cubin once more, untimed
# and read back whole, at a check launch in the same dispatch, so a side that has nothing
# to check at the timed size can still count as checked. It may be dropped as work:
# "differs" may, so every line it touches carries the marker PAIR_VOUCH, and `git grep
# PAIR_VOUCH` finds them all: in this module the constants, the vouch section (the sizes,
# the failure kinds, the geometry, vouch_block, the words), the vouch gates and
# _outputs_gates' second return value, and its lines in pair_timing, judge and text_line;
# in serve/pair_ops.py the key and VOUCH_KEYS, VOUCH_CARRIED, the refusal codes, PairVouch,
# the helpers from _vouch_of to _vouch_bytes, and its lines in _inputs_refusal,
# _too_large, _dispatch (the "timed" slicing among them) and _run_row; in serve/ledger_ops.py
# the row's vouch and its read back; serve/runs_ops.py's verdict clause;
# serve/run_outcome.py:pair_outcome's vouch part; serve/mcp_brief.py's vouch keys and bulk
# zones; serve/op_schemas_measure.py's "vouch" key and reply words; the vouch clause of
# serve/mcp_help.py's LOOP; and webui/benchpair.js's vouch lines. Dropping it removes those
# lines, tests/test_bench_pair_vouch.py, the PAIR_VOUCH line of
# tests/test_bench_pair_work.py, sections 13.2 and 13.5 of docs/SAME_BOARD_COMPARE.md, and
# shrinks tools/list.
PAIR_VOUCH = "vouch"
# PAIR_VOUCH: a vouch whose own verdict is one of these makes its side not correct: the
# cubin that was timed gave a wrong answer, or faulted, at the vouch launch
_VOUCH_FAILED = ("fail", "differ", "error")
# PAIR_VOUCH: a vouch item that never gave the kernel's answer (infrastructure, a refusal
# before the launch, a result that could not be read) checked nothing either way
VOUCH_NOT_RUN = "not_run"

# kbox's clock guard and the thermal check: one rule in kerneltools.power, which
# timing_verdict's clock_check and thermal_check shape for a pair and a Compare alike (design
# section 9). A pair only reports them (section 12, question 4).

_GOOD = ("pass", "identical")


def _num(v) -> Optional[float]:
    return tv._num(v)


# ------------------------------------------------------------------ each side

def side_reply(batch: PairBatch, s: str, version_id: Optional[str]) -> dict:
    """Side ``s`` as a single run of it reads its round-0 result: what ran (function,
    version, patch, plan, shape, launch, cubin), its outputs and its own expected
    verdict, and its round-0 benchmark (pooled later)."""
    return _side_payload(batch.sides[s], batch.runs[SIDES.index(s)], version_id)


def _side_payload(p: PairSide, rr, version_id: Optional[str]) -> dict:
    """One exported item and its decoded result, read as a single run of it is."""
    from .run.readback import run_side_payload
    from .run.verdict import attach_output_verdicts, expected_verdict
    from ..json_indent import json_sanitize
    j, req = p.judge, p.request
    lp = p.export.get("launch_plan") if isinstance(p.export.get("launch_plan"), dict) else {}
    side = run_side_payload(rr, j.get("patch_id") or 0, j["meta"], 0)
    out = {"function": req["function"],
           "version_id": req.get("version_id") or version_id,
           **({"measured_from": "look"} if req.get("version_id") else {}),
           "patch_id": p.export.get("patch_id", 0),
           "plan": ({"name": lp.get("name"), "hash8": lp.get("hash8")} if lp.get("hash8")
                    else None),
           "shape": lp.get("shape") or req.get("shape"),
           "launch": dict(side.get("launch") or {}),
           "cubin_sha256": rr.cubin_sha256,
           **{k: p.export[k] for k in ("schedule_verdict", "unverified_schedule") if k in p.export},
           "input_layers": input_layers_of(j.get("launch_from")),
           "params": j["meta"], "outputs": side["outputs"]}
    if side.get("readback_truncated"):
        out["readback_truncated"] = side["readback_truncated"]
    if p.export.get("patch_note"):
        # patch 0 of an inline SASS kernel ran its active patch, which the patch_id alone hides
        out["patch_note"] = p.export["patch_note"]
    if j.get("expected_map"):
        out["expected_verdict"] = expected_verdict(rr, j["meta"], j["args_spec"],
                                                    j["expected_map"])
        attach_output_verdicts(out)
    raw = getattr(rr, "mcp_result", None) or {}
    if isinstance(raw.get("benchmark"), dict):
        out["benchmark"] = dict(raw["benchmark"])
    if isinstance(raw.get("timings"), dict):
        out["worker_timings"] = json_sanitize(raw["timings"])
    return out


def same_outputs(batch: PairBatch, predicate: Optional[dict] = None) -> dict:
    """``outputs: "same"``: b's round-0 outputs judged against a's (section 6.2).

    serve/run/verdict.py:compare_outputs pairs two runs' outputs by position and takes
    one ``meta``, so b's outputs are first put in a's parameter order by name, with b's
    plan tolerances at a's positions and b's judgement marks (a buffer not judged, a
    probe, a measured table) beside a's, so that neither side's unjudged buffer is judged;
    then the compare rule (``compare_outputs`` and ``acceptance.evaluate``) judges them
    as serve/run/verdict.py:judge_run_pair does. A written buffer must come back from
    both sides, while an input only one side read back is not compared, and neither is a
    probe or a measured table on either side, which changes every launch or is the
    board's own (the step-1 precondition, serve/pair_ops.py:_buffers, leaves them out
    too). A request to bench_pair applies no pinned predicate, because a predicate judges
    one function against its reference. ``predicate`` is for the one caller that is
    exactly that, ref_compare (serve/ref_compare_ops.py), whose side a is the function's
    pinned reference: it is the reference's acceptance predicate, as a compare run
    applies it."""
    return same_outputs_of(batch.sides["a"].judge, batch.sides["b"].judge,
                           batch.runs[0], batch.runs[1], predicate=predicate)


def same_outputs_of(ja: dict, jb: dict, ra, rb, predicate: Optional[dict] = None) -> dict:
    """:func:`same_outputs` over any two decoded items and their judge blocks: the timed
    round 0, or the two vouch items (PAIR_VOUCH, section 13.2)."""
    from .. import acceptance
    from .run.verdict import compare_outputs
    from ..json_indent import json_sanitize
    meta_b = jb.get("meta") or []
    at_b = {str(m.get("name")): pi for pi, m in enumerate(meta_b) if isinstance(m, dict)}

    def own(j, pi, mark):
        spec = (j.get("args_spec") or [])
        return bool((j.get("meta") or [])[pi].get(mark)
                    or (pi < len(spec) and isinstance(spec[pi], dict) and spec[pi].get(mark)))
    meta, outs_a, outs, tol, required = [], [], [], {}, []
    omitted = set()
    for pa, m in enumerate(ja["meta"]):
        pb = at_b.get(str(m.get("name"))) if isinstance(m, dict) else None
        mb = meta_b[pb] if pb is not None else {}
        meta.append(dict(m, **{k: mb[k] for k in _JUDGE_MARKS
                               if mb.get(k) and not m.get(k)}))
        oa = ra.outputs[pa] if pa < len(ra.outputs) else None
        ob = rb.outputs[pb] if pb is not None and pb < len(rb.outputs) else None
        if any(own(ja, pa, k) for k in ("probe", "measured")) or (
                pb is not None and any(own(jb, pb, k) for k in ("probe", "measured"))):
            # Track omissions by position. Two missing readbacks alone can
            # also mean a real output was never returned by either side.
            omitted.add(pa)
            oa = ob = None
        outs_a.append(oa)
        outs.append(ob)
        t = (jb.get("tol_by_param") or {}).get(pb) if pb is not None else None
        if t is not None:
            tol[pa] = t
        written = m.get("sig_role", m.get("role")) != "input"
        if (oa is not None and ob is not None) or (written and (oa is not None
                                                                or ob is not None)):
            required.append(m["name"])
    a_view = SimpleNamespace(outputs=outs_a, cubin_sha256=ra.cubin_sha256)
    # KernelBox's verdict over each whole buffer (pair_ops._ask_whole), by b's place, in a's order
    whole_b = getattr(rb, "whole_compare", None) or {}
    whole = {pa: whole_b[at_b[str(m.get("name"))]] for pa, m in enumerate(ja["meta"])
             if isinstance(m, dict) and at_b.get(str(m.get("name"))) in whole_b}
    b_in_a_order = SimpleNamespace(outputs=outs, cubin_sha256=rb.cubin_sha256, whole_compare=whole or None)
    rows = compare_outputs(a_view, b_in_a_order, meta, tol,
                            strict_whole=bool(jb.get("strict_whole")), predicate=predicate)
    rows = [row for row in rows if row["param"] not in omitted]
    verdict = acceptance.evaluate(rows, predicate=predicate, expected_outputs=required)
    return {"mode": "same", "compare": json_sanitize(rows), "verdict": json_sanitize(verdict)}


# the marks that keep a buffer out of an outputs verdict (serve/run/verdict.py:compare_outputs)
_JUDGE_MARKS = ("not_judged", "probe", "measured")


# ------------------------------------------------------------------ the vouch (PAIR_VOUCH)

# The launch keys whose difference between a vouch and its timed launch the words name. The
# grid is named only when the sizes agree, because a check at another size has another grid
# by design (serve/pair_ops.py:VOUCH_CARRIED keeps the side's block and cooperative mode).
_GEOMETRY = ("block", "shmem", "cluster", "cooperative")
# PAIR_VOUCH: the positive evidence that a vouch item's kernel launched and faulted or hung.
# KernelBox's error envelope (studio/kernelbox/python/kernelbox/_run_launch.py:_error_result)
# has no structured launch or stage field, so the evidence is the worker's own CUDA status in
# its words. _DEVICE_NAMED and _DEVICE_STATUS are KernelBox's device-exception rule exactly
# (studio/kernelbox/python/kernelbox/_cuda_hints.py:device_exception: cuda.h 13.4 codes 700,
# 710 and 714 to 719, their names and cudaGetErrorString strings), ported because it is no
# declared surface, and nothing suppresses them: a vouch item runs a cubin already built, so
# none of its text is compiler output. A hang is evidence too (_HANG: 702 and
# the per-launch watchdog's words).
_DEVICE_CODES = (700, 710, 714, 715, 716, 717, 718, 719)
_DEVICE_NAMED = re.compile(
    r"\bCUDA_ERROR_(?:ILLEGAL_ADDRESS|ASSERT|HARDWARE_STACK_ERROR"
    r"|ILLEGAL_INSTRUCTION|MISALIGNED_ADDRESS|INVALID_ADDRESS_SPACE"
    r"|INVALID_PC|LAUNCH_FAILED)\b"
    r"|\bcudaError(?:IllegalAddress|Assert|HardwareStackError"
    r"|IllegalInstruction|MisalignedAddress|InvalidAddressSpace|InvalidPc"
    r"|LaunchFailure)\b"
    r"|an illegal memory access was encountered|\bmisaligned address\b"
    r"|an illegal instruction was encountered|\bhardware stack error\b"
    r"|invalid program counter|device-side assert triggered"
    r"|unspecified launch failure")
_DEVICE_STATUS = re.compile(
    r"\b(?:status|CUresult|cudaError(?:_t)?|CUDA\s+error)\s*[:=]?\s*\(?("
    + "|".join(str(c) for c in _DEVICE_CODES) + r")\b", re.IGNORECASE)
_HANG = re.compile(
    r"\bCUDA_ERROR_LAUNCH_TIMEOUT\b|\bcudaErrorLaunchTimeout\b|\bKernel execution timed out\b"
    r"|the kernel raised a device exception"
    r"|\b(?:status|CUresult|cudaError(?:_t)?|CUDA\s+error)\s*[:=]?\s*\(?702\b", re.IGNORECASE)


def _device_exception(text) -> bool:                        # PAIR_VOUCH
    """KernelBox's device_exception, as it reads one text."""
    return isinstance(text, str) and bool(text) and bool(
        _DEVICE_NAMED.search(text) or _DEVICE_STATUS.search(text))


def _written_sizes(p: PairSide) -> List[list]:              # PAIR_VOUCH
    """``[[name, count]]`` of each buffer one item's kernel writes, in parameter order."""
    return [[n, x["count"]] for n, x in sorted(_buffers(p.judge, p.item).items(),
                                               key=lambda kv: kv[1]["param"])
            if x["written"]]


def _size_words(sizes) -> str:                              # PAIR_VOUCH
    """``out: 8 elements`` for the first two written buffers, and how many more."""
    sizes = [x for x in sizes or () if isinstance(x, (list, tuple)) and len(x) == 2]
    words = ", ".join(f"{_bounded(n, 32)}: {c:,} elements" if isinstance(c, int)
                      else f"{_bounded(n, 32)}" for n, c in sizes[:2])
    if len(sizes) > 2:
        words += f" and {len(sizes) - 2} more"
    return words


def _worker_words(rr) -> str:                               # PAIR_VOUCH
    """A failed item's own words: the worker's, without the hint a run adds for a person
    who reads one failed run (which guesses at a fault)."""
    d = getattr(rr, "detail", None) if isinstance(getattr(rr, "detail", None), dict) else {}
    return str(d.get("worker_error") or getattr(rr, "reason", None) or "no reason given")[:160]


def _not_run_why(rr, res) -> Optional[str]:                 # PAIR_VOUCH
    """Why a failed vouch item never gave the kernel's own answer, or None when it did.

    The kernel is blamed only on positive evidence that it launched and faulted or hung
    (:func:`_kernel_faulted`), and every other failure is ``not_run``, so a stage the
    worker failed before the launch (a seed the staging store dropped, a refused item)
    never reads as a wrong answer. KernelBox's infrastructure mark
    (``error_code`` or ``retryable``,
    studio/kernelbox/python/kernelbox/_worker_ipc.py:infra_error_fields) and a result that
    answered with outputs but failed to decode (a short readback) say so in words."""
    from ..mcp_result import reads_outputs
    reason = _worker_words(rr)
    if not isinstance(res, dict):
        return "no result came back for it"
    if res.get("error_code") or res.get("retryable") is True:
        return f"the worker could not run it ({res.get('error_code') or 'retryable'}: {reason})"
    if reads_outputs(res):
        return f"its readback came back short or could not be decoded ({reason})"
    if _kernel_faulted(res, rr):
        return None
    return f"the worker reported no sign that the kernel launched and faulted ({reason})"


def _readable_wrong(p: PairSide, res) -> Optional[str]:   # PAIR_VOUCH
    """Positive evidence of a wrong answer in a result that answered with outputs but
    could not be decoded whole (a short readback), or None: the worker's own compare
    found elements beyond tolerance, or an element that did come back is not the one
    expected. Only a short readback whose readable elements all match never ran."""
    import base64
    import zlib
    from types import SimpleNamespace
    import numpy as np
    from ..mcp_result import reads_outputs
    from ..mcp_seeds import _ELEM_SPEC, _f32_from_bf16_bits
    from .run.verdict import host_expected_verdict
    if not isinstance(res, dict) or not reads_outputs(res):
        return None
    cmp_ = res.get("compare")
    if isinstance(cmp_, dict) and isinstance(cmp_.get("outputs"), list):
        bad = sum(int(o.get("failed_elements") or 0) for o in cmp_["outputs"]
                  if isinstance(o, dict) and o.get("ok") is False)
        if bad > 0:
            return f"the worker's compare found {bad} element(s) beyond tolerance"
    j = p.judge
    index = (j.get("ctx") or {}).get("out_index") or {}
    outs = res.get("outputs") if isinstance(res.get("outputs"), list) else []
    for pi, ex in (j.get("expected_map") or {}).items():
        a = (j.get("args_spec") or [])[pi] if pi < len(j.get("args_spec") or []) else {}
        oi = index.get(pi)
        if (not isinstance(ex, dict) or not ex.get("bytes") or a.get("pack")
                or not isinstance(oi, int) or isinstance(oi, bool) or not 0 <= oi < len(outs)):
            continue
        entry = outs[oi] if isinstance(outs[oi], dict) else {}
        if entry.get("encoding") != "zlib+b64" or not isinstance(entry.get("data"), str):
            continue
        try:
            raw = zlib.decompress(base64.b64decode(entry["data"]))
            if a.get("elem") == "bf16":
                vals = _f32_from_bf16_bits(np.frombuffer(raw[:len(raw) // 2 * 2], np.uint16))
            else:
                dt = _ELEM_SPEC[a.get("elem")][1]
                vals = np.frombuffer(raw[:len(raw) // np.dtype(dt).itemsize
                                         * np.dtype(dt).itemsize], dt)
        except (ValueError, KeyError, zlib.error):
            continue
        if not len(vals):
            continue
        got = host_expected_verdict(
            SimpleNamespace(outputs=[None] * pi + [{"values": vals.tolist()}]), pi, a, ex)
        if got.get("pass") is False and got.get("n_bad"):
            name = (j.get("meta") or [{}] * (pi + 1))[pi].get("name")
            return (f"{got['n_bad']} of the {len(vals)} element(s) of {name} that came back "
                    "are not the expected ones")
    return None


def _kernel_faulted(res: dict, rr) -> bool:                 # PAIR_VOUCH
    """Positive evidence that the kernel itself launched and faulted or hung: a device
    exception by KernelBox's own rule (:func:`_device_exception`) or a hang (:data:`_HANG`)
    in the worker's words, the per-launch watchdog's own error type, or a captured GPU
    core or a hang's salvage attached to the result."""
    if str(res.get("error_type") or "") == "WorkerTimeoutError":
        return True
    core = res.get("coredump")
    if (isinstance(core, dict) and core.get("captured")) or isinstance(res.get("salvage"), dict):
        return True
    err = res.get("error")
    detail = getattr(rr, "detail", None) if isinstance(getattr(rr, "detail", None), dict) else {}
    texts = [err.get("message") if isinstance(err, dict) else err, detail.get("worker_error")]
    return any(_device_exception(t) or (isinstance(t, str) and _HANG.search(t)) for t in texts)


def _geometry_differs(vouch_launch, timed_launch, same_sizes: bool) -> Optional[dict]:  # PAIR_VOUCH
    """``{key: [vouch, timed]}`` of the launch keys where a vouch launched otherwise than
    its timed launch, or None."""
    if not isinstance(vouch_launch, dict) or not isinstance(timed_launch, dict):
        return None

    def norm(launch, k):
        x = launch.get(k)
        return (bool(x) if k == "cooperative" else int(x or 0) if k == "shmem"
                else list(x) if isinstance(x, (list, tuple)) else x)
    keys = _GEOMETRY + (("grid",) if same_sizes else ())
    out = {k: [norm(vouch_launch, k), norm(timed_launch, k)] for k in keys
           if norm(vouch_launch, k) != norm(timed_launch, k)}
    return out or None


def _vouch_side(p: PairSide, rr, res, echo: Optional[str], version_id: Optional[str],
                unproven: Optional[str] = None,
                echoes: Tuple[int, int] = (0, 0)) -> dict:  # PAIR_VOUCH
    """One side's vouch as the reply carries it: where it ran (plan with its hash8, and
    shape), whether the worker echoed its cubin (the refusals already hold it to the
    timed side's ``cubin_sha256``), the sizes it judged, and its own verdict as a single
    run of it reads: ``error`` when the kernel faulted, ``not_run`` when the item never
    gave the kernel's answer (:func:`_not_run_why`). It is kept small, because the
    reply's standard detail fits 8 KiB."""
    from . import run_outcome
    lp = p.export.get("launch_plan") if isinstance(p.export.get("launch_plan"), dict) else {}
    out = {k: v for k, v in (
        ("plan", {"name": lp.get("name"), "hash8": lp.get("hash8")} if lp.get("hash8")
         else None),
        ("shape", lp.get("shape") or p.request.get("shape")),
        # every item of the side echoed the cubin it loaded, and how many of them did
        ("echoed", bool(echoes[1]) and echoes[0] == echoes[1]), ("echoes", list(echoes)),
        ("sizes", _written_sizes(p)),
        ("default_launch", True if isinstance(p.export.get("default_launch"), dict)
         else None)) if v is not None}
    if unproven:
        # nothing shows it ran the timed cubin, so whatever it answered checked nothing
        out["outcome"] = {"state": "not_run", "note": f"it ran, but {unproven}"[:300]}
        return out
    if rr is None or not getattr(rr, "ok", False):
        wrong = _readable_wrong(p, res)
        if wrong is not None:
            # a wrong element is a wrong answer however short the readback
            out["outcome"] = {"state": "fail", "note": wrong}
            return out
        why = _not_run_why(rr, res)
        out["outcome"] = ({"state": "not_run", "note": why} if why else
                          {"state": "error", "note": _worker_words(rr)})
        return out
    side = _side_payload(p, rr, version_id)
    o = run_outcome.outcome({"ok": True, "runner": "kbox-mcp", "outputs": side["outputs"],
                             "expected_verdict": side.get("expected_verdict")}) or {
        "state": "none"}
    out["outcome"] = {k: o[k] for k in ("state", "worst", "note") if o.get(k) is not None}
    return out


def vouch_block(batch: PairBatch, version_id: Optional[str]) -> Optional[dict]:  # PAIR_VOUCH
    """``reply.vouch`` (section 13.2), or None for a pair with no vouch: each vouching
    side's vouch and, under ``outputs: "same"``, b's vouch outputs judged against a's
    (``same``, ``not_run`` when either item gave no answer, with the reasons of a verdict
    that could not judge). Each side's ``state`` is what its vouch says of it: its own
    verdict, or under ``"same"`` the comparison's unless its own item faulted or did not
    run, so a fault stays on the side that faulted."""
    from . import run_outcome
    if not batch.vouch:
        return None
    out: dict = {"mode": batch.outputs}
    for s, v in batch.vouch.items():
        out[s] = _vouch_side(v.side, v.run, v.result, v.echo, version_id, v.unproven, v.echoes)
        # the timed item's sizes beside the vouch's, so the words can say both
        out[s]["timed_sizes"] = _written_sizes(batch.sides[s])
        if getattr(v.run, "ok", False):
            geo = _geometry_differs(getattr(v.run, "launch", None),
                                    getattr(batch.runs[SIDES.index(s)], "launch", None),
                                    out[s]["sizes"] == out[s]["timed_sizes"])
            if geo:
                out[s]["geometry"] = geo
    if batch.outputs == "same":
        ra, rb = batch.vouch["a"].run, batch.vouch["b"].run
        if getattr(ra, "ok", False) and getattr(rb, "ok", False):
            got = same_outputs_of(batch.vouch["a"].side.judge, batch.vouch["b"].side.judge,
                                  ra, rb)
            o = run_outcome.outcome({"ok": True, "runner": "kbox-mcp", "mode": "compare",
                                     "run": {"compare": got["compare"]},
                                     "verdict": got["verdict"], "patched": {}}) or {
                "state": "none"}
            beyond = [r["name"] for r in got["compare"] if isinstance(r, dict)
                      and r.get("role") != "input" and not r.get("not_judged")
                      and r.get("within_tol") is False]
            out["same"] = o["state"]
            if beyond:
                out["differ"] = beyond
            reasons = (got["verdict"] or {}).get("reasons") or []
            if o["state"] not in _GOOD and reasons:
                out["why"] = str(reasons[0])[:200]
        else:
            # the comparison never happened: the side whose item failed says why
            out["same"] = "not_run"
    for s in batch.vouch:
        own = out[s]["outcome"]["state"]
        if batch.outputs == "each" or own in _VOUCH_FAILED + (VOUCH_NOT_RUN,):
            out[s]["state"] = own
        elif out["same"] in _GOOD:
            out[s]["state"] = out["same"]
        else:
            # b's vouch outputs differ from a's (a wrong answer), or the comparison could not
            # judge them, so the check the request asked for did not complete
            out[s]["state"] = "fail" if out.get("differ") else VOUCH_NOT_RUN
    return out


def vouch_words(reply: dict, s: str) -> Optional[str]:     # PAIR_VOUCH
    """The words for side ``s`` alone, when its vouch counted (a ledger row's
    ``vouch.words``): where it was checked, and that it was not the timed launch."""
    v = reply.get("vouch") if isinstance(reply.get("vouch"), dict) else {}
    if s not in ((reply.get("timing") or {}).get("vouched") or ()):
        return None
    return _vouch_phrase(reply, [s] if v.get("mode") == "each" else list(SIDES))


# PAIR_VOUCH: the vouch words stay under this, so no reader cuts them: the standard reply
# keeps a caveat to 1,200 characters (serve/mcp_brief.py:NOTE_STR_MAX), and the brief and
# ledger keep it whole.
VOUCH_WORDS_MAX = 1000


def _vouch_phrase(reply: dict, sides: list, *, short: bool = False) -> str:  # PAIR_VOUCH
    """The words that say where a vouch checked ``sides`` and that it was not the timed
    launch, e.g. "b's outputs were checked at plan check (out: 8 elements) by the same
    cubin, untimed, in this dispatch, not at the timed shape big (out: 256 elements)".
    They say "as exported (the worker did not echo it)" when the worker echoed no cubin,
    and name any launch key the vouch set otherwise than the timed launch. ``short`` (the
    text line, which says "at the timed launch" before them) leaves out how and the timed
    place. Names are bounded (``_bounded``), and words past :data:`VOUCH_WORDS_MAX` drop the
    sizes, so the whole sentence always fits."""
    out = _vouch_sentence(reply, sides, short=short, sizes=True)
    return out if len(out) <= VOUCH_WORDS_MAX else _vouch_sentence(reply, sides, short=short,
                                                                    sizes=False)


def _dims(x) -> str:                                     # PAIR_VOUCH
    if isinstance(x, list):
        return "x".join(str(d) for d in x)
    return ("on" if x else "off") if isinstance(x, bool) else str(x)


def _vouch_sentence(reply: dict, sides: list, *, short: bool,
                    sizes: bool) -> str:                    # PAIR_VOUCH
    v = reply.get("vouch") or {}
    same = v.get("mode") == "same"
    sides = list(SIDES) if same else list(sides)

    def place(where, size):
        return where + (f" ({size})" if size and sizes else "")
    vouch_at = {s: (_where((v.get(s) or {}).get("plan"), (v.get(s) or {}).get("shape")),
                    _size_words((v.get(s) or {}).get("sizes"))) for s in sides}
    timed_at = {s: (_where((reply.get(s) or {}).get("plan"), (reply.get(s) or {}).get("shape")),
                    _size_words((v.get(s) or {}).get("timed_sizes"))) for s in sides}

    def both(at, keep_size=True):
        got = {s: place(at[s][0], at[s][1] if keep_size else "") for s in sides}
        if len(set(got.values())) == 1:
            return got[sides[0]]
        return " and ".join(f"{got[s]} on {s}" for s in sides)
    who = ("b's outputs were compared with a's" if same else
           " and ".join(f"{s}'s" for s in sides) + " outputs were checked")
    geo = "; ".join(f"{s}'s vouch launched with {k} {_dims(x[0])} where the timed launch used "
                    f"{_dims(x[1])}" for s in sides
                    for k, x in ((v.get(s) or {}).get("geometry") or {}).items())
    geo = f" ({geo})" if geo else ""
    if short:
        return f"{who} at {both(vouch_at)}{geo}"
    # what was verified: the worker's echo, or else (a vouch only counts then when the batch as
    # sent carries one blob for it and its timed items) the sha256 compared as sent
    many = len(sides) > 1
    n = sum(((v.get(s) or {}).get("echoes") or [0, 0])[0] for s in sides)
    m = sum(((v.get(s) or {}).get("echoes") or [0, 0])[1] for s in sides)
    if all((v.get(s) or {}).get("echoed") for s in sides):
        cubin = f"the same cubin{'s' if many else ''}"
    else:
        echo_words = ((f"the worker did not echo {'their hashes' if many else 'its hash'}")
                      if not n else f"the worker echoed {'them' if many else 'it'} for {n} of "
                                    f"{m} items")
        cubin = (f"the same exported cubin{'s' if many else ''} as the timed items "
                 + ("(one blob per side in this dispatch, each sha256 compared as sent; "
                    if many else "(one blob in this dispatch, its sha256 compared as sent; ")
                 + echo_words + ")")
    if all(vouch_at[s] == timed_at[s] for s in sides):
        return (f"{who} at {both(vouch_at)} by {cubin} in an untimed item read back whole, not "
                f"in the timed items themselves{geo}")
    return (f"{who} at {both(vouch_at)} by {cubin}, untimed, in this dispatch, not at the "
            f"timed {both(timed_at)}{geo}")


# ------------------------------------------------------------------ the same work

def work_key(side: PairSide) -> Dict[str, dict]:
    """What one side computes, by parameter name (section 6.1): each buffer's element
    type, count, role, starting fill and placement (``place``, only when the plan sets one),
    and each scalar's value.

    timing_verdict.launch_key alone is not enough: it lists buffer counts and scalar
    values by position and leaves out element types, roles and fills, so every ledger
    row carries this key too, as ``launch.work`` (a single run's from ``work_key`` in
    its reply, a pair's rows each side's). Every buffer's fill counts, outputs too,
    because a kernel may read a buffer it writes. Fills compare as :func:`_same_fill`
    says, and a fill whose recipe does not read never matches the other side's. Values
    compare as JSON reads them (:func:`_same_value`), and the key is exact in JSON
    (:func:`_exact`), so the web UI's twin (webui/pairloop.js) can compare it too."""
    return work_key_of(side.judge, side.item, side.name)


def work_key_of(judge: dict, item: Optional[dict] = None, who: str = "run"
                ) -> Dict[str, dict]:
    """:func:`work_key` of one launch from its judge block (``args_spec`` and ``meta``)
    and, where it was dispatched, its item, whose wire seeds name a buffer's bytes; a
    fill that cannot be identified reads as unproven by ``who``. A scalar the worker
    supplies (``gpu_id``, ``num_gpu``) is keyed by that plan spelling, because its
    placeholder value is not what the kernel receives."""
    j = judge
    bufs = _buffers(j, item or {})
    names = [str(m.get("name")) if isinstance(m, dict) else None for m in j.get("meta") or []]
    out: Dict[str, dict] = {}
    for pi, (a, m) in enumerate(zip(j.get("args_spec") or [], j.get("meta") or [])):
        if not isinstance(a, dict) or not isinstance(m, dict):
            continue
        name = str(m.get("name"))
        if a.get("kind") == "buffer":
            try:
                fill = _fill_ids(a, pi, (bufs.get(name) or {}).get("seed"), names)
            except (ValueError, KeyError, TypeError):
                fill = {"unproven": who}
            out[name] = {"kind": "buffer", "elem": a.get("elem"), "count": a.get("count"),
                         "role": m.get("sig_role", m.get("role")), "fill": fill,
                         # where the buffer lives changes the kernel's time
                         **({"place": a["place"]} if a.get("place") else {})}
        elif a.get("kind") == "scalar":
            supplied = next((k for k in ("gpu_id", "num_gpu") if a.get(k)), None)
            out[name] = {"kind": "scalar", "elem": m.get("elem") or a.get("ctype"),
                         "value": {supplied: True} if supplied
                         else _canonical(a.get("value"))}
        else:
            out[name] = {"kind": a.get("kind"), "spec": _canonical(
                {k: v for k, v in a.items() if not isinstance(v, (bytes, bytearray))})}
    return _exact(out)


#: the largest whole number every JSON reader holds exactly (a double's 53-bit mantissa)
_EXACT_INT = 2 ** 53 - 1


def _exact(v):
    """``v`` with each whole number past :data:`_EXACT_INT` spelled ``["int", digits]``,
    beside _canonical's ``["float", hex]``. The web UI reads JSON into doubles, which round
    such a number, so two u64 fills one apart would read alike there."""
    if isinstance(v, dict):
        return {k: _exact(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_exact(x) for x in v]
    if isinstance(v, int) and not isinstance(v, bool) and abs(v) > _EXACT_INT:
        return ["int", str(v)]
    return v


def _table_recipe(a: dict, names: list) -> dict:
    """A measured table's recipe: what the worker measures on the run's own buffers, which
    is the table kind and, for a page_side table, its target parameter by name and its
    labels as the plan states them. Its bytes have no identity before the run."""
    from .. import page_side as _ps
    r = {"pattern": a["init"], "elem": a.get("elem"), "count": a.get("count")}
    if a["init"] == _ps.PAGE_SIDE:
        t = a.get("page_side_of")
        if isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < len(names) \
                or names[t] is None:
            raise ValueError(f"page_side_of {t!r} names no parameter")
        r["of"] = names[t]
        if a.get("page_side_labels") is not None:
            r["labels"] = a["page_side_labels"]
    return _canonical(r)


def _fill_ids(a: dict, pi: int, seed, names: list = ()) -> dict:
    """``{bytes, recipe}``: the digest of a buffer's starting bytes where the wire seed or
    the host names them, and the resolved wire recipe of a pattern fill (pattern, seed,
    salt where it changes the bytes, and parameters, as the worker expands it); either
    may be None. A pack member has no wire seed of its own, so it has only its recipe,
    and a measured table has only :func:`_table_recipe` (``names``: the parameter names)."""
    import hashlib
    from .. import page_side as _ps
    from ..abi import ELEM_BYTES
    from ..mcp_seeds import _recipe_for, _seed_bytes_unchecked, _zeros_sha256
    from ..seed_policy import SALT_FREE_PATTERNS
    from .pair_ops import _seed_identity
    if _ps.is_table(a):
        return {"bytes": None, "recipe": _table_recipe(a, list(names))}
    nbytes = int(a.get("count") or 0) * ELEM_BYTES.get(a.get("elem"), 8)
    # an sm_side map's bytes are the host's: a map measured in place replaced the one sent
    # (smside_ops.adopt), and the kernel read it
    got = {} if a.get("measured_on") else (_seed_identity(seed, nbytes) or {})
    byts = ("sha256:" + _zeros_sha256(nbytes)) if "zeros" in got else got.get("digest")
    init = a.get("init", "zero")
    recipe = None
    if init == "bytes":
        if byts is None:
            byts = "sha256:" + hashlib.sha256(_seed_bytes_unchecked(a, pi)).hexdigest()
    else:
        r = dict(_recipe_for(a, pi) or {})
        if r:
            if init in SALT_FREE_PATTERNS:
                r.pop("salt", None)
            recipe = _canonical(r)
    return {"bytes": byts, "recipe": recipe}


def _same_fill(x: dict, y: dict) -> bool:
    """Do two buffers start from the same bytes? Two digests of one algorithm decide; else
    two recipes do, so a packed buffer (a recipe only) and its unpacked twin (a digest and
    a recipe) compare, and a literal array matches the fill that sent the
    same bytes. Anything else is not proven alike."""
    if x.get("unproven") or y.get("unproven"):
        return False
    bx, by = x.get("bytes"), y.get("bytes")
    if bx and by and (bx == by or bx.partition(":")[0] == by.partition(":")[0]):
        return bx == by
    if x.get("recipe") is not None and y.get("recipe") is not None:
        return _same_value(x["recipe"], y["recipe"])
    return False


def _same_value(x, y) -> bool:
    """Two key values alike as JSON has them, type included (true is not 1), which is how
    webui/pairloop.js compares them, so the page and the ledger never disagree."""
    return json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)


def _same_param(x: Optional[dict], y: Optional[dict]) -> bool:
    if x is None or y is None:
        return x is y
    if set(x) != set(y) or any(not _same_value(x[k], y[k]) for k in x if k != "fill"):
        return False
    return "fill" not in x or _same_fill(x["fill"], y["fill"])


def _what_differs(x: Optional[dict], y: Optional[dict]) -> str:
    if x is None:
        return "only b has it"
    if y is None:
        return "only a has it"
    words = []
    for k in ("kind", "elem", "count", "role", "value", "place"):
        if not _same_value(x.get(k), y.get(k)):
            words.append(f"{k} {x.get(k)} vs {y.get(k)}")
    if "fill" in x and "fill" in y and not _same_fill(x["fill"], y["fill"]):
        words.append("its starting fill")
    if not _same_value(x.get("spec"), y.get("spec")):
        words.append("its description")
    return ", ".join(words)


def work_params_differ(ka: Dict[str, dict], kb: Dict[str, dict]) -> List[str]:
    """The parameters whose work keys differ between two keys, in a's parameter order,
    then b's own; [] when both do the same work."""
    names = list(ka) + [n for n in kb if n not in ka]
    return [n for n in names if not _same_param(ka.get(n), kb.get(n))]


def work_differs(batch: PairBatch) -> List[dict]:
    """``[{param, what}]``: the parameters whose work keys differ between the sides, in
    a's parameter order, then b's own; [] when both sides do the same work."""
    ka, kb = work_key(batch.sides["a"]), work_key(batch.sides["b"])
    return [{"param": n, "what": _what_differs(ka.get(n), kb.get(n))}
            for n in work_params_differ(ka, kb)]


def _chained(batch: PairBatch) -> Dict[str, dict]:
    """Each side's launches per sample, by round, over every item that was timed. A phased
    item counts as its phased subject (timing_verdict.phased_subject) instead: its launches
    always run back to back and the pilot sets their count from the kernel's speed, so two
    sides' counts differ by design, while their echoed settings must match (design section
    8.3)."""
    out: Dict[str, dict] = {s: {} for s in SIDES}
    for (s, k), res in zip(batch.layout, batch.results):
        b = res.get("benchmark") if isinstance(res, dict) else None
        ph = tv.phased_subject(b)
        if ph != "off":
            out[s][k] = ph
            continue
        lps = b.get("launches_per_sample") if isinstance(b, dict) else None
        if isinstance(lps, int) and not isinstance(lps, bool):
            out[s][k] = lps
    return out


def launches_differ_why(chaining: str) -> str:
    """Why sides that chained other launch counts (``chaining``, as :func:`chaining_differs`
    says them) get no call."""
    return (f"the sides chained different launches per sample ({chaining}), and a "
            "chained launch starts from the previous launch's L2 state, so the two "
            "times are not alike; set a fixed bench.launches (e.g. bench: "
            "{launches: 1})")


def chaining_differs(chained: Dict[str, dict]) -> Optional[str]:
    """Words for sides that chained other launch counts, round by round (a round compares
    a's time with b's, so the counts must match within each one), else None."""
    a, b = chained["a"], chained["b"]
    rounds = [k for k in sorted(set(a) & set(b)) if a[k] != b[k]]
    if rounds:
        return ", ".join(f"round {k}: a {a[k]}, b {b[k]}" for k in rounds)
    if a and b and set(a.values()) != set(b.values()):
        return f"a {sorted(set(a.values()), key=str)}, b {sorted(set(b.values()), key=str)}"
    return None


def _phased_in(chained: Dict[str, dict]) -> bool:
    """Whether any timed item of either side was phased (its value a phased subject)."""
    return any(isinstance(v, str) for side in chained.values() for v in side.values())


# ------------------------------------------------------------------ the clocks

def clock_report(batch: PairBatch) -> dict:
    """Each side's SM clock before and after each of its rounds, the arms' medians and,
    by kbox's clock guard rule (kerneltools.power.clock_rule), whether they ran more than
    2 % apart. Read from the dispatch's own results, aligned by round index; a vouch item
    is untimed, so it is no round."""
    return tv.clock_check(tv.align_rounds(
        ((s, k, res.get("benchmark") if isinstance(res, dict) else None)
         for (s, k), res in zip(batch.layout, batch.results)), SIDES), SIDES)


# ------------------------------------------------------------------ the call

def _vouch_where(vs: dict) -> str:                      # PAIR_VOUCH
    return _where((vs or {}).get("plan"), (vs or {}).get("shape"))


def _vouch_failures(vouch: Optional[dict], bad_sides: set) -> list:  # PAIR_VOUCH
    """A vouch whose kernel faulted or gave a wrong answer makes its side not correct,
    because the cubin that was timed did so at the vouch launch; under ``"same"``, b's
    vouch outputs differing from a's do the same for the pair. A vouch item that never
    gave the kernel's answer (``not_run``) is no finding."""
    if not vouch:
        return []
    gates = []
    for s in SIDES:
        vs = vouch.get(s) or {}
        own = vs.get("outcome") or {}
        if s in bad_sides or own.get("state") not in _VOUCH_FAILED:
            continue
        fault = own["state"] == "error"
        gates.append((PAIR_OUTPUTS_NOT_CORRECT,
                      f"side {s}'s vouch at {_vouch_where(vs)} "
                      + ("faulted" if fault else f"is {own['state']}")
                      + (f" ({own['note']})" if own.get("note") else "")
                      + (": the cubin that was timed faulted there" if fault else
                         ": the cubin that was timed gave a wrong answer there")
                      + ", so its time is no win and no baseline", "INCONCLUSIVE"))
    if vouch.get("mode") == "same" and vouch.get("differ"):
        gates.append((PAIR_OUTPUTS_NOT_CORRECT,
                      f"outputs \"same\" at the vouch launch ({_vouch_where(vouch.get('b'))}): "
                      f"b's outputs differ from a's ({', '.join(vouch['differ'])}), so the "
                      "cubins that were timed disagree there", "INCONCLUSIVE"))
    return gates


def _vouch_note(vouch: Optional[dict], s: Optional[str] = None) -> str:  # PAIR_VOUCH
    """Why a vouch did not count, beside an unchecked gate's words."""
    if not vouch:
        return ""
    if s is None:
        st, why = vouch.get("same"), vouch.get("why")
        return (f"; its vouch at {_vouch_where(vouch.get('b'))} could not judge either "
                f"(state {st}" + (f": {why}" if why else "") + ")")
    if not isinstance(vouch.get(s), dict):
        return ""                       # a one-sided vouch: this side had none
    vs = vouch[s]
    return f"; side {s}'s vouch at {_vouch_where(vs)} is {vs.get('state')}"


def _incomplete_words(vouch: dict, sides: list) -> str:    # PAIR_VOUCH
    """What did not complete in each of these sides' vouches, in words."""
    def what(s):
        vs = vouch.get(s) or {}
        own = vs.get("outcome") or {}
        if own.get("state") == VOUCH_NOT_RUN:
            return own.get("note") or "it did not run"
        if vouch.get("mode") == "same":
            return (f"outputs \"same\" could not judge b against a there (state {vouch.get('same')}"
                    + (f": {vouch['why']}" if vouch.get("why") else "") + ")")
        return (f"its check is {own.get('state')}"
                + (f" ({own['note']})" if own.get("note") else ""))
    return "; ".join(f"{s} at {_vouch_where(vouch.get(s))}: {what(s)}" for s in sides)


# PAIR_VOUCH: the second return value is the sides a vouch made checked
def _outputs_gates(reply: dict, withheld: bool) -> Tuple[list, list]:
    """The checked-outputs gate (section 6.1) -> ``([(why_code, why, call)], vouched)``.

    A side whose only fault is a withheld timing (its state ``unverified`` with a
    ``timing withheld`` note) is the withheld gate's, not this one's. With a vouch
    (PAIR_VOUCH, section 13.2), every vouch the request asked for must pass for the pair
    to make a call: one whose kernel faulted or gave a wrong answer fails its side
    (``pair_outputs_not_correct``), and one that did not complete for any reason holds the
    call (``pair_vouch_not_run``) whether or not its side needed it, leaving the rows as
    their own checks left them. A side that is only ``ran`` under ``"each"`` counts as
    checked when its vouch passed, and so does a ``"same"`` comparison that could not
    judge when the vouch comparison passed; ``vouched`` lists those sides. A vouch never
    overrides a finding (a side failing its own checks, b disagreeing with a)."""
    out_block = reply.get("outputs") or {}
    vouch = reply.get("vouch") if isinstance(reply.get("vouch"), dict) else None  # PAIR_VOUCH
    gates, vouched, bad_sides = [], [], set()
    for s in SIDES:
        o = (reply.get(s) or {}).get("outcome") or {}
        st = o.get("state")
        if st in _GOOD or st == "ran":
            continue
        if withheld and st == "unverified" and str(o.get("note") or "").startswith(
                "timing withheld"):
            continue
        bad_sides.add(s)
        gates.append((PAIR_OUTPUTS_NOT_CORRECT,
                      f"side {s}'s outputs are {st}"
                      + (f" ({o['note']})" if o.get("note") else "")
                      + ", so its time is no win and no baseline", "INCONCLUSIVE"))
    disagree = None
    if out_block.get("mode") == "same":
        st = out_block.get("same")
        # b disagrees with a only where a judged buffer is out of tolerance; a verdict that
        # failed with none (it compared nothing, or not all of it) checked nothing
        from .run_outcome import same_beyond
        beyond = same_beyond(out_block)
        if st in ("fail", "differ") and beyond:
            disagree = (PAIR_OUTPUTS_DISAGREE,
                        "outputs: \"same\" and b's outputs differ from a's"
                        + (f" (worst: {(reply.get('outcome') or {}).get('worst')})"
                           if (reply.get("outcome") or {}).get("worst") else ""),
                        "INCONCLUSIVE")
            gates.append(disagree)
    gates += _vouch_failures(vouch, bad_sides)       # PAIR_VOUCH
    # PAIR_VOUCH: every vouch the request asked for must pass; one that did not complete
    # (did not run, read back short, could not judge) holds the call
    incomplete = [s for s in SIDES if vouch and isinstance(vouch.get(s), dict)
                  and vouch[s].get("state") not in _GOOD + _VOUCH_FAILED]
    if incomplete:
        gates.append((PAIR_VOUCH_NOT_RUN,
                      "the vouch the request asked for did not complete on side "
                      f"{' and '.join(incomplete)} ({_incomplete_words(vouch, incomplete)}), "
                      "so the pair has no call; run the pair again", "INCONCLUSIVE"))
    if out_block.get("mode") == "same":
        st = out_block.get("same")
        reasons = (out_block.get("verdict") or {}).get("reasons") or []
        if disagree is None and st not in _GOOD:
            if vouch and not gates and vouch.get("same") in _GOOD:
                vouched = list(SIDES)           # PAIR_VOUCH: the vouch comparison checked it
            elif not incomplete:
                gates.append((PAIR_OUTPUTS_UNCHECKED,
                              f"outputs: \"same\" could not judge b against a (state {st}"
                              + (f": {str(reasons[0])[:200]}" if reasons else "") + ")"
                              + _vouch_note(vouch), "INCONCLUSIVE"))
    else:
        ran = [s for s in SIDES if ((reply.get(s) or {}).get("outcome") or {}).get("state")
               == "ran"]
        if vouch:
            # PAIR_VOUCH: a side whose vouch passed counts as checked
            vouched = [s for s in ran if (vouch.get(s) or {}).get("state") in _GOOD]
            ran = [s for s in ran if s not in vouched and s not in incomplete]
        if ran:
            gates.append((PAIR_OUTPUTS_UNCHECKED,
                          f"side {' and '.join(ran)} had nothing to check (no expected "
                          "outputs in its plan): a time only counts when the result behind "
                          "it was checked; give the plan [expected], or use outputs: "
                          "\"same\" when both kernels share their buffers"
                          + "".join(_vouch_note(vouch, s) for s in ran if vouch),
                          "INCONCLUSIVE"))
    return gates, vouched


def pair_timing(reply: dict, batch: PairBatch, body: dict) -> dict:
    """``reply.timing``: the paired call over the kept ABBA rounds at the top level,
    then each gate of section 6.1 that fires, the launch-shape caveat, the clocks and the
    thermal conditions."""
    a, b = reply["a"], reply["b"]
    gpu = (reply.get("execution") or {}).get("gpu")
    try:
        out = tv.same_dispatch(a.get("benchmark") or {}, b.get("benchmark") or {}, gpu,
                               rounds=tv.rounds_of(reply, tv.PAIR_SIDES))
    except Exception as e:          # the gates and the stored sides still stand
        out = {"call": "INCONCLUSIVE", "rule": tv.SAME_RULE, "time": tv.TIME_BASIS,
               "why": f"the paired verdict failed: {e!r}"[:200]}
    out["l2"] = tv.l2_of(b.get("benchmark") or {})
    try:
        span = tv.span_compare(a.get("benchmark") or {}, b.get("benchmark") or {},
                               rounds=tv.rounds_of(reply, tv.PAIR_SIDES))
    except Exception as e:          # the event-time call still stands
        span = {"call": "INCONCLUSIVE", "time": tv.SPAN_TIME_BASIS,
                "why": f"the paired span verdict failed: {e!r}"[:200]}
    if span is not None:
        # bench.span: the same call on the kernels' own time; the gates below hold it too
        out["span"] = span
    out["same_gpu"] = batch.gpus.get("same_gpu")
    if isinstance(reply.get("split_unproven"), dict):
        out["split_unproven"] = reply["split_unproven"]       # beside the call
    overlap = tv.pool_overlaps(reply, tv.PAIR_SIDES)
    if overlap:
        # a worker of the pool started or exited inside a side's timed samples
        out["pool_overlap"], out["pool_note"] = overlap, tv.POOL_OVERLAP_NOTE
    elif tv.pool_checked(reply, tv.PAIR_SIDES):
        out["pool_overlap"] = False             # checked and clean, as timing_block says it
    br = reply.get("bench_rounds") or {}
    if batch.one_round is not None:
        # not a failure: one round was timed, and why (section 7, pair_one_round)
        out["one_round"] = dict(batch.one_round)
    if br.get("left_out"):
        out["left_out"] = br["left_out"]
    gates = []
    if batch.no_call is not None:
        gates.append((PAIR_GPU_UNKNOWN, batch.no_call["why"], None))
    withheld = reply.get("timing_withheld")
    if withheld:
        gates.append((PAIR_TIMING_WITHHELD, withheld, "INCONCLUSIVE"))
    got, vouched = _outputs_gates(reply, bool(withheld))        # PAIR_VOUCH: vouched
    gates += got
    differ = work_differs(batch)
    if differ:
        named = ", ".join(f"{d['param']} ({d['what']})" for d in differ)
        if body.get("work") == WORK_DIFFERS_OPT_IN:
            # WORK_DIFFERS_OPT_IN (the note at the top): both sides must still pass their
            # own checks, whatever outputs says
            out["work_differs"] = [d["param"] for d in differ]
            out["work_caveat"] = WORK_CAVEAT.format(params=named)
            # PAIR_VOUCH: a vouch under "each" is a side's own check, one under "same" is not
            unchecked = [s for s in SIDES if ((reply.get(s) or {}).get("outcome") or {})
                         .get("state") not in _GOOD
                         and not (s in vouched and batch.outputs == "each")]
            if unchecked and not any(g[0] in (PAIR_OUTPUTS_NOT_CORRECT, PAIR_OUTPUTS_UNCHECKED,
                                              PAIR_VOUCH_NOT_RUN)       # PAIR_VOUCH
                                     for g in gates):
                gates.append((PAIR_OUTPUTS_UNCHECKED,
                              f"work: \"differs\" needs each side to pass its own checks, "
                              f"and side {' and '.join(unchecked)} did not (outputs "
                              "\"same\" cannot vouch for two different tasks"
                              # PAIR_VOUCH
                              + (", nor can a vouch under outputs \"same\""
                                 if batch.vouch and batch.outputs == "same" else "")
                              + ")", "INCONCLUSIVE"))
            vouched = [s for s in vouched if s not in unchecked]       # PAIR_VOUCH
        else:
            gates.append((PAIR_WORK_DIFFERS,
                          f"the two sides do different work: {named}; only a launch-shape "
                          "difference (grid, block, shared memory, cluster) keeps the call"
                          # WORK_DIFFERS_OPT_IN
                          " (work: \"differs\" asks for one anyway)", None))
    chained = _chained(batch)
    chaining = chaining_differs(chained)
    if chaining is not None and _phased_in(chained):
        gates.append((PAIR_PHASED_DIFFERS,
                      f"the sides were timed differently ({chaining}): a phased time per launch "
                      "runs its launches back to back with the L2 carried over, and phases of "
                      "other lengths time other work, so the two times are not alike; give both "
                      "sides one bench", None))
    elif chaining is not None:
        gates.append((PAIR_LAUNCHES_DIFFER, launches_differ_why(chaining), None))
    shape = tv.launch_differs({k: a.get("launch", {}).get(k) for k in tv.SHAPE_KEYS
                               if a.get("launch", {}).get(k) is not None},
                              {k: b.get("launch", {}).get(k) for k in tv.SHAPE_KEYS
                               if b.get("launch", {}).get(k) is not None})
    if shape:
        out.update(launch_differs=shape, caveat=tv.SHAPE_CAVEAT.format(keys=", ".join(shape)))
    if batch.vouch:
        # PAIR_VOUCH: which sides a vouch made checked, and that it was not the timed launch;
        # a vouch that did not run is named even when its side needed no vouch
        out["vouched"] = vouched
        if vouched:
            out["vouch_caveat"] = _vouch_phrase(reply, vouched)
        not_run = [s for s in batch.vouch if (reply["vouch"].get(s) or {}).get("state")
                   not in _GOOD + _VOUCH_FAILED]
        if not_run:
            out["vouch_not_run"] = not_run
    pw = tv.power_block(reply, SIDES)
    if pw is not None:
        out["power"] = pw
    clocks = clock_report(batch)
    out["clocks"] = clocks
    words = tv.clock_caveat(clocks, SIDES)
    if words:
        out["clock_caveat"] = words
    # the thermal check reads each round's compact phased summary, which the rounds keep
    thermal = tv.thermal_check(tv.round_blocks(reply, SIDES), SIDES)
    if thermal is not None:             # a pair with a phased round
        out["thermal"] = thermal
        words = tv.thermal_caveat(thermal, SIDES)
        if words:
            out["thermal_caveat"] = words
    if gates:
        code, why, call = gates[0]
        out.update(call=call, why_code=code, why=why)
        if isinstance(out.get("span"), dict):
            out["span"].update(call=call, why_code=code, why=why)
        # D8: the tail charge explained a PARITY this gate replaced, so it goes with it, as does
        # the own-launches note for a call it replaced
        out.pop("tail_charge_us", None)
        out.pop("own_launches", None)
        if len(gates) > 1:
            out["why_codes"] = [g[0] for g in gates]
    l2 = [s for s in SIDES if reply[s].get("l2_note")
          and ((reply[s].get("benchmark") or {}).get("launches_per_sample") or 1) == 1]
    if l2 and out.get("call") in ("FASTER", "SLOWER"):
        out["l2_caveat"] = L2_CAVEAT.format(sides=" and side ".join(l2), call=out["call"])
    return out


# ------------------------------------------------------------------ the reply

def judge(cfg, body: dict, batch: PairBatch, *, predicate: Optional[dict] = None,
          version_id: Optional[str] = None) -> dict:
    """The pair's reply from its one dispatch (section 4.3), with no run id yet: each
    side, the outputs verdict, the pooled and possibly withheld times, the outcome and
    the timing call. ``predicate`` judges ``outputs: "same"`` (:func:`same_outputs`)."""
    from ..mcp_result import run_provenance
    from . import run_outcome
    from .run.records import artifact_version_id
    # the working build's version as the pair read it before its dispatch (run_pair)
    vid = version_id or artifact_version_id(cfg, body["name"])
    execution = run_provenance(batch.results[1]) if isinstance(batch.results[1], dict) else {}
    # each side's time lives on its side: b's round-0 block here would be one round of one side
    execution.pop("benchmark", None)
    g = execution.get("gpu") or {}
    device = g.get("device_name")
    reply = {"ok": True, "stage": "done", "mode": "pair", "name": body["name"],
             "runner": "kbox-mcp",
             "gpu": {"device": (device[len("NVIDIA "):] if isinstance(device, str)
                                and device.startswith("NVIDIA ") else device),
                     "gpu_uuid": tv.gpu_short(g["uuid"]) if g.get("uuid") else None,
                     "gpu_type": batch.gpu_type,
                     "items": len(batch.items) + len(batch.vouch or ()),  # PAIR_VOUCH
                     "same_gpu": batch.gpus.get("same_gpu")},
             "a": side_reply(batch, "a", vid), "b": side_reply(batch, "b", vid),
             "outputs": (same_outputs(batch, predicate) if batch.outputs == "same"
                         else {"mode": "each"}),
             "bench_rounds": batch.bench_rounds, "execution": execution}
    from . import look_measure
    unproven = look_measure.unproven_note(cfg, body["name"],
                                          tuple((s, reply[s].get("version_id")) for s in SIDES))
    if unproven:
        # a side's cubin is the unproven line-split rewrite, not nvcc's compile
        reply["split_unproven"] = unproven
    if getattr(batch, "bench_note", None):
        # what the request's phased_timing choice did to the pair's one bench
        reply["bench_note"] = batch.bench_note
    # a side on a launch nobody set times sizes made up for it: said first, as a run says it
    from .run.default_launch import default_launch_warning
    warns = []
    for s in SIDES:
        dl = batch.sides[s].export.get("default_launch")
        if isinstance(dl, dict):
            reply[s]["default_launch"] = dl
            warns.append(default_launch_warning(dict(dl, side=s)))
    if warns:
        reply = {"ok": True, "stage": "done", "warning": " Also: ".join(warns), **reply}
    br = batch.bench_rounds
    for s in SIDES:
        pooled = tv.pool_side([it["benchmark"] for it in br.get("items") or ()
                               if it.get("side") == s and it.get("ok")
                               and isinstance(it.get("benchmark"), dict)])
        b0 = reply[s].get("benchmark")
        if pooled is not None and isinstance(b0, dict):
            # the side's time over every round it ran, in the worker's block shape
            reply[s]["benchmark"] = dict(b0, **pooled)
            if isinstance(b0.get("pre_steps"), dict) and isinstance(pooled.get("pre_steps"), dict):
                # round 0's echo (its when), with the counts over every round (pool_side)
                reply[s]["benchmark"]["pre_steps"] = dict(b0["pre_steps"], **pooled["pre_steps"])
            if isinstance(b0.get("span"), dict) and isinstance(pooled.get("span"), dict):
                # the pooled span's time, with round 0's per-CTA listing
                reply[s]["benchmark"]["span"] = dict(
                    {k: v for k, v in b0["span"].items() if k != "withheld"}
                    if "withheld" not in pooled["span"] else {}, **pooled["span"])
    # any round's note, because the pooled side keeps only round 0's block
    for (s, _r), res in zip(batch.layout, batch.results):
        b = res.get("benchmark") if isinstance(res, dict) else None
        if isinstance(b, dict) and b.get("l2_note"):
            reply[s].setdefault("l2_note", b["l2_note"])
    # a withheld round or a failed verify: no time of the pair reaches any reader
    tv.withhold_times(reply, tv.PAIR_SIDES)
    for s, row in tv._sides_of(reply, br, tv.PAIR_SIDES).items():
        reply[s].update(row)
    for s in SIDES:
        reply[s]["outcome"] = run_outcome.side_outcome(reply, s)
    vb = vouch_block(batch, vid)            # PAIR_VOUCH: before the outcome, which reads it
    if vb is not None:                      # PAIR_VOUCH
        reply["vouch"] = vb
    reply["outcome"] = run_outcome.pair_outcome(reply)
    o = reply["outcome"]
    reply["outputs"].update(state=o["state"], **{k: o[k] for k in ("sides", "same", "worst")
                                                 if o.get(k) is not None})
    reply["timing"] = pair_timing(reply, batch, body)
    if vb is not None:
        # PAIR_VOUCH: each side says whether its vouch counted
        for s in batch.vouch:
            vb[s]["vouched"] = s in reply["timing"]["vouched"]
    reply["elapsed_ms"] = batch.elapsed_ms
    return reply


def _label(side: dict) -> str:
    out = str(side.get("function"))
    if side.get("shape"):
        out += f"@{side['shape']}"
    if side.get("patch_id"):
        out += f" p{side['patch_id']}"
    if (side.get("schedule_verdict") or {}).get("state") == "below_contract":
        out += " (below_contract)"
    return out


def _us(v) -> str:
    return f"{v:.2f}" if _num(v) is not None else "?"


def text_line(reply: dict) -> str:
    """One line a person reads: b's call against a, where it ran, the outputs state."""
    t = reply.get("timing") or {}
    a, b = reply.get("a") or {}, reply.get("b") or {}
    call = t.get("call")
    head = f"b {_label(b)}"
    if call in ("FASTER", "SLOWER", "PARITY") and _num(t.get("delta_pct")) is not None:
        # D8: a phase-dithered pair is judged on its means, which resolve below the timer tick
        dith = t.get("dithered") is True and None not in (_num(a.get("mean_us")),
                                                          _num(b.get("mean_us")))
        at = "mean_us" if dith else "median_us"
        # judged on every launch, so the means over every launch, which the call is about
        om = (t.get("own_launches") or {}).get("mean_us")
        ua, ub = ((om.get("a"), om.get("b")) if isinstance(om, dict) and None not in (
            _num(om.get("a")), _num(om.get("b"))) else (a.get(at), b.get(at)))
        head += (f" {call} {t['delta_pct']:+.1f} % (noise {t.get('noise_pct') or 0:.1f} %; "
                 f"{_us(ua)} -> {_us(ub)} us"
                 + ("; phase-dithered means" if dith else tv.timer_clause(t))
                 # D8: a PARITY the tail charge made, which the delta alone contradicts
                 + (f"; b is faster only without its own slow launches, "
                    f"+{_us(t['tail_charge_us'])} us per launch" if _num(t.get("tail_charge_us")) else "")
                 + tv.own_launches_clause(t)
                 + ")")
    elif call == "INCONCLUSIVE":
        head += " INCONCLUSIVE" + (f" ({t['why_code']})" if t.get("why_code") else "")
    else:
        head += " no call" + (f" ({t['why_code']})" if t.get("why_code") else "")
    g = reply.get("gpu") or {}
    where = f"one dispatch on {result_gpu_name(g.get('gpu_type'), g.get('device')) or 'the GPU'}"
    if g.get("gpu_uuid"):
        where += f" [{g['gpu_uuid']}]"
    rounds = t.get("rounds") or (reply.get("bench_rounds") or {}).get("rounds")
    if rounds:
        where += f", {rounds} ABBA round{'s' if rounds != 1 else ''}"
    state = ((reply.get("outputs") or {}).get("state") or "?").upper()
    out = f"{head} vs a {_label(a)}, {where}; outputs {state}"
    if t.get("vouched"):
        # PAIR_VOUCH: never read as "these timed outputs were checked", and said first, so a
        # cut of a long line keeps it
        out += (" at the timed launch; vouched: "
                + _vouch_phrase(reply, t["vouched"], short=True))
    return out
