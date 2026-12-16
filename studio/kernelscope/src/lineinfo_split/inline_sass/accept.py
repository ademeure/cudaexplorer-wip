"""GPU acceptance for inline-SASS cubins over the KernelBox MCP boundary (contract D8: never kernelbox).

One dispatch per comparison, so a reference-vs-patched compare never straddles two GPUs. ``gpu_type`` is
always passed: the boundary defaults to H100 and a cubin does not JIT. A run that did not reach ``RAN``
refuses; when every run fails to load the arch it is ``"unavailable"``, but when one side ran the GPU is
proven fine and the refused cubin is the defect. ``InlineSassError`` means nothing was measured; a dict
with ``ok=False`` means the values disagree.
"""
from __future__ import annotations

import hashlib
import math
import numbers
import re
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rsi_core.mathmode import with_default_math

from .. import audience as _audience, kbox_client, mcp_exec
from rsi_core import mcp as _mcp
from ..abi import ELEM_BYTES, readback_charge, readback_total_bytes
from ..json_indent import json_sanitize
from ..launch.base import size_text
# the run validator's own caps: restating them would offer a geometry it then refuses
from ..sasspatch import (_MAX_GRID_DIMS, _MAX_THREADS_TOTAL,
                         grid_over_axis_cap)
from .errors import InlineSassError

# its own code, so a numeric, jitter or register-proof failure never reads as the oracle gate (contract §9)
STAGE = "accept"

MAX_BATCH_ITEMS = 64  # the worker's (kernelbox one_off_run._MAX_RUN_BATCH_ITEMS)

MAX_BLOCK_THREADS = 1024

MIN_BLOCK_THREADS = 32
# Only these two texts mean "this GPU cannot load this cubin": matching wider would skip a corrupted cubin.
_ARCH_LOAD_MARKERS = ("was compiled for sm_", "CUDA_ERROR_NO_BINARY_FOR_GPU")

_MAX_SEED = (1 << 31) - 1


def _refuse(message: str, **detail: Any) -> InlineSassError:
    return InlineSassError(STAGE, message, detail=detail)


def _unavailable(message: str, **detail: Any) -> InlineSassError:
    return InlineSassError("unavailable", message, detail=detail)


def _is_arch_load_refusal(rr) -> bool:
    text = f"{getattr(rr, 'reason', '')} {getattr(rr, 'detail', '')}"
    return any(m in text for m in _ARCH_LOAD_MARKERS)


def gpu_for(arch: str) -> str:
    """The catalog GPU that can load an ``arch`` cubin, else ``"unavailable"``: a cubin does not JIT."""
    if not isinstance(arch, str) or not arch:
        raise _refuse("gpu_for needs an arch name such as 'sm_120a'", arch=arch)
    ok, why = _mcp.configured()
    if not ok:
        # a hosted studio's reader has no env to set
        if _audience.audience() == "hosted":
            why, how = kbox_client.unconfigured_words(why)
        else:
            how = ("Set KBOX_MCP_URL and KBOX_MCP_TOKEN_FILE, or write "
                   "tokens.json + config.json into the KernelBox config dir.")
        raise _unavailable(
            f"the KernelBox MCP boundary is not configured, so no {arch} "
            f"silicon can run this cubin: {why}. {how}", arch=arch, why=why)
    try:
        catalog = kbox_client.gpu_catalog()
    except kbox_client.KboxMcpError as e:
        raise _unavailable(
            f"the KernelBox GPU catalog is unreachable, so no {arch} silicon can be chosen ({e.stage}): {e}",
            arch=arch, stage=e.stage, hint=getattr(e, "hint", None)) from e
    # one arch rule for the whole tree (test_arch_spelling_parity pins it against the UI)
    from ..launch.gpu import arch_accepts as _arch_accepts
    offered = []
    for g in catalog.get("gpus", []) or []:
        gpu_type = g.get("gpu_type")
        if not gpu_type:
            continue
        offered.append({"gpu_type": gpu_type, "sm_arch": g.get("sm_arch")})
        if g.get("selectable") is False:
            continue
        if _arch_accepts(g.get("sm_arch"), arch):
            return gpu_type
    raise _unavailable(
        f"no {arch} silicon in the KernelBox catalog — a cubin does not JIT, so this proof needs {arch} "
        f"hardware. The catalog offers {sorted({o['sm_arch'] for o in offered if o['sm_arch']})}.",
        arch=arch, catalog=offered)


def warm_status(*, gpu_type: str, posture: str = "trusted") -> Dict[str, Any]:
    """The boundary's keep-warm state for one pool; nothing is woken. The posture is always passed:
    ``gpu_warm`` defaults to the untrusted pool even under ``KBOX_MCP_POSTURE=trusted``."""
    return kbox_client.gpu_warm("status", gpu_type=gpu_type, posture=posture)


def _readback_bytes(args_spec: Sequence[dict], label: str, charged: bool = False) -> int:
    """The bytes ``args_spec`` reads back; ``charged``: as the budget counts them, each value at
    abi.readback_charge (a 1-byte value as 2, because memory follows the count of values)."""
    if not isinstance(args_spec, (list, tuple)):
        raise _refuse(f"{label}: args_spec must be a list", label=label)
    total = 0
    for pi, a in enumerate(args_spec):
        if not isinstance(a, dict):
            raise _refuse(f"{label}: args_spec[{pi}] must be an object", label=label, index=pi)
        if a.get("kind") != "buffer":
            continue
        rb = a.get("read_back", 0)
        if not isinstance(rb, int) or isinstance(rb, bool) or rb < 0:
            raise _refuse(f"{label}: args_spec[{pi}].read_back must be an "
                          "int >= 0", label=label, index=pi, read_back=rb)
        eb = ELEM_BYTES.get(a.get("elem"))
        if eb is None:
            raise _refuse(f"{label}: args_spec[{pi}] has no known elem "
                          f"{a.get('elem')!r}; accepted: "
                          f"{sorted(ELEM_BYTES)}", label=label, index=pi)
        total += rb * (readback_charge(a["elem"]) if charged else eb)
    return total


def _check_budget(items: Sequence[tuple]) -> int:
    if not items:
        raise _refuse("nothing to run: give at least one item")
    if len(items) > MAX_BATCH_ITEMS:
        raise _refuse(
            f"{len(items)} runs in one dispatch is over the worker's batch ceiling "
            f"({MAX_BATCH_ITEMS}). Split the fixture family, or ask for fewer jitter "
            "variants — but keep each comparison whole, because one dispatch is one GPU.",
            items=len(items), max_items=MAX_BATCH_ITEMS)
    total = charged = 0
    for name, cubin, kernel, _launch, args_spec in items:
        if not isinstance(cubin, (bytes, bytearray)) or not cubin:
            raise _refuse(f"{name}: the cubin must be non-empty bytes", item=name)
        if not isinstance(kernel, str) or not kernel:
            raise _refuse(f"{name}: the kernel name must be a non-empty "
                          "string", item=name)
        total += _readback_bytes(args_spec, name)
        charged += _readback_bytes(args_spec, name, charged=True)
    budget = readback_total_bytes()
    if charged > budget:
        # Not cut: a comparison of only part of the outputs could accept a wrong patch, and one
        # dispatch is one GPU, so the runs are not split either.
        counted = "" if charged == total else \
            f", which the budget counts as {size_text(charged)} because each 1-byte value counts as 2 bytes"
        raise _refuse(
            f"these runs bring back {size_text(total)} of the outputs they compare{counted}, over "
            f"the {size_text(budget)} a run may bring back (the result-leg budget), and a comparison "
            "of only part of them could accept a wrong patch. Compare fewer outputs or fewer "
            "variants, or run a smaller launch.",
            readback_bytes=total, charged_bytes=charged, budget_bytes=budget,
            items=len(items))
    return total


def _uncompared_cut(items: Sequence[tuple], compared) -> List[tuple]:
    """``items`` with nothing read back of the buffers no comparison reads, when the readback is
    past the result leg's budget: a cut that changes no verdict. ``compared`` None: every
    buffer is the caller's to compare, so nothing is cut."""
    items = list(items)
    if compared is None or sum(_readback_bytes(sp, n, charged=True) for n, _c, _k, _l, sp in items) \
            <= readback_total_bytes():
        return items
    keep = set(compared)
    return [(n, c, k, launch, [dict(a, read_back=0) if isinstance(a, dict)
                                and a.get("kind") == "buffer" and i not in keep else a
                                for i, a in enumerate(spec)])
            for n, c, k, launch, spec in items]


def _dispatch(items: Sequence[tuple], *, arch: str,
              gpu_type: Optional[str] = None,
              eval_timeout_s: float = 15.0, compared=None) -> Tuple[List[Any], str]:
    """Run every ``(name, cubin, kernel, launch, args_spec)`` in one dispatch -> ``(results, gpu_type)``.
    ``compared``: the buffer indices the caller compares (:func:`_uncompared_cut`)."""
    items = _uncompared_cut(items, compared)
    _check_budget(items)
    if gpu_type is None:
        gpu_type = gpu_for(arch)
    from ..context_policy import keep_apart
    runs = [(cubin, kernel, launch, args_spec) for (_n, cubin, kernel, launch, args_spec) in items]
    # the reference and the patch may not share a context their state outlives
    marks = keep_apart(runs)
    results = mcp_exec.run_cubin_batch_mcp(
        runs, gpu_type=gpu_type, eval_timeout_s=eval_timeout_s,
        **({"per_run": {i: dict(marks) for i in range(len(runs))}} if marks else {}))
    if len(results) != len(items):
        raise _refuse(
            f"the boundary answered {len(results)} results for "
            f"{len(items)} runs; a per-item comparison needs one result per "
            "run", asked=len(items), got=len(results))
    ran: List[str] = []
    load_refused: List[Tuple[str, str, dict]] = []
    for (name, _c, kernel, launch, _a), rr in zip(items, results):
        # a failed `expected` compare comes back ok=False and mcp_exec still calls it RAN: gate on the code
        if getattr(rr, "code", None) == "RAN":
            ran.append(name)
            continue
        reason = getattr(rr, "reason", "")
        detail = getattr(rr, "detail", {}) or {}
        if _is_arch_load_refusal(rr):
            load_refused.append((name, reason, detail))
            continue
        raise _refuse(
            f"{name}: the run did not complete on {gpu_type} ({arch}): {reason}",
            item=name, kernel=kernel, arch=arch, gpu_type=gpu_type,
            launch=launch, code=getattr(rr, "code", None), reason=reason,
            detail=detail)
    if load_refused:
        name0, reason0, detail0 = load_refused[0]
        if ran:
            # the GPU ran this arch, so the refused cubin is the defect; "unavailable" would let a caller skip
            raise _refuse(
                f"{name0}: {gpu_type} refused to load this cubin while {ran[0]} RAN in the same dispatch: "
                f"{reason0}. The GPU can run {arch}, so the refused cubin is the defect, not the silicon.",
                item=name0, arch=arch, gpu_type=gpu_type,
                refused=[n for n, _r, _d in load_refused], ran=ran,
                reason=reason0, detail=detail0)
        raise _unavailable(
            f"{name0}: {gpu_type} cannot load a {arch} cubin: {reason0}",
            item=name0, arch=arch, gpu_type=gpu_type, reason=reason0,
            detail=detail0)
    return list(results), gpu_type


def run_pairs(pairs: Sequence[tuple], *, arch: str, launch: dict,
              args_spec: Sequence[dict], eval_timeout_s: float = 15.0,
              gpu_type: Optional[str] = None) -> List[Any]:
    """Run every ``(name, cubin_bytes, kernel)`` in one dispatch with a shared launch and args_spec."""
    items = []
    for i, p in enumerate(pairs):
        if not (isinstance(p, (tuple, list)) and len(p) == 3):
            raise _refuse(f"pairs[{i}] must be (name, cubin_bytes, kernel)", index=i)
        name, cubin, kernel = p
        items.append((str(name), cubin, kernel, launch, args_spec))
    results, _gpu = _dispatch(items, arch=arch, gpu_type=gpu_type, eval_timeout_s=eval_timeout_s)
    return results


def _num(x: Any) -> Any:
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, int):
        return int(x)
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def _check_tol(tol: Any, what: str) -> float:
    """A finite tolerance >= 0: ``inf`` or ``nan`` would accept every value."""
    try:
        t = float(tol)
    except (TypeError, ValueError):
        raise _refuse(f"{what} must be a finite number >= 0, not {tol!r}", tol=repr(tol))
    if not math.isfinite(t) or t < 0.0:
        raise _refuse(
            f"{what} must be a finite number >= 0, not {tol!r}: a non-finite "
            "or negative tolerance would accept any difference", tol=repr(tol))
    return t


_INT_TEXT = re.compile(r"[+-]?[0-9]+")


def _exact_int(x: Any) -> Optional[int]:
    """``x`` as an exact Python int when it is an integer (an int, a NumPy integer, or an integer's decimal
    text), else None. Integers never pass through float64, which rounds them past 2**53."""
    if isinstance(x, bool):
        return None
    if isinstance(x, numbers.Integral):
        return int(x)
    if isinstance(x, str) and _INT_TEXT.fullmatch(x.strip()):
        return int(x)
    return None


def _integral(x: Any) -> Optional[int]:
    """A whole-number float (or NumPy float) as an exact int, else None."""
    try:
        f = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return int(f) if f.is_integer() else None


def _is_number(x: Any) -> bool:
    return type(x) in (int, float)


def _exact_pair(a: Any, b: Any) -> Optional[Tuple[int, int]]:
    """Both sides as exact ints when they are integers, an integral float beside an integer included, else None."""
    ia, ib = _exact_int(a), _exact_int(b)
    if ia is not None and ib is None:
        ib = _integral(b)
    elif ib is not None and ia is None:
        ia = _integral(a)
    return (ia, ib) if ia is not None and ib is not None else None


def compare_values(ref: Sequence[Any], new: Sequence[Any], *,
                   tol: float = 0.0, nan_equal: bool = True) -> Dict[str, Any]:
    """Compare two readback slices: ``tol == 0`` is exact, else within ``tol`` absolute or relative.

    Integers (and their decimal text) compare as Python ints, so a difference past 2**53 is never rounded away.
    Exact means equal values, so -0.0 equals 0.0. A nonzero difference against a zero reference has no
    relative error: ``max_rel_diff`` covers nonzero references and ``zero_ref_diffs`` counts the rest. The
    record is strict JSON (json_sanitize words a NaN or an overflow). Zero elements compare nothing, so they are never
    equal. Non-finite values never fall under the tolerance: they match only in the same category
    (same-sign infinity, or two NaNs when ``nan_equal``, since two runs of one computation give the same NaN)."""
    ref = list(ref or [])
    new = list(new or [])
    tol = _check_tol(tol, "tol")
    out: Dict[str, Any] = {
        "equal": True, "count": len(ref), "tol": tol,
        "nan_equal": bool(nan_equal),
        "first_mismatch": None, "max_abs_diff": 0.0, "max_rel_diff": 0.0,
        "zero_ref_diffs": 0, "mismatches": 0,
    }
    if len(ref) != len(new):
        out["equal"] = False
        out["length_mismatch"] = {"reference": len(ref), "patched": len(new)}
        return out
    if not ref:
        out["equal"] = False
        out["reason"] = "both sides returned 0 values, so nothing was compared"
        return out
    if nan_equal and {type(x) for x in ref} | {type(x) for x in new} <= {int, float} and ref == new:
        # One C pass for the common verdict. Python compares int with float exactly, while NumPy scalars
        # would compare in a narrower type, so only plain Python numbers take this path.
        return out
    max_abs = 0.0
    max_rel = 0.0
    for i, (a, b) in enumerate(zip(ref, new)):
        if type(a) is float and type(b) is float:      # most readbacks: no integer to keep exact
            pair, fa, fb = None, a, b
        elif type(a) is int and type(b) is int:
            pair = fa, fb = a, b
        else:
            pair = _exact_pair(a, b)
            if pair is not None:
                fa, fb = pair
            else:
                try:
                    fa, fb = float(a), float(b)
                except (TypeError, ValueError, OverflowError):
                    fa = fb = None
        if fa is None:
            ok, diff = (a == b), None
        elif pair is None and not (math.isfinite(fa) and math.isfinite(fb)):
            # never the tolerance: inf arithmetic would read as a widened bound
            diff = None
            if math.isnan(fa) or math.isnan(fb):
                ok = bool(nan_equal) and math.isnan(fa) and math.isnan(fb)
            else:
                ok = fa == fb
            if not ok:                  # an unbounded error, counted like any other difference
                max_abs = math.inf
                if fa == 0:
                    out["zero_ref_diffs"] += 1
                else:
                    max_rel = math.inf
        else:
            diff = abs(fa - fb)
            scale = abs(fa)
            max_abs = max(max_abs, diff)
            if scale > 0:
                max_rel = max(max_rel, diff / scale)
            elif diff > 0:
                out["zero_ref_diffs"] += 1
            if tol <= 0.0:
                ok = fa == fb
            elif math.isinf(diff):
                # two finite floats whose difference overflows float64 are judged at half scale
                half = abs(fa / 2 - fb / 2)
                ok = half <= tol / 2 or half <= tol * (scale / 2)
            else:
                ok = diff <= tol or (scale > 0 and diff <= tol * scale)
                bound = max(tol, tol * scale)
                if abs(bound - diff) <= 4 * math.ulp(max(diff, bound)):
                    # float64 rounds a fraction beside a large value, and the bound, so a pair
                    # this close to the tolerance is settled with exact arithmetic
                    ea, eb = (fa, fb) if pair or not (_is_number(a) and _is_number(b)) else (a, b)
                    exact = abs(Fraction(ea) - Fraction(eb))
                    ok = exact <= Fraction(tol) or exact <= Fraction(tol) * abs(Fraction(ea))
        if not ok:
            out["mismatches"] += 1
            if out["first_mismatch"] is None:
                out["equal"] = False
                out["first_mismatch"] = {
                    "index": i, "reference": _num(fa if pair else a), "patched": _num(fb if pair else b),
                    "abs_diff": _num(diff) if diff is not None else None}
    out["max_abs_diff"] = float(max_abs)
    out["max_rel_diff"] = float(max_rel)
    return json_sanitize(out)


def _output(rr, index: int, label: str) -> Dict[str, Any]:
    outs = getattr(rr, "outputs", None) or []
    if not (0 <= index < len(outs)) or not isinstance(outs[index], dict):
        raise _refuse(
            f"{label}: args_spec[{index}] returned no values. Only a buffer "
            "with read_back > 0 comes home; scalars and read_back=0 do not.",
            item=label, out_index=index, outputs=len(outs))
    entry = outs[index]
    if entry.get("values") is None:
        raise _refuse(
            f"{label}: args_spec[{index}] came back without values "
            f"(read_back={entry.get('read_back')}). Raise read_back on the buffer you compare.",
            item=label, out_index=index, entry_keys=sorted(entry))
    return entry


def _provenance(rr) -> Dict[str, Any]:
    res = getattr(rr, "mcp_result", None)
    if not isinstance(res, dict):
        return {}
    try:
        return mcp_exec.run_provenance(res)
    except Exception:            # advisory only
        return {}


def _shas(ref_rr, new_rr) -> Dict[str, Any]:
    return {"reference": getattr(ref_rr, "cubin_sha256", None),
            "patched": getattr(new_rr, "cubin_sha256", None)}


def _where(cmp: Dict[str, Any]) -> str:
    if cmp.get("length_mismatch"):
        lm = cmp["length_mismatch"]
        return (f"args_spec[{cmp['index']}] (the two sides returned "
                f"{lm['reference']} and {lm['patched']} values)")
    if cmp.get("unverified_beyond_window"):
        return (f"args_spec[{cmp['index']}] (only {cmp['count']:,} of its {cmp['buffer_count']:,} "
                "elements came back, so the rest is unverified)")
    if cmp.get("reason"):
        return f"args_spec[{cmp['index']}] ({cmp['reason']})"
    fm = cmp.get("first_mismatch") or {}
    return f"args_spec[{cmp['index']}] at index {fm.get('index')}"


def _differs(cmp: Dict[str, Any]) -> bool:
    """An output whose compared values disagree, rather than one compared in part or not at all."""
    return bool(cmp["mismatches"] or cmp.get("length_mismatch"))


def _mismatch_reason(outputs: List[dict], subject: str) -> Optional[str]:
    """Why ``outputs`` are not all equal, in words: the ones that differ, then the ones not compared whole."""
    differ = [_where(c) for c in outputs if _differs(c)]
    unjudged = [_where(c) for c in outputs if not c["equal"] and not _differs(c)]
    parts = []
    if differ:
        parts.append(f"{subject} differs from the reference on " + ", ".join(differ))
    if unjudged:
        parts.append(f"{subject} was not compared whole on " + ", ".join(unjudged)
                     + ". Read back each compared buffer whole")
    return "; ".join(parts) or None


def _compare_outputs(ref_rr, new_rr, idxs, tol, label: str,
                     args_spec: Sequence[dict] = ()) -> Tuple[List[dict], bool]:
    """Each compared buffer's ``compare_values`` record. A buffer whose readback stops short of its
    count (``args_spec``'s, else the output's) matched only that prefix, so with nothing wrong in it the record is
    ``unverified_beyond_window`` and never equal."""
    outputs = []
    for i in idxs:
        a = _output(ref_rr, i, label + "reference")
        b = _output(new_rr, i, label + "patched")
        cmp = compare_values(a.get("values"), b.get("values"), tol=tol)
        cmp.update({"index": i, "elem": a.get("elem"), "read_back": a.get("read_back")})
        spec = args_spec[i] if i < len(args_spec) and isinstance(args_spec[i], dict) else {}
        whole = spec.get("count", a.get("count"))
        if isinstance(whole, int) and not isinstance(whole, bool) and cmp["count"] < whole \
                and not cmp["mismatches"] and not cmp.get("length_mismatch"):
            cmp.update(equal=False, unverified_beyond_window=True, buffer_count=whole)
            cmp.pop("reason", None)
        outputs.append(cmp)
    return outputs, all(c["equal"] for c in outputs)


def _check_out_indices(out_indices, args_spec) -> List[int]:
    if isinstance(out_indices, int) and not isinstance(out_indices, bool):
        out_indices = [out_indices]
    idxs = list(out_indices or [])
    if not idxs:
        raise _refuse("out_indices must name at least one buffer to compare")
    for i in idxs:
        if not isinstance(i, int) or isinstance(i, bool) \
                or not (0 <= i < len(args_spec)):
            raise _refuse(
                f"out_index {i!r} is not a position in args_spec "
                f"(0..{len(args_spec) - 1})", out_index=i)
        a = args_spec[i]
        if not isinstance(a, dict) or a.get("kind") != "buffer":
            raise _refuse(f"out_index {i} is not a buffer; a scalar has no "
                          "readback", out_index=i)
        if not a.get("read_back"):
            raise _refuse(f"out_index {i} has read_back=0, so nothing comes "
                          "home to compare", out_index=i)
    return idxs


def numeric_accept(ref_cubin: bytes, patched_cubin: bytes, ref_kernel: str, *,
                   arch: str, launch: dict, args_spec: Sequence[dict],
                   out_indices, patched_kernel: Optional[str] = None,
                   tol: float = 0.0,
                   eval_timeout_s: float = 15.0,
                   gpu_type: Optional[str] = None) -> Dict[str, Any]:
    """Reference cubin versus patched cubin in one dispatch on one GPU, so any readback difference is the
    patch's. ``patched_kernel`` defaults to ``ref_kernel``; the two may live in one cubin."""
    idxs = _check_out_indices(out_indices, args_spec)
    if patched_kernel is None:
        patched_kernel = ref_kernel
    items = [("reference", ref_cubin, ref_kernel, launch, args_spec),
             ("patched", patched_cubin, patched_kernel, launch, args_spec)]
    results, gpu_type = _dispatch(items, arch=arch, gpu_type=gpu_type, eval_timeout_s=eval_timeout_s,
                                  compared=idxs)
    ref_rr, new_rr = results
    outputs, equal = _compare_outputs(ref_rr, new_rr, idxs, tol, "", args_spec)
    prov = _provenance(new_rr)
    return {
        "ok": equal, "equal": equal, "kernel": ref_kernel,
        "ref_kernel": ref_kernel, "patched_kernel": patched_kernel,
        "arch": arch,
        "gpu_type": gpu_type, "gpu": prov.get("gpu"),
        "duration_s": _num(prov.get("duration_s")),
        "queue_wait_s": _num(prov.get("queue_wait_s")),
        "tol": float(tol), "launch": dict(launch), "outputs": outputs,
        "shas": _shas(ref_rr, new_rr),
        "reason": _mismatch_reason(outputs, "the patched cubin's readback"),
    }


def _dim3(v: Any, what: str) -> Tuple[int, int, int]:
    if isinstance(v, int) and not isinstance(v, bool):
        v = [v]
    if not (isinstance(v, (list, tuple)) and 1 <= len(v) <= 3
            and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1
                    for x in v)):
        raise _refuse(f"bad {what} {v!r}: give 1 to 3 positive ints", field=what, value=v)
    return tuple(list(v) + [1, 1, 1])[:3]


def _geometry_legal(grid: Tuple[int, int, int],
                    block: Tuple[int, int, int]) -> Optional[str]:
    threads = block[0] * block[1] * block[2]
    if threads > MAX_BLOCK_THREADS:
        return f"block has {threads} threads (max {MAX_BLOCK_THREADS})"
    over = grid_over_axis_cap(grid)
    if over:
        return over
    total = threads * grid[0] * grid[1] * grid[2]
    if total > _MAX_THREADS_TOTAL:
        return f"{total} total threads is over the cap ({_MAX_THREADS_TOTAL})"
    return None


def _geometries(grid: Tuple[int, int, int], block: Tuple[int, int, int],
                cover: int) -> List[Tuple[tuple, tuple]]:
    """Legal (grid, block) pairs covering ``cover`` threads in x: the base, then x-block scaled by 1/2, 2,
    1/4, 4, 1/8, 8 with the grid adjusted. y and z never move."""
    bx, by, bz = block
    _gx, gy, gz = grid
    lane = by * bz
    seen = set()
    out: List[Tuple[tuple, tuple]] = []

    def add(nbx: int) -> None:
        if nbx < 1 or nbx * lane < MIN_BLOCK_THREADS:
            return
        ngx = max(1, -(-cover // nbx))
        g, b = (ngx, gy, gz), (nbx, by, bz)
        if (g, b) in seen or _geometry_legal(g, b) is not None:
            return
        seen.add((g, b))
        out.append((g, b))

    add(bx)
    for f in (2, 4, 8):
        if bx % f == 0:
            add(bx // f)
        add(bx * f)
    return out


def _buffer_seed(seed0: int, variant: int, buf_index: int) -> int:
    """A seed distinct per (variant, randn buffer): identical inputs would hide a binding that swaps two."""
    h = hashlib.sha256(f"inline-sass-jitter:{seed0}:{variant}:{buf_index}".encode()).digest()
    return int.from_bytes(h[:4], "big") & _MAX_SEED


def jitter_variants(base_launch: dict, args_spec: Sequence[dict], *,
                    variants: int = 8, seed0: int = 1234,
                    geometry: Optional[Sequence[tuple]] = None,
                    n_param: Optional[int] = None) -> List[Dict[str, Any]]:
    """Deterministic jitter plans: one seed per randn buffer and one legal geometry per variant.

    Scalars never change: one often carries the element count, and changing it changes the work, not the
    schedule. ``n_param`` names that scalar, so the geometry covers at least ``n`` threads. A ``geometry``
    entry covering fewer threads refuses: both cubins would leave the tail untouched and pass vacuously."""
    if not isinstance(variants, int) or isinstance(variants, bool) \
            or variants < 1:
        raise _refuse(f"variants must be an int >= 1, not {variants!r}", variants=variants)
    if not isinstance(seed0, int) or isinstance(seed0, bool) or seed0 < 0:
        raise _refuse(f"seed0 must be an int >= 0, not {seed0!r}", seed0=seed0)
    if not isinstance(base_launch, dict):
        raise _refuse("base_launch must be an object {grid, block, shmem?}")
    if not isinstance(args_spec, (list, tuple)):
        raise _refuse("args_spec must be a list")

    grid = _dim3(base_launch.get("grid", 1), "grid")
    block = _dim3(base_launch.get("block", 32), "block")
    cover = grid[0] * block[0]

    if n_param is not None:
        if not isinstance(n_param, int) or isinstance(n_param, bool) \
                or not (0 <= n_param < len(args_spec)):
            raise _refuse(f"n_param {n_param!r} is not a position in "
                          f"args_spec (0..{len(args_spec) - 1})",
                          n_param=n_param)
        a = args_spec[n_param]
        if not isinstance(a, dict) or a.get("kind") != "scalar":
            raise _refuse(f"n_param {n_param} is not a scalar argument; it "
                          "must be the parameter that carries the element "
                          "count", n_param=n_param)
        n = a.get("value")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise _refuse(f"n_param {n_param} must hold a positive int "
                          f"count, not {n!r}", n_param=n_param, value=n)
        cover = max(cover, n)

    if geometry is not None:
        geoms = []
        for i, gb in enumerate(geometry):
            if not (isinstance(gb, (tuple, list)) and len(gb) == 2):
                raise _refuse(f"geometry[{i}] must be (grid, block)", index=i)
            g = _dim3(gb[0], f"geometry[{i}].grid")
            b = _dim3(gb[1], f"geometry[{i}].block")
            why = _geometry_legal(g, b)
            if why is not None:
                raise _refuse(f"geometry[{i}] is not launchable: {why}", index=i, grid=list(g), block=list(b))
            if g[0] * b[0] < cover:
                raise _refuse(
                    f"geometry[{i}] covers only {g[0] * b[0]} threads in x but this run needs "
                    f"{cover}; both cubins would leave the unexecuted tail identical and the "
                    "compare would pass vacuously. Give grid.x * block.x >= the element count.",
                    index=i, grid=list(g), block=list(b), cover=cover)
            geoms.append((g, b))
        if not geoms:
            raise _refuse("geometry was given but is empty")
    else:
        if base_launch.get("grid_expr") is not None:
            raise _refuse(
                f"base_launch carries grid_expr {base_launch.get('grid_expr')!r}: the worker resolves "
                "that grid on its own device, so the host cannot jitter it. Pass geometry=[(grid, "
                "block), ...] to state the geometries, or drop grid_expr for the acceptance run.",
                grid_expr=base_launch.get("grid_expr"))
        geoms = _geometries(grid, block, cover)
        if not geoms:
            raise _refuse(
                f"no legal jitter geometry covers {cover} threads from grid "
                f"{list(grid)} block {list(block)}; pass geometry=[...] "
                "yourself", grid=list(grid), block=list(block), cover=cover)

    plans: List[Dict[str, Any]] = []
    for i in range(variants):
        seed = (seed0 + i) & _MAX_SEED
        g, b = geoms[i % len(geoms)]
        launch = dict(base_launch)
        launch["grid"] = list(g)
        launch["block"] = list(b)
        spec = []
        for bi, a in enumerate(args_spec):
            a2 = dict(a)
            if a2.get("kind") == "buffer" and a2.get("init") == "randn":
                a2["seed"] = _buffer_seed(seed0, i, bi)
            spec.append(a2)
        plans.append({
            "index": i, "seed": seed, "grid": list(g), "block": list(b),
            "total_threads": g[0] * g[1] * g[2] * b[0] * b[1] * b[2],
            "cover": cover, "launch": launch, "args_spec": spec,
        })
    return plans


def jitter_accept(ref_cubin: bytes, patched_cubin: bytes, ref_kernel: str, *,
                  arch: str, base_launch: dict, args_spec: Sequence[dict],
                  out_indices, patched_kernel: Optional[str] = None,
                  variants: int = 8, seed0: int = 1234,
                  tol: float = 0.0, allow_reduced: bool = False,
                  geometry: Optional[Sequence[tuple]] = None,
                  n_param: Optional[int] = None,
                  eval_timeout_s: float = 15.0,
                  gpu_type: Optional[str] = None) -> Dict[str, Any]:
    """Schedule soundness by chaos: the pair under ``variants`` seeds and geometries, all in one dispatch,
    compared variant by variant. D6 asks for at least 8 (``allow_reduced`` is for hermetic tests only).

    Out of scope: the memory-contender level of ab_fuzz_reschedule, which needs a co-resident process on
    the same GPU; the boundary's single-use containers cannot provide one. Say so when quoting a result."""
    idxs = _check_out_indices(out_indices, args_spec)
    if patched_kernel is None:
        patched_kernel = ref_kernel
    if isinstance(variants, int) and not isinstance(variants, bool) \
            and variants < 8 and not allow_reduced:
        raise _refuse(
            f"{variants} variants is under the D6 floor of 8; a thin jitter sample is "
            "not schedule-soundness evidence. Ask for at least 8 variants, or pass "
            "allow_reduced=True (test-only: hermetic tests that never reach silicon).",
            variants=variants, floor=8)
    plans = jitter_variants(base_launch, args_spec, variants=variants,
                            seed0=seed0, geometry=geometry, n_param=n_param)
    if 2 * len(plans) > MAX_BATCH_ITEMS:
        raise _refuse(
            f"{len(plans)} variants need {2 * len(plans)} runs, over the batch "
            f"ceiling ({MAX_BATCH_ITEMS}). One dispatch is one GPU, so the comparison "
            f"must not be split: ask for at most {MAX_BATCH_ITEMS // 2} variants.",
            variants=len(plans), max_items=MAX_BATCH_ITEMS)

    items = []
    for p in plans:
        items.append((f"v{p['index']}/reference", ref_cubin, ref_kernel, p["launch"], p["args_spec"]))
        items.append((f"v{p['index']}/patched", patched_cubin, patched_kernel, p["launch"], p["args_spec"]))
    results, gpu_type = _dispatch(items, arch=arch, gpu_type=gpu_type, eval_timeout_s=eval_timeout_s,
                                  compared=idxs)

    reports = []
    failed = []
    for k, p in enumerate(plans):
        ref_rr, new_rr = results[2 * k], results[2 * k + 1]
        outputs, equal = _compare_outputs(ref_rr, new_rr, idxs, tol, f"v{p['index']}/", p["args_spec"])
        rep = {"index": p["index"], "seed": p["seed"], "grid": p["grid"],
               "block": p["block"], "total_threads": p["total_threads"],
               "equal": equal, "outputs": outputs,
               "shas": _shas(ref_rr, new_rr)}
        reports.append(rep)
        if not equal:
            failed.append(rep)

    ok = not failed
    prov = _provenance(results[-1]) if results else {}
    reason = None
    differ = [r for r in failed if any(_differs(c) for c in r["outputs"])]
    if differ:
        f = differ[0]
        reason = (f"variant {f['index']} (seed {f['seed']}, grid {f['grid']}, "
                  f"block {f['block']}) produced different values: the patched cubin is not "
                  f"schedule-sound under jitter. {len(differ)} of {len(reports)} variants disagree.")
    elif failed:
        f = failed[0]
        reason = (f"no variant disagrees in what was compared, but variant {f['index']}: "
                  + _mismatch_reason(f["outputs"], "its readback"))
    return {
        "ok": ok, "equal": ok, "kernel": ref_kernel,
        "ref_kernel": ref_kernel, "patched_kernel": patched_kernel,
        "arch": arch,
        "gpu_type": gpu_type, "gpu": prov.get("gpu"),
        "duration_s": _num(prov.get("duration_s")),
        "tol": float(tol), "variants": reports, "failed": failed,
        "dispatched_runs": len(items), "reason": reason,
        "scope": ("geometry and data jitter only; the memory-contender level "
                  "of ab_fuzz_reschedule needs a co-resident process on the "
                  "same physical GPU and is out of scope over the MCP boundary"),
    }


def register_proof(base_cubin: bytes, perturbed_cubin: bytes, kernel: str, *,
                   arch: str, launch: dict, args_spec: Sequence[dict],
                   out_index: int, expected_delta: float,
                   positions: Optional[Sequence[int]] = None,
                   tol: float = 1e-6, eval_timeout_s: float = 15.0,
                   gpu_type: Optional[str] = None) -> Dict[str, Any]:
    """Prove a matched register is the one the map named: ``perturbed_cubin`` has an add-K patched into
    it, so the readback must move by exactly K at every checked position. An ``expected_delta`` within
    ``tol`` or a byte-identical pair refuses, since the proof could not fail."""
    _check_out_indices([out_index], args_spec)
    atol = _check_tol(tol, "tol")
    if not isinstance(expected_delta, (int, float)) \
            or isinstance(expected_delta, bool) \
            or not math.isfinite(float(expected_delta)):
        raise _refuse(f"expected_delta must be a finite number, not "
                      f"{expected_delta!r}", expected_delta=expected_delta)
    exp = float(expected_delta)
    if exp == 0.0 or abs(exp) <= atol:
        raise _refuse(
            f"expected_delta {exp!r} is zero or within the tolerance {atol!r}; an unchanged readback "
            "would pass, so the proof could not fail (a no-op proof). Pick a K with |K| > tol.",
            expected_delta=exp, tol=atol)
    if isinstance(base_cubin, (bytes, bytearray)) \
            and isinstance(perturbed_cubin, (bytes, bytearray)) \
            and bytes(base_cubin) == bytes(perturbed_cubin):
        sha = hashlib.sha256(bytes(base_cubin)).hexdigest()
        raise _refuse(
            f"base and perturbed are the same cubin (identical sha256 {sha[:16]}…); the proof needs the "
            "add-K actually patched in — an identical pair can only prove the harness, not the register "
            "map.", sha256=sha)
    items = [("base", base_cubin, kernel, launch, args_spec),
             ("perturbed", perturbed_cubin, kernel, launch, args_spec)]
    results, gpu_type = _dispatch(items, arch=arch, gpu_type=gpu_type, eval_timeout_s=eval_timeout_s)
    base_rr, pert_rr = results
    a = _output(base_rr, out_index, "base")
    b = _output(pert_rr, out_index, "perturbed")
    av = list(a.get("values") or [])
    bv = list(b.get("values") or [])
    if len(av) != len(bv):
        raise _refuse(
            f"the two sides returned different readback lengths "
            f"({len(av)} vs {len(bv)}); the same args_spec must come home "
            "the same size", base_len=len(av), perturbed_len=len(bv))
    if positions is None:
        pos = list(range(len(av)))
    else:
        pos = []
        for p in positions:
            if not isinstance(p, int) or isinstance(p, bool) \
                    or not (0 <= p < len(av)):
                raise _refuse(f"position {p!r} is outside the readback "
                              f"(0..{len(av) - 1})", position=p)
            pos.append(p)
    if not pos:
        raise _refuse("no positions to check: the readback is empty")

    limit = max(atol, atol * abs(exp))
    # the expected delta as exactly as it was given, for the integer readbacks that subtract exactly
    exact_exp = expected_delta if isinstance(expected_delta, int) else Fraction(exp)
    bad = []
    max_err = 0.0
    moved = 0
    for p in pos:
        pair = _exact_pair(bv[p], av[p])   # integers subtract exactly, even past 2**53
        try:
            fb, fa = (None, None) if pair else (float(bv[p]), float(av[p]))
        except (TypeError, ValueError):
            bad.append({"index": p, "base": _num(av[p]),
                        "perturbed": _num(bv[p]), "delta": None,
                        "why": "not a number"})
            continue
        if pair:
            delta = pair[0] - pair[1]
            err = abs(delta - exact_exp)
        elif math.isfinite(fa) and math.isfinite(fb):   # floats are exact rationals too
            delta = fb - fa
            err = abs(Fraction(fb) - Fraction(fa) - exact_exp)
        else:
            delta = fb - fa
            err = abs(delta - exp)
        err_f = float(err) if err < 1e308 else math.inf     # an exact error past float64's range
        if math.isfinite(err_f):
            max_err = max(max_err, err_f)
        if err <= limit:
            moved += 1
        elif len(bad) < 8:
            bad.append({"index": p, "base": _num(av[p]),
                        "perturbed": _num(bv[p]), "delta": _num(delta),
                        "error": _num(err_f)})
    ok = not bad and moved == len(pos)
    prov = _provenance(pert_rr)
    reason = None
    if not ok:
        first = bad[0] if bad else {}
        reason = (
            f"the readback did not move by {exp}: {len(pos) - moved} of {len(pos)} checked positions "
            f"disagree (largest error {max_err:g}). First: args_spec[{out_index}][{first.get('index')}] "
            f"went {first.get('base')} -> {first.get('perturbed')}. Either the register map is wrong, "
            "or the perturbation did not land where the caller thinks it did.")
    return {
        "ok": ok, "kernel": kernel, "arch": arch, "gpu_type": gpu_type,
        "gpu": prov.get("gpu"), "duration_s": _num(prov.get("duration_s")),
        "out_index": out_index, "expected_delta": _num(exp), "tol": atol,
        "checked": len(pos), "moved": moved,
        "max_delta_error": float(max_err), "mismatches": json_sanitize(bad),
        "shas": {"base": getattr(base_rr, "cubin_sha256", None),
                 "perturbed": getattr(pert_rr, "cubin_sha256", None)},
        "reason": reason,
    }


def reference_accept(source: "bytes | str", patched_cubin: bytes,
                     kernel: str, *, arch: str,
                     launch: dict, args_spec: Sequence[dict], out_indices,
                     ref_kernel: Optional[str] = None,
                     workdir: Optional[str] = None,
                     tol: float = 0.0, eval_timeout_s: float = 15.0,
                     gpu_type: Optional[str] = None,
                     nvcc_flags: Optional[List[str]] = None) -> Dict[str, Any]:
    """Numeric A/B against the source's own stated semantics: the reference twin, every ``__sass__`` block
    replaced by its ``else`` body (docs/INLINE_SASS.md §14). No blocks, or a block without else, refuses.
    The twin builds with ``nvcc_flags``, the patched build's (None: the fast-math default)."""
    import os
    import tempfile

    from . import driver as _driver
    rep = _driver.reference_twin(source)
    if not rep["blocks"]:
        raise InlineSassError("ref", "the source has no __sass__ blocks — "
                              "plain CUDA needs no reference twin")
    if not rep["eligible"]:
        raise InlineSassError("ref", rep["why"] or "the source is not reference-eligible")
    twin = rep["reference"]
    if isinstance(twin, str):
        twin = twin.encode("utf-8")
    own = workdir is None
    wd = workdir or tempfile.mkdtemp(prefix="insass_ref_")
    try:
        src_path = os.path.join(wd, "reference.cu")
        cub_path = os.path.join(wd, "reference.cubin")
        with open(src_path, "wb") as f:
            f.write(twin)
        from .. import nvrtc_path, nvtools
        # the patched build's flags as its command lines had them, each comma list one option per path
        flags = nvtools.split_search_lists(with_default_math(None) if nvcc_flags is None else nvcc_flags)
        with nvrtc_path.derived():                # this tool's own twin: "nvrtc" reads as auto
            proc = nvtools.compile_cubin(src_path, cub_path, arch=arch, extra=flags)
        if getattr(proc, "returncode", 1) != 0 or not os.path.isfile(cub_path):
            tail = (getattr(proc, "stderr", b"") or b"")
            if isinstance(tail, bytes):
                tail = tail.decode("utf-8", errors="replace")
            raise InlineSassError("ref", "the reference twin does not "
                                  f"compile: {tail.strip()[-400:] or 'nvcc failed'}")
        with open(cub_path, "rb") as f:
            ref_bytes = f.read()
    finally:
        if own:
            import shutil
            shutil.rmtree(wd, ignore_errors=True)
    out = numeric_accept(ref_bytes, patched_cubin, ref_kernel or kernel,
                         arch=arch, launch=launch, args_spec=args_spec,
                         out_indices=out_indices, patched_kernel=kernel,
                         tol=tol, eval_timeout_s=eval_timeout_s,
                         gpu_type=gpu_type)
    out["reference"] = "else-clause twin"
    return out
