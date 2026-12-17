"""Acceptance predicates and the one compare-verdict evaluator: the server evaluates, every
client renders, none re-derives a verdict (rsi-records:studio/kernelscope/docs/WAVE2_DECISIONS.md item 2).

* The default is each row's ``within_tol`` (serve/run.py ``compare_outputs`` owns atol/rtol
  precedence); a row without it needs bit-identity. ``identical`` is reported separately.
* A pinned predicate wins outright; its tolerances are a recorded relaxation, and it judges
  every buffer the kernel writes (:func:`judged_as_output`), including ``not_judged`` rows.
* Only outputs count (a missing role reads as output); ``not_judged`` rows (the plan's
  :data:`ALL_ACCEPTING_ATOL` or ``readback = 0``) are listed and skipped.
* An empty comparable set fails closed: ``p99 <= threshold`` passes silently on all-NaN.
* Statistics cover a buffer prefix, so a percentage finer than the sample is refused at
  authoring (READBACK_CAP) and, binding, at evaluation (the row's ``read_back``).

Pure: no serve imports, no numpy, no I/O. Non-finites may arrive as "NaN"/"Infinity" strings.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Authoring-time percentage granularity only, deliberately conservative (below READBACK_ELEMS):
# raising it would accept finer thresholds; evaluation re-checks each buffer's read_back.
READBACK_CAP = 512

_TOL_KEYS = ("max_abs", "max_rel", "max_ulp", "exact_pct", "post_quant")
#: post_quant has no comparator: refused by name at authoring and on a stored predicate
POST_QUANT_UNAVAILABLE = ("post_quant is not available in this build (no NVFP4 "
                          "comparator)")

#: an atol accepting every finite difference: the plan's "work space, not an output"; such
#: rows are not judged, never a fail and never a pass
ALL_ACCEPTING_ATOL = 1e30


def all_accepting(atol: Any) -> bool:
    v = _num(atol)
    return v is not None and v >= ALL_ACCEPTING_ATOL      # NaN reads False


#: mirrors input_transform.SCHEMA: this module is pure and must not import the boundary client
#: (tests/test_input_transform.py pins the two together)
INPUT_TRANSFORM_SCHEMA = "kernelbox/input-transform@1"
#: ``quantize.SUPPORTED_KINDS`` / ``input_transform._TRANSFORM_KINDS``.
INPUT_TRANSFORM_KINDS = ("fake_quant",)


# Input identity is unrelaxable: a tolerance relaxes magnitude, never what data produced it.

def input_transform_of(v: Any, _depth: int = 0) -> Optional[dict]:
    """The canonical input transform in a provenance block, a run's ``execution`` block, or
    bare. None means no transform or not recorded (both plain seeds). Depth-bounded: an
    in-process dict can be cyclic."""
    if not isinstance(v, dict) or _depth > 4:
        return None
    if v.get("schema") == INPUT_TRANSFORM_SCHEMA and "transform" in v:
        got = v.get("transform")
        return got if isinstance(got, dict) else None
    if _looks_like_input_transform(v):   # already a canonical transform
        return v
    for key in ("input_transform", "execution", "run"):
        got = input_transform_of(v.get(key), _depth + 1)
        if got is not None:
            return got
    return None


def describe_input_transform(canon: Any) -> str:
    """``fake_quant:nvfp4/block16`` or ``none``; never raises (refusals call it on bad values)."""
    if not canon:
        return "none"
    if not isinstance(canon, dict):
        return "MALFORMED(%s %.60r)" % (type(canon).__name__, canon)
    text = "%s:%s" % (canon.get("kind"), canon.get("format"))
    if canon.get("block"):
        text += "/block%s" % canon["block"]
    return text


def _looks_like_input_transform(v: Any) -> bool:
    """A bare canonical transform, not merely a record with a ``kind`` (a sassrun manifest row
    has one, and its real block is a layer down)."""
    return isinstance(v, dict) and v.get("kind") in INPUT_TRANSFORM_KINDS


def _malformed_input_transform(v: Any, _depth: int = 0) -> Optional[str]:
    """Why a block declaring the transform schema is not a transform, or None; it must not read
    as "no transform" and keep a PASS."""
    if not isinstance(v, dict) or _depth > 4:
        return None
    if v.get("schema") == INPUT_TRANSFORM_SCHEMA and "transform" in v:
        got = v.get("transform")
        if got is None or (isinstance(got, dict) and got.get("format")):
            return None
        return ("recorded input-transform provenance is unreadable "
                "(transform %s)" % describe_input_transform(got))
    if _looks_like_input_transform(v) and not v.get("format"):
        return ("recorded input transform names kind %r but no format"
                % v.get("kind"))
    for key in ("input_transform", "execution", "run"):
        bad = _malformed_input_transform(v.get(key), _depth + 1)
        if bad is not None:
            return bad
    return None


def input_transform_problem(a: Any, b: Any, *, what_a: str = "candidate",
                            what_b: str = "reference") -> Optional[str]:
    """The mixed-transform refusal, or None when both sides saw the same input bytes. One side
    fake-quantized would measure the transform, so no predicate relaxes this; unreadable
    provenance refuses too (docs/ACCEPTANCE.md)."""
    for label, side in ((what_a, a), (what_b, b)):
        bad = _malformed_input_transform(side)
        if bad is not None:
            return ("%s: %s — the verdict cannot say what inputs produced it"
                    % (label, bad))
    ca, cb = input_transform_of(a), input_transform_of(b)
    if ca == cb:
        return None
    return ("mixed-transform compare: %s ran with input transform %s but %s "
            "ran with %s — the two sides did not see the same input bytes, so "
            "no verdict between them is meaningful"
            % (what_a, describe_input_transform(ca), what_b,
               describe_input_transform(cb)))


def _num(v: Any) -> Optional[float]:
    """A float from a numeric field, or None; json_sanitize's non-finite strings are valid."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        try:
            return float(v)
        except OverflowError:
            return None
    if isinstance(v, str):
        s = v.strip()
        if s == "NaN":
            return float("nan")
        if s == "Infinity":
            return float("inf")
        if s == "-Infinity":
            return float("-inf")
    return None


def _fmt(x: float) -> str:
    return "%g" % x


def _too_fine(pct: float, samples: int) -> bool:
    """Is a percentage threshold finer than ``samples`` can express (100 always can)? A product,
    not ``(100-pct) < 100/samples``, whose rounding would refuse legitimate thresholds."""
    return pct < 100.0 and pct * samples > 100.0 * (samples - 1)


def _validate_tol_block(tol: Any, where: str, errors: List[str],
                        *, allow_per_output: bool) -> None:
    if not isinstance(tol, dict):
        errors.append("%s: tolerance must be an object, got %s"
                      % (where, type(tol).__name__))
        return
    allowed = set(_TOL_KEYS)
    if allow_per_output:
        allowed.add("per_output")
    unknown = sorted(set(tol) - allowed)
    if unknown:
        # A refusal, not a warning: an ignored key is a tolerance the author thinks is enforced.
        errors.append("%s: unknown tolerance key(s) %s (allowed: %s)"
                      % (where, ", ".join(unknown), ", ".join(sorted(allowed))))
    effective = [k for k in _TOL_KEYS if k in tol]
    if not effective and not (allow_per_output and tol.get("per_output")):
        errors.append("%s: empty tolerance — an empty relaxation is "
                      "meaningless; clear the predicate instead" % where)
    for key in ("max_abs", "max_rel", "max_ulp"):
        if key in tol:
            v = _num(tol[key])
            if v is None or not math.isfinite(v) or v < 0:
                errors.append("%s.%s: must be a finite number >= 0" % (where, key))
    if "exact_pct" in tol:
        v = tol["exact_pct"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not (0 < v <= 100):
            errors.append("%s.exact_pct: must be a number in (0, 100]" % where)
        elif _too_fine(float(v), READBACK_CAP):
            errors.append(
                "%s.exact_pct: %s is finer than the sample granularity — "
                "readback is capped at %d elements, so one mismatch is "
                "%s%%; use a threshold <= %s or 100"
                % (where, _fmt(float(v)), READBACK_CAP,
                   _fmt(100.0 / READBACK_CAP),
                   _fmt(100.0 - 100.0 / READBACK_CAP)))
    if "post_quant" in tol:
        errors.append("%s.post_quant: %s" % (where, POST_QUANT_UNAVAILABLE))

def validate_predicate(pred: Any) -> List[str]:
    """[] when the predicate is storable, else the refusals; store nothing on refusal."""
    errors: List[str] = []
    if not isinstance(pred, dict):
        return ["predicate must be an object like "
                "{\"tolerance\": {\"max_ulp\": 1}}"]
    unknown = sorted(set(pred) - {"tolerance"})
    if unknown:
        errors.append("unknown predicate key(s): %s (only \"tolerance\" is "
                      "defined)" % ", ".join(unknown))
    tol = pred.get("tolerance")
    if tol is None:
        errors.append("predicate must carry a \"tolerance\" object — with "
                      "no predicate, each output's plan tolerance judges it")
        return errors
    _validate_tol_block(tol, "tolerance", errors, allow_per_output=True)
    per = tol.get("per_output") if isinstance(tol, dict) else None
    if per is not None:
        if not isinstance(per, dict) or not per:
            errors.append("tolerance.per_output: must be a non-empty object "
                          "of {output-name: tolerance}")
        else:
            for name, sub in per.items():
                _validate_tol_block(sub, "tolerance.per_output.%s" % name,
                                    errors, allow_per_output=False)
    return errors


def _resolve_tol(pred: Optional[dict], name: str) -> Optional[dict]:
    """Per-output tolerance overriding flat; None (bit-identical) when no predicate applies."""
    if not isinstance(pred, dict):
        return None
    tol = pred.get("tolerance")
    if not isinstance(tol, dict):
        return None
    per = tol.get("per_output")
    if isinstance(per, dict) and isinstance(per.get(name), dict):
        return per[name]
    flat = {k: v for k, v in tol.items() if k in _TOL_KEYS}
    return flat or None


def judged_as_output(c: dict, predicate: Optional[dict]) -> bool:
    """The row's ``role``, except a pinned predicate judges every written buffer
    (``sig_role: "output"``); a measured page_side / side_hash table is always an input."""
    return c.get("role") != "input" or (
        predicate is not None and c.get("sig_role") == "output"
        and not c.get("measured"))


def _not_judged(c: dict, predicate: Optional[dict]) -> bool:
    """The run marked it ``not_judged`` and no predicate is pinned."""
    return bool(c.get("not_judged")) and predicate is None


def integer_maxima_agree(exact: Any, observed: Any) -> bool:
    """The floating maximum is the rounded image of the exact one, even past 2**53."""
    rounded = _num(exact)
    return (type(exact) is int and exact >= 0 and rounded is not None
            and rounded == _num(observed))


def reported_error(value: Any) -> float:
    """A missing or invalid maximum cannot satisfy a finite error bound."""
    number = _num(value)
    return number if number is not None and number >= 0 else math.inf


def errors_allow_pass(absolute: Any, relative: Any, atol: Any, rtol: Any) -> bool:
    """A pure absolute or relative limit bounds the corresponding maximum."""
    maximum, ratio = reported_error(absolute), _num(relative)
    if not math.isfinite(maximum) or ratio is None or not ratio >= 0:
        return False
    # Older rows may omit the limits. Check each one the row supplies.
    for limit in (atol, rtol):
        if limit is not None and not math.isfinite(reported_error(limit)):
            return False
    if atol == 0 and rtol is not None and ratio > rtol:
        return False
    return rtol != 0 or atol is None or maximum <= atol


def _row_problem(c: dict) -> Optional[str]:
    """Check the row before any tolerance can accept it on identity alone."""
    if not isinstance(c.get("identical"), bool):
        return "no boolean 'identical'"
    if c.get("comparison_conflict"):
        return str(c["comparison_conflict"])
    rb = c.get("read_back")
    if type(rb) is not int or rb < 0:
        return "read_back must count nonnegative elements"
    if c.get("whole_by"):
        n, count = c.get("judged_elements"), c.get("count")
        if (type(n) is not int or type(count) is not int or n != count or rb > n
                or c.get("compared") != "full"):
            return "the whole comparison must cover the entire buffer and its readback"
    else:
        n = rb
        if c.get("compared") == "full" and "count" in c and (
                type(c["count"]) is not int or c["count"] != rb):
            return "a full readback must cover the entire buffer"
    for field in ("n_bad", "n_diff"):
        # A matching window and unequal digests locate a difference in
        # the unread tail without telling us how many elements differ.
        if c.get("differs_beyond_window") and c.get(field) is None:
            continue
        if field in c and (type(c[field]) is not int or not 0 <= c[field] <= n):
            return f"{field} cannot count differences among {n} elements"
    if c.get("n_bad") is not None and c.get("n_diff") is not None and c["n_bad"] > c["n_diff"]:
        return "more elements exceeded the tolerance than differed"
    if "max_abs_diff_int" in c:
        exact = c["max_abs_diff_int"]
        if type(exact) is not int or exact < 0:
            return "max_abs_diff_int must be a nonnegative integer"
        if "max_abs_diff" in c and not integer_maxima_agree(exact, c["max_abs_diff"]):
            return "the integer and floating maximum absolute differences disagree"
    for field in ("max_abs_diff", "max_rel_diff"):
        value = _num(c.get(field))
        if value is not None and value < 0:
            return f"{field} cannot be negative"
        if c["identical"] and value is not None and value != 0:
            return f"{field} contradicts an identical result"
    unchecked = (c.get("differs_beyond_window") or c.get("tail_unverified")
                 or c.get("unverified_beyond_window"))
    if c.get("within_tol") is True and (c.get("n_bad") or unchecked):
        return "a tolerance pass contradicts failed or unverified elements"
    if c.get("within_tol") is True and not errors_allow_pass(
            c.get("max_abs_diff", 0), c.get("max_rel_diff", 0), c.get("atol"), c.get("rtol")):
        return "the maximum error contradicts a tolerance pass"
    if c["identical"] and (
            c.get("n_bad") or c.get("n_diff") or c.get("max_abs_diff_int")
            or c.get("first_diff_index") is not None or c.get("digest_equal") is False
            or c.get("within_tol") is False or c.get("bits_differ") or unchecked):
        return "the comparison reports different or unverified elements as identical"
    return None


def _structural_problems(compare: Any,
                         expected_outputs: Optional[Iterable[str]],
                         predicate: Optional[dict] = None) -> List[str]:
    """Fail-closed structural checks on every entry, inputs included."""
    problems: List[str] = []
    if not isinstance(compare, list):
        problems.append("compare is %s, not a list — treating as FAILED"
                        % type(compare).__name__)
        return problems
    if not compare:
        problems.append("compare[] is EMPTY — nothing was compared; an empty "
                        "comparison cannot certify anything")
        return problems
    seen = set()
    for i, c in enumerate(compare):
        if not isinstance(c, dict):
            problems.append("compare[%d] is not an object" % i)
            continue
        name = c.get("name")
        if not isinstance(name, str) or not name:
            problems.append("compare[%d] has no buffer name" % i)
            continue
        if name in seen:
            problems.append("compare[%d] has a duplicate buffer name %r" % (i, name))
        seen.add(name)
        if c.get("probe") or _not_judged(c, predicate):
            # probes and unjudged buffers are never verified (docs/LAUNCH_PLAN.md §1.11)
            continue
        problem = _row_problem(c)
        if problem:
            problems.append("compare[%d] (%s): %s" % (i, name, problem))
            continue
        rb = _judged_elements(c)
        if _nothing_compared(c):
            # it says so itself, so evaluate judges it unverified beside the others
            continue
        if not isinstance(rb, int) or isinstance(rb, bool) or rb <= 0:
            problems.append("compare[%d] (%s): read_back=%r — zero elements "
                            "were compared (the plan's `readback = {%s = 16}` "
                            "reads some back)" % (i, name, rb, name))
    if expected_outputs is not None:
        missing = [n for n in expected_outputs if n not in seen]
        if missing:
            problems.append("compare[] is missing buffer(s) the run itself "
                            "reported: %s" % ", ".join(missing))
    return problems


def _nothing_compared(c: dict) -> bool:
    """A row that read none of its buffer back and that the GPU server could not judge either (a
    ``compare: "summary"`` run's unread buffer, serve/run/verdict.py): unverified, not a
    malformed row."""
    return c.get("compared") == "none" and c.get("unverified_beyond_window") is True \
        and not c.get("whole_by")


def _nothing_compared_reason(c: dict) -> str:
    return ("none of its elements was read back, and the GPU server did not judge it either, so "
            "the buffer was never value-compared and no tolerance covers it (fail-closed; %s)"
            % _whole_how(c))


def _judged_elements(c: dict):
    """How many elements a compare row value-compared: every one where the GPU server compared
    the whole buffer (``whole_by``), else its read-back window."""
    if c.get("whole_by"):
        n = c.get("judged_elements")
        if isinstance(n, int) and not isinstance(n, bool):
            return n
    return c.get("read_back")


def _over(c: dict, n: int) -> str:
    """The words for the elements a row's numbers cover."""
    return ("all %d elements, every one compared on the GPU server" % n if c.get("whole_by")
            else "%d sampled elements" % n)


def _float_evidence_problem(ns: Any, rb: int) -> Optional[str]:
    """Why a numscope float summary cannot support a verdict over ``rb`` compared elements, or
    None: it must cover exactly ``rb``, and any pathology is fatal (ULP percentiles skip
    non-finite pairs, and a tolerance relaxes magnitude, never validity)."""
    if not isinstance(ns, dict):
        return ("needs tier-2 (numscope) evidence and none is available "
                "for this buffer — run with numscope enabled")
    n = ns.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or n != rb:
        return ("tier-2 evidence covers %r element(s) but %d were compared "
                "— mismatched evidence certifies nothing" % (n, rb))
    p = ns.get("pathologies")
    if not isinstance(p, int) or isinstance(p, bool) or p < 0:
        return "tier-2 evidence carries no pathology count — failing closed"
    if p > 0:
        return ("%d pathological element(s) (NaN/Inf/sign-class) — a "
                "tolerance relaxes magnitude, never validity" % p)
    return None


def _exact_pct_evidence(ns: Any, rb: int) -> Tuple[Optional[str],
                                                   Optional[float], str]:
    """``(problem, observed_pct, source)`` for exact_pct; impossible accounting refuses."""
    if isinstance(ns, dict) and (ns.get("kind") == "exact"
                                 or ("exact" in ns and "mismatch" in ns)):
        n, ex, mm = ns.get("n"), ns.get("exact"), ns.get("mismatch")
        ints = all(isinstance(v, int) and not isinstance(v, bool)
                   for v in (n, ex, mm))
        if not ints or n != rb or not (0 <= ex <= n) or ex + mm != n:
            return ("exact-path evidence is inconsistent (n=%r exact=%r "
                    "mismatch=%r over %d compared) — impossible accounting "
                    "certifies nothing" % (n, ex, mm, rb)), None, "exact/n"
        return None, 100.0 * ex / n, "exact/n"
    prob = _float_evidence_problem(ns, rb)
    if prob:
        return prob, None, "within_ulp[0]"
    w = ns.get("within_ulp")
    frac = None
    if isinstance(w, dict):
        for key in (0, "0", "0.0"):
            if key in w:
                frac = _num(w[key])
                break
    if frac is None or frac != frac or not (0.0 <= frac <= 1.0):
        return ("exact fraction is missing or outside [0,1] (%r)" % frac,
                None, "within_ulp[0]")
    return None, 100.0 * frac, "within_ulp[0]"


def _check(checks: List[dict], reasons: List[str], name: str, key: str,
           threshold: float, observed: Optional[float], src: str,
           ok: Optional[bool], why_bad: Optional[str] = None) -> bool:
    if ok is None:
        reasons.append("%s: %s" % (name, why_bad or
                                   ("%s could not be evaluated" % key)))
        ok = False
    elif not ok:
        reasons.append("%s: %s %s exceeds %s (from %s)"
                       % (name, key,
                          _fmt(observed) if observed is not None else "?",
                          _fmt(threshold), src))
    checks.append({"key": key, "threshold": threshold,
                   "observed": observed, "source": src, "pass": bool(ok)})
    return bool(ok)


_WHOLE_HOW = ("run {same_as: <run_id of a run you trust>} judges the whole "
              "buffer by its digest, or compare the full buffer")


def _whole_how(c: dict) -> str:
    """How to judge the whole buffer, after why the GPU server did not when it was asked."""
    why = c.get("whole_unavailable")
    return ("the GPU server did not compare the whole buffer because %s; %s" % (why, _WHOLE_HOW)
            if why else _WHOLE_HOW)


def _uncovered_tail(c: dict, rb: int) -> Optional[str]:
    """Why a pin cannot judge this row, or None: the window was value-compared but the
    whole-buffer digests differ past it (or a needed digest is missing), so a tolerance
    measured on the window says nothing about the rest."""
    if c.get("differs_beyond_window"):
        return ("the %d compared elements are identical, but the whole-buffer "
                "digests differ: the difference lies past them, was never "
                "value-compared, and a pinned tolerance cannot certify it "
                "(fail-closed; %s)" % (rb, _whole_how(c)))
    if c.get("tail_unverified"):
        return ("the pinned tolerance can judge only the %d compared elements, "
                "and the whole-buffer digests differ: the rest of the buffer "
                "was never value-compared (fail-closed; %s)" % (rb, _whole_how(c)))
    if c.get("unverified_beyond_window"):
        return ("the pinned tolerance can judge only the %d compared elements, "
                "and no whole-buffer digest vouches for the rest, which was "
                "never value-compared (fail-closed; %s)" % (rb, _whole_how(c)))
    return None


def _sample_basis(c: dict, rb: int) -> Optional[str]:
    """The words for a pass resting on a window with no whole-buffer digest, or None."""
    if c.get("compared") != "window":
        return None
    count = c.get("count")
    of = ("%d of %d" % (rb, count) if isinstance(count, int)
          and not isinstance(count, bool) else "%d of the" % rb)
    return ("sample: %s elements compared, with no whole-buffer digest to "
            "vouch for the rest (%s)" % (of, _whole_how(c)))


_INT_ELEMS = frozenset({"i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"})
# a whole-buffer row whose integer pair past 2**52 differs (serve/run/verdict.py:_apply_whole)
_INEXACT_INT = ("an integer pair past 2^52 differs, and the GPU server's float difference of it is "
                "not exact, so no pinned maximum can be judged (fail-closed)")


def _max_abs_check(checks: List[dict], reasons: List[str], name: str,
                   c: dict, threshold) -> bool:
    """A pinned ``max_abs`` against the row's largest difference; integer buffers use the
    exact ``max_abs_diff_int`` (the float rounds past 2**53) or refuse without it."""
    if c.get("inexact_int"):
        return _check(checks, reasons, name, "max_abs", float(threshold), None,
                      "compare[]", None, _INEXACT_INT)
    exact = c.get("max_abs_diff_int")
    if isinstance(exact, int) and not isinstance(exact, bool) and exact >= 0:
        return _check(checks, reasons, name, "max_abs", float(threshold),
                      exact, "compare[].max_abs_diff_int", exact <= threshold)
    v = _num(c.get("max_abs_diff"))
    if str(c.get("elem") or "") in _INT_ELEMS and v is not None \
            and v >= 2.0 ** 53:
        return _check(checks, reasons, name, "max_abs", float(threshold), v,
                      "compare[]", None,
                      "an integer difference of 2^53 or more has no exact "
                      "float, and this row carries no exact one "
                      "(max_abs_diff_int): rerun the compare on this serve")
    ok = (v is not None and v == v and v <= float(threshold))
    return _check(checks, reasons, name, "max_abs", float(threshold), v,
                  "compare[]", None if v is None else ok,
                  "max_abs_diff is missing/malformed")


def _within_tol_reason(name: str, c: dict, rb: int) -> str:
    """Why a row's ``within_tol`` is false, matching the row: ``n_bad`` counts only compared
    elements, so an unverified tail or differing bits must be said. Words only."""
    nb = c.get("n_bad")
    mad = _num(c.get("max_abs_diff"))
    at, rt = _num(c.get("atol")), _num(c.get("rtol"))
    tol = "atol %s, rtol %s; max_abs_diff %s" % (
        _fmt(at) if at is not None else "?",
        _fmt(rt) if rt is not None else "?",
        _fmt(mad) if mad is not None else "?")
    if c.get("differs_beyond_window"):
        return ("%s: the %d compared elements are identical, but the "
                "whole-buffer digests differ: the difference lies past them, "
                "was never value-compared, and no tolerance covers it "
                "(fail-closed; %s)" % (name, rb, _whole_how(c)))
    if c.get("tail_unverified") or c.get("unverified_beyond_window"):
        head = ("%s of the %d compared elements beyond the tolerance (%s)"
                % (nb if nb is not None else "?", rb, tol))
        why = ("the whole-buffer digests differ" if c.get("tail_unverified")
               else "no whole-buffer digest vouches for them")
        return ("%s: %s, but the buffer is longer than the compared elements "
                "and %s: the rest was never value-compared, so no tolerance "
                "covers the whole buffer (fail-closed; %s)"
                % (name, head, why, _whole_how(c)))
    if nb == 0:
        return ("%s: 0 element(s) beyond the tolerance by value (%s over %d "
                "compared elements), but the bits differ (signed zeros or NaN "
                "payloads) where this comparison asks for bit-exactness"
                % (name, tol, rb))
    return ("%s: %s element(s) beyond the tolerance (%s over %s)"
            % (name, nb if nb is not None else "?", tol, _over(c, rb)))


def evaluate(compare: Any, *,
             predicate: Optional[dict] = None,
             numscope_summary: Optional[dict] = None,
             expected_outputs: Optional[Iterable[str]] = None,
             input_transform: Any = None,
             ref_input_transform: Any = None) -> Dict[str, Any]:
    """The verdict: pure, deterministic, fail-closed.

    ``compare`` is /api/sassrun's per-buffer list; ``predicate`` the stored acceptance or None
    (per-row tolerance); ``numscope_summary`` the tier-2 MultiOutputReport.summary();
    ``expected_outputs`` catches a compare covering fewer buffers than the run;
    ``input_transform`` / ``ref_input_transform`` must agree, unrelaxably.

    Returns {pass, tier, reasons[], evaluated{name: {...}}, predicate}, plus ``input_transform``
    when recorded and ``notes[]`` when a pin passed on a window. ``reasons`` is empty iff
    ``pass``; ``tier`` is 2 when any check needed tier-2 evidence."""
    reasons: List[str] = []
    notes: List[str] = []
    evaluated: Dict[str, Any] = {}
    tier = 1
    applied_transform = input_transform_of(input_transform) \
        or input_transform_of(ref_input_transform)

    def _out(result: Dict[str, Any]) -> Dict[str, Any]:
        if applied_transform is not None:
            result["input_transform"] = applied_transform
        return result

    # a predicate refused at authoring must not relax anything here either
    if predicate is not None:
        errs = validate_predicate(predicate)
        if errs:
            return _out({"pass": False, "tier": 1,
                         "reasons": ["stored predicate is invalid: " + e
                                     for e in errs],
                         "evaluated": {}, "predicate": predicate})

    # Same inputs first: a shape-of-evidence question no tolerance explains away.
    mixed = input_transform_problem(input_transform, ref_input_transform)
    if mixed is not None:
        return _out({"pass": False, "tier": 1, "reasons": [mixed],
                     "evaluated": {}, "predicate": predicate})

    problems = _structural_problems(compare, expected_outputs, predicate)
    if problems:
        return _out({"pass": False, "tier": 1, "reasons": problems,
                     "evaluated": {}, "predicate": predicate})

    ns_outputs = {}
    if isinstance(numscope_summary, dict):
        o = numscope_summary.get("outputs")
        if isinstance(o, dict):
            ns_outputs = o

    comparable = 0
    all_pass = True
    for c in compare:
        name = c["name"]
        role = c.get("role")
        if not judged_as_output(c, predicate):
            evaluated[name] = {"role": "input", "skipped": True}
            continue
        demoted = role == "input"           # the plan's outputs left it out
        if demoted:
            role = "output"
            notes.append("%s: the plan's outputs call it an input, but the "
                         "kernel writes it, so the pinned predicate judges "
                         "it" % name)
        if c.get("probe"):
            # a plan probe changes every launch: never compared (docs/LAUNCH_PLAN.md §1.11)
            evaluated[name] = {"role": "probe", "skipped": True,
                               "verified": False}
            if predicate is not None:
                # a pin judges every written buffer and a probe is never verified
                reasons.append("%s: a plan probe under a pinned predicate: "
                               "the pin judges every buffer the kernel "
                               "writes, and a probe is never verified "
                               "(fail closed)" % name)
                all_pass = False
            continue
        if _not_judged(c, predicate):
            # the plan judges nothing here
            evaluated[name] = {"role": "not_judged", "skipped": True,
                               "verified": False,
                               "why": str(c["not_judged"])[:200]}
            continue
        comparable += 1
        rb = c["read_back"]
        n_judged = _judged_elements(c)
        checks: List[dict] = []
        out_pass = True
        tol = _resolve_tol(predicate, name)

        if _nothing_compared(c):
            # no number to judge under any tolerance: unverified, and the other buffers still judged
            out_pass = _check(checks, reasons, name, "whole_buffer", True, False, "compare[]",
                              None, _nothing_compared_reason(c))
        elif tol is None:
            # No pin: the row's own tolerance decides. A pin naming no tolerance for this
            # output leaves it bit-identical, never the row's tolerance.
            wt = c.get("within_tol") if predicate is None else None
            if wt is None:
                ok = c.get("identical") is True
                if not ok:
                    fdi = c.get("first_diff_index")
                    mad = _num(c.get("max_abs_diff"))
                    reasons.append(
                        "%s: NOT bit-identical (first diff at index %s, "
                        "max_abs_diff %s over %s)%s"
                        % (name, fdi if fdi is not None else "?",
                           _fmt(mad) if mad is not None else "?", _over(c, n_judged),
                           "" if predicate is None else
                           " — the pinned predicate names no tolerance for "
                           "this output, so it must be bit-identical"))
                checks.append({"key": "identical", "threshold": True,
                               "observed": c.get("identical"),
                               "source": "compare[]", "pass": ok})
            else:
                ok = wt is True
                if not ok:
                    reasons.append(_within_tol_reason(name, c, n_judged))
                checks.append({"key": "within_tol", "threshold": True,
                               "observed": wt, "source": "compare[]",
                               "pass": ok})
            out_pass = ok
        elif c.get("identical") is True:
            # bit-identical satisfies every tolerance: no relaxation consumed
            checks.append({"key": "identical", "threshold": True,
                           "observed": True, "source": "compare[]",
                           "pass": True})
        else:
            ns = ns_outputs.get(name)
            gap = _uncovered_tail(c, rb)
            if gap is not None:
                out_pass &= _check(checks, reasons, name, "whole_buffer", True,
                                   False, "compare[].digest", None, gap)
            tier2 = [k for k in ("max_ulp", "exact_pct") if k in tol]
            window_only = bool(tier2 and c.get("whole_by") and rb < n_judged)
            if window_only:
                # numscope reads the read-back elements; the GPU server judged the rest by tolerance
                out_pass &= _check(
                    checks, reasons, name, "whole_buffer", True, False, "numscope", None,
                    "%s is measured on the %d read-back elements only, and the GPU server "
                    "compared all %d by tolerance alone, so it cannot certify the rest "
                    "(fail-closed; read the whole buffer back to judge it)"
                    % (" and ".join(tier2), rb, n_judged))
            if "max_abs" in tol:
                out_pass &= _max_abs_check(checks, reasons, name, c,
                                           tol["max_abs"])
            if "max_rel" in tol:
                v = None if c.get("inexact_int") else _num(c.get("max_rel_diff"))
                ok = (v is not None and v == v and v <= float(tol["max_rel"]))
                out_pass &= _check(checks, reasons, name, "max_rel",
                                   float(tol["max_rel"]), v, "compare[]",
                                   None if v is None else ok,
                                   _INEXACT_INT if c.get("inexact_int")
                                   else "max_rel_diff is missing/malformed")
                # max_rel_diff covers nonzero references only; a difference from a zero reference
                # has no relative error and is beyond any relative limit (a saved row without the
                # count had none to report)
                zero_ref = c.get("zero_ref_diffs") or 0
                if zero_ref:
                    out_pass &= _check(checks, reasons, name, "zero_ref_diffs", 0,
                                       zero_ref, "compare[]", False,
                                       None)
            if "max_ulp" in tol and not window_only:
                tier = 2
                prob = _float_evidence_problem(ns, rb)
                v = None
                if prob is None:
                    ulp = ns.get("ulp")
                    v = _num(ulp.get("p100")) if isinstance(ulp, dict) \
                        else None
                    if v is None or v != v or v < 0:
                        prob = ("ULP p100 is missing/NaN/negative (%r) — "
                                "an empty or malformed spectrum fails "
                                "closed" % v)
                if prob is not None:
                    out_pass &= _check(checks, reasons, name, "max_ulp",
                                       float(tol["max_ulp"]), v, "numscope",
                                       None, prob)
                else:
                    out_pass &= _check(checks, reasons, name, "max_ulp",
                                       float(tol["max_ulp"]), v,
                                       "numscope.ulp.p100",
                                       v <= float(tol["max_ulp"]))
            if "exact_pct" in tol and not window_only:
                tier = 2
                want = float(tol["exact_pct"])
                if _too_fine(want, rb):
                    out_pass &= _check(
                        checks, reasons, name, "exact_pct", want, None,
                        "numscope", None,
                        "exact_pct %s is finer than this buffer's %d-sample "
                        "granularity (%s%%)"
                        % (_fmt(want), rb, _fmt(100.0 / rb)))
                else:
                    prob, pct, src = _exact_pct_evidence(ns, rb)
                    if prob is not None:
                        out_pass &= _check(checks, reasons, name, "exact_pct",
                                           want, pct, "numscope", None, prob)
                    else:
                        out_pass &= _check(checks, reasons, name, "exact_pct",
                                           want, pct, "numscope." + src,
                                           pct >= want)
            if not checks:
                # never let "no checks ran" read as PASS
                reasons.append("%s: tolerance resolved to no checks — "
                               "failing closed" % name)
                out_pass = False

        evaluated[name] = {"role": role or "output", "read_back": rb,
                           "identical": c.get("identical"),
                           "checks": checks, "pass": out_pass}
        if c.get("whole_by"):
            evaluated[name]["judged_elements"] = n_judged
        if demoted:
            evaluated[name]["plan_role"] = "input"
        basis = _sample_basis(c, rb) if predicate is not None else None
        if basis is not None and out_pass:
            # a pass on a sample says so in `notes` (reasons stay empty on a pass)
            evaluated[name]["basis"] = basis
            notes.append("%s: passed on a %s" % (name, basis))
        if c.get("within_tol") is not None:
            evaluated[name]["within_tol"] = c.get("within_tol")
        all_pass &= out_pass

    if comparable == 0:
        reasons.append("no output-role buffers were compared — an empty "
                       "comparable set fails closed")
        all_pass = False

    out = {"pass": bool(all_pass), "tier": tier, "reasons": reasons,
           "evaluated": evaluated, "predicate": predicate}
    if notes:
        out["notes"] = notes
    return _out(out)
