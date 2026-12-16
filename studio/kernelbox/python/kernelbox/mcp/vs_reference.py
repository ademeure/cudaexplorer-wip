"""``results[i].benchmark.vs_reference``: the call on a batch A/B.

An item naming ``repeat.reference {item: k}``, benchmarked like item k in the
same dispatch on the same board, gets kbox's own A/B rule
(``paired_verdict`` over one round: the summed ci95 of the two means, floored
at the coarser timer step), as ``kbox sass ab`` and KernelScope use. No call
(``why`` instead) across two boards, for withheld or unchecked timing, a
failed item, outputs known to differ (a faster wrong kernel is not faster),
or different work or timing. Plans that launch differently still get a call,
with ``launch_differs: true``.
"""
from __future__ import annotations

import json
import math

RULE = ("kbox paired_verdict, one round: the mean difference against the "
        "summed ci95 of the two means, floored at the timer step")
TIME_BASIS = "per_launch"
_CALLS = ("FASTER", "SLOWER", "PARITY", "INCONCLUSIVE")
#: How an item was timed: a difference makes two medians of different things.
_TIMING_ECHOES = ("launches_per_sample", "l2_start", "l2_mode")
_WORK_KEYS = ("inputs", "seed", "n")
_LAUNCH_ITEM_KEYS = ("cooperative", "kernel_scratch_mib", "per_step_dispatch")
CAVEAT = ("the two items launch differently ({keys}): the call compares the "
          "two plans' times per launch on the same inputs and board, not "
          "one kernel against another at one launch shape")


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _ms_stats(b: dict):
    need = ("mean_ms", "median_ms", "mean_ci95_ms", "iters")
    if not isinstance(b, dict) or any(_num(b.get(k)) is None for k in need):
        return None
    return {k: float(b[k]) if k != "iters" else int(b[k]) for k in need}


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == \
        json.dumps(b, sort_keys=True, default=str)


def _outputs_of(p: dict) -> list:
    out = []
    for o in p.get("outputs") or []:
        if isinstance(o, dict):
            out.append((o.get("spec"), o.get("seed")))
        else:
            out.append((o, None))
    return out


def _work_differs(pa: dict, pb: dict) -> list:
    keys = [k for k in _WORK_KEYS if not _same(pa.get(k), pb.get(k))]
    if not _same(_outputs_of(pa), _outputs_of(pb)):
        keys.append("outputs")
    return keys


def _launch_differs(pa: dict, pb: dict) -> list:
    # A step's kernel is the A/B's subject, not a launch key.
    keys = set(k for k in _LAUNCH_ITEM_KEYS if not _same(pa.get(k), pb.get(k)))
    plan_a = pa.get("plan") if isinstance(pa.get("plan"), dict) else {}
    plan_b = pb.get("plan") if isinstance(pb.get("plan"), dict) else {}
    for k in set(plan_a) | set(plan_b):
        if k != "steps" and not _same(plan_a.get(k), plan_b.get(k)):
            keys.add(k)
    sa = plan_a.get("steps") if isinstance(plan_a.get("steps"), list) else []
    sb = plan_b.get("steps") if isinstance(plan_b.get("steps"), list) else []
    if len(sa) != len(sb):
        keys.add("steps")
    else:
        for x, y in zip(sa, sb):
            x = x if isinstance(x, dict) else {}
            y = y if isinstance(y, dict) else {}
            keys.update(k for k in set(x) | set(y)
                        if k != "kernel" and not _same(x.get(k), y.get(k)))
    return sorted(keys)


def _counts(v) -> int:
    if not isinstance(v, dict):
        return 0
    return sum(int(x) for x in v.values()
               if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0)


def _outputs_differ(rep) -> str | None:
    """Why the outputs are known to differ from the reference's (a report-only
    compare too), or None."""
    if not isinstance(rep, dict):
        return None
    tol = rep.get("tolerance")
    if isinstance(tol, dict):
        n_bad = _counts(tol.get("n_bad"))
        if tol.get("ok") is False or n_bad:
            return (f"tolerance n_bad {n_bad}" if n_bad
                    else "tolerance.ok false")
        return None
    words = _counts(rep.get("wrong_words"))
    if rep.get("wrong") is True or words:
        return f"wrong_words {words}" if words else "repeat.wrong"
    return None


def _timing_differs(ba: dict, bb: dict, pa: dict, pb: dict) -> list:
    from rsi_core.l2_policy import l2_prep_mismatch, l2_prep_of
    keys = [k for k in _TIMING_ECHOES if ba.get(k) != bb.get(k)]
    if l2_prep_mismatch(l2_prep_of(ba), l2_prep_of(bb)):
        keys.append("l2_prep")
    ta = ba.get("timer") if isinstance(ba.get("timer"), dict) else {}
    tb = bb.get("timer") if isinstance(bb.get("timer"), dict) else {}
    if ta.get("kind") != tb.get("kind"):
        keys.append("timer")
    wa = (pa.get("benchmark") or {}).get("wall_time")
    wb = (pb.get("benchmark") or {}).get("wall_time")
    if bool(wa) != bool(wb):
        keys.append("wall_time")
    return keys


def _timing_refusal(i: int, r: dict) -> str | None:
    from kerneltools import ab_verdict as rr
    b = r.get("benchmark")
    if not isinstance(b, dict):
        return f"item {i} was not timed (no benchmark)"
    if b.get("withheld"):
        return f"item {i}'s timing was withheld: {b['withheld']}"
    chk = rr.timed_launch_check(r)
    if chk.get("ok") is False:
        return f"item {i}'s timing failed its check: {chk.get('why')}"
    if chk.get("checked") is not True:
        unchecked = isinstance(b.get("verify"), dict) and (
            b["verify"].get("unchecked") or b["verify"].get("rewrite_unchecked"))
        word = "unchecked" if unchecked else "not checked"
        return f"item {i}'s timing is {word}: {chk.get('why')}"
    if _ms_stats(b) is None:
        return (f"item {i}'s benchmark lacks mean, median, mean_ci95 or "
                "iters (a worker older than the rule)")
    return None


def _math_differs(rk: dict, r: dict, k: int, i: int) -> str | None:
    """The warning when the two items' sources compiled with different math; None when
    they match or either result names none (a cubins item: no guess)."""
    from rsi_core.mathmode import math_mismatch_warning
    ma, mb = rk.get("math"), r.get("math")
    if not isinstance(ma, dict) or not isinstance(mb, dict):
        return None
    return math_mismatch_warning(ma.get("flags"), mb.get("flags"),
                                 labels=(f"item {k}", f"item {i}"))


def verdict(results: list, payloads: list, i: int) -> dict | None:
    """None when item i names no reference or was not benchmarked."""
    from kernelbox.one_off_run import repeat_reference
    p = payloads[i] if i < len(payloads) else None
    r = results[i] if i < len(results) else None
    ref = repeat_reference(p)
    # A benchmark block, not the request's truthiness: ``benchmark: {}`` is timed.
    if not isinstance(ref, dict) or not isinstance(p, dict) \
            or not isinstance(r, dict) or not isinstance(r.get("benchmark"), dict):
        return None
    k = ref.get("item")
    out = {"item": k, "rule": RULE, "time": TIME_BASIS}

    def no(why: str) -> dict:
        out.update(call=None, why=why)
        out.setdefault("launch_differs", None)
        return out
    if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < i:
        return no(f"repeat.reference names no earlier item ({k!r})")
    rk, pk = results[k], payloads[k]
    if not isinstance(rk, dict) or not isinstance(pk, dict):
        return no(f"item {k} returned no result")
    # first, before any refusal: two maths explain a time and an output that differ
    math_warn = _math_differs(rk, r, k, i)
    if math_warn:
        out["caveat"] = math_warn
    if not isinstance(rk.get("benchmark"), dict):
        return no(f"item {k} was not timed (no benchmark): time both items "
                  "for a call")
    differs = _outputs_differ(r.get("repeat"))
    if differs:
        return no(f"item {i}'s outputs differ from item {k}'s ({differs}): a "
                  "faster wrong kernel is not faster")
    for j, rj in ((k, rk), (i, r)):
        if rj.get("ok") is not True:
            return no(f"item {j} is not ok: the time of a failed item is no "
                      "verdict")
    for j, rj in ((k, rk), (i, r)):
        why = _timing_refusal(j, rj)
        if why:
            return no(why)
    ga = rk.get("gpu") if isinstance(rk.get("gpu"), dict) else {}
    gb = r.get("gpu") if isinstance(r.get("gpu"), dict) else {}
    if not ga.get("uuid") or not gb.get("uuid"):
        return no("a result names no gpu.uuid: the two times cannot be shown "
                  "to come from one board")
    if ga["uuid"] != gb["uuid"]:
        return no(f"item {k} and item {i} ran on another GPU each "
                  f"({ga['uuid']}, {gb['uuid']}): run them in one dispatch")
    ba, bb = rk["benchmark"], r["benchmark"]
    timing = _timing_differs(ba, bb, pk, p)
    if timing:
        return no("the two items were timed differently ("
                  + ", ".join(timing) + "): their times are of different things")
    work = _work_differs(pk, p)
    if work:
        return no("the two items time different work (" + ", ".join(work)
                  + " differ): give both the same inputs, seed and n")
    launch = _launch_differs(pk, p)
    out["launch_differs"] = bool(launch)
    if launch:
        out["launch_keys"] = launch
        caveat = CAVEAT.format(keys=", ".join(launch))
        out["caveat"] = f"{math_warn}; {caveat}" if math_warn else caveat
    from kerneltools import ab_verdict as rr
    sa, sb = _ms_stats(ba), _ms_stats(bb)
    facts = rr.gpu_facts(gb)
    qs = [q for q in (_num(rr.timer_summary(x, facts).get("quantum_us"))
                      for x in (ba, bb)) if q is not None]
    q_us = max(qs) if qs else None
    v = rr.paired_verdict([sa], [sb], quantum_ms=q_us / 1e3 if q_us else None)
    ma = sa["mean_ms"]
    out["call"] = v["call"] if v.get("call") in _CALLS else "INCONCLUSIVE"
    # delta = A - B: positive means item i is faster, hence the minus.
    out["delta_pct"] = -100.0 * v["delta_mean_ms"] / ma if ma else None
    out["noise_pct"] = (100.0 * v["noise_ms"] / ma
                        if ma and _num(v.get("noise_ms")) is not None else None)
    out["ref_mean_us"] = _num(ba.get("mean_us")) or sa["mean_ms"] * 1e3
    out["mean_us"] = _num(bb.get("mean_us")) or sb["mean_ms"] * 1e3
    for key in ("noise_method", "within_quantum", "inconclusive"):
        if v.get(key) is not None:
            out[key] = v[key]
    if q_us:
        out["quantum_us"] = q_us
    return out


def stamp(results: list, payloads: list) -> None:
    """In place; never raises: a verdict that cannot be built says why."""
    if not isinstance(results, list) or not isinstance(payloads, list):
        return
    for i in range(min(len(results), len(payloads))):
        try:
            v = verdict(results, payloads, i)
        except Exception as e:                       # noqa: BLE001
            r = results[i]
            if not (isinstance(r, dict) and isinstance(r.get("benchmark"), dict)):
                continue
            ref = (payloads[i].get("repeat") or {}).get("reference") \
                if isinstance(payloads[i], dict) else None
            v = {"item": ref.get("item") if isinstance(ref, dict) else None,
                 "call": None, "launch_differs": None, "rule": RULE,
                 "time": TIME_BASIS,
                 "why": f"the paired verdict failed: {e!r}"[:200]}
        if v is not None:
            results[i]["benchmark"]["vs_reference"] = v
