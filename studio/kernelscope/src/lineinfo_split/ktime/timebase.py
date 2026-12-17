"""ktime time base: the global timer beside the exit block's clock stamps (docs/KTIME_PLAN.md
D5, D11: ``warps[].t0_ns``, ``warps[].t_exit_ns``, ``summary.clock_ghz``).

The exit block reads SR_CLOCKLO and SR_GLOBALTIMERLO back to back at its start and end, so
each warp gives rate = clock span / timer span in GHz. The run's rate (``clock_ghz.mean``) is
the pooled ratio (sum of clock spans over sum of timer spans): each timer span's rounding is
zero-mean, so its bias is only a ratio estimator's, ~(32 ns)^2 / 12 / span^2 per warp divided
by the warps pooled, while a mean of per-warp ratios keeps the whole per-warp bias.

A warp enters when its block spans RATE_MIN_NS in cycles at the nominal rate (or a first-pass
pooled rate): selecting on the exact quantity, never the tick-rounded one, which would drop
spans that rounded down and pull the rate low. If none qualifies every warp enters and
``clock_ghz.rule`` says so.

Entry time: ``timer_ns - (clock - entry) / rate`` from each timer word, averaged (two reads
average their rounding); ``t_exit_ns = t0_ns + total / rate``. Both are absolute in the
reference launch's (shard 0's) timer domain, unwrapped around the launch's median word.

The body's rate (D5 entry timer): a detailed capture also reads the timer right behind the
entry stamp with the fixed-latency CS2R.32, so (entry stamp, entry timer) and the block's
start pair span the whole body and its rate is measured (``body_rate``) by the same pooled
estimator. It is ``clock_ghz.body`` when its relative standard error is within BODY_MAX_SE,
else the nominal (``body_source`` says why; ``body_fit`` keeps the measurement, with E0560's
cross-warp ``exit_pairs_ghz`` as a check reading no entry timer).

Without a qualifying body fit or a nominal (sm_89, sm_80), the block's own rate is the body only
when some block spans RATE_MIN_TICKS: blocks shorter than a 1024 ns tick read a ratio that any
offset between a block's timer and clock reads dominates (an L4 capture read 4.54 GHz against
2.05 over its same-SM pairs, and laid every warp on an axis stretched 2.2x). Then the body is the
cross-warp block-start rate (``exit_pairs``: per (launch, SM), block-start timer against
block-start clock over FIT_TICKS or more, which a fixed read offset does not move), else the
capture has no time base.

Why pooled and why CS2R (B200): a within-SM regression over all warps left ~1.7 us residuals
on a 7 ms kernel (the clock drifts 0.1 % over a long launch), and S2UR reads landed ~220-280 ns
late for warps entering during an exit storm; with CS2R.32 they lag 0-6 ns and every
estimator agrees. E0560 read the block's rate 2-5 % under nominal in exit bursts and took the
body as nominal; the entry timer showed the whole short launch ran 1.8 % under nominal (a GPU
throttled or still ramping), and a 7 ms kernel's low block ratio is a late end-timer read, not
a clock. The block rate stays the cross-check (``mean``) and the fallback without a nominal.

Exits phase-locked to the timer (a spin on %globaltimer) round every block alike, so the
pooled ratio is unbiased only for random tick phase; a body of microseconds spans dozens of
ticks and barely moves. SR_GLOBALTIMERLO wraps every 4.29 s: words within 2.1 s of the
launch's median read right. The SM clock is one chip-wide domain (per-TPC counters differ
only in epoch); ``clock_ghz.per_sm`` shows it.
"""
from __future__ import annotations

from math import fsum, sqrt
from typing import Iterable, Optional

import numpy as np

from .model import GLOBALTIMER_TICK_NS, SM_GHZ_NOMINAL, globaltimer_tick_ns
# The fewest timer ticks one SM's block starts must span for a cross-warp rate.
FIT_TICKS = 8

# D12: ``on`` reads the timer, ``off`` keeps the block at its two clock stamps.
TIMEBASE_MODES = ("on", "off")
# A warp's block span (ns at nominal) before its ratio enters: 7 ticks, rounding under 15 %.
RATE_MIN_NS = 7 * GLOBALTIMER_TICK_NS
RATE_MIN_TICKS = 7
# The body fit is ``clock_ghz.body`` only within this relative standard error (one warp's
# ~1.3 us body reaches it at the 32 ns tick).
BODY_MAX_SE = 0.01
# A uniform rounding's standard deviation, in ticks.
_SIGMA_TICK = 1 / sqrt(12)
# ``body_fit.reason`` -> the few words ``body_source`` says (it rides compact replies).
BODY_REASON_TEXT = {
    "no_entry_timer": "this run read no entry timer",
    "short_bodies": "the warps' bodies are too short to measure",
    "no_slope": "the timer did not advance over the bodies",
    "coarse": "too few timer ticks to measure it",
}
_U32 = 1 << 32
# No SM clock runs faster (GHz): what bounds an unambiguous 32-bit clock step without a nominal.
_GHZ_CEILING = 4.0


def span_u32(end: int, start: int) -> int:
    """Wrap-safe ``end - start`` of two u32 words."""
    return (int(end) - int(start)) % _U32


def unwrap_ref(values: Iterable[int]) -> Optional[int]:
    """The reference a launch's timer words unwrap around: their lower median, or None."""
    v = sorted(int(x) for x in values)
    return v[len(v) // 2] if v else None


def unwrap(value: int, ref: int) -> int:
    """A u32 timer word as an int within half the counter of ``ref``."""
    d = (int(value) - int(ref)) % _U32
    return int(ref) + (d - _U32 if d >= _U32 // 2 else d)


# The pooled estimators over ~50k samples a capture: the integer work (spans, unwraps, groups,
# orders) runs on int64 columns, exactly; every float is the same Python arithmetic as before.

def _col(rows: list, key: str) -> np.ndarray:
    """One field of every row as int64: :func:`samples` words and spans are ints (u32), and
    anything else refuses here rather than being cut to an int."""
    vals = [r[key] for r in rows]
    if not set(map(type, vals)) <= {int}:
        raise TypeError(f"timebase: {key} must be int words, as samples() gives them")
    return np.array(vals, np.int64)


def _unwrap_all(words: np.ndarray, ref) -> np.ndarray:
    """:func:`unwrap` of every word (``ref`` one for all, or one per word)."""
    d = (words - ref) % _U32
    return ref + np.where(d >= _U32 // 2, d - _U32, d)


def _groups(rows: list, key) -> dict:
    """``{the rows' own key: [row index]}``, in first-row order."""
    by: dict = {}
    for i, r in enumerate(rows):
        by.setdefault(key(r), []).append(i)
    return by


def _refs(rows: list, ts: np.ndarray) -> dict:
    """``{shard: unwrap_ref of its rows' ts}``."""
    return {sh: int(np.sort(ts[at])[len(at) // 2])
            for sh, at in _groups(rows, lambda r: r["shard"]).items()}


def samples(records: Iterable[dict], entry_slot: Optional[int],
            block_slots, timer_slots, shard: int = 0,
            entry_timer_slot: Optional[int] = None) -> list:
    """One sample per captured record carrying every word: the block's clock and timer spans,
    the raw words, the entry stamp and (``et``) the entry timer word. ``records``:
    ``merge.decode_buffer`` rows; ``block_slots`` / ``timer_slots``: (start, end) indexes into
    ``clocks``; ``entry_timer_slot``: None without one. Unfired stamps (0) give no sample; an
    unfired entry stamp leaves ``entry`` and ``et`` None."""
    out = []
    if not block_slots or not timer_slots:
        return out
    bs_i, be_i = block_slots
    ts_i, te_i = timer_slots
    for r in records:
        if not r.get("exit_id"):
            continue
        clocks = r["clocks"]
        if max(bs_i, be_i, ts_i, te_i) >= len(clocks):
            continue
        bs, be, ts, te = clocks[bs_i], clocks[be_i], clocks[ts_i], clocks[te_i]
        # A clock of 0 is the unfired sentinel; a timer word of 0 is a stamp (a wrap lands there).
        if not bs or not be:
            continue
        e = clocks[entry_slot] if entry_slot is not None else None
        # The entry timer stands with the entry stamp it is read behind.
        et = (clocks[entry_timer_slot]
              if (e and entry_timer_slot is not None
                  and entry_timer_slot < len(clocks)) else None)
        out.append({"warp": r.get("warp"), "smid": r.get("smid"),
                    "shard": shard,
                    "clk": (int(be) - int(bs)) % _U32, "ns": (int(te) - int(ts)) % _U32,
                    "bs": bs, "be": be, "ts": ts, "te": te,
                    "entry": e if e else None, "et": et})
    return out


def body_rate(rows: list, arch: str) -> dict:
    """The body's own clock rate from every warp's (entry stamp, entry timer) and block-start
    pair; rows without ``et`` do not enter.

    -> {"ghz", "qualifies", "why", "reason", "n", "warps", "inverted", "rule", "method",
    "stderr_pct", "span_ns", "per_warp", "per_sm", "per_shard", "spread", "exit_pairs_ghz",
    "tick_ns"}. ``ghz``: the pooled ratio (None when no warp enters); ``qualifies``: within
    BODY_MAX_SE; ``inverted``: warps whose block timer precedes their entry timer (corrupt,
    left out); ``exit_pairs_ghz``: the cross-warp slope of block-start timer on clock per
    (launch, SM) spanning FIT_TICKS, or None."""
    tick = globaltimer_tick_ns(arch)
    nominal = SM_GHZ_NOMINAL.get(arch)
    have = [s for s in rows
            if s.get("et") is not None and s.get("entry") is not None]
    out = {"ghz": None, "qualifies": False, "why": None, "reason": None,
           "n": 0, "warps": len(have), "inverted": 0, "rule": None,
           "method": ("pooled per-warp body ratio: the sum of (block-start "
                      "clock - entry clock) over the sum of (block-start "
                      "timer - entry timer), over the warps that enter"),
           "stderr_pct": None, "span_ns": None, "per_warp": None,
           "per_sm": [], "per_shard": [], "spread": None,
           "exit_pairs_ghz": None, "tick_ns": tick}
    if not have:
        out["why"] = "no captured record carries an entry timer word"
        out["reason"] = "no_entry_timer"
        return out
    ts = _col(have, "ts")
    refs = _refs(have, ts)
    ref = np.array([refs[s["shard"]] for s in have], np.int64)
    t0, t1 = _unwrap_all(_col(have, "et"), ref), _unwrap_all(ts, ref)
    keep = np.flatnonzero(t1 >= t0)
    out["inverted"] = len(have) - len(keep)
    body = [have[i] for i in keep.tolist()]
    # an inverted sample's clock words are never read, as before
    bs = _col(body, "bs")
    clk_b = (bs - _col(body, "entry")) % _U32
    ns_b = (t1 - t0)[keep]
    ns_all = int(ns_b.sum())
    first = nominal or (int(clk_b.sum()) / ns_all if ns_all > 0 else None)
    out["exit_pairs_ghz"] = _exit_pairs_fit([(s["shard"], s["smid"]) for s in body], ts[keep],
                                            bs, refs, FIT_TICKS * tick, first or 2.0)[0]
    min_ns = RATE_MIN_TICKS * tick
    if not first:
        out["reason"] = "short_bodies"
        out["why"] = (f"no warp's body spans one {tick} ns timer tick, and "
                      f"{arch} has no nominal clock to size the rule with")
        return out
    out["rule"] = (f"body span (entry stamp to block start) >= {min_ns} ns "
                   f"at {'the nominal' if nominal else 'the first-pass'} "
                   f"rate ({first:.4g} GHz)")
    keep = np.flatnonzero(clk_b >= min_ns * first)
    if not len(keep):
        out["reason"] = "short_bodies"
        out["why"] = (f"no warp's body spans {min_ns} ns ({RATE_MIN_TICKS} "
                      f"ticks of {tick} ns) at {first:.4g} GHz: a shorter "
                      f"body's ratio is coarser than the nominal")
        return out
    use = [body[i] for i in keep.tolist()]
    cu, nu = clk_b[keep], ns_b[keep]
    cl, nl = cu.tolist(), nu.tolist()
    clk = fsum(cl)
    ns = fsum(nl)
    out["n"] = len(use)
    if ns <= 0:
        out["reason"] = "no_slope"
        out["why"] = ("the timer did not advance over the entering bodies "
                      "(every body read one tick)")
        return out
    ghz = clk / ns
    # The estimator's relative standard error, never under the rounding's (two reads per warp,
    # tick / sqrt(12) each). Phases locked to the timer round every span alike, so for those
    # (and under three warps) the worst case is a tick per warp, all the same way.
    resid = [n - c / ghz for c, n in zip(cl, nl)]
    se_scatter = sqrt(fsum((c - ghz * n) ** 2 for c, n in zip(cl, nl))) / clk
    locked = (len(use) < 3 or fsum(r * r for r in resid) / len(resid)
              < (tick * _SIGMA_TICK) ** 2 / 2)
    se_round = (tick * len(use) / ns if locked
                else tick * _SIGMA_TICK * sqrt(2 * len(use)) / ns)
    se = max(se_scatter, se_round)
    ratios = sorted(c / n for c, n in zip(cl, nl) if n > 0)
    spans = sorted(nl)

    def pooled(key: str) -> list:
        by = _groups(use, lambda s: s[key])
        rows_ = []
        for k in sorted(by, key=lambda x: (x is None, x)):
            gn = fsum(nu[by[k]].tolist())
            rows_.append({key: k,
                          "ghz": round(fsum(cu[by[k]].tolist()) / gn, 4)
                          if gn > 0 else None,
                          "n": len(by[k])})
        return rows_
    per_sm = pooled("smid")
    sm_ghz = [r["ghz"] for r in per_sm if r["ghz"] is not None]
    out.update(
        ghz=round(ghz, 4), qualifies=se <= BODY_MAX_SE,
        stderr_pct=round(100 * se, 3),
        span_ns={"med": _pct(spans, 0.5), "max": spans[-1]},
        per_warp=({"p5": round(_pct(ratios, 0.05), 4),
                   "med": round(_pct(ratios, 0.5), 4),
                   "p95": round(_pct(ratios, 0.95), 4)} if ratios else None),
        per_sm=per_sm, per_shard=pooled("shard"),
        spread=(round(max(sm_ghz) - min(sm_ghz), 4)
                if len(sm_ghz) >= 2 else None))
    if not out["qualifies"]:
        out["reason"] = "coarse"
        out["why"] = (f"the ratio's standard error is {100 * se:.2f} % (over "
                      f"{100 * BODY_MAX_SE:g} %): {len(use)} warp(s), bodies "
                      f"of {spans[-1]} ns at most, against the {tick} ns "
                      f"tick")
    return out


def _exit_pairs_fit(keys: list, ts: np.ndarray, bs: np.ndarray, refs: dict, min_ns: float,
                    gauge: float, max_step_ns: Optional[float] = None,
                    tick: Optional[float] = None):
    """The cross-warp rate over block-start pairs: per (launch, SM) group of two or more warps
    spanning ``min_ns``, the timer regressed on the group-centred clock, sums pooled; None
    without a group. Clocks unwrap step by step in timer order, each step in the 2^32 window
    nearest the timer step at ``gauge`` GHz. ``max_step_ns``: with a gauge that may be far off
    (no nominal), a group splits where its block starts lie further apart in time than a
    32-bit clock step can say unambiguously; it never guesses the wrap count. Rows are columns:
    ``keys`` (shard, SM) per row, its raw timer and clock words; groups keep their first row's
    order, each walked in timer order (ties in row order).
    -> ``(ghz, rel_se)``: ``rel_se`` the rate's relative standard error, the larger of the
    residual scatter's and the ``tick``'s rounding (tick / sqrt(12) a timer word), None without
    a ``tick`` or a rate."""
    if not keys:
        return None, None
    first: dict = {}
    gid = np.fromiter((first.setdefault(k, len(first)) for k in keys), np.int64, len(keys))
    t = _unwrap_all(ts, np.array([refs[k[0]] for k in first], np.int64)[gid])
    order = np.lexsort((t, gid))
    gid, t, bs = gid[order], t[order], bs[order]
    new = np.r_[True, gid[1:] != gid[:-1]]
    if max_step_ns is not None:
        new[1:] |= (t[1:] - t[:-1]) > max_step_ns
    starts = np.flatnonzero(new)
    # each clock step wrap-safe in time order (a launch may outrun half the 32-bit clock): the
    # window nearer the timer step at the gauge, the plain one on a tie
    d = (bs[1:] - bs[:-1]) % _U32
    want = (t[1:] - t[:-1]) * gauge
    step = np.r_[0, np.where(np.abs(d - want) <= np.abs((d - _U32) - want), d, d - _U32)]
    step[starts] = 0
    cs = np.cumsum(step)
    cs -= np.repeat(cs[starts], np.diff(np.r_[starts, len(t)]))
    csl, tl = cs.tolist(), t.tolist()
    xx = xt = 0.0
    fitted = []                     # (clock offsets, timer offsets) per group, for the error
    for a, b in zip(starts.tolist(), np.r_[starts[1:], len(t)].tolist()):
        if b - a < 2:
            continue
        cs_, ts_ = csl[a:b], tl[a:b]
        if max(ts_) - min(ts_) < min_ns:
            continue
        mc, mt = fsum(cs_) / len(cs_), fsum(ts_) / len(ts_)
        xx += fsum((c - mc) ** 2 for c in cs_)
        xt += fsum((c - mc) * (u - mt) for c, u in zip(cs_, ts_))
        fitted.append(([c - mc for c in cs_], [u - mt for u in ts_]))
    if not (xx > 0 and xt > 0):
        return None, None
    ghz = xx / xt
    if tick is None:
        return round(ghz, 4), None
    # slope b = xt/xx ns a cycle; its error is the timer's over the clock spread: se(b)/b
    b = xt / xx
    # one common slope, an intercept per group: n - groups - 1 residual degrees of freedom. With
    # none (one group of two) the groups' agreement cannot be read: no error, so no rate.
    n = sum(len(c) for c, _t in fitted)
    dof = n - len(fitted) - 1
    if dof < 1:
        return round(ghz, 4), None
    resid = fsum((t - b * c) ** 2 for cs_, ts_ in fitted for c, t in zip(cs_, ts_))
    sigma = max(tick * _SIGMA_TICK, sqrt(resid / dof))
    return round(ghz, 4), sigma / sqrt(xx) / b


def _pooled(clk: np.ndarray, ns: np.ndarray) -> Optional[float]:
    """The pooled ratio of the rows' clock and timer spans (exact integer sums)."""
    total = int(ns.sum())
    return int(clk.sum()) / total if total > 0 else None


def _pct(v: list, q: float):
    v = sorted(v)
    n = len(v)
    return v[min(n - 1, max(0, int(q * n)))] if n else None


def clock_rate(rows: list, arch: str,
               body_why: Optional[str] = None) -> Optional[dict]:
    """The run's SM clock rate from the block samples, or None without one.

    -> {"mean", "spread", "n", "warps", "rule", "nominal", "body", "body_source", "method",
    "body_fit", "block_vs_body_pct", "body_vs_nominal_pct", "unit", "tick_ns", "per_warp":
    {"p5", "med", "p95"}, "per_sm", "per_shard"}. ``mean``: the block's pooled ratio;
    ``spread``: p95 - p5 of per-warp ratios (None under three). ``body``: the body's measured
    rate when it qualifies, else the nominal, else ``mean`` when some block spans
    RATE_MIN_TICKS, else the cross-warp block-start rate; ``method`` names which
    (``body_entry_exit_fit`` | ``nominal`` | ``block`` | ``exit_pairs``). None when none is
    known. ``body_why``: why samples carry no entry timer word (the runner's)."""
    rows = [s for s in rows if s["clk"] > 0]
    if not rows:
        return None
    nominal = SM_GHZ_NOMINAL.get(arch)
    tick = globaltimer_tick_ns(arch)
    min_ns = RATE_MIN_TICKS * tick
    clk, ns = _col(rows, "clk"), _col(rows, "ns")
    first = nominal if nominal else _pooled(clk, ns)
    if first:
        min_clk = min_ns * first
        use = np.flatnonzero(clk >= min_clk)
        rule = (f"block span >= {min_ns} ns at "
                f"{'the nominal' if nominal else 'the first-pass'} rate "
                f"({first:.4g} GHz)")
    else:
        use, rule = np.zeros(0, np.int64), "every warp"
    coarse = not len(use)
    if coarse:
        use = np.arange(len(rows))
        rule = (f"every warp (no block span reached {min_ns} ns: the "
                f"{tick} ns tick makes each ratio coarse and biased high by "
                f"~({tick} ns)^2 / 12 over the span squared; pooling divides "
                f"that by the warp count)")
    cu, nu = clk[use], ns[use]
    mean = _pooled(cu, nu)
    fit = (body_rate(rows, arch)
           if any(s.get("et") is not None for s in rows) else None)
    if fit is None:
        fit = {"ghz": None, "qualifies": False, "reason": "no_entry_timer",
               "why": body_why or "the build read no entry timer"}
    if mean is None and not fit["qualifies"] and nominal:
        # Every block read one tick and the body measured nothing: no rate at all.
        return None
    pairs = pairs_se = None
    if not fit["qualifies"] and not nominal and (mean is None or coarse):
        # The block cannot be the body: the cross-warp block-start rate, if any group spans it.
        ts = _col(rows, "ts")
        pairs, pairs_se = _exit_pairs_fit([(s["shard"], s["smid"]) for s in rows], ts,
                                          _col(rows, "bs"), _refs(rows, ts), FIT_TICKS * tick,
                                          mean or 2.0, max_step_ns=_U32 / 2 / _GHZ_CEILING,
                                          tick=tick)
        if pairs_se is None or pairs_se > BODY_MAX_SE:
            pairs = None         # a few block starts a few ticks apart: no rate to the 1 % bound
        if pairs is None:
            # Every block read one tick (or too few to trust), the body measured nothing and
            # no SM's block starts span FIT_TICKS: no rate at all, never the coarse block.
            return None
    ratios = sorted(c / n for c, n in zip(cu.tolist(), nu.tolist()) if n > 0)
    per_warp = ({"p5": round(_pct(ratios, 0.05), 4),
                 "med": round(_pct(ratios, 0.5), 4),
                 "p95": round(_pct(ratios, 0.95), 4)} if ratios else None)
    spread = (round(_pct(ratios, 0.95) - _pct(ratios, 0.05), 4)
              if len(ratios) >= 3 else None)
    short = BODY_REASON_TEXT.get(fit.get("reason"), "not measured")
    if fit["qualifies"]:
        body, method = fit["ghz"], "body_entry_exit_fit"
        body_source = (f"measured from this run's timer over {fit['n']} "
                       f"warp{'' if fit['n'] == 1 else 's'}")
    elif nominal:
        body, method = nominal, "nominal"
        body_source = f"the chip's nominal clock: {short}"
    elif pairs is not None:
        body, method = pairs, "exit_pairs"
        body_source = (f"the cross-warp rate of this run's block starts per SM, standard "
                       f"error {100 * pairs_se:.2f} % (no nominal clock for this chip, and no "
                       f"block spans {RATE_MIN_TICKS} ticks of {tick} ns): {short}")
    else:
        body, method = round(mean, 4), "block"
        body_source = (f"the exit block's rate from this run's timer (no "
                       f"nominal clock for this chip): {short}")
    use_rows = [rows[i] for i in use.tolist()]

    def pooled_list(key: str) -> list:
        by = _groups(use_rows, lambda s: s[key])
        out = []
        for k in sorted(by, key=lambda x: (x is None, x)):
            g = _pooled(cu[by[k]], nu[by[k]])
            if g is not None:
                out.append({key: k, "ghz": round(g, 4), "n": len(by[k])})
        return out
    return {"mean": round(mean, 4) if mean is not None else None,
            "spread": spread, "n": len(use),
            "warps": len(rows), "rule": rule, "nominal": nominal,
            # The rate every entry is worked back at.
            "body": body, "body_source": body_source, "method": method,
            "body_fit": fit,
            # E0560's claim, testable: block vs body, and body vs nominal.
            "block_vs_body_pct": (round(100 * (mean / fit["ghz"] - 1), 2)
                                  if fit.get("ghz") and mean else None),
            "body_vs_nominal_pct": (round(100 * (fit["ghz"] / nominal - 1), 2)
                                    if fit.get("ghz") and nominal else None),
            "unit": "GHz (cycles per ns): block clock span / block timer "
                    "span, pooled over the warps in the estimate",
            "tick_ns": tick,
            "per_warp": per_warp,
            "per_sm": pooled_list("smid"),
            "per_shard": pooled_list("shard")}


def entry_times(samples: list, rate: float, ref: int) -> dict:
    """``{warp: entry_time(sample, rate, ref)}`` for a launch's samples, in one pass."""
    rows = [s for s in samples if s.get("entry") is not None]
    if not rate or not rows:
        return {}
    e = _col(rows, "entry")
    ts, te = _unwrap_all(_col(rows, "ts"), ref), _unwrap_all(_col(rows, "te"), ref)
    from_start = ts - (_col(rows, "bs") - e) % _U32 / rate
    from_end = te - (_col(rows, "be") - e) % _U32 / rate
    return {s["warp"]: {"t0_ns": round(t0, 1), "start_ns": a, "end_ns": b}
            for s, t0, a, b in zip(rows, ((from_start + from_end) / 2).tolist(), ts.tolist(),
                                   te.tolist())}


def entry_time(sample: dict, rate: float, ref: int) -> Optional[dict]:
    """A warp's entry time and block timer words, absolute in the launch's timer domain (``ref``
    its unwrap reference). -> {"t0_ns", "start_ns", "end_ns"} or None."""
    if not rate or sample.get("entry") is None:
        return None
    ts = unwrap(sample["ts"], ref)
    te = unwrap(sample["te"], ref)
    e = sample["entry"]
    from_start = ts - span_u32(sample["bs"], e) / rate
    from_end = te - span_u32(sample["be"], e) / rate
    return {"t0_ns": round((from_start + from_end) / 2, 1),
            "start_ns": ts, "end_ns": te}
