"""``benchmark.power`` as both apps read it (studio/kernelbox/docs/BENCH_POWER.md).

KernelBox's GPU worker samples power during a timed item's launches and writes one
``benchmark.power`` block, beside the SM clock it read before and after them
(``benchmark.sm_clock_mhz``). This module is the one home of that contract's words: the request
key and its values with their check (:func:`check_power`), the capability, and the notes the
router writes for an older worker. It reads one block into a view with a fixed shape
(:func:`decode_power`, :func:`decode_sm_clock`), so KernelScope never reads KernelBox's dict by
bare key names, and it pools one arm's blocks over its timing rounds (:func:`pool_power`), as
kbox's A/B, climb and (from design milestone M4a) KernelScope's Compare do. KernelBox's
``power_sampler`` imports the words back, and ``kernelbox.remote_run`` re-exports ``pool_power``,
which moved here from it. It also holds the one rule that compares two sides' clocks and thermal
conditions over their rounds (:func:`clock_rule`, kbox's clock guard, and :func:`thermal_rule`,
docs/design/PHASED_TIMING.md section 9): KernelBox's ``clock_guard`` and KernelScope's Compare and
pair verdicts are adapters that shape its numbers into their own replies. Standard library only, and
importing it only defines things.
"""
from __future__ import annotations

import math
import statistics

__all__ = [
    "CAPABILITY", "CLOCK_GUARD_FRAC", "NOT_HONOURED", "POWER_STATES", "RAW_NOT_HONOURED",
    "RAW_VALUE", "REQUEST_KEY", "SETTLE_ROUNDS_APART", "THERMAL_CLOCK_FRAC", "THERMAL_START_C",
    "THERMAL_THROTTLE_SHARE", "VALUES", "arm_clock_mhz", "check_power", "clock_rule",
    "decode_power", "decode_sm_clock", "finite_number", "pool_power", "raw_handle",
    "round_clock_mhz", "thermal_rule",
]

#: the ``benchmark`` key that asks for power, the values it takes, and the one that adds the
#: readings themselves
REQUEST_KEY = "power"
RAW_VALUE = "raw"
VALUES = (True, False, RAW_VALUE)
#: the server_status capability of a KernelBox that samples power; a client sends the request key
#: only to a server that lists it
CAPABILITY = "run_cubin_power_samples"
#: what the KernelBox router writes when a worker sent no echo of the request
NOT_HONOURED = ("not honoured: the GPU worker is older than benchmark.power "
                "(no echo); redeploy the worker for power")
RAW_NOT_HONOURED = ("not honoured: the GPU worker is older than "
                    "benchmark.power \"raw\" (no echo)")

#: what :func:`decode_power` says a block is: sampled, off (the request or the server turned it
#: off), unavailable (the board or the worker gave no reading, and says why), absent (a server
#: that predates benchmark.power sent none) or unreadable (not a block at all)
POWER_STATES = ("sampled", "off", "unavailable", "absent", "unreadable")
# the numbers a sampled block may carry, each read as a finite number or None
_NUMBERS = ("interval_ms", "window_ms", "busy", "mean_w", "max_w", "energy_mj", "energy_mean_w")


def check_power(value, label: str = "benchmark.power") -> None:
    """Refuse anything but true, false or "raw" (0 or "off" is refused, not read as off)."""
    if not (value is True or value is False or value == RAW_VALUE):
        raise ValueError(f'{label} must be true, false or "raw", got {value!r:.40}')


def finite_number(v):
    """A finite number from a reply field, or None: replies are data."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


def pool_power(blocks: list) -> dict | None:
    """One arm's power over its rounds, or the first round's reason, or None."""
    got = [b for b in blocks if isinstance(b, dict)]
    if not got:
        return None
    nums = [b for b in got if finite_number(b.get("mean_w")) is not None
            or finite_number(b.get("energy_mean_w")) is not None]
    if not nums:
        said = next((b for b in got if {"off", "unavailable"} & set(b)), None)
        if said is not None:
            return dict(said)
        first = next((str(b["note"]) for b in got if b.get("note")), "")
        return {"rounds": len(got),
                "n": sum(int(finite_number(b.get("n")) or 0) for b in got),
                "note": "no round had readings enough for a mean"
                        + (" (" + first + ")" if first else "")}

    def med(xs):
        xs = sorted(xs)
        k = len(xs) // 2
        return xs[k] if len(xs) % 2 else (xs[k - 1] + xs[k]) / 2.0
    tops = [finite_number(b.get("max_w")) for b in nums]
    counters = {str(b.get("counter")) for b in nums}
    out = {"counter": counters.pop() if len(counters) == 1 else "mixed",
           "rounds": len(nums),
           "n": sum(int(finite_number(b.get("n")) or 0) for b in nums)}
    means = [finite_number(b.get("mean_w")) for b in nums
             if finite_number(b.get("mean_w")) is not None]
    if means:
        out["mean_w"] = round(med(means), 1)
    if any(t is not None for t in tops):
        out["max_w"] = max(t for t in tops if t is not None)
    busy = [finite_number(b.get("busy")) for b in nums if finite_number(b.get("busy")) is not None]
    if busy:
        out["busy"] = round(med(busy), 3)
    e_w = [finite_number(b.get("energy_mean_w")) for b in nums
           if finite_number(b.get("energy_mean_w")) is not None]
    if e_w:
        out["energy_mean_w"] = round(med(e_w), 1)
    throttle = sorted({str(x) for b in nums if isinstance(b.get("throttle"), list)
                       for x in b["throttle"]})
    if throttle:
        out["throttle"] = throttle
    notes = sorted({str(b["note"]) for b in nums if b.get("note")})
    if notes:
        out["note"] = notes[0] + (" (+%d more)" % (len(notes) - 1) if len(notes) > 1 else "")
    return out


def decode_power(block) -> dict:
    """One item's ``benchmark.power`` in a fixed shape, whatever the block holds: ``state`` (one
    of :data:`POWER_STATES`) and ``why``; ``counter``, ``n``, ``interval_ms``, ``window_ms``,
    ``busy``, ``mean_w``, ``max_w``, ``energy_mj`` and ``energy_mean_w`` (each a finite number,
    or None when the block lacks it); ``throttle`` (the reasons' names); ``note``; and ``raw``,
    the handle of the raw readings (:func:`raw_handle`) or None. A pooled block from
    :func:`pool_power` reads the same way."""
    out = {"state": "sampled", "why": None, "counter": None, "n": None,
           **{k: None for k in _NUMBERS}, "throttle": [], "note": None, "raw": None}
    if block is None:
        return dict(out, state="absent", why="not sampled (this server predates benchmark.power)")
    if not isinstance(block, dict):
        return dict(out, state="unreadable", why=f"not a power block ({block!r:.80})")
    for state in ("off", "unavailable"):
        if state in block:
            return dict(out, state=state, why=str(block[state]))
    if isinstance(block.get("counter"), str):
        out["counter"] = block["counter"]
    n = finite_number(block.get("n"))
    out["n"] = int(n) if n is not None else None
    for k in _NUMBERS:
        out[k] = finite_number(block.get(k))
    if isinstance(block.get("throttle"), list):
        out["throttle"] = [str(x) for x in block["throttle"]]
    if block.get("note"):
        out["note"] = str(block["note"])
    out["raw"] = raw_handle(block.get("raw"))
    return out


def raw_handle(raw) -> dict | None:
    """Where an item's raw power readings are: ``where`` "artifact" (``artifact_id``, ``item``
    and ``rows``, after the KernelBox router stored them), "inline" (``kind`` and ``rows``, with
    ``store_error`` when storing failed) or "unavailable" (``why``); None when none were asked."""
    if not isinstance(raw, dict):
        return None
    art = raw.get("artifact")
    rows = finite_number(raw.get("rows"))
    rows = int(rows) if rows is not None else None
    if isinstance(art, dict) and art.get("id"):
        item = raw.get("item")
        return {"where": "artifact", "artifact_id": str(art["id"]),
                "item": item if isinstance(item, int) and not isinstance(item, bool) else None,
                "rows": rows}
    if "data" in raw:
        out = {"where": "inline", "kind": raw.get("kind"), "rows": rows}
        if raw.get("store_error"):
            out["store_error"] = str(raw["store_error"])
        return out
    why = raw.get("unavailable") or raw.get("store_error") or (
        art.get("error") if isinstance(art, dict) else None)
    return {"where": "unavailable", "why": str(why) if why else "no readings and no reason"}


def decode_sm_clock(value) -> dict:
    """``benchmark.sm_clock_mhz`` in a fixed shape: ``before`` and ``after`` (the SM clock in MHz
    that NVML read before and after the timed launches, each a finite number or None) and
    ``unavailable`` (why neither was read, or None). A block that predates the key reads as
    unavailable, with that reason."""
    if value is None:
        return {"before": None, "after": None,
                "unavailable": "not read (this server predates benchmark.sm_clock_mhz)"}
    if not isinstance(value, dict):
        return {"before": None, "after": None,
                "unavailable": f"not a clock record ({value!r:.80})"}
    why = value.get("unavailable")
    return {"before": finite_number(value.get("before")),
            "after": finite_number(value.get("after")),
            "unavailable": str(why) if why else None}


# ── two sides' clocks and thermal conditions (design section 9) ──────

#: kbox's clock guard: two sides whose sampled SM clocks differ by more than this share of the lower
#: one, both in the median paired round and between the sides' medians, are flagged
CLOCK_GUARD_FRAC = 0.02
#: the thermal check's limits, pre-registered in design section 9 before any M5 data: starting
#: temperatures (pre's start) more than this many degrees C apart, the width of the settle rule's
#: temperature band (kerneltools.phased_stats.SETTLE["temp_c"])
THERMAL_START_C = 3.0
#: measured-phase time-weighted SM clocks more than this share of the lower apart, the clock guard's
THERMAL_CLOCK_FRAC = CLOCK_GUARD_FRAC
#: a throttle reason's measured-phase share more than this far apart (0.10 is 10 percentage points),
#: the step design section 13.5 uses to attribute a warm-up difference to power
THERMAL_THROTTLE_SHARE = 0.10
#: unsettled-round counts more than this far apart ("settling differed between sides")
SETTLE_ROUNDS_APART = 1
# shares and temperatures are compared at this many decimals, so a difference of exactly the
# limit is never over it by a float's last bit
_PLACES = 6


def round_clock_mhz(block):
    """One round's SM clock in MHz: the mean of the finite readings in its ``sm_clock_mhz`` (before
    and after the timed launches), or None. ``block`` is the round's benchmark block, or anything
    else, which reads as None."""
    c = block.get("sm_clock_mhz") if isinstance(block, dict) else None
    if not isinstance(c, dict):
        return None
    xs = [x for x in (finite_number(c.get(k)) for k in ("before", "after")) if x is not None]
    return sum(xs) / len(xs) if xs else None


def arm_clock_mhz(blocks):
    """The median over one side's rounds of :func:`round_clock_mhz`, or None."""
    vals = [c for c in (round_clock_mhz(b) for b in blocks or ()) if c is not None]
    return statistics.median(vals) if vals else None


def clock_rule(rounds_a, rounds_b, *, frac: float = CLOCK_GUARD_FRAC) -> dict:
    """kbox's clock guard over two sides' rounds, in neutral numbers each caller shapes into its own
    reply. ``rounds_a`` and ``rounds_b`` are the sides' benchmark blocks aligned by round, so the
    k-th of each ran in round k (an entry may be None or lack ``sm_clock_mhz``); a longer list's
    extra rounds count in its side's median and pair with nothing.

    Returns ``available`` (both sides have a clock and at least one round has both), ``a_mhz`` and
    ``b_mhz`` (each side's median, or None), ``diff_frac`` and ``max_diff_frac`` (the median and
    the largest per-round gap, as a share of the lower clock), ``arm_diff_frac`` (the gap between
    the medians), ``limit_frac`` (``frac``), ``paired`` (the rounds with both clocks) and
    ``flagged``: both the median paired gap and the medians' gap exceed ``frac``. A clock that moves
    under both sides alike, or sides that trade clocks round to round, leave the comparison fair."""
    a, b = list(rounds_a or ()), list(rounds_b or ())
    ma, mb = arm_clock_mhz(a), arm_clock_mhz(b)
    gaps = []
    for x, y in zip(a, b):
        cx, cy = round_clock_mhz(x), round_clock_mhz(y)
        if cx is not None and cy is not None and min(cx, cy) > 0:
            gaps.append(abs(cx - cy) / min(cx, cy))
    out = {"available": False, "a_mhz": ma, "b_mhz": mb, "diff_frac": None,
           "max_diff_frac": None, "arm_diff_frac": None, "limit_frac": frac,
           "paired": len(gaps), "flagged": False}
    if ma is None or mb is None or not gaps:
        return out
    diff = statistics.median(gaps)
    arm = abs(ma - mb) / min(ma, mb) if min(ma, mb) > 0 else 0.0
    out.update(available=True, diff_frac=diff, max_diff_frac=max(gaps), arm_diff_frac=arm,
               flagged=diff > frac and arm > frac)
    return out


def _phase(summary, name: str) -> dict:
    return next((p for p in summary.get("phases") or () if isinstance(p, dict)
                 and p.get("name") == name), {})


def _summary_of(block):
    """A round's compact phased summary (kerneltools.phased.compact), or None."""
    ph = block.get("phased") if isinstance(block, dict) else None
    return ph if (isinstance(ph, dict) and "compact" in ph
                  and isinstance(ph.get("phases"), list)) else None


def _at(pair, i):
    return finite_number(pair[i]) if isinstance(pair, list) and len(pair) > i else None


def _two(xs_a: list, xs_b: list, what: str) -> dict:
    """Each side's median of its numbers, or why there is none."""
    ma = statistics.median(xs_a) if xs_a else None
    mb = statistics.median(xs_b) if xs_b else None
    if ma is None or mb is None:
        side = "either side" if ma is None and mb is None else "side a" if ma is None else "side b"
        return {"available": False, "why": f"no round of {side} carries {what}"}
    return {"available": True, "a": ma, "b": mb}


def thermal_rule(rounds_a, rounds_b) -> dict:
    """Whether two sides ran under different thermal conditions (design section 9, its four
    checks pre-registered before any M5 data), in neutral numbers each caller shapes into its own
    reply. ``rounds_a`` and ``rounds_b`` are the sides' benchmark blocks aligned by round, each
    read through its compact phased summary (``block["phased"]``, kerneltools.phased.compact); an
    entry may be None or carry no summary.

    Returns ``available`` (both sides have a summary; else ``why``), ``rounds`` (``{"a", "b"}``,
    the rounds with a summary), ``flagged`` and ``flagged_by`` (the names of the parts that
    fired), and four parts, each ``{"available": False, "why"}`` or its numbers and ``flagged``:

    * ``start_c``: each side's median starting temperature (pre's start), ``diff`` in degrees C,
      flagged past ``limit`` (:data:`THERMAL_START_C`);
    * ``sm_mhz``: each side's median time-weighted SM clock over the measured phase
      (``sm_mhz_mean``), ``diff_frac`` of the lower, flagged past ``limit_frac``
      (:data:`THERMAL_CLOCK_FRAC`);
    * ``throttle``: ``reasons`` ({reason: [a, b]}, each side's median share of the measured phase
      over its rounds whose reasons were polled, 0 in such a round whose summary lacks the
      reason and kept every slowing reason), the ``reason`` furthest apart, ``diff`` (a share),
      ``over`` (every reason past the limit), ``not_compared`` (the reasons some round's summary
      cut, whose share there is not known), ``limit`` (:data:`THERMAL_THROTTLE_SHARE`) and
      ``flagged`` (``over`` is not empty);
    * ``unsettled``: over the ``rounds`` whose pre phase was judged on both sides, the rounds of
      each side whose pre phase did not settle, ``diff`` (the counts' gap), flagged past
      ``limit`` (:data:`SETTLE_ROUNDS_APART`).

    Each median is over that side's rounds that carry the number. A flag is a caveat for the
    caller to word, never a block."""
    sums_a = [_summary_of(b) for b in rounds_a or ()]
    sums_b = [_summary_of(b) for b in rounds_b or ()]
    na, nb = sum(s is not None for s in sums_a), sum(s is not None for s in sums_b)
    out = {"available": False, "rounds": {"a": na, "b": nb}, "flagged": False, "flagged_by": []}
    if not na or not nb:
        side = "either side" if not na and not nb else "side a" if not na else "side b"
        out["why"] = (f"no round of {side} carries a phased summary (unphased rounds carry no "
                      "temperature and no phases)")
        return out
    out["available"] = True

    def nums(sums, phase, read):
        return [x for x in (read(_phase(s, phase)) for s in sums if s is not None)
                if x is not None]

    start = _two(nums(sums_a, "pre", lambda p: _at(p.get("temp_c"), 0)),
                 nums(sums_b, "pre", lambda p: _at(p.get("temp_c"), 0)),
                 "a starting temperature (pre's start)")
    if start["available"]:
        d = round(abs(start["a"] - start["b"]), _PLACES)
        start.update(diff=d, limit=THERMAL_START_C, flagged=d > THERMAL_START_C)
    clock = _two(nums(sums_a, "measured", lambda p: finite_number(p.get("sm_mhz_mean"))),
                 nums(sums_b, "measured", lambda p: finite_number(p.get("sm_mhz_mean"))),
                 "a measured-phase time-weighted SM clock (sm_mhz_mean)")
    if clock["available"]:
        lo = min(clock["a"], clock["b"])
        # compared at _PLACES like the other parts, so a gap of exactly the limit is not over it
        # (1965.1 against 2004.402 MHz came to 0.02000000000000007)
        d = round(abs(clock["a"] - clock["b"]) / lo, _PLACES) if lo > 0 else 0.0
        clock.update(diff_frac=d, limit_frac=THERMAL_CLOCK_FRAC, flagged=d > THERMAL_CLOCK_FRAC)

    def shares(sums):
        # the rounds whose reasons were polled: a compact phase holds an empty map when polls saw
        # no reason, and no key when they were not read, which leaves the round out. A phase
        # compacted before this rule existed (no sm_mhz_mean key) may hold the quiet reasons
        # inside its throttle map, so its round is left out too. Each
        # round keeps its throttle_cut: a map cut to the largest shares says so, and a reason it
        # left out had a share of at most that cut
        got = []
        for p in (_phase(s, "measured") for s in sums if s is not None):
            if isinstance(p.get("throttle"), dict) and "sm_mhz_mean" in p:
                got.append(({str(r): v for r, v in p["throttle"].items()
                             if finite_number(v) is not None},
                            finite_number(p.get("throttle_cut"))))
        return got
    sh_a, sh_b = shares(sums_a), shares(sums_b)
    if not sh_a or not sh_b:
        side = "either side" if not sh_a and not sh_b else "side a" if not sh_a else "side b"
        throttle = {"available": False,
                    "why": f"no measured phase of {side} had its throttle reasons read (a summary "
                           "made before the quiet reasons were kept apart is left out)"}
    else:
        reasons = sorted({r for s, _cut in sh_a + sh_b for r in s})

        def known(sh, r) -> bool:
            # a reason absent from a map that kept every slowing reason was 0; absent from a map
            # cut to the largest shares, it was anywhere from 0 to the cut, so it is not known,
            # and comparing it as 0 would invent or hide a mismatch
            return all(r in s or cut is None for s, cut in sh)
        unknown = [r for r in reasons if not (known(sh_a, r) and known(sh_b, r))]
        compared = [r for r in reasons if r not in unknown]
        med = {r: [statistics.median([finite_number(s.get(r, 0.0)) for s, _cut in sh_a]),
                   statistics.median([finite_number(s.get(r, 0.0)) for s, _cut in sh_b])]
               for r in compared}
        gap = {r: round(abs(a - b), _PLACES) for r, (a, b) in med.items()}
        # the widest gap; a tie goes to the first reason by name (max keeps the first)
        worst = max(compared, key=lambda r: gap[r], default=None)
        over = [r for r in compared if gap[r] > THERMAL_THROTTLE_SHARE]
        throttle = {"available": True, "reasons": med, "reason": worst,
                    "diff": gap[worst] if worst is not None else 0.0, "over": over,
                    "not_compared": unknown, "limit": THERMAL_THROTTLE_SHARE,
                    "flagged": bool(over)}

    def judged(sums) -> set:
        return {k for k, s in enumerate(sums) if s is not None
                and isinstance(_phase(s, "pre").get("settled"), bool)}
    # only the rounds judged on both sides count, so a side whose pre phase went unjudged, or
    # that has fewer phased rounds, never reads as zero unsettled
    both = sorted(judged(sums_a) & judged(sums_b))
    if not both:
        settle = {"available": False, "why": "no round had its pre phase judged settled or "
                                             "unsettled on both sides"}
    else:
        ua = [k for k in both if _phase(sums_a[k], "pre").get("settled") is False]
        ub = [k for k in both if _phase(sums_b[k], "pre").get("settled") is False]
        settle = {"available": True, "a": ua, "b": ub, "rounds": len(both),
                  "diff": abs(len(ua) - len(ub)), "limit": SETTLE_ROUNDS_APART,
                  "flagged": abs(len(ua) - len(ub)) > SETTLE_ROUNDS_APART}
    out.update(start_c=start, sm_mhz=clock, throttle=throttle, unsettled=settle)
    out["flagged_by"] = [k for k in ("start_c", "sm_mhz", "throttle", "unsettled")
                         if out[k].get("flagged")]
    out["flagged"] = bool(out["flagged_by"])
    return out
