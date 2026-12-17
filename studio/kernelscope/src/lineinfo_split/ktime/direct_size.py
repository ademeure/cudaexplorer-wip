"""The direct record's size law: its log's K, the discard spread and the warp range
that fits a read-back budget. tests/test_ktime_direct_size.py pins the contract."""
from __future__ import annotations

from typing import Optional, Tuple

from .model import KtimeError, META_WORDS, slot0_offset

LOG_OVERFLOWS = ("ring", "cap")

LOG_K_MIN, LOG_K_MAX = 16, 4096


def log_k_why(value) -> Optional[str]:
    """Why ``value`` is not a ``log_k`` (the request's firing-log size), or None: an
    int (never a bool) and a power of two from LOG_K_MIN to LOG_K_MAX."""
    if (type(value) is not int or value < LOG_K_MIN or value > LOG_K_MAX
            or value & (value - 1)):
        return (f"log_k must be a power of two from {LOG_K_MIN} to "
                f"{LOG_K_MAX} (the firing log's entries per warp), not "
                f"{value!r}")
    return None


def log_k_for(budget_bytes: int, warp_slots: int) -> int:
    """K, the log's entries per warp: the largest power of two in [LOG_K_MIN, LOG_K_MAX]
    whose region fits half the read-back budget over the warps; 0 when none does."""
    half = int(budget_bytes) // 2
    k = LOG_K_MAX
    while k >= LOG_K_MIN:
        if 4 * (2 + 2 * k) * max(1, int(warp_slots)) <= half:
            return k
        k //= 2
    return 0


# The discard spread: warps outside the ranges store at (u & (M - 1)) * DISCARD_LINE past the
# discard slot, spreading over M lines (Llama, 2 x 32 of 2368 warps: one slot cost x5.61
# vs x3.28 unfiltered). A power of two; 1 = one discard slot. Tests set it to try other spreads,
# and the build memo keys on it.
DISCARD_SPREAD = 256

DISCARD_LINE = 128


def discard_spread() -> int:
    return DISCARD_SPREAD


def discard_extra_slots(words_per_warp: int, m: Optional[int] = None) -> int:
    """Slots the discard spread needs past the discard slot (its last line holds a record)."""
    m = discard_spread() if m is None else m
    stride = 4 * max(1, int(words_per_warp))
    return -(-((m - 1) * DISCARD_LINE) // stride) if m > 1 else 0


# size_record's keys and its fit_ranges' (a contract: ktime {check: true} reads them).
SIZE_KEYS = ("record_bytes", "warp_slots", "discard_slots", "log_k", "fits",
             "basis", "fit_ranges")

FIT_KEYS = ("warps", "warp_slots", "discard_slots", "record_bytes", "log_k")

SIZE_BASES = ("plan", "estimate")

# The log region past the fixed words: the count word and its alignment pad.
LOG_HEAD_WORDS = 2


def _align(words: int) -> int:
    from .epilogue import SLOT_ALIGN_WORDS
    return -(-int(words) // SLOT_ALIGN_WORDS) * SLOT_ALIGN_WORDS


def record_bytes(words_per_warp: int, warp_slots: int, *, filtered: bool,
                 table_bytes: int = 0, m: Optional[int] = None) -> int:
    """The size law: header, D18's region L, one record per warp slot and, under a warp
    filter, the discard slot and the spread's slots."""
    w = max(1, int(words_per_warp))
    extra = 0
    if filtered:
        extra = 1 + discard_extra_slots(
            w, discard_spread() if m is None else m)
    return slot0_offset(0) + int(table_bytes) + 4 * w * (int(warp_slots) + extra)


def record_bytes_bound(words_per_warp: int, warp_slots: int, *,
                       filtered: bool, table_bytes: int = 0,
                       m: Optional[int] = None) -> int:
    """An upper bound of record_bytes for every stride up to ``words_per_warp``: a shorter
    stride can need more spread slots (152 words: 54, 160: 51), so the bound takes the
    spread's bytes plus one record. Sizes from an upper bound of the words use this."""
    w = max(1, int(words_per_warp))
    area = 0
    if filtered:
        m = discard_spread() if m is None else m
        area = 4 * w + ((m - 1) * DISCARD_LINE + 4 * w if m > 1 else 0)
    return slot0_offset(0) + int(table_bytes) + 4 * w * int(warp_slots) + area


def record_bytes_lower(words_per_warp: int, warp_slots: int, *,
                       filtered: bool, m: Optional[int] = None) -> int:
    """A lower bound of record_bytes for every stride of at least ``words_per_warp`` (the
    one count before planning): header, warp slots and, under a filter, the discard slot
    and the spread's (M - 1) * DISCARD_LINE bytes unrounded (the law rounds them up to whole
    records, so a longer stride can need fewer of them), no region L."""
    w = max(1, int(words_per_warp))
    area = 0
    if filtered:
        m = discard_spread() if m is None else m
        area = 4 * w + ((m - 1) * DISCARD_LINE if m > 1 else 0)
    return slot0_offset(0) + 4 * w * int(warp_slots) + area


def log_words(words_per_warp: int, k: int) -> int:
    """Record words at a log of ``k`` entries: fixed words, count word, pad and 2K entries,
    aligned (an upper bound: the pad is always counted). ``k`` 0: no log."""
    if not k:
        return _align(words_per_warp)
    return _align(int(words_per_warp) + LOG_HEAD_WORDS + 2 * int(k))


def plan_log_k(budget_bytes: int, warp_slots: int, *, filtered: bool,
               table_bytes: int = 0, m: Optional[int] = None) -> int:
    """PHASE 2's first K, before the record's other words are known: log_k_for over the
    budget less region L and the spread's lines, over the slots plus the discard slot."""
    if filtered and m is None:
        m = discard_spread()
    return log_k_for(int(budget_bytes) - int(table_bytes)
                     - (m * DISCARD_LINE if filtered else 0),
                     int(warp_slots) + (1 if filtered else 0))


def refit_log_k(budget_bytes: int, words_per_warp: int, warp_slots: int, *,
                below: int, filtered: bool, table_bytes: int = 0,
                m: Optional[int] = None) -> int:
    """PHASE 2's refit: the largest power of two below ``below`` whose log fits half the
    budget and whose whole record fits; 0 when even LOG_K_MIN does not."""
    m = discard_spread() if m is None else m
    w0 = log_words(words_per_warp, below)
    slots = int(warp_slots) + ((1 + discard_extra_slots(w0, m))
                               if filtered else 0)
    k = min(int(below) // 2, log_k_for(budget_bytes, slots) or 0)
    while k >= LOG_K_MIN:
        if record_bytes_bound(log_words(words_per_warp, k), warp_slots,
                              filtered=filtered, table_bytes=table_bytes,
                              m=m) <= int(budget_bytes):
            return k
        k //= 2
    return 0


def _launch_warps(grid, block) -> Tuple[int, int]:
    gx, gy, gz, _bx, _by, _bz, wpb = _launch(grid, block)
    return gx * gy * gz, wpb


def _size(budget: int, words: int, grid, block, wf, *, log: bool, m: int,
          dual: Optional[bool] = None, dual_w: Optional[int] = None,
          exact: bool = False, k_fixed: Optional[int] = None) -> dict:
    """One record's size as the build treats the request. A range request is the dual copy
    when its record fits with no log, else the single copy. ``dual`` True/False sizes that
    copy alone. ``exact``: the words are a plan's, weighed by the build's law. ``k_fixed``
    (log_k): K is never refit, so the dual copy is the build's only where its record
    fits at that K (else the build falls back to the single copy)."""
    from . import driver
    slots = driver.warp_slot_count(grid, block, wf)
    filtered = wf.ctas is not None or bool(wf.ranges)
    from . import dual as dual_mod
    mode = dual_mod.mode() if wf.dual_segments(1) is not None else "off"
    dual_w = words if dual_w is None else dual_w
    if mode != "off" and dual is not False:
        table = 4 * driver.dual_table_words(grid, block)
        smallest = (log_words(dual_w, k_fixed) if log and k_fixed is not None
                    else _align(dual_w))
        # A plan's fixed words at a pinned K are exact: the build's law picks the copy.
        law = _law(exact)
        if (dual or mode == "on"
                or law(smallest, slots, filtered=filtered,
                       table_bytes=table, m=m) <= budget):
            return _size_one(budget, dual_w, slots, filtered, log=log, m=m,
                             table=table, exact=exact, k_fixed=k_fixed)
    return _size_one(budget, words, slots, filtered, log=log, m=m, table=0,
                     exact=exact, k_fixed=k_fixed)


def _law(exact: bool):
    """The build's law for exact words, else the bound."""
    return record_bytes if exact else record_bytes_bound


def _size_one(budget: int, words: int, slots: int, filtered: bool, *,
              log: bool, m: int, table: int, exact: bool = False,
              k_fixed: Optional[int] = None) -> dict:
    k = None
    w = _align(words)
    if log and k_fixed is not None:
        # log_k: the request's K, never the budget's nor a refit.
        k = int(k_fixed)
        w = log_words(words, k)
    elif log:
        k = plan_log_k(budget, slots, filtered=filtered, table_bytes=table,
                       m=m)
        if k and record_bytes_bound(log_words(words, k), slots,
                                    filtered=filtered, table_bytes=table,
                                    m=m) > budget:
            k = refit_log_k(budget, words, slots, below=k, filtered=filtered,
                            table_bytes=table, m=m)
        w = log_words(words, k)
    # A log's words are an upper bound whatever the basis (its pad), except at a pinned K
    # over a plan's own fixed words: those are exact.
    rb = _law(exact and (not k or k_fixed is not None))(
        w, slots, filtered=filtered, table_bytes=table, m=m)
    return {"record_bytes": rb, "warp_slots": slots,
            "discard_slots": (1 + discard_extra_slots(w, m)) if filtered else 0,
            "log_k": k, "fits": rb <= budget, "dual": bool(table)}


def _fit(budget: int, words: int, grid, block, wf, *, log: bool, m: int,
         want_log_k: Optional[int], dual_w: Optional[int] = None,
         exact: bool = False, k_fixed: Optional[int] = None) -> Optional[dict]:
    """The most warps whose record fits (and logs at least ``want_log_k``), the first of the
    request's own ranges in slot order, or one range from warp 0 when it named none; sized as
    the build treats it: whole CTAs when they fit and the request named no warp ranges, else
    warp ranges; None when none does. Without a wanted K the dual copy's widest is preferred
    (its excluded warps run the original code)."""
    from .select import parse_warps
    n_ctas, wpb = _launch_warps(grid, block)
    total = n_ctas * wpb
    segs = (wf.segments(wpb) if (wf.ctas is not None or wf.ranges) else None)
    first = int(segs[0][0]) if segs else 0
    by_warp = wf.warp_ranges is not None

    def at(n: int, key: str = "warp_ranges", lo: Optional[int] = None,
           dual: Optional[bool] = None):
        if lo is None and segs:
            # never a warp the request left out
            unit = 1 if key == "warp_ranges" else wpb
            req = {key: _first_of([(s // unit, w // unit) for s, w in segs], n)}
        else:
            lo = first if lo is None else lo
            req = {key: [[lo, lo + n - 1]]}
        return req, _size(budget, words, grid, block, parse_warps(req),
                          log=log, m=m, dual=dual, dual_w=dual_w, exact=exact,
                          k_fixed=k_fixed)

    def ok(s: dict) -> bool:
        return s["fits"] and (want_log_k is None
                              or (s["log_k"] or 0) >= int(want_log_k))
    hi = sum(w for _, w in segs) if segs else total - first

    def widest(test, lo: int, top: int) -> Optional[int]:
        """The widest n in [lo, top] passing ``test`` (it falls as n grows), or None."""
        if top < lo or not test(lo):
            return None
        while lo < top:
            mid = (lo + top + 1) // 2
            if test(mid):
                lo = mid
            else:
                top = mid - 1
        return lo
    # The dual band: warps whose dual record fits with no log.
    from . import dual as dual_mod
    # D18: no dual copy with smids; a candidate cannot carry them, so the request decides
    mode = dual_mod.mode() if wf.smids is None else "off"
    band = 0
    if mode == "on":
        band = hi
    elif mode == "auto":
        # A logged size fits exactly when its record fits with no log (the refit reaches none);
        # a log_k K is never refit, so there the dual record must fit at K, which at() sizes.
        band = widest(lambda n: at(n, dual=True)[1]["fits"], 1, hi) or 0
    two = widest(lambda n: ok(at(n)[1]), 1, band)
    one = (widest(lambda n: ok(at(n)[1]), band + 1, hi)
           if mode != "on" else None)
    if want_log_k is not None:
        n = one if one is not None else two
    else:
        n = two if two is not None else one
    if n is None:
        return None
    floor = band + 1 if n > band else 1
    top = band if n <= band else hi
    req, s = at(n)
    c0 = -(-first // wpb)
    c = min(n // wpb, n_ctas - c0)
    if not by_warp and c >= 1 and floor <= c * wpb <= top:
        # a request's CTA ranges are whole CTAs, so their first c CTAs are its first c * wpb warps
        req, s = at(c, "cta_ranges", None if segs else c0)
    return {"warps": req, "warp_slots": s["warp_slots"],
            "discard_slots": s["discard_slots"],
            "record_bytes": s["record_bytes"], "log_k": s["log_k"]}


def _first_of(segs, n: int) -> list:
    """The first ``n`` units of ``[(start, length)]`` segments, as inclusive ``[lo, hi]``
    ranges in order."""
    out = []
    for start, length in segs:
        if n <= 0:
            break
        k = min(int(length), n)
        out.append([int(start), int(start) + k - 1])
        n -= k
    return out


def dual_words(exits: int) -> int:
    """At most the words D18's dual copy adds: a word per EXIT of the copy, plus the timer
    words' parity pad."""
    e = max(0, int(exits))
    return e + (e % 2)


def layout_words(shard, exit_rows: int,
                 copy_exits: Optional[int] = None) -> Optional[Tuple[int, int]]:
    """A direct plan's fixed words per warp, exact and unaligned: (single copy, dual copy),
    rebuilt from the shard's slots. ``copy_exits``: the plan is a dual copy's and that many
    of ``exit_rows`` are the copy's. None when the slots do not rebuild the plan's
    words_per_warp (the caller falls back to fixed_words)."""
    dp = getattr(getattr(shard, "allocation", None), "direct", None)
    log = getattr(dp, "log", None)
    e = int(exit_rows)
    on = getattr(shard, "timer_slots", None) is not None
    et_slot = getattr(shard, "entry_timer_slot", None)
    x0 = int(shard.exit_slot0)
    # the loops' own words follow the EXIT words
    behind = x0 + e + sum(len(lp.words()) for lp in getattr(shard, "loops", None) or ())
    # the entry timer follows both, or sits right before the EXIT words (and then x0 counts it)
    if et_slot is not None and int(et_slot) not in (x0 - 1, behind):
        return None
    pre = behind + (1 if et_slot is not None and int(et_slot) >= x0 else 0)
    rank = 2 if getattr(shard, "rank_slot", None) is not None else 0

    def total(pre_: int) -> int:
        lead = pre_ + (pre_ % 2 if on else 0)
        return META_WORDS + lead + (4 if on else 2) + rank, lead
    w, lead = total(pre)
    if _align(w) != int(shard.words_per_warp) or \
            int(shard.block_slots[0]) != lead:
        return None
    region = (x0 - int(log["count_word"])) if log else 0
    if log and et_slot is not None and int(log["count_word"]) <= int(et_slot) < x0:
        region -= 1  # the timer between the log and the EXIT words is not the log's
    if copy_exits is not None:
        return (total(pre - region - int(copy_exits))[0],
                total(pre - region)[0])
    return total(pre - region)[0], total(pre - region + e)[0]


def size_record(budget_bytes: int, words_per_warp: int, *, grid, block,
                warps=None, loops: str = "last",
                want_log_k: Optional[int] = None,
                basis: str = "plan", exits: int = 0,
                dual_words_per_warp: Optional[int] = None,
                log_k: Optional[int] = None) -> dict:
    """The record size of a direct request (D17 size law, D18 region L), the firing log's K
    the build would plan, and the widest pasteable range that fits when it falls short. The
    one copy of that math: the build's refit and refusal, the overflow remedy and
    ktime {check: true} read it.

    ``words_per_warp``: the fixed words, log excluded (a plan's with basis "plan", exact;
    words_per_warp_estimate's with "estimate", an upper bound). ``warps``: None, the request
    dict or a WarpFilter. ``loops="immediate"`` adds the log. ``want_log_k``: fit_ranges must
    also log that many entries. ``log_k``: the log's K is this, never the budget's
    nor a refit, as the build plans it; every size is the record at this K and fit_ranges the
    widest range whose record at K fits. Needs ``loops="immediate"``, not with
    ``want_log_k``. ``exits``: EXIT rows of single-copy words, for the dual copy's extra
    words; ``dual_words_per_warp`` when known exactly.

    -> SIZE_KEYS: record_bytes (sized as the build makes it: dual copy when it fits, else
    single), warp_slots, discard_slots, log_k (None without a log, 0 when none fits), fits,
    basis, fit_ranges (None when it fits or not even one warp would; else FIT_KEYS of the
    widest single range, in whole CTAs where possible).
    """
    if basis not in SIZE_BASES:
        raise KtimeError("ktime_selection",
                         f"size_record basis {basis!r}: one of {SIZE_BASES}")
    from .select import parse_warps
    wf = parse_warps(warps)
    log = loops == "immediate"
    if log_k is not None:
        why = log_k_why(log_k)
        if why is None and not log:
            why = (f"log_k sizes the firing log of loops 'immediate' (asked "
                   f"loops {loops!r})")
        if why is None and want_log_k is not None:
            why = "log_k fixes K: want_log_k does not apply beside it"
        if why is not None:
            raise KtimeError("ktime_selection", why, {"log_k": log_k})
    m = discard_spread()
    budget = int(budget_bytes)
    words = int(words_per_warp)
    dual_w = (int(dual_words_per_warp) if dual_words_per_warp is not None
              else words + dual_words(exits))
    exact = basis == "plan"
    s = _size(budget, words, grid, block, wf, log=log, m=m, dual_w=dual_w,
              exact=exact, k_fixed=log_k)
    short = not s["fits"] or (log and want_log_k is not None
                              and (s["log_k"] or 0) < int(want_log_k))
    s["fit_ranges"] = (_fit(budget, words, grid, block, wf, log=log, m=m,
                            want_log_k=want_log_k if log else None,
                            dual_w=dual_w, exact=exact, k_fixed=log_k)
                       if short else None)
    s["basis"] = basis
    return {k: s[k] for k in SIZE_KEYS}


def budget_for_log_k(words_per_warp: int, want_log_k: int, *, grid, block,
                     warps=None, cap: int, basis: str = "plan", exits: int = 0,
                     dual_words_per_warp: Optional[int] = None) -> Optional[int]:
    """The smallest budget up to ``cap`` under which the log holds ``want_log_k`` entries and
    the record fits (for the per-point rebuild, which cannot take a range); None if none."""
    def ok(b: int) -> bool:
        s = size_record(b, words_per_warp, grid=grid, block=block,
                        warps=warps, loops="immediate", basis=basis,
                        exits=exits, dual_words_per_warp=dual_words_per_warp)
        return s["fits"] and (s["log_k"] or 0) >= int(want_log_k)
    if int(want_log_k) > LOG_K_MAX or not ok(int(cap)):
        return None
    lo, hi = 1, int(cap)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def largest_log_k(budget_bytes: int, words_per_warp: int, *, grid, block,
                  warps=None, exits: int = 0, basis: str = "plan",
                  dual_words_per_warp: Optional[int] = None) -> int:
    """The largest log_k whose record (size_record at that K) fits ``budget_bytes``
    over these warps; 0 when not even LOG_K_MIN does. ``words_per_warp``: the fixed words."""
    k = LOG_K_MAX
    while k >= LOG_K_MIN:
        if size_record(budget_bytes, words_per_warp, grid=grid, block=block,
                       warps=warps, loops="immediate", exits=exits,
                       basis=basis, dual_words_per_warp=dual_words_per_warp,
                       log_k=k)["fits"]:
            return k
        k //= 2
    return 0


def least_words(timebase: str = "on") -> int:
    """The fewest fixed words any direct record holds per warp, a lower bound of every
    plan's: the meta words and the block's two stamps (plus their two timer words with
    ``timebase: on``), aligned. The one count before planning refuses on it."""
    return _align(META_WORDS + (4 if timebase == "on" else 2))


def fixed_words(words_per_warp: int, log: Optional[dict]) -> int:
    """A plan's fixed words: its log's 2K entry words and head words off, so log_words gives
    an upper bound of the plan at any other K."""
    if not log or not log.get("K"):
        return int(words_per_warp)
    return int(words_per_warp) - 2 * int(log["K"]) - LOG_HEAD_WORDS


def _launch(grid, block):
    gx, gy, gz = (tuple(int(v) for v in grid) + (1, 1, 1))[:3]
    bx, by, bz = (tuple(int(v) for v in block) + (1, 1, 1))[:3]
    return gx, gy, gz, bx, by, bz, (bx * by * bz + 31) // 32
