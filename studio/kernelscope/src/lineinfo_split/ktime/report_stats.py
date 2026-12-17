"""Per-point statistics for the ktime report: medians, wait stats, SASS block numbers, and the
loop modes' summaries (D8 immediate rings, the D14 shared-memory ring)."""
from __future__ import annotations

import math
import numbers
import operator
from fractions import Fraction
from typing import Optional

from .direct_log import _median, outside_lifetime
from .merge import rel
from .model import PlannedPoint, RING_MAX_BYTES, RING_WAIT_MAX, pre_pid, shape_of

# Pair shapes' constant cycles in (post - pre) at the default pre stall; a point's own
# ``wait_const`` (model.pair_const) wins.
PAIR_CONST = {"bracket": 2, "waitmove": 2, "single": 0}


def _const(pp: PlannedPoint) -> int:
    if pp.wait_const is not None:
        return pp.wait_const
    return PAIR_CONST.get(shape_of(pp), 2)


def _stats(vals: list[int]) -> dict:
    return _sorted_stats(sorted(vals))


def _sorted_stats(v: list) -> dict:
    """``{n, med, p5, p95, max}`` of a sorted list: p5 is element n // 20, p95 element
    (n * 19) // 20."""
    n = len(v)
    return {"n": n, "med": _median(v), "p5": v[max(0, n // 20)],
            "p95": v[min(n - 1, (n * 19) // 20)], "max": v[-1]}


# A float keeps any 15 significant digits, and a figure of 10^14 or more with a tenth has 16,
# so from 10^14 cycles on a mean or sd is the nearest whole number instead. 10^14 cycles is
# about 14 hours at 2 GHz, past any real wait.
_WHOLE_FROM = 10 ** 14


def _tenths(t: int):
    """``t`` tenths as the number they make: an int when whole, else one decimal."""
    return t // 10 if t % 10 == 0 else t / 10


def _rounded(q: Fraction):
    """The exact ``q`` rounded once, half to even as ``round`` does: to one decimal (an int
    when whole), or from 10^14 on to the nearest whole number."""
    return round(q) if abs(q) >= _WHOLE_FROM else _tenths(round(10 * q))


def mean_of(total, n: int):
    """``total / n`` rounded as wait_stats rounds its mean, for a reader that summed in SQL
    (an int sum is exact; a float sum is taken at its exact value)."""
    return _rounded(Fraction(total) / n)


def _nearest_sqrt(x: Fraction) -> int:
    """The integer nearest sqrt(x), half to even, for a rational ``x >= 0``, with no float
    (a float square root can land on the wrong side of a half)."""
    t = math.isqrt(math.floor(x))                   # floor(sqrt(x))
    # compare sqrt(x) with t + 1/2, both sides squared and times 4
    above = 4 * x - (2 * t + 1) ** 2
    return t + (above > 0 or (above == 0 and t % 2 == 1))


def _rounded_sqrt(var: Fraction):
    """sqrt(var) for the exact ``var``, rounded once as ``_rounded`` rounds."""
    if var >= _WHOLE_FROM ** 2:
        return _nearest_sqrt(var)
    return _tenths(_nearest_sqrt(100 * var))


def wait_stats(vals: list) -> dict:
    """A cycle figure of ``summary.per_point``: ``{n, med, p5, p95, max}`` plus ``p50``
    (equal to ``med``), ``p90``, element (n * 9) // 10 of the sorted list, and ``p99``, element
    (n * 99) // 100, ranked as p95 is at (n * 19) // 20, so with 100 samples or fewer p99 is the
    largest, and ``mean`` and ``sd``, the population standard deviation (divided
    by n, so one sample gives 0), each rounded once from its exact value (``_rounded``,
    ``_rounded_sqrt``). Every number rests on ``n`` samples. With these an agent need not page
    the raw stamps to compute them (which is what filled the serve's descriptor table).
    The samples are the engine's cycles, which are Python ints; a numpy integer or a Python
    float works too. Each sample must be below 10^307 in size, because the median of an even
    count halves the sum of its middle two as a float."""
    if all(type(x) is int for x in vals):   # the engine's cycles: exact as they are
        v = sorted(vals)
        total, squares = sum(v), sum(map(operator.mul, v, v))
    else:
        # A numpy integer has a fixed width, which wraps in a sum and in the median's middle
        # two, so it becomes a Python int. For the mean and sd a float is taken at its exact
        # value, so it is never summed as a float: an exact sum keeps every tenth, and a float
        # plus an int past a float's range (about 1.8 x 10^308) overflows.
        v = sorted(operator.index(x) if isinstance(x, numbers.Integral) else x for x in vals)
        exact = [x if type(x) is int else Fraction(*x.as_integer_ratio()) for x in v]
        total, squares = sum(exact), sum(x * x for x in exact)
    n = len(v)
    out = _sorted_stats(v)
    out["p50"] = out["med"]
    out["p90"] = v[min(n - 1, (n * 9) // 10)]
    out["p99"] = v[min(n - 1, (n * 99) // 100)]
    # n * sum(x^2) - sum(x)^2 is n^2 times the variance, exact and never below 0
    var = Fraction(n * squares - total * total, n * n)
    out["mean"] = _rounded(Fraction(total, n))
    out["sd"] = _rounded_sqrt(var)
    return out


def block_stats(vals: list[int]) -> dict:
    """D2.3: a SASS block's cycles over the warps: the wait statistics plus min (a block is a
    micro-benchmark, not a stall)."""
    out = wait_stats(vals)
    out["min"] = min(vals)
    return out


def ring_stats(row: dict, r: dict, const: int, lives: Optional[list] = None) -> None:
    """Fill one summary row from its D8 immediate ring. The ring keeps the last ``entries``
    firings (firing i at entry i % entries). Adds ``firings`` (stats over warp counters),
    ``wait_cycles`` over every stored firing (pre-post) or ``stamp_cycles`` (single), and
    ``iterations_last_ring``: a median per iteration position over the kept firings.

    the reported case: when a warp fired more than ``entries`` times and every such warp kept every entry's
    words, ``kept`` says which part of the run the numbers come from, over those warps:
    ``warps_wrapped`` counts them, ``firings`` is how often each fired, ``from_entry`` is entry
    to its oldest kept firing, ``span`` oldest to newest kept firing, and ``lifetime``
    (``lives[w]``, entry to last exit stamp) is None unless every one of them has one. All are
    entry-relative cycles on the merged timeline (merge._merge_rings aligns a later shard's
    words to shard 0's, as it does every stamp). The
    lifetime is on that timeline too and may come from another shard, which is why the ring's
    own unaligned words are not used here."""
    entries = int(r["entries"])
    words = r["words"]
    pair = r["layout"] == "pre-post"
    # Every captured warp counts, one that never entered the loop as 0 (dropping zeros made the
    # stats conditional on entering); None is a warp this shard has no record of.
    counts = [int(c) for c in r["count"] if c is not None]
    if counts:
        row["firings"] = _stats(counts)
    row["ring_entries"] = entries
    row["ring_wrapped"] = bool([c for c in counts if c > entries])
    vals: list[int] = []
    per_iter: list[list[int]] = [[] for _ in range(entries)]
    # (oldest kept clock, newest kept clock, lifetime, count, every entry kept its words) of
    # each warp that wrapped
    wrapped = []
    for w, raw in enumerate(r["count"]):
        if raw is None:
            continue
        cnt = int(raw)
        valid = min(cnt, entries)
        first = last = None
        whole = True
        for t in range(valid):
            k = (cnt - valid + t) % entries
            if pair:
                a, b = words[2 * k][w], words[2 * k + 1][w]
                if a is None or b is None:
                    whole = False
                    continue
                v = max(0, rel(b, a) - const)
                first = a if first is None else first
                last = b
            else:
                v = words[k][w]
                if v is None:
                    whole = False
                    continue
                first = v if first is None else first
                last = v
            vals.append(v)
            per_iter[t].append(v)
        if cnt > entries:
            life = lives[w] if lives is not None and w < len(lives) else None
            wrapped.append((first, last, life, cnt, whole))
    # An allow-list: only when every wrapped warp kept every entry's words, so that the warning's
    # firings, cycles and lifetime cover the same warps. A word the merge dropped (a zero
    # clock, or one outside the warp's lifetime) would move the oldest kept firing later
    #, and a median over some of the wrapped warps is not theirs.
    if wrapped and all(whole for *_x, whole in wrapped):
        lifes = [life for _a, _b, life, _c, _w in wrapped]
        row["kept"] = {"scope": "last_firings", "per_warp": entries,
                       "warps": len(counts), "warps_wrapped": len(wrapped),
                       "firings": _stats([c for _a, _b, _l, c, _w in wrapped]),
                       "from_entry": _stats([a for a, _b, _l, _c, _w in wrapped]),
                       "span": _stats([b - a for a, b, _l, _c, _w in wrapped]),
                       # only when every one of them has an exit stamp
                       "lifetime": _stats(lifes) if all(lifes) else None}
    if not vals:
        return
    row["wait_cycles" if pair else "stamp_cycles"] = wait_stats(vals)
    keep = [v for v in per_iter if v]
    row["iterations_last_ring"] = [_median(sorted(v)) for v in keep]


def ring_kept_notes(kept: list) -> list:
    """#4994: one warning per D8 immediate ring whose warps fired more often than it keeps,
    from ``ring_stats``'s ``kept`` (``kept``: [(pid, row["kept"])]), so nobody reads the tail as
    the whole run's distribution. It never says "the end of the loop": a conditional wait's
    last firings can come early in the loop. It names no direct log either, whose
    log_k entries per warp are shared by every point and two per wait firing, so they need not
    keep more of one point's firings. Its last clause counts no firings,
    and its firings, cycles and lifetime cover the same warps, because ring_stats writes
    ``kept`` only when every wrapped warp kept every entry's words."""
    out = []
    for pid, k in kept:
        life = (k.get("lifetime") or {}).get("med")
        text = (f"point {pid} (loops 'immediate'): the ring keeps each warp's last "
                f"{k['per_warp']} firings, and {k['warps_wrapped']} of {k['warps']} warp(s) "
                f"fired more often, a median {_count(k['firings']['med'])} times. Their kept "
                f"firings begin a median {_count(k['from_entry']['med'])} cycles after the "
                f"warp's entry"
                + (f", and those warps live a median {_count(life)} cycles" if life else "")
                + ", so for those warps these numbers are not the whole run")
        out.append(text)
    return out


def _count(x) -> str:
    """A cycle count or median as the warnings print it: 1,105,230 (a half rounds up)."""
    return f"{int(x + 0.5):,}"


def decode_smem_ring(sr: dict, wm: dict, const_of: dict,
                     total_const_of: Optional[dict] = None, end: Optional[int] = None,
                     ring_words: Optional[list] = None) -> tuple:
    """One warp's shared-memory or global-memory ring (D14.7): live batches oldest first,
    samples entry-relative. -> ``(warps[].ring, {pid: [sample, ...]})``.

    The slots are walked here, oldest first, and ``decode_batches`` turns them into samples.
    A wrapped ring with a prefix keeps its first and newest halves (or early policy keeps first
    slots-1 and overwrites the last slot), and no producer sample crosses the gap between them.

    ``end``: the warp's entry-relative lifetime; a sample past it is an error sample
    (direct_log.outside_lifetime), kept in ``samples`` but in no point's list."""
    clocks = wm["clocks"]
    s0, nwords = int(sr["start"]), int(sr["bytes"]) // 4
    bmax, slots = int(sr["batch_words"]), int(sr["slots"])
    raw = (ring_words if ring_words is not None
           else (clocks[s0:s0 + nwords] if s0 >= 0 else ()))
    cw = int(sr["count"])
    cnt = int(clocks[cw]) if cw < len(clocks) else 0
    full = False  # an early ushf ring whose count stopped: slots or more batches, how many unknown
    if sr.get("policy") == "early" and sr.get("early_mode") == "ushf":
        # URp counts up from -bytes and stops at 0 once the ring is full (epilogue's
        # _early_count_init). A stored 0 is a full ring, or an absent zero-filled record, whose
        # slot 0 holds no tag (>= 1 once a batch wrote it).
        if cnt == 0:
            full = len(raw) > 0 and int(raw[0]) != 0
            cnt = int(sr["bytes"]) if full else 0
        else:
            cnt = (cnt + int(sr["bytes"])) & 0xffffffff
    elif sr.get("bump_first") and not (cnt == 0 and (len(raw) == 0 or int(raw[0]) == 0)):
        # The head bumps URp before forming the address (D14.4), so the stored word is
        # bytes - step (else 93 batches read as 94 and the newest slot walked as the oldest).
        # A stored 0 is one batch or an absent zero-filled record: slot 0's tag (>= 1 once a
        # batch wrote it) tells them apart.
        cnt = (cnt + 4 * bmax) & 0xffffffff
    n_b = cnt // (4 * bmax)
    kept = min(n_b, slots)
    policy = sr.get("policy") or "early+recent"
    prefix = int(sr.get("prefix_slots") or 0)
    walk = []
    wrapped = n_b > slots or full
    if policy == "early":
        keep_early = max(0, slots - 1)
        first = min(keep_early, n_b)
        recent_start = max(first, n_b - 1)
        for b in (*range(first), *range(recent_start, n_b)):
            if b == recent_start and (recent_start > first or full) and slots > 1:
                walk.append((b, None, None))
            slot = b if b < keep_early else max(0, slots - 1)
            seg = ("initial" if b < keep_early else "recent") if wrapped else None
            # A full ring's last slot holds the latest batch, whose number is unknown: no seq,
            # so no reader takes it for an iteration.
            seq = None if (full and b == recent_start) else b
            walk.append((seq, raw[slot * bmax:(slot + 1) * bmax], seg))
    else:
        if prefix and prefix * 2 != slots:
            raise ValueError("ring prefix must occupy half the slots")
        first = min(prefix, n_b)
        recent_start = max(first, n_b - (slots - prefix))
        for b in (*range(first), *range(recent_start, n_b)):
            if prefix and b == recent_start and recent_start > first:
                walk.append((b, None, None))  # the gap: no producer sample crosses it
            slot = b if b < prefix else prefix + (b - prefix) % (slots - prefix)
            walk.append((b, raw[slot * bmax:(slot + 1) * bmax],
                         ("initial" if b < prefix else "recent") if prefix else None))
    samples, per_pid, saturated = decode_batches(sr, walk, _entry_clock(sr, clocks), const_of,
                                                 total_const_of, end)
    # policy and storage: the page explains a sample the ring did not keep by them (ktanswer.js)
    out = {"count_bytes": cnt, "batches": n_b, "wrapped": wrapped,
           "kept": kept, "policy": policy, "storage": sr.get("storage") or "smem",
           "count_near_limit": cnt >= (1 << 32) - int(sr["bytes"]),
           "samples": samples}
    if saturated:
        out["wait_saturated"] = saturated
    if full:
        out["count_full"] = True  # "batches" is a floor: the rest were dropped, how many unknown
    if policy == "early" and wrapped:
        keep_early = max(0, slots - 1)
        out.update(prefix_slots=keep_early, initial_kept=keep_early,
                   recent_kept=1 if slots >= 1 else 0)
        if not full:
            out.update(dropped_batches=n_b - slots, dropped_range=[keep_early, n_b - 1])
    elif prefix:
        out.update(prefix_slots=prefix, initial_kept=first,
                   recent_kept=n_b - recent_start, dropped_batches=recent_start - first,
                   dropped_range=[first, recent_start])
    sh = int(sr.get("shadow_start", -1))
    if sh >= 0:
        # D14.5 control mode: the elected lane's copy, compared word for word.
        shadow = clocks[sh:sh + nwords]
        bad = sum(1 for a, b in zip(raw, shadow) if int(a) != int(b))
        out["copy_check"] = {"equal": bad == 0 and len(shadow) == nwords,
                             "mismatched_words": bad}
    return out, per_pid


def decode_drained_ring(sr: dict, wm: dict, img, const_of: dict,
                        total_const_of: Optional[dict] = None, end: Optional[int] = None
                        ) -> tuple:
    """One warp's drained ring (D21): its 4 head words in the record, its batches from the
    drain's buffers (``ringdrain_read.warp_drain``), samples as ``decode_smem_ring`` gives them.
    No producer sample crosses a lost chunk.

    A warp that lost waits reads as a wrapped ring does: ``wrapped`` is true, so the summary
    gives no ``firings.total``, and when chunks are missing its samples carry the halved ring's
    segments ("initial" before the first missing chunk, "recent" after it), so the per-iteration
    medians do not pool positions across the gap. A warp at the ring's 4 GiB limit
    (``WarpDrain.at_limit``) reads as wrapped too, and its ``count_near_limit`` is set, the
    plain ring's mark for the same event. ``count_bytes`` is the head's byte count, or, on a
    warp whose count wrapped (``WarpDrain.wrapped``), where the drain stopped.
    -> ``(warps[].ring, {pid: [sample, ...]},
    ringdrain_read.WarpDrain)``."""
    from .ringdrain_read import warp_drain
    clocks = wm["clocks"]
    s0 = int(sr["start"])
    head = [int(clocks[s0 + k]) if s0 + k < len(clocks) else 0 for k in range(4)]
    waits = {int(t): int(n) for t, n in (sr["drain"].get("waits") or {}).items()}
    wd = warp_drain(img, head, int(sr["batch_words"]), waits,
                    tag_bits=int(sr.get("tag_bits") or 0))
    gap = next((i for i, (_seq, words) in enumerate(wd.batches) if words is None), None)
    walk = [(seq, words, None if gap is None else ("initial" if i < gap else "recent"))
            for i, (seq, words) in enumerate(wd.batches)]
    samples, per_pid, saturated = decode_batches(sr, walk, _entry_clock(sr, clocks), const_of,
                                                 total_const_of, end)
    incomplete = gap is not None or wd.lost_waits > 0 or wd.at_limit
    out = {"count_bytes": wd.bytes_written, "batches": wd.batch_count, "wrapped": incomplete,
           "kept": sum(1 for _seq, words in wd.batches if words is not None),
           "count_near_limit": wd.at_limit or wd.bytes_written >= (1 << 32) - int(sr["bytes"]),
           "samples": samples,
           "drain": {"chunks": wd.chunks, "lost_chunks": wd.lost_chunks,
                     "waits_written": wd.waits_written, "waits_found": wd.waits_found,
                     "lost_waits": wd.lost_waits, "overrun": wd.overrun,
                     "pool_full": wd.pool_full, "at_limit": wd.at_limit}}
    if saturated:
        out["wait_saturated"] = saturated
    return out, per_pid, wd


def _entry_clock(sr: dict, clocks) -> int:
    es = sr.get("entry_slot")
    return clocks[es] if (es is not None and es < len(clocks)) else 0


def decode_batches(sr: dict, batches, e: int, const_of: dict,
                   total_const_of: Optional[dict] = None, end: Optional[int] = None) -> tuple:
    """``(samples, {pid: [sample, ...]}, saturated waits)`` of one warp's batches, oldest first,
    each ``(seq, words, segment)``: ``words`` None is a batch that did not come back (a gap),
    ``segment`` a halved ring's half or None. ``e``: the warp's entry clock (0: none).

    A ``prod`` word (D4.6) is pending for its pid until that wait's next completed firing
    (``post`` or ``stamp``), which takes it: total = (post - prod) - total_const, hidden =
    total - wait. A later producer sample replaces a pending one (the latest arm). Pending
    samples never cross a gap or an arrival-only firing.

    D14.6 THE PACKED BRACKET: with ``tag_bits`` the tag is word 0's low bits, and a ``wait``
    word holds post - pre above them; the reader rebuilds ``pre`` from the post and reports a
    field at its maximum as ``wait_saturated``, with no ``wait`` or ``pre``. A capture without
    ``tag_bits`` (every one before the packed bracket) reads the whole word as the tag."""
    table = {int(b["tag"]): b for b in sr.get("batches") or ()}
    tag_bits = int(sr.get("tag_bits") or 0)
    tag_mask = (1 << tag_bits) - 1 if tag_bits else 0xffffffff
    wait_max = (1 << (32 - tag_bits)) - 1 if tag_bits else None
    saturated = 0
    samples, per_pid = [], {}
    total_const_of = total_const_of or {}
    pending: dict = {}  # pid -> raw producer sample not yet consumed
    for b, words, segment in batches:
        if words is None:
            pending.clear()  # no producer sample crosses a gap
            continue
        tag = int(words[0]) & tag_mask if len(words) > 0 else 0
        bd = table.get(tag)
        if bd is None:
            samples.append({"seq": b, "tag": tag, "error": "unknown tag"})
            continue
        # Capture order: a producer sample behind its own wait's post is the next firing's.
        open_recs: dict = {}
        order: list = []
        for smp in bd["samples"]:
            pid, role = int(smp["pid"]), smp["role"]
            raw_v = int(words[int(smp["word"])])
            if role == "prod":
                pending[pid] = raw_v
                continue
            rec = open_recs.get(pid)
            if rec is None:
                rec = {"seq": b, "tag": tag, "pid": pid, "_raw": {}}
                if segment:
                    rec["segment"] = segment
                open_recs[pid] = rec
                order.append(rec)
            if role == "wait":
                # A packed bracket's post - pre, above the tag (D14.6); its post follows.
                rec["_raw"]["wait_field"] = raw_v >> tag_bits
                continue
            rec["_raw"][role] = raw_v
            rec[role] = rel(raw_v, e) if e else raw_v
            if role in ("post", "stamp"):
                d = rec["_raw"]
                if "wait_field" in d and "post" in d:
                    field = d["wait_field"]
                    if wait_max is not None and field >= wait_max:
                        # Saturated in the kernel: at least this long, so no number.
                        rec["wait_saturated"] = True
                        saturated += 1
                    else:
                        pre = (d["post"] - field) & 0xffffffff
                        rec["pre"] = rel(pre, e) if e else pre
                        rec["wait"] = max(0, field - int(const_of.get(pid, 0)))
                elif "pre" in d and "post" in d:
                    rec["wait"] = max(0, rel(d["post"], d["pre"])
                                      - int(const_of.get(pid, 0)))
                prod = pending.pop(pid, None)
                tc = total_const_of.get(pid)
                if prod is not None and role == "post" and tc is not None:
                    rec["prod"] = rel(prod, e) if e else prod
                    rec["total"] = max(0, rel(d["post"], prod) - int(tc))
                    if "wait" in rec:
                        rec["hidden"] = max(0, rec["total"] - rec["wait"])
        for rec in order:
            del rec["_raw"]
            rec = outside_lifetime(rec, end if e else None)
            samples.append(rec)
            if "error" not in rec:
                per_pid.setdefault(rec["pid"], []).append(rec)
    return samples, per_pid, saturated


def smem_ring_wrap_note(warps: list, sr: dict) -> Optional[str]:
    """The one sentence a wrapped shared-memory or global-memory ring earns (D14.7): warps
    wrapped, batches fired against slots kept, batches lost per warp, the points recorded and
    the fix. None when no warp wrapped."""
    wrapped = [w["ring"] for w in warps
               if isinstance(w.get("ring"), dict) and w["ring"].get("wrapped")]
    if not wrapped:
        return None
    from .model import GLOBAL_RING_MAX_BYTES
    loc = "global-memory" if sr.get("storage") == "global" else "shared-memory"
    max_b = GLOBAL_RING_MAX_BYTES if sr.get("storage") == "global" else RING_MAX_BYTES
    slots = int(sr.get("slots") or 0)
    pids = sorted({int(s["pid"]) for b in (sr.get("batches") or ())
                   for s in b.get("samples") or ()})
    lost = [int(r["batches"]) - int(r["kept"]) for r in wrapped]
    most = max(int(r["batches"]) for r in wrapped)
    lost_txt = (f"{lost[0]}" if min(lost) == max(lost)
                else f"{min(lost)}..{max(lost)}")
    if sr.get("policy") == "early":
        first = max(0, slots - 1)
        which = "Per-warp dropped_range identifies the missing batch sequence"
        if any(r.get("count_full") for r in wrapped):
            # the ushf clamp's count stops when the ring fills (decode_smem_ring), so a ring
            # that ran exactly `slots` batches reads the same as one that lost some
            lost_txt = "an unknown number (perhaps none) of"
            which = ("With no uniform predicate free, the ring's count stops once the ring "
                     "fills, so which batches are missing is unknown")
        return (f"the {loc} ring wrapped on {len(wrapped)} of "
                f"{len(warps)} warp(s): keeps the first {first} and overwrites slot "
                f"{first} with the latest batch per warp; {lost_txt} intermediate "
                f"batches were overwritten. {which}; overwritten point values and totals "
                f"are unknown.")
    if sr.get("prefix_slots"):
        first = int(sr["prefix_slots"])
        return (f"the {loc} ring wrapped on {len(wrapped)} of "
                f"{len(warps)} warp(s): keeps the first {first} and latest "
                f"{slots - first} batches per warp; {lost_txt} middle batches "
                f"were overwritten. Per-warp dropped_range identifies the missing "
                f"batch sequence; overwritten point values and totals are unknown.")
    return (f"the {loc} ring wrapped on {len(wrapped)} of "
            f"{len(warps)} warp(s): up to {most} batches fired and the ring "
            f"keeps {slots} per warp, so {lost_txt} batch(es) per warp are "
            f"lost and firings.total is unknown (points "
            f"{', '.join(str(p) for p in pids)}). Fix: ring_bytes on the "
            f"request (a bigger ring, up to {max_b // 1024} KiB per warp), or fewer ring "
            f"points (points.classes or points.skip)")


def smem_ring_saturated_note(warps: list) -> Optional[str]:
    """The one sentence a packed ring's saturated waits earn (D14.6), or None when none did."""
    counts = [int((w.get("ring") or {}).get("wait_saturated") or 0) for w in warps
              if isinstance(w, dict)]
    hit = [c for c in counts if c]
    if not hit:
        return None
    return (f"{sum(hit)} ring wait(s) on {len(hit)} of {len(counts)} warp(s) reached the packed "
            f"bracket's 24-bit field ({RING_WAIT_MAX} cycles or more), so each reads as "
            f"saturated, not as a number (D14.6)")


def smem_ring_stats(row: dict, by_warp: dict, n_warps: int, slots: int,
                    wrapped: bool) -> None:
    """Fill one summary row from its ring samples (D14.7), with D8 immediate names where they
    mean the same. Every captured warp counts, one with no kept sample as 0."""
    kept = [len(by_warp.get(w, ())) for w in range(n_warps)]
    if kept:
        med = _median(sorted(kept))
        row["firings"] = {"kept": med, "total": None if wrapped else med,
                          "n": len(kept)}
    row["ring_entries"] = slots
    row["ring_wrapped"] = bool(wrapped)
    waits = [r["wait"] for v in by_warp.values() for r in v if "wait" in r]
    stamps = [r["stamp"] for v in by_warp.values() for r in v if "stamp" in r]
    if waits:
        row["wait_cycles"] = wait_stats(waits)
    elif stamps:
        row["stamp_cycles"] = wait_stats(stamps)
    # D4.6 in the ring: total and hidden latency over kept firings with a producer sample.
    totals = [r["total"] for v in by_warp.values() for r in v if "total" in r]
    if totals:
        hids = [r["hidden"] for v in by_warp.values() for r in v
                if "hidden" in r]
        exps = [r["wait"] for v in by_warp.values() for r in v
                if "total" in r and "wait" in r]
        row["latency"] = {"total": wait_stats(totals),
                          "exposed": wait_stats(exps) if exps else None,
                          "hidden": wait_stats(hids) if hids else None,
                          "scope": "retained_firings",
                          "n": len(totals),
                          # kept firings with no producer sample pending
                          "without_producer": len(waits) - len(totals)}
    if wrapped and any(r.get("segment") for v in by_warp.values() for r in v):
        # Tail-aligning initial and recent samples would pool both sides of the gap.
        return
    depth = max(kept) if kept else 0
    keep = [[] for _ in range(depth)]
    for v in by_warp.values():
        # Newest last: a warp with fewer kept samples fills the tail.
        off = depth - len(v)
        for i, r in enumerate(v):
            val = r.get("wait", r.get("stamp"))
            if val is not None:
                keep[off + i].append(val)
    row["iterations_last_ring"] = [_median(sorted(v)) if v else None
                                   for v in keep]


def loop_clock_summary(lr: dict, points: dict, pids) -> Optional[dict]:
    """D8 THE LOOP CLOCK over the warps: ``iterations`` (N, the warp's count) and
    ``before_last_cycles`` (X: from the start clock to the earliest stamp at or after it of
    ``pids``, the loop's points that run once in every iteration (``loops[].every``), so the
    first measurement of the last iteration and the N - 1 iterations before it took X), each
    ``{n, med, p5, p95, max}``, and ``per_iteration_cycles``, the median of X / (N - 1). A
    conditional point is never in ``pids``: its last firing can be an earlier iteration's. Only
    warps with N >= 2, a fired start and such a stamp count; None without one. A loop that counts
    its passes (D17 THE PASS STORE) has its last pass's own clock, and X ends there."""
    starts, counts = lr.get("start") or [], lr.get("count") or []
    cols = [lr["last"]] if lr.get("last") else []
    for pid in () if cols else pids:
        for key in (pre_pid(pid), pid):
            col = points.get(key)
            if col is not None:
                cols.append(col)
    ns, xs, per = [], [], []
    for w, (s, n) in enumerate(zip(starts, counts)):
        if s is None or not n or int(n) < 2:
            continue
        after = [c[w] for c in cols if w < len(c) and c[w] is not None and c[w] >= s]
        if not after:
            continue
        x = min(after) - s
        ns.append(int(n))
        xs.append(x)
        per.append(x / (int(n) - 1))
    if not xs:
        return None
    med = _median(sorted(per))
    return {"warps": len(xs), "iterations": _stats(ns), "before_last_cycles": _stats(xs),
            "per_iteration_cycles": round(med, 1)}
