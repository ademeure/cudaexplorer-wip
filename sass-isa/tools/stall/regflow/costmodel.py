#!/usr/bin/env python3
"""regflow.costmodel: advisory perf ranking for candidate transforms.

The gate's ``cycle_delta`` is a stall-correctness quantity, not a ranking, so
this module adds advisory fields; it never gates. Term C replays a scheduled
loop body as one warp from its own control fields (stalls, scoreboard
signals at issue + result latency or READB_LAT) for the steady per-trip
cycles; term A is the static memory-request delta of load merges, weighted by
one baseline ncu run when available. Latencies are silicon-measured on sm_120
only; any other arch is "unsupported_arch" with no veto. Calibration,
provenance and limits: DESIGN.md "Cost model".
"""

import json
import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))


def _silicon_results():
    return (os.environ.get("SILICON_LATENCY_RESULTS")
            or os.path.join(_REPO, "timing", "latency"))


_SILICON = _silicon_results()

# read-barrier signal delay: unmeasured; verdicts stable across 10..40
READB_LAT = 25.0
# default result latency for roots absent from every table (ALU class).
DEFAULT_LAT = 4.0
# replay depth: per-trip deltas over the last half (identical for 6/9/12)
TRIPS = 9
# veto: a loop's steady trip must regress past both margins, generous against
# the calibrated catastrophes (+150..+300 cy, +40..+55%) so noise never vetoes
VETO_MIN_CY = 8.0
VETO_MIN_PCT = 2.0

# Occupancy regime gate (v2.1): the replay is calibrated at exactly 1 warp/SM.
# From 2 resident warps latency hiding and memory parallelism (unmodeled)
# govern, so the hard veto degrades to ``warn`` while ``measure_required``
# stays set; consumers must gate auto-apply on it. No linear factor fits the
# collapse, so the model refuses to rank instead. The caller's occupancy must
# be a proven lower bound (``theoretical_occupancy``).
OCC_HIDE_WARPS = 2.0

_GUARD_RE = re.compile(r"^@!?U?P[0-9T]\s+")

# control-word fields in the high 64 bits: stall 105-108, yield 109, wrtdb
# 110-112, readb 113-115, watdb 116-121 (decode_hi takes the high word)
STALL_SHIFT, WRTDB_SHIFT, READB_SHIFT, WATDB_SHIFT = 41, 46, 49, 52


def decode_hi(hi):
    """(stall, wrtdb, readb, watdb) from a packed high control word."""
    hi = int(hi, 16) if isinstance(hi, str) else int(hi)
    return ((hi >> STALL_SHIFT) & 0xF, (hi >> WRTDB_SHIFT) & 0x7,
            (hi >> READB_SHIFT) & 0x7, (hi >> WATDB_SHIFT) & 0x3F)


class PlanFields(object):
    """KernelSchedule stand-in from packed control words, for score_gate."""

    __slots__ = ("stalls", "wrtdb", "readb", "watdb")

    def __init__(self, stalls, wrtdb, readb, watdb):
        self.stalls, self.wrtdb = stalls, wrtdb
        self.readb, self.watdb = readb, watdb


def plan_from_packed(packed_his):
    """PlanFields from packed high words (ints or hex strings)."""
    st, wr, rd, wa = [], [], [], []
    for h in packed_his:
        s, w, r, m = decode_hi(h)
        st.append(s)
        wr.append(w)
        rd.append(r)
        wa.append(m)
    return PlanFields(st, wr, rd, wa)


def _root_of(text):
    return _GUARD_RE.sub("", text).split()[0].split(".")[0]


class LatencyModel:
    """Per-arch result-latency table from the silicon results; ``for_arch``
    is the only constructor and returns None off the sm_120 family."""

    _CACHE = {}

    def __init__(self, root_lat, ldg_by_width, mem_default,
                 ldg_by_width_l1=None):
        self.root_lat = root_lat  # root -> cycles
        self.ldg_by_width = ldg_by_width  # {32: cy, 64: cy, 128: cy} L2 tier
        self.mem_default = mem_default  # other global-class ops (L2)
        # L1 tier, opt-in only: a cheaper tier under-predicts, the veto's
        # unsafe direction
        self.ldg_by_width_l1 = ldg_by_width_l1 or {}

    # the two real spellings, matched exactly (never generalize cross-arch)
    _SUPPORTED = frozenset({"sm_120", "sm_120a"})

    @classmethod
    def for_arch(cls, arch):
        """LatencyModel for ``arch`` (sm_120 family only), or None."""
        if str(arch) not in cls._SUPPORTED:
            return None
        key = "sm_120"
        got = cls._CACHE.get(key)
        if got is None:
            try:
                got = cls._load(os.path.join(_SILICON, key))
            except Exception:
                return None  # missing/corrupt tables: unsupported, not cached
            cls._CACHE[key] = got
        return got

    @classmethod
    def _load(cls, d):
        with open(os.path.join(d, "latency.json"), encoding="utf-8") as f:
            values = json.load(f)["model"]
        for name in ("ldg_by_width", "ldg_by_width_l1"):
            values[name] = {int(k): v for k, v in values[name].items()}
        return cls(**values)

    def latency(self, text, mem_regime="l2"):
        """Result-ready latency of one instruction text; ``mem_regime`` "l2"
        (default) or "l1" (only with proven L1 residency)."""
        root = _root_of(text)
        if root.startswith("LDG"):
            tier = (self.ldg_by_width_l1 if mem_regime == "l1"
                    and self.ldg_by_width_l1 else self.ldg_by_width)
            # width from the mnemonic only: the address's .64 would misclassify
            mnem = _GUARD_RE.sub("", text).split()[0]
            if ".128" in mnem:
                return tier.get(128, self.mem_default)
            if ".64" in mnem:
                return tier.get(64, self.mem_default)
            return tier.get(32, self.mem_default)
        if root in self.root_lat:
            return self.root_lat[root]
        if root.startswith(("LD", "ATOM", "RED", "TEX", "TLD", "SULD")):
            return self.mem_default     # unmodeled memory class: worst
        return DEFAULT_LAT


def steady_trip(items, lat_model, trips=TRIPS, readb_lat=READB_LAT,
                mem_regime="l2"):
    """Steady-state cycles per trip of one scheduled loop body. ``items`` =
    [(text, stall, wrtdb, readb, watdb), ...] in order (7 = no barrier);
    returns the mean per-trip delta over the last half of ``trips``."""
    t = 0.0
    pend = [[] for _ in range(6)]       # pending signal times per barrier
    ends = []
    prev_stall = 0
    for _k in range(trips):
        for text, stall, wrt, rd, wat in items:
            t += max(1.0, float(prev_stall))
            if wat:
                for b in range(6):
                    if (wat >> b) & 1 and pend[b]:
                        sig = max(pend[b])
                        if sig > t:
                            t = sig
                        pend[b] = []
            if wrt != 7:
                pend[wrt].append(t + lat_model.latency(text, mem_regime))
            if rd != 7:
                pend[rd].append(t + readb_lat)
            prev_stall = stall
        ends.append(t)
    deltas = [ends[i + 1] - ends[i] for i in range(len(ends) - 1)]
    half = deltas[len(deltas) // 2:]
    return sum(half) / len(half)


def issue_floor(items):
    """Pure issue cost of one trip (stall padding, min 1 per row, no waits):
    the occupancy term's throughput floor."""
    return sum(max(1.0, float(stall)) for _t, stall, _w, _r, _wa in items)


def theoretical_occupancy(threads_per_block, arch):
    """A proven lower bound on resident warps/SM (sm_120 family, else None):
    ceil(threads_per_block/32), since a block's warps are resident together.
    Weakening a veto needs a lower bound; a caller with divergence or measured
    achieved occupancy should pass that instead. An over-estimate only turns
    ``veto`` into ``warn``; ``measure_required`` stays set."""
    if str(arch) not in LatencyModel._SUPPORTED:
        return None
    try:
        tpb = max(1, int(threads_per_block))
    except (TypeError, ValueError):
        return None
    import math
    return float(math.ceil(tpb / 32.0))


def loops_of_cfg(cfg):
    """[(header_block, sorted original indices)] natural loops of a CFG."""
    from sass_sched.cfg import loop_blocks
    out = []
    for header in sorted(cfg.loop_headers):
        blocks = loop_blocks(cfg, header)
        idx = [i for i in range(cfg.n) if cfg.block_of[i] in blocks]
        out.append((header, idx))
    return out


def _plan_items(texts, stalls, wrtdb, readb, watdb, positions):
    return [(texts[p], stalls[p], wrtdb[p], readb[p], watdb[p])
            for p in positions]


def score_gate(arch, texts0, ks0, texts1, ks1, new_order, loops,
               occupancy=None, mem_regime=None):
    """Term C advisory record for one scheduler-gated reorder: texts0/ks0 the
    original and its conservative schedule (the baseline), texts1/ks1 the moved
    listing, new_order[p] the original index at p, loops from loops_of_cfg.
    ``veto`` only when a touched loop regresses past both margins.
    ``occupancy`` >= OCC_HIDE_WARPS degrades the veto to ``warn``;
    ``mem_regime`` picks the LDG tier (None: L2), and the record always carries
    the L1 alternate."""
    lm = LatencyModel.for_arch(arch)
    if lm is None:
        return {"status": "unsupported_arch", "arch": arch, "veto": False,
                "warn": False, "measure_required": False}
    if ks0.wrtdb is None or ks1.wrtdb is None:
        return {"status": "no_barrier_plan", "veto": False, "warn": False,
                "measure_required": False}
    # no early return for empty ``loops``: a loop-free kernel reaches the
    # unpriced tail (measure_required), never a bogus "safe" 0
    veto_regime = (mem_regime if mem_regime in ("l1", "l2") else "l2")
    hidden = occupancy is not None and float(occupancy) >= OCC_HIDE_WARPS
    moved = {new_order[p] for p in range(len(new_order))
             if new_order[p] != p}
    pos_of_new = {}
    for p, old in enumerate(new_order):
        pos_of_new[old] = p
    out = {"status": "ok", "arch": arch, "veto": False, "warn": False,
           "occupancy": occupancy, "mem_regime": veto_regime, "loops": [],
           "note": "advisory-only; single-warp scheduled-plan replay "
                   "(regflow.costmodel term C); never a gate"}
    worst = 0.0
    for header, body in loops:
        if not moved & set(body):
            continue                    # untouched loop: delta 0
        items0 = _plan_items(texts0, ks0.stalls, ks0.wrtdb, ks0.readb,
                             ks0.watdb, body)
        after_pos = sorted(pos_of_new[i] for i in body)
        items1 = _plan_items(texts1, ks1.stalls, ks1.wrtdb, ks1.readb,
                             ks1.watdb, after_pos)
        # the veto tier (L2 by default; L1 only on explicit caller assert)
        t0 = steady_trip(items0, lm, mem_regime=veto_regime)
        t1 = steady_trip(items1, lm, mem_regime=veto_regime)
        d = t1 - t0
        pct = 100.0 * d / t0 if t0 > 0 else 0.0
        rec = {"header_block": header, "n_insts": len(body),
               "trip_base_cy": round(t0, 2), "trip_moved_cy": round(t1, 2),
               "delta_cy": round(d, 2), "delta_pct": round(pct, 2),
               "issue_floor_base": round(issue_floor(items0), 2),
               "issue_floor_moved": round(issue_floor(items1), 2)}
        # the L1 alternate shows how much of the trip is memory latency;
        # residency is statically unprovable, hence "l2_conservative"
        if lm.ldg_by_width_l1 and veto_regime == "l2":
            t0l1 = steady_trip(items0, lm, mem_regime="l1")
            t1l1 = steady_trip(items1, lm, mem_regime="l1")
            rec["trip_base_cy_l1"] = round(t0l1, 2)
            rec["trip_moved_cy_l1"] = round(t1l1, 2)
            rec["delta_cy_l1"] = round(t1l1 - t0l1, 2)
        rec["cache_regime"] = ("l1_asserted" if veto_regime == "l1"
                               else "l2_conservative")
        would_veto = d > VETO_MIN_CY and pct > VETO_MIN_PCT
        if hidden:
            # out of calibration: every touched loop is warn/measure_required,
            # since a sub-margin delta still hid +16% measured (mixed/late_51)
            rec["veto_regime"] = "warn_occupancy"
            out["warn"] = True
        elif would_veto:
            rec["veto_regime"] = "veto"
            out["veto"] = True
        else:
            rec["veto_regime"] = "ok"
        out["loops"].append(rec)
        if pct > worst:
            worst = pct
    out["worst_loop_pct"] = round(worst, 2)
    # the "not safe to auto-apply; measure it" bit (veto or warn)
    out["measure_required"] = out["veto"] or out["warn"]
    if not out["loops"]:
        out["status"] = "no_touched_loops"
        # straight-line reorders: term C prices only loops, and measured
        # spreads (-0.3%..+16%) do not follow cycle_delta, so the record is
        # unpriced rather than 0
        out["unpriced"] = True
        # unpriced is not safe: measure first (no hard veto)
        out["measure_required"] = True
        out["note"] = ("advisory-only; straight-line (no touched loop) "
                       "reorder is UNPRICED by term C — measure it")
    return out


def score_gate_safe(arch, texts0, ks0, texts1, ks1, new_order, cfg,
                    occupancy=None, mem_regime=None):
    """score_gate that never raises: it resolves the loops of ``cfg`` itself,
    so a loops_of_cfg failure gives the same error record as any other."""
    try:
        loops = loops_of_cfg(cfg)
        return score_gate(arch, texts0, ks0, texts1, ks1, new_order, loops,
                          occupancy=occupancy, mem_regime=mem_regime)
    except Exception as exc:  # pragma: no cover - fail-safe
        # advisory fail-open with measure_required present (consumers keep the
        # scheduler gate and parity)
        return {"status": "error", "veto": False, "warn": False,
                "measure_required": False,
                "error": "%s: %s" % (type(exc).__name__, str(exc)[:200])}


# Term A: static memory-traffic delta (merges, dual-path), roofline-weighted.


W_MEM_DEFAULT = 0.5     # documented neutral: no baseline ncu available

# Term B fixup path frequency: the branchy fixup block runs only on the
# unaligned path. Default 0.0 (aligned-dominant, the emit contract); a higher
# frequency raises the fixup stalls and shrinks term A's saving together
# (effective_branchy_stall_delta, dualpath.plan_dual_path).
FIXUP_PATH_FREQ_DEFAULT = 0.0


def effective_branchy_stall_delta(moved_cycles, baseline_cycles,
                                  fixup_stall_sum,
                                  fixup_path_freq=FIXUP_PATH_FREQ_DEFAULT):
    """Term-B issue delta % for a branchy dual-path, counting the fixup block
    at frequency ``f``: moved - (1-f)*fixup. A full-weight fixup inverted the
    mode ranking against the measured-faster branchy mode."""
    try:
        f = min(1.0, max(0.0, float(fixup_path_freq)))
    except (TypeError, ValueError):
        f = FIXUP_PATH_FREQ_DEFAULT
    c1_eff = float(moved_cycles) - (1.0 - f) * float(fixup_stall_sum)
    if baseline_cycles <= 0:
        return 0.0
    return 100.0 * (c1_eff - baseline_cycles) / baseline_cycles


def w_mem_from_ncu(mem_pct, sm_pct):
    """Memory-boundedness weight from one baseline ncu run (memory vs SM
    throughput %), or the neutral default when either is missing."""
    import math
    try:
        m, s = float(mem_pct), float(sm_pct)
        if not (math.isfinite(m) and math.isfinite(s)):
            return W_MEM_DEFAULT        # NaN/inf from a bad ncu parse
        if m < 0 or s < 0 or m + s <= 0:
            return W_MEM_DEFAULT
        return m / (m + s)
    except (TypeError, ValueError):
        return W_MEM_DEFAULT


def score_traffic(n_loads_before, n_loads_removed, stall_delta_pct,
                  w_mem=W_MEM_DEFAULT):
    """Term A + B composite for a load-merge or dual-path transform: one
    request per load, so the request delta is exact statically (e2e FP32 demo:
    -18.75% == measured). ``stall_delta_pct`` is the gate's cycle_delta as a
    percent. Negative = predicted win. ``w_mem`` is clamped to [0, 1], a
    non-finite one replaced by the default."""
    import math
    try:
        w_mem = float(w_mem)
    except (TypeError, ValueError):
        w_mem = W_MEM_DEFAULT
    if not math.isfinite(w_mem):
        w_mem = W_MEM_DEFAULT
    w_mem = min(1.0, max(0.0, w_mem))
    if n_loads_before <= 0:
        return {"status": "no_loads", "score_pct": stall_delta_pct,
                "w_mem": w_mem}
    dreq = -100.0 * n_loads_removed / n_loads_before
    score = w_mem * dreq + (1.0 - w_mem) * stall_delta_pct
    return {"status": "ok", "dreq_pct": round(dreq, 2),
            "stall_delta_pct": round(stall_delta_pct, 2),
            "w_mem": round(w_mem, 3), "score_pct": round(score, 2),
            "note": "advisory-only; negative = predicted win "
                    "(regflow.costmodel term A)"}
