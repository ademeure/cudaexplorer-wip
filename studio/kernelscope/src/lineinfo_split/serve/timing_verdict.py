"""The noise rule: is a timed change real? One server-side answer the agent
reads on ``reply.timing`` and the web UI renders (GAPS.md #6).

* Same dispatch (a compare, both cubins in one run_cubin_batch on one GPU):
  kbox's ``kerneltools.ab_verdict.paired_verdict``, the rule ``kbox sass ab``
  and ``kbox climb`` use. A benchmarked compare times COMPARE_ROUNDS rounds in
  ABBA order (mcp_bench.abba_plan), and a phased compare on a KernelBox that
  caps each phase times ``mcp_bench.PHASED_CAPPED_ROUNDS`` instead
  (mcp_bench.compare_rounds), so an order effect (L2/TLB state, clock
  ramp) cancels and the spread of per-round differences is the noise: the
  larger of their t95 and the per-iteration ci95, floored at the timer step per
  launch. Only round 0's outputs are checked; the copies are covered by
  KernelBox's benchmark verify, and a withheld round leaves no call. A stored
  reply without ``bench_rounds`` is judged on its one round.
* Across runs (against the previous ledger row of the same kernel, mode and L2
  policy): the UI's rule, ported verbatim (tests/test_timing_verdict.py holds
  it to the JS): three standard errors of the difference of two medians
  (1.2533 * sigma / sqrt(n) each), never under 2 % for between-run drift.

Both read GPU-event time per launch (``time: "per_launch"``). Another GPU or
another launch gets no call (``launch_differs`` names the keys), except that
bench_ledger vs accepts a shape-only difference (SHAPE_KEYS) with a ``caveat``.
Other inputs are another launch too: the launch key carries the run's
``pair_verdict.work_key`` (each buffer's element type and starting fill, each
scalar's value) as ``work``, and a row recorded without one gets no call
(INPUTS_UNKNOWN), because nothing says it ran on the same data.
``call`` is FASTER / SLOWER / PARITY / INCONCLUSIVE, or None with ``why``;
``delta_pct`` < 0 is faster.
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from typing import Optional

# Floors in %, as timingpane.js; the same-dispatch floor serves only the JS fallback.
SAME_DISPATCH_FLOOR_PCT = 1.0
ACROSS_RUNS_FLOOR_PCT = 2.0
TIME_BASIS = "per_launch"
ACROSS_RULE = ("3 standard errors of the difference of the two medians "
               "(1.2533*sigma/sqrt(n) each), never under 2 %")
SAME_RULE = ("kbox paired_verdict, one round: the mean difference against "
             "the summed ci95 of the two means, floored at the timer step")
SAME_RULE_ROUNDS = ("kbox paired_verdict over {n} ABBA rounds in the one dispatch: "
                    "the mean of the per-round differences against the larger of "
                    "their t95 interval and the per-iteration ci95, floored at "
                    "the timer step; round 0's outputs are the ones checked, the "
                    "timed launches only by KernelBox's benchmark verify")
PHASED_DIFFERS_WHY = ("the sides were timed differently ({subjects}): a phased time per launch "
                      "runs its launches back to back with the L2 carried over, and phases of "
                      "other lengths time other work, so the two times are not alike")
# >= 4 gives the t95 three degrees of freedom; even, so each cubin runs first equally.
COMPARE_ROUNDS = 4
# A phased Compare's or pair's measured phase when its settings leave the phases to the server
# (`phased: true` or an empty table) and the server's default is longer: 1000 ms. On RTX PRO 6000,
# 1000 ms kept the verdict's interval within twice M5's 2000 ms's on both main kernels
# (the note on Compare's measured length). Since the quick
# defaults of 2026-11-19 a server's own default is 500 ms, so only a server not yet deployed with
# them is shortened.
COMPARE_MEASURE_MS = 1000
COMPARE_MEASURE_NOTE = (f"a Compare or pair measures {COMPARE_MEASURE_MS} ms where the phases are "
                        "the KernelBox server's and its default is longer (status {full: true} "
                        "shows that default in phased_timing)")


def compare_phased(bench, notes: Optional[list] = None):
    """``bench`` (a wired benchmark block) as a Compare or a pair times it. ``phased: true`` or an
    empty table, which leave every phase to the server, becomes ``{"measure_ms":
    COMPARE_MEASURE_MS}`` when the server's default measured phase (mcp_bench.
    phased_server_defaults) is longer, and its other phases stay the server's. A table that sets
    anything keeps what it says, and an unphased bench is unchanged. When it changes, ``notes``
    (a list) gets COMPARE_MEASURE_NOTE."""
    ph = bench.get("phased") if isinstance(bench, dict) else None
    if ph is not True and not (isinstance(ph, dict) and not ph):
        return bench
    from ..mcp_bench import phased_server_defaults
    if int(phased_server_defaults().get("measure_ms") or 0) <= COMPARE_MEASURE_MS:
        # a server on the quick defaults (or from before M5b) measures 500 ms, so its own length stands
        return bench
    if notes is not None:
        notes.append(COMPARE_MEASURE_NOTE)
    return dict(bench, phased={"measure_ms": COMPARE_MEASURE_MS})

# The two sides of each two-sided mode, baseline first: a compare's original (or pinned
# reference) and patched builds, and bench_pair's a and b (serve/pair_ops.py).
COMPARE_SIDES = ("original", "patched")
PAIR_SIDES = ("a", "b")
_SIDES_OF_MODE = {"compare": COMPARE_SIDES, "pair": PAIR_SIDES}


def sides_of(reply: dict, sides=None) -> Optional[tuple]:
    """A reply's two side names, baseline first, or None for a single run.
    ``sides`` names them; without it the reply's mode does, so a pair reply
    read by a caller that names no sides still has both its sides read."""
    if sides is not None:
        return tuple(sides)
    return _SIDES_OF_MODE.get((reply or {}).get("mode"))

_CALLS = ("FASTER", "SLOWER", "PARITY", "INCONCLUSIVE")
# Outcomes (serve/run_outcome.py) whose time can count; "ran" had nothing to check.
COUNTED_STATES = ("pass", "identical", "ran")


def row_counts(row: dict) -> bool:
    """Can this ledger row's time be a baseline, a best or a previous run?
    Pre-outcome rows count; an unverified schedule's never does."""
    st = row.get("outcome")
    return ((st is None or st in COUNTED_STATES) and not row.get("unverified")
            and not row.get("timing_withheld"))


def _num(v) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


#: an ``on_the_tick`` code in a few words for a one-line text (bench_dither.REASONS has the long ones)
_TICK_SHORT = {"phased": "phased timing", "launches": "chained launches"}


def own_launches_clause(t: dict, names=("a", "b")) -> str:
    """``"; b is slow on launches of its own (...): judged on every launch"`` for a call that
    counted every launch because one side's far launches were its own, or ``""``.
    ``names``: what the reply calls side 0 and side 1."""
    o = t.get("own_launches") if isinstance(t, dict) else None
    if not isinstance(o, dict) or o.get("side") not in ("a", "b") \
            or t.get("call") not in ("FASTER", "SLOWER", "PARITY"):
        return ""
    me, other = (names[1], names[0]) if o["side"] == "b" else names
    cost = _num(o.get("cost_us"))
    return (f"; {me} is slow on launches of its own (the fence cut them in {o.get('rounds')} of "
            f"{o.get('of')} rounds, {other}'s in {o.get('other_rounds')}): judged on every launch"
            + (f", {cost:+.2f} us per launch for {me}" if cost is not None else ""))


def timer_clause(t: dict) -> str:
    """``"; on the timer tick, ..."`` for a call whose times the phase dither could not reach, or
    ``""``. Its step (``quantum_us``) is named from a hundredth of a microsecond up; a finer one
    (phased timing, or many chained launches per timer span) resolves far below one tick, so the
    text says only that the times are not dithered."""
    code = t.get("on_the_tick")
    if not code or t.get("dithered") is True:
        return ""
    q = _num(t.get("quantum_us"))
    if q is None:
        # No step at hand: a GPU whose chained launches do not divide the tick (B200 and B300 step
        # by a whole tick), a GPU the catalog gives no tick, or a pair stored before the ledger
        # kept the step. Nothing says the times resolve below the tick, so say they sit on it.
        return "; on the timer tick"
    if q >= 0.01:
        return f"; on the timer tick, so a gain under {q:.2f} us reads PARITY"
    return f"; not phase-dithered ({_TICK_SHORT.get(code, code)})"


def noise_pct(floor: float, *sides) -> float:
    """How large a change between two medians must be to be real, in %:
    timingpane.js ``noiseOf`` line for line. ``sides``: ``{cv, iters}`` or None."""
    ok = [s for s in sides if isinstance(s, dict) and _num(s.get("cv")) is not None]
    if not ok:
        return floor
    if len(ok) == len(sides) and all((_num(s.get("iters")) or 0) > 1 for s in ok):
        v = sum((1.2533 * s["cv"]) ** 2 / s["iters"] for s in ok) * (2 if len(ok) == 1 else 1)
        pct = 3 * 100 * math.sqrt(v)
    else:
        pct = 2 * 100 * max(s["cv"] for s in ok)
    return max(floor, pct)


def l2_of(b: dict) -> str:
    """How L2 was prepared before each timed launch (kernelbox l2_mode, or an
    older result's booleans, as ``subjectOf`` in webui/outputpane_render.js reads
    them). A phased block says ``l2_mode: "none"``, the same as an unphased
    ``l2_start: "none"``, and stays "none" here: the subject's ``phased`` part
    (:func:`phased_subject`) keeps the two apart (design section 8.3)."""
    b = b or {}
    if b.get("l2_mode"):
        return str(b["l2_mode"])
    if b.get("l2_flush") is False:
        return "none"
    return "read" if b.get("l2_read_only") else "memset" if b.get("l2_dirty") else "memset_read"


def phased_settings_of(b) -> Optional[dict]:
    """The phased settings a benchmark block's server echoed: its ``phased.settings`` (a whole
    result block or its compact summary), a pooled side's per-round summaries (every round runs
    the one bench), or a withheld block's ``phased_settings``; None for an unphased block."""
    if not isinstance(b, dict):
        return None
    ph = b.get("phased")
    if isinstance(ph, list):
        ph = next((x for x in ph if isinstance(x, dict)), None)
    if isinstance(ph, dict) and isinstance(ph.get("settings"), dict):
        return ph["settings"]
    kept = b.get("phased_settings")
    return kept if isinstance(kept, dict) else None


def phased_subject(b) -> str:
    """The phased part of a block's subject: ``"off"``, or the canonical string of the settings
    the server echoed (kerneltools.phased.subject). Echoed settings that lack a key read as
    themselves, so they match only the same malformed echo, never "off" or a complete one."""
    settings = phased_settings_of(b)
    if settings is None:
        return "off"
    from kerneltools import phased as phased_timing
    try:
        return phased_timing.subject(settings)
    except phased_timing.PhasedError:
        import json
        return "phased " + json.dumps(settings, sort_keys=True, default=repr)[:300]


def gpu_of(reply: dict) -> dict:
    """The device a run ran on: uuid, model name and GPU label."""
    g = ((reply or {}).get("execution") or {}).get("gpu") or {}
    return {"uuid": g.get("uuid") or None, "name": g.get("device_name") or None,
            "type": ((reply or {}).get("run") or {}).get("gpu_type") or None}


def gpu_diff(row: dict, g: dict) -> str:
    """``""`` (same GPU), ``other``, or ``unknown`` (timingpane.js gpuDiff)."""
    pu, pn = row.get("gpu_uuid"), row.get("device_name")
    if pu and g.get("uuid"):
        return "" if pu == g["uuid"] else "other"
    if pn and g.get("name"):
        return "" if pn == g["name"] else "other"
    if pu or pn or g.get("uuid") or g.get("name"):
        return "unknown"
    # neither names a device: the GPU labels, so a B200 never baselines an H100
    pt, gt = row.get("gpu_type"), g.get("type")
    if pt and gt:
        return "" if pt == gt else "other"
    return "unknown" if (pt or gt) else ""


#: the launch's own settings that change its time, as the reply's ``launch`` shows them: geometry,
#: the plan's [exec] (one locality domain's SMs against the whole GPU), the multi-GPU mode, a
#: cooperative launch and the launch attributes. The GPU count is keyed beside them.
LAUNCH_VIEW_KEYS = ("grid", "block", "shmem", "cluster", "exec", "multi_gpu", "cooperative",
                    "launch_attrs")
#: the version every launch key holds as ``key_version``: 2 since the key holds the GPU count, the launch settings
#: and each buffer's placement. A ledger row keyed before that holds none, so launch_differs keeps it apart
#: from every new key: nothing says it ran without the settings the new key names.
LAUNCH_KEY_VERSION = 2
#: across_runs' words for a previous row whose key is older than LAUNCH_KEY_VERSION
KEY_VERSION_WORDS = ("a launch key recorded before it held the GPU count, the launch settings and each buffer's "
                     "placement")


def launch_key(reply: dict, bench: Optional[dict] = None) -> dict:
    """What makes two timings the same workload: the launch's own settings (LAUNCH_VIEW_KEYS), the
    number of GPUs it ran on when not 1 (an "auto" count as the worker echoed it), buffer sizes,
    scalar values, the inputs (``work``: the reply's ``work_key``, which names each buffer's
    element type, starting fill and placement), and launches per sample when not 1
    (chained launches start from the previous launch's L2, so they never baseline
    a one-launch time). A phased block carries its echoed settings instead of
    launches per sample, which the pilot sets from the kernel's speed (design
    section 8.3). A pre-phase's step count (KernelBox's benchmark.pre_steps echo) is part of it:
    the pre-steps change the state every timed launch starts from. A key that holds anything holds
    ``key_version`` (LAUNCH_KEY_VERSION) too."""
    out = _launch_key(reply or {}, bench)
    return dict(out, key_version=LAUNCH_KEY_VERSION) if out else out


def _launch_key(reply: dict, bench: Optional[dict]) -> dict:
    lk = reply.get("launch") if isinstance(reply.get("launch"), dict) else None
    if lk is None:
        lk = ((reply.get("run") or {}).get("launch")) or {}
    out = {k: lk[k] for k in LAUNCH_VIEW_KEYS if lk.get(k) is not None}
    gpus = lk.get("gpu_count_echo", lk.get("gpu_count"))
    if gpus in (None, "auto"):
        # a compare's top-level launch is the request's: the count it ran on is on its sides
        gpus = next((s["launch"]["gpu_count_echo"] for s in (reply.get("patched"), reply.get("original"))
                     if isinstance(s, dict) and isinstance(s.get("launch"), dict)
                     and s["launch"].get("gpu_count_echo") is not None), gpus)
    if gpus not in (None, 1):
        out["gpu_count"] = gpus
    sizes, names, scalars = [], [], []
    for p in reply.get("params") or []:
        if not isinstance(p, dict):
            continue
        if p.get("kind") == "buffer":
            sizes.append(p.get("count"))
            names.append(p.get("name"))
        elif p.get("kind") == "scalar":
            scalars.append(p.get("value"))
    if sizes:
        out["counts"] = sizes
        if all(isinstance(x, str) and x for x in names) and len(set(names)) == len(names):
            out["count_names"] = names
    if scalars:
        out["scalars"] = scalars
    if isinstance(reply.get("work_key"), dict):
        out["work"] = reply["work_key"]
    pre = (bench or {}).get("pre_steps")
    if isinstance(pre, dict):
        # a pre-phase (KernelBox's echo) changes the state every timed launch starts from
        out["pre_steps"] = pre.get("steps")
    ph = phased_subject(bench)
    if ph != "off":
        out["phased"] = ph
        return out
    lps = (bench or {}).get("launches_per_sample")
    if isinstance(lps, int) and not isinstance(lps, bool) and lps != 1:
        out["launches_per_sample"] = lps
    return out


def _same_counts(a: dict, b: dict) -> bool:
    """Buffer counts of two runs. When both runs name their buffers (count_names), a name both have
    must hold the same count, and the counts of the other names compare as a multiset: a tensor-map
    kernel and its pointer twin name the same buffers, but the twin's [buffers] entry is listed after
    the parameters. Without names on both sides (a row recorded before them) the counts compare
    by position, as they always did, so one kernel's swapped sizes never pass as the same work."""
    x, y = a.get("counts"), b.get("counts")
    nx, ny = a.get("count_names"), b.get("count_names")
    if not (isinstance(x, list) and isinstance(y, list) and isinstance(nx, list)
            and isinstance(ny, list) and len(nx) == len(x) and len(ny) == len(y)):
        return x == y
    try:
        bx, by = dict(zip(nx, x)), dict(zip(ny, y))
    except TypeError:                   # an unhashable name (a hand-edited row): no pairing
        return x == y
    if len(bx) != len(x) or len(by) != len(y):
        return x == y                   # a repeated name: no pairing to trust
    shared = set(bx) & set(by)
    if any(bx[k] != by[k] for k in shared):
        return False
    try:
        return Counter(v for k, v in bx.items() if k not in shared) == \
            Counter(v for k, v in by.items() if k not in shared)
    except TypeError:                   # an unhashable count: only the same list matches
        return x == y


def work_differs(a: Optional[dict], b: Optional[dict]) -> Optional[list]:
    """The parameters whose inputs differ between two launch keys, as pair_verdict.work_key
    compares them; [] for the same inputs, None when either key records none (inputs unknown)."""
    wa = a.get("work") if isinstance(a, dict) else None
    wb = b.get("work") if isinstance(b, dict) else None
    if not isinstance(wa, dict) or not isinstance(wb, dict):
        return None
    from .pair_verdict import work_params_differ
    return work_params_differ(wa, wb)


def launch_differs(a: Optional[dict], b: Optional[dict]) -> list:
    """The launch keys two runs disagree on; [] when either has none recorded. ``counts`` compare as
    _same_counts says; ``count_names`` only serves that comparison. ``work`` differs unless both
    record it and work_differs finds no parameter apart. A ``gpu_count`` of "auto" that no worker
    echoed matches nothing, because nothing says how many GPUs either ran on. The stored keys keep
    parameter order."""
    if not a or not b:
        return []
    keys = (set(a) | set(b)) - {"count_names"}
    return sorted(k for k in keys
                  if not (_same_counts(a, b) if k == "counts"
                          else work_differs(a, b) == [] if k == "work"
                          else a.get(k) == b.get(k) != "auto" if k == "gpu_count"
                          else a.get(k) == b.get(k)))


# Keys that change only how a kernel covers its work (a thread-per-row and a
# warp-per-row version), so an A/B of whole-kernel times still stands.
SHAPE_KEYS = frozenset({"grid", "block", "shmem", "cluster"})
SHAPE_CAVEAT = ("the two runs launch differently ({keys}): the call compares "
                "whole-kernel times on the same inputs, GPU, timing mode and L2 "
                "policy, not one launch shape against another")
INPUTS_UNKNOWN = ("inputs unknown: a run was recorded without its inputs (each buffer's "
                  "element type and starting fill), so nothing says the two ran on the same "
                  "data")


#: across_runs' word when one time is phase-dithered and the other sits on the tick
DITHER_DIFFERS = ("the previous run's time is {prev} and this one's is {cur}, so they can "
                  "differ by up to one tick whatever the kernel did")


def across_runs(prev: dict, cur: dict, g: dict, key: Optional[dict] = None,
                shape_ok: bool = False) -> dict:
    """This run's benchmark ``cur`` against a previous ledger row on the
    across-runs rule. ``shape_ok`` (bench_ledger vs): a SHAPE_KEYS-only
    difference still gets a call, with ``caveat``."""
    pm = _num(prev.get("median_us"))
    if pm is None and _num(prev.get("median_ms")) is not None:
        pm = prev["median_ms"] * 1000.0
    cm = _num(cur.get("median_us"))
    if cm is None and _num(cur.get("median_ms")) is not None:
        cm = cur["median_ms"] * 1000.0
    out = {"run_id": prev.get("run_id"), "t": prev.get("t"), "median_us": pm,
           "patch_id": prev.get("patch_id"), "rule": ACROSS_RULE, "time": TIME_BASIS}
    other = gpu_diff(prev, g)
    diff = launch_differs(prev.get("launch"), key)
    inputs = work_differs(prev.get("launch"), key)
    if inputs != [] and "work" not in diff:
        # launch_differs reads no key of a row without a launch; its inputs are unknown all the same
        diff = sorted(diff + ["work"])
    if not (pm and pm > 0 and cm and cm > 0):
        out.update(call=None, why="a median is missing")
        return out
    out["delta_pct"] = (cm / pm - 1) * 100
    out["noise_pct"] = noise_pct(ACROSS_RUNS_FLOOR_PCT, cur,
                                 {"cv": prev.get("cv"), "iters": prev.get("n")})
    if "ran" in (prev.get("outcome"), cur.get("outcome")):
        out["unchecked"] = "a side had no expected output to check: its time is of an unchecked result"
    was, now = dither_state([prev]) is True, dither_state([cur]) is True
    if was != now:
        out.update(call=None, dither_differs=True,
                   why=DITHER_DIFFERS.format(prev="phase-dithered" if was else "on the timer tick",
                                             cur="phase-dithered" if now else "on the timer tick"))
    elif other:
        out.update(call=None, gpu=other,
                   why="the previous run was on another GPU" if other == "other"
                   else "the two runs' GPUs cannot be matched")
    elif inputs is None:
        # inputs: "unknown" lets a reader say so without parsing the why
        out.update(call=None, launch_differs=diff, inputs="unknown", why=INPUTS_UNKNOWN)
    elif diff and not (shape_ok and set(diff) <= SHAPE_KEYS):
        words = [KEY_VERSION_WORDS if k == "key_version" else k for k in diff if k != "work"] + (
            ["other inputs in " + ", ".join(inputs)] if inputs else [])
        out.update(call=None, launch_differs=diff,
                   why="the previous run had another launch: " + ", ".join(words))
    else:
        p, n = out["delta_pct"], out["noise_pct"]
        out["call"] = "PARITY" if abs(p) < n else "FASTER" if p < 0 else "SLOWER"
        if diff:
            out.update(launch_differs=diff, caveat=SHAPE_CAVEAT.format(keys=", ".join(diff)))
    return out


def _ms_stats(b: dict) -> Optional[dict]:
    """A benchmark block in paired_verdict's ms keys, or None if one is missing."""
    need = ("mean_ms", "median_ms", "mean_ci95_ms", "iters")
    if not isinstance(b, dict) or any(_num(b.get(k)) is None for k in need):
        return None
    return {k: float(b[k]) if k != "iters" else int(b[k]) for k in need}


def dither_state(blocks: list):
    """True when every block's time is phase-dithered (sub-tick), else the code of why one sits
    on the timer tick (its ``on_the_tick``, or "old" for a block from before the dither;
    ``bench_dither.REASONS`` words each code); None for no blocks."""
    blocks = [b for b in blocks if isinstance(b, dict)]
    if not blocks:
        return None
    for b in blocks:
        if b.get("dithered") is not True:
            return str(b.get("on_the_tick") or "old")
    return True


def on_the_tick_words(code: str) -> str:
    """The words for an ``on_the_tick`` code (bench_dither.REASONS); an unknown code as is."""
    from ..bench_dither import REASONS
    return REASONS.get(code, code)


def _cut_ms(b: dict) -> float:
    d = b.get("dither") if isinstance(b, dict) else None
    c = _num(d.get("cut_us")) if isinstance(d, dict) else None
    return c / 1e3 if c else 0.0


def _charge_tail(blocks: list, sa: list, sb: list):
    """``(sa, sb, charge_ms)``: side 1's rounds charged for slow launches of its own, which
    same_dispatch reads only to stop a FASTER call. The serve's
    estimate leaves far samples out as other contexts' time slices (``dither.cut_us``, signed;
    none on a block the serve did not subtract from), but a kernel that is itself sometimes slow
    loses them too; side 1 pays any cut beyond side 0's, as kbox's promotions do
    (phase_dither.charge_tail), so the estimate never makes it win."""
    from kerneltools import phase_dither as pd
    cuts_a, cuts_b = [_cut_ms(b) for b in blocks[0::2]], [_cut_ms(b) for b in blocks[1::2]]
    raw = {"a": [x["mean_ms"] + c for x, c in zip(sa, cuts_a)],
           "b": [y["mean_ms"] + c for y, c in zip(sb, cuts_b)]}
    rows, charge = pd.charge_tail({"a": sa, "b": sb}, raw, "a", "b")
    return rows["a"], rows["b"], charge


def _own_rounds(blocks: list, rows: list) -> list:
    """One side's rounds as phase_dither.own_launches_verdict reads them: each fenced row, its mean
    over every launch (the row plus the dither's signed ``cut_us``), that mean's ci95 and how many
    launches the fence cut (``dither.cut_n``; a block without one cut none)."""
    out = []
    for b, row in zip(blocks, rows):
        d = b.get("dither") if isinstance(b, dict) and isinstance(b.get("dither"), dict) else {}
        n = d.get("cut_n")
        n = n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 0
        ci = _num(d.get("plain_ci95_us"))
        r = {"row": row, "plain_ms": row["mean_ms"] + _cut_ms(b), "cut": n,
             "plain_ci95_ms": ci / 1e3 if ci is not None and n else row["mean_ci95_ms"]}
        if d.get("basis") == "median" and isinstance(row.get("iters"), int):
            r["n"] = row["iters"]        # a median row already counts every launch, the cut ones too
        out.append(r)
    return out


def same_dispatch(b0: dict, b1: dict, gpu: Optional[dict] = None,
                  rounds: Optional[list] = None, *, quantum_us: Optional[float] = None) -> dict:
    """Side 0 (original or pinned ref) against side 1, timed in one dispatch,
    on kbox's paired_verdict. ``quantum_us`` floors the noise in place of the GPU's
    completion tick (a span's %globaltimer tick, :func:`span_compare`).

    ``rounds``: ``[(side-0 block, side-1 block), ...]`` in round order (even
    rounds ran side 0 first); a failed or withheld item is None. Only complete
    pairs are judged: no round 0 means INCONCLUSIVE; the kept pairs are the
    largest set with equal A-first and B-first rounds (the rest in
    ``rounds_dropped``), and one order only is ``order_unbalanced``. Without
    ``rounds`` (an older reply), ``b0``/``b1`` are the one round."""
    out = {"rule": SAME_RULE, "time": TIME_BASIS}
    if rounds is None:
        a, b = _ms_stats(b0), _ms_stats(b1)
        if a is None or b is None:
            out.update(call="INCONCLUSIVE", why="a side's benchmark lacks mean, "
                       "median, mean_ci95 or iters (a worker older than the rule)")
            return out
        blocks, sa, sb = [b0, b1], [a], [b]
    else:
        complete = {}
        for k, pair in enumerate(rounds):
            x, y = pair if isinstance(pair, (tuple, list)) else (None, None)
            sx, sy = _ms_stats(x), _ms_stats(y)
            if sx is not None and sy is not None:
                complete[k] = (x, y, sx, sy)
        if 0 not in complete:
            out.update(call="INCONCLUSIVE",
                       why="round 0, the pair whose outputs were checked, has no "
                           "timing (withheld or failed): the other rounds' times "
                           "may be of other work")
            return out
        ab = [k for k in sorted(complete) if k % 2 == 0]
        ba = [k for k in sorted(complete) if k % 2 == 1]
        m = min(len(ab), len(ba))
        if len(rounds) > 1 and m == 0:
            out.update(call="INCONCLUSIVE", order_unbalanced=True,
                       rounds_dropped=[k for k in range(len(rounds)) if k not in complete],
                       why="only side-0-first rounds have times: an order effect "
                           "(the second cubin of a round slower) cannot be told "
                           "from a change")
            return out
        use = sorted(ab[:m] + ba[:m]) if m else [0]
        dropped = [k for k in range(len(rounds)) if k not in use]
        blocks = [blk for k in use for blk in complete[k][:2]]
        sa = [complete[k][2] for k in use]
        sb = [complete[k][3] for k in use]
        out.update(rounds=len(use),
                   order="".join("AB" if k % 2 == 0 else "BA" for k in use))
        if len(use) >= 2:
            out["rule"] = SAME_RULE_ROUNDS.format(n=len(use))
        if dropped:
            out["rounds_dropped"] = dropped
    # one dispatch times both sides with one bench, but a block whose server echoed other phase
    # settings, or none, times other work, so it gets no call
    subjects = list(dict.fromkeys(phased_subject(x) for x in blocks))
    if len(subjects) > 1:
        out.update(call="INCONCLUSIVE", why=PHASED_DIFFERS_WHY.format(
            subjects=" against ".join("unphased" if s == "off" else s for s in subjects[:2])))
        return out
    from kerneltools import ab_verdict as rr
    # the coarsest timer step of any block floors the noise (sides may chain
    # different launch counts); at least as strict as kbox A/B, which uses side A's
    facts = rr.gpu_facts(gpu or {})
    tss = [rr.timer_summary(x or {}, facts) for x in blocks]
    qs = [q for q in (_num(t.get("quantum_us")) for t in tss) if q is not None]
    q_us = quantum_us if quantum_us is not None else max(qs) if qs else None
    ts = tss[-1]
    # phase-dithered rounds (serve bench_dither) carry the tick's error in their spread, so
    # the step floors nothing; one round on the tick judges them all with the step
    dithered = dither_state(blocks)
    quantum_ms = q_us / 1000.0 if q_us else None
    v = rr.paired_verdict(sa, sb, quantum_ms=quantum_ms, dithered=dithered is True)
    # a side whose fence cut launches in nearly every round while the other's did not is slow on
    # launches of its own, not another context's time slices, so both sides are judged on every launch
    # (floored at the timer step, as above, when a block sat on the tick)
    from kerneltools import phase_dither as pd
    own = pd.own_launches_verdict(_own_rounds(blocks[0::2], sa), _own_rounds(blocks[1::2], sb),
                                  quantum_ms=quantum_ms, dithered=dithered is True)
    if own is not None:
        v, sa, sb = own["verdict"], own["a"], own["b"]
        out["own_launches"] = own["own"]
    elif v.get("call") == "FASTER":
        # kbox's promotion gate: side 1 is faster only if it stays faster once charged for the
        # launches of its own its estimate left out (any side's, dithered or on medians). The
        # charge only ever blocks a win: added to every round, one other context's time slice on
        # side 1 alone would read as a steady loss
        ca, cb, charge = _charge_tail(blocks, sa, sb)
        if charge and rr.paired_verdict(ca, cb, quantum_ms=quantum_ms,
                                        dithered=dithered is True).get("call") != "FASTER":
            v = dict(v, call="PARITY")
            out["tail_charge_us"] = round(charge * 1e3, 4)
    if dithered is True:
        out["dithered"] = True
    elif isinstance(dithered, str):
        out["on_the_tick"] = dithered
    ma = sum(x["mean_ms"] for x in sa) / len(sa)
    out["call"] = v["call"] if v.get("call") in _CALLS else "INCONCLUSIVE"
    # delta = A - B: positive means side 1 is faster
    out["delta_pct"] = -100.0 * v["delta_mean_ms"] / ma if ma else None
    if _num(v.get("noise_ms")) is not None and ma:
        out["noise_pct"] = 100.0 * v["noise_ms"] / ma
    med_a = statistics.median(x["median_ms"] for x in sa)
    med_b = statistics.median(x["median_ms"] for x in sb)
    out["median_delta_pct"] = (med_b / med_a - 1) * 100 if med_a else None
    out["speedup"] = v.get("speedup_median")
    if len(sa) >= 2:
        # per-round change of side 1: an order effect flips sign round to round
        out["round_delta_pct"] = [(y["mean_ms"] / x["mean_ms"] - 1) * 100
                                  if x["mean_ms"] else None
                                  for x, y in zip(sa, sb)]
        # an agent may read a +-5 % alternation as noise
        out["order_note"] = "a round's delta can flip with its order (AB, BA); the ABBA mean cancels that"
    for k in ("noise_method", "within_quantum", "inconclusive"):
        if v.get(k) is not None:
            out[k] = v[k]
    if q_us:
        out["quantum_us"] = q_us
    elif ts.get("quantum_unknown"):
        out["quantum_unknown"] = ts["quantum_unknown"]
    return out


#: what a span compare's times are (benchmark.span, KernelBox's _bench_span.py)
SPAN_TIME_BASIS = ("span: the kernel's own time, from the earliest CTA's entry to the last CTA's "
                   "exit by %globaltimer, with no launch overhead or event tick")


def span_block(b) -> Optional[dict]:
    """A benchmark block's span as a block :func:`same_dispatch` judges, or None when the block
    has no span time (none asked, or withheld). A block bench_dither withheld for want of its
    reference keeps its span: the dither runs before the kernel's stamps, outside the span."""
    s = b.get("span") if isinstance(b, dict) else None
    if _ms_stats(s) is None or s.get("withheld"):
        return None
    return dict(s, launches_per_sample=1,
                **{k: b[k] for k in ("l2_start", "l2_prep", "verify") if k in b})


def span_compare(b0: dict, b1: dict, rounds: Optional[list] = None) -> Optional[dict]:
    """The paired call on the two sides' spans (``bench.span``), or None when no block carries
    one. The noise is floored at the coarsest %globaltimer tick a block saw, never the GPU's
    completion tick, which a span does not hold. A round whose span was withheld counts as a
    failed round, as a withheld time does."""
    pairs = rounds if rounds is not None else [(b0, b1)]
    if not any(isinstance(x, dict) and isinstance(x.get("span"), dict) for p in pairs for x in p):
        return None
    spans = [(span_block(x), span_block(y)) for x, y in pairs]
    if None in spans[0]:
        # round 0 holds the checked outputs: without its span there is no call, and its reason
        return {"call": "INCONCLUSIVE", "rule": SAME_RULE, "time": SPAN_TIME_BASIS,
                "why": "round 0's span has no time on a side (withheld, or not asked): "
                       + "; ".join(str(((x or {}).get("span") or {}).get("withheld") or "not asked")
                                   for x, s in zip(pairs[0], spans[0]) if s is None)}
    # the floor from the rounds same_dispatch keeps: complete ones, as many side-0-first (even)
    # as side-1-first (odd), never a dropped round's
    complete = [k for k, p in enumerate(spans) if None not in p]
    ab, ba = [k for k in complete if k % 2 == 0], [k for k in complete if k % 2 == 1]
    m = min(len(ab), len(ba))
    kept = (ab[:m] + ba[:m]) if m else [0]
    ticks = [_num(s.get("tick_ns")) for k in kept for s in spans[k]]
    ticks = [t for t in ticks if t is not None]
    out = same_dispatch(spans[0][0] or {}, spans[0][1] or {}, None,
                        rounds=spans if rounds is not None else None,
                        quantum_us=max(ticks) / 1000.0 if ticks else None)
    # the event tick's words do not describe a span, which has its own timer
    for k in ("on_the_tick", "dithered", "quantum_unknown"):
        out.pop(k, None)
    if not ticks:
        out["quantum_unknown"] = "no two spans of a round differed, so the %globaltimer step is unknown"
    out["time"] = SPAN_TIME_BASIS
    return out


# stats that pool exactly over rounds, or by the median of the rounds
_POOL_NEED = ("mean_ms", "median_ms", "min_ms", "max_ms", "variance_ms2", "iters")


def pool_side(blocks: list) -> Optional[dict]:
    """One side's benchmark over its timed rounds, in the worker's shape: the
    first round's block with stats pooled by ``remote_run.pool_rounds`` and
    quartiles the median of the rounds', plus ``pooled_rounds`` and
    ``round_medians_us``. None when a block lacks a needed stat."""
    if not blocks or any(not isinstance(b, dict) or "withheld" in b
                         or any(_num(b.get(k)) is None for k in _POOL_NEED)
                         for b in blocks):
        return None
    from kerneltools import ab_verdict as rr
    out = dict(blocks[0])

    def pooled(prefix):
        stats = [{k: float(b[prefix + k]) for k in _POOL_NEED if k != "iters"}
                 | {"iters": int(b["iters"])} for b in blocks]
        p = rr.pool_rounds(stats)
        sd = math.sqrt(p["variance_ms2"])
        p.update(stddev_ms=sd, cv=(sd / p["mean_ms"]) if p["mean_ms"] else 0.0)
        for q in ("p25_ms", "p75_ms", "iqr_ms"):
            vals = [_num(b.get(prefix + q)) for b in blocks]
            if all(v is not None for v in vals):
                p[q] = statistics.median(vals)
        p.pop("rounds", None)
        return p
    for prefix in ("", "wall_"):
        if prefix and not all(all(_num(b.get(prefix + k)) is not None
                                  for k in _POOL_NEED if k != "iters")
                              for b in blocks):
            for k in [k for k in out if k.startswith("wall_")]:
                del out[k]
            continue
        p = pooled(prefix)
        if prefix:
            p.pop("iters", None)
        for k, v in p.items():
            if k == "iters" or k == "cv":
                out[prefix + k] = v
            elif k.endswith("_ms"):
                out[prefix + k] = v
                out[prefix + k[:-3] + "_us"] = v * 1000.0
            elif k.endswith("_ms2"):
                out[prefix + k] = v
                out[prefix + k[:-4] + "_us2"] = v * 1e6
    # sub-tick only when every round was; else the first round's reason it sits on the tick
    state = dither_state(blocks)
    out.pop("on_the_tick", None)
    out.pop("dithered", None)
    if state is True:
        out["dithered"] = True
    elif isinstance(state, str):
        # said outright, because callers lay the pooled side over round 0's block, whose
        # own "dithered": True would otherwise survive a later round on the tick
        out["dithered"] = False
        out["on_the_tick"] = state
    if isinstance(out.get("dither"), dict):
        # the first round's interval and cut describe that round alone; the pooled side's
        # absolute interval is its pooled ci95 and the reference's (the page folds them)
        out["dither"] = {k: v for k, v in out["dither"].items()
                         if k not in ("absolute_ci95_us", "cut_us", "cut_n", "plain_ci95_us")}
    out["pooled_rounds"] = len(blocks)
    out["round_medians_us"] = [float(b["median_ms"]) * 1000.0 for b in blocks]
    pres = [b.get("pre_steps") for b in blocks]
    if all(isinstance(p, dict) for p in pres):
        # the pre-phase's runs over every round, beside iters over every round
        out["pre_steps"] = dict(pres[0], **{
            k: sum(p[k] for p in pres) for k in ("launches", "timed")
            if all(isinstance(p.get(k), int) and not isinstance(p.get(k), bool) for p in pres)})
    powers = [b.get("power") for b in blocks]
    if any(isinstance(p, dict) for p in powers):
        # the side's power over every round it ran (design section 9); each round item keeps
        # its own block, raw handle included
        from kerneltools import power as bench_power
        out["power"] = bench_power.pool_power(powers)
    summaries = [b["phased"] for b in blocks if isinstance(b.get("phased"), dict)
                 and b["phased"].get("compact")]
    if summaries:
        # a phased side: its rounds' compact summaries, each with its round and order
        out["phased"] = summaries
    if any(isinstance(b.get("span"), dict) for b in blocks):
        out["span"] = _pool_spans([b.get("span") for b in blocks])
    return out


def _pool_spans(spans: list) -> dict:
    """A side's span over every round it ran (pooled as the event times are), or, when a round's
    span has no time, the first round's identity and that round's reason."""
    timeless = [k for k, s in enumerate(spans) if _ms_stats(s) is None or s.get("withheld")]
    pooled = None if timeless else pool_side(spans)
    if pooled is not None:
        ticks = [t for t in (_num(s.get("tick_ns")) for s in spans) if t is not None]
        spreads = [s.get("entry_spread_us") for s in spans]
        # the event tick's words do not describe a span; the entry spread is every round's
        out = {k: v for k, v in pooled.items()
               if k not in ("dithered", "on_the_tick", "entry_spread_us")}
        if all(isinstance(e, dict) and _num(e.get("median")) is not None
               and _num(e.get("max")) is not None for e in spreads):
            out["entry_spread_us"] = {"median": statistics.median(e["median"] for e in spreads),
                                      "max": max(e["max"] for e in spreads)}
        return dict(out, tick_ns=max(ticks) if ticks else None)
    first = spans[0] if isinstance(spans[0], dict) else {}
    k = timeless[0] if timeless else 0
    why = (spans[k] or {}).get("withheld") if isinstance(spans[k], dict) else None
    return {**{key: first[key] for key in ("output", "ctas", "clock") if key in first},
            "withheld": f"round {k}: {why or 'no span'}"}


#: the per-item worker timings a side's row sums (seconds)
_SIDE_TIMINGS = ("container_total_s", "seed_s", "benchmark_s")


def _sides_of(reply: dict, br: dict, sides=COMPARE_SIDES) -> dict:
    """Both sides' rows from ``bench_rounds``: median, mean, cv and iters (pooled over the
    rounds when pool_side could pool them, else round 0's), the minimum over every timed round
    (so reading it takes no extra get_page calls), and the items'
    summed worker, seed and benchmark seconds. The minimum is pool_side's, or when a round
    lacked a stat to pool (no ``pooled_rounds``) the least of the side's ok rounds, never round
    0's alone. A side with any dithered round has no minimum: a dithered median is an estimate
    below the timer's tick and its minimum a raw sample on the tick, so they do not compare."""
    out = {}
    for side in sides:
        b = (reply.get(side) or {}).get("benchmark") or {}
        row = {k: _num(b.get(k)) for k in ("median_us", "mean_us", "cv")}
        row["iters"] = b.get("iters")
        items = [it for it in br.get("items") or ()
                 if isinstance(it, dict) and it.get("side") == side]
        timed = [it["benchmark"] for it in items
                 if it.get("ok") and isinstance(it.get("benchmark"), dict)
                 and "withheld" not in it["benchmark"]]
        if b.get("dithered") is True or any(x.get("dithered") is True for x in timed):
            row["min_us"] = None
        elif "pooled_rounds" in b:
            row["min_us"] = _num(b.get("min_us"))
        else:
            mins = [m for m in (_num(x.get("min_us")) for x in timed) if m is not None]
            row["min_us"] = min(mins) if mins else _num(b.get("min_us"))
        for k, name in zip(_SIDE_TIMINGS, ("worker_s", "seed_s", "benchmark_s")):
            vals = [_num(it.get(k)) for it in items]
            if vals and all(v is not None for v in vals):
                row[name] = round(sum(vals), 4)
        row["items"] = len(items)
        out[side] = {k: v for k, v in row.items() if v is not None}
    return out


def rounds_of(reply: dict, sides=None) -> Optional[list]:
    """A compare's or a pair's timed rounds for ``same_dispatch``, or None for
    one round. ``sides``: as :func:`sides_of`, a compare's by default."""
    br = reply.get("bench_rounds")
    if not isinstance(br, dict) or not isinstance(br.get("items"), list):
        return None
    n = br.get("rounds")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        return None
    names = sides_of(reply, sides) or COMPARE_SIDES
    pairs = [[None, None] for _ in range(n)]
    for it in br["items"]:
        if not isinstance(it, dict):
            continue
        k, side = it.get("round"), it.get("side")
        if isinstance(k, int) and 0 <= k < n and side in names:
            pairs[k][names.index(side)] = (
                it.get("benchmark") if it.get("ok") is not False else None)
    return [(a, b) for a, b in pairs]


def split_gpus_why(uuids) -> str:
    """Why a dispatch whose items name two or more GPUs gets no timing call."""
    named = sorted({u for u in uuids if isinstance(u, str) and u})
    return (f"the items of this one dispatch ran on {len(named)} different GPUs "
            f"({', '.join(gpu_short(u) for u in named)}), and times from two boards are not "
            "comparable (two boards of one model differ by a few percent), so no timing call. "
            "One batch should run on one GPU: run it again, and if it repeats, report it as a "
            "KernelBox bug")


def gpu_short(uuid: str) -> str:
    """A GPU UUID's first 8 hex digits, as the replies show a board."""
    return uuid[4:12] if uuid.startswith("GPU-") else uuid[:8]


GPU_UNPROVEN = ("an item that ran named no GPU, so that every item ran on one board is "
                "unproven, and there is no timing call (a KernelBox worker older than the "
                "gpu.uuid echo)")


def timing_withheld_why(reply: dict, sides=None) -> Optional[str]:
    """Why no timing call of this run stands (items of the one dispatch on two
    GPUs, a withheld or failed ABBA round, or a side's failed benchmark verify),
    else None. Its ledger rows then carry this as ``timing_withheld``.
    ``sides``: as :func:`sides_of`."""
    br = (reply or {}).get("bench_rounds")
    if isinstance(br, dict) and isinstance(br.get("timing_withheld"), str):
        return br["timing_withheld"]
    if isinstance((reply or {}).get("timing_withheld"), str) and reply["timing_withheld"]:
        return reply["timing_withheld"]
    if isinstance(br, dict) and br.get("same_gpu") is False:
        return split_gpus_why(it.get("gpu_uuid") for it in br.get("items") or ())
    bad = _withheld_rounds(br) if isinstance(br, dict) else []
    if not bad:
        # no rounds: a side's own withheld or failed-verify benchmark withholds too
        return _verify_failed_why(reply or {}, sides)
    fails = _rounds_failed(br)
    failed_rounds = {f["round"] for f in fails}
    held = [k for k in bad if k not in failed_rounds]
    parts = [f"round {f['round']}'s {f['side']} item failed: {f['why'][:160]}"
             for f in fails]
    if held:
        parts.append("KernelBox withheld the benchmark of round(s) "
                     + ", ".join(map(str, held)) + " (its check launch did not "
                     "reproduce the first launch or missed the expected outputs, "
                     "or a timed copy failed them: work skipped or changed on "
                     "later launches)")
    return "; ".join(parts) + ", so no timing call"


def _verify_failed_why(reply: dict, sides=None) -> Optional[str]:
    """Why no time stands when one of the run's own benchmark blocks was
    withheld or failed its verify (work skipped or changed on later launches).
    ``sides``: as :func:`sides_of`."""
    names = sides_of(reply, sides)
    if names:
        holders = [(k, reply.get(k)) for k in names]
    else:
        holders = [(None, reply)]
    for side, h in holders:
        b = h.get("benchmark") if isinstance(h, dict) else None
        if not isinstance(b, dict):
            continue
        if "withheld" in b or (b.get("verify") or {}).get("ok") is False:
            what = f"the {side} side's" if side else "the"
            own = (f": {b['withheld'][:160]}" if isinstance(b.get("withheld"), str)
                   and b["withheld"] else "")
            return (f"KernelBox's benchmark verify failed on {what} benchmark "
                    "(its check launch did not reproduce the first launch or "
                    "missed the expected outputs: work skipped or changed on "
                    f"later launches{own}), so no timing call")
    return None


def _rounds_failed(br: dict) -> list:
    """Items that failed to execute, each ``{round, side, why}``."""
    return [f for f in (br.get("rounds_failed") or ())
            if isinstance(f, dict) and isinstance(f.get("round"), int)
            and isinstance(f.get("why"), str)]


# what a withheld benchmark block keeps: how it ran, never a time
# (KernelBox one_off_run._withhold_bench); ``phased_settings`` is the echoed phased settings
# alone, which carry no time, so a withheld run keeps its subject (design section 8.3)
_WITHHELD_KEEP = ("verify", "l2_start", "l2_mode", "l2_prep", "launches_per_sample",
                  "timer", "l2_between_launches", "launches_auto", "seed_note",
                  "side", "headline", "phased_settings", "pool", "pool_overlap")


def withheld_block(b: dict, why: str) -> dict:
    """KernelBox's withheld shape of ``b``: how it ran, ``withheld`` = why. Everything phased,
    power included, goes with the times (an interval's launches and the energy per launch
    encode them), except the phased settings."""
    out = {k: b[k] for k in _WITHHELD_KEEP if k in b}
    settings = phased_settings_of(b)
    if settings is not None:
        out["phased_settings"] = dict(settings)
    return dict(out, withheld=why)


#: the times a two-sided reply may flatten onto each side (bench_pair's a and b carry
#: their pooled median_us, cv and iters beside the benchmark block)
SIDE_TIME_KEYS = ("median_us", "mean_us", "min_us", "cv", "iters")


def withhold_times(reply: dict, sides=None) -> Optional[str]:
    """When :func:`timing_withheld_why` says so, take every time out of the
    reply before anyone reads it and return why; else None.

    Each benchmark becomes the withheld shape, round stats leave
    ``bench_rounds.items``, and the originals move whole to
    ``withheld_rounds_raw``, outside every field a reader takes a time from.
    ``sides``: as :func:`sides_of`, so a pair's ``a`` and ``b`` are both
    withheld, the times flattened onto each side (SIDE_TIME_KEYS) too. Run it
    before the ledger and the timing block."""
    why = timing_withheld_why(reply, sides)
    names = sides_of(reply, sides)
    if not why:
        return None
    br = reply.get("bench_rounds") if isinstance(reply.get("bench_rounds"), dict) else None
    raw = {"items": []}
    def _withhold(holder: dict, key: str) -> None:
        b = holder.get("benchmark")
        if isinstance(b, dict) and "withheld" not in b:
            raw.setdefault(key, b)
            holder["benchmark"] = withheld_block(b, why)
    if names:
        for side in names:
            sp = reply.get(side)
            if isinstance(sp, dict):
                _withhold(sp, side)
                flat = {k: sp.pop(k) for k in SIDE_TIME_KEYS if k in sp}
                if flat:
                    raw.setdefault(side + "_flat", flat)
    else:
        _withhold(reply, "benchmark")
    # provenance carries side 1's benchmark too (often one dict)
    for holder in (reply.get("execution"), (reply.get("run") or {}).get("execution")
                   if isinstance(reply.get("run"), dict) else None):
        if isinstance(holder, dict):
            _withhold(holder, "execution")
    if br is not None:
        bad = _withheld_rounds(br)
        for it in br.get("items") or ():
            if isinstance(it, dict):
                raw["items"].append({"item": it.get("item"), "side": it.get("side"),
                                     "round": it.get("round"),
                                     "benchmark": it.pop("benchmark", None)})
        br.update(withheld_rounds=bad, timing_withheld=why)
    reply["withheld_rounds_raw"] = raw
    reply["timing_withheld"] = why
    return why


def _withheld_rounds(br: dict) -> list:
    """Rounds with a withheld benchmark, a failed benchmark verify, a timed
    copy that failed its expected outputs, or an item that failed to execute."""
    if isinstance(br.get("withheld_rounds"), list):
        return list(br["withheld_rounds"])      # withhold_times already ran
    bad = {f["round"] for f in _rounds_failed(br)}
    for it in br.get("items") or ():
        if not isinstance(it, dict):
            continue
        b = it.get("benchmark")
        if isinstance(b, dict) and ("withheld" in b
                                    or (b.get("verify") or {}).get("ok") is False):
            bad.add(it.get("round"))
        if it.get("expected_pass") is False:
            bad.add(it.get("round"))
    return sorted(k for k in bad if isinstance(k, int))


# what a round's block keeps in ``bench_rounds.items``: stats, verdict inputs and
# how it was timed, its power (the raw handle included, as pool_power returns none) and SM
# clock (a round's own, for M5's mismatch flags), and its phased compact summary; headline,
# notes and samples stay on the side's block
_ROUND_KEEP = ("iters", "cv", "wall_cv", "launches_per_sample", "l2_start",
               "l2_mode", "timer", "withheld", "power", "sm_clock_mhz", "dithered",
               "on_the_tick", "pool_overlap")
# a round's span (benchmark.span) as span_compare and pool_side read it
_ROUND_SPAN_KEEP = ("output", "ctas", "iters", "cv", "tick_ns", "withheld", "clock")
# cut_n and plain_ci95_us: what same_dispatch reads to tell a side's own slow launches
_ROUND_DITHER_KEEP = ("cut_us", "cut_n", "plain_ci95_us", "reference_us", "reference_ci95_us",
                      "basis")

#: the one-round note of a phased Compare (design section 9): each round is one observation, so
#: one round leaves the paired verdict INCONCLUSIVE whatever the benchtime
PHASED_ONE_ROUND = ("a phased Compare needs two or more rounds: each round is one phased "
                    "observation per side, so one round gives the paired verdict no spread")


def is_phased_bench(bench) -> bool:
    """Whether a bench (a request's wired table) asks for phased timing."""
    return isinstance(bench, dict) and isinstance(bench.get("phased"), (bool, dict)) \
        and bench.get("phased") is not False


def compact_phased(ph):
    """``benchmark.phased`` as a reply or record may hold it: a result block becomes its
    compact summary (kerneltools.phased.compact), and a summary, a per-round list or a marked
    block (``unavailable``) stays as it is."""
    if not isinstance(ph, dict) or "schema" not in ph:
        return ph
    from kerneltools import phased as phased_timing
    try:
        return phased_timing.compact(ph)
    except phased_timing.PhasedError as e:
        # the echoed settings stay, so the run's subject stays phased and never matches an
        # unphased run; a block without them gets settings that match only
        # themselves
        settings = ph.get("settings")
        return {"unreadable": str(e)[:300],
                "settings": settings if isinstance(settings, dict) else {"unreadable": True}}


def slim_power(p):
    """``benchmark.power`` without inline raw readings: the series is a run payload of
    KernelScope's store (serve/power_store.py), so a reply carries the handle, not the data."""
    if not isinstance(p, dict) or not isinstance(p.get("raw"), dict) or "data" not in p["raw"]:
        return p
    raw = {k: v for k, v in p["raw"].items() if k in ("kind", "rows", "store_error")}
    raw["unavailable"] = "the readings arrived inline and are in CUDA Explorer's run store"
    return dict(p, raw=raw)


def _round_block_of(b: dict) -> dict:
    out = {k: v for k, v in b.items()
           if k in _ROUND_KEEP or k.endswith(("_ms", "_us", "_ms2", "_us2"))}
    if isinstance(b.get("pre_steps"), dict):
        # the round's pre-phase counts (KernelBox's echo), which pool_side sums
        out["pre_steps"] = {k: b["pre_steps"][k] for k in ("steps", "launches", "timed")
                            if k in b["pre_steps"]}
    v = b.get("verify")
    if isinstance(v, dict) and "ok" in v:
        out["verify"] = {"ok": v["ok"]}
    if "power" in out:
        out["power"] = slim_power(out["power"])
    if isinstance(b.get("phased"), dict):
        out["phased"] = compact_phased(b["phased"])
    d = b.get("dither")
    if isinstance(d, dict):
        # what a round's verdict reads of the phase dither: the cut that charges side 1
        # (same_dispatch), and the reference a pooled side folds into its interval (pool_side)
        out["dither"] = {k: d[k] for k in _ROUND_DITHER_KEEP if k in d}
    if isinstance(b.get("span"), dict):
        # what span_compare and pool_side read of a round's span, never its per-CTA listing
        out["span"] = {k: v for k, v in b["span"].items() if k in _ROUND_SPAN_KEEP
                       or k.endswith(("_ms", "_us", "_ms2", "_us2"))}
    return out


def bench_rounds_block(rr0, rr1, rr_rounds: list, bench: dict, *,
                       sides=COMPARE_SIDES, rounds: int = COMPARE_ROUNDS) -> dict:
    """``reply.bench_rounds`` of a timed compare or pair: round count and order
    (A = side 0), each item's budget, and one entry per dispatched item (side,
    round, ``ok``, stats, worker seconds). ``rr_rounds`` are the round copies'
    RunResults (mcp_exec.run_cubin_batch_mcp). ``sides`` names side 0 and
    side 1, and ``rounds`` is the round count that was asked for."""
    from ..mcp_bench import abba_one_round_why, abba_plan
    from ..mcp_result import batch_gpus, run_timed_out
    left_out = next((str(getattr(rr, "reason", "") or "")[:300]
                     for rr in rr_rounds
                     if (getattr(rr, "detail", None) or {}).get("stage")
                     == "bench-rounds"), None)
    if left_out is not None:
        rr_rounds = []          # refusal placeholders: nothing of them ran
    elif not rr_rounds:
        left_out = abba_one_round_why(bench, rounds)
    # what ran: the rounds dispatched and each item's budget
    ran_rounds = 1 + len(rr_rounds) // 2
    first, copies = abba_plan(bench, ran_rounds)
    order = [0, 1] + [s for s, _b in copies]
    ran = [rr0, rr1, *rr_rounds]
    # every item, the round copies too, must name one chip
    gpus = batch_gpus([getattr(rr, "mcp_result", None) for rr in ran],
                      [bool(getattr(rr, "ok", False)) for rr in ran])
    items = []
    for i, (rr, s) in enumerate(zip(ran, order)):
        res = getattr(rr, "mcp_result", None) or {}
        t = res.get("timings") if isinstance(res.get("timings"), dict) else {}
        e = {"item": i, "side": sides[s], "round": i // 2,
             "ok": bool(getattr(rr, "ok", False))}
        if gpus["uuids"][i]:
            e["gpu_uuid"] = gpus["uuids"][i]
        b = res.get("benchmark")
        if isinstance(b, dict) and b:
            e["benchmark"] = _round_block_of(b)
            ph = e["benchmark"].get("phased")
            if isinstance(ph, dict) and ph.get("compact"):
                # the overlay draws every round: each summary says which and in what order
                e["benchmark"]["phased"] = dict(ph, round=i // 2,
                                                order="AB" if (i // 2) % 2 == 0 else "BA")
        for k in _SIDE_TIMINGS:
            if _num(t.get(k)) is not None:
                e[k] = t[k]
        if not e["ok"]:
            e["why"] = str(getattr(rr, "reason", "") or "")[:300]
            if run_timed_out(getattr(rr, "detail", None)):
                e["timed_out"] = True
        cmp = res.get("compare")
        if i >= 2 and isinstance(cmp, dict) and isinstance(cmp.get("pass"), bool):
            # the worker's verdict on the copy's first launch
            e["expected_pass"] = cmp["pass"]
        items.append(e)
    # items that failed to execute; withheld and failed-compare items say so themselves
    failed = [{"round": e["round"], "side": e["side"],
               "why": e.get("why") or "the item failed",
               **({"timed_out": True} if e.get("timed_out") else {})}
              for e in items if not e["ok"]
              and "withheld" not in (e.get("benchmark") or {})
              and e.get("expected_pass") is not False]
    out = {"rounds": ran_rounds,
           "order": "".join("AB" if k % 2 == 0 else "BA" for k in range(ran_rounds)),
           "benchtime_s": first.get("benchtime"),
           "warmup": [first.get("warmup")] + ([copies[0][1].get("warmup")]
                                              if copies else []),
           "items": items}
    if gpus["same_gpu"] is not True:
        # absent when every item named one chip, which each item's gpu_uuid shows
        out["same_gpu"] = gpus["same_gpu"]
    if failed:
        out["rounds_failed"] = failed
    if ran_rounds == 1 and is_phased_bench(bench):
        # one round is always INCONCLUSIVE for a phased bench: say that, not benchtime
        left_out = PHASED_ONE_ROUND + (f" ({left_out})" if left_out else "")
    if left_out:
        out["left_out"] = left_out
    return out


def subject_of(reply: dict, bench: dict) -> dict:
    """The ledger fields picking the previous run of the same kernel, mode, L2
    policy and phased settings (``subjectOf`` in webui/outputpane_render.js).
    ``phased`` is there only for a phased block, so an unphased subject is the
    one it always was."""
    out = {"function": reply.get("function"),
           "mode": reply["mode"] if reply.get("mode") in _SIDES_OF_MODE else "single",
           "l2": l2_of(bench),
           "unverified": bool(reply.get("unverified_schedule"))}
    ph = phased_subject(bench)
    if ph != "off":
        out["phased"] = ph
    return out


def row_subject(row: dict) -> Optional[dict]:
    """A ledger row's subject, or None for an older row (never a baseline). A row
    without ``phased`` was timed unphased."""
    if "mode" not in row or "l2" not in row:
        return None
    out = {"function": row.get("function"), "mode": row["mode"], "l2": row["l2"],
           "unverified": bool(row.get("unverified"))}
    if isinstance(row.get("phased"), str) and row["phased"] != "off":
        out["phased"] = row["phased"]
    return out


def _median(xs: list):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = len(xs) // 2
    return xs[k] if len(xs) % 2 else (xs[k - 1] + xs[k]) / 2.0


def _measured_phase(summary) -> dict:
    if not isinstance(summary, dict):
        return {}
    return next((p for p in summary.get("phases") or () if isinstance(p, dict)
                 and p.get("name") == "measured"), {})


def power_summary(b) -> Optional[dict]:
    """A benchmark block's power in a few scalars (design section 10.1): ``state`` (of
    kerneltools.power.decode_power; why when not sampled), mean and max W, the busy share, the
    energy counter's reading over the window (``energy_mj``, an unphased window of 1 s or
    more), ``throttle`` (the reasons the sampler saw slow the clocks, an empty list when its
    polls saw none), and from the phased summary the measured phase's energy per launch, SM
    clock and temperature at its start and end and its ``throttle_shares`` (each slowing
    reason's share of the polls, apart from ``throttle_quiet``, kerneltools.phased's
    QUIET_REASONS); a pooled side's are the medians over its rounds, ``rounds`` long. ``missing`` names the energy or the SM clock when the
    block holds none, with the block's own reason, so a reader shows a dash and why rather
    than a gap. None for a block that asked for no power, or a withheld one."""
    if not isinstance(b, dict) or "withheld" in b or b.get("power") is None:
        return None
    from kerneltools import phased as phased_timing
    from kerneltools import power as bench_power
    QUIET_REASONS = phased_timing.QUIET_REASONS
    p = bench_power.decode_power(b.get("power"))
    if p["state"] != "sampled":
        return {"state": p["state"], "why": p["why"]}
    out = {"state": "sampled"}
    for k in ("mean_w", "max_w", "busy", "energy_mj"):
        if p[k] is not None:
            out[k] = p[k]
    # the sampler polls the clocks-event reasons on every tick and lists only those that slow the
    # clocks, so a sampled block with none listed polled them and saw none: an empty list, which
    # a reader tells from a summary without the key (not read)
    out["throttle"] = [str(r) for r in p["throttle"] if str(r) not in QUIET_REASONS]
    clk = bench_power.decode_sm_clock(b.get("sm_clock_mhz"))
    if clk["before"] is not None or clk["after"] is not None:
        out["sm_mhz"] = [clk["before"], clk["after"]]
    ph = b.get("phased")
    rounds = ph if isinstance(ph, list) else [ph] if isinstance(ph, dict) else []
    measured = [m for m in (_measured_phase(r) for r in rounds) if m]
    if measured:
        def med(path):
            vals = []
            for m in measured:
                v = m
                for key in path:
                    v = v.get(key) if isinstance(v, dict) else (
                        v[key] if isinstance(v, list) and isinstance(key, int)
                        and len(v) > key else None)
                vals.append(_num(v))
            return _median(vals)
        epl = med(("energy_per_launch_mj", "board"))
        if epl is not None:
            out["energy_per_launch_mj"] = epl
        for k in ("sm_mhz", "temp_c"):
            pair = [med((k, 0)), med((k, 1))]
            if any(v is not None for v in pair):
                out[k] = pair
        # the throttle shares of the rounds whose reasons were polled (a compact phase has an
        # empty map for polls that saw none, and no key when they were not read); a pooled
        # side's share of each reason is its median over those rounds, a round that did not
        # see it counting 0
        polled = [{**(m.get("throttle_quiet") if isinstance(m.get("throttle_quiet"), dict) else {}),
                   **m["throttle"]} for m in measured if isinstance(m.get("throttle"), dict)]
        if polled:
            names = {r for t in polled for r in t}
            shares = {r: _median([_num(t.get(r)) or 0.0 for t in polled]) for r in names}
            # the reasons that slow the clocks apart from the quiet ones, which a reader may
            # list as also set (a summary stored before the split mixes them in throttle)
            ranked = sorted(shares.items(), key=lambda kv: -kv[1])
            out["throttle_shares"] = {r: v for r, v in ranked if r not in QUIET_REASONS}
            quiet = {r: v for r, v in ranked if r in QUIET_REASONS and v > 0}
            if quiet:
                out["throttle_quiet"] = quiet
        if len(measured) > 1:
            out["rounds"] = len(measured)
    missing = {}
    if out.get("energy_mj") is not None and out["energy_mj"] <= 0:
        # a counter that did not move read nothing: 0 mJ is no energy
        del out["energy_mj"]
        missing["energy"] = "the energy counter did not move over this window"
    elif "energy_mj" not in out and "energy_per_launch_mj" not in out:
        missing["energy"] = _energy_missing(b, p, measured)
    if "sm_mhz" not in out:
        missing["sm_mhz"] = clk["unavailable"] or "the SM clock was not read"
    if missing:
        out["missing"] = missing
    return out


def _energy_missing(b: dict, p: dict, measured: list) -> str:
    """Why a power summary has no energy, in the words that apply to it: a phased item's
    measured phase, a pooled side's rounds, or the flat block's own note about the energy
    counter (it joins every note of the sampler's, so only the counter's clause is quoted)."""
    if measured:
        return "the measured phase's summary has no energy per launch"
    if b.get("phased") is not None:
        return ("a phased item's energy is its measured phase's, and this run's phased summary "
                "has no measured phase")
    if isinstance(b.get("power"), dict) and b["power"].get("rounds") is not None:
        return ("a pooled side keeps each round's energy counter reading apart, so no one "
                "reading covers its window")
    said = [c.strip() for c in str(p.get("note") or "").split(";") if "energy" in c]
    return said[0] if said else "no energy reading covers this window"


def _power_words(p: Optional[dict]) -> Optional[str]:
    if not isinstance(p, dict):
        return None
    if p.get("state") != "sampled":
        return f"no power ({p.get('state')}: {str(p.get('why') or '')[:80]})"
    parts = []
    if _num(p.get("mean_w")) is not None:
        parts.append(f"{p['mean_w']:.0f} W mean" + (f", {p['max_w']:.0f} W max"
                                                   if _num(p.get("max_w")) is not None else ""))
    if _num(p.get("energy_per_launch_mj")) is not None:
        parts.append(f"{p['energy_per_launch_mj']:.4g} mJ/launch")
    for k, unit in (("sm_mhz", "MHz SM"), ("temp_c", "C")):
        v = p.get(k)
        if isinstance(v, list) and len(v) == 2 and all(_num(x) is not None for x in v):
            parts.append(f"{v[0]:.0f}->{v[1]:.0f} {unit}")
    if p.get("throttle"):
        parts.append("throttle " + ",".join(map(str, p["throttle"]))[:60])
    if p.get("rounds"):
        parts.append(f"medians of {p['rounds']} rounds")
    return "; ".join(parts) or None


def power_block(reply: dict, names=None) -> Optional[dict]:
    """``timing.power``: :func:`power_summary` of the run's block, or of each side's under its
    name, and ``line``, the one line the brief picks (design section 10.2). None when no block
    asked for power."""
    if names:
        sides = {s: power_summary((reply.get(s) or {}).get("benchmark")) for s in names}
        if not any(sides.values()):
            return None
        out = {s: v for s, v in sides.items() if v is not None}
        line = "; ".join(f"{s}: {w}" for s, w in ((s, _power_words(v)) for s, v in out.items())
                         if w)
    else:
        one = power_summary(reply.get("benchmark"))
        if one is None:
            return None
        out, line = dict(one), _power_words(one)
    if line:
        out["line"] = "power " + line
    return out


# ------------------------------------------------------------------ clock and thermal flags
# A Compare's and a pair's sides compared by the one rule in kerneltools.power (design section 9):
# kbox's clock guard over each round's SM clock, and the thermal check over each round's compact
# phased summary. A flag is a caveat beside the call, never a block.

#: kbox's clock guard in KernelScope's words (kerneltools.power.clock_rule). The web UI keeps the
#: part before ", over kbox's" (benchpair.js, refcompare.js), so that phrase stays as it is.
CLOCK_CAVEAT = ("the two sides' SM clocks differ by {diff:.1f} % in the median round (arm "
                "medians {a:.0f} vs {b:.0f} MHz), over kbox's {lim:.0f} % clock guard; the "
                "call stands, because the sides alternate on one board in one dispatch, so a "
                "clock drift already shows as round-to-round noise")
CLOCK_UNAVAILABLE = ("the server samples no SM clock per timed item (capability "
                     "run_cubin_bench_clock)")
#: why a thermal mismatch leaves the call standing, the clock caveat's reason
THERMAL_STANDS = ("the call stands, because the sides alternate on one board in one dispatch, "
                  "so a drift already shows as round-to-round noise")
# a round index past this is no round of a Compare or a pair (COMPARE_ROUNDS is 4)
_MAX_ROUND = 4096


def align_rounds(entries, names) -> dict:
    """``{side: [block or None, ...]}``, each side's benchmark blocks aligned by round index, from
    ``(side, round, block)`` entries. An entry whose round is not a whole number (a pair's vouch
    item, which is untimed) or whose side is not one of ``names`` is left out, and both lists are
    padded to the same length."""
    out = {s: [] for s in names}
    for side, k, block in entries:
        if side not in out or not isinstance(k, int) or isinstance(k, bool) \
                or not 0 <= k < _MAX_ROUND:
            continue
        rows = out[side]
        rows.extend([None] * (k + 1 - len(rows)))
        rows[k] = block if isinstance(block, dict) else None
    n = max((len(v) for v in out.values()), default=0)
    for v in out.values():
        v.extend([None] * (n - len(v)))
    return out


def round_blocks(reply: dict, names) -> dict:
    """Each side's round blocks from ``bench_rounds.items``, aligned by round (each keeps its
    ``sm_clock_mhz`` and compact phased summary, ``_ROUND_KEEP``). An older reply without its
    rounds reads each side's own block as its one round."""
    br = reply.get("bench_rounds")
    items = br.get("items") if isinstance(br, dict) else None
    if not isinstance(items, list):
        return {s: [(reply.get(s) or {}).get("benchmark")] for s in names}
    return align_rounds(((it.get("side"), it.get("round"), it.get("benchmark"))
                         for it in items if isinstance(it, dict)), names)


def clock_check(rounds: dict, names, *, rows: bool = True) -> dict:
    """``clocks`` of a pair's or a Compare's timing: with ``rows``, each side's SM clock before and
    after each of its rounds (``[{round, before, after}]`` under the side's name), then
    ``available`` (or ``why``), each side's median (``<side>_mhz``), the median per-round gap and
    the medians' gap in percent (``diff_pct``, ``arm_diff_pct``), ``limit_pct`` and ``flagged``,
    by kbox's clock guard (kerneltools.power.clock_rule). ``rounds``: :func:`align_rounds`'s
    lists."""
    from kerneltools import power as bench_power
    out: dict = {}
    for s in names if rows else ():
        rows = [{"round": k, **{x: c[x] for x in ("before", "after") if x in c}}
                for k, c in ((k, b.get("sm_clock_mhz")) for k, b in enumerate(rounds[s])
                             if isinstance(b, dict))
                if isinstance(c, dict)]
        if rows:
            out[s] = rows
    r = bench_power.clock_rule(rounds[names[0]], rounds[names[1]])
    if not r["available"]:
        out.update(available=False, why=CLOCK_UNAVAILABLE)
        return out
    out.update({"available": True, f"{names[0]}_mhz": round(r["a_mhz"], 1),
                f"{names[1]}_mhz": round(r["b_mhz"], 1),
                "diff_pct": round(100 * r["diff_frac"], 3),
                "arm_diff_pct": round(100 * r["arm_diff_frac"], 3),
                "limit_pct": 100 * r["limit_frac"], "flagged": r["flagged"]})
    return out


def clock_caveat(clocks: dict, names) -> Optional[str]:
    """The clock caveat of a flagged :func:`clock_check`, else None."""
    if not clocks.get("flagged"):
        return None
    return CLOCK_CAVEAT.format(diff=clocks["diff_pct"], a=clocks[f"{names[0]}_mhz"],
                               b=clocks[f"{names[1]}_mhz"], lim=clocks["limit_pct"])


def thermal_check(rounds: dict, names) -> Optional[dict]:
    """``thermal`` of a pair's or a Compare's timing (kerneltools.power.thermal_rule over each
    round's compact phased summary), or None when no round of either side was phased:
    ``available`` (or ``why``), ``flagged``, ``flagged_by``,
    ``rounds`` (each side's rounds with a summary), and four parts, each ``{available: false,
    why}`` or its numbers under the sides' names with ``flagged``: ``start_c`` (pre's starting
    temperature, ``diff_c``, ``limit_c``), ``sm_mhz`` (the measured phase's time-weighted SM
    clock, ``diff_pct``, ``limit_pct``), ``throttle`` (each reason's share of the measured phase
    in percent per side, the ``reason`` furthest apart, ``diff_pts``, ``limit_pts`` and ``over``)
    and ``unsettled`` (the rounds whose pre phase did not settle, ``limit_rounds``)."""
    from kerneltools import power as bench_power
    s0, s1 = names
    r = bench_power.thermal_rule(rounds[s0], rounds[s1])
    if not r["rounds"]["a"] and not r["rounds"]["b"]:
        # no round of either side was phased: unphased rounds carry no temperature, so there is
        # nothing to report (None), and an unphased reply keeps its size
        return None

    def named(why: str) -> str:
        return str(why).replace("side a", f"side {s0}").replace("side b", f"side {s1}")
    if not r["available"]:
        return {"available": False, "flagged": False, "why": named(r["why"])}
    out = {"available": True, "flagged": r["flagged"], "flagged_by": list(r["flagged_by"]),
           "rounds": {s0: r["rounds"]["a"], s1: r["rounds"]["b"]}}
    for part in ("start_c", "sm_mhz", "throttle", "unsettled"):
        p = r[part]
        if not p.get("available"):
            out[part] = {"available": False, "why": named(p.get("why") or "no numbers")}
            continue
        if part == "start_c":
            q = {s0: round(p["a"], 1), s1: round(p["b"], 1), "diff_c": round(p["diff"], 1),
                 "limit_c": p["limit"]}
        elif part == "sm_mhz":
            q = {s0: round(p["a"], 1), s1: round(p["b"], 1),
                 "diff_pct": round(100 * p["diff_frac"], 3), "limit_pct": 100 * p["limit_frac"]}
        elif part == "throttle":
            q = {"reason": p["reason"],
                 "reasons": {k: [round(100 * v[0], 1), round(100 * v[1], 1)]
                             for k, v in p["reasons"].items()},
                 "diff_pts": round(100 * p["diff"], 1), "limit_pts": round(100 * p["limit"], 1),
                 "over": list(p["over"])}
        else:
            q = {s0: list(p["a"]), s1: list(p["b"]), "limit_rounds": p["limit"]}
            if p.get("rounds") is not None:
                # the rounds judged on both sides, which the counts are over
                q["rounds"] = p["rounds"]
        q["flagged"] = p["flagged"]
        out[part] = q
    return out


def thermal_caveat(thermal: dict, names) -> Optional[str]:
    """The words of a flagged :func:`thermal_check`: each check that fired, by how much, and why
    the call stands; else None."""
    if not thermal.get("flagged"):
        return None
    s0, s1 = names
    parts = []
    t = thermal.get("start_c") or {}
    if t.get("flagged"):
        parts.append(f"their starting temperatures differ by {t['diff_c']:g} °C (medians "
                     f"{s0} {t[s0]:g}, {s1} {t[s1]:g} °C), over the {t['limit_c']:g} °C settle "
                     "band")
    t = thermal.get("sm_mhz") or {}
    if t.get("flagged"):
        parts.append(f"their measured-phase SM clocks differ by {t['diff_pct']:.1f} % (medians "
                     f"{s0} {t[s0]:.0f}, {s1} {t[s1]:.0f} MHz), over {t['limit_pct']:g} %")
    t = thermal.get("throttle") or {}
    if t.get("flagged"):
        for r in t.get("over") or ():
            a, b = (t.get("reasons") or {}).get(r, [0.0, 0.0])
            parts.append(f"{r}'s share of the measured phase differs by {abs(a - b):.0f} points "
                         f"({s0} {a:.0f} %, {s1} {b:.0f} %), over {t['limit_pts']:g}")
    t = thermal.get("unsettled") or {}
    if t.get("flagged"):
        both = t.get("rounds")
        if both is not None:
            parts.append(f"settling differed between sides (of the {both} rounds judged on both "
                         f"sides, {len(t[s0])} unsettled on {s0} and {len(t[s1])} on {s1})")
        else:
            n = thermal.get("rounds") or {}
            parts.append(f"settling differed between sides ({s0}: {len(t[s0])} of {n.get(s0)} "
                         f"rounds unsettled, {s1}: {len(t[s1])} of {n.get(s1)})")
    return ("the two sides ran under different conditions: " + "; ".join(parts) + "; "
            + THERMAL_STANDS)


def mismatch_flags(out: dict, rounds: dict, names) -> None:
    """A Compare's flags in ``out`` (its ``timing.compare``): ``clocks`` when the rounds carry SM
    clocks, without the per-round readings, which ``bench_rounds.items`` already holds, and
    ``thermal`` when any round was phased, each with its caveat when it fires. A check with
    nothing to report adds nothing, so an unphased Compare from a server without per-item clocks
    keeps its size."""
    clocks = clock_check(rounds, names, rows=False)
    if clocks.get("available"):
        out["clocks"] = clocks
    thermal = thermal_check(rounds, names)
    if thermal is not None:
        out["thermal"] = thermal
    for key, words in (("clock_caveat", clock_caveat(clocks, names)),
                       ("thermal_caveat", thermal_caveat(thermal or {}, names))):
        if words:
            out[key] = words


def _round_benchmarks(reply: dict, names) -> list:
    """A Compare's or a pair's ``(side, round, benchmark or None, ran)`` for every round item
    (``bench_rounds.items``; a withheld reply's benchmarks are in ``withheld_rounds_raw``), else
    each side's own block as round 0. ``ran`` is false for an item that failed, whose benchmark
    may still have been timed."""
    br = reply.get("bench_rounds")
    items = br.get("items") if isinstance(br, dict) else None
    raw = reply.get("withheld_rounds_raw")
    held = {(r.get("side"), r.get("round")): r.get("benchmark")
            for r in ((raw or {}).get("items") or () if isinstance(raw, dict) else ())
            if isinstance(r, dict)}
    if isinstance(items, list) and items:
        found = [(it.get("side"), it.get("round"),
                  it.get("benchmark") or held.get((it.get("side"), it.get("round"))),
                  it.get("ok") is not False)
                 for it in items if isinstance(it, dict)]
    else:
        found = [(s, 0, (reply.get(s) or {}).get("benchmark"), True) for s in names]
    return [(side, k, b if isinstance(b, dict) else None, ran)
            for side, k, b, ran in found if side in names]


def pool_overlaps(reply: dict, names) -> dict:
    """A Compare's or a pair's ``{side: [{round, pool_overlap}]}`` over every round item that
    ran; only the overlapped."""
    out: dict = {}
    for side, k, b, ran in _round_benchmarks(reply, names):
        if ran and b and b.get("pool_overlap"):
            out.setdefault(side, []).append({"round": k, "pool_overlap": b["pool_overlap"]})
    return out


def pool_checked(reply: dict, names) -> bool:
    """True when KernelBox checked its worker pool around every timed benchmark and nothing
    overlapped: each benchmark, a failed round's too, carries an empty ``pool_overlap`` list.
    An older KernelBox leaves the list out, and then nobody knows."""
    if names is None:
        benches = [reply.get("benchmark")]
    else:
        # a failed round with no benchmark was never timed; one with a benchmark was
        benches = [b for _side, _k, b, ran in _round_benchmarks(reply, names) if ran or b]
    return bool(benches) and all(isinstance(b, dict) and b.get("pool_overlap") == []
                                 for b in benches)


#: what timing.pool_overlap means for the agent reading it
POOL_OVERLAP_NOTE = ("a worker of KernelBox's pool started or exited during the timed samples; "
                     "another CUDA context's work time-slices with the kernel, so a slow sample "
                     "may be that rather than the kernel: run it again")


def defines_caveat(reply: dict) -> Optional[str]:
    """Why a compare's call is between two programs: its reference was built with other
    defines than this build (``built_defines``, both read from frozen build records), or None.
    A layers 2-4 base timed against a one-layer candidate would otherwise read
    as a win."""
    bd = reply.get("built_defines")
    if not isinstance(bd, dict) or not all(isinstance(bd.get(k), list) for k in ("ref", "build")):
        return None

    ref, build = {str(t) for t in bd["ref"]}, {str(t) for t in bd["build"]}

    def words(d):
        # the tokens one side has and the other lacks, so a long shared set never hides them
        d = sorted(d)
        return (" ".join(d[:6]) + (f" and {len(d) - 6} more" if len(d) > 6 else "")) or "none"
    return (f"built with different defines (only the reference: {words(ref - build)}; only this "
            f"build: {words(build - ref)}), so the call times two programs, not one edit")


def timing_block(reply: dict, before: Optional[list], sides=None) -> Optional[dict]:
    """``reply.timing`` for a benchmarked run, or None. ``before``: the ledger's
    rows before this run (None: no ledger). ``sides``: as :func:`sides_of`;
    a two-sided reply is judged side 1 against side 0 under ``compare``."""
    names = sides_of(reply, sides)
    compare = names is not None
    b = ((reply.get(names[1]) or {}).get("benchmark") if compare
         else reply.get("benchmark"))
    if not isinstance(b, dict):
        return None
    g = gpu_of(reply)
    out = {"time": TIME_BASIS, "median_us": _num(b.get("median_us")),
           "cv": _num(b.get("cv")), "iters": b.get("iters"), "gpu": g, "l2": l2_of(b)}
    withheld_why = timing_withheld_why(reply, names)
    if withheld_why:
        out["timing_withheld"] = withheld_why
    if isinstance(reply.get("split_unproven"), dict):
        # these times are of the unproven line-split rewrite, not of nvcc's compile
        out["split_unproven"] = reply["split_unproven"]
    overlap = pool_overlaps(reply, names) if compare else (
        {"run": b["pool_overlap"]} if b.get("pool_overlap") else {})
    if overlap:
        # a worker of KernelBox's pool started or exited inside the timed window: another CUDA
        # context's work time-slices with the kernel, so a slow sample may be that
        out["pool_overlap"] = overlap if compare else overlap["run"]
        out["pool_note"] = POOL_OVERLAP_NOTE
    elif pool_checked(reply, names):
        # checked and clean, said as false: agents paged through many replies for a
        # pool_overlap that an absent key could not tell from "not checked"
        out["pool_overlap"] = False
    if b.get("launches_per_sample") is not None:
            # one launch of this many chained in a sample
        out["launches_per_sample"] = b["launches_per_sample"]
    # KernelBox's own words on the L2 a single run's timed launches met: benchmark.l2_note
    # when the time is not a DRAM figure, and benchmark.l2_between_launches when launches 2..N of a
    # sample started from the L2 the launch before left. A compare's sides keep theirs in their own
    # benchmarks only.
    for key in ("l2_note", "l2_between_launches"):
        if not compare and isinstance(b.get(key), str) and b[key]:
            out[key] = b[key]
    # phase-dithered (sub-tick), or why this time sits on the timer tick
    state = dither_state([b])
    out["dithered"] = state is True
    if isinstance(state, str):
        out["on_the_tick"] = on_the_tick_words(state)
    ph = phased_subject(b)
    if ph != "off":
        out["phased"] = ph
    pw = power_block(reply, names)
    if pw is not None:
        out["power"] = pw
    if not compare:
        # every launch's time, when the plan's bench.launch_times asked for them
        from ..launch_times import block as _launch_times
        lt = _launch_times(b)
        if lt and b.get("dithered") is True:
            lt["dithered"] = True
        if lt is not None:
            out["launch_times"] = lt
    from .run_outcome import outcome as _outcome
    state = (_outcome(reply) or {}).get("state")
    if state is not None and state not in COUNTED_STATES:
            # a wrong or unjudged result's time is no win
        out["discounted"] = f"outputs {state}: this time is no win and no baseline"
    if compare:
        b0 = (reply.get(names[0]) or {}).get("benchmark")
        if isinstance(b0, dict):
            try:
                out["compare"] = same_dispatch(b0, b, (reply.get("execution") or {}).get("gpu"),
                                               rounds=rounds_of(reply, names))
                br = reply.get("bench_rounds")
                if isinstance(br, dict):
                    out["compare"]["sides"] = _sides_of(reply, br, names)
                    if "same_gpu" in br:
                        # two chips withhold every time (timing_withheld_why); no chip named
                        # makes no call, as the sweep and ktime refuse it
                        out["compare"]["same_gpu"] = br["same_gpu"]
                        if br["same_gpu"] is None:
                            out["compare"].update(call="INCONCLUSIVE", why=GPU_UNPROVEN)
                    bad = _withheld_rounds(br)
                    fails = _rounds_failed(br)
                    if fails:
                        # failed rounds apart from the balancing exclusions
                        out["compare"]["rounds_failed"] = fails
                        failed_rounds = {f["round"] for f in fails}
                        dropped = [k for k in out["compare"].get("rounds_dropped") or ()
                                   if k not in failed_rounds]
                        if dropped:
                            out["compare"]["rounds_dropped"] = dropped
                        else:
                            out["compare"].pop("rounds_dropped", None)
                    if bad:
                        out["compare"].update(withheld_rounds=bad)
                if withheld_why:
                    out["compare"].update(call="INCONCLUSIVE", why=withheld_why)
                elif out.get("discounted"):
                    # a wrong or unjudged result gets no speed call
                    out["compare"].update(
                        call="INCONCLUSIVE",
                        why=f"the run's outputs are {state}, so no timing call")
            except Exception as e:          # the previous-run verdict still stands
                out["compare"] = {"call": "INCONCLUSIVE", "rule": SAME_RULE,
                                  "time": TIME_BASIS,
                                  "why": f"the paired verdict failed: {e!r}"[:200]}
            if out["compare"].get("call") != "PARITY":
                # the tail charge explains only the PARITY it made; a hold that replaced
                # that call (an unproven GPU, a withheld time, wrong outputs) takes it too
                out["compare"].pop("tail_charge_us", None)
            if out["compare"].get("call") not in ("FASTER", "SLOWER", "PARITY"):
                # the own-launches note explains the call it made; a hold takes it too
                out["compare"].pop("own_launches", None)
            if out.get("discounted"):
                out["compare"]["discounted"] = out["discounted"]
            # the sides' clocks and thermal conditions over the rounds (design section 9):
            # caveats beside the call, never a block
            mismatch_flags(out["compare"], round_blocks(reply, names), names)
            dc = defines_caveat(reply)
            if dc:
                # a caveat beside the call, never a block: a define can be the edit itself
                out["compare"]["defines_caveat"] = dc
            # side 0 at its own launch: the call stands and says so
            rl = reply.get("ref_launch")
            if isinstance(rl, dict):
                lk = launch_key(reply, b)
                diff = launch_differs({k: lk.get(k) for k in rl}, rl)
                if diff:
                    out["compare"].update(
                        launch_differs=diff,
                        caveat=SHAPE_CAVEAT.format(keys=", ".join(diff)))
    subj, key = subject_of(reply, b), launch_key(reply, b)
    slot = 1 if compare else 0
    mine = [row for row in (before or []) if isinstance(row, dict)
            and row.get("side") != "ref" and not row.get("measured_from")
            and row_subject(row) == subj
            and row.get("slot") == slot and row_counts(row)]
    # the previous run on this GPU, with this launch when one exists; else the
    # newest other launch, flagged with no call
    here = [row for row in mine if gpu_diff(row, g) == ""]
    same = [row for row in here if not launch_differs(row.get("launch"), key)]
    prev = (same or here or [None])[-1]
    if prev is not None:
        out["prev"] = across_runs(prev, dict(b, outcome=state), g, key)
        if out.get("discounted"):
            out["prev"].update(discounted=out["discounted"], call="INCONCLUSIVE",
                               why=f"the run's outputs are {state}, so no timing call")
        if withheld_why:
            out["prev"].update(call="INCONCLUSIVE", why=withheld_why)
    elif before is not None:
        out["prev"] = None
        out["prev_why"] = ("no earlier correct run of this kernel, mode and L2 "
                           "policy" + (" with these phased settings" if ph != "off" else "")
                           + " on this GPU in the ledger"
                           + (f" ({len(mine)} on other GPUs)" if mine else ""))
    return out
