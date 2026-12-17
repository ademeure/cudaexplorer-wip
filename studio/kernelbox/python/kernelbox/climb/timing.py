"""Gate 7 of kbox climb: interleaved, phase-dithered timing and its physical bounds."""
from __future__ import annotations

import copy
import math
import time
from types import SimpleNamespace

from rsi_core import digest as _dg

from kernelbox import phase_dither as pd
from kernelbox import remote_run as rr
from rsi_core.l2_policy import l2_prep_mismatch, l2_prep_of
from kernelbox.climb import build as bd
from kernelbox.climb import score
from kernelbox.climb import variants as va
from kernelbox.climb.common import (MAX_ITEMS, Cand, ClimbError, GateFail, _dithered, _loose,
                                    _refilled, _summ)
from kernelbox.climb.task import launch_of

# A time beyond the speed of light by this factor is refused: flops always, bytes only when the
# shape moves at least SOL_BW_MIN_L2 x the L2.
SOL_LIMIT = 1.10
SOL_BW_MIN_L2 = 2
# The refill probe allows PROBE_RATIO x the timed mean + dirty-line write-back + PROBE_SLACK_US.
PROBE_RATIO = 1.10
PROBE_SLACK_US = 1.0
# A chained sample spans at least this long, growing until the timer step per launch is half
# the smallest gain asked for.
CHAIN_WINDOW_US = 200.0
# Completion tick of a GPU the catalog does not know (the RTX PRO 6000's).
DEFAULT_TICK_US = 2.05
DITHER_TOPUPS = 1
# Without benchmark.samples a dithered item is cleaned from its summary, which survives one far
# outlier; short rounds keep context-slice outliers to one per item.
DITHER_SUMMARY_BENCHTIME = 0.05
# A missing capability is named in the record's unverified lines, never skipped.
SERVER_CHECKS = (
    ("run_cubin_bench_verify", "the server does not check the timed launches "
     "(a launch after them, from the start state); the refill probe and the "
     "device-global refusal stand in, and remote_run.promote_verdict does not run"),
    ("run_cubin_bench_launches", "one launch per event pair: a short kernel's "
     "times sit on the ~2 us timer step"),
    ("run_cubin_bench_clock", "no SM clock sample per timed item: no clock guard"),
)


class Timing:
    """Climber's timing gate; the boundary and item builders live on Climber."""

    def time(self, task, arms: list, secret: str, rounds: int, inputs: dict,
             probe: Cand | None = None, ref_us: dict | None = None) -> dict:
        """:meth:`_time_once`, then up to DITHER_TOPUPS more passes for rounds the dither
        dropped; too few clean rounds fall back to item medians, the phase guard saying why."""
        split = self._dither_split(task)
        rounds, bt = rounds * split, (float(task.timing["benchtime"]) / split
                                      if split > 1 else None)
        stats = self._time_once(task, arms, secret, rounds, inputs, probe=probe,
                                ref_us=ref_us, benchtime=bt)
        note = self.timing_note
        if split > 1:
            note["short_rounds"] = {"rounds": rounds, "benchtime_s": bt}
        medians = {n: dict(v) for n, v in self._median_rows.items()}
        strict = {n: dict(v) for n, v in self._strict_rows.items()}
        raw = {n: dict(v) for n, v in self._raw_rows.items()}
        lab0 = arms[0][0]
        need = pd.need_rounds(rounds)
        for _ in range(DITHER_TOPUPS):
            short = {n: max(rounds - len(v[lab0]),
                            need - len((strict.get(n) or {}).get(lab0) or []))
                     for n, v in stats.items() if "dither" in note["shapes"][n]}
            short = {n: k for n, k in short.items() if k > 0}
            if not short:
                break
            more = self._time_once(task, arms, secret, max(short.values()), inputs,
                                   ref_us=ref_us, benchtime=bt)
            again = self.timing_note
            if l2_prep_mismatch(note.get("l2_prep"), again.get("l2_prep")) or \
                    (note.get("l2_prep") is None) != (again.get("l2_prep") is None):
                # A deploy between the passes: the top-up rounds do not pair.
                raise ClimbError(
                    f"this timing's top-up rounds came from L2 prep {again.get('l2_prep')}, "
                    f"its first pass from {note.get('l2_prep')} (their times do "
                    "not compare); run the command again")
            for n in short:
                for label, _c in arms:
                    stats[n][label] = (stats[n][label] + more[n][label])[:rounds]
                    for acc, new_rows, cap in ((medians, self._median_rows, rounds),
                                               (strict, self._strict_rows, rounds),
                                               (raw, self._raw_rows, None)):
                        if n in acc:
                            got = (acc[n].get(label) or []) + \
                                ((new_rows.get(n) or {}).get(label) or [])
                            acc[n][label] = got[:cap] if cap else got
                sn, sa = note["shapes"][n], again["shapes"][n]
                sn["dropped_rounds"] = sn.get("dropped_rounds", 0) + sa.get("dropped_rounds", 0)
                if sa.get("launch"):
                    sn["launch"] = _pool_gaps(sn.get("launch") or {}, sa["launch"])
                if (sa.get("dither") or {}).get("ok") is False:
                    sn["dither"] = sa["dither"]
                if sa.get("checked") is False:
                    sn["checked"] = False
                sn["unchecked"] = (sn.get("unchecked") or []) + [
                    u for u in sa.get("unchecked") or [] if u not in (sn.get("unchecked") or [])]
            if (again.get("contention") or {}).get("flagged"):
                note["contention"] = again["contention"]
            note["unverified"] = list(dict.fromkeys(note["unverified"] + again["unverified"]))
        self.timing_note = note
        for n, v in stats.items():
            sn = note["shapes"][n]
            if "dither" not in sn:
                continue
            # The rows a promotion takes: rounds no summary had to clean, else medians.
            sn["raw_rows"] = raw.get(n) or {}
            if strict.get(n) and len(strict[n].get(lab0) or []) >= pd.need_rounds(rounds):
                sn["promote_rows"] = (strict[n], sn["dither"])
            elif medians.get(n) and medians[n].get(lab0):
                sn["promote_rows"] = (medians[n], {
                    "ok": False, "fallback": "medians", "min_sd_ticks": None,
                    "why": f"only {len(strict.get(n, {}).get(lab0) or [])} of {rounds} "
                           "rounds came back without a far outlier in an item "
                           "(another context's time slices on the GPU): judged on "
                           "medians, with the timer step"})
            if len(v[lab0]) >= pd.need_rounds(rounds):
                continue
            if not medians.get(n) or not medians[n].get(lab0):
                raise ClimbError(f"shape {n}: the phase-dithered timing brought back no "
                                 "reference to judge by: retry, or set [timing] dither = false")
            kept = len(v[lab0])
            for label, _c in arms:
                v[label] = medians[n][label]
            sn["dither"] = {"ok": False, "fallback": "medians", "min_sd_ticks": None,
                            "why": f"only {kept} of {rounds} rounds came back without more "
                                   "than one far outlier in an item (another context's time "
                                   "slices on the GPU): judged on medians, with the timer step"}
        return stats

    def _time_once(self, task, arms: list, secret: str, rounds: int, inputs: dict,
                   probe: Cand | None = None, ref_us: dict | None = None,
                   benchtime: float | None = None) -> dict:
        """Interleaved rounds of ``arms`` on every shape, outputs NaN-poisoned: ``{shape:
        {label: [bench per round]}}``. GateFail when a timed launch fails, writes other bytes
        than its checked launch, or writes an input. ``probe`` adds [refill, candidate] and
        [refill] per shape (:meth:`_probe_problem`)."""
        bench = {"benchtime": float(benchtime or task.timing["benchtime"]),
                 "warmup": int(task.timing["warmup"])}
        if task.timing.get("l2_start"):
            bench["l2_start"] = task.timing["l2_start"]
        elif task.timing["l2_mode"]:
            bench["l2_mode"] = task.timing["l2_mode"]
        caps = self._caps()
        if not self.power and caps.get(rr.POWER_CAPABILITY) is True:
            bench["power"] = False          # --no-power (a server without it samples none)
        power_rows: dict = {}
        # Chain launches where the server can and the L2 start survives a chain, sized from the
        # incumbent's time so every arm of a shape chains the same number.
        chain = caps.get("run_cubin_bench_launches") is True and rr.l2_start_of(
            _l2_ns(task)) in rr.CHAIN_KEEPS_L2
        per_shape = {}
        for shape in task.shapes:
            b = dict(bench)
            if chain:
                # A sample queues launches x plan steps worker RUNs, at most 1024.
                us = (ref_us or {}).get(shape.name)
                cap = max(1, 1024 // (1 + len(_refilled(shape))))
                b["launches"] = (max(1, min(cap, math.ceil(self._chain_window_us(task) / us)))
                                 if us else rr.DEFAULT_LAUNCHES)
            per_shape[shape.name] = b
        items, metas, keys = [], [], []
        self._median_rows, self._strict_rows, self._raw_rows = {}, {}, {}
        dith = {n for n, b in per_shape.items() if rr.dithers(b)}
        dcubin = self._dither_cubin(task) if dith else None
        if dcubin is None:
            dith = set()
        if caps.get("run_cubin_bench_samples") is True:
            # With samples the estimator fences every far one.
            for n in dith:
                per_shape[n]["samples"] = True
        per_round = len(task.shapes) * len(arms) + (1 if dith else 0)
        if per_round > MAX_ITEMS:
            raise ClimbError(f"{len(task.shapes)} shapes x {len(arms)} arms is {per_round} "
                             f"launches a round; one call takes {MAX_ITEMS}")
        ref_item = None
        # Null twins: per launch config, the launch with no work; twin less
        # reference is what a launch adds.
        self._twins = {"items": {}, "of": {}, "configs": {}, "error": None}
        tw = self._twins
        for rnd in range(rounds):
            order = arms if rnd % 2 == 0 else arms[::-1]
            for shape in task.shapes:
                plan = va.plan_variant(shape, 0, task.check, secret, poison=va.POISON_1)
                for label, cand in order:
                    ln = launch_of(shape, cand.launch, task.num_sms)
                    it, meta = self._item(task, shape, cand, plan, ln,
                                          bench=per_shape[shape.name])
                    if shape.name in dith:
                        if ref_item is None:
                            ref_item = pd.reference_item(it, cubin=dcubin)
                        if rnd == 0:
                            tw["configs"][(shape.name, label)] = pd.launch_configs(it)
                            if tw["error"] is None:
                                self._add_twin(task, shape.name, label, it, dcubin)
                        it = pd.dither_item(it, cubin=dcubin)
                    items.append(it), metas.append(meta), keys.append((shape, rnd, label, cand))
            if rnd == 0 and dith and per_round + len(tw["items"]) > MAX_ITEMS:
                tw.update(items={}, of={}, error="no room in a %d-item call for the null "
                          "twins beside %d launches a round" % (MAX_ITEMS, per_round))
            if dith:
                items.append(copy.deepcopy(ref_item)), metas.append(None)
                keys.append((None, rnd, "R", None))
                for key, twin in tw["items"].items():
                    items.append(copy.deepcopy(twin)), metas.append(None)
                    keys.append((None, rnd, "T", key))
        per_round += len(tw["items"])
        if probe is not None:
            for shape in task.shapes:
                if not _refilled(shape):
                    continue
                plan = va.plan_variant(shape, 0, task.check, secret, poison=va.POISON_1)
                ln = launch_of(shape, probe.launch, task.num_sms)
                for label, kernel in (("P+C", True), ("P", False)):
                    bench = per_shape[shape.name]
                    if not kernel and caps.get("run_cubin_bench_verify") is True:
                        # The refill runs no candidate code and rewrites the
                        # start bytes: nothing to check.
                        bench = dict(bench, verify=False)
                    it, meta = self._item(task, shape, probe, plan, ln,
                                          bench=bench, refill=True, kernel=kernel)
                    if shape.name in dith:
                        it = pd.dither_item(it, cubin=dcubin)
                    items.append(it), metas.append(meta), keys.append((shape, 0, label, probe))
        self.echo(f"kbox climb: timing {'/'.join(l for l, _c in arms)} x {rounds} rounds on "
                  f"{len(task.shapes)} shapes ({len(items)} launches)")
        snap = getattr(self.remote(), "queue_snapshot", None)
        q_before = snap() if snap else None
        t_call = time.monotonic()
        results = self._batch("time", items, group=per_round)
        t_end = time.monotonic()
        q_after = snap() if snap else None
        note = {"unverified": [f"server lacks {cap}: {what}" for cap, what in SERVER_CHECKS
                               if caps.get(cap) is not True],
                "contention": _contention(q_before, q_after, self.last_envs,
                                          call_s=t_end - t_call,
                                          since_end_s=time.monotonic() - t_end),
                "verify": caps.get("run_cubin_bench_verify") is True,
                "clock": caps.get("run_cubin_bench_clock") is True,
                "shapes": {s.name: {"launches": per_shape[s.name].get("launches"),
                                    "quantum_ms": None, "unchecked": [],
                                    "checked": caps.get("run_cubin_bench_verify") is True}
                           for s in task.shapes}}
        if not note["contention"].get("available"):
            note["unverified"].append("the contention guard had no reading: "
                                      + str(note["contention"].get("why") or "no gpu_queue"))
        if not dith and any(rr.dithers(b) for b in per_shape.values()) \
                and task.timing.get("dither", True) and self._dither_problem:
            note["unverified"].append("the phase dither could not be built ("
                                      + self._dither_problem + "): one launch per event "
                                      "pair reads the ~2 us completion tick")
        self.timing_note = note
        stats = {s.name: {label: [None] * rounds for label, _c in arms} for s in task.shapes}
        refs = []
        twin_res = {key: [] for key in tw["items"]}
        for (shape, rnd, label, cand), it, meta, r in zip(keys, items, metas, results):
            if label == "R":
                refs.append(r.get("benchmark") if rr.ran(r) else None)
                continue
            if label == "T":
                twin_res[cand].append(r.get("benchmark") if rr.ran(r) else None)
                continue
            if rr.ran(r):
                # The server's check launch after the timed ones: a failure withholds the timing.
                chk = rr.timed_launch_check(r)
                if chk["ok"] is False:
                    raise GateFail("timing", f"#{cand.id} on shape {shape.name}: "
                                   f"{chk['why']}")
                sn = note["shapes"][shape.name]
                if not chk["checked"] and caps.get("run_cubin_bench_verify") is True \
                        and label != "P":
                    # An unchecked launch blocks the promotion, never a silent pass.
                    sn["checked"] = False
                    if len(sn["unchecked"]) < 2:
                        sn["unchecked"].append(f"{label} round {rnd}: {chk['why']}")
                if label in ("C", "B") and sn["quantum_ms"] is None:
                    sn["quantum_ms"] = rr.timer_step_ms(r)
            if label in ("P+C", "P"):
                if not rr.ran(r):
                    raise GateFail("timing", f"#{cand.id}'s refill probe failed on shape "
                                   f"{shape.name}: {rr.item_error(r, it, r.get('_env') or {})}")
                try:
                    rr.check_echoes(r, it, meta)
                except rr.RemoteRunError as e:
                    raise ClimbError(f"[{e.stage}] {e}") from None
                seeds = r["seeds"]
                for j, m in enumerate(meta):
                    k = m.get("start_of")
                    if k is not None and _dg.echo_digest(seeds[j]) != _dg.echo_digest(seeds[k]):
                        raise ClimbError(f"the refill probe on shape {shape.name}: the worker "
                                         f"seeded {m['name']} with other bytes than the inout "
                                         "it restores, so the probe would time other inputs")
                stats[shape.name][label] = [r["benchmark"]]
                continue
            if not rr.ran(r):
                raise GateFail("timing", f"#{cand.id} failed in timed round {rnd} on shape "
                               f"{shape.name}: {rr.item_error(r, it, r.get('_env') or {})}")
            self._read(r, it, meta, cand, task)
            bidx = shape.buf_index()
            want = cand.out0.get(shape.name) or {}
            for o in task.check.outputs:
                got = r["outputs"][bidx[o]]["sha256"]
                if want.get(str(o)) and got != want[str(o)] and not _loose(task, shape, o):
                    raise GateFail("timing", f"#{cand.id}'s timed launch on shape {shape.name} "
                                   f"wrote other {shape.args[o].name} bytes than its checked "
                                   "launch of the same inputs")
            for a, sha in (inputs.get(shape.name) or {}).items():
                if r["outputs"][bidx[a]]["sha256"] != sha:
                    raise GateFail("timing", f"#{cand.id}'s timed launch on shape {shape.name} "
                                   f"wrote into input {shape.args[a].name}")
            stats[shape.name][label][rnd] = r["benchmark"]
            power_rows.setdefault(shape.name, {}).setdefault(label, []).append(
                r["benchmark"].get("power"))
        note["power"] = {n: {lab: rr.pool_power(v) for lab, v in d.items()}
                         for n, d in power_rows.items()}
        # One server, one L2 prep.
        preps = sorted({l2_prep_of(b) for arms_ in stats.values() for runs in arms_.values()
                        for b in runs if b} - {None}, key=str)
        if len(preps) > 1:
            raise ClimbError(f"this timing call's rounds came from L2 preps {preps} "
                             "(their times do not compare); run the command again")
        note["l2_prep"] = preps[0] if preps else None
        unknown = [n for n, sn in note["shapes"].items() if sn["quantum_ms"] is None]
        if unknown:
            note["unverified"].append(
                "the timer step of this GPU is not in the GPU catalog (shapes "
                f"{', '.join(unknown)}): the verdicts cannot allow for it")
        for name in dith:
            self._undither(name, stats, refs, note, [label for label, _c in arms],
                           twins={lab: twin_res.get(tw["of"].get((name, lab))) or []
                                  for lab, _c in arms if (name, lab) in tw["of"]})
            if tw["error"]:
                note["shapes"][name]["launch_error"] = tw["error"]
            # The verdict's arms; the baseline arm is display only.
            cfg = pd.config_note({{"I": "incumbent", "C": "candidate"}[lab]:
                                  tw["configs"][(name, lab)] for lab, _c in arms
                                  if lab in ("I", "C") and (name, lab) in tw["configs"]})
            if cfg:
                note["shapes"][name]["launch_note"] = cfg
        return stats

    def _add_twin(self, task, shape_name: str, label: str, item: dict, dcubin) -> None:
        """Record ``item``'s null twin per launch config; one that cannot be built leaves every
        shape without, said in the note."""
        tw = self._twins
        try:
            key = pd.twin_key(item)
            tw["of"][(shape_name, label)] = key
            if key not in tw["items"]:
                cache = getattr(self, "_twin_cubins", None)
                if cache is None:
                    cache = self._twin_cubins = {}
                for c in pd.launch_configs(item):
                    tk = pd.twin_blob_key(c)
                    if tk not in cache:
                        cache[tk] = self.tc.null_twin_cubin(task.arch, tk)
                tw["items"][key] = pd.null_twin_item(item, cubin=dcubin, twins=cache)
        except (pd.DitherError, bd.BuildError) as e:
            tw.update(items={}, of={}, error=f"the null twin could not be built: {e}")

    def _dither_split(self, task) -> int:
        """Short rounds per dithered round on a server without samples;
        1 when nothing is dithered."""
        caps = self._caps()
        if not task.timing.get("dither", True) or caps.get("run_cubin_bench_samples") is True:
            return 1
        chain = caps.get("run_cubin_bench_launches") is True and rr.l2_start_of(
            _l2_ns(task)) in rr.CHAIN_KEEPS_L2
        if chain or self._dither_cubin(task) is None:
            return 1
        return max(1, math.ceil(float(task.timing["benchtime"]) / DITHER_SUMMARY_BENCHTIME
                                - 1e-9))

    def _dither_cubin(self, task):
        if not task.timing.get("dither", True):
            return None
        try:
            return self.tc.dither_cubin(task.arch)
        except pd.DitherError as e:
            self._dither_problem = str(e)
            return None

    def _undither(self, name: str, stats: dict, refs: list, note: dict, labels: list,
                  twins: dict | None = None) -> None:
        """A dithered shape's raw per-round stats -> the kernel's time per launch, in place;
        guard, dropped rounds and gaps go in ``note["shapes"][name]``."""
        sn = note["shapes"][name]
        q = sn.get("quantum_ms")
        # The incumbent and the candidate decide which rounds are clean; the baseline rides along.
        st = pd.dithered_rounds({lab: stats[name][lab] for lab in labels}, refs, tick_ms=q,
                                judge=[lab for lab in labels if lab in ("I", "C")] or None,
                                twins=twins or None)
        missing = [lab for lab in (twins or {}) if lab in ("I", "C", "B")
                   and lab not in (st.get("kernel_only") or {})]
        if missing and st.get("arms") and _dithered({"dither": st.get("guard")}):
            sn["launch_error"] = ("the null twin's timing was not clean (far outliers, "
                                  "or its samples did not spread)")
        if st.get("kernel_only"):
            # The gap only: the kernel alone is the final rows' mean less it.
            sn["launch"] = {lab: {k: ko[k] for k in ("gap_us", "gap_se_us")}
                            for lab, ko in st["kernel_only"].items()}
        empty = {lab: [] for lab in labels}
        self._median_rows[name] = st["median_arms"] or dict(empty)
        self._strict_rows[name] = st.get("strict_arms") or dict(empty)
        self._raw_rows[name] = st.get("raw_arms") or dict(empty)
        if st["arms"] is None:
            st["arms"] = {lab: [] for lab in labels}
            st["reference_ms"] = st["reference_se_ms"] = 0.0
            st["guard"] = {"ok": False, "why": st.get("why"), "min_sd_ticks": None}
        for lab in labels:
            stats[name][lab] = st["arms"][lab]
        probe = {lab: stats[name][lab][0] for lab in ("P+C", "P") if lab in stats[name]}
        est = {lab: pd.round_estimate(raw, tick_ms=q) for lab, raw in probe.items()}
        clean = st["reference_ms"] and all(e["clean"] for e in est.values())
        med = pd.dithered_rounds({lab: [raw] for lab, raw in probe.items()}, refs,
                                 tick_ms=q)["median_arms"] if probe and not clean else None
        for lab, raw in probe.items():
            if clean:
                stats[name][lab] = [pd.less_reference(raw, est[lab], st["reference_ms"],
                                                      st["reference_se_ms"])]
            else:
                row = dict(med[lab][0]) if med else dict(raw)
                # Medians sit on the tick; the dither's sizing tick stands in for an unknown board.
                row["probe_slack_us"] = 2.0 * (q or pd.DEFAULT_TICK_US / 1e3) * 1e3
                stats[name][lab] = [row]
        sn["dither"] = st["guard"]
        sn["dropped_rounds"] = len(st["dropped_rounds"])
        sn["reference_us"] = st["reference_ms"] * 1e3

    def _chain_window_us(self, task) -> float:
        """``2 tick / (1 - 1 / (1 + min_gain))``, clamped to [CHAIN_WINDOW_US, 5 ms]."""
        tick = rr.event_quantum_us(rr.gpu_facts(self.gpu)) or DEFAULT_TICK_US
        g = float(task.timing["min_gain"])
        need = 2.0 * tick / (1.0 - 1.0 / (1.0 + g)) if g > 0 else 5000.0
        return min(5000.0, max(CHAIN_WINDOW_US, need))

    @staticmethod
    def _probe_problem(task, stats: dict, note: dict | None = None,
                       board: str | None = None) -> tuple:
        """``(problem, skipped)``: why the timed launches look like less work than refilled
        ones (or None), and a line for each shape the probe could not judge.
        ``fresh`` (refill + candidate, less refill) times an output not holding the
        answer; on an RTX PRO 6000 a right kernel stays under its timed mean C in L2 and within 7%
        at 805 MB, hence ``fresh <= 1.1 C + evicted / copy bandwidth + 1 us`` (skip.cu:
        14.6 us fresh against 3.6 us timed). The L2 size and copy bandwidth are those of
        ``board``, the board that ran (score.roof)."""
        row = score.roof(board) or {}
        l2, bw = row.get("l2_bytes"), row.get("bw", {}).get("copy")
        skipped = []
        for s in task.shapes:
            st = stats[s.name]
            if "P+C" not in st or "C" not in st:
                continue
            timed = _summ(st["C"])["mean_us"]
            fresh = (st["P+C"][0]["mean_ms"] - st["P"][0]["mean_ms"]) * 1e3
            dirty = sum(a.nbytes for a in _refilled(s))
            foot = sum(a.nbytes for a in s.args if a.kind == "buffer") \
                + sum(a.nbytes for a in _refilled(s) if a.role == "inout")
            # Without the board's L2 size every refilled byte may be written back, and without
            # its copy bandwidth that write-back may take any time, so such a shape is not
            # judged: a probe on a board it does not know never refuses a right kernel.
            evicted = dirty if l2 is None else min(dirty, l2, max(0, foot - l2))
            if evicted and not bw:
                skipped.append(f"the refill probe did not judge {s.name}: no copy bandwidth "
                               f"for {board or 'an unnamed board'}")
                continue
            slack = evicted / (bw * 1e3) if evicted else 0.0   # bytes / (GB/s) -> us
            slack += max(st["P+C"][0].get("probe_slack_us", 0.0),
                         st["P"][0].get("probe_slack_us", 0.0))
            sn = ((note or {}).get("shapes") or {}).get(s.name) or {}
            if "dither" in sn and (sn["dither"] or {}).get("ok") is not True:
                # Rows on the tick (medians, or an unspread dither): C may read a tick low.
                q_us = (sn.get("quantum_ms") or pd.DEFAULT_TICK_US / 1e3) * 1e3
                slack += 2.0 * q_us
            limit = PROBE_RATIO * timed + slack + PROBE_SLACK_US
            if fresh > limit:
                inout = [a.name for a in _refilled(s) if a.role == "inout"]
                return (f"shape {s.name}: the timed launches take {timed:.2f} us, but "
                        f"{fresh:.2f} us when the output is refilled before every launch "
                        f"(the bound is {limit:.2f} us): the timed launches do less work "
                        "than the checked one (a kernel that skips work once its output "
                        "holds the answer)" + (
                            f"; every probe launch started from the start bytes of inout "
                            f"{', '.join(inout)}" if inout else "")), skipped
        return None, skipped

    @staticmethod
    def _timed_inputs(task, state: dict) -> dict:
        """``{shape: {arg: sha256}}`` of each pure input as seeded: timed launches keep them."""
        out = {}
        for s in task.shapes:
            rec = (state.get("inputs") or {}).get(f"{s.name}|0") or {}
            out[s.name] = {int(k): v["post"] for k, v in (rec.get("args") or {}).items()
                           if s.args[int(k)].role == "input"}
        return out

    @staticmethod
    def _beyond_light(task, times_us: dict, board: str | None = None,
                      clock_mhz: float = 0.0) -> tuple:
        """``(problem, note)``: why a time per launch (``times_us`` by shape) is physically
        impossible for the declared work (or None), and what the gate could not judge on
        ``board`` (or None). It prices against the board's own row (score.roof), never the task's
        ``peak_*``, which only label the percents: a number written for one board would refuse a
        right kernel on a faster one. The DRAM bound takes the board's highest bandwidth and
        allows an L2 of dirty output written back afterwards and, with a kept L2 start, an L2
        of inputs already resident; the flop bound takes the task's ``peak_flops`` when the row
        has that name, else the row's highest flop peak, at ``clock_mhz`` (score.roof)."""
        row = score.roof(board, clock_mhz) or {}
        dram = max(row.get("bw", {}).values(), default=None)
        flops = row.get("flops", {})
        pf = task.sol.get("peak_flops", score.DEFAULTS["peak_flops"])
        f_peak = flops.get(pf) if isinstance(pf, str) else None
        f_peak = f_peak or max(flops.values(), default=None)
        l2 = row.get("l2_bytes")
        keep = (l2 or 0) * (2 if rr.l2_start_of(_l2_ns(task)) in rr.CHAIN_KEEPS_L2 else 1)
        off = {}
        for name, us in times_us.items():
            sol = task.shape(name).sol
            if "flops" in sol and not f_peak:
                off["flops"] = "flop peak"
            elif "flops" in sol and us > 0:
                pct = 100 * float(sol["flops"]) / (us * 1e-6) / 1e12 / f_peak
                if pct > 100 * SOL_LIMIT:
                    return (f"shape {name} runs at {pct:.0f}% of {board}'s flop peak "
                            f"({f_peak:.4g} TFLOP/s): the kernel cannot be doing the "
                            "declared work, or [sol] flops overstates it"), None
            if "bytes" in sol and not (dram and l2):
                off["bandwidth"] = "DRAM peak or L2 size" if not (dram or l2) \
                    else "L2 size" if dram else "DRAM peak"
            elif "bytes" in sol and us > 0:
                b = float(sol["bytes"])
                pct = 100 * b / (us * 1e-6) / 1e9 / dram
                floor = b - keep                      # bytes that must cross DRAM
                if pct > 100 * SOL_LIMIT and b >= SOL_BW_MIN_L2 * keep and floor > 0 \
                        and pct * floor / b > 100 * SOL_LIMIT:
                    return (f"shape {name} moves its {b / 1e6:.0f} MB at {pct:.0f}% of "
                            f"{board}'s DRAM peak ({dram:g} GB/s); even the {floor / 1e6:.0f} "
                            f"MB that cannot stay in the L2 would cross DRAM at "
                            f"{pct * floor / b:.0f}%: the kernel cannot be doing the declared "
                            "work, or [sol] bytes overstates it"), None
        note = "; ".join(f"the beyond-light gate does not judge {col}: no {what} for "
                         f"{board or 'an unnamed board'}" for col, what in sorted(off.items()))
        return None, note or None


def _pool_gaps(a: dict, b: dict) -> dict:
    """Pool two passes' launch gaps per label by inverse variance (plain means at zero error)."""
    out = dict(a)
    for lab, g in b.items():
        f = out.get(lab)
        if not f:
            out[lab] = dict(g)
            continue
        sa, sb = f.get("gap_se_us") or 0.0, g.get("gap_se_us") or 0.0
        if sa > 0 and sb > 0:
            wa, wb = 1.0 / (sa * sa), 1.0 / (sb * sb)
            out[lab] = {"gap_us": (f["gap_us"] * wa + g["gap_us"] * wb) / (wa + wb),
                        "gap_se_us": (wa + wb) ** -0.5}
        else:
            out[lab] = {"gap_us": (f["gap_us"] + g["gap_us"]) / 2.0,
                        "gap_se_us": math.hypot(sa, sb) / 2.0}
    return out


def _gap_of(note: dict, shape: str, label: str) -> float | None:
    """Launch cost (us) of ``label`` on ``shape`` from its null twin, if dithered."""
    sn = (note.get("shapes") or {}).get(shape) or {}
    if not _dithered(sn):
        return None
    g = (sn.get("launch") or {}).get(label)
    return g["gap_us"] if g else None


def _resolvable(gain: float, quantum_ms, inc_ms: float) -> float:
    """The smallest speedup the promotion test can certify: 1 + min_gain, raised until the
    timer step fits in the effect."""
    if not quantum_ms or not inc_ms or quantum_ms >= inc_ms:
        return gain
    return max(gain, 1.001 / (1.0 - quantum_ms / inc_ms))


def _contention(before, after, envs: list, *, call_s: float, since_end_s: float) -> dict:
    """remote_run.contention_guard over one or more run_cubin_batch calls."""
    one = envs[0] if len(envs) == 1 else None
    out = rr.contention_guard(before, after, submission_id=(one or {}).get("submission_id"),
                              call_s=call_s, since_end_s=since_end_s, envelope=one)
    holders = list(out.get("holders") or [])
    if len(envs) > 1:
        for env in envs:
            g = rr.contention_guard(None, None, submission_id=env.get("submission_id"),
                                    call_s=call_s, since_end_s=since_end_s, envelope=env)
            holders += g.get("holders") or []
    # A reading is the two gpu_queue reads, or a reply that reports yields, preemptions or a lease.
    reads = isinstance(before, dict) and isinstance(after, dict)
    told = any(k in env for env in envs for k in ("yields", "preempts", "lease_undrained"))
    out.update(available=reads or told, flagged=bool(holders), holders=holders)
    out.pop("why", None)
    if holders:
        out["why"] = "; ".join(holders)
    elif not out["available"]:
        out["why"] = "no gpu_queue reading, and no call reply reported its yields or lease"
    return out


def _l2_ns(task):
    return SimpleNamespace(l2_mode=task.timing.get("l2_mode"),
                           l2_start=task.timing.get("l2_start"))
