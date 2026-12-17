"""The NCU profile record and the profile diff: pure arithmetic over two stored
records (``/api/profile`` in serve/profile_ops.py spends the GPU).

A profile means something only next to another one, across serve restarts, so
the numbers are frozen into ``profile-record@1``, catalogued in rindex.json under
the artifact's immutable version id; ``diff_records`` is a pure function of two.

The product is the stall redistribution: shares that moved from long-scoreboard
to barrier turn a latency problem into a synchronization problem. Stalls are
normalized to shares, movement is their total-variation distance, and the
biggest source-to-sink pairs are named.

Fail closed: two records compare only when every ``compare_key`` field is equal
(kernel, arch, device, geometry, launch count, mode, sections, metric set, input
transform, applied clock frame); otherwise a refusal names each difference. A
zero delta must mean nothing changed. The applied clock frame is on the record
because ncu pins base clock by default: on H100 the same kernel ran at 1.590 GHz
(base) and 1.980 GHz (none) with cycle counts 0.04% apart, a 1.24x error in a
normal-looking headline.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Optional

PROFILE_RECORD_SCHEMA = "lineinfo-split/profile-record@1"
PROFILE_DIFF_SCHEMA = "lineinfo-split/profile-diff@1"

# Every section Nsight Compute 2026.2 to 2026.4 offers (`ncu --list-sections`); the same list as KernelBox's
# _ncu_profile.NCU_SECTIONS, and a test checks that the ncu on the box offers no name outside it.
KNOWN_SECTIONS = (
    "C2CLink", "ComputeWorkloadAnalysis", "InstructionStats", "LaunchStats", "MemoryWorkloadAnalysis",
    "MemoryWorkloadAnalysis_Chart", "MemoryWorkloadAnalysis_Tables", "NumaAffinity", "Nvlink", "Nvlink_Tables",
    "Nvlink_Topology", "Occupancy", "PmSampling", "SchedulerStats", "SourceCounters", "SpeedOfLight",
    "SpeedOfLight_HierarchicalDoubleRooflineChart", "SpeedOfLight_HierarchicalHalfRooflineChart",
    "SpeedOfLight_HierarchicalSingleRooflineChart", "SpeedOfLight_HierarchicalTensorRooflineChart",
    "SpeedOfLight_RooflineChart", "Tile", "WarpStateStats", "WorkloadDistribution",
    "gr10x_UTCMMA_HighPrecision", "gr10x_UTCMMA_LowPrecision",
    # what 2026.2 and 2026.3 call PM sampling sections that 2026.4 names otherwise or folds away
    "PmSampling_WarpStates", "gr10x_UTCMMA_Inference", "gr10x_UTCMMA_Training",
)
# Nsight Compute 2026.4's `full` set without its PM sampling sections (PmSampling and the two gr10x_UTCMMA
# timelines that extend it), which sample over the kernel's whole run and so make a long kernel's report large.
FULL_NO_PM_SECTIONS = (
    "ComputeWorkloadAnalysis", "InstructionStats", "LaunchStats", "MemoryWorkloadAnalysis",
    "MemoryWorkloadAnalysis_Chart", "MemoryWorkloadAnalysis_Tables", "NumaAffinity", "Nvlink_Tables",
    "Nvlink_Topology", "Occupancy", "SchedulerStats", "SourceCounters", "SpeedOfLight",
    "SpeedOfLight_HierarchicalDoubleRooflineChart", "SpeedOfLight_HierarchicalHalfRooflineChart",
    "SpeedOfLight_HierarchicalSingleRooflineChart", "SpeedOfLight_HierarchicalTensorRooflineChart",
    "SpeedOfLight_RooflineChart", "Tile", "WarpStateStats", "WorkloadDistribution",
)
# The sections of FULL_NO_PM_SECTIONS that Nsight Compute fills by instrumenting the kernel's SASS: their section
# files in 2026.4 ask for smsp__sass_*, sass__* or per-instruction counters such as inst_executed. Those passes run
# a patched copy of the kernel. On a persistent kernel whose blocks wait for each other they had not finished after
# 180 s, where the other 13 sections took 30 passes and 33 s (2026-12-16, B200).
INSTRUMENTED_SECTIONS = (
    "InstructionStats", "MemoryWorkloadAnalysis", "MemoryWorkloadAnalysis_Tables", "SourceCounters",
    "SpeedOfLight_HierarchicalDoubleRooflineChart", "SpeedOfLight_HierarchicalHalfRooflineChart",
    "SpeedOfLight_HierarchicalSingleRooflineChart", "SpeedOfLight_RooflineChart",
)
# full_no_pm without them: what the hardware's own counters give
HARDWARE_SECTIONS = tuple(s for s in FULL_NO_PM_SECTIONS if s not in INSTRUMENTED_SECTIONS)


def instrumented_metric(name: str) -> bool:
    """Whether ncu collects ``name`` by instrumenting the SASS: its sass counters, and the per-instruction ones,
    whose names have no unit before a double underscore (``inst_executed``, ``thread_inst_executed_true``)."""
    return "sass" in name or "__" not in name


_SECTION_ALIASES = {s.lower(): s for s in KNOWN_SECTIONS}
_SECTION_ALIASES.update({
    # the spellings this list once had for NVIDIA's Nvlink_Tables and Nvlink_Topology
    "nvlinktables": "Nvlink_Tables",
    "nvlinktopology": "Nvlink_Topology",
    "sol": "SpeedOfLight",
    "speedoflight": "SpeedOfLight",
    "speed_of_light": "SpeedOfLight",
    "memoryworkload": "MemoryWorkloadAnalysis",
    "memory_workload": "MemoryWorkloadAnalysis",
    "memory": "MemoryWorkloadAnalysis",
    "scheduler": "SchedulerStats",
    "scheduler_stats": "SchedulerStats",
    "warpstate": "WarpStateStats",
    "warp_state": "WarpStateStats",
    "warpstatestats": "WarpStateStats",
    "occupancy": "Occupancy",
    "launch": "LaunchStats",
    "roofline": "SpeedOfLight_RooflineChart",
    "source": "SourceCounters",
    "source_counters": "SourceCounters",
})

# WarpStateStats has the reason breakdown (SchedulerStats does not);
# SourceCounters adds per-instruction stall locations and execution counts.
DEFAULT_SECTIONS = (
    "SpeedOfLight",
    "MemoryWorkloadAnalysis",
    "SchedulerStats",
    "WarpStateStats",
    "SourceCounters",
    "LaunchStats",
    "Occupancy",
)

PROFILE_MODES = ("metrics", "sections", "sol", "kbox", "basic", "detailed",
                 "full", "full_no_pm", "hardware", "roofline")
# The modes the serve sends as a plain list of sections, no section set: KernelBox runs them as named.
SECTION_LIST_MODES = {"sections": DEFAULT_SECTIONS, "full_no_pm": FULL_NO_PM_SECTIONS,
                      "hardware": HARDWARE_SECTIONS}


def normalize_sections(raw) -> "tuple[Optional[list], Optional[str]]":
    """``(canonical_sections, error)`` for a request's ``sections`` (string or
    list, case-insensitive aliases). An unknown name refuses with the closest
    spellings before a GPU is spent."""
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not raw or len(raw) > 64:
        return None, ("'sections' must be an ncu section name or a list of "
                      "1..64 of them")
    out, seen = [], set()
    for i, s in enumerate(raw):
        if not isinstance(s, str) or not s.strip():
            return None, f"sections[{i}] must be a non-empty string"
        canon = _SECTION_ALIASES.get(s.strip().lower())
        if canon is None:
            near = [k for k in KNOWN_SECTIONS
                    if s.strip().lower() in k.lower()][:4]
            return None, (
                f"sections[{i}]: unknown ncu section {s!r}"
                + (f" — did you mean {near}?" if near else "")
                + f" (known: {list(KNOWN_SECTIONS)})")
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    return out, None


# Direction is tri-state (more utilization is not always better); significance
# needs both the absolute and the relative noise floor.
_PCT = dict(unit="pct", noise_abs=1.0, noise_rel_pct=2.0)
_RATIO = dict(unit="ratio", noise_abs=0.02, noise_rel_pct=3.0)
_COUNT = dict(unit="count", noise_abs=1.0, noise_rel_pct=5.0)
_BYTES = dict(unit="bytes", noise_abs=256.0, noise_rel_pct=5.0)


def _m(raw, key, label, group, better, weight=1.0, **kw):
    d = {"raw": raw, "key": key, "label": label, "group": group,
         "better": better, "weight": weight,
         "unit": "ratio", "noise_abs": 0.0, "noise_rel_pct": 0.0}
    d.update(kw)
    return d


METRICS = (
    _m("gpu__time_duration.sum", "duration_ns", "duration", "sol", "lower",
       weight=4.0, unit="ns", noise_abs=50.0, noise_rel_pct=3.0),
    _m("sm__throughput.avg.pct_of_peak_sustained_elapsed",
       "compute_sm_pct", "compute (SM) throughput", "sol", None,
       weight=3.0, **_PCT),
    _m("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
       "dram_pct", "DRAM throughput", "sol", None, weight=3.0, **_PCT),
    _m("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
       "memory_sol_pct", "memory throughput (SOL)", "sol", None,
       weight=3.0, **_PCT),
    _m("l1tex__throughput.avg.pct_of_peak_sustained_active",
       "l1_sol_pct", "L1/TEX throughput", "sol", None, **_PCT),
    _m("lts__throughput.avg.pct_of_peak_sustained_elapsed",
       "l2_sol_pct", "L2 throughput", "sol", None, **_PCT),
    _m("sm__cycles_elapsed.avg", "sm_cycles", "SM cycles elapsed", "sol",
       "lower", unit="count", noise_abs=64.0, noise_rel_pct=3.0),
    _m("sm__warps_active.avg.pct_of_peak_sustained_active",
       "achieved_occupancy_pct", "achieved occupancy", "launch", "higher",
       weight=2.0, **_PCT),
    _m("sm__maximum_warps_per_active_cycle_pct",
       "theoretical_occupancy_pct", "theoretical occupancy", "launch",
       "higher", **_PCT),
    _m("launch__registers_per_thread", "registers_per_thread",
       "registers/thread", "launch", None, unit="count", noise_abs=1.0,
       noise_rel_pct=1.0),
    _m("launch__waves_per_multiprocessor", "waves_per_sm", "waves/SM",
       "launch", None, unit="ratio", noise_abs=0.05, noise_rel_pct=3.0),
    _m("launch__occupancy_limit_registers", "occ_limit_registers",
       "occupancy limit (registers)", "launch", "higher", **_COUNT),
    _m("launch__occupancy_limit_shared_mem", "occ_limit_smem",
       "occupancy limit (shared mem)", "launch", "higher", **_COUNT),
    _m("l1tex__t_sector_hit_rate.pct", "l1_hit_pct", "L1 hit rate",
       "memory", "higher", weight=2.0, **_PCT),
    _m("lts__t_sector_hit_rate.pct", "l2_hit_pct", "L2 hit rate", "memory",
       "higher", weight=2.0, **_PCT),
    _m("smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
       "global_ld_efficiency_pct", "global load coalescing", "memory",
       "higher", weight=2.0, **_PCT),
    _m("smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",
       "global_st_efficiency_pct", "global store coalescing", "memory",
       "higher", weight=2.0, **_PCT),
    _m("dram__bytes_read.sum", "dram_read_bytes", "DRAM bytes read",
       "memory", "lower", **_BYTES),
    _m("dram__bytes_write.sum", "dram_write_bytes", "DRAM bytes written",
       "memory", "lower", **_BYTES),
    _m("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
       "global_ld_sectors", "global load sectors", "memory", "lower",
       **_COUNT),
    _m("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
       "global_st_sectors", "global store sectors", "memory", "lower",
       **_COUNT),
    _m("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
       "global_ld_requests", "global load requests", "memory", "lower",
       **_COUNT),
    _m("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
       "smem_bank_conflicts", "shared-memory bank conflicts", "memory",
       "lower", weight=2.0, **_COUNT),
    _m("smsp__warps_active.avg.per_cycle_active",
       "active_warps_per_sched", "active warps/scheduler", "scheduler",
       "higher", **_RATIO),
    _m("smsp__warps_eligible.avg.per_cycle_active",
       "eligible_warps_per_sched", "eligible warps/scheduler", "scheduler",
       "higher", weight=2.0, **_RATIO),
    _m("smsp__issue_active.avg.per_cycle_active",
       "issued_ipc_per_sched", "issued warps/scheduler", "scheduler",
       "higher", weight=2.0, **_RATIO),
    _m("smsp__issue_active.avg.pct_of_peak_sustained_active",
       "issue_slot_util_pct", "issue-slot utilization", "scheduler",
       "higher", **_PCT),
    _m("smsp__average_warp_latency_per_inst_issued.ratio",
       "warp_cycles_per_issued_inst", "warp cycles / issued instruction",
       "scheduler", "lower", weight=3.0, unit="ratio", noise_abs=0.1,
       noise_rel_pct=3.0),
)
_BY_RAW = {d["raw"]: d for d in METRICS}

# selected/not_selected are warp states in NCU's total: keep them in the shares
STALL_REASONS = (
    "barrier", "branch_resolving", "dispatch_stall", "drain", "imc_miss",
    "lg_throttle", "long_scoreboard", "math_pipe_throttle", "membar",
    "mio_throttle", "misc", "no_instruction", "not_selected", "selected",
    "short_scoreboard", "sleeping", "tex_throttle", "wait",
)
_STALL_TMPL = "smsp__average_warps_issue_stalled_{}_per_issue_active.ratio"
STALL_METRICS = tuple(_STALL_TMPL.format(r) for r in STALL_REASONS)
_STALL_RAW_TO_REASON = dict(zip(STALL_METRICS, STALL_REASONS))
STALL_UNIT = "warp cycles per issued instruction"

SECTION_METRICS = tuple(d["raw"] for d in METRICS) + STALL_METRICS

# sm_120a DRAM stand-ins (measured) read framebuffer counters; an unsupported name can abort the harvest
DRAM_BYTES_STAND_INS = {
    120: {"dram__bytes_read.sum": "fbpa__dram_read_bytes.sum",
          "dram__bytes_write.sum": "fbpa__dram_write_bytes.sum"},
}
_STAND_INS = {}
for _sub in DRAM_BYTES_STAND_INS.values():
    for _raw, _alt in _sub.items():
        _STAND_INS.setdefault(_raw, []).append(_alt)


def section_metrics(sm: "Optional[int]" = None) -> "list[str]":
    """SECTION_METRICS with the arch's DRAM stand-ins for the dram__ pair (same order)."""
    sub = DRAM_BYTES_STAND_INS.get(sm, {})
    return [sub.get(m, m) for m in SECTION_METRICS]


def _metric_value(metrics: dict, raw: str):
    """A catalogue row's number: its own counter, else a stand-in's."""
    v = _num(metrics.get(raw))
    for alt in _STAND_INS.get(raw, ()):
        if v is None:
            v = _num(metrics.get(alt))
    return v
assert len(SECTION_METRICS) <= 64, (
    f"SECTION_METRICS is {len(SECTION_METRICS)} names; the ncu_profile@1 "
    "boundary caps `metrics` at 64")
assert len(set(SECTION_METRICS)) == len(SECTION_METRICS), \
    "SECTION_METRICS contains a duplicate raw ncu metric name"


def metric_set_id(metrics: "Optional[list]") -> str:
    """A stable id for a requested metric list. Different sets do not compare
    (half the rows would be unavailable on one side), so it is in the key."""
    if metrics is None:
        return "default"
    names = sorted(set(metrics))
    if any(names == sorted(set(section_metrics(sm)))
           for sm in (None, *DRAM_BYTES_STAND_INS)):
        return "sections"
    return "sha16:" + hashlib.sha256(
        "\n".join(names).encode()).hexdigest()[:16]


def args_signature(args_spec) -> list:
    """The resolved argument binding as a comparable record. ``dims`` and
    ``args`` change element counts and scalars without touching geometry, so
    without this a 40x duration change from a bigger input reads as a
    regression. Human-readable so a refusal can name the difference; only an
    h5-bound seed blob is digested, so a rewritten file stops comparing equal."""
    out = []
    for i, a in enumerate(args_spec or []):
        if a.get("kind") == "buffer":
            e = {"i": i, "kind": "buffer", "count": a.get("count"),
                 "elem": a.get("elem"), "init": a.get("init", "zero")}
            if a.get("place") is not None:
                e["place"] = a["place"]
            if a.get("page_side_of") is not None:
                e["page_side_of"] = a["page_side_of"]
            if "seed" in a:
                e["seed"] = a["seed"]
            if "value" in a:
                e["value"] = a["value"]
            sb = a.get("seed_bytes")
            if sb is not None:
                e["bytes"] = len(sb)
                e["bytes_sha16"] = hashlib.sha256(
                    bytes(sb)).hexdigest()[:16]
        elif a.get("kind") == "param_bytes":
            e = {"i": i, "kind": "param_bytes", "launch": a.get("launch"),
                 "size": a.get("size"),
                 "bytes_sha16": hashlib.sha256(str(
                     a.get("bytes_b64") or "").encode()).hexdigest()[:16],
                 "patches": [[p.get("at"), p.get("buffer"), p.get("offset")]
                             for p in a.get("patches") or []]}
        else:
            e = {"i": i, "kind": "scalar", "ctype": a.get("ctype"),
                 "value": a.get("value")}
        out.append(e)
    return out


def _num(v):
    """A finite float or None: NCU's None and '(!) n/a' are not zeros."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def parse_stalls(metrics: dict) -> Optional[dict]:
    """WarpStateStats stalls -> a normalized distribution, or None when none was
    harvested (an empty distribution would diff to a false zero)."""
    if not isinstance(metrics, dict):
        return None
    reasons, missing = {}, []
    for raw, reason in _STALL_RAW_TO_REASON.items():
        v = _num(metrics.get(raw))
        # a negative ratio is a broken harvest
        if v is None or v < 0:
            missing.append(reason)
        else:
            reasons[reason] = v
    if not reasons:
        return None
    total = sum(reasons.values())
    shares = ({r: 100.0 * v / total for r, v in reasons.items()}
              if total > 0 else {r: 0.0 for r in reasons})
    return {
        "unit": STALL_UNIT,
        "total": total,
        # keep the direct and summed totals so harvest disagreement stays visible
        "reported_total": _num(
            metrics.get("smsp__average_warp_latency_per_inst_issued.ratio")),
        "reasons": reasons,
        "shares_pct": shares,
        "coverage": "complete" if not missing else "partial",
        "missing": missing,
    }


def clock_frame(report_clock) -> Optional[dict]:
    """The applied clock frame from the worker's ``report.clock``, or None. The
    request's ``collect.clock_control`` is only what was asked; ``report.clock
    .control`` is what ran ("base" when the caller said nothing, ncu's default).
    Never inferred: a worker without ``report.clock`` leaves None (see
    ``comparability``)."""
    if not isinstance(report_clock, dict):
        return None
    control = report_clock.get("control")
    if not isinstance(control, str) or not control:
        return None
    out = {"control": control,
           "measure_clock": bool(report_clock.get("measure_clock")),
           "measured": bool(report_clock.get("measured")),
           "ghz": _num(report_clock.get("ghz"))}
    # bounded clock source/reason text; absent and unmeasured differ
    for k in ("source", "reason"):
        v = report_clock.get(k)
        if isinstance(v, str) and v:
            out[k] = v[:400]
    # a frame the host forced ("none" because it refused to lock base) keeps why, in the record too
    fb = report_clock.get("fallback")
    if isinstance(fb, dict) and isinstance(fb.get("from"), str):
        out["fallback"] = {"from": fb["from"][:16], "reason": str(fb.get("reason") or "")[:400]}
    # clocks the host's admin fixed, which ncu left alone: the same "none" over free clocks is
    # another frame
    fixed = report_clock.get("fixed") if isinstance(report_clock.get("fixed"), dict) else {}
    kept = {k: {"min": r["min"], "max": r["max"]} for k, r in fixed.items()
            if k in ("sm_mhz", "memory_mhz") and isinstance(r, dict)
            and all(type(r.get(b)) is int for b in ("min", "max"))}
    if kept:
        out["fixed"] = kept
        if report_clock.get("held") is False:
            # the declaration's values are the frame; NVML read others just before the profile
            out["held"] = False
    return out


def fixed_key(frame) -> Optional[str]:
    """``SM 2400 MHz, memory 14001 MHz`` for a frame on fixed clocks, the compare key's
    ``clock_fixed``; None on free clocks, so records from before the field still match."""
    fixed = (frame or {}).get("fixed") if isinstance(frame, dict) else None
    if not isinstance(fixed, dict):
        return None
    bits = []
    for key, label in (("sm_mhz", "SM"), ("memory_mhz", "memory")):
        rng = fixed.get(key)
        if isinstance(rng, dict):
            lo, hi = rng.get("min"), rng.get("max")
            bits.append(f"{label} {lo} MHz" if lo == hi else f"{label} {lo}-{hi} MHz")
    return ", ".join(bits) or None


_NCU_VERSION_RE = re.compile(r"\d{1,6}(?:\.\d{1,9}){1,5}")


def checked_ncu_version(v) -> Optional[str]:
    """A worker's ``ncu_version`` when it is a dotted number (``2026.4.0.0``), else None: the
    field is worker-supplied, and an unknown version stays unknown (``unknown`` included)."""
    return v if isinstance(v, str) and _NCU_VERSION_RE.fullmatch(v) else None


def ncu_version_note(cur: dict, ref: dict) -> Optional[str]:
    """The words a diff carries when its two profiles name different NCU versions, else None
    (the same version, or a side that does not say)."""
    a, b = ref.get("ncu_version"), cur.get("ncu_version")
    if not (a and b) or a == b:
        return None
    return (f"different NCU versions: the reference was taken by NCU {a} and this profile by "
            f"NCU {b}, so a metric NCU redefined between them can move with no change to "
            "the kernel")


def build_record(*, run_id, artifact, version_id, stack_version, patch_id,
                 cubin_sha256, kernel, launch, launch_count, profile_mode,
                 sections, metrics_requested, metrics, summary, gpu,
                 input_spec, report, created_at, args_spec=None,
                 clock=None, cache_control=None, ncu_version=None) -> dict:
    """Freeze one profile into ``profile-record@1``.

    ``compare_key`` is the whole comparability contract. ``stack_version`` and
    ``patch_id`` are deliberately absent: the original and p3 of one version
    must diff. The clock frame is in the key because base vs boost rescales every
    per-cycle number by ~1.25x, and ``measure_clock`` because the worker appends
    its clock counters (``sm__cycles_elapsed.avg`` in metrics mode) after
    ``metric_set`` hashed the host's request.

    ``cache_control`` is the worker's applied value (``all`` flushes before
    every pass, ``none`` runs warm). A worker that echoes none ran ``all``: every
    item got ``--cache-control all`` before the field existed.

    ``ncu_version`` is what the worker's ``ncu --version`` printed (KernelBox's result field of
    that name), or None from a KernelBox that does not send it. It is not in ``compare_key``: a
    diff across two versions is allowed and says so (``ncu_version_note``)."""
    gpu = gpu or {}
    frame = clock_frame(clock)
    return {
        "schema": PROFILE_RECORD_SCHEMA,
        "run_id": run_id,
        "created_at": created_at,
        "artifact": artifact,
        "version_id": version_id,
        "stack_version": stack_version,
        "patch_id": patch_id,
        "cubin_sha256": cubin_sha256,
        "compare_key": {
            "kernel": kernel,
            "sm_arch": gpu.get("sm_arch"),
            "device": gpu.get("device_name"),
            "grid": list(launch.get("grid") or []),
            "block": list(launch.get("block") or []),
            "shmem": launch.get("shmem", 0),
            "args": args_signature(args_spec),
            "launch_count": launch_count,
            "profile_mode": profile_mode,
            "sections": sorted(sections or []),
            "metric_set": metric_set_id(metrics_requested),
            "input": input_spec,
            # an unknown applied clock stays unknown, never assumed base
            "clock": (frame or {}).get("control"),
            "measure_clock": frame["measure_clock"] if frame else None,
            "cache_control": cache_control or "all",
            **({"clock_fixed": fixed_key(frame)} if fixed_key(frame) else {}),
            # only when true, so a plain record's key equals one stored before the field existed
            # (_pick_reference_profile matches whole keys); _KEY_DEFAULTS reads a missing one as false
            **({"cooperative": True} if launch.get("cooperative") else {}),
            # the plan's smem_carveout moves every L1 and shared-memory counter; only when set,
            # as cooperative
            **({"smem_carveout": launch["smem_carveout"]}
               if launch.get("smem_carveout") is not None else {}),
        },
        "metrics": {k: _num(v) for k, v in (metrics or {}).items()},
        "summary": dict(summary or {}),
        "stalls": parse_stalls(metrics or {}),
        "clock": frame,
        "ncu_version": checked_ncu_version(ncu_version),
        "report": report,
    }


_COMPARE_FIELDS = (
    ("kernel", "kernel_mismatch", "kernel symbol"),
    ("sm_arch", "arch_mismatch", "GPU architecture"),
    ("device", "device_mismatch", "GPU device"),
    ("grid", "launch_mismatch", "grid"),
    ("block", "launch_mismatch", "block"),
    ("shmem", "launch_mismatch", "dynamic shared memory"),
    ("cooperative", "launch_mismatch", "cooperative launch"),
    ("smem_carveout", "launch_mismatch", "shared-memory carveout (smem_carveout)"),
    ("args", "args_mismatch", "resolved argument binding"),
    ("launch_count", "launch_count_mismatch", "launch_count"),
    ("profile_mode", "profile_mode_mismatch", "profile mode"),
    ("sections", "section_set_mismatch", "ncu section set"),
    ("metric_set", "metric_set_mismatch", "harvested metric set"),
    ("input", "input_mismatch", "input transform"),
    ("clock", "clock_mismatch", "NCU clock frame"),
    ("clock_fixed", "clock_fixed_mismatch", "fixed clocks"),
    ("measure_clock", "clock_metrics_mismatch", "clock-counter collection"),
    ("cache_control", "cache_mismatch", "NCU cache frame"),
)
# A record from before the cooperative key launched plainly.
# A record without smem_carveout ran at the driver's split: -1, CU_SHAREDMEM_CARVEOUT_DEFAULT.
_KEY_DEFAULTS = {"cache_control": "all", "cooperative": False, "smem_carveout": -1}
# A record leaves clock_fixed out when its clocks were free, and every record from before
# fixed clocks leaves it out too, so its absence is a statement and never a "can't tell".
_ABSENT_MEANS_FREE = frozenset({"clock_fixed"})
_WHY = {
    "kernel_mismatch": "two different kernels are not two measurements of "
                       "the same thing",
    "arch_mismatch": "counters, issue widths and cache geometry differ per "
                     "architecture; the numbers are not on the same scale",
    "device_mismatch": "same architecture is not the same part — clocks, SM "
                       "count and memory bandwidth all differ",
    "launch_mismatch": "a different launch geometry is a different workload, "
                       "not a faster one",
    "args_mismatch": "the resolved buffer sizes / scalar arguments differ, so "
                     "the two profiles moved different amounts of data — a "
                     "duration delta here measures the input, not the kernel",
    "launch_count_mismatch": "metrics are aggregated over the profiled "
                             "launches; different counts are different "
                             "aggregates",
    "profile_mode_mismatch": "the two profiles ran different ncu profile "
                             "modes (metrics, full, full_no_pm, ...), which "
                             "collect different counters; profile both in one "
                             "mode",
    "section_set_mismatch": "different sections collect different counters, "
                            "so a missing row would read as an absence "
                            "rather than a difference",
    "metric_set_mismatch": "the two profiles harvested different metric "
                           "names; the overlap would be a partial diff",
    "input_mismatch": "the profiled data path differs (buffer contents drive "
                      "memory behaviour), so the memory metrics measure "
                      "different work",
    "clock_fixed_mismatch": "one profile ran at clocks the host fixed and the other at "
                            "other clocks (fixed at other values, or free to boost), so "
                            "every per-cycle figure is on a different scale",
    "clock_mismatch": "the two profiles ran at different SM clocks (ncu pins "
                      "the GPU to base clock unless told otherwise), so every "
                      "per-cycle figure is on a different scale — measured on "
                      "an H100: base 1.590 GHz vs none 1.980 GHz on cycle "
                      "counts 0.04% apart, identical work",
    "clock_metrics_mismatch": "measure_clock makes the worker APPEND the "
                              "counters the clock is derived from to the "
                              "collection, so one side harvested "
                              "sm__cycles_elapsed.avg and the other did not — "
                              "a coverage difference the metric_set key "
                              "cannot see, because the append happens after "
                              "the host names its metrics",
    "cache_mismatch": "one profile flushed the caches before every replay "
                      "pass and the other started warm, so every memory "
                      "counter describes a different start state",
    "clock_frame_unknown": "a record does not state which clock frame its "
                           "numbers were taken in, and base vs boost is a "
                           "~1.25x rescale of everything per-cycle — silence "
                           "is not evidence of base, it is absence of "
                           "evidence",
    "no_reference": "no comparison reference is pinned for this kernel",
    "reference_profile_missing": "the reference version has never been "
                                 "profiled",
    "no_current": "there is no profile to compare",
    "unsupported_schema": "a record was written by a profile recorder this "
                          "diff does not implement; agreeing on an unknown "
                          "shape is not the same as being comparable",
    "unknown_provenance": "a record does not identify the kernel/arch/device "
                          "it measured, so nothing can be said about whether "
                          "the two ran on the same thing",
}
# unknown device or provenance never compares equal to unknown
_REQUIRED_KEY_FIELDS = ("kernel", "sm_arch", "device")


def _side(rec: Optional[dict]) -> Optional[dict]:
    """The identity block both a refusal and a diff carry, for UI labels."""
    if not rec:
        return None
    ck = rec.get("compare_key") or {}
    return {"run_id": rec.get("run_id"), "version_id": rec.get("version_id"),
            "stack_version": rec.get("stack_version"),
            "patch_id": rec.get("patch_id"),
            "created_at": rec.get("created_at"),
            "cubin_sha256": rec.get("cubin_sha256"),
            "kernel": ck.get("kernel"), "sm_arch": ck.get("sm_arch"),
            "device": ck.get("device"), "gpu_type": rec.get("gpu_type"),
            "profile_mode": ck.get("profile_mode"),
            "sections": ck.get("sections"),
            "clock": ck.get("clock"),
            "clock_ghz": (rec.get("clock") or {}).get("ghz"),
            # null on a record from before KernelBox sent it
            "ncu_version": rec.get("ncu_version"),
            **({"clock_fallback": (rec.get("clock") or {}).get("fallback")}
               if (rec.get("clock") or {}).get("fallback") else {}),
            "label": (rec.get("stack_version") or "original")}


def _blocker(code, field, ref, cur, detail=None) -> dict:
    return {"code": code, "field": field, "reference": ref, "current": cur,
            "why": _WHY.get(code, ""), "detail": detail or ""}


def _clock_detail(ref: dict, cur: dict) -> str:
    """The measured frequency ratio behind a clock-frame mismatch, when both sides measured one."""
    a = (ref.get("clock") or {}).get("ghz")
    b = (cur.get("clock") or {}).get("ghz")
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) \
            or isinstance(a, bool) or isinstance(b, bool) \
            or not (a > 0 and b > 0):
        return (" — per-cycle figures are only comparable WITHIN one frame; "
                "re-profile both sides under the same clock_control")
    hi, lo = max(a, b), min(a, b)
    return (f" — the reference ran at {a:.3f} GHz and this profile at "
            f"{b:.3f} GHz ({hi / lo:.2f}x apart), so every per-cycle figure "
            "in the two records is on a different scale")


def comparability(cur: Optional[dict],
                  ref: Optional[dict]) -> "list[dict]":
    """Every reason these records may not be diffed, as blockers; empty means
    comparable. Nothing downstream re-decides it."""
    blockers = []
    if not isinstance(cur, dict) or not cur.get("compare_key"):
        blockers.append(_blocker("no_current", "current", None, None,
                                 "no current profile record"))
    if not isinstance(ref, dict) or not ref.get("compare_key"):
        blockers.append(_blocker("reference_profile_missing", "reference",
                                 None, None,
                                 "the reference version has no stored "
                                 "profile — profile it once and this diff "
                                 "starts working"))
    if blockers:
        return blockers
    for side, rec in (("reference", ref), ("current", cur)):
        if rec.get("schema") != PROFILE_RECORD_SCHEMA:
            return [_blocker("unsupported_schema", "schema",
                             ref.get("schema"), cur.get("schema"),
                             f"the {side} record is {rec.get('schema')!r}, "
                             f"not {PROFILE_RECORD_SCHEMA}")]
    ck, rk = cur["compare_key"], ref["compare_key"]
    for side, key in (("reference", rk), ("current", ck)):
        unknown = [f for f in _REQUIRED_KEY_FIELDS if key.get(f) is None]
        if unknown:
            return [_blocker(
                "unknown_provenance", unknown[0], rk.get(unknown[0]),
                ck.get(unknown[0]),
                f"the {side} record does not say what it ran on "
                f"({', '.join(unknown)} missing) — two unknowns are not a "
                "match, they are two unknowns")]
    # never infer an unknown clock from deployment history
    unknown = [s for s, key in (("reference", rk), ("current", ck))
               if key.get("clock") is None]
    if unknown:
        who = ("neither record says" if len(unknown) == 2
               else f"the {unknown[0]} record does not say")
        return [_blocker(
            "clock_frame_unknown", "clock", rk.get("clock"), ck.get("clock"),
            f"{who} which NCU clock frame its numbers were taken in — the "
            "profile predates the frame being recorded, or ran against a "
            "worker that does not report one. Re-profile so the applied "
            "frame is on the record; every profile taken from now on carries "
            "it")]
    for field, code, label in _COMPARE_FIELDS:
        dflt = _KEY_DEFAULTS.get(field)
        a = rk.get(field) if rk.get(field) is not None else dflt
        b = ck.get(field) if ck.get(field) is not None else dflt
        if a != b:
            detail = f"{label} differs: reference {a!r} vs current {b!r}"
            if field in ("clock", "clock_fixed"):
                detail += _clock_detail(ref, cur)
            blockers.append(_blocker(code, field, a, b, detail))
    return blockers


def refusal(cur, ref, blockers, *, extra=None) -> dict:
    """The structured refusal, carrying both sides so the UI can name what to re-run."""
    codes = sorted({b["code"] for b in blockers})
    head = blockers[0]
    payload = {
        "schema": PROFILE_DIFF_SCHEMA,
        "ok": False,
        "comparable": False,
        "stage": "profile-diff",
        "codes": codes,
        "blockers": blockers,
        "error": ("cannot diff this profile against the reference: "
                  + head["detail"] if head.get("detail") else
                  "cannot diff this profile against the reference"),
        "reference": _side(ref),
        "current": _side(cur),
    }
    if extra:
        payload.update(extra)
    return payload


def no_reference_refusal(cur, *, name) -> dict:
    """Nothing is pinned: a different failure (and UI button) from a pinned
    reference that was never profiled."""
    return refusal(cur, None, [_blocker(
        "no_reference", "reference", None, None,
        f"no comparison reference is pinned for {name!r}")],
        extra={"hint": f"ref_set {{name: {json.dumps(name)}, version: "
                       "\"current\"} pins the source build, version: "
                       "\"patch:<name>:p<n>\" a SASS patch (HTTP: POST "
                       "/api/ref_set), then profile it once"})


def _rel_pct(ref, cur):
    if ref is None or cur is None:
        return None
    if ref == 0:
        return None
    return 100.0 * (cur - ref) / abs(ref)


def _direction(delta, better, significant):
    if not significant:
        return "same"
    if better is None:
        return "changed"
    if delta == 0:
        return "same"
    improved = (delta < 0) if better == "lower" else (delta > 0)
    return "better" if improved else "worse"


def _fmt(v, unit):
    if v is None:
        return "—"
    if unit == "pct":
        return f"{v:.1f}%"
    if unit == "ns":
        if abs(v) >= 1e6:
            return f"{v / 1e6:.2f} ms"
        if abs(v) >= 1e3:
            return f"{v / 1e3:.2f} µs"
        return f"{v:.0f} ns"
    if unit == "bytes":
        for lim, suf in ((1 << 30, "GiB"), (1 << 20, "MiB"), (1 << 10, "KiB")):
            if abs(v) >= lim:
                return f"{v / lim:.2f} {suf}"
        return f"{v:.0f} B"
    if unit == "count":
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:g}"
    return f"{v:.3g}"


_UNCATALOGUED = dict(group="other", unit="ratio", better=None, weight=1.0,
                     noise_abs=0.0, noise_rel_pct=2.0)


def _uncatalogued(cur: dict, ref: dict) -> "list[dict]":
    """Ungraded rows for raw metrics both sides harvested that the catalogue
    lacks. A ``metrics`` override replaces the curated set, and without these the
    diff would find no rows and claim no change."""
    cm, rm = cur.get("metrics") or {}, ref.get("metrics") or {}
    known = set(_BY_RAW) | set(STALL_METRICS) | {a for alts in _STAND_INS.values()
                                                  for a in alts}
    extra = sorted((set(rm) | set(cm)) - known)
    return [dict(_UNCATALOGUED, raw=r, key=r, label=r) for r in extra]


def _metric_rows(cur: dict, ref: dict) -> "list[dict]":
    """Rows for metrics on both sides, ranked by interest. A one-sided metric is
    ``available: False`` and unranked: not collected is not unchanged."""
    cm, rm = cur.get("metrics") or {}, ref.get("metrics") or {}
    rows = []
    catalogue = list(METRICS) + _uncatalogued(cur, ref)
    # equal-valued descriptors keep distinct catalogue-position ranks
    order = {d["key"]: i for i, d in enumerate(catalogue)}
    for d in catalogue:
        raw = d["raw"]
        a, b = _metric_value(rm, raw), _metric_value(cm, raw)
        row = {"key": d["key"], "label": d["label"], "raw": raw,
               "group": d["group"], "unit": d["unit"], "better": d["better"]}
        if a is None or b is None:
            row.update({"available": False, "ref": a, "cur": b,
                        "delta": None, "rel_pct": None,
                        "direction": "unavailable", "significant": False,
                        "score": -1.0,
                        "text": f"{d['label']}: not collected on "
                                + ("both sides" if a is None and b is None
                                   else "the reference" if a is None
                                   else "this profile")})
            rows.append(row)
            continue
        delta = b - a
        rel = _rel_pct(a, b)
        sig = (abs(delta) >= d["noise_abs"]
               and (rel is None or abs(rel) >= d["noise_rel_pct"]))
        direction = _direction(delta, d["better"], sig)
        mag = abs(rel) if rel is not None else 100.0
        row.update({
            "available": True, "ref": a, "cur": b,
            "delta": delta, "rel_pct": rel,
            "direction": direction, "significant": sig,
            "score": (mag * d["weight"]) if sig else -1.0,
            "text": _row_text(d, a, b, delta, rel, sig),
        })
        rows.append(row)
    rows.sort(key=lambda r: (-r["score"], order[r["key"]]))
    for i, r in enumerate(rows):
        r["rank"] = i
    return rows


def _row_text(d, a, b, delta, rel, significant=True):
    unit = d["unit"]
    lead = f"{d['label']} {_fmt(a, unit)} → {_fmt(b, unit)}"
    if unit == "pct":
        tail = f" ({delta:+.1f} pts)"
    elif rel is not None:
        tail = f" ({rel:+.1f}%)"
    else:
        tail = f" ({_fmt(delta, unit)})"
    verdict = ""
    if significant and d["better"] is not None and delta != 0:
        improved = (delta < 0) if d["better"] == "lower" else (delta > 0)
        verdict = " — better" if improved else " — worse"
    return lead + tail + verdict


_REASON_LABEL = {r: r.replace("_", " ") for r in STALL_REASONS}
# one-point moves and trivial presence are noise
_STALL_SHARE_FLOOR_PTS = 1.0
_STALL_PRESENCE_FLOOR_PCT = 1.0


def _stall_block(cur: dict, ref: dict) -> dict:
    """Where the stall cycles went. ``moved_pct`` is the total-variation
    distance (half L1): the fraction of stall cycles that changed reason.
    ``moves`` greedily matches shrinking reasons to growing ones."""
    cs, rs = cur.get("stalls"), ref.get("stalls")
    if not cs or not rs:
        which = ("neither profile" if not cs and not rs else
                 "the reference profile" if not rs else "this profile")
        return {"available": False,
                "why": f"{which} collected the WarpStateStats stall "
                       "breakdown — re-run with the section-set profile "
                       "(profile=\"sections\") to get stall deltas"}
    # different reason sets mean different denominators: intersecting them invents movement
    if set(rs["reasons"]) != set(cs["reasons"]):
        only_ref = sorted(set(rs["reasons"]) - set(cs["reasons"]))
        only_cur = sorted(set(cs["reasons"]) - set(rs["reasons"]))
        return {"available": False,
                "why": ("the two profiles collected DIFFERENT stall reasons, "
                        "so their shares are normalized over different totals "
                        "and any movement between them would be an artefact "
                        "of the coverage gap"),
                "only_in_reference": only_ref, "only_in_current": only_cur}
    reasons = sorted(rs["reasons"])
    if not reasons:
        return {"available": False,
                "why": "the two profiles share no stall reason (different "
                       "architectures expose different counters)"}
    if rs["total"] <= 0 or cs["total"] <= 0:
        return {"available": False,
                "why": ("a side recorded zero total stall cycles, so it has "
                        "no distribution to normalize — 'unchanged' would be "
                        "a claim about nothing"),
                "reference_total": rs["total"], "current_total": cs["total"]}
    rows = []
    moved = 0.0
    for r in reasons:
        a, b = rs["reasons"][r], cs["reasons"][r]
        sa, sb = rs["shares_pct"].get(r, 0.0), cs["shares_pct"].get(r, 0.0)
        d_share = sb - sa
        moved += abs(d_share)
        rel = _rel_pct(a, b)
        sig = (abs(d_share) >= _STALL_SHARE_FLOOR_PTS
               and max(sa, sb) >= _STALL_PRESENCE_FLOOR_PCT)
        rows.append({
            "reason": r, "label": _REASON_LABEL[r],
            "ref": a, "cur": b, "delta": b - a, "rel_pct": rel,
            "ref_share_pct": sa, "cur_share_pct": sb,
            "share_delta_pct": d_share,
            "direction": ("down" if d_share < 0 else
                          "up" if d_share > 0 else "flat"),
            "significant": sig,
            "text": (f"{_REASON_LABEL[r]} {sa:.1f}% → {sb:.1f}% of stalls "
                     f"({d_share:+.1f} pts)"),
        })
    moved_pct = moved / 2.0
    rows.sort(key=lambda x: (-abs(x["share_delta_pct"]), x["reason"]))

    sources = sorted((r for r in rows
                      if r["share_delta_pct"] < 0 and r["significant"]),
                     key=lambda x: x["share_delta_pct"])
    sinks = sorted((r for r in rows
                    if r["share_delta_pct"] > 0 and r["significant"]),
                   key=lambda x: -x["share_delta_pct"])
    moves = []
    si = [[r["reason"], _REASON_LABEL[r["reason"]],
           -r["share_delta_pct"]] for r in sources]
    sk = [[r["reason"], _REASON_LABEL[r["reason"]],
           r["share_delta_pct"]] for r in sinks]
    i = j = 0
    while i < len(si) and j < len(sk):
        take = min(si[i][2], sk[j][2])
        if take >= _STALL_SHARE_FLOOR_PTS:
            moves.append({
                "from": si[i][0], "to": sk[j][0], "pct": take,
                "text": f"{take:.1f}% of stall cycles moved "
                        f"{si[i][1]} → {sk[j][1]}"})
        si[i][2] -= take
        sk[j][2] -= take
        if si[i][2] <= 1e-9:
            i += 1
        if sk[j][2] <= 1e-9:
            j += 1

    ta, tb = rs["total"], cs["total"]
    t_delta = tb - ta
    t_rel = _rel_pct(ta, tb)
    t_sig = t_rel is not None and abs(t_rel) >= 3.0
    return {
        "available": True,
        "unit": STALL_UNIT,
        "coverage": ("complete" if rs["coverage"] == cs["coverage"] == "complete"
                     else "partial"),
        "missing": sorted(set(rs.get("missing") or [])
                          | set(cs.get("missing") or [])),
        "total": {
            "ref": ta, "cur": tb, "delta": t_delta, "rel_pct": t_rel,
            "better": "lower", "significant": t_sig,
            "direction": _direction(t_delta, "lower", t_sig),
            "text": (f"total stall cycles {ta:.2f} → {tb:.2f} per issued "
                     f"instruction"
                     + (f" ({t_rel:+.1f}%)" if t_rel is not None else "")),
        },
        "moved_pct": moved_pct,
        "moved_text": (f"{moved_pct:.1f}% of stall cycles changed reason"
                       if moved_pct >= _STALL_SHARE_FLOOR_PTS
                       else "stall distribution unchanged"),
        "moves": moves,
        "rows": rows,
    }


def _headline(stalls: dict, rows: "list[dict]", identical_cubin: bool) -> str:
    """What moved, then the verdict metric, then the loudest utilization change."""
    if identical_cubin:
        parts = ["same cubin on both sides — this diff is the run-to-run "
                 "noise floor, not a code change"]
    else:
        parts = []
    if stalls.get("available") and stalls.get("moves"):
        parts.append(stalls["moves"][0]["text"])
    elif stalls.get("available") and stalls["moved_pct"] >= _STALL_SHARE_FLOOR_PTS:
        parts.append(stalls["moved_text"])
    dur = next((r for r in rows if r["key"] == "duration_ns"), None)
    if dur and dur.get("significant"):
        parts.append(dur["text"])
    extra = next((r for r in rows if r.get("significant")
                  and r["key"] != "duration_ns"
                  and r["group"] in ("sol", "memory")), None) \
        or next((r for r in rows if r.get("significant")
                 and r["key"] != "duration_ns"), None)
    if extra is not None:
        parts.append(extra["text"])
    if not parts:
        parts.append("no significant change against the reference")
    return "; ".join(parts)


def diff_records(cur: Optional[dict], ref: Optional[dict]) -> dict:
    """Two stored records in, one JSON record out. Comparability is decided
    first: a refusal carries no deltas, a diff no caveats."""
    blockers = comparability(cur, ref)
    if blockers:
        return refusal(cur, ref, blockers)
    rows = _metric_rows(cur, ref)
    stalls = _stall_block(cur, ref)
    identical = bool(cur.get("cubin_sha256")
                     and cur.get("cubin_sha256") == ref.get("cubin_sha256"))
    sig = [r for r in rows if r.get("significant")]
    headline = _headline(stalls, rows, identical)
    note = ncu_version_note(cur, ref)
    if note is not None:
        headline += (f" (different NCU versions: {ref['ncu_version']} vs "
                     f"{cur['ncu_version']})")
    return {
        "schema": PROFILE_DIFF_SCHEMA,
        "ok": True,
        "comparable": True,
        "reference": _side(ref),
        "current": _side(cur),
        "identical_cubin": identical,
        "self_compare": cur.get("run_id") == ref.get("run_id"),
        "headline": headline,
        **({"ncu_version_note": note} if note is not None else {}),
        "stalls": stalls,
        "metrics": {
            "rows": rows,
            "significant": len(sig),
            "suppressed": sum(1 for r in rows
                              if r.get("available") and not r["significant"]),
            "unavailable": sum(1 for r in rows if not r.get("available")),
            "groups": ["sol", "scheduler", "memory", "launch"],
            "noise": {
                "rule": "a row counts as significant only when BOTH its "
                        "absolute and its relative change clear the "
                        "metric's floor",
                "note": "percentage-point metrics need 1.0 pt and 2%; "
                        "durations need 50 ns and 3%",
            },
        },
    }


def record_size_guard(rec: dict, limit: int = 96 * 1024) -> bool:
    """Whether a record fits an rindex row (~46 floats and a short argument
    signature). rindex is read whole on every diff and Runs render, so a leaked
    .ncu-rep or unhashed seed blob would make both quadratic."""
    try:
        return len(json.dumps(rec)) <= limit
    except (TypeError, ValueError):
        return False
