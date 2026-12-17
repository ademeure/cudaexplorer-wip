"""Speed of light, server-side: the per-GPU peak table and a run's SOL.

Peaks come from ``kerneltools.climb.roofs.peak_table``, with ``spec``, ``measured``
and ``published`` kept apart, never merged. ``run {sol: {bytes, flops, peak}}``
with bench gives ``timing.sol``: achieved rates and, per basis, the ideal time,
SOL % and bound. ``sol.gbps`` scores against a caller's own roof.
"""
from __future__ import annotations

import math
import threading
from rsi_core import forksafe
import time
from typing import Optional, Tuple

# the ``peak`` names ``sol`` takes (kernelbox's PEAK_KEYS)
PEAK_NAMES = ("fp32", "fp16_tc", "bf16_tc", "fp8_tc", "int8_tc", "fp4_tc")
DEFAULT_PEAK = "fp32"
SOL_KEYS = frozenset({"bytes", "flops", "peak", "gbps"})
# ranges narrow enough that nothing overflows (an inf would fail the reply after the GPU ran)
_RANGES = {"bytes": (0.0, 1e18), "flops": (0.0, 1e21), "gbps": (1.0, 1e7)}
_OVER = "above 100 %: the bytes or flops overstate the work, or the data came from L2"
# A compute bound past the peak is about the peak, not the bytes: case study 06-01's FP8 tensor-core
# kernel scored 121 % of the L4's default fp32 peak, and the memory note sent the reader to L2.
_OVER_COMPUTE = ("above 100 %: the flops overstate the work, or the kernel runs on faster units "
                 "than the {peak} peak counts (name them with sol.peak)")
# When both the bytes and the flops outrun the time, the note names every cause.
_OVER_BOTH = ("above 100 %: the bytes or flops overstate the work, the data came from L2, or the "
              "kernel runs on faster units than the {peak} peak counts (name them with sol.peak)")
# re-read period: the files change with each new measurement
_TTL_S = 300.0
_CACHE: dict = {}
_LOCK = forksafe.fresh(threading.Lock())


def peak_table() -> Tuple[list, Optional[str]]:
    """``(rows, None)``, or ``([], why)`` when kernelbox cannot answer."""
    with _LOCK:
        hit = _CACHE.get("t")
        if hit and time.monotonic() - hit[0] < _TTL_S:
            return hit[1], hit[2]
    # A status must still answer, so the failures the table is expected to have become its why:
    # no KernelBox (ImportError), a catalog or measured file that cannot be read (OSError), and
    # authored data that refuses (GpuCatalogError and the published peaks' checks are
    # ValueErrors, and so is unparseable JSON). Anything else is a bug and raises.
    try:
        from kerneltools.climb import roofs
        rows, why = roofs.peak_table(), None
    except (ImportError, OSError, ValueError) as e:
        rows, why = [], f"kernelbox peak_table: {e!r}"[:200]
    with _LOCK:
        _CACHE["t"] = (time.monotonic(), rows, why)
    return rows, why


def status_peaks() -> dict:
    """The status block: ``{rows, basis}`` or ``{rows: [], why}``."""
    rows, why = peak_table()
    out = {"rows": rows,
           "basis": "published = NVIDIA per-GPU peaks (dense BF16); spec = catalog "
                    "facts; spec_at_measured_clock = rates at an observed clock; "
                    "measured = observed on the named board. Never merged."}
    if why:
        out["why"] = why
    return out


def _row_peak_count(row: dict) -> int:
    """Usable rates in one row; for one device keep the most complete row and
    never combine boards' measurements (the browser uses this rule too)."""
    values = []
    for key, bandwidth in (("published", "dram_gbps"), ("spec", "dram_gbps"),
                           ("spec_at_measured_clock", None),
                           ("measured", "dram_read_gbps")):
        block = row.get(key) or {}
        if bandwidth:
            values.append(block.get(bandwidth))
        if key != "spec":
            peaks = block.get("tflops") or {}
            values.extend(peaks.get(name) for name in PEAK_NAMES)
    return sum(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) and v > 0 for v in values)


def row_for(gpu: Optional[dict], gpu_type: Optional[str]) -> Optional[dict]:
    """The reported GPU's row; an unknown device refuses (a pool label never
    overrides the physical board)."""
    rows, _why = peak_table()
    from ..launch.gpu import listed_label
    # a run saved as "H100!" asked for the "H100" of today, where this table lists no "H100!"
    gpu_type = listed_label([r.get("gpu_type") for r in rows], gpu_type) or gpu_type
    name = str((gpu or {}).get("device_name") or "").strip().lower()
    if name:
        matches = []
        for r in rows:
            aliases = [r.get("device_name"), *(r.get("device_names") or [])]
            if any(str(alias or "").strip().lower() == name for alias in aliases):
                matches.append(r)
        requested = str(gpu_type or "").lower()
        return max(matches, key=lambda r: (
            _row_peak_count(r), str(r.get("gpu_type") or "").lower() == requested),
            default=None)
    for r in rows:
        if (gpu_type and r.get("gpu_type", "").lower() == str(gpu_type).lower()
                and not r.get("request_ambiguous")):
            return r
    return None


def check_request(sol) -> Optional[str]:
    """Why a ``sol`` request is malformed, or None."""
    if not isinstance(sol, dict):
        return "'sol' must be an object {bytes, flops, peak, gbps}"
    if "roof_run" in sol:
        return ("'sol.roof_run': no stored run keeps a measured bandwidth; pass "
                "sol.gbps = the roof run's timing.sol.achieved_gbps")
    unknown = sorted(set(sol) - SOL_KEYS)
    if unknown:
        return f"'sol' takes only {sorted(SOL_KEYS)}; not {unknown}"
    for k in ("bytes", "flops"):
        v = sol.get(k)
        if v is not None and _out_of_range(v, *_RANGES[k]):
            return f"'sol.{k}' must be a number from 0 to {_RANGES[k][1]:g}"
    if not (sol.get("bytes") or sol.get("flops")):
        return "'sol' needs bytes (moved to and from DRAM) or flops, or both"
    if sol.get("peak") is not None and sol["peak"] not in PEAK_NAMES:
        return f"'sol.peak' must be one of {list(PEAK_NAMES)}"
    g = sol.get("gbps")
    if g is not None:
        if _out_of_range(g, *_RANGES["gbps"]):
            return ("'sol.gbps' must be a number from 1 to 1e+07: the roof's GB/s "
                    "(7.28 TB/s is 7280)")
        if not sol.get("bytes"):
            return "'sol.gbps' is the roof the bytes are scored against: pass sol.bytes too"
    return None


def _out_of_range(v, lo: float, hi: float) -> bool:
    """Not a number in [lo, hi]: bools, strings, NaN, inf, or an int too big for a float."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return True
    try:
        f = float(v)
    except OverflowError:
        return True
    return not (math.isfinite(f) and lo <= f <= hi)


def _basis(block: dict, bw_key: str, peak: str, nbytes: float, flops: float,
           us: float) -> dict:
    bw = block.get(bw_key)
    tf = (block.get("tflops") or {}).get(peak)
    out = {}
    if nbytes and isinstance(bw, (int, float)) and bw > 0:
        out["gbps"] = float(bw)
    if flops and isinstance(tf, (int, float)) and tf > 0:
        out["tflops"] = float(tf)
    missing = ([f"{bw_key}"] if nbytes and "gbps" not in out else []) + \
        ([f"tflops.{peak}"] if flops and "tflops" not in out else [])
    if missing:
        return {"why": "no " + " or ".join(missing) + " for this GPU"}
    t_bytes = nbytes / (out["gbps"] * 1e3) if nbytes else 0.0      # us
    t_flop = flops / (out["tflops"] * 1e6) if flops else 0.0        # us
    ideal = max(t_bytes, t_flop)
    out.update(ideal_us=ideal, sol_pct=100.0 * ideal / us,
               bound="memory" if t_bytes >= t_flop else "compute")
    if out["sol_pct"] > 100.0:
        # the L2 note stays whenever the bytes alone outrun the time
        out["over"] = (_OVER_BOTH.format(peak=peak) if t_bytes > us and t_flop > us
                       else _OVER_COMPUTE.format(peak=peak) if t_flop > us else _OVER)
    return out


def _roof(gbps: float, nbytes: float, us: float, src: dict) -> dict:
    """``timing.sol.roof``: the bytes' time at one named bandwidth."""
    ideal = nbytes / (float(gbps) * 1e3)                            # us
    out = {"gbps": float(gbps), **src, "ideal_us": ideal, "sol_pct": 100.0 * ideal / us}
    if out["sol_pct"] > 100.0:
        out["over"] = _OVER
    return out


def sol_block(sol: dict, median_us, gpu: Optional[dict], gpu_type: Optional[str],
              *, l2_note: bool = False) -> dict:
    """``reply.timing.sol`` for one timed run; an over-100 % memory figure points at the run's
    ``benchmark.l2_note`` when it has one."""
    nbytes = float(sol.get("bytes") or 0)
    flops = float(sol.get("flops") or 0)
    peak = sol.get("peak") or DEFAULT_PEAK
    out = {"bytes": nbytes, "flops": flops, "peak": peak, "time": "per_launch"}
    if not isinstance(median_us, (int, float)) or not median_us > 0:
        out["why"] = "the run has no median time"
        return out
    us = float(median_us)
    out["time_us"] = us
    if nbytes:
        out["achieved_gbps"] = nbytes / us / 1e3
    if flops:
        out["achieved_tflops"] = flops / us / 1e6
    if nbytes and sol.get("gbps"):
        # the caller's roof, scored even without a row
        out["roof"] = _roof(sol["gbps"], nbytes, us, {"from": "request"})
    row = row_for(gpu, gpu_type)
    if row is None:
        out["why"] = "no peak row for this GPU (status.peaks)"
        return out
    out["gpu_type"] = row.get("gpu_type")
    if row.get("published"):
        out["published"] = _basis(row["published"], "dram_gbps", peak, nbytes, flops, us)
        out["published"]["basis"] = row["published"]["basis"]
    if row.get("measured"):
        out["measured"] = _basis(row["measured"], "dram_read_gbps", peak, nbytes, flops, us)
    if row.get("spec"):
        # the contract's bandwidth, its compute at the measured max clock
        blk = dict(row["spec"], tflops=(row.get("spec_at_measured_clock") or {}).get("tflops"))
        out["spec"] = _basis(blk, "dram_gbps", peak, nbytes, flops, us)
        if flops and "why" not in out["spec"]:
            out["spec"]["clock"] = "the max SM clock measured on the board"
    # a measurement belongs to its board; another board of the model says so
    meas = row.get("measured") or {}
    mine = _board((gpu or {}).get("uuid"))
    theirs = _board((meas.get("sol_json") or {}).get("board_uuid"))
    if "measured" in out and mine and theirs and mine != theirs:
        out["measured"]["other_board"] = f"measured on {theirs}; this run ran on {mine} (the same model)"
    if nbytes and "roof" not in out:
        # the board's measured read roof, else the spec; a missing compute peak cannot move it
        for basis, key in (("measured", "dram_read_gbps"), ("spec", "dram_gbps")):
            bw = (row.get(basis) or {}).get(key)
            if isinstance(bw, (int, float)) and not isinstance(bw, bool) and bw > 0:
                out["roof"] = _roof(bw, nbytes, us, {"from": "catalog", "basis": basis})
                other = (out.get(basis) or {}).get("other_board")
                if other:
                    out["roof"]["other_board"] = other
                break
    if l2_note and any("L2" in str((out.get(k) or {}).get("over"))
                       for k in ("published", "measured", "spec", "roof")):
        out["l2"] = "the run's benchmark.l2_note says its time is not a DRAM figure"
    return out


def _board(u) -> str:
    """A board's label (roofs.board_label), whether ``u`` is its NVML UUID or the label a sol.json holds."""
    from kerneltools.climb.roofs import board_label
    return board_label(str(u or "").strip()) or ""
