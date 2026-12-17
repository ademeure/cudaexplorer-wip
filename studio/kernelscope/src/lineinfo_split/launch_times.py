"""A timed run's per-launch times, from the run_cubin@1 benchmark block that a plan's
``bench.launch_times`` asked for: ``benchmark.samples`` (the timed samples, each a sample's GPU
time over its launches) and ``benchmark.warmup_samples`` (each warm-up launch timed alone, from
a KernelBox server that times them). Both are KernelBox's packed form, int32 ns in launch order,
zlib then base64, keeping every ``stride``-th of ``total`` when there were more than its cap.
This module turns them into plain microseconds for the run reply, which the Timing tab draws
and offers as a CSV. Nothing here asks for anything: with launch_times off the block is absent.
"""
from __future__ import annotations

import base64
import binascii
import struct
import zlib
from typing import Optional

# the packed form's fixed fields (KernelBox _bench_format._SAMPLES_HEAD and _SAMPLES_WIRE)
_HEAD = {"unit": "ns", "per": "launch", "order": "launch", "encoding": "zlib+b64", "dtype": "<i4"}


def decode(packed) -> Optional[dict]:
    """``{"us": [...], "stride", "total"}`` from one packed block, or None for anything that is
    not exactly that form (another unit, encoding or dtype, a count that does not match)."""
    if not isinstance(packed, dict) or any(packed.get(k) != v for k, v in _HEAD.items()):
        return None
    count, total, stride = packed.get("count"), packed.get("total"), packed.get("stride")
    if not all(type(x) is int and x >= 0 for x in (count, total, stride)) or stride < 1:
        return None
    try:
        raw = zlib.decompress(base64.b64decode(packed.get("data") or "", validate=True))
    except (binascii.Error, zlib.error, ValueError, TypeError):
        return None
    if len(raw) != 4 * count or count != -(-total // stride):
        return None
    return {"us": [ns / 1000.0 for ns in struct.unpack(f"<{count}i", raw)],
            "stride": stride, "total": total}


def block(benchmark) -> Optional[dict]:
    """The run reply's ``timing.launch_times`` from its benchmark block, or None when the run
    recorded none. ``timed`` holds each timed sample's time per launch (a sample of N chained
    launches is their GPU time over N), ``warmup`` each warm-up launch's own time (absent from a
    server that does not time them); ``timed_stride`` > 1 says only every stride-th sample is
    kept, of ``timed_total``."""
    if not isinstance(benchmark, dict):
        return None
    timed = decode(benchmark.get("samples"))
    if timed is None:
        return None
    out = {"unit": "us", "timed": timed["us"], "timed_total": timed["total"],
           "timed_stride": timed["stride"],
           "launches_per_sample": benchmark.get("launches_per_sample") or 1}
    warm = decode(benchmark.get("warmup_samples"))
    if warm is not None:
        out["warmup"] = warm["us"]
        out["warmup_total"] = warm["total"]
        out["warmup_stride"] = warm["stride"]
    return out



#: what an agent does when a failed check took the per-launch times with the median
WITHHELD_HINT = ("the per-launch times went with the median: KernelBox keeps no time of a run "
                 "whose check failed. For a shape whose state or inputs change every launch, list "
                 "the outputs that change in the plan's probes = [...] (the check skips probes, "
                 "so the times stand, unchecked) and check their values in a separate run; "
                 "get_page /benchmark/verify names the output that failed")


def note_withheld(bench, timing) -> None:
    """``timing.launch_times`` = ``{withheld, hint}`` when the run's wire bench asked for every
    launch's time (``samples``) and the timing was withheld, so the reply says the per-launch
    times are gone too and how to get them (an agent study met it on a varying-input shape)."""
    if not isinstance(bench, dict) or not isinstance(timing, dict) or not bench.get("samples"):
        return
    why = timing.get("timing_withheld")
    if "launch_times" in timing or not isinstance(why, str) or not why:
        return
    timing["launch_times"] = {"withheld": why, "hint": WITHHELD_HINT}
