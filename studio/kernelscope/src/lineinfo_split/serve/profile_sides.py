"""The ``sides`` profile preset: the counters that show whether a B200 or B300 kernel's L2 traffic
crossed between the two die sides (LOCALITY_FULL.md at tag archive-tier1-20261129 row L15).

``profile {..., preset: "sides"}`` adds ``SIDES_METRICS`` to what the profile collects, and the
reply's ``sides`` block reads them back: the L2 sectors that came over the LTC fabric (the link
between the two sides' L2 partitions), all L2 sectors, the fabric share, the far fraction, DRAM
bytes and the green context launch facts. A sides profile collects its own metric list, so its
``metric_set`` differs and profile_diff compares it only with another sides profile. ``lts__t_*aperture_peer*`` is not here, because it counts a peer GPU's
memory, not the other side of this one.
"""
from __future__ import annotations

from typing import Optional

from ..launch.refusal import refuse
from .validate import Refusal

PRESETS = ("sides",)

FABRIC_SECTORS = "lts__t_sectors_srcunit_ltcfabric.sum"
# the rollup spelling Nsight Compute 2026.4's PmSampling section uses
FABRIC_ACTIVE = "lts__ltcfabric2lts_cycles_active.sum"
L2_SECTORS = "lts__t_sectors.sum"
DRAM_READ = "dram__bytes_read.sum"
DRAM_WRITE = "dram__bytes_write.sum"
USES_GREEN_CONTEXT = "launch__uses_green_context"
LOCALITY_DOMAIN = "launch__green_context_locality_domain_id"
SM_COUNT = "launch__sm_count"
DURATION = "gpu__time_duration.sum"

SIDES_METRICS = (FABRIC_SECTORS, FABRIC_ACTIVE, L2_SECTORS, DRAM_READ, DRAM_WRITE,
                 USES_GREEN_CONTEXT, LOCALITY_DOMAIN, SM_COUNT, DURATION)

# The worker's default metric list (kernelbox ncu_run.DEFAULT_METRICS), which a metrics-mode
# profile with no 'metrics' gets and ncu.summary is read from. An explicit list replaces it, so
# the preset sends it beside its own counters; tests/test_profile_sides.py pins the copy.
WORKER_DEFAULT_METRICS = (
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    "launch__registers_per_thread",
    "launch__waves_per_multiprocessor",
    "sm__cycles_active.min",
    "sm__cycles_active.avg",
    "sm__cycles_active.max",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
)

SCOPE_NOTE = (
    "L2, fabric and DRAM counters are whole-device: under a green context (exec_side, once "
    "profile accepts it) Nsight Compute scales only metrics a context can own, such as SM and L1 "
    "ones, to the context's SMs, so these would also count any other work on the GPU")

FABRIC_NOTE = (
    "fabric_share is fabric sectors over all L2 sectors, and far_fraction is fabric sectors over "
    "the rest (fabric / (l2 - fabric)), about the share of the kernel's own L2 sectors that came "
    "from the other side. A far sector is counted at both sides' L2 slices, so a wholly far read nearly "
    "doubles all L2 sectors and its fabric_share tops out near 0.5. Measured on a B200 server on "
    "2026-11-07 (NCU base clock, each block reading 256 KiB): near, fabric_share 0.0024 and "
    "far_fraction 0.0024; placements swapped, fabric_share 0.484 and far_fraction 0.94 (not "
    "exactly 1), with the same DRAM bytes. Only reads were measured, not writes or atomics")

_NOT_COLLECTED_NOTE = (
    "ncu gave no number for these, so they are left out rather than read as zero: an Nsight "
    "Compute older than 2026.4 does not know the green context launch facts, a GPU without the "
    "LTC fabric counters reads them as n/a, and the locality domain reads N/A or Any off a "
    "green context")


def validated_preset(body: dict) -> Optional[str]:
    """The request's ``preset`` (None when absent); a name this serve does not know refuses."""
    preset = body.get("preset")
    if preset is None:
        return None
    if not isinstance(preset, str) or preset not in PRESETS:
        raise Refusal(refuse(
            400, "request", "unknown_preset",
            f"'preset' must be one of {list(PRESETS)}, not {preset!r}",
            hint='profile {name, function, preset: "sides"} collects the L2 fabric and DRAM '
                 'counters (help {topic: "sides"})'))
    return preset


def preset_metrics(base: list) -> list:
    """``base`` with the sides counters appended, each name once and ``base``'s order kept."""
    return list(dict.fromkeys([*base, *SIDES_METRICS]))


def _number(metrics: dict, name: str):
    from .profile_diff import _metric_value
    return _metric_value(metrics, name)


def sides_summary(metrics: dict) -> dict:
    """The reply's ``sides`` block from a profile's raw metrics. A counter ncu gave no number for
    is null and is named in ``not_collected``, never read as zero."""
    fabric, total = _number(metrics, FABRIC_SECTORS), _number(metrics, L2_SECTORS)
    read, write = _number(metrics, DRAM_READ), _number(metrics, DRAM_WRITE)
    own = total - fabric if fabric is not None and total is not None else None
    out = {"preset": "sides",
           "fabric_sectors": fabric,
           "l2_sectors": total,
           "fabric_share": (round(fabric / total, 6)
                            if fabric is not None and total else None),
           "far_fraction": round(fabric / own, 6) if own is not None and own > 0 else None,
           "fabric_active_cycles": _number(metrics, FABRIC_ACTIVE),
           "dram_bytes_read": read,
           "dram_bytes_write": write,
           "launch": {"uses_green_context": _number(metrics, USES_GREEN_CONTEXT),
                      "green_context_locality_domain_id": _number(metrics, LOCALITY_DOMAIN),
                      "sm_count": _number(metrics, SM_COUNT)},
           "fabric_note": FABRIC_NOTE,
           "scope_note": SCOPE_NOTE}
    missing = [m for m in SIDES_METRICS if _number(metrics, m) is None]
    if missing:
        out["not_collected"] = missing
        out["not_collected_note"] = _NOT_COLLECTED_NOTE
    if out["fabric_share"] is None:
        out["fabric_share_why"] = (
            "the fabric share needs both the fabric and the total L2 sector counts, and a total "
            "above zero" if fabric is None or total is None else "the kernel moved no L2 sectors")
    return out


def brief_line(sides: dict) -> Optional[str]:
    """The sides block as one line for the profile brief (serve/mcp_brief.py)."""
    if not isinstance(sides, dict):
        return None
    share, far = sides.get("fabric_share"), sides.get("far_fraction")
    if share is None:
        return "sides: no fabric share (" + str(sides.get("fabric_share_why")) + ")"
    read = sides.get("dram_bytes_read")
    return (f"sides: fabric {100 * share:.2f}% of L2 sectors, far_fraction "
            + (f"{far:.4f}" if far is not None else "n/a")
            + (f", DRAM read {read:.0f} B" if read is not None else ""))
