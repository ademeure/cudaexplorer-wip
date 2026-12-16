"""The code-cold prologue's record, read back: help {topic: "code_cold"} (repo:
docs/LAUNCH_PLAN.md §1.11d).

``code_cold.cuh``, beside this file, is device code a kernel pastes above itself and calls first.
It puts the kernel's code from its LEPC row on at one level of the instruction-fetch hierarchy,
inside the launch, and then probes it. Its record, a probe buffer, holds what the probe measured,
and here it becomes the reply's ``code_cold`` block, which says at which level each CTA's probe
found the code. The record's layout is the header comment of ``code_cold.cuh``; the test holds
the two to the same constants.
"""
import math
import re
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional

HEADER = Path(__file__).with_name("code_cold.cuh")


def header_text() -> str:
    """The prologue a kernel pastes (help {topic: "code_cold"} prints it whole)."""
    return HEADER.read_text()


def _defines(prefix: str) -> Dict[str, int]:
    """The header's ``#define <prefix>NAME value`` integers, by NAME: the record's constants have
    one source, the device code."""
    found = re.findall(rf"^#define {prefix}(\w+) (0x[0-9a-fA-F]+|\d+)u?l?l?(?:\s*//.*)?$",
                       header_text(), re.M)
    return {name: int(value, 0) for name, value in found}


_CC = _defines("KS_CC_")
MAGIC = _CC["MAGIC"]
HEAD = _CC["HEAD"]
#: the level names, by the number the kernel is given
LEVELS = tuple(name.lower() for name, _v in
               sorted(_defines("KS_COLD_").items(), key=lambda kv: kv[1]))
#: the record's flag names, by bit
FLAGS = {v: k[len("FLAG_"):].lower() for k, v in _CC.items() if k.startswith("FLAG_")}
PHASES = ("evict", "flush", "warm", "probe")
#: A CTA switched out during its probe: %clock64 stands still while the GPU runs another context
#: (the B200 measurements dropped such runs by it), so its wall time outruns its cycles. Its wall
#: time must pass what its cycles take at this share of the median speed, by this many ns (a
#: time slice lasts far longer, and %globaltimer may tick in microseconds).
PREEMPTED_SHARE = 0.7
PREEMPTED_MIN_NS = 5000
#: the probe's timed code ends 12 to 13 KB after the LEPC row (12.5 KB in an sm_120a build, 12.9 KB
#: in an sm_100a one), so a near or far warm of less than this leaves the probe outside what it
#: prepared; a build whose own code grew past it would go unflagged
PROBE_REACH_BYTES = 14 * 1024
DOMAIN_UNKNOWN = 0x7F

#: The first-run fetch rate, cycles per KB, of straight-line code at each level, by GPU.
#: ``match`` holds substrings of the worker's device name; a rate is classified to the nearest
#: level on a log scale. The RTX PRO 6000's are this probe's own (thread 0 of every CTA fetching
#: at once). The B200's are one warp's, except DRAM's; misses of many SMs to the same code merged in
#: those measurements, so the probe should read about the same, but no B200 has run it yet.
RATES: Dict[str, dict] = {
    "B200": {
        "match": ("B200",),
        "source": "measurements of the B200 instruction-fetch hierarchy (CUDA 13.5, 2026-11-25): "
                  "one warp's first run, and DRAM's rate when all 148 SMs fetch at once",
        "levels": {"l1i": 64, "l15": 160, "near_l2": 368, "far_l2": 626, "dram": 895},
    },
    "RTX-PRO-6000": {
        "match": ("RTX PRO 6000",),
        "source": "code_cold.cuh's probe on an RTX PRO 6000 Blackwell Workstation Edition (sm_120a, "
                  "188 CTAs, 2026-11-25): icache is the probe's prefetched lead-in, l2 the code "
                  "after loads of every sector, a bulk prefetch or the previous launch, dram the "
                  "code after the flush",
        "levels": {"icache": 73, "l2": 255, "dram": 720},
    },
}

#: what a prepared level reads as on a GPU whose table has no such level (one die: no near or far)
_ONE_DIE = {"near_l2": "l2", "far_l2": "l2"}


def rates_for(gpu_type: Optional[str], device_name: Optional[str] = None) -> Optional[dict]:
    """The rate table of the GPU the record came from: by the worker's device name when it names
    one (a gpu_type can run on another board), else by the request's gpu_type; None for a GPU
    nobody measured."""
    if device_name:
        for key, table in RATES.items():
            if any(m in device_name for m in table["match"]):
                return {"gpu": key, **table}
        return None
    if gpu_type in RATES:
        return {"gpu": gpu_type, **RATES[gpu_type]}
    return None


def _classify(rate: float, levels: Dict[str, int]) -> str:
    return min(levels, key=lambda k: abs(math.log(rate / levels[k])))


def _quantiles(xs: List[float]) -> dict:
    return {"min": round(min(xs), 1), "median": round(median(xs), 1), "max": round(max(xs), 1)}


def _u64s(values) -> Optional[List[int]]:
    try:
        return [int(v) & 0xFFFFFFFFFFFFFFFF for v in values]
    except (TypeError, ValueError, OverflowError):
        return None


def decode(values, gpu_type: Optional[str] = None,
           device_name: Optional[str] = None) -> Optional[dict]:
    """The ``code_cold`` block of one record (a probe buffer's values), or None when the values are
    not a version 1 record. It never raises on what a buffer holds."""
    if hasattr(values, "tolist"):  # a numpy array, as an .h5 read gives
        values = values.tolist()
    if not isinstance(values, (list, tuple)):
        return None
    words = _u64s(values[:HEAD])
    if words is None or len(words) < HEAD or words[0] != MAGIC:
        return None
    lvl = words[2] & 0xFFFFFFFF
    flags = [name for bit, name in FLAGS.items() if (words[2] >> 32) & bit]
    ncta = words[8]
    level = LEVELS[lvl] if lvl < len(LEVELS) else f"unknown ({lvl})"
    probe_bytes = words[7] & 0xFFFFFFFF
    if level in ("near_l2", "far_l2") and 0 < words[4] < PROBE_REACH_BYTES:
        flags.append("probe_outside")
    out = {"level": level, "ctas": ncta,
           "code": {"address": hex(words[3]), "bytes": words[4]},
           "flush_bytes": words[5], "evict_bytes": words[6],
           "probe_bytes": probe_bytes,
           "phases_us": {p: round((words[10 + i] - words[9 + i]) / 1000.0, 2)
                         for i, p in enumerate(PHASES)}}
    rows = []
    vals = _u64s(values[HEAD:HEAD + 2 * ncta]) or []
    for c in range(len(vals) // 2):
        w0, w1 = vals[2 * c], vals[2 * c + 1]
        if w0 >> 63 and w0 & 0xFFFFFFFF:
            rows.append({"cta": c, "smid": (w0 >> 32) & 0xFFFF, "domain": (w0 >> 48) & 0x7F,
                         "cycles": w0 & 0xFFFFFFFF, "ns": w1 & 0xFFFFFFFF})
    out["probed"] = len(rows)
    if len(rows) < ncta:
        flags.append("ctas_unprobed")
    # the rates assume one CTA per SM: a CTA can find code its SM's other CTA fetched
    shared = len(rows) - len({r["smid"] for r in rows})
    if shared:
        flags.append("ctas_share_sms")
        out["ctas_sharing_an_sm"] = shared
    if flags:
        out["flags"] = flags
    if not rows or not probe_bytes:
        out["reached"] = None
        out["note"] = "no CTA's probe came back, so the record says nothing about the code's level"
        return out
    timed = [r["cycles"] / r["ns"] for r in rows if r["ns"]]
    speed = median(timed) if timed else None
    kept = [r for r in rows if speed is None or
            r["ns"] <= r["cycles"] / (PREEMPTED_SHARE * speed) + PREEMPTED_MIN_NS]
    if len(kept) < len(rows):
        out["preempted"] = len(rows) - len(kept)
    per_kb = 1024.0 / probe_bytes
    out["cycles_per_kb"] = _quantiles([r["cycles"] * per_kb for r in kept])
    table = rates_for(gpu_type, device_name)
    if table is None:
        out["reached"] = None
        out["note"] = (f"no measured fetch rates for {device_name or gpu_type or 'this GPU'}, so "
                       f"cycles_per_kb is not named a level (measured: {', '.join(RATES)})")
        return out
    states: Dict[str, int] = {}
    by_domain: Dict[str, Dict[str, int]] = {}
    for r in kept:
        s = _classify(r["cycles"] * per_kb, table["levels"])
        states[s] = states.get(s, 0) + 1
        if r["domain"] != DOMAIN_UNKNOWN:
            d = by_domain.setdefault(str(r["domain"]), {})
            d[s] = d.get(s, 0) + 1
    out["states"] = states
    if by_domain:
        out["by_domain"] = by_domain
    out["reached"] = max(states, key=states.get)
    out["rates"] = {"gpu": table["gpu"], "cycles_per_kb": table["levels"],
                    "source": table["source"]}
    want = level if level in table["levels"] else _ONE_DIE.get(level)
    if want in table["levels"]:
        # every CTA probed and found the code there, and nothing went wrong in the preparation
        out["as_asked"] = states.get(want, 0) == len(kept) and not flags
        notes = []
        if want != level:
            notes.append(f"{table['gpu']} has one die, so {level} reads as {want}")
        if states.get(want, 0) < len(kept):
            notes.append(f"asked for {level}, and {len(kept) - states.get(want, 0)} of {len(kept)} "
                         "CTAs' probes found the code at another level (states)")
        if flags:
            notes.append(f"the record's flags ({', '.join(flags)}) leave the preparation unproven")
        if notes:
            out["note"] = "; ".join(notes)
    return out


def block(outputs, probe_names, gpu_type: Optional[str] = None,
          device_name: Optional[str] = None) -> Optional[dict]:
    """The reply's ``code_cold``: the first probe buffer among a side's output rows
    (``run_side_payload``) that holds a record, decoded, with its buffer's name; else None."""
    names = set(probe_names or ())
    for o in outputs or []:
        if isinstance(o, dict) and o.get("name") in names and o.get("elem") in ("u64", "i64"):
            got = decode(o.get("values"), gpu_type, device_name)
            if got is not None:
                return {"buffer": o["name"], **got}
    return None
