"""Phased timing's one definition.

A timed run_cubin@1 item asks for phased timing with ``benchmark.phased``: a settle phase
(``pre_ms``), the idle warm-up (``idle_ms``, the idle kernel of :mod:`kerneltools.gpu_state`), the
measured phase cut into intervals (``measure_ms``, ``interval_ms``) and a cool-down tail
(``post_ms``). This module owns what KernelBox, KernelScope and the browser must agree on, so
none of them keeps its own copy of a name, a bound or a default:

- the settings (:data:`KEYS`, :data:`LIMITS`), the schema a server exports (:func:`schema`) and
  the validator (:func:`validate`), which a client can run against the bounds a server advertises;
- the benchmark keys a phased item refuses (:data:`REFUSED`, :data:`L2_STARTS`) and the one check
  that both apps' bench validators call (:func:`check_bench`);
- the decoders of the result block ``benchmark.phased`` (:func:`decode`), of the raw power series
  (:func:`decode_raw`) and of the artifact that holds a call's raw series
  (:func:`decode_artifact_item`);
- the comparability key of a run's settings (:func:`subject`), from the settings a server
  echoed;
- the compact summary a reply and a run record carry in place of the result block
  (:func:`compact`), which :func:`decode` refuses, so nothing reads it as a whole block.

The ``benchmark.power`` request and summary belong to :mod:`kerneltools.power`.

A phased item's classic statistics (filled in by KernelBox from milestone M3 on) keep their names
with these meanings: ``iters`` is 1, because the run is one observation; ``variance_ms2`` and
``mean_ci95_ms`` are 0.0; ``cv`` is the intervals' coefficient of variation, a spread within the run
that a noise rule may double and never divides by a count; ``median_ms``, ``min_ms`` and ``max_ms``
are over the intervals' time per launch; ``mean_ms`` is the measured phase's GPU time over its
launches; ``launches_per_sample`` is the measured phase's launches. ``benchmark.samples`` stays
empty, and the per-interval statistics are in ``benchmark.phased.measured`` and ``intervals``.

It uses the standard library and :mod:`kerneltools.gpu_state` only, and importing it only defines
things. Its errors are :class:`PhasedError`, a ValueError that names the key, its bound and the
value. The raw decoders raise a plain ValueError, in the words KernelBox used before
:func:`decode_raw` moved here.
"""
from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from kerneltools import gpu_state

__all__ = [
    "ARTIFACT_KIND", "CAPABILITY", "DEFAULTS", "KEYS", "KEY_NAMES", "L2_STARTS", "LIMITS",
    "PHASE_KEYS", "PhasedError", "PhasedKey", "RAW_ENCODING", "RAW_KINDS", "RAW_KIND_V1",
    "RAW_KIND_V2", "REFUSED", "REQUEST_KEY", "SCHEMA", "MAX_PHASE_MS", "MAX_PHASE_FLOOR_MS",
    "NO_PHASE_UNDER_CAP", "check_bench", "decode",
    "decode_artifact_item", "decode_raw", "schema", "subject", "validate",
    "COMPACT_KEY", "compact", "is_compact", "QUIET_REASONS",
]

#: the settings schema and the result block's version
SCHEMA = "kbox-phased@1"
#: the key of a run_cubin@1 item's ``benchmark`` block that asks for phased timing
REQUEST_KEY = "phased"
#: the server_status capability of a KernelBox whose GPU worker runs phased items
CAPABILITY = "run_cubin_phased_timing"
#: the NVML clocks-event reasons that do not slow the clocks under the timed launches (the GPU
#: idling, the application clocks being set, the display clock): the power sampler's flat
#: ``throttle`` leaves them out, and a compact phase keeps them apart (``throttle_quiet``)
QUIET_REASONS = ("gpu_idle", "applications_clocks", "display_clocks")


@dataclass(frozen=True, slots=True)
class PhasedKey:
    """One setting, an integer number of milliseconds from ``min`` to ``max``.
    ``zero_or_at_least``: 0 is allowed, and any other value is at least this.
    ``at_most``: the key whose value bounds this one."""
    name: str
    min: int
    max: int
    default: int
    zero_or_at_least: int | None = None
    at_most: str | None = None


# The defaults are a quick Power press (M5's 2000 ms measured phase made the default far
# too costly), not M5's most exact ones (design section 13.5, "As built in M5b: the defaults", and
# studio/kernelbox/docs/BENCH_POWER.md for the numbers per GPU). measure 500 ms keeps M5's fixed start
# transient of about 7 to 10 ms to roughly 2 % of mean power, where M5's 2000 ms was the only length whose
# doubling moved nothing; a person who needs that raises it in the plan. idle 1 ms was M5's shortest
# warm-up that met every CV target. pre_ms is a cap that ends once power and temperature settle (610 ms
# at M5's median), so it stays 1000. post_ms is 100, half its old guess, since no check reads it yet. One
# set serves every GPU, so defaults_by_gpu stays empty, and the interval keeps 50 ms (section 13.6).
KEYS = (
    PhasedKey("pre_ms", 0, 10_000, 1000),
    # 0 skips the idle warm-up; otherwise the idle kernel's own bounds
    PhasedKey("idle_ms", 0, gpu_state.MAX_MS, 1, zero_or_at_least=gpu_state.MIN_MS),
    PhasedKey("measure_ms", 1, 10_000, 500),
    # 0 makes the measured phase one interval
    PhasedKey("interval_ms", 0, 10_000, 50, zero_or_at_least=5, at_most="measure_ms"),
    PhasedKey("post_ms", 0, 10_000, 100),
)
KEY_NAMES = tuple(k.name for k in KEYS)
DEFAULTS = MappingProxyType({k.name: k.default for k in KEYS})
#: the keys whose sum is a phased item's length, which ``max_total_ms`` bounds
PHASE_KEYS = ("pre_ms", "idle_ms", "measure_ms", "post_ms")
LIMITS = MappingProxyType({"max_intervals": 2000, "max_total_ms": 20_000})
# An owner's cap on every phase at once, for a box whose one GPU many people share (Power
# was far too long on a shared GPU box, and still too long at 0.9 s a press). Under it a Power run is a quick
# estimate, the measured phase alone: schema() gives pre_ms and post_ms a max and default of 0, so there is
# no settle wait and no cool-down, and lowers every other key's max and default to at most the cap. A settle
# wait of a few hundred ms could not see the board settle, which took 610 ms at the median
# (studio/kernelbox/docs/BENCH_POWER.md), so KernelBox then judges no settle, takes no idle baseline and
# shows nothing that depends on them. The schema's limits carry the cap
# under this name, so a client knows the server's phases are capped. A schema without the cap has no such
# limit, and an older client ignores a limit it does not know.
#: the limit that caps every phased key's max and default (KernelBox's phased_max_phase_ms)
MAX_PHASE_MS = "max_phase_ms"
#: the least that cap may be: the power driver gives one sample every 20 ms, so a measured phase under 50 ms
#: holds about two samples, too few for a mean
MAX_PHASE_FLOOR_MS = 50
#: the phases a capped schema leaves out (max and default 0), and what each would have done
NO_PHASE_UNDER_CAP = MappingProxyType({"pre_ms": "settle wait", "post_ms": "cool-down"})

_PER_SAMPLE_PREP = ("it names an L2 preparation before each timed sample, and a phased item's "
                    "launches run back to back with none")
_PILOT = "the pilot in setup sets the launches per interval"
_NEEDS_REFRESH = "they need refresh_inputs, which phased timing refuses"
#: the benchmark keys a phased item cannot honour, each with its reason (design section 5.3)
REFUSED = MappingProxyType({
    "benchtime": "the measured phase's length is phased.measure_ms, and its samples are the "
                 "intervals",
    "launches": _PILOT,
    "launch_window_us": _PILOT,
    "l2_mode": _PER_SAMPLE_PREP,
    "l2_flush": _PER_SAMPLE_PREP,
    "l2_dirty": _PER_SAMPLE_PREP,
    "l2_read_only": _PER_SAMPLE_PREP,
    "wall_time": "a wall-clock time per sample needs a host wait per sample, and the intervals "
                 "run back to back",
    "refresh_inputs": "inputs cannot be staged again between back-to-back launches, so they are "
                      "staged once in setup",
    "verify_sample": "it checks outputs between timed samples, and the intervals run back to "
                     "back with no pause",
    "samples": "the interval table holds each interval's time per launch; samples are "
               "independent draws, and intervals are not",
    "poison_outputs": _NEEDS_REFRESH,
    "inputs_unchanged": _NEEDS_REFRESH,
})
#: the l2_start states a phased item can give: back-to-back launches carry the L2 over from
#: setup's warm-up and pilot launches
L2_STARTS = ("warm",)

#: the raw power series: ``@1`` for an unphased item, ``@2`` for a phased one (Appendix A.3)
RAW_KIND_V1 = "bench_power_raw@1"
RAW_KIND_V2 = "bench_power_raw@2"
RAW_KINDS = (RAW_KIND_V1, RAW_KIND_V2)
RAW_ENCODING = "zlib+b64"
#: the kind of the KernelBox artifact that holds the raw series of one call's items
ARTIFACT_KIND = "bench_power_raw"

_KEY_BY_NAME = {k.name: k for k in KEYS}
# a result block's required parts, and the optional ones a decode reads as None when absent
_REQUIRED = ("schema", "settings", "phases", "measured")
# ``dev`` is a dev server's echo of benchmark.phased_dev (its knobs and test hooks): a run that
# used a hook must never pass for a clean one, so the decoder keeps it
_OPTIONAL = ("starvation", "alignment", "conditions", "data", "raw", "dev")
# interval columns whose cells map a sensor column's name to that cell's own provenance field
_CELL_PROVENANCE = ("t_sample", "age_ms", "unchanged_since")
# an integrated interval column, and the columns beside it that hold its sample count and the share
# of its span the samples cover (Appendix A.2); the energy comes from the same driver samples as
# the power, so it shares their count and cover
_COUNT_COVER = {"power_w": ("power_n", "power_cover"), "energy_j": ("power_n", "power_cover"),
                "sm_mhz_mean": ("sm_mhz_n", "sm_mhz_cover")}
# the point-value sensor columns of Appendix A.2, each a reading at an interval's edge
_POINT_COLUMNS = ("sm_mhz_start", "sm_mhz_end", "mem_mhz_start", "mem_mhz_end", "temp_c_start",
                  "temp_c_end", "pstate_start")
# what §12 requires of a value that holds a number: a point value its source and age, an
# integrated value its source, support, sample count and cover
_REQUIRED_POINT = ("src", "age_ms")
_REQUIRED_INTEGRATED = ("src", "support_ms", "n", "cover")


class PhasedError(ValueError):
    """A phased setting, schema or result that this module refuses; the message says which and
    why."""


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _short(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:200]


# ── the settings ─────────────────────────────────────────────────────


def schema(limits: Mapping | None = None) -> dict:
    """The settings schema as a server exports it (Appendix A.1), a fresh JSON-ready dict.
    ``limits`` maps a key's name to the max this server enforces instead, or a :data:`LIMITS`
    name to its value, so a dev deploy that lifts a bound exports the bound it really enforces.
    :data:`MAX_PHASE_MS` in it caps every key's max and default at once, over any lifted max, gives
    the keys of :data:`NO_PHASE_UNDER_CAP` a max and default of 0, and the exported limits then
    carry it; without it the schema is the uncapped one, unchanged."""
    lifted = _checked_limits(limits)
    cap = lifted.pop(MAX_PHASE_MS, None)
    keys = {}
    for k in KEYS:
        top, default = lifted.get(k.name, k.max), k.default
        if cap is not None:
            top = 0 if k.name in NO_PHASE_UNDER_CAP else min(top, cap)
            default = min(default, top)
        entry = {"type": "int", "unit": "ms", "min": k.min, "max": top, "default": default}
        if k.zero_or_at_least is not None:
            entry["zero_or_at_least"] = k.zero_or_at_least
        if k.at_most is not None:
            entry["at_most"] = k.at_most
        keys[k.name] = entry
    out_limits = {name: lifted.get(name, v) for name, v in LIMITS.items()}
    if cap is not None:
        out_limits[MAX_PHASE_MS] = cap
    # defaults_by_gpu is empty, because M5's checks on B200 and B300 passed around the flat
    # defaults; a GPU whose check failed would get its own row, keyed by GPU type
    return {"schema": SCHEMA, "keys": keys, "limits": out_limits,
            "defaults_by_gpu": {},
            "refuses": dict(REFUSED), "l2_start": list(L2_STARTS)}


def _checked_limits(limits) -> dict:
    if limits is None:
        return {}
    if not isinstance(limits, Mapping):
        raise PhasedError("limits must map a phased key or a limit to its new bound, got "
                          f"{limits!r:.60}")
    out = {}
    for name, v in limits.items():
        if name in _KEY_BY_NAME:
            # a max under the default would refuse the defaults themselves
            floor = _KEY_BY_NAME[name].default
        elif name in LIMITS:
            floor = 1
        elif name == MAX_PHASE_MS:
            floor = MAX_PHASE_FLOOR_MS
        else:
            raise PhasedError(f"limits names {name!r}, which is neither a phased key "
                              f"({', '.join(KEY_NAMES)}) nor a limit "
                              f"({', '.join((*LIMITS, MAX_PHASE_MS))})")
        if not _is_int(v) or v < floor:
            raise PhasedError(f"limits.{name} must be an integer of at least {floor}, "
                              f"got {v!r:.40}")
        out[name] = v
    return out


@dataclass(frozen=True, slots=True)
class _Spec:
    """A schema's parts, checked: what :func:`validate` and :func:`check_bench` read."""
    keys: dict
    limits: dict
    refuses: dict
    l2_starts: tuple


def _spec_parts(spec) -> _Spec:
    """``spec`` checked against this module's schema version and shape. A server's schema is
    data, so a malformed one is refused rather than read in part."""
    if not isinstance(spec, Mapping) or spec.get("schema") != SCHEMA:
        got = spec.get("schema") if isinstance(spec, Mapping) else type(spec).__name__
        raise PhasedError(f"the phased timing schema is {got!r:.60}, and this client reads "
                          f"{SCHEMA} only: update the client or the KernelBox server")
    keys, limits = spec.get("keys"), spec.get("limits")
    refuses, l2 = spec.get("refuses"), spec.get("l2_start")
    if not (isinstance(keys, Mapping) and keys and isinstance(limits, Mapping)
            and all(_is_int(v) for v in limits.values()) and isinstance(refuses, Mapping)
            and isinstance(l2, list) and all(isinstance(s, str) for s in l2)):
        raise PhasedError(f"the {SCHEMA} schema is malformed: it needs keys, limits (integers), "
                          "refuses and l2_start (a list)")
    for name, k in keys.items():
        if not (isinstance(k, Mapping) and all(_is_int(k.get(f)) for f in ("min", "max", "default"))
                and (k.get("zero_or_at_least") is None or _is_int(k["zero_or_at_least"]))
                and (k.get("at_most") is None or k["at_most"] in keys)):
            raise PhasedError(f"the {SCHEMA} schema's key {name!r} is malformed: it needs "
                              "integer min, max and default, and an at_most that names a key")
    return _Spec(dict(keys), dict(limits), {str(k): str(v) for k, v in refuses.items()},
                 tuple(l2))


def _bound_words(k: Mapping) -> str:
    if k["min"] == k["max"]:
        return f"{k['max']} ms"
    if k.get("zero_or_at_least") is not None:
        return f"0, or from {k['zero_or_at_least']} to {k['max']} ms"
    return f"from {k['min']} to {k['max']} ms"


def _cap_words(name: str, k: Mapping, cap) -> str:
    """Why a value over ``k``'s max is refused when the server caps each phase at ``cap`` ms, or ""
    when the cap is not what set that max."""
    if cap is None:
        return ""
    if name in NO_PHASE_UNDER_CAP and k["max"] == 0:
        return (f": this server caps each phase at {cap} ms, so it runs no settle wait and no "
                "cool-down")
    return f": this server caps each phase at {cap} ms" if k["max"] == cap else ""


def _checked_value(v, k: Mapping, where: str, over: str = "") -> int:
    """``v`` checked against key ``k``; ``over`` is appended to the refusal of a value over the max."""
    if not _is_int(v):
        raise PhasedError(f"{where} must be an integer number of milliseconds, got {v!r:.40}")
    floor = k.get("zero_or_at_least")
    if not k["min"] <= v <= k["max"] or (floor is not None and v != 0 and v < floor):
        raise PhasedError(f"{where} must be {_bound_words(k)}, got {v}"
                          + (over if v > k["max"] else ""))
    return v


def validate(value, *, spec: Mapping | None = None, label: str = "benchmark.phased") -> dict:
    """The settings ``value`` asks for, with every key filled from the defaults. True means the
    defaults, and an object is checked key by key against ``spec`` (default :func:`schema`), the
    schema a server advertises, so a client refuses what that server would. Raises PhasedError,
    naming the key, its bound and the value."""
    parts = _spec_parts(schema() if spec is None else spec)
    keys, limits = parts.keys, parts.limits
    if value is True:
        asked = {}
    elif isinstance(value, Mapping):
        asked = dict(value)
    else:
        raise PhasedError(f"{label} must be true (the server's defaults) or an object of "
                          f"{', '.join(keys)} (integer ms), got {value!r:.40}; leave it out "
                          "for an unphased run")
    unknown = sorted(str(k) for k in asked if k not in keys)
    if unknown:
        raise PhasedError(f"{label} has unknown key(s) {unknown}; it takes {list(keys)}")
    phase_cap = limits.get(MAX_PHASE_MS)
    out = {name: _checked_value(asked.get(name, k["default"]), k, f"{label}.{name}",
                                _cap_words(name, k, phase_cap))
           for name, k in keys.items()}
    for name, k in keys.items():
        other = k.get("at_most")
        if other is not None and out[name] > out[other]:
            raise PhasedError(f"{label}.{name} must be at most {other} ({out[other]} ms), "
                              f"got {out[name]}")
    measure, interval = out.get("measure_ms"), out.get("interval_ms")
    cap = limits.get("max_intervals")
    if measure is not None and interval and cap is not None and measure > cap * interval:
        raise PhasedError(
            f"{label}: measure_ms {measure} over interval_ms {interval} is "
            f"{measure / interval:g} intervals, and a phased item has at most {cap}: raise "
            f"interval_ms to at least {math.ceil(measure / cap)} or shorten measure_ms")
    total = sum(out[n] for n in PHASE_KEYS if n in out)
    total_cap = limits.get("max_total_ms")
    if total_cap is not None and total > total_cap:
        raise PhasedError(f"{label}: the phases add up to {total} ms ({' + '.join(PHASE_KEYS)}), "
                          f"and a phased item takes at most {total_cap} ms")
    return out


def check_bench(bench, *, spec: Mapping | None = None, label: str = "benchmark") -> dict | None:
    """Phased timing's rules for a whole benchmark block, the one check both apps' bench
    validators call. None for a block without ``phased``. Otherwise each key a phased item
    refuses is refused with its reason, ``l2_start`` must be one the phased loop gives, and the
    settings are validated (:func:`validate`) and returned."""
    if not isinstance(bench, Mapping) or REQUEST_KEY not in bench:
        return None
    parts = _spec_parts(schema() if spec is None else spec)
    hits = [k for k in parts.refuses if k in bench]
    if hits:
        raise PhasedError("; ".join(f"{label}.{k} cannot go with {label}.{REQUEST_KEY}: "
                                    f"{parts.refuses[k]}" for k in hits))
    if "l2_start" in bench and bench["l2_start"] not in parts.l2_starts:
        raise PhasedError(
            f"{label}.l2_start must be one of {list(parts.l2_starts)} under {label}."
            f"{REQUEST_KEY}, got {bench['l2_start']!r:.40}: the measured launches run back to "
            "back with the L2 carried over from setup's warm-up and pilot launches")
    return validate(bench[REQUEST_KEY], spec=spec, label=f"{label}.{REQUEST_KEY}")


def subject(settings) -> str:
    """A run's phased settings as one canonical short string, the key that keeps runs timed
    under different settings apart (design section 8.3): ``"off"`` for None or false (an
    unphased run), else every key in :data:`KEY_NAMES` order and any other key after them,
    sorted. ``settings`` are the ones the server echoed (``benchmark.phased.settings``), never a
    request: a missing key is refused rather than filled from this module's defaults, because
    a dev server and per-GPU defaults may differ from them."""
    if settings is None or settings is False:
        return "off"
    if not isinstance(settings, Mapping):
        raise PhasedError("phased settings must be the object a server echoed "
                          f"(benchmark.phased.settings), or None, got {settings!r:.40}")
    missing = [k for k in KEY_NAMES if not _is_int(settings.get(k))]
    if missing:
        raise PhasedError(f"phased settings lack an integer {', '.join(missing)}; a subject is "
                          "built from the settings a server echoed, which name every key")
    names = list(KEY_NAMES) + sorted(str(k) for k in settings if k not in DEFAULTS)
    return "phased " + ",".join(
        f"{n}={settings[n] if _is_int(settings[n]) else json.dumps(settings[n], sort_keys=True, default=repr)}"
        for n in names)


# ── the compact summary ──────────────────────────────────────────────

#: the key that marks a compact summary (:func:`compact`), whose value is the schema it came from
COMPACT_KEY = "compact"
# the throttle reasons a compact phase keeps, the largest shares first
_COMPACT_THROTTLE_TOP = 3


def _v(value):
    """A value object's ``v``, or a plain number as it is, or None."""
    if isinstance(value, Mapping):
        value = value.get("v")
    return value if isinstance(value, (int, float, str)) and not isinstance(value, bool) \
        else None


def _polled(polls) -> bool:
    n = _v(polls)
    return isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0


def _compact_phase(p: Mapping) -> dict:
    s = p.get("summary") if isinstance(p.get("summary"), Mapping) else {}
    power = s.get("power") if isinstance(s.get("power"), Mapping) else {}
    energy = s.get("energy") if isinstance(s.get("energy"), Mapping) else {}
    sm = s.get("sm_mhz") if isinstance(s.get("sm_mhz"), Mapping) else {}
    temp = s.get("temp_c") if isinstance(s.get("temp_c"), Mapping) else {}
    thr = s.get("throttle") if isinstance(s.get("throttle"), Mapping) else {}
    shares = thr.get("shares") if isinstance(thr.get("shares"), Mapping) else {}
    seen = sorted(((str(k), v) for k, v in shares.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0),
                  key=lambda kv: -kv[1])
    # the reasons that slow the clocks are the throttle; the quiet ones go apart, before the cut,
    # so they never crowd a slowing reason out
    slowing = [kv for kv in seen if kv[0] not in QUIET_REASONS]
    top = slowing[:_COMPACT_THROTTLE_TOP]
    quiet = [kv for kv in seen if kv[0] in QUIET_REASONS]
    ms = p.get("ms") if p.get("ms") is not None else p.get("achieved_ms")
    out = {"name": p.get("name"), "ms": _v(ms), "mean_w": _v(power.get("mean_w")),
           "max_w": _v(power.get("max_w")), "energy_j": _v(energy.get("j")),
           "sm_mhz": [_v(sm.get("start")), _v(sm.get("end"))],
           # the time-weighted mean over the phase, which the thermal check compares
           # (kerneltools.power.thermal_rule)
           "sm_mhz_mean": _v(sm.get("mean")),
           "temp_c": [_v(temp.get("start")), _v(temp.get("end"))]}
    epl = s.get("energy_per_launch_mj")
    if isinstance(epl, Mapping):
        out["energy_per_launch_mj"] = {k: _v(epl.get(k)) for k in ("board", "above_idle")}
    if top:
        out["throttle"] = dict(top)
        if len(slowing) > len(top):
            # more reasons slowed the clocks than the summary keeps: each one left out had a share
            # of at most the smallest kept, so a reader never takes it for 0
            out["throttle_cut"] = top[-1][1]
    elif isinstance(thr.get("shares"), Mapping) and _polled(thr.get("polls")):
        # polled, and no reason set: an empty map, so a reader tells "none" from "not read"
        # (no key)
        out["throttle"] = {}
    if quiet:
        out["throttle_quiet"] = dict(quiet)
    if isinstance(p.get("settled"), bool):
        out["settled"] = p["settled"]
    if isinstance(p.get("warm"), bool):
        # pre started more than 3 C above the baseline's temperature (§13.5 as amended for M5),
        # a label that leaves a run settled
        out["warm"] = p["warm"]
    return out


def compact(block) -> dict:
    """A ``benchmark.phased`` result block's compact summary, small enough for every reply and
    run record (KernelScope keeps the interval table apart): ``{"compact": SCHEMA}``, the
    settings, ``measured`` without the pilot's chains, the flags or any rule's words, one entry
    per phase (its name and length, mean and max W, energy, SM clock and temperature at its
    start and end, the time-weighted mean SM clock (``sm_mhz_mean``), energy per launch where it
    ran launches, the largest throttle shares, and whether pre settled and whether it started
    ``warm``; ``throttle`` holds the reasons that slow the clocks, ``{}`` when the reasons were
    polled and none of those was set, and is absent when they were not read, ``throttle_cut`` the
    smallest share kept when more slowing reasons were set than it keeps, and ``throttle_quiet``
    the :data:`QUIET_REASONS` seen), each value object reduced to its ``v``, and ``flags``, the
    list of the flags raised. A block whose measured phase a dev server timed with side markers
    (M5b's boundary arm) adds ``boundary``: ``"side_marker"``, and an event-timed block's
    summary has no such key. A block that is not a result (an ``unavailable`` one, or a compact
    summary already) is refused, as :func:`decode` refuses it. Raises PhasedError."""
    if isinstance(block, Mapping) and COMPACT_KEY in block:
        return copy.deepcopy(dict(block))
    full = decode({k: v for k, v in block.items() if k != "intervals"}
                  if isinstance(block, Mapping) else block)
    measured = {}
    for k, v in full["measured"].items():
        if k in ("pilot", "flags"):
            continue
        if isinstance(v, Mapping):
            # numbers, flags and nulls only: a rule's words or a source's name stay in the block
            v = {kk: vv for kk, vv in v.items() if not isinstance(vv, (str, Mapping, list))}
        elif isinstance(v, (list, str)):
            continue
        measured[k] = v
    flags = full["measured"].get("flags")
    out = {COMPACT_KEY: SCHEMA, "settings": full["settings"], "measured": measured,
           "phases": [_compact_phase(p) for p in full["phases"]],
           "flags": [str(f) for f in flags] if isinstance(flags, list) else []}
    # a dev server's side-marker boundary timer (M5b's A/B arm) is named, so its runs are never
    # read as event-timed ones; an event-timed run's summary is unchanged
    if full["measured"].get("boundary") == "side_marker":
        out["boundary"] = "side_marker"
    return out


def is_compact(block) -> bool:
    """Whether ``block`` is a :func:`compact` summary rather than a result block."""
    return isinstance(block, Mapping) and block.get(COMPACT_KEY) == SCHEMA


# ── the results ──────────────────────────────────────────────────────


def decode(block) -> dict:
    """A ``benchmark.phased`` result block (Appendix A.2) as a plain dict holding the same data.
    ``intervals`` becomes one dict per row, keyed by column, in which every sensor cell is a value
    object of design section 7.3 (``v``, ``src``, ``t_sample``, ``age_ms``, ``support_ms``,
    ``lag_ms``, ``basis``, and ``unchanged_since`` where it applies), resolved from the column's
    ``column_meta`` and the row's own ``t_sample`` and ``age_ms``; ``interval_columns`` keeps their
    order. A basis nothing states is ``"unknown"``. The decoder is strict on ``schema`` and on the
    required parts (settings, phases, measured), and reads an absent optional part as None and
    absent intervals as no rows. The item's classic statistics, outside this block, mean what the
    module docstring says. Raises PhasedError."""
    if not isinstance(block, Mapping):
        raise PhasedError(f"benchmark.phased must be an object, got {type(block).__name__}")
    if COMPACT_KEY in block:
        raise PhasedError(f"benchmark.phased is a compact summary ({COMPACT_KEY}: "
                          f"{block.get(COMPACT_KEY)!r:.40}), not a {SCHEMA} result block: its "
                          "interval table was kept apart, where the run was stored")
    if block.get("schema") != SCHEMA:
        why = (f" ({block['unavailable']!s:.200})" if "unavailable" in block else "")
        raise PhasedError(f"benchmark.phased has schema {block.get('schema')!r:.60}{why}; this "
                          f"reader reads {SCHEMA} only")
    missing = [k for k in _REQUIRED if k not in block]
    if missing:
        raise PhasedError(f"benchmark.phased ({SCHEMA}) lacks {missing}")
    settings, phases, measured = block["settings"], block["phases"], block["measured"]
    if not (isinstance(settings, Mapping) and isinstance(measured, Mapping)
            and isinstance(phases, list)
            and all(isinstance(p, Mapping) and isinstance(p.get("name"), str) for p in phases)):
        raise PhasedError(f"benchmark.phased ({SCHEMA}) needs settings and measured as objects "
                          "and phases as a list of objects with a name")
    columns, rows = _decode_intervals(block.get("intervals"))
    out = {"schema": SCHEMA, "settings": copy.deepcopy(dict(settings)),
           "phases": [copy.deepcopy(dict(p)) for p in phases],
           "measured": copy.deepcopy(dict(measured)),
           "interval_columns": columns, "intervals": rows}
    for key in _OPTIONAL:
        out[key] = copy.deepcopy(block.get(key))
    return out


def _decode_intervals(iv) -> tuple:
    """``(columns, rows)``: the value columns in order, and each row as a dict whose sensor
    cells carry their provenance."""
    if iv is None:
        return [], []
    if isinstance(iv, Mapping):
        columns, rows, meta = iv.get("columns"), iv.get("rows", []), iv.get("column_meta") or {}
    else:
        columns = rows = meta = None
    if not (isinstance(columns, list) and all(isinstance(c, str) for c in columns)
            and len(set(columns)) == len(columns) and isinstance(rows, list)
            and isinstance(meta, Mapping) and all(isinstance(m, Mapping) for m in meta.values())):
        raise PhasedError("benchmark.phased.intervals must be {columns: [distinct names], "
                          "column_meta?: {column: {...}}, rows: [[cell per column]]}")
    per_cell = [c for c in columns if c in _CELL_PROVENANCE]
    value_cols = [c for c in columns if c not in _CELL_PROVENANCE]
    cells_of = []
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != len(columns):
            n = len(row) if isinstance(row, list) else type(row).__name__
            raise PhasedError(f"benchmark.phased.intervals row {i} has {n} cells for "
                              f"{len(columns)} columns")
        cells = dict(zip(columns, row))
        for f in per_cell:
            if cells[f] is not None and not isinstance(cells[f], Mapping):
                raise PhasedError(f"benchmark.phased.intervals row {i}: {f} must map a column "
                                  f"to its value, got {cells[f]!r:.40}")
        cells_of.append(cells)
    sensors = {c for c in value_cols if c in meta}
    sensors.update(c for cells in cells_of for f in per_cell for c in (cells[f] or {})
                   if c in value_cols)
    sensors.update(c for c in _COUNT_COVER if c in value_cols)
    sensors.update(c for c in _POINT_COLUMNS if c in value_cols)
    out = []
    for i, cells in enumerate(cells_of):
        row = {}
        span = (_span_ms(cells.get("t0"), cells.get("t1"))
                if "t0" in value_cols and "t1" in value_cols else None)
        for c in value_cols:
            if c in sensors:
                own = {f: (cells[f] or {}).get(c) for f in per_cell}
                col_meta = dict(meta.get(c, {}))
                if c in _COUNT_COVER:
                    # A count and a cover belong to one interval, so where the table has their
                    # columns a row's own cell is the only source, and a null cell stays out of
                    # the value object rather than reading the column's. Its support is the
                    # row's own span, not the column's median.
                    for f, col in zip(("n", "cover"), _COUNT_COVER[c]):
                        if col in value_cols:
                            col_meta.pop(f, None)
                            own[f] = cells[col]
                    if span is not None:
                        own["support_ms"] = span
                row[c] = _value_object(cells[c], col_meta, own)
                _require_provenance(row[c], c, i)
            else:
                row[c] = copy.deepcopy(cells[c])
        out.append(row)
    return value_cols, out


def _span_ms(t0, t1):
    a, b = _finite(t0), _finite(t1)
    return round((b - a) * 1e3, 3) if a is not None and b is not None and b >= a else None


def _finite(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _require_provenance(value: Mapping, column: str, row: int) -> None:
    """Fail closed on a sensor cell that holds a number without the provenance §12 requires (a
    source and age on a point value; a source, support, count and cover on an integrated one), so
    a reader never meets an unlabelled value."""
    if value["v"] is None:
        return
    need = _REQUIRED_INTEGRATED if column in _COUNT_COVER else _REQUIRED_POINT
    missing = [f for f in need if value.get(f) is None]
    if missing:
        kind = "an integrated value" if column in _COUNT_COVER else "a point value"
        raise PhasedError(f"benchmark.phased.intervals row {row}: {column} holds "
                          f"{value['v']!r:.40} without its {', '.join(missing)}; {kind} needs "
                          f"{', '.join(need)} (design §12)")


def _value_object(v, meta: Mapping, own: Mapping) -> dict:
    """One sensor cell with its provenance (design §7.3): the row's own fields over the column's.
    A point value carries its stamp, the stamp's place in the window and its age; an integrated
    value carries its sample count and the share of its span they cover. Fields a cell doesn't
    carry stay out rather than read as zero."""
    got = {**meta, **{f: x for f, x in own.items() if x is not None}}
    out = {"v": copy.deepcopy(v), "src": got.get("src"), "t_sample": got.get("t_sample"),
           "anchor": got.get("anchor") or "end",
           "age_ms": got.get("age_ms"), "support_ms": got.get("support_ms"),
           "lag_ms": got.get("lag_ms"), "basis": got.get("basis") or "unknown"}
    for f in ("unchanged_since", "n", "cover"):
        if got.get(f) is not None:
            out[f] = got[f]
    return out


def decode_raw(block: dict) -> dict:
    """The body a ``benchmark.power.raw`` wire block carries: ``bench_power_raw@1`` (an unphased
    item) or ``@2`` (a phased one), in the same zlib and base64 envelope, the body's ``kind``
    saying which. Raises ValueError."""
    # Imported here: KernelScope's plan evaluator imports this module in a sandbox whose sys.path
    # starts at an artifact directory, where a local base64.py must not run before its trust check
    # (studio/kernelscope/tests/test_plan_eval_sandbox_imports.py).
    import base64
    import zlib
    if not isinstance(block, dict) or block.get("encoding") != RAW_ENCODING:
        raise ValueError("not a zlib+b64 power readings block")
    try:
        body = json.loads(zlib.decompress(base64.b64decode(block["data"])))
    except Exception as exc:                           # noqa: BLE001 — any failure is this refusal
        raise ValueError(f"undecodable power readings: {_short(exc)}") from exc
    if not isinstance(body, dict) or body.get("kind") not in RAW_KINDS:
        raise ValueError(f"not a {' or '.join(RAW_KINDS)} body")
    return body


def decode_artifact_item(doc, item: int, *, label: str = "the artifact") -> dict:
    """Item ``item``'s raw series from a ``bench_power_raw`` artifact: ``doc`` is the document
    KernelBox's ``artifact_read`` returns (``{metadata, payload}``) or its payload
    (``{kind, submission_id, items}``), and every item of it is a decoded body with its index.
    The body's ``kind`` must be ``@1`` or ``@2``, and so must the payload's when it names one.
    Raises ValueError, naming ``label``."""
    payload = doc.get("payload") if isinstance(doc, dict) and "payload" in doc else doc
    meta = doc.get("metadata") if isinstance(doc, dict) else None
    if isinstance(meta, dict) and meta.get("kind") not in (None, ARTIFACT_KIND):
        raise ValueError(f"{label} is a {meta.get('kind')!r:.60} artifact, not {ARTIFACT_KIND}")
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or payload.get("kind", RAW_KIND_V1) not in RAW_KINDS:
        raise ValueError(f"{label} is not a {ARTIFACT_KIND} document ({{kind, items}} with kind "
                         f"{' or '.join(RAW_KINDS)})")
    for it in items:
        if isinstance(it, dict) and it.get("item") == item:
            if it.get("kind") not in RAW_KINDS:
                raise ValueError(f"{label} item {item} is not a {' or '.join(RAW_KINDS)} body")
            return it
    raise ValueError(f"{label} holds no item {item}")
