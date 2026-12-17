"""Bounded, provenance-aware correlation over ``value-wave@1`` series.

One anchor against a candidate side, never all-pairs. Cells join only on the full dynamic
identity ``(warp, iter, occurrence, lane)``; seqs, PCs and row order never substitute. Typed
source values get Pearson/Spearman and an affine fit; direct SASS values stay raw bit vectors
(exact-vector / Hamming) unless a decode is requested or ``auto`` derives an exact-width reading
from the paired typed dtype. IEEE-754 bits are never silently read as integers.
"""
from __future__ import annotations

import json
import math
import struct
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA = "lineinfo-split/correlation@1"

# safety limits; the engine is O(anchor cells + candidate cells), the anchor materialised once
MAX_TOP_K = 128
MAX_CANDIDATES = 2048
MAX_SERIES_CELLS = 262_144
MAX_WORK_CELLS = 2_000_000
MAX_BIT_WIDTH = 4096

_SIDES = {"a", "b"}
_RAW_INTERPRETATIONS = {
    "auto", "none", "unsigned", "signed", "f16", "f32", "f64",
}


class CorrelationError(ValueError):

    def __init__(self, message: str, *, status: int = 400,
                 stage: str = "request", **details):
        super().__init__(message)
        self.status = status
        self.stage = stage
        self.details = details


def _wave(artifact: dict) -> dict:
    schema = artifact.get("schema")
    if schema == "lineinfo-split/comparison@1":
        wave = artifact.get("value_wave")
    elif schema == "lineinfo-split/value-wave@1":
        wave = artifact
    else:
        wave = None
    if not isinstance(wave, dict) or \
            wave.get("schema") != "lineinfo-split/value-wave@1":
        raise CorrelationError(
            "catalogued artifact has no value-wave@1 payload",
            status=409, stage="resolve")
    return wave


def _series_maps(wave: dict) -> Dict[str, Dict[int, dict]]:
    out: Dict[str, Dict[int, dict]] = {}
    sides = wave.get("sides")
    if not isinstance(sides, dict):
        raise CorrelationError("value wave has no sides", status=409,
                               stage="resolve")
    for side in sorted(_SIDES):
        entries = (sides.get(side) or {}).get("series") or []
        if not isinstance(entries, list):
            raise CorrelationError(
                f"value wave side {side!r} has malformed series",
                status=409, stage="resolve")
        mapped: Dict[int, dict] = {}
        for series in entries:
            sid = series.get("id") if isinstance(series, dict) else None
            if isinstance(sid, bool) or not isinstance(sid, int):
                raise CorrelationError(
                    f"value wave side {side!r} has a non-integer series id",
                    status=409, stage="resolve")
            if sid in mapped:
                raise CorrelationError(
                    f"value wave side {side!r} repeats series id {sid}",
                    status=409, stage="resolve")
            mapped[sid] = series
        out[side] = mapped
    return out


def _selector(value: Any, what: str) -> Tuple[str, int]:
    if not isinstance(value, dict):
        raise CorrelationError(f"'{what}' must be an object with side/series")
    side, sid = value.get("side"), value.get("series")
    if not isinstance(side, str) or side not in _SIDES:
        raise CorrelationError(f"'{what}.side' must be 'a' or 'b'")
    if isinstance(sid, bool) or not isinstance(sid, int):
        raise CorrelationError(f"'{what}.series' must be an integer")
    return side, sid


def _series_cell_count(series: dict) -> int:
    count = 0
    instances = series.get("instances") or []
    if not isinstance(instances, list):
        raise CorrelationError("series instances must be a list", status=409,
                               stage="resolve")
    for inst in instances:
        lanes = inst.get("lanes") if isinstance(inst, dict) else None
        if not isinstance(lanes, list):
            raise CorrelationError("series lanes must be a list", status=409,
                                   stage="resolve")
        count += len(lanes)
        if count > MAX_SERIES_CELLS:
            raise CorrelationError(
                "one waveform series exceeds the correlation cell cap",
                status=413, stage="limits", series_id=series.get("id"),
                cells=count, max_series_cells=MAX_SERIES_CELLS)
    return count


def _int_coord(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise CorrelationError(
            f"waveform coordinate {name!r} cannot be boolean",
            status=409, stage="resolve")
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CorrelationError(
            f"waveform coordinate {name!r} is not an integer",
            status=409, stage="resolve") from exc


def _cells(series: dict) -> Dict[Tuple[int, int, int, int], Any]:
    cells: Dict[Tuple[int, int, int, int], Any] = {}
    for inst in series.get("instances") or []:
        warp = _int_coord(inst.get("warp", 0), "warp")
        iteration = _int_coord(inst.get("iter", 0), "iter")
        occurrence = _int_coord(inst.get("occ", 0), "occ")
        for lane_value in inst.get("lanes") or []:
            if not isinstance(lane_value, list) or len(lane_value) != 2:
                raise CorrelationError(
                    "each waveform lane must be [lane, value]",
                    status=409, stage="resolve")
            lane = _int_coord(lane_value[0], "lane")
            key = (warp, iteration, occurrence, lane)
            if key in cells:
                raise CorrelationError(
                    "waveform series repeats a dynamic domain cell",
                    status=409, stage="resolve", series_id=series.get("id"),
                    cell=list(key))
            cells[key] = lane_value[1]
    return cells


def _cell_types(series: dict) -> Dict[Tuple[int, int, int, int], str]:
    """The recorded type per cell of a typed source series (``type``, or ``types`` by lane);
    exact equality needs it (an i32 1 is not a u32 1). Call after :func:`_cells`."""
    out: Dict[Tuple[int, int, int, int], str] = {}
    for inst in series.get("instances") or []:
        one, by_lane = inst.get("type"), inst.get("types")
        if one is None and by_lane is None:
            continue
        if not (one is None or isinstance(one, str)) or not (
                by_lane is None or (isinstance(by_lane, dict) and all(
                    isinstance(t, str) for t in by_lane.values()))):
            raise CorrelationError(
                "an instance's 'type' must be a string and its 'types' an "
                "object of strings", status=409, stage="resolve",
                series_id=series.get("id"))
        coords = (int(inst.get("warp", 0)), int(inst.get("iter", 0)),
                  int(inst.get("occ", 0)))
        for lane_value in inst.get("lanes") or []:
            lane = int(lane_value[0])
            typ = (by_lane or {}).get(str(lane), one)
            if typ is not None:
                out[coords + (lane,)] = typ
    return out


#: the value wave's gate order: fidelity, completeness, launch domain
_GATE_ORDER = ("invalid-fidelity", "partial-capture",
               "incompatible-launch-domain")
#: a source capture whose coverage has no `partial` list (an older or hand-written wave)
_NO_LOSS_RECORD = ("the value wave records no loss check for this capture "
                   "(coverage.partial, which names a device or capture cap "
                   "that dropped firings)")


def _identity_gates(wave: dict) -> Tuple[Dict[Tuple[str, str], List[dict]],
                                         Dict[str, Optional[str]]]:
    """Why exact equality between this wave's series would not be identity -> ``(per_capture,
    cross_side)``. ``per_capture[(side, provenance)]`` lists ``{gate, side, why}``: a failed
    direct fidelity gate (``invalid-fidelity``) or what a capture dropped (``partial-capture``);
    a coverage without ``partial`` / ``clamped`` (older waves) vouches for nothing.
    ``cross_side[provenance]`` is None when both sides' launch and input domains agree, else why
    (from ``launch_domains``, else alignments' ``domain_compatible``, else withheld)."""
    per: Dict[Tuple[str, str], List[dict]] = {}
    for side in sorted(_SIDES):
        sd = (wave.get("sides") or {}).get(side) or {}
        cov = sd.get("coverage") if isinstance(sd.get("coverage"), dict) \
            else {}
        dcov = sd.get("direct_coverage") \
            if isinstance(sd.get("direct_coverage"), dict) else {}
        lost = cov.get("partial")
        if not isinstance(lost, list):
            # an older wave kept at most two flags; cap cut-offs left no mark: no completeness
            lost = [why for flag, why in (
                ("overflow", "the capture overflowed its probe buffer"),
                ("deadlock", "the kernel did not complete")) if cov.get(flag)]
            lost.append(_NO_LOSS_RECORD)
        per[(side, "source-projected")] = [
            {"gate": "partial-capture", "side": side, "why": str(why)}
            for why in lost]
        direct = []
        if dcov.get("gate_ok") is not True:
            direct.append({"gate": "invalid-fidelity", "side": side,
                           "why": "the direct capture's fidelity gate did "
                                  "not pass"})
        if dcov.get("clamped") is not False:
            direct.append({"gate": "partial-capture", "side": side,
                           "why": "the direct capture was clamped"
                                  if dcov.get("clamped") else
                                  "the value wave records no clamp check "
                                  "for the direct capture"})
        per[(side, "sass-direct")] = direct
    prov = wave.get("provenance") \
        if isinstance(wave.get("provenance"), dict) else {}
    recorded = prov.get("launch_domains") \
        if isinstance(prov.get("launch_domains"), dict) else {}
    aligned: Dict[str, List[Tuple[bool, Any]]] = {}
    for al in wave.get("alignments") or []:
        if isinstance(al, dict) and \
                al.get("a_provenance") == al.get("b_provenance"):
            aligned.setdefault(str(al.get("a_provenance")), []).append(
                (al.get("domain_compatible") is True, al.get("domain_note")))
    cross: Dict[str, Optional[str]] = {}
    for p in ("source-projected", "sass-direct"):
        rec = recorded.get(p)
        if isinstance(rec, dict) and "compatible" in rec:
            cross[p] = (None if rec["compatible"] is True
                        else str(rec.get("note") or "the launch domains "
                                 "differ"))
        elif aligned.get(p):
            bad = [note for ok, note in aligned[p] if not ok]
            cross[p] = (str(bad[0] or "the launch domains differ")
                        if bad else None)
        else:
            cross[p] = ("the value wave records no launch-domain check "
                        "for this observable")
    return per, cross


def _short(value: Any, cap: int) -> Optional[str]:
    if value is None:
        return None
    text = str(value).replace("\x00", "\ufffd")
    return text if len(text) <= cap else text[:cap - 1] + "\u2026"


def _series_summary(side: str, series: dict, cells: int) -> dict:
    out = {
        "side": side, "series": series["id"],
        "label": _short(series.get("label"), 160),
        "text": _short(series.get("text"), 256),
        "provenance": series.get("provenance") or "unknown",
        "encoding": series.get("encoding") or "unknown",
        "dtype": _short(series.get("dtype"), 64),
        "domain_cells": cells,
    }
    for key in ("pc", "part", "sub_id", "width_bytes"):
        if series.get(key) is not None:
            out[key] = series[key]
    if series.get("value_class") is not None:
        out["value_class"] = _short(series["value_class"], 64)
    return out


def _lane_ranges(lanes: Iterable[int]) -> str:
    values = sorted(set(lanes))
    if not values:
        return ""
    chunks, start, previous = [], values[0], values[0]
    for lane in values[1:]:
        if lane == previous + 1:
            previous = lane
            continue
        chunks.append(str(start) if start == previous
                      else f"{start}-{previous}")
        start = previous = lane
    chunks.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(chunks)


def _domain(anchor: dict, candidate: dict) -> Tuple[List[tuple], dict]:
    # probe the materialised anchor: per-candidate scans would be O(anchor x candidates)
    common = [key for key in candidate if key in anchor]
    union = len(anchor) + len(candidate) - len(common)
    contexts = {key[:3] for key in common}
    return common, {
        "anchor_cells": len(anchor), "candidate_cells": len(candidate),
        "common_cells": len(common),
        "anchor_only": len(anchor) - len(common),
        "candidate_only": len(candidate) - len(common),
        "anchor_overlap": len(common) / len(anchor) if anchor else 0.0,
        "candidate_overlap": (
            len(common) / len(candidate) if candidate else 0.0),
        "jaccard": len(common) / union if union else 1.0,
        "exact_domain": (
            len(anchor) == len(candidate) == len(common)),
        "common_contexts": len(contexts),
        "common_warps": len({key[0] for key in common}),
        "common_lanes": _lane_ranges(key[3] for key in common),
    }


def _typed_token(value: Any):
    if isinstance(value, bool):
        return "bool", value
    if isinstance(value, int):
        return "int", value
    if isinstance(value, float):
        if math.isnan(value):
            return "float", "nan"
        return "float", struct.pack(">d", value)
    if isinstance(value, str):
        return "str", value
    try:
        return "json", json.dumps(value, sort_keys=True, separators=(",", ":"),
                                  ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return "repr", repr(value)


def _raw_int(value: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if not text.startswith("0x") or len(text) <= 2:
        return None
    digits = text[2:]
    if len(digits) > MAX_BIT_WIDTH // 4:
        return None
    try:
        number = int(digits, 16)
    except ValueError:
        return None
    return number, max(1, len(digits) * 4)


def _declared_bits(series: dict) -> Optional[int]:
    width = series.get("width_bytes")
    if isinstance(width, bool):
        return None
    try:
        bits = int(width) * 8
    except (TypeError, ValueError, OverflowError):
        return None
    return bits if 0 < bits <= MAX_BIT_WIDTH else None


def _bit_stats(anchor_series: dict, candidate_series: dict,
               anchor: dict, candidate: dict, common: List[tuple]) -> dict:
    if anchor_series.get("encoding") != "raw-bits-hex" or \
            candidate_series.get("encoding") != "raw-bits-hex":
        return {"available": False,
                "reason": "raw-bit metrics require two raw-bits-hex series"}
    aw_decl = _declared_bits(anchor_series)
    cw_decl = _declared_bits(candidate_series)
    hamming, total_bits, exact, invalid, width_mismatch = [], 0, 0, 0, 0
    widths = set()
    for key in common:
        av, cv = _raw_int(anchor[key]), _raw_int(candidate[key])
        if av is None or cv is None:
            invalid += 1
            continue
        ai, ae = av
        ci, ce = cv
        aw, cw = aw_decl or ae, cw_decl or ce
        width = max(aw, cw)
        if width > MAX_BIT_WIDTH or ai.bit_length() > aw or \
                ci.bit_length() > cw:
            invalid += 1
            continue
        widths.add(width)
        width_mismatch += int(aw != cw)
        distance = (ai ^ ci).bit_count()
        hamming.append(distance)
        total_bits += width
        exact += int(ai == ci and aw == cw)
    valid = len(hamming)
    return {
        "available": bool(valid), "valid_common": valid,
        "invalid_common": invalid, "exact_vectors": exact,
        "different_vectors": valid - exact,
        "width_mismatch_cells": width_mismatch,
        "compared_width_bits": (next(iter(widths))
                                if len(widths) == 1 else sorted(widths)),
        "hamming_total": sum(hamming) if hamming else None,
        "hamming_mean": sum(hamming) / valid if valid else None,
        "hamming_max": max(hamming) if hamming else None,
        "bit_agreement": (
            1.0 - sum(hamming) / total_bits if total_bits else None),
        "normalization": (
            "each pair is zero-extended to the larger declared/encoded width; "
            "vector equality additionally requires equal widths"),
    }


def _auto_interpretation(dtype: Any, width: Optional[int]) -> Optional[str]:
    text = str(dtype or "").lower().replace(" ", "")
    if width == 16 and any(token in text for token in ("half", "f16")):
        return "f16"
    if width == 32 and (
            text in {"float", "f32", "float32", "__device_builtin__float"} or
            "float32" in text):
        return "f32"
    if width == 64 and (
            text in {"double", "f64", "float64"} or "float64" in text):
        return "f64"
    integer_width = None
    if any(token in text for token in ("int8", "uint8")) or \
            "char" in text or text == "bool":
        integer_width = 8
    elif any(token in text for token in ("int16", "uint16")) or \
            "short" in text:
        integer_width = 16
    elif any(token in text for token in ("int64", "uint64", "longlong")):
        integer_width = 64
    elif any(token in text for token in ("int32", "uint32")) or \
            text in {"int", "unsigned", "unsignedint", "signedint"}:
        integer_width = 32
    if integer_width != width:
        return None
    if "unsigned" in text or "uint" in text or text == "bool":
        return "unsigned"
    if integer_width is not None:
        return "signed"
    return None


def _raw_interpretation(series: dict, requested: str,
                        paired: dict) -> Optional[str]:
    if series.get("encoding") != "raw-bits-hex":
        return "typed-json"
    if requested == "none":
        return None
    if requested != "auto":
        return requested
    if paired.get("encoding") != "typed-json":
        return None
    return _auto_interpretation(
        paired.get("dtype"), _declared_bits(series))


def _finite_typed(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _decode_raw(value: Any, series: dict,
                interpretation: Optional[str]) -> Optional[float]:
    if interpretation is None:
        return None
    parsed = _raw_int(value)
    if parsed is None:
        return None
    number, encoded = parsed
    width = _declared_bits(series) or encoded
    if width > MAX_BIT_WIDTH or number.bit_length() > width:
        return None
    if interpretation in {"f16", "f32", "f64"}:
        required = {"f16": 16, "f32": 32, "f64": 64}[interpretation]
        if width != required:
            return None
        fmt = {"f16": ">e", "f32": ">f", "f64": ">d"}[interpretation]
        decoded = struct.unpack(fmt, number.to_bytes(width // 8, "big"))[0]
        return decoded if math.isfinite(decoded) else None
    if interpretation == "signed" and number & (1 << (width - 1)):
        number -= 1 << width
    try:
        decoded = float(number)
    except OverflowError:
        return None
    return decoded if math.isfinite(decoded) else None


def _numeric_value(value: Any, series: dict,
                   interpretation: Optional[str]) -> Optional[float]:
    if series.get("encoding") in ("typed-json", "active-mask"):
        return _finite_typed(value)
    if series.get("encoding") == "raw-bits-hex":
        return _decode_raw(value, series, interpretation)
    return None


def _mean(values: List[float]) -> float:
    scale = max((abs(value) for value in values), default=0.0)
    if scale == 0:
        return 0.0
    normalized = math.fsum(value / scale for value in values) / len(values)
    # clamp a last-bit overshoot so a near-DBL_MAX scale cannot reach infinity
    normalized = max(-1.0, min(1.0, normalized))
    return normalized * scale


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    mx, my = _mean(xs), _mean(ys)
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    sx = max((abs(value) for value in dx), default=0.0)
    sy = max((abs(value) for value in dy), default=0.0)
    if sx == 0 or sy == 0 or not math.isfinite(sx) or not math.isfinite(sy):
        return None
    nx, ny = [value / sx for value in dx], [value / sy for value in dy]
    vx = math.fsum(value * value for value in nx)
    vy = math.fsum(value * value for value in ny)
    if vx <= 0 or vy <= 0:
        return None
    corr = math.fsum(x * y for x, y in zip(nx, ny)) / math.sqrt(vx * vy)
    return max(-1.0, min(1.0, corr))


def _ranks(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    out = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and \
                values[order[end]] == values[order[position]]:
            end += 1
        rank = (position + 1 + end) / 2.0
        for index in order[position:end]:
            out[index] = rank
        position = end
    return out


def _affine(xs: List[float], ys: List[float]) -> dict:
    pearson = _pearson(xs, ys)
    spearman = (_pearson(_ranks(xs), _ranks(ys))
                if len(xs) >= 3 else None)
    out = {"pearson": pearson, "spearman": spearman,
           "slope": None, "intercept": None, "r2": None}
    if len(xs) < 2:
        return out
    mx, my = _mean(xs), _mean(ys)
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    sx = max((abs(value) for value in dx), default=0.0)
    sy = max((abs(value) for value in dy), default=0.0)
    if sx == 0 or sy == 0 or not math.isfinite(sx) or not math.isfinite(sy):
        return out
    nx, ny = [value / sx for value in dx], [value / sy for value in dy]
    vx = math.fsum(value * value for value in nx)
    if vx <= 0:
        return out
    slope_normalized = math.fsum(
        x * y for x, y in zip(nx, ny)) / vx
    slope = slope_normalized * (sy / sx)
    intercept = my - slope * mx
    vy = math.fsum(value * value for value in ny)
    residual = math.fsum(
        (y - slope_normalized * x) ** 2 for x, y in zip(nx, ny))
    r2 = None if vy <= 0 else max(0.0, min(1.0, 1.0 - residual / vy))
    out.update(
        slope=slope if math.isfinite(slope) else None,
        intercept=intercept if math.isfinite(intercept) else None,
        r2=r2 if r2 is None or math.isfinite(r2) else None)
    return out


def _numeric_stats(anchor_series: dict, candidate_series: dict,
                   anchor: dict, candidate: dict, common: List[tuple],
                   raw_interpretation: str) -> dict:
    ai = _raw_interpretation(
        anchor_series, raw_interpretation, candidate_series)
    ci = _raw_interpretation(
        candidate_series, raw_interpretation, anchor_series)
    if ai is None or ci is None:
        return {
            "available": False, "numeric_common": 0,
            "anchor_interpretation": ai,
            "candidate_interpretation": ci,
            "reason": (
                "raw bits have no defensible automatic numeric interpretation; "
                "pass raw_interpretation explicitly to opt in"),
        }
    xs, ys = [], []
    for key in common:
        x = _numeric_value(anchor[key], anchor_series, ai)
        y = _numeric_value(candidate[key], candidate_series, ci)
        if x is not None and y is not None:
            xs.append(x)
            ys.append(y)
    fit = _affine(xs, ys)
    decoded_equal = sum(x == y for x, y in zip(xs, ys))
    return {
        "available": bool(xs), "numeric_common": len(xs),
        "excluded_common": len(common) - len(xs),
        "anchor_interpretation": ai,
        "candidate_interpretation": ci,
        "decoded_equal": decoded_equal,
        "decoded_equal_fraction": decoded_equal / len(xs) if xs else None,
        **fit,
    }


def _same_type(a: Optional[str], b: Optional[str]) -> bool:
    """One recorded type where both cells carry one; untyped cells compare by value."""
    return a is None or b is None or a == b


def _exact_stats(anchor_series: dict, candidate_series: dict,
                 anchor: dict, candidate: dict, common: List[tuple],
                 bits: dict, anchor_types: dict,
                 candidate_types: dict) -> dict:
    ae, ce = (anchor_series.get("encoding"),
              candidate_series.get("encoding"))
    if ae == ce and ae in ("typed-json", "active-mask"):
        equal = sum(
            _typed_token(anchor[key]) == _typed_token(candidate[key])
            and _same_type(anchor_types.get(key), candidate_types.get(key))
            for key in common)
    elif ae == ce == "raw-bits-hex":
        valid = int(bits.get("valid_common") or 0)
        equal = int(bits.get("exact_vectors") or 0)
        return {
            "available": bool(valid), "comparable_common": valid,
            "equal": equal, "different": valid - equal,
            "equal_fraction": equal / valid if valid else None,
            "semantics": "equal raw vector value and width",
        }
    else:
        return {
            "available": False, "comparable_common": 0,
            "reason": "exact equality is not claimed across encodings",
        }
    return {
        "available": bool(common), "comparable_common": len(common),
        "equal": equal, "different": len(common) - equal,
        "equal_fraction": equal / len(common) if common else None,
        "semantics": (
            "active-lane membership equality"
            if ae == "active-mask" else
            "typed bit-sensitive equality (-0 differs from +0; two recorded "
            "types are two values)"),
    }


def _relation(domain: dict, exact: dict, numeric: dict, bits: dict) -> str:
    if not domain["common_cells"]:
        return "no-common-domain"
    # every common cell compared: an unparsed raw cell is unknown, not equal
    if exact.get("available") and exact.get("different") == 0 and \
            exact.get("comparable_common") == domain["common_cells"] and \
            domain.get("exact_domain"):
        return "identical"
    pearson = numeric.get("pearson")
    if pearson is not None and pearson <= -0.9:
        return "anti-correlated"
    if pearson is not None and abs(pearson) >= 0.999 and \
            numeric.get("r2") is not None:
        return "affine"
    if pearson is not None and pearson >= 0.9:
        return "correlated"
    if pearson is not None and pearson >= 0.5:
        return "weak-correlation"
    if bits.get("bit_agreement") is not None and \
            bits["bit_agreement"] >= 0.99:
        return "bit-similar"
    return "diverged-or-unrelated"


def _score(domain: dict, exact: dict, numeric: dict, bits: dict) -> float:
    signals = [
        abs(value) for value in
        (numeric.get("pearson"), numeric.get("spearman"))
        if value is not None
    ]
    for value in (
            exact.get("equal_fraction"),
            numeric.get("decoded_equal_fraction"),
            bits.get("bit_agreement")):
        if value is not None:
            signals.append(float(value))
    if not signals:
        return 0.0
    samples = max(
        int(numeric.get("numeric_common") or 0),
        int(bits.get("valid_common") or 0),
        int(exact.get("comparable_common") or 0))
    reliability = math.sqrt(samples / (samples + 8.0)) if samples else 0.0
    return max(signals) * float(domain["jaccard"]) * reliability


def _without_set_aside(anchor_series: dict, anchor_cells: dict, anchor_types: dict,
                       candidate_series: dict, candidate_cells: dict,
                       candidate_types: dict) -> Tuple[dict, dict]:
    """The two cell maps without the cells compare sets aside: a raw word an older capture held where the other
    capture types it (trace.comparable), which is not a difference of the kernels."""
    from .comparison import series_encodings
    from .trace import comparable
    encodings = series_encodings(anchor_series, candidate_series)
    if encodings[0] == encodings[1]:
        return anchor_cells, candidate_cells
    aside = {key for key in candidate_cells if key in anchor_cells and not comparable(
        {"type": anchor_types.get(key)}, {"type": candidate_types.get(key)}, encodings)}
    if not aside:
        return anchor_cells, candidate_cells
    return ({k: v for k, v in anchor_cells.items() if k not in aside},
            {k: v for k, v in candidate_cells.items() if k not in aside})


def _pair(anchor_series: dict, anchor_cells: dict, candidate_side: str,
          candidate_series: dict, candidate_cells: dict,
          raw_interpretation: str, anchor_types: dict,
          candidate_types: dict, anchor_gates: List[dict],
          candidate_gates: List[dict],
          domain_gate: Optional[str]) -> dict:
    anchor_cells, candidate_cells = _without_set_aside(
        anchor_series, anchor_cells, anchor_types, candidate_series, candidate_cells, candidate_types)
    common, domain = _domain(anchor_cells, candidate_cells)
    bits = _bit_stats(anchor_series, candidate_series, anchor_cells,
                      candidate_cells, common)
    numeric = _numeric_stats(
        anchor_series, candidate_series, anchor_cells, candidate_cells,
        common, raw_interpretation)
    exact = _exact_stats(
        anchor_series, candidate_series, anchor_cells, candidate_cells,
        common, bits, anchor_types, candidate_types)
    score = _score(domain, exact, numeric, bits)
    ap = anchor_series.get("provenance") or "unknown"
    cp = candidate_series.get("provenance") or "unknown"
    relation = _relation(domain, exact, numeric, bits)
    # each reason the wave would not vouch for the pair, once, in gate order
    withheld: List[dict] = []
    domain_gates = ([{"gate": "incompatible-launch-domain", "side": None,
                      "why": domain_gate}] if domain_gate else [])
    for gate in sorted(list(anchor_gates) + list(candidate_gates)
                       + domain_gates,
                       key=lambda g: _GATE_ORDER.index(g["gate"])):
        if gate not in withheld:
            withheld.append(gate)
    if relation == "identical" and withheld:
        # exact equality over values the wave does not trust: the first gate names it
        relation = withheld[0]["gate"]
    anchor_lost = [g["why"] for g in anchor_gates
                   if g["gate"] == "partial-capture"]
    candidate_lost = [g["why"] for g in candidate_gates
                      if g["gate"] == "partial-capture"]
    out = {
        "candidate": _series_summary(
            candidate_side, candidate_series, len(candidate_cells)),
        "pair_provenance": {
            "anchor": ap, "candidate": cp,
            "kind": "same-layer" if ap == cp else "cross-layer",
        },
        "domain": domain, "exact": exact, "numeric": numeric, "bits": bits,
        "relation": relation,
        "rank_score": score,
    }
    if anchor_lost or candidate_lost:
        out["complete"] = False
        out["partial"] = {"anchor": anchor_lost, "candidate": candidate_lost}
    if withheld:
        out["identity_withheld"] = withheld
    return out


def _requested_candidates(body: dict, maps: Dict[str, Dict[int, dict]],
                          anchor: Tuple[str, int]) -> Tuple[List[tuple], str]:
    include_self = body.get("include_self", False)
    if not isinstance(include_self, bool):
        raise CorrelationError("'include_self' must be boolean")
    explicit = body.get("candidates")
    if explicit is not None:
        if not isinstance(explicit, list):
            raise CorrelationError("'candidates' must be a list of selectors")
        if len(explicit) > MAX_CANDIDATES:
            raise CorrelationError(
                "posted candidate selector list exceeds the correlation cap",
                status=413, stage="limits", candidates=len(explicit),
                max_candidates=MAX_CANDIDATES)
        selectors = [_selector(value, f"candidates[{index}]")
                     for index, value in enumerate(explicit)]
        mode = "explicit"
    else:
        against = body.get("against", "both")
        if not isinstance(against, str) or \
                against not in {"a", "b", "both"}:
            raise CorrelationError("'against' must be 'a', 'b', or 'both'")
        sides = sorted(_SIDES) if against == "both" else [against]
        selectors = [(side, sid) for side in sides for sid in maps[side]]
        mode = against
    unique, seen = [], set()
    for selector in selectors:
        if selector in seen:
            continue
        seen.add(selector)
        if selector == anchor and not include_self:
            continue
        side, sid = selector
        if sid not in maps[side]:
            raise CorrelationError(
                f"candidate series {side}:{sid} was not found",
                status=404, stage="select")
        unique.append(selector)
    if len(unique) > MAX_CANDIDATES:
        raise CorrelationError(
            "candidate set exceeds the bounded one-to-many correlation cap",
            status=413, stage="limits", candidates=len(unique),
            max_candidates=MAX_CANDIDATES,
            hint="pass an explicit 'candidates' selector list in batches")
    return unique, mode


def correlate(artifact: dict, body: dict) -> dict:
    """A bounded top-K one-to-many correlation; ``body`` is the request minus ``comparison``."""
    wave = _wave(artifact)
    maps = _series_maps(wave)
    anchor_selector = _selector(body.get("anchor"), "anchor")
    anchor_side, anchor_id = anchor_selector
    if anchor_id not in maps[anchor_side]:
        raise CorrelationError(
            f"anchor series {anchor_side}:{anchor_id} was not found",
            status=404, stage="select")
    top_k = body.get("top_k", 32)
    min_common = body.get("min_common", 3)
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise CorrelationError("'top_k' must be an integer")
    if isinstance(min_common, bool) or not isinstance(min_common, int):
        raise CorrelationError("'min_common' must be an integer")
    if not 1 <= top_k <= MAX_TOP_K:
        raise CorrelationError(f"'top_k' must be in [1, {MAX_TOP_K}]")
    if not 1 <= min_common <= MAX_SERIES_CELLS:
        raise CorrelationError(
            f"'min_common' must be in [1, {MAX_SERIES_CELLS}]")
    raw_interpretation = body.get("raw_interpretation", "auto")
    if not isinstance(raw_interpretation, str) or \
            raw_interpretation not in _RAW_INTERPRETATIONS:
        raise CorrelationError(
            "'raw_interpretation' must be one of " +
            ", ".join(sorted(_RAW_INTERPRETATIONS)))

    candidates, against = _requested_candidates(
        body, maps, anchor_selector)
    anchor_series = maps[anchor_side][anchor_id]
    anchor_count = _series_cell_count(anchor_series)
    work = anchor_count
    for selector in candidates:
        count = _series_cell_count(maps[selector[0]][selector[1]])
        work += count
        if work > MAX_WORK_CELLS:
            raise CorrelationError(
                "candidate waveforms exceed the bounded correlation work cap",
                status=413, stage="limits", estimated_cell_visits=work,
                max_work_cells=MAX_WORK_CELLS,
                hint="pass an explicit 'candidates' selector list in batches")

    anchor_cells = _cells(anchor_series)
    anchor_types = _cell_types(anchor_series)
    per_capture, cross_side = _identity_gates(wave)
    anchor_prov = anchor_series.get("provenance")
    anchor_gates = per_capture.get((anchor_side, anchor_prov), [])
    results, below_min = [], 0
    for side, sid in candidates:
        candidate_series = maps[side][sid]
        candidate_cells = _cells(candidate_series)
        prov = candidate_series.get("provenance")
        # the launch domain is a cross-side question of one observable
        domain_gate = (cross_side.get(
            prov, f"no launch-domain check for provenance {prov!r}")
            if side != anchor_side and prov == anchor_prov else None)
        result = _pair(
            anchor_series, anchor_cells, side, candidate_series,
            candidate_cells, raw_interpretation, anchor_types,
            _cell_types(candidate_series), anchor_gates,
            per_capture.get((side, prov), []), domain_gate)
        if result["domain"]["common_cells"] < min_common:
            below_min += 1
            continue
        results.append(result)
    results.sort(
        key=lambda item: (
            -item["rank_score"], -item["domain"]["common_cells"],
            item["candidate"]["side"], item["candidate"]["series"]))
    returned = results[:top_k]
    for rank, result in enumerate(returned, 1):
        result["rank"] = rank

    raw_provenance = wave.get("provenance")
    provenance = raw_provenance if isinstance(raw_provenance, dict) else {}
    raw_caveats = provenance.get("caveats")
    caveats = raw_caveats if isinstance(raw_caveats, list) else []
    return {
        "schema": SCHEMA,
        "source_schema": artifact.get("schema"),
        "comparison_id": artifact.get("id"),
        "anchor": _series_summary(
            anchor_side, anchor_series, len(anchor_cells)),
        "query": {
            "against": against, "top_k": top_k,
            "min_common": min_common,
            "raw_interpretation": raw_interpretation,
            "include_self": bool(body.get("include_self", False)),
        },
        "domain_contract": {
            "key": ["warp", "iter", "occ", "lane"],
            "join": "exact equality on all four coordinates",
            "sequence_numbers_used": False,
            "note": (
                "Different occurrence or iteration coordinates never correlate "
                "merely because lanes or sequence order look similar."),
        },
        "provenance": {
            "wave_mode": provenance.get("mode"),
            "wave_label": provenance.get("label"),
            "caveats": [_short(value, 384) for value in caveats[:16]],
        },
        "limits": {
            "complexity": "one-to-many O(anchor cells + candidate cells)",
            "candidate_series": len(candidates),
            "estimated_cell_visits": work,
            "max_candidates": MAX_CANDIDATES,
            "max_series_cells": MAX_SERIES_CELLS,
            "max_work_cells": MAX_WORK_CELLS,
            "max_top_k": MAX_TOP_K,
        },
        "summary": {
            "candidates_selected": len(candidates),
            "candidates_evaluated": len(candidates),
            "below_min_common": below_min,
            "eligible": len(results), "returned": len(returned),
            "truncated": len(results) > len(returned),
            "ranking": (
                "max correlation/exact/bit signal × domain Jaccard × "
                "sqrt(samples/(samples+8)); deterministic tie-breaks"),
        },
        "results": returned,
        "interpretation_notes": [
            "Correlation is descriptive, not causal.",
            "A pair the value wave does not vouch for is never 'identical': "
            "a failed fidelity gate says 'invalid-fidelity', a partial "
            "capture (a dropped firing, a clamp) 'partial-capture', two "
            "sides launched differently 'incompatible-launch-domain', and "
            "'identity_withheld' names each reason.",
            "Source-projected values are attribution context, not direct "
            "destination-register observations.",
            "Automatic cross-layer decoding is used only when typed dtype and "
            "raw width identify a compatible integer or IEEE-754 format.",
        ],
    }
