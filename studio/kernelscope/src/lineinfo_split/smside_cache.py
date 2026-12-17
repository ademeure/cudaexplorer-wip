"""The reading side of the measured SM -> die-side map cache (serve/smside_ops.py measures and
stores it): one JSON file per chip UUID under ``<data_dir>/smside/``. It sits outside the serve so
that every reader of a stored ktime run, the CLI included, can join warps with the map
(ktime_sides.py) without importing the serve.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from typing import Optional, Tuple


class SmSideUnavailable(Exception):
    """No trustworthy map, in words: a guessed map would attribute numbers to
    sides the kernel never had."""


# cache layout: <data_dir>/smside/<chip-uuid>.json
_SUBDIR = "smside"


def _safe_uuid(uuid: str) -> str:
    """A chip UUID (untrusted, from a remote worker) as a filename component, or refuse."""
    u = str(uuid or "")
    if not u or len(u) > 96 or not all(
            c.isalnum() or c in "-_" for c in u):
        raise SmSideUnavailable(
            f"the worker reported an unusable GPU uuid {uuid!r}; a per-chip "
            "map cannot be cached against it")
    return u


def cache_path(data_dir: str, uuid: str) -> str:
    return os.path.join(data_dir, _SUBDIR, _safe_uuid(uuid) + ".json")


def load_cached(data_dir: str, uuid: str) -> Optional[Tuple[bytes, dict]]:
    """One chip's stored map, or None; never raises. A damaged file counts as
    absent: re-measuring costs one dispatch, a bad map the experiment."""
    try:
        with open(cache_path(data_dir, uuid), "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        raw = base64.b64decode(doc["map_b64"])
        if doc.get("uuid") != uuid:
            return None
        # Integrity, not presence: a short or altered map under the right uuid
        # would be padded and shipped, and the chip check would still pass.
        n = doc.get("num_sms")
        # bool before int: `1 <= True <= 256` holds
        if isinstance(n, bool) or not isinstance(n, int):
            return None
        if not 1 <= n <= 256 or len(raw) != n:
            return None
        if doc.get("sha256") != hashlib.sha256(raw).hexdigest():
            return None
        return raw, (doc.get("diag") or {})
    except SmSideUnavailable:
        raise
    except Exception:
        return None


def load_cached_supplemental(data_dir: str, uuid: str) -> Optional[bytes]:
    """The chip's stored supplemental-SM map (one 0 or 1 per SM of its side map), or None when
    the entry has none or fails its integrity check; never raises."""
    try:
        hit = load_cached(data_dir, uuid)
        if hit is None:
            return None
        with open(cache_path(data_dir, uuid), "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        raw = base64.b64decode(doc["supplemental_b64"])
        if len(raw) != len(hit[0]) or any(b not in (0, 1) for b in raw):
            return None
        if doc.get("supplemental_sha256") != hashlib.sha256(raw).hexdigest():
            return None
        return raw
    except Exception:
        return None


# The maps a run's kernel read. A run's item names, beside each map it ships, the chip that map was
# measured on (KernelBox's ``measured_on``); a worker on another chip measures its own chip's map
# before the first launch, says so in its seed echo and carries the bytes in the map's block. What
# KernelScope accepts, caches and records comes from here, and only from bytes the worker's seed
# echo hashes as the ones it applied.

MAP_FILLS = ("sm_side", "sm_supplemental")


def record(chip, map_chip, fills=(), why=None, code=None) -> dict:
    """One launch's word on the maps it read, as :func:`maps_read` and :func:`batch_maps` give it:
    ``read`` and ``blocks`` hold the maps measured in place."""
    return {"chip": chip, "map_chip": map_chip, "fills": list(fills), "read": {}, "blocks": {},
            "why": why, "code": code}


def launches(results) -> list:
    """``[(raw result, seed expects)]`` of RunResults, as serve/smside_ops.check_maps takes them.
    The capture runners hand these to their serve op in a list the op passes in, because the raw
    results carry the measured maps' bytes, which a recorded document must not."""
    return [(getattr(r, "mcp_result", None) or {}, getattr(r, "seed_expects", None))
            for r in results]


def worker_refusal(res, fills=MAP_FILLS) -> Optional[Tuple[str, str]]:
    """``(code, why)`` when the worker refused to measure one of ``fills`` (a one-die GPU, an old
    driver), which running again cannot change, else None."""
    for fill in fills:
        block = res.get(fill) if isinstance(res, dict) else None
        if isinstance(block, dict) and block.get("refused"):
            return (block.get("code") or "sm_side_refused",
                    f"KernelBox could not measure the {fill} map on this GPU: {block['refused']}")
    return None


def maps_read(res, expects) -> Optional[dict]:
    """``res`` (a worker's raw result) against ``expects`` (the item's seed expects, whose map
    outputs carry ``measured_on``) -> None when the item shipped no map with its chip, else
    ``{"chip", "map_chip", "fills", "read", "blocks", "why", "code"}``. ``read`` is ``{fill: padded map}``
    of the maps measured in place, each held to the worker's seed echo of the output that read it
    and to the probe's own checks; a map used as sent is not in it. ``why`` is None when every
    map output read its own chip's map, else the reason in words; ``code`` names a refusal of the
    worker's own (a one-die GPU, an old driver), which running again cannot change."""
    outs = [(i, e["measured_on"]) for i, e in enumerate(expects or [])
            if isinstance(e, dict) and isinstance(e.get("measured_on"), dict)]
    if not outs:
        return None
    res = res if isinstance(res, dict) else {}
    gpu = res.get("gpu") if isinstance(res.get("gpu"), dict) else {}
    chip, map_chip = gpu.get("uuid"), outs[0][1].get("chip")
    fills = sorted({str(on.get("fill")) for _i, on in outs})
    rec = record(chip, map_chip, fills)
    refused = worker_refusal(res, fills)
    if refused:
        return dict(rec, code=refused[0], why=refused[1])
    if not chip:
        return dict(rec, why=f"this run shipped an sm_side map measured on chip {map_chip}, but "
                             "the worker did not report which chip it ran on, so the map cannot "
                             "be confirmed to belong to it")
    echo = res.get("seeds") if isinstance(res.get("seeds"), list) else []
    for i, on in outs:
        fill = on.get("fill")
        got = echo[i] if i < len(echo) and isinstance(echo[i], dict) else {}
        if got.get("source") != fill:
            if chip != on.get("chip"):
                return dict(rec, why=(
                    f"this run shipped an sm_side map measured on chip {on.get('chip')} but ran "
                    f"on chip {chip}, and output {i} read the map as sent. The same product "
                    "ships different SM harvest splits, so that map describes a different "
                    "board; refusing the result rather than reporting sides the kernel never had"))
            continue
        raw, why = _measured_map(res, fill, i, on.get("chip"), got.get("sha256"))
        if why is None and rec["read"].get(fill, raw) != raw:
            why = f"two outputs read different {fill} maps"
        if why is not None:
            return dict(rec, why=f"the {fill} map KernelBox measured on chip {chip} for output "
                                 f"{i} does not hold: {why}")
        rec["read"][fill] = raw
        rec["blocks"][fill] = {k: v for k, v in res[fill].items() if k != "map_b64"}
    return rec


def _measured_map(res: dict, fill: str, i: int, sent_chip, echo_sha):
    """``(padded map, why)``: the block of ``fill`` must name the chip it replaced and output
    ``i``, and its bytes, its digest and the seed echo's digest must agree; the map is then held
    to the probe's own checks (kerneltools.smside_probe.classify_direct and
    classify_supplemental), so a cached map passed exactly what a probe's would."""
    block = res.get(fill)
    if not isinstance(block, dict):
        return None, "the result carries no block for it"
    b64, outs = block.get("map_b64"), block.get("outputs")
    if block.get("instead_of") != sent_chip or not isinstance(outs, list) or i not in outs:
        return None, "its block does not name this output and the chip it replaced"
    if not isinstance(b64, str):
        return None, "its block carries no map bytes"
    try:
        raw = base64.b64decode(b64, validate=True)
    except ValueError:
        return None, "its bytes are not base64"
    sha = hashlib.sha256(raw).hexdigest()
    if sha != block.get("sha256") or sha != echo_sha:
        return None, "its bytes, its block's digest and the seed the worker applied disagree"
    try:
        from kerneltools import smside_probe as probe
        one = {"ok": True, fill: block,
               "outputs": [{"data_b64": b64, "encoding": "b64"}] * 2}
        if fill == "sm_side":
            probe.classify_direct(one)
        else:
            side = res.get("sm_side")
            n = side.get("num_sms") if isinstance(side, dict) else block.get("num_sms")
            probe.classify_supplemental(one, n)
    except ImportError as e:
        return None, f"kerneltools.smside_probe is not importable ({e})"
    except Exception as e:                              # noqa: BLE001  (SmSideRefused and shape)
        return None, str(e)
    return raw, None


def batch_maps(records) -> Optional[dict]:
    """The records of every launch that read one call's maps as one: None when none shipped a
    map, else the first record's ``why``, or a ``why`` when the launches ran on more than one chip
    or read two different maps of one fill (a fill only some launches take is compared among
    those). ``read`` holds every fill measured in place."""
    recs = [r for r in records if r is not None]
    if not recs:
        return None
    bad = next((r for r in recs if r["why"]), None)
    if bad is not None:
        return bad
    out = dict(recs[0], read={}, blocks={})
    chips = sorted({str(r["chip"]) for r in recs})
    if len(chips) > 1:
        return dict(out, why=f"the launches of this call ran on chips {', '.join(chips)}, so "
                             "they did not read one sm_side map", chip=chips[0])
    for r in recs:
        for fill, raw in r["read"].items():
            if out["read"].get(fill, raw) != raw:
                return dict(out, why=f"the launches of this call measured different {fill} "
                                     f"maps on chip {chips[0]}")
            out["read"][fill] = raw
            out["blocks"][fill] = r["blocks"][fill]
    # a launch that used the map as sent next to one that measured it read different bytes
    for fill in out["read"]:
        if any(fill not in r["read"] and _takes(r, fill) for r in recs):
            return dict(out, why=f"some launches of this call read the {fill} map as sent and "
                                 "others measured it on the chip, so they did not read one map")
    return out


def _takes(rec: dict, fill: str) -> bool:
    return fill in rec.get("fills", ())
