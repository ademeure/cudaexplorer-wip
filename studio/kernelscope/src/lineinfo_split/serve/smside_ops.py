"""The measured SM -> die-side map behind the ``sm_side`` plan fill.

A kernel indexes a 1-byte-per-SM map by its ``%smid``: bit 7 is the side, bits
0..6 the SM's rank on that side. KernelBox makes the map (from the locality registers on a
driver API of CUDA 13.5 or later, else by pointer chases into buffers on its two locality
domains that race, the nearer side winning; the cache entry records which as ``method``) and it belongs to one chip,
since one SKU ships different harvest splits, so it is cached by chip UUID. The
``sm_supplemental`` fill's map (1 per supplemental SM) comes from the same register read and
is cached beside it.

The probe's container never runs the user's kernel, and the UUID arrives in a
response while the map goes in a request, so the check is after the fact: the
using run names its chip and :func:`verify_chip` invalidates a mismatch. A run (and so a
compare, a sweep, bench_pair, ktime and sass_trace) also names the map's chip on its item
(``measured_on``), and a KernelBox whose dispatch landed on another chip measures that chip's map
in the run's own container before the first launch; :func:`check_maps` accepts that map only as the worker's seed
echo hashes it (smside_cache.maps_read) and caches it under the chip. The payload, the check of KernelBox's block and the refusals
are ``kerneltools.smside_probe``'s (a CPU-only import); this file dispatches and caches.

A map that passed its checks is a fact about the chip, keyed by its UUID and checked after each
run by :func:`verify_chip`, and a kernel reads the map's bytes, never the registers. Each entry
records the kernel-mode driver and the driver API its map was made under (the probe's
``sm_side@1`` block says both), and :func:`entry_holds` measures it again only when the KernelBox
server's ready ``locality`` facts name another pair; on a server below driver API 13050 that
probe refuses sm_supplemental by name. Unknown or remote facts (Modal) serve the cached map.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from typing import Optional, Tuple

# the cache's reading side lives below the serve, so ktime's side split reads a map without it
from ..smside_cache import (_SUBDIR, _safe_uuid, batch_maps, cache_path,  # noqa: F401
                            launches, load_cached, load_cached_supplemental, maps_read, record,
                            SmSideUnavailable)
from .. import public_gpu
from ..kbox_shapes import LOCALITY_KEY
from ..plan_eval import SM_SIDE_FILL, SM_SUPPLEMENTAL_FILL
from .validate import _atomic_output

# The KernelBox capability that offers the {"fill": "sm_supplemental"} seed (its meta.py).
SUPPLEMENTAL_CAPABILITY = "run_cubin_sm_supplemental"


def store(data_dir: str, uuid: str, raw: bytes, diag: dict,
          supplemental: Optional[bytes] = None) -> None:
    """Write one chip's map, the method that made it and its supplemental map when there is one;
    caching failures never fail a run. Unique temp names keep two servers on one data_dir from
    publishing a half-written map."""
    try:
        path = cache_path(data_dir, uuid)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        doc = {"uuid": uuid,
               "map_b64": base64.b64encode(raw).decode(),
               "num_sms": len(raw),
               "sha256": hashlib.sha256(raw).hexdigest(),
               "method": (diag or {}).get("method"),
               "kernel_driver": (diag or {}).get("kernel_driver"),
               "driver_api": (diag or {}).get("driver_api"),
               "diag": {k: v for k, v in (diag or {}).items()
                        if not str(k).startswith("lat_")}}
        if supplemental is not None:
            doc["supplemental_b64"] = base64.b64encode(supplemental).decode()
            doc["supplemental_sha256"] = hashlib.sha256(supplemental).hexdigest()
        with _atomic_output(path) as fh:
            json.dump(doc, fh)
    except Exception:
        pass


def _smside_mod():
    """``kerneltools.smside_probe`` (lazy, CPU-only); without kerneltools the serve refuses in words."""
    try:
        from kerneltools import smside_probe as smside
    except ImportError as e:
        raise SmSideUnavailable(
            "an 'sm_side' fill needs kerneltools.smside_probe on the serve's "
            f"PYTHONPATH (the probe and its refusals live there) — {e}")
    return smside


def pad_to_format(raw: bytes, width: int) -> bytes:
    """The map padded to the fixed width (plan_eval.SM_SIDE_BYTES) with 0xFF, the
    "not an SM" sentinel (no real SM is side 1, rank 127)."""
    if len(raw) > width:
        raise SmSideUnavailable(
            f"the measured map is {len(raw)} bytes, over the {width}-byte "
            "format ceiling")
    return raw + b"\xff" * (width - len(raw))


# What an operator can do when KernelBox's driver lacks the CUDA 13.4 locality API.
OPERATOR_WAYS = (
    "An operator can open it by running this GPU's KernelBox on a driver with the CUDA 13.4 API "
    "(branch 615 or later, or Modal's image with the CUDA compatibility driver)")


def measure(dispatch, num_sms=None, *, gpu_type=None) -> Tuple[bytes, str, dict]:
    """Measure the map -> ``(raw_map, chip_uuid, diag)``. ``num_sms`` is ignored
    (the worker reads the real count). ``dispatch(item, gpu_type)`` runs one
    ``run_cubin@1`` item, injected so this module never imports the boundary.
    KernelBox makes the map itself (the ``{"fill": "sm_side"}`` output seed), and its
    refusals (``no_locality_api``, ``one_side``) come back in its words; a map without a
    chip identity refuses here."""
    raw, uuid, diag, _supplemental = _measure(dispatch, gpu_type, supplemental=False)
    return raw, uuid, diag


# What a caller can do when the supplemental-SM map cannot be read.
SUPPLEMENTAL_WAYS = (
    "It is read from %locality_domain_supplemental_sm, which reads true values only on a GPU "
    "whose status locality.gpus[i].locality_sreg is true (driver API 13050, CUDA 13.5, or later, "
    "such as a current B200 server), and it has no latency fallback; take the 'sm_supplemental' fill out of "
    "the plan elsewhere")


def _measure(dispatch, gpu_type, *, supplemental: bool):
    """``(raw_map, chip_uuid, diag, supplemental map or None)`` from one probe dispatch."""
    smside = _smside_mod()
    res = dispatch(smside.build_direct_payload(supplemental=supplemental), gpu_type)
    if not isinstance(res, dict):
        raise SmSideUnavailable("the sm_side probe returned no result from the boundary")
    supp = None
    try:
        raw, diag = smside.classify_direct(res)
        if supplemental:
            supp = smside.classify_supplemental(res, len(raw))
    except smside.SmSideRefused as e:
        if supplemental:
            # one launch makes both maps, so its refusal is the registers'
            raise SmSideUnavailable(
                f"the sm_supplemental map could not be read: {e}. {SUPPLEMENTAL_WAYS}")
        more = f". {OPERATOR_WAYS}" if e.code == smside.NO_LOCALITY_API else ""
        raise SmSideUnavailable(f"the sm_side probe refused: {e}{more}")
    return raw, _uuid_of(res), diag, supp


def _uuid_of(res: dict) -> str:
    uuid = ((res.get("gpu") or {}).get("uuid")
            if isinstance(res.get("gpu"), dict) else None)
    if not uuid:
        raise SmSideUnavailable(
            "the worker did not report gpu.uuid, so the measured map cannot "
            "be tied to the chip it came from — an older kernelbox server. "
            "Redeploy it, or take the 'sm_side' fill out of the plan; a map "
            "applied to the wrong board is wrong bytes, not a wrong number")
    return str(uuid)


def verify_chip(res: dict, shipped_uuid: str) -> Optional[str]:
    """A refusal when the run that used the map ran on another chip than the map's, else None.
    A launch whose item named its map's chip is checked by :func:`check_maps` instead."""
    if not shipped_uuid:
        return None
    gpu = res.get("gpu")
    got = gpu.get("uuid") if isinstance(gpu, dict) else None
    if not got:
        return ("this run shipped an sm_side map measured on chip "
                f"{shipped_uuid}, but the worker did not report which chip "
                "it ran on — the map cannot be confirmed to belong to it")
    if str(got) != str(shipped_uuid):
        return (f"this run shipped an sm_side map measured on chip "
                f"{shipped_uuid} but ran on chip {got}. The same product "
                "ships different SM harvest splits, so that map describes a "
                "different board — refusing the result rather than reporting "
                "sides the kernel never had. Re-run: the map is re-measured "
                "for a chip it has not seen")
    return None


def launch_record(raw, expects, shipped_uuid) -> dict:
    """One launch's record (smside_cache.maps_read), and for a launch whose item did not name its
    map's chip (a packed map) the chip alone (:func:`verify_chip`). Nothing is cached or moved."""
    raw = raw if isinstance(raw, dict) else {}
    gpu = raw.get("gpu") if isinstance(raw.get("gpu"), dict) else {}
    return (maps_read(raw, expects)
            or record(gpu.get("uuid"), shipped_uuid, why=verify_chip(raw, shipped_uuid)))


def check_maps(data_dir, gpu_type, shipped_uuid, results) -> Optional[dict]:
    """The maps the launches of one call read, as one record (smside_cache.batch_maps), from
    ``results``, each ``(raw result, seed expects)``; None when no map was shipped. A launch
    whose item did not name its map's chip (a packed map) is held to the chip alone. A record
    with a ``why`` points the GPU type's hint at the chip that ran when its map is cached and
    drops it otherwise, unless the worker refused to measure (``code``); one whose maps were
    measured in place caches them under that chip and points the hint there."""
    if not shipped_uuid:
        return None
    rec = batch_maps([launch_record(raw, expects, shipped_uuid) for raw, expects in results])
    if rec is None:
        return None
    if rec["why"] and not rec["code"]:
        follow_chip(data_dir or ".", gpu_type, {"uuid": rec["chip"]})
    elif not rec["why"] and rec["read"]:
        _keep_measured(data_dir or ".", gpu_type, rec)
    return rec


# a call refused because a launch read another chip's map (run runs it again), and the worker's
# own refusal to measure the map in place, which running again cannot change
SM_SIDE_WRONG_CHIP, SM_SIDE_REFUSED = "sm_side_wrong_chip", "sm_side_refused"


def refusal_code(rec: dict) -> str:
    """The refusal code of a :func:`check_maps` record whose ``why`` is set."""
    return SM_SIDE_REFUSED if rec["code"] else SM_SIDE_WRONG_CHIP


# Runs of one call, the first included, before a map that keeps missing its chip refuses.
ATTEMPTS = 3


def wrong_chip_refusal(why: str, map_chip, ran_on, gpu_type) -> Tuple[int, dict]:
    """The refusal of a call whose map was measured on another chip than the kernel ran on, with
    what :func:`on_the_maps_chip` reads to run it again."""
    from ..launch.refusal import refuse
    return refuse(409, "kernelbox-mcp", SM_SIDE_WRONG_CHIP, why, map_chip=map_chip,
                  ran_on=ran_on, gpu_type=gpu_type)


def checked_maps(data_dir, gpu_type, shipped_uuid, results, args_spec):
    """``(refusal, note)`` for the launches of one call that read the map (``results``, as
    :func:`check_maps` takes them): each must have read its own chip's map. A map measured in
    place becomes its buffer's bytes in ``args_spec`` (:func:`adopt`), and ``note`` is the reply's
    ``sm_side_remeasured``. A wrong chip is run again by :func:`on_the_maps_chip`; the worker's
    own refusal to measure is not."""
    from ..launch.refusal import refuse
    rec = check_maps(data_dir, gpu_type, shipped_uuid, results)
    if rec is None:
        return None, None
    if rec["code"]:
        return refuse(409, "kernelbox-mcp", SM_SIDE_REFUSED, rec["why"],
                      worker_code=rec["code"]), None
    if rec["why"]:
        return wrong_chip_refusal(rec["why"], shipped_uuid, rec["chip"], gpu_type), None
    adopt(args_spec, rec["read"])
    return None, in_place_note(rec)


def checked_capture(data_dir, gpu_type, shipped_uuid, results, args_spec):
    """``(refusal, entry)``: :func:`checked_maps` for a capture verb (ktime, sass_trace), whose
    runner hands back its launches (smside_cache.launches). A capture that handed back none names
    no chip, so it refuses as one, never passes unchecked. ``entry`` is the capture document's
    ``sm_side``: the chip whose map the kernel read, and ``remeasured`` when it was measured in
    place. Both are None when no map was shipped."""
    if not shipped_uuid:
        return None, None
    err, note = checked_maps(data_dir, gpu_type, shipped_uuid, results or [({}, None)], args_spec)
    if err is not None:
        return err, None
    return None, {"uuid": (note or {}).get("ran_on") or shipped_uuid,
                  **({"remeasured": note} if note else {})}


def missed_its_chip(payload) -> bool:
    """Whether a reply is a wrong-chip refusal that names the chip the call landed on. One that
    names no chip cannot be steered to one, so it is not run again."""
    return bool(isinstance(payload, dict) and payload.get("code") == SM_SIDE_WRONG_CHIP
                and payload.get("ran_on"))


def on_the_maps_chip(data_dir, call, again=missed_its_chip) -> Tuple[int, dict]:
    """``call(n)`` (attempt ``n`` of one request, from 0), run again while ``again`` says its
    reply is a wrong-chip refusal. A boundary may hand each dispatch another chip (Modal's
    containers do), and the refusal has already pointed the map's hint at the chip the call
    landed on, or dropped it so the map is measured again, so the next attempt ships another
    map. When two attempts swapped chips (the boundary alternates between two containers, so the
    hint always names the other one), the next attempt keeps its map and does not follow. Nothing
    of a refused attempt is kept. After :data:`ATTEMPTS` runs the refusal says which chips the
    boundary handed out and what the person can do. A public serve runs the call once (public_gpu)."""
    # a public serve's GPU is shared and a run again is not charged, so it runs a call once
    shared = public_gpu.public()
    tries = []
    for n in range(1 if shared else ATTEMPTS):
        code, payload = call(n)
        if not again(payload):
            break
        tries.append({"map_chip": payload.get("map_chip"), "ran_on": payload.get("ran_on")})
        if len(tries) > 1 and tries[-1]["ran_on"] == tries[-2]["map_chip"]:
            try:
                write_hint(data_dir or ".", payload.get("gpu_type"),
                           _safe_uuid(tries[-1]["map_chip"]))
            except SmSideUnavailable:
                pass
    else:
        if shared:
            return code, dict(payload, attempts=tries, error=(
                f"{payload.get('error')}. This shared server runs a call once, so it did not run it again. "
                "Press again: the next run takes the map of the chip this one landed on. Or take the sm_side "
                "and sm_supplemental inputs out of the plan for this call"))
        return code, dict(payload, attempts=tries, error=(
            f"{payload.get('error')}. CUDA Explorer ran this call {len(tries)} times, measuring "
            "the map again or taking the cached map of the chip the last run landed on, and the "
            "boundary handed a different chip each time (" + "; ".join(
                f"map {t['map_chip']}, ran on {t['ran_on']}" for t in tries) + "), so no map "
            "could be tied to the chip that runs the kernel. A boundary that keeps one GPU "
            "between dispatches ends this: call again in a few minutes, when the boundary is "
            "likely down to one container, or take the sm_side and sm_supplemental inputs out "
            "of the plan for this call"))
    if tries and isinstance(payload, dict) and payload.get("ok") is True:
        # the last attempt's own word stays, when it measured its map in place
        here = payload.get("sm_side_remeasured") or {}
        note = ("the map was measured on another chip than the kernel ran on, so this call ran "
                "again with the map of the chip it landed on (cached, or measured again)")
        payload["sm_side_remeasured"] = {**here, "attempts": tries, "note": note + (
            f"; on that run {here['note']}" if here.get("note") else "")}
    return code, payload


class op_on_the_maps_chip:
    """An op ``(cfg, body)`` that ships a map and may refuse on a wrong chip without running
    again itself (ktime, sass_trace and profile, on a KernelBox too old to measure their map in
    place), run through :func:`on_the_maps_chip` (a class: op tables pickle to workers).
    Each further attempt gets the request as it was sent, since an op may change the body it
    reads, with what is left of its ``total_timeout``. An attempt starts only when one as long
    as the last still fits in that budget and in :data:`ROOM_S`."""

    # Further attempts start within this long of the op's start, so three of them stay inside
    # the 300 s the dispatcher gives any GPU op before it kills the worker (op_table).
    ROOM_S = 240.0

    def __init__(self, op):
        self.__wrapped__ = op
        self.__name__ = getattr(op, "__name__", "op")
        self.__doc__ = op.__doc__
        # op_schemas.accepted_keys keeps the closed key set only for the op's own handler
        self.__module__ = getattr(op, "__module__", __name__)

    def __call__(self, cfg, body):
        import copy
        pristine = copy.deepcopy(body)
        total = body.get("total_timeout") if isinstance(body, dict) else None
        if isinstance(total, bool) or not isinstance(total, (int, float)):
            total = None
        t0 = time.monotonic()
        began = [t0]

        def call(n):
            began[0] = time.monotonic()
            if n == 0:
                return self.__wrapped__(cfg, body)
            again_body = copy.deepcopy(pristine)
            if total is not None:
                again_body["total_timeout"] = total - (began[0] - t0)
            return self.__wrapped__(cfg, again_body)

        def again(payload):
            now = time.monotonic()
            room = min(self.ROOM_S, total if total is not None else self.ROOM_S) - (now - t0)
            return missed_its_chip(payload) and now - began[0] <= room
        return on_the_maps_chip(getattr(cfg, "data_dir", None), call, again)


def _keep_measured(data_dir: str, gpu_type, rec: dict) -> None:
    """Cache the maps a call measured in place under its chip and point the GPU type's hint at
    it. They passed the probe's own checks in smside_cache.maps_read. A supplemental map alone
    joins the chip's cached side map, and is not kept when there is none."""
    try:
        safe = _safe_uuid(rec["chip"])
    except SmSideUnavailable:
        return
    side, supp = rec["read"].get(SM_SIDE_FILL), rec["read"].get(SM_SUPPLEMENTAL_FILL)
    if side is not None:
        block = rec["blocks"][SM_SIDE_FILL]
        n = block["num_sms"]
        diag = {k: v for k, v in block.items() if k not in ("outputs", "instead_of", "sha256")}
        store(data_dir, safe, side[:n], diag, supp[:n] if supp is not None else None)
    else:
        hit = load_cached(data_dir, safe)
        if hit is None:
            return
        store(data_dir, safe, hit[0], hit[1], supp[:len(hit[0])])
    write_hint(data_dir, gpu_type, safe)


def adopt(args_spec, read: dict) -> None:
    """The maps a run measured in place become its buffers' bytes, so its input digests and work
    key hash the map the kernel read."""
    for a in args_spec or ():
        on = a.get("measured_on") if isinstance(a, dict) else None
        if on and on.get("fill") in read:
            a["seed_bytes"] = read[on["fill"]]


def in_place_note(rec: Optional[dict]) -> Optional[dict]:
    """The reply's ``sm_side_remeasured`` for a call whose maps were measured in place, else
    None."""
    if not rec or rec["why"] or not rec["read"]:
        return None
    side = rec["blocks"].get(SM_SIDE_FILL) or next(iter(rec["blocks"].values()))
    return {"in_place": True, "map_chip": rec["map_chip"], "ran_on": rec["chip"],
            "method": side.get("method"),
            "sha256": {f: b.get("sha256") for f, b in rec["blocks"].items()},
            "note": "the dispatch landed on another chip than the map's, so KernelBox measured "
                    "this chip's map in the run's own container before the first launch, and "
                    "the kernel read that map"}


def follow_chip(data_dir: str, gpu_type, gpu) -> None:
    """After a run landed on another chip than its map's: point the hint at the chip it landed
    on when that chip's map is cached, else drop the hint so the next run measures. A boundary
    whose dispatches change chips (Modal's containers) usually keeps the newest chip while it
    is warm, so the next dispatch most likely lands where this one did."""
    got = gpu.get("uuid") if isinstance(gpu, dict) else None
    try:
        safe = _safe_uuid(got) if got else None
    except SmSideUnavailable:       # a remote worker's uuid that is no file name
        safe = None
    if safe and load_cached(data_dir, safe) is not None:
        write_hint(data_dir, gpu_type, safe)
    else:
        forget_hint(data_dir, gpu_type)


def _hint_path(data_dir: str, gpu_type) -> str:
    gt = "".join(c if (c.isalnum() or c in "-_") else "_"
                 for c in str(gpu_type or "any"))[:64] or "any"
    return os.path.join(data_dir, _SUBDIR, "last-" + gt + ".json")


def read_hint(data_dir: str, gpu_type) -> Optional[str]:
    """The chip this gpu_type last resolved to, or None; only a hint."""
    try:
        with open(_hint_path(data_dir, gpu_type), "r", encoding="utf-8") as f:
            u = json.load(f).get("uuid")
        return _safe_uuid(u) if u else None
    except Exception:
        return None


def write_hint(data_dir: str, gpu_type, uuid: str) -> None:
    try:
        p = _hint_path(data_dir, gpu_type)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with _atomic_output(p) as f:
            json.dump({"uuid": uuid}, f)
    except Exception:
        pass


def forget_hint(data_dir: str, gpu_type) -> None:
    """Drop the hint after a run landed on another chip, so the next run measures."""
    try:
        os.remove(_hint_path(data_dir, gpu_type))
    except Exception:
        pass


def _refusal_path(data_dir: str, gpu_type) -> str:
    """``refused-<gpu_type>.json`` beside the hint."""
    hint = _hint_path(data_dir, gpu_type)
    return os.path.join(os.path.dirname(hint),
                        "refused-" + os.path.basename(hint)[len("last-"):])


def note_refusal(data_dir: str, gpu_type, why: str) -> None:
    """Remember a probe refusal on this gpu_type (a ktime check's static
    answer until a probe succeeds); never fails a run."""
    try:
        p = _refusal_path(data_dir, gpu_type)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with _atomic_output(p) as f:
            json.dump({"why": str(why)[:2000],
                       "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
    except Exception:
        pass


# remembered refusals expire: a deployment changes without a probe here to say so
REFUSAL_MAX_AGE_S = 24 * 3600


def read_refusal(data_dir: str, gpu_type) -> Optional[dict]:
    """``{why, at}`` of the last refused probe on this gpu_type, or None (also past
    :data:`REFUSAL_MAX_AGE_S`)."""
    import calendar
    try:
        with open(_refusal_path(data_dir, gpu_type), "r", encoding="utf-8") as f:
            got = json.load(f)
        if not (isinstance(got, dict) and got.get("why")):
            return None
        at = calendar.timegm(time.strptime(str(got.get("at")), "%Y-%m-%dT%H:%M:%SZ"))
        return got if time.time() - at <= REFUSAL_MAX_AGE_S else None
    except Exception:
        return None


def forget_refusal(data_dir: str, gpu_type) -> None:
    try:
        os.remove(_refusal_path(data_dir, gpu_type))
    except Exception:
        pass


def for_gpu(data_dir: str, *, dispatch, gpu_type=None, caps=None):
    """``(raw_map, chip_uuid, diag)`` to ship. The UUID only arrives from a
    dispatch, so the lookup is optimistic: the hint's chip map ships without a
    probe, and a wrong guess is caught by :func:`verify_chip`, after which the
    caller drops the hint. ``caps`` is as :func:`maps_for_gpu` takes it."""
    raw, uuid, diag, _supplemental = maps_for_gpu(data_dir, dispatch=dispatch, gpu_type=gpu_type,
                                                  caps=caps)
    return raw, uuid, diag


def entry_holds(diag: dict, caps) -> bool:
    """Whether a cached entry (its ``diag``) may serve under the KernelBox server's capabilities
    ``caps``: yes unless the server's ready ``locality`` block names another kernel driver or
    driver API than the entry was made under. Unknown or remote facts serve: the map is a fact
    about the chip, and verify_chip checks the chip after the run."""
    blk = caps.get(LOCALITY_KEY) if isinstance(caps, dict) else None
    if not isinstance(blk, dict) or blk.get("state") != "ready":
        return True
    return all(blk.get(k) is None or blk.get(k) == (diag or {}).get(k)
               for k in ("kernel_driver", "driver_api"))


def cached_maps(data_dir: str, gpu_type, caps, *, supplemental: bool = False):
    """``(raw_map, chip_uuid, diag, supplemental map or None)`` a run on ``gpu_type`` ships from
    the cache without a probe, or None: the hinted chip's entry, with its supplemental map when
    ``supplemental``, while :func:`entry_holds` under ``caps``."""
    hinted = read_hint(data_dir, gpu_type)
    hit = load_cached(data_dir, hinted) if hinted else None
    if hit is None or not entry_holds(hit[1], caps):
        return None
    supp = load_cached_supplemental(data_dir, hinted) if supplemental else None
    if supplemental and supp is None:
        return None
    return hit[0], hinted, hit[1], supp


def maps_for_gpu(data_dir: str, *, dispatch, gpu_type=None, supplemental: bool = False,
                 caps=None):
    """:func:`for_gpu` that also gives the supplemental-SM map when ``supplemental`` ->
    ``(raw_map, chip_uuid, diag, supplemental map or None)``. A cached entry serves while
    :func:`entry_holds` under ``caps`` (the KernelBox server's capabilities, None when not
    known); a cached side map without a cached supplemental map is measured again, with both
    maps from one probe."""
    hit = cached_maps(data_dir, gpu_type, caps, supplemental=supplemental)
    if hit is not None:
        return hit
    if supplemental:
        raw, uuid, diag, supp = _measure(dispatch, gpu_type, supplemental=True)
    else:
        raw, uuid, diag = measure(dispatch, gpu_type=gpu_type)
        supp = None
    store(data_dir, uuid, raw, diag, supp)
    write_hint(data_dir, gpu_type, uuid)
    forget_refusal(data_dir, gpu_type)
    return raw, uuid, diag, supp
