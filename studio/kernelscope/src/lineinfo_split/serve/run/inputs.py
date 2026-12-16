"""The run input model's GPU step: the sm_side and sm_supplemental maps measured on the run's
GPU, filled into its buffers. Each verb checks them against the chip its launches landed on with
serve/smside_ops.checked_maps.

The input model itself (fills, h5 bindings, the allocation cap) is
``lineinfo_split/launch/inputs.py``, which the plan reader shares. The run package re-exports the
names of it that its callers use."""
from __future__ import annotations

import os

from ...launch.inputs import (  # noqa: F401
    alloc_total_bytes, normalize_arg_keys, page_side_in_effective,
    parse_fill, resolve_inputs, run_total_cap, sm_side_in_effective,
    total_alloc_refusal)
from ...launch.refusal import req400
from ...plan_eval import SM_MAP_FILLS, SM_SIDE_BYTES, SM_SIDE_FILL, SM_SUPPLEMENTAL_FILL


def apply_sm_side(cfg, args_spec: list, meta: list, effective, gpu_type, *, memo=None,
                  in_place=False, check_pending=None):
    """Fill every sm_side and sm_supplemental buffer with the map for this run's GPU ->
    (refusal, shipped_uuid).

    After the GPU is chosen and before the shared validator. The uuid rides into
    the dispatch so the run's result is checked against it: the measuring and the
    using containers may be different boards. ``memo`` (a sweep's dict) keeps the first
    answer, map or refusal, so every point of one sweep ships the same map. ``in_place`` (every
    verb, and profile only on a KernelBox that offers it; each checks every launch's map with
    smside_ops.check_maps): each map buffer also names its map's chip (``measured_on``), so
    KernelBox measures the chip's own map in the launch's container when the dispatch lands on
    another chip. Without it a launch is held to the chip alone."""
    want = {e["param"]: e["pattern"] for e in (effective or [])
            if isinstance(e, dict) and e.get("pattern") in SM_MAP_FILLS}
    if not want:
        return None, None
    supplemental = SM_SUPPLEMENTAL_FILL in want.values()
    key = "got+supplemental" if supplemental else "got"
    if memo is None or key not in memo:
        got = _measured_sm_side(cfg, gpu_type, supplemental=supplemental, check_pending=check_pending)
        if memo is not None:
            memo[key] = got
    err, maps, uuid = memo[key] if memo is not None else got
    if err is not None:
        return err, None
    # A packed buffer's item output is its whole group, which cannot name one map's chip, so a
    # call with any packed map names none: every map is then held to the chip alone, never one
    # measured in place beside one read as sent.
    in_place = in_place and not any(args_spec[pi].get("pack") for pi in want)
    for pi, fill in want.items():
        args_spec[pi]["seed_bytes"] = maps[fill]
        meta[pi]["sm_side_uuid"] = uuid
        if in_place:
            args_spec[pi]["measured_on"] = {"fill": fill, "chip": uuid}
    return None, uuid


def _measured_sm_side(cfg, gpu_type, *, supplemental: bool = False, check_pending=None):
    """``(refusal, {fill: padded map}, chip uuid)`` for this GPU, from the cache or a probe
    dispatch. ``supplemental`` adds the sm_supplemental map, read in the same probe."""
    from .. import smside_ops
    # No catalog SM count: the probe measures the format ceiling and the worker
    # reports the real count (B300's catalog says 160 against a real 148).
    data_dir = getattr(cfg, "data_dir", None) or "."

    def dispatch(item, gt):
        if check_pending:
            return _dispatch_probe(item, gt, check_pending=check_pending)
        return _dispatch_probe(item, gt)
    # the server's facts a cached map is served under (smside_ops.entry_holds)
    from ... import kbox_client
    try:
        caps = kbox_client.capabilities()
    except Exception:                                   # noqa: BLE001  (not known: probe)
        caps = None
    try:
        if supplemental:
            raw, uuid, _diag, supp = smside_ops.maps_for_gpu(
                data_dir, dispatch=dispatch, gpu_type=gpu_type, supplemental=True, caps=caps)
        else:
            raw, uuid, _diag = smside_ops.for_gpu(data_dir, dispatch=dispatch, gpu_type=gpu_type,
                                                  caps=caps)
            supp = None
        maps = {SM_SIDE_FILL: smside_ops.pad_to_format(raw, SM_SIDE_BYTES)}
        if supp is not None:
            maps[SM_SUPPLEMENTAL_FILL] = smside_ops.pad_to_format(supp, SM_SIDE_BYTES)
    except smside_ops.SmSideUnavailable as e:
        # pad_to_format can refuse too. Only the deployment's answer about the side map is
        # remembered, never a transport failure or the supplemental map's own refusal.
        if not getattr(e, "transient", False) and not supplemental:
            smside_ops.note_refusal(data_dir, gpu_type, str(e))
        return req400(str(e)), None, None
    return None, maps, uuid


# The probe's dispatch budget: three tiny launches plus a cold start.
def _sm_side_probe_timeout_s() -> float:
    """KSCOPE_SM_SIDE_PROBE_TIMEOUT_S, read per call; a bad value falls back to 180 s."""
    raw = (os.environ.get("KSCOPE_SM_SIDE_PROBE_TIMEOUT_S") or "").strip()
    try:
        v = float(raw)
        if 1.0 <= v <= 900.0:
            return v
    except ValueError:
        pass
    return 180.0


def _dispatch_probe(item, gpu_type, *, check_pending=None):
    """Run one run_cubin item for the sm_side probe.

    Its own dispatch: inside the run's item it would land in a `bench` window.
    Every transport failure becomes the map's own refusal."""
    from ... import kbox_client
    from .. import smside_ops
    if len(item.get("outputs") or []) > 1:
        # an older KernelBox refuses the fill only from its worker; say so before the dispatch
        caps = kbox_client.capabilities()
        cap = smside_ops.SUPPLEMENTAL_CAPABILITY
        if caps and caps.get(cap) is not True:
            raise smside_ops.SmSideUnavailable(
                f"this KernelBox server does not offer the sm_supplemental fill (its capabilities "
                f"have no {cap}); redeploy it, or take the fill out of the plan")
    # A capability lookup can outlast the edit. Cancellation belongs to the helper alone.
    if check_pending:
        check_pending()
    try:
        return kbox_client.run_cubin(item, gpu_type=gpu_type, timeout_s=_sm_side_probe_timeout_s())
    except Exception as e:
        err = smside_ops.SmSideUnavailable(
            f"the sm_side probe could not reach the boundary: {type(e).__name__}: {e}")
        err.transient = True  # not remembered (note_refusal)
        raise err
