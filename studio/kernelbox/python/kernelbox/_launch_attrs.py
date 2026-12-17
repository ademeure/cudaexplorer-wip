"""An item's launch attributes (run_cubin@1 ``launch_attrs``): a preferred cluster, the cluster
scheduling policy, the portable cluster size mode, an L2 access policy window over one buffer, a
persisting L2 set-aside and the preferred shared-memory carveout. The worker sets them for every launch of the item (WORKER_REQ_LAUNCH_ATTRS,
kbox_protocol.h) and resets the persisting L2 after it, so the next item and the next timing start
as if nothing had been set. The result echoes what was set; a result without the echo came from an
evaluator that predates the key, and the MCP gate (mcp/validate.py) refuses it.

Wire form of the key, every field optional but at least one present::

    {"preferred_cluster": [x, y, z], "cluster_policy": "default" | "spread" | "load_balancing",
     "portable_cluster_size": "default" | "require_portable" | "allow_non_portable",
     "l2_window": {"buffer": {"output": i} | {"input": i}, "offset": bytes?, "bytes": bytes?,
                   "max_bytes": bytes?, "hit_ratio": 0..1?, "hit_prop": "persisting"?,
                   "miss_prop": "streaming"?},
     "l2_persist_bytes": bytes,
     "smem_carveout": -1..100 | "default" | "max_l1" | "max_shared"}

A window without ``bytes`` runs to the buffer's end, capped at the GPU's maximum window;
``max_bytes`` instead stops it there (a member of a pack), still capped at that maximum.
``smem_carveout`` is CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT on every launch: a
percentage of the maximum shared memory (0 the most L1, 100 the most shared memory), a preference
the driver may override; -1 and "default" set nothing.
"""
from __future__ import annotations

import contextlib
import struct

from rsi_core import launch_attrs as _rla

from ._worker_proto_gen import (
    WORKER_LA_CLUSTER_POLICY as CLUSTER_POLICY,
    WORKER_LA_FEATURE_CARVEOUT as FEATURE_CARVEOUT,
    WORKER_LA_FLAG_REPORT as FLAG_REPORT,
    WORKER_LA_L2_PERSIST as L2_PERSIST,
    WORKER_LA_L2_WINDOW as L2_WINDOW,
    WORKER_LA_PORTABLE_MODE as PORTABLE_MODE,
    WORKER_LA_PREFERRED_CLUSTER as PREFERRED_CLUSTER,
    WORKER_LA_REPORT_BYTES as _REPORT_BYTES,
    WORKER_LA_SET_BYTES as _SET_BYTES,
    WORKER_LA_SET_V1_BYTES as _SET_V1_BYTES,
    WORKER_LA_SMEM_CARVEOUT as SMEM_CARVEOUT,
    WORKER_LA_WINDOW_CAP as WINDOW_CAP,
    WORKER_STATUS_LAUNCH_ATTRS as STATUS_FAILED,
    _WORKER_CAP_LAUNCH_ATTRS,
    _WORKER_CAP_SMEM_CARVEOUT,
    _WORKER_REQ_LAUNCH_ATTRS as REQ,
)

KEY = "launch_attrs"
CAPABILITY = _rla.CAPABILITY

_SET_FMT = "<I3IIIIfQQIIQII"
_REPORT_FMT = "<IIIIQQQQQQ"
assert struct.calcsize(_SET_FMT) == _SET_BYTES and struct.calcsize(_REPORT_FMT) == _REPORT_BYTES

# WORKER_LA_ERR_* -> (code, words)
_ERRORS = {
    1: ("launch_attrs_arch", "this GPU cannot take them: cluster keys need sm_90 or newer, and "
                             "preferred_cluster needs sm_100 or newer"),
    2: ("l2_window_buffer", "the L2 window's buffer is not bound in the worker"),
    3: ("l2_window_range", "the L2 window runs past the end of its buffer"),
    4: ("l2_window_too_big", "the L2 window is larger than this GPU's maximum window "
                             "(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE)"),
    5: ("l2_persist_unsupported", "this GPU reports no persisting L2 (its maximum set-aside is 0)"),
    6: ("l2_persist_unavailable", "the driver refused the persisting L2 set-aside "
                                  "(cuCtxSetLimit CU_LIMIT_PERSISTING_L2_CACHE_SIZE); under MIG "
                                  "the set-aside is disabled"),
    7: ("launch_attrs_multi_gpu", "launch attributes are for a one-GPU launch"),
    8: ("launch_attrs_bad_value", "a value is out of range (cluster_policy and the portable size "
                                  "mode 0 to 2, hit_ratio 0 to 1, smem_carveout 0 to 100)"),
    9: ("exec_side_l2", "an L2 window or set-aside on one locality domain's green context "
                        "(exec_side) is unproven on silicon, so it is refused for now"),
}
RESET_FAILED = ("launch_attrs_reset_failed: the worker could not put the persisting L2 or a "
                "function's shared-memory carveout back after the item, so it exits and the next "
                "item runs on a fresh worker")

NOT_HONOURED = ("launch_attrs was asked for, but the GPU evaluator is older than this server and "
                "does not know the key: its result carries no launch_attrs echo, so the kernel "
                "ran without the attributes. The GPU worker must be redeployed before launch_attrs "
                "can run")


def normalize(value, *, label: str = KEY, n_inputs: int | None = None,
              n_outputs: int | None = None) -> dict | None:
    """The key as the worker gets it, or ValueError (rsi_core.launch_attrs.LaunchAttrError) naming
    the bad field. ``None`` and ``{}`` mean no attributes."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a dict with any of {list(_rla.KEYS)}, got {value!r}")
    _rla.unknown_keys(value, _rla.KEYS, label)
    out = _rla.check_common(value, key=label)
    if value.get("l2_window") is not None:
        out["l2_window"] = _window(value["l2_window"], f"{label}.l2_window", n_inputs, n_outputs)
    return out or None


def _window(w, label: str, n_inputs, n_outputs) -> dict:
    if not isinstance(w, dict):
        raise ValueError(f"{label} must be a dict with buffer and any of {list(_rla.WINDOW_KEYS)}, "
                         f"got {w!r}")
    _rla.unknown_keys(w, ("buffer", "max_bytes") + _rla.WINDOW_KEYS, label)
    buf = w.get("buffer")
    if not (isinstance(buf, dict) and len(buf) == 1 and next(iter(buf)) in ("input", "output")
            and isinstance(next(iter(buf.values())), int)
            and not isinstance(next(iter(buf.values())), bool)
            and next(iter(buf.values())) >= 0):
        raise ValueError(f"{label}.buffer must be {{\"output\": i}} or {{\"input\": i}}, got {buf!r}")
    kind, idx = next(iter(buf.items()))
    have = n_inputs if kind == "input" else n_outputs
    if have is not None and idx >= have:
        raise ValueError(f"{label}.buffer names {kind} {idx}, but the item has {have} {kind}(s)")
    out = {"buffer": {kind: idx}, **_rla.window_policy(w, label)}
    if w.get("max_bytes") is not None:
        if "bytes" in out:
            raise ValueError(f"{label}: bytes and max_bytes cannot go together")
        out["max_bytes"] = _rla.nbytes(w["max_bytes"], f"{label}.max_bytes")
    return out


def pack(spec: dict, *, n_inputs: int) -> bytes:
    """The SET payload (worker_launch_attrs_t) of a normalized ``spec``."""
    mask = 0
    pc = spec.get("preferred_cluster") or [0, 0, 0]
    if spec.get("preferred_cluster"):
        mask |= PREFERRED_CLUSTER
    policy = _rla.CLUSTER_POLICIES.index(spec.get("cluster_policy", "default"))
    if "cluster_policy" in spec:
        mask |= CLUSTER_POLICY
    portable = _rla.PORTABLE_MODES.index(spec.get("portable_cluster_size", "default"))
    if "portable_cluster_size" in spec:
        mask |= PORTABLE_MODE
    w = spec.get("l2_window")
    slot = offset = nbytes = hit = miss = 0
    ratio = 0.0
    if w:
        mask |= L2_WINDOW
        kind, idx = next(iter(w["buffer"].items()))
        slot = idx if kind == "input" else n_inputs + idx
        offset, nbytes, ratio = w["offset"], w.get("bytes") or w.get("max_bytes", 0), w["hit_ratio"]
        if "max_bytes" in w:
            mask |= WINDOW_CAP
        hit, miss = _rla.HIT_PROPS.index(w["hit_prop"]), _rla.HIT_PROPS.index(w["miss_prop"])
    persist = spec.get("l2_persist_bytes") or 0
    if persist:
        mask |= L2_PERSIST
    carveout = spec.get("smem_carveout")
    if carveout is not None:
        mask |= SMEM_CARVEOUT
    raw = struct.pack(_SET_FMT, mask, *pc, policy, portable, slot, ratio, offset, nbytes,
                      hit, miss, persist, carveout or 0, 0)
    return raw if carveout is not None else raw[:_SET_V1_BYTES]


def unpack_report(raw: bytes) -> dict:
    (error, launches, clustered, cc, wbytes, wmax, pbytes, pmax, pprev,
     features) = struct.unpack(_REPORT_FMT, raw[:64])
    return {"error": error, "launches": launches, "clustered_launches": clustered,
            "compute_capability": f"{cc // 10}.{cc % 10}", "window_bytes": wbytes,
            "window_max_bytes": wmax, "persist_bytes": pbytes, "persist_max_bytes": pmax,
            "persist_previous_bytes": pprev, "features": features}


def attributes(spec: dict, rep: dict) -> dict:
    """The launch attributes as set, by their cuda.h names."""
    out: dict = {}
    if "preferred_cluster" in spec:
        out["CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION"] = list(spec["preferred_cluster"])
    if "cluster_policy" in spec:
        out["CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE"] = spec["cluster_policy"]
    if "portable_cluster_size" in spec:
        out["CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE"] = spec["portable_cluster_size"]
    w = spec.get("l2_window")
    if w:
        out["CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW"] = {
            "buffer": dict(w["buffer"]), "offset": w["offset"], "num_bytes": rep["window_bytes"],
            "hitRatio": w["hit_ratio"], "hitProp": w["hit_prop"], "missProp": w["miss_prop"]}
    if spec.get("l2_persist_bytes"):
        out["CU_LIMIT_PERSISTING_L2_CACHE_SIZE"] = rep["persist_bytes"]
    if spec.get("smem_carveout") is not None:
        out["CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT"] = spec["smem_carveout"]
    return out


def _request(session, n: int, flags: int, extra=None, recv: int = 0):
    from ._worker_proto import _pack_worker_cfg
    return session._worker_send_recv(
        _pack_worker_cfg(REQ, n=n, flags=flags, timeout_ms=session._worker_timeout_ms()),
        extra_data=extra, recv_extra=recv)


def _reset_failed(session, status: int):
    """The worker could not put the L2 back and exits: name it, and wait for the exit, so the
    session's next request spawns a fresh worker rather than reaching a dying socket."""
    try:
        session._handle_worker_status_error(status, RESET_FAILED)
    finally:
        session._stop_worker()


def _clear(session, *, report: bool):
    """CLEAR -> the report (``report``) or None; refuses an older worker by name."""
    got = _request(session, 0, FLAG_REPORT if report else 0, recv=64 if report else 0)
    status = got[0]
    if status == STATUS_FAILED:
        _reset_failed(session, status)
    if status == 1 and not report:
        session._handle_worker_status_error(
            status, "launch_attrs_unsupported: the GPU worker daemon predates launch attributes "
                    "(WORKER_REQ_LAUNCH_ATTRS); redeploy the GPU worker")
    if status:
        session._handle_worker_status_error(status, "launch_attrs_refused: the CLEAR failed")
    return unpack_report(got[2]) if report else None


CARVEOUT_UNSUPPORTED = ("launch_attrs_carveout_unsupported: the GPU worker daemon predates "
                        "smem_carveout (its launch attribute report names no carveout); redeploy "
                        "the GPU worker")


def set_attrs(session, spec: dict, *, n_inputs: int) -> dict:
    """Use handshake capabilities when available to skip probing CLEAR RTTs, else fall back to probes."""
    ensure = getattr(session, "_connect_keeping_arenas", None) or getattr(session, "_ensure_connection", None)
    if ensure is not None:
        ensure()
    caps = getattr(session, "_worker_caps", None)
    if caps is None and getattr(session, "_sock", None) is not None:
        from ._worker_proto import _worker_caps
        caps = _worker_caps.get(session._sock, None)
    # every worker from protocol 22 on names LAUNCH_ATTRS; a protocol-21 worker's word never does, and it
    # is probed the old way, whose plain CLEAR refuses a worker without launch attributes by name
    if caps is not None and caps & _WORKER_CAP_LAUNCH_ATTRS:
        if spec.get("smem_carveout") is not None and not (caps & _WORKER_CAP_SMEM_CARVEOUT):
            raise ValueError(f"{KEY}: {CARVEOUT_UNSUPPORTED}")
    else:
        _clear(session, report=False)
        if spec.get("smem_carveout") is not None \
                and not _clear(session, report=True)["features"] & FEATURE_CARVEOUT:
            raise ValueError(f"{KEY}: {CARVEOUT_UNSUPPORTED}")
    raw_set = pack(spec, n_inputs=n_inputs)
    status, _ms, raw = _request(session, len(raw_set), 0, extra=[raw_set], recv=64)
    if status == STATUS_FAILED:
        _reset_failed(session, status)
    rep = unpack_report(raw)
    if status or rep["error"]:
        code, words = _ERRORS.get(rep["error"], ("launch_attrs_refused", "the worker refused them"))
        raise ValueError(f"{KEY}: {words} ({code}); compute capability "
                         f"{rep['compute_capability']}, maximum window {rep['window_max_bytes']} "
                         f"bytes, maximum persisting set-aside {rep['persist_max_bytes']} bytes")
    return rep


def unused_cluster_keys(echo: dict):
    """Why the item fails when it set a cluster key and none of its launches had a cluster, or
    None: those keys act only on a clustered launch, so the run did not do what was asked."""
    asked = [k for k in ("preferred_cluster", "cluster_policy", "portable_cluster_size")
             if k in (echo.get("applied") or {})]
    if not asked or echo.get("clustered_launches", 1):
        return None
    return (f"{KEY}: {asked} act only on a launch with a cluster, and none of the item's "
            f"{echo.get('launches', 0)} launch(es) had one (launch_attrs_no_cluster): give the "
            "launch a cluster (the plan's cluster key, or __cluster_dims__ in the kernel)")


@contextlib.contextmanager
def applied(session, payload: dict, *, n_inputs: int):
    """Set the item's launch attributes around its launches -> the echo dict (filled at exit),
    or None when the item asks for none."""
    spec = normalize(payload.get(KEY))
    if spec is None:
        yield None
        return
    rep = set_attrs(session, spec, n_inputs=n_inputs)
    echo = {"applied": spec, "attributes": attributes(spec, rep),
            "compute_capability": rep["compute_capability"],
            "l2": {"window_max_bytes": rep["window_max_bytes"],
                   "persist_max_bytes": rep["persist_max_bytes"],
                   "persist_previous_bytes": rep["persist_previous_bytes"]}}
    ok = False
    try:
        yield echo
        ok = True
    finally:
        if ok:
            done = _clear(session, report=True)
            echo["launches"] = done["launches"]
            echo["clustered_launches"] = done["clustered_launches"]
            echo["l2"]["persist_after_reset_bytes"] = done["persist_bytes"]
            echo["l2"]["reset"] = True
        elif getattr(session, "_sock", None) is not None:
            # a failed launch that closed the connection already left nothing set: the worker
            # clears a client's set when it disconnects
            with contextlib.suppress(Exception):
                _clear(session, report=False)
