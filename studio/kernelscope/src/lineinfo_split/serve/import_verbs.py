"""Captured-launch replay for ktime, SASS trace and profile
(docs/IMPORT_BINARY.md §8.6). Instrumentation appends one pointer at
align8(size), checked on the instrumented cubin; cluster checks use the
dispatch-edited bytes.
"""
from __future__ import annotations

import base64
from typing import List, Optional, Tuple

from .. import sasspatch

# the KernelBox capability a profile of a ``[param_bytes]`` plan needs
PROFILE_CAPABILITY = "profile_cubin_param_bytes"


def is_import(entry) -> bool:
    return isinstance(entry, dict) and entry.get("import") is not None


def plan_rows(cfg, name: str, function: str, entry, args_spec: list,
              meta: list, plan_wire: Optional[dict], *, verb: str):
    """Bind tensor maps and hidden plan buffers before argument sizes resolve;
    only imports replay captured param_bytes."""
    plan_wire = plan_wire or {}
    pb = plan_wire.get("param_bytes")
    if not is_import(entry):
        if pb is not None:
            return None, None, (409, {
                "ok": False, "stage": "plan", "code": "plan_stale",
                "error": "the plan's evaluation replays a captured parameter "
                         "buffer, and this kernel is not an import — "
                         "re-evaluate the plan"})
        from .run import bind_plan_tensor_maps
        args_spec, meta, _unbound, err = bind_plan_tensor_maps(
            args_spec, meta, plan_wire, verb=verb)
        if err is not None:
            return None, None, err
        return args_spec, meta, None
    if not isinstance(pb, dict):
        from .run import imported_needs_launch
        code, p = imported_needs_launch(cfg, name, function)
        return None, None, (code, dict(p, verb=verb))
    from .run import apply_plan_tensor_maps
    args_spec, meta, unbound, err = apply_plan_tensor_maps(
        args_spec, meta, plan_wire)
    if err is not None:
        return None, None, err
    if unbound:
        # an import's signature is empty, so this is a plan evaluated against another kernel
        return None, None, (409, {
            "ok": False, "stage": "plan", "code": "plan_stale",
            "error": f"CUtensorMap parameter(s) {unbound} on an imported "
                     "kernel: re-evaluate the plan"})
    return args_spec, meta, None


def plan_cluster(plan_wire: Optional[dict], grid, cooperative: bool = False
                 ) -> Tuple[Optional[List[int]], Optional[tuple]]:
    """Return the evaluated cluster checked against resolved grid/cooperation."""
    cl = (plan_wire or {}).get("cluster")
    if cl is None:
        return None, None
    why = sasspatch.cluster_launch_error(cl, grid, cooperative)
    if why:
        code, _, words = why.partition(": ")
        return None, (400, {"ok": False, "stage": "request", "code": code,
                            "error": f"the plan's cluster: {words}"})
    return [int(x) for x in cl], None


def cluster_cubin(cubin: bytes, symbol: str, cluster, grid
                  ) -> Tuple[bytes, Optional[dict], Optional[tuple]]:
    """Return dispatch-edited cubin bytes and cluster info, or a cluster refusal."""
    if not cluster:
        return cubin, None, None
    from .. import cubin_cluster
    try:
        out, info = cubin_cluster.for_dispatch(cubin, symbol, cluster, grid)
    except cubin_cluster.ClusterError as e:
        return cubin, None, (409, {"ok": False, "stage": "cluster",
                                   "code": e.code, "error": e.message})
    return out, info, None


def layout_error(cubin: bytes, symbol: str, row: dict) -> Optional[str]:
    """Why the dispatched ``cubin`` lacks the captured parameter layout, or None."""
    from .import_ops import kparams_of
    want = row.get("params")
    if want is None:
        return None
    have = kparams_of(bytes(cubin), symbol)
    if have != [{"offset": int(q["offset"]), "bytes": int(q["bytes"])}
                for q in want]:
        return (f"the dispatched cubin's parameter layout for {symbol!r} is "
                f"not launch {row.get('launch')}'s ({len(want)} parameters): "
                "one captured buffer cannot drive it")
    return None


def dispatched_layout_refusal(args_spec: list, symbol: str, sides
                              ) -> Optional[tuple]:
    row = next((a for a in args_spec if isinstance(a, dict)
                and a.get("kind") == "param_bytes"), None)
    if row is None:
        return None
    for what, cub in sides:
        why = layout_error(cub, symbol, row)
        if why is not None:
            return 409, {"ok": False, "stage": "plan",
                         "code": "param_layout_mismatch",
                         "error": f"{what}: {why}"}
    return None


def param_bytes_row(cfg, name: str, symbol: str, entry, args_spec: list,
                    meta: list, plan_wire: Optional[dict], *, cubin: bytes,
                    grid, block, shmem, cooperative: bool = False,
                    judged: Optional[str] = None):
    """Append captured param_bytes after final sizing, from the gated cubin bytes."""
    if not is_import(entry):
        return None, None
    if not isinstance(cubin, (bytes, bytearray)):
        raise TypeError("param_bytes_row takes the gated cubin bytes")
    from .run import apply_plan_param_bytes
    return apply_plan_param_bytes(
        cfg, name, symbol, args_spec, meta, (plan_wire or {})["param_bytes"],
        side1=bytes(cubin), side0=None,
        launch=(list(grid), list(block), int(shmem or 0), bool(cooperative)),
        judged=judged)


def ncu_param_rows(row: dict, names: dict) -> List[dict]:
    """Captured byte gaps and address sites through the dispatch serializer, as named ncu buffers."""
    from ..mcp_exec import expand_param_bytes
    rows = expand_param_bytes(row, {index: index for index in names})
    for item in rows:
        if "ptr" in item:
            item["ptr"] = names[item.pop("idx")]
    covered = sum(len(base64.b64decode(item["bytes"])) if "bytes" in item else 8
                  for item in rows)
    size = int(row["size"])
    if covered != size:
        raise ValueError(f"the rows cover {covered} bytes, not the blob's {size}")
    return rows


def profile_capability_refusal(caps: dict) -> Optional[str]:
    """Why this KernelBox cannot profile a captured parameter buffer, or None."""
    if (caps or {}).get(PROFILE_CAPABILITY) is True:
        return None
    return (f"this KernelBox server does not advertise {PROFILE_CAPABILITY}: "
            "its ncu_profile@1 takes no byte image, so it cannot replay an "
            "imported kernel's captured parameter buffer")


def check_param_image_echo(report: dict, row: dict, args: List
                           ) -> Optional[str]:
    """Check report size and pointer count against the dispatched args; byte-gap images need an echo."""
    ptrs = sum(1 for a in args if isinstance(a, dict) and "ptr" in a)
    has_bytes = any(isinstance(a, dict) and "bytes" in a for a in args)
    pi = (report or {}).get("param_image")
    if pi is None and not has_bytes:
        return None
    if not isinstance(pi, dict):
        return "the profile's report has no param_image echo"
    size = pi.get("size")
    if type(size) is not int or size != int(row["size"]):
        return (f"the profile's param_image is {size!r} bytes; the captured "
                f"buffer is {row['size']}")
    if type(pi.get("ptrs")) is not int or pi["ptrs"] != ptrs:
        return (f"the profile's param_image re-pointed {pi.get('ptrs')!r} "
                f"address field(s); the plan has {ptrs}")
    return None


__all__ = ["PROFILE_CAPABILITY", "is_import", "plan_rows", "plan_cluster",
           "cluster_cubin", "layout_error", "param_bytes_row", "ncu_param_rows",
           "profile_capability_refusal", "check_param_image_echo"]
