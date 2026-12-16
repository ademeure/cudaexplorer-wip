"""A plan's launch attributes (docs/LAUNCH_PLAN.md 1.5c): a preferred cluster, the cluster scheduling
policy, the portable cluster size mode, an L2 access policy window over one buffer parameter, a
persisting L2 set-aside and the preferred shared-memory carveout. The vocabulary and value checks are rsi_core.launch_attrs, shared with
KernelBox. The plan check refuses a bad value by name before any dispatch; run, ktime, sass_trace
and trace carry the keys to KernelBox's ``launch_attrs``, whose echo the result reader requires.

Only keys the plan states become launch attributes, plus a replayed launch's preferred cluster
(which a replay refused before). A captured scheduling policy, size mode or access policy window
stays dropped with a note, as it always was, so an existing capture launches as it did."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

from rsi_core import launch_attrs as _rla

from .plan_eval import PlanError

KEYS = _rla.KEYS
CLUSTER_KEYS = _rla.CLUSTER_KEYS
CAPABILITY = _rla.CAPABILITY
CARVEOUT_CAPABILITY = _rla.CARVEOUT_CAPABILITY
#: the plan's window keys: the buffer parameter it covers, then the shared ones
WINDOW_KEYS = ("param",) + _rla.WINDOW_KEYS


def _refuse(msg: str, code: str):
    raise PlanError("contract", f"{msg} ({code})", code=code)


def _checked(fn, *a):
    """``fn(*a)`` with its LaunchAttrError as the plan check's refusal, by the same code."""
    try:
        return fn(*a)
    except _rla.LaunchAttrError as e:
        raise PlanError("contract", str(e), code=e.code) from None


def _buffer_bytes(rx, pi: int) -> Optional[int]:
    count = (rx.res.get(pi) or {}).get("count")
    size = rx.eb.get(rx.params[pi].get("elem"))
    return int(count) * int(size) if isinstance(count, int) and size else None


def _window(rx, w) -> dict:
    if not isinstance(w, dict):
        _refuse(f"'l2_window' must be a table {{ param = \"<buffer>\", bytes?, hit_ratio?, hit_prop?, "
                f"miss_prop? }}, got {w!r}", "bad_launch_attr")
    _checked(_rla.unknown_keys, w, WINDOW_KEYS, "l2_window")
    nm = w.get("param")
    pi = rx.by_name.get(nm) if isinstance(nm, str) else None
    if pi is None or rx.params[pi]["kind"] != "buffer":
        bufs = [p["name"] for p in rx.params if p["kind"] == "buffer"]
        _refuse(f"'l2_window'.param {nm!r} is not a buffer parameter of this kernel (buffers: {bufs})",
                "l2_window_param")
    pol = _checked(_rla.window_policy, w, "l2_window")
    have = _buffer_bytes(rx, pi)
    if have is not None and pol["offset"] + pol.get("bytes", 1) > have:
        _refuse(f"'l2_window' covers bytes {pol['offset']} to {pol['offset'] + pol.get('bytes', 1)} of "
                f"{nm!r}, which holds {have} bytes", "l2_window_range")
    # index: the parameter's position, which the run's args_spec keeps (it carries no names)
    return {"param": nm, "index": pi, **pol}


def _preferred(rx, v) -> list:
    v = _checked(_rla.preferred_cluster, v, "preferred_cluster")
    if why := _rla.preferred_vs_cluster(v, rx.cluster):
        _refuse(why, "preferred_cluster_not_multiple")
    if rx.cluster is None:
        rx.notes.append(f"preferred_cluster {v}: the plan states no cluster, so the worker checks it "
                        "against the cubin's own (__cluster_dims__) at launch")
    if why := _rla.preferred_vs_grid(v, rx.grid):
        _refuse(f"'preferred_cluster': {why}", "preferred_cluster_grid")
    return v


def resolve(rx) -> Optional[dict]:
    """The plan's launch attributes, checked, with a replayed launch's own preferred cluster where
    the plan states none -> the resolved plan's ``launch_attrs`` or None."""
    state = rx.state
    stated = {k: state[k] for k in ("cluster_policy", "portable_cluster_size", "l2_persist_bytes",
                                    "smem_carveout")
              if state.get(k) is not None}
    out = _checked(_rla.check_common, stated)
    if state.get("preferred_cluster") is not None:
        out["preferred_cluster"] = _preferred(rx, state["preferred_cluster"])
    elif rx.pb_rec is not None:
        attrs = rx.pb_rec.get("attrs") or {}
        pc = attrs.get("preferred_cluster_dim")
        # the plan's own key overrides it, so it is read only here
        if pc is not None and list(pc) != list(attrs.get("cluster_dim") or []):
            out["preferred_cluster"] = _preferred(rx, list(pc))
    if state.get("l2_window") is not None:
        out["l2_window"] = _window(rx, state["l2_window"])
    if not out:
        return None
    if rx.gpu_count != 1:
        _refuse(f"{sorted(out)} are for a one-GPU launch, and the plan's gpu_count is "
                f"{rx.gpu_count!r}", "launch_attrs_multi_gpu")
    return dict(sorted(out.items(), key=lambda kv: KEYS.index(kv[0])))


def capability_refusal(attrs: dict, enc) -> Optional[Tuple[str, str]]:
    """``(code, words)`` when the KernelBox server behind ``enc`` cannot set ``attrs``, or None."""
    if not enc.launch_attrs:
        return ("launch_attrs_unsupported", "this KernelBox server cannot set launch attributes (its "
                f"capabilities lack {CAPABILITY}): redeploy it, or take the cluster, L2 and "
                "smem_carveout launch keys out of the plan")
    if "smem_carveout" in attrs and not getattr(enc, "smem_carveout", False):
        return ("launch_attrs_carveout_unsupported", "this KernelBox server cannot set "
                f"smem_carveout (its capabilities lack {CARVEOUT_CAPABILITY}): redeploy it, or take "
                "smem_carveout out of the plan")
    return None


Slot = Callable[[int], Optional[Tuple[int, int, Optional[int]]]]


def args_slot(args_spec: Optional[list], out_index: dict) -> Slot:
    """A run item's buffer slots: parameter index -> ``(output, byte offset, member bytes or
    None)``, or None for a parameter that is no buffer. ``out_index`` is the run's (or a value
    trace's ``buf_out``), hidden rows included. A packed member has an offset and, read from
    ``args_spec`` when there is one, its own size; a whole buffer has neither."""
    from .abi import ELEM_BYTES
    from .mcp_seeds import out_slot

    def slot(pi):
        if pi not in out_index:
            return None
        oi, off = out_slot(out_index[pi])
        a = args_spec[pi] if args_spec and isinstance(pi, int) and 0 <= pi < len(args_spec) else None
        member = (int(a["count"]) * ELEM_BYTES.get(a.get("elem"), 1)
                  if isinstance(a, dict) and isinstance(a.get("pack"), dict)
                  and isinstance(a.get("count"), int) else None)
        return oi, off, member
    return slot


def item_attrs(launch_attrs: dict, slot: Slot) -> dict:
    """The item's ``launch_attrs`` (KernelBox's form). The window's parameter becomes its output,
    a packed member's offset joins the window's, and a window on a member without ``bytes`` stops
    at the member's end (``max_bytes``), never the rest of the pack, and is still capped at the
    GPU's maximum window as a whole buffer's is."""
    out = {k: v for k, v in launch_attrs.items() if k != "l2_window"}
    w = launch_attrs.get("l2_window")
    if w:
        got = slot(w.get("index"))
        if got is None:
            raise ValueError(f"l2_window: {w['param']!r} is not a buffer of this launch")
        oi, member_off, member = got
        size = {"bytes": w["bytes"]} if w.get("bytes") is not None else {}
        if not size and member is not None:
            size = {"max_bytes": member - int(w.get("offset", 0))}
            if size["max_bytes"] <= 0:
                raise ValueError(f"l2_window: offset {w.get('offset')} is past {w['param']!r}'s "
                                 f"{member} bytes")
        out["l2_window"] = {"buffer": {"output": oi}, "offset": int(w.get("offset", 0)) + member_off,
                            **size,
                            "hit_ratio": w["hit_ratio"], "hit_prop": w["hit_prop"],
                            "miss_prop": w["miss_prop"]}
    return out


def profile_refused(attrs: dict) -> dict:
    """The launch attributes of ``attrs`` a profile cannot carry. It carries smem_carveout
    (ncu_profile@1's own key), and a portable_cluster_size of "default" or "allow_non_portable"
    asks nothing its launch does not already do: the worker opts a compile-time cluster above 8
    CTAs into the non-portable size by itself (worker_launch_attrs.c cluster_dims_of), so a
    16-CTA cluster profiles as it runs (reported 2026-11-24)."""
    return {k: v for k, v in (attrs or {}).items()
            if not (k == "smem_carveout"
                    or (k == "portable_cluster_size" and v in ("default", "allow_non_portable")))}


def verb_refusal(verb: str, attrs: dict) -> str:
    """The words of a verb whose launcher cannot carry the plan's launch attributes."""
    return (f"the plan sets {sorted(attrs)} (cluster and L2 launch keys), and {verb}'s launch under "
            "Nsight Compute (ncu_profile@1) does not carry them, only smem_carveout and "
            "portable_cluster_size = \"allow_non_portable\", so it would profile another launch "
            "(launch_attrs_verb). run {bench: true}, ktime, sass_trace and trace carry them; to "
            "profile, use a named plan without the keys (plan_name)")


def echo_refusal(res: dict, asked: Optional[dict]) -> Optional[str]:
    """Why a result does not confirm the item's ``launch_attrs``, or None."""
    if not asked:
        return None
    echo = res.get("launch_attrs")
    if not isinstance(echo, dict) or echo.get("applied") != asked:
        return ("the worker did not echo the launch attributes it was sent (launch_attrs): an "
                "older kernelbox evaluator ran the kernel without them; redeploy the kernelbox MCP "
                "server and its GPU worker, or take the cluster, L2 and carveout launch keys out of "
                "the plan")
    return None
