"""Hermetic import metadata for plan reads (docs/IMPORT_BINARY.md §8.8): KPARAM
sites, bindings, pointer tables and cluster dims, plus whether a saved plan is
stale. Generated defaults replay the build's newest launch and are never stale.
"""
from __future__ import annotations

from typing import Optional

_FIRST_MAX = 8


def _plan_table(fmt: Optional[str], src: Optional[str],
                resolved: Optional[dict]) -> tuple:
    """param_bytes and cluster from TOML text or evaluated Python."""
    if fmt == "toml" and isinstance(src, str):
        import tomllib
        try:
            doc = tomllib.loads(src)
        except tomllib.TOMLDecodeError:
            doc = None
        if isinstance(doc, dict):
            pb = doc.get("param_bytes")
            cl = doc.get("cluster")
            return (pb if isinstance(pb, dict) else None,
                    list(cl) if isinstance(cl, list) else None)
    res = resolved if isinstance(resolved, dict) else {}
    pb = res.get("param_bytes")
    cl = res.get("cluster")
    return (pb if isinstance(pb, dict) else None,
            list(cl) if isinstance(cl, list) else None)


def _summary(rec: dict, lid: str, base: Optional[str]) -> dict:
    cap = rec.get("captured") or {}
    attrs = rec.get("attrs") or {}
    import base64
    try:
        size = len(base64.b64decode(rec.get("param_bytes") or ""))
    except (ValueError, TypeError):
        size = None
    from ..plan_eval import PlanError, replay_attr_notes
    try:
        notes, refused = replay_attr_notes(attrs), None
    except PlanError as e:
        notes, refused = [], {"code": getattr(e, "code", None) or "bad_attr",
                              "why": str(e)}
    out = {"id": lid, "symbol": rec.get("symbol"),
           "cubin_sha256": rec.get("cubin_sha256"),
           "current": rec.get("cubin_sha256") == base,
           "captured": {k: cap.get(k) for k in ("at", "host", "gpu", "sm",
                                                 "via", "api", "driver")
                        if cap.get(k) is not None},
           "grid": rec.get("grid"), "block": rec.get("block"),
           "smem_dynamic": rec.get("smem_dynamic"),
           "cluster": list(attrs.get("cluster_dim") or [1, 1, 1]),
           "size": size, "params": len(rec.get("params") or []),
           "notes": notes}
    if refused:
        out["refused"] = refused
    return out


def _sites(rec: dict, pb: Optional[dict]) -> list:
    params = rec.get("params") or []
    bufs = {b.get("name"): b for b in rec.get("buffers") or []
            if isinstance(b, dict)}
    bound = {}
    for p in (pb or {}).get("patches") or []:
        if isinstance(p, dict) and isinstance(p.get("at"), int):
            bound[p["at"]] = p
    out, maps = [], 0
    for p in sorted(rec.get("patches") or [], key=lambda q: int(q["at"])):
        at = int(p["at"])
        k = next((i for i, q in enumerate(params)
                  if int(q["offset"]) <= at < int(q["offset"]) + int(q["bytes"])),
                 None)
        b = bufs.get(p.get("buffer")) or {}
        row = {"at": at, "kind": p.get("kind", "ptr"), "param": k,
               "param_offset": (at - int(params[k]["offset"])
                                if k is not None else None),
               "buffer": p.get("buffer"), "offset": int(p.get("offset") or 0),
               "align": p.get("align"), "bytes": b.get("bytes")}
        for key in ("arg", "dtype", "role", "shape", "source"):
            if b.get(key) is not None:
                row[key] = b[key]
        if row["kind"] == "tensor_map":
            row["map"] = maps
            maps += 1
        if at in bound:
            q = bound[at]
            # an omitted offset is the captured one (§8.5)
            row["bound"] = {"buffer": q.get("buffer"),
                            "offset": q.get("offset", row["offset"])}
        out.append(row)
    return out


def _stale(rec: Optional[dict], lid, ctx: dict, sym: Optional[str],
           newest: Optional[str]) -> Optional[dict]:
    base = ctx.get("base_cubin_sha256")
    if newest:
        fix = (f"regenerate the plan from launch {newest}, captured on this "
               "build ([reset plan])")
        action = "regenerate"
    else:
        fix = ('No launch was captured for this build. Import a capture with a recorded launch, then regenerate the plan.')
        action = "capture"

    def out(code, why):
        return {"code": code, "why": why, "fix": fix, "action": action}
    if rec is None:
        return out("unknown_launch",
                   f"the plan replays launch {lid!r}, which is not stored for "
                   "this artifact any more")
    if rec.get("cubin_sha256") != base:
        return out("plan_stale",
                   f"the plan replays launch {lid}, captured on cubin "
                   f"{str(rec.get('cubin_sha256'))[:12]}…; this artifact's "
                   f"build is now cubin {str(base)[:12]}… (a rebuild is a "
                   "new base: its grid, block, smem or cluster may no longer "
                   "fit)")
    if sym is not None and rec.get("symbol") != sym:
        return out("launch_other_kernel",
                   f"the plan replays launch {lid} of kernel "
                   f"{rec.get('symbol')!r}; this plan is for {sym!r}")
    kparams = ctx.get("kparams")
    got = [{"offset": int(q["offset"]), "bytes": int(q["bytes"])}
           for q in rec.get("params") or []]
    # plan_eval.resolve_param_bytes' rule: no readable KPARAM_INFO for the kernel is stale too
    if isinstance(kparams, dict) and (kparams.get(rec.get("symbol")) is None
                                      or got != kparams.get(rec.get("symbol"))):
        return out("plan_stale",
                   f"launch {lid}'s parameter layout is not this build's "
                   "KPARAM_INFO for its kernel")
    return None


def plan_import_block(cfg, sub: dict, fmt: Optional[str], src: Optional[str],
                      resolved: Optional[dict],
                      saved: bool = True) -> Optional[dict]:
    """The hermetic import view; only saved plans can be stale."""
    from .plan_import import import_plan_context
    try:
        ctx = import_plan_context(cfg, sub)
    except (OSError, ValueError):
        ctx = None
    if ctx is None:
        return None
    base = ctx.get("base_cubin_sha256")
    sym = ctx.get("symbol")
    launches = ctx.get("launches") or {}
    order = [lid for lid in ctx.get("order") or [] if lid in launches]
    mine = [lid for lid in order
            if launches[lid].get("cubin_sha256") == base
            and launches[lid].get("symbol") == sym]
    newest = mine[-1] if mine else None
    pb, plan_cluster = _plan_table(fmt, src, resolved)
    lid = pb.get("launch") if pb else None
    lid = lid if isinstance(lid, str) else None
    rec = launches.get(lid) if lid else None
    stale = _stale(rec, lid, ctx, sym, newest) if (pb and saved) else None
    shown_id = lid if rec is not None else (None if pb else newest)
    shown = launches.get(shown_id) if shown_id else None
    npt = (pb or {}).get("not_pointer_tables")
    out = {"symbol": sym, "base_cubin_sha256": base,
           "launches": len(order), "of_this_build": mine[-8:],
           "newest": newest, "plan_launch": lid,
           "launch": _summary(shown, shown_id, base) if shown else None,
           "sites": _sites(shown, pb) if shown else [],
           "pointer_tables": [
               {"buffer": t.get("buffer"), "hits": t.get("hits"),
                "first": list(t.get("first") or [])[:_FIRST_MAX]}
               for t in (shown or {}).get("pointer_tables") or []
               if isinstance(t, dict)],
           "acked": sorted(x for x in npt if isinstance(x, str))
           if isinstance(npt, list) else [],
           "unresolved": [
               {k: u.get(k) for k in ("at", "value", "why")}
               for u in (shown or {}).get("unresolved") or []
               if isinstance(u, dict)],
           "cluster": {"captured": (list((shown.get("attrs") or {}).get(
                                        "cluster_dim") or [1, 1, 1])
                                    if shown else None),
                       "plan": plan_cluster},
           "stale": stale}
    return out


__all__ = ["plan_import_block"]
