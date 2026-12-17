"""A function name to its launch arguments, imported DSL kernels included.

The resolution itself is ``lineinfo_split/launch/entry.py:resolve_entry_args``, which the plan
reader shares; the serve hands it :data:`SERVE_LOOKUPS`, its imported kernels and build records."""
from __future__ import annotations

import json
from typing import Optional

from ...launch.entry import (  # noqa: F401
    EntryLookups, IMPORT_VERBS_LIVE, imported_launch, imported_needs_launch, no_source_refusal,
    resolve_entry_args, unknown_source)
from ..patches import _find_source
from ..validate import _exc_payload, refuse  # noqa: F401
from .base import bad_request, codeless_refusal  # noqa: F401


def _recorded_build(cfg, name, src_path, base):
    """The build of ``base`` that compiled the source: a pending snapshot's, else the version of
    record's (buildmemo.source_build)."""
    from ..buildmemo import source_build
    from .gates import snapshot_build
    return source_build(cfg.workdir, cfg.data_dir, name, src_path, build=snapshot_build(base))


def _at_call(name: str):
    """This module's ``name``, looked up each time the lookup is called. SERVE_LOOKUPS is built
    once at import, so a field that held the function itself would keep the original after a
    test patched the module's name (with monkeypatch or kshelpers.patch_run)."""
    def call(*args):
        return globals()[name](*args)
    call.__name__ = call.__qualname__ = name
    return call


#: what the serve knows that the plan reader does not
SERVE_LOOKUPS = EntryLookups(imported=_at_call("imported_launch"),
                             missing_source=_at_call("no_source_refusal"),
                             find_source=_at_call("_find_source"),
                             source_build=_at_call("_recorded_build"))


def serve_entry_args(cfg, name, base, function, nthreads, dims_raw,
                     stage="run", *, signature=None):
    """The launch args sassrun and profile share -> (entry, symbol, args_spec, meta, dims, refusal).

    `function` (a mangled symbol or a source name) resolves against the built
    cubin's entry catalog, ambiguity refused; args derive through the ABI binding
    (launch/entry.py:resolve_entry_args, with the serve's lookups)."""
    return resolve_entry_args(cfg, name, base, function, nthreads, dims_raw, stage,
                              signature=signature, lookups=SERVE_LOOKUPS)


def built_signature_facts(name, row, cubin_sha256):
    """The fresh project's native signature, bound to its recorded cubin."""
    if not (isinstance(row, dict) and not row.get("provisional")
            and isinstance(row.get("symbol"), str)
            and isinstance(row.get("params"), list)
            and isinstance(cubin_sha256, str) and cubin_sha256):
        return None
    return {"name": name, "symbol": row["symbol"], "params": list(row["params"]),
            "cubin_sha256": cubin_sha256}


def _wire_args(args_spec: list, entry, *, ref: bool = False) -> list:
    """args_spec for the item builder, buffers declared const marked read_only (role input), with no
    whole-buffer hash an output's mark asked for (run_digests.digest_outputs, which a plan's role can
    fool).

    A copy. `ref`: a frozen reference cubin, whose signature only a C++ symbol
    vouches for; an extern "C" reference keeps every role unset."""
    ro = entry.get("read_only_params") if isinstance(entry, dict) else None
    if not ro or (ref and entry.get("params") is None):
        return args_spec
    return [{k: v for k, v in a.items() if k != "digest"} | {"read_only": True}
            if (pi in ro and isinstance(a, dict) and a.get("kind") == "buffer"
                and not a.get("hidden")) else a
            for pi, a in enumerate(args_spec)]


#: role_warning_text's fix where no plan probes apply (a program's plans have no probes key)
NO_PROBE_FIX = "If it does so on purpose, drop the const; else drop the write."


def probe_fix(pis, meta: list, args: Optional[list] = None, plan: Optional[dict] = None) -> str:
    """role_warning_text's fix for the written const buffers ``pis`` of a run: the plan edit
    the run accepts for each, in plain words."""
    outs = plan.get("outputs") if isinstance(plan, dict) else None
    plain, unlisted, packed, packed_unlisted = [], [], [], []
    for pi in pis:
        m = meta[pi] if 0 <= pi < len(meta) and isinstance(meta[pi], dict) else {}
        nm = str(m.get("name") or f"p{pi}")
        a = args[pi] if args and 0 <= pi < len(args) and isinstance(args[pi], dict) else {}
        pk = a.get("pack")
        left_out = isinstance(outs, list) and nm not in outs
        if isinstance(pk, dict) and pk.get("group") is not None:
            bucket = packed_unlisted if left_out else packed
        else:
            bucket = unlisted if left_out else plain
        if nm not in bucket:
            bucket.append(nm)
    parts = []
    if plain:
        parts.append(f"name it in the plan's probes = {json.dumps(plain)}")
    if unlisted:
        parts.append(f"name {json.dumps(unlisted)} in both the plan's outputs and its probes, "
                     "since its outputs leave them out")
    if packed:
        parts.append(f"{json.dumps(packed)} sit in a pack group, which is one buffer, so give "
                     "each a buffer of its own, then name it in probes")
    if packed_unlisted:
        parts.append(f"{json.dumps(packed_unlisted)} sit in a pack group, which is one buffer, "
                     "so give each a buffer of its own, then name it in both the plan's outputs "
                     "and its probes, since its outputs leave them out")
    if not parts:
        return NO_PROBE_FIX
    # the plan wire does not say whether the plan bound buffers by position, which a const probe
    # needs by name (plan_eval._probes_set), so the advice says it for that case
    return ("If it does so on purpose and the values change every launch (a counter, a flag, a "
            "stamp log), make it a probe: " + "; ".join(parts) + ". If the plan binds buffers by "
            "position in 'inputs' or 'outputs', bind them by name in 'args' first. The run then "
            "returns a probe unverified and the bench check leaves it out, so its values no "
            "longer withhold the timing. Else drop the const or the write.")


def role_warning_text(named: list, fix: str = NO_PROBE_FIX) -> Optional[str]:
    """One line for KernelBox's "role input, but the kernel wrote it" warnings, or None; ``fix``
    says what to do (probe_fix for a run's plan)."""
    if not named:
        return None
    bufs = ", ".join(b for b, _w in named)
    return (f"{bufs}: sent to KernelBox as read-only (role input) because the built kernel "
            "declares a pointer to const, but KernelBox saw the bytes change during the first "
            "launch, so the kernel writes through that pointer (a const_cast, or a SASS edit). "
            f"{fix} "
            "benchmark.l2_note left it out of the written buffers. "
            "KernelBox: " + " | ".join(w for _b, w in named))


def _role_warning(sides, meta, args=None, plan=None) -> Optional[str]:
    """role_warning_text for one reply's runs; `sides` is [(label or None, RunResult)], and
    `args` and `plan` (the run's args_spec and plan wire) choose the probe advice."""
    from ...mcp_result import role_input_written
    named, pis = [], []
    for label, rr in sides:
        res = getattr(rr, "mcp_result", None)
        params = getattr(rr, "output_params", None) or {}
        for oi, w in role_input_written(res):
            who = ", ".join(
                str((meta[pi] or {}).get("name") or f"p{pi}")
                if pi < len(meta) and isinstance(meta[pi], dict) else f"p{pi}"
                for pi in params.get(oi) or ()) or f"outputs[{oi}]"
            named.append((f"{who} ({label})" if label else who, w))
            pis += [pi for pi in params.get(oi) or () if pi not in pis]
    return role_warning_text(named, probe_fix(pis, meta, args, plan) if pis else NO_PROBE_FIX)


def _dispatch_note(rr) -> dict:
    """What a run dispatched when not the cubin itself (an injected cluster); {} otherwise."""
    inj = getattr(rr, "cluster_injected", None)
    if not inj:
        return {}
    return {"cluster_injected": list(inj.get("cluster") or []),
            "cluster_injected_by": inj.get("by"),
            "dispatched_sha256": getattr(rr, "dispatched_cubin_sha256", None)}


def import_run_block(cfg, name: str, symbol: str, pb_block) -> dict:
    """A dry run's `import` block: what a run of the imported kernel replays, or why not yet."""
    from ..import_ops import launch_rows, read_marker
    m = read_marker(cfg.workdir, name) or {}
    rows = launch_rows(cfg.workdir, name)
    cur = [r["id"] for r in rows if r.get("cubin_sha256") == m.get(
        "cubin_sha256") and r.get("symbol") == symbol]
    out = {"subject": m.get("subject"), "dsl": m.get("dsl"),
           "base_cubin_sha256": m.get("cubin_sha256"), "launches": len(rows),
           "launches_of_this_build": cur[-8:], "runnable": pb_block is not None}
    if pb_block is None:
        out["needs"] = ("a [param_bytes] plan (POST /api/plan_generate {write: true})" if cur else
                        "a captured launch (kscope_capture, KSCOPE_LAUNCH)")
    return out


def apply_plan_param_bytes(cfg, name: str, symbol: str, args_spec: list,
                            meta: list, pb: dict, *, side1, side0=None,
                            launch=None, judged=None):
    """The plan's param_bytes row onto the spec, in place -> (refusal, record block).

    Re-checked against what will run, since an artifact can change under a fresh-looking plan: the
    launch is still stored for the current base cubin with these bytes, its symbol and KPARAM_INFO
    match every cubin that runs, there is no unresolved address or unacknowledged pointer table, and
    every site binds a buffer of this spec. `judged` is the base cubin the gate passed: a re-import
    cut off between the artifact and import.json would otherwise replay the old launch on the new
    cubin."""
    from ..import_ops import kparams_of, read_launch, read_marker

    def _stale(code, why, **extra):
        return (409, {"ok": False, "stage": "plan", "code": code,
                      "error": why,
                      "hint": "capture a launch of the current build, then regenerate the plan "
                              "(POST /api/plan_generate {write: true})", **extra}), None
    lid = pb.get("launch")
    m = read_marker(cfg.workdir, name) or {}
    if pb.get("cubin_sha256") != m.get("cubin_sha256"):
        return _stale("plan_stale",
                      f"the plan replays launch {lid}, captured on cubin "
                      f"{str(pb.get('cubin_sha256'))[:16]}…; {name!r}'s base cubin is now "
                      f"{str(m.get('cubin_sha256'))[:16]}… (a rebuild is a new base: its grid, "
                      "block, smem or cluster may no longer fit)")
    if judged is not None and pb.get("cubin_sha256") != judged:
        return _stale("plan_stale",
                      f"the plan replays launch {lid}, captured on cubin "
                      f"{str(pb.get('cubin_sha256'))[:16]}…; the base cubin this run checked is "
                      f"{str(judged)[:16]}… (the last import did not finish, or it is a new build)")
    rec = read_launch(cfg.workdir, name, lid) if isinstance(lid, str) else None
    if rec is None:
        return _stale("unknown_launch", f"the plan's launch {lid!r} is not "
                      f"stored for {name!r} any more")
    import base64 as _b64
    try:
        same = (_b64.b64decode(rec.get("param_bytes") or "")
                == _b64.b64decode(pb.get("bytes_b64") or ""))
    except (ValueError, TypeError):
        same = False
    if not same or rec.get("cubin_sha256") != pb.get("cubin_sha256"):
        return _stale("plan_stale", f"the plan's bytes are not launch {lid}'s")
    if pb.get("symbol") != symbol or rec.get("symbol") != symbol:
        return _stale("launch_other_kernel",
                      f"launch {lid} is of kernel {rec.get('symbol')!r}; "
                      f"this run launches {symbol!r}")
    want = [{"offset": int(q["offset"]), "bytes": int(q["bytes"])} for q in rec.get("params") or []]
    for what, cub in (("the cubin this run launches", side1), ("the comparison's side 0", side0)):
        if cub is None:
            continue
        try:
            raw = cub if isinstance(cub, (bytes, bytearray)) else open(cub, "rb").read()
        except OSError:
            return _stale("plan_stale", f"{what} cannot be read")
        if kparams_of(bytes(raw), symbol) != want:
            return _stale("param_layout_mismatch",
                          f"{what} does not have launch {lid}'s parameter layout ({len(want)} "
                          "parameters): one captured buffer cannot drive it")
    if launch is not None:
        # The effective launch after every layer: a replay launches the captured geometry.
        g, b, sm, coop = launch
        cap = (list(rec.get("grid") or []), list(rec.get("block") or []),
               int(rec.get("smem_dynamic") or 0))
        if (list(g), list(b), int(sm or 0)) != cap:
            return refuse(409, "request", "launch_geometry_mismatch",
                          f"this run would launch grid {list(g)}, block {list(b)}, smem {sm}; "
                          f"launch {lid} was captured with grid {cap[0]}, block {cap[1]}, smem "
                          f"{cap[2]}: a replay launches the captured geometry",
                          hint="drop grid/block/shmem from the request"), None
        if coop:
            return refuse(409, "request", "cooperative_param_bytes",
                          "a cooperative launch cannot replay a captured parameter buffer (the "
                          "driver refuses the param-buffer ABI for cooperative kernels)"), None
    if rec.get("unresolved"):
        return _stale("unmapped_pointer",
                      f"launch {lid} holds device address(es) no plan can re-point, at parameter "
                      f"byte(s) {[u.get('at') for u in rec['unresolved']]}")
    acked = set(pb.get("not_pointer_tables") or [])
    open_t = [t for t in rec.get("pointer_tables") or []
              if isinstance(t, dict) and t.get("buffer") not in acked]
    if open_t:
        return _stale("pointer_table",
                      "launch %s saw live device addresses inside %s: a table of pointers replays "
                      "stale addresses — check them, and list the coincidences in [param_bytes] "
                      "not_pointer_tables" % (lid, [
                          (t.get("buffer"), t.get("hits"),
                           list(t.get("first") or [])[:4]) for t in open_t]))
    by_name = {mm.get("name"): i for i, mm in enumerate(meta)
               if args_spec[i].get("kind") == "buffer"}
    pats = []
    for p in pb.get("patches") or []:
        bi = by_name.get(p.get("buffer"))
        if bi is None:
            return _stale("plan_stale", f"patch at {p.get('at')} names buffer {p.get('buffer')!r}, "
                                        "which is not a buffer of this run — re-evaluate the plan")
        pats.append({"at": int(p["at"]), "buffer": bi, "offset": int(p.get("offset") or 0),
                     "kind": p.get("kind", "ptr"), "align": int(p.get("align") or 1),
                     "reach": int(p.get("reach") or 0),
                     "captured_offset": int(p.get("captured_offset") or 0)})
    row = {"kind": "param_bytes", "size": int(pb["size"]), "bytes_b64": pb["bytes_b64"],
           "patches": pats, "launch": lid, "symbol": symbol, "cubin_sha256": pb.get("cubin_sha256"),
           "params": want}
    if acked:
        row["not_pointer_tables"] = sorted(acked)
    args_spec.append(row)
    sites = [{"at": q["at"], "buffer": meta[q["buffer"]]["name"],
              "offset": q["offset"], "kind": q["kind"]} for q in pats]
    meta.append({"name": "[param_bytes]", "kind": "param_bytes",
                 "type": f"[param_bytes] {row['size']} B, {len(pats)} address site(s)",
                 "size": row["size"], "launch": lid, "patches": sites})
    cap = rec.get("captured") or {}
    block = {"launch": lid, "size": row["size"], "sites": len(pats), "patches": sites,
             "captured": {k: cap.get(k) for k in ("at", "host", "gpu", "sm", "via")}}
    return None, block
