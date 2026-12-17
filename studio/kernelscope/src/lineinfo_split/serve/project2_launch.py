"""How a project target launches: dims and arguments layered from project defaults, entry
override, plan and request.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .. import abi, gridsym
from ..occupancy import canon_arch
from . import plan_names, run
from .project2_store import _req400, artifact_reply_keys
from . import validate
from .validate import _OpConfig


def _eval_launch_dim(v, dims: Dict[str, int], what: str):
    """An int, expression string or 1-3 list of those -> concrete value(s); raises abi.DimError."""
    if isinstance(v, list):
        if not 1 <= len(v) <= 3:
            raise abi.DimError(f"{what} must have 1-3 components")
        return [int(abi.eval_dim(c, dims)) for c in v]
    return int(abi.eval_dim(v, dims))


def _entry_override(proj: dict, tid: str, function: str, qualified: Optional[str]) -> dict:
    """The per-entry config: ``target::symbol`` first, then ``target::qualified_name``, else {}."""
    entries = proj.get("entries") or {}
    for key in ([f"{tid}::{function}"] + ([f"{tid}::{qualified}"] if qualified else [])):
        v = entries.get(key)
        if isinstance(v, dict):
            return v
    return {}


def _resolve_pindex_entry(rows: List[dict], function: str):
    """The one row matching fid, exact symbol or qualified name -> ``(row, None)`` or ``(None, why)``."""
    cands = [r for r in rows
             if r.get("fid") == function or r.get("symbol") == function
             or r.get("qualified_name") == function]
    if len(cands) == 1:
        return cands[0], None
    if not cands:
        return None, (f"function {function!r} matches no entry of this target (entries: "
                      f"{sorted({r.get('qualified_name') for r in rows})[:40]})")
    return None, (f"function {function!r} is ambiguous — pass one exact symbol: "
                  + ", ".join(str(r.get("symbol") or r.get("fid"))
                              for r in cands[:20]))


def _split_fid(proj: dict, function: str, tid_hint):
    """'target::rest' splits only when the prefix is a real target: 'ns::kernel' stays a C++ name."""
    if "::" in function:
        pfx, rest = function.split("::", 1)
        if any(t.get("id") == pfx for t in proj.get("targets") or []):
            return pfx, rest
    return tid_hint, function


def _built_arch(cfg: _OpConfig, built: dict) -> Optional[str]:
    """The built target's arch: the pindex row's, else its version descriptor's (the row's own
    artifact holds that version)."""
    a = built.get("arch")
    if a:
        return a
    vid = built.get("version_id")
    if isinstance(vid, str):
        from ..versions import descriptor_of
        try:
            target = (descriptor_of(cfg.data_dir, vid, kernel=built.get("artifact_name"))
                      or {}).get("target")
        except Exception:
            return None
        return target.get("arch") if isinstance(target, dict) else None
    return None


def _arch_conflict(cfg: _OpConfig, gpu_type, built: dict, pid: str, tid: str):
    """The refusal for a known gpu_type-vs-built-arch contradiction, or None (a catalog-silent gpu_type
    passes). The GPU's arch is the cached catalog's, else the in-tree catalog's while none is cached, as
    admission resolves it (validate._named_gpu_arch): reading the cache alone, the backstop never fired
    before the boundary was probed."""
    if not isinstance(gpu_type, str) or not gpu_type:
        return None
    ga = canon_arch(validate._arch_for_gpu_type(gpu_type)
                    or validate._named_gpu_arch(gpu_type, "gpu_type")[0])
    ba = canon_arch(_built_arch(cfg, built))
    if not (ga and ba and ga != ba):
        return None
    why = (f"gpu_type {gpu_type!r} selects arch {ga}, but the target is built for {ba} — pass 'arch' or "
           "'gpu_type' on the request to rebuild for that GPU, or fix the plan's gpu_type")
    return 200, {"ok": False, "stage": "request", "project": pid, "target": tid, "error": why}


def _plan_ref_of(body: dict, pid: str, tid: str):
    """The op's ``plan`` and ``shape`` keys -> ``(ref, refusal)``; ref is False for ``plan: false``."""
    ref, why = run.normalize_plan_ref(body.get("plan", True), body.get("shape"))
    if why is not None:
        return None, why
    if ref is True:
        ref = {"project": pid, "target": tid}
    elif isinstance(ref, dict) and "project" not in ref and "program" not in ref:
        ref = {"project": pid, "target": tid, **ref}
    return ref, None


def _named_plan_missing(body: dict, ref, function: str):
    """Only a plan the REQUEST named refuses ``plan_not_found``: the entry's own main plan may not exist."""
    named = body.get("plan") not in (None, True, plan_names.MAIN_PLAN)
    if not named and body.get("shape") is None:
        return None
    return plan_names.named_plan_missing(ref, function, named=named)


def _dims_needs_plan(body: dict, plan: dict, pid: str, tid: str):
    """A REQUEST ``dims`` over the entry's plan layer -> the run op's refusal, naming project and target."""
    code, payload = run.dims_needs_plan(body["dims"], plan.get("dims"))
    return code, {**payload, "project": pid, "target": tid}


def _relabel_from(launch_from, body: dict, plan: dict, project_keys) -> dict:
    """Launch provenance per key: ``request``, ``plan``, ``project``, or the run op's own answer."""
    out = dict(launch_from or {})
    for k in list(out):
        rk = "shmem" if k == "smem" else k
        if rk in ("args", "input"):
            # args and input merge over the layers below, so a merged one names every layer it took
            took = ((["request"] if body.get(rk) is not None else [])
                    + (["plan"] if plan.get(rk) is not None else [])
                    + (["project"] if rk in project_keys else []))
            if took:
                out[k] = "+".join(took)
        elif body.get(rk) is not None:
            out[k] = "request"
        elif rk in plan:
            out[k] = "plan"
        elif rk in project_keys:
            out[k] = "project"
    return out


def _first_set(*values):
    """The first value that is not None: an explicit null at any layer means "use the layer below"."""
    for v in values:
        if v is not None:
            return v
    return None


_INPUT_LAYERS = ("project defaults", "entry override", "plan", "request")


def _input_layers(*layers):
    return [(n, v) for n, v in zip(_INPUT_LAYERS, layers) if v is not None]


def _layered_input(*layers):
    """The ``input`` layers, lowest first -> ``(merged, None)`` or ``(None, refusal)``.

    Each layer merges over the ones below per key, and per buffer in ``per_buffer``.
    """
    out, below = None, None
    for lname, lay in zip(_INPUT_LAYERS, layers):
        if lay is None:
            continue
        if not isinstance(lay, dict) or not isinstance(lay.get("per_buffer", {}), (dict, type(None))):
            return None, _req400(
                "'input' must be an object {seed?, salt?, pattern?, value?, per_buffer?: {buffer: fill}} at "
                f"every layer; the {lname}'s is not")
        out, why = run.merge_input_layers(out, lay, below or lname)
        if why is not None:
            return None, why
        below = lname
    return out, None


def _layered(*layers):
    """Shallow-merge dict layers left→right, refusing non-dict shapes."""
    out: dict = {}
    for lay in layers:
        if lay is None:
            continue
        if not isinstance(lay, dict):
            raise ValueError("must be an object")
        for k, v in lay.items():
            # Re-inserted so key order is layer order: run.args merges by index and name in order,
            # and the later layer must win.
            out.pop(k, None)
            out[k] = v
    return out


def project_launch_dimensions(proj, override, plan, body):
    """Resolve the project's ordered dimension vocabulary at its caller's gate."""
    try:
        raw = _layered(proj.get("dims"), override.get("dims"), plan.get("dims"), body.get("dims"))
    except ValueError:
        return None, None, _req400("'dims' must be an object at every layer")
    try:
        return raw, abi.resolve_dims(raw), None
    except abi.DimError as exc:
        return None, None, _req400(f"bad dims: {exc}")


def project_launch_geometry(defaults, override, plan, body, dims):
    """Resolve project dimensions once for a run or trace. Keep a symbolic grid until the GPU is known."""
    keys = ("grid", "block", "shmem")
    try:
        raw = _layered(defaults, override.get("launch"),
                       {k: plan[k] for k in keys if plan.get(k) is not None},
                       {k: body[k] for k in keys if body.get(k) is not None})
    except ValueError:
        return None, _req400("'launch'/'defaults.launch' must be objects")
    launch = {}
    try:
        for key in ("grid", "block"):
            v = raw.get(key)
            if v is not None:
                symbolic = key == "grid" and gridsym.split(v)[0] is not None
                launch[key] = v if symbolic else _eval_launch_dim(v, dims, key)
        if raw.get("shmem") is not None:
            launch["shmem"] = int(abi.eval_dim(raw["shmem"], dims))
    except (abi.DimError, gridsym.GridSymbolError) as e:
        return None, _req400(f"bad launch expression: {e}")
    return launch, None


def project_launch_buffers(proj, override, plan, body, dims, owner_dir):
    """``args`` and ``input``, each layered from project defaults, entry override, plan and request ->
    ``((args, input, input layers), None)`` or ``(None, refusal)``. Arg expressions resolve over ``dims``;
    dtype text is kept. The document's own H5 fills read the copies the carry-over pinned in
    ``owner_dir`` (launch/roots.py:project_h5_owner), as a plan's do in its plan directory."""
    from ..launch.roots import pinned_input
    defaults = proj.get("defaults") or {}
    try:
        args = _layered(defaults.get("args"), override.get("args"), plan.get("args"), body.get("args"))
    except ValueError:
        return None, _req400("'args' must be an object at every layer")
    cooked = {}
    try:
        for key, value in args.items():
            if isinstance(value, dict):
                value = {k: abi.eval_dim(v, dims) if isinstance(v, str) and k != "elem" else v
                         for k, v in value.items()}
            cooked[key] = value
    except abi.DimError as exc:
        return None, _req400(f"bad args expression: {exc}")
    layers = (pinned_input(defaults.get("input"), owner_dir), pinned_input(override.get("input"), owner_dir),
              plan.get("input"), body.get("input"))
    inp, why = _layered_input(*layers)
    return (None, why) if why is not None else ((cooked or None, inp, layers), None)


def project_launch_reply(fields, payload):
    """Project identity and launch provenance on the consumer's reply."""
    pid, tid, name, rev, function = (fields[k] for k in ("project", "target", "name", "revision", "function"))
    plan, plan_info, project_keys, auto_built, body = (fields[k] for k in
        ("plan", "plan_info", "project_keys", "auto_built", "request"))
    payload = dict(payload)
    payload.update({"project": pid, "target": tid, "revision": rev,
                    "fid": f"{tid}::{payload.get('symbol') or function}",
                    **artifact_reply_keys(name)})
    for k, v in plan_info.items():
        payload.setdefault(k, v)
    if run.launch_plan_of(plan) is not None:
        payload.setdefault("launch_plan", run.launch_plan_of(plan))
    if isinstance(payload.get("launch_from"), dict):
        payload["launch_from"] = _relabel_from(payload["launch_from"], body, plan, project_keys)
    if auto_built:
        payload["auto_built"] = True
    return payload


def admitted_build(cfg, pid, tid, built, revision):
    """The build a project request admitted (expect_version.Built), held to its index row too."""
    from .expect_version import built_of
    from .project2_store import _load_pindex
    # a target another client's save removed has no row, and the cubin check alone holds it
    return built_of(built.get("cubin_sha256"), revision,
                    lambda: _load_pindex(cfg, pid)["targets"].get(tid),
                    built.get("inline_sass_store_sha256"))


def project_launch_context(fields, cfg):
    """Keep the fresh target's signature and input provenance with its run, and the build itself,
    which another client's build of the target must not replace before the run."""
    sha = fields["built"].get("cubin_sha256")
    return run.LaunchContext(
        signature=run.built_signature_facts(fields["name"], fields["row"], sha),
        input_layers=fields["input_layers"],
        built=admitted_build(cfg, fields["project"], fields["target"], fields["built"],
                             fields["revision"]))
