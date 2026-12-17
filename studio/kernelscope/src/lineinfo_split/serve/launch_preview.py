"""POST /api/launch_preview: the launch facts a verb would use, executing nothing.

Facts come from the run owner's hermetic query, fed only allowlisted launch
fields: no plan is evaluated and nothing compiles, dispatches, calls the
boundary or persists. The reply separates run-layer placeholders from the verb's
own provenance (trace applies its own shared-memory and GPU policy). Subject
refusals are 200 answers; a malformed envelope is 400; this route never 404s.
"""
import contextlib
import os
from typing import Tuple

from ..sasspatch import shmem_over_arch_cap
from ..source_text import file_refusal
from .launch_spec import MAX_SMEM
from .patches import _find_source
from .run.gpu import in_tree_sm_arch
from .run import (LAUNCH_VERBS, TemplateDefs,
                  needs_dynamic_smem, no_trace_source, preview_launch_facts, build_unit,
                  pick_trace_kernel, trace_plan_gpu, validated_gpu_type,
                  where_block, plan_reply_of, launch_plan_reply, resolve_launch,
                  trace_input_rule, unresolved_smem_refusal)
from .validate import _OpConfig, _exc_payload, _req_name, _validated_arch

# the only keys a preview passes to fact acquisition: an allowlist drops every
# execution shape by construction (``patch_id`` does not change the arch)
_FORWARDED = ("name", "function", "grid", "block", "shmem", "dims", "args",
              "input", "gpu_type", "stored_launch",
              # a launch mode: without it a profile/trace preview answers ok for a refused request
              "cooperative",
              # a layer choice, like `stored_launch`
              "plan",
              "shape")

# the forwarded keys, the verb and trace's `smem`: anything else is refused, not dropped
LAUNCH_PREVIEW_KEYS = frozenset(_FORWARDED) | {"verb", "smem"}


def _trace_kernels(cfg: _OpConfig, name: str, function: str, arch=None):
    """``(kernels, needs_smem, None)`` as ``/api/trace`` uses them, or
    ``(None, None, refusal)``. The trace takes ``smem`` per kernel only for
    kernels declaring ``extern __shared__`` (read from each kernel's defining
    file, since a header's is invisible in the main TU)."""
    from .import_ops import imported_refusal, is_imported
    _imp = is_imported(cfg, name)
    if _imp is not None:
        # the trace's import refusal, as an answer
        return None, None, (200, imported_refusal(
            name, _imp, "/api/trace (the value trace instruments the "
            "source)")[1])
    src_path = _find_source(cfg, name)
    if src_path is None:
        # the trace's 404, as an answer: this route never 404s
        return None, None, (200, no_trace_source(name))
    bad = file_refusal(src_path, os.path.basename(src_path))     # by name, as the trace refuses it
    if bad is not None:
        return None, None, (200, bad)
    from .buildmemo import discovery_kw
    disc = discovery_kw(cfg.workdir, cfg.data_dir, name, src_path)
    try:
        from ..gdb_validate import list_kernel_defs
        kdefs = list_kernel_defs(src_path, **disc)
    except Exception as e:
        # an unparsable source refuses, as the trace does, as an answer
        return None, None, (200, _exc_payload("list-kernels", e))
    available = list(dict.fromkeys(n for n, _ in kdefs))
    def_file: dict = {}
    for _n, _f in kdefs:
        if _n not in def_file and _f:
            def_file[_n] = os.path.realpath(_f)
    # one unambiguous symbol match or the trace's refusal, never a guess
    tdefs = TemplateDefs(src_path, **disc)
    kernel, refusal = pick_trace_kernel(function, available, tdefs)
    if refusal is not None:
        return None, None, refusal
    for _n, _f in (tdefs.read or ()):
        # a template's instantiation: the template's defining file
        if _n == kernel and _f and kernel not in def_file:
            def_file[kernel] = os.path.realpath(_f)
    unit = build_unit(cfg, name, src_path, arch=arch)
    return (kernel,), (lambda k: needs_dynamic_smem(def_file.get(k, src_path), k, unit)), None


def _op_launch_preview(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """What a verb WOULD launch for this artifact: grid, block, args and the layer each field came from (request, plan, stored launch, default); nothing runs."""
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    verb = body.get("verb", "run")
    if not isinstance(verb, str) or verb not in LAUNCH_VERBS:
        return 400, {"ok": False, "stage": "request",
                     "error": f"'verb' must be one of {list(LAUNCH_VERBS)} "
                              f"(got {verb!r}) — a preview is a statement "
                              "about ONE op, which is the only reason it can "
                              "be honest"}
    function = body.get("function")
    if not isinstance(function, str) or not function:
        return 400, {"ok": False, "stage": "request",
                     "error": "missing 'function' (the kernel this preview "
                              "is about)"}
    use_stored = body.get("stored_launch", True)
    if not isinstance(use_stored, bool):
        return 400, {"ok": False, "stage": "request",
                     "error": "'stored_launch' must be a boolean (false "
                              "previews a launch that bypasses the per-kernel "
                              "record) or absent"}
    # the bytes from either spelling (trace 'smem', sassrun/profile 'shmem')
    _sm, _sh = body.get("smem"), body.get("shmem")
    if _sm is not None and _sh is not None and not (
            type(_sm) is type(_sh) and _sm == _sh):
        return 400, {"ok": False, "stage": "request",
                     "error": "'smem' and 'shmem' both given and differ "
                              f"({_sm!r} vs {_sh!r}) — send one"}
    smem_raw = _sh if _sh is not None else _sm
    smem_explicit = smem_raw is not None
    if smem_explicit and (isinstance(smem_raw, bool)
                          or not isinstance(smem_raw, int)):
        return 400, {"ok": False, "stage": "request",
                     "error": "'shmem'/'smem' must be an int (dynamic "
                              "shared-memory bytes) or absent"}
    # the trace's 0..MAX_SMEM range, re-applied since its bytes skip the
    # fact query; the refusal is a 200 answer
    if (verb == "trace" and smem_explicit
            and not 0 <= smem_raw <= MAX_SMEM):
        return 200, {"ok": False, "stage": "request", "preview": True,
                     "verb": verb,
                     "error": "'smem' must be an int 0..233472 (dynamic "
                              "shared-memory bytes) or absent"}
    run_body = {k: body[k] for k in _FORWARDED if k in body}
    run_body.pop("shmem", None)
    if smem_explicit and verb != "trace":
        run_body["shmem"] = smem_raw
    # under trace the bytes skip the fact query: sassrun caps them per block,
    # while /api/trace allows launch_spec.MAX_SMEM
    if verb == "build":
        # a build uses no launch layer: request `dims` or a named plan is the run's question
        run_body.pop("dims", None)
        run_body.pop("shape", None)
        if isinstance(run_body.get("plan"), (dict, str)):
            run_body.pop("plan")
    # the same run-layer placeholders without entering a handler; trace does not inherit input
    with (trace_input_rule() if verb == "trace"
          else contextlib.nullcontext()):
        facts, refusal = preview_launch_facts(cfg, name, function, body=run_body)
    if refusal is not None:
        out = dict(refusal[1])
        out["ok"] = False
        out["preview"] = True
        out["verb"] = verb
        out.setdefault("stage", "preview")
        return 200, out
    # the verb's own ranks from resolve_launch(verb), not reused from the fact query
    kernels: tuple = ()
    needs_smem = None
    # every trace preview lists kernels, as op_trace does (the plan layer is per kernel)
    if verb == "trace":
        # the arch the trace compiles for, as /api/trace validates it
        kernels, needs_smem, refusal = _trace_kernels(
            cfg, name, function, arch=_validated_arch(run_body, cfg, runs=True)[0])
        if refusal is not None:
            out = dict(refusal[1])
            out["preview"] = True
            out["verb"] = verb
            return 200, out
    res, refusal = resolve_launch(
        cfg, name, run_body, verb=verb, use_stored=use_stored,
        kernels=kernels, needs_smem=needs_smem,
        smem=(smem_raw or 0), smem_explicit=smem_explicit,
        # the trace keeps a mangled selection's symbol
        symbols=({kernels[0]: function} if kernels
                 and str(function or "").startswith("_Z")
                 and function != kernels[0] else None),
        # a preview never evaluates a plan: missing or stale is `plan_pending`
        evaluate_plan=False)
    if refusal is not None:
        out = dict(refusal[1])
        out["preview"] = True
        out["verb"] = verb
        return 200, out
    if verb == "trace":
        # the trace's own smem refusals, through the function the op calls
        smem_refusal = unresolved_smem_refusal(
            res, smem_explicit=smem_explicit, use_stored=use_stored)
        if smem_refusal is not None:
            out = dict(smem_refusal[1])
            out["preview"] = True
            out["verb"] = verb
            return 200, out
    # tensor maps: the fact query answers while one is unbound, so the preview
    # must refuse as the launching verb would
    if verb != "build" and facts.get("tensor_maps_unbound"):
        return 200, {"ok": False, "stage": "plan",
                     "code": "tensor_map_unbound", "preview": True,
                     "verb": verb,
                     "error": f"CUtensorMap parameter(s) "
                              f"{facts['tensor_maps_unbound']} have no binding: "
                              "a tensor map is bound only by the launch plan "
                              "(plan_generate {name, function, format: "
                              "\"toml\", comments: true} lists a "
                              "tensor_map row's keys)"}
    launch = dict(facts["launch"])
    where = facts.get("where")
    if verb == "trace":
        # placeholder and provenance must agree here, since trace inherits it
        k0 = kernels[0] if kernels else None
        launch["shmem"] = (smem_raw if smem_explicit
                           else res.plan_smem[k0] if k0 in res.plan_smem
                           else res.smem.get(k0, 0) if k0 else 0)
        # the GPU is the trace's too: it compiles a copy for `gpu_type`, so the
        # fact query's `where` may not apply
        plan_gpu = trace_plan_gpu(run_body, res)
        _gt, _gt_err = validated_gpu_type(plan_gpu or run_body, cfg)
        if _gt_err is not None and plan_gpu is not None:
            out = dict(_gt_err[1])
            out["preview"] = True
            out["verb"] = verb
            return 200, out
        if _gt_err is None:
            where = where_block(_gt, None)
            if plan_gpu is not None and isinstance(res.launch_from, dict):
                res.launch_from["gpu_type"] = "plan"
            # the trace builds its own copy: only the dynamic bytes are known here, for every
            # kernel a whole-file trace launches
            _arch = where.get("gpu_arch") or in_tree_sm_arch(_gt)
            why = None
            for k in (kernels or [None]):
                k_smem = (launch["shmem"] if k is None or k == k0
                          else smem_raw if smem_explicit
                          else res.plan_smem[k] if k in res.plan_smem else res.smem.get(k, 0))
                why = why or shmem_over_arch_cap(k_smem, _arch)
            if why is not None:
                return 200, {"ok": False, "stage": "request", "preview": True,
                             "verb": verb, "code": "smem_over_arch_limit",
                             "error": f"{_gt} cannot launch this block: {why}"}
    plan_info = plan_reply_of(res)
    pending_next = {}
    nthreads = facts.get("nthreads")
    if plan_info.get("plan_pending"):
        # A run evaluates the plan first, so a value only the default layer holds is not what
        # it would launch, and showing it read as the plan's launch. Trace's provenance names the
        # bytes smem where the launch says shmem.
        def default(k):
            return res.launch_from.get(k, res.launch_from.get("smem" if k == "shmem" else k)) == "default"
        launch = {k: (None if default(k) else v) for k, v in launch.items()}
        if launch.get("grid") is None or launch.get("block") is None:
            nthreads = None                 # grid times block, so it is no launch's count either
        pend = plan_info["plan_pending"][0]
        shape = pend.get("shape")
        pending_next = {"next": f"A run evaluates the plan first, because {pend.get('why') or 'it is pending'}, "
                                "so this preview shows that evaluation's launch only where it has one. "
                                f"Call plan_eval {{name: {name!r}, function: {function!r}"
                                + (f", shape: {shape!r}" if shape else "") + "}, then preview again."}
    return 200, {
        "ok": True, "stage": "preview", "preview": True, "verb": verb,
        "name": name, "function": function,
        "symbol": facts.get("symbol"), "demangled": facts.get("demangled"),
        # what the layers below hold, rendered as the placeholder under the verb's `launch_from`
        "launch": launch,
        "launch_from": res.launch_from,
        "stored_launch": res.stored_used,
        # a plan a run would evaluate first, and why: values above are its last evaluation's
        **plan_info, **pending_next, **launch_plan_reply(res),
        # parameters the plan names otherwise, bound by position
        **({"plan_args_renamed": facts["plan_args_renamed"]}
           if facts.get("plan_args_renamed") else {}),
        "params": facts.get("params"),
        "input": {"resolved": facts.get("inputs")},
        "nthreads": nthreads,
        **({"dims": facts["dims"]} if facts.get("dims") else {}),
        # the arch from the cubin's ELF; the artifact json's can be stale
        "where": where,
        "limits": facts.get("limits"),
    }
