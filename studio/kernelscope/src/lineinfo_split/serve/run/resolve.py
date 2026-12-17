"""The launch resolver: which layer (request, plan, record, default) supplies each
launch field, for every verb and its preview."""
from __future__ import annotations

import contextlib
import contextvars
import os
from typing import Optional

from ... import sasspatch
from ...launch.inputs import arg_index
from .. import launch_spec as _launch_spec_mod
from ..launch_spec import functions_view as _spec_functions_view
from ..validate import _OpConfig, _check_launch_bounds, _dim, refuse
from .base import _LAUNCH_SPEC_INHERITED, bad_request, _load_launch_specs, codeless_refusal, req400
from .kernel_source import (artifact_function_names, _instance_symbol, launch_spec_key,
                            source_kernel_candidates)
from .gpu import literal_grid_value
from .inputs import normalize_arg_keys


def _trace_launch_for(kernel: str, stored, defaults: dict, explicit: set):
    """A kernel's trace launch: the stored spec under the request's own keys -> (launch, refusal).

    A stored `input` is not inherited, since it would re-key every comparison of
    an unchanged request; it is flagged as `stored_input` instead."""
    eff = {"grid": defaults["grid"], "block": defaults["block"], "smem": defaults["smem"],
           "args": defaults["args"], "input": defaults["input"], "dims": defaults["dims"],
           "inherited": [], "block_defaulted": "block" not in explicit}

    def _bad(msg):
        return None, codeless_refusal(500, "launch-spec-store",
                              f"stored launch spec for {kernel!r}: {msg} — fix or delete the "
                              "store, or pass 'stored_launch': false to bypass it")

    if stored is None:
        return eff, None
    if not isinstance(stored, dict):
        return _bad("entry must be an object")
    stored = {k: v for k, v in stored.items() if v is not None}
    if stored.get("input") and "input" not in explicit:
        eff["stored_input"] = True
    for key in ("grid", "block"):
        if key not in stored or key in explicit:
            continue
        try:
            eff[key] = _dim(stored[key], defaults[key])
        except (ValueError, TypeError) as e:
            return _bad(str(e))
        eff["inherited"].append(key)
        if key == "block":
            eff["block_defaulted"] = False
    why = _check_launch_bounds(eff["grid"], eff["block"])
    if why is not None:
        return _bad(why)
    if "shmem" in stored and "smem" not in explicit:
        sm = stored["shmem"]
        if not (isinstance(sm, int) and not isinstance(sm, bool) and 0 <= sm <= (228 << 10)):
            return _bad("'shmem' must be an int 0..233472")
        eff["smem"] = sm
        eff["inherited"].append("smem")
    for key in ("args", "dims"):
        if key == "args" and key in explicit and isinstance(
                stored.get("args"), dict) and stored["args"] \
                and isinstance(eff["args"], dict):
            # Request args merge over the record's per parameter, as on the run; the plan
            # outranks the record whole.
            merged_args, why = merge_args_layers(stored["args"], eff["args"], "launch-spec store")
            if why is not None:
                return None, why
            eff["args"] = merged_args
            eff["args_over"] = "launch_spec"
            continue
        if key not in stored or key in explicit:
            continue
        if not isinstance(stored[key], dict):
            return _bad(f"{key!r} must be an object")
        if not stored[key]:
            # Inheriting an empty override would still re-key the capture domain.
            continue
        eff[key] = stored[key]
        eff["inherited"].append(key)
    return eff, None


_MAX_TRACE_SMEM = _launch_spec_mod.MAX_SMEM


def unresolved_smem_refusal(res, *, smem_explicit: bool, use_stored: bool):
    """The trace's "this kernel would fault" refusal or None; launch_preview uses the same words."""
    # A plan-set 0 stays 0: the plan outranks the record.
    unresolved = [k for k in res.needy
                  if not (res.plan_smem[k] if k in res.plan_smem
                          else res.smem.get(k))]
    # an explicit or plan-set smem, 0 included, or stored bytes settle a kernel nobody can read
    blind = [k for k in res.smem_unknown if not smem_explicit and k not in res.plan_smem
             and res.smem.get(k) is None]
    if blind and not unresolved:
        return codeless_refusal(200, "request",
                        f"cannot tell whether kernel(s) {blind} declare 'extern __shared__' "
                        "(dynamic shared memory): their definition could not be read in the "
                        "translation unit as the build preprocesses it, and a zero-byte launch of "
                        "one that does faults on its first shared write. Send 'smem': <bytes> (0 "
                        "when it declares none), "
                        "or run it once via /api/sassrun so the stored launch remembers them.",
                        kernels_needing_smem=blind)
    if not unresolved:
        return None
    planned = [k for k in unresolved if k in res.plan_smem]
    rest = [k for k in unresolved if k not in res.plan_smem]
    if smem_explicit:
        whence = (" (this request sent 'smem': 0 explicitly — send the "
                  "bytes, or drop the key to inherit the stored launch)")
    else:
        why = []
        if planned:
            why.append(f"the launch plan sets 'smem' = 0 for {planned}, and the plan outranks the "
                       "stored launch — size it in the plan, or send 'plan': false to bypass it")
        if rest and not use_stored:
            why.append("'stored_launch': false bypassed the remembered launch — drop it to inherit")
        elif rest:
            why.append(f"the stored launch could not supply it: {res.smem_why}")
        whence = " (" + "; ".join(why) + ")"
    return codeless_refusal(200, "request",
                    f"kernel(s) {unresolved} declare 'extern __shared__' (dynamic shared memory) "
                    "but the request carries smem=0 — the launch would fault on the first shared "
                    "write. Send 'smem': <bytes> sized for this launch's dims, or run the kernel "
                    "once via /api/sassrun with the right launch so the stored launch remembers "
                    "it." + whence, kernels_needing_smem=unresolved)


def _stored_trace_smem(workdir: str, name: str, needy: list, exact=None):
    """Stored dynamic smem bytes for `needy` -> ({kernel: bytes}, provenance_or_why).

    Resolution is per kernel: one kernel's bytes sizing another's array is the illegal-address crash
    this guards against. `exact` maps a kernel several symbols share to the one picked. Two labelled
    cross-kernel inferences exist: the store's only entry under another spelling, and the flat
    harness spec. Only `shmem` is adopted (the trace owns its geometry), and an unusable store
    degrades to "nothing remembered"."""
    try:
        store = _load_launch_specs(workdir, name)
    except Exception as e:
        return {}, f"the store is unusable ({type(e).__name__}: {e})"
    # launch_spec@2 keeps per-kernel entries under `functions`; a flat harness spec passes as is.
    store = _spec_functions_view(store)
    if not isinstance(store, dict) or not store:
        return {}, "nothing is recorded for this artifact yet"

    def _sh(v):
        return v if (isinstance(v, int) and not isinstance(v, bool)
                     and 0 <= v <= _MAX_TRACE_SMEM) else None

    # Flat crossval/harness spec ({kernel, grid, ...}): crossval writes 'smem', the store 'shmem'.
    flat_k = store.get("kernel")
    flat_v = _sh(store.get("shmem") if "shmem" in store else store.get("smem"))
    exact = exact or {}
    if isinstance(flat_k, str) and flat_k:
        if flat_v is None:
            return {}, f"the flat harness spec for {flat_k!r} records no usable 'shmem'"
        base = flat_k.split("::")[-1]
        out = {k: flat_v for k in needy
               if (flat_k == exact[k] if k in exact
                   else k in (flat_k, base))}
        if out:
            return out, f"launch_spec.json .shmem (flat harness spec for {flat_k!r})"
        return {}, f"the flat harness spec records {flat_k!r}, not {sorted(set(needy))}"

    per = {k: v for k, v in store.items() if isinstance(v, dict)}
    out = {}
    for k in needy:
        v = _sh(per.get(exact.get(k, k), {}).get("shmem"))
        if v is not None:
            out[k] = v
    missing = [k for k in needy if k not in out]
    if not missing:
        return out, "launch_spec.json[" + ", ".join(
            repr(exact.get(k, k)) for k in sorted(out)) + "].shmem"
    if len(per) == 1 and len(missing) == 1 and missing[0] not in exact:
        (sole_k, sole_v), = per.items()
        v = _sh(sole_v.get("shmem"))
        # Only when the sole entry is not a traced name and maps to the one unresolved kernel.
        if v is not None and sole_k not in needy \
                and source_kernel_candidates(sole_k, missing) == missing:
            out[missing[0]] = v
            return out, (f"launch_spec.json[{sole_k!r}].shmem (the store's only kernel; "
                         "/api/sassrun spelled the symbol differently)")
    return out, (f"the store has no usable 'shmem' for {sorted(exact.get(k, k) for k in missing)} "
                 f"(it records {sorted(per)[:8]})")


def merge_args_layers(lower, upper, lower_name: str):
    """A request's `args` over a lower layer's, per parameter -> (merged, None) or (None, refusal).

    A partial override once replaced the plan's whole table and the run faulted.
    A shape that cannot merge refuses, naming the layer."""
    if lower is None or (isinstance(lower, dict) and not lower):
        return upper, None
    if upper is None:
        return lower, None
    if not isinstance(upper, dict):
        return None, bad_request("'args' must be an object {parameter index or name: {count} | "
                                  f"{{value}}}}; it merges per parameter over the {lower_name}'s "
                                  "args")
    if not isinstance(lower, dict):
        return None, codeless_refusal(500, "plan" if lower_name == "plan" else "launch-spec-store",
                              f"the {lower_name}'s 'args' is not an object, so the request's args "
                              f"cannot merge over it; fix the {lower_name}, or send 'plan': false "
                              "/ 'stored_launch': false to bypass it")
    out = dict(lower)
    for k, v in upper.items():
        k = str(k)
        prev = out.pop(k, None)
        # Field by field: {"0": {read_back}} keeps the plan's count.
        out[k] = ({**prev, **v} if isinstance(prev, dict) and isinstance(v, dict) else v)
    return out, None


# Set while /api/launch_preview answers for a trace: its delegated dry run then
# ignores the record's `input`, as a trace does.
_TRACE_INPUT_RULE: contextvars.ContextVar = contextvars.ContextVar(
    "trace_input_rule", default=False)


@contextlib.contextmanager
def trace_input_rule():
    tok = _TRACE_INPUT_RULE.set(True)
    try:
        yield
    finally:
        _TRACE_INPUT_RULE.reset(tok)


_INPUT_GLOBAL_KEYS = ("pattern", "seed", "salt", "value", "fast", "wrap")


def merge_input_layers(lower, upper, lower_name: str):
    """A request's `input` over a lower layer's -> (merged, None) or (None, refusal).

    Top-level keys merge per key, but naming `pattern` brings the whole global
    fill. `per_buffer` merges per buffer, a named buffer taking the request's
    entry whole (a fill is one recipe). A shape that cannot merge refuses."""
    if lower is None or (isinstance(lower, dict) and not lower):
        return upper, None
    if upper is None:
        return lower, None
    stage = ("plan" if lower_name == "plan" else "launch-spec-store"
             if lower_name == "launch-spec store" else "project")
    bypass = ("fix the project's input" if stage == "project" else
              f"fix the {lower_name}, or send 'plan': false / 'stored_launch': false to bypass it")
    if not isinstance(upper, dict):
        return None, bad_request("'input' must be an object {seed?, salt?, pattern?, value?, "
                                  f"per_buffer?}}; it merges per key over the {lower_name}'s input")
    if not isinstance(lower, dict):
        return None, codeless_refusal(500, stage, f"the {lower_name}'s 'input' is not an object, so the "
                                          f"request's input cannot merge over it; {bypass}")
    # A layer's seed must never ride onto a pattern that refuses it (a remembered
    # randn seed refused a later `pattern: zero`).
    out = {k: v for k, v in lower.items() if k != "per_buffer"
           and not ("pattern" in upper and k in _INPUT_GLOBAL_KEYS)}
    for k, v in upper.items():
        if k != "per_buffer":
            out[k] = v
    lpb, upb = lower.get("per_buffer"), upper.get("per_buffer")
    if upb is not None and not isinstance(upb, dict):
        return None, bad_request("'input.per_buffer' must be an object {buffer index or name: "
                                  f"fill}}; it merges per buffer over the {lower_name}'s input")
    if lpb is not None and not isinstance(lpb, dict):
        return None, codeless_refusal(500, stage, f"the {lower_name}'s 'input.per_buffer' is not an "
                                          "object, so the request's per_buffer cannot merge over "
                                          f"it; {bypass}")
    if lpb or upb:
        pb = {str(k): v for k, v in (lpb or {}).items()}
        for k, v in (upb or {}).items():
            k = str(k)
            pb.pop(k, None)  # re-inserted: the later key wins
            pb[k] = v
        out["per_buffer"] = pb
    elif "per_buffer" in lower or "per_buffer" in upper:
        out["per_buffer"] = upb if upb is not None else lpb
    return out, None


def plan_exact_input(inp):
    """Under a plan, h5 `per_buffer` bindings fill their buffers exactly; `exact: false` refuses."""
    if not isinstance(inp, dict) or not isinstance(inp.get("per_buffer"), dict):
        return inp, None
    pb = {}
    for k, v in inp["per_buffer"].items():
        if isinstance(v, dict) and v.get("pattern") == "h5":
            if "_exact_from" in v and v["_exact_from"] != _launch_spec_mod.PLAN_EXACT_MARK:
                # Only this code writes the marker; a request's own is replaced and written back.
                return None, req400(
                    f"input.per_buffer[{k}]: unknown keys ['_exact_from'] "
                    "(an h5 fill accepts: pattern, path, dataset, exact)")
            if v.get("exact") is False:
                return None, req400(
                    f"input.per_buffer[{k}]: exact: false cannot loosen a launch plan's point: the "
                    "plan sized this buffer, so an h5 binding must fill it exactly (send plan: "
                    "false to run the request's own sizes)")
            if v.get("exact") is not True:
                # Marked as the plan's: launch_spec.remember strips it, so a later plan: false
                # run keeps its padding.
                v = dict(v, exact=True, _exact_from=_launch_spec_mod.PLAN_EXACT_MARK)
        pb[k] = v
    return dict(inp, per_buffer=pb), None


def _one_spelling(per_buffer, meta):
    """`per_buffer` keyed by index, later spelling wins; unchanged when a key does not resolve."""
    if not isinstance(per_buffer, dict):
        return per_buffer
    out: dict = {}
    for k, v in per_buffer.items():
        pi, why = arg_index(k, meta)
        if why is not None:
            return per_buffer
        out.pop(str(pi), None)
        out[str(pi)] = v
    return out


def _trace_remembered(prev, eff: dict, explicit, meta=None) -> dict:
    """A trace's write-back for one kernel: `prev` with exactly the keys this launch carried.

    It merges over the entry, so a trace never drops a key it does not model
    (`input`). The plan's keys are never remembered: the plan file is their home."""
    spec_body = dict(prev) if isinstance(prev, dict) else {}
    for key in ("grid", "block"):
        if key in explicit or key in eff["inherited"]:
            spec_body[key] = list(eff[key])
    if "smem" in explicit or "smem" in eff["inherited"]:
        spec_body["shmem"] = eff["smem"]
    for key in ("args", "input", "dims"):
        if eff[key] is None or key in eff.get("from_plan", ()):
            continue
        mine = eff.get(key + "_request", eff[key])
        if mine is None:
            continue
        if meta is not None and key == "args" and isinstance(mine, dict):
            norm, why = normalize_arg_keys(mine, meta)
            mine = norm if why is None else mine
        elif meta is not None and key == "input" and isinstance(mine, dict) \
                and "per_buffer" in mine:
            mine = dict(mine, per_buffer=_one_spelling(mine["per_buffer"], meta))
        spec_body[key] = mine
    return spec_body


def _remembered_body(body: dict, plan_used, grid_sym, res, meta=None) -> dict:
    """A run's write-back: the body less plan keys and symbolic grid; args/input the request's own.

    With `meta`, every parameter is saved under its index: the store sorts its
    keys, so two spellings of one buffer would trade places on disk."""
    out = {k: v for k, v in body.items()
           if k not in plan_used and not (k == "grid" and grid_sym is not None)}
    lf = getattr(res, "launch_from", None) or {}
    for key in ("args", "input"):
        if key in out and lf.get(key) == "request+plan":
            mine = getattr(res, "remember_" + key, None)
            if mine is None:
                out.pop(key)
            else:
                out[key] = mine
    if meta is not None:
        if isinstance(out.get("args"), dict):
            norm, why = normalize_arg_keys(out["args"], meta)
            if why is None:
                out["args"] = norm
        if isinstance(out.get("input"), dict) and "per_buffer" in out["input"]:
            out["input"] = dict(out["input"], per_buffer=_one_spelling(
                out["input"]["per_buffer"], meta))
    return out


class LaunchResolution:
    """What resolve_launch answers.

    body: the request with every inherited key filled in, as a copy.
    launch_from: which layer supplied each field, in the op's own spelling.
    stored_used: the keys the per-kernel record supplied (the reply's `stored_launch`).
    Trace only: smem, plan_smem (plan-set bytes, 0 included; the store never fills
    these), smem_why, needy (kernels declaring `extern __shared__`), smem_unknown
    (kernels without bytes whose need no source name tells), launches, store,
    store_keys, input_note.
    plan / plan_used: the plan layer's request-shaped dict and the keys it supplied.
    plan_evaluated / plan_pending / plan_at_risk: see plan_lookup.plan_for_launch."""

    __slots__ = ("body", "launch_from", "stored_used", "smem", "plan_smem", "smem_why", "needy",
                 "smem_unknown", "launches", "store", "store_keys", "plan", "plan_used",
                 "plan_warp", "plan_trace", "plan_evaluated", "plan_pending", "plan_at_risk", "input_note",
                 "remember_args", "remember_input", "input_layers")

    def __init__(self, body, launch_from, stored_used,
                 smem=None, smem_why=None, needy=(),
                 launches=None, store=None, store_keys=None,
                 plan=None, plan_used=(), plan_warp=None, plan_evaluated=(),
                 plan_pending=(), input_note=None, plan_smem=None,
                 plan_at_risk=(), smem_unknown=(), plan_trace=None):
        self.body = body
        self.launch_from = launch_from
        self.stored_used = stored_used
        self.smem = {} if smem is None else smem
        self.plan_smem = {} if plan_smem is None else plan_smem
        self.smem_why = smem_why
        self.needy = list(needy)
        self.smem_unknown = list(smem_unknown)
        self.launches = launches
        self.store = store if store is not None else {}
        self.store_keys = store_keys if store_keys is not None else {}
        self.plan = plan
        self.plan_used = list(plan_used)
        self.plan_warp = plan_warp
        # per kernel, its own plan's (trace.warp, trace.warps): a trace of several kernels gives each
        # its own (serve/run/trace.py _plan_warps)
        self.plan_trace = {} if plan_trace is None else plan_trace
        self.plan_evaluated = list(plan_evaluated)
        self.plan_pending = list(plan_pending)
        self.plan_at_risk = list(plan_at_risk)
        self.input_note = input_note
        self.remember_args = None
        self.remember_input = None
        self.input_layers = None

    def plan_reply(self) -> dict:
        return plan_reply_of(self)


PLAN_INFO_KEYS = ("evaluated", "pending", "at_risk")


def plan_reply_of(res) -> dict:
    """Reply keys for what happened to the plan; getattr, as callers may pass a plain namespace."""
    out = {}
    for key in PLAN_INFO_KEYS:
        rows = list(getattr(res, "plan_" + key, None) or ())
        if rows:
            out["plan_" + key] = rows
    return out


def launch_plan_reply(res) -> dict:
    """{"launch_plan": {name, hash8, shape}} for a resolution that layered a plan, else {}."""
    ident = launch_plan_of(getattr(res, "plan", None))
    return {} if ident is None else {"launch_plan": ident}


def launch_plan_of(plan_wire) -> Optional[dict]:
    pid_ = (plan_wire or {}).get("plan_id") if isinstance(plan_wire, dict) else None
    if not isinstance(pid_, dict) or not pid_.get("hash8"):
        return None
    out = {"name": pid_.get("name"), "hash8": pid_.get("hash8"), "shape": pid_.get("shape")}
    if pid_.get("project"):
        out["project"] = pid_["project"]
        out["target"] = pid_.get("target")
    return out


# Verbs that ship an already-built cubin and inherit the whole per-kernel record.
# Without `profile` a billed ncu replay measured grid=1/block=32 beside a run
# that used the record.
RECORD_VERBS = ("run", "profile")
# Every verb resolve_launch, and so /api/launch_preview, answers for (webui/launchpanel.js VERBS).
LAUNCH_VERBS = ("build",) + RECORD_VERBS + ("trace", "ktime", "sass_trace")
# Verbs whose `timeout` bounds a whole dispatch (NCU's replay passes, ktime's base and shards, an
# instrumented trace), so it comes from their own request or default. The plan's timeout bounds one
# launch of a run: a plan's `timeout = 5` cut a 21.6 s 'full' profile of a 48 ms kernel, and a
# plan's valid `timeout = 0.5` made every ktime and sass_trace refuse a key they were never sent.
OWN_TIMEOUT_VERBS = ("profile", "ktime", "sass_trace")


def _record_entry(cfg: _OpConfig, name: str, function: str):
    """The kernel's launch-record entry -> (entry, None) or (None, refusal); {} if none is stored.

    An unusable store refuses: for /api/sassrun the stored spec is the launch."""
    try:
        # entry_for, not functions_view: the flat harness spec keeps its launch at the top level.
        spec, why = _launch_spec_mod.entry_for(_load_launch_specs(cfg.workdir, name), function)
    except ValueError as e:
        spec, why = None, str(e)
    if why is not None:
        return None, codeless_refusal(500, "launch-spec-store", f"{why} — delete the file, or pass "
                                                        "'stored_launch': false to bypass it")
    return (spec if isinstance(spec, dict) else {}), None


PLAN_REF_KEYS = frozenset({"project", "target", "name"})
_PLAN_VALUE_WORDS = ("'plan' must be true/false, a plan name (\"timing\": this function's plan "
                     "<fn>@timing.toml; \"main\" = <fn>.toml) or {'project': id, 'target': id[, "
                     "'name': plan name]}")


def normalize_plan_ref(ref, shape=None):
    """A `plan` value and a `shape` -> (ref, refusal), for this op family and project2.

    True/None: the subject's main plan; False: no plan layer; "<name>": its named plan as {"name":
    name}; {project, target[, name]}: a project subject's plan; a program step's ref passes as it
    is. `shape` rides the ref; with plan: false it refuses (shape_not_found)."""
    from .. import plan_names
    if ref is None:
        ref = True
    if shape is not None and (not isinstance(shape, str)
                              or not plan_names._PLAN_NAME_RE.fullmatch(shape)):
        return None, refuse(400, "request", "bad_request",
                            "'shape' must be the name of one of the plan's [shapes.<name>] tables "
                            f"(a word; got {shape!r})")
    if isinstance(ref, str):
        name, why = plan_names.plan_name_arg(ref, "plan")
        if why is not None:
            return None, (why[0], dict(why[1], error=_PLAN_VALUE_WORDS + f" (got {ref!r})"))
        ref = {"name": name} if name else True
    elif isinstance(ref, dict):
        if "program" not in ref:
            bad = sorted(set(ref) - PLAN_REF_KEYS)
            if bad or not isinstance(ref.get("project"), str) \
                    or not isinstance(ref.get("target"), str):
                return None, refuse(400, "request", "bad_request",
                                    _PLAN_VALUE_WORDS + (f"; unknown key(s) {bad}" if bad else ""))
            name, why = plan_names.plan_name_arg(ref.get("name"), "plan.name")
            if why is not None:
                return None, why
            ref = {k: v for k, v in ref.items() if k != "name"}
            if name:
                ref["name"] = name
    elif not isinstance(ref, bool):
        return None, refuse(400, "request", "bad_request", _PLAN_VALUE_WORDS)
    if shape is not None:
        if ref is False:
            return None, plan_names.shape_not_found(
                shape, [], "", why="'shape' picks a point of the launch "
                "plan, and plan: false runs without one")
        if isinstance(ref, dict) and "program" in ref:
            return None, refuse(400, "request", "bad_request",
                                "'shape' picks a point of one kernel's plan; a program plan has no "
                                "shapes")
        ref = dict(ref if isinstance(ref, dict) else {}, shape=shape)
    return ref, None


def _plan_ref(body: dict):
    return normalize_plan_ref(body.get("plan", True), body.get("shape"))


DIMS_NEEDS_PLAN = "dims_needs_plan"


def dims_needs_plan(req_dims, plan_dims):
    """The refusal for a request `dims` over a plan layer.

    The plan's evaluation already baked its dims into ints, so the override would
    change nothing the kernel sees while launch_from said it applied."""
    return refuse(400, "request", DIMS_NEEDS_PLAN,
                  "'dims' cannot resize a run whose launch comes from a plan: the plan's "
                  "evaluation already turned its own dims into the buffer counts, grid, block, "
                  "smem, scalars, fills and expected values, so this request's 'dims' would change "
                  "nothing the kernel sees",
                  hint="save each size once as a [shapes.<name>] table of the plan and pick one per run "
                       "with shape: \"<name>\"; a scalar argument alone takes args: {<param>: {value: v}} "
                       "for one run; or edit the plan's [dims] (plan {name, function, source}), or send "
                       "plan: false to run the signature-derived launch, which reads 'dims'",
                  dims=req_dims, plan_dims=plan_dims or {})


def plan_layer(cfg: _OpConfig, name: str, function, plan_ref,
                art_fns=None, evaluate=True, *, input_layers=None, phase_a: bool = False,
                launching=None):
    """The plan layer for one kernel -> (wire or None, refusal). ``launching``: the cubin the run
    launches, whose bound SASS values the plan is held to (plan_build_defines.Launching).

    A missing or stale evaluation is evaluated in place first, as ``evaluate`` allows
    (plan_lookup.plan_for_launch); a plan this request cannot evaluate refuses. What happened rides the
    wire as private keys that _take_plan_info pops: `_evaluated`, or from a hermetic resolution or a
    check `_pending` or `_at_risk`."""
    if plan_ref is False or not function:
        return None, None
    from .. import plan_lookup, plan_names, plan_wire
    subject: dict = {}
    with _pending_blocks(cfg, name, art_fns, phase_a):
        resolved, pdir, refusal, info = plan_lookup.plan_for_launch(
            cfg, name, function, None if plan_ref is True else plan_ref,
            art_fns=art_fns, evaluate=evaluate, subject_out=subject)
    if refusal is not None:
        return None, refusal
    if resolved is None and not info and input_layers is None:
        # No plan file at all; project_run refuses a named one itself.
        why = plan_names.named_plan_missing(plan_ref, function)
        if why is not None:
            return None, why
    why = plan_defines_refusal(cfg, name, resolved, phase_a=phase_a, function=function, launching=launching)
    if why is not None:
        return None, why
    wire = None
    if resolved is not None:
        try:
            wire = plan_wire.wire_from_resolved(
                resolved, pdir, plan_names.ref_plan_name(plan_ref), subject or None)
        except ValueError as e:
            # A resolved.json this server cannot vouch for: refuse, never a zero-filled run.
            return None, codeless_refusal(500, "plan", f"{e} — re-evaluate or delete the plan")
    for key in PLAN_INFO_KEYS:
        if info and info.get(key):
            wire = dict(wire or {})
            wire["_" + key] = info[key]
    return wire, None


def _pending_blocks(cfg: _OpConfig, name: str, art_fns, phase_a: bool):
    """A pending-window run reads the #plan blocks of the phase-A build it launches, which its marker
    carries, never the committed build's (serve/plan_infile_layer.pending_layers); a marker written before
    blocks stacked is read as such (plan_infile_layer.marker_layers)."""
    if not phase_a:
        return contextlib.nullcontext()
    from .. import phased, plan_infile_layer
    from ..plan_names import plan_owner
    packed = (phased.read_pending(cfg.workdir, name) or {}).get("infile_plans")
    if not isinstance(packed, dict):
        return contextlib.nullcontext()
    blocks = plan_infile_layer.marker_layers(packed, os.path.join(cfg.workdir, name))
    return plan_infile_layer.pending_layers(os.path.join(cfg.workdir, plan_owner(cfg, name), "plans"),
                                            blocks, art_fns or [])


def plan_defines_refusal(cfg: _OpConfig, name: str, resolved, *, phase_a: bool = False,
                         function: Optional[str] = None, launching=None):
    """plan_defines_mismatch when the plan's [defines] are not what the build that will launch compiled
    (docs/PLAN_DEFINES.md §7.3): the plan was edited since, or a named or project plan gives other values.
    That build is the kernel's latest (its index row's build request) or, for a pending-window run, the
    outstanding phase-A build's (its marker's record). A build that recorded no request is not checked.
    A plan with a ``[sass_defines]`` table, an empty one included, is also held to the values the inline
    SASS of the cubin it launches bound (docs/PLAN_DEFINES.md §4), for the kernel ``function`` names:
    ``launching`` (plan_build_defines.Launching) names that cubin, None the patch in force, and a
    pending-window run's phase-A build bound nothing."""
    defines = ((resolved or {}).get("defines") or {}) if isinstance(resolved, dict) else {}
    plan_cpp = defines.get("cpp")
    plan_sass = defines.get("sass") if function and isinstance(defines.get("sass"), dict) else None
    if not plan_cpp and plan_sass is None:
        return None
    from ...plan_defines import PLAN_DEFINES_MISMATCH, defines_mismatch
    if plan_sass is not None and not phase_a:
        from ..plan_build_defines import sass_bound_mismatch
        why = sass_bound_mismatch(cfg, name, function, plan_sass, launching)
        if why is not None:
            return 409, {"ok": False, "stage": "plan", "code": PLAN_DEFINES_MISMATCH, "error": why,
                         "hint": f"inline_sass {{name: {name!r}}} (or a recompile) applies the blocks again "
                                 "with the main plan's values; a named or project plan with other SASS values "
                                 "needs a sweep point of its own"}
    if not plan_cpp:
        return None
    if phase_a:
        from .. import phased
        recipe = ((phased.read_pending(cfg.workdir, name) or {}).get("record") or {}).get("build_request")
    else:
        from ..import_ops import index_row
        recipe = (index_row(cfg.data_dir, name) or {}).get("build_request")
    if not isinstance(recipe, dict) or not isinstance(recipe.get("defines"), list):
        return None
    why = defines_mismatch(plan_cpp, recipe["defines"], recipe.get("define_sources"))
    if why is None:
        return None
    return 409, {"ok": False, "stage": "plan", "code": PLAN_DEFINES_MISMATCH, "error": why,
                 "hint": f"recompile {{name: {name!r}}} builds it with its plans' defines"}


def _plan_override_refusal(cfg: _OpConfig, name: str, body: dict):
    """dims_needs_plan or plan_not_found before resolve_launch (an early run's collect) or None."""
    if body.get("dims") is None and body.get("shape") is None \
            and not isinstance(body.get("plan"), (dict, str)):
        return None
    fn = body.get("function")
    plan_ref, why = _plan_ref(body)
    if why is not None:
        return why
    if not isinstance(fn, str) or not fn or plan_ref is False:
        return None
    wire, why = plan_layer(cfg, name, fn, plan_ref, artifact_function_names(cfg, name),
                            evaluate=False, phase_a=bool(body.get("phase_a")))
    if why is not None:
        return why
    wire, info = _take_plan_info(wire)
    if (wire or info.get("pending")) and body.get("dims") is not None:
        return dims_needs_plan(body["dims"], (wire or {}).get("dims"))
    return None


def _early_ran_requested_plan(cfg: _OpConfig, name: str, body: dict, payload: dict) -> bool:
    """Did the filed early run use this collect's plan, plan text and shape? True if none named."""
    if body.get("shape") is None and not isinstance(body.get("plan"), (str, dict)):
        return True
    ref, why = _plan_ref(body)
    fn = body.get("function")
    if why is not None or ref is False or not isinstance(fn, str) or not fn \
            or (isinstance(ref, dict) and "program" in ref):
        return True
    # The plan is keyed by the symbol the early run ran, which a C++ signature
    # change may have moved off the artifact of record's.
    sym = payload.get("symbol") if isinstance(payload, dict) else None
    art_fns = [sym] if isinstance(sym, str) and sym else artifact_function_names(cfg, name)
    wire, why = plan_layer(cfg, name, fn, ref, art_fns, evaluate=False, phase_a=bool(body.get("phase_a")))
    if why is not None:
        return False
    wire, info = _take_plan_info(wire)
    if info.get("pending"):
        return False                    # a run evaluates first: new text
    want = launch_plan_of(wire)
    lp = payload.get("launch_plan") if isinstance(payload, dict) else None
    if want is None:
        return not lp
    return isinstance(lp, dict) and lp == want


def _take_plan_info(wire):
    """plan_layer's wire -> (wire or None if empty, {key: info}), private keys popped."""
    if not isinstance(wire, dict):
        return wire, {}
    info = {}
    for key in PLAN_INFO_KEYS:
        row = wire.pop("_" + key, None)
        if row:
            info[key] = row
    return (wire or None), info


def resolve_launch(cfg: _OpConfig, name: str, body: dict, *, verb: str,
                   use_stored: bool = True, kernels=(), needs_smem=None,
                   smem: int = 0, smem_explicit: bool = False,
                   defaults=None, explicit=None, art_fns=None, symbols=None,
                   evaluate_plan=True, input_layers=None, prepare_target=None, launching=None):
    """The layer behind each launch field of `verb` -> (LaunchResolution, None) or (None, refusal).
    ``launching``: the cubin a run or profile launches (plan_build_defines.Launching), for the plan's
    bound SASS values; None, the patch in force.

    The preview must describe the launch the dispatch will perform, so every caller goes through
    this one copy of the precedence rule. Hermetic (held by tests/test_launch_preview.py): it
    compiles, dispatches and writes nothing, except that a plan with a missing or stale evaluation
    is evaluated in place unless `evaluate_plan=False` (previews and dry runs); a ktime check's
    `evaluate_plan=plan_lookup.EVALUATE_TOML` evaluates a TOML plan alone.

    Trace only: `kernels`, `needs_smem`, `smem`, `smem_explicit`, and `symbols` ({kernel: cubin
    symbol}) for a selection among template instantiations. ``prepare_target`` receives the plan
    selection, and every traced kernel's plan's ``allowed_arches``, before any architecture-dependent
    launch guard reads the source."""
    if verb not in LAUNCH_VERBS:
        return None, bad_request(f"unknown verb {verb!r} — one of {list(LAUNCH_VERBS)}")
    if verb == "build":
        # Build flags come from the build record alone.
        return LaunchResolution(dict(body), {}, []), None
    if verb == "trace":
        return _resolve_trace(cfg, name, body, use_stored=use_stored, kernels=kernels,
                              needs_smem=needs_smem, smem=smem, smem_explicit=smem_explicit,
                              defaults=defaults, explicit=explicit, symbols=symbols,
                              evaluate_plan=evaluate_plan, prepare_target=prepare_target)
    return _resolve_record(cfg, name, body, verb=verb, use_stored=use_stored, art_fns=art_fns,
                           evaluate_plan=evaluate_plan, input_layers=input_layers, launching=launching)


def _resolve_trace(cfg, name, body, *, use_stored, kernels, needs_smem, smem, smem_explicit,
                   defaults, explicit, symbols, evaluate_plan, prepare_target=None):
    if kernels and needs_smem is None:
        raise TypeError(
            "resolve_launch(verb='trace') requires `needs_smem` whenever it is given kernels: "
            "only the caller knows which of them declare 'extern __shared__', and guessing "
            "either over-refuses every trace or launches into a zero-byte dynamic allocation")
    launches = None
    store: dict = {}
    store_keys: dict = {}
    # Overloads and templates inherit only the symbol the request selected.
    _art_all = artifact_function_names(cfg, name) if kernels else []
    exact = {k: s for k in (kernels or ())
             for s in [_instance_symbol(_art_all, k, (symbols or {}).get(k))] if s}
    if defaults is not None:
        try:
            store = (_launch_spec_mod.to_record(
                _load_launch_specs(cfg.workdir, name))["functions"]
                if use_stored else {})
        except ValueError as e:
            return None, codeless_refusal(500, "launch-spec-store",
                                  f"{e} — delete the file, or pass 'stored_launch': false to "
                                  "bypass it")
        art_fns = _art_all if use_stored else []
        store_keys = {k: (_instance_symbol(art_fns, k, (symbols or {}).get(k))
                          or launch_spec_key(store, art_fns, k))
                      for k in kernels}
        launches = {}
        for k in kernels:
            eff, refusal = _trace_launch_for(
                k, store.get(store_keys[k]), defaults, explicit or set())
            if refusal is not None:
                return None, refusal
            launches[k] = eff
    # The plan layer, per kernel, over the record and under the request; before the
    # smem inheritance so a plan's smem satisfies the `extern __shared__` guard.
    plan_ref, prefusal = _plan_ref(body)
    if prefusal is not None:
        return None, prefusal
    plan_of: dict = {}
    plan_warp = None
    trace_info: dict = {key: [] for key in PLAN_INFO_KEYS}
    if plan_ref is not False and kernels:
        _art_fns_p = _art_all
        for k in kernels:
            pk = _instance_symbol(_art_fns_p, k, (symbols or {}).get(k)) or k
            # positional: test seams replace this with `lambda *a`
            pw, prefusal = plan_layer(cfg, name, pk, plan_ref, _art_fns_p, evaluate_plan)
            if prefusal is not None:
                return None, prefusal
            pw, p_info = _take_plan_info(pw)
            for key, row in p_info.items():
                trace_info[key].append(row)
            if pw:
                plan_of[k] = pw
                if plan_warp is None and pw.get("warp") is not None:
                    plan_warp = pw["warp"]
    if prepare_target is not None:
        refusal = prepare_target(LaunchResolution(
            dict(body), {}, [], plan=plan_of.get(kernels[0]) if kernels else None,
            launches=launches), [plan.get("allowed_arches") for plan in plan_of.values()])
        if refusal is not None:
            return None, refusal
    # An explicit cooperative wins; otherwise each kernel uses its own plan flag.
    coop_req = body.get("cooperative")
    if coop_req is not None and not isinstance(coop_req, bool):
        return None, bad_request("'cooperative' must be a boolean (true asks for a "
                                  "cooperative grid launch — what grid.sync() needs) or absent")

    def _coop_of(k):
        if coop_req is not None:
            return coop_req
        return plan_of.get(k, {}).get("cooperative") is True
    _explicit = explicit or set()
    # A plan still to be evaluated is a plan layer too: the run evaluates it, then refuses.
    if (plan_of or trace_info["pending"]) and body.get("dims") is not None:
        return None, dims_needs_plan(
            body["dims"], next(iter(plan_of.values())).get("dims")
            if plan_of else None)

    def _took_plan(eff, key):
        eff["from_plan"].append(key)
        if key in eff["inherited"]:
            eff["inherited"].remove(key)

    if launches is not None:
        for k, pw in plan_of.items():
            eff = launches[k]
            eff.setdefault("from_plan", [])
            # which plan text sized this kernel, for the made-up-sizes check (default_launch.py)
            if isinstance(pw.get("plan_id"), dict):
                eff["plan_id"] = pw["plan_id"]
            if pw.get("signature") is not None:
                eff["plan_signature"] = pw["signature"]
            if "exec" in pw:
                # a trace builds its own run item, which cannot carry exec_side yet: never trace the
                # whole GPU under a plan that asks for one domain
                return None, codeless_refusal(409, "exec-side",
                                              f"plan for {k!r}: [exec] runs on one locality domain's SMs, "
                                              "and tracing runs on the whole GPU for now; take [exec] out "
                                              "of the plan to trace it", code="exec_side_trace")
            for key in ("gpu_count", "multi_gpu", "launch_attrs", "cluster"):
                if key in pw:
                    eff[key] = pw[key]
                    _took_plan(eff, key)
            for key in ("grid", "block"):
                if key in pw and key not in _explicit:
                    pv = pw[key]
                    if key == "grid":
                        # request GPU, then the plan's, then the server default
                        pv, gwhy = literal_grid_value(
                            pv, body.get("gpu_type")
                            or pw.get("gpu_type") or cfg.gpu_type)
                        if gwhy is not None:
                            return None, codeless_refusal(400, "plan", f"plan for {k!r}: {gwhy}")
                    try:
                        eff[key] = _dim(pv, defaults[key])
                    except (ValueError, TypeError) as e:
                        return None, codeless_refusal(400, "plan", f"plan for {k!r}: bad {key}: {e}")
                    _took_plan(eff, key)
                    if key == "block":
                        eff["block_defaulted"] = False
            if "shmem" in pw and "smem" not in _explicit:
                sm = pw["shmem"]
                why = sasspatch.shmem_over_cap(sm)
                if why is not None:
                    return None, codeless_refusal(400, "plan", f"plan for {k!r}: {why}")
                eff["smem"] = sm
                _took_plan(eff, "smem")
            for key in ("args", "input", "dims", "place"):
                if key in pw and key not in _explicit and pw[key]:
                    eff[key] = pw[key]
                    _took_plan(eff, key)
                elif key == "args" and key in _explicit and pw.get(key):
                    eff["args"], why = merge_args_layers(pw["args"], defaults["args"], "plan")
                    if why is not None:
                        return None, why
                    eff["args_over"] = "plan"
                    # the write-back remembers the request's share, never the plan's
                    eff["args_request"] = defaults["args"]
                elif key == "input" and key in _explicit and pw.get(key):
                    eff["input"], why = merge_input_layers(pw["input"], defaults["input"], "plan")
                    if why is not None:
                        return None, why
                    eff["input_over"] = "plan"
                    eff["input_request"] = defaults["input"]
                    eff["input_layers"] = [("plan", pw["input"]), ("request", defaults["input"])]
            if "input" in _explicit and isinstance(eff.get("input"), dict):
                eff["input"], why = plan_exact_input(eff["input"])
                if why is not None:
                    return None, why
            if pw.get("pack"):
                # request args[i].pack still wins per buffer
                eff["pack"] = pw["pack"]
                eff["packs"] = pw.get("packs") or {}
                eff["from_plan"].append("pack")
            if pw.get("tensor_maps") or pw.get("buffers") or pw.get("signature") is not None:
                # bound only against the signature they were evaluated for
                eff["tmaps"] = {key: pw[key]
                                for key in ("tensor_maps", "buffers", "signature", "plan_id")
                                if pw.get(key) is not None}
                if pw.get("tensor_maps") or pw.get("buffers"):
                    eff["from_plan"].append("tensor_maps")
            why = _check_launch_bounds(eff["grid"], eff["block"])
            if why is not None:
                return None, codeless_refusal(400, "plan", f"plan for {k!r}: {why}")
        for k in kernels:
            if _coop_of(k):
                launches[k]["cooperative"] = True
                if coop_req is None:
                    launches[k].setdefault("from_plan", []).append("cooperative")
    stored: dict = {}
    stored_why = None
    # Plan smem, 0 included, outranks the record.
    plan_smem: dict = {}
    # each kernel's `extern __shared__` need, read once: None when no source name holds its
    # definition, and an unknown need asks the store like a known one
    known: dict = {}

    def need_of(k):
        if k not in known:
            known[k] = needs_smem(k)
        return known[k]
    if launches is not None:
        plan_smem = {k: launches[k]["smem"] for k in kernels
                     if "smem" in launches[k].get("from_plan", ())}
        stored = {k: launches[k]["smem"] for k in kernels if "smem" in launches[k]["inherited"]}
        if stored:
            _, stored_why = _stored_trace_smem(cfg.workdir, name, list(stored), exact)
        need = [k for k in kernels if not launches[k]["smem"] and need_of(k)]
        ask = [k for k in kernels if not launches[k]["smem"] and k not in plan_smem
               and need_of(k) is not False]
        if ask and not smem_explicit and use_stored:
            extra, extra_why = _stored_trace_smem(cfg.workdir, name, ask, exact)
            for k, v in (extra or {}).items():
                if k in launches and not launches[k]["smem"]:
                    launches[k]["smem"] = v
                    launches[k]["inherited"].append("smem")
                    stored[k] = v
            if extra:
                stored_why = extra_why
            need = [k for k in kernels if not launches[k]["smem"] and need_of(k)]
            ask = [k for k in kernels if not launches[k]["smem"] and k not in plan_smem
                   and need_of(k) is not False]
        if ask and not stored:
            # Nothing could be inherited: the refusal says why, in the preview's words.
            _, stored_why = _stored_trace_smem(cfg.workdir, name, ask, exact)
    else:
        # A preview has no per-kernel launches: the same plan/store smem policy.
        for k in ([] if smem_explicit else kernels):
            if "shmem" in plan_of.get(k, {}):
                why = sasspatch.shmem_over_cap(plan_of[k]["shmem"])
                if why is not None:
                    return None, codeless_refusal(400, "plan", f"plan for {k!r}: {why}")
                plan_smem[k] = plan_of[k]["shmem"]
        need = [] if smem else [k for k in kernels if need_of(k)]
        ask = [] if smem else [k for k in kernels if k not in plan_smem
                               and need_of(k) is not False]
        if ask and not smem_explicit and use_stored:
            stored, stored_why = _stored_trace_smem(cfg.workdir, name, ask, exact)
    def _inherited_from(key, explicit_here):
        if explicit_here and launches:
            over = sorted({e.get(key + "_over") for e in
                           (launches or {}).values()
                           if e.get(key + "_over")})
            return "request+" + over[0] if len(over) == 1 else "request"
        if not launches:
            pkey = "shmem" if key == "smem" else key
            if explicit_here:
                return ("request+plan" if key in ("args", "input")
                        and kernels and plan_of and all(
                            plan_of.get(k, {}).get(key)
                            for k in kernels) else "request")
            if kernels and plan_of and all(pkey in plan_of.get(k, {}) for k in kernels):
                return "plan"
            return "default"
        got_p = [k for k in kernels if key in launches[k].get("from_plan", [])]
        if got_p:
            return "plan" if len(got_p) == len(kernels) else "mixed"
        got = [k for k in kernels if key in launches[k]["inherited"]]
        if not got:
            return "default"
        return "launch_spec" if len(got) == len(kernels) else "mixed"

    _got_p = [k for k in kernels if k in plan_smem]
    _plan_smem = ("all" if kernels and len(_got_p) == len(kernels)
                  else "some" if _got_p else "none")
    launch_from = {
        "grid": _inherited_from("grid", body.get("grid") is not None),
        "block": _inherited_from("block", body.get("block") is not None),
        # `stored` covers more than `launches`: _stored_trace_smem fills per-kernel gaps.
        "smem": ("request" if smem_explicit
                 else "plan" if _plan_smem == "all"
                 else "mixed" if _plan_smem == "some"
                 else "default" if not stored
                 else "launch_spec" if all(k in stored for k in kernels)
                 else "mixed"),
        "args": _inherited_from("args", body.get("args") is not None),
        "input": _inherited_from("input", body.get("input") is not None),
        "dims": _inherited_from("dims", body.get("dims") is not None),
        "gpu_type": ("request" if body.get("gpu_type") is not None
                     else "default"),
    }
    # Only when some kernel launches cooperatively: other traces keep their shape.
    _coop = [k for k in kernels if _coop_of(k)]
    if _coop:
        launch_from["cooperative"] = (
            "request" if coop_req else
            "plan" if len(_coop) == len(kernels) else "mixed")
    took = sorted({k for e in (launches or {}).values() for k in e["inherited"]} - {"smem"})
    # Said out loud: the run reads the remembered input, so a silent default would trace other data.
    skipped = [k for k in kernels
               if (launches or {}).get(k, {}).get("stored_input")
               and "input" not in launches[k].get("from_plan", ())]
    input_note = (
        f"kernel(s) {skipped}: the launch-spec store's 'input' (the fill model /api/sassrun "
        "remembered) is not inherited by a trace, so this trace runs on its own default fills "
        "and an unchanged request keeps its capture identity; send 'input', or set it in the "
        "plan, to trace on the run's data") if skipped else None
    return LaunchResolution(
        dict(body), launch_from, (["shmem"] if stored else []) + took, smem=stored,
        plan_smem=plan_smem, smem_why=stored_why, needy=need,
        smem_unknown=[k for k, v in known.items() if v is None], launches=launches, store=store,
        store_keys=store_keys, plan=plan_of.get(kernels[0]) if kernels else None,
        plan_used=sorted({k for e in (launches or {}).values()
                          for k in e.get("from_plan", [])}),
        plan_warp=plan_warp, input_note=input_note,
        plan_trace={k: (pw.get("warp"), pw.get("warps")) for k, pw in plan_of.items()},
        **{"plan_" + key: trace_info[key] for key in PLAN_INFO_KEYS}), None


def _resolve_record(cfg, name, body, *, verb, use_stored, art_fns, evaluate_plan, input_layers,
                    launching=None):
    """run and profile: the plan layer first, then the whole per-kernel record, merged before
    any request-shape validation so an omitted key inherits the layer below."""
    stored_used: list = []
    plan_used: list = []
    merged = dict(body)
    req_args = body.get("args")
    req_input = body.get("input")
    fn_raw = body.get("function")
    plan_ref, prefusal = _plan_ref(body)
    if prefusal is not None:
        return None, prefusal
    plan_wire = None
    plan_info: dict = {}
    if isinstance(fn_raw, str) and fn_raw:
        # `art_fns`: the names of the cubin that will run (a pending-window op's phase-A cubin).
        plan_wire, prefusal = plan_layer(
            cfg, name, fn_raw, plan_ref,
            art_fns if art_fns is not None
            else artifact_function_names(cfg, name),
            evaluate_plan, input_layers=input_layers, phase_a=bool(body.get("phase_a")),
            launching=launching)
        if prefusal is not None:
            return None, prefusal
        plan_wire, plan_info = _take_plan_info(plan_wire)
        # project_run layers its own dims and refuses a request dims itself.
        if (plan_wire or plan_info.get("pending")) \
                and body.get("dims") is not None \
                and input_layers is None:
            return None, dims_needs_plan(body["dims"], (plan_wire or {}).get("dims"))
    args_over = None
    input_over = None
    input_lower = None
    if plan_wire:
        from ..plan_ops import PLAN_RUN_KEYS
        if isinstance(merged.get("input"), dict):
            merged["input"], why = plan_exact_input(merged["input"])
            if why is not None:
                return None, why
        for k in PLAN_RUN_KEYS:
            if k == "bench" and plan_wire.get("bench_timed") is False:
                # the plan's `timed = false`: a request that names no bench runs untimed, and
                # `bench: true` below still takes the plan's settings
                continue
            if k == "timeout" and verb in OWN_TIMEOUT_VERBS:
                continue
            if k in plan_wire and merged.get(k) is None:
                merged[k] = plan_wire[k]
                plan_used.append(k)
            elif k == "args" and plan_wire.get("args"):
                merged["args"], why = merge_args_layers(plan_wire["args"], merged["args"], "plan")
                if why is not None:
                    return None, why
                args_over = "plan"
            elif k == "input" and plan_wire.get("input"):
                merged["input"], why = merge_input_layers(
                    plan_wire["input"], merged["input"], "plan")
                if why is not None:
                    return None, why
                input_over = "plan"
                input_lower = ("plan", plan_wire["input"])
        if merged.get("bench") is True and isinstance(plan_wire.get("bench"), dict):
            # `true` means the plan's own bench table, when it has one.
            merged["bench"] = plan_wire["bench"]
            plan_used.append("bench")
    # profile carries smem_carveout (ncu_profile@1's own key) and a portable_cluster_size its
    # launch already honours, and no other launch attribute (launch_attrs.profile_refused)
    if verb == "profile":
        from ...launch_attrs import profile_refused, verb_refusal
        others = profile_refused((plan_wire or {}).get("launch_attrs"))
        if others:
            return None, codeless_refusal(400, "plan", verb_refusal(verb, others),
                                          code="launch_attrs_verb")
    if use_stored and isinstance(fn_raw, str) and fn_raw:
        spec, refusal = _record_entry(cfg, name, fn_raw)
        if refusal is not None:
            return None, refusal
        # An explicit null inherits, as everywhere on this server; any explicit value, 0 too, wins.
        for k in _LAUNCH_SPEC_INHERITED:
            if k == "input" and _TRACE_INPUT_RULE.get():
                continue  # a trace preview: never the record's
            if k in spec and merged.get(k) is None:
                merged[k] = spec[k]
                stored_used.append(k)
            elif k == "args" and args_over is None and req_args is not None \
                    and "args" not in plan_used and spec.get("args"):
                merged["args"], why = merge_args_layers(
                    spec["args"], merged["args"], "launch-spec store")
                if why is not None:
                    return None, why
                args_over = "launch_spec"
                stored_used.append("args")
            elif k == "input" and input_over is None \
                    and req_input is not None \
                    and "input" not in plan_used and spec.get("input"):
                merged["input"], why = merge_input_layers(
                    spec["input"], merged["input"], "launch-spec store")
                if why is not None:
                    return None, why
                input_over = "launch_spec"
                input_lower = ("launch-spec store", spec["input"])
                stored_used.append("input")
    if plan_wire and isinstance(merged.get("input"), dict):
        # After the record's inheritance: an h5 binding remembered from a plan: false
        # run fills a plan's buffer exactly too.
        merged["input"], why = plan_exact_input(merged["input"])
        if why is not None:
            return None, why
    launch_from = {k: ("plan" if k in plan_used
                       else "launch_spec" if k in stored_used
                       else "request" if merged.get(k) is not None
                       else "default")
                   for k in _LAUNCH_SPEC_INHERITED}
    if args_over is not None:
        launch_from["args"] = "request+" + args_over
    if input_over is not None:
        launch_from["input"] = "request+" + input_over
    res = LaunchResolution(
        merged, launch_from, stored_used, plan=plan_wire, plan_used=plan_used,
        plan_warp=(plan_wire or {}).get("warp"),
        **{"plan_" + key: [plan_info[key]] if plan_info.get(key) else () for key in PLAN_INFO_KEYS})
    # The write-back remembers the request's own args and input, never the plan's;
    # over the record, the merged table is the new memory.
    res.remember_args = merged.get("args") if args_over != "plan" else req_args
    res.remember_input = merged.get("input") if input_over != "plan" else req_input
    req_layers = input_layers
    if req_layers is None and req_input is not None:
        req_layers = [("request", req_input)]
    if input_lower is not None:
        res.input_layers = [input_lower] + list(req_layers or ())
    elif req_layers is not None and req_input is not None:
        res.input_layers = list(req_layers)
    return res, None
