"""resolve_state: one plan's state dict -> the resolved plan, through a fixed order of stages."""
from __future__ import annotations

import inspect
import math
import os
import re
import sys
from typing import Optional

import numpy as np

from rsi_core import digest as _dg

from . import plan_eval as pe
from .plan_eval import (
    FILLS_HELP, PAGE_SIDE_FILLS, PLAN_KEYS, SM_MAP_FILLS, SM_SIDE_BYTES, _BUFFER_NAME, _FILL_TUNING_KEYS,
    _MAX_HIDDEN_BUFFERS, _NP_OF_ELEM, _OFFSETS_FILL_KEYS, _PERM_FILL_KEYS, _QUANT_FILL_ELEM, _QUANT_FILL_KEYS,
    _QUANT_FILLS, _RANDINT_FILL_KEYS, _RANDN_FILL_KEYS, _RECIPE_FILLS, _SEEDED_FILLS, _U8_ONLY_FILLS,
    _VALUE_FILLS, PlanError, _all_zero_recipe, _arg_dtype, _carried_alg, _carried_digest, _check_carried,
    _check_h5_count, _count_of, _fill_array, _fill_count, _fill_digest, _fill_tuning, _hidden_binding,
    _load_h5_input, _nd, _parse_spec, _prod, _quant_fill_params, _randn_params, _seed_patterns_mod,
    _spec_shape, _storage_bytes, _stray_fill_keys_text, _to_numpy, _vector_count_notes)
from .plan_launch import (_resolve_launch, _resolve_options, _resolved_plan, _resolved_row, _write_inputs_h5,
                          _write_resolved_json, resolve_param_bytes)
from .plan_defines import read_plan_defines
from .plan_task import WORKER_RECIPE, WORKER_RECIPE_DATA, select_shape
from .seed_policy import default_fast, fill_salt
from . import plan_slow

_POINT_FIELD_RE = re.compile(r"\{([^{}]*)\}")


def point_text(s: str, dims_res: dict, shape: Optional[str], what: str) -> str:
    if "{" not in s and "}" not in s:
        return s
    out, pos = [], 0
    for m in _POINT_FIELD_RE.finditer(s):
        out.append(s[pos:m.start()])
        if (key := m.group(1)) == "shape":
            if not shape:
                raise PlanError("contract", f"{what}: {{shape}} names the "
                                "point's shape, and the plan has no [shapes]")
            out.append(shape)
        elif key in dims_res:
            out.append(str(int(dims_res[key])))
        else:
            raise PlanError("contract", f"{what}: {{{key}}} in {s!r} is "
                            "neither a dim of the plan nor {shape}")
        pos = m.end()
    out.append(s[pos:])
    text = "".join(out)
    if "{" in text or "}" in text:
        raise PlanError("contract", f"{what}: unbalanced braces in {s!r}")
    return text


_PAIR_FIELDS = ("cols", "block", "group", "lo", "hi", "frac")
_SAMPLE_SCALED = ("q2", "nvfp4", "e4m3_f32", "u4_awq")
_PAIR_EXTENT = {"u4_awq": "k", "e4m3": "nrb", "e2m1": "rows", "q2": "rows",
                "nvfp4": "rows", "e4m3_f32": "rows"}


def _check_quant_pairs(res: dict, params: list) -> None:
    groups, sp = {}, None
    for pi, r in sorted(res.items()):
        f = r.get("fill") or {}
        pat = f.get("pattern")
        if pat not in _QUANT_FILLS or r.get("count") is None:
            continue
        name = str(params[pi].get("name") or f"arg {pi}")
        sp = sp or _seed_patterns_mod(name)
        if pat not in sp.PAIRED:
            continue
        try:
            salt = fill_salt(pat, f, pi)
            q = sp.quant_params(pat, int(r["count"]), salt=salt, params=_quant_fill_params(f), label=name)
        except ValueError as e:
            raise PlanError("contract", f"{e}; {FILLS_HELP}")
        fields = _PAIR_FIELDS + (("std",) if q["format"] in _SAMPLE_SCALED
                                 else ()) + (_PAIR_EXTENT[q["format"]],)
        lay = {k: q.get(k) for k in fields}
        key = (q["format"], int(f.get("seed", 1)), q["pair"])
        groups.setdefault(key, []).append((name, lay, q["scales"]))
    for key, halves in groups.items():
        if not any(sc for _n, _l, sc in halves):
            continue
        first, want, _sc = halves[0]
        for name, lay, _sc in halves[1:]:
            diff = sorted(k for k in lay if lay[k] != want[k])
            if not diff:
                continue
            raise PlanError("contract",
                            f"{name}: shares its stream ({key[0]}, seed {key[1]}, pair {key[2]}) with "
                            f"{first!r} but not its layout: {diff} differ ({ {k: want[k] for k in diff} } vs "
                            f"{ {k: lay[k] for k in diff} }). The halves of a pair carry the same params and "
                            f"cover the same rows; state another 'pair' for a different weight")


_EXPR_FILL_KEYS = ("cols", "block", "group", "pair", "lo", "hi", "pool", "wrap", "value", "total")


def _fill_exprs(val: dict, dims_res: dict, what: str) -> dict:
    if not any(isinstance(val.get(k), str) for k in _EXPR_FILL_KEYS) and not (
            isinstance(val.get("shape"), (list, tuple))
            and any(isinstance(x, str) for x in val["shape"])):
        return val
    from .abi import DimError, eval_dim

    def int_of(v: str, at: str) -> int:
        try:
            return int(v)
        except ValueError:
            pass
        try:
            return int(eval_dim(v, dims_res))
        except DimError as e:
            raise PlanError("contract", f"{at} {v!r}: {e} (name it under 'dims')")
    out = dict(val)
    for k in _EXPR_FILL_KEYS:
        v = out.get(k)
        if not isinstance(v, str):
            continue
        if k == "value":
            if out.get("fill") not in ("constant", "const", "bits"):
                continue
            try:
                float(v)
                continue
            except ValueError:
                pass
        out[k] = int_of(v, f"{what}.{k}")
    sh = out.get("shape")
    if isinstance(sh, (list, tuple)):
        out["shape"] = [int_of(x, f"{what}.shape") if isinstance(x, str) else x for x in sh]
    return out


def _fill_table_keys() -> set:
    return {"fill", "n", "count", "shape", "seed", "salt", "value", "sha256", "digest", *_FILL_TUNING_KEYS,
            *_QUANT_FILL_KEYS, *_PERM_FILL_KEYS, *_RANDINT_FILL_KEYS, *_RANDN_FILL_KEYS, *_OFFSETS_FILL_KEYS}


def _own_fill_keys(name: str) -> tuple:
    return {"perm": _PERM_FILL_KEYS, "randint": _RANDINT_FILL_KEYS,
            "randn": _RANDN_FILL_KEYS, "offsets": _OFFSETS_FILL_KEYS}[name]


_H5_BINDING_KEYS = frozenset({"h5", "dataset", "n", "count", "shape"})
_IGNORED_KERNEL_KEYS = ("kernel", "kernel_source", "triton_kernel")
_IGNORED_COMPARE_KEYS = ("compare", "reference", "check")
_REFUSED_SUITE_KEYS = ("h5_suite", "suite", "kernel_mode", "scratch_ptr")
_TENSOR_MAP_HELP = ("plan_generate {name, function, format: \"toml\", comments: true} lists a tensor_map "
                    "row's keys")


class _Resolution:
    # One plan's resolution: the stages below fill these in order.
    pb_decl = dims = outputs_decl = outputs_names = pb_row = pb_rec = None
    grid = block = smem = gpu = cluster = launch_attrs = atol = rtol = task = None
    bench = trace = readback = saved = capture = timeout = ref = ref_launch = defines = None
    cooperative, save_h5, nsig = False, True, 0
    h5_every_gpu = False

    def __init__(self, job: dict, state: dict, run_fn, notes: list, shape_info: Optional[dict]):
        from .abi import ELEM_BYTES
        self.job, self.state, self.run_fn, self.notes, self.eb = job, state, run_fn, notes, ELEM_BYTES
        self.shape_info, self.point = shape_info, shape_info["shape"] if shape_info else None
        self.digests = job.get("digests", True) is not False
        # the fills only the worker draws (WORKER_RECIPE_DATA) that this evaluation leaves to it as
        # recipes: every one for True, the named ones for a list (the capture verbs name only those
        # their own run path carries), none for False
        rd = job.get("recipe_data")
        self.recipe_fills = (frozenset(WORKER_RECIPE_DATA) if rd is True
                             else frozenset(rd or ()) & frozenset(WORKER_RECIPE_DATA))
        self.frozen_fills, self.params = isinstance(state.get("task"), dict), job["params"]
        self.out_json, self.out_h5 = job.get("out_json"), job.get("out_h5")
        self.own_h5 = os.path.basename(self.out_h5) if self.out_h5 else None
        # where the evaluation's inputs file is published (a staged out_h5 is not), which the own-inputs
        # rule compares a binding with (_reaches_own_inputs)
        self.own_path = job.get("published_h5") or self.out_h5
        self.h5_rel = job.get("h5_rel") or self.own_h5
        self.elem_cap = int(job.get("h5_max_elems") or 0)
        self.gen_cap = int(job.get("gen_buf_max_bytes") or 0)
        self.dims_res, self.packs, self.hidden_bind, self.by_name, self.roles = {}, {}, {}, {}, {}
        self.bufs, self.in_idx, self.out_idx, self.in_sig, self.out_sig = [], [], [], [], []
        self.res, self.ps_stated, self.expected_arr, self.expected_shape = {}, {}, {}, {}
        self.expected_ref, self.tol_by_name, self.places, self.ktime_compare = {}, {}, {}, {}
        self.probes: set = set()
        # the slow-plan guard (plan_slow): off for the other shapes an evaluation checks without running
        # them, and the sentences of each slow buffer a refusing plan holds, raised once binding ends
        self.slow_check = job.get("slow_check", True) is not False
        self.allow_slow = False
        self.slow: list = []
        # the plan's probes the kernel declares const, which the probe made outputs
        self.const_probes: set = set()
        self.ref_in, self.ref_out_sig = [], []


def resolve_state(job: dict, state: dict, run_fn, src_hash: str, *,
                  fmt: str = "python", header: Optional[dict] = None) -> dict:
    # The stage order is part of the contract: it decides which refusal a plan with two problems gets.
    notes = []
    state, shape_info = select_shape(state, job.get("shape"), job.get("variant"))
    rx = _Resolution(job, state, run_fn, notes, shape_info)
    _check_plan(rx)
    _resolve_dims_and_packs(rx)
    _add_hidden_buffers(rx)
    _assign_roles(rx)
    rx.res = {i: {"array": None, "count": None, "fill": None, "value": None, "recipe": None, "shape": None}
              for i in range(len(rx.params))}
    _bind_by_name(rx)
    _bind_positional(rx)
    if rx.slow:
        raise PlanError("contract", " ".join(rx.slow), code=plan_slow.CODE)
    _check_quant_pairs(rx.res, rx.params)
    _bind_expected(rx)
    _size_page_side_tables(rx)
    _check_pack_layout(rx)
    _check_buffer_reach(rx)
    _require_scalars(rx)
    _resolve_launch(rx)
    _resolve_options(rx)
    wrote_h5 = _write_inputs_h5(rx, src_hash)
    args_out = [_resolved_row(rx, pi) for pi in range(len(rx.params))]
    notes.extend(_vector_count_notes(rx.params, rx.res))
    resolved = _resolved_plan(rx, src_hash, fmt, header, args_out, wrote_h5)
    if job.get("infile_sha256"):
        # which half of the identity a later edit changed, for the stale reason a person reads
        resolved["infile_sha256"] = job["infile_sha256"]
    if rx.out_json:
        _write_resolved_json(rx.out_json, resolved)
    return {"ok": True, "stage": "done", "resolved": resolved, "notes": notes}


def _check_plan(rx: _Resolution) -> None:
    state = rx.state
    for k in _IGNORED_KERNEL_KEYS:
        if k in state:
            rx.notes.append(f"'{k}' is ignored: the subject is the kernel (CUDA Explorer compiles it)")
    _cmp_hints = {"compare": "run with compare: true or ref_compare",
                  "reference": "expected (expected outputs) or ref (a saved build v_…)",
                  "check": "expected, atol, and rtol (or ref_config for compare tolerances)"}
    for k in _IGNORED_COMPARE_KEYS:
        if k in state:
            rx.notes.append(f"'{k}' is ignored by plans: use {_cmp_hints[k]}")
    for k in _REFUSED_SUITE_KEYS:
        if k in state:
            raise PlanError("contract", f"'{k}' is not supported in a "
                            "CUDA Explorer plan (one subject, one launch)")
    if unknown := sorted(k for k in state if isinstance(k, str) and k not in PLAN_KEYS
                         and k != pe.INHERITED_SASS_KEY):        # the serve's own mark (plan_eval.stacked_plan)
        raise PlanError("contract", "unknown plan key(s) " + ", ".join(repr(k) for k in unknown)
                        + " — known: " + ", ".join(sorted(PLAN_KEYS)))
    rx.defines = read_plan_defines(state)
    rx.allow_slow = plan_slow.allowed(state)
    rx.pb_decl = rx.state.get("param_bytes")
    if rx.pb_decl is not None and rx.state.get("args"):
        raise PlanError("contract", "a plan has [args] or [param_bytes], never both: [param_bytes] replays "
                                    "the captured parameter buffer, [args] builds one from the signature "
                                    "(param_bytes_with_args)", code="param_bytes_with_args")
    if rx.run_fn is not None and len(inspect.signature(rx.run_fn).parameters) >= 2:
        raise PlanError("contract", "run(inputs, kernel) — the imperative injected-kernel form — is "
                                    "refused here: a plan describes ONE launch of the subject kernel; "
                                    "run that form with KernelBox (kbox iterate)")


def _resolve_dims_and_packs(rx: _Resolution) -> None:
    dims = rx.state.get("dims")
    if dims is not None and not isinstance(dims, dict):
        raise PlanError("contract", "'dims' must be a dict {name: int|expr}")
    rx.dims = dims
    if dims:
        from .abi import DimError, resolve_dims
        try:
            rx.dims_res = resolve_dims(dims)
        except DimError as e:
            raise PlanError("contract", f"'dims': {e}")
    decl = rx.state.get("packs")
    if decl is None:
        return
    if not isinstance(decl, dict) or not decl or not all(isinstance(k, str) and k for k in decl):
        raise PlanError("contract", "'packs' must be a non-empty table {group name: {bytes = N}}")
    for g, ent in decl.items():
        what = f"packs[{g!r}]"
        if not isinstance(ent, dict):
            raise PlanError("contract", f"{what} must be a table {{bytes = N}}")
        if unknown := sorted(set(ent) - {"bytes"}):
            raise PlanError("contract", f"{what}: unknown key(s) " + ", ".join(repr(k) for k in unknown)
                            + " — a pack group takes only 'bytes'")
        if "bytes" not in ent:
            raise PlanError("contract", f"{what}: needs 'bytes' (the group's total size)")
        nb = _count_of(ent["bytes"], f"{what}.bytes", rx.dims_res)
        if rx.elem_cap and nb > rx.elem_cap:
            raise PlanError("contract", f"{what}: {nb} bytes is above the run's per-buffer cap {rx.elem_cap} "
                                        f"— a pack group ships as literal bytes")
        rx.packs[g] = {"bytes": int(nb)}


def _add_hidden_buffers(rx: _Resolution) -> None:
    rx.params = [dict(p) for p in rx.params]
    rx.nsig = len(rx.params)
    decl = rx.state.get("buffers")
    if decl is None:
        return
    if not isinstance(decl, dict) or not decl:
        raise PlanError("contract", "'buffers' must be a non-empty table {name = <binding with dtype>} ("
                        + _TENSOR_MAP_HELP + ")")
    sig_names = {p["name"] for p in rx.params}
    for nm, val in decl.items():
        what = f"buffers[{nm!r}]"
        if not isinstance(nm, str) or not _BUFFER_NAME.fullmatch(nm):
            raise PlanError("contract", f"{what}: a buffer name is an identifier ([A-Za-z_][A-Za-z0-9_]*, at "
                                        f"most 64 characters)")
        if nm in sig_names:
            raise PlanError("contract", f"{what}: {nm!r} is a parameter "
                            "of this kernel — bind it under [args]")
        role = None
        if isinstance(val, dict) and "role" in val:
            val = dict(val)
            role = val.pop("role")
            if role not in ("input", "output"):
                raise PlanError("contract", f"{what}: role must be 'input' or 'output'")
        elem, bind = _hidden_binding(val, what)
        pi = len(rx.params)
        param = {"name": nm, "kind": "buffer", "elem": elem, "hidden": True,
                 "role": role or "input", "lanes": 1, "count": None, "param": pi,
                 "type": f"[buffers] {elem}"}
        if role is not None:
            param["declared_role"] = role
        rx.params.append(param)
        rx.hidden_bind[pi] = bind
    if len(rx.params) - rx.nsig > _MAX_HIDDEN_BUFFERS:
        raise PlanError("contract",
                        f"'buffers' has {len(rx.params) - rx.nsig} entries; at most {_MAX_HIDDEN_BUFFERS}")


def _assign_roles(rx: _Resolution) -> None:
    params = rx.params
    rx.by_name = {p["name"]: i for i, p in enumerate(params)}
    rx.bufs = [i for i, p in enumerate(params) if p["kind"] == "buffer"]
    decl = rx.state.get("outputs")
    rx.roles = {i: params[i].get("role", "output") for i in rx.bufs}
    if isinstance(decl, (list, tuple)) and decl and all(isinstance(x, str) for x in decl):
        for nm in decl:
            if nm not in rx.by_name or params[rx.by_name[nm]]["kind"] != "buffer":
                raise PlanError("contract", f"'outputs' names {nm!r}, which is not a buffer parameter of "
                                            f"this kernel (buffers: {[params[i]['name'] for i in rx.bufs]})")
        for i in rx.bufs:
            rx.roles[i] = "output" if params[i]["name"] in decl else "input"
            if params[i].get("declared_role", rx.roles[i]) != rx.roles[i]:
                raise PlanError("contract", f"buffers[{params[i]['name']!r}]: role "
                                f"{params[i]['declared_role']!r} disagrees with 'outputs'")
        rx.outputs_names = [params[i]["name"] for i in rx.bufs if rx.roles[i] == "output"]
        decl = None
    elif decl is None and rx.state.get("inputs") is None:
        # A probe the kernel declares const (a counter written through a cast) is written by design,
        # so naming it in `probes` makes it an output, as `outputs` would (LAUNCH_PLAN.md §1.11).
        # Not where buffers bind by position, whose order the roles decide.
        rx.const_probes = set(pe.const_probes(rx.state.get("probes"), rx.by_name, params))
        for i in rx.const_probes:
            rx.roles[i] = "output"
    rx.outputs_decl = decl
    rx.in_idx = [i for i in rx.bufs if rx.roles[i] == "input"]
    rx.out_idx = [i for i in rx.bufs if rx.roles[i] == "output"]
    rx.in_sig = [i for i in rx.in_idx if i < rx.nsig]
    rx.out_sig = [i for i in rx.out_idx if i < rx.nsig]
    # The reference's positional view is the signature's: a const probe stays where run(inputs) and
    # a positional 'expected' found it before it was a probe
    rx.ref_in = [i for i in rx.bufs if rx.roles[i] == "input" or i in rx.const_probes]
    rx.ref_out_sig = [i for i in rx.out_sig if i not in rx.const_probes]


def _bind_by_name(rx: _Resolution) -> None:
    args, params = rx.state.get("args"), rx.params
    if args is not None:
        if not isinstance(args, dict):
            raise PlanError("contract", "'args' must be a dict keyed by parameter name")
        for nm, val in args.items():
            if nm not in rx.by_name or rx.by_name[nm] >= rx.nsig:
                extra = (f" — {nm!r} is a [buffers] entry, bound there" if nm in rx.by_name else "")
                raise PlanError("contract", f"args[{nm!r}]: no such parameter (parameters: "
                                            f"{[p['name'] for p in params[:rx.nsig]]})" + extra)
            pi = rx.by_name[nm]
            what = f"args[{nm!r}]"
            if (kind := params[pi]["kind"]) == "buffer":
                if isinstance(val, dict) and "dtype" in val:
                    val = _arg_dtype(params[pi], val, what, rx.notes)
                _bind_buffer(rx, pi, val, what)
            elif kind == "tensor_map":
                _bind_tensor_map(rx, pi, val, what)
            else:
                _bind_scalar(rx, pi, val, what)
    for pi, bind in rx.hidden_bind.items():
        _bind_buffer(rx, pi, bind, f"buffers[{rx.params[pi]['name']!r}]")


def _bind_positional(rx: _Resolution) -> None:
    if (inputs := rx.state.get("inputs")) is not None:
        ins = list(inputs.values()) if isinstance(inputs, dict) else list(inputs)
        if len(ins) > len(rx.in_sig):
            raise PlanError("contract",
                            f"'inputs' has {len(ins)} tensors but the kernel has {len(rx.in_sig)} input "
                            f"(const*) buffers — name them in 'args', or list 'outputs' to change roles")
        for k, val in enumerate(ins):
            pi = rx.in_sig[k]
            if _unbound(rx.res[pi]):
                _bind_buffer(rx, pi, val, f"inputs[{k}]")
    decl = rx.outputs_decl
    if isinstance(decl, int) and not isinstance(decl, bool):
        if decl != len(rx.out_sig):
            rx.notes.append(f"'outputs': {decl} declared, the signature has {len(rx.out_sig)} output buffers")
    elif decl is not None:
        specs = [decl] if isinstance(decl, str) else list(decl)
        for k, spec in enumerate(specs[:len(rx.out_sig)]):
            pi = rx.out_sig[k]
            if _unbound(rx.res[pi]):
                _bind_buffer(rx, pi, spec, f"outputs[{k}]")
    if (n_key := rx.state.get("n")) is not None:
        if "n" in rx.by_name and rx.params[rx.by_name["n"]]["kind"] == "scalar":
            if rx.res[rx.by_name["n"]]["value"] is None:
                _bind_scalar(rx, rx.by_name["n"], n_key, "'n'")
        else:
            rx.notes.append("'n' given but the kernel has no scalar named n")
    if (plist := rx.state.get("params")) is not None:
        if not isinstance(plist, (list, tuple)):
            raise PlanError("contract", "'params' must be a list")
        if len(plist) != rx.nsig:
            raise PlanError("contract",
                            f"'params' has {len(plist)} entries; the kernel has {rx.nsig} parameters")
        for pi, ent in enumerate(plist):
            what = f"params[{pi}]"
            if isinstance(ent, str) and ent[:2] in ("in", "ou"):
                pass
            elif isinstance(ent, dict) and "scalar" in ent:
                if rx.params[pi]["kind"] != "scalar":
                    raise PlanError("contract", f"{what}: {{scalar}} given for a buffer parameter")
                # KernelBox's {scalar, expr} names a dims expression here; a missing value is never 0
                val = ent["value"] if "value" in ent else (str(ent["expr"]) if "expr" in ent
                                                           else None)
                if val is None:
                    raise PlanError("contract", f"{what}: {{scalar}} needs a 'value' (or an 'expr' "
                                                "over dims)", code="scalar_unbound")
                _bind_scalar(rx, pi, val, what)
            elif isinstance(ent, (int, float)) and not isinstance(ent, bool):
                if rx.params[pi]["kind"] == "scalar":
                    _bind_scalar(rx, pi, ent, what)
    if (extra := rx.state.get("extra_params")) is not None:
        sc = [i for i, p in enumerate(rx.params) if p["kind"] == "scalar"
              and rx.res[i]["value"] is None and p["name"] != "n"]
        for k, val in enumerate(list(extra)[:len(sc)]):
            _bind_scalar(rx, sc[k], val, f"extra_params[{k}]")


# scalar elems a dim never binds by name (abi.derive_args gives a float 1.0)
_FLOAT_SCALARS = ("f32", "f64", "f16", "bf16")


def _require_scalars(rx: _Resolution) -> None:
    """Every scalar parameter of the signature has a value. A launch filled a scalar the plan
    left out with the thread count (grid x block; 1.0 for a float), so a size the kernel indexes
    by could reach past its buffers with no word said. An integer scalar named like a dim takes
    the dim (the dim vocabulary, by name; abi.derive_args: a float never does), an empty tag
    struct its padding byte, and a [param_bytes] plan replays the captured buffer whole."""
    if rx.pb_decl is not None:
        return
    for pi in range(rx.nsig):
        p = rx.params[pi]
        if p.get("kind") != "scalar" or p.get("tag") or rx.res[pi]["value"] is not None:
            continue
        nm = p.get("name") or f"p{pi}"
        if nm in rx.dims_res and p.get("elem") not in _FLOAT_SCALARS:
            continue
        typ = f" ({p['type']})" if p.get("type") else ""
        raise PlanError("contract", f"args[{nm!r}]: the scalar parameter {nm!r}{typ} has no value — bind "
                                    f"it in the plan's args ({nm} = <a number or a dims expression>; a "
                                    "python plan may use 'n', 'params' or 'extra_params' too); a launch "
                                    "never guesses a scalar from the thread count",
                        code="scalar_unbound")


def _unbound(r: dict) -> bool:
    return r["array"] is None and r["fill"] is None


def _capped(rx: _Resolution, n: int, what: str, elem: str = "u8", generated: bool = False) -> int:
    if generated:
        nb = n * rx.eb.get(elem, 8)
        if rx.gen_cap and nb > rx.gen_cap:
            raise PlanError("contract", f"{what}: {n} {elem} elements is {nb} bytes, above the "
                                        f"generated-fill byte cap {rx.gen_cap} (KSCOPE_MAX_GEN_BUF_BYTES)")
        return n
    if rx.elem_cap and n > rx.elem_cap:
        raise PlanError("contract", f"{what}: {n} elements is above the run's per-buffer cap {rx.elem_cap}")
    return n


def _h5_ref(rx: _Resolution, val: dict, what: str) -> tuple:
    ds = val.get("dataset")
    if not isinstance(val["h5"], str) or not isinstance(ds, str):
        raise PlanError("contract", f"{what}: an h5 binding needs {{'h5': <path>, 'dataset': <name>}}")
    path = point_text(val["h5"], rx.dims_res, rx.point, what)
    ds = point_text(ds, rx.dims_res, rx.point, what)
    if not rx.own_path:
        return path, ds
    if _reaches_own_inputs(rx, path):
        raise PlanError("contract", f"{what}: {path!r} reaches {os.path.basename(rx.own_path)}, the plan's own "
                                    f"staging file, which every evaluation rewrites — bind a copy of it kept "
                                    f"elsewhere or under another name, or another plan's inputs file")
    return path, ds


def _reaches_own_inputs(rx: _Resolution, path: str) -> bool:
    """Whether the binding ``path`` reaches this plan's own inputs file, the one this evaluation publishes
    (``published_h5``). The binding is joined as the launch joins it (launch/wire.py:_plan_h5_path, then
    launch/roots.py:confined): a bare name beside the plan (``plan_dir``, the directory of the plan's
    resolved file) and under each h5 root, a relative path under each h5 root, an absolute path as given.
    It is refused when any of those resolves to where the own path resolves. Both sides resolve through
    toolbox.visible_path, as the loader's _resolve_h5 does: it follows every symlink of either chain (an
    alias of the own file, a symlink the own path itself is, ``..`` after a directory symlink) and needs
    neither file to exist, so the check holds on a first evaluation too. A spelling the read jail hides,
    such as another person's /proc/<pid>/root, reaches nothing, and it never raises, so a live pid answers
    as a dead one does, and a hidden spelling under one root does not stop the next root's check.
    Every root counts, not only the first with the file, so the answer does not hang on the loader's
    order or on a shadowing copy that may go later. Another plan's inputs file lives elsewhere and stays
    bindable, even when it has the same name (every version of an artifact has its own
    ``plans/<fn>.inputs.h5``)."""
    from .toolbox import visible_path
    memo: dict = {}
    own = visible_path(rx.own_path, memo)
    if own is None:
        return False
    if os.path.isabs(path):
        return visible_path(path, memo) == own
    roots = [str(r) for r in (rx.job.get("h5_roots") or ())]
    plan_dir = str(rx.job.get("plan_dir") or "")
    bases = ([plan_dir] if plan_dir and os.sep not in path else []) + roots
    return any(visible_path(os.path.join(b, path), memo) == own for b in bases if b)


def _bind_buffer(rx: _Resolution, pi: int, val, what: str) -> None:
    elem = rx.params[pi]["elem"]
    if isinstance(val, dict):
        val = _fill_exprs(val, rx.dims_res, what)
    if isinstance(val, str):
        _bind_spec_string(rx, pi, val, what, elem)
    elif not isinstance(val, dict):
        _bind_values(rx, pi, val, what, elem)
    elif "pack" in val:
        _bind_pack_member(rx, pi, val, what)
    elif val.get("fill") in SM_MAP_FILLS:
        _bind_sm_side(rx, pi, val, what, elem)
    elif val.get("fill") in PAGE_SIDE_FILLS:
        _bind_page_side(rx, pi, val, what, elem)
    elif "h5" in val:
        _bind_h5(rx, pi, val, what, elem)
    elif "fill" in val:
        _bind_fill_table(rx, pi, val, what, elem)
    else:
        _bind_values(rx, pi, val, what, elem)


def _bind_spec_string(rx: _Resolution, pi: int, val: str, what: str, elem: str) -> None:
    s_elem, n, shape = _parse_spec(val, what, rx.dims_res)
    if s_elem != elem:
        rx.notes.append(f"{what}: spec dtype {s_elem} differs from the "
                        f"signature's {elem}; the signature wins")
    r = rx.res[pi]
    r.update(count=_capped(rx, n, what, elem, True), shape=shape, fill={"pattern": "zero"},
             recipe={"pattern": "zero"})
    if rx.run_fn is not None:
        r["array"] = np.zeros(n, dtype=_NP_OF_ELEM[elem])


def _bind_values(rx: _Resolution, pi: int, val, what: str, elem: str) -> None:
    src_arr = _to_numpy(val, what)
    arr = src_arr.reshape(-1)
    rx.res[pi].update(array=arr, count=_capped(rx, int(arr.size), what, elem), shape=_nd(list(src_arr.shape)),
                      fill={"pattern": "array", "dtype": str(arr.dtype)})


def _bind_pack_member(rx: _Resolution, pi: int, val: dict, what: str) -> None:
    g = val.get("pack")
    if not isinstance(g, str) or not g:
        raise PlanError("contract", f"{what}: 'pack' must be a group name string")
    if g not in rx.packs:
        raise PlanError("contract", f"{what}: pack group {g!r} is not declared under 'packs' (groups: "
                                    f"{sorted(rx.packs)})")
    off = val.get("offset")
    if isinstance(off, bool) or not isinstance(off, (int, np.integer)) or int(off) < 0:
        raise PlanError("contract", f"{what}: a pack binding needs 'offset' — a stated byte offset >= 0 "
                                    f"(offsets are stated, never computed)")
    rest = {k: v for k, v in val.items() if k not in ("pack", "offset")}
    if rest.get("fill") in PAGE_SIDE_FILLS:
        raise PlanError("contract", f"{what}: a {rest['fill']!r} table cannot be packed — a pack group ships "
                                    f"as ONE buffer of literal bytes, and the worker writes the measured "
                                    f"table into a buffer of its own")
    if unknown := sorted(set(rest) - (_fill_table_keys() | {"h5", "dataset"})):
        raise PlanError("contract", f"{what}: unknown pack-binding key(s) "
                        + ", ".join(repr(k) for k in unknown)
                        + " — a pack binding takes 'pack', 'offset' and one content binding (a fill table, "
                          "an h5 binding, or 'n')")
    if "h5" not in rest and "fill" not in rest:
        if any(k in rest for k in ("seed", "salt", "value")):
            raise PlanError("contract", f"{what}: 'seed'/'salt'/'value' only mean something with 'fill'")
        if not any(k in rest for k in ("n", "count", "shape")):
            raise PlanError("contract", f"{what}: a packed member needs its content: a fill table, an h5 "
                                        f"binding, or 'n' (zeroed)")
        rest = dict(rest, fill="zero")
    rx.res[pi]["pack"] = {"group": g, "offset": int(off)}
    _bind_buffer(rx, pi, rest, what)


def _bind_sm_side(rx: _Resolution, pi: int, val: dict, what: str, elem: str) -> None:
    fill = val["fill"]
    if unknown := sorted(set(val) - {"fill", "n", "count"}):
        raise PlanError("contract", f"{what}: an {fill!r} fill takes no options — unknown key(s) "
                        + ", ".join(repr(k) for k in unknown))
    if elem != "u8":
        raise PlanError("contract", f"{what}: an {fill!r} fill is u8 only (this buffer is {elem}) — "
                                    f"the map is one byte per SM")
    if (n := val.get("n", val.get("count"))) is not None and _count_of(n, what, rx.dims_res) != SM_SIDE_BYTES:
        raise PlanError("contract",
                        f"{what}: an {fill!r} buffer is exactly {SM_SIDE_BYTES} bytes (the map "
                        f"format's ceiling, so it fits any chip) — drop 'n', or state {SM_SIDE_BYTES}")
    rx.res[pi].update(count=SM_SIDE_BYTES, fill={"pattern": fill})


def _bind_page_side(rx: _Resolution, pi: int, val: dict, what: str, elem: str) -> None:
    fill = val["fill"]
    allowed = ({"fill", "buffer", "n", "count"} if fill == "page_side" else {"fill", "n", "count"})
    if unknown := sorted(set(val) - allowed):
        raise PlanError("contract", f"{what}: a {fill!r} fill takes only {sorted(allowed)} — unknown key(s) "
                        + ", ".join(repr(k) for k in unknown))
    want = "u8" if fill == "page_side" else "u32"
    if elem != want:
        raise PlanError("contract", f"{what}: a {fill!r} table is {want} (this buffer is {elem})"
                        + (" — one byte per 2 MiB page" if fill == "page_side" else " — one 32-bit mask"))
    if "n" in val and "count" in val:
        raise PlanError("contract",
                        f"{what}: state the length once ('n' or 'count', not both) — it is derived anyway")
    n = val.get("n", val.get("count"))
    r = rx.res[pi]
    if fill == "side_hash":
        if n is not None and _count_of(n, what, rx.dims_res) != 1:
            raise PlanError("contract", f"{what}: a 'side_hash' table is ONE u32 — drop 'n', or state 1")
        r.update(count=1, fill={"pattern": fill})
        return
    tgt = val.get("buffer")
    bufs = [q["name"] for q in rx.params if q["kind"] == "buffer"]
    if not isinstance(tgt, str) or tgt not in rx.by_name or rx.params[rx.by_name[tgt]]["kind"] != "buffer":
        raise PlanError("contract", f"{what}: a 'page_side' fill needs 'buffer', the name of the buffer it "
                                    f"describes (buffers: {bufs}); got {tgt!r}")
    if rx.by_name[tgt] == pi:
        raise PlanError("contract", f"{what}: a page_side table cannot describe itself")
    rx.ps_stated[pi] = (None if n is None else _count_of(n, what, rx.dims_res))
    r["fill"] = {"pattern": fill, "buffer": tgt}


def _bind_h5(rx: _Resolution, pi: int, val: dict, what: str, elem: str) -> None:
    if "salt" in val:
        raise PlanError("contract", f"{what}: 'salt' has no meaning for h5")
    if unknown := sorted(set(val) - _H5_BINDING_KEYS):
        raise PlanError("contract", f"{what}: unknown h5-binding key(s) "
                        + ", ".join(repr(k) for k in unknown)
                        + " — an h5 binding takes h5, dataset and n/count/shape (one content binding per "
                          "buffer)")
    h5p, ds = _h5_ref(rx, val, what)
    r = rx.res[pi]
    r["fill"] = {"pattern": "h5", "path": h5p, "dataset": ds}
    shape = _spec_shape(val.get("shape"), what)
    n = val.get("n", val.get("count"))
    if n is None and shape is not None:
        n = _prod(shape)
    if n is not None:
        r["count"] = _capped(rx, _count_of(n, what, rx.dims_res), what, elem)
    r["shape"] = _nd(shape)
    _check_h5_count(rx.job, h5p, ds, r.get("count"), what, rx.point)


def _bind_fill_table(rx: _Resolution, pi: int, val: dict, what: str, elem: str) -> None:
    if unknown := sorted(set(val) - _fill_table_keys()):
        raise PlanError("contract", f"{what}: unknown fill key(s) " + ", ".join(repr(k) for k in unknown)
                        + f" — a fill table takes fill, n/count/shape, seed, salt, value, digest (or the old "
                          f"sha256), {list(_FILL_TUNING_KEYS)}, the quantized params "
                          f"{list(_QUANT_FILL_KEYS)}, perm's {list(_PERM_FILL_KEYS)}, randint's "
                          f"{list(_RANDINT_FILL_KEYS)}, randn's {list(_RANDN_FILL_KEYS)} and offsets' "
                          f"{list(_OFFSETS_FILL_KEYS)}; {FILLS_HELP}")
    has_carried = "digest" in val or "sha256" in val
    carried = _carried_digest(val, what) if has_carried else None
    val = _with_fast_choice(val, has_carried, rx.frozen_fills, what)
    name = str(val["fill"])
    rp = _RECIPE_FILLS.get(name)
    # A run() reference reads its inputs as host arrays, so a buffer it reads is drawn here: as a
    # worker recipe it has no array, and _reference_input refused the plan for it.
    worker = name in rx.recipe_fills and not _reference_reads(rx, pi)
    d, shape = _fill_count_dict(rx, val, what, elem, rp is not None or worker)
    rx.res[pi]["shape"] = shape
    qp = (_quant_fill_params(val) if rp in _QUANT_FILLS else
          _randn_params(val) or {} if rp == "randn" else {})
    _refuse_foreign_fill_keys(val, name, rp, what)
    tune = _fill_tuning(val, rp or name, what)
    if "value" in val and rp not in _VALUE_FILLS:
        raise PlanError("contract", f"{what}: 'value' has no meaning for fill {name!r} (fills that take it: "
                                    f"{list(_VALUE_FILLS)}); {FILLS_HELP}")
    if worker:
        _bind_worker_recipe(rx, pi, val, int(d["n"]), what, carried)
        return
    f = {"pattern": name, **{k: val[k] for k in ("seed", "salt", "value") if k in val}, **qp}
    if name == "perm":
        f.update({k: int(val[k]) for k in _PERM_FILL_KEYS if val.get(k) is not None})
    if name in ("randint", "offsets"):
        f.update({k: val[k] for k in _own_fill_keys(name) if val.get(k) is not None})
    f.update(tune)
    r = rx.res[pi]
    r["fill"] = f
    r["count"] = d["n"]
    seed = val.get("seed", 1)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise PlanError("contract", f"{what}: 'seed' must be an int")
    try:
        salt = fill_salt(name, val, pi)
        if "salt" in val:
            f["salt"] = salt
    except ValueError as e:
        raise PlanError("contract", f"{what}: {e}; {FILLS_HELP}") from e
    if rp in _U8_ONLY_FILLS and elem != "u8":
        raise PlanError("contract",
                        f"{what}: fill {rp!r} is u8 only (this buffer is {elem}) — a byte pattern has no "
                        f"meaning in a wider element; use 'randn' for a numeric fill")
    if rp in _QUANT_FILL_ELEM and elem != _QUANT_FILL_ELEM[rp]:
        raise PlanError("contract", f"{what}: fill {rp!r} is {_QUANT_FILL_ELEM[rp]} only (this buffer is "
                                    f"{elem}) — a quantized format has one storage element")
    if has_carried and rp is None:
        key = "sha256" if "sha256" in val else "digest"
        raise PlanError("contract",
                        f"{what}: {key!r} only rides on a recipe fill ({sorted(set(_RECIPE_FILLS))})")
    # a recipe is drawn by the worker, while KernelScope (the serve or the command line) composes a pack
    # group's members and builds data itself
    own_drawn = rp is None or rx.res[pi].get("pack") is not None
    if _slow_fill(rx, rp or name, val, int(d["n"]), elem, what, has_carried,
                  "kernelscope" if own_drawn else "worker", qp if rp in _QUANT_FILLS else None) or rx.slow:
        # this buffer or an earlier one refuses the plan: the row is bound, so no positional binding takes
        # it again, and nothing is drawn, streamed or checked by a draw until the slow buffers are fixed
        return
    if rp is None:
        r["array"] = _fill_array(d, elem, what, pi)
        return
    recipe = {"pattern": rp}
    if "salt" in val:
        recipe["salt"] = salt
    if rp in _SEEDED_FILLS:
        recipe["seed"] = int(seed)
    if rp in _VALUE_FILLS:
        recipe["value"] = val.get("value", 0)
    recipe.update(qp)
    recipe.update(tune)
    r["recipe"] = recipe
    if carried is not None:
        _check_carried(carried, _fill_digest(d, elem, what, pi, alg=_carried_alg(carried, what)), what)
        r["fill_digest"] = carried
    if rx.run_fn is not None:
        r["array"] = _fill_array(d, elem, what, pi)
    if not rx.digests and r["array"] is None:
        if rp in _QUANT_FILLS:              # without a digest the params are still checked
            sp = _seed_patterns_mod(what)
            try:
                sp.quant_params(rp, int(d["n"]), salt=salt, params=qp, label=what)
            except ValueError as e:
                raise PlanError("contract", f"{e}; {FILLS_HELP}")
        return
    if _all_zero_recipe(recipe) or r.get("fill_digest") is not None:
        return
    if r["array"] is not None:
        r["fill_digest"] = _dg.of_bytes(_storage_bytes(r["array"], elem), pe.fill_digest_alg())
    else:
        r["fill_digest"] = _fill_digest(d, elem, what, pi)


def _with_fast_choice(val: dict, has_carried: bool, frozen: bool, what: str) -> dict:
    # A task plan (frozen) and a row with an eval digest keep fill rules 2's fast: their recorded
    # identities and digests were earned on those bytes, so only an explicit "mix" draws the mix fill.
    name = str(val["fill"])
    if name not in ("randn", "rand", "randbytes"):
        return val
    fast = val.get("fast")
    if not has_carried and not frozen:
        fast = default_fast(name, fast)
    elif fast is None:
        fast = False
    elif fast is True:
        fast = _seed_patterns_mod(what).FAST_TILE_BYTES
    return dict(val, fast=fast)


def _slow_fill(rx: _Resolution, name: str, val: dict, n: int, elem: str, what: str,
               has_carried: bool, drawn_by: str, params: Optional[dict]) -> bool:
    """Whether this fill is slow by construction and the plan refuses for it (plan_slow): its sentences
    then wait in ``rx.slow``. Once a buffer refuses, the callers bind each row (this one and every later
    one) after its key checks and its own slow check, and nothing more: no bytes are drawn, no digest is
    streamed, and the checks a draw makes wait until the slow buffers are fixed or allowed. A ``[task]``
    plan, or one with ``allow_slow = true``, gets the sentences as a note instead, and its other checks
    still run. A fill that carries a digest keeps the bytes it was earned on, so the guard leaves it
    alone. ``drawn_by`` is "worker" for a recipe and "kernelscope" for bytes KernelScope (the serve or
    the command line) builds and ships as data (a fill outside the recipes, or a pack group's member);
    ``params`` are a quantized fill's layout keys."""
    if has_carried or not rx.slow_check:
        return False
    found = plan_slow.check_fill(what, name, elem, n, rx.eb.get(elem, 0), val.get("fast"),
                                 task=rx.frozen_fills, drawn_by=drawn_by,
                                 params=params)
    if found is None:
        return False
    if rx.frozen_fills or rx.allow_slow:
        rx.notes.append(found.sentences)
        return False
    rx.slow.append(found.sentences)
    return True


def _fill_count_dict(rx: _Resolution, val: dict, what: str, elem: str, generated: bool):
    d = {k: v for k, v in val.items() if k not in ("digest", "sha256")}
    raw_n = d.get("n", d.get("count"))
    if isinstance(raw_n, str):
        raw_n = _count_of(raw_n, what, rx.dims_res)
    if raw_n is not None:
        d["n"] = raw_n
    d.pop("count", None)
    n, shape = _fill_count(d, what)
    d["n"] = _capped(rx, n, what, elem, generated)
    return d, shape


def _refuse_foreign_fill_keys(val: dict, name: str, rp, what: str) -> None:
    stray = _quant_fill_params(val)
    if name in ("perm", "randint", "randn"):
        stray = {k: v for k, v in stray.items() if k not in _own_fill_keys(name)}
    if rp not in _QUANT_FILLS and stray:
        raise PlanError("contract", f"{what}: " + _stray_fill_keys_text(stray, name))
    if name != "perm" and "pool" in val:
        raise PlanError("contract", f"{what}: 'pool' only means something on a 'perm' fill; {FILLS_HELP}")
    if name != "randn" and "mean" in val:
        raise PlanError("contract", f"{what}: 'mean' only means something on a 'randn' fill; {FILLS_HELP}")
    if name != "offsets" and "total" in val:
        raise PlanError("contract", f"{what}: 'total' only means "
                        f"something on an 'offsets' fill; {FILLS_HELP}")
    if name == "offsets" and "seed" in val:
        raise PlanError("contract", f"{what}: fill 'offsets' is deterministic (balanced offsets of 'total'): "
                                    f"a 'seed' has no meaning")


def _bind_worker_recipe(rx: _Resolution, pi: int, val: dict, n: int,
                        what: str, carried: Optional[str] = None) -> None:
    elem = rx.params[pi]["elem"]
    name = str(val["fill"])
    sp = _seed_patterns_mod(what)
    init = "constant" if name == "ones" else name
    if elem not in sp.ELEM_ONLY.get(init, (elem,)):
        raise PlanError("contract", f"{what}: fill {name!r} fills only {'/'.join(sp.ELEM_ONLY[init])} "
                                    f"buffers, not {elem}")
    seed = val.get("seed", 1)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise PlanError("contract", f"{what}: 'seed' must be an int")
    try:
        salt = fill_salt(init, val, pi)
    except ValueError as e:
        raise PlanError("contract", f"{what}: {e}") from e
    own = _own_fill_keys(name) if name in ("perm", "randint", "offsets") else ()
    fp = {k: val[k] for k in own if val.get(k) is not None}
    if name == "perm":
        fp = {k: int(v) for k, v in fp.items()}
    try:
        rec = {"pattern": WORKER_RECIPE, "init": init}
        if name == "perm":
            sp.check_perm(elem, n, fp, what)
        if name == "randint":
            sp.check_randint(elem, n, fp, what)
        if name == "offsets":
            sp.check_offsets(elem, n, fp, what)
            rec["fill_params"] = fp
        elif name == "ones":
            rec["value"] = 1
        else:
            rec["seed"] = int(seed)
            if "salt" in val:
                rec["salt"] = salt
            if fp:
                rec["fill_params"] = fp
        if init == "rand" and val.get("fast") not in (None, False):
            sp.check_fast(init, val["fast"], what)
            rec["fast"] = val["fast"]
        if _slow_fill(rx, name, val, n, elem, what, carried is not None,
                      "kernelscope" if rx.res[pi].get("pack") is not None else "worker", None) or rx.slow:
            # this buffer or an earlier one refuses the plan, so no digest is streamed; bound, so no
            # positional binding takes it again
            rx.res[pi].update(fill=rec, count=n)
            return
        if rx.digests or carried is not None:
            h = _dg.hasher(_carried_alg(carried, what) if carried else pe.fill_digest_alg())
            for chunk in sp.iter_pattern_bytes(init, elem, n, seed=int(seed), salt=salt,
                                               value=rec.get("value", 0), params=fp or None,
                                               fast=rec.get("fast"), label=what):
                h.update(chunk)
                pe._past(None, what)        # a ktime check's evaluation deadline (plan_eval.evaluation_deadline)
            got = h.digest()
            if carried is not None:
                _check_carried(carried, got, what)
            if rx.digests:
                rec["digest"] = got
    except ValueError as e:
        raise PlanError("contract", f"{e}; {FILLS_HELP}")
    rx.res[pi].update(fill=rec, count=n)


def _bind_tensor_map(rx: _Resolution, pi: int, val, what: str) -> None:
    from rsi_core import tensormap as _tm

    def dims_int(v):
        from .abi import DimError, eval_dim
        try:
            return int(eval_dim(v, rx.dims_res))
        except DimError as e:
            raise ValueError(str(e))
    try:
        rx.res[pi]["tensor_map"] = _tm.normalize(val, what, dims_int)
    except _tm.TensorMapError as e:
        raise PlanError("contract", str(e))


def _bind_scalar(rx: _Resolution, pi: int, val, what: str) -> None:
    if isinstance(val, dict) and val in ({"gpu_id": True}, {"num_gpu": True}):
        key = next(iter(val))
        if rx.params[pi].get("elem") not in ("i32", "u32", "i64", "u64"):
            raise PlanError("contract", f"{what}: {key} requires a 32-bit or 64-bit integer scalar")
        rx.res[pi].update(value=0, **{key: True})
        return
    if isinstance(val, str):
        from .abi import DimError, eval_dim
        try:
            val = int(eval_dim(val, rx.dims_res))
        except DimError as e:
            raise PlanError("contract", f"{what}: {val!r}: {e} (a scalar "
                            "takes a number or a dims expression)")
    if isinstance(val, (bool, np.integer)):
        val = int(val)
    if isinstance(val, np.floating):
        val = float(val)
    if not isinstance(val, (int, float)) or not math.isfinite(val):
        raise PlanError("contract", f"{what}: a scalar parameter needs "
                        f"a finite number (got {type(val).__name__})")
    rx.res[pi]["value"] = val


def _bind_expected(rx: _Resolution) -> None:
    exp = rx.state.get("expected")
    if exp is None and rx.run_fn is not None:
        ins = _Inputs([_reference_input(rx, pi) for pi in rx.ref_in],
                      [rx.params[pi]["name"] for pi in rx.ref_in])
        try:
            exp = rx.run_fn(ins)
        except Exception as e:
            raise PlanError("run", f"{type(e).__name__}: {e}")
        if isinstance(exp, dict) and set(exp) == {"expected"}:
            exp = exp["expected"]
        rx.notes.append("expected computed by run(inputs) on the host")
    if exp is None:
        return
    if isinstance(exp, dict):
        items = list(exp.items())
    else:
        if not isinstance(exp, (list, tuple)):
            exp = [exp]
        if len(exp) > len(rx.ref_out_sig):
            raise PlanError("contract", f"'expected' has {len(exp)} tensors but the kernel has "
                                        f"{len(rx.ref_out_sig)} output buffers")
        items = [(rx.params[rx.ref_out_sig[k]]["name"], v) for k, v in enumerate(exp)]
    for nm, val in items:
        _bind_expected_one(rx, nm, val)


def _reference_reads(rx: _Resolution, pi: int) -> bool:
    """Will the plan's run() reference read buffer ``pi`` as a host array? It runs only without a
    stated 'expected', and reads the inputs (:func:`_bind_expected`)."""
    return rx.run_fn is not None and rx.state.get("expected") is None and pi in rx.ref_in


def _reference_input(rx: _Resolution, pi: int):
    r = rx.res[pi]
    name = rx.params[pi]["name"]
    arr = r["array"]
    if arr is None and (r.get("fill") or {}).get("pattern") == "h5":
        p = dict(rx.params[pi])
        if r.get("count"):
            p["count"] = int(r["count"])
        arr = _load_h5_input(rx.job, r["fill"], p)
        rx.notes.append(f"run(inputs): {name!r} read from {r['fill']['path']}:{r['fill']['dataset']} "
                        f"({arr.size} values)")
    measured = (r.get("fill") or {}).get("pattern")
    if arr is None and measured in (*SM_MAP_FILLS, *PAGE_SIDE_FILLS):
        raise PlanError("run", f"run(inputs) cannot see {name!r}: a {measured!r} buffer is measured on the "
                               f"GPU at run time, so no host bytes exist for a CPU reference — state "
                               f"'expected' instead of run(), or drop the reference")
    if arr is None:
        raise PlanError("run", f"run(inputs) needs every input buffer materialized in the plan; {name!r} is "
                               f"not (name it in 'args')")
    if (sh := r.get("shape")) and int(arr.size) == _prod(sh):
        arr = arr.reshape(sh)
    return _maybe_torch(arr, rx.params[pi].get("elem"))


def _bind_expected_one(rx: _Resolution, nm, val) -> None:
    what = f"expected[{nm!r}]"
    if nm not in rx.by_name or rx.params[rx.by_name[nm]]["kind"] != "buffer":
        raise PlanError("contract", f"{what}: not a buffer parameter")
    pi = rx.by_name[nm]
    if rx.roles[pi] != "output":
        raise PlanError("contract",
                        f"{what}: {nm!r} is an input (const*) buffer; list 'outputs' to change its role")
    if isinstance(val, dict) and "h5" in val:
        h5p, ds = _h5_ref(rx, val, what)
        _check_h5_count(rx.job, h5p, ds, rx.res[pi].get("count"), what, rx.point)
        rx.expected_ref[pi] = {"path": h5p, "dataset": ds, **_set_row(rx, val, pi, what)}
        return
    if isinstance(val, dict):
        raise PlanError("contract", f"{what}: a dict here must be an h5 binding {{'h5': path, 'dataset': "
                                    f"name}}; give values as an array/list")
    src_arr = _to_numpy(val, what)
    arr = rx.expected_arr[pi] = src_arr.reshape(-1)
    rx.expected_shape[pi] = _nd(list(src_arr.shape))
    r = rx.res[pi]
    if r["count"] is None:
        r["count"] = int(arr.size)
        rx.notes.append(f"{nm}: count {arr.size} taken from expected")
    elif r["count"] != arr.size:
        raise PlanError("contract",
                        f"{what} has {arr.size} elements but the buffer holds {r['count']} — make them equal")


def _set_row(rx: _Resolution, val: dict, pi: int, what: str) -> dict:
    """An h5 reference's ``set_row``: the buffer is rows of that many elements, each judged as an
    unordered multiset (a top-k's indices or values, launch/layers.py) -> ``{"set_row": K}``, or {}
    without one. A count the plan already knows must be a whole number of rows."""
    if val.get("set_row") is None:
        return {}
    k = _count_of(val["set_row"], f"{what}.set_row", rx.dims_res)
    n = rx.res[pi].get("count")
    if n and int(n) % k:
        raise PlanError("contract", f"{what}.set_row = {k}: the buffer holds {n} elements, not a whole "
                                    f"number of rows of {k}")
    return {"set_row": k}


def _size_page_side_tables(rx: _Resolution) -> None:
    from .page_side import table_len
    for pi, r in rx.res.items():
        f = r.get("fill") or {}
        if f.get("pattern") != "page_side":
            continue
        what = f"args[{rx.params[pi]['name']!r}]"
        tpi = rx.by_name[f["buffer"]]
        tf = rx.res[tpi].get("fill") or {}
        if tf.get("pattern") in PAGE_SIDE_FILLS:
            raise PlanError("contract", f"{what}: page_side of {f['buffer']!r}, which is itself a "
                                        f"{tf['pattern']!r} table")
        if rx.res[tpi].get("pack"):
            raise PlanError("contract",
                            f"{what}: page_side of {f['buffer']!r}, a pack-group member — a group ships as "
                            f"ONE buffer, so the member has no allocation of its own to measure; unpack it")
        if r.get("pack"):
            raise PlanError("contract", f"{what}: a page_side table cannot be packed")
        stated = rx.ps_stated.get(pi)
        tcount = rx.res[tpi].get("count")
        if tcount is None:
            if stated is not None:
                raise PlanError("contract", f"{what}: 'n' cannot be checked while {f['buffer']!r} has no "
                                            f"stated count — state {f['buffer']!r}'s n, or drop 'n' (the run "
                                            f"derives the length from its final size)")
            continue
        nb = int(tcount) * rx.eb.get(rx.params[tpi]["elem"], 8)
        need = table_len(nb)
        if stated is not None and stated != need:
            raise PlanError("contract",
                            f"{what}: the page_side of {f['buffer']!r} ({nb} bytes) is u8 n = {need} — the "
                            f"most 2 MiB pages it can touch at any alignment; drop 'n', or state {need}")
        r["count"] = need


def _check_pack_layout(rx: _Resolution) -> None:
    if not rx.packs:
        return
    members_of = {}
    for pi, r in rx.res.items():
        pk = r.get("pack")
        if not pk:
            continue
        nm = rx.params[pi]["name"]
        what = f"args[{nm!r}]"
        g, off = pk["group"], pk["offset"]
        eb = rx.eb.get(rx.params[pi]["elem"], 8)
        cnt = r.get("count")
        if not cnt:
            raise PlanError("contract", f"{what}: a packed member needs an explicit count ('n')")
        if off % eb:
            raise PlanError("contract", f"{what}: offset {off} is not a multiple of the element size {eb} "
                                        f"({rx.params[pi]['elem']})")
        end = off + int(cnt) * eb
        if end > rx.packs[g]["bytes"]:
            raise PlanError("contract", f"{what}: offset {off} + {cnt} x {eb} bytes = {end} runs past pack "
                                        f"group {g!r} ({rx.packs[g]['bytes']} bytes)")
        if pi in rx.expected_arr or pi in rx.expected_ref:
            rx.notes.append(f"expected[{nm!r}]: {nm!r} is packed (group {g!r}) — judged on the host over the "
                            f"member's readback slice")
        members_of.setdefault(g, []).append((off, end, pi))
    for g, rows in members_of.items():
        rows.sort()
        for (o1, e1, p1), (o2, e2, p2) in zip(rows, rows[1:]):
            if o2 < e1:
                raise PlanError("contract", f"packs[{g!r}]: members {rx.params[p1]['name']!r} (bytes "
                                            f"{o1}..{e1}) and {rx.params[p2]['name']!r} (bytes {o2}..{e2}) "
                                            f"overlap — pack members must not share bytes")
    for g in rx.packs:
        if g not in members_of:
            rx.notes.append(f"pack group {g!r} has no members")


def _check_buffer_reach(rx: _Resolution) -> None:
    from rsi_core import tensormap as _tm
    reached, n_maps = set(), 0
    for pi, p in enumerate(rx.params):
        if p["kind"] != "tensor_map":
            continue
        n_maps += 1
        what, tm = f"args[{p['name']!r}]", rx.res[pi].get("tensor_map")
        if tm is None:
            raise PlanError("contract", f"{what}: a CUtensorMap parameter needs a binding {{ tensor_map = "
                                        f"<buffer>, dtype, global_dim, box_dim, ... }} — there is no default "
                                        f"map (" + _TENSOR_MAP_HELP + ")")
        t = rx.by_name.get(tm["buffer"])
        if t is None or rx.params[t]["kind"] != "buffer":
            raise PlanError("contract",
                            f"{what}: tensor_map names {tm['buffer']!r}, which is neither a [buffers] entry "
                            f"nor a pointer parameter (buffers: {[rx.params[i]['name'] for i in rx.bufs]})")
        pk = rx.res[t].get("pack")
        cnt = rx.res[t].get("count") or rx.params[t].get("count")
        nbytes = int(cnt) * rx.eb.get(rx.params[t]["elem"], 8) if cnt else None
        try:
            _tm.check(tm, nbytes, what, base_offset=int(pk["offset"]) if pk else 0)
        except _tm.TensorMapError as e:
            raise PlanError("contract", str(e))
        reached.add(t)
    if rx.pb_decl is not None:
        rx.pb_row, rx.pb_rec, pb_bound = resolve_param_bytes(
            rx.pb_decl, rx.job, rx.params, rx.res, rx.by_name, rx.eb)
        reached |= pb_bound
    for pi in rx.hidden_bind:
        nm = rx.params[pi]["name"]
        if not rx.res[pi].get("count"):
            raise PlanError("contract", f"buffers[{nm!r}]: state its size ('n' or 'shape') — a [buffers] "
                                        f"entry has no signature default")
        if pi not in reached:
            raise PlanError("contract",
                            f"buffers[{nm!r}]: no tensor map reads it — bind one with tensor_map = {nm!r}"
                            + (", or re-point a [param_bytes] patch at it" if rx.pb_decl is not None else "")
                            + ", or drop the entry")
    if n_maps and rx.nsig > _tm.MAX_KERNEL_PARAMS:
        raise PlanError("contract", f"the kernel has {rx.nsig} parameters; a launch with a tensor map takes "
                                    f"the kernelParams path, which holds at most {_tm.MAX_KERNEL_PARAMS} "
                                    f"(WORKER_MAX_KERNEL_PARAMS)")


class _Inputs(list):
    def __init__(self, items, names):
        super().__init__(items)
        self._names = list(names)

    def __getitem__(self, k):
        if isinstance(k, str):
            if k not in self._names:
                raise KeyError(f"no input buffer named {k!r} (inputs: {self._names})")
            return super().__getitem__(self._names.index(k))
        return super().__getitem__(k)

    @property
    def names(self):
        return list(self._names)


def _maybe_torch(arr: np.ndarray, elem=None):
    try:
        # the evaluator's own torch, never one beside the plan
        torch = pe._own_import("torch")
    except ModuleNotFoundError:
        return arr                  # no torch: run() gets the numpy array
    except ImportError as e:
        if sys.modules.get("torch") is None:
            return arr              # a torch that fails to load leaves none behind: numpy, as before
        # a torch the plan imported from beside it, refused in _own_import's words as _load_h5_input
        # refuses such an h5py
        raise PlanError("run", f"run(inputs): {e}")
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if elem == "bf16" and t.dtype == torch.float32:
        t = t.to(torch.bfloat16)
    return t
