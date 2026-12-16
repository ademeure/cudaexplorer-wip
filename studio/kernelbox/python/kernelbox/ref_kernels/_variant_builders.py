"""Composable declarative semantic-variant and broadcast-kernel builders."""
from __future__ import annotations

import functools
import itertools

from .registry_dsl import OutputSpec


def _tf(value):
    """Format a boolean flag as ``'true'`` or ``'false'``."""
    return "true" if value else "false"


def _merge_specialization(base, extra):
    """Preserve both small runtime flags and layout/indexing strategy labels."""
    if (base is None or type(base) is str) and (extra is None or type(extra) is str):
        return _merged_specialization(base, extra)
    return _merged_specialization.__wrapped__(base, extra)


@functools.lru_cache(maxsize=128)
def _merged_specialization(base, extra):
    parts = []
    for value in (base, extra):
        for part in str(value or "runtime_flags").split("+"):
            if part and part not in parts:
                parts.append(part)
    return "+".join(parts) if parts else "runtime_flags"


def _as_dict(value):
    """Return a plain dict as-is or copy a mapping/pair-sequence into a dict."""
    return value if type(value) is dict else dict(value or {})


def _merge_semantic_variant(base, extra):
    """Merge a base semantic variant and an extra semantic variant into one."""
    base_tag = str(base.get("tag") or "variant")
    extra_tag = str(extra.get("tag") or "case")

    def _pick(key):
        val = extra.get(key)
        return base.get(key) if val is None else val

    return {
        **base,
        "tag": f"{base_tag}_{extra_tag}",
        "context": {**_as_dict(base.get("context")), **_as_dict(extra.get("context"))},
        "argument_variants": {**_as_dict(base.get("argument_variants")), **_as_dict(extra.get("argument_variants"))},
        "inputs_fn": _pick("inputs_fn"),
        "expected_fn": _pick("expected_fn"),
        "tensor_names": _pick("tensor_names"),
        "aten_overload": _pick("aten_overload"),
        "specialization": _merge_specialization(base.get("specialization"), extra.get("specialization")),
    }


def _variant_product(*groups):
    """Cartesian product of semantic-variant groups (2-arg compatible and variadic)."""
    if not groups:
        return ()
    acc = tuple(groups[0])
    for extra in groups[1:]:
        acc = tuple(_merge_semantic_variant(b, e) for b in acc for e in extra)
    return acc


def _vspec(keys, arg_states, rows, *, spec="runtime_flags", overload=None,
           expected=None, inputs=None, tensor_names=None):
    """Build a tuple of semantic-variant dicts from tabular row tuples."""
    key_tuple = None if callable(keys) else ((keys,) if isinstance(keys, str) else tuple(keys))
    out = []
    for tag, *vals in rows:
        ctx = dict(keys(*vals)) if key_tuple is None else {k: v for k, v in zip(key_tuple, vals) if k is not None}
        av = dict(arg_states(*vals)) if callable(arg_states) else {
            k: (v(*vals) if callable(v) else v) for k, v in arg_states.items()}
        item = {"tag": tag, "argument_variants": av, "specialization": spec(*vals) if callable(spec) else spec}
        if ctx:
            item["context"] = ctx
        if (ov := overload(*vals) if callable(overload) else overload) is not None:
            item["aten_overload"] = ov
        if inputs is not None and (inp := inputs(*vals)) is not None:
            item["inputs_fn"] = inp
        if tensor_names is not None and (tn := tensor_names(*vals) if callable(tensor_names) else tensor_names) is not None:
            item["tensor_names"] = tn
        if expected is not None:
            item["expected_fn"] = expected(*vals)
        out.append(item)
    return tuple(out)


def _tag_variants(base, *, prefix="", suffix="", context=None, arg_variants=None,
                  overload=None, expected_fn=None, inputs_fn=None, tensor_names=None, spec=None):
    """Clone base variants with uniform tag, context, arg-state, or callback overrides."""
    out = []
    for item in base:
        updated = {**item}
        if prefix or suffix:
            updated["tag"] = f"{prefix}{item['tag']}{suffix}"
        if (ctx_add := context(item) if callable(context) else context):
            updated["context"] = {**dict(item.get("context") or {}), **ctx_add}
        if (av_add := arg_variants(item) if callable(arg_variants) else arg_variants):
            updated["argument_variants"] = {**dict(item.get("argument_variants") or {}), **av_add}
        if (ov := overload(item) if callable(overload) else overload) is not None:
            updated["aten_overload"] = ov
        for key, val in (("expected_fn", expected_fn), ("inputs_fn", inputs_fn), ("tensor_names", tensor_names)):
            if val is not None:
                updated[key] = val
        if spec is not None:
            updated["specialization"] = spec(item) if callable(spec) else spec
        out.append(updated)
    return tuple(out)


def _overload_variants(base_fn, specs, *, spec="runtime_flags"):
    """Build overload-keyed variants calling ``base_fn(overload, *fn_args)``."""
    out = []
    for tag, overload, context, arg_variants, *fn_args in specs:
        item = {"tag": tag, "argument_variants": dict(arg_variants),
                "expected_fn": base_fn(overload, *fn_args), "specialization": spec}
        if context:
            item["context"] = dict(context)
        if overload is not None:
            item["aten_overload"] = overload
        out.append(item)
    return tuple(out)


def _axis_variants(context_axis, expected_fn=None, *, context_bool=None, bool_arg="keepdim",
                   inputs_by_axis=None, extra_context=None, extra_args=None,
                   spec="runtime_flags", keep_context=True, axes=(0, 1, -1)):
    """Build (0, 1, -1) axis variants, optionally crossed with a boolean flag."""
    bool_values = (None,) if context_bool is None else (False, True)
    out = []
    for axis in axes:
        label = "neg1" if int(axis) < 0 else str(int(axis))
        axis_state = "negative_axis_aliases" if int(axis) < 0 else "all_valid_axes"
        axis_ctx = 1 if int(axis) < 0 else int(axis)
        inp = inputs_by_axis(axis) if callable(inputs_by_axis) else (
            inputs_by_axis.get(axis) if inputs_by_axis else None)
        for flag in bool_values:
            tag = f"dim_{label}" if flag is None else f"dim_{label}_{bool_arg}_{_tf(flag)}"
            av = {"dim": axis_state, **({bool_arg: _tf(flag)} if flag is not None else {}),
                  **(extra_args(axis, flag) if callable(extra_args) else (extra_args or {}))}
            item = {"tag": tag, "argument_variants": av, "specialization": spec}
            if keep_context:
                item["context"] = {
                    context_axis: axis_ctx,
                    **({context_bool: int(flag)} if flag is not None else {}),
                    **(extra_context(axis, flag) if callable(extra_context) else (extra_context or {})),
                }
            if inp is not None:
                item["inputs_fn"] = inp
            if expected_fn is not None:
                item["expected_fn"] = expected_fn(axis) if flag is None else expected_fn(axis, flag)
            out.append(item)
    return tuple(out)


def _mask_tag(mask):
    """Format a boolean output mask tuple as ``mask_010``."""
    return "mask_" + "".join("1" if item else "0" for item in mask)


def _optional_tensor_variants(
    op_key, base_names, opt_specs, call_fn, *, extra_flags=(), masks=None,
    tail_names=(), ops=None, flag_combos=None, tag_fn=None, inputs_hook=None,
    overload=None, spec="runtime_flags", filter_fn=None, extra_first=False,
):
    """Build semantic variants for ops with optional tensors, extra flags, and output masks."""
    n_base = len(base_names)
    opt_slices, pos = [], n_base
    for t_names, ctx_key, arg_names in opt_specs:
        tn = (t_names,) if isinstance(t_names, str) else tuple(t_names)
        an = () if arg_names is None else ((arg_names,) if isinstance(arg_names, str) else tuple(arg_names))
        opt_slices.append((slice(pos, pos + len(tn)), tn, ctx_key, an))
        pos += len(tn)
    combos = tuple(flag_combos) if flag_combos is not None else tuple(
        itertools.product((False, True), repeat=len(opt_specs)))
    extra_rows = tuple(extra_flags) if extra_flags else (None,)
    mask_ctx_keys, mask_source = masks if masks is not None else ((), None)

    def _make_inputs(flags, extra):
        def _inputs(d, seed):
            raw = list(ops[op_key]["inputs"](d, seed))
            if inputs_hook is not None:
                raw = list(inputs_hook(raw, flags, extra, d, seed))
            selected = raw[:n_base]
            for present, (sl, _, _, _) in zip(flags, opt_slices):
                if present:
                    selected.extend(raw[sl])
            return selected + raw[pos:] if tail_names else selected
        return _inputs

    def _make_expected(flags, fn_args, mask):
        return (lambda t, d: call_fn(t, d, *flags, *fn_args)) if mask is None else (
            lambda t, d: call_fn(t, d, *flags, *fn_args, mask=mask))

    flag_meta = {}
    for flags in combos:
        tnames = [*base_names, *(n for p, (_, tn, _, _) in zip(flags, opt_slices) if p for n in tn), *tail_names]
        ctx_base = {ck: int(p) for p, (_, _, ck, _) in zip(flags, opt_slices) if ck is not None}
        av_base = {an: ("present" if p else "absent") for p, (_, _, _, ans) in zip(flags, opt_slices) for an in ans}
        masks_for = (None,) if mask_source is None else (mask_source(flags) if callable(mask_source) else mask_source)
        flag_meta[flags] = (tuple(tnames), ctx_base, av_base, masks_for)

    pairs = ((f, e) for e in extra_rows for f in combos) if extra_first else ((f, e) for f in combos for e in extra_rows)
    out = []
    for flags, extra in pairs:
        if filter_fn is not None and not filter_fn(flags, extra):
            continue
        tnames_tuple, ctx_base, av_base, mask_list = flag_meta[flags]
        extra_tag, extra_ctx, extra_av, *fn_args = extra if extra is not None else ("", {}, {})
        inputs_fn = _make_inputs(flags, extra)
        for mask in mask_list:
            ctx, av = {**ctx_base, **extra_ctx}, {**av_base, **extra_av}
            if mask is not None:
                ctx.update({k: int(b) for k, b in zip(mask_ctx_keys, mask)})
                av["output_mask"] = _mask_tag(mask)
            if tag_fn is not None:
                tag = tag_fn(flags, extra, mask)
            else:
                parts = [(tn[0] if p else f"no_{tn[0]}") for p, (_, tn, _, _) in zip(flags, opt_slices)]
                if extra_tag:
                    parts.append(extra_tag)
                if mask is not None:
                    parts.append(_mask_tag(mask))
                tag = "_".join(parts)
            item = {
                "tag": tag, "context": ctx, "inputs_fn": inputs_fn, "tensor_names": tnames_tuple,
                "expected_fn": _make_expected(flags, fn_args, mask), "argument_variants": av,
                "specialization": spec(flags, extra) if callable(spec) else spec,
            }
            if (ov := overload(flags, extra) if callable(overload) else overload) is not None:
                item["aten_overload"] = ov
            out.append(item)
    return tuple(out)


def _broadcast_indices(mode_vars, index_vars):
    """Emit CUDA index calculation lines for 2D same/row/col/scalar broadcast modes."""
    lines = ["unsigned int row = i / cols, col = i - row * cols;"]
    lines.extend(
        f"unsigned int {idx} = {mode}==1u ? col : {mode}==2u ? row : {mode}==3u ? 0u : i;"
        for mode, idx in zip(mode_vars, index_vars))
    return "\n    ".join(lines)


def _bcast_kernel(c_params, mode_vars, body, *, idx_vars=None, prefix="", total_var=False):
    """Assemble an elementwise 2D broadcast CUDA kernel from signature lines and body."""
    idx_vars = idx_vars or tuple(f"{m[0]}i" for m in mode_vars)
    param_block = f"    {c_params}" if isinstance(c_params, str) else "\n".join(f"    {l}" for l in c_params)
    guard = "unsigned int total = rows * cols;\n    if (i >= total) return;" if total_var else "if (i >= rows * cols) return;"
    body_text = body if isinstance(body, str) else "\n".join(body)
    indented = "\n".join(f"    {line}" if line else "" for line in body_text.splitlines())
    return (
        f'{prefix}extern "C" __global__ void k(\n{param_block}\n) {{\n'
        f"    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n    {guard}\n"
        f"    {_broadcast_indices(mode_vars, idx_vars)}\n{indented}\n}}"
    )


def _bcast_op(tensors, paths, context_keys=("BCAST_A", "BCAST_B"), *, params=None,
              arg_names=("self", "other"), out_dtype="float32", extra_variants=None,
              variants=None, bcast_fn=None):
    """Build standard 2D broadcast op kwargs (dims, derived, params, outputs, variants)."""
    t_list = list(tensors)
    if variants is None:
        base_variants = bcast_fn(t_list, arg_names, context_keys)
        variants = base_variants if extra_variants is None else _variant_product(extra_variants, base_variants)
    return {
        "paths": paths, "dims": {"d0": 32, "d1": 64}, "derived": {"total": "d0*d1"},
        "params": {**(params or {}), **{k: 0 for k in context_keys}},
        "tensors": t_list, "outputs": [OutputSpec("out0", out_dtype, ("d0", "d1"))],
        "semantic_variants": variants,
    }
