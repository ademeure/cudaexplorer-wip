"""Generate a standalone training loop from captured aten graphs: the script replays forward, backward
and optimizer from the aten files and saved state alone, no model or optimizer code."""

from __future__ import annotations

import inspect
import json
import logging
import re
import types
from collections.abc import Hashable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torch_graph._utils import _read_safe_aten_file, safe_docstring

logger = logging.getLogger("torch_graph")


def _resolve_attr(obj, path: str):
    for part in path.split('.'):
        obj = getattr(obj, part)
    return obj


def _read_meta(path: Path) -> dict:
    meta_path = path.with_suffix('.meta')
    if not meta_path.exists():
        return {}
    with open(meta_path) as f:
        return json.load(f)


def _symbol_dim_sources(
    user_input_info: list[dict],
    user_positions: list[int],
) -> dict[str, tuple[int, int]]:
    """Symbolic dim name -> (user_fw_pos, dim) from the first tensor annotation exposing it, so a
    shared symbol resolves consistently."""
    sources: dict[str, tuple[int, int]] = {}
    for ui in user_input_info:
        ann = ui.get("annotation")
        if not ann or ui["position"] not in user_positions:
            continue
        m = re.search(r"\[([^\]]*)\]", ann)
        if not m:
            continue
        dims = [d.strip() for d in m.group(1).split(",")]
        for dim_idx, dim in enumerate(dims):
            if re.fullmatch(r"s\d+", dim) and dim not in sources:
                sources[dim] = (ui["position"], dim_idx)
    return sources


def _resolve_symint_values(
    symint_positions: list[int],
    symbol_sources: dict[str, tuple[int, int]],
    user_input_info: list[dict],
    sample_inputs,
) -> dict[int, int]:
    """Each SymInt placeholder -> its concrete value by symbol name (not shape[0], wrong for
    [batch, seq]). sample_inputs is in call order and user_input_info in primal order, so read
    via call_index. An unresolvable symbol raises: a wrong dim would be baked in silently."""
    symint_values: dict[int, int] = {}
    if not symint_positions:
        return symint_values

    # primal position -> dense index into sample_inputs (call_index would read past the end after an
    # omitted non-tensor default).
    pos_to_sample_idx = {
        ui["position"]: ui.get("dense_index", ui.get("call_index", i))
        for i, ui in enumerate(user_input_info)
    }
    ordered_symbols = list(symbol_sources.keys())
    sorted_symints = sorted(symint_positions)

    for k, si_pos in enumerate(sorted_symints):
        resolved = None
        symbol = ordered_symbols[k] if k < len(ordered_symbols) else None
        if symbol is not None:
            user_pos, dim_idx = symbol_sources[symbol]
            s_idx = pos_to_sample_idx.get(user_pos)
            if (
                s_idx is not None
                and sample_inputs is not None
                and s_idx < len(sample_inputs)
            ):
                t = sample_inputs[s_idx]
                if isinstance(t, torch.Tensor) and t.dim() > dim_idx:
                    resolved = int(t.shape[dim_idx])
        if resolved is None:
            raise RuntimeError(
                "standalone: cannot resolve SymInt placeholder at position "
                f"{si_pos} (symbol {symbol!r}) to a concrete size. The generated "
                "standalone script would otherwise bake in a wrong dimension. "
                "This happens when the placeholder's symbol is not present in "
                "any user-input tensor annotation, when no sample_inputs were "
                "provided, or when the symbol maps to a kwargs-only / non-tensor "
                "input. Pass sample_inputs covering every symbolic dim (in "
                "original call order), or recapture with concrete shapes."
            )
        symint_values[si_pos] = resolved
    return symint_values


def _load_aten_module(path: Path):
    source = _read_safe_aten_file(path)

    # Pre-define SymInt names (s0, s48, ...) used by module-level weight
    # declarations; the standalone script supplies its own tensors.
    symint_names = set(re.findall(r'\b(s\d+)\b', source))

    mod = types.ModuleType("aten_mod")
    mod.__file__ = str(path)
    mod.__package__ = ""
    mod.__builtins__ = __builtins__

    for name in symint_names:
        setattr(mod, name, 1)

    code = compile(source, str(path), "exec", dont_inherit=True)
    exec(code, mod.__dict__)
    return mod


def _find_model_aten(cache_dir: Path) -> Path | None:
    for py_file in sorted(cache_dir.glob("*_aten.py")):
        meta = _read_meta(py_file)
        if "model" in meta and "primal_names" in meta:
            return py_file
    for py_file in sorted(cache_dir.glob("*_aten.py")):
        meta = _read_meta(py_file)
        if "model" in meta:
            return py_file
    return None


def _find_optimizer_aten(cache_dir: Path) -> Path | None:
    for py_file in sorted(cache_dir.glob("*_aten.py")):
        meta = _read_meta(py_file)
        if "optimizer_class" in meta and "slot_info" in meta:
            return py_file
    return None


def _get_inner_replay_plan(optimizer):
    import sys

    ai = sys.modules.get("torch_graph.auto_install")
    if ai is None:
        return None
    entry = ai._optimizer_captured.get(id(optimizer), {})
    if entry.get("uses_inner_compiled"):
        return entry.get("inner_replay")
    return None


def _call_order_positions(variant) -> list[int]:
    """A variant's call order as positional indices. A kwarg ref cannot be represented (inner-fn
    replay is positional-only), so it raises rather than mis-wire the script."""
    positions: list[int] = []
    for ref in variant.get_call_order():
        if isinstance(ref, int):
            positions.append(ref)
            continue
        if isinstance(ref, (tuple, list)) and len(ref) == 2:
            kind, key = ref
            if kind == "arg":
                positions.append(int(key))
                continue
            if kind == "kwarg":
                raise RuntimeError(
                    f"Standalone inner-fn serialization: variant "
                    f"{variant.cache_path} binds tensor kwarg {key!r}, but "
                    "the inner-fn replay plan is positional-only. Cannot "
                    "generate a standalone training script for this "
                    "optimizer call."
                )
        raise RuntimeError(
            f"Standalone inner-fn serialization: unrecognized call ref "
            f"{ref!r} in variant {variant.cache_path}"
        )
    return positions


def _serialize_inner_fn_calls(
    plan,
    opt_to_primal: dict[tuple[int, int], int],
    optimizer: torch.optim.Optimizer,
    group_params: list[list[int]],
) -> tuple[list[dict], dict[int, torch.Tensor], list[int], float]:
    state_tensors: dict[int, torch.Tensor] = {}
    state_idx = 0
    state_map: dict[tuple, int] = {}
    attr_map: dict[str, int] = {}
    step_state_indices: list[int] = []

    serialized_calls = []

    for call in plan.calls:
        proxy = call["proxy"]
        arg_roles = call["arg_roles"]

        # Rebuild the call args from roles to make the dispatch key. Lazy: importing auto_install patches
        # torch.compile.
        from torch_graph._ai_replay import _resolve_arg_role
        call_args = [
            _resolve_arg_role(role, optimizer,
                              missing_grad="zeros", unknown="none")
            for role in arg_roles
        ]

        key = proxy._dispatch_key(tuple(call_args), {})
        variant = proxy._variants.get(key)

        if variant is None:
            for v in proxy._variants.values():
                if v is not None and v.cache_path is not None:
                    variant = v
                    break

        if variant is None:
            logger.warning(
                f"Inner fn proxy {proxy._fn_name()} has no cached variant, skipping"
            )
            continue

        serialized_roles = []
        for role in arg_roles:
            r = role["role"]
            if r == "param":
                gi, gpi = role["group_index"], role["group_param_index"]
                fw_pos = opt_to_primal.get((gi, gpi), -1)
                serialized_roles.append({"role": "param", "fw_pos": fw_pos})

            elif r == "grad":
                gi, gpi = role["group_index"], role["group_param_index"]
                fw_pos = opt_to_primal.get((gi, gpi), -1)
                serialized_roles.append({"role": "grad", "fw_pos": fw_pos})

            elif r == "state":
                gi = role["group_index"]
                gpi = role["group_param_index"]
                sk = role["state_key"]
                key = (gi, gpi, sk)
                if key not in state_map:
                    param = optimizer.param_groups[gi]["params"][gpi]
                    val = optimizer.state[param].get(sk)
                    if isinstance(val, torch.Tensor):
                        state_tensors[state_idx] = val.detach().clone()
                    elif val is not None:
                        state_tensors[state_idx] = torch.tensor(
                            float(val), device=param.device
                        )
                    else:
                        state_tensors[state_idx] = torch.tensor(
                            0.0, device=param.device
                        )
                    state_map[key] = state_idx
                    if sk == "step":
                        step_state_indices.append(state_idx)
                    state_idx += 1
                sr = {"role": "state", "state_idx": state_map[key]}
                serialized_roles.append(sr)

            elif r == "optimizer_attr":
                attr_name = role["attr_name"]
                if attr_name not in attr_map:
                    val = getattr(optimizer, attr_name, None)
                    device = next(iter(
                        p.device for g in optimizer.param_groups
                        for p in g["params"]
                    ))
                    if isinstance(val, torch.Tensor):
                        state_tensors[state_idx] = val.detach().clone()
                    elif val is not None:
                        state_tensors[state_idx] = torch.tensor(
                            float(val), device=device
                        )
                    else:
                        state_tensors[state_idx] = torch.tensor(0.0, device=device)
                    attr_map[attr_name] = state_idx
                    state_idx += 1
                sr = {
                    "role": "optimizer_attr",
                    "state_idx": attr_map[attr_name],
                    "is_step_attr": attr_name in plan.step_attr_names,
                }
                if "captured_value" in role:
                    sr["captured_value"] = role["captured_value"]
                serialized_roles.append(sr)

            elif r == "stacked_params":
                gi = role["group_index"]
                serialized_roles.append({
                    "role": "stacked_params",
                    "group_index": gi,
                })

            elif r == "stacked_grads":
                gi = role["group_index"]
                serialized_roles.append({
                    "role": "stacked_grads",
                    "group_index": gi,
                })

            elif r == "constant":
                serialized_roles.append({
                    "role": "constant",
                    "value": role["value"],
                })

            else:
                serialized_roles.append({"role": "unknown"})

        fn_file = Path(variant.cache_path).name
        if variant.num_mutations > len(variant.mutated_arg_indices):
            # A mutated input bound via kwarg has no positional index; the
            # generated script zips mutation outputs against
            # mutated_arg_indices, so a shortfall writes to the wrong args.
            raise RuntimeError(
                f"Standalone inner-fn serialization: variant {fn_file} has "
                f"{variant.num_mutations} mutation output(s) but only "
                f"{len(variant.mutated_arg_indices)} positional mutated arg "
                "indices (kwarg-bound mutation?). Refusing to generate a "
                "mis-wired standalone script."
            )
        serialized_calls.append({
            "fn_file": fn_file,
            "num_mutations": variant.num_mutations,
            "mutated_arg_indices": list(variant.mutated_arg_indices),
            "call_order": _call_order_positions(variant),
            "symint_specs": [list(s) for s in variant.symint_specs],
            "arg_roles": serialized_roles,
            "copy_back_groups": list(call["copy_back_groups"]),
        })

    # Initial step: per-param state["step"], else an is_step_attr optimizer attr, else 1.0.
    initial_step = 1.0
    if step_state_indices:
        initial_step = float(state_tensors[step_state_indices[0]].item())
    else:
        for group in optimizer.param_groups:
            for param in group["params"]:
                st = optimizer.state.get(param, {})
                if "step" in st:
                    val = st["step"]
                    initial_step = float(
                        val.item() if isinstance(val, torch.Tensor) else val
                    )
                    break
            else:
                continue
            break

    return serialized_calls, state_tensors, step_state_indices, initial_step


def save_standalone_training(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cache_dir: str | Path,
    *,
    model_aten_path: str | Path | None = None,
    opt_aten_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    num_steps: int = 5,
    sample_inputs: tuple[torch.Tensor, ...] | None = None,
) -> Path:
    """Generate a standalone training script from the captured fw/bw/opt aten graphs; returns its
    path."""
    cache_dir = Path(cache_dir)
    output_dir = Path(output_dir or cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_aten_path is None:
        model_aten_path = _find_model_aten(cache_dir)
        if model_aten_path is None:
            raise FileNotFoundError(
                f"No model aten .py found in {cache_dir}. "
                "Run a training step with auto_install first."
            )
    model_aten_path = Path(model_aten_path)

    model_meta = _read_meta(model_aten_path)
    primal_names = model_meta.get("primal_names", [])
    num_mutations = model_meta.get("num_mutations", 0)
    num_real_outputs = model_meta.get("num_real_outputs", 1)
    mutated_buffers = model_meta.get("mutated_buffers", [])
    # Call position per non-param placeholder in primal order: aot_autograd can reorder user inputs.
    user_input_order = model_meta.get("user_input_order")

    if isinstance(user_input_order, list) and "const" in user_input_order:
        # Lifted-constant slots have no call position; the generator would fabricate random data for them.
        raise NotImplementedError(
            f"{model_aten_path} has lifted-constant input slots "
            "(user_input_order contains 'const'); standalone script "
            "generation does not support binding the _consts.pt sidecar yet."
        )

    if not primal_names:
        raise ValueError(
            f"Model .meta at {model_aten_path} has no primal_names. "
            "Recapture with the latest auto_install."
        )

    # A None in primal_names is a tensor user input or a SymInt (SymInts carry no type annotation).
    param_set = set(dict(model.named_parameters()).keys())
    buffer_set = set(dict(model.named_buffers()).keys())

    aten_mod = _load_aten_module(model_aten_path)
    fw_sig = inspect.signature(aten_mod.forward)
    fw_param_list = list(fw_sig.parameters.values())

    param_positions = []
    buffer_positions = []
    user_positions = []     # real tensor user inputs (x, target, etc.)
    symint_positions = []   # SymInt scalar positions (batch size, etc.)
    n_fw = len(primal_names)

    for i, name in enumerate(primal_names):
        if name is None:
            if i < len(fw_param_list):
                ann = fw_param_list[i].annotation
                if ann == inspect.Parameter.empty:
                    symint_positions.append(i)
                else:
                    user_positions.append(i)
            else:
                user_positions.append(i)
        elif name in param_set:
            param_positions.append(i)
        elif name in buffer_set:
            buffer_positions.append(i)
        else:
            user_positions.append(i)

    # Placeholder -> call position for non-param placeholders. When user_input_order is absent or the
    # wrong length, leave it empty (consumers fall back to the tensor enumeration index); the non-param
    # index counts SymInts and would not match sample_inputs.
    nonparam_ph_indices = [
        i for i, name in enumerate(primal_names)
        if name is None or (name not in param_set and name not in buffer_set)
    ]
    ph_to_call_pos: dict[int, int] = {}
    if (
        isinstance(user_input_order, list)
        and len(user_input_order) == len(nonparam_ph_indices)
    ):
        for ph_idx, call_pos in zip(nonparam_ph_indices, user_input_order):
            # int = call position; None = SymInt slot; "const" = lifted constant bound from _consts.pt.
            if isinstance(call_pos, int):
                ph_to_call_pos[ph_idx] = call_pos

    # Forward output layout is (buffer_mutations..., real_outputs..., saved...); map each mutated
    # buffer to its fw-input position so the loop writes it back (else BatchNorm stats freeze).
    # The first slot of a name wins, as with list.index. None is a key too, so a None in
    # mutated_buffers maps to the first user-input slot, as list.index(None) did.
    primal_pos: dict[str | None, int] = {}
    for i, name in enumerate(primal_names):
        primal_pos.setdefault(name, i)
    # (An unhashable entry of a hand-edited .meta matches no name, as list.index found none.)
    mut_positions: list[int] = [
        primal_pos[bname] for bname in mutated_buffers
        if isinstance(bname, Hashable) and bname in primal_pos
    ]
    if num_mutations > 0 and len(mut_positions) != num_mutations:
        # An unmapped mutation output would silently drop its writeback.
        raise RuntimeError(
            f"standalone: forward has {num_mutations} buffer-mutation output(s) "
            f"but only {len(mut_positions)} could be mapped to buffer positions "
            f"(mutated_buffers={mutated_buffers}, mapped={mut_positions}). "
            "Generating the script would silently freeze the unmapped buffers "
            "after step 1 (e.g. BatchNorm running stats). Recapture with the "
            "latest auto_install so num_mutations and mutated_buffers agree, or "
            "use a model whose buffer mutations are fully observable."
        )

    primal_ptr_map: dict[int, int] = {}
    for i, name in enumerate(primal_names):
        if name is not None:
            try:
                param = _resolve_attr(model, name)
                if isinstance(param, torch.Tensor):
                    primal_ptr_map[param.data_ptr()] = i
            except Exception:
                pass

    opt_to_primal: dict[tuple[int, int], int] = {}
    group_params: list[list[int]] = []
    for gi, group in enumerate(optimizer.param_groups):
        gp = []
        for gpi, p in enumerate(group["params"]):
            fw_pos = primal_ptr_map.get(p.data_ptr())
            if fw_pos is not None:
                opt_to_primal[(gi, gpi)] = fw_pos
                gp.append(fw_pos)
        group_params.append(gp)

    inner_replay = _get_inner_replay_plan(optimizer)
    use_inner_fn = inner_replay is not None

    opt_state_tensors: dict[int, torch.Tensor] = {}
    opt_slots: list[str] = []
    opt_mutated_slots: list[int] = []
    inner_fn_calls: list[dict] = []
    step_state_indices: list[int] = []

    initial_step = 1.0
    if use_inner_fn:
        inner_fn_calls, opt_state_tensors, step_state_indices, initial_step = (
            _serialize_inner_fn_calls(
                inner_replay, opt_to_primal, optimizer, group_params,
            )
        )
    else:
        if opt_aten_path is None:
            opt_aten_path = _find_optimizer_aten(cache_dir)
        if opt_aten_path is not None:
            opt_aten_path = Path(opt_aten_path)

        if opt_aten_path is not None:
            opt_meta = _read_meta(opt_aten_path)
            slot_info = opt_meta.get("slot_info", [])
            opt_mutated_slots = opt_meta.get("mutated_slot_indices", [])

            state_idx = 0
            for info in slot_info:
                role = info.get("role", "unknown")
                gi = info.get("group_index")
                gpi = info.get("group_param_index")

                if role == "param":
                    fw_pos = opt_to_primal.get((gi, gpi))
                    opt_slots.append(f"p:{fw_pos if fw_pos is not None else -1}")
                elif role == "grad":
                    fw_pos = opt_to_primal.get((gi, gpi))
                    opt_slots.append(f"g:{fw_pos if fw_pos is not None else -1}")
                elif role == "state":
                    state_key = info.get("state_key", "unknown")
                    param = optimizer.param_groups[gi]["params"][gpi]
                    val = optimizer.state[param].get(state_key)
                    if isinstance(val, torch.Tensor):
                        opt_state_tensors[state_idx] = val.detach().clone()
                    elif val is not None:
                        opt_state_tensors[state_idx] = torch.tensor(
                            float(val), device=param.device
                        )
                    else:
                        opt_state_tensors[state_idx] = torch.tensor(
                            0.0, device=param.device
                        )
                    opt_slots.append(f"s:{state_idx}")
                    state_idx += 1
                elif role == "optimizer_attr":
                    attr_name = info.get("attr_name", "")
                    val = getattr(optimizer, attr_name, None)
                    device = next(model.parameters()).device
                    if isinstance(val, torch.Tensor):
                        opt_state_tensors[state_idx] = val.detach().clone()
                    elif val is not None:
                        opt_state_tensors[state_idx] = torch.tensor(
                            float(val), device=device
                        )
                    else:
                        opt_state_tensors[state_idx] = torch.tensor(
                            0.0, device=device
                        )
                    opt_slots.append(f"s:{state_idx}")
                    state_idx += 1
                else:
                    device = next(model.parameters()).device
                    opt_state_tensors[state_idx] = torch.tensor(0.0, device=device)
                    opt_slots.append(f"s:{state_idx}")
                    state_idx += 1

    fw_params: dict[int, torch.Tensor] = {}
    for i, name in enumerate(primal_names):
        if name is None:
            continue
        try:
            obj = _resolve_attr(model, name)
            if isinstance(obj, torch.Tensor):
                fw_params[i] = obj.detach().clone()
        except Exception:
            pass

    # Built before SymInt resolution so symbolic dims can be name-matched against the annotations.
    fw_param_names = list(fw_sig.parameters.keys())
    user_input_info = []
    for pos in user_positions:
        if pos < len(fw_param_names):
            pname = fw_param_names[pos]
            ann = fw_sig.parameters[pname].annotation
            ann_str = str(ann) if ann != inspect.Parameter.empty else None
            user_input_info.append({
                "position": pos,
                "name": pname,
                "annotation": ann_str,
                # Call position: the authoritative order, but not an index into the dense sample_inputs.
                "call_index": ph_to_call_pos.get(pos, len(user_input_info)),
            })

    _validate_sample_inputs(sample_inputs, user_input_info)

    # Dense rank by call_index: forward(x, scale=1.0, targets=None) called (x, targets=t) gives x@0,
    # targets@2 for sample_inputs 0, 1.
    for dense_i, ui in enumerate(
        sorted(user_input_info, key=lambda u: u["call_index"])
    ):
        ui["dense_index"] = dense_i

    # Resolve SymInts by symbol name against the annotations, indexing sample_inputs by call position.
    symbol_sources = _symbol_dim_sources(user_input_info, user_positions)
    symint_values = _resolve_symint_values(
        symint_positions, symbol_sources, user_input_info, sample_inputs
    )

    state_path = output_dir / "standalone_state.pt"
    state_dict: dict[str, Any] = {
        "params": fw_params,
        "opt_state": opt_state_tensors,
    }
    if sample_inputs is not None:
        state_dict["sample_inputs"] = [
            t.detach().clone() if isinstance(t, torch.Tensor) else t
            for t in sample_inputs
        ]
    if use_inner_fn:
        state_dict["inner_fn_calls"] = inner_fn_calls
        state_dict["group_params"] = group_params
        state_dict["step_state_indices"] = step_state_indices
        state_dict["initial_step"] = initial_step
    torch.save(state_dict, state_path)

    layout_lines = _layout_comment_lines(primal_names, user_input_info, param_set, buffer_set, fw_params)

    if use_inner_fn:
        script = _generate_inner_fn_script(
            model_aten_path=model_aten_path,
            state_path=state_path,
            n_fw=n_fw,
            num_mutations=num_mutations,
            num_real_outputs=num_real_outputs,
            param_positions=param_positions,
            buffer_positions=buffer_positions,
            mut_positions=mut_positions,
            user_positions=user_positions,
            symint_positions=symint_positions,
            symint_values=symint_values,
            user_input_info=user_input_info,
            layout_lines=layout_lines,
            inner_fn_calls=inner_fn_calls,
            group_params=group_params,
            step_state_indices=step_state_indices,
            initial_step=initial_step,
            num_steps=num_steps,
            model_name=model_meta.get("model", "Model"),
            has_sample_inputs=sample_inputs is not None,
        )
    else:
        script = _generate_monolithic_script(
            model_aten_path=model_aten_path,
            opt_aten_path=opt_aten_path,
            state_path=state_path,
            n_fw=n_fw,
            num_mutations=num_mutations,
            num_real_outputs=num_real_outputs,
            param_positions=param_positions,
            buffer_positions=buffer_positions,
            mut_positions=mut_positions,
            user_positions=user_positions,
            symint_positions=symint_positions,
            symint_values=symint_values,
            user_input_info=user_input_info,
            layout_lines=layout_lines,
            opt_slots=opt_slots,
            opt_mutated_slots=opt_mutated_slots,
            num_steps=num_steps,
            model_name=model_meta.get("model", "Model"),
            opt_name=(opt_aten_path.stem if opt_aten_path else "None"),
            has_sample_inputs=sample_inputs is not None,
        )

    script_path = output_dir / "standalone_training.py"
    script_path.write_text(script)
    logger.info(f"Generated standalone training script: {script_path}")
    return script_path


def _layout_comment_lines(
    primal_names: list,
    user_input_info: list[dict],
    param_set: set[str],
    buffer_set: set[str],
    fw_params: dict[int, torch.Tensor],
) -> list[str]:
    """One comment line per forward input for the generated script. Names and annotations go in as
    repr()s, as the fn_file comments do, so a line break in one cannot start a line of code."""
    lines = []
    for i, name in enumerate(primal_names):
        if name is None:
            ui = next((u for u in user_input_info if u["position"] == i), None)
            if ui:
                ann = f" {ui['annotation']!r}" if ui.get("annotation") else ""
                lines.append(f"#   [{i}] user_input {ui['name']!r}{ann}")
            else:
                lines.append(f"#   [{i}] user_input")
        elif name in param_set:
            shape = list(fw_params[i].shape) if i in fw_params else "?"
            lines.append(f"#   [{i}] param {name!r} {shape}")
        elif name in buffer_set:
            shape = list(fw_params[i].shape) if i in fw_params else "?"
            lines.append(f"#   [{i}] buffer {name!r} {shape}")
    return lines


def _validate_sample_inputs(
    sample_inputs, user_input_info: list[dict]
) -> None:
    """sample_inputs must be exactly the graph's lifted tensor user-inputs in call order: dynamo
    drops unused args, so a full call tuple would mis-route tensors when shapes coincide."""
    if sample_inputs is None:
        return
    tensors = [t for t in sample_inputs if isinstance(t, torch.Tensor)]
    if (len(tensors) == len(sample_inputs)
            and len(tensors) == len(user_input_info)):
        return
    expected = ", ".join(
        f"{ui['name']}: {ui.get('annotation') or 'Tensor'}"
        for ui in user_input_info
    ) or "<none>"
    supplied = ", ".join(
        (f"Tensor{tuple(t.shape)}" if isinstance(t, torch.Tensor)
         else type(t).__name__)
        for t in sample_inputs
    ) or "<empty>"
    raise RuntimeError(
        f"sample_inputs must contain exactly the {len(user_input_info)} "
        f"tensor user-input(s) the captured graph consumes, in original "
        f"call order — got {len(sample_inputs)} entries of which "
        f"{len(tensors)} are tensors.\n"
        f"  graph user-inputs: [{expected}]\n"
        f"  supplied:          [{supplied}]\n"
        f"Pass ONLY the tensors the graph consumes (dynamo drops unused "
        f"tensor args and non-tensor args at capture); anything else "
        f"would silently route the wrong saved tensor into a placeholder."
    )


def _build_data_section(has_sample_inputs: bool, user_input_info: list[dict]) -> str:
    if has_sample_inputs:
        return '    data = S["sample_inputs"]'

    data_gen_lines = []
    for ui in user_input_info:
        ann = ui.get("annotation", "")
        name = ui["name"]
        if ann and "int" in ann.lower():
            m = re.match(r"'?\w+\[([^\]]+)\]'?", ann or "")
            if m:
                shape = f"[{m.group(1)}]"
                data_gen_lines.append(
                    f"    {name} = torch.randint(0, 64, {shape}, device=DEVICE)"
                )
            else:
                data_gen_lines.append(
                    f"    {name} = torch.randint(0, 64, (16,), device=DEVICE)"
                )
        elif ann:
            m = re.match(r"'?\w+\[([^\]]+)\]'?", ann or "")
            if m:
                shape = f"[{m.group(1)}]"
                data_gen_lines.append(
                    f"    {name} = torch.randn({shape}, device=DEVICE)"
                )
            else:
                data_gen_lines.append(
                    f"    {name} = torch.randn(16, device=DEVICE)"
                )
        else:
            data_gen_lines.append(
                f"    {name} = torch.randn(16, device=DEVICE)  # TODO: set shape"
            )
    data_names = [ui["name"] for ui in user_input_info]
    data_list = ", ".join(data_names)
    if data_gen_lines:
        return "\n".join(data_gen_lines) + f"\n    data = [{data_list}]"
    return "    data = []"


def _build_user_insert(user_input_info: list[dict], has_sample_inputs: bool = False) -> str:
    """With sample_inputs, data is a dense tensor-only list in call order, indexed by dense rank
    (call_index would overshoot past omitted defaults); without, it is in primal order."""
    lines = []
    for i, ui in enumerate(user_input_info):
        idx = ui.get("dense_index", ui.get("call_index", i)) if has_sample_inputs else i
        lines.append(f"    fw_in[{ui['position']}] = data[{idx}]")
    return "\n".join(lines)


def _build_loader_fn() -> str:
    return (
        "def _load(filename):\n"
        '    """Load an aten .py module from CACHE directory, handling dynamic SymInt names."""\n'
        "    import re as _re\n"
        "    p = CACHE / filename\n"
        "    source = p.read_text()\n"
        "    symint_names = set(_re.findall(r'\\b(s\\d+)\\b', source))\n"
        "    spec = importlib.util.spec_from_file_location('m', str(p))\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    for name in symint_names:\n"
        "        setattr(mod, name, 1)  # dummy value — module-level weights unused\n"
        "    spec.loader.exec_module(mod)\n"
        "    return mod\n"
    )


def _build_header(model_aten_path: Path, state_path: Path, model_name: str,
                   num_steps: int) -> str:
    safe_model_name = safe_docstring(model_name)
    lines = [
        f'"""Standalone training loop for {safe_model_name}.',
        'Generated by torch-graph. Edit freely — no original model/optimizer code needed.',
        '"""',
        'import torch',
        'import importlib.util',
        'from pathlib import Path',
        '',
        '',
    ]
    header = "\n".join(lines) + "\n"
    header += _build_loader_fn()
    header += "\n"
    header += "\n".join([
        '# ── Configuration ──',
        f'CACHE = Path({str(model_aten_path.parent)!r})',
        f'STATE_DIR = Path({str(state_path.parent)!r})  # where standalone_state.pt was written',
        f'NUM_STEPS = {num_steps}',
        'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"',
        '',
        '# ── Load state ──',
        f'S = torch.load(STATE_DIR / {state_path.name!r}, weights_only=True, map_location=DEVICE)',
        'params = S["params"]       # {fw_pos: tensor} — live params updated by optimizer',
        'opt_state = S["opt_state"] # {idx: tensor} — optimizer state tensors',
        '',
    ])
    return header


def _layout_const_lines(
    n_fw: int,
    num_mutations: int,
    num_real_outputs: int,
    param_positions: list[int],
    buffer_positions: list[int],
    mut_positions: list[int],
    user_positions: list[int],
    layout_lines: list[str],
) -> list[str]:
    return [
        f'# ── Forward layout ({n_fw} inputs) ──',
        "\n".join(layout_lines),
        f'N_FW = {n_fw}',
        f'N_MUT = {num_mutations}       # buffer mutations in forward output',
        f'N_OUT = {num_real_outputs}       # real outputs (loss)',
        f'PARAM_POS = {param_positions}',
        f'BUF_POS = {buffer_positions}',
        f'MUT_POS = {mut_positions}   # fw positions of mutated buffers (output order)',
        f'USER_POS = {user_positions}',
    ]


def _fwbw_step_lines(
    data_gen_code: str,
    user_insert_code: str,
    symint_values: dict[int, int],
) -> list[str]:
    """Encodes the forward-output-layout slicing and the backward saved-reorder (non-tensors
    first)."""
    lines = [
        '    # === DATA ===',
        data_gen_code,
        '',
        '    # === FORWARD ===',
        '    fw_in = [None] * N_FW',
        '    for p, t in params.items(): fw_in[p] = t',
        user_insert_code,
    ]
    for pos, val in sorted(symint_values.items()):
        lines.append(f'    fw_in[{pos}] = {val}  # SymInt (resolved by symbol name)')
    lines += [
        '',
        '    result = fw_bw.forward(*fw_in)',
        '    loss = result[N_MUT]',
        '    # Write buffer mutations (running stats etc.) back into live buffers,',
        '    # else they freeze after step 1 and training diverges.',
        '    if N_MUT:',
        '        with torch.no_grad():',
        '            for _mi, _pos in enumerate(MUT_POS):',
        '                params[_pos].copy_(result[_mi])',
        '    saved = list(result[N_MUT + N_OUT:])',
        '    # Reorder saved: backward expects (non-tensors..., tensors..., tangents)',
        '    non_t = [v for v in saved if not isinstance(v, torch.Tensor)]',
        '    tens = [v for v in saved if isinstance(v, torch.Tensor)]',
        '    saved = non_t + tens if non_t else saved',
        '',
        '    # === BACKWARD ===',
        '    grads = fw_bw.backward(*saved, torch.ones_like(loss))',
        '',
    ]
    return lines


def _epilogue_lines() -> list[str]:
    return [
        '',
        '    losses.append(loss.item())',
        '    print(f"Step {step}: loss={loss.item():.6f}")',
        '',
        'print(f"\\nAll losses: {losses}")',
        '',
    ]


def _generate_monolithic_script(
    *,
    model_aten_path: Path,
    opt_aten_path: Path | None,
    state_path: Path,
    n_fw: int,
    num_mutations: int,
    num_real_outputs: int,
    param_positions: list[int],
    buffer_positions: list[int],
    mut_positions: list[int],
    user_positions: list[int],
    symint_positions: list[int],
    symint_values: dict[int, int],
    user_input_info: list[dict],
    layout_lines: list[str],
    opt_slots: list[str],
    opt_mutated_slots: list[int],
    num_steps: int,
    model_name: str,
    opt_name: str,
    has_sample_inputs: bool = False,
) -> str:
    data_gen_code = _build_data_section(has_sample_inputs, user_input_info)
    user_insert_code = _build_user_insert(user_input_info, has_sample_inputs)

    if opt_aten_path is not None and opt_slots:
        opt_load = f'opt = _load({opt_aten_path.name!r})'
        opt_slots_str = repr(opt_slots)
        opt_mut_str = repr(opt_mutated_slots)
        opt_section = (
            "# === OPTIMIZER ===\n"
            "    oi = []\n"
            "    for slot in OPT_SLOTS:\n"
            "        kind, key = slot.split(':')\n"
            "        key = int(key)\n"
            "        if kind == 'p': oi.append(params[key])\n"
            "        elif kind == 'g': oi.append(grads[key])\n"
            "        elif kind == 's': oi.append(opt_state[key])\n"
            "\n"
            "    with torch.no_grad():\n"
            "        r = opt.forward(*oi)\n"
            "        r = r if isinstance(r, tuple) else (r,)\n"
            "        for out_i, slot_i in enumerate(OPT_MUT):\n"
            "            oi[slot_i].copy_(r[out_i])"
        )
    else:
        opt_load = "opt = None  # No optimizer aten captured"
        opt_slots_str = "[]"
        opt_mut_str = "[]"
        opt_section = "    # No optimizer aten — use torch.optim directly if needed"

    header = _build_header(model_aten_path, state_path, model_name, num_steps)

    body_lines = [
        '',
        '# ── Load aten modules ──',
        f'fw_bw = _load({model_aten_path.name!r})',
        opt_load,
        '',
        *_layout_const_lines(
            n_fw, num_mutations, num_real_outputs, param_positions,
            buffer_positions, mut_positions, user_positions, layout_lines,
        ),
        '',
        '# ── Optimizer layout ──',
        '# "p:N" = param at fw pos N, "g:N" = grad at fw pos N, "s:N" = opt_state[N]',
        f'OPT_SLOTS = {opt_slots_str}',
        f'OPT_MUT = {opt_mut_str}',
        '',
        '# ── Training loop ──',
        'losses = []',
        'for step in range(NUM_STEPS):',
        *_fwbw_step_lines(data_gen_code, user_insert_code, symint_values),
        '    ' + opt_section,
        *_epilogue_lines(),
    ]
    return header + "\n".join(body_lines)


def _generate_inner_fn_script(
    *,
    model_aten_path: Path,
    state_path: Path,
    n_fw: int,
    num_mutations: int,
    num_real_outputs: int,
    param_positions: list[int],
    buffer_positions: list[int],
    mut_positions: list[int],
    user_positions: list[int],
    symint_positions: list[int],
    symint_values: dict[int, int],
    user_input_info: list[dict],
    layout_lines: list[str],
    inner_fn_calls: list[dict],
    group_params: list[list[int]],
    step_state_indices: list[int],
    initial_step: float = 1.0,
    num_steps: int = 5,
    model_name: str = "Model",
    has_sample_inputs: bool = False,
) -> str:
    data_gen_code = _build_data_section(has_sample_inputs, user_input_info)
    user_insert_code = _build_user_insert(user_input_info, has_sample_inputs)

    fn_files = []
    fn_file_to_idx: dict[str, int] = {}
    for call in inner_fn_calls:
        fn = call["fn_file"]
        if fn not in fn_file_to_idx:
            fn_file_to_idx[fn] = len(fn_files)
            fn_files.append(fn)

    fn_load_lines = []
    for i, fn in enumerate(fn_files):
        fn_load_lines.append(f'inner_fns.append(_load({fn!r}))  # [{i}]')
    fn_loads = "\n".join(fn_load_lines)

    header = _build_header(model_aten_path, state_path, model_name, num_steps)

    # Call dispatch inlined per call: args from roles, call_order, forward, mutations, stacked params.
    call_code_parts = []
    for ci, call in enumerate(inner_fn_calls):
        fn_idx = fn_file_to_idx[call["fn_file"]]
        roles = call["arg_roles"]
        n_mut = call["num_mutations"]
        mut_indices = call["mutated_arg_indices"]
        call_order = call["call_order"]
        symint_specs = call["symint_specs"]
        copy_back = call["copy_back_groups"]

        lines = [f"        # Call {ci}: {call['fn_file']!r}"]

        for ri, role in enumerate(roles):
            if role["role"] == "optimizer_attr" and "captured_value" in role:
                si = role["state_idx"]
                cv = role["captured_value"]
                lines.append(f"        opt_state[{si}].fill_({cv!r})")

        for ri, role in enumerate(roles):
            if (role["role"] == "optimizer_attr"
                    and role.get("is_step_attr")):
                si = role["state_idx"]
                lines.append(f"        opt_state[{si}].fill_(new_step)")

        # A self-contained copy of _ai_replay._resolve_arg_role.
        lines.append(f"        args_{ci} = []")
        for ri, role in enumerate(roles):
            r = role["role"]
            if r == "param":
                lines.append(f"        args_{ci}.append(params[{role['fw_pos']}])")
            elif r == "grad":
                lines.append(f"        args_{ci}.append(grads[{role['fw_pos']}])")
            elif r == "state":
                lines.append(f"        args_{ci}.append(opt_state[{role['state_idx']}])")
            elif r == "optimizer_attr":
                lines.append(f"        args_{ci}.append(opt_state[{role['state_idx']}])")
            elif r == "stacked_params":
                gi = role["group_index"]
                gp = group_params[gi]
                lines.append(f"        args_{ci}.append(torch.stack([params[p] for p in {gp}]))")
            elif r == "stacked_grads":
                gi = role["group_index"]
                gp = group_params[gi]
                lines.append(f"        args_{ci}.append(torch.stack([grads[p] for p in {gp}]))")
            elif r == "constant":
                lines.append(f"        args_{ci}.append({role['value']!r})")
            else:
                lines.append(f"        args_{ci}.append(None)  # unknown role")

        lines.append(f"        fx_in_{ci} = []")
        for ca, dim in symint_specs:
            lines.append(f"        fx_in_{ci}.append(args_{ci}[{ca}].shape[{dim}])")
        for idx in call_order:
            lines.append(f"        fx_in_{ci}.append(args_{ci}[{idx}])")

        lines.append(f"        result_{ci} = inner_fns[{fn_idx}].forward(*fx_in_{ci})")

        if n_mut > 0:
            lines.append(f"        r_{ci} = result_{ci} if isinstance(result_{ci}, (tuple, list)) else (result_{ci},)")
            for out_i, arg_i in enumerate(mut_indices):
                lines.append(f"        args_{ci}[{arg_i}].copy_(r_{ci}[{out_i}])")

        for gi in copy_back:
            gp = group_params[gi]
            for ai, role in enumerate(roles):
                if role["role"] == "stacked_params" and role["group_index"] == gi:
                    lines.append(f"        torch._foreach_copy_([params[p] for p in {gp}], list(args_{ci}[{ai}].unbind(0)))")
                    break

        call_code_parts.append("\n".join(lines))

    all_call_code = "\n\n".join(call_code_parts)

    fn_list_comment = "\n".join(
        f"#   [{i}] {fn!r}" for i, fn in enumerate(fn_files)
    )

    body_lines = [
        '',
        '# ── Load aten modules ──',
        f'fw_bw = _load({model_aten_path.name!r})',
        'inner_fns = []',
        fn_loads,
        '',
        *_layout_const_lines(
            n_fw, num_mutations, num_real_outputs, param_positions,
            buffer_positions, mut_positions, user_positions, layout_lines,
        ),
        '',
        '# ── Inner fn optimizer layout ──',
        f'# {len(inner_fn_calls)} calls across {len(fn_files)} captured functions:',
        fn_list_comment,
        f'GROUP_PARAMS = {group_params}',
        f'STEP_STATE = {step_state_indices}   # opt_state indices that are step counters',
        f'INITIAL_STEP = {initial_step}  # step counter value after capture',
        '',
        '# ── Training loop ──',
        'losses = []',
        '_step_counter = INITIAL_STEP  # tracks optimizer step number',
        'for step in range(NUM_STEPS):',
        *_fwbw_step_lines(data_gen_code, user_insert_code, symint_values),
        '    # === OPTIMIZER (inner fn replay) ===',
        '    # Increment step counter',
        '    _step_counter += 1',
        '    new_step = _step_counter',
        '    for si in STEP_STATE:',
        '        opt_state[si] = opt_state[si] + 1',
        '',
        '    with torch.no_grad():',
        all_call_code,
        *_epilogue_lines(),
    ]
    return header + "\n".join(body_lines)
