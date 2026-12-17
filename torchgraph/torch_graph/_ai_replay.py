"""Replaying a captured optimizer step against the live optimizer state."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable
import weakref

import torch

logger = logging.getLogger("torch_graph")


def _weak_opt_ref(optimizer: Any):
    if isinstance(optimizer, weakref.ReferenceType):
        return optimizer
    try:
        return weakref.ref(optimizer)
    except TypeError:
        return optimizer


def _deref_opt(ref_or_obj: Any):
    if isinstance(ref_or_obj, weakref.ReferenceType):
        obj = ref_or_obj()
        if obj is None:
            raise RuntimeError("Optimizer has been garbage collected")
        return obj
    return ref_or_obj


class _OptimizerReplayInfo:
    def __init__(
        self,
        forward_fn: Callable,
        slot_info: list[dict[str, Any]],
        mutated_slot_indices: list[int],
        optimizer: Any,
    ) -> None:
        self.forward_fn = forward_fn
        self.slot_info = slot_info
        self.mutated_slot_indices = mutated_slot_indices
        self._optimizer_ref = _weak_opt_ref(optimizer)

    @property
    def optimizer(self) -> Any:
        return _deref_opt(self._optimizer_ref)


class _InnerFnReplayPlan:
    """Replay for optimizers whose step calls inner @torch.compile'd functions: we drive the outer
    loop (step counters, scalar fills, stacking) and call each inner graph."""

    def __init__(
        self,
        optimizer: Any,
        calls: list[dict],
        step_attr_names: list[str],
    ) -> None:
        self._optimizer_ref = _weak_opt_ref(optimizer)
        self.calls = calls
        self.step_attr_names = step_attr_names  # optimizer attrs that hold step count values

    @property
    def optimizer(self) -> Any:
        return _deref_opt(self._optimizer_ref)


def _detect_mutated_slots(
    slot_info: list[dict[str, Any]],
    num_outputs: int,
) -> list[int]:
    """optimizer.step() returns None, so every FX output is a mutation, written back to the first
    num_outputs param/state slots in placeholder order."""
    mutable = [
        i for i, info in enumerate(slot_info)
        if info.get("role") in ("param", "state", "optimizer_attr")
    ]

    if len(mutable) == num_outputs:
        return mutable

    # A fallback guess: replay would copy_() into the wrong tensors if it is off, so say so loudly.
    logger.warning(
        "Optimizer replay: %d FX mutation outputs but %d matched "
        "param/state/attr slots; guessing the first %d placeholders. "
        "If training diverges under replay_optimizer=True, disable replay.",
        num_outputs, len(mutable), num_outputs)
    return list(range(num_outputs))


def _enrich_unknown_slots(
    slot_info: list[dict[str, Any]],
    optimizer,
    input_ptrs: list[int | None] | None = None,
) -> None:
    ptr_to_info: dict[int, dict[str, Any]] = {}
    for gi, group in enumerate(optimizer.param_groups):
        for gpi, param in enumerate(group["params"]):
            base = {
                "group_index": gi,
                "group_param_index": gpi,
                "param_name": f"group{gi}.param{gpi}",
            }
            try:
                ptr_to_info[param.data_ptr()] = {**base, "role": "param"}
            except Exception:
                pass
            if param.grad is not None:
                try:
                    ptr_to_info[param.grad.data_ptr()] = {**base, "role": "grad"}
                except Exception:
                    pass
            state = optimizer.state.get(param, {})
            for state_key, val in state.items():
                if isinstance(val, torch.Tensor):
                    try:
                        ptr_to_info[val.data_ptr()] = {
                            **base, "role": "state", "state_key": str(state_key),
                        }
                    except Exception:
                        pass

    # Instance attributes too (MuonAdamW keeps 0-D tensors such as rng_state on the instance).
    for attr_name in dir(optimizer):
        if attr_name.startswith("_"):
            continue
        try:
            val = getattr(optimizer, attr_name)
        except Exception:
            continue
        if isinstance(val, torch.Tensor):
            try:
                ptr_to_info.setdefault(val.data_ptr(), {
                    "role": "optimizer_attr",
                    "attr_name": attr_name,
                })
            except Exception:
                pass

    if not input_ptrs:
        return

    for i, info in enumerate(slot_info):
        if info.get("role") != "unknown":
            continue
        if i >= len(input_ptrs):
            continue
        ptr = input_ptrs[i]
        if ptr is None:
            continue
        match = ptr_to_info.get(ptr)
        if match:
            info.update(match)


def _build_optimizer_replay(
    optimizer,
    forward_fn: Callable,
    slot_info: list[dict[str, Any]],
    mutated_slot_indices: list[int],
) -> _OptimizerReplayInfo:
    return _OptimizerReplayInfo(
        forward_fn=forward_fn,
        slot_info=slot_info,
        mutated_slot_indices=mutated_slot_indices,
        optimizer=optimizer,
    )


def _run_optimizer_replay(replay: _OptimizerReplayInfo) -> None:
    optimizer = replay.optimizer

    fx_inputs = []
    for info in replay.slot_info:
        role = info.get("role", "unknown")
        gi = info.get("group_index")
        gpi = info.get("group_param_index")

        if role == "param":
            fx_inputs.append(optimizer.param_groups[gi]["params"][gpi])
        elif role == "grad":
            param = optimizer.param_groups[gi]["params"][gpi]
            if param.grad is None:
                raise RuntimeError(
                    f"Optimizer replay: param group{gi}.param{gpi} has no gradient"
                )
            fx_inputs.append(param.grad)
        elif role == "state":
            param = optimizer.param_groups[gi]["params"][gpi]
            state_key = info["state_key"]
            fx_inputs.append(optimizer.state[param][state_key])
        elif role == "optimizer_attr":
            fx_inputs.append(getattr(optimizer, info["attr_name"]))
        else:
            frozen = info.get("_frozen_value")
            if frozen is not None:
                fx_inputs.append(frozen)
            else:
                raise RuntimeError(
                    f"Optimizer replay: unknown slot {info.get('slot_index')} "
                    f"with no frozen value"
                )

    with torch.no_grad():
        result = replay.forward_fn(*fx_inputs)

        if replay.mutated_slot_indices:
            outputs = result if isinstance(result, (tuple, list)) else (result,)
            for out_idx, slot_idx in enumerate(replay.mutated_slot_indices):
                if out_idx < len(outputs) and isinstance(outputs[out_idx], torch.Tensor):
                    fx_inputs[slot_idx].copy_(outputs[out_idx])


def _match_arg_to_optimizer(arg, optimizer, *, prior_stacked_roles=None) -> dict:
    """At step 0 params and grads can both be all-zero; prior_stacked_roles breaks the tie by
    argument order (Muon passes stacked_params before stacked_grads)."""
    if not isinstance(arg, torch.Tensor):
        return {"role": "constant", "value": arg}

    try:
        ptr = arg.data_ptr()
    except Exception:
        return {"role": "unknown"}

    for gi, group in enumerate(optimizer.param_groups):
        for gpi, param in enumerate(group["params"]):
            try:
                if param.data_ptr() == ptr:
                    return {"role": "param", "group_index": gi, "group_param_index": gpi}
            except Exception:
                pass
            if param.grad is not None:
                try:
                    if param.grad.data_ptr() == ptr:
                        return {"role": "grad", "group_index": gi, "group_param_index": gpi}
                except Exception:
                    pass
            state = optimizer.state.get(param, {})
            for state_key, val in state.items():
                if isinstance(val, torch.Tensor):
                    try:
                        if val.data_ptr() == ptr:
                            return {
                                "role": "state",
                                "group_index": gi,
                                "group_param_index": gpi,
                                "state_key": str(state_key),
                            }
                    except Exception:
                        pass

    # Every instance attribute, _-prefixed included (_adamw_step_t, _muon_lr_t).
    for attr_name in dir(optimizer):
        if attr_name.startswith("__"):
            continue
        try:
            val = getattr(optimizer, attr_name)
        except Exception:
            continue
        if isinstance(val, torch.Tensor):
            try:
                if val.data_ptr() == ptr:
                    return {"role": "optimizer_attr", "attr_name": attr_name}
            except Exception:
                continue

    # Stacked tensors (torch.stack(params) for Muon) are fresh, so match by shape
    # (num_params, *param_shape) and the first slice's value.
    if arg.dim() > 0:
        for gi, group in enumerate(optimizer.param_groups):
            params = group["params"]
            if not params:
                continue
            first = params[0]
            if (arg.dim() == first.dim() + 1
                    and arg.shape[0] == len(params)
                    and arg.shape[1:] == first.shape):
                try:
                    matches_param = torch.equal(arg[0], first)
                except Exception:
                    matches_param = False
                try:
                    matches_grad = (first.grad is not None
                                    and torch.equal(arg[0], first.grad))
                except Exception:
                    matches_grad = False

                # Step 0 zero-tie: params and grads can both be all-zero; argument order decides.
                if matches_param and matches_grad:
                    already_have_params = any(
                        r.get("role") == "stacked_params"
                        and r.get("group_index") == gi
                        for r in (prior_stacked_roles or [])
                    )
                    if already_have_params:
                        return {"role": "stacked_grads", "group_index": gi}
                    return {"role": "stacked_params", "group_index": gi}
                if matches_param:
                    return {"role": "stacked_params", "group_index": gi}
                if matches_grad:
                    return {"role": "stacked_grads", "group_index": gi}

    return {"role": "unknown"}


# Step-counter attrs (step, step_t, _step, _adamw_step_t; not step_size or _muon_lr_t), whose
# recorded value is replaced by the live step on each replay.
_STEP_ATTR_PATTERN = re.compile(r"(^|_)step(_t)?$")


def _build_inner_replay_plan(optimizer, records: list[dict]) -> _InnerFnReplayPlan:
    calls = []
    step_attr_names = set()

    for record in records:
        arg_roles = record["arg_roles"]
        copy_back_groups = []

        for role in arg_roles:
            if role["role"] == "optimizer_attr":
                attr_name = role["attr_name"]
                if _STEP_ATTR_PATTERN.search(attr_name.lower()):
                    step_attr_names.add(attr_name)
            if role["role"] == "stacked_params":
                copy_back_groups.append(role["group_index"])

        calls.append({
            "proxy": record["proxy"],
            "arg_roles": arg_roles,
            "copy_back_groups": copy_back_groups,
        })

    return _InnerFnReplayPlan(
        optimizer=optimizer,
        calls=calls,
        step_attr_names=list(step_attr_names),
    )


def _resolve_arg_role(role: dict, optimizer, *, missing_grad: str = "raise",
                      unknown: str = "raise"):
    """The one switch over the replay role vocabulary; standalone._serialize_inner_fn_calls calls
    it with lenient defaults."""
    r = role["role"]
    if r == "param":
        gi, gpi = role["group_index"], role["group_param_index"]
        return optimizer.param_groups[gi]["params"][gpi]
    if r == "grad":
        gi, gpi = role["group_index"], role["group_param_index"]
        param = optimizer.param_groups[gi]["params"][gpi]
        if param.grad is None:
            if missing_grad == "zeros":
                return torch.zeros_like(param)
            raise RuntimeError(
                f"Inner fn replay: no gradient for "
                f"group{gi}.param{gpi}"
            )
        return param.grad
    if r == "state":
        gi, gpi = role["group_index"], role["group_param_index"]
        param = optimizer.param_groups[gi]["params"][gpi]
        return optimizer.state[param][role["state_key"]]
    if r == "optimizer_attr":
        return getattr(optimizer, role["attr_name"])
    if r == "stacked_params":
        gi = role["group_index"]
        return torch.stack(list(optimizer.param_groups[gi]["params"]))
    if r == "stacked_grads":
        gi = role["group_index"]
        params = optimizer.param_groups[gi]["params"]
        if missing_grad == "zeros":
            return torch.stack([p.grad if p.grad is not None
                                else torch.zeros_like(p) for p in params])
        # No None check: a missing grad in a stacked group must fail as torch.stack's TypeError.
        return torch.stack([p.grad for p in params])
    if r == "constant":
        return role["value"]
    if unknown == "none":
        return None
    raise RuntimeError(f"Inner fn replay: unknown role '{r}'")


def _run_inner_replay(plan: _InnerFnReplayPlan) -> None:
    optimizer = plan.optimizer

    new_step = None
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state.get(param, {})
            if "step" in state:
                state["step"] += 1
                if new_step is None:
                    new_step = state["step"]

    step_attr_set = set(plan.step_attr_names)

    with torch.no_grad():
        for call in plan.calls:
            proxy = call["proxy"]
            arg_roles = call["arg_roles"]

            # Per-call attr values (Muon refills _muon_lr_t for each group).
            for role in arg_roles:
                if role["role"] == "optimizer_attr" and "captured_value" in role:
                    attr = getattr(optimizer, role["attr_name"])
                    val = role["captured_value"]
                    if isinstance(val, (int, float)):
                        attr.fill_(val)
                    else:
                        attr.copy_(val)

            # Re-apply step overrides restored to step-1 above.
            if new_step is not None:
                for role in arg_roles:
                    if (role["role"] == "optimizer_attr"
                            and role.get("attr_name", "") in step_attr_set):
                        getattr(optimizer, role["attr_name"]).fill_(new_step)

            args = [_resolve_arg_role(role, optimizer) for role in arg_roles]

            proxy(*tuple(args))

            # The proxy wrote into the new stacked tensor, whose views are not the original params.
            for gi in call["copy_back_groups"]:
                params = list(optimizer.param_groups[gi]["params"])
                for i, role in enumerate(arg_roles):
                    if (role["role"] == "stacked_params"
                            and role["group_index"] == gi):
                        torch._foreach_copy_(
                            params, list(args[i].unbind(0))
                        )
                        break
