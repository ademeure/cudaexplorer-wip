"""Optimizer capture, replay wiring, and patching extracted from auto_install."""

from __future__ import annotations

from functools import wraps
import hashlib
import inspect
from pathlib import Path
import types
from typing import Callable
import weakref

import torch

from torch_graph._ai_proxy_base import _ai_mod
from torch_graph._utils import _count_fx_outputs


def _capture_entry(fn: Callable) -> Callable:
    """Lease each call through auto_install._capture_entry, looked up at call time because
    auto_install imports this module before it has finished loading."""
    @wraps(fn)
    def leased(*args, **kwargs):
        return _ai_mod()._capture_entry(fn)(*args, **kwargs)
    return leased


def _load_optimizer_replay(
    optimizer,
    cache_path: Path,
):
    _ai = _ai_mod()
    meta = _ai._read_meta(cache_path)
    slot_info = meta.get("slot_info")
    mutated_slot_indices = meta.get("mutated_slot_indices")

    if not slot_info or mutated_slot_indices is None:
        _ai.logger.debug(f"No replay metadata in {cache_path}.meta")
        return None

    try:
        aten_mod = _ai._load_aten_module(cache_path)
    except Exception as e:
        _ai.logger.warning(f"Failed to load optimizer aten from {cache_path}: {e}")
        return None

    forward_fn = getattr(aten_mod, "forward", None)
    if forward_fn is None:
        _ai.logger.warning(f"No forward() in optimizer aten module: {cache_path}")
        return None

    if _ai._config.verbose:
        _ai.logger.info(
            f"Loaded optimizer replay from cache: {len(slot_info)} slots, "
            f"{len(mutated_slot_indices)} mutations"
        )

    return _ai._build_optimizer_replay(
        optimizer, forward_fn, slot_info, mutated_slot_indices,
    )


def _clear_optimizer_entries(_ai, opt_id: int) -> None:
    _ai._optimizer_captured.pop(opt_id, None)
    _ai._registered_optimizers.pop(opt_id, None)
    _ai._patched_optimizer_instances.pop(opt_id, None)
    _ai._installed.pop(opt_id, None)


def _on_optimizer_gc(_ai, opt_id: int, ref_obj: weakref.ReferenceType) -> None:
    # A weakref callback can run at interpreter exit, when an import raises, so it is handed the
    # auto_install module instead of importing it.
    if _ai._optimizer_refs.get(opt_id) is ref_obj:
        _ai._optimizer_refs.pop(opt_id, None)
        _clear_optimizer_entries(_ai, opt_id)


def _track_optimizer_weakref(optimizer, opt_id: int):
    _ai = _ai_mod()
    try:
        ref_obj = weakref.ref(
            optimizer, lambda r, oid=opt_id, ai=_ai: _on_optimizer_gc(ai, oid, r))
    except TypeError:
        return optimizer
    old_ref = _ai._optimizer_refs.get(opt_id)
    if old_ref is not None and old_ref is not ref_obj:
        # A dead optimizer, or another one, held this id: its capture entries are stale.
        if old_ref() is not optimizer:
            _clear_optimizer_entries(_ai, opt_id)
    _ai._optimizer_refs[opt_id] = ref_obj
    return ref_obj


def _stable_optimizer_value(value):
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), str(value.dtype), str(value.device))
    if isinstance(value, (list, tuple)):
        return tuple(_stable_optimizer_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _stable_optimizer_value(v)) for k, v in value.items()))
    if isinstance(value, (int, float, bool, str, type(None))):
        return value
    return (type(value).__qualname__, repr(value))


def _optimizer_cache_key(optimizer, step_fn: Callable | None = None) -> str:
    parts = [type(optimizer).__qualname__]

    if hasattr(optimizer, "param_groups"):
        for group in optimizer.param_groups:
            group_cfg = tuple(sorted(
                (key, _stable_optimizer_value(value))
                for key, value in group.items()
                if key != "params"
            ))
            parts.append(f"group:{group_cfg!r}")
            for param in group["params"]:
                parts.append(
                    "param:"
                    f"{tuple(param.shape)}:{param.dtype}:{param.device}:{bool(param.requires_grad)}"
                )
                if hasattr(optimizer, "state"):
                    state = optimizer.state.get(param, {})
                    if state:
                        parts.append(f"state:{_stable_optimizer_value(state)!r}")
    else:
        target = step_fn or getattr(optimizer, "step", None)
        if target is not None:
            try:
                src_lines, _ = inspect.getsourcelines(target)
                step_src = "".join(src_lines)
            except (OSError, TypeError):
                step_src = repr(target)
            parts.append(f"step:{step_src}")

    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]
    return f"optimizer_{type(optimizer).__name__}_{digest}"


def _split_bound_method(fn: Callable, instance: object) -> tuple[Callable, bool]:
    """Return ``(orig_callable, is_bound_to_instance)`` without holding a bound cycle."""
    func = getattr(fn, "__func__", None)
    is_bound = func is not None and getattr(fn, "__self__", None) is instance
    return (func if is_bound else fn), is_bound


def _bind_step(wrapper: Callable, optimizer) -> Callable:
    """The wrapped step as a method of its optimizer, like the step it replaces: a caller holding
    ``opt.step`` keeps the optimizer alive, while no module-level table does (the cycle through
    ``opt.__dict__`` is ordinary garbage once both are dropped)."""
    return types.MethodType(wrapper, optimizer)


@_capture_entry
def register_optimizer(
    optimizer,
    step_fn: Callable | None = None,
    param_name_map: dict[int, str] | None = None,
) -> None:
    """Register a non-standard optimizer (no torch.optim.Optimizer base) for auto-capture; its step
    is patched to capture on the first call."""
    _ai = _ai_mod()
    # _run_registered_step's source text is part of the optimizer cache key, so it keeps reading
    # the registry by this bare name, as it did in auto_install. The dict is never rebound.
    _registered_optimizers = _ai._registered_optimizers
    opt_id = id(optimizer)
    opt_ref = _track_optimizer_weakref(optimizer, opt_id)
    cur_step = optimizer.step
    existing = _registered_optimizers.get(opt_id) or _ai._patched_optimizer_instances.get(opt_id)
    if getattr(cur_step, "_torch_graph_wrapped", False) and existing is not None:
        orig_step = existing["original_step"]
        orig_is_bound = bool(existing.get("original_is_bound"))
    else:
        orig_step, orig_is_bound = _split_bound_method(cur_step, optimizer)

    _registered_optimizers[opt_id] = {
        "obj": opt_ref,
        "original_step": orig_step,
        "original_is_bound": orig_is_bound,
        "param_name_map": param_name_map,
    }

    @_capture_entry
    def _wrapped_step(opt_obj, *args, **kwargs):
        def _run_registered_step():
            if step_fn is not None and not args and not kwargs:
                return step_fn()
            info = _registered_optimizers[opt_id]
            orig = info["original_step"]
            if info.get("original_is_bound"):
                return orig(opt_obj, *args, **kwargs)
            return orig(*args, **kwargs)

        if not _ai._config.capture_optimizer:
            return _run_registered_step()

        if opt_id in _ai._optimizer_captured:
            return _run_registered_step()

        return _ai._do_optimizer_capture(
            opt_obj,
            step_fn=_run_registered_step,
            param_name_map=param_name_map,
        )

    _wrapped_step._torch_graph_wrapped = True
    optimizer.step = _bind_step(_wrapped_step, optimizer)

    if _ai._config.verbose:
        _ai.logger.info(
            f"Registered optimizer {type(optimizer).__name__} for auto-capture"
        )


def _bind_original_step(optimizer) -> Callable | None:
    _ai = _ai_mod()
    opt_id = id(optimizer)
    entry = _ai._patched_optimizer_instances.get(opt_id) or _ai._registered_optimizers.get(opt_id)
    if entry and "original_step" in entry:
        orig = entry["original_step"]
        return types.MethodType(orig, optimizer) if entry.get("original_is_bound") else orig
    return None


def _has_inner_compiled_fns(optimizer) -> bool:
    """True if the optimizer's module holds _CompiledFnProxy inner functions (MuonAdamW)."""
    _ai = _ai_mod()
    opt_id = id(optimizer)
    entry = _ai._patched_optimizer_instances.get(opt_id) or _ai._registered_optimizers.get(opt_id)
    step_method = (
        entry["original_step"]
        if entry and "original_step" in entry
        else getattr(type(optimizer), "step", None)
    )
    if step_method is None:
        return False

    try:
        mod = inspect.getmodule(step_method)
    except Exception:
        return False
    if mod is None:
        return False

    from torch_graph._ai_fn_proxy import _CompiledFnProxy
    for attr_name in dir(mod):
        try:
            val = getattr(mod, attr_name)
        except Exception:
            continue
        if isinstance(val, _CompiledFnProxy):
            return True

    return False


def _wrap_optimizer_step(optimizer):
    """Every optimizer overrides step, so wrap the instance's bound step after __init__."""
    _ai = _ai_mod()
    opt_id = id(optimizer)
    opt_ref = _track_optimizer_weakref(optimizer, opt_id)
    orig_callable, orig_is_bound = _split_bound_method(optimizer.step, optimizer)

    def _call_orig(opt_obj, args, kwargs):
        if orig_is_bound:
            return orig_callable(opt_obj, *args, **kwargs)
        return orig_callable(*args, **kwargs)

    @_capture_entry
    def _auto_capture_step(opt_obj, *args, **kwargs):
        if not _ai._config.capture_optimizer or opt_id in _ai._optimizer_captured:
            entry = _ai._optimizer_captured.get(opt_id)
            replay = entry.get("replay") if entry else None
            if replay is not None:
                _ai._capture_depth += 1
                try:
                    _ai._run_optimizer_replay(replay)
                    return None
                finally:
                    _ai._capture_depth -= 1

            if _ai._optimizer_captured.get(opt_id, {}).get("uses_inner_compiled"):
                inner_replay = _ai._optimizer_captured[opt_id].get("inner_replay")
                if inner_replay is not None:
                    _ai._run_inner_replay(inner_replay)
                    return None
                return _call_orig(opt_obj, args, kwargs)

            # Eager, with _CompiledFnProxy capture suppressed for the inner helpers.
            _ai._capture_depth += 1
            try:
                return _call_orig(opt_obj, args, kwargs)
            finally:
                _ai._capture_depth -= 1

        # Inner @torch.compile'd functions: skip monolithic capture and let each inner proxy
        # capture/replay while the outer step runs eagerly.
        if _ai._has_inner_compiled_fns(opt_obj):
            if _ai._config.verbose:
                _ai.logger.info(
                    f"Optimizer {type(opt_obj).__name__} uses inner "
                    f"@torch.compile functions. Skipping monolithic capture."
                )

            # Matching happens while recording, before mutations.
            _ai._recording_inner_calls = True
            _ai._recording_optimizer = opt_obj
            _ai._inner_call_records.clear()
            try:
                result = _call_orig(opt_obj, args, kwargs)
            finally:
                _ai._recording_inner_calls = False
                _ai._recording_optimizer = None

            inner_replay = None
            if _ai._config.replay_optimizer and _ai._inner_call_records:
                inner_replay = _ai._build_inner_replay_plan(
                    opt_obj, _ai._inner_call_records,
                )
                if _ai._config.verbose:
                    n_calls = len(inner_replay.calls)
                    step_attrs = inner_replay.step_attr_names
                    _ai.logger.info(
                        f"Inner fn replay plan: {n_calls} calls, "
                        f"step attrs: {step_attrs}"
                    )
            _ai._inner_call_records.clear()

            _ai._optimizer_captured[opt_id] = {
                "source": "inner_compiled",
                "uses_inner_compiled": True,
                "inner_replay": inner_replay,
            }
            return result

        return _ai._do_optimizer_capture(
            opt_obj, step_fn=None, step_args=args, step_kwargs=kwargs,
        )

    _auto_capture_step._torch_graph_wrapped = True
    optimizer.step = _bind_step(_auto_capture_step, optimizer)
    _ai._patched_optimizer_instances[opt_id] = {
        "obj": opt_ref,
        "original_step": orig_callable,
        "original_is_bound": orig_is_bound,
    }


@_capture_entry
def _do_optimizer_capture(
    optimizer,
    step_fn: Callable | None = None,
    step_args: tuple = (),
    step_kwargs: dict | None = None,
    param_name_map: dict[int, str] | None = None,
):
    from torch_graph.export import capture_optimizer_aten, export_aten_program

    _ai = _ai_mod()
    if step_kwargs is None:
        step_kwargs = {}

    opt_name = type(optimizer).__name__
    cache_key = _optimizer_cache_key(optimizer, step_fn=step_fn)
    cache_path = _ai._cache_path(cache_key)
    opt_id = id(optimizer)

    if cache_path.exists() and not _ai._config.force_recapture:
        if _ai._config.verbose:
            tag = " (user-modified)" if _ai._has_user_modified(cache_path) else ""
            _ai.logger.info(f"Optimizer{tag} aten cached: {cache_path}")

        replay_info = None
        if _ai._config.replay_optimizer:
            replay_info = _ai._load_optimizer_replay(optimizer, cache_path)

        _ai._optimizer_captured[opt_id] = {
            "cache_path": str(cache_path),
            "source": "cached",
            "replay": replay_info,
        }
        _track_optimizer_weakref(optimizer, opt_id)
        # A cache load still needs the step to run.
        original_step = _bind_original_step(optimizer) or optimizer.step
        if step_fn is not None:
            return step_fn()
        return original_step(*step_args, **step_kwargs)

    if _ai._config.verbose:
        _ai.logger.info(f"Capturing optimizer aten for {opt_name}...")

    resolved_param_name_map = dict(param_name_map or {})
    if hasattr(optimizer, "param_groups"):
        for group_idx, group in enumerate(optimizer.param_groups):
            for group_param_idx, p in enumerate(group["params"]):
                resolved_param_name_map.setdefault(
                    id(p),
                    f"group{group_idx}.param{group_param_idx}",
                )

    # Restore the original step during capture to avoid recursion.
    saved_wrapped_step = optimizer.step
    original_step = _bind_original_step(optimizer)
    was_wrapped = original_step is not None
    if was_wrapped:
        optimizer.step = original_step
    else:
        original_step = optimizer.step
    # Forward args/kwargs (LBFGS(closure)).
    actual_step_fn = step_fn if step_fn is not None else (
        (lambda: original_step(*step_args, **step_kwargs))
        if (step_args or step_kwargs) else None
    )
    # Replay needs real tensors to freeze unknown slots.
    need_real_tensors = _ai._config.record_real_tensors or _ai._config.replay_optimizer
    try:
        with _ai._real_torch_compile_ctx():
            opt_capture = capture_optimizer_aten(
                optimizer,
                record_real_tensors=need_real_tensors,
                param_name_map=resolved_param_name_map,
                step_fn=actual_step_fn,
            )
    finally:
        if was_wrapped:
            optimizer.step = saved_wrapped_step

    if not opt_capture.forward_graphs:
        _ai.logger.warning(f"Optimizer capture produced no graphs for {opt_name}")
        _ai._optimizer_captured[opt_id] = {"source": "failed"}
        _track_optimizer_weakref(optimizer, opt_id)
        return getattr(opt_capture, "step_result", None)

    cache_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # The .pt is for inspection only; without recorded tensors it would hold random stand-ins.
    export_aten_program(
        opt_capture, str(cache_path),
        include_test_harness=False,
        skip_pt=_ai._config.skip_pt or not need_real_tensors,
        skip_weight_stubs=True,
    )

    gm = opt_capture.forward_graphs[0].graph_module
    n_nodes = len(list(gm.graph.nodes))
    if _ai._config.verbose:
        _ai.logger.info(f"Saved optimizer aten ({n_nodes} nodes): {cache_path}")

    slot_info = (
        opt_capture.optimizer_slot_info[0]
        if opt_capture.optimizer_slot_info
        else []
    )

    # AdamW creates its state inside the compiled first step, so the pre-capture catalog misses it.
    real_inputs = getattr(opt_capture, "forward_real_inputs", None)
    input_ptrs = getattr(opt_capture, "_optimizer_input_ptrs", None)
    if slot_info and hasattr(optimizer, "param_groups"):
        _ai._enrich_unknown_slots(slot_info, optimizer, input_ptrs)

    # optimizer.step() returns None: every FX output is a mutation.
    num_outputs = _count_fx_outputs(gm)
    mutated_slot_indices = _ai._detect_mutated_slots(slot_info, num_outputs)

    serializable_slot_info = [
        {k: v for k, v in info.items() if k != "_frozen_value"}
        for info in slot_info
    ]

    _ai._write_meta(cache_path, {
        "function": f"{opt_name}.step",
        "cache_key": cache_key,
        "optimizer_class": opt_name,
        "node_count": n_nodes,
        "mutated_slot_indices": mutated_slot_indices,
        "slot_info": serializable_slot_info,
    })

    _ai._save_capture_artifacts(
        opt_capture, cache_path, "optimizer", require_h5_functions=True,
    )

    replay_info = None
    if _ai._config.replay_optimizer and slot_info:
        for i, info in enumerate(slot_info):
            if info.get("role") == "unknown":
                if real_inputs and i < len(real_inputs):
                    val = real_inputs[i]
                    if isinstance(val, torch.Tensor):
                        info["_frozen_value"] = val.clone().detach()
                    else:
                        info["_frozen_value"] = val
                    if _ai._config.verbose:
                        _ai.logger.info(
                            f"Optimizer replay: freezing unknown slot {i} "
                            f"(shape={val.shape if isinstance(val, torch.Tensor) else 'scalar'})"
                        )

        replay_info = _ai._build_optimizer_replay(
            optimizer, gm.forward, slot_info, mutated_slot_indices,
        )
        if _ai._config.verbose:
            _ai.logger.info(
                f"Optimizer replay enabled: {len(slot_info)} slots, "
                f"{len(mutated_slot_indices)} mutations"
            )

    _ai._optimizer_captured[opt_id] = {
        "cache_path": str(cache_path),
        "source": "captured",
        "replay": replay_info,
    }

    _track_optimizer_weakref(optimizer, opt_id)
    _ai._installed[opt_id] = _ai._InstalledEntry(
        name=f"{opt_name}.step",
        kind="optimizer",
        cache_path=str(cache_path),
        source="captured" if replay_info is None else "replay",
    )
    return getattr(opt_capture, "step_result", None)


def _patched_optimizer_init(self, *args, **kwargs):
    _ai = _ai_mod()
    # Read once, so an unpatch() on another thread cannot turn the call below into None(...).
    real_init = _ai._real_optimizer_init
    if real_init is None:
        # Unpatched, but a subclass or wrapper kept this binding: run the original __init__ and
        # leave the optimizer's step alone.
        orig = getattr(_patched_optimizer_init, "_torch_graph_original", None)
        if orig is None:
            raise RuntimeError("torch.optim.Optimizer.__init__ original binding was lost")
        orig(self, *args, **kwargs)
        return
    real_init(self, *args, **kwargs)
    _ai._wrap_optimizer_step(self)


def _patch_optimizer():
    _ai = _ai_mod()
    if _ai._real_optimizer_init is not None:
        return
    orig_init = getattr(torch.optim.Optimizer.__init__, "_torch_graph_original", torch.optim.Optimizer.__init__)
    _ai._real_optimizer_init = orig_init
    _patched_optimizer_init._torch_graph_original = orig_init
    torch.optim.Optimizer.__init__ = _patched_optimizer_init


def _unpatch_optimizer():
    _ai = _ai_mod()
    orig_init = _ai._real_optimizer_init or getattr(torch.optim.Optimizer.__init__, "_torch_graph_original", None)
    if orig_init is not None:
        torch.optim.Optimizer.__init__ = orig_init
        _ai._real_optimizer_init = None
    for info in list(_ai._patched_optimizer_instances.values()) + list(_ai._registered_optimizers.values()):
        ref_or_opt = info.get("obj")
        opt = ref_or_opt() if isinstance(ref_or_opt, weakref.ReferenceType) else ref_or_opt
        if opt is None or "original_step" not in info:
            continue
        orig = info["original_step"]
        if info.get("original_is_bound"):
            orig = types.MethodType(orig, opt)
        opt.step = orig
    _ai._patched_optimizer_instances.clear()
    _ai._registered_optimizers.clear()
    # _optimizer_refs stays until reset(): its callbacks drop a dead optimizer's _optimizer_captured
    # entry, which a new optimizer at the same id would otherwise replay.
