"""Drop-in replacement for torch.compile using captured aten graphs: install(model, aten_module) swaps
the model's forward/backward for the hand-editable aten graphs torch_graph.export wrote, and
install_optimizer_step does the same for a compiled optimizer step."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import functools
import ast
import inspect
import logging
import operator
import re
import sys
import textwrap
import types
from typing import Any, Callable

import torch
import torch.nn as nn

from torch_graph._utils import _CaptureScope
from torch_graph._utils import param_slot_identifier as _param_slot_identifier

logger = logging.getLogger("torch_graph")

_MISSING_USER_INPUT = object()


def _parse_param_paths(aten_module) -> list[str]:
    """Forward param name -> nn.Module path, from the aten module docstring's "Parameter mapping:"
    section."""
    try:
        src = inspect.getsource(aten_module)
    except (TypeError, OSError):
        src = ''

    if not src and hasattr(aten_module, '__file__'):
        try:
            with open(aten_module.__file__) as f:
                src = f.read()
        except Exception as e:
            logger.debug("Failed to read aten module source from %s: %s", aten_module.__file__, e)

    param_paths = []

    in_param_section = False
    for line in src.split('\n'):
        stripped = line.strip()
        if 'Parameter mapping:' in stripped:
            in_param_section = True
            continue
        if in_param_section:
            if stripped.startswith('"""') or stripped.startswith("'''"):
                break
            if not stripped or stripped.startswith('#'):
                continue
            m = re.match(r'\s*\S+\s+→\s+self\.(\S+)\s+', line)
            if m:
                param_paths.append(m.group(1))
                continue
            m = re.match(r'\s*self\.(\S+)\s+\[', line)
            if m:
                param_paths.append(m.group(1))
                continue

    return param_paths


@functools.lru_cache(maxsize=512)
def _path_getter(path: str) -> Callable[[Any], Any]:
    return operator.attrgetter(path)


def _split_parent_attr(path: str) -> tuple[str, str]:
    parent_path, _, attr = path.rpartition('.')
    if not attr:
        return '', path
    return parent_path, attr


def _resolve_param(model: nn.Module, path: str) -> torch.Tensor:
    return _path_getter(path)(model)


def _make_live_attr_getter(model: nn.Module, path: str) -> Callable[[], Any]:
    parent_path, attr = _split_parent_attr(path)
    if not parent_path:
        return lambda model=model, attr=attr: getattr(model, attr)

    parent_getter = _path_getter(parent_path)
    return lambda model=model, parent_getter=parent_getter, attr=attr: getattr(
        parent_getter(model), attr
    )


def _set_live_attr(owner: Any, attr: str, value: Any) -> None:
    """In-place copy_ first so external references (optimizer param groups) stay valid; setattr
    when shapes differ."""
    current = getattr(owner, attr)
    if isinstance(current, torch.Tensor) and isinstance(value, torch.Tensor):
        try:
            with torch.no_grad():
                current.copy_(value)
            return
        except Exception:
            pass  # shape mismatch — fall through to setattr
    setattr(owner, attr, value)


def _make_buffer_writer(model: nn.Module, path: str) -> Callable[[Any], None]:
    parent_path, attr = _split_parent_attr(path)
    if not parent_path:
        return lambda value, model=model, attr=attr: _set_live_attr(model, attr, value)

    parent_getter = _path_getter(parent_path)
    return lambda value, model=model, parent_getter=parent_getter, attr=attr: _set_live_attr(
        parent_getter(model), attr, value
    )


def _iter_forward_params(forward: Callable):
    return (
        p for p in inspect.signature(forward).parameters.values()
        if p.name != 'self' and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    )


def _extract_forward_arg_names(forward: Callable) -> list[str]:
    return [p.name for p in _iter_forward_params(forward)]


def _extract_forward_defaults(forward: Callable) -> dict[str, Any]:
    return {
        p.name: p.default for p in _iter_forward_params(forward)
        if p.default != inspect.Parameter.empty
    }


def _extract_forward_return_names(forward: Callable) -> list[str] | None:
    try:
        src = inspect.getsource(forward)
    except (TypeError, OSError):
        return None
    try:
        tree = ast.parse(textwrap.dedent(src))
    except SyntaxError:
        return None

    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None:
        return None

    returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    if not returns:
        return None
    value = returns[-1].value
    if isinstance(value, ast.Name):
        return [value.id]
    if not isinstance(value, (ast.Tuple, ast.List)):
        return None

    names: list[str] = []
    for elt in value.elts:
        if isinstance(elt, ast.Name):
            names.append(elt.id)
        else:
            return None
    return names


def _normalize_user_inputs(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    orig_param_names: list[str],
) -> tuple[Any, ...]:
    if orig_param_names:
        ordered: list[Any] = [_MISSING_USER_INPUT] * len(orig_param_names)
        extras: list[Any] = []
        for i, value in enumerate(args):
            if i < len(ordered):
                ordered[i] = value
            else:
                extras.append(value)
        if kwargs:
            remaining = dict(kwargs)
            for i, name in enumerate(orig_param_names):
                if name in remaining:
                    ordered[i] = remaining.pop(name)
            extras.extend(remaining.values())
        last_present = -1
        for i, value in enumerate(ordered):
            if value is not _MISSING_USER_INPUT:
                last_present = i
        if last_present >= 0:
            return tuple(ordered[:last_present + 1] + extras)
        if extras:
            return tuple(extras)
        return args
    if kwargs:
        return args + tuple(kwargs.values())
    return args


def _fill_default_user_inputs(
    user_inputs: tuple[Any, ...],
    orig_param_names: list[str],
    orig_defaults: dict[str, Any],
    min_user_inputs: int,
) -> tuple[Any, ...]:
    has_missing = any(v is _MISSING_USER_INPUT for v in user_inputs)
    if (len(user_inputs) >= min_user_inputs and not has_missing) or not orig_defaults:
        return user_inputs

    ordered = list(user_inputs)
    target_len = max(min_user_inputs, len(ordered))
    for i, name in enumerate(orig_param_names):
        if i >= target_len:
            break
        if i >= len(ordered):
            if name not in orig_defaults:
                break
            ordered.append(orig_defaults[name])
            continue
        if ordered[i] is _MISSING_USER_INPUT:
            if name not in orig_defaults:
                break
            ordered[i] = orig_defaults[name]
    return tuple(ordered)


class _SymIntSpec:
    """A SymInt slot whose value comes from a tensor's shape at runtime, not a frozen capture
    value."""
    __slots__ = ('dim_idx', 'tensor_user_idx')

    def __init__(self, tensor_user_idx: int, dim_idx: int):
        self.tensor_user_idx = tensor_user_idx
        self.dim_idx = dim_idx


def _detect_symint_slots(
    fw_param_names: list[str],
    aten_forward: Callable,
    param_paths: list[str],
) -> dict[str, tuple[str, int]]:
    """SymInt param -> (tensor param, dim): each maps to the first symbolic dim of the nearest
    following tensor, since aot_autograd places a SymInt just before the tensor it describes."""
    sig = inspect.signature(aten_forward)
    param_underscores = {
        slot
        for path in param_paths
        for slot in (path.replace('.', '_'), _param_slot_identifier(path))
    }

    annotations: dict[str, str] = {}
    symint_candidates: list[str] = []
    for p in sig.parameters.values():
        if p.annotation != inspect.Parameter.empty:
            annotations[p.name] = str(p.annotation).strip('"\'')
        elif p.name not in param_underscores:
            symint_candidates.append(p.name)

    if not symint_candidates:
        return {}

    symint_map: dict[str, tuple[str, int]] = {}

    # When several SymInts precede one tensor they map to successive symbolic
    # dims (two SymInts before a [s33, s50, 32] tensor -> s33 dim 0, s50 dim 1).
    claimed_dims: set[tuple[str, int]] = set()  # (tensor_name, dim_idx)

    for si_name in symint_candidates:
        si_pos = fw_param_names.index(si_name)
        for tensor_name, ann in annotations.items():
            tensor_pos = fw_param_names.index(tensor_name) if tensor_name in fw_param_names else -1
            if tensor_pos <= si_pos:
                continue
            m = re.match(r'\w+\[(.*)\]', ann)
            if not m:
                continue
            dims = [d.strip() for d in m.group(1).split(',')]
            for dim_idx, dim in enumerate(dims):
                if dim and not dim.isdigit() and (tensor_name, dim_idx) not in claimed_dims:
                    symint_map[si_name] = (tensor_name, dim_idx)
                    claimed_dims.add((tensor_name, dim_idx))
                    break
            if si_name in symint_map:
                break

    return symint_map


def _build_slot_specs(
    model: nn.Module,
    fw_param_names: list[str],
    param_paths: list[str],
    symint_map: dict[str, tuple[str, int]] | None = None,
) -> tuple[list[int | Callable[[], Any] | _SymIntSpec], int]:
    # Two keys per path: the legacy '.'->'_' spelling (older cached files) and the codegen identifier
    # (nn.Sequential's "0.weight" -> "p_0_weight").
    param_path_to_underscore = {path.replace('.', '_'): path for path in param_paths}
    for path in param_paths:
        param_path_to_underscore.setdefault(_param_slot_identifier(path), path)
    symint_map = symint_map or {}

    # First pass: a param/buffer becomes a live accessor, a user input an args index, a SymInt None
    # (resolved below, once the user indices exist).
    slot_specs: list[int | Callable[[], Any] | _SymIntSpec] = []
    next_user_idx = 0
    for name in fw_param_names:
        path = param_path_to_underscore.get(name)
        if path is not None:
            slot_specs.append(_make_live_attr_getter(model, path))
        elif name in symint_map:
            slot_specs.append(None)  # placeholder, filled in second pass
        else:
            slot_specs.append(next_user_idx)
            next_user_idx += 1

    name_to_user_idx: dict[str, int] = {}
    for i, name in enumerate(fw_param_names):
        spec = slot_specs[i]
        if isinstance(spec, int):
            name_to_user_idx[name] = spec

    for i, name in enumerate(fw_param_names):
        if slot_specs[i] is not None:
            continue  # already resolved (param getter or user input)
        tensor_name, dim_idx = symint_map[name]
        tensor_user_idx = name_to_user_idx.get(tensor_name)
        if tensor_user_idx is not None:
            slot_specs[i] = _SymIntSpec(tensor_user_idx, dim_idx)
        else:
            # The SymInt's tensor is a model param: treat the SymInt as a user input.
            slot_specs[i] = next_user_idx
            next_user_idx += 1

    return slot_specs, next_user_idx


def _scalar_slot_dtypes(aten_forward: Callable) -> list[torch.dtype | None]:
    """dynamo lifts unspecialized Python scalars into 0-d tensor placeholders; replay must wrap the
    raw scalar back in the annotated dtype."""
    dtypes: list[torch.dtype | None] = []
    for p in inspect.signature(aten_forward).parameters.values():
        dt = None
        if p.annotation != inspect.Parameter.empty:
            m = re.match(r'(\w+)\[\s*\]$', str(p.annotation).strip('"\''))
            if m:
                cand = getattr(torch, m.group(1), None)
                if isinstance(cand, torch.dtype):
                    dt = cand
        dtypes.append(dt)
    return dtypes


def _trim_saved_to_expected(saved, expected_bw_saved: int):
    """Keep the trailing expected_bw_saved entries: the saved block ends the forward outputs, and
    surplus front entries are extra user outputs dynamo lifted (module-level caches). Keeping
    the front mis-wired backward."""
    if expected_bw_saved <= 0:
        return saved[:0]
    if len(saved) <= expected_bw_saved:
        return saved
    return saved[len(saved) - expected_bw_saved:]


def _assemble_inputs(
    user_inputs: tuple[Any, ...],
    slot_specs: list[int | Callable[[], Any] | _SymIntSpec],
    min_user_inputs: int,
    scalar_dtypes: list[torch.dtype | None] | None = None,
) -> list[Any]:
    if len(user_inputs) < min_user_inputs:
        raise RuntimeError(
            f"Not enough user inputs: expected at least {min_user_inputs}, got {len(user_inputs)}"
        )

    result = []
    for j, spec in enumerate(slot_specs):
        if isinstance(spec, int):
            value = user_inputs[spec]
            if value is _MISSING_USER_INPUT:
                raise RuntimeError(
                    f"Missing required user input at original position {spec}"
                )
            if (
                scalar_dtypes is not None
                and j < len(scalar_dtypes)
                and scalar_dtypes[j] is not None
                and isinstance(value, (bool, int, float))
            ):
                # Wrap a Python scalar as dynamo's runtime wrapper does for lifted scalars.
                value = torch.scalar_tensor(value, dtype=scalar_dtypes[j])
            result.append(value)
        elif isinstance(spec, _SymIntSpec):
            if user_inputs[spec.tensor_user_idx] is _MISSING_USER_INPUT:
                raise RuntimeError(
                    "Missing required tensor input for SymInt at original "
                    f"position {spec.tensor_user_idx}"
                )
            result.append(user_inputs[spec.tensor_user_idx].shape[spec.dim_idx])
        else:
            result.append(spec())
    return result


def _validate_shapes(model: nn.Module, param_paths: list[str],
                     aten_forward: Callable, label: str = "model") -> None:
    """By name (fc1.weight -> fc1_weight), not position: aot_autograd may interleave user inputs."""
    sig = inspect.signature(aten_forward)
    ann_map = {
        p.name: str(p.annotation).strip('"\'')
        for p in sig.parameters.values()
        if p.annotation != inspect.Parameter.empty
    }
    errors = []
    for path in param_paths:
        ann_str = ann_map.get(path.replace('.', '_')) or ann_map.get(_param_slot_identifier(path))
        if ann_str is None:
            continue
        m = re.match(r'(\w+)\[([\d,\s]+)\]', ann_str)
        if m:
            expected = tuple(int(x.strip()) for x in m.group(2).split(','))
            actual = tuple(_resolve_param(model, path).shape)
            if expected != actual:
                errors.append(f"  {path}: expected shape {list(expected)}, got {list(actual)}")
    if errors:
        raise ValueError(f"Shape mismatch in {label} install:\n" + "\n".join(errors))


# The original flex_attention callable to restore, and the compiled one that marks it patched.
_flex_attention_orig: Callable | None = None
_flex_attention_compiled: Callable | None = None


def _install_compiled_flex_attention() -> Callable:
    """Swap the flex_attention HOP for a torch.compile'd one (one fused kernel; other aten ops stay
    eager). Idempotent; the cleanup restores the original."""
    global _flex_attention_orig, _flex_attention_compiled

    if _flex_attention_compiled is not None:
        # The first install's cleanup does the restore.
        return lambda: None

    _flex_attention_orig = torch.ops.higher_order.flex_attention
    _ai = sys.modules.get('torch_graph.auto_install')
    _compile_fn = getattr(_ai, '_real_torch_compile', None) or torch.compile
    _flex_attention_compiled = _compile_fn(_flex_attention_orig, dynamic=False)
    torch.ops.higher_order.flex_attention = _flex_attention_compiled

    return _restore_flex_attention


def _restore_flex_attention() -> None:
    global _flex_attention_orig, _flex_attention_compiled
    if _flex_attention_orig is None:
        return
    # Restore only if the binding is still ours.
    if torch.ops.higher_order.flex_attention is _flex_attention_compiled:
        torch.ops.higher_order.flex_attention = _flex_attention_orig
    _flex_attention_orig = None
    _flex_attention_compiled = None


def build_aten_forward(
    model: nn.Module,
    aten_module: types.ModuleType,
    *,
    param_paths: list[str] | None = None,
    orig_forward_params: list[str] | None = None,
    num_real_outputs: int = 1,
    num_mutations: int = 0,
    mutated_buffers: list[str] | None = None,
    validate: bool = True,
    user_input_order: list[int | None] | None = None,
    lifted_consts: dict[int, torch.Tensor] | None = None,
    compile: bool = False,
    hop_direct: bool = False,
    compile_hop: bool = False,
) -> Callable:
    """Build an aten forward callable (live params, autograd.Function backward) without modifying
    model.forward; compile=True wraps fw/bw in inductor."""
    aten_forward = aten_module.forward
    aten_backward = getattr(aten_module, 'backward', None)

    if compile:
        # A patched torch.compile would re-capture instead of fusing: use the saved real compile.
        _ai = sys.modules.get('torch_graph.auto_install')
        _compile_fn = getattr(_ai, '_real_torch_compile', None) or torch.compile
        aten_forward = _compile_fn(aten_forward, backend="inductor")
        if aten_backward is not None:
            aten_backward = _compile_fn(aten_backward, backend="inductor")
    _mutated_buffers = mutated_buffers or []

    if param_paths is None:
        param_paths = _parse_param_paths(aten_module)

    if not param_paths:
        raise ValueError(
            "Could not determine parameter paths from aten module. "
            "Pass param_paths= explicitly."
        )

    if validate:
        _validate_shapes(model, param_paths, aten_forward, label=type(model).__name__)

    sig = inspect.signature(aten_forward)
    fw_param_names = list(sig.parameters.keys())
    symint_map = _detect_symint_slots(fw_param_names, aten_forward, param_paths)
    slot_specs, min_user_inputs = _build_slot_specs(model, fw_param_names, param_paths, symint_map)
    scalar_dtypes = _scalar_slot_dtypes(aten_forward)
    buffer_writers = [_make_buffer_writer(model, path) for path in _mutated_buffers]

    if orig_forward_params is None:
        orig_forward_params = _extract_forward_arg_names(model.forward)
    orig_forward_defaults = _extract_forward_defaults(model.forward)

    # Remap user indices: aot_autograd may reorder user inputs, and non-tensor args are baked in as
    # constants. user_input_order has one entry per non-param slot (int call position, or None for a
    # SymInt); walk tensor and SymInt slots in lockstep, or a SymInt shifts a tensor onto a constant.
    if user_input_order:
        _uid = 0
        _seq_to_pos: dict[int, int] = {}  # pre-remap user idx → call position
        _const_seq_idxs: set[int] = set()  # pre-remap user idxs bound as consts
        for j, spec in enumerate(slot_specs):
            if isinstance(spec, _SymIntSpec):
                _uid += 1  # SymInt slot consumes its (None) entry
            elif isinstance(spec, int):
                if _uid < len(user_input_order):
                    mapped_idx = user_input_order[_uid]
                    if mapped_idx == "const":
                        # A lifted module-global tensor: bind the capture-time snapshot (no user-arg position).
                        if not lifted_consts or _uid not in lifted_consts:
                            raise RuntimeError(
                                f"aten forward slot {j} is a lifted-constant "
                                f"input (uid {_uid}) but no snapshot was "
                                "provided — re-capture with "
                                "force_recapture=True to regenerate the "
                                "_consts.pt sidecar."
                            )
                        _const_seq_idxs.add(spec)
                        slot_specs[j] = (lambda _t=lifted_consts[_uid]: _t)
                    elif isinstance(mapped_idx, int):
                        _seq_to_pos[spec] = mapped_idx
                        slot_specs[j] = mapped_idx
                _uid += 1
        # Retarget SymInt slots from the pre-remap user index to the tensor's call position.
        for spec in slot_specs:
            if isinstance(spec, _SymIntSpec):
                if spec.tensor_user_idx in _const_seq_idxs:
                    # A lifted-constant tensor has no user-arg position; a stale index reads another dim.
                    raise NotImplementedError(
                        "A SymInt input derives its value from a "
                        "lifted-constant tensor slot; this combination is "
                        "not supported. Re-capture with static shapes "
                        "(dynamic=False) or pass the tensor explicitly."
                    )
                spec.tensor_user_idx = _seq_to_pos.get(
                    spec.tensor_user_idx, spec.tensor_user_idx
                )
        user_indices: list[int] = []
        for spec in slot_specs:
            if isinstance(spec, int):
                user_indices.append(spec)
            elif isinstance(spec, _SymIntSpec):
                user_indices.append(spec.tensor_user_idx)
        min_user_inputs = max(user_indices) + 1 if user_indices else 0

    # With higher-order ops, bypass the _AtenGraph autograd.Function: the HOPs dispatch their own
    # autograd. hop_direct is the eager fallback (flex_attention's O(T^2) sdpa_dense); compile_hop
    # swaps in a compiled flex_attention.
    if hop_direct or compile_hop:
        if num_mutations or _mutated_buffers:
            raise NotImplementedError(
                "HOP direct install does not support functionalized model "
                "buffer mutations yet. Refusing to run because mutation "
                f"metadata is present (num_mutations={num_mutations}, "
                f"mutated_buffers={_mutated_buffers})."
            )
        _orig_params = orig_forward_params
        if _orig_params is None:
            _orig_params = _extract_forward_arg_names(model.forward)

        _hop_cleanup: Callable | None = None
        if compile_hop:
            _hop_cleanup = _install_compiled_flex_attention()

        def aten_fwd_hop(*args, **kwargs):
            user_inputs = _normalize_user_inputs(args, kwargs, _orig_params)
            user_inputs = _fill_default_user_inputs(
                user_inputs, _orig_params, orig_forward_defaults, min_user_inputs
            )
            all_inputs = _assemble_inputs(
                user_inputs, slot_specs, min_user_inputs, scalar_dtypes
            )
            result = aten_forward(*all_inputs)

            if not isinstance(result, tuple):
                return result

            # Supported HOP direct layouts have no functionalized model-buffer
            # mutations, so the real outputs start at tuple position 0.
            if num_real_outputs == 1:
                return result[0]
            return result[:num_real_outputs]

        # Attach the cleanup, or the compiled binding leaks across the whole process.
        if _hop_cleanup is not None:
            aten_fwd_hop._hop_cleanup = _hop_cleanup

        return aten_fwd_hop

    # backward receives (saved..., grad_outputs...): num_saved = len(backward_params) - num_real_outputs.
    _expected_fw_len: int | None = None
    _expected_bw_saved: int | None = None
    _forward_return_names = _extract_forward_return_names(aten_forward)
    _bw_saved_param_names: list[str] | None = None
    if aten_backward is not None:
        _bw_sig = inspect.signature(aten_backward)
        # Only validate when backward has explicit named params (not *args).
        _bw_params = [
            p for p in _bw_sig.parameters.values()
            if p.name != "self"
            and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]
        if _bw_params:
            _num_saved = len(_bw_params) - num_real_outputs
            if _num_saved >= 0:
                _expected_fw_len = num_mutations + num_real_outputs + _num_saved
                _expected_bw_saved = _num_saved
                _bw_saved_param_names = [p.name for p in _bw_params[:_num_saved]]

    # Saved-name -> position, matched once across the full saved range (last occurrence wins):
    # aot_autograd moves SymInts to the front of the backward signature, so saved_names.index
    # truncated dynamic-shape saves.
    _bw_name_idx: list[int] | None = None
    if _bw_saved_param_names is not None and _forward_return_names is not None:
        _saved_names = _forward_return_names[num_mutations + num_real_outputs:]
        _last_idx = {name: i for i, name in enumerate(_saved_names)}
        if all(name in _last_idx for name in _bw_saved_param_names):
            _bw_name_idx = [_last_idx[name] for name in _bw_saved_param_names]

    class _AtenGraph(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *all_inputs):
            result = aten_forward(*all_inputs)
            if isinstance(result, tuple):
                if (
                    _expected_fw_len is not None
                    and len(result) != _expected_fw_len
                    and _forward_return_names is None
                ):
                    _n_saved = _expected_fw_len - num_mutations - num_real_outputs
                    raise RuntimeError(
                        f"Aten forward returned {len(result)} values but expected "
                        f"{_expected_fw_len} (num_mutations={num_mutations} + "
                        f"num_real_outputs={num_real_outputs} + "
                        f"saved_for_backward={_n_saved}). "
                        f"Did you edit the forward return statement?"
                    )
                # Forward output layout (aot_autograd): [buffer_mutations..., real_outputs..., saved...]. Buffer
                # mutations (BatchNorm running stats) must be written back.
                if len(result) < num_mutations + num_real_outputs:
                    raise RuntimeError(
                        f"Forward output has {len(result)} values but expected at least "
                        f"{num_mutations + num_real_outputs} "
                        f"(num_mutations={num_mutations} + "
                        f"num_real_outputs={num_real_outputs}). "
                        f"The forward output layout "
                        f"[mutations..., real_outputs..., saved_for_bw...] is wrong."
                    )
                mut_vals = result[:num_mutations]
                real_out = result[num_mutations:num_mutations + num_real_outputs]
                saved = result[num_mutations + num_real_outputs:]
                if (
                    _bw_saved_param_names is not None
                    and _forward_return_names is not None
                    and len(_forward_return_names) == len(result)
                ):
                    if _bw_name_idx is not None:
                        saved = [saved[i] for i in _bw_name_idx]
                    elif _expected_bw_saved is not None:
                        # aot_autograd renames backward intermediates: fall through to the positional reorder below.
                        saved = _trim_saved_to_expected(
                            saved, _expected_bw_saved)
                elif _expected_bw_saved is not None:
                    saved = _trim_saved_to_expected(saved, _expected_bw_saved)

                for write_buffer, val in zip(buffer_writers, mut_vals):
                    write_buffer(val)

                # ctx.save_for_backward only accepts tensors.
                # Non-tensor saved values (SymInts) are stored separately.
                tensor_saved = []
                non_tensor_saved = {}
                for i, v in enumerate(saved):
                    if isinstance(v, torch.Tensor):
                        tensor_saved.append(v)
                    else:
                        non_tensor_saved[i] = v
                ctx.save_for_backward(*tensor_saved)
                ctx._non_tensor_saved = non_tensor_saved
                ctx._num_saved = len(saved)
                return real_out[0] if num_real_outputs == 1 else real_out
            ctx._num_saved = 0
            ctx._non_tensor_saved = {}
            return result

        @staticmethod
        def backward(ctx, *grad_outputs):
            if aten_backward is None:
                raise RuntimeError("No backward() function in aten module")

            # Re-interleave tensors and non-tensors into their original positions.
            tensors = list(ctx.saved_tensors)
            saved = []
            t_idx = 0
            for i in range(ctx._num_saved):
                if i in ctx._non_tensor_saved:
                    saved.append(ctx._non_tensor_saved[i])
                else:
                    saved.append(tensors[t_idx])
                    t_idx += 1

            # aten backward expects (non_tensors..., tensors..., tangents...): aot_autograd places SymInts
            # before all tensor saved values.
            if ctx._non_tensor_saved:
                non_tensors = [saved[i] for i in sorted(ctx._non_tensor_saved)]
                tensors_only = [v for v in saved if isinstance(v, torch.Tensor)]
                saved = non_tensors + tensors_only

            if _expected_bw_saved is not None:
                if len(saved) != _expected_bw_saved:
                    raise RuntimeError(
                        f"Backward saved tensor count mismatch: got {len(saved)} saved values "
                        f"but aten_backward expects {_expected_bw_saved} "
                        f"(backward has {_expected_bw_saved + num_real_outputs} params, "
                        f"num_real_outputs={num_real_outputs}). "
                        f"Forward may have returned the wrong number of saved values."
                    )
                if ctx._non_tensor_saved:
                    _n_non = len(ctx._non_tensor_saved)
                    for _k in range(_n_non):
                        if isinstance(saved[_k], torch.Tensor):
                            raise RuntimeError(
                                f"Backward saved value reordering error: position {_k} should be "
                                f"a non-tensor (SymInt/int) but got Tensor. "
                                f"Expected {_n_non} non-tensors followed by "
                                f"{len(saved) - _n_non} tensors."
                            )
                    for _k in range(_n_non, len(saved)):
                        if not isinstance(saved[_k], torch.Tensor):
                            raise RuntimeError(
                                f"Backward saved value reordering error: position {_k} should be "
                                f"a Tensor but got {type(saved[_k]).__name__}. "
                                f"Expected {_n_non} non-tensors followed by "
                                f"{len(saved) - _n_non} tensors."
                            )

            bw_result = aten_backward(*saved, *grad_outputs)

            if not isinstance(bw_result, tuple):
                bw_result = (bw_result,)

            return bw_result

    _orig_params = orig_forward_params
    _orig_defaults = orig_forward_defaults

    def aten_fwd(*args, **kwargs):
        user_inputs = _normalize_user_inputs(args, kwargs, _orig_params)
        user_inputs = _fill_default_user_inputs(
            user_inputs, _orig_params, _orig_defaults, min_user_inputs
        )
        all_inputs = _assemble_inputs(
            user_inputs, slot_specs, min_user_inputs, scalar_dtypes
        )
        return _AtenGraph.apply(*all_inputs)

    return aten_fwd


_BINDING_ATTRIBUTES = ("forward", "_original_forward", "_aten_installed",
                       "_aten_param_paths", "_aten_module")
_MISSING_BINDING = object()


def _restore_binding(table, name, value):
    if value is _MISSING_BINDING:
        table.pop(name, None)
    else:
        table[name] = value


@contextmanager
def _install_transaction(model):
    """Restore namespace tables directly so a failing user __setattr__ cannot prevent rollback."""
    with _CaptureScope() as lease:
        rollback = lease.enter_context(ExitStack())
        for table in (vars(model), model._modules, model._parameters, model._buffers):
            for name in _BINDING_ATTRIBUTES:
                rollback.callback(_restore_binding, table, name,
                                  table.get(name, _MISSING_BINDING))
        yield rollback
        rollback.pop_all()


def install(
    model: nn.Module,
    aten_module: types.ModuleType,
    *,
    validate: bool = True,
    param_paths: list[str] | None = None,
    num_real_outputs: int = 1,
    num_mutations: int = 0,
    mutated_buffers: list[str] | None = None,
    user_input_order: list[int | None] | None = None,
    lifted_consts: dict[int, torch.Tensor] | None = None,
    compile: bool = False,
) -> None:
    """Replace model's forward/backward with captured aten graphs (compile=True: inductor-fused)."""
    with _install_transaction(model):
        if param_paths is None:
            param_paths = _parse_param_paths(aten_module)

        forward_fn = build_aten_forward(
            model, aten_module,
            param_paths=param_paths,
            num_real_outputs=num_real_outputs,
            num_mutations=num_mutations,
            mutated_buffers=mutated_buffers,
            user_input_order=user_input_order,
            lifted_consts=lifted_consts,
            validate=validate,
            compile=compile,
        )

        if not getattr(model, '_aten_installed', False):
            # Re-installing must not clobber _original_forward with the previous
            # aten forward — uninstall() could then never restore the original.
            model._original_forward = model.forward
        prev_cleanup = getattr(model.forward, "_hop_cleanup", None)
        model._aten_installed = True
        model._aten_param_paths = param_paths
        model._aten_module = aten_module
        # Publish the executable binding only after all metadata is staged.
        model.forward = forward_fn
        if callable(prev_cleanup) and prev_cleanup is not getattr(forward_fn, "_hop_cleanup", None):
            prev_cleanup()


def uninstall(model: nn.Module) -> None:
    """Restore the original forward method."""
    with _install_transaction(model):
        hop_cleanup = getattr(model.forward, "_hop_cleanup", None)
        if callable(hop_cleanup):
            hop_cleanup()
        if hasattr(model, '_original_forward'):
            model.forward = model._original_forward
            del model._original_forward
            model._aten_installed = False


def install_optimizer_step(
    target_fn: Callable,
    aten_fn: Callable,
    *,
    validate_shapes: bool = True,
) -> Callable:
    """Replace a @torch.compile'd optimizer step with an aten version; the caller patches the
    wrapper into its module."""
    def wrapper(*args, **kwargs):
        return aten_fn(*args, **kwargs)

    wrapper._original = target_fn
    wrapper._aten_fn = aten_fn
    return wrapper


def _resolve_mutated_buffers(model, primal_names, mutation_records, count, changed):
    from torch_graph._aot_mutation import (
        _exact_mutated_buffer_paths,
        _structural_mutated_buffer_paths,
    )

    buffer_set = set(dict(model.named_buffers(remove_duplicate=False)))
    exact = _exact_mutated_buffer_paths(primal_names, mutation_records, buffer_set)
    if exact is not None and len(exact) == count:
        return exact
    structural = _structural_mutated_buffer_paths(model, primal_names, count)
    order = [name for name in primal_names
             if isinstance(name, str) and name in buffer_set]
    if (len(structural) == count
            and order[:len(structural)] == structural
            and changed == [name for name in structural if name in set(changed)]):
        return structural
    raise RuntimeError(
        f"Cannot determine the exact identity of {count} functionalized buffer "
        "mutation(s): aot_autograd's per-input mutation flags were unavailable "
        "and the structural 'first N buffer primals' guess "
        f"({structural}) is unsafe — a read-only buffer may precede a mutated "
        f"buffer (buffer order: {order}, value-changed: {changed}). "
        "Mapping mutation outputs to the wrong buffer would silently corrupt "
        "a read-only buffer, so refusing to guess."
    )


def capture_and_install(
    model: nn.Module,
    sample_args: tuple,
    sample_kwargs: dict | None = None,
    *,
    loss_fn: Callable | None = None,
    validate: bool = True,
) -> None:
    """One-shot: capture aten graphs and install them immediately (for round-trip testing)."""
    from torch_graph.export import capture_aten_graphs
    from torch_graph._aot_mutation import _snapshot_buffers

    # Snapshot buffers before capture to find the mutated ones by value diff: counting the "first N
    # buffer primals" mis-attributes when a read-only buffer precedes a mutated one.
    buffer_snapshot = _snapshot_buffers(model)

    from torch_graph._aot_mutation import _collect_aot_mutated_input_indices

    with _collect_aot_mutated_input_indices() as _aot_mut_records:
        output, capture = capture_aten_graphs(
            model, *sample_args, run_backward=True, loss_fn=loss_fn,
            **(sample_kwargs or {}),
        )
    if not capture.forward_graphs:
        raise RuntimeError("No forward graphs captured")

    if len(capture.forward_graphs) > 1:
        # capture_and_install wires only fragment 0, which would silently be wrong for more.
        raise RuntimeError(
            f"capture_and_install does not support multi-fragment "
            f"captures (got {len(capture.forward_graphs)} forward "
            f"fragments — graph breaks split the model). Use "
            f"``capture_aten_graphs`` + ``export_aten_program`` for "
            f"the export path, which handles fragments. See "
            f"torchgraph/docs/SPEC_TORCH_GRAPH.md, \"Known weaknesses\", for "
            f"the full unsupported-feature list."
        )

    from torch_graph._aot_mutation import (
        _compute_num_mutations,
        _exact_aot_mutation_count,
        _find_changed_buffer_paths,
    )

    fw_gm = capture.forward_graphs[0].graph_module
    bw_gm = capture.backward_graphs[0].graph_module if capture.backward_graphs else None
    param_paths = [n for n in capture.primal_names if n is not None]

    def aten_forward(*args): return fw_gm(*args)
    def aten_backward(*args):
        if bw_gm is None: raise RuntimeError("No backward graph captured")
        return bw_gm(*args)

    # Input planning reads the callable signature, not the FX graph. Keep
    # the captured primal identities visible through the variadic adapter.
    aten_forward.__signature__ = inspect.Signature([
        inspect.Parameter(
            _param_slot_identifier(name) if name is not None else f"user_input_{i}",
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        for i, name in enumerate(capture.primal_names)
    ])
    if bw_gm is not None:
        aten_backward.__signature__ = inspect.signature(bw_gm.forward)

    # n_mutations is the structural result[:n_mutations] boundary; it must agree with the copy-back
    # writers or BatchNorm-style models are silently wrong.
    n_mutations = _compute_num_mutations(fw_gm, bw_gm)
    # aot's exact per-input count; the structural formula overcounts extra non-differentiable outputs.
    _exact_count = _exact_aot_mutation_count(capture.primal_names, _aot_mut_records)
    if _exact_count is not None and _exact_count != n_mutations:
        n_mutations = _exact_count
    # The value diff misses a no-op mutation (BatchNorm momentum=0); recover the full ordered set from
    # aot's per-input identity.
    mutated_buffers = _find_changed_buffer_paths(
        model, buffer_snapshot, capture.primal_names)
    if n_mutations > len(mutated_buffers):
        mutated_buffers = _resolve_mutated_buffers(
            model, capture.primal_names, _aot_mut_records,
            n_mutations, mutated_buffers,
        )

    mod = types.SimpleNamespace(forward=aten_forward, backward=aten_backward)
    install(model, mod, validate=validate, param_paths=param_paths,
            num_mutations=n_mutations, mutated_buffers=mutated_buffers)
