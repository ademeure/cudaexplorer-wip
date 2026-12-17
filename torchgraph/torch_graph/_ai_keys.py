"""Cache keys and variant dispatch keys for compiled models and functions."""

from __future__ import annotations

import hashlib
import inspect
import logging
import re
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

logger = logging.getLogger("torch_graph")


def _normalize_call_ref(ref: Any) -> tuple[str, Any]:
    if isinstance(ref, tuple):
        return ref
    if isinstance(ref, list) and len(ref) == 2:
        return (ref[0], ref[1])
    if isinstance(ref, int):
        return ("arg", ref)
    raise TypeError(f"Invalid call ref: {ref!r}")


def _call_ref_value(ref: Any, args: tuple, kwargs: dict) -> Any:
    kind, key = _normalize_call_ref(ref)
    if kind == "arg":
        return args[int(key)]
    if kind == "kwarg":
        return kwargs[key]
    raise TypeError(f"Unsupported call ref kind: {kind!r}")


def _copy_to_call_ref(ref: Any, args: tuple, kwargs: dict, value: Any) -> None:
    target = _call_ref_value(ref, args, kwargs)
    target.copy_(value)


def _model_cache_key(model: nn.Module) -> str:
    parts = [type(model).__qualname__]
    for name, p in model.named_parameters():
        parts.append(f"{name}:{list(p.shape)}:{p.dtype}")
    for name, b in model.named_buffers():
        parts.append(f"{name}:{list(b.shape)}:{b.dtype}")
    key_str = "|".join(parts)
    h = hashlib.sha256(key_str.encode()).hexdigest()[:12]
    return f"{type(model).__name__}_{h}"


def _model_forward_source_hash(model: nn.Module) -> str | None:
    """Best-effort hash of forward() source for every module class in a model.

    SCOPE (best-effort, by design): only ``cls.forward``'s own source lines
    (for every unique module class in the tree) plus ``torch.__version__``
    are hashed.  Edits to HELPER methods or free functions *called by*
    forward (``def _attn(self, ...)``, functional blocks, config-driven
    helpers) change captured semantics but NOT this hash — a stale cache
    will silently load.  The documented step after editing such helpers is
    clearing the cache (move ``.torch_graph_cache`` aside).  Conversely, any
    cosmetic edit (comment/whitespace) inside any module's forward changes
    the hash and recaptures all variants.  Whole-module-file hashing was
    deliberately rejected (over-invalidation on every unrelated edit).
    The hash covers forward BODIES only: a helper edit does not
    invalidate.
    """
    parts = [f"torch={getattr(torch, '__version__', 'unknown')}"]
    seen: set[type] = set()
    for module in model.modules():
        cls = type(module)
        if cls in seen:
            continue
        seen.add(cls)
        try:
            source = inspect.getsource(cls.forward)
        except (TypeError, OSError):
            continue
        parts.append(f"{cls.__module__}.{cls.__qualname__}:{source}")
    if len(parts) == 1:
        return None
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _fn_cache_key(fn: Callable) -> str:
    name = getattr(fn, '__qualname__', getattr(fn, '__name__', 'fn'))
    qualified_name = f"{getattr(fn, '__module__', '')}.{name}"
    try:
        src_file = inspect.getsourcefile(fn) or inspect.getfile(fn)
        src_lines, start_line = inspect.getsourcelines(fn)
        identity = (f"{Path(src_file).resolve()}:{start_line}\n"
                    + "".join(src_lines))
        src_hash = hashlib.sha256(identity.encode()).hexdigest()[:12]
    except (TypeError, OSError):
        src_hash = hashlib.sha256(qualified_name.encode()).hexdigest()[:12]
    safe_name = re.sub(r'[^\w]', '_', name)
    return f"{safe_name}_{src_hash}"


class _UnspecableArgError(TypeError):
    """An arg whose content cannot be fingerprinted. Default repr() is address-based (per-call
    recapture, wrong-variant replay on id reuse), so callers bypass the cache."""

    def __init__(self, type_name: str):
        super().__init__(
            f"Cannot build a stable variant-dispatch key for argument of type "
            f"{type_name!r} (no custom __repr__ and no spec'able attributes)"
        )
        self.type_name = type_name


def _variant_key(args: tuple, kwargs: dict, training: bool,
                 dynamic: bool = True,
                 value_keyed_ints: frozenset | None = None) -> tuple:
    """Dispatch key: arg count, non-None kwargs, train/eval, plus shapes unless dynamic. Ints in
    value_keyed_ints were baked by dynamo, so each value needs its own variant."""
    n_args = len(args)
    non_none_kw = frozenset(
        k for k, v in kwargs.items() if v is not None
    ) if kwargs else frozenset()
    if dynamic:
        vk = value_keyed_ints or frozenset()
        shape_spec: tuple = ()
        guard_spec = (
            tuple(
                _model_variant_arg_spec(
                    arg, dynamic, force_int_value=("arg", i) in vk
                )
                for i, arg in enumerate(args)
            ),
            tuple(
                sorted(
                    (name, _model_variant_arg_spec(
                        value, dynamic,
                        force_int_value=("kwarg", name) in vk,
                    ))
                    for name, value in (kwargs or {}).items()
                )
            ),
        )
    else:
        # Keep the existing static-shape digest input exactly (shapes, dtypes, devices, ranks, scalars).
        shape_spec = (
            tuple(_fn_variant_arg_spec(arg, dynamic) for arg in args),
            tuple(
                sorted(
                    (name, _fn_variant_arg_spec(value, dynamic))
                    for name, value in (kwargs or {}).items()
                )
            ),
        )
        guard_spec = ()
    return (n_args, non_none_kw, training, shape_spec, guard_spec)


def _canonical_scalar_value(arg: Any) -> Any:
    """NaN is never self-equal, so it keys as the string "nan"."""
    if isinstance(arg, float) and arg != arg:
        return "nan"
    return arg


def _object_content_spec(arg: Any, rec, _depth: int) -> tuple:
    """Spec an object by its custom repr, else by type plus every instance attribute (private ones
    too: they can steer baked branches)."""
    cls = type(arg)
    if cls.__repr__ is not object.__repr__:
        return ("object", cls.__qualname__, repr(arg))
    if _depth <= 0:
        raise _UnspecableArgError(cls.__qualname__)
    d = getattr(arg, "__dict__", None)
    if not isinstance(d, dict):
        raise _UnspecableArgError(cls.__qualname__)
    if len(d) > 64:
        raise _UnspecableArgError(cls.__qualname__)
    return (
        "object",
        cls.__qualname__,
        tuple(sorted(
            (str(k), rec(v, _depth - 1)) for k, v in d.items()
        )),
    )


_SPEC_MAX_DEPTH = 4


def _variant_arg_spec(arg: Any, dynamic: bool, *,
                      force_int_value: bool = False,
                      bake_scalars: bool = False,
                      _depth: int = _SPEC_MAX_DEPTH) -> tuple:
    """bake_scalars=True (function mode) value-keys every int; model mode abstracts ints under
    dynamic unless 0/1 or proven baked."""
    if isinstance(arg, torch.Tensor):
        spec = (
            "tensor",
            str(arg.dtype),
            str(arg.device),
            arg.dim(),
        )
        if not dynamic:
            spec += (tuple(arg.shape),)
        return spec
    if isinstance(arg, bool):
        return ("value", type(arg).__qualname__, arg)
    if isinstance(arg, int):
        # dynamo always specializes 0 and 1 (and bakes any int used in control flow), so those values
        # key even under dynamic=True. force_int_value marks other ints proven baked.
        if not bake_scalars and dynamic and not force_int_value and arg not in (0, 1):
            return ("int", type(arg).__qualname__)
        return ("value", type(arg).__qualname__, arg)
    if isinstance(arg, (float, str, type(None))):
        return ("value", type(arg).__qualname__, _canonical_scalar_value(arg))
    if isinstance(arg, (tuple, list)):
        if _depth <= 0:
            raise _UnspecableArgError(type(arg).__qualname__)
        return (
            type(arg).__qualname__,
            tuple(_variant_arg_spec(v, dynamic, bake_scalars=bake_scalars,
                                    _depth=_depth - 1)
                  for v in arg),
        )
    if isinstance(arg, dict):
        # dict repr embeds element reprs (address-based for default-repr
        # values) — spec elements recursively instead.
        if _depth <= 0:
            raise _UnspecableArgError(type(arg).__qualname__)
        return (
            "dict",
            tuple(sorted(
                (str(k), _variant_arg_spec(v, dynamic, bake_scalars=bake_scalars,
                                           _depth=_depth - 1))
                for k, v in arg.items()
            )),
        )
    return _object_content_spec(
        arg,
        lambda v, d: _variant_arg_spec(v, dynamic, bake_scalars=bake_scalars,
                                       _depth=d),
        _depth,
    )


def _model_variant_arg_spec(arg: Any, dynamic: bool, *,
                            force_int_value: bool = False,
                            _depth: int = _SPEC_MAX_DEPTH) -> tuple:
    return _variant_arg_spec(arg, dynamic, force_int_value=force_int_value,
                             _depth=_depth)


def _shrink_batch(args: tuple, kwargs: dict, target_batch: int):
    from collections import Counter
    dim0_counts: Counter = Counter()
    for a in args:
        if isinstance(a, torch.Tensor) and a.dim() >= 1:
            dim0_counts[a.shape[0]] += 1
    for v in kwargs.values():
        if isinstance(v, torch.Tensor) and v.dim() >= 1:
            dim0_counts[v.shape[0]] += 1

    if not dim0_counts:
        return args, kwargs

    batch_size = dim0_counts.most_common(1)[0][0]
    if batch_size <= target_batch:
        return args, kwargs

    logger.info(
        f"Shrinking batch {batch_size} → {target_batch} for capture "
        f"(saves ~{(batch_size - target_batch) / batch_size * 100:.0f}% activation memory)"
    )

    def _slice(t):
        if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] == batch_size:
            return t[:target_batch].contiguous()
        return t

    new_args = tuple(_slice(a) for a in args)
    new_kwargs = {k: _slice(v) for k, v in kwargs.items()}
    return new_args, new_kwargs


def _variant_suffix(key: tuple) -> str:
    n_args, non_none_kw, training = key[0], key[1], key[2]
    shape_spec = key[3] if len(key) > 3 else ()
    guard_spec = key[4] if len(key) > 4 else ()
    parts = [f"{n_args}a"]
    if non_none_kw:
        parts.extend(sorted(non_none_kw))
    if shape_spec:
        # One file per static shape; the digest precedes the train/eval token so the suffix still ends
        # in _train/_eval.
        digest = hashlib.sha256(repr(shape_spec).encode()).hexdigest()[:8]
        parts.append(digest)
    if guard_spec and (guard_spec[0] or guard_spec[1]):
        # One file per non-trivial call guard (key[4]): two guard variants sharing a file overwrite each
        # other and force a recapture in every new process.
        digest = hashlib.sha256(repr(guard_spec).encode()).hexdigest()[:8]
        parts.append(digest)
    parts.append("train" if training else "eval")
    return "_".join(parts)


def _variant_legacy_suffix(key: tuple) -> str:
    """The suffix from before the guard digest existed, kept as a load fallback."""
    legacy_key = key[:4] if len(key) > 3 else key[:3]
    return _variant_suffix(legacy_key)


def _fn_variant_arg_spec(arg: Any, dynamic: bool,
                         _depth: int = _SPEC_MAX_DEPTH) -> tuple:
    return _variant_arg_spec(arg, dynamic, bake_scalars=True, _depth=_depth)


def _fn_variant_key(args: tuple, kwargs: dict, dynamic: bool) -> tuple:
    return (
        dynamic,
        tuple(_fn_variant_arg_spec(arg, dynamic) for arg in args),
        tuple(
            sorted(
                (name, _fn_variant_arg_spec(value, dynamic))
                for name, value in (kwargs or {}).items()
            )
        ),
    )


def _fn_variant_suffix(key: tuple) -> str:
    dynamic, arg_specs, _ = key
    digest = hashlib.sha256(repr(key).encode()).hexdigest()[:10]
    mode = "dyn" if dynamic else "static"
    return f"{len(arg_specs)}a_{mode}_{digest}"
