"""Drop-in torch.compile replacement: capture, edit, and reload aten graphs.

Importing it patches torch.compile and Optimizer. The first call of a compiled model captures
forward+backward to an editable .py; a user-edited file on disk is loaded instead. The file
exposes forward(*args) -> (outputs..., *saved) and backward(*saved, *grads) -> grads."""

from __future__ import annotations

import atexit
import contextlib
from functools import wraps
import inspect
import json
import logging
import re
import sys
import types
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from torch_graph._ai_files import (
    _cleanup_partial_cache,
    _dump_h5,
    _existing_user_modified,
    _find_forward_in_module,
    _generate_graph,
    _has_user_modified,
    _has_user_modified_from_meta,
    _install_model_from_module,
    _json_compatible,
    _load_lifted_consts,
    _orphan_cache_file,
    _read_meta,
    _read_meta_status,
    _serialize_input_shapes,
    _validate_model_shapes,
    _write_meta,
)
from torch_graph._ai_keys import (
    _UnspecableArgError,
    _model_cache_key,
    _model_forward_source_hash,
    _normalize_call_ref,
    _shrink_batch,
    _variant_key,
    _variant_legacy_suffix,
    _variant_suffix,
)
from torch_graph._ai_proxy_base import _CompiledProxyBase
# _ai_optimizer reads these through auto_install (_ai.<name>), so they are not dead imports.
from torch_graph._ai_replay import (  # noqa: F401
    _build_inner_replay_plan,
    _build_optimizer_replay,
    _detect_mutated_slots,
    _enrich_unknown_slots,
    _run_inner_replay,
    _run_optimizer_replay,
)
from torch_graph._utils import _CaptureScope, _read_safe_aten_file

logger = logging.getLogger("torch_graph")


# Increment after any cache-incompatible export layout change.
_COMPILED_FN_CACHE_SCHEMA = 3


@dataclass
class AutoInstallConfig:
    """Global configuration for auto_install."""

    cache_dir: str = ".torch_graph_cache"

    # Recapture even when a cache exists; user-modified files still win.
    force_recapture: bool = False

    validate_shapes: bool = True

    verbose: bool = True

    capture_backward: bool = True

    # None means output.sum().
    loss_fn: Callable | None = None

    # Real forward outputs, as opposed to tensors saved for backward.
    num_real_outputs: int = 1

    dynamic: bool = True

    # Inline real weights in the captured files; by default weights come from the model at runtime.
    record_real_tensors: bool = False

    generate_graph: bool = False

    dump_h5: bool = False

    # Also dump H5 for compiled functions (optimizer steps); needs dump_h5.
    dump_h5_functions: bool = False

    # Skip the .pt next to each aten .py (H5 already has the tensors).
    skip_pt: bool = False

    # Exit after the installed aten graph has run this many times (0 = never). Counting starts
    # after capture; a few calls let the optimizer get captured too. For scripts with no
    # __name__ guard (nanoGPT, for one).
    exit_after_capture: int = 0

    # Slice tensor args whose dim 0 is the detected batch size to this size during capture
    # (0 = off). Needs dynamic=True; saves memory for large-batch scripts.
    capture_batch_size: int = 0

    # Run capture through inductor rather than aot_eager, which can OOM on models that need
    # inductor's fusion to fit.
    use_inductor: bool = False

    # Offload activations saved for backward to CPU during capture (not params or inputs).
    offload_saved: bool = False

    # Compile the loaded aten forward/backward with inductor, so edits run at Triton speed.
    compile_aten: bool = False

    # Capture optimizer.step() on its first call.
    capture_optimizer: bool = True

    # Run steps 2+ through the captured optimizer graph instead of eager.
    replay_optimizer: bool = False

    # Run this many training steps, print the loss summary and exit (implies replay_optimizer).
    verify_steps: int = 0

    record_steps: bool = False

    # Save a lossless JSON IR next to each captured aten .py.
    save_json_ir: bool = False


_config = AutoInstallConfig()
_call_count = 0
_step_losses: list[float] = []


def _capture_entry(fn):
    @wraps(fn)
    def leased(*args, **kwargs):
        if _capture_depth > 0 and torch.compiler.is_compiling():
            return fn(*args, **kwargs)
        with _CaptureScope():
            return fn(*args, **kwargs)
    return leased


@_capture_entry
def configure(**kwargs) -> None:
    """Update auto_install configuration."""
    for k, v in kwargs.items():
        if not hasattr(_config, k):
            raise ValueError(f"Unknown config key: {k}")
        setattr(_config, k, v)


def get_config() -> AutoInstallConfig:
    """Get current configuration (read-only view)."""
    return _config


def _record_loss(result) -> None:
    if not (_config.verify_steps > 0 or _config.record_steps):
        return
    global _summary_atexit_registered, _summary_path
    if _summary_path is None:
        # Resolved now, so a script that chdirs later still writes beside its captures.
        _summary_path = Path(_config.cache_dir).resolve() / "training_summary.json"
    if _config.record_steps and not _summary_atexit_registered:
        atexit.register(_write_training_summary)
        _summary_atexit_registered = True
    try:
        if isinstance(result, torch.Tensor) and result.numel() == 1:
            _step_losses.append(result.item())
        elif isinstance(result, (tuple, list)) and len(result) > 0:
            first = result[0]
            if isinstance(first, torch.Tensor) and first.numel() == 1:
                _step_losses.append(first.item())
    except Exception:
        pass


def _print_verification_summary() -> None:
    if not _step_losses:
        return
    print(f"\n{'='*50}")
    print(f"  Training verification: {len(_step_losses)} steps")
    print(f"{'='*50}")
    print(f"  {'Step':>4}  {'Loss':>12}  {'Delta':>12}")
    print(f"  {'----':>4}  {'----':>12}  {'-----':>12}")
    for i, loss in enumerate(_step_losses):
        delta = f"{loss - _step_losses[i-1]:+.6f}" if i > 0 else ""
        print(f"  {i+1:>4}  {loss:>12.6f}  {delta:>12}")
    print(f"{'='*50}\n")

    _write_training_summary()


_summary_atexit_registered = False
_summary_path: Path | None = None  # resolved at the first recorded loss


def _write_training_summary() -> None:
    if not _step_losses or not (_config.verify_steps > 0 or _config.record_steps):
        return
    summary_path = _summary_path or (
        Path(_config.cache_dir).resolve() / "training_summary.json")
    try:
        summary_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)   # the cache directory
        with open(summary_path, "w") as f:
            json.dump({"steps": len(_step_losses), "losses": _step_losses},
                      f, indent=2)
    except OSError as e:
        logger.warning(f"Could not write {summary_path}: {e}")
        return
    logger.info(f"Training summary saved to {summary_path}")


_FLEX_ATTN_CALL_RE = re.compile(
    r"(?<![\w\.])torch\.ops\.higher_order\.flex_attention\s*\("
)


def _aten_module_has_hops(aten_mod) -> bool:
    """flex_attention adds mutation outputs to the forward return that break the _AtenGraph layout,
    so such modules take the HOP direct-call path. A source regex, so the check survives user
    edits."""
    try:
        source = inspect.getsource(aten_mod.forward)
    except (TypeError, OSError):
        return False
    return bool(_FLEX_ATTN_CALL_RE.search(source))


# These live in the side-effect-free _aot_mutation, since importing auto_install patches
# torch.compile. Re-exported here.
from torch_graph._aot_mutation import (  # noqa: F401  (re-exports)
    _collect_aot_mutated_input_indices,
    _compute_num_mutations,
    _exact_aot_mutation_count,
    _exact_mutated_buffer_paths,
    _find_changed_buffer_paths,
    _lifted_consts_path,
    _snapshot_buffers,
    _structural_mutated_buffer_paths,
)


def _find_mutated_buffer_paths(model: nn.Module, primal_names: list, n_mutations: int) -> list[str]:
    """Deprecated count-based guess, wrong when an unmutated buffer precedes a mutated one; kept
    for the bench_*.py scripts. Use _find_changed_buffer_paths."""
    import warnings as _warnings
    _warnings.warn(
        "_find_mutated_buffer_paths is deprecated and order-fragile: "
        "aot_autograd does not preserve buffer order. "
        "Use _snapshot_buffers + _find_changed_buffer_paths instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if n_mutations == 0:
        return []
    buffer_set = set(dict(model.named_buffers()).keys())
    buffer_paths = []
    for name in primal_names:
        if name in buffer_set:
            buffer_paths.append(name)
        if len(buffer_paths) == n_mutations:
            break
    return buffer_paths


def _restore_buffers(model: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    current = dict(model.named_buffers(remove_duplicate=False))
    with torch.no_grad():
        for name, old in snapshot.items():
            buf = current.get(name)
            if buf is None:
                raise RuntimeError(
                    f"Cannot restore buffer {name!r}: buffer no longer exists"
                )
            if buf.shape != old.shape or buf.dtype != old.dtype:
                raise RuntimeError(
                    f"Cannot restore buffer {name!r}: expected "
                    f"shape={tuple(old.shape)} dtype={old.dtype}, got "
                    f"shape={tuple(buf.shape)} dtype={buf.dtype}"
                )
            buf.copy_(old.to(device=buf.device))


def _snapshot_param_grads(model: nn.Module) -> dict[str, torch.Tensor | None]:
    snapshot: dict[str, torch.Tensor | None] = {}
    with torch.no_grad():
        for name, param in model.named_parameters(remove_duplicate=False):
            grad = param.grad
            snapshot[name] = None if grad is None else grad.detach().clone()
    return snapshot


def _restore_param_grads(
    model: nn.Module,
    snapshot: dict[str, torch.Tensor | None],
) -> None:
    params = dict(model.named_parameters(remove_duplicate=False))
    with torch.no_grad():
        for name, old_grad in snapshot.items():
            param = params.get(name)
            if param is None:
                raise RuntimeError(
                    f"Cannot restore grad for parameter {name!r}: parameter no longer exists"
                )
            if old_grad is None:
                param.grad = None
                continue
            if param.grad is None:
                param.grad = old_grad.detach().clone().to(device=param.device)
                continue
            if param.grad.shape != old_grad.shape or param.grad.dtype != old_grad.dtype:
                raise RuntimeError(
                    f"Cannot restore grad for parameter {name!r}: expected "
                    f"shape={tuple(old_grad.shape)} dtype={old_grad.dtype}, got "
                    f"shape={tuple(param.grad.shape)} dtype={param.grad.dtype}"
                )
            param.grad.copy_(old_grad.to(device=param.grad.device))


def _forward_graph_has_hops(fg_gm) -> bool:
    try:
        nodes = fg_gm.graph.nodes
    except Exception:
        return False
    for n in nodes:
        if n.op != "call_function":
            continue
        target = n.target
        mod = getattr(target, "__module__", "") or ""
        name = getattr(target, "__name__", "") or ""
        if "higher_order" in mod or "higher_order" in repr(target):
            return True
        if "flex_attention" in name:
            return True
    return False


_installed: dict[int, _InstalledEntry] = {}

_real_torch_compile: Callable | None = None
_custom_op_tracker_active = False


@dataclass
class _InstalledEntry:
    name: str
    kind: str  # "model" or "function"
    cache_path: str | None = None
    source: str = ""  # "captured", "loaded_from_disk", "wrapped"
    param_paths: list[str] = field(default_factory=list)


def _cache_path(key: str, variant: str | None = None) -> Path:
    if variant:
        return Path(_config.cache_dir) / f"{key}_{variant}_aten.py"
    return Path(_config.cache_dir) / f"{key}_aten.py"


_legacy_meta_invalidation_logged = False


def _log_legacy_meta_invalidation_once(cache_path: Path) -> None:
    global _legacy_meta_invalidation_logged
    if _legacy_meta_invalidation_logged:
        return
    _legacy_meta_invalidation_logged = True
    logger.warning(
        "Cached aten file %s predates the call-guard/source-hash cache "
        "metadata (no variant_guard_spec/forward_source_hash in its .meta). "
        "All such pre-upgrade caches are re-captured once: they were keyed "
        "under semantics that ignored non-tensor argument values and may "
        "embed since-fixed capture wiring bugs. This is intended, one-time "
        "behavior; subsequent runs will hit the new cache.",
        cache_path,
    )


def _save_capture_json_ir(capture, cache_path: Path) -> None:
    try:
        from torch_graph.ir_json import save_ir_json
        json_path = cache_path.with_suffix('.json')
        save_ir_json(capture, str(json_path))
        if _config.verbose:
            logger.info(f"Saved JSON IR: {json_path}")
    except Exception as e:
        logger.debug(f"JSON IR save failed for {cache_path}: {e}")


def _save_capture_artifacts(
    capture, cache_path: Path, variant: str,
    *, require_h5_functions: bool = False,
) -> None:
    """Write the optional JSON IR, graph HTML and H5 dump. require_h5_functions also requires
    dump_h5_functions (function and optimizer captures)."""
    if _config.save_json_ir:
        _save_capture_json_ir(capture, cache_path)
    if _config.generate_graph:
        _generate_graph(capture, cache_path, variant)
    should_dump_h5 = _config.dump_h5 and (
        not require_h5_functions or _config.dump_h5_functions
    )
    if should_dump_h5:
        _dump_h5(capture, cache_path, variant)


def _load_aten_module(path: Path) -> types.ModuleType | None:
    from contextlib import ExitStack
    from torch_graph.install import _restore_binding, _MISSING_BINDING

    source = _read_safe_aten_file(path)
    try:
        code = compile(source, str(path), "exec", dont_inherit=True)
    except (SyntaxError, ValueError) as e:
        logger.warning("Corrupt or truncated aten cache file %s: %s. Will re-capture.", path, e)
        return None
    module_name = f"_torch_graph_aten_{path.stem}"
    mod = types.ModuleType(module_name)
    mod.__file__ = str(path)
    mod.__package__ = ""
    mod.__builtins__ = __builtins__
    with _real_torch_compile_ctx():
        with ExitStack() as rollback:
            rollback.callback(_restore_binding, sys.modules, module_name,
                              sys.modules.get(module_name, _MISSING_BINDING))
            sys.modules[module_name] = mod
            try:
                exec(code, mod.__dict__)
            except ModuleNotFoundError as e:
                if "triton" in str(e) and "import triton" in source:
                    raise ModuleNotFoundError(
                        f"Aten file {path.name} contains Triton kernels but 'triton' is not installed. "
                        "Install with: pip install triton"
                    ) from e
                raise
            rollback.pop_all()
    return mod


def _try_load_from_cache(
    cache_path: Path,
    loader_fn: Callable,
    label: str,
    *,
    legacy_path: Path | list[Path] | tuple[Path, ...] | None = None,
    has_variants: bool = True,
    recover_on_error: bool = True,
) -> object | None:
    """The cached result, or None on a miss. recover_on_error turns a corrupt unmodified cache into
    a recapture."""
    result = None

    if cache_path.exists():
        meta, meta_ok, meta_reason = _read_meta_status(cache_path)
        if not meta_ok:
            # A .py without a valid .meta is usually user-made: refuse to load it (unknown mutation layout),
            # but move it aside first, since the recapture writes to this path.
            orphan = _orphan_cache_file(cache_path)
            logger.warning(
                "Cached aten file %s has a %s .meta sidecar; not loading it "
                "(mutation layout unknown) and re-capturing. The original "
                "file was preserved at %s.",
                cache_path, meta_reason,
                orphan,
            )
            user_mod = False
        else:
            user_mod = _has_user_modified_from_meta(cache_path, meta)
        if meta_ok and user_mod:
            result = loader_fn(cache_path)
            if result is None:
                raise RuntimeError(
                    f"User-modified cache {cache_path} could not be loaded; "
                    "refusing to recapture over user work"
                )
        elif meta_ok and not _config.force_recapture:
            if recover_on_error:
                try:
                    result = loader_fn(cache_path)
                except Exception as e:
                    logger.warning(
                        "Failed to load cached aten file %s: %s. Re-capturing.",
                        cache_path, e,
                    )
                    result = None
            else:
                result = loader_fn(cache_path)

    if legacy_path is None:
        legacy_paths: list[Path] = []
    elif isinstance(legacy_path, (list, tuple)):
        legacy_paths = list(legacy_path)
    else:
        legacy_paths = [legacy_path]

    if result is None and legacy_paths and not has_variants:
        for lp in legacy_paths:
            if not lp.exists():
                continue
            meta, meta_ok, meta_reason = _read_meta_status(lp)
            if not meta_ok:
                logger.warning(
                    "Ignoring legacy cached aten file %s because its .meta "
                    "sidecar is %s. Re-capturing instead.",
                    lp, meta_reason,
                )
                continue
            if _has_user_modified_from_meta(lp, meta) or not _config.force_recapture:
                try:
                    result = loader_fn(lp)
                except Exception as e:
                    logger.debug(
                        "Legacy cache file %s incompatible: %s", lp, e,
                    )
            if result is not None:
                break

    return result


_capture_depth = 0  # re-entrant counter for nested capture contexts


@contextlib.contextmanager
def _real_torch_compile_ctx():
    with _CaptureScope() as scope:
        scope.patch(sys.modules[__name__], "_capture_depth", _capture_depth + 1)
        yield


class _CompiledModelProxy(_CompiledProxyBase):
    """What torch.compile(model) returns: each call pattern (arg count, non-None kwargs,
    train/eval) gets its own editable aten graph; attribute access goes to the model."""

    # The shared base reads _write_meta, logger and the other collaborators from this module.
    _lookup_module = sys.modules[__name__]

    _PROXY_ATTRS = frozenset({
        '_model', '_compile_kwargs', '_cache_key',
        '_variants', '_orig_forward_params', '_inductor_compiled',
        '_forward_source_hash', '_int_refinements',
        '_int_refinement_capture_counts', '_unspecable_warned',
        '_active_capture_path',
    })

    def __init__(self, model: nn.Module, compile_kwargs: dict):
        object.__setattr__(self, '_model', model)
        object.__setattr__(self, '_compile_kwargs', compile_kwargs)
        object.__setattr__(self, '_cache_key', _model_cache_key(model))
        object.__setattr__(self, '_variants', {})  # variant_key → callable
        # base variant_key -> frozenset of call refs whose int values were
        # BAKED into the captured graph.  Those refs are value-keyed on later
        # dispatch so each baked value gets its own variant.
        object.__setattr__(self, '_int_refinements', {})
        object.__setattr__(self, '_int_refinement_capture_counts', {})
        object.__setattr__(self, '_unspecable_warned', set())
        object.__setattr__(self, '_active_capture_path', None)
        object.__setattr__(
            self, '_forward_source_hash', _model_forward_source_hash(model)
        )
        from torch_graph.install import _extract_forward_arg_names
        object.__setattr__(self, '_orig_forward_params',
                          _extract_forward_arg_names(model.forward))
        object.__setattr__(self, '_inductor_compiled', None)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_model'), name)

    def __setattr__(self, name, value):
        if name in _CompiledModelProxy._PROXY_ATTRS:
            object.__setattr__(self, name, value)
        else:
            setattr(self._model, name, value)

    def _claim_unspecable_warning(self, type_name: str) -> bool:
        # Once per argument type.
        if type_name in self._unspecable_warned:
            return False
        self._unspecable_warned.add(type_name)
        return True

    def _variant_paths(self, key) -> tuple[Path, list[Path]]:
        suffix = _variant_suffix(key)
        primary = _cache_path(self._cache_key, suffix)
        legacy_paths: list[Path] = []
        legacy_suffix = _variant_legacy_suffix(key)
        if legacy_suffix != suffix:
            legacy_paths.append(_cache_path(self._cache_key, legacy_suffix))
        legacy_paths.append(_cache_path(self._cache_key))
        return primary, legacy_paths

    # Baked-int refinement: dynamo bakes ints used in control flow (and always 0/1), so replaying a
    # graph for another value is silently wrong. After capture, int args that did not surface as
    # SymInt inputs join the guard.

    def _refine_key(self, base_key, args, kwargs, training):
        refs = self._int_refinements.get(base_key)
        if refs is None:
            # An earlier process may have left a refinement marker at the base variant path.
            refs = self._read_refinement_marker(base_key)
            self._int_refinements[base_key] = refs
        if not refs:
            return base_key
        return _variant_key(args, kwargs, training, self._use_dynamic(),
                            value_keyed_ints=refs)

    def _read_refinement_marker(self, base_key) -> frozenset:
        marker_path = _cache_path(self._cache_key, _variant_suffix(base_key))
        meta = _read_meta(marker_path)
        raw = meta.get("int_guard_refinement")
        if not raw:
            return frozenset()
        try:
            return frozenset(_normalize_call_ref(r) for r in raw)
        except (TypeError, ValueError):
            return frozenset()

    def _write_refinement_marker(self, base_key, refs: frozenset) -> None:
        """A meta-only marker at the base variant path, so a fresh process refines the key before
        its first capture."""
        marker_path = _cache_path(self._cache_key, _variant_suffix(base_key))
        if marker_path.exists():
            return  # a real variant lives here; don't clobber its meta
        try:
            marker_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            existing = _read_meta(marker_path)
            existing["int_guard_refinement"] = sorted(
                [list(r) for r in refs]
            )
            _write_meta(marker_path, existing)
        except OSError as e:
            logger.debug("Failed to write refinement marker: %s", e)

    def _detect_baked_int_refs(self, args, kwargs, capture) -> frozenset | None:
        """Call refs of int args dynamo baked into the graph, or None when the capture lacks the
        signal. Ints nested in tuples or lists are not covered."""
        names = getattr(capture, '_dynamic_scalar_arg_names', None)
        if names is None:
            return None
        params = self._orig_forward_params
        refs = set()
        for i, a in enumerate(args):
            if isinstance(a, bool) or not isinstance(a, int) or a in (0, 1):
                continue
            pname = params[i] if i < len(params) else None
            if pname is None or pname not in names:
                refs.add(("arg", i))
        for k, v in kwargs.items():
            if isinstance(v, bool) or not isinstance(v, int) or v in (0, 1):
                continue
            if k not in names:
                refs.add(("kwarg", k))
        return frozenset(refs)

    def _apply_int_bake_refinement(self, key, args, kwargs, capture,
                                   cache_path: Path):
        training = key[2]
        if not self._use_dynamic():
            return key, cache_path  # static keys already value-key ints
        has_plain_ints = any(
            isinstance(a, int) and not isinstance(a, bool) and a not in (0, 1)
            for a in list(args) + list(kwargs.values())
        )
        if not has_plain_ints:
            return key, cache_path
        base_key = _variant_key(args, kwargs, training, True)
        refs = self._detect_baked_int_refs(args, kwargs, capture)
        if refs is None:
            logger.warning(
                "%s: could not determine whether int forward argument(s) "
                "were specialized (baked) into the captured graph; replay "
                "dispatch cannot distinguish their values. If results look "
                "wrong for different int values, clear the cache and use "
                "torch.compile(model, dynamic=False).",
                type(self._model).__name__,
            )
            return key, cache_path
        self._int_refinements[base_key] = refs
        if not refs:
            return key, cache_path
        n = self._int_refinement_capture_counts.get(base_key, 0) + 1
        self._int_refinement_capture_counts[base_key] = n
        if n == 9:
            logger.warning(
                "%s: %d captures for the same call pattern, each for a "
                "different baked int value — an int forward argument is "
                "specialized by dynamo (used in control flow?), so every "
                "distinct value re-captures. Consider hoisting the branch "
                "out of forward() or passing the int via the model instead.",
                type(self._model).__name__, n,
            )
        refined = _variant_key(args, kwargs, training, True,
                               value_keyed_ints=refs)
        if refined == key:
            return key, cache_path
        self._write_refinement_marker(base_key, refs)
        new_path = _cache_path(self._cache_key, _variant_suffix(refined))
        if _config.verbose:
            logger.info(
                "%s: int argument(s) %s were baked into the captured graph; "
                "value-keying them (variant file %s).",
                type(self._model).__name__, sorted(refs), new_path.name,
            )
        return refined, new_path

    @_capture_entry
    def __call__(self, *args, **kwargs):
        training = self._model.training
        try:
            key = _variant_key(args, kwargs, training, self._use_dynamic())
        except _UnspecableArgError as e:
            # No content fingerprint: bypass capture and run the original forward.
            self._warn_unspecable(
                e.type_name,
                "%s: forward argument of type %r has no stable content "
                "fingerprint (default repr() and no inspectable "
                "attributes); running eager and skipping aten "
                "capture/replay for calls with this argument. Give the "
                "type a content-based __repr__ to enable capture.",
                lambda: type(self._model).__name__,
            )
            return self._model.forward(*args, **kwargs)
        key = self._refine_key(key, args, kwargs, training)
        forward = self._variants.get(key)

        if forward is None:
            if not training:
                # Eval is always captured to disk for editing, but installed only once edited: hundreds of
                # decomposed aten ops run 2-5x slower than PyTorch's fused eager kernels.
                variant_path, legacy_paths = self._variant_paths(key)
                candidate_paths = [variant_path, *legacy_paths]
                user_modified = any(
                    _existing_user_modified(p) for p in candidate_paths
                )
                if not user_modified and (
                    not variant_path.exists() or _config.force_recapture
                ):
                    try:
                        # May refine key/path for baked ints; the refined key re-dispatches on the next call.
                        _, key, variant_path = self._capture_variant(
                            key, args, kwargs, variant_path, skip_load=True
                        )
                    except RuntimeError as e:
                        if "higher-order ops" in str(e):
                            logger.warning(str(e))
                            self._variants[key] = None
                            return self._model.forward(*args, **kwargs)
                        raise
                    user_modified = False
                if user_modified:
                    forward = self._get_or_create_variant(key, args, kwargs)
                else:
                    self._variants[key] = None
                    return self._model.forward(*args, **kwargs)
            else:
                forward = self._get_or_create_variant(key, args, kwargs)

        if forward is None:
            return self._model.forward(*args, **kwargs)

        result = forward(*args, **kwargs)
        _record_loss(result)

        if _config.exit_after_capture > 0:
            global _call_count
            _call_count += 1
            if _call_count >= _config.exit_after_capture:
                cache_dir = Path(_config.cache_dir)
                if _config.verify_steps > 0:
                    _print_verification_summary()
                logger.info(
                    f"exit_after_capture={_config.exit_after_capture} reached "
                    f"({_call_count} call(s)). Cache: {cache_dir}"
                )
                sys.exit(0)

        return result

    def _get_or_create_variant(self, key, args, kwargs):
        suffix = _variant_suffix(key)
        variant_path, legacy_paths = self._variant_paths(key)

        def _capture():
            object.__setattr__(self, '_active_capture_path', None)
            try:
                return self._capture_variant(key, args, kwargs, variant_path)
            except RuntimeError as e:
                if "higher-order ops" in str(e):
                    logger.warning(str(e))
                    self._variants[key] = None
                    return None
                self._cleanup_failed_capture(variant_path)
                raise
            except Exception:
                self._cleanup_failed_capture(variant_path)
                raise

        hit, res = self._resolve_or_capture(
            variant_path,
            lambda p: self._load_variant(p, key),
            type(self._model).__name__,
            legacy_path=legacy_paths,
            recover_on_error=True,
            capture_fn=_capture,
        )
        if hit:
            forward = res
        elif res is None:
            # Higher-order ops: recorded above as an eager variant, nothing to register.
            return None
        else:
            # forward may be None (the reload declined the new cache); it is registered anyway.
            forward, key, variant_path = res
            suffix = _variant_suffix(key)

        self._variants[key] = forward

        n = len(self._variants)
        if _config.verbose:
            logger.info(
                f"{type(self._model).__name__}: variant '{suffix}' ready "
                f"({n} variant{'s' if n > 1 else ''} total)"
            )

        self._register_installed(
            self._model,
            name=type(self._model).__name__,
            kind="model",
            cache_path=str(variant_path),
            source=f"{n} variant(s)",
        )

        return forward

    def _cleanup_failed_capture(self, variant_path: Path) -> None:
        """Baked-int refinement can move the target mid-capture, so clean both paths."""
        _cleanup_partial_cache(variant_path)
        active = self._active_capture_path
        if active is not None and active != variant_path:
            _cleanup_partial_cache(active)

    def _is_cached_variant_valid(
        self, cache_path: Path, key, meta: dict, user_modified: bool,
    ) -> bool:
        if (
            not user_modified
            and "variant_guard_spec" not in meta
            and "forward_source_hash" not in meta
        ):
            # A sidecar older than the call-guard / source-hash fields: those caches ignored non-tensor arg
            # values, so they are invalidated once on purpose.
            _log_legacy_meta_invalidation_once(cache_path)
            return False
        expected_guard = _json_compatible(
            key[4] if key is not None and len(key) > 4 else ()
        )
        cached_guard = meta.get("variant_guard_spec", [])
        if expected_guard and cached_guard != expected_guard:
            if user_modified:
                logger.warning(
                    "User-modified aten cache %s was captured for a different "
                    "call guard. Loading it anyway; review the edited file "
                    "because non-tensor values or tensor dtype/device/rank may "
                    "be stale.",
                    cache_path,
                )
            else:
                if _config.verbose:
                    logger.info(
                        "Cached aten file %s has stale call guard; re-capturing.",
                        cache_path,
                    )
                return False
        current_source_hash = self._forward_source_hash
        cached_source_hash = meta.get("forward_source_hash")
        if current_source_hash is not None and cached_source_hash != current_source_hash:
            if user_modified:
                logger.warning(
                    "User-modified aten cache %s was captured from a "
                    "different model forward() source. Loading it anyway; "
                    "review the edited file because it may build on stale "
                    "model semantics.",
                    cache_path,
                )
            else:
                if _config.verbose:
                    logger.info(
                        "Cached aten file %s is stale for current "
                        "forward() source; re-capturing.",
                        cache_path,
                    )
                return False
        return True

    def _load_variant(self, cache_path: Path, key=None) -> Callable | None:
        loaded = self._load_cached_module(
            cache_path,
            meta_check=lambda m, umod: self._is_cached_variant_valid(
                cache_path, key, m, umod
            ),
        )
        if loaded is None:
            return None
        aten_mod, meta, _ = loaded
        if aten_mod is None:
            return None

        from torch_graph.install import _parse_param_paths, build_aten_forward
        param_paths = _parse_param_paths(aten_mod)
        if not param_paths:
            raise ValueError(
                f"Cannot determine parameter mapping from {cache_path}. "
                f"Ensure the file has a 'Parameter mapping:' section."
            )

        if _config.validate_shapes and not _config.dynamic:
            _validate_model_shapes(self._model, aten_mod, param_paths)

        num_real = meta.get("num_real_outputs", _config.num_real_outputs)
        if hasattr(aten_mod, 'NUM_REAL_OUTPUTS'):
            num_real = aten_mod.NUM_REAL_OUTPUTS

        n_mutations = meta.get("num_mutations", 0)
        mutated_buffers = meta.get("mutated_buffers", [])
        user_input_order = meta.get("user_input_order")

        # "const" entries in user_input_order: module-global tensors dynamo lifted as inputs.
        lifted_consts = None
        if user_input_order and "const" in user_input_order:
            _consts_path = _lifted_consts_path(cache_path)
            try:
                lifted_consts = _load_lifted_consts(_consts_path, self._model)
            except Exception as _consts_exc:
                # A missing or corrupt sidecar invalidates the cache, so the caller recaptures.
                logger.warning(
                    "Cached variant %s declares lifted-constant slots but its "
                    "sidecar %s could not be loaded (%s: %s) — recapturing.",
                    cache_path.name, _consts_path.name,
                    type(_consts_exc).__name__, _consts_exc,
                )
                return None

        _has_hops = _aten_module_has_hops(aten_mod)
        if _has_hops and _config.verbose:
            logger.info("Forward contains higher-order ops — using direct autograd path")

        return build_aten_forward(
            self._model, aten_mod,
            param_paths=param_paths,
            orig_forward_params=self._orig_forward_params,
            num_real_outputs=num_real,
            num_mutations=n_mutations,
            mutated_buffers=mutated_buffers,
            validate=False,
            user_input_order=user_input_order,
            lifted_consts=lifted_consts,
            compile=_config.compile_aten and not _has_hops,
            hop_direct=_has_hops and not _config.compile_aten,
            compile_hop=_has_hops and _config.compile_aten,
        )

    def _capture_variant(self, key, args, kwargs, cache_path: Path, *,
                          skip_load: bool = False) -> Callable | None:
        suffix = _variant_suffix(key)
        if _config.verbose:
            logger.info(
                f"Capturing aten for {type(self._model).__name__} "
                f"variant '{suffix}'..."
            )

        import copy
        from torch_graph.export import capture_aten_graphs, export_aten_program

        # Skip the deepcopy when we exit anyway; it saves memory on large models.
        live_capture = _config.exit_after_capture > 0
        if live_capture:
            capture_model = self._model
        else:
            capture_model = copy.deepcopy(self._model)
        buffer_snapshot = _snapshot_buffers(capture_model)
        grad_snapshot = _snapshot_param_grads(capture_model) if live_capture else {}
        saved_rng = torch.random.get_rng_state()
        saved_cuda_rng = (torch.cuda.get_rng_state_all()
                         if torch.cuda.is_available() else None)

        training = key[2]
        run_bw = _config.capture_backward and training

        # Honor torch.compile(dynamic=...) when given. (Read here, not through _use_dynamic: the capture
        # takes the compile option itself, whatever a subclass makes of the dispatch key.)
        use_dynamic = self._compile_kwargs.get('dynamic', _config.dynamic)

        capture_args = args
        capture_kwargs = kwargs
        if _config.capture_batch_size > 0:
            capture_args, capture_kwargs = _shrink_batch(
                args, kwargs, _config.capture_batch_size
            )
            use_dynamic = True

        def _restore_live():
            if live_capture:
                _restore_buffers(capture_model, buffer_snapshot)
                _restore_param_grads(capture_model, grad_snapshot)

        output, capture, _aot_mut_records = self._run_capture(
            capture_aten_graphs,
            capture_model,
            capture_args,
            capture_kwargs,
            on_error=_restore_live,
            run_backward=run_bw,
            loss_fn=_config.loss_fn,
            dynamic=use_dynamic,
            record_real_tensors=_config.record_real_tensors,
            use_inductor=_config.use_inductor,
            offload_saved=_config.offload_saved,
        )

        # Restore RNG before the fragment checks, so a failed capture leaves it as it was.
        torch.random.set_rng_state(saved_rng)
        if saved_cuda_rng is not None:
            torch.cuda.set_rng_state_all(saved_cuda_rng)

        model_name = type(self._model).__name__
        self._check_forward_fragments(
            capture,
            no_graphs_msg=f"Failed to capture aten graphs for {model_name} variant '{suffix}'",
            multi_fragment_msg=lambda n: (
                f"{model_name}: capture produced {n} forward fragments (graph "
                "breaks). Multi-fragment auto-install is unsupported; use "
                "capture_aten_graphs + export_aten_program for the export "
                "path. See torchgraph/docs/SPEC_TORCH_GRAPH.md, \"Known weaknesses\"."
            ),
            on_multi_fragment=_restore_live,
        )

        # Value-key ints dynamo baked into the graph.
        key, cache_path = self._apply_int_bake_refinement(
            key, args, kwargs, capture, cache_path
        )
        suffix = _variant_suffix(key)
        object.__setattr__(self, '_active_capture_path', cache_path)

        # Live parameters feed the graph, so no .pt/.h5 and no weight stubs (the stubs cost ~1.8 GB of
        # CUDA memory on load for a 710M model).
        self._export_capture(export_aten_program, capture, cache_path, skip_pt=True, skip_weight_stubs=True)

        # Metadata uses the original (unshrunk) arg shapes.
        input_shapes = _serialize_input_shapes(args, kwargs)

        fg_gm = capture.forward_graphs[0].graph_module
        bg_gm = (capture.backward_graphs[0].graph_module
                 if capture.backward_graphs else None)
        inferred_mutations = _compute_num_mutations(fg_gm, bg_gm)
        # The structural count of buffer-mutation outputs overcounts when forward has
        # non-differentiable extra user outputs; aot's per-input mutation flags are ground truth.
        _exact_count = _exact_aot_mutation_count(
            capture.primal_names, _aot_mut_records
        )
        if _exact_count is not None and _exact_count != inferred_mutations:
            if _config.verbose:
                logger.info(
                    "Mutation count: structural inference %s overridden by "
                    "exact aot input_info count %s (extra non-differentiable "
                    "forward outputs, e.g. escaped cache tensors)",
                    inferred_mutations, _exact_count,
                )
            inferred_mutations = _exact_count
        # Which buffers changed, in aot primal order. A no-op write (BatchNorm momentum=0) is a mutation
        # output this diff misses.
        mutated_buffers = _find_changed_buffer_paths(
            capture_model, buffer_snapshot, capture.primal_names
        )
        n_mutations = len(mutated_buffers)
        if inferred_mutations > n_mutations:
            # Structural count above the observed changes: HOP graphs (flex_attention) emit mutation outputs
            # for internal state, so keep the observed set; otherwise it was a no-op write, and the
            # structural count keeps result[:num_mutations] aligned.
            if _forward_graph_has_hops(fg_gm):
                import warnings
                warnings.warn(
                    f"_compute_num_mutations returned {inferred_mutations} but "
                    f"only {n_mutations} buffer path(s) found in primal_names "
                    f"({mutated_buffers}); extra mutations are likely from "
                    f"higher-order ops (flex_attention block_mask). Only buffer "
                    f"mutations will be copied back.",
                    stacklevel=2,
                )
            else:
                from torch_graph.install import _resolve_mutated_buffers
                mutated_buffers = _resolve_mutated_buffers(
                    capture_model, capture.primal_names, _aot_mut_records,
                    inferred_mutations, mutated_buffers,
                )
                n_mutations = inferred_mutations
        elif inferred_mutations != n_mutations and _config.verbose:
            logger.info(
                "Mutation count graph-inferred %s vs observed buffer "
                "mutations %s (%s)",
                inferred_mutations, n_mutations, mutated_buffers,
            )
        if live_capture:
            # Restore after mutation detection, which needs the buffer diffs.
            _restore_buffers(capture_model, buffer_snapshot)
            _restore_param_grads(capture_model, grad_snapshot)
        del capture_model

        # One raw entry per non-param placeholder in primal order: an int is the call position, None an
        # unmatched tensor (filled with an omitted-default position). A 'symint' slot stays None and
        # must not take a default position, or install routes a baked constant into a tensor slot.
        user_input_order = None
        _uio_raw = getattr(capture, '_user_input_ordering', None)
        _lifted_consts = getattr(capture, '_lifted_const_values', None) or {}
        if _lifted_consts and use_dynamic:
            # Dynamic variants leave shapes out of the key, so a snapshot from one shape (a seq-len
            # dependent BlockMask) could be replayed at another. Static variants re-key.
            logger.warning(
                "Variant '%s' is dynamic AND has lifted-constant inputs; the "
                "frozen snapshots do not participate in shape guards and may "
                "go stale across sequence lengths. Prefer dynamic=False for "
                "models whose lifted globals depend on input shape.",
                suffix,
            )
        if _uio_raw:
            present = {p for p in _uio_raw if isinstance(p, int)}
            missing_defaults = iter(
                i for i, name in enumerate(self._orig_forward_params)
                if i not in present
            )
            user_input_order = []
            for _uid, pos in enumerate(_uio_raw):
                if isinstance(pos, int):
                    user_input_order.append(pos)
                elif pos == 'symint':
                    user_input_order.append(None)
                elif _uid in _lifted_consts:
                    # A lifted module-global tensor, bound as a constant: no default position.
                    user_input_order.append("const")
                else:
                    user_input_order.append(next(missing_defaults, None))

        # None = user input, str = param/buffer path; read by standalone training-loop generation.
        serializable_primal_names = list(capture.primal_names) if capture.primal_names else []

        self._persist_capture(
            capture,
            cache_path,
            suffix,
            {
                "model": type(self._model).__qualname__,
                "cache_key": self._cache_key,
                "variant": suffix,
                "variant_guard_spec": _json_compatible(key[4] if len(key) > 4 else ()),
                "forward_source_hash": self._forward_source_hash,
                "n_params": sum(p.numel() for p in self._model.parameters()),
                "num_real_outputs": _config.num_real_outputs,
                "num_mutations": n_mutations,
                "mutated_buffers": mutated_buffers,
                "input_shapes": input_shapes,
                "dynamic": use_dynamic,
                "user_input_order": user_input_order,
                "primal_names": serializable_primal_names,
            },
            lifted_consts=_lifted_consts,
            log_prefix="Saved aten cache",
        )

        if skip_load:
            return None, key, cache_path

        # With offloading and an imminent exit, reuse the aot_eager model (offloading baked in); the
        # unfused aten model would OOM where inductor is needed to fit.
        if _config.offload_saved and _config.exit_after_capture > 0:
            compiled_model = getattr(capture, '_compiled', None)
            if compiled_model is not None:
                return compiled_model, key, cache_path

        return self._load_variant(cache_path, key), key, cache_path


# Inner-fn recording, during the first step() of an inner-compiled optimizer.
_recording_inner_calls: bool = False
_recording_optimizer: Any = None
_inner_call_records: list[dict] = []

_real_optimizer_init: Callable | None = None
_optimizer_captured: dict[int, dict] = {}
_registered_optimizers: dict[int, dict] = {}
_patched_optimizer_instances: dict[int, object] = {}
_optimizer_refs: dict[int, weakref.ReferenceType] = {}

from torch_graph._ai_optimizer import (  # noqa: E402, F401  (re-exports)
    _bind_original_step,
    _bind_step,
    _do_optimizer_capture,
    _has_inner_compiled_fns,
    _load_optimizer_replay,
    _on_optimizer_gc,
    _optimizer_cache_key,
    _patch_optimizer,
    _patched_optimizer_init,
    _split_bound_method,
    _stable_optimizer_value,
    _track_optimizer_weakref,
    _unpatch_optimizer,
    _wrap_optimizer_step,
    register_optimizer,
)

register_optimizer.__module__ = __name__   # it is documented here, so help() and reprs name it here


@_capture_entry
def _patched_compile(model_or_fn=None, **kwargs):
    if _capture_depth > 0 and _real_torch_compile is not None:
        return _real_torch_compile(model_or_fn, **kwargs)

    if model_or_fn is None:
        def decorator(fn):
            return _patched_compile(fn, **kwargs)
        return decorator

    if isinstance(model_or_fn, nn.Module):
        return _CompiledModelProxy(model_or_fn, kwargs)
    if callable(model_or_fn):
        from torch_graph._ai_fn_proxy import _CompiledFnProxy
        return _CompiledFnProxy(model_or_fn, kwargs)
    raise TypeError(
        f"torch.compile expects nn.Module or callable, got {type(model_or_fn)}"
    )


@_capture_entry
def patch() -> None:
    """Monkey-patch torch.compile and Optimizer.step."""
    global _real_torch_compile, _custom_op_tracker_active
    if _real_torch_compile is not None:
        return

    from torch_graph.custom_ops import _acquire_op_tracker

    _acquire_op_tracker()
    _custom_op_tracker_active = True
    _real_torch_compile = getattr(torch.compile, "_torch_graph_original", torch.compile)
    _patched_compile._torch_graph_original = _real_torch_compile
    torch.compile = _patched_compile
    _patch_optimizer()

    if _config.verbose:
        logger.info("Patched torch.compile + Optimizer.step → aten capture/install")


@_capture_entry
def unpatch() -> None:
    """Restore the original torch.compile and Optimizer.__init__."""
    global _real_torch_compile, _capture_depth, _call_count, _custom_op_tracker_active
    global _recording_inner_calls, _recording_optimizer
    _capture_depth = 0
    _call_count = 0
    _recording_inner_calls = False
    _recording_optimizer = None
    _inner_call_records.clear()
    _write_training_summary()  # before the losses it records are cleared
    _step_losses.clear()
    global _summary_path
    _summary_path = None
    orig_compile = _real_torch_compile or getattr(torch.compile, "_torch_graph_original", None)
    if orig_compile is not None:
        torch.compile = orig_compile
        _real_torch_compile = None
    _unpatch_optimizer()
    if _custom_op_tracker_active:
        from torch_graph.custom_ops import _release_op_tracker

        _release_op_tracker()
        _custom_op_tracker_active = False
    # Restore the flex_attention HOP the compile_hop path patched; otherwise the compiled binding
    # leaks into later flex_attention users.
    try:
        from torch_graph.install import _restore_flex_attention
        _restore_flex_attention()
    except Exception as e:
        if _config.verbose:
            logger.warning(f"_restore_flex_attention failed: {e}")
    if _config.verbose:
        logger.info("Restored original torch.compile + Optimizer.__init__")


@_capture_entry
def reset() -> None:
    """Clear all captured state; call after unpatch() for a fresh capture cycle."""
    _installed.clear()
    _optimizer_captured.clear()
    _optimizer_refs.clear()


def status() -> str:
    """Return a summary of all installed aten replacements."""
    if not _installed:
        return "No aten replacements installed."
    lines = [f"{len(_installed)} aten replacement(s) installed:"]
    for entry in _installed.values():
        src = entry.source
        if entry.cache_path:
            src += f" ({entry.cache_path})"
        lines.append(f"  [{entry.kind}] {entry.name}: {src}")
    return "\n".join(lines)


def install_from_file(
    model: nn.Module,
    aten_path: str | Path,
    *,
    num_real_outputs: int | None = None,
    validate: bool = True,
    num_mutations: int | None = None,
    mutated_buffers: list[str] | None = None,
    user_input_order: list[int | None] | None = None,
) -> None:
    """Load an aten .py and install it onto a model, without caching. The mutation layout comes
    from explicit kwargs, else the .meta sidecar, else 0 for a buffer-free model; otherwise it
    refuses."""
    from torch_graph.install import _install_transaction, _restore_binding, _MISSING_BINDING
    with _install_transaction(model) as rollback:
        module_name = f"_torch_graph_aten_{Path(aten_path).stem}"
        rollback.callback(_restore_binding, sys.modules, module_name,
                          sys.modules.get(module_name, _MISSING_BINDING))
        rollback.callback(_restore_binding, _installed, id(model),
                          _installed.get(id(model), _MISSING_BINDING))
        path = Path(aten_path)
        if not path.exists():
            raise FileNotFoundError(f"Aten file not found: {path}")

        aten_mod = _load_aten_module(path)
        if aten_mod is None:
            raise ValueError(f"Failed to load aten module from {path}")

        from torch_graph.install import _parse_param_paths
        param_paths = _parse_param_paths(aten_mod)

        if not param_paths:
            raise ValueError(
                f"Cannot determine parameter mapping from {path}. "
                f"Ensure the file has a 'Parameter mapping:' section."
            )

        if validate:
            _validate_model_shapes(model, aten_mod, param_paths)

        meta = _read_meta(path)
        num_real = num_real_outputs
        if num_real is None:
            num_real = meta.get("num_real_outputs")
        if num_real is None:
            num_real = 1
        if hasattr(aten_mod, 'NUM_REAL_OUTPUTS'):
            num_real = aten_mod.NUM_REAL_OUTPUTS
        caller_asserted = num_mutations is not None or mutated_buffers is not None
        sidecar_asserted = "num_mutations" in meta or "mutated_buffers" in meta
        if not caller_asserted and not sidecar_asserted:
            has_buffers = any(True for _ in model.named_buffers(remove_duplicate=False))
            if has_buffers:
                raise RuntimeError(
                    f"install_from_file({path}) needs the mutation layout for a "
                    "model with buffers, because it is not embedded in the aten "
                    ".py file. Provide it via (a) the adjacent .meta sidecar "
                    "(export_aten_program writes one automatically for "
                    "single-fragment captures; re-export if this file predates "
                    "that), or (b) explicit num_mutations=/mutated_buffers= "
                    "kwargs (num_mutations=0 is correct for read-only buffers "
                    "such as causal masks or RoPE caches)."
                )
            logger.warning(
                "install_from_file(%s) found no mutation layout (caller kwargs "
                "or .meta sidecar); assuming no functionalized mutations and "
                "default user-input ordering.",
                path,
            )
        if num_mutations is None:
            if mutated_buffers is not None:
                num_mutations = len(mutated_buffers)
            else:
                num_mutations = meta.get("num_mutations", 0)
        n_mutations = num_mutations
        if mutated_buffers is None:
            mutated_buffers = meta.get("mutated_buffers", [])
        if user_input_order is None:
            user_input_order = meta.get("user_input_order")

        lifted_consts = None
        if user_input_order and "const" in user_input_order:
            _consts_path = _lifted_consts_path(path)
            if not _consts_path.exists():
                raise FileNotFoundError(
                    f"{path} declares lifted-constant input slots but the "
                    f"sidecar {_consts_path} is missing. Re-export/re-capture "
                    "to regenerate it."
                )
            lifted_consts = _load_lifted_consts(_consts_path, model)

        _install_model_from_module(
            model, aten_mod,
            param_paths=param_paths,
            num_real_outputs=num_real,
            num_mutations=n_mutations,
            mutated_buffers=mutated_buffers,
            user_input_order=user_input_order,
            lifted_consts=lifted_consts,
        )

        _installed[id(model)] = _InstalledEntry(
            name=type(model).__name__,
            kind="model",
            cache_path=str(path),
            source="loaded_from_disk",
            param_paths=param_paths,
        )

        if _config.verbose:
            logger.info(f"Installed {path} onto {type(model).__name__}")


def install_fn_from_file(
    aten_path: str | Path,
    *,
    fn_name: str | None = None,
) -> Callable:
    """Load fn_name, else forward, else the first public callable from an aten .py."""
    path = Path(aten_path)
    if not path.exists():
        raise FileNotFoundError(f"Aten file not found: {path}")

    aten_mod = _load_aten_module(path)
    if aten_mod is None:
        raise ValueError(f"Failed to load aten module from {path}")

    if fn_name and hasattr(aten_mod, fn_name):
        return getattr(aten_mod, fn_name)

    fn = _find_forward_in_module(aten_mod)
    if fn is not None:
        return fn

    raise ValueError(f"No callable found in {path}")


patch()
