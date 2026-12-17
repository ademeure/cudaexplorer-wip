"""The proxy torch.compile returns for a plain function (optimizer steps and their helpers)."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

import torch_graph.auto_install as _ai
# The shared base reads several of these names through this module (_lookup_module), so a test
# that patches one here still reaches the capture path.
from torch_graph._ai_files import (
    _cleanup_partial_cache,
    _find_forward_in_module,
    _has_user_modified_from_meta,
    _read_meta_status,
    _write_meta,
)
from torch_graph._ai_keys import (
    _UnspecableArgError,
    _call_ref_value,
    _copy_to_call_ref,
    _fn_cache_key,
    _fn_variant_key,
    _fn_variant_suffix,
    _normalize_call_ref,
)
from torch_graph._ai_proxy_base import _CompiledProxyBase
from torch_graph._ai_replay import _match_arg_to_optimizer
from torch_graph._aot_mutation import _collect_aot_mutated_input_indices
from torch_graph._utils import _count_fx_outputs
from torch_graph.auto_install import (
    _COMPILED_FN_CACHE_SCHEMA,
    _InstalledEntry,
    _cache_path,
    _capture_entry,
    _load_aten_module,
    _real_torch_compile_ctx,
    _save_capture_artifacts,
    _try_load_from_cache,
    logger,
)


@dataclass
class _FnVariantEntry:
    forward: Callable
    source: str
    cache_path: str | None = None
    num_mutations: int = 0
    arg_to_placeholder: list[int | None] = field(default_factory=list)
    mutated_arg_indices: list[int] = field(default_factory=list)
    input_refs_by_placeholder: list[list[Any] | tuple[str, Any] | None] = field(default_factory=list)
    mutated_input_refs: list[list[Any] | tuple[str, Any]] = field(default_factory=list)
    original_returns: bool = False
    symint_specs: list[tuple[int, int]] = field(default_factory=list)
    symint_input_refs: list[list[Any] | tuple[int, list[Any] | tuple[str, Any], int]] = field(default_factory=list)
    # [(call ref, ...)] sorted by placeholder index, built on the first call.
    _call_order: list[Any] | None = field(default=None, repr=False)
    _symint_by_ph: dict[int, tuple[Any, int]] | None = field(default=None, repr=False)

    def get_call_order(self) -> list[Any]:
        if self._call_order is None:
            if self.input_refs_by_placeholder:
                self._call_order = [
                    _normalize_call_ref(ref)
                    for ref in self.input_refs_by_placeholder
                    if ref is not None
                ]
            else:
                self._call_order = [
                    call_idx
                    for _, call_idx in sorted(
                        ((ph_idx, call_idx)
                         for call_idx, ph_idx in enumerate(self.arg_to_placeholder)
                         if ph_idx is not None),
                        key=lambda x: x[0],
                    )
                ]
        return self._call_order

    def get_symint_by_ph(self) -> dict[int, tuple[Any, int]]:
        if self._symint_by_ph is None:
            out: dict[int, tuple[Any, int]] = {}
            for item in self.symint_input_refs:
                ph_idx, ref, dim_idx = item
                out[int(ph_idx)] = (ref, int(dim_idx))
            self._symint_by_ph = out
        return self._symint_by_ph


class _CompiledFnProxy(_CompiledProxyBase):
    """Wraps a @torch.compile'd function. aot_autograd functionalizes in-place mutations, so the
    wrapper copy_()s the returned values back into the mutated args; non-tensor args are baked
    constants."""

    _lookup_module = sys.modules[__name__]

    def __init__(self, fn: Callable, compile_kwargs: dict):
        self._fn = fn
        self._compile_kwargs = compile_kwargs
        self._cache_key = _fn_cache_key(fn)
        self._variants: dict[tuple, _FnVariantEntry] = {}

    @_capture_entry
    def __call__(self, *args, **kwargs):
        # Match now, before the inner fn's in-place mutations scramble stacked tensors.
        if _ai._recording_inner_calls and _ai._recording_optimizer is not None:
            arg_roles = []
            for a in args:
                role = _match_arg_to_optimizer(
                    a, _ai._recording_optimizer, prior_stacked_roles=arg_roles
                )
                # Snapshot optimizer_attr values — they may differ between
                # calls (muon LR prescaling refills _muon_lr_t per group).
                if role["role"] == "optimizer_attr" and isinstance(a, torch.Tensor):
                    try:
                        role["captured_value"] = a.item()
                    except Exception:
                        role["captured_value"] = a.clone().detach()
                arg_roles.append(role)
            _ai._inner_call_records.append({
                "proxy": self,
                "arg_roles": arg_roles,
            })

        # Inside a capture, let dynamo trace the original function.
        if _ai._capture_depth > 0:
            return self._fn(*args, **kwargs)

        try:
            key = self._dispatch_key(args, kwargs)
        except _UnspecableArgError as e:
            self._warn_unspecable(
                e.type_name,
                "%s: argument of type %r has no stable content "
                "fingerprint; running the original function and "
                "skipping aten capture/replay for such calls.",
                self._fn_name,
            )
            return self._fn(*args, **kwargs)
        variant = self._variants.get(key)
        if variant is None:
            return self._first_call(key, args, kwargs)
        self._mark_installed(variant)
        return self._call_variant(variant, args, kwargs)

    def _first_call(self, key, args, kwargs):
        fn_name = self._fn_name()
        suffix = _fn_variant_suffix(key)
        cache_path = _cache_path(self._cache_key, suffix)

        def _capture_or_fallback():
            # Registration stays inside the try: if it fails, the capture falls back to eager too.
            try:
                variant, output = self._capture_variant(
                    key, args, kwargs, cache_path, fn_name
                )
                self._variants[key] = variant
                self._mark_installed(variant)
                return output
            except Exception as e:
                logger.warning(
                    f"Failed to capture aten for {fn_name} variant '{suffix}': {e}. "
                    "Falling back to eager."
                )
                _cleanup_partial_cache(cache_path)

            variant = self._fallback_eager(fn_name)
            self._variants[key] = variant
            self._mark_installed(variant)
            return self._call_variant(variant, args, kwargs)

        variant = self._load_cached_variant(args, cache_path, fn_name)
        if variant is None:
            return _capture_or_fallback()
        self._variants[key] = variant
        self._mark_installed(variant)
        return self._call_variant(variant, args, kwargs)

    def _load_cached_variant(
        self,
        args,
        cache_path: Path,
        fn_name: str,
    ) -> _FnVariantEntry | None:
        # The cache half of the shared _resolve_or_capture: a miss captures nothing here and gives None.
        _hit, variant = self._resolve_or_capture(
            cache_path,
            lambda p: self._load_from_disk(p, fn_name, args),
            fn_name,
            legacy_path=_cache_path(self._cache_key),
            recover_on_error=False,
            capture_fn=lambda: None,
        )
        return variant

    def _claim_unspecable_warning(self, type_name: str) -> bool:
        # Once per proxy, whatever the type; the flag is absent until the first warning.
        if getattr(self, '_unspecable_warned', False):
            return False
        self._unspecable_warned = True
        return True

    def _dispatch_key(self, args, kwargs) -> tuple:
        return _fn_variant_key(args, kwargs, self._use_dynamic())

    def _fn_name(self) -> str:
        return getattr(self._fn, '__qualname__', str(self._fn))

    def _is_cached_schema_valid(
        self, cache_path: Path, meta: dict, user_modified: bool,
    ) -> bool:
        cached_schema = meta.get("schema_version", 1)
        if cached_schema != _COMPILED_FN_CACHE_SCHEMA and not user_modified:
            if _ai._config.verbose:
                logger.info(
                    f"Cache at {cache_path} has schema_version={cached_schema}, "
                    f"expected {_COMPILED_FN_CACHE_SCHEMA}; re-capturing."
                )
            return False
        return True

    def _load_from_disk(
        self,
        cache_path: Path,
        fn_name: str,
        args,
    ) -> _FnVariantEntry | None:
        # Reject generated caches from older schemas; user-modified files always load.
        loaded = self._load_cached_module(
            cache_path,
            meta_check=lambda m, umod: self._is_cached_schema_valid(
                cache_path, m, umod
            ),
            log_label=fn_name,
        )
        if loaded is None:
            return None
        aten_mod, meta, _ = loaded
        forward_fn = _find_forward_in_module(aten_mod)
        if forward_fn is None:
            return None

        if _ai._config.compile_aten:
            _compile_fn = _ai._real_torch_compile or torch.compile
            forward_fn = _compile_fn(forward_fn, backend="inductor")

        num_mutations = meta.get("num_mutations", 0)
        mutated_arg_indices = meta.get("mutated_arg_indices", [])
        arg_to_placeholder = meta.get("arg_to_placeholder", [])
        input_refs_by_placeholder = meta.get("input_refs_by_placeholder", [])
        mutated_input_refs = meta.get("mutated_input_refs", [])
        original_returns = meta.get("original_returns", False)
        symint_specs = [tuple(s) for s in meta.get("symint_specs", [])]
        symint_input_refs = meta.get("symint_input_refs", [])

        if not arg_to_placeholder:
            ph = 0
            arg_to_placeholder = []
            for i, a in enumerate(args):
                if isinstance(a, torch.Tensor):
                    arg_to_placeholder.append(ph)
                    ph += 1
                else:
                    arg_to_placeholder.append(None)

        return _FnVariantEntry(
            forward=forward_fn,
            source="loaded_from_disk",
            cache_path=str(cache_path),
            num_mutations=num_mutations,
            arg_to_placeholder=arg_to_placeholder,
            mutated_arg_indices=mutated_arg_indices,
            input_refs_by_placeholder=input_refs_by_placeholder,
            mutated_input_refs=mutated_input_refs,
            original_returns=original_returns,
            symint_specs=symint_specs,
            symint_input_refs=symint_input_refs,
        )

    def _build_fn_capture_inputs(self, args, kwargs):
        unwrapped = self._fn
        if hasattr(unwrapped, '__wrapped__'):
            unwrapped = unwrapped.__wrapped__

        call_refs: list[tuple[str, Any]] = []
        flat_inputs: list[torch.Tensor] = []
        for i, value in enumerate(args):
            if isinstance(value, torch.Tensor):
                call_refs.append(("arg", i))
                flat_inputs.append(value)
        for name, value in (kwargs or {}).items():
            if isinstance(value, torch.Tensor):
                call_refs.append(("kwarg", name))
                flat_inputs.append(value)

        args_template = list(args)
        kwargs_template = dict(kwargs or {})

        def _wrapped_for_capture(*flat_args):
            rebuilt_args = list(args_template)
            rebuilt_kwargs = dict(kwargs_template)
            for ref, value in zip(call_refs, flat_args):
                kind, key = ref
                if kind == "arg":
                    rebuilt_args[int(key)] = value
                else:
                    rebuilt_kwargs[key] = value
            return unwrapped(*rebuilt_args, **rebuilt_kwargs)

        tensor_clones = {i: a.clone() for i, a in enumerate(flat_inputs)}
        return call_refs, flat_inputs, tensor_clones, _wrapped_for_capture

    @staticmethod
    def _tensor_changed(after: torch.Tensor, before: torch.Tensor) -> bool:
        if after.dtype != before.dtype or after.shape != before.shape:
            return True
        if torch.equal(after, before):
            return False
        if after.is_floating_point() or after.is_complex():
            after_nan = torch.isnan(after)
            before_nan = torch.isnan(before)
            if not torch.equal(after_nan, before_nan):
                return True
            if bool(after_nan.any()):
                return not torch.equal(after[~after_nan], before[~before_nan])
        return True

    def _map_fn_inputs(self, capture, ph_nodes, input_refs_by_placeholder, args, kwargs, call_refs):
        fn_ordering = getattr(capture, '_fn_input_ordering', None)
        if fn_ordering is not None:
            arg_to_placeholder = [None] * len(args)
            for ph_idx, flat_idx in enumerate(fn_ordering):
                if ph_idx >= len(input_refs_by_placeholder):
                    continue
                if flat_idx is None or flat_idx >= len(call_refs):
                    continue
                ref = call_refs[flat_idx]
                input_refs_by_placeholder[ph_idx] = ref
                if ref[0] == "arg" and int(ref[1]) < len(arg_to_placeholder):
                    arg_to_placeholder[int(ref[1])] = ph_idx
            return fn_ordering, arg_to_placeholder

        n_symint_phs = sum(
            1 for n in ph_nodes
            if not isinstance(n.meta.get('val'), torch.Tensor)
        )
        ph = n_symint_phs
        arg_to_placeholder = []
        for i, value in enumerate(args):
            if isinstance(value, torch.Tensor):
                arg_to_placeholder.append(ph)
                if ph < len(input_refs_by_placeholder):
                    input_refs_by_placeholder[ph] = ("arg", i)
                ph += 1
            else:
                arg_to_placeholder.append(None)
        for name, value in (kwargs or {}).items():
            if isinstance(value, torch.Tensor):
                if ph < len(input_refs_by_placeholder):
                    input_refs_by_placeholder[ph] = ("kwarg", name)
                ph += 1
        return None, arg_to_placeholder

    @staticmethod
    def _resolve_fn_symints(ph_nodes, fn_ordering, call_refs):
        symint_specs: list[tuple[int, int]] = []
        symint_input_refs: list[tuple[int, tuple[str, Any], int]] = []
        if fn_ordering is None:
            return symint_specs, symint_input_refs
        for ph_idx, flat_idx in enumerate(fn_ordering):
            if flat_idx is not None:
                continue
            try:
                concrete = int(ph_nodes[ph_idx].meta.get('val'))
            except (TypeError, ValueError):
                continue
            for next_ph_idx in range(ph_idx + 1, len(fn_ordering)):
                next_call_idx = fn_ordering[next_ph_idx]
                if next_call_idx is None or next_call_idx >= len(call_refs):
                    continue
                t_meta = ph_nodes[next_ph_idx].meta.get('val')
                if not isinstance(t_meta, torch.Tensor):
                    continue
                ref = call_refs[next_call_idx]
                matched = False
                for d, s in enumerate(t_meta.shape):
                    try:
                        if int(s) == concrete:
                            symint_input_refs.append((ph_idx, ref, d))
                            if ref[0] == "arg":
                                symint_specs.append((int(ref[1]), d))
                            matched = True
                            break
                    except (TypeError, ValueError):
                        pass
                if matched:
                    break
        return symint_specs, symint_input_refs

    @staticmethod
    def _resolve_fn_mutations(
        fn_name: str,
        fn_ordering,
        flat_inputs: list[torch.Tensor],
        call_refs: list[tuple[str, Any]],
        ph_nodes,
        gm_for_count,
        aot_mut_records: list,
        num_mutations: int,
        mutated_flat_indices: list[int],
    ) -> tuple[int, list[tuple[str, Any]], list[int]]:
        if fn_ordering is not None and aot_mut_records:
            matching = [rec for rec in aot_mut_records if rec[0] == len(fn_ordering)]
            if matching:
                _, mutated_input_indices = matching[-1]
                exact: list[int] = []
                for input_idx in mutated_input_indices:
                    if 0 <= input_idx < len(fn_ordering):
                        flat_idx = fn_ordering[input_idx]
                        if flat_idx is not None and flat_idx < len(call_refs):
                            exact.append(flat_idx)
                if len(exact) == len(mutated_input_indices):
                    num_mutations = len(exact)
                    mutated_flat_indices = exact

        if num_mutations > 0 and fn_ordering is not None:
            ph_pos = {
                flat_idx: ph_idx
                for ph_idx, flat_idx in enumerate(fn_ordering)
                if flat_idx is not None
            }
            mutated_set = set(mutated_flat_indices)
            refined_indices: list[int] | None = None

            if len(mutated_set) < num_mutations:
                # Sentinel detection: fill each tensor arg with a distinct large value and see which outputs match.
                sentinel_inputs = []
                sentinel_vals: dict[int, float] = {}
                fill_val = 1000.0
                for ph_idx, flat_idx in enumerate(fn_ordering):
                    if flat_idx is None:
                        try:
                            sentinel_inputs.append(int(ph_nodes[ph_idx].meta.get('val')))
                        except (TypeError, ValueError):
                            sentinel_inputs.append(1)
                        continue
                    arg = flat_inputs[flat_idx]
                    if isinstance(arg, torch.Tensor) and arg.numel() > 1:
                        fill = fill_val if (arg.is_floating_point() or arg.is_complex()) else int(fill_val)
                        sentinel_inputs.append(torch.full(arg.shape, fill, dtype=arg.dtype, device=arg.device))
                        sentinel_vals[flat_idx] = float(fill_val)
                        fill_val += 1000.0
                    elif isinstance(arg, torch.Tensor):
                        sentinel_inputs.append(arg.clone())
                    else:
                        sentinel_inputs.append(arg)

                try:
                    sentinel_result = gm_for_count(*sentinel_inputs)
                    if not isinstance(sentinel_result, (tuple, list)):
                        sentinel_result = (sentinel_result,)
                    available = dict(sentinel_vals)
                    refined = []
                    for out_idx in range(num_mutations):
                        out_t = sentinel_result[out_idx]
                        if not isinstance(out_t, torch.Tensor) or not available:
                            refined = []
                            break
                        out_mean = out_t.float().mean().item()
                        best_call_idx = min(available, key=lambda c: abs(out_mean - available[c]))
                        if abs(out_mean - available[best_call_idx]) > 500.0:
                            logger.warning(
                                "%s: sentinel mutation matching is ambiguous "
                                "(output mean %.1f vs nearest fill %.1f) — "
                                "the mutated-arg mapping may be wrong.",
                                fn_name, out_mean, available[best_call_idx],
                            )
                        refined.append(best_call_idx)
                        del available[best_call_idx]
                    if len(refined) == num_mutations:
                        refined_indices = refined
                        mutated_set = set(refined)
                except Exception as e:
                    logger.debug("Sentinel mutation detection failed for %s: %s", fn_name, e)

            if refined_indices is None and len(mutated_set) < num_mutations:
                for _, flat_idx in sorted(
                    ((p, c) for p, c in enumerate(fn_ordering) if c is not None),
                    key=lambda x: x[0],
                ):
                    if flat_idx in mutated_set:
                        continue
                    arg = flat_inputs[flat_idx]
                    if not isinstance(arg, torch.Tensor) or arg.numel() <= 1:
                        continue
                    mutated_set.add(flat_idx)
                    if len(mutated_set) == num_mutations:
                        break

            mutated_flat_indices = (
                refined_indices
                if refined_indices is not None
                else sorted(mutated_set, key=lambda c: ph_pos.get(c, 999))
            )

        mutated_input_refs = [call_refs[i] for i in mutated_flat_indices if i < len(call_refs)]
        if num_mutations > 0 and len(mutated_input_refs) != num_mutations:
            raise RuntimeError(
                f"Cannot map {num_mutations} functionalized mutation output(s) "
                f"for {fn_name} back to live call inputs"
            )
        mutated_arg_indices = [int(ref[1]) for ref in mutated_input_refs if ref[0] == "arg"]
        return num_mutations, mutated_input_refs, mutated_arg_indices

    def _capture_variant(self, key, args, kwargs, cache_path: Path, fn_name: str):
        suffix = _fn_variant_suffix(key)
        if _ai._config.verbose:
            logger.info(f"Capturing aten for {fn_name} variant '{suffix}'...")

        from torch_graph.export import capture_aten_graphs, export_aten_program

        call_refs, flat_inputs, tensor_clones, wrapped_for_capture = (
            self._build_fn_capture_inputs(args, kwargs)
        )
        use_dynamic = self._use_dynamic()

        output, capture, _aot_mut_records = self._run_capture(
            capture_aten_graphs,
            wrapped_for_capture,
            tuple(flat_inputs),
            {},
            run_backward=False,
            dynamic=use_dynamic,
            record_real_tensors=_ai._config.record_real_tensors,
        )
        self._check_forward_fragments(
            capture,
            no_graphs_msg=f"No aten graphs captured for {fn_name}",
            multi_fragment_msg=lambda n: (
                f"{fn_name}: capture produced {n} forward fragments (graph break "
                "inside the compiled function); multi-fragment function replay is unsupported"
            ),
        )

        gm = capture.forward_graphs[0].graph_module
        fx_output_count = _count_fx_outputs(gm)
        original_returns = output is not None

        changed_flat_indices = sorted(
            i for i, clone in tensor_clones.items()
            if self._tensor_changed(flat_inputs[i], clone)
        )
        if output is None:
            num_mutations = fx_output_count
        else:
            real_output_count = len(output) if isinstance(output, (tuple, list)) else 1
            num_mutations = max(0, fx_output_count - real_output_count)

        ph_nodes = [n for n in gm.graph.nodes if n.op == 'placeholder']
        input_refs_by_placeholder: list[tuple[str, Any] | None] = [None] * len(ph_nodes)
        fn_ordering, arg_to_placeholder = self._map_fn_inputs(
            capture, ph_nodes, input_refs_by_placeholder, args, kwargs, call_refs,
        )
        symint_specs, symint_input_refs = self._resolve_fn_symints(
            ph_nodes, fn_ordering, call_refs,
        )
        num_mutations, mutated_input_refs, mutated_arg_indices = self._resolve_fn_mutations(
            fn_name, fn_ordering, flat_inputs, call_refs, ph_nodes, gm,
            _aot_mut_records, num_mutations, changed_flat_indices,
        )

        # The exported forward() gets live tensors, so weight stubs would only burn CUDA memory at import
        # (~4.5 GB on a nanochat depth=24 step). The .pt is for inspection only and needs real values.
        self._export_capture(
            export_aten_program, capture, cache_path,
            skip_pt=_ai._config.skip_pt or not _ai._config.record_real_tensors,
            skip_weight_stubs=True,
        )

        if _ai._config.verbose:
            logger.info(f"Saved aten: {cache_path}")

        self._persist_capture(
            capture,
            cache_path,
            suffix,
            {
                "function": fn_name,
                "cache_key": self._cache_key,
                "variant": suffix,
                "num_mutations": num_mutations,
                "mutated_arg_indices": mutated_arg_indices,
                "arg_to_placeholder": arg_to_placeholder,
                "input_refs_by_placeholder": input_refs_by_placeholder,
                "mutated_input_refs": mutated_input_refs,
                "original_returns": original_returns,
                "symint_specs": symint_specs,
                "symint_input_refs": symint_input_refs,
                "dynamic": use_dynamic,
                # Bump when the exported layout changes incompatibly.
                "schema_version": _COMPILED_FN_CACHE_SCHEMA,
            },
            require_h5_functions=True,
        )

        aten_mod = _load_aten_module(cache_path)
        forward_fn = _find_forward_in_module(aten_mod)
        if forward_fn is None:
            raise RuntimeError(f"Exported aten file has no forward: {cache_path}")

        return _FnVariantEntry(
            forward=forward_fn,
            source="captured",
            cache_path=str(cache_path),
            num_mutations=num_mutations,
            arg_to_placeholder=arg_to_placeholder,
            mutated_arg_indices=mutated_arg_indices,
            input_refs_by_placeholder=input_refs_by_placeholder,
            mutated_input_refs=mutated_input_refs,
            original_returns=original_returns,
            symint_specs=symint_specs,
            symint_input_refs=symint_input_refs,
        ), output

    def _fallback_eager(self, fn_name: str) -> _FnVariantEntry:
        unwrapped = self._fn
        if hasattr(unwrapped, '__wrapped__'):
            unwrapped = unwrapped.__wrapped__

        if _ai._config.verbose:
            logger.info(f"Using eager (unwrapped) for {fn_name}")

        return _FnVariantEntry(
            forward=unwrapped,
            source="unwrapped",
        )

    def _mark_installed(self, variant: _FnVariantEntry) -> None:
        self._register_installed(
            self._fn,
            name=self._fn_name(),
            kind="function",
            cache_path=variant.cache_path,
            source=variant.source,
        )

    def _call_variant(self, variant: _FnVariantEntry, args, kwargs):
        if variant.source == "unwrapped":
            return variant.forward(*args, **kwargs)

        fx_inputs = []
        if variant.input_refs_by_placeholder:
            symint_by_ph = variant.get_symint_by_ph()
            for ph_idx, ref in enumerate(variant.input_refs_by_placeholder):
                if ref is not None:
                    fx_inputs.append(_call_ref_value(ref, args, kwargs))
                elif ph_idx in symint_by_ph:
                    sym_ref, dim_idx = symint_by_ph[ph_idx]
                    fx_inputs.append(
                        _call_ref_value(sym_ref, args, kwargs).shape[dim_idx]
                    )
        else:
            for call_idx, dim_idx in variant.symint_specs:
                fx_inputs.append(args[call_idx].shape[dim_idx])
            for call_ref in variant.get_call_order():
                if isinstance(call_ref, tuple):
                    fx_inputs.append(_call_ref_value(call_ref, args, kwargs))
                else:
                    fx_inputs.append(args[call_ref])

        result = variant.forward(*fx_inputs)

        if variant.num_mutations > 0:
            mutation_refs = variant.mutated_input_refs or [
                ("arg", i) for i in variant.mutated_arg_indices
            ]
            if isinstance(result, (tuple, list)):
                for out_idx, ref in enumerate(mutation_refs):
                    _copy_to_call_ref(ref, args, kwargs, result[out_idx])
                if variant.original_returns:
                    ret = result[variant.num_mutations:]
                    return ret[0] if len(ret) == 1 else ret
                return None
            _copy_to_call_ref(mutation_refs[0], args, kwargs, result)
            return None

        if isinstance(result, (tuple, list)) and len(result) == 1:
            return result[0]
        return result

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._fn, name)
