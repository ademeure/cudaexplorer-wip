"""Shared base class for _CompiledModelProxy and _CompiledFnProxy."""

from __future__ import annotations

import importlib
import types
from pathlib import Path
from typing import Any, Callable


def _ai_mod():
    return importlib.import_module("torch_graph.auto_install")


class _CompiledProxyBase:
    """Common dispatch, cache-load, single-fragment capture, and export logic
    shared by ``_CompiledModelProxy`` and ``_CompiledFnProxy``.

    Each subclass sets ``_lookup_module`` to the module it is defined in, and the shared methods
    read their collaborators (logger, _write_meta, _load_aten_module, _try_load_from_cache, ...)
    from that module at call time. So patching ``auto_install._write_meta`` reaches the model
    proxy and patching ``_ai_fn_proxy._write_meta`` reaches the function proxy, as before the
    extraction. ``_config`` and ``_installed`` always come from auto_install."""

    _lookup_module: types.ModuleType
    _compile_kwargs: dict
    _variants: dict

    def _use_dynamic(self) -> bool:
        return self._compile_kwargs.get("dynamic", _ai_mod()._config.dynamic)

    def _warn_unspecable(self, type_name: str, msg: str, label: Callable[[], str]) -> None:
        """Log msg % (label(), type_name) on the subclass's schedule (_claim_unspecable_warning).
        The label is built only when the warning is logged."""
        if self._claim_unspecable_warning(type_name):
            self._lookup_module.logger.warning(msg, label(), type_name)

    def _claim_unspecable_warning(self, type_name: str) -> bool:
        raise NotImplementedError

    def _register_installed(
        self,
        target_obj: Any,
        *,
        name: str,
        kind: str,
        cache_path: str | None,
        source: str,
    ) -> None:
        _ai_mod()._installed[id(target_obj)] = self._lookup_module._InstalledEntry(
            name=name,
            kind=kind,
            cache_path=cache_path,
            source=source,
        )

    def _run_capture(
        self,
        capture_aten_graphs: Callable[..., tuple[Any, Any]],
        target: Any,
        capture_args: tuple,
        capture_kwargs: dict[str, Any],
        *,
        on_error: Callable[[], None] | None = None,
        **capture_options: Any,
    ) -> tuple[Any, Any, list]:
        """Run capture_aten_graphs with exactly the caller's options. on_error runs when the
        capture raises. The caller imports capture_aten_graphs and export_aten_program together
        at the start of its _capture_variant and passes each in, so both are the functions bound
        at that moment, whatever the capture does to torch_graph.export."""
        m = self._lookup_module
        try:
            with m._real_torch_compile_ctx(), \
                    m._collect_aot_mutated_input_indices() as aot_mut_records:
                output, capture = capture_aten_graphs(
                    target, *capture_args, **capture_options, **capture_kwargs,
                )
        except Exception:
            if on_error is not None:
                on_error()
            raise
        return output, capture, aot_mut_records

    def _check_forward_fragments(
        self,
        capture: Any,
        *,
        no_graphs_msg: str,
        multi_fragment_msg: Callable[[int], str],
        on_multi_fragment: Callable[[], None] | None = None,
    ) -> None:
        """Raise unless the capture has exactly one forward fragment. on_multi_fragment runs
        before the multi-fragment error only, not when nothing was captured."""
        if not capture.forward_graphs:
            raise RuntimeError(no_graphs_msg)
        if len(capture.forward_graphs) > 1:
            if on_multi_fragment is not None:
                on_multi_fragment()
            raise RuntimeError(multi_fragment_msg(len(capture.forward_graphs)))

    def _export_capture(
        self,
        export_aten_program: Callable[..., Any],
        capture: Any,
        cache_path: Path,
        *,
        skip_pt: bool,
        skip_weight_stubs: bool,
    ) -> None:
        cache_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        export_aten_program(
            capture,
            str(cache_path),
            include_test_harness=False,
            skip_pt=skip_pt,
            skip_weight_stubs=skip_weight_stubs,
        )

    def _persist_capture(
        self,
        capture: Any,
        cache_path: Path,
        suffix: str,
        meta_payload: dict[str, Any],
        *,
        lifted_consts: dict | None = None,
        log_prefix: str | None = None,
        **artifact_options: Any,
    ) -> None:
        """Write the .meta sidecar, the lifted-constant sidecar and the optional artifacts of an
        exported capture. log_prefix, when given, is logged right after the .meta write."""
        m = self._lookup_module
        m._write_meta(cache_path, meta_payload)
        if log_prefix is not None and _ai_mod()._config.verbose:
            m.logger.info(f"{log_prefix}: {cache_path}")
        if lifted_consts:
            # Keyed by non-param slot uid (str for torch.save); read by _load_variant.
            consts_path = m._lifted_consts_path(cache_path)
            m.torch.save({str(k): v.cpu() for k, v in lifted_consts.items()},
                         consts_path)
        m._save_capture_artifacts(capture, cache_path, suffix, **artifact_options)

    def _load_cached_module(
        self,
        cache_path: Path,
        *,
        meta_check: Callable[[dict[str, Any], bool], bool] | None = None,
        log_label: str | None = None,
    ) -> tuple[types.ModuleType | None, dict[str, Any], bool] | None:
        """(module, meta, user_modified), or None when meta_check rejects the cache. The module
        is None when the file does not compile; each caller decides what that means."""
        m = self._lookup_module
        meta, meta_ok, _ = m._read_meta_status(cache_path)
        user_modified = (not meta_ok) or m._has_user_modified_from_meta(cache_path, meta)
        if meta_check is not None and not meta_check(meta, user_modified):
            return None
        if _ai_mod()._config.verbose:
            tag = " (user-modified)" if user_modified else ""
            label = "" if log_label is None else f" for {log_label}"
            m.logger.info(f"Loading aten{tag}{label}: {cache_path}")
        return m._load_aten_module(cache_path), meta, user_modified

    def _resolve_or_capture(
        self,
        cache_path: Path,
        loader_fn: Callable[[Path], Any],
        label: str,
        *,
        legacy_path: Path | list[Path] | tuple[Path, ...] | None = None,
        recover_on_error: bool = True,
        capture_fn: Callable[[], Any],
    ) -> tuple[bool, Any]:
        """(True, cached result) on a cache hit, else (False, capture_fn())."""
        loaded = self._lookup_module._try_load_from_cache(
            cache_path,
            loader_fn,
            label,
            legacy_path=legacy_path,
            has_variants=bool(self._variants),
            recover_on_error=recover_on_error,
        )
        if loaded is not None:
            return True, loaded
        return False, capture_fn()
