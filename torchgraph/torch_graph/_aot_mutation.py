"""Side-effect-free helpers for aot_autograd buffer-mutation layout inference: export needs them for
its .meta sidecar and must not import auto_install, which patches torch.compile on import.
auto_install re-exports every name here."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from pathlib import Path

import torch

from torch_graph._utils import _CaptureScope, _count_fx_outputs

_mutation_owner = ContextVar("torch_graph_mutation_owner", default=None)


def _compute_num_mutations(fg_gm, bg_gm) -> int:
    """Leading forward outputs that are functionalized buffer mutations: n_fw_outputs - n_tangents
    - n_bw_saved. Wrong here, BatchNorm stats silently never update."""
    import warnings

    if bg_gm is None:
        return 0
    n_fw = _count_fx_outputs(fg_gm)

    bw_phs = [n for n in bg_gm.graph.nodes if n.op == 'placeholder']
    n_tangents = sum(1 for p in bw_phs if 'tangent' in p.name)
    n_bw_saved = len(bw_phs) - n_tangents

    raw = n_fw - n_tangents - n_bw_saved
    if raw < 0:
        warnings.warn(
            f"_compute_num_mutations: computed negative mutation count "
            f"({raw}) from n_fw={n_fw}, n_tangents={n_tangents}, "
            f"n_bw_saved={n_bw_saved}; clamping to 0",
            stacklevel=2,
        )
    n_mutations = max(0, raw)
    if n_mutations > n_fw:
        warnings.warn(
            f"_compute_num_mutations: mutation count ({n_mutations}) exceeds "
            f"total forward outputs ({n_fw}); this likely indicates a "
            f"forward/backward graph mismatch",
            stacklevel=2,
        )
    return n_mutations


@contextlib.contextmanager
def _collect_aot_mutated_input_indices():
    """Collect aot_autograd's exact per-input out-of-graph mutation flags (n_inputs, [indices]) per
    metadata collection; the leading outputs are exactly those inputs' new values. Empty when
    aot internals are unavailable, so callers fail loud rather than guess."""
    with _CaptureScope() as scope:
        records: list[tuple[int, list[int]]] = []
        parent = _mutation_owner.get()
        while parent is not None and not parent[0].active:
            parent = parent[2]
        token = _mutation_owner.set((scope, records, parent))
        scope.callback(_mutation_owner.reset, token)
        if parent is not None and parent[0].active:
            yield records
        else:
            with _collect_mutation_metadata(scope, records):
                yield records


@contextlib.contextmanager
def _collect_mutation_metadata(scope, records):
    try:
        import torch._functorch._aot_autograd.collect_metadata_analysis as _cma
        import torch._functorch.aot_autograd as _aota
    except Exception:
        yield records
        return

    _orig = getattr(_cma, "run_functionalized_fw_and_collect_metadata", None)
    if _orig is None:
        yield records
        return

    # The leading forward mutation outputs (``result[:num_mutations]``) are the
    # new values of the inputs aot mutates OUT-OF-GRAPH — exactly
    # ``meta.mutated_inp_runtime_indices``, in that order. An input whose
    # mutation stays INSIDE the graph (MUTATED_IN_GRAPH) produces no leading
    # output, so a "mutates_data|mutates_metadata" filter OVER-records under
    # keep_input_mutations=True (the inductor path) and would fall back to the
    # structural guess even though the exact identity was available.
    try:
        from torch._functorch._aot_autograd.schemas import MutationType as _MutT
        _OUT_GRAPH = getattr(_MutT, "MUTATED_OUT_GRAPH", None)
    except Exception:
        _OUT_GRAPH = None

    def _out_graph_mutated_indices(meta, input_info):
        # Prefer aot's own precomputed list — it is the authoritative identity
        # for the leading mutation outputs, in output order.
        idxs = getattr(meta, "mutated_inp_runtime_indices", None)
        if idxs is not None:
            return list(idxs)
        # Fall back to filtering by the out-of-graph mutation type.
        if _OUT_GRAPH is not None:
            try:
                return [
                    i for i, info in enumerate(input_info)
                    if getattr(info, "mutation_type", None) == _OUT_GRAPH
                ]
            except Exception:
                pass
        # Last resort (older torch without the type/field): the legacy filter.
        # Correct whenever no mutation is kept in-graph (the default capture path
        # runs with keep_input_mutations=False, so every mutation is out-graph).
        return [
            i for i, info in enumerate(input_info)
            if getattr(info, "mutates_data", False)
            or getattr(info, "mutates_metadata", False)
        ]

    def _patched(*args, **kwargs):
        inner = _orig(*args, **kwargs)

        def _wrapper(*a, **k):
            meta = inner(*a, **k)
            try:
                input_info = getattr(meta, "input_info", None)
                owner = _mutation_owner.get()
                if input_info is not None and owner is not None:
                    mutated = _out_graph_mutated_indices(meta, input_info)
                    # Ancestors observe nested capture metadata: auto-install
                    # wraps export's collector and consumes the outer records.
                    while owner is not None:
                        if owner[0].active:
                            owner[1].append((len(input_info), list(mutated)))
                        owner = owner[2]
            except Exception:
                pass
            return meta

        return _wrapper

    # Only the outer capture patches bindings; nested owners reuse this
    # dispatcher. Each re-export keeps its own original callable.
    scope.patch(_cma, "run_functionalized_fw_and_collect_metadata", _patched)
    if hasattr(_aota, "run_functionalized_fw_and_collect_metadata"):
        scope.patch(_aota, "run_functionalized_fw_and_collect_metadata", _patched)
    yield records


def _last_matching_record(primal_names, mutated_records):
    if not mutated_records:
        return None
    n = len(primal_names)
    matching = [rec for rec in mutated_records if rec[0] == n]
    return matching[-1] if matching else None


def _exact_mutated_buffer_paths(
    primal_names: list,
    mutated_records: list[tuple[int, list[int]]],
    buffer_set: set[str],
) -> list[str] | None:
    """The mutated buffer paths in forward-output order from the metadata matching primal_names, or
    None."""
    rec = _last_matching_record(primal_names, mutated_records)
    if rec is None:
        return None
    # Last matching record wins (one forward metadata collection per capture).
    _, mutated_indices = rec
    n = len(primal_names)
    paths: list[str] = []
    for idx in mutated_indices:
        if 0 <= idx < n:
            name = primal_names[idx]
            if isinstance(name, str) and name in buffer_set:
                paths.append(name)
    return paths


def _exact_aot_mutation_count(
    primal_names: list,
    mutated_records: list[tuple[int, list[int]]],
) -> int | None:
    """The exact leading-mutation count, or None. The structural formula overcounts extra non-
    differentiable user outputs (a lifted module-level cache tensor), which would mis-slice the
    output and write the loss into a read-only buffer."""
    rec = _last_matching_record(primal_names, mutated_records)
    return None if rec is None else len(rec[1])


# export.py / install.py need these at RUNTIME, and importing auto_install
# patches torch.compile process-wide. auto_install re-exports all of them.

def _lifted_consts_path(cache_path: Path) -> Path:
    s = str(cache_path)
    if s.endswith(".py"):
        return Path(s[:-3] + "_consts.pt")
    return Path(cache_path).with_suffix(".consts.pt")


def _snapshot_buffers(model) -> dict[str, torch.Tensor]:
    snapshot: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, buf in model.named_buffers(remove_duplicate=False):
            snapshot[name] = buf.detach().clone()
    return snapshot


def _find_changed_buffer_paths(
    model,
    before: dict[str, torch.Tensor],
    primal_names: list,
) -> list[str]:
    """Buffers whose values changed during capture: count-based inference can mistake saved tensors
    for mutations on some attention graphs."""
    current = dict(model.named_buffers(remove_duplicate=False))
    changed: set[str] = set()
    with torch.no_grad():
        for name, buf in current.items():
            old = before.get(name)
            if old is None:
                changed.add(name)
                continue
            if old.shape != buf.shape or old.dtype != buf.dtype:
                changed.add(name)
                continue
            try:
                if not torch.equal(old.to(device=buf.device), buf.detach()):
                    changed.add(name)
            except Exception:
                changed.add(name)

    ordered: list[str] = []
    for name in primal_names:
        if name in changed and name not in ordered:
            ordered.append(name)
    for name in current:
        if name in changed and name not in ordered:
            ordered.append(name)
    return ordered


def _structural_mutated_buffer_paths(
    model, primal_names: list, n_mutations: int
) -> list[str]:
    """The first n_mutations buffer primals: the structural assignment, including unchanged buffers
    (a no-op BatchNorm update), kept positional with result[:n_mutations]."""
    if n_mutations <= 0:
        return []
    buffer_set = set(dict(model.named_buffers(remove_duplicate=False)).keys())
    buffer_paths: list[str] = []
    for name in primal_names:
        if isinstance(name, str) and name in buffer_set:
            buffer_paths.append(name)
        if len(buffer_paths) == n_mutations:
            break
    return buffer_paths
