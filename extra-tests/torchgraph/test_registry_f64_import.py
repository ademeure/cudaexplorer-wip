"""Regression: importing the FP64 registry must not mutate the base FP32 registry.

`registry_f64._f64_reg` rewrites scalar plan params float32 -> float64 for the
double-precision kernels. Those param dicts can be shared by reference with the
base `registry.OPS` plans (registry_candidate's copy path shallow-copies steps),
so without a deepcopy the rewrite silently flips ~37 base ops to float64 — an
order-dependent landmine that corrupts the FP32 gate and the equivalence harness.
This pins import as a pure no-op on the base registry.

Also pins the 2026-06-12 f64-gate fixes: loud out_dtype=float32 variant skips,
the view_dtype 2-words-per-element plan, and nan_to_num's dtype-dependent
context overlay (context_by_precision).
"""
import importlib.util

import pytest

# torch_graph.cuda_ref_kernels is kernelbox's registry (the kbox extra). Outside this repository
# (no rsi_core) a missing kernelbox skips this module; inside it the import must work.
if importlib.util.find_spec("rsi_core") is None:
    pytest.importorskip("kernelbox")


def test_importing_registry_f64_does_not_mutate_base():
    from torch_graph.cuda_ref_kernels import registry as base

    before = {name: repr(entry.get("plan")) for name, entry in base.OPS.items()}

    import torch_graph.cuda_ref_kernels.registry_f64 as f64  # noqa: F401  (side-effecting import)

    after = {name: repr(entry.get("plan")) for name, entry in base.OPS.items()}
    changed = [name for name in before if before[name] != after[name]]
    assert not changed, f"importing registry_f64 mutated base OPS plans for: {changed}"

    # And the f64 conversion itself still works (scalars promoted to float64).
    f64_with_scalar = [
        name for name in base.OPS
        if "'float32'" in before[name] and name in f64.OPS_F64
        and "'float64'" in repr(f64.OPS_F64[name].get("plan"))
    ]
    assert f64_with_scalar, "expected at least one f64 op to carry a float64 scalar param"


def test_f64_drops_out_dtype_float32_variants_loudly():
    """The matmul-family *_out_dtype_float32 variants test the f16/bf16->f32
    accumulation path; at precision=f64 aten itself rejects f64-in/f32-out, so
    the f64 entries must drop them AND record them in skip_variants (the gate
    turns that into SKIP lines + the manifest's variants_skipped_not_applicable
    field — loud, never silent)."""
    from torch_graph.cuda_ref_kernels.registry import OPS as BASE
    import torch_graph.cuda_ref_kernels.registry_f64 as f64

    for name in ("mm", "bmm", "addmm", "baddbmm"):
        base_tags = {
            v["tag"] for v in BASE[name]["semantic_variants"]
            if (v.get("argument_variants") or {}).get("out_dtype") == "float32"
        }
        assert base_tags, f"{name}: expected out_dtype=float32 variants in base"
        entry = f64.OPS_F64[name]
        skip = entry.get("skip_variants") or {}
        assert set(skip) == base_tags, (
            f"{name}: skip_variants {sorted(skip)} != base out_dtype_float32 "
            f"tags {sorted(base_tags)}")
        assert all(skip.values()), f"{name}: every skip needs a reason string"
        kept = {v["tag"] for v in entry.get("semantic_variants") or ()}
        assert not (kept & base_tags), f"{name}: dropped variants still present"
        # every other base variant is kept (skip only what has no f64 analogue)
        assert kept == {v["tag"] for v in BASE[name]["semantic_variants"]} - base_tags

    # No op outside the matmul family loses variants.
    unexpected = {
        name for name, entry in f64.OPS_F64.items()
        if entry.get("skip_variants")
        and name not in ("mm", "bmm", "addmm", "baddbmm")
    }
    assert not unexpected, f"unexpected skip_variants on: {unexpected}"


def test_f64_view_dtype_launches_two_words_per_element():
    """float64 storage viewed as int32 has TWO 4-byte words per element: the
    f64 entry's plan/threads/scalar/output spec must all scale by
    VIEW_DTYPE_WORDS = 2*n (the base mechanical conversion under-launched and
    under-allocated 2x -> gate failed on shape (n,) != (2n,))."""
    import torch_graph.cuda_ref_kernels.registry_f64 as f64

    entry = f64.OPS_F64["view_dtype"]
    plan = entry["plan"]
    assert plan["vars"]["VIEW_DTYPE_WORDS"] == "2*n"
    step = plan["steps"][0]
    assert step["threads"] == "VIEW_DTYPE_WORDS"
    scalar_exprs = [p.get("expr") for p in step["params"]
                    if isinstance(p, dict) and "scalar" in p]
    assert scalar_exprs == ["VIEW_DTYPE_WORDS"]
    assert entry["outputs"]({"n": 1024}) == ["int32;n=VIEW_DTYPE_WORDS"]

    # The base fp32 entry stays on n (one word per f32 element).
    from torch_graph.cuda_ref_kernels.registry import OPS as BASE
    assert "VIEW_DTYPE_WORDS" not in repr(BASE["view_dtype"]["plan"])


def test_nan_to_num_f64_context_overlay():
    """torch's posinf/neginf defaults are dtype-dependent (finfo max/lowest).
    Variants leaving them absent pin the f32 defaults in `context`; the f64
    overlay (context_by_precision['f64']) must carry DBL_MAX/-DBL_MAX so the
    f64 kernel matches the f64 reference. Present-arg variants need no overlay,
    and the fp32 context itself must stay untouched."""
    import torch
    from torch_graph.cuda_ref_kernels.registry import OPS as BASE

    f32_max = torch.finfo(torch.float32).max
    f64_max = torch.finfo(torch.float64).max
    for variant in BASE["nan_to_num"]["semantic_variants"]:
        args = variant["argument_variants"]
        overlay = (variant.get("context_by_precision") or {}).get("f64", {})
        if args["posinf"] == "absent":
            assert overlay["posinf"] == f64_max
            assert variant["context"]["posinf"] == pytest.approx(f32_max)
        else:
            assert "posinf" not in overlay
        if args["neginf"] == "absent":
            assert overlay["neginf"] == -f64_max
            assert variant["context"]["neginf"] == pytest.approx(-f32_max)
        else:
            assert "neginf" not in overlay
        # nan's default (0.0) is dtype-independent: never overlaid.
        assert "nan" not in overlay


def test_hidden_module_applies_f64_context_overlay():
    """End-to-end through the hidden task module: with a f64 precision
    override, _variant_context must return the overlaid values; without one,
    the fp32 context (no overlay) — the deployed-evaluator default."""
    import sys
    import torch
    from torch_graph.cuda_ref_kernels.aten_tasks import (
        HIDDEN_PREFIX, load_module)

    name = HIDDEN_PREFIX + "nan_to_num"
    sys.modules.pop(name, None)
    hidden = load_module(name)
    try:
        spec = next(s for s in hidden._semantic_variants
                    if s["tag"] == "defaults_absent")
        assert hidden._variant_context(spec)["posinf"] == pytest.approx(
            torch.finfo(torch.float32).max)
        hidden._validation_overrides = {"precision": "f64"}
        ctx = hidden._variant_context(spec)
        assert ctx["posinf"] == torch.finfo(torch.float64).max
        assert ctx["neginf"] == torch.finfo(torch.float64).min
        assert ctx["nan"] == 0.0
    finally:
        sys.modules.pop(name, None)
