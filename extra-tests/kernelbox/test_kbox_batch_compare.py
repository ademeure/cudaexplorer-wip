#!/usr/bin/env python3
"""GPU-free tests for the kbox_batch registry-gate comparison logic.

Covers these fixes:

1. `_verify` inf handling — any ±inf in `expected` used to make the whole
   magnitude check vacuous: inf positions stayed in the finite mask, so
   diff/allowed produced NaN, `excess.max()` propagated NaN, and
   `NaN > 0` is False — the failure branch never fired. Now NaN positions
   must match exactly, ±inf positions must match in sign, and the
   magnitude check runs over finite-both positions only.

2. `_gate_tolerances` — fuzz_atol/fuzz_rtol apply ONLY to the seed-0
   special-value case (matching the deployed MCP eval in
   `_gpu_eval_entry`); normal seeds gate at the tight base atol/rtol.
   Pre-fix the gate used fuzz_atol for ALL seeds, leaving the matmul
   family (fuzz_atol 4096-16384) value-ungated on normal inputs.
   2026-06-12 extensions: the same scoping now covers the --fuzz path
   (`_fuzz_case_tolerances`: rand_N variants gate tight) and the --probe
   path (tight, like the deployed probe); precision=f64 tightens the
   f32-measured budgets by `_F64_TIGHTEN` (docs/REGISTRY_GATE.md "FP64
   tolerance policy"); and the dead `atol >= 1e20` NaN/inf-mismatch
   carve-out was deleted (`_verify` now matches the deployed comparator's
   unconditional nonfinite-mismatch failure).

3. `_apply_precision_to_state` — precision=f64 rewrites float32-pinned
   output specs to float64 so the gate allocates 8-byte buffers for f64
   kernels (pre-fix: 2x out-of-bounds device writes + f32-reinterpreted
   read-back).

4. `_verify` f64 promotion — comparison runs in float64 when expected is
   float64, so sub-f32-resolution double-precision error is detectable.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pytest

pytest.importorskip("torch")  # the CPU suite has no torch; a KernelBox environment does

@pytest.fixture(scope="module")
def kbox_batch():
    import importlib
    return importlib.import_module("kernelbox.batch_cli")

# ── 1. Inf-aware comparison ───────────────────────────────────


def test_inf_in_expected_does_not_mask_finite_error(kbox_batch):
    """THE regression case from the finding: a matching inf at one
    position must not make every other element's error invisible."""
    import torch
    inf = float("inf")
    r = torch.tensor([inf, 999.0])
    e = torch.tensor([inf, 1.0])
    ok, msg = kbox_batch._verify(r, e, atol=1e-5)
    assert not ok
    assert "err=" in msg


def test_matching_inf_with_finite_in_tolerance_passes(kbox_batch):
    import torch
    inf = float("inf")
    r = torch.tensor([inf, -inf, 2.0])
    e = torch.tensor([inf, -inf, 2.0])
    ok, msg = kbox_batch._verify(r, e, atol=1e-5)
    assert ok, msg


def test_expected_inf_got_finite_fails(kbox_batch):
    """allowed = atol + rtol*inf = inf used to give excess = inf - inf
    = NaN — a kernel clamping inf to FLT_MAX silently passed."""
    import torch
    r = torch.tensor([3.4e38, 1.0])
    e = torch.tensor([float("inf"), 1.0])
    ok, msg = kbox_batch._verify(r, e, atol=1e-5)
    assert not ok
    assert "Inf@0" in msg


def test_got_inf_expected_finite_fails(kbox_batch):
    import torch
    r = torch.tensor([float("inf"), 1.0])
    e = torch.tensor([5.0, 1.0])
    ok, msg = kbox_batch._verify(r, e, atol=1e-5)
    assert not ok
    assert "Inf@0" in msg


def test_wrong_signed_inf_fails(kbox_batch):
    import torch
    r = torch.tensor([float("-inf")])
    e = torch.tensor([float("inf")])
    ok, msg = kbox_batch._verify(r, e, atol=1e-5)
    assert not ok
    assert "Inf@0" in msg


def test_nan_vs_inf_reports_nan_mismatch(kbox_batch):
    """One side NaN, other inf: it's a NaN-class mismatch and must be
    reported as such (the NaN check has priority)."""
    import torch
    r = torch.tensor([float("nan")])
    e = torch.tensor([float("inf")])
    ok, msg = kbox_batch._verify(r, e, atol=1e-5)
    assert not ok
    assert "NaN@0" in msg


def test_inf_mismatch_fails_at_any_atol(kbox_batch):
    """2026-06-12: the historical `atol >= 1e20` carve-out (which tolerated
    NaN — and briefly inf — mismatches) is GONE. Nonfinite mismatches
    fail at any tolerance, and the regenerated registry eliminated
    the 1e30/1e20 budgets that once justified the local divergence, so a
    kernel emitting inf where expected is finite must fail even at an
    astronomically loose atol."""
    import torch
    r = torch.tensor([3.4e38, 1.0])
    e = torch.tensor([float("inf"), 1.0])
    for atol in (1e20, 1e30):
        ok, msg = kbox_batch._verify(r, e, atol=atol)
        assert not ok
        assert "Inf@0" in msg


def test_nan_mismatch_fails_at_any_atol(kbox_batch):
    import torch
    r = torch.tensor([float("nan"), 1.0])
    e = torch.tensor([2.0, 1.0])
    for atol in (1e20, 1e30):
        ok, msg = kbox_batch._verify(r, e, atol=atol)
        assert not ok
        assert "NaN@0" in msg


def test_no_registry_budget_can_rearm_the_nonfinite_carveout():
    """Guard for the removed carve-out's re-arming condition: no registry
    entry (base, f64, ptx, ptx_fast) may carry an atol/fuzz_atol anywhere
    near the old 1e20 threshold — every op must keep a finite *measured*
    budget. If this trips, fix the budget; do NOT reintroduce a
    nonfinite-mismatch tolerance in _verify (the deployed eval has none)."""
    from kernelbox.ref_kernels.registry import OPS as BASE
    from kernelbox.ref_kernels.registry_f64 import OPS_F64
    from kernelbox.ref_kernels._registry_ptx import OPS_PTX
    from kernelbox.ref_kernels._registry_ptx_fast import OPS_FAST

    offenders = []
    for reg_name, ops in (("base", BASE), ("f64", OPS_F64),
                          ("ptx", OPS_PTX), ("ptx_fast", OPS_FAST)):
        for name, entry in ops.items():
            for key in ("atol", "fuzz_atol"):
                val = entry.get(key)
                if val is not None and val >= 1e20:
                    offenders.append(f"{reg_name}/{name}.{key}={val}")
    assert not offenders, offenders


def test_nan_mismatch_still_fails_with_inf_present(kbox_batch):
    import torch
    inf = float("inf")
    r = torch.tensor([inf, float("nan")])
    e = torch.tensor([inf, 1.0])
    ok, msg = kbox_batch._verify(r, e, atol=1e-5)
    assert not ok
    assert "NaN@1" in msg


# ── 4. f64 comparison resolution ──────────────────────────────


def test_f64_error_below_f32_resolution_detected(kbox_batch):
    """Pre-fix `_verify` downcast both sides to float32, so a 1e-9
    double-precision error read as exactly 0 — an 'f64' kernel secretly
    computing at f32 precision was undetectable."""
    import torch
    e = torch.ones(4, dtype=torch.float64)
    r = e + 1e-9
    ok, _ = kbox_batch._verify(r, e, atol=1e-12, rtol=0.0)
    assert not ok


def test_f64_bit_identical_passes(kbox_batch):
    import torch
    e = torch.full((4,), 1.0 / 3.0, dtype=torch.float64)
    ok, msg = kbox_batch._verify(e.clone(), e, atol=0.0, rtol=0.0)
    assert ok, msg


def test_fp32_comparison_unchanged(kbox_batch):
    """fp32-vs-fp32 still compares in float32 (historical behavior):
    a sub-f32 difference stays invisible at fp32 precision."""
    import torch
    e = torch.ones(4, dtype=torch.float32)
    r = (e.double() + 1e-9).float()  # rounds back to 1.0f
    ok, msg = kbox_batch._verify(r, e, atol=1e-12, rtol=0.0)
    assert ok, msg


# ── 2. Per-seed tolerance selection ───────────────────────────


_MM_LIKE = {"atol": 1e-2, "rtol": 1e-2, "fuzz_atol": 8192.0,
            "fuzz_rtol": 5e-2}


def test_seed0_uses_fuzz_tolerances(kbox_batch):
    atol, rtol = kbox_batch._gate_tolerances(_MM_LIKE, seed=0)
    assert atol == 8192.0
    assert rtol == 5e-2


def test_normal_seed_uses_base_tolerances(kbox_batch):
    for seed in (1, 2, 1234567):
        atol, rtol = kbox_batch._gate_tolerances(_MM_LIKE, seed=seed)
        assert atol == 1e-2
        assert rtol == 1e-2


def test_missing_rtol_falls_back_to_default(kbox_batch):
    op = {"atol": 1e-5, "fuzz_atol": 1.2e-5, "fuzz_rtol": 1.2e-5}
    atol, rtol = kbox_batch._gate_tolerances(op, seed=1)
    assert atol == 1e-5
    assert rtol == 1e-5


def test_missing_fuzz_atol_falls_back_to_atol(kbox_batch):
    op = {"atol": 1e-4}
    atol, rtol = kbox_batch._gate_tolerances(op, seed=0)
    assert atol == 1e-4
    assert rtol == 1e-5


def test_bf16_clamp_applies_to_both_branches(kbox_batch):
    op = {"atol": 1e-5, "fuzz_atol": 1.2e-5, "fuzz_rtol": 1.2e-5}
    for seed in (0, 1):
        atol, rtol = kbox_batch._gate_tolerances(op, seed, precision="bf16")
        assert atol == 2e-2
        assert rtol == 2e-2
    # ... without tightening an already-looser budget
    atol, _ = kbox_batch._gate_tolerances(_MM_LIKE, 0, precision="bf16")
    assert atol == 8192.0


# ── 2b. f64 tolerance tightening (2026-06-12 policy) ──────────
#
# OPS_F64 clones the base FP32 entries, so its budgets are f32-measured —
# an "f64" kernel computing internally in f32 (eps32-scale error) passes
# them by construction. The gate scales atol/rtol by _F64_TIGHTEN = 1e-5
# at precision=f64 (genuine f64 error scales by eps64/eps32 ~ 1.9e-9, so
# ~4 orders of headroom remain) unless the op declares explicit f64_*
# tolerances. Full rationale: docs/REGISTRY_GATE.md "FP64 tolerance
# policy".


def test_f64_normal_seed_tightens_base_tolerances(kbox_batch):
    atol, rtol = kbox_batch._gate_tolerances(_MM_LIKE, 1, precision="f64")
    assert atol == pytest.approx(1e-2 * kbox_batch._F64_TIGHTEN)
    assert rtol == pytest.approx(1e-2 * kbox_batch._F64_TIGHTEN)


def test_f64_seed0_tightens_fuzz_tolerances(kbox_batch):
    atol, rtol = kbox_batch._gate_tolerances(_MM_LIKE, 0, precision="f64")
    assert atol == pytest.approx(8192.0 * kbox_batch._F64_TIGHTEN)
    assert rtol == pytest.approx(5e-2 * kbox_batch._F64_TIGHTEN)


def test_f64_tightened_budget_catches_f32_internal_compute(kbox_batch):
    """THE detection scenario the f64-promoted compare alone could not
    realize: an f64 kernel secretly computing in f32 produces ~eps32-scale
    relative error (~1.2e-7), far inside mm's f32 budget (atol/rtol 1e-2)
    but far outside the tightened f64 bar (1e-7 + 1e-7*|e|)."""
    import torch
    e = torch.full((8,), 100.0, dtype=torch.float64)
    r = e * (1 + 1e-6)  # ~8 f32 ULP — typical f32-internal compute error
    atol, rtol = kbox_batch._gate_tolerances(_MM_LIKE, 1, precision="f64")
    ok, _ = kbox_batch._verify(r, e, atol, rtol)
    assert not ok, "f32-internal compute must fail the tightened f64 gate"
    # ...while the un-tightened f32 budget would have (wrongly) passed it.
    ok, msg = kbox_batch._verify(r, e, 1e-2, 1e-2)
    assert ok, msg


def test_f64_genuine_double_error_passes_tightened_budget(kbox_batch):
    """A genuinely-f64 kernel (error ~ eps64-scale, here 100 ULP for
    margin) must clear the tightened bar — the policy's 222/222
    no-breakage requirement."""
    import torch
    e = torch.full((8,), 100.0, dtype=torch.float64)
    r = e * (1 + 100 * 2.22e-16)
    atol, rtol = kbox_batch._gate_tolerances(_MM_LIKE, 1, precision="f64")
    ok, msg = kbox_batch._verify(r, e, atol, rtol)
    assert ok, msg


def test_f64_explicit_overrides_used_verbatim(kbox_batch):
    op = dict(_MM_LIKE, f64_atol=3e-9, f64_rtol=0.0)
    assert kbox_batch._gate_tolerances(op, 1, precision="f64") == (3e-9, 0.0)
    # seed-0 uses the f64_fuzz_* keys (falls back to scaled fuzz budget)
    atol, _ = kbox_batch._gate_tolerances(op, 0, precision="f64")
    assert atol == pytest.approx(8192.0 * kbox_batch._F64_TIGHTEN)
    op = dict(_MM_LIKE, f64_fuzz_atol=0.5)
    atol, _ = kbox_batch._gate_tolerances(op, 0, precision="f64")
    assert atol == 0.5


def test_f64_validation_overrides_dict_lookup(kbox_batch):
    op = dict(_MM_LIKE, validation_overrides={"f64_atol": 7e-10})
    atol, rtol = kbox_batch._gate_tolerances(op, 1, precision="f64")
    assert atol == 7e-10
    assert rtol == pytest.approx(1e-2 * kbox_batch._F64_TIGHTEN)


def test_f64_tighten_does_not_touch_fp32_or_bf16(kbox_batch):
    assert kbox_batch._gate_tolerances(_MM_LIKE, 1) == (1e-2, 1e-2)
    atol, rtol = kbox_batch._gate_tolerances(_MM_LIKE, 1, precision="bf16")
    assert atol == 2e-2 and rtol == 2e-2


# ── 2c. --fuzz / --probe tolerance scoping (2026-06-12) ───────
#
# Mirrors the deployed eval: case_validators sets tol_seed = seed for
# rand_*-generated fuzz variants (pure randn, no specials) and 0 for the
# special-value variants; the probe path uses tol_seed = seed or 1.
# _gpu_eval_entry applies fuzz_atol/fuzz_rtol only at tol_seed == 0.
# Pre-fix, EVERY --fuzz variant (and every probe) used fuzz_atol, leaving
# random-input correctness value-ungated at the matmul family's 4096-16384
# absolute budgets.


def test_fuzz_rand_variants_gate_tight(kbox_batch):
    for label in ("rand_0", "rand_7"):
        atol, rtol = kbox_batch._fuzz_case_tolerances(_MM_LIKE, label)
        assert atol == 1e-2
        assert rtol == 1e-2


def test_fuzz_special_variants_gate_at_fuzz_budget(kbox_batch):
    for label in ("fuzz_0", "fuzz_3", "safe_0", "safe_9"):
        atol, rtol = kbox_batch._fuzz_case_tolerances(_MM_LIKE, label)
        assert atol == 8192.0
        assert rtol == 5e-2


def test_probe_path_gates_tight_in_source(kbox_batch, monkeypatch, capsys):
    """The probe loop must derive its tolerance from _gate_tolerances at a
    NONZERO seed (deployed probe: tol_seed = seed or 1, never the fuzz
    budget). Driven through _run_registry with a stand-in session and a
    one-op registry whose "kernel" is off by 0.5: inside the op's fuzz_atol,
    outside its atol, so only a tight probe fails it."""
    import importlib
    import types

    import torch

    class Session:
        def __init__(self, **kw):
            pass

        def reconfigure(self, **kw):
            pass

        def close(self):
            pass
    monkeypatch.setattr(importlib.import_module("kernelbox.dev"), "KernelSession", Session)

    def twice(inputs):
        return inputs[0] * 2
    reg = types.ModuleType("kbox_probe_gate_registry")
    reg.OPS = {"twice": {"kernel": "twice", "dims": {"n": 4}, "outputs": None,
                         "inputs": lambda d, seed: [torch.ones(d["n"])], "aten": twice,
                         "atol": 1e-5, "rtol": 0.0, "fuzz_atol": 1.0, "fuzz_rtol": 0.0}}
    reg.get_kbox_state = lambda name, dims=None: {"kernel_source": "twice"}
    reg.dispatch = lambda name, inputs, session, d: twice(inputs) + 0.5
    monkeypatch.setitem(sys.modules, reg.__name__, reg)
    monkeypatch.setattr(sys, "path", list(sys.path))     # _run_registry puts the cwd on it
    args = types.SimpleNamespace(registry=reg.__name__, filter=None, fuzz=0, probe=True,
                                 depmap=False, seeds=0, random_seeds=0, sizes=False,
                                 precision="fp32", manifest=None)
    with pytest.raises(SystemExit) as stop:
        kbox_batch._run_registry(args)
    assert stop.value.code == 1
    out = capsys.readouterr().out
    assert "FAIL twice: probe i0_d0_p0_nan: " in out and "(atol=1e-05, rtol=0.0)" in out, out


# ── 3. f64 output-spec rewrite ────────────────────────────────


def test_f64_precision_rewrites_float32_output_specs(kbox_batch):
    state = {"outputs": ["float32;n=outN", "int32;n=outN", 7]}
    out = kbox_batch._apply_precision_to_state(state, "f64")
    assert out["outputs"] == ["float64;n=outN", "int32;n=outN", 7]


def test_fp32_precision_leaves_state_untouched(kbox_batch):
    state = {"outputs": ["float32;n=outN"]}
    out = kbox_batch._apply_precision_to_state(state, "fp32")
    assert out["outputs"] == ["float32;n=outN"]


def test_f64_precision_ignores_missing_or_scalar_outputs(kbox_batch):
    assert kbox_batch._apply_precision_to_state({}, "f64") == {}
    state = {"outputs": 2}
    assert kbox_batch._apply_precision_to_state(state, "f64")["outputs"] == 2


# ── Variant-registry dispatch binding (fix 4 companion) ────────


def test_ptx_registries_expose_kbox_batch_route():
    """`kbox batch --registry <module>` needs the module to expose OPS +
    get_kbox_state + dispatch (the contract registry.get_kbox_state's
    docstring promises for 'sibling registries (f64/ptx/...)').
    Pre-2026-06-12 the ptx modules had none of the three: reg.OPS resolved
    to the BASE registry via their `from .registry import OPS` and the
    gate crashed with AttributeError at the first reg.get_kbox_state()
    call — the rebound OPS_PTX/OPS_FAST dispatch closures were unreachable
    from the documented batch route."""
    from kernelbox.ref_kernels import _registry_ptx as ptx
    from kernelbox.ref_kernels import _registry_ptx_fast as fast
    from kernelbox.ref_kernels.registry import OPS as BASE

    for reg, variant_ops in ((ptx, ptx.OPS_PTX), (fast, fast.OPS_FAST)):
        assert callable(getattr(reg, "get_kbox_state", None)), reg.__name__
        assert callable(getattr(reg, "dispatch", None)), reg.__name__
        # OPS must alias the VARIANT mapping, not the base registry —
        # otherwise the gate enumerates (and validates) the wrong kernels.
        assert reg.OPS is variant_ops, reg.__name__
        assert reg.OPS is not BASE, reg.__name__


# ── Loud-skip manifest plumbing (2026-06-12 f64-gate fixes) ─────


def test_manifest_records_variants_skipped_not_applicable(kbox_batch, tmp_path):
    """The f64 gate skips registry-declared not-applicable variants
    (e.g. the matmul *_out_dtype_float32 family — aten rejects f64
    inputs with a float32 out_dtype). The skip must be LOUD: a meta
    total, a per-op tag→reason map in the JSON, and a joined-tag CSV
    column — never a silent drop."""
    import json
    import types

    path = str(tmp_path / "manifest.json")
    rows = [
        {"op": "mm", "variant_count": 5, "cases_run": 8,
         "used_semantic_cases": True, "status": "pass", "first_fail": "",
         "variants_skipped_not_applicable": {
             "default_overload_out_dtype_float32": "no f64 analogue"}},
        {"op": "abs", "variant_count": 0, "cases_run": 4,
         "used_semantic_cases": False, "status": "pass", "first_fail": "",
         "variants_skipped_not_applicable": {}},
    ]
    meta = {"registry": "r", "precision": "f64", "git_sha": "deadbeefdead",
            "timestamp": "t", "ops": 2, "passed": 2, "failed": 0,
            "placeholders": 0, "total_cases": 12, "elapsed_s": 1.0,
            "seeds": 2}
    kbox_batch._write_manifest(
        types.SimpleNamespace(manifest=path), rows, meta)

    data = json.loads(open(path).read())
    assert data["meta"]["variants_skipped_not_applicable"] == 1
    by_op = {row["op"]: row for row in data["ops"]}
    assert by_op["mm"]["variants_skipped_not_applicable"] == {
        "default_overload_out_dtype_float32": "no f64 analogue"}
    assert by_op["abs"]["variants_skipped_not_applicable"] == {}

    csv_text = open(path[:-5] + ".csv").read()
    header, mm_line = csv_text.splitlines()[0], csv_text.splitlines()[1]
    assert header.endswith("variants_skipped_not_applicable")
    assert mm_line.endswith("default_overload_out_dtype_float32")


def test_fp32_registry_declares_no_skip_variants():
    """skip_variants is an f64-registry concept; the fp32 gate must
    keep running every declared variant ({} everywhere per the doc)."""
    from kernelbox.ref_kernels.registry import OPS

    offenders = [n for n, e in OPS.items() if e.get("skip_variants")]
    assert not offenders, (
        f"base fp32 registry must not declare skip_variants: {offenders}")
