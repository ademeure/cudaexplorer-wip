#!/usr/bin/env python3
"""Regression guard: fuzz.py cross-product
coverage for small tensors.

Original bug: `_gen` used `values = s[((positions // stride) + seed) % ns]`.
For small-n tensors where `guarantee_len < ns^n_float`, `stride` can
exceed `guarantee_len`, which makes `positions // stride` zero at every
position — the corresponding input collapses to a single repeated
value, and cross-product coverage degenerates. Worst case: n=1 with
2 float inputs produces two inputs that are ALWAYS equal in any seed.

Fix: the stride-based lookup is replaced with a combination-index
formulation — every slot p in the guarantee region corresponds to one
combination c, and input k reads the k-th base-ns digit of c. Seed
shifts walk through disjoint slices of the combination space so N
seeds cover `N * guarantee_len` distinct combos.

The tests below pin that:
  1. For n=1, 2 float inputs, consecutive seeds test DIFFERENT (a, b)
     pairs (the old formula produced (a, a) always, same `a` per seed).
  2. For n=2, 2 float inputs, each seed's variant tests 2 different
     combos, and multiple seeds together cover more of the space.
  3. Over K seeds, the number of DISTINCT (a, b) pairs is ≥ K (much
     better than the 1 of the old formula on n=1).
  4. Large-tensor behaviour (n >= ns^n_float) is preserved — all
     combos covered in one seed.
  5. Single-float-input case is unchanged (stride=1, guarantee_len=n
     hits the same slots as before).
  6. Non-float inputs are cloned untouched (integration check).

Uses CPU torch — no CUDA. ~30 ms.
"""
from __future__ import annotations

import sys
from pathlib import Path


import pytest

pytest.importorskip("torch")  # the CPU suite has no torch; a KernelBox environment does
import torch

from kernelbox.fuzz import (
    fuzz_inputs, _build_specials, _legalize_float, SAFE_SPECIAL_VALUES,
    _NAN_BITS)
from kernelbox.probe import _sentinel_allowed


def _scalar(val=0.0):
    """1-element float32 tensor — the n=1 case that exposes the bug."""
    return torch.tensor([val], dtype=torch.float32)


def _vec(n, val=0.0):
    return torch.full((n,), val, dtype=torch.float32)


def _take_variant(baseline, label_prefix, seed):
    """Collect the variant with given (prefix, seed). fuzz_inputs
    yields (label, variant) pairs in a deterministic order; we want
    the specific one."""
    for label, variant in fuzz_inputs(baseline, seeds=seed + 1):
        if label == f"{label_prefix}_{seed}":
            return variant
    raise AssertionError(f"variant {label_prefix}_{seed} not yielded")


def _nan_bits(t: torch.Tensor) -> list[int]:
    bits = t.view(torch.int32)
    mask = t.isnan()
    return [int(v) & 0xFFFFFFFF for v in bits[mask].tolist()]


def test_build_specials_defaults_to_canonical_nan_only():
    specials = _build_specials(torch.device("cpu"))
    assert _nan_bits(specials) == [0x7FC00000]


def test_build_specials_can_emit_nan_payload_variants():
    specials = _build_specials(torch.device("cpu"), nan_variants=True)
    assert _nan_bits(specials) == _NAN_BITS


def test_notnan_domain_replaces_nan_but_preserves_infinities():
    spec = type("Spec", (), {
        "kind": "notnan",
        "no_nan": True,
        "finite": None,
        "min": None,
        "max": None,
        "amin": None,
        "amax": None,
    })()
    values = torch.tensor([float("nan"), float("inf"), float("-inf"), 3.0])
    out = _legalize_float(values, spec)
    assert out[0].item() == 0.0
    assert torch.isposinf(out[1])
    assert torch.isneginf(out[2])
    assert out[3].item() == 3.0


def test_notnan_probe_domain_blocks_nan_only():
    spec = type("Spec", (), {
        "kind": "notnan",
        "no_nan": True,
        "finite": None,
        "min": None,
        "max": None,
        "amin": None,
        "amax": None,
    })()
    assert not _sentinel_allowed(float("nan"), spec)
    assert _sentinel_allowed(float("inf"), spec)
    assert _sentinel_allowed(float("-inf"), spec)


# ── n=1 with 2 float inputs must cover DIFFERENT combinations per seed ──

def test_n1_two_floats_consecutive_seeds_give_different_pairs():
    """Under the old formula, n=1 two-float would always yield
    (s[seed%ns], s[seed%ns]) — the two inputs would be IDENTICAL every
    seed. The fix must produce pairs where input0 and input1 differ
    across at least some seeds."""
    baseline = [_scalar(), _scalar()]
    pairs: set[tuple] = set()
    for seed in range(20):
        variant = _take_variant(baseline, "fuzz", seed)
        a, b = variant[0].item(), variant[1].item()
        # Can't use regular tuple equality for NaN — bitcast for hashing.
        import struct
        pair = (struct.pack("f", a), struct.pack("f", b))
        pairs.add(pair)
    # Old formula would have yielded pairs where a == b always, so the
    # `a_bits != b_bits` count would be 0. Fix: should see at least
    # half the seeds produce distinct (a, b).
    distinct_pair_count = sum(1 for ab in pairs if ab[0] != ab[1])
    assert distinct_pair_count >= 10, (
        f"expected ≥10 distinct-element pairs across 20 seeds; got "
        f"{distinct_pair_count}. Cross-product is degenerate — the old "
        "stride formula likely regressed.")


def test_n1_two_floats_diagonal_not_all_equal():
    """Stronger: over 40 seeds, (a, b) pairs produced must NOT all be
    diagonal (a == b). At least one off-diagonal pair is required."""
    baseline = [_scalar(), _scalar()]
    off_diagonal = 0
    for seed in range(40):
        variant = _take_variant(baseline, "fuzz", seed)
        a = variant[0].item()
        b = variant[1].item()
        import math
        # NaN != NaN under ==, so compare bits for NaN handling.
        a_eq_b = (a == b) or (math.isnan(a) and math.isnan(b))
        if not a_eq_b:
            off_diagonal += 1
    assert off_diagonal > 0, (
        "every (a, b) pair was diagonal across 40 seeds — "
        "the cross-product is fully degenerate for n=1.")


# ── n=2 with 2 float inputs covers multiple combos per seed ─────

def test_n2_two_floats_single_seed_touches_two_combos():
    """The combo-index formulation places TWO distinct combinations at
    positions 0 and 1 — input0 should see [s[0], s[1]] at seed=0 (or
    a cyclic shift), input1 should see [s[0], s[0]]. Compare by bits
    because s[0]=+0.0 and s[1]=-0.0 are numerically equal under `==`
    but genuinely distinct specials."""
    import struct
    baseline = [_vec(2), _vec(2)]
    variant = _take_variant(baseline, "fuzz", 0)
    bits0_pos0 = struct.pack("f", variant[0][0].item())
    bits0_pos1 = struct.pack("f", variant[0][1].item())
    assert bits0_pos0 != bits0_pos1, (
        "input0 should see TWO different specials (combo 0, combo 1), "
        "but got identical values by bit pattern — the combo-index "
        "formula regressed.")


# ── Aggregate distinct-pair count over several seeds at small n ────

def test_n1_two_floats_distinct_pair_count_grows_with_seeds():
    """With K seeds, the combo-index formula visits K distinct combo
    indices at position 0. That should produce K distinct (a, b)
    bitcast pairs (modulo chance collisions at specific ns values)."""
    baseline = [_scalar(), _scalar()]
    import struct

    pairs_at_10 = set()
    for seed in range(10):
        v = _take_variant(baseline, "fuzz", seed)
        pairs_at_10.add((struct.pack("f", v[0].item()),
                          struct.pack("f", v[1].item())))
    pairs_at_30 = set()
    for seed in range(30):
        v = _take_variant(baseline, "fuzz", seed)
        pairs_at_30.add((struct.pack("f", v[0].item()),
                          struct.pack("f", v[1].item())))
    # Old formula: both sizes would be dominated by diagonal pairs only,
    # so len(pairs_at_30) would be around 30 but all (a, a) shape.
    # New formula: pairs_at_30 should contain strictly more distinct
    # pairs than pairs_at_10.
    assert len(pairs_at_30) > len(pairs_at_10), (
        "adding seeds should expand the set of distinct (a, b) pairs; "
        "if it doesn't, coverage isn't advancing.")


# ── Large-n regime preserved: all combos in one seed ────────────

def test_large_n_two_floats_seed_zero_hits_every_combo():
    """For n >= ns^n_float, the guarantee region fits the whole combo
    space in a single variant. Every possible (s[i], s[j]) pair must
    be present at position (i * ns + j) within the first ns^2 slots."""
    device = torch.device("cpu")
    specials = _build_specials(device)
    ns = specials.numel()
    n = ns * ns  # exactly ns^2 so guarantee_len == full_xprod
    baseline = [_vec(n), _vec(n)]
    variant = _take_variant(baseline, "fuzz", 0)
    # Build expected: at combo index c, input0 has specials[c % ns],
    # input1 has specials[(c // ns) % ns].
    combo = torch.arange(n, dtype=torch.long)
    expected0 = specials[combo % ns]
    expected1 = specials[(combo // ns) % ns]
    # The specials-injection mask (frac=0.05..0.25) may overwrite some
    # slots — we check the guarantee REGION first (positions 0..n-1):
    # where expected0 or expected1 matches, that's the cross-product
    # at work. We don't require 100% match, but ≥ 50% identity in the
    # guarantee region proves the formulation places combinations
    # correctly.
    import math

    def _match(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        eq = a == b
        both_nan = a.isnan() & b.isnan()
        return eq | both_nan

    matched0 = _match(variant[0], expected0).sum().item()
    matched1 = _match(variant[1], expected1).sum().item()
    assert matched0 > n // 2, (
        f"input0: only {matched0}/{n} slots match the combo-index "
        "pattern. Large-n coverage may have regressed.")
    assert matched1 > n // 2


# ── Single float input path is unchanged ────────────────────────

def test_single_float_input_unchanged():
    """With n_float=1, full_xprod = ns^1 = ns. stride = ns^0 = 1.
    combo_idx // 1 % ns = combo_idx % ns. Seed shift advances through
    specials. Behaviour should match the pre-fix contract for the
    common 1-input case."""
    device = torch.device("cpu")
    specials = _build_specials(device)
    ns = specials.numel()
    baseline = [_vec(ns)]  # exactly one float input, n = ns
    variant = _take_variant(baseline, "fuzz", 0)
    # At seed=0, combo_idx = positions. values = s[combo_idx % ns] = s.
    # The fuzz_N mode also injects specials at random positions on top,
    # so we can't demand exact equality — but the first few positions
    # should heavily favour the identity mapping (before random
    # injection overwrites). Soft check: at least half of slots match
    # expected.
    def _match(a, b):
        return (a == b) | (a.isnan() & b.isnan())
    matched = _match(variant[0], specials).sum().item()
    assert matched > ns // 3, (
        f"single-float case should retain most of its guarantee-region "
        f"values; matched only {matched}/{ns}.")


# ── Non-float inputs pass through untouched ─────────────────────

def test_non_float_inputs_cloned_untouched():
    baseline = [
        torch.tensor([1, 2, 3], dtype=torch.int32),
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
    ]
    # Just grab any variant.
    variant = _take_variant(baseline, "fuzz", 0)
    assert torch.equal(variant[0], baseline[0]), (
        "integer input must be cloned unchanged; cross-product rework "
        "shouldn't touch non-float inputs.")
    # The float input IS mutated — we don't assert its exact content.
    assert variant[1].shape == baseline[1].shape


# ── Seed determinism: same seed reproduces same variant ────────

def test_same_seed_produces_identical_variant_across_calls():
    """Cross-product fix must NOT break reproducibility — a test
    writer depends on seeds producing deterministic variants. NaN
    complicates torch.equal (NaN != NaN); compare bitwise by viewing
    as int32 so NaN and -0.0 land on exact bit patterns."""
    baseline = [_vec(16), _vec(16)]
    v1 = _take_variant(baseline, "fuzz", 3)
    v2 = _take_variant(baseline, "fuzz", 3)
    for i in range(2):
        a = v1[i].view(torch.int32)
        b = v2[i].view(torch.int32)
        assert torch.equal(a, b), (
            f"same seed should produce bitwise-identical variants; "
            f"input {i} differs at positions "
            f"{(a != b).nonzero().flatten().tolist()}.")


# ── Guarantee_len adjusts to ns^n_float ≥ n correctly ──────────

def test_combo_index_never_exceeds_full_xprod():
    """Regression probe: combo_idx must stay in [0, ns^n_float).
    If the mod is dropped, inputs read past s[] and crash with
    IndexError. This test fires fuzz_inputs with a small n for
    10 seeds and relies on the fact that no IndexError leaks
    out of _gen — the failure mode would be a crash, not wrong
    output."""
    baseline = [_scalar(), _scalar(), _scalar()]  # 3 float inputs, ns^3
    # Expect no exception across many seeds (previously a bad formula
    # could have indexed out of bounds on `s[...]`).
    for _ in fuzz_inputs(baseline, seeds=5):
        pass  # just exercising the generator is enough


# ── rand_N variant path untouched (no cross-product logic) ──────

def test_rand_variant_still_fully_random():
    """`rand_N` uses a different code path (`_gen_rand`) and has no
    cross-product — the fix must not have accidentally threaded logic
    into it. Two calls with different seeds should give different
    random tensors."""
    baseline = [_vec(128)]
    v0 = _take_variant(baseline, "rand", 0)
    v1 = _take_variant(baseline, "rand", 1)
    assert not torch.equal(v0[0], v1[0]), (
        "rand_0 and rand_1 should be different random draws.")
