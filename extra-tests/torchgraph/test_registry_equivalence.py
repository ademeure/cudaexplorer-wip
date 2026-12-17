"""Tests for the CPU behavior-equivalence harness (scripts/registry_equivalence.py).

The harness is the safety net for behavior-preserving registry refactors, so it
must be (a) deterministic across runs and (b) actually sensitive to a real
behavioral change. CPU-only.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2] / "torchgraph"
for _p in (str(_ROOT), str(_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

pytest.importorskip("torch")
# torch_graph.cuda_ref_kernels is kernelbox's registry (the kbox extra). Outside this repository
# (no rsi_core) a missing kernelbox skips this module; inside it the import must work.
if importlib.util.find_spec("rsi_core") is None:
    pytest.importorskip("kernelbox")

import registry_equivalence as eq  # noqa: E402
from torch_graph.cuda_ref_kernels.registry import OPS  # noqa: E402


def test_fingerprint_is_deterministic():
    fp1 = eq.fingerprint(OPS)
    fp2 = eq.fingerprint(OPS)
    assert fp1["overall_hash"] == fp2["overall_hash"]
    assert fp1["op_count"] == len(OPS)


def test_self_compare_is_identical():
    fp = eq.fingerprint(OPS)
    identical, msgs = eq.compare(fp, fp)
    assert identical, msgs


def test_detects_a_scalar_field_change():
    base = eq.fingerprint({"add": OPS["add"]})
    mutated_entry = dict(OPS["add"])
    mutated_entry["atol"] = (mutated_entry.get("atol") or 1e-5) * 7.0 + 1.0
    after = eq.fingerprint({"add": mutated_entry})
    identical, msgs = eq.compare(base, after)
    assert not identical
    assert any("add" in m for m in msgs)


def test_detects_a_kernel_source_change():
    base = eq.fingerprint({"add": OPS["add"]})
    mutated_entry = dict(OPS["add"])
    src = mutated_entry.get("kernel")
    if isinstance(src, str):
        mutated_entry["kernel"] = src + "\n// probe edit"
    elif isinstance(src, (list, tuple)):
        lst = list(src)
        lst[0] = str(lst[0]) + "\n// probe edit"
        mutated_entry["kernel"] = lst
    else:
        pytest.skip(f"unexpected kernel type {type(src).__name__}")
    after = eq.fingerprint({"add": mutated_entry})
    identical, _ = eq.compare(base, after)
    assert not identical


def test_canon_callable_captures_defaults():
    # Variant factories bind state through __defaults__, not just __closure__
    # (gelu's expected lambda binds name='tanh' as a default with an empty
    # closure). Two fns that differ only in a default MUST fingerprint apart.
    f1 = lambda x=1: x  # noqa: E731
    f2 = lambda x=2: x  # noqa: E731
    assert eq._canon_callable(f1, 3) != eq._canon_callable(f2, 3)
    g1 = lambda *, k="a": k  # noqa: E731
    g2 = lambda *, k="b": k  # noqa: E731
    assert eq._canon_callable(g1, 3) != eq._canon_callable(g2, 3)


def test_detects_a_variant_change():
    # Pick any op that carries variants; flipping a context value must register.
    name = next(n for n, e in OPS.items() if e.get("semantic_variants"))
    entry = OPS[name]
    base = eq.fingerprint({name: entry})
    mutated = dict(entry)
    variants = [dict(v) for v in entry["semantic_variants"]]
    variants[0] = dict(variants[0])
    variants[0]["context"] = {**dict(variants[0].get("context") or {}), "__probe__": 12345}
    mutated["semantic_variants"] = variants
    after = eq.fingerprint({name: mutated})
    identical, msgs = eq.compare(base, after)
    assert not identical
    assert any("variant" in m for m in msgs)
