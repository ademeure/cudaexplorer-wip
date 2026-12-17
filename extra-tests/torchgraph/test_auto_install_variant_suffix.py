"""Cache suffix ordering and mode/hash distinctions prevent variant collisions."""
import pytest


@pytest.fixture
def ai():
    from torch_graph import auto_install
    return auto_install


@pytest.mark.parametrize("key,expected", [
    ((2, frozenset(), True), "2a_train"),
    ((1, frozenset(), False), "1a_eval"),
    ((0, frozenset(), False), "0a_eval"),
    ((1, frozenset(["rope"]), True), "1a_rope_train"),
    ((1, frozenset(["rope", "kv_cache"]), False), "1a_kv_cache_rope_eval"),
    ((1, frozenset(["kv_cache", "rope"]), False), "1a_kv_cache_rope_eval"),
    ((3, frozenset(["a", "b"]), True), "3a_a_b_train"),
    ((3, frozenset(["a", "b"]), False), "3a_a_b_eval"),
    ((2, frozenset(["rope"]), True), "2a_rope_train"),
    ((2, frozenset(["rope"]), False), "2a_rope_eval"),
])
def test_variant_suffix(ai, key, expected):
    # Literal ordering and distinct mode endings subsume pairwise comparisons.
    assert ai._variant_suffix(key) == expected


def _fn_suffix(key):
    from torch_graph._ai_keys import _fn_variant_suffix
    return _fn_variant_suffix(key)


SPEC = ("tensor", "torch.float32", "cpu", 2)


@pytest.mark.parametrize("key,prefix", [
    ((True, (SPEC,), ()), "1a_dyn_"),
    ((False, (SPEC,), ()), "1a_static_"),
    ((False, (SPEC, ("value", "int", 42),
               ("tensor", "torch.bfloat16", "cpu", 3)), ()), "3a_static_"),
    ((True, (), ()), "0a_dyn_"),
])
def test_fn_variant_suffix(ai, key, prefix):
    suffix = _fn_suffix(key)
    assert suffix == _fn_suffix(key)
    assert suffix.startswith(prefix)
    digest = suffix.split("_")[-1]
    assert len(digest) == 10
    assert all(c in "0123456789abcdef" for c in digest)


def test_fn_variant_suffix_dynamic_hash_differs(ai):
    # Both the mode label and hash change when the dynamic flag changes.
    dynamic = _fn_suffix((True, (SPEC,), ()))
    static = _fn_suffix((False, (SPEC,), ()))
    assert dynamic != static
    assert dynamic.split("_")[-1] != static.split("_")[-1]
