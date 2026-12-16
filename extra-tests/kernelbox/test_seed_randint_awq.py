from __future__ import annotations
import hashlib
import pytest
from kernelbox import remote_run as rr
from kerneltools import seed_patterns as sp


def test_randint_recipe_through_expand_and_the_args_spec():
    """The wire door: flat lo/hi, a closed key set, and the kbox args_spec
    validator that refuses before any GPU call."""
    spec = {"pattern": "randint", "elem": "i32", "count": 64, "seed": 3,
            "salt": 1, "lo": 1, "hi": 32}
    raw = sp.expand(dict(spec), nbytes=256)
    assert raw == sp.pattern_bytes("randint", "i32", 64, seed=3, salt=1,
                                   params={"lo": 1, "hi": 32})
    for bad in ({"std": 1.0}, {"pool": 4}, {"cols": 4}):
        with pytest.raises(ValueError, match="unknown recipe key"):
            sp.expand(dict(spec, **bad))
    e = {"kind": "buffer", "elem": "i32", "count": 64, "init": "randint",
         "seed": 3, "fill_params": {"lo": 1, "hi": 32}}
    seed = rr.buffer_seed(e, 0)
    assert seed["pattern"] == "randint" and (seed["lo"], seed["hi"]) == (1, 32)
    assert sp.expand(seed, nbytes=256) == sp.pattern_bytes(
        "randint", "i32", 64, seed=3, salt=0, params={"lo": 1, "hi": 32})
    with pytest.raises(ValueError, match="takes \\['lo', 'hi'\\]"):
        rr.buffer_seed(dict(e, fill_params={"pool": 3}), 0)
    with pytest.raises(ValueError, match="not exactly representable"):
        rr.buffer_seed(dict(e, elem="bf16", fill_params={"lo": 0,
                                                          "hi": 300}), 0)
    with pytest.raises(ValueError, match="needs 'lo' and 'hi'"):
        rr.buffer_seed(dict(e, fill_params=None), 0)


K, N, G = 512, 96, 128


def test_awq_streamed_equals_whole_and_through_expand():
    p = {"cols": N, "pair": 2, "frac": True}
    for pattern, count in (("u4_awq", K // 2 * N),
                           ("u4_awq_scales", K // G * N),
                           ("u4_awq_zeros", K // G * N)):
        elem = sp.QUANT_ELEM[pattern]
        whole = sp.pattern_bytes(pattern, elem, count, seed=3, params=p)
        assert b"".join(sp.iter_pattern_bytes(pattern, elem, count, seed=3,
                                              params=p)) == whole
        spec = {"pattern": pattern, "elem": elem, "count": count, "seed": 3,
                **p, "sha256": hashlib.sha256(whole).hexdigest()}
        assert sp.expand(spec, nbytes=len(whole)) == whole

        e = {"kind": "buffer", "elem": elem, "count": count, "init": pattern,
             "seed": 3, "fill_params": dict(p)}
        assert sp.expand(rr.buffer_seed(e, 0), nbytes=len(whole)) == whole
