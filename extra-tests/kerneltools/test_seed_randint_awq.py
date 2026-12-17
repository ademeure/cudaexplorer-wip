"""The bounded integer fill (``randint``) and the AWQ int4 triple
(``u4_awq`` / ``u4_awq_scales`` / ``u4_awq_zeros``) of
kerneltools.seed_patterns.  Each property is re-derived from the emitted
bytes: the values decoded from storage, the triple dequantized and held to
an independently drawn hidden sample. KernelBox's args_spec door to these
fills is tested in studio/kernelbox/tests/test_seed_randint_awq.py."""
from __future__ import annotations

import numpy as np
import pytest

from kerneltools import seed_patterns as sp

INTS = ("i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64")
FLOATS = ("f16", "bf16", "f32", "f64")


def _values(raw: bytes, elem: str) -> np.ndarray:
    """Storage bytes -> the numbers they hold (bf16 widened by bits)."""
    if elem == "bf16":
        bits = np.frombuffer(raw, "<u2").astype(np.uint32) << np.uint32(16)
        return bits.view(np.float32).astype(np.float64)
    return np.frombuffer(raw, sp.ELEMS[elem][0]).astype(np.float64)


# ── randint ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("elem", INTS + FLOATS)
def test_randint_is_uniform_on_the_inclusive_range(elem):
    lo, hi = (0, 6) if elem.startswith("u") else (-3, 3)
    raw = sp.pattern_bytes("randint", elem, 7000, seed=4, salt=2,
                           params={"lo": lo, "hi": hi})
    v = _values(raw, elem)
    assert len(v) == 7000 and np.all(v == np.rint(v))
    # both ends are drawn: the range is INCLUSIVE
    assert v.min() == lo and v.max() == hi
    counts = np.bincount((v - lo).astype(np.int64))
    assert len(counts) == hi - lo + 1 and counts.min() > 800


@pytest.mark.parametrize("elem", INTS + FLOATS)
def test_randint_is_the_documented_draw(elem):
    """``default_rng((seed & 0xFFFFFFFF) * 1000003 + salt).integers(lo,
    hi + 1)`` at int64, narrowed — the formula, not the code's own path."""
    lo, hi = 1, 100
    want = np.random.default_rng((77 & 0xFFFFFFFF) * 1000003 + 5) \
        .integers(lo, hi + 1, size=3001)
    got = _values(sp.pattern_bytes("randint", elem, 3001, seed=77, salt=5,
                                   params={"lo": lo, "hi": hi}), elem)
    assert np.array_equal(got, want.astype(np.float64))


def test_randint_chunked_draw_is_the_whole_draw(monkeypatch):
    """The generator draws in chunks; the bytes must not depend on the
    chunk size (an odd chunk would expose a buffered 32-bit draw)."""
    p = {"lo": 0, "hi": 2}
    whole = sp.pattern_bytes("randint", "i32", 5000, seed=9, params=p)
    monkeypatch.setattr(sp, "_UNIFORM_CHUNK_ELEMS", 333)
    assert sp.pattern_bytes("randint", "i32", 5000, seed=9, params=p) == whole
    assert b"".join(sp.iter_pattern_bytes("randint", "i32", 5000, seed=9,
                                           params=p)) == whole


def test_randint_seed_and_salt_move_it():
    p = {"lo": 1, "hi": 4096}
    a = sp.pattern_bytes("randint", "i32", 256, seed=3, salt=1, params=p)
    assert a == sp.pattern_bytes("randint", "i32", 256, seed=3, salt=1,
                                 params=p)
    assert a != sp.pattern_bytes("randint", "i32", 256, seed=4, salt=1,
                                 params=p)
    assert a != sp.pattern_bytes("randint", "i32", 256, seed=3, salt=2,
                                 params=p)


@pytest.mark.parametrize("elem, lo, hi, words", [
    ("i8", -129, 0, "does not fit"), ("i8", 0, 128, "does not fit"),
    ("u8", -1, 3, "does not fit"), ("u16", 0, 65536, "does not fit"),
    ("i32", 0, 1 << 31, "does not fit"),
    ("bf16", 0, 257, "not exactly representable"),
    ("bf16", -257, 0, "not exactly representable"),
    ("f16", 0, 2049, "not exactly representable"),
    ("f32", 0, (1 << 24) + 1, "not exactly representable"),
    ("f64", 0, (1 << 53) + 1, "not exactly representable"),
    ("u64", 0, 1 << 63, "int64 draw"),
    ("i32", 5, 4, "lo <= hi"),
])
def test_randint_refuses_a_range_the_elem_cannot_hold(elem, lo, hi, words):
    with pytest.raises(ValueError, match=words):
        sp.pattern_bytes("randint", elem, 4, params={"lo": lo, "hi": hi})
    # the validator refuses alike, without drawing
    with pytest.raises(ValueError, match=words):
        sp.check_randint(elem, 4, {"lo": lo, "hi": hi})


@pytest.mark.parametrize("elem, top", [("bf16", 256), ("f16", 2048),
                                       ("f32", 1 << 24), ("i8", 127),
                                       ("u64", (1 << 63) - 2)])
def test_randint_takes_the_edge_of_the_exact_range(elem, top):
    lo = 0 if elem.startswith("u") else -top
    v = _values(sp.pattern_bytes("randint", elem, 64, seed=1,
                                 params={"lo": lo, "hi": top}), elem)
    assert v.min() >= lo and v.max() <= top


@pytest.mark.parametrize("params, words", [
    (None, "needs 'lo' and 'hi'"), ({"lo": 1}, "needs 'lo' and 'hi'"),
    ({"lo": 1.0, "hi": 3}, "must be an int"),
    ({"lo": True, "hi": 3}, "must be an int"),
    ({"lo": 0, "hi": 3, "pool": 4}, "unknown param"),
])
def test_randint_params_are_closed_and_required(params, words):
    with pytest.raises(ValueError, match=words):
        sp.pattern_bytes("randint", "i32", 4, params=params)


def test_randint_refuses_fast_and_wrap_in_words():
    p = {"lo": 0, "hi": 3}
    with pytest.raises(ValueError, match="'fast' has no meaning for pattern "
                                         "'randint'"):
        sp.pattern_bytes("randint", "i32", 1 << 16, params=p, fast=True)
    with pytest.raises(ValueError, match="'wrap' has no meaning"):
        sp.pattern_bytes("randint", "i32", 16, params=p, wrap=4)


# ── the AWQ triple ────────────────────────────────────────────────────────

K, N, G = 512, 96, 128


def _triple(seed=5, salt=0, **params):
    p = {"cols": N, **params}
    g = p.get("group", 128)
    codes = sp.pattern_bytes("u4_awq", "u8", K // 2 * N, seed=seed,
                             salt=salt, params=p)
    scales = sp.pattern_bytes("u4_awq_scales", "bf16", K // g * N,
                              seed=seed, salt=salt, params=p)
    zeros = sp.pattern_bytes("u4_awq_zeros", "bf16", K // g * N, seed=seed,
                             salt=salt, params=p)
    return codes, scales, zeros


def _hidden_w(seed, pair, std=0.02, group=128):
    """The documented sample: chunk c = K-group c, its own generator,
    ``x = f32(standard_normal(group * cols) * std)``."""
    rows = []
    for c in range(K // group):
        rng = np.random.default_rng([seed & 0xFFFFFFFF, pair & 0xFFFFFFFF, c])
        rows.append((rng.standard_normal(group * N) * std)
                    .astype(np.float32).reshape(group, N))
    return np.concatenate(rows)


def _unpack(codes):
    b = np.frombuffer(codes, np.uint8).reshape(K // 2, N)
    q = np.empty((K, N), np.int64)
    q[0::2] = b & 0xF          # even k: the LOW nibble
    q[1::2] = b >> 4
    return q


@pytest.mark.parametrize("frac", [False, True])
def test_awq_triple_dequantizes_to_the_hidden_sample(frac):
    codes, scales, zeros = _triple(seed=5, pair=3, frac=frac)
    w = _hidden_w(5, 3)
    s = _values(scales, "bf16").reshape(K // G, N)
    z = _values(zeros, "bf16").reshape(K // G, N)
    deq = sp.dequant_u4_awq(codes, scales, zeros, cols=N, group=G)
    assert deq.shape == (K, N) and deq.dtype == np.float32
    # the helper is (q - z) * s over the documented packing
    q = _unpack(codes)
    s_k, z_k = np.repeat(s, G, 0), np.repeat(z, G, 0)
    assert np.allclose(deq, (q - z_k) * s_k, rtol=0, atol=1e-9)
    # every weight within one int4 step of its group; an unclamped code
    # within half a step (plus f32 slop)
    err = np.abs(deq.astype(np.float64) - w) / s_k
    assert err.max() <= 1.0
    inner = (q > 0) & (q < 15)
    assert err[inner].max() <= 0.5 + 1e-3
    # the scale is max(range, 1e-8) / 15 rounded to bf16, per group/column
    wg = w.reshape(K // G, G, N)
    want_s = np.maximum(wg.max(1) - wg.min(1), np.float32(1e-8)) \
        / np.float32(15)
    want_bits = sp.bf16_bits_from_f32(want_s.astype(np.float32))
    assert np.array_equal(np.frombuffer(scales, "<u2").reshape(K // G, N),
                          want_bits)
    assert z.min() >= 0 and z.max() <= 15


def test_awq_integer_zeros_are_integers_and_frac_zeros_are_not():
    _, scales, zeros = _triple(seed=8, pair=1)
    z = _values(zeros, "bf16")
    assert np.all(z == np.rint(z))
    _, fscales, fzeros = _triple(seed=8, pair=1, frac=True)
    fz = _values(fzeros, "bf16")
    assert np.mean(fz != np.rint(fz)) > 0.5
    # the same sample: the same scales, and zeros within half a step
    assert fscales == scales
    assert np.abs(fz - z).max() <= 0.5 + 1 / 16
    # frac zeros are the unrounded clamp(-wmin / s, 0, 15), as bf16
    w = _hidden_w(8, 1).reshape(K // G, G, N)
    s = _values(scales, "bf16").reshape(K // G, N).astype(np.float32)
    want = np.clip(-w.min(1) / s, 0, 15).astype(np.float32)
    assert np.array_equal(np.frombuffer(fzeros, "<u2").reshape(K // G, N),
                          sp.bf16_bits_from_f32(want))


def test_awq_bf16_halves_are_bf16_bits():
    """The scale and zero halves are bf16 STORAGE: every word widens to
    the float it is and narrows back to the same word."""
    _, scales, zeros = _triple(seed=2, frac=True)
    for raw in (scales, zeros):
        assert len(raw) == K // G * N * 2
        bits = np.frombuffer(raw, "<u2")
        f = (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
        assert np.all(np.isfinite(f))
        assert np.array_equal(sp.bf16_bits_from_f32(f), bits)
    s = _values(scales, "bf16")
    assert s.min() > 0 and s.max() < 0.02           # ~ 6 sigma / 15


def test_awq_pairs_agree_only_with_the_same_params():
    base = _triple(seed=6, pair=2)
    # salt is only the default pair: a stated pair ignores it
    assert _triple(seed=6, salt=9, pair=2) == base
    for other in (dict(seed=7, pair=2), dict(seed=6, pair=3),
                  dict(seed=6, pair=2, std=0.03)):
        seed = other.pop("seed")
        o = _triple(seed=seed, **other)
        assert o[0] != base[0] and o[1] != base[1] and o[2] != base[2]
    # pair defaults to the salt
    assert _triple(seed=6, salt=2) == base
    assert _triple(seed=6, salt=3)[0] != base[0]
    # frac moves the zeros and the codes, never the scales
    f = _triple(seed=6, pair=2, frac=True)
    assert f[1] == base[1] and f[2] != base[2] and f[0] != base[0]
    # another group regroups the same sample: other scales
    g = _triple(seed=6, pair=2, group=64)
    assert g[1] != base[1]


def test_awq_codes_use_the_stored_scale_and_zero():
    """The codes are clamp(rint(W / s_b + z_b), 0, 15) with the STORED bf16
    s and z, so the triple means exactly the weight it encodes."""
    codes, scales, zeros = _triple(seed=4, pair=0, frac=True)
    w = _hidden_w(4, 0)
    s = np.repeat(_values(scales, "bf16").reshape(K // G, N), G, 0) \
        .astype(np.float32)
    z = np.repeat(_values(zeros, "bf16").reshape(K // G, N), G, 0) \
        .astype(np.float32)
    want = np.clip(np.rint(w / s + z), 0, 15)
    assert np.array_equal(_unpack(codes), want.astype(np.int64))


@pytest.mark.parametrize("pattern, count, params, words", [
    ("u4_awq", 100, {"cols": 48}, "not a whole number of rows"),
    ("u4_awq", 48 * 32, {"cols": 48}, "does not divide K"),
    ("u4_awq_scales", 50, {"cols": 48}, "not a whole number of rows"),
    ("u4_awq", 48 * 32, {"cols": 48, "group": 7}, "must be even"),
    ("u4_awq", 48 * 32, {"cols": 48, "group": 1}, "'group' must be an int"),
    ("u4_awq", 48 * 32, {}, "needs 'cols'"),
    ("u4_awq", 48 * 32, {"cols": 48, "group": 64, "lo": 1}, "no meaning"),
    ("u4_awq_zeros", 48, {"cols": 48, "block": 64}, "no meaning"),
    ("u4_awq_zeros", 48, {"cols": 48, "frac": 1}, "'frac' must be a bool"),
    ("u4_awq", 48 * 64, {"cols": 48, "std": 0}, "'std'"),
    ("nvfp4_randn", 16, {"cols": 32, "frac": True}, "only means something "
                                                     "on the AWQ"),
    ("e4m3_randn", 128, {"cols": 128, "frac": False}, "only means"),
    ("ue8m0", 8, {"frac": True}, "no meaning"),
    ("e4m3_uniform", 8, {"frac": True}, "takes no params"),
])
def test_awq_layouts_refuse_what_they_cannot_honour(pattern, count, params,
                                                    words):
    elem = sp.QUANT_ELEM[pattern]
    with pytest.raises(ValueError, match=words):
        sp.pattern_bytes(pattern, elem, count, params=params)


@pytest.mark.parametrize("pattern, elem", [("u4_awq", "bf16"),
                                           ("u4_awq", "i8"),
                                           ("u4_awq_scales", "u8"),
                                           ("u4_awq_scales", "f32"),
                                           ("u4_awq_zeros", "f16")])
def test_awq_has_one_storage_element_per_part(pattern, elem):
    assert sp.ELEM_ONLY[pattern] == (sp.QUANT_ELEM[pattern],)
    with pytest.raises(ValueError, match="only"):
        sp.pattern_bytes(pattern, elem, 4 * 64, params={"cols": 4})


def test_quant_elem_is_the_one_elem_map():
    """The per-pattern element map replaced the f32 special case."""
    assert set(sp.QUANT_ELEM) == set(sp.QUANT_PATTERNS)
    assert {p for p, e in sp.QUANT_ELEM.items() if e != "u8"} == {
        "e4m3_f32_randn_scales", "u4_awq_scales", "u4_awq_zeros"}
    assert sp.QUANT_ELEM["e4m3_f32_randn_scales"] == "f32"


@pytest.mark.parametrize("pattern", sp.AWQ_PATTERNS)
def test_awq_refuses_fast_in_words(pattern):
    assert pattern not in sp.FAST_PATTERNS
    with pytest.raises(ValueError, match="'fast' is refused on the AWQ"):
        sp.pattern_bytes(pattern, sp.QUANT_ELEM[pattern], 64 * 64,
                         params={"cols": 64}, fast=True)


