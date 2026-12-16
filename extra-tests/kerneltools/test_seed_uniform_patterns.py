"""Zero and constant patterns are one element's bytes repeated. The whole-buffer expansion and the stream build
them that way: every route must give exactly the bytes the full expansion (every value computed, then
narrowed) always gave, refuse what it refused, and hold far less memory. KernelBox's device fill of the same
word is tested in studio/kernelbox/tests/test_seed_uniform.py."""
import hashlib
import tracemalloc

import numpy as np
import pytest

from kerneltools import seed_patterns as sp

INT_VALUES = [0, 1, -1, 2, 127, 128, 255, 256, -128, -129, 32767, 32768, 65535, 65536, -32769,
              2**31 - 1, 2**31, -2**31, 2**32 - 1, 2**32, 2**63 - 1, -2**63, 2**63, 1.7, -2.5, True]
FLOAT_VALUES = [0.0, -0.0, 1.0, -1.5, 0.1, 7, 3.4e38, 1e40, -1e40, 6.1e-5, 1e-45, 1e-310, 65504.0, 65520.0,
                float("inf"), float("-inf"), float("nan")]
COUNTS = [0, 1, 2, 3, 1000, 4099]


def _outcome(fn):
    """The bytes, or the exception type the expansion raised (a refused value must stay refused)."""
    try:
        return fn()
    except Exception as exc:                     # noqa: BLE001 — the type is the outcome
        return type(exc)


def _full(pattern, elem, count, value):
    """The full expansion every caller used before: every value computed, then narrowed."""
    return sp._value_bytes(pattern, elem, count, 0, 0, value, None, None)


def _cases():
    for elem, (_, is_float) in sp.ELEMS.items():
        yield "zero", elem, 0
        for value in FLOAT_VALUES if is_float else INT_VALUES:
            yield "constant", elem, value


@pytest.mark.parametrize("pattern,elem,value", list(_cases()))
def test_every_route_gives_the_full_expansions_bytes(pattern, elem, value, monkeypatch):
    monkeypatch.setattr(sp, "UNIFORM_CHUNK_BYTES", 64)    # many chunks, and a partial last one
    for count in COUNTS:
        want = _outcome(lambda: _full(pattern, elem, count, value))
        assert _outcome(lambda: sp.pattern_bytes(pattern, elem, count, value=value)) == want
        assert _outcome(lambda: b"".join(sp.iter_pattern_bytes(pattern, elem, count, value=value))) == want


def test_an_empty_stream_narrows_no_element():
    """The whole-buffer expansion of an empty recipe narrows nothing, so a value that overflows its
    elem must not raise in the stream either."""
    spec = {"pattern": "constant", "elem": "f16", "count": 0, "value": 65520.0}
    with np.errstate(over="raise"):
        assert sp.expand(spec) == b""
        assert b"".join(sp.iter_pattern_bytes(**sp.recipe_args(spec))) == b""


def test_a_stream_past_the_cap_is_refused_as_the_full_expansion_is():
    """The stream yielded chunks of a count no whole-buffer expansion could hold.
    It now refuses past the expansion cap, before any chunk."""
    with pytest.raises(ValueError, match="cap"):
        next(iter(sp.iter_pattern_bytes("zero", "u8", 1 << 63)))
    with pytest.raises(ValueError, match="cap"):
        next(iter(sp.iter_pattern_bytes("constant", "f32", sp.MAX_EXPAND_BYTES // 4 + 1, value=1.0)))


def test_a_short_stream_builds_no_32_mib_block():
    """A 4-byte constant streamed for its digest took 38 ms building a whole chunk."""
    tracemalloc.start()
    try:
        out = b"".join(sp.iter_pattern_bytes("constant", "u32", 1, value=7))
        held = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert out == (7).to_bytes(4, "little") and held < (1 << 20)


def test_a_large_constant_holds_about_twice_its_bytes_not_ten_times():
    n = 32 << 20

    def peak(fn):
        tracemalloc.start()
        try:
            out = fn()
            return len(out), tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    # the control proves numpy's buffers are traced: the full expansion holds int64 values
    assert peak(lambda: _full("constant", "u8", n, 1))[1] >= 8 * n
    size, held = peak(lambda: sp.pattern_bytes("constant", "u8", n, value=1))
    assert size == n and held <= 2.2 * n


def test_a_streamed_constant_never_holds_the_buffer():
    n = (96 << 20) + 5                            # three whole chunks and a partial one
    h = hashlib.sha256()
    tracemalloc.start()
    try:
        size = 0
        for chunk in sp.iter_pattern_bytes("constant", "u8", n, value=1):
            h.update(chunk)
            size += len(chunk)
        held = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert size == n and held <= 3 * sp.UNIFORM_CHUNK_BYTES
    assert h.digest() == hashlib.sha256(bytes([1]) * n).digest()
