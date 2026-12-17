"""rsi_core.names: the capped, hashed file stem for kernel symbols.

The golden values are the same as the Rust unit test
``kernel_file_stem_tests`` in ``cudaparsers/src/toolchain/manifest.rs``, so a Python
tool and ``cuda-edit dump`` name one kernel the same way.
"""
from __future__ import annotations

from rsi_core import names

def test_short_names_are_unchanged():
    assert names.kernel_file_stem("a::b<c>(int)") == "a__b_c__int_"
    edge = "x" * names.STEM_MAX
    assert names.kernel_file_stem(edge) == edge
    assert names.cap_stem("short", "a-much-longer-key") == "short"

def test_long_names_keep_a_prefix_and_hash_the_full_symbol():
    over = "x" * (names.STEM_MAX + 1)
    assert names.kernel_file_stem(over) == "x" * 80 + "_324d7507"
    mangled = "_Z" + "N" * 200
    assert names.kernel_file_stem(mangled) == "_Z" + "N" * 78 + "_0afbda6c"
    a, b = "_Z" + "N" * 300 + "A", "_Z" + "N" * 300 + "B"
    assert names.kernel_file_stem(a) != names.kernel_file_stem(b)
    assert len(names.kernel_file_stem(a).encode()) == 89

def test_cap_stem_hashes_the_key_not_the_sanitized_text():
    # two symbols that sanitize alike still get different stems
    s1, s2 = "_Z" + "a<" * 100, "_Z" + "a>" * 100
    st = names.sanitize(s1)
    assert st == names.sanitize(s2)
    assert names.cap_stem(st, s1) != names.cap_stem(st, s2)

def test_never_splits_a_character():
    wide = "y" * 79 + "é" + "z" * 100
    got = names.kernel_file_stem(wide)
    assert got.startswith("y" * 79 + "_")
    got.encode("utf-8")  # valid

def test_real_transformer_engine_length_fits():
    name = "_ZN18transformer_engine6detail" + "NS4_IJS6_iEEE" * 140
    assert len(name) > 1800
    stem = names.kernel_file_stem(name)
    assert len((stem + ".ktime-plan.json").encode()) < 255
