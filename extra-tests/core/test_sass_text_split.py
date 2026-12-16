"""rsi_core.sass_text.split_operands: the one top-level operand splitter."""

import pytest

from rsi_core.sass_text import depbar_form, split_operands

@pytest.mark.parametrize("text, ops", [
    ("SB0, {4,3}", ["SB0", "{4,3}"]),                       # braces nest (DEPBAR's set)
    ("R1, [R1+0x10]", ["R1", "[R1+0x10]"]),                 # brackets nest
    ("R0, c[0x0][0x160], desc[UR4][R2.64]", ["R0", "c[0x0][0x160]", "desc[UR4][R2.64]"]),
    ("R1, 32@lo((sym, 0x4))", ["R1", "32@lo((sym, 0x4))"]),  # parentheses nest
    ("  R1 ,   R2  ", ["R1", "R2"]),                        # each operand stripped
    ("A,,B", ["A", "", "B"]),                               # an empty operand is kept
    ("A, ", ["A", ""]),                                     # so is an empty tail after a comma
    ("", []),
    ("   ", []),
    (None, []),
    ("R1], R2", ["R1]", "R2"]),                             # depth is clamped at 0
])
def test_split_operands(text, ops):
    assert split_operands(text) == ops

def test_the_kept_empty_tail_lets_the_depbar_parser_refuse_a_trailing_comma():
    assert depbar_form("DEPBAR.LE SB0, 0x1").known
    assert not depbar_form("DEPBAR.LE SB0, 0x1,").known
