"""rsi_core.sass_text.depbar_form: the one DEPBAR operand parser every scoreboard reader shares,
and what each spelling drains outright."""

import pytest

from rsi_core.sass_text import DepbarForm, depbar_drains, depbar_form, depbar_named

_ALL = frozenset(range(6))

def _form(sb, count, reg, listed, guarded=False):
    return DepbarForm(sb, count, reg, frozenset(listed), guarded, True)

def _unknown(guarded=False):
    return DepbarForm(None, None, None, frozenset(), guarded, False)

@pytest.mark.parametrize("text,form,drains", [
    # a bare set drains every listed index
    ("DEPBAR {5,4,3,2,1,0} ;", _form(None, None, None, _ALL), _ALL),
    ("DEPBAR { 3 , 1 }", _form(None, None, None, {1, 3}), {1, 3}),
    # a full .LE drains its index; the count is hex or decimal
    ("DEPBAR.LE SB0, 0x0 ;", _form(0, 0, None, ()), {0}),
    ("DEPBAR.LE SB2 , 0", _form(2, 0, None, ()), {2}),
    # a nonzero count is a counted wait: it drains nothing outright
    ("DEPBAR.LE SB5, 0xf ;", _form(5, 15, None, ()), ()),
    ("DEPBAR.LE SB2 , 010", _form(2, 10, None, ()), ()),
    # a register count is a counted wait whose count is unknown
    ("DEPBAR.LE SB1, UR6 ;", _form(1, None, "UR6", ()), ()),
    # the combined form is a .LE wait; its list drains nothing
    ("DEPBAR.LE SB1, 0x0, {3,2} ;", _form(1, 0, None, {2, 3}), {1}),
    ("DEPBAR.LE SB0, UR6, {3,1} ;", _form(0, None, "UR6", {1, 3}), ()),
    # a guard that may be false: the form is read, but nothing is drained or counted
    ("@P0 DEPBAR.LE SB0, 0x0 ;", _form(0, 0, None, (), True), ()),
    ("@!P1 DEPBAR {1,0}", _form(None, None, None, {0, 1}, True), ()),
    ("@PT DEPBAR.LE SB3, 0x1", _form(3, 1, None, ()), ()),
    # spellings outside the grammar, and indices that are not scoreboards, drain nothing
    ("DEPBAR ;", _unknown(), ()),
    ("DEPBAR SB0, 0x0", _unknown(), ()),
    ("DEPBAR.LE SB6, 0x0", _unknown(), ()),
    ("DEPBAR {6,0}", _unknown(), ()),
    ("DEPBAR {}", _unknown(), ()),
    ("DEPBAR.LE SB0, R6", _unknown(), ()),
    ("DEPBAR.LE SB0, 0x0, {1}, {2}", _unknown(), ()),
    ("DEPBAR.GE SB0, 0x0", _unknown(), ()),
    # the opcode token is read as written: a `?` annotation, attached or trailing, is unknown
    ("DEPBAR.LE?garbage SB0, 0x0", _unknown(), ()),
    ("DEPBAR.LE? SB0, 0x0", _unknown(), ()),
    ("DEPBAR? {1,0}", _unknown(), ()),
    ("@P0 DEPBAR.LE SB0", _unknown(True), ()),
    # not a DEPBAR at all: the opcode token, modifiers aside, must be DEPBAR
    ("LDGDEPBAR ;", None, ()),
    ("WARPGROUP.DEPBAR.LE gsb0, 0x0 ;", None, ()),
    ("NOP ; // DEPBAR.LE SB0, 0x0", None, ()),
    ("", None, ()),
])
def test_each_depbar_spelling_drains_what_it_waits_on(text, form, drains):
    got = depbar_form(text)
    assert got == form
    assert depbar_drains(got) == frozenset(drains)

@pytest.mark.parametrize("text,named,drains_guard_on", [
    ("DEPBAR.LE SB1, 0x0, {3,2} ;", {1, 2, 3}, {1}),
    ("DEPBAR.LE SB1, UR6 ;", {1}, ()),
    ("@P0 DEPBAR.LE SB0, 0x0 ;", {0}, {0}),
    ("@!P1 DEPBAR {1,0}", {0, 1}, {0, 1}),
    ("DEPBAR.LE?garbage SB0, 0x0", _ALL, ()),
    ("@P0 DEPBAR.LE SB0", _ALL, ()),
    ("LDGDEPBAR ;", (), ()),
])
def test_the_indices_a_depbar_names_and_a_guard_known_true(text, named, drains_guard_on):
    """depbar_named bounds what the row may wait on (any index for a spelling outside the
    grammar). guard_on, from a caller that knows the guard is true on every lane (a traced
    path), lets a guarded DEPBAR drain as the same row unguarded would."""
    got = depbar_form(text)
    assert depbar_named(got) == frozenset(named)
    assert depbar_drains(got, guard_on=True) == frozenset(drains_guard_on)
