"""A row may name a register without replacing the whole value."""
import pytest

from rsi_core.sass_text import definite_writes, write_mask


@pytest.mark.parametrize("text", [
    "HADD2 R6.H1, R8, R9",
    "UTCATOMSWS.AND R6, UR4",
    "MOV R6, R8.reuse, 0x3",
    "LDG.E R6, desc[UR4][R20.64], !PT",
    "@PT LDG.E R6, [R2], P0 ;",
])
def test_a_partial_write_can_leave_the_destination_live(text):
    assert definite_writes(text, {"R6"}) == set()


@pytest.mark.parametrize("text", [
    "MOV R6, R8, 015",  # decimal 15
    "LDG.E R6, [R2], PT ;",
    "LDG.E P1, R6, [R2]",  # leading predicate is a destination
    "@P1 MOV R6, R8",      # some proofs already know P1 holds
    "SEL R6, R7, R8, P1",  # either choice replaces R6
])
def test_a_write_replaces_the_destination_when_its_guard_holds(text):
    assert write_mask(text) is None
    assert definite_writes(text, {"R6"}) == {"R6"}


def test_each_mask_nibble_names_its_own_registers():
    writes = {f"UR{i}" for i in range(8, 12)} | {f"UR{i}" for i in range(16, 20)}
    row = "LDCU.256 UR8, UR16, c[0x0][0x380]"
    assert definite_writes(row, writes) == writes
    assert definite_writes(row + ", 0x13", writes) == {"UR8", "UR16", "UR17"}
    assert definite_writes(row + ", 017", writes) == {"UR8", "UR16"}
    assert definite_writes(row + ", 0x100", writes) == set()
    assert definite_writes(row.replace("UR16", "URZ") + ", 0x33", writes) == {"UR8", "UR9"}
    assert definite_writes(row + ", 0x33", {"UR8"}) == {"UR8"}
