"""roundtrip.encode_predicate: the public text -> 4-bit guard-predicate helper."""
import pytest
import roundtrip as RT


@pytest.mark.parametrize("pred, want", [
    (None, 7), ("", 7), ("@PT", 7), ("garbage", 7),          # unpredicated / unparsable -> PT
    ("@P0", 0), ("@P3", 3), ("@P7", 7),
    ("@!P0", 8), ("@!P5", 13),                               # bit 3 negates
    ("@UP0", 0), ("@!UP1", 9), (" @!PT ", 15),
])
def test_encode_predicate(pred, want):
    assert RT.encode_predicate(pred) == want


@pytest.mark.parametrize("guard", [3, 7, 10])
def test_reserved_fields_leave_the_sm75_frnd_guard_alone(guard):
    # FRND_0B13 had no guard field on sm_75, so a reserved-field entry forced PT there.
    # The table now has one: @P3, unguarded and @!P2 words pass the guard.
    from sass_assemble_reserved import reserved_field_error
    word = 0x000fc2000030d8000000480000020b13 | guard << 12
    assert reserved_field_error("FRND.F64.TRUNC R2, c[0x0][0x120];", {"vk": "FRND_0B13", "ic": word}, "sm_75") is None
