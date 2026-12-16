"""The lossless editor must treat shared physical fields as one transaction."""

import pytest

from roundtrip_text import _apply_ops, _ops_text


def test_editing_either_alias_keeps_the_change_and_the_rest_of_the_word():
    variant = {"operands": [{"kind": "R", "bits": [[32, 8]]},
                             {"kind": "R", "bits": [[32, 8]]}]}
    original = (26 << 32) | (1 << 123) | 0x731d
    expected = (original & ~(255 << 32)) | (27 << 32)
    assert _ops_text(original, variant) == "R26 R26"
    for edit in ("R27 R26", "R26 R27", "R27 R27"):
        assert _apply_ops(original, variant, edit) == expected
    assert _apply_ops(original, variant, "R26 R26") == original
    with pytest.raises(ValueError, match="conflicting operand edits"):
        _apply_ops(original, variant, "R27 R28")


def test_partially_overlapping_edits_must_agree_on_shared_bits():
    variant = {"operands": [{"kind": "I", "bits": [[40, 8]]},
                             {"kind": "I", "bits": [[44, 8]]}]}
    assert _apply_ops(7, variant, "0x21 0x32") == 7 | (0x321 << 40)
    with pytest.raises(ValueError, match="conflicting operand edits"):
        _apply_ops(7, variant, "0x21 0x33")
