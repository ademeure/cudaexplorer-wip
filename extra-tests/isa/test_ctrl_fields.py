"""tools/ctrl_fields.py: the control word as named fields, a layout-order list (the
compact JSONL `c`) and the editable `stall= yield= ...` spelling."""
import random

import ctrl_fields
import pytest
import roundtrip

_SCHED = sum(1 << b for b in range(105, 122))
_SCHED_AND_REUSE = sum(1 << b for b in range(105, 126))


def test_every_form_packs_back_to_the_same_control_bits():
    rng = random.Random(5)
    for _ in range(2000):
        ic = rng.getrandbits(128)
        assert ctrl_fields.word_of(ctrl_fields.fields_of(ic)) == ic & _SCHED
        assert ctrl_fields.word_of_values(ctrl_fields.values_of(ic)) == ic & _SCHED
        assert ctrl_fields.parse_sched(ctrl_fields.format_sched(ic)) == ic & _SCHED_AND_REUSE


def test_a_truncated_compact_row_refuses_to_decode():
    # a missing field must not decode as zero (p8w2/base indexed c[0]..c[4])
    with pytest.raises(IndexError):
        ctrl_fields.word_of_values([1, 0, 7, 7])
    with pytest.raises(IndexError):
        roundtrip.compact_decode({"v": "", "c": []}, {})


def test_a_missing_spelling_key_takes_its_neutral_value():
    assert ctrl_fields.parse_sched("stall=5") == (5 << 105) | (7 << 110) | (7 << 113)
