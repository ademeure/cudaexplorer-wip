"""sass-isa/tools/variant_walk.py reaches nested and sub-operand modifier groups, and modcombo's seed
ladder writes their single-valued groups into the schema-default word."""
import modcombo as MC
import variant_walk as VW


def _variant_with_nested_groups():
    return {
        "opcode": {"start": 0, "len": 12, "value": 0x321},
        "opcode_parts": [{"start": 0, "len": 12, "value": 0x321}],
        "flags": [],
        "modifier_groups": [{"start": 80, "len": 2, "values": {"2": "ONLY"}}],
        "reserved_bits": [],
        "operands": [{
            "index": 0, "kind": "RUR", "bits": [[24, 8]], "flags": [],
            "extra_modifier_groups": [{
                "bits": [[72, 2]], "values": {
                    "0": "", "1": "A", "2": "B", "3": "C",
                },
            }],
            "sub_operands": [{
                "kind": "R", "role": "r_addr", "bits": [[24, 8]],
                "modifier_group": {
                    "start": 74, "len": 2,
                    "values": {"0": "", "1": "U32", "2": "64", "3": "128"},
                },
                "flags": [{"bit": 76, "name": "NEG"}],
            }],
        }],
    }


def test_nested_modifier_groups_are_walked():
    v = _variant_with_nested_groups()
    groups = {tuple(VW.group_windows(g)) for g in VW.iter_modifier_groups(v)}
    assert groups == {((80, 2),), ((72, 2),), ((74, 2),)}


def test_only_single_valued_groups_are_fixed():
    assert VW.variant_fixed_groups(_variant_with_nested_groups()) == [([(80, 2)], 2)]


def test_reserved_tokens_are_not_valid_options():
    g = {"start": 0, "len": 2, "values": {"0": "", "1": "A.INVALID1", "2": "???2", "3": "B"}}
    assert VW.group_options(g) == ([0, 1, 2, 3], [3])


def test_the_seed_ladder_has_the_schema_default_with_fixed_groups():
    v = _variant_with_nested_groups()
    default = MC._fixed_base(v)
    assert default & 0xfff == 0x321
    assert (default >> 80) & 3 == 2
    ladder = MC.seed_ics({"variants": {"0321.X": v}}, "0321.X", v, deep=False)
    assert default in [ic for ic, _source in ladder]
