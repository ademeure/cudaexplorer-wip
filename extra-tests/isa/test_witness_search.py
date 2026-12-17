"""The bounded witness search in sass-isa/tools/witness_search.py, which the Encoding lab's synthesis
(modcombo.seed_ics) and the viewer's /api/witness use when no shipped witness lands."""
import copy

import schema_decode as SD
import witness_search as WS


def test_bounded_search_finds_a_late_head_value():
    vk = "1.X_c[I][I]:t2"
    variant = {
        "base_name": "X",
        "opcode": {"start": 0, "len": 12, "value": 1},
        "modifier_groups": [{
            "bits": [[40, 8]],
            "values": {str(raw): f"M{raw}" for raw in range(256)},
        }],
        "operands": [{"index": 0, "kind": "c[I][I]", "bits": [[56, 8]]}],
    }
    schema = {"variants": {vk: variant}}
    old_keys = SD.find_variant_keys
    try:
        SD.find_variant_keys = lambda _schema, ics: [
            vk if ((ic >> 40) & 255) == 200 else None for ic in ics
        ]
        result = WS.search_witness(schema, vk)
    finally:
        SD.find_variant_keys = old_keys
    assert result.matched
    assert ((result.witness >> 40) & 255) == 200


def test_shared_search_expands_before_complete_head_domain_is_consumed():
    target, sibling = "1.X_R:t2", "1.X_R:t1"
    schema = {"variants": {
        target: {
            "base_name": "X",
            "opcode": {"start": 0, "len": 12, "value": 1},
            "modifier_groups": [{
                "bits": [[40, 8]],
                "values": {str(raw): f"M{raw}" for raw in range(256)},
            }],
            "operands": [{"index": 0, "kind": "R", "bits": [[16, 8]]}],
        },
        sibling: {
            "base_name": "X",
            "opcode": {"start": 0, "len": 12, "value": 1},
            "reserved_bits": [{"start": 60, "len": 1, "value": 0}],
            "operands": [{"index": 0, "kind": "R", "bits": [[16, 8]]}],
        },
    }}

    def resolve(_schema, ics):
        return [target if ((ic >> 60) & 1) else sibling for ic in ics]

    result = WS.search_witness(schema, target, resolve=resolve)
    assert result.matched and ((result.witness >> 60) & 1) == 1
    assert result.probes < result.budget


def test_shared_search_interleaves_combined_sibling_windows():
    target, sibling = "1.X_R", "1.X_R_shadow"
    common = {
        "base_name": "X",
        "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [{"index": 0, "kind": "R", "bits": [[16, 8]]}],
    }
    schema = {"variants": {
        target: copy.deepcopy(common),
        sibling: {**copy.deepcopy(common), "reserved_bits": [
            {"start": 40, "len": 4, "value": 0},
            {"start": 52, "len": 3, "value": 0},
        ]},
    }}
    routed = []

    def resolve(_schema, ics):
        routed.extend(ics)
        return [target if ((ic >> 40) & 15) == 15
                and ((ic >> 52) & 7) == 7 else sibling for ic in ics]

    result = WS.search_witness(schema, target, budget=64, resolve=resolve)
    assert result.matched and result.witness is not None
    assert result.probes == len(routed) <= 32
    assert result.witness & 0xfff == 1  # legacy opcode survives probing


def test_shared_search_miss_is_only_budget_exhaustion():
    vk = "1.X_R"
    schema = {"variants": {vk: {
        "base_name": "X",
        "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [{"index": 0, "kind": "R", "bits": [[16, 8]]}],
    }}}
    routed = []

    def resolve(_schema, ics):
        routed.extend(ics)
        return [None] * len(ics)

    result = WS.search_witness(schema, vk, budget=4, resolve=resolve)
    assert result == WS.WitnessSearchResult(
        "budget_exhausted", None, 4, 4)
    assert len(routed) == 4


def test_shared_multi_search_round_batch_is_serial_exact():
    variants = {
        f"{opcode}.X_R": {
            "base_name": "X",
            "opcode": {"start": 0, "len": 12, "value": opcode},
            "operands": [{"index": 0, "kind": "R", "bits": [[16, 8]]}],
        }
        for opcode in range(1, 33)
    }
    schema = {"variants": variants}
    by_opcode = {variant["opcode"]["value"]: key
                 for key, variant in variants.items()}
    calls = {"serial": 0, "batched": 0}

    def resolver(mode):
        def resolve(_schema, ics):
            calls[mode] += 1
            return [by_opcode.get(ic & 0xfff) for ic in ics]
        return resolve

    keys = sorted(variants)
    serial = {
        key: WS.search_witness(
            schema, key, resolve=resolver("serial"))
        for key in keys
    }
    batched = WS.search_witnesses(
        schema, keys, resolve=resolver("batched"))
    assert batched == serial
    assert list(batched) == keys
    assert calls["batched"] == 1
    assert calls["serial"] == len(keys)


def test_shared_head_domain_includes_root_reuse_gate():
    variant = {
        "reuse_gate_bit": 109,
        "modifier_groups": [{"bit": 20}],
    }
    assert WS.head_domain_bits(variant) == [20, 109]


def _variant(value, source_key):
    return {
        "source_key": source_key,
        "opcode": {"start": 0, "len": 12, "value": value},
        "opcode_parts": [{"start": 0, "len": 12, "value": value}],
        "operands": [],
    }


def test_cross_opcode_source_key_is_not_an_acceptable_witness_route():
    schema = {"variants": {
        "2468.LDGMC_R_RUR": _variant(2468, "2468.LDGMC_R_RUR"),
        "2469.SYNTH_R_MEM": _variant(2469, "2468.LDGMC_R_RUR"),
    }}

    def resolve(_schema, ics):
        return [
            "2468.LDGMC_R_RUR" if ic == 0x9A4
            else "2469.SYNTH_R_MEM" if ic == 0x9A5
            else None
            for ic in ics
        ]

    result = WS.search_witness(
        schema, "2469.SYNTH_R_MEM", seeds=[0x9A4, 0x9A5],
        budget=2, resolve=resolve,
    )
    assert result.matched
    assert result.witness == 0x9A5


def test_reverse_source_key_relationship_is_not_an_alias_either():
    schema = {"variants": {
        "2469.LDGMC_R_RUR": _variant(2469, "2469.LDGMC_R_RUR"),
        "2469.SYNTH_R_MEM": _variant(2469, "2469.LDGMC_R_RUR"),
    }}

    def resolve(_schema, ics):
        return [
            "2469.SYNTH_R_MEM" if ic == 1
            else "2469.LDGMC_R_RUR" if ic == 2
            else None
            for ic in ics
        ]

    result = WS.search_witness(
        schema, "2469.LDGMC_R_RUR", seeds=[1, 2],
        budget=2, resolve=resolve,
    )
    assert result.matched
    assert result.witness == 2


def test_candidate_search_keeps_later_self_routes_for_oracle_ranking():
    schema = {"variants": {
        "1.OP": {
            **_variant(1, "1.OP"),
            "modifier_groups": [{
                "start": 8, "len": 2,
                "values": {"0": "???0", "2": "CLEAN"},
            }],
        },
    }}

    result = WS.search_witness_candidates(
        schema, "1.OP", seeds=[0x001, 0x201], budget=2,
        resolve=lambda _schema, ics: ["1.OP" for _ic in ics],
    )

    assert result.matched
    assert result.witnesses == (0x001, 0x201)
    assert result.probes == 2


def _sb(ic, value):
    return ic | (value << 110)


def test_scoreboard_bits_merge_probes_only_where_no_variant_routes_on_them():
    """sm_75 1309.BAR_R pins bits [110,3] = 7 and outranks 1309.SYNTH_R_I there,
    so a probe that differs only in the scoreboard bits can route elsewhere:
    those probes stay distinct. An opcode no variant routes on 110-115 for
    asks one routing question per word without its scoreboard bits."""
    pinned = _variant(1309, "1309.BAR_R")
    pinned["reserved_bits"] = [{"start": 110, "len": 3, "value": 7}]
    schema = {"variants": {
        "1309.BAR_R": pinned,
        "1309.SYNTH_R_I": _variant(1309, "1309.SYNTH_R_I"),
        "2468.LDGMC_R_RUR": _variant(2468, "2468.LDGMC_R_RUR"),
    }}
    table = WS.scoreboard_routing(schema)
    assert table == {(0, 12): {1309: True, 2468: False}}
    bar, ldg = 1309, 2468
    assert WS.probe_key(_sb(bar, 63), table) != WS.probe_key(_sb(bar, 0), table)
    assert WS.probe_key(_sb(ldg, 63), table) == WS.probe_key(_sb(ldg, 0), table) == ldg
    # an opcode no variant has routes nowhere with any scoreboard value
    assert WS.probe_key(_sb(7, 63), table) == 7


def test_unreadable_routing_keeps_every_probe_distinct():
    odd = _variant(2468, "2468.LDGMC_R_RUR")
    odd["route_when"] = [{"any": [{"field": [84, 3], "equals": 7}]}]
    table = WS.scoreboard_routing({"variants": {"2468.LDGMC_R_RUR": odd}})
    assert table is None
    assert WS.probe_key(_sb(2468, 63), table) == _sb(2468, 63)
