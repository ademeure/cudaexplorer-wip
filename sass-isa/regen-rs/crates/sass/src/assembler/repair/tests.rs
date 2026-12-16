use super::*;
use serde_json::json;

/// Bracket-shape pins: their polarity filter must match `encode::direct_bank_gate`.
#[test]
fn bracket_shape_bits_are_pinned_like_an_operand_field() {
    let bit_of = |v: &Value, b: u32| {
        pinned_sources(v)
            .iter()
            .any(|s| s.wins.as_slice() == [(b, 1)] && s.hard)
    };
    let op = |extra: Value| {
        let mut o = json!({"kind": "desc[UR][RI]", "bits": [[24, 8]],
                           "desc_mode_bit": {"bit": 101, "desc_value": 1}});
        for (k, val) in extra.as_object().unwrap() {
            o.as_object_mut().unwrap().insert(k.clone(), val.clone());
        }
        json!({"operands": [o]})
    };
    let good = op(json!({"direct_bank_as_ur": [{"bit": 76, "bit_equals": 0}]}));
    assert!(bit_of(&good, 101), "desc_mode_bit must pin");
    assert!(bit_of(&good, 76), "a single-bit gate must pin");
    for bad in [
        json!({"direct_bank_as_ur": false}),
        json!({"direct_bank_as_ur": [{"bit": 76, "bit_equals": 2}]}),
        json!({"direct_bank_as_ur": [{"bit": 76}]}),
        json!({"direct_bank_as_ur": [{"bit": 200, "bit_equals": 0}]}),
        json!({"direct_bank_as_ur": [{"bit": 76, "bit_equals": 0},
                                     {"bit": 90, "bit_equals": 1}]}),
    ] {
        let v = op(bad.clone());
        assert!(bit_of(&v, 101), "the mode bit still pins: {bad}");
        assert!(!bit_of(&v, 76), "must not pin a non-single-bit law: {bad}");
    }
    // The pin steers sm_80 `mod_joint_72_3`: codes 5 and 7 both render `E`, only 7 keeps bit 76.
    let v = json!({"operands": [{"kind": "desc[UR][RI]", "bits": [[24, 8]],
                   "direct_bank_as_ur": [{"bit": 76, "bit_equals": 0}]}]});
    let g = json!({"bits": [[72, 1], [76, 1], [90, 1]],
                   "values": {"1": "E", "5": "E", "7": "E"}});
    let gw = group_wins(&g);
    let pins = pinned_sources(&v);
    let ic = (1u128 << 76) | (1u128 << 90);
    assert_eq!(
        pin_adjust_group_code(ic, &g, &gw, 5, "E", &pins, &[], None),
        Some(7),
        "must re-point to the E code that preserves the pinned bit 76"
    );
}

/// Identity arm: `[(76,1)]` is both a group window and the law's; the law
/// pins regardless, and with no preserving code the writer refuses.
#[test]
fn a_field_pin_on_the_groups_own_window_is_not_the_group() {
    let v = json!({"operands": [{"kind": "desc[UR][RI]", "bits": [[24, 8]],
                   "direct_bank_as_ur": [{"bit": 76, "bit_equals": 0}],
                   "modifier_group": {"bits": [[76, 1]],
                                      "values": {"0": "X", "1": ""}}}]});
    let g = &v["operands"][0]["modifier_group"];
    let gw = group_wins(g);
    let pins = pinned_sources(&v);
    assert_ne!(
        pin_raw_mask(&gw, &pins),
        0,
        "the law bit must pin the group's own window"
    );
    assert_ne!(hard_pin_raw_mask(&gw, &pins), 0);
    let ic = 1u128 << 76;
    assert_eq!(
        pin_adjust_group_code(ic, g, &gw, 0, "X", &pins, &[], None),
        None,
        "no X code preserves the hard bit -> refusal, never fallback"
    );
    let free = json!({"operands": [{"kind": "R", "bits": [[24, 8]],
                      "modifier_group": {"bits": [[76, 1]],
                                         "values": {"0": "X", "1": ""}}}]});
    let gf = &free["operands"][0]["modifier_group"];
    assert_eq!(pin_raw_mask(&group_wins(gf), &pinned_sources(&free)), 0);
}

/// A conflict only with a sibling group stays a preference: `code0` stands.
#[test]
fn soft_group_pin_conflict_still_falls_back_to_code0() {
    let v = json!({"operands": [
        {"kind": "R", "bits": [[8, 4]],
         "modifier_group": {"bits": [[70, 2]], "values": {"1": "A"}},
         "extra_modifier_groups": [{"bits": [[71, 2]], "values": {"2": "B"}}]}
    ]});
    let g = &v["operands"][0]["modifier_group"];
    let gw = group_wins(g);
    let pins = pinned_sources(&v);
    assert_ne!(pin_raw_mask(&gw, &pins), 0);
    assert_eq!(hard_pin_raw_mask(&gw, &pins), 0);
    let ic = 1u128 << 71;
    assert_eq!(
        pin_adjust_group_code(ic, g, &gw, 1, "A", &pins, &[], None),
        Some(1),
        "a soft conflict is a preference, not a refusal"
    );
}

/// `gate_array` and `gated_group_renders` read `emit_when` independently and
/// must agree on all four shapes.
#[test]
fn both_lanes_read_emit_when_the_same_way() {
    // (shape, is-a-gate, ic in which the token renders, None = never)
    let cases: [(Option<Value>, bool, Option<u128>); 4] = [
        (None, false, Some(0)),                       // absent: ungated
        (Some(json!([])), false, Some(0)),            // empty conjunction: always true
        (Some(Value::Null), true, None),              // non-array: conditional_holds = false
        (Some(json!([{"bit": 5, "bit_equals": 1}])), true, Some(1u128 << 5)),
    ];
    for (shape, is_gate, renders_at) in cases {
        let mut o = json!({"constant_post": ["E"]});
        let mut g = json!({"bits": [[10, 1]], "values": {"0": "T", "1": "T"}});
        if let Some(s) = shape.clone() {
            o.as_object_mut().unwrap().insert("emit_when".into(), s.clone());
            g.as_object_mut().unwrap().insert("emit_when".into(), s);
        }
        assert_eq!(
            gate_array(&o, "emit_when"),
            is_gate,
            "ldg-side gate verdict wrong for {shape:?}"
        );
        let gw = group_wins(&g);
        for probe in [0u128, 1u128 << 5] {
            let got = gated_group_renders(&g, &gw, probe, 0, "T");
            let want = renders_at.is_some_and(|r| !is_gate || probe == r);
            assert_eq!(
                got, want,
                "selector-side render verdict wrong for {shape:?} at ic={probe:#x}"
            );
        }
    }
}

/// Over the bracket-shape bits, `nongroup_pin_mask` covers everything
/// `pinned_sources` pins, on operands and sub-operands.
#[test]
fn nongroup_pin_mask_covers_every_bracket_shape_bit_pinned_sources_does() {
    let shape = |b_mode: u64, b_gate: u64| {
        json!({"kind": "desc[UR][RI]", "bits": [[24, 8]],
               "desc_mode_bit": {"bit": b_mode, "desc_value": 1},
               "direct_bank_as_ur": [{"bit": b_gate, "bit_equals": 0}]})
    };
    for v in [
        json!({"operands": [shape(101, 76)]}),
        json!({"operands": [{"kind": "[RI]", "bits": [[32, 8]],
                             "sub_operands": [shape(101, 76)]}]}),
    ] {
        let m = nongroup_pin_mask(&v);
        assert!(m & (1u128 << 101) != 0, "desc_mode_bit must be hard-pinned: {v}");
        assert!(m & (1u128 << 76) != 0, "direct_bank gate must be hard-pinned: {v}");
        let mut seen = 0u32;
        for s in pinned_sources(&v) {
            if let [(b, 1)] = s.wins.as_slice() {
                if *b == 101 || *b == 76 {
                    assert!(m & (1u128 << b) != 0, "pin sets disagree on bit {b}");
                    seen += 1;
                }
            }
        }
        assert!(seen >= 2, "both bracket-shape bits must be pin sources: {v}");
    }
    // A law `direct_bank_gate` refuses to write must not be hard-pinned either.
    for bad in [
        json!({"direct_bank_as_ur": false}),
        json!({"direct_bank_as_ur": [{"bit": 76, "bit_equals": 2}]}),
        json!({"direct_bank_as_ur": [{"bit": 76}]}),
        json!({"direct_bank_as_ur": [{"bit": 76, "bit_equals": 0},
                                     {"bit": 90, "bit_equals": 1}]}),
    ] {
        let mut o = json!({"kind": "desc[UR][RI]", "bits": [[24, 8]],
                           "desc_mode_bit": {"bit": 101, "desc_value": 1}});
        for (k, val) in bad.as_object().unwrap() {
            o.as_object_mut().unwrap().insert(k.clone(), val.clone());
        }
        let m = nongroup_pin_mask(&json!({"operands": [o]}));
        assert!(m & (1u128 << 101) != 0, "the mode bit still pins: {bad}");
        assert!(m & (1u128 << 76) == 0, "must not hard-pin bit 76: {bad}");
    }
}

#[test]
fn compound_head_permutations_are_ordered_without_a_mnemonic_registry() {
    let variant = json!({"base_name": "NEW_CONVERSION", "modifier_groups": [
        {"bits": [[77, 2]], "values": {"0": "E5M2.E4M3.UNPACK_B",
            "1": "E4M3.E5M2.UNPACK_B", "2": "E5M2.BF16.UNPACK_B"}}
    ]});
    assert_eq!(ambiguous_head_tokens(&variant), vec!["E4M3", "E5M2"]);
    let repeated = json!({"modifier_groups": [{"values": {
        "0": "A.A.B", "1": "A.B.A"}}]});
    assert_eq!(ambiguous_head_tokens(&repeated), vec!["A", "B"]);
}

/// Twin dtype groups over one vocabulary (sm_100a `QMUL4_027C`): order decides.
#[test]
fn ambiguous_head_tokens_are_the_shared_vocabulary() {
    let qmul4 = json!({"modifier_groups": [
        {"start": 77, "len": 3,
         "values": {"0": "E5M2x4", "1": "E4M3x4", "4": "E2M1x4"}},
        {"start": 80, "len": 3,
         "values": {"0": "E5M2x4", "1": "E4M3x4", "4": "E2M1x4"}},
        {"start": 84, "len": 1, "values": {"1": "SATFINITE"}}
    ]});
    assert_eq!(ambiguous_head_tokens(&qmul4),
               vec!["E2M1x4".to_string(), "E4M3x4".to_string(),
                    "E5M2x4".to_string()]);
    let plain = json!({"modifier_groups": [
        {"start": 77, "len": 1, "values": {"1": "E"}},
        {"start": 78, "len": 2, "values": {"1": "STRONG", "2": "WEAK"}}
    ]});
    assert!(ambiguous_head_tokens(&plain).is_empty());
    let compound = json!({"modifier_groups": [
        {"start": 70, "len": 2, "values": {"1": "GE.U32.AND"}},
        {"start": 72, "len": 2, "values": {"1": "U32"}}
    ]});
    assert_eq!(ambiguous_head_tokens(&compound), vec!["U32".to_string()]);
    let one = json!({"modifier_groups": [
        {"start": 77, "len": 3, "values": {"0": "A", "1": "B"}}]});
    assert!(ambiguous_head_tokens(&one).is_empty());
    assert!(ambiguous_head_tokens(&json!({})).is_empty());
}

#[test]
fn hostile_windows_are_bounded_and_overflow_safe() {
    // Bounded, overflow-free execution when the first window exhausts the u128.
    let huge = [(0u32, u32::MAX), (0u32, u32::MAX)];
    assert_eq!(wlen(&huge), u32::MAX);
    assert_eq!(wwrite(0, &huge, 1), 0);
    assert_eq!(wread(1, &huge), 1);
    assert_eq!(pen_over_flag_bits(&huge, u128::MAX, &[0, 127]), 2);

    let pins = vec![
        PinSrc { wins: vec![(0, 1)], mask: 1, hard: true },
        PinSrc { wins: vec![(127, 1)], mask: 1u128 << 127, hard: true },
    ];
    assert_eq!(pin_raw_mask(&huge, &pins), 1 | (1u128 << 127));

    let prior_overflow = [(u32::MAX, u32::MAX), (0, 1)];
    assert_eq!(pen_over_flag_bits(&prior_overflow, u128::MAX, &[0]), 0);
    assert_eq!(pin_raw_mask(&prior_overflow, &pins), 0);
}

#[test]
fn const_tokens_collects_operand_and_sub() {
    let v = json!({"operands": [
        {"kind": "R", "constant_post": ["SIGN"]},
        {"kind": "desc[UR][RI]", "sub_operands": [
            {"role": "ur_bank", "kind": "UR"},
            {"role": "r_addr", "kind": "R", "constant_post": ["64"]}
        ]}
    ]});
    let ct = const_tokens(&v);
    assert_eq!(ct.get("SIGN"), 1);
    assert_eq!(ct.get("64"), 1);
    assert_eq!(ct.get("EF"), 0);
    assert_eq!(
        const_tokens(&json!({"operands": [{"kind": "R"}]})).get("x"),
        0
    );
}

/// The LD/LDG/STG address twins are selector-gated, so their `.U32`/`.64` stay
/// countable tokens (`[UR30]` must keep the instruction-level `.64`).
#[test]
fn const_tokens_skips_gated_carriers() {
    let twins = json!({"operands": [{"kind": "desc[UR][RI]", "sub_operands": [
        {"role": "r_addr", "kind": "R", "constant_post": ["U32"],
         "emit_bit_clear": 90, "emit_when": [{"field": [[24, 8]], "not_equals": -1}]},
        {"role": "r_addr", "kind": "R", "constant_post": ["64"],
         "emit_bit_set": 90, "emit_when": [{"field": [[24, 8]], "not_equals": -1}]},
        {"role": "ur_bank", "kind": "UR"}
    ]}]});
    let ct = const_tokens(&twins);
    assert_eq!(ct.get("64"), 0, "a selector-gated decoration is a real token");
    assert_eq!(ct.get("U32"), 0);

    let sub_ct = |extra: Value| {
        let mut su = json!({"role": "r_addr", "kind": "R", "constant_post": ["64"]});
        for (k, val) in extra.as_object().unwrap() {
            su.as_object_mut().unwrap().insert(k.clone(), val.clone());
        }
        const_tokens(&json!({"operands": [{"kind": "RI", "sub_operands": [su]}]})).get("64")
    };
    assert_eq!(sub_ct(json!({"emit_bit_set": 90})), 0);
    assert_eq!(sub_ct(json!({"emit_bit_clear": 90})), 0);
    assert_eq!(sub_ct(json!({"emit_when": [{"bit": 90}]})), 0);
    // `emit_force_when` is never read on the sub path.
    assert_eq!(sub_ct(json!({"emit_force_when": [{"bit": 90}]})), 1);
    assert_eq!(sub_ct(json!({"emit_bit_set": "x"})), 1);
    // `[]` is always true; an explicit null always false.
    assert_eq!(sub_ct(json!({"emit_when": []})), 1);
    assert_eq!(sub_ct(json!({"emit_when": null})), 0);

    let op_ct = |extra: Value| {
        let mut o = json!({"kind": "R", "constant_post": ["SIGN"],
                           "sub_operands": [{"role": "r_addr", "kind": "R",
                                             "constant_post": ["64"]}]});
        for (k, val) in extra.as_object().unwrap() {
            o.as_object_mut().unwrap().insert(k.clone(), val.clone());
        }
        let ct = const_tokens(&json!({"operands": [o]}));
        (ct.get("SIGN"), ct.get("64"))
    };
    assert_eq!(op_ct(json!({"emit_when": [{"bit": 90}]})), (0, 0));
    assert_eq!(op_ct(json!({"emit": "never"})), (0, 0));
    // A non-empty `emit_force_when` only forces on; bit selectors are not operand keys.
    assert_eq!(op_ct(json!({"emit_force_when": [{"bit": 90}]})), (1, 1));
    // ...and it does not rescue an operand that is gated.
    assert_eq!(op_ct(json!({"emit": "never", "emit_force_when": [{"bit": 90}]})), (0, 0));
    // An empty `emit_force_when` is always true and wins before `emit` is read.
    assert_eq!(op_ct(json!({"emit": "never", "emit_force_when": []})), (1, 1));
    assert_eq!(op_ct(json!({"emit_when": [{"bit": 90}], "emit_force_when": []})), (1, 1));
    assert_eq!(op_ct(json!({"emit_bit_set": 90})), (1, 1));
    // An own constant_post exempts an operand from the nonsentinel/nonzero heuristics.
    assert_eq!(op_ct(json!({"emit": "nonsentinel"})), (1, 1));
    assert_eq!(op_ct(json!({})), (1, 1));
}

#[test]
fn clear_compound_extra_drops_unwanted_part() {
    let v = json!({"modifier_groups": [
        {"bits": [[73, 4]], "values": {
            "0": "ADD.EF.F16x2.RN", "1": "ADD.F16x2.RN",
            "2": "ADD.EF.F32", "3": "ADD.F32"}}
    ]});
    let ic = wwrite(0, &[(73, 4)], 0);
    let mut want = TokenBag::new();
    for t in ["ADD", "F16x2", "RN"] {
        want.add(t, 1);
    }
    let out = clear_compound_extra(ic, &v, "EF", &want, &[], false).unwrap();
    assert_eq!((out >> 73) & 0xf, 1); // -> ADD.F16x2.RN (EF gone)
    let v2 = json!({"modifier_groups": [
        {"bits": [[73, 4]], "values": {
            "0": "ADD.EF.F16x2.RN", "5": "ADD.F16x2.RN", "1": "ADD.F16x2.RN"}}
    ]});
    assert_eq!(
        (clear_compound_extra(ic, &v2, "EF", &want, &[], false).unwrap() >> 73) & 0xf,
        1
    );
    assert!(clear_compound_extra(ic, &v, "NOPE", &want, &[], false).is_none());
}

#[test]
fn clear_compound_extra_respects_wanted_multiplicity() {
    let v = json!({"modifier_groups": [
        {"bits": [[73, 2]], "values": {
            "0": "A.A.X", "1": "A", "2": "A.A"}}
    ]});
    let mut want = TokenBag::new();
    want.add("A", 1);
    let out = clear_compound_extra(0, &v, "X", &want, &[], false).unwrap();
    assert_eq!((out >> 73) & 3, 1);
}

#[test]
fn compound_clear_sheds_sibling_extras_in_one_write() {
    // LDGSTS in miniature: the reserved seed starts the group at `E.BYPASS.EF`;
    // re-pointing sheds both extras, and the loop must re-decode.
    let v = json!({
        "base_name": "LDX",
        "opcode": {"start": 0, "len": 8, "value": 90},
        "reserved_bits": [{"start": 10, "len": 1, "value": 1}],
        "operands": [{"kind": "R", "bits": [[16, 8]]}],
        "modifier_groups": [
            {"bits": [[8, 1], [9, 1], [10, 1]], "values": {
                "0": "", "1": "E", "4": "E.BYPASS.EF", "5": "E.BYPASS",
                "2": "BYPASS"}}
        ],
        "modifier_order": ["E", "BYPASS", "EF"]
    });
    let w = repair_ctx(&v);
    let ic0: u128 = 90 | (5u128 << 16) | (1u128 << 10);
    let mut reasons: Vec<String> = Vec::new();
    let inst = parse_legacy("LDX.E R5").unwrap();
    let ic = repair(ic0, &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 8) & 0x7, 1); // group re-pointed to bare "E"
}

#[test]
fn reorder_permuted_compound_value() {
    // F2F in miniature: the seed lands on `F32.BF16`, the text wants `BF16.F32`.
    // Base name F2F because the ordered dtype check applies only to conversions.
    let v = json!({
        "base_name": "F2F",
        "opcode": {"start": 0, "len": 8, "value": 90},
        "operands": [{"kind": "R", "bits": [[16, 8]]}],
        "modifier_groups": [
            {"bits": [[8, 4]], "values": {"3": "BF16.F32", "5": "F32.BF16"}}
        ]
    });
    let w = repair_ctx(&v);
    let ic0: u128 = 90 | (3u128 << 16) | (5u128 << 8); // seeded F32.BF16
    let mut reasons: Vec<String> = Vec::new();
    let inst = parse_legacy("F2F.BF16.F32 R3").unwrap();
    let ic = repair(ic0, &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 8) & 0xF, 3);
    let inst = parse_legacy("F2F.F32.BF16 R3").unwrap();
    let ic = repair(ic0, &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 8) & 0xF, 5);
}

#[test]
fn clears_seeded_token_that_forces_phantom_operand() {
    // WARPSYNC in miniature: a seeded bit forces a phantom imm operand; clearing
    // the token un-forces it, so the loop must not bail on structure.
    let v = json!({
        "base_name": "WSX",
        "opcode": {"start": 0, "len": 8, "value": 90},
        "operands": [
            {"kind": "R", "bits": [[16, 8]]},
            {"kind": "I", "bits": [[24, 8]], "emit": "never",
             "emit_force_when": [{"bit": 9, "bit_equals": 1}]}
        ],
        "modifier_groups": [
            {"bits": [[9, 1]], "values": {"1": "COLLECTIVE"}}
        ],
        "modifier_order": ["COLLECTIVE"]
    });
    let w = repair_ctx(&v);
    let ic0: u128 = 90 | (4u128 << 16) | (1u128 << 9); // seed: bit 9 on
    let mut reasons: Vec<String> = Vec::new();
    let inst = parse_legacy("WSX R4").unwrap();
    let ic = repair(ic0, &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 9) & 1, 0);
}

#[test]
fn untabled_raw_allows_restating_compound_write() {
    // Head group at an untabled raw while a sibling renders `B`: the want bound
    // admits the compound `A.B.C`.
    let v = json!({
        "base_name": "FPX",
        "opcode": {"start": 0, "len": 8, "value": 90},
        "operands": [{"kind": "R", "bits": [[16, 8]]}],
        "modifier_groups": [
            {"bits": [[8, 4]], "values": {"5": "A.B.C"}},
            {"bits": [[12, 1]], "values": {"1": "B"}}
        ],
        "modifier_order": ["A", "B", "C"]
    });
    let w = repair_ctx(&v);
    let ic0: u128 = 90 | (4u128 << 16) | (1u128 << 12);
    let mut reasons: Vec<String> = Vec::new();
    let inst = parse_legacy("FPX.A.B.C R4").unwrap();
    let ic = repair(ic0, &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 8) & 0xF, 5); // compound written
                                    // The sibling B may stay set: the decoder dedups the token.
}

#[test]
fn empty_group_value_prefers_seen() {
    let g = json!({"values": {"130": "", "0": "", "3": "RM"},
                   "value_seen": [130, 3]});
    assert_eq!(empty_group_value(&g), Some(130));
    let g2 = json!({"values": {"130": "", "0": "", "3": "RM"}});
    assert_eq!(empty_group_value(&g2), Some(0));
    let g3 = json!({"values": {"3": "RM"}});
    assert_eq!(empty_group_value(&g3), None);
    let g4 = json!({"values": {"5": "", "2": ""}, "value_seen": ["5", "x"]});
    assert_eq!(empty_group_value(&g4), Some(5));
}

#[test]
fn in_order_is_consuming_subsequence() {
    let m = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert!(in_order(&m(&["A", "C"]), &m(&["A", "B", "C"])));
    assert!(!in_order(&m(&["C", "A"]), &m(&["A", "B", "C"])));
    assert!(!in_order(&m(&["A", "A"]), &m(&["A", "B", "C"])));
    assert!(in_order(&m(&[]), &m(&["A"])));
}

#[test]
fn repair_retries_duplicate_value_strings() {
    // LDG's prefix-split shape: suffix [8,4] has the same string at codes 1/5/9;
    // first-match writes 1 and clobbers P2, so the retry must find 9.
    let v = json!({
        "base_name": "LDX",
        "opcode": {"start": 0, "len": 8, "value": 90},
        "operands": [{"kind": "R", "bits": [[16, 8]]}],
        "modifier_groups": [
            {"id": 1, "compound": true, "faithful": true, "bits": [[8, 4]],
             "values": {"0": "", "1": "S", "4": "", "5": "S",
                        "8": "", "9": "S"}},
            {"id": 2, "faithful": true, "bits": [[10, 2]],
             "values": {"0": "P0", "1": "P1", "2": "P2", "3": "P3"}}
        ],
        "modifier_order": ["P0", "P1", "P2", "P3", "S"]
    });
    let w = repair_ctx(&v);
    let ic0: u128 = 90 | (4u128 << 16);
    let mut reasons: Vec<String> = Vec::new();
    let inst = parse_legacy("LDX.P0.S R4").unwrap();
    let ic = repair(ic0, &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 8) & 0xF, 1);
    let inst = parse_legacy("LDX.P2.S R4").unwrap();
    assert_eq!(
        repair_once(ic0, &v, &inst, &w, &mut reasons, None, &[], &[], false, false, &mut DecodeMemo::new()),
        None
    );
    let ic = repair(ic0, &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 8) & 0xF, 9); // suffix code 9 = S under prefix 2
    assert_eq!((ic >> 10) & 0x3, 2); // P2 intact
}

#[test]
fn multi_write_prefers_pinned_sibling_code() {
    // STG in miniature: `E.X` at codes 3 and 7; the operand's `.S64` set bit 10,
    // so the head write must take 7.
    let v = json!({
        "base_name": "STX",
        "opcode": {"start": 0, "len": 8, "value": 90},
        "operands": [
            {"kind": "R", "bits": [[16, 8]], "modifier_group":
                {"bits": [[10, 1]], "values": {"1": "S64"}}}
        ],
        "modifier_groups": [
            {"bits": [[8, 1], [9, 1], [10, 1]],
             "values": {"0": "", "3": "E.X", "7": "E.X"}}
        ],
        "modifier_order": ["E", "X"]
    });
    let w = repair_ctx(&v);
    let ic0: u128 = 90 | (4u128 << 16) | (1u128 << 10);
    let mut reasons: Vec<String> = Vec::new();
    let inst = parse_legacy("STX.E.X R4.S64").unwrap();
    let ic = repair(ic0, &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 8) & 0x7, 7); // agreeing sibling, dtype intact
    let inst = parse_legacy("STX.E.X R4").unwrap();
    let ic = repair(90 | (4u128 << 16), &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 8) & 0x7, 3);
}

#[test]
fn repair_prefers_min_code_for_redundant_compound() {
    // `GE.AND` at codes 3 and 7: pick the smaller, as the compiler does.
    let v = json!({
        "base_name": "ISETP",
        "opcode": {"start": 0, "len": 8, "value": 12},
        "operands": [{"kind": "R", "bits": [[16, 8]]}],
        "modifier_groups": [
            {"bits": [[8, 4]], "values": {
                "0": "", "3": "GE.AND", "7": "GE.AND", "11": "LT.AND"}}
        ],
        "modifier_order": ["GE", "LT", "AND"]
    });
    let w = repair_ctx(&v);
    let ic0: u128 = 12 | (5u128 << 16);
    let mut reasons: Vec<String> = Vec::new();
    let inst = parse_legacy("ISETP.GE.AND R5").unwrap();
    let ic = repair(ic0, &v, &inst, &w, &mut reasons, None, &[], false, &mut DecodeMemo::new()).unwrap();
    assert_eq!((ic >> 8) & 0xF, 3); // min of {3,7}, both render GE.AND
}

#[test]
fn writers_order_and_flag_pen() {
    // Token 'X' has two group writers; the one clear of flag bit 3 sorts first.
    let v = json!({
        "flags": [{"name": "F", "bit": 3}],
        "modifier_groups": [
            {"start": 2, "len": 3, "values": {"6": "X", "1": "X"}}
        ]
    });
    let w = writers(&v);
    let opts = w.get("X").unwrap();
    match &opts[0] {
        WOpt::Group { val, .. } => assert_eq!(*val, 1),
        _ => panic!("want group first"),
    }
    match &opts[1] {
        WOpt::Group { val, .. } => assert_eq!(*val, 6),
        _ => panic!("want group second"),
    }
}

/// xorshift64*: a deterministic stream for the equivalence tests.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn word(&mut self) -> u128 {
        ((self.next() as u128) << 64) | self.next() as u128
    }
}

#[test]
fn wwrite_splits_into_outside_and_placed() {
    let shapes: Vec<Vec<(u32, u32)>> = vec![
        vec![(72, 19)],
        (72..91).map(|b| (b, 1)).collect(),
        vec![(63, 1), (72, 19)],
        vec![(10, 4), (12, 4)],
        vec![(120, 16), (3, 0), (130, 2)],
        vec![(0, 128)],
    ];
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    for w in &shapes {
        for _ in 0..2000 {
            let (ic, k) = (r.word(), r.word() >> (r.next() % 128));
            assert_eq!(wwrite(ic, w, k), wwrite(ic, w, 0) | wwrite(0, w, k), "{w:?}");
        }
    }
}

#[test]
fn group_read_matches_active_group_token() {
    let table = |width: u32| -> Value {
        let m: serde_json::Map<String, Value> =
            (0..(1u128 << width)).map(|c| (c.to_string(), json!(format!("T{c}")))).collect();
        Value::Object(m)
    };
    let groups = vec![
        json!({"bits": [[72, 1], [80, 2], [73, 3]], "values": table(6)}),
        json!({"bits": [[10, 4], [12, 4]], "values": table(8)}),
        json!({"bits": [[126, 4], [3, 2]], "values": table(6)}),
        json!({"bits": [[5, 0], "junk", [9, 3]], "values": table(3)}),
        json!({"bits": [[200, 3], [1, 2]], "values": table(5)}),
        json!({"start": 40, "len": 7, "values": table(7)}),
        json!({"start": 125, "len": 5, "values": table(5)}),
    ];
    let mut r = Rng(7);
    for g in &groups {
        let read = GroupRead::of(g);
        for _ in 0..3000 {
            let ic = r.word();
            let (_, val, _) = active_group_token(g, ic).expect("fully tabled");
            assert_eq!(read.read(ic), val, "{g}");
        }
    }
}

#[test]
fn canonical_code_is_exactly_the_to_string_preimage() {
    for k in [
        "0", "5", "123", "340282366920938463463374607431768211455", "00", "05", "+5", "-1",
        "", "1a", " 1", "340282366920938463463374607431768211456",
    ] {
        let by_parse = k.parse::<u128>().ok().filter(|c| c.to_string() == k);
        assert_eq!(canonical_code(k), by_parse, "{k:?}");
    }
}

#[test]
fn absent_code_in_matches_the_linear_walk() {
    // The walk `repair_once` keeps for groups without a bitmap.
    let walk = |vmap: &serde_json::Map<String, Value>, limit: u128, cur: u128, cont: u128, hard: u128| {
        let mut found: Option<u128> = None;
        let mut c: u128 = 0;
        while c < limit {
            if !vmap.contains_key(&c.to_string()) {
                if (c ^ cur) & cont == 0 {
                    return Some(c);
                }
                if found.is_none() && (c ^ cur) & hard == 0 {
                    found = Some(c);
                }
            }
            c += 1;
        }
        found
    };
    let mut r = Rng(11);
    for width in [1u32, 3, 6, 7, 10] {
        let limit = 1u128 << width;
        for density in [0u64, 50, 90, 99, 100] {
            let mut m = serde_json::Map::new();
            for c in 0..limit {
                if r.next() % 100 < density {
                    m.insert(c.to_string(), json!("X"));
                }
            }
            // Keys no lookup by `code.to_string()` can hit.
            m.insert("05".into(), json!("X"));
            m.insert("+3".into(), json!("X"));
            m.insert((limit + 1).to_string(), json!("X"));
            let g = json!({"start": 0, "len": width, "values": Value::Object(m.clone())});
            let v = json!({"modifier_groups": [g.clone()]});
            let mut ctx = repair_ctx(&v);
            // Force the bitmap for small tables too.
            ctx.present.insert(
                &v["modifier_groups"][0] as *const Value as usize,
                (width, std::sync::OnceLock::new()),
            );
            let p = ctx.present_codes(&v["modifier_groups"][0], width).unwrap();
            assert_eq!(p.full, (0..limit).all(|c| m.contains_key(&c.to_string())));
            for _ in 0..300 {
                let mask = limit - 1;
                let (cur, cont, hard) = (r.word() & mask, r.word() & mask, r.word() & mask);
                assert_eq!(
                    absent_code_in(&p.bits, limit, cur, cont, hard),
                    walk(&m, limit, cur, cont, hard),
                    "width {width} density {density}"
                );
            }
        }
    }
}

#[test]
fn cached_key_sort_orders_multi_like_sort_by_key() {
    // `repair_ctx` sorts `multi` with `sort_by_cached_key`; the order
    // must be `sort_by_key`'s, ties (same length, penalty and code in
    // different groups) included.
    let fb: Vec<u64> = vec![3, 9, 40];
    let mut r = Rng(5);
    let wins_pool: Vec<Vec<(u32, u32)>> = vec![vec![(0, 6)], vec![(8, 4)], vec![(36, 8)]];
    let mut items: Vec<(Vec<(u32, u32)>, u128, Vec<String>, usize)> = Vec::new();
    for i in 0..4000 {
        let gw = wins_pool[(r.next() % 3) as usize].clone();
        let parts = (0..=(r.next() % 3)).map(|j| format!("P{j}")).collect();
        items.push((gw, (r.next() % 20) as u128, parts, i));
    }
    let key = |x: &(Vec<(u32, u32)>, u128, Vec<String>, usize)| {
        (-(x.2.len() as i64), pen_over_flag_bits(&x.0, x.1, &fb), x.1)
    };
    let mut a = items.clone();
    a.sort_by_key(key);
    let mut b = items;
    b.sort_by_cached_key(key);
    assert_eq!(a, b);
}
