use super::*;

// emit_when-gated selector groups (the factored F2FP .B3/.H1 shape from
// learn_selector_factor.py): the writer must honour the gates round-trip.
// Byte assertions are on the shipped word.

#[test]
fn numeric_value_table_retains_its_operand_selector() {
    let schema = json!({"variants": {"V": {
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 7},
        "operands": [{"kind": "R", "bits": [[16, 8]]},
            {"kind": "FI", "bits": [[72, 1]], "immediate_float_bits": "0",
             "value_table": {"0": "0", "1": "0.H1"}}]
    }}});
    let asm = Assembler::new(&schema);
    for (text, code) in [("T R2, 0", 0), ("T R2, 0.H1", 1)] {
        let result = asm.assemble(text, None, None).unwrap();
        assert_eq!((result.ic >> 72) & 1, code);
        assert_eq!(result.sass.trim_end_matches(';'), text);
    }
    assert!(asm.assemble("T R2, 1.H1", None, None).is_err());
    assert!(asm.assemble("T R2, 0.B1", None, None).is_err());
}

#[test]
fn numeric_value_table_and_separate_selector_both_encode() {
    let schema = json!({"variants": {"V": {
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 7},
        "operands": [{"kind": "R", "bits": [[16, 8]]},
            {"kind": "FI", "bits": [[32, 2]], "immediate_float_bits": "0",
             "value_table": {"0": "0", "1": "1.5", "2": "0.25"},
             "modifier_group": {"bits": [[72, 1]], "faithful": true,
                                "values": {"0": "H0", "1": "H1"}}}]
    }}});
    let asm = Assembler::new(&schema);
    for (number, code) in [("0", 0), ("1.5", 1), ("0.25", 2)] {
        for selector in 0..2 {
            let text = format!("T R2, {number}.H{selector}");
            let result = asm.assemble(&text, None, None)
                .unwrap_or_else(|e| panic!("{text}: {:?}", e.reasons));
            assert_eq!((result.ic >> 32) & 3, code);
            assert_eq!((result.ic >> 72) & 1, selector);
            assert!(eq::inst_eq(&parse_legacy(&result.sass).unwrap(),
                               &parse_legacy(&text).unwrap(), true));
        }
    }
    assert!(asm.assemble("T R2, 2.H1", None, None).is_err());
    assert!(asm.assemble("T R2, 1.5.B1", None, None).is_err());
}

#[test]
fn joint_head_write_resolves_operand_selector_attachment() {
    // Two head codes spell HD but put the same tokens on opposite operands.
    let schema = json!({"variants": {"7.T": {
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 7},
        "modifier_groups": [{"bits": [[74, 3]], "faithful": true,
                              "compound": true, "values": {"2": "HD", "5": "HD"}}],
        "operands": [
            {"kind": "R", "bits": [[16, 8]], "index": 0},
            {"kind": "R", "bits": [[24, 8]], "index": 1,
             "modifier_group": {"bits": [[74, 1]], "faithful": true,
                                "values": {"0": "X", "1": "Y"}}},
            {"kind": "R", "bits": [[32, 8]], "index": 2,
             "modifier_group": {"bits": [[75, 1]], "faithful": true,
                                "values": {"0": "X", "1": "Y"}}}
        ]}}});
    let asm = Assembler::new(&schema);
    for (a, b) in [(1, 2), (0, 0)] {
        let text = format!("T.HD R0, R{}.Y, R{}.X", a, b);
        let got = asm.assemble(&text, None, None)
            .unwrap_or_else(|e| panic!("{}: {:?}", text, e.reasons));
        assert_eq!((got.ic >> 74) & 7, 5);
        let rendered = decode_with_variant(&schema["variants"]["7.T"], got.ic, None);
        assert!(eq::inst_eq(&parse_legacy(&rendered).unwrap(), &parse_legacy(&text).unwrap(), true));
    }
    assert!(asm.assemble("T.HD R0, R1.X, R2.X", None, None).is_err());
    assert!(asm.assemble("T.HD R0, R1.Y, R2.Y", None, None).is_err());
}

#[test]
fn gated_selectors_on_float_immediates_participate_in_repair() {
    let mut schema = gated_selector_schema();
    let op = &mut schema["variants"]["7.G_sel"]["operands"][1];
    op["kind"] = json!("FI");
    op["bits"] = json!([[32, 32]]);
    op["immediate_float_bits"] = json!("0");
    let asm = Assembler::new(&schema);
    let mut checked = 0;
    for literal in ["0", "1", "1.5", "1.e5", "0f3f800000", "4.5736980577097704378e-41"] {
        for (format, suffixes) in [("E2M1", vec!["", ".B1", ".B2", ".B3"]),
                                  ("E2M3", vec!["", ".H1"])] {
            for suffix in suffixes {
                let text = format!("G.{} R7, {}{}", format, literal, suffix);
                let got = asm.assemble(&text, None, None)
                    .unwrap_or_else(|e| panic!("{}: {:?}", text, e.reasons));
                let rendered = decode_with_variant(&schema["variants"]["7.G_sel"], got.ic, None);
                assert!(eq::inst_eq(&parse_legacy(&rendered).unwrap(),
                                   &parse_legacy(&text).unwrap(), true), "{} -> {}", text, rendered);
                checked += 1;
            }
        }
    }
    assert!(checked >= 36, "checked {checked} of the 36 cases");
    assert!(asm.assemble("G.E2M3 R7, 0.B3", None, None).is_err());
    assert!(asm.assemble("G.E2M1 R7, 0.H1", None, None).is_err());
}

#[test]
fn textual_reuse_restores_the_declared_gate_after_control_packing() {
    for gate in [None, Some(109u32), Some(110u32)] {
        let mut schema = gated_selector_schema();
        let v = &mut schema["variants"]["7.G_sel"];
        v["operands"][1]["reuse_bit"] = json!(123);
        if let Some(bit) = gate {
            v["reuse_gate_bit"] = json!(bit);
        }
        let asm = Assembler::new(&schema);
        let ctl = Control { yield_: 0, wr_barrier: 0, ..Control::default() };
        for suffix in ["", ".B1", ".B2", ".B3"] {
            let text = format!("G.E2M1 R7, R2{}.reuse", suffix);
            if gate == Some(110) {
                // A gate inside the barrier field the request clears is refused.
                let e = asm.assemble(&text, Some(ctl), None).expect_err("gate 110 would move SB0");
                assert!(e.reasons.iter().any(|r| r.contains("reuse gate")), "{:?}", e.reasons);
                let ctl1 = Control { wr_barrier: 1, ..ctl };
                let got = asm.assemble(&text, Some(ctl1), None)
                    .unwrap_or_else(|e| panic!("{} gate 110 SB1: {:?}", text, e.reasons));
                assert_eq!((got.ic >> 110) & 0x7, 1);
                assert_eq!((got.ic >> 123) & 1, 1);
                continue;
            }
            let got = asm.assemble(&text, Some(ctl), None)
                .unwrap_or_else(|e| panic!("{} gate {:?}: {:?}", text, gate, e.reasons));
            assert_eq!((got.ic >> 123) & 1, 1);
            if let Some(bit) = gate {
                assert_eq!((got.ic >> bit) & 1, 1);
            }
            assert_eq!((got.ic >> 109) & 1, u128::from(gate == Some(109)));
            let rendered = decode_with_variant(&schema["variants"]["7.G_sel"], got.ic, None);
            assert!(eq::inst_eq(&parse_legacy(&rendered).unwrap(),
                               &parse_legacy(&text).unwrap(), true), "{} -> {}", text, rendered);
        }
    }
}

/// Two variants rendering one text, differing only in identity bit 120 (wait
/// mask bit 4), as sm_75/sm_80 `2576.IADD3_R_R_c[I][I]_R`.
fn control_identity_schema(both: bool) -> Value {
    let v = |val: u64| json!({
        "base_name": "T", "ins_key": "T_R_R_R",
        "opcode": {"start": 0, "len": 12, "value": 1},
        "opcode_parts": [{"start": 0, "len": 12, "value": 1},
                         {"start": 120, "len": 1, "role": "opcode_excl_120_1", "value": val}],
        "operands": [{"kind": "R", "bits": [[16, 8]]}, {"kind": "R", "bits": [[24, 8]]},
                     {"kind": "R", "bits": [[32, 8]]}]
    });
    let mut vs = serde_json::Map::new();
    vs.insert("1.T_x".into(), v(0));
    if both {
        vs.insert("1.T_y".into(), v(1));
    }
    json!({"arch": "sm_test", "instr_width_bits": 128, "variants": Value::Object(vs)})
}

#[test]
fn a_requested_control_bit_is_never_rewritten_by_a_variants_identity_bit() {
    let sb4 = Control { wait_mask: 0x10, ..Control::default() };
    let none = Control::default();
    // One variant: identity bit 120 = 0 cannot carry a wait on SB4.
    let schema = control_identity_schema(false);
    let asm = Assembler::new(&schema);
    let e = asm.assemble("T R1, R2, R3", Some(sb4), None).expect_err("must refuse, not drop the wait");
    assert!(e.reasons.iter().any(|r| r.contains("own opcode") && r.contains(&format!("{:#x}", 1u128 << 120))),
            "{:?}", e.reasons);
    let got = asm.assemble("T R1, R2, R3", Some(none), None).unwrap_or_else(|e| panic!("{:?}", e.reasons));
    assert_eq!(got.ic >> 105, control_word(&none) >> 105);
    // no control asked: the identity bit stays, as before
    let got = asm.assemble("T R1, R2, R3", None, None).unwrap_or_else(|e| panic!("{:?}", e.reasons));
    assert_eq!((got.ic >> 120) & 1, 0);
    // Two variants: the sibling with bit 120 = 1 builds the word.
    let schema2 = control_identity_schema(true);
    let asm = Assembler::new(&schema2);
    for (ctl, vk) in [(sb4, "1.T_y"), (none, "1.T_x")] {
        let got = asm.assemble("T R1, R2, R3", Some(ctl), None).unwrap_or_else(|e| panic!("{:?}", e.reasons));
        assert_eq!(got.ic >> 105, control_word(&ctl) >> 105, "{}", vk);
        assert_eq!(got.vk, vk);
    }
}

#[test]
fn a_reuse_gate_in_a_scheduling_field_never_rewrites_the_request() {
    let mut schema = control_identity_schema(false);
    let v = &mut schema["variants"]["1.T_x"];
    v["operands"][1]["reuse_bit"] = json!(123);
    v["reuse_gate_bit"] = json!(110);
    let asm = Assembler::new(&schema);
    // SB0 would become SB1 through the gate at bit 110.
    let sb0 = Control { wr_barrier: 0, ..Control::default() };
    let e = asm.assemble("T R1, R2.reuse, R3", Some(sb0), None).expect_err("must not move the barrier");
    assert!(e.reasons.iter().any(|r| r.contains("reuse gate")), "{:?}", e.reasons);
    // a request that already has the bit set builds, and so does no request
    let got = asm.assemble("T R1, R2.reuse, R3", Some(Control::default()), None)
        .unwrap_or_else(|e| panic!("{:?}", e.reasons));
    assert_eq!(got.ic >> 105 & 0x1FFFF, control_word(&Control::default()) >> 105);
    assert_eq!((got.ic >> 123) & 1, 1);
    asm.assemble("T R1, R2.reuse, R3", None, None).unwrap_or_else(|e| panic!("{:?}", e.reasons));
}

#[test]
fn a_reuse_nibble_wider_than_four_bits_is_refused_never_masked() {
    let schema = control_identity_schema(false);
    let asm = Assembler::new(&schema);
    let e = asm.assemble("T R1, R2, R3", None, Some(16)).expect_err("16 must not become 0");
    assert!(e.reasons.iter().any(|r| r.contains("reuse nibble 16")), "{:?}", e.reasons);
    let got = asm.assemble("T R1, R2, R3", None, Some(0xF)).unwrap_or_else(|e| panic!("{:?}", e.reasons));
    assert_eq!((got.ic >> 122) & 0xF, 0xF);
}

#[test]
fn control_identity_clash_judges_only_what_was_asked() {
    let keep = (1u128 << 120) | (1u128 << 123);
    let ic = 0u128;
    let sb4 = Control { wait_mask: 0x10, ..Control::default() };
    assert_eq!(control_identity_clash(None, None, keep, ic), 0);
    assert_eq!(control_identity_clash(Some(Control::default()), None, keep, ic), 0);
    assert_eq!(control_identity_clash(Some(sb4), None, keep, ic), 1u128 << 120);
    // the reuse nibble is judged only when forced
    assert_eq!(control_identity_clash(Some(Control::default()), Some(0x2), keep, ic), 1u128 << 123);
    assert_eq!(control_identity_clash(None, Some(0x1), keep, ic), 0);
    // a bit outside `keep` never clashes
    assert_eq!(control_identity_clash(Some(sb4), None, 1u128 << 121, ic), 0);
}

#[test]
fn head_alias_can_select_operand_presence_with_equal_head_tokens() {
    let mut schema = json!({"variants": {"1.T": {
        "base_name": "T", "ins_key": "T_R_R_R",
        "opcode": {"start": 0, "len": 12, "value": 1},
        "modifier_groups": [{"bits": [[75, 1]], "faithful": true,
                             "values": {"0": "H", "1": "H"}}],
        "operands": [
            {"kind": "R", "bits": [[16, 8]]},
            {"kind": "R", "bits": [[24, 8]],
             "emit_when": [{"bit": 75, "bit_equals": 1}]},
            {"kind": "R", "bits": [[32, 8]]}
        ]
    }}});
    let asm = Assembler::new(&schema);
    let result = asm.assemble("T.H R1, R2, R3", None, None)
        .unwrap_or_else(|e| panic!("{:?}", e.reasons));
    assert_ne!(result.ic & (1u128 << 75), 0);
    assert_eq!(decode_with_variant(&schema["variants"]["1.T"], result.ic, None),
               "T.H R1, R2, R3;");
    schema["variants"]["1.T"]["opcode_parts"] = json!([
        {"start": 0, "len": 12, "value": 1},
        {"start": 77, "len": 1, "value": 1}
    ]);
    schema["variants"]["1.T"]["operands"][1]["emit_when"] = json!([
        {"field": [[75, 1], [77, 1]], "value_in": [0, 3]}
    ]);
    let asm = Assembler::new(&schema);
    let result = asm.assemble("T.H R1, R2, R3", None, None)
        .unwrap_or_else(|e| panic!("{:?}", e.reasons));
    assert_ne!(result.ic & (1u128 << 77), 0);
    assert_ne!(result.ic & (1u128 << 75), 0);
}

/// The factored shape: head format [73,2] (E2M1/E2M3/E3M2); op1 has a fused
/// byte selector on {72,88} gated on E2M1 and a half selector on {88} gated on
/// E2M3/E3M2 with bit 72 silent.
fn gated_selector_schema() -> Value {
    json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "7.G_sel": {
                "base_name": "G",
                "ins_key": "G_R_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 7},
                "opcode_parts": [{"start": 0, "len": 12, "value": 7}],
                "modifier_groups": [
                    {"role": "src_format", "bits": [[73, 2]], "faithful": true,
                     "values": {"0": "", "1": "E2M1", "2": "E2M3", "3": "E3M2"}}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[64, 8]],
                     "extra_modifier_groups": [
                        {"role": "sel_bytes", "bits": [[72, 1], [88, 1]],
                         "faithful": true,
                         "values": {"0": "", "1": "B1", "2": "B2", "3": "B3"},
                         "emit_when": [{"field": [[73, 2]], "value_in": [1]}]},
                        {"role": "sel_half", "bits": [[88, 1]],
                         "faithful": true,
                         "values": {"0": "", "1": "H1"},
                         "emit_when": [{"field": [[73, 2]], "value_in": [2, 3]}],
                         "silent_bits": [[72, 1]]}
                     ]}
                ]
            }
        },
        "ins_key_index": {"G_R_R": ["7.G_sel"]}
    })
}

/// Bits below the control span (105+): the payload the schema owns.
const PAYLOAD: u128 = (1u128 << 105) - 1;

#[test]
fn gated_selector_decode_is_fused_and_format_conditional() {
    // The decoder renders fused .B3 under E2M1 (never .B2.B1) and .H1 under E2M3.
    let schema = gated_selector_schema();
    let v = &schema["variants"]["7.G_sel"];
    let base: u128 = 7 | (7u128 << 16) | (2u128 << 64);
    let fmt = |f: u128| f << 73;
    let b72 = 1u128 << 72;
    let b88 = 1u128 << 88;

    let d = |ic: u128| decode_with_variant(v, ic, None);
    // E2M1: fused byte alphabet on the joint {72,88} value.
    assert!(!d(base | fmt(1)).contains("R2."), "{}", d(base | fmt(1)));
    assert!(d(base | fmt(1) | b72).contains("R2.B1"), "{}", d(base | fmt(1) | b72));
    assert!(d(base | fmt(1) | b88).contains("R2.B2"), "{}", d(base | fmt(1) | b88));
    let fused = d(base | fmt(1) | b72 | b88);
    assert!(fused.contains("R2.B3"), "{}", fused);
    assert!(!fused.contains("B2.B1") && !fused.contains("B1.B2"), "{}", fused);
    // E2M3/E3M2: half alphabet on {88}; bit 72 silent-but-legal.
    for f in [2u128, 3] {
        assert!(d(base | fmt(f) | b88).contains("R2.H1"));
        let silent = d(base | fmt(f) | b72 | b88);
        assert!(silent.contains("R2.H1") && !silent.contains('B'), "{}", silent);
        let lone72 = d(base | fmt(f) | b72);
        assert!(!lone72.contains(".H1") && !lone72.contains('B'), "{}", lone72);
    }
}

#[test]
fn gated_selector_assembles_gold_texts_to_exact_bytes() {
    // The decoder's render of a gold word assembles back to exactly that word.
    let schema = gated_selector_schema();
    let v = &schema["variants"]["7.G_sel"];
    let asm = Assembler::new(&schema);
    let base: u128 = 7 | (7u128 << 16) | (2u128 << 64);
    let b72 = 1u128 << 72;
    let b88 = 1u128 << 88;
    let golds: Vec<u128> = vec![
        base | (1u128 << 73),                    // E2M1, implicit .B0
        base | (1u128 << 73) | b72,              // .B1
        base | (1u128 << 73) | b88,              // .B2
        base | (1u128 << 73) | b72 | b88,        // .B3  (the defect cell)
        base | (2u128 << 73) | b88,              // E2M3 .H1
        base | (3u128 << 73) | b88,              // E3M2 .H1
    ];
    for gold in golds {
        let text = decode_with_variant(v, gold, None);
        let got = asm
            .assemble(&text, None, None)
            .unwrap_or_else(|e| panic!("'{}' must assemble: {:?}", text, e.reasons));
        assert_eq!(
            got.ic & PAYLOAD,
            gold,
            "'{}' assembled to {:032x}, want {:032x}",
            text,
            got.ic & PAYLOAD,
            gold
        );
        // Independent read-back of the shipped bytes.
        assert_eq!(decode_with_variant(v, got.ic & PAYLOAD, None), text);
    }
}

#[test]
fn gated_selector_text_lossy_word_assembles_to_silent_bit_clear_twin() {
    // E2M3 renders bit 72 set and clear alike; assembling the text gives the
    // canonical bit-clear twin. `silent_bits` marks the pair as a text alias.
    let schema = gated_selector_schema();
    let v = &schema["variants"]["7.G_sel"];
    let asm = Assembler::new(&schema);
    let base: u128 = 7 | (7u128 << 16) | (2u128 << 64);
    let set_twin = base | (2u128 << 73) | (1u128 << 72) | (1u128 << 88);
    let clear_twin = set_twin & !(1u128 << 72);
    let text = decode_with_variant(v, set_twin, None);
    assert_eq!(text, decode_with_variant(v, clear_twin, None));
    let got = asm.assemble(&text, None, None).expect("half text assembles");
    assert_eq!(got.ic & PAYLOAD, clear_twin);
}

#[test]
fn gated_selector_refuses_cross_alphabet_texts() {
    // A byte token under a half format cannot render: fail closed.
    let schema = gated_selector_schema();
    let asm = Assembler::new(&schema);
    for text in ["G.E2M3 R7, R2.B3;", "G.E3M2 R7, R2.B2;", "G.E2M1 R7, R2.H1;"] {
        assert!(
            asm.assemble(text, None, None).is_err(),
            "'{}' must be refused",
            text
        );
    }
}

#[test]
fn gated_selector_stacked_compound_value_assembles() {
    // SM103a gold stacks `.H1.B1` on some formats: one compound value of the gated
    // group, placed through the gate like a single token.
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "8.G2_sel": {
                "base_name": "G2",
                "ins_key": "G2_R_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 8},
                "opcode_parts": [{"start": 0, "len": 12, "value": 8}],
                "modifier_groups": [
                    {"role": "src_format", "bits": [[73, 2]], "faithful": true,
                     "values": {"0": "", "2": "E2M3", "3": "E3M2"}}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[64, 8]],
                     "extra_modifier_groups": [
                        {"role": "sel_stacked", "bits": [[72, 1], [88, 1]],
                         "faithful": true,
                         "values": {"0": "", "1": "B1", "2": "H1", "3": "H1.B1"},
                         "emit_when": [{"field": [[73, 2]], "value_in": [3]}]}
                     ]}
                ]
            }
        },
        "ins_key_index": {"G2_R_R": ["8.G2_sel"]}
    });
    let v = &schema["variants"]["8.G2_sel"];
    let asm = Assembler::new(&schema);
    let gold: u128 = 8 | (7u128 << 16) | (2u128 << 64) | (3u128 << 73)
        | (1u128 << 72) | (1u128 << 88);
    let text = decode_with_variant(v, gold, None);
    assert!(text.contains("R2.H1.B1"), "{}", text);
    let got = asm
        .assemble(&text, None, None)
        .unwrap_or_else(|e| panic!("'{}' must assemble: {:?}", text, e.reasons));
    assert_eq!(got.ic & PAYLOAD, gold);
}

#[test]
fn gated_selector_context_snap_reaches_the_alias_the_gate_needs() {
    // Head alias: one head string at several context codes, the selector gate
    // holding under only some. The writer snaps the context into `value_in` and
    // re-points the head to the matching alias (snap_gate_context / repoint_heads).
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "11.G4_sel": {
                "base_name": "G4",
                "ins_key": "G4_R_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 11}],
                "modifier_groups": [
                    // "HD" at codes 0 and 3: moving bit 73 alone lands on "XX", so b80 must move too.
                    {"role": "head_alias", "bits": [[73, 1], [80, 1]],
                     "faithful": true,
                     "values": {"0": "HD", "1": "XX", "2": "YY", "3": "HD"}}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[64, 8]],
                     "extra_modifier_groups": [
                        {"role": "sel", "bits": [[88, 1]], "faithful": true,
                         "values": {"0": "", "1": "H1"},
                         "emit_when": [{"field": [[73, 1]], "value_in": [1]}]}
                     ]}
                ]
            }
        },
        "ins_key_index": {"G4_R_R": ["11.G4_sel"]}
    });
    let v = &schema["variants"]["11.G4_sel"];
    let asm = Assembler::new(&schema);
    let gold: u128 = 11 | (7u128 << 16) | (2u128 << 64)
        | (1u128 << 73) | (1u128 << 80) | (1u128 << 88);
    let text = decode_with_variant(v, gold, None);
    assert!(text.contains("HD") && text.contains("R2.H1"), "{}", text);
    let got = asm
        .assemble(&text, None, None)
        .unwrap_or_else(|e| panic!("'{}' must assemble: {:?}", text, e.reasons));
    assert_eq!(got.ic & PAYLOAD, gold);
    assert_eq!(decode_with_variant(v, got.ic & PAYLOAD, None), text);
    // Without the selector token the plain alias (code 0) stays canonical.
    let bare: u128 = 11 | (7u128 << 16) | (2u128 << 64);
    let btext = decode_with_variant(v, bare, None);
    let bgot = asm.assemble(&btext, None, None).expect("bare text assembles");
    assert_eq!(bgot.ic & PAYLOAD, bare);
}

#[test]
fn gated_selector_25_alternatives_only_the_last_satisfiable() {
    // The gated-writer pick scans all of a token's options: 25 alternatives with
    // only the last gate holding must still land byte-exact.
    let mut groups = vec![];
    for k in 0..25u64 {
        groups.push(json!({
            "role": format!("x_{k}"),
            "bits": [[75 + k, 1]],
            "faithful": true,
            "values": {"0": "", "1": "X"},
            "emit_when": [{"field": [[64, 5]], "value_in": [k]}]
        }));
    }
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "21.G6_sel": {
                "base_name": "G6",
                "ins_key": "G6_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 21},
                "opcode_parts": [{"start": 0, "len": 12, "value": 21}],
                "reserved_bits": [{"start": 64, "len": 5, "value": 24}],
                "modifier_groups": groups,
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]}
                ]
            }
        },
        "ins_key_index": {"G6_R": ["21.G6_sel"]}
    });
    let v = &schema["variants"]["21.G6_sel"];
    let asm = Assembler::new(&schema);
    let gold: u128 = 21 | (7u128 << 16) | (24u128 << 64) | (1u128 << (75 + 24));
    let text = decode_with_variant(v, gold, None);
    assert!(text.contains(".X"), "{}", text);
    let got = asm
        .assemble(&text, None, None)
        .unwrap_or_else(|e| panic!("'{}' must assemble: {:?}", text, e.reasons));
    assert_eq!(got.ic & PAYLOAD, gold, "only option #25 renders");
}

#[test]
fn gated_selector_context_flip_revisits_a_passed_option() {
    // The attempt cursor is monotone, so a later head write that flips the gate can
    // make a passed option the only writer. "G5.X.Y R7": X first lands at bit 81,
    // Y clears bit 73, and repair must move X to bit 80 with no junk left.
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "13.G5_sel": {
                "base_name": "G5",
                "ins_key": "G5_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 13},
                "opcode_parts": [{"start": 0, "len": 12, "value": 13}],
                "reserved_bits": [{"start": 73, "len": 1, "value": 1}],
                "modifier_groups": [
                    {"role": "x_at_80", "bits": [[80, 1]], "faithful": true,
                     "values": {"0": "", "1": "X"},
                     "emit_when": [{"field": [[73, 1]], "value_in": [0]}]},
                    {"role": "x_at_81", "bits": [[81, 1]], "faithful": true,
                     "values": {"0": "", "1": "X"},
                     "emit_when": [{"field": [[73, 1]], "value_in": [1]}]},
                    {"role": "ymode", "bits": [[73, 1]], "faithful": true,
                     "values": {"0": "Y", "1": ""}}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]}
                ]
            }
        },
        "ins_key_index": {"G5_R": ["13.G5_sel"]}
    });
    let v = &schema["variants"]["13.G5_sel"];
    let asm = Assembler::new(&schema);
    let gold: u128 = 13 | (7u128 << 16) | (1u128 << 80); // 73=0: Y + X@80
    let text = decode_with_variant(v, gold, None);
    assert!(text.contains("X") && text.contains('Y'), "{}", text);
    let got = asm
        .assemble(&text, None, None)
        .unwrap_or_else(|e| panic!("'{}' must assemble: {:?}", text, e.reasons));
    assert_eq!(
        got.ic & PAYLOAD,
        gold,
        "context flip must revisit the passed gate and clear the dead \
         write: got {:032x}",
        got.ic & PAYLOAD
    );
    assert_eq!(decode_with_variant(v, got.ic & PAYLOAD, None), text);
}

#[test]
fn gated_selector_same_token_lands_in_the_gate_that_holds() {
    // The same token behind two gates with different windows: land in the enabled
    // group and leave no junk in the sibling's window.
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "9.G3_sel": {
                "base_name": "G3",
                "ins_key": "G3_R_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 9},
                "opcode_parts": [{"start": 0, "len": 12, "value": 9}],
                "modifier_groups": [
                    {"role": "src_format", "bits": [[73, 2]], "faithful": true,
                     "values": {"0": "", "2": "E2M3", "3": "E3M2"}}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[64, 8]],
                     "extra_modifier_groups": [
                        {"role": "half_at_88", "bits": [[88, 1]],
                         "faithful": true,
                         "values": {"0": "", "1": "H1"},
                         "emit_when": [{"field": [[73, 2]], "value_in": [2]}]},
                        {"role": "half_at_72", "bits": [[72, 1]],
                         "faithful": true,
                         "values": {"0": "", "1": "H1"},
                         "emit_when": [{"field": [[73, 2]], "value_in": [3]}]}
                     ]}
                ]
            }
        },
        "ins_key_index": {"G3_R_R": ["9.G3_sel"]}
    });
    let v = &schema["variants"]["9.G3_sel"];
    let asm = Assembler::new(&schema);
    // E3M2: H1 lives on bit 72; bit 88 must stay clear.
    let gold: u128 = 9 | (7u128 << 16) | (2u128 << 64) | (3u128 << 73) | (1u128 << 72);
    let text = decode_with_variant(v, gold, None);
    assert!(text.contains("R2.H1"), "{}", text);
    let got = asm
        .assemble(&text, None, None)
        .unwrap_or_else(|e| panic!("'{}' must assemble: {:?}", text, e.reasons));
    assert_eq!(
        got.ic & PAYLOAD,
        gold,
        "junk write in the gate-failed sibling window: got {:032x}",
        got.ic & PAYLOAD
    );
    // E2M3: mirror — H1 on bit 88, bit 72 clear.
    let gold2: u128 = 9 | (7u128 << 16) | (2u128 << 64) | (2u128 << 73) | (1u128 << 88);
    let text2 = decode_with_variant(v, gold2, None);
    let got2 = asm
        .assemble(&text2, None, None)
        .unwrap_or_else(|e| panic!("'{}' must assemble: {:?}", text2, e.reasons));
    assert_eq!(got2.ic & PAYLOAD, gold2);
}

/// Desc-mode bracket operand with sm_80 `direct_bank_as_ur` (`bit_equals: 0`:
/// desc writes bit 76 = 1) plus caller-chosen groups. Our decoder never reads
/// bit 76 in desc mode, so it is a hard pin: preserve it or refuse.
fn desc_pin_schema(opcode: u64, name: &str, groups: Value) -> Value {
    let vk = format!("{}.{}_desc", opcode, name);
    let ins_key = format!("{}_R_desc[UR][R]", name);
    json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            vk.clone(): {
                "base_name": name,
                "ins_key": ins_key.clone(),
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": opcode},
                "opcode_parts": [{"start": 0, "len": 12, "value": opcode}],
                "modifier_groups": groups,
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "desc[UR][R]", "bits": [],
                     "desc_mode_bit": {"bit": 101, "desc_value": 1},
                     "direct_bank_as_ur": [{"bit": 76, "bit_equals": 0}],
                     "sub_operands": [
                         {"kind": "R", "role": "r_addr", "bits": [[24, 8]]},
                         {"kind": "UR", "role": "ur_bank", "bits": [[64, 8]]}
                     ]}
                ]
            }
        },
        "ins_key_index": {ins_key: [vk]}
    })
}

/// Identity arm: a one-bit group exactly on the law bit, whose only `.X` code
/// clears it, must refuse.
#[test]
fn descriptor_law_bit_pins_against_a_group_on_its_exact_window() {
    let schema = desc_pin_schema(
        5,
        "GA",
        json!([{"role": "x_on_law_bit", "bits": [[76, 1]], "faithful": true,
                "values": {"0": "X", "1": ""}}]),
    );
    let asm = Assembler::new(&schema);
    let got = asm.assemble("GA.X R7, desc[UR4][R3];", None, None);
    if let Ok(b) = &got {
        panic!(
            "byte-unsound emission accepted: ic={:032x} (desc_mode={}, bit76={})",
            b.ic & PAYLOAD,
            (b.ic >> 101) & 1,
            (b.ic >> 76) & 1
        );
    }
}

/// Fallback arm: a wider group whose only `.X` code disagrees must refuse.
#[test]
fn group_writer_refuses_instead_of_falling_back_over_a_descriptor_pin() {
    let schema = desc_pin_schema(
        6,
        "GF",
        json!([{"role": "x_wide", "bits": [[76, 1], [80, 1]], "faithful": true,
                "values": {"1": "", "2": "X"}}]),
    );
    let asm = Assembler::new(&schema);
    let got = asm.assemble("GF.X R7, desc[UR4][R3];", None, None);
    if let Ok(b) = &got {
        panic!(
            "byte-unsound fallback accepted: ic={:032x} (desc_mode={}, bit76={})",
            b.ic & PAYLOAD,
            (b.ic >> 101) & 1,
            (b.ic >> 76) & 1
        );
    }
}

/// Positive control: a pin-preserving `.X` code is picked over the smaller one.
#[test]
fn group_writer_picks_the_descriptor_preserving_code_when_one_exists() {
    let schema = desc_pin_schema(
        7,
        "GC",
        json!([{"role": "x_wide", "bits": [[76, 1], [80, 1]], "faithful": true,
                "values": {"1": "", "2": "X", "3": "X"}}]),
    );
    let v = &schema["variants"]["7.GC_desc"];
    let asm = Assembler::new(&schema);
    let gold: u128 = 7 | (7u128 << 16) | (3u128 << 24) | (4u128 << 64)
        | (1u128 << 76) | (1u128 << 80) | (1u128 << 101);
    let text = decode_with_variant(v, gold, None);
    assert!(text.contains(".X") && text.contains("desc[UR4]"), "{}", text);
    let got = asm
        .assemble(&text, None, None)
        .unwrap_or_else(|e| panic!("'{}' must assemble: {:?}", text, e.reasons));
    assert_eq!(got.ic & PAYLOAD, gold, "got {:032x}", got.ic & PAYLOAD);
}

/// Gate revisit must not raw-clear a window that shares bit 76 with the
/// descriptor law: clear the junk bit 81, keep 76, land X where the gate holds.
#[test]
fn gate_revisit_cleanup_preserves_descriptor_owned_bits() {
    let schema = desc_pin_schema(
        14,
        "GR",
        json!([
            {"role": "x_low", "bits": [[80, 1]], "faithful": true,
             "values": {"0": "", "1": "X"},
             "emit_when": [{"field": [[73, 1]], "value_in": [0]}]},
            {"role": "x_high", "bits": [[81, 1], [76, 1]], "faithful": true,
             "values": {"2": "", "3": "X"},
             "emit_when": [{"field": [[73, 1]], "value_in": [1]}]},
            {"role": "ymode", "bits": [[73, 1]], "faithful": true,
             "values": {"0": "Y", "1": ""}}
        ]),
    );
    // The reserved seed starts at 73=1 so X first lands in x_high (holding bit 76).
    let mut schema = schema;
    schema["variants"]["14.GR_desc"].as_object_mut().unwrap().insert(
        "reserved_bits".into(),
        json!([{"start": 73, "len": 1, "value": 1}]),
    );
    let v = &schema["variants"]["14.GR_desc"];
    let asm = Assembler::new(&schema);
    let gold: u128 = 14 | (7u128 << 16) | (3u128 << 24) | (4u128 << 64)
        | (1u128 << 76) | (1u128 << 80) | (1u128 << 101); // 73=0: X@80 + Y
    let text = decode_with_variant(v, gold, None);
    assert!(text.contains('X') && text.contains('Y'), "{}", text);
    let got = asm
        .assemble(&text, None, None)
        .unwrap_or_else(|e| panic!("'{}' must assemble: {:?}", text, e.reasons));
    assert_eq!(
        got.ic & PAYLOAD,
        gold,
        "revisit cleanup must preserve descriptor bit 76: got {:032x}",
        got.ic & PAYLOAD
    );
}

/// The hard pin binds the conditional writer too: a `when` demanding bit 76 == 0
/// on a desc operand cleared the law bit, and only nvdisasm would have noticed.
/// No shipped variant overlaps a `when` or flag bit with a hard pin.
#[test]
fn a_conditional_modifier_may_not_clear_a_descriptor_hard_pin() {
    let mut schema = desc_pin_schema(11, "GK", json!([]));
    schema["variants"]["11.GK_desc"]
        .as_object_mut()
        .unwrap()
        .insert(
            "conditional_modifiers".into(),
            json!([{"token": "KZ", "when": [{"bit": 76, "bit_equals": 0}]}]),
        );
    let v = &schema["variants"]["11.GK_desc"];
    // Desc writes bit 76 = 1, so `.KZ` (bit clear) is unsatisfiable.
    let gold: u128 = 11 | (7u128 << 16) | (3u128 << 24) | (4u128 << 64)
        | (1u128 << 76) | (1u128 << 101);
    let text = decode_with_variant(v, gold, None);
    assert!(!text.contains("KZ"), "bit 76 set must not render KZ: {}", text);
    let req = text.replacen("GK", "GK.KZ", 1);
    let asm = Assembler::new(&schema);
    match asm.assemble(&req, None, None) {
        // Refusing an unsatisfiable request is the sound answer.
        Err(_) => {}
        Ok(b) => assert_eq!(
            (b.ic >> 76) & 1,
            1,
            "conditional writer cleared hard-pinned bracket-shape bit 76 \
             (invisible to the canonical decoder): ic={:032x}",
            b.ic & PAYLOAD
        ),
    }
}
