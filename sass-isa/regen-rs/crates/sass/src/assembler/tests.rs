use super::*;

fn ctl(stall: u32, yield_: u32) -> Control {
    Control {
        stall,
        yield_,
        ..Control::default()
    }
}

#[test]
fn control_validate_accepts_every_encodable_word() {
    assert!(Control::default().validate().is_ok());
    for st in 0..=15u32 {
        assert!(ctl(st, 0).validate().is_ok(), "stall={} yield=0", st);
    }
    for st in 1..=11u32 {
        assert!(ctl(st, 1).validate().is_ok(), "stall={} yield=1", st);
    }
    let full = Control {
        stall: 15,
        yield_: 0,
        wr_barrier: 7,
        rd_barrier: 7,
        wait_mask: 63,
    };
    assert!(full.validate().is_ok());
}

#[test]
fn control_validate_refuses_yield_with_stall_0_or_ge_12() {
    // nvdisasm rejects this word on every arch.
    for st in [0u32, 12, 13, 14, 15] {
        let why = ctl(st, 1).validate().unwrap_err();
        assert!(why.contains("yield=1"), "{}", why);
        assert!(why.contains(&format!("stall={}", st)), "{}", why);
    }
}

#[test]
fn control_validate_refuses_out_of_range_never_masks() {
    for (c, field) in [
        (ctl(16, 0), "stall"),
        (ctl(1, 2), "yield"),
        (
            Control {
                wr_barrier: 8,
                ..Control::default()
            },
            "wr_barrier",
        ),
        (
            Control {
                rd_barrier: 8,
                ..Control::default()
            },
            "rd_barrier",
        ),
        (
            Control {
                wait_mask: 64,
                ..Control::default()
            },
            "wait_mask",
        ),
    ] {
        let why = c.validate().unwrap_err();
        assert!(why.contains(&format!("'{}'", field)), "{}", why);
        assert!(why.contains("does not fit"), "{}", why);
    }
}
use serde_json::json;

#[test]
fn candidate_sort_handles_minimum_gold_rows() {
    let schema = json!({
        "variants": {
            "low": {"base_name": "X", "gold_rows": 0},
            "minimum": {"base_name": "X", "gold_rows": i64::MIN},
            "high": {"base_name": "X", "gold_rows": 1}
        }
    });
    let assembler = Assembler::new(&schema);
    assert_eq!(assembler.by_base[0].1, ["high", "low", "minimum"]);
}

#[test]
fn emit_never_slot_does_not_consume_a_text_operand() {
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "1.X_R_hidden_R": {
                "base_name": "X",
                "ins_key": "X_R_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 1},
                "opcode_parts": [
                    {"start": 0, "len": 12, "value": 1}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {
                        "index": 1,
                        "kind": "R",
                        "bits": [[24, 8]],
                        "emit": "never"
                    },
                    {"index": 2, "kind": "R", "bits": [[32, 8]]}
                ]
            }
        },
        "ins_key_index": {
            "X_R_R": ["1.X_R_hidden_R"]
        }
    });
    let assembler = Assembler::new(&schema);
    let encoded = assembler
        .assemble("X R3, R4;", None, None)
        .expect("emit-never hole must be assemblable");
    assert_eq!((encoded.ic >> 16) & 0xff, 3);
    assert_eq!((encoded.ic >> 24) & 0xff, 0xff);
    assert_eq!((encoded.ic >> 32) & 0xff, 4);
}

/// KI-GPA-1: a spent row deadline returns the budget error, never a word.
#[test]
fn a_spent_row_deadline_gives_the_budget_error_never_a_word() {
    use std::time::{Duration, Instant};
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "1.X_R_R": {
                "base_name": "X",
                "ins_key": "X_R_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 1},
                "opcode_parts": [{"start": 0, "len": 12, "value": 1}],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[32, 8]]}
                ]
            }
        },
        "ins_key_index": {"X_R_R": ["1.X_R_R"]}
    });
    let assembler = Assembler::new(&schema);
    let free = assembler.assemble("X R3, R4;", None, None).expect("assembles unbounded");
    assert_eq!((free.ic >> 16) & 0xff, 3);
    let far = budget::with_row_deadline(Some(Instant::now() + Duration::from_secs(3600)), || {
        assembler.assemble("X R3, R4;", None, None)
    })
    .expect("a far deadline changes nothing");
    assert_eq!(far.ic, free.ic);
    let spent = budget::with_row_deadline(Some(Instant::now()), || {
        assembler.assemble("X R3, R4;", None, None)
    });
    match spent {
        Ok(a) => panic!("a spent deadline returned a word: {:#034x}", a.ic),
        Err(e) => {
            assert!(e.budget, "not the budget error: {}", e.msg);
            assert_eq!(e.reasons, vec!["budget".to_string()]);
        }
    }
    // A refusal that is not the budget's keeps budget == false.
    let refused = assembler.assemble("Y R3, R4;", None, None).expect_err("no Y variant");
    assert!(!refused.budget);
}

#[test]
fn pass7_route_snap_rescues_a_dual_representation_word() {
    // the target split F2FP_0A3E: a joint table beside sibling groups on the same bits,
    // with a `route_when` selector inside the joint. Repair converges through the
    // siblings and leaves an untabled joint code that routes nowhere; PASS 7 must
    // move the joint to the one tabled code that routes and keeps the decode text.
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "1.X_dual": {
                "base_name": "X",
                "ins_key": "X_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 1},
                "opcode_parts": [{"start": 0, "len": 12, "value": 1}],
                "route_when": [
                    {"field": [[72, 1], [73, 1]], "value_in": [2]}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]}
                ],
                "modifier_groups": [
                    // The joint: only code 6 is tabled with the dotted value. Every
                    // selector-owned code is tabled, so `group_tokens_unchanged` cannot
                    // fire; only route_snap's dedup-aware text equality can accept.
                    {"role": "joint", "bits": [[72, 1], [73, 1], [74, 1]],
                     "faithful": true,
                     "values": {"2": "AA.BB", "6": "AA.BB"}},
                    // Siblings restating AA (bit 74) and BB (bit 75).
                    {"role": "sib_a", "bits": [[74, 1]], "faithful": true,
                     "values": {"0": "AA"}},
                    {"role": "sib_b", "bits": [[75, 1]], "faithful": true,
                     "values": {"0": "BB"}}
                ]
            }
        },
        "ins_key_index": {"X_R": ["1.X_dual"]}
    });
    let assembler = Assembler::new(&schema);
    let encoded = assembler
        .assemble("X.AA.BB R3;", None, None)
        .expect("pass-7 route snap must rescue the dual-representation word");
    // The joint lands on code 6, route selector value 2.
    assert_eq!(encoded.vk, "1.X_dual");
    assert_eq!((encoded.ic >> 72) & 0x7, 2, "joint snapped to the canonical owned code");
    assert_eq!((encoded.ic >> 16) & 0xff, 3);
    // Without route_when the snap is identity.
    let mut free = schema.clone();
    free["variants"]["1.X_dual"]
        .as_object_mut()
        .unwrap()
        .remove("route_when");
    let assembler2 = Assembler::new(&free);
    assembler2
        .assemble("X.AA.BB R3;", None, None)
        .expect("route_when-free variant keeps assembling");
}

#[test]
fn pass7_never_preempts_a_historically_successful_candidate() {
    // Containment: a snappable candidate listed first must not steal a text the
    // second candidate ("2.X_clean") assembles in an earlier pass.
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "1.X_dual": {
                "base_name": "X",
                "ins_key": "X_R",
                "gold_rows": 9,
                "opcode": {"start": 0, "len": 12, "value": 1},
                "opcode_parts": [{"start": 0, "len": 12, "value": 1}],
                "route_when": [
                    {"field": [[72, 1], [73, 1]], "value_in": [2]}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]}
                ],
                "modifier_groups": [
                    // As above: only route_snap can accept this move.
                    {"role": "joint", "bits": [[72, 1], [73, 1], [74, 1]],
                     "faithful": true,
                     "values": {"2": "AA.BB", "6": "AA.BB"}},
                    {"role": "sib_a", "bits": [[74, 1]], "faithful": true,
                     "values": {"0": "AA"}},
                    {"role": "sib_b", "bits": [[75, 1]], "faithful": true,
                     "values": {"0": "BB"}}
                ]
            },
            "2.X_clean": {
                "base_name": "X",
                "ins_key": "X_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 2},
                "opcode_parts": [{"start": 0, "len": 12, "value": 2}],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]}
                ],
                "modifier_groups": [
                    {"role": "m", "bits": [[72, 2]], "faithful": true,
                     "values": {"3": "AA.BB"}}
                ]
            }
        },
        "ins_key_index": {"X_R": ["1.X_dual", "2.X_clean"]}
    });
    let assembler = Assembler::new(&schema);
    let encoded = assembler
        .assemble("X.AA.BB R3;", None, None)
        .expect("the clean candidate assembles historically");
    assert_eq!(
        encoded.vk, "2.X_clean",
        "PASS 7 must not preempt the historical winner"
    );
    assert_eq!(encoded.ic & 0xfff, 2, "the historical bytes win");
}

#[test]
fn no_assemble_variant_is_never_a_build_candidate() {
    // A no_assemble variant is invisible to both candidate sources.
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "2.X_bad": {
                "base_name": "X",
                "ins_key": "X_R_R",
                "gold_rows": 9,
                "no_assemble": true,
                "opcode": {"start": 0, "len": 12, "value": 2},
                "opcode_parts": [{"start": 0, "len": 12, "value": 2}],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[24, 8]]}
                ]
            },
            "3.X_good": {
                "base_name": "X",
                "ins_key": "X_R_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 3},
                "opcode_parts": [{"start": 0, "len": 12, "value": 3}],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[24, 8]]}
                ]
            }
        },
        "ins_key_index": {
            "X_R_R": ["2.X_bad", "3.X_good"]
        }
    });
    let assembler = Assembler::new(&schema);
    let encoded = assembler
        .assemble("X R3, R4;", None, None)
        .expect("clean sibling must take the build");
    assert_eq!(encoded.ic & 0xfff, 3, "build must land on 3.X_good");
    // by_base-only path (no index): still excluded
    let mut s2 = schema.clone();
    s2.as_object_mut().unwrap().remove("ins_key_index");
    let a2 = Assembler::new(&s2);
    let e2 = a2.assemble("X R5, R6;", None, None)
        .expect("by_base union must also skip no_assemble");
    assert_eq!(e2.ic & 0xfff, 3);
}

#[test]
fn emit_never_forced_slot_can_consume_a_text_operand() {
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "2.Y_R_forced_R": {
                "base_name": "Y",
                "ins_key": "Y_R_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 2},
                "opcode_parts": [
                    {"start": 0, "len": 12, "value": 2}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {
                        "index": 1,
                        "kind": "R",
                        "bits": [[24, 8]],
                        "emit": "never",
                        "emit_force_when": [
                            {"bit": 90, "bit_equals": 1}
                        ]
                    }
                ]
            }
        },
        "ins_key_index": {
            "Y_R_R": ["2.Y_R_forced_R"]
        }
    });
    let assembler = Assembler::new(&schema);
    let encoded = assembler
        .assemble("Y R5, R6;", None, None)
        .expect("force-rendered emit-never slot must be assemblable");
    assert_eq!((encoded.ic >> 16) & 0xff, 5);
    assert_eq!((encoded.ic >> 24) & 0xff, 6);
    assert_eq!((encoded.ic >> 90) & 1, 1);
}

#[test]
fn empty_emit_force_when_assembles_the_word_it_decodes_from() {
    // An empty `emit_force_when` holds, so the slot prints even under `emit:
    // "never"`; the assembler must read `[]` the same way rather than refuse,
    // which made all 545,354 `574.F2FP_DST_*` rows unassemblable. The text under
    // test is the decoder's own render, and the check is on the shipped bytes.
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "2.Z_R_forced_R": {
                "base_name": "Z",
                "ins_key": "Z_R_R",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 2},
                "opcode_parts": [
                    {"start": 0, "len": 12, "value": 2}
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {
                        "index": 1,
                        "kind": "R",
                        "bits": [[24, 8]],
                        "emit": "never",
                        "emit_force_when": []
                    }
                ]
            }
        },
        "ins_key_index": {
            "Z_R_R": ["2.Z_R_forced_R"]
        }
    });
    let v = &schema["variants"]["2.Z_R_forced_R"];
    let word: u128 = 2 | (5u128 << 16) | (6u128 << 24);

    // The forced slot prints on every word.
    let decoded = decode_with_variant(v, word, None);
    assert_eq!(decoded, "Z R5, R6;");
    let mut unforced = v.clone();
    unforced
        .get_mut("operands")
        .unwrap()
        .get_mut(1)
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove("emit_force_when");
    assert_eq!(
        decode_with_variant(&unforced, word, None),
        "Z R5;",
        "without the empty force list the emit:never slot must stay hidden"
    );

    // The decoder's text must assemble to the same bytes; a zero control word keeps
    // the comparison exact.
    let ctrl = Control {
        stall: 0,
        yield_: 0,
        wr_barrier: 0,
        rd_barrier: 0,
        wait_mask: 0,
    };
    let assembler = Assembler::new(&schema);
    let encoded = assembler
        .assemble(&decoded, Some(ctrl), None)
        .unwrap_or_else(|e| panic!("empty emit_force_when must assemble: {}", e.msg));
    assert_eq!(
        encoded.ic, word,
        "assemble must reproduce the word decode rendered"
    );
    assert_eq!(
        decode_with_variant(v, encoded.ic, None),
        decoded,
        "the shipped bytes must decode back to the requested text"
    );
}

#[test]
fn pmtrig_unsigned_candidate_roundtrips_through_signed_route() {
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "2049.PMTRIG_I": {
                "base_name": "PMTRIG",
                "ins_key": "PMTRIG_I",
                "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 2049},
                "opcode_parts": [
                    {"start": 0, "len": 12, "value": 2049}
                ],
                "operands": [
                    {
                        "index": 0,
                        "kind": "I",
                        "bits": [[32, 16]],
                        "imm_signed": true
                    }
                ]
            },
            "2049.SYNTH_I": {
                "base_name": "PMTRIG",
                "ins_key": "PMTRIG_I",
                "gold_rows": 0,
                "opcode": {"start": 0, "len": 12, "value": 2049},
                "opcode_parts": [
                    {"start": 0, "len": 12, "value": 2049}
                ],
                "operands": [
                    {
                        "index": 0,
                        "kind": "I",
                        "bits": [[32, 16]],
                        "imm_signed": false
                    }
                ]
            }
        },
        "ins_key_index": {
            "PMTRIG_I": ["2049.PMTRIG_I", "2049.SYNTH_I"]
        }
    });

    // The unsigned candidate owns the spelling; the byte-identical signed sibling
    // wins routing.
    let assembler = Assembler::new(&schema);
    let encoded = assembler
        .assemble("PMTRIG 0xffff;", None, None)
        .expect("unsigned spelling must survive the signed canonical route");
    assert_eq!((encoded.ic >> 32) & 0xffff, 0xffff);
    assert_eq!(encoded.vk, "2049.PMTRIG_I");
    assert_eq!(encoded.sass, "PMTRIG -0x1;");

    // Without an unsigned candidate, positive 0xffff must not weaken a signed immediate.
    let mut signed_only = schema.clone();
    signed_only["variants"]
        .as_object_mut()
        .unwrap()
        .remove("2049.SYNTH_I");
    let signed_assembler = Assembler::new(&signed_only);
    assert!(signed_assembler
        .assemble("PMTRIG 0xffff;", None, None)
        .is_err());
    assert!(signed_assembler
        .assemble("PMTRIG -0x1;", None, None)
        .is_ok());
}

#[test]
fn one_compound_head_table_preserves_conversion_order_and_operand_selectors() {
    let schema = json!({"arch": "sm_test", "instr_width_bits": 128,
        "variants": {"conversion": {"base_name": "CONVERT",
            "opcode": {"start": 0, "len": 12, "value": 698},
            "opcode_parts": [{"start": 0, "len": 12, "value": 698}],
            "modifier_groups": [{"bits": [[80, 1]], "faithful": true,
                "compound": true, "values": {"0": "E4M3.E5M2.UNPACK_B",
                                              "1": "E5M2.E4M3.UNPACK_B"}}],
            "flags": [{"name": "RELU", "bit": 82}],
            "operands": [
                {"index": 0, "kind": "UR", "bits": [[16, 6]]},
                {"index": 1, "kind": "UR", "bits": [[32, 6]],
                 "modifier_group": {"bits": [[84, 1]], "values": {"0": "H0", "1": "H1"}},
                 "reuse_bit": 124}
            ]
        }}
    });
    let assembler = Assembler::new(&schema);
    for (pair, code) in [("E4M3.E5M2", 0), ("E5M2.E4M3", 1)] {
        for selector in ["H0", "H1"] {
            let text = format!("CONVERT.{pair}.UNPACK_B UR2, UR6.reuse.{selector};");
            let encoded = assembler.assemble(&text, None, None).unwrap();
            assert_eq!((encoded.ic >> 80) & 1, code);
            assert_eq!((encoded.ic >> 84) & 1, u128::from(selector == "H1"));
            assert_eq!((encoded.ic >> 124) & 1, 1);
            assert!(encoded.sass.contains(pair), "{}", encoded.sass);
        }
    }
    // A flag with no positional ambiguity keeps its cosmetic freedom.
    assert!(assembler.assemble("CONVERT.E5M2.RELU.E4M3.UNPACK_B UR2, UR6.H1;", None, None).is_ok());
}

#[test]
fn schema_symbolic_names_encode_only_through_measured_values() {
    let schema = json!({
        "arch": "sm_test", "instr_width_bits": 128,
        "variants": {"BMOV_SYMBOLIC": {
            "base_name": "BMOV", "constant_modifiers": ["32"],
            "opcode": {"start": 0, "len": 12, "value": 853},
            "opcode_parts": [{"start": 0, "len": 12, "value": 853}],
            "operands": [
                {"index": 0, "kind": "R", "bits": [[16, 8]]},
                {"index": 1, "kind": "CONST", "bits": [[24, 6]],
                 "value_table": {"25": "MKILL", "26": "MACTIVE",
                                 "27": "MATEXIT", "29": "API_CALL_DEPTH",
                                 "33": "FUTURE_STATE_7"}}
            ]
        }}
    });
    let assembler = Assembler::new(&schema);
    for (name, code) in [("MKILL", 25), ("MACTIVE", 26), ("MATEXIT", 27),
                         ("API_CALL_DEPTH", 29), ("FUTURE_STATE_7", 33)] {
        let text = format!("BMOV.32 R20, {name};");
        let encoded = assembler.assemble(&text, None, None).unwrap();
        assert_eq!((encoded.ic >> 24) & 63, code);
        assert_eq!(encoded.sass, text);
    }
    for operand in ["ABSENT_STATE", "MACTIVE.H1", "MACTIVE.reuse", "MACTIVE.B1"] {
        assert!(assembler.assemble(&format!("BMOV.32 R20, {operand};"), None, None).is_err(),
                "unmodeled symbolic name or decorator must not be erased: {operand}");
    }
    assert!(assembler.assemble("BMOV.32 MACTIVE, R20;", None, None).is_err());
}

#[test]
fn zero_width_value_table_slot_roundtrips_bmov_constant() {
    // SM100a BMOV.64's fixed symbolic first operand is raw code 0 in a zero-width
    // table: it consumes ATEXIT_PC without writing bits.
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "2391.BMOV_SNOWFLAKE_I": {
                "base_name": "BMOV",
                "constant_modifiers": ["64"],
                "gold_rows": 1,
                "ins_key": "BMOV_SNF_I",
                "opcode": {"start": 0, "len": 12, "value": 2391},
                "opcode_parts": [
                    {"start": 0, "len": 12, "value": 2391}
                ],
                "operands": [
                    {
                        "index": 0,
                        "kind": "SNF",
                        "bits": [[0, 0]],
                        "value_table": {"0": "ATEXIT_PC"}
                    },
                    {
                        "index": 1,
                        "kind": "I",
                        "bits": [[16, 8], [34, 47]],
                        "branch_target": {"offset": 0, "scale": 4}
                    }
                ],
                "predicate": {"kind": "P", "start": 12, "len": 4}
            }
        },
        "ins_key_index": {
            "BMOV_SNF_I": ["2391.BMOV_SNOWFLAKE_I"]
        }
    });
    let assembler = Assembler::new(&schema);
    let encoded = assembler
        .assemble("@P0 BMOV.64 ATEXIT_PC, 0x1d0;", None, None)
        .expect("zero-width symbolic constant must not strand both text operands");
    assert_eq!(encoded.vk, "2391.BMOV_SNOWFLAKE_I");
    assert_eq!((encoded.ic >> 12) & 0xf, 0);
    assert_eq!((encoded.ic >> 16) & 0xff, 0x74);
    assert_eq!(encoded.sass, "@P0 BMOV.64 ATEXIT_PC, 0x1d0;");
}

/// Same-window alternative subs (decoder-selected by `emit_bit_set`/`clear`)
/// must be selected by the spelled constant_post token, with the selector bit
/// written (sm_103a LDGSTS_1FAE `.U32`/`.64` on [24,8]).
#[test]
fn alternative_sub_selector_bit_follows_spelled_token() {
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "1.X_desc_R": {
                "base_name": "X",
                "gold_rows": 1,
                "ins_key": "X_desc[UR][R]_R",
                "opcode": {"start": 0, "len": 12, "value": 1},
                "opcode_parts": [{"start": 0, "len": 12, "value": 1}],
                "operands": [
                    {
                        "index": 0,
                        "kind": "desc[UR][R]",
                        "bits": [],
                        "desc_mode_bit": {"bit": 76, "desc_value": 1},
                        "sub_operands": [
                            {
                                "kind": "R",
                                "role": "r_addr",
                                "bits": [[24, 8]],
                                "constant_post": ["U32"],
                                "emit_bit_clear": 83
                            },
                            {
                                "kind": "R",
                                "role": "r_addr",
                                "bits": [[24, 8]],
                                "constant_post": ["64"],
                                "emit_bit_set": 83
                            },
                            {
                                "kind": "UR",
                                "role": "ur_bank",
                                "bits": [[64, 8]]
                            }
                        ]
                    },
                    {"index": 1, "kind": "R", "bits": [[16, 8]]}
                ]
            }
        }
    });
    let assembler = Assembler::new(&schema);
    let wide = assembler
        .assemble("X desc[UR3][R4.64], R7;", None, None)
        .expect("spelled .64 must bind the emit_bit_set alternative");
    assert_eq!(wide.vk, "1.X_desc_R");
    assert_eq!((wide.ic >> 83) & 1, 1, "selector bit must be written");
    assert_eq!(wide.sass, "X desc[UR3][R4.64], R7;");
    let narrow = assembler
        .assemble("X desc[UR3][R4.U32], R7;", None, None)
        .expect("spelled .U32 must bind the emit_bit_clear alternative");
    assert_eq!((narrow.ic >> 83) & 1, 0, "selector bit must stay clear");
    assert_eq!(narrow.sass, "X desc[UR3][R4.U32], R7;");
}

/// A `route_when` field over a no-token group must snap to an allowed no-token
/// value (sm_103a F2I_0305: `[84,3]` in {1 F16, 2 F32 default, 4 BF16}).
#[test]
fn route_when_snaps_no_token_group_to_allowed_default() {
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "2.Y_R_R": {
                "base_name": "Y",
                "gold_rows": 1,
                "ins_key": "Y_R_R",
                "opcode": {"start": 0, "len": 12, "value": 2},
                "opcode_parts": [{"start": 0, "len": 12, "value": 2}],
                "modifier_groups": [
                    {
                        "id": 1,
                        "role": "mod_joint_84_3",
                        "start": 84,
                        "len": 3,
                        "bits": [[84, 3]],
                        "faithful": true,
                        "values": {"1": "F16", "4": "BF16"}
                    }
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[32, 8]]}
                ],
                "route_when": [
                    {
                        "field": [[84, 1], [85, 1], [86, 1]],
                        "value_in": [1, 2, 4]
                    }
                ]
            }
        }
    });
    let assembler = Assembler::new(&schema);
    // Must land on 2: 1 and 4 would change the text.
    let plain = assembler
        .assemble("Y R2, R3;", None, None)
        .expect("tokenless default spelling must route");
    assert_eq!(plain.vk, "2.Y_R_R");
    assert_eq!((plain.ic >> 84) & 7, 2, "must snap to the no-token value");
    assert_eq!(plain.sass, "Y R2, R3;");
    // An explicit token still writes its own value untouched by the snap.
    let spelled = assembler
        .assemble("Y.F16 R2, R3;", None, None)
        .expect("explicit F16 must keep assembling");
    assert_eq!((spelled.ic >> 84) & 7, 1);
    assert_eq!(spelled.sass, "Y.F16 R2, R3;");
}

/// A bound group's token with several aliases must re-pick an alias `route_when`
/// allows (sm_103a FRND_0307: `FLOOR` at 38/69/70/134).
#[test]
fn route_when_repicks_bound_group_alias() {
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "3.Z_R_R": {
                "base_name": "Z",
                "gold_rows": 1,
                "ins_key": "Z_R_R",
                "opcode": {"start": 0, "len": 12, "value": 3},
                "opcode_parts": [{"start": 0, "len": 12, "value": 3}],
                "modifier_groups": [
                    {
                        "id": 1,
                        "role": "mod_joint_75_84",
                        "start": 75,
                        "len": 1,
                        "bits": [[75, 1], [84, 1]],
                        "faithful": true,
                        "values": {"1": "T", "2": "T"}
                    }
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[32, 8]]}
                ],
                "route_when": [
                    {"field": [[75, 1], [84, 1]], "value_in": [2]}
                ]
            }
        }
    });
    let assembler = Assembler::new(&schema);
    let spelled = assembler
        .assemble("Z.T R2, R3;", None, None)
        .expect("bound aliased token must be re-picked onto a routed alias");
    assert_eq!(spelled.vk, "3.Z_R_R");
    assert_eq!((spelled.ic >> 84) & 1, 1, "must land on the routed alias");
    assert_eq!((spelled.ic >> 75) & 1, 0);
    assert_eq!(spelled.sass, "Z.T R2, R3;");
}

/// When no allowed value is render-neutral, the snap leaves the word alone and
/// the candidate fails, rather than spell a modifier nobody wrote.
#[test]
fn relaxed_snap_refuses_when_no_candidate_is_render_neutral() {
    let schema = json!({
        "arch": "sm_test",
        "instr_width_bits": 128,
        "variants": {
            "4.W_R_R": {
                "base_name": "W",
                "gold_rows": 1,
                "ins_key": "W_R_R",
                "opcode": {"start": 0, "len": 12, "value": 4},
                "opcode_parts": [{"start": 0, "len": 12, "value": 4}],
                "modifier_groups": [
                    {
                        "id": 1,
                        "role": "mod_joint_84_3",
                        "start": 84,
                        "len": 3,
                        "bits": [[84, 3]],
                        "faithful": true,
                        "values": {"1": "F16", "4": "BF16"}
                    }
                ],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[32, 8]]}
                ],
                "route_when": [
                    {"field": [[84, 3]], "value_in": [1, 4]}
                ]
            }
        }
    });
    let v = &schema["variants"]["4.W_R_R"];
    // The group sits at the zero-fill 0 and both allowed values spell a
    // token, so `group_tokens_unchanged` rejects every candidate.
    assert_eq!(
        snap_route_when(v, 4u128),
        4u128,
        "no render-neutral candidate -> the word must be untouched"
    );
    let assembler = Assembler::new(&schema);
    assert!(
        assembler.assemble("W R2, R3;", None, None).is_err(),
        "tokenless text must fail to route, never route by inventing a token"
    );
    // Spelling one of them still routes.
    let spelled = assembler
        .assemble("W.BF16 R2, R3;", None, None)
        .expect("an explicitly spelled allowed value must still route");
    assert_eq!((spelled.ic >> 84) & 7, 4);
}

/// A bit an `emit_force_when` reads is a render decision the snap must not move:
/// `group_tokens_unchanged` cannot see it. Bit 85 is in group `[84,3]` and gates
/// an `emit: "never"` operand; the only allowed value needs it set.
#[test]
fn emit_force_when_bits_are_never_snappable() {
    let v = json!({
        "base_name": "V",
        "gold_rows": 1,
        "ins_key": "V_R_R",
        "opcode": {"start": 0, "len": 12, "value": 5},
        "opcode_parts": [{"start": 0, "len": 12, "value": 5}],
        "modifier_groups": [
            {
                "id": 1,
                "role": "mod_joint_84_3",
                "start": 84,
                "len": 3,
                "bits": [[84, 3]],
                "faithful": true,
                "values": {"1": "F16", "4": "BF16"}
            }
        ],
        "operands": [
            {"index": 0, "kind": "R", "bits": [[16, 8]]},
            {
                "index": 1,
                "kind": "R",
                "bits": [[32, 8]],
                "emit": "never",
                "emit_force_when": [{"bit": 85, "bit_equals": 1}]
            }
        ],
        "route_when": [{"field": [[84, 3]], "value_in": [2]}]
    });
    assert_eq!(
        (nongroup_claimed_mask(&v) >> 85) & 1,
        1,
        "a force-render gate bit is claimed"
    );
    let snappable = snappable_group_mask(&v);
    assert_eq!((snappable >> 85) & 1, 0, "and is therefore unmovable");
    assert_eq!(
        (snappable >> 84) & 1,
        1,
        "the rest of the group stays movable"
    );
    assert_eq!(
        (snappable >> 86) & 1,
        1,
        "the rest of the group stays movable"
    );
    // The only allowed value needs the pinned bit: decline.
    assert_eq!(snap_route_when(&v, 5u128), 5u128);

    // The claim walk is key-driven, so every render-condition family is covered.
    // `route_when` (48) is excluded and `_` metadata (49) is never read.
    let cover = json!({
        "operands": [
            {"index": 0, "kind": "R", "bits": [[16, 8]],
             "emit_when": [{"bit": 40, "bit_equals": 1}],
             "imm_signed_bit": {"bit": 52, "signed_value": 1}},
            {"index": 1, "kind": "desc[UR][R]", "bits": [],
             "direct_bank_as_ur": [{"bit": 41, "bit_equals": 1}],
             "group_separator_cases": [
                 {"separator": " ", "when": [{"field": [[42, 1]], "value_in": [1]}]}
             ],
             "sub_operands": [
                 {"kind": "R", "bits": [[24, 8]],
                  "value_table_when": [{"bit": 43, "bit_equals": 1}]}
             ]}
        ],
        "conditional_modifiers": [
            {"token": "T", "when": [{"field": [[44, 2]], "value_in": [1]}]}
        ],
        "flags": [{"name": "F", "bit": 50, "when_bit_set": 46}],
        // Named single-bit gates, as a bare index and as an object.
        "reuse_gate_bit": 51,
        "modifier_groups": [
            {"id": 1, "start": 60, "len": 1, "bits": [[60, 1]],
             "values": {"1": "G"},
             "emit_when": [{"bit": 47, "bit_equals": 1}]}
        ],
        "route_when": [{"field": [[48, 1]], "value_in": [1]}],
        "_gen1_provenance": {"emit_when": [{"bit": 49, "bit_equals": 1}]}
    });
    let m = nongroup_claimed_mask(&cover);
    for b in [40u32, 41, 42, 43, 44, 45, 46, 47, 51, 52] {
        assert_eq!((m >> b) & 1, 1, "render-condition bit {} must be claimed", b);
    }
    assert_eq!((m >> 48) & 1, 0, "route_when is what the snap satisfies");
    assert_eq!((m >> 49) & 1, 0, "producer metadata is not a render condition");
}

mod gated;
