use super::*;
use serde_json::json;

#[test]
fn malformed_multi_windows_saturate_without_shift_panics() {
    let bits = json!([[0, u32::MAX], [0, 2]]);
    let (value, consumed) = field_value(bits.as_array().unwrap(), 1);
    assert_eq!((value, consumed), (1, u32::MAX));

    let group = json!({"bits": [[0, 128], [0, 1]]});
    assert_eq!(group_value(&group, 1), 1);

    let nonzero = json!({
        "kind": "I",
        "bits": [[0, u32::MAX], [0, u32::MAX]],
        "emit": "nonzero"
    });
    assert!(operand_renders(&Value::Null, 1, &nonzero));
    assert!(!operand_renders(&Value::Null, 0, &nonzero));
}

#[test]
fn fi_lossless_nan_roundtrip() {
    // 12 NaN payloads seen in the corpus; the default render collapses them all.
    let payloads: [u128; 12] = [
        0x7fc00000, 0x7fffffff, 0xffffffff, 0x7f800001, 0xfff00000, 0x7ff80000, 0xfff80000,
        0x7ff00000, 0xffefffff, 0x7fefffff, 0xfffffffe, 0x7fff0000,
    ];
    // Default mode == nvdisasm (lossy): everything is a NAN token, and two
    // distinct payloads are indistinguishable.
    for &p in &payloads {
        let s = render_base("FI", p, 32, "", None, false, false);
        assert!(s.contains("NAN"), "default {p:#x} -> {s}");
    }
    assert_eq!(
        render_base("FI", 0x7fc00000, 32, "", None, false, false),
        render_base("FI", 0x7fffffff, 32, "", None, false, false),
    );
    // Lossless mode (RAII guard -> panic-safe restore even if an assert fails).
    let _g = LosslessFiGuard::new();
    // every payload survives render -> parse byte-for-byte.
    for &p in &payloads {
        let s = render_base("FI", p, 32, "", None, false, false);
        assert_eq!(
            parse_float(&s, 32, "", false, false),
            p,
            "lossless {p:#x} -> {s}"
        );
    }
    // Every NaN (canonical or not) -> assembler-parseable 0f<bits> token.
    assert_eq!(
        render_base("FI", 0x7fc00000, 32, "", None, false, false),
        "0f7fc00000"
    );
    assert_eq!(
        render_base("FI", 0x7fffffff, 32, "", None, false, false),
        "0f7fffffff"
    );
    assert_eq!(
        render_base("FI", 0xffc00000, 32, "", None, false, false),
        "0fffc00000"
    );
    // INF stays friendly (single pattern, parseable).
    assert_eq!(
        render_base("FI", 0x7f800000, 32, "", None, false, false),
        "+INF"
    );
    // Finite floats are untouched by lossless mode and still round-trip.
    for &b in &[0x3f800000u128, 0x40490fdb, 0xc0000000, 0x7f7fffff, 0x1] {
        let s = render_base("FI", b, 32, "", None, false, false);
        assert_eq!(
            parse_float(&s, 32, "", false, false),
            b,
            "finite {b:#x} -> {s}"
        );
    }
}

#[test]
fn fi_lossless_width_and_malformed() {
    // 16-bit FI NaN payloads round-trip too.
    {
        let _g = LosslessFiGuard::new();
        for &v in &[0x7e00u128, 0x7fff, 0x7c01, 0xfe00, 0xffff] {
            let s = render_base("FI", v, 16, "", None, false, false);
            assert!(s.starts_with("0f"), "fp16 {v:#x} -> {s}");
            assert_eq!(
                parse_float(&s, 16, "", false, false),
                v,
                "fp16 {v:#x} -> {s}"
            );
        }
    }
    // FP64 high word: lossless emits 0f<8hex> even for friendly values, which the
    // FP32-only assembler would mis-encode.
    {
        let _g = LosslessFiGuard::new();
        for &hi in &[
            0x7ff00000u128,
            0xfff00000,
            0x3ff00000,
            0x3fe00000,
            0x7ff80000,
        ] {
            let s = render_base("FI", hi, 32, "DADD", None, false, false);
            assert!(s.starts_with("0f"), "double-hi {hi:#x} -> {s}");
            assert_eq!(
                parse_float(&s, 32, "DADD", false, false),
                hi,
                "double-hi {hi:#x}"
            );
        }
    }
    // Malformed tokens never panic: sentinel mask^1; `0d`/`0x` are not float-bits
    // prefixes; length 0 gives 0.
    for tok in [
        "0f", "0fzz", "0d5", "garbage", "", "0x", "-0fabc", "5.5", "-0.0",
    ] {
        for length in [0u32, 4, 16, 32, 64] {
            let _ = parse_float(tok, length, "", false, false);
        }
    }
    assert_eq!(parse_float("0f", 32, "", false, false), 0xffff_fffeu128);
    assert_eq!(parse_float("0fzz", 16, "", false, false), 0xfffeu128);
    assert_ne!(parse_float("0d5", 32, "", false, false), 0x5);
    assert_ne!(parse_float("0x5", 32, "", false, false), 0x5);
    assert_eq!(parse_float("-0.0", 0, "", false, false), 0); // no shift underflow

    // `-0f<hex>`: the leading `-` sets the width's sign bit.
    assert_eq!(
        parse_float("-0f3f800000", 32, "", false, false),
        0x3f80_0000 | (1u128 << 31)
    );
    assert_eq!(
        parse_float("-0f0001", 16, "", false, false),
        0x0001 | (1u128 << 15)
    );
    assert_eq!(
        parse_float("-0f5", 64, "", false, false),
        0x5 | (1u128 << 63)
    );
}

#[test]
fn fi_fp16_finite_roundtrips_exhaustively() {
    // Every finite fp16 pattern survives render -> parse, so default-mode FP16
    // immediates re-assemble identically. Inf/NaN are lossy by design.
    for v in 0u128..=0xFFFF {
        if v & 0x7C00 == 0x7C00 {
            continue; // Inf / NaN
        }
        let s = render_base("FI", v, 16, "", None, false, false);
        assert_eq!(
            parse_float(&s, 16, "", false, false),
            v,
            "fp16 {v:#06x} -> {s}"
        );
    }
    // Spot-check known values.
    assert_eq!(parse_float("1", 16, "", false, false), 0x3C00);
    assert_eq!(parse_float("0.5", 16, "", false, false), 0x3800);
    assert_eq!(parse_float("2", 16, "", false, false), 0x4000);
    assert_eq!(parse_float("-1", 16, "", false, false), 0xBC00);
    // Over-wide finite saturates to +/-INF, both signs.
    assert_eq!(parse_float("70000", 16, "", false, false), 0x7C00);
    assert_eq!(parse_float("-70000", 16, "", false, false), 0xFC00);
    // Round half to even, plus the subnormal and overflow boundaries.
    assert_eq!(parse_float("1.00048828125", 16, "", false, false), 0x3C00); // mid -> even down
    assert_eq!(parse_float("1.00146484375", 16, "", false, false), 0x3C02); // mid -> even up
    assert_eq!(
        parse_float("0.00000005960464477539063", 16, "", false, false),
        0x0001
    ); // 2^-24
    assert_eq!(
        parse_float("0.00000002980232238769531", 16, "", false, false),
        0x0000
    ); // 2^-25 mid -> even 0
    assert_eq!(
        parse_float("0.00000008940696716308594", 16, "", false, false),
        0x0002
    ); // 1.5*2^-24 mid -> even
    assert_eq!(parse_float("65504", 16, "", false, false), 0x7BFF); // max finite
    assert_eq!(parse_float("65519", 16, "", false, false), 0x7BFF); // just below the inf midpoint
    assert_eq!(parse_float("65520", 16, "", false, false), 0x7C00); // mid 65504/65536 -> even -> Inf (carry)
    assert_eq!(parse_float("6.1035e-05", 16, "", false, false), 0x0400); // ~2^-14 smallest normal
}

#[test]
fn is_bundle_kind_basic() {
    assert!(is_bundle_kind("R"));
    assert!(is_bundle_kind("RUR"));
    assert!(is_bundle_kind("RURI"));
    assert!(is_bundle_kind("URI"));
    assert!(is_bundle_kind("UR"));
    assert!(!is_bundle_kind(""));
    assert!(!is_bundle_kind("X"));
}

#[test]
fn render_imm_signed_high_bit() {
    // 16-bit 0x833 + sign-extend wrap = 0xf7cd → "-0x833"
    let v: u128 = 0xF7CD;
    assert_eq!(render_imm(v, 16, Some(true)), "-0x833");
    assert_eq!(render_imm(v, 16, Some(false)), "0xf7cd");
    // None at length>=16 with high bit set → default heuristic = signed
    assert_eq!(render_imm(v, 16, None), "-0x833");
    // 14-bit signed -0x20 (bits=0x3fe0). Some(true) → signed even
    // for short imms. None or Some(false) → unsigned.
    assert_eq!(render_imm(0x3fe0, 14, Some(true)), "-0x20");
    assert_eq!(render_imm(0x3fe0, 14, None), "0x3fe0");
    assert_eq!(render_imm(0x3fe0, 14, Some(false)), "0x3fe0");
}

#[test]
fn render_base_kinds() {
    assert_eq!(render_base("R", 5, 8, "", None, false, false), "R5");
    assert_eq!(render_base("R", 0xff, 8, "", None, false, false), "RZ");
    assert_eq!(render_base("UR", 7, 6, "", None, false, false), "UR7");
    assert_eq!(render_base("P", 7, 3, "", None, false, false), "PT");
}

#[test]
fn top_level_immediate_scale_preserves_unsigned_wide_value() {
    let variant = json!({
        "base_name": "RPCMOV",
        "constant_modifiers": ["64"],
        "operands": [
            {"kind": "Rpc", "bits": [], "constant_text": "Rpc"},
            {"kind": "I", "bits": [[16, 8], [34, 47]],
             "imm_signed": false, "imm_scale": 4}
        ]
    });
    // Raw 0x2144 scales to the oracle's byte-addressed 0x8510.
    let ic = ((0x2144u128 & 0xff) << 16) | ((0x2144u128 >> 8) << 34);
    assert_eq!(
        decode_with_variant(&variant, ic, None),
        "RPCMOV.64 Rpc, 0x8510;"
    );
    // A wide raw high-bit value remains unsigned before scaling.
    let raw = (1u128 << 55) - 0x2c14;
    let ic = ((raw & 0xff) << 16) | ((raw >> 8) << 34);
    assert_eq!(
        decode_with_variant(&variant, ic, None),
        "RPCMOV.64 Rpc, 0x1ffffffffff4fb0;"
    );
}

#[test]
fn composite_sub_modifier_group_honors_context_gate() {
    let variant = json!({
        "base_name": "LDS",
        "operands": [{
            "kind": "RI",
            "sub_operands": [
                {
                    "kind": "R", "role": "r_addr", "bits": [[24, 8]],
                    "modifier_group": {
                        "bits": [[78, 2]],
                        "values": {"0": "", "1": "X4", "2": "X8", "3": "X16"},
                        "faithful": true,
                        "emit_when": [
                            {"field": [[24, 8]], "not_equals": 255}
                        ]
                    }
                },
                {"kind": "I", "role": "imm", "bits": [[40, 24]],
                 "imm_signed": false}
            ]
        }]
    });
    assert_eq!(
        decode_with_variant(&variant, (3u128 << 24) | (1u128 << 78), None),
        "LDS [R3.X4];"
    );
    assert_eq!(
        decode_with_variant(&variant, (0xffu128 << 24) | (1u128 << 78), None),
        "LDS [RZ];"
    );
}

#[test]
fn sub_value_table_is_gated_and_keeps_its_own_decoration() {
    // the target: an address base's all-ones value is RZ under the 32-bit selector and
    // `???255` (decorated with the selector) under the 64-bit one.
    let variant = json!({
        "base_name": "STG",
        "operands": [{
            "kind": "RUR",
            "sub_operands": [
                {
                    "kind": "R", "role": "r_addr", "bits": [[24, 8]],
                    "value_table": {"255": "???255"},
                    "value_table_when": [{"field": [[90, 1]], "value_in": [1]}],
                    "modifier_group": {
                        "start": 90, "len": 1, "faithful": true,
                        "values": {"0": "U32", "1": "64"}
                    }
                },
                {"kind": "UR", "role": "ur_addr", "bits": [[64, 8]]}
            ]
        }]
    });
    let sent = 0xffu128 << 24;
    let ur4 = 4u128 << 64;
    let b64 = 1u128 << 90;
    // table active -> the faithful name, still carrying `.64`
    assert_eq!(
        decode_with_variant(&variant, sent | ur4 | b64, None),
        "STG [???255.64+UR4];"
    );
    // when-clause false -> the ordinary sentinel render, `.U32`
    assert_eq!(
        decode_with_variant(&variant, sent | ur4, None),
        "STG [RZ.U32+UR4];"
    );
    // a value the table does not name is untouched in either mode
    assert_eq!(
        decode_with_variant(&variant, (3u128 << 24) | ur4 | b64, None),
        "STG [R3.64+UR4];"
    );
}

#[test]
fn signed_immediate_can_keep_exact_minimum_unsigned() {
    let variant = json!({
        "base_name": "LDS",
        "operands": [{
            "kind": "RI",
            "sub_operands": [
                {"kind": "R", "role": "r_addr", "bits": [[24, 8]]},
                {"kind": "I", "role": "imm", "bits": [[40, 24]],
                 "imm_signed": true, "imm_signed_min_unsigned": true,
                 "imm_signed_min_unsigned_when": [
                     {"field": [[24, 8]], "equals": 255}
                 ]}
            ]
        }]
    });
    assert_eq!(
        decode_with_variant(
            &variant,
            (0xffu128 << 24) | (0x80_0000u128 << 40),
            None
        ),
        "LDS [0x800000];"
    );
    assert_eq!(
        decode_with_variant(
            &variant,
            (3u128 << 24) | (0x80_0000u128 << 40),
            None
        ),
        "LDS [R3+-0x800000];"
    );
    assert_eq!(
        decode_with_variant(&variant, 0xff_fff4u128 << 40, None),
        "LDS [R0+-0xc];"
    );
}

#[test]
fn operand_selector_flag_renders_joint_token_not_union() {
    // HFMA2 src2 [60,2]: 0=none 1=.F32 2=.H0_H0 3=.H1_H1.
    let variant = json!({
        "base_name": "HFMA2",
        "operands": [
            {"kind": "R", "bits": [[16, 8]], "flags": []},
            {"kind": "R", "bits": [[24, 8]], "flags": []},
            {"kind": "R", "bits": [[32, 8]], "flags": [
                {"bits": [[60, 1], [61, 1]],
                 "values": {"1": "F32", "2": "H0_H0", "3": "H1_H1"}}
            ]},
            {"kind": "R", "bits": [[64, 8]], "flags": []}
        ]
    });
    let base: u128 = (5 << 16) | (77 << 24) | (30 << 32) | (5 << 64);
    let at = |v: u128| decode_with_variant(&variant, base | (v << 60), None);
    assert_eq!(at(0), "HFMA2 R5, R77, R30, R5;");
    assert_eq!(at(1), "HFMA2 R5, R77, R30.F32, R5;");
    assert_eq!(at(2), "HFMA2 R5, R77, R30.H0_H0, R5;");
    assert_eq!(at(3), "HFMA2 R5, R77, R30.H1_H1, R5;");
}

#[test]
fn uniform_register_nests_its_suffix_inside_the_abs_bars() {
    // Same row, one group, placement by register class alone:
    //   HSET2.NUM.XOR R95, -|R23|.H0_H0, -|UR230.H0_H0|, P5
    let op = |kind: &str, start: u32| {
        json!({
            "kind": kind,
            "bits": [[start, 8]],
            "flags": [
                {"bit": 72, "name": "cNEG"},
                {"bit": 73, "name": "cABS"},
                {"bits": [[74, 1]], "values": {"1": "H0_H0"}}
            ]
        })
    };
    let variant = json!({
        "base_name": "HSET2",
        "operands": [op("R", 24), op("UR", 32)]
    });
    let ic = (23u128 << 24)
        | (230u128 << 32)
        | (1u128 << 72)
        | (1u128 << 73)
        | (1u128 << 74);
    assert_eq!(
        decode_with_variant(&variant, ic, None),
        "HSET2 -|R23|.H0_H0, -|UR230.H0_H0|;"
    );
    // Without abs there is nothing to nest: the suffix trails as usual.
    let ic_noabs = ic & !(1u128 << 73);
    assert_eq!(
        decode_with_variant(&variant, ic_noabs, None),
        "HSET2 -R23.H0_H0, -UR230.H0_H0;"
    );
    // URZ counts as uniform.
    let urz = json!({"base_name": "X", "operands": [op("UR", 32)]});
    assert_eq!(
        decode_with_variant(&urz, (255u128 << 32) | (1u128 << 73) | (1u128 << 74), None),
        "X |URZ.H0_H0|;"
    );
    assert_eq!(
        decode_with_variant(&urz, (230u128 << 32) | (1u128 << 73), None),
        "X |UR230|;"
    );
}

#[test]
fn schema_flag_visibility_suppresses_abs_but_preserves_neg() {
    let variant = json!({
        "base_name": "HADD2",
        "operands": [{
            "kind": "R",
            "bits": [[24, 8]],
            "flags": [
                {"bit": 72, "name": "cNEG"},
                {"bit": 73, "name": "cABS",
                 "emit_when": [{"field": [[24, 8]], "not_equals": 255}]}
            ]
        }]
    });
    let r5 = 5u128 << 24;
    let rz = 0xffu128 << 24;

    assert_eq!(
        decode_with_variant(&variant, r5 | (1u128 << 73), None),
        "HADD2 |R5|;"
    );
    assert_eq!(
        decode_with_variant(&variant, r5 | (1u128 << 72) | (1u128 << 73), None),
        "HADD2 -|R5|;"
    );
    assert_eq!(
        decode_with_variant(&variant, rz | (1u128 << 73), None),
        "HADD2 RZ;"
    );
    assert_eq!(
        decode_with_variant(&variant, rz | (1u128 << 72), None),
        "HADD2 -RZ;"
    );
    assert_eq!(
        decode_with_variant(&variant, rz | (1u128 << 72) | (1u128 << 73), None),
        "HADD2 -RZ;"
    );
}

#[test]
fn hadd2_sm100a_rz_abs_regression_vector() {
    // Provenance: 000fca000000430030000042ff177230 = HADD2.F32 R23, -RZ, R66.H1_H1
    let variant = json!({
        "base_name": "HADD2",
        "predicate": {"kind": "P", "start": 12, "len": 4},
        "flags": [{"bit": 78, "name": "F32"}],
        "operands": [
            {"kind": "R", "bits": [[16, 8]], "flags": []},
            {
                "kind": "R",
                "bits": [[24, 8]],
                "flags": [
                    {"bit": 72, "name": "cNEG"},
                    {"bit": 73, "name": "cABS",
                     "emit_when": [{"field": [[78, 1]], "equals": 0}]}
                ],
                "modifier_group": {
                    "start": 74,
                    "len": 2,
                    "faithful": true,
                    "values": {
                        "0": "",
                        "1": "INVALID1",
                        "2": "H0_H0",
                        "3": "H1_H1"
                    }
                }
            },
            {
                "kind": "R",
                "bits": [[32, 8]],
                "flags": [
                    {"bit": 62, "name": "cABS"},
                    {"bit": 63, "name": "cNEG"}
                ],
                "modifier_group": {
                    "start": 60,
                    "len": 2,
                    "faithful": true,
                    "values": {
                        "0": "",
                        "1": "INVALID1",
                        "2": "H0_H0",
                        "3": "H1_H1"
                    }
                }
            }
        ]
    });
    let ic = u128::from_str_radix("000fca000000430030000042ff177230", 16).unwrap();
    assert_eq!(
        decode_with_variant(&variant, ic, None),
        "HADD2.F32 R23, -RZ, R66.H1_H1;"
    );
    assert_eq!(
        decode_with_variant(&variant, ic & !(1u128 << 78), None),
        "HADD2 R23, -|RZ|, R66.H1_H1;"
    );
}

#[test]
fn non_hadd2_uniform_zero_register_preserves_abs() {
    let variant = json!({
        "base_name": "UOP",
        "operands": [{
            "kind": "UR",
            "bits": [[24, 6]],
            "flags": [{"bit": 73, "name": "cABS"}]
        }]
    });
    let urz = 0x3fu128 << 24;
    assert_eq!(
        decode_with_variant(&variant, urz | (1u128 << 73), None),
        "UOP |URZ|;"
    );
}

#[test]
fn composite_fallback_uses_last_active_entry_per_role() {
    // Overlapping same-role alternatives: the later window wins once (no `+UR4+UR4`).
    let op = json!({
        "kind": "RURI",
        "sub_operands": [
            {"kind": "R", "role": "r_addr", "bits": [[24, 8]]},
            {"kind": "UR", "role": "ur_addr", "bits": [[32, 8]]},
            {"kind": "UR", "role": "ur_addr", "bits": [[32, 6]]},
            {"kind": "I", "role": "imm", "bits": [[40, 24]]}
        ]
    });
    let ic = (9u128 << 24) | (4u128 << 32) | (5u128 << 40);
    assert_eq!(
        render_composite(&op, ic, "LDS"),
        Some("[R9+UR4+0x5]".into())
    );
}

#[test]
fn composite_fallback_preserves_faithful_symbolic_term_order() {
    // Learned atom order is the oracle's textual order and drives presence and sums.
    let op = json!({
        "kind": "cx[UR][SNFI]",
        "sub_operands": [
            {"kind": "UR", "role": "bank", "bits": [[24, 6]]},
            {"kind": "SNFI", "role": "addr", "bits": [],
             "faithful": true, "value_table": {"0": "???0"}},
            {"kind": "I", "role": "imm", "bits": [[40, 4]],
             "emit_when": [{"field": [[40, 4]], "not_equals": 0}]}
        ]
    });
    assert_eq!(
        render_composite(&op, 0, "LDCU"),
        Some("cx[UR0][???0]".into())
    );
    assert_eq!(
        render_composite(&op, 1u128 << 40, "LDCU"),
        Some("cx[UR0][???0+0x1]".into())
    );
}

#[test]
fn composite_separator_uses_field_condition_cases() {
    let op = json!({
        "kind": "c[I][I]",
        "sub_operands": [
            {"kind": "I", "role": "bank", "bits": [[40, 2]]},
            {"kind": "I", "role": "addr", "bits": [[48, 4]]}
        ],
        "group_separator_cases": [
            {"separator": " ",
             "when": [{"field": [[60, 1]], "value_in": [1]}]},
            {"separator": "",
             "when": [{"field": [[60, 1]], "value_in": [0]}]}
        ]
    });
    assert_eq!(render_composite(&op, 0, "T"), Some("c[0x0][0x0]".into()));
    assert_eq!(
        render_composite(&op, 1u128 << 60, "T"),
        Some("c[0x0] [0x0]".into())
    );
}

#[test]
fn operand_value_table_when_gates_the_table() {
    // AST_0322: `???<n>` with a register address ([24,8] != 255), `R<n>` with RZ.
    let v = json!({"base_name": "AST", "operands": [
        {"kind": "R", "bits": [[64, 8]], "emit": "nonsentinel",
         "value_table": {"0": "???0", "5": "???5"},
         "value_table_when": [{"field": [[24, 8]], "not_equals": 255}]}
    ]});
    let reg = (5u128 << 64) | (3u128 << 24);
    let rz = (5u128 << 64) | (255u128 << 24);
    assert_eq!(decode_with_variant(&v, reg, None), "AST ???5;");
    assert_eq!(decode_with_variant(&v, rz, None), "AST R5;");
    // Without the clause the table applies to both (the old behaviour).
    let mut u = v.clone();
    u["operands"][0].as_object_mut().unwrap().remove("value_table_when");
    assert_eq!(decode_with_variant(&u, rz, None), "AST ???5;");
}

/// sm_75 `ATOMG_P_R_RURI_R` address operand: R base in its own field [24,8],
/// subs only for the UR and the immediate.
fn ruri_no_base_variant() -> Value {
    json!({"base_name": "ATOMG", "operands": [
        {"kind": "RURI", "bits": [[24, 8]], "bracketed": true, "index": 0,
         "modifier_group": {"start": 70, "len": 1, "role": "dtype_int",
                            "values": {"0": "", "1": ""}},
         "sub_operands": [
            {"kind": "UR", "role": "ur_addr", "bits": [[64, 6]]},
            {"kind": "I", "role": "imm", "bits": [[40, 24]], "imm_signed": true}]}
    ]})
}

#[test]
fn an_address_base_no_sub_operand_holds_prints_unless_rz() {
    let v = ruri_no_base_variant();
    let w = |base: u128, imm: u128| (4u128 << 64) | (imm << 40) | (base << 24);
    // RZ prints nothing.
    assert_eq!(decode_with_variant(&v, w(255, 8), None), "ATOMG [UR4+0x8];");
    assert_eq!(decode_with_variant(&v, w(255, 0), None), "ATOMG [UR4];");
    // Any other base shows (nvdisasm `[R0.U32+UR4+0x8]`); the size is a placeholder.
    assert_eq!(decode_with_variant(&v, w(0, 8), None), "ATOMG [R0.???0+UR4+0x8];");
    assert_eq!(decode_with_variant(&v, w(7, 0) | (1u128 << 70), None), "ATOMG [R7.???1+UR4];");
    // without a group at the operand, the bare register
    let mut u = v.clone();
    u["operands"][0].as_object_mut().unwrap().remove("modifier_group");
    assert_eq!(decode_with_variant(&u, w(0, 8), None), "ATOMG [R0+UR4+0x8];");
}

#[test]
fn an_address_base_a_sub_operand_holds_is_left_to_it() {
    // Controls: an `r_addr` sub, a sub overlapping the own field, and a non-R-led
    // kind get no synthesized term.
    let mut v = ruri_no_base_variant();
    v["operands"][0]["sub_operands"].as_array_mut().unwrap().insert(
        0,
        json!({"kind": "R", "role": "r_addr", "bits": [[24, 8]]}),
    );
    let w = (4u128 << 64) | (3u128 << 24);
    assert_eq!(decode_with_variant(&v, w, None), "ATOMG [R3+UR4];");
    let mut v = ruri_no_base_variant();
    v["operands"][0]["sub_operands"][0]["bits"] = json!([[64, 6], [28, 2]]);
    assert!(!decode_with_variant(&v, w, None).contains("R3"));
    let mut v = ruri_no_base_variant();
    v["operands"][0]["kind"] = json!("URI");
    assert!(!decode_with_variant(&v, w, None).contains("R3"));
}

#[test]
fn modifier_group_emit_when_gates_render_and_decoration() {
    let group = json!({
        "bits": [[60, 1]],
        "values": {"0": "", "1": "B1"},
        "faithful": true,
        "emit_when": [{"field": [[62, 1]], "value_in": [0]}]
    });
    assert_eq!(
        active_group_token(&group, 1u128 << 60).map(|x| x.0),
        Some("B1")
    );
    assert!(active_group_token(&group, (1u128 << 60) | (1u128 << 62)).is_none());

    let operand = json!({"modifier_group": group});
    let variant = json!({});
    assert!(operand_decorated(&operand, &variant, 1u128 << 60));
    assert!(!operand_decorated(
        &operand,
        &variant,
        (1u128 << 60) | (1u128 << 62)
    ));
}

#[test]
fn is_suppressed_mod_value_basic() {
    assert!(is_suppressed_mod_value("INVALID"));
    assert!(is_suppressed_mod_value("INVALID12"));
    assert!(is_suppressed_mod_value("UNKNOWN"));
    assert!(is_suppressed_mod_value("???X"));
    assert!(!is_suppressed_mod_value("F32"));
    assert!(!is_suppressed_mod_value("INVALIDS"));
}

#[test]
fn order_modifiers_per_variant() {
    let order = json!(["B", "A"]);
    let result = order_modifiers(
        "MOV",
        vec!["A".to_string(), "B".to_string()],
        vec![None, None],
        Some(&order),
        None,
    );
    assert_eq!(result, vec!["B".to_string(), "A".to_string()]);
}

#[test]
fn order_modifiers_empty_per_variant_pins_gather_order() {
    // An empty per-variant order outranks the schema table and keeps the gathered
    // tokens (`emit::seal_gather_order`): the flat table cannot order the
    // conversion dtype pair, and `F2F.F64.F32` differs from `F2F.F32.F64`.
    let empty = json!([]);
    let table =
        json!({"F2F": ["F16", "FTZ", "BF16", "F32", "F64", "RM", "RP", "RZ"]});
    let sealed = order_modifiers(
        "F2F",
        vec!["F64".to_string(), "F32".to_string()],
        vec![None, None],
        Some(&empty),
        Some(&table),
    );
    assert_eq!(
        sealed,
        vec!["F64", "F32"],
        "empty per-variant order must short-circuit the schema table"
    );
    // Control: without the seal the flat table re-sorts the pair.
    let resorted = order_modifiers(
        "F2F",
        vec!["F64".to_string(), "F32".to_string()],
        vec![None, None],
        None,
        Some(&table),
    );
    assert_eq!(resorted, vec!["F32", "F64"]);
}

#[test]
fn order_modifiers_field_anchor() {
    // An unranked group token takes its field's slot (LDG: INVALID7 before U8).
    let order = json!(["E", "EF", "EL", "U8"]);
    let group = json!({"values": {"0": "EF", "2": "EL", "7": "INVALID7"}});
    let result = order_modifiers(
        "LDG",
        vec!["E".to_string(), "U8".to_string(), "INVALID7".to_string()],
        vec![None, None, Some((&group, "INVALID7"))],
        Some(&order),
        None,
    );
    assert_eq!(result, vec!["E", "INVALID7", "U8"]);
}

fn brx_like_variant(pred_wins: Value, emit_when: Value) -> Value {
    // BRX shape: gated 4-bit leading predicate, an R operand, a branch target.
    json!({
        "base_name": "BRX",
        "opcode": {"start": 0, "len": 12, "value": 2377},
        "operands": [
            {"kind": "P", "bits": pred_wins, "emit_when": emit_when},
            {"kind": "R", "bits": [[24, 8]]},
            {"kind": "I", "bits": [[16, 8], [34, 48]], "separator": " ",
             "branch_target": {"scale": 4, "offset": 0}}
        ]
    })
}

#[test]
fn emit_when_widened_pred_elides_iff_seven() {
    // [87,4] elides only at raw 7 (PT); 15 prints !PT, which the sentinel
    // heuristic cannot express.
    let v = brx_like_variant(
        json!([[87, 4]]),
        json!([{"field": [[87, 4]], "not_equals": 7}]),
    );
    let base: u128 = 0;
    let put = |p: u128| (base & !(0xfu128 << 87)) | (p << 87);
    assert_eq!(decode_with_variant(&v, put(7), None), "BRX R0 0x0;");
    assert_eq!(decode_with_variant(&v, put(3), None), "BRX P3, R0 0x0;");
    assert_eq!(decode_with_variant(&v, put(15), None), "BRX !PT, R0 0x0;");
    assert_eq!(decode_with_variant(&v, put(10), None), "BRX !P2, R0 0x0;");
}

#[test]
fn emit_when_bit_gated_presence() {
    // Presence gated by one foreign bit (B2R bit 79).
    let v = json!({
        "base_name": "B2R",
        "opcode": {"start": 0, "len": 12, "value": 0x31c},
        "operands": [
            {"kind": "R", "bits": [[16, 8]]},
            {"kind": "I", "bits": [[32, 8]], "imm_signed": false,
             "emit_when": [{"bit": 79, "bit_equals": 1}]}
        ]
    });
    let with = 1u128 << 79;
    assert_eq!(
        decode_with_variant(&v, with | (5u128 << 32), None),
        "B2R R0, 0x5;"
    );
    assert_eq!(decode_with_variant(&v, 5u128 << 32, None), "B2R R0;");
}

#[test]
fn emit_force_when_overrides_emit_when() {
    // emit_force_when wins: force-print even where emit_when would elide.
    let v = json!({
        "base_name": "T",
        "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [
            {"kind": "R", "bits": [[16, 8]]},
            {"kind": "P", "bits": [[87, 3]],
             "emit_when": [{"bit": 79, "bit_equals": 1}],
             "emit_force_when": [{"bit": 80, "bit_equals": 1}]}
        ]
    });
    // emit_when false (bit79=0) but force true (bit80=1) -> prints.
    assert_eq!(
        decode_with_variant(&v, (1u128 << 80) | (3u128 << 87), None),
        "T R0, P3;"
    );
    // neither -> elided.
    assert_eq!(decode_with_variant(&v, 3u128 << 87, None), "T R0;");
}

#[test]
fn decorated_sentinel_prints_only_structural() {
    // nonsentinel at the sentinel: bare RZ elides; RZ.SIGN and RZ + group value
    // print; !PT (glyph) elides.
    let bare = json!({
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [{"kind": "R", "bits": [[16, 8]]},
                     {"kind": "R", "bits": [[24, 8]], "emit": "nonsentinel"}]
    });
    let sent = 0xffu128 << 24;
    assert_eq!(decode_with_variant(&bare, sent, None), "T R0;");

    let decorated = json!({
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [{"kind": "R", "bits": [[16, 8]]},
                     {"kind": "R", "bits": [[24, 8]], "emit": "nonsentinel",
                      "constant_post": ["SIGN"]}]
    });
    assert_eq!(
        decode_with_variant(&decorated, sent, None),
        "T R0, RZ.SIGN;"
    );

    let swizzle = json!({
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [{"kind": "R", "bits": [[16, 8]]},
                     {"kind": "R", "bits": [[24, 8]], "emit": "nonsentinel",
                      "modifier_group": {"start": 60, "len": 1,
                                         "values": {"1": "H0_H0"}}}]
    });
    assert_eq!(
        decode_with_variant(&swizzle, sent | (1u128 << 60), None),
        "T R0, RZ.H0_H0;"
    );

    // cNOT glyph on a sentinel UP: elided (not a structural decoration).
    let glyph = json!({
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [{"kind": "R", "bits": [[16, 8]]},
                     {"kind": "UP", "bits": [[87, 3]], "emit": "nonsentinel",
                      "flags": [{"name": "cNOT", "bit": 90}]}]
    });
    // UP sentinel (7) + cNOT bit set -> the whole operand still elides.
    assert_eq!(
        decode_with_variant(&glyph, (7u128 << 87) | (1u128 << 90), None),
        "T R0;"
    );
}

#[test]
fn derived_operand_value_offset_lockstep() {
    // idesc bank = tmem field + 1 (UTC*MMA), both reading [40,8].
    let v = json!({
        "base_name": "UTCIMMA",
        "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [
            {"kind": "tmem[UR]", "bits": [],
             "sub_operands": [{"kind": "UR", "role": "ur_addr", "bits": [[40, 8]]}]},
            {"kind": "idesc[UR]", "bits": [[40, 8]],
             "sub_operands": [{"kind": "UR", "role": "ur_bank", "bits": [[40, 8]],
                               "value_offset": 1}]}
        ]
    });
    // field 36 -> tmem[UR36], idesc[UR37] (lockstep +1).
    let ic = 36u128 << 40;
    assert_eq!(
        decode_with_variant(&v, ic, None),
        "UTCIMMA tmem[UR36], idesc[UR37];"
    );
    // field 5 -> tmem[UR5], idesc[UR6].
    assert_eq!(
        decode_with_variant(&v, 5u128 << 40, None),
        "UTCIMMA tmem[UR5], idesc[UR6];"
    );
    // sentinel 254/255 saturate to URZ (no wrap past the field).
    assert_eq!(
        decode_with_variant(&v, 255u128 << 40, None),
        "UTCIMMA tmem[URZ], idesc[URZ];"
    );
}

#[test]
fn a_top_level_operand_can_be_derived_from_another_window() {
    // SYNCS_13B2 `.64`: one [32,8] window, the second operand two registers higher.
    let v = json!({
        "base_name": "SYNCS",
        "opcode": {"start": 0, "len": 12, "value": 0x3b2},
        "operands": [
            {"kind": "UR", "bits": [[32, 8]]},
            {"kind": "UR", "bits": [[32, 8]], "value_offset": 2},
        ]
    });
    assert_eq!(decode_with_variant(&v, 6u128 << 32, None), "SYNCS UR6, UR8;");
    assert_eq!(decode_with_variant(&v, 4u128 << 32, None), "SYNCS UR4, UR6;");
    // The sentinel is URZ for BOTH: the offset must not walk off the field.
    assert_eq!(decode_with_variant(&v, 255u128 << 32, None), "SYNCS URZ, URZ;");
    // 254 + 2 saturates rather than wrapping to UR0.
    assert_eq!(decode_with_variant(&v, 254u128 << 32, None), "SYNCS UR254, URZ;");
    // A negative offset is the same rule mirrored.
    let vn = json!({
        "base_name": "SYNCS",
        "opcode": {"start": 0, "len": 12, "value": 0x3b2},
        "operands": [
            {"kind": "UR", "bits": [[32, 8]]},
            {"kind": "UR", "bits": [[32, 8]], "value_offset": -2},
        ]
    });
    assert_eq!(decode_with_variant(&vn, 6u128 << 32, None), "SYNCS UR6, UR4;");
    // And absent/zero must be byte-identical to having no key at all.
    let v0 = json!({
        "base_name": "SYNCS",
        "opcode": {"start": 0, "len": 12, "value": 0x3b2},
        "operands": [{"kind": "UR", "bits": [[32, 8]], "value_offset": 0}],
    });
    let vnone = json!({
        "base_name": "SYNCS",
        "opcode": {"start": 0, "len": 12, "value": 0x3b2},
        "operands": [{"kind": "UR", "bits": [[32, 8]]}],
    });
    assert_eq!(
        decode_with_variant(&v0, 6u128 << 32, None),
        decode_with_variant(&vnone, 6u128 << 32, None)
    );
}

#[test]
fn multiwindow_field_clause() {
    // A `field` clause on a multi-window field (LSB-first).
    let v = json!({
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [
            {"kind": "R", "bits": [[16, 8]]},
            {"kind": "I", "bits": [[24, 8]], "imm_signed": false,
             "emit_when": [{"field": [[32, 4], [40, 4]], "not_equals": 0}]}
        ]
    });
    // both windows zero -> elided.
    assert_eq!(decode_with_variant(&v, 5u128 << 24, None), "T R0;");
    // high window set -> field != 0 -> prints.
    assert_eq!(
        decode_with_variant(&v, (5u128 << 24) | (1u128 << 40), None),
        "T R0, 0x5;"
    );
}

#[test]
fn composite_suboperand_field_conditions_select_shape() {
    let v = json!({
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [{
            "kind": "cx[UR][I]", "bits": [[24, 8]],
            "sub_operands": [
                {"kind": "UR", "role": "bank", "bits": [[24, 8]]},
                {"kind": "I", "role": "addr", "bits": [[38, 16]],
                 "imm_signed": false,
                 "emit_when": [{"field": [[64, 8]], "equals": -1}]},
                {"kind": "R", "role": "r_addr", "bits": [[64, 8]],
                 "emit_when": [{"field": [[64, 8]], "not_equals": -1}]}
            ]
        }]
    });
    assert_eq!(
        decode_with_variant(&v, 255u128 << 64, None),
        "T cx[UR0][0x0];"
    );
    assert_eq!(decode_with_variant(&v, 3u128 << 64, None), "T cx[UR0][R3];");

    let direct = json!({
        "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 1},
        "operands": [{
            "kind": "desc[UR][R]", "direct_address": true,
            "sub_operands": [
                {"kind": "R", "role": "r_addr", "bits": [[24, 8]],
                 "constant_post": ["64"]}
            ]
        }]
    });
    assert_eq!(
        decode_with_variant(&direct, 3u128 << 24, None),
        "T [R3.64];"
    );
}

/// `direct_bank_as_ur`'s three states are reachable from the schema. sm_80 LDG
/// renders `[R+URn]` at b76=0 and nothing at b76=1; silence means always.
#[test]
fn the_direct_form_bank_substitution_obeys_its_measured_law() {
    let variant = |law: Option<Value>| {
        let mut o = json!({
            "kind": "desc[UR][R]", "desc_mode_bit": {"bit": 101, "desc_value": 1},
            "sub_operands": [
                {"kind": "R", "role": "r_addr", "bits": [[24, 8]],
                 "constant_post": ["64"]},
                {"kind": "UR", "role": "ur_bank", "bits": [[32, 6]]}
            ]
        });
        if let Some(l) = law {
            o.as_object_mut().unwrap().insert("direct_bank_as_ur".into(), l);
        }
        json!({
            "base_name": "T", "opcode": {"start": 0, "len": 12, "value": 1},
            "operands": [o]
        })
    };
    let direct = 3u128 << 24 | 4u128 << 32; // R3.64, bank UR4, b101=0
    let desc = direct | 1u128 << 101;
    let gated = direct | 1u128 << 76;

    // Silence: today's unconditional substitution, on every direct plane.
    let v = variant(None);
    assert_eq!(decode_with_variant(&v, direct, None), "T [R3.64+UR4];");
    assert_eq!(decode_with_variant(&v, gated, None), "T [R3.64+UR4];");
    assert_eq!(decode_with_variant(&v, desc, None), "T desc[UR4][R3.64];");

    // `false`: never — the desc form is untouched, only the direct one.
    let v = variant(Some(json!(false)));
    assert_eq!(decode_with_variant(&v, direct, None), "T [R3.64];");
    assert_eq!(decode_with_variant(&v, desc, None), "T desc[UR4][R3.64];");

    // `true`: the default, stated.
    let v = variant(Some(json!(true)));
    assert_eq!(decode_with_variant(&v, direct, None), "T [R3.64+UR4];");

    // A clause list is read with the schema's own `when` vocabulary, so
    // one bit can hold the two direct planes apart.
    let v = variant(Some(json!([{"bit": 76, "bit_equals": 1}])));
    assert_eq!(decode_with_variant(&v, direct, None), "T [R3.64];");
    assert_eq!(decode_with_variant(&v, gated, None), "T [R3.64+UR4];");
    assert_eq!(decode_with_variant(&v, desc, None), "T desc[UR4][R3.64];");
}

#[test]
fn bf16_tokens_follow_nvdisasm_13_5() {
    // One format group holding each token at value 1; bit 84 selects it.
    let with = |tok: &str| {
        json!({"modifier_groups": [{"bits": [[84, 1]], "faithful": true, "values": {"1": tok}}]})
    };
    let on = 1u128 << 84;
    for tok in ["BF16", "S8.BF16.CEIL", "EX2.BF16x2", "???6.BF16", "BF16_V2", "BF16_V2.OOB.RELU"] {
        assert!(is_bf16(&with(tok), on), "{tok} reads bf16");
        assert!(!is_bf16(&with(tok), 0), "{tok} inactive");
    }
    // Tokens naming both 16-bit formats read f16 (HMUL2's mixed forms, UF2F.BF16.F16).
    for tok in ["F16", "EX2.F16x2", "BF16x2.BF16x2.F16x2", "F16x2.F16x2.BF16x2", "BF16.F16", "BF16X", "XBF16"] {
        assert!(!is_bf16(&with(tok), on), "{tok} reads f16");
    }
    // A conversion's source format is named last. nvdisasm 13.5 reads sm_103a word
    // 000000000040ca103cc5486dd9000904 as `F2F.F16.BF16.RZ R0, 242688`, bf16.
    for tok in ["F16.BF16", "FTZ.F16.BF16.RZ"] {
        assert!(is_bf16(&with(tok), on), "{tok} reads bf16");
    }
    // The flag and conditional-modifier carriers take both spellings too.
    let flag = json!({"flags": [{"name": "BF16", "bit": 90}]});
    assert!(is_bf16(&flag, 1u128 << 90) && !is_bf16(&flag, 0));
    let cond = json!({"conditional_modifiers": [{"token": "BF16_V2", "when": [{"bit": 85, "bit_equals": 1}]}]});
    assert!(is_bf16(&cond, 1u128 << 85) && !is_bf16(&cond, 0));
}

#[test]
fn bf16_is_decided_over_every_active_carrier() {
    // The same UF2F.BF16.F16 split into a destination and a
    // source group. nvdisasm 13.5 reads word 000fc2000810200000003c010001785b
    // (sm_120a) as `UF2F.BF16.F16 UR1, 1.0009765625`, f16, as for one group.
    let split = json!({"base_name": "UF2F", "modifier_groups": [
        {"bits": [[75, 3]], "faithful": true, "values": {"4": "BF16"}},
        {"bits": [[84, 3]], "faithful": true, "values": {"1": "F16"}}],
        "operands": [{"kind": "UR", "bits": [[16, 8]]}, {"kind": "FI", "bits": [[32, 16]]}]});
    let ic = 0x000fc2000810200000003c010001785bu128;
    assert!(!is_bf16(&split, ic));
    assert_eq!(decode_with_variant(&split, ic, None), "UF2F.BF16.F16 UR1, 1.0009765625;");
    // Without the active F16 source, the BF16 group alone reads bf16.
    assert!(is_bf16(&split, ic & !(7u128 << 84)));
    // The same split the other way round, F16 from BF16, reads its BF16 source.
    let swapped = json!({"base_name": "UF2F", "modifier_groups": [
        {"bits": [[75, 3]], "faithful": true, "values": {"1": "F16"}},
        {"bits": [[84, 3]], "faithful": true, "values": {"4": "BF16"}}]});
    assert!(is_bf16(&swapped, (1u128 << 75) | (4u128 << 84)));
    // An active F16 flag silences a BF16 group too, and BF16_V2 wins over any F16.
    let group = |tok: &str| json!({"bits": [[84, 1]], "faithful": true, "values": {"1": tok}});
    let f16_flag = json!({"flags": [{"name": "F16", "bit": 90}], "modifier_groups": [group("BF16")]});
    assert!(is_bf16(&f16_flag, 1u128 << 84) && !is_bf16(&f16_flag, (1u128 << 84) | (1u128 << 90)));
    let v2 = json!({"flags": [{"name": "F16", "bit": 90}], "modifier_groups": [group("BF16_V2")]});
    assert!(is_bf16(&v2, (1u128 << 84) | (1u128 << 90)));
}

#[test]
fn inactive_bf16_carriers_do_not_count() {
    let on = (1u128 << 84) | (1u128 << 90);
    // A flag the schema marks ignored, and one whose `when_bit_clear` fails.
    let ignored = json!({"flags": [{"name": "BF16", "bit": 90, "status": "ignored"}]});
    assert!(!is_bf16(&ignored, on));
    let gated = json!({"flags": [{"name": "BF16", "bit": 90, "when_bit_clear": 78}]});
    assert!(is_bf16(&gated, on) && !is_bf16(&gated, on | (1u128 << 78)));
    // A conditional modifier whose `when` is false.
    let cond = json!({"conditional_modifiers": [{"token": "S8.BF16", "when": [{"bit": 85, "bit_equals": 1}]}]});
    assert!(is_bf16(&cond, 1u128 << 85) && !is_bf16(&cond, 0));
    // A group value that `emit_when` suppresses.
    let emit = json!({"modifier_groups": [{"bits": [[84, 1]], "faithful": true, "values": {"1": "BF16"},
                                           "emit_when": [{"bit": 70, "bit_equals": 1}]}]});
    assert!(is_bf16(&emit, on | (1u128 << 70)) && !is_bf16(&emit, on));
}

#[test]
fn unsigned_branch_target_arithmetic_is_u128() {
    // A 128-bit unsigned target keeps its offset, and a 127-bit
    // one its scale, where an i128 detour dropped or saturated them.
    let t = |bits: Value, scale: i64, offset: i64| json!({"base_name": "T", "operands": [
        {"kind": "I", "bits": bits, "imm_signed": false,
         "branch_target": {"scale": scale, "offset": offset}}]});
    assert_eq!(
        decode_with_variant(&t(json!([[0, 128]]), 1, 16), 1u128 << 127, None),
        "T 0x80000000000000000000000000000010;"
    );
    assert_eq!(
        decode_with_variant(&t(json!([[0, 127]]), 2, 0), 1u128 << 126, None),
        "T 0x80000000000000000000000000000000;"
    );
    // A target outside u128 prints the raw field, on purpose (no schema has one).
    assert_eq!(
        decode_with_variant(&t(json!([[0, 128]]), 1, 16), u128::MAX, None),
        format!("T 0x{:x};", u128::MAX)
    );
    // Without `imm_signed: false` a branch target stays a signed displacement.
    let signed = json!({"base_name": "T", "operands": [
        {"kind": "I", "bits": [[0, 8]], "branch_target": {"scale": 4, "offset": 0}}]});
    assert_eq!(decode_with_variant(&signed, 0xf8, None), "T -0x20;");
}
