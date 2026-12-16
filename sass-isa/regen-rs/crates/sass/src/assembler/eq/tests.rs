use super::*;
use crate::parser::parse_legacy;

/// Swapping two tokens that two head groups can both write is a different
/// instruction the multiset cannot see (sm_100a `QMUL4_027C`, 4 ASM_ROUNDTRIP_FAIL rows).
#[test]
fn ambiguous_head_tokens_are_compared_in_order() {
    let want = parse_legacy(
        "QMUL4.E4M3x4.E2M1x4.E4M3x4.SATFINITE R20, R20.N6420, R10.B1").unwrap();
    let swapped = parse_legacy(
        "QMUL4.E4M3x4.E4M3x4.E2M1x4.SATFINITE R20, R20.N6420, R10.B1").unwrap();
    let ambig = vec!["E2M1x4".to_string(), "E4M3x4".to_string(),
                     "E5M2x4".to_string()];
    let v = serde_json::json!({});
    // Same multiset...
    assert_eq!(all_tokens(&want), all_tokens(&swapped));
    assert!(inst_eq(&want, &swapped, true));
    // ...but the ordered ambiguous subsequence refuses it.
    assert!(!inst_eq_at_ic(&want, &swapped, true, &v, 0, &ambig));
    assert!(inst_eq_at_ic(&want, &want, true, &v, 0, &ambig));
    // Non-ambiguous tokens (SATFINITE) stay order-free.
    let moved = parse_legacy(
        "QMUL4.SATFINITE.E4M3x4.E2M1x4.E4M3x4 R20, R20.N6420, R10.B1").unwrap();
    assert!(inst_eq_at_ic(&want, &moved, true, &v, 0, &ambig));
    // Lenient comparisons never consult it.
    assert!(inst_eq_at_ic(&want, &swapped, false, &v, 0, &ambig));
}

/// A dropped operand must be a null register: sm_103a's `???255` placeholder
/// reading of `TLD.LZ` was accepted as an elision.
#[test]
fn only_a_null_register_may_be_left_out() {
    let req = parse_legacy("TLD.LZ R4, R17, UR6, 1D, 0x3").unwrap();
    let ph = parse_legacy("TLD.LZ R4, R17, ???255, UR6, 1D, 0x3").unwrap();
    let rz = parse_legacy("TLD.LZ R4, R17, RZ, UR6, 1D, 0x3").unwrap();
    for (dec, ok) in [(&ph, false), (&rz, true)] {
        let drop = align_elided(&dec.ops, &req.ops).expect("aligns");
        assert_eq!(drop, vec![2]);
        assert_eq!(elision_unclaimed(&dec.ops, &req.ops, &drop, &|_| false), ok);
    }
    for (t, null) in [("RZ", true), ("URZ", true), ("PT", true), ("UPT", true), ("SRZ", true),
                      ("R0", false), ("P0", false), ("???7", false), ("UR63", false)] {
        let n = parse_legacy(&format!("MOV R1, {t}")).unwrap();
        assert_eq!(is_null_reg(&n.ops[1]), null, "{t}");
    }
}

#[test]
fn norm_pred_pt_is_none() {
    assert_eq!(norm_pred(&Some("@P7".into())), None);
    assert_eq!(norm_pred(&Some("@UP7".into())), None);
    assert_eq!(norm_pred(&Some("@!P7".into())), Some("@!P7".into()));
    assert_eq!(norm_pred(&Some("@P3".into())), Some("@P3".into()));
    assert_eq!(norm_pred(&None), None);
}

#[test]
fn all_tokens_double_counts_dtypes() {
    let p = parse_legacy("IMAD.WIDE.U32 R2, R4.reuse, R6, R8").unwrap();
    let c = all_tokens(&p);
    assert_eq!(c.get("WIDE"), 1);
    assert_eq!(c.get("U32"), 2);
    assert_eq!(c.get("reuse"), 1);
}

#[test]
fn float_suffixes_are_modifiers_not_part_of_the_numeric_value() {
    let a = parse_legacy("T R2, 1.e5.H1.B1").unwrap();
    let b = parse_legacy("T R2, 100000.B1.H1").unwrap();
    let plain = parse_legacy("T R2, 100000").unwrap();
    assert!(inst_eq(&a, &b, true));
    assert!(inst_eq(&a, &plain, false));
    assert!(!inst_eq(&a, &plain, true));
    let tokens = all_tokens(&a);
    assert_eq!(tokens.get("H1"), 1);
    assert_eq!(tokens.get("B1"), 1);
    assert_eq!(tokens.get("e5"), 0);
    assert_eq!(node_mods(&parse_legacy("T R2, 1.5").unwrap().ops[1]).len(), 0);
}

#[test]
fn inst_eq_pred_and_struct() {
    let a = parse_legacy("@P7 FADD R0, R1, R2").unwrap();
    let b = parse_legacy("FADD R0, R1, R2").unwrap();
    assert!(inst_eq(&a, &b, true));
    let c = parse_legacy("FADD R0, R1, -R2").unwrap();
    assert!(inst_eq(&b, &c, false));
    assert!(!inst_eq(&b, &c, true));
}

#[test]
fn struct_eq_desc_vs_idesc() {
    let d = parse_legacy("LD.E R0, desc[UR4][R2.64]").unwrap();
    let g = parse_legacy("LD.E R0, gdesc[UR4][R2.64]").unwrap();
    assert!(!struct_eq(&d.ops[1], &g.ops[1], false)); // g differs, same type
    let i = parse_legacy("UTCHMMA idesc[UR4], UP0").unwrap();
    assert!(!struct_eq(&d.ops[1], &i.ops[0], false)); // different class
}

#[test]
fn struct_eq_preserves_opaque_raw_provenance() {
    let raw = parse_legacy("X D:0x2").unwrap();
    let semantic = parse_legacy("X 2D").unwrap();
    assert!(!struct_eq(&raw.ops[0], &semantic.ops[0], false));
    assert!(!struct_eq(&raw.ops[0], &semantic.ops[0], true));
    assert!(struct_eq(&raw.ops[0], &raw.ops[0], true));
    assert!(struct_eq(&semantic.ops[0], &semantic.ops[0], true));
}

#[test]
fn explicit_unsigned_immediate_accepts_exact_twos_complement_alias_only() {
    let unsigned = serde_json::json!({
        "operands": [{
            "kind": "I",
            "bits": [[32, 16]],
            "imm_signed": false
        }]
    });
    let signed = serde_json::json!({
        "operands": [{
            "kind": "I",
            "bits": [[32, 16]],
            "imm_signed": true
        }]
    });
    let unspecified = serde_json::json!({
        "operands": [{"kind": "I", "bits": [[32, 16]]}]
    });
    let positive = parse_legacy("PMTRIG 0xffff").unwrap();
    let negative = parse_legacy("PMTRIG -0x1").unwrap();
    let ic = 0xffff_u128 << 32;

    assert!(!inst_eq(&positive, &negative, false));
    assert!(!inst_eq(&positive, &negative, true));
    assert!(inst_eq_at_ic(&positive, &negative, false, &unsigned, ic, &[]));
    assert!(inst_eq_at_ic(&positive, &negative, true, &unsigned, ic, &[]));

    // Signed and unspecified immediates keep textual signedness.
    assert!(!inst_eq_at_ic(&positive, &negative, true, &signed, ic, &[]));
    assert!(!inst_eq_at_ic(&positive, &negative, true, &unspecified, ic, &[]));
    assert!(!inst_eq_at_ic(
        &positive,
        &negative,
        true,
        &unsigned,
        0xfffe_u128 << 32,
        &[]
    ));
}

#[test]
fn unsigned_alias_is_bound_to_its_exact_operand_slot() {
    let mixed = serde_json::json!({
        "operands": [
            {"kind": "I", "bits": [[16, 16]], "imm_signed": true},
            {"kind": "I", "bits": [[32, 16]], "imm_signed": false}
        ]
    });

    // The unsigned second field must not authorize the signed first one.
    let signed_negative = parse_legacy("MIX -0x1, 0xffff").unwrap();
    let signed_unsigned = parse_legacy("MIX 0xffff, 0xffff").unwrap();
    let both_ffff = (0xffff_u128 << 16) | (0xffff_u128 << 32);
    assert!(!inst_eq_at_ic(
        &signed_negative,
        &signed_unsigned,
        true,
        &mixed,
        both_ffff,
        &[]
    ));

    // The alias stays valid at the unsigned slot.
    let unsigned_negative = parse_legacy("MIX 0x1, -0x1").unwrap();
    let unsigned_positive = parse_legacy("MIX 0x1, 0xffff").unwrap();
    let unsigned_ffff = (1_u128 << 16) | (0xffff_u128 << 32);
    assert!(inst_eq_at_ic(
        &unsigned_negative,
        &unsigned_positive,
        true,
        &mixed,
        unsigned_ffff,
        &[]
    ));
}

/// `elided_eq` with every slot at its all-ones sentinel, so only the alignment decides.
fn elided(decoded: &str, request: &str, unbound: &[usize]) -> bool {
    let d = parse_legacy(decoded).unwrap();
    let r = parse_legacy(request).unwrap();
    let ops: Vec<Value> = (0..d.ops.len())
        .map(|i| serde_json::json!({"kind": "R", "bits": [[8 * i, 8]]}))
        .collect();
    let v = serde_json::json!({ "operands": ops });
    elided_eq(&v, unbound, u128::MAX, &d, &r, true, &[])
}

/// Each decode was returned for the request when a skipped slot let a written
/// operand bind a later slot of its own file.
#[test]
fn an_omitted_null_is_one_no_request_operand_could_fill() {
    let accepted = [
        // sm_120a / sm_100a: UR59 became source A.
        (
            "UIADD3.X URZ, UPT, UPT, UR59, URZ, URZ, UP0, !UPT",
            "UIADD3.X UR59, UP0, !UPT",
            &[0usize, 1, 2, 4, 5][..],
        ),
        // sm_90a, the same text
        ("UIADD3.X URZ, UR59, URZ, URZ, UP0, !UPT", "UIADD3.X UR59, UP0, !UPT", &[0, 2, 3]),
        // sm_103a: the RZ destination dropped, R7 bound as a source.
        ("TLD4.R RZ, R7, R6, UR4, 2D, 0x1", "TLD4.R R7, R6, UR4, 2D, 0x1", &[0]),
        // sm_80: the same, with the address register elided too.
        (
            "TLD4.R.AOFFI RZ, R7, R6, R0, URZ, 0x0, 2D, 0x1",
            "TLD4.R.AOFFI R7, R6, R0, 0x0, 2D, 0x1",
            &[0, 4],
        ),
        // The census's other destinations.
        ("IMAD.MOV RZ, R37, RZ, -R11", "IMAD.MOV R37, RZ, -R11", &[0]),
        (
            "LOP3.LUT P3, RZ, R39.reuse, 0x2000, RZ, 0xc0, !PT",
            "LOP3.LUT P3, R39.reuse, 0x2000, RZ, 0xc0, !PT",
            &[1],
        ),
        ("ISETP.NE.OR.EX PT, P0, RZ, RZ, !P0, P1", "ISETP.NE.OR.EX P0, !P0, P1", &[0, 2, 3]),
        ("ULEA.HI URZ, UR13, UR42, UR42, 0x1", "ULEA.HI UR13, UR42, UR42, 0x1", &[0]),
        ("PLOP3.LUT PT, P6, P6, P2, PT, 0xf8, 0x8f", "PLOP3.LUT P6, P6, P2, PT, 0xf8, 0x8f", &[0]),
        // The census's other classes: the operand after the dropped destination is unprefixed.
        ("IMAD.X RZ, R5, URZ, ~R5, P0", "IMAD.X R5, ~R5, P0", &[0, 2]),
        ("PLOP3.LUT PT, P3, P3, P2, P1, 0x80, 0x0", "PLOP3.LUT P3, P3, P2, P1, 0x80, 0x0", &[0]),
        (
            "IADD3.X RZ, PT, PT, R21, RZ, RZ, P4, !PT",
            "IADD3.X R21, P4, !PT",
            &[0, 1, 2, 4, 5],
        ),
        // A P0 never skips a PT slot, an R3 never skips an RZ source.
        ("IADD3 R0, PT, P0, R1, R2, R3", "IADD3 R0, P0, R1, R2, R3", &[1]),
        ("IMAD R0, R1, RZ, R3", "IMAD R0, R1, R3", &[2]),
    ]
    .into_iter()
    .filter(|(d, r, u)| elided(d, r, u))
    .map(|(d, r, _)| format!("{r:?} read as {d:?}"))
    .collect::<Vec<_>>();
    assert!(accepted.is_empty(), "accepted:\n{}", accepted.join("\n"));
}

/// Only a plain register can render an unbound plain slot: `STS RZ` returned
/// `STS [RZ], RZ` on every arch.
#[test]
fn only_a_plain_register_can_be_left_out() {
    let accepted = [
        ("STS [RZ], RZ", "STS RZ", &[1usize][..]),
        ("SYNCS.EXCH.64 URZ, [URZ], UR12", "SYNCS.EXCH.64 URZ, UR12", &[0]),
        // Negated, suffixed and immediate operands are no nulls.
        ("IADD3.X R0, R1, R2, R3, !PT", "IADD3.X R0, R1, R2, R3", &[4]),
        ("IADD3 R0, R1, R2, RZ.reuse", "IADD3 R0, R1, R2", &[3]),
        ("IADD3 R0, R1, R2, 0x0", "IADD3 R0, R1, R2", &[3]),
    ]
    .into_iter()
    .filter(|(d, r, u)| elided(d, r, u))
    .map(|(d, r, _)| format!("{r:?} read as {d:?}"))
    .collect::<Vec<_>>();
    assert!(accepted.is_empty(), "accepted:\n{}", accepted.join("\n"));
}

/// A negated predicate claims no null in front: `VOTE.ANY R7, !P0` keeps
/// `VOTE.ANY R7, PT, !P0`.
#[test]
fn a_negated_predicate_claims_no_null_destination() {
    let refused = [
        ("VOTE.ANY R7, PT, !P0", "VOTE.ANY R7, !P0", &[1usize][..]),
        ("VOTE.ANY R69, PT, !P4", "VOTE.ANY R69, !P4", &[1]),
        // The census's other classes a negated operand frees, each the compiler's word.
        ("ISETP.NE.OR.EX P0, PT, RZ, RZ, !P0, P1", "ISETP.NE.OR.EX P0, !P0, P1", &[1, 2, 3]),
        (
            "UISETP.EQ.U32.OR.EX UP0, UPT, URZ, URZ, !UP1, UP0",
            "UISETP.EQ.U32.OR.EX UP0, !UP1, UP0",
            &[1, 2, 3],
        ),
        ("PLOP3.LUT P6, PT, !P4, !PT, !P6, 0x5f, 0x0", "PLOP3.LUT P6, !P4, !PT, !P6, 0x5f, 0x0", &[1]),
        (
            "UPLOP3.LUT UP0, UPT, !UP1, !UPT, !UP0, 0x5f, 0x0",
            "UPLOP3.LUT UP0, !UP1, !UPT, !UP0, 0x5f, 0x0",
            &[1],
        ),
    ]
    .into_iter()
    .filter(|(d, r, u)| !elided(d, r, u))
    .map(|(d, r, _)| format!("{r:?} for {d:?}"))
    .collect::<Vec<_>>();
    assert!(refused.is_empty(), "refused:\n{}", refused.join("\n"));
}

/// `elided_eq` over slots that are the decode's own operands at their sentinel;
/// slots in `bang` take `!`.
fn elided_slots(decoded: &str, request: &str, unbound: &[usize], bang: &[usize]) -> bool {
    elided_slots_hidden(decoded, request, unbound, bang, false)
}

/// `elided_slots`, plus optionally an unbound `!`-taking P slot that does not
/// render on this word.
fn elided_slots_hidden(
    decoded: &str,
    request: &str,
    unbound: &[usize],
    bang: &[usize],
    hidden: bool,
) -> bool {
    let d = parse_legacy(decoded).unwrap();
    let r = parse_legacy(request).unwrap();
    let mut unbound = unbound.to_vec();
    let mut ops: Vec<Value> = d
        .ops
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let kind = match n {
                LNode::Reg { reg_type, .. } => reg_type.as_str(),
                _ => "I",
            };
            let flags: Vec<Value> = if bang.contains(&i) {
                vec![serde_json::json!({"bit": 120, "name": "cNOT"})]
            } else {
                vec![]
            };
            serde_json::json!({"kind": kind, "bits": [[8 * i, 8]], "flags": flags})
        })
        .collect();
    if hidden {
        unbound.push(ops.len());
        ops.push(serde_json::json!({
            "kind": "P", "bits": [[8 * ops.len(), 3]],
            "flags": [{"bit": 121, "name": "cNOT"}],
            "emit_when": [{"bit": 127, "bit_equals": 0}],
        }));
    }
    let v = serde_json::json!({ "operands": ops });
    elided_eq(&v, &unbound, u128::MAX, &d, &r, true, &[])
}

/// A `!`-taking slot that does not render cannot block the `!`: sm_120a
/// `ISETP.NE.OR P0, !P1` reads as `ISETP.NE.OR P0, PT, RZ, RZ, !P1`.
#[test]
fn a_slot_that_does_not_render_is_not_the_null_left_out() {
    assert!(elided_slots_hidden(
        "ISETP.NE.OR P0, PT, RZ, RZ, !P1",
        "ISETP.NE.OR P0, !P1",
        &[1, 2, 3],
        &[4],
        true,
    ));
    assert!(elided_slots_hidden("VOTE.ANY R7, PT, !P0", "VOTE.ANY R7, !P0", &[1], &[2], true));
}

/// `!` frees only a null no `!` could fill and the text cannot place. Each decode
/// is what the `!` rule alone returned on sm_120a, moving `!P1` or the written PT
/// into another slot (`PLOP3.LUT P0, P2, !P1, PT`, `PLOP3.LUT P0, PT, !P1, PT`).
#[test]
fn a_negated_predicate_frees_only_a_null_it_cannot_fill() {
    let accepted = [
        (
            "PLOP3.LUT P0, P2, PT, !P1, PT, 0x80, 0x0",
            "PLOP3.LUT P0, P2, !P1, PT, 0x80, 0x0",
            &[2usize][..],
        ),
        ("PLOP3.LUT P0, PT, PT, !P1, PT, 0x80, 0x0", "PLOP3.LUT P0, PT, !P1, PT, 0x80, 0x0", &[1]),
    ]
    .into_iter()
    .filter(|(d, r, u)| elided_slots(d, r, u, &[2, 3, 4]))
    .map(|(d, r, _)| format!("{r:?} read as {d:?}"))
    .collect::<Vec<_>>();
    assert!(accepted.is_empty(), "accepted:\n{}", accepted.join("\n"));
    // The destinations it does free.
    let refused = [
        ("VOTE.ANY R7, PT, !P0", "VOTE.ANY R7, !P0", &[1usize][..], &[2usize][..]),
        ("ISETP.NE.OR.EX P0, PT, RZ, RZ, !P0, P1", "ISETP.NE.OR.EX P0, !P0, P1", &[1, 2, 3], &[4, 5]),
        ("PLOP3.LUT P6, PT, !P4, !PT, !P6, 0x5f, 0x0", "PLOP3.LUT P6, !P4, !PT, !P6, 0x5f, 0x0", &[1], &[2, 3, 4]),
        (
            "UPLOP3.LUT UP0, UPT, !UP1, !UPT, !UP0, 0x5f, 0x0",
            "UPLOP3.LUT UP0, !UP1, !UPT, !UP0, 0x5f, 0x0",
            &[1],
            &[2, 3, 4],
        ),
    ]
    .into_iter()
    .filter(|(d, r, u, b)| !elided_slots(d, r, u, b))
    .map(|(d, r, _, _)| format!("{r:?} for {d:?}"))
    .collect::<Vec<_>>();
    assert!(refused.is_empty(), "refused:\n{}", refused.join("\n"));
}

/// Only `!` frees a null: a null source in front of `-R2`, `~R5` or `|R2|` may be
/// the slot meant (163 `IMAD.X` census spellings differed).
#[test]
fn only_a_negated_predicate_passes_a_null_of_its_file() {
    let accepted = [
        ("IMAD.X R4, RZ, URZ, ~R6, P0", "IMAD.X R4, ~R6, P0", &[1usize, 2][..]),
        ("IMAD.MOV R7, RZ, RZ, -R211", "IMAD.MOV R7, RZ, -R211", &[2]),
        ("FADD R0, RZ, |R2|", "FADD R0, |R2|", &[1]),
    ]
    .into_iter()
    .filter(|(d, r, u)| elided(d, r, u))
    .map(|(d, r, _)| format!("{r:?} read as {d:?}"))
    .collect::<Vec<_>>();
    assert!(accepted.is_empty(), "accepted:\n{}", accepted.join("\n"));
}

/// Positive controls: a null in front of another file's operand, or after the
/// request's last operand, stays elidable (a carry pair among them).
#[test]
fn a_null_before_another_register_file_or_the_end_stays_elidable() {
    let refused = [
        ("IADD3 R4, PT, PT, R2, R3, RZ", "IADD3 R4, R2, R3, RZ", &[1usize, 2][..]),
        ("IADD3 R4, PT, PT, R2, 0x10, RZ", "IADD3 R4, R2, 0x10, RZ", &[1, 2]),
        ("IADD3 R0, PT, PT, R1, R2, R3", "IADD3 R0, R1, R2, R3", &[1, 2]),
        ("IADD3 R0, PT, PT, -R2, -0x4, RZ", "IADD3 R0, -R2, -0x4, RZ", &[1, 2]),
        ("ISETP.GE.AND P0, PT, R5, UR5, PT", "ISETP.GE.AND P0, R5, UR5", &[1, 4]),
        ("UIADD3 UR4, UPT, UPT, UR5, UR6, URZ", "UIADD3 UR4, UR5, UR6, URZ", &[1, 2]),
        // The request's own PT fills the first carry slot.
        ("IADD3 R0, PT, PT, R1, R2, R3", "IADD3 R0, PT, R1, R2, R3", &[2]),
        ("IADD3 R0, P0, PT, R1, R2, R3", "IADD3 R0, P0, R1, R2, R3", &[2]),
        // The request is exhausted.
        ("IMAD R0, R1, R3, RZ", "IMAD R0, R1, R3", &[3]),
        // In front of an immediate and a bracket.
        ("IMAD R0, RZ, 0x10, R3", "IMAD R0, 0x10, R3", &[1]),
        ("LDG.E R2, PT, [R4.64]", "LDG.E R2, [R4.64]", &[1]),
        // R7 and R6 take the first two R slots; the third, before UR4, stays RZ.
        ("TLD4.R R7, R6, RZ, UR4, 2D, 0x1", "TLD4.R R7, R6, UR4, 2D, 0x1", &[2]),
        // The in-order readings of the census's moved spellings.
        ("ULEA.HI UR13, UR42, UR42, URZ, 0x1", "ULEA.HI UR13, UR42, UR42, 0x1", &[3]),
        ("PLOP3.LUT P6, P6, P2, PT, PT, 0xf8, 0x8f", "PLOP3.LUT P6, P6, P2, PT, 0xf8, 0x8f", &[4]),
    ]
    .into_iter()
    .filter(|(d, r, u)| !elided(d, r, u))
    .map(|(d, r, _)| format!("{r:?} for {d:?}"))
    .collect::<Vec<_>>();
    assert!(refused.is_empty(), "refused:\n{}", refused.join("\n"));
}
