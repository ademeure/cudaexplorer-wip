use super::*;
use serde_json::json;

/// `direct_bank_as_ur` is written from the text shape, like `desc_mode_bit`.
#[test]
fn the_direct_bank_gate_is_written_from_the_bracket_contents() {
    use crate::parser::parse_legacy;
    let op = json!({
        "kind": "desc[UR][R]", "desc_mode_bit": {"bit": 101, "desc_value": 1},
        "direct_bank_as_ur": [{"bit": 76, "bit_equals": 1}],
        "sub_operands": [
            {"kind": "R", "role": "r_addr", "bits": [[24, 8]], "constant_post": ["64"]},
            {"kind": "UR", "role": "ur_bank", "bits": [[32, 6]]}
        ]
    });
    // The gate bit is the operand's, so `when_fill` leaves it alone.
    assert_eq!(desc_mode_mask(&op), (1u128 << 101) | (1u128 << 76));
    assert_eq!(direct_bank_gate(&op), Some((76, 1)));

    let enc = |text: &str| {
        let inst = parse_legacy(text).unwrap();
        let mut fs = Vec::new();
        let mut why = Vec::new();
        encode_operand(0, &op, &inst.ops[1], &mut fs, &mut why, 0).unwrap()
    };
    // direct WITH an in-bracket UR -> the gate holds, desc mode clear
    let with = enc("T R0, [R3.64+UR4]");
    assert_eq!((with >> 76) & 1, 1);
    assert_eq!((with >> 101) & 1, 0);
    assert_eq!((with >> 32) & 0x3f, 4);
    // direct WITHOUT one -> the same gate is written the other way
    let without = enc("T R0, [R3.64]");
    assert_eq!((without >> 76) & 1, 0);
    assert_eq!((without >> 101) & 1, 0);
    // Desc form: the bank is the wrapper, so the gate is written not-as-UR (bit 76
    // = 0 for this fixture's `bit_equals: 1`). Checked again from a word seeded the
    // other way, since a zero start would pass even if nothing was written.
    let desc = enc("T R0, desc[UR4][R3.64]");
    assert_eq!((desc >> 101) & 1, 1);
    assert_eq!((desc >> 32) & 0x3f, 4);
    assert_eq!((desc >> 76) & 1, 0);
    let desc_seeded = {
        let inst = parse_legacy("T R0, desc[UR4][R3.64]").unwrap();
        let mut fs = Vec::new();
        let mut why = Vec::new();
        encode_operand(1u128 << 76, &op, &inst.ops[1], &mut fs, &mut why, 0).unwrap()
    };
    assert_eq!((desc_seeded >> 76) & 1, 0, "the desc arm must WRITE the gate");

    // No law: no gate, and `desc_mode_mask` is the mode bit alone.
    let mut plain = op.clone();
    plain.as_object_mut().unwrap().remove("direct_bank_as_ur");
    assert_eq!(direct_bank_gate(&plain), None);
    assert_eq!(desc_mode_mask(&plain), 1u128 << 101);
    // a multi-clause law owns no single bit either
    let mut multi = op.clone();
    multi.as_object_mut().unwrap().insert(
        "direct_bank_as_ur".into(),
        json!([{"bit": 76, "bit_equals": 1}, {"bit": 90, "bit_equals": 1}]),
    );
    assert_eq!(direct_bank_gate(&multi), None);
}

/// sm_103a `ATOMG_19A3`'s two same-window `r_addr` twins.
fn selector_twin_operand() -> Value {
    json!({
        "kind": "desc[UR][R]",
        "desc_mode_bit": {"bit": 101, "desc_value": 1},
        "sub_operands": [
            {"kind": "R", "role": "r_addr", "bits": [[24, 8]],
             "constant_post": ["U32"], "emit_bit_clear": 83},
            {"kind": "R", "role": "r_addr", "bits": [[24, 8]],
             "constant_post": ["64"], "emit_bit_set": 83},
            {"kind": "UR", "role": "ur_bank", "bits": [[64, 8]]}
        ]
    })
}

fn reg_atom(text: &str) -> LNode {
    use crate::parser::parse_legacy;
    let inst = parse_legacy(text).unwrap();
    atoms(&inst.ops[1])
        .into_iter()
        .find(|n| matches!(n, LNode::Reg { reg_type, .. } if reg_type == "R"))
        .expect("an R atom")
        .clone()
}

/// The tier discriminates twins on the sub's own `constant_post` only:
/// `desc[UR][R.X.64]` must pick the `.64` twin even though neither places `.X`.
#[test]
fn sub_render_score_keeps_only_the_constant_post_leg() {
    let op = selector_twin_operand();
    let subs = op["sub_operands"].as_array().unwrap();
    let a = reg_atom("T R0, desc[UR3][R4.X.64]");
    assert_eq!(sub_render_score(&subs[0], &a), None, "U32 is not spelled");
    assert_eq!(
        sub_render_score(&subs[1], &a),
        Some(1),
        ".64 IS spelled; .X is some other writer's problem"
    );
    assert!(sub_render_rank(&subs[1], &a) > sub_render_rank(&subs[0], &a));
    // A dotted entry is split before matching.
    let dotted = json!({"kind": "R", "bits": [[24, 8]], "constant_post": ["X.64"]});
    assert_eq!(sub_render_score(&dotted, &a), Some(2));
    let dotted_miss = json!({"kind": "R", "bits": [[24, 8]], "constant_post": ["X.U32"]});
    assert_eq!(sub_render_score(&dotted_miss, &a), None);
    // No `constant_post` renders any atom verbatim, but least specifically.
    let plain = json!({"kind": "R", "bits": [[24, 8]]});
    assert_eq!(sub_render_score(&plain, &a), Some(0));
    assert!(sub_render_rank(&plain, &a) < sub_render_rank(&subs[1], &a));
}

/// With an unplaceable extra modifier the bind still lands on the spelled twin
/// and asserts its selector.
#[test]
fn extra_atom_modifier_still_binds_the_spelled_alternative() {
    use crate::parser::parse_legacy;
    let op = selector_twin_operand();
    let enc = |text: &str, seed: u128| {
        let inst = parse_legacy(text).unwrap();
        let mut fs = Vec::new();
        let mut why = Vec::new();
        encode_operand(seed, &op, &inst.ops[1], &mut fs, &mut why, 0)
    };
    let ic = enc("T R0, desc[UR3][R4.X.64]", 0).expect("the .64 twin must bind");
    assert_eq!(
        (ic >> 83) & 1,
        1,
        "must assert the .64 twin's selector, never the .U32 sibling's"
    );
    assert_eq!((ic >> 24) & 0xff, 4);
    assert_eq!((ic >> 64) & 0xff, 3);
    // Spelling neither token: the fallback binds but asserts no selector (bit 83 may
    // be a group bit). Seeded set, so a stray clear would show.
    let bare = enc("T R0, desc[UR3][R4]", 1u128 << 83).expect("fallback pick still binds");
    assert_eq!(
        (bare >> 83) & 1,
        1,
        "a tier-2 pick must leave the selector bit exactly as it found it"
    );
}

/// The LD/LDG/STG twins as shipped: shared window, same not-RZ gate, told apart
/// by the selector only. The bound twin's bits are pinned, so the absent twin
/// is not inverted into RZ (sm_80 `LDG.E.U16 R5, [R6.64]` decoded `[URZ]`).
#[test]
fn an_absent_twin_may_not_write_rz_over_the_bound_twins_register() {
    use crate::parser::parse_legacy;
    let mut op = selector_twin_operand();
    let gate = json!([{"field": [[24, 8]], "not_equals": -1}]);
    for i in 0..2 {
        op["sub_operands"][i]
            .as_object_mut()
            .unwrap()
            .insert("emit_when".into(), gate.clone());
    }
    let enc = |text: &str| {
        let inst = parse_legacy(text).unwrap();
        let mut fs = Vec::new();
        let mut why = Vec::new();
        encode_operand(0, &op, &inst.ops[1], &mut fs, &mut why, 0)
            .unwrap_or_else(|| panic!("{text} must encode: {why:?}"))
    };
    for (text, sel) in [("T R0, desc[UR3][R4.64]", 1), ("T R0, desc[UR3][R4.U32]", 0)] {
        let ic = enc(text);
        assert_eq!((ic >> 24) & 0xff, 4, "{text}: the register must survive");
        assert_eq!((ic >> 83) & 1, sel, "{text}: bound twin's selector");
    }
    // The pin covers only bound bits: an absent UR sub on its own window is still
    // suppressed.
    let mut ur_gated = op.clone();
    ur_gated["sub_operands"][2].as_object_mut().unwrap().insert(
        "emit_when".into(),
        json!([{"field": [[64, 8]], "not_equals": -1}]),
    );
    let inst = parse_legacy("T R0, [R4.64]").unwrap();
    let (mut fs, mut why) = (Vec::new(), Vec::new());
    let ic = encode_operand(0, &ur_gated, &inst.ops[1], &mut fs, &mut why, 0)
        .unwrap_or_else(|| panic!("must encode: {why:?}"));
    assert_eq!((ic >> 24) & 0xff, 4, "the register still survives");
    assert_eq!((ic >> 64) & 0xff, 0xff, "an unbound sub is still suppressed");
}

/// `encode_op_mods` skips codes flipping a bracket-shape pin; a preserving
/// sibling code still wins.
#[test]
fn encode_op_mods_never_flips_a_bracket_shape_pin() {
    let slot = json!({
        "kind": "desc[UR][R]",
        "desc_mode_bit": {"bit": 101, "desc_value": 1},
        "direct_bank_as_ur": [{"bit": 76, "bit_equals": 0}],
        "modifier_group": {"bits": [[76, 1]], "values": {"0": "X", "1": ""}}
    });
    let pinned = desc_mode_mask(&slot);
    let ic = (1u128 << 101) | (1u128 << 76); // desc form, law bit set
    // The only X code clears bit 76: nothing is written.
    let out = encode_op_mods(ic, &slot, &["X".to_string()], pinned);
    assert_eq!(out, ic, "a pinned code must be skipped, not committed");
    // Legacy call (no pin) shows the write happens absent the guard.
    assert_ne!(encode_op_mods(ic, &slot, &["X".to_string()], 0), ic);
    // A sibling code preserving the pin is still taken.
    let two = json!({
        "kind": "desc[UR][R]",
        "desc_mode_bit": {"bit": 101, "desc_value": 1},
        "direct_bank_as_ur": [{"bit": 76, "bit_equals": 0}],
        "modifier_group": {"bits": [[76, 1], [80, 1]],
                           "values": {"1": "", "2": "X", "3": "X"}}
    });
    let out = encode_op_mods(ic, &two, &["X".to_string()], desc_mode_mask(&two));
    assert_eq!((out >> 76) & 1, 1, "the pin survives");
    assert_eq!((out >> 80) & 1, 1, "the preserving X code (3) is chosen");
}

/// Same-role twins without a selector, the absent one gated on a window
/// straddling the bound bits and a free bit (`[[24,8],[90,1]] equals 5`): solve
/// on the free bit, or refuse when no assignment falsifies the clause.
#[test]
fn same_role_absent_twin_straddling_clause_is_solved_on_free_bits() {
    use crate::parser::parse_legacy;
    let op = json!({
        "kind": "[R]",
        "sub_operands": [
            {"kind": "R", "role": "r_addr", "bits": [[24, 8]],
             "constant_post": ["64"],
             "emit_when": [{"field": [[24, 8]], "not_equals": -1}]},
            {"kind": "R", "role": "r_addr", "bits": [[24, 8]],
             "constant_post": ["U32"],
             "emit_when": [{"field": [[24, 8], [90, 1]], "equals": 5}]}
        ]
    });
    let inst = parse_legacy("T R0, [R5.64]").unwrap();
    let (mut fs, mut why) = (Vec::new(), Vec::new());
    let ic = encode_operand(0, &op, &inst.ops[1], &mut fs, &mut why, 0)
        .unwrap_or_else(|| panic!("must encode: {why:?}"));
    assert_eq!((ic >> 24) & 0xff, 5, "the bound twin's register survives");
    assert_eq!(
        (ic >> 90) & 1,
        1,
        "the absent same-role twin's straddling gate must be falsified \
         on its free bit: got ic={ic:#034x}"
    );
    // `value_in [5, 261]` with [24,8] pinned at 5 cannot be falsified: refuse.
    let mut op2 = op.clone();
    op2["sub_operands"][1].as_object_mut().unwrap().insert(
        "emit_when".into(),
        json!([{"field": [[24, 8], [90, 1]], "value_in": [5, 261]}]),
    );
    let (mut fs2, mut why2) = (Vec::new(), Vec::new());
    assert!(
        encode_operand(0, &op2, &inst.ops[1], &mut fs2, &mut why2, 0).is_none(),
        "an unsolvable straddling clause must refuse"
    );
}

/// A sub with the same bit in `emit_bit_set` and `emit_bit_clear` can never be
/// selected: binding refuses. Distinct bits are a conjunction and both stand.
#[test]
fn a_selector_bit_that_is_both_set_and_clear_is_refused() {
    use crate::parser::parse_legacy;
    let enc = |op: &Value, seed: u128| {
        let inst = parse_legacy("T R0, desc[UR3][R4.64]").unwrap();
        let mut fs = Vec::new();
        let mut why = Vec::new();
        encode_operand(seed, op, &inst.ops[1], &mut fs, &mut why, 0)
    };
    let mut same = selector_twin_operand();
    same["sub_operands"][1]
        .as_object_mut()
        .unwrap()
        .insert("emit_bit_clear".into(), json!(83));
    assert!(enc(&same, 0).is_none(), "contradictory selector must refuse");

    let mut split = selector_twin_operand();
    split["sub_operands"][1]
        .as_object_mut()
        .unwrap()
        .insert("emit_bit_clear".into(), json!(84));
    let ic = enc(&split, 1u128 << 84).expect("a two-bit selector is renderable");
    assert_eq!((ic >> 83) & 1, 1);
    assert_eq!((ic >> 84) & 1, 0, "the clear half must be written too");
}

/// Width beats specificity once both subs render the atom exactly: the 4-bit sub
/// spells `.Y.X` as constants, the 8-bit one partly via a group, and the bind
/// must land on the 8-bit sub (else `R17` becomes `R1`).
#[test]
fn same_start_widest_redirect_survives_a_more_specific_narrow_twin() {
    use crate::parser::parse_legacy;
    let op = json!({
        "kind": "desc[UR][R]",
        "desc_mode_bit": {"bit": 101, "desc_value": 1},
        "sub_operands": [
            {"kind": "R", "role": "r_addr", "bits": [[24, 4]],
             "constant_post": ["Y", "X"], "emit_bit_set": 80},
            {"kind": "R", "role": "r_addr", "bits": [[24, 8]],
             "constant_post": ["X"], "emit_bit_clear": 80,
             "modifier_group": {"bits": [[81, 1]], "values": {"1": "Y"}}},
            {"kind": "UR", "role": "ur_bank", "bits": [[32, 8]]}
        ]
    });
    let inst = parse_legacy("T R0, desc[UR2][R17.Y.X]").unwrap();
    let mut fs = Vec::new();
    let mut why = Vec::new();
    let ic = encode_operand(0, &op, &inst.ops[1], &mut fs, &mut why, 0)
        .expect("the widest same-start sub must still take the atom");
    assert_eq!((ic >> 24) & 0xff, 17, "R17 must survive the redirect");
    assert_eq!((ic >> 80) & 1, 0, "and the wide twin's selector is the one asserted");
    assert_eq!((ic >> 81) & 1, 1, "with .Y placed by its modifier group");
}

/// `constant_post` matching is a multiset: one `.X` does not satisfy two.
#[test]
fn duplicate_constant_post_tokens_must_be_spelled_twice() {
    let one = json!({"kind": "R", "bits": [[24, 8]], "constant_post": ["X"]});
    let two = json!({"kind": "R", "bits": [[24, 8]], "constant_post": ["X", "X"]});
    let single = reg_atom("T R0, desc[UR2][R1.X]");
    assert_eq!(sub_render_score(&one, &single), Some(1));
    assert_eq!(sub_render_score(&two, &single), None);
    assert!(sub_render_rank(&one, &single) > sub_render_rank(&two, &single));
    let double = reg_atom("T R0, desc[UR2][R1.X.X]");
    assert_eq!(sub_render_score(&two, &double), Some(2));
}

#[test]
fn imm_raw_branch_target_masks_negative() {
    let f = json!({"branch_target": {"scale": 1, "offset": 0}});
    assert_eq!(imm_raw(-0x30, &f, 16, 0), Some(0xFFD0));
    let f2 = json!({"branch_target": {"scale": 4, "offset": 0}});
    assert_eq!(imm_raw(-8, &f2, 8, 0), Some(0xFE));
    assert_eq!(imm_raw(-7, &f2, 8, 0), None); // not on scale
    let f3 = json!({"branch_target": {"scale": 0, "offset": 0}});
    assert_eq!(imm_raw(1, &f3, 8, 0), None); // malformed, not invertible
}

#[test]
fn imm_raw_scale_offset_table() {
    let f = json!({"imm_scale": 4, "value_offset": 1});
    assert_eq!(imm_raw(9, &f, 8, 0), Some(2));
    assert_eq!(imm_raw(10, &f, 8, 0), None);
    let f2 = json!({"value_table": {"0": "X"}});
    assert_eq!(imm_raw(0, &f2, 8, 0), None);
}

// Conditional branch bias: the assemble-direction inverse.

/// The RET law: `target = field*4 + 0x10` when bit 85 is 0 (REL), `field*4` when 1 (ABS).
fn ret_field() -> Value {
    json!({"kind": "I", "bits": [[16, 8], [34, 48]],
           "branch_target": {"scale": 4, "offset": 16,
                             "offset_when": [{"bit": 85, "bit_equals": 0}]}})
}

/// An unannotated branch target yields one candidate: no slot, historical bytes.
#[test]
fn imm_raw_candidates_unconditional_is_single_and_unchanged() {
    let f = json!({"branch_target": {"scale": 4, "offset": 16}});
    let mut why = Vec::new();
    for ic in [0u128, 1u128 << 85, u128::MAX] {
        assert_eq!(
            imm_raw_candidates(0x30, &f, 16, ic, &mut why),
            Some(ImmRaws::One(imm_raw(0x30, &f, 16, ic).unwrap())),
            "unconditional bias must not depend on the word"
        );
    }
    // A non-branch immediate is untouched too, as the allocation-free `One`.
    let g = json!({"imm_scale": 4, "value_offset": 1});
    assert_eq!(
        imm_raw_candidates(9, &g, 8, 0, &mut why),
        Some(ImmRaws::One(2))
    );
    assert!(why.is_empty());
}

/// Both hypotheses are offered; the partial word only orders them. ABS raw =
/// REL raw + 4 (one scale step is the 0x10 bias).
#[test]
fn imm_raw_candidates_conditional_offers_both_ordered_by_word() {
    let f = ret_field();
    let mut why = Vec::new();
    // Seed state (bit 85 = 0 = REL): the biased hypothesis leads.
    let rel_first = imm_raw_candidates(0x40, &f, 56, 0, &mut why).unwrap();
    assert_eq!(rel_first.to_vec(), vec![(0x40 - 0x10) / 4, 0x40 / 4]);
    // Word already in the ABS state: the unbiased hypothesis leads.
    let abs_first = imm_raw_candidates(0x40, &f, 56, 1u128 << 85, &mut why).unwrap();
    assert_eq!(abs_first.to_vec(), vec![0x40 / 4, (0x40 - 0x10) / 4]);
    assert!(why.is_empty(), "an invertible target logs no reason");
    // Target 0 under ABS: raw 0, and REL is the two's-complement -4.
    let zero = imm_raw_candidates(0x0, &f, 56, 1u128 << 85, &mut why).unwrap();
    assert_eq!(zero.to_vec(), vec![0, (-4i128 as u128) & mask_of(56)]);
}

/// A clause reading the literal's own bits is refused.
#[test]
fn clause_over_the_literals_own_bits_is_refused() {
    let f = json!({"kind": "I", "bits": [[4, 2]],
                   "branch_target": {"scale": 1, "offset": 1,
                                     "offset_when": [{"bit": 4, "bit_equals": 0}]}});
    let mut why = Vec::new();
    assert_eq!(imm_raw_candidates(1, &f, 2, 0, &mut why), None);
    assert!(why.iter().any(|r| r.contains("reads the literal's OWN bits")), "{why:?}");
    // Control: with the selector off the literal it inverts.
    let g = json!({"kind": "I", "bits": [[4, 2]],
                   "branch_target": {"scale": 1, "offset": 1,
                                     "offset_when": [{"bit": 85, "bit_equals": 0}]}});
    let mut why2 = Vec::new();
    assert!(imm_raw_candidates(1, &g, 2, 0, &mut why2).is_some());
    assert!(why2.is_empty());
}

/// An off-scale hypothesis is dropped; only both off-scale refuses.
#[test]
fn imm_raw_candidates_drops_only_the_off_scale_hypothesis() {
    // Offset 2, scale 4: 2-2=0 is exact, 2-0=2 is not. One survives.
    let f = json!({"branch_target": {"scale": 4, "offset": 2,
                                     "offset_when": [{"bit": 85, "bit_equals": 0}]}});
    let mut why = Vec::new();
    assert_eq!(imm_raw_candidates(2, &f, 8, 0, &mut why), Some(ImmRaws::One(0)));
    // 3 is on neither: 3-2=1 and 3-0=3, both off scale 4.
    assert_eq!(imm_raw_candidates(3, &f, 8, 0, &mut why), None);
    assert!(why.iter().any(|r| r.contains("under either offset_when hypothesis")));
}

/// A malformed `offset_when` refuses loudly, one positive control per branch:
/// the decoder would silently render an unbiased target.
#[test]
fn malformed_offset_when_refuses_loudly_per_branch() {
    let bt = |when: Value| {
        json!({"branch_target": {"scale": 4, "offset": 16, "offset_when": when}})
    };
    let cases: Vec<(&str, Value, &str)> = vec![
        ("not an array", json!({"bit": 85}), "not an array"),
        ("empty (always holds)", json!([]), "EMPTY"),
        ("clause not an object", json!([85]), "not an object"),
        ("empty clause", json!([{}]), "neither `bit` nor `field`"),
        ("op_index under Null", json!([{"op_index": 2}]), "neither `bit` nor `field`"),
        ("bit out of range", json!([{"bit": 200}]), "bit out of range"),
        ("bit_equals not 0/1", json!([{"bit": 85, "bit_equals": 2}]), "bit_equals must be"),
        (
            "contradictory bits",
            json!([{"bit": 85, "bit_equals": 0}, {"bit": 85, "bit_equals": 1}]),
            "contradictory clauses on bit 85",
        ),
        ("field not a list", json!([{"field": 85}]), "non-empty list"),
        ("field window malformed", json!([{"field": [[85]]}]), "malformed field window"),
        ("zero-length window", json!([{"field": [85, 0]}]), "malformed field window"),
        ("value_in empty", json!([{"field": [85, 1], "value_in": []}]), "value_in empty"),
        (
            "negative non-sentinel equals",
            json!([{"field": [85, 1], "equals": -2}]),
            "can never match",
        ),
        (
            "not_equals target not an int",
            json!([{"field": [85, 1], "not_equals": "x"}]),
            "not an int",
        ),
        // Each clause passes alone but the conjunction (or the field width) kills it.
        (
            "unsatisfiable across clause kinds",
            json!([{"bit": 85, "bit_equals": 0}, {"field": [85, 1], "equals": 1}]),
            "UNSATISFIABLE",
        ),
        (
            "equals wider than its own field",
            json!([{"field": [85, 1], "equals": 2}]),
            "UNSATISFIABLE",
        ),
        (
            "value_in outside the field's range",
            json!([{"field": [85, 1], "value_in": [2]}]),
            "UNSATISFIABLE",
        ),
        (
            "not_equals that can never fail",
            json!([{"field": [85, 1], "not_equals": 2}]),
            "ALWAYS holds",
        ),
        (
            "value_in member is a bool (Rust cannot read it, Python `in` can)",
            json!([{"field": [85, 1], "value_in": [true]}]),
            "not an unsigned int",
        ),
        // Dead one width above the decision cap; a window off the word reads as start 0.
        (
            "wider than the decision cap",
            json!([{"field": [0, 13], "equals": 8192}]),
            "cap 8",
        ),
        (
            "negative window start",
            json!([{"field": [-1, 1], "equals": 0}]),
            "start must be in",
        ),
        (
            "window runs past the word",
            json!([{"field": [[127, 127], [0, 12]], "equals": 2}]),
            "len in (0, 128-start]",
        ),
        // `s + l` overflow on a huge len, and a packed total over 128.
        (
            "len overflows the start+len add",
            json!([{"field": [127, i64::MAX], "equals": 0}]),
            "len in (0, 128-start]",
        ),
        (
            "packed total exceeds the word",
            json!([{"field": [[0, 100], [0, 100]], "equals": 0}]),
            "packs 200 bits",
        ),
    ];
    for (label, when, needle) in cases {
        let f = bt(when);
        let mut why = Vec::new();
        assert_eq!(
            imm_raw_candidates(0x40, &f, 56, 0, &mut why),
            None,
            "{label}: must refuse"
        );
        assert!(
            why.iter().any(|r| r.contains(needle)),
            "{label}: reason must name the shape, got {why:?}"
        );
    }
    // Control: the shipped clause is accepted.
    let mut why = Vec::new();
    assert!(imm_raw_candidates(0x40, &ret_field(), 56, 0, &mut why).is_some());
    assert!(why.is_empty());
}

#[test]
fn encode_negated_i64_min_wraps_instead_of_panicking() {
    let field = json!({"kind": "I", "bits": [[0, 64]]});
    let atom = LNode::IntImm {
        value: i64::MIN,
        mods: vec!["cNEG".to_string()],
    };
    let mut float_slots = Vec::new();
    let mut reasons = Vec::new();
    assert_eq!(
        encode_atom(0, &field, &atom, &mut float_slots, &mut reasons),
        Some(0x8000_0000_0000_0000)
    );
    assert!(reasons.is_empty());
}

#[test]
fn parse_equivalence_matching() {
    use crate::parser::parse_legacy;
    // The value_table token or kind "SWZ" matches the SWZ atom.
    let inst = parse_legacy("FSWZADD R0, R0, R0, PPPPPPPN").unwrap();
    let o = json!({"kind": "SWZ", "bits": [[32, 8]],
                   "value_table": {
                       "0": "PPPPPPPP",
                       "1": "PPPPPPPN",
                       "192": "ZPPPPPPP"
                   }});
    assert!(compatible(&o, &inst.ops[3]));
    assert_eq!(value_table_codes_by_parse(&o, &inst.ops[3]), vec![1]);
    assert!(value_table_codes_by_parse(&o, &inst.ops[0]).is_empty());
    let zinst = parse_legacy("FSWZADD R0, R0, R0, ZPPPPPPP").unwrap();
    assert!(compatible(&o, &zinst.ops[3]));
    assert_eq!(value_table_codes_by_parse(&o, &zinst.ops[3]), vec![192]);
    // windowless kind-literal: kind "Rpc" re-parses as the Rpc atom.
    let inst = parse_legacy("RPCMOV.32 Rpc.LO, 0x0").unwrap();
    let o = json!({"kind": "Rpc", "bits": []});
    assert!(compatible(&o, &inst.ops[0]));
    assert!(parse_equiv_reg("Rpc", &inst.ops[0], false));
    assert!(!parse_equiv_reg("Rpc", &inst.ops[1], false));
}

/// gen1 `kind:"CONST"` zero-width constants must consume the token they render.
/// The sm_100a census: `PR`, `UPR`, `ATEXIT_PC`, `Rpc`, `0x0`; `.SIGN` renders
/// glued to the previous register and must stay unbindable.
#[test]
fn windowless_constant_text_binds_the_token_it_renders() {
    use crate::parser::parse_legacy;

    for (text, oi, ct) in [
        ("P2R R43, PR, RZ, 0x4", 1usize, "PR"),
        ("R2P PR, R119, 0x18", 0, "PR"),
        ("UP2UR UR1, UPR, UR3, 0x0", 1, "UPR"),
        ("UR2UP UPR, UR4, 0x0", 0, "UPR"),
        ("BMOV.64 ATEXIT_PC, R6", 0, "ATEXIT_PC"),
        ("RPCMOV.64 Rpc, 0x0", 0, "Rpc"),
        ("RPCMOV.32 Rpc.LO, 0x0", 0, "Rpc"),
    ] {
        let inst = parse_legacy(text).unwrap();
        let o = json!({"kind": "CONST", "bits": [], "constant_text": ct});
        assert!(
            compatible(&o, &inst.ops[oi]),
            "{text}: CONST/{ct} must bind its own token"
        );
        // Encoding it writes nothing.
        let mut fs: FloatSlots = Vec::new();
        let mut rs: Vec<String> = Vec::new();
        assert_eq!(
            encode_atom(0x1234, &o, &inst.ops[oi], &mut fs, &mut rs),
            Some(0x1234)
        );
        // A constant slot claims only its own token.
        let other = if oi == 0 { 1 } else { 0 };
        assert!(
            !compatible(&o, &inst.ops[other]),
            "{text}: CONST/{ct} must not claim operand {other}"
        );
    }

    // Integer constant: exact value only (sm_100a TXQ_1F6F).
    let inst = parse_legacy("TXQ R1, R2, R3, TEX_HEADER_DIMENSION, UR5, 0x0, 0x5").unwrap();
    let zero = json!({"kind": "CONST", "bits": [], "constant_text": "0x0"});
    assert!(compatible(&zero, &inst.ops[5]));
    assert!(!compatible(&zero, &inst.ops[6]));

    // `.SIGN` is glued to the register, so PLOP3's constant slot stays unbound.
    let plop = parse_legacy("PLOP3.LUT P1, P2, P3, R4.SIGN, P6, 0x0, 0x0").unwrap();
    let sign = json!({"kind": "CONST", "bits": [], "constant_text": ".SIGN"});
    assert!(plop.ops.iter().all(|a| !compatible(&sign, a)));

    // A CONST slot with windows is a normal field (TXQ_1F6F operand 3 over [[62,2]]).
    let windowed = json!({"kind": "CONST", "bits": [[62, 2]],
                          "constant_text": "PR"});
    let p2r = parse_legacy("P2R R43, PR, RZ, 0x4").unwrap();
    assert!(!compatible(&windowed, &p2r.ops[1]));
}

#[test]
fn opaque_raw_direct_fields_encode_exact_payload_and_modifiers() {
    use crate::parser::parse_legacy;

    let inst = parse_legacy("LD.E R5, RURI:0x6.64, P0").unwrap();
    let o = json!({
        "kind": "RURI",
        "bits": [[24, 8]],
        "modifier_group": {
            "start": 90,
            "len": 1,
            "values": {"0": "U32", "1": "64"}
        }
    });
    assert!(compatible(&o, &inst.ops[1]));
    let mut fs: FloatSlots = Vec::new();
    let mut rs: Vec<String> = Vec::new();
    let ic = encode_operand(0, &o, &inst.ops[1], &mut fs, &mut rs, 0).unwrap();
    assert_eq!((ic >> 24) & 0xff, 6);
    assert_eq!((ic >> 90) & 1, 1);
    assert!(rs.is_empty());

    // Raw zero stays representable beside DEPBAR's nonzero table entries.
    let dep = parse_legacy("DEPBAR SBSET:0x0").unwrap();
    let sbset = json!({
        "kind": "SBSET",
        "bits": [[32, 6]],
        "value_table": {"1": "{0}", "2": "{1}"}
    });
    assert!(compatible(&sbset, &dep.ops[0]));
    assert_eq!(
        encode_operand(0x1234, &sbset, &dep.ops[0], &mut fs, &mut rs, 0),
        Some(0x1234)
    );

    // A raw fallback colliding with a table token stays raw (SM103a TEX: D:0x2 is
    // raw 2, 2D is table code 1).
    let raw_d = parse_legacy("X D:0x2").unwrap();
    let semantic_d = parse_legacy("X 2D").unwrap();
    let d = json!({
        "kind": "D",
        "bits": [[0, 2]],
        "value_table": {"0": "1D", "1": "2D", "2": "3D", "3": "CUBE"}
    });
    assert!(value_table_codes_by_parse(&d, &raw_d.ops[0]).is_empty());
    assert_eq!(value_table_codes_by_parse(&d, &semantic_d.ops[0]), vec![1]);
    assert_eq!(
        encode_operand(0, &d, &raw_d.ops[0], &mut fs, &mut rs, 0),
        Some(2)
    );
    assert_eq!(
        encode_operand(0, &d, &semantic_d.ops[0], &mut fs, &mut rs, 0),
        Some(1)
    );
}

#[test]
fn zero_width_value_table_constant_accepts_only_raw_zero() {
    use crate::parser::parse_legacy;

    let inst = parse_legacy("BMOV.64 ATEXIT_PC, 0x1d0").unwrap();
    let atom = &inst.ops[0];
    let o = json!({
        "kind": "SNF",
        "bits": [[0, 0]],
        "value_table": {"0": "ATEXIT_PC"}
    });
    assert!(compatible(&o, atom));
    let mut fs: FloatSlots = Vec::new();
    let mut rs: Vec<String> = Vec::new();
    let seed = 0x1234_5678_9abc_def0u128;
    assert_eq!(encode_operand(seed, &o, atom, &mut fs, &mut rs, 0), Some(seed));
    assert!(rs.is_empty());

    // An empty field represents only zero; a nonzero-only table entry is malformed.
    let nonzero = json!({
        "kind": "SNF",
        "bits": [[0, 0]],
        "value_table": {"1": "ATEXIT_PC"}
    });
    assert!(!compatible(&nonzero, atom));
    assert!(encode_operand(seed, &nonzero, atom, &mut fs, &mut rs, 0).is_none());
}

#[test]
fn value_table_reverse_map_same_kind_pred() {
    // Inverted trailing-pred table (LDG, bits [64,4]): 0 hidden, 1..7 -> P6..P0,
    // 8..15 -> !PT..!P0.
    let mut vt = serde_json::Map::new();
    vt.insert("0".to_string(), json!(""));
    for i in 1..8 {
        vt.insert(i.to_string(), json!(format!("P{}", 7 - i)));
    }
    vt.insert("8".to_string(), json!("!PT"));
    for i in 9..16 {
        vt.insert(i.to_string(), json!(format!("!P{}", 15 - i)));
    }
    let o = json!({"kind": "P", "bits": [[64, 4]], "emit": "nonzero",
                   "value_table": Value::Object(vt)});
    // Atoms come from parse_legacy (`!PT` arrives as `!P7`).
    use crate::parser::parse_legacy;
    let atom = |tok: &str| {
        parse_legacy(&format!("LDG.E R0, [R2], {}", tok))
            .unwrap()
            .ops[2]
            .clone()
    };
    let mut fs: FloatSlots = Vec::new();
    let mut rs: Vec<String> = Vec::new();
    let mut enc = |tok: &str| encode_atom(0, &o, &atom(tok), &mut fs, &mut rs);
    assert_eq!(enc("P6"), Some(1u128 << 64));
    assert_eq!(enc("P0"), Some(7u128 << 64));
    assert_eq!(enc("!PT"), Some(8u128 << 64)); // negation lives IN the table
    assert_eq!(enc("!P3"), Some(12u128 << 64));
    assert!(compatible(&o, &atom("!P3")));
    // table-less same-kind predicate keeps the direct numeric write
    let plain = json!({"kind": "P", "bits": [[64, 4]]});
    assert_eq!(
        encode_atom(0, &plain, &atom("P3"), &mut fs, &mut rs),
        Some(3u128 << 64)
    );
}

#[test]
fn default_values() {
    assert_eq!(default_value(Some("UR"), 8), 255);
    assert_eq!(default_value(Some("R"), 8), 255);
    assert_eq!(default_value(Some("P"), 3), 7);
    assert_eq!(default_value(Some("I"), 8), 0);
    assert_eq!(default_value(None, 8), 0);
}

#[test]
fn an_address_base_no_text_writes_is_the_null_register() {
    // sm_75 `ATOMG_P_R_RURI_R`: the R base sits in the own field with no sub.
    let ruri = json!({"kind": "RURI", "bits": [[24, 8]], "bracketed": true,
        "sub_operands": [{"kind": "UR", "bits": [[64, 6]]},
                         {"kind": "I", "bits": [[40, 24]]}]});
    let mut rs = Vec::new();
    let ic = default_operand(0, &ruri, &mut rs).unwrap();
    assert_eq!((ic >> 24) & 0xff, 0xff, "the base is RZ, not R0");
    assert_eq!((ic >> 64) & 0x3f, 0x3f, "the UR term is URZ");
    assert_eq!((ic >> 40) & 0xff_ffff, 0, "the offset is 0");
    // led by a uniform register: URZ (sm_80 `2432.LD_R_URI`)
    let uri = json!({"kind": "URI", "bits": [[32, 6]],
        "sub_operands": [{"kind": "R", "bits": [[24, 8]]},
                         {"kind": "I", "bits": [[40, 24]]}]});
    let ic = default_operand(0, &uri, &mut rs).unwrap();
    assert_eq!((ic >> 32) & 0x3f, 0x3f);
    assert_eq!((ic >> 24) & 0xff, 0xff);
    // a kind led by no register keeps the kind default
    let bank = json!({"kind": "c[I][I]", "bits": [[54, 5]],
        "sub_operands": [{"kind": "I", "bits": [[54, 5]]},
                         {"kind": "I", "bits": [[38, 16]]}]});
    assert_eq!(default_operand(0, &bank, &mut rs), Some(0));
    // plain slots are as before: a register its null, an immediate 0
    assert_eq!(own_default(&json!({"kind": "R", "bits": [[0, 8]]}), 8), 0xff);
    assert_eq!(own_default(&json!({"kind": "I", "bits": [[0, 8]]}), 8), 0);
    assert_eq!(own_default(&json!({"kind": "RURI", "bits": [[0, 8]]}), 8), 0);
    assert!(rs.is_empty(), "{rs:?}");
}

#[test]
fn encode_op_mods_places_compound_value_per_slot() {
    // FFMA2: op1/op3 share a dotted value table at different windows; the parser
    // splits `R52.F32x2.LO_HI`, so values match by parts, and per-slot placement
    // keeps them on the right operand.
    let slot = json!({
        "modifier_group": {"bits": [[84, 1], [85, 1], [86, 1]],
            "values": {"0": "F32x2.HI_LO", "1": "F32x2.LO_HI", "2": "F32"}}
    });
    let m = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let ic = encode_op_mods(0, &slot, &m(&["F32x2", "LO_HI"]), 0);
    assert_eq!((ic >> 84) & 7, 1);
    // single-token values keep the old first-match behavior
    let ic = encode_op_mods(0, &slot, &m(&["F32"]), 0);
    assert_eq!((ic >> 84) & 7, 2);
    // a compound with a part the operand does not want is not written
    let ic = encode_op_mods(0, &slot, &m(&["LO_HI"]), 0);
    assert_eq!(ic, 0);

    // A standalone prefix value must not win when the suffix is requested too.
    let with_prefix = json!({
        "modifier_group": {"bits": [[84, 2]], "values": {
            "0": "F32x2", "1": "F32x2.HI_LO", "2": "F32x2.LO_HI"}}
    });
    let ic = encode_op_mods(0, &with_prefix, &m(&["F32x2", "HI_LO"]), 0);
    assert_eq!((ic >> 84) & 3, 1);
}

#[test]
fn bundle_wrapper_operand_encodes_from_own_bits() {
    use crate::parser::parse_legacy;
    // UTCOMMA's compact `tmem[UR]` with own bits and no subs renders `tmem[UR4]`.
    let o = json!({"kind": "tmem[UR]", "bits": [[48, 8]]});
    let inst = parse_legacy("UTX tmem[UR4]").unwrap();
    assert!(compatible(&o, &inst.ops[0]));
    let mut fs: FloatSlots = Vec::new();
    let mut rs: Vec<String> = Vec::new();
    let ic = encode_operand(0, &o, &inst.ops[0], &mut fs, &mut rs, 0).unwrap();
    assert_eq!((ic >> 48) & 0xff, 4);
    // an int-imm leaf never matches inner kind UR
    let bad = parse_legacy("UTX tmem[0x10]").unwrap();
    assert!(!compatible(&o, &bad.ops[0]));
}

#[test]
fn descriptor_wrapper_postmodifier_encodes_extra_group() {
    use crate::parser::parse_legacy;

    let o = json!({
        "kind": "gdesc[UR]",
        "bits": [[24, 8]],
        "sub_operands": [
            {"kind": "UR", "role": "ur_bank", "bits": [[24, 8]]}
        ],
        "extra_modifier_groups": [
            {"role": "A_KEEP", "start": 83, "len": 2,
             "values": {"2": "A_KEEP"}}
        ]
    });
    let inst = parse_legacy("UTX gdesc[UR18].A_KEEP").unwrap();
    assert!(compatible(&o, &inst.ops[0]));
    let mut fs: FloatSlots = Vec::new();
    let mut rs: Vec<String> = Vec::new();
    let ic = encode_operand(0, &o, &inst.ops[0], &mut fs, &mut rs, 0).unwrap();
    assert_eq!((ic >> 24) & 0xff, 18);
    assert_eq!((ic >> 83) & 0x3, 2);
}

#[test]
fn bracketed_direct_bits_operand_encodes_leaf() {
    use crate::parser::parse_legacy;
    // SUST: kind `R` + `bracketed` + own bits renders `[R6]`.
    let o = json!({"kind": "R", "bits": [[24, 8]], "bracketed": true});
    let inst = parse_legacy("SUX [R6], R0").unwrap();
    assert!(compatible(&o, &inst.ops[0]));
    let mut fs: FloatSlots = Vec::new();
    let mut rs: Vec<String> = Vec::new();
    let ic = encode_operand(0, &o, &inst.ops[0], &mut fs, &mut rs, 0).unwrap();
    assert_eq!((ic >> 24) & 0xff, 6);
    // a two-leaf address ([R6+0x8]) has no slot for the imm — fail
    let bad = parse_legacy("SUX [R6+0x8], R0").unwrap();
    assert!(encode_operand(0, &o, &bad.ops[0], &mut fs, &mut rs, 0).is_none());
    // a kind-mismatched leaf ([UR6]) never matches
    let ur = parse_legacy("SUX [UR6], R0").unwrap();
    assert!(bundle_wrapper_leaf(&o, &ur.ops[0]).is_none());
}

#[test]
fn encode_op_mods_prefers_min_redundant_code() {
    // `F32` at codes 32..35 with high bits shared: the smallest code wins (FFMA2).
    let slot = json!({
        "modifier_group": {"bits": [[72, 1], [73, 1], [88, 1]],
                           "values": {"4": "F32", "5": "F32", "6": "F32", "7": "F32"}}
    });
    let ic = encode_op_mods(0, &slot, &["F32".to_string()], 0);
    // code 4 = bit 88 only; shared low bits 72,73 stay clear
    assert_eq!((ic >> 72) & 1, 0);
    assert_eq!((ic >> 73) & 1, 0);
    assert_eq!((ic >> 88) & 1, 1);
}
