//! The bytes nvcc writes where the text shows nothing: `absent_fill` and
//! `asm_code` (V-RW3 R-F1). `IMAD R7, R0, R7, R6` hides a carry-in predicate at
//! `[87,3]` + cNOT at bit 90 that nvcc sets to `!PT`; the kind default (PT, cNOT
//! clear) decodes the same but differs in bit 90, and hidden default fields have
//! faulted on silicon (BUG_ASSEMBLER_HIDDEN_DEFAULT_FIELDS.md). The decoder never
//! reads either key.
//!
//! - `absent_fill` on an operand or sub-operand: `[{"bits": [[s, l], ...],
//!   "value": N, "when": [clauses]?}]` over windows the operand owns (a sub may
//!   name its parent's `desc_mode_bit` / `direct_bank_as_ur` bit). The first
//!   entry whose `when` holds on the finished word is written (sm_89 LDGSTS
//!   `.CONSTANT`).
//! - `asm_code` on a modifier group: `{token: code}`, the code nvcc uses when
//!   several render one token (HMMA `mod_joint_73_4` renders `16816` at 2 and 10).
//!
//! One final pass after repair, before routing and the canonical-decode gate.
//! Not in `default_operand`, which seeds bound slots too, so a fill's cNOT would
//! leak into a present operand (`IMAD.X ..., P0` rendering `!P0`).
//!
//! Fail-closed: a top-level fill applies only to a slot with no text that does
//! not render, and it must still not render afterwards; a sub fill applies only
//! if the render is unchanged. No fill changes a bit of a present operand, a
//! group, the opcode, `opcode_parts`, `reserved_bits`, the predicate, a variant
//! flag, `emit_bits`, or another operand's pinned bracket bit, nor one an
//! earlier fill decided; later passes must keep every decided bit. Malformed
//! entries refuse. An `asm_code` must render the same token and change only its
//! group's bits.

use serde_json::Value;

use regen_core::decoder::{conditional_modifier_holds, decode_with_variant, operand_renders};

use super::encode::{desc_mode_mask, direct_bank_gate};
use super::when::win_mask;
use super::windows::{group_wins, mask_of, py_truthy, slot_groups, wins, wlen, wread, wwrite};

/// Schema key of the operand / sub-operand fill list.
pub const FILL_KEY: &str = "absent_fill";
/// Schema key of a modifier group's preferred-code map.
pub const ASM_CODE_KEY: &str = "asm_code";

/// Bits a fill may not reach: the control word starts at 105.
const PAYLOAD_BITS: u32 = 105;

struct Entry<'a> {
    wins: Vec<(u32, u32)>,
    value: u128,
    when: Option<&'a Value>,
}

/// Parse and validate a fill list. `Err` names the defect.
fn entries(list: &Value) -> Result<Vec<Entry<'_>>, String> {
    let arr = list
        .as_array()
        .ok_or_else(|| format!("{} is not a list", FILL_KEY))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, e) in arr.iter().enumerate() {
        let obj = e
            .as_object()
            .ok_or_else(|| format!("{}[{}] is not an object", FILL_KEY, i))?;
        if let Some(k) = obj
            .keys()
            .find(|k| !matches!(k.as_str(), "bits" | "value" | "when"))
        {
            return Err(format!("{}[{}] has unknown key '{}'", FILL_KEY, i, k));
        }
        // Parse windows strictly in u64: a start past u32 must not wrap into the payload.
        let shape = || format!("{}[{}] needs bits [[start, len], ...]", FILL_KEY, i);
        let raw = obj.get("bits").and_then(|x| x.as_array()).ok_or_else(shape)?;
        if raw.is_empty() {
            return Err(shape());
        }
        let mut w: Vec<(u32, u32)> = Vec::with_capacity(raw.len());
        let mut seen = 0u128;
        for p in raw {
            let (st, ln) = match p.as_array().map(|a| a.as_slice()) {
                Some([s, l]) => match (s.as_u64(), l.as_u64()) {
                    (Some(s), Some(l)) if l > 0 => (s, l),
                    _ => return Err(shape()),
                },
                _ => return Err(shape()),
            };
            if st.checked_add(ln).map_or(true, |end| end > PAYLOAD_BITS as u64) {
                return Err(format!(
                    "{}[{}] window [{},{}] reaches the control word (bit >= {})",
                    FILL_KEY, i, st, ln, PAYLOAD_BITS
                ));
            }
            let m = win_mask(&[(st as u32, ln as u32)]);
            if m & seen != 0 {
                return Err(format!("{}[{}] windows overlap", FILL_KEY, i));
            }
            seen |= m;
            w.push((st as u32, ln as u32));
        }
        let width = wlen(&w);
        let value = obj
            .get("value")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| format!("{}[{}] needs an unsigned integer value", FILL_KEY, i))?
            as u128;
        if width < 128 && value > mask_of(width) {
            return Err(format!(
                "{}[{}] value {} does not fit {} bits",
                FILL_KEY, i, value, width
            ));
        }
        let when = match obj.get("when") {
            None => None,
            Some(x) if x.is_array() => Some(x),
            Some(_) => return Err(format!("{}[{}] when is not a clause list", FILL_KEY, i)),
        };
        out.push(Entry { wins: w, value, when });
    }
    Ok(out)
}

fn or_bit(m: &mut u128, v: &Value, key: &str) {
    if let Some(b) = v.get(key).and_then(|x| x.as_u64()).filter(|&b| b < 128) {
        *m |= 1u128 << b;
    }
}

/// One slot's own bits (windows, flags, reuse/cnot, alternative-sub selector),
/// not its sub-operands.
fn slot_bits(o: &Value) -> u128 {
    let mut m = win_mask(&wins(o));
    for f in o
        .get("flags")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        or_bit(&mut m, f, "bit");
        m |= win_mask(&wins(f));
    }
    for k in ["reuse_bit", "cnot_bit", "emit_bit_set", "emit_bit_clear"] {
        or_bit(&mut m, o, k);
    }
    m
}

/// Every bit an operand owns: its slot, its subs, its pinned bracket bits.
fn operand_bits(o: &Value) -> u128 {
    let mut m = slot_bits(o) | desc_mode_mask(o);
    for su in o
        .get("sub_operands")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        m |= slot_bits(su) | desc_mode_mask(su);
    }
    m
}

fn part_mask(v: &Value, key: &str) -> u128 {
    let parts: Vec<&Value> = match v.get(key) {
        Some(Value::Array(a)) => a.iter().collect(),
        Some(x) if py_truthy(x) => vec![x],
        _ => Vec::new(),
    };
    let mut m = 0u128;
    for p in parts {
        let st = p.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        if ln > 0 {
            m |= win_mask(&[(st, ln)]);
        }
    }
    m
}

/// Every modifier group at any depth, sub-operand extras included.
fn every_group(v: &Value) -> Vec<&Value> {
    let mut out: Vec<&Value> = Vec::new();
    if let Some(gs) = v.get("modifier_groups").and_then(|x| x.as_array()) {
        out.extend(gs.iter());
    }
    for o in v
        .get("operands")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        out.extend(slot_groups(o));
        for su in o
            .get("sub_operands")
            .and_then(|x| x.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[])
        {
            out.extend(slot_groups(su));
        }
    }
    out
}

/// Bits neither a fill nor `asm_code` may change: opcode, `opcode_parts`,
/// reserved spans, predicate, variant flags and `emit_bits` (written later, so
/// it would undo a fill).
fn identity_mask(v: &Value) -> u128 {
    let mut m = part_mask(v, "opcode") | part_mask(v, "opcode_parts") | part_mask(v, "reserved_bits");
    if let Some(p) = v.get("predicate").filter(|x| py_truthy(x)) {
        if let Some(st) = p.get("start").and_then(|x| x.as_u64()) {
            let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(4) as u32;
            m |= win_mask(&[(st as u32, ln)]);
        }
    }
    for f in v
        .get("flags")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        or_bit(&mut m, f, "bit");
        m |= win_mask(&wins(f));
    }
    for eb in v
        .get("emit_bits")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        let st = eb.get("start").and_then(|x| x.as_u64());
        let ln = eb.get("len").and_then(|x| x.as_u64());
        if let (Some(st), Some(ln)) = (st, ln) {
            if ln > 0 && st.saturating_add(ln) <= 128 {
                m |= win_mask(&[(st as u32, ln as u32)]);
            }
        }
    }
    m
}

/// `identity_mask` plus every group window.
fn structural_mask(v: &Value) -> u128 {
    let mut m = identity_mask(v);
    for g in every_group(v) {
        m |= win_mask(&group_wins(g));
    }
    m
}

/// Either key anywhere; otherwise the final pass is one branch.
pub fn has_fill_keys(v: &Value) -> bool {
    let ops = v
        .get("operands")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    ops.iter().any(|o| {
        o.get(FILL_KEY).is_some()
            || o.get("sub_operands")
                .and_then(|x| x.as_array())
                .map_or(false, |s| s.iter().any(|su| su.get(FILL_KEY).is_some()))
    }) || every_group(v).iter().any(|g| g.get(ASM_CODE_KEY).is_some())
}

/// Pick the first entry whose `when` holds on `ic`.
fn pick<'a>(es: &'a [Entry<'a>], v: &Value, ic: u128) -> Option<&'a Entry<'a>> {
    es.iter()
        .find(|e| e.when.map_or(true, |w| conditional_modifier_holds(v, ic, w)))
}

/// Rewrite aliased group codes to `asm_code`. Returns the word and the windows
/// of every group `asm_code` decided, which later passes must keep.
fn apply_asm_codes(mut ic: u128, v: &Value, reasons: &mut Vec<String>) -> Option<(u128, u128)> {
    let groups = every_group(v);
    let mut decided = 0u128;
    if !groups.iter().any(|g| g.get(ASM_CODE_KEY).is_some()) {
        return Some((ic, decided));
    }
    let mut ops_mask = 0u128;
    for o in v
        .get("operands")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        ops_mask |= operand_bits(o);
    }
    let base = identity_mask(v);
    for (gi, g) in groups.iter().enumerate() {
        let Some(ac) = g.get(ASM_CODE_KEY) else { continue };
        let role = g.get("role").and_then(|x| x.as_str()).unwrap_or("?");
        let Some(acm) = ac.as_object() else {
            reasons.push(format!("{} of group {} is not a {{token: code}} map", ASM_CODE_KEY, role));
            return None;
        };
        let Some(vals) = g.get("values").and_then(|x| x.as_object()) else { continue };
        let gw = group_wins(g);
        if gw.is_empty() {
            continue;
        }
        let cur = wread(ic, &gw);
        let Some(tok) = vals.get(&cur.to_string()).and_then(|x| x.as_str()) else { continue };
        let Some(want) = acm.get(tok) else { continue };
        let Some(want) = want.as_u64().map(|x| x as u128) else {
            reasons.push(format!("{} of group {}: code for '{}' is not an integer", ASM_CODE_KEY, role, tok));
            return None;
        };
        if want == cur {
            decided |= win_mask(&gw);
            continue;
        }
        if vals.get(&want.to_string()).and_then(|x| x.as_str()) != Some(tok) {
            reasons.push(format!(
                "{} of group {}: code {} does not render '{}'",
                ASM_CODE_KEY, role, want, tok
            ));
            return None;
        }
        let new = wwrite(ic, &gw, want);
        if wread(new, &gw) != want {
            reasons.push(format!("{} of group {}: code {} does not fit its windows", ASM_CODE_KEY, role, want));
            return None;
        }
        let mut others = base | ops_mask;
        for (gj, h) in groups.iter().enumerate() {
            if gj != gi {
                others |= win_mask(&group_wins(h));
            }
        }
        if (new ^ ic) & others != 0 {
            reasons.push(format!(
                "{} of group {}: code {} changes bits another construct owns ({:#x})",
                ASM_CODE_KEY,
                role,
                want,
                (new ^ ic) & others
            ));
            return None;
        }
        ic = new;
        decided |= win_mask(&gw);
    }
    Some((ic, decided))
}

/// The final pass: `asm_code`, then fills of absent slots, then sub fills.
/// `bound[i]` = slot `i` consumed text. Returns the word and the mask of decided
/// bits, which later passes must not change; `None` = refused, reason pushed.
pub fn final_pass(
    ic: u128,
    v: &Value,
    bound: &[bool],
    order: Option<&Value>,
    reasons: &mut Vec<String>,
) -> Option<(u128, u128)> {
    if !has_fill_keys(v) {
        return Some((ic, 0));
    }
    let (mut ic, mut decided) = apply_asm_codes(ic, v, reasons)?;
    let ops = v
        .get("operands")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    // Present = consumed text or renders anyway (an elided sentinel).
    let present: Vec<bool> = ops
        .iter()
        .enumerate()
        .map(|(i, o)| bound.get(i).copied().unwrap_or(false) || operand_renders(v, ic, o))
        .collect();
    let structural = structural_mask(v);
    // The other present operands' bits.
    let present_of = |skip: usize| -> u128 {
        let mut m = 0u128;
        for (j, o) in ops.iter().enumerate() {
            if j != skip && present[j] {
                m |= operand_bits(o);
            }
        }
        m
    };
    for (oi, o) in ops.iter().enumerate() {
        let Some(list) = o.get(FILL_KEY) else { continue };
        if present[oi] {
            continue;
        }
        let es = match entries(list) {
            Ok(es) => es,
            Err(e) => {
                reasons.push(format!("operand {}: {}", oi, e));
                return None;
            }
        };
        let own = operand_bits(o);
        if let Some(e) = es.iter().find(|e| win_mask(&e.wins) & !own != 0) {
            reasons.push(format!(
                "operand {}: {} names bits the operand does not own ({:#x})",
                oi,
                FILL_KEY,
                win_mask(&e.wins) & !own
            ));
            return None;
        }
        let Some(e) = pick(&es, v, ic) else { continue };
        let new = wwrite(ic, &e.wins, e.value);
        // Bits an earlier fill decided: disagreement is a schema conflict.
        let clash = (new ^ ic) & (structural | present_of(oi) | decided);
        if clash != 0 {
            reasons.push(format!(
                "operand {}: {} would overwrite bits another construct owns ({:#x})",
                oi, FILL_KEY, clash
            ));
            return None;
        }
        if operand_renders(v, new, o) {
            reasons.push(format!(
                "operand {}: {} makes the absent operand render (emit_when inverse broken)",
                oi, FILL_KEY
            ));
            return None;
        }
        ic = new;
        decided |= win_mask(&e.wins);
    }
    // Sub fills: an unshown sub of a present operand (sm_89 LDGSTS's URZ bank on
    // `.CONSTANT [R.64]`).
    let mut base_render: Option<String> = None;
    for (oi, o) in ops.iter().enumerate() {
        let subs = o
            .get("sub_operands")
            .and_then(|x| x.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for (si, su) in subs.iter().enumerate() {
            let Some(list) = su.get(FILL_KEY) else { continue };
            if !present[oi] {
                continue; // the whole operand is absent: its own fill covers it
            }
            let es = match entries(list) {
                Ok(es) => es,
                Err(e) => {
                    reasons.push(format!("operand {} sub {}: {}", oi, si, e));
                    return None;
                }
            };
            // Own = the sub's slot, same-window alternatives, the parent's bracket bits.
            let sw = wins(su);
            let mut own = slot_bits(su) | desc_mode_mask(su) | desc_mode_mask(o);
            if let Some((b, _)) = direct_bank_gate(o) {
                own |= 1u128 << b;
            }
            let mut sibling = slot_bits(o);
            for (sj, s2) in subs.iter().enumerate() {
                if sj == si {
                    continue;
                }
                if wins(s2) == sw {
                    own |= slot_bits(s2);
                } else {
                    sibling |= slot_bits(s2);
                }
            }
            if let Some(e) = es.iter().find(|e| win_mask(&e.wins) & !own != 0) {
                reasons.push(format!(
                    "operand {} sub {}: {} names bits the sub-operand does not own ({:#x})",
                    oi,
                    si,
                    FILL_KEY,
                    win_mask(&e.wins) & !own
                ));
                return None;
            }
            let Some(e) = pick(&es, v, ic) else { continue };
            let new = wwrite(ic, &e.wins, e.value);
            if new == ic {
                decided |= win_mask(&e.wins);
                continue;
            }
            let base = base_render
                .get_or_insert_with(|| decode_with_variant(v, ic, order))
                .clone();
            if decode_with_variant(v, new, order) != base {
                continue; // the sub is shown on this word: not absent
            }
            // `own` excuses parent and sibling bits, never structural or decided ones.
            let clash = (new ^ ic) & (structural | decided | ((present_of(oi) | sibling) & !own));
            if clash != 0 {
                reasons.push(format!(
                    "operand {} sub {}: {} would overwrite bits another construct owns ({:#x})",
                    oi, si, FILL_KEY, clash
                ));
                return None;
            }
            ic = new;
            decided |= win_mask(&e.wins);
            base_render = None;
        }
    }
    Some((ic, decided))
}

#[cfg(test)]
mod tests {
    use super::super::Assembler;
    use regen_core::decoder::decode_with_variant;
    use serde_json::{json, Value};

    const PAYLOAD: u128 = (1u128 << 105) - 1;

    /// sm_120a `IMAD_0224` in miniature: the carry-in P at [87,3] + cNOT@90 renders
    /// only with `.X` (bit 74).
    fn imad(fill: Option<Value>, extra_flag: Option<u64>) -> Value {
        let mut p = json!({
            "index": 4, "kind": "P", "bits": [[87, 3]],
            "emit_when": [{"field": [[74, 1]], "not_equals": 0}],
            "flags": [{"bit": 90, "name": "cNOT"}]
        });
        if let Some(b) = extra_flag {
            p["flags"].as_array_mut().unwrap().push(json!({"bit": b, "name": "Q"}));
        }
        if let Some(f) = fill {
            p["absent_fill"] = f;
        }
        json!({
            "arch": "sm_test", "instr_width_bits": 128,
            "variants": {"IMAD_T": {
                "base_name": "IMAD", "ins_key": "IMAD_R_R_R_R_P", "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 548},
                "opcode_parts": [{"start": 0, "len": 12, "value": 548}],
                "reserved_bits": [{"start": 76, "len": 11, "value": 224}],
                "predicate": {"kind": "P", "start": 12, "len": 4},
                "modifier_groups": [
                    {"role": "u32", "bits": [[73, 1]], "faithful": true,
                     "values": {"1": "", "0": "U32"}},
                    {"role": "x", "bits": [[74, 1]], "faithful": true,
                     "values": {"0": "", "1": "X"}}
                ],
                "modifier_order": ["U32", "X"],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[24, 8]]},
                    {"index": 2, "kind": "R", "bits": [[32, 8]]},
                    {"index": 3, "kind": "R", "bits": [[64, 8]]},
                    p
                ]
            }},
            "ins_key_index": {}
        })
    }

    fn asm(schema: &Value, text: &str) -> Result<u128, Vec<String>> {
        Assembler::new(schema)
            .assemble(text, None, None)
            .map(|a| a.ic & PAYLOAD)
            .map_err(|e| e.reasons)
    }

    fn bits(ic: u128, st: u32, ln: u32) -> u128 {
        (ic >> st) & ((1u128 << ln) - 1)
    }

    fn not_pt() -> Value {
        json!([{"bits": [[87, 3], [90, 1]], "value": 15}])
    }

    #[test]
    fn absent_carry_in_gets_nvccs_not_pt_and_the_removal_is_the_positive_control() {
        let with = imad(Some(not_pt()), None);
        let ic = asm(&with, "IMAD R7, R0, R7, R6").unwrap();
        assert_eq!(bits(ic, 87, 3), 7, "{:032x}", ic);
        assert_eq!(bits(ic, 90, 1), 1, "the fill writes nvcc's hidden !PT: {:032x}", ic);
        // Control: without the key, cNOT is clear (bit 90 = 0, the E8 mismatch).
        let without = imad(None, None);
        let ic0 = asm(&without, "IMAD R7, R0, R7, R6").unwrap();
        assert_eq!(bits(ic0, 90, 1), 0, "{:032x}", ic0);
        assert_eq!(ic ^ ic0, 1u128 << 90, "the fill moves bit 90 and nothing else");
        // Both words render the same text.
        let v = &with["variants"]["IMAD_T"];
        assert_eq!(decode_with_variant(v, ic, None), decode_with_variant(v, ic0, None));
    }

    #[test]
    fn a_present_operand_is_never_filled() {
        let s = imad(Some(not_pt()), None);
        let ic = asm(&s, "IMAD.X R7, R0, R7, R6, P1").unwrap();
        assert_eq!(bits(ic, 74, 1), 1);
        assert_eq!(bits(ic, 87, 3), 1);
        assert_eq!(bits(ic, 90, 1), 0, "a present P0 must not pick up the fill's cNOT");
        let ic = asm(&s, "IMAD.X R7, R0, R7, R6, !P1").unwrap();
        assert_eq!(bits(ic, 90, 1), 1);
    }

    #[test]
    fn when_entries_follow_the_finished_modifiers() {
        let f = json!([
            {"bits": [[87, 3], [90, 1]], "value": 0, "when": [{"field": [[73, 1]], "equals": 0}]},
            {"bits": [[87, 3], [90, 1]], "value": 15}
        ]);
        let s = imad(Some(f), None);
        let ic = asm(&s, "IMAD.U32 R7, R0, R7, R6").unwrap();
        assert_eq!(bits(ic, 87, 4), 0, "U32 (bit 73 = 0) takes the when-entry: {:032x}", ic);
        let ic = asm(&s, "IMAD R7, R0, R7, R6").unwrap();
        assert_eq!(bits(ic, 87, 4), 15, "otherwise the first unconditional entry");
    }

    #[test]
    fn a_fill_that_would_overwrite_a_modifier_bit_is_refused() {
        // Bit 73 is also the U32 group's window: a no-op for `IMAD`, a flip for
        // `IMAD.U32`, so refused.
        let f = json!([{"bits": [[87, 3], [90, 1], [73, 1]], "value": 31}]);
        let s = imad(Some(f), Some(73));
        assert!(asm(&s, "IMAD R7, R0, R7, R6").is_ok());
        let r = asm(&s, "IMAD.U32 R7, R0, R7, R6").unwrap_err();
        assert!(r.iter().any(|x| x.contains("would overwrite")), "{:?}", r);
    }

    #[test]
    fn malformed_entries_refuse_the_candidate() {
        for (f, why) in [
            (json!([{"bits": [[100, 8]], "value": 1}]), "control word"),
            (json!([{"bits": [[87, 3]], "value": 9}]), "does not fit"),
            (json!([{"bits": [[87, 3]], "value": 1, "junk": 1}]), "unknown key"),
            (json!([{"bits": [[76, 1]], "value": 1}]), "does not own"),
        ] {
            let s = imad(Some(f), None);
            let r = asm(&s, "IMAD R7, R0, R7, R6").unwrap_err();
            assert!(r.iter().any(|x| x.contains(why)), "{}: {:?}", why, r);
        }
    }

    #[test]
    fn a_fill_that_makes_the_operand_render_is_refused() {
        // LDGSTS-style gate: the P renders unless [87,3] = 7.
        let mut s = imad(Some(json!([{"bits": [[87, 3]], "value": 0}])), None);
        s["variants"]["IMAD_T"]["operands"][4]["emit_when"] =
            json!([{"field": [[87, 3]], "not_equals": 7}]);
        let r = asm(&s, "IMAD R7, R0, R7, R6").unwrap_err();
        assert!(r.iter().any(|x| x.contains("emit_when inverse")), "{:?}", r);
    }

    fn aliased(asm_code: Option<Value>) -> Value {
        let mut g = json!({"role": "shape", "bits": [[73, 1], [75, 1], [78, 1], [81, 1]],
                           "faithful": true,
                           "values": {"0": "1688", "2": "16816", "10": "16816", "8": "1688"}});
        if let Some(a) = asm_code {
            g["asm_code"] = a;
        }
        json!({
            "arch": "sm_test", "instr_width_bits": 128,
            "variants": {"MMA_T": {
                "base_name": "HMMA", "ins_key": "HMMA_R_R", "gold_rows": 1,
                "opcode": {"start": 0, "len": 12, "value": 572},
                "opcode_parts": [{"start": 0, "len": 12, "value": 572}],
                "predicate": {"kind": "P", "start": 12, "len": 4},
                "modifier_groups": [g],
                "operands": [
                    {"index": 0, "kind": "R", "bits": [[16, 8]]},
                    {"index": 1, "kind": "R", "bits": [[24, 8]]}
                ]
            }},
            "ins_key_index": {}
        })
    }

    #[test]
    fn asm_code_picks_the_code_nvcc_writes_among_aliases() {
        let base = asm(&aliased(None), "HMMA.16816 R1, R2").unwrap();
        let picked = bits(base, 81, 1);
        // Ask for the other alias.
        let want = if picked == 1 { 2 } else { 10 };
        let ic = asm(&aliased(Some(json!({"16816": want}))), "HMMA.16816 R1, R2").unwrap();
        assert_eq!(bits(ic, 81, 1), (want >> 3) & 1, "{:032x}", ic);
        assert_eq!(ic ^ base, 1u128 << 81, "only the alias bit moves");
        // A code rendering another token is refused.
        let r = asm(&aliased(Some(json!({"16816": 8}))), "HMMA.16816 R1, R2").unwrap_err();
        assert!(r.iter().any(|x| x.contains("does not render")), "{:?}", r);
    }

    /// A variant whose `r_addr` sub owns bit 80 as its `reuse_bit` (never rendered
    /// with bit 109 clear) and fills it with 1.
    fn sub_owner(reserved80: bool) -> Value {
        let mut v = json!({
            "base_name": "FOO", "ins_key": "FOO_R", "gold_rows": 1,
            "opcode": {"start": 0, "len": 12, "value": 1},
            "opcode_parts": [{"start": 0, "len": 12, "value": 1}],
            "reuse_gate_bit": 109,
            "operands": [{"index": 0, "kind": "R", "bits": [[16, 8]],
                          "sub_operands": [{"kind": "R", "role": "r_addr", "bits": [[16, 8]],
                                            "reuse_bit": 80,
                                            "absent_fill": [{"bits": [[80, 1]], "value": 1}]}]}]
        });
        if reserved80 {
            v["reserved_bits"] = json!([{"start": 80, "len": 1, "value": 0}]);
        }
        v
    }

    #[test]
    fn a_sub_fill_never_writes_a_structural_bit_even_one_it_owns() {
        // Control: owned by the sub alone, so written.
        let v = sub_owner(false);
        let mut r = Vec::new();
        let (ic, decided) = super::final_pass(1, &v, &[true], None, &mut r).expect("applies");
        assert_eq!(ic, 1 | 1u128 << 80, "{:?}", r);
        assert_eq!(decided, 1u128 << 80);
        // Also reserved: refused.
        let v = sub_owner(true);
        let mut r = Vec::new();
        assert!(super::final_pass(1, &v, &[true], None, &mut r).is_none());
        assert!(r.iter().any(|x| x.contains("would overwrite")), "{:?}", r);
    }

    #[test]
    fn two_fills_that_disagree_refuse_instead_of_overwriting() {
        // Two same-window subs own bit 80: one fill applies, a disagreeing second refuses.
        let mut v = sub_owner(false);
        let mut r = Vec::new();
        assert!(super::final_pass(1, &v, &[true], None, &mut r).is_some());
        let twin = json!({"kind": "R", "role": "r_addr", "bits": [[16, 8]], "reuse_bit": 80,
                          "absent_fill": [{"bits": [[80, 1]], "value": 0}]});
        v["operands"][0]["sub_operands"].as_array_mut().unwrap().push(twin);
        let mut r = Vec::new();
        assert!(super::final_pass(1, &v, &[true], None, &mut r).is_none());
        assert!(r.iter().any(|x| x.contains("would overwrite")), "{:?}", r);
        // An agreeing twin is fine.
        v["operands"][0]["sub_operands"][1]["absent_fill"][0]["value"] = json!(1);
        let mut r = Vec::new();
        let (ic, _) = super::final_pass(1, &v, &[true], None, &mut r).expect("agreeing twin");
        assert_eq!(ic, 1 | 1u128 << 80);
    }

    fn flagged_alias(flag91: bool) -> Value {
        let mut v = json!({
            "base_name": "FOO", "ins_key": "FOO", "gold_rows": 1,
            "opcode": {"start": 0, "len": 12, "value": 1},
            "opcode_parts": [{"start": 0, "len": 12, "value": 1}],
            "modifier_groups": [{"role": "g", "bits": [[91, 1]], "values": {"0": "", "1": ""},
                                 "asm_code": {"": 1}}],
            "operands": []
        });
        if flag91 {
            v["flags"] = json!([{"bit": 91, "name": "F"}]);
        }
        v
    }

    #[test]
    fn asm_code_never_rewrites_a_variant_flag_or_the_predicate() {
        // Control: bit 91 belongs to the group alone.
        let mut r = Vec::new();
        let (ic, _) = super::final_pass(1, &flagged_alias(false), &[], None, &mut r).expect("applies");
        assert_eq!(ic, 1 | 1u128 << 91);
        // Also a variant flag: refused.
        let mut r = Vec::new();
        assert!(super::final_pass(1, &flagged_alias(true), &[], None, &mut r).is_none());
        assert!(r.iter().any(|x| x.contains("another construct")), "{:?}", r);
        // A group window overlapping the predicate: refused.
        let mut v = flagged_alias(false);
        v["predicate"] = json!({"kind": "P", "start": 88, "len": 4});
        let mut r = Vec::new();
        assert!(super::final_pass(1, &v, &[], None, &mut r).is_none(), "{:?}", r);
    }

    #[test]
    fn a_fill_on_an_emit_bits_window_is_refused() {
        // emit_bits runs later and would undo the fill.
        let mut s = imad(Some(not_pt()), None);
        s["variants"]["IMAD_T"]["emit_bits"] = json!([{"start": 90, "len": 1, "value": 0}]);
        let r = asm(&s, "IMAD R7, R0, R7, R6").unwrap_err();
        assert!(r.iter().any(|x| x.contains("would overwrite")), "{:?}", r);
    }

    #[test]
    fn a_later_pass_that_rewrites_a_decided_bit_refuses_the_candidate() {
        // Codes 0 and 2 both render nothing; route_when needs bit 92 = 1, so the snap
        // moves the group to 2.
        let schema = |ac: bool| {
            let mut g = json!({"role": "g", "bits": [[91, 1], [92, 1]], "values": {"0": "", "2": ""}});
            if ac {
                g["asm_code"] = json!({"": 0});
            }
            json!({
                "arch": "sm_test", "instr_width_bits": 128,
                "variants": {"FOO_T": {
                    "base_name": "FOO", "ins_key": "FOO_R", "gold_rows": 1,
                    "opcode": {"start": 0, "len": 12, "value": 1},
                    "opcode_parts": [{"start": 0, "len": 12, "value": 1}],
                    "predicate": {"kind": "P", "start": 12, "len": 4},
                    "modifier_groups": [g],
                    "route_when": [{"field": [[92, 1]], "value_in": [1]}],
                    "operands": [{"index": 0, "kind": "R", "bits": [[16, 8]]}]
                }},
                "ins_key_index": {}
            })
        };
        // Control: no asm_code, the snap lands bit 92 = 1.
        let ic = asm(&schema(false), "FOO R1").unwrap();
        assert_eq!(bits(ic, 92, 1), 1, "{:032x}", ic);
        // asm_code chose 0 and the snap would move it: refused.
        let r = asm(&schema(true), "FOO R1").unwrap_err();
        assert!(r.iter().any(|x| x.contains("rewrote bits")), "{:?}", r);
    }

    #[test]
    fn out_of_range_and_overlapping_windows_are_malformed() {
        for (f, why) in [
            (json!([{"bits": [[4294967296u64, 1]], "value": 1}]), "control word"),
            (json!([{"bits": [[87, 3], [88, 1]], "value": 1}]), "overlap"),
            (json!([{"bits": [[87, 0]], "value": 0}]), "needs bits"),
            (json!([{"bits": [87, 3], "value": 0}]), "needs bits"),
        ] {
            let s = imad(Some(f), None);
            let r = asm(&s, "IMAD R7, R0, R7, R6").unwrap_err();
            assert!(r.iter().any(|x| x.contains(why)), "{}: {:?}", why, r);
        }
    }

    #[test]
    fn variants_without_the_keys_are_byte_identical() {
        // No key, no change, whatever the text.
        let s = imad(None, None);
        let v = &s["variants"]["IMAD_T"];
        assert!(!super::has_fill_keys(v));
        let s2 = imad(Some(not_pt()), None);
        assert!(super::has_fill_keys(&s2["variants"]["IMAD_T"]));
    }
}
