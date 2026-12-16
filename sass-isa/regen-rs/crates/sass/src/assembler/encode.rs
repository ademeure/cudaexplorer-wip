//! Operand and predicate encoding: field defaults, immediate inversion, atom
//! and modifier writes, slot compatibility, and the predicate write.

use serde_json::Value;

use regen_core::decoder::bundle_inner_kind;

use crate::parser::{parse_indexed_token, parse_operand, LNode, TokenBag};

use super::eq::{atoms, match_pred, node_kind_name, node_mods, norm_pred};
use super::float::float_candidates;
use super::when;
use super::windows::{
    gated_group_renders, group_wins, mask_of, py_truthy, slot_groups, wins, wlen, wwrite,
};

#[cfg(test)]
mod tests;

/// Pending multi-candidate immediate slots: (windows, raw values best guess
/// first, is-a-branch-hypothesis). A decimal float has several exact encodings
/// and a conditional `branch_target` two biases; the gate picks. The flag lets
/// `try_variant` grow its combo cap by the branch factor instead of evicting
/// float combinations.
pub type FloatSlots = Vec<(Vec<(u32, u32)>, Vec<u128>, bool)>;

/// The raw values a rendered immediate could take, best guess first.
/// Allocation-free because the shipped path is always `One`; `Two` covers a
/// boolean clause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImmRaws {
    One(u128),
    Two(u128, u128),
}

impl ImmRaws {
    pub fn first(self) -> u128 {
        match self {
            ImmRaws::One(a) | ImmRaws::Two(a, _) => a,
        }
    }
    pub fn to_vec(self) -> Vec<u128> {
        match self {
            ImmRaws::One(a) => vec![a],
            ImmRaws::Two(a, b) => vec![a, b],
        }
    }
}

fn as_str(v: Option<&Value>) -> Option<&str> {
    v.and_then(|x| x.as_str())
}

fn kind_str(field: &Value) -> String {
    match field.get("kind").and_then(|x| x.as_str()) {
        Some(k) => k.to_string(),
        None => "None".to_string(),
    }
}

/// RZ / URZ: all ones across the field; PT: the 3-bit all-ones predicate.
pub fn default_value(kind: Option<&str>, width: u32) -> u128 {
    match kind {
        Some("R") | Some("UR") => mask_of(width), // RZ / URZ
        Some("P") | Some("UP") => 7,              // PT
        _ => 0,
    }
}

/// Default of an operand's own field. A register-led composite (`RURI`) holds
/// its base register there, whose default is the file's null; where no sub
/// shares the field no text reaches it (sm_75 `ATOMG_P_R_RURI_R` at 0 read as
/// `[R0.U32+UR4+0x8]`). Other kinds keep the kind default.
fn own_default(o: &Value, width: u32) -> u128 {
    let kind = as_str(o.get("kind"));
    let composite = o
        .get("sub_operands")
        .and_then(|x| x.as_array())
        .is_some_and(|s| !s.is_empty());
    let lead = kind
        .filter(|_| composite)
        .and_then(|k| ["UR", "UP", "R", "P"].into_iter().find(|f| k.starts_with(f)));
    default_value(lead.or(kind), width)
}

/// Default for an operand nvdisasm omits at a sentinel: `nonsentinel` -> all
/// ones, `nonzero` -> 0, else None.
pub fn elide_default(o: &Value, width: u32) -> Option<u128> {
    match o.get("emit").and_then(|x| x.as_str()) {
        Some("nonsentinel") => Some(mask_of(width)),
        Some("nonzero") => Some(0),
        _ => None,
    }
}

/// The windows a slot's own value occupies (its field and every sub field). A
/// clause reading these is decided by the value, so the inverter must not invent one.
fn slot_own_mask(o: &Value) -> u128 {
    let mut m = when::win_mask(&wins(o));
    if let Some(subs) = o.get("sub_operands").and_then(|x| x.as_array()) {
        for su in subs {
            m |= when::win_mask(&wins(su));
        }
    }
    m
}

/// Realize an operand's render conditions for a word where it is present or
/// absent. `emit_when` must hold exactly when present. `emit_force_when` must
/// fail when absent and is asserted when present only for `emit: "never"`
/// operands (F2FP MERGE_C behind bit 90, WARPSYNC's imm behind bit 86), since
/// the force bit may be shared (WARPSYNC's P shares bit 90 with cNOT). An
/// uninvertible condition is reported and rejects the candidate.
pub fn when_fill(
    mut ic: u128,
    o: &Value,
    present: bool,
    pinned: u128,
    reasons: &mut Vec<String>,
) -> Option<u128> {
    let own = slot_own_mask(o);
    if let Some(arr) = o.get("emit_when").and_then(|x| x.as_array()) {
        match when::realize(ic, arr, present, own, pinned) {
            Ok(v) => ic = v,
            Err(e) => {
                reasons.push(format!("emit_when (present={}): {}", present, e));
                return None;
            }
        }
    }
    if let Some(arr) = o.get("emit_force_when").and_then(|x| x.as_array()) {
        // An empty clause list renders unconditionally (the decoder agrees), so there
        // is nothing to invert. Refusing killed all 545,354 574.F2FP_DST_* rows,
        // because try_variant pre-seeds every slot through the absent path.
        if !arr.is_empty()
            && (!present || o.get("emit").and_then(|x| x.as_str()) == Some("never"))
        {
            match when::realize(ic, arr, present, own, pinned) {
                Ok(v) => ic = v,
                Err(e) => {
                    reasons.push(format!("emit_force_when (present={}): {}", present, e));
                    return None;
                }
            }
        }
    }
    Some(ic)
}

/// Seed an absent operand: the elide/kind default, then the inverse of its
/// render conditions, or the decoder would print an operand the text lacks.
pub fn default_operand(mut ic: u128, o: &Value, reasons: &mut Vec<String>) -> Option<u128> {
    let w = wins(o);
    if !w.is_empty() {
        let width = wlen(&w);
        let val = elide_default(o, width).unwrap_or_else(|| own_default(o, width));
        ic = wwrite(ic, &w, val);
    }
    if let Some(subs) = o.get("sub_operands").and_then(|x| x.as_array()) {
        for su in subs {
            let sw = wins(su);
            if !sw.is_empty() {
                let width = wlen(&sw);
                let val = elide_default(su, width)
                    .unwrap_or_else(|| default_value(as_str(su.get("kind")), width));
                ic = wwrite(ic, &sw, val);
            }
        }
    }
    when_fill(ic, o, false, desc_mode_mask(o), reasons)
}

/// Bits written from the parsed bracket shape (`desc_mode_bit`, a single-bit
/// `direct_bank_as_ur`), authoritative over clauses reading them. `repair`'s pin
/// masks derive from this one definition.
pub(super) fn desc_mode_mask(o: &Value) -> u128 {
    o.get("desc_mode_bit")
        .and_then(|x| x.as_object())
        .and_then(|dmb| dmb.get("bit"))
        .and_then(|x| x.as_u64())
        .filter(|&b| b < 128)
        .map_or(0, |b| 1u128 << b)
        | direct_bank_gate(o).map_or(0, |(b, _)| 1u128 << b)
}

/// The single-clause `direct_bank_as_ur` gate as `(bit, value rendering the
/// in-bracket UR)`, written from the text shape like `desc_mode_bit`. A
/// multi-clause law owns no single bit.
pub(super) fn direct_bank_gate(o: &Value) -> Option<(u32, u64)> {
    let cl = o.get("direct_bank_as_ur")?.as_array()?;
    let [only] = cl.as_slice() else { return None };
    let bit = only.get("bit")?.as_u64()?;
    let val = only.get("bit_equals")?.as_u64()?;
    (bit < 128 && val < 2).then_some((bit as u32, val))
}

/// Invert rendered-immediate transforms (scale/offset, or a branch target's
/// signed displacement) to the raw field value; None when not exact. `ic` is
/// the word read against: builders must use `imm_raw_candidates`.
pub fn imm_raw(value: i64, field: &Value, width: u32, ic: u128) -> Option<u128> {
    let mask = mask_of(width);
    if field.get("branch_target").map_or(false, py_truthy) {
        let bt = field.get("branch_target").unwrap();
        let mut v = value as i128 - regen_core::decoder::branch_target_offset(bt, ic);
        let scale = bt.get("scale").and_then(|x| x.as_i64()).unwrap_or(1) as i128;
        if scale == 0 {
            return None;
        }
        if scale != 1 {
            if v % scale != 0 {
                return None;
            }
            v /= scale; // exact division (v % scale == 0), floor == trunc
        }
        return Some((v as u128) & mask); // two's-complement into the field
    }
    let scale_v = field.get("imm_scale").filter(|x| py_truthy(x));
    let scale = scale_v.and_then(|x| x.as_i64()).unwrap_or(1) as i128;
    let offset_v = field.get("value_offset").filter(|x| py_truthy(x));
    let offset = offset_v.and_then(|x| x.as_i64()).unwrap_or(0) as i128;
    if field.get("value_table").map_or(false, py_truthy) {
        return None;
    }
    let mut v = value as i128 - offset;
    if scale != 1 {
        if v % scale != 0 {
            return None;
        }
        v /= scale;
    }
    Some((v as u128) & mask)
}

/// Every raw value that could render as `value`, the one the partial word
/// implies first; `None` with a reason when not invertible.
///
/// The conditional branch bias reads the ABS/REL modifier, which `try_variant`
/// places last (in `repair`), so the clause cannot be evaluated on the word
/// being built. Both raws become slot candidates, like float immediates, and
/// the fail-closed decode gate keeps the one whose word renders the requested
/// target. Without `offset_when` (every shipped schema) there is one candidate.
pub fn imm_raw_candidates(
    value: i64,
    field: &Value,
    width: u32,
    ic: u128,
    reasons: &mut Vec<String>,
) -> Option<ImmRaws> {
    let single = |reasons: &mut Vec<String>| match imm_raw(value, field, width, ic) {
        Some(r) => Some(ImmRaws::One(r)),
        None => {
            reasons.push("imm not invertible (scale/offset/table)".to_string());
            None
        }
    };
    let bt = match field.get("branch_target").filter(|x| py_truthy(x)) {
        Some(bt) if bt.get("offset_when").is_some() => bt,
        _ => return single(reasons),
    };
    // A dead or malformed conditional is a schema defect (`offset_when_defect`):
    // refuse rather than ship the no-bias word.
    if let Some(why) = regen_core::decoder::offset_when_defect(bt) {
        reasons.push(format!("branch_target offset_when unusable: {}", why));
        return None;
    }
    // A clause reading the literal's own bits makes both hypotheses
    // self-consistent: refuse instead of coin-flipping.
    let own: u128 = wins(field)
        .iter()
        .filter(|(st, _)| *st < 128)
        .fold(0u128, |m, (st, ln)| m | (mask_of((*ln).min(128 - *st)) << *st));
    // `_read_bits`: the defect check already ran.
    let read = regen_core::decoder::offset_when_read_bits(bt);
    if own & read != 0 {
        reasons.push(format!(
            "branch_target offset_when reads the literal's OWN bits (mask {:#x}) -- \
             each hypothesis rewrites its own test, not invertible",
            own & read
        ));
        return None;
    }
    let scale = bt.get("scale").and_then(|x| x.as_i64()).unwrap_or(1) as i128;
    if scale == 0 {
        reasons.push("branch_target scale is 0 -- not invertible".to_string());
        return None;
    }
    let mask = mask_of(width);
    let mut out: [u128; 2] = [0, 0];
    let mut n = 0usize;
    for off in regen_core::decoder::branch_target_biases(bt, ic) {
        let v = value as i128 - off;
        if scale != 1 && v % scale != 0 {
            continue; // this hypothesis is off-scale; the other may not be
        }
        let raw = (if scale != 1 { v / scale } else { v } as u128) & mask;
        if n == 0 || out[0] != raw {
            out[n] = raw;
            n += 1;
        }
    }
    match n {
        0 => {
            reasons.push(format!(
                "branch target {} not on scale {} under either offset_when hypothesis",
                value, scale
            ));
            None
        }
        1 => Some(ImmRaws::One(out[0])),
        _ => Some(ImmRaws::Two(out[0], out[1])),
    }
}

/// Modifiers still to place after `encode_atom`; integer immediates fold cNEG in.
pub fn residual_mods(atom: &LNode) -> Vec<String> {
    let mods: Vec<String> = node_mods(atom).to_vec();
    if matches!(atom, LNode::IntImm { .. }) {
        return mods.into_iter().filter(|m| m != "cNEG").collect();
    }
    mods
}

/// A schema token `tok` (a `value_table` value or a windowless operand's kind)
/// matches a register atom when the parser reads `tok` back as the same atom:
/// the parser is the one source of token semantics (`SWZ`, `Rpc` vs `PC`).
/// `with_mods` also compares dotted modifiers.
fn parse_equiv_reg(tok: &str, atom: &LNode, with_mods: bool) -> bool {
    let (rt_a, id_a, mods_a, raw_a) = match atom {
        LNode::Reg {
            reg_type,
            ident,
            mods,
            opaque_raw,
        } => (reg_type, ident, mods, opaque_raw),
        _ => return false,
    };
    // A sub-piece token has its own grammar (`parse_indexed_token` types `???N`),
    // so both sides must use it.
    let parsed = parse_operand(tok).or_else(|| parse_indexed_token(tok));
    match parsed {
        Some(LNode::Reg {
            reg_type,
            ident,
            mods,
            opaque_raw,
        }) => {
            reg_type == *rt_a
                && ident == *id_a
                && opaque_raw == *raw_a
                && (!with_mods
                    || TokenBag::from_items(&mods) == TokenBag::from_items(mods_a))
        }
        _ => false,
    }
}

/// Dotted tokens this field places itself (group values, flags, `constant_post`).
/// The decoder appends them after a `value_table` render, so table lookups
/// compare undecorated (`[???255.64+UR4]`: table `???255`, `.64` from the sub).
fn field_placeable_mods(field: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut add_group = |g: &Value| {
        if let Some(vals) = g.get("values").and_then(|x| x.as_object()) {
            for v in vals.values() {
                if let Some(s) = v.as_str() {
                    out.extend(s.split('.').filter(|p| !p.is_empty()).map(String::from));
                }
            }
        }
    };
    if let Some(g) = field.get("modifier_group") {
        add_group(g);
    }
    for g in field
        .get("extra_modifier_groups")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        add_group(g);
    }
    for f in field
        .get("flags")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        if let Some(n) = f.get("name").and_then(|x| x.as_str()) {
            out.push(n.to_string());
        }
    }
    for t in field
        .get("constant_post")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        if let Some(s) = t.as_str() {
            out.push(s.to_string());
        }
    }
    out
}

/// `atom` without the modifiers `field` places itself, or None when it has none.
fn atom_without_field_mods(field: &Value, atom: &LNode) -> Option<LNode> {
    let mods = node_mods(atom);
    let placeable = field_placeable_mods(field);
    if mods.is_empty() || !mods.iter().any(|m| placeable.contains(m)) {
        return None;
    }
    let remaining: Vec<String> = mods.iter()
        .filter(|m| !placeable.contains(m)).cloned().collect();
    match atom {
        LNode::Reg { reg_type, ident, opaque_raw, .. } => Some(LNode::Reg {
            reg_type: reg_type.clone(), ident: ident.clone(),
            mods: remaining, opaque_raw: *opaque_raw,
        }),
        LNode::IntImm { value, .. } => Some(LNode::IntImm {
            value: *value, mods: remaining,
        }),
        LNode::FloatImm { text } => {
            let mut text = super::float::split_modifiers(text).0.to_owned();
            for modifier in remaining {
                text.push('.');
                text.push_str(&modifier);
            }
            Some(LNode::FloatImm { text })
        }
        _ => None,
    }
}

/// Sorted codes of `value_table` entries parse-equivalent to `atom`.
fn value_table_codes_by_parse(field: &Value, atom: &LNode) -> Vec<i128> {
    let lookup = |a: &LNode| -> Vec<i128> {
        let mut codes: Vec<i128> = field
            .get("value_table")
            .and_then(|x| x.as_object())
            .map(|vt| {
                vt.iter()
                    .filter(|(_, nm)| {
                        nm.as_str().map_or(false, |t| {
                            if matches!(a, LNode::FloatImm { .. } | LNode::IntImm { .. }) {
                                parse_operand(t)
                                    .is_some_and(|p| super::eq::struct_eq(&p, a, true))
                            } else {
                                parse_equiv_reg(t, a, true)
                            }
                        })
                    })
                    .filter_map(|(c, _)| c.parse::<i128>().ok())
                    .collect()
            })
            .unwrap_or_default();
        codes.sort_unstable();
        codes
    };
    let codes = lookup(atom);
    if !codes.is_empty() {
        return codes;
    }
    // Retry undecorated; the decode gate checks either way.
    match atom_without_field_mods(field, atom) {
        Some(bare) => lookup(&bare),
        None => Vec::new(),
    }
}

pub fn encode_atom(
    ic: u128,
    field: &Value,
    atom: &LNode,
    float_slots: &mut FloatSlots,
    reasons: &mut Vec<String>,
) -> Option<u128> {
    let w = wins(field);
    let kind = field.get("kind").and_then(|x| x.as_str());
    if w.is_empty() {
        // Zero-width symbolic constant (BMOV.64 `ATEXIT_PC`): only code zero fits an
        // empty field.
        if value_table_codes_by_parse(field, atom).contains(&0) {
            return Some(ic);
        }
        // Zero-width `constant_text` (P2R/R2P `PR`): nothing to write.
        if field.get("constant_text").map_or(false, py_truthy) {
            return Some(ic);
        }
        // Windowless kind literal (RPCMOV `Rpc`): the decoder renders the kind itself.
        if kind.map_or(false, |k| parse_equiv_reg(k, atom, false)) {
            return Some(ic);
        }
        reasons.push("operand field has no bit windows".to_string());
        return None;
    }
    let width = wlen(&w);
    // A value table can spell a numeric literal too; its field holds a table code.
    if matches!(atom, LNode::FloatImm { .. } | LNode::IntImm { .. }) {
        let offset = field.get("value_offset").and_then(|x| x.as_i64()).unwrap_or(0) as i128;
        let codes: Vec<u128> = value_table_codes_by_parse(field, atom).into_iter()
            .filter_map(|c| c.checked_sub(offset))
            .filter(|&c| c >= 0 && (c as u128) <= mask_of(width))
            .map(|c| c as u128).collect();
        if let Some(&first) = codes.first() {
            if codes.len() > 1 {
                float_slots.push((w.clone(), codes, false));
            }
            return Some(wwrite(ic, &w, first));
        }
    }
    // Wrapper kind with own bits (`tmem[UR]`, no subs): check against the inner kind.
    let kind = match kind {
        Some(k) => Some(bundle_inner_kind(k).unwrap_or(k)),
        None => None,
    };
    match atom {
        LNode::Reg {
            reg_type,
            ident,
            mods,
            ..
        } => {
            // An operand-level value_table wins over the numeric write: the decoder renders
            // vt[raw] verbatim (an inverted pred table renders raw 1 as `P6`, 8 as `!PT`).
            let codes = value_table_codes_by_parse(field, atom);
            if let Some(&c0) = codes.first() {
                return Some(wwrite(ic, &w, (c0 as u128) & mask_of(width)));
            }
            if Some(reg_type.as_str()) != kind {
                reasons.push(format!("kind {} != {}", reg_type, kind_str(field)));
                return None;
            }
            if ident.is_empty() || !ident.bytes().all(|c| c.is_ascii_digit()) {
                // Named value-table register (SR_TID.X): invert the table.
                if let Some(vt) = field.get("value_table").and_then(|x| x.as_object()) {
                    if !vt.is_empty() {
                        let mut name = format!("{}_{}", reg_type, ident);
                        if !mods.is_empty() {
                            name.push('.');
                            name.push_str(&mods.join("."));
                        }
                        // Several codes per name: the smallest.
                        let mut codes: Vec<i128> = vt
                            .iter()
                            .filter(|(_, nm)| nm.as_str() == Some(name.as_str()))
                            .filter_map(|(c, _)| c.parse::<i128>().ok())
                            .collect();
                        codes.sort_unstable();
                        if let Some(&c0) = codes.first() {
                            return Some(wwrite(ic, &w, (c0 as u128) & mask_of(width)));
                        }
                    }
                }
                reasons.push(format!("non-numeric {} operand '{}'", reg_type, ident));
                return None;
            }
            // value_offset / imm_scale as the decoder applies them; the zero-register
            // sentinel (raw > mask) stays all ones.
            let raw0: u128 = match ident.parse::<u128>() {
                Ok(x) => x,
                Err(_) => {
                    // > u128 digits — unreachable in practice; mirror a crash-free path
                    reasons.push(format!("non-numeric {} operand '{}'", reg_type, ident));
                    return None;
                }
            };
            let mask = mask_of(width);
            // A register number that does not fit the field would be masked into another
            // register (`UR200` on 6 bits is `UR8`): refuse in the field's own terms. UR
            // fields are 6 bits on sm_75..sm_90a and 8 from sm_100a, so the refusals name
            // the width. `4294967295` is the parser's RZ/URZ spelling and passes through.
            const ZERO_REG_SENTINEL: u128 = (1 << 32) - 1;
            if matches!(reg_type.as_str(), "R" | "UR") && raw0 != ZERO_REG_SENTINEL {
                let zero_tok = if reg_type == "UR" { "URZ" } else { "RZ" };
                let offset_field = field.get("value_offset").map_or(false, py_truthy)
                    || field.get("imm_scale").map_or(false, py_truthy);
                if raw0 > mask {
                    reasons.push(format!(
                        "{reg_type}{raw0} is outside this arch's {width}-bit \
                         {reg_type} field: it holds {reg_type}0..{reg_type}{} \
                         plus {zero_tok} (all-ones, {mask})",
                        mask.saturating_sub(1)
                    ));
                    return None;
                }
                if raw0 == mask && !offset_field {
                    reasons.push(format!(
                        "{reg_type}{raw0} IS {zero_tok} on this arch — {raw0} is \
                         the all-ones value of the {width}-bit {reg_type} field, \
                         so it is the zero register, not a numbered one; spell \
                         it {zero_tok}"
                    ));
                    return None;
                }
            }
            let mut raw: i128 = raw0 as i128;
            if raw0 <= mask {
                let off = o_i64(field, "value_offset")
                    .filter(|_| field.get("value_offset").map_or(false, py_truthy));
                raw -= off.unwrap_or(0) as i128;
                let scale = o_i64(field, "imm_scale")
                    .filter(|_| field.get("imm_scale").map_or(false, py_truthy))
                    .unwrap_or(1) as i128;
                if scale != 1 {
                    if raw % scale != 0 {
                        reasons.push(format!("reg {} not on scale {}", ident, scale));
                        return None;
                    }
                    raw /= scale;
                }
            }
            // A 4-bit P/UP field packs negation as bit 3: fold cNOT there unless the slot
            // has a `cnot_bit` (then encode_op_mods owns it).
            if matches!(kind, Some("P") | Some("UP"))
                && width == 4
                && raw0 <= mask
                && field.get("cnot_bit").is_none()
                && mods.iter().any(|m| m == "cNOT")
            {
                raw |= 8;
            }
            Some(wwrite(ic, &w, (raw as u128) & mask))
        }
        LNode::IntImm { value, mods } => {
            if !matches!(kind, Some("I") | Some("II")) {
                reasons.push(format!("imm vs field kind {}", kind_str(field)));
                return None;
            }
            let value = if mods.iter().any(|m| m == "cNEG") {
                // The parser holds unsigned 0x8000_0000_0000_0000 as i64::MIN; wrapping
                // negation is the right inverse of cNEG modulo 2^64.
                value.wrapping_neg()
            } else {
                *value
            };
            let raws = imm_raw_candidates(value, field, width, ic, reasons)?;
            if let ImmRaws::Two(a, b) = raws {
                float_slots.push((w.clone(), vec![a, b], true));
            }
            Some(wwrite(ic, &w, raws.first()))
        }
        LNode::FloatImm { text } => {
            // A pure-integer text aimed at an integer slot encodes as that integer.
            if matches!(kind, Some("I") | Some("II")) {
                if let Some(crate::parser::LNode::IntImm { value, .. }) =
                    crate::parser::parse_dec_imm(text.trim())
                {
                    let raws = imm_raw_candidates(value, field, width, ic, reasons)?;
                    if let ImmRaws::Two(a, b) = raws {
                        float_slots.push((w.clone(), vec![a, b], true));
                    }
                    return Some(wwrite(ic, &w, raws.first()));
                }
                reasons.push(format!("float '{}' vs integer slot", text));
                return None;
            }
            let mut cands = float_candidates(text, width);
            // The float token keeps decoder-appended modifiers (`1.5.H0_H0`). If it has no
            // candidates, split letter-initial tails this slot can place (F2FP
            // `fi_byte_select`) until the head encodes; the decode gate re-checks.
            let mut head: &str = text.trim();
            let mut tails: Vec<String> = Vec::new();
            while cands.is_empty() {
                match head.rsplit_once('.') {
                    Some((h, t))
                        if !h.is_empty()
                            && t.bytes().next().is_some_and(|c| c.is_ascii_alphabetic())
                            && t.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                            && slot_places_token(field, t) =>
                    {
                        tails.insert(0, t.to_string());
                        head = h;
                        cands = float_candidates(head, width);
                    }
                    _ => break,
                }
            }
            if cands.is_empty() {
                reasons.push(format!("float '{}' not encodable in {}b", text, width));
                return None;
            }
            let first = cands[0];
            float_slots.push((w.clone(), cands, false));
            let out = wwrite(ic, &w, first);
            Some(if tails.is_empty() {
                out
            } else {
                encode_op_mods(out, field, &tails, desc_mode_mask(field))
            })
        }
        other => {
            reasons.push(format!("unsupported atom {}", node_kind_name(other)));
            None
        }
    }
}

fn o_i64(v: &Value, key: &str) -> Option<i64> {
    v.get(key).and_then(|x| x.as_i64())
}

/// `tok` is a flag name or an exact value of the slot's own groups.
fn slot_places_token(field: &Value, tok: &str) -> bool {
    if let Some(flags) = field.get("flags").and_then(|x| x.as_array()) {
        if flags
            .iter()
            .any(|f| f.get("name").and_then(|x| x.as_str()) == Some(tok))
        {
            return true;
        }
    }
    slot_groups(field).iter().any(|g| {
        g.get("values")
            .and_then(|x| x.as_object())
            .map_or(false, |m| m.values().any(|tv| tv.as_str() == Some(tok)))
    })
}

/// Write an operand's attached modifiers into this slot's bits (flags,
/// reuse/cnot, matching groups); anything unplaced is left to repair.
/// `pinned` holds the bracket-shape bits already written from the text; codes
/// flipping one are skipped, since the decode gate cannot see that in desc mode.
pub fn encode_op_mods(ic: u128, slot: &Value, mods: &[String], pinned: u128) -> u128 {
    let key = (slot as *const Value as usize, ic, pinned, mods.to_vec());
    let hit = OPMODS_MEMO.with(|m| m.borrow().as_ref().map(|m| m.get(&key).copied()));
    if super::stats::on() {
        let c = match hit {
            Some(Some(_)) => &super::stats::OPMODS_HIT,
            Some(None) => &super::stats::OPMODS_MISS,
            None => &super::stats::OPMODS_OFF,
        };
        c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    match hit {
        Some(Some(out)) => out,
        Some(None) => {
            let out = encode_op_mods_uncached(ic, slot, mods, pinned);
            OPMODS_MEMO.with(|m| {
                if let Some(m) = m.borrow_mut().as_mut() {
                    if m.len() < OPMODS_CAP {
                        m.insert(key, out);
                    }
                }
            });
            out
        }
        None => encode_op_mods_uncached(ic, slot, mods, pinned),
    }
}

/// Past this many entries `encode_op_mods` computes uncached.
const OPMODS_CAP: usize = 1 << 16;

type OpModsKey = (usize, u128, u128, Vec<String>);

thread_local! {
    /// `encode_op_mods` memo for the current `assemble` call, keyed by (slot
    /// address, word, pinned, mods): every replay pass re-asks it, scanning
    /// 14k-21k values on sm_90a F2FP. `None` outside a call.
    static OPMODS_MEMO: std::cell::RefCell<Option<ahash::AHashMap<OpModsKey, u128>>> =
        const { std::cell::RefCell::new(None) };
}

/// Arms the memo for one `assemble` call; drop disarms it on every exit path.
pub(super) struct OpModsMemo;

impl OpModsMemo {
    pub(super) fn arm() -> Self {
        OPMODS_MEMO.with(|m| *m.borrow_mut() = Some(ahash::AHashMap::new()));
        OpModsMemo
    }
}

impl Drop for OpModsMemo {
    fn drop(&mut self) {
        OPMODS_MEMO.with(|m| *m.borrow_mut() = None);
    }
}

fn encode_op_mods_uncached(mut ic: u128, slot: &Value, mods: &[String], pinned: u128) -> u128 {
    let mut remaining = TokenBag::from_items(mods);
    if let Some(flags) = slot.get("flags").and_then(|x| x.as_array()) {
        for f in flags {
            let nm = f.get("name").and_then(|x| x.as_str());
            let bit = f.get("bit").and_then(|x| x.as_u64());
            if let (Some(nm), Some(bit)) = (nm, bit) {
                // bit < 128 guards a malformed schema against a wrapped shift.
                if !nm.is_empty() && remaining.get(nm) > 0 && bit < 128 {
                    ic |= 1u128 << bit;
                    remaining.add(nm, -1);
                }
            }
        }
    }
    if remaining.get("reuse") > 0 {
        if let Some(bit) = slot
            .get("reuse_bit")
            .and_then(|x| x.as_u64())
            .filter(|&b| b < 128)
        {
            ic |= 1u128 << bit;
            remaining.add("reuse", -1);
        }
    }
    if remaining.get("cNOT") > 0 {
        if let Some(bit) = slot
            .get("cnot_bit")
            .and_then(|x| x.as_u64())
            .filter(|&b| b < 128)
        {
            ic |= 1u128 << bit;
            remaining.add("cNOT", -1);
        }
    }
    for g in slot_groups(slot) {
        // Nothing requested is left, so no value can match (tables reach 106k values).
        if remaining.iter().all(|(_, c)| c <= 0) {
            break;
        }
        let gw = group_wins(g);
        let vals = g.get("values").and_then(|x| x.as_object());
        let vals = match vals {
            Some(m) if !gw.is_empty() && !m.is_empty() => m,
            _ => continue,
        };
        // The longest value whose parts are still wanted, then the smallest code
        // rendering it. Compound and single values compete together: with `F32x2` and
        // `F32x2.HI_LO` both present, the prefix alone strands `HI_LO`.
        let mut chosen: Option<(&str, Vec<&str>)> = None;
        for (_vs, tok) in vals {
            if let Some(t) = tok.as_str() {
                if t.is_empty() {
                    continue;
                }
                // `need ⊆ remaining` without a counter per value; first-part rejection covers
                // most entries.
                let mut fits = true;
                for p in t.split('.') {
                    let r = remaining.get(p);
                    if r <= 0 || (r as usize) < t.split('.').filter(|q| *q == p).count() {
                        fits = false;
                        break;
                    }
                }
                if fits
                    && chosen
                        .as_ref()
                        .map_or(true, |(_, cp)| t.split('.').count() > cp.len())
                {
                    chosen = Some((t, t.split('.').collect()));
                }
            }
        }
        if let Some((t, parts)) = chosen {
            // Among codes rendering the same string, prefer one clearing no bit the word
            // already has, then the smallest. A window can cover another slot's flags
            // (sm_80 `HADD2_R_R_c[I][I]` op2 dtype over op1's cNEG/cABS at 72/73), and an
            // erased operand flag has no other writer.
            let mut best: Option<i128> = None;
            let mut best_keeps = false;
            for (vs, tv) in vals {
                if tv.as_str() == Some(t) {
                    if let Ok(code) = vs.parse::<i128>() {
                        // Never flip a bracket-shape bit the text decided.
                        if (wwrite(ic, &gw, code as u128) ^ ic) & pinned != 0 {
                            continue;
                        }
                        let keeps = (ic & !wwrite(ic, &gw, code as u128)) == 0;
                        let better = if keeps != best_keeps {
                            keeps
                        } else {
                            best.map_or(true, |b| code < b)
                        };
                        if better {
                            best = Some(code);
                            best_keeps = keeps;
                        }
                    }
                }
            }
            if let Some(code) = best {
                // A gated group writes only when the decoder's own gate confirms the token
                // renders; usually its context is unwritten yet, so repair places it later.
                if gated_group_renders(g, &gw, ic, code as u128, t) {
                    // Groups not requested keep their base value.
                    ic = wwrite(ic, &gw, code as u128);
                    for p in parts {
                        remaining.add(p, -1);
                    }
                }
            }
        }
    }
    ic
}

/// Inverse of the decoder's `bundle_inner_kind` render: a wrapper-kind operand
/// with own windows and no subs (`tmem[UR]` -> `tmem[UR4]`), or a `bracketed`
/// one (`[R6]`). Returns the single leaf when wrapper and inner kind match; it
/// is encoded against the operand's own windows.
fn bundle_wrapper_leaf<'a>(o: &Value, top: &'a LNode) -> Option<&'a LNode> {
    let kind = o.get("kind").and_then(|x| x.as_str())?;
    let bracketed = o.get("bracketed").map_or(false, py_truthy)
        && o.get("sub_operands")
            .and_then(|x| x.as_array())
            .map_or(true, |s| s.is_empty());
    let inner = match bundle_inner_kind(kind) {
        Some(i) => i,
        None if bracketed => kind,
        None => return None,
    };
    let class_ok = match top {
        LNode::Tmem { .. } => kind.starts_with("tmem["),
        LNode::Attr { .. } => kind.starts_with("a["),
        LNode::Addr { .. } => kind.starts_with('[') || bracketed,
        _ => false,
    };
    if !class_ok {
        return None;
    }
    let leaves = atoms(top);
    if leaves.len() != 1 {
        return None;
    }
    let leaf_ok = match leaves[0] {
        LNode::Reg { reg_type, .. } => reg_type == inner,
        LNode::IntImm { .. } => inner == "I",
        _ => false,
    };
    if leaf_ok {
        Some(leaves[0])
    } else {
        None
    }
}

/// How specifically `su` renders atom `a` verbatim: `None` when one of the sub's
/// own `constant_post` tokens is not on the atom, else how many it accounts
/// for. Same-window twins (sm_103a `ATOMG_19A3`: `.U32`/clear-63 and
/// `.64`/set-63 on [24,8]) are otherwise indistinguishable, and `R74.64` bound
/// the `.U32` twin. Only the sub's own tokens are tested: requiring the atom's
/// extra modifiers to be placeable failed the right twin. Dotted entries are
/// split like the parser splits atoms. A preference tier, never a filter.
fn sub_render_score(su: &Value, a: &LNode) -> Option<usize> {
    let mods: &[String] = match a {
        LNode::Reg { mods, .. } => mods,
        _ => &[],
    };
    // A multiset: each required token consumes one atom modifier (`.X.X` needs two).
    let mut spare: Vec<bool> = vec![true; mods.len()];
    let mut matched = 0usize;
    for t in su
        .get("constant_post")
        .and_then(|x| x.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[])
    {
        for part in t
            .as_str()
            .unwrap_or("")
            .split('.')
            .filter(|p| !p.is_empty())
        {
            match (0..mods.len()).find(|&i| spare[i] && mods[i] == part) {
                Some(i) => spare[i] = false,
                None => return None,
            }
            matched += 1;
        }
    }
    Some(matched)
}

/// `sub_render_score` as a rank: 0 = not verbatim, `n + 1` = verbatim.
fn sub_render_rank(su: &Value, a: &LNode) -> usize {
    sub_render_score(su, a).map_or(0, |n| n + 1)
}

/// `_encode_operand`'s `_kind_ok` closure.
fn kind_ok(a: &LNode, su: &Value) -> bool {
    let k = su.get("kind").and_then(|x| x.as_str());
    match a {
        // A sub whose `value_table` names this atom accepts it whatever its kind (a
        // faithful `???255`), as `compatible` does for top-level operands.
        LNode::Reg { reg_type, .. } => {
            k == Some(reg_type.as_str()) || !value_table_codes_by_parse(su, a).is_empty()
        }
        LNode::IntImm { .. } => matches!(k, Some("I") | Some("II")),
        LNode::FloatImm { .. } => k == Some("FI"),
        _ => false,
    }
}

/// Encode one operand into `ic`. `identity_mask` holds bits its presence solve
/// must not move (PASS 6 pins opcode/opcode_parts; others pass 0).
pub fn encode_operand(
    mut ic: u128,
    o: &Value,
    top: &LNode,
    float_slots: &mut FloatSlots,
    reasons: &mut Vec<String>,
    identity_mask: u128,
) -> Option<u128> {
    // The operand is present: its render conditions must hold.
    let pinned = desc_mode_mask(o) | identity_mask;
    ic = when_fill(ic, o, true, pinned, reasons)?;
    if let Some(dmb) = o.get("desc_mode_bit").and_then(|x| x.as_object()) {
        if let Some(bit) = dmb.get("bit").and_then(|x| x.as_u64()).filter(|&b| b < 128) {
            // Dual-mode bracket operand: the mode bit comes from the text shape.
            let dv = (dmb.get("desc_value").and_then(|x| x.as_i64()).unwrap_or(1) & 1) as u128;
            let v = if matches!(top, LNode::Desc { .. }) {
                dv
            } else {
                1 - dv
            };
            ic = (ic & !(1u128 << bit)) | (v << bit);
        }
    }
    // The `direct_bank_as_ur` gate follows the text too: direct form holds it iff
    // an in-bracket UR is spelled; desc form never (the bank is the wrapper). Our
    // decoder ignores it in desc form but nvdisasm does not: left at the template
    // value, sm_80 `LDG_1981` words read back as `[R16.64+UR4]` (all 3 residual
    // sm_80 failures). Only sm_80 has a single-bit law (2 variants).
    if let Some((bit, renders)) = direct_bank_gate(o) {
        let has_ur = !matches!(top, LNode::Desc { .. })
            && atoms(top)
                .iter()
                .any(|a| matches!(a, LNode::Reg { reg_type, .. } if reg_type == "UR"));
        let v = (if has_ur { renders } else { 1 - renders }) as u128;
        ic = (ic & !(1u128 << bit)) | (v << bit);
    }
    let subs = o.get("sub_operands").and_then(|x| x.as_array());
    if let Some(subs) = subs.filter(|s| !s.is_empty()) {
        let leaf_atoms = atoms(top);
        let mut used = vec![false; subs.len()];
        let mut ai = 0usize;
        // Each atom takes the first unconsumed kind-matching sub, which also matches
        // permuted surface orders (direct-mode desc[UR][R+I] renders [R+UR+I]). The
        // decode gate catches a wrong pick.
        for a in leaf_atoms.iter().copied() {
            // Verbatim renders outrank others, more specific ones outrank less (ties keep
            // order; `Reverse(si)` because `max_by_key` returns the last maximum).
            let si = match (0..subs.len())
                .filter(|&si| !used[si] && kind_ok(a, &subs[si]))
                .max_by_key(|&si| (sub_render_rank(&subs[si], a), std::cmp::Reverse(si)))
            {
                Some(si) => si,
                None => break,
            };
            // Same-start-widest: prefer a wider unconsumed same-kind sub at the same start,
            // but never off a verbatim pick onto a non-verbatim one. Between verbatim
            // picks width wins over token count, or `R17` truncates to `R1`.
            let mut tgt = si;
            let mut wt = wins(&subs[tgt]);
            if !wt.is_empty() {
                let tgt_verbatim = sub_render_score(&subs[tgt], a).is_some();
                for sj in 0..subs.len() {
                    if sj == tgt || used[sj] || !kind_ok(a, &subs[sj]) {
                        continue;
                    }
                    if tgt_verbatim && sub_render_score(&subs[sj], a).is_none() {
                        continue;
                    }
                    let wj = wins(&subs[sj]);
                    if !wj.is_empty() && wj[0].0 == wt[0].0 && wlen(&wj) > wlen(&wt) {
                        tgt = sj;
                        wt = wj;
                    }
                }
            }
            used[tgt] = true;
            // Binding a sub asserts its `emit_bit_set`/`emit_bit_clear` selector, which
            // also suppresses the complementary twin. A sub naming the same bit in both
            // can never render: refuse. Only verbatim picks assert: on a fallback the
            // selector bit is often a group bit too (sm_103a `ATOMG_19A3` bit 63) and the
            // write would erase a spelled token.
            let sel_set = subs[tgt].get("emit_bit_set").and_then(|x| x.as_u64());
            let sel_clear = subs[tgt].get("emit_bit_clear").and_then(|x| x.as_u64());
            if let (Some(bs), Some(bc)) = (sel_set, sel_clear) {
                if bs == bc {
                    reasons.push(format!(
                        "sub-operand {} selector bit {} is both emit_bit_set and emit_bit_clear (unrenderable)",
                        tgt, bs
                    ));
                    return None;
                }
            }
            if sub_render_score(&subs[tgt], a).is_some() {
                if let Some(b) = sel_set.filter(|&b| b < 128) {
                    ic |= 1u128 << b;
                }
                if let Some(b) = sel_clear.filter(|&b| b < 128) {
                    ic &= !(1u128 << b);
                }
            }
            ic = encode_atom(ic, &subs[tgt], a, float_slots, reasons)?;
            ic = encode_op_mods(
                ic,
                &subs[tgt],
                &residual_mods(a),
                pinned | desc_mode_mask(&subs[tgt]),
            );
            ai += 1;
        }
        if ai != leaf_atoms.len() {
            reasons.push(format!(
                "{} unmatched sub-operand atom(s)",
                leaf_atoms.len() - ai
            ));
            return None;
        }
        // Subs carry the same render conditions as operands: a supplied sub must
        // render, an unsupplied one stay suppressed. Present subs are realized first,
        // since complementary subs can share a selector bit (sm_100a
        // `ATOM_P_R_desc[UR][RI]_R`).
        //
        // Bound-sibling pin: the LD/LDG/STG address twins share [24,8] and both gate on
        // `[24,8] != RZ`, told apart only by the selector. Inverting the absent twin's
        // gate would write RZ over the bound register (796/811 sm_80 and 177/192 sm_75
        // failures), and the selector already filters it out. So a bound sibling's
        // value windows (`wins(su)` only) are pinned for the other subs. A clause that
        // straddles pinned and free bits is solved on its free bits or refused, never
        // dropped: with same-role twins the decoder's duplicate-role collapse would
        // hide the extra active twin from the gate
        // (`same_role_absent_twin_straddling_clause_is_solved_on_free_bits`).
        let bound_mask: u128 = subs
            .iter()
            .enumerate()
            .filter(|&(si, _)| used[si])
            .fold(0u128, |m, (_, su)| m | when::win_mask(&wins(su)));
        for pass_present in [true, false] {
            for (si, su) in subs.iter().enumerate() {
                if used[si] != pass_present {
                    continue;
                }
                if su.get("emit_when").is_some() || su.get("emit_force_when").is_some() {
                    let foreign = if used[si] {
                        bound_mask & !when::win_mask(&wins(su))
                    } else {
                        bound_mask
                    };
                    ic = when_fill(ic, su, used[si], pinned | foreign, reasons)?;
                }
            }
        }
        return Some(encode_op_mods(ic, o, &node_mods(top), pinned));
    }
    // Wrapper-kind operand with own bits: encode its single leaf.
    if let Some(leaf) = bundle_wrapper_leaf(o, top) {
        ic = encode_atom(ic, o, leaf, float_slots, reasons)?;
        return Some(encode_op_mods(ic, o, &residual_mods(leaf), pinned));
    }
    ic = encode_atom(ic, o, top, float_slots, reasons)?;
    Some(encode_op_mods(ic, o, &residual_mods(top), pinned))
}

/// A zero-width `constant_text` slot renders a fixed token and writes nothing.
/// gen1 mints these as `kind:"CONST"`, which `compatible` could not match by
/// kind (SM100a P2R_0803, R2P_0804), so accept the token by parse-equivalence.
fn constant_text_equiv(o: &Value, top: &LNode) -> bool {
    if !wins(o).is_empty() {
        return false;
    }
    let t = match o.get("constant_text").and_then(|x| x.as_str()) {
        Some(t) if !t.is_empty() => t,
        _ => return false,
    };
    match top {
        LNode::Reg { .. } => parse_equiv_reg(t, top, false),
        // Integer constant (sm_100a `TXQ_1F6F`'s `0x0` before a real immediate):
        // compared whole, so it never claims the author's `0x5`.
        LNode::IntImm { .. } => parse_operand(t).as_ref() == Some(top),
        _ => false,
    }
}

pub fn compatible(o: &Value, top: &LNode) -> bool {
    static EMPTY: Vec<Value> = Vec::new();
    let subs: &Vec<Value> = o
        .get("sub_operands")
        .and_then(|x| x.as_array())
        .unwrap_or(&EMPTY);
    let bracketed = o.get("bracketed").map_or(false, py_truthy);
    let o_kind = o.get("kind").and_then(|x| x.as_str());
    match top {
        LNode::Addr { .. }
        | LNode::Desc { .. }
        | LNode::ConstMem { .. }
        | LNode::Tmem { .. }
        | LNode::Attr { .. } => {
            !subs.is_empty() || bracketed || bundle_wrapper_leaf(o, top).is_some()
        }
        LNode::Reg { reg_type, .. } => {
            if !subs.is_empty() {
                subs.iter()
                    .any(|su| su.get("kind").and_then(|x| x.as_str()) == Some(reg_type.as_str()))
            } else if o_kind == Some(reg_type.as_str()) && !bracketed && !wins(o).is_empty() {
                true
            } else if !bracketed {
                // Kind-name mismatch recovery, as encode_atom accepts: windowless kind literal,
                // parse-equivalent value_table token, or windowless `constant_text`.
                let w = wins(o);
                let table_codes = value_table_codes_by_parse(o, top);
                (w.is_empty()
                    && (o_kind.is_some_and(|k| parse_equiv_reg(k, top, false))
                        || table_codes.contains(&0)
                        || constant_text_equiv(o, top)))
                    || (!w.is_empty() && !table_codes.is_empty())
            } else {
                false
            }
        }
        LNode::IntImm { .. } => {
            matches!(o_kind, Some("I") | Some("II"))
                || subs.iter().any(|su| {
                    matches!(
                        su.get("kind").and_then(|x| x.as_str()),
                        Some("I") | Some("II")
                    )
                })
                || (!bracketed && constant_text_equiv(o, top))
        }
        LNode::FloatImm { text } => {
            o_kind == Some("FI")
                || subs
                    .iter()
                    .any(|su| su.get("kind").and_then(|x| x.as_str()) == Some("FI"))
                // A bare decimal parses as FloatImm (nvdisasm prints floats unmarked); an
                // integer slot may bind it when it is a pure integer. FI slots still come first.
                || (crate::parser::parse_dec_imm(text.trim()).is_some()
                    && (matches!(o_kind, Some("I") | Some("II"))
                        || subs.iter().any(|su| {
                            matches!(
                                su.get("kind").and_then(|x| x.as_str()),
                                Some("I") | Some("II")
                            )
                        })))
        }
    }
}

pub fn set_predicate(
    ic: u128,
    v: &Value,
    pred: &Option<String>,
    reasons: &mut Vec<String>,
) -> Option<u128> {
    let p = v.get("predicate").filter(|x| py_truthy(x));
    let pred = norm_pred(pred);
    let pred = match pred {
        None => {
            if let Some(p) = p {
                if let Some(start) = p.get("start").and_then(|x| x.as_u64()) {
                    let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(4) as u32;
                    return Some(wwrite(ic, &[(start as u32, ln)], 7));
                }
            }
            return Some(ic);
        }
        Some(pr) => pr,
    };
    let p = match p.filter(|p| p.get("start").map_or(false, |s| !s.is_null())) {
        Some(p) => p,
        None => {
            reasons.push("text has a guard predicate but variant has none".to_string());
            return None;
        }
    };
    let (neg, up, num) = match match_pred(&pred) {
        Some(m) => m,
        None => {
            reasons.push(format!("unparsable predicate '{}'", pred));
            return None;
        }
    };
    let want_kind = if up { "UP" } else { "P" };
    let p_kind = if p.get("kind").and_then(|x| x.as_str()) == Some("UP") {
        "UP"
    } else {
        "P"
    };
    if want_kind != p_kind {
        let pk = match p.get("kind").and_then(|x| x.as_str()) {
            Some(k) => k.to_string(),
            None => "None".to_string(),
        };
        reasons.push(format!("predicate kind {} != {}", want_kind, pk));
        return None;
    }
    let start = p.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(4) as u32;
    let mut val: u128 = (num & 7) as u128;
    if neg {
        if ln < 4 {
            reasons.push("negated predicate but field has no negation bit".to_string());
            return None;
        }
        val |= 8;
    }
    Some(wwrite(ic, &[(start, ln)], val))
}

