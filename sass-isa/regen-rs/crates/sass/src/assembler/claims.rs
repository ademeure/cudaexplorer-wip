//! Which instruction bits a variant claims, and the `route_when` snap that may move the rest.

use super::*;

/// The routing identity a variant claims inside the control region [105,128).
/// 172 variants carry `opcode_parts` there (`synth_od108`, ...) and 4.1M corpus
/// rows route to them; writing control over those bits shipped words that
/// routed elsewhere (sm_89 `ATOMS.POPC.INC.32` decoded as `ATOMS.ARRIVE`).
/// Preserving them lets the gate judge the final bytes.
pub fn ctrl_identity_mask(v: &Value) -> u128 {
    let mut m: u128 = 0;
    for key in ["opcode", "opcode_parts"] {
        let parts: Vec<&Value> = match v.get(key) {
            Some(Value::Array(a)) => a.iter().collect(),
            Some(x) if py_truthy(x) => vec![x],
            _ => Vec::new(),
        };
        for p in parts {
            let st = p.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            for k in 0..ln {
                let b = st.saturating_add(k);
                if (105..128).contains(&b) {
                    m |= 1u128 << b;
                }
            }
        }
    }
    m
}

pub(super) fn or_wins(m: &mut u128, w: &[(u32, u32)]) {
    if !w.is_empty() {
        *m |= wwrite(0u128, w, u128::MAX);
    }
}

pub(super) fn or_bit(m: &mut u128, v: &Value, key: &str) {
    if let Some(b) = v.get(key).and_then(|x| x.as_u64()).filter(|&b| b < 128) {
        *m |= 1u128 << b;
    }
}

/// One flag's claim: a `bit`, or a multi-bit `bits` selector the decoder also
/// accepts (no producer emits one yet).
pub(super) fn or_flag(m: &mut u128, f: &Value) {
    or_bit(m, f, "bit");
    or_wins(m, &slot_wins(f));
}

/// A slot's non-group claims: windows, flag bits and every selector bit the
/// encoder writes from the text shape. Bits its conditions read are claimed by
/// `or_render_cond_bits`.
pub(super) fn or_slot_fields(m: &mut u128, o: &Value) {
    or_wins(m, &slot_wins(o));
    if let Some(fl) = o.get("flags").and_then(|x| x.as_array()) {
        for f in fl {
            or_flag(m, f);
        }
    }
    or_bit(m, o, "reuse_bit");
    or_bit(m, o, "cnot_bit");
    or_bit(m, o, "emit_bit_set");
    or_bit(m, o, "emit_bit_clear");
    if let Some(dmb) = o.get("desc_mode_bit") {
        or_bit(m, dmb, "bit");
    }
}

/// A key whose value is a render condition (`when`, `*_when`,
/// `direct_bank_as_ur`). Keyed on the name, because hand lists went stale and
/// missed nine constructs. `route_when` is excluded: it is what
/// `snap_route_when` tries to satisfy, and the only routing condition.
pub(super) fn is_render_cond_key(k: &str) -> bool {
    k != "route_when"
        && !k.starts_with('_')
        && (k == "when" || k.ends_with("_when") || k == "direct_bank_as_ur")
}

/// A key naming one instruction bit the decoder reads as a gate (`reuse_bit`,
/// `reuse_gate_bit`, `imm_signed_bit`, `emit_bit_set`, ...): the bit index or an
/// object with `bit`. Keyed on the name for the same reason.
pub(super) fn is_gate_bit_key(k: &str) -> bool {
    !k.starts_with('_')
        && (k.ends_with("_bit") || k == "emit_bit_set" || k == "emit_bit_clear")
}

/// Bits one when-clause reads, as `conditional_holds` does. An `op_index`
/// clause reads another operand, whose windows claim themselves.
pub(super) fn or_clause_bits(m: &mut u128, c: &Value) {
    or_bit(m, c, "bit");
    if let Some(f) = c
        .get("field")
        .and_then(|x| x.as_array())
        .filter(|f| !f.is_empty())
    {
        or_wins(m, &when::clause_wins(f));
    }
}

/// Every bit a render condition anywhere under `v` reads, every named gate bit
/// and every flag's `when_bit_*` gate, at every depth. `values`, `value_table`
/// and `_` keys hold no conditions and are skipped to keep this cheap.
pub(super) fn or_render_cond_bits(m: &mut u128, v: &Value) {
    match v {
        Value::Object(o) => {
            or_bit(m, v, "when_bit_set");
            or_bit(m, v, "when_bit_clear");
            for (k, val) in o {
                // `absent_fill` / `asm_code` are assemble-side; the decoder never reads them.
                if k.starts_with('_')
                    || k == "values"
                    || k == "value_table"
                    || k == "route_when"
                    || k == fill::FILL_KEY
                    || k == fill::ASM_CODE_KEY
                {
                    continue;
                }
                if is_render_cond_key(k) {
                    for c in val.as_array().map(Vec::as_slice).unwrap_or(&[]) {
                        or_clause_bits(m, c);
                    }
                }
                if is_gate_bit_key(k) {
                    if val.is_object() {
                        or_bit(m, val, "bit");
                    } else if let Some(b) = val.as_u64().filter(|&b| b < 128) {
                        *m |= 1u128 << b;
                    }
                }
                or_render_cond_bits(m, val);
            }
        }
        Value::Array(a) => {
            for x in a {
                or_render_cond_bits(m, x);
            }
        }
        _ => {}
    }
}

/// Every bit this variant claims (identity, reserved, predicate, flags, operand
/// fields, groups, render-condition bits). Bits outside are don't-cares, which
/// is what makes `snap_route_when` safe.
pub(super) fn claimed_bit_mask(v: &Value) -> u128 {
    let mut m = nongroup_claimed_mask(v);
    for g in all_modifier_groups(v) {
        or_wins(&mut m, &group_wins(g));
    }
    for o in v.get("operands").and_then(|x| x.as_array()).into_iter().flatten() {
        let subs = o.get("sub_operands").and_then(|x| x.as_array());
        for s in std::iter::once(o).chain(subs.into_iter().flatten()) {
            for g in slot_groups(s) {
                or_wins(&mut m, &group_wins(g));
            }
        }
    }
    m
}

/// `claimed_bit_mask` without modifier-group windows. A group bit outside this
/// mask is specified only through the group's table. The render-condition half
/// matters: `group_tokens_unchanged` models only which token each group spells,
/// so every other render decision must be pinned first.
pub(super) fn nongroup_claimed_mask(v: &Value) -> u128 {
    let mut m: u128 = 0;
    for key in ["opcode", "opcode_parts", "reserved_bits"] {
        let parts: Vec<&Value> = match v.get(key) {
            Some(Value::Array(a)) => a.iter().collect(),
            Some(x) if py_truthy(x) => vec![x],
            _ => Vec::new(),
        };
        for p in parts {
            let st = p.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if ln > 0 {
                or_wins(&mut m, &[(st, ln)]);
            }
        }
    }
    if let Some(p) = v.get("predicate").filter(|x| py_truthy(x)) {
        if let Some(st) = p.get("start").and_then(|x| x.as_u64()) {
            let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(4) as u32;
            or_wins(&mut m, &[(st as u32, ln)]);
        }
    }
    if let Some(fl) = v.get("flags").and_then(|x| x.as_array()) {
        for f in fl {
            or_flag(&mut m, f);
        }
    }
    if let Some(ops) = v.get("operands").and_then(|x| x.as_array()) {
        for o in ops {
            or_slot_fields(&mut m, o);
            if let Some(su) = o.get("sub_operands").and_then(|x| x.as_array()) {
                for s in su {
                    or_slot_fields(&mut m, s);
                }
            }
        }
    }
    or_render_cond_bits(&mut m, v);
    m
}

/// Every modifier group, including sub-operand `extra_modifier_groups`.
pub(super) fn every_group(v: &Value) -> Vec<&Value> {
    let mut out = all_modifier_groups(v);
    if let Some(ops) = v.get("operands").and_then(|x| x.as_array()) {
        for o in ops {
            if let Some(subs) = o.get("sub_operands").and_then(|x| x.as_array()) {
                for s in subs {
                    if let Some(egs) = s.get("extra_modifier_groups").and_then(|x| x.as_array()) {
                        out.extend(egs.iter());
                    }
                }
            }
        }
    }
    out
}

/// The group's non-empty token at `val`, else None (an untabled value renders
/// nothing: sm_103a F2I's F32 default at `[84,3]` = 2).
pub(super) fn group_token<'a>(g: &'a Value, val: u128) -> Option<&'a str> {
    g.get("values")
        .and_then(|x| x.as_object())
        .and_then(|m| m.get(&val.to_string()))
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
}

/// Group bits nothing else claims: what the relaxed snap may rewrite. To what is
/// decided per candidate by `group_tokens_unchanged`: a no-token group may move
/// between no-token values, a bound group between aliases of its token (sm_103a
/// FRND_0307 spells `FLOOR` at 38/69/70/134; 134 violates `route_when`, 70 does not).
pub(super) fn snappable_group_mask(v: &Value) -> u128 {
    let mut m: u128 = 0;
    for g in every_group(v) {
        or_wins(&mut m, &group_wins(g));
    }
    m & !nongroup_claimed_mask(v)
}

/// Every modifier group renders the same token (or nothing) in `b` as in `a`.
pub(super) fn group_tokens_unchanged(v: &Value, a: u128, b: u128) -> bool {
    for g in every_group(v) {
        let gw = group_wins(g);
        if gw.is_empty() {
            continue;
        }
        let (va, vb) = (wread(a, &gw), wread(b, &gw));
        if va != vb && group_token(g, va) != group_token(g, vb) {
            return false;
        }
    }
    true
}

/// Project an instruction-bit mask onto a field's packed bits, walking windows
/// as `resolver::rw_clauses_hold` does.
pub(super) fn packed_mask(w: &[(u32, u32)], instr_mask: u128) -> u128 {
    let mut raw: u128 = 0;
    let mut shift: u32 = 0;
    for &(st, ln) in w {
        for k in 0..ln {
            let b = st.saturating_add(k);
            if shift + k < 128 && b < 128 && (instr_mask >> b) & 1 == 1 {
                raw |= 1u128 << (shift + k);
            }
        }
        shift = shift.saturating_add(ln);
        if shift >= 128 {
            break;
        }
    }
    raw
}

/// Move don't-care bits inside a `route_when` field onto an allowed value.
/// `route_when` is a sampled allow-list and can cover bits nothing claims
/// (sm_103a `3646.SYNTH_R_R_R_UR`: bits 87 and 90), so a word right in every
/// claimed bit could route nowhere. Returns `ic` unchanged when no allowed value
/// agrees on every claimed bit; the decode gate still adjudicates.
pub(super) fn snap_route_when(v: &Value, ic: u128) -> u128 {
    let clauses = match v.get("route_when").and_then(|x| x.as_array()) {
        Some(c) if !c.is_empty() => c,
        _ => return ic,
    };
    let claimed = claimed_bit_mask(v);
    // Lazy: only after the strict snap failed.
    let mut movable: Option<u128> = None;
    let mut ic = ic;
    for c in clauses {
        let fld = match c.get("field").and_then(|x| x.as_array()) {
            Some(f) if !f.is_empty() => f,
            _ => continue,
        };
        let mut w: Vec<(u32, u32)> = Vec::new();
        if fld[0].is_array() {
            for x in fld {
                if let Some(a) = x.as_array() {
                    if a.len() == 2 {
                        w.push((
                            a[0].as_u64().unwrap_or(0) as u32,
                            a[1].as_u64().unwrap_or(0) as u32,
                        ));
                    }
                }
            }
        } else if fld.len() == 2 {
            w.push((
                fld[0].as_u64().unwrap_or(0) as u32,
                fld[1].as_u64().unwrap_or(0) as u32,
            ));
        } else {
            continue;
        }
        if w.is_empty() {
            continue;
        }
        let allowed: Vec<u128> = match c.get("value_in").and_then(|x| x.as_array()) {
            Some(s) => s
                .iter()
                .filter_map(|x| x.as_u64())
                .map(|u| u as u128)
                .collect(),
            None => continue,
        };
        if allowed.is_empty() {
            continue;
        }
        let cur = wread(ic, &w);
        if allowed.contains(&cur) {
            continue;
        }
        let claimed_raw = packed_mask(&w, claimed);
        if let Some(&best) = allowed
            .iter()
            .filter(|&&a| (a ^ cur) & claimed_raw == 0)
            .min()
        {
            ic = wwrite(ic, &w, best);
            continue;
        }
        // Group-bit relaxation: a `route_when` field can cover group windows the text
        // did not pin, at a no-token default outside the sampled `value_in` (sm_103a
        // `F2I_0305` `[84,3]`) or at an alias the clause rejects (`FRND_0307`). Any value
        // spelled identically is the same text, so take the first allowed value proven
        // render-neutral by `group_tokens_unchanged`.
        let mv = *movable.get_or_insert_with(|| snappable_group_mask(v));
        let relaxed = claimed & !mv;
        if relaxed == claimed {
            continue;
        }
        let fixed_raw = packed_mask(&w, relaxed);
        let mut cands: Vec<u128> = allowed
            .iter()
            .copied()
            .filter(|&a| (a ^ cur) & fixed_raw == 0)
            .collect();
        cands.sort_unstable();
        for a in cands {
            let trial = wwrite(ic, &w, a);
            if group_tokens_unchanged(v, ic, trial) {
                ic = trial;
                break;
            }
        }
    }
    ic
}

/// Bits of `keep` (identity bits in [105,128)) where `ic` disagrees with the
/// requested control [105,122) or reuse nibble [122,126). Zero when nothing asked.
pub fn control_identity_clash(control: Option<Control>, reuse: Option<u32>, keep: u128, ic: u128) -> u128 {
    let mut want: u128 = 0;
    let mut asked: u128 = 0;
    if let Some(c) = control {
        want |= control_word(&c);
        asked |= 0x1FFFFu128 << 105;
    }
    if let Some(r) = reuse {
        want |= ((r & 0xF) as u128) << 122;
        asked |= 0xFu128 << 122;
    }
    (want ^ ic) & keep & asked
}
