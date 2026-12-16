//! Pinned bit sources and the group writes that must respect them.

use super::*;

/// A bit source the repair writers must respect.
///
/// `hard` sources are the bracket-shape bits (`desc_mode_bit`, a single-bit
/// `direct_bank_as_ur`): in desc mode our decoder never reads them, so a flip is
/// invisible to every gate and a writer that would flip one refuses. All other
/// sources are preferences: their flips re-route or change the text, which the
/// gate catches, and real gold relies on them (sm_100a LDGSTS writes `64`
/// through its own opcode_disamb bit and re-routes).
pub(crate) struct PinSrc {
    pub wins: Vec<(u32, u32)>,
    pub mask: u128,
    pub hard: bool,
}

/// Windows of every text- or routing-encoded field, written before repair.
/// Variant `flags` have their own re-assert, and a `reserved_bits` seed inside
/// a tangle group is legitimately overwritten (LDGSTS `E.BYPASS.EF`).
pub(super) fn pinned_sources(v: &Value) -> Vec<PinSrc> {
    let mut out: Vec<PinSrc> = Vec::new();
    fn push(out: &mut Vec<PinSrc>, w: Vec<(u32, u32)>, hard: bool) {
        if !w.is_empty() {
            let m = wwrite(0, &w, u128::MAX);
            out.push(PinSrc { wins: w, mask: m, hard });
        }
    }
    fn push_bit(out: &mut Vec<PinSrc>, v: &Value, key: &str, hard: bool) {
        if let Some(b) = v.get(key).and_then(|x| x.as_u64()).filter(|&b| b < 128) {
            push(out, vec![(b as u32, 1)], hard);
        }
    }
    fn push_slot(out: &mut Vec<PinSrc>, o: &Value) {
        push(out, wins(o), false);
        if let Some(flags) = o.get("flags").and_then(|x| x.as_array()) {
            for f in flags {
                push_bit(out, f, "bit", false);
            }
        }
        push_bit(out, o, "reuse_bit", false);
        push_bit(out, o, "cnot_bit", false);
        // Bracket-shape bits are hard pins: sm_80 `LDG_1981` shares bit 76 between the
        // gate and `mod_joint_72_3` (codes 5 and 7 both render `E`), and in desc form
        // a group write that cleared it went unnoticed. Every group writer refuses a
        // code flipping a hard bit, and `pin_raw_mask` counts a hard source even when
        // its window equals the group's.
        if let Some(dmb) = o.get("desc_mode_bit").filter(|x| py_truthy(x)) {
            push_bit(out, dmb, "bit", true);
        }
        // Call the encoder's own predicate so we pin exactly what it writes. A separate
        // source because `pin_raw_mask` compares whole windows.
        if let Some((b, _)) = super::super::encode::direct_bank_gate(o) {
            push(out, vec![(b, 1)], true);
        }
        if let Some(mg) = o.get("modifier_group").filter(|x| py_truthy(x)) {
            push(out, group_wins(mg), false);
        }
        if let Some(egs) = o.get("extra_modifier_groups").and_then(|x| x.as_array()) {
            for g in egs {
                push(out, group_wins(g), false);
            }
        }
    }
    if let Some(p) = v.get("predicate").filter(|x| py_truthy(x)) {
        if let Some(st) = p.get("start").and_then(|x| x.as_u64()) {
            let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(4);
            push(&mut out, vec![(st as u32, ln as u32)], false);
        }
    }
    for key in ["opcode", "opcode_parts"] {
        let parts: Vec<&Value> = match v.get(key) {
            Some(Value::Array(a)) => a.iter().collect(),
            Some(x) if py_truthy(x) => vec![x],
            _ => Vec::new(),
        };
        for p in parts {
            let st = p.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if ln > 0 {
                push(&mut out, vec![(st, ln)], false);
            }
        }
    }
    if let Some(ops) = v.get("operands").and_then(|x| x.as_array()) {
        for o in ops {
            push_slot(&mut out, o);
            if let Some(subs) = o.get("sub_operands").and_then(|x| x.as_array()) {
                for su in subs {
                    push_slot(&mut out, su);
                }
            }
        }
    }
    out
}

/// Bits covered by some other modifier group: windows can straddle (the target
/// `mod_75_4` shares bit 84 with `dtype_fp_84` and bit 77 with opcode_disamb).
pub(super) fn other_group_mask(v: &Value, wins: &[(u32, u32)]) -> u128 {
    let mut m: u128 = 0;
    for g in all_modifier_groups(v) {
        let gw = group_wins(g);
        if gw.is_empty() || gw == wins {
            continue;
        }
        m |= wwrite(0u128, &gw, u128::MAX);
    }
    m
}

/// Project an instruction-bit mask onto a group's packed code bits.
pub(super) fn raw_of_instr_mask(gw: &[(u32, u32)], instr_mask: u128) -> u128 {
    let mut raw: u128 = 0;
    let mut shift = 0u32;
    for &(st, ln) in gw {
        for k in 0..visible_window_len(st, ln, shift) {
            if (instr_mask >> (st + k)) & 1 == 1 {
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

/// Packed bits of `gw` owned by another pinned source. A hard source always
/// counts; a soft group source with windows equal to `gw` is the group itself
/// or a same-window sibling plane, so it is skipped.
pub(super) fn pin_raw_mask(gw: &[(u32, u32)], pins: &[PinSrc]) -> u128 {
    let mut pin_raw: u128 = 0;
    let mut shift = 0u32;
    for &(st, ln) in gw {
        for k in 0..visible_window_len(st, ln, shift) {
            let bit = st + k;
            if pins
                .iter()
                .any(|s| (s.hard || s.wins.as_slice() != gw) && (s.mask >> bit) & 1 == 1)
            {
                pin_raw |= 1u128 << (shift + k);
            }
        }
        shift = shift.saturating_add(ln);
        if shift >= 128 {
            break;
        }
    }
    pin_raw
}

pub(super) fn hard_pin_raw_mask(gw: &[(u32, u32)], pins: &[PinSrc]) -> u128 {
    let mut hard_raw: u128 = 0;
    let mut shift = 0u32;
    for &(st, ln) in gw {
        for k in 0..visible_window_len(st, ln, shift) {
            let bit = st + k;
            if pins.iter().any(|s| s.hard && (s.mask >> bit) & 1 == 1) {
                hard_raw |= 1u128 << (shift + k);
            }
        }
        shift = shift.saturating_add(ln);
        if shift >= 128 {
            break;
        }
    }
    hard_raw
}

/// Among same-string duplicate codes, prefer one agreeing with the word on
/// every pinned bit (STG's `E.128` at 133 and 1157 differ in bit 90, and plain
/// min-code oscillates), else `code0` for soft conflicts. `None` refuses when
/// no code keeps the hard bits: that would be silent byte corruption.
#[allow(clippy::too_many_arguments)]
pub(super) fn pin_adjust_group_code(
    ic: u128,
    g: &Value,
    gw: &[(u32, u32)],
    code0: u128,
    tok_str: &str,
    pins: &[PinSrc],
    fb: &[u64],
    // Same codes as the value-map scan, in the same order, without the walk.
    codes: Option<&[u128]>,
) -> Option<u128> {
    let pin_raw = pin_raw_mask(gw, pins);
    if pin_raw == 0 {
        return Some(code0);
    }
    let cur = wread(ic, gw);
    if (code0 ^ cur) & pin_raw == 0 {
        return Some(code0);
    }
    let cands: Vec<u128> = match codes {
        Some(cs) => cs.to_vec(),
        None => {
            let vals = match g.get("values").and_then(|x| x.as_object()) {
                Some(m) => m,
                None => return Some(code0),
            };
            vals.iter()
                .filter(|(_, tv)| tv.as_str() == Some(tok_str))
                .filter_map(|(vs, _)| vs.parse::<i128>().ok())
                .map(|c| c as u128)
                .collect()
        }
    };
    if let Some(best) = cands
        .iter()
        .copied()
        .filter(|c| (c ^ cur) & pin_raw == 0)
        .min_by_key(|c| (pen_over_flag_bits(gw, *c, fb), *c))
    {
        return Some(best);
    }
    // No candidate keeps every pin: soft conflicts fall back to `code0`, hard ones refuse.
    let hard_raw = hard_pin_raw_mask(gw, pins);
    if (code0 ^ cur) & hard_raw == 0 {
        return Some(code0);
    }
    cands
        .into_iter()
        .filter(|c| (c ^ cur) & hard_raw == 0)
        .min_by_key(|c| (pen_over_flag_bits(gw, *c, fb), *c))
}

/// Move a gated group's context field to a render-neutral member of its
/// gate's `value_in`, then write the value. Head chains alias one token string
/// at several context codes (F2FP `F16.F32.MERGE_C`); when the combo landed
/// outside every gate, no selector option renders. Takes the first `value_in`
/// that fits, renders the token, leaves every other render surface unchanged
/// and writes no value-carrying text window. Only the single
/// `{field, value_in}` clause shape is supported.
pub(super) fn snap_gate_context(
    ic: u128,
    v: &Value,
    g: &Value,
    gwins: &[(u32, u32)],
    val: u128,
    tok: &str,
    ctx: &RepairCtx<'_>,
) -> Option<u128> {
    let when = g.get("emit_when")?.as_array()?;
    if when.len() != 1 {
        return None;
    }
    let c = when[0].as_object()?;
    if c.contains_key("bit") || c.contains_key("op_index") {
        return None;
    }
    let f = c.get("field")?.as_array()?;
    let set = c.get("value_in")?.as_array()?;
    let fw = clause_wins(f);
    let fmask = win_mask(&fw);
    if fmask == 0 {
        return None;
    }
    // Value-carrying text bits are never rewritten; they narrow the reachable
    // `value_in` instead (F2FP_1E3E's context spans op1's register bit 87). Group
    // windows are not pinned: sibling planes blanket the context and their
    // renders are checked exactly below.
    let pin = nongroup_pin_mask(v);
    let mut cands: Vec<u128> = set.iter().filter_map(|x| x.as_u64()).map(u128::from).collect();
    cands.sort_unstable();
    let locked = fmask | win_mask(gwins) | pin;
    if dbg_on() {
        eprintln!("      [gate-snap] tok='{}' cur_ctx={} cands={:?}", tok, wread(ic, &fw), cands);
    }
    for cv in cands {
        let ic2 = wwrite(ic, &fw, cv);
        if wread(ic2, &fw) != cv {
            continue; // value does not fit the field
        }
        if (ic2 ^ ic) & pin != 0 {
            if dbg_on() {
                eprintln!("      [gate-snap] cv={} pinned-bit conflict", cv);
            }
            continue; // this member would rewrite a text-derived bit
        }
        let ic3 = wwrite(ic2, gwins, val);
        if active_group_token(g, ic3).map(|x| x.0) != Some(tok) {
            if dbg_on() {
                eprintln!("      [gate-snap] cv={} gate still closed", cv);
            }
            continue;
        }
        if others_render_neutral(v, g, ic, ic3) {
            return Some(ic3);
        }
        if dbg_on() {
            eprintln!("      [gate-snap] cv={} sibling render broke -> repoint", cv);
        }
        // The context write broke a sibling render, usually a head alias: re-point it.
        if let Some(ic4) = repoint_heads(v, g, ic, ic3, locked, ctx) {
            if active_group_token(g, ic4).map(|x| x.0) == Some(tok)
                && others_render_neutral(v, g, ic, ic4)
            {
                return Some(ic4);
            }
            if dbg_on() {
                eprintln!("      [gate-snap] cv={} repoint failed the re-verify", cv);
            }
        } else if dbg_on() {
            eprintln!("      [gate-snap] cv={} no repoint", cv);
        }
    }
    None
}

/// Re-point each variant-level group whose token the snap changed back to
/// that token, using only codes agreeing with `locked`. `None` if one cannot.
pub(super) fn repoint_heads(
    v: &Value,
    target: &Value,
    orig: u128,
    cur: u128,
    locked: u128,
    ctx: &RepairCtx<'_>,
) -> Option<u128> {
    let mut out = cur;
    let groups = v.get("modifier_groups").and_then(|x| x.as_array())?;
    for h in groups {
        if std::ptr::eq(h, target) {
            continue;
        }
        let want = active_group_token(h, orig).map(|x| x.0);
        if active_group_token(h, out).map(|x| x.0) == want {
            continue;
        }
        let wt = want?; // a group the snap ACTIVATED from nothing: no alias
        let hw = group_wins(h);
        if hw.is_empty() {
            return None;
        }
        let try_code = |out: u128, c: u128| -> Option<u128> {
            let cand = wwrite(out, &hw, c);
            if (cand ^ out) & locked != 0 {
                return None;
            }
            (active_group_token(h, cand).map(|x| x.0) == Some(wt)).then_some(cand)
        };
        // Minimum fitting code: table order shipped a valid but non-canonical alias.
        let mut codes_buf: Vec<u128> = Vec::new();
        if let Some(codes) = ctx.indexed_codes(h, wt) {
            codes_buf.extend(codes.iter().copied());
        } else if let Some(vals) = h.get("values").and_then(|x| x.as_object()) {
            for (vs, tv) in vals {
                if tv.as_str() == Some(wt) {
                    if let Ok(c) = vs.parse::<i128>() {
                        codes_buf.push(c as u128);
                    }
                }
            }
        }
        codes_buf.sort_unstable();
        codes_buf.dedup();
        let mut found: Option<u128> = None;
        for c in codes_buf {
            if let Some(cand) = try_code(out, c) {
                found = Some(cand);
                break;
            }
        }
        out = found?;
    }
    Some(out)
}

/// Value-carrying text bits: `pinned_sources` minus modifier-group windows.
pub(super) fn nongroup_pin_mask(v: &Value) -> u128 {
    let mut m: u128 = 0;
    if let Some(p) = v.get("predicate").filter(|x| py_truthy(x)) {
        if let Some(st) = p.get("start").and_then(|x| x.as_u64()) {
            let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(4);
            m |= wwrite(0, &[(st as u32, ln as u32)], u128::MAX);
        }
    }
    for key in ["opcode", "opcode_parts"] {
        let parts: Vec<&Value> = match v.get(key) {
            Some(Value::Array(a)) => a.iter().collect(),
            Some(x) if py_truthy(x) => vec![x],
            _ => Vec::new(),
        };
        for p in parts {
            let st = p.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if ln > 0 {
                m |= wwrite(0, &[(st, ln)], u128::MAX);
            }
        }
    }
    let slot = |m: &mut u128, o: &Value| {
        *m |= wwrite(0, &wins(o), u128::MAX);
        if let Some(flags) = o.get("flags").and_then(|x| x.as_array()) {
            for f in flags {
                if let Some(b) = f.get("bit").and_then(|x| x.as_u64()).filter(|&b| b < 128) {
                    *m |= 1u128 << b;
                }
            }
        }
        for key in ["reuse_bit", "cnot_bit"] {
            if let Some(b) = o.get(key).and_then(|x| x.as_u64()).filter(|&b| b < 128) {
                *m |= 1u128 << b;
            }
        }
    };
    if let Some(ops) = v.get("operands").and_then(|x| x.as_array()) {
        for o in ops {
            slot(&mut m, o);
            // Both pin sets derive bracket-shape bits from `encode::desc_mode_mask` so they
            // cannot drift (an operand-only mask let a snap flip LDG_1981 bit 76).
            m |= super::super::encode::desc_mode_mask(o);
            if let Some(subs) = o.get("sub_operands").and_then(|x| x.as_array()) {
                for su in subs {
                    slot(&mut m, su);
                    m |= super::super::encode::desc_mode_mask(su);
                }
            }
        }
    }
    m
}

/// Every render surface other than `target` (group tokens, flag bits) reads
/// the same on `a` and `b`.
pub(super) fn others_render_neutral(v: &Value, target: &Value, a: u128, b: u128) -> bool {
    for h in all_modifier_groups(v) {
        if std::ptr::eq(h, target) {
            continue;
        }
        if active_group_token(h, a).map(|x| x.0) != active_group_token(h, b).map(|x| x.0) {
            return false;
        }
    }
    let diff = a ^ b;
    let flag_hit = |flags: Option<&Vec<Value>>| -> bool {
        flags.map_or(false, |fl| {
            fl.iter().any(|f| {
                f.get("bit")
                    .and_then(|x| x.as_u64())
                    .map_or(false, |bit| bit < 128 && (diff >> bit) & 1 == 1)
            })
        })
    };
    if flag_hit(v.get("flags").and_then(|x| x.as_array())) {
        return false;
    }
    if let Some(ops) = v.get("operands").and_then(|x| x.as_array()) {
        for o in ops {
            if flag_hit(o.get("flags").and_then(|x| x.as_array())) {
                return false;
            }
            if let Some(subs) = o.get("sub_operands").and_then(|x| x.as_array()) {
                for su in subs {
                    if flag_hit(su.get("flags").and_then(|x| x.as_array())) {
                        return false;
                    }
                }
            }
        }
    }
    true
}
