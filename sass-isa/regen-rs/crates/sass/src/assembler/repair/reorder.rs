//! Order repairs and compound-extra clearing for words whose token multiset already matches.

use super::*;

/// Python `it = iter(order); all(p in it for p in parts)`.
pub(super) fn in_order(parts: &[String], mnem_order: &[String]) -> bool {
    let mut idx = 0usize;
    'parts: for p in parts {
        while idx < mnem_order.len() {
            idx += 1;
            if &mnem_order[idx - 1] == p {
                continue 'parts;
            }
        }
        return false;
    }
    true
}

/// Order repair within one group: re-point a compound value whose parts are out
/// of textual order to the same-multiset sibling that is in order (F2F
/// `BF16.F32` vs `F32.BF16`). Unlike `pin_adjust_group_code`, a soft-pin
/// disagreeing code still wins when it is the only one: staying put is wrong.
pub(super) fn reorder_group_value(
    ic: u128,
    v: &Value,
    mnem_order: &[String],
    pins: &[PinSrc],
    fb: &[u64],
) -> Option<u128> {
    for g in all_modifier_groups(v) {
        let gw = group_wins(g);
        if gw.is_empty() {
            continue;
        }
        let vals = match g.get("values").and_then(|x| x.as_object()) {
            Some(m) => m,
            None => continue,
        };
        let cur_raw = wread(ic, &gw);
        let cur_str = match vals.get(&cur_raw.to_string()).and_then(|x| x.as_str()) {
            Some(s) if !s.is_empty() => s,
            _ => continue,
        };
        let cur_parts: Vec<String> = cur_str.split('.').map(|s| s.to_string()).collect();
        if cur_parts.len() < 2 || in_order(&cur_parts, mnem_order) {
            continue;
        }
        let cur_ctr = TokenBag::from_items(&cur_parts);
        let pin_raw = pin_raw_mask(&gw, pins);
        let hard_raw = hard_pin_raw_mask(&gw, pins);
        let mut best: Option<((bool, i64, i128), u128)> = None;
        for (vs, tv) in vals {
            let ts = match tv.as_str() {
                Some(s) => s,
                None => continue,
            };
            let parts: Vec<String> = ts.split('.').map(|s| s.to_string()).collect();
            if !in_order(&parts, mnem_order) {
                continue;
            }
            let ctr = TokenBag::from_items(&parts);
            if ctr != cur_ctr {
                continue;
            }
            if let Ok(code) = vs.parse::<i128>() {
                // Hard pins are never negotiable; the caller then fails closed.
                if (code as u128 ^ cur_raw) & hard_raw != 0 {
                    continue;
                }
                let key = (
                    (code as u128 ^ cur_raw) & pin_raw != 0,
                    pen_over_flag_bits(&gw, code as u128, fb),
                    code,
                );
                if best.as_ref().map_or(true, |(k, _)| key < *k) {
                    best = Some((key, code as u128));
                }
            }
        }
        if let Some((_, code)) = best {
            return Some(wwrite(ic, &gw, code));
        }
    }
    None
}

/// Smallest code rendering exactly `want`: no hard flips, soft agreement first.
pub(super) fn code_for_value(
    vals: &serde_json::Map<String, Value>,
    want: &str,
    cur_raw: u128,
    gw: &[(u32, u32)],
    pins: &[PinSrc],
    fb: &[u64],
) -> Option<u128> {
    let pin_raw = pin_raw_mask(gw, pins);
    let hard_raw = hard_pin_raw_mask(gw, pins);
    let mut best: Option<((bool, i64, i128), u128)> = None;
    for (vs, tv) in vals {
        if tv.as_str() != Some(want) {
            continue;
        }
        let code = match vs.parse::<i128>() {
            Ok(c) => c,
            Err(_) => continue,
        };
        if (code as u128 ^ cur_raw) & hard_raw != 0 {
            continue;
        }
        let key = (
            (code as u128 ^ cur_raw) & pin_raw != 0,
            pen_over_flag_bits(gw, code as u128, fb),
            code,
        );
        if best.as_ref().map_or(true, |(k, _)| key < *k) {
            best = Some((key, code as u128));
        }
    }
    best.map(|(_, c)| c)
}

/// Order repair across groups, when every token is placed and no single group
/// can re-point. QMUL4's fp8 slots (bits 88, 77, 80) hand `E4M3x4` the first two
/// writers, so `QMUL4.E4M3x4.E2M1x4.E4M3x4` reads back with the last two
/// swapped; swapping the 77/80 codes gives gold (5,505 sm_103a and 5,753 sm_100a
/// rows). Each candidate passes the caller's strict predicate before it is
/// returned, and the swap count is bounded.
#[allow(clippy::too_many_arguments)]
pub(super) fn reorder_across_groups(
    ic: u128,
    v: &Value,
    inst: &LInst,
    ctx: &RepairCtx<'_>,
    order: Option<&Value>,
    lossless: bool,
    unbound: &[usize],
    sub_elide: bool,
    memo: &mut DecodeMemo,
) -> Option<u128> {
    const MAX_SWAPS: usize = 64;
    const MAX_PAIRS: usize = 256;
    // (windows, instruction-bit mask, current raw, current value string, value table)
    let mut slots: Vec<(
        Vec<(u32, u32)>,
        u128,
        u128,
        &str,
        &serde_json::Map<String, Value>,
    )> = Vec::new();
    for g in all_modifier_groups(v) {
        let gw = group_wins(g);
        if gw.is_empty() {
            continue;
        }
        let vals = match g.get("values").and_then(|x| x.as_object()) {
            Some(m) => m,
            None => continue,
        };
        let cur_raw = wread(ic, &gw);
        let cur = match vals.get(&cur_raw.to_string()).and_then(|x| x.as_str()) {
            Some(s) if !s.is_empty() => s,
            _ => continue,
        };
        let mut m: u128 = 0;
        for &(st, ln) in &gw {
            for b in st..st.saturating_add(ln).min(128) {
                m |= 1u128 << b;
            }
        }
        slots.push((gw, m, cur_raw, cur, vals));
    }
    let mut tried = 0usize;
    let mut pairs = 0usize;
    for i in 0..slots.len() {
        for j in (i + 1)..slots.len() {
            if slots[i].3 == slots[j].3 {
                continue; // swapping equal values is a no-op
            }
            // Compare bit masks, not window tuples: a wide tangle group can cover a narrow
            // sibling without sharing a `[start,len]` (F2FP_063E `mod_joint_72_19`).
            if slots[i].1 & slots[j].1 != 0 {
                continue;
            }
            pairs += 1;
            if pairs > MAX_PAIRS {
                return None;
            }
            let ci = match code_for_value(
                slots[i].4, slots[j].3, slots[i].2, &slots[i].0, &ctx.pins, &ctx.fb,
            ) {
                Some(c) => c,
                None => continue,
            };
            let cj = match code_for_value(
                slots[j].4, slots[i].3, slots[j].2, &slots[j].0, &ctx.pins, &ctx.fb,
            ) {
                Some(c) => c,
                None => continue,
            };
            let nic = wwrite(wwrite(ic, &slots[i].0, ci), &slots[j].0, cj);
            if nic == ic {
                continue;
            }
            tried += 1;
            if tried > MAX_SWAPS {
                return None;
            }
            let entry = memo.decode(v, nic, lossless, order);
            let dinst = match &entry.parsed {
                Some((d, _)) => d,
                None => continue,
            };
            if inst_eq_at_ic(dinst, inst, true, v, nic, &ctx.ambiguous_head)
                || elided_eq(v, unbound, nic, dinst, inst, true, &ctx.ambiguous_head)
                || (sub_elide
                    && sub_elided(v, unbound, nic, dinst, inst, true, &ctx.ambiguous_head))
            {
                if dbg_on() {
                    eprintln!(
                        "      [xgroup] swapped {:?}<->{:?} -> {}",
                        slots[i].0, slots[j].0, entry.dec
                    );
                }
                return Some(nic);
            }
        }
    }
    None
}

/// Drop an extra token rendered as one part of a compound value (ATOM's
/// `ADD.EF.F16x2.RN`): re-point the group to the sibling whose parts are the
/// current value's wanted parts. Pin-agreeing codes first (STG must keep 1153,
/// not 129), then the smallest. `None` makes the caller fail closed.
pub(super) fn clear_compound_extra(
    ic: u128,
    v: &Value,
    tok: &str,
    want: &TokenBag,
    pins: &[PinSrc],
    // Dedup mode also re-points a group whose value is the single unwanted token:
    // reaching here means it has no empty code at all.
    dedup: bool,
) -> Option<u128> {
    for g in all_modifier_groups(v) {
        let gw = group_wins(g);
        if gw.is_empty() {
            continue;
        }
        let vals = match g.get("values").and_then(|x| x.as_object()) {
            Some(m) => m,
            None => continue,
        };
        let cur = wread(ic, &gw).to_string();
        let cur_str = match vals.get(&cur).and_then(|x| x.as_str()) {
            Some(s) if !s.is_empty() => s,
            _ => continue,
        };
        // A gate-inactive group renders nothing and cannot be the source.
        if g.get("emit_when").is_some()
            && active_group_token(g, ic).map(|x| x.0) != Some(cur_str)
        {
            continue;
        }
        let cur_parts: Vec<&str> = cur_str.split('.').collect();
        let min_parts = if dedup { 1 } else { 2 };
        if cur_parts.len() < min_parts || !cur_parts.iter().any(|p| *p == tok) {
            continue;
        }
        let mut desired = TokenBag::new();
        for p in &cur_parts {
            if desired.get(p) < want.get(p) {
                desired.add(p, 1);
            }
        }
        let pin_raw = pin_raw_mask(&gw, pins);
        let hard_raw = hard_pin_raw_mask(&gw, pins);
        let cur_raw = wread(ic, &gw);
        let mut best: Option<(bool, i128)> = None;
        for (code_s, tv) in vals {
            let ts = match tv.as_str() {
                Some(s) => s,
                None => continue,
            };
            let parts_ctr = TokenBag::from_dotted(ts);
            if parts_ctr == desired {
                if let Ok(code) = code_s.parse::<i128>() {
                    if (code as u128 ^ cur_raw) & hard_raw != 0 {
                        continue; // hard pins are invariants, not preferences
                    }
                    let key = ((code as u128 ^ cur_raw) & pin_raw != 0, code);
                    if best.map_or(true, |b| key < b) {
                        best = Some(key);
                    }
                }
            }
        }
        // Dedup fallback: no sibling is the wanted subset because the replacement is
        // another token this group owns (the target F2FP `mod_90_1` has only `MERGE_C`
        // and `PACK_AB_MERGE_C`). The decoder dedups the restated token.
        if best.is_none() && dedup {
            for (code_s, tv) in vals {
                let ts = match tv.as_str() {
                    Some(s) if !s.is_empty() => s,
                    _ => continue,
                };
                if ts.split('.').any(|p| p == tok || want.get(p) <= 0) {
                    continue;
                }
                if let Ok(code) = code_s.parse::<i128>() {
                    if (code as u128 ^ cur_raw) & hard_raw != 0 {
                        continue; // hard pins are invariants, not preferences
                    }
                    let key = ((code as u128 ^ cur_raw) & pin_raw != 0, code);
                    if best.map_or(true, |b| key < b) {
                        best = Some(key);
                    }
                }
            }
        }
        if let Some((_, code)) = best {
            return Some(wwrite(ic, &gw, code as u128));
        }
    }
    None
}
