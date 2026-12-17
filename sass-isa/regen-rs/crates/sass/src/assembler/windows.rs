//! Bit-window helpers with the decoder's semantics (first window = LSBs).

use serde_json::Value;

/// Python truthiness of a JSON value; every `.get(...)` gate uses it.
pub fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map_or(true, |f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `(1 << width) - 1`, saturating at width >= 128.
pub fn mask_of(width: u32) -> u128 {
    if width >= 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    }
}

pub fn wins(obj: &Value) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let arr = match obj.get("bits").and_then(|x| x.as_array()) {
        Some(a) => a,
        None => return out,
    };
    for w in arr {
        let pair = match w.as_array() {
            Some(p) if p.len() == 2 => p,
            _ => continue,
        };
        // A window needs an integer start >= 0 (a float is dropped) and a non-zero length.
        let st = match pair[0].as_i64() {
            Some(s) if s >= 0 => s,
            _ => continue,
        };
        let ln = match pair[1].as_i64() {
            Some(l) if l != 0 => l,
            _ => continue,
        };
        out.push((st as u32, ln as u32));
    }
    out
}

pub fn wlen(wins: &[(u32, u32)]) -> u32 {
    wins.iter()
        .fold(0u32, |width, &(_st, ln)| width.saturating_add(ln))
}

pub fn wwrite(mut ic: u128, wins: &[(u32, u32)], value: u128) -> u128 {
    let mut shift: u32 = 0;
    for &(st, ln) in wins {
        let vmask = mask_of(ln);
        let piece = if shift >= 128 {
            0
        } else {
            (value >> shift) & vmask
        };
        if st < 128 {
            let mask = vmask << st; // bits beyond 127 drop, like the final &MASK128
            ic = (ic & !mask) | (piece << st);
        }
        shift = shift.saturating_add(ln);
    }
    ic
}

#[inline]
pub fn wread(ic: u128, wins: &[(u32, u32)]) -> u128 {
    let mut v: u128 = 0;
    let mut shift: u32 = 0;
    for &(st, ln) in wins {
        let piece = if st >= 128 {
            0
        } else {
            (ic >> st) & mask_of(ln)
        };
        if shift < 128 {
            v |= piece << shift;
        }
        shift = shift.saturating_add(ln);
    }
    v
}

/// Bit windows of a modifier group, whether it uses `bits` or start/len.
pub fn group_wins(g: &Value) -> Vec<(u32, u32)> {
    if g.get("bits").map_or(false, py_truthy) {
        return wins(g);
    }
    let ln = g.get("len").map_or(false, py_truthy);
    let st = g.get("start").map_or(true, |s| s.is_null());
    if ln && !st {
        let start = g.get("start").and_then(|x| x.as_i64()).unwrap_or(0);
        let len = g.get("len").and_then(|x| x.as_i64()).unwrap_or(0);
        if start >= 0 && len > 0 {
            return vec![(start as u32, len as u32)];
        }
    }
    Vec::new()
}

/// The groups one slot owns: its truthy `modifier_group`, then every
/// `extra_modifier_groups` entry (what `encode_op_mods` places tokens into).
pub fn slot_groups(slot: &Value) -> Vec<&Value> {
    let mut out: Vec<&Value> = Vec::new();
    if let Some(mg) = slot.get("modifier_group").filter(|x| py_truthy(x)) {
        out.push(mg);
    }
    if let Some(egs) = slot.get("extra_modifier_groups").and_then(|x| x.as_array()) {
        out.extend(egs.iter());
    }
    out
}

/// Would writing `code` into a gated group make the decoder render exactly
/// `want`? Ungated groups answer true. Runs the decoder's own gate
/// (`active_group_token`) on the written word; never re-implement the clause
/// grammar here. Keeps tokens out of gate-failed sibling groups, where they would
/// strand or ship a junk bit (the F2FP {72,88} selector shape).
pub fn gated_group_renders(g: &Value, wins: &[(u32, u32)], ic: u128, code: u128, want: &str) -> bool {
    if g.get("emit_when").is_none() {
        return true;
    }
    let after = wwrite(ic, wins, code);
    regen_core::decoder::active_group_token(g, after).map_or(false, |(t, _, _)| t == want)
}

/// Every modifier group: top-level, per operand with extras, per sub-operand.
pub fn all_modifier_groups<'a>(v: &'a Value) -> Vec<&'a Value> {
    let mut out: Vec<&'a Value> = Vec::new();
    if let Some(gs) = v.get("modifier_groups").and_then(|x| x.as_array()) {
        out.extend(gs.iter());
    }
    if let Some(ops) = v.get("operands").and_then(|x| x.as_array()) {
        for o in ops {
            out.extend(slot_groups(o));
            if let Some(subs) = o.get("sub_operands").and_then(|x| x.as_array()) {
                for su in subs {
                    if let Some(mg) = su.get("modifier_group") {
                        if py_truthy(mg) {
                            out.push(mg);
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn window_roundtrip() {
        let w = vec![(4u32, 8u32), (40u32, 4u32)];
        let ic = wwrite(0, &w, 0xABC);
        assert_eq!(wread(ic, &w), 0xABC);
        assert_eq!(ic, (0xBCu128 << 4) | (0xAu128 << 40));
    }

    #[test]
    fn wins_filters_malformed() {
        // [3,2,9] has three items: dropped.
        let o = json!({"bits": [[8, 6], [null, 4], [-1, 2], [10, 0], [3, 2, 9], "x"]});
        assert_eq!(wins(&o), vec![(8, 6)]);
    }

    #[test]
    fn group_wins_both_shapes() {
        assert_eq!(group_wins(&json!({"bits": [[9, 3]]})), vec![(9, 3)]);
        assert_eq!(group_wins(&json!({"start": 0, "len": 5})), vec![(0, 5)]);
        assert_eq!(group_wins(&json!({"start": 0})), Vec::<(u32, u32)>::new());
        assert_eq!(group_wins(&json!({"len": 5})), Vec::<(u32, u32)>::new());
    }
}
