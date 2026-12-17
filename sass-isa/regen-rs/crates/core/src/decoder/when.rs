//! When-clause evaluation, operand presence and the `branch_target` bias law.

use super::*;

/// Does a `when` list hold for `ic` on `v`? The decoder's own gate, exposed for
/// the serve `condholds` op.
pub fn conditional_modifier_holds(v: &Value, ic: u128, when: &Value) -> bool {
    conditional_holds(v, ic, when)
}

/// The bias a `branch_target` adds to `field * scale` for `ic`. On RET it is
/// conditional (sm_100a/103a/107a, 12 of 12): REL (bit 85 = 0) adds 0x10, ABS
/// adds nothing. Without `offset_when` the offset is unconditional; no shipped
/// schema sets it. The clause gets a `Null` operand context, so `op_index`
/// clauses are always false. The assembler inverts this through
/// `branch_target_biases`; keep one owner.
pub fn branch_target_offset(bt: &Value, ic: u128) -> i128 {
    match bt.get("offset_when") {
        Some(when) if !conditional_holds(&Value::Null, ic, when) => 0i128,
        _ => bt.get("offset").and_then(|x| x.as_i64()).unwrap_or(0) as i128,
    }
}

/// Every bias the clause could select, the one for `ic` first. The assembler
/// needs the set: the clause's bits are written by modifiers placed after the
/// operands, so the word it holds is not yet final.
pub fn branch_target_biases(bt: &Value, ic: u128) -> Vec<i128> {
    let full = bt.get("offset").and_then(|x| x.as_i64()).unwrap_or(0) as i128;
    let when = match bt.get("offset_when") {
        Some(w) if full != 0 => w,
        _ => return vec![branch_target_offset(bt, ic)],
    };
    if conditional_holds(&Value::Null, ic, when) {
        vec![full, 0]
    } else {
        vec![0, full]
    }
}

/// Instruction bits a when-list reads. Must not call `offset_when_defect`.
pub(super) fn clause_bits(when: &Value) -> u128 {
    let arr = match when.as_array() {
        Some(a) => a,
        None => return 0,
    };
    let mut mask = 0u128;
    for cond in arr {
        if let Some(b) = cond.get("bit").and_then(|x| x.as_u64()) {
            if b < 128 {
                mask |= 1u128 << b;
            }
            continue;
        }
        if let Some(fld) = cond.get("field").and_then(|x| x.as_array()) {
            let wins: Vec<&Value> = if fld.first().map_or(false, |x| x.is_array()) {
                fld.iter().collect()
            } else {
                vec![cond.get("field").unwrap()]
            };
            for w in wins {
                let p = match w.as_array() {
                    Some(p) if p.len() == 2 => p,
                    _ => continue,
                };
                let (st, ln) = (
                    p[0].as_u64().unwrap_or(0) as u32,
                    p[1].as_u64().unwrap_or(0) as u32,
                );
                if st < 128 && ln > 0 {
                    mask |= width_mask(ln.min(128 - st)) << st;
                }
            }
        }
    }
    mask
}

/// Bits a `branch_target`'s `offset_when` reads (0 when absent or refused); the
/// assembler must settle them before inverting the literal.
pub fn offset_when_bits(bt: &Value) -> u128 {
    if offset_when_defect(bt).is_some() {
        return 0;
    }
    offset_when_read_bits(bt)
}

/// `offset_when_bits` without the defect check, for callers that already ran it.
pub fn offset_when_read_bits(bt: &Value) -> u128 {
    match bt.get("offset_when") {
        Some(w) => clause_bits(w),
        None => 0,
    }
}

/// Why this `offset_when` cannot invert a rendered target, or `None` when the
/// clause is well-formed and live. The Rust half of the P3 ratchet
/// (`tests/test_branch_target_windows.py`). The decoder renders a dead clause
/// with no bias; the assembler must refuse it rather than emit the silently
/// wrong word.
pub fn offset_when_defect(bt: &Value) -> Option<String> {
    let when = bt.get("offset_when")?;
    let arr = match when.as_array() {
        Some(a) => a,
        None => {
            return Some("offset_when is not an array -- evaluator: never holds, bias dead".into())
        }
    };
    if arr.is_empty() {
        return Some(
            "offset_when is EMPTY -- always holds; a dead conditional is not a repair".into(),
        );
    }
    // bit -> demanded value, to catch a conjunction demanding both 0 and 1.
    let mut seen: Vec<(u64, u64)> = Vec::new();
    for cond in arr {
        if !cond.is_object() {
            return Some(format!("clause is not an object: {}", cond));
        }
        if let Some(bv) = cond.get("bit") {
            let b = match bv.as_u64() {
                Some(b) if b < 128 => b,
                _ => return Some(format!("bit out of range: {}", bv)),
            };
            let want = match cond.get("bit_equals") {
                None => 1u64,
                Some(x) => match x.as_u64() {
                    Some(w) if w < 2 => w,
                    _ => return Some(format!("bit_equals must be 0 or 1, got {}", x)),
                },
            };
            match seen.iter().find(|(sb, _)| *sb == b) {
                Some(&(_, prev)) if prev != want => {
                    return Some(format!(
                        "contradictory clauses on bit {} -- conjunction is unsatisfiable, bias dead",
                        b
                    ))
                }
                Some(_) => {}
                None => seen.push((b, want)),
            }
            continue;
        }
        if let Some(fld) = cond.get("field") {
            let windows = match fld.as_array() {
                Some(a) if !a.is_empty() => a,
                _ => return Some("field is not a non-empty list".into()),
            };
            let wins: Vec<&Value> = if windows[0].is_array() {
                windows.iter().collect()
            } else {
                vec![fld]
            };
            // Every window and the packed total must fit the word, as the Python twin
            // requires. `l <= 128 - s` because `s + l` can overflow on hostile input.
            let mut packed: i64 = 0;
            for w in wins {
                let ok = w.as_array().map_or(false, |p| {
                    matches!((p.len(), p.first().and_then(|x| x.as_i64()),
                              p.get(1).and_then(|x| x.as_i64())),
                             (2, Some(s), Some(l)) if (0..128).contains(&s)
                                                      && l > 0 && l <= 128 - s)
                });
                if !ok {
                    return Some(format!(
                        "malformed field window {} -- start must be in [0,128) and \
                         len in (0, 128-start]",
                        w
                    ));
                }
                packed += w[1].as_i64().unwrap_or(0);
                if packed > 128 {
                    return Some(format!(
                        "field packs {} bits across its windows -- more than the word \
                         holds, the top ones can never be read",
                        packed
                    ));
                }
            }
            if let Some(vi) = cond.get("value_in") {
                match vi.as_array() {
                    Some(a) if !a.is_empty() => {
                        // A member that is not an unsigned integer never matches here but would in
                        // Python (`1 in [True]`): refuse it in both.
                        if let Some(bad) = a.iter().find(|x| x.as_u64().is_none()) {
                            return Some(format!(
                                "value_in member {} is not an unsigned int -- unmatchable",
                                bad
                            ));
                        }
                        continue;
                    }
                    _ => return Some("value_in empty -- clause can never hold".into()),
                }
            }
            for key in ["equals", "not_equals"] {
                if let Some(t) = cond.get(key) {
                    let ti = match t.as_i64() {
                        Some(ti) => ti,
                        None => return Some(format!("{} target is not an int: {}", key, t)),
                    };
                    if ti < 0 && ti != -1 {
                        return Some(format!(
                            "{}={} can never match (only -1 is the sentinel)",
                            key, ti
                        ));
                    }
                }
            }
            continue;
        }
        // Neither `bit` nor `field`: the op_index path, false forever on a branch target.
        return Some(
            "clause has neither `bit` nor `field` -- on branch_target the evaluator \
             receives Null here and is permanently false"
                .into(),
        );
    }
    // Per-clause checks do not prove satisfiability (`{bit 85 == 0}` AND `{field
    // [85,1] equals 1}`), and a dead conditional would let the assembler emit the
    // no-bias word. Decide it with the decoder's evaluator over the clause's bits:
    // live iff some assignment holds and some fails. Above `MAX_ENUM` bits refuse
    // (RET's clause is one bit).
    const MAX_ENUM: u32 = 8;
    let mask = clause_bits(when);
    let n = mask.count_ones();
    if n == 0 {
        return Some("offset_when references no instruction bits -- bias dead".into());
    }
    if n > MAX_ENUM {
        return Some(format!(
            "offset_when reads {} instruction bits (cap {}) -- too wide to decide \
             satisfiability, and a branch bias selects on a small selector",
            n, MAX_ENUM
        ));
    }
    let bits: Vec<u32> = (0..128u32).filter(|b| (mask >> b) & 1 == 1).collect();
    let (mut held, mut failed) = (false, false);
    for k in 0..(1u32 << n) {
        let mut ic = 0u128;
        for (i, &b) in bits.iter().enumerate() {
            if (k >> i) & 1 == 1 {
                ic |= 1u128 << b;
            }
        }
        if conditional_holds(&Value::Null, ic, when) {
            held = true;
        } else {
            failed = true;
        }
        if held && failed {
            break;
        }
    }
    if !held {
        return Some(format!(
            "offset_when is UNSATISFIABLE -- no assignment of bits {:?} makes it hold, \
             bias dead",
            bits
        ));
    }
    if !failed {
        return Some(format!(
            "offset_when ALWAYS holds over bits {:?} -- an unconditional bias is not \
             a repair",
            bits
        ));
    }
    None
}

/// Does flag `f`'s `when_bit_set`/`when_bit_clear` hold? The single evaluator
/// for every flag-render site and the roundtrip claimed-mask.
pub fn flag_when_holds(f: &Value, ic: u128) -> bool {
    if let Some(when) = f.get("emit_when") {
        // Raw fields only: no dependence on operand position.
        if !conditional_holds(&Value::Null, ic, when) {
            return false;
        }
    }
    if let Some(b) = f.get("when_bit_set").and_then(|x| x.as_u64()) {
        if bit_field(ic, b as u32, 1) == 0 {
            return false;
        }
    }
    if let Some(b) = f.get("when_bit_clear").and_then(|x| x.as_u64()) {
        if bit_field(ic, b as u32, 1) != 0 {
            return false;
        }
    }
    true
}

/// The when-gated presence of `o` before value elision: `Some(true)` when
/// `emit_force_when` or `emit_when` holds, `Some(false)` for an unforced `emit:
/// "never"` or a failed `emit_when`, `None` when value heuristics decide.
pub fn operand_when_verdict(v: &Value, ic: u128, o: &Value) -> Option<bool> {
    // `emit_force_when` overrides `nonsentinel`/`never`/`emit_when`.
    let forced = o
        .get("emit_force_when")
        .map_or(false, |force| conditional_holds(v, ic, force));
    if forced {
        return Some(true);
    }
    if o.get("emit").and_then(|x| x.as_str()) == Some("never") {
        return Some(false);
    }
    // `emit_when` is the full presence authority when present. It generalizes
    // `nonsentinel` (`not_equals: -1`) and `nonzero`, and covers what they cannot:
    // elide only at raw 7 on a 4-bit pred (BRX/CALL/NANOSLEEP) and bit-gated
    // presence (B2R bit 79, LDL bit 91). Learned by learn_emit_condition.py.
    o.get("emit_when").map(|ew| conditional_holds(v, ic, ew))
}

/// The full presence decision for `o`: the when verdict, then `nonsentinel`
/// (all-ones field) and `nonzero` elision, overridden by a decoration.
pub fn operand_renders(v: &Value, ic: u128, o: &Value) -> bool {
    let when_verdict = operand_when_verdict(v, ic, o);
    if when_verdict == Some(false) {
        return false;
    }
    if o.get("constant_text").and_then(|x| x.as_str()).is_some() {
        return true;
    }
    if when_verdict == Some(true) {
        return true;
    }
    match o.get("emit").and_then(|x| x.as_str()) {
        Some("nonsentinel") => {
            if let Some(arr) = o.get("bits").and_then(|x| x.as_array()) {
                let (fv, flen) = field_value(arr, ic);
                if fv == width_mask(flen) && !operand_decorated(o, v, ic) {
                    return false;
                }
            }
            true
        }
        Some("nonzero") => {
            if let Some(arr) = o.get("bits").and_then(|x| x.as_array()) {
                let (raw, _) = field_value(arr, ic);
                if raw == 0 && !operand_decorated(o, v, ic) {
                    return false;
                }
            }
            true
        }
        _ => true,
    }
}

/// Comparison target for a `len`-bit field: `-1` is all ones; other negatives never match.
pub(super) fn cond_target(t: i64, len: u32) -> Option<u128> {
    if t == -1 {
        Some(width_mask(len))
    } else if t < 0 {
        None
    } else {
        Some(t as u128)
    }
}

pub(super) fn conditional_holds(v: &Value, ic: u128, when: &Value) -> bool {
    let arr = match when.as_array() {
        Some(a) => a,
        None => return false,
    };
    if arr.is_empty() {
        return true;
    }
    let schema_ops = v.get("operands").and_then(|x| x.as_array());
    for cond in arr {
        if let Some(b) = cond.get("bit").and_then(|x| x.as_u64()) {
            let want = cond.get("bit_equals").and_then(|x| x.as_u64()).unwrap_or(1);
            if bit_field(ic, b as u32, 1) != want as u128 {
                return false;
            }
            continue;
        }
        // `field` + `not_equals`: a raw field (single or multi-window, LSB-first) must
        // differ from the target (IMAD.SHL needs [24,8] != 255, i.e. srcA != RZ).
        if let Some(fld) = cond.get("field").and_then(|x| x.as_array()) {
            let (fraw, fln) = if fld.first().map_or(false, |x| x.is_array()) {
                field_value(fld, ic)
            } else {
                let fst = fld.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let fln = fld.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                (bit_field(ic, fst, fln), fln)
            };
            // `value_in` / `equals` on a raw field (the fi_double_hi_when shape).
            if let Some(set) = cond.get("value_in").and_then(|x| x.as_array()) {
                let hit = set
                    .iter()
                    .any(|x| x.as_u64().map_or(false, |u| u as u128 == fraw));
                if !hit {
                    return false;
                }
                continue;
            }
            if let Some(eq) = cond.get("equals").and_then(|x| x.as_i64()) {
                match cond_target(eq, fln) {
                    Some(tgt) if fraw == tgt => continue,
                    _ => return false,
                }
            }
            let ne = cond.get("not_equals").and_then(|x| x.as_i64()).unwrap_or(0);
            match cond_target(ne, fln) {
                Some(tgt) if fraw != tgt => continue,
                _ => return false,
            }
        }
        let idx = match cond.get("op_index").and_then(|x| x.as_u64()) {
            Some(i) => i as usize,
            None => return false,
        };
        let ops = match schema_ops {
            Some(a) => a,
            None => return false,
        };
        if idx >= ops.len() {
            return false;
        }
        let bits = match ops[idx].get("bits").and_then(|x| x.as_array()) {
            Some(a) if !a.is_empty() => a,
            _ => return false,
        };
        let pair = match bits.first().and_then(|x| x.as_array()) {
            Some(p) => p,
            None => return false,
        };
        let st = pair.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let ln = pair.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let raw = bit_field(ic, st, ln);
        // `value_in` on an operand's value: value-dependent modifiers (IMAD.SHL iff
        // the immediate is a power of two in the oracle's set; IMAD.MOV iff 0 or 1).
        if let Some(set) = cond.get("value_in").and_then(|x| x.as_array()) {
            let hit = set
                .iter()
                .any(|x| x.as_u64().map_or(false, |u| u as u128 == raw));
            if !hit {
                return false;
            }
            continue;
        }
        let target = match cond.get("equals").and_then(|x| x.as_i64()) {
            Some(t) => t,
            None => return false,
        };
        match cond_target(target, ln) {
            Some(tgt) if raw == tgt => {}
            _ => return false,
        }
    }
    true
}
