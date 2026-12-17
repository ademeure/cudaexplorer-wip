//! Compact bitfield extraction and schema `when` clause compilation/evaluation.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Extract a bit slice `[start, start + length)` from a 128-bit instruction word.
#[inline(always)]
pub const fn bit_field(ic: u128, start: u32, length: u32) -> u128 {
    if length == 0 || start >= 128 {
        return 0;
    }
    (ic >> start) & width_mask(length)
}

/// Mask of `len` low bits (`u128::MAX` when `len >= 128`).
#[inline(always)]
pub const fn width_mask(len: u32) -> u128 {
    if len >= 128 {
        u128::MAX
    } else if len == 0 {
        0
    } else {
        (1u128 << len) - 1
    }
}

/// Concatenate LSB-first `(start, len)` windows into `(value, total_bits)`.
#[inline]
pub fn field_value(windows: &[(u8, u8)], ic: u128) -> (u128, u32) {
    let mut v = 0u128;
    let mut consumed = 0u32;
    for &(st, ln) in windows {
        let st32 = st as u32;
        let ln32 = ln as u32;
        if consumed < 128 {
            v |= bit_field(ic, st32, ln32) << consumed;
        }
        consumed = consumed.saturating_add(ln32);
    }
    (v, consumed)
}

/// Apply signed `value_offset`, preserving all-ones sentinels (`RZ`/`URZ`) and clamping to sentinel.
#[inline]
pub fn apply_value_offset(v: u128, length: u32, off: i64) -> u128 {
    if off == 0 {
        return v;
    }
    let sentinel = width_mask(length);
    if v == sentinel {
        return v;
    }
    let nv = if off < 0 {
        v.saturating_sub(off.unsigned_abs() as u128)
    } else {
        v.saturating_add(off as u128)
    };
    nv.min(sentinel)
}

/// Sign-extend a `len`-bit unsigned value (`0..=64` supported here for offsets).
#[inline]
pub fn sign_extend(v: u128, length: u32) -> i128 {
    match length {
        0 => 0,
        1..=127 => {
            if (v >> (length - 1)) & 1 == 0 {
                v as i128
            } else {
                (v as i128) - (1i128 << length)
            }
        }
        _ => v as i128,
    }
}

/// Pre-compiled atomic condition from `emit_when` / `branch_target.offset_when`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CompiledCond {
    Bit {
        bit: u8,
        equals: u8,
    },
    FieldValueIn {
        windows: Vec<(u8, u8)>,
        set: Vec<u128>,
    },
    FieldEquals {
        windows: Vec<(u8, u8)>,
        target: i64,
    },
    FieldNotEquals {
        windows: Vec<(u8, u8)>,
        target: i64,
    },
    OpValueIn {
        windows: Vec<(u8, u8)>,
        set: Vec<u128>,
    },
    OpEquals {
        windows: Vec<(u8, u8)>,
        target: i64,
    },
    False,
}

/// Parse a `[[start, len], ...]` or `[start, len]` JSON array into windows.
pub fn parse_windows(v: &Value) -> Vec<(u8, u8)> {
    let Some(arr) = v.as_array() else {
        return Vec::new();
    };
    if arr.first().is_some_and(|x| x.is_array()) {
        arr.iter()
            .filter_map(|w| {
                let p = w.as_array()?;
                if p.len() == 2 {
                    Some((p[0].as_u64()? as u8, p[1].as_u64()? as u8))
                } else {
                    None
                }
            })
            .collect()
    } else if arr.len() == 2 {
        match (arr[0].as_u64(), arr[1].as_u64()) {
            (Some(st), Some(ln)) => vec![(st as u8, ln as u8)],
            _ => Vec::new(),
        }
    } else {
        Vec::new()
    }
}

/// Compile a JSON `when` list against an instruction's `operands` array.
pub fn compile_when(when: &Value, operands: Option<&[Value]>) -> Vec<CompiledCond> {
    let Some(arr) = when.as_array() else {
        return vec![CompiledCond::False];
    };
    let mut out = Vec::with_capacity(arr.len());
    for c in arr {
        if let Some(b) = c.get("bit").and_then(|x| x.as_u64()) {
            let eq = c.get("bit_equals").and_then(|x| x.as_u64()).unwrap_or(1) as u8;
            out.push(CompiledCond::Bit {
                bit: b as u8,
                equals: eq,
            });
            continue;
        }
        if let Some(fld) = c.get("field") {
            let windows = parse_windows(fld);
            if let Some(set) = c.get("value_in").and_then(|x| x.as_array()) {
                out.push(CompiledCond::FieldValueIn {
                    windows,
                    set: set.iter().filter_map(|x| x.as_u64().map(|u| u as u128)).collect(),
                });
                continue;
            }
            if let Some(eq) = c.get("equals").and_then(|x| x.as_i64()) {
                out.push(CompiledCond::FieldEquals { windows, target: eq });
                continue;
            }
            let ne = c.get("not_equals").and_then(|x| x.as_i64()).unwrap_or(0);
            out.push(CompiledCond::FieldNotEquals { windows, target: ne });
            continue;
        }
        if let Some(idx) = c.get("op_index").and_then(|x| x.as_u64()).map(|u| u as usize) {
            if let Some(ops) = operands.filter(|o| idx < o.len()) {
                let first_win = ops[idx]
                    .get("bits")
                    .and_then(|b| b.as_array())
                    .and_then(|a| a.first())
                    .map(parse_windows)
                    .unwrap_or_default();
                if first_win.is_empty() {
                    out.push(CompiledCond::False);
                    continue;
                }
                if let Some(set) = c.get("value_in").and_then(|x| x.as_array()) {
                    out.push(CompiledCond::OpValueIn {
                        windows: first_win,
                        set: set.iter().filter_map(|x| x.as_u64().map(|u| u as u128)).collect(),
                    });
                    continue;
                }
                if let Some(eq) = c.get("equals").and_then(|x| x.as_i64()) {
                    out.push(CompiledCond::OpEquals {
                        windows: first_win,
                        target: eq,
                    });
                    continue;
                }
            }
        }
        out.push(CompiledCond::False);
    }
    out
}

#[inline]
fn target_matches(t: i64, len: u32) -> Option<u128> {
    if t == -1 {
        Some(width_mask(len))
    } else if t < 0 {
        None
    } else {
        Some(t as u128)
    }
}

/// Evaluate compiled `when` clauses against instruction word `ic`.
pub fn conds_hold(conds: &[CompiledCond], ic: u128) -> bool {
    for c in conds {
        match c {
            CompiledCond::Bit { bit, equals } => {
                if bit_field(ic, *bit as u32, 1) != (*equals as u128) {
                    return false;
                }
            }
            CompiledCond::FieldValueIn { windows, set } => {
                let (v, _) = field_value(windows, ic);
                if !set.contains(&v) {
                    return false;
                }
            }
            CompiledCond::FieldEquals { windows, target } => {
                let (v, ln) = field_value(windows, ic);
                if target_matches(*target, ln) != Some(v) {
                    return false;
                }
            }
            CompiledCond::FieldNotEquals { windows, target } => {
                let (v, ln) = field_value(windows, ic);
                if target_matches(*target, ln).is_none_or(|t| v == t) {
                    return false;
                }
            }
            CompiledCond::OpValueIn { windows, set } => {
                let (v, _) = field_value(windows, ic);
                if !set.contains(&v) {
                    return false;
                }
            }
            CompiledCond::OpEquals { windows, target } => {
                let (v, ln) = field_value(windows, ic);
                if target_matches(*target, ln) != Some(v) {
                    return false;
                }
            }
            CompiledCond::False => return false,
        }
    }
    true
}
