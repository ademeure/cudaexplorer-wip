//! Inverting `emit_when` / `emit_force_when`: the assembler's inverse of
//! `regen_core::decoder::conditional_holds`. A condition is a conjunction of
//! clauses; given "this operand is present / absent", write bits that make it
//! hold / fail. Every clause form uses the decoder's precedence (`value_in` >
//! `equals` > `not_equals`, default 0) and degenerate verdicts (target < -1
//! never matches; a clause without bit/field/op_index makes it false). A
//! non-invertible conjunction fails with its shape; a silent fallback would
//! encode the opposite render condition, which only the canonical-decode gate sees.
//!
//! Own-field clauses are skipped for a present operand: `encode_atom` writes
//! its bits afterwards (MOV's `[[72,4]] != -1`). An absent operand whose
//! condition already fails is left alone: touching another clause would invent
//! a modifier (MOV's bit80 `.64`).

use serde_json::Value;

use super::windows::{mask_of, wread, wwrite};

/// The decoder's `cond_target`: `-1` is the all-ones sentinel, other negatives
/// never match.
fn cond_target(t: i64, len: u32) -> Option<u128> {
    if t == -1 {
        Some(mask_of(len))
    } else if t < 0 {
        None
    } else {
        Some(t as u128)
    }
}

/// A field clause's comparison; `None` targets can never be satisfied.
enum Test {
    ValueIn(Vec<u128>),
    Equals(Option<u128>),
    NotEquals(Option<u128>),
}

/// One parsed when-clause.
enum Clause {
    Bit {
        bit: u32,
        want: u128,
    },
    Field {
        ws: Vec<(u32, u32)>,
        width: u32,
        test: Test,
    },
    /// A constant verdict (bit past the word, `bit_equals` >= 2).
    Const(bool),
    /// Evaluable but not invertible: an `op_index` clause reads another operand's bits.
    Opaque(String),
}

/// What a clause needs written to reach a wanted verdict.
enum Demand {
    Write(Vec<(u32, u32)>, u128),
    /// Already guaranteed — nothing to write.
    Nothing,
}

/// A clause field's windows in both decoder spellings (`[s, l]`, `[[s, l], …]`)
/// with its lenient coercion, so we write exactly what `conditional_holds` reads.
pub fn clause_wins(f: &[Value]) -> Vec<(u32, u32)> {
    if f.first().map_or(false, |x| x.is_array()) {
        f.iter()
            .filter_map(|w| w.as_array())
            .map(|p| {
                (
                    p.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    p.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                )
            })
            .collect()
    } else {
        vec![(
            f.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            f.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        )]
    }
}

/// Total width, counting every window like the decoder's `consumed`.
fn clause_width(ws: &[(u32, u32)]) -> u32 {
    ws.iter().fold(0u32, |a, &(_, ln)| a.saturating_add(ln))
}

/// Bitmask of a window list, for own-field overlap tests.
pub fn win_mask(ws: &[(u32, u32)]) -> u128 {
    let mut m: u128 = 0;
    for &(st, ln) in ws {
        if st < 128 && ln > 0 {
            m |= mask_of(ln.min(128 - st)) << st;
        }
    }
    m
}

fn parse_clause(c: &Value) -> Clause {
    // The decoder's precedence: bit, field, op_index, else false.
    if let Some(b) = c.get("bit").and_then(|x| x.as_u64()) {
        let want = c.get("bit_equals").and_then(|x| x.as_u64()).unwrap_or(1);
        if b >= 128 {
            // An out-of-range bit reads 0.
            return Clause::Const(want == 0);
        }
        if want > 1 {
            // One bit never equals 2+.
            return Clause::Const(false);
        }
        return Clause::Bit {
            bit: b as u32,
            want: want as u128,
        };
    }
    if let Some(f) = c.get("field").and_then(|x| x.as_array()) {
        let ws = clause_wins(f);
        let width = clause_width(&ws);
        // `value_in` only when it is an array; non-u64 members never match.
        if let Some(set) = c.get("value_in").and_then(|x| x.as_array()) {
            let vals: Vec<u128> = set.iter().filter_map(|x| x.as_u64()).map(u128::from).collect();
            return Clause::Field {
                ws,
                width,
                test: Test::ValueIn(vals),
            };
        }
        if let Some(eq) = c.get("equals").and_then(|x| x.as_i64()) {
            return Clause::Field {
                ws,
                width,
                test: Test::Equals(cond_target(eq, width)),
            };
        }
        let ne = c.get("not_equals").and_then(|x| x.as_i64()).unwrap_or(0);
        return Clause::Field {
            ws,
            width,
            test: Test::NotEquals(cond_target(ne, width)),
        };
    }
    if c.get("op_index").is_some() {
        return Clause::Opaque(format!("op_index clause {}", c));
    }
    // No bit/field/op_index: false.
    Clause::Const(false)
}

/// Scatter the low bits of `j` onto `mask`'s set bits, LSB-first.
fn deposit(mut j: u128, mut mask: u128) -> u128 {
    let mut out = 0u128;
    while mask != 0 && j != 0 {
        let b = mask & mask.wrapping_neg();
        if j & 1 == 1 {
            out |= b;
        }
        mask ^= b;
        j >>= 1;
    }
    out
}

/// Masks over the packed value (`wread`/`wwrite` order): `(readable, pinned)`,
/// raw positions backed by an in-range bit and those inside `pinned_mask`.
fn field_raw_masks(ws: &[(u32, u32)], pinned_mask: u128) -> (u128, u128) {
    let mut readable = 0u128;
    let mut pinned = 0u128;
    let mut shift = 0u32;
    for &(st, ln) in ws {
        let vis = ln
            .min(128u32.saturating_sub(st))
            .min(128u32.saturating_sub(shift));
        for k in 0..vis {
            readable |= 1u128 << (shift + k);
            if (pinned_mask >> (st + k)) & 1 == 1 {
                pinned |= 1u128 << (shift + k);
            }
        }
        shift = shift.saturating_add(ln);
        if shift >= 128 {
            break;
        }
    }
    (readable, pinned)
}

/// Smallest value in `0..=mask` that is not `t`.
fn first_other(mask: u128, t: u128) -> Option<u128> {
    if t != 0 {
        Some(0)
    } else if mask >= 1 {
        Some(1)
    } else {
        None
    }
}

impl Clause {
    /// The decoder's verdict on `ic`; `None` for `op_index` clauses.
    fn holds(&self, ic: u128) -> Option<bool> {
        match self {
            Clause::Const(b) => Some(*b),
            Clause::Opaque(_) => None,
            Clause::Bit { bit, want } => Some(((ic >> bit) & 1) == *want),
            Clause::Field { ws, test, .. } => {
                let raw = wread(ic, ws);
                Some(match test {
                    Test::ValueIn(set) => set.contains(&raw),
                    Test::Equals(Some(t)) => raw == *t,
                    Test::Equals(None) => false,
                    Test::NotEquals(Some(t)) => raw != *t,
                    Test::NotEquals(None) => false,
                })
            }
        }
    }

    /// A one-line shape for failure reasons.
    fn shape(&self) -> String {
        match self {
            Clause::Const(b) => format!("constant-{} clause", b),
            Clause::Opaque(s) => s.clone(),
            Clause::Bit { bit, want } => format!("bit {} == {}", bit, want),
            Clause::Field { ws, width, test } => {
                let t = match test {
                    Test::ValueIn(s) => format!("value_in {:?}", s),
                    Test::Equals(Some(t)) => format!("equals {}", t),
                    Test::Equals(None) => "equals <unmatchable>".to_string(),
                    Test::NotEquals(Some(t)) => format!("not_equals {}", t),
                    Test::NotEquals(None) => "not_equals <unmatchable>".to_string(),
                };
                format!("field {:?} ({}b) {}", ws, width, t)
            }
        }
    }

    /// What must be written for the clause to reach `want`.
    fn demand(&self, want: bool) -> Result<Demand, String> {
        match self {
            Clause::Const(b) => {
                if *b == want {
                    Ok(Demand::Nothing)
                } else {
                    Err(format!("{} cannot be made {}", self.shape(), want))
                }
            }
            Clause::Opaque(s) => Err(format!("{} is not invertible", s)),
            Clause::Bit { bit, want: w } => Ok(Demand::Write(
                vec![(*bit, 1)],
                if want { *w } else { 1 - *w },
            )),
            Clause::Field { ws, width, test } => {
                let mask = mask_of(*width);
                let v: Option<u128> = match (test, want) {
                    (Test::ValueIn(set), true) => set.iter().copied().filter(|v| *v <= mask).min(),
                    (Test::ValueIn(set), false) => (0..=(set.len() as u128))
                        .find(|v| *v <= mask && !set.contains(v)),
                    (Test::Equals(Some(t)), true) => (*t <= mask).then_some(*t),
                    (Test::Equals(Some(t)), false) => first_other(mask, *t),
                    (Test::Equals(None), true) => None,
                    // Never holds: already violated.
                    (Test::Equals(None), false) | (Test::NotEquals(None), false) => {
                        return Ok(Demand::Nothing)
                    }
                    (Test::NotEquals(None), true) => None,
                    (Test::NotEquals(Some(t)), true) => first_other(mask, *t),
                    (Test::NotEquals(Some(t)), false) => (*t <= mask).then_some(*t),
                };
                match v {
                    Some(v) => Ok(Demand::Write(ws.clone(), v)),
                    None => Err(format!("no {} value for {}", want, self.shape())),
                }
            }
        }
    }

    /// `demand(false)` keeping every pinned bit as the current word has it, for a
    /// clause straddling pinned bits. If no free-bit assignment falsifies it, the
    /// caller must refuse rather than leave the absent construct renderable.
    fn demand_false_pinned(&self, ic: u128, pinned_mask: u128) -> Result<Demand, String> {
        let (ws, test) = match self {
            Clause::Field { ws, test, .. } => (ws, test),
            _ => return self.demand(false),
        };
        let (readable, pinned_raw) = field_raw_masks(ws, pinned_mask);
        if pinned_raw == 0 {
            return self.demand(false);
        }
        let cur = wread(ic, ws);
        let free = readable & !pinned_raw;
        let v: Option<u128> = match test {
            // Never holds: already violated.
            Test::Equals(None) | Test::NotEquals(None) => return Ok(Demand::Nothing),
            Test::Equals(Some(t)) => {
                if cur != *t {
                    return Ok(Demand::Nothing);
                }
                // Flip the lowest free bit.
                (free != 0).then(|| cur ^ (free & free.wrapping_neg()))
            }
            Test::NotEquals(Some(t)) => {
                // Needs the exact target, reachable only if it agrees with the pins.
                ((*t ^ cur) & pinned_raw == 0 && *t & !readable == 0).then_some(*t)
            }
            Test::ValueIn(set) => {
                // |set|+1 distinct candidates guarantee one outside the set (unless the free
                // space is smaller).
                let base = cur & pinned_raw;
                let nfree = free.count_ones();
                (0..=(set.len() as u128))
                    .filter(|j| nfree >= 128 || *j < (1u128 << nfree))
                    .map(|j| base | deposit(j, free))
                    .find(|v| !set.contains(v))
            }
        };
        match v {
            Some(v) => Ok(Demand::Write(ws.clone(), v)),
            None => Err(format!(
                "no pinned-compatible false value for {}",
                self.shape()
            )),
        }
    }
}

/// Apply a demand and verify it reads back, catching contradictory overlaps and
/// bits past the word.
fn apply(ic: u128, ws: &[(u32, u32)], v: u128) -> Option<u128> {
    let out = wwrite(ic, ws, v);
    (wread(out, ws) == v).then_some(out)
}

/// Make conjunction `arr` hold (`want`) or fail on `ic`, or `Err(shape)`.
///
/// `own_mask` is the slot's own windows: those clauses are skipped when
/// asserting and preferred when violating. `pinned_mask` is bits another
/// text-derived writer owns (`desc_mode_bit`), never written here: sm_100a's
/// `2466.ATOM_P_R_desc[UR][RI]_R` gates two same-window subs on `[[90,1]]`, the
/// mode bit itself. A fully pinned condition stays as the pinner set it.
pub fn realize(
    ic: u128,
    arr: &[Value],
    want: bool,
    own_mask: u128,
    pinned_mask: u128,
) -> Result<u128, String> {
    if arr.is_empty() {
        // An empty conjunction is true.
        return if want {
            Ok(ic)
        } else {
            Err("empty when-condition always holds".to_string())
        };
    }
    let clauses: Vec<Clause> = arr.iter().map(parse_clause).collect();
    // Bits this inverter may never touch.
    let is_pinned = |c: &Clause| -> bool {
        match c {
            Clause::Bit { bit, .. } => (pinned_mask >> bit) & 1 == 1,
            Clause::Field { ws, .. } => win_mask(ws) & pinned_mask != 0,
            _ => false,
        }
    };
    if want {
        // Assert each clause the slot's own value does not govern.
        let mut out = ic;
        let mut done: Vec<(Vec<(u32, u32)>, u128)> = Vec::new();
        for c in &clauses {
            if is_pinned(c) {
                continue; // another text-derived writer owns these bits
            }
            if let Clause::Field { ws, .. } = c {
                if win_mask(ws) & own_mask != 0 {
                    continue; // the operand's own value decides this clause
                }
            }
            match c.demand(true)? {
                Demand::Nothing => {}
                Demand::Write(ws, v) => {
                    out = apply(out, &ws, v)
                        .ok_or_else(|| format!("cannot write {} for {}", v, c.shape()))?;
                    done.push((ws, v));
                }
            }
        }
        // Every earlier write must survive the later ones.
        for (ws, v) in &done {
            if wread(out, ws) != *v {
                return Err(format!(
                    "contradictory conjunction: {}",
                    clauses
                        .iter()
                        .map(|c| c.shape())
                        .collect::<Vec<_>>()
                        .join(" AND ")
                ));
            }
        }
        return Ok(out);
    }
    // One false clause suffices; if one already is, write nothing more.
    if clauses.iter().any(|c| c.holds(ic) == Some(false)) {
        return Ok(ic);
    }
    // Violate a clause, preferring the slot's own. A clause is off limits only when
    // pinned bits cover all it reads; a straddling clause is solved on its free bits
    // (dropping it would leave the absent construct renderable).
    let fully_pinned = |c: &Clause| -> bool {
        match c {
            Clause::Bit { bit, .. } => (pinned_mask >> bit) & 1 == 1,
            Clause::Field { ws, .. } => {
                let (readable, pinned) = field_raw_masks(ws, pinned_mask);
                pinned != 0 && pinned == readable
            }
            _ => false,
        }
    };
    let mut order: Vec<&Clause> = Vec::new();
    for c in &clauses {
        if fully_pinned(c) {
            continue;
        }
        if let Clause::Field { ws, .. } = c {
            if win_mask(ws) & own_mask != 0 {
                order.push(c);
            }
        }
    }
    for c in &clauses {
        if !fully_pinned(c) && !order.iter().any(|o| std::ptr::eq(*o, c)) {
            order.push(c);
        }
    }
    if order.is_empty() {
        return Ok(ic);
    }
    let mut why: Vec<String> = Vec::new();
    for c in order {
        match c.demand_false_pinned(ic, pinned_mask) {
            Ok(Demand::Nothing) => return Ok(ic),
            Ok(Demand::Write(ws, v)) => match apply(ic, &ws, v) {
                Some(out) => return Ok(out),
                None => why.push(format!("cannot write {} for {}", v, c.shape())),
            },
            Err(e) => why.push(e),
        }
    }
    Err(format!("no clause can be violated: {}", why.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn arr(v: &Value) -> Vec<Value> {
        v.as_array().unwrap().clone()
    }

    // MOV's lane mask [72,4] renders iff != 0xf, never under `.64` (bit80) or `.SPILL` (bit88).
    fn mov3074() -> Vec<Value> {
        arr(&json!([
            {"field": [[72, 4]], "not_equals": -1},
            {"bit": 80, "bit_equals": 0},
            {"bit": 88, "bit_equals": 0}
        ]))
    }

    #[test]
    fn mov_present_asserts_both_gate_bits_and_skips_own_field() {
        let own = win_mask(&[(72, 4)]);
        // Both gate bits wrong; the mask holds its elide default.
        let ic = (1u128 << 80) | (1u128 << 88) | (0xfu128 << 72);
        let out = realize(ic, &mov3074(), true, own, 0).unwrap();
        assert_eq!((out >> 80) & 1, 0, "bit80 (.64) must be cleared");
        assert_eq!((out >> 88) & 1, 0, "bit88 (.SPILL) must be cleared");
        // The own-field clause is left for encode_atom.
        assert_eq!((out >> 72) & 0xf, 0xf);
    }

    #[test]
    fn mov_absent_is_satisfied_by_the_nonsentinel_default_alone() {
        // The all-ones default already violates `[[72,4]] != -1`, so nothing else is
        // touched: what makes MOV safe.
        let own = win_mask(&[(72, 4)]);
        for b80 in 0..2u128 {
            for b88 in 0..2u128 {
                let ic = (0xfu128 << 72) | (b80 << 80) | (b88 << 88);
                assert_eq!(realize(ic, &mov3074(), false, own, 0).unwrap(), ic);
            }
        }
    }

    #[test]
    fn absent_violates_own_field_in_preference_to_a_foreign_gate_bit() {
        // Mask 5 would render; fix the own field, not `.64`.
        let own = win_mask(&[(72, 4)]);
        let ic = 0x5u128 << 72;
        let out = realize(ic, &mov3074(), false, own, 0).unwrap();
        assert_eq!((out >> 72) & 0xf, 0xf, "own field takes the sentinel");
        assert_eq!((out >> 80) & 1, 0, "no fabricated .64");
        assert_eq!((out >> 88) & 1, 0, "no fabricated .SPILL");
    }

    #[test]
    fn value_in_is_actually_inverted_not_defaulted_to_zero() {
        // Writing 0 would satisfy the `value_in: [0, 2]` clause it should violate.
        let c = arr(&json!([{"field": [[8, 4]], "value_in": [0, 2]}]));
        let out = realize(0, &c, false, 0, 0).unwrap();
        assert_eq!((out >> 8) & 0xf, 1, "smallest non-member");
        let out = realize(0xff00, &c, true, 0, 0).unwrap();
        assert_eq!((out >> 8) & 0xf, 0, "smallest member");
        // A set covering the field cannot be violated.
        let full = arr(&json!([{"field": [[8, 1]], "value_in": [0, 1]}]));
        assert!(realize(0, &full, false, 0, 0).is_err());
    }

    #[test]
    fn equals_clause_is_inverted_on_both_sides() {
        // REDG: a foreign field must equal 1.
        let c = arr(&json!([{"field": [[91, 14]], "equals": 1}]));
        let out = realize(0, &c, true, 0, 0).unwrap();
        assert_eq!((out >> 91) & 0x3fff, 1);
        let out = realize(out, &c, false, 0, 0).unwrap();
        assert_ne!((out >> 91) & 0x3fff, 1);
        // ATOM: `equals: 0` needs a 1 to violate.
        let z = arr(&json!([{"field": [[90, 1]], "equals": 0}]));
        let out = realize(0, &z, false, 0, 0).unwrap();
        assert_eq!((out >> 90) & 1, 1);
    }

    #[test]
    fn equals_minus_one_is_the_all_ones_sentinel() {
        // CCTL: renders iff the field is the sentinel.
        let c = arr(&json!([{"field": [[64, 8]], "equals": -1}]));
        let out = realize(0, &c, true, 0, 0).unwrap();
        assert_eq!((out >> 64) & 0xff, 0xff);
        let out = realize(u128::MAX, &c, false, 0, 0).unwrap();
        assert_ne!((out >> 64) & 0xff, 0xff);
    }

    #[test]
    fn unmatchable_targets_follow_decoder_verdicts() {
        // Target < -1: cannot be asserted, already violated.
        let c = arr(&json!([{"field": [[8, 4]], "equals": -7}]));
        assert!(realize(0, &c, true, 0, 0).is_err());
        assert_eq!(realize(0x1234, &c, false, 0, 0).unwrap(), 0x1234);
        // No bit/field/op_index: false.
        let junk = arr(&json!([{"nonsense": 1}]));
        assert!(realize(0, &junk, true, 0, 0).is_err());
        assert_eq!(realize(9, &junk, false, 0, 0).unwrap(), 9);
    }

    #[test]
    fn op_index_clauses_fail_explicitly_rather_than_silently() {
        let c = arr(&json!([{"op_index": 1, "value_in": [3]}]));
        let e = realize(0, &c, true, 0, 0).unwrap_err();
        assert!(e.contains("op_index"), "{}", e);
        // Nothing to violate: explicit failure too,
        let e = realize(0, &c, false, 0, 0).unwrap_err();
        assert!(e.contains("op_index"), "{}", e);
        // unless a sibling clause can be violated.
        let mixed = arr(&json!([{"op_index": 1, "value_in": [3]}, {"bit": 40}]));
        let out = realize(1u128 << 40, &mixed, false, 0, 0).unwrap();
        assert_eq!((out >> 40) & 1, 0);
    }

    #[test]
    fn contradictory_conjunction_is_reported_not_encoded() {
        // One window, two incompatible demands.
        let c = arr(&json!([
            {"field": [[8, 4]], "equals": 3},
            {"field": [[8, 4]], "equals": 5}
        ]));
        let e = realize(0, &c, true, 0, 0).unwrap_err();
        assert!(e.contains("contradictory"), "{}", e);
        // Compatible overlaps succeed.
        let ok = arr(&json!([
            {"field": [[8, 4]], "equals": 3},
            {"field": [[8, 2]], "equals": 3}
        ]));
        assert!(realize(0, &ok, true, 0, 0).is_ok());
    }

    #[test]
    fn multi_window_fields_read_and_write_lsb_first() {
        // Windows concatenate LSB-first.
        let c = arr(&json!([{"field": [[8, 4], [40, 4]], "equals": 0x5a}]));
        let out = realize(0, &c, true, 0, 0).unwrap();
        assert_eq!((out >> 8) & 0xf, 0xa);
        assert_eq!((out >> 40) & 0xf, 0x5);
        assert_eq!(wread(out, &[(8, 4), (40, 4)]), 0x5a);
    }

    #[test]
    fn bit_clause_degenerate_shapes_are_constants() {
        // A bit past the word reads 0.
        let c = arr(&json!([{"bit": 200, "bit_equals": 0}]));
        assert_eq!(realize(7, &c, true, 0, 0).unwrap(), 7);
        assert!(realize(7, &c, false, 0, 0).is_err());
        let c = arr(&json!([{"bit": 200, "bit_equals": 1}]));
        assert!(realize(7, &c, true, 0, 0).is_err());
        assert_eq!(realize(7, &c, false, 0, 0).unwrap(), 7);
    }

    #[test]
    fn desc_mode_pinned_bits_are_never_written_in_either_direction() {
        // sm_100a ATOM: bit 90 is the desc_mode_bit, so neither sub may touch it;
        // otherwise desc[UR4][R32+imm] flips to [R32+UR4+imm] (40/40 corpus rows failed).
        let pinned = 1u128 << 90;
        let direct = arr(&json!([{"field": [[90, 1]], "equals": 0}]));
        let desc = arr(&json!([{"field": [[90, 1]], "equals": 1}]));
        let ic = 1u128 << 90; // desc mode, as desc_mode_bit wrote it
        // The present sub keeps the mode bit,
        assert_eq!(realize(ic, &direct, true, win_mask(&[(24, 8)]), pinned).unwrap(), ic);
        // and so does the absent sibling, though its clause holds;
        assert_eq!(realize(ic, &desc, false, win_mask(&[(24, 8)]), pinned).unwrap(), ic);
        // unpinned, it is inverted normally.
        assert_ne!(realize(ic, &desc, false, 0, 0).unwrap(), ic);
    }

    #[test]
    fn straddling_clause_is_solved_on_its_free_bits() {
        // A clause reading pinned [24,8] plus free bit 90 is solved, not dropped.
        let c = arr(&json!([{"field": [[24, 8], [90, 1]], "equals": 5}]));
        let pinned = win_mask(&[(24, 8)]);
        let ic = 5u128 << 24; // R5 bound, bit 90 clear -> the clause HOLDS
        let out = realize(ic, &c, false, 0, pinned).unwrap();
        assert_eq!((out >> 24) & 0xff, 5, "pinned bits untouched");
        assert_eq!((out >> 90) & 1, 1, "the free bit is flipped to falsify");
        // Fully pinned keeps the pinner's verdict.
        let full = win_mask(&[(24, 8), (90, 1)]);
        assert_eq!(realize(ic, &c, false, 0, full).unwrap(), ic);
    }

    #[test]
    fn straddling_clause_with_no_free_solution_refuses() {
        let pinned = win_mask(&[(24, 8)]);
        let ic = 5u128 << 24;
        // Both free assignments keep it true: refuse.
        let c = arr(&json!([{"field": [[24, 8], [90, 1]], "value_in": [5, 261]}]));
        assert!(realize(ic, &c, false, 0, pinned).is_err());
        // A not_equals straddle whose falsifier contradicts the pins: refuse too.
        let ne = arr(&json!([{"field": [[24, 8], [90, 1]], "not_equals": 7}]));
        assert!(realize(ic, &ne, false, 0, pinned).is_err());
        // A reachable free-bit non-member succeeds.
        let vi = arr(&json!([{"field": [[24, 8], [90, 1]], "value_in": [5]}]));
        let out = realize(ic, &vi, false, 0, pinned).unwrap();
        assert_eq!((out >> 90) & 1, 1);
        assert_eq!((out >> 24) & 0xff, 5);
    }

    #[test]
    fn empty_conjunction_always_holds() {
        assert_eq!(realize(5, &[], true, 0, 0).unwrap(), 5);
        assert!(realize(5, &[], false, 0, 0).is_err());
    }
}
