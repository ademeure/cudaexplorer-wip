//! Variant routing, mirroring `tools/variant_resolve.py::build_resolver`.
//!
//! Variants are indexed by `(opcode_start, opcode_len)` and keyed by
//! `opcode_value`. The rank key is `(-reserved_bits violations, opcode_part
//! specificity, 0, -file_index)`: reserved_bits rank rather than gate, and file
//! order breaks a full tie (serde `preserve_order` matches Python dict order).
//! `decoder::find_variant` shares the rank functions, so audit attribution and
//! decoding agree. The third component is pinned to 0 (`gold_rows` is
//! display-only).
//!
//! File order is migration state, not ISA semantics: the pipeline's
//! route-overlap audit (`_meta.unresolved_route_overlaps`) records every case it
//! decides between differently rendering candidates, and that count must reach zero.
use crate::ctl_legality::ControlLegality;
use crate::decoder::bit_field;
use ahash::{AHashMap, AHashSet};
use serde_json::Value;

/// Does any `routing_disqualify` clause fire for `ic` (mirror of
/// `schema_decode._routing_disqualified`)? `{"field":[s,l],"equals":V}` fires
/// when field == V, `"not_equals":V` when field != V, and a bare `[s,l]` when
/// field != 0. A fired clause drops the variant like an opcode_part mismatch;
/// without the key nothing changes.
pub fn routing_disqualified(v: &Value, ic: u128) -> bool {
    let mut fired = false;
    for_each_dq_clause(v, |c| {
        if c.fires(ic) {
            fired = true;
            false
        } else {
            true
        }
    });
    fired
}

/// `Equals(V)` needs `field != V` for candidacy (the one non-cube form); the
/// other two are equalities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DqKind {
    Equals(u128),
    NotEquals(u128),
    Nonzero,
}

/// One parsed `routing_disqualify` clause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DqClause {
    pub(crate) start: u32,
    pub(crate) len: u32,
    pub(crate) kind: DqKind,
}

impl DqClause {
    /// True iff this clause disqualifies `ic`.
    #[inline]
    pub(crate) fn fires(&self, ic: u128) -> bool {
        let raw = bit_field(ic, self.start, self.len);
        match self.kind {
            DqKind::Equals(v) => raw == v,
            DqKind::NotEquals(v) => raw != v,
            DqKind::Nonzero => raw != 0,
        }
    }
}

/// The one `routing_disqualify` parser. Callback-driven so the per-IC hot path
/// never allocates; `f` returns `false` to stop. Skips: an object without a
/// 2-element `field`; a non-u64 `equals` falls through to `not_equals`, then the
/// bare form; a bare array counts only at length 2.
#[inline]
pub(crate) fn for_each_dq_clause<F: FnMut(DqClause) -> bool>(v: &Value, mut f: F) {
    let clauses = match v.get("routing_disqualify").and_then(|x| x.as_array()) {
        Some(c) => c,
        None => return,
    };
    for c in clauses {
        let parsed = if let Some(obj) = c.as_object() {
            let fld = match obj.get("field").and_then(|x| x.as_array()) {
                Some(f) if f.len() == 2 => f,
                _ => continue,
            };
            let start = fld[0].as_u64().unwrap_or(0) as u32;
            let len = fld[1].as_u64().unwrap_or(0) as u32;
            let kind = if let Some(eq) = obj.get("equals").and_then(|x| x.as_u64()) {
                DqKind::Equals(eq as u128)
            } else if let Some(ne) = obj.get("not_equals").and_then(|x| x.as_u64()) {
                DqKind::NotEquals(ne as u128)
            } else {
                DqKind::Nonzero
            };
            DqClause { start, len, kind }
        } else if let Some(arr) = c.as_array().filter(|a| a.len() == 2) {
            DqClause {
                start: arr[0].as_u64().unwrap_or(0) as u32,
                len: arr[1].as_u64().unwrap_or(0) as u32,
                kind: DqKind::Nonzero,
            }
        } else {
            continue;
        };
        if !f(parsed) {
            return;
        }
    }
}

/// Does every `route_when` clause hold for `ic` (mirror of
/// `schema_decode._route_when_qualified`)? The positive dual of
/// `routing_disqualify`: `{"field": [[s,l], ...], "value_in": [...]}` composes the
/// windows LSB-first like modifier-group `bits` (a bare `[s,l]` is one window),
/// and the variant is a candidate only for values in the set. Without the key
/// the variant always qualifies. Same parse and evaluator as `Resolver::find`.
pub fn route_when_qualified(v: &Value, ic: u128) -> bool {
    match prepare_route_when(v) {
        None => true,
        Some(clauses) => rw_clauses_hold(&clauses, ic),
    }
}

/// One pre-parsed `route_when` clause: valid windows LSB-first and the owned
/// value set. Parsing JSON and scanning `value_in` inside `find` cost 2x on a
/// 54.9M-row audit (sets up to 6,144 values).
#[derive(Debug, Clone)]
pub(crate) struct RwClause {
    pub(crate) windows: Vec<(u32, u32)>,
    pub(crate) set: AHashSet<u128>,
}

/// Pre-parsed `route_when` for out-of-crate hot paths: the assembler's repair
/// must not pick a group code that routes the word away from its variant
/// (the target's split F2FP_0A3E owns selector values {2,3,5,6,7,10,12}, and the
/// min-code pick fell outside). `prepare` once per variant (`None` = no
/// `route_when`), then `holds` per write.
pub struct RouteWhen(Vec<RwClause>);

impl RouteWhen {
    pub fn prepare(v: &Value) -> Option<RouteWhen> {
        prepare_route_when(v).map(RouteWhen)
    }
    pub fn holds(&self, ic: u128) -> bool {
        rw_clauses_hold(&self.0, ic)
    }
    /// OR of every clause's instruction bits, width-guarded against `[0,128]` and
    /// hostile lengths.
    pub fn bits_mask(&self) -> u128 {
        let mut m: u128 = 0;
        for c in &self.0 {
            for &(st, ln) in &c.windows {
                if st >= 128 || ln == 0 {
                    continue;
                }
                let ln = ln.min(128 - st);
                let w = if ln >= 128 { u128::MAX } else { (1u128 << ln) - 1 };
                m |= w << st;
            }
        }
        m
    }
}

/// A candidate with its variant `Value` and prepared `route_when` resolved up
/// front (`None` = always qualifies).
struct Cand<'a> {
    idx: u32,
    vk: &'a str,
    v: &'a Value,
    rw: Option<Vec<RwClause>>,
}

pub struct Resolver<'a> {
    /// (start, len) -> opcode_value -> candidates, sorted for stable order.
    windows: Vec<((u32, u32), AHashMap<u128, Vec<Cand<'a>>>)>,
    /// The schema's `control_legality` table: a veto on the winner, so `find`
    /// returns `None` for a control code the routed variant cannot have.
    ctl: Option<ControlLegality>,
}

/// Opcode-part specificity: `None` when any part mismatches, else the summed
/// part lengths. Shared with `decoder::find_variant`.
pub(crate) fn opcode_parts_score(v: &Value, ic: u128) -> Option<i64> {
    let mut score: i64 = 0;
    let mut matched = true;
    for_each_opcode_part(v, |start, len, value| {
        if bit_field(ic, start, len) != value {
            matched = false;
            return false;
        }
        score += len as i64;
        true
    });
    matched.then_some(score)
}

/// The one `opcode_parts` parser: `(start, len, value)` per part with a
/// `value` (others constrain nothing). `f` returns `false` to stop.
#[inline]
pub(crate) fn for_each_opcode_part<F: FnMut(u32, u32, u128) -> bool>(v: &Value, mut f: F) {
    let Some(parts) = v.get("opcode_parts").and_then(|p| p.as_array()) else {
        return;
    };
    for part in parts {
        let Some(value) = part.get("value").and_then(|x| x.as_u64()) else {
            continue;
        };
        let start = part.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let len = part.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        if !f(start, len, value as u128) {
            return;
        }
    }
}

/// The one `reserved_bits` parser: `(start, len, value)`, missing members 0.
#[inline]
pub(crate) fn for_each_reserved<F: FnMut(u32, u32, u128)>(v: &Value, mut f: F) {
    let Some(rbs) = v.get("reserved_bits").and_then(|x| x.as_array()) else {
        return;
    };
    for rb in rbs {
        f(
            rb.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            rb.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            rb.get("value").and_then(|x| x.as_u64()).unwrap_or(0) as u128,
        );
    }
}

/// reserved_bits violation count: ranks, not gates. Among opcode-equal siblings
/// (RURI, RUR, desc[UR][R]) the form whose reserved_bits the IC satisfies wins.
///
/// Measured, do not "fix" by masking: a variant can pin a bit it also declares
/// as a faithful modifier axis (the sm_75 ST shape), and masking those bits
/// repairs that, but the same pins are elsewhere the only plane separators
/// (sm_89 `LD_R_RUR`/`LD_R_RI`, sm_100a F2FP `:t1`/`:t2`). Against nvdisasm 13.4
/// on all ten arches the mask scored 26 regressions to 10 fixes. The repair
/// belongs in Gen-1's emit (`solve.rs`). Pinned by
/// `faithful_axes_do_not_mask_reserved_violations`.
pub(crate) fn reserved_violations(v: &Value, ic: u128) -> i64 {
    let mut violations: i64 = 0;
    for_each_reserved(v, |start, len, value| {
        if bit_field(ic, start, len) != value {
            violations += 1;
        }
    });
    violations
}

/// The one `route_when` parser. Clauses without a usable `field` or `value_in`
/// are skipped (they cannot fail), unusable windows are skipped without
/// advancing the shift, and non-u64 values are ignored. `None` when absent.
pub(crate) fn prepare_route_when(v: &Value) -> Option<Vec<RwClause>> {
    let clauses = v.get("route_when")?.as_array()?;
    let mut out: Vec<RwClause> = Vec::new();
    for c in clauses {
        let obj = match c.as_object() {
            Some(o) => o,
            None => continue,
        };
        let fld = match obj.get("field").and_then(|x| x.as_array()) {
            Some(f) if !f.is_empty() => f,
            _ => continue,
        };
        let mut windows: Vec<(u32, u32)> = Vec::new();
        if fld[0].is_array() {
            for w in fld {
                let arr = match w.as_array() {
                    Some(a) if a.len() == 2 => a,
                    _ => continue, // skipped window does not advance shift
                };
                windows.push((
                    arr[0].as_u64().unwrap_or(0) as u32,
                    arr[1].as_u64().unwrap_or(0) as u32,
                ));
            }
        } else if fld.len() == 2 {
            windows.push((
                fld[0].as_u64().unwrap_or(0) as u32,
                fld[1].as_u64().unwrap_or(0) as u32,
            ));
        } else {
            continue;
        }
        let set: AHashSet<u128> = match obj.get("value_in").and_then(|x| x.as_array()) {
            Some(s) => s
                .iter()
                .filter_map(|x| x.as_u64().map(|u| u as u128))
                .collect(),
            None => continue,
        };
        out.push(RwClause { windows, set });
    }
    if out.is_empty() {
        // `route_when: []` or all degenerate: always qualifies.
        return Some(Vec::new());
    }
    Some(out)
}

/// Evaluate pre-parsed clauses.
#[inline]
pub(crate) fn rw_clauses_hold(clauses: &[RwClause], ic: u128) -> bool {
    for c in clauses {
        let mut val: u128 = 0;
        let mut shift: u32 = 0;
        for &(st, ln) in &c.windows {
            if shift < 128 {
                val |= bit_field(ic, st, ln) << shift;
            }
            shift = shift.saturating_add(ln);
        }
        if !c.set.contains(&val) {
            return false;
        }
    }
    true
}

impl<'a> Resolver<'a> {
    pub fn build(schema: &'a Value) -> Self {
        let mut by_window: AHashMap<(u32, u32), AHashMap<u128, Vec<Cand<'a>>>> = AHashMap::new();
        if let Some(vars) = schema.get("variants").and_then(|v| v.as_object()) {
            for (idx, (vk, v)) in vars.iter().enumerate() {
                let op = match v.get("opcode").filter(|o| o.is_object()) {
                    Some(o) => o,
                    None => continue,
                };
                let value = match op.get("value").and_then(|x| x.as_u64()) {
                    Some(v) => v as u128,
                    None => continue,
                };
                let start = op.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let len = op.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                by_window
                    .entry((start, len))
                    .or_default()
                    .entry(value)
                    .or_default()
                    .push(Cand {
                        idx: idx as u32,
                        vk: vk.as_str(),
                        v,
                        rw: prepare_route_when(v),
                    });
            }
        }
        // Sorted for identical visit order; the key's `-file_idx` is unique anyway.
        let mut windows: Vec<_> = by_window.into_iter().collect();
        windows.sort_by_key(|(k, _)| *k);
        Self {
            windows,
            ctl: ControlLegality::from_schema(schema),
        }
    }

    /// The best variant for `ic`, or `None`, including when the winner's control
    /// code is refused (nvdisasm refuses it, so no sibling catches it).
    pub fn find(&self, ic: u128) -> Option<&'a str> {
        self.find_checked(ic).ok().flatten()
    }

    /// `find` with the refusal reason: `Ok(None)` when nothing routes, `Err((vk,
    /// rule))` when winner `vk` refuses its control code under a
    /// `ctl_legality::RULES` tag.
    pub fn find_checked(&self, ic: u128) -> Result<Option<&'a str>, (&'a str, &'static str)> {
        let best = match self.best_two(ic).0 {
            Some((vk, _)) => vk,
            None => return Ok(None),
        };
        if let Some(c) = &self.ctl {
            if let Some(rule) = c.check(best, self.variant_of(best, ic), ic) {
                return Err((best, rule));
            }
        }
        Ok(Some(best))
    }

    /// The control-legality table this resolver applies, if any.
    pub fn control_legality(&self) -> Option<&ControlLegality> {
        self.ctl.as_ref()
    }

    /// The variant `Value` of a candidate key that routes `ic`.
    fn variant_of(&self, vk: &str, ic: u128) -> &'a Value {
        for ((start, len), by_val) in &self.windows {
            if let Some(cands) = by_val.get(&bit_field(ic, *start, *len)) {
                if let Some(c) = cands.iter().find(|c| c.vk == vk) {
                    return c.v;
                }
            }
        }
        unreachable!("variant_of: {} is not a candidate for {:#x}", vk, ic)
    }

    /// Every candidate for `ic` with its full route key, in enumeration order.
    /// Allocates, so diagnostic only.
    #[allow(clippy::type_complexity)]
    pub fn candidates(&self, ic: u128) -> Vec<(&'a str, (i64, i64, i64, i64))> {
        let mut out = Vec::new();
        self.for_each_candidate(ic, |vk, key| out.push((vk, key)));
        out
    }

    /// The winner plus the first tied candidate, a view of `find_all_tied` for the
    /// migration audit.
    pub fn find_with_tie(&self, ic: u128) -> (Option<&'a str>, Option<&'a str>) {
        let (winner, tied) = self.find_all_tied(ic);
        (winner, tied.first().copied())
    }

    /// The winner plus every candidate tied with it on `(-violations,
    /// specificity)`, sorted and deduped. A top-2 view misses a lower tied sibling
    /// that renders differently.
    pub fn find_all_tied(&self, ic: u128) -> (Option<&'a str>, Vec<&'a str>) {
        let (best, _) = self.best_two(ic);
        let (bvk, bk) = match best {
            Some(b) => b,
            None => return (None, Vec::new()),
        };
        // A control-code refusal makes the tie moot, as for `find`.
        if let Some(c) = &self.ctl {
            if c.check(bvk, self.variant_of(bvk, ic), ic).is_some() {
                return (None, Vec::new());
            }
        }
        let mut tied: Vec<&'a str> = Vec::new();
        self.for_each_candidate(ic, |vk, key| {
            if vk != bvk && (key.0, key.1, key.2) == (bk.0, bk.1, bk.2) {
                tied.push(vk);
            }
        });
        tied.sort_unstable();
        tied.dedup();
        (Some(bvk), tied)
    }

    /// Best candidate and runner-up by the full route key; strictly greater wins.
    #[allow(clippy::type_complexity)]
    fn best_two(
        &self,
        ic: u128,
    ) -> (
        Option<(&'a str, (i64, i64, i64, i64))>,
        Option<(&'a str, (i64, i64, i64, i64))>,
    ) {
        let mut best: Option<(&'a str, (i64, i64, i64, i64))> = None;
        let mut runner: Option<(&'a str, (i64, i64, i64, i64))> = None;
        self.for_each_candidate(ic, |vk, key| match best {
            None => best = Some((vk, key)),
            Some((_, bk)) if key > bk => {
                runner = best;
                best = Some((vk, key));
            }
            _ => {
                if runner.map_or(true, |(_, rk)| key > rk) {
                    runner = Some((vk, key));
                }
            }
        });
        (best, runner)
    }

    /// The one enumeration and route-key implementation behind `find` and the
    /// diagnostics.
    fn for_each_candidate<F: FnMut(&'a str, (i64, i64, i64, i64))>(&self, ic: u128, mut f: F) {
        for ((start, len), by_val) in &self.windows {
            let val = bit_field(ic, *start, *len);
            let cands = match by_val.get(&val) {
                Some(c) => c,
                None => continue,
            };
            for cand in cands {
                let (idx, vk, v) = (&cand.idx, cand.vk, cand.v);
                let score = match opcode_parts_score(v, ic) {
                    Some(s) => s,
                    None => continue,
                };
                // A fired routing_disqualify drops the variant like an opcode_part mismatch.
                if routing_disqualified(v, ic) {
                    continue;
                }
                // Outside its route_when set the variant is not a candidate.
                if let Some(rw) = &cand.rw {
                    if !rw_clauses_hold(rw, ic) {
                        continue;
                    }
                }
                let violations = reserved_violations(v, ic);
                // Violations rank first: one more opcode bit cannot beat a clean candidate.
                let key = (-violations, score, 0, -(*idx as i64));
                f(vk, key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `LO` (reserved bit 20 clear) outranks `HI` on a clean word, and the table
    /// lists `LO` as a no-write-barrier op.
    fn ctl_schema(with_table: bool) -> Value {
        let mut s = json!({"variants": {
            "LO": {"base_name": "X", "opcode": {"start": 0, "len": 12, "value": 5},
                   "reserved_bits": [{"start": 20, "len": 1, "value": 0}],
                   "operands": [{"kind": "R", "bits": [[24, 8]], "reuse_bit": 122}]},
            "HI": {"base_name": "X", "opcode": {"start": 0, "len": 12, "value": 5},
                   "reserved_bits": [{"start": 20, "len": 1, "value": 1}],
                   "operands": [{"kind": "R", "bits": [[24, 8]], "reuse_bit": 123,
                                 "emit_when": [{"field": [[40, 1]], "equals": 1}]}]}
        }});
        if with_table {
            // One joint class: yield with stall 0 (j = 16) refused.
            let mut hex = "0".repeat(128);
            hex.replace_range(123..124, "1");
            s["control_legality"] = json!({
                "format": "control-legality@1",
                "joint_classes": [hex],
                "joint_default": 0,
                "reuse_slots": 7,
                "absent_slot_needs_no_yield": true,
                "no_write_barrier": ["LO"],
                "no_read_barrier": [],
                "no_wait": []
            });
        }
        s
    }

    #[test]
    fn control_legality_vetoes_the_winner_and_no_sibling_catches_it() {
        let ctl = |sy: u128, wbar: u128, reuse: u128| (sy << 105) | (wbar << 110) | (7u128 << 113) | (reuse << 122);
        let s = ctl_schema(true);
        let r = Resolver::build(&s);
        let legal = 5 | ctl(1, 7, 0);
        assert_eq!(r.find(legal), Some("LO"));
        assert!(crate::decoder::decode_ic(&s, legal).is_some());
        // A joint refusal on the winner; HI does not catch it.
        let sy = 5 | ctl(16, 7, 0);
        assert_eq!(r.find(sy), None);
        assert_eq!(r.find_checked(sy), Err(("LO", "JOINT")));
        assert_eq!(r.find_all_tied(sy), (None, vec![]));
        assert_eq!(crate::decoder::decode_ic(&s, sy), None);
        // WBAR only on the listed variant.
        assert_eq!(r.find_checked(5 | ctl(1, 0, 0)), Err(("LO", "WBAR")));
        assert_eq!(r.find(5 | (1 << 20) | ctl(1, 0, 0)), Some("HI"));
        // ABS: LO prints slot A; HI declares slot B only, printed when bit 40 is set.
        assert_eq!(r.find(5 | ctl(17, 7, 1)), Some("LO"));
        assert_eq!(r.find_checked(5 | (1 << 20) | ctl(17, 7, 1)), Err(("HI", "ABS")));
        assert_eq!(crate::decoder::decode_ic(&s, 5 | (1 << 20) | ctl(17, 7, 1)), None);
        // Without the table these all route as before.
        let s0 = ctl_schema(false);
        let r0 = Resolver::build(&s0);
        for w in [sy, 5 | ctl(1, 0, 0), 5 | (1 << 20) | ctl(17, 7, 1)] {
            assert!(r0.find(w).is_some(), "{w:#x}");
            assert!(crate::decoder::decode_ic(&s0, w).is_some(), "{w:#x}");
        }
    }

    #[test]
    fn disqualify_equals_field() {
        let v = json!({"routing_disqualify": [{"field": [73, 1], "equals": 1}]});
        assert!(!routing_disqualified(&v, 0));
        assert!(routing_disqualified(&v, 1u128 << 73));
        // A different bit set, the guarded bit clear: not disqualified.
        assert!(!routing_disqualified(&v, 1u128 << 50));
    }

    #[test]
    fn disqualify_not_equals_and_legacy_nonzero() {
        let ne = json!({"routing_disqualify": [{"field": [10, 2], "not_equals": 3}]});
        assert!(routing_disqualified(&ne, 0)); // field=0 != 3 -> fires
        assert!(!routing_disqualified(&ne, 3u128 << 10)); // field=3 -> ok
        let legacy = json!({"routing_disqualify": [[40, 24]]});
        assert!(!routing_disqualified(&legacy, 0));
        assert!(routing_disqualified(&legacy, 0x8u128 << 40));
        let bare_obj = json!({"routing_disqualify": [{"field": [40, 24]}]});
        assert!(routing_disqualified(&bare_obj, 0x8u128 << 40));
    }

    #[test]
    fn absent_field_is_inert() {
        // No routing_disqualify: never disqualified.
        let v = json!({"opcode": {"start": 0, "len": 12, "value": 1}});
        assert!(!routing_disqualified(&v, u128::MAX));
        let malformed = json!({"routing_disqualify": [{"field": [200, 1]}]});
        assert!(!routing_disqualified(&malformed, u128::MAX));
    }

    #[test]
    fn route_when_public_wrapper_and_bits_mask() {
        use super::RouteWhen;
        let v = json!({"route_when": [{"field": [[73, 2], [82, 2]], "value_in": [2, 3]}]});
        let rw = RouteWhen::prepare(&v).expect("clauses");
        assert!(rw.holds(1u128 << 74)); // bits(73,74,82,83) = 0b0010 = 2
        assert!(!rw.holds(0));          // 0 not in {2,3}
        assert_eq!(rw.bits_mask(), (0b11u128 << 73) | (0b11u128 << 82));
        // Width-guarded: windows to the top bit and all-bits must not overflow.
        let v = json!({"route_when": [{"field": [[127, 8]], "value_in": [1]}]});
        assert_eq!(RouteWhen::prepare(&v).unwrap().bits_mask(), 1u128 << 127);
        let v = json!({"route_when": [{"field": [[0, 128]], "value_in": [0]}]});
        assert_eq!(RouteWhen::prepare(&v).unwrap().bits_mask(), u128::MAX);
        // No route_when: None, the assembler's fast path.
        assert!(RouteWhen::prepare(&json!({})).is_none());
    }

    #[test]
    fn route_when_membership_and_compose() {
        // Single-window shorthand.
        let v = json!({"route_when": [{"field": [78, 8], "value_in": [0, 6, 64, 70]}]});
        assert!(route_when_qualified(&v, 0)); // field = 0 -> in set
        assert!(route_when_qualified(&v, 6u128 << 78));
        assert!(!route_when_qualified(&v, 8u128 << 78)); // 8 not owned

        // LSB-first: [78,8] -> bits 0-7, [90,1] -> bit 8.
        let m = json!({"route_when": [
            {"field": [[78, 8], [90, 1]], "value_in": [1, 257]}]});
        assert!(route_when_qualified(&m, 1u128 << 78));
        assert!(route_when_qualified(&m, (1u128 << 78) | (1u128 << 90)));
        assert!(!route_when_qualified(&m, 1u128 << 90)); // composed 256: not owned

        // AND across clauses.
        let a = json!({"route_when": [
            {"field": [78, 8], "value_in": [1]},
            {"field": [90, 1], "value_in": [0]}]});
        assert!(route_when_qualified(&a, 1u128 << 78));
        assert!(!route_when_qualified(&a, (1u128 << 78) | (1u128 << 90)));
        // Absent key: always qualifies.
        let none = json!({"opcode": {"start": 0, "len": 12, "value": 1}});
        assert!(route_when_qualified(&none, u128::MAX));
        // Degenerate clauses are skipped.
        for d in [
            json!({"route_when": [{"field": [[78, 4]]}]}),
            json!({"route_when": [{"field": [], "value_in": [3]}]}),
            json!({"route_when": []}),
        ] {
            assert!(route_when_qualified(&d, 0));
            assert!(route_when_qualified(&d, u128::MAX));
        }
        // A malformed window is skipped without advancing the shift.
        let mal = json!({"route_when": [{"field": [[78, 4], [90]], "value_in": [6]}]});
        assert!(route_when_qualified(&mal, 6u128 << 78));
        assert!(!route_when_qualified(&mal, 0));
        // Non-u64 value_in entries are ignored.
        let nonu = json!({"route_when": [{"field": [[78, 4]], "value_in": [6, "x", -1]}]});
        assert!(route_when_qualified(&nonu, 6u128 << 78));
        assert!(!route_when_qualified(&nonu, 1u128 << 78));
        // Out-of-range starts and overflowing widths never panic.
        let wide = json!({"route_when": [{"field": [[200, 1], [0, u32::MAX], [0, u32::MAX]],
                                          "value_in": [0]}]});
        assert!(route_when_qualified(&wide, 0));
        assert!(!route_when_qualified(&wide, u128::MAX));
    }

    #[test]
    fn route_when_value_sets_split_siblings() {
        // Equal specificity, disjoint value sets on one selector: set membership picks
        // (3-op vs 4-op forms of one opcode).
        let schema = json!({"variants": {
            "three_op": {
                "opcode": {"start": 0, "len": 12, "value": 0x23e},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x23e}],
                "route_when": [{"field": [[78, 8]], "value_in": [0, 6]}],
                "gold_rows": 0
            },
            "four_op": {
                "opcode": {"start": 0, "len": 12, "value": 0x23e},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x23e}],
                "route_when": [{"field": [[78, 8]], "value_in": [8, 9]}],
                "gold_rows": 100
            }
        }});
        let r = Resolver::build(&schema);
        assert_eq!(r.find(0x23e), Some("three_op"));
        assert_eq!(r.find(0x23e | (6u128 << 78)), Some("three_op"));
        assert_eq!(r.find(0x23e | (8u128 << 78)), Some("four_op"));
        // A value neither owns: no candidate.
        assert_eq!(r.find(0x23e | (77u128 << 78)), None);
    }

    #[test]
    fn find_with_tie_reports_only_semantic_prefix_ties() {
        // Identical keys: file order decides and the tie is reported.
        let schema = json!({"variants": {
            "a_first": {
                "opcode": {"start": 0, "len": 12, "value": 0x11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x11}],
                "gold_rows": 5
            },
            "b_second": {
                "opcode": {"start": 0, "len": 12, "value": 0x11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x11}],
                "gold_rows": 5
            },
            "c_low_gold": {
                "opcode": {"start": 0, "len": 12, "value": 0x11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x11}],
                "gold_rows": 1
            }
        }});
        let r = Resolver::build(&schema);
        assert_eq!(r.find(0x11), Some("a_first"));
        assert_eq!(r.find_with_tie(0x11), (Some("a_first"), Some("b_second")));
        // gold_rows takes no part in routing, so distinct gold still ties.
        let schema2 = json!({"variants": {
            "hi": {
                "opcode": {"start": 0, "len": 12, "value": 0x11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x11}],
                "gold_rows": 9
            },
            "lo": {
                "opcode": {"start": 0, "len": 12, "value": 0x11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x11}],
                "gold_rows": 2
            }
        }});
        let r2 = Resolver::build(&schema2);
        assert_eq!(r2.find_with_tie(0x11), (Some("hi"), Some("lo")));
        // No candidates -> (None, None).
        assert_eq!(r2.find_with_tie(0x999), (None, None));
    }

    #[test]
    fn find_all_tied_reports_every_tied_candidate() {
        // Four tied siblings: the audit sees all three losers.
        let mk = |gold: i64| {
            json!({
                "opcode": {"start": 0, "len": 12, "value": 0x11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x11}],
                "gold_rows": gold
            })
        };
        let schema = json!({"variants": {
            "a_first": mk(5), "b_second": mk(5), "c_third": mk(5),
            "d_fourth": mk(5), "e_low_gold": mk(1)
        }});
        let r = Resolver::build(&schema);
        let (w, tied) = r.find_all_tied(0x11);
        assert_eq!(w, Some("a_first"));
        // e_low_gold ties as well.
        assert_eq!(tied, vec!["b_second", "c_third", "d_fourth", "e_low_gold"]);
        // find_with_tie stays the first-tied compat view.
        assert_eq!(r.find_with_tie(0x11), (Some("a_first"), Some("b_second")));
        // No tie -> empty set.
        let schema2 = json!({"variants": {"only": mk(5)}});
        let r2 = Resolver::build(&schema2);
        assert_eq!(r2.find_all_tied(0x11), (Some("only"), vec![]));
    }

    #[test]
    fn disqualified_higher_specificity_yields_to_sibling() {
        // `sib` (spec 13) shadows `base` (spec 12) except where bit73=1 disqualifies it.
        let schema = json!({"variants": {
            "sib": {
                "opcode": {"start": 0, "len": 12, "value": 0x3e},
                "opcode_parts": [
                    {"start": 0, "len": 12, "value": 0x3e},
                    {"start": 81, "len": 1, "value": 0}],
                "routing_disqualify": [{"field": [73, 1], "equals": 1}],
                "gold_rows": 0
            },
            "base": {
                "opcode": {"start": 0, "len": 12, "value": 0x3e},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x3e}],
                "gold_rows": 0
            }
        }});
        let r = Resolver::build(&schema);
        // bit73=0 (and bit81=0): sib's higher specificity wins.
        assert_eq!(r.find(0x3e), Some("sib"));
        // bit73=1: sib disqualified -> base wins.
        assert_eq!(r.find(0x3e | (1u128 << 73)), Some("base"));
    }

    #[test]
    fn candidates_enumerates_the_same_set_find_ranks() {
        // `candidates` agrees with `find` and exposes every rank key.
        let schema = json!({"variants": {
            "loose": {
                "opcode": {"start": 0, "len": 12, "value": 0x11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x11}]
            },
            "tight": {
                "opcode": {"start": 0, "len": 12, "value": 0x11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x11},
                                 {"start": 72, "len": 1, "value": 0}]
            },
            "gated": {
                "opcode": {"start": 0, "len": 12, "value": 0x11},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x11}],
                "routing_disqualify": [{"field": [24, 8], "equals": 255}],
                "reserved_bits": [{"start": 48, "len": 4, "value": 3}]
            },
            "elsewhere": {
                "opcode": {"start": 0, "len": 12, "value": 0x12},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x12}]
            }
        }});
        let r = Resolver::build(&schema);
        let mut got: Vec<(&str, i64, i64)> = r
            .candidates(0x11)
            .into_iter()
            .map(|(vk, k)| (vk, k.0, k.1))
            .collect();
        got.sort();
        // `gated` violates its reserved window, `tight` wins on specificity,
        // `elsewhere` is another opcode.
        assert_eq!(got, vec![("gated", -1, 12), ("loose", 0, 12), ("tight", 0, 13)]);
        assert_eq!(r.find(0x11), Some("tight"));
        // Disqualified: not enumerated.
        let ic = 0x11u128 | (255u128 << 24);
        assert!(!r.candidates(ic).iter().any(|(vk, _)| *vk == "gated"));
        // No candidate: empty, and `find` agrees.
        assert!(r.candidates(0x999).is_empty());
        assert_eq!(r.find(0x999), None);
    }

    #[test]
    fn faithful_axes_do_not_mask_reserved_violations() {
        // `uri_like` pins bit 90 inside reserved [87,18] while declaring it a faithful
        // axis (the sm_75 ST shape). The mask that would fix it scored 26 regressions to
        // 10 fixes elsewhere, so the catch-all wins here; re-measure before changing it.
        let uri = json!({
            "opcode": {"start": 0, "len": 12, "value": 0x985},
            "opcode_parts": [
                {"start": 0, "len": 12, "value": 0x985},
                {"start": 77, "len": 1, "value": 0}],
            "reserved_bits": [{"start": 87, "len": 18, "value": 24}],
            "operands": [{"sub_operands": [{"modifier_group": {
                "faithful": true, "start": 90, "len": 1,
                "values": {"0": "U32", "1": "64"}}}]}]
        });
        let ur = json!({
            "opcode": {"start": 0, "len": 12, "value": 0x985},
            "opcode_parts": [{"start": 0, "len": 12, "value": 0x985}],
            "reserved_bits": [{"start": 87, "len": 18, "value": 16}]
        });
        let ic = 0x985u128 | (1u128 << 91); // bit90 = 0 (.U32), bit91 = 1
        assert_eq!(reserved_violations(&uri, ic), 1); // pin NOT masked
        assert_eq!(reserved_violations(&ur, ic), 0);
        let schema = json!({"variants": {"uri_like": uri, "ur_like": ur}});
        let r = Resolver::build(&schema);
        assert_eq!(r.find(ic), Some("ur_like"));
        // bit90 = 1 (.64): the pins flip roles.
        assert_eq!(r.find(ic | (1u128 << 90)), Some("uri_like"));
    }

    #[test]
    fn partial_faithful_tables_do_not_mask_split_plane_pins() {
        // sm_100a F2FP, oracle-verified: t1 and t2 overlap in their faithful tables
        // and only their pins separate the planes.
        let mk = |pin_val: u64| {
            json!({
                "opcode": {"start": 0, "len": 12, "value": 0x63e},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0x63e}],
                "reserved_bits": [{"start": 82, "len": 4, "value": pin_val}],
                "modifier_groups": [{
                    "faithful": true,
                    "bits": [[82,1],[85,1]],
                    "values": {"0": "", "1": "A", "3": "B"}
                }]
            })
        };
        let schema = json!({"variants": {"t1": mk(8), "t2": mk(9)}});
        let r = Resolver::build(&schema);
        let ic = 0x63eu128 | (1u128 << 82) | (1u128 << 85); // [82,4] = 9
        // t2's pin matches; t1's is violated on bit 82, its own composite bit.
        assert_eq!(r.find(ic), Some("t2"));
    }

    #[test]
    fn clean_reserved_domain_beats_dirty_higher_specificity() {
        // A shadow with one more opcode bit but a reserved violation loses to the
        // clean sibling.
        let schema = json!({"variants": {
            "dirty_specific": {
                "opcode": {"start": 0, "len": 12, "value": 0xf66},
                "opcode_parts": [
                    {"start": 0, "len": 12, "value": 0xf66},
                    {"start": 60, "len": 1, "value": 0}],
                "reserved_bits": [{"start": 48, "len": 8, "value": 255}],
                "gold_rows": 0
            },
            "clean_general": {
                "opcode": {"start": 0, "len": 12, "value": 0xf66},
                "opcode_parts": [{"start": 0, "len": 12, "value": 0xf66}],
                "gold_rows": 0
            }
        }});
        let r = Resolver::build(&schema);
        assert_eq!(r.find(0xf66), Some("clean_general"));
        assert_eq!(r.find(0xf66 | (255u128 << 48)), Some("dirty_specific"));
    }

}
