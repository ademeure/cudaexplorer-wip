//! Schema-driven SASS decoder, the canonical renderer, pinned byte for byte by
//! `tests/parity_decoder.rs`. [`decode_ic`] returns what nvdisasm would print,
//! or `None` when no variant matches. Embed `tools/modifier_order.json` as
//! `schema["_modifier_order"]` for canonical modifier order.

use serde_json::Value;
use std::collections::BTreeMap;

mod float;
pub use float::*;
mod operand;
pub use operand::*;
mod when;
pub use when::*;
#[cfg(test)]
mod tests;

/// The one `length`-bit field extractor. Public because private copies multiplied
/// and some dropped the guard.
#[inline(always)]
pub fn bit_field(ic: u128, start: u32, length: u32) -> u128 {
    // A window at or past bit 128 reads 0 (`schema::bit_fit` has the same guard).
    if length == 0 || start >= 128 {
        return 0;
    }
    (ic >> start) & width_mask(length)
}

/// All-ones mask of `len` bits. The guard is `>= 128`, not 127.
#[inline(always)]
pub fn width_mask(len: u32) -> u128 {
    if len >= 128 {
        u128::MAX
    } else {
        (1u128 << len) - 1
    }
}

/// `(value, total_length)` of `[start, len]` windows, LSB-first in declared order.
fn field_value(bits: &[Value], ic: u128) -> (u128, u32) {
    let mut v: u128 = 0;
    let mut consumed: u32 = 0;
    for w in bits {
        let arr = match w.as_array() {
            Some(a) => a,
            None => continue,
        };
        let st = arr.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let ln = arr.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        if consumed < 128 {
            v |= bit_field(ic, st, ln) << consumed;
        }
        consumed = consumed.saturating_add(ln);
    }
    (v, consumed)
}

/// Packed value of a group: `bits` windows (bits[0] is the LSB) or `start`/`len`.
fn group_value(g: &Value, ic: u128) -> u128 {
    if let Some(bits) = g.get("bits").and_then(|v| v.as_array()) {
        return field_value(bits, ic).0;
    }
    let st = g.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let ln = g.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    bit_field(ic, st, ln)
}

/// Apply a `value_offset`: the all-ones sentinel (RZ/URZ) stays, and the result
/// saturates at the sentinel instead of wrapping.
fn apply_value_offset(v: u128, length: u32, off: i64) -> u128 {
    if off == 0 {
        return v;
    }
    let sentinel: u128 = width_mask(length);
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

// (lead, trail) wrappers, in nesting order. Public for the roundtrip
// claimed-mask: a pre-wrapped flag on an elided sentinel leaves no trace
// (`!UPT` elides whole).
pub fn pre_modifier_wrap(name: &str) -> Option<(&'static str, &'static str)> {
    match name {
        "cABS" => Some(("|", "|")),
        "cNEG" => Some(("-", "")),
        "cNOT" => Some(("!", "")),
        "cINV" => Some(("~", "")),
        _ => None,
    }
}

/// `^(INVALID\d*|UNKNOWN\d*|\?+.*)$`.
fn is_suppressed_mod_value(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let bytes = name.as_bytes();
    // INVALID\d* — INVALID followed by zero or more digits; rest must be digits or empty.
    if let Some(rest) = name.strip_prefix("INVALID") {
        return rest.chars().all(|c| c.is_ascii_digit());
    }
    if let Some(rest) = name.strip_prefix("UNKNOWN") {
        return rest.chars().all(|c| c.is_ascii_digit());
    }
    if bytes[0] == b'?' {
        return true;
    }
    false
}

/// The rendered token of a modifier group on `ic`: its value's name when
/// non-empty and not a suppressed reserved name, unless the group is `faithful`
/// (oracle-verified spellings, INVALID and ??? included). An `emit_when` gate can
/// make the token conditional. Returns `(token, value, faithful)`. Every
/// modifier-group render site goes through this.
pub fn active_group_token(g: &Value, ic: u128) -> Option<(&str, u128, bool)> {
    // A table names a value's token, not whether it renders in every operand
    // state; oracle-derived groups can carry an emission gate (conversion
    // constant-bank half and byte selectors). Kept here so rendering and
    // decorated-operand presence agree.
    let faithful = g.get("faithful").and_then(|x| x.as_bool()).unwrap_or(false);
    let val = group_value(g, ic);
    let name = g
        .get("values")
        .and_then(|m| m.get(val.to_string()))
        .and_then(|x| x.as_str())?;
    if name.is_empty() || (!faithful && is_suppressed_mod_value(name)) {
        return None;
    }
    if let Some(when) = g.get("emit_when") {
        if !conditional_holds(&Value::Null, ic, when) {
            return None;
        }
    }
    Some((name, val, faithful))
}

/// `.reuse` needs the operand's `reuse_bit` and the variant's `reuse_gate_bit`
/// (sm_103a bit 109: no `.reuse` anywhere when it is 0).
fn reuse_active(o: &Value, v: &Value, ic: u128) -> bool {
    let rb = match o.get("reuse_bit").and_then(|x| x.as_u64()) {
        Some(b) => b,
        None => return false,
    };
    let gate_ok = v
        .get("reuse_gate_bit")
        .and_then(|x| x.as_u64())
        .map_or(true, |gb| bit_field(ic, gb as u32, 1) != 0);
    gate_ok && bit_field(ic, rb as u32, 1) != 0
}

thread_local! {
    static LOSSLESS_FI: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

/// Field-slot anchoring; `SCHEMA_DECODE_FIELD_ANCHOR=0` disables it. The
/// thread-local [`set_field_anchor`] override (per request in `sass serve`) wins.
fn field_anchor_enabled() -> bool {
    if let Some(o) = FIELD_ANCHOR_OVERRIDE.with(|c| c.get()) {
        return o;
    }
    static FA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FA.get_or_init(|| std::env::var("SCHEMA_DECODE_FIELD_ANCHOR").map_or(true, |v| v != "0"))
}

thread_local! {
    static FIELD_ANCHOR_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Override the field-anchor gate for this thread (`None` = env); returns the previous.
pub fn set_field_anchor(on: Option<bool>) -> Option<bool> {
    FIELD_ANCHOR_OVERRIDE.with(|c| c.replace(on))
}

/// This thread's field-anchor override, so a worker pool can carry it.
#[must_use]
pub fn field_anchor_override() -> Option<bool> {
    FIELD_ANCHOR_OVERRIDE.with(|c| c.get())
}

/// RAII guard: overrides the field-anchor gate until drop (None = env default).
pub struct FieldAnchorGuard(Option<bool>);
impl FieldAnchorGuard {
    pub fn new(on: Option<bool>) -> Self {
        Self(set_field_anchor(on))
    }
}
impl Drop for FieldAnchorGuard {
    fn drop(&mut self) {
        set_field_anchor(self.0);
    }
}

/// Field-slot anchor for a group token with full value `name`: the max rank over
/// the value's parts and every sibling value. Max, because compound siblings
/// can lead with an early-slot token (ATOM's `E.64`). Allocation-free: this sits
/// in the 9M-row audit loop.
fn field_anchor(g: &Value, name: &str, rank: &ahash::AHashMap<&str, usize>) -> Option<usize> {
    let mut best: Option<usize> = None;
    let consider = |s: &str, best: &mut Option<usize>| {
        if let Some(r) = rank.get(s) {
            if best.map_or(true, |b| *r > b) {
                *best = Some(*r);
            }
        }
    };
    for p in name.split('.') {
        consider(p, &mut best);
    }
    if let Some(values) = g.get("values").and_then(|x| x.as_object()) {
        for val in values.values() {
            if let Some(s) = val.as_str() {
                if s.is_empty() || s == name {
                    continue;
                }
                consider(s, &mut best);
                if let Some((first, _)) = s.split_once('.') {
                    consider(first, &mut best);
                }
            }
        }
    }
    best
}

/// Re-order tokens into canonical render order: the variant's `modifier_order`,
/// else the schema table by mnemonic. `anchors[i]` = (group, full value) for
/// group tokens.
fn order_modifiers(
    base_name: &str,
    tokens: Vec<String>,
    anchors: Vec<Option<(&Value, &str)>>,
    per_variant: Option<&Value>,
    schema_order: Option<&Value>,
) -> Vec<String> {
    let order_arr: Option<&[Value]> = per_variant
        .and_then(|x| x.as_array())
        .map(|a| a.as_slice())
        .or_else(|| {
            schema_order
                .and_then(|m| m.get(base_name))
                .and_then(|x| x.as_array())
                .map(|a| a.as_slice())
        });
    let order: Vec<&str> = match order_arr {
        Some(a) => a.iter().filter_map(|v| v.as_str()).collect(),
        None => return tokens,
    };
    if order.is_empty() {
        return tokens;
    }
    // Keyed lookups only, so map order cannot leak.
    let mut rank: ahash::AHashMap<&str, usize> =
        ahash::AHashMap::with_capacity(order.len());
    for (i, t) in order.iter().enumerate() {
        rank.insert(*t, i);
    }
    // Ranked tokens by rank; unranked after, in original order, except:
    // 1. Field-slot anchor: an unranked value of a field renders in that field's
    //    slot (`LDG.E.INVALID7.U8`, `REDG.E.ADD.INVALID6.STRONG.GPU`).
    // 2. A reserved token without an anchor (INVALIDn/???n) stays at its gathered
    //    position, right after the ranked token before it.
    let is_reserved = |t: &str| {
        t.starts_with("???")
            || (t.starts_with("INVALID")
                && t.len() > 7
                && t[7..].chars().all(|c| c.is_ascii_digit()))
            || (t.starts_with("UNKNOWN")
                && t.len() > 7
                && t[7..].chars().all(|c| c.is_ascii_digit()))
    };
    let use_anchor = field_anchor_enabled();
    let order_len = order.len() as isize;
    let mut keys: Vec<(isize, u8, usize)> = Vec::with_capacity(tokens.len());
    let mut prev: isize = -1;
    for (i, t) in tokens.iter().enumerate() {
        match rank.get(t.as_str()) {
            Some(r) => {
                prev = *r as isize;
                keys.push((*r as isize, 0, i));
            }
            None => {
                let anchor = if use_anchor {
                    anchors
                        .get(i)
                        .copied()
                        .flatten()
                        .and_then(|(g, name)| field_anchor(g, name, &rank))
                } else {
                    None
                };
                match anchor {
                    Some(a) => keys.push((a as isize, 1, i)), // field slot: right after the anchor rank
                    None if is_reserved(t) => keys.push((prev, 1, i)),
                    None => keys.push((order_len, 2, i)),
                }
            }
        }
    }
    let mut indexed: Vec<((isize, u8, usize), String)> = keys.into_iter().zip(tokens).collect();
    indexed.sort_by(|a, b| a.0.cmp(&b.0));
    indexed.into_iter().map(|(_, t)| t).collect()
}

// find_variant: schema-level lookup, not the resolver in
// `tools/variant_resolve.py`.

fn find_variant<'a>(schema: &'a Value, ic: u128) -> Option<&'a Value> {
    let variants = schema.get("variants").and_then(|x| x.as_object())?;
    let mut best: Option<(&str, &Value)> = None;
    // resolver.rs key order: violations dominate specificity, file order breaks ties.
    let mut best_key: (i64, i64, i64, i64) = (i64::MIN, i64::MIN, 0, i64::MIN);
    for (idx, (vk, v)) in variants.iter().enumerate() {
        let op = match v.get("opcode") {
            Some(o) => o,
            None => continue,
        };
        let st = op.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let ln = op.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let val = match op.get("value").and_then(|x| x.as_u64()) {
            Some(v) => v as u128,
            None => continue,
        };
        if bit_field(ic, st, ln) != val {
            continue;
        }
        // Each ranking rule shares its implementation with `Resolver::find`, so the
        // decoder and the resolver cannot disagree.
        let extra = match crate::resolver::opcode_parts_score(v, ic) {
            Some(s) => s,
            None => continue,
        };
        if crate::resolver::routing_disqualified(v, ic) {
            continue;
        }
        if !crate::resolver::route_when_qualified(v, ic) {
            continue;
        }
        let violations = crate::resolver::reserved_violations(v, ic);
        let key = (-violations, extra, 0, -(idx as i64));
        if key > best_key {
            best_key = key;
            best = Some((vk.as_str(), v));
        }
    }
    // The control-code veto on the winner, as in `Resolver::find`.
    let (vk, v) = best?;
    if crate::ctl_legality::check_in_schema(schema, vk, v, ic).is_some() {
        return None;
    }
    Some(v)
}

/// Decode an IC against `schema`; `None` when no variant matches.
pub fn decode_ic(schema: &Value, ic: u128) -> Option<String> {
    let v = find_variant(schema, ic)?;
    let modifier_order_table = schema.get("_modifier_order");
    Some(decode_with_variant(v, ic, modifier_order_table))
}

/// One rendered operand and the separator before it (`operands[0].sep` is not printed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedOperand {
    pub text: String,
    pub sep: String,
}

/// The structured pieces of a decode; `render()` is the only joiner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedParts {
    /// Predicate prefix without trailing space (`"@!P0"`), empty when none.
    pub pred: String,
    pub base_name: String,
    /// Header modifier tokens in canonical order.
    pub mods: Vec<String>,
    pub operands: Vec<DecodedOperand>,
}

impl DecodedParts {
    pub fn render(&self) -> String {
        let mut out = String::new();
        if !self.pred.is_empty() {
            out.push_str(&self.pred);
            out.push(' ');
        }
        out.push_str(&self.base_name);
        for tok in &self.mods {
            out.push('.');
            out.push_str(tok);
        }
        if self.operands.is_empty() {
            out.push(';');
            return out;
        }
        out.push(' ');
        out.push_str(&self.operands[0].text);
        for o in &self.operands[1..] {
            out.push_str(&o.sep);
            out.push_str(&o.text);
        }
        out.push(';');
        out
    }
}

/// Decode with an explicit variant, for a caller that already routed the IC.
pub fn decode_with_variant(v: &Value, ic: u128, schema_order: Option<&Value>) -> String {
    decode_parts_with_variant(v, ic, schema_order).render()
}

/// Structured-parts decode (the serve `decparts` op).
pub fn decode_parts_with_variant(
    v: &Value,
    ic: u128,
    schema_order: Option<&Value>,
) -> DecodedParts {
    // Predicate prefix.
    let mut pred = String::new();
    if let Some(p) = v.get("predicate") {
        let st = p.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let pval = bit_field(ic, st, ln) as u64;
        if pval != 7 {
            let inv = if (pval & 0x8) != 0 { "!" } else { "" };
            let kind = match p.get("kind").and_then(|x| x.as_str()) {
                Some(k) => k.to_string(),
                None => {
                    let base = v.get("base_name").and_then(|x| x.as_str()).unwrap_or("");
                    if base.starts_with('U') {
                        "UP".to_string()
                    } else {
                        "P".to_string()
                    }
                }
            };
            let n = pval & 0x7;
            let tok = if n == 7 {
                "T".to_string()
            } else {
                format!("{}", n)
            };
            pred = format!("@{}{}{}", inv, kind, tok);
        }
    }

    let base_name = v.get("base_name").and_then(|x| x.as_str()).unwrap_or("");

    // Source key: which feature emitted a token.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Src {
        Const,
        Group(Option<String>, usize),
        Cond(usize, usize),
        Flag,
    }
    // Group tokens carry (group, full value) for field-slot anchoring.
    let mut mod_tokens_src: Vec<(String, Src, Option<(&Value, &str)>)> = Vec::new();

    // Routed tokens (per slot key).
    let mut routed_tokens: BTreeMap<String, Vec<String>> = BTreeMap::new();

    // Constant modifiers.
    if let Some(arr) = v.get("constant_modifiers").and_then(|x| x.as_array()) {
        for tok in arr {
            if let Some(s) = tok.as_str() {
                mod_tokens_src.push((s.to_string(), Src::Const, None));
            }
        }
    }

    // Modifier groups.
    if let Some(groups) = v.get("modifier_groups").and_then(|x| x.as_array()) {
        for g in groups {
            let (name, val, faithful) = match active_group_token(g, ic) {
                Some(t) => t,
                None => continue,
            };
            let key = val.to_string();
            // Per-value attach trumps group-level attach.
            let slot: Option<String> = g
                .get("value_attach")
                .and_then(|m| m.get(&key))
                .and_then(|x| x.as_str())
                .map(String::from)
                .or_else(|| {
                    g.get("attach")
                        .and_then(|x| x.get("slot"))
                        .and_then(|x| x.as_str())
                        .map(String::from)
                });
            // Multi-emission identity: a string id always counts; a numeric id only with
            // the group's `multiemit: true` marker (HSET2's dual INVALID3). Gold needs both
            // behaviours on identical shapes, so the schema decides.
            let gid = match g.get("id").and_then(|x| x.as_str()) {
                Some(s) => Some(s.to_string()),
                None if g
                    .get("multiemit")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false) =>
                {
                    g.get("id").map(|x| x.to_string())
                }
                None => None,
            };
            let compound = g.get("compound").and_then(|x| x.as_bool()).unwrap_or(false);
            let parts: Vec<String> = if compound {
                vec![name.to_string()]
            } else {
                name.split('.').map(String::from).collect()
            };
            for (pos, tok) in parts.into_iter().enumerate() {
                if tok.is_empty() || (!faithful && is_suppressed_mod_value(&tok)) {
                    continue;
                }
                if let Some(s) = &slot {
                    routed_tokens.entry(s.clone()).or_default().push(tok);
                } else {
                    mod_tokens_src.push((tok, Src::Group(gid.clone(), pos), Some((g, name))));
                }
            }
        }
    }

    // Flags.
    if let Some(flags) = v.get("flags").and_then(|x| x.as_array()) {
        for f in flags {
            if f.get("status").and_then(|x| x.as_str()) == Some("ignored") {
                continue;
            }
            let bit = f.get("bit").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if bit_field(ic, bit, 1) == 0 || !flag_when_holds(f, ic) {
                continue;
            }
            let name = match f.get("name").and_then(|x| x.as_str()) {
                Some(n) => n.to_string(),
                None => continue,
            };
            mod_tokens_src.push((name, Src::Flag, None));
        }
    }

    // Conditional modifiers.
    let mut cond_emitted_tokens: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    if let Some(conds) = v.get("conditional_modifiers").and_then(|x| x.as_array()) {
        let empty_when = Value::Array(Vec::new());
        for (ci, cond) in conds.iter().enumerate() {
            let when = cond.get("when").unwrap_or(&empty_when);
            if conditional_holds(v, ic, when) {
                let t = cond.get("token").and_then(|x| x.as_str()).unwrap_or("");
                if t.is_empty() {
                    continue;
                }
                for (pos, sub) in t.split('.').enumerate() {
                    if sub.is_empty() || is_suppressed_mod_value(sub) {
                        continue;
                    }
                    mod_tokens_src.push((sub.to_string(), Src::Cond(ci, pos), None));
                    cond_emitted_tokens.insert(sub.to_string());
                }
            }
        }
    }

    // Suppress flag/const emissions of tokens a cond already emitted.
    if !cond_emitted_tokens.is_empty() {
        mod_tokens_src.retain(|(tok, src, _anc)| {
            if !cond_emitted_tokens.contains(tok) {
                return true;
            }
            !matches!(src, Src::Flag | Src::Const)
        });
    }

    // Multi-emit dedup: token -> distinct (gid, pos) sources of groups with an id.
    let mut group_distinct: BTreeMap<String, std::collections::BTreeSet<(String, usize)>> =
        BTreeMap::new();
    let mut cond_positions: BTreeMap<String, BTreeMap<usize, std::collections::BTreeSet<usize>>> =
        BTreeMap::new();
    for (tok, src, _anc) in &mod_tokens_src {
        match src {
            Src::Group(Some(gid), pos) => {
                group_distinct
                    .entry(tok.clone())
                    .or_default()
                    .insert((gid.clone(), *pos));
            }
            Src::Cond(ci, pos) => {
                cond_positions
                    .entry(tok.clone())
                    .or_default()
                    .entry(*ci)
                    .or_default()
                    .insert(*pos);
            }
            _ => {}
        }
    }
    let mut multi_max: BTreeMap<String, usize> = BTreeMap::new();
    for (t, s) in &group_distinct {
        if s.len() >= 2 {
            let cur = multi_max.get(t).copied().unwrap_or(0);
            multi_max.insert(t.clone(), cur.max(s.len()));
        }
    }
    for (t, by_ci) in &cond_positions {
        let m = by_ci.values().map(|p| p.len()).max().unwrap_or(0);
        if m >= 2 {
            let cur = multi_max.get(t).copied().unwrap_or(0);
            multi_max.insert(t.clone(), cur.max(m));
        }
    }
    let mut seen_count: BTreeMap<String, usize> = BTreeMap::new();
    let mut mod_tokens: Vec<String> = Vec::new();
    let mut mod_anchors: Vec<Option<(&Value, &str)>> = Vec::new();
    for (tok, _src, anc) in &mod_tokens_src {
        if tok.is_empty() {
            continue;
        }
        let cap = multi_max.get(tok).copied().unwrap_or(1);
        let cur = seen_count.get(tok).copied().unwrap_or(0);
        if cur >= cap {
            continue;
        }
        seen_count.insert(tok.clone(), cur + 1);
        mod_tokens.push(tok.clone());
        mod_anchors.push(*anc);
    }

    // Apply ordering.
    let per_variant_order = v.get("modifier_order");
    let ordered = order_modifiers(
        base_name,
        mod_tokens,
        mod_anchors,
        per_variant_order,
        schema_order,
    );

    // Operand rendering.
    let mut parts: Vec<String> = Vec::new();
    let mut seps: Vec<String> = Vec::new();

    // Once per decode, not per operand: this runs 9M times in the audit.
    let f64hi = is_double_hi(v, ic);
    let bf16 = is_bf16(v, ic);
    let operands: &[Value] = v
        .get("operands")
        .and_then(|x| x.as_array())
        .map(|a| a.as_slice())
        .unwrap_or(&[]);
    for (op_idx, o) in operands.iter().enumerate() {
        // Presence: `operand_renders`.
        if !operand_renders(v, ic, o) {
            continue;
        }
        let cur_sep = o
            .get("separator")
            .and_then(|x| x.as_str())
            .unwrap_or(", ")
            .to_string();
        if let Some(ct) = o.get("constant_text").and_then(|x| x.as_str()) {
            parts.push(ct.to_string());
            seps.push(cur_sep);
            continue;
        }

        // Bundle: render each sub-op as a separate part.
        if o.get("bundle").and_then(|x| x.as_bool()) == Some(true) {
            if let Some(subs) = o.get("sub_operands").and_then(|x| x.as_array()) {
                for (i_sub, sub) in subs.iter().enumerate() {
                    parts.push(render_sub(sub, ic, base_name));
                    seps.push(if i_sub == 0 {
                        cur_sep.clone()
                    } else {
                        ", ".to_string()
                    });
                }
                continue;
            }
        }

        // The per-operand fp64-high law, read only when present.
        let op_f64hi = f64hi
            || o.get("fi_double_hi_when")
                .map_or(false, |w| conditional_holds(v, ic, w));
        let mut base = operand_str(o, ic, base_name, op_f64hi, bf16);
        // bracketed marker: wrap if not already bracketed.
        if o.get("bracketed").and_then(|x| x.as_bool()) == Some(true)
            && !(base.starts_with('[') && base.ends_with(']'))
        {
            base = format!("[{}]", base);
        }
        // Sub-routed tokens go inside the brackets.
        for sub_role in ["r_addr", "ur_addr", "imm", "bank"] {
            let key = format!("op_{}_sub_{}", op_idx, sub_role);
            if let Some(sub_routed) = routed_tokens.remove(&key) {
                if !sub_routed.is_empty() {
                    let inner_post = format!(".{}", sub_routed.join("."));
                    base = inject_sub_postmod(&base, sub_role, &inner_post);
                }
            }
        }

        let mut pre = String::new();
        let mut post = String::new();

        // `.reuse` binds to the register and comes before any value suffix
        // (`R12.reuse.H0_H0`). A `wrap_inside` half-select consumes it; otherwise it
        // leads `post`.
        let mut reuse = String::new();
        if reuse_active(o, v, ic) {
            reuse.push_str(".reuse");
        }

        // `constant_post`: always-emitted tokens after `.reuse` (PLOP3 `R19.reuse.SIGN`).
        if let Some(toks) = o.get("constant_post").and_then(|x| x.as_array()) {
            for tok in toks {
                if let Some(t) = tok.as_str() {
                    post.push('.');
                    post.push_str(t);
                }
            }
        }

        // Value suffix rendered inside the abs/neg wrapper (`wrap_inside`).
        let mut inner_suffix = String::new();
        if let Some(mg) = o.get("modifier_group") {
            // A faithful group renders reserved INVALID/??? verbatim (`R.INVALID2`).
            if let Some((name, _, _)) = active_group_token(mg, ic) {
                let trimmed = if name.ends_with('.') {
                    &name[..name.len() - 1]
                } else {
                    name
                };
                // A conversion source half-select nests inside abs bars (`|R.INVALID2|`), unlike
                // the packed-half swizzle (`|R|.H0_H0`); `wrap_inside` requests it.
                if mg
                    .get("wrap_inside")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false)
                {
                    // reuse precedes the nested half-select: `R15.reuse.H1`.
                    inner_suffix.push_str(&reuse);
                    reuse.clear();
                    inner_suffix.push('.');
                    inner_suffix.push_str(trimmed);
                } else {
                    post.push('.');
                    post.push_str(trimmed);
                }
            }
        }

        if let Some(extras) = o.get("extra_modifier_groups").and_then(|x| x.as_array()) {
            for eg in extras {
                let (name, _, _) = match active_group_token(eg, ic) {
                    Some(t) => t,
                    None => continue,
                };
                post.push('.');
                let trimmed = if name.ends_with('.') {
                    &name[..name.len() - 1]
                } else {
                    name
                };
                post.push_str(trimmed);
            }
        }

        let op_routed_key = format!("op_{}", op_idx);
        if let Some(toks) = routed_tokens.remove(&op_routed_key) {
            if !toks.is_empty() {
                post.push('.');
                post.push_str(&toks.join("."));
            }
        }

        // Operand-level flags.
        let mut active_pre: Vec<String> = Vec::new();
        if let Some(flags) = o.get("flags").and_then(|x| x.as_array()) {
            for f in flags {
                // Multi-bit value -> token selector (HFMA2 src2 [60,2]: 0=none 1=F32 2=H0_H0
                // 3=H1_H1); per-bit flags would render `.F32.H0_H0` at 3.
                if let (Some(bs), Some(vals)) = (
                    f.get("bits").and_then(|x| x.as_array()),
                    f.get("values").and_then(|x| x.as_object()),
                ) {
                    // `field_value` saturates windows totalling 128+ bits.
                    let v = field_value(bs, ic).0;
                    if let Some(tok) = vals.get(&v.to_string()).and_then(|x| x.as_str()) {
                        if !tok.is_empty() {
                            post.push('.');
                            post.push_str(tok);
                        }
                    }
                    continue;
                }
                let bit = f.get("bit").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                if bit_field(ic, bit, 1) == 0 || !flag_when_holds(f, ic) {
                    continue;
                }
                let fname = match f.get("name").and_then(|x| x.as_str()) {
                    Some(n) => n.to_string(),
                    None => continue,
                };
                if pre_modifier_wrap(&fname).is_some() {
                    active_pre.push(fname);
                } else {
                    post.push('.');
                    post.push_str(&fname);
                }
            }
        }
        // Not consumed by wrap_inside: `.reuse` leads `post` (`|R|.reuse.X`).
        if !reuse.is_empty() {
            post = format!("{}{}", reuse, post);
        }
        // cINV wins over cNEG.
        if active_pre.iter().any(|s| s == "cINV") && active_pre.iter().any(|s| s == "cNEG") {
            active_pre.retain(|s| s != "cNEG");
        }
        // Nesting order, inner to outer: cABS, cNEG, cNOT/cINV.
        let pre_rank = |f: &str| -> u32 {
            match f {
                "cABS" => 0,
                "cNEG" => 1,
                "cNOT" | "cINV" => 2,
                _ => 99,
            }
        };
        // A uniform register nests its whole suffix inside abs bars; a plain register
        // keeps it outside. nvdisasm census (31,014 rows): `|UR*.tok|` 369 vs `|UR*|.tok`
        // 0; `|R*|.tok` 1,755 vs `|R*.tok|` 10, those being `wrap_inside` half-selects.
        //   HSET2.NUM.XOR R95, -|R23|.H0_H0, -|UR230.H0_H0|, P5
        let abs_nests_suffix = is_uniform_reg(&base);
        active_pre.sort_by_key(|f| pre_rank(f));
        for fname in &active_pre {
            let (lead, trail) = pre_modifier_wrap(fname).unwrap_or(("", ""));
            pre = format!("{}{}", lead, pre);
            if abs_nests_suffix && fname == "cABS" {
                post.push_str(trail);
            } else {
                post = format!("{}{}", trail, post);
            }
        }

        // Bracketed marker, applied a second time.
        let mut base = base;
        if o.get("bracketed").and_then(|x| x.as_bool()) == Some(true)
            && !(base.starts_with('[') && base.ends_with(']'))
        {
            base = format!("[{}]", base);
        }

        // nvdisasm spells special float immediates with a trailing space before a
        // suffix ("-0.0 .H1", "+QNAN .H1") but finite ones without ("1.5.H1").
        // Measured by the sm_120a head-1086 FI probe.
        let special_fi = matches!(
            base.as_str(),
            "-0.0" | "+QNAN" | "-QNAN" | "+SNAN" | "-SNAN" | "+INF" | "-INF"
        );
        let mut piece = pre;
        piece.push_str(&base);
        if special_fi
            && (inner_suffix.starts_with('.')
                || (inner_suffix.is_empty() && post.starts_with('.')))
        {
            piece.push(' ');
        }
        piece.push_str(&inner_suffix);
        piece.push_str(&post);
        parts.push(piece);
        seps.push(cur_sep);
    }

    DecodedParts {
        pred,
        base_name: base_name.to_string(),
        mods: ordered,
        operands: seps
            .into_iter()
            .zip(parts)
            .map(|(sep, text)| DecodedOperand { text, sep })
            .collect(),
    }
}

