//! Per-variant repair context: writer tables, multi-token values and the big-table indexes.

use super::*;

pub enum WOpt<'a> {
    Flag(u32),
    Cond(Vec<(u32, u64)>),
    Group {
        g: &'a Value,
        wins: Vec<(u32, u32)>,
        val: u128,
    },
}

/// Insertion-ordered token -> writer-options map. The side index keeps insertion
/// O(1) on 4k+-entry value tables and is never iterated.
#[derive(Default)]
pub struct Writers<'a> {
    pub(super) entries: Vec<(String, Vec<WOpt<'a>>)>,
    pub(super) index: std::collections::HashMap<String, usize>,
}

impl<'a> Writers<'a> {
    pub(super) fn entry(&mut self, tok: &str) -> &mut Vec<WOpt<'a>> {
        if let Some(&pos) = self.index.get(tok) {
            return &mut self.entries[pos].1;
        }
        self.entries.push((tok.to_string(), Vec::new()));
        let last = self.entries.len() - 1;
        self.index.insert(tok.to_string(), last);
        &mut self.entries[last].1
    }

    pub fn get(&self, tok: &str) -> Option<&Vec<WOpt<'a>>> {
        self.index.get(tok).map(|&i| &self.entries[i].1)
    }

    pub fn contains(&self, tok: &str) -> bool {
        self.index.contains_key(tok)
    }
}

pub(super) fn add_group_writers<'a>(w: &mut Writers<'a>, g: &'a Value) {
    if !py_truthy(g) {
        return;
    }
    let wins = group_wins(g);
    let vals = match g.get("values").and_then(|x| x.as_object()) {
        Some(m) if !wins.is_empty() && !m.is_empty() => m,
        _ => return,
    };
    for (vs, tok) in vals {
        let tok = match tok.as_str() {
            Some(t) if !t.is_empty() => t,
            _ => continue,
        };
        if let Ok(val) = vs.parse::<i128>() {
            w.entry(tok).push(WOpt::Group {
                g,
                wins: wins.clone(),
                val: val as u128,
            });
        }
    }
}

pub(super) fn flag_bits(v: &Value) -> Vec<u64> {
    let mut out = Vec::new();
    if let Some(flags) = v.get("flags").and_then(|x| x.as_array()) {
        for f in flags {
            if let Some(b) = f.get("bit").and_then(|x| x.as_u64()) {
                if !out.contains(&b) {
                    out.push(b);
                }
            }
        }
    }
    out
}

/// Window bits that fit both the 128-bit word and the packed value, so a
/// malformed over-wide window costs O(128) and `start + k` cannot overflow.
#[inline]
pub(super) fn visible_window_len(start: u32, len: u32, packed_shift: u32) -> u32 {
    len.min(128u32.saturating_sub(start))
        .min(128u32.saturating_sub(packed_shift))
}

pub(super) fn pen_over_flag_bits(wins: &[(u32, u32)], val: u128, fb: &[u64]) -> i64 {
    let mut pen = 0i64;
    let mut shift = 0u32;
    for &(st, ln) in wins {
        for k in 0..visible_window_len(st, ln, shift) {
            if (val >> (shift + k)) & 1 == 1 && fb.contains(&((st + k) as u64)) {
                pen += 1;
            }
        }
        shift = shift.saturating_add(ln);
        if shift >= 128 {
            break;
        }
    }
    pen
}

/// Instruction-level modifier writers: variant flags, every group value,
/// flag-clear-preferring sort, then conditional-modifier bits. Operand flags
/// and reuse/cnot bits are placed per slot instead.
pub fn writers<'a>(v: &'a Value) -> Writers<'a> {
    let mut w = Writers::default();
    if let Some(flags) = v.get("flags").and_then(|x| x.as_array()) {
        for f in flags {
            let bit = f.get("bit").and_then(|x| x.as_u64());
            let name = f.get("name").and_then(|x| x.as_str());
            if let (Some(bit), Some(name)) = (bit, name) {
                // A bit >= 128 is malformed and an unchecked shift would mask it to `bit & 127`.
                if !name.is_empty() && bit < 128 {
                    w.entry(name).push(WOpt::Flag(bit as u32));
                }
            }
        }
    }
    for g in all_modifier_groups(v) {
        add_group_writers(&mut w, g);
    }
    // Duplicate-name values: prefer those leaving variant flag bits clear (stable sort).
    let fb = flag_bits(v);
    if !fb.is_empty() {
        for (_tok, opts) in w.entries.iter_mut() {
            opts.sort_by_key(|opt| match opt {
                WOpt::Group { wins, val, .. } => pen_over_flag_bits(wins, *val, &fb),
                _ => 0,
            });
        }
    }
    if let Some(conds) = v.get("conditional_modifiers").and_then(|x| x.as_array()) {
        for cond in conds {
            let mut bitconds: Vec<(u32, u64)> = Vec::new();
            if let Some(when) = cond.get("when").and_then(|x| x.as_array()) {
                for c in when {
                    if let Some(obj) = c.as_object() {
                        if obj.contains_key("bit") {
                            let bit = obj.get("bit").and_then(|x| x.as_u64()).unwrap_or(0);
                            let eq = obj.get("bit_equals").and_then(|x| x.as_u64()).unwrap_or(1);
                            if bit < 128 {
                                bitconds.push((bit as u32, eq));
                            }
                        }
                    }
                }
            }
            if bitconds.is_empty() {
                continue;
            }
            let token = cond.get("token").and_then(|x| x.as_str()).unwrap_or("");
            for sub in token.split('.') {
                if !sub.is_empty() {
                    w.entry(sub).push(WOpt::Cond(bitconds.clone()));
                }
            }
        }
    }
    w
}

/// Everything the repair loop derives from the variant alone, built once per
/// schema load: rebuilding it per candidate made 4k+-entry value tables
/// dominate whole-corpus roundtrips.
pub struct RepairCtx<'a> {
    pub writers: Writers<'a>,
    /// Bits read by any `branch_target.offset_when`; 0 on every shipped schema.
    pub offset_when_mask: u128,
    /// Sorted head tokens that two or more of the variant's groups can write.
    pub ambiguous_head: Vec<String>,
    /// Multi-token group values `(windows, code, parts, group)`: longest first, then
    /// fewest variant-flag bits, then smallest code. The compiler emits the smallest
    /// of duplicate codes (ISETP `GE.U32.AND` at 0x30 and 0x70; 87844/87844 rows).
    pub(super) multi: Vec<(Vec<(u32, u32)>, u128, Vec<String>, &'a Value)>,
    pub(super) fb: Vec<u64>,
    pub(super) ct: TokenBag,
    pub(super) pins: Vec<PinSrc>,
    /// Bits of every hard pin source (see `PinSrc`).
    pub(super) hard_pin_mask: u128,
    /// Every token in any `multi` entry, for the structure-mismatch bail.
    pub(super) multi_tok: ahash::AHashSet<String>,
    pub(super) mfast: Option<MultiFast<'a>>,
    /// `empty_group_value` per group node address.
    pub(super) egv: ahash::AHashMap<usize, Option<i64>>,
    /// Big groups: value string -> codes, in map order.
    pub(super) gvi: ahash::AHashMap<usize, ahash::AHashMap<&'a str, Vec<u128>>>,
    /// Big groups up to `PRESENT_MAX_BITS` wide: window width and a lazily built
    /// bitmap of tabled codes, so the implicit-empty search stops formatting and
    /// looking up every code (the target `LDCU_15AC` tables all 32,768).
    pub(super) present: ahash::AHashMap<usize, (u32, std::sync::OnceLock<Present>)>,
    /// Parsed `route_when`, read only by `route_snap`. The combo pick stays
    /// route-blind: a route-aware preference changed texts that already assemble.
    pub(super) rw: Option<regen_core::resolver::RouteWhen>,
    /// Families of two or more groups declared over the same window (PASS 6).
    pub(super) jfam: Vec<(Vec<(u32, u32)>, Vec<&'a Value>)>,
    pub(super) jw_heads: std::sync::OnceLock<Option<Vec<JwHead>>>,
}

/// Value tables at least this big get the interned indexes.
pub(super) const BIG_TABLE: usize = 512;

/// 2^22 bits = 512 KiB per bitmap.
pub(super) const PRESENT_MAX_BITS: u32 = 22;

/// Interned `multi` for big tables: entry i owns `pairs[offs[i]..offs[i+1]]`
/// (token id, count), a 64-bit bloom `emask[i]` and group index `egrp[i]`.
pub(super) struct MultiFast<'a> {
    pub(super) tok_ids: ahash::AHashMap<String, u32>,
    pub(super) ntok: usize,
    pub(super) pairs: Vec<(u32, u32)>,
    pub(super) offs: Vec<u32>,
    pub(super) emask: Vec<u64>,
    pub(super) egrp: Vec<u32>,
    pub(super) groups: Vec<(Vec<(u32, u32)>, &'a Value)>,
}

impl<'a> MultiFast<'a> {
    pub(super) fn build(multi: &[(Vec<(u32, u32)>, u128, Vec<String>, &'a Value)]) -> Self {
        let mut tok_ids: ahash::AHashMap<String, u32> = ahash::AHashMap::new();
        let mut groups: Vec<(Vec<(u32, u32)>, &'a Value)> = Vec::new();
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        let mut offs: Vec<u32> = Vec::with_capacity(multi.len() + 1);
        let mut emask: Vec<u64> = Vec::with_capacity(multi.len());
        let mut egrp: Vec<u32> = Vec::with_capacity(multi.len());
        offs.push(0);
        let mut local: Vec<(u32, u32)> = Vec::new();
        for (gw, _code, parts, g) in multi {
            let gi = match groups.iter().position(|(_, og)| std::ptr::eq(*og, *g)) {
                Some(i) => i,
                None => {
                    groups.push((gw.clone(), *g));
                    groups.len() - 1
                }
            };
            local.clear();
            let mut m: u64 = 0;
            for p in parts {
                let id = match tok_ids.get(p.as_str()) {
                    Some(&id) => id,
                    None => {
                        let id = tok_ids.len() as u32;
                        tok_ids.insert(p.clone(), id);
                        id
                    }
                };
                m |= 1u64 << (id & 63);
                match local.iter_mut().find(|(i, _)| *i == id) {
                    Some((_, c)) => *c += 1,
                    None => local.push((id, 1)),
                }
            }
            pairs.extend_from_slice(&local);
            offs.push(pairs.len() as u32);
            emask.push(m);
            egrp.push(gi as u32);
        }
        let ntok = tok_ids.len();
        MultiFast {
            tok_ids,
            ntok,
            pairs,
            offs,
            emask,
            egrp,
            groups,
        }
    }
}

impl<'a> RepairCtx<'a> {
    pub fn empty_group_value_cached(&self, g: &Value) -> Option<i64> {
        match self.egv.get(&(g as *const Value as usize)) {
            Some(v) => *v,
            None => empty_group_value(g),
        }
    }

    /// `None`: group not indexed, use the linear scan.
    pub(super) fn indexed_codes(&self, g: &Value, tok: &str) -> Option<&[u128]> {
        self.gvi
            .get(&(g as *const Value as usize))
            .map(|m| m.get(tok).map(|v| v.as_slice()).unwrap_or(&[]))
    }

    pub(super) fn present_codes(&self, g: &Value, width: u32) -> Option<&Present> {
        let (w, cell) = self.present.get(&(g as *const Value as usize))?;
        if *w != width {
            return None;
        }
        let vals = g.get("values").and_then(|x| x.as_object())?;
        Some(cell.get_or_init(|| {
            let limit = 1u128 << width;
            let mut bits = vec![0u64; ((limit + 63) / 64) as usize];
            let mut n: u128 = 0;
            for vs in vals.keys() {
                if let Some(c) = canonical_code(vs) {
                    if c < limit {
                        let (wi, b) = ((c / 64) as usize, 1u64 << (c % 64));
                        if bits[wi] & b == 0 {
                            bits[wi] |= b;
                            n += 1;
                        }
                    }
                }
            }
            Present { bits, full: n == limit }
        }))
    }
}

/// A presence bitmap; `full` means no code below the limit is absent.
pub(crate) struct Present {
    pub(super) bits: Vec<u64>,
    pub(super) full: bool,
}

/// The code whose `to_string()` is exactly this key, the only key a lookup by
/// code can hit ("+5", "05", "-1" give `None`).
pub(super) fn canonical_code(key: &str) -> Option<u128> {
    let b = key.as_bytes();
    if b.is_empty() || !b.iter().all(|c| c.is_ascii_digit()) || (b.len() > 1 && b[0] == b'0') {
        return None;
    }
    key.parse::<u128>().ok()
}

/// Smallest absent code below `limit` keeping every `contested` bit of `cur`,
/// else every `hard` bit; the same order and stop as the linear walk.
pub(super) fn absent_code_in(present: &[u64], limit: u128, cur: u128, contested: u128, hard: u128) -> Option<u128> {
    let mut found: Option<u128> = None;
    for (wi, &word) in present.iter().enumerate() {
        let mut absent = !word;
        while absent != 0 {
            let c = (wi as u128) * 64 + absent.trailing_zeros() as u128;
            absent &= absent - 1;
            if c >= limit {
                return found;
            }
            if (c ^ cur) & contested == 0 {
                return Some(c);
            }
            if found.is_none() && (c ^ cur) & hard == 0 {
                found = Some(c);
            }
        }
    }
    found
}

/// Combo selection over an interned `multi`, result-identical to the slow
/// arm: same predicate, same order. The bloom only admits extra entries to
/// the exact check, never skips an eligible one.
#[allow(clippy::too_many_arguments)]
pub(super) fn fast_pick(
    mf: &MultiFast<'_>,
    ic: u128,
    missing: &TokenBag,
    want: &TokenBag,
    dinst_mods: &[String],
    mnem_order: &[String],
    multi: &[(Vec<(u32, u32)>, u128, Vec<String>, &Value)],
    dedup: bool,
) -> Option<usize> {
    let nt = mf.ntok;
    let mut missing_cnt = vec![0i64; nt];
    let mut missing_mask = 0u64;
    for (t, c) in missing.iter() {
        if c > 0 {
            if let Some(&id) = mf.tok_ids.get(t) {
                missing_cnt[id as usize] = c;
                missing_mask |= 1u64 << (id & 63);
            }
        }
    }
    if missing_mask == 0 {
        return None;
    }
    let mut want_cnt = vec![0i64; nt];
    for (t, c) in want.iter() {
        if let Some(&id) = mf.tok_ids.get(t) {
            want_cnt[id as usize] = c;
        }
    }
    let mut mods_flag = vec![false; nt];
    if dedup {
        for m in dinst_mods {
            if let Some(&id) = mf.tok_ids.get(m.as_str()) {
                mods_flag[id as usize] = true;
            }
        }
    }
    // Per-group bounds over interned ids; tokens outside the interner occur in no entry.
    let ng = mf.groups.len();
    let mut bound = vec![0i64; ng * nt];
    let mut inf = vec![false; ng * nt];
    let mut amask = vec![0u64; ng];
    for (gi, (gw, g)) in mf.groups.iter().enumerate() {
        let row = &mut bound[gi * nt..(gi + 1) * nt];
        let cur_raw = wread(ic, gw).to_string();
        let cur_val = g
            .get("values")
            .and_then(|m| m.get(&cur_raw))
            .and_then(|x| x.as_str());
        let mut am = 0u64;
        match cur_val {
            None => {
                for id in 0..nt {
                    row[id] = want_cnt[id];
                    if row[id] > 0 {
                        am |= 1u64 << ((id as u32) & 63);
                    }
                }
            }
            Some(cur_str) => {
                row.copy_from_slice(&missing_cnt);
                if !cur_str.is_empty() {
                    for p in cur_str.split('.') {
                        if let Some(&id) = mf.tok_ids.get(p) {
                            row[id as usize] += 1;
                        }
                    }
                }
                let irow = &mut inf[gi * nt..(gi + 1) * nt];
                for id in 0..nt {
                    // cur.get(p) == 0  <=>  row still equals the missing count.
                    if mods_flag[id] && row[id] == missing_cnt[id] {
                        irow[id] = true;
                    }
                    if row[id] > 0 || irow[id] {
                        am |= 1u64 << ((id as u32) & 63);
                    }
                }
            }
        }
        amask[gi] = am;
    }
    let mut first: Option<usize> = None;
    for i in 0..mf.emask.len() {
        let gi = mf.egrp[i] as usize;
        let m = mf.emask[i];
        if m & missing_mask == 0 || m & !amask[gi] != 0 {
            continue;
        }
        let row = &bound[gi * nt..(gi + 1) * nt];
        let irow = &inf[gi * nt..(gi + 1) * nt];
        let mut any_missing = false;
        let mut fits = true;
        for &(id, cnt) in &mf.pairs[mf.offs[i] as usize..mf.offs[i + 1] as usize] {
            let id = id as usize;
            if missing_cnt[id] > 0 {
                any_missing = true;
            }
            if (cnt as i64) > row[id] && !irow[id] {
                fits = false;
                break;
            }
        }
        if !fits || !any_missing {
            continue;
        }
        if in_order(&multi[i].2, mnem_order) {
            return Some(i);
        }
        if first.is_none() {
            first = Some(i);
        }
    }
    first
}

pub fn repair_ctx<'a>(v: &'a Value) -> RepairCtx<'a> {
    let fb = flag_bits(v);
    let mut multi: Vec<(Vec<(u32, u32)>, u128, Vec<String>, &'a Value)> = Vec::new();
    for g in all_modifier_groups(v) {
        let gw = group_wins(g);
        if gw.is_empty() {
            continue;
        }
        if let Some(vals) = g.get("values").and_then(|x| x.as_object()) {
            for (vs, tokstr) in vals {
                let tokstr = tokstr.as_str().unwrap_or("");
                let parts: Vec<String> = tokstr.split('.').map(|s| s.to_string()).collect();
                if parts.len() > 1 {
                    if let Ok(code) = vs.parse::<i128>() {
                        multi.push((gw.clone(), code as u128, parts, g));
                    }
                }
            }
        }
    }
    // Cached key: `pen_over_flag_bits` per comparison dominated big schema loads.
    multi.sort_by_cached_key(|(gw, code, parts, _g)| {
        (
            -(parts.len() as i64),
            pen_over_flag_bits(gw, *code, &fb),
            *code,
        )
    });
    let mut multi_tok: ahash::AHashSet<String> = ahash::AHashSet::new();
    for (_, _, parts, _) in &multi {
        for p in parts {
            if !multi_tok.contains(p.as_str()) {
                multi_tok.insert(p.clone());
            }
        }
    }
    let mfast = (multi.len() >= BIG_TABLE).then(|| MultiFast::build(&multi));
    let mut egv: ahash::AHashMap<usize, Option<i64>> = ahash::AHashMap::new();
    let mut gvi: ahash::AHashMap<usize, ahash::AHashMap<&'a str, Vec<u128>>> =
        ahash::AHashMap::new();
    let mut present: ahash::AHashMap<usize, (u32, std::sync::OnceLock<Present>)> =
        ahash::AHashMap::new();
    for g in all_modifier_groups(v) {
        let key = g as *const Value as usize;
        egv.insert(key, empty_group_value(g));
        if let Some(vals) = g.get("values").and_then(|x| x.as_object()) {
            if vals.len() >= BIG_TABLE {
                let width = wlen(&group_wins(g));
                if width <= PRESENT_MAX_BITS {
                    present.insert(key, (width, std::sync::OnceLock::new()));
                }
                let mut m: ahash::AHashMap<&'a str, Vec<u128>> = ahash::AHashMap::new();
                for (vs, tv) in vals {
                    if let Some(t) = tv.as_str() {
                        if let Ok(c) = vs.parse::<i128>() {
                            m.entry(t).or_default().push(c as u128);
                        }
                    }
                }
                gvi.insert(key, m);
            }
        }
    }
    let mut jfam: Vec<(Vec<(u32, u32)>, Vec<&'a Value>)> = Vec::new();
    for g in all_modifier_groups(v) {
        if g.get("values")
            .and_then(|x| x.as_object())
            .map_or(true, |m| m.is_empty())
        {
            continue;
        }
        let gw = group_wins(g);
        if gw.is_empty() {
            continue;
        }
        match jfam.iter_mut().find(|(w, _)| *w == gw) {
            Some((_, gs)) => gs.push(g),
            None => jfam.push((gw, vec![g])),
        }
    }
    // Singletons too: their bits can select a different operand table or presence,
    // so two codes with the same head may render different operand trees.
    let pins = pinned_sources(v);
    let hard_pin_mask = pins
        .iter()
        .filter(|s| s.hard)
        .fold(0u128, |m, s| m | s.mask);
    RepairCtx {
        writers: writers(v),
        offset_when_mask: v
            .get("operands")
            .and_then(|x| x.as_array())
            .map_or(0u128, |ops| {
                ops.iter().fold(0u128, |m, o| {
                    m | o
                        .get("branch_target")
                        .map_or(0, regen_core::decoder::offset_when_bits)
                })
            }),
        ambiguous_head: ambiguous_head_tokens(v),
        multi,
        fb,
        ct: const_tokens(v),
        pins,
        hard_pin_mask,
        multi_tok,
        mfast,
        egv,
        gvi,
        present,
        rw: regen_core::resolver::RouteWhen::prepare(v),
        jfam,
        jw_heads: std::sync::OnceLock::new(),
    }
}

/// Place the modifier bits a `branch_target.offset_when` reads from the text,
/// before the literal is encoded. Otherwise `encode_atom` inverts the literal
/// against a word still saying REL, and a negative ABS target renders positive
/// in that state, so repair sees a `cNEG` it cannot place and gives up.
///
/// Deliberately narrow: only `offset_when_mask` bits (0 on every shipped
/// schema), only single-token values the text spells, only groups wholly inside
/// the mask and touching no pin (this path skips `pin_adjust_group_code`).
/// `repair` re-derives everything afterwards.
pub fn seed_offset_when_bits(
    mut ic: u128,
    ctx: &RepairCtx<'_>,
    inst: &crate::parser::LInst,
) -> u128 {
    let mask = ctx.offset_when_mask;
    if mask == 0 {
        return ic;
    }
    // A malformed `[[128,1]]` window must not panic here either.
    let win_mask = |wins: &[(u32, u32)]| -> u128 {
        wins.iter()
            .filter(|(st, _)| *st < 128)
            .fold(0u128, |m, (st, ln)| {
                m | (super::super::windows::mask_of((*ln).min(128 - *st)) << *st)
            })
    };
    // Soft pins too: `pin_adjust_group_code` consults them, and this path skips it.
    let pinned = ctx
        .pins
        .iter()
        .fold(ctx.hard_pin_mask, |m, s: &PinSrc| m | s.mask);
    for tok in &inst.mods {
        let Some(opts) = ctx.writers.get(tok) else {
            continue;
        };
        for opt in opts {
            match opt {
                WOpt::Flag(b) if *b < 128 && (1u128 << *b) & mask != 0 => {
                    if (1u128 << *b) & pinned == 0 {
                        ic |= 1u128 << *b;
                        break;
                    }
                }
                WOpt::Group { g, wins, val } => {
                    let wm = win_mask(wins);
                    // A compound value would place tokens the text never asked for.
                    let solo = g
                        .get("values")
                        .and_then(|m| m.get(val.to_string()))
                        .and_then(|x| x.as_str())
                        == Some(tok.as_str());
                    if wm != 0 && wm & !mask == 0 && wm & pinned == 0 && solo {
                        ic = wwrite(ic, wins, *val);
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    ic
}

/// Head tokens whose relative order distinguishes encodings: shared vocabularies
/// across groups, or one compound table (UF2FP E5M2.E4M3 vs E4M3.E5M2).
pub(super) fn ambiguous_head_tokens(v: &Value) -> Vec<String> {
    let mut seen: std::collections::BTreeMap<&str, usize> = Default::default();
    let mut ordered: std::collections::BTreeSet<&str> = Default::default();
    let groups = match v.get("modifier_groups").and_then(|x| x.as_array()) {
        Some(g) => g,
        _ => return Vec::new(),
    };
    for g in groups {
        let mut vocab: std::collections::BTreeSet<&str> = Default::default();
        let mut pairs: std::collections::BTreeSet<(&str, &str)> = Default::default();
        if let Some(vals) = g.get("values").and_then(|x| x.as_object()) {
            let unique: std::collections::BTreeSet<&str> =
                vals.values().filter_map(|value| value.as_str()).collect();
            for tokstr in unique {
                let parts: Vec<&str> = tokstr.split('.').filter(|part| !part.is_empty()).collect();
                vocab.extend(parts.iter().copied());
                for (i, &left) in parts.iter().enumerate() {
                    for &right in &parts[i + 1..] {
                        if left == right {
                            continue;
                        }
                        if pairs.contains(&(right, left)) {
                            ordered.insert(left);
                            ordered.insert(right);
                        }
                        pairs.insert((left, right));
                    }
                }
            }
        }
        for t in vocab {
            *seen.entry(t).or_insert(0) += 1;
        }
    }
    ordered.extend(seen.into_iter().filter(|(_, n)| *n > 1).map(|(t, _)| t));
    ordered.into_iter().map(str::to_owned).collect()
}

/// `constant_post` tokens rendered unconditionally by operands and subs
/// (`.64` of `desc[..][R.64]`, PLOP3 `.SIGN`). They come from no writable
/// field, so repair subtracts them from both want and decode.
///
/// Only ungated carriers count: a gated slot renders its decoration only when
/// the slot survives, so an imbalance is real. Counting gated `r_addr .64`
/// ate the `.64` of `LDG.E.64.SYS R44, [UR30]` (59/200,000 sm_75 rows).
/// Carriers that vanish other ways (`constant_text`, bundles, dedup...) still
/// count; that only costs refusals, and none occurs in the shipped schemas.
/// Hazard: a gated decoration that is also part of a compound value could let
/// the untabled fallback pick `E.64`; zero such collisions today. Fix that
/// bound if one appears; do not re-broaden the cancellation.
pub(super) fn gate_array(o: &Value, key: &str) -> bool {
    match o.get(key) {
        None => false,
        // `[]` is the decoder's always-true empty conjunction.
        Some(Value::Array(a)) => !a.is_empty(),
        // Explicit null too: `conditional_holds` reads it as false.
        Some(_) => true,
    }
}

/// The decoder's sub-operand filter; non-numeric bit gates are ignored as there.
pub(super) fn gated_sub(su: &Value) -> bool {
    gate_array(su, "emit_when")
        || su.get("emit_bit_set").and_then(|x| x.as_u64()).is_some()
        || su.get("emit_bit_clear").and_then(|x| x.as_u64()).is_some()
}

/// `decoder::operand_when_verdict`'s suppressing arms, after its force override.
/// `emit_force_when: []` is the always-true conjunction, so that operand renders
/// in every word and is not gated.
pub(super) fn gated_operand(o: &Value) -> bool {
    if matches!(o.get("emit_force_when"), Some(Value::Array(a)) if a.is_empty()) {
        return false;
    }
    gate_array(o, "emit_when") || o.get("emit").and_then(|x| x.as_str()) == Some("never")
}

pub fn const_tokens(v: &Value) -> TokenBag {
    let mut c = TokenBag::new();
    let mut add_post = |o: &Value| {
        if let Some(toks) = o.get("constant_post").and_then(|x| x.as_array()) {
            for t in toks {
                if let Some(s) = t.as_str() {
                    if !s.is_empty() {
                        c.add(s, 1);
                    }
                }
            }
        }
    };
    if let Some(ops) = v.get("operands").and_then(|x| x.as_array()) {
        for o in ops {
            // A gated operand takes its subs with it.
            if gated_operand(o) {
                continue;
            }
            add_post(o);
            for su in o
                .get("sub_operands")
                .and_then(|x| x.as_array())
                .map(Vec::as_slice)
                .unwrap_or(&[])
            {
                if !gated_sub(su) {
                    add_post(su);
                }
            }
        }
    }
    c
}

pub fn empty_group_value(g: &Value) -> Option<i64> {
    let vals = g.get("values").and_then(|x| x.as_object())?;
    let mut empties: Vec<i64> = vals
        .iter()
        .filter(|(_, tok)| !py_truthy(tok))
        .filter_map(|(k, _)| k.parse::<i64>().ok())
        .collect();
    if empties.is_empty() {
        return None;
    }
    empties.sort_unstable();
    let mut seen: Vec<i64> = Vec::new();
    if let Some(vs) = g.get("value_seen").and_then(|x| x.as_array()) {
        for x in vs {
            // JSON ints qualify. Floats render with a '.' and are skipped.
            // A digit-only string, with any leading '-'s, must also parse.
            match x {
                Value::Number(n) => {
                    if let Some(i) = n.as_i64() {
                        seen.push(i);
                    }
                }
                Value::String(s) => {
                    let body = s.trim_start_matches('-');
                    if !body.is_empty() && body.bytes().all(|c| c.is_ascii_digit()) {
                        if let Ok(i) = s.parse::<i64>() {
                            seen.push(i);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // Smallest corpus-observed empty, else smallest empty.
    if let Some(&e) = empties.iter().find(|e| seen.contains(e)) {
        return Some(e);
    }
    Some(empties[0])
}
