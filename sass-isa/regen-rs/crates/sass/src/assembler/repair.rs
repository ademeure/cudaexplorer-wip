//! Modifier writers and the decode-and-repair loop.
//!
//! Every multiset is the parser's insertion-ordered `TokenBag`;
//! `want - got` and writer cycling depend on that order,
//! so no HashMap is ever iterated here.

use serde_json::Value;

use regen_core::decoder::decode_with_variant;
use regen_core::LosslessFiGuard;

use crate::parser::{parse_legacy, LInst, TokenBag};

use super::eq::{all_tokens, elided_eq, inst_eq_at_ic, sub_elided};
use super::float::has_lossless_fi;
use super::when::{clause_wins, win_mask};
use super::windows::{
    all_modifier_groups, gated_group_renders, group_wins, py_truthy, wins, wlen, wread, wwrite,
};

use regen_core::decoder::active_group_token;

mod ctx;
pub use ctx::*;
mod pins;
use pins::*;
mod jwindow;
use jwindow::*;
mod reorder;
use reorder::*;
#[cfg(test)]
mod tests;

thread_local! {
    /// Cross-group order repair, armed only for `assemble_excluding`'s last phase:
    /// it sits inside `repair_once`, so armed earlier a success would preempt every
    /// later plan, any of which may produce a different accepted word.
    static XGROUP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Callers must disarm on every exit path (`assembler::mod` uses a drop guard).
pub fn set_xgroup_repair(on: bool) {
    XGROUP.with(|c| c.set(on));
}

fn xgroup_on() -> bool {
    XGROUP.with(|c| c.get())
}

thread_local! {
    /// PASS 6 shared-window joint solve (`joint_window_accept`); armed last, like XGROUP.
    static JWINDOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// PASS 7 routing snap (`route_snap`); armed last, like XGROUP.
pub fn set_route_snap(on: bool) {
    RSNAP.with(|c| c.set(on));
}
thread_local! {
    static RSNAP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
fn rsnap_on() -> bool {
    RSNAP.with(|c| c.get())
}

pub fn set_jwindow_repair(on: bool) {
    JWINDOW.with(|c| c.set(on));
}

pub(super) fn jwindow_on() -> bool {
    JWINDOW.with(|c| c.get())
}

/// `SASS_REPAIR_DEBUG=1`, read once.
pub(super) fn dbg_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SASS_REPAIR_DEBUG").map_or(false, |v| v == "1"))
}

/// Decode for the verify gate, in lossless FI mode iff the input was lossless.
pub fn verify_decode(v: &Value, ic: u128, lossless: bool, order: Option<&Value>) -> String {
    let _g = lossless.then(LosslessFiGuard::new);
    decode_with_variant(v, ic, order)
}

/// A memoized canonical decode with its parse and token multiset.
pub struct MemoDec {
    pub dec: String,
    pub parsed: Option<(LInst, TokenBag)>,
}

/// Per-assemble decode+parse memo. Retries re-walk identical (variant, word)
/// trajectories, hundreds of times on a refused text. Keyed by variant address,
/// valid for one `assemble` call. Past CAP new words compute uncached.
pub struct DecodeMemo {
    // `order` is an input to verify_decode, so it is part of the key.
    map: ahash::AHashMap<(usize, u128, bool, usize), std::rc::Rc<MemoDec>>,
    /// PASS 6 candidates per (variant, family): each code with its window bits placed.
    jw_cands: ahash::AHashMap<(usize, usize), std::rc::Rc<Vec<(u128, u128)>>>,
    jw_words: ahash::AHashMap<JwWord, Vec<u8>>,
    jw_slots: usize,
    jw_heads: ahash::AHashMap<usize, std::rc::Rc<Vec<Vec<bool>>>>,
    jw_scans: ahash::AHashMap<JwKey, JwScan>,
}

impl DecodeMemo {
    const CAP: usize = 16384;
    /// Past this many states or verdict bytes, scans run uncached.
    const JW_CAP: usize = 65536;
    const JW_SLOTS: usize = 1 << 24;

    pub fn new() -> Self {
        DecodeMemo {
            map: ahash::AHashMap::new(),
            jw_cands: ahash::AHashMap::new(),
            jw_words: ahash::AHashMap::new(),
            jw_slots: 0,
            jw_heads: ahash::AHashMap::new(),
            jw_scans: ahash::AHashMap::new(),
        }
    }

    fn key(v: &Value, ic: u128, lossless: bool, order: Option<&Value>) -> (usize, u128, bool, usize) {
        (
            v as *const Value as usize,
            ic,
            lossless,
            order.map_or(0, |o| o as *const Value as usize),
        )
    }

    fn compute(v: &Value, ic: u128, lossless: bool, order: Option<&Value>) -> MemoDec {
        let dec = verify_decode(v, ic, lossless, order);
        let parsed = parse_legacy(&dec).map(|i| {
            let toks = all_tokens(&i);
            (i, toks)
        });
        MemoDec { dec, parsed }
    }

    pub fn decode(
        &mut self,
        v: &Value,
        ic: u128,
        lossless: bool,
        order: Option<&Value>,
    ) -> std::rc::Rc<MemoDec> {
        let key = Self::key(v, ic, lossless, order);
        if let Some(e) = self.map.get(&key) {
            return e.clone();
        }
        let e = std::rc::Rc::new(Self::compute(v, ic, lossless, order));
        if self.map.len() < Self::CAP {
            self.map.insert(key, e.clone());
        }
        e
    }
}

impl Default for DecodeMemo {
    fn default() -> Self {
        Self::new()
    }
}

/// Routing snap (PASS 7). On a dual-representation variant (the target split
/// F2FP_0A3E) the token walk can converge through sibling groups and leave the
/// joint table at an untabled code outside the variant's `route_when`, so the
/// router refuses a word that decodes right. Take the first single-group write,
/// in min-code order, that satisfies every clause, flips no hard pin and keeps
/// the decode text byte-identical. Runs only on words the route gate refuses.
/// Known gap: sub-operand `extra_modifier_groups` are not walked.
fn route_snap(
    ic: u128,
    v: &Value,
    ctx: &RepairCtx<'_>,
    memo: &mut DecodeMemo,
    order: Option<&Value>,
    lossless: bool,
) -> u128 {
    if !rsnap_on() {
        return ic;
    }
    let Some(rw) = &ctx.rw else { return ic };
    if rw.holds(ic) {
        return ic;
    }
    let clause_mask = rw.bits_mask();
    let want_dec = memo.decode(v, ic, lossless, order).dec.clone();
    for g in all_modifier_groups(v) {
        let gw = group_wins(g);
        if gw.is_empty() || win_mask(&gw) & clause_mask == 0 {
            continue;
        }
        let Some(vals) = g.get("values").and_then(|x| x.as_object()) else {
            continue;
        };
        let cur = wread(ic, &gw);
        let mut codes: Vec<u128> = vals
            .keys()
            .filter_map(|k| k.parse::<i128>().ok().map(|c| c as u128))
            .collect();
        codes.sort_by_key(|c| (pen_over_flag_bits(&gw, *c, &ctx.fb), *c));
        for c in codes {
            if c == cur {
                continue;
            }
            let nic = wwrite(ic, &gw, c);
            if (nic ^ ic) & ctx.hard_pin_mask != 0 || !rw.holds(nic) {
                continue;
            }
            let entry = memo.decode(v, nic, lossless, order);
            if entry.parsed.is_some() && entry.dec == want_dec {
                if dbg_on() {
                    eprintln!(
                        "      [route-snap] group '{}' code {} -> {} keeps '{}'",
                        g.get("role").and_then(|x| x.as_str()).unwrap_or("?"),
                        cur,
                        c,
                        entry.dec
                    );
                }
                return nic;
            }
        }
    }
    ic
}

pub fn repair(
    ic: u128,
    v: &Value,
    inst: &LInst,
    ctx: &RepairCtx<'_>,
    reasons: &mut Vec<String>,
    order: Option<&Value>,
    unbound: &[usize],
    // Elision pass only: also accept an omitted null addend (`eq::sub_elided`).
    sub_elide: bool,
    memo: &mut DecodeMemo,
) -> Option<u128> {
    let lossless = has_lossless_fi(inst);
    if let Some(out) =
        repair_pass(ic, v, inst, ctx, reasons, order, unbound, sub_elide, false, memo)
    {
        return Some(route_snap(out, v, ctx, memo, order, lossless));
    }
    // Dedup retry, after everything else failed. The decoder renders a token
    // written by two head sources once (the target F2FP holds `E2M1` and
    // `SATFINITE.E2M1.F32.PACK_AB_MERGE_C`), which the multiset bound reads as an
    // over-count.
    let mark = reasons.len();
    let got = repair_pass(ic, v, inst, ctx, reasons, order, unbound, sub_elide, true, memo);
    if got.is_none() {
        // The retry reaches later states, so its failure names the real blocker; keep
        // a bounded, tagged tail of both.
        let n = reasons.len();
        let start = if n > mark + 2 { n - 2 } else { mark };
        let tail: Vec<String> = reasons[start..]
            .iter()
            .map(|r| format!("dedup-retry: {}", r))
            .collect();
        reasons.truncate(mark);
        reasons.extend(tail);
    } else {
        reasons.truncate(mark);
    }
    got.map(|out| route_snap(out, v, ctx, memo, order, lossless))
}

/// One bounded search in one dedup mode: the first-match pass, then every
/// bounded combination of starting writer options, because a duplicate code
/// can clobber an overlapping group (LDG `CONSTANT` at 4/20/36).
#[allow(clippy::too_many_arguments)]
fn repair_pass(
    ic: u128,
    v: &Value,
    inst: &LInst,
    ctx: &RepairCtx<'_>,
    reasons: &mut Vec<String>,
    order: Option<&Value>,
    unbound: &[usize],
    sub_elide: bool,
    dedup: bool,
    memo: &mut DecodeMemo,
) -> Option<u128> {
    if let Some(out) =
        repair_once(ic, v, inst, ctx, reasons, order, &[], unbound, sub_elide, dedup, memo)
    {
        return Some(out);
    }
    const MAX_COMBOS: usize = 24;
    let want = all_tokens(inst);
    let mut dup: Vec<(String, usize)> = Vec::new();
    let mut combos: usize = 1;
    for (tok, cnt) in want.iter() {
        if cnt <= 0 {
            continue;
        }
        if let Some(opts) = ctx.writers.get(tok) {
            if opts.len() > 1 && combos.saturating_mul(opts.len()) <= MAX_COMBOS {
                combos *= opts.len();
                dup.push((tok.to_string(), opts.len()));
            }
        }
    }
    // Retries must not leak their failures: a later success would carry them.
    let mark = reasons.len();
    for idx in 1..combos {
        if super::budget::expired() {
            return None;
        }
        // Mixed-radix decode of idx over the option counts; 0 was tried above.
        let mut rem = idx;
        let start: Vec<(String, usize)> = dup
            .iter()
            .map(|(t, n)| {
                let c = rem % n;
                rem /= n;
                (t.clone(), c)
            })
            .collect();
        let got = repair_once(
            ic, v, inst, ctx, reasons, order, &start, unbound, sub_elide, dedup, memo,
        );
        reasons.truncate(mark);
        if let Some(out) = got {
            return Some(out);
        }
    }
    None
}

/// One first-match repair pass; `start` sets each listed token's first writer option.
fn repair_once(
    mut ic: u128,
    v: &Value,
    inst: &LInst,
    ctx: &RepairCtx<'_>,
    reasons: &mut Vec<String>,
    order: Option<&Value>,
    start: &[(String, usize)],
    // `dedup`: a compound part another head source already renders may be restated.
    // `unbound`: emitting slots the request elided (`eq::elided_eq`); not a mismatch.
    unbound: &[usize],
    sub_elide: bool,
    dedup: bool,
    memo: &mut DecodeMemo,
) -> Option<u128> {
    let writers = &ctx.writers;
    let mut attempt: Vec<(String, usize)> = start.to_vec();
    let lossless = has_lossless_fi(inst);
    // Variant flags the text requests, re-asserted after every group write.
    let wtoks = all_tokens(inst);
    let mut want_flag_mask: u128 = 0;
    if let Some(flags) = v.get("flags").and_then(|x| x.as_array()) {
        for f in flags {
            if let (Some(bit), Some(name)) = (
                f.get("bit").and_then(|x| x.as_u64()),
                f.get("name").and_then(|x| x.as_str()),
            ) {
                if wtoks.get(name) > 0 && bit < 128 {
                    want_flag_mask |= 1u128 << bit;
                }
            }
        }
    }
    let mnem_order: Vec<String> = inst.mods.clone();
    let fb = &ctx.fb;
    let multi = &ctx.multi;
    let ct = &ctx.ct;
    let pins = &ctx.pins;

    let want = wtoks.sub(ct);
    for _ in 0..10 {
        if super::budget::expired() {
            return None;
        }
        let entry = memo.decode(v, ic, lossless, order);
        let dec = entry.dec.as_str();
        let (dinst, dtoks) = match &entry.parsed {
            Some((d, t)) => (d, t),
            None => {
                reasons.push(format!("decode/parse failed: ValueError: {}", dec));
                return None;
            }
        };
        let got = dtoks.sub(ct);
        let missing = want.sub(&got);
        let extra = got.sub(&want);
        if dbg_on() {
            let f = |c: &TokenBag| {
                c.iter()
                    .filter(|(_, n)| *n > 0)
                    .map(|(t, n)| format!("{}x{}", t, n))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            eprintln!("[rep] dedup={} decoded={}", dedup, dec);
            eprintln!(
                "      want=[{}] got=[{}] missing=[{}] extra=[{}]",
                f(&want),
                f(&got),
                f(&missing),
                f(&extra)
            );
        }
        // When cNEG in `extra` is the only difference (we asked `-1`, the decode
        // renders `-0x1`), run the acceptance predicates early. Not for cNEG in
        // `missing`: that is a negation the variant cannot write (`MOV R0, -0x10`
        // would read back as `0xfffffff0`), and an ungated hoist moves bytes on
        // sm_90a IADD3.X shorthands.
        let only_cneg = missing.iter().all(|(t, c)| c <= 0 || t == "cNEG")
            && extra.iter().all(|(t, c)| c <= 0 || t == "cNEG")
            && extra.get("cNEG") > 0
            && missing.get("cNEG") <= 0;
        if only_cneg
            && (inst_eq_at_ic(dinst, inst, true, v, ic, &ctx.ambiguous_head)
                || elided_eq(v, unbound, ic, dinst, inst, true, &ctx.ambiguous_head)
                || (sub_elide && sub_elided(v, unbound, ic, dinst, inst, true, &ctx.ambiguous_head)))
        {
            return Some(ic);
        }
        // A table alias can change operand presence without changing token counts,
        // which the structural early exit below cannot tell apart.
        if !ctx.jfam.is_empty() && jwindow_on() {
            if let Some(nic) = joint_window_accept(
                ic, v, inst, ctx, order, &want, want_flag_mask,
                unbound, sub_elide, lossless, memo,
            ) {
                return Some(nic);
            }
        }
        // Bail only when no missing token has a writer and no extra a clearer: an
        // extra token can gate structure (WARPSYNC's COLLECTIVE bit forces a phantom
        // imm operand until cleared).
        if !inst_eq_at_ic(dinst, inst, false, v, ic, &ctx.ambiguous_head)
            && !elided_eq(v, unbound, ic, dinst, inst, false, &ctx.ambiguous_head)
            && !(sub_elide && sub_elided(v, unbound, ic, dinst, inst, false, &ctx.ambiguous_head))
            && !missing.iter().any(|(t, _)| {
                // A token may be writable only as part of a compound value (HFMA2's
                // `MMA.BF16_V2`); the multi pass below is its only writer.
                writers.contains(t) || ctx.multi_tok.contains(t)
            })
            && !extra.iter().any(|(t, _)| {
                writers.contains(t)
                    || clear_compound_extra(ic, v, t, &want, pins, dedup).is_some()
            })
        {
            reasons.push(format!("structure mismatch: decoded '{}'", dec));
            return None;
        }
        let missing_empty = missing.iter().all(|(_, c)| c <= 0);
        let extra_empty = extra.iter().all(|(_, c)| c <= 0);
        if missing_empty && extra_empty {
            if inst_eq_at_ic(dinst, inst, true, v, ic, &ctx.ambiguous_head)
                || elided_eq(v, unbound, ic, dinst, inst, true, &ctx.ambiguous_head)
                || (sub_elide && sub_elided(v, unbound, ic, dinst, inst, true, &ctx.ambiguous_head))
            {
                return Some(ic);
            }
            // Same multiset, wrong order inside one compound group (F2F seeded `F32.BF16`,
            // text `BF16.F32`): re-point to the in-order sibling. Cannot oscillate.
            if let Some(nic) = reorder_group_value(ic, v, &mnem_order, pins, fb) {
                ic = nic;
                continue;
            }
            // The same permutation spanning two groups (QMUL4's fp8 slots); returns a
            // finished word or nothing. Armed only last (see `XGROUP`).
            let dec_owned = dec.to_string();
            if xgroup_on() {
                if let Some(nic) = reorder_across_groups(
                    ic, v, inst, ctx, order, lossless, unbound, sub_elide, memo,
                ) {
                    return Some(nic);
                }
            }
            reasons.push(format!(
                "token attachment/order mismatch: decoded '{}'",
                dec_owned
            ));
            return None;
        }
        // A multi-token value in one shot when a token is missing and no part
        // over-counts: the write replaces the group's current parts, so each part must
        // fit missing(p) + cur(p) (STG.E with `.64` already in the sub dtype kept `E.64`
        // eligible and wrote a second 64). The debug trace keeps the printing scan.
        let combo = if let (Some(mf), false) = (&ctx.mfast, dbg_on()) {
            fast_pick(
                mf,
                ic,
                &missing,
                &want,
                &dinst.mods,
                &mnem_order,
                multi,
                dedup,
            )
            .map(|i| {
                let (gw, code, parts, g) = &multi[i];
                (gw.clone(), *code, parts.join("."), *g)
            })
        } else {
        let elig: Vec<&(Vec<(u32, u32)>, u128, Vec<String>, &Value)> = multi
            .iter()
            .filter(|(gw, code, parts, g)| {
                if !parts.iter().any(|t| missing.get(t) > 0) {
                    if dbg_on() {
                        eprintln!("      [elig] code={} {:?} -> no (no wanted-missing part)", code, parts);
                    }
                    return false;
                }
                let cur_raw = wread(ic, gw).to_string();
                let cur_val = g
                    .get("values")
                    .and_then(|m| m.get(&cur_raw))
                    .and_then(|x| x.as_str());
                let cand = TokenBag::from_items(parts);
                let cur_str = match cur_val {
                    Some(s) => s,
                    // Untabled current raw: the decoder fell back to fragments `cur` cannot see
                    // (F2FP head at raw 0), so bound each part by the total want instead.
                    None => {
                        let ok = cand.iter().all(|(p, c)| c <= want.get(p));
                        if dbg_on() {
                            eprintln!(
                                "      [elig] code={} {:?} cur_raw={} UNTABLED -> {}",
                                code, parts, cur_raw, ok
                            );
                        }
                        return ok;
                    }
                };
                let cur = TokenBag::from_dotted(cur_str);
                // Dedup mode: a part another head source renders may be restated. Operand
                // tokens are not in `dinst.mods`, so cross-level over-counts stay caught.
                let fits = cand.iter().all(|(p, c)| {
                    c <= missing.get(p) + cur.get(p)
                        || (dedup && cur.get(p) == 0 && dinst.mods.iter().any(|m| m == p))
                });
                if dbg_on() {
                    eprintln!(
                        "      [elig] code={} {:?} cur_raw={} cur={:?} -> {}",
                        code, parts, cur_raw, cur_str, fits
                    );
                }
                fits
            })
            .collect();
        // Prefer values whose parts follow the text order. A route-aware pick here
        // broke texts that assemble; `route_snap` fixes routing at the end instead.
        elig.iter()
            .find(|(_gw, _code, parts, _g)| in_order(parts, &mnem_order))
            .or_else(|| elig.first())
            .map(|(gw, code, parts, g)| (gw.clone(), *code, parts.join("."), *g))
        };
        if let Some((gw, code, tok_str, g)) = combo {
            // `None`: every code flips a hard bit; fall through to the standalone writers.
            if let Some(code) = pin_adjust_group_code(
                ic,
                g,
                &gw,
                code,
                &tok_str,
                pins,
                fb,
                ctx.indexed_codes(g, &tok_str),
            ) {
                let nic = wwrite(ic, &gw, code) | want_flag_mask;
                // A no-change write repeats the same state until the cap (an emit_when-gated
                // SM103a `.H1.B1` whose head format token is still unwritten), so fall
                // through to the standalone writers instead.
                if nic != ic {
                    ic = nic;
                    continue;
                }
            }
        }
        let mut progress = false;
        for (tok, _cnt) in missing.iter() {
            let empty: Vec<WOpt> = Vec::new();
            let opts = writers.get(tok).unwrap_or(&empty);
            let mut i = attempt
                .iter()
                .find(|(k, _)| k == tok)
                .map(|(_, n)| *n)
                .unwrap_or(0);
            if i >= opts.len() {
                // A token whose only writer is a compound value is the combo pass's job; its
                // render may appear on the next decode once the gate's context is written.
                if opts.is_empty() && ctx.multi_tok.contains(tok) {
                    continue;
                }
                // Gate revisit: a context token written later can activate a gated option the
                // cursor already passed. Clear this token's gate-failed windows, then retry
                // options that render now. The clear touches only bits the group owns alone,
                // and only when render-inert; otherwise keep the refusal rather than ship
                // bytes the text never wrote (stale windows can share hard LDG bits).
                let tok_s: &str = tok;
                let mut nic = ic;
                let mut clear_blocked = false;
                for o in opts.iter() {
                    if let WOpt::Group { g, wins, val: _ } = o {
                        if g.get("emit_when").is_some()
                            && active_group_token(g, nic).map(|x| x.0) != Some(tok_s)
                        {
                            let keep = raw_of_instr_mask(
                                wins,
                                ctx.hard_pin_mask | other_group_mask(v, wins),
                            );
                            let cur = wread(nic, wins);
                            let code = cur & keep;
                            if code == cur {
                                continue; // nothing beyond protected bits
                            }
                            let cand = wwrite(nic, wins, code);
                            if active_group_token(g, cand).is_none()
                                && others_render_neutral(v, g, nic, cand)
                            {
                                nic = cand;
                            } else {
                                clear_blocked = true;
                            }
                        }
                    }
                }
                let revisit = if clear_blocked {
                    None
                } else {
                    (0..opts.len()).find(|&j| match &opts[j] {
                        WOpt::Group { g, wins, val } => {
                            g.get("emit_when").is_some()
                                && gated_group_renders(g, wins, nic, *val, tok)
                                && wwrite(nic, wins, *val) != ic
                        }
                        _ => false,
                    })
                };
                if let Some(j) = revisit {
                    if dbg_on() {
                        eprintln!(
                            "      [writer] '{}' gate revisit -> option {}",
                            tok, j
                        );
                    }
                    ic = nic;
                    i = j;
                } else {
                    if dbg_on() {
                        eprintln!(
                            "      [writer] '{}' attempt={} of {} options -> GIVE UP",
                            tok,
                            i,
                            opts.len()
                        );
                    }
                    reasons.push(format!("no writer for missing token '{}'", tok));
                    return None;
                }
            }
            // Prefer the first gated option the decoder would render: writing into a
            // gate-failed sibling strands the token or ships a silent junk bit.
            let mut pick = i;
            let mut snapped: Option<u128> = None;
            if let WOpt::Group { g, wins, val } = &opts[i] {
                if !gated_group_renders(g, wins, ic, *val, tok) {
                    if let Some(j) = (i + 1..opts.len()).find(|&j| match &opts[j] {
                        WOpt::Group { g, wins, val } => {
                            gated_group_renders(g, wins, ic, *val, tok)
                        }
                        _ => true,
                    }) {
                        pick = j;
                    } else {
                        // No option renders: the context holds an alias outside every gate. Snap it
                        // to a render-neutral `value_in` member (`snap_gate_context`).
                        for (j, o) in opts.iter().enumerate().skip(i) {
                            if let WOpt::Group { g, wins, val } = o {
                                if let Some(nic) =
                                    snap_gate_context(ic, v, g, wins, *val, tok, ctx)
                                {
                                    pick = j;
                                    snapped = Some(nic);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            match attempt.iter_mut().find(|(k, _)| k == tok) {
                Some((_, n)) => *n = pick + 1,
                None => attempt.push((tok.to_string(), pick + 1)),
            }
            if let Some(nic) = snapped {
                ic = nic | want_flag_mask;
                progress = true;
                continue;
            }
            match &opts[pick] {
                // Hard pins bind flag and `when` writers too: in desc form nothing but
                // nvdisasm would see the flip. Latent: no shipped variant overlaps them.
                WOpt::Flag(bit) => {
                    let m = 1u128 << bit;
                    if ctx.hard_pin_mask & m != 0 && ic & m == 0 {
                        reasons.push(format!(
                            "flag writer for '{}' would flip hard-pinned \
                             bracket-shape bit {}",
                            tok, bit
                        ));
                        progress = true;
                        continue;
                    }
                    ic |= m;
                }
                WOpt::Cond(bitconds) => {
                    if let Some(&(b, _)) = bitconds.iter().find(|&&(b, want)| {
                        let m = 1u128 << b;
                        ctx.hard_pin_mask & m != 0
                            && ((ic >> b) & 1 != 0) != (want != 0)
                    }) {
                        reasons.push(format!(
                            "conditional writer for '{}' would flip \
                             hard-pinned bracket-shape bit {}",
                            tok, b
                        ));
                        progress = true;
                        continue;
                    }
                    for &(b, want_bit) in bitconds {
                        if want_bit != 0 {
                            ic |= 1u128 << b;
                        } else {
                            ic &= !(1u128 << b);
                        }
                    }
                }
                WOpt::Group { g, wins, val } => {
                    match pin_adjust_group_code(
                        ic,
                        g,
                        wins,
                        *val,
                        tok,
                        pins,
                        fb,
                        ctx.indexed_codes(g, tok),
                    ) {
                        Some(val) => ic = wwrite(ic, wins, val) | want_flag_mask,
                        None => {
                            // The cursor already advanced past this option; count that as progress.
                            reasons.push(format!(
                                "writer for '{}' would overwrite a text-derived pin",
                                tok
                            ));
                            progress = true;
                            continue;
                        }
                    }
                }
            }
            progress = true;
        }
        if progress {
            // A group write may have displaced the extra token; re-decode first.
            continue;
        }
        for (tok, _cnt) in extra.iter() {
            let mut cleared = false;
            if let Some(flags) = v.get("flags").and_then(|x| x.as_array()) {
                for f in flags {
                    if f.get("name").and_then(|x| x.as_str()) == Some(tok) {
                        if let Some(bit) = f.get("bit").and_then(|x| x.as_u64()) {
                            if bit < 128 && (ic >> bit) & 1 == 1 {
                                ic &= !(1u128 << bit);
                                cleared = true;
                                break;
                            }
                        }
                    }
                }
            }
            if !cleared {
                let empty: Vec<WOpt> = Vec::new();
                for opt in writers.get(tok).unwrap_or(&empty) {
                    match opt {
                        WOpt::Flag(bit) => {
                            if (ic >> bit) & 1 == 1 {
                                ic &= !(1u128 << bit);
                                cleared = true;
                                break;
                            }
                        }
                        WOpt::Cond(_) => continue,
                        WOpt::Group { g, wins, .. } => {
                            let cur = wread(ic, wins).to_string();
                            let cur_tok = g
                                .get("values")
                                .and_then(|m| m.get(&cur))
                                .and_then(|x| x.as_str());
                            if cur_tok != Some(tok) {
                                continue;
                            }
                            // A gate-inactive group renders nothing, so it cannot be the extra's source.
                            if g.get("emit_when").is_some()
                                && active_group_token(g, ic).map(|x| x.0) != Some(tok)
                            {
                                continue;
                            }
                            let hard_raw = hard_pin_raw_mask(wins, pins);
                            let cur_code = wread(ic, wins);
                            let ev: Option<u128> = match ctx.empty_group_value_cached(g) {
                                Some(e) => ((e as u128 ^ cur_code) & hard_raw == 0)
                                    .then_some(e as u128),
                                None => {
                                    // Implicit empty: an untabled code. Prefer one keeping every contested bit
                                    // (shared with another group or a pin): the smallest absent code for the target
                                    // F2FP `BF16` flipped `mod_75_4`'s bit 84 and oscillated; code 2 is what
                                    // gold uses. Smallest absent remains the tie-break.
                                    let vmap = g.get("values").and_then(|x| x.as_object());
                                    let n = wlen(wins);
                                    let limit: u128 = if n >= 128 { u128::MAX } else { 1u128 << n };
                                    let present = ctx.present_codes(g, n);
                                    if present.is_some_and(|p| p.full) {
                                        None
                                    } else {
                                        let contested = pin_raw_mask(wins, pins)
                                            | raw_of_instr_mask(wins, other_group_mask(v, wins));
                                        if let Some(p) = present {
                                            absent_code_in(&p.bits, limit, cur_code, contested, hard_raw)
                                        } else {
                                            let mut found: Option<u128> = None;
                                            let mut c: u128 = 0;
                                            while c < limit {
                                                let absent = vmap
                                                    .map_or(true, |m| !m.contains_key(&c.to_string()));
                                                if absent {
                                                    if (c ^ cur_code) & contested == 0 {
                                                        found = Some(c);
                                                        break;
                                                    }
                                                    // The soft fallback may disturb a sibling group, never a hard bit.
                                                    if found.is_none()
                                                        && (c ^ cur_code) & hard_raw == 0
                                                    {
                                                        found = Some(c);
                                                    }
                                                }
                                                c += 1;
                                            }
                                            found
                                        }
                                    }
                                }
                            };
                            let ev = match ev {
                                Some(e) => e,
                                None => continue,
                            };
                            ic = wwrite(ic, wins, ev);
                            cleared = true;
                            break;
                        }
                    }
                }
            }
            if !cleared {
                // Token is one part of a compound value: re-point the group to its wanted
                // subset. That write can shed several extras at once (LDGSTS `E.BYPASS.EF`),
                // so re-decode instead of clearing stale ones.
                if let Some(newic) = clear_compound_extra(ic, v, tok, &want, pins, dedup) {
                    ic = newic;
                    progress = true;
                    break;
                }
            }
            if !cleared {
                reasons.push(format!("cannot clear extra token '{}'", tok));
                return None;
            }
            progress = true;
        }
        if !progress {
            reasons.push("repair loop stalled".to_string());
            return None;
        }
    }
    reasons.push("repair loop did not converge".to_string());
    return None;
}

