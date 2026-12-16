//! SASS text -> 128-bit word, natively from `schema.json`: parse, pick
//! candidates (`ins_key_index` plus a by-base fallback), seed from the variant's
//! constants, repair modifiers by decode, and accept only if the routed
//! canonical decode parses equal to the input. Fail-closed.
//!
//! Callers must embed `tools/modifier_order.json` as `schema["_modifier_order"]`:
//! the canonical schema's own embedded table differs on a few mnemonics.

pub mod budget;
pub mod encode;
pub mod eq;
pub mod fill;
pub mod float;
pub mod repair;
pub mod when;
pub mod windows;

use serde_json::Value;

use regen_core::decoder::decode_with_variant;
use regen_core::Resolver;

use crate::parser::{parse_legacy, LInst};

use self::encode::{compatible, set_predicate, FloatSlots};
use self::eq::{atoms, elided_eq, inst_eq_at_ic, sub_elided};

use self::float::has_lossless_fi;
use self::repair::{repair, repair_ctx, verify_decode, DecodeMemo, RepairCtx};
use self::windows::{
    all_modifier_groups, group_wins, py_truthy, slot_groups, wins as slot_wins, wread, wwrite,
};

mod claims;
pub use claims::*;

#[cfg(test)]
mod tests;
mod stats;

pub const MASK128: u128 = u128::MAX;

/// Text could not be assembled; `.reasons` holds per-candidate failures (at most 40).
#[derive(Debug)]
pub struct AssembleError {
    pub msg: String,
    pub reasons: Vec<String>,
    /// The row deadline passed first: no verdict either way. Only set under a deadline.
    pub budget: bool,
}

impl AssembleError {
    /// The error a search that ran past its row deadline returns.
    pub fn budget(text: &str) -> Self {
        AssembleError {
            msg: format!("row budget spent assembling {:?}", text.trim()),
            reasons: vec!["budget".to_string()],
            budget: true,
        }
    }
}

impl std::fmt::Display for AssembleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.msg)
    }
}

impl std::error::Error for AssembleError {}

/// A successful assembly. `vk` is the routed owner of the bytes; `builder_vk`
/// is the template the encoder built through. They differ when the router
/// prefers a sibling or alias for the same bytes.
#[derive(Debug, Clone)]
pub struct Assembled {
    pub ic: u128,
    pub vk: String,
    pub builder_vk: String,
    pub sass: String,
    /// The candidate this request's search accepted; `vk` may differ. For an elided
    /// text the bytes come from its full spelling (`through_full_spelling`) while
    /// `cand` stays the elided reading's candidate. An oracle-verifying caller that
    /// finds the bytes wrong retries with it excluded (`assemble_excluding`).
    pub cand: String,
}

/// Scheduling bits 105-121 are not derivable from SASS text, so callers pass them.
#[derive(Debug, Clone, Copy)]
pub struct Control {
    pub stall: u32,
    pub yield_: u32,
    pub wr_barrier: u32,
    pub rd_barrier: u32,
    pub wait_mask: u32,
}

impl Default for Control {
    fn default() -> Self {
        Control {
            stall: 1,
            yield_: 0,
            wr_barrier: 7,
            rd_barrier: 7,
            wait_mask: 0,
        }
    }
}

/// (name, width) of the five control fields, in bit order from 105 up.
pub const CONTROL_FIELDS: [(&str, u32); 5] = [
    ("stall", 4),
    ("yield", 1),
    ("wr_barrier", 3),
    ("rd_barrier", 3),
    ("wait_mask", 6),
];

impl Control {
    /// Refuse a control word that cannot be encoded as asked; never mask it.
    /// Every field must fit its width (masking turns `stall = 16` into no pad), and
    /// `yield=1` with `stall == 0` or `stall >= 12` is an encoding nvdisasm 13.4
    /// rejects on every arch. Whether `stall = 0` suits an opcode is the scheduler's
    /// `check_sched_invariants` job.
    pub fn validate(&self) -> Result<(), String> {
        let vals = [
            self.stall,
            self.yield_,
            self.wr_barrier,
            self.rd_barrier,
            self.wait_mask,
        ];
        for ((name, width), v) in CONTROL_FIELDS.iter().zip(vals) {
            let max = (1u32 << width) - 1;
            if v > max {
                return Err(format!(
                    "control field '{}' = {} does not fit its {}-bit field (0..{}); \
                     refusing to silently truncate it into a different, \
                     valid-looking encoding",
                    name, v, width, max
                ));
            }
        }
        if self.yield_ == 1 && (self.stall == 0 || self.stall >= 12) {
            return Err(format!(
                "control word (yield=1, stall={}) is not an encodable control \
                 word: nvdisasm rejects yield=1 with stall=0 or stall>=12 on \
                 every arch; use stall 1..11 with yield=1, or yield=0",
                self.stall
            ));
        }
        Ok(())
    }
}

pub fn control_word(c: &Control) -> u128 {
    let mut w = ((c.stall & 0xF) as u128) << 105;
    w |= ((c.yield_ & 0x1) as u128) << 109;
    w |= ((c.wr_barrier & 0x7) as u128) << 110;
    w |= ((c.rd_barrier & 0x7) as u128) << 113;
    w |= ((c.wait_mask & 0x3F) as u128) << 116;
    w
}

/// May the text have omitted the operands that make the canonical decode
/// longer? Hand-written SASS elides operands left at their sentinel (`IADD3 R4,
/// R2, R3, RZ` for nvdisasm's `IADD3 R4, PT, PT, R2, R3, RZ`); the corpus only
/// holds full spellings, so no corpus gate saw this refused. Generic and
/// fail-closed:
///  1. the word routes back to the encoding variant;
///  2. each omitted slot is a plain non-composite field at its all-ones
///     sentinel (immediates default to 0, so none is invented);
///  3. the omitted operands are exactly what the decode has and the request
///     lacks (`align_elided`);
///  4. each is a plain register no request operand could have meant
///     (`eq::elision_unclaimed`): `VOTE.ANY R7, !P0` may omit the PT
///     destination, `UIADD3.X UR59, UP0, !UPT` may not omit the UR one;
///  5. without them the decode equals the request under the ordinary gate.
/// The result's `sass` is the full canonical spelling.
fn elision_ok(
    v: &Value,
    routed_back: bool,
    unbound: &[usize],
    ic: u128,
    dinst: &LInst,
    inst: &LInst,
    ambig: &[String],
) -> bool {
    // Routing back keeps the slot indices about the same instruction.
    routed_back && elided_eq(v, unbound, ic, dinst, inst, true, ambig)
}

/// Holds the schema by reference; iteration follows schema order.
pub struct Assembler<'a> {
    pub schema: &'a Value,
    variants: &'a serde_json::Map<String, Value>,
    index: Option<&'a serde_json::Map<String, Value>>,
    /// base_name -> variant keys in schema order, stably sorted by descending
    /// gold_rows. Only trial order: the loop is fail-closed, so order affects which
    /// candidate wins first and, past the cap, reachability.
    by_base: Vec<(&'a str, Vec<&'a str>)>,
    route: Resolver<'a>,
    /// `schema["_modifier_order"]` (= tools/modifier_order.json content).
    order: Option<&'a Value>,
    /// Per-variant repair invariants, each built once: all at load (`new`), or each on the first
    /// text that tries its variant (`lazy`, read through `rctx`).
    rctx: std::collections::HashMap<&'a str, std::sync::OnceLock<RepairCtx<'a>>>,
    /// `(bit, value)` pairs a variant needs to out-rank a more specific sibling
    /// (`build_shadow_bits`).
    shadow: std::collections::HashMap<&'a str, Vec<(u32, u128)>>,
}

/// A variant whose `opcode_parts` are a strict subset of a sibling's is
/// unreachable by seeding: the router prefers the more specific sibling (sm_121a
/// `3089.LEA_R_P_R_UR_R_I_P` lost 6,769 rows to a sibling with an extra
/// [73,1]=0). Its identity includes the negation of the sibling's extra part:
/// for a sibling distinguished by exactly one extra single-bit part, require
/// that bit to differ. Disjunctions and wide parts are skipped rather than
/// guessed; conflicting demands drop the bit. Census: 391 of 7,827 variants
/// shadowed, 261 single-bit. The fail-closed gate still checks every result.
fn build_shadow_bits<'a>(
    variants: &'a serde_json::Map<String, Value>,
) -> std::collections::HashMap<&'a str, Vec<(u32, u128)>> {
    fn parts(v: &Value) -> Vec<(u32, u32, u128)> {
        v.get("opcode_parts")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|p| {
                        Some((
                            p.get("start")?.as_u64()? as u32,
                            p.get("len")?.as_u64()? as u32,
                            p.get("value")?.as_u64()? as u128,
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
    let mut by_op: std::collections::HashMap<&str, Vec<&str>> =
        std::collections::HashMap::new();
    for vk in variants.keys() {
        by_op
            .entry(vk.split('.').next().unwrap_or(""))
            .or_default()
            .push(vk.as_str());
    }
    let mut out: std::collections::HashMap<&'a str, Vec<(u32, u128)>> =
        std::collections::HashMap::new();
    for (vk, v) in variants {
        let pv = parts(v);
        let sibs = match by_op.get(vk.split('.').next().unwrap_or("")) {
            Some(s) => s,
            None => continue,
        };
        let mut req: Vec<(u32, u128)> = Vec::new();
        let mut bad: Vec<u32> = Vec::new();
        for sk in sibs {
            if *sk == vk.as_str() {
                continue;
            }
            let pw = parts(&variants[*sk]);
            if !pv.iter().all(|p| pw.contains(p)) || pw.len() <= pv.len() {
                continue;
            }
            let extra: Vec<_> = pw.iter().filter(|p| !pv.contains(p)).collect();
            if extra.len() != 1 || extra[0].1 != 1 {
                continue; // disjunction or wider field — no unambiguous choice
            }
            let (bit, _, val) = *extra[0];
            let want = 1 - (val & 1);
            match req.iter().find(|(b, _)| *b == bit) {
                Some((_, w)) if *w != want => bad.push(bit),
                Some(_) => {}
                None => req.push((bit, want)),
            }
        }
        req.retain(|(b, _)| !bad.contains(b));
        if !req.is_empty() {
            out.insert(vk.as_str(), req);
        }
    }
    out
}

impl<'a> Assembler<'a> {
    /// An assembler with every variant's repair invariants built, so no text pays for them
    /// inside its own time budget (a `sass template` child's requests).
    pub fn new(schema: &'a Value) -> Self {
        let asm = Self::lazy(schema);
        for vk in asm.variants.keys() {
            asm.rctx(vk);
        }
        asm
    }

    /// `new` without the repair invariants, which each variant's first text then builds. For
    /// callers whose texts have no budget (`sass serve`, `sass assemble`): building them all was
    /// most of a process's start and memory, because the CUDA 13.5 schemas table every value of
    /// an 18 or 19 bit joint window on a few variants.
    pub fn lazy(schema: &'a Value) -> Self {
        let variants = schema
            .get("variants")
            .and_then(|x| x.as_object())
            .expect("schema has no variants");
        let index = schema.get("ins_key_index").and_then(|x| x.as_object());
        let mut by_base: Vec<(&'a str, Vec<&'a str>)> = Vec::new();
        for (vk, v) in variants {
            // Nameless variants would land in a bucket nothing reads.
            let base = match v.get("base_name").and_then(|x| x.as_str()) {
                Some(b) => b,
                None => continue,
            };
            match by_base.iter_mut().find(|(k, _)| *k == base) {
                Some((_, list)) => list.push(vk.as_str()),
                None => by_base.push((base, vec![vk.as_str()])),
            }
        }
        for (_, vks) in by_base.iter_mut() {
            // Reverse avoids negating i64::MIN on malformed schemas.
            vks.sort_by_key(|k| {
                std::cmp::Reverse(
                    variants
                        .get(*k)
                        .and_then(|v| v.get("gold_rows"))
                        .and_then(|x| x.as_i64())
                        .unwrap_or(0),
                )
            });
        }
        let mut rctx = std::collections::HashMap::with_capacity(variants.len());
        for vk in variants.keys() {
            rctx.insert(vk.as_str(), std::sync::OnceLock::new());
        }
        let shadow = build_shadow_bits(variants);
        Assembler {
            schema,
            variants,
            index,
            by_base,
            route: Resolver::build(schema),
            order: schema.get("_modifier_order"),
            rctx,
            shadow,
        }
    }

    /// The repair invariants of variant `vk`, built on first use; None when the schema has no `vk`.
    fn rctx(&self, vk: &str) -> Option<&RepairCtx<'a>> {
        let cell = self.rctx.get(vk)?;
        Some(cell.get_or_init(|| repair_ctx(&self.variants[vk])))
    }

    // Known latent hazard: `truncate(CAP)` drops compatible candidates past 128, so
    // reachability would depend on gold_rows order. No shipped family is near CAP;
    // the fix is to try all or refuse explicitly, never truncate silently.
    fn candidates(&self, inst: &LInst) -> Vec<&'a str> {
        const CAP: usize = 128;
        let key = inst.get_key();
        let base_key = key.split(':').next().unwrap_or("").to_string();
        // `no_assemble`: decode owns real words, build refuses (the target
        // 574.F2FP_R_UR_R's poisoned value_table accepted 206k plain-R texts).
        // Excluded from both candidate sources.
        let buildable = |vk: &str| -> bool {
            self.variants
                .get(vk)
                .and_then(|v| v.get("no_assemble"))
                .and_then(|x| x.as_bool())
                != Some(true)
        };
        let mut cands: Vec<&'a str> = Vec::new();
        for k in [key.as_str(), base_key.as_str()] {
            let list = self
                .index
                .and_then(|m| m.get(k))
                .and_then(|x| x.as_array());
            if let Some(list) = list {
                for vk in list {
                    if let Some(vk) = vk.as_str() {
                        if let Some((real, _)) = self.variants.get_key_value(vk) {
                            let real = real.as_str();
                            if !cands.contains(&real) && buildable(real) {
                                cands.push(real);
                            }
                        }
                    }
                }
            }
        }
        if let Some((_, vks)) = self.by_base.iter().find(|(b, _)| *b == inst.base_name) {
            for vk in vks {
                if !cands.contains(vk) && buildable(vk) {
                    cands.push(vk);
                }
            }
        }
        cands.truncate(CAP);
        cands
    }

    /// Returns the word and the emitting slots that consumed no text operand, which
    /// `elision_ok` must vet before accepting an omission.
    fn try_variant(
        &self,
        vk: &str,
        inst: &LInst,
        reasons: &mut Vec<String>,
        allow_elide: bool,
        use_shadow: bool,
        // PASS 4: this slot consumes no text, so a later same-kind slot takes the
        // operand. `None` is the plain greedy binding.
        skip_slot: Option<usize>,
        memo: &mut DecodeMemo,
    ) -> Option<(u128, Vec<usize>, u128)> {
        let v = self.variants.get(vk)?;
        let w = self.rctx(vk)?;
        let mut ic: u128 = 0;
        // Seed reserved_bits, then opcode, then opcode_parts: routing identity must win
        // overlaps (non-WIDE IMAD's reserved [75,1]=1 overlaps opcode_part [74,3]=0).
        if let Some(rbs) = v.get("reserved_bits").and_then(|x| x.as_array()) {
            for rb in rbs {
                ic = seed_win(ic, rb);
            }
        }
        if let Some(op) = v.get("opcode") {
            if py_truthy(op) && op.get("len").map_or(false, py_truthy) {
                ic = seed_win(ic, op);
            }
        }
        if let Some(parts) = v.get("opcode_parts").and_then(|x| x.as_array()) {
            for p in parts {
                ic = seed_win(ic, p);
            }
        }
        // PASS 3 only: disqualify more specific siblings (`build_shadow_bits`). Earlier
        // it changed bytes and attribution on rows that already assemble.
        if use_shadow {
            if let Some(bits) = self.shadow.get(vk) {
                for &(b, want) in bits {
                    ic = (ic & !(1u128 << b)) | (want << b);
                }
            }
        }
        if let Some(ops) = v.get("operands").and_then(|x| x.as_array()) {
            for o in ops {
                ic = encode::default_operand(ic, o, reasons)?;
            }
        }
        // Seed top-level groups that have an empty-named value to its canonical code.
        if let Some(gs) = v.get("modifier_groups").and_then(|x| x.as_array()) {
            for g in gs {
                // Cached per schema load (RepairCtx::egv) — the value is pure
                // in the group, and re-deriving it here scanned 196k-value
                // fresh-schema tables once per plan try.
                if let Some(ev) = w.empty_group_value_cached(g) {
                    ic = wwrite(ic, &group_wins(g), ev as u128);
                }
            }
        }
        // A conditional `branch_target` bias can be inverted only once the bits its
        // clause reads are set, and `repair` places those modifiers last; settle them
        // from the text first (a no-op without `offset_when`).
        ic = crate::assembler::repair::seed_offset_when_bits(ic, w, inst);
        ic = set_predicate(ic, v, &inst.predicate, reasons)?;
        static EMPTY: Vec<Value> = Vec::new();
        let schema_ops = v
            .get("operands")
            .and_then(|x| x.as_array())
            .unwrap_or(&EMPTY);
        let mut float_slots: FloatSlots = Vec::new();
        let mut ti = 0usize;
        let mut unbound: Vec<usize> = Vec::new();
        // Slots that consumed a text operand; `fill::final_pass` fills the others.
        let mut bound: Vec<bool> = vec![false; schema_ops.len()];
        // Presence conditions can overlap opcode parts; in the last repair phase solve
        // them with identity pinned, or a presence code can clear a selector.
        let mut identity_mask = 0;
        if repair::jwindow_on() {
            for p in v.get("opcode").into_iter().chain(
                v.get("opcode_parts").and_then(|x| x.as_array()).into_iter().flatten()
            ) {
                if let (Some(st), Some(ln)) = (p.get("start").and_then(|x| x.as_u64()),
                                              p.get("len").and_then(|x| x.as_u64())) {
                    identity_mask |= when::win_mask(&[(st as u32, ln as u32)]);
                    ic = seed_win(ic, p);
                }
            }
        }
        // A skip index naming no eligible slot would repeat the greedy binding.
        if let Some(k) = skip_slot {
            let eligible = schema_ops.get(k).map_or(false, |o| {
                o.get("emit").and_then(|x| x.as_str()) != Some("never")
                    || o.get("emit_force_when").is_some()
            });
            if !eligible {
                return None;
            }
        }
        for (oi, o) in schema_ops.iter().enumerate() {
            // A plain `emit: never` slot consumes no text; with an `emit_force_when` it can
            // render and stays eligible.
            if o.get("emit").and_then(|x| x.as_str()) == Some("never")
                && o.get("emit_force_when").is_none()
            {
                continue;
            }
            // PASS 4: force THIS slot to consume no text, so a later same-kind
            // slot takes the operand greedy binding would have placed here.
            if skip_slot == Some(oi) {
                unbound.push(oi);
                continue;
            }
            // Greedy left-to-right binding: the author's order is the only defensible
            // reading of an elided text (`ISETP.GE.AND P0, R5, UR5` also fits `PT, P0, R5,
            // UR5, PT`). Pass 4 relaxes it only when nothing else was accepted: several
            // nonsentinel slots of one kind make the text ambiguous (sm_103a
            // `3646.SYNTH_R_R_R_UR`), and only the gate can resolve that. A skipped slot
            // the next operand could fill is never read as an elision.
            if ti < inst.ops.len() && compatible(o, &inst.ops[ti]) {
                ic = encode::encode_operand(ic, o, &inst.ops[ti], &mut float_slots,
                                                   reasons, identity_mask)?;
                bound[oi] = true;
                ti += 1;
            } else {
                unbound.push(oi);
            }
        }
        if ti != inst.ops.len() {
            reasons.push(format!("{} text operand(s) had no slot", inst.ops.len() - ti));
            return None;
        }
        // Any `.reuse` operand enables the global reuse gate.
        if let Some(gb) = v.get("reuse_gate_bit").and_then(|x| x.as_u64()) {
            if reuse_present(inst) && gb < 128 {
                ic |= 1u128 << gb;
            }
        }
        if stats::on() {
            stats::EXPENSIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            stats::bump_vk(vk, 0);
        }
        // Only the elision pass may accept an omitted sentinel operand.
        let elide: Vec<usize> = if allow_elide { unbound.clone() } else { Vec::new() };
        // Float combinations keep their cap of 8 and their order; the branch dimension
        // is expanded after with its own cap, so neither evicts the other. Two filtered
        // passes rather than a partition avoid allocating on every plan try.
        let mut combos: Vec<Vec<(Vec<(u32, u32)>, u128)>> = vec![Vec::new()];
        let expand = |combos: &mut Vec<Vec<(Vec<(u32, u32)>, u128)>>,
                      wins: &Vec<(u32, u32)>,
                      cands: &Vec<u128>,
                      cap: usize| {
            let mut next: Vec<Vec<(Vec<(u32, u32)>, u128)>> = Vec::new();
            for c in combos.iter() {
                for &val in cands {
                    let mut nc = c.clone();
                    nc.push((wins.clone(), val));
                    next.push(nc);
                }
            }
            next.truncate(cap);
            *combos = next;
        };
        for (wins, cands, _) in float_slots.iter().filter(|(_, _, b)| !*b) {
            expand(&mut combos, wins, cands, 8);
        }
        // The branch dimension is expanded in full or refused, never truncated:
        // truncating pins the remaining literals to one hypothesis. No fleet variant
        // has more than one conditional branch operand.
        const BRANCH_CEIL: usize = 128;
        let bprod = float_slots
            .iter()
            .filter(|(_, _, b)| *b)
            .fold(1usize, |p, (_, c, _)| p.saturating_mul(c.len().max(1)));
        if combos.len().saturating_mul(bprod) > BRANCH_CEIL {
            reasons.push(format!(
                "{} conditional branch hypotheses x {} float combinations exceeds the \
                 {} cap -- refusing rather than dropping candidates",
                bprod,
                combos.len(),
                BRANCH_CEIL
            ));
            return None;
        }
        for (wins, cands, _) in float_slots.iter().filter(|(_, _, b)| *b) {
            expand(&mut combos, wins, cands, BRANCH_CEIL);
        }
        for combo in combos {
            let mut cic = ic;
            for (wins, val) in &combo {
                cic = wwrite(cic, wins, *val);
            }
            if let Some(out) =
                repair(cic, v, inst, w, reasons, self.order, &elide, allow_elide, memo)
            {
                // Bytes nvcc writes where the text shows nothing, judged by the gate like any
                // bit; a refusal tries the next combination.
                match fill::final_pass(out, v, &bound, self.order, reasons) {
                    Some((f, decided)) => return Some((f, unbound, decided)),
                    None => continue,
                }
            }
        }
        None
    }

    /// Assemble one SASS line. `control` defaults to stall=1, no yield, no barriers;
    /// `reuse` (bits 122-125) `None` takes the text's `.reuse` hints.
    pub fn assemble(
        &self,
        text: &str,
        control: Option<Control>,
        reuse: Option<u32>,
    ) -> Result<Assembled, AssembleError> {
        self.assemble_excluding(text, control, reuse, &[])
    }

    /// `assemble`, skipping candidates in `exclude` (by `Assembled::cand`): the
    /// oracle-retry loop's server half, since only nvdisasm can tell same-text
    /// encodings apart. Under a row deadline a search that runs past it returns
    /// `AssembleError::budget`, whatever it reached.
    pub fn assemble_excluding(
        &self,
        text: &str,
        control: Option<Control>,
        reuse: Option<u32>,
        exclude: &[String],
    ) -> Result<Assembled, AssembleError> {
        let r = self.assemble_search(text, control, reuse, exclude);
        if budget::expired() {
            return Err(AssembleError::budget(text));
        }
        r
    }

    fn assemble_search(
        &self,
        text: &str,
        control: Option<Control>,
        reuse: Option<u32>,
        exclude: &[String],
    ) -> Result<Assembled, AssembleError> {
        self.search(text, control, reuse, exclude, false)
    }

    /// An elided text's word is its full spelling's word: the elided
    /// acceptance decides the meaning (the routed lossless decode), and a strict
    /// search of that spelling makes the bytes. The elided build's own variant can
    /// leave unshown fields at values the full spelling writes differently (LEA.HI
    /// carry-in, UIADD3.X carry-out, sm_75 ATOMG size bit), invisible to nvdisasm.
    /// `cand` stays the elided candidate; `vk`/`builder_vk` name the full build.
    /// No strict acceptance of the full spelling refuses the elided text.
    fn through_full_spelling(
        &self,
        text: &str,
        elided: Assembled,
        gate_text: &str,
        control: Option<Control>,
        reuse: Option<u32>,
    ) -> Result<Assembled, AssembleError> {
        match self.search(gate_text, control, reuse, &[], true) {
            Ok(full) => {
                if stats::on() {
                    let c = if full.ic != elided.ic {
                        &stats::ELIDED_REBUILT_MOVED
                    } else {
                        &stats::ELIDED_REBUILT_SAME
                    };
                    c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(Assembled {
                    ic: full.ic,
                    vk: full.vk,
                    builder_vk: full.builder_vk,
                    sass: full.sass,
                    cand: elided.cand,
                })
            }
            Err(e) if e.budget => Err(AssembleError::budget(text)),
            Err(e) => {
                if stats::on() {
                    stats::ELIDED_REBUILT_REFUSED
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let why = format!(
                    "{}: the elided text reads as '{}', and that full spelling has no \
                     strict encoding ({}), so no word for the elided text can be vouched for",
                    elided.cand,
                    gate_text.trim(),
                    e.msg
                );
                let mut reasons = vec![why.clone()];
                reasons.extend(e.reasons.into_iter().take(39));
                Err(AssembleError {
                    msg: format!("could not assemble '{}': {}", text, why),
                    reasons,
                    budget: false,
                })
            }
        }
    }

    /// The candidate search. `strict_only` accepts only a word whose routed decode
    /// is the request, so the full-spelling rebuild cannot recurse.
    fn search(
        &self,
        text: &str,
        control: Option<Control>,
        reuse: Option<u32>,
        exclude: &[String],
        strict_only: bool,
    ) -> Result<Assembled, AssembleError> {
        // Check the control word first: an unencodable control is the caller's error,
        // never a variant failure.
        if let Some(c) = control.as_ref() {
            if let Err(why) = c.validate() {
                return Err(AssembleError {
                    msg: format!("control word rejected for {:?}: {}", text.trim(), why),
                    reasons: vec![why],
                    budget: false,
                });
            }
        }
        if let Some(r) = reuse.filter(|&r| r > 0xF) {
            let why = format!(
                "reuse nibble {} does not fit its 4-bit field (0..15); refusing to silently \
                 truncate it into another nibble",
                r
            );
            return Err(AssembleError {
                msg: format!("control word rejected for {:?}: {}", text.trim(), why),
                reasons: vec![why],
                budget: false,
            });
        }
        let inst = match parse_legacy(text.trim()) {
            Some(i) => i,
            None => {
                let why = format!("could not parse {:?}", text.trim());
                return Err(AssembleError {
                    msg: format!("parse failed: {}", why),
                    reasons: vec![why],
                    budget: false,
                });
            }
        };
        let mut reasons: Vec<String> = Vec::new();
        let lossless = has_lossless_fi(&inst);
        let reuse_flag = reuse_present(&inst);
        let cands = self.candidates(&inst);
        // One decode+parse memo for the whole sweep (`DecodeMemo`).
        let mut memo = DecodeMemo::new();
        // Plans run in passes, each only when every earlier pass accepted nothing, so
        // no text an earlier pass accepts can change bytes or variant:
        //   1. greedy binding, strict gate;
        //   2. elided operands left at their sentinel;
        //   3. shadowed variants (`build_shadow_bits`);
        //   4. skip one same-kind slot;
        //   5. cross-group order repair (repair::XGROUP);
        //   6. shared-window joint solve (repair::JWINDOW), which also pins identity
        //      bits during presence solving;
        //   7. routing snap of the converged word (repair::route_snap, the target F2FP_0A3E).
        // Passes 5-7 live inside `repair_once`, where an earlier arm would preempt a
        // later plan that produces a different accepted word.
        let mut plans: Vec<(usize, &str, bool, bool, Option<usize>, bool, bool, bool)> =
            Vec::with_capacity(cands.len() * 3);
        for (elide, shadow) in [(false, false), (true, false), (true, true)] {
            for (ci, vk) in cands.iter().enumerate() {
                plans.push((ci, *vk, elide, shadow, None, false, false, false));
            }
        }
        // Disarm on every exit path: the flags are thread-local and the thread is reused.
        struct XGroupGuard;
        impl Drop for XGroupGuard {
            fn drop(&mut self) {
                crate::assembler::repair::set_xgroup_repair(false);
                crate::assembler::repair::set_jwindow_repair(false);
                crate::assembler::repair::set_route_snap(false);
            }
        }
        let _xgroup_guard = XGroupGuard;
        // `encode_op_mods` answers for this call only (see `OpModsMemo`).
        let _opmods_memo = encode::OpModsMemo::arm();
        crate::assembler::repair::set_xgroup_repair(false);
        crate::assembler::repair::set_jwindow_repair(false);
        crate::assembler::repair::set_route_snap(false);
        let mut armed_xgroup = false;
        let mut armed_jwindow = false;
        let mut armed_rsnap = false;
        // Latched at the first pass-6 plan: was an elided fallback already parked?
        let mut fallback_predates_pass6: Option<bool> = None;
        // Pass 4 plans are appended only after passes 1-3 failed: building them up
        // front grew this ~3.7x on the 284M-row success path.
        const MAX_SKIP_SLOT: usize = 8;
        let mut phase4_added = false;
        let mut phase5_added = false;
        let mut phase6_added = false;
        let mut phase7_added = false;
        // The first elided acceptance is parked, not returned: a later strict one
        // always wins. Kept with its lossless routed decode, the full spelling
        // `through_full_spelling` rebuilds.
        let mut elided_fallback: Option<(usize, Assembled, String)> = None;
        // Declared canonical-twin yield: a strict acceptance whose routed variant has
        // `assembly_yield_to` is parked, because the schema says the named twin's
        // encoding is the compiler's (the target BAR, where a numeric rule is wrong for
        // 246/247 words). Contained: with a word parked only a strict acceptance
        // routing to a named twin may return, others are skipped; plans never grow past
        // the first passes while parked; the twin's own list is not consulted; no
        // declaration means no change.
        let mut yield_parked: Option<(usize, Assembled, Vec<String>)> = None;
        let mut pi = 0usize;
        loop {
            // Append the next phase only once every listed plan has run, never while a
            // phase's last plan is pending; otherwise state that plan produces (a parked
            // word) would arrive after the append and behaviour would depend on candidate
            // position.
            if pi == plans.len() {
                if yield_parked.is_some() {
                    // A parked strict acceptance and every plan swept: stop.
                    break;
                }
                if !phase4_added {
                    phase4_added = true;
                    for k in 0..MAX_SKIP_SLOT {
                        for (ci4, vk4) in cands.iter().enumerate() {
                            plans.push((ci4, *vk4, true, true, Some(k), false, false, false));
                        }
                    }
                } else if !phase5_added {
                    // Every earlier pass has now been tried and refused.
                    phase5_added = true;
                    let replay: Vec<_> = plans
                        .iter()
                        .map(|&(c, k, e, s, sk, _, _, _)| (c, k, e, s, sk, true, false, false))
                        .collect();
                    plans.extend(replay);
                } else if !phase6_added && elided_fallback.is_none() {
                    // PASS 6 replays pass 5 with the joint solve armed too. Only when passes 1-5
                    // produced nothing, not even a parked elided word, which a pass-6 strict result
                    // would outrank.
                    phase6_added = true;
                    let replay: Vec<_> = plans
                        .iter()
                        .filter(|p| p.5 && !p.6)
                        .map(|&(c, k, e, s, sk, _, _, _)| (c, k, e, s, sk, true, true, false))
                        .collect();
                    plans.extend(replay);
                } else if !phase7_added && elided_fallback.is_none() {
                    // PASS 7 replays pass 6 with the routing snap armed; same containment.
                    phase7_added = true;
                    let replay: Vec<_> = plans
                        .iter()
                        .filter(|p| p.6)
                        .map(|&(c, k, e, s, sk, _, _, _)| (c, k, e, s, sk, true, true, true))
                        .collect();
                    plans.extend(replay);
                } else {
                    break;
                }
                if pi == plans.len() {
                    break; // the phase appended nothing (no candidates)
                }
                continue;
            }
            // The row deadline, once per plan.
            if budget::expired() {
                return Err(AssembleError::budget(text));
            }
            let (ci, vk, allow_elide, use_shadow, skip_slot, xgroup, jwindow, rsnap) = plans[pi];
            let vk = &vk;
            pi += 1;
            // The latch: a fallback inherited from passes 1-5 disables every pass-6 plan.
            // One parked by pass 6 itself must not, or a pass-6 elided sibling would
            // suppress a later pass-6 strict result.
            if jwindow
                && *fallback_predates_pass6.get_or_insert(elided_fallback.is_some())
            {
                continue;
            }
            // Store TLS only on change: the success path runs one plan.
            if xgroup != armed_xgroup {
                crate::assembler::repair::set_xgroup_repair(xgroup);
                armed_xgroup = xgroup;
            }
            if jwindow != armed_jwindow {
                crate::assembler::repair::set_jwindow_repair(jwindow);
                armed_jwindow = jwindow;
            }
            if rsnap != armed_rsnap {
                crate::assembler::repair::set_route_snap(rsnap);
                armed_rsnap = rsnap;
            }
            if exclude.iter().any(|e| e == *vk) {
                continue;
            }
            let Some(v) = self.variants.get(*vk) else {
                continue;
            };
            let tag = reasons.len();
            let ic = self.try_variant(
                vk,
                &inst,
                &mut reasons,
                allow_elide,
                use_shadow,
                skip_slot,
                &mut memo,
            );
            for r in reasons[tag..].iter_mut() {
                *r = format!("{}: {}", vk, r);
            }
            // SASS_ASM_TRACE=1: a candidate returning None with no reasons is otherwise
            // indistinguishable from an untried one.
            if stats::trace_on() {
                eprintln!(
                    "[trace] {:<44} elide={:<5} shadow={:<5} skip={:<2} -> {:<4} (+{} reasons) ic={}",
                    vk,
                    allow_elide,
                    use_shadow,
                    skip_slot
                        .map(|k| k.to_string())
                        .unwrap_or_else(|| "-".to_string()),
                    if ic.is_some() { "SOME" } else { "NONE" },
                    reasons.len() - tag,
                    ic.as_ref()
                        .map(|(w, _, _)| format!("{:032x}", w))
                        .unwrap_or_else(|| "-".into()),
                );
            }
            let (ic, unbound, fill_decided) = match ic {
                Some(x) => x,
                None => continue,
            };
            let filled = ic;
            // Land route_when don't-cares on an allowed value before routing.
            let ic = snap_route_when(v, ic);
            // `emit_bits`: build-side constants, after the snap and before the control word
            // and router, so the gate judges the returned bytes. Bits >= 105 are refused and
            // a missing field is a schema bug, not a zero.
            let ic = match apply_emit_bits(v, ic) {
                Ok(x) => x,
                Err(e) => {
                    reasons.push(format!("{}: {}", vk, e));
                    if stats::on() {
                        stats::GATE_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    continue;
                }
            };
            // Bytes `fill::final_pass` decided must survive the snap and `emit_bits`.
            let undone = (ic ^ filled) & fill_decided;
            if undone != 0 {
                reasons.push(format!(
                    "{}: route_when snap / emit_bits rewrote bits absent_fill/asm_code decided ({:#x})",
                    vk, undone
                ));
                if stats::on() {
                    stats::GATE_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                continue;
            }
            // Write the control word before the gate so the gate judges the bytes we
            // return; `roundtrip` trusts the returned `vk`. `ctrl_identity_mask` keeps the
            // candidate routing to itself.
            let keep = ctrl_identity_mask(v);
            // A requested control value that disagrees with an identity bit cannot go
            // through this variant (sm_80 `IADD3 R, R, c[..], R` dropped a wait on SB4 via
            // bit 120). Refuse the candidate; a sibling may build it.
            let clash = control_identity_clash(control, reuse, keep, ic);
            if clash != 0 {
                reasons.push(format!(
                    "{}: the requested control word disagrees with this variant's own opcode \
                     bits in [105,128) ({:#x}); it cannot be encoded through this variant",
                    vk, clash
                ));
                if stats::on() {
                    stats::GATE_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                continue;
            }
            let ctl = control.unwrap_or_default();
            let ctrl_span: u128 = 0x1FFFFu128 << 105;
            let mut ic = (ic & !(ctrl_span & !keep)) | (control_word(&ctl) & !keep);
            // Control packing can overwrite the reuse gate; reapply this variant's gate.
            if reuse_flag {
                if let Some(gb) = v.get("reuse_gate_bit").and_then(|x| x.as_u64()) {
                    if gb < 128 {
                        // The yield hint (bit 109) is the gate on all promoted variants but one. A gate
                        // inside a requested scheduling field (sm_75 ISBEWR on bit 110) would rewrite
                        // it: refuse.
                        let gate = 1u128 << gb;
                        let sched = (0x1FFFFu128 << 105) & !(1u128 << 109);
                        if let Some(c) = control {
                            if gate & sched != 0 && control_word(&c) & gate == 0 {
                                reasons.push(format!(
                                    "{}: the text's .reuse needs bit {} (this variant's reuse gate) \
                                     set; the requested control word clears it",
                                    vk, gb
                                ));
                                if stats::on() {
                                    stats::GATE_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                }
                                continue;
                            }
                        }
                        ic |= gate;
                    }
                }
            }
            if let Some(r) = reuse {
                let rmask = (0xFu128 << 122) & !keep;
                ic = (ic & !rmask) | ((((r & 0xF) as u128) << 122) & rmask);
            }
            let ic = ic & MASK128;
            // Canonical-decode gate: route the bytes, then check they decode back to the request.
            let rk = self.route.find(ic);
            let rv = rk.and_then(|rk| self.variants.get(rk));
            let (rk, rv) = match (rk, rv) {
                (Some(rk), Some(rv)) => (rk, rv),
                _ => {
                    let shown = match rk {
                        Some(r) => format!("'{}'", r),
                        None => "None".to_string(),
                    };
                    if repair::dbg_on() {
                        eprintln!("      [route-gate] {} REFUSED ic={:032x}", vk, ic);
                    }
                    reasons.push(format!("{}: router returned unknown variant {}", vk, shown));
                    if stats::on() {
                        stats::GATE_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    continue;
                }
            };
            // A `no_assemble` routed owner cannot vouch for a build either: a sibling can
            // build a wrong word that routes to it and echoes the text (the builder ==
            // owner case is excluded at candidacy).
            if rv.get("no_assemble").and_then(|x| x.as_bool()) == Some(true) {
                reasons.push(format!("{}->{}: routed to no_assemble variant", vk, rk));
                if stats::on() {
                    stats::GATE_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                continue;
            }
            let gate = memo.decode(rv, ic, lossless, self.order);
            let dinst = match &gate.parsed {
                Some((d, _)) => d,
                None => {
                    reasons.push(format!(
                        "{}->{}: routed decode failed: {}",
                        vk, rk, gate.dec
                    ));
                    if stats::on() {
                        stats::GATE_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    continue;
                }
            };
            // Ambiguous head tokens from both builder and owner (merged and sorted for the
            // binary search only when they differ).
            let own = &self.rctx(vk).expect("a candidate is a variant").ambiguous_head;
            let merged: Vec<String>;
            let ambig: &[String] = match self.rctx(rk) {
                Some(r) if rk != *vk && !r.ambiguous_head.is_empty() => {
                    let mut m = own.clone();
                    m.extend(r.ambiguous_head.iter().cloned());
                    m.sort();
                    m.dedup();
                    merged = m;
                    &merged
                }
                _ => own,
            };
            // Strict = the routed decode is the request token for token. Strict returns at
            // once; elided is only parked, because an exact encoding must beat a guess
            // about what was left out. sm_100a `F2FP.SATFINITE.E2M3.F16.UNPACK_B_MERGE_C
            // R7, R2, RZ` once elided into a word nvdisasm reads as `R7, RZ, URZ`, while
            // pass 4 had the right encoding two plans later.
            let strict = inst_eq_at_ic(dinst, &inst, true, v, ic, ambig);
            if !strict
                && !(allow_elide
                    && elision_ok(v, rk == *vk, &unbound, ic, dinst, &inst, ambig))
                && !(allow_elide
                    && rk == *vk
                    && sub_elided(v, &unbound, ic, dinst, &inst, true, ambig))
            {
                reasons.push(format!(
                    "{}: routed to {}, canonical '{}' != input",
                    vk, rk, gate.dec
                ));
                if stats::on() {
                    stats::GATE_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                continue;
            }
            // Same as decode_with_variant unless the lossless-FI guard was active.
            let sass = if lossless {
                decode_with_variant(rv, ic, self.order)
            } else {
                gate.dec.clone()
            };
            let accepted = Assembled {
                ic,
                vk: rk.to_string(),
                builder_vk: vk.to_string(),
                sass,
                cand: vk.to_string(),
            };
            if !strict {
                if strict_only {
                    reasons.push(format!(
                        "{}: routed to {}, canonical '{}' is the request only with operands left out",
                        vk, rk, gate.dec
                    ));
                    continue;
                }
                // Among elided acceptances the first in plan order wins.
                if elided_fallback.is_none() {
                    let full = verify_decode(rv, ic, true, self.order);
                    elided_fallback = Some((ci, accepted, full));
                }
                continue;
            }
            // Resolve an existing parked word first (only its named twins supersede it, no
            // chaining); then this acceptance may park.
            if let Some((_, _, list)) = &yield_parked {
                if !list.iter().any(|t| t == &accepted.vk) {
                    // Unreachable without the declaration: skip, so only the declared set moves.
                    if stats::on() {
                        stats::YIELD_SKIPPED_STRICT
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    continue;
                }
                if stats::on() {
                    stats::YIELD_SUPERSEDED
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            } else if let Some(list) = self
                .variants
                .get(&accepted.vk)
                .and_then(|rv| rv.get("assembly_yield_to"))
                .and_then(|x| x.as_array())
            {
                let list: Vec<String> = list
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect();
                if !list.is_empty() {
                    if stats::on() {
                        stats::YIELD_PARKED
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    yield_parked = Some((ci, accepted, list));
                    continue;
                }
            }
            if stats::on() {
                stats::POS_HIST[ci.min(128)]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ci > 8 {
                    stats::bump_vk(vk, 1);
                }
            }
            return Ok(accepted);
        }
        // A parked word whose twins never accepted returns unchanged; strict beats elided.
        if let Some((ci, accepted, _)) = yield_parked {
            if stats::on() {
                stats::YIELD_RETURNED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                stats::POS_HIST[ci.min(128)]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ci > 8 {
                    stats::bump_vk(&accepted.cand, 1);
                }
            }
            return Ok(accepted);
        }
        if let Some((ci, accepted, gate_text)) = elided_fallback {
            if stats::on() {
                stats::POS_HIST[ci.min(128)]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ci > 8 {
                    stats::bump_vk(&accepted.cand, 1);
                }
            }
            return self.through_full_spelling(text, accepted, &gate_text, control, reuse);
        }
        if stats::on() {
            stats::POS_HIST[129].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Err(AssembleError {
            msg: format!(
                "could not assemble '{}' ({} candidate variants tried)",
                text,
                cands.len()
            ),
            reasons: reasons.into_iter().take(40).collect(),
            budget: false,
        })
    }
}

/// Apply `emit_bits`: each entry needs `start`, `len > 0`, `value`, below bit 105,
/// value fitting the window. The caller's gate catches an ownership change.
fn apply_emit_bits(v: &Value, ic: u128) -> Result<u128, String> {
    let Some(ebs) = v.get("emit_bits").and_then(|x| x.as_array()) else {
        return Ok(ic);
    };
    let mut out = ic;
    for eb in ebs {
        let st = eb.get("start").and_then(|x| x.as_u64());
        let ln = eb.get("len").and_then(|x| x.as_u64());
        let val = eb.get("value").and_then(|x| x.as_u64());
        let (Some(st), Some(ln), Some(val)) = (st, ln, val) else {
            return Err(format!(
                "emit_bits entry malformed (start/len/value all required): {}",
                eb
            ));
        };
        if ln == 0 || st + ln > 105 {
            return Err(format!(
                "emit_bits window [{},{}] out of range (need len>0, start+len<=105)",
                st, ln
            ));
        }
        if ln < 64 && val >= (1u64 << ln) {
            return Err(format!(
                "emit_bits value {} does not fit in {} bit(s)",
                val, ln
            ));
        }
        out = wwrite(out, &[(st as u32, ln as u32)], val as u128);
    }
    Ok(out)
}

/// Write one `{start, len, value}` window into `ic`.
fn seed_win(ic: u128, p: &Value) -> u128 {
    let st = p.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let val = p.get("value").and_then(|x| x.as_u64()).unwrap_or(0);
    wwrite(ic, &[(st, ln)], val as u128)
}

fn reuse_present(inst: &LInst) -> bool {
    inst.ops.iter().any(|op| {
        atoms(op)
            .iter()
            .any(|a| eq::node_mods(a).iter().any(|m| m == "reuse"))
    })
}

/// Public dump hook for the RT driver (returns None when stats are off).
pub fn asm_stats_dump() -> Option<String> {
    stats::on().then(stats::dump)
}

