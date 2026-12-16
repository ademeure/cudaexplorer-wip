//! CFG scoreboard allocator over hardware barriers SB0..SB5.

use crate::stall_solve::Infeasibility;
use sass_cfg::token_index::{
    depbar_drains_mask, syncs_init_token_waiter, token_index_allowed, token_index_pin,
    token_inline_exempt_with_waits,
};
use sass_cfg::{Cfg, EdgeKind};
use sass_ir::{
    Access, AccessFlags, AccessKind, Arch, CellId, CoverPipe, CtrlWord, FlowKind, InstFlags,
    LatencyClass, ReadCoverQueue, TypedInst, MAX_DENSE_CELLS,
};
use sass_policy::PinSpec;
use sass_schema_bin::compiler::CompiledSchema;
use sass_verify::{is_fence_s_waiter, is_s3_fixed_root, is_token_waiter, S2_DESTLESS_ROOTS};
use std::collections::{HashMap, VecDeque};

const BITSET_WORDS: usize = (MAX_DENSE_CELLS + 63) / 64;
const ELIDE_SCAN_LIMIT: usize = 32;
const RTRAIN_NEAR_GAP: usize = 8;
const LTRAIN_MIN_CYCLES: u32 = 300;
const LTRAIN2_GAP_ROWS: usize = 8;
const LTRAIN2_MIN_CYCLES: u32 = 40;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct CellBitSet([u64; BITSET_WORDS]);

impl CellBitSet {
    #[inline]
    fn insert(&mut self, cell: CellId) {
        let di = cell.dense_id();
        if di < MAX_DENSE_CELLS {
            self.0[di >> 6] |= 1u64 << (di & 63);
        }
    }

    #[inline]
    fn contains(&self, cell: CellId) -> bool {
        let di = cell.dense_id();
        di < MAX_DENSE_CELLS && ((self.0[di >> 6] >> (di & 63)) & 1) != 0
    }

    #[inline]
    fn union_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for i in 0..BITSET_WORDS {
            let merged = self.0[i] | other.0[i];
            if merged != self.0[i] {
                self.0[i] = merged;
                changed = true;
            }
        }
        changed
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    #[inline]
    fn clear(&mut self) {
        self.0 = [0u64; BITSET_WORDS];
    }

    fn push_dense_ids(&self, out: &mut Vec<usize>) {
        out.clear();
        for (wi, &word) in self.0.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                out.push((wi << 6) | tz);
                w &= w - 1;
            }
        }
    }
}

/// An FP64 row on an arch where its result has a fixed latency.
#[inline]
fn fixed_fp64(arch: Arch, mnemonic: &str) -> bool {
    matches!(mnemonic, "DADD" | "DMUL" | "DFMA" | "DSETP" | "DSET" | "DMNMX")
        && matches!(arch, Arch::Sm90a | Arch::Sm100a)
}

/// A row the allocator plans no barrier for, because a barrier does not time its result.
#[inline]
fn sb_value_noop(arch: Arch, mnemonic: &str) -> bool {
    fixed_fp64(arch, mnemonic)
        || (mnemonic == "IMMA" && arch == Arch::Sm120a)
        || (mnemonic == "HMMA" && arch == Arch::Sm80)
}

#[inline]
fn is_slow_write_root(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "LDG"
            | "LD"
            | "LDL"
            | "LDGSTS"
            | "LDGMC"
            | "ATOM"
            | "ATOMG"
            | "ATOMS"
            | "ATOMCAS"
            | "RED"
            | "REDG"
            | "TEX"
            | "TLD"
            | "TLD4"
            | "TMML"
            | "TXD"
            | "TXQ"
            | "SYNCS"
            | "USYNCS"
            | "LDGDEPBAR"
    )
}

#[inline]
fn is_store_or_s5_read_root(inst: &TypedInst) -> bool {
    inst.flags.contains(InstFlags::S5_READB_REQUIRED)
        || matches!(
            inst.mnemonic.as_str(),
            "STG"
                | "STS"
                | "STL"
                | "ST"
                | "STSM"
                | "STTM"
                | "RED"
                | "REDG"
                | "LDGSTS"
                | "USTGR"
                | "UREDGR"
                | "SUST"
                | "SURED"
                | "SUATOM"
                | "REDAS"
                | "UMEMSETS"
                | "ATOM"
                | "ATOMG"
                | "ATOMS"
                | "ATOMCAS"
                | "BMOV"
                | "BAR"
                | "UTCATOMSWS"
        )
}

#[inline]
fn is_war_coverable_by_wb(inst: &TypedInst) -> bool {
    if inst.flags.contains(InstFlags::S5_READB_REQUIRED)
        || inst.flags.contains(InstFlags::S6_TOKEN_PRODUCER)
        || inst.flags.contains(InstFlags::IS_STS)
    {
        return false;
    }
    !matches!(
        inst.mnemonic.as_str(),
        "STG"
            | "STS"
            | "STL"
            | "ST"
            | "STSM"
            | "STTM"
            | "RED"
            | "REDG"
            | "LDGSTS"
            | "USTGR"
            | "UREDGR"
            | "SUST"
            | "SURED"
            | "SUATOM"
            | "REDAS"
            | "UMEMSETS"
    )
}

#[inline]
fn is_sb_elide_barrier_break(inst: &TypedInst) -> bool {
    inst.flags.contains(InstFlags::FLOW_BREAK)
        || inst.flags.contains(InstFlags::IS_DEPBAR)
        || matches!(
            inst.flow,
            FlowKind::Branch { .. }
                | FlowKind::IndirectBranch
                | FlowKind::Call
                | FlowKind::Ret
                | FlowKind::Exit
                | FlowKind::SetSync
                | FlowKind::Sync
                | FlowKind::CollectiveStart
                | FlowKind::CollectiveEnd
                | FlowKind::Barrier
                | FlowKind::Trap
        )
        || matches!(inst.mnemonic.as_str(), "BAR" | "BSYNC" | "MEMBAR")
}

#[inline]
fn is_ldg_token_waiter(inst: &TypedInst) -> bool {
    !inst.guard.is_never()
        && (inst.mnemonic == "BAR"
            || matches!(inst.flow, FlowKind::Exit)
            || (is_token_waiter(&inst.mnemonic)
                && !matches!(inst.mnemonic.as_str(), "ARRIVES" | "UGETNEXTWORKID")))
}

#[inline]
fn is_fence_s_consumer(inst: &TypedInst) -> bool {
    !inst.guard.is_never() && (inst.mnemonic == "BAR" || is_fence_s_waiter(&inst.mnemonic))
}

#[inline]
fn is_fence_t_consumer(inst: &TypedInst) -> bool {
    !inst.guard.is_never()
        && (inst.mnemonic == "BAR"
            || (is_token_waiter(&inst.mnemonic)
                && !matches!(inst.mnemonic.as_str(), "ARRIVES" | "UGETNEXTWORKID")))
}

#[derive(Clone, Default)]
struct WaitSites {
    real: Vec<usize>,
    drains: Vec<usize>,
}

impl WaitSites {
    fn all_sorted(&self) -> Vec<usize> {
        if self.drains.is_empty() {
            return self.real.clone();
        }
        if self.real.is_empty() {
            return self.drains.clone();
        }
        let mut merged = Vec::with_capacity(self.real.len() + self.drains.len());
        merged.extend_from_slice(&self.real);
        merged.extend_from_slice(&self.drains);
        merged.sort_unstable();
        merged.dedup();
        merged
    }

    fn is_empty(&self) -> bool {
        self.real.is_empty() && self.drains.is_empty()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SiteMode {
    Touch,
    Write,
    TargetsOnly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EvKind {
    W,
    R,
}

#[derive(Clone)]
struct LiveSlot {
    ev_id: usize,
    set_pos: usize,
    release: Option<usize>,
    kind: EvKind,
    is_slow: bool,
}

#[inline]
fn event_latency(kind: EvKind, inst: &TypedInst) -> u32 {
    match kind {
        EvKind::W => {
            if is_slow_write_root(&inst.mnemonic) {
                600
            } else {
                40
            }
        }
        EvKind::R => {
            if is_store_or_s5_read_root(inst) {
                30
            } else {
                10
            }
        }
    }
}

/// Adds a SYNCS token's init address to a set kept sorted, so that two flow states holding the same addresses
/// compare equal whatever order their paths brought them in, and a walk can see that it has settled.
fn insert_tok_addr(addrs: &mut Vec<Option<(Option<u8>, i32)>>, addr: Option<(Option<u8>, i32)>) {
    if let Err(at) = addrs.binary_search(&addr) {
        addrs.insert(at, addr);
    }
}

/// The refusal for a dataflow walk that hit its pass cap still changing: its sets may be missing what a later
/// pass would add, so nothing built on them is proven.
fn flow_not_settled(walk: &str) -> Infeasibility {
    Infeasibility {
        prod_pc: None,
        cons_pc: 0,
        required: 0,
        observed: 0,
        reason: format!("FlowNotSettled: {walk}"),
    }
}

fn wait_emission_rounds() -> usize {
    #[cfg(test)]
    if let Some(limit) = WAIT_EMISSION_ROUNDS.with(|r| r.get()) {
        return limit;
    }
    16
}

#[cfg(test)]
thread_local! {
    static WAIT_EMISSION_ROUNDS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[derive(Clone, Default, PartialEq, Eq)]
struct SbFlowState {
    reached: bool,
    sb_live: [bool; 6],
    uniform_write_sbs: u8,
    unpaired_ldg_sbs: u8,
    ldg_counted_mask: u8,
    try_alloc_sbs: u8,
    fence_s_sbs: u8,
    fence_t_sbs: u8,
    syncs_tok_addrs: [Vec<Option<(Option<u8>, i32)>>; 6],
    write_cells: [CellBitSet; 6],
    read_cells: [CellBitSet; 6],
}

impl SbFlowState {
    fn union_from(&mut self, other: &Self) {
        if !other.reached {
            return;
        }
        if !self.reached {
            self.reached = true;
            self.ldg_counted_mask = other.ldg_counted_mask;
        } else {
            // Only a path that carries an unpaired token on an index votes on its count: a token-free path has
            // nothing pending there, and the verifier keeps a token's counted flag when it is missing on one side.
            self.ldg_counted_mask = (self.ldg_counted_mask | !self.unpaired_ldg_sbs)
                & (other.ldg_counted_mask | !other.unpaired_ldg_sbs)
                & (self.unpaired_ldg_sbs | other.unpaired_ldg_sbs);
        }
        self.uniform_write_sbs |= other.uniform_write_sbs;
        self.unpaired_ldg_sbs |= other.unpaired_ldg_sbs;
        self.try_alloc_sbs |= other.try_alloc_sbs;
        self.fence_s_sbs |= other.fence_s_sbs;
        self.fence_t_sbs |= other.fence_t_sbs;
        for sb in 0..6 {
            self.sb_live[sb] |= other.sb_live[sb];
            for &addr in &other.syncs_tok_addrs[sb] {
                insert_tok_addr(&mut self.syncs_tok_addrs[sb], addr);
            }
            self.write_cells[sb].union_from(&other.write_cells[sb]);
            self.read_cells[sb].union_from(&other.read_cells[sb]);
        }
    }

    fn drain(&mut self, sb: usize) {
        self.sb_live[sb] = false;
        let bit = !(1u8 << sb);
        self.uniform_write_sbs &= bit;
        self.unpaired_ldg_sbs &= bit;
        self.ldg_counted_mask &= bit;
        self.try_alloc_sbs &= bit;
        self.fence_s_sbs &= bit;
        self.fence_t_sbs &= bit;
        self.syncs_tok_addrs[sb].clear();
        self.write_cells[sb].clear();
        self.read_cells[sb].clear();
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
struct SingleSbState {
    reached: bool,
    sb_live: bool,
    uniform_write: bool,
    unpaired_ldg: bool,
    ldg_counted: bool,
    try_alloc: bool,
    fence_s: bool,
    fence_t: bool,
    syncs_tok_addrs: Vec<Option<(Option<u8>, i32)>>,
    write_cells: CellBitSet,
    read_cells: CellBitSet,
}

impl SingleSbState {
    fn union_from(&mut self, other: &Self) {
        if !other.reached {
            return;
        }
        if !self.reached {
            self.reached = true;
            self.ldg_counted = other.ldg_counted;
        } else {
            // As `SbFlowState::union_from`: only a path carrying an unpaired token votes on its count.
            self.ldg_counted = (self.ldg_counted || !self.unpaired_ldg)
                && (other.ldg_counted || !other.unpaired_ldg)
                && (self.unpaired_ldg || other.unpaired_ldg);
        }
        self.sb_live |= other.sb_live;
        self.uniform_write |= other.uniform_write;
        self.unpaired_ldg |= other.unpaired_ldg;
        self.try_alloc |= other.try_alloc;
        self.fence_s |= other.fence_s;
        self.fence_t |= other.fence_t;
        for &addr in &other.syncs_tok_addrs {
            insert_tok_addr(&mut self.syncs_tok_addrs, addr);
        }
        self.write_cells.union_from(&other.write_cells);
        self.read_cells.union_from(&other.read_cells);
    }

    fn drain(&mut self) {
        self.sb_live = false;
        self.uniform_write = false;
        self.unpaired_ldg = false;
        self.ldg_counted = false;
        self.try_alloc = false;
        self.fence_s = false;
        self.fence_t = false;
        self.syncs_tok_addrs.clear();
        self.write_cells.clear();
        self.read_cells.clear();
    }
}

#[inline]
fn first_in_range(sorted: &[usize], lo: usize, hi: usize) -> Option<usize> {
    let idx = sorted.partition_point(|&p| p < lo);
    sorted.get(idx).copied().filter(|&p| p < hi)
}

#[inline]
fn covers(cfg: &Cfg, origin: usize, csites: &[usize], target: usize) -> bool {
    if csites.is_empty() {
        return false;
    }
    if target == origin {
        return csites.binary_search(&target).is_ok();
    }
    let bo = cfg.block_of_pc[origin];
    let bt = cfg.block_of_pc[target];
    if bt == bo {
        csites.iter().any(|&w| {
            cfg.block_of_pc[w] == bo
                && ((target > origin && origin < w && w <= target)
                    || (target < origin && (w > origin || w <= target)))
        })
    } else {
        csites
            .iter()
            .any(|&w| (cfg.block_of_pc[w] == bo && w > origin) || (cfg.block_of_pc[w] == bt && w <= target))
    }
}

#[allow(clippy::too_many_arguments)]
fn find_sites(
    cfg: &Cfg,
    start_pc: usize,
    cell_ids: &[usize],
    mode: SiteMode,
    touch_pos: &[Vec<usize>],
    write_pos: &[Vec<usize>],
    extra_targets: &[usize],
    drain_pos: &[usize],
    stop_depbar_pcs: &[usize],
    group_out: Option<&mut Vec<usize>>,
) -> WaitSites {
    let n = cfg.block_of_pc.len();
    let nb = cfg.blocks.len();
    if start_pc >= n || nb == 0 {
        return WaitSites::default();
    }

    let mut real = Vec::new();
    let mut drains = Vec::new();
    let mut groups = Vec::new();
    let mut seen = vec![false; nb];
    let mut work = VecDeque::new();
    let mut budget: isize = 64 * (n as isize + 64);

    let first_hit = |lo: usize, hi: usize| -> (Option<usize>, bool, bool) {
        let mut best: Option<usize> = None;
        let table = match mode {
            SiteMode::Touch => Some(touch_pos),
            SiteMode::Write => Some(write_pos),
            SiteMode::TargetsOnly => None,
        };
        if let Some(tbl) = table {
            for &di in cell_ids {
                if let Some(lst) = tbl.get(di) {
                    if let Some(p) = first_in_range(lst, lo, hi) {
                        best = Some(best.map_or(p, |b| b.min(p)));
                    }
                }
            }
        }
        if !extra_targets.is_empty() {
            if let Some(p) = first_in_range(extra_targets, lo, hi) {
                best = Some(best.map_or(p, |b| b.min(p)));
            }
        }
        if !stop_depbar_pcs.is_empty() {
            if let Some(gp) = first_in_range(stop_depbar_pcs, lo, hi) {
                if best.is_none_or(|b| gp <= b) {
                    let dr = first_in_range(drain_pos, lo, hi);
                    if dr.is_some_and(|d| d < gp) {
                        return (dr, true, false);
                    }
                    return (Some(gp), false, true);
                }
            }
        }
        if let Some(dr) = first_in_range(drain_pos, lo, hi) {
            if best.is_none_or(|b| dr <= b) {
                return (Some(dr), true, false);
            }
        }
        (best, false, false)
    };

    let b0 = match cfg.block_of_pc.get(start_pc) {
        Some(&b) if (b as usize) < nb => b as usize,
        _ => return WaitSites::default(),
    };
    let end0 = (cfg.blocks[b0].end_pc as usize).min(cfg.block_of_pc.len());
    budget -= 1;
    let (p0, is_dr0, is_grp0) = first_hit(start_pc + 1, end0);
    if let Some(p) = p0 {
        if is_dr0 {
            drains.push(p);
        } else if is_grp0 {
            groups.push(p);
        } else {
            real.push(p);
        }
    } else {
        for &(succ, _) in &cfg.blocks[b0].succs {
            let su = succ as usize;
            if su < nb && !seen[su] {
                seen[su] = true;
                work.push_back(su);
            }
        }
    }

    while let Some(bi) = work.pop_front() {
        budget -= 1;
        if budget < 0 {
            break;
        }
        let blk = &cfg.blocks[bi];
        let (p, is_dr, is_grp) = first_hit(blk.start_pc as usize, blk.end_pc as usize);
        if let Some(pos) = p {
            if is_dr {
                drains.push(pos);
            } else if is_grp {
                groups.push(pos);
            } else {
                real.push(pos);
            }
        } else {
            for &(succ, _) in &blk.succs {
                let su = succ as usize;
                if su < nb && !seen[su] {
                    seen[su] = true;
                    work.push_back(su);
                }
            }
        }
    }

    real.sort_unstable();
    real.dedup();
    drains.sort_unstable();
    drains.dedup();
    if let Some(gout) = group_out {
        groups.sort_unstable();
        groups.dedup();
        *gout = groups;
    }
    WaitSites { real, drains }
}

fn compute_loop_bounds(cfg: &Cfg) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let nb = cfg.blocks.len();
    let mut loop_start: Vec<Option<usize>> = vec![None; nb];
    let mut loop_end: Vec<Option<usize>> = vec![None; nb];
    let mut best_body_len = vec![usize::MAX; nb];

    for &(tail, head) in &cfg.back_edges {
        let tu = tail as usize;
        let hu = head as usize;
        if tu >= nb || hu >= nb {
            continue;
        }
        let mut in_body = vec![false; nb];
        let mut body = Vec::new();
        in_body[hu] = true;
        body.push(hu);
        let mut work = VecDeque::new();
        if !in_body[tu] {
            in_body[tu] = true;
            body.push(tu);
            work.push_back(tu);
        }
        while let Some(b) = work.pop_front() {
            for &(pred, _) in &cfg.blocks[b].preds {
                let pu = pred as usize;
                if pu < nb && !in_body[pu] {
                    in_body[pu] = true;
                    body.push(pu);
                    work.push_back(pu);
                }
            }
        }
        let blen = body.len();
        let min_s = body
            .iter()
            .map(|&b| cfg.blocks[b].start_pc as usize)
            .min()
            .unwrap_or(0);
        let max_e = body
            .iter()
            .filter(|&&b| cfg.blocks[b].end_pc > cfg.blocks[b].start_pc)
            .map(|&b| cfg.blocks[b].end_pc as usize - 1)
            .max();
        for &b in &body {
            if let Some(me) = max_e {
                loop_end[b] = Some(loop_end[b].map_or(me, |cur| cur.max(me)));
            }
            if blen < best_body_len[b] {
                best_body_len[b] = blen;
                loop_start[b] = Some(min_s);
            }
        }
    }
    (loop_start, loop_end)
}

/// `reuse_kept`: Stage 2 keeps this row's reuse mask (it is pinned, or reuse synthesis is on).
#[inline]
#[allow(clippy::too_many_arguments)]
fn slot_ctrl_legal_with_wait(
    schema: &CompiledSchema,
    inst: &TypedInst,
    word: u128,
    ctrl: CtrlWord,
    add_bit: u8,
    pinned_stall: bool,
    pinned_yield: bool,
    reuse_kept: bool,
) -> bool {
    let Some(ref ctl) = schema.control_legality else {
        return true;
    };
    if ctl.no_wait.contains(&inst.variant_key) {
        return false;
    }
    let is_depbar = inst.flags.contains(InstFlags::IS_DEPBAR);
    let printed = inst.declared_reuse_slots_mask();
    let declares = inst.flags.contains(InstFlags::HAS_EXPLICIT_REUSE);
    // The slot is judged by the yield and reuse the word will carry after Stage 2 (lib.rs, "Stage 2"), not by the
    // input's noise: Stage 2 clears an unpinned yield, and an unpinned reuse mask unless reuse synthesis is on. A
    // DEPBAR's reuse bits are its count and always stay.
    let eff_reuse = if reuse_kept || is_depbar { ctrl.reuse_mask } else { 0 };
    let eff_yield = (ctrl.yield_bit && pinned_yield)
        || (!is_depbar && eff_reuse != 0 && !pinned_yield);
    let cand = CtrlWord {
        wait_mask: ctrl.wait_mask | add_bit,
        yield_bit: eff_yield,
        reuse_mask: eff_reuse,
        ..ctrl
    };
    let packed = cand.pack_into_u128(word, is_depbar);
    if pinned_stall {
        return ctl
            .check(
                &inst.variant_key,
                packed,
                printed,
                declares,
                inst.rendered_ops_mask,
            )
            .is_none();
    }
    ctl.legal_stalls(
        &inst.variant_key,
        packed,
        cand.yield_bit,
        cand.reuse_mask,
        printed,
        declares,
        inst.rendered_ops_mask,
    ) != 0
}

#[inline]
fn is_try_alloc_drain_consumer(inst: &TypedInst, inst_is_unres: bool) -> bool {
    if inst.guard.is_never() {
        return false;
    }
    let is_nop = inst.flags.contains(InstFlags::IS_NOP);
    let term_or_realloc = matches!(inst.flow, FlowKind::Exit | FlowKind::Ret | FlowKind::Trap)
        || inst.flags.contains(InstFlags::IS_TRY_ALLOC)
        || inst_is_unres;
    !is_nop || term_or_realloc
}

#[inline]
fn is_ldg_flow_drain(inst: &TypedInst, inst_is_unres: bool) -> bool {
    inst_is_unres
        || (!inst.guard.is_never()
            && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
            && matches!(
                inst.flow,
                FlowKind::Call | FlowKind::Ret | FlowKind::Exit | FlowKind::Trap
            ))
}

/// A live indirect branch, resolved or not. Python's scheduler makes every one a drain (`drain_pos` in
/// `sass_sched/barriers.py`): an LDGDEPBAR token's walk stops there and the token is waited on it, whatever its
/// landings hold. So a resolved one waits every unpaired token still pending, even where each landing reaches a full
/// drain, and a counted token the BAR waiver let pass never leaves through it unwaited. An unresolved one is also a
/// flow drain (`is_ldg_flow_drain`).
#[inline]
fn is_ldg_indirect_drain(inst: &TypedInst) -> bool {
    !inst.guard.is_never()
        && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
        && matches!(inst.flow, FlowKind::IndirectBranch)
}

#[inline]
fn is_policy_always_rb(inst: &TypedInst) -> bool {
    inst.flags.contains(InstFlags::S5_READB_REQUIRED)
        || match inst.mnemonic.as_str() {
            "BMOV" => {
                let has_reg_dest = inst
                    .defs()
                    .any(|d| matches!(d.cell, CellId::Reg(_) | CellId::UReg(_)));
                let has_r_read = inst
                    .uses()
                    .any(|u| !u.port.is_guard() && matches!(u.cell, CellId::Reg(_)));
                !has_reg_dest && has_r_read
            }
            "BAR" => inst
                .uses()
                .any(|u| !u.port.is_guard() && matches!(u.cell, CellId::Reg(_))),
            "MEMBAR" => inst.full_sig.split('.').any(|m| m == "CTA"),
            "UTCATOMSWS" => !inst.full_sig.contains(".FIND_AND_SET"),
            _ => false,
        }
}

#[inline]
fn uses_gsb_or_tmem(inst: &TypedInst) -> bool {
    matches!(
        inst.mnemonic.as_str(),
        "HGMMA"
            | "QGMMA"
            | "BGMMA"
            | "IGMMA"
            | "WGMMA"
            | "UTCHMMA"
            | "UTCQMMA"
            | "UTCIMMA"
            | "UTCOMMA"
    )
}

/// Does the read barrier of the row `s_inst` hold its use `u`, so that a later writer of the cell waits on it? No
/// guard is held. An async read always is, and so is every other operand of a row that must carry a read barrier
/// (S5). A read barrier that comes from the input (`from_input`, because the pins or the keep of unexplained waits
/// hold it) also holds the row's R registers: beside async reads, those are all the verifier puts behind a read
/// barrier (sass-verify, where it queues a row's reads), so the allocator asks for every wait the verifier asks for
/// there. It used to hold every operand of a pinned row, an LDG's descriptor UR4 and UR5 among them, and under the
/// keep pin no row could take the wait that a later UMOV of UR4 then needed (NoWaitLegalSlot). It still asks
/// for some waits the verifier does not ask for.
fn read_bar_holds(s_inst: &TypedInst, u: &Access, from_input: bool) -> bool {
    !u.port.is_guard()
        && (u.flags.contains(AccessFlags::ASYNC_READ)
            || (from_input && matches!(u.cell, CellId::Reg(_)))
            || s_inst.flags.contains(InstFlags::S5_READB_REQUIRED))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn step_need_wait(
    inst: &TypedInst,
    st: &SbFlowState,
    uniform_exit: bool,
    all_paths_full_drain_after_pc: u8,
    some_path_full_drain_after_pc: u8,
    inst_is_unres: bool,
) -> u8 {
    let mut need_wait = 0u8;
    if !inst.guard.is_never() {
        for acc in &inst.accesses {
            for sb in 0..6usize {
                match acc.kind {
                    AccessKind::Use => {
                        if st.write_cells[sb].contains(acc.cell) {
                            need_wait |= 1u8 << sb;
                        }
                    }
                    AccessKind::Def => {
                        if st.write_cells[sb].contains(acc.cell)
                            || st.read_cells[sb].contains(acc.cell)
                        {
                            need_wait |= 1u8 << sb;
                        }
                    }
                }
            }
        }

        let m = inst.mnemonic.as_str();
        let unpaired_token_need = st.unpaired_ldg_sbs & !all_paths_full_drain_after_pc;
        if m == "BAR" {
            let bar_waived = st.ldg_counted_mask & some_path_full_drain_after_pc;
            need_wait |= st.fence_s_sbs | st.fence_t_sbs | (unpaired_token_need & !bar_waived);
        } else if is_fence_s_waiter(m) {
            need_wait |= st.fence_s_sbs | st.fence_t_sbs;
            if !matches!(m, "ARRIVES" | "UGETNEXTWORKID") {
                need_wait |= unpaired_token_need;
            }
        } else if is_token_waiter(m) {
            need_wait |= st.fence_t_sbs;
            if !matches!(m, "ARRIVES" | "UGETNEXTWORKID") {
                need_wait |= unpaired_token_need;
            }
        }
        if is_ldg_indirect_drain(inst) {
            need_wait |= st.unpaired_ldg_sbs;
        }
        for sb in 0..6usize {
            if st.syncs_tok_addrs[sb]
                .iter()
                .any(|&addr| syncs_init_token_waiter(addr, inst))
            {
                need_wait |= 1u8 << sb;
            }
        }
    }
    if is_try_alloc_drain_consumer(inst, inst_is_unres) {
        need_wait |= st.try_alloc_sbs;
    }
    if is_ldg_flow_drain(inst, inst_is_unres) {
        need_wait |= st.unpaired_ldg_sbs;
    }
    if uniform_exit && matches!(inst.flow, FlowKind::Exit) {
        need_wait |= st.uniform_write_sbs;
    }
    if inst_is_unres {
        for sb in 0..6 {
            if (st.sb_live[sb] && (!st.write_cells[sb].is_empty() || !st.read_cells[sb].is_empty()))
                || !st.syncs_tok_addrs[sb].is_empty()
            {
                need_wait |= 1u8 << sb;
            }
        }
        need_wait |= st.fence_s_sbs | st.fence_t_sbs;
    }
    need_wait
}

#[allow(clippy::too_many_arguments)]
fn step_single_sb_need(
    inst: &TypedInst,
    st: &SingleSbState,
    uniform_exit: bool,
    all_paths_full_drain_sb: bool,
    some_path_full_drain_sb: bool,
    inst_is_unres: bool,
) -> bool {
    if !inst.guard.is_never() {
        for acc in &inst.accesses {
            match acc.kind {
                AccessKind::Use => {
                    if st.write_cells.contains(acc.cell) {
                        return true;
                    }
                }
                AccessKind::Def => {
                    if st.write_cells.contains(acc.cell) || st.read_cells.contains(acc.cell) {
                        return true;
                    }
                }
            }
        }
        let m = inst.mnemonic.as_str();
        let unpaired_token_need = st.unpaired_ldg && !all_paths_full_drain_sb;
        if m == "BAR" && (st.fence_s || st.fence_t || (unpaired_token_need && !(st.ldg_counted && some_path_full_drain_sb))) {
            return true;
        } else if is_fence_s_waiter(m) {
            if st.fence_s || st.fence_t || (unpaired_token_need && !matches!(m, "ARRIVES" | "UGETNEXTWORKID")) {
                return true;
            }
        } else if is_token_waiter(m) {
            if st.fence_t || (unpaired_token_need && !matches!(m, "ARRIVES" | "UGETNEXTWORKID")) {
                return true;
            }
        }
        if st.unpaired_ldg && is_ldg_indirect_drain(inst) {
            return true;
        }
        if st.syncs_tok_addrs.iter().any(|&addr| syncs_init_token_waiter(addr, inst)) {
            return true;
        }
    }
    if st.try_alloc && is_try_alloc_drain_consumer(inst, inst_is_unres) {
        return true;
    }
    if st.unpaired_ldg && is_ldg_flow_drain(inst, inst_is_unres) {
        return true;
    }
    if uniform_exit && matches!(inst.flow, FlowKind::Exit) && st.uniform_write {
        return true;
    }
    if inst_is_unres
        && ((st.sb_live && (!st.write_cells.is_empty() || !st.read_cells.is_empty()))
            || !st.syncs_tok_addrs.is_empty()
            || st.fence_s
            || st.fence_t)
    {
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn step_single_sb_arm(
    sb: u8,
    pc: usize,
    inst: &TypedInst,
    ctrl: CtrlWord,
    rb_from_input: &[bool],
    async_war_risk: &[bool],
    needs_rb: &[bool],
    covered_w_pcs: &[Vec<usize>],
    covered_r_pcs: &[Vec<usize>],
    covered_r_by_wb_pcs: &[Vec<usize>],
    insts: &[TypedInst],
    st: &mut SingleSbState,
) {
    if inst.flags.contains(InstFlags::IS_DEPBAR)
        && !inst.guard.may_skip()
        && inst.depbar_sb == Some(sb)
        && inst.depbar_threshold.is_some_and(|t| t > 0)
        && st.unpaired_ldg
    {
        st.ldg_counted = true;
    }
    if ctrl.write_bar == sb {
        st.sb_live = true;
        if inst.mnemonic == "LDGDEPBAR" && !inst.guard.is_never() {
            st.unpaired_ldg = true;
            st.ldg_counted = false;
        }
        if inst.flags.contains(InstFlags::IS_TRY_ALLOC) && !inst.guard.is_never() {
            st.try_alloc = true;
        }
        let mut arm_wb_for = |src_pc: usize| {
            let s_inst = &insts[src_pc];
            for d in s_inst.defs() {
                st.write_cells.insert(d.cell);
                if matches!(d.cell, CellId::UReg(_) | CellId::UPred(_)) {
                    st.uniform_write = true;
                }
            }
            if async_war_risk[src_pc]
                && !needs_rb[src_pc]
                && !rb_from_input[src_pc]
                && is_war_coverable_by_wb(s_inst)
            {
                for u in s_inst.uses() {
                    if !u.port.is_guard() && u.flags.contains(AccessFlags::ASYNC_READ) {
                        st.read_cells.insert(u.cell);
                    }
                }
            }
        };
        arm_wb_for(pc);
        for &child_pc in &covered_w_pcs[pc] {
            arm_wb_for(child_pc);
        }
        for &child_pc in &covered_r_by_wb_pcs[pc] {
            let s_inst = &insts[child_pc];
            for u in s_inst.uses() {
                if !u.port.is_guard() && u.flags.contains(AccessFlags::ASYNC_READ) {
                    st.read_cells.insert(u.cell);
                }
            }
        }
        if inst.flags.contains(InstFlags::S6_TOKEN_PRODUCER) && !inst.guard.is_never() {
            if inst.mnemonic == "FENCE" && inst.full_sig.contains(".S") {
                st.fence_s = true;
            } else if inst.mnemonic == "FENCE" && inst.full_sig.contains(".T") {
                st.fence_t = true;
            } else if inst.flags.contains(InstFlags::DESTLESS_SYNCS_TOKEN) {
                insert_tok_addr(&mut st.syncs_tok_addrs, inst.syncs_init_addr);
            }
        }
    }
    if ctrl.read_bar == sb {
        st.sb_live = true;
        let mut arm_rb_for = |src_pc: usize| {
            let s_inst = &insts[src_pc];
            for u in s_inst.uses() {
                if read_bar_holds(s_inst, u, rb_from_input[src_pc]) {
                    st.read_cells.insert(u.cell);
                }
            }
        };
        arm_rb_for(pc);
        for &child_pc in &covered_r_pcs[pc] {
            arm_rb_for(child_pc);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_arm_sb(
    pc: usize,
    inst: &TypedInst,
    ctrl: CtrlWord,
    rb_from_input: &[bool],
    async_war_risk: &[bool],
    needs_rb: &[bool],
    covered_w_pcs: &[Vec<usize>],
    covered_r_pcs: &[Vec<usize>],
    covered_r_by_wb_pcs: &[Vec<usize>],
    insts: &[TypedInst],
    st: &mut SbFlowState,
) {
    if inst.flags.contains(InstFlags::IS_DEPBAR) && !inst.guard.may_skip() {
        if let (Some(sb), Some(th)) = (inst.depbar_sb, inst.depbar_threshold) {
            if sb < 6 && th > 0 {
                st.ldg_counted_mask |= st.unpaired_ldg_sbs & (1u8 << sb);
            }
        }
    }
    if ctrl.write_bar < 6 {
        let wb = ctrl.write_bar as usize;
        st.sb_live[wb] = true;
        if inst.mnemonic == "LDGDEPBAR" && !inst.guard.is_never() {
            let bit = 1u8 << wb;
            st.unpaired_ldg_sbs |= bit;
            st.ldg_counted_mask &= !bit;
        }
        if inst.flags.contains(InstFlags::IS_TRY_ALLOC) && !inst.guard.is_never() {
            st.try_alloc_sbs |= 1u8 << wb;
        }
        let mut arm_wb_for = |src_pc: usize| {
            let s_inst = &insts[src_pc];
            for d in s_inst.defs() {
                st.write_cells[wb].insert(d.cell);
                if matches!(d.cell, CellId::UReg(_) | CellId::UPred(_)) {
                    st.uniform_write_sbs |= 1u8 << wb;
                }
            }
            if async_war_risk[src_pc]
                && !needs_rb[src_pc]
                && !rb_from_input[src_pc]
                && is_war_coverable_by_wb(s_inst)
            {
                for u in s_inst.uses() {
                    if !u.port.is_guard() && u.flags.contains(AccessFlags::ASYNC_READ) {
                        st.read_cells[wb].insert(u.cell);
                    }
                }
            }
        };
        arm_wb_for(pc);
        for &child_pc in &covered_w_pcs[pc] {
            arm_wb_for(child_pc);
        }
        for &child_pc in &covered_r_by_wb_pcs[pc] {
            let s_inst = &insts[child_pc];
            for u in s_inst.uses() {
                if !u.port.is_guard() && u.flags.contains(AccessFlags::ASYNC_READ) {
                    st.read_cells[wb].insert(u.cell);
                }
            }
        }
        if inst.flags.contains(InstFlags::S6_TOKEN_PRODUCER) && !inst.guard.is_never() {
            if inst.mnemonic == "FENCE" && inst.full_sig.contains(".S") {
                st.fence_s_sbs |= 1u8 << wb;
            } else if inst.mnemonic == "FENCE" && inst.full_sig.contains(".T") {
                st.fence_t_sbs |= 1u8 << wb;
            } else if inst.flags.contains(InstFlags::DESTLESS_SYNCS_TOKEN) {
                insert_tok_addr(&mut st.syncs_tok_addrs[wb], inst.syncs_init_addr);
            }
        }
    }
    if ctrl.read_bar < 6 {
        let rb = ctrl.read_bar as usize;
        st.sb_live[rb] = true;
        let mut arm_rb_for = |src_pc: usize| {
            let s_inst = &insts[src_pc];
            for u in s_inst.uses() {
                if read_bar_holds(s_inst, u, rb_from_input[src_pc]) {
                    st.read_cells[rb].insert(u.cell);
                }
            }
        };
        arm_rb_for(pc);
        for &child_pc in &covered_r_pcs[pc] {
            arm_rb_for(child_pc);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BarrierAllocOpts {
    pub enable_rtrain: bool,
    pub enable_ltrain: bool,
    pub enable_mclass: bool,
    pub enable_carry: bool,
    pub enable_stale_prune: bool,
    pub keep_unpinned_reuse: bool,
}

impl Default for BarrierAllocOpts {
    fn default() -> Self {
        Self {
            enable_rtrain: true,
            enable_ltrain: true,
            enable_mclass: true,
            enable_carry: true,
            enable_stale_prune: true,
            keep_unpinned_reuse: true,
        }
    }
}

impl BarrierAllocOpts {
    pub fn for_preset(use_mimicry_seeds: bool, keep_unpinned_reuse: bool) -> Self {
        Self {
            enable_rtrain: !use_mimicry_seeds,
            enable_ltrain: !use_mimicry_seeds,
            enable_mclass: !use_mimicry_seeds,
            enable_carry: !use_mimicry_seeds,
            enable_stale_prune: !use_mimicry_seeds,
            keep_unpinned_reuse,
        }
    }
}

fn malformed_cfg(required: u16, observed: u16) -> Infeasibility {
    Infeasibility {
        prod_pc: None,
        cons_pc: 0,
        required,
        observed,
        reason: "MalformedCfg".into(),
    }
}

fn validate_cfg_and_slices(n: usize, ctrls_len: usize, cfg: &Cfg) -> Result<(), Infeasibility> {
    if ctrls_len != n {
        return Err(malformed_cfg(n as u16, ctrls_len as u16));
    }
    let num_blocks = cfg.blocks.len();
    if num_blocks == 0 || cfg.block_of_pc.len() != n || cfg.rpo.is_empty() {
        return Err(malformed_cfg(n as u16, num_blocks as u16));
    }
    for blk in &cfg.blocks {
        if blk.start_pc > blk.end_pc || (blk.end_pc as usize) > n {
            return Err(malformed_cfg(n as u16, blk.end_pc as u16));
        }
        if blk.succs.iter().any(|&(s, _)| (s as usize) >= num_blocks)
            || blk.preds.iter().any(|&(p, _)| (p as usize) >= num_blocks)
        {
            return Err(malformed_cfg(num_blocks as u16, 0));
        }
    }
    for (pc, &bi) in cfg.block_of_pc.iter().enumerate() {
        let bu = bi as usize;
        if bu >= num_blocks {
            return Err(malformed_cfg(num_blocks as u16, bi as u16));
        }
        let blk = &cfg.blocks[bu];
        if pc < (blk.start_pc as usize) || pc >= (blk.end_pc as usize) {
            return Err(malformed_cfg(blk.end_pc as u16, pc as u16));
        }
    }
    if cfg.rpo.iter().any(|&bi| (bi as usize) >= num_blocks)
        || cfg
            .back_edges
            .iter()
            .any(|&(t, h)| (t as usize) >= num_blocks || (h as usize) >= num_blocks)
    {
        return Err(malformed_cfg(num_blocks as u16, 0));
    }
    Ok(())
}

/// Allocate `write_bar`, `read_bar`, and `wait_mask` across `ctrls` respecting `pins` and `ControlLegality`.
///
/// Builds per-event CFG wait sites and backward future-writer reachability without inspecting unpinned
/// input control bits, applies wait-site-checked `CoverPipe` write elision (`ELIDE_W`) and same-queue
/// `rtrain` coalescing, assigns SB0..SB5 with liveness, linear release, latency-class separation, and
/// slow-load train reuse, emits waits per bit through exact CFG dataflow, and prunes stale dead waits.
pub fn allocate_barriers(
    schema: &CompiledSchema,
    insts: &[TypedInst],
    cfg: &Cfg,
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
    infeasibilities: &mut Vec<Infeasibility>,
) {
    allocate_barriers_with_opts(
        schema,
        insts,
        cfg,
        ctrls,
        pins,
        infeasibilities,
        BarrierAllocOpts::default(),
    );
}

/// Variant of `allocate_barriers` allowing callers to toggle `rtrain`, `ltrain`, and `mclass`
/// coalescing/victim heuristics, and whether Stage 2 keeps an unpinned reuse mask
/// (`keep_unpinned_reuse`), which wait-slot legality is judged with.
pub fn allocate_barriers_with_opts(
    schema: &CompiledSchema,
    insts: &[TypedInst],
    cfg: &Cfg,
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
    infeasibilities: &mut Vec<Infeasibility>,
    opts: BarrierAllocOpts,
) {
    let n = insts.len();
    if n == 0 {
        return;
    }
    if let Err(err) = validate_cfg_and_slices(n, ctrls.len(), cfg) {
        infeasibilities.push(err);
        return;
    }
    let num_blocks = cfg.blocks.len();

    let uniform_exit = matches!(
        schema.arch,
        Arch::Sm100a | Arch::Sm103a | Arch::Sm120a
    );

    // Stage 1: pure CFG, timeline, loop bounds, DEPBAR reachability, and cell index tables.
    // Never read unpinned input control fields (`insts[pc].ctrl.*`) so output is independent of input noise.
    let in_wb: Vec<u8> = ctrls.iter().map(|c| c.write_bar).collect();
    let in_rb: Vec<u8> = ctrls.iter().map(|c| c.read_bar).collect();
    let in_wait: Vec<u8> = ctrls.iter().map(|c| c.wait_mask & 0x3F).collect();
    let mut cyc = Vec::with_capacity(n + 1);
    cyc.push(0u32);
    let mut pin_stall_lb = vec![1u8; n];
    for (i, c) in ctrls.iter().enumerate() {
        let step = if pins.at(i).stall { c.stall } else { 1 };
        pin_stall_lb[i] = step;
        cyc.push(cyc[i].saturating_add(step as u32));
    }

    let mut inst_is_unres = vec![false; n];
    for blk in &cfg.blocks {
        let block_has_unres_call = blk.succs.iter().all(|&(_, k)| k != EdgeKind::BranchTaken);
        for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
            let ins = &insts[pc];
            if ins.guard.is_never() || ins.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE) {
                continue;
            }
            // Python's generator drains at every indirect branch (`barriers.py` `drain_pos`), whose landings its
            // verifier does not follow, and at every RET (`barrier_rules.DRAIN_V2`), because its verifier reads a RET
            // whose return address it cannot prove (`barrier_flow.ReturnProof`) as landing anywhere, and this CFG
            // pairs a RET with every resolved CALL without that proof (sm_80 1083's RET.ABS R130).
            if (matches!(ins.flow, FlowKind::Call) && block_has_unres_call)
                || matches!(ins.flow, FlowKind::Ret | FlowKind::IndirectBranch)
            {
                inst_is_unres[pc] = true;
            }
        }
    }
    // The verifier refuses a register event pending where X3 call-depth checks (`Cfg::call_depth_check_at`): a call
    // nested deeper than 8 calls and, once one is, every RET. Python's generator drains at every CALL and RET
    // (`barriers.py` `drain_pos`, `DRAIN_V2`), so the allocator drains at these.
    if !cfg.deep_call_pcs.is_empty() {
        for (pc, slot) in inst_is_unres.iter_mut().enumerate() {
            if cfg.call_depth_check_at(insts, pc as u32) && !insts[pc].guard.is_never() {
                *slot = true;
            }
        }
    }
    for &upc in &cfg.unresolved_bsync_pcs {
        if let Some(slot) = inst_is_unres.get_mut(upc as usize) {
            if !insts[upc as usize].guard.is_never() {
                *slot = true;
            }
        }
    }
    for &upc in &cfg.unresolved_branch_pcs {
        if let Some(slot) = inst_is_unres.get_mut(upc as usize) {
            if !insts[upc as usize].guard.is_never() {
                *slot = true;
            }
        }
    }
    for &upc in &cfg.opaque_indirect_pcs {
        if let Some(slot) = inst_is_unres.get_mut(upc as usize) {
            if !insts[upc as usize].guard.is_never() {
                *slot = true;
            }
        }
    }
    for &upc in &cfg.unresolved_collective_pcs {
        if let Some(slot) = inst_is_unres.get_mut(upc as usize) {
            if !insts[upc as usize].guard.is_never() {
                *slot = true;
            }
        }
    }
    let drain_pos: Vec<usize> = (0..n).filter(|&i| inst_is_unres[i]).collect();

    let (loop_start, loop_end) = compute_loop_bounds(cfg);

    let mut depbar_sbs: u8 = 0;
    let mut depbar_full_sbs: u8 = 0;
    let mut depbar_named_mask_at = vec![0u8; n];
    let mut depbar_full_mask_at = vec![0u8; n];
    let mut depbar_full_pcs: [Vec<usize>; 6] = Default::default();
    let mut pinned_sbs: u8 = 0;
    let mut pinned_set_at = vec![0u8; n];
    let mut pin_set_pcs = Vec::new();
    let mut ldg_drain_pos = Vec::new();
    let mut has_try_alloc = false;

    for (i, inst) in insts.iter().enumerate() {
        if inst.flags.contains(InstFlags::IS_TRY_ALLOC) && !inst.guard.is_never() {
            has_try_alloc = true;
        }
        if is_ldg_flow_drain(inst, inst_is_unres[i]) {
            ldg_drain_pos.push(i);
        }
        if inst.flags.contains(InstFlags::IS_DEPBAR) && !inst.guard.is_never() {
            let mut m = 0u8;
            if let Some(sb) = inst.depbar_sb {
                if sb < 6 {
                    m |= 1u8 << sb;
                }
            }
            let full_m = depbar_drains_mask(inst);
            m |= full_m;
            depbar_named_mask_at[i] = m;
            // L33: a guarded DEPBAR drains nothing, so do not reserve or bind to its SB.
            if !inst.guard.may_skip() {
                depbar_sbs |= m;
                depbar_full_sbs |= full_m;
                depbar_full_mask_at[i] = full_m;
                for sb in 0..6usize {
                    if ((full_m >> sb) & 1) != 0 {
                        depbar_full_pcs[sb].push(i);
                    }
                }
            }
        }
        let pin = pins.at(i);
        let mut pm = 0u8;
        if pin.write_bar && in_wb[i] < 6 {
            pm |= 1u8 << in_wb[i];
        }
        if pin.read_bar && in_rb[i] < 6 {
            pm |= 1u8 << in_rb[i];
        }
        if pm != 0 {
            pinned_sbs |= pm;
            pinned_set_at[i] = pm;
            pin_set_pcs.push(i);
        }
    }

    // Sorted per-cell touch and write PCs, skipping `@!PT`/`@!UPT` dead instructions.
    let mut touch_pos: Vec<Vec<usize>> = vec![Vec::new(); MAX_DENSE_CELLS];
    let mut write_pos: Vec<Vec<usize>> = vec![Vec::new(); MAX_DENSE_CELLS];
    let mut exit_pcs = Vec::new();
    let mut fence_s_waiters = Vec::new();
    let mut fence_t_waiters = Vec::new();
    let mut ldg_tok_waiters = Vec::new();
    let mut try_alloc_waiters = Vec::new();

    for (pc, inst) in insts.iter().enumerate() {
        if has_try_alloc && is_try_alloc_drain_consumer(inst, inst_is_unres[pc]) {
            try_alloc_waiters.push(pc);
        }
        if inst.guard.is_never() {
            continue;
        }
        if uniform_exit && matches!(inst.flow, FlowKind::Exit) {
            exit_pcs.push(pc);
        }
        if is_fence_s_consumer(inst) {
            fence_s_waiters.push(pc);
        }
        if is_fence_t_consumer(inst) {
            fence_t_waiters.push(pc);
        }
        if is_ldg_token_waiter(inst) {
            ldg_tok_waiters.push(pc);
        }
        for u in inst.uses() {
            let di = u.cell.dense_id();
            if di < MAX_DENSE_CELLS {
                touch_pos[di].push(pc);
            }
        }
        for d in inst.defs() {
            let di = d.cell.dense_id();
            if di < MAX_DENSE_CELLS {
                touch_pos[di].push(pc);
                write_pos[di].push(pc);
            }
        }
    }
    for lst in &mut touch_pos {
        if lst.len() > 1 {
            lst.dedup();
        }
    }
    for lst in &mut write_pos {
        if lst.len() > 1 {
            lst.dedup();
        }
    }

    // Backward CFG reachability: future defs, future unres drains, and any-path named DEPBARs (`hold_mask`).
    let mut blk_gen_defs = vec![CellBitSet::default(); num_blocks];
    let mut blk_gen_unres = vec![false; num_blocks];
    let mut blk_gen_depbar_named = vec![0u8; num_blocks];
    for (bi, blk) in cfg.blocks.iter().enumerate() {
        for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
            if !insts[pc].guard.is_never() {
                for d in insts[pc].defs() {
                    blk_gen_defs[bi].insert(d.cell);
                }
            }
            if inst_is_unres[pc] {
                blk_gen_unres[bi] = true;
            }
            blk_gen_depbar_named[bi] |= depbar_named_mask_at[pc];
        }
    }

    let mut blk_in_defs = blk_gen_defs.clone();
    let mut blk_out_defs = vec![CellBitSet::default(); num_blocks];
    let mut blk_in_unres = blk_gen_unres.clone();
    let mut blk_out_unres = vec![false; num_blocks];
    let mut blk_in_depbar_may = blk_gen_depbar_named.clone();
    let mut blk_out_depbar_may = vec![0u8; num_blocks];
    let mut may_walk_settled = false;
    for _ in 0..(64 + num_blocks) {
        let mut changed = false;
        for &bi in cfg.rpo.iter().rev() {
            let b_idx = bi as usize;
            let blk = &cfg.blocks[b_idx];
            let mut out_d = CellBitSet::default();
            let mut out_u = false;
            let mut out_db = 0u8;
            for &(succ, _) in &blk.succs {
                let su = succ as usize;
                out_d.union_from(&blk_in_defs[su]);
                out_u |= blk_in_unres[su];
                out_db |= blk_in_depbar_may[su];
            }
            blk_out_defs[b_idx] = out_d;
            blk_out_unres[b_idx] = out_u;
            blk_out_depbar_may[b_idx] = out_db;

            let mut in_d = blk_gen_defs[b_idx];
            in_d.union_from(&out_d);
            let in_u = blk_gen_unres[b_idx] || out_u;
            let in_db = blk_gen_depbar_named[b_idx] | out_db;
            if in_d != blk_in_defs[b_idx] || in_u != blk_in_unres[b_idx] || in_db != blk_in_depbar_may[b_idx] {
                blk_in_defs[b_idx] = in_d;
                blk_in_unres[b_idx] = in_u;
                blk_in_depbar_may[b_idx] = in_db;
                changed = true;
            }
        }
        if !changed {
            may_walk_settled = true;
            break;
        }
    }
    // These sets only grow, so a walk stopped early holds too few: refuse rather than build on them.
    if !may_walk_settled {
        infeasibilities.push(flow_not_settled("backward reach"));
    }

    let mut future_defs_after = vec![CellBitSet::default(); n];
    let mut future_unres_after = vec![false; n];
    let mut depbar_may_reach_sb = vec![0u8; n];
    for (bi, blk) in cfg.blocks.iter().enumerate() {
        let mut cur_d = blk_out_defs[bi];
        let mut cur_u = blk_out_unres[bi];
        let mut cur_db_may = blk_out_depbar_may[bi];
        for pc in ((blk.start_pc as usize)..(blk.end_pc as usize)).rev() {
            future_defs_after[pc] = cur_d;
            future_unres_after[pc] = cur_u;
            depbar_may_reach_sb[pc] = cur_db_may;
            if !insts[pc].guard.is_never() {
                for d in insts[pc].defs() {
                    cur_d.insert(d.cell);
                }
            }
            if inst_is_unres[pc] {
                cur_u = true;
            }
            cur_db_may |= depbar_named_mask_at[pc];
        }
    }

    // Forward CFG reachability of pinned setters along input waits (prevents unpinned stale pre-arm leaks).
    let mut pinned_sbs_reaching = vec![0u8; n];
    if pinned_sbs != 0 {
        let mut p_out = vec![0u8; num_blocks];
        for _ in 0..(64 + num_blocks) {
            let mut changed = false;
            for &bi in &cfg.rpo {
                let b_idx = bi as usize;
                let blk = &cfg.blocks[b_idx];
                let mut st = 0u8;
                for &(pred, _) in &blk.preds {
                    st |= p_out[pred as usize];
                }
                for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
                    let dm = in_wait[pc] | depbar_full_mask_at[pc];
                    st &= !dm;
                    st |= pinned_set_at[pc];
                }
                if st != p_out[b_idx] {
                    p_out[b_idx] = st;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for &bi in &cfg.rpo {
            let b_idx = bi as usize;
            let blk = &cfg.blocks[b_idx];
            let mut st = 0u8;
            for &(pred, _) in &blk.preds {
                st |= p_out[pred as usize];
            }
            for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
                pinned_sbs_reaching[pc] = st;
                let dm = in_wait[pc] | depbar_full_mask_at[pc];
                st &= !dm;
                st |= pinned_set_at[pc];
            }
        }
    }

    // Single source of truth for retained input waits across Stage 5 and Stage 7.
    let bar_legal_at = |p: usize, is_w: bool, sb: u8| -> bool {
        let inst = &insts[p];
        // A fixed-latency FP64 row may keep the input's barriers (`compute_unexplained_wait_keep`).
        let no_barrier =
            sb_value_noop(schema.arch, &inst.mnemonic) && !fixed_fp64(schema.arch, &inst.mnemonic);
        if inst.guard.is_never() || no_barrier || sb >= 6 {
            return false;
        }
        let Some(ref ctl) = schema.control_legality else {
            return true;
        };
        if is_w && ctl.no_wbar.contains(&inst.variant_key) {
            return false;
        }
        if !is_w && ctl.no_rbar.contains(&inst.variant_key) {
            return false;
        }
        let test_ctrl = CtrlWord {
            stall: 1,
            yield_bit: false,
            reuse_mask: 0,
            wait_mask: 0,
            write_bar: if is_w { sb } else { 7 },
            read_bar: if is_w { 7 } else { sb },
        };
        let is_depbar = inst.flags.contains(InstFlags::IS_DEPBAR);
        let packed = test_ctrl.pack_into_u128(inst.raw, is_depbar);
        ctl.legal_stalls(
            &inst.variant_key,
            packed,
            false,
            0,
            inst.declared_reuse_slots_mask(),
            inst.flags.contains(InstFlags::HAS_EXPLICIT_REUSE),
            inst.rendered_ops_mask,
        ) != 0
    };
    let (unexplained_waits, extra_keep_wb, extra_keep_rb) = if pins.keep_unexplained_waits {
        compute_unexplained_wait_keep(
            schema,
            insts,
            cfg,
            &in_wb,
            &in_rb,
            &in_wait,
            &depbar_named_mask_at,
            &depbar_full_mask_at,
            &inst_is_unres,
            &bar_legal_at,
            infeasibilities,
        )
    } else {
        (vec![0u8; n], vec![None; n], vec![None; n])
    };
    let slot_allows_wait = |pc: usize| -> bool {
        schema
            .control_legality
            .as_ref()
            .is_none_or(|ctl| !ctl.no_wait.contains(&insts[pc].variant_key))
    };
    let slot_allows_wait_bit = |pc: usize, add_bit: u8| -> bool {
        let pin = pins.at(pc);
        let base_ctrl = CtrlWord {
            wait_mask: 0,
            write_bar: if pin.write_bar { in_wb[pc] } else { 7 },
            read_bar: if pin.read_bar { in_rb[pc] } else { 7 },
            ..ctrls[pc]
        };
        slot_ctrl_legal_with_wait(
            schema,
            &insts[pc],
            insts[pc].raw,
            base_ctrl,
            add_bit,
            pin.stall,
            pin.yield_bit,
            pin.reuse_mask || opts.keep_unpinned_reuse,
        )
    };
    let mut retained_wait_at = vec![0u8; n];
    let mut retained_wait_pcs = Vec::new();
    let mut any_retained_sbs: u8 = 0;
    for pc in 0..n {
        let pin = pins.at(pc);
        let w = if pin.wait_mask || pins.preserve_wait_keep {
            in_wait[pc]
        } else {
            let mut raw = (in_wait[pc] & pinned_sbs_reaching[pc]) | unexplained_waits[pc];
            if raw != 0 {
                if !slot_allows_wait(pc) {
                    raw = 0;
                } else {
                    let mut filtered = 0u8;
                    for sb in 0..6u8 {
                        let b = 1u8 << sb;
                        if (raw & b) != 0 && slot_allows_wait_bit(pc, b) {
                            filtered |= b;
                        }
                    }
                    raw = filtered;
                }
            }
            raw
        };
        retained_wait_at[pc] = w;
        if w != 0 {
            any_retained_sbs |= w;
            retained_wait_pcs.push(pc);
        }
    }

    // Two-pass backward reachability (`some_path_full_drain_after`, then `all_paths_full_drain_after` seeded
    // from `reach_some_eff` so a spin-trap arm clears `reach_all` on Pass 2 while waitable live CALL/RET/unres
    // drains act as stops when a full DEPBAR exists). Never traverses CallReturn / CallStraightLine edges.
    let waitable_call_drain_at = |pc: usize| -> u8 {
        if depbar_full_sbs == 0
            || !is_ldg_flow_drain(&insts[pc], inst_is_unres[pc])
            || matches!(insts[pc].flow, FlowKind::Exit | FlowKind::Trap)
        {
            return 0;
        }
        let mut m = retained_wait_at[pc] & depbar_full_sbs;
        if !pins.at(pc).wait_mask && slot_allows_wait(pc) {
            m |= depbar_full_sbs;
        }
        m
    };
    let mut blk_in_full_some_depbar = vec![0u8; num_blocks];
    let mut blk_out_full_some_depbar = vec![0u8; num_blocks];
    let mut blk_in_full_some_eff = vec![0u8; num_blocks];
    let mut blk_in_full_all = vec![0u8; num_blocks];
    let mut blk_out_full_all = vec![0u8; num_blocks];
    let mut all_paths_full_drain_after = vec![0u8; n];
    let mut some_path_full_drain_after = vec![0u8; n];
    if depbar_full_sbs != 0 {
        // Pass 1 (LFP from 0): compute `some_path_full_drain_after` (real DEPBARs only) and `reach_some_eff`
        // (including waitable CALL/RET/unres drains).
        let mut some_settled = false;
        for _ in 0..(64 + num_blocks) {
            let mut changed = false;
            for &bi in cfg.rpo.iter().rev() {
                let b_idx = bi as usize;
                let blk = &cfg.blocks[b_idx];
                let mut out_depbar = 0u8;
                let mut out_eff = 0u8;
                for &(succ, kind) in &blk.succs {
                    if matches!(kind, EdgeKind::CallReturn | EdgeKind::CallStraightLine) {
                        continue;
                    }
                    let su = succ as usize;
                    out_depbar |= blk_in_full_some_depbar[su];
                    out_eff |= blk_in_full_some_eff[su];
                }
                let mut cur_depbar = out_depbar;
                let mut cur_eff = out_eff;
                for pc in ((blk.start_pc as usize)..(blk.end_pc as usize)).rev() {
                    if is_ldg_flow_drain(&insts[pc], inst_is_unres[pc]) {
                        let cw = waitable_call_drain_at(pc);
                        if cw != 0 {
                            cur_eff |= cw;
                        }
                        if inst_is_unres[pc]
                            || !insts[pc].guard.may_skip()
                            || matches!(insts[pc].flow, FlowKind::Call | FlowKind::Ret)
                        {
                            cur_depbar = 0;
                            cur_eff &= cw;
                        }
                    }
                    let fm = depbar_full_mask_at[pc];
                    cur_depbar |= fm;
                    cur_eff |= fm;
                }
                if out_depbar != blk_out_full_some_depbar[b_idx]
                    || cur_depbar != blk_in_full_some_depbar[b_idx]
                    || cur_eff != blk_in_full_some_eff[b_idx]
                {
                    blk_out_full_some_depbar[b_idx] = out_depbar;
                    blk_in_full_some_depbar[b_idx] = cur_depbar;
                    blk_in_full_some_eff[b_idx] = cur_eff;
                    changed = true;
                }
            }
            if !changed {
                some_settled = true;
                break;
            }
        }
        // Pass 2 (GFP initialized from `blk_in_full_some_eff`): keep `reach_all <= reach_some_eff` everywhere.
        let mut all_settled = false;
        if some_settled {
            for &bi in &cfg.rpo {
                let bu = bi as usize;
                blk_in_full_all[bu] = blk_in_full_some_eff[bu];
                blk_out_full_all[bu] = blk_in_full_some_eff[bu];
            }
            for _ in 0..(64 + num_blocks) {
                let mut changed = false;
                for &bi in cfg.rpo.iter().rev() {
                    let b_idx = bi as usize;
                    let blk = &cfg.blocks[b_idx];
                    let mut has_edge = false;
                    let mut out_all = depbar_full_sbs;
                    for &(succ, kind) in &blk.succs {
                        if matches!(kind, EdgeKind::CallReturn | EdgeKind::CallStraightLine) {
                            continue;
                        }
                        has_edge = true;
                        out_all &= blk_in_full_all[succ as usize];
                    }
                    if !has_edge {
                        out_all = 0;
                    }
                    let mut cur_all = out_all;
                    for pc in ((blk.start_pc as usize)..(blk.end_pc as usize)).rev() {
                        if is_ldg_flow_drain(&insts[pc], inst_is_unres[pc]) {
                            let cw = waitable_call_drain_at(pc);
                            cur_all = (cur_all & !depbar_full_sbs) | cw;
                        }
                        cur_all |= depbar_full_mask_at[pc];
                    }
                    cur_all &= blk_in_full_some_eff[b_idx];
                    if out_all != blk_out_full_all[b_idx] || cur_all != blk_in_full_all[b_idx] {
                        blk_out_full_all[b_idx] = out_all;
                        blk_in_full_all[b_idx] = cur_all;
                        changed = true;
                    }
                }
                if !changed {
                    all_settled = true;
                    break;
                }
            }
        }
        if some_settled && all_settled {
            for (bi, blk) in cfg.blocks.iter().enumerate() {
                let mut cur_depbar = blk_out_full_some_depbar[bi];
                let mut cur_all = blk_out_full_all[bi];
                for pc in ((blk.start_pc as usize)..(blk.end_pc as usize)).rev() {
                    all_paths_full_drain_after[pc] = cur_all;
                    some_path_full_drain_after[pc] = cur_depbar;
                    if is_ldg_flow_drain(&insts[pc], inst_is_unres[pc]) {
                        let cw = waitable_call_drain_at(pc);
                        cur_all = (cur_all & !depbar_full_sbs) | cw;
                        if inst_is_unres[pc]
                            || !insts[pc].guard.may_skip()
                            || matches!(insts[pc].flow, FlowKind::Call | FlowKind::Ret)
                        {
                            cur_depbar = 0;
                        }
                    }
                    let fm = depbar_full_mask_at[pc];
                    cur_depbar |= fm;
                    cur_all |= fm;
                }
            }
        }
    }

    // Forward CFG reaching-input-SET recovery so mutable producers relied on by retained waits keep their SB.
    // A reaching SET ends only at a wait the output keeps (`retained_wait_at`) or a full DEPBAR drain: an input
    // wait that is dropped waits nothing, so a later retained waiter still relies on the producer before it.
    let mut keep_wb: Vec<Option<u8>> = vec![None; n];
    let mut keep_rb: Vec<Option<u8>> = vec![None; n];
    let mut keep_w_waiters: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut keep_r_waiters: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut keep_sbs: u8 = 0;
    for p in 0..n {
        if !pins.at(p).write_bar {
            if let Some(sb) = extra_keep_wb[p] {
                keep_wb[p] = Some(sb);
                keep_sbs |= 1u8 << sb;
            }
        }
        if !pins.at(p).read_bar {
            if let Some(sb) = extra_keep_rb[p] {
                keep_rb[p] = Some(sb);
                keep_sbs |= 1u8 << sb;
            }
        }
    }
    if any_retained_sbs != 0 {
        let mut first_w_waiter: Vec<Option<usize>> = vec![None; n];
        let mut first_r_waiter: Vec<Option<usize>> = vec![None; n];
        for sb in 0..6u8 {
            let sb_bit = 1u8 << sb;
            if (any_retained_sbs & sb_bit) == 0 {
                continue;
            }
            let mut setters: Vec<(usize, bool)> = Vec::new();
            let mut w_idx_at = vec![usize::MAX; n];
            let mut r_idx_at = vec![usize::MAX; n];
            for (p, inst) in insts.iter().enumerate() {
                if in_wb[p] == sb
                    && !inst.guard.is_never()
                    && (!sb_value_noop(schema.arch, &inst.mnemonic) || keep_wb[p] == Some(sb))
                    && !uses_gsb_or_tmem(inst)
                    && bar_legal_at(p, true, sb)
                    && ((!is_s3_fixed_root(schema.arch, &inst.mnemonic)
                        && !S2_DESTLESS_ROOTS.contains(&inst.mnemonic.as_str()))
                        || inst.flags.contains(InstFlags::IS_TRY_ALLOC)
                        || inst.flags.contains(InstFlags::S6_TOKEN_PRODUCER)
                        || inst.mnemonic == "LDGDEPBAR"
                        || pins.at(p).write_bar)
                {
                    w_idx_at[p] = setters.len();
                    setters.push((p, true));
                }
                if in_rb[p] == sb
                    && !inst.guard.is_never()
                    && (!sb_value_noop(schema.arch, &inst.mnemonic) || keep_rb[p] == Some(sb))
                    && bar_legal_at(p, false, sb)
                    && (!is_s3_fixed_root(schema.arch, &inst.mnemonic) || pins.at(p).read_bar)
                {
                    r_idx_at[p] = setters.len();
                    setters.push((p, false));
                }
            }
            let m = setters.len();
            if m == 0 {
                continue;
            }
            let words = m.div_ceil(64);
            let mut blk_out = vec![vec![0u64; words]; num_blocks];
            let mut converged = false;
            let mut cur = vec![0u64; words];
            for _ in 0..(64 + num_blocks) {
                let mut changed = false;
                for &bi in &cfg.rpo {
                    let b_idx = bi as usize;
                    let blk = &cfg.blocks[b_idx];
                    cur.fill(0);
                    for &(pred, _) in &blk.preds {
                        let po = &blk_out[pred as usize];
                        for w in 0..words {
                            cur[w] |= po[w];
                        }
                    }
                    for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
                        if ((retained_wait_at[pc] | depbar_full_mask_at[pc]) & sb_bit) != 0 {
                            cur.fill(0);
                        }
                        if w_idx_at[pc] != usize::MAX {
                            let idx = w_idx_at[pc];
                            cur[idx / 64] |= 1u64 << (idx % 64);
                        }
                        if r_idx_at[pc] != usize::MAX {
                            let idx = r_idx_at[pc];
                            cur[idx / 64] |= 1u64 << (idx % 64);
                        }
                    }
                    if cur != blk_out[b_idx] {
                        blk_out[b_idx].copy_from_slice(&cur);
                        changed = true;
                    }
                }
                if !changed {
                    converged = true;
                    break;
                }
            }
            if !converged {
                infeasibilities.push(Infeasibility {
                    prod_pc: None,
                    cons_pc: 0,
                    required: sb_bit as u16,
                    observed: 0,
                    reason: "RetainedWaitFlowDidNotConverge".into(),
                });
                return;
            }
            for &bi in &cfg.rpo {
                let blk = &cfg.blocks[bi as usize];
                cur.fill(0);
                for &(pred, _) in &blk.preds {
                    let po = &blk_out[pred as usize];
                    for w in 0..words {
                        cur[w] |= po[w];
                    }
                }
                for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
                    if (retained_wait_at[pc] & sb_bit) != 0 {
                        for (w_idx, &word_val) in cur.iter().enumerate() {
                            let mut bits = word_val;
                            while bits != 0 {
                                let tz = bits.trailing_zeros() as usize;
                                let idx = w_idx * 64 + tz;
                                let (p, is_w) = setters[idx];
                                if is_w {
                                    keep_w_waiters[p].push(pc);
                                    if !pins.at(p).write_bar {
                                        keep_wb[p] = Some(sb);
                                        keep_sbs |= sb_bit;
                                        first_w_waiter[p].get_or_insert(pc);
                                    }
                                } else {
                                    keep_r_waiters[p].push(pc);
                                    if !pins.at(p).read_bar {
                                        keep_rb[p] = Some(sb);
                                        keep_sbs |= sb_bit;
                                        first_r_waiter[p].get_or_insert(pc);
                                    }
                                }
                                bits &= bits - 1;
                            }
                        }
                    }
                    if ((retained_wait_at[pc] | depbar_full_mask_at[pc]) & sb_bit) != 0 {
                        cur.fill(0);
                    }
                    if w_idx_at[pc] != usize::MAX {
                        let idx = w_idx_at[pc];
                        cur[idx / 64] |= 1u64 << (idx % 64);
                    }
                    if r_idx_at[pc] != usize::MAX {
                        let idx = r_idx_at[pc];
                        cur[idx / 64] |= 1u64 << (idx % 64);
                    }
                }
            }
        }
        for p in 0..n {
            if !keep_w_waiters[p].is_empty() {
                keep_w_waiters[p].sort_unstable();
                keep_w_waiters[p].dedup();
            }
            if !keep_r_waiters[p].is_empty() {
                keep_r_waiters[p].sort_unstable();
                keep_r_waiters[p].dedup();
            }
            if let Some(sb) = keep_wb[p] {
                if insts[p].mnemonic == "LDGDEPBAR" {
                    let (allowed, _) = token_index_allowed(insts, cfg, p, None);
                    if (allowed & (1u8 << sb)) == 0
                        && !token_inline_exempt_with_waits(insts, cfg, &retained_wait_at, p, sb)
                    {
                        infeasibilities.push(Infeasibility {
                            prod_pc: Some(p as u32),
                            cons_pc: first_w_waiter[p].unwrap_or(0) as u32,
                            required: 1u16 << sb,
                            observed: allowed as u16,
                            reason: "RetainedWaitProducerConflict".into(),
                        });
                        return;
                    }
                }
            }
            if let Some(sb) = keep_rb[p] {
                if insts[p].mnemonic == "UTMACMDFLUSH" {
                    let (allowed, _) = token_index_allowed(insts, cfg, p, None);
                    if (allowed & (1u8 << sb)) == 0
                        && !token_inline_exempt_with_waits(insts, cfg, &retained_wait_at, p, sb)
                    {
                        infeasibilities.push(Infeasibility {
                            prod_pc: Some(p as u32),
                            cons_pc: first_r_waiter[p].unwrap_or(0) as u32,
                            required: 1u16 << sb,
                            observed: allowed as u16,
                            reason: "RetainedWaitProducerConflict".into(),
                        });
                        return;
                    }
                }
            }
        }
    }

    // Stage 2: per-event write-barrier decisions & CFG wait-site calculation.
    let mut needs_wb = vec![false; n];
    let mut wsites = vec![WaitSites::default(); n];
    let mut gsites: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut ldg_pinned_sb: Vec<Option<u8>> = vec![None; n];
    let mut scratch_ids = Vec::new();

    for (i, inst) in insts.iter().enumerate() {
        let pin = pins.at(i);
        let is_noop_sb = sb_value_noop(schema.arch, &inst.mnemonic) && keep_wb[i].is_none();
        let wb_legal = schema
            .control_legality
            .as_ref()
            .is_none_or(|ctl| !ctl.no_wbar.contains(&inst.variant_key));
        if !wb_legal || uses_gsb_or_tmem(inst) || is_noop_sb || inst.guard.is_never() {
            continue;
        }
        if pin.write_bar && in_wb[i] >= 6 {
            continue;
        }

        if inst.flags.contains(InstFlags::IS_TRY_ALLOC) && !inst.guard.is_never() {
            if !pin.write_bar {
                needs_wb[i] = true;
            }
            wsites[i] = find_sites(
                cfg,
                i,
                &[],
                SiteMode::TargetsOnly,
                &touch_pos,
                &write_pos,
                &try_alloc_waiters,
                &drain_pos,
                &[],
                None,
            );
            continue;
        }

        // Every other USETMAXREG (DEALLOC) writes no register, but its register-file resize is ordered too: it sets a
        // write barrier and the next row waits on it, as Python's `barrier_policy` plans for it (S7-exempt). Without
        // this, a reference-free schedule dropped that wait. The site here only places Stage 5's release point. The
        // wait itself is set by a pass just before Stage 6, and that pass refuses when the next row cannot take it.
        if inst.mnemonic == "USETMAXREG" {
            if !pin.write_bar {
                needs_wb[i] = true;
            }
            wsites[i].real = if i + 1 < n { vec![i + 1] } else { Vec::new() };
            continue;
        }

        if inst.mnemonic == "LDGDEPBAR" {
            if !pin.write_bar {
                needs_wb[i] = true;
            }
            let target_sb = token_index_pin(insts, cfg, i)
                .and_then(|v| v.into_iter().find(|&b| b < 6))
                .filter(|&b| ((all_paths_full_drain_after[i] >> b) & 1) != 0);
            ldg_pinned_sb[i] = target_sb;
            let stop_pcs: &[usize] = match target_sb {
                Some(sb) => &depbar_full_pcs[sb as usize],
                None => &[],
            };
            wsites[i] = find_sites(
                cfg,
                i,
                &[],
                SiteMode::TargetsOnly,
                &touch_pos,
                &write_pos,
                &ldg_tok_waiters,
                &ldg_drain_pos,
                stop_pcs,
                Some(&mut gsites[i]),
            );
            continue;
        }

        if inst.flags.contains(InstFlags::S6_TOKEN_PRODUCER) && !inst.guard.is_never() {
            if !pin.write_bar {
                needs_wb[i] = true;
            }
            if inst.mnemonic == "FENCE" && inst.full_sig.contains(".S") {
                wsites[i] = find_sites(
                    cfg,
                    i,
                    &[],
                    SiteMode::TargetsOnly,
                    &touch_pos,
                    &write_pos,
                    &fence_s_waiters,
                    &drain_pos,
                    &[],
                    None,
                );
            } else if inst.mnemonic == "FENCE" && inst.full_sig.contains(".T") {
                wsites[i] = find_sites(
                    cfg,
                    i,
                    &[],
                    SiteMode::TargetsOnly,
                    &touch_pos,
                    &write_pos,
                    &fence_t_waiters,
                    &drain_pos,
                    &[],
                    None,
                );
            } else if inst.flags.contains(InstFlags::DESTLESS_SYNCS_TOKEN) {
                let mut syncs_targets = Vec::new();
                for (pc2, ins2) in insts.iter().enumerate() {
                    if !ins2.guard.is_never() && syncs_init_token_waiter(inst.syncs_init_addr, ins2) {
                        syncs_targets.push(pc2);
                    }
                }
                wsites[i] = find_sites(
                    cfg,
                    i,
                    &[],
                    SiteMode::TargetsOnly,
                    &touch_pos,
                    &write_pos,
                    &syncs_targets,
                    &drain_pos,
                    &[],
                    None,
                );
            }
            continue;
        }

        let is_sb_writer = inst.defs().next().is_some()
            && matches!(
                inst.latency_class,
                LatencyClass::Scoreboard | LatencyClass::AsyncScoreboard
            );
        if keep_wb[i].is_some() && !pin.write_bar {
            needs_wb[i] = true;
        }
        if !is_sb_writer {
            continue;
        }

        let mut def_cells = CellBitSet::default();
        let mut has_u_def = false;
        for d in inst.defs() {
            def_cells.insert(d.cell);
            if matches!(d.cell, CellId::UReg(_) | CellId::UPred(_)) {
                has_u_def = true;
            }
        }
        def_cells.push_dense_ids(&mut scratch_ids);
        let extra_exit: &[usize] = if uniform_exit && has_u_def {
            &exit_pcs
        } else {
            &[]
        };
        let sites = find_sites(
            cfg,
            i,
            &scratch_ids,
            SiteMode::Touch,
            &touch_pos,
            &write_pos,
            extra_exit,
            &drain_pos,
            &[],
            None,
        );

        // `LDC` only allocates a scoreboard when forward-reachable code actually reads/overwrites its def.
        if inst.mnemonic == "LDC" && sites.is_empty() && !pin.write_bar && keep_wb[i].is_none() {
            continue;
        }
        if !pin.write_bar {
            needs_wb[i] = true;
        }
        wsites[i] = sites;
    }

    // Stage 3: Wait-site-checked `ELIDE_W` in forward order so adjacent FIFO chains (`lds0 -> lds1 -> lds2`)
    // merge cleanly while blocking elision past any chain consumer.
    let mut war_risk_cells: Vec<CellBitSet> = vec![CellBitSet::default(); n];
    let mut war_covered_by_own_wb = vec![false; n];
    let mut elided_wb_owner: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut elided_rb_owner: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut elided_r_by_wb_owner: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut elided_w_cover: Vec<Option<Vec<usize>>> = vec![None; n];
    let mut chain_defs: Vec<CellBitSet> = vec![CellBitSet::default(); n];
    let mut chain_async_uses: Vec<CellBitSet> = vec![CellBitSet::default(); n];
    let mut chain_rtrain_srcs: Vec<CellBitSet> = vec![CellBitSet::default(); n];
    let mut chain_war_own_wb = vec![false; n];
    let mut chain_xu_rcover_ok = vec![true; n];

    for (pc, inst) in insts.iter().enumerate() {
        for d in inst.defs() {
            chain_defs[pc].insert(d.cell);
        }
        for u in inst.uses() {
            if !u.port.is_guard() && u.flags.contains(AccessFlags::ASYNC_READ) {
                chain_async_uses[pc].insert(u.cell);
                chain_rtrain_srcs[pc].insert(u.cell);
            }
        }
    }

    // Tentatively mark own-wb WAR candidates before `ELIDE_W`, matching Stage 4's queue rule, so
    // `ELIDE_W` never drops a write_bar that covers a self-WAR unless `j` covers it too.
    let mut self_dest_set: Vec<CellBitSet> = vec![CellBitSet::default(); n];
    for (i, inst) in insts.iter().enumerate() {
        for d in inst.defs() {
            self_dest_set[i].insert(d.cell);
        }
        if sb_value_noop(schema.arch, &inst.mnemonic) || inst.guard.is_never() {
            continue;
        }
        let has_wb_for_self = needs_wb[i] || (pins.at(i).write_bar && ctrls[i].write_bar < 6);
        let mut has_any_war_risk = false;
        for u in inst.uses() {
            if !u.port.is_guard() && u.flags.contains(AccessFlags::ASYNC_READ) {
                let over_possible = future_unres_after[i] || future_defs_after[i].contains(u.cell);
                if over_possible {
                    has_any_war_risk = true;
                    if inst.flags.contains(InstFlags::S5_READB_REQUIRED)
                        || !has_wb_for_self
                        || !is_war_coverable_by_wb(inst)
                        || !self_dest_set[i].contains(u.cell)
                    {
                        war_risk_cells[i].insert(u.cell);
                    }
                }
            }
        }
        if needs_wb[i]
            && has_any_war_risk
            && is_war_coverable_by_wb(inst)
            && !pins.at(i).read_bar
        {
            chain_war_own_wb[i] = true;
            chain_xu_rcover_ok[i] = inst.read_cover_queue != ReadCoverQueue::NarrowXu
                || inst.flags.contains(InstFlags::XU_RCOVER_READER);
        }
    }

    // Precompute whether each block exits directly to any multi-predecessor join block.
    let blk_exits_to_join: Vec<bool> = cfg
        .blocks
        .iter()
        .map(|blk| {
            blk.succs
                .iter()
                .any(|&(s, _)| cfg.blocks.get(s as usize).is_some_and(|b| b.preds.len() > 1))
        })
        .collect();

    let mut elided_req_sites: Vec<Vec<usize>> = (0..n).map(|i| wsites[i].real.clone()).collect();
    let mut chain_len: Vec<usize> = vec![1; n];
    let mut elided_to: Vec<Option<usize>> = vec![None; n];

    for i in 0..n {
        let inst = &insts[i];
        if !needs_wb[i]
            || pins.at(i).write_bar
            || keep_wb[i].is_some()
            || inst.cover_pipe == CoverPipe::None
            || inst.guard.is_never()
            || inst.flags.contains(InstFlags::S6_TOKEN_PRODUCER)
            || inst.mnemonic == "LDGDEPBAR"
            || inst.flags.contains(InstFlags::IS_TRY_ALLOC)
            || !wsites[i].drains.is_empty()
        {
            continue;
        }
        let war_safe_on_elide = !chain_war_own_wb[i]
            || (inst.read_cover_queue != ReadCoverQueue::None
                && (inst.read_cover_queue != ReadCoverQueue::NarrowXu || chain_xu_rcover_ok[i]));
        if !war_safe_on_elide {
            continue;
        }

        let bi = cfg.block_of_pc[i] as usize;
        let blk_end = cfg.blocks[bi].end_pc as usize;
        let same_after = elided_req_sites[i]
            .iter()
            .copied()
            .filter(|&c| cfg.block_of_pc[c] as usize == bi && c > i)
            .min();
        let all_in_block_fwd = elided_req_sites[i]
            .iter()
            .all(|&c| cfg.block_of_pc[c] as usize == bi && c > i);
        let jcap = same_after
            .unwrap_or_else(|| blk_end.saturating_sub(1))
            .min(i + ELIDE_SCAN_LIMIT);
        if i + 1 > jcap {
            continue;
        }

        let exits_to_join = blk_exits_to_join[bi];
        for j in (i + 1)..=jcap {
            let nxt = &insts[j];
            if pins.at(j).wait_mask || is_sb_elide_barrier_break(nxt) {
                break;
            }
            let touches_def = nxt.uses().any(|u| chain_defs[i].contains(u.cell))
                || nxt.defs().any(|d| chain_defs[i].contains(d.cell));
            if touches_def {
                break;
            }
            if chain_war_own_wb[i]
                && !(inst.cover_pipe == CoverPipe::Fp64 && nxt.cover_pipe == CoverPipe::Fp64)
                && nxt.defs().any(|d| chain_async_uses[i].contains(d.cell))
            {
                break;
            }
            if !needs_wb[j]
                || keep_wb[j].is_some()
                || nxt.guard.may_skip()
                || !nxt.cover_pipe.same_queue(&nxt.mnemonic, inst.cover_pipe, &inst.mnemonic)
            {
                continue;
            }
            let nxt_war_cover_ok = !chain_war_own_wb[i]
                || (nxt.read_cover_queue == inst.read_cover_queue
                    && (inst.read_cover_queue != ReadCoverQueue::NarrowXu
                        || nxt.flags.contains(InstFlags::XU_RCOVER_COVERER)));
            if !nxt_war_cover_ok {
                continue;
            }

            let cand_j = wsites[j].all_sorted();
            let case_1 = if !cand_j.is_empty() && !elided_req_sites[i].is_empty() {
                let fu_ok = same_after.is_none_or(|fu| cand_j.iter().any(|&w| j < w && w <= fu));
                let cov_ok = elided_req_sites[i]
                    .iter()
                    .all(|&c| covers(cfg, j, &cand_j, c));
                let join_ok = !exits_to_join
                    || cand_j
                        .iter()
                        .any(|&w| cfg.block_of_pc[w] as usize == bi && w > j);
                let s7_ok = !pins.at(j).stall
                    || elided_req_sites[i].iter().all(|&c| {
                        c <= j
                            || cyc[c] - cyc[j] >= 2
                            || cand_j.iter().any(|&w| {
                                cfg.block_of_pc[w] as usize == bi
                                    && j < w
                                    && w <= c
                                    && cyc[w] - cyc[j] >= 2
                            })
                    });
                fu_ok && cov_ok && join_ok && s7_ok
            } else {
                false
            };

            let case_2 = !case_1
                && j == i + 1
                && chain_len[i] < 4
                && !pins.at(i).stall
                && !pins.at(j).stall
                && !exits_to_join
                && ((elided_req_sites[i].is_empty() && !chain_war_own_wb[i])
                    || (all_in_block_fwd && elided_req_sites[i].iter().all(|&c| c > j)));

            if case_1 || case_2 {
                needs_wb[i] = false;
                elided_wb_owner[j].push(i);
                elided_to[i] = Some(j);
                chain_len[j] = chain_len[j].saturating_add(chain_len[i]);
                let req_i = elided_req_sites[i].clone();
                for &c in &req_i {
                    if !elided_req_sites[j].contains(&c) {
                        elided_req_sites[j].push(c);
                    }
                    if !case_1 && !wsites[j].real.contains(&c) {
                        wsites[j].real.push(c);
                    }
                }
                elided_req_sites[j].sort_unstable();
                if !case_1 {
                    wsites[j].real.sort_unstable();
                }
                let c_defs = chain_defs[i];
                chain_defs[j].union_from(&c_defs);
                let c_uses = chain_async_uses[i];
                chain_async_uses[j].union_from(&c_uses);
                chain_war_own_wb[j] |= chain_war_own_wb[i];
                chain_xu_rcover_ok[j] &= chain_xu_rcover_ok[i];
                break;
            }
        }
    }

    for i in 0..n {
        if let Some(mut owner) = elided_to[i] {
            while let Some(next_owner) = elided_to[owner] {
                owner = next_owner;
            }
            elided_w_cover[i] = Some(wsites[owner].all_sorted());
        }
    }

    // Stage 4: Exact per-path read-barrier decisions and wait-site-checked `rtrain`.
    let mut policy_always_rb = vec![false; n];
    let mut needs_rb = vec![false; n];
    let mut rsites = vec![WaitSites::default(); n];

    for (i, inst) in insts.iter().enumerate() {
        let pin = pins.at(i);
        let rb_legal = schema
            .control_legality
            .as_ref()
            .is_none_or(|ctl| !ctl.no_rbar.contains(&inst.variant_key));
        if !rb_legal || inst.guard.is_never() {
            continue;
        }
        let is_noop_sb = sb_value_noop(schema.arch, &inst.mnemonic) && keep_rb[i].is_none();
        if is_noop_sb {
            continue;
        }
        if pin.read_bar {
            if ctrls[i].read_bar < 6 && !war_risk_cells[i].is_empty() {
                war_risk_cells[i].push_dense_ids(&mut scratch_ids);
                rsites[i] = find_sites(
                    cfg,
                    i,
                    &scratch_ids,
                    SiteMode::Write,
                    &touch_pos,
                    &write_pos,
                    &[],
                    &drain_pos,
                    &[],
                    None,
                );
            }
            continue;
        }

        let always_rb = is_policy_always_rb(inst);
        policy_always_rb[i] = always_rb;
        let kept_rb = keep_rb[i].is_some();

        if !always_rb && !kept_rb && war_risk_cells[i].is_empty() {
            continue;
        }
        if !war_risk_cells[i].is_empty() {
            war_risk_cells[i].push_dense_ids(&mut scratch_ids);
            rsites[i] = find_sites(
                cfg,
                i,
                &scratch_ids,
                SiteMode::Write,
                &touch_pos,
                &write_pos,
                &[],
                &drain_pos,
                &[],
                None,
            );
        } else if always_rb {
            // `policy_always_rb` ops without ASYNC_READ still use any Reg sources for site hints.
            let mut tmp_cells = CellBitSet::default();
            for u in inst.uses() {
                if !u.port.is_guard() {
                    tmp_cells.insert(u.cell);
                }
            }
            tmp_cells.push_dense_ids(&mut scratch_ids);
            if !scratch_ids.is_empty() {
                rsites[i] = find_sites(
                    cfg,
                    i,
                    &scratch_ids,
                    SiteMode::Write,
                    &touch_pos,
                    &write_pos,
                    &[],
                    &drain_pos,
                    &[],
                    None,
                );
            }
        }

        if always_rb || kept_rb {
            needs_rb[i] = true;
            continue;
        }

        if rsites[i].is_empty() && !future_unres_after[i] {
            continue;
        }

        // Sibling `write_bar` cover: only omit read_bar when our own (or elided) write_bar's waits
        // provably cover every path-reachable overwriter and drain.
        let covered_by_wb = if is_war_coverable_by_wb(inst) && rsites[i].drains.is_empty() {
            let has_wb = needs_wb[i] || (pins.at(i).write_bar && ctrls[i].write_bar < 6);
            let wall_opt: Option<Vec<usize>> = if has_wb {
                Some(wsites[i].all_sorted())
            } else {
                elided_w_cover[i].clone()
            };
            wall_opt.is_some_and(|wall| {
                !wall.is_empty()
                    && rsites[i].real.iter().all(|&p| covers(cfg, i, &wall, p))
                    && !(matches!(inst.mnemonic.as_str(), "SYNCS" | "USYNCS")
                        && rsites[i].real.iter().any(|&p| p <= i))
            })
        } else {
            false
        };

        if covered_by_wb {
            war_covered_by_own_wb[i] = true;
        } else {
            needs_rb[i] = true;
        }
    }

    if opts.enable_rtrain {
        for i in (0..n).rev() {
            let inst = &insts[i];
            if !needs_rb[i]
                || pins.at(i).read_bar
                || keep_rb[i].is_some()
                || policy_always_rb[i]
                || inst.guard.is_never()
                || !rsites[i].drains.is_empty()
                || rsites[i].real.is_empty()
                || !matches!(
                    inst.read_cover_queue,
                    ReadCoverQueue::Mioq | ReadCoverQueue::Tmemq | ReadCoverQueue::Fp64
                )
            {
                continue;
            }
            let bi = cfg.block_of_pc[i] as usize;
            let blk_end = cfg.blocks[bi].end_pc as usize;
            let jcap = blk_end.min(i + ELIDE_SCAN_LIMIT);
            for j in (i + 1)..jcap {
                let nxt = &insts[j];
                if pins.at(j).wait_mask || is_sb_elide_barrier_break(nxt) {
                    break;
                }
                if nxt.defs().any(|d| chain_rtrain_srcs[i].contains(d.cell)) {
                    break;
                }
                if nxt.read_cover_queue != inst.read_cover_queue || nxt.guard.may_skip() {
                    continue;
                }

                // Case A (zero extra false-dep / stall cost): `j`'s existing `read_bar` (not for Fp64)
                // or `write_bar` waits already cover every overwriter of `i` in `j`'s block without S7 violations.
                let j_wb_sites = needs_wb[j].then(|| wsites[j].all_sorted());
                let j_rb_sites = (inst.read_cover_queue != ReadCoverQueue::Fp64 && needs_rb[j])
                    .then(|| rsites[j].all_sorted());

                // Python's verifier credits the cover only while `j`'s event is fresh: past a block start its walk
                // may have widened, and a joined event covers nothing (verify_barriers.py `_cfg_retire`). Its
                // generator then puts the read barrier back when its lint finds S4 war-nosb (barriers.py:1453),
                // which this allocator cannot ask, so `j` must be waited before the reference's block ends. That
                // block also ends at a WARPSYNC or a BREAK (`barrier_rules.BOUNDARY_ROOTS`), which this CFG does
                // not split at (sm_103a 442, sm_90a 3202, sm_100a 3392).
                let no_ref_block_end = |from: usize, to: usize| {
                    ((from + 1)..to).all(|r| !matches!(insts[r].mnemonic.as_str(), "WARPSYNC" | "BREAK"))
                };
                let fresh_wait = |j_sites: &[usize]| -> Option<usize> {
                    let w = j_sites.iter().copied().find(|&w| w > j && cfg.block_of_pc[w] == cfg.block_of_pc[j])?;
                    no_ref_block_end(j, w).then_some(w)
                };
                let covered_by = |j_sites: &[usize]| -> bool {
                    let Some(first_wait) = fresh_wait(j_sites) else {
                        return false;
                    };
                    rsites[i].real.iter().all(|&p| {
                        // An overwriter in this block between `i` and that wait would issue before it.
                        (cfg.block_of_pc[p] as usize != bi || p < i || first_wait <= p)
                            && covers(cfg, j, j_sites, p)
                            && (!pins.at(j).stall
                                || p <= j
                                || cyc[p] - cyc[j] >= 2
                                || j_sites.iter().any(|&w| {
                                    cfg.block_of_pc[w] as usize == bi && j < w && w <= p && cyc[w] - cyc[j] >= 2
                                }))
                    })
                };

                let by_rb = j_rb_sites.as_deref().is_some_and(covered_by);
                let by_wb = !by_rb && j_wb_sites.as_deref().is_some_and(covered_by);

                // Case B: consecutive same-queue store/load train sharing `j`'s `read_bar` before any overwriter,
                // S7-safe on pinned stalls, and keeping any added early-wait gap tight so we do not stall `j` prematurely.
                let case_b = !by_rb
                    && !by_wb
                    && inst.read_cover_queue != ReadCoverQueue::Fp64
                    && needs_rb[j]
                    && !pins.at(j).read_bar
                    && rsites[j].drains.is_empty()
                    && !rsites[j].real.is_empty()
                    && j.saturating_sub(i) <= RTRAIN_NEAR_GAP
                    && rsites[i].real.iter().all(|&p| {
                        (cfg.block_of_pc[p] as usize == bi && p > j)
                            && no_ref_block_end(j, p)
                            && (!pins.at(j).stall || cyc[p] - cyc[j] >= 2)
                            && rsites[j].real[0].saturating_sub(p) <= RTRAIN_NEAR_GAP
                    });

                if by_rb || by_wb || case_b {
                    needs_rb[i] = false;
                    if by_wb {
                        elided_r_by_wb_owner[j].push(i);
                    } else {
                        elided_rb_owner[j].push(i);
                    }
                    let c_srcs = chain_rtrain_srcs[i];
                    chain_rtrain_srcs[j].union_from(&c_srcs);
                    if case_b {
                        let extra = rsites[i].real.clone();
                        for p in extra {
                            if !rsites[j].real.contains(&p) {
                                rsites[j].real.push(p);
                            }
                        }
                        rsites[j].real.sort_unstable();
                    }
                    break;
                }
            }
        }
    }

    // Merge retained-wait waiters & kept setters before clearing mutable fields and running Stage 5.
    for p in 0..n {
        if !keep_w_waiters[p].is_empty() {
            wsites[p].real.extend_from_slice(&keep_w_waiters[p]);
            wsites[p].real.sort_unstable();
            wsites[p].real.dedup();
        }
        if !keep_r_waiters[p].is_empty() {
            rsites[p].real.extend_from_slice(&keep_r_waiters[p]);
            rsites[p].real.sort_unstable();
            rsites[p].real.dedup();
        }
        let mut km = 0u8;
        if let Some(sb) = keep_wb[p] {
            km |= 1u8 << sb;
        }
        if let Some(sb) = keep_rb[p] {
            km |= 1u8 << sb;
        }
        if km != 0 {
            if pinned_set_at[p] == 0 {
                pin_set_pcs.push(p);
            }
            pinned_set_at[p] |= km;
        }
    }
    if keep_sbs != 0 {
        pin_set_pcs.sort_unstable();
        pin_set_pcs.dedup();
    }
    let rb_from_input: Vec<bool> = (0..n).map(|p| pins.at(p).read_bar || keep_rb[p].is_some()).collect();

    // Clear mutable barrier/wait fields on unpinned rows before linear SB index allocation.
    for i in 0..n {
        let pin = pins.at(i);
        if !pin.write_bar {
            ctrls[i].write_bar = 7;
        }
        if !pin.read_bar {
            ctrls[i].read_bar = 7;
        }
        ctrls[i].wait_mask = retained_wait_at[i];
    }

    // Stage 5: Liveness-, release-, latency-class-, and policy-aware SB0..SB5 allocator.
    let mut state: [Option<LiveSlot>; 6] = Default::default();
    let mut live_evs: [Vec<(usize, EvKind, bool, u32, Option<usize>)>; 6] = Default::default();
    let mut nsite: [Option<usize>; 6] = [None; 6];
    let mut esites: [Vec<usize>; 6] = Default::default();
    let mut shadow: [isize; 6] = [-1; 6];
    let mut reserved_mask: u8 = depbar_sbs | pinned_sbs | keep_sbs;
    let mut rel_at: Vec<Vec<(u8, usize)>> = vec![Vec::new(); n];
    let mut ev_n: usize = 0;
    let mut last_w: (isize, Option<u8>) = (-9, None);
    let mut last_r: (isize, Option<u8>) = (-9, None);

    let s7_reach_lt2 = |start_pc: usize| -> (u8, Vec<usize>) {
        if start_pc >= n
            || insts[start_pc].mnemonic == "USETMAXREG"
            || pin_stall_lb[start_pc] >= 2
        {
            return (0, Vec::new());
        }
        let mut hot_waits: u8 = 0;
        let mut hot_pcs: Vec<usize> = Vec::new();
        let mut queue: VecDeque<(usize, u8)> = VecDeque::new();
        let mut best_elapsed: HashMap<usize, u8> = HashMap::new();
        let push_succs = |pc: usize,
                          elapsed: u8,
                          queue: &mut VecDeque<(usize, u8)>,
                          best_elapsed: &mut HashMap<usize, u8>| {
            let bi = cfg.block_of_pc[pc] as usize;
            let blk = &cfg.blocks[bi];
            if pc + 1 < (blk.end_pc as usize) {
                let np = pc + 1;
                if elapsed < best_elapsed.get(&np).copied().unwrap_or(u8::MAX) {
                    best_elapsed.insert(np, elapsed);
                    queue.push_back((np, elapsed));
                }
            } else {
                for &(succ, _) in &blk.succs {
                    let sb = &cfg.blocks[succ as usize];
                    if sb.start_pc < sb.end_pc {
                        let np = sb.start_pc as usize;
                        if elapsed < best_elapsed.get(&np).copied().unwrap_or(u8::MAX) {
                            best_elapsed.insert(np, elapsed);
                            queue.push_back((np, elapsed));
                        }
                    }
                }
            }
        };
        push_succs(start_pc, pin_stall_lb[start_pc], &mut queue, &mut best_elapsed);
        while let Some((cur_pc, elapsed)) = queue.pop_front() {
            if elapsed >= 2 || elapsed > best_elapsed.get(&cur_pc).copied().unwrap_or(u8::MAX) {
                continue;
            }
            hot_waits |= retained_wait_at[cur_pc];
            if !hot_pcs.contains(&cur_pc) {
                hot_pcs.push(cur_pc);
            }
            let next_elapsed = elapsed.saturating_add(pin_stall_lb[cur_pc]);
            if next_elapsed < 2 {
                push_succs(cur_pc, next_elapsed, &mut queue, &mut best_elapsed);
            }
        }
        (hot_waits, hot_pcs)
    };

    let release_of = |i: usize, sites_all: &[usize]| -> Option<usize> {
        if let Some(m) = sites_all.iter().copied().filter(|&p| p > i).min() {
            return Some(m);
        }
        if !sites_all.is_empty() {
            let bi = cfg.block_of_pc[i] as usize;
            return Some(loop_end[bi].unwrap_or(n - 1));
        }
        None
    };

    for i in 0..n {
        for &(b, ev_id) in &rel_at[i] {
            let bu = b as usize;
            if state[bu].as_ref().is_some_and(|s| s.ev_id == ev_id) {
                state[bu] = None;
                live_evs[bu].clear();
                nsite[bu] = None;
                esites[bu].clear();
            }
        }
        if inst_is_unres[i] {
            for b in 0..6usize {
                state[b] = None;
                live_evs[b].clear();
                nsite[b] = None;
                esites[b].clear();
            }
        }

        let pin = pins.at(i);

        // Precompute pinned SBs inside wait window and DEPBAR-held SBs once per instruction.
        let alloc_one = |i: usize,
                         kind: EvKind,
                         sites: &WaitSites,
                         group: &[usize],
                         sib: Option<u8>,
                         force: Option<u8>,
                         ctrls_ref: &[CtrlWord],
                         state: &mut [Option<LiveSlot>; 6],
                         live_evs: &mut [Vec<(usize, EvKind, bool, u32, Option<usize>)>; 6],
                         nsite: &mut [Option<usize>; 6],
                         esites: &mut [Vec<usize>; 6],
                         shadow: &mut [isize; 6],
                         reserved_mask: &mut u8,
                         rel_at: &mut [Vec<(u8, usize)>],
                         ev_n: &mut usize,
                         last_alloc: &mut (isize, Option<u8>)|
         -> u8 {
            let inst = &insts[i];
            let is_slow = kind == EvKind::W && is_slow_write_root(&inst.mnemonic);
            let lat = event_latency(kind, inst);

            let mut sites_all = sites.all_sorted();
            let real_only = &sites.real;
            if !group.is_empty() {
                sites_all.extend_from_slice(group);
                sites_all.sort_unstable();
                sites_all.dedup();
            }
            let rel = release_of(i, &sites_all);
            let my_site = real_only.iter().copied().filter(|&p| p > i).min();
            let dl = sites_all.iter().copied().filter(|&p| p > i).max().unwrap_or(i);
            let wait_dl = rel.map_or(n.saturating_sub(1), |r| dl.max(r));

            let mut avoid_mask: u8 = 0;
            let lo_pin = pin_set_pcs.partition_point(|&p| p <= i);
            let hi_pin = pin_set_pcs.partition_point(|&p| p <= dl);
            for &p in &pin_set_pcs[lo_pin..hi_pin] {
                avoid_mask |= pinned_set_at[p];
            }
            let mut wait_avoid_mask: u8 = 0;
            let lo_w = retained_wait_pcs.partition_point(|&p| p <= i);
            let hi_w = retained_wait_pcs.partition_point(|&p| p <= wait_dl);
            for &p in &retained_wait_pcs[lo_w..hi_w] {
                wait_avoid_mask |= retained_wait_at[p];
            }
            let hold_mask = depbar_may_reach_sb[i];
            let (hot_waits, hot_pcs) = if !inst.guard.is_never() {
                s7_reach_lt2(i)
            } else {
                (0, Vec::new())
            };

            let s7_clean = |x: u8, st_ref: &[Option<LiveSlot>; 6], es_ref: &[Vec<usize>; 6]| -> bool {
                if ((hot_waits >> x) & 1) != 0 {
                    return false;
                }
                let xu = x as usize;
                let Some(ref slot) = st_ref[xu] else {
                    return true;
                };
                if !pins.at(slot.set_pos).stall && !pins.at(i).stall {
                    return true;
                }
                if sites_all.contains(&i)
                    && insts[slot.set_pos].mnemonic != "USETMAXREG"
                    && s7_reach_lt2(slot.set_pos).1.contains(&i)
                {
                    return false;
                }
                !es_ref[xu].iter().any(|&p| hot_pcs.contains(&p))
            };

            let mclass_pick = |cands: &[u8], st_ref: &[Option<LiveSlot>; 6], lev_ref: &[Vec<(usize, EvKind, bool, u32, Option<usize>)>; 6]| -> u8 {
                let dj = sites_all.iter().copied().filter(|&p| p > i).min();
                let mut best_b = cands[0];
                let mut best_key = (u64::MAX, u8::MAX, u8::MAX);
                for &x in cands {
                    let xu = x as usize;
                    let mut cost: u64 = 0;
                    if opts.enable_mclass {
                        for &(r0, _k0, _s0, l0, d0) in &lev_ref[xu] {
                            if let Some(dj_pc) = dj {
                                if d0.is_none_or(|d| d > dj_pc) {
                                    let elapsed = cyc[dj_pc].saturating_sub(cyc[r0]);
                                    if l0 > elapsed {
                                        let rem = l0 - elapsed;
                                        let add = if let Some(d0_pc) = d0 {
                                            rem.min(cyc[d0_pc].saturating_sub(cyc[dj_pc]))
                                        } else {
                                            rem
                                        };
                                        cost += add as u64;
                                    }
                                }
                            }
                            if let Some(d0_pc) = d0 {
                                if d0_pc > i && dj.is_none_or(|d| d0_pc < d) {
                                    let elapsed = cyc[d0_pc].saturating_sub(cyc[i]);
                                    if lat > elapsed {
                                        let rem = lat - elapsed;
                                        let add = if let Some(dj_pc) = dj {
                                            rem.min(cyc[dj_pc].saturating_sub(cyc[d0_pc]))
                                        } else {
                                            rem
                                        };
                                        cost += add as u64;
                                    }
                                }
                            }
                        }
                    }
                    let slot = st_ref[xu].as_ref().expect("live victim slot");
                    let rank: u8 = if slot.kind == kind && insts[slot.set_pos].mnemonic == inst.mnemonic {
                        0
                    } else if slot.kind == kind {
                        1
                    } else {
                        2
                    };
                    let key = (cost, rank, x);
                    if key < best_key {
                        best_key = key;
                        best_b = x;
                    }
                }
                best_b
            };

            let mut chosen: Option<u8> = None;
            let mut merged = false;

            if let Some(fb) = force {
                chosen = Some(fb);
                merged = state[fb as usize].is_some();
            } else if kind == EvKind::W && my_site.is_some() {
                // `merge_site`: ride a live write SB sharing the exact next forward site and same slow/fast class.
                let ms = my_site.unwrap();
                let mut best_pos = None;
                for x in 0..6u8 {
                    let xu = x as usize;
                    if Some(x) == sib
                        || ((avoid_mask | hold_mask | wait_avoid_mask) >> x) & 1 != 0
                        || nsite[xu] != Some(ms)
                    {
                        continue;
                    }
                    if let Some(ref slot) = state[xu] {
                        if slot.kind == EvKind::W
                            && slot.is_slow == is_slow
                            && s7_clean(x, state, esites)
                            && best_pos.is_none_or(|(p, _)| slot.set_pos > p)
                        {
                            best_pos = Some((slot.set_pos, x));
                        }
                    }
                }
                if let Some((_, x)) = best_pos {
                    chosen = Some(x);
                    merged = true;
                }
            }

            if chosen.is_none() && force.is_none() && opts.enable_ltrain && is_slow {
                // `ltrain` / `ltrain2`: share an index holding only same-block slow loads when wait is far away.
                let bi = cfg.block_of_pc[i];
                let mut best_pos = None;
                for x in 0..6u8 {
                    let xu = x as usize;
                    if Some(x) == sib || ((avoid_mask | hold_mask | wait_avoid_mask) >> x) & 1 != 0 {
                        continue;
                    }
                    let Some(ref slot) = state[xu] else {
                        continue;
                    };
                    if cfg.block_of_pc[slot.set_pos] != bi
                        || live_evs[xu].is_empty()
                        || !live_evs[xu].iter().all(|&(_, k0, s0, _, _)| k0 == EvKind::W && s0)
                    {
                        continue;
                    }
                    let far_ok = match (nsite[xu], my_site) {
                        (None, None) => true,
                        (Some(a), Some(b)) => {
                            let gap = cyc[a.min(b)].saturating_sub(cyc[i]);
                            gap >= LTRAIN_MIN_CYCLES
                                || (i.saturating_sub(slot.set_pos) <= LTRAIN2_GAP_ROWS
                                    && gap >= LTRAIN2_MIN_CYCLES)
                        }
                        (Some(a), None) | (None, Some(a)) => {
                            let gap = cyc[a].saturating_sub(cyc[i]);
                            gap >= LTRAIN_MIN_CYCLES
                                || (i.saturating_sub(slot.set_pos) <= LTRAIN2_GAP_ROWS
                                    && gap >= LTRAIN2_MIN_CYCLES)
                        }
                    };
                    if far_ok && s7_clean(x, state, esites) && best_pos.is_none_or(|(p, _)| slot.set_pos > p) {
                        best_pos = Some((slot.set_pos, x));
                    }
                }
                if let Some((_, x)) = best_pos {
                    chosen = Some(x);
                    merged = true;
                }
            }

            if chosen.is_none() {
                let free: Vec<u8> = (0..6u8)
                    .filter(|&x| state[x as usize].is_none() && Some(x) != sib)
                    .collect();

                if !free.is_empty() {
                    let all_free_avoid = free.iter().all(|&x| ((avoid_mask >> x) & 1) != 0);
                    let all_free_hold = !all_free_avoid
                        && hold_mask != 0
                        && free.iter().all(|&x| ((hold_mask >> x) & 1) != 0);
                    if all_free_avoid {
                        let clean: Vec<u8> = (0..6u8)
                            .filter(|&x| {
                                Some(x) != sib
                                    && state[x as usize].is_some()
                                    && ((avoid_mask >> x) & 1) == 0
                            })
                            .collect();
                        if !clean.is_empty() {
                            let off_h: Vec<u8> = clean
                                .iter()
                                .copied()
                                .filter(|&x| ((hold_mask >> x) & 1) == 0)
                                .collect();
                            let pool = if !off_h.is_empty() { off_h } else { clean };
                            let s7p: Vec<u8> = pool
                                .iter()
                                .copied()
                                .filter(|&x| s7_clean(x, state, esites))
                                .collect();
                            let s7_pool = if !s7p.is_empty() { s7p } else { pool };
                            let off_w: Vec<u8> = s7_pool
                                .iter()
                                .copied()
                                .filter(|&x| ((wait_avoid_mask >> x) & 1) == 0)
                                .collect();
                            let pick_pool = if !off_w.is_empty() { &off_w } else { &s7_pool };
                            chosen = Some(mclass_pick(pick_pool, state, live_evs));
                            merged = true;
                        }
                    } else if all_free_hold {
                        let clean: Vec<u8> = (0..6u8)
                            .filter(|&x| {
                                Some(x) != sib
                                    && state[x as usize].is_some()
                                    && (((avoid_mask | hold_mask) >> x) & 1) == 0
                            })
                            .collect();
                        if !clean.is_empty() {
                            let s7p: Vec<u8> = clean
                                .iter()
                                .copied()
                                .filter(|&x| s7_clean(x, state, esites))
                                .collect();
                            let s7_pool = if !s7p.is_empty() { s7p } else { clean };
                            let off_w: Vec<u8> = s7_pool
                                .iter()
                                .copied()
                                .filter(|&x| ((wait_avoid_mask >> x) & 1) == 0)
                                .collect();
                            let pick_pool = if !off_w.is_empty() { &off_w } else { &s7_pool };
                            chosen = Some(mclass_pick(pick_pool, state, live_evs));
                            merged = true;
                        }
                    }

                    if chosen.is_none() {
                        let narrow = |cur: Vec<u8>, pred: &dyn Fn(u8) -> bool| -> Vec<u8> {
                            let next: Vec<u8> = cur.iter().copied().filter(|&x| pred(x)).collect();
                            if next.is_empty() {
                                cur
                            } else {
                                next
                            }
                        };
                        let mut usable = free;
                        usable = narrow(usable, &|x| ((avoid_mask >> x) & 1) == 0);
                        usable = narrow(usable, &|x| ((hold_mask >> x) & 1) == 0);
                        usable = narrow(usable, &|x| ((hot_waits >> x) & 1) == 0);
                        usable = narrow(usable, &|x| ((wait_avoid_mask >> x) & 1) == 0);
                        usable = narrow(usable, &|x| ((*reserved_mask >> x) & 1) == 0);

                        // `carry`: avoid SBs armed between the innermost loop head and a carried wait site.
                        if opts.enable_carry {
                            if let Some(hi_c) = sites_all.iter().copied().filter(|&p| p <= i).max() {
                                let lo_c = loop_start[cfg.block_of_pc[hi_c] as usize].unwrap_or(hi_c);
                                let mut used_c: u8 = 0;
                                for k in lo_c..=hi_c {
                                    if ctrls_ref[k].write_bar < 6 {
                                        used_c |= 1u8 << ctrls_ref[k].write_bar;
                                    }
                                    if ctrls_ref[k].read_bar < 6 {
                                        used_c |= 1u8 << ctrls_ref[k].read_bar;
                                    }
                                }
                                usable = narrow(usable, &|x| ((used_c >> x) & 1) == 0);
                            }
                        }
                        usable = narrow(usable, &|x| shadow[x as usize] <= i as isize);

                        let mut b = usable[0];
                        if let (lp, Some(li)) = *last_alloc {
                            if (i as isize - lp) <= 3 {
                                let rot = (li + 1) % 6;
                                if usable.contains(&rot) {
                                    b = rot;
                                }
                            }
                        }
                        chosen = Some(b);
                        merged = false;
                        *last_alloc = (i as isize, Some(b));
                    }
                } else {
                    // Pressure merge over live SBs (`!= sib`).
                    let all_live: Vec<u8> = (0..6u8).filter(|&x| Some(x) != sib).collect();
                    let off_a: Vec<u8> = all_live
                        .iter()
                        .copied()
                        .filter(|&x| ((avoid_mask >> x) & 1) == 0)
                        .collect();
                    let pool1 = if !off_a.is_empty() { off_a } else { all_live };
                    let off_h: Vec<u8> = pool1
                        .iter()
                        .copied()
                        .filter(|&x| ((hold_mask >> x) & 1) == 0)
                        .collect();
                    let pool2 = if !off_h.is_empty() { off_h } else { pool1 };
                    let s7p: Vec<u8> = pool2
                        .iter()
                        .copied()
                        .filter(|&x| s7_clean(x, state, esites))
                        .collect();
                    let pool3 = if !s7p.is_empty() { s7p } else { pool2 };
                    let off_w: Vec<u8> = pool3
                        .iter()
                        .copied()
                        .filter(|&x| ((wait_avoid_mask >> x) & 1) == 0)
                        .collect();
                    let pool4 = if !off_w.is_empty() { &off_w } else { &pool3 };
                    chosen = Some(mclass_pick(pool4, state, live_evs));
                    merged = true;
                }
            }

            let b = chosen.unwrap_or(0);
            let bu = b as usize;
            let new_rel = if merged {
                let old = state[bu].as_ref().and_then(|s| s.release);
                match (old, rel) {
                    (Some(o), Some(r)) => Some(o.min(r)),
                    (Some(o), None) => Some(o),
                    (None, Some(r)) => Some(r),
                    (None, None) => None,
                }
            } else {
                live_evs[bu].clear();
                nsite[bu] = None;
                esites[bu].clear();
                rel
            };

            nsite[bu] = match (nsite[bu], my_site) {
                (Some(a), Some(c)) => Some(a.min(c)),
                (Some(a), None) => Some(a),
                (None, Some(c)) => Some(c),
                (None, None) => None,
            };
            for &p in real_only {
                if !esites[bu].contains(&p) {
                    esites[bu].push(p);
                }
            }
            let max_site_shadow = sites_all
                .iter()
                .copied()
                .chain(new_rel.into_iter())
                .max()
                .unwrap_or(i) as isize;
            if merged {
                shadow[bu] = shadow[bu].max(max_site_shadow);
            } else {
                shadow[bu] = max_site_shadow;
            }
            if !group.is_empty() {
                *reserved_mask |= 1u8 << b;
            }

            let eid = *ev_n;
            *ev_n += 1;
            let first_fwd = sites_all.iter().copied().filter(|&p| p > i).min();
            live_evs[bu].push((i, kind, is_slow, lat, first_fwd));
            state[bu] = Some(LiveSlot {
                ev_id: eid,
                set_pos: i,
                release: new_rel,
                kind,
                is_slow,
            });
            if let Some(r_pc) = new_rel {
                if r_pc > i && r_pc < rel_at.len() {
                    rel_at[r_pc].push((b, eid));
                }
            }
            b
        };

        if pin.write_bar {
            if ctrls[i].write_bar < 6 {
                let fb = ctrls[i].write_bar;
                let pin_sites = WaitSites {
                    real: wsites[i].real.clone(),
                    drains: wsites[i].drains.clone(),
                };
                alloc_one(
                    i,
                    EvKind::W,
                    &pin_sites,
                    &gsites[i],
                    None,
                    Some(fb),
                    ctrls,
                    &mut state,
                    &mut live_evs,
                    &mut nsite,
                    &mut esites,
                    &mut shadow,
                    &mut reserved_mask,
                    &mut rel_at,
                    &mut ev_n,
                    &mut last_w,
                );
            }
        } else if needs_wb[i] {
            let force = keep_wb[i].or_else(|| {
                (insts[i].mnemonic == "LDGDEPBAR")
                    .then(|| {
                        ldg_pinned_sb[i].or_else(|| {
                            token_index_pin(insts, cfg, i)
                                .and_then(|v| v.into_iter().find(|&b| b < 6))
                                .or_else(|| {
                                    (depbar_sbs != 0).then_some(depbar_sbs.trailing_zeros() as u8)
                                })
                        })
                    })
                    .flatten()
            });
            let wb = alloc_one(
                i,
                EvKind::W,
                &wsites[i],
                &gsites[i],
                None,
                force,
                ctrls,
                &mut state,
                &mut live_evs,
                &mut nsite,
                &mut esites,
                &mut shadow,
                &mut reserved_mask,
                &mut rel_at,
                &mut ev_n,
                &mut last_w,
            );
            ctrls[i].write_bar = wb;
        }

        let sib = (ctrls[i].write_bar < 6).then_some(ctrls[i].write_bar);
        if pin.read_bar {
            if ctrls[i].read_bar < 6 {
                let fb = ctrls[i].read_bar;
                alloc_one(
                    i,
                    EvKind::R,
                    &rsites[i],
                    &[],
                    sib,
                    Some(fb),
                    ctrls,
                    &mut state,
                    &mut live_evs,
                    &mut nsite,
                    &mut esites,
                    &mut shadow,
                    &mut reserved_mask,
                    &mut rel_at,
                    &mut ev_n,
                    &mut last_r,
                );
            }
        } else if needs_rb[i] {
            let force = keep_rb[i].or_else(|| {
                (insts[i].mnemonic == "UTMACMDFLUSH")
                    .then(|| {
                        token_index_pin(insts, cfg, i)
                            .and_then(|v| v.into_iter().find(|&b| b < 6))
                            .or_else(|| {
                                (depbar_sbs != 0).then_some(depbar_sbs.trailing_zeros() as u8)
                            })
                    })
                    .flatten()
            });
            let rb = alloc_one(
                i,
                EvKind::R,
                &rsites[i],
                &[],
                sib,
                force,
                ctrls,
                &mut state,
                &mut live_evs,
                &mut nsite,
                &mut esites,
                &mut shadow,
                &mut reserved_mask,
                &mut rel_at,
                &mut ev_n,
                &mut last_r,
            );
            ctrls[i].read_bar = rb;
        }
    }

    // Flatten transitive elision chains forward (`pc1 -> pc2 -> pc3`) onto the surviving barrier owner.
    let mut covered_w_pcs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for owner in 0..n {
        let children = elided_wb_owner[owner].clone();
        for child in children {
            covered_w_pcs[owner].push(child);
            if !covered_w_pcs[child].is_empty() {
                let sub = std::mem::take(&mut covered_w_pcs[child]);
                covered_w_pcs[owner].extend(sub);
            }
        }
    }
    let mut covered_r_pcs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for owner in 0..n {
        let children = elided_rb_owner[owner].clone();
        for child in children {
            covered_r_pcs[owner].push(child);
            if !covered_r_pcs[child].is_empty() {
                let sub = std::mem::take(&mut covered_r_pcs[child]);
                covered_r_pcs[owner].extend(sub);
            }
        }
    }
    let mut covered_r_by_wb_pcs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for owner in 0..n {
        for &child in &elided_r_by_wb_owner[owner] {
            covered_r_by_wb_pcs[owner].push(child);
            for &sub in &covered_r_pcs[child] {
                covered_r_by_wb_pcs[owner].push(sub);
            }
        }
    }

    let words_fallback: Vec<u128> = insts.iter().map(|ins| ins.raw).collect();

    // Snapshot initial waits that may never be pruned (unified with Stage 5 retained input waits).
    let mut initial_keep_mask = retained_wait_at;
    let mut try_alloc_join_wait_mask = vec![0u8; n];

    // The wait that orders a USETMAXREG's register-file resize (Stage 2 gives it its write barrier) goes on the next
    // row here, before Stage 6 learns which writes each wait drains, and the keep mask shields it from Stage 7, as
    // Python plans it before pruning stale waits. Set after pruning, it left a stale wait on a later row whose index
    // Stage 5 had handed on at the release. A bit the next row already carries is one Stage 5 retained, so it is in
    // the keep mask already. A next row that cannot take the bit (its wait mask pinned without
    // `allow_pinned_wait_add`, a variant that takes no wait, or no legal stall with the bit) refuses the schedule, as
    // Stage 6 refuses a wait it cannot place.
    for next in 1..n {
        let (setter, wb) = (next - 1, ctrls[next - 1].write_bar);
        if wb >= 6
            || insts[setter].mnemonic != "USETMAXREG"
            || insts[setter].flags.contains(InstFlags::IS_TRY_ALLOC)
            || insts[setter].guard.is_never()
            || (ctrls[next].wait_mask >> wb) & 1 != 0
        {
            continue;
        }
        let pin = pins.at(next);
        let may_take = (!pin.wait_mask || pins.allow_pinned_wait_add)
            && slot_ctrl_legal_with_wait(
                schema,
                &insts[next],
                words_fallback[next],
                ctrls[next],
                1u8 << wb,
                pin.stall,
                pin.yield_bit,
                pin.reuse_mask || opts.keep_unpinned_reuse,
            );
        if may_take {
            ctrls[next].wait_mask |= 1u8 << wb;
            initial_keep_mask[next] |= 1u8 << wb;
        } else {
            infeasibilities.push(Infeasibility {
                prod_pc: Some(setter as u32),
                cons_pc: next as u32,
                required: 1u16 << wb,
                observed: ctrls[next].wait_mask as u16,
                reason: "NoWaitLegalSlot".into(),
            });
        }
    }

    // Stage 6: Sound CFG forward wait emission with fresh-converged `block_out` per outer wait-addition round
    // and per-bit independent S7/legality-aware wait placement.
    let mut final_infeas = None;
    for _outer in 0..wait_emission_rounds() {
        // Compute exact dataflow fixpoint for the current `ctrls` before emitting any new waits.
        let mut block_out = vec![SbFlowState::default(); num_blocks];
        // Like the other walks here: enough passes for a fact to cross every block, and one to confirm.
        let mut settled = false;
        for _fp in 0..(64 + num_blocks) {
            let mut fp_change = false;
            for &bi in &cfg.rpo {
                let b_idx = bi as usize;
                let blk = &cfg.blocks[b_idx];
                let mut st = SbFlowState::default();
                for &(pred, _) in &blk.preds {
                    st.union_from(&block_out[pred as usize]);
                }
                if bi == 0 || cfg.entries.contains(&bi) || blk.preds.is_empty() {
                    st.reached = true;
                    st.ldg_counted_mask = 0;
                }
                for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
                    for sb in 0..6usize {
                        if (ctrls[pc].wait_mask >> sb) & 1 != 0 {
                            st.drain(sb);
                        }
                    }
                    let drain_m = depbar_drains_mask(&insts[pc]);
                    if drain_m != 0 {
                        for sb in 0..6usize {
                            if ((drain_m >> sb) & 1) != 0 {
                                st.drain(sb);
                            }
                        }
                    }
                    step_arm_sb(
                        pc,
                        &insts[pc],
                        ctrls[pc],
                        &rb_from_input,
                        &war_covered_by_own_wb,
                        &needs_rb,
                        &covered_w_pcs,
                        &covered_r_pcs,
                        &covered_r_by_wb_pcs,
                        insts,
                        &mut st,
                    );
                }
                if st != block_out[b_idx] {
                    block_out[b_idx] = st;
                    fp_change = true;
                }
            }
            if !fp_change {
                settled = true;
                break;
            }
        }
        // A flow stopped early has not yet carried every live write or token to the rows that need its wait.
        if !settled {
            final_infeas = Some(vec![flow_not_settled("Stage 6 wait flow")]);
            break;
        }

        // Sweep blocks once, emitting missing wait bits per bit cleanly and immediately draining `st`.
        let mut added_wait = false;
        let mut round_infeas = Vec::new();
        for &bi in &cfg.rpo {
            let b_idx = bi as usize;
            let blk = &cfg.blocks[b_idx];
            let mut st = SbFlowState::default();
            for &(pred, _) in &blk.preds {
                st.union_from(&block_out[pred as usize]);
            }
            if bi == 0 || cfg.entries.contains(&bi) || blk.preds.is_empty() {
                st.reached = true;
                st.ldg_counted_mask = 0;
            }
            let start = blk.start_pc as usize;
            let end = blk.end_pc as usize;

            for pc in start..end {
                let inst = &insts[pc];
                // Match sass-verify execution order: unguarded full DEPBAR operand drains clear `st`
                // (including `try_alloc_sbs` and `unpaired_ldg_sbs`) before need checks run (the reported case the reported case).
                let drain_m = depbar_drains_mask(inst);
                if drain_m != 0 {
                    for sb in 0..6usize {
                        if ((drain_m >> sb) & 1) != 0 {
                            st.drain(sb);
                        }
                    }
                }
                let need_wait = step_need_wait(
                    inst,
                    &st,
                    uniform_exit,
                    all_paths_full_drain_after[pc],
                    some_path_full_drain_after[pc],
                    inst_is_unres[pc],
                );
                let try_alloc_join_drain = if blk_exits_to_join[b_idx]
                    && pc + 1 == end
                    && st.try_alloc_sbs != 0
                    && !is_try_alloc_drain_consumer(inst, inst_is_unres[pc])
                {
                    st.try_alloc_sbs
                } else {
                    0
                };
                let unwaited = need_wait & !ctrls[pc].wait_mask;
                if unwaited != 0 {
                    for sb in 0..6u8 {
                        let bit = 1u8 << sb;
                        if (unwaited & bit) == 0 {
                            continue;
                        }
                        let find_in_range = |lo: usize, hi: usize| -> Option<usize> {
                            let last_setter = (lo..hi).rev().find(|&p| {
                                !insts[p].guard.is_never()
                                    && (ctrls[p].write_bar == sb || ctrls[p].read_bar == sb)
                            });
                            let min_wait_pc = last_setter.map_or(lo, |p| p + 1);
                            let is_s7_ok = |cand_pc: usize| -> bool {
                                match last_setter {
                                    None => true,
                                    Some(sp) => {
                                        insts[sp].mnemonic == "USETMAXREG"
                                            || cyc[cand_pc].saturating_sub(cyc[sp]) >= 2
                                    }
                                }
                            };
                            let find_slot = |require_s7: bool, allow_pinned: bool| -> Option<usize> {
                                (min_wait_pc..=hi).rev().find(|&p| {
                                    let pin = pins.at(p);
                                    let pin_ok = if allow_pinned {
                                        pins.allow_pinned_wait_add && pin.wait_mask
                                    } else {
                                        !pin.wait_mask
                                    };
                                    pin_ok
                                        && slot_allows_wait(p)
                                        && (!require_s7 || is_s7_ok(p))
                                        && slot_ctrl_legal_with_wait(
                                            schema,
                                            &insts[p],
                                            words_fallback[p],
                                            ctrls[p],
                                            bit,
                                            pin.stall,
                                            pin.yield_bit,
                                            pin.reuse_mask || opts.keep_unpinned_reuse,
                                        )
                                })
                            };
                            let setter_stall_unpinned =
                                last_setter.is_none_or(|sp| !pins.at(sp).stall);
                            find_slot(true, false)
                                .or_else(|| setter_stall_unpinned.then(|| find_slot(false, false)).flatten())
                                .or_else(|| find_slot(true, true))
                                .or_else(|| find_slot(false, false))
                                .or_else(|| find_slot(false, true))
                        };

                        let mut chosen_pc = find_in_range(start, pc);
                        // If the current block has no legal wait slot and no setter of `sb` blocks hoisting,
                        // search straight-line unique predecessors (the reported case #6).
                        let has_in_block_setter = (start..pc).any(|p| {
                            !insts[p].guard.is_never()
                                && (ctrls[p].write_bar == sb || ctrls[p].read_bar == sb)
                        });
                        if chosen_pc.is_none() && !has_in_block_setter {
                            let mut cur_b = b_idx;
                            let mut visited_preds = vec![cur_b];
                            while cur_b != 0
                                && !cfg.entries.contains(&(cur_b as u32))
                                && cfg.blocks[cur_b].preds.len() == 1
                            {
                                let (pred_b_u32, kind) = cfg.blocks[cur_b].preds[0];
                                if matches!(kind, EdgeKind::CallReturn | EdgeKind::CallStraightLine) {
                                    break;
                                }
                                let pred_b = pred_b_u32 as usize;
                                if pred_b >= num_blocks
                                    || cfg.blocks[pred_b].succs.len() != 1
                                    || visited_preds.contains(&pred_b)
                                {
                                    break;
                                }
                                visited_preds.push(pred_b);
                                let pb_start = cfg.blocks[pred_b].start_pc as usize;
                                let pb_end = cfg.blocks[pred_b].end_pc as usize;
                                if pb_start < pb_end {
                                    if let Some(found) = find_in_range(pb_start, pb_end - 1) {
                                        chosen_pc = Some(found);
                                        break;
                                    }
                                    if (pb_start..pb_end).any(|p| {
                                        !insts[p].guard.is_never()
                                            && (ctrls[p].write_bar == sb || ctrls[p].read_bar == sb)
                                    }) {
                                        break;
                                    }
                                }
                                cur_b = pred_b;
                            }
                        }

                        if let Some(target_pc) = chosen_pc {
                            if (ctrls[target_pc].wait_mask & bit) == 0 {
                                ctrls[target_pc].wait_mask |= bit;
                                added_wait = true;
                            }
                            st.drain(sb as usize);
                        } else {
                            round_infeas.push(Infeasibility {
                                prod_pc: None,
                                cons_pc: pc as u32,
                                required: bit as u16,
                                observed: ctrls[pc].wait_mask as u16,
                                reason: "NoWaitLegalSlot".into(),
                            });
                        }
                    }
                }
                if (try_alloc_join_drain & !ctrls[pc].wait_mask) != 0 {
                    let join_bits = try_alloc_join_drain & !ctrls[pc].wait_mask;
                    for sb in 0..6u8 {
                        let bit = 1u8 << sb;
                        if (join_bits & bit) == 0 {
                            continue;
                        }
                        let last_setter = (start..pc).rev().find(|&p| {
                            !insts[p].guard.is_never()
                                && (ctrls[p].write_bar == sb || ctrls[p].read_bar == sb)
                        });
                        let min_wait_pc = last_setter.map_or(start, |p| p + 1);
                        let chosen_pc = (min_wait_pc..=pc).rev().find(|&p| {
                            let pin = pins.at(p);
                            !pin.wait_mask
                                && slot_allows_wait(p)
                                && slot_ctrl_legal_with_wait(
                                    schema,
                                    &insts[p],
                                    words_fallback[p],
                                    ctrls[p],
                                    bit,
                                    pin.stall,
                                    pin.yield_bit,
                                    pin.reuse_mask || opts.keep_unpinned_reuse,
                                )
                        });
                        if let Some(target_pc) = chosen_pc {
                            if (ctrls[target_pc].wait_mask & bit) == 0 {
                                ctrls[target_pc].wait_mask |= bit;
                                added_wait = true;
                            }
                            try_alloc_join_wait_mask[target_pc] |= bit;
                            st.drain(sb as usize);
                        }
                    }
                }

                for sb in 0..6usize {
                    if (ctrls[pc].wait_mask >> sb) & 1 != 0 {
                        st.drain(sb);
                    }
                }
                step_arm_sb(
                    pc,
                    inst,
                    ctrls[pc],
                    &rb_from_input,
                    &war_covered_by_own_wb,
                    &needs_rb,
                    &covered_w_pcs,
                    &covered_r_pcs,
                    &covered_r_by_wb_pcs,
                    insts,
                    &mut st,
                );
            }
            block_out[b_idx] = st;
        }

        if !added_wait {
            final_infeas = Some(round_infeas);
            break;
        }
    }
    // Any newly emitted wait changes the flow whose fixed point we used.
    // Only a round with no additions can certify the plan for pruning.
    let final_infeas =
        final_infeas.unwrap_or_else(|| vec![flow_not_settled("Stage 6 wait emission")]);

    // Stage 7: Exact per-SB CFG dead-wait pruning (`_prune_stale` equivalent).
    // Strips mutable waits that became empty (`D1_empty`) or redundant after earlier
    // waits landed, restoring ONLY bits whose removal exposes an unwaited need.
    if final_infeas.is_empty() {
        let eval_single_sb = |sb: u8, cur_ctrls: &[CtrlWord], need_out: &mut [bool], live_out: Option<&mut [bool]>| {
            let bit = 1u8 << sb;
            let mut block_out = vec![SingleSbState::default(); num_blocks];
            let mut settled = false;
            for _ in 0..(64 + num_blocks) {
                let mut chg = false;
                for &bi in &cfg.rpo {
                    let b_idx = bi as usize;
                    let blk = &cfg.blocks[b_idx];
                    let mut st = SingleSbState::default();
                    for &(pred, _) in &blk.preds {
                        st.union_from(&block_out[pred as usize]);
                    }
                    if bi == 0 || cfg.entries.contains(&bi) || blk.preds.is_empty() {
                        st.reached = true;
                        st.ldg_counted = false;
                    }
                    for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
                        if (cur_ctrls[pc].wait_mask & bit) != 0
                            || (depbar_drains_mask(&insts[pc]) & bit) != 0
                        {
                            st.drain();
                        }
                        step_single_sb_arm(
                            sb,
                            pc,
                            &insts[pc],
                            cur_ctrls[pc],
                            &rb_from_input,
                            &war_covered_by_own_wb,
                            &needs_rb,
                            &covered_w_pcs,
                            &covered_r_pcs,
                            &covered_r_by_wb_pcs,
                            insts,
                            &mut st,
                        );
                    }
                    if st != block_out[b_idx] {
                        block_out[b_idx] = st;
                        chg = true;
                    }
                }
                if !chg {
                    settled = true;
                    break;
                }
            }
            // A walk stopped early proves no row free of this SB, so every row needs it and it is live everywhere:
            // Stage 7 then prunes nothing on it.
            if !settled {
                need_out.fill(true);
                if let Some(lo) = live_out {
                    lo.fill(true);
                }
                return;
            }

            // Rows outside the RPO (unreachable padding) are never written below, so clear what an earlier
            // unsettled call filled in; they read false, as they always did.
            need_out.fill(false);
            let mut live_ref = live_out;
            if let Some(ref mut lo) = live_ref {
                lo.fill(false);
            }
            for &bi in &cfg.rpo {
                let b_idx = bi as usize;
                let blk = &cfg.blocks[b_idx];
                let mut st = SingleSbState::default();
                for &(pred, _) in &blk.preds {
                    st.union_from(&block_out[pred as usize]);
                }
                if bi == 0 || cfg.entries.contains(&bi) || blk.preds.is_empty() {
                    st.reached = true;
                    st.ldg_counted = false;
                }
                for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
                    if let Some(ref mut lo) = live_ref {
                        lo[pc] = st.sb_live;
                    }
                    if (depbar_drains_mask(&insts[pc]) & bit) != 0 {
                        st.drain();
                    }
                    need_out[pc] = step_single_sb_need(
                        &insts[pc],
                        &st,
                        uniform_exit,
                        ((all_paths_full_drain_after[pc] >> sb) & 1) != 0,
                        ((some_path_full_drain_after[pc] >> sb) & 1) != 0,
                        inst_is_unres[pc],
                    );
                    if (cur_ctrls[pc].wait_mask & bit) != 0 {
                        st.drain();
                    }
                    step_single_sb_arm(
                        sb,
                        pc,
                        &insts[pc],
                        cur_ctrls[pc],
                        &rb_from_input,
                        &war_covered_by_own_wb,
                        &needs_rb,
                        &covered_w_pcs,
                        &covered_r_pcs,
                        &covered_r_by_wb_pcs,
                        insts,
                        &mut st,
                    );
                }
            }
        };

        let mut need_sb = vec![false; n];
        let mut live_sb = vec![false; n];
        for sb in 0..6u8 {
            let bit = 1u8 << sb;

            // Pass 1: Guaranteed-safe removal of empty waits (`!live_sb[pc]`).
            for _ in 0..8 {
                eval_single_sb(sb, ctrls, &mut need_sb, Some(&mut live_sb));
                let mut stripped_any = false;
                for pc in 0..n {
                    if (ctrls[pc].wait_mask & bit) != 0
                        && (initial_keep_mask[pc] & bit) == 0
                        && !inst_is_unres[pc]
                        && !live_sb[pc]
                    {
                        ctrls[pc].wait_mask &= !bit;
                        stripped_any = true;
                    }
                }
                if !stripped_any {
                    break;
                }
            }

            if !opts.enable_stale_prune {
                continue;
            }

            // Pass 2: Strip redundant non-empty waits (`!need_sb[pc]`) while leaving direct-consumer and try-alloc-join waits intact.
            eval_single_sb(sb, ctrls, &mut need_sb, Some(&mut live_sb));
            let extra_cands: Vec<usize> = (0..n)
                .filter(|&pc| {
                    (ctrls[pc].wait_mask & bit) != 0
                        && (initial_keep_mask[pc] & bit) == 0
                        && (try_alloc_join_wait_mask[pc] & bit) == 0
                        && !inst_is_unres[pc]
                        && !need_sb[pc]
                })
                .collect();
            if extra_cands.is_empty() {
                continue;
            }
            for &cp in &extra_cands {
                ctrls[cp].wait_mask &= !bit;
            }
            eval_single_sb(sb, ctrls, &mut need_sb, None);
            let missing_after_bulk = (0..n).any(|mpc| {
                need_sb[mpc]
                    && ((ctrls[mpc].wait_mask | depbar_drains_mask(&insts[mpc])) & bit) == 0
            });
            if !missing_after_bulk {
                continue;
            }
            for &cp in &extra_cands {
                ctrls[cp].wait_mask |= bit;
            }
            for &cp in extra_cands.iter().take(48) {
                ctrls[cp].wait_mask &= !bit;
                eval_single_sb(sb, ctrls, &mut need_sb, None);
                if (0..n).any(|mpc| {
                    need_sb[mpc]
                        && ((ctrls[mpc].wait_mask | depbar_drains_mask(&insts[mpc])) & bit) == 0
                }) {
                    ctrls[cp].wait_mask |= bit;
                }
            }
        }
    }

    infeasibilities.extend(final_infeas);
}

fn dep_explained_by_regs(prod: &TypedInst, cons: &TypedInst, is_write: bool) -> bool {
    if is_write {
        prod.defs().any(|d| {
            !matches!(d.cell, CellId::Virtual(_))
                && (cons.uses().any(|u| u.cell == d.cell) || cons.defs().any(|d2| d2.cell == d.cell))
        })
    } else {
        prod.uses().any(|u| {
            !u.port.is_guard()
                && !matches!(u.cell, CellId::Virtual(_))
                && cons.defs().any(|d| d.cell == u.cell)
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_unexplained_wait_keep(
    schema: &CompiledSchema,
    insts: &[TypedInst],
    cfg: &Cfg,
    in_wb: &[u8],
    in_rb: &[u8],
    in_wait: &[u8],
    depbar_named_mask_at: &[u8],
    depbar_full_mask_at: &[u8],
    inst_is_unres: &[bool],
    bar_legal_at: &impl Fn(usize, bool, u8) -> bool,
    infeasibilities: &mut Vec<Infeasibility>,
) -> (Vec<u8>, Vec<Option<u8>>, Vec<Option<u8>>) {
    let n = insts.len();
    let num_blocks = cfg.blocks.len();
    let mut extra_wait = vec![0u8; n];
    let mut keep_wb = vec![None; n];
    let mut keep_rb = vec![None; n];

    for sb in 0..6u8 {
        let sb_bit = 1u8 << sb;
        let mut setters: Vec<(usize, bool)> = Vec::new();
        let mut w_idx_at = vec![usize::MAX; n];
        let mut r_idx_at = vec![usize::MAX; n];
        for (p, inst) in insts.iter().enumerate() {
            // `bar_legal_at` refuses the barriers of a row the allocator plans none for, so such a row has none to
            // keep. The exception is a fixed-latency FP64 row: the input's wait on its read barrier lifts the 8-cycle
            // write-after-read law, and nothing the allocator plans would lift it in its place.
            if inst.guard.is_never() {
                continue;
            }
            if in_wb[p] == sb
                && !uses_gsb_or_tmem(inst)
                && bar_legal_at(p, true, sb)
                && ((!is_s3_fixed_root(schema.arch, &inst.mnemonic)
                    && !S2_DESTLESS_ROOTS.contains(&inst.mnemonic.as_str()))
                    || inst.flags.contains(InstFlags::IS_TRY_ALLOC)
                    || inst.flags.contains(InstFlags::S6_TOKEN_PRODUCER)
                    || inst.mnemonic == "LDGDEPBAR")
            {
                w_idx_at[p] = setters.len();
                setters.push((p, true));
            }
            if in_rb[p] == sb
                && bar_legal_at(p, false, sb)
                && !is_s3_fixed_root(schema.arch, &inst.mnemonic)
            {
                r_idx_at[p] = setters.len();
                setters.push((p, false));
            }
        }
        let m = setters.len();
        if m == 0 {
            continue;
        }
        let words = m.div_ceil(64);
        let mut blk_out = vec![vec![0u64; words]; num_blocks];
        let mut cur = vec![0u64; words];
        let mut converged = false;
        for _ in 0..(64 + num_blocks) {
            let mut changed = false;
            for &bi in &cfg.rpo {
                let b_idx = bi as usize;
                let blk = &cfg.blocks[b_idx];
                cur.fill(0);
                for &(pred, _) in &blk.preds {
                    let po = &blk_out[pred as usize];
                    for w in 0..words {
                        cur[w] |= po[w];
                    }
                }
                for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
                    if (in_wait[pc] & sb_bit) != 0
                        || (!insts[pc].guard.may_skip() && (depbar_full_mask_at[pc] & sb_bit) != 0)
                    {
                        cur.fill(0);
                    }
                    if w_idx_at[pc] != usize::MAX {
                        let idx = w_idx_at[pc];
                        cur[idx / 64] |= 1u64 << (idx % 64);
                    }
                    if r_idx_at[pc] != usize::MAX {
                        let idx = r_idx_at[pc];
                        cur[idx / 64] |= 1u64 << (idx % 64);
                    }
                }
                if cur != blk_out[b_idx] {
                    blk_out[b_idx].copy_from_slice(&cur);
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            infeasibilities.push(Infeasibility {
                prod_pc: None,
                cons_pc: 0,
                required: sb_bit as u16,
                observed: 0,
                reason: "UnexplainedWaitFlowDidNotConverge".into(),
            });
            return (extra_wait, keep_wb, keep_rb);
        }

        for &bi in &cfg.rpo {
            let blk = &cfg.blocks[bi as usize];
            cur.fill(0);
            for &(pred, _) in &blk.preds {
                let po = &blk_out[pred as usize];
                for w in 0..words {
                    cur[w] |= po[w];
                }
            }
            for pc in (blk.start_pc as usize)..(blk.end_pc as usize) {
                let cons = &insts[pc];
                let has_wait = (in_wait[pc] & sb_bit) != 0;
                let has_depbar_or_unres =
                    !cons.guard.is_never() && ((depbar_named_mask_at[pc] & sb_bit) != 0 || inst_is_unres[pc]);
                if has_wait || has_depbar_or_unres {
                    for (w_idx, &word_val) in cur.iter().enumerate() {
                        let mut bits = word_val;
                        while bits != 0 {
                            let tz = bits.trailing_zeros() as usize;
                            let (p, is_w) = setters[w_idx * 64 + tz];
                            // a register the two rows share explains a wait where the allocator or a floor covers
                            // the dependency; a fixed-latency FP64 row's floors cover its results, but nothing
                            // models its source reads (`barrier_rules.dependency_regs`, `wait_keep.explained`)
                            let explained = !has_depbar_or_unres
                                && !cons.guard.is_never()
                                && !(!is_w && fixed_fp64(schema.arch, &insts[p].mnemonic))
                                && dep_explained_by_regs(&insts[p], cons, is_w);
                            if !explained {
                                if has_wait {
                                    extra_wait[pc] |= sb_bit;
                                }
                                if is_w {
                                    keep_wb[p] = Some(sb);
                                } else {
                                    keep_rb[p] = Some(sb);
                                }
                            }
                            bits &= bits - 1;
                        }
                    }
                }
                if (in_wait[pc] & sb_bit) != 0
                    || (!cons.guard.may_skip() && (depbar_full_mask_at[pc] & sb_bit) != 0)
                {
                    cur.fill(0);
                }
                if w_idx_at[pc] != usize::MAX {
                    let idx = w_idx_at[pc];
                    cur[idx / 64] |= 1u64 << (idx % 64);
                }
                if r_idx_at[pc] != usize::MAX {
                    let idx = r_idx_at[pc];
                    cur[idx / 64] |= 1u64 << (idx % 64);
                }
            }
        }
    }

    (extra_wait, keep_wb, keep_rb)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn slot_ctrl_legal_with_wait_for_test(
    schema: &CompiledSchema,
    inst: &TypedInst,
    word: u128,
    ctrl: CtrlWord,
    add_bit: u8,
    pinned_stall: bool,
    pinned_yield: bool,
    reuse_kept: bool,
) -> bool {
    slot_ctrl_legal_with_wait(schema, inst, word, ctrl, add_bit, pinned_stall, pinned_yield, reuse_kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sass_cfg::build_cfg;
    use sass_ir::{Guard, PipeClass, PortId};
    use sass_policy::InstPin;

    fn row(idx: u32, sig: &str, pipe: PipeClass, lc: LatencyClass, ctrl: CtrlWord, accesses: Vec<Access>) -> TypedInst {
        TypedInst {
            idx,
            addr: idx as u64 * 16,
            raw: 0,
            variant_id: 0,
            variant_key: sig.into(),
            mnemonic: sig.split('.').next().unwrap().into(),
            sig_key: sig.into(),
            full_sig: sig.into(),
            pipe,
            latency_class: lc,
            cover_pipe: CoverPipe::None,
            read_cover_queue: ReadCoverQueue::None,
            ctrl,
            guard: Guard::Always,
            flow: FlowKind::Fallthrough,
            flags: InstFlags::empty(),
            accesses,
            rendered_ops_mask: 0,
            branch_target: None,
            jump_abs_target: None,
            conv_bar: None,
            depbar_sb: None,
            depbar_threshold: None,
            depbar_set_mask: 0,
            warpgroup_depbar_threshold: None,
            syncs_init_addr: None,
            mbar_addr: None,
            ur_affine: None,
            mov_literal: None,
            carrier_move: None,
        }
    }

    fn operand(cell: CellId, kind: AccessKind, port: PortId, flags: AccessFlags) -> Access {
        Access { cell, port, kind, flags, reuse_slot: None, reuse_flagged: false }
    }

    /// Write barrier 0 and read barrier 1, as both rows below carry them in NVIDIA's plans.
    fn both_barriers() -> CtrlWord {
        CtrlWord { write_bar: 0, read_bar: 1, ..CtrlWord::empty() }
    }

    /// `LDG.E R2, desc[UR4][R2.64]` with the accesses the decoder gives it: the address registers are async
    /// reads, and the descriptor's UR4 and UR5 are plain reads.
    fn ldg() -> TypedInst {
        let address = AccessFlags::ADDRESS | AccessFlags::ASYNC_READ;
        let loaded = AccessFlags::SCOREBOARD_COVERABLE | AccessFlags::ASYNC_WRITE;
        let accesses = vec![
            operand(CellId::Reg(2), AccessKind::Def, PortId::Dst { op: 0, word: 0 }, loaded),
            operand(CellId::UReg(4), AccessKind::Use, PortId::Desc { op: 0, word: 0 }, AccessFlags::DESCRIPTOR),
            operand(CellId::UReg(5), AccessKind::Use, PortId::Desc { op: 0, word: 1 }, AccessFlags::DESCRIPTOR),
            operand(CellId::Reg(2), AccessKind::Use, PortId::Addr { op: 0, word: 0 }, address),
            operand(CellId::Reg(3), AccessKind::Use, PortId::Addr { op: 0, word: 1 }, address),
        ];
        TypedInst {
            read_cover_queue: ReadCoverQueue::Mioq,
            ..row(0, "LDG.E", PipeClass::Lsu, LatencyClass::AsyncScoreboard, both_barriers(), accesses)
        }
    }

    /// A row that writes R4 and reads R6 and R8 with no async flag, the shape of an FP64 multiply, to which
    /// NVIDIA's plans also give a read barrier.
    fn plain_reader() -> TypedInst {
        let accesses = vec![
            operand(CellId::Reg(4), AccessKind::Def, PortId::Dst { op: 0, word: 0 }, AccessFlags::SCOREBOARD_COVERABLE),
            operand(CellId::Reg(6), AccessKind::Use, PortId::Src { op: 1, word: 0 }, AccessFlags::empty()),
            operand(CellId::Reg(8), AccessKind::Use, PortId::Src { op: 2, word: 0 }, AccessFlags::empty()),
        ];
        row(0, "DMUL", PipeClass::Fp64, LatencyClass::Scoreboard, both_barriers(), accesses)
    }

    /// The waits no row can take, as (row, wait bit), when a row that writes `written` and waits on nothing follows
    /// `reader`, and the pins keep every control field of both rows, as the keep flavor keeps NVIDIA's words.
    fn waits_with_no_slot(reader: TypedInst, writer_sig: &str, written: CellId) -> Vec<(u32, u16)> {
        let schemas_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../schemas/sm_100a"));
        let cs = sass_schema_bin::load_or_compile_schema(Arch::Sm100a, schemas_dir, None).unwrap();
        let writer = row(
            1,
            writer_sig,
            PipeClass::Alu,
            LatencyClass::Fixed,
            CtrlWord::empty(),
            vec![operand(written, AccessKind::Def, PortId::Dst { op: 0, word: 0 }, AccessFlags::empty())],
        );
        let insts = [reader, writer];
        let cfg = build_cfg(&insts, None);
        let mut ctrls: Vec<CtrlWord> = insts.iter().map(|inst| inst.ctrl).collect();
        let pins = PinSpec { per_inst: vec![InstPin::all(); insts.len()], ..PinSpec::default() };
        let mut infeasibilities = Vec::new();
        allocate_barriers(&cs, &insts, &cfg, &mut ctrls, &pins, &mut infeasibilities);
        assert_eq!(ctrls[0].read_bar, 1, "the pin keeps the reader's read barrier");
        infeasibilities.iter().filter(|i| i.reason == "NoWaitLegalSlot").map(|i| (i.cons_pc, i.required)).collect()
    }

    // The words of the rows below, from the repo's assembler. The FP64 tests give them control words of their own.
    const DFMA_R110_R30_R36_R110: u128 = 0x000fc2000000006e000000241e6e722b;
    const LOP3_R36_R54_R53: u128 = 0x000fc200078efcff0000003536247212;
    const MOV_R36_R54: u128 = 0x000fc20000000f000000003600247202;
    const MOV_R50_R110: u128 = 0x000fc20000000f000000006e00327202;
    const EXIT: u128 = 0x000fc20003800000000000000000794d;

    /// NVIDIA's control word on sm_100a kernel 4730's row 419, a DFMA: write barrier 4 and read barrier 2.
    const DFMA_CTRL: CtrlWord =
        CtrlWord { stall: 2, yield_bit: false, write_bar: 4, read_bar: 2, wait_mask: 0, reuse_mask: 0 };

    fn waits_on(wait_mask: u8) -> CtrlWord {
        CtrlWord { wait_mask, ..CtrlWord::empty() }
    }

    fn regenerate_result(rows: &[(u128, CtrlWord)], carriers: bool) -> crate::ScheduleResult {
        let schemas_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../schemas/sm_100a"));
        let schema = sass_schema_bin::load_or_compile_schema(Arch::Sm100a, schemas_dir, None).unwrap();
        let timing = sass_timing_db::TimingDb::load(Arch::Sm100a, None, None).unwrap();
        let mut policy =
            sass_policy::PolicyConfig::from_preset(sass_policy::PolicyPreset::Conservative);
        policy.allow_nop_carrier = carriers;
        let pins = PinSpec { keep_unexplained_waits: true, ..PinSpec::default() };
        let words: Vec<u128> = rows.iter().map(|&(word, ctrl)| ctrl.pack_into_u128(word, false)).collect();
        crate::schedule_words(&schema, &timing, &words, None, None, &policy, &pins)
    }

    /// The control words that sm_100a's conservative preset gives `rows` when their barriers are regenerated from
    /// the ones they carry, as the assembler's --sched does.
    fn regenerated(rows: &[(u128, CtrlWord)]) -> Vec<CtrlWord> {
        let res = regenerate_result(rows, false);
        let accepted = crate::ScheduleStatus::Accepted;
        assert_eq!(res.status, accepted, "hazards={:?} inf={:?}", res.hazards, res.infeasibilities);
        res.words.iter().map(|&word| CtrlWord::from_u128(word)).collect()
    }

    #[test]
    fn wait_emission_cap_is_not_a_schedule_or_a_missing_nop_carrier() {
        // The first round adds a wait on the DFMA's read barrier. It takes
        // another complete round to prove that no other wait is needed.
        let rows = [
            (DFMA_R110_R30_R36_R110, DFMA_CTRL),
            (LOP3_R36_R54_R53, CtrlWord::empty()),
            (MOV_R36_R54, waits_on(1 << 2)),
            (EXIT, CtrlWord::empty()),
        ];
        for carriers in [false, true] {
            let limit = WAIT_EMISSION_ROUNDS.with(|r| r.replace(Some(1)));
            let res = regenerate_result(&rows, carriers);
            WAIT_EMISSION_ROUNDS.with(|r| r.set(limit));
            assert_eq!(
                res.status,
                crate::ScheduleStatus::Refused,
                "carriers={carriers}"
            );
            assert_eq!(res.words.len(), rows.len());
            assert!(
                res.infeasibilities
                    .iter()
                    .any(|i| i.reason == "FlowNotSettled: Stage 6 wait emission"),
                "{:?}",
                res.infeasibilities
            );
            assert_eq!(
                regenerate_result(&rows, carriers).status,
                crate::ScheduleStatus::Accepted
            );
        }
    }

    /// the reported case, sm_100a kernel 4730, rows 419 and 420. An FP64 result has a fixed latency on sm_100a, so the allocator
    /// plans no barrier for a DFMA, and a row that overwrites one of its sources right after it owes the 8-cycle
    /// write-after-read law. NVIDIA's words give the DFMA a read barrier and make the overwriting row wait on it,
    /// which lifts the law. When barriers are regenerated from such words, nothing the allocator plans explains that
    /// wait, so the read barrier and the wait on it stay, as Python's keep leaves them (`sass_sched/wait_keep.py`).
    /// The write barrier goes, with the wait of the row that reads the DFMA's result, because the fixed-latency
    /// floor covers that read (`wait_keep.explained` on `barrier_rules.dependency_regs`).
    #[test]
    fn regenerating_keeps_nvidias_read_barrier_on_a_fixed_latency_fp64_row() {
        let out = regenerated(&[
            (DFMA_R110_R30_R36_R110, DFMA_CTRL),
            (LOP3_R36_R54_R53, waits_on(1 << 2)),
            (MOV_R50_R110, waits_on(1 << 4)),
            (EXIT, CtrlWord::empty()),
        ]);
        assert_eq!(out[0].read_bar, 2, "the DFMA keeps NVIDIA's read barrier on its index");
        assert_ne!(out[1].wait_mask & (1 << 2), 0, "the row that overwrites R36 keeps its wait on that barrier");
        assert!(out[0].stall < 8, "the wait lifts the 8-cycle law, yet the DFMA stalls {} cycles", out[0].stall);
        assert_eq!(out[0].write_bar, 7, "the floor, not a write barrier, times the DFMA's result");
        assert_eq!(out[2].wait_mask & (1 << 4), 0, "the row that reads R110 waits on no write barrier");
    }

    /// the reported case, sm_100a kernel 12110. The verifier holds the R registers of any row that carries a read barrier, so a
    /// row that overwrites one needs a wait, NVIDIA's or not. Here NVIDIA's wait is on the second of two such rows.
    #[test]
    fn a_kept_fp64_read_barrier_makes_the_first_row_that_overwrites_a_source_wait() {
        let out = regenerated(&[
            (DFMA_R110_R30_R36_R110, DFMA_CTRL),
            (LOP3_R36_R54_R53, CtrlWord::empty()),
            (MOV_R36_R54, waits_on(1 << 2)),
            (EXIT, CtrlWord::empty()),
        ]);
        assert_eq!(out[0].read_bar, 2, "the DFMA keeps NVIDIA's read barrier on its index");
        assert_ne!(out[1].wait_mask & (1 << 2), 0, "the first row that overwrites R36 waits on that barrier");
    }

    /// the reported case, kernel 12409: NVIDIA's plan gives `LDG.E R2, desc[UR4][R2.64]` read barrier 1 and overwrites UR4 ten
    /// cycles later (`UMOV UR4, 0x400`) with no wait, and the verifier asks for none, because behind a read barrier
    /// it tracks a row's R registers and its async reads. The allocator held every operand of a row whose read
    /// barrier the pins keep, so it asked the UMOV for a wait on barrier 1 that no kept row could take.
    #[test]
    fn a_kept_read_barrier_holds_the_rows_r_registers_and_no_other_operand() {
        assert_eq!(waits_with_no_slot(ldg(), "UMOV", CellId::UReg(4)), vec![], "the descriptor's UR4 is not held");
        assert_eq!(waits_with_no_slot(ldg(), "UMOV", CellId::UReg(5)), vec![], "the descriptor's UR5 is not held");
        // an R register read with no async flag stays behind the kept barrier: its writer still needs the wait
        let needed = vec![(1, 1 << 1)];
        assert_eq!(waits_with_no_slot(plain_reader(), "MOV", CellId::Reg(6)), needed, "a plain R read is held");
        assert_eq!(waits_with_no_slot(ldg(), "MOV", CellId::Reg(3)), needed, "the LDG's address R3 is held");
    }
}
