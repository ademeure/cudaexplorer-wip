//! Native basic-block CFG builder with convergence barriers, RPO ordering, and ELF authentication.

use crate::elf::{parse_and_authenticate_cubin_masked, ElfKernelInfo};
use crate::ret_proof::{ret_register, ret_rel_base_ok, ReturnProof};
use ahash::{AHashMap, AHashSet};
use sass_ir::{FlowKind, InstFlags, TypedInst};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// The mark of a convergence barrier armed by a row the pairing cannot pair, a BMOV or R2B re-arm or a BSSY whose
/// target names no row: it lands anywhere at a BSYNC as `-1` does, but it is no entry bit, so it never proves a trap
/// never returns. The reference gives each BMOV and BSSY a bit of its own (barrier_flow.py `bit()` per gen) and ignores
/// R2B (1127); Rust's walks re-arm through an R2B, the stricter reading, except the re-arm walk's fallback when it
/// aborts (`rearmed_of_bar`), which ignores R2B as the reference does.
const REARMED: i32 = -2;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CfgProvenance {
    WordsOnly,
    AuthenticatedElf {
        entry_name: String,
        jump_table_count: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeKind {
    Fallthrough,
    BranchTaken,
    CallSkip,
    CallStraightLine,
    CallReturn,
    ConvSync,
    IndirectJump,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasicBlock {
    pub id: u32,
    pub start_pc: u32,
    pub end_pc: u32, // exclusive
    pub succs: Vec<(u32, EdgeKind)>,
    pub preds: Vec<(u32, EdgeKind)>,
    pub has_opaque_indirect: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cfg {
    pub provenance: CfgProvenance,
    pub blocks: Vec<BasicBlock>,
    pub block_of_pc: Vec<u32>,
    /// Reverse post-order traversal of active basic block IDs (`rpo[0] == 0` when non-empty).
    pub rpo: Vec<u32>,
    /// Entry block IDs (`0` first, followed by ascending disconnected non-NOP component roots).
    pub entries: Vec<u32>,
    /// True iff block `bi` is reachable from entry block `0`.
    pub reachable_from_entry0: Vec<bool>,
    /// Deterministic set of `(src_block, dst_block)` back-edges.
    pub back_edges: BTreeSet<(u32, u32)>,
    /// Instruction indices with unresolved indirect branches (`BRX`/`JMX` without proven landings).
    pub opaque_indirect_pcs: Vec<u32>,
    /// Direct `BRA`/`JMP`/`WARPSYNC.COLLECTIVE` instructions whose targets failed to resolve to a row.
    pub unresolved_branch_pcs: Vec<u32>,
    /// Unpaired `ENDCOLLECTIVE` or backward/invalid `WARPSYNC.COLLECTIVE` instructions.
    #[serde(default)]
    pub unresolved_collective_pcs: Vec<u32>,
    /// `BSYNC` instructions reached without a statically known `BSSY` target.
    pub unresolved_bsync_pcs: Vec<u32>,
    /// The visit limit if any BSYNC pairing walk stopped before reaching a fixed point.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bsync_pairing_cap: Option<usize>,
    /// Unauthenticated `RET` instruction indices.
    pub unauth_ret_pcs: Vec<u32>,
    /// Resolved `CALL`s that push a ninth return frame on some path, recursion included (a call into a callee that
    /// reaches no `RET` pushes none). The verifier refuses a register event pending at one (`Cfg::call_depth_check_at`).
    pub deep_call_pcs: Vec<u32>,
    /// Live `RET`s the reference reads as landing anywhere (`cfg.unknown_transfers`' `rets`): every one when the
    /// function has a register-target `CALL`, when its walk from the entry meets a RET or a transfer no walk
    /// follows, or when a jump table lands inside a callee (`into_callee`); else each no resolved `CALL` returns
    /// from, each of a callee whose walk meets an indirect or unresolved branch, and each callee RET the reference's `ReturnProof` does not prove returns below its CALLs
    /// (`unproven`, `ret_proof`). Events pending at one refuse (X3), and the scheduler drains there, as the
    /// reference's generator does at every RET.
    #[serde(default)]
    pub landing_ret_pcs: Vec<u32>,
    /// `BPT.TRAP`s proven never to resume, whose fall-through edge this CFG drops (the reference's `build_cfg` cut,
    /// sass_sched/cfg.py:1310-1311, which its scoreboard walk and BSYNC pairing read). The reference's stall walk never
    /// reads that proof (stall_paths.py:177-179, 285-287), so timing walks put each one's fall-through back
    /// (`Cfg::timing_succs`).
    #[serde(default)]
    pub noreturn_trap_pcs: Vec<u32>,
    /// Explicit ELF authentication/parse error when `elf_bytes` was supplied and failed (L10).
    pub elf_error: Option<String>,
}

/// True when a RET, EXIT or KILL row may not transfer, so its next row stays live: a guard that may be false, or a
/// predicate operand, which is the row's condition (`EXIT P1`, `RET.REL P1, R2 0x10`), as
/// `rsi_core.sass_text.may_fall_through` reads it. The decoder emits no access for `PT` or `!PT`, so `EXIT !PT`
/// still ends its path here although it never transfers.
pub fn terminator_may_fall_through(inst: &TypedInst) -> bool {
    inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
        || inst.guard.may_skip()
        || inst.accesses.iter().any(|a| {
            a.kind == sass_ir::AccessKind::Use
                && !a.port.is_guard()
                && matches!(a.cell, sass_ir::CellId::Pred(_) | sass_ir::CellId::UPred(_))
        })
}

/// A RET that may transfer: not a never-run row, nor one whose predicate operand is always false.
fn live_ret(ins: &TypedInst) -> bool {
    ins.flow == FlowKind::Ret && !ins.guard.is_never() && !ins.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
}

impl Cfg {
    /// Block `b`'s successors for a timing walk: its edges, and the fall-through of a proven `BPT.TRAP` that this
    /// CFG drops (`noreturn_trap_pcs`), which the reference's stall walk keeps.
    pub fn timing_succs(&self, b: usize) -> Vec<(u32, EdgeKind)> {
        let blk = &self.blocks[b];
        let mut succs = blk.succs.clone();
        let next = blk.end_pc as usize;
        if self.noreturn_trap_pcs.contains(&(blk.end_pc - 1)) && next < self.block_of_pc.len() {
            let nb = self.block_of_pc[next];
            if !succs.contains(&(nb, EdgeKind::Fallthrough)) {
                succs.push((nb, EdgeKind::Fallthrough));
            }
        }
        succs
    }

    /// Whether the reference's walk may check X3 call-depth at row `pc` (`verify_barriers._cfg_walk`): a CALL of
    /// `deep_call_pcs`, which pushes a ninth return frame, and, once any call nests that deep, every live RET. The
    /// walk folds the outermost return points into one lost marker, and the RET that pops it may sit in any function
    /// the deep path passed through, so every RET counts. Both refuse only the register events still pending there,
    /// never the call itself, so the scheduler drains at each, as Python's generator does at every CALL and RET.
    pub fn call_depth_check_at(&self, insts: &[TypedInst], pc: u32) -> bool {
        let Some(inst) = insts.get(pc as usize) else {
            return false;
        };
        match inst.flow {
            FlowKind::Call => self.deep_call_pcs.contains(&pc),
            FlowKind::Ret => !self.deep_call_pcs.is_empty() && live_ret(inst),
            _ => false,
        }
    }
}

/// Whether a walk from the entry that enters no callee meets a live RET or a block `meets` names, the reference's test
/// that a function returns itself or meets a transfer no walk follows (`cfg.unknown_transfers`' `own_ret` and
/// `met_rows`, `barrier_flow._pair_walk`'s `toplevel()`). `meets(b, more)` answers for block `b`, after adding to
/// `more` the blocks a BSYNC ending it resumes at that no edge names yet.
fn entry_meets_ret_or(
    blocks: &[BasicBlock],
    insts: &[TypedInst],
    is_call_site: &[bool],
    noreturn_traps: &AHashSet<usize>,
    mut meets: impl FnMut(usize, &mut Vec<usize>) -> bool,
) -> bool {
    let mut seen = vec![false; blocks.len()];
    let mut stack = vec![0usize];
    while let Some(b) = stack.pop() {
        if b >= blocks.len() || std::mem::replace(&mut seen[b], true) {
            continue;
        }
        let lpc = (blocks[b].end_pc - 1) as usize;
        if live_ret(&insts[lpc]) || meets(b, &mut stack) {
            return true;
        }
        let stop_ft = noreturn_traps.contains(&lpc);
        for &(s, k) in &blocks[b].succs {
            let into_callee = k == EdgeKind::BranchTaken && is_call_site[b];
            if !(k == EdgeKind::CallReturn || into_callee || (stop_ft && k == EdgeKind::Fallthrough)) {
                stack.push(s as usize);
            }
        }
    }
    false
}

/// The blocks ending in a live RET that lands anywhere (`Cfg::landing_ret_pcs`): every one when `all_land`, else
/// each that no resolved CALL returns from, or that no callee's ReturnProof ties to its CALLs (`ret_tied`, by row).
fn landing_ret_blocks(blocks: &[BasicBlock], insts: &[TypedInst], all_land: bool, ret_tied: &[bool]) -> Vec<bool> {
    blocks
        .iter()
        .map(|blk| {
            let lpc = (blk.end_pc - 1) as usize;
            live_ret(&insts[lpc])
                && (all_land || !ret_tied[lpc] || blk.succs.iter().all(|&(_, k)| k != EdgeKind::CallReturn))
        })
        .collect()
}

/// The block visits the BSYNC pairing walk makes over `nb` blocks before it stops and reads every BSYNC as unresolved.
fn pairing_visit_cap(nb: usize) -> usize {
    #[cfg(test)]
    {
        if let Some(cap) = PAIRING_VISIT_CAP.with(|c| c.get()) {
            return cap;
        }
    }
    nb.saturating_mul(128).max(1024)
}

#[cfg(test)]
thread_local! {
    /// A test's override of `pairing_visit_cap`, so that a small program can stop the walk at its cap.
    pub(crate) static PAIRING_VISIT_CAP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Build the exact CFG for `insts`, optionally authenticating against `elf_bytes` (strict 128-bit match).
pub fn build_cfg(insts: &[TypedInst], elf_bytes: Option<&[u8]>) -> Cfg {
    build_cfg_with_options(insts, elf_bytes, false, None)
}

/// Build the CFG for `insts`, optionally masking control bits when authenticating newly synthesized
/// control words against the caller's input ELF (`allow_ctrl_edits = true`).
pub fn build_cfg_with_elf_mode(
    insts: &[TypedInst],
    elf_bytes: Option<&[u8]>,
    allow_ctrl_edits: bool,
) -> Cfg {
    build_cfg_with_options(insts, elf_bytes, allow_ctrl_edits, None)
}

/// Build the CFG with explicit ELF control-edit tolerance and optional proven jump-table landings.
pub fn build_cfg_with_options(
    insts: &[TypedInst],
    elf_bytes: Option<&[u8]>,
    allow_ctrl_edits: bool,
    proven_landings: Option<&AHashMap<u32, Vec<u32>>>,
) -> Cfg {
    let n = insts.len();
    if n == 0 {
        return Cfg {
            provenance: CfgProvenance::WordsOnly,
            blocks: Vec::new(),
            block_of_pc: Vec::new(),
            rpo: Vec::new(),
            entries: Vec::new(),
            reachable_from_entry0: Vec::new(),
            back_edges: BTreeSet::new(),
            opaque_indirect_pcs: Vec::new(),
            unresolved_branch_pcs: Vec::new(),
            unresolved_collective_pcs: Vec::new(),
            unresolved_bsync_pcs: Vec::new(),
            bsync_pairing_cap: None,
            unauth_ret_pcs: Vec::new(),
            deep_call_pcs: Vec::new(),
            landing_ret_pcs: Vec::new(),
            noreturn_trap_pcs: Vec::new(),
            // An ELF with no words to compare it to authenticates nothing, so it is refused, never passed.
            elf_error: elf_bytes.map(|_| "an ELF was supplied with no instruction words to authenticate".to_string()),
        };
    }

    let raw_words: Vec<u128> = insts.iter().map(|i| i.raw).collect();
    let is_depbar: Vec<bool> = insts
        .iter()
        .map(|i| i.flags.contains(InstFlags::IS_DEPBAR))
        .collect();
    let (elf_info, elf_error): (Option<ElfKernelInfo>, Option<String>) = match elf_bytes {
        Some(b) => {
            let mask = allow_ctrl_edits.then_some(is_depbar.as_slice());
            match parse_and_authenticate_cubin_masked(b, &raw_words, mask) {
                Ok(info) => (Some(info), None),
                Err(e) => (None, Some(e.to_string())),
            }
        }
        None => (None, None),
    };

    let provenance = match &elf_info {
        Some(info) => CfgProvenance::AuthenticatedElf {
            entry_name: info.entry_name.clone(),
            jump_table_count: info.jump_targets.len()
                + proven_landings.map_or(0, |m| m.len()),
        },
        None => CfgProvenance::WordsOnly,
    };

    let mut addr_to_pc: AHashMap<u64, u32> = AHashMap::with_capacity(n);
    for (i, inst) in insts.iter().enumerate() {
        addr_to_pc.insert(inst.addr, i as u32);
    }

    // Exact target resolution with NO +16 dual fallback (L11):
    // - Direct `JMP` uses `jump_abs_target` (or manually provided relative `branch_target`).
    // - `BRA` / `BSSY` / `CALL.REL` / `WARPSYNC.COLLECTIVE` add schema-biased `branch_target` to `inst.addr`.
    let resolve_target = |i: usize| -> Option<u32> {
        let inst = &insts[i];
        if inst.mnemonic == "JMP" {
            if let Some(abs_addr) = inst.jump_abs_target {
                return addr_to_pc.get(&abs_addr).copied();
            }
        }
        let off = inst.branch_target?;
        let tgt_addr = (inst.addr as i128) + (off as i128);
        if tgt_addr < 0 {
            return None;
        }
        addr_to_pc.get(&(tgt_addr as u64)).copied()
    };

    // Only pure immediate relative `CALL.REL` without `.ABS` and without register operand enters locally.
    let resolve_call_target = |i: usize| -> Option<u32> {
        let inst = &insts[i];
        if inst.guard.is_never()
            || !inst.full_sig.contains(".REL")
            || inst.full_sig.contains(".ABS")
            || inst.flags.contains(InstFlags::CALL_HAS_REG_TARGET)
        {
            return None;
        }
        resolve_target(i).filter(|&tgt| tgt != i as u32)
    };

    let indirect_targets_for_pc = |pc: u32| -> Vec<u32> {
        let mut out = Vec::new();
        // the reference files a jump table's landings only for these roots (sass_sched/cfg.py:281); a JMXU always
        // lands anywhere there
        if !matches!(insts[pc as usize].mnemonic.as_str(), "BRX" | "BRXU" | "JMX") {
            return out;
        }
        if let Some(map) = proven_landings {
            if let Some(pcs) = map.get(&pc) {
                for &t in pcs {
                    if (t as usize) < n && !out.contains(&t) {
                        out.push(t);
                    }
                }
            }
        }
        if out.is_empty() {
            if let Some(ref info) = elf_info {
                for (brx_addr, cands) in &info.jump_targets {
                    if *brx_addr == insts[pc as usize].addr {
                        for &addr in cands {
                            if let Some(&t) = addr_to_pc.get(&addr) {
                                if !out.contains(&t) {
                                    out.push(t);
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    };

    let mut leaders = BTreeSet::new();
    leaders.insert(0u32);
    let mut opaque_indirect_pcs = Vec::new();
    let mut unresolved_branch_pcs = Vec::new();
    let mut unresolved_collective_pcs = Vec::new();
    let mut unauth_ret_pcs = Vec::new();
    let mut call_targets: Vec<(usize, Option<u32>)> = Vec::new();

    for (i, inst) in insts.iter().enumerate() {
        let u = i as u32;
        let inactive_cond = inst.guard.is_never() || inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
        if inst.flow == FlowKind::Call && !inactive_cond {
            call_targets.push((i, resolve_call_target(i)));
        }
        if inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE) {
            if !matches!(inst.flow, FlowKind::Fallthrough | FlowKind::Barrier) && i + 1 < n {
                leaders.insert(u + 1);
            }
            continue;
        }
        match inst.flow {
            FlowKind::Fallthrough | FlowKind::Barrier => {}
            FlowKind::CollectiveStart => {
                if inst.full_sig.contains(".COLLECTIVE") && !inst.guard.is_never() {
                    if let Some(tgt) = resolve_target(i) {
                        // The label starts a block whatever its direction, because the W's edge to it is real in
                        // the reference too (`raw_succ`, sass_sched/cfg.py:1343-1349; `_pair_walk`'s `extra`,
                        // barrier_flow.py:1096-1100). A label at or above the W holds no ENDCOLLECTIVE, so the
                        // verifier refuses that W (X3).
                        leaders.insert(tgt);
                        if tgt > u {
                            // The WARPSYNC.COLLECTIVE starts its own block, as in Python's build_cfg
                            // (sass_sched/cfg.py, `leaders.update(w ...)`): an ENDCOLLECTIVE goes back to the
                            // W row itself, so the rows before it in straight line are not on that path. A
                            // block holding them would let their waits retire events the back edge carries.
                            leaders.insert(u);
                        } else {
                            unresolved_collective_pcs.push(u);
                        }
                    } else {
                        unresolved_branch_pcs.push(u);
                    }
                    if i + 1 < n {
                        leaders.insert(u + 1);
                    }
                }
            }
            FlowKind::CollectiveEnd => {
                if i + 1 < n {
                    leaders.insert(u + 1);
                }
            }
            FlowKind::SetSync => {
                if let Some(tgt) = resolve_target(i) {
                    leaders.insert(tgt);
                }
            }
            FlowKind::Branch { .. } => {
                if !inst.guard.is_never() {
                    if let Some(tgt) = resolve_target(i) {
                        leaders.insert(tgt);
                    } else {
                        unresolved_branch_pcs.push(u);
                    }
                }
                if i + 1 < n {
                    leaders.insert(u + 1);
                }
            }
            FlowKind::IndirectBranch => {
                if !inst.guard.is_never() {
                    let tgts = indirect_targets_for_pc(u);
                    if tgts.is_empty() {
                        opaque_indirect_pcs.push(u);
                    } else {
                        for t in tgts {
                            leaders.insert(t);
                        }
                    }
                }
                if i + 1 < n {
                    leaders.insert(u + 1);
                }
            }
            FlowKind::Call => {
                if let Some(tgt) = resolve_call_target(i) {
                    leaders.insert(tgt);
                }
                if i + 1 < n {
                    leaders.insert(u + 1);
                }
            }
            FlowKind::Sync => {
                if i + 1 < n {
                    leaders.insert(u + 1);
                }
            }
            FlowKind::Ret | FlowKind::Exit | FlowKind::Trap => {
                if i + 1 < n {
                    leaders.insert(u + 1);
                }
            }
        }
    }

    let has_any_call = !call_targets.is_empty();
    let has_unresolved_call = call_targets.iter().any(|(_, t)| t.is_none());
    let has_resolved_call = call_targets.iter().any(|(_, t)| t.is_some());

    let leader_vec: Vec<u32> = leaders.into_iter().collect();
    let mut blocks = Vec::with_capacity(leader_vec.len());
    let mut block_of_pc = vec![0u32; n];
    for (bi, &start_pc) in leader_vec.iter().enumerate() {
        let end_pc = leader_vec.get(bi + 1).copied().unwrap_or(n as u32);
        for pc in start_pc..end_pc {
            block_of_pc[pc as usize] = bi as u32;
        }
        blocks.push(BasicBlock {
            id: bi as u32,
            start_pc,
            end_pc,
            succs: Vec::new(),
            preds: Vec::new(),
            has_opaque_indirect: false,
        });
    }

    let add_edge = |blocks: &mut [BasicBlock], src_b: usize, dst_b: usize, kind: EdgeKind| {
        let sb = src_b as u32;
        let db = dst_b as u32;
        if !blocks[src_b].succs.contains(&(db, kind)) {
            blocks[src_b].succs.push((db, kind));
            blocks[dst_b].preds.push((sb, kind));
        }
    };

    let mut resolved_call_sites: Vec<(usize, usize, Option<usize>, bool)> = Vec::new();
    let mut collective_starts: Vec<(usize, usize, u32, u32)> = Vec::new();
    let mut collective_ends: Vec<(usize, u32)> = Vec::new();

    for bi in 0..blocks.len() {
        let last_pc = (blocks[bi].end_pc - 1) as usize;
        let inst = &insts[last_pc];
        let guarded = inst.guard.may_skip();
        let cond_or_div = guarded || inst.flags.contains(InstFlags::BRANCH_CONDITIONAL);
        if inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE) {
            if bi + 1 < blocks.len() {
                add_edge(&mut blocks, bi, bi + 1, EdgeKind::Fallthrough);
            }
            continue;
        }
        match inst.flow {
            FlowKind::Fallthrough | FlowKind::SetSync | FlowKind::Barrier | FlowKind::Sync => {
                if bi + 1 < blocks.len() {
                    add_edge(&mut blocks, bi, bi + 1, EdgeKind::Fallthrough);
                }
            }
            FlowKind::CollectiveStart => {
                if bi + 1 < blocks.len() {
                    add_edge(&mut blocks, bi, bi + 1, EdgeKind::Fallthrough);
                }
                if inst.full_sig.contains(".COLLECTIVE") && !inst.guard.is_never() {
                    // Every label is an edge, but a W with no label, or one at or above itself, holds no
                    // ENDCOLLECTIVE (`collective_holders`), so only a forward one pairs.
                    if let Some(tgt) = resolve_target(last_pc) {
                        let lb = block_of_pc[tgt as usize] as usize;
                        add_edge(&mut blocks, bi, lb, EdgeKind::BranchTaken);
                        if tgt > last_pc as u32 {
                            collective_starts.push((bi, lb, last_pc as u32, tgt));
                        }
                    }
                }
            }
            FlowKind::CollectiveEnd => {
                if !inst.guard.is_never() {
                    collective_ends.push((bi, last_pc as u32));
                }
                if bi + 1 < blocks.len() {
                    add_edge(&mut blocks, bi, bi + 1, EdgeKind::Fallthrough);
                }
            }
            FlowKind::Call => {
                if let Some(tgt) = resolve_call_target(last_pc) {
                    let db = block_of_pc[tgt as usize] as usize;
                    add_edge(&mut blocks, bi, db, EdgeKind::BranchTaken);
                    let cont = (bi + 1 < blocks.len()).then_some(bi + 1);
                    if cond_or_div {
                        if let Some(cb) = cont {
                            add_edge(&mut blocks, bi, cb, EdgeKind::CallSkip);
                        }
                    }
                    resolved_call_sites.push((bi, db, cont, cond_or_div));
                } else if bi + 1 < blocks.len() {
                    add_edge(&mut blocks, bi, bi + 1, EdgeKind::CallSkip);
                }
            }
            FlowKind::Branch { conditional } => {
                if !inst.guard.is_never() {
                    if let Some(tgt) = resolve_target(last_pc) {
                        let db = block_of_pc[tgt as usize] as usize;
                        add_edge(&mut blocks, bi, db, EdgeKind::BranchTaken);
                    }
                }
                if (conditional || cond_or_div) && bi + 1 < blocks.len() {
                    add_edge(&mut blocks, bi, bi + 1, EdgeKind::Fallthrough);
                }
            }
            FlowKind::IndirectBranch => {
                let mut added_indirect = false;
                if !inst.guard.is_never() {
                    for pc in indirect_targets_for_pc(last_pc as u32) {
                        let db = block_of_pc[pc as usize] as usize;
                        add_edge(&mut blocks, bi, db, EdgeKind::IndirectJump);
                        added_indirect = true;
                    }
                    if !added_indirect {
                        blocks[bi].has_opaque_indirect = true;
                        let lpu = last_pc as u32;
                        if !opaque_indirect_pcs.contains(&lpu) {
                            opaque_indirect_pcs.push(lpu);
                        }
                    }
                }
                if cond_or_div && bi + 1 < blocks.len() {
                    add_edge(&mut blocks, bi, bi + 1, EdgeKind::Fallthrough);
                }
            }
            FlowKind::Trap => {
                // `BPT` falls through unless proven dead; `KILL` ends a path only when nothing may skip it (S9).
                if (inst.mnemonic == "BPT" || terminator_may_fall_through(inst)) && bi + 1 < blocks.len() {
                    add_edge(&mut blocks, bi, bi + 1, EdgeKind::Fallthrough);
                }
            }
            FlowKind::Ret | FlowKind::Exit => {
                if terminator_may_fall_through(inst) && bi + 1 < blocks.len() {
                    add_edge(&mut blocks, bi, bi + 1, EdgeKind::Fallthrough);
                }
            }
        }
    }

    // Resolve local CALL.REL -> RET return edges so callee exit state reaches the caller continuation (S5 / V7).
    // Edges are only ever added, so this ends. Each pass lets a walk follow the straight-line edges the pass before
    // added, which reaches one more level of calls nested inside a callee.
    let mut is_call_site = vec![false; blocks.len()];
    for &(call_b, ..) in &resolved_call_sites {
        is_call_site[call_b] = true;
    }
    loop {
        let mut added_ret = false;
        for &(call_b, callee_b, cont_opt, is_cond) in &resolved_call_sites {
            let Some(cont_b) = cont_opt else { continue };
            let mut seen = vec![false; blocks.len()];
            let mut q = VecDeque::new();
            seen[callee_b] = true;
            q.push_back(callee_b);
            while let Some(b) = q.pop_front() {
                let lpc = (blocks[b].end_pc - 1) as usize;
                if live_ret(&insts[lpc]) {
                    if !blocks[b].succs.contains(&(cont_b as u32, EdgeKind::CallReturn)) {
                        add_edge(&mut blocks, b, cont_b, EdgeKind::CallReturn);
                        added_ret = true;
                    }
                    // A RET that may not transfer (a guard or a predicate operand) also falls through inside the callee.
                    if !terminator_may_fall_through(&insts[lpc]) {
                        continue;
                    }
                }
                for &(succ, kind) in &blocks[b].succs {
                    // A return edge leads into some other caller, so the walk never takes one. Nor does it enter
                    // the callee of a call this callee makes, whose RETs return to that call's own continuation
                    // (that call site's walk adds them): the walk goes on past the call along its fall-through.
                    if kind == EdgeKind::CallReturn || (kind == EdgeKind::BranchTaken && is_call_site[b]) {
                        continue;
                    }
                    let su = succ as usize;
                    if !seen[su] {
                        seen[su] = true;
                        q.push_back(su);
                    }
                }
            }
            // The CALL's own fall-through keeps every pending event, whether or not the callee returns, as
            // verify_barriers' walk keeps build_cfg's fall-through edge.
            if !is_cond
                && !blocks[call_b]
                    .succs
                    .contains(&(cont_b as u32, EdgeKind::CallStraightLine))
            {
                add_edge(&mut blocks, call_b, cont_b, EdgeKind::CallStraightLine);
                added_ret = true;
            }
        }
        if !added_ret {
            break;
        }
    }

    // Pair `ENDCOLLECTIVE` with enclosing reaching `WARPSYNC.COLLECTIVE` regions.
    // Any non-never ENDCOLLECTIVE with no clean enclosing forward WARPSYNC.COLLECTIVE region, or with a
    // bypass path around all enclosing starts, is recorded in `unresolved_collective_pcs`.
    let compute_exec_entries = |blocks: &[BasicBlock]| -> Vec<usize> {
        if blocks.is_empty() {
            return Vec::new();
        }
        let nb = blocks.len();
        let mut visited = vec![false; nb];
        let mut entries = Vec::new();
        let mark_bfs = |root: usize, blocks: &[BasicBlock], visited: &mut [bool]| {
            let mut q = VecDeque::new();
            visited[root] = true;
            q.push_back(root);
            while let Some(b) = q.pop_front() {
                for &(s, _) in &blocks[b].succs {
                    let su = s as usize;
                    if !visited[su] {
                        visited[su] = true;
                        q.push_back(su);
                    }
                }
            }
        };
        entries.push(0);
        mark_bfs(0, blocks, &mut visited);
        let block_is_nop_only = |bi: usize| -> bool {
            (blocks[bi].start_pc..blocks[bi].end_pc)
                .all(|pc| insts[pc as usize].flags.contains(InstFlags::IS_NOP))
        };
        for bi in 1..nb {
            if visited[bi] {
                continue;
            }
            let mut comp_seen = AHashSet::new();
            let mut q = VecDeque::new();
            let mut has_non_nop = false;
            comp_seen.insert(bi);
            q.push_back(bi);
            while let Some(cur) = q.pop_front() {
                if !block_is_nop_only(cur) {
                    has_non_nop = true;
                    break;
                }
                for &(succ, _) in &blocks[cur].succs {
                    let su = succ as usize;
                    if !visited[su] && comp_seen.insert(su) {
                        q.push_back(su);
                    }
                }
            }
            if has_non_nop {
                entries.push(bi);
                mark_bfs(bi, blocks, &mut visited);
            } else {
                for cb in comp_seen {
                    visited[cb] = true;
                }
            }
        }
        entries
    };
    let bypasses_collective =
        |eb: usize, held: &[(usize, usize)], blocks: &[BasicBlock], exec_entries: &[usize]| -> bool {
            let mut unguarded_wbs = AHashSet::new();
            for &(wb, _) in held {
                let w_lpc = (blocks[wb].end_pc - 1) as usize;
                if !insts[w_lpc].guard.may_skip() {
                    unguarded_wbs.insert(wb);
                }
            }
            let mut seen = vec![false; blocks.len()];
            let mut q = VecDeque::new();
            for &b in exec_entries {
                if b < blocks.len() && !seen[b] {
                    seen[b] = true;
                    q.push_back(b);
                }
            }
            while let Some(b) = q.pop_front() {
                if b == eb {
                    return true;
                }
                let blocks_ft = unguarded_wbs.contains(&b);
                for &(succ, kind) in &blocks[b].succs {
                    if blocks_ft && kind == EdgeKind::Fallthrough {
                        continue;
                    }
                    let su = succ as usize;
                    if !seen[su] {
                        seen[su] = true;
                        q.push_back(su);
                    }
                }
            }
            false
        };
    let mut resolved_held: ahash::AHashMap<usize, Vec<(usize, usize)>> = ahash::AHashMap::new();
    let mut collective_end_pcs: ahash::AHashMap<usize, u32> = ahash::AHashMap::new();
    if !collective_ends.is_empty() {
        for &(eb, epc) in &collective_ends {
            collective_end_pcs.insert(eb, epc);
        }
        // The regions holding each ENDCOLLECTIVE, as the reference's `_collective_regions` reads them row by row
        // (`collective_holders`): every region whose W may reach it and whose rows enclose it, so it may go back to
        // each W or on to each label.
        let holders = crate::ret_proof::collective_holders(
            insts,
            |k| resolve_target(k).map(|t| t as usize),
            |k| resolve_call_target(k).map(|t| t as usize),
        );
        let mut unresolved_ends: AHashSet<usize> = AHashSet::new();
        let mut added_conv_edges: AHashSet<(usize, usize)> = AHashSet::new();
        let p2_entries = compute_exec_entries(&blocks);
        let max_iters = collective_ends.len() + 2;
        for _ in 0..max_iters {
            let mut progress = false;
            for &(eb, epc) in &collective_ends {
                if unresolved_ends.contains(&eb) {
                    continue;
                }
                let held: Vec<(usize, usize)> = match holders.get(&(epc as usize)) {
                    Some(Some(ws)) => collective_starts
                        .iter()
                        .filter(|&&(_, _, wpc, _)| ws.contains(&(wpc as usize)))
                        .map(|&(wb, lb, _, _)| (wb, lb))
                        .collect(),
                    _ => Vec::new(),
                };
                if held.is_empty() || bypasses_collective(eb, &held, &blocks, &p2_entries) {
                    resolved_held.remove(&eb);
                    if unresolved_ends.insert(eb) {
                        progress = true;
                    }
                } else {
                    resolved_held.insert(eb, held.clone());
                    for &(wb, lb) in &held {
                        if added_conv_edges.insert((eb, wb)) {
                            add_edge(&mut blocks, eb, wb, EdgeKind::ConvSync);
                            progress = true;
                        }
                        if added_conv_edges.insert((eb, lb)) {
                            add_edge(&mut blocks, eb, lb, EdgeKind::ConvSync);
                            progress = true;
                        }
                    }
                }
            }
            if !progress {
                break;
            }
        }
        for &(eb, epc) in &collective_ends {
            if unresolved_ends.contains(&eb) && !unresolved_collective_pcs.contains(&epc) {
                unresolved_collective_pcs.push(epc);
            }
        }
    }

    let remove_fallthrough_edge = |blocks: &mut [BasicBlock], src_b: usize, dst_b: usize| {
        blocks[src_b]
            .succs
            .retain(|&(d, k)| !(d == dst_b as u32 && k == EdgeKind::Fallthrough));
        blocks[dst_b]
            .preds
            .retain(|&(s, k)| !(s == src_b as u32 && k == EdgeKind::Fallthrough));
    };

    // Forward reaching-BSSY dataflow matching `barrier_flow.py:_pair_walk` + `bsync_pairs_traps`:
    // track exact reaching `BSSY` targets per barrier register `B0..B15`, scope `warp_rearm`
    // to diverged warp paths without global `every_target` injection, preserve caller barriers across
    // `CALL.ABS`, and prove unguarded `BPT.TRAP` rows noreturn when their fall-through is the sole
    // carrier of an unarmed register to a clean unguarded `BSYNC`.
    #[derive(Clone)]
    struct BssyDef {
        block: usize,
        bar: u8,
        tgt_block: usize,
    }

    #[derive(Clone, Default, PartialEq, Eq)]
    struct BssyReach {
        /// Per barrier `0..16`: `-1` = unarmed/unknown; `REARMED` = armed by a BMOV, an R2B or a BSSY that pairs with
        /// nothing; `>= 0` = index into `defs`.
        bars: [BTreeSet<i32>; 16],
    }

    impl BssyReach {
        fn entry() -> Self {
            let mut s = Self::default();
            for set in &mut s.bars {
                set.insert(-1);
            }
            s
        }

        fn join_from(&mut self, other: &Self) -> bool {
            let mut changed = false;
            for i in 0..16 {
                for &v in &other.bars[i] {
                    if self.bars[i].insert(v) {
                        changed = true;
                    }
                }
            }
            changed
        }

        fn clear_from_union(&mut self, other: &Self) {
            for i in 0..16 {
                for &v in &other.bars[i] {
                    self.bars[i].insert(v);
                }
            }
        }
    }

    struct BsyncPairingResult {
        /// For each block ending in `BSYNC`: resolved target block IDs.
        targets: Vec<BTreeSet<usize>>,
        /// Whether `bi`'s trailing `BSYNC` was unresolved.
        unres_blk: Vec<bool>,
        /// Unresolved `BSYNC` PCs (non-`Guard::Never`).
        unres_pcs: Vec<u32>,
        /// Whether any block in the pairing walk landed anywhere (`land` / `callland` / `unres`).
        landed_anywhere: bool,
        /// Whether the walk stopped at `pairing_visit_cap` before its fixed point, so every BSYNC reads unresolved.
        capped: bool,
        /// Converged block entry states (only needed if probing traps).
        in_reach: Vec<Option<BssyReach>>,
        /// Each noreturn trap's state after the BSSY, BMOV and R2B rows of its own block, which the trap ends.
        trap_exit: AHashMap<usize, BssyReach>,
        rearm: Vec<BTreeSet<i32>>,
        defs: Vec<BssyDef>,
    }

    let bmov_clobbers_bar = |inst: &TypedInst, bar: u8| -> bool {
        if inst.mnemonic == "R2B" {
            return inst.conv_bar.is_none_or(|b| b == bar);
        }
        if inst.mnemonic != "BMOV" {
            return false;
        }
        // The decoder names the barrier a BMOV re-arms in `conv_bar`, or flags one that re-arms every barrier, by the
        // reference's text rule, because no R/W annotation gives a BMOV's barrier operand an access; an annotated Bar
        // def or .CLEAR use counts too.
        let writes_bar = inst.flags.contains(sass_ir::InstFlags::BMOV_REARMS_EVERY_BAR)
            || inst.conv_bar == Some(bar)
            || inst
                .defs()
                .any(|d| matches!(d.cell, sass_ir::CellId::Bar(b) if b == bar));
        let clears_bar = inst.full_sig.contains(".CLEAR")
            && inst
                .uses()
                .any(|u| !u.port.is_guard() && matches!(u.cell, sass_ir::CellId::Bar(b) if b == bar));
        writes_bar || clears_bar
    };

    // Whether the walks read this row's re-arm. The reference re-arms through a BMOV whatever its guard, `@!PT`
    // included (barrier_flow._pair_walk gens it and only an unguarded one kills; dead_transfer drops control roots
    // alone), so a never-run BMOV re-arms but kills nothing (`may_skip`). R2B, which the reference ignores, re-arms
    // here only when it may run.
    let rearms_here = |inst: &TypedInst| {
        inst.mnemonic == "BMOV" || (inst.mnemonic == "R2B" && !inst.guard.is_never())
    };

    let bmov_clobbered_bars = |inst: &TypedInst| -> Vec<Option<u8>> {
        let mut out = Vec::new();
        if inst.mnemonic == "R2B" {
            out.push(inst.conv_bar);
            return out;
        }
        if inst.mnemonic != "BMOV" {
            return out;
        }
        if inst.flags.contains(sass_ir::InstFlags::BMOV_REARMS_EVERY_BAR) {
            out.push(None);
            return out;
        }
        if let Some(b) = inst.conv_bar.filter(|&b| (b as usize) < 16) {
            out.push(Some(b));
        }
        for d in inst.defs() {
            if let sass_ir::CellId::Bar(b) = d.cell {
                if (b as usize) < 16 {
                    out.push(Some(b));
                }
            }
        }
        if inst.full_sig.contains(".CLEAR") {
            for u in inst.uses() {
                if !u.port.is_guard() {
                    if let sass_ir::CellId::Bar(b) = u.cell {
                        if (b as usize) < 16 {
                            out.push(Some(b));
                        }
                    }
                }
            }
        }
        out
    };

    // A register-target CALL (non-.ABS, unresolved) acts like `callland`: its callee may arm `-1`.
    // A `CALL.ABS` preserves caller's barriers (`barrier_flow.py:1105-1108`).
    let is_call_land = |lpc: usize| -> bool {
        let last = &insts[lpc];
        last.flow == FlowKind::Call
            && !last.guard.is_never()
            && !last.full_sig.contains(".ABS")
            && resolve_call_target(lpc).is_none()
    };
    // The ENDCOLLECTIVEs no region holds, as paired above: the reference's `collective_regions` gives each of them
    // `own` None, and its pairing walk reads it as landing anywhere (barrier_flow.py:358-364 and 1101-1103).
    let unpaired_collective_ends: AHashSet<usize> = unresolved_collective_pcs
        .iter()
        .map(|&pc| pc as usize)
        .filter(|&pc| insts[pc].flow == FlowKind::CollectiveEnd)
        .collect();
    // A transfer the reference's walks cannot follow lands anywhere (`barrier_flow._pair_walk`'s `land` and
    // `callland`, `cfg.unknown_transfers`' `rows` and `calls`): a register-target CALL, an unresolved branch or
    // collective, an unpaired ENDCOLLECTIVE, and every live indirect branch. The reference reads an indirect branch
    // with the jump-table landings its caller files, and the scheduler's callers file none, so a table this CFG
    // proved from the ELF still lands anywhere there. The pairing follows such a table's edges and also lands the
    // branch anywhere with REARMED on every barrier (`transfer_block`), and `Cfg::landing_ret_pcs` lands every RET
    // once one exists: only this form is no less strict than either kind of caller.
    let unfollowed_transfer = |lpc: usize| -> bool {
        let last = &insts[lpc];
        if last.guard.is_never() {
            return false;
        }
        let live_indirect =
            last.flow == FlowKind::IndirectBranch && !last.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
        let is_unres_br = matches!(last.flow, FlowKind::Branch { .. } | FlowKind::CollectiveStart)
            && (last.flow != FlowKind::CollectiveStart || last.full_sig.contains(".COLLECTIVE"))
            && resolve_target(lpc).is_none();
        is_call_land(lpc) || live_indirect || is_unres_br || unpaired_collective_ends.contains(&lpc)
    };
    // The unfollowed transfers the reference's pairing reads as landing anywhere whatever its caller files: all but a
    // live indirect branch, which a caller that files its jump table's landings (sassedit's `jump_table_landings`)
    // has followed instead (sass_sched/cfg.py:137-139), and an unpaired ENDCOLLECTIVE, which Rust's stricter pairing
    // (the bypass check, a backward label) may leave unpaired where the reference pairs it.
    let unfollowed_by_every_caller_in = |blocks: &[BasicBlock]| {
        blocks.iter().any(|blk| {
            let lpc = (blk.end_pc - 1) as usize;
            unfollowed_transfer(lpc)
                && insts[lpc].flow != FlowKind::IndirectBranch
                && !unpaired_collective_ends.contains(&lpc)
        })
    };
    // The reference's ReturnProof (`ret_proof`), which the BSYNC pairing and `Cfg::landing_ret_pcs` read. It takes the
    // row each live branch, collective, BSSY and resolved CALL names, each proven jump table's landings and each paired
    // ENDCOLLECTIVE's (the pairing walk's `jumps`), and whether a register-target CALL may land anywhere.
    let tgt_of: Vec<Option<usize>> = (0..n)
        .map(|i| {
            let inst = &insts[i];
            if inst.guard.is_never() || inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE) {
                return None;
            }
            match inst.flow {
                FlowKind::Branch { .. } | FlowKind::SetSync => resolve_target(i),
                FlowKind::CollectiveStart if inst.full_sig.contains(".COLLECTIVE") => resolve_target(i),
                FlowKind::Call => resolve_call_target(i),
                _ => None,
            }
            .map(|t| t as usize)
        })
        .collect();
    let mut jumps: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, inst) in insts.iter().enumerate() {
        let live = !inst.guard.is_never() && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
        if inst.flow == FlowKind::IndirectBranch && live {
            let landings: Vec<usize> = indirect_targets_for_pc(i as u32).into_iter().map(|t| t as usize).collect();
            if !landings.is_empty() {
                jumps.push((i, landings));
            }
        }
    }
    for blk in &blocks {
        let lpc = (blk.end_pc - 1) as usize;
        if insts[lpc].flow == FlowKind::CollectiveEnd {
            let landings: Vec<usize> = blk
                .succs
                .iter()
                .filter(|&&(_, k)| k == EdgeKind::ConvSync)
                .map(|&(d, _)| blocks[d as usize].start_pc as usize)
                .collect();
            if !landings.is_empty() {
                jumps.push((lpc, landings));
            }
        }
    }
    let callee_entries: BTreeSet<usize> =
        (0..n).filter(|&i| insts[i].flow == FlowKind::Call).filter_map(|i| tgt_of[i]).collect();
    // Each resolved CALL row and its callee's entry row, and the rows a proven jump table or paired ENDCOLLECTIVE lands
    // on, which the trap-helper rule below reads before the ReturnProof takes them.
    let call_sites: Vec<(usize, usize)> =
        (0..n).filter(|&i| insts[i].flow == FlowKind::Call).filter_map(|i| tgt_of[i].map(|f| (i, f))).collect();
    let landing_rows: AHashSet<usize> = jumps.iter().flat_map(|(_, ls)| ls.iter().copied()).collect();
    let call_land_anywhere = blocks.iter().any(|blk| is_call_land((blk.end_pc - 1) as usize));
    let mut proof = ReturnProof::new(insts, &addr_to_pc, tgt_of, jumps, call_land_anywhere);
    // A CALL whose callee never returns ends its path in the reference's pairing walk (barrier_flow.py:1143-1144,
    // `ends`), so nothing it carries reaches the rows below it. Each block ending in a CALL the reference may name
    // maps to whether Rust proves it does (`definitely_never_returns`). The pairing walks drop a proven CALL's
    // straight-line edge; one Rust cannot prove lands anywhere with REARMED on every barrier (`transfer_block`), so
    // every BSYNC reads unresolved whichever way the reference goes, and no trap is proven while it stands (the
    // probe runs only when nothing landed). The probe still stops at a proven CALL.
    let mut call_ends: AHashMap<usize, bool> = AHashMap::new();
    for (bi, blk) in blocks.iter().enumerate() {
        if blk.succs.iter().any(|&(_, k)| k == EdgeKind::CallStraightLine) {
            let c = (blk.end_pc - 1) as usize;
            if proof.may_never_return(c) {
                call_ends.insert(bi, proof.definitely_never_returns(c));
            }
        }
    }
    // The RETs some callee's proof ties to its CALLs, by callee entry row: the pairing returns these below the CALLs,
    // and every other RET lands anywhere there (barrier_flow._pair_walk's `ret_edges`, 1269-1271).
    let mut proven_for: AHashMap<usize, Vec<usize>> = AHashMap::new();
    // The live RETs in some callee's region: the only ones the reference's proof may tie, which needs `i in region`.
    // Rust's proof ties fewer of them than the reference's (ret_proof.rs's header), so this, not `proven`, says which
    // RETs the reference may keep inside their callee.
    let mut region_ret_rows: AHashSet<usize> = AHashSet::new();
    for &f in &callee_entries {
        let Some(region) = proof.region(f) else { continue };
        for k in (0..n).filter(|&k| region[k] && live_ret(&insts[k])) {
            region_ret_rows.insert(k);
            if proof.proven(f, k) {
                proven_for.entry(f).or_default().push(k);
            }
        }
    }

    // barrier_flow.py:1210-1250 (`trap_helpers`): {callee entry row: its RET row} for the helpers that only trap, whose
    // RET no path reaches once `noreturn`'s traps end their paths; empty unless every callee the function names is one.
    // A helper is three rows: a trap in `noreturn`, the zero of the return pc's high half (`IMAD_MOV_ZERO`), and an
    // unguarded RET.REL through the register below it, to pc 0, the function's first. An unconditional transfer lies
    // above it, each CALL of it lies straight below its bake, no jump lands on the helper or on a CALL of it, and every
    // BSSY's label is one the reference reads.
    let some_bssy_label_unread =
        insts.iter().any(|i| !i.guard.is_never() && i.flags.contains(InstFlags::BSSY_LABEL_UNREAD));
    // a CALL.ABS, a register-target CALL or any other call root names a callee that is no helper here
    let some_call_unnamed = (0..n).any(|i| {
        let m = insts[i].mnemonic.as_str();
        !insts[i].guard.is_never() && (m.starts_with("CALL") || m == "JCAL") && !call_sites.iter().any(|&(c, _)| c == i)
    });
    // barrier_flow's `_falls_through` per row, which a guard, a predicate operand or a `.DIV`/`.CONV` keeps true
    let falls_through: Vec<bool> = (0..n).map(|q| proof.falls_through(q)).collect();
    // The CALLs below which the reference's walk from a callee stops (`ends`, barrier_flow.py:1143-1144):
    // `may_never_return` names every CALL `call_never_returns` names and maybe more, so this walk reaches no row the
    // reference's does not.
    let call_may_end: Vec<bool> = (0..n).map(|c| insts[c].flow == FlowKind::Call && proof.may_never_return(c)).collect();
    let baked_straight_above = |c: usize| {
        c > 0
            && !landing_rows.contains(&c)
            && !insts[c - 1].guard.may_skip()
            && insts[c - 1].mov_literal.is_some_and(|(_, at)| addr_to_pc.get(&(at as u64)) == Some(&(c as u32 + 1)))
    };
    let trap_helpers = |noreturn: &AHashSet<usize>| -> AHashMap<usize, usize> {
        if noreturn.is_empty() || some_bssy_label_unread || some_call_unnamed || insts[0].addr != 0 {
            return AHashMap::new();
        }
        let mut callers: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(c, f) in &call_sites {
            callers.entry(f).or_default().push(c);
        }
        let mut helpers = AHashMap::new();
        for (&f, its_calls) in &callers {
            let k = f + 2;
            let zeroed = |r: usize| {
                let zero = &insts[r];
                (!zero.guard.may_skip() && zero.flags.contains(InstFlags::IMAD_MOV_ZERO))
                    .then(|| zero.defs().find_map(|a| if let sass_ir::CellId::Reg(d) = a.cell { Some(d) } else { None }))
                    .flatten()
            };
            let helper = f > 0
                && k < n
                && noreturn.contains(&f)
                && !falls_through[f - 1]
                && (f..=k).all(|r| !landing_rows.contains(&r))
                && insts[k].flow == FlowKind::Ret
                && !insts[k].guard.may_skip()
                && insts[k].full_sig.contains(".REL")
                && insts[k].branch_target.is_some()
                && ret_rel_base_ok(insts, k)
                && ret_register(&insts[k]).is_some_and(|r| zeroed(f + 1) == Some(r + 1))
                && its_calls.iter().all(|&c| baked_straight_above(c));
            if !helper {
                return AHashMap::new();
            }
            helpers.insert(f, k);
        }
        helpers
    };
    // The RETs the pairing returns below their CALLs once `noreturn`'s traps end their paths (barrier_flow.py
    // `ret_edges`, 1259-1271): a RET a callee's proof ties to its CALLs that a walk from the callee reaches with those
    // traps ended, or that is the callee's trap helper's. Every other live RET lands anywhere. The walk runs with no
    // trap ended too, as the reference's `rows_from` does: the proof's region also resumes at a BREAK's or BSYNC's
    // labels and passes CALLs that never return, so a RET it proves may be one no walk from the callee reaches.
    let ret_tied = |blocks_snap: &[BasicBlock], noreturn: &AHashSet<usize>| -> Vec<bool> {
        let helpers = trap_helpers(noreturn);
        let mut tied = vec![false; n];
        for (&f, rets) in &proven_for {
            let mut seen = vec![false; blocks_snap.len()];
            let mut stack = vec![block_of_pc[f] as usize];
            while let Some(b) = stack.pop() {
                if std::mem::replace(&mut seen[b], true) {
                    continue;
                }
                let lpc = (blocks_snap[b].end_pc - 1) as usize;
                let stop_ft = noreturn.contains(&lpc);
                // nothing comes back below a CALL whose callee may never return: only its callee goes on
                let ends = call_may_end[lpc];
                for &(s, kind) in &blocks_snap[b].succs {
                    let below = matches!(kind, EdgeKind::Fallthrough | EdgeKind::CallSkip | EdgeKind::CallStraightLine);
                    // The walk follows no ConvSync edge. During the pairing only ENDCOLLECTIVE's exist; after it an
                    // unresolved BSYNC resumes at every BSSY target of its barrier, wider than the reference's
                    // `reach`. So the walk ties no more RETs at the end than during the pairing (`landing_ret_pcs`).
                    if kind != EdgeKind::CallReturn
                        && kind != EdgeKind::ConvSync
                        && !(stop_ft && kind == EdgeKind::Fallthrough)
                        && !(ends && below)
                    {
                        stack.push(s as usize);
                    }
                }
                // a path through any other CALL goes on below it too (rows_from enters callees, and stops below a CALL
                // only in `ends`)
                if insts[lpc].flow == FlowKind::Call && !ends && lpc + 1 < n {
                    stack.push(block_of_pc[lpc + 1] as usize);
                }
            }
            for &k in rets {
                if seen[block_of_pc[k] as usize] || helpers.get(&f) == Some(&k) {
                    tied[k] = true;
                }
            }
        }
        tied
    };

    // The BSYNCs the reference pairs with a linear BSSY: the last BSSY of the same barrier above it, in row order and
    // whatever its guard, names a row (barrier_flow.py:1111-1113, 1131-1132). A never-run row is a NOP there
    // (sass_sched/cfg.py's `dead_transfer`), so it neither sets nor resets the last BSSY.
    let mut linear_paired: AHashSet<usize> = AHashSet::new();
    let mut last_bssy_names_row = [false; 16];
    for (pc, inst) in insts.iter().enumerate() {
        let Some(b) = inst.conv_bar.map(|bar| bar as usize).filter(|&b| b < 16) else {
            continue;
        };
        if inst.guard.is_never() {
            continue;
        }
        if inst.flow == FlowKind::SetSync {
            // a BSSY whose label the reference never reads pairs with no row (`_barrier_defs` gives it None)
            last_bssy_names_row[b] =
                !inst.flags.contains(InstFlags::BSSY_LABEL_UNREAD) && resolve_target(pc).is_some();
        } else if inst.flow == FlowKind::Sync && last_bssy_names_row[b] {
            linear_paired.insert(pc);
        }
    }

    // Record the limit on any walk, including the probes used to prove noreturn traps.
    let mut bsync_pairing_cap = None;
    let mut compute_bsync_pairing = |blocks_snap: &[BasicBlock],
                                     noreturn_traps: &AHashSet<usize>|
     -> BsyncPairingResult {
        // the RETs this walk returns below their CALLs, with `noreturn_traps` ending their paths
        let tied_now = ret_tied(blocks_snap, noreturn_traps);
        let nb = blocks_snap.len();
        let mut defs: Vec<BssyDef> = Vec::new();
        let mut def_of_pc: AHashMap<usize, i32> = AHashMap::new();
        let mut all_defs_of_bar: [Vec<i32>; 16] = Default::default();
        for (pc, inst) in insts.iter().enumerate() {
            if inst.flow == FlowKind::SetSync {
                // A BSSY whose label the reference never reads defines nothing it can pair (`BSSY_LABEL_UNREAD`).
                let label = if inst.flags.contains(InstFlags::BSSY_LABEL_UNREAD) { None } else { resolve_target(pc) };
                if let (Some(bar), Some(tgt)) = (inst.conv_bar, label) {
                    if (bar as usize) < 16 {
                        let id = defs.len() as i32;
                        let bi = block_of_pc[pc] as usize;
                        let tb = block_of_pc[tgt as usize] as usize;
                        defs.push(BssyDef {
                            block: bi,
                            bar,
                            tgt_block: tb,
                        });
                        def_of_pc.insert(pc, id);
                        all_defs_of_bar[bar as usize].push(id);
                    }
                }
            }
        }

        // The rows that arm each barrier with REARMED, as (block, mark): its BMOVs, and its BSSYs whose target names no
        // row. The reference's `defbits` hold each such row's own bit beside each BSSY's, so the re-arm walk
        // below counts them as it counts a BSSY (barrier_flow.py:1387-1419).
        let mut rearmed_of_bar: [Vec<(usize, i32)>; 16] = Default::default();
        for (pc, inst) in insts.iter().enumerate() {
            if inst.mnemonic == "BMOV" && rearms_here(inst) {
                for b in 0..16u8 {
                    if bmov_clobbers_bar(inst, b) {
                        rearmed_of_bar[b as usize].push((block_of_pc[pc] as usize, REARMED));
                    }
                }
            } else if inst.flow == FlowKind::SetSync && !inst.guard.is_never() && !def_of_pc.contains_key(&pc) {
                if let Some(b) = inst.conv_bar.filter(|&b| (b as usize) < 16) {
                    rearmed_of_bar[b as usize].push((block_of_pc[pc] as usize, REARMED));
                }
            }
        }

        let mut in_callee_blocks: AHashSet<usize> = AHashSet::new();
        let mut ret_edge_mask: AHashMap<(usize, usize), BssyReach> = AHashMap::new();
        let mut callee_cache: AHashMap<usize, (Vec<usize>, BssyReach)> = AHashMap::new();
        // Each callee's walk blocks and return edges, so the pairing can open them all once its walk lands (below).
        let mut callees_of_block: AHashMap<usize, Vec<usize>> = AHashMap::new();
        let mut ret_edges_of_callee: AHashMap<usize, Vec<(usize, usize)>> = AHashMap::new();
        for &(_call_b, callee_b, cont_opt, _) in &resolved_call_sites {
            let entry_tuple = callee_cache.entry(callee_b).or_insert_with(|| {
                let mut seen_c = AHashSet::new();
                let mut q_c = VecDeque::new();
                let mut rets_c = Vec::new();
                let mut cgen = BssyReach::default();
                seen_c.insert(callee_b);
                q_c.push_back(callee_b);
                while let Some(b) = q_c.pop_front() {
                    let blk = &blocks_snap[b];
                    let lpc = (blk.end_pc - 1) as usize;
                    if live_ret(&insts[lpc]) {
                        rets_c.push(b);
                    }
                    for pc in blk.start_pc..blk.end_pc {
                        let ins = &insts[pc as usize];
                        if ins.flow == FlowKind::SetSync && !ins.guard.is_never() {
                            if let Some(&id) = def_of_pc.get(&(pc as usize)) {
                                cgen.bars[defs[id as usize].bar as usize].insert(id);
                            } else if let Some(b) = ins.conv_bar.filter(|&b| (b as usize) < 16) {
                                // A BSSY whose target names no row: its own bit returns to the caller too.
                                cgen.bars[b as usize].insert(REARMED);
                            }
                        } else if rearms_here(ins) {
                            for bar_opt in bmov_clobbered_bars(ins) {
                                if let Some(bar) = bar_opt {
                                    if (bar as usize) < 16 {
                                        cgen.bars[bar as usize].insert(REARMED);
                                    }
                                } else {
                                    for s in &mut cgen.bars {
                                        s.insert(REARMED);
                                    }
                                }
                            }
                        }
                    }
                    let stop_ft = noreturn_traps.contains(&lpc);
                    for &(succ, kind) in &blk.succs {
                        if kind == EdgeKind::CallReturn || (stop_ft && kind == EdgeKind::Fallthrough) {
                            continue;
                        }
                        let su = succ as usize;
                        if seen_c.insert(su) {
                            q_c.push_back(su);
                        }
                    }
                    // The reference's `rows_from` goes on at a BSYNC's `reach` (barrier_flow.py:1189-1193), and the
                    // pairing has no resume edge yet, so the walk goes on at every BSSY target of the BSYNC's
                    // barrier, all `reach` may name. Where `reach` is unresolved, `rows_from` reads every row; the
                    // pairing walk then lifts this mask from the callee's return edges (`unmasked_ret_edges`).
                    let last = &insts[lpc];
                    if last.flow == FlowKind::Sync && !last.guard.is_never() {
                        if let Some(b) = last.conv_bar.filter(|&b| (b as usize) < 16) {
                            for &id in &all_defs_of_bar[b as usize] {
                                let tb = defs[id as usize].tgt_block;
                                if seen_c.insert(tb) {
                                    q_c.push_back(tb);
                                }
                            }
                        }
                    }
                }
                for b in seen_c {
                    in_callee_blocks.insert(b);
                    callees_of_block.entry(b).or_default().push(callee_b);
                }
                (rets_c, cgen)
            });
            let (ref rets_c, ref cgen) = *entry_tuple;
            if let Some(cont_b) = cont_opt {
                let edges = ret_edges_of_callee.entry(callee_b).or_default();
                edges.extend(rets_c.iter().map(|&ret_b| (ret_b, cont_b)));
                if cgen.bars.iter().any(|s| !s.is_empty()) {
                    for &ret_b in rets_c {
                        ret_edge_mask.entry((ret_b, cont_b)).or_default().join_from(cgen);
                    }
                }
            }
        }

        let unresolved_set = |tgts: &BTreeSet<i32>, lpc: usize| -> bool {
            (!tgts.iter().any(|&v| v >= 0) || tgts.iter().any(|&v| v < 0)) && !insts[lpc].guard.is_never()
        };

        // Once a transfer no walk follows exists anywhere, the pairing's ReturnProof, which reads `land` as its
        // `anywhere` (barrier_flow.py:1106), proves no RET stays inside its callee (`_entered_by_calls` fails,
        // 840-841), so every live RET lands anywhere in the pairing. `Cfg::landing_ret_pcs` follows
        // `cfg.unknown_transfers` instead, whose ReturnProof reads no such transfer.
        let unfollowed_anywhere = blocks_snap.iter().any(|blk| unfollowed_transfer((blk.end_pc - 1) as usize));
        // Whether the reference's pairing proof ties no RET in every caller (`_entered_by_calls` fails once its
        // `anywhere` holds a row, barrier_flow.py:840-841, which `land` fills at 1093-1106).
        let proof_ties_nothing = unfollowed_by_every_caller_in(blocks_snap);
        // The live RETs that land anywhere (`land`'s RETs), grown below as the pairing learns them.
        let ret_lands: Vec<std::cell::Cell<bool>> = vec![std::cell::Cell::new(false); nb];

        let mut in_reach: Vec<Option<BssyReach>> = vec![None; nb];
        let mut rearm: Vec<BTreeSet<i32>> = vec![BTreeSet::new(); nb];
        let mut anyw: Option<BssyReach> = None;
        let mut landed = false;
        // `_pair_walk`'s dead roots: the first block of each piece no walk reached while the function still looked
        // closed, in row order, and the blocks each runs into. They enter unarmed once the function proves open.
        let mut dead_roots: Vec<usize> = Vec::new();
        let mut dead_cover = vec![false; nb];
        let mut next_root = 0usize;

        in_reach[0] = Some(BssyReach::entry());
        let mut queued = vec![false; nb];
        let mut work = VecDeque::new();
        work.push_back(0usize);
        queued[0] = true;

        let push_blk = |b: usize, work: &mut VecDeque<usize>, queued: &mut [bool]| {
            if !queued[b] {
                queued[b] = true;
                work.push_back(b);
            }
        };

        // One row's arm of the pairing state: a BSSY arms its definition, or REARMED when its target names no row
        // (the reference still gives it a bit of its own, which lands anywhere but is no entry bit); a BMOV or R2B
        // arms its re-arm mark. A row that may not skip kills first. False for a row that arms nothing.
        let arm_row = |st: &mut BssyReach, pc: usize| -> bool {
            let inst = &insts[pc];
            if inst.flow == FlowKind::SetSync && !inst.guard.is_never() {
                if let Some(b) = inst.conv_bar.map(|bar| bar as usize).filter(|&b| b < 16) {
                    if !inst.guard.may_skip() {
                        st.bars[b].clear();
                    }
                    st.bars[b].insert(def_of_pc.get(&pc).copied().unwrap_or(REARMED));
                }
                true
            } else if rearms_here(inst) {
                for bar_opt in bmov_clobbered_bars(inst) {
                    match bar_opt {
                        Some(bar) if (bar as usize) < 16 => {
                            if !inst.guard.may_skip() {
                                st.bars[bar as usize].clear();
                            }
                            st.bars[bar as usize].insert(REARMED);
                        }
                        Some(_) => {}
                        None => {
                            // The reference's unguarded every-barrier BMOV kills each register (barrier_flow.py:1133-1140).
                            for s in &mut st.bars {
                                if !inst.guard.may_skip() {
                                    s.clear();
                                }
                                s.insert(REARMED);
                            }
                        }
                    }
                }
                true
            } else {
                false
            }
        };

        // A block's walk from `st`. `land` is what an anywhere landing carries, and it joins at every block start of
        // the reference's, which starts one after each BSSY and BMOV row too, so a landing reaches a BSYNC past a BSSY
        // earlier in this block.
        let transfer_block = |bi: usize,
                              mut st: BssyReach,
                              rearm_bi: &BTreeSet<i32>,
                              land: Option<&BssyReach>|
         -> (BssyReach, Option<BTreeSet<i32>>, bool, bool) {
            let blk = &blocks_snap[bi];
            if let Some(a) = land {
                st.clear_from_union(a);
            }
            for pc in blk.start_pc..blk.end_pc {
                if !arm_row(&mut st, pc as usize) {
                    continue;
                }
                if let Some(a) = land {
                    st.clear_from_union(a);
                }
            }
            let lpc = (blk.end_pc - 1) as usize;
            let last = &insts[lpc];
            let mut bsync_set: Option<BTreeSet<i32>> = None;
            let mut bsync_unres = false;
            // a never-run BSYNC is a NOP to the reference (`dead_transfer`, sass_sched/cfg.py:152): no resume
            if last.flow == FlowKind::Sync && !last.guard.is_never() {
                if let Some(bar) = last.conv_bar {
                    if (bar as usize) < 16 {
                        let mut comb = st.bars[bar as usize].clone();
                        comb.extend(rearm_bi.iter().copied());
                        bsync_unres = unresolved_set(&comb, lpc);
                        bsync_set = Some(comb);
                    } else {
                        bsync_unres = true;
                    }
                } else {
                    bsync_unres = true;
                }
            }
            let mut lands = blk.has_opaque_indirect || unfollowed_transfer(lpc) || bsync_unres || ret_lands[bi].get();
            // Landings the reference may not make carry REARMED, so the function they open reads every BSYNC
            // unresolved, as the reference's closed one may: a live indirect branch, tabled or not (a caller that
            // files its table has the reference follow it and land nothing), an unpaired ENDCOLLECTIVE (Rust's pairing is
            // stricter than `_collective_regions`), and every unresolved BSYNC. Rust's resume state may hold a
            // re-arm the reference's does not: an R2B's, which the reference ignores, or a callee BMOV that only
            // Rust's wider callee walk (every BSSY target of a BSYNC's barrier) returns to the caller. No narrower
            // test tells those BSYNCs from the ones the reference also reads unresolved.
            let landing_the_reference_may_not_make = (insts[lpc].flow == FlowKind::IndirectBranch && unfollowed_transfer(lpc))
                || unpaired_collective_ends.contains(&lpc)
                || bsync_unres;
            if is_call_land(lpc) {
                st = BssyReach::entry();
            }
            // Past a CALL the reference may end (`ends`) but Rust cannot prove it does, the reference either reaches
            // nothing below it or walks on; this walk must be no less strict than either. So the CALL lands anywhere
            // with REARMED on every barrier: every BSYNC reads unresolved, and nothing landed proves a trap.
            // A RET this walk lands may be one the reference ties when it lies in a callee's region: Rust's proof ties
            // fewer RETs, and `ret_tied` follows no BSYNC resume edge where `rows_from` follows `reach`. Its landing
            // then opens the function where the reference's stays closed, so it lands with REARMED on every barrier
            // too, and a BSYNC the reference never reaches reads unresolved here as well. Once a transfer the reference
            // follows in no caller exists, its proof ties nothing (barrier_flow.py:840-841, `land` at 1093-1106) and
            // lands every RET with its own state, as this walk does. A live indirect branch alone is not enough: a
            // caller that files its jump table follows it, and its proof may still tie the RET.
            let may_be_tied = ret_lands[bi].get() && !proof_ties_nothing && region_ret_rows.contains(&lpc);
            if call_ends.get(&bi) == Some(&false) || may_be_tied || landing_the_reference_may_not_make {
                for s in &mut st.bars {
                    s.insert(REARMED);
                }
                lands = true;
            }
            (st, bsync_set, bsync_unres, lands)
        };

        let any_call_land = (0..n).any(|pc| is_call_land(pc));
        let mut open_callees: AHashSet<usize> = AHashSet::new();
        let mut unmasked_ret_edges: AHashSet<(usize, usize)> = AHashSet::new();
        let mut total_iters = 0usize;
        let max_iters = pairing_visit_cap(nb);
        loop {
            while let Some(bi) = work.pop_front() {
                queued[bi] = false;
                total_iters += 1;
                if total_iters > max_iters {
                    break;
                }
                let Some(cur) = in_reach[bi].clone() else {
                    continue;
                };
                let (out, bsync_set, _bsync_unres, lands) = transfer_block(bi, cur, &rearm[bi], anyw.as_ref());
                // The reference's `rows_from(f)` is None once the callee's walk meets a row that lands or an
                // unresolved BSYNC, and f's returns then carry every row's gen (barrier_flow.py:1187-1192,
                // 1262-1268), marks another CALL of f brought in included. From then on f's return edges carry
                // every such mark of the state, and its RET blocks run again to send it.
                if lands {
                    for &f in callees_of_block.get(&bi).map(Vec::as_slice).unwrap_or(&[]) {
                        if !open_callees.insert(f) {
                            continue;
                        }
                        for &(ret_b, cont_b) in ret_edges_of_callee.get(&f).map(Vec::as_slice).unwrap_or(&[]) {
                            unmasked_ret_edges.insert((ret_b, cont_b));
                            if in_reach[ret_b].is_some() {
                                push_blk(ret_b, &mut work, &mut queued);
                            }
                        }
                    }
                }
                if lands {
                    let grew_anyw = match &mut anyw {
                        None => {
                            anyw = Some(out.clone());
                            true
                        }
                        Some(a) => a.join_from(&out),
                    };
                    if grew_anyw || !landed {
                        landed = true;
                        let a_ref = anyw.as_ref().unwrap();
                        for j in 0..nb {
                            match &mut in_reach[j] {
                                None => {
                                    in_reach[j] = Some(a_ref.clone());
                                    push_blk(j, &mut work, &mut queued);
                                }
                                Some(prev) => {
                                    if prev.join_from(a_ref) {
                                        push_blk(j, &mut work, &mut queued);
                                    }
                                }
                            }
                        }
                    }
                }
                let lpc = (blocks_snap[bi].end_pc - 1) as usize;
                let stop_fallthrough = noreturn_traps.contains(&lpc);
                for &(succ, kind) in &blocks_snap[bi].succs {
                    if stop_fallthrough && kind == EdgeKind::Fallthrough {
                        continue;
                    }
                    let su = succ as usize;
                    if kind == EdgeKind::CallReturn {
                        let mut filtered = BssyReach::default();
                        let mut any_f = false;
                        if unmasked_ret_edges.contains(&(bi, su)) {
                            // every mark a row's gen may hold: every BSSY and re-arm mark, and the entry mark only
                            // where a register-target CALL lands with it (`callland`)
                            filtered = out.clone();
                            if !any_call_land {
                                for s in &mut filtered.bars {
                                    s.remove(&-1);
                                }
                            }
                            any_f = filtered.bars.iter().any(|s| !s.is_empty());
                        } else {
                            let Some(mask) = ret_edge_mask.get(&(bi, su)) else {
                                continue;
                            };
                            for b in 0..16 {
                                for &v in &out.bars[b] {
                                    if mask.bars[b].contains(&v) {
                                        filtered.bars[b].insert(v);
                                        any_f = true;
                                    }
                                }
                            }
                        }
                        if !any_f {
                            continue;
                        }
                        match &mut in_reach[su] {
                            None => {
                                in_reach[su] = Some(filtered);
                                push_blk(su, &mut work, &mut queued);
                            }
                            Some(prev) => {
                                if prev.join_from(&filtered) {
                                    push_blk(su, &mut work, &mut queued);
                                }
                            }
                        }
                        continue;
                    }
                    // a proven CALL ends the path; past an unproven one `out` already carries REARMED and lands
                    if kind == EdgeKind::CallStraightLine && call_ends.get(&bi) == Some(&true) {
                        continue;
                    }
                    let carried = &out;
                    match &mut in_reach[su] {
                        None => {
                            in_reach[su] = Some(carried.clone());
                            push_blk(su, &mut work, &mut queued);
                        }
                        Some(prev) => {
                            if prev.join_from(carried) {
                                push_blk(su, &mut work, &mut queued);
                            }
                        }
                    }
                }
                if let Some(ref set) = bsync_set {
                    for &id in set {
                        if id >= 0 {
                            let tb = defs[id as usize].tgt_block;
                            match &mut in_reach[tb] {
                                None => {
                                    in_reach[tb] = Some(out.clone());
                                    push_blk(tb, &mut work, &mut queued);
                                }
                                Some(prev) => {
                                    if prev.join_from(&out) {
                                        push_blk(tb, &mut work, &mut queued);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // A block no walk reached (`_pair_walk`'s unreached roots, barrier_flow.py:1455-1474): once the function is
            // open (something landed anywhere, or a transfer no walk follows or a landing RET exists anywhere, the
            // reference's `landed`, `callland` and `land`), the first such block in row order enters unarmed, and its
            // walk runs before the next is chosen. While the function looks closed, it and the blocks it runs into
            // (its fall-through, a BSYNC's included, and every edge but a return) wait as a dead root.
            if total_iters <= max_iters {
                let open = landed || unfollowed_anywhere || ret_lands.iter().any(|c| c.get());
                let mut entered = false;
                while next_root < nb {
                    if in_reach[next_root].is_some() || dead_cover[next_root] {
                        next_root += 1;
                        continue;
                    }
                    if open {
                        in_reach[next_root] = Some(BssyReach::entry());
                        push_blk(next_root, &mut work, &mut queued);
                        entered = true;
                        break;
                    }
                    dead_roots.push(next_root);
                    let mut stack = vec![next_root];
                    while let Some(i) = stack.pop() {
                        if dead_cover[i] || in_reach[i].is_some() {
                            continue;
                        }
                        dead_cover[i] = true;
                        let blk = &blocks_snap[i];
                        let lpc = (blk.end_pc - 1) as usize;
                        if insts[lpc].flow == FlowKind::Sync && (blk.end_pc as usize) < insts.len() {
                            stack.push(block_of_pc[blk.end_pc as usize] as usize);
                        }
                        // The reference's cover stops at its `stop` rows, a proven CALL's end among them
                        // (barrier_flow.py:1471), so the block below that CALL is a dead root of its own.
                        let stop_ft = noreturn_traps.contains(&lpc);
                        let call_ends_here = call_ends.get(&i) == Some(&true);
                        for &(s, k) in &blk.succs {
                            if k != EdgeKind::CallReturn
                                && !(stop_ft && k == EdgeKind::Fallthrough)
                                && !(call_ends_here && k == EdgeKind::CallStraightLine)
                            {
                                stack.push(s as usize);
                            }
                        }
                    }
                }
                if entered {
                    continue;
                }
            }

            // The RETs that land anywhere (`land`'s RETs): every live RET once a transfer no walk follows exists, or
            // once a walk from the entry that enters no callee meets a RET or an unresolved BSYNC (the function
            // returns itself, `toplevel()`), and else each live RET no resolved CALL returns from or no callee's
            // ReturnProof ties to its CALLs and a walk from the callee reaches (`ret_tied`). Landings only grow, so the pairing reruns until no RET
            // is new.
            if total_iters <= max_iters {
                let all_land = unfollowed_anywhere
                    || entry_meets_ret_or(blocks_snap, insts, &is_call_site, noreturn_traps, |b, more| {
                        if insts[(blocks_snap[b].end_pc - 1) as usize].flow != FlowKind::Sync {
                            return false;
                        }
                        let Some(cur) = in_reach[b].clone() else {
                            return false;
                        };
                        let (_, bset, bunres, _) = transfer_block(b, cur, &rearm[b], anyw.as_ref());
                        more.extend(bset.iter().flatten().filter(|&&id| id >= 0).map(|&id| defs[id as usize].tgt_block));
                        bunres
                    });
                let mut grew = false;
                let landing_rets = landing_ret_blocks(blocks_snap, insts, all_land, &tied_now);
                for (b, landing) in landing_rets.into_iter().enumerate() {
                    if landing && !ret_lands[b].replace(true) {
                        // A landing RET no walk reached still lands, carrying nothing armed: the reference walks its
                        // block from an empty state (barrier_flow.py:1484-1487), and its landing opens the function.
                        if in_reach[b].is_none() {
                            in_reach[b] = Some(BssyReach::default());
                        }
                        grew = true;
                        push_blk(b, &mut work, &mut queued);
                    }
                }
                if grew {
                    continue;
                }
            }

            // The dead roots enter unarmed once the function proves open (barrier_flow.py:1488-1494).
            if total_iters <= max_iters
                && !dead_roots.is_empty()
                && (landed || unfollowed_anywhere || ret_lands.iter().any(|c| c.get()))
            {
                for r in dead_roots.drain(..) {
                    match &mut in_reach[r] {
                        None => in_reach[r] = Some(BssyReach::entry()),
                        Some(prev) => {
                            prev.join_from(&BssyReach::entry());
                        }
                    }
                    push_blk(r, &mut work, &mut queued);
                }
                dead_cover.fill(false);
                continue;
            }

            // Scoped `warp_rearm`: if a diverged lane leaves a BSSY region and re-arms the same barrier
            // `b` before reaching `BSYNC kb`, add that re-arming definition to `rearm[kb]`.
            let mut grew_rearm = false;
            let mut pending_rearm: Vec<(usize, i32)> = Vec::new();
            if total_iters <= max_iters {
                let bsync_succs_of = |i: usize, rets_too: bool| -> Option<Vec<usize>> {
                    let cur = in_reach[i].clone()?;
                    let (_, bset, bunres, lands) = transfer_block(i, cur, &rearm[i], anyw.as_ref());
                    let lpc = (blocks_snap[i].end_pc - 1) as usize;
                    if lands || bunres {
                        return None;
                    }
                    let stop_ft = noreturn_traps.contains(&lpc);
                    let mut ss: Vec<usize> = blocks_snap[i]
                        .succs
                        .iter()
                        .filter(|&&(s, k)| {
                            !(stop_ft && k == EdgeKind::Fallthrough)
                                && !(k == EdgeKind::CallStraightLine && call_ends.get(&i) == Some(&true))
                                && (k != EdgeKind::CallReturn
                                    || (rets_too
                                        && (ret_edge_mask.contains_key(&(i, s as usize))
                                            || unmasked_ret_edges.contains(&(i, s as usize)))))
                        })
                        .map(|&(s, _)| s as usize)
                        .collect();
                    if let Some(set) = bset {
                        for &id in &set {
                            if id >= 0 {
                                let tb = defs[id as usize].tgt_block;
                                if !ss.contains(&tb) {
                                    ss.push(tb);
                                }
                            }
                        }
                    }
                    Some(ss)
                };

                for kb in 0..nb {
                    let lpc = (blocks_snap[kb].end_pc - 1) as usize;
                    let last = &insts[lpc];
                    if last.flow != FlowKind::Sync || last.guard.is_never() || in_reach[kb].is_none() {
                        continue;
                    }
                    let Some(b) = last.conv_bar.filter(|&x| (x as usize) < 16) else {
                        continue;
                    };
                    let mut kb_cur = in_reach[kb].clone().unwrap();
                    if let Some(ref a) = anyw {
                        kb_cur.clear_from_union(a);
                    }
                    let mut mine = kb_cur.bars[b as usize].clone();
                    mine.extend(rearm[kb].iter().copied());
                    let has_more = all_defs_of_bar[b as usize].iter().any(|id| !mine.contains(id))
                        || rearmed_of_bar[b as usize].iter().any(|(_, m)| !mine.contains(m));
                    if !has_more {
                        continue;
                    }
                    let start: Vec<usize> = mine
                        .iter()
                        .filter(|&&id| id >= 0)
                        .map(|&id| defs[id as usize].block)
                        .collect();
                    if start.is_empty() {
                        continue;
                    }
                    // once some callee's `rows_from` is None, the reference's `inrows` holds every row
                    let rets_too =
                        !open_callees.is_empty() || start.iter().any(|&sb| in_callee_blocks.contains(&sb));
                    let mut front = start;
                    let mut vis: AHashSet<usize> = AHashSet::new();
                    vis.insert(kb);
                    let mut found_defs: Vec<i32> = Vec::new();
                    let mut aborted = false;
                    while let Some(i) = front.pop() {
                        if !vis.insert(i) {
                            continue;
                        }
                        if i != kb {
                            let blk = &blocks_snap[i];
                            for pc in blk.start_pc..blk.end_pc {
                                let ins = &insts[pc as usize];
                                if ins.flow == FlowKind::SetSync
                                    && !ins.guard.is_never()
                                    && ins.conv_bar == Some(b)
                                {
                                    found_defs.push(def_of_pc.get(&(pc as usize)).copied().unwrap_or(REARMED));
                                } else if rearms_here(ins) && bmov_clobbers_bar(ins, b) {
                                    found_defs.push(REARMED);
                                }
                            }
                        }
                        match bsync_succs_of(i, rets_too) {
                            None => {
                                aborted = true;
                                break;
                            }
                            Some(ss) => {
                                for s in ss {
                                    if !vis.contains(&s) {
                                        front.push(s);
                                    }
                                }
                            }
                        }
                    }
                    if aborted {
                        for &id in &all_defs_of_bar[b as usize] {
                            let db = defs[id as usize].block;
                            if in_reach[db].is_some() && !mine.contains(&id) {
                                pending_rearm.push((kb, id));
                            }
                        }
                        for &(db, mark) in &rearmed_of_bar[b as usize] {
                            if in_reach[db].is_some() && !mine.contains(&mark) {
                                pending_rearm.push((kb, mark));
                            }
                        }
                    } else {
                        for id in found_defs {
                            if !mine.contains(&id) {
                                pending_rearm.push((kb, id));
                            }
                        }
                    }
                }
            }
            for (kb, id) in pending_rearm {
                if rearm[kb].insert(id) {
                    grew_rearm = true;
                    push_blk(kb, &mut work, &mut queued);
                }
            }
            if !grew_rearm {
                break;
            }
        }

        // A walk stopped at its cap missed what its later visits would have learned: a landing RET, an unreached root, a
        // re-arm. The reference's walk has no cap and always reaches its fixed point (barrier_flow.py:1435-1498), so
        // a capped walk fails closed and reads every live BSYNC as unresolved, reached or not.
        let capped = total_iters > max_iters;
        if capped {
            bsync_pairing_cap = Some(max_iters);
        }
        // Each noreturn trap's state after its own block's rows, which a trap ends (see the block split).
        let mut trap_exit: AHashMap<usize, BssyReach> = AHashMap::new();
        for &t in noreturn_traps {
            let blk = &blocks_snap[block_of_pc[t] as usize];
            let Some(mut st) = in_reach[block_of_pc[t] as usize].clone() else {
                continue;
            };
            for pc in blk.start_pc..blk.end_pc {
                arm_row(&mut st, pc as usize);
            }
            trap_exit.insert(t, st);
        }
        let mut targets = vec![BTreeSet::new(); nb];
        let mut unres_blk = vec![false; nb];
        let mut unres_pcs = Vec::new();
        for bi in 0..nb {
            let lpc = (blocks_snap[bi].end_pc - 1) as usize;
            if insts[lpc].flow != FlowKind::Sync {
                continue;
            }
            let runs = !insts[lpc].guard.is_never();
            let mut un = capped && runs;
            if let Some(cur) = in_reach[bi].clone() {
                let (_, bset, bunres, _) = transfer_block(bi, cur, &rearm[bi], anyw.as_ref());
                if let Some(set) = bset {
                    for &id in &set {
                        if id >= 0 {
                            targets[bi].insert(defs[id as usize].tgt_block);
                        }
                    }
                }
                un |= bunres || (targets[bi].is_empty() && runs);
            } else {
                // No walk reaches this BSYNC (once anything lands anywhere, every block is reached), so the reference
                // pairs it with its linear BSSY alone and reads it unresolved when there is none
                // (barrier_flow.py:1500-1504, `un or not ts`).
                un |= runs && !linear_paired.contains(&lpc);
            }
            unres_blk[bi] = un;
            if un && !insts[lpc].guard.is_never() {
                unres_pcs.push(lpc as u32);
            }
        }

        BsyncPairingResult {
            targets,
            unres_blk,
            unres_pcs,
            landed_anywhere: landed,
            capped,
            in_reach,
            trap_exit,
            rearm,
            defs,
        }
    };

    let mut unresolved_bsync_pcs = Vec::new();
    let has_bsync = insts.iter().any(|i| i.flow == FlowKind::Sync);
    let mut proven_noreturn_traps: AHashSet<usize> = AHashSet::new();
    if has_bsync {
        let empty_traps = AHashSet::new();
        let initial = compute_bsync_pairing(&blocks, &empty_traps);
        let trap_pcs: Vec<usize> = insts
            .iter()
            .enumerate()
            .filter(|&(pc, ins)| {
                ins.flow == FlowKind::Trap
                    && ins.mnemonic == "BPT"
                    && ins.full_sig.contains(".TRAP")
                    && !ins.guard.may_skip()
                    && pc + 1 < n
            })
            .map(|(pc, _)| pc)
            .collect();

        let mut chosen = initial;
        if !chosen.unres_pcs.is_empty() && !trap_pcs.is_empty() {
            let all_traps: AHashSet<usize> = trap_pcs.iter().copied().collect();
            let ended = compute_bsync_pairing(&blocks, &all_traps);
            // Python proves a trap only from a closed function's complete walk; a capped walk proves nothing.
            if !ended.landed_anywhere && !ended.capped {
                // Compute `past_run[t]` matching `barrier_flow.py:1544-1546` for contiguous runs of traps.
                let mut sorted_traps = trap_pcs.clone();
                sorted_traps.sort_unstable_by(|a, b| b.cmp(a));
                let mut past_run: AHashMap<usize, usize> = AHashMap::new();
                for &t in &sorted_traps {
                    let next_non_trap = past_run.get(&(t + 1)).copied().unwrap_or(t + 1);
                    past_run.insert(t, next_non_trap);
                }

                let nb = blocks.len();
                let visits_budget = 8 * nb + 4096;
                let mut walk_left = 64 * visits_budget;
                let mut proven = AHashSet::new();

                for &t in &trap_pcs {
                    if walk_left == 0 {
                        break;
                    }
                    let tb = block_of_pc[t] as usize;
                    let j = past_run[&t];
                    if j >= n || ended.in_reach[tb].is_none() {
                        continue;
                    }
                    let post_b = block_of_pc[j] as usize;
                    let Some(ref base_post) = ended.in_reach[post_b] else {
                        continue; // code after trap must be reached by another path (`barrier_flow.py:1510`)
                    };
                    // The state at the trap itself, after its own block's BSSY, BMOV and R2B rows, as the reference's block ends
                    // at every such row (barrier_flow.py:1147-1149, 1529), so a re-arm beside the trap is seen.
                    let Some(trap_state) = ended.trap_exit.get(&t) else {
                        continue;
                    };
                    // Compute delta carried from trap `t` into `post_b` not already in `ended.in_reach[post_b]`.
                    let mut init_add = BssyReach::default();
                    let mut any_delta = false;
                    for b in 0..16 {
                        for &v in &trap_state.bars[b] {
                            if !base_post.bars[b].contains(&v) {
                                init_add.bars[b].insert(v);
                                any_delta = true;
                            }
                        }
                    }
                    if !any_delta {
                        continue;
                    }

                    let mut add_map: AHashMap<usize, BssyReach> = AHashMap::new();
                    add_map.insert(post_b, init_add);
                    let mut pwork = vec![post_b];
                    let mut left = visits_budget;
                    let mut is_proven = false;
                    while let Some(i) = pwork.pop() {
                        if left == 0 || walk_left == 0 {
                            break;
                        }
                        left -= 1;
                        walk_left -= 1;
                        let Some(mut cur_add) = add_map.get(&i).cloned() else {
                            continue;
                        };
                        let blk = &blocks[i];
                        let lpc = (blk.end_pc - 1) as usize;
                        let last = &insts[lpc];
                        if last.flow == FlowKind::Sync && !last.guard.may_skip() && !ended.unres_blk[i] && ended.in_reach[i].is_some() {
                            if let Some(b) = last.conv_bar.filter(|&x| (x as usize) < 16) {
                                // Check whether `t` carried `-1` (unarmed) on `b` cleanly past intra-block kills to `lpc`.
                                // A re-arm only kills here: its mark is never the entry bit a proof needs.
                                let mut blk_delta = cur_add.bars[b as usize].clone();
                                for pc in blk.start_pc..blk.end_pc {
                                    let ins = &insts[pc as usize];
                                    if ((ins.flow == FlowKind::SetSync && ins.conv_bar == Some(b))
                                        || bmov_clobbers_bar(ins, b))
                                        && !ins.guard.may_skip()
                                    {
                                        blk_delta.clear();
                                    }
                                }
                                if blk_delta.contains(&-1) {
                                    is_proven = true;
                                    break;
                                }
                            }
                        }

                        // Propagate `cur_add` forward through block `i`: a row that may not skip and arms a barrier
                        // kills what the trap carried on it, and adds nothing, as no arm is the entry bit a proof
                        // needs (barrier_flow.py `bit()` per gen, `add & entry`).
                        if ended.in_reach[i].is_none() {
                            continue;
                        }
                        for pc in blk.start_pc..blk.end_pc {
                            let ins = &insts[pc as usize];
                            if ins.guard.may_skip() {
                                continue;
                            }
                            if ins.flow == FlowKind::SetSync {
                                if let Some(b) = ins.conv_bar.filter(|&x| (x as usize) < 16) {
                                    cur_add.bars[b as usize].clear();
                                }
                            } else if rearms_here(ins) {
                                for bar_opt in bmov_clobbered_bars(ins) {
                                    match bar_opt {
                                        Some(b) if (b as usize) < 16 => cur_add.bars[b as usize].clear(),
                                        Some(_) => {}
                                        None => cur_add.bars.iter_mut().for_each(|s| s.clear()),
                                    }
                                }
                            }
                        }

                        if cur_add.bars.iter().all(|s| s.is_empty()) {
                            continue;
                        }
                        let stop_ft = all_traps.contains(&lpc);
                        let mut succ_list: Vec<usize> = blk
                            .succs
                            .iter()
                            .filter(|&&(_, k)| {
                                k != EdgeKind::CallReturn
                                    && !(stop_ft && k == EdgeKind::Fallthrough)
                                    && !(k == EdgeKind::CallStraightLine && call_ends.contains_key(&i))
                            })
                            .map(|&(s, _)| s as usize)
                            .collect();
                        if last.flow == FlowKind::Sync {
                            for &tb in &ended.targets[i] {
                                if !succ_list.contains(&tb) {
                                    succ_list.push(tb);
                                }
                            }
                        }
                        for su in succ_list {
                            let base_s = ended.in_reach[su].as_ref();
                            let entry_s = add_map.entry(su).or_default();
                            let mut pushed = false;
                            for b in 0..16 {
                                for &v in &cur_add.bars[b] {
                                    let in_base = base_s.is_some_and(|bs| bs.bars[b].contains(&v));
                                    if !in_base && entry_s.bars[b].insert(v) {
                                        pushed = true;
                                    }
                                }
                            }
                            if pushed {
                                pwork.push(su);
                            }
                        }
                    }
                    if is_proven {
                        proven.insert(t);
                    }
                }

                if !proven.is_empty() {
                    proven_noreturn_traps = proven;
                    chosen = if proven_noreturn_traps.len() == trap_pcs.len() {
                        ended
                    } else {
                        compute_bsync_pairing(&blocks, &proven_noreturn_traps)
                    };
                }
            }
        }

        // Remove dead `Fallthrough` edges from proven noreturn `BPT.TRAP`s so `sass-verify` and
        // `reaches_ret`/`frames` mirror `barrier_flow.bsync_pairs_traps` cleanly.
        for &t in &proven_noreturn_traps {
            if t + 1 < n {
                let tb = block_of_pc[t] as usize;
                let nb_idx = block_of_pc[t + 1] as usize;
                if tb != nb_idx {
                    remove_fallthrough_edge(&mut blocks, tb, nb_idx);
                }
            }
        }

        // Compute linear-order fallback (`linear_tgt_of_bsync`) and per-barrier target pools
        // (`all_bssy_targets`) for Option B:
        // - Every resolved/reaching `BSYNC` gets its reaching `BSSY` targets plus the last preceding
        //   linear `BSSY` on the same barrier (without leaking later/unrelated targets like `kid=9170`).
        // - Only an unresolved `BSYNC` falls back to `all_bssy_targets[bar]` (so unanalyzable
        //   barriers stay sound, matching `s5808` unresolved tests).
        // A BSSY whose label the reference never reads (`BSSY_LABEL_UNREAD`) pairs with nothing in the walks above, so
        // its BSYNC is in `unresolved_bsync_pcs`; its label stays here only as one more edge such a BSYNC may take.
        let mut last_tgt: [Option<usize>; 16] = [None; 16];
        let mut all_bssy_targets: [BTreeSet<usize>; 16] = Default::default();
        let mut linear_tgt_of_bsync: AHashMap<usize, usize> = AHashMap::new();
        let mut bsync_bar_of_blk: AHashMap<usize, u8> = AHashMap::new();
        for (pc, ins) in insts.iter().enumerate() {
            if ins.flow == FlowKind::SetSync && !ins.guard.is_never() {
                if let (Some(bar), Some(tgt)) = (ins.conv_bar, resolve_target(pc)) {
                    if (bar as usize) < 16 {
                        let tb = block_of_pc[tgt as usize] as usize;
                        last_tgt[bar as usize] = Some(tb);
                        all_bssy_targets[bar as usize].insert(tb);
                    }
                }
            } else if ins.flow == FlowKind::Sync && !ins.guard.is_never() {
                if let Some(bar) = ins.conv_bar {
                    if (bar as usize) < 16 {
                        let bi = block_of_pc[pc] as usize;
                        bsync_bar_of_blk.insert(bi, bar);
                        if let Some(lt) = last_tgt[bar as usize] {
                            linear_tgt_of_bsync.insert(bi, lt);
                        }
                    }
                }
            }
        }

        unresolved_bsync_pcs = chosen.unres_pcs;
        for (bi, tgts) in chosen.targets.iter().enumerate() {
            for &tb in tgts {
                if !blocks[bi].succs.contains(&(tb as u32, EdgeKind::ConvSync)) {
                    add_edge(&mut blocks, bi, tb, EdgeKind::ConvSync);
                }
            }
            if let Some(&lt) = linear_tgt_of_bsync.get(&bi) {
                if !blocks[bi].succs.contains(&(lt as u32, EdgeKind::ConvSync)) {
                    add_edge(&mut blocks, bi, lt, EdgeKind::ConvSync);
                }
            }
            if chosen.unres_blk[bi] {
                if let Some(&bar) = bsync_bar_of_blk.get(&bi) {
                    for &tb in &all_bssy_targets[bar as usize] {
                        if !blocks[bi].succs.contains(&(tb as u32, EdgeKind::ConvSync)) {
                            add_edge(&mut blocks, bi, tb, EdgeKind::ConvSync);
                        }
                    }
                }
            }
        }
    }

    // BSYNC may have added ConvSync edges creating new bypass paths or linking
    // previously disconnected execution roots to resolved ENDCOLLECTIVE blocks. Re-check at a fixed point.
    while !resolved_held.is_empty() {
        let post_entries = compute_exec_entries(&blocks);
        let bypassed: Vec<usize> = resolved_held
            .iter()
            .filter(|(&eb, held)| bypasses_collective(eb, held, &blocks, &post_entries))
            .map(|(&eb, _)| eb)
            .collect();
        if bypassed.is_empty() {
            break;
        }
        for eb in bypassed {
            if let Some(held) = resolved_held.remove(&eb) {
                let mut conv_targets: AHashSet<u32> = AHashSet::new();
                for (wb, lb) in held {
                    conv_targets.insert(wb as u32);
                    conv_targets.insert(lb as u32);
                }
                blocks[eb]
                    .succs
                    .retain(|&(d, k)| !(k == EdgeKind::ConvSync && conv_targets.contains(&d)));
                for dst in conv_targets {
                    blocks[dst as usize]
                        .preds
                        .retain(|&(s, k)| !(s == eb as u32 && k == EdgeKind::ConvSync));
                }
            }
            if let Some(&epc) = collective_end_pcs.get(&eb) {
                if !unresolved_collective_pcs.contains(&epc) {
                    unresolved_collective_pcs.push(epc);
                }
            }
        }
    }

    // Call depth, once every edge is in. Python's walk keeps a return stack CFG_CALL_DEPTH = 8 deep, and a call that
    // pushes a ninth frame with a register event in flight is a blocking X3 call-depth; a call whose callee reaches
    // no RET pushes no frame (verify_barriers._cfg_noreturn_calls). Both steps below take linear time and memory.
    const CALL_DEPTH: u32 = 8;
    // A callee returns when a RET is reachable from its entry through its own code, never a return edge nor a
    // call's own callee: walk back from every RET over those edges, as _cfg_noreturn_calls does.
    let mut code_preds = vec![Vec::new(); blocks.len()];
    for (b, block) in blocks.iter().enumerate() {
        for &(succ, kind) in &block.succs {
            if !(kind == EdgeKind::CallReturn || (kind == EdgeKind::BranchTaken && is_call_site[b])) {
                code_preds[succ as usize].push(b);
            }
        }
    }
    let mut reaches_ret: Vec<bool> =
        blocks.iter().map(|block| live_ret(&insts[(block.end_pc - 1) as usize])).collect();
    let mut q: VecDeque<usize> = (0..blocks.len()).filter(|&b| reaches_ret[b]).collect();
    while let Some(b) = q.pop_front() {
        for &p in &code_preds[b] {
            if !reaches_ret[p] {
                reaches_ret[p] = true;
                q.push_back(p);
            }
        }
    }
    // The most frames on the return stack while each block runs, with every block first at none (stricter than
    // Python's walk from the entry alone). A call adds one at its callee's entry when the callee returns. A return
    // edge is never taken, since the call's own fall-through carries the caller's frames on. Frames stop at the
    // ninth, which ends recursion through returning calls, so each block's count rises at most nine times, and the
    // verifier checks every call made there: stricter than Python, never looser.
    let mut frames = vec![0u32; blocks.len()];
    let mut q: VecDeque<usize> = (0..blocks.len()).collect();
    while let Some(b) = q.pop_front() {
        for &(succ, kind) in &blocks[b].succs {
            let su = succ as usize;
            if kind == EdgeKind::CallReturn {
                continue;
            }
            let pushed = kind == EdgeKind::BranchTaken && is_call_site[b] && reaches_ret[su];
            let f = (frames[b] + pushed as u32).min(CALL_DEPTH + 1);
            if f > frames[su] {
                frames[su] = f;
                q.push_back(su);
            }
        }
    }
    let deep_call_pcs: Vec<u32> = resolved_call_sites
        .iter()
        .filter(|&&(call_b, callee_b, ..)| frames[call_b] + reaches_ret[callee_b] as u32 > CALL_DEPTH)
        .map(|&(call_b, ..)| blocks[call_b].end_pc - 1)
        .collect();

    // The RETs that land anywhere, once every edge is in: the reference's `rets` (`cfg.unknown_transfers`,
    // sass_sched/cfg.py:1062-1090). Every live RET lands when a register-target CALL exists (`calls`), when the
    // walk from the entry that enters no callee meets a RET or a transfer no walk follows (`own_ret`, `met_rows`),
    // or when a jump table lands inside a callee (`into_callee`, below). Any other transfer that walk never meets, in
    // a callee or in rows no walk reaches, leaves the other RETs alone, because that ReturnProof reads no such
    // transfer as a way into a callee (cfg.py:1040). Else a RET lands when no resolved CALL returns from it, and a
    // RET a callee's walk reaches lands when the reference's ReturnProof for that callee fails (`unproven`,
    // cfg.py:1049-1053). That walk, like the reference's, also takes the collective edges Rust's CFG lacks
    // (`ends_live_collective`, below). The proof fails when its region ends at an
    // indirect branch or a branch whose target names no row (`_succ`, barrier_flow.py:705-707), the RET names no
    // register, a CALL bakes no return address, the callee writes it, or code enters the callee other than by its
    // CALLs (`ret_proof`). So does a callee RET.REL whose base is not the function's first pc (cfg.py:1055-1061).
    let call_lands = blocks.iter().any(|blk| is_call_land((blk.end_pc - 1) as usize));
    // A jump table landing inside a callee lands every RET too: a caller that files the table enters the callee
    // other than by its CALL, so its function is loose (`into_callee`, cfg.py:1080-1084 and 1090), and Rust follows
    // the ELF's table. The callee blocks come from a walk like the reference's `callee_blocks` (1041-1054) along
    // `raw_succ`, which holds no jump-table edge: every edge but a return or a table's. `raw_succ` also keeps an
    // ENDCOLLECTIVE's edges back to its WARPSYNC.COLLECTIVE and on to the label (1350-1353), which Rust drops for an
    // end it leaves unpaired, so a live ENDCOLLECTIVE here goes on to every live collective start (a plain WARPSYNC
    // included) and its label, wider than the reference's regions but never narrower. Both walks below take these
    // extra edges (`ends_live_collective`). A W's edge to its label, in either direction, is already in the CFG.
    let collective_rows: Vec<usize> = (0..n)
        .filter(|&pc| insts[pc].flow == FlowKind::CollectiveStart && !insts[pc].guard.is_never())
        .flat_map(|pc| {
            let label = resolve_target(pc).map(|t| block_of_pc[t as usize] as usize);
            std::iter::once(block_of_pc[pc] as usize).chain(label)
        })
        .collect();
    let ends_live_collective = |b: usize| {
        let last = &insts[(blocks[b].end_pc - 1) as usize];
        last.flow == FlowKind::CollectiveEnd && !last.guard.is_never()
    };
    let mut callee_blocks = vec![false; blocks.len()];
    let mut stack: Vec<usize> = resolved_call_sites.iter().map(|&(_, callee_b, ..)| callee_b).collect();
    while let Some(b) = stack.pop() {
        if std::mem::replace(&mut callee_blocks[b], true) {
            continue;
        }
        if ends_live_collective(b) {
            stack.extend(collective_rows.iter().copied());
        }
        stack.extend(
            blocks[b]
                .succs
                .iter()
                .filter(|&&(_, k)| k != EdgeKind::CallReturn && k != EdgeKind::IndirectJump)
                .map(|&(s, _)| s as usize),
        );
    }
    let into_callee = blocks.iter().any(|blk| {
        let lpc = (blk.end_pc - 1) as usize;
        unfollowed_transfer(lpc)
            && indirect_targets_for_pc(lpc as u32)
                .iter()
                .any(|&t| callee_blocks[block_of_pc[t as usize] as usize])
    });
    let all_rets_land = call_lands
        || into_callee
        || entry_meets_ret_or(&blocks, insts, &is_call_site, &proven_noreturn_traps, |b, _| {
            let lpc = blocks[b].end_pc - 1;
            unfollowed_transfer(lpc as usize)
                || unresolved_bsync_pcs.contains(&lpc)
                || unresolved_collective_pcs.contains(&lpc)
        });
    let mut landing_rets = landing_ret_blocks(&blocks, insts, all_rets_land, &ret_tied(&blocks, &proven_noreturn_traps));
    let region_ends = |lpc: usize| {
        let last = &insts[lpc];
        !last.guard.is_never()
            && !last.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
            && (last.flow == FlowKind::IndirectBranch
                || (matches!(last.flow, FlowKind::Branch { .. }) && resolve_target(lpc).is_none()))
    };
    let mut walked_callees = AHashSet::new();
    for &(_, callee_b, ..) in &resolved_call_sites {
        if !walked_callees.insert(callee_b) {
            continue;
        }
        let mut seen = vec![false; blocks.len()];
        let mut stack = vec![callee_b];
        let (mut rets, mut ends) = (Vec::new(), false);
        while let Some(b) = stack.pop() {
            if std::mem::replace(&mut seen[b], true) {
                continue;
            }
            let lpc = (blocks[b].end_pc - 1) as usize;
            if live_ret(&insts[lpc]) {
                rets.push(b);
            }
            ends |= region_ends(lpc);
            if ends_live_collective(b) {
                stack.extend(collective_rows.iter().copied());
            }
            let stop_ft = proven_noreturn_traps.contains(&lpc);
            for &(s, k) in &blocks[b].succs {
                let into_callee = k == EdgeKind::BranchTaken && is_call_site[b];
                if !(k == EdgeKind::CallReturn || into_callee || (stop_ft && k == EdgeKind::Fallthrough)) {
                    stack.push(s as usize);
                }
            }
        }
        let f = blocks[callee_b].start_pc as usize;
        for b in rets {
            let k = (blocks[b].end_pc - 1) as usize;
            if ends || !proof.proven(f, k) || !ret_rel_base_ok(insts, k) {
                landing_rets[b] = true;
            }
        }
    }
    let landing_ret_pcs: Vec<u32> = landing_rets
        .into_iter()
        .zip(&blocks)
        .filter(|&(landing, _)| landing)
        .map(|(_, blk)| blk.end_pc - 1)
        .collect();

    // Determine unauthenticated `RET` PCs:
    // - With `AuthenticatedElf`, only flag a `RET` if an unresolved `CALL` exists and `RET` may skip.
    // - Without ELF (`WordsOnly`), accept static intra-kernel `CALL.REL` -> callee -> `RET` when no
    //   unresolved indirect `BRX`/`CALL`/`BRA` exists and `CALL`s are resolved locally; otherwise refuse.
    if elf_info.is_none() {
        let can_pair_local_calls = has_resolved_call
            && !has_unresolved_call
            && opaque_indirect_pcs.is_empty()
            && unresolved_branch_pcs.is_empty();
        for (i, inst) in insts.iter().enumerate() {
            if live_ret(inst) && !can_pair_local_calls {
                unauth_ret_pcs.push(i as u32);
            }
        }
    } else if has_any_call && has_unresolved_call {
        for (i, inst) in insts.iter().enumerate() {
            if live_ret(inst) && inst.guard.may_skip() {
                unauth_ret_pcs.push(i as u32);
            }
        }
    }

    // Iterative DFS per entry component so `rpo[0] == 0`, stack never overflows on deep CFGs (S14 / L12),
    // `reachable_from_entry0` separates trailing padding NOPs (L29), and disconnected non-NOP blocks get
    // explicit entries (S2).
    let nb = blocks.len();
    let mut visited = vec![false; nb];
    let mut on_stack = vec![false; nb];
    let mut rpo = Vec::with_capacity(nb);
    let mut entries = Vec::new();
    let mut back_edges = BTreeSet::new();

    let dfs_component = |root: usize,
                         blocks: &[BasicBlock],
                         visited: &mut [bool],
                         on_stack: &mut [bool],
                         back_edges: &mut BTreeSet<(u32, u32)>|
     -> Vec<u32> {
        let mut comp_postorder = Vec::new();
        let mut stack: Vec<(usize, usize)> = vec![(root, 0)];
        visited[root] = true;
        on_stack[root] = true;
        while let Some((b, si)) = stack.last_mut() {
            let bu = *b;
            if *si < blocks[bu].succs.len() {
                let succ = blocks[bu].succs[*si].0;
                *si += 1;
                let su = succ as usize;
                if !visited[su] {
                    visited[su] = true;
                    on_stack[su] = true;
                    stack.push((su, 0));
                } else if on_stack[su] {
                    back_edges.insert((bu as u32, succ));
                }
            } else {
                on_stack[bu] = false;
                comp_postorder.push(bu as u32);
                stack.pop();
            }
        }
        comp_postorder.reverse();
        comp_postorder
    };

    entries.push(0);
    rpo.extend(dfs_component(
        0,
        &blocks,
        &mut visited,
        &mut on_stack,
        &mut back_edges,
    ));
    let reachable_from_entry0 = visited.clone();

    let block_is_nop_only = |bi: usize| -> bool {
        (blocks[bi].start_pc..blocks[bi].end_pc)
            .all(|pc| insts[pc as usize].flags.contains(InstFlags::IS_NOP))
    };

    for bi in 1..nb {
        if visited[bi] {
            continue;
        }
        // Check whether component starting at `bi` holds only NOP padding (skip adding to `entries`/`rpo`).
        let mut comp_seen = AHashSet::new();
        let mut q = VecDeque::new();
        let mut has_non_nop = false;
        comp_seen.insert(bi);
        q.push_back(bi);
        while let Some(cur) = q.pop_front() {
            if !block_is_nop_only(cur) {
                has_non_nop = true;
                break;
            }
            for &(succ, _) in &blocks[cur].succs {
                let su = succ as usize;
                if !visited[su] && comp_seen.insert(su) {
                    q.push_back(su);
                }
            }
        }
        if has_non_nop {
            entries.push(bi as u32);
            rpo.extend(dfs_component(
                bi,
                &blocks,
                &mut visited,
                &mut on_stack,
                &mut back_edges,
            ));
        } else {
            // Mark pure-NOP padding blocks visited so they aren't re-scanned per block.
            for cb in comp_seen {
                visited[cb] = true;
            }
        }
    }

    Cfg {
        provenance,
        blocks,
        block_of_pc,
        rpo,
        entries,
        reachable_from_entry0,
        back_edges,
        opaque_indirect_pcs,
        unresolved_branch_pcs,
        unresolved_collective_pcs,
        unresolved_bsync_pcs,
        bsync_pairing_cap,
        unauth_ret_pcs,
        deep_call_pcs,
        landing_ret_pcs,
        noreturn_trap_pcs: proven_noreturn_traps.iter().map(|&t| t as u32).collect::<BTreeSet<u32>>().into_iter().collect(),
        elf_error,
    }
}
