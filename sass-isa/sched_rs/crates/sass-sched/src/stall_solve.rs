//! Monotonic path-aware CFG deficit solver with yield-cap relaxation.

use ahash::AHashSet;
use sass_cfg::Cfg;
use sass_ir::{CtrlWord, InstFlags, TypedInst};
use sass_policy::PinSpec;
use sass_schema_bin::compiler::CompiledSchema;
use sass_timing_db::TimingDb;
use sass_verify::{Hazard, HazardKind, VerifyReport};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Infeasibility {
    pub prod_pc: Option<u32>,
    pub cons_pc: u32,
    pub required: u16,
    pub observed: u16,
    pub reason: String,
}

/// Whether the verifier measured `haz`'s window through its consumer's own stall: a flow break, or a window open at a
/// transfer that lands anywhere (a RET, a BSYNC, an indirect branch, a CALL or an opaque law window), so the repair may
/// lengthen that row too.
fn window_ends_after_consumer(haz: &Hazard) -> bool {
    haz.kind == HazardKind::FlowBreak
        || matches!(
            haz.provenance.as_str(),
            "opaque_ret" | "opaque_bsync" | "opaque_indirect" | "opaque_call" | "opaque_law"
        )
}

/// Find mutable instruction indices on a shortest-elapsed CFG path between `prod_pc` and `cons_pc`
/// (`[prod_pc .. cons_pc)` for straight-line, or Dijkstra weighted by current `stall` across CFG).
#[cfg(test)]
pub(crate) fn witness_path_pcs_for_test(
    cfg: &Cfg,
    n: usize,
    prod_pc: u32,
    cons_pc: u32,
    loop_carried: bool,
) -> Vec<usize> {
    let dummy_ctrls = vec![CtrlWord::default(); n];
    let dummy_haz = Hazard {
        kind: HazardKind::FixedRaw,
        prod_pc: Some(prod_pc),
        cons_pc,
        cons_addr: 0,
        prod_sig: String::new(),
        cons_sig: String::new(),
        cell: String::new(),
        prod_port: String::new(),
        cons_port: String::new(),
        observed: 0,
        required: 1,
        provenance: String::new(),
        loop_carried,
        detail: String::new(),
    };
    witness_path_pcs(cfg, &[], &dummy_ctrls, &PinSpec::default(), n, &dummy_haz)
}

pub(crate) fn witness_path_pcs(
    cfg: &Cfg,
    insts: &[TypedInst],
    ctrls: &[CtrlWord],
    pins: &PinSpec,
    n: usize,
    haz: &Hazard,
) -> Vec<usize> {
    let prod_pc = haz.prod_pc.unwrap_or(0);
    let cons_pc = haz.cons_pc;
    let loop_carried = haz.loop_carried;
    let eff_step_cost = sass_verify::on_issue_clock(haz);
    // A drain window may run through a transfer that lands on the TRY_ALLOC itself, which no CFG edge names, so take
    // the rows the check measured.
    if haz.kind == HazardKind::TryAllocUndrained && insts.len() == n && (cons_pc as usize) < n {
        let alloc = cons_pc as usize;
        let preds = sass_verify::tryalloc_drain_preds(insts, cfg, &[alloc], |pc| insts[pc].guard.is_never());
        let gap = |q: usize| sass_verify::tryalloc_issue_gap(ctrls.get(q).copied().unwrap_or_default());
        if let Some(rows) =
            sass_verify::tryalloc_window_rows_with_pins(&preds, gap, |pc| pins.at(pc).stall, prod_pc as usize, alloc)
        {
            return rows;
        }
    }
    let row_cost = |p: usize| -> u32 {
        let c = ctrls.get(p).copied().unwrap_or_default();
        if eff_step_cost {
            if c.yield_bit {
                u32::from(c.stall.max(1))
            } else {
                u32::from(c.stall.max(2))
            }
        } else {
            u32::from(c.stall)
        }
    };
    let span_cost = |s: u32, e: u32| -> u32 {
        let mut sum = 0u32;
        for pc in s..e.min(n as u32) {
            sum = sum.saturating_add(row_cost(pc as usize));
        }
        sum
    };
    let span_has_unpin = |s: u32, e: u32| -> bool {
        (s..e.min(n as u32)).any(|pc| !pins.at(pc as usize).stall)
    };
    let on_cons_stall = window_ends_after_consumer(haz);
    let cons_extra = if on_cons_stall && (cons_pc as usize) < n {
        row_cost(cons_pc as usize)
    } else {
        0
    };
    let pb_opt = ((prod_pc as usize) < n)
        .then(|| cfg.block_of_pc.get(prod_pc as usize).copied())
        .flatten();
    let cb_opt = ((cons_pc as usize) < n)
        .then(|| cfg.block_of_pc.get(cons_pc as usize).copied())
        .flatten();
    let nb = cfg.blocks.len();
    let (Some(pb_u32), Some(cb_u32)) = (pb_opt, cb_opt) else {
        let lo = (prod_pc.min(cons_pc) as usize).min(n);
        let hi = (prod_pc.max(cons_pc) as usize).min(n);
        return (lo..hi).collect();
    };
    let pb = pb_u32 as usize;
    let cb = cb_u32 as usize;
    if nb == 0 || pb >= nb || cb >= nb {
        let lo = (prod_pc.min(cons_pc) as usize).min(n);
        let hi = (prod_pc.max(cons_pc) as usize).min(n);
        return (lo..hi).collect();
    }

    let mut best_same_bb: Option<(u32, u8, u8)> = None;
    if pb == cb && prod_pc < cons_pc {
        let d_fwd = span_cost(prod_pc, cons_pc).saturating_add(cons_extra);
        let fwd_unpin = span_has_unpin(prod_pc, cons_pc)
            || (on_cons_stall && (cons_pc as usize) < n && !pins.at(cons_pc as usize).stall);
        if !loop_carried || (d_fwd >= u32::from(haz.observed) && fwd_unpin) {
            return (prod_pc as usize..cons_pc as usize).collect();
        }
        if d_fwd >= u32::from(haz.observed) {
            best_same_bb = Some((d_fwd, u8::from(!fwd_unpin), 1));
        }
    }

    // For register/def RAW & WAW, an intermediate block that unguardedly defines `haz.cell` kills the value
    // along that arm so the verifier measures another arm instead.
    let check_kill = !haz.cell.is_empty()
        && !insts.is_empty()
        && matches!(
            haz.kind,
            HazardKind::FixedRaw
                | HazardKind::FixedWaw
                | HazardKind::ScoreboardFixedLawRaw
                | HazardKind::ScoreboardFixedLawWaw
        );
    let blk_kills: Vec<bool> = if check_kill {
        cfg.blocks
            .iter()
            .map(|blk| {
                (blk.start_pc..blk.end_pc.min(n as u32)).any(|pc| {
                    insts.get(pc as usize).is_some_and(|ins| {
                        !ins.guard.may_skip()
                            && ins.defs().any(|d| d.cell.to_string() == haz.cell)
                    })
                })
            })
            .collect()
    } else {
        vec![false; nb]
    };

    let blk_full_cost: Vec<u32> = cfg
        .blocks
        .iter()
        .map(|b| span_cost(b.start_pc, b.end_pc))
        .collect();
    let blk_unpin: Vec<bool> = cfg
        .blocks
        .iter()
        .map(|b| span_has_unpin(b.start_pc, b.end_pc))
        .collect();
    let pb_tail_cost = span_cost(prod_pc, cfg.blocks[pb].end_pc);
    let pb_tail_unpin = span_has_unpin(prod_pc, cfg.blocks[pb].end_pc);
    let cb_head_cost = span_cost(cfg.blocks[cb].start_pc, cons_pc);
    let cb_head_unpin = span_has_unpin(cfg.blocks[cb].start_pc, cons_pc)
        || (on_cons_stall && (cons_pc as usize) < n && !pins.at(cons_pc as usize).stall);

    // 4-state Dijkstra: `state = (bi << 2) | (saw_back << 1) | saw_unpin`.
    let n_states = nb * 4;
    let mut dist = vec![u32::MAX; n_states];
    let mut parent = vec![usize::MAX; n_states];
    let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();

    let drop_fwd_taken_war = matches!(
        haz.kind,
        HazardKind::FixedWar | HazardKind::EarlierLateReaderWar
    ) && prod_pc == cfg.blocks[pb].end_pc.saturating_sub(1)
        && insts.get(prod_pc as usize).is_none_or(|ins| {
            let read_bar = ctrls.get(prod_pc as usize).map_or(7, |c| c.read_bar);
            let kept_on_fwd_taken = ins.uses().any(|u| {
                (haz.cell.is_empty() || u.cell.to_string() == haz.cell)
                    && (haz.prod_port.is_empty()
                        || u.port.role_tag_for_kind(u.cell.kind()) == haz.prod_port)
                    && !u.port.is_guard()
                    && (u.flags.contains(sass_ir::AccessFlags::ASYNC_READ)
                        || (matches!(u.cell, sass_ir::CellId::Reg(_)) && read_bar < 6))
            });
            !kept_on_fwd_taken
        });

    for &(succ, edge_kind) in &cfg.blocks[pb].succs {
        let su = succ as usize;
        if su >= nb {
            continue;
        }
        let is_back = cfg.back_edges.contains(&(pb as u32, succ));
        if drop_fwd_taken_war && !is_back && edge_kind == sass_cfg::EdgeKind::BranchTaken {
            continue;
        }
        if !loop_carried && is_back {
            continue;
        }
        if su != cb && su != pb && blk_kills[su] {
            continue;
        }
        let s_idx = (su << 2) | (usize::from(is_back) << 1) | usize::from(pb_tail_unpin);
        if pb_tail_cost < dist[s_idx] {
            dist[s_idx] = pb_tail_cost;
            parent[s_idx] = usize::MAX;
            heap.push(Reverse((pb_tail_cost, s_idx)));
        }
    }

    // `(total_d, pin_rank, back_rank, state)` for primary; `(back_rank, pin_rank, total_d, state)` for fallback.
    let mut best_primary: Option<(u32, u8, u8, usize)> = None;
    let mut best_fallback: Option<(u8, u8, u32, usize)> = None;
    while let Some(Reverse((d, state))) = heap.pop() {
        if d > dist[state] {
            continue;
        }
        if best_primary.is_some_and(|(bd, ..)| {
            d.saturating_add(cb_head_cost).saturating_add(cons_extra) > bd
        }) {
            break;
        }
        let u = state >> 2;
        let saw_back = (state & 2) != 0;
        let saw_unpin = (state & 1) != 0;
        if u == cb {
            let total_d = d.saturating_add(cb_head_cost).saturating_add(cons_extra);
            let path_unpin = saw_unpin || cb_head_unpin;
            let pin_rank = u8::from(!path_unpin);
            let back_rank = u8::from(loop_carried && !saw_back);
            if total_d >= u32::from(haz.observed) {
                let cand = (total_d, pin_rank, back_rank, state);
                if best_primary.is_none_or(|cur| cand < cur) {
                    best_primary = Some(cand);
                }
            } else {
                let cand = (back_rank, pin_rank, total_d, state);
                if best_fallback.is_none_or(|cur| cand < cur) {
                    best_fallback = Some(cand);
                }
            }
        }
        let out_d = d.saturating_add(blk_full_cost[u]);
        let next_unpin = saw_unpin || blk_unpin[u];
        for &(succ, edge_kind) in &cfg.blocks[u].succs {
            let su = succ as usize;
            if su >= nb {
                continue;
            }
            let edge_back = cfg.back_edges.contains(&(u as u32, succ));
            if u == pb
                && drop_fwd_taken_war
                && !edge_back
                && edge_kind == sass_cfg::EdgeKind::BranchTaken
            {
                continue;
            }
            if !loop_carried && edge_back {
                continue;
            }
            if su != cb && su != pb && blk_kills[su] {
                continue;
            }
            let next_back = saw_back || edge_back;
            let ns = (su << 2) | (usize::from(next_back) << 1) | usize::from(next_unpin);
            if out_d < dist[ns] {
                dist[ns] = out_d;
                parent[ns] = state;
                heap.push(Reverse((out_d, ns)));
            }
        }
    }

    if let Some((sf_d, sf_pr, sf_br)) = best_same_bb {
        if best_primary.is_none_or(|(p_d, p_pr, p_br, _)| (sf_d, sf_pr, sf_br) < (p_d, p_pr, p_br)) {
            return (prod_pc as usize..cons_pc as usize).collect();
        }
    }

    let target_state = best_primary
        .map(|(_, _, _, s)| s)
        .or_else(|| best_fallback.map(|(_, _, _, s)| s));

    let Some(mut cur_state) = target_state else {
        if pb == cb && (loop_carried || prod_pc >= cons_pc) {
            let blk = &cfg.blocks[pb];
            let mut pcs = Vec::new();
            for pc in prod_pc..blk.end_pc.min(n as u32) {
                pcs.push(pc as usize);
            }
            for pc in blk.start_pc..cons_pc.min(n as u32) {
                pcs.push(pc as usize);
            }
            if !pcs.is_empty() {
                return pcs;
            }
        }
        let lo = (prod_pc.min(cons_pc) as usize).min(n);
        let hi = (prod_pc.max(cons_pc) as usize).min(n);
        return (lo..hi).collect();
    };

    let mut chain = vec![cur_state >> 2];
    while parent[cur_state] != usize::MAX {
        let p = parent[cur_state];
        chain.push(p >> 2);
        cur_state = p;
    }
    chain.push(pb);
    chain.reverse();

    let mut pcs = Vec::new();
    for (idx, &bi) in chain.iter().enumerate() {
        let blk = &cfg.blocks[bi];
        let s = if idx == 0 { prod_pc } else { blk.start_pc };
        let e = if idx + 1 == chain.len() {
            cons_pc
        } else {
            blk.end_pc
        }
        .min(n as u32);
        if s < e {
            for pc in s..e {
                pcs.push(pc as usize);
            }
        }
    }
    if pcs.is_empty() && (prod_pc as usize) < n {
        pcs.push(prod_pc as usize);
    }
    pcs
}

/// True when `ctrl` packed into `word` passes `schema.control_legality` or table-independent
/// encoding invariants.
pub(crate) fn ctrl_is_legal(
    schema: &CompiledSchema,
    inst: &TypedInst,
    word: u128,
    ctrl: CtrlWord,
) -> bool {
    let is_depbar = inst.flags.contains(InstFlags::IS_DEPBAR);
    let Some(ref ctl) = schema.control_legality else {
        return sass_schema_bin::check_basic_invariants(&inst.variant_key, ctrl, is_depbar)
            .is_none();
    };
    let printed = inst.declared_reuse_slots_mask();
    let declares = inst.flags.contains(InstFlags::HAS_EXPLICIT_REUSE);
    ctl.check(
        &inst.variant_key,
        ctrl.pack_into_u128(word, is_depbar),
        printed,
        declares,
        inst.rendered_ops_mask,
    )
    .is_none()
}

/// Returns the 16-bit mask of legal stalls (`0..15`) for instruction `pc` given `ctrl`'s
/// yield, reuse, and barrier fields.
pub(crate) fn legal_stalls_mask(
    schema: &CompiledSchema,
    inst: &TypedInst,
    word: u128,
    ctrl: CtrlWord,
) -> u16 {
    let is_depbar = inst.flags.contains(InstFlags::IS_DEPBAR);
    let Some(ref ctl) = schema.control_legality else {
        let mut ok = 0u16;
        for s in 0..16u8 {
            let mut c = ctrl;
            c.stall = s;
            if sass_schema_bin::check_basic_invariants(&inst.variant_key, c, is_depbar).is_none() {
                ok |= 1u16 << s;
            }
        }
        return ok;
    };
    let rm = ctrl.reuse_mask;
    let printed = inst.declared_reuse_slots_mask();
    let declares = inst.flags.contains(InstFlags::HAS_EXPLICIT_REUSE);
    ctl.legal_stalls(
        &inst.variant_key,
        ctrl.pack_into_u128(word, is_depbar),
        ctrl.yield_bit,
        rm,
        printed,
        declares,
        inst.rendered_ops_mask,
    )
}

/// Returns the maximum legal stall (`<= 15`) for instruction `pc` given current `yield_bit`.
#[cfg(test)]
pub(crate) fn max_legal_stall(
    schema: &CompiledSchema,
    inst: &TypedInst,
    word: u128,
    ctrl: CtrlWord,
) -> u8 {
    let mask = legal_stalls_mask(schema, inst, word, ctrl);
    for s in (0..16u8).rev() {
        if (mask >> s) & 1 != 0 {
            return s;
        }
    }
    ctrl.stall
}

/// Least legal stall `>= target` (rounding up over non-contiguous holes in `legal_stalls_mask`),
/// else the highest legal stall in `(ctrl.stall + 1)..=target.min(15)` for partial absorption.
pub(crate) fn raise_legal_stall(
    schema: &CompiledSchema,
    inst: &TypedInst,
    word: u128,
    ctrl: CtrlWord,
    target: u8,
) -> Option<u8> {
    if target <= ctrl.stall {
        return None;
    }
    let mask = legal_stalls_mask(schema, inst, word, ctrl);
    if mask == 0 {
        return None;
    }
    if target <= 15 {
        if let Some(s) = (target..=15u8).find(|&s| ((mask >> s) & 1) != 0) {
            return Some(s);
        }
    }
    (ctrl.stall.saturating_add(1)..=target.min(15))
        .rev()
        .find(|&s| ((mask >> s) & 1) != 0)
}

/// Ensure every scoreboard setter (`wr`/`rd` `< 6`) accumulates `>= 2` cycles before any reachable
/// waiter waits that barrier (`S7` fast-wait rule), except `USETMAXREG`, walking across zero-stall /
/// `Guard::Never` instructions and CFG edges while accumulated stall cycles `< 2`.
pub fn enforce_s7_fast_wait(
    schema: &CompiledSchema,
    insts: &[TypedInst],
    words: &[u128],
    cfg: &Cfg,
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
) -> bool {
    let n = insts.len().min(words.len()).min(ctrls.len());
    let mut changed = false;

    let try_raise_to =
        |pc_idx: usize, target_stall: u8, allow_pinned: bool, ctrls: &mut [CtrlWord]| -> bool {
            let pin = pins.at(pc_idx);
            if (pin.stall && !allow_pinned) || ctrls[pc_idx].stall >= target_stall {
                return false;
            }
            if pin.stall && !ctrl_is_legal(schema, &insts[pc_idx], words[pc_idx], ctrls[pc_idx]) {
                return false;
            }
            let mut cand = ctrls[pc_idx];
            let mut next_opt = raise_legal_stall(schema, &insts[pc_idx], words[pc_idx], cand, target_stall);
            if next_opt.is_none_or(|s| s < target_stall)
                && cand.yield_bit
                && (!pin.yield_bit || allow_pinned)
                && (insts[pc_idx].flags.contains(InstFlags::IS_DEPBAR)
                    || cand.reuse_mask == 0
                    || !pin.reuse_mask)
            {
                cand.yield_bit = false;
                if !insts[pc_idx].flags.contains(InstFlags::IS_DEPBAR) && !pin.reuse_mask {
                    cand.reuse_mask = 0;
                }
                next_opt = raise_legal_stall(schema, &insts[pc_idx], words[pc_idx], cand, target_stall);
            }
            if let Some(next) = next_opt {
                if ctrls[pc_idx].stall < next {
                    cand.stall = next;
                    ctrls[pc_idx] = cand;
                    return true;
                }
            }
            false
        };

    let push_succs = |u: usize,
                      elapsed: u8,
                      mask: u8,
                      path: Vec<usize>,
                      q: &mut VecDeque<(usize, u8, u8, Vec<usize>)>,
                      vis: &mut AHashSet<(usize, u8, u8)>| {
        let Some(&bi_u32) = cfg.block_of_pc.get(u) else { return };
        let Some(blk) = cfg.blocks.get(bi_u32 as usize) else { return };
        let blk_end = (blk.end_pc as usize).min(n);
        if (u + 1) < blk_end {
            if vis.insert((u + 1, elapsed, mask)) {
                q.push_back((u + 1, elapsed, mask, path));
            }
        } else {
            for &(succ, _) in &blk.succs {
                let Some(sblk) = cfg.blocks.get(succ as usize) else { continue };
                let s_start = (sblk.start_pc as usize).min(n);
                let s_end = (sblk.end_pc as usize).min(n);
                if s_start < s_end {
                    let spc = s_start;
                    if vis.insert((spc, elapsed, mask)) {
                        q.push_back((spc, elapsed, mask, path.clone()));
                    }
                }
            }
        }
    };

    for pc in 0..n {
        if insts[pc].guard.is_never() || insts[pc].mnemonic == "USETMAXREG" {
            continue;
        }
        let mut set_mask = 0u8;
        if ctrls[pc].write_bar < 6 {
            set_mask |= 1u8 << ctrls[pc].write_bar;
        }
        if ctrls[pc].read_bar < 6 {
            set_mask |= 1u8 << ctrls[pc].read_bar;
        }
        if set_mask == 0 || ctrls[pc].stall >= 2 {
            continue;
        }

        let mut vis: AHashSet<(usize, u8, u8)> = AHashSet::new();
        let mut q: VecDeque<(usize, u8, u8, Vec<usize>)> = VecDeque::new();
        push_succs(pc, ctrls[pc].stall, set_mask, Vec::new(), &mut q, &mut vis);

        while let Some((cur_pc, elapsed, mut mask, path)) = q.pop_front() {
            if cur_pc >= n || elapsed >= 2 {
                continue;
            }
            if (ctrls[cur_pc].wait_mask & mask) != 0 {
                let mut cur_elapsed = ctrls[pc].stall;
                for &p in &path {
                    cur_elapsed = cur_elapsed.saturating_add(ctrls[p].stall);
                }
                if cur_elapsed < 2 {
                    let mut deficit = 2 - cur_elapsed;
                    if !pins.at(pc).stall {
                        let before = ctrls[pc].stall;
                        let target = before.saturating_add(deficit).min(2);
                        if try_raise_to(pc, target, false, ctrls) {
                            changed = true;
                            deficit = deficit.saturating_sub(ctrls[pc].stall - before);
                        }
                    }
                    if deficit > 0 {
                        for &p in &path {
                            if deficit == 0 {
                                break;
                            }
                            if !insts[p].guard.is_never() && !pins.at(p).stall {
                                let before = ctrls[p].stall;
                                let target = before.saturating_add(deficit).min(2);
                                if try_raise_to(p, target, false, ctrls) {
                                    changed = true;
                                    deficit = deficit.saturating_sub(ctrls[p].stall - before);
                                }
                            }
                        }
                    }
                    let allow_pc_raise = pins.allow_pinned_stall_raise || pins.at(pc).allow_stall_raise;
                    if deficit > 0
                        && (allow_pc_raise
                            || path
                                .iter()
                                .any(|&p| !insts[p].guard.is_never() && pins.at(p).allow_stall_raise))
                    {
                        if pins.at(pc).stall && allow_pc_raise {
                            let before = ctrls[pc].stall;
                            let target = before.saturating_add(deficit).min(2);
                            if try_raise_to(pc, target, true, ctrls) {
                                changed = true;
                                deficit = deficit.saturating_sub(ctrls[pc].stall - before);
                            }
                        }
                        if deficit > 0 {
                            for &p in &path {
                                if deficit == 0 {
                                    break;
                                }
                                let pin_p = pins.at(p);
                                if !insts[p].guard.is_never()
                                    && pin_p.stall
                                    && (pins.allow_pinned_stall_raise || pin_p.allow_stall_raise)
                                {
                                    let before = ctrls[p].stall;
                                    let target = before.saturating_add(deficit).min(2);
                                    if try_raise_to(p, target, true, ctrls) {
                                        changed = true;
                                        deficit = deficit.saturating_sub(ctrls[p].stall - before);
                                    }
                                }
                            }
                        }
                    }
                }
                if ctrls[pc].stall >= 2 {
                    break;
                }
            }

            if !insts[cur_pc].guard.is_never() && insts[cur_pc].mnemonic != "USETMAXREG" {
                if ctrls[cur_pc].write_bar < 6 {
                    mask &= !(1u8 << ctrls[cur_pc].write_bar);
                }
                if ctrls[cur_pc].read_bar < 6 {
                    mask &= !(1u8 << ctrls[cur_pc].read_bar);
                }
            }
            if mask == 0 {
                continue;
            }
            let next_elapsed = elapsed.saturating_add(ctrls[cur_pc].stall);
            if next_elapsed < 2 {
                let mut next_path = path;
                if next_path.len() < 8 {
                    next_path.push(cur_pc);
                    push_succs(cur_pc, next_elapsed, mask, next_path, &mut q, &mut vis);
                }
            }
        }
    }
    changed
}

/// Monotonically raise stalls (and relax yield 1->0 when needed) to clear fixed-latency deficits.
/// Returns `true` if any control word changed.
pub fn resolve_deficits(
    schema: &CompiledSchema,
    _timing: &TimingDb,
    insts: &[TypedInst],
    words: &[u128],
    cfg: &Cfg,
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
    report: &VerifyReport,
    infeasibilities: &mut Vec<Infeasibility>,
) -> bool {
    let n = insts.len().min(words.len()).min(ctrls.len());
    let orig_ctrls = ctrls.to_vec();
    let mut changed = false;
    let mut seen_pairs = AHashSet::new();
    let mut added_on_pc = vec![0u8; n];

    let mut timing_hazards: Vec<&sass_verify::Hazard> = report
        .hazards
        .iter()
        .filter(|haz| {
            matches!(
                haz.kind,
                HazardKind::FixedRaw
                    | HazardKind::FixedWaw
                    | HazardKind::FixedWar
                    | HazardKind::EarlierLateReaderWar
                    | HazardKind::ScoreboardFixedLawRaw
                    | HazardKind::ScoreboardFixedLawWaw
                    | HazardKind::TryAllocUndrained
                    | HazardKind::IssueFloor
                    | HazardKind::FlowBreak
            ) && !(haz.kind == HazardKind::TryAllocUndrained
                && haz.observed == 0
                && haz.required == 1)
                && haz.required > haz.observed
                && haz.prod_pc.is_some()
        })
        .collect();
    timing_hazards.sort_by_key(|h| {
        (
            h.cons_pc,
            h.prod_pc.unwrap_or(0),
            std::cmp::Reverse(h.required),
            h.observed,
        )
    });

    for haz in timing_hazards {
        let Some(prod_pc) = haz.prod_pc else { continue };
        // Deduplicate by `(prod_pc, cons_pc, on_cons_stall, issue_clock)` (worst deficit is first) so
        // concurrent RAW/WAW/WAR findings on the same edge take the max without masking an issue-clock
        // guard-law deficit behind an encoded-clock deficit (item 14).
        let on_cons_stall = window_ends_after_consumer(haz);
        let issue_clock = sass_verify::on_issue_clock(haz);
        if !seen_pairs.insert((prod_pc, haz.cons_pc, on_cons_stall, issue_clock)) {
            continue;
        }

        let mut path = witness_path_pcs(cfg, insts, &orig_ctrls, pins, n, haz);
        if on_cons_stall && (haz.cons_pc as usize) < n && !path.contains(&(haz.cons_pc as usize)) {
            path.push(haz.cons_pc as usize);
        }
        // A row counts its encoded stall, or its issue gap where the hazard measures its window in issue cycles (the
        // guard law, a TRY_ALLOC drain), so a raise there counts what it adds to the gap: a stall of 0 or 1 under
        // yield 0 already issues in 2 cycles.
        let cycles = |c: CtrlWord| -> i32 {
            if issue_clock {
                i32::from(sass_verify::tryalloc_issue_gap(c))
            } else {
                i32::from(c.stall)
            }
        };
        let added_along: i32 = path.iter().map(|&p| added_on_pc[p] as i32).sum();
        let path_sum: i32 = path.iter().map(|&p| cycles(ctrls[p])).sum();
        let eff_obs = (haz.observed as i32 + added_along).min(path_sum);
        let mut deficit = haz.required as i32 - eff_obs;
        if deficit <= 0 {
            continue;
        }

        // Pass 1: pack stalls late (closest to `cons_pc` first) within current yield legality cap,
        // preferring live instructions over dead `@!PT`/`@!UPT` stall-train fillers.
        for allow_never in [false, true] {
            for &pc in path.iter().rev() {
                if deficit <= 0 {
                    break;
                }
                if pins.at(pc).stall || (!allow_never && insts[pc].guard.is_never()) {
                    continue;
                }
                let before = ctrls[pc];
                let desired = (cycles(before) + deficit).clamp(0, 15) as u8;
                if let Some(next) = raise_legal_stall(schema, &insts[pc], words[pc], before, desired) {
                    ctrls[pc].stall = next;
                    added_on_pc[pc] = added_on_pc[pc].saturating_add(next - before.stall);
                    deficit -= cycles(ctrls[pc]) - cycles(before);
                    changed = true;
                }
            }
        }

        // Pass 2: if deficit remains, relax yield_bit `true -> false` (clearing non-DEPBAR reuse) to unlock up to stall 15.
        if deficit > 0 {
            for allow_never in [false, true] {
                for &pc in path.iter().rev() {
                    if deficit <= 0 {
                        break;
                    }
                    let pin = pins.at(pc);
                    if pin.stall
                        || (ctrls[pc].yield_bit && pin.yield_bit)
                        || (!allow_never && insts[pc].guard.is_never())
                    {
                        continue;
                    }
                    let before = ctrls[pc];
                    let mut cand = before;
                    let is_depbar = insts[pc].flags.contains(InstFlags::IS_DEPBAR);
                    if cand.yield_bit
                        && (is_depbar || cand.reuse_mask == 0 || !pin.reuse_mask)
                    {
                        cand.yield_bit = false;
                        if !is_depbar && !pin.reuse_mask {
                            cand.reuse_mask = 0;
                        }
                    }
                    let desired = (cycles(before) + deficit).clamp(0, 15) as u8;
                    if let Some(next) = raise_legal_stall(schema, &insts[pc], words[pc], cand, desired) {
                        cand.stall = next;
                        ctrls[pc] = cand;
                        added_on_pc[pc] = added_on_pc[pc].saturating_add(next - before.stall);
                        deficit -= cycles(cand) - cycles(before);
                        changed = true;
                    }
                }
            }
        }

        // Pass 3: opt-in pinned stall raise fallback when unpinned slots alone cannot absorb the deficit.
        // Never repair pre-existing illegal pinned words or clear pinned `reuse_mask`.
        if deficit > 0 && (pins.allow_pinned_stall_raise || path.iter().any(|&p| pins.at(p).allow_stall_raise)) {
            for allow_never in [false, true] {
                for &pc in path.iter().rev() {
                    if deficit <= 0 {
                        break;
                    }
                    let pin = pins.at(pc);
                    if !pin.stall
                        || !(pins.allow_pinned_stall_raise || pin.allow_stall_raise)
                        || (!allow_never && insts[pc].guard.is_never())
                        || !ctrl_is_legal(schema, &insts[pc], words[pc], ctrls[pc])
                    {
                        continue;
                    }
                    let before = ctrls[pc];
                    let desired = (cycles(before) + deficit).clamp(0, 15) as u8;
                    if let Some(next) = raise_legal_stall(schema, &insts[pc], words[pc], before, desired) {
                        ctrls[pc].stall = next;
                        added_on_pc[pc] = added_on_pc[pc].saturating_add(next - before.stall);
                        deficit -= cycles(ctrls[pc]) - cycles(before);
                        changed = true;
                    }
                }
            }
            if deficit > 0 {
                for allow_never in [false, true] {
                    for &pc in path.iter().rev() {
                        if deficit <= 0 {
                            break;
                        }
                        let pin = pins.at(pc);
                        if !pin.stall
                            || !(pins.allow_pinned_stall_raise || pin.allow_stall_raise)
                            || (!allow_never && insts[pc].guard.is_never())
                            || !ctrl_is_legal(schema, &insts[pc], words[pc], ctrls[pc])
                        {
                            continue;
                        }
                        let before = ctrls[pc];
                        let mut cand = before;
                        let is_depbar = insts[pc].flags.contains(InstFlags::IS_DEPBAR);
                        if cand.yield_bit && (is_depbar || cand.reuse_mask == 0 || !pin.reuse_mask) {
                            cand.yield_bit = false;
                            if !is_depbar && !pin.reuse_mask {
                                cand.reuse_mask = 0;
                            }
                        }
                        let desired = (cycles(before) + deficit).clamp(0, 15) as u8;
                        if let Some(next) = raise_legal_stall(schema, &insts[pc], words[pc], cand, desired) {
                            cand.stall = next;
                            ctrls[pc] = cand;
                            added_on_pc[pc] = added_on_pc[pc].saturating_add(next - before.stall);
                            deficit -= cycles(cand) - cycles(before);
                            changed = true;
                        }
                    }
                }
            }
        }

        if deficit > 0 && !changed {
            infeasibilities.push(Infeasibility {
                prod_pc: Some(prod_pc),
                cons_pc: haz.cons_pc,
                required: haz.required,
                observed: eff_obs.max(0) as u16,
                reason: "PathCapacitySaturated".into(),
            });
        }
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use sass_ir::{Arch, FlowKind, Guard, LatencyClass, PipeClass};
    use std::path::Path;

    #[test]
    fn issue_6095_item32_depbar_fallback_legal_stalls_matches_invariants() {
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let mut schema = sass_schema_bin::load_or_compile_schema(
            Arch::Sm100a,
            &root.join("schemas/sm_100a"),
            None,
        )
        .unwrap();
        schema.control_legality = None;
        let depbar = TypedInst {
            idx: 0,
            addr: 0,
            raw: 0,
            variant_id: 0,
            variant_key: "DEPBAR_LE".into(),
            mnemonic: "DEPBAR".into(),
            sig_key: "DEPBAR.LE".into(),
            full_sig: "DEPBAR.LE".into(),
            pipe: PipeClass::Cbu,
            latency_class: LatencyClass::BarrierOnly,
            cover_pipe: sass_ir::CoverPipe::None,
            read_cover_queue: sass_ir::ReadCoverQueue::None,
            ctrl: CtrlWord::empty(),
            guard: Guard::Always,
            accesses: Vec::new(),
            flow: FlowKind::Fallthrough,
            branch_target: None,
            jump_abs_target: None,
            conv_bar: None,
            ur_affine: None,
            mov_literal: None,
            carrier_move: None,
            mbar_addr: None,
            depbar_sb: Some(0),
            depbar_threshold: Some(0),
            depbar_set_mask: 0,
            warpgroup_depbar_threshold: None,
            syncs_init_addr: None,
            rendered_ops_mask: 0,
            flags: InstFlags::IS_DEPBAR,
        };
        assert_eq!(
            legal_stalls_mask(&schema, &depbar, 0, CtrlWord { yield_bit: true, reuse_mask: 0, ..CtrlWord::empty() }),
            0x0FFE
        );
        assert_eq!(
            legal_stalls_mask(&schema, &depbar, 0, CtrlWord { yield_bit: true, reuse_mask: 5, ..CtrlWord::empty() }),
            0
        );
        assert_eq!(
            legal_stalls_mask(&schema, &depbar, 0, CtrlWord { yield_bit: false, reuse_mask: 5, ..CtrlWord::empty() }),
            0xFFFE
        );
    }

    #[test]
    fn issue_6338_item14_issue_clock_hazard_is_not_masked_by_encoded_clock_on_same_edge() {
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let schema = sass_schema_bin::load_or_compile_schema(
            Arch::Sm100a,
            &root.join("schemas/sm_100a"),
            None,
        )
        .unwrap();
        let nop_word = schema.nop_word().unwrap();
        let nop = |idx: usize| -> TypedInst {
            let mut ins = sass_schema_bin::decode_inst(&schema, idx as u32, (idx * 16) as u64, nop_word, false).unwrap();
            ins.ctrl = CtrlWord { stall: 0, yield_bit: false, ..CtrlWord::empty() };
            ins
        };
        let insts = vec![nop(0), nop(1), nop(2)];
        let words = vec![nop_word; 3];
        let mut ctrls = vec![insts[0].ctrl, insts[1].ctrl, insts[2].ctrl];
        let pins = PinSpec::default();
        let cfg = sass_cfg::cfg::build_cfg(&insts, None);

        // On edge (0 -> 2, on_cons_stall=false), Hazard 1 (issue-clock guard walk, required=5, observed=4)
        // sorts first and lifts row 1 from stall 0 to 3. Hazard 2 (encoded-clock FixedRaw, required=4, observed=0)
        // sorts second; with the old 3-tuple key it was masked after leaving stall_sum = 3 < 4.
        let timing = TimingDb::from_values(Arch::Sm100a, &serde_json::Value::Null, &serde_json::Value::Null).unwrap();
        let h_issue = sass_verify::Hazard {
            kind: HazardKind::FixedRaw,
            prod_pc: Some(0),
            cons_pc: 2,
            cons_addr: 32,
            prod_sig: "NOP".into(),
            cons_sig: "NOP".into(),
            cell: "P0".into(),
            prod_port: "Dst".into(),
            cons_port: "G".into(),
            observed: 4,
            required: 5,
            provenance: "guard_law:test".into(),
            loop_carried: false,
            detail: sass_timing_db::GUARD_WALK_RULE.into(),
        };
        let h_encoded = sass_verify::Hazard {
            kind: HazardKind::FixedRaw,
            prod_pc: Some(0),
            cons_pc: 2,
            cons_addr: 32,
            prod_sig: "NOP".into(),
            cons_sig: "NOP".into(),
            cell: "R0".into(),
            prod_port: "Dst".into(),
            cons_port: "Src".into(),
            observed: 0,
            required: 4,
            provenance: "test:fixed".into(),
            loop_carried: false,
            detail: String::new(),
        };
        assert!(sass_verify::on_issue_clock(&h_issue) && !sass_verify::on_issue_clock(&h_encoded));
        let report = VerifyReport {
            arch: Arch::Sm100a,
            provenance: sass_cfg::CfgProvenance::WordsOnly,
            inst_count: 3,
            hazards: vec![h_issue, h_encoded],
            own_accepted: Vec::new(),
            own_accepted_routed: Vec::new(),
            own_accepted_routes: Vec::new(),
            guessed_rw: Vec::new(),
            program_notes: Vec::new(),
            blocks: 1,
            back_edges: 0,
            rpo_passes: 1,
            loaded_layers: Default::default(),
        };
        let mut infeas = Vec::new();
        let changed = resolve_deficits(&schema, &timing, &insts, &words, &cfg, &mut ctrls, &pins, &report, &mut infeas);
        assert!(changed);
        assert!(infeas.is_empty(), "{infeas:?}");
        let stall_sum = ctrls[0].stall + ctrls[1].stall;
        assert!(stall_sum >= 4, "encoded FixedRaw hazard must still raise stall_sum >= 4, got {stall_sum}");
    }

    #[test]
    fn mixed_hard_and_per_row_raisable_pins_only_raise_raisable_row() {
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let schema = sass_schema_bin::load_or_compile_schema(
            Arch::Sm100a,
            &root.join("schemas/sm_100a"),
            None,
        )
        .unwrap();
        let nop_word = schema.nop_word().unwrap();
        let nop = |idx: usize| -> TypedInst {
            let mut ins = sass_schema_bin::decode_inst(&schema, idx as u32, (idx * 16) as u64, nop_word, false).unwrap();
            ins.ctrl = CtrlWord { stall: 0, yield_bit: false, ..CtrlWord::empty() };
            ins
        };
        let insts = vec![nop(0), nop(1), nop(2)];
        let words = vec![nop_word; 3];
        let mut ctrls = vec![insts[0].ctrl, insts[1].ctrl, insts[2].ctrl];
        let pins = PinSpec {
            per_inst: vec![
                sass_policy::InstPin { stall: true, yield_bit: true, allow_stall_raise: false, ..Default::default() },
                sass_policy::InstPin { stall: true, yield_bit: true, allow_stall_raise: true, ..Default::default() },
                sass_policy::InstPin { stall: true, yield_bit: true, allow_stall_raise: false, ..Default::default() },
            ],
            allow_pinned_stall_raise: false,
            ..Default::default()
        };
        let cfg = sass_cfg::cfg::build_cfg(&insts, None);
        let timing = TimingDb::from_values(Arch::Sm100a, &serde_json::Value::Null, &serde_json::Value::Null).unwrap();
        let report = VerifyReport {
            arch: Arch::Sm100a,
            provenance: sass_cfg::CfgProvenance::WordsOnly,
            inst_count: 3,
            hazards: vec![sass_verify::Hazard {
                kind: HazardKind::FixedRaw,
                prod_pc: Some(0),
                cons_pc: 2,
                cons_addr: 32,
                prod_sig: "NOP".into(),
                cons_sig: "NOP".into(),
                cell: "R0".into(),
                prod_port: "Dst".into(),
                cons_port: "Src".into(),
                observed: 0,
                required: 4,
                provenance: "test:fixed".into(),
                loop_carried: false,
                detail: String::new(),
            }],
            own_accepted: Vec::new(),
            own_accepted_routed: Vec::new(),
            own_accepted_routes: Vec::new(),
            guessed_rw: Vec::new(),
            program_notes: Vec::new(),
            blocks: 1,
            back_edges: 0,
            rpo_passes: 1,
            loaded_layers: Default::default(),
        };
        let mut infeas = Vec::new();
        let changed = resolve_deficits(&schema, &timing, &insts, &words, &cfg, &mut ctrls, &pins, &report, &mut infeas);
        assert!(changed);
        assert!(infeas.is_empty(), "{infeas:?}");
        assert_eq!(ctrls[0].stall, 0, "hard-pinned row 0 must not be raised");
        assert!(ctrls[1].stall >= 4, "raisable row 1 must absorb deficit, got {}", ctrls[1].stall);
    }

    #[test]
    fn s7_fast_wait_honors_per_row_allow_stall_raise() {
        let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let schema = sass_schema_bin::load_or_compile_schema(
            Arch::Sm100a,
            &root.join("schemas/sm_100a"),
            None,
        )
        .unwrap();
        let nop_word = schema.nop_word().unwrap();
        let mut p = sass_schema_bin::decode_inst(&schema, 0, 0, nop_word, false).unwrap();
        p.ctrl = CtrlWord { stall: 1, yield_bit: false, write_bar: 0, read_bar: 7, wait_mask: 0, reuse_mask: 0 };
        let mut c = sass_schema_bin::decode_inst(&schema, 1, 16, nop_word, false).unwrap();
        c.ctrl = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 1, reuse_mask: 0 };
        let insts = vec![p, c];
        let words = vec![nop_word; 2];
        let cfg = sass_cfg::cfg::build_cfg(&insts, None);

        let pins_denied = PinSpec {
            per_inst: vec![
                sass_policy::InstPin { stall: true, yield_bit: true, allow_stall_raise: false, ..Default::default() },
                sass_policy::InstPin { stall: true, yield_bit: true, allow_stall_raise: false, ..Default::default() },
            ],
            allow_pinned_stall_raise: false,
            ..Default::default()
        };
        let mut ctrls_denied = vec![insts[0].ctrl, insts[1].ctrl];
        assert!(!enforce_s7_fast_wait(&schema, &insts, &words, &cfg, &mut ctrls_denied, &pins_denied));
        assert_eq!(ctrls_denied[0].stall, 1);

        let pins_allowed = PinSpec {
            per_inst: vec![
                sass_policy::InstPin { stall: true, yield_bit: true, allow_stall_raise: true, ..Default::default() },
                sass_policy::InstPin { stall: true, yield_bit: true, allow_stall_raise: false, ..Default::default() },
            ],
            allow_pinned_stall_raise: false,
            ..Default::default()
        };
        let mut ctrls_allowed = vec![insts[0].ctrl, insts[1].ctrl];
        assert!(enforce_s7_fast_wait(&schema, &insts, &words, &cfg, &mut ctrls_allowed, &pins_allowed));
        assert_eq!(ctrls_allowed[0].stall, 2);
    }
}
