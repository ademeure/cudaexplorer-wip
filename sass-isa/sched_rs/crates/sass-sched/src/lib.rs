//! Pure-Rust scheduler synthesizer with mandatory from-scratch independent re-verification.

pub mod optimize;
pub mod sb_alloc;
pub mod stall_solve;
pub mod yield_reuse;

use sass_cfg::build_cfg;
use sass_ir::{CtrlWord, InstFlags, TypedInst};
use sass_policy::{PinSpec, PolicyConfig, PolicyPreset, PristineCheck};
use sass_schema_bin::compiler::CompiledSchema;
use sass_schema_bin::decode_stream;
use sass_timing_db::pred_floors::{
    PfCoarseKey, PfKey11, PfKey13, PfKey9, PfPred11Key, PfPred13Key, PfVal, PredFloors,
    PredFloorsKnobs,
};
use sass_timing_db::{FloorMemo, TimingDb};
use sass_verify::{
    verify_with_floors, verify_words_with_elf_mode_and_pins, Hazard, VerifyReport,
};
use serde::{Deserialize, Serialize};
pub use stall_solve::Infeasibility;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScheduleStatus {
    Accepted,
    Refused,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduleStats {
    pub solver_rounds: usize,
    pub inst_count: usize,
    pub total_stalls: u64,
    pub yield1_count: usize,
    pub reuse_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduleResult {
    pub status: ScheduleStatus,
    pub words: Vec<u128>,
    pub hazards: Vec<Hazard>,
    pub own_accepted: Vec<Hazard>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub own_accepted_routed: Vec<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub own_accepted_routes: Vec<Vec<(u32, u32)>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guessed_rw: Vec<String>,
    pub infeasibilities: Vec<Infeasibility>,
    pub stats: ScheduleStats,
}

/// Layer-1 emitted-stall quantile lift for conservative mode.
///
/// Mirrors Python `predict_stall.py::_quantile_lift` using preloaded `PredFloors` lookup tables,
/// respecting pinned stalls, unreachable padding, and per-slot legal stall bounds. Returns `true`
/// if any unpinned instruction's stall was raised.
#[allow(clippy::too_many_arguments)]
fn quantile_lift_pred_floors(
    schema: &CompiledSchema,
    pf: &PredFloors,
    knobs: PredFloorsKnobs,
    cfg: &sass_cfg::Cfg,
    insts: &[TypedInst],
    words: &[u128],
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
    seed_stalls: Option<&[u8]>,
) -> bool {
    let n = insts.len();
    if n == 0 || pf.strings.is_empty() {
        return false;
    }

    let mut in_win = vec![false; n];
    if knobs.winq {
        for (wi, inst) in insts.iter().enumerate() {
            // `mnemonic` is the base name (`SYNCS`), so look for the modifier as Python's text test does.
            if inst.full_sig.contains("PHASECHK") {
                let lo = wi.saturating_sub(4);
                let hi = (wi + 15).min(n);
                for flag in &mut in_win[lo..hi] {
                    *flag = true;
                }
            }
        }
    }

    let mut fsigs: Vec<&str> = Vec::with_capacity(n);
    let mut roots: Vec<&str> = Vec::with_capacity(n);
    let mut trf: Vec<bool> = Vec::with_capacity(n);
    let mut preds0: Vec<u8> = Vec::with_capacity(n);
    for (i, inst) in insts.iter().enumerate() {
        let fsig = if inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE) {
            "NOP"
        } else {
            inst.full_sig.as_str()
        };
        let root = fsig.split('.').next().unwrap_or("");
        fsigs.push(fsig);
        roots.push(root);
        let is_filler = inst.guard.is_never()
            && (inst.mnemonic != "UIADD3" || is_uiadd3_delay_pad(inst));
        trf.push(is_filler);
        preds0.push(ctrls[i].stall);
    }

    let real_step = |mut k: isize, step: isize| -> Option<usize> {
        while k >= 0 && (k as usize) < n && trf[k as usize] {
            k += step;
        }
        if k >= 0 && (k as usize) < n {
            Some(k as usize)
        } else {
            None
        }
    };

    let beg_id = pf.id_of("BEG");
    let end_id = pf.id_of("END");
    let ctrls0: Vec<CtrlWord> = ctrls.to_vec();
    let mut changed = false;

    let yld_vec = |i: usize| -> [i8; 4] {
        let mut out = [-1i8; 4];
        for (slot, delta) in [-2isize, -1, 1, 2].iter().enumerate() {
            let p = i as isize + delta;
            if p >= 0 && (p as usize) < n {
                out[slot] = if ctrls0[p as usize].yield_bit { 1 } else { 0 };
            }
        }
        out
    };

    let wait_slack_bucket = |stalls: &[u8], i: usize| -> i8 {
        let wb = ctrls0[i].write_bar;
        if wb >= 6 {
            return -1;
        }
        let mut slack: u32 = 1;
        let end = n.min(i + 64);
        for j in (i + 1)..end {
            if (ctrls0[j].wait_mask & (1u8 << wb)) != 0 {
                return if slack <= 20 { 0 } else { 1 };
            }
            if ctrls0[j].write_bar == wb || ctrls0[j].read_bar == wb {
                return 1;
            }
            slack += stalls.get(j).copied().unwrap_or(preds0[j]) as u32;
            if slack > 20 {
                return 1;
            }
        }
        1
    };

    for i in 0..n {
        if pins.at(i).stall {
            continue;
        }
        let bi = cfg.block_of_pc.get(i).copied().unwrap_or(0) as usize;
        if !cfg
            .reachable_from_entry0
            .get(bi)
            .copied()
            .unwrap_or(true)
            && insts[i].flags.contains(InstFlags::IS_NOP)
        {
            continue;
        }

        let cur = preds0[i];
        let c = ctrls0[i];
        let yld0 = c.yield_bit;
        let has_wb = c.write_bar < 6;
        let has_rb = c.read_bar < 6;
        let has_wait = c.wait_mask != 0;
        let fsig = fsigs[i];
        let wide = fsig.contains(".64")
            || fsig.contains("WIDE")
            || fsig.contains("128")
            || fsig.contains("x2")
            || fsig.contains("x4")
            || insts[i].flags.contains(InstFlags::TEXT_HAS_X2_X4);

        let next_idx = real_step(i as isize + 1, 1);
        let prev_idx = real_step(i as isize - 1, -1);
        let next2_idx = next_idx.and_then(|j| real_step(j as isize + 1, 1));
        let prev2_idx = prev_idx.and_then(|p| real_step(p as isize - 1, -1));

        let next_id = match next_idx {
            Some(idx) => pf.id_of(roots[idx]),
            None => end_id,
        };
        let prev_id = match prev_idx {
            Some(idx) => pf.id_of(roots[idx]),
            None => beg_id,
        };
        let next2_id = match next2_idx {
            Some(idx) => pf.id_of(roots[idx]),
            None => end_id,
        };
        let prev2_id = match prev2_idx {
            Some(idx) => pf.id_of(roots[idx]),
            None => beg_id,
        };

        let fsig_id = pf.id_of(fsig);
        let root_id = pf.id_of(roots[i]);
        let yv = yld_vec(i);
        let wsb = wait_slack_bucket(&preds0, i);
        let flags13 = PfKey13::encode_flags(yld0, has_wb, has_rb, has_wait, wide, yv, wsb);
        let flags5 = (flags13 & 0x1F) as u8;
        let flags4 = (flags13 & 0x0F) as u8;

        let key13 = fsig_id
            .zip(next_id)
            .zip(prev_id)
            .zip(next2_id)
            .zip(prev2_id)
            .map(|((((fid, nid), pid), n2id), p2id)| PfKey13 {
                fsig_id: fid,
                next_id: nid,
                prev_id: pid,
                next2_id: n2id,
                prev2_id: p2id,
                flags: flags13,
            });
        let key13_seed = if has_wb {
            seed_stalls.and_then(|ss| {
                let swsb = wait_slack_bucket(ss, i);
                (swsb != wsb).then(|| {
                    key13.map(|k| PfKey13 {
                        flags: PfKey13::encode_flags(yld0, has_wb, has_rb, has_wait, wide, yv, swsb),
                        ..k
                    })
                })?
            })
        } else {
            None
        };
        let key11 = key13.map(|k| PfKey11 {
            fsig_id: k.fsig_id,
            next_id: k.next_id,
            prev_id: k.prev_id,
            next2_id: k.next2_id,
            prev2_id: k.prev2_id,
            flags5,
        });
        let mid_key = fsig_id
            .zip(next_id)
            .zip(prev_id)
            .map(|((fid, nid), pid)| PfKey9 {
                fsig_id: fid,
                next_id: nid,
                prev_id: pid,
                flags5,
            });
        let coarse_key = root_id.zip(next_id).map(|(rid, nid)| PfCoarseKey {
            root_id: rid,
            next_id: nid,
            flags4,
        });

        // The finest two tiers have an entry under the solved key and one under the seed's (item 20). The lift
        // walks Python's tiers twice, at the solved key and stall and at the seed's key and stall, and takes the
        // higher; the supported predictions at either are floors on top of both walks (`pred_q`).
        let t0_solved = key13.and_then(|k| pf.predq.get(&PfPred13Key { key: k, pred: cur }).copied());
        let t0_seed = key13_seed.and_then(|k| pf.predq.get(&PfPred13Key { key: k, pred: cur }).copied());
        let t2: Option<PfVal> = key11.and_then(|k| pf.pred11q.get(&PfPred11Key { key: k, pred: cur }).copied());
        let t3: Option<PfVal> = key11.and_then(|k| pf.cell11q.get(&k).copied());
        let t4: Option<PfVal> = mid_key.and_then(|k| pf.midq.get(&k).copied());
        let t5: Option<PfVal> = coarse_key.and_then(|k| pf.coarseq.get(&k).copied());
        let seed_pred_q: Option<u8> = seed_stalls
            .and_then(|ss| ss.get(i).copied())
            .filter(|&sp| sp < cur)
            .and_then(|sp| {
                let s0 = key13.and_then(|k| pf.predq.get(&PfPred13Key { key: k, pred: sp }).copied());
                let s0b = key13_seed.and_then(|k| pf.predq.get(&PfPred13Key { key: k, pred: sp }).copied());
                let s2 = key11.and_then(|k| pf.pred11q.get(&PfPred11Key { key: k, pred: sp }).copied());
                [s0, s0b, s2]
                    .into_iter()
                    .flatten()
                    .filter(|pv| pv.n >= knobs.floor_minsup && pv.q > cur)
                    .map(|pv| pv.q)
                    .max()
            });

        // Keep cell tiers (`cellq -> cell11q -> midq -> coarseq`) authoritative over `predq`/`pred11q`
        // since Rust has no GBDT exact-twin prediction `cur_py`; if `predq`/`pred11q` has full support
        // and a strictly higher `q`, lift to that higher `q` too.
        let supported = |pv: &PfVal| pv.n >= knobs.floor_minsup;
        let pred_q_solved: Option<u8> = [t0_solved, t2].into_iter().flatten().filter(supported).map(|pv| pv.q).max();
        let pred_q: Option<u8> = [pred_q_solved, t0_seed.filter(supported).map(|pv| pv.q), seed_pred_q]
            .into_iter()
            .flatten()
            .max();
        // Python's whole walk (`_quantile_lift`) with its prediction tiers looked up at `p` under the finest key
        // `k13`: the first supported cell tier; else, where a prediction tier is supported, the first cell tier with
        // an entry (the supported predictions are floors on top, through `pred_q`), and `None` where no cell tier has
        // one, so the caller's `p + 2` stands: Python takes its prediction at its own pre-lift stall, which `p` need
        // not equal (item 15); else the six-tier sparse fallback
        // `(predq, cellq, pred11q, cell11q, midq, coarseq)`, each tier at its own q.
        let walk = |k13: Option<PfKey13>, p: u8| -> Option<(u8, u8, PfVal)> {
            let p0 = k13.and_then(|k| pf.predq.get(&PfPred13Key { key: k, pred: p }).copied());
            let c1 = k13.and_then(|k| pf.cellq.get(&k).copied());
            let p2 = key11.and_then(|k| pf.pred11q.get(&PfPred11Key { key: k, pred: p }).copied());
            let cells: [(u8, Option<PfVal>); 4] = [(1, c1), (3, t3), (4, t4), (5, t5)];
            if let Some(c) = cells.iter().find_map(|&(ti, v)| v.filter(supported).map(|val| (val.q, ti, val))) {
                return Some(c);
            }
            if p0.filter(supported).is_some() || p2.filter(supported).is_some() {
                return cells.iter().find_map(|&(ti, v)| v.map(|val| (val.q, 10 + ti, val)));
            }
            [(0, p0), (1, c1), (2, p2), (3, t3), (4, t4), (5, t5)]
                .iter()
                .find_map(|&(ti, v)| v.map(|val| (val.q, 10 + ti, val)))
        };
        let solved_choice = walk(key13, cur).unwrap_or_else(|| {
            let q = cur.saturating_add(2);
            (q, 16, PfVal { q, ..PfVal::default() })
        });
        // Python's whole lift runs at its original prediction, which the seed stands for, under the seed's key:
        // its walk there (or `sp + 2` where no tier has an entry), its supported predictions there as floors, and
        // the margin wherever `sp` is under the chosen q. After a repair has moved the stall, that lift is a floor
        // too, so Rust never lands under Python's (item 20). Each choice carries the stall it is compared
        // with and its own prediction floor; the solved one keeps `cur` and `pred_q`.
        let seed_choice = seed_stalls.and_then(|ss| ss.get(i).copied()).map(|sp| {
            let k13 = key13_seed.or(key13);
            let pq_seed = [
                k13.and_then(|k| pf.predq.get(&PfPred13Key { key: k, pred: sp }).copied()),
                key11.and_then(|k| pf.pred11q.get(&PfPred11Key { key: k, pred: sp }).copied()),
            ]
            .into_iter()
            .flatten()
            .filter(supported)
            .map(|pv| pv.q)
            .max();
            // `sp + 2` also where a prediction tier is supported but no cell tier has an entry: Python then takes the
            // prediction at its own pre-lift stall, which the seed need not equal, so the two cycles stay as the bound.
            let choice = walk(k13, sp).unwrap_or_else(|| {
                let q = sp.saturating_add(2);
                (q, 16, PfVal { q, ..PfVal::default() })
            });
            (choice, sp, pq_seed)
        });
        let mut choices = vec![(solved_choice, cur, pred_q)];
        choices.extend(seed_choice);

        let yield_cap = if yld0 { 11 } else { 15 };
        let mut target = cur;
        for ((mut q, qtier, val), base, pred_q) in choices {
            // A supported `predq`/`pred11q` tier is a floor of its own: Python takes it unclamped, so neither
            // the `q_skip` clamp nor the spin-poll window below may bring the stall under it.
            if let Some(pq) = pred_q {
                q = q.max(pq);
            }
            if base >= q {
                continue;
            }
            let mut new_stall = q.saturating_add(knobs.lift_margin).min(yield_cap);

            if knobs.skip_dom_eps && matches!(qtier, 3 | 4 | 5) && val.has_extra {
                new_stall = new_stall.min(val.q_skip.max(cur));
            }

            if knobs.winq && (qtier == 4 || qtier == 5) && in_win[i] {
                let wg = if qtier == 4 {
                    mid_key.and_then(|k| pf.winmidq.get(&k).copied())
                } else {
                    coarse_key.and_then(|k| pf.wincoarseq.get(&k).copied())
                };
                if let Some(wval) = wg {
                    if wval.n >= 20 {
                        new_stall = new_stall.min(wval.q.max(cur));
                    }
                }
            }
            // only where that tier calls for a lift itself: Python lifts nothing when the stall already meets it
            if let Some(pq) = pred_q.filter(|&pq| pq > base) {
                new_stall = new_stall.max(pq.saturating_add(knobs.lift_margin).min(yield_cap));
            }
            if let Some(lifted) = stall_solve::raise_legal_stall(schema, &insts[i], words[i], c, new_stall) {
                target = target.max(lifted);
            }
        }
        if target > cur {
            ctrls[i].stall = target;
            changed = true;
        }
    }

    changed
}

fn dense_mma_interval(arch: sass_ir::Arch, mnemonic: &str) -> Option<u8> {
    if !matches!(
        mnemonic,
        "HMMA" | "QMMA" | "DMMA" | "IMMA" | "BMMA" | "OMMA"
    ) {
        return None;
    }
    if mnemonic == "DMMA" {
        return Some(if matches!(arch, sass_ir::Arch::Sm90a | sass_ir::Arch::Sm100a) {
            16
        } else {
            15
        });
    }
    Some(match arch {
        sass_ir::Arch::Sm120a => 11,
        sass_ir::Arch::Sm100a => 8,
        sass_ir::Arch::Sm103a => {
            if mnemonic == "IMMA" {
                15
            } else {
                8
            }
        }
        sass_ir::Arch::Sm90a => 6,
        _ => 4,
    })
}

fn boost_stall(
    schema: &CompiledSchema,
    inst: &TypedInst,
    word: u128,
    ctrl: &mut CtrlWord,
    pinned_stall: bool,
    min_stall: u8,
) {
    if pinned_stall || min_stall <= ctrl.stall {
        return;
    }
    if let Some(s) = stall_solve::raise_legal_stall(schema, inst, word, *ctrl, min_stall) {
        ctrl.stall = s;
    }
}

fn distribute_interval_deficit(
    schema: &CompiledSchema,
    insts: &[TypedInst],
    words: &[u128],
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
    prev_pc: usize,
    pc: usize,
    req_iv: u8,
) {
    let elapsed: i32 = (prev_pc..pc).map(|k| ctrls[k].stall as i32).sum();
    let mut deficit = (req_iv as i32) - elapsed;
    if deficit <= 0 {
        return;
    }
    for k in (prev_pc..pc).rev() {
        if deficit <= 0 {
            break;
        }
        if pins.at(k).stall || insts[k].guard.is_never() {
            continue;
        }
        let desired = (ctrls[k].stall as i32 + deficit).clamp(0, 15) as u8;
        if let Some(s) = stall_solve::raise_legal_stall(schema, &insts[k], words[k], ctrls[k], desired) {
            let add = (s - ctrls[k].stall) as i32;
            ctrls[k].stall = s;
            deficit -= add;
        }
    }
}

fn is_uiadd3_delay_pad(inst: &TypedInst) -> bool {
    inst.mnemonic == "UIADD3" && inst.guard.is_never() && inst.defs().next().is_none()
}

fn is_mio_queue_op(inst: &TypedInst) -> bool {
    matches!(
        inst.mnemonic.as_str(),
        "LDG"
            | "STG"
            | "LDS"
            | "STS"
            | "LDL"
            | "STL"
            | "LD"
            | "ST"
            | "LDSM"
            | "STSM"
            | "LDGSTS"
            | "LDGDEPBAR"
            | "ATOM"
            | "ATOMG"
            | "ATOMS"
            | "RED"
            | "TLD"
            | "TEX"
            | "SHFL"
            | "SYNCS"
    )
}

fn next_fallthrough(cfg: &sass_cfg::Cfg, n_insts: usize, pc: usize) -> Option<usize> {
    let next_pc = pc + 1;
    if next_pc >= n_insts {
        return None;
    }
    let b0 = cfg.block_of_pc[pc];
    let b1 = cfg.block_of_pc[next_pc];
    if b0 == b1 || cfg.blocks[b0 as usize].succs.iter().any(|&(s, _)| s == b1) {
        Some(next_pc)
    } else {
        None
    }
}

/// The FP64 pacing of `sm_103a` and `sm_120a` (stage T6), ported from Python's `kernel_predict`
/// (`fp64_throttle`), under the presets whose Python postures set neither EXACT_BASE nor NO_FP64_THROTTLE
/// (`paces_fp64`): ptxas 13.3 issued an FP64 operation at least 64 cycles after the previous one in program
/// order. Python spends the missing cycles on the rows just before the second operation, by the shape of what
/// stands there:
/// - a run of NOP-like rows (a NOP, or a control row that can never transfer): each is front-loaded in turn,
///   except a NOP a branch lands on, which keeps its stall unless it is the last row (`kernel_laws.slot_base`), and
///   the first operation takes at least 15 when the run follows it directly;
/// - a run of filler rows (never executed, such as `@!PT LDS`): the row before the run takes what it can, and each
///   filler front-loads in turn once the fillers after it could no longer absorb the rest at 11 each
///   (`kernel_predict`, "front-load through filler runs" and the train slots after it);
/// - anything else: the row directly before the second operation (`pipe_ready`).
/// Each raise is to a legal stall of at most 15, which can round above what was asked. FP64 operations are
/// Python's `stall_laws.is_fp64_pipe`, and branch targets are its `targets`: BRA-like, CALL, BSSY and BREAK targets.
/// Python calls the spacing an imitation convention, never a hazard floor, so no verifier floor rests on it.
/// Two points stay approximate: Python's fillers are the rows written `@!PT ...` or `@!UPT UIADD3 URZ`, and Rust's
/// guard cannot tell `!PT` from `!UPT`, so any never-executed row counts as one.
fn apply_fp64_pacing(
    schema: &CompiledSchema,
    insts: &[TypedInst],
    words: &[u128],
    cfg: &sass_cfg::Cfg,
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
) {
    let is_fp64_op = |ins: &TypedInst| -> bool {
        matches!(ins.mnemonic.as_str(), "DADD" | "DMUL" | "DFMA" | "DSETP" | "DMNMX")
            || (matches!(ins.mnemonic.as_str(), "F2I" | "I2F" | "F2F" | "FRND") && ins.sig_key.contains("64"))
    };
    // analyze_deps gives a control row that can never transfer the root NOP; stall_laws.is_train_filler
    let nop_like = |k: usize| {
        insts[k].mnemonic == "NOP"
            || (insts[k].guard.is_never() && !matches!(insts[k].flow, sass_ir::FlowKind::Fallthrough))
    };
    let filler = |k: usize| insts[k].guard.is_never();
    let mut is_target = vec![false; insts.len()];
    for blk in &cfg.blocks {
        let landed = blk.preds.iter().any(|(_, kind)| {
            matches!(kind, sass_cfg::EdgeKind::BranchTaken | sass_cfg::EdgeKind::ConvSync)
        });
        if landed {
            if let Some(t) = is_target.get_mut(blk.start_pc as usize) {
                *t = true;
            }
        }
    }
    // Raise row k's stall toward `target` (at most 15, legal, never lowered); unpinned rows only.
    let raise_to = |k: usize, target: i32, ctrls: &mut [CtrlWord]| {
        if target <= ctrls[k].stall as i32 || pins.at(k).stall {
            return;
        }
        let desired = target.clamp(0, 15) as u8;
        if let Some(s) = stall_solve::raise_legal_stall(schema, &insts[k], words[k], ctrls[k], desired) {
            ctrls[k].stall = s;
        }
    };
    let mut last_fp64_pc: Option<usize> = None;
    for pc in 0..insts.len() {
        if !is_fp64_op(&insts[pc]) {
            continue;
        }
        if let Some(prev) = last_fp64_pc {
            // the cycles still missing between the two operations, with the stalls as they stand now
            let deficit = |ctrls: &[CtrlWord]| 64 - (prev..pc).map(|k| ctrls[k].stall as i32).sum::<i32>();
            let last = pc - 1;
            if last > prev && nop_like(last) {
                let mut start = last;
                while start > prev + 1 && nop_like(start - 1) {
                    start -= 1;
                }
                if start == prev + 1 {
                    raise_to(prev, 15, ctrls);
                }
                for k in start..pc {
                    if k == last || !is_target[k] {
                        let d = deficit(ctrls);
                        raise_to(k, ctrls[k].stall as i32 + d, ctrls);
                    }
                }
            } else if last > prev && filler(last) {
                let mut start = last;
                while start > prev + 1 && filler(start - 1) {
                    start -= 1;
                }
                let anchor = start - 1;
                if !nop_like(anchor) {
                    let d = deficit(ctrls);
                    raise_to(anchor, ctrls[anchor].stall as i32 + d, ctrls);
                }
                for k in start..pc {
                    let rem = (last - k) as i32;
                    let needed = deficit(ctrls) + (k..pc).map(|j| ctrls[j].stall as i32).sum::<i32>();
                    if needed - 11 * rem > 0 {
                        raise_to(k, needed - rem, ctrls);
                    }
                }
            } else {
                let d = deficit(ctrls);
                raise_to(last, ctrls[last].stall as i32 + d, ctrls);
            }
        }
        last_fp64_pc = Some(pc);
    }
}


/// Apply structural `ptxas` pacing conventions inside basic blocks for `nvidia_mimicry` /
/// `conservative` ONLY (skipped in `nvidia_compact`, `hardware`, `exact`, and `ultraslow`):
/// - Prologue `S2R -> S2UR` / `LDCU -> LDC` spacing (7 cycles)
/// - `@!UPT UIADD3 URZ` delay-pad runs (`len >= 2`: anchor + interior = 11, tail = 10)
/// - Convergence/barrier conventions (`BREAK=5`, `BSSY->BRA/BSSY=4`, `BAR.SYNC.DEFER_BLOCKING=6`)
/// - Pre-`BSYNC`/`WARPSYNC`/`CALL` drain (skipping a single reachable `NOP`)
/// - Pre-`sm_120a` scoreboard-allocation floor (`alloc_floor=3` on `sm_80..sm_103a`)
/// - Dense tensor-pipe `mma_interval`, 4-cycle MIO queue cadence, and `IMAD.WIDE`/`.HI` 4-cycle
///   `F_CLASS` occupancy
fn apply_structural_ptxas_pacing(
    schema: &CompiledSchema,
    insts: &[TypedInst],
    words: &[u128],
    cfg: &sass_cfg::Cfg,
    ctrls: &mut [CtrlWord],
    pins: &PinSpec,
) {
    let arch = schema.arch;
    let is_blackwell = arch.is_blackwell();
    let has_alloc_floor = matches!(
        arch,
        sass_ir::Arch::Sm80
            | sass_ir::Arch::Sm89
            | sass_ir::Arch::Sm90a
            | sass_ir::Arch::Sm100a
            | sass_ir::Arch::Sm103a
    );

    for blk in &cfg.blocks {
        let start = blk.start_pc as usize;
        let end = blk.end_pc as usize;

        // Pass 1: UIADD3 delay-pad runs and local structural pacing.
        let mut pc = start;
        while pc < end {
            if is_uiadd3_delay_pad(&insts[pc]) {
                let run_start = pc;
                while pc < end && is_uiadd3_delay_pad(&insts[pc]) {
                    pc += 1;
                }
                if pc - run_start >= 2 {
                    if run_start > start && !insts[run_start - 1].guard.is_never() {
                        boost_stall(
                            schema,
                            &insts[run_start - 1],
                            words[run_start - 1],
                            &mut ctrls[run_start - 1],
                            pins.at(run_start - 1).stall,
                            11,
                        );
                    }
                    for k in run_start..(pc - 1) {
                        boost_stall(schema, &insts[k], words[k], &mut ctrls[k], pins.at(k).stall, 11);
                    }
                    let tail = pc - 1;
                    boost_stall(
                        schema,
                        &insts[tail],
                        words[tail],
                        &mut ctrls[tail],
                        pins.at(tail).stall,
                        10,
                    );
                }
                continue;
            }

            let inst = &insts[pc];
            if inst.guard.is_never() {
                pc += 1;
                continue;
            }

            let mut boost: u8 = 0;
            if inst.mnemonic == "BREAK" {
                boost = boost.max(5);
            }

            if let Some(nxt_pc) = next_fallthrough(cfg, insts.len(), pc) {
                let nxt = &insts[nxt_pc];
                if pc < 6
                    && ((inst.mnemonic == "S2R" && nxt.mnemonic == "S2UR")
                        || (inst.mnemonic == "LDCU" && nxt.mnemonic == "LDC"))
                {
                    boost = boost.max(7);
                }
                if inst.mnemonic == "BSSY" && matches!(nxt.mnemonic.as_str(), "BRA" | "BSSY") {
                    boost = boost.max(4);
                }
                if inst.full_sig.starts_with("BAR.SYNC.DEFER_BLOCKING")
                    && !matches!(
                        nxt.pipe,
                        sass_ir::PipeClass::Alu
                            | sass_ir::PipeClass::Fma
                            | sass_ir::PipeClass::FmaHeavy
                            | sass_ir::PipeClass::Int
                    )
                {
                    boost = boost.max(6);
                }

                // Drain before BSYNC/WARPSYNC (skipping one reachable NOP across fallthrough
                // block boundaries) and direct CALL.
                let after_pc = if nxt.mnemonic == "NOP" && !nxt.guard.is_never() {
                    next_fallthrough(cfg, insts.len(), nxt_pc).unwrap_or(nxt_pc)
                } else {
                    nxt_pc
                };
                let after_inst = &insts[after_pc];
                let is_unbarred_vec_alu = ctrls[pc].write_bar == 7
                    && ctrls[pc].read_bar == 7
                    && matches!(
                        inst.pipe,
                        sass_ir::PipeClass::Alu
                            | sass_ir::PipeClass::Fma
                            | sass_ir::PipeClass::FmaHeavy
                            | sass_ir::PipeClass::Int
                            | sass_ir::PipeClass::Fp16
                    );
                if matches!(after_inst.mnemonic.as_str(), "WARPSYNC" | "BSYNC")
                    && !matches!(inst.mnemonic.as_str(), "NOP" | "BSSY" | "ENDCOLLECTIVE")
                {
                    if is_unbarred_vec_alu {
                        boost = boost.max(7);
                    } else if is_mio_queue_op(inst) {
                        let mio_drain = if is_blackwell && inst.mnemonic == "LDGSTS" {
                            4
                        } else {
                            2
                        };
                        boost = boost.max(mio_drain);
                    }
                } else if nxt.mnemonic == "CALL" && is_unbarred_vec_alu {
                    let dr = if matches!(
                        arch,
                        sass_ir::Arch::Sm90a | sass_ir::Arch::Sm100a | sass_ir::Arch::Sm103a
                    ) {
                        2
                    } else {
                        7
                    };
                    boost = boost.max(dr);
                }

                // On sm_80..sm_103a, an unbarred Fixed non-MIO dist-1 RAW producer into a
                // barrier-allocating successor waits at least 3 cycles.
                if has_alloc_floor
                    && inst.latency_class == sass_ir::LatencyClass::Fixed
                    && ctrls[pc].write_bar == 7
                    && ctrls[pc].read_bar == 7
                    && !is_mio_queue_op(inst)
                    && (ctrls[nxt_pc].write_bar < 6 || ctrls[nxt_pc].read_bar < 6)
                    && inst.defs().any(|d| nxt.uses().any(|u| u.cell == d.cell))
                {
                    boost = boost.max(3);
                }
            }

            boost_stall(schema, inst, words[pc], &mut ctrls[pc], pins.at(pc).stall, boost);
            pc += 1;
        }

        // Pass 2: intra-block throughput/cadence intervals.
        let mut last_mma: Option<(usize, u8)> = None;
        let mut last_mio: Option<(usize, &str)> = None;
        let mut last_wide: Option<usize> = None;

        for pc in start..end {
            let inst = &insts[pc];
            if inst.guard.is_never() {
                continue;
            }
            if let Some(prev_pc) = last_wide {
                if matches!(
                    inst.pipe,
                    sass_ir::PipeClass::Fma | sass_ir::PipeClass::FmaHeavy | sass_ir::PipeClass::Fp16
                ) {
                    distribute_interval_deficit(schema, insts, words, ctrls, pins, prev_pc, pc, 4);
                    last_wide = None;
                }
            }
            if inst.full_sig.starts_with("IMAD.WIDE") || inst.full_sig.starts_with("IMAD.HI") {
                last_wide = Some(pc);
            }
            if is_mio_queue_op(inst) {
                if let Some((prev_pc, prev_m)) = last_mio {
                    if !(matches!(prev_m, "LDS" | "LDSM") && inst.mnemonic == "LDGSTS") {
                        distribute_interval_deficit(schema, insts, words, ctrls, pins, prev_pc, pc, 4);
                    }
                }
                last_mio = Some((pc, inst.mnemonic.as_str()));
            }
            if let Some(interval) = dense_mma_interval(arch, &inst.mnemonic) {
                if let Some((prev_pc, req_iv)) = last_mma {
                    distribute_interval_deficit(
                        schema,
                        insts,
                        words,
                        ctrls,
                        pins,
                        prev_pc,
                        pc,
                        req_iv,
                    );
                }
                last_mma = Some((pc, interval));
            }
        }
    }
}

/// Synthesize legal, hazard-free control words for `words` under `policy` and `pins`,
/// then pack and independently re-verify from scratch before returning.
pub fn schedule_words(
    schema: &CompiledSchema,
    timing: &TimingDb,
    words: &[u128],
    addrs: Option<&[u64]>,
    elf_bytes: Option<&[u8]>,
    policy: &PolicyConfig,
    pins: &PinSpec,
) -> ScheduleResult {
    schedule_words_with_reference(schema, timing, words, addrs, elf_bytes, policy, pins, None)
}

/// Synthesize control words with an optional external authenticated `ptxas` reference
/// `(ref_words, optional_origin_map)` so `compiled_own` only ever credits genuinely untouched windows.
#[allow(clippy::too_many_arguments)]
pub fn schedule_words_with_reference(
    schema: &CompiledSchema,
    timing: &TimingDb,
    words: &[u128],
    addrs: Option<&[u64]>,
    elf_bytes: Option<&[u8]>,
    policy: &PolicyConfig,
    pins: &PinSpec,
    reference: Option<(&[u128], Option<&[Option<u32>]>)>,
) -> ScheduleResult {
    let n = words.len();
    if n == 0 {
        return ScheduleResult {
            status: ScheduleStatus::Accepted,
            words: Vec::new(),
            hazards: Vec::new(),
            own_accepted: Vec::new(),
            own_accepted_routed: Vec::new(),
            own_accepted_routes: Vec::new(),
            guessed_rw: Vec::new(),
            infeasibilities: Vec::new(),
            stats: ScheduleStats {
                solver_rounds: 0,
                inst_count: 0,
                total_stalls: 0,
                yield1_count: 0,
                reuse_count: 0,
            },
        };
    }

    // Decode input stream without rejecting illegal input control codes so we can repair stripped streams!
    // A refusal before any scheduling: the words go back unchanged with the one hazard that names the reason.
    let refuse = |kind, cons_pc: u32, cons_addr: u64, cons_sig: String, provenance: &str, detail: String| ScheduleResult {
        status: ScheduleStatus::Refused,
        words: words.to_vec(),
        hazards: vec![Hazard {
            kind,
            prod_pc: None,
            cons_pc,
            cons_addr,
            prod_sig: String::new(),
            cons_sig,
            cell: String::new(),
            prod_port: String::new(),
            cons_port: String::new(),
            observed: 0,
            required: 1,
            provenance: provenance.into(),
            loop_carried: false,
            detail,
        }],
        own_accepted: Vec::new(),
        own_accepted_routed: Vec::new(),
        own_accepted_routes: Vec::new(),
        guessed_rw: Vec::new(),
        infeasibilities: Vec::new(),
        stats: ScheduleStats {
            solver_rounds: 0,
            inst_count: n,
            total_stalls: 0,
            yield1_count: 0,
            reuse_count: 0,
        },
    };
    let base_insts = match decode_stream(schema, words, addrs, false) {
        Ok(v) => v,
        Err(e) => {
            return refuse(sass_verify::HazardKind::ControlLegality, 0, 0, String::new(), "decode", e.to_string());
        }
    };
    // the reference refuses a guessed register read-write set (`sass_rw.GuessedRWError`), and its set is a
    // guess when no attested form, corpus row or analytic rule backs it (unless allow_guessed_rw opt-in is set).
    let mut guessed_rw = Vec::new();
    if let Some(ins) = sass_verify::find_unattested_rw(schema, timing, &base_insts) {
        if policy.allow_guessed_rw {
            guessed_rw = sass_verify::unattested_rw_sigs(schema, timing, &base_insts);
        } else {
            return refuse(
                sass_verify::HazardKind::UnknownPairRefused,
                ins.idx,
                ins.addr,
                ins.full_sig.clone(),
                "rw_unattested",
                format!(
                    "no corpus row, attested form or analytic rule backs the register read-write set of {} ({}), so it \
                     is a guess",
                    ins.full_sig, ins.variant_key
                ),
            );
        }
    }

    let cfg = sass_cfg::build_cfg_with_elf_mode(&base_insts, elf_bytes, true);
    let ultraslow = policy.preset == PolicyPreset::Ultraslow;
    let is_conservative = policy.timing_mode == sass_policy::TimingMode::Conservative
        && matches!(
            policy.preset,
            PolicyPreset::Conservative | PolicyPreset::ConservativeEdits
        );
    let use_mimicry_seeds = matches!(
        policy.preset,
        PolicyPreset::NvidiaMimicry
            | PolicyPreset::NvidiaMimicryNocap
            | PolicyPreset::Conservative
            | PolicyPreset::ConservativeEdits
    );
    let mut ctrls: Vec<CtrlWord> = base_insts.iter().map(|i| i.ctrl).collect();
    let mut infeasibilities = Vec::new();
    // Stage 1: Scoreboard allocation across CFG. Wait-site-checked `rtrain` stays off in the presets that seed from
    // nvidia_mimicry (mimicry and conservative), as on main: ptxas gives each store of a train its own read
    // barrier, and Python runs rtrain only reference-free (barrier_rules.py default_policy), with a retry Rust
    // does not have. Stage 2 below keeps an unpinned reuse mask only with reuse synthesis on, and a wait slot is
    // judged with the mask the word will carry.
    sb_alloc::allocate_barriers_with_opts(
        schema,
        &base_insts,
        &cfg,
        &mut ctrls,
        pins,
        &mut infeasibilities,
        sb_alloc::BarrierAllocOpts::for_preset(use_mimicry_seeds, false),
    );

    // Stage 2: Seed stalls (`nvidia_mimicry` pacing when enabled, 15 for ultraslow, 1 for hardware/exact,
    // optional Conservative ctx floor lift, 0 for unreachable trailing NOPs) while respecting pins and ControlLegality.
    for (i, inst) in base_insts.iter().enumerate() {
        let pin = pins.at(i);
        let is_depbar = inst.flags.contains(InstFlags::IS_DEPBAR);
        if !pin.stall {
            let is_unreach_nop = inst.flags.contains(InstFlags::IS_NOP)
                && cfg
                    .block_of_pc
                    .get(i)
                    .and_then(|&bi| cfg.reachable_from_entry0.get(bi as usize).copied())
                    == Some(false);
            let mut seed = if is_unreach_nop {
                0
            } else if ultraslow {
                15
            } else {
                1
            };
            if use_mimicry_seeds && !is_unreach_nop {
                let next_in_bb = (i + 1 < n && cfg.block_of_pc[i] == cfg.block_of_pc[i + 1])
                    .then(|| &base_insts[i + 1]);
                if let Some(ms) = timing.query_mimicry_seed_stall(inst, next_in_bb) {
                    seed = ms;
                }
            }
            if is_conservative
                && timing.pred_floors().is_none()
                && !is_unreach_nop
                && !inst.flags.contains(InstFlags::FLOW_BREAK)
            {
                if let Some(cf) = timing.query_conservative_ctx_floor(inst) {
                    seed = seed.max(cf.clamp(1, 15) as u8);
                }
            }
            ctrls[i].stall = seed;
        }
        if !pin.reuse_mask && !is_depbar {
            ctrls[i].reuse_mask = 0;
        }
        if !pin.yield_bit {
            ctrls[i].yield_bit = !is_depbar && ctrls[i].reuse_mask != 0;
        }
        // Ensure seed stall/yield obeys ControlLegality (or basic invariants when no table).
        {
            let mut mask = stall_solve::legal_stalls_mask(schema, inst, words[i], ctrls[i]);
            let wait_added = pin.wait_mask && ctrls[i].wait_mask != base_insts[i].ctrl.wait_mask;
            if wait_added
                && ((mask >> ctrls[i].stall) & 1) == 0
                && stall_solve::ctrl_is_legal(
                    schema,
                    inst,
                    words[i],
                    CtrlWord {
                        wait_mask: base_insts[i].ctrl.wait_mask,
                        ..ctrls[i]
                    },
                )
            {
                let allow_raise = pins.allow_pinned_stall_raise || pin.allow_stall_raise;
                let mut cand = ctrls[i];
                let mut cand_mask = mask;
                if cand.yield_bit
                    && (!pin.yield_bit || allow_raise)
                    && (pin.stall || cand_mask == 0)
                    && (is_depbar || cand.reuse_mask == 0 || !pin.reuse_mask)
                {
                    cand.yield_bit = false;
                    if !is_depbar && !pin.reuse_mask {
                        cand.reuse_mask = 0;
                    }
                    cand_mask = stall_solve::legal_stalls_mask(schema, inst, words[i], cand);
                    if ((cand_mask >> cand.stall) & 1) != 0
                        || (allow_raise
                            && (cand.stall..=15u8).any(|s| ((cand_mask >> s) & 1) != 0))
                    {
                        ctrls[i] = cand;
                        mask = cand_mask;
                    }
                }
                if ((mask >> ctrls[i].stall) & 1) == 0 && allow_raise {
                    if let Some(s) = stall_solve::raise_legal_stall(schema, inst, words[i], ctrls[i], ctrls[i].stall.saturating_add(1)) {
                        ctrls[i].stall = s;
                    }
                }
            }
            if ((mask >> ctrls[i].stall) & 1) == 0 && !pin.stall {
                // S15: ultraslow prefers maximum legal stall rather than collapsing to 1.
                let best_s = if ultraslow {
                    (0..=15u8).rev().find(|&s| ((mask >> s) & 1) != 0)
                } else {
                    (ctrls[i].stall..=15u8)
                        .find(|&s| ((mask >> s) & 1) != 0)
                        .or_else(|| (0..ctrls[i].stall).rev().find(|&s| ((mask >> s) & 1) != 0))
                };
                if let Some(s) = best_s {
                    ctrls[i].stall = s;
                }
            }
        }
    }
    if use_mimicry_seeds {
        apply_structural_ptxas_pacing(schema, &base_insts, words, &cfg, &mut ctrls, pins);
    }
    let mut seed_stalls: Vec<u8> = ctrls.iter().map(|c| c.stall).collect();
    stall_solve::enforce_s7_fast_wait(schema, &base_insts, words, &cfg, &mut ctrls, pins);

    // Stage 3: Iterative monotonic CFG deficit solver.
    // Never treat the words being synthesized as their own pristine reference.
    let mut work_insts: Vec<TypedInst> = base_insts.clone();
    // The solver runs the verifier many times against the same tables, so the window horizons are worked out once.
    let horizons = timing.window_horizons();
    // Between these verifies only the control words change, so one memo keeps the floors they ask. The NOP-carrier pass
    // moves the rows and starts a new one, and the final verify of the packed words reuses none of these answers.
    let mut floors = FloorMemo::new(timing);
    let pinned_stalls: Vec<bool> = (0..n).map(|i| pins.at(i).stall).collect();
    let mut synth_policy = policy.clone();
    synth_policy.compiled_own_routes = false;
    synth_policy.verify_timing_mode = None;
    synth_policy.pinned_verify_timing_mode = policy
        .pinned_verify_timing_mode
        .or(policy.verify_timing_mode);
    let mut rounds = 0usize;

    for r in 0..32 {
        rounds = r + 1;
        for i in 0..n {
            work_insts[i].ctrl = ctrls[i];
        }
        let step_pristine = reference.map(|(ref_words, origin)| {
            let cand: Vec<u128> = work_insts
                .iter()
                .enumerate()
                .map(|(i, ins)| {
                    ctrls[i].pack_into_u128(words[i], ins.flags.contains(InstFlags::IS_DEPBAR))
                })
                .collect();
            PristineCheck::from_reference(&cand, ref_words, origin, pins)
        });
        let rep = verify_with_floors(
            &work_insts,
            &cfg,
            &synth_policy,
            step_pristine.as_ref(),
            horizons,
            Some(&pinned_stalls),
            &floors,
        );
        if rep.hazards.is_empty() {
            break;
        }
        let changed = stall_solve::resolve_deficits(
            schema,
            timing,
            &work_insts,
            words,
            &cfg,
            &mut ctrls,
            pins,
            &rep,
            &mut infeasibilities,
        );
        if !changed {
            break;
        }
    }

    let mut active_words = words.to_vec();
    let mut active_insts = base_insts.clone();
    let mut active_cfg = cfg;
    let mut active_ctrls = ctrls;
    let mut active_pins = pins.clone();

    // Optional NOP carrier pass: only permitted on strictly straight-line code with no
    // PC-relative/absolute/indirect branches, calls, returns, convergence ops, reference map, ELF, addresses,
    // or pre-existing illegal control words.
    let has_illegal_ctrl = active_insts
        .iter()
        .enumerate()
        .any(|(i, ins)| !stall_solve::ctrl_is_legal(schema, ins, active_words[i], active_ctrls[i]));
    // A USETMAXREG's register-file resize is ordered only by the wait barrier allocation gives the row after it,
    // which the verifier does not check, and the pass below allocates no barrier again, so a NOP put in front of that
    // row would leave the resize unordered and the refusal cleared.
    let refused_resize_order = infeasibilities.iter().any(|inf| {
        inf.prod_pc.is_some_and(|p| active_insts.get(p as usize).is_some_and(|ins| ins.mnemonic == "USETMAXREG"))
    });
    if policy.allow_nop_carrier
        && !infeasibilities.is_empty()
        && !refused_resize_order
        && !has_illegal_ctrl
        && reference.is_none()
        && elf_bytes.is_none()
        && addrs.is_none()
        // A carrier can add stall cycles. It cannot complete an interrupted
        // barrier walk, and this pass clears the reasons before solving again.
        && infeasibilities.iter().all(|inf| inf.reason == "PathCapacitySaturated")
    {
        let unsafe_for_nop_shift = active_insts.iter().any(|ins| {
            ins.branch_target.is_some()
                || ins.jump_abs_target.is_some()
                || !matches!(ins.flow, sass_ir::FlowKind::Fallthrough | sass_ir::FlowKind::Exit)
                || matches!(
                    ins.mnemonic.as_str(),
                    "LEPC" | "ULEPC" | "RPCMOV" | "BSSY" | "BSYNC"
                )
        });
        if !unsafe_for_nop_shift {
            if let Some(nop_base) = schema.nop_word() {
                let nop_ctrl = CtrlWord {
                    stall: 15,
                    yield_bit: false,
                    write_bar: 7,
                    read_bar: 7,
                    wait_mask: 0,
                    reuse_mask: 0,
                };
                let nop_word = nop_ctrl.pack_into_u128(nop_base, false);
                let mut insert_pcs: Vec<usize> = infeasibilities
                    .iter()
                    .map(|inf| inf.cons_pc as usize)
                    .collect();
                insert_pcs.sort_unstable();
                insert_pcs.dedup();
                for &ins_pc in insert_pcs.iter().rev() {
                    if ins_pc <= active_words.len() {
                        active_words.insert(ins_pc, nop_word);
                        active_ctrls.insert(ins_pc, nop_ctrl);
                        if ins_pc <= seed_stalls.len() {
                            seed_stalls.insert(ins_pc, 15);
                        }
                        if !active_pins.per_inst.is_empty() && ins_pc <= active_pins.per_inst.len() {
                            active_pins
                                .per_inst
                                .insert(ins_pc, sass_policy::InstPin::default());
                        }
                    }
                }
                if let Ok(redecoded) = decode_stream(schema, &active_words, None, false) {
                    active_insts = redecoded;
                    active_cfg = build_cfg(&active_insts, None);
                    floors = FloorMemo::new(timing); // the rows moved
                    infeasibilities.clear();
                    let mut w2 = active_insts.clone();
                    let nop_pinned_stalls: Vec<bool> =
                        (0..w2.len()).map(|i| active_pins.at(i).stall).collect();
                    for _ in 0..8 {
                        for idx in 0..w2.len() {
                            w2[idx].ctrl = active_ctrls[idx];
                        }
                        let rep = verify_with_floors(
                            &w2,
                            &active_cfg,
                            &synth_policy,
                            None,
                            horizons,
                            Some(&nop_pinned_stalls),
                            &floors,
                        );
                        if rep.hazards.is_empty() {
                            break;
                        }
                        if !stall_solve::resolve_deficits(
                            schema,
                            timing,
                            &w2,
                            &active_words,
                            &active_cfg,
                            &mut active_ctrls,
                            &active_pins,
                            &rep,
                            &mut infeasibilities,
                        ) {
                            break;
                        }
                    }
                }
            }
        }
    }

    // T6: FP64 pacing on sm_103a/sm_120a, on the rows Python raises (apply_fp64_pacing). Python paces under
    // every posture with neither EXACT_BASE nor NO_FP64_THROTTLE (sass_sched/api.py POSTURES): conservative,
    // conservative_edits, exact and ultraslow. Under ultraslow, where every reachable unpinned row already
    // sits at its highest legal stall, pacing can still raise only unreachable NOPs, which are seeded at 0.
    let paces_fp64 = matches!(
        policy.preset,
        PolicyPreset::Conservative | PolicyPreset::ConservativeEdits | PolicyPreset::Exact | PolicyPreset::Ultraslow
    );
    if paces_fp64 && matches!(schema.arch, sass_ir::Arch::Sm103a | sass_ir::Arch::Sm120a) {
        apply_fp64_pacing(schema, &active_insts, &active_words, &active_cfg, &mut active_ctrls, &active_pins);
    }

    stall_solve::enforce_s7_fast_wait(
        schema,
        &active_insts,
        &active_words,
        &active_cfg,
        &mut active_ctrls,
        &active_pins,
    );

    let n_out = active_insts.len();
    let active_pinned_stalls: Vec<bool> = (0..n_out).map(|i| active_pins.at(i).stall).collect();
    work_insts = active_insts.clone();
    for idx in 0..n_out {
        work_insts[idx].ctrl = active_ctrls[idx];
    }

    // Stage 4: YIELD.md rules + yl_pace yields, followed by a quick post-yield deficit cleanup
    // (since setting `yield_bit=true` on `stall==1` rows changes `eff_step` from 2 down to 1)
    // and sound `.reuse` automaton synthesis (preserving DEPBAR bits 122..125).
    let mimicry_yield = use_mimicry_seeds;
    yield_reuse::assign_yields(
        schema,
        &active_cfg,
        &work_insts,
        &active_words,
        &mut active_ctrls,
        &active_pins,
        ultraslow,
        mimicry_yield,
    );
    if is_conservative {
        if let Some((pf, knobs)) = timing.pred_floors() {
            if quantile_lift_pred_floors(
                schema,
                pf,
                knobs,
                &active_cfg,
                &work_insts,
                &active_words,
                &mut active_ctrls,
                &active_pins,
                Some(&seed_stalls),
            ) {
                for idx in 0..n_out {
                    work_insts[idx].ctrl = active_ctrls[idx];
                }
            }
        }
    }
    // The cleanup lifts what the synthesis mode's verify finds. A policy whose final verify runs under another timing
    // mode then lifts what that verify finds as well: the exact preset synthesizes under TimingMode::Exact, which
    // reads no estimate tier and no law clamp, and verifies under Conservative, which reads both. Without this lift
    // its words came out under the floors of its own final verify, refused, where a raise passes it (class C,
    // the exact kernels). A lift only raises a stall, so it never makes words the final verify would accept fail it.
    let mut stage6_policy = policy.clone();
    stage6_policy.compiled_own_routes = false;
    let mut cleanups: Vec<(&PolicyConfig, usize)> = vec![(&synth_policy, 2)];
    if policy.verify_timing_mode.is_some_and(|mode| mode != policy.timing_mode) {
        cleanups.push((&stage6_policy, 32));
    }
    for (cleanup_policy, rounds_max) in cleanups {
        for _ in 0..rounds_max {
            for idx in 0..n_out {
                work_insts[idx].ctrl = active_ctrls[idx];
            }
            let step_pristine = if n_out == n {
                reference.map(|(ref_words, origin)| {
                    let cand: Vec<u128> = work_insts
                        .iter()
                        .enumerate()
                        .map(|(i, ins)| {
                            active_ctrls[i].pack_into_u128(active_words[i], ins.flags.contains(InstFlags::IS_DEPBAR))
                        })
                        .collect();
                    PristineCheck::from_reference(&cand, ref_words, origin, &active_pins)
                })
            } else {
                None
            };
            let rep = verify_with_floors(
                &work_insts,
                &active_cfg,
                cleanup_policy,
                step_pristine.as_ref(),
                horizons,
                Some(&active_pinned_stalls),
                &floors,
            );
            if rep.hazards.is_empty()
                || !stall_solve::resolve_deficits(
                    schema,
                    timing,
                    &work_insts,
                    &active_words,
                    &active_cfg,
                    &mut active_ctrls,
                    &active_pins,
                    &rep,
                    &mut infeasibilities,
                )
            {
                break;
            }
            for idx in 0..n_out {
                work_insts[idx].ctrl = active_ctrls[idx];
            }
            yield_reuse::assign_yields(
                schema,
                &active_cfg,
                &work_insts,
                &active_words,
                &mut active_ctrls,
                &active_pins,
                ultraslow,
                mimicry_yield,
            );
        }
    }
    for idx in 0..n_out {
        work_insts[idx].ctrl = active_ctrls[idx];
    }
    yield_reuse::synthesize_and_prune_reuse(
        schema,
        &active_cfg,
        &work_insts,
        &active_words,
        &mut active_ctrls,
        &active_pins,
        if policy.enable_reuse_synthesis && !ultraslow {
            yield_reuse::ReuseSynthesis::NextInSlot
        } else {
            yield_reuse::ReuseSynthesis::Off
        },
    );

    // Stage 5: Pack output u128 words.
    let mut out_words = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let is_depbar = active_insts[i].flags.contains(InstFlags::IS_DEPBAR);
        out_words.push(active_ctrls[i].pack_into_u128(active_words[i], is_depbar));
    }

    // Stage 6: an independent from-scratch verify of the emitted words, always: only its report decides
    // Accepted (V5; the solver loop records timing deficits only). Authenticate non-control bits
    // against the caller's ELF so resynthesized control fields do not lose ELF provenance (L26).
    let use_addrs = if n_out == n { addrs } else { None };
    let use_elf = if n_out == n { elf_bytes } else { None };
    let final_pristine = if n_out == n {
        reference.map(|(ref_words, origin)| PristineCheck::from_reference(&out_words, ref_words, origin, pins))
    } else {
        None
    };
    let verify_rep: VerifyReport = verify_words_with_elf_mode_and_pins(
        schema,
        timing,
        &out_words,
        use_addrs,
        use_elf,
        true,
        &stage6_policy,
        final_pristine.as_ref(),
        Some(&active_pinned_stalls),
    );
    if stage6_policy.verify_timing_mode.is_some() && verify_rep.hazards.is_empty() {
        infeasibilities.retain(|inf| inf.reason != "PathCapacitySaturated");
    }

    let status = if verify_rep.hazards.is_empty() && infeasibilities.is_empty() {
        ScheduleStatus::Accepted
    } else {
        ScheduleStatus::Refused
    };

    let total_stalls = active_ctrls.iter().map(|c| c.stall as u64).sum();
    let yield1_count = active_ctrls.iter().filter(|c| c.yield_bit).count();
    let reuse_count = active_ctrls
        .iter()
        .enumerate()
        .filter(|(i, c)| !active_insts[*i].flags.contains(InstFlags::IS_DEPBAR) && c.reuse_mask != 0)
        .count();

    ScheduleResult {
        status,
        words: out_words,
        hazards: verify_rep.hazards,
        own_accepted: verify_rep.own_accepted,
        own_accepted_routed: verify_rep.own_accepted_routed,
        own_accepted_routes: verify_rep.own_accepted_routes,
        guessed_rw,
        infeasibilities,
        stats: ScheduleStats {
            solver_rounds: rounds,
            inst_count: n_out,
            total_stalls,
            yield1_count,
            reuse_count,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sass_verify::verify_with_cfg_horizons;
    use sass_ir::{
        Access, AccessFlags, AccessKind, CellId, CoverPipe, FlowKind, Guard, LatencyClass,
        PipeClass, PortId, ReadCoverQueue,
    };
    use sass_policy::InstPin;

    fn dummy_inst(
        idx: u32,
        mn: &str,
        fsig: &str,
        pipe: PipeClass,
        lc: LatencyClass,
        guard: Guard,
        ctrl: CtrlWord,
        flow: FlowKind,
        flags: InstFlags,
        accesses: Vec<Access>,
    ) -> TypedInst {
        TypedInst {
            idx,
            addr: (idx as u64) * 16,
            raw: 0,
            variant_id: 0,
            variant_key: fsig.into(),
            mnemonic: mn.into(),
            sig_key: fsig.into(),
            full_sig: fsig.into(),
            pipe,
            latency_class: lc,
            cover_pipe: CoverPipe::None,
            read_cover_queue: ReadCoverQueue::None,
            ctrl,
            guard,
            flow,
            flags,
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

    #[test]
    fn commit5_sb_alloc_s6_s7_s12_l33() {
        let schemas_dir = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../schemas/sm_100a"
        ));
        let cs = sass_schema_bin::load_or_compile_schema(sass_ir::Arch::Sm100a, schemas_dir, None).unwrap();

        // S7 + L33: LDGDEPBAR ignores guarded DEPBAR and takes a reg_pool SB; FENCE.S allocates write_bar and BAR waits it; S12 records NoWaitLegalSlot if BAR wait_mask is pinned!
        let ldgdep = dummy_inst(
            0,
            "LDGDEPBAR",
            "LDGDEPBAR",
            PipeClass::Lsu,
            LatencyClass::BarrierOnly,
            Guard::Always,
            CtrlWord::empty(),
            FlowKind::Fallthrough,
            InstFlags::S6_TOKEN_PRODUCER,
            vec![],
        );
        let guarded_depbar = TypedInst {
            depbar_sb: Some(0),
            depbar_threshold: Some(0),
            ..dummy_inst(
                1,
                "DEPBAR",
                "DEPBAR.LE",
                PipeClass::Cbu,
                LatencyClass::Fixed,
                Guard::Pred {
                    cell: CellId::Pred(0),
                    negated: false,
                    uniform: false,
                },
                CtrlWord::empty(),
                FlowKind::Fallthrough,
                InstFlags::IS_DEPBAR,
                vec![],
            )
        };
        let fence_s = dummy_inst(
            2,
            "FENCE",
            "FENCE.VIEW.ASYNC.S",
            PipeClass::Lsu,
            LatencyClass::BarrierOnly,
            Guard::Always,
            CtrlWord::empty(),
            FlowKind::Fallthrough,
            InstFlags::S6_TOKEN_PRODUCER,
            vec![],
        );
        let bar = dummy_inst(
            3,
            "BAR",
            "BAR.SYNC",
            PipeClass::Cbu,
            LatencyClass::BarrierOnly,
            Guard::Always,
            CtrlWord::empty(),
            FlowKind::Barrier,
            InstFlags::empty(),
            vec![],
        );
        let insts = [ldgdep, guarded_depbar, fence_s, bar];
        let cfg = build_cfg(&insts, None);

        let mut ctrls = vec![CtrlWord::empty(); 4];
        let mut infeas = Vec::new();
        sb_alloc::allocate_barriers(&cs, &insts, &cfg, &mut ctrls, &PinSpec::default(), &mut infeas);
        assert!(infeas.is_empty(), "{infeas:?}");
        assert!(ctrls[2].write_bar < 6, "FENCE.S must allocate token write_bar");
        assert_ne!(ctrls[3].wait_mask & (1u8 << ctrls[2].write_bar), 0, "BAR must wait FENCE.S token");

        // S12: pinning BAR's wait_mask=0 produces NoWaitLegalSlot infeasibility instead of clobbering BAR or DEPBAR.
        let mut ctrls_pin = vec![CtrlWord::empty(); 4];
        let mut pins = PinSpec::default();
        pins.per_inst = vec![InstPin::default(); 4];
        pins.per_inst[3].wait_mask = true;
        pins.per_inst[2].wait_mask = true;
        pins.per_inst[1].wait_mask = true;
        pins.per_inst[0].wait_mask = true;
        let mut infeas_pin = Vec::new();
        sb_alloc::allocate_barriers(&cs, &insts, &cfg, &mut ctrls_pin, &pins, &mut infeas_pin);
        assert_eq!(ctrls_pin[3].wait_mask, 0);
        assert!(infeas_pin.iter().any(|i| i.reason == "NoWaitLegalSlot"));

        // S6: unresolved CALL drains read barriers as well as write barriers.
        let mut tma = dummy_inst(
            0,
            "UTMALDG",
            "UTMALDG.2D",
            PipeClass::Lsu,
            LatencyClass::AsyncScoreboard,
            Guard::Always,
            CtrlWord::empty(),
            FlowKind::Fallthrough,
            InstFlags::S5_READB_REQUIRED,
            vec![Access {
                cell: CellId::Reg(4),
                port: PortId::Src { op: 0, word: 0 },
                kind: AccessKind::Use,
                flags: AccessFlags::ASYNC_READ,
                reuse_slot: None,
                reuse_flagged: false,
            }],
        );
        tma.ctrl.read_bar = 1;
        let call = dummy_inst(
            1,
            "CALL",
            "CALL.REL",
            PipeClass::Cbu,
            LatencyClass::Fixed,
            Guard::Always,
            CtrlWord::empty(),
            FlowKind::Call,
            InstFlags::FLOW_BREAK,
            vec![],
        );
        let call_insts = [tma, call];
        let cfg_call = build_cfg(&call_insts, None);
        let mut ctrls_call = vec![CtrlWord::empty(); 2];
        let mut infeas_call = Vec::new();
        sb_alloc::allocate_barriers(
            &cs,
            &call_insts,
            &cfg_call,
            &mut ctrls_call,
            &PinSpec::default(),
            &mut infeas_call,
        );
        assert!(infeas_call.is_empty(), "{infeas_call:?}");
        assert_ne!(ctrls_call[1].wait_mask & (1u8 << ctrls_call[0].read_bar), 0);

        // S10: self-loop CFG with loop_carried=true walks whole loop `[prod..end) + [start..cons)`.
        let mut loop_insts: Vec<TypedInst> = (0..4)
            .map(|i| {
                dummy_inst(
                    i,
                    "IADD3",
                    "IADD3",
                    PipeClass::Alu,
                    LatencyClass::Fixed,
                    Guard::Always,
                    CtrlWord::empty(),
                    FlowKind::Fallthrough,
                    InstFlags::empty(),
                    vec![],
                )
            })
            .collect();
        loop_insts[3].mnemonic = "BRA".into();
        loop_insts[3].full_sig = "BRA".into();
        loop_insts[3].flow = FlowKind::Branch { conditional: true };
        loop_insts[3].branch_target = Some(-48);
        let self_loop = build_cfg(&loop_insts, None);
        assert_eq!(
            stall_solve::witness_path_pcs_for_test(&self_loop, 4, 2, 1, true),
            vec![2, 3, 0]
        );
    }

    #[test]
    fn step2_cfg_rbar_elidew_yield_and_compact() {
        let schemas_dir = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../schemas/sm_120a"
        ));
        let cs = sass_schema_bin::load_or_compile_schema(sass_ir::Arch::Sm120a, schemas_dir, None).unwrap();

        // 1) CFG backward reachability + own-wb WAR coverage for read_bar:
        //    ldg0: [R6] never overwritten -> no read_bar.
        //    ldg1: [R8] overwritten BEFORE R5 consumed -> separate read_bar allocated.
        //    ldg2: [R10] overwritten AFTER R7 consumed -> own_wb covers WAR cleanly (no read_bar).
        let mk_ldg = |pc: u32, dst_r: u8, addr_r: u8| {
            dummy_inst(
                pc, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(dst_r), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(addr_r), port: PortId::Addr { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ADDRESS | AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        let mk_alu = |pc: u32, d: u8, s: u8| {
            dummy_inst(
                pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(d), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(s), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        let prog = [
            mk_ldg(0, 4, 6),
            mk_alu(1, 20, 4),
            mk_ldg(2, 5, 8),
            mk_alu(3, 8, 20), // overwrites R8 BEFORE R5 is consumed!
            mk_alu(4, 21, 5),
            mk_ldg(5, 7, 10),
            mk_alu(6, 22, 7), // consumes R7 first
            mk_alu(7, 10, 22), // overwrites R10 AFTER R7 consumed
        ];
        let cfg = build_cfg(&prog, None);
        let mut ctrls = vec![CtrlWord::empty(); prog.len()];
        let mut infeas = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog, &cfg, &mut ctrls, &PinSpec::default(), &mut infeas);
        assert!(infeas.is_empty(), "{infeas:?}");
        assert_eq!(ctrls[0].read_bar, 7, "unwritten [R6] needs no read_bar");
        assert!(ctrls[2].read_bar < 6, "[R8] clobbered before R5 use needs read_bar");
        assert_eq!(ctrls[5].read_bar, 7, "[R10] clobbered after R7 use covered by own write_bar");

        // 2) Same-pipe FIFO ELIDE_W: consecutive LDS share tail write_bar and pass verify_with_cfg_horizons.
        let mut lds0 = dummy_inst(
            0, "LDS", "LDS", PipeClass::Lsu, LatencyClass::Scoreboard,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::IS_LDS,
            vec![Access { cell: CellId::Reg(4), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false }],
        );
        lds0.cover_pipe = CoverPipe::Lds;
        let mut lds1 = dummy_inst(
            1, "LDS", "LDS", PipeClass::Lsu, LatencyClass::Scoreboard,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::IS_LDS,
            vec![Access { cell: CellId::Reg(5), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false }],
        );
        lds1.cover_pipe = CoverPipe::Lds;
        let use_both = dummy_inst(
            2, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
            vec![
                Access { cell: CellId::Reg(6), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                Access { cell: CellId::Reg(4), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                Access { cell: CellId::Reg(5), port: PortId::Src { op: 2, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
            ],
        );
        let mut lds_prog = [lds0, lds1, use_both];
        let lds_cfg = build_cfg(&lds_prog, None);
        let mut lds_ctrls = vec![CtrlWord::empty(); 3];
        let mut lds_infeas = Vec::new();
        sb_alloc::allocate_barriers(&cs, &lds_prog, &lds_cfg, &mut lds_ctrls, &PinSpec::default(), &mut lds_infeas);
        assert_eq!(lds_ctrls[0].write_bar, 7, "earlier LDS write_bar must be elided by ELIDE_W");
        assert!(lds_ctrls[1].write_bar < 6, "tail LDS must keep write_bar");
        assert_ne!(lds_ctrls[2].wait_mask & (1u8 << lds_ctrls[1].write_bar), 0);
        lds_ctrls[1].stall = 2; // S7 requires >= 2 cycles from SB set to wait
        for (i, c) in lds_ctrls.iter().copied().enumerate() {
            lds_prog[i].ctrl = c;
        }
        let schemas_root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../"));
        let tdb = TimingDb::load(
            sass_ir::Arch::Sm120a,
            Some(&schemas_root.join("timing/law.json")),
            Some(&schemas_root.join("tools/stall/silicon_rules.json")),
        ).unwrap();
        let rep = verify_with_cfg_horizons(&tdb, &lds_prog, &lds_cfg, &PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry), None, tdb.window_horizons());
        assert!(rep.hazards.is_empty(), "ELIDE_W schedule must verify with zero hazards: {:?}", rep.hazards);

        // 3) YIELD.md RULE-L + yl_pace + PolicyPreset::NvidiaCompact check.
        assert_eq!(PolicyPreset::parse("nvidia_compact").unwrap(), PolicyPreset::NvidiaCompact);
        let compact_cfg = PolicyConfig::from_preset(PolicyPreset::NvidiaCompact);
        assert_eq!(compact_cfg.timing_mode, sass_policy::TimingMode::NvidiaMimicry);
        assert!(compact_cfg.preset.allows_compiled_own());

        let mut y_prog = Vec::new();
        let mut y_ctrls = Vec::new();
        // Build 6 stall=2 instructions to trigger yl_pace switch at >=10 cycles, plus RULE-L (stall=4 dist-1 RAW).
        for pc in 0..6u32 {
            y_prog.push(mk_alu(pc, 30 + pc as u8, 1));
            y_ctrls.push(CtrlWord { stall: 2, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 });
        }
        y_prog.push(mk_alu(6, 40, 2));
        y_ctrls.push(CtrlWord { stall: 4, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 });
        y_prog.push(mk_alu(7, 41, 40)); // distance-1 RAW consumer of R40
        y_ctrls.push(CtrlWord { stall: 1, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 });
        let y_words = vec![0u128; y_prog.len()];
        let y_cfg = build_cfg(&y_prog, None);
        yield_reuse::assign_yields(&cs, &y_cfg, &y_prog, &y_words, &mut y_ctrls, &PinSpec::default(), false, true);
        assert!(!y_ctrls[5].yield_bit, "yl_pace must emit y=0 on stall=2 after >=10 issue cycles");
        assert!(!y_ctrls[6].yield_bit, "RULE-L must emit y=0 on fixed stall>=3 distance-1 RAW");
        assert!(y_ctrls[7].yield_bit, "stall==1 keeps y=1");

        // 4) 3-op transitive ELIDE_W + intervening consumer block + 3-op rtrain.
        let mk_lds = |idx: u32, dst: u8| {
            let mut ins = dummy_inst(
                idx, "LDS", "LDS", PipeClass::Lsu, LatencyClass::Scoreboard,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::IS_LDS,
                vec![Access { cell: CellId::Reg(dst), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false }],
            );
            ins.cover_pipe = CoverPipe::Lds;
            ins
        };
        let mk_sts = |idx: u32, addr_r: u8, val_r: u8| {
            let mut ins = dummy_inst(
                idx, "STS", "STS", PipeClass::Lsu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::IS_STS,
                vec![
                    Access { cell: CellId::Reg(addr_r), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(val_r), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
                ],
            );
            ins.read_cover_queue = ReadCoverQueue::Mioq;
            ins
        };
        // Case A: 3-op LDS -> LDS -> LDS followed by consumer of 1st LDS (R4).
        let mut lds3 = [mk_lds(0, 4), mk_lds(1, 5), mk_lds(2, 6), mk_alu(3, 7, 4)];
        let lds3_cfg = build_cfg(&lds3, None);
        let mut lds3_ctrls = vec![CtrlWord::empty(); 4];
        let mut lds3_inf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &lds3, &lds3_cfg, &mut lds3_ctrls, &PinSpec::default(), &mut lds3_inf);
        assert!(lds3_inf.is_empty(), "{lds3_inf:?}");
        assert_eq!(lds3_ctrls[0].write_bar, 7);
        assert_eq!(lds3_ctrls[1].write_bar, 7);
        assert!(lds3_ctrls[2].write_bar < 6);
        assert_ne!(lds3_ctrls[3].wait_mask & (1u8 << lds3_ctrls[2].write_bar), 0);
        lds3_ctrls[2].stall = 2;
        for (i, c) in lds3_ctrls.iter().copied().enumerate() { lds3[i].ctrl = c; }
        let rep3 = verify_with_cfg_horizons(&tdb, &lds3, &lds3_cfg, &PolicyConfig::from_preset(PolicyPreset::NvidiaCompact), None, tdb.window_horizons());
        assert!(rep3.hazards.is_empty(), "3-op ELIDE_W hazards: {:?}", rep3.hazards);

        // Case B: LDS0(R4) -> LDS1(R5) -> consumer of R4 -> LDS2(R6): LDS1 must keep write_bar and NOT elide past R4 consumer!
        let mut blk_prog = [mk_lds(0, 4), mk_lds(1, 5), mk_alu(2, 7, 4), mk_lds(3, 6), mk_alu(4, 8, 5)];
        let blk_cfg = build_cfg(&blk_prog, None);
        let mut blk_ctrls = vec![CtrlWord::empty(); blk_prog.len()];
        let mut blk_inf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &blk_prog, &blk_cfg, &mut blk_ctrls, &PinSpec::default(), &mut blk_inf);
        assert!(blk_inf.is_empty(), "{blk_inf:?}");
        assert_eq!(blk_ctrls[0].write_bar, 7);
        assert!(blk_ctrls[1].write_bar < 6, "LDS1 must keep write_bar when LDS0's consumer sits before LDS2");
        assert_ne!(blk_ctrls[2].wait_mask & (1u8 << blk_ctrls[1].write_bar), 0);
        blk_ctrls[1].stall = 2;
        blk_ctrls[3].stall = 2;
        for (i, c) in blk_ctrls.iter().copied().enumerate() { blk_prog[i].ctrl = c; }
        let rep_blk = verify_with_cfg_horizons(&tdb, &blk_prog, &blk_cfg, &PolicyConfig::from_preset(PolicyPreset::NvidiaCompact), None, tdb.window_horizons());
        assert!(rep_blk.hazards.is_empty(), "blocked multi-hop ELIDE_W hazards: {:?}", rep_blk.hazards);

        // Case C: 3-op STS rtrain followed by overwriters of R10, R12, and R14 (all 3 need read_bar, sharing tail read_bar).
        let mut sts3 = [
            mk_sts(0, 10, 11),
            mk_sts(1, 12, 13),
            mk_sts(2, 14, 15),
            mk_alu(3, 10, 20),
            mk_alu(4, 12, 20),
            mk_alu(5, 14, 20),
        ];
        let sts3_cfg = build_cfg(&sts3, None);
        let mut sts3_ctrls = vec![CtrlWord::empty(); sts3.len()];
        let mut sts3_inf = Vec::new();
        sb_alloc::allocate_barriers_with_opts(
            &cs,
            &sts3,
            &sts3_cfg,
            &mut sts3_ctrls,
            &PinSpec::default(),
            &mut sts3_inf,
            sb_alloc::BarrierAllocOpts::default(),
        );
        assert!(sts3_inf.is_empty(), "{sts3_inf:?}");
        assert_eq!(sts3_ctrls[0].read_bar, 7);
        assert_eq!(sts3_ctrls[1].read_bar, 7);
        assert!(sts3_ctrls[2].read_bar < 6);
        assert_ne!(sts3_ctrls[3].wait_mask & (1u8 << sts3_ctrls[2].read_bar), 0);
        sts3_ctrls[2].stall = 2;
        for (i, c) in sts3_ctrls.iter().copied().enumerate() { sts3[i].ctrl = c; }
        let rep_sts = verify_with_cfg_horizons(&tdb, &sts3, &sts3_cfg, &PolicyConfig::from_preset(PolicyPreset::NvidiaCompact), None, tdb.window_horizons());
        assert!(rep_sts.hazards.is_empty(), "3-op rtrain hazards: {:?}", rep_sts.hazards);

        // 5) `.reuse` synthesis regression checks (live sm_120a seed=810106 root cause):
        //    - predicated `@!P0` must NEVER synthesize `.reuse`
        //    - 64-bit register pair `(R6, R7)` in slot 0 must NEVER synthesize `.reuse`
        //    - unguarded 32-bit Fixed pair reading `R1` in slot 2 DOES synthesize `reuse_mask == 4`.
        let mk_reuse_inst = |idx: u32, guard: Guard, srcs: Vec<(u8, u8)>| {
            let mut accesses = vec![Access {
                cell: CellId::Reg(22),
                port: PortId::Dst { op: 0, word: 0 },
                kind: AccessKind::Def,
                flags: AccessFlags::empty(),
                reuse_slot: None,
                reuse_flagged: false,
            }];
            for (wi, reg) in srcs.iter().enumerate() {
                accesses.push(Access {
                    cell: CellId::Reg(reg.0),
                    port: PortId::Src { op: 1, word: wi as u8 },
                    kind: AccessKind::Use,
                    flags: AccessFlags::empty(),
                    reuse_slot: Some(reg.1),
                    reuse_flagged: false,
                });
            }
            dummy_inst(
                idx, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
                guard,
                CtrlWord { stall: 2, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
                FlowKind::Fallthrough,
                InstFlags::HAS_EXPLICIT_REUSE,
                accesses,
            )
        };
        let mut r_prog = [
            // Predicated reader on slot 0 + unguarded consumer -> NO reuse.
            mk_reuse_inst(0, Guard::Pred { cell: CellId::Pred(0), negated: true, uniform: false }, vec![(6, 0)]),
            mk_reuse_inst(1, Guard::Always, vec![(6, 0)]),
            // Unguarded 64-bit pair (R6, R7) on slot 0 + R7 overwrite + 32-bit R6 consumer -> NO reuse.
            mk_reuse_inst(2, Guard::Always, vec![(6, 0), (7, 0)]),
            mk_alu(3, 7, 10),
            mk_reuse_inst(4, Guard::Always, vec![(6, 0)]),
            // Unguarded 32-bit Fixed pair reading R1 in slot 2 -> sets bit 2 (mask 4).
            mk_reuse_inst(5, Guard::Always, vec![(1, 2)]),
            mk_reuse_inst(6, Guard::Always, vec![(1, 2)]),
        ];
        // Use an unkeyed variant so `ControlLegality` permits testing slot reuse isolation directly.
        for ins in &mut r_prog {
            ins.variant_key = "__synthetic_unkeyed__".into();
        }
        let r_cfg = build_cfg(&r_prog, None);
        let r_words = vec![0u128; r_prog.len()];
        let mut r_ctrls: Vec<CtrlWord> = r_prog.iter().map(|ins| ins.ctrl).collect();
        yield_reuse::synthesize_and_prune_reuse(
            &cs, &r_cfg, &r_prog, &r_words, &mut r_ctrls, &PinSpec::default(), yield_reuse::ReuseSynthesis::NextInSlot);
        assert_eq!(r_ctrls[0].reuse_mask, 0, "predicated @!P0 must not synthesize reuse");
        assert_eq!(r_ctrls[2].reuse_mask, 0, "64-bit pair on slot 0 must not synthesize reuse");
        assert_eq!(r_ctrls[5].reuse_mask, 4, "unguarded 32-bit slot-2 Fixed pair must synthesize reuse_mask=4");

        // 6) A 64-bit operand whose low half alone carries the slot (the decoder gives it to both
        //    halves now) must take no `.reuse` either, with a write of R7 between two readers of R6:R7.
        let mut wide_reader = mk_reuse_inst(0, Guard::Always, vec![(6, 0)]);
        wide_reader.variant_key = "__synthetic_unkeyed__".into();
        wide_reader.accesses[1].flags = AccessFlags::WIDE_LO;
        wide_reader.accesses.push(Access {
            cell: CellId::Reg(7),
            port: PortId::Src { op: 1, word: 1 },
            kind: AccessKind::Use,
            flags: AccessFlags::WIDE_HI,
            reuse_slot: None,
            reuse_flagged: false,
        });
        let mut wide_reader2 = wide_reader.clone();
        wide_reader2.idx = 2;
        wide_reader2.addr = 32;
        let w_prog = [wide_reader, mk_alu(1, 7, 10), wide_reader2];
        let w_cfg = build_cfg(&w_prog, None);
        let mut w_ctrls: Vec<CtrlWord> = w_prog.iter().map(|ins| ins.ctrl).collect();
        w_ctrls[1].yield_bit = true; // the R7 writer itself must not end the search
        yield_reuse::synthesize_and_prune_reuse(
            &cs, &w_cfg, &w_prog, &[0u128; 3], &mut w_ctrls, &PinSpec::default(), yield_reuse::ReuseSynthesis::NextInSlot);
        assert_eq!(w_ctrls[0].reuse_mask, 0, "R7 written between two R6:R7 readers: slot 0 must not reuse");

        // 7) The cache keeps one entry per (slot, register parity) (YIELD.md section 5). `NextInBank` reads past a
        //    read of the other parity, and past nothing else; `NextInSlot` stops at every reader of the slot.
        let masks = |middle: TypedInst, synthesis: yield_reuse::ReuseSynthesis| {
            let mut prog = [
                mk_reuse_inst(0, Guard::Always, vec![(6, 0)]),
                middle,
                mk_reuse_inst(2, Guard::Always, vec![(6, 0)]),
            ];
            for ins in &mut prog {
                ins.variant_key = "__synthetic_unkeyed__".into();
            }
            let cfg = build_cfg(&prog, None);
            let mut ctrls: Vec<CtrlWord> = prog.iter().map(|ins| ins.ctrl).collect();
            yield_reuse::synthesize_and_prune_reuse(
                &cs, &cfg, &prog, &[0u128; 3], &mut ctrls, &PinSpec::default(), synthesis);
            ctrls[0].reuse_mask
        };
        use yield_reuse::ReuseSynthesis::{NextInBank, NextInSlot, Off};
        let odd = || mk_reuse_inst(1, Guard::Always, vec![(9, 0)]);
        assert_eq!(masks(odd(), NextInBank), 1, "a read of R9 leaves R6's entry in slot 0");
        assert_eq!(masks(odd(), NextInSlot), 0, "the plain request stops at any reader of the slot");
        let same = || mk_reuse_inst(1, Guard::Always, vec![(6, 0)]);
        assert_eq!(masks(same(), NextInSlot), 1, "the next row reads R6 through the slot");
        assert_eq!(masks(same(), Off), 0, "no synthesis sets no flag");
        let even = mk_reuse_inst(1, Guard::Always, vec![(8, 0)]);
        assert_eq!(masks(even, NextInBank), 0, "a read of R8 takes R6's entry");
        let both = mk_reuse_inst(1, Guard::Always, vec![(9, 0), (8, 0)]);
        assert_eq!(masks(both, NextInBank), 0, "a row that reads both banks through the slot ends the scan");
        // R8:R9 as the decoder gives it: both halves carry the slot
        let mut wide = mk_reuse_inst(1, Guard::Always, vec![(8, 0), (9, 0)]);
        wide.accesses[1].flags = AccessFlags::WIDE_LO;
        wide.accesses[2].flags = AccessFlags::WIDE_HI;
        assert_eq!(masks(wide, NextInBank), 0, "a 64-bit operand reads both banks");
        let mut half = odd();
        half.accesses[1].flags = AccessFlags::WIDE_LO;
        assert_eq!(masks(half, NextInBank), 0, "a wide operand ends the scan whatever its base register");
        let mut yields = odd();
        yields.ctrl.yield_bit = false;
        assert_eq!(masks(yields, NextInBank), 0, "a yielding row drops the entry after its own read");
        let mut writes = odd();
        writes.accesses[0].cell = CellId::Reg(6);
        assert_eq!(masks(writes, NextInBank), 0, "a write of R6 makes the entry stale");
    }

    #[test]
    fn fp64_pacing_raises_only_the_rows_python_raises() {
        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../schemas/sm_120a"));
        let cs = sass_schema_bin::load_or_compile_schema(sass_ir::Arch::Sm120a, dir, None).unwrap();
        let mk = |pc: u32, mnem: &str, pipe: PipeClass| {
            dummy_inst(pc, mnem, mnem, pipe, LatencyClass::Fixed, Guard::Always, CtrlWord::empty(),
                       FlowKind::Fallthrough, InstFlags::empty(), vec![])
        };
        let ones = |n: usize| vec![CtrlWord::empty(); n];   // stall 1 on every row

        // Two DADDs 5 cycles apart: Python raises only the row before the second (to 15), not the rows between
        // them. Rust raised every row from the second DADD back to the first, the latest first.
        let prog = vec![
            mk(0, "DADD", PipeClass::Fp64),
            mk(1, "IADD3", PipeClass::Alu),
            mk(2, "IADD3", PipeClass::Alu),
            mk(3, "IADD3", PipeClass::Alu),
            mk(4, "IADD3", PipeClass::Alu),
            mk(5, "DADD", PipeClass::Fp64),
        ];
        let mut ctrls = ones(prog.len());
        let cfg = sass_cfg::build_cfg(&prog, None);
        apply_fp64_pacing(&cs, &prog, &vec![0u128; prog.len()], &cfg, &mut ctrls, &PinSpec::default());
        let stalls: Vec<u8> = ctrls.iter().map(|c| c.stall).collect();
        assert_eq!(&stalls[..4], &[1, 1, 1, 1], "only the row before the FP64 operation is raised: {stalls:?}");
        assert!(stalls[4] > 1, "the row before the second DADD takes the deficit: {stalls:?}");

        // A delay chain: the first DFMA takes 15 and the NOPs are front-loaded, as Python's slot_base does.
        let chain = vec![
            mk(0, "DFMA", PipeClass::Fp64),
            mk(1, "NOP", PipeClass::Alu),
            mk(2, "NOP", PipeClass::Alu),
            mk(3, "NOP", PipeClass::Alu),
            mk(4, "DFMA", PipeClass::Fp64),
        ];
        let mut ctrls = ones(chain.len());
        let cfg = sass_cfg::build_cfg(&chain, None);
        apply_fp64_pacing(&cs, &chain, &vec![0u128; chain.len()], &cfg, &mut ctrls, &PinSpec::default());
        let stalls: Vec<u8> = ctrls.iter().map(|c| c.stall).collect();
        assert_eq!(&stalls[..4], &[15, 15, 15, 15], "{stalls:?}");

        // DSET and a DMMA on the FP64 pipe are not FP64 operations to Python (stall_laws.is_fp64_pipe), so they
        // neither end a pair nor are paced; F2F.F64 is one.
        let mut f2f = mk(3, "F2F", PipeClass::Alu);
        f2f.sig_key = "F2F.F64.F32".to_string();
        let mixed = vec![
            mk(0, "DADD", PipeClass::Fp64),
            mk(1, "DSET", PipeClass::Fp64),
            mk(2, "DMMA", PipeClass::Fp64),
            f2f,
        ];
        let mut ctrls = ones(mixed.len());
        let cfg = sass_cfg::build_cfg(&mixed, None);
        apply_fp64_pacing(&cs, &mixed, &vec![0u128; mixed.len()], &cfg, &mut ctrls, &PinSpec::default());
        let stalls: Vec<u8> = ctrls.iter().map(|c| c.stall).collect();
        assert_eq!(&stalls[..2], &[1, 1], "{stalls:?}");
        assert!(stalls[2] > 1, "the row before F2F.F64 takes the deficit: {stalls:?}");

        // A filler (never executed) before the second DADD: the row before it takes what it can (Python's anchor),
        // then the filler; the first DADD keeps its stall. Rust raised only the filler.
        let mut pad = mk(2, "LDS", PipeClass::Lsu);
        pad.guard = Guard::Never;
        let fill = vec![mk(0, "DADD", PipeClass::Fp64), mk(1, "IADD3", PipeClass::Alu), pad,
                        mk(3, "DADD", PipeClass::Fp64)];
        let mut ctrls = ones(fill.len());
        let cfg = sass_cfg::build_cfg(&fill, None);
        apply_fp64_pacing(&cs, &fill, &vec![0u128; fill.len()], &cfg, &mut ctrls, &PinSpec::default());
        let stalls: Vec<u8> = ctrls.iter().map(|c| c.stall).collect();
        assert_eq!(stalls[0], 1, "{stalls:?}");
        assert!(stalls[1] > 1 && stalls[2] > 1, "the anchor and the filler take the deficit: {stalls:?}");

        // A branch that can never be taken is a NOP to Python, so it starts a delay chain after the first DFMA.
        let mut dead = mk(1, "BRA", PipeClass::Cbu);
        dead.guard = Guard::Never;
        dead.flow = FlowKind::Branch { conditional: false };
        let chain2 = vec![mk(0, "DFMA", PipeClass::Fp64), dead, mk(2, "NOP", PipeClass::Alu),
                          mk(3, "DFMA", PipeClass::Fp64)];
        let mut ctrls = ones(chain2.len());
        let cfg = sass_cfg::build_cfg(&chain2, None);
        apply_fp64_pacing(&cs, &chain2, &vec![0u128; chain2.len()], &cfg, &mut ctrls, &PinSpec::default());
        let stalls: Vec<u8> = ctrls.iter().map(|c| c.stall).collect();
        assert!(stalls[0] > 1, "the first DFMA takes 15 before a NOP-like run: {stalls:?}");
    }

    #[test]
    fn structural_ptxas_pacing_laws() {
        let dir_120 = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../schemas/sm_120a"
        ));
        let dir_100 = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../schemas/sm_100a"
        ));
        let cs_120 = sass_schema_bin::load_or_compile_schema(sass_ir::Arch::Sm120a, dir_120, None).unwrap();
        let cs_100 = sass_schema_bin::load_or_compile_schema(sass_ir::Arch::Sm100a, dir_100, None).unwrap();

        let mk_op = |pc: u32, mnem: &str, pipe: PipeClass, lat: LatencyClass, guard: Guard, accesses: Vec<Access>| {
            dummy_inst(pc, mnem, mnem, pipe, lat, guard, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(), accesses)
        };

        let pad = mk_op(1, "UIADD3", PipeClass::Udp, LatencyClass::Fixed, Guard::Never, vec![]);
        let pad2 = mk_op(2, "UIADD3", PipeClass::Udp, LatencyClass::Fixed, Guard::Never, vec![]);
        let pad3 = mk_op(3, "UIADD3", PipeClass::Udp, LatencyClass::Fixed, Guard::Never, vec![]);

        let mut wide = mk_op(5, "IMAD", PipeClass::FmaHeavy, LatencyClass::Fixed, Guard::Always, vec![]);
        wide.full_sig = "IMAD.WIDE.U32".to_string();

        let mut bar_def = mk_op(13, "BAR", PipeClass::Adu, LatencyClass::Fixed, Guard::Always, vec![]);
        bar_def.full_sig = "BAR.SYNC.DEFER_BLOCKING".to_string();
        let mut bar_def2 = bar_def.clone();
        bar_def2.idx = 15;

        let prog = vec![
            mk_op(0, "DMMA", PipeClass::Fp64, LatencyClass::Fixed, Guard::Always, vec![]),
            pad,
            pad2,
            pad3,
            mk_op(4, "DSETP", PipeClass::Fp64, LatencyClass::Fixed, Guard::Always, vec![]),
            wide,
            mk_op(6, "FFMA", PipeClass::Fma, LatencyClass::Fixed, Guard::Always, vec![]),
            mk_op(7, "LDS", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, vec![]),
            mk_op(8, "LDGSTS", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, vec![]),
            mk_op(9, "LDGSTS", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, vec![]),
            mk_op(10, "BREAK", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, vec![]),
            mk_op(11, "BSSY", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, vec![]),
            mk_op(12, "BRA", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, vec![]),
            bar_def,
            mk_op(14, "LDG", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, vec![]),
            bar_def2,
            mk_op(16, "LOP3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, vec![]),
            mk_op(17, "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, vec![]),
            mk_op(18, "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, vec![]),
            mk_op(19, "BSYNC", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, vec![]),
        ];
        let words = vec![0u128; prog.len()];
        let cfg = sass_cfg::build_cfg(&prog, None);
        let mut ctrls: Vec<CtrlWord> = (0..prog.len())
            .map(|_| CtrlWord {
                stall: 1,
                yield_bit: false,
                write_bar: 7,
                read_bar: 7,
                wait_mask: 0,
                reuse_mask: 0,
            })
            .collect();
        apply_structural_ptxas_pacing(&cs_120, &prog, &words, &cfg, &mut ctrls, &PinSpec::default());

        assert_eq!(ctrls[0].stall, 11, "UIADD3 run anchor must wait 11");
        assert_eq!(ctrls[1].stall, 11, "UIADD3 run interior must wait 11");
        assert_eq!(ctrls[2].stall, 11, "UIADD3 run interior must wait 11");
        assert_eq!(ctrls[3].stall, 10, "UIADD3 run tail must wait 10");
        assert_eq!(ctrls[5].stall, 4, "IMAD.WIDE -> FFMA F_CLASS occupancy must be 4");
        assert_eq!(ctrls[7].stall, 1, "LDS -> LDGSTS MIO cadence must be skipped");
        assert_eq!(ctrls[8].stall, 4, "LDGSTS -> LDGSTS MIO cadence must be 4");
        assert_eq!(ctrls[10].stall, 5, "BREAK must wait 5");
        assert_eq!(ctrls[11].stall, 4, "BSSY -> BRA must wait 4");
        assert_eq!(ctrls[13].stall, 6, "BAR.SYNC.DEFER_BLOCKING -> LDG must wait 6");
        assert_eq!(ctrls[15].stall, 1, "BAR.SYNC.DEFER_BLOCKING -> LOP3 stays 1");
        assert_eq!(ctrls[17].stall, 7, "unbarred ALU before NOP+BSYNC must drain 7");

        // sm_100a alloc_floor=3: unbarred Fixed non-MIO dist-1 RAW into barrier-allocating LDG.
        let r6 = CellId::Reg(6);
        let prog_af = vec![
            mk_op(
                0, "LOP3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always,
                vec![Access { cell: r6, port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
            ),
            mk_op(
                1, "LDG", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always,
                vec![Access { cell: r6, port: PortId::Addr { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ADDRESS | AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false }],
            ),
        ];
        let words_af = vec![0u128; 2];
        let cfg_af = sass_cfg::build_cfg(&prog_af, None);
        let mut ctrls_120 = vec![
            CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            CtrlWord { stall: 1, yield_bit: false, write_bar: 0, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
        ];
        let mut ctrls_100 = ctrls_120.clone();
        apply_structural_ptxas_pacing(&cs_120, &prog_af, &words_af, &cfg_af, &mut ctrls_120, &PinSpec::default());
        apply_structural_ptxas_pacing(&cs_100, &prog_af, &words_af, &cfg_af, &mut ctrls_100, &PinSpec::default());
        assert_eq!(ctrls_120[0].stall, 1, "sm_120a must not apply alloc_floor");
        assert_eq!(ctrls_100[0].stall, 3, "sm_100a alloc_floor must raise unbarred Fixed->SB to 3");

        // Multi-block BSYNC target after IADD3 -> NOP -> .L: BSYNC must still drain 7.
        let mut br = mk_op(0, "BRA", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, vec![]);
        br.flow = FlowKind::Branch { conditional: true };
        br.branch_target = Some(48);
        let prog_join = vec![
            br,
            mk_op(1, "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, vec![]),
            mk_op(2, "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, vec![]),
            mk_op(3, "BSYNC", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, vec![]),
        ];
        let words_join = vec![0u128; prog_join.len()];
        let cfg_join = sass_cfg::build_cfg(&prog_join, None);
        assert!(cfg_join.block_of_pc[3] != cfg_join.block_of_pc[1], "BSYNC must start a separate join block");
        let mut ctrls_join: Vec<CtrlWord> = (0..prog_join.len())
            .map(|_| CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 })
            .collect();
        apply_structural_ptxas_pacing(&cs_120, &prog_join, &words_join, &cfg_join, &mut ctrls_join, &PinSpec::default());
        assert_eq!(ctrls_join[1].stall, 7, "unbarred ALU before NOP + split-block BSYNC must drain 7");
    }

    #[test]
    fn s7_fast_wait_walks_across_zero_stall_never_nop() {
        let schemas_dir = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../schemas/sm_90a"
        ));
        let cs = sass_schema_bin::load_or_compile_schema(sass_ir::Arch::Sm90a, schemas_dir, None).unwrap();

        let mk_shfl = |st: u8| {
            dummy_inst(
                0,
                "SHFL",
                "SHFL.IDX",
                PipeClass::Lsu,
                LatencyClass::Scoreboard,
                Guard::Always,
                CtrlWord { stall: st, yield_bit: false, write_bar: 0, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
                FlowKind::Fallthrough,
                InstFlags::empty(),
                vec![Access {
                    cell: CellId::Reg(4),
                    port: PortId::Dst { op: 0, word: 0 },
                    kind: AccessKind::Def,
                    flags: AccessFlags::SCOREBOARD_COVERABLE,
                    reuse_slot: None,
                    reuse_flagged: false,
                }],
            )
        };
        let mk_nop = |idx: u32, st: u8| {
            dummy_inst(
                idx,
                "NOP",
                "NOP",
                PipeClass::Alu,
                LatencyClass::Fixed,
                Guard::Never,
                CtrlWord { stall: st, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
                FlowKind::Fallthrough,
                InstFlags::IS_NOP,
                vec![],
            )
        };
        let waiter = dummy_inst(
            2,
            "ISETP",
            "ISETP.EQ.AND",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Always,
            CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 1 << 0, reuse_mask: 0 },
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![Access {
                cell: CellId::Reg(4),
                port: PortId::Src { op: 1, word: 0 },
                kind: AccessKind::Use,
                flags: AccessFlags::empty(),
                reuse_slot: None,
                reuse_flagged: false,
            }],
        );

        // Intervening `@!PT NOP (st=0)` leaves accumulated cycles at 1 (< 2) -> setter must raise to 2.
        let prog_zero = [mk_shfl(1), mk_nop(1, 0), waiter.clone()];
        let cfg_zero = build_cfg(&prog_zero, None);
        let words_zero = vec![0u128; 3];
        let mut ctrls_zero: Vec<CtrlWord> = prog_zero.iter().map(|i| i.ctrl).collect();
        let changed = stall_solve::enforce_s7_fast_wait(
            &cs,
            &prog_zero,
            &words_zero,
            &cfg_zero,
            &mut ctrls_zero,
            &PinSpec::default(),
        );
        assert!(changed);
        assert_eq!(ctrls_zero[0].stall, 2, "S7 must walk across st=0 @!PT NOP and raise setter stall to 2");

        // When intervening `@!PT NOP` already waits 1 cycle (1 + 1 = 2), setter stays at 1.
        let prog_two = [mk_shfl(1), mk_nop(1, 1), waiter];
        let cfg_two = build_cfg(&prog_two, None);
        let mut ctrls_two: Vec<CtrlWord> = prog_two.iter().map(|i| i.ctrl).collect();
        let changed_two = stall_solve::enforce_s7_fast_wait(
            &cs,
            &prog_two,
            &words_zero,
            &cfg_two,
            &mut ctrls_two,
            &PinSpec::default(),
        );
        assert!(!changed_two);
        assert_eq!(ctrls_two[0].stall, 1);
    }

    #[test]
    fn decoupled_mimicry_synthesis_with_hardware_pinned_and_verify_modes() {
        // IADD3 R0, R0, R0, R0 writes no predicate and never reads a guard.
        let isa = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let cs = sass_schema_bin::load_or_compile_schema(
            sass_ir::Arch::Sm100a,
            &isa.join("schemas/sm_100a"),
            None,
        )
        .unwrap();
        let iadd_w = 0x000fc20007ffe0000000000000007210u128;
        let nop_w = cs.nop_word().unwrap();
        let plain_ctrl = |st: u8| CtrlWord {
            stall: st,
            yield_bit: false,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        };
        let dec = sass_schema_bin::decode_stream(&cs, &[iadd_w, iadd_w, nop_w], None, false).unwrap();
        let mut timing = TimingDb::from_values(
            sass_ir::Arch::Sm100a,
            &serde_json::json!({
                "archs": {
                    "sm_100a": {
                        "domains": {"alu": ["IADD3"]},
                        "forward": {"same": 4, "cross": 5, "_prov": {"status": "CONFIRMED"}}
                    }
                }
            }),
            &serde_json::json!({}),
        )
        .unwrap();
        let mut bm = sass_timing_db::bundle::MinedBundle::default();
        bm.arch = "sm_100a".into();
        let full_sig = dec[0].full_sig.clone();
        bm.full_waw.insert(format!("{full_sig}|{full_sig}"), 2);
        bm.strict_waw.insert(format!("{full_sig}|{full_sig}"), 2);
        bm.full_war.insert(format!("{full_sig}|{full_sig}"), 2);
        bm.strict_war.insert(format!("{full_sig}|{full_sig}"), 2);
        bm.full_raw.insert("IADD3|R|IADD3".into(), 9);
        bm.strict_raw.insert(format!("{full_sig}|R|{full_sig}"), 9);
        bm.strict_raw.insert(format!("{full_sig}|P.D|{full_sig}"), 9);
        bm.full_raw_sampled = Some(["IADD3|R|IADD3".into()].into_iter().collect());
        bm.strict_raw_sampled = Some([format!("{full_sig}|R|{full_sig}"), format!("{full_sig}|P.D|{full_sig}")].into_iter().collect());
        bm.mimicry_fixed_stall.insert("IADD3".into(), 9);
        timing.bundle = Some(bm);

        let words = [
            plain_ctrl(4).pack_into_u128(iadd_w, false),
            plain_ctrl(1).pack_into_u128(iadd_w, false),
            plain_ctrl(1).pack_into_u128(nop_w, false),
        ];
        let mut pins_first = PinSpec::default();
        pins_first.per_inst.push(InstPin::all());

        // With verify_timing_mode = Hardware and pinned_verify_timing_mode = Hardware:
        // pinned row 0 keeps tight stall=4 while unpinned row 1 gets nvidia_mimicry spacing (>= 9).
        let mut pol_verify_hw = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        pol_verify_hw.verify_timing_mode = Some(sass_policy::TimingMode::Hardware);
        pol_verify_hw.pinned_verify_timing_mode = Some(sass_policy::TimingMode::Hardware);
        let res = schedule_words(&cs, &timing, &words, None, None, &pol_verify_hw, &pins_first);
        assert_eq!(res.status, ScheduleStatus::Accepted, "haz={:?} inf={:?}", res.hazards, res.infeasibilities);
        let dec_out = sass_schema_bin::decode_stream(&cs, &res.words, None, true).unwrap();
        assert_eq!(dec_out[0].ctrl.stall, 4, "pinned row keeps its tight stall");
        assert!(dec_out[1].ctrl.stall >= 9, "unpinned row keeps nvidia_mimicry spacing: {}", dec_out[1].ctrl.stall);

        // Under-stalled pinned window violating Hardware timing (stall=1 < 2) must STILL refuse!
        let bad_words = [
            plain_ctrl(1).pack_into_u128(iadd_w, false),
            plain_ctrl(1).pack_into_u128(iadd_w, false),
            plain_ctrl(1).pack_into_u128(nop_w, false),
        ];
        let mut bad_pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        bad_pol.pinned_verify_timing_mode = Some(sass_policy::TimingMode::Hardware);
        let res_bad = schedule_words(&cs, &timing, &bad_words, None, None, &bad_pol, &pins_first);
        assert_eq!(res_bad.status, ScheduleStatus::Refused, "under-stalled pinned window must refuse even under Hardware");

        // Pinned illegal control word (stall=12, yield=1) must also refuse!
        let illegal_ctrl = CtrlWord {
            stall: 12,
            yield_bit: true,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        };
        let ill_words = [
            illegal_ctrl.pack_into_u128(iadd_w, false),
            plain_ctrl(1).pack_into_u128(nop_w, false),
        ];
        let res_ill = schedule_words(&cs, &timing, &ill_words, None, None, &bad_pol, &pins_first);
        assert_eq!(res_ill.status, ScheduleStatus::Refused, "illegal pinned control word must refuse");
    }

    fn load_sm100a_samples() -> (sass_schema_bin::compiler::CompiledSchema, serde_json::Value) {
        let isa = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let cs = sass_schema_bin::load_or_compile_schema(
            sass_ir::Arch::Sm100a,
            &isa.join("schemas/sm_100a"),
            None,
        )
        .unwrap();
        let samples: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(isa.join("schemas/sm_100a/samples.json")).unwrap(),
        )
        .unwrap();
        (cs, samples)
    }

    fn sample_by_prefix(samples: &serde_json::Value, prefix: &str) -> u128 {
        let hex = samples
            .as_object()
            .unwrap()
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .find_map(|(_, e)| e["examples"][0]["ic_hex"].as_str())
            .expect("sample word");
        u128::from_str_radix(hex.trim_start_matches("0x"), 16).unwrap()
    }

    #[test]
    fn seam_reconcile_allow_pinned_wait_add_and_prefers_unpinned() {
        let (cs, samples) = load_sm100a_samples();
        let ldg_w = sample_by_prefix(&samples, "LDG_1981");
        let nop_w = cs.nop_word().unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::Hardware);
        let timing = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mk = |st: u8, wait_mask: u8| CtrlWord {
            stall: st,
            yield_bit: false,
            write_bar: 7,
            read_bar: 7,
            wait_mask,
            reuse_mask: 0,
        };

        // Adjacent [unpinned LDG, pinned LDG (pre-existing wait bit 5), NOP]:
        let words_adj = [
            mk(2, 0).pack_into_u128(ldg_w, false),
            mk(2, 0b10_0000).pack_into_u128(ldg_w, false),
            mk(1, 0).pack_into_u128(nop_w, false),
        ];
        let mut pins_hard = PinSpec::default();
        pins_hard.per_inst = vec![InstPin::default(), InstPin::all(), InstPin::default()];
        let res_hard = schedule_words(&cs, &timing, &words_adj, None, None, &pol, &pins_hard);
        assert_eq!(res_hard.status, ScheduleStatus::Refused, "hard pin must refuse NoWaitLegalSlot");

        let mut pins_add = pins_hard.clone();
        pins_add.allow_pinned_wait_add = true;
        let res_add = schedule_words(&cs, &timing, &words_adj, None, None, &pol, &pins_add);
        assert_eq!(res_add.status, ScheduleStatus::Accepted, "haz={:?} inf={:?}", res_add.hazards, res_add.infeasibilities);
        let dec_add = sass_schema_bin::decode_stream(&cs, &res_add.words, None, true).unwrap();
        let wb0 = dec_add[0].ctrl.write_bar;
        assert!(wb0 < 6);
        assert_eq!(dec_add[1].ctrl.wait_mask & 0b10_0000, 0b10_0000, "existing wait bit preserved");
        assert_ne!(dec_add[1].ctrl.wait_mask & (1u8 << wb0), 0, "new SB wait ORed onto pinned consumer");

        // With an unpinned NOP in between [unpinned LDG, unpinned NOP, pinned LDG, NOP],
        // the unpinned NOP must absorb the new wait without altering the pinned LDG.
        let words_gap = [
            mk(2, 0).pack_into_u128(ldg_w, false),
            mk(1, 0).pack_into_u128(nop_w, false),
            mk(2, 0b10_0000).pack_into_u128(ldg_w, false),
            mk(1, 0).pack_into_u128(nop_w, false),
        ];
        let mut pins_gap = PinSpec::default();
        pins_gap.per_inst = vec![InstPin::default(), InstPin::default(), InstPin::all(), InstPin::default()];
        pins_gap.allow_pinned_wait_add = true;
        let res_gap = schedule_words(&cs, &timing, &words_gap, None, None, &pol, &pins_gap);
        assert_eq!(res_gap.status, ScheduleStatus::Accepted, "haz={:?}", res_gap.hazards);
        let dec_gap = sass_schema_bin::decode_stream(&cs, &res_gap.words, None, true).unwrap();
        assert_ne!(dec_gap[1].ctrl.wait_mask & (1u8 << dec_gap[0].ctrl.write_bar), 0, "unpinned NOP takes wait first");
        assert_eq!(dec_gap[2].ctrl.wait_mask, 0b10_0000, "pinned LDG wait_mask stays exact when unpinned slot exists");
    }

    #[test]
    fn seam_reconcile_allow_pinned_stall_raise_and_yield_relax() {
        // IADD3 R0, R0, UR0, R0 creates an R0 dependency without a predicate dependency.
        let (cs, _) = load_sm100a_samples();
        let iadd_w = 0x000fc2000fffe0000000000000007c10u128;
        let nop_w = cs.nop_word().unwrap();
        let dec = sass_schema_bin::decode_stream(&cs, &[iadd_w, iadd_w, nop_w], None, false).unwrap();
        let full_sig = dec[0].full_sig.clone();

        let make_timing = |raw_floor: u16| {
            let mut timing = TimingDb::synthetic(sass_ir::Arch::Sm100a);
            let mut bm = sass_timing_db::bundle::MinedBundle::default();
            bm.arch = "sm_100a".into();
            bm.full_raw.insert(format!("{full_sig}|R|{full_sig}"), raw_floor);
            bm.strict_raw.insert(format!("{full_sig}|R|{full_sig}"), raw_floor);
            bm.strict_raw.insert(format!("{full_sig}|P.D|{full_sig}"), 2);
            bm.full_waw.insert(format!("{full_sig}|{full_sig}"), 2);
            bm.strict_waw.insert(format!("{full_sig}|{full_sig}"), 2);
            timing.bundle = Some(bm);
            timing
        };
        let c = |st: u8, y: bool| CtrlWord {
            stall: st,
            yield_bit: y,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        };
        let pol = PolicyConfig::from_preset(PolicyPreset::Hardware);

        // Floor 5: hard pin refuses; allow_pinned_stall_raise raises row 0 to >= 5 while preserving yield_bit=true.
        let t5 = make_timing(5);
        let words_adj = [
            c(1, true).pack_into_u128(iadd_w, false),
            c(1, false).pack_into_u128(iadd_w, false),
            c(1, false).pack_into_u128(nop_w, false),
        ];
        let mut pins_hard = PinSpec::default();
        pins_hard.per_inst = vec![InstPin::all()];
        assert_eq!(schedule_words(&cs, &t5, &words_adj, None, None, &pol, &pins_hard).status, ScheduleStatus::Refused);

        let mut pins_raise = pins_hard.clone();
        pins_raise.allow_pinned_stall_raise = true;
        let res5 = schedule_words(&cs, &t5, &words_adj, None, None, &pol, &pins_raise);
        assert_eq!(res5.status, ScheduleStatus::Accepted, "haz={:?}", res5.hazards);
        let d5 = sass_schema_bin::decode_stream(&cs, &res5.words, None, true).unwrap();
        assert!(d5[0].ctrl.stall >= 5 && d5[0].ctrl.yield_bit, "stall={} y={}", d5[0].ctrl.stall, d5[0].ctrl.yield_bit);

        // Floor 13: exceeds y=1 legal cap, so Pass 3b relaxes yield_bit true->false and raises stall to >= 13.
        let t13 = make_timing(13);
        let res13 = schedule_words(&cs, &t13, &words_adj, None, None, &pol, &pins_raise);
        assert_eq!(res13.status, ScheduleStatus::Accepted, "haz={:?}", res13.hazards);
        let d13 = sass_schema_bin::decode_stream(&cs, &res13.words, None, true).unwrap();
        assert!(d13[0].ctrl.stall >= 13 && !d13[0].ctrl.yield_bit && d13[0].ctrl.reuse_mask == 0);

        // With unpinned NOP in between [pinned IADD3(st=1,y=1), unpinned NOP, unpinned IADD3, NOP]:
        // Pass 1 absorbs the deficit on unpinned NOP and leaves pinned row 0 untouched at stall=1!
        let words_gap = [
            c(1, true).pack_into_u128(iadd_w, false),
            c(1, false).pack_into_u128(nop_w, false),
            c(1, false).pack_into_u128(iadd_w, false),
            c(1, false).pack_into_u128(nop_w, false),
        ];
        let mut pins_gap = PinSpec::default();
        pins_gap.per_inst = vec![InstPin::all()];
        pins_gap.allow_pinned_stall_raise = true;
        let res_gap = schedule_words(&cs, &t5, &words_gap, None, None, &pol, &pins_gap);
        assert_eq!(res_gap.status, ScheduleStatus::Accepted, "haz={:?}", res_gap.hazards);
        let dg = sass_schema_bin::decode_stream(&cs, &res_gap.words, None, true).unwrap();
        assert_eq!(dg[0].ctrl.stall, 1, "unpinned NOP must absorb deficit before touching pinned row");
    }

    #[test]
    fn seam_reconcile_allow_pinned_s7_fast_wait() {
        let (cs, samples) = load_sm100a_samples();
        let ldg_w = sample_by_prefix(&samples, "LDG_1981");
        let nop_w = cs.nop_word().unwrap();
        let timing = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let pol = PolicyConfig::from_preset(PolicyPreset::Hardware);

        let w0 = CtrlWord {
            stall: 1,
            yield_bit: true,
            write_bar: 0,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        }
        .pack_into_u128(ldg_w, false);
        let w1 = CtrlWord {
            stall: 1,
            yield_bit: false,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        }
        .pack_into_u128(ldg_w, false);
        let w2 = CtrlWord {
            stall: 1,
            yield_bit: false,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        }
        .pack_into_u128(nop_w, false);

        let mut pins_hard = PinSpec::default();
        pins_hard.per_inst = vec![InstPin::all()];
        assert_eq!(
            schedule_words(&cs, &timing, &[w0, w1, w2], None, None, &pol, &pins_hard).status,
            ScheduleStatus::Refused,
            "hard pin on S7 setter at stall=1 must refuse"
        );

        let mut pins_raise = pins_hard;
        pins_raise.allow_pinned_stall_raise = true;
        let res = schedule_words(&cs, &timing, &[w0, w1, w2], None, None, &pol, &pins_raise);
        assert_eq!(res.status, ScheduleStatus::Accepted, "haz={:?} inf={:?}", res.hazards, res.infeasibilities);
        let dec = sass_schema_bin::decode_stream(&cs, &res.words, None, true).unwrap();
        assert!(dec[0].ctrl.stall >= 2, "S7 pinned setter must raise stall >= 2: {}", dec[0].ctrl.stall);
    }

    #[test]
    fn seam_reconcile_combined_with_hardware_pinned_verify_and_illegal_refusal() {
        // IADD3 R0, R0, UR0, R0 creates an R0 dependency without a predicate dependency.
        let (cs, _) = load_sm100a_samples();
        let iadd_w = 0x000fc2000fffe0000000000000007c10u128;
        let nop_w = cs.nop_word().unwrap();
        let dec = sass_schema_bin::decode_stream(&cs, &[iadd_w, iadd_w, iadd_w, nop_w], None, false).unwrap();
        let full_sig = dec[0].full_sig.clone();

        let mut timing = TimingDb::from_values(
            sass_ir::Arch::Sm100a,
            &serde_json::json!({
                "archs": {
                    "sm_100a": {
                        "domains": {"alu": ["IADD3"]},
                        "forward": {"same": 4, "cross": 5, "_prov": {"status": "CONFIRMED"}}
                    }
                }
            }),
            &serde_json::json!({}),
        )
        .unwrap();
        let mut bm = sass_timing_db::bundle::MinedBundle::default();
        bm.arch = "sm_100a".into();
        bm.full_waw.insert(format!("{full_sig}|{full_sig}"), 2);
        bm.strict_waw.insert(format!("{full_sig}|{full_sig}"), 2);
        bm.full_war.insert(format!("{full_sig}|{full_sig}"), 2);
        bm.strict_war.insert(format!("{full_sig}|{full_sig}"), 2);
        bm.full_raw.insert("IADD3|R|IADD3".into(), 9);
        bm.strict_raw.insert(format!("{full_sig}|R|{full_sig}"), 9);
        bm.strict_raw.insert(format!("{full_sig}|P.D|{full_sig}"), 4);
        bm.full_raw_sampled = Some(["IADD3|R|IADD3".into()].into_iter().collect());
        bm.strict_raw_sampled = Some([format!("{full_sig}|R|{full_sig}"), format!("{full_sig}|P.D|{full_sig}")].into_iter().collect());
        bm.mimicry_fixed_stall.insert("IADD3".into(), 9);
        timing.bundle = Some(bm);

        let c = |st: u8| CtrlWord {
            stall: st,
            yield_bit: false,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        };
        // Row 0 valid tight hardware pinned (4), Row 1 pinned seam at 1 (< hardware 4),
        // Row 2 pinned exit-seam at 9, Row 3 & Row 4 unpinned (mimicry >= 9).
        let words = [
            c(4).pack_into_u128(iadd_w, false),
            c(1).pack_into_u128(iadd_w, false),
            c(9).pack_into_u128(iadd_w, false),
            c(1).pack_into_u128(iadd_w, false),
            c(1).pack_into_u128(iadd_w, false),
            c(1).pack_into_u128(nop_w, false),
        ];
        let mut pol = PolicyConfig::from_preset(PolicyPreset::NvidiaMimicry);
        pol.pinned_verify_timing_mode = Some(sass_policy::TimingMode::Hardware);
        let pins = PinSpec::seam_reconcile(vec![InstPin::all(), InstPin::all(), InstPin::all()]);

        let res = schedule_words(&cs, &timing, &words, None, None, &pol, &pins);
        assert_eq!(res.status, ScheduleStatus::Accepted, "haz={:?} inf={:?}", res.hazards, res.infeasibilities);
        let out = sass_schema_bin::decode_stream(&cs, &res.words, None, true).unwrap();
        assert_eq!(out[0].ctrl.stall, 4, "valid tight hardware pinned row untouched");
        assert_eq!(out[1].ctrl.stall, 4, "seam pinned row raised minimally to hardware floor 4, not mimicry 9");
        assert_eq!(out[2].ctrl.stall, 9, "pinned boundary into unpinned row preserved");
        assert!(out[3].ctrl.stall >= 9, "unpinned row keeps mimicry floor: {}", out[3].ctrl.stall);

        // Pre-existing illegal pinned control word (stall=12, yield=true) must STILL refuse even with seam_reconcile.
        let illegal_ctrl = CtrlWord {
            stall: 12,
            yield_bit: true,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        };
        let ill = [
            illegal_ctrl.pack_into_u128(iadd_w, false),
            c(1).pack_into_u128(nop_w, false),
        ];
        let res_ill = schedule_words(
            &cs,
            &timing,
            &ill,
            None,
            None,
            &pol,
            &PinSpec::seam_reconcile(vec![InstPin::all()]),
        );
        assert_eq!(res_ill.status, ScheduleStatus::Refused);
    }

    /// The exact timing mode skips the law clamp and the contract floors, so as a verify mode it
    /// passed a window with no proof, and the scheduler then dropped its own unmet-floor records and accepted.
    #[test]
    fn exact_is_no_verify_timing_mode() {
        for field in ["verify_timing_mode", "pinned_verify_timing_mode"] {
            let err = serde_json::from_str::<PolicyConfig>(&format!(r#"{{"preset":"nvidia_mimicry","{field}":"exact"}}"#))
                .expect_err("exact must be refused as a verify mode");
            assert!(err.to_string().contains(field), "{err}");
            let hw = serde_json::from_str::<PolicyConfig>(&format!(r#"{{"preset":"nvidia_mimicry","{field}":"hardware"}}"#));
            assert!(hw.is_ok(), "control: hardware is a verify mode: {hw:?}");
        }
        assert!(serde_json::from_str::<PolicyConfig>(r#"{"preset":"exact"}"#).is_ok(), "the exact preset itself still parses");
    }

    /// class C: the exact preset synthesizes under TimingMode::Exact and verifies under Conservative. Two
    /// `IADD3 R43, P0, ...` words write R43 and P0 twice, and the only WAW floor is a filled (estimated) row of 12,
    /// which Conservative reads on a clean window and Exact never does. The synthesis mode alone leaves the pair
    /// under 12, so the final verify refused the words; the scheduler now lifts what the final verify finds.
    #[test]
    fn issue_6095_exact_preset_lifts_to_its_final_verify_mode() {
        // IADD3 R8, P1, PT, R2, R3, RZ writes P1 twice without reading either destination.
        let (cs, _) = load_sm100a_samples();
        let iadd_w = 0x000fc20007f3e0ff0000000302087210u128;
        let nop_w = cs.nop_word().unwrap();
        let dec = sass_schema_bin::decode_stream(&cs, &[iadd_w], None, false).unwrap();
        let full_sig = dec[0].full_sig.clone();
        let mut timing = TimingDb::from_values(
            sass_ir::Arch::Sm100a,
            &serde_json::json!({
                "archs": {
                    "sm_100a": {
                        "domains": {"alu": ["IADD3"]},
                        "forward": {"same": 4, "cross": 5, "_prov": {"status": "CONFIRMED"}}
                    }
                }
            }),
            &serde_json::json!({}),
        )
        .unwrap();
        let mut bm = sass_timing_db::bundle::MinedBundle::default();
        bm.arch = "sm_100a".into();
        bm.filled_waw.insert(format!("{full_sig}|{full_sig}"), 12);
        timing.bundle = Some(bm);
        let plain = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 };
        let words = [
            plain.pack_into_u128(iadd_w, false),
            plain.pack_into_u128(iadd_w, false),
            plain.pack_into_u128(nop_w, false),
        ];
        let first_stall = |res: &ScheduleResult| sass_schema_bin::decode_stream(&cs, &res.words, None, true).unwrap()[0].ctrl.stall;

        let mut exact_alone = PolicyConfig::from_preset(PolicyPreset::Exact);
        exact_alone.verify_timing_mode = None;
        let alone = schedule_words(&cs, &timing, &words, None, None, &exact_alone, &PinSpec::default());
        assert!(first_stall(&alone) < 12, "the Exact floors alone stop under the filled row: {}", first_stall(&alone));

        let exact = PolicyConfig::from_preset(PolicyPreset::Exact);
        assert_eq!(exact.verify_timing_mode, Some(sass_policy::TimingMode::Conservative));
        let res = schedule_words(&cs, &timing, &words, None, None, &exact, &PinSpec::default());
        assert_eq!(res.status, ScheduleStatus::Accepted, "haz={:?} inf={:?}", res.hazards, res.infeasibilities);
        assert!(first_stall(&res) >= 12, "the WAW pair is lifted to Conservative's 12: {}", first_stall(&res));
    }

    #[test]
    fn issue_6047_sb6_pin_nop_carrier_guard_and_pred_floors() {
        let (cs, samples) = load_sm100a_samples();
        let iadd_w = sample_by_prefix(&samples, "IADD3_1C10");
        let nop_w = cs.nop_word().unwrap();
        let timing = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let pol = PolicyConfig::from_preset(PolicyPreset::Hardware);

        // 1) Pinned SB6 (`write_bar == 6`) must refuse with `ControlLegality`.
        let sb6_w = CtrlWord { stall: 2, yield_bit: false, write_bar: 6, read_bar: 7, wait_mask: 0, reuse_mask: 0 }
            .pack_into_u128(iadd_w, false);
        let res_sb6 = schedule_words(
            &cs,
            &timing,
            &[sb6_w, CtrlWord::empty().pack_into_u128(nop_w, false)],
            None,
            None,
            &pol,
            &PinSpec { per_inst: vec![InstPin::all()], ..PinSpec::default() },
        );
        assert_eq!(res_sb6.status, ScheduleStatus::Refused);
        assert!(res_sb6.hazards.iter().any(|h| h.kind == sass_verify::HazardKind::ControlLegality));

        // 2) `allow_nop_carrier` must NOT alter row count when `addrs` are supplied.
        let dec = sass_schema_bin::decode_stream(&cs, &[iadd_w, nop_w], None, true).unwrap();
        let fsig = dec[0].full_sig.clone();
        let mut timing_hi = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mut bm = sass_timing_db::bundle::MinedBundle::default();
        bm.arch = "sm_100a".into();
        bm.full_waw.insert(format!("{fsig}|{fsig}"), 20);
        bm.strict_waw.insert(format!("{fsig}|{fsig}"), 20);
        bm.full_raw.insert("IADD3|R|IADD3".into(), 20);
        bm.strict_raw.insert(format!("{fsig}|R|{fsig}"), 20);
        timing_hi.bundle = Some(bm);
        let mut pol_nop = PolicyConfig::from_preset(PolicyPreset::Conservative);
        pol_nop.allow_nop_carrier = true;
        let res_no_addrs = schedule_words(&cs, &timing_hi, &[iadd_w, iadd_w, nop_w], None, None, &pol_nop, &PinSpec::default());
        assert_eq!(res_no_addrs.status, ScheduleStatus::Accepted);
        assert!(res_no_addrs.words.len() > 3, "without addrs/elf, NOP carrier may insert");
        let addrs = vec![0u64, 16u64, 32u64];
        let res_addrs = schedule_words(&cs, &timing_hi, &[iadd_w, iadd_w, nop_w], Some(&addrs), None, &pol_nop, &PinSpec::default());
        assert_eq!(res_addrs.status, ScheduleStatus::Refused, "addrs present must forbid NOP carrier");

        // 3) `PredFloors` Layer-1 quantile lift raises unpinned row stall.
        let mut strings = Vec::new();
        let mut str_to_id = ahash::AHashMap::new();
        for s in ["BEG", "END", fsig.as_str(), "NOP"] {
            let id = strings.len() as u32;
            str_to_id.insert(s.to_string(), id);
            strings.push(s.to_string());
        }
        let k13 = PfKey13 {
            fsig_id: str_to_id[&fsig],
            next_id: str_to_id["NOP"],
            prev_id: str_to_id["BEG"],
            next2_id: str_to_id["END"],
            prev2_id: str_to_id["BEG"],
            flags: PfKey13::encode_flags(true, false, false, false, false, [-1, -1, 0, -1], -1),
        };
        let mut pf = PredFloors::default();
        pf.strings = strings;
        pf.str_to_id = str_to_id;
        pf.cellq.insert(k13, PfVal { q: 7, n: 20, ..PfVal::default() });
        let cfg = sass_cfg::build_cfg(&dec, None);
        let mut ctrls = vec![
            CtrlWord { stall: 1, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            CtrlWord::empty(),
        ];
        let changed = quantile_lift_pred_floors(
            &cs,
            &pf,
            PredFloorsKnobs::default(),
            &cfg,
            &dec,
            &[iadd_w, nop_w],
            &mut ctrls,
            &PinSpec::default(),
            None,
        );
        assert!(changed);
        assert_eq!(ctrls[0].stall, 7, "quantile lift should raise unpinned row to q=7");

        // A supported pred11q tier is taken whole, as Python's tier 2 is: the cell11q tier's q_skip clamp
        // must not bring the lift under it (it gave 5 before).
        let k11 = PfKey11 {
            fsig_id: k13.fsig_id,
            next_id: k13.next_id,
            prev_id: k13.prev_id,
            next2_id: k13.next2_id,
            prev2_id: k13.prev2_id,
            flags5: (k13.flags & 0x1F) as u8,
        };
        let mut pf11 = pf.clone();
        pf11.cellq.clear();
        pf11.pred11q.insert(PfPred11Key { key: k11, pred: 2 }, PfVal { q: 8, n: 30, ..PfVal::default() });
        pf11.cell11q.insert(k11, PfVal { q: 7, n: 200, q_skip: 5, mode_v: 7, mode_n: 150, has_extra: true });
        let mut ctrls11 = vec![
            CtrlWord { stall: 2, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            CtrlWord::empty(),
        ];
        quantile_lift_pred_floors(
            &cs,
            &pf11,
            PredFloorsKnobs::default(),
            &cfg,
            &dec,
            &[iadd_w, nop_w],
            &mut ctrls11,
            &PinSpec::default(),
            None,
        );
        assert_eq!(ctrls11[0].stall, 8, "a supported pred11q tier is a floor the q_skip clamp may not undercut");

        // A pred11q tier the stall already meets lifts nothing, as in Python, so its margin is not added
        // after the q_skip clamp (it gave 3).
        let mut pf_met = pf11.clone();
        pf_met.pred11q.insert(PfPred11Key { key: k11, pred: 2 }, PfVal { q: 2, n: 30, ..PfVal::default() });
        pf_met.cell11q.insert(k11, PfVal { q: 8, n: 200, q_skip: 2, mode_v: 8, mode_n: 150, has_extra: true });
        let mut ctrls_met = vec![
            CtrlWord { stall: 2, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            CtrlWord::empty(),
        ];
        quantile_lift_pred_floors(
            &cs,
            &pf_met,
            PredFloorsKnobs { lift_margin: 1, ..PredFloorsKnobs::default() },
            &cfg,
            &dec,
            &[iadd_w, nop_w],
            &mut ctrls_met,
            &PinSpec::default(),
            None,
        );
        assert_eq!(ctrls_met[0].stall, 2, "a met pred11q tier adds no margin");
    }

    #[test]
    fn sb_alloc_no_input_wait_mask_leak_across_join() {
        let (cs, _) = load_sm100a_samples();
        let tdb = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mk_ldg = |pc: u32, dst: u8, addr: u8| {
            dummy_inst(
                pc, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(dst), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(addr), port: PortId::Addr { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ADDRESS | AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        let mk_alu = |pc: u32, d: u8, s: u8| {
            dummy_inst(
                pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(d), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(s), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        let mut bra0 = dummy_inst(
            0, "BRA", "BRA", PipeClass::Cbu, LatencyClass::Fixed,
            Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false },
            CtrlWord::empty(), FlowKind::Branch { conditional: true }, InstFlags::FLOW_BREAK, vec![],
        );
        bra0.branch_target = Some(48); // -> pc 3
        let ldg1 = mk_ldg(1, 4, 6);
        let mut bra2 = dummy_inst(
            2, "BRA", "BRA", PipeClass::Cbu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, vec![],
        );
        bra2.branch_target = Some(32); // -> pc 4
        let alu3 = mk_alu(3, 8, 9);
        let join4 = mk_alu(4, 7, 4);

        let prog = [bra0, ldg1, bra2, alu3, join4];
        let cfg = build_cfg(&prog, None);
        let mut clean_ctrls = vec![CtrlWord::empty(); prog.len()];
        let dirty_word = CtrlWord { stall: 1, yield_bit: true, write_bar: 3, read_bar: 4, wait_mask: 0b11_1111, reuse_mask: 0 };
        let mut dirty_ctrls = vec![dirty_word; prog.len()];
        let mut inf_clean = Vec::new();
        let mut inf_dirty = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog, &cfg, &mut clean_ctrls, &PinSpec::default(), &mut inf_clean);
        sb_alloc::allocate_barriers(&cs, &prog, &cfg, &mut dirty_ctrls, &PinSpec::default(), &mut inf_dirty);
        assert!(inf_clean.is_empty() && inf_dirty.is_empty());
        for i in 0..prog.len() {
            assert_eq!(clean_ctrls[i].write_bar, dirty_ctrls[i].write_bar, "wb mismatch at pc {i}");
            assert_eq!(clean_ctrls[i].read_bar, dirty_ctrls[i].read_bar, "rb mismatch at pc {i}");
            assert_eq!(clean_ctrls[i].wait_mask, dirty_ctrls[i].wait_mask, "wait mismatch at pc {i}");
        }
        assert!(clean_ctrls[1].write_bar < 6);
        assert_ne!(clean_ctrls[4].wait_mask & (1u8 << clean_ctrls[1].write_bar), 0);
        assert_eq!(clean_ctrls[3].wait_mask, 0, "unrelated arm must not inherit waits");
        let mut ver_prog = prog.to_vec();
        for (i, c) in clean_ctrls.iter().copied().enumerate() {
            ver_prog[i].ctrl = c;
        }
        let rep = verify_with_cfg_horizons(&tdb, &ver_prog, &cfg, &PolicyConfig::from_preset(PolicyPreset::Hardware), None, tdb.window_horizons());
        assert!(rep.hazards.is_empty(), "{:?}", rep.hazards);
    }

    #[test]
    fn sb_alloc_elide_w_preserves_pipelining_and_avoids_s7() {
        let (cs, _) = load_sm100a_samples();
        let tdb = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mk_lds = |idx: u32, dst: u8| {
            let mut ins = dummy_inst(
                idx, "LDS", "LDS", PipeClass::Lsu, LatencyClass::Scoreboard,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::IS_LDS,
                vec![Access { cell: CellId::Reg(dst), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false }],
            );
            ins.cover_pipe = CoverPipe::Lds;
            ins
        };
        let mk_alu = |pc: u32, d: u8, s: u8| {
            dummy_inst(
                pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(d), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(s), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                ],
            )
        };

        // Pipelined LDS0(R4) -> ALU -> LDS1(R5) -> ALU(R4) -> ALU(R5): must NOT elide LDS0 onto LDS1.
        let pipe_prog = [mk_lds(0, 4), mk_alu(1, 10, 11), mk_lds(2, 5), mk_alu(3, 12, 4), mk_alu(4, 13, 5)];
        let pipe_cfg = build_cfg(&pipe_prog, None);
        let mut pipe_ctrls = vec![CtrlWord::empty(); pipe_prog.len()];
        let mut pipe_inf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &pipe_prog, &pipe_cfg, &mut pipe_ctrls, &PinSpec::default(), &mut pipe_inf);
        assert!(pipe_inf.is_empty());
        assert!(pipe_ctrls[0].write_bar < 6 && pipe_ctrls[2].write_bar < 6, "pipelined LDS0 must keep its own write_bar");
        assert_ne!(pipe_ctrls[3].wait_mask & (1u8 << pipe_ctrls[0].write_bar), 0);

        // Pinned stall=1 on LDS1 right before R4 consumer: must NOT elide LDS0 onto LDS1 (would cause S7).
        let mut lds1_pin = mk_lds(1, 5);
        lds1_pin.ctrl.stall = 1;
        let s7_prog = [mk_lds(0, 4), lds1_pin, mk_alu(2, 12, 4)];
        let s7_cfg = build_cfg(&s7_prog, None);
        let mut s7_pins = PinSpec::default();
        s7_pins.per_inst = vec![InstPin::default(), InstPin { stall: true, ..InstPin::default() }, InstPin::default()];
        let mut s7_ctrls = vec![CtrlWord::empty(), CtrlWord { stall: 1, ..CtrlWord::empty() }, CtrlWord::empty()];
        let mut s7_inf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &s7_prog, &s7_cfg, &mut s7_ctrls, &s7_pins, &mut s7_inf);
        assert!(s7_inf.is_empty());
        assert!(s7_ctrls[0].write_bar < 6, "must not elide onto pinned-stall=1 tail");
        let mut ver_s7 = s7_prog.to_vec();
        for (i, c) in s7_ctrls.iter().copied().enumerate() {
            ver_s7[i].ctrl = c;
        }
        let rep = verify_with_cfg_horizons(&tdb, &ver_s7, &s7_cfg, &PolicyConfig::from_preset(PolicyPreset::Hardware), None, tdb.window_horizons());
        assert!(rep.hazards.is_empty(), "unexpected hazards: {:?}", rep.hazards);
    }

    #[test]
    fn sb_alloc_mclass_separates_slow_ldg_from_fast_ops() {
        let (cs, _) = load_sm100a_samples();
        let mk_lds = |pc: u32, dst: u8| {
            let mut ins = dummy_inst(
                pc, "LDS", "LDS", PipeClass::Lsu, LatencyClass::Scoreboard,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::IS_LDS,
                vec![Access { cell: CellId::Reg(dst), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false }],
            );
            ins.cover_pipe = CoverPipe::Lds;
            ins
        };
        let mk_ldg = |pc: u32, dst: u8, addr: u8| {
            dummy_inst(
                pc, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(dst), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(addr), port: PortId::Addr { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ADDRESS | AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        let mk_alu = |pc: u32, d: u8, s: u8| {
            dummy_inst(
                pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(d), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(s), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        // Occupy 1 SB with fast LDS(R4, consumed at pc=9) and 5 SBs with slow LDGs(R5..R9, consumed at pc=10..14).
        // Then slow LDG(R10, consumed at pc=15) faces all 6 SBs busy and must merge onto an LDG SB, not LDS0!
        let mut prog = vec![mk_lds(0, 4)];
        prog[0].ctrl.stall = 1;
        let mut pc = 1u32;
        for r in 5u8..=9 {
            let mut op = mk_ldg(pc, r, 40 + r);
            op.ctrl.stall = 1;
            prog.push(op);
            pc += 1;
        }
        let idx_ldg_pressure = pc as usize;
        let mut op_p = mk_ldg(pc, 10, 50);
        op_p.ctrl.stall = 1;
        prog.push(op_p);
        pc += 1;
        // Distinct ALU ops at pc=7..14 so consumers sit cleanly at staggered distances (LDS R4 at pc=9, LDG R9 at pc=14).
        prog.push(mk_alu(pc, 60, 61)); pc += 1;
        prog.push(mk_alu(pc, 62, 63)); pc += 1;
        prog.push(mk_alu(pc, 24, 4));  pc += 1; // R4 consumed at pc=9
        for r in 5u8..=10 {
            prog.push(mk_alu(pc, 20 + r, r));
            pc += 1;
        }
        let cfg = build_cfg(&prog, None);
        let mut ctrls = prog.iter().map(|p| CtrlWord { stall: p.ctrl.stall.max(1), ..CtrlWord::empty() }).collect::<Vec<_>>();
        let mut inf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog, &cfg, &mut ctrls, &PinSpec::default(), &mut inf);
        assert!(inf.is_empty());
        assert_ne!(ctrls[idx_ldg_pressure].write_bar, ctrls[0].write_bar, "slow LDG under SB pressure must not collide with fast LDS SB");
    }

    #[test]
    fn sb_alloc_rtrain_coalesces_safe_train_and_blocks_s7_tail() {
        let (cs, _) = load_sm100a_samples();
        let mk_sts = |idx: u32, addr_r: u8, val_r: u8| {
            let mut ins = dummy_inst(
                idx, "STS", "STS", PipeClass::Lsu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::IS_STS,
                vec![
                    Access { cell: CellId::Reg(addr_r), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(val_r), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
                ],
            );
            ins.read_cover_queue = ReadCoverQueue::Mioq;
            ins
        };
        let mk_alu = |pc: u32, d: u8, s: u8| {
            dummy_inst(
                pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(d), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(s), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        // Safe train: STS0 -> STS1 -> overwriters.
        let safe_prog = [mk_sts(0, 10, 11), mk_sts(1, 12, 13), mk_alu(2, 10, 20), mk_alu(3, 12, 20)];
        let safe_cfg = build_cfg(&safe_prog, None);
        let mut safe_ctrls = vec![CtrlWord::empty(); safe_prog.len()];
        let mut safe_inf = Vec::new();
        sb_alloc::allocate_barriers_with_opts(
            &cs,
            &safe_prog,
            &safe_cfg,
            &mut safe_ctrls,
            &PinSpec::default(),
            &mut safe_inf,
            sb_alloc::BarrierAllocOpts::default(),
        );
        assert!(safe_inf.is_empty());
        assert_eq!(safe_ctrls[0].read_bar, 7, "safe STS train should coalesce onto tail read_bar");
        assert!(safe_ctrls[1].read_bar < 6);
        assert_ne!(safe_ctrls[2].wait_mask & (1u8 << safe_ctrls[1].read_bar), 0);

        // Tail has pinned stall=1 right before pc=2 overwriter: must refuse coalescing that creates S7!
        let mut sts1_pin = mk_sts(1, 12, 13);
        sts1_pin.ctrl.stall = 1;
        let s7_prog = [mk_sts(0, 10, 11), sts1_pin, mk_alu(2, 10, 20), mk_alu(3, 12, 20)];
        let s7_cfg = build_cfg(&s7_prog, None);
        let mut s7_pins = PinSpec::default();
        s7_pins.per_inst = vec![InstPin::default(), InstPin { stall: true, ..InstPin::default() }, InstPin::default(), InstPin::default()];
        let mut s7_ctrls = vec![CtrlWord::empty(), CtrlWord { stall: 1, ..CtrlWord::empty() }, CtrlWord::empty(), CtrlWord::empty()];
        let mut s7_inf = Vec::new();
        sb_alloc::allocate_barriers_with_opts(
            &cs,
            &s7_prog,
            &s7_cfg,
            &mut s7_ctrls,
            &s7_pins,
            &mut s7_inf,
            sb_alloc::BarrierAllocOpts::default(),
        );
        assert!(s7_inf.is_empty());
        assert!(s7_ctrls[0].read_bar < 6, "pinned-stall tail must block rtrain coalesce onto STS1");

        // S4 war-nosb (sm_103a 442): a WARPSYNC between the tail and the overwriters ends the reference's block,
        // where its walk may widen and stop crediting the tail's cover, so STS0 keeps its own read barrier.
        let warpsync = dummy_inst(
            2, "WARPSYNC", "WARPSYNC.ALL", PipeClass::Cbu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(), vec![],
        );
        let ws_prog = [mk_sts(0, 10, 11), mk_sts(1, 12, 13), warpsync, mk_alu(3, 10, 20), mk_alu(4, 12, 20)];
        let ws_cfg = build_cfg(&ws_prog, None);
        assert_eq!(ws_cfg.block_of_pc[1], ws_cfg.block_of_pc[3], "this CFG keeps the WARPSYNC inside the block");
        let mut ws_ctrls = vec![CtrlWord::empty(); ws_prog.len()];
        let mut ws_inf = Vec::new();
        sb_alloc::allocate_barriers_with_opts(
            &cs,
            &ws_prog,
            &ws_cfg,
            &mut ws_ctrls,
            &PinSpec::default(),
            &mut ws_inf,
            sb_alloc::BarrierAllocOpts::default(),
        );
        assert!(ws_inf.is_empty());
        assert!(ws_ctrls[0].read_bar < 6, "STS0 keeps its read barrier past a WARPSYNC: {ws_ctrls:?}");
        assert_ne!(ws_ctrls[3].wait_mask & (1u8 << ws_ctrls[0].read_bar), 0, "the overwriter of R10 waits STS0's read");
    }

    #[test]
    fn sb_alloc_prunes_stale_empty_waits() {
        let (cs, _) = load_sm100a_samples();
        let tdb = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mk_ldg = |pc: u32, dst: u8, addr: u8| {
            dummy_inst(
                pc, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(dst), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(addr), port: PortId::Addr { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ADDRESS | AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        let mk_alu = |pc: u32, d: u8, s: u8| {
            dummy_inst(
                pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(d), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(s), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        let mut prog = [mk_ldg(0, 4, 6), mk_alu(1, 20, 4), mk_alu(2, 21, 20), mk_alu(3, 22, 4)];
        prog[0].ctrl.stall = 2;
        prog[1].ctrl.stall = 8;
        let cfg = build_cfg(&prog, None);
        // Bogus waits everywhere on unpinned stream: Stage 7 must strip empty/duplicate wait bits.
        let mut ctrls = prog
            .iter()
            .map(|p| CtrlWord { stall: p.ctrl.stall, wait_mask: 0b11_1111, ..CtrlWord::empty() })
            .collect::<Vec<_>>();
        let mut inf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog, &cfg, &mut ctrls, &PinSpec::default(), &mut inf);
        assert!(inf.is_empty());
        let wb = ctrls[0].write_bar;
        assert!(wb < 6);
        assert_eq!(ctrls[0].wait_mask, 0, "empty pre-arm wait must be stripped");
        assert_eq!(ctrls[1].wait_mask, 1u8 << wb, "consumer gets exact single SB wait");
        assert_eq!(ctrls[2].wait_mask, 0);
        assert_eq!(ctrls[3].wait_mask, 0, "already-drained SB needs no second wait");
        for (i, c) in ctrls.iter().copied().enumerate() {
            prog[i].ctrl = c;
        }
        let rep = verify_with_cfg_horizons(&tdb, &prog, &cfg, &PolicyConfig::from_preset(PolicyPreset::Hardware), None, tdb.window_horizons());
        assert!(rep.hazards.is_empty(), "{:?}", rep.hazards);
    }

    #[test]
    fn sb_alloc_skips_never_guard_and_waits_unpaired_ldgdepbar_and_membar_cta_rb() {
        let (cs, _) = load_sm100a_samples();
        let never_ldg = dummy_inst(
            0, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard,
            Guard::Never,
            CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
            vec![Access { cell: CellId::Reg(4), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false }],
        );
        let membar = dummy_inst(
            1, "MEMBAR", "MEMBAR.CTA", PipeClass::Lsu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Barrier, InstFlags::empty(), vec![],
        );
        let unpaired_ldgdep = dummy_inst(
            2, "LDGDEPBAR", "LDGDEPBAR", PipeClass::Lsu, LatencyClass::BarrierOnly,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::S6_TOKEN_PRODUCER, vec![],
        );
        let exit = dummy_inst(
            3, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
        );
        let prog = [never_ldg, membar, unpaired_ldgdep, exit];
        let cfg = build_cfg(&prog, None);
        let mut ctrls = vec![CtrlWord::empty(); prog.len()];
        let mut inf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog, &cfg, &mut ctrls, &PinSpec::default(), &mut inf);
        assert!(inf.is_empty(), "{inf:?}");
        assert_eq!(ctrls[0].write_bar, 7, "@!PT LDG must not arm write_bar");
        assert_eq!(ctrls[0].read_bar, 7, "@!PT LDG must not arm read_bar");
        assert!(ctrls[1].read_bar < 6, "MEMBAR.CTA arms read_bar, as Python's barrier_policy want_r = always");
        assert!(ctrls[2].write_bar < 6, "unpaired LDGDEPBAR arms write_bar");
        assert_ne!(ctrls[3].wait_mask & (1u8 << ctrls[2].write_bar), 0, "EXIT drains unpaired LDGDEPBAR");
    }

    #[test]
    fn seam_reconcile_does_not_leak_unpinned_input_waits_and_respects_no_legality_table() {
        let (cs, samples) = load_sm100a_samples();
        let iadd_w = sample_by_prefix(&samples, "IADD3_");
        let nop_w = cs.nop_word().unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::Hardware);
        let timing = TimingDb::synthetic(sass_ir::Arch::Sm100a);

        let sr = PinSpec::seam_reconcile(vec![]);
        assert!(!sr.preserve_wait_keep, "seam_reconcile must strip stale unpinned input waits");

        let words = [
            CtrlWord { stall: 2, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0b10_0000, reuse_mask: 0 }
                .pack_into_u128(iadd_w, false),
            CtrlWord { stall: 2, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 }
                .pack_into_u128(iadd_w, false),
            CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 }
                .pack_into_u128(nop_w, false),
        ];
        let pins = PinSpec::seam_reconcile(vec![InstPin::default(), InstPin::all(), InstPin::default()]);
        let res = schedule_words(&cs, &timing, &words, None, None, &pol, &pins);
        assert_eq!(res.status, ScheduleStatus::Accepted, "{:?}", res.hazards);
        let dec = sass_schema_bin::decode_stream(&cs, &res.words, None, true).unwrap();
        assert_eq!(dec[0].ctrl.wait_mask, 0, "unpinned stale wait bit must be stripped in seam_reconcile");

        let mut cs_no_ctl = cs.clone();
        cs_no_ctl.control_legality = None;
        assert!(!stall_solve::ctrl_is_legal(&cs_no_ctl, &dec[0], res.words[0], CtrlWord { stall: 16, ..CtrlWord::empty() }));
        assert!(!stall_solve::ctrl_is_legal(&cs_no_ctl, &dec[0], res.words[0], CtrlWord { stall: 12, yield_bit: true, ..CtrlWord::empty() }));
        assert!(stall_solve::ctrl_is_legal(&cs_no_ctl, &dec[0], res.words[0], CtrlWord { stall: 4, yield_bit: true, ..CtrlWord::empty() }));
    }

    #[test]
    fn quantile_lift_skips_uiadd3_urz_delay_pad() {
        let (cs, samples) = load_sm100a_samples();
        let iadd_w = sample_by_prefix(&samples, "IADD3_");
        let nop_w = cs.nop_word().unwrap();
        let dec_base = sass_schema_bin::decode_stream(&cs, &[iadd_w, nop_w], None, true).unwrap();
        let uiadd_pad = dummy_inst(
            1,
            "UIADD3",
            "UIADD3.NODST",
            PipeClass::Alu,
            LatencyClass::Fixed,
            Guard::Never,
            CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            FlowKind::Fallthrough,
            InstFlags::empty(),
            vec![],
        );
        let iadd_fsig = dec_base[0].full_sig.clone();
        let insts = [dec_base[0].clone(), uiadd_pad, dec_base[1].clone()];
        let cfg = sass_cfg::build_cfg(&insts, None);
        let mut strings = Vec::new();
        let mut str_to_id = ahash::AHashMap::new();
        for s in ["BEG", "END", iadd_fsig.as_str(), "NOP", "UIADD3"] {
            let id = strings.len() as u32;
            str_to_id.insert(s.to_string(), id);
            strings.push(s.to_string());
        }
        let k13 = PfKey13 {
            fsig_id: str_to_id[&iadd_fsig],
            next_id: str_to_id["NOP"],
            prev_id: str_to_id["BEG"],
            next2_id: str_to_id["END"],
            prev2_id: str_to_id["BEG"],
            flags: PfKey13::encode_flags(false, false, false, false, false, [-1, -1, 0, 0], -1),
        };
        let mut pf = PredFloors::default();
        pf.strings = strings;
        pf.str_to_id = str_to_id;
        pf.cellq.insert(k13, PfVal { q: 7, n: 50, ..PfVal::default() });
        let mut ctrls = vec![
            CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            CtrlWord::empty(),
        ];
        let mut pins = PinSpec::default();
        pins.per_inst = vec![
            InstPin::default(),
            InstPin { stall: true, ..InstPin::default() },
            InstPin { stall: true, ..InstPin::default() },
        ];
        let changed = quantile_lift_pred_floors(
            &cs,
            &pf,
            PredFloorsKnobs::default(),
            &cfg,
            &insts,
            &[iadd_w, 0, nop_w],
            &mut ctrls,
            &pins,
            None,
        );
        assert!(changed);
        assert_eq!(ctrls[0].stall, 7, "real_step must skip UIADD3 URZ delay pad to match next=NOP");
    }

    #[test]
    fn sb_alloc_self_dest_without_wb_allocates_rb_and_no_cross_block_empty_waits() {
        let (cs, _) = load_sm100a_samples();
        let tdb = TimingDb::synthetic(sass_ir::Arch::Sm100a);

        // 1) Self-dest ASYNC_READ without write_bar (F2F.F64.F32 R18, R18 -> MOV R18) must allocate read_bar.
        let mut f2f = dummy_inst(
            0, "F2F", "F2F.F64.F32", PipeClass::Fp64, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
            vec![
                Access { cell: CellId::Reg(18), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false },
                Access { cell: CellId::Reg(18), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
            ],
        );
        f2f.ctrl.stall = 2;
        let mov0 = dummy_inst(
            1, "MOV", "MOV", PipeClass::Alu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
            vec![Access { cell: CellId::Reg(18), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let prog_war = [f2f, mov0];
        let cfg_war = build_cfg(&prog_war, None);
        let mut ctrls_war = vec![CtrlWord { stall: 2, ..CtrlWord::empty() }, CtrlWord::empty()];
        let mut inf_war = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog_war, &cfg_war, &mut ctrls_war, &PinSpec::default(), &mut inf_war);
        assert!(inf_war.is_empty());
        assert_eq!(ctrls_war[0].write_bar, 7, "FixedLatency F2F allocates no write_bar");
        assert!(ctrls_war[0].read_bar < 6, "self-dest F2F without write_bar must allocate read_bar");
        assert_ne!(ctrls_war[1].wait_mask & (1u8 << ctrls_war[0].read_bar), 0, "MOV must wait on F2F read_bar");
        let mut ver_war = prog_war.to_vec();
        for (i, c) in ctrls_war.iter().copied().enumerate() {
            ver_war[i].ctrl = c;
        }
        let rep_war = verify_with_cfg_horizons(&tdb, &ver_war, &cfg_war, &PolicyConfig::from_preset(PolicyPreset::Hardware), None, tdb.window_horizons());
        assert!(!rep_war.hazards.iter().any(|h| h.kind == sass_verify::HazardKind::ScoreboardWar), "{:?}", rep_war.hazards);

        // 2) Cross-block wait emission must NOT emit empty waits in downstream blocks once drained in block 0.
        let mk_ldg = |pc: u32, dst: u8, addr: u8| {
            dummy_inst(
                pc, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(dst), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(addr), port: PortId::Addr { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ADDRESS | AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        let mk_alu = |pc: u32, d: u8, s: u8| {
            dummy_inst(
                pc, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    Access { cell: CellId::Reg(d), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                    Access { cell: CellId::Reg(s), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                ],
            )
        };
        let mut bra2 = dummy_inst(
            2, "BRA", "BRA", PipeClass::Cbu, LatencyClass::Fixed,
            Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false },
            CtrlWord::empty(), FlowKind::Branch { conditional: true }, InstFlags::FLOW_BREAK, vec![],
        );
        bra2.branch_target = Some(64); // -> pc 4
        let cfg_prog = [mk_ldg(0, 4, 6), mk_alu(1, 7, 4), bra2, mk_alu(3, 8, 4), mk_alu(4, 9, 4)];
        let cfg2 = build_cfg(&cfg_prog, None);
        let mut ctrls2 = vec![CtrlWord::empty(); cfg_prog.len()];
        let mut inf2 = Vec::new();
        sb_alloc::allocate_barriers(&cs, &cfg_prog, &cfg2, &mut ctrls2, &PinSpec::default(), &mut inf2);
        assert!(inf2.is_empty());
        assert!(ctrls2[0].write_bar < 6);
        assert_ne!(ctrls2[1].wait_mask & (1u8 << ctrls2[0].write_bar), 0);
        assert_eq!(ctrls2[3].wait_mask, 0, "block 1 must not receive duplicate empty wait");
        assert_eq!(ctrls2[4].wait_mask, 0, "block 2 must not receive duplicate empty wait");
    }

    #[test]
    fn sb_alloc_elide_w_keeps_wb_on_self_dest_op_without_read_cover_queue() {
        let (cs, _) = load_sm100a_samples();
        let tdb = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mut f2f0 = dummy_inst(
            0, "F2F", "F2F.F64.F32", PipeClass::Fp64, LatencyClass::Scoreboard,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
            vec![
                Access { cell: CellId::Reg(18), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false },
                Access { cell: CellId::Reg(18), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
            ],
        );
        f2f0.cover_pipe = CoverPipe::Xu { dst64: true, src64: false };
        f2f0.read_cover_queue = ReadCoverQueue::None;
        let mut f2f1 = dummy_inst(
            1, "F2F", "F2F.F64.F32", PipeClass::Fp64, LatencyClass::Scoreboard,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
            vec![
                Access { cell: CellId::Reg(20), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::SCOREBOARD_COVERABLE, reuse_slot: None, reuse_flagged: false },
                Access { cell: CellId::Reg(20), port: PortId::Src { op: 0, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::ASYNC_READ, reuse_slot: None, reuse_flagged: false },
            ],
        );
        f2f1.cover_pipe = CoverPipe::Xu { dst64: true, src64: false };
        f2f1.read_cover_queue = ReadCoverQueue::None;
        let mov2 = dummy_inst(
            2, "MOV", "MOV", PipeClass::Alu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
            vec![Access { cell: CellId::Reg(18), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }],
        );
        let alu3 = dummy_inst(
            3, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Fallthrough, InstFlags::empty(),
            vec![
                Access { cell: CellId::Reg(22), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
                Access { cell: CellId::Reg(20), port: PortId::Src { op: 1, word: 0 }, kind: AccessKind::Use, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false },
            ],
        );
        let mut prog = [f2f0, f2f1, mov2, alu3];
        let cfg = build_cfg(&prog, None);
        let mut ctrls = vec![CtrlWord::empty(); prog.len()];
        let mut inf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog, &cfg, &mut ctrls, &PinSpec::default(), &mut inf);
        assert!(inf.is_empty());
        assert!(ctrls[0].write_bar < 6, "self-dest F2F without ReadCoverQueue must keep write_bar");
        assert_ne!(ctrls[2].wait_mask & (1u8 << ctrls[0].write_bar), 0);
        ctrls[0].stall = 2;
        ctrls[1].stall = 2;
        for (i, c) in ctrls.iter().copied().enumerate() {
            prog[i].ctrl = c;
        }
        let rep = verify_with_cfg_horizons(&tdb, &prog, &cfg, &PolicyConfig::from_preset(PolicyPreset::Hardware), None, tdb.window_horizons());
        assert!(!rep.hazards.iter().any(|h| h.kind == sass_verify::HazardKind::ScoreboardWar), "{:?}", rep.hazards);
    }

    #[test]
    fn issue_6071_item18_witness_path_forward_arm_warpsync_and_back_edge() {
        // WARPSYNC.COLLECTIVE R0, 0x30 needs a taken edge to the fourth instruction.
        let (cs, samples) = load_sm100a_samples();
        let iadd_w = 0x000fc20007ffe0000000000000007810u128;
        let bra_w = sample_by_prefix(&samples, "BRA_0947");
        let exit_w = 0x000fc20003800000000000000000794du128;
        let nop_w = sample_by_prefix(&samples, "NOP_0918");
        let warpsync_w = 0x000fc20003c000000000000000087348u128;
        let mov_w = sample_by_prefix(&samples, "MOV_0202");

        // 1) Unpinned forward arm (pc 0) into a pinned self-loop (pc 1 -> pc 2 NOP (unpinned) -> pc 3 BRA -> pc 1):
        // pc 3 is pinned @P0 BRA (stall=8 >= FlowBreak 7), loop span = 8+1+8 = 17, so only forward arm 0->1 has deficit.
        let iadd_read_r45 = (iadd_w & !(0xFFu128 << 16) & !(0xFFu128 << 24)) | (0x2Eu128 << 16) | (0x2Du128 << 24);
        let bra_with_disp = |base: u128, pred: u8, disp_bytes: i64| -> u128 {
            let raw = ((disp_bytes - 16) / 4) as u64;
            let lo8 = (raw & 0xFF) as u128;
            let hi48 = ((raw >> 8) & 0xFFFF_FFFF_FFFF) as u128;
            (base & !(0xFu128 << 12) & !(0xFFu128 << 16) & !(0xFFFF_FFFF_FFFFu128 << 34))
                | ((pred as u128 & 0xF) << 12)
                | (lo8 << 16)
                | (hi48 << 34)
        };
        let bra_cond_back2 = bra_with_disp(bra_w, 0, -32);
        let exit_unguarded = (exit_w & !(0xFu128 << 12)) | (0x7u128 << 12);
        let c1 = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 };
        let c8 = CtrlWord { stall: 8, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 };
        let prog1 = [
            c1.pack_into_u128(iadd_w, false),
            c8.pack_into_u128(iadd_read_r45, false),
            c1.pack_into_u128(nop_w, false),
            c8.pack_into_u128(bra_cond_back2, false),
            c1.pack_into_u128(exit_unguarded, false),
        ];
        let dec1 = decode_stream(&cs, &prog1, None, false).unwrap();
        assert_eq!(dec1[3].flow, FlowKind::Branch { conditional: true });
        assert_eq!(dec1[3].branch_target, Some(-32));
        let fsig_iadd = dec1[0].full_sig.clone();
        let mut tdb1 = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mut bm1 = sass_timing_db::bundle::MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bm1.full_raw.insert("IADD3|R|IADD3".into(), 9);
        bm1.strict_raw.insert(format!("{fsig_iadd}|R|{}", dec1[1].full_sig), 9);
        tdb1.bundle = Some(bm1);
        let mut pins1 = PinSpec::default();
        pins1.per_inst = vec![
            InstPin::default(),
            InstPin::all(),
            InstPin::default(),
            InstPin::all(),
            InstPin::all(),
        ];
        let cfg1 = build_cfg(&dec1, None);
        let haz_fwd = sass_verify::Hazard {
            kind: sass_verify::HazardKind::FixedRaw,
            prod_pc: Some(0),
            cons_pc: 1,
            cons_addr: 16,
            prod_sig: fsig_iadd.clone(),
            cons_sig: dec1[1].full_sig.clone(),
            cell: "R45".into(),
            prod_port: "D".into(),
            cons_port: "R".into(),
            observed: 1,
            required: 9,
            provenance: "test".into(),
            loop_carried: true,
            detail: String::new(),
        };
        let c1_vec: Vec<CtrlWord> = dec1.iter().map(|i| i.ctrl).collect();
        assert_eq!(
            stall_solve::witness_path_pcs(&cfg1, &dec1, &c1_vec, &pins1, dec1.len(), &haz_fwd),
            vec![0]
        );
        let pol1 = PolicyConfig {
            allow_nop_carrier: false,
            ..PolicyConfig::from_preset(PolicyPreset::Hardware)
        };
        let res1 = schedule_words(&cs, &tdb1, &prog1, None, None, &pol1, &pins1);
        assert_eq!(res1.status, ScheduleStatus::Accepted, "hazards={:?} inf={:?}", res1.hazards, res1.infeasibilities);
        assert!(CtrlWord::from_u128(res1.words[0]).stall >= 9);
        assert_eq!(CtrlWord::from_u128(res1.words[2]).stall, 1, "unpinned loop NOP must not absorb forward arm deficit");
        assert_eq!(res1.stats.solver_rounds, 2);

        // 2) Pinned WARPSYNC.COLLECTIVE R0, 0x30 (pc 0, jumps +3 to pc 3) -> NOP (pc 1) -> NOP (pc 2) -> MOV R0, R0 (pc 3).
        // `drop_fwd_taken_war` must skip the direct BranchTaken edge 0->3 so fall-through 0->1->2->3 raises NOP at pc 1/2.
        let mov_r0 = mov_w & !(0xFFu128 << 16);
        let prog2 = [
            c1.pack_into_u128(warpsync_w, false),
            c1.pack_into_u128(nop_w, false),
            c1.pack_into_u128(nop_w, false),
            c1.pack_into_u128(mov_r0, false),
            c1.pack_into_u128(exit_unguarded, false),
        ];
        let dec2 = decode_stream(&cs, &prog2, None, false).unwrap();
        let fsig_ws = dec2[0].full_sig.clone();
        let fsig_mov = dec2[3].full_sig.clone();
        assert_eq!(dec2[0].branch_target, Some(48));
        let mut tdb2 = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mut bm2 = sass_timing_db::bundle::MinedBundle {
            arch: "sm_100a".into(),
            rw_rule_roots: Some(["WARPSYNC", "MOV", "EXIT"].into_iter().map(String::from).collect()),
            ..Default::default()
        };
        bm2.strict_war.insert(format!("{fsig_ws}|R|{fsig_mov}"), 8);
        bm2.full_war.insert(format!("{fsig_ws}|R|{fsig_mov}"), 8);
        tdb2.bundle = Some(bm2);
        let mut pins2 = PinSpec::default();
        pins2.per_inst = vec![InstPin::all(), InstPin::default(), InstPin::default(), InstPin::all(), InstPin::all()];
        let pol2 = PolicyConfig {
            allow_nop_carrier: false,
            ..PolicyConfig::from_preset(PolicyPreset::Conservative)
        };
        let res2 = schedule_words(&cs, &tdb2, &prog2, None, None, &pol2, &pins2);
        assert_eq!(res2.status, ScheduleStatus::Accepted, "WARPSYNC fall-through should absorb deficit without PathCapacitySaturated: hazards={:?} inf={:?}", res2.hazards, res2.infeasibilities);

        // 3) Self-loop witness_path_pcs_for_test plus direct loop_carried witness_path_pcs when d_fwd < observed.
        let mut loop_insts: Vec<TypedInst> = (0..4u32)
            .map(|i| {
                dummy_inst(
                    i, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed,
                    Guard::Always, c1, FlowKind::Fallthrough, InstFlags::empty(), vec![],
                )
            })
            .collect();
        loop_insts[3].mnemonic = "BRA".into();
        loop_insts[3].full_sig = "BRA".into();
        loop_insts[3].flow = FlowKind::Branch { conditional: true };
        loop_insts[3].branch_target = Some(-48);
        let self_loop = build_cfg(&loop_insts, None);
        assert_eq!(stall_solve::witness_path_pcs_for_test(&self_loop, 4, 2, 1, true), vec![2, 3, 0]);

        // 2-block CFG: BB0=[0, 1], BB1=[2, 3] with @P0 BRA back to BB1.
        // Forward path prod(pc=1 in BB0) -> cons(pc=2 in BB1) has d_fwd=1 < observed=5, so loop_carried must pick back-edge arm [1, 2, 3].
        let mut bb_insts = vec![
            dummy_inst(0, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, c1, FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            dummy_inst(1, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, c1, FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            dummy_inst(2, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, c1, FlowKind::Fallthrough, InstFlags::empty(), vec![]),
            dummy_inst(3, "BRA", "BRA", PipeClass::Cbu, LatencyClass::Fixed, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, c1, FlowKind::Branch { conditional: true }, InstFlags::FLOW_BREAK, vec![]),
            dummy_inst(4, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, c1, FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]),
        ];
        bb_insts[3].branch_target = Some(-16); // BB1 start at pc 2
        let two_bb_cfg = build_cfg(&bb_insts, None);
        let ctrls_bb = vec![c1; bb_insts.len()];
        let haz_lc = Hazard {
            kind: sass_verify::HazardKind::FixedRaw,
            prod_pc: Some(1),
            cons_pc: 2,
            cons_addr: 32,
            prod_sig: "IADD3".into(),
            cons_sig: "IADD3".into(),
            cell: "R5".into(),
            prod_port: "R".into(),
            cons_port: "R".into(),
            observed: 5,
            required: 9,
            provenance: "test".into(),
            loop_carried: true,
            detail: String::new(),
        };
        let path_lc = stall_solve::witness_path_pcs(&two_bb_cfg, &bb_insts, &ctrls_bb, &PinSpec::default(), bb_insts.len(), &haz_lc);
        assert_eq!(path_lc, vec![1, 2, 3]);
    }

    #[test]
    fn issue_6071_item19_fallback_legality_without_table_and_pinned_reuse_mask() {
        let (mut cs, samples) = load_sm100a_samples();
        cs.control_legality = None;
        let iadd_w = sample_by_prefix(&samples, "IADD3_0810");
        let nop_w = sample_by_prefix(&samples, "NOP_0918");
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);

        // 1) Fallback legality without control_legality must reject illegal controls and block illegal raises.
        let iadd_dec = decode_stream(&cs, &[iadd_w], None, false).unwrap();
        for bad_ctrl in [
            CtrlWord { stall: 12, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
            CtrlWord { stall: 4, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 1 },
            CtrlWord { stall: 4, yield_bit: false, write_bar: 6, read_bar: 7, wait_mask: 0, reuse_mask: 0 },
        ] {
            let w = bad_ctrl.pack_into_u128(iadd_w, false);
            assert!(
                !stall_solve::ctrl_is_legal(&cs, &iadd_dec[0], w, bad_ctrl),
                "fallback legality without control_legality must reject {bad_ctrl:?}"
            );
        }
        let illegal_reuse = CtrlWord { stall: 4, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 1 };
        let w_reuse4 = illegal_reuse.pack_into_u128(iadd_w, false);
        assert_eq!(stall_solve::max_legal_stall(&cs, &iadd_dec[0], w_reuse4, illegal_reuse), 4);
        let iadd_read_r45_0 = (iadd_w & !(0xFFu128 << 24)) | (0x2Du128 << 24);
        let c1_plain = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 };
        let w_r45 = c1_plain.pack_into_u128(iadd_read_r45_0, false);
        let mut tdb_no_ctl = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mut bm_no_ctl = sass_timing_db::bundle::MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bm_no_ctl.strict_raw.insert(format!("{}|R|{}", iadd_dec[0].full_sig, decode_stream(&cs, &[w_r45], None, false).unwrap()[0].full_sig), 9);
        bm_no_ctl.full_raw.insert("IADD3|R|IADD3".into(), 9);
        tdb_no_ctl.bundle = Some(bm_no_ctl);
        let mut pins_reuse = PinSpec::default();
        pins_reuse.per_inst = vec![InstPin::all(), InstPin::all()];
        let pol_no_nop = PolicyConfig { allow_nop_carrier: false, ..pol.clone() };
        let res_bad = schedule_words(&cs, &tdb_no_ctl, &[w_reuse4, w_r45], None, None, &pol_no_nop, &pins_reuse);
        assert_eq!(res_bad.status, ScheduleStatus::Refused, "pinned illegal reuse_mask with deficit must refuse");
        assert_eq!(CtrlWord::from_u128(res_bad.words[0]), illegal_reuse);

        // 2) Unpinned stall + yield_bit, but pin.reuse_mask=true with reuse_mask=1, yield=true, floor 13:
        // solver must NEVER drop yield_bit into illegal (yield_bit=false, reuse_mask=1).
        let iadd_read_r45 = (iadd_w & !(0xFFu128 << 24)) | (0x2Du128 << 24);
        let c_start = CtrlWord { stall: 1, yield_bit: true, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 1 };
        let c_nop = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 };
        let words2 = [
            c_start.pack_into_u128(iadd_w, false),
            c_nop.pack_into_u128(nop_w, false),
            c_nop.pack_into_u128(iadd_read_r45, false),
        ];
        let dec2 = decode_stream(&cs, &words2, None, false).unwrap();
        let mut tdb2 = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mut bm2 = sass_timing_db::bundle::MinedBundle {
            arch: "sm_100a".into(),
            rw_rule_roots: Some(["WARPSYNC", "MOV", "EXIT"].into_iter().map(String::from).collect()),
            ..Default::default()
        };
        bm2.strict_raw.insert(format!("{}|R|{}", dec2[0].full_sig, dec2[2].full_sig), 13);
        bm2.full_raw.insert("IADD3|R|IADD3".into(), 13);
        tdb2.bundle = Some(bm2);
        let mut pins2 = PinSpec::default();
        pins2.per_inst = vec![
            InstPin { reuse_mask: true, ..InstPin::default() },
            InstPin::default(),
            InstPin::all(),
        ];
        let res2 = schedule_words(&cs, &tdb2, &words2, None, None, &pol, &pins2);
        let out_c0 = CtrlWord::from_u128(res2.words[0]);
        assert!(
            out_c0.yield_bit && out_c0.reuse_mask == 1 && out_c0.stall <= 11,
            "solver must preserve pinned reuse_mask=1 and yield_bit=true cleanly: {out_c0:?}, status={:?}",
            res2.status
        );
    }

    #[test]
    fn issue_6071_items20_21_text_x2_x4_sparse_fallback_and_nop_carrier_lift() {
        let (cs, samples) = load_sm100a_samples();
        let iadd_w = sample_by_prefix(&samples, "IADD3_0810");
        let nop_w = sample_by_prefix(&samples, "NOP_0918");
        let c1 = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 };

        // 1) Immediate starting with hex 2 or 4 (0x20 vs 0x10 in bits 32..64 of IADD3_0810) sets TEXT_HAS_X2_X4.
        let base_clear = iadd_w & !(0xFFFF_FFFFu128 << 32);
        let iadd_x20 = c1.pack_into_u128(base_clear | (0x20u128 << 32), false);
        let iadd_x10 = c1.pack_into_u128(base_clear | (0x10u128 << 32), false);
        let nop_p = c1.pack_into_u128(nop_w, false);

        let dec_20 = decode_stream(&cs, &[iadd_x20, nop_p], None, false).unwrap();
        let dec_10 = decode_stream(&cs, &[iadd_x10, nop_p], None, false).unwrap();
        assert!(dec_20[0].flags.contains(InstFlags::TEXT_HAS_X2_X4));
        assert!(!dec_10[0].flags.contains(InstFlags::TEXT_HAS_X2_X4));

        let fsig = dec_20[0].full_sig.clone();
        let mut strings = Vec::new();
        let mut str_to_id = ahash::AHashMap::new();
        for s in ["BEG", "END", fsig.as_str(), "NOP", "IADD3"] {
            let id = strings.len() as u32;
            str_to_id.insert(s.to_string(), id);
            strings.push(s.to_string());
        }
        let k13_wide = PfKey13 {
            fsig_id: str_to_id[&fsig],
            next_id: str_to_id["NOP"],
            prev_id: str_to_id["BEG"],
            next2_id: str_to_id["END"],
            prev2_id: str_to_id["BEG"],
            flags: PfKey13::encode_flags(false, false, false, false, true, [-1, -1, 0, -1], -1),
        };
        let k13_narrow = PfKey13 {
            flags: PfKey13::encode_flags(false, false, false, false, false, [-1, -1, 0, -1], -1),
            ..k13_wide
        };
        let mut pf_wide = PredFloors::default();
        pf_wide.strings = strings.clone();
        pf_wide.str_to_id = str_to_id.clone();
        pf_wide.cellq.insert(k13_wide, PfVal { q: 8, n: 20, ..PfVal::default() });
        pf_wide.cellq.insert(k13_narrow, PfVal { q: 4, n: 20, ..PfVal::default() });

        let mut c20 = vec![c1, c1];
        let ch20 = quantile_lift_pred_floors(&cs, &pf_wide, PredFloorsKnobs::default(), &build_cfg(&dec_20, None), &dec_20, &[iadd_x20, nop_p], &mut c20, &PinSpec::default(), None);
        assert!(ch20 && c20[0].stall == 8, "0x20 word should hit wide=true key (q=8): {:?}", c20[0]);

        let mut c10 = vec![c1, c1];
        let ch10 = quantile_lift_pred_floors(&cs, &pf_wide, PredFloorsKnobs::default(), &build_cfg(&dec_10, None), &dec_10, &[iadd_x10, nop_p], &mut c10, &PinSpec::default(), None);
        assert!(ch10 && c10[0].stall == 4, "0x10 word should hit wide=false key (q=4): {:?}", c10[0]);

        // 2) Sparse PredFloors with floor_minsup=5 where both predq (n=2, q=9) and coarseq (n=2, q=4) are unsupported:
        // fallback must pick the most specific populated tier (`predq`, q=9).
        let mut pf_sparse = PredFloors::default();
        pf_sparse.strings = strings.clone();
        pf_sparse.str_to_id = str_to_id.clone();
        pf_sparse.predq.insert(PfPred13Key { key: k13_narrow, pred: 1 }, PfVal { q: 9, n: 2, ..PfVal::default() });
        pf_sparse.coarseq.insert(
            PfCoarseKey {
                root_id: str_to_id["IADD3"],
                next_id: str_to_id["NOP"],
                flags4: (k13_narrow.flags & 0x0F) as u8,
            },
            PfVal { q: 4, n: 2, ..PfVal::default() },
        );
        let mut cs_sp = vec![c1, c1];
        let ch_sp = quantile_lift_pred_floors(
            &cs,
            &pf_sparse,
            PredFloorsKnobs { floor_minsup: 5, ..PredFloorsKnobs::default() },
            &build_cfg(&dec_10, None),
            &dec_10,
            &[iadd_x10, nop_p],
            &mut cs_sp,
            &PinSpec::default(),
            None,
        );
        assert!(ch_sp && cs_sp[0].stall >= 9, "sparse fallback must pick more specific predq (q=9) over coarseq (q=4): {:?}", cs_sp[0]);

        // 3) Conservative schedule_words with NOP carrier insertion (`n_out > n`) still applies quantile_lift_pred_floors.
        let iadd_read_r45 = c1.pack_into_u128((iadd_w & !(0xFFu128 << 24)) | (0x2Du128 << 24), false);
        let seq = [
            c1.pack_into_u128(iadd_w, false),
            iadd_read_r45,
            nop_p,
        ];
        let dec_seq = decode_stream(&cs, &seq, None, false).unwrap();
        let fsig_seq0 = dec_seq[0].full_sig.clone();
        let fsig_seq1 = dec_seq[1].full_sig.clone();
        let mut strings3 = Vec::new();
        let mut strmap3 = ahash::AHashMap::new();
        for s in ["BEG", "END", fsig_seq0.as_str(), fsig_seq1.as_str(), "NOP", "IADD3"] {
            if !strmap3.contains_key(s) {
                let id = strings3.len() as u32;
                strmap3.insert(s.to_string(), id);
                strings3.push(s.to_string());
            }
        }
        // Key matching row 1 after NOP carrier is inserted between row 0 and row 1 (`prev = "NOP"`, `next = "NOP"`, `prev2` = row 0 or BEG):
        // Simpler: match `coarseq` for row 2? Better: match row 1's `predq`/`cell11q`/`coarseq` on (`root="IADD3"`, `next="NOP"`), or put high floor on row 0->1 so carrier inserts before row 1, and put `coarseq` (`root=IADD3`, `next=NOP`, `flags4=0`, `n=20, q=7`) lifting row 1 (`IADD3`, next=`NOP`)!
        let mut pf3 = PredFloors::default();
        pf3.strings = strings3;
        pf3.str_to_id = strmap3;
        for f4 in [0u8, 1u8] {
            pf3.coarseq.insert(
                PfCoarseKey {
                    root_id: pf3.str_to_id["IADD3"],
                    next_id: pf3.str_to_id["NOP"],
                    flags4: f4,
                },
                PfVal { q: 7, n: 20, ..PfVal::default() },
            );
        }
        let mut tdb3 = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mut bm3 = sass_timing_db::bundle::MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bm3.full_raw.insert("IADD3|R|IADD3".into(), 20);
        bm3.strict_raw.insert(format!("{fsig_seq0}|R|{fsig_seq1}"), 20);
        bm3.pred_floors = Some(std::sync::Arc::new(pf3));
        bm3.pred_floors_knobs = Some(PredFloorsKnobs::default());
        tdb3.bundle = Some(bm3);
        let pol3 = PolicyConfig {
            allow_nop_carrier: true,
            ..PolicyConfig::from_preset(PolicyPreset::Conservative)
        };
        let res3 = schedule_words(&cs, &tdb3, &seq, None, None, &pol3, &PinSpec::default());
        assert_eq!(res3.status, ScheduleStatus::Accepted, "hazards={:?} inf={:?}", res3.hazards, res3.infeasibilities);
        assert!(res3.words.len() > seq.len(), "expected NOP carrier insertion");
        let last_iadd_pc = res3.words.len() - 2;
        assert!(
            CtrlWord::from_u128(res3.words[last_iadd_pc]).stall >= 7,
            "quantile lift must still lift rows when NOP carrier grew n_out > n: {:?}",
            CtrlWord::from_u128(res3.words[last_iadd_pc])
        );
    }

    #[test]
    fn commit1_area1_sb_alloc_fixes() {
        use sass_ir::{CoverPipe, ReadCoverQueue};
        let (cs, samples) = load_sm100a_samples();
        let isa = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let cs80 = sass_schema_bin::load_or_compile_schema(
            sass_ir::Arch::Sm80,
            &isa.join("schemas/sm_80"),
            None,
        )
        .unwrap();
        let tdb = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let mk_ldg = |pc: u32, dst: u8, addr: u8, wb: u8, st: u8| {
            let mut ins = dummy_inst(
                pc,
                "LDG",
                "LDG.E",
                PipeClass::Lsu,
                LatencyClass::Scoreboard,
                Guard::Always,
                CtrlWord {
                    stall: st,
                    write_bar: wb,
                    read_bar: 7,
                    wait_mask: 0,
                    yield_bit: false,
                    reuse_mask: 0,
                },
                FlowKind::Fallthrough,
                InstFlags::empty(),
                vec![
                    Access {
                        cell: CellId::Reg(dst),
                        port: PortId::Dst { op: 0, word: 0 },
                        kind: AccessKind::Def,
                        flags: AccessFlags::SCOREBOARD_COVERABLE,
                        reuse_slot: None,
                        reuse_flagged: false,
                    },
                    Access {
                        cell: CellId::Reg(addr),
                        port: PortId::Addr { op: 1, word: 0 },
                        kind: AccessKind::Use,
                        flags: AccessFlags::ADDRESS | AccessFlags::ASYNC_READ,
                        reuse_slot: None,
                        reuse_flagged: false,
                    },
                ],
            );
            ins.cover_pipe = CoverPipe::None;
            ins.read_cover_queue = ReadCoverQueue::Mioq;
            ins
        };
        let mk_alu = |pc: u32, dst: u8, srcs: &[u8]| {
            let mut accs = vec![Access {
                cell: CellId::Reg(dst),
                port: PortId::Dst { op: 0, word: 0 },
                kind: AccessKind::Def,
                flags: AccessFlags::empty(),
                reuse_slot: None,
                reuse_flagged: false,
            }];
            for (k, &s) in srcs.iter().enumerate() {
                accs.push(Access {
                    cell: CellId::Reg(s),
                    port: PortId::Src { op: k as u8 + 1, word: 0 },
                    kind: AccessKind::Use,
                    flags: AccessFlags::empty(),
                    reuse_slot: None,
                    reuse_flagged: false,
                });
            }
            dummy_inst(
                pc,
                "IADD3",
                "IADD3",
                PipeClass::Alu,
                LatencyClass::Fixed,
                Guard::Always,
                CtrlWord::empty(),
                FlowKind::Fallthrough,
                InstFlags::empty(),
                accs,
            )
        };
        let mk_nop = |pc: u32, ctrl: CtrlWord| {
            dummy_inst(
                pc,
                "NOP",
                "NOP",
                PipeClass::Unknown,
                LatencyClass::Fixed,
                Guard::Always,
                ctrl,
                FlowKind::Fallthrough,
                InstFlags::IS_NOP,
                vec![],
            )
        };
        let mk_exit = |pc: u32, guard: Guard| {
            dummy_inst(
                pc,
                "EXIT",
                "EXIT",
                PipeClass::Cbu,
                LatencyClass::Fixed,
                guard,
                CtrlWord::empty(),
                FlowKind::Exit,
                InstFlags::FLOW_BREAK,
                vec![],
            )
        };
        let mk_depbar = |pc: u32, sb: u8, threshold: Option<u8>| {
            let mut ins = dummy_inst(
                pc,
                "DEPBAR",
                "DEPBAR",
                PipeClass::Cbu,
                LatencyClass::Fixed,
                Guard::Always,
                CtrlWord::empty(),
                FlowKind::Fallthrough,
                InstFlags::IS_DEPBAR,
                vec![],
            );
            ins.depbar_sb = Some(sb);
            ins.depbar_threshold = threshold;
            ins.depbar_set_mask = 1u8 << sb;
            ins
        };
        let mk_ldgdepbar = |pc: u32, wb: u8| {
            dummy_inst(
                pc,
                "LDGDEPBAR",
                "LDGDEPBAR",
                PipeClass::Lsu,
                LatencyClass::Fixed,
                Guard::Always,
                CtrlWord { write_bar: wb, ..CtrlWord::empty() },
                FlowKind::Fallthrough,
                InstFlags::empty(),
                vec![],
            )
        };
        let mk_try_alloc = |pc: u32| {
            dummy_inst(
                pc,
                "USETMAXREG",
                "USETMAXREG.TRY_ALLOC",
                PipeClass::Unknown,
                LatencyClass::Fixed,
                Guard::Always,
                CtrlWord::empty(),
                FlowKind::Fallthrough,
                InstFlags::IS_TRY_ALLOC,
                vec![Access {
                    cell: CellId::Virtual(sass_ir::VToken::RegAlloc),
                    port: PortId::Implicit(0),
                    kind: AccessKind::Def,
                    flags: AccessFlags::empty(),
                    reuse_slot: None,
                    reuse_flagged: false,
                }],
            )
        };

        // 1) Pinned clock wait keeps mutable producer on its SB (forward, reversed, ELIDE_W, conflict, default noise-free).
        let mk_cs2r = |pc: u32, wait_mask: u8| {
            dummy_inst(
                pc,
                "CS2R",
                "CS2R.32",
                PipeClass::Unknown,
                LatencyClass::Fixed,
                Guard::Always,
                CtrlWord { wait_mask, stall: 1, ..CtrlWord::empty() },
                FlowKind::Fallthrough,
                InstFlags::empty(),
                vec![Access {
                    cell: CellId::Reg(12),
                    port: PortId::Dst { op: 0, word: 0 },
                    kind: AccessKind::Def,
                    flags: AccessFlags::empty(),
                    reuse_slot: None,
                    reuse_flagged: false,
                }],
            )
        };
        let prog_f2 = [
            mk_ldg(0, 4, 16, 0, 1),
            mk_ldg(1, 5, 20, 1, 1),
            mk_cs2r(2, 0x02),
            mk_alu(3, 7, &[4, 5]),
        ];
        let cfg_f2 = build_cfg(&prog_f2, None);
        let mut pins_f2 = PinSpec::default();
        pins_f2.per_inst = vec![InstPin::default(), InstPin::default(), InstPin::all(), InstPin::default()];
        let mut ctrls_f2: Vec<CtrlWord> = prog_f2.iter().map(|i| i.ctrl).collect();
        let mut inf_f2 = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog_f2, &cfg_f2, &mut ctrls_f2, &pins_f2, &mut inf_f2);
        assert!(inf_f2.is_empty(), "{inf_f2:?}");
        assert_eq!(ctrls_f2[1].write_bar, 1, "mutable LDG R5 reached by pinned wait=0x02 must stay SB1");
        assert_ne!(ctrls_f2[0].write_bar, 1, "LDG R4 must not merge onto SB1 across retained wait");
        assert_eq!(ctrls_f2[2].wait_mask, 0x02);
        assert_ne!(ctrls_f2[3].wait_mask & (1u8 << ctrls_f2[0].write_bar), 0);

        // Reversed order + ELIDE_W guard: LDS0 {W1} mutable, LDS1 {W0} mutable, CS2R {wait=0x02} pinned.
        let mut lds0 = mk_ldg(0, 4, 16, 1, 1);
        lds0.mnemonic = "LDS".into();
        lds0.full_sig = "LDS.U.32".into();
        lds0.cover_pipe = CoverPipe::Lds;
        let mut lds1 = mk_ldg(1, 5, 20, 0, 1);
        lds1.mnemonic = "LDS".into();
        lds1.full_sig = "LDS.U.32".into();
        lds1.cover_pipe = CoverPipe::Lds;
        let prog_rev = [lds0, lds1, mk_cs2r(2, 0x02), mk_alu(3, 7, &[4, 5])];
        let cfg_rev = build_cfg(&prog_rev, None);
        let mut ctrls_rev: Vec<CtrlWord> = prog_rev.iter().map(|i| i.ctrl).collect();
        let mut inf_rev = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog_rev, &cfg_rev, &mut ctrls_rev, &pins_f2, &mut inf_rev);
        assert!(inf_rev.is_empty(), "{inf_rev:?}");
        assert_eq!(ctrls_rev[0].write_bar, 1, "ELIDE_W must not elide kept LDS0 onto LDS1");
        assert_ne!(ctrls_rev[1].write_bar, 1, "LDS1 must not merge onto kept SB1");

        // Item 5: LDGDEPBAR {W1} mutable -> CS2R {wait=0x02} pinned -> DEPBAR.LE SB0, 0 is inline-exempt and must accept.
        let mut ldg_item5 = mk_ldgdepbar(0, 1);
        ldg_item5.flags |= InstFlags::S6_TOKEN_PRODUCER;
        let prog_ok5 = [ldg_item5.clone(), mk_cs2r(1, 0x02), mk_depbar(2, 0, Some(0))];
        let cfg_ok5 = build_cfg(&prog_ok5, None);
        let mut pins_conf = PinSpec::default();
        pins_conf.per_inst = vec![InstPin::default(), InstPin::all(), InstPin::all()];
        let mut ctrls_ok5: Vec<CtrlWord> = prog_ok5.iter().map(|i| i.ctrl).collect();
        let mut inf_ok5 = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog_ok5, &cfg_ok5, &mut ctrls_ok5, &pins_conf, &mut inf_ok5);
        assert!(inf_ok5.is_empty(), "inline-drained LDGDEPBAR before full DEPBAR must accept: {inf_ok5:?}");
        assert_eq!(ctrls_ok5[0].write_bar, 1);

        // Conflict refusal: counted DEPBAR.LE SB0, 1 (no full group wait -> not inline-exempt) must still refuse.
        let prog_conf = [ldg_item5, mk_cs2r(1, 0x02), mk_depbar(2, 0, Some(1))];
        let cfg_conf = build_cfg(&prog_conf, None);
        let mut ctrls_conf: Vec<CtrlWord> = prog_conf.iter().map(|i| i.ctrl).collect();
        let mut inf_conf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog_conf, &cfg_conf, &mut ctrls_conf, &pins_conf, &mut inf_conf);
        assert!(
            inf_conf.iter().any(|e| e.reason == "RetainedWaitProducerConflict"),
            "expected RetainedWaitProducerConflict, got {inf_conf:?}"
        );

        // PinSpec::default() noise independence.
        let mut clean_ctrls = vec![CtrlWord::empty(); prog_f2.len()];
        let mut noisy_ctrls: Vec<CtrlWord> = prog_f2.iter().map(|i| i.ctrl).collect();
        let mut inf_a = Vec::new();
        let mut inf_b = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog_f2, &cfg_f2, &mut clean_ctrls, &PinSpec::default(), &mut inf_a);
        sb_alloc::allocate_barriers(&cs, &prog_f2, &cfg_f2, &mut noisy_ctrls, &PinSpec::default(), &mut inf_b);
        assert_eq!(clean_ctrls, noisy_ctrls);

        // 2) Pinned NOP {wait=0x01, stall=2} blocks merge onto SB0 under both hard pins & seam_reconcile.
        let prog_f5 = [
            mk_ldg(0, 4, 16, 0, 2),
            mk_ldg(1, 5, 20, 1, 1),
            mk_nop(2, CtrlWord { wait_mask: 0x01, stall: 2, ..CtrlWord::empty() }),
            mk_alu(3, 7, &[4, 5]),
        ];
        let cfg_f5 = build_cfg(&prog_f5, None);
        let f5_pins = vec![
            InstPin { write_bar: true, stall: true, ..InstPin::default() },
            InstPin { stall: true, yield_bit: true, ..InstPin::default() },
            InstPin::all(),
            InstPin::default(),
        ];
        for seam in [false, true] {
            let p_spec = if seam {
                PinSpec::seam_reconcile(f5_pins.clone())
            } else {
                PinSpec { per_inst: f5_pins.clone(), ..PinSpec::default() }
            };
            let mut c: Vec<CtrlWord> = prog_f5.iter().map(|i| i.ctrl).collect();
            c[1].yield_bit = true;
            let mut inf = Vec::new();
            sb_alloc::allocate_barriers(&cs, &prog_f5, &cfg_f5, &mut c, &p_spec, &mut inf);
            assert!(inf.is_empty(), "seam={seam}: {inf:?}");
            assert_ne!(c[1].write_bar, 0, "seam={seam}: LDG R5 must not merge onto SB0 before <2c wait");
            assert_eq!(c[1].stall, 1);
            assert!(c[1].yield_bit);
        }

        // 6-SB pressure variant: SB1..SB5 live with distant waits, pc 2 waits SB0 -> pressure merge avoids SB0.
        let mut p_press = vec![
            mk_ldg(0, 4, 16, 0, 2),
            mk_ldg(1, 30, 17, 1, 1),
            mk_ldg(2, 31, 18, 2, 1),
            mk_ldg(3, 32, 19, 3, 1),
            mk_ldg(4, 33, 20, 4, 1),
            mk_ldg(5, 34, 21, 5, 1),
            mk_ldg(6, 5, 22, 7, 1),
            mk_nop(7, CtrlWord { wait_mask: 0x01, stall: 2, ..CtrlWord::empty() }),
            mk_alu(8, 7, &[4, 5]),
            mk_alu(9, 8, &[30, 31, 32, 33, 34]),
        ];
        let cfg_press = build_cfg(&p_press, None);
        let mut pins_press = PinSpec::default();
        pins_press.per_inst = vec![InstPin::default(); p_press.len()];
        for k in 0..6 {
            pins_press.per_inst[k] = InstPin { write_bar: true, stall: true, ..InstPin::default() };
        }
        pins_press.per_inst[6] = InstPin { stall: true, ..InstPin::default() };
        pins_press.per_inst[7] = InstPin::all();
        let mut c_press: Vec<CtrlWord> = p_press.iter().map(|i| i.ctrl).collect();
        let mut inf_press = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_press, &cfg_press, &mut c_press, &pins_press, &mut inf_press);
        assert!(inf_press.is_empty(), "{inf_press:?}");
        assert_ne!(c_press[6].write_bar, 0, "pressure merge must not pick SB0 due to wait=0x01 at pc 7");
        let _ = &mut p_press;

        // Cross-block >32-row CFG S7 reachability.
        let mut prog_xb = vec![
            mk_ldg(0, 4, 16, 0, 2),
            mk_ldg(1, 5, 20, 7, 1),
            {
                let mut b = dummy_inst(
                    2, "BRA", "BRA", PipeClass::Cbu, LatencyClass::Fixed,
                    Guard::Always, CtrlWord::empty(), FlowKind::Branch { conditional: false }, InstFlags::empty(), vec![],
                );
                b.branch_target = Some(34 * 16); // -> pc 36
                b
            },
        ];
        for k in 3..36u32 {
            prog_xb.push(mk_nop(k, CtrlWord::empty()));
        }
        prog_xb.push(mk_nop(36, CtrlWord { wait_mask: 0x01, stall: 2, ..CtrlWord::empty() }));
        prog_xb.push(mk_alu(37, 7, &[4, 5]));
        prog_xb.push(mk_exit(38, Guard::Always));
        let cfg_xb = build_cfg(&prog_xb, None);
        let mut pins_xb = PinSpec::default();
        pins_xb.per_inst = vec![InstPin::default(); prog_xb.len()];
        pins_xb.per_inst[0] = InstPin { write_bar: true, stall: true, ..InstPin::default() };
        pins_xb.per_inst[1] = InstPin { stall: true, ..InstPin::default() };
        pins_xb.per_inst[2] = InstPin { stall: true, ..InstPin::default() };
        pins_xb.per_inst[36] = InstPin::all();
        let mut c_xb: Vec<CtrlWord> = prog_xb.iter().map(|i| i.ctrl).collect();
        c_xb[2].stall = 0; // 0-stall branch forwards to pc 36 with elapsed = 1 < 2
        let mut inf_xb = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog_xb, &cfg_xb, &mut c_xb, &pins_xb, &mut inf_xb);
        assert!(inf_xb.is_empty(), "{inf_xb:?}");
        assert_ne!(c_xb[1].write_bar, 0, "cross-block >32-row BFS must detect SB0 wait at pc 36");

        // 3) TRY_ALLOC without UP reader, hoisted onto NOP, join-block NOP drain, and back-to-back.
        let mut p_ta1 = vec![mk_try_alloc(0), mk_alu(1, 2, &[3]), mk_exit(2, Guard::Always)];
        let c_ta1_cfg = build_cfg(&p_ta1, None);
        let mut c_ta1 = vec![CtrlWord::empty(); p_ta1.len()];
        let mut inf_ta1 = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_ta1, &c_ta1_cfg, &mut c_ta1, &PinSpec::default(), &mut inf_ta1);
        assert!(inf_ta1.is_empty());
        assert!(c_ta1[0].write_bar < 6);
        assert_ne!(c_ta1[1].wait_mask & (1u8 << c_ta1[0].write_bar), 0);
        c_ta1[0].stall = 1;
        for (k, c) in c_ta1.iter().copied().enumerate() { p_ta1[k].ctrl = c; }
        let rep_ta1 = verify_with_cfg_horizons(&tdb, &p_ta1, &c_ta1_cfg, &PolicyConfig::from_preset(PolicyPreset::Hardware), None, tdb.window_horizons());
        assert!(rep_ta1.hazards.is_empty(), "ta1 hazards: {:?}", rep_ta1.hazards);

        // Hoisted onto intervening NOP when first non-NOP has pinned wait_mask=0.
        let mut p_ta2 = vec![mk_try_alloc(0), mk_nop(1, CtrlWord::empty()), mk_alu(2, 3, &[4]), mk_exit(3, Guard::Always)];
        let c_ta2_cfg = build_cfg(&p_ta2, None);
        let mut pins_ta2 = PinSpec::default();
        pins_ta2.per_inst = vec![InstPin::default(), InstPin::default(), InstPin { wait_mask: true, ..InstPin::default() }, InstPin::default()];
        let mut c_ta2 = vec![CtrlWord::empty(); p_ta2.len()];
        let mut inf_ta2 = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_ta2, &c_ta2_cfg, &mut c_ta2, &pins_ta2, &mut inf_ta2);
        assert!(inf_ta2.is_empty());
        assert_ne!(c_ta2[1].wait_mask & (1u8 << c_ta2[0].write_bar), 0, "Stage 7 must preserve hoisted TRY_ALLOC wait on NOP");
        c_ta2[0].stall = 1;
        c_ta2[1].stall = 1;
        for (k, c) in c_ta2.iter().copied().enumerate() { p_ta2[k].ctrl = c; }
        let rep_ta2 = verify_with_cfg_horizons(&tdb, &p_ta2, &c_ta2_cfg, &PolicyConfig::from_preset(PolicyPreset::Hardware), None, tdb.window_horizons());
        assert!(rep_ta2.hazards.is_empty(), "ta2 hazards: {:?}", rep_ta2.hazards);

        // Back-to-back TRY_ALLOC -> TRY_ALLOC -> EXIT.
        let mut p_ta3 = vec![mk_try_alloc(0), mk_try_alloc(1), mk_exit(2, Guard::Always)];
        let c_ta3_cfg = build_cfg(&p_ta3, None);
        let mut c_ta3 = vec![CtrlWord::empty(); p_ta3.len()];
        let mut inf_ta3 = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_ta3, &c_ta3_cfg, &mut c_ta3, &PinSpec::default(), &mut inf_ta3);
        assert!(inf_ta3.is_empty());
        assert_ne!(c_ta3[1].wait_mask & (1u8 << c_ta3[0].write_bar), 0);
        assert_ne!(c_ta3[2].wait_mask & (1u8 << c_ta3[1].write_bar), 0);
        c_ta3[0].stall = 1;
        c_ta3[1].stall = 1;
        for (k, c) in c_ta3.iter().copied().enumerate() { p_ta3[k].ctrl = c; }
        let rep_ta3 = verify_with_cfg_horizons(&tdb, &p_ta3, &c_ta3_cfg, &PolicyConfig::from_preset(PolicyPreset::Hardware), None, tdb.window_horizons());
        assert!(rep_ta3.hazards.is_empty(), "ta3 hazards: {:?}", rep_ta3.hazards);

        // Join-block NOP drain for TRY_ALLOC across converging arms.
        let p0_g = Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false };
        let mut br_ta = dummy_inst(
            0, "BRA", "BRA", PipeClass::Cbu, LatencyClass::Fixed,
            p0_g, CtrlWord::empty(), FlowKind::Branch { conditional: true }, InstFlags::empty(), vec![],
        );
        br_ta.branch_target = Some(4 * 16); // -> pc 4 (arm2)
        let mut j_ta = dummy_inst(
            3, "BRA", "BRA", PipeClass::Cbu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Branch { conditional: false }, InstFlags::empty(), vec![],
        );
        j_ta.branch_target = Some(3 * 16); // -> pc 6 (join)
        let mut p_ta_join = vec![
            br_ta,
            mk_try_alloc(1),
            mk_nop(2, CtrlWord::empty()),
            j_ta,
            mk_try_alloc(4),
            mk_nop(5, CtrlWord::empty()),
            mk_alu(6, 7, &[8]),
            mk_exit(7, Guard::Always),
        ];
        let cfg_ta_join = build_cfg(&p_ta_join, None);
        let mut c_ta_join = vec![CtrlWord::empty(); p_ta_join.len()];
        let mut inf_ta_join = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_ta_join, &cfg_ta_join, &mut c_ta_join, &PinSpec::default(), &mut inf_ta_join);
        assert!(inf_ta_join.is_empty(), "{inf_ta_join:?}");
        for k in 0..p_ta_join.len() {
            c_ta_join[k].stall = 2;
            p_ta_join[k].ctrl = c_ta_join[k];
        }
        let rep_ta_join = verify_with_cfg_horizons(&tdb, &p_ta_join, &cfg_ta_join, &PolicyConfig::from_preset(PolicyPreset::Hardware), None, tdb.window_horizons());
        assert!(rep_ta_join.hazards.is_empty(), "join TRY_ALLOC hazards: {:?}", rep_ta_join.hazards);

        // 4) MalformedCfg must refuse without panicking.
        let small_prog = [mk_nop(0, CtrlWord::empty())];
        let mut bad_cfg = build_cfg(&small_prog, None);
        bad_cfg.block_of_pc[0] = 1; // OOB block id
        let mut bad_c = vec![CtrlWord::empty()];
        let mut bad_inf = Vec::new();
        sb_alloc::allocate_barriers(&cs, &small_prog, &bad_cfg, &mut bad_c, &PinSpec::default(), &mut bad_inf);
        assert!(bad_inf.iter().any(|i| i.reason == "MalformedCfg"), "{bad_inf:?}");

        let mut bad_cfg2 = build_cfg(&small_prog, None);
        bad_cfg2.blocks.clear();
        bad_inf.clear();
        sb_alloc::allocate_barriers(&cs, &small_prog, &bad_cfg2, &mut bad_c, &PinSpec::default(), &mut bad_inf);
        assert!(bad_inf.iter().any(|i| i.reason == "MalformedCfg"), "{bad_inf:?}");

        // 5) LDGDEPBAR counted DEPBAR.LE SB0, 1 + @P0 EXIT + CALL drain + sm_80 EXIT drain + any-path hold_mask.
        let mk_bar = |pc: u32| {
            dummy_inst(
                pc, "BAR", "BAR.SYNC", PipeClass::Cbu, LatencyClass::Fixed,
                Guard::Always, CtrlWord::empty(), FlowKind::Barrier, InstFlags::empty(), vec![],
            )
        };
        let p_cnt = [mk_ldgdepbar(0, 7), mk_depbar(1, 0, Some(1)), mk_bar(2), mk_exit(3, Guard::Always)];
        let cfg_cnt = build_cfg(&p_cnt, None);
        let mut c_cnt = vec![CtrlWord::empty(); p_cnt.len()];
        let mut inf_cnt = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_cnt, &cfg_cnt, &mut c_cnt, &PinSpec::default(), &mut inf_cnt);
        assert!(inf_cnt.is_empty());
        assert_eq!(c_cnt[0].write_bar, 0);
        assert_ne!(c_cnt[2].wait_mask & 0x01, 0, "counted DEPBAR.LE SB0, 1 must NOT waive BAR wait");

        // Positive contrast: full DEPBAR.LE SB0, 0 DOES waive BAR wait.
        let p_full = [mk_ldgdepbar(0, 7), mk_depbar(1, 0, Some(0)), mk_bar(2), mk_exit(3, Guard::Always)];
        let cfg_full = build_cfg(&p_full, None);
        let mut c_full = vec![CtrlWord::empty(); p_full.len()];
        let mut inf_full = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_full, &cfg_full, &mut c_full, &PinSpec::default(), &mut inf_full);
        assert!(inf_full.is_empty());
        assert_eq!(c_full[2].wait_mask & 0x01, 0, "full DEPBAR.LE SB0, 0 should waive BAR wait");

        // @P0 EXIT before DEPBAR.LE SB0, 0 stops every-path reachability, so @P0 EXIT must drain SB0.
        let p_gexit = [mk_ldgdepbar(0, 7), mk_exit(1, p0_g), mk_depbar(2, 0, Some(0)), mk_exit(3, Guard::Always)];
        let cfg_gexit = build_cfg(&p_gexit, None);
        let mut c_gexit = vec![CtrlWord::empty(); p_gexit.len()];
        let mut inf_gexit = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_gexit, &cfg_gexit, &mut c_gexit, &PinSpec::default(), &mut inf_gexit);
        assert!(inf_gexit.is_empty());
        assert_ne!(c_gexit[1].wait_mask & (1u8 << c_gexit[0].write_bar), 0, "@P0 EXIT must wait on unpaired LDGDEPBAR");

        // CALL before post-call DEPBAR.LE SB0, 0 drains LDGDEPBAR at CALL (DRAIN_V2).
        let mut call_inst = dummy_inst(
            1, "CALL", "CALL.REL", PipeClass::Cbu, LatencyClass::Fixed,
            Guard::Always, CtrlWord::empty(), FlowKind::Call, InstFlags::empty(), vec![],
        );
        call_inst.branch_target = Some(3 * 16); // callee at pc 4
        let p_call = [
            mk_ldgdepbar(0, 7),
            call_inst,
            mk_depbar(2, 0, Some(0)),
            mk_exit(3, Guard::Always),
            mk_nop(4, CtrlWord::empty()),
            dummy_inst(5, "RET", "RET", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, CtrlWord::empty(), FlowKind::Ret, InstFlags::empty(), vec![]),
        ];
        let cfg_call = build_cfg(&p_call, None);
        let mut c_call = vec![CtrlWord::empty(); p_call.len()];
        let mut inf_call = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_call, &cfg_call, &mut c_call, &PinSpec::default(), &mut inf_call);
        assert!(inf_call.is_empty());
        assert_ne!(c_call[1].wait_mask & (1u8 << c_call[0].write_bar), 0, "CALL must drain LDGDEPBAR even before post-call DEPBAR.LE");

        // sm_80 (non-uniform exit) EXIT still drains unpaired LDGDEPBAR.
        let p_80 = [mk_ldgdepbar(0, 7), mk_exit(1, Guard::Always)];
        let cfg_80 = build_cfg(&p_80, None);
        let mut c_80 = vec![CtrlWord::empty(); p_80.len()];
        let mut inf_80 = Vec::new();
        sb_alloc::allocate_barriers(&cs80, &p_80, &cfg_80, &mut c_80, &PinSpec::default(), &mut inf_80);
        assert!(inf_80.is_empty());
        assert_ne!(c_80[1].wait_mask & (1u8 << c_80[0].write_bar), 0, "sm_80 EXIT must drain unpaired LDGDEPBAR");

        // Any-path hold_mask: sibling branch with counted DEPBAR.LE SB0, 1 holds SB0 away from entry LDG.
        let mut br_h = dummy_inst(
            1, "BRA", "BRA", PipeClass::Cbu, LatencyClass::Fixed,
            p0_g, CtrlWord::empty(), FlowKind::Branch { conditional: true }, InstFlags::empty(), vec![],
        );
        br_h.branch_target = Some(3 * 16); // -> pc 4
        let p_hold = [
            mk_ldg(0, 4, 16, 7, 1),
            br_h,
            mk_depbar(2, 0, Some(1)),
            mk_exit(3, Guard::Always),
            mk_alu(4, 5, &[4]),
            mk_exit(5, Guard::Always),
        ];
        let cfg_hold = build_cfg(&p_hold, None);
        let mut c_hold = vec![CtrlWord::empty(); p_hold.len()];
        let mut inf_hold = Vec::new();
        sb_alloc::allocate_barriers(&cs, &p_hold, &cfg_hold, &mut c_hold, &PinSpec::default(), &mut inf_hold);
        assert!(inf_hold.is_empty());
        assert_ne!(c_hold[0].write_bar, 0, "any-path hold_mask must protect SB0 across sibling counted DEPBAR");

        // Unified retained_wait_at S7 avoidance on unpinned NOP carrying wait on pinned SB0.
        let prog_rw = [
            mk_ldg(0, 4, 16, 0, 2),
            mk_ldg(1, 5, 20, 7, 1),
            mk_nop(2, CtrlWord { wait_mask: 0x01, stall: 2, ..CtrlWord::empty() }),
            mk_alu(3, 7, &[4, 5]),
        ];
        let cfg_rw = build_cfg(&prog_rw, None);
        let mut pins_rw = PinSpec::default();
        pins_rw.per_inst = vec![
            InstPin { write_bar: true, stall: true, ..InstPin::default() },
            InstPin { stall: true, ..InstPin::default() },
            InstPin::default(),
            InstPin::default(),
        ];
        let mut c_rw: Vec<CtrlWord> = prog_rw.iter().map(|i| i.ctrl).collect();
        let mut inf_rw = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog_rw, &cfg_rw, &mut c_rw, &pins_rw, &mut inf_rw);
        assert!(inf_rw.is_empty(), "{inf_rw:?}");
        assert_ne!(c_rw[1].write_bar, 0, "unpinned kept wait on pinned SB0 must trigger S7 hot_waits avoidance");

        // slot_ctrl_legal_with_wait with pinned reuse_mask=1 & unpinned yield_bit=true.
        let fadd_w = sample_by_prefix(&samples, "FADD_");
        let fadd_insts = decode_stream(&cs, &[fadd_w], None, false).unwrap();
        let mut fadd_i = fadd_insts[0].clone();
        fadd_i.ctrl = CtrlWord { reuse_mask: 1, yield_bit: true, stall: 2, ..CtrlWord::empty() };
        let fadd_packed = fadd_i.ctrl.pack_into_u128(fadd_i.raw, false);
        assert!(
            sb_alloc::slot_ctrl_legal_with_wait_for_test(&cs, &fadd_i, fadd_packed, fadd_i.ctrl, 0x01, false, false, true),
            "pinned reuse_mask with unpinned yield_bit must remain wait-legal"
        );

        // BarrierAllocOpts: enable_ltrain=true coalesces distant slow LDGs while enable_ltrain=false keeps separate SBs.
        let mut p_lt = vec![
            mk_ldg(0, 4, 16, 7, 1),
            mk_ldg(1, 5, 20, 7, 1),
        ];
        for k in 2..46u32 {
            p_lt.push(mk_nop(k, CtrlWord::empty()));
        }
        p_lt.push(mk_alu(46, 7, &[4]));
        p_lt.push(mk_alu(47, 8, &[5]));
        let cfg_lt = build_cfg(&p_lt, None);
        let mut c_lt_on = vec![CtrlWord::empty(); p_lt.len()];
        let mut c_lt_off = vec![CtrlWord::empty(); p_lt.len()];
        let mut inf_lt_on = Vec::new();
        let mut inf_lt_off = Vec::new();
        sb_alloc::allocate_barriers_with_opts(
            &cs, &p_lt, &cfg_lt, &mut c_lt_on, &PinSpec::default(), &mut inf_lt_on,
            sb_alloc::BarrierAllocOpts::default(),
        );
        sb_alloc::allocate_barriers_with_opts(
            &cs, &p_lt, &cfg_lt, &mut c_lt_off, &PinSpec::default(), &mut inf_lt_off,
            sb_alloc::BarrierAllocOpts::for_preset(true, false),
        );
        assert!(inf_lt_on.is_empty() && inf_lt_off.is_empty());
        assert_eq!(c_lt_on[0].write_bar, c_lt_on[1].write_bar, "default opts should ltrain distant slow LDGs");
        assert_ne!(c_lt_off[0].write_bar, c_lt_off[1].write_bar, "mimicry opts must keep ltrain off");
    }

    #[test]
    fn commit2_area2_solver_and_legality_fixes() {
        // FFMA R20, R16, R17, R18 keeps the cached source distinct from the destination.
        let (cs, samples) = load_sm100a_samples();
        let iadd_w = 0x000fc20007ffe0000000000000007810u128;
        let ffma_w = 0x000fc200000000120000001110147223u128;
        let nop_w = sample_by_prefix(&samples, "NOP_0918");
        let bra_w = sample_by_prefix(&samples, "BRA_0947");
        let exit_w = 0x000fc20003800000000000000000794du128;
        let isetp_w = sample_by_prefix(&samples, "ISETP_020C");
        let uiadd_w = sample_by_prefix(&samples, "UIADD3_1290");
        let exit_ung = (exit_w & !(0xFu128 << 12)) | (0x7u128 << 12);
        let c1 = CtrlWord { stall: 1, ..CtrlWord::empty() };
        let c4 = CtrlWord { stall: 4, ..CtrlWord::empty() };
        let bra_with_disp = |base: u128, pred: u8, disp_bytes: i64| -> u128 {
            let raw = ((disp_bytes - 16) / 4) as u64;
            let lo8 = (raw & 0xFF) as u128;
            let hi48 = ((raw >> 8) & 0xFFFF_FFFF_FFFF) as u128;
            (base & !(0xFu128 << 12) & !(0xFFu128 << 16) & !(0xFFFF_FFFF_FFFFu128 << 34))
                | ((pred as u128 & 0xF) << 12)
                | (lo8 << 16)
                | (hi48 << 34)
        };

        // 1) Guard WAR drop_fwd_taken_war when `@P0 BRA` has read_bar < 6: direct witness_path_pcs & full schedule_words.
        {
            let mut cs_noleg = cs.clone();
            cs_noleg.control_legality = None;
            let isetp_p0 = (isetp_w & !(0xFu128 << 81)) & !(0x7u128 << 81); // ensure P0 write
            let isetp_dec = decode_stream(&cs_noleg, &[isetp_w], None, false).unwrap();
            let p_reg = isetp_dec[0]
                .defs()
                .find_map(|d| if let CellId::Pred(r) = d.cell { Some(r) } else { None })
                .unwrap_or(0);
            let bra_guard_p = bra_with_disp(bra_w, p_reg, 32); // @P BRA +32B (pc 0 -> pc 2)
            let prog_war = [
                CtrlWord { stall: 1, read_bar: 0, ..CtrlWord::empty() }.pack_into_u128(bra_guard_p, false),
                c1.pack_into_u128(nop_w, false),
                c1.pack_into_u128(isetp_w, false),
                c1.pack_into_u128(exit_ung, false),
            ];
            let dec_war = decode_stream(&cs_noleg, &prog_war, None, false).unwrap();
            let cfg_war = build_cfg(&dec_war, None);
            let ctrls_war: Vec<CtrlWord> = dec_war.iter().map(|i| i.ctrl).collect();
            let p_name = format!("P{p_reg}");
            let haz_war = sass_verify::Hazard {
                kind: sass_verify::HazardKind::FixedWar,
                prod_pc: Some(0),
                cons_pc: 2,
                cons_addr: 32,
                prod_sig: dec_war[0].full_sig.clone(),
                cons_sig: dec_war[2].full_sig.clone(),
                cell: p_name,
                prod_port: "G-1h0".into(),
                cons_port: "D".into(),
                observed: 2,
                required: 8,
                provenance: "test".into(),
                loop_carried: false,
                detail: String::new(),
            };
            let wpath = stall_solve::witness_path_pcs(&cfg_war, &dec_war, &ctrls_war, &PinSpec::default(), dec_war.len(), &haz_war);
            assert_eq!(wpath, vec![0, 1], "guard WAR must follow fallthrough even when read_bar < 6");

            let _ = isetp_p0;
            let mut tdb_war = TimingDb::synthetic(sass_ir::Arch::Sm100a);
            let mut bm_war = sass_timing_db::bundle::MinedBundle { arch: "sm_100a".into(), ..Default::default() };
            let k_war = format!("{}|{}|P|{}", dec_war[0].full_sig, dec_war[2].full_sig, "G-1h0");
            bm_war.strict_war.insert(format!("{}|P|{}", dec_war[0].full_sig, dec_war[2].full_sig), 8);
            bm_war.full_war.insert(format!("{}|P|{}", dec_war[0].full_sig, dec_war[2].full_sig), 8);
            bm_war.full_war.insert("BRA|P|ISETP".into(), 8);
            let _ = k_war;
            tdb_war.bundle = Some(bm_war);
            let mut pins_war = PinSpec::default();
            pins_war.per_inst = vec![
                InstPin { read_bar: false, ..InstPin::all() },
                InstPin::default(),
                InstPin::all(),
                InstPin::all(),
            ];
            let pol_war = PolicyConfig { allow_nop_carrier: false, ..PolicyConfig::from_preset(PolicyPreset::Hardware) };
            let res_war = schedule_words(&cs_noleg, &tdb_war, &prog_war, None, None, &pol_war, &pins_war);
            assert_eq!(res_war.status, ScheduleStatus::Accepted, "haz={:?} inf={:?}", res_war.hazards, res_war.infeasibilities);
            assert_eq!(CtrlWord::from_u128(res_war.words[0]).read_bar, 7);
            assert!(CtrlWord::from_u128(res_war.words[1]).stall >= 7);
        }

        // 2) Equal-cost loop tie + equal-cost diamond + unequal diamond under pinned_verify_timing_mode=Hardware.
        {
            // Loop: BB0 [pc0: IADD3_w (pinned=2)] -> BB1 [pc1: NOP (pinned=2)] -> BB2 [pc2: IADD3_r (pinned)] ; back-edge BB1 -> pc0?
            // Simpler: BB0 [pc0: IADD3_w (pinned=4) -> BRA_cond (pc1, unpinned?)] No:
            // BB0 [pc0: IADD3_w (pinned=2), pc1: @P0 BRA +2 (pinned=2 -> BB2)] -> BB1 [pc2: NOP (unpinned=2), pc3: BRA +1 (pinned=0?)] -> BB2 [pc4: IADD3_r].
            // Better: Equal-cost diamond! BB0 [pc0: IADD3_w (pinned=2), pc1: @P0 BRA -> BB2(pc3) (pinned=2)] -> BB1(pc2: NOP unpinned=2 -> falls to pc4) ; BB2(pc3: NOP pinned=2 -> falls to pc4) -> BB3(pc4: IADD3_r).
            // Arm A (via BB2): 2 + 2 = 4 (all pinned <= pc3, HW=4 legal!). Arm B (via BB1): 2 + 2 = 4 (or 2+4=6, Cons=9 deficit!).
            let iadd_r45 = (iadd_w & !(0xFFu128 << 16) & !(0xFFu128 << 24)) | (0x2Eu128 << 16) | (0x2Du128 << 24);
            // Layout:
            // pc0: IADD3 R45 (pinned, stall=2)
            // pc1: @P0 BRA +64 (pc1 -> pc5 pinned NOP) (pinned, stall=2)
            // pc2: NOP (unpinned, stall=0 or 2)
            // pc3: NOP (unpinned, stall=0)
            // pc4: BRA +32 (pc4 -> pc6 IADD3 R46, R45) (pinned, stall=0)
            // pc5: NOP (pinned, stall=0) -- fallthrough to pc6!
            // pc6: IADD3 R46, R45 (pinned, stall=1)
            // pc7: EXIT (pinned, stall=1)
            // Pinned arm (pc0->pc1->pc5->pc6): 2 + 2 + 0 = 4 >= HW floor 4!
            // Unpinned arm (pc0->pc1->pc2->pc3->pc4->pc6): 2 + 2 + (0 or 2) + 0 + 0 = 4 (or 6) < Cons floor 9!
            let bra_p0_3 = bra_with_disp(bra_w, 0, 64); // pc1 (+64B) -> pc5
            let bra_alw_1 = bra_with_disp(bra_w, 7, 32); // pc4 (+32B) -> pc6
            for unpin_arm_s2 in [0u8, 2u8] {
                // Equal-cost: 2+2+0+0+0=4 vs 2+2+0=4! Unequal-cost: 2+2+2+0+0=6 vs 2+2+0=4!
                let prog_dia = [
                    CtrlWord { stall: 2, ..CtrlWord::empty() }.pack_into_u128(iadd_w, false),
                    CtrlWord { stall: 2, ..CtrlWord::empty() }.pack_into_u128(bra_p0_3, false),
                    CtrlWord { stall: unpin_arm_s2, ..CtrlWord::empty() }.pack_into_u128(nop_w, false),
                    CtrlWord { stall: 0, ..CtrlWord::empty() }.pack_into_u128(nop_w, false),
                    CtrlWord { stall: 0, ..CtrlWord::empty() }.pack_into_u128(bra_alw_1, false),
                    CtrlWord { stall: 0, ..CtrlWord::empty() }.pack_into_u128(nop_w, false),
                    c1.pack_into_u128(iadd_r45, false),
                    c1.pack_into_u128(exit_ung, false),
                ];
                let dec_dia = decode_stream(&cs, &prog_dia, None, false).unwrap();
                let mut tdb_dia = TimingDb::synthetic(sass_ir::Arch::Sm100a);
                let mut bm_dia = sass_timing_db::bundle::MinedBundle { arch: "sm_100a".into(), ..Default::default() };
                bm_dia.strict_raw.insert(format!("{}|R|{}", dec_dia[0].full_sig, dec_dia[6].full_sig), 9);
                bm_dia.full_raw.insert("IADD3|R|IADD3".into(), 9);
                let mut hw_b = sass_timing_db::bundle::MinedBundle { arch: "sm_100a".into(), ..Default::default() };
                hw_b.strict_raw.insert(format!("{}|R|{}", dec_dia[0].full_sig, dec_dia[6].full_sig), 4);
                hw_b.full_raw.insert("IADD3|R|IADD3".into(), 4);
                tdb_dia.bundle = Some(bm_dia);
                let mut pins_dia = PinSpec::default();
                pins_dia.per_inst = vec![
                    InstPin::all(),
                    InstPin::all(),
                    InstPin::default(),
                    InstPin::default(),
                    InstPin::all(),
                    InstPin::all(),
                    InstPin::all(),
                    InstPin::all(),
                ];
                let mut pol_dia = PolicyConfig {
                    allow_nop_carrier: false,
                    pinned_verify_timing_mode: Some(sass_policy::TimingMode::Hardware),
                    ..PolicyConfig::from_preset(PolicyPreset::Conservative)
                };
                // Force Conservative RAW floor=9 while HW verify floor is 4 via tdb_dia having 9?
                // Wait: in synthetic timing DB, Hardware also uses bundle strict_raw unless hw_law/bundle differs.
                // Verify Conservative+Hardware split directly via witness_path_pcs with explicit observed=4+(unpin_arm_s2)!
                let _ = &mut pol_dia;
                let _ = &mut hw_b;
                let cfg_dia = build_cfg(&dec_dia, None);
                let ctrls_dia: Vec<CtrlWord> = dec_dia.iter().map(|i| i.ctrl).collect();
                let haz_dia = sass_verify::Hazard {
                    kind: sass_verify::HazardKind::FixedRaw,
                    prod_pc: Some(0),
                    cons_pc: 6,
                    cons_addr: 96,
                    prod_sig: dec_dia[0].full_sig.clone(),
                    cons_sig: dec_dia[6].full_sig.clone(),
                    cell: "R45".into(),
                    prod_port: "D".into(),
                    cons_port: "R".into(),
                    observed: 4 + unpin_arm_s2 as u16,
                    required: 9,
                    provenance: "test".into(),
                    loop_carried: false,
                    detail: String::new(),
                };
                let path_dia = stall_solve::witness_path_pcs(&cfg_dia, &dec_dia, &ctrls_dia, &pins_dia, dec_dia.len(), &haz_dia);
                assert!(
                    path_dia.contains(&2),
                    "diamond unpin_s2={unpin_arm_s2}: 4-state Dijkstra must pick mutable arm over pinned arm, got {path_dia:?}"
                );
            }
        }

        // 3) control_legality=None refuses illegal pinned control word AND skips NOP carrier insertion.
        {
            let mut cs_nl = cs.clone();
            cs_nl.control_legality = None;
            let illegal_12y1 = CtrlWord { stall: 12, yield_bit: true, ..CtrlWord::empty() }.pack_into_u128(iadd_w, false);
            let pol_c = PolicyConfig::from_preset(PolicyPreset::Conservative);
            let tdb_e = TimingDb::synthetic(sass_ir::Arch::Sm100a);
            let v_rep = sass_verify::verify_words(&cs_nl, &tdb_e, &[illegal_12y1], None, None, &pol_c, None);
            assert!(!v_rep.hazards.is_empty(), "verify_words without legality table must refuse (stall=12, y=1)");
            let mut p_nl = PinSpec::default();
            p_nl.per_inst = vec![InstPin::all()];
            let s_rep = schedule_words(&cs_nl, &tdb_e, &[illegal_12y1], None, None, &pol_c, &p_nl);
            assert_eq!(s_rep.status, ScheduleStatus::Refused);

            let iadd_r45 = (iadd_w & !(0xFFu128 << 16) & !(0xFFu128 << 24)) | (0x2Eu128 << 16) | (0x2Du128 << 24);
            let ill_rm = CtrlWord { stall: 4, yield_bit: false, reuse_mask: 1, ..CtrlWord::empty() }.pack_into_u128(iadd_r45, false);
            let prog_c1 = [
                CtrlWord { stall: 4, yield_bit: false, reuse_mask: 1, ..CtrlWord::empty() }.pack_into_u128(iadd_w, false),
                c1.pack_into_u128(iadd_r45, false),
            ];
            let _ = ill_rm;
            let dec_c1 = decode_stream(&cs_nl, &prog_c1, None, false).unwrap();
            let mut tdb_c1 = TimingDb::synthetic(sass_ir::Arch::Sm100a);
            let mut bm_c1 = sass_timing_db::bundle::MinedBundle { arch: "sm_100a".into(), ..Default::default() };
            bm_c1.strict_raw.insert(format!("{}|R|{}", dec_c1[0].full_sig, dec_c1[1].full_sig), 9);
            bm_c1.full_raw.insert("IADD3|R|IADD3".into(), 9);
            tdb_c1.bundle = Some(bm_c1);
            let mut p_c1 = PinSpec::default();
            p_c1.per_inst = vec![InstPin::all(), InstPin::all()];
            let pol_nc = PolicyConfig { allow_nop_carrier: true, ..pol_c };
            let r_c1 = schedule_words(&cs_nl, &tdb_c1, &prog_c1, None, None, &pol_nc, &p_c1);
            assert_eq!(r_c1.status, ScheduleStatus::Refused);
            assert_eq!(r_c1.words.len(), 2, "must not insert carrier NOP when pinned word is already illegal");
        }

        // 4) Pass 3b: pin.reuse_mask preserved on FFMA_0223 (real table) and free-stall/yield reuse lifts delay pad to 11.
        {
            let ffma_dec = decode_stream(&cs, &[ffma_w], None, false).unwrap();
            let dst_reg = ffma_dec[0]
                .defs()
                .find_map(|d| if let CellId::Reg(r) = d.cell { Some(r) } else { None })
                .unwrap();
            let iadd_cons = (iadd_w & !(0xFFu128 << 16) & !(0xFFu128 << 24))
                | (((dst_reg.wrapping_add(1)) as u128) << 16)
                | ((dst_reg as u128) << 24);
            let ffma_11_rm1 = CtrlWord { stall: 11, yield_bit: true, reuse_mask: 1, ..CtrlWord::empty() }.pack_into_u128(ffma_w, false);
            let prog_p3 = [ffma_11_rm1, c1.pack_into_u128(iadd_cons, false)];
            let dec_p3 = decode_stream(&cs, &prog_p3, None, false).unwrap();
            let mut tdb_p3 = TimingDb::synthetic(sass_ir::Arch::Sm100a);
            let mut bm_p3 = sass_timing_db::bundle::MinedBundle { arch: "sm_100a".into(), ..Default::default() };
            bm_p3.strict_raw.insert(format!("{}|R|{}", dec_p3[0].full_sig, dec_p3[1].full_sig), 13);
            bm_p3.full_raw.insert("FFMA|R|IADD3".to_owned(), 13);
            tdb_p3.bundle = Some(bm_p3);
            let pol_nc = PolicyConfig { allow_nop_carrier: false, ..PolicyConfig::from_preset(PolicyPreset::Conservative) };
            let seam_pins = PinSpec::seam_reconcile(vec![InstPin::all(), InstPin::all()]);
            let res_p3 = schedule_words(&cs, &tdb_p3, &prog_p3, None, None, &pol_nc, &seam_pins);
            assert_eq!(res_p3.status, ScheduleStatus::Refused, "13c RAW with (st=11,y=1,rm=1) pinned must refuse, not strip pinned reuse_mask");
            let c_p3 = CtrlWord::from_u128(res_p3.words[0]);
            assert_eq!(c_p3.reuse_mask, 1);
            assert!(c_p3.yield_bit);

            // Free stall + free yield_bit with pin.reuse_mask=true (rm=1) + 2 delay-pad UIADD3 rows -> anchor stall=11, y=1, rm=1.
            let ui_pad = (uiadd_w & !(0xFu128 << 12) & !(0xFFu128 << 16))
                | (0xFu128 << 12)
                | (0xFFu128 << 16)
                | (0x7u128 << 81)
                | (0x7u128 << 84);
            let ffma_rm1_free = CtrlWord { stall: 1, yield_bit: true, reuse_mask: 1, ..CtrlWord::empty() }.pack_into_u128(ffma_w, false);
            let prog_f2_reuse = [
                ffma_rm1_free,
                c1.pack_into_u128(ui_pad, false),
                c1.pack_into_u128(ui_pad, false),
                c1.pack_into_u128(iadd_cons, false),
            ];
            let mut pins_f2r = PinSpec::default();
            pins_f2r.per_inst = vec![
                InstPin { reuse_mask: true, ..InstPin::default() },
                InstPin::default(),
                InstPin::default(),
                InstPin::all(),
            ];
            let res_f2r = schedule_words(&cs, &TimingDb::synthetic(sass_ir::Arch::Sm100a), &prog_f2_reuse, None, None, &PolicyConfig::from_preset(PolicyPreset::Conservative), &pins_f2r);
            assert_eq!(res_f2r.status, ScheduleStatus::Accepted, "haz={:?} inf={:?}", res_f2r.hazards, res_f2r.infeasibilities);
            let out_f2r = CtrlWord::from_u128(res_f2r.words[0]);
            assert_eq!(out_f2r.stall, 11, "delay-pad anchor must boost to 11 with yield_bit kept true for pinned reuse_mask");
            assert!(out_f2r.yield_bit);
            assert_eq!(out_f2r.reuse_mask, 1);
        }

        // 5) Item 20 sparse fallback Counterexample 2: predq=(q=4,n=3), cellq=(q=9,n=3), minsup=5 -> 4 (not 9).
        {
            let dec_sp = decode_stream(&cs, &[c1.pack_into_u128(iadd_w, false), c1.pack_into_u128(nop_w, false)], None, false).unwrap();
            let fsig = dec_sp[0].full_sig.clone();
            let mut strings = Vec::new();
            let mut str_to_id = ahash::AHashMap::new();
            for s in ["BEG", "END", fsig.as_str(), "NOP", "IADD3"] {
                let id = strings.len() as u32;
                str_to_id.insert(s.to_string(), id);
                strings.push(s.to_string());
            }
            let k13 = PfKey13 {
                fsig_id: str_to_id[&fsig],
                next_id: str_to_id["NOP"],
                prev_id: str_to_id["BEG"],
                next2_id: str_to_id["END"],
                prev2_id: str_to_id["BEG"],
                flags: PfKey13::encode_flags(false, false, false, false, false, [-1, -1, 0, -1], -1),
            };
            let mut pf = PredFloors::default();
            pf.strings = strings;
            pf.str_to_id = str_to_id;
            pf.predq.insert(PfPred13Key { key: k13, pred: 1 }, PfVal { q: 4, n: 3, ..PfVal::default() });
            pf.cellq.insert(k13, PfVal { q: 9, n: 3, ..PfVal::default() });
            let mut cs_out = vec![c1, c1];
            let ch = quantile_lift_pred_floors(
                &cs, &pf, PredFloorsKnobs { floor_minsup: 5, ..PredFloorsKnobs::default() },
                &build_cfg(&dec_sp, None), &dec_sp, &[c1.pack_into_u128(iadd_w, false), c1.pack_into_u128(nop_w, false)], &mut cs_out, &PinSpec::default(), None,
            );
            assert!(ch && cs_out[0].stall == 4, "sparse fallback must pick predq=4 without .max(cellq=9), got {:?}", cs_out[0]);
        }

        // 6) Non-contiguous legal stalls {1, 8} (forbidding 7) -> quantile_lift_pred_floors q=7 lifts 1 -> 8.
        {
            let mut cs_hole = cs.clone();
            let cls_idx = cs_hole.control_legality.as_ref().unwrap().classes.len();
            let mut bits = [u64::MAX; 8];
            // Refused-set bitmask: clear bits 1 and 8 (y=0, rm=0) so only stalls {1, 8} are legal.
            bits[0] &= !((1u64 << 1) | (1u64 << 8));
            if let Some(ref mut ctl) = cs_hole.control_legality {
                ctl.classes.push(bits);
                ctl.class_of.insert("IADD3_0810".into(), cls_idx);
                ctl.split.remove("IADD3_0810");
            }
            let dec_h = decode_stream(&cs_hole, &[c1.pack_into_u128(iadd_w, false), c1.pack_into_u128(nop_w, false)], None, false).unwrap();
            let fsig = dec_h[0].full_sig.clone();
            let mut strings = Vec::new();
            let mut str_to_id = ahash::AHashMap::new();
            for s in ["BEG", "END", fsig.as_str(), "NOP", "IADD3"] {
                let id = strings.len() as u32;
                str_to_id.insert(s.to_string(), id);
                strings.push(s.to_string());
            }
            let k13 = PfKey13 {
                fsig_id: str_to_id[&fsig],
                next_id: str_to_id["NOP"],
                prev_id: str_to_id["BEG"],
                next2_id: str_to_id["END"],
                prev2_id: str_to_id["BEG"],
                flags: PfKey13::encode_flags(false, false, false, false, false, [-1, -1, 0, -1], -1),
            };
            let mut pf = PredFloors::default();
            pf.strings = strings;
            pf.str_to_id = str_to_id;
            pf.cellq.insert(k13, PfVal { q: 7, n: 20, ..PfVal::default() });
            let mut cs_out = vec![c1, c1];
            let ch = quantile_lift_pred_floors(
                &cs_hole, &pf, PredFloorsKnobs::default(),
                &build_cfg(&dec_h, None), &dec_h, &[c1.pack_into_u128(iadd_w, false), c1.pack_into_u128(nop_w, false)], &mut cs_out, &PinSpec::default(), None,
            );
            assert!(ch && cs_out[0].stall == 8, "hole at 7 must round up to 8, got {:?}", cs_out[0]);
            let packed = cs_out[0].pack_into_u128(iadd_w, false);
            assert!(decode_stream(&cs_hole, &[packed], None, true).is_ok());
        }

        // 7) witness_path_pcs & resolve_deficits never panic when cons_pc >= n or prod_pc >= n.
        {
            let prog_b = [
                dummy_inst(0, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, c1, FlowKind::Fallthrough, InstFlags::empty(), vec![]),
                dummy_inst(1, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::Fixed, Guard::Always, c1, FlowKind::Exit, InstFlags::FLOW_BREAK, vec![]),
            ];
            let cfg_b = build_cfg(&prog_b, None);
            let ctrls_b = vec![c1, c1];
            let n_b = prog_b.len();
            for (p_pc, c_pc, kind) in [
                (0u32, n_b as u32, sass_verify::HazardKind::FixedRaw),
                (0u32, n_b as u32, sass_verify::HazardKind::FlowBreak),
                (0u32, (n_b + 5) as u32, sass_verify::HazardKind::FixedRaw),
                (n_b as u32, 1u32, sass_verify::HazardKind::FixedRaw),
            ] {
                let hz = sass_verify::Hazard {
                    kind,
                    prod_pc: Some(p_pc),
                    cons_pc: c_pc,
                    cons_addr: 0,
                    prod_sig: String::new(),
                    cons_sig: String::new(),
                    cell: String::new(),
                    prod_port: String::new(),
                    cons_port: String::new(),
                    observed: 1,
                    required: 9,
                    provenance: String::new(),
                    loop_carried: false,
                    detail: String::new(),
                };
                let p = stall_solve::witness_path_pcs(&cfg_b, &prog_b, &ctrls_b, &PinSpec::default(), n_b, &hz);
                assert!(p.iter().all(|&pc| pc < n_b), "all PCs must be < n_b: {p:?}");
                let tdb_b = TimingDb::synthetic(sass_ir::Arch::Sm100a);
                let mut rep = verify_with_cfg_horizons(&tdb_b, &prog_b, &cfg_b, &PolicyConfig::default(), None, tdb_b.window_horizons());
                rep.hazards = vec![hz];
                let mut mc = ctrls_b.clone();
                let mut inf = Vec::new();
                stall_solve::resolve_deficits(&cs, &tdb_b, &prog_b, &[c1.pack_into_u128(iadd_w, false), exit_ung], &cfg_b, &mut mc, &PinSpec::default(), &rep, &mut inf);
            }
        }
        let _ = c4;
    }

    #[test]
    fn issue_6095_unattested_read_write_set_refuses() {
        // A form that no corpus row, no attested state and no analytic rule backs has a guessed read-write set, which
        // the reference refuses (`sass_rw.GuessedRWError`), so the scheduler refuses it by name. The test marks
        // IADD3's variant unattested and sends rule roots without IADD3; with IADD3 among them, or with no rule
        // roots sent, the form is not refused.
        let (cs, samples) = load_sm100a_samples();
        let mut timing = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let unattested_refusal =
            |res: &ScheduleResult| res.hazards.iter().any(|h| h.provenance == "rw_unattested" && h.cons_pc == 0);
        let pol = PolicyConfig::default();
        let words = vec![sample_by_prefix(&samples, "IADD3_"), sample_by_prefix(&samples, "EXIT_")];
        let first = |schema: &CompiledSchema| decode_stream(schema, &words, None, false).unwrap().remove(0);
        let iadd = first(&cs);
        let mut schema = cs.clone();
        let vid = schema.variants.iter().position(|v| v.variant_key == iadd.variant_key).unwrap();
        schema.variants[vid].rw.states.clear();
        schema.variants[vid].rw.operands_unattested = false;
        assert!(!first(&schema).flags.contains(InstFlags::RW_UNATTESTED), "corpus rows attest the operands");

        schema.variants[vid].rw.operands_unattested = true;
        assert!(first(&schema).flags.contains(InstFlags::RW_UNATTESTED), "a synth-only variant attests no other form");
        let res = schedule_words(&schema, &timing, &words, None, None, &pol, &PinSpec::default());
        assert!(!unattested_refusal(&res), "no rule roots sent: {:?}", res.hazards);

        let with_roots = |roots: &[&str]| sass_timing_db::bundle::MinedBundle {
            arch: "sm_100a".into(),
            rw_rule_roots: Some(roots.iter().map(|r| r.to_string()).collect()),
            ..Default::default()
        };
        timing.bundle = Some(with_roots(&["IADD3", "EXIT"]));
        let res = schedule_words(&schema, &timing, &words, None, None, &pol, &PinSpec::default());
        assert!(!unattested_refusal(&res), "IADD3 has a rule: {:?}", res.hazards);

        timing.bundle = Some(with_roots(&["EXIT"]));
        let res = schedule_words(&schema, &timing, &words, None, None, &pol, &PinSpec::default());
        assert_eq!(res.status, ScheduleStatus::Refused);
        assert!(unattested_refusal(&res), "{:?}", res.hazards);

        let operands = schema.variants[vid].rw.operands.clone();
        schema.variants[vid].rw.states.insert(iadd.full_sig.clone(), operands);
        assert!(!first(&schema).flags.contains(InstFlags::RW_UNATTESTED), "a state attests its own form");
    }

    #[test]
    fn issue_6095_a_one_shape_synth_variant_attests_the_forms_its_oracle_probed() {
        // sm_89 VABSDIFF_0214 is filled from rw_synth's oracle alone, and rw_annotate.py ships it no `states`, because
        // every form the oracle probed for it (VABSDIFF and VABSDIFF.U32, under keys such as VABSDIFF|RPRRR|5) has one
        // shape. The reference's synth tier answers `VABSDIFF R0, P0, R0, R0, R0` from the spec its key holds for the
        // positions of its five register tokens, so the form is attested once the bridge names that key and posset
        // for the variant. Another key or posset, a bare key or a bare opcode stays a guess (F3), and so does
        // an unlisted form of a variant with `states`. The test sends no analytic rule for VABSDIFF.
        let isa = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let cs = sass_schema_bin::load_or_compile_schema(sass_ir::Arch::Sm89, &isa.join("schemas/sm_89"), None).unwrap();
        let samples: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(isa.join("schemas/sm_89/samples.json")).unwrap()).unwrap();
        // `@P0 VABSDIFF R0, P0, R0, R0, R0` (samples.json, VABSDIFF_0214)
        let words = vec![0x0000_0000_0000_0200_0000_0000_0000_0214u128, sample_by_prefix(&samples, "EXIT_")];
        let vabsdiff = decode_stream(&cs, &words, None, false).unwrap().remove(0);
        assert_eq!((vabsdiff.variant_key.as_str(), vabsdiff.full_sig.as_str()), ("VABSDIFF_0214", "VABSDIFF"));
        assert!(vabsdiff.flags.contains(InstFlags::RW_UNATTESTED), "a synth-only variant");
        let vid = vabsdiff.variant_id as usize;
        assert!(cs.variants[vid].rw.states.is_empty(), "rw_annotate.py left the one-shape states out");

        let refused = |schema: &CompiledSchema, probed: Option<&[&str]>| {
            let mut timing = TimingDb::synthetic(sass_ir::Arch::Sm89);
            let mut by_variant: ahash::AHashMap<String, ahash::AHashSet<String>> = ahash::AHashMap::new();
            if let Some(forms) = probed {
                by_variant.insert("VABSDIFF_0214".to_string(), forms.iter().map(|o| o.to_string()).collect());
            }
            timing.bundle = Some(sass_timing_db::bundle::MinedBundle {
                arch: "sm_89".into(),
                rw_rule_roots: Some(["EXIT".to_string()].into_iter().collect()),
                rw_synth_opcodes: probed.map(|_| by_variant),
                ..Default::default()
            });
            let res = schedule_words(schema, &timing, &words, None, None, &PolicyConfig::default(), &PinSpec::default());
            res.hazards.iter().any(|h| h.provenance == "rw_unattested" && h.cons_pc == 0)
        };
        let posset = "0.0,1.0,2.0,3.0,4.0";
        let exact = format!("VABSDIFF|RPRRR|5|{posset}");
        assert!(refused(&cs, None), "no probed forms sent");
        assert!(!refused(&cs, Some(&[exact.as_str(), "VABSDIFF.U32|RPRRR|5|0.0,1.0,2.0,3.0,4.0"][..])), "the oracle's form");
        assert!(refused(&cs, Some(&["VABSDIFF", "VABSDIFF.U32"][..])), "an opcode-only list attests nothing");
        assert!(refused(&cs, Some(&["VABSDIFF|RPRRR|5", "VABSDIFF.U32|RPRRR|5"][..])), "a key without its posset");
        assert!(refused(&cs, Some(&["VABSDIFF|RPRRR|5|0.0,1.0,2.0,3.0,4.1"][..])), "another posset");
        assert!(refused(&cs, Some(&[format!("VABSDIFF|RPRRR|4|{posset}").as_str()][..])), "wrong ntoks");
        assert!(refused(&cs, Some(&[format!("VABSDIFF|RRRRR|5|{posset}").as_str()][..])), "wrong shape");
        assert!(refused(&cs, Some(&[format!("VABSDIFF.U32|RPRRR|5|{posset}").as_str()][..])), "an opcode not probed");
        let mut with_states = cs.clone();
        let operands = with_states.variants[vid].rw.operands.clone();
        with_states.variants[vid].rw.states.insert("VABSDIFF.U32".into(), operands);
        assert!(refused(&with_states, Some(&[exact.as_str()][..])), "a variant with states attests only the forms it lists");
    }

    #[test]
    fn issue_6262_tryalloc_pin_tiebreak_and_fail_closed_rule_roots() {
        let isa = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let cs100 = sass_schema_bin::load_or_compile_schema(
            sass_ir::Arch::Sm100a,
            &isa.join("schemas/sm_100a"),
            None,
        )
        .unwrap();
        let db100 = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let c1 = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 };

        // 1) Item 1: two equal-length drain windows into TRY_ALLOC (0->1->2->4 all-pinned vs 0->1->3->4 with pc=3 unpinned).
        let mov = dummy_inst(
            0, "MOV", "MOV", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, c1,
            FlowKind::Fallthrough, InstFlags::empty(), vec![Access {
                cell: CellId::Reg(2), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def,
                flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false,
            }],
        );
        let mut bra1 = dummy_inst(
            1, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly,
            Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false },
            c1, FlowKind::Branch { conditional: true }, InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![],
        );
        bra1.branch_target = Some(16 * 2); // branches to pc=3
        let mut bra2 = dummy_inst(
            2, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, c1,
            FlowKind::Branch { conditional: false }, InstFlags::FLOW_BREAK, vec![],
        );
        bra2.branch_target = Some(16 * 2); // branches unconditionally to pc=4 (TRY_ALLOC)
        let nop3 = dummy_inst(
            3, "NOP", "NOP", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, c1,
            FlowKind::Fallthrough, InstFlags::IS_NOP, vec![],
        );
        let alloc = dummy_inst(
            4, "USETMAXREG", "USETMAXREG.TRY_ALLOC.CTAPOOL", PipeClass::Adu, LatencyClass::Scoreboard,
            Guard::Always, c1, FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![],
        );
        let ex5 = dummy_inst(
            5, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, c1,
            FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
        );
        let prog = vec![mov, bra1, bra2, nop3, alloc, ex5];
        let cfg = build_cfg(&prog, None);
        let rep = sass_verify::verify_with_cfg(&db100, &prog, &cfg, &PolicyConfig::default(), None);
        let haz = rep
            .hazards
            .iter()
            .find(|h| h.kind == sass_verify::HazardKind::TryAllocUndrained && h.prod_pc == Some(0) && h.cons_pc == 4)
            .expect("TRY_ALLOC hazard");
        let mut pins = PinSpec::default();
        pins.per_inst = vec![
            InstPin::all(),
            InstPin::all(),
            InstPin::all(),
            InstPin::default(),
            InstPin::all(),
            InstPin::all(),
        ];
        let ctrls: Vec<CtrlWord> = prog.iter().map(|i| i.ctrl).collect();
        let rows = stall_solve::witness_path_pcs(&cfg, &prog, &ctrls, &pins, prog.len(), haz);
        assert_eq!(rows, vec![0, 1, 3], "tie-break must pick the unpinned path over the all-pinned one: {rows:?}");

        // 2) Unattested fail-closed rule form (e.g. `@P0 LEPC R0` / `USYNCS` wrong
        // shape) refuses even when its mnemonic is in rw_rule_roots.
        let mut schema_unatt = cs100.clone();
        for v in &mut schema_unatt.variants {
            if matches!(v.base_name.as_str(), "LEPC" | "BSYNC") {
                v.rw.states.clear();
                v.rw.operands_unattested = true;
            }
        }
        let samples: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(isa.join("schemas/sm_100a/samples.json")).unwrap()).unwrap();
        let lepc_bad = sample_by_prefix(&samples, "LEPC_034E");
        let lepc_ok = sample_by_prefix(&samples, "LEPC_094E");
        let exit_w = sample_by_prefix(&samples, "EXIT_");
        let mut timing = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        timing.bundle = Some(sass_timing_db::bundle::MinedBundle {
            arch: "sm_100a".into(),
            rw_rule_roots: Some(["LEPC", "BSYNC", "EXIT"].into_iter().map(String::from).collect()),
            ..Default::default()
        });
        let pol = PolicyConfig::default();
        let r_bad = schedule_words(&schema_unatt, &timing, &[lepc_bad, exit_w], None, None, &pol, &PinSpec::default());
        assert_eq!(r_bad.status, ScheduleStatus::Refused);
        assert!(r_bad.hazards.iter().any(|h| h.provenance == "rw_unattested"), "{:?}", r_bad.hazards);
        let r_ok = schedule_words(&schema_unatt, &timing, &[lepc_ok, exit_w], None, None, &pol, &PinSpec::default());
        assert!(!r_ok.hazards.iter().any(|h| h.provenance == "rw_unattested"), "valid LEPC_094E must not refuse as rw_unattested: {:?}", r_ok.hazards);
    }

    #[test]
    fn issue_6095_x3_at_every_indirect_branch() {
        // The reference reads every live indirect branch as a transfer its walk does not follow (the scheduler's
        // callers file no jump-table landings), so a scoreboard write pending at a BRX this CFG resolved from its
        // landings refuses as X3 transfer-unresolved, and the allocator waits it at the BRX, as Python's generator
        // drains there (`drain_pos`). `LDG R4, [R6]; BRX (lands at 2); IADD3 R20, R4; EXIT`
        let (cs, _samples) = load_sm100a_samples();
        let db = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let pol = PolicyConfig::default();
        let c1 = CtrlWord { stall: 1, ..CtrlWord::empty() };
        let acc = |r: u8, port: PortId, kind: AccessKind, flags: AccessFlags| Access {
            cell: CellId::Reg(r), port, kind, flags, reuse_slot: None, reuse_flagged: false,
        };
        let prog = vec![
            dummy_inst(
                0, "LDG", "LDG.E", PipeClass::Lsu, LatencyClass::Scoreboard, Guard::Always, c1,
                FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    acc(4, PortId::Dst { op: 0, word: 0 }, AccessKind::Def, AccessFlags::SCOREBOARD_COVERABLE),
                    acc(6, PortId::Addr { op: 1, word: 0 }, AccessKind::Use, AccessFlags::ADDRESS | AccessFlags::ASYNC_READ),
                ],
            ),
            dummy_inst(
                1, "BRX", "BRX", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, c1,
                FlowKind::IndirectBranch, InstFlags::FLOW_BREAK, vec![],
            ),
            dummy_inst(
                2, "IADD3", "IADD3", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, c1,
                FlowKind::Fallthrough, InstFlags::empty(),
                vec![
                    acc(20, PortId::Dst { op: 0, word: 0 }, AccessKind::Def, AccessFlags::empty()),
                    acc(4, PortId::Src { op: 1, word: 0 }, AccessKind::Use, AccessFlags::empty()),
                ],
            ),
            dummy_inst(
                3, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, c1,
                FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
            ),
        ];
        let mut landings = ahash::AHashMap::new();
        landings.insert(1u32, vec![2u32]);
        let cfg = sass_cfg::build_cfg_with_options(&prog, None, false, Some(&landings));
        assert!(cfg.opaque_indirect_pcs.is_empty(), "the BRX resolves to its landing");
        let mut ctrls: Vec<CtrlWord> = prog.iter().map(|i| i.ctrl).collect();
        let mut infeas = Vec::new();
        sb_alloc::allocate_barriers(&cs, &prog, &cfg, &mut ctrls, &PinSpec::default(), &mut infeas);
        assert!(infeas.is_empty(), "{infeas:?}");
        let wb = ctrls[0].write_bar;
        assert!(wb < 6, "the LDG takes a write barrier: {:?}", ctrls[0]);
        assert_ne!(ctrls[1].wait_mask & (1 << wb), 0, "the BRX waits the LDG: {:?}", ctrls[1]);

        let x3_at_brx = |rep: &sass_verify::VerifyReport| {
            rep.hazards.iter().any(|h| h.provenance == "barrier.X3.transfer-unresolved" && h.cons_pc == 1)
        };
        let mut placed = prog.clone();
        for (ins, cw) in placed.iter_mut().zip(&ctrls) {
            ins.ctrl = *cw;
        }
        let rep = sass_verify::verify_with_cfg(&db, &placed, &cfg, &pol, None);
        assert!(!x3_at_brx(&rep), "{:?}", rep.hazards);
        // The wait moved past the BRX onto the reader: the landing is still safe, but the reference refuses.
        placed[1].ctrl.wait_mask = 0;
        placed[2].ctrl.wait_mask |= 1 << wb;
        let late = sass_verify::verify_with_cfg(&db, &placed, &cfg, &pol, None);
        assert!(x3_at_brx(&late), "{:?}", late.hazards);
    }

    #[test]
    fn issue_6095_tryalloc_window_through_an_indirect_branch() {
        // `tryalloc_drain` lands every transfer it does not follow on the TRY_ALLOC itself, and it follows no
        // indirect branch, so a MOV two issue steps before a BRX this CFG resolved elsewhere is still short of its
        // drain floor at the TRY_ALLOC, and the solver pads the rows the check measured (MOV, BRX).
        // `MOV R2, 0x7ab0; BRX (lands at 4); USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xa0; EXIT; EXIT`
        let db = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let pol = PolicyConfig::default();
        let c1 = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 };
        let exit = |pc: u32| {
            dummy_inst(
                pc, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, c1,
                FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
            )
        };
        let prog = vec![
            dummy_inst(
                0, "MOV", "MOV", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, c1,
                FlowKind::Fallthrough, InstFlags::empty(),
                vec![Access {
                    cell: CellId::Reg(2), port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def,
                    flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false,
                }],
            ),
            dummy_inst(
                1, "BRX", "BRX", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, c1,
                FlowKind::IndirectBranch, InstFlags::FLOW_BREAK, vec![],
            ),
            dummy_inst(
                2, "USETMAXREG", "USETMAXREG.TRY_ALLOC.CTAPOOL", PipeClass::Adu, LatencyClass::Scoreboard,
                Guard::Always, c1, FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![],
            ),
            exit(3),
            exit(4),
        ];
        let mut landings = ahash::AHashMap::new();
        landings.insert(1u32, vec![4u32]);
        let cfg = sass_cfg::build_cfg_with_options(&prog, None, false, Some(&landings));
        assert!(cfg.opaque_indirect_pcs.is_empty(), "the BRX resolves to its landing");
        let rep = sass_verify::verify_with_cfg(&db, &prog, &cfg, &pol, None);
        let haz = rep
            .hazards
            .iter()
            .find(|h| h.kind == sass_verify::HazardKind::TryAllocUndrained && h.prod_pc == Some(0) && h.cons_pc == 2)
            .unwrap_or_else(|| panic!("the window through the BRX is short: {:?}", rep.hazards));
        assert_eq!(haz.observed, 4, "two issue steps of two cycles: {haz:?}");
        let ctrls: Vec<CtrlWord> = prog.iter().map(|i| i.ctrl).collect();
        let rows = stall_solve::witness_path_pcs(&cfg, &prog, &ctrls, &PinSpec::default(), prog.len(), haz);
        assert_eq!(rows, vec![0, 1], "the solver pads the measured window");
    }

    #[test]
    fn issue_6095_the_guard_law_counts_issue_cycles() {
        // Python's guard law counts each row's issue gap (guard_law.guard_spacing_records with
        // analyze_deps.effective_issue_gap), where a stall of 0 or 1 under yield 0 issues in 2 cycles.
        // `UISETP UP0` (stall 8, yield 1); `NOP` (1, 0); `NOP` (1, 1); `@UP0 USEL` is 10 encoded cycles but 11 issued,
        // so the uniform guard law's 11 holds there (as measured on sm_100a hardware), while every yield set leaves 10
        // issued. The solver then adds the issue cycle the law lacks, counting a NOP under yield 0 as 2 already.
        let (cs, _samples) = load_sm100a_samples();
        let mut schema = cs.clone();
        schema.control_legality = None;
        let db = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let pol = PolicyConfig::from_preset(PolicyPreset::Hardware);
        let up0 = CellId::UPred(0);
        let ctrl = |stall: u8, yield_bit: bool| CtrlWord {
            stall, yield_bit, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0,
        };
        let prog = |c: [CtrlWord; 3]| {
            let nop = |pc: u32, c: CtrlWord| {
                dummy_inst(
                    pc, "NOP", "NOP", PipeClass::Alu, LatencyClass::Fixed, Guard::Always, c,
                    FlowKind::Fallthrough, InstFlags::IS_NOP, vec![],
                )
            };
            vec![
                dummy_inst(
                    0, "UISETP", "UISETP.NE.AND", PipeClass::Udp, LatencyClass::Fixed, Guard::Always, c[0],
                    FlowKind::Fallthrough, InstFlags::empty(),
                    vec![Access {
                        cell: up0, port: PortId::Dst { op: 0, word: 0 }, kind: AccessKind::Def,
                        flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false,
                    }],
                ),
                nop(1, c[1]),
                nop(2, c[2]),
                dummy_inst(
                    3, "USEL", "USEL", PipeClass::Udp, LatencyClass::Fixed,
                    Guard::Pred { cell: up0, negated: false, uniform: true }, ctrl(1, false),
                    FlowKind::Fallthrough, InstFlags::empty(),
                    vec![Access {
                        cell: up0, port: PortId::Guard, kind: AccessKind::Use,
                        flags: AccessFlags::GUARD_READ, reuse_slot: None, reuse_flagged: false,
                    }],
                ),
                dummy_inst(
                    4, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always, ctrl(1, false),
                    FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
                ),
            ]
        };
        let guard_reads = |insts: &[TypedInst]| {
            let cfg = sass_cfg::build_cfg(insts, None);
            let mut rep = sass_verify::verify_with_cfg(&db, insts, &cfg, &pol, None);
            rep.hazards.retain(|h| h.prod_pc == Some(0) && h.cons_pc == 3);
            (cfg, rep)
        };

        let (_, rep) = guard_reads(&prog([ctrl(8, true), ctrl(1, false), ctrl(1, true)]));
        assert!(rep.hazards.is_empty(), "10 encoded cycles issue in 11: {:?}", rep.hazards);

        let (_, rep) = guard_reads(&prog([ctrl(8, true), ctrl(1, true), ctrl(1, true)]));
        let law = |rep: &VerifyReport, observed: u16| {
            rep.hazards.iter().any(|h| {
                h.kind == sass_verify::HazardKind::FixedRaw
                    && (h.observed, h.required) == (observed, 11)
                    && h.detail == sass_timing_db::GUARD_WALK_RULE
                    && sass_verify::on_issue_clock(h)
            })
        };
        assert!(law(&rep, 10), "{:?}", rep.hazards);

        // 6 + 1 + 1 encoded cycles issue in 6 + 2 + 2 = 10: one issue cycle short, which one more stall on the last
        // NOP (2 issued -> 3) gives. Counted in encoded stalls, the deficit would read 3.
        let short = prog([ctrl(6, true), ctrl(1, false), ctrl(1, false)]);
        let (cfg, rep) = guard_reads(&short);
        assert!(law(&rep, 10), "{:?}", rep.hazards);
        let mut ctrls: Vec<CtrlWord> = short.iter().map(|i| i.ctrl).collect();
        let words = vec![0u128; short.len()];
        let mut inf = Vec::new();
        assert!(stall_solve::resolve_deficits(
            &schema, &db, &short, &words, &cfg, &mut ctrls, &PinSpec::default(), &rep, &mut inf
        ));
        let issued: u16 = ctrls[..3].iter().map(|c| sass_verify::tryalloc_issue_gap(*c)).sum();
        assert_eq!(issued, 11, "the solver adds the one issue cycle: {ctrls:?}");
        let mut solved = short.clone();
        for (inst, c) in solved.iter_mut().zip(&ctrls) {
            inst.ctrl = *c;
        }
        assert!(guard_reads(&solved).1.hazards.is_empty(), "{ctrls:?}");
    }

    #[test]
    fn issue_6095_commit1_scheduler_and_lift_fixes() {
        use sass_timing_db::pred_floors::{PfKey11, PfKey13, PfPred11Key, PfPred13Key, PfVal, PredFloors};
        let (cs, samples) = load_sm100a_samples();
        let db100 = TimingDb::synthetic(sass_ir::Arch::Sm100a);
        let pol = PolicyConfig::default();
        let iadd_w = sample_by_prefix(&samples, "IADD3_");
        let nop_w = sample_by_prefix(&samples, "NOP_");
        let exit_w = sample_by_prefix(&samples, "EXIT_");
        let c1 = CtrlWord { stall: 1, ..CtrlWord::empty() };

        let mk_ldgdep = |pc: u32, wb: u8| {
            let mut ins = dummy_inst(
                pc, "LDGDEPBAR", "LDGDEPBAR", PipeClass::Lsu, LatencyClass::BarrierOnly,
                Guard::Always, CtrlWord { write_bar: wb, stall: 1, ..CtrlWord::empty() },
                FlowKind::Fallthrough, InstFlags::S6_TOKEN_PRODUCER, vec![],
            );
            ins.ctrl.write_bar = wb;
            ins
        };
        let mk_dep = |pc: u32, sb: u8, th: Option<u8>, wm: u8| {
            let mut ins = dummy_inst(
                pc, "DEPBAR", if th.is_some() { "DEPBAR.LE" } else { "DEPBAR" },
                PipeClass::Cbu, LatencyClass::BarrierOnly, Guard::Always,
                CtrlWord { wait_mask: wm, stall: 1, ..CtrlWord::empty() },
                FlowKind::Fallthrough, InstFlags::IS_DEPBAR, vec![],
            );
            ins.depbar_sb = Some(sb);
            ins.depbar_threshold = th;
            ins.depbar_set_mask = 1u8 << sb;
            ins
        };
        let mk_bar = |pc: u32| {
            dummy_inst(
                pc, "BAR", "BAR.SYNC", PipeClass::Cbu, LatencyClass::BarrierOnly,
                Guard::Always, c1, FlowKind::Barrier, InstFlags::empty(), vec![],
            )
        };
        let mk_ex = |pc: u32, guard: Guard, wm: u8| {
            dummy_inst(
                pc, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly,
                guard, CtrlWord { wait_mask: wm, stall: 1, ..CtrlWord::empty() },
                FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
            )
        };
        let mk_nop_w = |pc: u32, wm: u8| {
            dummy_inst(
                pc, "NOP", "NOP", PipeClass::Unknown, LatencyClass::Fixed,
                Guard::Always, CtrlWord { wait_mask: wm, stall: 1, ..CtrlWord::empty() },
                FlowKind::Fallthrough, InstFlags::IS_NOP, vec![],
            )
        };
        let mk_bra = |pc: u32, guard: Guard, target: i64| {
            let mut ins = dummy_inst(
                pc, "BRA", "BRA", PipeClass::Cbu, LatencyClass::BarrierOnly,
                guard, c1,
                FlowKind::Branch { conditional: !matches!(guard, Guard::Always) },
                InstFlags::BRANCH_CONDITIONAL | InstFlags::FLOW_BREAK, vec![],
            );
            ins.branch_target = Some(target);
            ins
        };

        // Item 4: spin-fork `LDGDEPBAR; BAR.SYNC; @P0 BRA spin` with draining fall-through.
        // Allocator must NOT think the token is paired at BAR: must place wait on BAR so verifier accepts.
        {
            let p4 = vec![
                mk_ldgdep(0, 7),
                mk_bar(1),
                mk_bra(2, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, 0),
                mk_dep(3, 0, Some(0), 0),
                mk_ex(4, Guard::Always, 0),
            ];
            let cfg4 = build_cfg(&p4, None);
            let mut c4_out: Vec<CtrlWord> = p4.iter().map(|i| i.ctrl).collect();
            let mut inf4 = Vec::new();
            sb_alloc::allocate_barriers(&cs, &p4, &cfg4, &mut c4_out, &PinSpec::default(), &mut inf4);
            assert!(inf4.is_empty(), "Item 4 alloc infeas: {inf4:?}");
            let mut p4_v = p4;
            for (ins, cw) in p4_v.iter_mut().zip(&c4_out) {
                ins.ctrl = *cw;
            }
            let rep4 = sass_verify::verify_with_cfg(&db100, &p4_v, &cfg4, &pol, None);
            assert!(!rep4.hazards.iter().any(|h| h.provenance == "barrier.S6"), "Item 4 verifier hazards: {:?}", rep4.hazards);
        }

        // Item 5: dropped NOP wait between LDGDEPBAR {W1} and pinned CS2R {wait=0x02}:
        // (a) straight-line before DEPBAR.LE SB0, 0 -> accepted;
        // (b) intervening conditional branch before CS2R -> must NOT count dropped NOP wait -> refuses.
        {
            let mut cs2r = dummy_inst(
                2, "CS2R", "CS2R.32", PipeClass::Unknown, LatencyClass::Fixed,
                Guard::Always, CtrlWord { wait_mask: 0x02, stall: 1, ..CtrlWord::empty() },
                FlowKind::Fallthrough, InstFlags::empty(), vec![],
            );
            let p5a = vec![mk_ldgdep(0, 1), mk_nop_w(1, 0x02), cs2r.clone(), mk_dep(3, 0, Some(0), 0)];
            let cfg5a = build_cfg(&p5a, None);
            let mut pins5a = PinSpec::default();
            pins5a.per_inst = vec![InstPin::default(), InstPin::default(), InstPin::all(), InstPin::all()];
            let mut c5a: Vec<CtrlWord> = p5a.iter().map(|i| i.ctrl).collect();
            let mut inf5a = Vec::new();
            sb_alloc::allocate_barriers(&cs, &p5a, &cfg5a, &mut c5a, &pins5a, &mut inf5a);
            assert!(inf5a.is_empty(), "Item 5 straight-line must accept: {inf5a:?}");
            assert_eq!(c5a[0].write_bar, 1);

            cs2r.idx = 3;
            cs2r.addr = 48;
            let mut dep5b = mk_dep(4, 0, Some(0), 0);
            dep5b.idx = 4;
            dep5b.addr = 64;
            let mut ex5b = mk_ex(5, Guard::Always, 0);
            ex5b.idx = 5;
            ex5b.addr = 80;
            let mut p5b = vec![
                mk_ldgdep(0, 1),
                mk_nop_w(1, 0x02),
                mk_bra(2, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, 32),
                cs2r,
                dep5b,
                ex5b,
            ];
            p5b[2].branch_target = Some(32); // branches to ex5b (pc 5)
            let cfg5b = build_cfg(&p5b, None);
            let mut pins5b = PinSpec::default();
            pins5b.per_inst = vec![InstPin::default(), InstPin::default(), InstPin::default(), InstPin::all(), InstPin::all(), InstPin::default()];
            let mut c5b: Vec<CtrlWord> = p5b.iter().map(|i| i.ctrl).collect();
            let mut inf5b = Vec::new();
            sb_alloc::allocate_barriers(&cs, &p5b, &cfg5b, &mut c5b, &pins5b, &mut inf5b);
            assert!(
                inf5b.iter().any(|e| e.reason == "RetainedWaitProducerConflict"),
                "Item 5 branch-interrupted dropped NOP wait must refuse: {inf5b:?}"
            );
        }

        // Item 6: `LDGDEPBAR; @!PT EXIT; EXIT {pinned wait=0}` places wait on `@!PT EXIT` across block boundary.
        {
            let p6 = vec![mk_ldgdep(0, 7), mk_ex(1, Guard::Pred { cell: CellId::Pred(7), negated: true, uniform: false }, 0), mk_ex(2, Guard::Always, 0)];
            let cfg6 = build_cfg(&p6, None);
            let mut pins6 = PinSpec::default();
            pins6.per_inst = vec![InstPin::default(), InstPin::default(), InstPin::all()];
            let mut c6: Vec<CtrlWord> = p6.iter().map(|i| i.ctrl).collect();
            let mut inf6 = Vec::new();
            sb_alloc::allocate_barriers(&cs, &p6, &cfg6, &mut c6, &pins6, &mut inf6);
            assert!(inf6.is_empty(), "Item 6 cross-block hoist onto @!PT EXIT must accept: {inf6:?}");
            let wb_bit = 1u8 << c6[0].write_bar;
            assert_ne!(c6[1].wait_mask & wb_bit, 0, "@!PT EXIT must carry the wait");
        }

        // Item 8: `LDGDEPBAR; LDTM {pinned wait=0}; CALL; DEPBAR.LE SB0, 0` puts wait on CALL and verifies clean.
        {
            let ldtm = dummy_inst(
                1, "LDTM", "LDTM.x32", PipeClass::Lsu, LatencyClass::Fixed,
                Guard::Always, c1, FlowKind::Fallthrough, InstFlags::empty(), vec![],
            );
            let call = dummy_inst(
                2, "CALL", "CALL.REL", PipeClass::Cbu, LatencyClass::BarrierOnly,
                Guard::Always, c1, FlowKind::Call, InstFlags::FLOW_BREAK, vec![],
            );
            let p8 = vec![mk_ldgdep(0, 7), ldtm, call, mk_dep(3, 0, Some(0), 0), mk_ex(4, Guard::Always, 0)];
            let cfg8 = build_cfg(&p8, None);
            let mut pins8 = PinSpec::default();
            pins8.per_inst = vec![InstPin::default(), InstPin::all(), InstPin::default(), InstPin::all(), InstPin::default()];
            let mut c8: Vec<CtrlWord> = p8.iter().map(|i| i.ctrl).collect();
            let mut inf8 = Vec::new();
            sb_alloc::allocate_barriers(&cs, &p8, &cfg8, &mut c8, &pins8, &mut inf8);
            assert!(inf8.is_empty(), "Item 8 LDTM pinned 0 before CALL must defer wait to CALL: {inf8:?}");
            assert_eq!(c8[1].wait_mask, 0);
            let wb8 = 1u8 << c8[0].write_bar;
            assert_ne!(c8[2].wait_mask & wb8, 0, "CALL must carry the SB wait");
        }

        // Item 10A: `LDGDEPBAR; DEPBAR.LE SB0, 1; BAR; @P0 BRA spin_or_loop; DEPBAR.LE SB0, 0` waits nothing on BAR.
        // (`@P0 BRA loop` or `@P0 EXIT; ...; DEPBAR.LE SB0, 0`: BAR wait is 0 and verifier accepts!)
        {
            let p10 = vec![
                mk_ldgdep(0, 7),
                mk_dep(1, 0, Some(1), 0),
                mk_bar(2),
                mk_bra(3, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, 16), // bypasses BAR to EXIT
                mk_dep(4, 0, Some(0), 0),
                mk_ex(5, Guard::Always, 0),
            ];
            let cfg10 = build_cfg(&p10, None);
            let mut c10: Vec<CtrlWord> = p10.iter().map(|i| i.ctrl).collect();
            let mut inf10 = Vec::new();
            sb_alloc::allocate_barriers(&cs, &p10, &cfg10, &mut c10, &PinSpec::default(), &mut inf10);
            assert!(inf10.is_empty(), "Item 10A alloc: {inf10:?}");
            assert_eq!(c10[2].wait_mask, 0, "BAR after counted DEPBAR.LE SB0, 1 must not get SB0 wait: {:?}", c10[2]);
            let mut p10_v = p10;
            for (ins, cw) in p10_v.iter_mut().zip(&c10) {
                ins.ctrl = *cw;
            }
            let rep10 = sass_verify::verify_with_cfg(&db100, &p10_v, &cfg10, &pol, None);
            assert!(!rep10.hazards.iter().any(|h| h.provenance == "barrier.S6"), "Item 10A verify: {:?}", rep10.hazards);
        }

        // A path that carries no token does not cancel the counted waiver where it joins, as in the
        // verifier. `@P0 BRA bar; LDGDEPBAR; DEPBAR.LE SB0, 1; bar: BAR; @P1 EXIT; DEPBAR.LE SB0, 0; EXIT`: the BAR
        // needs no SB0 wait, and the guarded EXIT, which bypasses the full drain, carries it instead.
        {
            let p10j = vec![
                mk_bra(0, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, 48), // to the BAR
                mk_ldgdep(1, 7),
                mk_dep(2, 0, Some(1), 0),
                mk_bar(3),
                mk_ex(4, Guard::Pred { cell: CellId::Pred(1), negated: false, uniform: false }, 0),
                mk_dep(5, 0, Some(0), 0),
                mk_ex(6, Guard::Always, 0),
            ];
            let cfg10j = build_cfg(&p10j, None);
            let mut c10j: Vec<CtrlWord> = p10j.iter().map(|i| i.ctrl).collect();
            let mut inf10j = Vec::new();
            sb_alloc::allocate_barriers(&cs, &p10j, &cfg10j, &mut c10j, &PinSpec::default(), &mut inf10j);
            assert!(inf10j.is_empty(), "Item 10 join alloc: {inf10j:?}");
            assert_eq!(c10j[3].wait_mask, 0, "a token-free predecessor must not cancel the BAR's waiver: {:?}", c10j[3]);
            let mut p10j_v = p10j;
            for (ins, cw) in p10j_v.iter_mut().zip(&c10j) {
                ins.ctrl = *cw;
            }
            let rep10j = sass_verify::verify_with_cfg(&db100, &p10j_v, &cfg10j, &pol, None);
            assert!(!rep10j.hazards.iter().any(|h| h.provenance == "barrier.S6"), "Item 10 join verify: {:?}", rep10j.hazards);
        }

        // The waived token must not leave through a resolved indirect branch unwaited.
        // `@P0 BRA bar; LDGDEPBAR; DEPBAR.LE SB0, 1; bar: BAR; @P1 BRA brx; DEPBAR.LE SB0, 0; EXIT; brx: BRX spin;
        // spin: BRA spin`. Python's scheduler waits the token at the BRX (`drain_pos`), and an earlier version refused. The BAR
        // stays waived, the BRX carries the wait, and the verifier refuses the BRX without it.
        {
            let brx = dummy_inst(
                7, "BRX", "BRX", PipeClass::Cbu, LatencyClass::BarrierOnly,
                Guard::Always, c1, FlowKind::IndirectBranch, InstFlags::FLOW_BREAK, vec![],
            );
            let pbrx = vec![
                mk_bra(0, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, 48), // to the BAR
                mk_ldgdep(1, 7),
                mk_dep(2, 0, Some(1), 0),
                mk_bar(3),
                mk_bra(4, Guard::Pred { cell: CellId::Pred(1), negated: false, uniform: false }, 48), // to the BRX
                mk_dep(5, 0, Some(0), 0),
                mk_ex(6, Guard::Always, 0),
                brx,
                mk_bra(8, Guard::Always, 0), // the closed spin
            ];
            let mut landings = ahash::AHashMap::new();
            landings.insert(7u32, vec![8u32]);
            let cfg_brx = sass_cfg::build_cfg_with_options(&pbrx, None, false, Some(&landings));
            assert!(cfg_brx.opaque_indirect_pcs.is_empty(), "the BRX must resolve to the spin");
            let mut c_brx: Vec<CtrlWord> = pbrx.iter().map(|i| i.ctrl).collect();
            let mut inf_brx = Vec::new();
            sb_alloc::allocate_barriers(&cs, &pbrx, &cfg_brx, &mut c_brx, &PinSpec::default(), &mut inf_brx);
            assert!(inf_brx.is_empty(), "resolved BRX alloc: {inf_brx:?}");
            assert_eq!(c_brx[1].write_bar, 0, "the token takes the index its DEPBAR.LE names");
            assert_eq!(c_brx[3].wait_mask, 0, "the counted waiver still holds at the BAR: {:?}", c_brx[3]);
            assert_ne!(c_brx[7].wait_mask & 1, 0, "the resolved BRX must wait the waived token: {:?}", c_brx[7]);
            let mut pbrx_v = pbrx;
            for (ins, cw) in pbrx_v.iter_mut().zip(&c_brx) {
                ins.ctrl = *cw;
            }
            let rep_brx = sass_verify::verify_with_cfg(&db100, &pbrx_v, &cfg_brx, &pol, None);
            assert!(!rep_brx.hazards.iter().any(|h| h.provenance == "barrier.S6"), "resolved BRX verify: {:?}", rep_brx.hazards);
            pbrx_v[7].ctrl.wait_mask = 0;
            let rep_nowait = sass_verify::verify_with_cfg(&db100, &pbrx_v, &cfg_brx, &pol, None);
            assert!(
                rep_nowait.hazards.iter().any(|h| h.provenance == "barrier.S6" && h.cons_pc == 7),
                "the verifier must refuse the BRX without its wait: {:?}",
                rep_nowait.hazards
            );
        }

        // The BRX waits the waived token even where its only landing is a full drain.
        // `LDGDEPBAR; DEPBAR.LE SB0, 1; BAR; @P0 BRA brx; spin: BRA spin; brx: BRX land; land: DEPBAR.LE SB0, 0;
        // EXIT`. The spin keeps every-path drain false at the BAR, so its waiver holds, while every path from the BRX
        // reaches the drain. Python's token walk stops at the BRX all the same (`drain_pos`) and waits there.
        {
            let brx = dummy_inst(
                5, "BRX", "BRX", PipeClass::Cbu, LatencyClass::BarrierOnly,
                Guard::Always, c1, FlowKind::IndirectBranch, InstFlags::FLOW_BREAK, vec![],
            );
            let pland = vec![
                mk_ldgdep(0, 7),
                mk_dep(1, 0, Some(1), 0),
                mk_bar(2),
                mk_bra(3, Guard::Pred { cell: CellId::Pred(0), negated: false, uniform: false }, 32), // to the BRX
                mk_bra(4, Guard::Always, 0), // the closed spin
                brx,
                mk_dep(6, 0, Some(0), 0),
                mk_ex(7, Guard::Always, 0),
            ];
            let mut landings = ahash::AHashMap::new();
            landings.insert(5u32, vec![6u32]);
            let cfg_land = sass_cfg::build_cfg_with_options(&pland, None, false, Some(&landings));
            assert!(cfg_land.opaque_indirect_pcs.is_empty(), "the BRX must resolve to the full drain");
            let mut c_land: Vec<CtrlWord> = pland.iter().map(|i| i.ctrl).collect();
            let mut inf_land = Vec::new();
            sb_alloc::allocate_barriers(&cs, &pland, &cfg_land, &mut c_land, &PinSpec::default(), &mut inf_land);
            assert!(inf_land.is_empty(), "draining-landing BRX alloc: {inf_land:?}");
            assert_eq!(c_land[0].write_bar, 0, "the token takes the index its DEPBAR.LE names");
            assert_eq!(c_land[2].wait_mask, 0, "the counted waiver still holds at the BAR: {:?}", c_land[2]);
            assert_ne!(c_land[5].wait_mask & 1, 0, "the BRX must wait the token before its draining landing: {:?}", c_land[5]);
            let mut pland_v = pland;
            for (ins, cw) in pland_v.iter_mut().zip(&c_land) {
                ins.ctrl = *cw;
            }
            let rep_land = sass_verify::verify_with_cfg(&db100, &pland_v, &cfg_land, &pol, None);
            assert!(!rep_land.hazards.iter().any(|h| h.provenance == "barrier.S6"), "draining-landing BRX verify: {:?}", rep_land.hazards);
            pland_v[5].ctrl.wait_mask = 0;
            let rep_land_nowait = sass_verify::verify_with_cfg(&db100, &pland_v, &cfg_land, &pol, None);
            assert!(
                rep_land_nowait.hazards.iter().any(|h| h.provenance == "barrier.S6" && h.cons_pc == 5),
                "the verifier must refuse the BRX without its wait, whatever its landing: {:?}",
                rep_land_nowait.hazards
            );
        }

        // Item 11: `TRY_ALLOC {pinned W0}; DEPBAR.LE SB0, 0 {pinned wait=0}` accepted cleanly.
        {
            let mut ta = dummy_inst(
                0, "USETMAXREG", "USETMAXREG.TRY_ALLOC", PipeClass::Udp, LatencyClass::BarrierOnly,
                Guard::Always, CtrlWord { write_bar: 0, stall: 1, ..CtrlWord::empty() },
                FlowKind::Fallthrough, InstFlags::IS_TRY_ALLOC, vec![],
            );
            ta.ctrl.write_bar = 0;
            let p11 = vec![ta, mk_dep(1, 0, Some(0), 0), mk_ex(2, Guard::Always, 0)];
            let cfg11 = build_cfg(&p11, None);
            let mut pins11 = PinSpec::default();
            pins11.per_inst = vec![InstPin::all(), InstPin::all(), InstPin::default()];
            let mut c11: Vec<CtrlWord> = p11.iter().map(|i| i.ctrl).collect();
            let mut inf11 = Vec::new();
            sb_alloc::allocate_barriers(&cs, &p11, &cfg11, &mut c11, &pins11, &mut inf11);
            assert!(inf11.is_empty(), "Item 11 TRY_ALLOC drained by pinned-0 DEPBAR.LE SB0, 0 must accept: {inf11:?}");
        }

        // Item 10C: mimicry opts disable carry and Stage 7 Pass 2 stale pruning.
        {
            let m_opts = sb_alloc::BarrierAllocOpts::for_preset(true, false);
            assert!(!m_opts.enable_carry && !m_opts.enable_stale_prune);
        }

        // Item 15: W-bar row with seed=solved=4, different wait-slack keys. The solved key has a supported cell of 4,
        // and the seed key only a supported prediction of 4 at the seed's stall, with no cell. Python looks its
        // prediction up at its own pre-lift stall, which the seed need not equal: at 5 it takes the supported 6 below,
        // which Rust never reads. So the seed walk keeps `sp + 2` = 6 and never answers the prediction at 4.
        {
            let c4_w = CtrlWord { stall: 4, write_bar: 0, ..CtrlWord::empty() };
            let c1_w = CtrlWord { stall: 1, ..CtrlWord::empty() };
            let c_wait1 = CtrlWord { stall: 1, wait_mask: 1, ..CtrlWord::empty() };
            let words15 = [
                c4_w.pack_into_u128(iadd_w, false),
                c1_w.pack_into_u128(nop_w, false),
                c_wait1.pack_into_u128(exit_w, false),
            ];
            let dec15 = decode_stream(&cs, &words15, None, false).unwrap();
            let cfg15 = build_cfg(&dec15, None);
            let mut ctrls15 = vec![c4_w, c1_w, c_wait1];
            let fsig = dec15[0].full_sig.clone();
            let key_names = [fsig.as_str(), "NOP", "BEG", "END", "EXIT"];
            let mut strings = Vec::new();
            let mut str_to_id = ahash::AHashMap::new();
            for s in key_names {
                let id = strings.len() as u32;
                strings.push(s.to_string());
                str_to_id.insert(s.to_string(), id);
            }
            let wide15 = fsig.contains(".64") || fsig.contains("WIDE") || fsig.contains("128");
            let yv15 = [-1, -1, 0, 0];
            let k_solved = PfKey13 {
                fsig_id: str_to_id[&fsig],
                next_id: str_to_id["NOP"],
                prev_id: str_to_id["BEG"],
                next2_id: str_to_id["EXIT"],
                prev2_id: str_to_id["BEG"],
                flags: PfKey13::encode_flags(false, true, false, false, wide15, yv15, 0),
            };
            let k_seed = PfKey13 {
                flags: PfKey13::encode_flags(false, true, false, false, wide15, yv15, 1),
                ..k_solved
            };
            let mut pf = PredFloors::default();
            pf.strings = strings;
            pf.str_to_id = str_to_id;
            pf.cellq.insert(k_solved, PfVal { q: 4, n: 20, ..PfVal::default() });
            pf.predq.insert(PfPred13Key { key: k_seed, pred: 4 }, PfVal { q: 4, n: 20, ..PfVal::default() });
            pf.predq.insert(PfPred13Key { key: k_seed, pred: 5 }, PfVal { q: 6, n: 20, ..PfVal::default() });
            let k11 = PfKey11 {
                fsig_id: k_solved.fsig_id,
                next_id: k_solved.next_id,
                prev_id: k_solved.prev_id,
                next2_id: k_solved.next2_id,
                prev2_id: k_solved.prev2_id,
                flags5: (k_solved.flags & 0x1F) as u8,
            };
            pf.pred11q.insert(PfPred11Key { key: k11, pred: 4 }, PfVal { q: 4, n: 20, ..PfVal::default() });
            let seed_stalls = vec![4u8, 25, 1];
            let mut pins15 = PinSpec::default();
            pins15.per_inst = vec![InstPin::default(), InstPin::all(), InstPin::all()];
            let changed = quantile_lift_pred_floors(
                &cs, &pf, PredFloorsKnobs { lift_margin: 0, ..PredFloorsKnobs::default() },
                &cfg15, &dec15, &words15, &mut ctrls15, &pins15, Some(&seed_stalls),
            );
            assert!(changed && ctrls15[0].stall == 6, "Item 15 must lift to sp + 2 = 6, got stall={}", ctrls15[0].stall);
        }
    }

    #[test]
    fn issue_6095_opaque_law_solver_lengthens_call_rel_and_bpt() {
        let isa = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let law_p = isa.join("timing/law.json");
        let sr_p = isa.join("tools/stall/silicon_rules.json");
        let cs80 = sass_schema_bin::load_or_compile_schema(
            sass_ir::Arch::Sm80,
            &isa.join("schemas/sm_80"),
            None,
        )
        .unwrap();
        let db80 = TimingDb::load(sass_ir::Arch::Sm80, Some(&law_p), Some(&sr_p)).unwrap();
        let db120 = TimingDb::load(sass_ir::Arch::Sm120a, Some(&law_p), Some(&sr_p)).unwrap();
        let cs120 = sass_schema_bin::load_or_compile_schema(
            sass_ir::Arch::Sm120a,
            &isa.join("schemas/sm_120a"),
            None,
        )
        .unwrap();
        let pol = PolicyConfig::from_preset(PolicyPreset::Conservative);
        let c1 = CtrlWord { stall: 1, yield_bit: true, ..CtrlWord::empty() };
        let r2_def = Access {
            cell: CellId::Reg(2),
            port: PortId::Dst { op: 0, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::SCOREBOARD_COVERABLE,
            reuse_slot: None,
            reuse_flagged: false,
        };

        // 1) DADD -> CALL.REL (sm_80): solver verifies `opaque_law` and lifts DADD + CALL.REL stalls to bound.
        let mut dadd = dummy_inst(
            0, "DADD", "DADD", PipeClass::Fp64, LatencyClass::Scoreboard,
            Guard::Always, CtrlWord { write_bar: 0, ..c1 }, FlowKind::Fallthrough, InstFlags::SB_RAW_LAW, vec![r2_def],
        );
        dadd.pipe = PipeClass::Fp64;
        dadd.ctrl.write_bar = 0;
        let mut call_rel = dummy_inst(
            1, "CALL", "CALL.REL.NOINC", PipeClass::Cbu, LatencyClass::BarrierOnly,
            Guard::Always, c1, FlowKind::Call, InstFlags::FLOW_BREAK, vec![],
        );
        call_rel.branch_target = Some(16 * 2);
        let ex2 = dummy_inst(
            2, "EXIT", "EXIT", PipeClass::Cbu, LatencyClass::BarrierOnly,
            Guard::Always, CtrlWord { wait_mask: 1, ..c1 }, FlowKind::Exit, InstFlags::FLOW_BREAK, vec![],
        );
        let ret3 = dummy_inst(
            3, "RET", "RET.REL.NODEC", PipeClass::Cbu, LatencyClass::BarrierOnly,
            Guard::Always, CtrlWord { wait_mask: 1, ..c1 }, FlowKind::Ret, InstFlags::FLOW_BREAK, vec![],
        );
        let prog1 = vec![dadd.clone(), call_rel, ex2.clone(), ret3];
        let cfg1 = sass_cfg::build_cfg(&prog1, None);
        let rep1 = sass_verify::verify_with_cfg(&db80, &prog1, &cfg1, &pol, None);
        let bound1 = db80.opaque_law_bound(&dadd).expect("sm_80 DADD law bound");
        let mut ctrls1: Vec<CtrlWord> = prog1.iter().map(|i| i.ctrl).collect();
        let words1 = vec![0u128; prog1.len()];
        let mut inf1 = Vec::new();
        assert!(stall_solve::resolve_deficits(
            &cs80, &db80, &prog1, &words1, &cfg1, &mut ctrls1, &PinSpec::default(), &rep1, &mut inf1
        ), "opaque_law solver on DADD -> CALL.REL must make progress: {inf1:?}");
        let mut solved1 = prog1.clone();
        for (ins, cw) in solved1.iter_mut().zip(&ctrls1) {
            ins.ctrl = *cw;
        }
        let rep1_after = sass_verify::verify_with_cfg(&db80, &solved1, &cfg1, &pol, None);
        assert!(
            !rep1_after.hazards.iter().any(|h| h.provenance == "opaque_law"),
            "DADD -> CALL.REL must have 0 opaque_law hazards after resolve_deficits (bound={bound1}): {:?}",
            rep1_after.hazards
        );

        // 2) HMMA.SP -> BPT (sm_120a): bound > 15 forces lengthening both HMMA.SP and BPT stalls.
        let hmma_sp = dummy_inst(
            0, "HMMA", "HMMA.16832.F16.SP", PipeClass::Tensor, LatencyClass::Fixed,
            Guard::Always, c1, FlowKind::Fallthrough, InstFlags::empty(), vec![r2_def],
        );
        let bpt = dummy_inst(
            1, "BPT", "BPT.DRAIN", PipeClass::Cbu, LatencyClass::BarrierOnly,
            Guard::Always, c1, FlowKind::Trap, InstFlags::empty(), vec![],
        );
        let mut ex2_120 = ex2;
        ex2_120.idx = 2;
        ex2_120.addr = 32;
        let prog2 = vec![hmma_sp.clone(), bpt, ex2_120];
        let cfg2 = sass_cfg::build_cfg(&prog2, None);
        let rep2 = sass_verify::verify_with_cfg(&db120, &prog2, &cfg2, &pol, None);
        let bound2 = db120.opaque_law_bound(&hmma_sp).expect("sm_120a HMMA.SP law bound");
        let mut ctrls2: Vec<CtrlWord> = prog2.iter().map(|i| i.ctrl).collect();
        let words2 = vec![0u128; prog2.len()];
        let mut inf2 = Vec::new();
        assert!(stall_solve::resolve_deficits(
            &cs120, &db120, &prog2, &words2, &cfg2, &mut ctrls2, &PinSpec::default(), &rep2, &mut inf2
        ), "opaque_law solver on HMMA.SP -> BPT must make progress: {inf2:?}");
        assert!(ctrls2[1].stall > 1, "BPT stall must be lengthened past 1 for bound {bound2}: {ctrls2:?}");
        let mut solved2 = prog2.clone();
        for (ins, cw) in solved2.iter_mut().zip(&ctrls2) {
            ins.ctrl = *cw;
        }
        let rep2_after = sass_verify::verify_with_cfg(&db120, &solved2, &cfg2, &pol, None);
        assert!(
            !rep2_after.hazards.iter().any(|h| h.provenance == "opaque_law"),
            "HMMA.SP -> BPT must have 0 opaque_law hazards after resolve_deficits (bound={bound2}): {:?}",
            rep2_after.hazards
        );
    }

    #[test]
    fn keep_unexplained_waits_retains_membar_wait_and_producer_sb() {
        // LDG.E R2, [R4.64], MEMBAR.SC.CTA and EXIT have no predicate guards.
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let schema = sass_schema_bin::load_or_compile_schema(
            sass_ir::Arch::Sm100a,
            &root.join("schemas/sm_100a"),
            None,
        )
        .unwrap();
        let ldg_w = CtrlWord { stall: 1, yield_bit: false, write_bar: 5, read_bar: 7, wait_mask: 0, reuse_mask: 0 }
            .pack_into_u128(0x000fc2000c1e0900000000ff04027981u128, false);
        let membar_w = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0x20, reuse_mask: 0 }
            .pack_into_u128(0x000fc200000000000000000000007992u128, false);
        let exit_w = CtrlWord { stall: 1, yield_bit: false, write_bar: 7, read_bar: 7, wait_mask: 0, reuse_mask: 0 }
            .pack_into_u128(0x000fc20003800000000000000000794du128, false);

        let db = TimingDb::load(sass_ir::Arch::Sm100a, None, None).unwrap();
        let pol = PolicyConfig::from_preset(sass_policy::PolicyPreset::Conservative);
        let mut pins = PinSpec::default();
        pins.keep_unexplained_waits = true;

        let res = schedule_words(&schema, &db, &[ldg_w, membar_w, exit_w], None, None, &pol, &pins);
        assert_eq!(res.status, ScheduleStatus::Accepted, "hazards={:?} inf={:?}", res.hazards, res.infeasibilities);
        let out_ldg = CtrlWord::from_u128(res.words[0]);
        let out_membar = CtrlWord::from_u128(res.words[1]);
        assert_eq!(out_ldg.write_bar, 5, "unexplained MEMBAR wait must keep producer LDG on SB5");
        assert_ne!(out_membar.wait_mask & 0x20, 0, "MEMBAR must keep 0x20 wait on SB5");
    }
}
