//! Shared completion-token & mbarrier helpers for `sass-verify` and `sass-sched` (`#6047` #2, #3, #4).
//!
//! Mirrors Python `sass-isa/tools/stall/barrier_rules.py` (`MBAR_ROOTS`, `syncs_init_token_waiter`,
//! `token_drained_inline`, `token_index_pin`, and CFG-path `token_index_allowed` / `_le_conflict`)
//! so the barrier allocator and independent verifier share a single source of truth.

use crate::cfg::{Cfg, EdgeKind};
use sass_ir::{FlowKind, Guard, InstFlags, TypedInst};
use std::collections::{BTreeSet, VecDeque};

/// Instructions that name an mbarrier operand and therefore consume a dest-less `SYNCS.EXCH` init/invalidate token.
/// Matches `barrier_rules.py:MBAR_ROOTS`.
#[inline]
pub fn is_mbar_root(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "SYNCS"
            | "USYNCS"
            | "UTMALDG"
            | "UBLKCP"
            | "UBLKRED"
            | "STAS"
            | "REDAS"
            | "UGETNEXTWORKID"
            | "UTCBAR"
            | "ARRIVES"
    )
}

/// True when `cons` consumes the completion token of a dest-less `SYNCS`/`USYNCS` `.EXCH` init/invalidate
/// at `init_addr`: a `BAR`, or any `MBAR_ROOTS` instruction except a dest-less `.EXCH` at a provably disjoint
/// `[URn + imm]` address (`barrier_rules.py:syncs_init_token_waiter`).
#[inline]
pub fn syncs_init_token_waiter(
    init_addr: Option<(Option<u8>, i32)>,
    cons: &TypedInst,
) -> bool {
    if cons.mnemonic == "BAR" {
        return true;
    }
    if !is_mbar_root(&cons.mnemonic) {
        return false;
    }
    if matches!(cons.mnemonic.as_str(), "SYNCS" | "USYNCS")
        && cons.flags.contains(InstFlags::DESTLESS_SYNCS_TOKEN)
        && cons.syncs_init_addr.is_some()
    {
        return match (init_addr, cons.syncs_init_addr) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
    }
    true
}

/// 6-bit mask of scoreboards drained by `inst` when `inst` is an UNGUARDED `DEPBAR`:
/// - unguarded `DEPBAR.LE SBk, 0` (`threshold == Some(0)` -> `1 << k`)
/// - unguarded bare `DEPBAR {mask}` (`depbar_sb.is_none()` -> `depbar_set_mask & 0x3f`)
/// Guarded `DEPBAR` drains nothing (`barrier_rules.py:depbar_drains`).
#[inline]
pub fn depbar_drains_mask(inst: &TypedInst) -> u8 {
    if !inst.flags.contains(InstFlags::IS_DEPBAR) || inst.guard.may_skip() {
        return 0;
    }
    match (inst.depbar_sb, inst.depbar_threshold) {
        (Some(sb), Some(0)) if sb < 6 => 1u8 << sb,
        (Some(_), _) => 0,
        (None, _) => inst.depbar_set_mask & 0x3F,
    }
}

/// `(sb, is_full_or_ur)` when `inst` is a `DEPBAR.LE SBk, k` wait that a completion token's index can
/// answer to (`barrier_rules.py:depbar_group_waits`). Immediate threshold `<= 15` or `UR` register count (`None`).
#[inline]
fn depbar_le_info(inst: &TypedInst) -> Option<(u8, Option<u8>, bool)> {
    if !inst.flags.contains(InstFlags::IS_DEPBAR) {
        return None;
    }
    let sb = inst.depbar_sb.filter(|&b| b < 6)?;
    let ok_th = inst.depbar_threshold.is_none_or(|t| t <= 15);
    if !ok_th {
        return None;
    }
    let listed = inst.depbar_set_mask != 0;
    Some((sb, inst.depbar_threshold, listed))
}

/// Bare `DEPBAR {mask}` set wait (`depbar_sb.is_none()` and unguarded) draining `mask & 0x3F`
/// (`barrier_rules.py:depbar_set_waits`). Guarded bare `DEPBAR` returns `None`.
#[inline]
fn bare_depbar_set_mask(inst: &TypedInst) -> Option<u8> {
    if !inst.flags.contains(InstFlags::IS_DEPBAR)
        || inst.guard.may_skip()
        || inst.depbar_sb.is_some()
    {
        return None;
    }
    let m = inst.depbar_set_mask & 0x3F;
    (m != 0).then_some(m)
}

#[inline]
fn is_flow_break_for_token(inst: &TypedInst, cfg: &Cfg, pc: u32) -> bool {
    !matches!(
        inst.flow,
        FlowKind::Fallthrough | FlowKind::Barrier | FlowKind::SetSync
    ) || cfg.unresolved_branch_pcs.contains(&pc)
        || cfg.opaque_indirect_pcs.contains(&pc)
        || cfg.unresolved_bsync_pcs.contains(&pc)
        || cfg.unresolved_collective_pcs.contains(&pc)
}

/// First `(row, sb)` from `DEPBAR.LE` waits: first past `at`, else the last one (`_group_wait_at`).
fn group_wait_at(waits: &[(usize, u8)], at: usize) -> Option<(usize, u8)> {
    if waits.is_empty() {
        return None;
    }
    waits
        .iter()
        .copied()
        .find(|&(r, _)| r > at)
        .or_else(|| waits.last().copied())
}

/// True when the completion token at `at` on `sb` is fully drained in straight-line code before any
/// flow break or other `DEPBAR`, reading wait masks from `waits` (`barrier_rules.py:token_drained_inline`).
pub fn token_drained_inline_with_waits(
    insts: &[TypedInst],
    cfg: &Cfg,
    waits: &[u8],
    at: usize,
    sb: u8,
) -> bool {
    if sb >= 6 {
        return false;
    }
    for j in (at + 1)..insts.len() {
        let lj = &insts[j];
        let wm = waits.get(j).copied().unwrap_or(lj.ctrl.wait_mask);
        if ((wm >> sb) & 1) != 0 {
            return true;
        }
        if lj.flags.contains(InstFlags::IS_DEPBAR) {
            return ((depbar_drains_mask(lj) >> sb) & 1) != 0;
        }
        if is_flow_break_for_token(lj, cfg, j as u32) {
            return false;
        }
    }
    false
}

/// True when the completion token at `at` on `sb` is fully drained in straight-line code before any
/// flow break or other `DEPBAR` (`barrier_rules.py:token_drained_inline`).
pub fn token_drained_inline(insts: &[TypedInst], cfg: &Cfg, at: usize, sb: u8) -> bool {
    if sb >= 6 {
        return false;
    }
    for j in (at + 1)..insts.len() {
        let lj = &insts[j];
        if ((lj.ctrl.wait_mask >> sb) & 1) != 0 {
            return true;
        }
        if lj.flags.contains(InstFlags::IS_DEPBAR) {
            return ((depbar_drains_mask(lj) >> sb) & 1) != 0;
        }
        if is_flow_break_for_token(lj, cfg, j as u32) {
            return false;
        }
    }
    false
}

/// Inline-drain exemption using caller-supplied `wait_masks` (`waits`), matching `token_inline_exempt`.
pub fn token_inline_exempt_with_waits(
    insts: &[TypedInst],
    cfg: &Cfg,
    wait_masks: &[u8],
    at: usize,
    sb: u8,
) -> bool {
    let waits: Vec<(usize, u8)> = insts
        .iter()
        .enumerate()
        .filter_map(|(j, inst)| depbar_le_info(inst).map(|(b, _, _)| (j, b)))
        .collect();
    let group_wait_full = group_wait_at(&waits, at).is_none_or(|(row, _)| insts[row].depbar_threshold == Some(0));
    group_wait_full && token_drained_inline_with_waits(insts, cfg, wait_masks, at, sb)
}

/// The inline-drain exemption as Python's S6 check grants it (`barrier_scan.py`): only where the kernel has no
/// `DEPBAR.LE` group wait, or the one `_group_wait_at` picks is a full drain (`_group_wait_full`). A counted
/// group wait names its index, so a token drained inline elsewhere still breaks it.
pub fn token_inline_exempt(insts: &[TypedInst], cfg: &Cfg, at: usize, sb: u8) -> bool {
    let waits: Vec<(usize, u8)> = insts
        .iter()
        .enumerate()
        .filter_map(|(j, inst)| depbar_le_info(inst).map(|(b, _, _)| (j, b)))
        .collect();
    let group_wait_full = group_wait_at(&waits, at).is_none_or(|(row, _)| insts[row].depbar_threshold == Some(0));
    group_wait_full && token_drained_inline(insts, cfg, at, sb)
}

/// Compute `(allowed_sb_mask, reason)` for completion token row `at` over `DEPBAR.LE` waits and bare
/// `DEPBAR {..}` set waits (`barrier_rules.py:_token_index_by_sets` + `_le_conflict`).
pub fn token_index_allowed(
    insts: &[TypedInst],
    cfg: &Cfg,
    at: usize,
    others_mask: Option<u8>,
) -> (u8, Option<String>) {
    let mut waits: Vec<(usize, u8)> = Vec::new();
    let mut sets: Vec<(usize, u8)> = Vec::new();
    for (j, inst) in insts.iter().enumerate() {
        if let Some((sb, _, _)) = depbar_le_info(inst) {
            waits.push((j, sb));
        }
        if let Some(m) = bare_depbar_set_mask(inst) {
            sets.push((j, m));
        }
    }
    let (allowed, why) = token_index_by_sets(insts, cfg, at, &waits, &sets);
    if waits.iter().map(|&(_, b)| b).collect::<BTreeSet<_>>().len() > 1
        && allowed.count_ones() == 1
    {
        if let Some((_, le_sb)) = group_wait_at(&waits, at) {
            if allowed == (1u8 << le_sb) {
                if let Some(hit) = le_conflict(insts, cfg, at, le_sb, &waits, &sets, others_mask) {
                    return (0, Some(hit));
                }
            }
        }
    }
    (allowed, why)
}

/// Preferred scoreboard index(es) for allocator pinning of `LDGDEPBAR` / `UTMACMDFLUSH` at `at`
/// (`barrier_rules.py:token_index_pin`). Returns `None` when any SB is valid.
pub fn token_index_pin(insts: &[TypedInst], cfg: &Cfg, at: usize) -> Option<Vec<u8>> {
    let mut waits: Vec<(usize, u8)> = Vec::new();
    let mut sets: Vec<(usize, u8)> = Vec::new();
    for (j, inst) in insts.iter().enumerate() {
        if let Some((sb, _, _)) = depbar_le_info(inst) {
            waits.push((j, sb));
        }
        if let Some(m) = bare_depbar_set_mask(inst) {
            sets.push((j, m));
        }
    }
    let (allowed, _) = token_index_by_sets(insts, cfg, at, &waits, &sets);
    let le = group_wait_at(&waits, at).map(|(_, b)| b);
    if let Some(sb) = le {
        if ((allowed >> sb) & 1) != 0 || allowed == 0 {
            return Some(vec![sb]);
        }
    }
    if allowed == 0 || allowed == 0x3F {
        return None;
    }
    Some((0..6u8).filter(|&b| ((allowed >> b) & 1) != 0).collect())
}

fn token_index_by_sets(
    insts: &[TypedInst],
    cfg: &Cfg,
    at: usize,
    waits: &[(usize, u8)],
    sets: &[(usize, u8)],
) -> (u8, Option<String>) {
    let le = group_wait_at(waits, at);
    let (one, why): (u8, Option<String>) = match le {
        Some((_, sb)) => (1u8 << sb, Some(format!("DEPBAR.LE names SB{sb}"))),
        None => (0x3F, None),
    };
    if sets.is_empty() {
        return (one, why);
    }
    let mut set_at = std::collections::HashMap::with_capacity(sets.len());
    for &(r, m) in sets {
        set_at.insert(r, m);
    }
    let mut le_at = std::collections::HashMap::with_capacity(waits.len());
    for &(r, b) in waits {
        le_at.insert(r, b);
    }
    let mut pending: Option<usize> = None;
    for j in (at + 1)..insts.len() {
        if let Some(&s) = set_at.get(&j) {
            if let Some(pend_row) = pending {
                let le_sb = le.expect("pending set only when le exists").1;
                if ((s >> le_sb) & 1) != 0 {
                    return (one, why);
                }
                return (
                    0,
                    Some(format!(
                        "the DEPBAR at {j} after the counted DEPBAR.LE at {pend_row} drains wrong mask 0x{s:02x}"
                    )),
                );
            }
            if let Some((le_row, le_sb)) = le {
                if ((s >> le_sb) & 1) != 0 {
                    return (one, why);
                }
                let le_full = depbar_le_info(&insts[le_row]).is_some_and(|(_, th, _)| th == Some(0));
                if le_full {
                    return (
                        s,
                        Some(format!("the DEPBAR at {j} it meets first drains mask 0x{s:02x}")),
                    );
                }
                return (
                    0,
                    Some(format!(
                        "the DEPBAR at {j} drains it first, not SB{le_sb} counted by DEPBAR.LE at {le_row}"
                    )),
                );
            }
            return (
                s,
                Some(format!("the DEPBAR at {j} it meets first drains mask 0x{s:02x}")),
            );
        }
        if let Some(&wait_sb) = le_at.get(&j) {
            let th0 = depbar_le_info(&insts[j]).is_some_and(|(_, th, _)| th == Some(0));
            if pending.is_none() {
                if th0 {
                    return (one, why);
                }
                pending = Some(j);
            } else if le.is_some_and(|(_, b)| b == wait_sb) && th0 {
                return (one, why);
            }
            continue;
        }
        if is_flow_break_for_token(&insts[j], cfg, j as u32) {
            if matches!(insts[j].flow, FlowKind::Exit) && !insts[j].guard.may_skip() {
                return (one, why);
            }
            break;
        }
    }
    let every = sets.iter().fold(one, |acc, &(_, m)| acc & m);
    if every == one {
        return (one, why);
    }
    (
        every,
        Some("a flow break comes before it is drained, so it must sit in every DEPBAR set".into()),
    )
}

/// Port of `barrier_rules.py:_le_conflict` over `Cfg`: checks whether any CFG path from row `at`
/// reaches a `DEPBAR.LE` on a different scoreboard `m != n` before draining `n` or hitting an
/// unguarded `EXIT` / bare `DEPBAR` set wait.
fn le_conflict(
    insts: &[TypedInst],
    cfg: &Cfg,
    at: usize,
    n: u8,
    waits: &[(usize, u8)],
    sets: &[(usize, u8)],
    others_mask: Option<u8>,
) -> Option<String> {
    if cfg.blocks.is_empty() || at >= cfg.block_of_pc.len() {
        return None;
    }
    let mut le_at = std::collections::HashMap::with_capacity(waits.len());
    for &(r, b) in waits {
        if let Some((_, th, listed)) = depbar_le_info(&insts[r]) {
            le_at.insert(r, (b, th, listed));
        }
    }
    let set_rows: std::collections::HashSet<usize> = sets.iter().map(|&(r, _)| r).collect();
    let other_drives = |m: u8| -> bool {
        others_mask.is_none_or(|mask| ((mask >> m) & 1) != 0)
    };

    // Simulate straight-line from `at + 1` to end of `start_b` first, then BFS block entries with `pend: bool`.
    let start_b = cfg.block_of_pc[at] as usize;
    let step_row = |j: usize, pend: &mut bool| -> Result<bool, String> {
        if set_rows.contains(&j) {
            return Ok(true); // drained/stopped cleanly
        }
        if matches!(insts[j].flow, FlowKind::Exit) && !insts[j].guard.may_skip() {
            return Ok(true);
        }
        if let Some(&(m, cnt, listed)) = le_at.get(&j) {
            if m == n {
                *pend = true;
                return Ok(cnt == Some(0));
            }
            if (listed || (*pend && cnt.is_some_and(|c| c != 0))) && !other_drives(m) {
                return Ok(false);
            }
            let msg = if !*pend {
                format!("the DEPBAR.LE SB{m} at {j} may be its group wait on a path where SB{n} is not met first")
            } else if cnt == Some(0) {
                format!("the full DEPBAR.LE SB{m} at {j} may wait it while pending past a counted DEPBAR.LE SB{n}")
            } else {
                format!("the DEPBAR.LE SB{m} at {j} may wait it while pending past a counted DEPBAR.LE SB{n}")
            };
            return Err(msg);
        }
        Ok(false)
    };

    let mut pend0 = false;
    let start_end = cfg.blocks[start_b].end_pc as usize;
    for j in (at + 1)..start_end {
        match step_row(j, &mut pend0) {
            Ok(true) => return None,
            Ok(false) => {}
            Err(msg) => return Some(msg),
        }
    }

    let check_unresolved_block = |b: usize| -> bool {
        let blk = &cfg.blocks[b];
        if blk.has_opaque_indirect {
            return true;
        }
        let lpc = blk.end_pc.saturating_sub(1);
        let linst = &insts[lpc as usize];
        if cfg.unresolved_branch_pcs.contains(&lpc)
            || cfg.unresolved_bsync_pcs.contains(&lpc)
            || cfg.unresolved_collective_pcs.contains(&lpc)
            || cfg.unauth_ret_pcs.contains(&lpc)
        {
            return true;
        }
        if linst.flow == FlowKind::Call
            && !matches!(linst.guard, Guard::Never)
            && !linst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
            && blk.succs.iter().all(|&(_, k)| k != EdgeKind::BranchTaken)
        {
            return true;
        }
        false
    };
    if check_unresolved_block(start_b) {
        return Some("the walk from it reaches an unresolved transfer before draining".into());
    }

    let nb = cfg.blocks.len();
    let mut visited = vec![[false; 2]; nb];
    let mut q = VecDeque::new();
    for &(succ, _) in &cfg.blocks[start_b].succs {
        let su = succ as usize;
        if !visited[su][pend0 as usize] {
            visited[su][pend0 as usize] = true;
            q.push_back((su, pend0));
        }
    }

    const FOLLOW_CAP: usize = 4096;
    let mut visits = 0usize;
    while let Some((b, mut pend)) = q.pop_front() {
        visits += 1;
        if visits > FOLLOW_CAP {
            return Some("the walk from it gives no verdict before it drains (visit cap)".into());
        }
        let blk = &cfg.blocks[b];
        let mut stopped = false;
        for j in (blk.start_pc as usize)..(blk.end_pc as usize) {
            match step_row(j, &mut pend) {
                Ok(true) => {
                    stopped = true;
                    break;
                }
                Ok(false) => {}
                Err(msg) => return Some(msg),
            }
        }
        if stopped {
            continue;
        }
        if check_unresolved_block(b) {
            return Some("the walk from it reaches an unresolved transfer before draining".into());
        }
        for &(succ, _) in &blk.succs {
            let su = succ as usize;
            if !visited[su][pend as usize] {
                visited[su][pend as usize] = true;
                q.push_back((su, pend));
            }
        }
    }
    None
}
