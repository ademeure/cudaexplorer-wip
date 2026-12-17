// Copyright (c) 2026 Aroun Demeure
//! Within-block mobility (regimes 1, 2) and in-place permutation regime-3 discharge prep.

use crate::bits::{format_unit, Bits524, CLASS_NAMES};
use crate::liveness::solve_backward_indexed;
use crate::rename::{
    rename_query_core, KernelView, RenameQueryOutput, RenameQueryParams,
};
use crate::webs::build_webs_data;

pub struct MobilityState {
    pub mem_cls: Vec<u8>,
    pub fence: Vec<bool>,
    pub eff_r: Vec<Bits524>,
    pub eff_w: Vec<Bits524>,
    pub relax_load_over_store: bool,
}

#[inline]
pub fn mem_ordered(a: u8, b: u8, relax: bool) -> bool {
    if a == 0 || b == 0 {
        return false;
    }
    if a == 1 && b == 1 {
        return false;
    }
    if relax && ((a == 1 && b == 2) || (a == 2 && b == 1)) {
        return false;
    }
    true
}

#[inline]
pub fn keeps_false_deps(v: &KernelView<'_>, a: usize, b: usize) -> bool {
    v.is_opaque(a) || v.is_opaque(b) || !v.is_kills(b)
}

pub fn blocking_edge(
    v: &KernelView<'_>,
    m: &MobilityState,
    a: usize,
    b: usize,
    regime: u8,
) -> Option<(u8, usize, bool)> {
    let opq = v.is_opaque(a) || v.is_opaque(b);
    let raw = m.eff_w[a].and(&m.eff_r[b]);
    if !raw.is_zero() {
        return Some((0, raw.first_set().unwrap(), opq));
    }
    if regime == 1 || keeps_false_deps(v, a, b) {
        let war = m.eff_r[a].and(&m.eff_w[b]);
        if !war.is_zero() {
            return Some((1, war.first_set().unwrap(), opq));
        }
        let waw = m.eff_w[a].and(&m.eff_w[b]);
        if !waw.is_zero() {
            return Some((2, waw.first_set().unwrap(), opq));
        }
    }
    if mem_ordered(m.mem_cls[a], m.mem_cls[b], m.relax_load_over_store) {
        return Some((3, 0, false));
    }
    None
}

pub fn dropped_edges(
    v: &KernelView<'_>,
    m: &MobilityState,
    a: usize,
    b: usize,
) -> Vec<(u8, Bits524)> {
    if keeps_false_deps(v, a, b) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let war = m.eff_r[a].and(&m.eff_w[b]);
    if !war.is_zero() {
        out.push((1, war));
    }
    let waw = m.eff_w[a].and(&m.eff_w[b]);
    if !waw.is_zero() {
        out.push((2, waw));
    }
    out
}

pub enum ScanStop {
    SelfFence,
    Fence { slots: usize, inst: usize },
    Edge {
        slots: usize,
        inst: usize,
        kind: u8,
        unit: usize,
        opaque: bool,
        moved_mem: u8,
        blocker_mem: u8,
    },
    BlockBoundary { slots: usize, block: usize },
}

pub fn scan_12(
    v: &KernelView<'_>,
    m: &MobilityState,
    i: usize,
    regime: u8,
    up: bool,
) -> ScanStop {
    let b = v.cfg.block_of[i];
    let (s, e) = v.cfg.blocks[b];
    if m.fence[i] {
        return ScanStop::SelfFence;
    }
    let mut k = 0usize;
    if up {
        for j in (s..i).rev() {
            if m.fence[j] {
                return ScanStop::Fence { slots: k, inst: j };
            }
            if let Some((kind, unit, opq)) = blocking_edge(v, m, j, i, regime) {
                return ScanStop::Edge {
                    slots: k,
                    inst: j,
                    kind,
                    unit,
                    opaque: opq,
                    moved_mem: m.mem_cls[i],
                    blocker_mem: m.mem_cls[j],
                };
            }
            k += 1;
        }
    } else {
        for j in (i + 1)..e {
            if m.fence[j] {
                return ScanStop::Fence { slots: k, inst: j };
            }
            if let Some((kind, unit, opq)) = blocking_edge(v, m, i, j, regime) {
                return ScanStop::Edge {
                    slots: k,
                    inst: j,
                    kind,
                    unit,
                    opaque: opq,
                    moved_mem: m.mem_cls[i],
                    blocker_mem: m.mem_cls[j],
                };
            }
            k += 1;
        }
    }
    ScanStop::BlockBoundary { slots: k, block: b }
}

pub fn encode_scan_stop(stop: &ScanStop) -> Vec<u64> {
    match *stop {
        ScanStop::SelfFence => vec![0, 0],
        ScanStop::Fence { slots, inst } => vec![1, slots as u64, inst as u64],
        ScanStop::Edge {
            slots,
            inst,
            kind,
            unit,
            opaque,
            moved_mem,
            blocker_mem,
        } => vec![
            2,
            slots as u64,
            inst as u64,
            kind as u64,
            unit as u64,
            u64::from(opaque),
            moved_mem as u64,
            blocker_mem as u64,
        ],
        ScanStop::BlockBoundary { slots, block } => vec![3, slots as u64, block as u64],
    }
}

fn sorted_intersect(a: &[usize], b: &[usize]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

fn edge_candidates(
    v: &KernelView<'_>,
    i: usize,
    j: usize,
    up: bool,
    kind: u8,
    unit: usize,
) -> Vec<(usize, usize)> {
    let (prim, fb) = if up {
        (
            (i, v.owner_of(i, unit, true)),
            (j, v.owner_of(j, unit, kind != 1)),
        )
    } else if kind == 1 {
        ((j, v.owner_of(j, unit, true)), (i, v.owner_of(i, unit, false)))
    } else {
        ((i, v.owner_of(i, unit, true)), (j, v.owner_of(j, unit, true)))
    };
    let mut out = Vec::with_capacity(2);
    if let Some(rg) = prim.1 {
        out.push((prim.0, rg));
    }
    if let Some(rg) = fb.1 {
        out.push((fb.0, rg));
    }
    out
}

pub struct DischargeConfig {
    pub i: usize,
    pub up: bool,
    pub k: usize,
    pub mode_simple: bool,
    pub max_r_allowed: isize,
    pub ur_max_allowed: isize,
    pub assume_unknown_noncontrol: bool,
    pub has_unknown_control_roots: bool,
    pub unresolved: bool,
    pub callret_qualifies: bool,
    pub callret_f: Bits524,
}

struct ChosenPlan {
    inst: usize,
    reg_global: usize,
    cls: u8,
    target_base: u16,
    delta: isize,
    web_ids: Vec<usize>,
    edges: Vec<(usize, u8, usize)>, // (j, kind, unit)
    orig_q: RenameQueryOutput,
    reord_q: RenameQueryOutput,
}

pub fn discharge_prep(
    orig: &KernelView<'_>,
    m: &MobilityState,
    orig_gen_idx: &[u32],
    orig_kill_idx: &[u32],
    orig_orig_kill_idx: &[u32],
    cfg_d: &DischargeConfig,
) -> Result<(Vec<u64>, Vec<u8>), String> {
    let n = orig.n;
    if cfg_d.i >= n
        || cfg_d.k == 0
        || (cfg_d.up && cfg_d.k > cfg_d.i)
        || (!cfg_d.up && cfg_d.i + cfg_d.k >= n)
    {
        return Err("bound: discharge_prep target out of range".to_string());
    }
    let to = if cfg_d.up {
        cfg_d.i - cfg_d.k
    } else {
        cfg_d.i + cfg_d.k
    };
    let mut seq: Vec<usize> = Vec::with_capacity(n);
    for x in 0..n {
        if x != cfg_d.i {
            seq.push(x);
        }
    }
    seq.insert(to, cfg_d.i);
    let mut perm = vec![0usize; n];
    for (new_idx, &old_idx) in seq.iter().enumerate() {
        perm[old_idx] = new_idx;
    }

    let mut p_reads = Vec::with_capacity(n);
    let mut p_writes = Vec::with_capacity(n);
    let mut p_gen = Vec::with_capacity(n);
    let mut p_kill = Vec::with_capacity(n);
    let mut p_orig_kill = Vec::with_capacity(n);
    let mut p_flags = Vec::with_capacity(n);
    let mut p_barrier = Vec::with_capacity(n);
    let mut p_poison = Vec::with_capacity(n);
    for &old in &seq {
        p_reads.push(orig.reads_idx[old]);
        p_writes.push(orig.writes_idx[old]);
        p_gen.push(orig_gen_idx[old]);
        p_kill.push(orig_kill_idx[old]);
        p_orig_kill.push(orig_orig_kill_idx[old]);
        let fl = orig.inst_flags[old];
        p_flags.push(fl);
        p_barrier.push((fl & 1) != 0);
        p_poison.push((fl & 2) != 0);
    }

    let reord_live = if cfg_d.unresolved {
        crate::liveness::LivenessState::all_ones(n, orig.cfg.nb)
    } else {
        solve_backward_indexed(n, orig.cfg, orig.table, &p_gen, &p_kill)
            .ok_or_else(|| "bound: permuted backward liveness did not converge".to_string())?
    };
    let reord_webs = build_webs_data(
        n,
        orig.cfg,
        orig.table,
        &p_reads,
        &p_writes,
        &p_orig_kill,
        &p_barrier,
        &p_poison,
    )?;

    // Build permuted CSR/owner views over `seq`
    let mut p_reg_off = Vec::with_capacity(n + 1);
    let mut p_regs_map: Vec<usize> = Vec::new();
    let mut p_owner_r_off = Vec::with_capacity(n + 1);
    let mut p_owner_r: Vec<(u16, u16)> = Vec::new();
    let mut p_owner_w_off = Vec::with_capacity(n + 1);
    let mut p_owner_w: Vec<(u16, u16)> = Vec::new();
    p_reg_off.push(0);
    p_owner_r_off.push(0);
    p_owner_w_off.push(0);
    for &old in &seq {
        let rs = orig.reg_off[old] as usize;
        let re = orig.reg_off[old + 1] as usize;
        p_regs_map.extend(rs..re);
        p_reg_off.push(p_regs_map.len() as u32);
        let ors = orig.owner_r_off[old] as usize;
        let ore = orig.owner_r_off[old + 1] as usize;
        p_owner_r.extend_from_slice(&orig.owner_r[ors..ore]);
        p_owner_r_off.push(p_owner_r.len() as u32);
        let ows = orig.owner_w_off[old] as usize;
        let owe = orig.owner_w_off[old + 1] as usize;
        p_owner_w.extend_from_slice(&orig.owner_w[ows..owe]);
        p_owner_w_off.push(p_owner_w.len() as u32);
    }
    let p_regs: Vec<crate::rename::RegAttrData> = p_regs_map
        .iter()
        .map(|&g| {
            let r = &orig.regs[g];
            crate::rename::RegAttrData {
                kind: r.kind,
                base: r.base,
                width: r.width,
                align: r.align,
                name_off: r.name_off,
                name_len: r.name_len,
                r_off: r.r_off,
                r_len: r.r_len,
                w_off: r.w_off,
                w_len: r.w_len,
            }
        })
        .collect();

    let reord_view = KernelView {
        n,
        table: orig.table,
        reads_idx: &p_reads,
        writes_idx: &p_writes,
        inst_flags: &p_flags,
        reg_off: &p_reg_off,
        regs: &p_regs,
        reg_names: orig.reg_names,
        unit_pool: orig.unit_pool,
        owner_r_off: &p_owner_r_off,
        owner_r: &p_owner_r,
        owner_w_off: &p_owner_w_off,
        owner_w: &p_owner_w,
        cfg: orig.cfg,
        liveness: &reord_live,
        webs: &reord_webs,
        batch: None,
    };

    let mut crossed: Vec<usize> = (1..=cfg_d.k)
        .map(|t| if cfg_d.up { cfg_d.i - t } else { cfg_d.i + t })
        .collect();
    let mut window = crossed.clone();
    window.push(cfg_d.i);
    window.sort_unstable();
    window.dedup();

    let mut dropped: Vec<(usize, u8, Bits524)> = Vec::new();
    for &j in &crossed {
        let (a, b) = if cfg_d.up { (j, cfg_d.i) } else { (cfg_d.i, j) };
        for (kind, mask) in dropped_edges(orig, m, a, b) {
            dropped.push((j, kind, mask));
        }
    }
    let _ = &mut crossed;

    let mut chosen: Vec<ChosenPlan> = Vec::new();
    let mut placed: Vec<(Vec<usize>, Bits524)> = Vec::new();

    for (j, kind, mask) in dropped {
        let mut unit_list = Vec::new();
        mask.for_each_set(|u| unit_list.push(u));
        for unit in unit_list {
            let cands = edge_candidates(orig, cfg_d.i, j, cfg_d.up, kind, unit);
            let mut resolved = false;
            let mut whys: Vec<String> = Vec::new();
            for (inst, rg) in cands {
                if let Some(pos) = chosen.iter().position(|c| c.inst == inst && c.reg_global == rg) {
                    chosen[pos].edges.push((j, kind, unit));
                    resolved = true;
                    break;
                }
                let rname = orig.reg_name(rg);
                let q1 = rename_query_core(
                    orig,
                    &RenameQueryParams {
                        inst_idx: inst as isize,
                        reg_name: rname.as_bytes(),
                        to: None,
                        use_batch: false,
                        exclude_webs: &[],
                        mode_simple: cfg_d.mode_simple,
                        max_r_allowed: cfg_d.max_r_allowed,
                        ur_max_allowed: cfg_d.ur_max_allowed,
                        assume_unknown_noncontrol: cfg_d.assume_unknown_noncontrol,
                        has_unknown_control_roots: cfg_d.has_unknown_control_roots,
                        unresolved: cfg_d.unresolved,
                        callret_qualifies: cfg_d.callret_qualifies,
                        callret_f: cfg_d.callret_f,
                    },
                );
                let Some(ref w1) = q1.web else {
                    whys.push(format!("{}:{}:{}", inst, rname, q1.reasons.join(",")));
                    continue;
                };
                if q1.reasons.iter().any(|&r| r == "barrier_instruction" || r == "opaque_instruction") {
                    let bad: Vec<&str> = q1
                        .reasons
                        .iter()
                        .copied()
                        .filter(|&r| r == "barrier_instruction" || r == "opaque_instruction")
                        .collect();
                    whys.push(format!("{}:{}:{}", inst, rname, bad.join(",")));
                    continue;
                }
                if q1.refused {
                    whys.push(format!("{}:{}:pinned:{}", inst, rname, q1.reasons.join(",")));
                    continue;
                }
                let q2 = rename_query_core(
                    &reord_view,
                    &RenameQueryParams {
                        inst_idx: perm[inst] as isize,
                        reg_name: rname.as_bytes(),
                        to: None,
                        use_batch: false,
                        exclude_webs: &[],
                        mode_simple: cfg_d.mode_simple,
                        max_r_allowed: cfg_d.max_r_allowed,
                        ur_max_allowed: cfg_d.ur_max_allowed,
                        assume_unknown_noncontrol: cfg_d.assume_unknown_noncontrol,
                        has_unknown_control_roots: cfg_d.has_unknown_control_roots,
                        unresolved: cfg_d.unresolved,
                        callret_qualifies: cfg_d.callret_qualifies,
                        callret_f: cfg_d.callret_f,
                    },
                );
                if q2.refused {
                    whys.push(format!("{}:{}:post_move:{}", inst, rname, q2.reasons.join(",")));
                    continue;
                }
                let mut occ_rows: Vec<usize> = w1.occs.iter().map(|&(row, _)| row).collect();
                occ_rows.sort_unstable();
                occ_rows.dedup();
                let mut avoid = Bits524::ZERO;
                for &row in &window {
                    if occ_rows.binary_search(&row).is_err() {
                        avoid.or_assign(&m.eff_r[row]);
                        avoid.or_assign(&m.eff_w[row]);
                    }
                }
                let mut region: Vec<usize> = Vec::new();
                for &wid in &w1.ids {
                    orig.webs.live.for_each_run(wid, |a, b| region.extend(a..=b));
                }
                for &(d, _u) in &w1.defs {
                    region.push(d);
                }
                region.extend_from_slice(&window);
                region.sort_unstable();
                region.dedup();

                let mut w_mask = Bits524::ZERO;
                for &u in &w1.units {
                    w_mask.set(u);
                }
                let cur_base = orig.regs[rg].base;
                let mut picked: Option<(u16, isize, Bits524)> = None;
                for &tb in &q1.target_bases {
                    if !q2.target_bases.contains(&tb) {
                        continue;
                    }
                    let delta = (tb as isize) - (cur_base as isize);
                    let shifted = w_mask.shift_signed(delta);
                    if shifted.intersects(&avoid) {
                        continue;
                    }
                    if placed
                        .iter()
                        .any(|(or, om)| shifted.intersects(om) && sorted_intersect(&region, or))
                    {
                        continue;
                    }
                    picked = Some((tb, delta, shifted));
                    break;
                }
                let Some((tb, delta, shifted)) = picked else {
                    whys.push(format!("{}:{}:no_union_legal_target", inst, rname));
                    continue;
                };
                let wids = w1.ids.clone();
                placed.push((region, shifted));
                chosen.push(ChosenPlan {
                    inst,
                    reg_global: rg,
                    cls: q1.cls,
                    target_base: tb,
                    delta,
                    web_ids: wids,
                    edges: vec![(j, kind, unit)],
                    orig_q: q1,
                    reord_q: q2,
                });
                resolved = true;
                break;
            }
            if !resolved {
                whys.sort();
                // Encode failure: status = 1 (undischarged edge)
                let mut out_u64 = vec![1u64, j as u64, kind as u64, unit as u64, whys.len() as u64];
                let mut out_u8 = Vec::new();
                for w in &whys {
                    out_u64.push(out_u8.len() as u64);
                    out_u64.push(w.len() as u64);
                    out_u8.extend_from_slice(w.as_bytes());
                }
                return Ok((out_u64, out_u8));
            }
        }
    }

    // Compose rewrites in sorted (inst, reg_name) order
    chosen.sort_by(|a, b| {
        a.inst
            .cmp(&b.inst)
            .then_with(|| orig.reg_name(a.reg_global).cmp(orig.reg_name(b.reg_global)))
    });

    let mut per_inst: Vec<(usize, Vec<(usize, u16, isize)>)> = Vec::new();
    for plan in &chosen {
        let Some(ref w) = plan.orig_q.web else {
            continue;
        };
        for &(jj, rg) in &w.occs {
            let nb = (orig.regs[rg].base as isize + plan.delta) as u16;
            if let Some(entry) = per_inst.iter_mut().find(|e| e.0 == jj) {
                if let Some(&(_, prev_nb, prev_d)) = entry.1.iter().find(|&&(prg, _, _)| prg == rg) {
                    if prev_nb != nb || prev_d != plan.delta {
                        let msg = format!("compose_conflict:{}:{}", jj, orig.reg_name(rg));
                        return Ok((vec![2u64, 1u64, 0u64, msg.len() as u64], msg.into_bytes()));
                    }
                } else {
                    entry.1.push((rg, nb, plan.delta));
                }
            } else {
                per_inst.push((jj, vec![(rg, nb, plan.delta)]));
            }
        }
    }
    per_inst.sort_by_key(|e| e.0);

    // Encode status = 0 (structurally discharged plan):
    // [0]: 0
    // [1]: n_chosen
    // [2]: n_per_inst (composed)
    // [3]: n_deltas0_checks (for orig and reord closed_loop_ok parity)
    let mut out_u64 = vec![0u64, chosen.len() as u64, per_inst.len() as u64, 0u64];
    let mut out_u8 = Vec::new();

    for plan in &chosen {
        let rname = orig.reg_name(plan.reg_global);
        let tname = format!("{}{}", CLASS_NAMES[plan.cls as usize], plan.target_base);
        out_u64.push(plan.inst as u64);
        out_u64.push(out_u8.len() as u64);
        out_u64.push(rname.len() as u64);
        out_u8.extend_from_slice(rname.as_bytes());
        out_u64.push(out_u8.len() as u64);
        out_u64.push(tname.len() as u64);
        out_u8.extend_from_slice(tname.as_bytes());
        out_u64.push(plan.web_ids.len() as u64);
        out_u64.extend(plan.web_ids.iter().map(|&w| w as u64));
        out_u64.push(plan.edges.len() as u64);
        for &(ej, ek, eu) in &plan.edges {
            out_u64.push(ej as u64);
            out_u64.push(ek as u64);
            out_u64.push(eu as u64);
        }
    }

    let push_rw = |v: &KernelView<'_>,
                   out_jj: usize,
                   pairs: &[(usize, u16, isize)],
                   u64v: &mut Vec<u64>,
                   u8v: &mut Vec<u8>| {
        u64v.push(out_jj as u64);
        u64v.push(pairs.len() as u64);
        for &(rg, nb, _delta) in pairs {
            let r = &v.regs[rg];
            let no = r.name_off as usize;
            let nl = r.name_len as usize;
            let new_name = format!("{}{}", CLASS_NAMES[r.kind as usize], nb);
            u64v.push(u8v.len() as u64);
            u64v.push(nl as u64);
            u8v.extend_from_slice(&v.reg_names[no..no + nl]);
            u64v.push(u8v.len() as u64);
            u64v.push(new_name.len() as u64);
            u8v.extend_from_slice(new_name.as_bytes());
            let ru = v.reg_read_units(rg);
            let wu = v.reg_write_units(rg);
            u64v.push(ru.len() as u64);
            u64v.push(wu.len() as u64);
            u64v.extend(ru.iter().map(|&u| u as u64));
            u64v.extend(wu.iter().map(|&u| u as u64));
        }
    };

    for (jj, pairs) in &per_inst {
        push_rw(orig, *jj, pairs, &mut out_u64, &mut out_u8);
    }

    // Collect orig_q and reord_q deltas[0] closed_loop checks so Python verifies them too
    let mut n_checks = 0u64;
    for plan in &chosen {
        for (jj, pairs) in &plan.orig_q.rewrites {
            let p3: Vec<(usize, u16, isize)> = pairs.iter().map(|&(rg, nb)| (rg, nb, plan.orig_q.delta)).collect();
            push_rw(orig, *jj, &p3, &mut out_u64, &mut out_u8);
            n_checks += 1;
        }
        for (jj, pairs) in &plan.reord_q.rewrites {
            let orig_jj = seq[*jj];
            let p3: Vec<(usize, u16, isize)> = pairs.iter().map(|&(rg, nb)| (rg, nb, plan.reord_q.delta)).collect();
            push_rw(&reord_view, orig_jj, &p3, &mut out_u64, &mut out_u8);
            n_checks += 1;
        }
    }
    out_u64[3] = n_checks;
    let _ = format_unit;
    Ok((out_u64, out_u8))
}
