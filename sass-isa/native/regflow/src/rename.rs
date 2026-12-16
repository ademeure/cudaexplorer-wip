// Copyright (c) 2026 Aroun Demeure
//! Batch sparse-table interference masks, web closures, and structural rename queries.

use crate::bits::{
    class_of, format_unit, Bits524, Distinct, CLASS_BASE, CLASS_NAMES, CLASS_SIZE, R1_UNIT, W524,
};
use crate::cfg::CfgData;
use crate::liveness::LivenessState;
use crate::webs::WebsState;

pub struct RegAttrData {
    pub kind: u8, // 0=R, 1=UR, 2=P, 3=UP
    pub base: u16,
    pub width: u16,
    pub align: u16,
    pub name_off: u32,
    pub name_len: u32,
    pub r_off: u32,
    pub r_len: u32,
    pub w_off: u32,
    pub w_len: u32,
}

pub struct BatchState {
    pub forb: Vec<Bits524>,
    pub bar: Vec<bool>,
    pub poi: Vec<bool>,
    pub qual_points: Vec<Vec<usize>>,
    pub web_unit_masks: Vec<Bits524>,
}

/// Read-only kernel view shared by resident `RegflowKernel` and in-place permuted kernels.
pub struct KernelView<'a> {
    pub n: usize,
    pub table: &'a [Bits524],
    pub reads_idx: &'a [u32],
    pub writes_idx: &'a [u32],
    pub inst_flags: &'a [u8], // bit 0:barrier, 1:poison, 2:kills, 3:opaque, 4:unknown, 5:exact
    pub reg_off: &'a [u32],
    pub regs: &'a [RegAttrData],
    pub reg_names: &'a [u8],
    pub unit_pool: &'a [u16],
    pub owner_r_off: &'a [u32],
    pub owner_r: &'a [(u16, u16)],
    pub owner_w_off: &'a [u32],
    pub owner_w: &'a [(u16, u16)],
    pub cfg: &'a CfgData,
    pub liveness: &'a LivenessState,
    pub webs: &'a WebsState,
    pub batch: Option<&'a BatchState>,
}

impl<'a> KernelView<'a> {
    #[inline]
    pub fn inst_reads(&self, i: usize) -> &Bits524 {
        &self.table[self.reads_idx[i] as usize]
    }

    #[inline]
    pub fn inst_writes(&self, i: usize) -> &Bits524 {
        &self.table[self.writes_idx[i] as usize]
    }

    #[inline]
    pub fn is_barrier(&self, i: usize) -> bool {
        (self.inst_flags[i] & 1) != 0
    }

    #[inline]
    pub fn is_poison(&self, i: usize) -> bool {
        (self.inst_flags[i] & 2) != 0
    }

    #[inline]
    pub fn is_kills(&self, i: usize) -> bool {
        (self.inst_flags[i] & 4) != 0
    }

    #[inline]
    pub fn is_opaque(&self, i: usize) -> bool {
        (self.inst_flags[i] & 8) != 0
    }

    #[inline]
    pub fn reg_name(&self, global_reg_idx: usize) -> &str {
        let r = &self.regs[global_reg_idx];
        let s = r.name_off as usize;
        let e = s + r.name_len as usize;
        unsafe { std::str::from_utf8_unchecked(&self.reg_names[s..e]) }
    }

    #[inline]
    pub fn find_reg(&self, i: usize, name: &[u8]) -> Option<usize> {
        let s = self.reg_off[i] as usize;
        let e = self.reg_off[i + 1] as usize;
        for g in s..e {
            let r = &self.regs[g];
            let no = r.name_off as usize;
            let nl = r.name_len as usize;
            if &self.reg_names[no..no + nl] == name {
                return Some(g);
            }
        }
        None
    }

    #[inline]
    pub fn reg_read_units(&self, g: usize) -> &[u16] {
        let r = &self.regs[g];
        let s = r.r_off as usize;
        &self.unit_pool[s..s + r.r_len as usize]
    }

    #[inline]
    pub fn reg_write_units(&self, g: usize) -> &[u16] {
        let r = &self.regs[g];
        let s = r.w_off as usize;
        &self.unit_pool[s..s + r.w_len as usize]
    }

    #[inline]
    pub fn owner_of(&self, i: usize, unit: usize, write: bool) -> Option<usize> {
        let (off, items) = if write {
            (&self.owner_w_off, &self.owner_w)
        } else {
            (&self.owner_r_off, &self.owner_r)
        };
        let sl = &items[off[i] as usize..off[i + 1] as usize];
        sl.binary_search_by_key(&(unit as u16), |&(u, _)| u)
            .ok()
            .map(|p| self.reg_off[i] as usize + sl[p].1 as usize)
    }
}

pub fn build_qual_points(v: &KernelView<'_>) -> Vec<Vec<usize>> {
    let nw = v.webs.webs.len();
    let mut qual = Vec::with_capacity(nw);
    for (k, w) in v.webs.webs.iter().enumerate() {
        let mut q = Vec::new();
        for &j in &w.uses {
            if w.defs.binary_search(&j).is_err()
                && !v.inst_writes(j).is_zero()
                && !v.webs.live.live_out(j, k, v.cfg)
            {
                q.push(j);
            }
        }
        q.dedup();
        qual.push(q);
    }
    qual
}

pub fn compute_batch_masks(v: &KernelView<'_>) -> BatchState {
    let n = v.n;
    let nw = v.webs.webs.len();
    let qual_points = build_qual_points(v);
    let web_unit_masks: Vec<Bits524> = v
        .webs
        .webs
        .iter()
        .map(|w| {
            let mut m = Bits524::ZERO;
            m.set(w.unit);
            m
        })
        .collect();

    if n == 0 {
        return BatchState {
            forb: vec![Bits524::ZERO; nw],
            bar: vec![false; nw],
            poi: vec![false; nw],
            qual_points,
            web_unit_masks,
        };
    }

    let mut contrib = Vec::with_capacity(n);
    let mut nbar = Vec::with_capacity(n + 1);
    let mut npoi = Vec::with_capacity(n + 1);
    nbar.push(0u32);
    npoi.push(0u32);
    let mut bc = 0u32;
    let mut pc = 0u32;
    for q in 0..n {
        contrib.push(v.liveness.live_in(q).or(v.inst_writes(q)));
        if v.is_barrier(q) {
            bc += 1;
        } else if v.is_poison(q) {
            pc += 1;
        }
        nbar.push(bc);
        npoi.push(pc);
    }

    let mut levels: Vec<Vec<Bits524>> = Vec::new();
    levels.push(contrib);
    let mut j = 1usize;
    while (1usize << j) <= n {
        let prev = &levels[j - 1];
        let half = 1usize << (j - 1);
        let len = n - (1usize << j) + 1;
        let mut cur = Vec::with_capacity(len);
        for q in 0..len {
            cur.push(prev[q].or(&prev[q + half]));
        }
        levels.push(cur);
        j += 1;
    }

    let seg_or = |a: usize, b: usize| -> Bits524 {
        let span = b - a + 1;
        let k = span.ilog2() as usize;
        let lv = &levels[k];
        lv[a].or(&lv[b - (1usize << k) + 1])
    };

    let mut forb = vec![Bits524::ZERO; nw];
    let mut bar = vec![false; nw];
    let mut poi = vec![false; nw];

    for k in 0..nw {
        let qs = &qual_points[k];
        v.webs.live.for_each_run(k, |a, b| {
            let s0 = qs.partition_point(|&q| q < a);
            let s1 = qs.partition_point(|&q| q <= b);
            if s0 < s1 {
                let mut prev = a;
                for &q in &qs[s0..s1] {
                    if prev < q {
                        forb[k].or_assign(&seg_or(prev, q - 1));
                    }
                    forb[k].or_assign(v.liveness.live_in(q));
                    prev = q + 1;
                }
                if prev <= b {
                    forb[k].or_assign(&seg_or(prev, b));
                }
            } else {
                forb[k].or_assign(&seg_or(a, b));
            }
            if nbar[b + 1] > nbar[a] {
                bar[k] = true;
            }
            if npoi[b + 1] > npoi[a] {
                poi[k] = true;
            }
        });
    }

    let contrib0 = &levels[0];
    for (k, w) in v.webs.webs.iter().enumerate() {
        for &d in &w.defs {
            forb[k].or_assign(&contrib0[d]);
            forb[k].or_assign(v.liveness.live_out(d));
            if v.is_barrier(d) {
                bar[k] = true;
            } else if v.is_poison(d) {
                poi[k] = true;
            }
        }
    }

    BatchState {
        forb,
        bar,
        poi,
        qual_points,
        web_unit_masks,
    }
}

pub fn encode_batch_masks(b: &BatchState) -> (Vec<u64>, Vec<u8>) {
    let nw = b.forb.len();
    let mut seen = Distinct::default();
    let mut out_u8 = Vec::with_capacity(nw * 6);
    for k in 0..nw {
        let id = seen.id(b.forb[k]);
        out_u8.extend_from_slice(&id.to_ne_bytes());
        out_u8.push(u8::from(b.bar[k]));
        out_u8.push(u8::from(b.poi[k]));
    }
    let mut out_u64 = Vec::with_capacity(2 + seen.words.len());
    out_u64.push(nw as u64);
    out_u64.push(seen.table.len() as u64);
    out_u64.extend_from_slice(&seen.words);
    (out_u64, out_u8)
}

#[derive(Clone)]
pub struct RenameWebInfo {
    pub ids: Vec<usize>,
    pub units: Vec<usize>,
    pub defs: Vec<(usize, usize)>,
    pub uses: Vec<(usize, usize)>,
    pub occs: Vec<(usize, usize)>, // (inst, global_reg_idx)
}

pub struct RenameQueryParams<'a> {
    pub inst_idx: isize,
    pub reg_name: &'a [u8],
    pub to: Option<&'a [u8]>,
    pub use_batch: bool,
    pub exclude_webs: &'a [usize],
    pub mode_simple: bool,
    pub max_r_allowed: isize,
    pub ur_max_allowed: isize,
    pub assume_unknown_noncontrol: bool,
    pub has_unknown_control_roots: bool,
    pub unresolved: bool,
    pub callret_qualifies: bool,
    pub callret_f: Bits524,
}

pub struct RenameQueryOutput {
    pub refused: bool,
    pub reasons: Vec<&'static str>,
    pub unknown_root_control_risk: bool,
    pub web: Option<RenameWebInfo>,
    pub cls: u8,
    pub qbase: u16,
    pub align: u16,
    pub target_bases: Vec<u16>,
    pub chosen_base: Option<u16>,
    pub delta: isize,
    /// Grouped by inst ascending: (inst_idx, [(global_reg_idx, new_base)]).
    pub rewrites: Vec<(usize, Vec<(usize, u16)>)>,
}

pub fn closure(v: &KernelView<'_>, i0: usize, reg0: usize) -> (Vec<(usize, usize)>, Vec<usize>, Vec<&'static str>) {
    let mut occs: Vec<(usize, usize)> = Vec::new();
    let mut occ_seen = Vec::<(usize, usize)>::new();
    let mut web_ids: Vec<usize> = Vec::new();
    let mut reasons: Vec<&'static str> = Vec::new();
    let mut has_bar_or_opq = false;

    let mut stack = vec![(i0, reg0)];
    while let Some((j, rg)) = stack.pop() {
        if occ_seen.contains(&(j, rg)) {
            continue;
        }
        occ_seen.push((j, rg));
        occs.push((j, rg));

        let mut new_webs = Vec::new();
        for &u in v.reg_write_units(rg) {
            if let Some(k) = v.webs.def_web(j, u as usize) {
                new_webs.push(k);
            }
        }
        for &u in v.reg_read_units(rg) {
            if let Some(k) = v.webs.use_web(j, u as usize) {
                new_webs.push(k);
            }
        }
        for k in new_webs {
            if web_ids.contains(&k) {
                continue;
            }
            web_ids.push(k);
            let w = &v.webs.webs[k];
            if w.has_entry && !reasons.contains(&"entry_web") {
                reasons.push("entry_web");
            }
            for &d in &w.defs {
                if let Some(owner) = v.owner_of(d, w.unit, true) {
                    stack.push((d, owner));
                } else {
                    let r = if v.is_barrier(d) {
                        "barrier_instruction"
                    } else {
                        "opaque_instruction"
                    };
                    if !reasons.contains(&r) {
                        reasons.push(r);
                    }
                    has_bar_or_opq = true;
                }
            }
            for &jj in &w.uses {
                if let Some(owner) = v.owner_of(jj, w.unit, false) {
                    stack.push((jj, owner));
                } else {
                    let r = if v.is_barrier(jj) {
                        "barrier_instruction"
                    } else {
                        "opaque_instruction"
                    };
                    if !reasons.contains(&r) {
                        reasons.push(r);
                    }
                    has_bar_or_opq = true;
                }
            }
        }
        if has_bar_or_opq {
            break;
        }
    }
    web_ids.sort_unstable();
    (occs, web_ids, reasons)
}

fn live_excl(
    unit_mask: Bits524,
    cur_live: &[u64],
    excl_mask: &[u64],
    webs: &[crate::webs::WebBuilt],
) -> Bits524 {
    let mut has_ex = false;
    for (&c, &e) in cur_live.iter().zip(excl_mask) {
        if (c & e) != 0 {
            has_ex = true;
            break;
        }
    }
    if !has_ex {
        return unit_mask;
    }
    let mut drop = Bits524::ZERO;
    for (wi, (&c, &e)) in cur_live.iter().zip(excl_mask).enumerate() {
        let mut m = c & e;
        while m != 0 {
            let k = (wi << 6) + m.trailing_zeros() as usize;
            drop.set(webs[k].unit);
            m &= m - 1;
        }
    }
    'outer: for (wi, (&c, &e)) in cur_live.iter().zip(excl_mask).enumerate() {
        let mut m = c & !e;
        while m != 0 {
            let k = (wi << 6) + m.trailing_zeros() as usize;
            let u = webs[k].unit;
            drop.0[u >> 6] &= !(1u64 << (u & 63));
            if drop.is_zero() {
                break 'outer;
            }
            m &= m - 1;
        }
    }
    unit_mask.and_not(&drop)
}

fn parse_reg_name(bytes: &[u8]) -> Option<(u8, usize)> {
    let (cls, rest) = if bytes.starts_with(b"UR") {
        (1u8, &bytes[2..])
    } else if bytes.starts_with(b"UP") {
        (3u8, &bytes[2..])
    } else if bytes.starts_with(b"R") {
        (0u8, &bytes[1..])
    } else if bytes.starts_with(b"P") {
        (2u8, &bytes[1..])
    } else {
        return None;
    };
    if rest.is_empty() || !rest.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let s = unsafe { std::str::from_utf8_unchecked(rest) };
    let val = s.parse::<usize>().ok()?;
    Some((cls, val))
}

pub fn rename_query_core(v: &KernelView<'_>, params: &RenameQueryParams<'_>) -> RenameQueryOutput {
    let empty_out = |reason: &'static str, unknown_risk: bool| RenameQueryOutput {
        refused: true,
        reasons: vec![reason],
        unknown_root_control_risk: unknown_risk,
        web: None,
        cls: 0,
        qbase: 0,
        align: 1,
        target_bases: Vec::new(),
        chosen_base: None,
        delta: 0,
        rewrites: Vec::new(),
    };

    if params.inst_idx < 0 || (params.inst_idx as usize) >= v.n {
        return empty_out("inst_out_of_range", false);
    }
    let inst_idx = params.inst_idx as usize;
    if v.is_barrier(inst_idx) {
        return empty_out("barrier_instruction", false);
    }
    if v.is_opaque(inst_idx) {
        return empty_out("opaque_instruction", false);
    }
    let Some(reg0) = v.find_reg(inst_idx, params.reg_name) else {
        return empty_out("register_not_in_instruction", false);
    };
    if params.unresolved {
        return empty_out("cfg_unresolved", false);
    }
    if params.has_unknown_control_roots && !params.assume_unknown_noncontrol {
        return empty_out("unknown_root_control_risk", true);
    }

    let (mut occs, web_ids, mut reasons) = closure(v, inst_idx, reg0);
    occs.sort_by(|&(j1, g1), &(j2, g2)| j1.cmp(&j2).then_with(|| v.reg_name(g1).cmp(v.reg_name(g2))));

    let mut units: Vec<usize> = web_ids.iter().map(|&k| v.webs.webs[k].unit).collect();
    units.sort_unstable();
    units.dedup();

    let mut def_insts: Vec<usize> = web_ids
        .iter()
        .flat_map(|&k| v.webs.webs[k].defs.iter().copied())
        .collect();
    def_insts.sort_unstable();
    def_insts.dedup();

    let mut defs_out: Vec<(usize, usize)> = web_ids
        .iter()
        .flat_map(|&k| {
            let u = v.webs.webs[k].unit;
            v.webs.webs[k].defs.iter().map(move |&d| (d, u))
        })
        .collect();
    // Python sorts defs by [d, name_of(u)] (string order on unit name)
    defs_out.sort_by(|&(d1, u1), &(d2, u2)| {
        d1.cmp(&d2).then_with(|| format_unit(u1).cmp(&format_unit(u2)))
    });

    let mut uses_out: Vec<(usize, usize)> = web_ids
        .iter()
        .flat_map(|&k| {
            let u = v.webs.webs[k].unit;
            v.webs.webs[k].uses.iter().map(move |&j| (j, u))
        })
        .collect();
    // Python sorts uses by (j, u) (integer order on unit)
    uses_out.sort_unstable();
    uses_out.dedup();

    let mut w_mask = Bits524::ZERO;
    let mut cls_seen = [false; 4];
    for &u in &units {
        w_mask.set(u);
        cls_seen[class_of(u)] = true;
    }
    let n_classes = cls_seen.iter().filter(|&&b| b).count();
    if n_classes > 1 && !reasons.contains(&"mixed_class") {
        reasons.push("mixed_class");
    }
    // Alphabetical min of {"R","UR","P","UP"}: "P"(2) < "R"(0) < "UP"(3) < "UR"(1)
    let cls = if cls_seen[2] {
        2
    } else if cls_seen[0] {
        0
    } else if cls_seen[3] {
        3
    } else {
        1
    };
    if cls == 0 && w_mask.test(R1_UNIT) && !reasons.contains(&"reserved_r1") {
        reasons.push("reserved_r1");
    }

    let cq = params.callret_qualifies;
    let cf = params.callret_f;
    let callret_relax = cq && !w_mask.intersects(&cf);
    let mut spanned = false;

    if web_ids.iter().any(|&k| v.webs.barrier_reach_flag[k]) {
        spanned = true;
        if !callret_relax && !reasons.contains(&"spans_call_ret") {
            reasons.push("spans_call_ret");
        }
    }
    if web_ids.iter().any(|&k| v.webs.poison_reach_flag[k]) && !reasons.contains(&"reaches_opaque") {
        reasons.push("reaches_opaque");
    }

    let mut s_rows: Vec<usize> = Vec::new();
    let batch_owned;
    let batch_ref = if params.use_batch {
        if let Some(b) = v.batch {
            Some(b)
        } else {
            batch_owned = compute_batch_masks(v);
            Some(&batch_owned)
        }
    } else {
        None
    };

    if let Some(b) = batch_ref {
        if web_ids.iter().any(|&k| b.bar[k]) {
            spanned = true;
            if !callret_relax && !reasons.contains(&"spans_call_ret") {
                reasons.push("spans_call_ret");
            }
        }
        if web_ids.iter().any(|&k| b.poi[k]) && !reasons.contains(&"spans_opaque") {
            reasons.push("spans_opaque");
        }
    } else {
        for &k in &web_ids {
            v.webs.live.for_each_run(k, |a, b| {
                s_rows.extend(a..=b);
            });
        }
        s_rows.extend_from_slice(&def_insts);
        s_rows.sort_unstable();
        s_rows.dedup();
        for &q in &s_rows {
            if v.is_barrier(q) {
                spanned = true;
                if !callret_relax && !reasons.contains(&"spans_call_ret") {
                    reasons.push("spans_call_ret");
                }
            } else if v.is_poison(q) && !reasons.contains(&"spans_opaque") {
                reasons.push("spans_opaque");
            }
        }
    }

    if params.mode_simple {
        let mut block0: Option<usize> = None;
        let mut cross_block = false;
        for j in occs.iter().map(|&(j, _)| j).chain(def_insts.iter().copied()) {
            let b = v.cfg.block_of[j];
            match block0 {
                None => block0 = Some(b),
                Some(b0) if b0 != b => {
                    cross_block = true;
                    break;
                }
                _ => {}
            }
        }
        if cross_block {
            if !reasons.contains(&"cross_block") {
                reasons.push("cross_block");
            }
        } else if let Some(b) = block0 {
            let (_s, e) = v.cfg.blocks[b];
            if web_ids.iter().any(|&k| v.webs.live.live_out(e - 1, k, v.cfg))
                && !reasons.contains(&"live_at_block_exit")
            {
                reasons.push("live_at_block_exit");
            }
        }
    }

    reasons.sort_unstable();
    let web_info = RenameWebInfo {
        ids: web_ids.clone(),
        units: units.clone(),
        defs: defs_out,
        uses: uses_out,
        occs: occs.clone(),
    };

    if !reasons.is_empty() {
        return RenameQueryOutput {
            refused: true,
            reasons,
            unknown_root_control_risk: false,
            web: Some(web_info),
            cls,
            qbase: v.regs[reg0].base,
            align: 1,
            target_bases: Vec::new(),
            chosen_base: None,
            delta: 0,
            rewrites: Vec::new(),
        };
    }

    let mut forb = Bits524::ZERO;
    forb.set(R1_UNIT);

    if let Some(b) = batch_ref {
        for &k in &web_ids {
            forb.or_assign(&b.forb[k]);
        }
    } else if params.exclude_webs.is_empty() {
        for &q in &s_rows {
            forb.or_assign(v.liveness.live_in(q));
        }
        for &d in &def_insts {
            forb.or_assign(v.liveness.live_out(d));
        }
        let qual_owned;
        let qual = if let Some(b) = v.batch {
            &b.qual_points
        } else {
            qual_owned = build_qual_points(v);
            &qual_owned
        };
        for &k in &web_ids {
            let skip = &qual[k];
            let w = &v.webs.webs[k];
            let mut sk: Vec<usize> = Vec::new();
            v.webs.live.for_each_run(k, |a, b| sk.extend(a..=b));
            sk.extend_from_slice(&w.defs);
            sk.sort_unstable();
            sk.dedup();
            for q in sk {
                if skip.binary_search(&q).is_err() {
                    forb.or_assign(v.inst_writes(q));
                }
            }
        }
    } else {
        let nw = v.webs.webs.len();
        let ww = (nw + 63) / 64;
        let mut excl_mask = vec![0u64; ww];
        for &k in params.exclude_webs {
            if k < nw && web_ids.binary_search(&k).is_err() {
                excl_mask[k >> 6] |= 1u64 << (k & 63);
            }
        }
        let has_excl = excl_mask.iter().any(|&w| w != 0);
        if !has_excl {
            for &q in &s_rows {
                forb.or_assign(v.liveness.live_in(q));
            }
            for &d in &def_insts {
                forb.or_assign(v.liveness.live_out(d));
            }
        } else {
            let mut max_row = s_rows.last().copied().unwrap_or(0);
            let mut out_next: Vec<usize> = Vec::new();
            let mut out_bend: Vec<(usize, usize)> = Vec::new(); // (d, block)
            for &d in &def_insts {
                let b = v.cfg.block_of[d];
                if d + 1 < v.cfg.blocks[b].1 {
                    out_next.push(d);
                    max_row = max_row.max(d + 1);
                } else {
                    out_bend.push((d, b));
                    max_row = max_row.max(d);
                }
            }
            let mut cur_live = vec![0u64; ww];
            let mut si = 0usize;
            let mut ni = 0usize;
            let mut bi = 0usize;
            for row in 0..=max_row {
                for &k in v.webs.live.row_flips(row) {
                    let ku = k as usize;
                    cur_live[ku >> 6] ^= 1u64 << (ku & 63);
                }
                if si < s_rows.len() && s_rows[si] == row {
                    forb.or_assign(&live_excl(*v.liveness.live_in(row), &cur_live, &excl_mask, &v.webs.webs));
                    si += 1;
                }
                while ni < out_next.len() && out_next[ni] + 1 == row {
                    let d = out_next[ni];
                    forb.or_assign(&live_excl(*v.liveness.live_out(d), &cur_live, &excl_mask, &v.webs.webs));
                    ni += 1;
                }
                while bi < out_bend.len() && out_bend[bi].0 == row {
                    let (d, b) = out_bend[bi];
                    let flips = v.webs.live.block_flips(b);
                    for &k in flips {
                        let ku = k as usize;
                        cur_live[ku >> 6] ^= 1u64 << (ku & 63);
                    }
                    forb.or_assign(&live_excl(*v.liveness.live_out(d), &cur_live, &excl_mask, &v.webs.webs));
                    for &k in flips {
                        let ku = k as usize;
                        cur_live[ku >> 6] ^= 1u64 << (ku & 63);
                    }
                    bi += 1;
                }
            }
        }

        let mut excl_def_bits: Vec<(usize, Bits524)> = Vec::new();
        let mut excl_map = crate::bits::FxMap::<usize, Bits524>::default();
        for &k in params.exclude_webs {
            if web_ids.binary_search(&k).is_ok() || k >= nw {
                continue;
            }
            let w = &v.webs.webs[k];
            for &d in &w.defs {
                excl_map.entry(d).or_insert(Bits524::ZERO).set(w.unit);
            }
        }
        let _ = &mut excl_def_bits;

        let qual_owned;
        let qual = if let Some(b) = v.batch {
            &b.qual_points
        } else {
            qual_owned = build_qual_points(v);
            &qual_owned
        };
        for &k in &web_ids {
            let skip = &qual[k];
            let w = &v.webs.webs[k];
            let mut sk: Vec<usize> = Vec::new();
            v.webs.live.for_each_run(k, |a, b| sk.extend(a..=b));
            sk.extend_from_slice(&w.defs);
            sk.sort_unstable();
            sk.dedup();
            for q in sk {
                if skip.binary_search(&q).is_err() {
                    let mut wbits = *v.inst_writes(q);
                    if let Some(ex) = excl_map.get(&q) {
                        wbits = wbits.and_not(ex);
                    }
                    forb.or_assign(&wbits);
                }
            }
        }
    }

    if callret_relax && spanned {
        forb.or_assign(&cf);
    }

    let base_off = CLASS_BASE[cls as usize];
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    for &u in &units {
        let loc = u - base_off;
        lo = lo.min(loc);
        hi = hi.max(loc);
    }
    let hi_allowed = match cls {
        0 => params.max_r_allowed.min((CLASS_SIZE[0] - 1) as isize),
        1 => params.ur_max_allowed,
        c => (CLASS_SIZE[c as usize] - 1) as isize,
    };
    let align = occs
        .iter()
        .map(|&(_j, rg)| v.regs[rg].align)
        .max()
        .unwrap_or(1)
        .max(1);
    let align_i = align as isize;
    let mut deltas = Vec::new();
    let d_lo = -(lo as isize);
    let d_hi = hi_allowed - (hi as isize);
    for d in d_lo..=d_hi {
        if d == 0 || d % align_i != 0 {
            continue;
        }
        let shifted = w_mask.shift_signed(d);
        if shifted.intersects(&forb) || shifted.intersects(&w_mask) {
            continue;
        }
        deltas.push(d);
    }

    let qbase = v.regs[reg0].base;
    let target_bases: Vec<u16> = deltas.iter().map(|&d| (qbase as isize + d) as u16).collect();

    let delta = if let Some(to_bytes) = params.to {
        let ok = parse_reg_name(to_bytes).and_then(|(tc, tnum)| {
            if tc != cls {
                return None;
            }
            let d = (tnum as isize) - (qbase as isize);
            if deltas.contains(&d) {
                Some(d)
            } else {
                None
            }
        });
        match ok {
            Some(d) => d,
            None => {
                return RenameQueryOutput {
                    refused: true,
                    reasons: vec!["target_not_eligible"],
                    unknown_root_control_risk: false,
                    web: Some(web_info),
                    cls,
                    qbase,
                    align,
                    target_bases,
                    chosen_base: None,
                    delta: 0,
                    rewrites: Vec::new(),
                };
            }
        }
    } else if let Some(&d0) = deltas.first() {
        d0
    } else {
        return RenameQueryOutput {
            refused: true,
            reasons: vec!["no_free_targets"],
            unknown_root_control_risk: false,
            web: Some(web_info),
            cls,
            qbase,
            align,
            target_bases,
            chosen_base: None,
            delta: 0,
            rewrites: Vec::new(),
        };
    };

    let chosen_base = Some((qbase as isize + delta) as u16);
    let mut rewrites: Vec<(usize, Vec<(usize, u16)>)> = Vec::new();
    for &(j, rg) in &occs {
        let nb = (v.regs[rg].base as isize + delta) as u16;
        if let Some(last) = rewrites.last_mut() {
            if last.0 == j {
                last.1.push((rg, nb));
                continue;
            }
        }
        rewrites.push((j, vec![(rg, nb)]));
    }

    RenameQueryOutput {
        refused: false,
        reasons: Vec::new(),
        unknown_root_control_risk: false,
        web: Some(web_info),
        cls,
        qbase,
        align,
        target_bases,
        chosen_base,
        delta,
        rewrites,
    }
}

pub fn encode_rename_query_into(
    v: &KernelView<'_>,
    out: &RenameQueryOutput,
    u64_out: &mut Vec<u64>,
    u8_out: &mut Vec<u8>,
) {
    u64_out.extend_from_slice(&[
        u64::from(out.refused),
        u64::from(out.unknown_root_control_risk),
        u64::from(out.web.is_some()),
        out.cls as u64,
        out.qbase as u64,
        out.align as u64,
        u64::from(out.chosen_base.is_some()),
        out.chosen_base.unwrap_or(0) as u64,
        (out.delta as i64) as u64,
        out.reasons.len() as u64,
        out.target_bases.len() as u64,
        out.rewrites.len() as u64,
    ]);
    for r in &out.reasons {
        u64_out.push(u8_out.len() as u64);
        u64_out.push(r.len() as u64);
        u8_out.extend_from_slice(r.as_bytes());
    }
    if let Some(ref w) = out.web {
        u64_out.extend_from_slice(&[
            w.ids.len() as u64,
            w.units.len() as u64,
            w.defs.len() as u64,
            w.uses.len() as u64,
            w.occs.len() as u64,
        ]);
        u64_out.extend(w.ids.iter().map(|&x| x as u64));
        u64_out.extend(w.units.iter().map(|&x| x as u64));
        for &(d, u) in &w.defs {
            u64_out.push(d as u64);
            u64_out.push(u as u64);
        }
        for &(j, u) in &w.uses {
            u64_out.push(j as u64);
            u64_out.push(u as u64);
        }
        for &(j, rg) in &w.occs {
            let r = &v.regs[rg];
            u64_out.push(j as u64);
            u64_out.push(r.kind as u64);
            u64_out.push(r.base as u64);
            let no = r.name_off as usize;
            let nl = r.name_len as usize;
            u64_out.push(u8_out.len() as u64);
            u64_out.push(nl as u64);
            u8_out.extend_from_slice(&v.reg_names[no..no + nl]);
        }
    }
    for &tb in &out.target_bases {
        u64_out.push(tb as u64);
    }
    for (j, pairs) in &out.rewrites {
        u64_out.push(*j as u64);
        u64_out.push(pairs.len() as u64);
        for &(rg, nb) in pairs {
            let r = &v.regs[rg];
            let no = r.name_off as usize;
            let nl = r.name_len as usize;
            let new_name = format!("{}{}", CLASS_NAMES[r.kind as usize], nb);
            u64_out.push(u8_out.len() as u64);
            u64_out.push(nl as u64);
            u8_out.extend_from_slice(&v.reg_names[no..no + nl]);
            u64_out.push(u8_out.len() as u64);
            u64_out.push(new_name.len() as u64);
            u8_out.extend_from_slice(new_name.as_bytes());
            let ru = v.reg_read_units(rg);
            let wu = v.reg_write_units(rg);
            u64_out.push(ru.len() as u64);
            u64_out.push(wu.len() as u64);
            u64_out.extend(ru.iter().map(|&u| u as u64));
            u64_out.extend(wu.iter().map(|&u| u as u64));
        }
    }
}

pub fn encode_rename_query(v: &KernelView<'_>, out: &RenameQueryOutput) -> (Vec<u64>, Vec<u8>) {
    let mut u64_out = Vec::new();
    let mut u8_out = Vec::new();
    encode_rename_query_into(v, out, &mut u64_out, &mut u8_out);
    let _ = W524;
    (u64_out, u8_out)
}

pub fn renames_all_prep(
    v: &KernelView<'_>,
    mode_simple: bool,
    max_r_allowed: isize,
    ur_max_allowed: isize,
    assume_unknown_noncontrol: bool,
    has_unknown_control_roots: bool,
    unresolved: bool,
    callret_qualifies: bool,
    callret_f: Bits524,
) -> (Vec<u64>, Vec<u8>) {
    let mut u64_out = vec![0u64];
    let mut u8_out = Vec::new();
    let mut count = 0u64;
    let mut regs_sorted: Vec<(u8, u16, usize)> = Vec::new();

    for i in 0..v.n {
        if v.is_barrier(i) || v.is_opaque(i) {
            if !v.inst_writes(i).is_zero() {
                // kind = 0: barrier/opaque stub (inst, is_barrier)
                u64_out.push(0);
                u64_out.push(i as u64);
                u64_out.push(u64::from(v.is_barrier(i)));
                count += 1;
            }
            continue;
        }
        let rs = v.reg_off[i] as usize;
        let re = v.reg_off[i + 1] as usize;
        regs_sorted.clear();
        for g in rs..re {
            let r = &v.regs[g];
            if r.w_len > 0 {
                regs_sorted.push((r.kind, r.base, g));
            }
        }
        regs_sorted.sort_unstable();
        for &(_, _, g) in &regs_sorted {
            let r = &v.regs[g];
            let no = r.name_off as usize;
            let nl = r.name_len as usize;
            let rbytes = &v.reg_names[no..no + nl];
            u64_out.push(1);
            u64_out.push(i as u64);
            u64_out.push(u8_out.len() as u64);
            u64_out.push(nl as u64);
            u8_out.extend_from_slice(rbytes);
            let out = rename_query_core(
                v,
                &RenameQueryParams {
                    inst_idx: i as isize,
                    reg_name: rbytes,
                    to: None,
                    use_batch: true,
                    exclude_webs: &[],
                    mode_simple,
                    max_r_allowed,
                    ur_max_allowed,
                    assume_unknown_noncontrol,
                    has_unknown_control_roots,
                    unresolved,
                    callret_qualifies,
                    callret_f,
                },
            );
            encode_rename_query_into(v, &out, &mut u64_out, &mut u8_out);
            count += 1;
        }
    }
    u64_out[0] = count;
    (u64_out, u8_out)
}
