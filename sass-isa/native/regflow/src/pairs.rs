// Copyright (c) 2026 Aroun Demeure
//! Joint register-window group solver (`pairs.solve_groups`).

use crate::bits::{bitsets, count, refuse, write_outputs, Bits524, CLASS_NAMES, W524};
use std::collections::BTreeMap;

struct MemberSpec {
    global_idx: usize,
    label: String,
    cls: u8,
    cur: usize,
    width: usize,
    pinned: bool,
    reasons: String,
    opts: Vec<usize>,
    units_mask: Bits524,
    ext_forbidden: Bits524,
    region: Vec<usize>,
    web_ids: Vec<usize>,
}

struct GroupSpec {
    label: String,
    align: usize,
    members: Vec<usize>, // indices into all_members
}

struct PreparedGroup {
    cls: u8,
    offs: Vec<usize>,
    cands: Vec<(usize, usize)>, // (moves, base)
    refusals: BTreeMap<String, Vec<String>>,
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

pub fn ffi_solve_groups(
    in_ptr: *const u64,
    in_len: usize,
    str_ptr: *const u8,
    str_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    let refuse_msg = |code: i32, why: &str| unsafe {
        refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
    };
    if in_ptr.is_null() || in_len < 2 {
        return refuse_msg(-1, "truncated solve_groups input");
    }
    let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
    let str_bytes = if str_len == 0 {
        &[][..]
    } else if str_ptr.is_null() {
        return refuse_msg(-1, "null string buffer");
    } else {
        unsafe { std::slice::from_raw_parts(str_ptr, str_len) }
    };
    let read_str = |off: u64, len: u64| -> Option<String> {
        let o = usize::try_from(off).ok()?;
        let l = usize::try_from(len).ok()?;
        let end = o.checked_add(l)?;
        if end > str_bytes.len() {
            return None;
        }
        std::str::from_utf8(&str_bytes[o..end]).ok().map(str::to_string)
    };

    let Some(n_groups) = count(inp[0], in_len) else {
        return refuse_msg(-1, "bad n_groups");
    };
    let Some(n_members) = count(inp[1], in_len) else {
        return refuse_msg(-1, "bad n_members");
    };

    let mut pos = 2usize;
    let mut groups = Vec::with_capacity(n_groups);
    let mut all_members = Vec::with_capacity(n_members);

    for _gi in 0..n_groups {
        if pos + 4 > in_len {
            return refuse_msg(-1, "truncated group header");
        }
        let Some(label) = read_str(inp[pos], inp[pos + 1]) else {
            return refuse_msg(-1, "bad group label");
        };
        let align = inp[pos + 2] as usize;
        let gm = inp[pos + 3] as usize;
        if align == 0 {
            return refuse_msg(1, "bound: zero group alignment");
        }
        pos += 4;
        let mut g_members = Vec::with_capacity(gm);
        for _ in 0..gm {
            if pos + 10 + 2 * W524 > in_len {
                return refuse_msg(-1, "truncated member header");
            }
            let Some(mlabel) = read_str(inp[pos], inp[pos + 1]) else {
                return refuse_msg(-1, "bad member label");
            };
            let cls = inp[pos + 2] as u8;
            if cls >= 4 {
                return refuse_msg(-1, "bad member class");
            }
            let cur = inp[pos + 3] as usize;
            let width = inp[pos + 4] as usize;
            let pinned = inp[pos + 5] != 0;
            let Some(reasons) = read_str(inp[pos + 6], inp[pos + 7]) else {
                return refuse_msg(-1, "bad member reasons");
            };
            let n_opts = inp[pos + 8] as usize;
            let n_reg = inp[pos + 9] as usize;
            let n_wids = inp[pos + 10] as usize;
            pos += 11;
            if pos + 2 * W524 + n_opts + n_reg + n_wids > in_len {
                return refuse_msg(-1, "truncated member payload");
            }
            let Some(masks) = bitsets(&inp[pos..pos + 2 * W524]) else {
                return refuse_msg(1, "bound: a bitset past 524 bits");
            };
            pos += 2 * W524;
            let mut opts: Vec<usize> = inp[pos..pos + n_opts].iter().map(|&x| x as usize).collect();
            opts.sort_unstable();
            opts.dedup();
            pos += n_opts;
            let mut region: Vec<usize> = inp[pos..pos + n_reg].iter().map(|&x| x as usize).collect();
            region.sort_unstable();
            region.dedup();
            pos += n_reg;
            let web_ids: Vec<usize> = inp[pos..pos + n_wids].iter().map(|&x| x as usize).collect();
            pos += n_wids;

            let m_idx = all_members.len();
            g_members.push(m_idx);
            all_members.push(MemberSpec {
                global_idx: m_idx,
                label: mlabel,
                cls,
                cur,
                width,
                pinned,
                reasons,
                opts,
                units_mask: masks[0],
                ext_forbidden: masks[1],
                region,
                web_ids,
            });
        }
        groups.push(GroupSpec {
            label,
            align,
            members: g_members,
        });
    }
    if pos != in_len {
        return refuse_msg(-1, "solve_groups length mismatch");
    }

    // 1. Weld check
    let mut owner: BTreeMap<usize, usize> = BTreeMap::new();
    for g in &groups {
        for &mi in &g.members {
            let m = &all_members[mi];
            for &k in &m.web_ids {
                if let Some(&o_mi) = owner.get(&k) {
                    if o_mi != mi {
                        let detail = format!("{} and {} share web {}", all_members[o_mi].label, m.label, k);
                        let mut res_u8 = Vec::new();
                        let res_u64 = vec![2u64, res_u8.len() as u64, detail.len() as u64];
                        res_u8.extend_from_slice(detail.as_bytes());
                        unsafe {
                            write_outputs(res_u64, res_u8, out_u64, out_u64_len, out_u8, out_u8_len);
                        }
                        return 0;
                    }
                } else {
                    owner.insert(k, mi);
                }
            }
        }
    }

    // 2. Prepare groups
    let mut prepared: Vec<PreparedGroup> = Vec::with_capacity(n_groups);
    for g in &groups {
        if g.members.is_empty() {
            return refuse_msg(-1, "empty group");
        }
        let mut offs = Vec::with_capacity(g.members.len());
        let mut o = 0usize;
        for &mi in &g.members {
            offs.push(o);
            o += all_members[mi].width;
        }
        let cls = all_members[g.members[0]].cls;
        if g.members.iter().any(|&mi| all_members[mi].cls != cls) {
            let mut res_u8 = Vec::new();
            let res_u64 = vec![3u64, 0u64, g.label.len() as u64];
            res_u8.extend_from_slice(g.label.as_bytes());
            unsafe {
                write_outputs(res_u64, res_u8, out_u64, out_u64_len, out_u8, out_u8_len);
            }
            return 0;
        }
        let cls_name = CLASS_NAMES[cls as usize];
        let mut universe: Vec<usize> = Vec::new();
        for (&mi, &off) in g.members.iter().zip(&offs) {
            for &p in &all_members[mi].opts {
                if p >= off {
                    universe.push(p - off);
                }
            }
        }
        universe.sort_unstable();
        universe.dedup();

        let mut cands: Vec<(usize, usize)> = Vec::new();
        let mut refusals: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for base in universe {
            if base % g.align != 0 {
                continue;
            }
            let mut why = Vec::new();
            let mut moves = 0usize;
            for (&mi, &off) in g.members.iter().zip(&offs) {
                let m = &all_members[mi];
                let t = base + off;
                if t == m.cur {
                    continue;
                }
                if m.pinned {
                    why.push(format!(
                        "{}: pinned ({}), cannot move {}{}->{}{}",
                        m.label, m.reasons, cls_name, m.cur, cls_name, t
                    ));
                } else if m.opts.binary_search(&t).is_err() {
                    why.push(format!("{}: {}{} not in free set", m.label, cls_name, t));
                } else {
                    moves += 1;
                }
            }
            if why.is_empty() {
                cands.push((moves, base));
            } else {
                refusals.insert(format!("{}{}", cls_name, base), why);
            }
        }
        cands.sort_unstable();
        prepared.push(PreparedGroup {
            cls,
            offs,
            cands,
            refusals,
        });
    }

    // 3. Precompute pairwise region overlaps across all members
    let m_total = all_members.len();
    let mut region_overlap = vec![false; m_total * m_total];
    for a in 0..m_total {
        for b in a..m_total {
            let ov = sorted_intersect(&all_members[a].region, &all_members[b].region);
            region_overlap[a * m_total + b] = ov;
            region_overlap[b * m_total + a] = ov;
        }
    }

    // 4. Backtracking
    let mut order: Vec<usize> = (0..n_groups).collect();
    order.sort_by_key(|&x| (prepared[x].cands.len(), x));

    struct SolverCtx<'a> {
        groups: &'a [GroupSpec],
        all_members: &'a [MemberSpec],
        prepared: &'a [PreparedGroup],
        order: &'a [usize],
        region_overlap: &'a [bool],
        m_total: usize,
        placed: Vec<(usize, Bits524)>, // (member_idx, shifted_mask)
        chosen_base: Vec<usize>,
        deepest_depth: isize,
        deepest_gi: usize,
        deepest_why: BTreeMap<String, Vec<String>>,
    }

    impl SolverCtx<'_> {
        fn attempt(&mut self, pos: usize) -> bool {
            if pos == self.order.len() {
                return true;
            }
            let gi = self.order[pos];
            let pg = &self.prepared[gi];
            let g = &self.groups[gi];
            let cls_name = CLASS_NAMES[pg.cls as usize];
            let mut local: BTreeMap<String, Vec<String>> = BTreeMap::new();

            for &(_moves, base) in &pg.cands {
                let mut new_items: Vec<(usize, Bits524)> = Vec::with_capacity(g.members.len());
                let mut why: Vec<String> = Vec::new();
                for (&mi, &off) in g.members.iter().zip(&pg.offs) {
                    let m = &self.all_members[mi];
                    let delta = (base + off) as isize - m.cur as isize;
                    let sh = m.units_mask.shift_signed(delta);
                    if sh.intersects(&m.ext_forbidden) {
                        why.push(format!("{}: merge interval blocks {}{}", m.label, cls_name, base + off));
                        break;
                    }
                    let mut clash: Option<usize> = None;
                    for &(m2_idx, ref sh2) in self.placed.iter().chain(new_items.iter()) {
                        if self.region_overlap[mi * self.m_total + m2_idx] && sh.intersects(sh2) {
                            clash = Some(m2_idx);
                            break;
                        }
                    }
                    if let Some(m2_idx) = clash {
                        why.push(format!(
                            "{}: target overlaps {}",
                            m.label, self.all_members[m2_idx].label
                        ));
                        break;
                    }
                    new_items.push((mi, sh));
                }
                if !why.is_empty() {
                    local.insert(format!("{}{}", cls_name, base), why);
                    continue;
                }
                let prev_len = self.placed.len();
                self.placed.extend_from_slice(&new_items);
                self.chosen_base[gi] = base;
                if self.attempt(pos + 1) {
                    return true;
                }
                self.placed.truncate(prev_len);
            }
            if (pos as isize) > self.deepest_depth {
                self.deepest_depth = pos as isize;
                self.deepest_gi = gi;
                let mut merged = pg.refusals.clone();
                for (k, v) in local {
                    merged.entry(k).or_default().extend(v);
                }
                self.deepest_why = merged;
            }
            false
        }
    }

    let mut ctx = SolverCtx {
        groups: &groups,
        all_members: &all_members,
        prepared: &prepared,
        order: &order,
        region_overlap: &region_overlap,
        m_total,
        placed: Vec::with_capacity(m_total),
        chosen_base: vec![0; n_groups],
        deepest_depth: -1,
        deepest_gi: 0,
        deepest_why: BTreeMap::new(),
    };

    if ctx.attempt(0) {
        // status = 0: solved
        // [0]=0, [1]=n_groups, [2]=n_members, then bases[0..n_groups], placements[0..n_members]
        let mut res_u64 = Vec::with_capacity(3 + n_groups + m_total);
        res_u64.push(0);
        res_u64.push(n_groups as u64);
        res_u64.push(m_total as u64);
        for gi in 0..n_groups {
            res_u64.push(ctx.chosen_base[gi] as u64);
        }
        let mut placements = vec![0u64; m_total];
        for gi in 0..n_groups {
            let base = ctx.chosen_base[gi];
            for (&mi, &off) in groups[gi].members.iter().zip(&prepared[gi].offs) {
                placements[all_members[mi].global_idx] = (base + off) as u64;
            }
        }
        res_u64.extend_from_slice(&placements);
        unsafe {
            write_outputs(res_u64, Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
        }
        return 0;
    }

    // status = 1: no_free_window
    let mut res_u8 = Vec::new();
    let cand_count = ctx.deepest_why.len().min(40);
    let mut res_u64 = vec![1u64, ctx.deepest_gi as u64, cand_count as u64];
    for (k, vs) in ctx.deepest_why.into_iter().take(40) {
        res_u64.push(res_u8.len() as u64);
        res_u64.push(k.len() as u64);
        res_u8.extend_from_slice(k.as_bytes());
        res_u64.push(vs.len() as u64);
        for v in vs {
            res_u64.push(res_u8.len() as u64);
            res_u64.push(v.len() as u64);
            res_u8.extend_from_slice(v.as_bytes());
        }
    }
    unsafe {
        write_outputs(res_u64, res_u8, out_u64, out_u64_len, out_u8, out_u8_len);
    }
    0
}
