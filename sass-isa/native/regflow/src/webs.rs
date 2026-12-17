// Copyright (c) 2026 Aroun Demeure
//! Per-unit reaching definitions, union-find webs, and flip-encoded web liveness.

use crate::bits::{
    bitsets, count, dense, or_into, read_blocks, read_edges, refuse, rows_in, uf_find, uf_union,
    write_outputs, Bits, Bits524, PerRow, MAX_DENSE_WORDS, MAX_FLIPS, N_UNITS, W524,
};
use crate::cfg::CfgData;
use crate::liveness::backward_fixpoint;

pub struct WebBuilt {
    pub unit: usize,
    pub has_entry: bool,
    pub defs: Vec<usize>,
    pub uses: Vec<usize>,
    pub fences: Vec<usize>,
}

pub struct WebLiveData {
    pub n: usize,
    pub nw: usize,
    pub nb: usize,
    pub by_row_at: Vec<u32>,
    pub by_row_items: Vec<u32>,
    pub by_web_at: Vec<u32>,
    pub by_web_items: Vec<u32>,
    pub by_block_at: Vec<u32>,
    pub by_block_items: Vec<u32>,
}

impl WebLiveData {
    #[inline]
    pub fn row_flips(&self, row: usize) -> &[u32] {
        &self.by_row_items[self.by_row_at[row] as usize..self.by_row_at[row + 1] as usize]
    }

    #[inline]
    pub fn web_rows(&self, web: usize) -> &[u32] {
        &self.by_web_items[self.by_web_at[web] as usize..self.by_web_at[web + 1] as usize]
    }

    #[inline]
    pub fn block_flips(&self, block: usize) -> &[u32] {
        &self.by_block_items[self.by_block_at[block] as usize..self.by_block_at[block + 1] as usize]
    }

    #[inline]
    pub fn live_in(&self, row: usize, web: usize) -> bool {
        let rows = self.web_rows(web);
        let cnt = rows.partition_point(|&r| (r as usize) <= row);
        (cnt & 1) == 1
    }

    #[inline]
    pub fn live_out(&self, row: usize, web: usize, cfg: &CfgData) -> bool {
        let b = cfg.block_of[row];
        if row + 1 < cfg.blocks[b].1 {
            self.live_in(row + 1, web)
        } else {
            let flips = self.block_flips(b);
            let flipped = flips.binary_search(&(web as u32)).is_ok();
            self.live_in(row, web) != flipped
        }
    }

    pub fn for_each_run(&self, web: usize, mut f: impl FnMut(usize, usize)) {
        let rows = self.web_rows(web);
        let mut j = 0usize;
        while j + 1 < rows.len() {
            f(rows[j] as usize, rows[j + 1] as usize - 1);
            j += 2;
        }
        if j < rows.len() {
            f(rows[j] as usize, self.n - 1);
        }
    }

    pub fn encode_bytes(&self) -> Vec<u8> {
        let total = self.by_row_at.len()
            + self.by_web_at.len()
            + self.by_block_at.len()
            + self.by_row_items.len()
            + self.by_web_items.len()
            + self.by_block_items.len();
        let mut out = Vec::with_capacity(4 * total);
        for slice in [
            &self.by_row_at[..],
            &self.by_web_at[..],
            &self.by_block_at[..],
            &self.by_row_items[..],
            &self.by_web_items[..],
            &self.by_block_items[..],
        ] {
            for &x in slice {
                out.extend_from_slice(&x.to_ne_bytes());
            }
        }
        out
    }
}

pub struct WebsState {
    pub webs: Vec<WebBuilt>,
    pub barrier_reach: Vec<usize>,
    pub poison_reach: Vec<usize>,
    pub barrier_reach_flag: Vec<bool>,
    pub poison_reach_flag: Vec<bool>,
    /// Per-instruction sorted (unit, web_id) for defs and uses.
    pub def_web_off: Vec<u32>,
    pub def_web_items: Vec<(u16, u32)>,
    pub use_web_off: Vec<u32>,
    pub use_web_items: Vec<(u16, u32)>,
    pub live: WebLiveData,
}

impl WebsState {
    #[inline]
    pub fn def_web(&self, inst: usize, unit: usize) -> Option<usize> {
        let sl = &self.def_web_items[self.def_web_off[inst] as usize..self.def_web_off[inst + 1] as usize];
        sl.binary_search_by_key(&(unit as u16), |&(u, _)| u)
            .ok()
            .map(|p| sl[p].1 as usize)
    }

    #[inline]
    pub fn use_web(&self, inst: usize, unit: usize) -> Option<usize> {
        let sl = &self.use_web_items[self.use_web_off[inst] as usize..self.use_web_off[inst + 1] as usize];
        sl.binary_search_by_key(&(unit as u16), |&(u, _)| u)
            .ok()
            .map(|p| sl[p].1 as usize)
    }
}

pub fn build_webs_data(
    n: usize,
    cfg: &CfgData,
    table: &[Bits524],
    reads_idx: &[u32],
    writes_idx: &[u32],
    kill_idx: &[u32],
    inst_barrier: &[bool],
    inst_poison: &[bool],
) -> Result<WebsState, String> {
    let nb = cfg.nb;
    if n == 0 {
        return Ok(WebsState {
            webs: Vec::new(),
            barrier_reach: Vec::new(),
            poison_reach: Vec::new(),
            barrier_reach_flag: Vec::new(),
            poison_reach_flag: Vec::new(),
            def_web_off: vec![0],
            def_web_items: Vec::new(),
            use_web_off: vec![0],
            use_web_items: Vec::new(),
            live: WebLiveData {
                n: 0,
                nw: 0,
                nb,
                by_row_at: vec![0],
                by_row_items: Vec::new(),
                by_web_at: vec![0],
                by_web_items: Vec::new(),
                by_block_at: vec![0; nb + 1],
                by_block_items: Vec::new(),
            },
        });
    }

    let mut reads_of: Vec<Vec<usize>> = vec![Vec::new(); N_UNITS];
    let mut defs_of: Vec<Vec<usize>> = vec![Vec::new(); N_UNITS];
    for i in 0..n {
        table[reads_idx[i] as usize].for_each_set(|u| reads_of[u].push(i));
        table[writes_idx[i] as usize].for_each_set(|u| defs_of[u].push(i));
    }
    let fence_rows: Vec<usize> = (0..n).filter(|&i| inst_barrier[i] || inst_poison[i]).collect();
    let most_defs = defs_of.iter().map(Vec::len).max().unwrap_or(0);
    let d_most = (most_defs + 1 + 63) / 64;
    if dense(2 * nb + 3, d_most).is_none() {
        return Err(format!(
            "too large: the reaching definitions of a unit with {} definitions in {} rows and {} blocks \
             take {} words, past the cap of {} words",
            most_defs,
            n,
            nb,
            (2 * nb + 3).saturating_mul(d_most),
            MAX_DENSE_WORDS
        ));
    }

    struct RawComp {
        min_j: i32,
        unit: usize,
        has_entry: bool,
        defs: Vec<usize>,
        uses: Vec<usize>,
        fences: Vec<usize>,
    }
    let mut comps: Vec<RawComp> = Vec::new();
    let mut local = vec![0usize; n];
    let mut in_b: Vec<u64> = Vec::new();
    let mut out_b: Vec<u64> = Vec::new();
    let mut eval = vec![false; nb];
    let mut block_has_write = vec![false; nb];
    let mut block_kills = vec![false; nb];
    let mut uf: Vec<i32> = Vec::new();
    let mut comp_of_root: Vec<usize> = Vec::new();
    let mut use_sites: Vec<(usize, usize)> = Vec::new();
    let mut fence_hits: Vec<(usize, usize)> = Vec::new();

    for u in 0..N_UNITS {
        let defs = &defs_of[u];
        let reads = &reads_of[u];
        if defs.is_empty() {
            if !reads.is_empty() {
                comps.push(RawComp {
                    min_j: -1,
                    unit: u,
                    has_entry: true,
                    defs: Vec::new(),
                    uses: reads.clone(),
                    fences: Vec::new(),
                });
            }
            continue;
        }
        let m = defs.len();
        let dw = (m + 1 + 63) / 64;
        block_has_write.fill(false);
        block_kills.fill(false);
        for (j, &i) in defs.iter().enumerate() {
            local[i] = j + 1;
            block_has_write[cfg.block_of[i]] = true;
            if table[kill_idx[i] as usize].test(u) {
                block_kills[cfg.block_of[i]] = true;
            }
        }

        in_b.clear();
        in_b.resize(nb * dw, 0);
        out_b.clear();
        out_b.resize(nb * dw, 0);
        eval.fill(false);
        let mut v_buf = vec![0u64; dw];
        let mut r_buf = vec![0u64; dw];
        let mut converged = false;
        for _ in 0..2 * nb + 8 {
            let mut changed = false;
            for &b in &cfg.rpo {
                v_buf.fill(0);
                let mut has_any = false;
                for &p in &cfg.pred[b] {
                    if eval[p] {
                        or_into(&mut v_buf, &out_b[p * dw..(p + 1) * dw]);
                        has_any = true;
                    }
                }
                if cfg.entries[b] || !has_any {
                    v_buf[0] |= 1;
                }
                let (s, e) = cfg.blocks[b];
                if block_kills[b] {
                    r_buf.fill(0);
                } else {
                    r_buf.copy_from_slice(&v_buf);
                }
                if block_has_write[b] {
                    for &i in rows_in(defs, s, e) {
                        if table[kill_idx[i] as usize].test(u) {
                            r_buf.fill(0);
                        }
                        r_buf[local[i] >> 6] |= 1u64 << (local[i] & 63);
                    }
                }
                let ib = &mut in_b[b * dw..(b + 1) * dw];
                let ob = &mut out_b[b * dw..(b + 1) * dw];
                if !eval[b] || ib != v_buf.as_slice() || ob != r_buf.as_slice() {
                    changed = true;
                    ib.copy_from_slice(&v_buf);
                    ob.copy_from_slice(&r_buf);
                    eval[b] = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err("bound: forward reaching-defs did not converge".to_string());
        }

        uf.clear();
        uf.resize(m + 1, -1);
        use_sites.clear();
        fence_hits.clear();
        let mut cur = vec![0u64; dw];
        for (b, &(s, e)) in cfg.blocks.iter().enumerate() {
            cur.copy_from_slice(&in_b[b * dw..(b + 1) * dw]);
            let (mut fs, mut rs, mut ds) = (
                rows_in(&fence_rows, s, e),
                rows_in(reads, s, e),
                rows_in(defs, s, e),
            );
            loop {
                let next = [fs.first(), rs.first(), ds.first()].into_iter().flatten().min().copied();
                let Some(i) = next else {
                    break;
                };
                if fs.first() == Some(&i) {
                    fs = &fs[1..];
                    Bits(&cur).for_each(|d| {
                        if d != 0 {
                            fence_hits.push((i, d));
                        }
                    });
                }
                if rs.first() == Some(&i) {
                    rs = &rs[1..];
                    let mut anchor: Option<usize> = None;
                    Bits(&cur).for_each(|d| {
                        if uf[d] < 0 {
                            uf[d] = d as i32;
                        }
                        match anchor {
                            None => anchor = Some(d),
                            Some(a) => uf_union(&mut uf, a, d),
                        }
                    });
                    let Some(a) = anchor else {
                        return Err("bound: read with empty reaching defs".to_string());
                    };
                    use_sites.push((i, a));
                }
                if ds.first() == Some(&i) {
                    ds = &ds[1..];
                    let id = local[i];
                    if uf[id] < 0 {
                        uf[id] = id as i32;
                    }
                    if table[kill_idx[i] as usize].test(u) {
                        cur.fill(0);
                    } else {
                        Bits(&cur).for_each(|d| {
                            if uf[d] < 0 {
                                uf[d] = d as i32;
                            }
                            uf_union(&mut uf, id, d);
                        });
                    }
                    cur[id >> 6] |= 1u64 << (id & 63);
                }
            }
        }

        comp_of_root.clear();
        comp_of_root.resize(m + 1, usize::MAX);
        for id in 0..=m {
            if uf[id] < 0 {
                continue;
            }
            let r = uf_find(&mut uf, id);
            if comp_of_root[r] == usize::MAX {
                comp_of_root[r] = comps.len();
                comps.push(RawComp {
                    min_j: if r == 0 { -1 } else { defs[r - 1] as i32 },
                    unit: u,
                    has_entry: r == 0,
                    defs: Vec::new(),
                    uses: Vec::new(),
                    fences: Vec::new(),
                });
            }
        }
        for &d in defs {
            let r = uf_find(&mut uf, local[d]);
            comps[comp_of_root[r]].defs.push(d);
        }
        for &(i, a) in &use_sites {
            let r = uf_find(&mut uf, a);
            comps[comp_of_root[r]].uses.push(i);
        }
        for &(f, d) in &fence_hits {
            if uf[d] >= 0 {
                let r = uf_find(&mut uf, d);
                comps[comp_of_root[r]].fences.push(f);
            }
        }
    }

    comps.sort_by_key(|c| (c.min_j, c.unit));
    let nw = comps.len();
    let w_words = (nw + 63) / 64;
    if dense(nb, w_words).is_none() || n.max(nw).max(nb) > MAX_FLIPS {
        return Err(format!(
            "too large: the web liveness of {} rows, {} blocks and {} webs takes {} words a table, \
             past the cap of {} words, or counts past {}",
            n,
            nb,
            nw,
            nb.saturating_mul(w_words),
            MAX_DENSE_WORDS,
            MAX_FLIPS
        ));
    }

    let mut webs = Vec::with_capacity(nw);
    let mut b_reach = Vec::new();
    let mut p_reach = Vec::new();
    let mut b_reach_flag = vec![false; nw];
    let mut p_reach_flag = vec![false; nw];

    let mut def_cnt = vec![0u32; n + 1];
    let mut use_cnt = vec![0u32; n + 1];
    for (k, mut c) in comps.into_iter().enumerate() {
        c.defs.sort_unstable();
        c.uses.sort_unstable();
        if c.fences.iter().any(|&f| inst_barrier[f]) {
            b_reach.push(k);
            b_reach_flag[k] = true;
        }
        if c.fences.iter().any(|&f| !inst_barrier[f]) {
            p_reach.push(k);
            p_reach_flag[k] = true;
        }
        for &d in &c.defs {
            def_cnt[d + 1] += 1;
        }
        for &u_row in &c.uses {
            use_cnt[u_row + 1] += 1;
        }
        webs.push(WebBuilt {
            unit: c.unit,
            has_entry: c.has_entry,
            defs: c.defs,
            uses: c.uses,
            fences: c.fences,
        });
    }

    for i in 0..n {
        def_cnt[i + 1] += def_cnt[i];
        use_cnt[i + 1] += use_cnt[i];
    }
    let mut def_fill = def_cnt.clone();
    let mut use_fill = use_cnt.clone();
    let mut def_web_items = vec![(0u16, 0u32); def_cnt[n] as usize];
    let mut use_web_items = vec![(0u16, 0u32); use_cnt[n] as usize];
    for (k, w) in webs.iter().enumerate() {
        let ku = k as u32;
        let uu = w.unit as u16;
        for &d in &w.defs {
            def_web_items[def_fill[d] as usize] = (uu, ku);
            def_fill[d] += 1;
        }
        for &u_row in &w.uses {
            use_web_items[use_fill[u_row] as usize] = (uu, ku);
            use_fill[u_row] += 1;
        }
    }
    for i in 0..n {
        def_web_items[def_cnt[i] as usize..def_cnt[i + 1] as usize].sort_unstable_by_key(|x| x.0);
        use_web_items[use_cnt[i] as usize..use_cnt[i + 1] as usize].sort_unstable_by_key(|x| x.0);
    }

    let live = web_liveness_data(n, cfg, table, kill_idx, &webs, w_words)?;

    Ok(WebsState {
        webs,
        barrier_reach: b_reach,
        poison_reach: p_reach,
        barrier_reach_flag: b_reach_flag,
        poison_reach_flag: p_reach_flag,
        def_web_off: def_cnt,
        def_web_items,
        use_web_off: use_cnt,
        use_web_items,
        live,
    })
}

fn web_liveness_data(
    n: usize,
    cfg: &CfgData,
    table: &[Bits524],
    kill_idx: &[u32],
    webs: &[WebBuilt],
    w_words: usize,
) -> Result<WebLiveData, String> {
    let nb = cfg.nb;
    let mut webs_of: Vec<Vec<usize>> = vec![Vec::new(); N_UNITS];
    let mut gen_pairs = Vec::new();
    for (k, w) in webs.iter().enumerate() {
        webs_of[w.unit].push(k);
        for &i in w.uses.iter().chain(&w.fences) {
            gen_pairs.push((i, k));
        }
        for &d in &w.defs {
            if !table[kill_idx[d] as usize].test(w.unit) {
                gen_pairs.push((d, k));
            }
        }
    }
    let gens = PerRow::new(n, &gen_pairs);
    drop(gen_pairs);
    let mut kill_pairs = Vec::new();
    for i in 0..n {
        Bits(&table[kill_idx[i] as usize].0).for_each(|u| {
            if !webs_of[u].is_empty() {
                kill_pairs.push((i, u));
            }
        });
    }
    let kills = PerRow::new(n, &kill_pairs);
    drop(kill_pairs);

    let mut masks: Vec<Option<(usize, Vec<u64>)>> = vec![None; N_UNITS];
    for (u, ks) in webs_of.iter().enumerate() {
        if let (Some(&first), Some(&last)) = (ks.first(), ks.last()) {
            let (lo, hi) = (first >> 6, (last >> 6) + 1);
            if ks.len() > hi - lo {
                let mut m = vec![0u64; hi - lo];
                for &k in ks {
                    m[(k >> 6) - lo] |= 1u64 << (k & 63);
                }
                masks[u] = Some((lo, m));
            }
        }
    }

    let clear = |value: &mut [u64], u: usize| match &masks[u] {
        Some((lo, m)) => {
            for (x, &mw) in value[*lo..*lo + m.len()].iter_mut().zip(m) {
                *x &= !mw;
            }
        }
        None => {
            for &k in &webs_of[u] {
                value[k >> 6] &= !(1u64 << (k & 63));
            }
        }
    };
    let set = |value: &mut [u64], u: usize| match &masks[u] {
        Some((lo, m)) => or_into(&mut value[*lo..*lo + m.len()], m),
        None => {
            for &k in &webs_of[u] {
                value[k >> 6] |= 1u64 << (k & 63);
            }
        }
    };
    let step = |value: &mut [u64], i: usize| {
        for &u in kills.of(i) {
            clear(value, u);
        }
        for &k in gens.of(i) {
            value[k >> 6] |= 1u64 << (k & 63);
        }
    };

    let mut generated = vec![0u64; nb * w_words];
    let mut killed = vec![0u64; nb * w_words];
    for (b, &(s, e)) in cfg.blocks.iter().enumerate() {
        let mut units = Bits524::ZERO;
        for i in (s..e).rev() {
            step(&mut generated[b * w_words..(b + 1) * w_words], i);
            for &u in kills.of(i) {
                units.set(u);
            }
        }
        Bits(&units.0).for_each(|u| set(&mut killed[b * w_words..(b + 1) * w_words], u));
    }

    let Some((bin, bout)) = backward_fixpoint(&cfg.rpo, &cfg.succ, &generated, &killed, w_words) else {
        return Err("bound: backward web liveness did not converge".to_string());
    };
    drop((generated, killed, bin));

    let mut row_flips: Vec<(usize, usize)> = Vec::new();
    let mut out_flips: Vec<(usize, usize)> = Vec::new();
    let mut value = vec![0u64; w_words];
    let mut before = vec![0u64; w_words];
    let mut row_before = vec![0u64; w_words];
    let mut last_row = vec![0u64; w_words];
    let differing = |a: &[u64], b: &[u64], list: usize, into: &mut Vec<(usize, usize)>| {
        for (wi, (&x, &y)) in a.iter().zip(b).enumerate() {
            let mut m = x ^ y;
            while m != 0 {
                into.push((list, (wi << 6) + m.trailing_zeros() as usize));
                m &= m - 1;
            }
        }
    };
    for (b, &(s, e)) in cfg.blocks.iter().enumerate() {
        if s == e {
            continue;
        }
        value.copy_from_slice(&bout[b * w_words..(b + 1) * w_words]);
        for i in (s..e).rev() {
            before.copy_from_slice(&value);
            step(&mut value, i);
            if i == e - 1 {
                differing(&value, &before, b, &mut out_flips);
                last_row.copy_from_slice(&value);
            } else {
                differing(&value, &before, i + 1, &mut row_flips);
            }
            if i == s {
                differing(&value, &row_before, s, &mut row_flips);
            }
            if row_flips.len() + out_flips.len() > MAX_FLIPS {
                return Err(format!(
                    "too large: the web liveness of {} rows and {} webs changes at more than {} places",
                    n,
                    webs.len(),
                    MAX_FLIPS
                ));
            }
        }
        std::mem::swap(&mut row_before, &mut last_row);
    }
    drop(bout);

    let by_row = PerRow::new(n, &row_flips);
    drop(row_flips);
    let mut web_rows = Vec::with_capacity(by_row.items.len());
    for i in 0..n {
        web_rows.extend(by_row.of(i).iter().map(|&k| (k, i)));
    }
    let by_web = PerRow::new(webs.len(), &web_rows);
    drop(web_rows);
    let by_block = PerRow::new(nb, &out_flips);

    Ok(WebLiveData {
        n,
        nw: webs.len(),
        nb,
        by_row_at: by_row.at.into_iter().map(|x| x as u32).collect(),
        by_row_items: by_row.items.into_iter().map(|x| x as u32).collect(),
        by_web_at: by_web.at.into_iter().map(|x| x as u32).collect(),
        by_web_items: by_web.items.into_iter().map(|x| x as u32).collect(),
        by_block_at: by_block.at.into_iter().map(|x| x as u32).collect(),
        by_block_items: by_block.items.into_iter().map(|x| x as u32).collect(),
    })
}

pub fn encode_webs_answer(ws: &WebsState) -> (Vec<u64>, Vec<u8>) {
    let nw = ws.webs.len();
    let n_defs: usize = ws.webs.iter().map(|w| w.defs.len()).sum();
    let n_uses: usize = ws.webs.iter().map(|w| w.uses.len()).sum();
    let mut out = Vec::with_capacity(5 + 4 * nw + n_defs + n_uses);
    out.extend_from_slice(&[
        nw as u64,
        n_defs as u64,
        n_uses as u64,
        ws.barrier_reach.len() as u64,
        ws.poison_reach.len() as u64,
    ]);
    for w in &ws.webs {
        out.extend_from_slice(&[
            w.unit as u64,
            u64::from(w.has_entry),
            w.defs.len() as u64,
            w.uses.len() as u64,
        ]);
    }
    for w in &ws.webs {
        out.extend(w.defs.iter().map(|&d| d as u64));
    }
    for w in &ws.webs {
        out.extend(w.uses.iter().map(|&j| j as u64));
    }
    out.extend(ws.barrier_reach.iter().chain(&ws.poison_reach).map(|&k| k as u64));
    (out, ws.live.encode_bytes())
}

pub fn ffi_webs(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    if in_ptr.is_null() || in_len < 2 {
        return unsafe { refuse(-1, "truncated input", out_u64, out_u64_len, out_u8, out_u8_len) };
    }
    let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
    let (Some(n), Some(nb)) = (count(inp[0], in_len), count(inp[1], in_len)) else {
        return unsafe { refuse(-1, "header counts past the input", out_u64, out_u64_len, out_u8, out_u8_len) };
    };
    if n == 0 {
        unsafe {
            write_outputs(vec![0u64; 5], vec![0u8; 4 * (nb + 3)], out_u64, out_u64_len, out_u8, out_u8_len);
        }
        return 0;
    }
    let blocks_pos = 2;
    let entries_pos = blocks_pos + 3 * nb;
    let pred_pos = entries_pos + nb;
    let (pred, succ_pos) = match read_edges(inp, pred_pos, nb) {
        Ok(got) => got,
        Err(why) => return unsafe { refuse(-1, why, out_u64, out_u64_len, out_u8, out_u8_len) },
    };
    let (succ, flags_pos) = match read_edges(inp, succ_pos, nb) {
        Ok(got) => got,
        Err(why) => return unsafe { refuse(-1, why, out_u64, out_u64_len, out_u8, out_u8_len) },
    };
    let reads_pos = flags_pos + n;
    let writes_pos = reads_pos + n;
    let kill_pos = writes_pos + n;
    let table_pos = kill_pos + n;
    if in_len < table_pos || (in_len - table_pos) % W524 != 0 {
        return unsafe { refuse(-1, "webs length mismatch", out_u64, out_u64_len, out_u8, out_u8_len) };
    }
    let n_distinct = ((in_len - table_pos) / W524) as u64;
    if inp[reads_pos..table_pos].iter().any(|&x| x >= n_distinct) {
        return unsafe {
            refuse(
                -1,
                "a row's bitset index past the distinct bitsets",
                out_u64,
                out_u64_len,
                out_u8,
                out_u8_len,
            )
        };
    }

    let (blocks, rpo) = match read_blocks(inp, blocks_pos, n, nb) {
        Ok(got) => got,
        Err(why) => return unsafe { refuse(-1, why, out_u64, out_u64_len, out_u8, out_u8_len) },
    };
    let entries: Vec<bool> = inp[entries_pos..pred_pos].iter().map(|&x| x != 0).collect();
    let flags = &inp[flags_pos..reads_pos];
    let inst_barrier: Vec<bool> = flags.iter().map(|&fl| (fl & 1) != 0).collect();
    let inst_poison: Vec<bool> = flags.iter().map(|&fl| (fl & 2) != 0).collect();
    let Some(table) = bitsets(&inp[table_pos..]) else {
        return unsafe { refuse(1, "bound: a bitset past 524 bits", out_u64, out_u64_len, out_u8, out_u8_len) };
    };
    let cfg = CfgData {
        n,
        nb,
        block_of: CfgData::build_block_of(n, &blocks),
        blocks,
        rpo,
        entries,
        pred,
        succ,
    };
    let reads_idx: Vec<u32> = inp[reads_pos..writes_pos].iter().map(|&x| x as u32).collect();
    let writes_idx: Vec<u32> = inp[writes_pos..kill_pos].iter().map(|&x| x as u32).collect();
    let kill_idx: Vec<u32> = inp[kill_pos..table_pos].iter().map(|&x| x as u32).collect();

    match build_webs_data(n, &cfg, &table, &reads_idx, &writes_idx, &kill_idx, &inst_barrier, &inst_poison) {
        Ok(ws) => {
            let (out, flips) = encode_webs_answer(&ws);
            unsafe {
                write_outputs(out, flips, out_u64, out_u64_len, out_u8, out_u8_len);
            }
            0
        }
        Err(why) => {
            let code = if why.starts_with("too large:") { 3 } else { 1 };
            unsafe { refuse(code, &why, out_u64, out_u64_len, out_u8, out_u8_len) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::dense;

    #[allow(clippy::type_complexity)]
    fn webs(
        n: usize,
        blocks: &[(usize, usize)],
        pred: &[Vec<usize>],
        succ: &[Vec<usize>],
        r: &[Bits524],
        w: &[Bits524],
        k: &[Bits524],
    ) -> (Vec<(u64, bool, Vec<u64>, Vec<u64>)>, Vec<Vec<u64>>, Vec<Vec<u64>>) {
        let nb = blocks.len();
        let rpo: Vec<usize> = (0..nb).collect();
        let mut entries = vec![false; nb];
        entries[0] = true;
        let no = vec![false; n];
        let table: Vec<Bits524> = r.iter().chain(w).chain(k).copied().collect();
        let r_idx: Vec<u32> = (0..n as u32).collect();
        let w_idx: Vec<u32> = (n as u32..2 * n as u32).collect();
        let k_idx: Vec<u32> = (2 * n as u32..3 * n as u32).collect();
        let cfg = CfgData {
            n,
            nb,
            block_of: CfgData::build_block_of(n, blocks),
            blocks: blocks.to_vec(),
            rpo,
            entries,
            pred: pred.to_vec(),
            succ: succ.to_vec(),
        };
        let ws = build_webs_data(n, &cfg, &table, &r_idx, &w_idx, &k_idx, &no, &no).unwrap();
        let (out, flips) = encode_webs_answer(&ws);
        let (nw, nd) = (out[0] as usize, out[1] as usize);
        let ww = (nw + 63) / 64;
        let (mut dp, mut up) = (5 + 4 * nw, 5 + 4 * nw + nd);
        let mut got = Vec::new();
        for x in 0..nw {
            let m = &out[5 + 4 * x..9 + 4 * x];
            got.push((
                m[0],
                m[1] == 1,
                out[dp..dp + m[2] as usize].to_vec(),
                out[up..up + m[3] as usize].to_vec(),
            ));
            dp += m[2] as usize;
            up += m[3] as usize;
        }
        let u32s: Vec<usize> = flips
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]) as usize)
            .collect();
        let (web_at, out_at) = (n + 1, n + nw + 2);
        let row_flips = out_at + nb + 1;
        let n_flips = u32s[n];
        let (web_rows, out_flips) = (row_flips + n_flips, row_flips + 2 * n_flips);
        assert_eq!(u32s.len(), out_flips + u32s[out_at + nb]);
        let flip = |row: &mut Vec<u64>, k: usize| row[k >> 6] ^= 1u64 << (k & 63);
        let mut wli: Vec<Vec<u64>> = Vec::with_capacity(n);
        let mut row = vec![0u64; ww];
        for i in 0..n {
            for &k in &u32s[row_flips + u32s[i]..row_flips + u32s[i + 1]] {
                flip(&mut row, k);
            }
            wli.push(row.clone());
        }
        for x in 0..nw {
            let rows_of = &u32s[web_rows + u32s[web_at + x]..web_rows + u32s[web_at + x + 1]];
            assert!(rows_of.windows(2).all(|p| p[0] < p[1]));
            for i in 0..n {
                let live = rows_of.iter().filter(|&&at| at <= i).count() & 1 == 1;
                assert_eq!(live, wli[i][x >> 6] >> (x & 63) & 1 == 1, "web {} at row {}", x, i);
            }
        }
        let mut wlo: Vec<Vec<u64>> = (0..n)
            .map(|i| if i + 1 < n { wli[i + 1].clone() } else { vec![0; ww] })
            .collect();
        for (b, &(s, e)) in blocks.iter().enumerate() {
            if e > s {
                wlo[e - 1] = wli[e - 1].clone();
                for &k in &u32s[out_flips + u32s[out_at + b]..out_flips + u32s[out_at + b + 1]] {
                    flip(&mut wlo[e - 1], k);
                }
            }
        }
        (got, wli, wlo)
    }

    #[test]
    fn test_webs_and_the_successor_graph() {
        let mut r = vec![Bits524::ZERO; 4];
        let mut w = vec![Bits524::ZERO; 4];
        w[0].set(2);
        w[1].set(6);
        r[2].set(2);
        w[2].set(4);
        let (ws, _wli, wlo) = webs(4, &[(0, 4)], &[vec![]], &[vec![]], &r, &w, &w);
        assert_eq!(ws.len(), 3);
        assert_eq!(ws[0], (2, false, vec![0], vec![2]));
        assert_eq!((wlo[0][0], wlo[2][0]), (1, 0));

        let r = [Bits524::ZERO, w[0]];
        let wk = [w[0], Bits524::ZERO];
        let (ws, _wli, wlo) = webs(2, &[(0, 1), (1, 2)], &[vec![], vec![]], &[vec![1], vec![]], &r, &wk, &wk);
        assert_eq!(ws.len(), 2);
        assert!(ws[0].1 && ws[0].3 == vec![1]);
        assert_ne!(wlo[0][0], 0);
    }

    #[test]
    fn test_webs_of_a_sparse_huge_chain_answer() {
        let n = 200_000usize;
        let blocks: Vec<(usize, usize)> = (0..n).map(|i| (i, i + 1)).collect();
        let pred: Vec<Vec<usize>> = (0..n).map(|b| if b == 0 { vec![] } else { vec![b - 1] }).collect();
        let succ: Vec<Vec<usize>> = (0..n).map(|b| if b + 1 < n { vec![b + 1] } else { vec![] }).collect();
        let z = vec![Bits524::ZERO; n];
        let mut w = vec![Bits524::ZERO; n];
        w[0].set(2);
        let (ws, wli, wlo) = webs(n, &blocks, &pred, &succ, &z, &w, &w);
        assert_eq!(ws, vec![(2, false, vec![0], vec![])]);
        assert!(wli.iter().chain(&wlo).all(|row| row == &vec![0]));
        assert!(dense(MAX_DENSE_WORDS, 1).is_some());
        assert!(dense(MAX_DENSE_WORDS, 2).is_none());
        assert!(dense(usize::MAX, 2).is_none());
    }
}
