// Copyright (c) 2026 Aroun Demeure
//! Backward register liveness fixpoint and structural invariant checker.

use crate::bits::{
    bitsets, count, or_into, read_blocks, read_edges, refuse, write_outputs, Bits524, Distinct,
    MAX_FLIPS, W524,
};
use crate::cfg::CfgData;

#[derive(Clone)]
pub struct LivenessState {
    pub table: Vec<Bits524>,
    pub block_in_idx: Vec<u32>,
    pub block_out_idx: Vec<u32>,
    pub live_in_idx: Vec<u32>,
    pub live_out_idx: Vec<u32>,
}

impl LivenessState {
    #[inline]
    pub fn live_in(&self, i: usize) -> &Bits524 {
        &self.table[self.live_in_idx[i] as usize]
    }

    #[inline]
    pub fn live_out(&self, i: usize) -> &Bits524 {
        &self.table[self.live_out_idx[i] as usize]
    }

    pub fn all_ones(n: usize, nb: usize) -> Self {
        Self {
            table: vec![Bits524::ALL],
            block_in_idx: vec![0; nb],
            block_out_idx: vec![0; nb],
            live_in_idx: vec![0; n],
            live_out_idx: vec![0; n],
        }
    }
}

pub fn backward_fixpoint(
    rpo: &[usize],
    succ: &[Vec<usize>],
    generated: &[u64],
    killed: &[u64],
    w: usize,
) -> Option<(Vec<u64>, Vec<u64>)> {
    let nb = succ.len();
    let mut bin = vec![0u64; nb * w];
    let mut bout = vec![0u64; nb * w];
    let mut b_eval = vec![false; nb];
    let mut w_v = vec![0u64; w];
    let mut w_r = vec![0u64; w];
    for _ in 0..2 * nb + 8 {
        let mut changed = false;
        for &b in rpo.iter().rev() {
            w_v.fill(0);
            for &s in &succ[b] {
                if b_eval[s] {
                    or_into(&mut w_v, &bin[s * w..(s + 1) * w]);
                }
            }
            let (g, kb) = (&generated[b * w..(b + 1) * w], &killed[b * w..(b + 1) * w]);
            for j in 0..w {
                w_r[j] = (w_v[j] & !kb[j]) | g[j];
            }
            let bo = &mut bout[b * w..(b + 1) * w];
            let bi = &mut bin[b * w..(b + 1) * w];
            if !b_eval[b] || bo != w_v.as_slice() || bi != w_r.as_slice() {
                changed = true;
                bo.copy_from_slice(&w_v);
                bi.copy_from_slice(&w_r);
                b_eval[b] = true;
            }
        }
        if !changed {
            return Some((bin, bout));
        }
    }
    None
}

pub fn solve_backward_indexed(
    n: usize,
    cfg: &CfgData,
    table: &[Bits524],
    gen_idx: &[u32],
    kill_idx: &[u32],
) -> Option<LivenessState> {
    let nb = cfg.nb;
    let mut generated = Vec::with_capacity(nb * W524);
    let mut killed = Vec::with_capacity(nb * W524);
    for &(s, e) in &cfg.blocks {
        let (mut g, mut k) = (Bits524::ZERO, Bits524::ZERO);
        for i in (s..e).rev() {
            let gi = &table[gen_idx[i] as usize];
            let ki = &table[kill_idx[i] as usize];
            g = g.and_not(ki).or(gi);
            k = k.or(ki);
        }
        generated.extend_from_slice(&g.0);
        killed.extend_from_slice(&k.0);
    }
    let (bin, bout) = backward_fixpoint(&cfg.rpo, &cfg.succ, &generated, &killed, W524)?;
    drop((generated, killed));
    let at = |tbl: &[u64], b: usize| Bits524(tbl[b * W524..(b + 1) * W524].try_into().unwrap());

    let mut seen = Distinct::default();
    let mut block_in_idx = vec![0u32; nb];
    let mut block_out_idx = vec![0u32; nb];
    for b in 0..nb {
        block_in_idx[b] = seen.id(at(&bin, b));
        block_out_idx[b] = seen.id(at(&bout, b));
    }
    let mut live_in_idx = vec![0u32; n];
    let mut live_out_idx = vec![0u32; n];
    for (b, &(s, e)) in cfg.blocks.iter().enumerate() {
        let mut value = at(&bout, b);
        let mut id = seen.id(value);
        for i in (s..e).rev() {
            live_out_idx[i] = id;
            let gi = &table[gen_idx[i] as usize];
            let ki = &table[kill_idx[i] as usize];
            let next = value.and_not(ki).or(gi);
            if next != value {
                value = next;
                id = seen.id(value);
            }
            live_in_idx[i] = id;
        }
    }
    Some(LivenessState {
        table: seen.table,
        block_in_idx,
        block_out_idx,
        live_in_idx,
        live_out_idx,
    })
}

pub fn encode_liveness_answer(st: &LivenessState) -> (Vec<u64>, Vec<u8>) {
    let mut words = Vec::with_capacity(st.table.len() * W524);
    for b in &st.table {
        words.extend_from_slice(&b.0);
    }
    let nb = st.block_in_idx.len();
    let n = st.live_in_idx.len();
    let mut ids = Vec::with_capacity(4 * (2 * nb + 2 * n));
    for x in st
        .block_in_idx
        .iter()
        .chain(&st.block_out_idx)
        .chain(&st.live_in_idx)
        .chain(&st.live_out_idx)
    {
        ids.extend_from_slice(&x.to_ne_bytes());
    }
    (words, ids)
}

pub fn check_structural_indexed(
    blocks: &[(usize, usize)],
    succ: &[Vec<usize>],
    live: &LivenessState,
) -> Vec<(usize, Bits524)> {
    let mut out = Vec::new();
    for (b, &(s, e)) in blocks.iter().enumerate() {
        for i in s..e {
            let need = if i < e - 1 {
                *live.live_in(i + 1)
            } else {
                let mut acc = Bits524::ZERO;
                for &v in &succ[b] {
                    acc.or_assign(live.live_in(blocks[v].0));
                }
                acc
            };
            let miss = need.and_not(live.live_out(i));
            if !miss.is_zero() {
                out.push((i, miss));
            }
        }
    }
    out
}

pub fn encode_structural_answer(misses: &[(usize, Bits524)]) -> Vec<u64> {
    let mut out = Vec::with_capacity(1 + misses.len() * (1 + W524));
    out.push(misses.len() as u64);
    for &(i, ref miss) in misses {
        out.push(i as u64);
        out.extend_from_slice(&miss.0);
    }
    out
}

pub fn ffi_backward(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    let refuse = |code: i32, why: &str| unsafe {
        refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
    };
    if in_ptr.is_null() || in_len < 2 {
        return refuse(-1, "truncated input");
    }
    let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
    let (Some(n), Some(nb)) = (count(inp[0], in_len), count(inp[1], in_len)) else {
        return refuse(-1, "header counts past the input");
    };
    let (blocks, rpo) = match read_blocks(inp, 2, n, nb) {
        Ok(got) => got,
        Err(why) => return refuse(-1, why),
    };
    let (succ, gen_pos) = match read_edges(inp, 2 + 3 * nb, nb) {
        Ok(got) => got,
        Err(why) => return refuse(-1, why),
    };
    let kill_pos = gen_pos + n;
    let table_pos = kill_pos + n;
    if in_len < table_pos || (in_len - table_pos) % W524 != 0 {
        return refuse(-1, "backward length mismatch");
    }
    let n_distinct = ((in_len - table_pos) / W524) as u64;
    if inp[gen_pos..table_pos].iter().any(|&x| x >= n_distinct) {
        return refuse(-1, "a row's bitset index past the distinct bitsets");
    }
    if n.max(nb) > MAX_FLIPS {
        return refuse(1, "bound: more rows or blocks than the answer's u32s count");
    }
    let Some(table) = bitsets(&inp[table_pos..]) else {
        return refuse(1, "bound: a bitset past 524 bits");
    };
    let cfg = CfgData {
        n,
        nb,
        block_of: CfgData::build_block_of(n, &blocks),
        blocks,
        rpo,
        entries: vec![false; nb],
        pred: Vec::new(),
        succ,
    };
    let gen_idx: Vec<u32> = inp[gen_pos..kill_pos].iter().map(|&x| x as u32).collect();
    let kill_idx: Vec<u32> = inp[kill_pos..table_pos].iter().map(|&x| x as u32).collect();
    match solve_backward_indexed(n, &cfg, &table, &gen_idx, &kill_idx) {
        Some(st) => {
            let (sets, ids) = encode_liveness_answer(&st);
            unsafe {
                write_outputs(sets, ids, out_u64, out_u64_len, out_u8, out_u8_len);
            }
            0
        }
        None => refuse(1, "bound: the backward liveness did not converge"),
    }
}

pub fn ffi_check_structural(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    let refuse = |code: i32, why: &str| unsafe {
        refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
    };
    if in_ptr.is_null() || in_len < 2 {
        return refuse(-1, "truncated input");
    }
    let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
    let (Some(n), Some(nb)) = (count(inp[0], in_len), count(inp[1], in_len)) else {
        return refuse(-1, "header counts past the input");
    };
    if n == 0 {
        unsafe {
            write_outputs(vec![0u64], Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
        }
        return 0;
    }
    let (blocks, _rpo) = match read_blocks(inp, 2, n, nb) {
        Ok(got) => got,
        Err(why) => return refuse(-1, why),
    };
    let (succ, li_pos) = match read_edges(inp, 2 + 3 * nb, nb) {
        Ok(got) => got,
        Err(why) => return refuse(-1, why),
    };
    let lo_pos = li_pos + n;
    let table_pos = lo_pos + n;
    if in_len < table_pos || (in_len - table_pos) % W524 != 0 {
        return refuse(-1, "check_structural length mismatch");
    }
    let n_distinct = ((in_len - table_pos) / W524) as u64;
    if inp[li_pos..table_pos].iter().any(|&x| x >= n_distinct) {
        return refuse(-1, "a row's bitset index past the distinct bitsets");
    }
    let Some(table) = bitsets(&inp[table_pos..]) else {
        return refuse(1, "bound: a bitset past 524 bits");
    };
    let live = LivenessState {
        table,
        block_in_idx: Vec::new(),
        block_out_idx: Vec::new(),
        live_in_idx: inp[li_pos..lo_pos].iter().map(|&x| x as u32).collect(),
        live_out_idx: inp[lo_pos..table_pos].iter().map(|&x| x as u32).collect(),
    };
    let misses = check_structural_indexed(&blocks, &succ, &live);
    let out = encode_structural_answer(&misses);
    unsafe {
        write_outputs(out, Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::Rows;

    #[test]
    fn test_backward_over_a_loop_and_the_top_units() {
        let bits = |units: &[usize]| {
            let mut b = Bits524::ZERO;
            units.iter().for_each(|&u| b.set(u));
            b
        };
        let table = [bits(&[]), bits(&[254]), bits(&[523]), bits(&[254, 523])];
        let cfg = CfgData {
            n: 3,
            nb: 2,
            blocks: vec![(0, 1), (1, 3)],
            block_of: vec![0, 1, 1],
            rpo: vec![0, 1],
            entries: vec![true, false],
            pred: vec![vec![], vec![0, 1]],
            succ: vec![vec![1], vec![1]],
        };
        let gen_idx = [0u32, 1, 2];
        let kill_idx = [3u32, 0, 1];
        let st = solve_backward_indexed(3, &cfg, &table, &gen_idx, &kill_idx).unwrap();
        let _r = Rows { table: &st.table, index: &[] };
        let want: [&[usize]; 10] = [
            &[],
            &[254, 523],
            &[254, 523],
            &[254, 523],
            &[],
            &[254, 523],
            &[523],
            &[254, 523],
            &[523],
            &[254, 523],
        ];
        let mut got = Vec::new();
        got.extend(st.block_in_idx.iter().copied());
        got.extend(st.block_out_idx.iter().copied());
        got.extend(st.live_in_idx.iter().copied());
        got.extend(st.live_out_idx.iter().copied());
        assert_eq!(got.len(), want.len());
        for (at, units) in want.iter().enumerate() {
            assert_eq!(st.table[got[at] as usize], bits(units), "answer {}", at);
        }
        assert_eq!(st.table.len(), 3);
    }
}
