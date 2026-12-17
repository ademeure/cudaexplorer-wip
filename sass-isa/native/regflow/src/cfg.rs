// Copyright (c) 2026 Aroun Demeure
//! Control-flow graph representation and fast RPO/back-edge rederivation.

use crate::bits::{count, refuse, write_outputs};

pub struct CfgData {
    pub n: usize,
    pub nb: usize,
    pub blocks: Vec<(usize, usize)>,
    pub block_of: Vec<usize>,
    pub rpo: Vec<usize>,
    pub entries: Vec<bool>,
    pub pred: Vec<Vec<usize>>,
    pub succ: Vec<Vec<usize>>,
}

impl CfgData {
    pub fn build_block_of(n: usize, blocks: &[(usize, usize)]) -> Vec<usize> {
        let mut block_of = vec![0usize; n];
        for (b, &(s, e)) in blocks.iter().enumerate() {
            block_of[s..e].fill(b);
        }
        block_of
    }
}

/// Edge kinds in alphabetical order (matching Python tuple sorting).
/// 0="back", 1="br", 2="brft", 3="bsync", 4="call", 5="ft", 6="sync".
pub fn rpo_multi(nb: usize, edges: &[Vec<(usize, u8)>]) -> (Vec<usize>, Vec<usize>) {
    let mut seen = vec![false; nb];
    let mut order = Vec::with_capacity(nb);
    let mut used_roots = Vec::new();
    let mut post = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();

    for root in 0..nb {
        if seen[root] {
            continue;
        }
        used_roots.push(root);
        seen[root] = true;
        post.clear();
        stack.push((root, 0));
        while let Some(&mut (b, ref mut ei)) = stack.last_mut() {
            let outs = &edges[b];
            if *ei < outs.len() {
                let v = outs[*ei].0;
                *ei += 1;
                if !seen[v] {
                    seen[v] = true;
                    stack.push((v, 0));
                }
            } else {
                stack.pop();
                post.push(b);
            }
        }
        order.extend(post.iter().rev().copied());
    }
    (order, used_roots)
}

pub fn ffi_cfg_rederive(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    if in_ptr.is_null() || in_len < 1 {
        return unsafe { refuse(-1, "truncated cfg input", out_u64, out_u64_len, out_u8, out_u8_len) };
    }
    let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
    let Some(nb) = count(inp[0], in_len) else {
        return unsafe { refuse(-1, "bad nb", out_u64, out_u64_len, out_u8, out_u8_len) };
    };
    let off_pos = 1;
    if in_len < off_pos + nb + 1 {
        return unsafe { refuse(-1, "truncated cfg offsets", out_u64, out_u64_len, out_u8, out_u8_len) };
    }
    let off = &inp[off_pos..off_pos + nb + 1];
    let Some(m) = count(off[nb], in_len) else {
        return unsafe { refuse(-1, "bad cfg edge count", out_u64, out_u64_len, out_u8, out_u8_len) };
    };
    let tgt_pos = off_pos + nb + 1;
    let kind_pos = tgt_pos + m;
    if in_len != kind_pos + m {
        return unsafe { refuse(-1, "cfg length mismatch", out_u64, out_u64_len, out_u8, out_u8_len) };
    }
    let tgts = &inp[tgt_pos..kind_pos];
    let kinds = &inp[kind_pos..];

    let mut edges = Vec::with_capacity(nb);
    for b in 0..nb {
        let e0 = off[b] as usize;
        let e1 = off[b + 1] as usize;
        if e0 > e1 || e1 > m {
            return unsafe { refuse(-1, "bad cfg edge offsets", out_u64, out_u64_len, out_u8, out_u8_len) };
        }
        let mut list = Vec::with_capacity(e1 - e0);
        for idx in e0..e1 {
            let v = tgts[idx] as usize;
            let k = kinds[idx];
            if v >= nb || k > 6 {
                return unsafe { refuse(-1, "cfg edge out of range", out_u64, out_u64_len, out_u8, out_u8_len) };
            }
            list.push((v, k as u8));
        }
        edges.push(list);
    }

    let (rpo, entries) = rpo_multi(nb, &edges);
    let mut rpos = vec![0usize; nb];
    for (i, &b) in rpo.iter().enumerate() {
        rpos[b] = i;
    }

    let mut back: Vec<(usize, usize)> = Vec::new();
    let mut succ: Vec<Vec<(usize, u8)>> = Vec::with_capacity(nb);
    let mut pred: Vec<Vec<(usize, u8)>> = vec![Vec::new(); nb];
    for u in 0..nb {
        let mut outs: Vec<(usize, u8)> = Vec::with_capacity(edges[u].len());
        for &(v, k) in &edges[u] {
            let keff = if rpos[v] <= rpos[u] {
                back.push((u, v));
                0u8 // "back"
            } else {
                k
            };
            outs.push((v, keff));
        }
        outs.sort_unstable();
        outs.dedup();
        for &(v, k) in &outs {
            pred[v].push((u, k));
        }
        succ.push(outs);
    }
    for p in &mut pred {
        p.sort_unstable();
    }
    back.sort_unstable();
    back.dedup();

    let n_succ: usize = succ.iter().map(Vec::len).sum();
    let n_pred: usize = pred.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(
        3 + nb + entries.len() + 2 * back.len() + 2 * (nb + 1) + 2 * (n_succ + n_pred),
    );
    out.push(nb as u64);
    out.extend(rpo.iter().map(|&b| b as u64));
    out.push(entries.len() as u64);
    out.extend(entries.iter().map(|&b| b as u64));
    out.push(back.len() as u64);
    for &(u, v) in &back {
        out.push(u as u64);
        out.push(v as u64);
    }
    let mut acc = 0u64;
    out.push(0);
    for s in &succ {
        acc += s.len() as u64;
        out.push(acc);
    }
    for s in &succ {
        for &(v, k) in s {
            out.push(v as u64);
            out.push(k as u64);
        }
    }
    let mut pacc = 0u64;
    out.push(0);
    for p in &pred {
        pacc += p.len() as u64;
        out.push(pacc);
    }
    for p in &pred {
        for &(u, k) in p {
            out.push(u as u64);
            out.push(k as u64);
        }
    }

    unsafe {
        write_outputs(out, Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
    }
    0
}
