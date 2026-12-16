// Copyright (c) 2026 Aroun Demeure
//! Per-unit forward reaching-definitions edge graph (`depcheck.reaching_edges`).

use crate::bits::{
    bitsets, count, dense, or_into, read_blocks, read_edges, refuse, rows_in, write_outputs, Bits,
    Bits524, MAX_DENSE_WORDS, N_UNITS, W524,
};
use crate::cfg::CfgData;

pub fn reaching_edges_core(
    n: usize,
    cfg: &CfgData,
    table: &[Bits524],
    reads_idx: &[u32],
    writes_idx: &[u32],
    kill_idx: &[u32],
) -> Result<Vec<u64>, String> {
    if n == 0 {
        return Ok(vec![0u64]);
    }
    let nb = cfg.nb;
    let mut reads_of: Vec<Vec<usize>> = vec![Vec::new(); N_UNITS];
    let mut defs_of: Vec<Vec<usize>> = vec![Vec::new(); N_UNITS];
    for i in 0..n {
        table[reads_idx[i] as usize].for_each_set(|u| reads_of[u].push(i));
        table[writes_idx[i] as usize].for_each_set(|u| defs_of[u].push(i));
    }
    let most_defs = defs_of.iter().map(Vec::len).max().unwrap_or(0);
    let d_most = (most_defs + 1 + 63) / 64;
    if dense(2 * nb + 3, d_most).is_none() {
        return Err(format!(
            "too large: reaching_edges with {} defs and {} blocks exceeds {}",
            most_defs, nb, MAX_DENSE_WORDS
        ));
    }

    let mut edges: Vec<u64> = Vec::new();
    let mut n_edges = 0u64;

    let mut local = vec![0usize; n];
    let mut in_b: Vec<u64> = Vec::new();
    let mut out_b: Vec<u64> = Vec::new();
    let mut eval = vec![false; nb];
    let mut block_has_write = vec![false; nb];
    let mut block_kills = vec![false; nb];

    for u in 0..N_UNITS {
        let defs = &defs_of[u];
        let reads = &reads_of[u];
        if defs.is_empty() {
            for &i in reads {
                edges.extend_from_slice(&[i as u64, u as u64, u64::MAX, 0]);
                n_edges += 1;
            }
            continue;
        }
        if reads.is_empty() && defs.iter().all(|&i| table[kill_idx[i] as usize].test(u)) {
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
            return Err("bound: forward reaching_edges did not converge".to_string());
        }

        let mut cur = vec![0u64; dw];
        for (b, &(s, e)) in cfg.blocks.iter().enumerate() {
            cur.copy_from_slice(&in_b[b * dw..(b + 1) * dw]);
            let (mut rs, mut ds) = (rows_in(reads, s, e), rows_in(defs, s, e));
            loop {
                let next = [rs.first(), ds.first()].into_iter().flatten().min().copied();
                let Some(i) = next else {
                    break;
                };
                if rs.first() == Some(&i) {
                    rs = &rs[1..];
                    Bits(&cur).for_each(|d| {
                        let def_row = if d == 0 { u64::MAX } else { defs[d - 1] as u64 };
                        edges.extend_from_slice(&[i as u64, u as u64, def_row, 0]);
                        n_edges += 1;
                    });
                }
                if ds.first() == Some(&i) {
                    ds = &ds[1..];
                    let id = local[i];
                    if table[kill_idx[i] as usize].test(u) {
                        cur.fill(0);
                    } else {
                        Bits(&cur).for_each(|d| {
                            let def_row = if d == 0 { u64::MAX } else { defs[d - 1] as u64 };
                            edges.extend_from_slice(&[i as u64, u as u64, def_row, 1]);
                            n_edges += 1;
                        });
                    }
                    cur[id >> 6] |= 1u64 << (id & 63);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(1 + edges.len());
    out.push(n_edges);
    out.extend_from_slice(&edges);
    Ok(out)
}

pub fn ffi_reaching_edges(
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
        return unsafe { refuse(-1, "header counts past input", out_u64, out_u64_len, out_u8, out_u8_len) };
    };
    if n == 0 {
        unsafe {
            write_outputs(vec![0u64], Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
        }
        return 0;
    }
    let (blocks, rpo) = match read_blocks(inp, 2, n, nb) {
        Ok(got) => got,
        Err(why) => return unsafe { refuse(-1, why, out_u64, out_u64_len, out_u8, out_u8_len) },
    };
    let entries_pos = 2 + 3 * nb;
    let pred_pos = entries_pos + nb;
    if in_len < pred_pos {
        return unsafe { refuse(-1, "truncated entries", out_u64, out_u64_len, out_u8, out_u8_len) };
    }
    let entries: Vec<bool> = inp[entries_pos..pred_pos].iter().map(|&x| x != 0).collect();
    let (pred, reads_pos) = match read_edges(inp, pred_pos, nb) {
        Ok(got) => got,
        Err(why) => return unsafe { refuse(-1, why, out_u64, out_u64_len, out_u8, out_u8_len) },
    };
    let writes_pos = reads_pos + n;
    let kill_pos = writes_pos + n;
    let table_pos = kill_pos + n;
    if in_len < table_pos || (in_len - table_pos) % W524 != 0 {
        return unsafe { refuse(-1, "reaching_edges length mismatch", out_u64, out_u64_len, out_u8, out_u8_len) };
    }
    let n_distinct = ((in_len - table_pos) / W524) as u64;
    if inp[reads_pos..table_pos].iter().any(|&x| x >= n_distinct) {
        return unsafe {
            refuse(
                -1,
                "a row's bitset index past distinct bitsets",
                out_u64,
                out_u64_len,
                out_u8,
                out_u8_len,
            )
        };
    }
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
        succ: Vec::new(),
    };
    let reads_idx: Vec<u32> = inp[reads_pos..writes_pos].iter().map(|&x| x as u32).collect();
    let writes_idx: Vec<u32> = inp[writes_pos..kill_pos].iter().map(|&x| x as u32).collect();
    let kill_idx: Vec<u32> = inp[kill_pos..table_pos].iter().map(|&x| x as u32).collect();
    match reaching_edges_core(n, &cfg, &table, &reads_idx, &writes_idx, &kill_idx) {
        Ok(out) => {
            unsafe {
                write_outputs(out, Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
            }
            0
        }
        Err(why) => {
            let code = if why.starts_with("too large:") { 3 } else { 1 };
            unsafe { refuse(code, &why, out_u64, out_u64_len, out_u8, out_u8_len) }
        }
    }
}
