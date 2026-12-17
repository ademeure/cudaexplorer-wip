// Copyright (c) 2026 Aroun Demeure
//! Native twin of regflow's hot passes (`sass-isa/tools/stall/regflow/`).
// The exported functions are called only through ctypes by regflow's Python loader, which
// passes buffers of the lengths it states. They take raw pointers without being `unsafe`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod bits;
pub mod cfg;
pub mod depcheck;
pub mod liveness;
pub mod mobility;
pub mod oracle;
pub mod pairs;
pub mod rename;
pub mod webs;

use std::os::raw::c_char;

use bits::{
    bitsets, count, read_blocks, read_edges, refuse, utf8, write_outputs, Bits524, N_UNITS, W524,
};
use cfg::CfgData;
use liveness::{
    check_structural_indexed, encode_liveness_answer, encode_structural_answer,
    solve_backward_indexed, LivenessState,
};
use mobility::{
    discharge_prep, encode_scan_stop, scan_12, DischargeConfig, MobilityState,
};
use rename::{
    compute_batch_masks, encode_batch_masks, encode_rename_query, rename_query_core,
    renames_all_prep, BatchState, KernelView, RegAttrData, RenameQueryParams,
};
use webs::{build_webs_data, encode_webs_answer, WebsState};

/// Bumped whenever the packed ABI layout changes (9: opaque RegflowKernel, multi-file src_hash,
/// check_structural, cfg_rederive, batch_masks, rename_query, mobility, solve_groups, reaching_edges).
pub const ABI: u32 = 9;
pub const REF_SHA: &str = include_str!("../REF_SHA");
static SRC_BYTES: &[u8] = include_bytes!("lib.rs");
static SRC_HASH: &str = env!("REGFLOW_SRC_HASH");

pub struct RegflowKernel {
    pub n: usize,
    pub table: Vec<Bits524>,
    pub reads_idx: Vec<u32>,
    pub writes_idx: Vec<u32>,
    pub gen_idx: Vec<u32>,
    pub kill_idx: Vec<u32>,
    pub orig_kill_idx: Vec<u32>,
    pub inst_flags: Vec<u8>,
    pub reg_off: Vec<u32>,
    pub regs: Vec<RegAttrData>,
    pub reg_names: Vec<u8>,
    pub unit_pool: Vec<u16>,
    pub owner_r_off: Vec<u32>,
    pub owner_r: Vec<(u16, u16)>,
    pub owner_w_off: Vec<u32>,
    pub owner_w: Vec<(u16, u16)>,
    pub cfg: CfgData,
    pub liveness: Option<LivenessState>,
    pub webs: Option<WebsState>,
    pub batch: Option<BatchState>,
    pub mobility: Option<MobilityState>,
}

impl RegflowKernel {
    fn view(&self) -> Result<KernelView<'_>, &'static str> {
        let Some(ref lv) = self.liveness else {
            return Err("kernel liveness not populated");
        };
        let Some(ref ws) = self.webs else {
            return Err("kernel webs not populated");
        };
        Ok(KernelView {
            n: self.n,
            table: &self.table,
            reads_idx: &self.reads_idx,
            writes_idx: &self.writes_idx,
            inst_flags: &self.inst_flags,
            reg_off: &self.reg_off,
            regs: &self.regs,
            reg_names: &self.reg_names,
            unit_pool: &self.unit_pool,
            owner_r_off: &self.owner_r_off,
            owner_r: &self.owner_r,
            owner_w_off: &self.owner_w_off,
            owner_w: &self.owner_w,
            cfg: &self.cfg,
            liveness: lv,
            webs: ws,
            batch: self.batch.as_ref(),
        })
    }
}

// ---------------------------------------------------------------------------
// ABI / Metadata / Free
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn regflow_abi() -> u32 {
    ABI
}

#[no_mangle]
pub extern "C" fn regflow_ref_sha(out: *mut c_char) {
    let _ = std::panic::catch_unwind(|| {
        if out.is_null() {
            return;
        }
        let s = REF_SHA.trim().as_bytes();
        let n = s.len().min(64);
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), out as *mut u8, n);
            *(out as *mut u8).add(n) = 0;
        }
    });
}

#[no_mangle]
pub extern "C" fn regflow_src_bytes(out_len: *mut usize) -> *const u8 {
    let r = std::panic::catch_unwind(|| {
        if !out_len.is_null() {
            unsafe {
                *out_len = SRC_BYTES.len();
            }
        }
        SRC_BYTES.as_ptr()
    });
    r.unwrap_or(std::ptr::null())
}

#[no_mangle]
pub extern "C" fn regflow_src(out_len: *mut usize) -> *const u8 {
    regflow_src_bytes(out_len)
}

#[no_mangle]
pub extern "C" fn regflow_src_hash(out: *mut c_char) {
    let _ = std::panic::catch_unwind(|| {
        if out.is_null() {
            return;
        }
        let s = SRC_HASH.as_bytes();
        let n = s.len().min(64);
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), out as *mut u8, n);
            *(out as *mut u8).add(n) = 0;
        }
    });
}

#[no_mangle]
pub extern "C" fn regflow_free(
    u64_ptr: *mut u64,
    u64_len: usize,
    u8_ptr: *mut u8,
    u8_len: usize,
) {
    let _ = std::panic::catch_unwind(|| {
        if !u64_ptr.is_null() && u64_len > 0 {
            unsafe {
                let slice = std::ptr::slice_from_raw_parts_mut(u64_ptr, u64_len);
                drop(Box::from_raw(slice));
            }
        }
        if !u8_ptr.is_null() && u8_len > 0 {
            unsafe {
                let slice = std::ptr::slice_from_raw_parts_mut(u8_ptr, u8_len);
                drop(Box::from_raw(slice));
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Standalone FFI passes
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn regflow_parse_plr(
    text_ptr: *const u8,
    text_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        oracle::ffi_parse_plr(text_ptr, text_len, out_u64, out_u64_len, out_u8, out_u8_len)
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_parse_hex(
    text_ptr: *const u8,
    text_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        oracle::ffi_parse_hex(text_ptr, text_len, out_u64, out_u64_len, out_u8, out_u8_len)
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_compare_oracle(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        oracle::ffi_compare_oracle(in_ptr, in_len, out_u64, out_u64_len, out_u8, out_u8_len)
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_webs(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        webs::ffi_webs(in_ptr, in_len, out_u64, out_u64_len, out_u8, out_u8_len)
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_backward(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        liveness::ffi_backward(in_ptr, in_len, out_u64, out_u64_len, out_u8, out_u8_len)
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_check_structural(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        liveness::ffi_check_structural(in_ptr, in_len, out_u64, out_u64_len, out_u8, out_u8_len)
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_cfg_rederive(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cfg::ffi_cfg_rederive(in_ptr, in_len, out_u64, out_u64_len, out_u8, out_u8_len)
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_solve_groups(
    in_ptr: *const u64,
    in_len: usize,
    str_ptr: *const u8,
    str_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pairs::ffi_solve_groups(
            in_ptr,
            in_len,
            str_ptr,
            str_len,
            out_u64,
            out_u64_len,
            out_u8,
            out_u8_len,
        )
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_reaching_edges(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        depcheck::ffi_reaching_edges(in_ptr, in_len, out_u64, out_u64_len, out_u8, out_u8_len)
    }))
    .unwrap_or(-1)
}

// ---------------------------------------------------------------------------
// Opaque RegflowKernel FFI
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn regflow_kernel_new(
    in_ptr: *const u64,
    in_len: usize,
    str_ptr: *const u8,
    str_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let refuse_msg = |code: i32, why: &str| unsafe {
            refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
        };
        if in_ptr.is_null() || in_len < 2 {
            return refuse_msg(-1, "truncated kernel input");
        }
        let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
        let str_bytes = if str_len == 0 {
            Vec::new()
        } else if str_ptr.is_null() {
            return refuse_msg(-1, "null reg_names");
        } else {
            unsafe { std::slice::from_raw_parts(str_ptr, str_len) }.to_vec()
        };
        if std::str::from_utf8(&str_bytes).is_err() {
            return refuse_msg(-1, "reg_names is not UTF-8");
        }

        let (Some(n), Some(nb)) = (count(inp[0], in_len), count(inp[1], in_len)) else {
            return refuse_msg(-1, "header counts past input");
        };
        let (blocks, rpo) = match read_blocks(inp, 2, n, nb) {
            Ok(got) => got,
            Err(why) => return refuse_msg(-1, why),
        };
        let entries_pos = 2 + 3 * nb;
        let pred_pos = entries_pos + nb;
        if in_len < pred_pos {
            return refuse_msg(-1, "truncated entries");
        }
        let entries: Vec<bool> = inp[entries_pos..pred_pos].iter().map(|&x| x != 0).collect();
        let (pred, succ_pos) = match read_edges(inp, pred_pos, nb) {
            Ok(got) => got,
            Err(why) => return refuse_msg(-1, why),
        };
        let (succ, flags_pos) = match read_edges(inp, succ_pos, nb) {
            Ok(got) => got,
            Err(why) => return refuse_msg(-1, why),
        };
        let reads_pos = flags_pos + n;
        let writes_pos = reads_pos + n;
        let gen_pos = writes_pos + n;
        let kill_pos = gen_pos + n;
        let orig_kill_pos = kill_pos + n;
        let reg_counts_pos = orig_kill_pos + n;
        if in_len < reg_counts_pos + n + 1 {
            return refuse_msg(-1, "truncated kernel arrays");
        }
        let inst_flags: Vec<u8> = inp[flags_pos..reads_pos].iter().map(|&x| x as u8).collect();
        let n_regs_total = inp[reg_counts_pos + n] as usize;
        let mut pos = reg_counts_pos + n + 1;

        let mut reg_off = Vec::with_capacity(n + 1);
        reg_off.push(0u32);
        let mut cur_off = 0u32;
        for &c in &inp[reg_counts_pos..reg_counts_pos + n] {
            cur_off = cur_off.saturating_add(c as u32);
            reg_off.push(cur_off);
        }
        if cur_off as usize != n_regs_total {
            return refuse_msg(-1, "reg count mismatch");
        }

        let mut regs = Vec::with_capacity(n_regs_total);
        let mut unit_pool: Vec<u16> = Vec::new();
        for _ in 0..n_regs_total {
            if pos + 8 > in_len {
                return refuse_msg(-1, "truncated reg attr");
            }
            let kind = inp[pos] as u8;
            let base = inp[pos + 1] as u16;
            let width = inp[pos + 2] as u16;
            let align = inp[pos + 3] as u16;
            let name_off = inp[pos + 4] as u32;
            let name_len = inp[pos + 5] as u32;
            let r_len = inp[pos + 6] as u32;
            let w_len = inp[pos + 7] as u32;
            pos += 8;
            if kind >= 4 || (name_off as usize) + (name_len as usize) > str_bytes.len() {
                return refuse_msg(-1, "bad reg attr metadata");
            }
            let need_u = r_len as usize + w_len as usize;
            if pos + need_u > in_len {
                return refuse_msg(-1, "truncated reg units");
            }
            let r_off = unit_pool.len() as u32;
            for &u in &inp[pos..pos + r_len as usize] {
                if u as usize >= N_UNITS {
                    return refuse_msg(1, "bound: reg read unit out of range");
                }
                unit_pool.push(u as u16);
            }
            pos += r_len as usize;
            let w_off = unit_pool.len() as u32;
            for &u in &inp[pos..pos + w_len as usize] {
                if u as usize >= N_UNITS {
                    return refuse_msg(1, "bound: reg write unit out of range");
                }
                unit_pool.push(u as u16);
            }
            pos += w_len as usize;
            regs.push(RegAttrData {
                kind,
                base,
                width,
                align,
                name_off,
                name_len,
                r_off,
                r_len,
                w_off,
                w_len,
            });
        }

        if (in_len - pos) % W524 != 0 {
            return refuse_msg(-1, "kernel bitset table length mismatch");
        }
        let n_distinct = ((in_len - pos) / W524) as u64;
        if inp[reads_pos..reg_counts_pos].iter().any(|&x| x >= n_distinct) {
            return refuse_msg(-1, "row bitset index past distinct table");
        }
        let Some(table) = bitsets(&inp[pos..]) else {
            return refuse_msg(1, "bound: a bitset past 524 bits");
        };

        // Precompute owner_r and owner_w per instruction, matching Inst.owner_of
        // (`for name in sorted(self.regs)` first-match wins).
        let mut owner_r_off = Vec::with_capacity(n + 1);
        let mut owner_r: Vec<(u16, u16)> = Vec::new();
        let mut owner_w_off = Vec::with_capacity(n + 1);
        let mut owner_w: Vec<(u16, u16)> = Vec::new();
        owner_r_off.push(0);
        owner_w_off.push(0);
        let mut local_sorted: Vec<(u16, &[u8])> = Vec::new();
        for i in 0..n {
            let rs = reg_off[i] as usize;
            let re = reg_off[i + 1] as usize;
            local_sorted.clear();
            for (local_idx, g) in (rs..re).enumerate() {
                let r = &regs[g];
                let nm = &str_bytes[r.name_off as usize..r.name_off as usize + r.name_len as usize];
                local_sorted.push((local_idx as u16, nm));
            }
            local_sorted.sort_unstable_by(|a, b| a.1.cmp(b.1));
            let r_start = owner_r.len();
            let w_start = owner_w.len();
            for &(local_idx, _) in &local_sorted {
                let r = &regs[rs + local_idx as usize];
                for &u in &unit_pool[r.r_off as usize..r.r_off as usize + r.r_len as usize] {
                    owner_r.push((u, local_idx));
                }
                for &u in &unit_pool[r.w_off as usize..r.w_off as usize + r.w_len as usize] {
                    owner_w.push((u, local_idx));
                }
            }
            // Stable sort by unit preserves lexicographical reg-name priority, then dedup keeps first!
            owner_r[r_start..].sort_by_key(|x| x.0);
            let new_r_end = {
                let sl = &mut owner_r[r_start..];
                let mut w = 0usize;
                for idx in 0..sl.len() {
                    if w == 0 || sl[idx].0 != sl[w - 1].0 {
                        sl[w] = sl[idx];
                        w += 1;
                    }
                }
                r_start + w
            };
            owner_r.truncate(new_r_end);
            owner_w[w_start..].sort_by_key(|x| x.0);
            let new_w_end = {
                let sl = &mut owner_w[w_start..];
                let mut w = 0usize;
                for idx in 0..sl.len() {
                    if w == 0 || sl[idx].0 != sl[w - 1].0 {
                        sl[w] = sl[idx];
                        w += 1;
                    }
                }
                w_start + w
            };
            owner_w.truncate(new_w_end);
            owner_r_off.push(owner_r.len() as u32);
            owner_w_off.push(owner_w.len() as u32);
        }

        let cfg_data = CfgData {
            n,
            nb,
            block_of: CfgData::build_block_of(n, &blocks),
            blocks,
            rpo,
            entries,
            pred,
            succ,
        };
        let kernel = Box::new(RegflowKernel {
            n,
            table,
            reads_idx: inp[reads_pos..writes_pos].iter().map(|&x| x as u32).collect(),
            writes_idx: inp[writes_pos..gen_pos].iter().map(|&x| x as u32).collect(),
            gen_idx: inp[gen_pos..kill_pos].iter().map(|&x| x as u32).collect(),
            kill_idx: inp[kill_pos..orig_kill_pos].iter().map(|&x| x as u32).collect(),
            orig_kill_idx: inp[orig_kill_pos..reg_counts_pos].iter().map(|&x| x as u32).collect(),
            inst_flags,
            reg_off,
            regs,
            reg_names: str_bytes,
            unit_pool,
            owner_r_off,
            owner_r,
            owner_w_off,
            owner_w,
            cfg: cfg_data,
            liveness: None,
            webs: None,
            batch: None,
            mobility: None,
        });
        let ptr = Box::into_raw(kernel) as u64;
        unsafe {
            write_outputs(vec![ptr], Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_free(k: *mut RegflowKernel) {
    let _ = std::panic::catch_unwind(|| {
        if !k.is_null() {
            unsafe {
                drop(Box::from_raw(k));
            }
        }
    });
}

#[no_mangle]
pub extern "C" fn regflow_kernel_backward(
    k: *mut RegflowKernel,
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if k.is_null() {
            return unsafe { refuse(-1, "null kernel", out_u64, out_u64_len, out_u8, out_u8_len) };
        }
        let kern = unsafe { &mut *k };
        let st = if in_len == 0 {
            let Some(s) = solve_backward_indexed(
                kern.n,
                &kern.cfg,
                &kern.table,
                &kern.gen_idx,
                &kern.kill_idx,
            ) else {
                return unsafe {
                    refuse(
                        1,
                        "bound: the backward liveness did not converge",
                        out_u64,
                        out_u64_len,
                        out_u8,
                        out_u8_len,
                    )
                };
            };
            let encoded = encode_liveness_answer(&s);
            kern.liveness = Some(s);
            encoded
        } else {
            if in_ptr.is_null() || in_len < kern.n || (in_len - kern.n) % W524 != 0 {
                return unsafe {
                    refuse(-1, "invalid override gen length", out_u64, out_u64_len, out_u8, out_u8_len)
                };
            }
            let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
            let Some(extra) = bitsets(&inp[kern.n..]) else {
                return unsafe {
                    refuse(1, "bound: a bitset past 524 bits", out_u64, out_u64_len, out_u8, out_u8_len)
                };
            };
            let mut merged_table = kern.table.clone();
            merged_table.extend_from_slice(&extra);
            let n_tbl = merged_table.len() as u64;
            if inp[..kern.n].iter().any(|&x| x >= n_tbl) {
                return unsafe {
                    refuse(-1, "override gen index past table", out_u64, out_u64_len, out_u8, out_u8_len)
                };
            }
            let gen_ov: Vec<u32> = inp[..kern.n].iter().map(|&x| x as u32).collect();
            let Some(s) = solve_backward_indexed(
                kern.n,
                &kern.cfg,
                &merged_table,
                &gen_ov,
                &kern.kill_idx,
            ) else {
                return unsafe {
                    refuse(
                        1,
                        "bound: the backward liveness did not converge",
                        out_u64,
                        out_u64_len,
                        out_u8,
                        out_u8_len,
                    )
                };
            };
            encode_liveness_answer(&s)
        };
        unsafe {
            write_outputs(st.0, st.1, out_u64, out_u64_len, out_u8, out_u8_len);
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_set_unresolved(k: *mut RegflowKernel) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if k.is_null() {
            return -1;
        }
        let kern = unsafe { &mut *k };
        kern.liveness = Some(LivenessState::all_ones(kern.n, kern.cfg.nb));
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_check_structural(
    k: *mut RegflowKernel,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if k.is_null() {
            return unsafe { refuse(-1, "null kernel", out_u64, out_u64_len, out_u8, out_u8_len) };
        }
        let kern = unsafe { &*k };
        let Some(ref lv) = kern.liveness else {
            return unsafe { refuse(-1, "liveness not solved", out_u64, out_u64_len, out_u8, out_u8_len) };
        };
        let misses = check_structural_indexed(&kern.cfg.blocks, &kern.cfg.succ, lv);
        let out = encode_structural_answer(&misses);
        unsafe {
            write_outputs(out, Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_webs(
    k: *mut RegflowKernel,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if k.is_null() {
            return unsafe { refuse(-1, "null kernel", out_u64, out_u64_len, out_u8, out_u8_len) };
        }
        let kern = unsafe { &mut *k };
        let inst_barrier: Vec<bool> = kern.inst_flags.iter().map(|&fl| (fl & 1) != 0).collect();
        let inst_poison: Vec<bool> = kern.inst_flags.iter().map(|&fl| (fl & 2) != 0).collect();
        match build_webs_data(
            kern.n,
            &kern.cfg,
            &kern.table,
            &kern.reads_idx,
            &kern.writes_idx,
            &kern.orig_kill_idx,
            &inst_barrier,
            &inst_poison,
        ) {
            Ok(ws) => {
                let (out, flips) = encode_webs_answer(&ws);
                kern.webs = Some(ws);
                kern.batch = None;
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
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_batch_masks(
    k: *mut RegflowKernel,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if k.is_null() {
            return unsafe { refuse(-1, "null kernel", out_u64, out_u64_len, out_u8, out_u8_len) };
        }
        let kern = unsafe { &mut *k };
        if kern.batch.is_none() {
            let b = {
                let v = match kern.view() {
                    Ok(v) => v,
                    Err(why) => {
                        return unsafe { refuse(-1, why, out_u64, out_u64_len, out_u8, out_u8_len) };
                    }
                };
                compute_batch_masks(&v)
            };
            kern.batch = Some(b);
        }
        let (u64_out, u8_out) = encode_batch_masks(kern.batch.as_ref().unwrap());
        unsafe {
            write_outputs(u64_out, u8_out, out_u64, out_u64_len, out_u8, out_u8_len);
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_rename_query(
    k: *mut RegflowKernel,
    in_ptr: *const u64,
    in_len: usize,
    str_ptr: *const u8,
    str_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let refuse_msg = |code: i32, why: &str| unsafe {
            refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
        };
        if k.is_null() || in_ptr.is_null() || in_len < 13 + W524 {
            return refuse_msg(-1, "invalid rename_query input");
        }
        let kern = unsafe { &mut *k };
        let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
        let Some(str_s) = utf8(str_ptr, str_len) else {
            return refuse_msg(-1, "rename_query strings not UTF-8");
        };
        let str_b = str_s.as_bytes();
        let inst_idx = inp[0] as i64 as isize;
        let reg_off = inp[1] as usize;
        let reg_len = inp[2] as usize;
        let has_to = inp[3] != 0;
        let to_off = inp[4] as usize;
        let to_len = inp[5] as usize;
        let use_batch = inp[6] != 0;
        let mode_simple = inp[7] != 0;
        let max_r_allowed = inp[8] as i64 as isize;
        let ur_max_allowed = inp[9] as i64 as isize;
        let assume_unknown_noncontrol = inp[10] != 0;
        let has_unknown_control_roots = inp[11] != 0;
        let unresolved = inp[12] != 0;
        let callret_qualifies = inp[13] != 0;
        if in_len < 15 + W524 {
            return refuse_msg(-1, "truncated rename_query header");
        }
        let Some(cf) = Bits524::from_words(&inp[14..14 + W524]) else {
            return refuse_msg(1, "bound: callret_F past 524 bits");
        };
        let n_excl = inp[14 + W524] as usize;
        if in_len != 15 + W524 + n_excl {
            return refuse_msg(-1, "rename_query length mismatch");
        }
        if reg_off + reg_len > str_b.len() || (has_to && to_off + to_len > str_b.len()) {
            return refuse_msg(-1, "rename_query string bounds");
        }
        let excl: Vec<usize> = inp[15 + W524..].iter().map(|&x| x as usize).collect();
        if use_batch && !excl.is_empty() {
            return refuse_msg(-1, "exclude_webs is reference-path only");
        }
        if use_batch && kern.batch.is_none() {
            let b = {
                let v = match kern.view() {
                    Ok(v) => v,
                    Err(why) => return refuse_msg(-1, why),
                };
                compute_batch_masks(&v)
            };
            kern.batch = Some(b);
        }
        let v = match kern.view() {
            Ok(v) => v,
            Err(why) => return refuse_msg(-1, why),
        };
        let params = RenameQueryParams {
            inst_idx,
            reg_name: &str_b[reg_off..reg_off + reg_len],
            to: if has_to {
                Some(&str_b[to_off..to_off + to_len])
            } else {
                None
            },
            use_batch,
            exclude_webs: &excl,
            mode_simple,
            max_r_allowed,
            ur_max_allowed,
            assume_unknown_noncontrol,
            has_unknown_control_roots,
            unresolved,
            callret_qualifies,
            callret_f: cf,
        };
        let out = rename_query_core(&v, &params);
        let (u64_out, u8_out) = encode_rename_query(&v, &out);
        unsafe {
            write_outputs(u64_out, u8_out, out_u64, out_u64_len, out_u8, out_u8_len);
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_renames_all_prep(
    k: *mut RegflowKernel,
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let refuse_msg = |code: i32, why: &str| unsafe {
            refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
        };
        if k.is_null() || in_ptr.is_null() || in_len != 7 + W524 {
            return refuse_msg(-1, "invalid renames_all_prep input");
        }
        let kern = unsafe { &mut *k };
        let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
        let Some(cf) = Bits524::from_words(&inp[7..7 + W524]) else {
            return refuse_msg(1, "bound: callret_F past 524 bits");
        };
        if kern.batch.is_none() {
            let b = {
                let v = match kern.view() {
                    Ok(v) => v,
                    Err(why) => return refuse_msg(-1, why),
                };
                compute_batch_masks(&v)
            };
            kern.batch = Some(b);
        }
        let v = match kern.view() {
            Ok(v) => v,
            Err(why) => return refuse_msg(-1, why),
        };
        let (u64_out, u8_out) = renames_all_prep(
            &v,
            inp[0] != 0,
            inp[1] as i64 as isize,
            inp[2] as i64 as isize,
            inp[3] != 0,
            inp[4] != 0,
            inp[5] != 0,
            inp[6] != 0,
            cf,
        );
        unsafe {
            write_outputs(u64_out, u8_out, out_u64, out_u64_len, out_u8, out_u8_len);
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_set_mobility(
    k: *mut RegflowKernel,
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let refuse_msg = |code: i32, why: &str| unsafe {
            refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
        };
        if k.is_null() || in_ptr.is_null() {
            return refuse_msg(-1, "invalid mobility input");
        }
        let kern = unsafe { &mut *k };
        let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
        if in_len != 1 + 2 * kern.n {
            return refuse_msg(-1, "mobility length mismatch");
        }
        let relax = inp[0] != 0;
        let mem_cls: Vec<u8> = inp[1..1 + kern.n].iter().map(|&x| x as u8).collect();
        let fence: Vec<bool> = inp[1 + kern.n..].iter().map(|&x| x != 0).collect();
        let mut eff_r = Vec::with_capacity(kern.n);
        let mut eff_w = Vec::with_capacity(kern.n);
        for i in 0..kern.n {
            let fl = kern.inst_flags[i];
            if (fl & 3) != 0 {
                eff_r.push(Bits524::ALL);
                eff_w.push(Bits524::ALL);
            } else {
                eff_r.push(kern.table[kern.reads_idx[i] as usize]);
                eff_w.push(kern.table[kern.writes_idx[i] as usize]);
            }
        }
        kern.mobility = Some(MobilityState {
            mem_cls,
            fence,
            eff_r,
            eff_w,
            relax_load_over_store: relax,
        });
        unsafe {
            write_outputs(Vec::new(), Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_mobility_scan(
    k: *mut RegflowKernel,
    i: usize,
    regime: u8,
    up: u8,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let refuse_msg = |code: i32, why: &str| unsafe {
            refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
        };
        if k.is_null() {
            return refuse_msg(-1, "null kernel");
        }
        let kern = unsafe { &*k };
        let Some(ref mob) = kern.mobility else {
            return refuse_msg(-1, "mobility not initialized");
        };
        if i >= kern.n || (regime != 1 && regime != 2) {
            return refuse_msg(-1, "bad scan arguments");
        }
        let v = match kern.view() {
            Ok(v) => v,
            Err(why) => return refuse_msg(-1, why),
        };
        let stop = scan_12(&v, mob, i, regime, up != 0);
        let out = encode_scan_stop(&stop);
        unsafe {
            write_outputs(out, Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
        }
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_discharge_prep(
    k: *mut RegflowKernel,
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let refuse_msg = |code: i32, why: &str| unsafe {
            refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
        };
        if k.is_null() || in_ptr.is_null() || in_len != 10 + W524 {
            return refuse_msg(-1, "invalid discharge_prep input");
        }
        let kern = unsafe { &*k };
        let Some(ref mob) = kern.mobility else {
            return refuse_msg(-1, "mobility not initialized");
        };
        let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
        let Some(cf) = Bits524::from_words(&inp[10..10 + W524]) else {
            return refuse_msg(1, "bound: callret_F past 524 bits");
        };
        let cfg_d = DischargeConfig {
            i: inp[0] as usize,
            up: inp[1] != 0,
            k: inp[2] as usize,
            mode_simple: inp[3] != 0,
            max_r_allowed: inp[4] as i64 as isize,
            ur_max_allowed: inp[5] as i64 as isize,
            assume_unknown_noncontrol: inp[6] != 0,
            has_unknown_control_roots: inp[7] != 0,
            unresolved: inp[8] != 0,
            callret_qualifies: inp[9] != 0,
            callret_f: cf,
        };
        let v = match kern.view() {
            Ok(v) => v,
            Err(why) => return refuse_msg(-1, why),
        };
        match discharge_prep(
            &v,
            mob,
            &kern.gen_idx,
            &kern.kill_idx,
            &kern.orig_kill_idx,
            &cfg_d,
        ) {
            Ok((u64_out, u8_out)) => {
                unsafe {
                    write_outputs(u64_out, u8_out, out_u64, out_u64_len, out_u8, out_u8_len);
                }
                0
            }
            Err(why) => {
                let code = if why.starts_with("too large:") { 3 } else { 1 };
                refuse_msg(code, &why)
            }
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn regflow_kernel_reaching_edges(
    k: *mut RegflowKernel,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let refuse_msg = |code: i32, why: &str| unsafe {
            refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len)
        };
        if k.is_null() {
            return refuse_msg(-1, "null kernel");
        }
        let kern = unsafe { &*k };
        match depcheck::reaching_edges_core(
            kern.n,
            &kern.cfg,
            &kern.table,
            &kern.reads_idx,
            &kern.writes_idx,
            &kern.orig_kill_idx,
        ) {
            Ok(out) => {
                unsafe {
                    write_outputs(out, Vec::new(), out_u64, out_u64_len, out_u8, out_u8_len);
                }
                0
            }
            Err(why) => {
                let code = if why.starts_with("too large:") { 3 } else { 1 };
                refuse_msg(code, &why)
            }
        }
    }))
    .unwrap_or(-1)
}
