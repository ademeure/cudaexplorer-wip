//! C ABI entry points for `tracedec`: zero-dependency binary trace decoder
//! and guard scanner.

pub mod abi;
pub mod bank_timing;
pub mod guard;
pub mod ktime;
pub mod page_fmt;
pub mod sassdiff;
pub mod sassflow;
pub mod sasstrace;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use abi::{
    DecodeError, DecodeSummary, GuardResult, PackedRecord, WarpMeta, ABI_VERSION, ERR_BAD_ARGS,
    ERR_INTERNAL_PANIC, GUARD_ERR_NULL, GUARD_ERR_PANIC, GUARD_OK, REF_SHA, SRC_HASH,
};
use sasstrace::DecodedRings;

pub struct DecodeHandle {
    _warps: Vec<WarpMeta>,
    _records: Vec<PackedRecord>,
    _missing: Vec<u32>,
    summary: DecodeSummary,
}

impl DecodeHandle {
    fn from_decoded(d: DecodedRings) -> Self {
        let mut h = Self {
            _warps: d.warps,
            _records: d.records,
            _missing: d.missing,
            summary: DecodeSummary {
                err: d.err,
                warps_ptr: core::ptr::null(),
                warps_len: 0,
                records_ptr: core::ptr::null(),
                records_len: 0,
                missing_ptr: core::ptr::null(),
                missing_len: 0,
            },
        };
        h.summary.warps_ptr = h._warps.as_ptr();
        h.summary.warps_len = h._warps.len();
        h.summary.records_ptr = h._records.as_ptr();
        h.summary.records_len = h._records.len();
        h.summary.missing_ptr = h._missing.as_ptr();
        h.summary.missing_len = h._missing.len();
        h
    }

    fn from_err(code: u32) -> Self {
        Self::from_decoded(DecodedRings {
            err: DecodeError {
                code,
                ..DecodeError::default()
            },
            warps: Vec::new(),
            records: Vec::new(),
            missing: Vec::new(),
        })
    }
}

#[no_mangle]
pub extern "C" fn tracedec_abi() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn tracedec_src_hash() -> u64 {
    SRC_HASH
}

/// Writes the port stamp (`REF_SHA`, 64 hex digits) to `out`, which holds at least 65 zeroed bytes.
///
/// # Safety
/// `out` must be null or point to at least 64 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn tracedec_ref_sha(out: *mut u8) {
    if out.is_null() {
        return;
    }
    let s = REF_SHA.trim().as_bytes();
    unsafe { core::ptr::copy_nonoverlapping(s.as_ptr(), out, s.len().min(64)) };
}

#[no_mangle]
pub unsafe extern "C" fn tracedec_zero_guard(
    zone_ptr: *const u8,
    zone_len: usize,
    fill_ptr: *const u8,
    fill_len: usize,
    out: *mut GuardResult,
) -> i32 {
    if out.is_null() || (zone_len > 0 && zone_ptr.is_null()) || (fill_len > 0 && fill_ptr.is_null())
    {
        return GUARD_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let zone = if zone_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(zone_ptr, zone_len) }
        };
        let fill = if fill_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(fill_ptr, fill_len) }
        };
        unsafe { *out = guard::scan_guard(zone, fill) };
        GUARD_OK
    }));
    res.unwrap_or(GUARD_ERR_PANIC)
}

/// Decodes the rings and writes the handle to `*out` (never null when `out` is not), which the
/// caller frees with `tracedec_sasstrace_free(out)`. The handle goes through `out`, memory the caller
/// owns before the call, so a caller interrupted as the call returns still holds it to free.
#[no_mangle]
pub unsafe extern "C" fn tracedec_sasstrace_decode(
    raw_ptr: *const u8,
    raw_len: usize,
    traced_ptr: *const u32,
    traced_len: usize,
    ring_bytes: u64,
    slot_bytes: u64,
    status_off: i64,
    status_bytes: i64,
    rings_off_min: i64,
    profile_code: u32,
    keep_first: u32,
    partial: u32,
    out: *mut *mut DecodeHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        if (raw_len > 0 && raw_ptr.is_null()) || (traced_len > 0 && traced_ptr.is_null()) {
            return Box::into_raw(Box::new(DecodeHandle::from_err(ERR_BAD_ARGS)));
        }
        let raw = if raw_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(raw_ptr, raw_len) }
        };
        let traced = if traced_len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(traced_ptr, traced_len) }
        };
        let decoded = sasstrace::decode_rings(
            raw,
            traced,
            ring_bytes,
            slot_bytes,
            status_off,
            status_bytes,
            rings_off_min,
            profile_code,
            keep_first != 0,
            partial != 0,
        );
        Box::into_raw(Box::new(DecodeHandle::from_decoded(decoded)))
    }));
    let handle = match res {
        Ok(ptr) => ptr,
        Err(_) => Box::into_raw(Box::new(DecodeHandle::from_err(ERR_INTERNAL_PANIC))),
    };
    unsafe { *out = handle };
}

#[no_mangle]
pub unsafe extern "C" fn tracedec_sasstrace_summary(
    handle: *const DecodeHandle,
) -> *const DecodeSummary {
    if handle.is_null() {
        return core::ptr::null();
    }
    unsafe { &(*handle).summary as *const DecodeSummary }
}

/// Frees the handle `*slot` holds and nulls `*slot` first, in one call: a caller interrupted around it
/// holds either the handle, still to free, or null, so it neither leaks the handle nor frees it twice.
///
/// # Safety
/// `slot` must be null or point to a handle pointer that is null or came from `tracedec_sasstrace_decode`.
#[no_mangle]
pub unsafe extern "C" fn tracedec_sasstrace_free(slot: *mut *mut DecodeHandle) {
    if slot.is_null() {
        return;
    }
    let handle = unsafe { core::ptr::replace(slot, core::ptr::null_mut()) };
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(handle) });
        }));
    }
}

#[inline]
unsafe fn slice_or_empty<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        Some(&[])
    } else if ptr.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(ptr, len) })
    }
}

macro_rules! ks_handle_api {
    ($summary_fn:ident, $free_fn:ident, $handle:ty, $summary:ty) => {
        #[no_mangle]
        pub unsafe extern "C" fn $summary_fn(handle: *const $handle) -> *const $summary {
            if handle.is_null() {
                return core::ptr::null();
            }
            unsafe { &(*handle).summary as *const $summary }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $free_fn(slot: *mut *mut $handle) {
            if slot.is_null() {
                return;
            }
            let handle = unsafe { core::ptr::replace(slot, core::ptr::null_mut()) };
            if !handle.is_null() {
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    drop(unsafe { Box::from_raw(handle) });
                }));
            }
        }
    };
}

// ---- sassflow C ABI ------------------------------------------------------------------------

ks_handle_api!(ks_plr_summary, ks_plr_free, sassflow::PlrHandle, sassflow::KsPlrSummary);
ks_handle_api!(ks_flow_summary, ks_flow_free, sassflow::FlowHandle, sassflow::KsFlowSummary);

#[no_mangle]
pub unsafe extern "C" fn ks_parse_plr(
    text_ptr: *const u8,
    text_len: usize,
    out: *mut *mut sassflow::PlrHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some(text) = (unsafe { slice_or_empty(text_ptr, text_len) }) else {
            return Box::into_raw(Box::new(sassflow::PlrHandle::from_err(1)));
        };
        Box::into_raw(Box::new(sassflow::parse_plr_bytes(text)))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(sassflow::PlrHandle::from_err(9)))) };
}

#[no_mangle]
pub unsafe extern "C" fn ks_compute_flow(
    n: usize,
    nb: usize,
    n_regs: usize,
    block_starts_ptr: *const u32,
    block_ends_ptr: *const u32,
    block_of_ptr: *const u32,
    edge_u_ptr: *const u32,
    edge_v_ptr: *const u32,
    n_edges: usize,
    reads_off_ptr: *const u32,
    reads_reg_ptr: *const u32,
    n_reads_reg: usize,
    writes_off_ptr: *const u32,
    writes_reg_ptr: *const u32,
    n_writes_reg: usize,
    predicated_ptr: *const u8,
    is_call_ptr: *const u8,
    unmarked_ptr: *const u8,
    mark_row_off_ptr: *const u32,
    mark_reg_ptr: *const u32,
    mark_kind_ptr: *const u8,
    n_marks: usize,
    do_reaching: u32,
    do_liveness: u32,
    out: *mut *mut sassflow::FlowHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (
            Some(block_starts),
            Some(block_ends),
            Some(block_of),
            Some(edge_u),
            Some(edge_v),
            Some(reads_off),
            Some(reads_reg),
            Some(writes_off),
            Some(writes_reg),
            Some(predicated),
            Some(is_call),
            Some(unmarked),
            Some(mark_row_off),
            Some(mark_reg),
            Some(mark_kind),
        ) = (unsafe {
            (
                slice_or_empty(block_starts_ptr, nb),
                slice_or_empty(block_ends_ptr, nb),
                slice_or_empty(block_of_ptr, n),
                slice_or_empty(edge_u_ptr, n_edges),
                slice_or_empty(edge_v_ptr, n_edges),
                slice_or_empty(reads_off_ptr, n + 1),
                slice_or_empty(reads_reg_ptr, n_reads_reg),
                slice_or_empty(writes_off_ptr, n + 1),
                slice_or_empty(writes_reg_ptr, n_writes_reg),
                slice_or_empty(predicated_ptr, n),
                slice_or_empty(is_call_ptr, n),
                slice_or_empty(unmarked_ptr, n),
                slice_or_empty(mark_row_off_ptr, n + 1),
                slice_or_empty(mark_reg_ptr, n_marks),
                slice_or_empty(mark_kind_ptr, n_marks),
            )
        })
        else {
            return Box::into_raw(Box::new(sassflow::FlowHandle::from_err(1)));
        };
        let handle = sassflow::compute_flow(
            n,
            nb,
            n_regs,
            block_starts,
            block_ends,
            block_of,
            edge_u,
            edge_v,
            reads_off,
            reads_reg,
            writes_off,
            writes_reg,
            predicated,
            is_call,
            unmarked,
            mark_row_off,
            mark_reg,
            mark_kind,
            do_reaching != 0,
            do_liveness != 0,
        );
        Box::into_raw(Box::new(handle))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(sassflow::FlowHandle::from_err(9)))) };
}

#[no_mangle]
pub unsafe extern "C" fn ks_flow_arrays_json_len(
    n: usize,
    n_regs: usize,
    reg_name_lens_ptr: *const u32,
    mark_row_off_ptr: *const u32,
    mark_reg_ptr: *const u32,
    mark_kind_ptr: *const u8,
    n_marks: usize,
    live_counts_ptr: *const u32,
    has_ic_ptr: *const u8,
    ctrl_vals_ptr: *const u32,
    raw_deps_ptr: *const sassflow::KsRawDep,
    n_raw_deps: usize,
    sb_deps_ptr: *const u32,
    n_sb_deps: usize,
    out_total_7: *mut u64,
    out_live_len: *mut u64,
) -> i32 {
    if out_total_7.is_null() || out_live_len.is_null() {
        return 1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (
            Some(reg_name_lens),
            Some(mark_row_off),
            Some(mark_reg),
            Some(mark_kind),
            Some(live_counts),
            Some(has_ic),
            Some(ctrl_vals),
            Some(raw_deps),
            Some(sb_deps),
        ) = (unsafe {
            (
                slice_or_empty(reg_name_lens_ptr, n_regs),
                slice_or_empty(mark_row_off_ptr, n + 1),
                slice_or_empty(mark_reg_ptr, n_marks),
                slice_or_empty(mark_kind_ptr, n_marks),
                slice_or_empty(live_counts_ptr, n),
                slice_or_empty(has_ic_ptr, n),
                slice_or_empty(ctrl_vals_ptr, n * 6),
                slice_or_empty(raw_deps_ptr, n_raw_deps),
                slice_or_empty(sb_deps_ptr, n_sb_deps * 3),
            )
        })
        else {
            return 1;
        };
        let (t7, ll) = sassflow::flow_arrays_json_len(
            n,
            n_regs,
            reg_name_lens,
            mark_row_off,
            mark_reg,
            mark_kind,
            live_counts,
            has_ic,
            ctrl_vals,
            raw_deps,
            sb_deps,
        );
        unsafe {
            *out_total_7 = t7 as u64;
            *out_live_len = ll as u64;
        }
        0
    }));
    res.unwrap_or(9)
}

// ---- bank_timing C ABI ---------------------------------------------------------------------

ks_handle_api!(ks_bank_queue_summary, ks_bank_queue_free, bank_timing::QueueHandle, bank_timing::KsQueueSummary);
ks_handle_api!(ks_bank_prefetch_summary, ks_bank_prefetch_free, bank_timing::PrefetchHandle, bank_timing::KsPrefetchSummary);
ks_handle_api!(ks_bank_walk_summary, ks_bank_walk_free, bank_timing::WalkHandle, bank_timing::KsWalkSummary);

#[no_mangle]
pub unsafe extern "C" fn ks_bank_queue_region(
    q_ptr: *const i64,
    gaps_ptr: *const i64,
    blame_ptr: *const u8,
    n: usize,
    k: usize,
    nb: usize,
    unit: i64,
    walk_limit: usize,
    edge_lim: i64,
    out: *mut *mut bank_timing::QueueHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (Some(q), Some(gaps), Some(blame)) = (unsafe {
            (
                slice_or_empty(q_ptr, n * nb),
                slice_or_empty(gaps_ptr, n),
                slice_or_empty(blame_ptr, n),
            )
        }) else {
            return Box::into_raw(Box::new(bank_timing::QueueHandle::from_err(1)));
        };
        Box::into_raw(Box::new(bank_timing::queue_region(
            q, gaps, k, nb, blame, unit, walk_limit, edge_lim,
        )))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(bank_timing::QueueHandle::from_err(9)))) };
}

#[no_mangle]
pub unsafe extern "C" fn ks_bank_prefetch_region(
    r_ptr: *const i64,
    e_ptr: *const u8,
    lt_ptr: *const i64,
    g_ptr: *const i64,
    irow_ptr: *const i64,
    blame_item_ptr: *const u8,
    pf_item_ptr: *const u8,
    m: usize,
    nb: usize,
    early: i64,
    loff: i64,
    unit: i64,
    walk_limit: usize,
    cap_all: u32,
    shortcut: u32,
    want_pf_out: u32,
    edge_lim: i64,
    out: *mut *mut bank_timing::PrefetchHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (Some(r), Some(e), Some(lt), Some(g), Some(irow), Some(blame_item), Some(pf_item)) = (unsafe {
            (
                slice_or_empty(r_ptr, m * nb),
                slice_or_empty(e_ptr, m * nb),
                slice_or_empty(lt_ptr, m * nb),
                slice_or_empty(g_ptr, m),
                slice_or_empty(irow_ptr, m),
                slice_or_empty(blame_item_ptr, m),
                slice_or_empty(pf_item_ptr, m),
            )
        }) else {
            return Box::into_raw(Box::new(bank_timing::PrefetchHandle::from_err(1)));
        };
        Box::into_raw(Box::new(bank_timing::prefetch_region(
            r,
            e,
            lt,
            g,
            irow,
            blame_item,
            pf_item,
            nb,
            early,
            loff,
            unit,
            walk_limit,
            cap_all != 0,
            shortcut != 0,
            want_pf_out != 0,
            edge_lim,
        )))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(bank_timing::PrefetchHandle::from_err(9)))) };
}

#[no_mangle]
pub unsafe extern "C" fn ks_bank_walk_rows(
    rows_ptr: *const bank_timing::KsWalkRowIn,
    n_rows: usize,
    ports_ptr: *const bank_timing::KsWalkPortIn,
    n_ports: usize,
    unported_regs_ptr: *const u32,
    unported_cnts_ptr: *const u32,
    n_unported: usize,
    late_regs_ptr: *const u32,
    n_late: usize,
    reads_regs_ptr: *const u32,
    n_reads: usize,
    writes_regs_ptr: *const u32,
    n_writes: usize,
    nb: usize,
    unit: i64,
    early: i64,
    floor0: i64,
    floor1: i64,
    flags_bits: u32,
    out: *mut *mut bank_timing::WalkHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (
            Some(rows),
            Some(ports),
            Some(unported_regs),
            Some(unported_cnts),
            Some(late_regs),
            Some(reads_regs),
            Some(writes_regs),
        ) = (unsafe {
            (
                slice_or_empty(rows_ptr, n_rows),
                slice_or_empty(ports_ptr, n_ports),
                slice_or_empty(unported_regs_ptr, n_unported),
                slice_or_empty(unported_cnts_ptr, n_unported),
                slice_or_empty(late_regs_ptr, n_late),
                slice_or_empty(reads_regs_ptr, n_reads),
                slice_or_empty(writes_regs_ptr, n_writes),
            )
        }) else {
            return Box::into_raw(Box::new(bank_timing::WalkHandle::from_err(1)));
        };
        let handle = bank_timing::walk_rows(
            rows,
            ports,
            unported_regs,
            unported_cnts,
            late_regs,
            reads_regs,
            writes_regs,
            nb,
            unit,
            early,
            floor0,
            floor1,
            (flags_bits & (1 << 0)) != 0, // yield_clears
            (flags_bits & (1 << 1)) != 0, // yield_hits_read
            (flags_bits & (1 << 2)) != 0, // wide_reuse_each_half
            (flags_bits & (1 << 3)) != 0, // bc_either
            (flags_bits & (1 << 4)) != 0, // clear_unflagged
            (flags_bits & (1 << 5)) != 0, // write_invalidates
            (flags_bits & (1 << 6)) != 0, // merge3
            (flags_bits & (1 << 7)) != 0, // late3
            (flags_bits & (1 << 8)) != 0, // prefetch
            (flags_bits & (1 << 9)) != 0, // hit_rows
        );
        Box::into_raw(Box::new(handle))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(bank_timing::WalkHandle::from_err(9)))) };
}

// ---- ktime C ABI ---------------------------------------------------------------------------

ks_handle_api!(ks_ktime_curve_summary, ks_ktime_curve_free, ktime::CurveHandle, ktime::KsCurveSummary);
ks_handle_api!(ks_ktime_scan_summary, ks_ktime_scan_free, ktime::KtimeScanHandle, ktime::KsScanSummary);
ks_handle_api!(ks_ktime_warp_select_summary, ks_ktime_warp_select_free, ktime::WarpSelectHandle, ktime::KsWarpSelectSummary);

#[no_mangle]
pub unsafe extern "C" fn ks_ktime_step_curve(
    t_ptr: *const f64,
    d_ptr: *const i8,
    len: usize,
    out: *mut *mut ktime::CurveHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (Some(t), Some(d)) = (unsafe { (slice_or_empty(t_ptr, len), slice_or_empty(d_ptr, len)) }) else {
            return Box::into_raw(Box::new(ktime::CurveHandle::from_err(1)));
        };
        Box::into_raw(Box::new(ktime::step_curve_handle(t, d)))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(ktime::CurveHandle::from_err(9)))) };
}

#[no_mangle]
pub unsafe extern "C" fn ks_ktime_scan(
    w_t0_ptr: *const f64,
    w_t1_ptr: *const f64,
    w_sm_ptr: *const i64,
    w_cta_ptr: *const i64,
    n_warps: usize,
    iv_warp_ptr: *const u32,
    iv_typ_ptr: *const u32,
    iv_a_ptr: *const f64,
    iv_b_ptr: *const f64,
    n_intervals: usize,
    per_sm: u32,
    stall_per_sm: u32,
    out: *mut *mut ktime::KtimeScanHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (Some(w_t0), Some(w_t1), Some(w_sm), Some(w_cta), Some(iv_warp), Some(iv_typ), Some(iv_a), Some(iv_b)) =
            (unsafe {
                (
                    slice_or_empty(w_t0_ptr, n_warps),
                    slice_or_empty(w_t1_ptr, n_warps),
                    slice_or_empty(w_sm_ptr, n_warps),
                    slice_or_empty(w_cta_ptr, n_warps),
                    slice_or_empty(iv_warp_ptr, n_intervals),
                    slice_or_empty(iv_typ_ptr, n_intervals),
                    slice_or_empty(iv_a_ptr, n_intervals),
                    slice_or_empty(iv_b_ptr, n_intervals),
                )
            })
        else {
            return Box::into_raw(Box::new(ktime::KtimeScanHandle::from_err(1)));
        };
        Box::into_raw(Box::new(ktime::ktime_scan(
            w_t0,
            w_t1,
            w_sm,
            w_cta,
            iv_warp,
            iv_typ,
            iv_a,
            iv_b,
            per_sm != 0,
            stall_per_sm != 0,
        )))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(ktime::KtimeScanHandle::from_err(9)))) };
}

#[no_mangle]
pub unsafe extern "C" fn ks_ktime_median(vals_ptr: *const f64, len: usize, out_val: *mut f64) -> i32 {
    if out_val.is_null() {
        return 1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some(vals) = (unsafe { slice_or_empty(vals_ptr, len) }) else {
            return 1;
        };
        match ktime::median_f64(vals) {
            Some(v) => {
                unsafe { *out_val = v };
                0
            }
            None => 2,
        }
    }));
    res.unwrap_or(9)
}

#[no_mangle]
pub unsafe extern "C" fn ks_ktime_warp_select(
    cy_ptr: *const f64,
    has_cy_ptr: *const u8,
    t0_ptr: *const f64,
    has_t0_ptr: *const u8,
    end_ptr: *const f64,
    has_end_ptr: *const u8,
    n_warps: usize,
    reqs_ptr: *const ktime::KsWarpSelectReq,
    n_reqs: usize,
    out: *mut *mut ktime::WarpSelectHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (Some(cy), Some(has_cy), Some(t0), Some(has_t0), Some(end), Some(has_end), Some(reqs)) = (unsafe {
            (
                slice_or_empty(cy_ptr, n_warps),
                slice_or_empty(has_cy_ptr, n_warps),
                slice_or_empty(t0_ptr, n_warps),
                slice_or_empty(has_t0_ptr, n_warps),
                slice_or_empty(end_ptr, n_warps),
                slice_or_empty(has_end_ptr, n_warps),
                slice_or_empty(reqs_ptr, n_reqs),
            )
        }) else {
            return Box::into_raw(Box::new(ktime::WarpSelectHandle::from_err(1)));
        };
        Box::into_raw(Box::new(ktime::warp_select(cy, has_cy, t0, has_t0, end, has_end, reqs)))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(ktime::WarpSelectHandle::from_err(9)))) };
}

// ---- sassdiff C ABI ------------------------------------------------------------------------

ks_handle_api!(ks_align_summary, ks_align_free, sassdiff::AlignHandle, sassdiff::KsAlignSummary);
ks_handle_api!(ks_sass_diff_summary, ks_sass_diff_free, sassdiff::SassDiffHandle, sassdiff::KsSassDiffSummary);

#[no_mangle]
pub unsafe extern "C" fn ks_align_rows(
    a_bytes_ptr: *const u8,
    a_bytes_len: usize,
    a_offs_ptr: *const u32,
    na: usize,
    b_bytes_ptr: *const u8,
    b_bytes_len: usize,
    b_offs_ptr: *const u32,
    nb: usize,
    autojunk: u32,
    out: *mut *mut sassdiff::AlignHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (Some(a_bytes), Some(a_offs), Some(b_bytes), Some(b_offs)) = (unsafe {
            (
                slice_or_empty(a_bytes_ptr, a_bytes_len),
                slice_or_empty(a_offs_ptr, na + 1),
                slice_or_empty(b_bytes_ptr, b_bytes_len),
                slice_or_empty(b_offs_ptr, nb + 1),
            )
        }) else {
            return Box::into_raw(Box::new(sassdiff::AlignHandle::from_err(1)));
        };
        Box::into_raw(Box::new(sassdiff::align_rows_bytes(
            a_bytes,
            a_offs,
            b_bytes,
            b_offs,
            autojunk != 0,
        )))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(sassdiff::AlignHandle::from_err(9)))) };
}

#[no_mangle]
pub unsafe extern "C" fn ks_sass_diff(
    a_bytes_ptr: *const u8,
    a_bytes_len: usize,
    a_offs_ptr: *const u32,
    a_wlo_ptr: *const u64,
    a_whi_ptr: *const u64,
    a_has_w_ptr: *const u8,
    na: usize,
    b_bytes_ptr: *const u8,
    b_bytes_len: usize,
    b_offs_ptr: *const u32,
    b_wlo_ptr: *const u64,
    b_whi_ptr: *const u64,
    b_has_w_ptr: *const u8,
    nb: usize,
    equal_context: usize,
    max_hunk_lines: usize,
    out: *mut *mut sassdiff::SassDiffHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let (
            Some(a_bytes),
            Some(a_offs),
            Some(a_wlo),
            Some(a_whi),
            Some(a_has_w),
            Some(b_bytes),
            Some(b_offs),
            Some(b_wlo),
            Some(b_whi),
            Some(b_has_w),
        ) = (unsafe {
            (
                slice_or_empty(a_bytes_ptr, a_bytes_len),
                slice_or_empty(a_offs_ptr, na + 1),
                slice_or_empty(a_wlo_ptr, na),
                slice_or_empty(a_whi_ptr, na),
                slice_or_empty(a_has_w_ptr, na),
                slice_or_empty(b_bytes_ptr, b_bytes_len),
                slice_or_empty(b_offs_ptr, nb + 1),
                slice_or_empty(b_wlo_ptr, nb),
                slice_or_empty(b_whi_ptr, nb),
                slice_or_empty(b_has_w_ptr, nb),
            )
        })
        else {
            return Box::into_raw(Box::new(sassdiff::SassDiffHandle::from_err(1)));
        };
        Box::into_raw(Box::new(sassdiff::sass_diff(
            a_bytes,
            a_offs,
            a_wlo,
            a_whi,
            a_has_w,
            b_bytes,
            b_offs,
            b_wlo,
            b_whi,
            b_has_w,
            equal_context,
            max_hunk_lines,
        )))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(sassdiff::SassDiffHandle::from_err(9)))) };
}

// ---- page_fmt C ABI ------------------------------------------------------------------------

ks_handle_api!(ks_fmt_summary, ks_fmt_free, page_fmt::FmtHandle, page_fmt::KsFmtSummary);

#[no_mangle]
pub unsafe extern "C" fn ks_format_lanes(
    words_ptr: *const u32,
    n_words: usize,
    fmt_code: u32,
    out: *mut *mut page_fmt::FmtHandle,
) {
    if out.is_null() {
        return;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some(words) = (unsafe { slice_or_empty(words_ptr, n_words) }) else {
            return Box::into_raw(Box::new(page_fmt::FmtHandle::from_err(1)));
        };
        Box::into_raw(Box::new(page_fmt::format_lanes(words, fmt_code)))
    }));
    unsafe { *out = res.unwrap_or_else(|_| Box::into_raw(Box::new(page_fmt::FmtHandle::from_err(9)))) };
}
