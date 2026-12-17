use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use crate::input::*;
use crate::join::*;
use crate::state::*;
use crate::*;

/// A slice over a caller's buffer: empty when the length is 0 or the
/// pointer is null (``from_raw_parts`` on null is undefined behaviour even
/// at length 0; Python's empty array.array has a null buffer).
///
/// # Safety
/// A non-null ``p`` must be valid for ``n`` elements.
pub(crate) unsafe fn slice_in<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 || p.is_null() {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}

#[no_mangle]
pub extern "C" fn stallwalk_abi() -> u32 {
    ABI
}

/// (register-only passes walked, of them walked in full beside them by
/// STALLWALK_REGPASS_CHECK) in this process, into ``out[0..2]``.
///
/// # Safety
/// ``out`` must hold two u64.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_reg_passes(out: *mut u64) {
    if !out.is_null() {
        *out = REG_PASSES.load(Ordering::Relaxed);
        *out.add(1) = REG_CHECKS.load(Ordering::Relaxed);
    }
}

/// Writes the 64-byte lowercase ASCII hex source digest to `out`.
///
/// # Safety
/// `out` must point at 64 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_src_hash(out: *mut u8) {
    if out.is_null() {
        return;
    }
    let s = env!("NATIVE_SRC_HASH").as_bytes();
    let n = s.len().min(64);
    std::ptr::copy_nonoverlapping(s.as_ptr(), out, n);
}

/// Writes an owned vector out to FFI `(out_ptr, out_len)` and forgets ownership for `stallwalk_free`.
unsafe fn emit_slice<T>(out_ptr: *mut *mut T, out_len: *mut usize, vals: Vec<T>) {
    let mut b = vals.into_boxed_slice();
    *out_len = b.len();
    *out_ptr = b.as_mut_ptr();
    std::mem::forget(b);
}

/// Writes the 64-char reference sha into `out` (64 bytes).
///
/// # Safety
/// `out` must point at 64 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_ref_sha(out: *mut u8) {
    if out.is_null() {
        return;
    }
    let s = REF_SHA.trim().as_bytes();
    let n = s.len().min(64);
    std::ptr::copy_nonoverlapping(s.as_ptr(), out, n);
}

/// Runs verify_kernel's walk.  Returns 0 and the output, or a negative code
/// (-1 a refusal, -2 a panic; its text in the string buffer) when Python
/// must run the walk.  Output ints: [path flag, asked, n_recs, n_routes,
/// callback nanoseconds,
/// recs (9 i64 each: kind, row, producer, reg, sp, floor, route, key,
/// pass), routes (3 i64 each: parent, source, target)].
///
/// # Safety
/// The pointers must be valid for the given lengths; the outputs must be
/// released with `stallwalk_free`.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_verify(
    inp: *const i64,
    n: usize,
    cb: Cb,
    out_ints: *mut *mut i64,
    out_n: *mut usize,
    out_str: *mut *mut u8,
    out_str_len: *mut usize,
) -> i32 {
    if out_ints.is_null()
        || out_n.is_null()
        || out_str.is_null()
        || out_str_len.is_null()
        || (n > 0 && inp.is_null())
    {
        if !out_ints.is_null() {
            *out_ints = std::ptr::null_mut();
        }
        if !out_n.is_null() {
            *out_n = 0;
        }
        if !out_str.is_null() {
            *out_str = std::ptr::null_mut();
        }
        if !out_str_len.is_null() {
            *out_str_len = 0;
        }
        return -1;
    }
    let raw = slice_in(inp, n);
    let res = std::panic::catch_unwind(|| run_verify(raw, cb));
    let mut ints: Vec<i64> = Vec::new();
    let mut s: Vec<u8> = Vec::new();
    let code = match res {
        Ok(Ok(out)) => {
            ints.extend_from_slice(&[
                out.path as i64,
                out.asked as i64,
                out.recs.len() as i64,
                out.routes.len() as i64,
                out.cb_ns as i64,
            ]);
            for r in &out.recs {
                ints.extend_from_slice(&[r.kind, r.c, r.prod, r.reg, r.sp, r.fl, r.route as i64, r.key, r.pass]);
            }
            for &(p, a, b) in &out.routes {
                ints.extend_from_slice(&[p as i64, a as i64, b as i64]);
            }
            ints.push(out.bounds.len() as i64);
            for &(p, r, v) in &out.bounds {
                ints.extend_from_slice(&[p, r, v]);
            }
            ints.push(out.plan.len() as i64);
            for row in &out.plan { ints.extend_from_slice(row); }
            0
        }
        Ok(Err(Refusal(why))) => {
            s.extend_from_slice(why.as_bytes());
            -1
        }
        Err(_) => {
            s.extend_from_slice(b"panic");
            -2
        }
    };
    emit_slice(out_ints, out_n, ints);
    emit_slice(out_str, out_str_len, s);
    code
}

/// Releases a call's outputs: the int array and the string buffer it returned.
///
/// # Safety
/// Each non-null pointer and its length must be what such a call returned,
/// released once.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_free(ints: *mut i64, n: usize, s: *mut u8, sn: usize) {
    if !ints.is_null() {
        drop(Box::from_raw(std::slice::from_raw_parts_mut(ints, n)));
    }
    if !s.is_null() {
        drop(Box::from_raw(std::slice::from_raw_parts_mut(s, sn)));
    }
}

/// Starts repair_schedule's native walk for one call (packed kernel ``inp`` and
/// the floor callback). Returns a handle, or null when the input is refused.
///
/// # Safety
/// `inp` must be valid for `n` i64.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_repair_new(inp: *const i64, n: usize, cb: Cb) -> *mut Repair {
    let raw = slice_in(inp, n).to_vec();
    let res = std::panic::catch_unwind(move || -> Res<Repair> {
        let inp = Input::parse(&raw)?;
        let k = K::new(&inp)?;
        let preds = k.stall.to_vec();
        drop(k);
        Ok(Repair {
            raw: raw.clone(),
            sh: Some(new_shared(cb)),
            skipped: HashSet::default(),
            ckpts: Vec::new(),
            kept: None,
            cands: HashMap::default(),
            last: None,
            preds,
            walks: 0,
            rows: 0,
        })
    });
    match res {
        Ok(Ok(r)) => Box::into_raw(Box::new(r)),
        _ => std::ptr::null_mut(),
    }
}

/// One round of repair_schedule's walk: the stalls from the lowest row the last
/// fix raised (``preds``; empty and ``rlo`` -1 when none), and whether the last
/// violation went to ``skipped``. Writes 16 i64 to ``out``: [has a violation,
/// producer, consumer, deficit, kind, key, reg, floor, route, flow break, pass,
/// row, walked, hop count, floors asked, callback ns], and the hops into
/// ``hops`` (room for ``hops_cap`` pairs). 0, or -1 refused (kind in out[0]:
/// 1 callback, 2 shape, 3 layout, 5 regpass, 4 anything else, and 0 when the
/// violation's hops do not fit ``hops_cap``) / -2 panic. A refused or panicked
/// round spends the handle. A null ``h`` or ``out``, or a null ``hops`` with a
/// nonzero ``hops_cap``, returns -1 at once, with ``out`` untouched and the
/// handle as it was.
///
/// # Safety
/// `h` must come from `stallwalk_repair_new`; the buffers must be valid.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_repair_round(
    h: *mut Repair,
    preds: *const i64,
    n: usize,
    rlo: i64,
    skipped_last: i32,
    out: *mut i64,
    hops: *mut i64,
    hops_cap: usize,
) -> i32 {
    if h.is_null() || out.is_null() || (hops.is_null() && hops_cap != 0) {
        return -1;
    }
    let rep = &mut *h;
    let p = slice_in(preds, n);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rep.round(p, rlo, skipped_last != 0)));
    let o = std::slice::from_raw_parts_mut(out, 16);
    match res {
        Ok(Ok(r)) => {
            let Some(sh) = rep.sh.as_ref() else {
                return -1;
            };
            for x in o.iter_mut() {
                *x = 0;
            }
            o[10] = r.pass;
            o[11] = r.row;
            o[12] = r.walked as i64;
            o[14] = sh.floors.asked as i64;
            o[15] = sh.floors.cb_ns as i64;
            if let Some(v) = r.viol {
                let hs = sh.routes.hops(v.route);
                if hs.len() > hops_cap {
                    rep.sh = None;
                    return -1;
                }
                if !hs.is_empty() {
                    let hb = std::slice::from_raw_parts_mut(hops, 2 * hs.len());
                    for (j, (s, d)) in hs.iter().enumerate() {
                        hb[2 * j] = *s as i64;
                        hb[2 * j + 1] = *d as i64;
                    }
                }
                o[0] = 1;
                o[1] = v.p;
                o[2] = v.c;
                o[3] = v.deficit;
                o[4] = v.kind;
                o[5] = v.key;
                o[6] = v.reg;
                o[7] = v.floor;
                o[8] = v.route as i64;
                o[9] = v.brk as i64;
                o[13] = hs.len() as i64;
            }
            0
        }
        Ok(Err(Refusal(why))) => {
            // the refusal's kind in out[0]: 1 callback, 2 shape, 3 layout,
            // 5 regpass (STALLWALK_REGPASS_CHECK), 4 anything else
            o[0] = if why.starts_with("callback:") {
                1
            } else if why.starts_with("shape:") {
                2
            } else if why.starts_with("layout:") {
                3
            } else if why.starts_with("regpass:") {
                5
            } else {
                4
            };
            rep.sh = None;
            -1
        }
        Err(_) => {
            rep.sh = None;
            -2
        }
    }
}

/// The rows this repair handle's walks have walked so far, full and register-only passes alike
/// (``Shared::rows_walked``); -1 for a null handle. repair_schedule's work budget reads it after
/// each round (ABI 9).
///
/// # Safety
/// `h` must be null or come from `stallwalk_repair_new`.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_repair_rows(h: *mut Repair) -> i64 {
    if h.is_null() {
        return -1;
    }
    match (*h).sh.as_ref() {
        Some(sh) => sh.rows_walked as i64,
        None => -1,
    }
}

/// Releases a repair handle (null is ignored). With `STALLWALK_PROF` set it
/// first prints the handle's walk counts, unless a refused or panicked round
/// spent them.
///
/// # Safety
/// `h` must be null or come from `stallwalk_repair_new`, released once.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_repair_free(h: *mut Repair) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !h.is_null() {
            let rep = Box::from_raw(h);
            if let (Some(sh), Ok(_)) = (rep.sh.as_ref(), std::env::var("STALLWALK_PROF")) {
                eprintln!(
                    "stallwalk repair walks: {} passes ({} register-only), {} rows walked, {} rows resumed past",
                    sh.passes_run, sh.reg_passes, sh.rows_walked, sh.rows_resumed
                );
            }
            drop(rep);
        }
    }));
}

/// The bounds a repair walk computed from the ``from``-th on: up to ``cap``
/// (producer row, register, bound) triples into ``out``; returns how many it
/// computed in all (-1: a spent/null handle or null output; -2: panic).
///
/// # Safety
/// `h` must come from `stallwalk_repair_new`; `out` must hold `3 * cap` i64.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_repair_bounds(h: *mut Repair, from: usize, out: *mut i64, cap: usize) -> i64 {
    if h.is_null() || (cap > 0 && out.is_null()) {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let rep = &mut *h;
        let sh = match rep.sh.as_ref() {
            Some(sh) => sh,
            None => return -1,
        };
        let log = &sh.hb_log;
        let mut k = 0usize;
        for &(p, r, v) in log.iter().skip(from).take(cap) {
            *out.add(3 * k) = p;
            *out.add(3 * k + 1) = r;
            *out.add(3 * k + 2) = v;
            k += 1;
        }
        log.len() as i64
    }))
    .unwrap_or(-2)
}

/// floor_bound for every write slot in slot order, with its own memo (by pkey,
/// as floor_bound's): the shadow's and the tests' per-slot check. One bound per
/// slot into ``out`` (room for ``cap``), the count answered into ``done``: all
/// (0), or those before a callback refusal (-1). -2 panic.
///
/// # Safety
/// `inp` must be valid for `n` i64, `out` for `cap` i64, `done` for one usize.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_bounds(inp: *const i64, n: usize, cb: Cb, out: *mut i64, cap: usize, done: *mut usize) -> i32 {
    if done.is_null() {
        return -1;
    }
    *done = 0;
    if (n > 0 && inp.is_null()) || (cap > 0 && out.is_null()) {
        return -1;
    }
    let raw = slice_in(inp, n);
    let res = std::panic::catch_unwind(|| -> (Vec<i64>, bool) {
        let mut vals = Vec::new();
        let inp = match Input::parse(raw) {
            Ok(i) => i,
            Err(_) => return (vals, false),
        };
        let k = match K::new(&inp) {
            Ok(k) => k,
            Err(_) => return (vals, false),
        };
        let mut floors = Floors { cb, memo: HashMap::default(), asked: 0, cb_ns: 0, compile_probe: false, plan: Vec::new() };
        let mut memo: HashMap<i64, i64> = HashMap::default();
        for p in 0..k.n {
            let a = k.writes_off[p] as usize;
            let b = k.writes_off[p + 1] as usize;
            for slot in a..b {
                let pid = k.w_hbpid[slot];
                let v = match memo.get(&pid) {
                    Some(v) => *v,
                    None => match bound_of(&k, &mut floors, slot, p as i64, k.writes[slot]) {
                        Ok(v) => {
                            memo.insert(pid, v);
                            v
                        }
                        Err(_) => return (vals, false),
                    },
                };
                vals.push(v);
            }
        }
        (vals, true)
    });
    match res {
        Ok((vals, all)) => {
            if vals.len() > cap {
                return -1;
            }
            for (x, v) in vals.iter().enumerate() {
                *out.add(x) = *v;
            }
            *done = vals.len();
            if all {
                0
            } else {
                -1
            }
        }
        Err(_) => -2,
    }
}

/// Filter a retained compiled verify output. Queries from older passes remain
/// observable even when only the last pass's hazards are returned.
///
/// # Safety
/// Every non-null pointer must be valid for its length. Release the output with
/// `stallwalk_free`.
#[no_mangle]
pub unsafe extern "C" fn stallwalk_plan_filter(
    inp: *const i64, n: usize, focus: i64,
    active: *const i64, na: usize, marks: *const i64, nm: usize,
    weights: *const i64, nw: usize, check_spacing: i32,
    out: *mut *mut i64, out_n: *mut usize,
) -> i32 {
    if out.is_null()
        || out_n.is_null()
        || (n > 0 && inp.is_null())
        || (na > 0 && active.is_null())
        || (nm > 0 && marks.is_null())
        || (nw > 0 && weights.is_null())
    {
        return -1;
    }
    *out = std::ptr::null_mut();
    *out_n = 0;
    let result = std::panic::catch_unwind(|| -> Res<Vec<i64>> {
        let v = slice_in(inp, n);
        let a = slice_in(active, na);
        let m = slice_in(marks, nm);
        let weights = slice_in(weights, nw);
        if v.len() < 5 || v[2] < 0 || v[3] < 1 || nm % 3 != 0
            || focus < 0 || focus as usize >= a.len() || weights.len() != a.len()
            || weights.iter().any(|&x| x < 0 || x >= (1i64 << 40)) {
            return refuse("plan filter shape");
        }
        let nr = v[2] as usize;
        let nt = v[3] as usize;
        let rend = 5usize.checked_add(nr.checked_mul(9).ok_or_else(|| Refusal("plan record overflow".into()))?)
            .ok_or_else(|| Refusal("plan overflow".into()))?;
        let tend = rend.checked_add(nt.checked_mul(3).ok_or_else(|| Refusal("plan route overflow".into()))?)
            .ok_or_else(|| Refusal("plan overflow".into()))?;
        if tend > v.len() { return refuse("plan truncated"); }
        let rec = &v[5..rend];
        let rt = &v[rend..tend];
        let wanted: HashSet<(i64, i64, i64)> = m.chunks_exact(3).map(|r| (r[0], r[1], r[2])).collect();
        let last = rec.chunks_exact(9).map(|r| r[8]).max().unwrap_or(-1);
        let mut prefix = vec![0i64];
        for &w in weights {
            prefix.push(prefix.last().copied().unwrap_or(0).checked_add(w).ok_or_else(|| Refusal("plan spacing overflow".into()))?);
        }
        let distance = |p: i64, c: i64| if p < c { prefix[c as usize] - prefix[p as usize] } else { 0 };
        let mut first = vec![0i64; nt];
        let mut end = vec![0i64; nt];
        let mut middle = vec![false; nt];
        let mut cost = vec![0i64; nt];
        for i in 1..nt {
            let par = rt[3 * i]; let s = rt[3 * i + 1]; let d = rt[3 * i + 2];
            if par < 0 || par as usize >= i || s < 0 || d < 0
                || s as usize >= a.len() || d as usize >= a.len() {
                return refuse("plan route parent or endpoint");
            }
            let p = par as usize;
            first[i] = if p == 0 { s } else { first[p] };
            end[i] = d;
            middle[i] = p != 0 && (middle[p] || (end[p] <= focus && focus <= s));
            if p != 0 {
                cost[i] = cost[p].checked_add(distance(end[p], s + 1))
                    .ok_or_else(|| Refusal("plan route spacing overflow".into()))?;
            }
        }
        let mut selected = Vec::new();
        let mut queries = HashSet::default();
        for (idx, r) in rec.chunks_exact(9).enumerate() {
            let kind = r[0]; let x = r[1]; let p = r[2]; let reg = r[3];
            let sp = r[4]; let fl = r[5]; let ri = r[6]; let pas = r[8];
            if p < 0 || x < 0 || p as usize >= a.len() || x as usize >= a.len()
                || ri < 0 || ri as usize >= nt {
                return refuse("plan record row");
            }
            let marker = kind == R_RAW && wanted.contains(&(p, x, reg));
            let ri = ri as usize;
            let mut crossing = if kind == R_BAR {
                p <= focus && focus < x + if sp == distance(p, x + 1) { 1 } else { 0 }
            } else if ri == 0 { p <= focus && focus < x }
            else { (p <= focus && focus <= first[ri]) || middle[ri] || (end[ri] <= focus && focus < x) };
            if check_spacing != 0 && kind != R_BAR && !crossing {
                let path_cost = if ri == 0 { distance(p, x) } else {
                    distance(p, first[ri] + 1).checked_add(cost[ri])
                        .and_then(|v| v.checked_add(distance(end[ri], x)))
                        .ok_or_else(|| Refusal("plan path spacing overflow".into()))?
                };
                crossing = sp != path_cost;
            }
            if !crossing && !marker { continue; }
            if kind != R_BAR && !marker {
                let target = if pas < 0 { rt[3 * ri + 1] } else { x };
                if target < 0 || target as usize >= a.len() { return refuse("plan opaque row"); }
                if a[p as usize] == 0 || a[target as usize] == 0 { continue; }
            }
            if fl >= (1i64 << 50) { queries.insert(fl); }
            if pas < 0 || pas == last || marker { selected.push((9 * idx) as i64); }
        }
        let mut q: Vec<i64> = queries.into_iter().collect(); q.sort_unstable();
        let mut result = vec![selected.len() as i64, q.len() as i64, last];
        result.extend(selected); result.extend(q); Ok(result)
    });
    match result {
        Ok(Ok(v)) => {
            emit_slice(out, out_n, v);
            0
        }
        _ => -1,
    }
}

#[cfg(test)]
mod ffi_tests {
    use super::*;

    unsafe extern "C" fn dummy_cb(
        _k: i32, _a: i64, _b: i64, _c: i64, _d: i32, _e: i32, _out: *mut i64,
    ) {
    }

    #[test]
    fn null_repair_handle_is_rejected_without_ub() {
        let mut out = [0i64; 3];
        unsafe {
            stallwalk_repair_free(std::ptr::null_mut());
            assert_eq!(stallwalk_repair_bounds(std::ptr::null_mut(), 0, out.as_mut_ptr(), 1), -1);
            assert_eq!(stallwalk_repair_bounds(std::ptr::null_mut(), 0, std::ptr::null_mut(), 1), -1);
        }
    }

    #[test]
    fn early_refusals_zero_out_params() {
        let mut out_ints: *mut i64 = 1usize as *mut i64;
        let mut out_n: usize = 99;
        let mut out_str: *mut u8 = 1usize as *mut u8;
        let mut out_str_len: usize = 77;
        let mut done: usize = 55;
        unsafe {
            assert_eq!(
                stallwalk_verify(
                    std::ptr::null(),
                    1,
                    dummy_cb,
                    &mut out_ints,
                    &mut out_n,
                    &mut out_str,
                    &mut out_str_len,
                ),
                -1
            );
            assert!(out_ints.is_null());
            assert_eq!(out_n, 0);
            assert!(out_str.is_null());
            assert_eq!(out_str_len, 0);

            assert_eq!(
                stallwalk_bounds(std::ptr::null(), 1, dummy_cb, std::ptr::null_mut(), 0, &mut done),
                -1
            );
            assert_eq!(done, 0);
        }
    }
}

