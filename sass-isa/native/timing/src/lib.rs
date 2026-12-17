// Copyright (c) 2026 Aroun Demeure
//! C ABI and entry points for `libtiming`, the native twin of `sass-isa/timing/resolve.py`
//! and `sass-isa/timing/contract.py`.

pub mod contract;
pub mod json;
pub mod law;
pub mod ready;
pub mod roles;
pub mod store;

use std::collections::HashSet;
use std::mem::ManuallyDrop;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::json::{MarshalWriter, Value};
use crate::law::{
    answer_memo, guard_read_cached, load_busy_cached, load_level_cached, pred_result_cached, resolve_cached,
    upred_result_from_e,
};
use crate::ready::{mma_in_cached, pair_readiness_cached, raw_ready_packed_memo};
use crate::store::{global_store, make_answer_key, StoreError, RACY_NS_DEFAULT};

pub const ABI: u32 = 1;
pub const REF_SHA: &str = include_str!("../REF_SHA");
const NATIVE_SRC_HASH: &str = env!("NATIVE_SRC_HASH");

#[no_mangle]
pub extern "C" fn timing_abi() -> u32 {
    ABI
}

/// Write the 64-byte hex SHA-256 of `src/**/*.rs` + NUL into `out` (>= 65 bytes).
///
/// # Safety
/// `out` must point to at least 65 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn timing_src_hash(out: *mut c_char) {
    if out.is_null() {
        return;
    }
    let b = NATIVE_SRC_HASH.as_bytes();
    let n = b.len().min(64);
    std::ptr::copy_nonoverlapping(b.as_ptr(), out as *mut u8, n);
    *(out as *mut u8).add(n) = 0;
}

/// Write the 64-byte hex `REF_SHA` + NUL into `out` (>= 65 bytes).
///
/// # Safety
/// `out` must point to at least 65 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn timing_ref_sha(out: *mut c_char) {
    if out.is_null() {
        return;
    }
    let trimmed = REF_SHA.trim();
    let b = trimmed.as_bytes();
    let n = b.len().min(64);
    std::ptr::copy_nonoverlapping(b.as_ptr(), out as *mut u8, n);
    *(out as *mut u8).add(n) = 0;
}

/// Free a buffer returned by a `timing_*` FFI call.
///
/// # Safety
/// `ptr`, `len`, and `cap` must come from one `timing_*` call and be freed once.
#[no_mangle]
pub unsafe extern "C" fn timing_free(ptr: *mut u8, len: usize, cap: usize) {
    if !ptr.is_null() && cap > 0 {
        drop(Vec::from_raw_parts(ptr, len, cap));
    }
}

/// Drop cached parses for `path` in `TimingStore`.
///
/// # Safety
/// `path_ptr` must be valid UTF-8 for `path_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn timing_forget(path_ptr: *const u8, path_len: usize) {
    let path = slice_str(path_ptr, path_len).unwrap_or("");
    if let Ok(mut st) = global_store().lock() {
        st.forget(path);
    }
}

/// Write the identities of the law, the arch's catalog, identical.json and the donor's catalog that a resolve
/// answered from into `out` (17 i64s): out[0] is 1, then four (mtime_ns, size, ino, ctime_ns) rows (each value's
/// bits, so an inode past i64::MAX wraps as Python's ctypes.c_int64 wraps it), -1 in every field of a file it did
/// not read; or out[0] is 0 when one of the files was read while it changed, so there is nothing to key under.
/// Python keeps libtiming's answer in its memo only when these are the identities its key names, so a path that
/// named another file during the call never leaves that file's answer under the key (resolve._resolve_py).
unsafe fn write_idents(ids: Option<[Option<store::FileIdent>; 4]>, out: *mut i64) {
    if out.is_null() {
        return;
    }
    let Some(ids) = ids else {
        *out = 0;
        return;
    };
    *out = 1;
    for (i, id) in ids.iter().enumerate() {
        let row = match id {
            Some(f) => [f.mtime_ns as i64, f.size as i64, f.ino as i64, f.ctime_ns as i64],
            None => [-1; 4],
        };
        for (j, x) in row.iter().enumerate() {
            *out.add(1 + i * 4 + j) = *x;
        }
    }
}

unsafe fn slice_bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    }
}

unsafe fn slice_str<'a>(ptr: *const u8, len: usize) -> Result<&'a str, StoreError> {
    std::str::from_utf8(slice_bytes(ptr, len))
        .map_err(|_| StoreError::Json("invalid UTF-8 argument".to_owned()))
}

unsafe fn opt_str<'a>(ptr: *const u8, len: usize) -> Result<Option<&'a str>, StoreError> {
    if ptr.is_null() {
        Ok(None)
    } else {
        slice_str(ptr, len).map(Some)
    }
}

unsafe fn write_donor(
    donor: Option<&str>,
    donor_buf: *mut u8,
    donor_cap: usize,
    donor_len: *mut usize,
) {
    if donor_len.is_null() {
        return;
    }
    if let Some(d) = donor {
        let b = d.as_bytes();
        let n = b.len().min(donor_cap);
        if !donor_buf.is_null() && n > 0 {
            std::ptr::copy_nonoverlapping(b.as_ptr(), donor_buf, n);
        }
        *donor_len = n;
    } else {
        *donor_len = 0;
    }
}

unsafe fn send_vec(
    buf: Vec<u8>,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) {
    let mut b = ManuallyDrop::new(buf);
    *out_buf = b.as_mut_ptr();
    *out_len = b.len();
    *out_cap = b.capacity();
}

unsafe fn return_result(
    res: std::thread::Result<Result<Option<Vec<u8>>, StoreError>>,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    if out_buf.is_null() || out_len.is_null() || out_cap.is_null() {
        return -1;
    }
    match res {
        Ok(Ok(Some(buf))) => {
            send_vec(buf, out_buf, out_len, out_cap);
            0
        }
        Ok(Ok(None)) => {
            *out_buf = std::ptr::null_mut();
            *out_len = 0;
            *out_cap = 0;
            2
        }
        Ok(Err(StoreError::NotFound(msg))) => {
            send_vec(msg.into_bytes(), out_buf, out_len, out_cap);
            1
        }
        Ok(Err(StoreError::Law(msg))) => {
            send_vec(msg.into_bytes(), out_buf, out_len, out_cap);
            3
        }
        Ok(Err(StoreError::Json(msg))) => {
            send_vec(msg.into_bytes(), out_buf, out_len, out_cap);
            4
        }
        Ok(Err(StoreError::Io(msg))) => {
            send_vec(msg.into_bytes(), out_buf, out_len, out_cap);
            5
        }
        Err(_) => -1,
    }
}

fn marshal_val(v: &Value) -> Vec<u8> {
    let mut mw = MarshalWriter::new();
    mw.write_value(v);
    mw.buf
}

fn parse_marks(ptr: *const u8, len: usize) -> HashSet<String> {
    let b = unsafe { slice_bytes(ptr, len) };
    if b.is_empty() {
        return HashSet::new();
    }
    let mut out = HashSet::new();
    if let Ok(s) = std::str::from_utf8(b) {
        for part in s.split('\x00') {
            if !part.is_empty() {
                out.insert(part.to_owned());
            }
        }
    }
    out
}

/// Full `resolve(arch, mnemonic, text, path, root)` encoded as CPython marshal v4 bytes, and the identities of the
/// files it answered from in `idents_out` (write_idents), written in the same call under the store's lock, so no
/// other call can change them in between.
///
/// # Safety
/// Input pointers must be valid for their lengths; output pointers writable; `idents_out` null or 17 i64s.
#[no_mangle]
pub unsafe extern "C" fn timing_resolve_packed(
    law_ptr: *const u8,
    law_len: usize,
    base_ptr: *const u8,
    base_len: usize,
    arch_ptr: *const u8,
    arch_len: usize,
    mn_ptr: *const u8,
    mn_len: usize,
    text_ptr: *const u8,
    text_len: usize,
    racy_ns: i64,
    donor_buf: *mut u8,
    donor_cap: usize,
    donor_len: *mut usize,
    idents_out: *mut i64,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let law_path = slice_str(law_ptr, law_len)?;
        let base = slice_str(base_ptr, base_len)?;
        let arch = slice_str(arch_ptr, arch_len)?;
        let mn = slice_str(mn_ptr, mn_len)?;
        let text = opt_str(text_ptr, text_len)?;
        let racy = if racy_ns < 0 { RACY_NS_DEFAULT } else { racy_ns as i128 };
        let mut st = global_store()
            .lock()
            .map_err(|_| StoreError::Io("store lock poisoned".to_owned()))?;
        let (_val, mbytes, donor) = resolve_cached(&mut st, law_path, base, arch, mn, text, racy)?;
        write_idents(st.last_resolve_idents, idents_out);
        write_donor(donor.as_deref(), donor_buf, donor_cap, donor_len);
        Ok(Some(mbytes.as_ref().clone()))
    }));
    return_result(r, out_buf, out_len, out_cap)
}

/// Full `pair_readiness(arch, prod_text, cons_text, reg, prod_marks, cons_marks)` as marshal v4 bytes.
///
/// # Safety
/// Input pointers must be valid for their lengths; output pointers writable.
#[no_mangle]
pub unsafe extern "C" fn timing_pair_readiness(
    law_ptr: *const u8,
    law_len: usize,
    base_ptr: *const u8,
    base_len: usize,
    arch_ptr: *const u8,
    arch_len: usize,
    prod_ptr: *const u8,
    prod_len: usize,
    cons_ptr: *const u8,
    cons_len: usize,
    reg_ptr: *const u8,
    reg_len: usize,
    pw_ptr: *const u8,
    pw_len: usize,
    pr_ptr: *const u8,
    pr_len: usize,
    cw_ptr: *const u8,
    cw_len: usize,
    cr_ptr: *const u8,
    cr_len: usize,
    donor_buf: *mut u8,
    donor_cap: usize,
    donor_len: *mut usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let law_path = slice_str(law_ptr, law_len)?;
        let base = slice_str(base_ptr, base_len)?;
        let arch = slice_str(arch_ptr, arch_len)?;
        let prod = slice_str(prod_ptr, prod_len)?;
        let cons = slice_str(cons_ptr, cons_len)?;
        let reg = slice_str(reg_ptr, reg_len)?;
        let pw = parse_marks(pw_ptr, pw_len);
        let pr = parse_marks(pr_ptr, pr_len);
        let cw = parse_marks(cw_ptr, cw_len);
        let cr = parse_marks(cr_ptr, cr_len);
        let mut st = global_store()
            .lock()
            .map_err(|_| StoreError::Io("store lock poisoned".to_owned()))?;
        let (ans, pdonor, _) = pair_readiness_cached(
            &mut st, law_path, base, arch, prod, cons, reg, &pw, &pr, &cw, &cr,
        )?;
        write_donor(pdonor.as_deref(), donor_buf, donor_cap, donor_len);
        Ok(ans.map(|v| marshal_val(&v)))
    }));
    return_result(r, out_buf, out_len, out_cap)
}

/// Full `raw_ready(arch, prod_text, cons_text, reg, guard, prod_marks, cons_marks)` as marshal v4 bytes.
///
/// # Safety
/// Input pointers must be valid for their lengths; output pointers writable.
#[no_mangle]
pub unsafe extern "C" fn timing_raw_ready_packed(
    law_ptr: *const u8,
    law_len: usize,
    base_ptr: *const u8,
    base_len: usize,
    arch_ptr: *const u8,
    arch_len: usize,
    prod_ptr: *const u8,
    prod_len: usize,
    cons_ptr: *const u8,
    cons_len: usize,
    reg_ptr: *const u8,
    reg_len: usize,
    guard: i32,
    pw_ptr: *const u8,
    pw_len: usize,
    pr_ptr: *const u8,
    pr_len: usize,
    cw_ptr: *const u8,
    cw_len: usize,
    cr_ptr: *const u8,
    cr_len: usize,
    donor1_buf: *mut u8,
    donor1_cap: usize,
    donor1_len: *mut usize,
    donor2_buf: *mut u8,
    donor2_cap: usize,
    donor2_len: *mut usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let law_path = slice_str(law_ptr, law_len)?;
        let base = slice_str(base_ptr, base_len)?;
        let arch = slice_str(arch_ptr, arch_len)?;
        let prod = slice_str(prod_ptr, prod_len)?;
        let cons = slice_str(cons_ptr, cons_len)?;
        let reg = slice_str(reg_ptr, reg_len)?;
        let pw = parse_marks(pw_ptr, pw_len);
        let pr = parse_marks(pr_ptr, pr_len);
        let cw = parse_marks(cw_ptr, cw_len);
        let cr = parse_marks(cr_ptr, cr_len);
        let mut st = global_store()
            .lock()
            .map_err(|_| StoreError::Io("store lock poisoned".to_owned()))?;
        let (bytes, pdonor, cdonor) = raw_ready_packed_memo(
            &mut st,
            law_path,
            base,
            arch,
            prod,
            cons,
            reg,
            guard != 0,
            &pw,
            &pr,
            &cw,
            &cr,
        )?;
        write_donor(pdonor.as_deref(), donor1_buf, donor1_cap, donor1_len);
        write_donor(cdonor.as_deref(), donor2_buf, donor2_cap, donor2_len);
        Ok(bytes)
    }));
    return_result(r, out_buf, out_len, out_cap)
}

#[no_mangle]
pub unsafe extern "C" fn timing_guard_read_packed(
    law_ptr: *const u8,
    law_len: usize,
    base_ptr: *const u8,
    base_len: usize,
    arch_ptr: *const u8,
    arch_len: usize,
    cons_ptr: *const u8,
    cons_len: usize,
    prod_ptr: *const u8,
    prod_len: usize,
    donor_buf: *mut u8,
    donor_cap: usize,
    donor_len: *mut usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let law_path = slice_str(law_ptr, law_len)?;
        let base = slice_str(base_ptr, base_len)?;
        let arch = slice_str(arch_ptr, arch_len)?;
        let cons = slice_str(cons_ptr, cons_len)?;
        let prod = slice_str(prod_ptr, prod_len)?;
        let mut st = global_store()
            .lock()
            .map_err(|_| StoreError::Io("store lock poisoned".to_owned()))?;
        let key = make_answer_key('g', &[law_path, base, arch, cons, prod]);
        let (bytes, donor) = answer_memo(&mut st, key, |st| guard_read_cached(st, law_path, base, arch, cons, prod))?;
        write_donor(donor.as_deref(), donor_buf, donor_cap, donor_len);
        Ok(bytes)
    }));
    return_result(r, out_buf, out_len, out_cap)
}

#[no_mangle]
pub unsafe extern "C" fn timing_pred_result_packed(
    law_ptr: *const u8,
    law_len: usize,
    base_ptr: *const u8,
    base_len: usize,
    arch_ptr: *const u8,
    arch_len: usize,
    mn_ptr: *const u8,
    mn_len: usize,
    donor_buf: *mut u8,
    donor_cap: usize,
    donor_len: *mut usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let law_path = slice_str(law_ptr, law_len)?;
        let base = slice_str(base_ptr, base_len)?;
        let arch = slice_str(arch_ptr, arch_len)?;
        let mn = slice_str(mn_ptr, mn_len)?;
        let mut st = global_store()
            .lock()
            .map_err(|_| StoreError::Io("store lock poisoned".to_owned()))?;
        let key = make_answer_key('p', &[law_path, base, arch, mn]);
        let (bytes, donor) = answer_memo(&mut st, key, |st| {
            pred_result_cached(st, law_path, base, arch, mn).map(|(ans, donor)| (Some(ans), donor))
        })?;
        write_donor(donor.as_deref(), donor_buf, donor_cap, donor_len);
        Ok(bytes)
    }));
    return_result(r, out_buf, out_len, out_cap)
}

#[no_mangle]
pub unsafe extern "C" fn timing_upred_result_packed(
    law_ptr: *const u8,
    law_len: usize,
    arch_ptr: *const u8,
    arch_len: usize,
    mn_ptr: *const u8,
    mn_len: usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let law_path = slice_str(law_ptr, law_len)?;
        let arch = slice_str(arch_ptr, arch_len)?;
        let mn = slice_str(mn_ptr, mn_len)?;
        let mut st = global_store()
            .lock()
            .map_err(|_| StoreError::Io("store lock poisoned".to_owned()))?;
        let key = make_answer_key('u', &[law_path, arch, mn]);
        let (bytes, _) = answer_memo(&mut st, key, |st| {
            let (_, law_doc, _) = st.load_law(law_path, RACY_NS_DEFAULT)?;
            let empty = Value::Object(crate::json::Map::new());
            let e = law_doc
                .root
                .get("archs")
                .and_then(|a| a.get(arch))
                .unwrap_or(&empty);
            Ok((Some(Value::Object(upred_result_from_e(e, mn)?)), None))
        })?;
        Ok(bytes)
    }));
    return_result(r, out_buf, out_len, out_cap)
}

#[no_mangle]
pub unsafe extern "C" fn timing_mma_in_packed(
    law_ptr: *const u8,
    law_len: usize,
    base_ptr: *const u8,
    base_len: usize,
    arch_ptr: *const u8,
    arch_len: usize,
    mn_ptr: *const u8,
    mn_len: usize,
    donor_buf: *mut u8,
    donor_cap: usize,
    donor_len: *mut usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let law_path = slice_str(law_ptr, law_len)?;
        let base = slice_str(base_ptr, base_len)?;
        let arch = slice_str(arch_ptr, arch_len)?;
        let mn = slice_str(mn_ptr, mn_len)?;
        let mut st = global_store()
            .lock()
            .map_err(|_| StoreError::Io("store lock poisoned".to_owned()))?;
        let (ans, donor) = mma_in_cached(&mut st, law_path, base, arch, mn)?;
        write_donor(donor.as_deref(), donor_buf, donor_cap, donor_len);
        Ok(Some(marshal_val(&ans)))
    }));
    return_result(r, out_buf, out_len, out_cap)
}

#[no_mangle]
pub unsafe extern "C" fn timing_load_level_packed(
    law_ptr: *const u8,
    law_len: usize,
    base_ptr: *const u8,
    base_len: usize,
    arch_ptr: *const u8,
    arch_len: usize,
    mn_ptr: *const u8,
    mn_len: usize,
    level_ptr: *const u8,
    level_len: usize,
    lines: i64,
    donor_buf: *mut u8,
    donor_cap: usize,
    donor_len: *mut usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let law_path = slice_str(law_ptr, law_len)?;
        let base = slice_str(base_ptr, base_len)?;
        let arch = slice_str(arch_ptr, arch_len)?;
        let mn = slice_str(mn_ptr, mn_len)?;
        let level = slice_str(level_ptr, level_len)?;
        let lines_opt = if lines < 0 { None } else { Some(lines) };
        let mut st = global_store()
            .lock()
            .map_err(|_| StoreError::Io("store lock poisoned".to_owned()))?;
        let (ans, donor) =
            load_level_cached(&mut st, law_path, base, arch, mn, level, lines_opt)?;
        write_donor(donor.as_deref(), donor_buf, donor_cap, donor_len);
        Ok(Some(marshal_val(&ans)))
    }));
    return_result(r, out_buf, out_len, out_cap)
}

#[no_mangle]
pub unsafe extern "C" fn timing_load_busy_packed(
    law_ptr: *const u8,
    law_len: usize,
    base_ptr: *const u8,
    base_len: usize,
    arch_ptr: *const u8,
    arch_len: usize,
    mn_ptr: *const u8,
    mn_len: usize,
    level_ptr: *const u8,
    level_len: usize,
    lines: i64,
    donor_buf: *mut u8,
    donor_cap: usize,
    donor_len: *mut usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let law_path = slice_str(law_ptr, law_len)?;
        let base = slice_str(base_ptr, base_len)?;
        let arch = slice_str(arch_ptr, arch_len)?;
        let mn = slice_str(mn_ptr, mn_len)?;
        let level = slice_str(level_ptr, level_len)?;
        let lines_opt = if lines < 0 { None } else { Some(lines) };
        let mut st = global_store()
            .lock()
            .map_err(|_| StoreError::Io("store lock poisoned".to_owned()))?;
        let (ans, donor) =
            load_busy_cached(&mut st, law_path, base, arch, mn, level, lines_opt)?;
        write_donor(donor.as_deref(), donor_buf, donor_cap, donor_len);
        Ok(Some(marshal_val(&ans)))
    }));
    return_result(r, out_buf, out_len, out_cap)
}

/// Build `contract.Floors` payload as CPython marshal v4 bytes.
///
/// # Safety
/// Input pointers must be valid for their lengths; output pointers writable.
#[no_mangle]
pub unsafe extern "C" fn timing_contract_floors_packed(
    arch_ptr: *const u8,
    arch_len: usize,
    pf_ptr: *const u8,
    pf_len: usize,
    ps_ptr: *const u8,
    ps_len: usize,
    pc_ptr: *const u8,
    pc_len: usize,
    pressed: i32,
    clean: i32,
    law_sha_ptr: *const u8,
    law_sha_len: usize,
    win_rule_ptr: *const u8,
    win_rule_len: usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| {
        let arch = slice_str(arch_ptr, arch_len)?;
        let pf = slice_str(pf_ptr, pf_len)?;
        let ps = slice_str(ps_ptr, ps_len)?;
        let pc = opt_str(pc_ptr, pc_len)?;
        let want_ls = opt_str(law_sha_ptr, law_sha_len)?;
        let want_wr = opt_str(win_rule_ptr, win_rule_len)?;
        contract::build_floors_marshal(
            arch,
            pf,
            ps,
            pc,
            pressed != 0,
            clean != 0,
            want_ls,
            want_wr,
        )
        .map(Some)
        .map_err(StoreError::Json)
    }));
    return_result(r, out_buf, out_len, out_cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_and_surrogates() {
        let raw = br#"{"a": 1, "b": -2.5, "c": "\u03b1\ud83d\ude00", "d": [true, false, null]}"#;
        let v = crate::json::parse(raw).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64(), Some(1));
        assert_eq!(v.get("b").unwrap().as_num_f64(), Some(-2.5));
        assert_eq!(v.get("c").unwrap().as_str(), Some("α😀"));
    }

    #[test]
    fn roles_basic_and_carry() {
        let wr = HashSet::new();
        let rd = HashSet::new();
        let r = roles::operand_roles("@P0 IADD3 R24, P1, R2, R4, RZ;", &wr, &rd);
        assert_eq!(r.mnemonic, "IADD3");
        assert!(r.dests.contains_key("R24"));
        assert!(r.dests.contains_key("P1"));
        assert!(r.srcs.contains_key("R2"));
        assert!(r.srcs.contains_key("R4"));
        assert!(!r.srcs.contains_key("RZ"));

        let r2 = roles::operand_roles("SHFL.IDX PT, R26, R24, R2, 0x1f", &wr, &rd);
        assert_eq!(r2.mnemonic, "SHFL.IDX");
        assert!(r2.dests.contains_key("R26"));
        assert_eq!(r2.sops.len(), 3);
    }

    #[test]
    fn erase_reg_nums_preserves_modifiers() {
        assert_eq!(
            roles::erase_reg_numbers("DFMA.RP R4, R2, -|R6|.reuse, UR12"),
            "DFMA.RP R0, R0, -|R0|.reuse, UR0"
        );
        assert_eq!(
            roles::erase_reg_numbers("LDG.E.64 R4, desc[UR8][R24.64+0x10]"),
            "LDG.E.64 R0, desc[UR0][R0.64+0x10]"
        );
    }

    #[test]
    fn contract_sig_and_md5() {
        assert_eq!(contract::opcode("@!P0 IMAD.WIDE.U32.reuse R4, R2, R3;"), "IMAD.WIDE.U32");
        assert_eq!(contract::sig("IMAD.WIDE.U32"), "IMAD.WIDE");
        assert_eq!(contract::md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
    }

    fn marshal_of(m: crate::json::Map) -> Vec<u8> {
        let mut mw = MarshalWriter::new();
        mw.write_value(&Value::Object(m));
        mw.buf
    }

    /// Python keeps an integer of any size exact, so libtiming refuses one beyond 64 bits rather than
    /// reading it as a float.
    #[test]
    fn an_integer_beyond_64_bits_refuses() {
        assert_eq!(crate::json::parse(b"[9223372036854775807]").unwrap().as_array().unwrap()[0].as_i64(),
                   Some(i64::MAX));
        assert!(crate::json::parse(b"[9223372036854775808]").is_err());
        assert!(crate::json::parse(b"[-9223372036854775809]").is_err());
    }

    /// VOTEU's explicit null is a read its row does not name, as in Python, so the section's value is
    /// drawn with the inferred note, exactly as for a missing key.
    #[test]
    fn an_explicit_null_in_voteus_rule_reads_as_a_missing_key() {
        let e_null = crate::json::parse(br#"{"upredicate": {"data": 5, "voteu": {"data": null, "bra": 2}}}"#).unwrap();
        let e_none = crate::json::parse(br#"{"upredicate": {"data": 5, "voteu": {"bra": 2}}}"#).unwrap();
        let null = upred_result_from_e(&e_null, "VOTEU.ANY").unwrap();
        assert_eq!(null.get("data").and_then(|f| f.get("value")).and_then(Value::as_i64), Some(5));
        assert_eq!(marshal_of(null), marshal_of(upred_result_from_e(&e_none, "VOTEU.ANY").unwrap()));
    }
}
