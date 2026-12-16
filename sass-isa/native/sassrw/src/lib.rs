//! `sassrw` C FFI entrypoint for compact mmap `.srw` store, SASS R/W classification,
//! and operand role mapping.

pub mod classify;
pub mod format;
pub mod parse;
pub mod roles;

use crate::classify::classify_inst;
use crate::format::{hex_decode_sha256, SrwStore};
use crate::parse::RegId;
use crate::roles::{compute_operand_roles, RolesStatus};
use rustc_hash::FxHashSet;
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;

pub const ABI: u32 = 2;

/// The sha256 of the Python this crate ports, stamped by `sassrw_native.py --stamp`;
/// `UNSTAMPED` until then, which never matches a stamp.
pub const REF_SHA: &str = include_str!("../REF_SHA");

const fn fnv1a_step(mut h: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    h
}

/// Every `.rs` file under `src/`, by its path below `src` written with `/`, in sorted order. A
/// new source file must be added here too (the test `sources_name_every_file` checks it).
const SOURCES: [(&str, &[u8]); 5] = [
    ("classify.rs", include_bytes!("classify.rs")),
    ("format.rs", include_bytes!("format.rs")),
    ("lib.rs", include_bytes!("lib.rs")),
    ("parse.rs", include_bytes!("parse.rs")),
    ("roles.rs", include_bytes!("roles.rs")),
];

/// FNV-1a-64 over the framed sources, as `sassrw_native.expected_src_hash` computes it: for
/// each file in `SOURCES`, its path, one NUL, its length as a u64 little-endian, and its bytes.
/// The length says where each file ends, so no file's text can pass for another's start.
pub const SRC_HASH: u64 = {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0;
    while i < SOURCES.len() {
        let (name, text) = SOURCES[i];
        h = fnv1a_step(h, name.as_bytes());
        h = fnv1a_step(h, &[0]);
        h = fnv1a_step(h, &(text.len() as u64).to_le_bytes());
        h = fnv1a_step(h, text);
        i += 1;
    }
    h
};

thread_local! {
    static LAST_ERR: RefCell<String> = const { RefCell::new(String::new()) };
    static LAST_MISALIGNED: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into();
    LAST_ERR.with(|cell| {
        *cell.borrow_mut() = s;
    });
}

fn set_last_misaligned(key: String) {
    LAST_MISALIGNED.with(|cell| {
        *cell.borrow_mut() = key;
    });
}

unsafe fn str_from_raw<'a>(ptr: *const u8, len: usize) -> Result<&'a str, String> {
    if len == 0 {
        return Ok("");
    }
    if ptr.is_null() {
        return Err("null string pointer with non-zero length".to_string());
    }
    let bytes = slice::from_raw_parts(ptr, len);
    std::str::from_utf8(bytes).map_err(|e| format!("invalid utf-8: {e}"))
}

unsafe fn bytes_from_raw<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err("null byte pointer with non-zero length".to_string());
    }
    Ok(slice::from_raw_parts(ptr, len))
}

fn alloc_boxed_buf(bytes: Vec<u8>) -> (*mut u8, usize) {
    let boxed: Box<[u8]> = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    (ptr, len)
}

#[no_mangle]
pub extern "C" fn srw_abi() -> u32 {
    catch_unwind(AssertUnwindSafe(|| ABI)).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn srw_src_hash() -> u64 {
    catch_unwind(AssertUnwindSafe(|| SRC_HASH)).unwrap_or(0)
}

/// Copies the trimmed text of `REF_SHA`, at most 64 bytes, into `out`, which holds 64 bytes at
/// least (Python passes `ctypes.create_string_buffer(65)` and reads `.value`).
#[no_mangle]
pub unsafe extern "C" fn srw_ref_sha(out: *mut u8) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if out.is_null() {
            return;
        }
        let s = REF_SHA.trim().as_bytes();
        std::ptr::copy_nonoverlapping(s.as_ptr(), out, s.len().min(64));
    }));
}

#[no_mangle]
pub unsafe extern "C" fn srw_free_buf(ptr: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
            drop(Box::from_raw(slice_ptr));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn srw_last_error(out_len: *mut usize) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERR.with(|cell| {
            let s = cell.borrow();
            if !out_len.is_null() {
                *out_len = s.len();
            }
            if s.is_empty() {
                std::ptr::null()
            } else {
                s.as_ptr()
            }
        })
    }))
    .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn srw_last_misaligned(out_len: *mut usize) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_MISALIGNED.with(|cell| {
            let s = cell.borrow();
            if !out_len.is_null() {
                *out_len = s.len();
            }
            if s.is_empty() {
                std::ptr::null()
            } else {
                s.as_ptr()
            }
        })
    }))
    .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_open_srw(
    path_ptr: *const u8,
    path_len: usize,
    expected_sha_ptr: *const u8,
    expected_sha_len: usize,
) -> *mut SrwStore {
    catch_unwind(AssertUnwindSafe(|| {
        let path_s = match str_from_raw(path_ptr, path_len) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return std::ptr::null_mut();
            }
        };
        let exp_sha = if expected_sha_len > 0 {
            let hex = match str_from_raw(expected_sha_ptr, expected_sha_len) {
                Ok(s) => s,
                Err(e) => {
                    set_last_error(e);
                    return std::ptr::null_mut();
                }
            };
            match hex_decode_sha256(hex) {
                Ok(arr) => Some(arr),
                Err(e) => {
                    set_last_error(e);
                    return std::ptr::null_mut();
                }
            }
        } else {
            None
        };
        match SrwStore::from_cached_file(Path::new(path_s), exp_sha.as_ref()) {
            Ok(store) => Box::into_raw(Box::new(store)),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    }))
    .unwrap_or_else(|_| {
        set_last_error("panic in srw_store_open_srw");
        std::ptr::null_mut()
    })
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_build_bytes(
    raw_ptr: *const u8,
    raw_len: usize,
) -> *mut SrwStore {
    catch_unwind(AssertUnwindSafe(|| {
        let raw = match bytes_from_raw(raw_ptr, raw_len) {
            Ok(b) => b,
            Err(e) => {
                set_last_error(e);
                return std::ptr::null_mut();
            }
        };
        match SrwStore::build_from_source_bytes(raw) {
            Ok((store, _)) => Box::into_raw(Box::new(store)),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    }))
    .unwrap_or_else(|_| {
        set_last_error("panic in srw_store_build_bytes");
        std::ptr::null_mut()
    })
}

/// The one build (`SrwStore::build_artifact`): an in-memory store of the artifact's raw bytes,
/// read as gzip when `gz` is 1 (sass_rw passes `path.endswith(".gz")`). Null, with the reason in
/// `srw_last_error`, means Rust does not take this artifact, and Python parses it.
#[no_mangle]
pub unsafe extern "C" fn srw_store_build_artifact(
    raw_ptr: *const u8,
    raw_len: usize,
    gz: u8,
) -> *mut SrwStore {
    catch_unwind(AssertUnwindSafe(|| {
        let raw = match bytes_from_raw(raw_ptr, raw_len) {
            Ok(b) => b,
            Err(e) => {
                set_last_error(e);
                return std::ptr::null_mut();
            }
        };
        match SrwStore::build_artifact(raw, gz != 0) {
            Ok(store) => Box::into_raw(Box::new(store)),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    }))
    .unwrap_or_else(|_| {
        set_last_error("panic in srw_store_build_artifact");
        std::ptr::null_mut()
    })
}

/// The header's builder and digest, which name this exact image (the fast-load audit entry
/// records the digest). 0, or -1 on a null argument.
#[no_mangle]
pub unsafe extern "C" fn srw_store_image_id(
    store: *const SrwStore,
    out_builder: *mut u64,
    out_digest: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() || out_builder.is_null() || out_digest.is_null() {
            return -1;
        }
        let (builder, digest) = (*store).image_id();
        *out_builder = builder;
        *out_digest = digest;
        0
    }))
    .unwrap_or(-1)
}

/// The MMA width table `_mma_oracle_widths` builds, as an owned buffer (free it with
/// `srw_free_buf`): u32 row count; per row u8 is_reg, u32 opc length, the opc bytes, u32 shape
/// length, the shape bytes (empty for a register MMA; V letters removed), u32 width count, then
/// per width u8 ordinal, u8 0, u16 w_w, u16 w_r. 1 (also for zero rows), or -1 on error.
#[no_mangle]
pub unsafe extern "C" fn srw_store_mma_table(
    store: *const SrwStore,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() || out_ptr.is_null() || out_len.is_null() {
            return -1;
        }
        let table = (*store).mma_table();
        let mut buf = Vec::with_capacity(4 + table.len() * 32);
        buf.extend_from_slice(&(table.len() as u32).to_le_bytes());
        for ((is_reg, opc, shape), widths) in table {
            buf.push(u8::from(*is_reg));
            buf.extend_from_slice(&(opc.len() as u32).to_le_bytes());
            buf.extend_from_slice(opc.as_bytes());
            buf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            buf.extend_from_slice(shape.as_bytes());
            buf.extend_from_slice(&(widths.len() as u32).to_le_bytes());
            for &(ordinal, w_w, w_r) in widths {
                buf.push(ordinal);
                buf.push(0);
                buf.extend_from_slice(&w_w.to_le_bytes());
                buf.extend_from_slice(&w_r.to_le_bytes());
            }
        }
        let (p, l) = alloc_boxed_buf(buf);
        *out_ptr = p;
        *out_len = l;
        1
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_load_synth(
    path_ptr: *const u8,
    path_len: usize,
    cache_dir_ptr: *const u8,
    cache_dir_len: usize,
    out_hit: *mut u8,
) -> *mut SrwStore {
    catch_unwind(AssertUnwindSafe(|| {
        let path_s = match str_from_raw(path_ptr, path_len) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return std::ptr::null_mut();
            }
        };
        let cache_dir = if cache_dir_len > 0 {
            match str_from_raw(cache_dir_ptr, cache_dir_len) {
                Ok(s) if !s.is_empty() => Some(Path::new(s).to_path_buf()),
                Ok(_) => SrwStore::default_cache_dir(),
                Err(e) => {
                    set_last_error(e);
                    return std::ptr::null_mut();
                }
            }
        } else {
            SrwStore::default_cache_dir()
        };
        match SrwStore::load_synth(Path::new(path_s), cache_dir.as_deref()) {
            Ok((store, hit)) => {
                if !out_hit.is_null() {
                    *out_hit = u8::from(hit);
                }
                Box::into_raw(Box::new(store))
            }
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    }))
    .unwrap_or_else(|_| {
        set_last_error("panic in srw_store_load_synth");
        std::ptr::null_mut()
    })
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_persist(
    store: *const SrwStore,
    cache_path_ptr: *const u8,
    cache_path_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            set_last_error("null store");
            return -1;
        }
        let path_s = match str_from_raw(cache_path_ptr, cache_path_len) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        match (*store).persist_atomic(Path::new(path_s)) {
            Ok(()) => 0,
            Err(e) => {
                set_last_error(e);
                -1
            }
        }
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_free(store: *mut SrwStore) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !store.is_null() {
            drop(Box::from_raw(store));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_counts(store: *const SrwStore, out_counts: *mut u32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() || out_counts.is_null() {
            return -1;
        }
        let st = &*store;
        let out = slice::from_raw_parts_mut(out_counts, 4);
        out[0] = st.specs_count() as u32;
        out[1] = st.forms_count() as u32;
        out[2] = st.barriers_count() as u32;
        out[3] = st.vks_count() as u32;
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_meta_json_slice(
    store: *const SrwStore,
    out_len: *mut usize,
) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            return std::ptr::null();
        }
        let meta = (*store).meta_json();
        if !out_len.is_null() {
            *out_len = meta.len();
        }
        meta.as_ptr()
    }))
    .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_spec_key_at(
    store: *const SrwStore,
    idx: u32,
    out_len: *mut usize,
) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            return std::ptr::null();
        }
        match (*store).spec_key_at(idx as usize) {
            Some(s) => {
                if !out_len.is_null() {
                    *out_len = s.len();
                }
                s.as_ptr()
            }
            None => std::ptr::null(),
        }
    }))
    .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_form_key_at(
    store: *const SrwStore,
    idx: u32,
    out_len: *mut usize,
) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            return std::ptr::null();
        }
        match (*store).form_key_at(idx as usize) {
            Some(s) => {
                if !out_len.is_null() {
                    *out_len = s.len();
                }
                s.as_ptr()
            }
            None => std::ptr::null(),
        }
    }))
    .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_barrier_key_at(
    store: *const SrwStore,
    idx: u32,
    out_len: *mut usize,
) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            return std::ptr::null();
        }
        match (*store).barrier_key_at(idx as usize) {
            Some(s) => {
                if !out_len.is_null() {
                    *out_len = s.len();
                }
                s.as_ptr()
            }
            None => std::ptr::null(),
        }
    }))
    .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_vk_at(
    store: *const SrwStore,
    idx: u32,
    out_len: *mut usize,
) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            return std::ptr::null();
        }
        match (*store).vk_at(idx as usize) {
            Some(s) => {
                if !out_len.is_null() {
                    *out_len = s.len();
                }
                s.as_ptr()
            }
            None => std::ptr::null(),
        }
    }))
    .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_contains_spec_key(
    store: *const SrwStore,
    key_ptr: *const u8,
    key_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            return -1;
        }
        let Ok(key) = str_from_raw(key_ptr, key_len) else {
            return -1;
        };
        i32::from((*store).contains_spec_key(key))
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_contains_barrier(
    store: *const SrwStore,
    key_ptr: *const u8,
    key_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            return -1;
        }
        let Ok(key) = str_from_raw(key_ptr, key_len) else {
            return -1;
        };
        i32::from((*store).contains_barrier(key))
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_has_vk(
    store: *const SrwStore,
    vk_ptr: *const u8,
    vk_len: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            return -1;
        }
        let Ok(vk) = str_from_raw(vk_ptr, vk_len) else {
            return -1;
        };
        i32::from((*store).has_vk(vk))
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_vk_status(
    store: *const SrwStore,
    vk_ptr: *const u8,
    vk_len: usize,
    out_probed: *mut u32,
    out_evicted: *mut u32,
    out_str_len: *mut usize,
) -> *const u8 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() {
            return std::ptr::null();
        }
        let Ok(vk) = str_from_raw(vk_ptr, vk_len) else {
            return std::ptr::null();
        };
        match (*store).vk_status(vk) {
            Some((st, probed, evicted)) => {
                if !out_probed.is_null() {
                    *out_probed = probed;
                }
                if !out_evicted.is_null() {
                    *out_evicted = evicted;
                }
                if !out_str_len.is_null() {
                    *out_str_len = st.len();
                }
                st.as_ptr()
            }
            None => std::ptr::null(),
        }
    }))
    .unwrap_or(std::ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_vk_keys(
    store: *const SrwStore,
    vk_ptr: *const u8,
    vk_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() || out_ptr.is_null() || out_len.is_null() {
            return -1;
        }
        let Ok(vk) = str_from_raw(vk_ptr, vk_len) else {
            return -1;
        };
        let Some(indices) = (*store).vk_keys(vk) else {
            return 0;
        };
        let mut buf = Vec::with_capacity(indices.len() * 4);
        for idx in indices {
            buf.extend_from_slice(&idx.to_le_bytes());
        }
        let (p, l) = alloc_boxed_buf(buf);
        *out_ptr = p;
        *out_len = l;
        1
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_lookup_spec(
    store: *const SrwStore,
    key_ptr: *const u8,
    key_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() || out_ptr.is_null() || out_len.is_null() {
            return -1;
        }
        let Ok(key) = str_from_raw(key_ptr, key_len) else {
            return -1;
        };
        let Some(possets) = (*store).lookup_spec(key) else {
            return 0;
        };
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(&(possets.len() as u32).to_le_bytes());
        for (ps, entries) in possets {
            buf.extend_from_slice(&(ps.len() as u32).to_le_bytes());
            buf.extend_from_slice(ps.as_bytes());
            buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for e in entries {
                buf.push(e.op);
                buf.push(e.sub);
                buf.extend_from_slice(&e.w_w.to_le_bytes());
                buf.extend_from_slice(&e.w_r.to_le_bytes());
                buf.extend_from_slice(&0u16.to_le_bytes());
                buf.extend_from_slice(&e.n.to_le_bytes());
                buf.extend_from_slice(&e.conf.to_bits().to_le_bytes());
            }
        }
        let (p, l) = alloc_boxed_buf(buf);
        *out_ptr = p;
        *out_len = l;
        1
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_store_lookup_source_form(
    store: *const SrwStore,
    fk_ptr: *const u8,
    fk_len: usize,
    out_buf: *mut u8,
    out_cap_pairs: usize,
    out_count: *mut u32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if store.is_null() || out_count.is_null() {
            return -1;
        }
        let Ok(fk) = str_from_raw(fk_ptr, fk_len) else {
            return -1;
        };
        let Some(pairs) = (*store).lookup_source_form(fk) else {
            *out_count = 0;
            return 0;
        };
        *out_count = pairs.len() as u32;
        if pairs.len() > out_cap_pairs || out_buf.is_null() {
            return -2;
        }
        let slice_out = slice::from_raw_parts_mut(out_buf, pairs.len() * 2);
        for (i, p) in pairs.into_iter().enumerate() {
            slice_out[i * 2] = p.op;
            slice_out[i * 2 + 1] = p.sub;
        }
        1
    }))
    .unwrap_or(-1)
}

fn pack_classify_words(res: &classify::RwResult, out: &mut Vec<u32>) {
    let flags: u32 = (res.tier as u32)
        | (u32::from(res.unknown) << 8)
        | (u32::from(res.barrier) << 9)
        | (u32::from(res.guessed) << 10)
        | (u32::from(res.misaligned_key.is_some()) << 11)
        | ((res.status as u32) << 16);
    out.push(flags);
    out.push(res.reads.len() as u32);
    out.push(res.writes.len() as u32);
    for r in &res.reads {
        out.push(r.0);
    }
    for w in &res.writes {
        out.push(w.0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn srw_classify_into(
    store: *const SrwStore,
    text_ptr: *const u8,
    text_len: usize,
    prefer_rule: u8,
    has_learned: u8,
    apply_forms: u8,
    out_u32: *mut u32,
    out_cap_u32: usize,
    out_len_u32: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_len_u32.is_null() {
            return -1;
        }
        let Ok(text) = str_from_raw(text_ptr, text_len) else {
            return -1;
        };
        let store_ref = if store.is_null() { None } else { Some(&*store) };
        let res = classify_inst(
            store_ref,
            text,
            prefer_rule != 0,
            has_learned != 0,
            apply_forms != 0,
        );
        if let Some(mk) = res.misaligned_key.as_ref() {
            set_last_misaligned(mk.clone());
        }
        let needed = 3 + res.reads.len() + res.writes.len();
        *out_len_u32 = needed;
        if needed > out_cap_u32 || out_u32.is_null() {
            return -2;
        }
        let mut tmp = Vec::with_capacity(needed);
        pack_classify_words(&res, &mut tmp);
        let dst = slice::from_raw_parts_mut(out_u32, needed);
        dst.copy_from_slice(&tmp);
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_classify_batch(
    store: *const SrwStore,
    texts_ptrs: *const *const u8,
    texts_lens: *const usize,
    count: usize,
    prefer_rule: u8,
    has_learned: u8,
    apply_forms: u8,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_ptr.is_null() || out_len.is_null() {
            return -1;
        }
        if count == 0 {
            *out_ptr = std::ptr::null_mut();
            *out_len = 0;
            return 0;
        }
        if texts_ptrs.is_null() || texts_lens.is_null() {
            return -1;
        }
        let ptrs = slice::from_raw_parts(texts_ptrs, count);
        let lens = slice::from_raw_parts(texts_lens, count);
        let store_ref = if store.is_null() { None } else { Some(&*store) };
        let mut words: Vec<u32> = Vec::with_capacity(count * 8);
        for i in 0..count {
            let Ok(text) = str_from_raw(ptrs[i], lens[i]) else {
                return -1;
            };
            let res = classify_inst(
                store_ref,
                text,
                prefer_rule != 0,
                has_learned != 0,
                apply_forms != 0,
            );
            // Status 1 and flag bit 11 are in the record, and the caller hands those to Python.
            pack_classify_words(&res, &mut words);
        }
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let (p, l) = alloc_boxed_buf(bytes);
        *out_ptr = p;
        *out_len = l;
        0
    }))
    .unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn srw_operand_roles_into(
    store: *const SrwStore,
    text_ptr: *const u8,
    text_len: usize,
    rw_reads_ptr: *const u32,
    rw_reads_len: usize,
    rw_writes_ptr: *const u32,
    rw_writes_len: usize,
    use_rw_override: u8,
    prefer_rule: u8,
    allow_guess: u8,
    has_learned: u8,
    apply_forms: u8,
    want_all_srcs: u8,
    out_i32: *mut i32,
    out_cap_i32: usize,
    out_len_i32: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out_len_i32.is_null() {
            return -1;
        }
        let Ok(text) = str_from_raw(text_ptr, text_len) else {
            return -1;
        };
        let store_ref = if store.is_null() { None } else { Some(&*store) };
        let mut reads_set = FxHashSet::default();
        let mut writes_set = FxHashSet::default();
        if use_rw_override != 0 {
            if rw_reads_len > 0 && !rw_reads_ptr.is_null() {
                for &r in slice::from_raw_parts(rw_reads_ptr, rw_reads_len) {
                    reads_set.insert(RegId(r));
                }
            }
            if rw_writes_len > 0 && !rw_writes_ptr.is_null() {
                for &w in slice::from_raw_parts(rw_writes_ptr, rw_writes_len) {
                    writes_set.insert(RegId(w));
                }
            }
        }
        let rw_ov = if use_rw_override != 0 {
            Some((&reads_set, &writes_set))
        } else {
            None
        };
        let res = compute_operand_roles(
            store_ref,
            text,
            rw_ov,
            prefer_rule != 0,
            allow_guess != 0,
            has_learned != 0,
            apply_forms != 0,
            want_all_srcs != 0,
        );
        if res.status == RolesStatus::Guessed {
            set_last_error(res.guessed_opc.clone());
        }
        let all_words: usize = res.all_srcs.iter().map(|(_, v)| 2 + 3 * v.len()).sum();
        let needed = 4 + res.dests.len() * 3 + res.srcs.len() * 4 + all_words;
        *out_len_i32 = needed;
        if needed > out_cap_i32 || out_i32.is_null() {
            return -2;
        }
        let mut tmp = Vec::with_capacity(needed);
        tmp.push(res.status as i32);
        tmp.push(res.dests.len() as i32);
        tmp.push(res.srcs.len() as i32);
        tmp.push(res.all_srcs.len() as i32);
        for (r, d) in &res.dests {
            tmp.push(r.0 as i32);
            tmp.push(d.dest_idx);
            tmp.push(d.offset as i32);
        }
        for (r, s) in &res.srcs {
            tmp.push(r.0 as i32);
            tmp.push(s.ctx as i32);
            tmp.push(s.slot);
            tmp.push(s.offset as i32);
        }
        for (r, list) in &res.all_srcs {
            tmp.push(r.0 as i32);
            tmp.push(list.len() as i32);
            for s in list {
                tmp.push(s.ctx as i32);
                tmp.push(s.slot);
                tmp.push(s.offset as i32);
            }
        }
        let dst = slice::from_raw_parts_mut(out_i32, needed);
        dst.copy_from_slice(&tmp);
        0
    }))
    .unwrap_or(-1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_and_src_hash_nonzero() {
        assert_eq!(srw_abi(), 2);
        assert_ne!(srw_src_hash(), 0);
    }

    /// Every `.rs` file under `src/`, sub-folders included, by its path below `src` with `/`.
    fn rs_files(dir: &Path, prefix: &str, out: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).expect("read src") {
            let entry = entry.expect("entry");
            let name = entry.file_name().to_string_lossy().into_owned();
            // A name that starts with a dot (an editor's lock file such as `.#lib.rs`) is no
            // source, as in `sassrw_native.expected_src_hash`.
            if name.starts_with('.') {
                continue;
            }
            let rel = format!("{prefix}{name}");
            if entry.file_type().expect("type").is_dir() {
                rs_files(&entry.path(), &format!("{rel}/"), out);
            } else if name.ends_with(".rs") {
                out.push(rel);
            }
        }
    }

    #[test]
    fn sources_name_every_file() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut on_disk = Vec::new();
        rs_files(&src, "", &mut on_disk);
        on_disk.sort();
        let listed: Vec<&str> = SOURCES.iter().map(|(name, _)| *name).collect();
        assert_eq!(on_disk, listed, "SOURCES in lib.rs must name every .rs file under src");
        // The framing over the files on disk gives SRC_HASH, as Python computes it.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for name in &on_disk {
            let text = std::fs::read(src.join(name)).expect("read source");
            h = fnv1a_step(h, name.as_bytes());
            h = fnv1a_step(h, &[0]);
            h = fnv1a_step(h, &(text.len() as u64).to_le_bytes());
            h = fnv1a_step(h, &text);
        }
        assert_eq!(h, SRC_HASH);
    }

    #[test]
    fn ref_sha_is_copied_trimmed() {
        let mut out = [0u8; 65];
        unsafe { srw_ref_sha(out.as_mut_ptr()) };
        let text = REF_SHA.trim();
        assert!(!text.is_empty() && text.len() <= 64);
        assert_eq!(&out[..text.len()], text.as_bytes());
        assert_eq!(out[text.len()], 0);
    }

    #[test]
    fn build_artifact_export_refuses_with_a_reason() {
        let bad = b"{\"specs\": {}} trailing";
        let store = unsafe { srw_store_build_artifact(bad.as_ptr(), bad.len(), 0) };
        assert!(store.is_null());
        let mut len = 0usize;
        let msg = unsafe { srw_last_error(&mut len) };
        assert!(!msg.is_null() && len > 0);

        let good = br#"{"specs": {"HMMA.16816|RRR|3": [[0, 0, 4, 0, 1]]}}"#;
        let store = unsafe { srw_store_build_artifact(good.as_ptr(), good.len(), 0) };
        assert!(!store.is_null());
        let (mut builder, mut digest) = (0u64, 0u64);
        assert_eq!(unsafe { srw_store_image_id(store, &mut builder, &mut digest) }, 0);
        assert_eq!(builder, SRC_HASH);
        let (mut p, mut l) = (std::ptr::null_mut(), 0usize);
        assert_eq!(unsafe { srw_store_mma_table(store, &mut p, &mut l) }, 1);
        // One row: is_reg 1, opc "HMMA.16816", empty shape, one width (0, 0, 4, 0).
        let buf = unsafe { slice::from_raw_parts(p, l) }.to_vec();
        let mut want = 1u32.to_le_bytes().to_vec();
        want.push(1);
        want.extend_from_slice(&10u32.to_le_bytes());
        want.extend_from_slice(b"HMMA.16816");
        want.extend_from_slice(&0u32.to_le_bytes());
        want.extend_from_slice(&1u32.to_le_bytes());
        want.extend_from_slice(&[0, 0, 4, 0, 0, 0]);
        assert_eq!(buf, want);
        unsafe {
            srw_free_buf(p, l);
            srw_store_free(store);
        }
    }

    #[test]
    fn classify_and_roles_smoke() {
        let rw = classify_inst(None, "@P0 IMAD.WIDE R4, R2, R3, R8", true, false, true);
        assert_eq!(rw.tier, classify::Tier::Rule);
        assert!(rw.reads.contains(&RegId::new(parse::RegKind::P, 0)));
        assert!(rw.reads.contains(&RegId::new(parse::RegKind::R, 8)));
        assert!(rw.reads.contains(&RegId::new(parse::RegKind::R, 9)));
        assert!(rw.writes.contains(&RegId::new(parse::RegKind::R, 4)));
        assert!(rw.writes.contains(&RegId::new(parse::RegKind::R, 5)));

        let rr = compute_operand_roles(
            None,
            "IMAD.WIDE R6, R5, R3, R4",
            None,
            true,
            false,
            false,
            true,
            true,
        );
        assert_eq!(rr.status, RolesStatus::Ok);
        let r5_all = rr
            .all_srcs
            .iter()
            .find(|(r, _)| *r == RegId::new(parse::RegKind::R, 5))
            .map(|(_, v)| v.clone())
            .expect("R5 in all_srcs");
        assert_eq!(r5_all.len(), 2);
    }
}
