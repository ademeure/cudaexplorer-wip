// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! A C ABI over native ports of CUDA Explorer's Python parsers and in-memory cubin helpers, for
//! `rsi_core.cudaparsers_native`.
//!
//! Each entry point is an exact port of one Python original, which stays the reference: the bridge's
//! `CUDAPARSERS_NATIVE=shadow-strict` mode runs both and raises on any difference. A port gives a value
//! that equals the original's, or says it has none: Refused where the original raises, Outside for an
//! input outside its domain. For both the bridge runs the original, so the caller always gets the
//! original's own exception.
//!
//! Every entry point returns 0 with its result in `*out_ptr`/`*out_len`, which the caller frees with
//! `cp_free`, or a negative code with no result: -1 bad arguments, -2 refused, -3 outside the domain,
//! -4 a panic, -5 an allocation failed. Every buffer whose size the input drives grows through a
//! fallible reservation, so a failed allocation is -5 (the bridge raises MemoryError, as the original
//! would) and never aborts the process. `cp_lz4_block` and `cp_zstd_block` alone write into a buffer
//! the caller allocated and return only the code.

pub mod cubin_ops;
pub mod disasm;
pub mod elf64;
pub mod elftools;
pub mod fatbin;
pub mod line_rows;
pub mod twin_elf;
pub mod twin_lines;

use std::panic::{catch_unwind, AssertUnwindSafe};

/// Bumped whenever an entry point's arguments or wire format change.
pub const ABI: u32 = 6;

/// The crate's build inputs as build.rs recorded them; the bridge compares their sha256 with
/// `rsi_core.cudaparsers_native.source_digest()`, so any `cargo build` stamps the library.
pub const SOURCE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/build_inputs"));

/// Why a port gives no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fail {
    /// The caller broke the calling contract: a null pointer with a length, or a bad selector.
    BadArgs,
    /// The original raises on this input. The bridge runs it, so the caller gets its exception.
    Refused,
    /// The input is outside the port's domain. The bridge runs the original.
    Outside,
    /// An allocation failed. The bridge raises MemoryError.
    OutOfMemory,
}

impl Fail {
    fn code(self) -> i32 {
        match self {
            Fail::BadArgs => -1,
            Fail::Refused => -2,
            Fail::Outside => -3,
            Fail::OutOfMemory => -5,
        }
    }
}

/// Room for `n` more items in `v`, or OutOfMemory. Vec::try_reserve grows by doubling, so pushing
/// one item at a time after it stays amortised O(1).
pub fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<(), Fail> {
    v.try_reserve(n).map_err(|_| Fail::OutOfMemory)
}

/// Push `x` onto `v`, or OutOfMemory.
pub fn push<T>(v: &mut Vec<T>, x: T) -> Result<(), Fail> {
    reserve(v, 1)?;
    v.push(x);
    Ok(())
}

/// Append `bytes` to `v`, or OutOfMemory.
pub fn put(v: &mut Vec<u8>, bytes: &[u8]) -> Result<(), Fail> {
    reserve(v, bytes.len())?;
    v.extend_from_slice(bytes);
    Ok(())
}

/// Append a little-endian u32 count, or Outside when `n` does not fit one.
pub fn put_count(v: &mut Vec<u8>, n: usize) -> Result<(), Fail> {
    let n = u32::try_from(n).map_err(|_| Fail::Outside)?;
    put(v, &n.to_le_bytes())
}

/// The little-endian u16 at `p`, or None past the end.
pub fn u16_at(d: &[u8], p: usize) -> Option<u16> {
    Some(u16::from_le_bytes(d.get(p..p.checked_add(2)?)?.try_into().ok()?))
}

/// The little-endian u32 at `p`, or None past the end.
pub fn u32_at(d: &[u8], p: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(p..p.checked_add(4)?)?.try_into().ok()?))
}

/// The little-endian u64 at `p`, or None past the end.
pub fn u64_at(d: &[u8], p: usize) -> Option<u64> {
    Some(u64::from_le_bytes(d.get(p..p.checked_add(8)?)?.try_into().ok()?))
}

#[no_mangle]
pub extern "C" fn cp_abi() -> u32 {
    ABI
}

#[no_mangle]
pub unsafe extern "C" fn cp_source(out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let mut out = Vec::new();
        put(&mut out, SOURCE)?;
        Ok(out)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cp_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

unsafe fn read_slice<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], Fail> {
    if len > isize::MAX as usize {
        return Err(Fail::BadArgs);
    }
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(Fail::BadArgs);
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

/// `data` as a boxed slice whose allocation is exactly its length, which `cp_free` can rebuild from
/// the pointer and the length. Vec::into_boxed_slice shrinks a larger allocation in place, and a
/// failed shrink aborts, so such a Vec is copied into a fresh exact allocation instead.
fn exact(data: Vec<u8>) -> Option<Box<[u8]>> {
    if data.len() == data.capacity() {
        return Some(data.into_boxed_slice());
    }
    if data.is_empty() {
        return Some(Vec::new().into_boxed_slice());
    }
    let layout = std::alloc::Layout::array::<u8>(data.len()).ok()?;
    unsafe {
        let p = std::alloc::alloc(layout);
        if p.is_null() {
            return None;
        }
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
        Some(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, data.len())))
    }
}

unsafe fn run_ffi(
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    f: impl FnOnce() -> Result<Vec<u8>, Fail>,
) -> i32 {
    if out_ptr.is_null() || out_len.is_null() {
        return Fail::BadArgs.code();
    }
    *out_ptr = std::ptr::null_mut();
    *out_len = 0;
    match catch_unwind(AssertUnwindSafe(|| -> Result<Box<[u8]>, Fail> {
        let data = f()?;
        exact(data).ok_or(Fail::OutOfMemory)
    })) {
        Ok(Ok(boxed)) => {
            *out_len = boxed.len();
            *out_ptr = Box::into_raw(boxed) as *mut u8;
            0
        }
        Ok(Err(fail)) => fail.code(),
        Err(_) => -4,
    }
}

/// The rows of the line decoders of build_ptx_correlation_from_cubins.py, corpus_disasm.py and
/// a project viewer's viewer.py. `keys` holds the relocation offsets as little-endian u64s; `flags` bit 0
/// selects viewer.py's variant.
#[no_mangle]
pub unsafe extern "C" fn cp_line_rows(
    data_ptr: *const u8,
    data_len: usize,
    keys_ptr: *const u8,
    keys_len: usize,
    flags: u32,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let data = read_slice(data_ptr, data_len)?;
        let keys = read_slice(keys_ptr, keys_len)?;
        line_rows::line_rows(data, keys, flags & 1 != 0)
    })
}

/// The line units of twin_listing.decode_line_units. `relocs` holds one 24-byte record per relocation
/// of the section (twin_lines::Reloc).
#[no_mangle]
pub unsafe extern "C" fn cp_twin_line_units(
    data_ptr: *const u8,
    data_len: usize,
    relocs_ptr: *const u8,
    relocs_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let data = read_slice(data_ptr, data_len)?;
        let relocs = read_slice(relocs_ptr, relocs_len)?;
        twin_lines::line_units(data, relocs)
    })
}

/// nvtools.parse_disasm. `flags`: bit 0 include_labels, bit 1 encodings, bit 2 `only` is given.
/// `notes` is the newline-joined names of rsi_core.nvinfo_notes.NOTE_TABLES.
#[no_mangle]
pub unsafe extern "C" fn cp_parse_disasm(
    text_ptr: *const u8,
    text_len: usize,
    flags: u32,
    only_ptr: *const u8,
    only_len: usize,
    notes_ptr: *const u8,
    notes_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let text = read_slice(text_ptr, text_len)?;
        let only = read_slice(only_ptr, only_len)?;
        let notes = read_slice(notes_ptr, notes_len)?;
        let only = if flags & 4 != 0 { Some(only) } else { None };
        disasm::parse_disasm(text, flags & 1 != 0, flags & 2 != 0, only, notes)
    })
}

/// nvtools.note_labels.
#[no_mangle]
pub unsafe extern "C" fn cp_note_labels(
    text_ptr: *const u8,
    text_len: usize,
    notes_ptr: *const u8,
    notes_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let text = read_slice(text_ptr, text_len)?;
        let notes = read_slice(notes_ptr, notes_len)?;
        disasm::note_labels(text, notes)
    })
}

/// nvtools.derive_listing from a `-gi -hex` listing. `want`: 1 `-gi`, 2 `-g -hex`, 3 `-g`, 4 none.
#[no_mangle]
pub unsafe extern "C" fn cp_derive_listing(
    text_ptr: *const u8,
    text_len: usize,
    want: u32,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let text = read_slice(text_ptr, text_len)?;
        disasm::derive_listing(text, want)
    })
}

/// The symbols and relocations of twin_listing._read_elf_py. `table` holds one 40-byte record per
/// section header (twin_elf::RECORD).
#[no_mangle]
pub unsafe extern "C" fn cp_twin_elf_tables(
    data_ptr: *const u8,
    data_len: usize,
    table_ptr: *const u8,
    table_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let data = read_slice(data_ptr, data_len)?;
        let table = read_slice(table_ptr, table_len)?;
        twin_elf::twin_tables(data, table)
    })
}

/// extract._has_callable_device_text_py on a file's bytes: one byte, 1 or 0.
#[no_mangle]
pub unsafe extern "C" fn cp_device_text(
    file_ptr: *const u8,
    file_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || elftools::device_text(read_slice(file_ptr, file_len)?))
}

/// The `.nv_debug_line_sass` inputs a cubin gives the line-row callers (elftools::line_inputs).
#[no_mangle]
pub unsafe extern "C" fn cp_line_inputs(
    file_ptr: *const u8,
    file_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || elftools::line_inputs(read_slice(file_ptr, file_len)?))
}

/// Decode the LZ4 block `src` into all `dst_len` bytes of the caller's buffer `dst`: 0, or -3 when it
/// does not decode to exactly that many, -1 bad arguments, -4 a panic. Nothing is allocated here.
#[no_mangle]
pub unsafe extern "C" fn cp_lz4_block(src_ptr: *const u8, src_len: usize, dst_ptr: *mut u8, dst_len: usize) -> i32 {
    decode_into(src_ptr, src_len, dst_ptr, dst_len, fatbin::lz4_block)
}

/// Decode the zstd frames `src` into all `dst_len` bytes of the caller's buffer `dst`: 0, or -3 when
/// they do not decode to exactly that many or the decoder rejects them, -5 when its fixed-size
/// context cannot be allocated, -1 bad arguments, -4 a panic.
#[no_mangle]
pub unsafe extern "C" fn cp_zstd_block(src_ptr: *const u8, src_len: usize, dst_ptr: *mut u8, dst_len: usize) -> i32 {
    decode_into(src_ptr, src_len, dst_ptr, dst_len, fatbin::zstd_block)
}

/// Same-size 16-byte word patching in `.text.<kernel>`. `patches` packs `u64 addr, [u8; 16] expected,
/// [u8; 16] replacement` (40 bytes per entry).
#[no_mangle]
pub unsafe extern "C" fn cp_patch_words(
    cubin_ptr: *const u8,
    cubin_len: usize,
    kernel_ptr: *const u8,
    kernel_len: usize,
    patches_ptr: *const u8,
    patches_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let cubin = read_slice(cubin_ptr, cubin_len)?;
        let kernel = read_slice(kernel_ptr, kernel_len)?;
        let patches = read_slice(patches_ptr, patches_len)?;
        cubin_ops::patch_words(cubin, kernel, patches)
    })
}

/// In-memory ELF64 cubin inspection (`CPDC` v1 wire format).
#[no_mangle]
pub unsafe extern "C" fn cp_dump_cubin_mem(
    cubin_ptr: *const u8,
    cubin_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let cubin = read_slice(cubin_ptr, cubin_len)?;
        cubin_ops::dump_cubin_mem(cubin)
    })
}

/// In-memory `EIATTR_REGCOUNT` + `.text.<kernel>` `sh_info` regcount update.
#[no_mangle]
pub unsafe extern "C" fn cp_set_regcount_mem(
    cubin_ptr: *const u8,
    cubin_len: usize,
    kernel_ptr: *const u8,
    kernel_len: usize,
    has_kernel: u32,
    regcount: u32,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let cubin = read_slice(cubin_ptr, cubin_len)?;
        let kernel = read_slice(kernel_ptr, kernel_len)?;
        let kernel_opt = if has_kernel != 0 { Some(kernel) } else { None };
        cubin_ops::set_regcount_mem(cubin, kernel_opt, regcount)
    })
}

/// Strict `.nv.info*` TLV parser (`CPNI` v1 wire format).
#[no_mangle]
pub unsafe extern "C" fn cp_nvinfo_parse(
    info_ptr: *const u8,
    info_len: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let info = read_slice(info_ptr, info_len)?;
        cubin_ops::nvinfo_parse(info)
    })
}

/// Decode `BRX`/`BRXU` indirect branch displacements for `N * 16` instruction bytes.
#[no_mangle]
pub unsafe extern "C" fn cp_brx_imm(
    words_ptr: *const u8,
    words_len: usize,
    sm: u32,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    run_ffi(out_ptr, out_len, || {
        let words = read_slice(words_ptr, words_len)?;
        cubin_ops::brx_imm(words, sm)
    })
}

/// Run a fatbin member decoder from `src` into the caller's buffer `dst`, returning only the code.
unsafe fn decode_into(
    src_ptr: *const u8,
    src_len: usize,
    dst_ptr: *mut u8,
    dst_len: usize,
    decode: fn(&[u8], &mut [u8]) -> Result<(), Fail>,
) -> i32 {
    if dst_len > isize::MAX as usize || (dst_ptr.is_null() && dst_len != 0) {
        return Fail::BadArgs.code();
    }
    if src_len > 0 && dst_len > 0 && !src_ptr.is_null() {
        let s0 = src_ptr as usize;
        let d0 = dst_ptr as usize;
        let s1 = s0.saturating_add(src_len);
        let d1 = d0.saturating_add(dst_len);
        if s0 < d1 && d0 < s1 {
            return Fail::BadArgs.code();
        }
    }
    let run = || -> Result<(), Fail> {
        let src = read_slice(src_ptr, src_len)?;
        let dst: &mut [u8] = if dst_len == 0 { &mut [] } else { std::slice::from_raw_parts_mut(dst_ptr, dst_len) };
        decode(src, dst)
    };
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(())) => 0,
        Ok(Err(fail)) => fail.code(),
        Err(_) => -4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_input_with_a_length_is_bad_arguments() {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: usize = 0;
        let rc = unsafe { cp_line_rows(std::ptr::null(), 16, std::ptr::null(), 0, 0, &mut ptr, &mut len) };
        assert_eq!(rc, -1);
        assert!(ptr.is_null());
    }

    #[test]
    fn a_short_section_is_refused_with_no_result() {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: usize = 0;
        let data = [0u8; 4];
        let rc = unsafe { cp_line_rows(data.as_ptr(), data.len(), std::ptr::null(), 0, 0, &mut ptr, &mut len) };
        assert_eq!(rc, -2);
        assert!(ptr.is_null() && len == 0);
    }

    #[test]
    fn a_result_with_spare_capacity_is_copied_exactly() {
        let mut v = Vec::with_capacity(64);
        v.extend_from_slice(b"abc");
        let boxed = exact(v).unwrap();
        assert_eq!(&*boxed, b"abc");
        let (ptr, len) = (Box::into_raw(boxed) as *mut u8, 3);
        unsafe { cp_free(ptr, len) };
    }

    #[test]
    fn a_reservation_past_memory_is_out_of_memory() {
        let mut v: Vec<u8> = Vec::new();
        assert_eq!(reserve(std::hint::black_box(&mut v), (isize::MAX as usize) + 1), Err(Fail::OutOfMemory));
    }

    #[test]
    fn oversized_lengths_and_overlapping_decode_buffers_are_bad_args() {
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: usize = 0;
        let byte = [0u8; 4];
        let rc = unsafe { cp_line_rows(byte.as_ptr(), (isize::MAX as usize) + 1, std::ptr::null(), 0, 0, &mut ptr, &mut len) };
        assert_eq!(rc, -1);

        let mut buf = [0u8; 16];
        let rc_ov = unsafe { cp_lz4_block(buf.as_ptr(), 8, buf.as_mut_ptr().add(4), 8) };
        assert_eq!(rc_ov, -1);
    }
}
