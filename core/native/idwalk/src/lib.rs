//! C ABI of `libidwalk`, the native twin of `rsi_core.identity`'s tree walk and file hashing
//! (`core/rsi_core/_idwalk.py` loads it).
//!
//! Each call answers with return code 0 and its encoded answer, or refuses with code 1 and a reason
//! (UTF-8), which the caller raises. A panic is caught at the boundary and returns -1 with no buffer.
//! A returned buffer is the caller's to hand back to `idwalk_free` once.

mod abi;
mod sha256;
mod walk;

use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::abi::{Cursor, ABI_VERSION, ANSWER, SOURCES};

#[no_mangle]
pub extern "C" fn idwalk_abi_version() -> u32 {
    ABI_VERSION
}

/// The `i`-th source file the library was built from (`abi::SOURCES`), and its length in `len`;
/// null past the last.
///
/// # Safety
/// `len` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn idwalk_source(i: usize, len: *mut usize) -> *const u8 {
    let src = SOURCES.get(i);
    if !len.is_null() {
        *len = src.map_or(0, |s| s.len());
    }
    src.map_or(std::ptr::null(), |s| s.as_ptr())
}

/// Free a buffer an `idwalk_*` call returned.
///
/// # Safety
/// `ptr`, `len` and `cap` must come from one such call, and be freed once.
#[no_mangle]
pub unsafe extern "C" fn idwalk_free(ptr: *mut u8, len: usize, cap: usize) {
    if !ptr.is_null() && cap > 0 {
        drop(Vec::from_raw_parts(ptr, len, cap));
    }
}

unsafe fn slice<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    }
}

/// Hand `got` to the caller: its answer with 0, or its refusal's reason with 1; -1 for a panic.
unsafe fn answer(
    got: std::thread::Result<Result<Vec<u8>, String>>,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let (rc, buf) = match got {
        Ok(Ok(buf)) => (0, buf),
        Ok(Err(why)) => (1, why.into_bytes()),
        Err(_) => return -1,
    };
    if out_buf.is_null() || out_len.is_null() || out_cap.is_null() {
        return -1;
    }
    let mut buf = ManuallyDrop::new(buf);
    *out_buf = if buf.capacity() == 0 {
        std::ptr::null_mut()
    } else {
        buf.as_mut_ptr()
    };
    *out_len = buf.len();
    *out_cap = buf.capacity();
    rc
}

/// Walk `root` as `rsi_core.identity._walk_tree_py` does; `registry` is the knob registry's realpath
/// (empty: none), and `ascii` is nonzero when the file system encoding is ASCII rather than UTF-8.
///
/// # Safety
/// The input pointers must be valid for their lengths, and the output pointers writable.
#[no_mangle]
pub unsafe extern "C" fn idwalk_walk(
    root_ptr: *const u8,
    root_len: usize,
    registry_ptr: *const u8,
    registry_len: usize,
    ascii: i32,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let root = slice(root_ptr, root_len);
    let registry = slice(registry_ptr, registry_len);
    let got = catch_unwind(AssertUnwindSafe(|| {
        walk::walk(root, (!registry.is_empty()).then_some(registry), ascii != 0)
    }));
    answer(got, out_buf, out_len, out_cap)
}

/// `os.path.realpath(path)` as the walk resolves it (`walk::realpath`), so the tests can hold it to
/// Python's on any path: ANSWER and the path, or the OSError Python raises (`walk::raised`).
///
/// # Safety
/// The input pointer must be valid for its length, and the output pointers writable.
#[no_mangle]
pub unsafe extern "C" fn idwalk_realpath(
    path_ptr: *const u8,
    path_len: usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let path = slice(path_ptr, path_len);
    let got = catch_unwind(AssertUnwindSafe(|| {
        if path.contains(&0) {
            return Err("a NUL in the path, which os.lstat refuses with ValueError".to_string());
        }
        match walk::realpath(path) {
            Ok(real) => Ok([&[ANSWER][..], &real].concat()),
            Err(e) => walk::raised(e),
        }
    }));
    answer(got, out_buf, out_len, out_cap)
}

/// Hash each path of the packed list (u32 count, then u32 length and bytes of each) as
/// `rsi_core.identity._hash_files_py` does.
///
/// # Safety
/// The input pointer must be valid for its length, and the output pointers writable.
#[no_mangle]
pub unsafe extern "C" fn idwalk_hash(
    paths_ptr: *const u8,
    paths_len: usize,
    out_buf: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    let packed = slice(paths_ptr, paths_len);
    let got = catch_unwind(AssertUnwindSafe(|| {
        let mut c = Cursor::new(packed);
        let n = c.read_u32().ok_or("no path count")? as usize;
        // Each encoded entry requires at least a 4-byte length prefix; cap
        // preallocation to remaining bytes so corrupt counts cannot abort.
        if n > packed.len().saturating_sub(4) / 4 {
            return Err("a path's length is cut short".to_string());
        }
        let mut paths = Vec::with_capacity(n);
        for _ in 0..n {
            let len = c.read_u32().ok_or("a path's length is cut short")? as usize;
            paths.push(c.read_bytes(len).ok_or("a path is cut short")?);
        }
        if !c.at_end() {
            return Err("bytes past the last path".to_string());
        }
        walk::hash_files(&paths)
    }));
    answer(got, out_buf, out_len, out_cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idwalk_hash_rejects_oversized_count_without_oom() {
        let mut buf: *mut u8 = std::ptr::null_mut();
        let mut len: usize = 0;
        let mut cap: usize = 0;
        let bogus = u32::MAX.to_le_bytes();
        let rc = unsafe { idwalk_hash(bogus.as_ptr(), bogus.len(), &mut buf, &mut len, &mut cap) };
        assert_eq!(rc, 1);
        assert!(!buf.is_null() && len > 0);
        unsafe { idwalk_free(buf, len, cap) };
    }

    #[test]
    fn answer_empty_vec_returns_null_ptr() {
        let mut buf: *mut u8 = std::ptr::NonNull::<u8>::dangling().as_ptr();
        let mut len: usize = 99;
        let mut cap: usize = 99;
        let rc = unsafe { answer(Ok(Ok(Vec::new())), &mut buf, &mut len, &mut cap) };
        assert_eq!(rc, 0);
        assert!(buf.is_null());
        assert_eq!(len, 0);
        assert_eq!(cap, 0);
    }
}
