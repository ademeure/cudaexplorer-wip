use crate::bfs::run;
use crate::input::{Input, Refusal};
use crate::{ABI, REF_SHA, S_REG_NAME_OFF};

#[no_mangle]
pub extern "C" fn cfgwalk_abi() -> u32 {
    ABI
}

/// Writes the 64-byte lowercase ASCII hex source digest to `out`.
///
/// # Safety
/// `out` must point at 64 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn cfgwalk_src_hash(out: *mut u8) {
    if out.is_null() {
        return;
    }
    let s = env!("NATIVE_SRC_HASH").as_bytes();
    let n = s.len().min(64);
    std::ptr::copy_nonoverlapping(s.as_ptr(), out, n);
}

/// Writes the 64-char reference sha into `out` (64 bytes).
///
/// # Safety
/// `out` must point at 64 writable bytes.
#[no_mangle]
pub unsafe extern "C" fn cfgwalk_ref_sha(out: *mut u8) {
    let s = REF_SHA.trim().as_bytes();
    let n = s.len().min(64);
    std::ptr::copy_nonoverlapping(s.as_ptr(), out, n);
}

/// Runs the walk.  Returns 0 and the records, or a negative code (and the
/// refusal's text in the string buffer) when Python must run the walk.
/// Records: 13 i64 per record: i, j, bar, sp, haz, then the byte offset
/// and length of rule, kind, reg and note (4 x 2); the strings live in
/// `out_str`.
///
/// # Safety
/// The pointers must be valid for the given lengths; the outputs must be
/// released with `cfgwalk_free`.
#[no_mangle]
pub unsafe extern "C" fn cfgwalk_run(
    inp: *const i64,
    n: usize,
    names: *const u8,
    names_len: usize,
    out_ints: *mut *mut i64,
    out_n: *mut usize,
    out_str: *mut *mut u8,
    out_str_len: *mut usize,
) -> i32 {
    let raw = std::slice::from_raw_parts(inp, n);
    let nm = if names_len == 0 { &[][..] } else { std::slice::from_raw_parts(names, names_len) };
    let res = std::panic::catch_unwind(|| run(raw, nm));
    let mut ints: Vec<i64> = Vec::new();
    let mut s: Vec<u8> = Vec::new();
    let code = match res {
        Ok(Ok(recs)) => {
            let off = Input::parse(raw, nm).map(|inp| inp.sec[S_REG_NAME_OFF]).unwrap_or(&[]);
            for r in &recs {
                // the reg's name, from the names table ("" for none)
                let regname: &[u8] =
                    if r.reg < 0 { &[] } else { &nm[off[r.reg as usize] as usize..off[r.reg as usize + 1] as usize] };
                let regname = std::str::from_utf8(regname).unwrap_or("");
                ints.extend_from_slice(&[r.i, r.j, r.bar, r.sp, r.haz as i64]);
                for part in [r.rule, r.kind, regname, r.note.as_str()] {
                    ints.push(s.len() as i64);
                    ints.push(part.len() as i64);
                    s.extend_from_slice(part.as_bytes());
                }
            }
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
    let mut ints = ints.into_boxed_slice();
    let mut sb = s.into_boxed_slice();
    *out_n = ints.len();
    *out_str_len = sb.len();
    *out_ints = ints.as_mut_ptr();
    *out_str = sb.as_mut_ptr();
    std::mem::forget(ints);
    std::mem::forget(sb);
    code
}

/// Frees `cfgwalk_run`'s outputs.
///
/// # Safety
/// The arguments must be exactly what `cfgwalk_run` returned.
#[no_mangle]
pub unsafe extern "C" fn cfgwalk_free(ints: *mut i64, n: usize, s: *mut u8, len: usize) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ints, n)));
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(s, len)));
}

