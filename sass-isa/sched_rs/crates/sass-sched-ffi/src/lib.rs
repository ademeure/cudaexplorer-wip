//! Panic-safe single-call C ABI (`cdylib`) for `sass-sched-rs`.

use sass_ir::Arch;
use sass_policy::{PinSpec, PolicyConfig, PolicyPreset, PristineCheck};
use sass_sched::{schedule_words_with_reference, ScheduleResult, ScheduleStatus};
use sass_schema_bin::{decode_stream, load_or_compile_schema, CompiledSchema};
use sass_timing_db::TimingDb;
use sass_verify::{verify_words, verify_words_with_elf_mode_and_pins};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::path::Path;
use std::panic::{catch_unwind, AssertUnwindSafe};

// The entry points the Rust scheduler's cutover adds for verify callers, in their own file (lane 1).
mod verify_surface;
mod optimize;

/// 2: the schedule and verify calls return 1, with their report, for words that are not Accepted or clean,
/// and a null word pointer with a nonzero count, or a count too large for a slice, is bad input (V5).
/// 3: `sass_rs_ctx_tables_json` returns the mined tables a context loaded.
/// 4: `sass_rs_build_stamp` returns the stamp build.rs embedded.
/// A null ELF pointer with a nonzero length, and a string argument that is not UTF-8, are bad input too.
/// 5: every cycle count is a u16 (sass_timing_db::Cycles), so a table number past 255 loads and is answered whole,
/// and the verifier keeps a fixed-latency window past every floor the tables hold, not 64 cycles (T16, V16).
/// No C struct changed, but an ABI-4 library answers below Python, so the bridge refuses it.
pub const SASS_SCHED_RS_ABI: u32 = 5;
const BUILD_STAMP_CSTR: &str = concat!(env!("SASS_SCHED_RS_BUILD_STAMP"), "\0");

pub struct SassRsCtx {
    pub arch: Arch,
    pub schema: CompiledSchema,
    pub timing: TimingDb,
}

unsafe fn alloc_bytes(data: &[u8], out_ptr: *mut *mut u8, out_len: *mut usize) {
    if out_ptr.is_null() || out_len.is_null() {
        return;
    }
    let mut boxed = data.to_vec().into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    *out_ptr = ptr;
    *out_len = len;
}

unsafe fn set_err(msg: &str, err_out: *mut *mut u8, err_len_out: *mut usize) {
    alloc_bytes(msg.as_bytes(), err_out, err_len_out);
}

unsafe fn cstr_opt<'a>(p: *const c_char, name: &str) -> Result<Option<&'a str>, String> {
    if p.is_null() {
        Ok(None)
    } else {
        CStr::from_ptr(p)
            .to_str()
            .map(Some)
            .map_err(|e| format!("invalid UTF-8 in {name}: {e}"))
    }
}

/// The u64 length of `n_insts` words, `2 * n_insts`, or an error when a slice cannot hold that many u64s.
fn checked_u64_len(n_insts: usize) -> Result<usize, String> {
    let n_u64 = n_insts
        .checked_mul(2)
        .ok_or_else(|| format!("instruction count {n_insts} overflows buffer length"))?;
    if n_u64 > (isize::MAX as usize) / std::mem::size_of::<u64>() {
        return Err(format!("instruction count {n_insts} exceeds address space"));
    }
    Ok(n_u64)
}

/// Read `n_insts` 128-bit words from `2 * n_insts` u64 halves. A null pointer is bad input unless `n_insts` is 0,
/// and so is a count whose byte length a slice cannot hold (it would wrap `2 * n_insts` to an empty stream).
/// `name` is the argument the error names.
unsafe fn read_u128_words(words_u64_ptr: *const u64, n_insts: usize, name: &str) -> Result<Vec<u128>, String> {
    if n_insts == 0 {
        return Ok(Vec::new());
    }
    if words_u64_ptr.is_null() {
        return Err(format!("null {name} pointer with {n_insts} words"));
    }
    let slice = std::slice::from_raw_parts(words_u64_ptr, checked_u64_len(n_insts)?);
    Ok(slice.chunks_exact(2).map(|pair| (pair[0] as u128) | ((pair[1] as u128) << 64)).collect())
}

/// The caller's ELF64 buffer, or None when `elf_len` is 0. A null pointer with a nonzero length is bad input.
unsafe fn read_elf_slice<'a>(elf_ptr: *const u8, elf_len: usize) -> Result<Option<&'a [u8]>, String> {
    if elf_len == 0 {
        return Ok(None);
    }
    if elf_ptr.is_null() {
        return Err(format!("null elf pointer with elf_len={elf_len}"));
    }
    if elf_len > isize::MAX as usize {
        return Err(format!("elf_len {elf_len} exceeds isize::MAX"));
    }
    Ok(Some(std::slice::from_raw_parts(elf_ptr, elf_len)))
}

/// Whether a schedule's words may stand for the caller's `n_insts` rows: it is Accepted, and no NOP carrier
/// changed its row count.
fn delivers(sr: &ScheduleResult, n_insts: usize) -> bool {
    sr.status == ScheduleStatus::Accepted && sr.words.len() == n_insts
}

/// Write each 128-bit word as two u64 halves into a buffer of exactly that many halves. A buffer of another
/// length is an error, so a caller's buffer is never half written (V5).
fn copy_words_out(words: &[u128], out: &mut [u64]) -> Result<(), String> {
    let want_u64 = words
        .len()
        .checked_mul(2)
        .ok_or_else(|| "scheduled instruction count overflows output buffer".to_string())?;
    if want_u64 != out.len() {
        return Err(format!(
            "the schedule has {} rows but the output buffer holds {}; read the words from the JSON report",
            words.len(),
            out.len() / 2
        ));
    }
    for (pair, &w) in out.chunks_exact_mut(2).zip(words) {
        pair[0] = w as u64;
        pair[1] = (w >> 64) as u64;
    }
    Ok(())
}

/// The rc and report of a schedule call for the caller's `n_insts` rows (V5). The report is the
/// `ScheduleResult` JSON either way. rc is 0 only when the schedule `delivers` those rows, and only then are its
/// words written to `words_out`, when that is `Some`. Otherwise rc is 1 and `words_out` is left as it was.
fn encode_schedule_response(
    sr: &ScheduleResult,
    n_insts: usize,
    words_out: Option<&mut [u64]>,
) -> Result<(c_int, Vec<u8>), String> {
    let report = serde_json::to_vec(sr).map_err(|e| e.to_string())?;
    if !delivers(sr, n_insts) {
        return Ok((1, report));
    }
    if let Some(out) = words_out {
        copy_words_out(&sr.words, out)?;
    }
    Ok((0, report))
}

#[no_mangle]
pub extern "C" fn sass_rs_abi_version() -> u32 {
    SASS_SCHED_RS_ABI
}

/// Null-terminated 64-char SHA-256 hex digest over all workspace Rust sources and manifests.
#[no_mangle]
pub extern "C" fn sass_rs_build_stamp() -> *const c_char {
    BUILD_STAMP_CSTR.as_ptr() as *const c_char
}

/// Free byte buffers allocated by `sass_rs_*` calls.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_free_bytes(ptr: *mut u8, len: usize) {
    if !ptr.is_null() && len > 0 {
        let _ = Box::from_raw(std::slice::from_raw_parts_mut(ptr, len));
    }
}

/// The `PolicyConfig` JSON of a preset (`PolicyPreset::from_preset` of its name), so a caller passes this
/// library's own settings for it rather than a copy (V14). Returns 0 with the JSON in `json_out`, -1 on
/// an unknown name and -2 on a panic, with the message in `json_out`.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_policy_json(
    preset_ptr: *const c_char,
    json_out: *mut *mut u8,
    json_len_out: *mut usize,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        let name = cstr_opt(preset_ptr, "preset")?.ok_or("null preset name")?;
        let policy = PolicyConfig::from_preset(PolicyPreset::parse(name)?);
        serde_json::to_vec(&policy).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(bytes)) => {
            alloc_bytes(&bytes, json_out, json_len_out);
            0
        }
        Ok(Err(msg)) => {
            alloc_bytes(msg.as_bytes(), json_out, json_len_out);
            -1
        }
        Err(_) => {
            alloc_bytes(b"panic in sass_rs_policy_json", json_out, json_len_out);
            -2
        }
    }
}

/// Create a cached schema + timing context from in-memory `bundle_bytes` (avoiding pathname reopens).
#[no_mangle]
pub unsafe extern "C" fn sass_rs_ctx_new_with_bundle_bytes(
    arch_ptr: *const c_char,
    schema_dir_ptr: *const c_char,
    law_json_ptr: *const c_char,
    silicon_rules_ptr: *const c_char,
    contract_positions_ptr: *const c_char,
    bundle_bytes_ptr: *const u8,
    bundle_bytes_len: usize,
    bundle_dir_ptr: *const c_char,
    cache_dir_ptr: *const c_char,
    err_out: *mut *mut u8,
    err_len_out: *mut usize,
) -> *mut SassRsCtx {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut SassRsCtx, String> {
        let arch_s = cstr_opt(arch_ptr, "arch")?.ok_or("null arch")?;
        let schema_dir = cstr_opt(schema_dir_ptr, "schema_dir")?.ok_or("null schema_dir")?;
        let law_path = cstr_opt(law_json_ptr, "law_json")?.filter(|s| !s.is_empty()).map(Path::new);
        let sr_path = cstr_opt(silicon_rules_ptr, "silicon_rules")?
            .filter(|s| !s.is_empty())
            .map(Path::new);
        let cp_path = cstr_opt(contract_positions_ptr, "contract_positions")?
            .filter(|s| !s.is_empty())
            .map(Path::new);
        let bundle_bytes = if bundle_bytes_len == 0 {
            None
        } else {
            if bundle_bytes_ptr.is_null() {
                return Err(format!("null bundle_bytes pointer with len={bundle_bytes_len}"));
            }
            if bundle_bytes_len > isize::MAX as usize {
                return Err(format!("bundle_bytes_len {bundle_bytes_len} exceeds isize::MAX"));
            }
            Some(std::slice::from_raw_parts(bundle_bytes_ptr, bundle_bytes_len))
        };
        let bundle_dir = cstr_opt(bundle_dir_ptr, "bundle_dir")?
            .filter(|s| !s.is_empty())
            .map(Path::new);
        let cache_dir = cstr_opt(cache_dir_ptr, "cache_dir")?
            .filter(|s| !s.is_empty())
            .map(Path::new);

        let arch = Arch::parse(arch_s).map_err(|e| e.to_string())?;
        let schema = load_or_compile_schema(arch, Path::new(schema_dir), cache_dir)
            .map_err(|e| e.to_string())?;
        let timing = TimingDb::load_with_bundle_bytes(
            arch,
            law_path,
            sr_path,
            cp_path,
            bundle_bytes,
            bundle_dir,
        )
        .map_err(|e| e.to_string())?;

        Ok(Box::into_raw(Box::new(SassRsCtx {
            arch,
            schema,
            timing,
        })))
    }));

    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            set_err(&msg, err_out, err_len_out);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_err("panic in sass_rs_ctx_new_with_bundle_bytes", err_out, err_len_out);
            std::ptr::null_mut()
        }
    }
}

/// Create a cached schema + timing context with explicit timing tables (`contract_positions.json` and Layer-2 `.stim` bundle).
/// Returns null on error and populates `err_out`.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_ctx_new_v2(
    arch_ptr: *const c_char,
    schema_dir_ptr: *const c_char,
    law_json_ptr: *const c_char,
    silicon_rules_ptr: *const c_char,
    contract_positions_ptr: *const c_char,
    bundle_path_ptr: *const c_char,
    cache_dir_ptr: *const c_char,
    err_out: *mut *mut u8,
    err_len_out: *mut usize,
) -> *mut SassRsCtx {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<*mut SassRsCtx, String> {
        let arch_s = cstr_opt(arch_ptr, "arch")?.ok_or("null arch")?;
        let schema_dir = cstr_opt(schema_dir_ptr, "schema_dir")?.ok_or("null schema_dir")?;
        let law_path = cstr_opt(law_json_ptr, "law_json")?.filter(|s| !s.is_empty()).map(Path::new);
        let sr_path = cstr_opt(silicon_rules_ptr, "silicon_rules")?
            .filter(|s| !s.is_empty())
            .map(Path::new);
        let cp_path = cstr_opt(contract_positions_ptr, "contract_positions")?
            .filter(|s| !s.is_empty())
            .map(Path::new);
        let bundle_path = cstr_opt(bundle_path_ptr, "bundle_path")?
            .filter(|s| !s.is_empty())
            .map(Path::new);
        let cache_dir = cstr_opt(cache_dir_ptr, "cache_dir")?
            .filter(|s| !s.is_empty())
            .map(Path::new);

        let arch = Arch::parse(arch_s).map_err(|e| e.to_string())?;
        let schema = load_or_compile_schema(arch, Path::new(schema_dir), cache_dir)
            .map_err(|e| e.to_string())?;
        let timing = TimingDb::load_with_extras(arch, law_path, sr_path, cp_path, bundle_path)
            .map_err(|e| e.to_string())?;

        Ok(Box::into_raw(Box::new(SassRsCtx {
            arch,
            schema,
            timing,
        })))
    }));

    match res {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(msg)) => {
            set_err(&msg, err_out, err_len_out);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_err("panic in sass_rs_ctx_new_v2", err_out, err_len_out);
            std::ptr::null_mut()
        }
    }
}

/// Create a cached schema + timing context for `arch`. Returns null on error and populates `err_out`.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_ctx_new(
    arch_ptr: *const c_char,
    schema_dir_ptr: *const c_char,
    law_json_ptr: *const c_char,
    silicon_rules_ptr: *const c_char,
    cache_dir_ptr: *const c_char,
    err_out: *mut *mut u8,
    err_len_out: *mut usize,
) -> *mut SassRsCtx {
    sass_rs_ctx_new_v2(
        arch_ptr,
        schema_dir_ptr,
        law_json_ptr,
        silicon_rules_ptr,
        std::ptr::null(),
        std::ptr::null(),
        cache_dir_ptr,
        err_out,
        err_len_out,
    )
}

#[no_mangle]
pub unsafe extern "C" fn sass_rs_ctx_free(ctx: *mut SassRsCtx) {
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

/// The mined tables a context loaded, as JSON (`null` when it loaded none), so a caller can check that every
/// table it exported arrived: a table whose name this library does not read loads as an empty one (V1).
/// Returns 0 with the JSON in `json_out`, -1 on a null context and -2 on a panic, with the message there.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_ctx_tables_json(
    ctx: *const SassRsCtx,
    json_out: *mut *mut u8,
    json_len_out: *mut usize,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        let c = ctx.as_ref().ok_or("null ctx")?;
        serde_json::to_vec(&c.timing.bundle).map_err(|e| e.to_string())
    }));
    match res {
        Ok(Ok(bytes)) => {
            alloc_bytes(&bytes, json_out, json_len_out);
            0
        }
        Ok(Err(msg)) => {
            alloc_bytes(msg.as_bytes(), json_out, json_len_out);
            -1
        }
        Err(_) => {
            alloc_bytes(b"panic in sass_rs_ctx_tables_json", json_out, json_len_out);
            -2
        }
    }
}

/// Decode `n_insts` little-endian `u128` words (`2 * n_insts` `u64`s) into JSON (`Vec<TypedInst>`).
/// Returns 0 with the JSON in `json_out`, -1 on bad input or an undecodable (or, with `check_legality`,
/// illegal) word and -2 on a panic, with the message in `json_out`.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_decode_words(
    ctx: *const SassRsCtx,
    words_u64_ptr: *const u64,
    n_insts: usize,
    check_legality: c_int,
    json_out: *mut *mut u8,
    json_len_out: *mut usize,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<Vec<u8>, String> {
        let c = ctx.as_ref().ok_or("null ctx")?;
        let words = read_u128_words(words_u64_ptr, n_insts, "words")?;
        let decoded = decode_stream(&c.schema, &words, None, check_legality != 0)
            .map_err(|e| e.to_string())?;
        serde_json::to_vec(&decoded).map_err(|e| e.to_string())
    }));

    match res {
        Ok(Ok(bytes)) => {
            alloc_bytes(&bytes, json_out, json_len_out);
            0
        }
        Ok(Err(msg)) => {
            alloc_bytes(msg.as_bytes(), json_out, json_len_out);
            -1
        }
        Err(_) => {
            alloc_bytes(b"panic in sass_rs_decode_words", json_out, json_len_out);
            -2
        }
    }
}

unsafe fn parse_origin_json(ptr: *const c_char) -> Result<Option<Vec<Option<u32>>>, String> {
    match cstr_opt(ptr, "origin_json")?.filter(|s| !s.trim().is_empty()) {
        Some(js) => serde_json::from_str(js).map(Some).map_err(|e| e.to_string()),
        None => Ok(None),
    }
}

/// Verify `words` (with optional ELF64 buffer, `PolicyConfig` JSON, `PinSpec` JSON, reference words, and `origin` map).
/// `pinned_stalls` derived from `PinSpec` lets pinned windows verify under `policy.pinned_verify_timing_mode`.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_verify_words_v3(
    ctx: *const SassRsCtx,
    words_u64_ptr: *const u64,
    n_insts: usize,
    elf_ptr: *const u8,
    elf_len: usize,
    policy_json_ptr: *const c_char,
    pin_json_ptr: *const c_char,
    ref_words_u64_ptr: *const u64,
    n_ref_insts: usize,
    origin_json_ptr: *const c_char,
    json_out: *mut *mut u8,
    json_len_out: *mut usize,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(Vec<u8>, bool), String> {
        let c = ctx.as_ref().ok_or("null ctx")?;
        let words = read_u128_words(words_u64_ptr, n_insts, "words")?;
        let elf = read_elf_slice(elf_ptr, elf_len)?;
        let policy: PolicyConfig = match cstr_opt(policy_json_ptr, "policy_json")?.filter(|s| !s.trim().is_empty()) {
            Some(js) => serde_json::from_str(js).map_err(|e| e.to_string())?,
            None => PolicyConfig::default(),
        };
        let pins: PinSpec = match cstr_opt(pin_json_ptr, "pin_json")?.filter(|s| !s.trim().is_empty()) {
            Some(js) => serde_json::from_str(js).map_err(|e| e.to_string())?,
            None => PinSpec::default(),
        };
        let pinned_stalls: Vec<bool> = (0..words.len()).map(|i| pins.at(i).stall).collect();
        let origin = parse_origin_json(origin_json_ptr)?;
        // read even when no pristine check uses them, so a null pointer with a nonzero count is always refused
        let ref_words = read_u128_words(ref_words_u64_ptr, n_ref_insts, "ref_words")?;
        let pristine = (!ref_words.is_empty()).then(|| {
            PristineCheck::from_reference(
                &words,
                &ref_words,
                origin.as_deref(),
                &pins,
            )
        });
        let rep = verify_words_with_elf_mode_and_pins(
            &c.schema,
            &c.timing,
            &words,
            None,
            elf,
            true,
            &policy,
            pristine.as_ref(),
            Some(&pinned_stalls),
        );
        Ok((serde_json::to_vec(&rep).map_err(|e| e.to_string())?, rep.hazards.is_empty()))
    }));

    match res {
        Ok(Ok((bytes, clean))) => {
            alloc_bytes(&bytes, json_out, json_len_out);
            if clean { 0 } else { 1 }
        }
        Ok(Err(msg)) => {
            alloc_bytes(msg.as_bytes(), json_out, json_len_out);
            -1
        }
        Err(_) => {
            alloc_bytes(b"panic in sass_rs_verify_words_v3", json_out, json_len_out);
            -2
        }
    }
}

/// Verify `words` (with optional ELF64 buffer, `PolicyConfig` JSON, reference words, and `origin` map).
/// `json_out` gets the `VerifyReport` JSON whenever the call returns 0 or 1. Returns 0 when the report has no
/// hazards, 1 when it has some, -1 on bad input and -2 on a panic, with the message in `json_out`.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_verify_words_v2(
    ctx: *const SassRsCtx,
    words_u64_ptr: *const u64,
    n_insts: usize,
    elf_ptr: *const u8,
    elf_len: usize,
    policy_json_ptr: *const c_char,
    ref_words_u64_ptr: *const u64,
    n_ref_insts: usize,
    origin_json_ptr: *const c_char,
    json_out: *mut *mut u8,
    json_len_out: *mut usize,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(Vec<u8>, bool), String> {
        let c = ctx.as_ref().ok_or("null ctx")?;
        let words = read_u128_words(words_u64_ptr, n_insts, "words")?;
        let elf = read_elf_slice(elf_ptr, elf_len)?;
        let policy: PolicyConfig = match cstr_opt(policy_json_ptr, "policy_json")?.filter(|s| !s.trim().is_empty()) {
            Some(js) => serde_json::from_str(js).map_err(|e| e.to_string())?,
            None => PolicyConfig::default(),
        };
        let origin = parse_origin_json(origin_json_ptr)?;
        // read even when no pristine check uses them, so a null pointer with a nonzero count is always refused
        let ref_words = read_u128_words(ref_words_u64_ptr, n_ref_insts, "ref_words")?;
        let pristine = (!ref_words.is_empty()).then(|| {
            PristineCheck::from_reference(
                &words,
                &ref_words,
                origin.as_deref(),
                &PinSpec::default(),
            )
        });
        let rep = verify_words(&c.schema, &c.timing, &words, None, elf, &policy, pristine.as_ref());
        Ok((serde_json::to_vec(&rep).map_err(|e| e.to_string())?, rep.hazards.is_empty()))
    }));

    match res {
        Ok(Ok((bytes, clean))) => {
            alloc_bytes(&bytes, json_out, json_len_out);
            if clean { 0 } else { 1 }
        }
        Ok(Err(msg)) => {
            alloc_bytes(msg.as_bytes(), json_out, json_len_out);
            -1
        }
        Err(_) => {
            alloc_bytes(b"panic in sass_rs_verify_words_v2", json_out, json_len_out);
            -2
        }
    }
}

/// Verify `words` (with optional ELF64 buffer and `PolicyConfig` JSON): `sass_rs_verify_words_v2` with no
/// reference words, and the same return codes.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_verify_words(
    ctx: *const SassRsCtx,
    words_u64_ptr: *const u64,
    n_insts: usize,
    elf_ptr: *const u8,
    elf_len: usize,
    policy_json_ptr: *const c_char,
    json_out: *mut *mut u8,
    json_len_out: *mut usize,
) -> c_int {
    sass_rs_verify_words_v2(
        ctx,
        words_u64_ptr,
        n_insts,
        elf_ptr,
        elf_len,
        policy_json_ptr,
        std::ptr::null(),
        0,
        std::ptr::null(),
        json_out,
        json_len_out,
    )
}

/// Synthesize control words with optional reference stream and `origin` map, then independently re-verify.
/// `json_out` gets the `ScheduleResult` JSON (status, words, hazards) whenever the call returns 0 or 1.
/// Returns 0 when the schedule is Accepted with exactly `n_insts` rows, and then writes its `2 * n_insts`
/// u64s to `words_out_u64_ptr` if that is not null. Returns 1 when the schedule is not Accepted, or a NOP
/// carrier changed its row count, and leaves the buffer as it was. Returns -1 on bad input and -2 on a
/// panic, with the message in `json_out`.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_schedule_words_v2(
    ctx: *const SassRsCtx,
    words_u64_ptr: *const u64,
    n_insts: usize,
    elf_ptr: *const u8,
    elf_len: usize,
    policy_json_ptr: *const c_char,
    pin_json_ptr: *const c_char,
    ref_words_u64_ptr: *const u64,
    n_ref_insts: usize,
    origin_json_ptr: *const c_char,
    words_out_u64_ptr: *mut u64,
    json_out: *mut *mut u8,
    json_len_out: *mut usize,
) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(c_int, Vec<u8>), String> {
        let c = ctx.as_ref().ok_or("null ctx")?;
        let words = read_u128_words(words_u64_ptr, n_insts, "words")?;
        let elf = read_elf_slice(elf_ptr, elf_len)?;
        let policy: PolicyConfig = match cstr_opt(policy_json_ptr, "policy_json")?.filter(|s| !s.trim().is_empty()) {
            Some(js) => serde_json::from_str(js).map_err(|e| e.to_string())?,
            None => PolicyConfig::default(),
        };
        let pins: PinSpec = match cstr_opt(pin_json_ptr, "pin_json")?.filter(|s| !s.trim().is_empty()) {
            Some(js) => serde_json::from_str(js).map_err(|e| e.to_string())?,
            None => PinSpec::default(),
        };
        let origin = parse_origin_json(origin_json_ptr)?;
        let ref_words = read_u128_words(ref_words_u64_ptr, n_ref_insts, "ref_words")?;
        let ref_pair = (!ref_words.is_empty()).then(|| (&ref_words[..], origin.as_deref()));
        let sr = schedule_words_with_reference(
            &c.schema,
            &c.timing,
            &words,
            None,
            elf,
            &policy,
            &pins,
            ref_pair,
        );
        // Words reach the caller's buffer, and rc 0 says they may, only from an Accepted schedule of exactly
        // n_insts rows (V5).
        let words_out = if words_out_u64_ptr.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts_mut(words_out_u64_ptr, checked_u64_len(n_insts)?))
        };
        encode_schedule_response(&sr, n_insts, words_out)
    }));

    match res {
        Ok(Ok((rc, bytes))) => {
            alloc_bytes(&bytes, json_out, json_len_out);
            rc
        }
        Ok(Err(msg)) => {
            alloc_bytes(msg.as_bytes(), json_out, json_len_out);
            -1
        }
        Err(_) => {
            alloc_bytes(b"panic in sass_rs_schedule_words_v2", json_out, json_len_out);
            -2
        }
    }
}

/// Synthesize control words and independently re-verify from scratch: `sass_rs_schedule_words_v2` with no
/// reference words, and the same return codes.
#[no_mangle]
pub unsafe extern "C" fn sass_rs_schedule_words(
    ctx: *const SassRsCtx,
    words_u64_ptr: *const u64,
    n_insts: usize,
    elf_ptr: *const u8,
    elf_len: usize,
    policy_json_ptr: *const c_char,
    pin_json_ptr: *const c_char,
    words_out_u64_ptr: *mut u64,
    json_out: *mut *mut u8,
    json_len_out: *mut usize,
) -> c_int {
    sass_rs_schedule_words_v2(
        ctx,
        words_u64_ptr,
        n_insts,
        elf_ptr,
        elf_len,
        policy_json_ptr,
        pin_json_ptr,
        std::ptr::null(),
        0,
        std::ptr::null(),
        words_out_u64_ptr,
        json_out,
        json_len_out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use sass_ir::CtrlWord;
    use sass_policy::{InstPin, TimingMode};
    use sass_sched::ScheduleStats;
    use std::ffi::CString;
    use std::ptr::{null, null_mut};

    fn halves(words: &[u128]) -> Vec<u64> {
        words.iter().flat_map(|&w| [w as u64, (w >> 64) as u64]).collect()
    }

    /// The schedule and verify entry points on sm_100a's schema (V5). Accepted or clean words return 0
    /// and only they reach the caller's buffer; a pinned illegal control word returns 1 with its report, JSON
    /// asked for or not; a null word or reference pointer with a nonzero count, or a count too large for a
    /// slice, returns -1.
    #[test]
    fn entry_points_return_0_only_for_accepted_words() {
        let isa = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap();
        let path = |p: &str| CString::new(isa.join(p).to_str().unwrap()).unwrap();
        let arch = CString::new("sm_100a").unwrap();
        let (schemas, law, rules) = (path("schemas/sm_100a"), path("timing/law.json"), path("tools/stall/silicon_rules.json"));
        let ctx = unsafe {
            sass_rs_ctx_new(arch.as_ptr(), schemas.as_ptr(), law.as_ptr(), rules.as_ptr(), null(), null_mut(), null_mut())
        };
        assert!(!ctx.is_null());
        let samples: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(isa.join("schemas/sm_100a/samples.json")).unwrap()).unwrap();
        let isetp_hex = samples
            .as_object()
            .unwrap()
            .iter()
            .filter(|(vk, _)| vk.contains("ISETP"))
            .find_map(|(_, entry)| entry["examples"][0]["ic_hex"].as_str())
            .expect("an ISETP sample");
        let isetp = u128::from_str_radix(isetp_hex.trim_start_matches("0x"), 16).unwrap();
        let nop = unsafe { (*ctx).schema.nop_word().unwrap() };

        // Schedule two words through the C entry point: its rc, the caller's buffer, and the report if asked for.
        let schedule = |words: &[u128; 2], pins: &str, want_json: bool| -> (c_int, [u64; 4], Option<ScheduleResult>) {
            let input = halves(words);
            let pins = CString::new(pins).unwrap();
            let mut out = [9u64; 4];
            let (mut js, mut js_len): (*mut u8, usize) = (null_mut(), 0);
            let (js_p, len_p): (*mut *mut u8, *mut usize) =
                if want_json { (&mut js as *mut *mut u8, &mut js_len as *mut usize) } else { (null_mut(), null_mut()) };
            let rc = unsafe {
                sass_rs_schedule_words(ctx, input.as_ptr(), 2, null(), 0, null(), pins.as_ptr(), out.as_mut_ptr(), js_p, len_p)
            };
            let report = want_json.then(|| unsafe {
                let sr = serde_json::from_slice(std::slice::from_raw_parts(js, js_len)).unwrap();
                sass_rs_free_bytes(js, js_len);
                sr
            });
            (rc, out, report)
        };
        let verify = |words: &[u128]| -> c_int {
            let input = halves(words);
            unsafe { sass_rs_verify_words(ctx, input.as_ptr(), words.len(), null(), 0, null(), null_mut(), null_mut()) }
        };

        let empty = CtrlWord::empty();
        let plain = [empty.pack_into_u128(isetp, false), empty.pack_into_u128(nop, false)];
        let (rc, out, report) = schedule(&plain, "", true);
        let mut sr = report.unwrap();
        assert_eq!((rc, sr.status), (0, ScheduleStatus::Accepted));
        assert_eq!(out.to_vec(), halves(&sr.words));
        assert_eq!(verify(&sr.words), 0);
        // a NOP carrier that added a row would keep an Accepted schedule from the buffer and from rc 0
        sr.words.push(plain[1]);
        assert!(!delivers(&sr, 2));

        // stall 12 with yield 1 is an illegal control word, and the pin keeps it, so the final verify refuses
        let mut bad = CtrlWord::empty();
        bad.stall = 12;
        bad.yield_bit = true;
        let mut pins = PinSpec::default();
        pins.per_inst.push(InstPin::all());
        pins.per_inst.push(InstPin::default());
        let pins = serde_json::to_string(&pins).unwrap();
        let illegal = [bad.pack_into_u128(isetp, false), plain[1]];
        for want_json in [false, true] {
            let (rc, out, report) = schedule(&illegal, &pins, want_json);
            assert_eq!((rc, out), (1, [9; 4]));
            if let Some(sr) = report {
                assert_eq!(sr.status, ScheduleStatus::Refused);
            }
        }
        assert_eq!(verify(&illegal), 1);

        let mut out = [9u64; 4];
        let rc = unsafe {
            sass_rs_schedule_words(ctx, null(), 2, null(), 0, null(), null(), out.as_mut_ptr(), null_mut(), null_mut())
        };
        assert_eq!((rc, out), (-1, [9; 4]));
        // so are a null reference pointer with a nonzero count, and a count whose 2 * n would wrap to 0
        let input = halves(&plain);
        let rc = unsafe {
            sass_rs_verify_words_v2(ctx, input.as_ptr(), 2, null(), 0, null(), null(), 1, null(), null_mut(), null_mut())
        };
        assert_eq!(rc, -1);
        let rc = unsafe {
            sass_rs_schedule_words_v2(
                ctx,
                input.as_ptr(),
                2,
                null(),
                0,
                null(),
                null(),
                null(),
                1,
                null(),
                null_mut(),
                null_mut(),
                null_mut(),
            )
        };
        assert_eq!(rc, -1);
        let bad_utf8 = [0xffu8 as c_char, 0];
        let rc = unsafe {
            sass_rs_verify_words_v2(ctx, input.as_ptr(), 2, null(), 0, bad_utf8.as_ptr(), null(), 0, null(), null_mut(), null_mut())
        };
        assert_eq!(rc, -1);
        let rc = unsafe {
            sass_rs_schedule_words_v2(ctx, input.as_ptr(), 2, null(), 0, bad_utf8.as_ptr(), null(), null(), 0, null(), null_mut(), null_mut(), null_mut())
        };
        assert_eq!(rc, -1);
        let dummy_elf = [0x7fu8];
        let rc = unsafe {
            sass_rs_verify_words_v2(ctx, input.as_ptr(), 2, dummy_elf.as_ptr(), (isize::MAX as usize) + 1, null(), null(), 0, null(), null_mut(), null_mut())
        };
        assert_eq!(rc, -1);
        let rc = unsafe {
            sass_rs_verify_words(ctx, input.as_ptr(), usize::MAX / 2 + 1, null(), 0, null(), null_mut(), null_mut())
        };
        assert_eq!(rc, -1);
        unsafe { sass_rs_ctx_free(ctx) };
    }

    /// sass_rs_policy_json gives the library's own settings for a preset, and refuses a name it lacks.
    #[test]
    fn policy_json_is_the_presets_own_config() {
        let ask = |name: &str| -> (c_int, String) {
            let name = CString::new(name).unwrap();
            let (mut js, mut js_len): (*mut u8, usize) = (null_mut(), 0);
            let rc = unsafe { sass_rs_policy_json(name.as_ptr(), &mut js, &mut js_len) };
            let text = unsafe { String::from_utf8(std::slice::from_raw_parts(js, js_len).to_vec()).unwrap() };
            unsafe { sass_rs_free_bytes(js, js_len) };
            (rc, text)
        };
        for preset in [PolicyPreset::NvidiaMimicry, PolicyPreset::Conservative, PolicyPreset::Ultraslow] {
            let name = serde_json::to_value(preset).unwrap();
            let (rc, text) = ask(name.as_str().unwrap());
            assert_eq!(rc, 0, "{text}");
            assert_eq!(serde_json::from_str::<PolicyConfig>(&text).unwrap(), PolicyConfig::from_preset(preset));
        }
        let (rc, text) = ask("no_such_preset");
        assert_eq!(rc, -1);
        assert!(text.contains("unknown policy preset"), "{text}");
    }

    /// sass_rs_ctx_tables_json gives back the mined tables a context loaded: null without a tables file, the
    /// entries of a table it reads, nothing of one it has no name for, and -1 for a null context.
    #[test]
    fn ctx_tables_json_is_what_the_context_loaded() {
        let isa = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap();
        let path = |p: &Path| CString::new(p.to_str().unwrap()).unwrap();
        let tables = std::env::temp_dir().join(format!("sched_rs_ffi_tables_{}.json", std::process::id()));
        std::fs::write(&tables, r#"{"arch":"sm_100a","full_raw":{"A|B|C":4},"no_such_table":{"A|B|C":4}}"#).unwrap();
        let loaded = |bundle: Option<&Path>| -> (c_int, serde_json::Value) {
            let (arch, schemas) = (CString::new("sm_100a").unwrap(), path(&isa.join("schemas/sm_100a")));
            let (law, rules) = (path(&isa.join("timing/law.json")), path(&isa.join("tools/stall/silicon_rules.json")));
            let bundle = bundle.map(path);
            let ctx = unsafe {
                sass_rs_ctx_new_v2(arch.as_ptr(), schemas.as_ptr(), law.as_ptr(), rules.as_ptr(), null(),
                                   bundle.as_ref().map_or(null(), |b| b.as_ptr()), null(), null_mut(), null_mut())
            };
            assert!(!ctx.is_null());
            let (mut js, mut js_len): (*mut u8, usize) = (null_mut(), 0);
            let rc = unsafe { sass_rs_ctx_tables_json(ctx, &mut js, &mut js_len) };
            let value = unsafe { serde_json::from_slice(std::slice::from_raw_parts(js, js_len)).unwrap() };
            unsafe {
                sass_rs_free_bytes(js, js_len);
                sass_rs_ctx_free(ctx);
            }
            (rc, value)
        };
        assert_eq!(loaded(None), (0, serde_json::Value::Null));
        // the tables file is read by its leading byte: JSON here, MessagePack from the miner
        let (rc, value) = loaded(Some(tables.as_path()));
        std::fs::remove_file(&tables).unwrap();
        assert_eq!(rc, 0);
        assert_eq!(value["full_raw"], serde_json::json!({"A|B|C": 4}));
        assert!(value.get("no_such_table").is_none(), "{value}");
        let (mut js, mut js_len): (*mut u8, usize) = (null_mut(), 0);
        assert_eq!(unsafe { sass_rs_ctx_tables_json(null(), &mut js, &mut js_len) }, -1);
        unsafe { sass_rs_free_bytes(js, js_len) };
    }

    /// The schedule call's rc and buffer on a hand-made result (V5, G2 P2): only an Accepted schedule of
    /// exactly the caller's rows returns 0 and fills the buffer. Any other returns 1 and leaves the buffer as it
    /// was, and the report, words and all, comes back either way.
    #[test]
    fn words_out_must_match_the_schedule_row_for_row_and_mismatch_still_returns_report() {
        let words = [1u128 | (2u128 << 64), 3u128];
        let mut out = [0u64; 4];
        copy_words_out(&words, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 0]);

        let mut sr = ScheduleResult {
            status: ScheduleStatus::Accepted,
            words: words.to_vec(),
            hazards: Vec::new(),
            own_accepted: Vec::new(),
            own_accepted_routed: Vec::new(),
            own_accepted_routes: Vec::new(),
            guessed_rw: Vec::new(),
            infeasibilities: Vec::new(),
            stats: ScheduleStats {
                solver_rounds: 1,
                inst_count: 2,
                total_stalls: 2,
                yield1_count: 0,
                reuse_count: 0,
            },
        };
        // Accepted with the caller's 2 rows: rc 0, and the words reach the buffer.
        let mut full = [9u64; 4];
        let (rc, _) = encode_schedule_response(&sr, 2, Some(&mut full)).unwrap();
        assert_eq!((rc, full), (0, [1, 2, 3, 0]));
        // A NOP carrier added a row to a 1-row input: rc 1, the 1-row buffer untouched, and the report holds both words.
        let mut short = [9u64; 2];
        let (rc, json_bytes) = encode_schedule_response(&sr, 1, Some(&mut short)).unwrap();
        assert_eq!((rc, short), (1, [9, 9]));
        let parsed: serde_json::Value = serde_json::from_slice(&json_bytes).unwrap();
        assert_eq!(parsed["status"], "Accepted");
        assert_eq!(parsed["words"].as_array().unwrap().len(), 2);
        // Refused with the caller's 2 rows: rc 1, and the buffer untouched.
        sr.status = ScheduleStatus::Refused;
        let mut full = [9u64; 4];
        let (rc, _) = encode_schedule_response(&sr, 2, Some(&mut full)).unwrap();
        assert_eq!((rc, full), (1, [9; 4]));
    }

    #[test]
    fn policy_serde_derives_from_preset_and_pristine_never_trusts_pin_rows() {
        let hw: PolicyConfig = serde_json::from_str(r#"{"preset":"hardware"}"#).unwrap();
        assert_eq!(hw.preset, PolicyPreset::Hardware);
        assert_eq!(hw.timing_mode, TimingMode::Hardware);
        assert!(hw.compiled_own);
        assert!(!hw.enable_reuse_synthesis);

        let mm: PolicyConfig = serde_json::from_str(r#"{"preset":"exact_safe"}"#).unwrap();
        assert_eq!(mm.preset, PolicyPreset::NvidiaMimicry);
        assert_eq!(mm.timing_mode, TimingMode::NvidiaMimicry);
        assert!(mm.compiled_own);

        let mut pin = PinSpec::default();
        pin.pristine_rows.insert(0);
        pin.pristine_rows.insert(1);
        pin.per_inst.push(InstPin::all());
        let pc = PristineCheck::from_reference(&[10, 20], &[10, 99], None, &pin);
        assert!(pc.contains_row(0));
        assert!(!pc.contains_row(1));
        assert!(!pc.whole_program_pristine_words(&[10, 20]));
    }

    #[test]
    fn ffi_rejects_null_with_nonzero_count_and_invalid_utf8() {
        unsafe {
            assert!(read_u128_words(std::ptr::null(), 1, "words").is_err());
            let bad = [0xffu8 as std::os::raw::c_char, 0];
            assert!(cstr_opt(bad.as_ptr(), "policy_json").is_err());
            let stamp = std::ffi::CStr::from_ptr(super::sass_rs_build_stamp())
                .to_str()
                .unwrap();
            assert_eq!(stamp.len(), 64);
            assert!(stamp.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        }
    }

    #[test]
    fn ffi_schedule_v2_returns_json_report_even_on_null_or_err() {
        let arch = CString::new("sm_120a").unwrap();
        let schemas =
            CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../schemas/sm_120a")).unwrap();
        let law =
            CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../timing/law.json")).unwrap();
        let sr = CString::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tools/stall/silicon_rules.json"
        ))
        .unwrap();
        let cp = CString::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../timing/contract_positions.json"
        ))
        .unwrap();
        unsafe {
            let mut ep: *mut u8 = std::ptr::null_mut();
            let mut el: usize = 0;
            let ctx = sass_rs_ctx_new_v2(
                arch.as_ptr(),
                schemas.as_ptr(),
                law.as_ptr(),
                sr.as_ptr(),
                cp.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &mut ep,
                &mut el,
            );
            if ctx.is_null() {
                let emsg = if !ep.is_null() && el > 0 {
                    let s = String::from_utf8_lossy(std::slice::from_raw_parts(ep, el)).into_owned();
                    sass_rs_free_bytes(ep, el);
                    s
                } else {
                    String::from("unknown error")
                };
                panic!("ctx_new_v2 failed: {emsg}");
            }
            let mut jp: *mut u8 = std::ptr::null_mut();
            let mut jl: usize = 0;
            // Bad policy JSON fails cleanly without silent fallback.
            let bad_pol = CString::new("{\"preset\":\"hardware\"").unwrap();
            let rc = sass_rs_schedule_words_v2(
                ctx,
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
                bad_pol.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
                &mut jp,
                &mut jl,
            );
            assert_eq!(rc, -1);
            assert!(!jp.is_null() && jl > 0);
            sass_rs_free_bytes(jp, jl);
            sass_rs_ctx_free(ctx);
        }
    }

    // ABI 5: cycle counts past 255 and fixed-latency windows past 64 cycles (T16, V16). The bridge's
    // ABI_VERSION must move with it, so that a stale library or a stale bridge is refused.
    #[test]
    fn the_abi_is_5() {
        assert_eq!(sass_rs_abi_version(), 5);
    }

    #[test]
    fn ffi_verify_words_v2_vouches_tryalloc_with_reference_even_when_compiled_own_false() {
        let arch = CString::new("sm_100a").unwrap();
        let schemas =
            CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../schemas/sm_100a")).unwrap();
        let law =
            CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../timing/law.json")).unwrap();
        let sr = CString::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../tools/stall/silicon_rules.json"
        ))
        .unwrap();
        let cp = CString::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../timing/contract_positions.json"
        ))
        .unwrap();
        let c1 = sass_ir::CtrlWord {
            stall: 1,
            yield_bit: false,
            write_bar: 7,
            read_bar: 7,
            wait_mask: 0,
            reuse_mask: 0,
        };
        let c_ta = sass_ir::CtrlWord { write_bar: 0, ..c1 };
        let c5 = sass_ir::CtrlWord { stall: 5, wait_mask: 1, ..c1 };
        // Fixed sm_100a words from `sass assemble`, so the test does not depend on the
        // regenerated samples. pack_into_u128 replaces their control bits.
        let words = [
            c1.pack_into_u128(0x000fc200078e020b0000000910127224, false), // IMAD R18, R16, R9, R11
            c1.pack_into_u128(0x000fc200000000000000000000007918, false), // NOP
            c_ta.pack_into_u128(0x000fc20008000600000000e8000079c8, false), // USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xe8
            c5.pack_into_u128(0x000fc20003800000000000000000794d, false), // EXIT
        ];
        let words_u64: Vec<u64> = words
            .iter()
            .flat_map(|&w| [w as u64, (w >> 64) as u64])
            .collect();
        let pol = CString::new(r#"{"preset":"conservative"}"#).unwrap();

        unsafe {
            let mut ep: *mut u8 = std::ptr::null_mut();
            let mut el: usize = 0;
            let ctx = sass_rs_ctx_new_v2(
                arch.as_ptr(),
                schemas.as_ptr(),
                law.as_ptr(),
                sr.as_ptr(),
                cp.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &mut ep,
                &mut el,
            );
            assert!(!ctx.is_null());

            let mut jp1: *mut u8 = std::ptr::null_mut();
            let mut jl1: usize = 0;
            let rc_no_ref = sass_rs_verify_words_v2(
                ctx,
                words_u64.as_ptr(),
                words.len(),
                std::ptr::null(),
                0,
                pol.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                &mut jp1,
                &mut jl1,
            );
            assert_eq!(rc_no_ref, 1, "without ref_words TryAllocUndrained stands");
            sass_rs_free_bytes(jp1, jl1);

            let mut jp2: *mut u8 = std::ptr::null_mut();
            let mut jl2: usize = 0;
            let rc_with_ref = sass_rs_verify_words_v2(
                ctx,
                words_u64.as_ptr(),
                words.len(),
                std::ptr::null(),
                0,
                pol.as_ptr(),
                words_u64.as_ptr(),
                words.len(),
                std::ptr::null(),
                &mut jp2,
                &mut jl2,
            );
            let rep2 = String::from_utf8_lossy(std::slice::from_raw_parts(jp2, jl2)).into_owned();
            sass_rs_free_bytes(jp2, jl2);
            assert_eq!(rc_with_ref, 0, "with ref_words conservative verify must vouch TryAllocUndrained: {rep2}");
            sass_rs_ctx_free(ctx);
        }
    }
}
