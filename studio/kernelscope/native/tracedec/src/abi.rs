//! C ABI definitions, the compile-time source fingerprint and the port stamp of `tracedec`.

/// 3: the record filter is gone, and `tracedec_ref_sha` gives the port stamp.
/// 4: `tracedec_sasstrace_decode` writes its handle through an out pointer, and takes the status and
/// ring offsets signed (a negative one reads from the buffer's end, as Python's `struct` does).
/// 5: `tracedec_sasstrace_free` takes the address of the handle pointer and nulls it as it frees; a guard
/// scan sets `short_word` where main's raises; `ERR_SHORT_BUF` names the read that does not fit.
/// 6: `ERR_OFFSET_RANGE`: an offset leaves an i64, and the glue runs main's code for that decode.
pub const ABI_VERSION: u32 = 6;

pub const GUARD_OK: i32 = 0;
pub const GUARD_ERR_NULL: i32 = 2;
pub const GUARD_ERR_PANIC: i32 = 3;

pub const PROFILE_VECTOR: u32 = 0;
pub const PROFILE_USTGR: u32 = 1;

pub const STATUS_NOTE_NONE: u32 = 0;
pub const STATUS_NOTE_BAD_TAG: u32 = 1;
pub const STATUS_NOTE_NO_STATUS: u32 = 2;

pub const ERR_OK: u32 = 0;
/// a read main makes that does not fit the buffer: `i64_a` its offset as Python's `struct` takes it (a
/// negative one counts from the end), `u64_a` its size in bytes
pub const ERR_SHORT_BUF: u32 = 1;
pub const ERR_STATUS_IDX: u32 = 2;
pub const ERR_RING0_ALIGN: u32 = 3;
pub const ERR_RING_OFFSET: u32 = 4;
pub const ERR_RING_PAST_END: u32 = 5;
pub const ERR_LANE_DISAGREE: u32 = 6;
pub const ERR_SLOT_MAP: u32 = 7;
pub const ERR_NOT_CONTIGUOUS: u32 = 8;
pub const ERR_INTERNAL_PANIC: u32 = 9;
pub const ERR_BAD_ARGS: u32 = 10;
/// an offset main computes leaves an i64 (main's integers are unbounded, so it reads where an i64 cannot
/// say): the decode stops there and hands back nothing, and the glue runs main's code for it (LEGACY)
pub const ERR_OFFSET_RANGE: u32 = 11;

/// The sha256 of the Python twins this crate ports (`_native.py` `PORTED` and `py_stamp`), written by
/// `python -m lineinfo_split.sasstrace._native --write` once a change to them is ported here.
pub const REF_SHA: &str = include_str!("../REF_SHA");

/// FNV-1a 64-bit hash over the crate's Rust source files in a fixed order,
/// separated by `0xff`, matching `_native.py::_src_hash()`.
const fn fnv_feed(mut h: u64, data: &[u8], sep: bool) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut i = 0;
    while i < data.len() {
        h ^= data[i] as u64;
        h = h.wrapping_mul(PRIME);
        i += 1;
    }
    if sep {
        h ^= 0xff;
        h = h.wrapping_mul(PRIME);
    }
    h
}

pub const SRC_HASH: u64 = {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h = fnv_feed(h, include_bytes!("lib.rs"), true);
    h = fnv_feed(h, include_bytes!("abi.rs"), true);
    h = fnv_feed(h, include_bytes!("guard.rs"), true);
    h = fnv_feed(h, include_bytes!("sasstrace.rs"), true);
    h = fnv_feed(h, include_bytes!("sassflow.rs"), true);
    h = fnv_feed(h, include_bytes!("bank_timing.rs"), true);
    h = fnv_feed(h, include_bytes!("ktime.rs"), true);
    h = fnv_feed(h, include_bytes!("sassdiff.rs"), true);
    h = fnv_feed(h, include_bytes!("page_fmt.rs"), false);
    h
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuardResult {
    pub intact: u32,
    /// 1 when the word scan reached the last, short word of a guard of no multiple of 4 bytes
    pub short_word: u32,
    pub diff_bytes: u64,
    pub first: u64,
    pub last: u64,
    pub n_words: u32,
    pub _pad1: u32,
    pub word_offs: [u64; 8],
    pub word_vals: [u32; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackedRecord {
    pub seq: u32,
    pub row: u32,
    pub reg: u32,
    pub kind: u32,
    pub mask: u32,
    pub stored: u32,
    pub slot: u32,
    pub lanes: [u32; 32],
}

const _: () = assert!(core::mem::size_of::<PackedRecord>() == 156);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarpMeta {
    pub ring_idx: u32,
    pub seen: u32,
    pub status_note: u32,
    pub bad_tag: u32,
    pub ring_off: i64,
    pub rec_offset: u64,
    pub rec_count: u64,
    pub total: u64,
    pub lost: u64,
    pub missing_offset: u64,
    pub missing_count: u64,
    pub near_limit: u32,
    pub has_tail: u32,
    pub tail: PackedRecord,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeError {
    pub code: u32,
    pub warp_i: u32,
    pub slot: u32,
    pub seq: u32,
    pub u64_a: u64,
    pub u64_b: u64,
    pub i64_a: i64,
    pub i64_b: i64,
    pub n_list_a: u32,
    pub n_list_b: u32,
    pub list_a: [u32; 6],
    pub list_b: [u32; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DecodeSummary {
    pub err: DecodeError,
    pub warps_ptr: *const WarpMeta,
    pub warps_len: usize,
    pub records_ptr: *const PackedRecord,
    pub records_len: usize,
    pub missing_ptr: *const u32,
    pub missing_len: usize,
}
