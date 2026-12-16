//! Compact mmap-able `.srw` binary format for `rw_synth` artifacts.
//!
//! Layout (all little-endian):
//!   [0..288]    Fixed header (`SRWBIN01`, version 2, content SHA-256, section offsets/counts,
//!               then at 272 the builder, the `SRC_HASH` of the library that wrote the image,
//!               and at 280 the digest of the whole file, `image_digest`)
//!   meta        The artifact's `_meta` value as its raw JSON text (`{}` when absent)
//!   arena       UTF-8 string arena (spec keys, possets, form keys, barrier keys, vks, statuses)
//!   specs_bkt   Open-address hash table (`hash32: u32, idx_plus_1: u32`) -> `spec_keys`
//!   spec_keys   Sorted `SpecKeyRec` (`str_off, str_len, pos_start, pos_count`)
//!   possets     `PossetRec` (`str_off, str_len, ent_start, ent_count`)
//!   entries     `EntryRec` (`op: u8, sub: u8, w_w: u16, w_r: u16, pad: u16, n: u32, conf: f32`)
//!   forms_bkt   Open-address hash table -> `form_keys`
//!   form_keys   Sorted `FormKeyRec` (`str_off, str_len, pair_start, pair_count`)
//!   form_pairs  `FormPairRec` (`op: u8, sub: u8`)
//!   bar_bkt     Open-address hash table -> `barrier_keys`
//!   bar_keys    Sorted `StrSpan` (`str_off, str_len`)
//!   vk_bkt      Open-address hash table -> `vk_recs`
//!   vk_recs     Sorted `VkRec` (vk span, status span, probed, evicted, key_idx range, flags)
//!   vk_key_idx  `u32` array of indices into `spec_keys`
//!
//! Open (`SrwStore::from_cached_file`) refuses, in this order: a file shorter than the header,
//! another magic, another version, another content sha256 (when one is expected), another
//! builder than this library's `SRC_HASH`, a section outside the file, a digest that is not
//! `image_digest` of the file, and meta that is not UTF-8. So an image that was altered, cut
//! short, zero-filled after a crash, written by another library or renamed into place from
//! elsewhere is refused, and the caller builds it again.
//!
//! Python's `json` and `gzip` stay the reference. `build_artifact` takes only artifacts it can
//! read exactly as Python's main path reads them, and returns `Err` for anything else, so that
//! Python parses that artifact itself: the gzip members are read as `gzip.decompress` reads
//! them, the whole document is validated by `serde_json`, the last of duplicate top-level keys
//! wins, and a duplicate spec key, posset or form key, an entry that is not exactly five
//! integers or six named fields with `conf` written exactly `1.0`, or a `barrier_keys` or
//! `source_forms` value of another shape is refused.
//!
//! Before any of that, one linear pass (`check_text_shape`) refuses a decompressed text longer
//! than `i32::MAX` bytes, nested deeper than `MAX_NESTING`, or holding a run of more than
//! `MAX_DIGIT_RUN` digits outside strings, which Python's whole-document parse may refuse
//! (`RecursionError`, the integer digit limit) and which would let the scanner recurse deeply.
//!
//! Images are written as a new read-only file (0o444 less the umask) and renamed into place,
//! and nothing opens an image for writing, so a mapped image is never changed under a reader by
//! this library. A stated limit of any mapped design remains: a process that truncates or
//! rewrites a mapped image in place (root, or after a `chmod`) can kill a reader with SIGBUS,
//! which `catch_unwind` cannot catch, as with a shared library truncated under a running program.
//! And a write after open is not seen, because the digest is checked only at open.

use flate2::bufread::GzDecoder;
use memmap2::Mmap;
use rustc_hash::FxHashMap;
use serde_json::value::RawValue;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

const MAGIC: &[u8; 8] = b"SRWBIN01";
const VERSION: u32 = 2;
const HEADER_SIZE: usize = 288;
/// The header's u64 builder, the `SRC_HASH` of the library that wrote the image.
const BUILDER_OFF: usize = 272;
/// The header's u64 digest of the whole file (`image_digest`), written last.
const DIGEST_OFF: usize = 280;

const SPEC_KEY_REC_SIZE: usize = 16;
const POSSET_REC_SIZE: usize = 16;
const ENTRY_REC_SIZE: usize = 16;
const FORM_KEY_REC_SIZE: usize = 16;
const FORM_PAIR_REC_SIZE: usize = 2;
const BARRIER_KEY_REC_SIZE: usize = 8;
const VK_REC_SIZE: usize = 36;
const BUCKET_SIZE: usize = 8;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryView {
    pub op: u8,
    pub sub: u8,
    pub w_w: u16,
    pub w_r: u16,
    pub n: u32,
    pub conf: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormPair {
    pub op: u8,
    pub sub: u8,
}

#[derive(Clone, Copy, Debug)]
struct Header {
    content_sha256: [u8; 32],
    builder: u64,
    digest: u64,
    meta_off: usize,
    meta_len: usize,
    arena_off: usize,
    arena_len: usize,
    specs_bkt_off: usize,
    specs_bkt_cap: usize,
    spec_keys_off: usize,
    spec_keys_len: usize,
    possets_off: usize,
    possets_len: usize,
    entries_off: usize,
    entries_len: usize,
    forms_bkt_off: usize,
    forms_bkt_cap: usize,
    form_keys_off: usize,
    form_keys_len: usize,
    form_pairs_off: usize,
    form_pairs_len: usize,
    bar_bkt_off: usize,
    bar_bkt_cap: usize,
    bar_keys_off: usize,
    bar_keys_len: usize,
    vk_bkt_off: usize,
    vk_bkt_cap: usize,
    vk_recs_off: usize,
    vk_recs_len: usize,
    vk_key_idx_off: usize,
    vk_key_idx_len: usize,
}

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => m.as_ref(),
            Backing::Owned(v) => v.as_slice(),
        }
    }
}

/// Lazily computed MMA oracle widths table:
/// `(is_reg_mma, opc, shape_no_v) -> vec of (ordinal, max_w_w, max_w_r)`.
pub type MmaWidthsMap = FxHashMap<(bool, String, String), Vec<(u8, u16, u16)>>;

pub struct SrwStore {
    backing: Backing,
    hdr: Header,
    mma_oracle: OnceLock<MmaWidthsMap>,
}

#[inline]
fn read_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_u64(b: &[u8], off: usize) -> Option<u64> {
    let s = b.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[inline]
fn read_f32(b: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_bits(read_u32(b, off)?))
}

#[inline]
fn write_u32_at(buf: &mut [u8], off: usize, val: u32) {
    if let Some(dst) = buf.get_mut(off..off + 4) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[inline]
fn write_u64_at(buf: &mut [u8], off: usize, val: u64) {
    if let Some(dst) = buf.get_mut(off..off + 8) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

/// The digest of a whole image, stored at `DIGEST_OFF` and checked at every open. Its own eight
/// bytes (word 35, bytes 280..288) are read as zero, so it is computed over the finished image.
/// It is not cryptographic: it catches an accidental or careless change, not an attacker who
/// can write the cache. Each step xors the word in, multiplies by the FNV prime, and then folds
/// the high half into the low half (`h ^= h >> 32`). Each of the three is a bijection of `h` for
/// a fixed word, so a change of any one word always changes the result. The fold is there
/// because the multiply alone is linear in bit 63: without it, flipping the top bit of two words
/// left the digest unchanged. The length is folded in last.
fn image_digest(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, chunk) in b.chunks(8).enumerate() {
        let mut w = [0u8; 8];
        if i != DIGEST_OFF / 8 {
            w[..chunk.len()].copy_from_slice(chunk);
        }
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0100_0000_01b3);
        h ^= h >> 32;
    }
    h ^ b.len() as u64
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// FIPS 180-4 SHA-256 without external dependencies.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn hex_encode_sha256(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

pub fn hex_decode_sha256(hex: &str) -> Result<[u8; 32], String> {
    let b = hex.as_bytes();
    if b.len() != 64 {
        return Err(format!("expected 64-char sha256 hex, got len {}", b.len()));
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(b[i * 2])?;
        let lo = hex_nibble(b[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(c: u8) -> Result<u8, String> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(format!("invalid hex byte {c}")),
    }
}

fn check_span(
    total: usize,
    off: usize,
    count: usize,
    elem_size: usize,
    name: &str,
) -> Result<(), String> {
    let bytes = count
        .checked_mul(elem_size)
        .ok_or_else(|| format!("{name}: size overflow"))?;
    let end = off
        .checked_add(bytes)
        .ok_or_else(|| format!("{name}: offset overflow"))?;
    if end > total {
        return Err(format!("{name}: out of bounds ({end} > {total})"));
    }
    Ok(())
}

fn check_pow2_or_zero(cap: usize, name: &str) -> Result<(), String> {
    if cap != 0 && !cap.is_power_of_two() {
        return Err(format!("{name}: bucket cap {cap} is not power of two"));
    }
    Ok(())
}

impl Header {
    /// Parses and checks a whole image, in the order the module doc gives. `expected_sha256`
    /// is the artifact's sha256 when the caller knows it.
    fn parse(data: &[u8], expected_sha256: Option<&[u8; 32]>) -> Result<Self, String> {
        if data.len() < HEADER_SIZE {
            return Err("truncated .srw header".to_string());
        }
        if &data[0..8] != MAGIC {
            return Err("invalid .srw magic".to_string());
        }
        let ver = read_u32(data, 8).ok_or("header read error")?;
        if ver != VERSION {
            return Err(format!("unsupported .srw version {ver}"));
        }
        let mut content_sha256 = [0u8; 32];
        content_sha256.copy_from_slice(&data[16..48]);
        if let Some(exp) = expected_sha256 {
            if &content_sha256 != exp {
                return Err("cached .srw content_sha256 mismatch".to_string());
            }
        }
        let builder = read_u64(data, BUILDER_OFF).ok_or("header read")?;
        if builder != crate::SRC_HASH {
            return Err(format!(
                ".srw built by another library ({builder:016x}, this one is {:016x})",
                crate::SRC_HASH
            ));
        }
        let digest = read_u64(data, DIGEST_OFF).ok_or("header read")?;

        let meta_off = read_u64(data, 48).ok_or("header read")? as usize;
        let meta_len = read_u64(data, 56).ok_or("header read")? as usize;
        let arena_off = read_u64(data, 64).ok_or("header read")? as usize;
        let arena_len = read_u64(data, 72).ok_or("header read")? as usize;
        let specs_bkt_off = read_u64(data, 80).ok_or("header read")? as usize;
        let specs_bkt_cap = read_u32(data, 88).ok_or("header read")? as usize;
        let spec_keys_off = read_u64(data, 96).ok_or("header read")? as usize;
        let spec_keys_len = read_u32(data, 104).ok_or("header read")? as usize;
        let possets_off = read_u64(data, 112).ok_or("header read")? as usize;
        let possets_len = read_u32(data, 120).ok_or("header read")? as usize;
        let entries_off = read_u64(data, 128).ok_or("header read")? as usize;
        let entries_len = read_u32(data, 136).ok_or("header read")? as usize;
        let forms_bkt_off = read_u64(data, 144).ok_or("header read")? as usize;
        let forms_bkt_cap = read_u32(data, 152).ok_or("header read")? as usize;
        let form_keys_off = read_u64(data, 160).ok_or("header read")? as usize;
        let form_keys_len = read_u32(data, 168).ok_or("header read")? as usize;
        let form_pairs_off = read_u64(data, 176).ok_or("header read")? as usize;
        let form_pairs_len = read_u32(data, 184).ok_or("header read")? as usize;
        let bar_bkt_off = read_u64(data, 192).ok_or("header read")? as usize;
        let bar_bkt_cap = read_u32(data, 200).ok_or("header read")? as usize;
        let bar_keys_off = read_u64(data, 208).ok_or("header read")? as usize;
        let bar_keys_len = read_u32(data, 216).ok_or("header read")? as usize;
        let vk_bkt_off = read_u64(data, 224).ok_or("header read")? as usize;
        let vk_bkt_cap = read_u32(data, 232).ok_or("header read")? as usize;
        let vk_recs_off = read_u64(data, 240).ok_or("header read")? as usize;
        let vk_recs_len = read_u32(data, 248).ok_or("header read")? as usize;
        let vk_key_idx_off = read_u64(data, 256).ok_or("header read")? as usize;
        let vk_key_idx_len = read_u32(data, 264).ok_or("header read")? as usize;

        let total = data.len();
        check_span(total, meta_off, meta_len, 1, "meta")?;
        check_span(total, arena_off, arena_len, 1, "arena")?;
        check_pow2_or_zero(specs_bkt_cap, "specs_bkt")?;
        check_span(total, specs_bkt_off, specs_bkt_cap, BUCKET_SIZE, "specs_bkt")?;
        check_span(total, spec_keys_off, spec_keys_len, SPEC_KEY_REC_SIZE, "spec_keys")?;
        check_span(total, possets_off, possets_len, POSSET_REC_SIZE, "possets")?;
        check_span(total, entries_off, entries_len, ENTRY_REC_SIZE, "entries")?;
        check_pow2_or_zero(forms_bkt_cap, "forms_bkt")?;
        check_span(total, forms_bkt_off, forms_bkt_cap, BUCKET_SIZE, "forms_bkt")?;
        check_span(total, form_keys_off, form_keys_len, FORM_KEY_REC_SIZE, "form_keys")?;
        check_span(total, form_pairs_off, form_pairs_len, FORM_PAIR_REC_SIZE, "form_pairs")?;
        check_pow2_or_zero(bar_bkt_cap, "bar_bkt")?;
        check_span(total, bar_bkt_off, bar_bkt_cap, BUCKET_SIZE, "bar_bkt")?;
        check_span(total, bar_keys_off, bar_keys_len, BARRIER_KEY_REC_SIZE, "bar_keys")?;
        check_pow2_or_zero(vk_bkt_cap, "vk_bkt")?;
        check_span(total, vk_bkt_off, vk_bkt_cap, BUCKET_SIZE, "vk_bkt")?;
        check_span(total, vk_recs_off, vk_recs_len, VK_REC_SIZE, "vk_recs")?;
        check_span(total, vk_key_idx_off, vk_key_idx_len, 4, "vk_key_idx")?;

        if image_digest(data) != digest {
            return Err(".srw digest mismatch (the image was changed or cut short)".to_string());
        }

        std::str::from_utf8(&data[meta_off..meta_off + meta_len])
            .map_err(|e| format!("meta not utf8: {e}"))?;

        Ok(Header {
            content_sha256,
            builder,
            digest,
            meta_off,
            meta_len,
            arena_off,
            arena_len,
            specs_bkt_off,
            specs_bkt_cap,
            spec_keys_off,
            spec_keys_len,
            possets_off,
            possets_len,
            entries_off,
            entries_len,
            forms_bkt_off,
            forms_bkt_cap,
            form_keys_off,
            form_keys_len,
            form_pairs_off,
            form_pairs_len,
            bar_bkt_off,
            bar_bkt_cap,
            bar_keys_off,
            bar_keys_len,
            vk_bkt_off,
            vk_bkt_cap,
            vk_recs_off,
            vk_recs_len,
            vk_key_idx_off,
            vk_key_idx_len,
        })
    }
}

struct ArenaBuilder {
    bytes: Vec<u8>,
    intern: FxHashMap<String, (u32, u32)>,
}

impl ArenaBuilder {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            intern: FxHashMap::default(),
        }
    }

    fn push_unique(&mut self, s: &str) -> Result<(u32, u32), String> {
        let off = u32::try_from(self.bytes.len()).map_err(|_| "arena > 4 GiB".to_string())?;
        let len = u32::try_from(s.len()).map_err(|_| "string > 4 GiB".to_string())?;
        // The end too must fit a u32, or a reader's `off + len` would wrap.
        off.checked_add(len).ok_or_else(|| "arena > 4 GiB".to_string())?;
        self.bytes.extend_from_slice(s.as_bytes());
        Ok((off, len))
    }

    fn intern(&mut self, s: &str) -> Result<(u32, u32), String> {
        if let Some(&span) = self.intern.get(s) {
            return Ok(span);
        }
        let span = self.push_unique(s)?;
        self.intern.insert(s.to_string(), span);
        Ok(span)
    }
}

fn build_hash_buckets<'a, F>(count: usize, key_at: F) -> Result<(usize, Vec<u8>), String>
where
    F: Fn(usize) -> &'a [u8],
{
    if count == 0 {
        return Ok((0, Vec::new()));
    }
    let min_cap = ((count as u64) * 100 / 65 + 1) as usize;
    let cap = min_cap.next_power_of_two().max(8);
    let mask = cap - 1;
    let mut out = vec![0u8; cap * BUCKET_SIZE];
    for idx in 0..count {
        let key = key_at(idx);
        let h = fnv1a_64(key);
        let h32 = (h >> 32) as u32;
        let mut slot = (h as usize) & mask;
        loop {
            let off = slot * BUCKET_SIZE;
            let cur = read_u32(&out, off + 4).unwrap_or(0);
            if cur == 0 {
                write_u32_at(&mut out, off, h32);
                write_u32_at(&mut out, off + 4, (idx + 1) as u32);
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    Ok((cap, out))
}

/// One spec entry, strictly: an array of exactly five non-negative integers that fit (op, sub,
/// w_w, w_r, n), or an object with exactly the keys op, sub, w_w, w_r, n and conf, the first
/// five such integers and conf a JSON float equal to 1.0. The scanner's caller has already
/// checked that conf is written exactly `1.0` (`JsonScanner::parse_entry`). Python
/// keeps an object entry as it is, so only that form gives Python the same values; anything
/// else is refused and Python parses the artifact.
fn parse_entry(val: &Value) -> Result<EntryView, String> {
    if let Some(arr) = val.as_array() {
        if arr.len() != 5 {
            return Err(format!("spec entry array of length {} (5 expected)", arr.len()));
        }
        let op = u8::try_from(arr[0].as_u64().ok_or("bad entry op")?)
            .map_err(|_| "entry op overflow".to_string())?;
        let sub = u8::try_from(arr[1].as_u64().ok_or("bad entry sub")?)
            .map_err(|_| "entry sub overflow".to_string())?;
        let w_w = u16::try_from(arr[2].as_u64().ok_or("bad entry w_w")?)
            .map_err(|_| "entry w_w overflow".to_string())?;
        let w_r = u16::try_from(arr[3].as_u64().ok_or("bad entry w_r")?)
            .map_err(|_| "entry w_r overflow".to_string())?;
        let n = u32::try_from(arr[4].as_u64().ok_or("bad entry n")?)
            .map_err(|_| "entry n overflow".to_string())?;
        return Ok(EntryView {
            op,
            sub,
            w_w,
            w_r,
            n,
            conf: 1.0,
        });
    }
    if let Some(obj) = val.as_object() {
        let named = ["op", "sub", "w_w", "w_r", "n", "conf"];
        if obj.len() != named.len() || !named.iter().all(|k| obj.contains_key(*k)) {
            return Err("spec entry object without exactly op, sub, w_w, w_r, n, conf".to_string());
        }
        let op = u8::try_from(
            obj.get("op")
                .and_then(|v| v.as_u64())
                .ok_or("bad entry.op")?,
        )
        .map_err(|_| "entry op overflow".to_string())?;
        let sub = u8::try_from(
            obj.get("sub")
                .and_then(|v| v.as_u64())
                .ok_or("bad entry.sub")?,
        )
        .map_err(|_| "entry sub overflow".to_string())?;
        let w_w = u16::try_from(
            obj.get("w_w")
                .and_then(|v| v.as_u64())
                .ok_or("bad entry.w_w")?,
        )
        .map_err(|_| "entry w_w overflow".to_string())?;
        let w_r = u16::try_from(
            obj.get("w_r")
                .and_then(|v| v.as_u64())
                .ok_or("bad entry.w_r")?,
        )
        .map_err(|_| "entry w_r overflow".to_string())?;
        let n = u32::try_from(obj.get("n").and_then(|v| v.as_u64()).ok_or("bad entry.n")?)
            .map_err(|_| "entry n overflow".to_string())?;
        let conf_ok = obj
            .get("conf")
            .is_some_and(|v| v.is_f64() && v.as_f64() == Some(1.0));
        if !conf_ok {
            return Err("spec entry conf is not the float 1.0".to_string());
        }
        let conf = 1.0f32;
        return Ok(EntryView {
            op,
            sub,
            w_w,
            w_r,
            n,
            conf,
        });
    }
    Err("spec entry is neither array nor object".to_string())
}

fn ps_of_entries(entries: &[EntryView]) -> String {
    let mut pairs: Vec<(u8, u8)> = entries.iter().map(|e| (e.op, e.sub)).collect();
    pairs.sort_unstable();
    let mut s = String::new();
    for (idx, (op, sub)) in pairs.into_iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        use std::fmt::Write;
        let _ = write!(s, "{op}.{sub}");
    }
    s
}

/// The deepest nesting of `[` and `{` that `build_artifact` takes. Real artifacts nest about
/// five deep; Python's parse raises `RecursionError` near a thousand, and the scanner recurses
/// once per level, so after `check_text_shape` no scanner recursion goes deeper than this.
const MAX_NESTING: usize = 32;
/// The longest run of digits outside strings that `build_artifact` takes. Real artifacts hold
/// small numbers; Python refuses an integer of more than 4,300 digits (or fewer under
/// `sys.set_int_max_str_digits`) wherever it sits, also in a value Rust skips.
const MAX_DIGIT_RUN: usize = 20;

/// One linear pass over the decompressed text, before any parsing. It walks the bytes with an
/// "inside a string" flag (a backslash skips the byte after it) and refuses a text longer than
/// `i32::MAX` bytes, `[` and `{` outside strings nested deeper than `MAX_NESTING`, or a run of
/// ASCII digits outside strings longer than `MAX_DIGIT_RUN`. A refused text is parsed by
/// Python, which then gives exactly what main gives, a table or the same exception.
fn check_text_shape(text: &[u8]) -> Result<(), String> {
    if text.len() > i32::MAX as usize {
        return Err(format!("rw_synth text of {} bytes is over i32::MAX", text.len()));
    }
    let mut in_string = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut digits = 0usize;
    for &c in text {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == b'\\' {
                escaped = true;
            } else if c == b'"' {
                in_string = false;
            }
            continue;
        }
        digits = if c.is_ascii_digit() { digits + 1 } else { 0 };
        if digits > MAX_DIGIT_RUN {
            return Err(format!("rw_synth JSON holds a number of over {MAX_DIGIT_RUN} digits"));
        }
        match c {
            b'"' => in_string = true,
            b'[' | b'{' => {
                depth += 1;
                if depth > MAX_NESTING {
                    return Err(format!("rw_synth JSON nests deeper than {MAX_NESTING}"));
                }
            }
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    Ok(())
}

/// `count + 1`, refused on overflow instead of wrapping.
fn checked_inc(count: u32, name: &str) -> Result<u32, String> {
    count.checked_add(1).ok_or_else(|| format!("more than u32::MAX {name}"))
}

fn pad_to_align8(buf: &mut Vec<u8>) {
    while (buf.len() % 8) != 0 {
        buf.push(0);
    }
}

struct JsonScanner<'a> {
    b: &'a [u8],
    pos: usize,
}

enum VkKeyItem {
    Idx(u64),
    Name(String),
}

struct StreamParsed {
    meta_bytes: Vec<u8>,
    arena: ArenaBuilder,
    spec_recs: Vec<(u32, u32, u32, u32)>,
    possets_bytes: Vec<u8>,
    pos_count_total: u32,
    entries_bytes: Vec<u8>,
    ent_count_total: u32,
    form_items: Vec<(String, Vec<(u8, u8)>)>,
    barrier_items: Vec<String>,
    key_list: Option<Vec<(usize, usize, bool)>>,
    vk_status: FxHashMap<String, (String, u32, u32)>,
    vk_keys: FxHashMap<String, Vec<VkKeyItem>>,
}

impl<'a> JsonScanner<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.pos).copied()
    }

    #[inline]
    fn expect(&mut self, ch: u8) -> Result<(), String> {
        self.skip_ws();
        match self.b.get(self.pos).copied() {
            Some(c) if c == ch => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "json expected '{}' at {}, got {:?}",
                ch as char,
                self.pos,
                other.map(|c| c as char)
            )),
        }
    }

    fn parse_str_span(&mut self) -> Result<(usize, usize, bool), String> {
        self.expect(b'"')?;
        let start = self.pos;
        let mut escaped = false;
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c == b'\\' {
                escaped = true;
                self.pos += 2;
                continue;
            }
            if c == b'"' {
                let end = self.pos;
                self.pos += 1;
                return Ok((start, end, escaped));
            }
            self.pos += 1;
        }
        Err("unterminated json string".to_string())
    }

    fn decode_span(&self, start: usize, end: usize, escaped: bool) -> Result<Cow<'a, str>, String> {
        if !escaped {
            let s = std::str::from_utf8(&self.b[start..end])
                .map_err(|e| format!("invalid utf-8 in json string: {e}"))?;
            return Ok(Cow::Borrowed(s));
        }
        let s: String = serde_json::from_slice(&self.b[start - 1..=end])
            .map_err(|e| format!("json string unescape failed: {e}"))?;
        Ok(Cow::Owned(s))
    }

    fn parse_str(&mut self) -> Result<Cow<'a, str>, String> {
        let (s, e, esc) = self.parse_str_span()?;
        self.decode_span(s, e, esc)
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(format!("expected unsigned int at {}", self.pos));
        }
        let s = std::str::from_utf8(&self.b[start..self.pos])
            .map_err(|e| format!("utf8 int: {e}"))?;
        s.parse::<u64>().map_err(|e| format!("bad int {s}: {e}"))
    }

    fn skip_value(&mut self) -> Result<(usize, usize), String> {
        self.skip_ws();
        let start = self.pos;
        match self.b.get(self.pos).copied() {
            Some(b'"') => {
                let _ = self.parse_str_span()?;
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                } else {
                    loop {
                        let _ = self.parse_str_span()?;
                        self.expect(b':')?;
                        let _ = self.skip_value()?;
                        match self.peek() {
                            Some(b',') => self.pos += 1,
                            Some(b'}') => {
                                self.pos += 1;
                                break;
                            }
                            _ => return Err(format!("bad object at {}", self.pos)),
                        }
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                } else {
                    loop {
                        let _ = self.skip_value()?;
                        match self.peek() {
                            Some(b',') => self.pos += 1,
                            Some(b']') => {
                                self.pos += 1;
                                break;
                            }
                            _ => return Err(format!("bad array at {}", self.pos)),
                        }
                    }
                }
            }
            Some(_) => {
                while self.pos < self.b.len()
                    && !matches!(
                        self.b[self.pos],
                        b' ' | b'\t' | b'\n' | b'\r' | b',' | b']' | b'}'
                    )
                {
                    self.pos += 1;
                }
                if self.pos == start {
                    return Err(format!("unexpected EOF at {}", self.pos));
                }
            }
            None => return Err("unexpected EOF in json".to_string()),
        }
        Ok((start, self.pos))
    }

    fn parse_entry(&mut self) -> Result<EntryView, String> {
        match self.peek() {
            Some(b'[') => {
                self.pos += 1;
                let op = u8::try_from(self.parse_u64()?).map_err(|_| "op overflow".to_string())?;
                self.expect(b',')?;
                let sub = u8::try_from(self.parse_u64()?).map_err(|_| "sub overflow".to_string())?;
                self.expect(b',')?;
                let w_w = u16::try_from(self.parse_u64()?).map_err(|_| "w_w overflow".to_string())?;
                self.expect(b',')?;
                let w_r = u16::try_from(self.parse_u64()?).map_err(|_| "w_r overflow".to_string())?;
                self.expect(b',')?;
                let n = u32::try_from(self.parse_u64()?).map_err(|_| "n overflow".to_string())?;
                // Exactly five elements: Python reads a sixth as nothing and sets conf 1.0.
                self.expect(b']')?;
                Ok(EntryView { op, sub, w_w, w_r, n, conf: 1.0 })
            }
            Some(b'{') => {
                let (s, e) = self.skip_value()?;
                let val: Value = serde_json::from_slice(&self.b[s..e])
                    .map_err(|err| format!("bad entry object: {err}"))?;
                // conf is taken only when its text is exactly `1.0`, what Python's json.dump
                // writes for 1.0. serde_json without float_roundtrip may round a text such as
                // 0.99999999999999994 (Python's 0.9999999999999999) to 1.0, so the value alone
                // cannot decide; any other spelling (`1`, `1.00`, `1e0`) is refused too.
                let raw: HashMap<String, &RawValue> = serde_json::from_slice(&self.b[s..e])
                    .map_err(|err| format!("bad entry object: {err}"))?;
                if raw.get("conf").map(|r| r.get()) != Some("1.0") {
                    return Err("spec entry conf is not written 1.0".to_string());
                }
                parse_entry(&val)
            }
            _ => Err(format!("expected entry array/object at {}", self.pos)),
        }
    }

    fn parse_entry_list(&mut self) -> Result<Vec<EntryView>, String> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_entry()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("bad entry list at {}", self.pos)),
            }
        }
        Ok(out)
    }

    fn parse_specs_into(&mut self, out: &mut StreamParsed) -> Result<(), String> {
        self.expect(b'{')?;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        let mut ps_tmp: Vec<(String, Vec<EntryView>)> = Vec::new();
        loop {
            let key = self.parse_str()?;
            // Python's _mma_oracle_widths unpacks key.rsplit("|", 2) for every key.
            if key.bytes().filter(|&c| c == b'|').count() < 2 {
                return Err(format!("spec key {key:?} holds fewer than two '|'"));
            }
            let (k_off, k_len) = out.arena.push_unique(&key)?;
            self.expect(b':')?;
            let pos_start = out.pos_count_total;
            let mut pos_for_key = 0u32;
            match self.peek() {
                Some(b'{') => {
                    self.pos += 1;
                    ps_tmp.clear();
                    if self.peek() != Some(b'}') {
                        loop {
                            let ps = self.parse_str()?.into_owned();
                            self.expect(b':')?;
                            let entries = self.parse_entry_list()?;
                            ps_tmp.push((ps, entries));
                            match self.peek() {
                                Some(b',') => self.pos += 1,
                                Some(b'}') => {
                                    self.pos += 1;
                                    break;
                                }
                                _ => return Err(format!("bad posset map at {}", self.pos)),
                            }
                        }
                    } else {
                        self.pos += 1;
                    }
                    ps_tmp.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                    if let Some(w) = ps_tmp.windows(2).find(|w| w[0].0 == w[1].0) {
                        return Err(format!("spec key {key:?} repeats posset {:?}", w[0].0));
                    }
                    for (ps, entries) in ps_tmp.drain(..) {
                        let (ps_off, ps_len) = out.arena.intern(&ps)?;
                        let ent_start = out.ent_count_total;
                        for e in entries {
                            push_entry(&mut out.entries_bytes, e);
                            out.ent_count_total = checked_inc(out.ent_count_total, "entries")?;
                        }
                        let ent_count = out.ent_count_total - ent_start;
                        push_u32_4(&mut out.possets_bytes, ps_off, ps_len, ent_start, ent_count);
                        out.pos_count_total = checked_inc(out.pos_count_total, "possets")?;
                        pos_for_key += 1;
                    }
                }
                Some(b'[') => {
                    let entries = self.parse_entry_list()?;
                    let ps = ps_of_entries(&entries);
                    let (ps_off, ps_len) = out.arena.intern(&ps)?;
                    let ent_start = out.ent_count_total;
                    for e in entries {
                        push_entry(&mut out.entries_bytes, e);
                        out.ent_count_total = checked_inc(out.ent_count_total, "entries")?;
                    }
                    let ent_count = out.ent_count_total - ent_start;
                    push_u32_4(&mut out.possets_bytes, ps_off, ps_len, ent_start, ent_count);
                    out.pos_count_total = checked_inc(out.pos_count_total, "possets")?;
                    pos_for_key += 1;
                }
                _ => return Err(format!("bad spec value at {}", self.pos)),
            }
            out.spec_recs.push((k_off, k_len, pos_start, pos_for_key));
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("bad specs object at {}", self.pos)),
            }
        }
        Ok(())
    }
}

/// A scanner over one top-level value of `json_bytes`. `raw` borrows from `json_bytes` (the
/// top-level map is deserialized from it), so the scanner indexes the whole document, as
/// `key_list`'s spans need, and ends where the value ends.
fn scanner_at<'a>(json_bytes: &'a [u8], raw: &RawValue) -> Result<JsonScanner<'a>, String> {
    let s = raw.get().as_bytes();
    let start = (s.as_ptr() as usize).wrapping_sub(json_bytes.as_ptr() as usize);
    if start > json_bytes.len() || json_bytes.len() - start < s.len() {
        return Err("top-level value outside the document".to_string());
    }
    Ok(JsonScanner {
        b: &json_bytes[..start + s.len()],
        pos: start,
    })
}

/// The cache file name of an artifact's image: `<sha256 of the artifact, 64 hex>-<SRC_HASH as
/// 16 lowercase hex>.srw`, as `sassrw_native.cache_path` builds it, so two libraries keep two
/// images instead of replacing each other's.
pub fn cache_file_name(content_sha256: &[u8; 32]) -> String {
    format!("{}-{:016x}.srw", hex_encode_sha256(content_sha256), crate::SRC_HASH)
}

/// The bytes of every gzip member, read as Python's `gzip.decompress` reads them: while bytes
/// remain, one whole member (header, deflate, CRC32 and size checked), then the zero bytes after
/// it are skipped. Anything else after a member is an error, and so is a zero byte before the
/// first one, as in Python.
fn gunzip_members(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut rest = raw;
    while !rest.is_empty() {
        let mut dec = GzDecoder::new(rest);
        dec.read_to_end(&mut out)
            .map_err(|e| format!("gzip member refused: {e}"))?;
        rest = dec.into_inner();
        let zeros = rest.iter().take_while(|&&b| b == 0).count();
        rest = &rest[zeros..];
    }
    Ok(out)
}

/// Parses a whole artifact. `serde_json` reads the top level, which validates every byte of the
/// document (syntax, UTF-8, no trailing data) and keeps the last of duplicate top-level keys, as
/// `json.loads` does; each value Rust reads is then scanned by `JsonScanner`. Python reads
/// `specs` when present, else `keys`, else the whole root, which is refused here.
// Each value's scanner steps past its closing bracket like any other, and is then dropped.
#[allow(unused_assignments)]
fn parse_artifact(json_bytes: &[u8]) -> Result<StreamParsed, String> {
    let top: HashMap<String, &RawValue> = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("rw_synth JSON refused: {e}"))?;
    if !top.contains_key("specs") && !top.contains_key("keys") {
        return Err("rw_synth JSON has neither specs nor keys".to_string());
    }
    let mut out = StreamParsed {
        meta_bytes: b"{}".to_vec(),
        arena: ArenaBuilder::new(),
        spec_recs: Vec::new(),
        possets_bytes: Vec::new(),
        pos_count_total: 0,
        entries_bytes: Vec::new(),
        ent_count_total: 0,
        form_items: Vec::new(),
        barrier_items: Vec::new(),
        key_list: None,
        vk_status: FxHashMap::default(),
        vk_keys: FxHashMap::default(),
    };
    for (top_key, raw) in &top {
        let mut sc = scanner_at(json_bytes, raw)?;
        // Python reads an absent or null barrier_keys and source_forms as empty.
        let is_null = raw.get() == "null";
        match top_key.as_str() {
            "_meta" => {
                // Stored as its raw text, whatever its type: Python json.loads it.
                out.meta_bytes = raw.get().as_bytes().to_vec();
            }
            "specs" => {
                sc.parse_specs_into(&mut out)?;
            }
            "keys" if !top.contains_key("specs") => {
                sc.parse_specs_into(&mut out)?;
            }
            "barrier_keys" if !is_null => {
                // Only an array of strings: Python's set() of any other value differs.
                if sc.peek() != Some(b'[') {
                    return Err("barrier_keys is neither null nor an array".to_string());
                }
                sc.pos += 1;
                if sc.peek() != Some(b']') {
                    loop {
                        out.barrier_items.push(sc.parse_str()?.into_owned());
                        match sc.peek() {
                            Some(b',') => sc.pos += 1,
                            Some(b']') => {
                                sc.pos += 1;
                                break;
                            }
                            _ => return Err("bad barrier_keys array".to_string()),
                        }
                    }
                } else {
                    sc.pos += 1;
                }
            }
            "source_forms" if !is_null => {
                // Only an object of form key to pairs of exactly two integers 0..255.
                if sc.peek() != Some(b'{') {
                    return Err("source_forms is neither null nor an object".to_string());
                }
                sc.pos += 1;
                if sc.peek() != Some(b'}') {
                    loop {
                        let fk = sc.parse_str()?.into_owned();
                        sc.expect(b':')?;
                        sc.expect(b'[')?;
                        let mut pairs = Vec::new();
                        if sc.peek() != Some(b']') {
                            loop {
                                sc.expect(b'[')?;
                                let op = u8::try_from(sc.parse_u64()?)
                                    .map_err(|_| "form op overflow".to_string())?;
                                sc.expect(b',')?;
                                let sub = u8::try_from(sc.parse_u64()?)
                                    .map_err(|_| "form sub overflow".to_string())?;
                                sc.expect(b']')?;
                                pairs.push((op, sub));
                                match sc.peek() {
                                    Some(b',') => sc.pos += 1,
                                    Some(b']') => {
                                        sc.pos += 1;
                                        break;
                                    }
                                    _ => return Err("bad source_forms pairs".to_string()),
                                }
                            }
                        } else {
                            sc.pos += 1;
                        }
                        out.form_items.push((fk, pairs));
                        match sc.peek() {
                            Some(b',') => sc.pos += 1,
                            Some(b'}') => {
                                sc.pos += 1;
                                break;
                            }
                            _ => return Err("bad source_forms object".to_string()),
                        }
                    }
                } else {
                    sc.pos += 1;
                }
            }
            "key_list" => {
                if sc.peek() == Some(b'[') {
                    sc.pos += 1;
                    let mut kl = Vec::new();
                    if sc.peek() != Some(b']') {
                        loop {
                            kl.push(sc.parse_str_span()?);
                            match sc.peek() {
                                Some(b',') => sc.pos += 1,
                                Some(b']') => {
                                    sc.pos += 1;
                                    break;
                                }
                                _ => return Err("bad key_list".to_string()),
                            }
                        }
                    } else {
                        sc.pos += 1;
                    }
                    out.key_list = Some(kl);
                }
            }
            "vk_status" => {
                if sc.peek() == Some(b'{') {
                    sc.pos += 1;
                    if sc.peek() != Some(b'}') {
                        loop {
                            let vk = sc.parse_str()?.into_owned();
                            sc.expect(b':')?;
                            if sc.peek() == Some(b'[') {
                                sc.pos += 1;
                                let st = sc.parse_str()?.into_owned();
                                sc.expect(b',')?;
                                let probed = u32::try_from(sc.parse_u64()?).unwrap_or(u32::MAX);
                                sc.expect(b',')?;
                                let evicted = u32::try_from(sc.parse_u64()?).unwrap_or(u32::MAX);
                                sc.expect(b']')?;
                                out.vk_status.insert(vk, (st, probed, evicted));
                            } else {
                                let _ = sc.skip_value()?;
                            }
                            match sc.peek() {
                                Some(b',') => sc.pos += 1,
                                Some(b'}') => {
                                    sc.pos += 1;
                                    break;
                                }
                                _ => return Err("bad vk_status".to_string()),
                            }
                        }
                    } else {
                        sc.pos += 1;
                    }
                }
            }
            "vk_keys" => {
                if sc.peek() == Some(b'{') {
                    sc.pos += 1;
                    if sc.peek() != Some(b'}') {
                        loop {
                            let vk = sc.parse_str()?.into_owned();
                            sc.expect(b':')?;
                            sc.expect(b'[')?;
                            let mut items = Vec::new();
                            if sc.peek() != Some(b']') {
                                loop {
                                    if sc.peek() == Some(b'"') {
                                        items.push(VkKeyItem::Name(sc.parse_str()?.into_owned()));
                                    } else {
                                        items.push(VkKeyItem::Idx(sc.parse_u64()?));
                                    }
                                    match sc.peek() {
                                        Some(b',') => sc.pos += 1,
                                        Some(b']') => {
                                            sc.pos += 1;
                                            break;
                                        }
                                        _ => return Err("bad vk_keys list".to_string()),
                                    }
                                }
                            } else {
                                sc.pos += 1;
                            }
                            out.vk_keys.insert(vk, items);
                            match sc.peek() {
                                Some(b',') => sc.pos += 1,
                                Some(b'}') => {
                                    sc.pos += 1;
                                    break;
                                }
                                _ => return Err("bad vk_keys".to_string()),
                            }
                        }
                    } else {
                        sc.pos += 1;
                    }
                }
            }
            // Every other key, a null barrier_keys or source_forms, and `keys` beside `specs`,
            // are ignored, as by Python.
            _ => {}
        }
    }
    Ok(out)
}

fn lookup_sorted_spec(
    arena_bytes: &[u8],
    spec_recs: &[(u32, u32, u32, u32)],
    needle: &str,
) -> Option<u32> {
    let nb = needle.as_bytes();
    spec_recs
        .binary_search_by(|&(off, len, _, _)| {
            arena_bytes
                .get(off as usize..off as usize + len as usize)
                .unwrap_or(b"")
                .cmp(nb)
        })
        .ok()
        .map(|i| i as u32)
}

fn build_from_streamed(
    json_bytes: &[u8],
    mut parsed: StreamParsed,
    content_sha256: [u8; 32],
) -> Result<SrwStore, String> {
    let arena_ref = &parsed.arena.bytes;
    parsed.spec_recs.sort_unstable_by(|a, b| {
        let sa = arena_ref.get(a.0 as usize..a.0 as usize + a.1 as usize).unwrap_or(b"");
        let sb = arena_ref.get(b.0 as usize..b.0 as usize + b.1 as usize).unwrap_or(b"");
        sa.cmp(sb)
    });
    // A key twice (the same text, or two spellings JSON decodes alike) is refused: Python keeps
    // the last, and which one that is depends on the document's order.
    let key_of = |r: &(u32, u32, u32, u32)| {
        arena_ref
            .get(r.0 as usize..r.0 as usize + r.1 as usize)
            .unwrap_or(b"")
    };
    if let Some(w) = parsed.spec_recs.windows(2).find(|w| key_of(&w[0]) == key_of(&w[1])) {
        return Err(format!(
            "duplicate spec key {:?}",
            String::from_utf8_lossy(key_of(&w[0]))
        ));
    }

    let mut spec_keys_bytes = Vec::with_capacity(parsed.spec_recs.len() * SPEC_KEY_REC_SIZE);
    for &(off, len, ps, pc) in &parsed.spec_recs {
        push_u32_4(&mut spec_keys_bytes, off, len, ps, pc);
    }
    let spec_count = parsed.spec_recs.len();

    parsed.form_items.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    if let Some(w) = parsed.form_items.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(format!("duplicate source_forms key {:?}", w[0].0));
    }
    let form_count = parsed.form_items.len();
    let mut form_keys_bytes = Vec::with_capacity(form_count * FORM_KEY_REC_SIZE);
    let mut form_pairs_bytes = Vec::new();
    let mut pair_total: u32 = 0;
    for (fk, pairs) in &parsed.form_items {
        let (fk_off, fk_len) = parsed.arena.push_unique(fk)?;
        let pair_start = pair_total;
        for &(op, sub) in pairs {
            form_pairs_bytes.push(op);
            form_pairs_bytes.push(sub);
            pair_total = checked_inc(pair_total, "source-form pairs")?;
        }
        push_u32_4(
            &mut form_keys_bytes,
            fk_off,
            fk_len,
            pair_start,
            pair_total - pair_start,
        );
    }

    parsed.barrier_items.sort_unstable();
    parsed.barrier_items.dedup();
    let barrier_count = parsed.barrier_items.len();
    let mut bar_keys_bytes = Vec::with_capacity(barrier_count * BARRIER_KEY_REC_SIZE);
    for bk in &parsed.barrier_items {
        let (bk_off, bk_len) = parsed.arena.push_unique(bk)?;
        bar_keys_bytes.extend_from_slice(&bk_off.to_le_bytes());
        bar_keys_bytes.extend_from_slice(&bk_len.to_le_bytes());
    }

    let key_list_map: Option<Vec<u32>> = match &parsed.key_list {
        Some(kl) => {
            let sc = JsonScanner::new(json_bytes);
            let mut map = Vec::with_capacity(kl.len());
            for &(s, e, esc) in kl {
                let name = sc.decode_span(s, e, esc)?;
                map.push(lookup_sorted_spec(&parsed.arena.bytes, &parsed.spec_recs, &name).unwrap_or(u32::MAX));
            }
            Some(map)
        }
        None => None,
    };

    let mut all_vks: Vec<String> = Vec::new();
    for k in parsed.vk_status.keys() {
        all_vks.push(k.clone());
    }
    for k in parsed.vk_keys.keys() {
        all_vks.push(k.clone());
    }
    all_vks.sort_unstable();
    all_vks.dedup();

    let mut vk_recs_bytes = Vec::with_capacity(all_vks.len() * VK_REC_SIZE);
    let mut vk_key_idx_bytes = Vec::new();
    let mut vk_idx_total: u32 = 0;

    for vk in &all_vks {
        let (vk_off, vk_len) = parsed.arena.push_unique(vk)?;
        let mut flags = 0u32;
        let mut st_off = 0u32;
        let mut st_len = 0u32;
        let mut probed = 0u32;
        let mut evicted = 0u32;
        if let Some((st, pr, ev)) = parsed.vk_status.get(vk) {
            let span = parsed.arena.intern(st)?;
            st_off = span.0;
            st_len = span.1;
            probed = *pr;
            evicted = *ev;
            flags |= 1;
        }
        let key_idx_start = vk_idx_total;
        if let Some(items) = parsed.vk_keys.get(vk) {
            flags |= 2;
            for item in items {
                match item {
                    VkKeyItem::Idx(raw_idx) => {
                        let mapped = if let Some(ref map) = key_list_map {
                            map.get(*raw_idx as usize).copied().unwrap_or(u32::MAX)
                        } else {
                            u32::try_from(*raw_idx).unwrap_or(u32::MAX)
                        };
                        if mapped != u32::MAX {
                            vk_key_idx_bytes.extend_from_slice(&mapped.to_le_bytes());
                            vk_idx_total = checked_inc(vk_idx_total, "vk key indices")?;
                        }
                    }
                    VkKeyItem::Name(name) => {
                        if let Some(mapped) = lookup_sorted_spec(&parsed.arena.bytes, &parsed.spec_recs, name) {
                            vk_key_idx_bytes.extend_from_slice(&mapped.to_le_bytes());
                            vk_idx_total = checked_inc(vk_idx_total, "vk key indices")?;
                        }
                    }
                }
            }
        }
        let key_idx_count = vk_idx_total - key_idx_start;
        for w in [
            vk_off,
            vk_len,
            st_off,
            st_len,
            probed,
            evicted,
            key_idx_start,
            key_idx_count,
            flags,
        ] {
            vk_recs_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }

    assemble_srw_image(
        content_sha256,
        &parsed.meta_bytes,
        &parsed.arena.bytes,
        &spec_keys_bytes,
        spec_count,
        &parsed.possets_bytes,
        parsed.pos_count_total,
        &parsed.entries_bytes,
        parsed.ent_count_total,
        &form_keys_bytes,
        form_count,
        &form_pairs_bytes,
        pair_total,
        &bar_keys_bytes,
        barrier_count,
        &vk_recs_bytes,
        all_vks.len(),
        &vk_key_idx_bytes,
        vk_idx_total,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_srw_image(
    content_sha256: [u8; 32],
    meta_bytes: &[u8],
    arena_bytes: &[u8],
    spec_keys_bytes: &[u8],
    spec_count: usize,
    possets_bytes: &[u8],
    pos_count_total: u32,
    entries_bytes: &[u8],
    ent_count_total: u32,
    form_keys_bytes: &[u8],
    form_count: usize,
    form_pairs_bytes: &[u8],
    pair_total: u32,
    bar_keys_bytes: &[u8],
    barrier_count: usize,
    vk_recs_bytes: &[u8],
    vk_count: usize,
    vk_key_idx_bytes: &[u8],
    vk_idx_total: u32,
) -> Result<SrwStore, String> {
    let (specs_bkt_cap, specs_bkt_bytes) = build_hash_buckets(spec_count, |i| {
        let off = read_u32(spec_keys_bytes, i * SPEC_KEY_REC_SIZE).unwrap_or(0) as usize;
        let len = read_u32(spec_keys_bytes, i * SPEC_KEY_REC_SIZE + 4).unwrap_or(0) as usize;
        arena_bytes.get(off..off + len).unwrap_or(b"")
    })?;
    let (forms_bkt_cap, forms_bkt_bytes) = build_hash_buckets(form_count, |i| {
        let off = read_u32(form_keys_bytes, i * FORM_KEY_REC_SIZE).unwrap_or(0) as usize;
        let len = read_u32(form_keys_bytes, i * FORM_KEY_REC_SIZE + 4).unwrap_or(0) as usize;
        arena_bytes.get(off..off + len).unwrap_or(b"")
    })?;
    let (bar_bkt_cap, bar_bkt_bytes) = build_hash_buckets(barrier_count, |i| {
        let off = read_u32(bar_keys_bytes, i * BARRIER_KEY_REC_SIZE).unwrap_or(0) as usize;
        let len = read_u32(bar_keys_bytes, i * BARRIER_KEY_REC_SIZE + 4).unwrap_or(0) as usize;
        arena_bytes.get(off..off + len).unwrap_or(b"")
    })?;
    let (vk_bkt_cap, vk_bkt_bytes) = build_hash_buckets(vk_count, |i| {
        let off = read_u32(vk_recs_bytes, i * VK_REC_SIZE).unwrap_or(0) as usize;
        let len = read_u32(vk_recs_bytes, i * VK_REC_SIZE + 4).unwrap_or(0) as usize;
        arena_bytes.get(off..off + len).unwrap_or(b"")
    })?;

    let total_est = HEADER_SIZE
        + meta_bytes.len()
        + arena_bytes.len()
        + specs_bkt_bytes.len()
        + spec_keys_bytes.len()
        + possets_bytes.len()
        + entries_bytes.len()
        + forms_bkt_bytes.len()
        + form_keys_bytes.len()
        + form_pairs_bytes.len()
        + bar_bkt_bytes.len()
        + bar_keys_bytes.len()
        + vk_bkt_bytes.len()
        + vk_recs_bytes.len()
        + vk_key_idx_bytes.len()
        + 128;

    let mut out = Vec::with_capacity(total_est);
    out.resize(HEADER_SIZE, 0);

    let meta_off = out.len();
    out.extend_from_slice(meta_bytes);
    pad_to_align8(&mut out);

    let arena_off = out.len();
    out.extend_from_slice(arena_bytes);
    pad_to_align8(&mut out);

    let specs_bkt_off = out.len();
    out.extend_from_slice(&specs_bkt_bytes);
    pad_to_align8(&mut out);

    let spec_keys_off = out.len();
    out.extend_from_slice(spec_keys_bytes);
    pad_to_align8(&mut out);

    let possets_off = out.len();
    out.extend_from_slice(possets_bytes);
    pad_to_align8(&mut out);

    let entries_off = out.len();
    out.extend_from_slice(entries_bytes);
    pad_to_align8(&mut out);

    let forms_bkt_off = out.len();
    out.extend_from_slice(&forms_bkt_bytes);
    pad_to_align8(&mut out);

    let form_keys_off = out.len();
    out.extend_from_slice(form_keys_bytes);
    pad_to_align8(&mut out);

    let form_pairs_off = out.len();
    out.extend_from_slice(form_pairs_bytes);
    pad_to_align8(&mut out);

    let bar_bkt_off = out.len();
    out.extend_from_slice(&bar_bkt_bytes);
    pad_to_align8(&mut out);

    let bar_keys_off = out.len();
    out.extend_from_slice(bar_keys_bytes);
    pad_to_align8(&mut out);

    let vk_bkt_off = out.len();
    out.extend_from_slice(&vk_bkt_bytes);
    pad_to_align8(&mut out);

    let vk_recs_off = out.len();
    out.extend_from_slice(vk_recs_bytes);
    pad_to_align8(&mut out);

    let vk_key_idx_off = out.len();
    out.extend_from_slice(vk_key_idx_bytes);
    pad_to_align8(&mut out);

    out[0..8].copy_from_slice(MAGIC);
    write_u32_at(&mut out, 8, VERSION);
    write_u32_at(&mut out, 12, 0);
    out[16..48].copy_from_slice(&content_sha256);

    write_u64_at(&mut out, 48, meta_off as u64);
    write_u64_at(&mut out, 56, meta_bytes.len() as u64);
    write_u64_at(&mut out, 64, arena_off as u64);
    write_u64_at(&mut out, 72, arena_bytes.len() as u64);
    write_u64_at(&mut out, 80, specs_bkt_off as u64);
    write_u32_at(&mut out, 88, specs_bkt_cap as u32);
    write_u64_at(&mut out, 96, spec_keys_off as u64);
    write_u32_at(&mut out, 104, spec_count as u32);
    write_u64_at(&mut out, 112, possets_off as u64);
    write_u32_at(&mut out, 120, pos_count_total);
    write_u64_at(&mut out, 128, entries_off as u64);
    write_u32_at(&mut out, 136, ent_count_total);
    write_u64_at(&mut out, 144, forms_bkt_off as u64);
    write_u32_at(&mut out, 152, forms_bkt_cap as u32);
    write_u64_at(&mut out, 160, form_keys_off as u64);
    write_u32_at(&mut out, 168, form_count as u32);
    write_u64_at(&mut out, 176, form_pairs_off as u64);
    write_u32_at(&mut out, 184, pair_total);
    write_u64_at(&mut out, 192, bar_bkt_off as u64);
    write_u32_at(&mut out, 200, bar_bkt_cap as u32);
    write_u64_at(&mut out, 208, bar_keys_off as u64);
    write_u32_at(&mut out, 216, barrier_count as u32);
    write_u64_at(&mut out, 224, vk_bkt_off as u64);
    write_u32_at(&mut out, 232, vk_bkt_cap as u32);
    write_u64_at(&mut out, 240, vk_recs_off as u64);
    write_u32_at(&mut out, 248, vk_count as u32);
    write_u64_at(&mut out, 256, vk_key_idx_off as u64);
    write_u32_at(&mut out, 264, vk_idx_total);
    write_u32_at(&mut out, 268, 0);
    write_u64_at(&mut out, BUILDER_OFF, crate::SRC_HASH);
    // The digest last, over the finished image (it reads its own eight bytes as zero).
    let digest = image_digest(&out);
    write_u64_at(&mut out, DIGEST_OFF, digest);

    SrwStore::from_owned_bytes(out)
}

impl SrwStore {
    pub fn from_cached_file(
        cache_path: &Path,
        expected_sha256: Option<&[u8; 32]>,
    ) -> Result<Self, String> {
        let file = File::open(cache_path).map_err(|e| format!("open {}: {e}", cache_path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("mmap {}: {e}", cache_path.display()))?;
        // Every check, the digest included, runs on the mapped bytes without a copy.
        let hdr = Header::parse(mmap.as_ref(), expected_sha256)?;
        Ok(Self {
            backing: Backing::Mmap(mmap),
            hdr,
            mma_oracle: OnceLock::new(),
        })
    }

    pub fn from_owned_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let hdr = Header::parse(&bytes, None)?;
        Ok(Self {
            backing: Backing::Owned(bytes),
            hdr,
            mma_oracle: OnceLock::new(),
        })
    }

    /// Neon's builder by content: gzip when the bytes start with the gzip magic. sass_rw
    /// decides gzip by the path instead (`build_artifact`).
    pub fn build_from_source_bytes(raw_bytes: &[u8]) -> Result<(Self, Vec<u8>), String> {
        let store = Self::build_artifact(raw_bytes, raw_bytes.starts_with(&[0x1f, 0x8b]))?;
        Ok((store, Vec::new()))
    }

    /// The one build: an in-memory image of the artifact `raw_bytes`, read as gzip when `gz`
    /// (sass_rw passes `path.endswith(".gz")`, as main's load decides) and as JSON otherwise.
    /// `Err` means Rust does not take this artifact, and Python parses it (module doc).
    pub fn build_artifact(raw_bytes: &[u8], gz: bool) -> Result<Self, String> {
        // The header's content sha is of the bytes as read from disk, as Python's key is.
        let content_sha256 = sha256_bytes(raw_bytes);
        let decompressed;
        let json_bytes: &[u8] = if gz {
            decompressed = gunzip_members(raw_bytes)?;
            &decompressed
        } else {
            raw_bytes
        };
        check_text_shape(json_bytes)?;
        let parsed = parse_artifact(json_bytes)?;
        build_from_streamed(json_bytes, parsed, content_sha256)
    }

    /// Writes the image to a new read-only temporary file (0o444 less the umask) beside
    /// `cache_path` and renames it into place. Only a whole new file is ever renamed in, and no
    /// image is opened for writing, so a reader's mapping of an older image stays valid (module
    /// doc, for the stated limit).
    pub fn persist_atomic(&self, cache_path: &Path) -> Result<(), String> {
        let Some(parent) = cache_path.parent() else {
            return Err("cache_path has no parent".to_string());
        };
        fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        let pid = std::process::id();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".tmp.{pid}.{seq}.srw");
        let tmp_path = parent.join(tmp_name);
        let write_res = (|| -> Result<(), String> {
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o444);
            }
            let mut f = opts
                .open(&tmp_path)
                .map_err(|e| format!("create tmp {}: {e}", tmp_path.display()))?;
            f.write_all(self.backing.as_bytes())
                .map_err(|e| format!("write tmp {}: {e}", tmp_path.display()))?;
            f.flush()
                .map_err(|e| format!("flush tmp {}: {e}", tmp_path.display()))?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        if let Err(e) = fs::rename(&tmp_path, cache_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("rename {}: {e}", cache_path.display()));
        }
        Ok(())
    }

    /// Neon's whole load in Rust, on the same build, naming, open checks and persist as sass_rw
    /// uses through the exports: gzip by the path's `.gz` suffix, the cache file
    /// `cache_file_name`, the open checks of `from_cached_file`, and `persist_atomic`.
    pub fn load_synth(path: &Path, cache_dir: Option<&Path>) -> Result<(Self, bool), String> {
        let raw_bytes =
            fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let sha = sha256_bytes(&raw_bytes);
        let gz = path.as_os_str().to_string_lossy().ends_with(".gz");
        if let Some(dir) = cache_dir {
            let cache_path = dir.join(cache_file_name(&sha));
            if let Ok(store) = Self::from_cached_file(&cache_path, Some(&sha)) {
                return Ok((store, true));
            }
            let store = Self::build_artifact(&raw_bytes, gz)?;
            if store.persist_atomic(&cache_path).is_ok() {
                if let Ok(mapped) = Self::from_cached_file(&cache_path, Some(&sha)) {
                    return Ok((mapped, false));
                }
            }
            return Ok((store, false));
        }
        let store = Self::build_artifact(&raw_bytes, gz)?;
        Ok((store, false))
    }

    pub fn default_cache_dir() -> Option<PathBuf> {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
            let s = xdg.to_string_lossy();
            if !s.trim().is_empty() {
                return Some(PathBuf::from(s.as_ref()).join("kernelgod").join("sassrw"));
            }
        }
        std::env::var_os("HOME").map(|h| {
            PathBuf::from(h)
                .join(".cache")
                .join("kernelgod")
                .join("sassrw")
        })
    }

    #[inline]
    pub fn content_sha256_hex(&self) -> String {
        hex_encode_sha256(&self.hdr.content_sha256)
    }

    /// The header's builder (`SRC_HASH` of the library that wrote the image) and digest
    /// (`image_digest`), which name this exact image, for the fast-load audit entry.
    #[inline]
    pub fn image_id(&self) -> (u64, u64) {
        (self.hdr.builder, self.hdr.digest)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }

    #[inline]
    pub fn meta_json(&self) -> &str {
        let b = self.backing.as_bytes();
        let slice = &b[self.hdr.meta_off..self.hdr.meta_off + self.hdr.meta_len];
        std::str::from_utf8(slice).unwrap_or("{}")
    }

    #[inline]
    fn arena(&self) -> &[u8] {
        let b = self.backing.as_bytes();
        &b[self.hdr.arena_off..self.hdr.arena_off + self.hdr.arena_len]
    }

    #[inline]
    fn arena_str(&self, off: u32, len: u32) -> Option<&str> {
        let s = off as usize;
        let e = s.checked_add(len as usize)?;
        let bytes = self.arena().get(s..e)?;
        std::str::from_utf8(bytes).ok()
    }

    #[inline]
    pub fn specs_count(&self) -> usize {
        self.hdr.spec_keys_len
    }

    #[inline]
    pub fn forms_count(&self) -> usize {
        self.hdr.form_keys_len
    }

    #[inline]
    pub fn barriers_count(&self) -> usize {
        self.hdr.bar_keys_len
    }

    #[inline]
    pub fn vks_count(&self) -> usize {
        self.hdr.vk_recs_len
    }

    pub fn spec_key_at(&self, idx: usize) -> Option<&str> {
        if idx >= self.hdr.spec_keys_len {
            return None;
        }
        let b = self.backing.as_bytes();
        let rec_off = self.hdr.spec_keys_off + idx * SPEC_KEY_REC_SIZE;
        let off = read_u32(b, rec_off)?;
        let len = read_u32(b, rec_off + 4)?;
        self.arena_str(off, len)
    }

    pub fn form_key_at(&self, idx: usize) -> Option<&str> {
        if idx >= self.hdr.form_keys_len {
            return None;
        }
        let b = self.backing.as_bytes();
        let rec_off = self.hdr.form_keys_off + idx * FORM_KEY_REC_SIZE;
        let off = read_u32(b, rec_off)?;
        let len = read_u32(b, rec_off + 4)?;
        self.arena_str(off, len)
    }

    pub fn barrier_key_at(&self, idx: usize) -> Option<&str> {
        if idx >= self.hdr.bar_keys_len {
            return None;
        }
        let b = self.backing.as_bytes();
        let rec_off = self.hdr.bar_keys_off + idx * BARRIER_KEY_REC_SIZE;
        let off = read_u32(b, rec_off)?;
        let len = read_u32(b, rec_off + 4)?;
        self.arena_str(off, len)
    }

    pub fn vk_at(&self, idx: usize) -> Option<&str> {
        if idx >= self.hdr.vk_recs_len {
            return None;
        }
        let b = self.backing.as_bytes();
        let rec_off = self.hdr.vk_recs_off + idx * VK_REC_SIZE;
        let off = read_u32(b, rec_off)?;
        let len = read_u32(b, rec_off + 4)?;
        self.arena_str(off, len)
    }

    fn probe_bucket<'a, F>(&'a self, bkt_off: usize, bkt_cap: usize, key: &[u8], key_at: F) -> Option<usize>
    where
        F: Fn(usize) -> Option<&'a str>,
    {
        if bkt_cap == 0 {
            return None;
        }
        let b = self.backing.as_bytes();
        let h = fnv1a_64(key);
        let h32 = (h >> 32) as u32;
        let mask = bkt_cap - 1;
        let mut slot = (h as usize) & mask;
        for _ in 0..bkt_cap {
            let off = bkt_off + slot * BUCKET_SIZE;
            let idx_p1 = read_u32(b, off + 4)?;
            if idx_p1 == 0 {
                return None;
            }
            let bh = read_u32(b, off)?;
            if bh == h32 {
                let idx = (idx_p1 - 1) as usize;
                if let Some(cand) = key_at(idx) {
                    if cand.as_bytes() == key {
                        return Some(idx);
                    }
                }
            }
            slot = (slot + 1) & mask;
        }
        None
    }

    #[inline]
    pub fn contains_barrier(&self, key: &str) -> bool {
        self.probe_bucket(
            self.hdr.bar_bkt_off,
            self.hdr.bar_bkt_cap,
            key.as_bytes(),
            |i| self.barrier_key_at(i),
        )
        .is_some()
    }

    #[inline]
    pub fn contains_spec_key(&self, key: &str) -> bool {
        self.probe_bucket(
            self.hdr.specs_bkt_off,
            self.hdr.specs_bkt_cap,
            key.as_bytes(),
            |i| self.spec_key_at(i),
        )
        .is_some()
    }

    fn entry_at(&self, idx: usize) -> Option<EntryView> {
        if idx >= self.hdr.entries_len {
            return None;
        }
        let b = self.backing.as_bytes();
        let off = self.hdr.entries_off + idx * ENTRY_REC_SIZE;
        let op = *b.get(off)?;
        let sub = *b.get(off + 1)?;
        let w_w = read_u16(b, off + 2)?;
        let w_r = read_u16(b, off + 4)?;
        let n = read_u32(b, off + 8)?;
        let conf = read_f32(b, off + 12)?;
        Some(EntryView {
            op,
            sub,
            w_w,
            w_r,
            n,
            conf,
        })
    }

    pub fn lookup_spec(&self, key: &str) -> Option<Vec<(&str, Vec<EntryView>)>> {
        let idx = self.probe_bucket(
            self.hdr.specs_bkt_off,
            self.hdr.specs_bkt_cap,
            key.as_bytes(),
            |i| self.spec_key_at(i),
        )?;
        let b = self.backing.as_bytes();
        let krec_off = self.hdr.spec_keys_off + idx * SPEC_KEY_REC_SIZE;
        let pos_start = read_u32(b, krec_off + 8)? as usize;
        let pos_count = read_u32(b, krec_off + 12)? as usize;
        // A count read from the image is checked against its section before anything is
        // allocated: an image with one count changed and the digest recomputed opens, and an
        // unchecked count would ask for gigabytes here.
        if pos_start.checked_add(pos_count)? > self.hdr.possets_len {
            return None;
        }
        let mut out = Vec::with_capacity(pos_count);
        for p in pos_start..pos_start.checked_add(pos_count)? {
            if p >= self.hdr.possets_len {
                return None;
            }
            let prec_off = self.hdr.possets_off + p * POSSET_REC_SIZE;
            let ps_off = read_u32(b, prec_off)?;
            let ps_len = read_u32(b, prec_off + 4)?;
            let ent_start = read_u32(b, prec_off + 8)? as usize;
            let ent_count = read_u32(b, prec_off + 12)? as usize;
            let ps_str = self.arena_str(ps_off, ps_len)?;
            if ent_start.checked_add(ent_count)? > self.hdr.entries_len {
                return None;
            }
            let mut entries = Vec::with_capacity(ent_count);
            for e in ent_start..ent_start.checked_add(ent_count)? {
                entries.push(self.entry_at(e)?);
            }
            out.push((ps_str, entries));
        }
        Some(out)
    }

    pub fn lookup_spec_posset(&self, key: &str, posset: &str) -> Option<Vec<EntryView>> {
        let idx = self.probe_bucket(
            self.hdr.specs_bkt_off,
            self.hdr.specs_bkt_cap,
            key.as_bytes(),
            |i| self.spec_key_at(i),
        )?;
        let b = self.backing.as_bytes();
        let krec_off = self.hdr.spec_keys_off + idx * SPEC_KEY_REC_SIZE;
        let pos_start = read_u32(b, krec_off + 8)? as usize;
        let pos_count = read_u32(b, krec_off + 12)? as usize;
        // The count is checked against its section before the loop, as lookup_spec checks it:
        // a check inside the loop alone returned the first matching posset of a key whose
        // count runs past the section. The two lookups still differ for a posset that was not
        // asked for and whose own ranges are bad: lookup_spec refuses the whole key, and this
        // lookup passes that posset by.
        if pos_start.checked_add(pos_count)? > self.hdr.possets_len {
            return None;
        }
        for p in pos_start..pos_start.checked_add(pos_count)? {
            if p >= self.hdr.possets_len {
                return None;
            }
            let prec_off = self.hdr.possets_off + p * POSSET_REC_SIZE;
            let ps_off = read_u32(b, prec_off)?;
            let ps_len = read_u32(b, prec_off + 4)?;
            if self.arena_str(ps_off, ps_len) == Some(posset) {
                let ent_start = read_u32(b, prec_off + 8)? as usize;
                let ent_count = read_u32(b, prec_off + 12)? as usize;
                if ent_start.checked_add(ent_count)? > self.hdr.entries_len {
                    return None;
                }
                let mut entries = Vec::with_capacity(ent_count);
                for e in ent_start..ent_start.checked_add(ent_count)? {
                    entries.push(self.entry_at(e)?);
                }
                return Some(entries);
            }
        }
        None
    }

    pub fn lookup_source_form(&self, form_key: &str) -> Option<Vec<FormPair>> {
        let idx = self.probe_bucket(
            self.hdr.forms_bkt_off,
            self.hdr.forms_bkt_cap,
            form_key.as_bytes(),
            |i| self.form_key_at(i),
        )?;
        let b = self.backing.as_bytes();
        let frec_off = self.hdr.form_keys_off + idx * FORM_KEY_REC_SIZE;
        let pair_start = read_u32(b, frec_off + 8)? as usize;
        let pair_count = read_u32(b, frec_off + 12)? as usize;
        if pair_start.checked_add(pair_count)? > self.hdr.form_pairs_len {
            return None;
        }
        let mut out = Vec::with_capacity(pair_count);
        for p in pair_start..pair_start.checked_add(pair_count)? {
            if p >= self.hdr.form_pairs_len {
                return None;
            }
            let poff = self.hdr.form_pairs_off + p * FORM_PAIR_REC_SIZE;
            out.push(FormPair {
                op: *b.get(poff)?,
                sub: *b.get(poff + 1)?,
            });
        }
        Some(out)
    }

    pub fn has_vk(&self, vk: &str) -> bool {
        let Some(idx) = self.probe_bucket(
            self.hdr.vk_bkt_off,
            self.hdr.vk_bkt_cap,
            vk.as_bytes(),
            |i| self.vk_at(i),
        ) else {
            return false;
        };
        let b = self.backing.as_bytes();
        let rec_off = self.hdr.vk_recs_off + idx * VK_REC_SIZE;
        let flags = read_u32(b, rec_off + 32).unwrap_or(0);
        (flags & 2) != 0
    }

    pub fn vk_status(&self, vk: &str) -> Option<(&str, u32, u32)> {
        let idx = self.probe_bucket(
            self.hdr.vk_bkt_off,
            self.hdr.vk_bkt_cap,
            vk.as_bytes(),
            |i| self.vk_at(i),
        )?;
        let b = self.backing.as_bytes();
        let rec_off = self.hdr.vk_recs_off + idx * VK_REC_SIZE;
        let flags = read_u32(b, rec_off + 32)?;
        if (flags & 1) == 0 {
            return None;
        }
        let st_off = read_u32(b, rec_off + 8)?;
        let st_len = read_u32(b, rec_off + 12)?;
        let probed = read_u32(b, rec_off + 16)?;
        let evicted = read_u32(b, rec_off + 20)?;
        Some((self.arena_str(st_off, st_len)?, probed, evicted))
    }

    pub fn vk_keys(&self, vk: &str) -> Option<Vec<u32>> {
        let idx = self.probe_bucket(
            self.hdr.vk_bkt_off,
            self.hdr.vk_bkt_cap,
            vk.as_bytes(),
            |i| self.vk_at(i),
        )?;
        let b = self.backing.as_bytes();
        let rec_off = self.hdr.vk_recs_off + idx * VK_REC_SIZE;
        let flags = read_u32(b, rec_off + 32)?;
        if (flags & 2) == 0 {
            return None;
        }
        let start = read_u32(b, rec_off + 24)? as usize;
        let count = read_u32(b, rec_off + 28)? as usize;
        if start.checked_add(count)? > self.hdr.vk_key_idx_len {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for i in start..start.checked_add(count)? {
            if i >= self.hdr.vk_key_idx_len {
                return None;
            }
            out.push(read_u32(b, self.hdr.vk_key_idx_off + i * 4)?);
        }
        Some(out)
    }

    pub fn mma_oracle_widths(
        &self,
        is_reg_mma: bool,
        opc: &str,
        shape_no_v: &str,
    ) -> Option<&[(u8, u16, u16)]> {
        let key_shape = if is_reg_mma { "" } else { shape_no_v };
        self.mma_table()
            .get(&(is_reg_mma, opc.to_owned(), key_shape.to_owned()))
            .map(|v| v.as_slice())
    }

    /// The whole MMA width table `_mma_oracle_widths` builds, built once per store.
    pub fn mma_table(&self) -> &MmaWidthsMap {
        self.mma_oracle.get_or_init(|| self.build_mma_oracle())
    }

    /// `sass_rw_rules._mma_oracle_widths`: for each MMA key, the max (w_w, w_r) of the entries
    /// with sub 0 at each R or U position of the key's shape, by that position's ordinal.
    fn build_mma_oracle(&self) -> MmaWidthsMap {
        let mut raw_acc: FxHashMap<(bool, String, String), FxHashMap<u8, (u16, u16)>> =
            FxHashMap::default();
        let b = self.backing.as_bytes();
        for idx in 0..self.hdr.spec_keys_len {
            let Some(key) = self.spec_key_at(idx) else {
                continue;
            };
            let mut it = key.rsplitn(3, '|');
            let Some(_ntoks) = it.next() else { continue };
            let Some(shape_k) = it.next() else { continue };
            let Some(opc_k) = it.next() else { continue };
            let root = opc_k.split('.').next().unwrap_or("");
            let is_reg = matches!(
                root,
                "HMMA" | "IMMA" | "DMMA" | "QMMA" | "OMMA" | "BMMA"
            );
            let is_shape = matches!(
                root,
                "HGMMA" | "QGMMA" | "IGMMA" | "BGMMA" | "UTCHMMA" | "UTCIMMA" | "UTCQMMA" | "UTCOMMA"
            );
            if !is_reg && !is_shape {
                continue;
            }
            // Python enumerates the shape's characters. An entry's op is a u8, so only the first
            // 256 positions can be named, and an ordinal there is at most 255.
            let mut ordinal_of_op: Vec<Option<u8>> = Vec::with_capacity(shape_k.len().min(256));
            let mut k = 0u8;
            for ch in shape_k.chars().take(256) {
                if ch == 'R' || ch == 'U' {
                    ordinal_of_op.push(Some(k));
                    k = k.saturating_add(1);
                } else {
                    ordinal_of_op.push(None);
                }
            }
            let shape_no_v = if is_reg {
                String::new()
            } else {
                shape_k.replace('V', "")
            };
            let entry = raw_acc
                .entry((is_reg, opc_k.to_string(), shape_no_v))
                .or_default();

            let krec_off = self.hdr.spec_keys_off + idx * SPEC_KEY_REC_SIZE;
            let Some(pos_start) = read_u32(b, krec_off + 8).map(|v| v as usize) else {
                continue;
            };
            let Some(pos_count) = read_u32(b, krec_off + 12).map(|v| v as usize) else {
                continue;
            };
            // Bounded by the section counts, so no number from the file drives a longer loop.
            let pos_end = pos_start.saturating_add(pos_count).min(self.hdr.possets_len);
            for p in pos_start..pos_end {
                let prec_off = self.hdr.possets_off + p * POSSET_REC_SIZE;
                let Some(ent_start) = read_u32(b, prec_off + 8).map(|v| v as usize) else {
                    continue;
                };
                let Some(ent_count) = read_u32(b, prec_off + 12).map(|v| v as usize) else {
                    continue;
                };
                let ent_end = ent_start.saturating_add(ent_count).min(self.hdr.entries_len);
                for e_idx in ent_start..ent_end {
                    let Some(e) = self.entry_at(e_idx) else {
                        continue;
                    };
                    if e.sub != 0 {
                        continue;
                    }
                    if let Some(&Some(ord)) = ordinal_of_op.get(e.op as usize) {
                        let cur = entry.entry(ord).or_insert((0, 0));
                        cur.0 = cur.0.max(e.w_w);
                        cur.1 = cur.1.max(e.w_r);
                    }
                }
            }
        }
        let mut out: MmaWidthsMap = FxHashMap::default();
        for (k, v) in raw_acc {
            let mut vec: Vec<(u8, u16, u16)> = v.into_iter().map(|(o, (w, r))| (o, w, r)).collect();
            vec.sort_unstable_by_key(|x| x.0);
            out.insert(k, vec);
        }
        out
    }
}

fn push_u32_4(buf: &mut Vec<u8>, a: u32, b: u32, c: u32, d: u32) {
    buf.extend_from_slice(&a.to_le_bytes());
    buf.extend_from_slice(&b.to_le_bytes());
    buf.extend_from_slice(&c.to_le_bytes());
    buf.extend_from_slice(&d.to_le_bytes());
}

fn push_entry(buf: &mut Vec<u8>, e: EntryView) {
    buf.push(e.op);
    buf.push(e.sub);
    buf.extend_from_slice(&e.w_w.to_le_bytes());
    buf.extend_from_slice(&e.w_r.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&e.n.to_le_bytes());
    buf.extend_from_slice(&e.conf.to_bits().to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            hex_encode_sha256(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode_sha256(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn roundtrip_build_and_mmap() {
        let json = br#"{
            "_meta": {"arch": "sm_103a", "format": "rw_synth@3"},
            "specs": {
                "MOV|RR|2": {"0.0,1.0": [[0, 0, 1, 0, 5], [1, 0, 0, 256, 3]]},
                "FLAT|RR|2": [[0, 0, 1, 0, 2], [1, 0, 0, 1, 2]]
            },
            "barrier_keys": ["CALL.ABS.NOINC|I|0"],
            "source_forms": {"BAR|IP|1|1.0": [[1, 0]]},
            "key_list": ["FLAT|RR|2", "MOV|RR|2"],
            "vk_status": {"100.MOV": ["probed", 12, 1]},
            "vk_keys": {"100.MOV": [1]}
        }"#;
        let (store, bytes) = SrwStore::build_from_source_bytes(json).expect("build");
        let _ = bytes;
        assert_eq!(store.specs_count(), 2);
        assert_eq!(store.forms_count(), 1);
        assert_eq!(store.barriers_count(), 1);
        assert_eq!(store.vks_count(), 1);
        assert!(store.contains_barrier("CALL.ABS.NOINC|I|0"));
        assert!(!store.contains_barrier("NOP||0"));
        let e = store.lookup_spec_posset("MOV|RR|2", "0.0,1.0").expect("hit");
        assert_eq!(e.len(), 2);
        assert_eq!(e[1].w_r, 256);
        let f = store.lookup_source_form("BAR|IP|1|1.0").expect("form");
        assert_eq!(f, vec![FormPair { op: 1, sub: 0 }]);
        assert!(store.has_vk("100.MOV"));
        assert_eq!(store.vk_status("100.MOV"), Some(("probed", 12, 1)));
        assert_eq!(store.vk_keys("100.MOV"), Some(vec![1]));
        let flat = store.lookup_spec_posset("FLAT|RR|2", "0.0,1.0").expect("flat");
        assert_eq!(flat.len(), 2);
        assert_eq!(store.image_id().0, crate::SRC_HASH);
        assert_eq!(store.meta_json(), r#"{"arch": "sm_103a", "format": "rw_synth@3"}"#);

        // The image reopens from its bytes, and from a persisted file mapped, with the same id.
        let again = SrwStore::from_owned_bytes(store.as_bytes().to_vec()).expect("reopen");
        assert_eq!(again.image_id(), store.image_id());
        let dir = std::env::temp_dir().join(format!("sassrw-test-{}", std::process::id()));
        let path = dir.join(cache_file_name(&sha256_bytes(json)));
        store.persist_atomic(&path).expect("persist");
        let mapped = SrwStore::from_cached_file(&path, Some(&sha256_bytes(json))).expect("map");
        assert_eq!(mapped.image_id(), store.image_id());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).expect("stat").permissions().mode();
            assert_eq!(mode & 0o222, 0, "an image is never writable");
        }
        drop(mapped);
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    const SMALL: &[u8] = br#"{"_meta": {"arch": "sm_90a"},
        "specs": {"ZZTEST|RR|2": [[0, 0, 1, 0, 5], [1, 0, 0, 2, 5]]}}"#;

    fn image() -> Vec<u8> {
        SrwStore::build_artifact(SMALL, false).expect("build").as_bytes().to_vec()
    }

    fn refused(json: &[u8]) -> String {
        match SrwStore::build_artifact(json, false) {
            Ok(_) => panic!("built {}", String::from_utf8_lossy(json)),
            Err(e) => e,
        }
    }

    fn gzip(data: &[u8]) -> Vec<u8> {
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(data).expect("gzip");
        enc.finish().expect("gzip")
    }

    #[test]
    fn open_refuses_a_flipped_payload_byte() {
        let mut b = image();
        let last = b.len() - 1;
        b[last] ^= 1;
        // `.err().expect(..)`, not `unwrap_err()`, which would need `SrwStore: Debug`.
        let err = SrwStore::from_owned_bytes(b).err().expect("a flipped last byte opened");
        assert!(err.contains("digest"));
        // The finding's case: a width edited in place, with the header kept.
        let mut b = image();
        let store = SrwStore::from_owned_bytes(b.clone()).expect("open");
        let off = store.hdr.entries_off + 4;
        b[off] ^= 0x7f;
        let err = SrwStore::from_owned_bytes(b).err().expect("an edited width opened");
        assert!(err.contains("digest"));
    }

    #[test]
    fn open_refuses_two_top_bit_flips() {
        // Before the digest's `h ^= h >> 32`, each step was linear in bit 63, so flipping the
        // top bit of byte 8k+7 in two words (here two entry records apart by 16 bytes) left the
        // digest unchanged and the altered image opened.
        let mut b = image();
        let e = SrwStore::from_owned_bytes(b.clone()).expect("open").hdr.entries_off;
        b[e + 15] ^= 0x80;
        b[e + 31] ^= 0x80;
        let err = SrwStore::from_owned_bytes(b).err().expect("two top-bit flips opened");
        assert!(err.contains("digest"));
    }

    #[test]
    fn open_refuses_another_builder() {
        let mut b = image();
        write_u64_at(&mut b, BUILDER_OFF, crate::SRC_HASH ^ 1);
        let digest = image_digest(&b);
        write_u64_at(&mut b, DIGEST_OFF, digest);
        let err = SrwStore::from_owned_bytes(b).err().expect("another builder opened");
        assert!(err.contains("another library"));
    }

    /// `b` with the u32 at `off` set to `val` and the digest recomputed, so that it opens.
    fn with_u32(b: &[u8], off: usize, val: u32) -> SrwStore {
        let mut b = b.to_vec();
        write_u32_at(&mut b, off, val);
        let digest = image_digest(&b);
        write_u64_at(&mut b, DIGEST_OFF, digest);
        SrwStore::from_owned_bytes(b).expect("an image with a recomputed digest opens")
    }

    #[test]
    fn lookups_refuse_a_count_past_its_section() {
        // Before the check, an image with one count set to u32::MAX (digest recomputed) opened,
        // and the lookup asked `Vec::with_capacity` for tens of gigabytes before its loop
        // noticed the count was out of range. Each lookup now answers "not found" at once.
        let json = br#"{"specs": {"ZZTEST|RR|2": [[0, 0, 1, 0, 5]]},
            "source_forms": {"F": [[1, 0]]}, "vk_keys": {"V": ["ZZTEST|RR|2"]}}"#;
        let store = SrwStore::build_artifact(json, false).expect("build");
        let b = store.as_bytes().to_vec();
        let h = store.hdr;
        assert!(store.lookup_spec("ZZTEST|RR|2").is_some());
        assert_eq!(store.lookup_spec_posset("ZZTEST|RR|2", "0.0").map(|e| e.len()), Some(1));
        assert_eq!(store.lookup_source_form("F"), Some(vec![FormPair { op: 1, sub: 0 }]));
        assert_eq!(store.vk_keys("V"), Some(vec![0]));
        // The spec key's posset count.
        let s = with_u32(&b, h.spec_keys_off + 12, u32::MAX);
        assert!(s.lookup_spec("ZZTEST|RR|2").is_none());
        // The posset's entry count.
        let s = with_u32(&b, h.possets_off + 12, u32::MAX);
        assert!(s.lookup_spec("ZZTEST|RR|2").is_none());
        assert!(s.lookup_spec_posset("ZZTEST|RR|2", "0.0").is_none());
        // The source form's pair count, and the vk's key count.
        let s = with_u32(&b, h.form_keys_off + 12, u32::MAX);
        assert!(s.lookup_source_form("F").is_none());
        let s = with_u32(&b, h.vk_recs_off + 28, u32::MAX);
        assert!(s.vk_keys("V").is_none());
    }

    #[test]
    fn posset_lookup_refuses_the_outer_count() {
        // Before the check ahead of its loop, lookup_spec_posset compared the spec key's posset
        // count with its section only inside the loop, so with that count set to u32::MAX
        // (digest recomputed) it returned the first posset's entries where lookup_spec refuses.
        let json = br#"{"specs": {"ZZTEST|RR|2": [[0, 0, 1, 0, 5]]}}"#;
        let store = SrwStore::build_artifact(json, false).expect("build");
        assert!(store.lookup_spec_posset("ZZTEST|RR|2", "0.0").is_some());
        let s = with_u32(store.as_bytes(), store.hdr.spec_keys_off + 12, u32::MAX);
        assert!(s.lookup_spec("ZZTEST|RR|2").is_none());
        assert!(s.lookup_spec_posset("ZZTEST|RR|2", "0.0").is_none());
    }

    #[test]
    fn counters_refuse_to_wrap() {
        // An artifact over 4 GiB cannot be built in a test; this is the step every u32 counter
        // of the build now takes, where `+= 1` wrapped to 0 before.
        assert_eq!(checked_inc(7, "x"), Ok(8));
        assert!(checked_inc(u32::MAX, "x").is_err());
    }

    #[test]
    fn open_refuses_a_cut_short_or_longer_file() {
        let b = image();
        assert!(SrwStore::from_owned_bytes(b[..b.len() - 8].to_vec()).is_err());
        assert!(SrwStore::from_owned_bytes(b[..100].to_vec()).is_err());
        let mut longer = b.clone();
        longer.extend_from_slice(&[0; 8]);
        assert!(SrwStore::from_owned_bytes(longer).is_err());
        let mut zeroed = b;
        zeroed[HEADER_SIZE..].fill(0);
        assert!(SrwStore::from_owned_bytes(zeroed).is_err());
    }

    #[test]
    fn open_refuses_another_content_sha() {
        let dir = std::env::temp_dir().join(format!("sassrw-sha-{}", std::process::id()));
        let path = dir.join("x.srw");
        let store = SrwStore::build_artifact(SMALL, false).expect("build");
        store.persist_atomic(&path).expect("persist");
        let other = sha256_bytes(b"another artifact");
        assert!(SrwStore::from_cached_file(&path, Some(&other)).is_err());
        assert!(SrwStore::from_cached_file(&path, Some(&sha256_bytes(SMALL))).is_ok());
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn json_refusals() {
        // Trailing data and invalid tokens.
        let mut trailing = SMALL.to_vec();
        trailing.extend_from_slice(b" garbage");
        refused(&trailing);
        refused(br#"{"specs": {}, "x": tru}"#);
        // A root that is not an object, and an artifact with neither specs nor keys.
        refused(b"[]");
        refused(br#"{"ZZTEST|RR|2": [[0, 0, 1, 0, 5]]}"#);
        // A duplicate spec key (also two spellings of one key), and a duplicate posset.
        refused(br#"{"specs": {"A|R|1": [[0, 0, 1, 0, 1]], "A|R|1": [[0, 0, 1, 0, 1]]}}"#);
        // The second spelling escapes its slash: JSON decodes both keys to `A/|R|1`.
        refused(br#"{"specs": {"A/|R|1": [[0, 0, 1, 0, 1]], "A\/|R|1": [[0, 0, 1, 0, 1]]}}"#);
        refused(br#"{"specs": {"A|R|1": {"0.0": [[0, 0, 1, 0, 1]], "0.0": []}}}"#);
        // Entries: six flat elements, conf 0.9, an integer conf, a missing or extra field, op 256.
        refused(br#"{"specs": {"A|R|1": [[0, 0, 1, 0, 5, 0.5]]}}"#);
        let obj = |conf: &str| {
            format!(r#"{{"specs": {{"A|R|1": {{"0.0": [{{"op": 0, "sub": 0, "w_w": 1, "w_r": 0, "n": 1, "conf": {conf}}}]}}}}}}"#)
        };
        refused(obj("0.9").as_bytes());
        refused(obj("1").as_bytes());
        // conf is taken only as the text `1.0`. Before, `1.00` and `1e0` were taken as the
        // float 1.0, and so could be 0.99999999999999994 (Python's 0.9999999999999999),
        // which serde_json without float_roundtrip may round to 1.0.
        refused(obj("0.99999999999999994").as_bytes());
        refused(obj("1.00").as_bytes());
        refused(obj("1e0").as_bytes());
        refused(br#"{"specs": {"A|R|1": [{"op": 0, "sub": 0, "w_w": 1, "w_r": 0, "conf": 1.0}]}}"#);
        refused(br#"{"specs": {"A|R|1": [[256, 0, 1, 0, 1]]}}"#);
        // A key without two '|', and barrier_keys or source_forms of another shape.
        refused(br#"{"specs": {"BAD": [[0, 0, 1, 0, 5]]}}"#);
        refused(br#"{"specs": {}, "barrier_keys": "AB"}"#);
        refused(br#"{"specs": {}, "barrier_keys": [1]}"#);
        refused(br#"{"specs": {}, "source_forms": {"F": [[1, 0, 7]]}}"#);
        refused(br#"{"specs": {}, "source_forms": {"F": [[1, 0]], "F": [[2, 0]]}}"#);
        refused(br#"{"specs": {}, "source_forms": []}"#);
    }

    #[test]
    fn deep_nesting_and_long_numbers_are_refused() {
        let nested = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
        // An entry object holding 100,000 nested arrays: before the shape pass, the scanner's
        // `skip_value` recursed once per level and overflowed the native stack, which
        // `catch_unwind` cannot catch.
        let deep = format!(r#"{{"specs": {{"ZZ|R|1": [{{"x": {}}}]}}}}"#, nested(100_000));
        assert!(refused(deep.as_bytes()).contains("nests deeper"));
        // An unused top-level value of 2,000 nested arrays, and an unused integer of 5,000
        // digits: Python's whole-document parse raises (RecursionError, ValueError), but Rust
        // skipped both and built the artifact before.
        let unused = format!(r#"{{"specs": {{}}, "x": {}}}"#, nested(2_000));
        assert!(refused(unused.as_bytes()).contains("nests deeper"));
        let big = format!(r#"{{"specs": {{}}, "x": {}}}"#, "7".repeat(5_000));
        assert!(refused(big.as_bytes()).contains("digits"));
        // The limits themselves: the root and 31 arrays (depth 32) build, one more is refused;
        // 20 digits build, 21 are refused; digits and brackets inside a string do not count,
        // and an escaped quote does not end the string.
        let at = |depth: usize| format!(r#"{{"specs": {{}}, "x": {}}}"#, nested(depth));
        SrwStore::build_artifact(at(MAX_NESTING - 1).as_bytes(), false).expect("depth 32");
        refused(at(MAX_NESTING).as_bytes());
        let num = |digits: usize| format!(r#"{{"specs": {{}}, "x": {}}}"#, "1".repeat(digits));
        SrwStore::build_artifact(num(MAX_DIGIT_RUN).as_bytes(), false).expect("20 digits");
        refused(num(MAX_DIGIT_RUN + 1).as_bytes());
        let in_string = format!(
            r#"{{"specs": {{}}, "_meta": "\"{}{}"}}"#,
            "9".repeat(100),
            "[".repeat(100)
        );
        SrwStore::build_artifact(in_string.as_bytes(), false).expect("a string's text is free");
    }

    #[test]
    fn json_taken_as_python_reads_it() {
        // The last of duplicate top-level keys wins, as in json.loads.
        let store = SrwStore::build_artifact(
            br#"{"specs": {"ZZTEST|RR|2": [[0, 0, 1, 0, 5], [1, 0, 0, 2, 5]]}, "specs": {}}"#,
            false,
        )
        .expect("build");
        assert_eq!(store.specs_count(), 0);
        // Conf 1.0 as a float, null barrier_keys and source_forms, any _meta kept as its text,
        // and keys read only without specs.
        let store = SrwStore::build_artifact(
            br#"{"_meta": [], "keys": {"A|R|1": [[0, 0, 1, 0, 1]]},
                "specs": {"B|R|1": {"0.0": [{"op": 0, "sub": 0, "w_w": 1, "w_r": 0, "n": 1, "conf": 1.0}]}},
                "barrier_keys": null, "source_forms": null}"#,
            false,
        )
        .expect("build");
        assert_eq!(store.meta_json(), "[]");
        assert_eq!(store.specs_count(), 1);
        assert_eq!(store.spec_key_at(0), Some("B|R|1"));
        assert_eq!(store.lookup_spec_posset("B|R|1", "0.0").expect("hit")[0].conf, 1.0);
        let store = SrwStore::build_artifact(br#"{"keys": {"A|R|1": [[0, 0, 1, 0, 1]]}}"#, false)
            .expect("build");
        assert_eq!(store.meta_json(), "{}");
        assert!(store.contains_spec_key("A|R|1"));
    }

    #[test]
    fn gzip_members_as_python_reads_them() {
        // Two members split inside a string, with zero padding between and after them.
        let (a, b) = SMALL.split_at(20);
        let mut two = gzip(a);
        two.extend_from_slice(&[0, 0, 0]);
        two.extend_from_slice(&gzip(b));
        two.extend_from_slice(&[0, 0]);
        let store = SrwStore::build_artifact(&two, true).expect("two members");
        assert_eq!(store.specs_count(), 1);
        assert_eq!(store.content_sha256_hex(), hex_encode_sha256(&sha256_bytes(&two)));
        // Garbage after a member, and a zero byte before the first one, are refused.
        let mut garbage = gzip(SMALL);
        garbage.extend_from_slice(b"xx");
        assert!(SrwStore::build_artifact(&garbage, true).is_err());
        let mut lead = vec![0u8];
        lead.extend_from_slice(&gzip(SMALL));
        assert!(SrwStore::build_artifact(&lead, true).is_err());
        // gz follows the path, not the bytes: compressed bytes read as JSON are refused, and
        // plain JSON read as gzip is refused.
        assert!(SrwStore::build_artifact(&gzip(SMALL), false).is_err());
        assert!(SrwStore::build_artifact(SMALL, true).is_err());
    }

    #[test]
    fn mma_widths_past_position_32_and_op_32() {
        // An HGMMA key whose shape has its R at position 33 (op 33), and an HMMA key keyed by
        // its opcode alone.
        let shape = format!("{}R", "I".repeat(33));
        let json = format!(
            r#"{{"specs": {{"HGMMA.64x8x16|{shape}|1": [[33, 0, 3, 7, 1]],
                "HMMA.16816|RRR|3": [[0, 0, 4, 0, 1], [2, 0, 0, 2, 1], [2, 1, 0, 9, 1]]}}}}"#
        );
        let store = SrwStore::build_artifact(json.as_bytes(), false).expect("build");
        assert_eq!(
            store.mma_oracle_widths(false, "HGMMA.64x8x16", &shape),
            Some(&[(0u8, 3u16, 7u16)][..])
        );
        assert_eq!(
            store.mma_oracle_widths(true, "HMMA.16816", "ignored"),
            Some(&[(0u8, 4u16, 0u16), (2, 0, 2)][..])
        );
        assert_eq!(store.mma_oracle_widths(true, "HMMA.1688", ""), None);
        assert_eq!(store.mma_table().len(), 2);
    }
}
