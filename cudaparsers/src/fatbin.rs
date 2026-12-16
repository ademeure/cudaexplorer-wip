// Copyright 2023 Vivek Panyam
// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Rewritten for CUDA Explorer in 2026. The fat binary header fields and the magic
// number come from the original fatbin.rs. The reader now uses checked byte slices instead of
// raw pointers, decompresses entries and can replace one architecture's cubin.

//! Parser, decompressor, and lazy payload splicer for CUDA fatbin
//! containers (`FORMAT.md` §7).
//!
//! Container walking validates entry headers and bounds without decompressing
//! payloads, allowing [`cubins`] to skip non-ELF entries and
//! [`replace_elf_payload`] to splice a single architecture's cubin without
//! decompressing untouched architectures or PTX entries. A parse refuses, before
//! it decodes anything, an entry declaring more than [`ENTRY_CEILING`] and
//! entries together declaring more than [`DECODE_CEILING`].

use std::io::Read;

pub const FATBIN_MAGIC: u32 = 0xBA55_ED50;
pub const FATBINC_MAGIC: u32 = 0x4662_43B1;

/// `kind` values for a fatbin entry.
pub const FATBIN_KIND_PTX: u16 = 0x0001;
pub const FATBIN_KIND_ELF: u16 = 0x0002;
pub const FATBIN_KIND_OLDCUBIN: u16 = 0x0004;
pub const FATBIN_KIND_IR: u16 = 0x0008;

// Entry flag bits (in the 64-bit `flags` field at entry offset 0x28).
pub const FLAG_64BIT: u64 = 0x0000_0000_0000_0001;
pub const FLAG_DEBUG: u64 = 0x0000_0000_0000_0002;
pub const FLAG_LINUX: u64 = 0x0000_0000_0000_0010;
pub const FLAG_MAC: u64 = 0x0000_0000_0000_0020;
pub const FLAG_WINDOWS: u64 = 0x0000_0000_0000_0040;
/// Payload is compressed with NVIDIA's LZ4-variant.
pub const FLAG_COMPRESS_LZ4: u64 = 0x0000_0000_0000_2000;
/// Payload is zstd-compressed (CUDA 12.8+ `--compress-mode`).
pub const FLAG_COMPRESS_ZSTD: u64 = 0x0000_0000_0000_8000;

const E_HEADER_SIZE: usize = 0x04;
const E_PADDED_SIZE: usize = 0x08;
const E_COMPRESSED_SIZE: usize = 0x10;
const E_SM_VERSION: usize = 0x1c;
const E_BIT_WIDTH: usize = 0x20;
const E_FLAGS: usize = 0x28;
const E_UNCOMPRESSED_SIZE: usize = 0x38;
const E_MIN_HEADER: usize = 0x40;
const FH_MIN_HEADER: usize = 0x10;
const FH_FAT_SIZE: usize = 0x08;
/// The most payload bytes one entry may declare (4 GiB). The largest real decoded entry measured on
/// 2026-12-10 was 296.6 MiB (a CUDA 13.5 corpus cubin, flashinfer's `topk` for sm_120a), and the
/// ceiling is at least 8 times that, so no real output reaches it.
pub const ENTRY_CEILING: u64 = 4 << 30;

/// The most payload bytes one input's entries may declare in all (64 GiB). The largest real input
/// measured on 2026-12-10, torch's `libtorch_cuda.so`, decodes to 4,935 MiB over all its fatbins, and
/// the ceiling is at least 8 times that. A decode never reserves memory from a declared size: the
/// output grows only as the decoder produces bytes, and never past the entry's declared size. So with
/// both ceilings checked before anything decodes, a zstd bomb costs at most this much memory, and a
/// header that lies about its size costs nothing up front.
pub const DECODE_CEILING: u64 = 64 << 30;

/// Refuse entries whose declared payload sizes add up to more than [`DECODE_CEILING`]. Callers check
/// before they decode anything.
pub fn check_decode_ceiling(declared_bytes: u64) -> Result<()> {
    if declared_bytes > DECODE_CEILING {
        return Err(Error::Ceiling(format!(
            "the entries declare {declared_bytes} payload bytes in all, past the {} GiB decode ceiling \
             (at least 8 times the largest real input measured)",
            DECODE_CEILING >> 30
        )));
    }
    Ok(())
}

/// Refuse the first entry that declares more than [`ENTRY_CEILING`].
fn check_entry_ceiling(entries: &[ScannedEntry<'_>]) -> Result<()> {
    for e in entries {
        let declared = e.kept_len();
        if declared > ENTRY_CEILING {
            return Err(Error::Ceiling(format!(
                "entry {} (payload at offset {:#x}) declares {declared} payload bytes, past the {} GiB \
                 per-entry ceiling (at least 8 times the largest real entry measured)",
                e.index,
                e.payload_offset,
                ENTRY_CEILING >> 30
            )));
        }
    }
    Ok(())
}

/// Refuse the first entry that declares more than [`ENTRY_CEILING`], then entries that together pass
/// [`DECODE_CEILING`]. Called before any entry is decoded.
fn check_ceilings(entries: &[ScannedEntry<'_>]) -> Result<()> {
    check_entry_ceiling(entries)?;
    check_decode_ceiling(kept_bytes(entries))
}

#[derive(Debug)]
pub enum Error {
    BadMagic,
    Truncated,
    Malformed(&'static str),
    Decompress(String),
    /// The target permits reading the image but not replacing a member.
    UnsupportedEdit(String),
    /// Declared payload sizes past [`ENTRY_CEILING`] or [`DECODE_CEILING`].
    Ceiling(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadMagic => write!(f, "bad fatbin magic"),
            Error::Truncated => write!(f, "truncated fatbin"),
            Error::Malformed(s) => write!(f, "malformed fatbin: {s}"),
            Error::Decompress(s) => write!(f, "decompress failed: {s}"),
            Error::UnsupportedEdit(s) => f.write_str(s),
            Error::Ceiling(s) => write!(f, "too large to decode: {s}"),
        }
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

fn slice_at(b: &[u8], off: usize, len: usize) -> Result<&[u8]> {
    off.checked_add(len)
        .and_then(|end| b.get(off..end))
        .ok_or(Error::Truncated)
}

fn read_u16(b: &[u8], off: usize) -> Result<u16> {
    let bytes: [u8; 2] = slice_at(b, off, 2)?
        .try_into()
        .map_err(|_| Error::Truncated)?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32(b: &[u8], off: usize) -> Result<u32> {
    let bytes: [u8; 4] = slice_at(b, off, 4)?
        .try_into()
        .map_err(|_| Error::Truncated)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(b: &[u8], off: usize) -> Result<u64> {
    let bytes: [u8; 8] = slice_at(b, off, 8)?
        .try_into()
        .map_err(|_| Error::Truncated)?;
    Ok(u64::from_le_bytes(bytes))
}

/// 16-byte fatbin container header.
#[derive(Clone, Debug)]
pub struct FatbinHeader {
    pub magic: u32,
    pub version: u16,
    pub header_size: u16,
    /// Total byte length of all entries following this header.
    pub fat_size: u64,
}

/// Outer host-side wrapper (`__fatbinwrap`) stored in `.nvFatBinSegment`.
#[derive(Clone, Debug)]
pub struct FatbincWrapper {
    pub magic: u32,
    pub version: u32,
    pub data_ptr: u64,
    pub filename_or_fatbins: u64,
}

impl FatbincWrapper {
    pub fn parse(data: &[u8]) -> Result<FatbincWrapper> {
        let magic = read_u32(data, 0)?;
        if magic != FATBINC_MAGIC {
            return Err(Error::BadMagic);
        }
        Ok(FatbincWrapper {
            magic,
            version: read_u32(data, 4)?,
            data_ptr: read_u64(data, 8)?,
            filename_or_fatbins: read_u64(data, 16)?,
        })
    }
}

/// One decoded fatbin entry.
#[derive(Clone, Debug)]
pub struct FatbinEntry {
    pub kind: u16,
    pub version: u16,
    pub header_size: u32,
    pub padded_payload_size: u32,
    pub compressed_size: u32,
    pub sm_version: u32,
    pub bit_width: u32,
    pub flags: u64,
    pub uncompressed_size: u64,
    pub payload_offset: usize,
    pub payload: Vec<u8>,
}

impl FatbinEntry {
    pub fn is_elf(&self) -> bool {
        self.kind == FATBIN_KIND_ELF
    }
    pub fn is_ptx(&self) -> bool {
        self.kind == FATBIN_KIND_PTX
    }
    pub fn is_compressed(&self) -> bool {
        self.flags & (FLAG_COMPRESS_LZ4 | FLAG_COMPRESS_ZSTD) != 0
    }
    pub fn is_zstd(&self) -> bool {
        self.flags & FLAG_COMPRESS_ZSTD != 0
    }
    pub fn is_lz4(&self) -> bool {
        self.flags & FLAG_COMPRESS_LZ4 != 0
    }
}

struct ScannedEntry<'a> {
    /// The entry's position in the container, which refusals name.
    index: usize,
    kind: u16,
    version: u16,
    header_size: u32,
    padded_payload_size: u32,
    compressed_size: u32,
    sm_version: u32,
    bit_width: u32,
    flags: u64,
    uncompressed_size: u64,
    payload_offset: usize,
    header_bytes: &'a [u8],
    raw_slot: &'a [u8],
    compressed_slice: &'a [u8],
}

impl<'a> ScannedEntry<'a> {
    fn is_elf(&self) -> bool {
        self.kind == FATBIN_KIND_ELF
    }
    fn is_zstd(&self) -> bool {
        self.flags & FLAG_COMPRESS_ZSTD != 0
    }
    fn is_lz4(&self) -> bool {
        self.flags & FLAG_COMPRESS_LZ4 != 0
    }

    /// The payload bytes `into_entry` keeps: the declared size of a compressed entry, else its slot.
    fn kept_len(&self) -> u64 {
        if self.is_zstd() || self.is_lz4() {
            self.uncompressed_size
        } else {
            self.raw_slot.len() as u64
        }
    }

    fn into_entry(self) -> Result<FatbinEntry> {
        let payload = if self.is_zstd() || self.is_lz4() {
            let expected = usize::try_from(self.uncompressed_size)
                .map_err(|_| Error::Malformed("uncompressed_size does not fit this platform"))?;
            let decoded = if self.is_zstd() {
                decompress_zstd(self.compressed_slice, expected)
            } else {
                decompress_lz4_variant(self.compressed_slice, expected)
            };
            decoded.map_err(|e| match e {
                Error::Decompress(m) => Error::Decompress(format!(
                    "entry {} (payload at offset {:#x}): {m}",
                    self.index, self.payload_offset
                )),
                other => other,
            })?
        } else {
            self.raw_slot.to_vec()
        };

        Ok(FatbinEntry {
            kind: self.kind,
            version: self.version,
            header_size: self.header_size,
            padded_payload_size: self.padded_payload_size,
            compressed_size: self.compressed_size,
            sm_version: self.sm_version,
            bit_width: self.bit_width,
            flags: self.flags,
            uncompressed_size: self.uncompressed_size,
            payload_offset: self.payload_offset,
            payload,
        })
    }
}

/// Parse the 16-byte fatbin header at the start of `data`.
pub fn parse_header(data: &[u8]) -> Result<FatbinHeader> {
    let magic = read_u32(data, 0)?;
    if magic != FATBIN_MAGIC {
        return Err(Error::BadMagic);
    }
    Ok(FatbinHeader {
        magic,
        version: read_u16(data, 4)?,
        header_size: read_u16(data, 6)?,
        fat_size: read_u64(data, 8)?,
    })
}

/// Return whether `data` starts with the fatbin magic number.
pub fn is_fatbin(data: &[u8]) -> bool {
    read_u32(data, 0).is_ok_and(|m| m == FATBIN_MAGIC)
}

/// Total fatbin container byte length (`header_size + fat_size`).
pub fn fatbin_size(data: &[u8]) -> Result<usize> {
    let h = parse_header(data)?;
    let header_size = usize::from(h.header_size);
    if header_size < FH_MIN_HEADER {
        return Err(Error::Malformed(
            "header_size is smaller than the fixed header",
        ));
    }
    let fat_size = usize::try_from(h.fat_size)
        .map_err(|_| Error::Malformed("fat_size does not fit this platform"))?;
    header_size.checked_add(fat_size).ok_or(Error::Truncated)
}

/// Walk and validate all entry headers without decompressing any payloads.
fn scan_entries(data: &[u8]) -> Result<(FatbinHeader, Vec<ScannedEntry<'_>>)> {
    let header = parse_header(data)?;
    let end = fatbin_size(data)?;
    if end > data.len() {
        return Err(Error::Truncated);
    }
    let mut entries = Vec::new();
    let mut pos = usize::from(header.header_size);
    while pos < end {
        if end - pos < E_MIN_HEADER {
            return Err(Error::Malformed(
                "trailing bytes do not form an entry header",
            ));
        }
        let kind = read_u16(data, pos)?;
        let version = read_u16(data, pos + 2)?;
        let header_size = read_u32(data, pos + E_HEADER_SIZE)?;
        let padded_payload_size = read_u32(data, pos + E_PADDED_SIZE)?;
        let header_usize = usize::try_from(header_size)
            .map_err(|_| Error::Malformed("entry header_size overflow"))?;
        if header_usize < E_MIN_HEADER {
            return Err(Error::Malformed("entry header_size is too small"));
        }
        let compressed_size = read_u32(data, pos + E_COMPRESSED_SIZE)?;
        let sm_version = read_u32(data, pos + E_SM_VERSION)?;
        let bit_width = read_u32(data, pos + E_BIT_WIDTH)?;
        let flags = read_u64(data, pos + E_FLAGS)?;
        let uncompressed_size = read_u64(data, pos + E_UNCOMPRESSED_SIZE)?;

        let payload_offset = pos.checked_add(header_usize).ok_or(Error::Truncated)?;
        let padded_usize = usize::try_from(padded_payload_size)
            .map_err(|_| Error::Malformed("padded_payload_size overflow"))?;
        let payload_end = payload_offset
            .checked_add(padded_usize)
            .ok_or(Error::Truncated)?;
        if payload_end > end {
            return Err(Error::Malformed("entry extends past the declared fat_size"));
        }

        let header_bytes = data.get(pos..payload_offset).ok_or(Error::Truncated)?;
        let raw_slot = data
            .get(payload_offset..payload_end)
            .ok_or(Error::Truncated)?;

        let is_zstd = flags & FLAG_COMPRESS_ZSTD != 0;
        let is_lz4 = flags & FLAG_COMPRESS_LZ4 != 0;
        if is_zstd && is_lz4 {
            return Err(Error::Malformed(
                "entry sets both zstd and LZ4 compression flags",
            ));
        }
        if (is_zstd || is_lz4) && uncompressed_size == 0 {
            return Err(Error::Malformed(
                "compressed entry has no declared uncompressed_size",
            ));
        }

        let compressed_len = if compressed_size != 0 {
            usize::try_from(compressed_size)
                .map_err(|_| Error::Malformed("compressed_size overflow"))?
        } else {
            raw_slot.len()
        };
        if compressed_len > raw_slot.len() {
            return Err(Error::Malformed("compressed_size exceeds the payload slot"));
        }
        let compressed_slice = &raw_slot[..compressed_len];

        entries.push(ScannedEntry {
            index: entries.len(),
            kind,
            version,
            header_size,
            padded_payload_size,
            compressed_size,
            sm_version,
            bit_width,
            flags,
            uncompressed_size,
            payload_offset,
            header_bytes,
            raw_slot,
            compressed_slice,
        });
        pos = payload_end;
    }
    Ok((header, entries))
}

fn kept_bytes(entries: &[ScannedEntry<'_>]) -> u64 {
    entries
        .iter()
        .map(ScannedEntry::kept_len)
        .fold(0, u64::saturating_add)
}

/// The payload bytes [`parse`] keeps for `data`, read from the entry headers alone: each compressed
/// entry's declared `uncompressed_size` and each stored entry's slot. An entry past [`ENTRY_CEILING`]
/// is refused here, so a caller that sums several fatbins before decoding any checks both ceilings.
pub fn payload_bytes(data: &[u8]) -> Result<u64> {
    let (_, scanned) = scan_entries(data)?;
    check_entry_ceiling(&scanned)?;
    Ok(kept_bytes(&scanned))
}

/// Parse all entries of a fatbin, decompressing payloads as required.
pub fn parse(data: &[u8]) -> Result<Vec<FatbinEntry>> {
    let (_, scanned) = scan_entries(data)?;
    check_ceilings(&scanned)?;
    scanned.into_iter().map(ScannedEntry::into_entry).collect()
}

/// Parse and decompress only the ELF (`cubin`) entries of a fatbin. Every entry's header is checked, but a
/// PTX entry's compressed bytes are not read, so call `parse` to have the whole container checked.
pub fn cubins(data: &[u8]) -> Result<Vec<FatbinEntry>> {
    let (_, scanned) = scan_entries(data)?;
    let elfs: Vec<ScannedEntry<'_>> = scanned.into_iter().filter(ScannedEntry::is_elf).collect();
    check_ceilings(&elfs)?;
    elfs.into_iter().map(ScannedEntry::into_entry).collect()
}

/// Lazily replace the `elf_index`-th ELF payload without decompressing any
/// other ELF architectures or PTX entries. Aligns the updated slot to 8 bytes
/// and updates `fat_size`. The other entries are copied as they are, their compressed
/// bytes unread, so a caller that must refuse a corrupt container calls `parse` first,
/// as `cuda-edit` does when it lists the cubins.
pub fn replace_elf_payload(data: &[u8], elf_index: usize, new_payload: &[u8]) -> Result<Vec<u8>> {
    let (header, scanned) = scan_entries(data)?;
    let hsize = usize::from(header.header_size);
    let container_hdr = data.get(..hsize).ok_or(Error::Truncated)?;

    let mut out = Vec::with_capacity(data.len().saturating_add(new_payload.len()));
    out.extend_from_slice(container_hdr);

    let mut seen_elf = 0usize;
    let mut new_fat_size = 0u64;
    for entry in scanned {
        let is_target = entry.is_elf() && seen_elf == elf_index;
        if entry.is_elf() {
            seen_elf += 1;
        }
        if is_target {
            // Check only the selected member. Other targets in this fatbin
            // can still be edited without decompressing or replacing this one.
            crate::suspended::require_editable(entry.sm_version).map_err(Error::UnsupportedEdit)?;
            // The member replaced and its replacement: the member's own record counts too, so a slot
            // header changed to another SM does not lift a CUDA-only target's limits. An LZ4 member is
            // refused below; one that does not decode has no record to read.
            let old = if entry.is_zstd() {
                usize::try_from(entry.uncompressed_size)
                    .ok()
                    .and_then(|expected| decompress_zstd(entry.compressed_slice, expected).ok())
            } else {
                (!entry.is_lz4()).then(|| entry.raw_slot.to_vec())
            };
            for payload in old.as_deref().into_iter().chain([new_payload]) {
                if let Some(sm) = crate::suspended::cubin_sm(payload) {
                    crate::suspended::require_editable(u32::from(sm))
                        .map_err(Error::UnsupportedEdit)?;
                }
            }
            if entry.is_lz4() {
                return Err(Error::Decompress(
                    "target entry is LZ4-compressed; this crate ships no LZ4 compressor \
                     (recompile that arch uncompressed or with zstd: --compress-mode=size)"
                        .into(),
                ));
            }
            let too_big = || Error::Decompress("payload too large for fatbin entry".into());
            let (slot, zstd_sizes): (Vec<u8>, Option<(u32, u64)>) = if entry.is_zstd() {
                let encoded = zstd::stream::encode_all(new_payload, 19)
                    .map_err(|e| Error::Decompress(format!("zstd encode: {e}")))?;
                let cs = u32::try_from(encoded.len()).map_err(|_| too_big())?;
                (encoded, Some((cs, new_payload.len() as u64)))
            } else {
                (new_payload.to_vec(), None)
            };
            let padded_len = slot
                .len()
                .checked_add(7)
                .map(|n| n & !7usize)
                .ok_or_else(too_big)?;
            let padded_u32 = u32::try_from(padded_len).map_err(|_| too_big())?;

            let mut hdr = entry.header_bytes.to_vec();
            hdr[E_PADDED_SIZE..E_PADDED_SIZE + 4].copy_from_slice(&padded_u32.to_le_bytes());
            if let Some((cs, us)) = zstd_sizes {
                hdr[E_COMPRESSED_SIZE..E_COMPRESSED_SIZE + 4].copy_from_slice(&cs.to_le_bytes());
                hdr[E_UNCOMPRESSED_SIZE..E_UNCOMPRESSED_SIZE + 8]
                    .copy_from_slice(&us.to_le_bytes());
            }

            let entry_total = u64::try_from(hdr.len())
                .ok()
                .and_then(|h| h.checked_add(padded_len as u64))
                .ok_or_else(too_big)?;
            new_fat_size = new_fat_size.checked_add(entry_total).ok_or_else(too_big)?;

            out.extend_from_slice(&hdr);
            out.extend_from_slice(&slot);
            out.resize(out.len() + (padded_len - slot.len()), 0);
        } else {
            let entry_total = (entry.header_bytes.len() as u64)
                .checked_add(entry.raw_slot.len() as u64)
                .ok_or(Error::Truncated)?;
            new_fat_size = new_fat_size
                .checked_add(entry_total)
                .ok_or(Error::Truncated)?;
            out.extend_from_slice(entry.header_bytes);
            out.extend_from_slice(entry.raw_slot);
        }
    }

    if seen_elf <= elf_index {
        return Err(Error::Truncated);
    }
    out[FH_FAT_SIZE..FH_FAT_SIZE + 8].copy_from_slice(&new_fat_size.to_le_bytes());
    Ok(out)
}

#[test]
fn replacement_checks_both_the_slot_and_the_new_cubin() {
    use crate::suspended::CUDA_ONLY_SMS;
    // One 64-byte member header with a 64-byte payload.
    let mut fat = [0u8; 16 + 128];
    fat[..4].copy_from_slice(&FATBIN_MAGIC.to_le_bytes());
    fat[4] = 1;
    fat[6] = 16;
    fat[FH_FAT_SIZE] = 128;
    fat[16] = FATBIN_KIND_ELF as u8;
    fat[16 + E_HEADER_SIZE] = 64;
    fat[16 + E_PADDED_SIZE] = 64;
    let mut elf = [0u8; 64];
    elf[..5].copy_from_slice(b"\x7fELF\x02");
    for &slot in [89].iter().chain(CUDA_ONLY_SMS) {
        fat[16 + E_SM_VERSION] = slot;
        for &new in [89].iter().chain(CUDA_ONLY_SMS) {
            elf[0x31] = new;
            let result = replace_elf_payload(&fat, 0, &elf);
            if CUDA_ONLY_SMS.contains(&slot) || CUDA_ONLY_SMS.contains(&new) {
                assert!(matches!(result, Err(Error::UnsupportedEdit(_))));
            } else {
                assert_eq!(&result.unwrap()[80..], &elf);
            }
        }
    }
}

#[test]
fn replacement_checks_the_decoded_record_of_a_zstd_member() {
    use crate::suspended::CUDA_ONLY_SMS;
    let elf = |sm: u8| {
        let mut elf = vec![0u8; 64];
        elf[..5].copy_from_slice(b"\x7fELF\x02");
        elf[0x31] = sm;
        elf
    };
    // One zstd member whose slot header says sm_89, holding a cubin whose own header says `old`.
    let member = |old: u8| {
        let encoded = zstd::stream::encode_all(&elf(old)[..], 3).unwrap();
        let padded = encoded.len().next_multiple_of(8);
        let mut fat = vec![0u8; 16 + 64];
        fat[..4].copy_from_slice(&FATBIN_MAGIC.to_le_bytes());
        fat[4] = 1;
        fat[6] = 16;
        fat[FH_FAT_SIZE..FH_FAT_SIZE + 8].copy_from_slice(&((64 + padded) as u64).to_le_bytes());
        fat[16] = FATBIN_KIND_ELF as u8;
        fat[16 + E_HEADER_SIZE] = 64;
        fat[16 + E_PADDED_SIZE..16 + E_PADDED_SIZE + 4]
            .copy_from_slice(&(padded as u32).to_le_bytes());
        fat[16 + E_COMPRESSED_SIZE..16 + E_COMPRESSED_SIZE + 4]
            .copy_from_slice(&(encoded.len() as u32).to_le_bytes());
        fat[16 + E_SM_VERSION] = 89;
        fat[16 + E_FLAGS..16 + E_FLAGS + 8].copy_from_slice(&FLAG_COMPRESS_ZSTD.to_le_bytes());
        fat[16 + E_UNCOMPRESSED_SIZE] = 64;
        fat.extend_from_slice(&encoded);
        fat.resize(16 + 64 + padded, 0);
        fat
    };
    for &old in CUDA_ONLY_SMS {
        let result = replace_elf_payload(&member(old), 0, &elf(89));
        assert!(matches!(result, Err(Error::UnsupportedEdit(_))));
    }
    let out = replace_elf_payload(&member(89), 0, &elf(90)).unwrap();
    assert_eq!(cubins(&out).unwrap()[0].payload, elf(90));
}

/// Make room in `out` for `extra` more bytes, where the caller has checked that `out.len() + extra`
/// is at most `limit`. Capacity doubles as bytes arrive, as `Vec` growth does, but never past `limit`,
/// so memory follows what the decoder really produced and never the size a header claims.
fn reserve_within(out: &mut Vec<u8>, extra: usize, limit: usize) -> Result<()> {
    let needed = out.len() + extra;
    if needed > out.capacity() {
        let target = needed.max(out.capacity().saturating_mul(2)).min(limit);
        out.try_reserve_exact(target - out.len()).map_err(|_| {
            Error::Decompress(format!("cannot allocate {target} bytes for the decoded payload"))
        })?;
    }
    Ok(())
}

/// The content size the zstd frames in `compressed` declare together, or `None` when any frame leaves
/// it out or the bytes do not parse as frames (the decoder then has the last word). The decoder checks
/// each frame's output against its declared size, so a sum that differs from the entry header's size
/// could never have decoded, and refusing it early refuses nothing that decoded before.
fn zstd_frames_content_size(mut compressed: &[u8]) -> Option<u64> {
    let mut total = 0u64;
    while !compressed.is_empty() {
        let size = zstd::zstd_safe::get_frame_content_size(compressed).ok()??;
        let frame_len = zstd::zstd_safe::find_frame_compressed_size(compressed).ok()?;
        if frame_len == 0 {
            return None;
        }
        total = total.checked_add(size)?;
        compressed = compressed.get(frame_len..)?;
    }
    Some(total)
}

fn decompress_zstd(compressed: &[u8], expected: usize) -> Result<Vec<u8>> {
    if let Some(framed) = zstd_frames_content_size(compressed) {
        if framed != expected as u64 {
            return Err(Error::Decompress(format!(
                "zstd: size mismatch, the frames declare {framed} bytes and the entry header declares {expected}"
            )));
        }
    }
    let mut decoder = zstd::stream::read::Decoder::new(compressed)
        .map_err(|e| Error::Decompress(format!("zstd: {e}")))?;
    let mut out = Vec::new();
    let mut chunk = vec![0u8; 64 * 1024];
    loop {
        let n = match decoder.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::Decompress(format!("zstd: {e}"))),
        };
        if n > expected - out.len() {
            return Err(Error::Decompress(format!(
                "zstd: size mismatch, the stream decodes past the {expected} bytes the entry header declares"
            )));
        }
        reserve_within(&mut out, n, expected)?;
        out.extend_from_slice(&chunk[..n]);
    }
    if out.len() != expected {
        return Err(Error::Decompress(format!(
            "zstd: size mismatch, decoded {} bytes and the entry header declares {expected}",
            out.len()
        )));
    }
    Ok(out)
}

fn read_lz4_ext_len(input: &[u8], ip: &mut usize, base: usize, what: &'static str) -> Result<usize> {
    let mut total = base;
    loop {
        let b = *input.get(*ip).ok_or_else(|| Error::Decompress(what.into()))?;
        *ip += 1;
        total = total
            .checked_add(usize::from(b))
            .ok_or_else(|| Error::Decompress("lz4: length overflow".into()))?;
        if b != 0xff {
            return Ok(total);
        }
    }
}

/// Decompress an NVIDIA LZ4-variant block (token byte, optional 0xff-chained
/// literal length, literals, 2-byte LE back-offset, optional 0xff-chained
/// match length with minimum match 4).
fn decompress_lz4_variant(input: &[u8], expected: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut ip = 0usize;

    while let Some(&token) = input.get(ip) {
        ip += 1;

        let lit_base = usize::from(token >> 4);
        let lit_len = if lit_base == 0x0f {
            read_lz4_ext_len(input, &mut ip, lit_base, "lz4: truncated literal len")?
        } else {
            lit_base
        };

        let lit_end = ip
            .checked_add(lit_len)
            .filter(|&end| end <= input.len())
            .ok_or_else(|| Error::Decompress("lz4: truncated literals".into()))?;
        if out.len().checked_add(lit_len).is_none_or(|n| n > expected) {
            return Err(Error::Decompress(
                "lz4: size mismatch, the stream decodes past the size the entry header declares".into(),
            ));
        }
        reserve_within(&mut out, lit_len, expected)?;
        out.extend_from_slice(&input[ip..lit_end]);
        ip = lit_end;

        if ip >= input.len() {
            break;
        }

        let off_bytes = input
            .get(ip..ip + 2)
            .ok_or_else(|| Error::Decompress("lz4: truncated back-offset".into()))?;
        ip += 2;
        let back = usize::from(u16::from_le_bytes([off_bytes[0], off_bytes[1]]));
        if back == 0 || back > out.len() {
            return Err(Error::Decompress("lz4: bad back-offset".into()));
        }

        let match_low = usize::from(token & 0x0f);
        let match_base = 4 + match_low;
        let match_len = if match_low == 0x0f {
            read_lz4_ext_len(input, &mut ip, match_base, "lz4: truncated match len")?
        } else {
            match_base
        };

        let new_len = out
            .len()
            .checked_add(match_len)
            .ok_or_else(|| Error::Decompress("lz4: output length overflow".into()))?;
        if new_len > expected {
            return Err(Error::Decompress(
                "lz4: size mismatch, the stream decodes past the size the entry header declares".into(),
            ));
        }
        reserve_within(&mut out, match_len, expected)?;

        let start = out.len() - back;
        if back >= match_len {
            out.extend_from_within(start..start + match_len);
        } else {
            for i in 0..match_len {
                let byte = out[start + i];
                out.push(byte);
            }
        }
    }

    if out.len() != expected {
        return Err(Error::Decompress(format!(
            "lz4: size mismatch, decoded {} bytes and the entry header declares {expected}",
            out.len()
        )));
    }
    Ok(out)
}
