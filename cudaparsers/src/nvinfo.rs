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
// Rewritten for CUDA Explorer in 2026. The EIATTR attribute list and the record
// layout come from the original cubin.rs. The deku-based reader was replaced by a checked parser
// and a serializer for .nv.info and .nv.compat sections.

//! Parser, validator, and serializer for CUDA `.nv.info` and
//! `.nv.compat` TLV attribute streams (`EIATTR_*` / `EICOMPAT_*`).
//!
//! Each record begins with a 1-byte format (`EiFmt`) and a 1-byte attribute
//! code (`attr`). Fixed formats (`NVAL`, `BVAL`, `HVAL`) carry 2 value bytes
//! (4 bytes total); `SVAL` carries a 16-bit little-endian byte length followed
//! by that many payload bytes.

use std::fmt;

/// Entry format tag (`EIFMT_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EiFmt {
    /// No value (2 trailing value bytes are padding/ignored).
    Nval = 1,
    /// Byte value stored in a 16-bit slot.
    Bval = 2,
    /// 16-bit half-word value.
    Hval = 3,
    /// Sized value: 16-bit length prefix followed by payload bytes.
    Sval = 4,
}

impl EiFmt {
    pub fn from_u8(v: u8) -> Option<EiFmt> {
        match v {
            1 => Some(EiFmt::Nval),
            2 => Some(EiFmt::Bval),
            3 => Some(EiFmt::Hval),
            4 => Some(EiFmt::Sval),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            EiFmt::Nval => "EIFMT_NVAL",
            EiFmt::Bval => "EIFMT_BVAL",
            EiFmt::Hval => "EIFMT_HVAL",
            EiFmt::Sval => "EIFMT_SVAL",
        }
    }
}

/// Attribute code namespace determined by section name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Namespace {
    /// `.nv.info` and `.nv.info.<kernel>` (`EIATTR_*`).
    Info,
    /// `.nv.compat` (`EICOMPAT_*`).
    Compat,
}

impl Namespace {
    pub fn for_section(name: &str) -> Namespace {
        if name == ".nv.compat" {
            Namespace::Compat
        } else {
            Namespace::Info
        }
    }
}

/// Errors produced by strict TLV parsing and checked serialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NvInfoError {
    /// Stream ended mid-header or mid-payload after `valid_bytes` bytes.
    Truncated { valid_bytes: usize },
    /// Encountered an unknown `EiFmt` tag at byte offset `valid_bytes`.
    UnknownFormat { valid_bytes: usize, format: u8 },
    /// An `SVAL` payload exceeded `u16::MAX` (65,535) bytes.
    PayloadTooLarge { attr: u8, len: usize },
    /// A fixed-size entry (`NVAL`/`BVAL`/`HVAL`) carried more than 2 bytes.
    InvalidFixedPayload { attr: u8, fmt: EiFmt, len: usize },
}

impl fmt::Display for NvInfoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NvInfoError::Truncated { valid_bytes } => {
                write!(f, "truncated nvinfo stream at byte {valid_bytes}")
            }
            NvInfoError::UnknownFormat {
                valid_bytes,
                format,
            } => {
                write!(
                    f,
                    "unknown nvinfo format {format:#04x} at byte {valid_bytes}"
                )
            }
            NvInfoError::PayloadTooLarge { attr, len } => write!(
                f,
                "nvinfo attribute {attr:#04x} payload length {len} exceeds u16::MAX (65535)"
            ),
            NvInfoError::InvalidFixedPayload { attr, fmt, len } => write!(
                f,
                "nvinfo attribute {attr:#04x} ({}) has {len}-byte payload; max is 2",
                fmt.name()
            ),
        }
    }
}

impl std::error::Error for NvInfoError {}

/// One decoded TLV attribute record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub fmt: EiFmt,
    pub attr: u8,
    pub payload: Vec<u8>,
}

impl Entry {
    /// Decode the 16-bit little-endian value of an `NVAL`/`BVAL`/`HVAL` entry.
    pub fn h_value(&self) -> u16 {
        match self.payload.get(..2) {
            Some(b) => u16::from_le_bytes([b[0], b[1]]),
            None => 0,
        }
    }

    /// Interpret an `SVAL` payload as little-endian `u32` words.
    pub fn u32_list(&self) -> Vec<u32> {
        self.payload
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Replace an `SVAL` payload with a slice of little-endian `u32` words.
    pub fn set_u32_list(&mut self, vals: &[u32]) {
        let mut out = Vec::with_capacity(vals.len().saturating_mul(4));
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        self.payload = out;
    }

    /// Symbolic name for this entry's attribute code in `ns`.
    pub fn name(&self, ns: Namespace) -> &'static str {
        attr_name(ns, self.attr)
    }
}

/// One borrowed TLV attribute record yielded by [`iter_raw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawEntry<'a> {
    pub fmt: EiFmt,
    pub attr: u8,
    pub payload: &'a [u8],
}

impl<'a> RawEntry<'a> {
    /// Decode the 16-bit little-endian value of an `NVAL`/`BVAL`/`HVAL` entry.
    pub fn h_value(&self) -> u16 {
        match self.payload.get(..2) {
            Some(b) => u16::from_le_bytes([b[0], b[1]]),
            None => 0,
        }
    }

    /// Decode the `index`-th little-endian `u32` word from the payload.
    pub fn u32_word(&self, index: usize) -> Option<u32> {
        let start = index.checked_mul(4)?;
        let end = start.checked_add(4)?;
        let b: &[u8; 4] = self.payload.get(start..end)?.try_into().ok()?;
        Some(u32::from_le_bytes(*b))
    }

    /// Iterate over whole little-endian `u32` words in the payload.
    pub fn u32_words(&self) -> impl Iterator<Item = u32> + '_ {
        self.payload
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
    }

    /// Symbolic name for this entry's attribute code in `ns`.
    pub fn name(&self, ns: Namespace) -> &'static str {
        attr_name(ns, self.attr)
    }

    /// Copy the borrowed payload into an owned [`Entry`].
    pub fn to_owned(&self) -> Entry {
        Entry {
            fmt: self.fmt,
            attr: self.attr,
            payload: self.payload.to_vec(),
        }
    }
}

/// Zero-allocation iterator over `.nv.info` / `.nv.compat` TLV attribute records.
pub struct RawIter<'a> {
    body: &'a [u8],
    pos: usize,
}

impl<'a> Iterator for RawIter<'a> {
    type Item = Result<RawEntry<'a>, NvInfoError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.body.len() {
            return None;
        }
        let pos = self.pos;
        let Some(hdr) = self.body.get(pos..pos.saturating_add(4)) else {
            self.pos = self.body.len();
            return Some(Err(NvInfoError::Truncated { valid_bytes: pos }));
        };
        let Some(fmt) = EiFmt::from_u8(hdr[0]) else {
            self.pos = self.body.len();
            return Some(Err(NvInfoError::UnknownFormat {
                valid_bytes: pos,
                format: hdr[0],
            }));
        };
        let attr = hdr[1];
        match fmt {
            EiFmt::Sval => {
                let len = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                let start = pos + 4;
                let Some(end) = start.checked_add(len).filter(|&e| e <= self.body.len()) else {
                    self.pos = self.body.len();
                    return Some(Err(NvInfoError::Truncated { valid_bytes: pos }));
                };
                self.pos = end;
                Some(Ok(RawEntry {
                    fmt,
                    attr,
                    payload: &self.body[start..end],
                }))
            }
            EiFmt::Nval | EiFmt::Bval | EiFmt::Hval => {
                self.pos = pos + 4;
                Some(Ok(RawEntry {
                    fmt,
                    attr,
                    payload: &hdr[2..4],
                }))
            }
        }
    }
}

/// Borrowed zero-allocation iterator over TLV records in `body`.
pub fn iter_raw(body: &[u8]) -> RawIter<'_> {
    RawIter { body, pos: 0 }
}

fn parse_stream(body: &[u8]) -> (Vec<Entry>, Option<NvInfoError>) {
    let mut entries = Vec::new();
    for item in iter_raw(body) {
        match item {
            Ok(raw) => entries.push(raw.to_owned()),
            Err(err) => return (entries, Some(err)),
        }
    }
    (entries, None)
}

/// Single-pass strict TLV parser. Rejects truncated records and unknown format bytes.
pub fn parse_strict(body: &[u8]) -> Result<Vec<Entry>, NvInfoError> {
    let (entries, err) = parse_stream(body);
    match err {
        Some(e) => Err(e),
        None => Ok(entries),
    }
}

/// Lenient TLV parser for read-only inspection; stops before the first malformed record.
pub fn parse(body: &[u8]) -> Vec<Entry> {
    parse_stream(body).0
}

/// Strict parser returning the count of valid prefix bytes on failure.
pub fn parse_exact(body: &[u8]) -> Result<Vec<Entry>, usize> {
    parse_strict(body).map_err(|err| match err {
        NvInfoError::Truncated { valid_bytes } | NvInfoError::UnknownFormat { valid_bytes, .. } => {
            valid_bytes
        }
        NvInfoError::PayloadTooLarge { .. } | NvInfoError::InvalidFixedPayload { .. } => 0,
    })
}

fn serialize_inner(entries: &[Entry], strict: bool) -> Result<Vec<u8>, NvInfoError> {
    let mut out = Vec::with_capacity(entries.len().saturating_mul(8));
    for e in entries {
        out.push(e.fmt as u8);
        out.push(e.attr);
        match e.fmt {
            EiFmt::Sval => {
                let len = match u16::try_from(e.payload.len()) {
                    Ok(n) => n,
                    Err(_) if strict => {
                        return Err(NvInfoError::PayloadTooLarge {
                            attr: e.attr,
                            len: e.payload.len(),
                        });
                    }
                    Err(_) => u16::MAX,
                };
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(&e.payload[..len as usize]);
            }
            EiFmt::Nval | EiFmt::Bval | EiFmt::Hval => {
                if strict && e.payload.len() > 2 {
                    return Err(NvInfoError::InvalidFixedPayload {
                        attr: e.attr,
                        fmt: e.fmt,
                        len: e.payload.len(),
                    });
                }
                let mut v = [0u8; 2];
                let copy_len = e.payload.len().min(2);
                v[..copy_len].copy_from_slice(&e.payload[..copy_len]);
                out.extend_from_slice(&v);
            }
        }
    }
    Ok(out)
}

/// Checked serializer: rejects `SVAL` payloads larger than `u16::MAX` (65,535 bytes)
/// and fixed-format payloads larger than 2 bytes.
pub fn try_serialize(entries: &[Entry]) -> Result<Vec<u8>, NvInfoError> {
    serialize_inner(entries, true)
}

/// Infallible compatibility serializer. Callers performing edits should use [`try_serialize`].
pub fn serialize(entries: &[Entry]) -> Vec<u8> {
    serialize_inner(entries, false).unwrap_or_default()
}

macro_rules! info_attributes {
    ($($(#[$doc:meta])* $name:ident = $code:literal),* $(,)?) => {
        pub mod attr {
            $($(#[$doc])* pub const $name: u8 = $code;)*
        }
        fn info_attr_name(code: u8) -> &'static str {
            match code {
                $($code => concat!("EIATTR_", stringify!($name)),)*
                _ => "EIATTR_UNKNOWN",
            }
        }
    };
}

info_attributes! {
    ERROR = 0x00,
    PAD = 0x01,
    IMAGE_SLOT = 0x02,
    JUMPTABLE_RELOCS = 0x03,
    CTAIDZ_USED = 0x04,
    MAX_THREADS = 0x05,
    IMAGE_OFFSET = 0x06,
    IMAGE_SIZE = 0x07,
    TEXTURE_NORMALIZED = 0x08,
    SAMPLER_INIT = 0x09,
    PARAM_CBANK = 0x0a,
    SMEM_PARAM_OFFSETS = 0x0b,
    CBANK_PARAM_OFFSETS = 0x0c,
    SYNC_STACK = 0x0d,
    TEXID_SAMPID_MAP = 0x0e,
    EXTERNS = 0x0f,
    REQNTID = 0x10,
    FRAME_SIZE = 0x11,
    MIN_STACK_SIZE = 0x12,
    SAMPLER_FORCE_UNNORMALIZED = 0x13,
    BINDLESS_IMAGE_OFFSETS = 0x14,
    BINDLESS_TEXTURE_BANK = 0x15,
    BINDLESS_SURFACE_BANK = 0x16,
    KPARAM_INFO = 0x17,
    SMEM_PARAM_SIZE = 0x18,
    CBANK_PARAM_SIZE = 0x19,
    QUERY_NUMATTRIB = 0x1a,
    MAXREG_COUNT = 0x1b,
    EXIT_INSTR_OFFSETS = 0x1c,
    S2RCTAID_INSTR_OFFSETS = 0x1d,
    CRS_STACK_SIZE = 0x1e,
    NEED_CNP_WRAPPER = 0x1f,
    NEED_CNP_PATCH = 0x20,
    EXPLICIT_CACHING = 0x21,
    ISTYPEP_USED = 0x22,
    MAX_STACK_SIZE = 0x23,
    SUQ_USED = 0x24,
    LD_CACHEMOD_INSTR_OFFSETS = 0x25,
    LOAD_CACHE_REQUEST = 0x26,
    ATOM_SYS_INSTR_OFFSETS = 0x27,
    COOP_GROUP_INSTR_OFFSETS = 0x28,
    COOP_GROUP_MASK_REGIDS = 0x29,
    SW1850030_WAR = 0x2a,
    WMMA_USED = 0x2b,
    HAS_PRE_V10_OBJECT = 0x2c,
    ATOMF16_EMUL_INSTR_OFFSETS = 0x2d,
    ATOM16_EMUL_INSTR_REG_MAP = 0x2e,
    REGCOUNT = 0x2f,
    SW2393858_WAR = 0x30,
    INT_WARP_WIDE_INSTR_OFFSETS = 0x31,
    SHARED_SCRATCH = 0x32,
    STATISTICS = 0x33,
    INDIRECT_BRANCH_TARGETS = 0x34,
    SW2861232_WAR = 0x35,
    SW_WAR = 0x36,
    CUDA_API_VERSION = 0x37,
    NUM_MBARRIERS = 0x38,
    MBARRIER_INSTR_OFFSETS = 0x39,
    COROUTINE_RESUME_ID_OFFSETS = 0x3a,
    SAM_REGION_STACK_SIZE = 0x3b,
    PER_REG_TARGET_PERF_STATS = 0x3c,
    CTA_PER_CLUSTER = 0x3d,
    EXPLICIT_CLUSTER = 0x3e,
    MAX_CLUSTER_RANK = 0x3f,
    INSTR_REG_MAP = 0x40,
    RESERVED_SMEM_USED = 0x41,
    UNUSED_LOAD_BYTE_OFFSET = 0x44,
    /// Packed parameter descriptor used for large parameter blocks (> 0x1100 bytes).
    KPARAM_INFO_V2 = 0x45,
    SYSCALL_OFFSETS = 0x46,
    VRC_CTA_INIT_COUNT = 0x4a,
    NUM_BARRIERS = 0x4c,
    AT_ENTRY_FRAGMENTS = 0x4f,
    SPARSE_MMA_MASK = 0x50,
    TCGEN05_1CTA_USED = 0x51,
    TCGEN05_2CTA_USED = 0x52,
    REG_RECONFIG = 0x54,
    ANNOTATIONS = 0x55,
    BLOCKS_ARE_CLUSTERS = 0x5b,
    MERCURY_ISA_VERSION = 0x5f,
    CLUSTER_LAUNCH_CONTROL_USED = 0x62,
    MIN_PER_CTA_MEMORY_SIZE = 0x64,
    IGNOREOOB_CP_ASYNC_BULK_INSTR_OFFSETS = 0x65,
    LANGUAGE = 0x66,
    GRID_ATTRIBUTES = 0x68,
    NVSAL_SW_WAR = 0x6b,
    /// Count followed by internal-function offsets; refused on code moves.
    INSTR_OFFSETS = 0x6c,
    PREEXIT_USED = 0x6d,
}

/// Symbolic name for `a` in `ns` (`"EIATTR_UNKNOWN"` / `"EICOMPAT_ATTR_UNKNOWN"` if unrecognized).
pub fn attr_name(ns: Namespace, a: u8) -> &'static str {
    match ns {
        Namespace::Compat => compat_attr_name(a),
        Namespace::Info => info_attr_name(a),
    }
}

fn compat_attr_name(a: u8) -> &'static str {
    match a {
        0x02 => "EICOMPAT_ATTR_ISA_CLASS",
        0x03 => "EICOMPAT_ATTR_INST_TENSORMAP_V1",
        0x04 => "EICOMPAT_ATTR_INST_TCGEN05_MMA_DEPRECATED",
        0x05 => "EICOMPAT_ATTR_INST_TCGEN05_MMA",
        0x06 => "EICOMPAT_ATTR_ENABLE_OPPORTUNISTIC_FINALIZATION",
        0x07 => "EICOMPAT_ATTR_MERCURY_ISA_MAJOR_MINOR_VERSION_V1",
        0x09 => "EICOMPAT_ATTR_CUDA_ACCELERATOR_TARGET",
        0x0b => "EICOMPAT_ATTR_CAN_FASTPATH_FINALIZE",
        0x0d => "EICOMPAT_ATTR_MERCURY_ISA_MAJOR_MINOR_VERSION_V2",
        _ => "EICOMPAT_ATTR_UNKNOWN",
    }
}

/// Layout of `.text` instruction offsets inside an `SVAL` attribute payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OffsetLayout {
    None,
    Strided { stride: usize, word: usize },
    IndirectBranchTargets,
}

/// Classify how `attr`'s payload encodes `.text` byte offsets.
pub fn offset_layout(a: u8) -> OffsetLayout {
    use attr::*;
    match a {
        EXIT_INSTR_OFFSETS
        | S2RCTAID_INSTR_OFFSETS
        | LD_CACHEMOD_INSTR_OFFSETS
        | ATOM_SYS_INSTR_OFFSETS
        | COOP_GROUP_INSTR_OFFSETS
        | ATOMF16_EMUL_INSTR_OFFSETS
        | INT_WARP_WIDE_INSTR_OFFSETS
        | COROUTINE_RESUME_ID_OFFSETS
        | SYSCALL_OFFSETS
        | IGNOREOOB_CP_ASYNC_BULK_INSTR_OFFSETS
        | JUMPTABLE_RELOCS => OffsetLayout::Strided { stride: 1, word: 0 },
        INSTR_REG_MAP => OffsetLayout::Strided { stride: 3, word: 0 },
        UNUSED_LOAD_BYTE_OFFSET | ATOM16_EMUL_INSTR_REG_MAP => {
            OffsetLayout::Strided { stride: 2, word: 0 }
        }
        ANNOTATIONS => OffsetLayout::Strided { stride: 2, word: 1 },
        MBARRIER_INSTR_OFFSETS => OffsetLayout::Strided { stride: 4, word: 0 },
        INDIRECT_BRANCH_TARGETS => OffsetLayout::IndirectBranchTargets,
        _ => OffsetLayout::None,
    }
}

/// Whether `attr` carries `.text` offsets that a code rewrite must remap.
pub fn is_instr_offset_list(a: u8) -> bool {
    !matches!(offset_layout(a), OffsetLayout::None)
}

/// Whether `(fmt, a)` is verified to carry no `.text` instruction offsets.
pub fn holds_no_code_offset(fmt: EiFmt, a: u8) -> bool {
    use attr::*;
    match fmt {
        EiFmt::Nval | EiFmt::Bval => true,
        EiFmt::Hval | EiFmt::Sval => matches!(
            a,
            MAX_THREADS
                | PARAM_CBANK
                | SMEM_PARAM_OFFSETS
                | CBANK_PARAM_OFFSETS
                | EXTERNS
                | REQNTID
                | FRAME_SIZE
                | MIN_STACK_SIZE
                | KPARAM_INFO
                | SMEM_PARAM_SIZE
                | CBANK_PARAM_SIZE
                | MAXREG_COUNT
                | CRS_STACK_SIZE
                | MAX_STACK_SIZE
                | COOP_GROUP_MASK_REGIDS
                | REGCOUNT
                | SW_WAR
                | CUDA_API_VERSION
                | NUM_MBARRIERS
                | CTA_PER_CLUSTER
                | MAX_CLUSTER_RANK
                | KPARAM_INFO_V2
                | AT_ENTRY_FRAGMENTS
                | SPARSE_MMA_MASK
                | MERCURY_ISA_VERSION
                | MIN_PER_CTA_MEMORY_SIZE
                | LANGUAGE
                | GRID_ATTRIBUTES
                | NVSAL_SW_WAR
        ),
    }
}

/// Whether `(fmt, a)` must refuse an edit that moves code (unknown offset layout).
pub fn refuses_move(fmt: EiFmt, a: u8) -> bool {
    !is_instr_offset_list(a) && !holds_no_code_offset(fmt, a)
}

/// Return a refusal explanation if any entry in `entries` blocks moving code.
pub fn code_move_refusal(entries: &[Entry]) -> Option<String> {
    let e = entries.iter().find(|e| refuses_move(e.fmt, e.attr))?;
    let name = attr_name(Namespace::Info, e.attr);
    Some(format!(
        "its .nv.info holds {name} ({:#04x}, {} bytes), an attribute that may list code offsets \
         and that the crate cannot rewrite, so the edit may not move code; change instructions in \
         place only",
        e.attr,
        e.payload.len()
    ))
}

/// One indirect-branch record in `EIATTR_INDIRECT_BRANCH_TARGETS`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndirectBranch {
    pub branch_offset: u32,
    /// Reserved word (observed as 0; preserved on round-trip).
    pub reserved: u32,
    pub targets: Vec<u32>,
}

fn read_u32_word(payload: &[u8], word_idx: usize) -> u32 {
    let off = word_idx * 4;
    u32::from_le_bytes([
        payload[off],
        payload[off + 1],
        payload[off + 2],
        payload[off + 3],
    ])
}

fn parse_indirect_branches_inner(
    payload: &[u8],
    strict: bool,
) -> Result<Vec<IndirectBranch>, String> {
    if strict && !payload.len().is_multiple_of(4) {
        return Err(format!(
            "an EIATTR_INDIRECT_BRANCH_TARGETS payload of {} bytes is not whole 32-bit words",
            payload.len()
        ));
    }
    let word_count = payload.len() / 4;
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < word_count {
        if word_count - i < 3 {
            if strict {
                return Err(format!(
                    "EIATTR_INDIRECT_BRANCH_TARGETS record {} is truncated: {} word(s) where a \
                     record header needs 3",
                    out.len(),
                    word_count - i
                ));
            }
            break;
        }
        let branch_offset = read_u32_word(payload, i);
        let reserved = read_u32_word(payload, i + 1);
        let n = read_u32_word(payload, i + 2) as usize;
        i += 3;
        if strict && n == 0 {
            return Err(format!(
                "EIATTR_INDIRECT_BRANCH_TARGETS record {} (branch {branch_offset:#x}) lists no \
                 targets",
                out.len()
            ));
        }
        if n > word_count - i {
            if strict {
                return Err(format!(
                    "EIATTR_INDIRECT_BRANCH_TARGETS record {} (branch {branch_offset:#x}) lists {n} \
                     targets but only {} word(s) remain",
                    out.len(),
                    word_count - i
                ));
            }
            break;
        }
        let targets = (i..i + n).map(|w| read_u32_word(payload, w)).collect();
        out.push(IndirectBranch {
            branch_offset,
            reserved,
            targets,
        });
        i += n;
    }
    Ok(out)
}

/// Lenient `EIATTR_INDIRECT_BRANCH_TARGETS` parser for read-only listings:
/// stops at truncated records instead of failing. Edits must use
/// [`try_parse_indirect_branch_targets`].
pub fn parse_indirect_branch_targets(payload: &[u8]) -> Vec<IndirectBranch> {
    parse_indirect_branches_inner(payload, false).unwrap_or_default()
}

/// Strict `EIATTR_INDIRECT_BRANCH_TARGETS` parser for edits: refuses trailing
/// non-word bytes, truncated headers, zero-target records, and count overruns.
pub fn try_parse_indirect_branch_targets(payload: &[u8]) -> Result<Vec<IndirectBranch>, String> {
    parse_indirect_branches_inner(payload, true)
}

/// Encode indirect-branch records back into an `EIATTR_INDIRECT_BRANCH_TARGETS` payload.
pub fn encode_indirect_branch_targets(branches: &[IndirectBranch]) -> Vec<u8> {
    let words: usize = branches
        .iter()
        .map(|b| 3usize.saturating_add(b.targets.len()))
        .sum();
    let mut out = Vec::with_capacity(words.saturating_mul(4));
    for b in branches {
        out.extend_from_slice(&b.branch_offset.to_le_bytes());
        out.extend_from_slice(&b.reserved.to_le_bytes());
        let count = u32::try_from(b.targets.len()).unwrap_or(u32::MAX);
        out.extend_from_slice(&count.to_le_bytes());
        for t in &b.targets {
            out.extend_from_slice(&t.to_le_bytes());
        }
    }
    out
}

fn read_kparam_header(payload: &[u8]) -> Option<(u32, u16, u16, u32)> {
    let b: &[u8; 12] = payload.get(..12)?.try_into().ok()?;
    let index = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let ordinal = u16::from_le_bytes([b[4], b[5]]);
    let offset = u16::from_le_bytes([b[6], b[7]]);
    let packed = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
    Some((index, ordinal, offset, packed))
}

/// Decoded 12-byte `EIATTR_KPARAM_INFO` record (`FORMAT.md` §4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KParamInfo {
    pub index: u32,
    pub ordinal: u16,
    pub offset: u16,
    pub log_alignment: u8,
    pub space: u8,
    pub cbank: u8,
    pub is_cbank: bool,
    pub size_bytes: u16,
}

impl KParamInfo {
    /// Decode a 12-byte `EIATTR_KPARAM_INFO` payload according to `FORMAT.md`:
    /// bits `[0,8)` log_alignment, `[8,12)` space, `[12,17)` cbank,
    /// bit `17` non-cbank flag (0 => constant bank), `[18,32)` size in bytes.
    pub fn parse(payload: &[u8]) -> Option<KParamInfo> {
        let (index, ordinal, offset, packed) = read_kparam_header(payload)?;
        Some(KParamInfo {
            index,
            ordinal,
            offset,
            log_alignment: (packed & 0xff) as u8,
            space: ((packed >> 8) & 0x0f) as u8,
            cbank: ((packed >> 12) & 0x1f) as u8,
            is_cbank: ((packed >> 17) & 1) == 0,
            size_bytes: ((packed >> 18) & 0x3fff) as u16,
        })
    }
}

/// Decoded 12-byte `EIATTR_KPARAM_INFO_V2` record (`FORMAT.md` §4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KParamInfoV2 {
    pub index: u32,
    pub ordinal: u16,
    pub offset: u16,
    pub size_bytes: u16,
    pub log_alignment: u8,
    pub space: u8,
    pub reserved_high: u8,
}

impl KParamInfoV2 {
    /// Decode an exact 12-byte `EIATTR_KPARAM_INFO_V2` payload according to `FORMAT.md`:
    /// bits `[0,16)` size, `[16,24)` log_alignment, `[24,28)` space, `[28,32)` reserved.
    pub fn parse(payload: &[u8]) -> Option<KParamInfoV2> {
        if payload.len() != 12 {
            return None;
        }
        let (index, ordinal, offset, packed) = read_kparam_header(payload)?;
        Some(KParamInfoV2 {
            index,
            ordinal,
            offset,
            size_bytes: (packed & 0xffff) as u16,
            log_alignment: ((packed >> 16) & 0xff) as u8,
            space: ((packed >> 24) & 0x0f) as u8,
            reserved_high: (packed >> 28) as u8,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iter_raw_matches_owned_parsers_and_halts_on_error() {
        let valid = [
            EiFmt::Nval as u8,
            attr::CTAIDZ_USED,
            0x00,
            0x00,
            EiFmt::Hval as u8,
            attr::MAX_THREADS,
            0x00,
            0x04,
            EiFmt::Sval as u8,
            attr::REGCOUNT,
            0x08,
            0x00,
            1,
            0,
            0,
            0,
            32,
            0,
            0,
            0,
        ];
        let raw_entries: Vec<Entry> = iter_raw(&valid)
            .map(|r| r.expect("valid stream").to_owned())
            .collect();
        assert_eq!(raw_entries, parse_strict(&valid).unwrap());
        assert_eq!(raw_entries, parse(&valid));

        let mut iter = iter_raw(&valid);
        assert_eq!(iter.next().unwrap().unwrap().h_value(), 0);
        let hval = iter.next().unwrap().unwrap();
        assert_eq!(hval.h_value(), 0x0400);
        let sval = iter.next().unwrap().unwrap();
        assert_eq!(sval.u32_word(0), Some(1));
        assert_eq!(sval.u32_word(1), Some(32));
        assert_eq!(sval.u32_word(2), None);
        assert_eq!(sval.u32_words().collect::<Vec<_>>(), vec![1, 32]);
        assert!(iter.next().is_none());

        let mut truncated = valid.to_vec();
        truncated.pop();
        let mut trunc_iter = iter_raw(&truncated);
        assert!(trunc_iter.next().unwrap().is_ok());
        assert!(trunc_iter.next().unwrap().is_ok());
        assert_eq!(
            trunc_iter.next().unwrap().unwrap_err(),
            NvInfoError::Truncated { valid_bytes: 8 }
        );
        assert!(trunc_iter.next().is_none());
        assert_eq!(parse(&truncated), raw_entries[..2]);
        assert_eq!(
            parse_strict(&truncated).unwrap_err(),
            NvInfoError::Truncated { valid_bytes: 8 }
        );

        let mut bad_fmt = valid[..8].to_vec();
        bad_fmt.extend_from_slice(&[0xff, 0x01, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00]);
        let mut bad_iter = iter_raw(&bad_fmt);
        assert!(bad_iter.next().unwrap().is_ok());
        assert!(bad_iter.next().unwrap().is_ok());
        assert_eq!(
            bad_iter.next().unwrap().unwrap_err(),
            NvInfoError::UnknownFormat {
                valid_bytes: 8,
                format: 0xff,
            }
        );
        assert!(bad_iter.next().is_none());
        assert_eq!(parse(&bad_fmt), raw_entries[..2]);
        assert_eq!(
            parse_strict(&bad_fmt).unwrap_err(),
            NvInfoError::UnknownFormat {
                valid_bytes: 8,
                format: 0xff,
            }
        );
    }
}
