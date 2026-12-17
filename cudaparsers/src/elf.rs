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
// Rewritten for CUDA Explorer in 2026. It takes over the ELF section and symbol lookup that
// the original cubin.rs did through goblin, as an ELF64 reader and byte-exact writer.

//! ELF64 reader and byte-exact writer tailored for CUDA cubins.
//!
//! Supports standard ELF64 headers, section headers, program headers, symbols,
//! `REL`/`RELA` relocation tables, and ELF extended section/program numbering
//! (`e_shnum == 0` -> `shdr[0].sh_size`, `e_shstrndx == SHN_XINDEX` ->
//! `shdr[0].sh_link`, `e_phnum == PN_XNUM` -> `shdr[0].sh_info`).

use std::borrow::Cow;
use std::fmt;

/// `e_machine` value for NVIDIA CUDA (`EM_CUDA`).
pub const EM_CUDA: u16 = 190;

// Generic ELF64 section types (`sh_type`).
pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_STRTAB: u32 = 3;
pub const SHT_RELA: u32 = 4;
pub const SHT_NOTE: u32 = 7;
pub const SHT_NOBITS: u32 = 8;
pub const SHT_REL: u32 = 9;

// CUDA processor-specific section types (`SHT_LOPROC` range).
pub const SHT_CUDA_INFO: u32 = 0x7000_0000;
pub const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
pub const SHT_CUDA_PROTOTYPE: u32 = 0x7000_0002;
pub const SHT_CUDA_RELOCINFO: u32 = 0x7000_0003;
pub const SHT_CUDA_COMPAT_INFO: u32 = 0x7000_0086;

// Section flags (`sh_flags`).
pub const SHF_WRITE: u64 = 0x1;
pub const SHF_ALLOC: u64 = 0x2;
pub const SHF_EXECINSTR: u64 = 0x4;
pub const SHF_INFO_LINK: u64 = 0x40;

// Special section/program numbering constants.
pub const SHN_UNDEF: u16 = 0;
pub const SHN_LORESERVE: u16 = 0xff00;
pub const SHN_XINDEX: u16 = 0xffff;
pub const PN_XNUM: u16 = 0xffff;

// Program header types (`p_type`).
pub const PT_LOAD: u32 = 1;
pub const PT_PHDR: u32 = 6;

// Symbol binding and type constants.
pub const STT_NOTYPE: u8 = 0;
pub const STT_OBJECT: u8 = 1;
pub const STT_FUNC: u8 = 2;
pub const STT_SECTION: u8 = 3;
pub const STB_LOCAL: u8 = 0;
pub const STB_GLOBAL: u8 = 1;

/// Maximum `sh_addralign` accepted during parsing (ELF allows powers of two;
/// capping guards layout arithmetic against multi-petabyte corrupt alignments).
pub const MAX_SECTION_ALIGN: u64 = 1 << 16;

/// Cap total copied section bytes in [`Elf::parse`] relative to the input size to prevent O(shnum * len) overlapping-section OOM.
pub const MAX_SECTION_AMPLIFICATION: u64 = 4;
/// Floor on total copied section bytes for tiny test ELFs with small overlays.
pub const MIN_SECTION_COPY_BUDGET: u64 = 4 * 1024 * 1024;
/// Maximum section headers accepted by [`Elf::parse`] regardless of `e_phnum`.
pub const MAX_SECTIONS: usize = 1_000_000;

/// The largest sections x segments product `Elf::parse` takes: what the 16-bit `e_shnum` and `e_phnum`
/// allowed before the extended counts.
pub const MAX_SECTIONS_TIMES_SEGMENTS: u64 = 0xffff * 0xffff;

/// Floor on the section indices [`Elf::parse`] lists in `seg_members` over all segments. The budget is
/// one index per input byte or this floor, whichever is larger. Each section header takes 64 bytes of
/// the file, so an ELF with at most 64 program headers can never reach it, while a crafted file whose
/// segments all cover all its empty sections would otherwise list sections x segments indices.
pub const MIN_SEGMENT_MEMBER_BUDGET: usize = 1 << 20;

const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
const EI_CLASS: usize = 4;
const EI_DATA: usize = 5;
const EI_ABIVERSION: usize = 8;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;

#[derive(Debug)]
pub enum Error {
    NotElf,
    Truncated(&'static str),
    Unsupported(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotElf => write!(f, "not an ELF file"),
            Error::Truncated(what) => write!(f, "truncated ELF: {what}"),
            Error::Unsupported(reason) => write!(f, "unsupported: {reason}"),
        }
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn at(data: &'a [u8], offset: usize, size: usize, what: &'static str) -> Result<Self> {
        let end = offset.checked_add(size).ok_or(Error::Truncated(what))?;
        let buf = data.get(offset..end).ok_or(Error::Truncated(what))?;
        Ok(Self { buf, pos: 0 })
    }

    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut arr = [0u8; N];
        if let Some(src) = self.buf.get(self.pos..self.pos + N) {
            arr.copy_from_slice(src);
        }
        self.pos += N;
        arr
    }

    fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take::<2>())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take::<4>())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take::<8>())
    }
    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take::<8>())
    }
}

struct Writer<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> Writer<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn put(&mut self, bytes: &[u8]) {
        if let Some(dst) = self.buf.get_mut(self.pos..self.pos + bytes.len()) {
            dst.copy_from_slice(bytes);
        }
        self.pos += bytes.len();
    }

    fn u8(&mut self, v: u8) {
        self.put(&[v]);
    }
    fn u16(&mut self, v: u16) {
        self.put(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.put(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.put(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.put(&v.to_le_bytes());
    }
}

/// 64-byte ELF64 file header (`Elf64_Ehdr`). `ident` preserves all 16 `e_ident`
/// bytes verbatim (including CUDA OS/ABI `0x41` and ABI version).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElfHeader {
    pub ident: [u8; 16],
    pub e_type: u16,
    pub e_machine: u16,
    pub e_version: u32,
    pub e_entry: u64,
    pub e_phoff: u64,
    pub e_shoff: u64,
    pub e_flags: u32,
    pub e_ehsize: u16,
    pub e_phentsize: u16,
    pub e_phnum: u16,
    pub e_shentsize: u16,
    pub e_shnum: u16,
    pub e_shstrndx: u16,
}

impl ElfHeader {
    pub const SIZE: usize = 64;

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < Self::SIZE {
            return Err(Error::Truncated("ehdr"));
        }
        if bytes[..4] != ELF_MAGIC {
            return Err(Error::NotElf);
        }
        if bytes[EI_CLASS] != ELFCLASS64 || bytes[EI_DATA] != ELFDATA2LSB {
            return Err(Error::Unsupported(format!(
                "expected ELF64 little-endian (EI_CLASS={}, EI_DATA={})",
                bytes[EI_CLASS], bytes[EI_DATA]
            )));
        }
        Self::parse_at(bytes, 0)
    }

    /// The header's fields at `offset`, with no check of the magic, the class or the byte
    /// order. The sm_75 suspension guard (`suspended.rs`) judges images that fail those checks.
    pub(crate) fn parse_at(bytes: &[u8], offset: usize) -> Result<Self> {
        let mut r = Reader::at(bytes, offset, Self::SIZE, "ehdr")?;
        Ok(Self {
            ident: r.take::<16>(),
            e_type: r.u16(),
            e_machine: r.u16(),
            e_version: r.u32(),
            e_entry: r.u64(),
            e_phoff: r.u64(),
            e_shoff: r.u64(),
            e_flags: r.u32(),
            e_ehsize: r.u16(),
            e_phentsize: r.u16(),
            e_phnum: r.u16(),
            e_shentsize: r.u16(),
            e_shnum: r.u16(),
            e_shstrndx: r.u16(),
        })
    }

    pub fn write(&self, out: &mut [u8]) {
        let mut w = Writer::new(out);
        w.put(&self.ident);
        w.u16(self.e_type);
        w.u16(self.e_machine);
        w.u32(self.e_version);
        w.u64(self.e_entry);
        w.u64(self.e_phoff);
        w.u64(self.e_shoff);
        w.u32(self.e_flags);
        w.u16(self.e_ehsize);
        w.u16(self.e_phentsize);
        w.u16(self.e_phnum);
        w.u16(self.e_shentsize);
        w.u16(self.e_shnum);
        w.u16(self.e_shstrndx);
    }

    /// SM architecture number encoded in `e_flags` (e.g. `90` for sm_90), as [`sm_from_e_flags`]
    /// reads it for this header's ELF ABI version.
    pub fn sm_arch(&self) -> u32 {
        sm_from_e_flags(self.ident[EI_ABIVERSION], self.e_flags)
    }

    /// This header's ELF ABI version, when it is the [`legacy_abi`] layout that CUDA 12 and older
    /// write, else None.
    pub fn legacy_abi_version(&self) -> Option<u8> {
        let abiver = self.ident[EI_ABIVERSION];
        legacy_abi(abiver).then_some(abiver)
    }

    /// Why rewrite and splice, compose (for the shell and for each source) and cluster-dims refuse
    /// this cubin, when its ELF ABI version is the [`legacy_abi`] layout. Before the reported case the SM of
    /// such a cubin was read from the wrong byte as a small number, which no SM gate passed and no
    /// table keyed by SM knew, and no CUDA 12 cubin has been checked through a path that changes
    /// its bytes, so each verb does what it did then, except that a refusal names the ABI version.
    /// Two more refuse with their own text: param-append for sm_100 or later (`param.rs`), and any
    /// change to or copy of a jump table (`jumptable.rs`). Dump, list, line-map, regcount,
    /// frame-grow, patch-words, a same-length apply that touches no indirect branch, and
    /// param-append below sm_100 read or change such a cubin as before. Three things differ from
    /// before on purpose: the sm_75 edit suspension (`suspended.rs`) now holds a CUDA 12 sm_75
    /// cubin; a dump records the true SM, so `apply` asks for a re-dump of a folder that an older
    /// binary dumped from a CUDA 12 cubin; and a whole-cubin replacement of a CUDA 12 fatbin member
    /// is accepted, because the replacement's SM now reads as the member's.
    pub fn legacy_abi_refusal(&self) -> Option<String> {
        self.legacy_abi_version().map(|abiver| {
            format!(
                "the cubin's ELF ABI version is {abiver}, which CUDA 12 and older write; such \
                 cubins are read but not rewritten (#6444)"
            )
        })
    }
}

/// Whether `e_ident[EI_ABIVERSION]` is the layout CUDA 12 and older write, 1 to 7, with the SM in
/// `e_flags` bits 0..7. CUDA 13 writes 8 and up, and synthetic headers 0, with the SM in bits
/// 8..15. Its twin is `sm_from_e_flags` in ffi/src/elf64.rs, and the two change together, as does
/// the Python reader `rsi_core.edit_suspension.cubin_sm`.
pub fn legacy_abi(abiver: u8) -> bool {
    (1..=7).contains(&abiver)
}

/// The SM architecture number in `e_flags`, given `e_ident[EI_ABIVERSION]` ([`legacy_abi`]).
pub fn sm_from_e_flags(abiver: u8, e_flags: u32) -> u32 {
    if legacy_abi(abiver) {
        e_flags & 0xff
    } else {
        (e_flags >> 8) & 0xff
    }
}

/// 64-byte ELF64 section header (`Elf64_Shdr`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionHeader {
    pub sh_name: u32,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub sh_addr: u64,
    pub sh_offset: u64,
    pub sh_size: u64,
    pub sh_link: u32,
    pub sh_info: u32,
    pub sh_addralign: u64,
    pub sh_entsize: u64,
}

impl SectionHeader {
    pub const SIZE: usize = 64;

    pub fn parse(bytes: &[u8], offset: usize) -> Result<Self> {
        let mut r = Reader::at(bytes, offset, Self::SIZE, "shdr")?;
        Ok(Self {
            sh_name: r.u32(),
            sh_type: r.u32(),
            sh_flags: r.u64(),
            sh_addr: r.u64(),
            sh_offset: r.u64(),
            sh_size: r.u64(),
            sh_link: r.u32(),
            sh_info: r.u32(),
            sh_addralign: r.u64(),
            sh_entsize: r.u64(),
        })
    }

    pub fn write(&self, out: &mut [u8]) {
        let mut w = Writer::new(out);
        w.u32(self.sh_name);
        w.u32(self.sh_type);
        w.u64(self.sh_flags);
        w.u64(self.sh_addr);
        w.u64(self.sh_offset);
        w.u64(self.sh_size);
        w.u32(self.sh_link);
        w.u32(self.sh_info);
        w.u64(self.sh_addralign);
        w.u64(self.sh_entsize);
    }

    pub fn is_nobits(&self) -> bool {
        self.sh_type == SHT_NOBITS
    }
}

/// 56-byte ELF64 program header (`Elf64_Phdr`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub p_type: u32,
    pub p_flags: u32,
    pub p_offset: u64,
    pub p_vaddr: u64,
    pub p_paddr: u64,
    pub p_filesz: u64,
    pub p_memsz: u64,
    pub p_align: u64,
}

impl Segment {
    pub const SIZE: usize = 56;

    pub fn parse(bytes: &[u8], offset: usize) -> Result<Self> {
        let mut r = Reader::at(bytes, offset, Self::SIZE, "phdr")?;
        Ok(Self {
            p_type: r.u32(),
            p_flags: r.u32(),
            p_offset: r.u64(),
            p_vaddr: r.u64(),
            p_paddr: r.u64(),
            p_filesz: r.u64(),
            p_memsz: r.u64(),
            p_align: r.u64(),
        })
    }

    pub fn write(&self, out: &mut [u8]) {
        let mut w = Writer::new(out);
        w.u32(self.p_type);
        w.u32(self.p_flags);
        w.u64(self.p_offset);
        w.u64(self.p_vaddr);
        w.u64(self.p_paddr);
        w.u64(self.p_filesz);
        w.u64(self.p_memsz);
        w.u64(self.p_align);
    }
}

/// Owned ELF section: header plus raw body bytes (empty for `SHT_NOBITS`/`SHT_NULL`).
#[derive(Clone, Debug)]
pub struct Section {
    pub header: SectionHeader,
    pub data: Vec<u8>,
    /// Original `sh_size` at parse time (0 for sections added programmatically).
    pub orig_size: u64,
}

impl Section {
    pub fn sh_type(&self) -> u32 {
        self.header.sh_type
    }
}

/// 24-byte ELF64 symbol table entry (`Elf64_Sym`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Symbol {
    pub st_name: u32,
    pub st_info: u8,
    pub st_other: u8,
    pub st_shndx: u16,
    pub st_value: u64,
    pub st_size: u64,
}

impl Symbol {
    pub const SIZE: usize = 24;

    pub fn parse(bytes: &[u8], offset: usize) -> Result<Self> {
        let mut r = Reader::at(bytes, offset, Self::SIZE, "sym")?;
        Ok(Self {
            st_name: r.u32(),
            st_info: r.u8(),
            st_other: r.u8(),
            st_shndx: r.u16(),
            st_value: r.u64(),
            st_size: r.u64(),
        })
    }

    pub fn write(&self, out: &mut [u8]) {
        let mut w = Writer::new(out);
        w.u32(self.st_name);
        w.u8(self.st_info);
        w.u8(self.st_other);
        w.u16(self.st_shndx);
        w.u64(self.st_value);
        w.u64(self.st_size);
    }

    pub fn bind(&self) -> u8 {
        self.st_info >> 4
    }

    pub fn sym_type(&self) -> u8 {
        self.st_info & 0xf
    }

    pub fn set_info(bind: u8, typ: u8) -> u8 {
        (bind << 4) | (typ & 0xf)
    }
}

/// 16-byte ELF64 relocation without explicit addend (`Elf64_Rel`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rel {
    pub r_offset: u64,
    pub r_sym: u32,
    pub r_type: u32,
}

impl Rel {
    pub const SIZE: usize = 16;

    pub fn parse(bytes: &[u8], offset: usize) -> Result<Self> {
        let mut r = Reader::at(bytes, offset, Self::SIZE, "rel")?;
        let r_offset = r.u64();
        let r_info = r.u64();
        Ok(Self {
            r_offset,
            r_sym: (r_info >> 32) as u32,
            r_type: (r_info & 0xffff_ffff) as u32,
        })
    }

    pub fn write(&self, out: &mut [u8]) {
        let mut w = Writer::new(out);
        w.u64(self.r_offset);
        w.u64((u64::from(self.r_sym) << 32) | u64::from(self.r_type));
    }
}

/// 24-byte ELF64 relocation with explicit addend (`Elf64_Rela`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rela {
    pub r_offset: u64,
    pub r_sym: u32,
    pub r_type: u32,
    pub r_addend: i64,
}

/// The address a RELA record points at, `S + A`. ELF computes it modulo 2^64, so a symbol value
/// and an addend that wrap still name a real target, and the editors re-aim that target.
pub(crate) fn rela_target(st_value: u64, addend: i64) -> i64 {
    (st_value as i64).wrapping_add(addend)
}

/// The addend that makes `S + A` equal `target` for a symbol at `st_value`, modulo 2^64.
pub(crate) fn rela_addend(target: i64, st_value: u64) -> i64 {
    target.wrapping_sub(st_value as i64)
}

impl Rela {
    pub const SIZE: usize = 24;

    pub fn parse(bytes: &[u8], offset: usize) -> Result<Self> {
        let mut r = Reader::at(bytes, offset, Self::SIZE, "rela")?;
        let rel = Rel::parse(r.buf, 0)?;
        r.pos = Rel::SIZE;
        Ok(Self {
            r_offset: rel.r_offset,
            r_sym: rel.r_sym,
            r_type: rel.r_type,
            r_addend: r.i64(),
        })
    }

    pub fn write(&self, out: &mut [u8]) {
        Rel {
            r_offset: self.r_offset,
            r_sym: self.r_sym,
            r_type: self.r_type,
        }
        .write(out);
        let mut w = Writer::new(out);
        w.pos = Rel::SIZE;
        w.i64(self.r_addend);
    }
}

/// Lightweight zero-copy view of an ELF64's file and section headers.
pub struct ScannedElf<'a> {
    pub header: ElfHeader,
    pub shdrs: Vec<SectionHeader>,
    pub shstrndx: Option<usize>,
    data: &'a [u8],
}

impl<'a> ScannedElf<'a> {
    /// Zero-copy section slice (`&[]` for `SHT_NULL` / `SHT_NOBITS`).
    pub fn section_data(&self, idx: usize) -> Result<&'a [u8]> {
        let sh = self.shdrs.get(idx).ok_or(Error::Truncated("shdr index"))?;
        section_slice(self.data, sh)
    }

    /// Section name resolved from `.shstrtab` (zero-allocation when valid UTF-8).
    pub fn section_name(&self, idx: usize) -> Cow<'a, str> {
        let Some(sh) = self.shdrs.get(idx) else {
            return Cow::Borrowed("");
        };
        let Some(strtab) = self.shstrndx.and_then(|i| self.section_data(i).ok()) else {
            return Cow::Borrowed("");
        };
        strtab_cow(strtab, sh.sh_name)
    }

    /// Index of the first section named `name`, if any. Each name is compared in place, reading
    /// at most `name.len() + 1` bytes of `.shstrtab`, so the search stays linear in the section
    /// count even when a crafted table holds no NUL.
    pub fn find_section(&self, name: &str) -> Option<usize> {
        let Some(strtab) = self.shstrndx.and_then(|i| self.section_data(i).ok()) else {
            // every section's name reads as "" without a name table
            return (name.is_empty() && !self.shdrs.is_empty()).then_some(0);
        };
        let want = name.as_bytes();
        (0..self.shdrs.len()).find(|&i| {
            let Some(tail) = usize::try_from(self.shdrs[i].sh_name).ok().and_then(|s| strtab.get(s..))
            else {
                return want.is_empty();
            };
            tail.starts_with(want) && tail.get(want.len()).is_none_or(|&b| b == 0)
        })
    }
}

fn section_slice<'a>(data: &'a [u8], sh: &SectionHeader) -> Result<&'a [u8]> {
    if sh.sh_type == SHT_NOBITS || sh.sh_type == SHT_NULL {
        return Ok(&[]);
    }
    let start = usize::try_from(sh.sh_offset).map_err(|_| Error::Truncated("section offset"))?;
    let size = usize::try_from(sh.sh_size).map_err(|_| Error::Truncated("section size"))?;
    let end = start
        .checked_add(size)
        .ok_or(Error::Truncated("section body"))?;
    data.get(start..end).ok_or(Error::Truncated("section body"))
}

fn strtab_bytes(strtab: &[u8], off: u32) -> &[u8] {
    let Ok(start) = usize::try_from(off) else {
        return &[];
    };
    let Some(tail) = strtab.get(start..) else {
        return &[];
    };
    let len = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    &tail[..len]
}

fn strtab_cow(strtab: &[u8], off: u32) -> Cow<'_, str> {
    String::from_utf8_lossy(strtab_bytes(strtab, off))
}

fn resolve_shstrndx(e_shstrndx: u16, sh0_link: Option<u32>, count: usize) -> Option<usize> {
    let idx = match e_shstrndx {
        SHN_UNDEF => return None,
        SHN_XINDEX => usize::try_from(sh0_link?).ok()?,
        other => usize::from(other),
    };
    (idx < count).then_some(idx)
}

/// Complete, modifiable ELF64 model for CUDA cubins.
#[derive(Clone, Debug)]
pub struct Elf {
    pub header: ElfHeader,
    pub sections: Vec<Section>,
    pub segments: Vec<Segment>,
    /// Parse-time section indices per segment (`None` tracks `PT_PHDR` / `e_phoff`).
    pub seg_members: Vec<Option<Vec<usize>>>,
}

/// The sections each segment covers (`None` for `PT_PHDR` / the program header table). Segment fields
/// are not validated, so every section may sit in every segment: refuse once more than `max_entries`
/// indices would be listed in all, before they are allocated.
fn compute_seg_members(
    header: &ElfHeader,
    sections: &[Section],
    segments: &[Segment],
    max_entries: usize,
) -> Result<Vec<Option<Vec<usize>>>> {
    let orig_phoff = header.e_phoff;
    let mut entries = 0usize;
    let mut all = Vec::with_capacity(segments.len());
    for seg in segments {
        if seg.p_type == PT_PHDR || seg.p_offset == orig_phoff {
            all.push(None);
            continue;
        }
        let lo = seg.p_offset;
        let file_hi = seg.p_offset.saturating_add(seg.p_filesz);
        let mem_hi = seg.p_offset.saturating_add(seg.p_memsz);
        let lo1 = lo.saturating_add(1);
        let mut members = Vec::new();
        for (i, sec) in sections.iter().enumerate() {
            let h = &sec.header;
            if h.sh_type == SHT_NULL {
                continue;
            }
            let included = if h.is_nobits() {
                h.sh_offset >= lo && h.sh_offset < mem_hi.max(lo1)
            } else {
                h.sh_offset >= lo
                    && h.sh_offset.saturating_add(h.sh_size) <= file_hi
                    && h.sh_offset < file_hi.max(lo1)
            };
            if included {
                entries += 1;
                if entries > max_entries {
                    return Err(Error::Unsupported(format!(
                        "segment membership lists more than {max_entries} section indices"
                    )));
                }
                members.push(i);
            }
        }
        all.push(Some(members));
    }
    Ok(all)
}

fn decode_table<T>(
    data: &[u8],
    stride: usize,
    parse: impl Fn(&[u8], usize) -> Result<T>,
) -> Vec<T> {
    (0..data.len() / stride)
        .filter_map(|i| parse(data, i * stride).ok())
        .collect()
}

impl Elf {
    /// Scan file and section headers without copying section bodies.
    pub fn scan_headers(data: &[u8]) -> Result<ScannedElf<'_>> {
        let header = ElfHeader::parse(data)?;
        if usize::from(header.e_shentsize) != SectionHeader::SIZE {
            return Err(Error::Unsupported(format!(
                "unexpected e_shentsize {}",
                header.e_shentsize
            )));
        }

        let shoff = usize::try_from(header.e_shoff).map_err(|_| Error::Truncated("shoff"))?;
        let shnum = if header.e_shnum != 0 {
            usize::from(header.e_shnum)
        } else if header.e_shoff == 0 {
            0
        } else {
            let sh0 = SectionHeader::parse(data, shoff)?;
            usize::try_from(sh0.sh_size).map_err(|_| Error::Truncated("extended shnum"))?
        };

        let table_bytes = shnum
            .checked_mul(SectionHeader::SIZE)
            .ok_or(Error::Truncated("shdr table"))?;
        let table_end = shoff
            .checked_add(table_bytes)
            .ok_or(Error::Truncated("shdr table"))?;
        if table_end > data.len() {
            return Err(Error::Truncated("shdr table"));
        }

        let mut shdrs = Vec::with_capacity(shnum);
        for i in 0..shnum {
            let entry_off = i
                .checked_mul(SectionHeader::SIZE)
                .ok_or(Error::Truncated("shdr offset"))?;
            let off = shoff
                .checked_add(entry_off)
                .ok_or(Error::Truncated("shdr offset"))?;
            let sh = SectionHeader::parse(data, off)?;
            let align = sh.sh_addralign;
            if align > MAX_SECTION_ALIGN || (align != 0 && !align.is_power_of_two()) {
                return Err(Error::Unsupported(format!(
                    "section {i}: sh_addralign {align:#x} is not 0 or a power of two <= {MAX_SECTION_ALIGN:#x}"
                )));
            }
            // Validate file-resident section bounds eagerly so malformed headers fail closed.
            let _ = section_slice(data, &sh)?;
            shdrs.push(sh);
        }

        let sh0_link = shdrs.first().map(|s| s.sh_link);
        let shstrndx = resolve_shstrndx(header.e_shstrndx, sh0_link, shdrs.len());
        Ok(ScannedElf {
            header,
            shdrs,
            shstrndx,
            data,
        })
    }

    /// Scan headers with the full DoS and program-header bounds enforced by [`Elf::parse`],
    /// without allocating or copying section bodies. The one bound left to `Elf::parse` is
    /// [`MIN_SEGMENT_MEMBER_BUDGET`]'s, because only `Elf::parse` lists segment members.
    pub fn scan_headers_strict(data: &[u8]) -> Result<ScannedElf<'_>> {
        let scan = Self::scan_headers(data)?;
        if scan.shdrs.len() > MAX_SECTIONS {
            return Err(Error::Unsupported(format!(
                "{} sections exceeds limit {MAX_SECTIONS}",
                scan.shdrs.len()
            )));
        }

        let max_copy = (data.len() as u64)
            .saturating_mul(MAX_SECTION_AMPLIFICATION)
            .max(MIN_SECTION_COPY_BUDGET);
        let mut total_bytes = 0u64;
        for sh in &scan.shdrs {
            if sh.sh_type != SHT_NOBITS && sh.sh_type != SHT_NULL {
                total_bytes = total_bytes.saturating_add(sh.sh_size);
                if total_bytes > max_copy {
                    return Err(Error::Unsupported(format!(
                        "overlapping section bytes ({total_bytes}) exceed {max_copy}-byte limit"
                    )));
                }
            }
        }

        let header = &scan.header;
        let phnum = if header.e_phnum == PN_XNUM {
            let sh0 = scan
                .shdrs
                .first()
                .ok_or(Error::Truncated("extended phnum without section 0"))?;
            usize::try_from(sh0.sh_info).map_err(|_| Error::Truncated("extended phnum"))?
        } else {
            usize::from(header.e_phnum)
        };
        // Segment membership in `Elf::parse` costs sections x segments; keep extended counts within
        // the original 16-bit product bound.
        if (scan.shdrs.len() as u64).saturating_mul(phnum as u64) > MAX_SECTIONS_TIMES_SEGMENTS {
            return Err(Error::Unsupported(format!(
                "{} sections x {phnum} segments is more than this parser takes",
                scan.shdrs.len()
            )));
        }
        if phnum > 0 {
            if usize::from(header.e_phentsize) != Segment::SIZE {
                return Err(Error::Unsupported(format!(
                    "unexpected e_phentsize {}",
                    header.e_phentsize
                )));
            }
            let phoff = usize::try_from(header.e_phoff).map_err(|_| Error::Truncated("phoff"))?;
            let ph_bytes = phnum
                .checked_mul(Segment::SIZE)
                .ok_or(Error::Truncated("phdr table"))?;
            let ph_end = phoff
                .checked_add(ph_bytes)
                .ok_or(Error::Truncated("phdr table"))?;
            if ph_end > data.len() {
                return Err(Error::Truncated("phdr table"));
            }
        }
        Ok(scan)
    }

    /// Parse a full ELF64 image into an owned, byte-exact round-trippable model.
    pub fn parse(data: &[u8]) -> Result<Elf> {
        let scan = Self::scan_headers_strict(data)?;
        let header = scan.header;
        let mut sections = Vec::with_capacity(scan.shdrs.len());
        for sh in scan.shdrs {
            let slice = section_slice(data, &sh)?;
            let orig_size = sh.sh_size;
            sections.push(Section {
                header: sh,
                data: slice.to_vec(),
                orig_size,
            });
        }

        let phnum = if header.e_phnum == PN_XNUM {
            usize::try_from(sections[0].header.sh_info)
                .map_err(|_| Error::Truncated("extended phnum"))?
        } else {
            usize::from(header.e_phnum)
        };

        let mut segments = Vec::new();
        if phnum > 0 {
            let phoff = usize::try_from(header.e_phoff).map_err(|_| Error::Truncated("phoff"))?;
            segments.reserve_exact(phnum);
            for i in 0..phnum {
                let off = phoff + i * Segment::SIZE;
                segments.push(Segment::parse(data, off)?);
            }
        }

        let member_budget = data.len().max(MIN_SEGMENT_MEMBER_BUDGET);
        let seg_members = compute_seg_members(&header, &sections, &segments, member_budget)?;
        Ok(Elf {
            header,
            sections,
            segments,
            seg_members,
        })
    }

    /// Declared section count, resolving `e_shnum == 0` via `section[0].sh_size`.
    pub fn section_count(&self) -> usize {
        if self.header.e_shnum != 0 {
            usize::from(self.header.e_shnum)
        } else if self.header.e_shoff == 0 {
            0
        } else {
            self.sections
                .first()
                .and_then(|s| usize::try_from(s.header.sh_size).ok())
                .unwrap_or(0)
        }
    }

    /// Declared program-header count, resolving `e_phnum == PN_XNUM` via `section[0].sh_info`.
    pub fn segment_count(&self) -> usize {
        if self.header.e_phnum == PN_XNUM {
            self.sections
                .first()
                .and_then(|s| usize::try_from(s.header.sh_info).ok())
                .unwrap_or(0)
        } else {
            usize::from(self.header.e_phnum)
        }
    }

    /// Resolved `.shstrtab` index, handling `SHN_UNDEF` and `SHN_XINDEX`.
    pub fn shstrndx(&self) -> Option<usize> {
        let sh0_link = self.sections.first().map(|s| s.header.sh_link);
        resolve_shstrndx(self.header.e_shstrndx, sh0_link, self.sections.len())
    }

    /// Recompute segment membership from current headers (fallback for hand-built ELFs). A model in
    /// memory has no input length to bound it by, so this takes no budget and cannot fail.
    pub fn recompute_seg_members(&self) -> Vec<Option<Vec<usize>>> {
        compute_seg_members(&self.header, &self.sections, &self.segments, usize::MAX)
            .unwrap_or_default()
    }

    /// Serialized extent covering headers, header tables, and file-resident sections.
    pub fn file_len(&self) -> u64 {
        let mut end = ElfHeader::SIZE as u64;
        if !self.segments.is_empty() {
            let ph_bytes = (self.segments.len() as u64).saturating_mul(Segment::SIZE as u64);
            end = end.max(self.header.e_phoff.saturating_add(ph_bytes));
        }
        if !self.sections.is_empty() {
            let sh_bytes =
                (self.sections.len() as u64).saturating_mul(SectionHeader::SIZE as u64);
            end = end.max(self.header.e_shoff.saturating_add(sh_bytes));
        }
        for s in &self.sections {
            if s.header.sh_type != SHT_NULL && !s.header.is_nobits() {
                end = end.max(s.header.sh_offset.saturating_add(s.data.len() as u64));
            }
        }
        end
    }

    /// Serialize the ELF64 image with zero-filled alignment/slack gaps, failing on overflow or out-of-bounds writes.
    pub fn try_to_bytes(&self) -> Result<Vec<u8>> {
        let mut end = ElfHeader::SIZE as u64;
        if !self.segments.is_empty() {
            let ph_bytes = (self.segments.len() as u64)
                .checked_mul(Segment::SIZE as u64)
                .ok_or_else(|| Error::Unsupported("serialized ELF size overflows u64".into()))?;
            let ph_end = self
                .header
                .e_phoff
                .checked_add(ph_bytes)
                .ok_or_else(|| Error::Unsupported("serialized ELF size overflows u64".into()))?;
            end = end.max(ph_end);
        }
        if !self.sections.is_empty() {
            let sh_bytes = (self.sections.len() as u64)
                .checked_mul(SectionHeader::SIZE as u64)
                .ok_or_else(|| Error::Unsupported("serialized ELF size overflows u64".into()))?;
            let sh_end = self
                .header
                .e_shoff
                .checked_add(sh_bytes)
                .ok_or_else(|| Error::Unsupported("serialized ELF size overflows u64".into()))?;
            end = end.max(sh_end);
        }
        for s in &self.sections {
            if s.header.sh_type != SHT_NULL && !s.header.is_nobits() {
                let sec_end = s
                    .header
                    .sh_offset
                    .checked_add(s.data.len() as u64)
                    .ok_or_else(|| Error::Unsupported("serialized ELF size overflows u64".into()))?;
                end = end.max(sec_end);
            }
        }
        let total = usize::try_from(end)
            .map_err(|_| Error::Unsupported("serialized ELF size overflows usize".into()))?;
        // Ask first, so a size the allocator refuses is an error rather than an abort; then take zeroed
        // memory with vec! as main did, which leaves alignment gaps as untouched pages instead of
        // writing every byte of a crafted layout's gigabytes.
        Vec::<u8>::new()
            .try_reserve_exact(total)
            .map_err(|_| Error::Unsupported("serialized ELF buffer allocation failed".into()))?;
        let mut buf = vec![0u8; total];
        let mut checked = |offset: u64, len: usize, what: &'static str, f: &mut dyn FnMut(&mut [u8])| -> Result<()> {
            let start = usize::try_from(offset).map_err(|_| Error::Truncated(what))?;
            let end = start.checked_add(len).ok_or(Error::Truncated(what))?;
            let dst = buf.get_mut(start..end).ok_or(Error::Truncated(what))?;
            f(dst);
            Ok(())
        };
        checked(0, ElfHeader::SIZE, "ehdr write", &mut |dst| self.header.write(dst))?;

        for (i, seg) in self.segments.iter().enumerate() {
            let off = self
                .header
                .e_phoff
                .checked_add((i as u64).checked_mul(Segment::SIZE as u64).ok_or(Error::Truncated("phdr write"))?)
                .ok_or(Error::Truncated("phdr write"))?;
            checked(off, Segment::SIZE, "phdr write", &mut |dst| seg.write(dst))?;
        }
        for (i, sec) in self.sections.iter().enumerate() {
            let off = self
                .header
                .e_shoff
                .checked_add((i as u64).checked_mul(SectionHeader::SIZE as u64).ok_or(Error::Truncated("shdr write"))?)
                .ok_or(Error::Truncated("shdr write"))?;
            checked(off, SectionHeader::SIZE, "shdr write", &mut |dst| sec.header.write(dst))?;
        }
        for sec in &self.sections {
            if sec.header.sh_type != SHT_NULL && !sec.header.is_nobits() && !sec.data.is_empty() {
                checked(sec.header.sh_offset, sec.data.len(), "section write", &mut |dst| {
                    dst.copy_from_slice(&sec.data)
                })?;
            }
        }
        Ok(buf)
    }

    /// Serialize the ELF64 image with zero-filled alignment/slack gaps. Panics when the layout
    /// cannot be serialized (as main's allocation aborted), never returning a short image;
    /// writers use [`Elf::try_to_bytes`].
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes()
            .unwrap_or_else(|e| panic!("the ELF image cannot be serialized: {e}"))
    }

    /// The `.shstrtab` section, if `e_shstrndx` (or `SHN_XINDEX`) resolves in range.
    pub fn shstrtab(&self) -> Option<&Section> {
        self.shstrndx().and_then(|i| self.sections.get(i))
    }

    /// Section name read from `.shstrtab` as it is now, borrowed when it is UTF-8 and lossy otherwise, so
    /// a name with other bytes keeps its prefix (`""` when out of range).
    pub fn section_name_str(&self, idx: usize) -> Cow<'_, str> {
        let (Some(sec), Some(shstr)) = (self.sections.get(idx), self.shstrtab()) else {
            return Cow::Borrowed("");
        };
        strtab_cow(&shstr.data, sec.header.sh_name)
    }

    /// Section name's raw bytes up to its NUL in `.shstrtab` as it is now (empty when out of range).
    pub fn section_name_bytes(&self, idx: usize) -> &[u8] {
        let (Some(sec), Some(shstr)) = (self.sections.get(idx), self.shstrtab()) else {
            return &[];
        };
        strtab_bytes(&shstr.data, sec.header.sh_name)
    }

    /// Section name as an owned `String` (`""` when out of range).
    pub fn section_name(&self, idx: usize) -> String {
        self.section_name_str(idx).into_owned()
    }

    /// First section whose name equals `name`. It reads the current headers and `.shstrtab` on every call,
    /// so it is right after any change made through the public fields. Each name is compared in place,
    /// reading at most `name.len() + 1` bytes, so a name table without a NUL costs no more than a real one.
    pub fn find_section(&self, name: &str) -> Option<usize> {
        let shstr = self.shstrtab()?;
        if name.contains('\u{FFFD}') {
            // a name read lossily from a table that is not UTF-8 matches only through the same decoding
            return self
                .sections
                .iter()
                .position(|sec| strtab_cow(&shstr.data, sec.header.sh_name) == name);
        }
        let want = name.as_bytes();
        self.sections.iter().position(|sec| {
            let tail = usize::try_from(sec.header.sh_name)
                .ok()
                .and_then(|s| shstr.data.get(s..))
                .unwrap_or(&[]);
            tail.starts_with(want) && tail.get(want.len()).is_none_or(|&b| b == 0)
        })
    }

    /// Index of the `.symtab` section, if present.
    pub fn symtab_index(&self) -> Option<usize> {
        self.sections
            .iter()
            .position(|s| s.header.sh_type == SHT_SYMTAB)
    }

    /// Decode a single symbol by index in `.symtab`.
    pub fn symbol(&self, idx: usize) -> Option<Symbol> {
        let si = self.symtab_index()?;
        let data = &self.sections.get(si)?.data;
        let off = idx.checked_mul(Symbol::SIZE)?;
        Symbol::parse(data, off).ok()
    }

    /// Decode all symbols in `.symtab`.
    pub fn symbols(&self) -> Vec<Symbol> {
        let Some(si) = self.symtab_index() else {
            return Vec::new();
        };
        decode_table(&self.sections[si].data, Symbol::SIZE, Symbol::parse)
    }

    /// Resolve a symbol's name from `.symtab`'s linked string table (`sh_link`).
    pub fn symbol_name(&self, sym: &Symbol) -> String {
        let Some(si) = self.symtab_index() else {
            return String::new();
        };
        let Ok(strtab_idx) = usize::try_from(self.sections[si].header.sh_link) else {
            return String::new();
        };
        let Some(strtab) = self.sections.get(strtab_idx) else {
            return String::new();
        };
        strtab_cow(&strtab.data, sym.st_name).into_owned()
    }

    /// Decode all `SHT_RELA` entries in `section_idx`.
    pub fn relas(&self, section_idx: usize) -> Vec<Rela> {
        match self.sections.get(section_idx) {
            Some(s) if s.header.sh_type == SHT_RELA => {
                decode_table(&s.data, Rela::SIZE, Rela::parse)
            }
            _ => Vec::new(),
        }
    }

    /// Decode all `SHT_REL` entries in `section_idx`.
    pub fn rels(&self, section_idx: usize) -> Vec<Rel> {
        match self.sections.get(section_idx) {
            Some(s) if s.header.sh_type == SHT_REL => {
                decode_table(&s.data, Rel::SIZE, Rel::parse)
            }
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_elf64_le_and_parses_extended_numbering() {
        let mut buf = vec![0u8; ElfHeader::SIZE];
        buf[..4].copy_from_slice(&ELF_MAGIC);
        buf[EI_CLASS] = 1; // ELFCLASS32
        buf[EI_DATA] = ELFDATA2LSB;
        assert!(matches!(Elf::parse(&buf), Err(Error::Unsupported(_))));

        buf[EI_CLASS] = ELFCLASS64;
        buf[EI_DATA] = 2; // ELFDATA2MSB
        assert!(matches!(Elf::parse(&buf), Err(Error::Unsupported(_))));

        // Extended section count (e_shnum == 0 -> shdr[0].sh_size) and SHN_XINDEX shstrtab.
        let mut hdr = ElfHeader {
            ident: [0; 16],
            e_type: 2,
            e_machine: EM_CUDA,
            e_version: 1,
            e_entry: 0,
            e_phoff: 0,
            e_shoff: 0,
            e_flags: 0x0000_5a04,
            e_ehsize: 64,
            e_phentsize: 56,
            e_phnum: 0,
            e_shentsize: 64,
            e_shnum: 0,
            e_shstrndx: SHN_XINDEX,
        };
        hdr.ident[..6].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1]);
        let strtab = b"\0.shstrtab\0.text.k\0";
        let shnum = 3usize;
        let shoff = 64u64 + strtab.len() as u64;
        let phoff = shoff + (shnum * SectionHeader::SIZE) as u64;
        hdr.e_shoff = shoff;
        hdr.e_phoff = phoff;
        hdr.e_phnum = PN_XNUM;

        let mut img = vec![0u8; phoff as usize + Segment::SIZE];
        hdr.write(&mut img[..64]);
        img[64..64 + strtab.len()].copy_from_slice(strtab);

        let sh0 = SectionHeader {
            sh_name: 0,
            sh_type: SHT_NULL,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: 0,
            sh_size: shnum as u64,
            sh_link: 2,
            sh_info: 1, // extended phnum = 1
            sh_addralign: 0,
            sh_entsize: 0,
        };
        let sh1 = SectionHeader {
            sh_name: 11,
            sh_type: SHT_NOBITS,
            sh_flags: SHF_ALLOC | SHF_EXECINSTR,
            sh_addr: 0,
            sh_offset: 0,
            sh_size: 16,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        };
        let sh2 = SectionHeader {
            sh_name: 1,
            sh_type: SHT_STRTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: 64,
            sh_size: strtab.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        };
        sh0.write(&mut img[shoff as usize..shoff as usize + 64]);
        sh1.write(&mut img[shoff as usize + 64..shoff as usize + 128]);
        sh2.write(&mut img[shoff as usize + 128..shoff as usize + 192]);
        Segment {
            p_type: PT_PHDR,
            p_flags: 4,
            p_offset: phoff,
            p_vaddr: 0,
            p_paddr: 0,
            p_filesz: 56,
            p_memsz: 56,
            p_align: 8,
        }
        .write(&mut img[phoff as usize..phoff as usize + 56]);

        let elf = Elf::parse(&img).unwrap();
        assert_eq!(elf.section_count(), 3);
        assert_eq!(elf.segment_count(), 1);
        assert_eq!(elf.shstrndx(), Some(2));
        assert_eq!(elf.section_name_str(1), ".text.k");
        assert_eq!(elf.find_section(".text.k"), Some(1));
        assert_eq!(elf.to_bytes(), img);

        let mut ovf = elf;
        ovf.sections[2].header.sh_offset = u64::MAX - 2;
        assert!(ovf.try_to_bytes().is_err());
        // to_bytes never hands back a short image a writer would save as a success
        let short = std::panic::catch_unwind(|| ovf.to_bytes());
        assert!(short.is_err(), "to_bytes returned {:?} bytes", short.map(|b| b.len()));
    }

    /// `S + A` wraps modulo 2^64, as the relocation does, so the editors still find and
    /// re-aim a target whose symbol value and addend wrap.
    #[test]
    fn rela_arithmetic_wraps_like_elf() {
        assert_eq!(rela_target(u64::MAX - 0xf, 0x15), 5);
        assert_eq!(rela_addend(5, u64::MAX - 0xf), 0x15);
        assert_eq!(rela_target(0x40, -0x10), 0x30);
    }
}
