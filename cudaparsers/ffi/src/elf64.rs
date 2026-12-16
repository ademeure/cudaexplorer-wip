// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Shared zero-copy ELF64 header, section-header, and string/symbol helpers for `cudaparsers_ffi`.

use crate::{reserve, u16_at, u32_at, u64_at, Fail};

pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const EV_CURRENT: u8 = 1;
pub const EM_CUDA: u16 = 190;

pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_STRTAB: u32 = 3;
pub const SHT_RELA: u32 = 4;
pub const SHT_NOTE: u32 = 7;
pub const SHT_NOBITS: u32 = 8;
pub const SHT_REL: u32 = 9;

pub const SHF_COMPRESSED: u64 = 0x800;
pub const SHN_UNDEF: u16 = 0;
pub const SHN_XINDEX: u16 = 0xffff;
pub const PN_XNUM: u16 = 0xffff;

pub const MAX_SECTION_ALIGN: u64 = 1 << 16;
pub const MAX_SECTIONS: usize = 1_000_000;
pub const MAX_SECTION_AMPLIFICATION: u64 = 4;
pub const MIN_SECTION_COPY_BUDGET: u64 = 4 * 1024 * 1024;
pub const MAX_SECTIONS_TIMES_SEGMENTS: u64 = 0xffff * 0xffff;

#[derive(Clone, Copy)]
pub struct Shdr {
    pub name: u32,
    pub kind: u32,
    pub flags: u64,
    pub offset: u64,
    pub size: u64,
    pub link: u32,
    pub info: u32,
    pub addralign: u64,
    pub entsize: u64,
    pub header_off: usize,
}

impl Shdr {
    pub fn parse_at(data: &[u8], header_off: usize) -> Option<Self> {
        let h = data.get(header_off..header_off.checked_add(64)?)?;
        Some(Self {
            name: u32_at(h, 0)?,
            kind: u32_at(h, 4)?,
            flags: u64_at(h, 8)?,
            offset: u64_at(h, 24)?,
            size: u64_at(h, 32)?,
            link: u32_at(h, 40)?,
            info: u32_at(h, 44)?,
            addralign: u64_at(h, 48)?,
            entsize: u64_at(h, 56)?,
            header_off,
        })
    }

    pub fn raw_slice<'a>(&self, data: &'a [u8]) -> Option<&'a [u8]> {
        let start = usize::try_from(self.offset).ok()?;
        let size = usize::try_from(self.size).ok()?;
        let end = start.checked_add(size)?;
        data.get(start..end)
    }

    pub fn section_bytes<'a>(&self, data: &'a [u8]) -> Option<&'a [u8]> {
        if self.kind == SHT_NOBITS || self.kind == SHT_NULL {
            return Some(&[]);
        }
        self.raw_slice(data)
    }
}

pub struct ParseOpts {
    pub fail: Fail,
    pub require_em_cuda: bool,
    pub allow_extended_shnum: bool,
    pub allow_extended_shentsize: bool,
    pub require_shstrtab: bool,
    pub require_nonzero_shstrndx: bool,
    pub validate_shstrtab_bounds: bool,
    pub check_align_and_phdr: bool,
}

/// The SM architecture number in `e_flags`, given `e_ident[EI_ABIVERSION]`: bits 0..7 for ELF ABI
/// versions 1 to 7, which CUDA 12 and older write, else bits 8..15. The twin of `legacy_abi` and
/// `sm_from_e_flags` in cudaparsers/src/elf.rs; the two change together.
pub fn sm_from_e_flags(abiver: u8, e_flags: u32) -> u32 {
    if (1..=7).contains(&abiver) {
        e_flags & 0xff
    } else {
        (e_flags >> 8) & 0xff
    }
}

pub struct Elf64View<'a> {
    pub data: &'a [u8],
    pub abiver: u8,
    pub e_type: u16,
    pub e_flags: u32,
    pub shdrs: Vec<Shdr>,
    pub shstrndx: Option<usize>,
}

impl<'a> Elf64View<'a> {
    pub fn sm_arch(&self) -> u32 {
        sm_from_e_flags(self.abiver, self.e_flags)
    }

    pub fn parse(data: &'a [u8], opts: &ParseOpts) -> Result<Self, Fail> {
        let fail = opts.fail;
        if data.len() < 64 || &data[..4] != b"\x7fELF" || data[4] != ELFCLASS64 || data[5] != ELFDATA2LSB {
            return Err(fail);
        }
        let abiver = data[8];
        let e_type = u16_at(data, 16).ok_or(fail)?;
        let e_machine = u16_at(data, 18).ok_or(fail)?;
        if opts.require_em_cuda && e_machine != EM_CUDA {
            return Err(fail);
        }
        let e_phoff = u64_at(data, 0x20).ok_or(fail)?;
        let e_shoff = u64_at(data, 0x28).ok_or(fail)?;
        let e_flags = u32_at(data, 0x30).ok_or(fail)?;
        let e_phentsize = u16_at(data, 0x36).ok_or(fail)?;
        let e_phnum = u16_at(data, 0x38).ok_or(fail)?;
        let e_shentsize = u16_at(data, 0x3a).ok_or(fail)?;
        let e_shnum = u16_at(data, 0x3c).ok_or(fail)?;
        let e_shstrndx = u16_at(data, 0x3e).ok_or(fail)?;

        let shentsize = usize::from(e_shentsize);
        if opts.allow_extended_shentsize {
            if shentsize < 64 {
                return Err(fail);
            }
        } else if shentsize != 64 {
            return Err(fail);
        }

        let shoff = usize::try_from(e_shoff).map_err(|_| fail)?;
        if !opts.allow_extended_shnum && (e_shoff == 0 || e_shnum == 0 || e_shstrndx == SHN_XINDEX) {
            return Err(fail);
        }

        let shnum: usize = if e_shnum != 0 {
            usize::from(e_shnum)
        } else if e_shoff == 0 {
            0
        } else {
            let s0 = Shdr::parse_at(data, shoff).ok_or(fail)?;
            usize::try_from(s0.size).map_err(|_| fail)?
        };
        if opts.allow_extended_shentsize && (e_shoff == 0 || shnum == 0) {
            return Err(fail);
        }
        if opts.check_align_and_phdr && shnum > MAX_SECTIONS {
            return Err(fail);
        }

        let table_bytes = shnum.checked_mul(shentsize).ok_or(fail)?;
        let table_end = shoff.checked_add(table_bytes).ok_or(fail)?;
        if table_end > data.len() {
            return Err(fail);
        }

        let mut shdrs: Vec<Shdr> = Vec::new();
        reserve(&mut shdrs, shnum)?;
        let max_copy = (data.len() as u64)
            .saturating_mul(MAX_SECTION_AMPLIFICATION)
            .max(MIN_SECTION_COPY_BUDGET);
        let mut total_section_bytes = 0u64;
        for i in 0..shnum {
            let off = shoff + i * shentsize;
            let sh = Shdr::parse_at(data, off).ok_or(fail)?;
            if opts.check_align_and_phdr {
                if sh.addralign > MAX_SECTION_ALIGN
                    || (sh.addralign != 0 && !sh.addralign.is_power_of_two())
                {
                    return Err(fail);
                }
                if sh.kind != SHT_NOBITS && sh.kind != SHT_NULL {
                    if sh.raw_slice(data).is_none() {
                        return Err(fail);
                    }
                    total_section_bytes = total_section_bytes.saturating_add(sh.size);
                    if total_section_bytes > max_copy {
                        return Err(fail);
                    }
                }
            }
            shdrs.push(sh);
        }

        let shstrndx = match e_shstrndx {
            SHN_UNDEF => {
                if opts.require_nonzero_shstrndx {
                    return Err(fail);
                }
                if opts.require_shstrtab {
                    (0 < shnum).then_some(0)
                } else {
                    None
                }
            }
            SHN_XINDEX => shdrs
                .first()
                .and_then(|s0| usize::try_from(s0.link).ok())
                .filter(|&i| i < shnum),
            other => {
                let idx = usize::from(other);
                (idx < shnum).then_some(idx)
            }
        };
        if opts.require_shstrtab && shstrndx.is_none() {
            return Err(fail);
        }

        if opts.validate_shstrtab_bounds {
            if let Some(si) = shstrndx {
                if shdrs[si].raw_slice(data).is_none() {
                    return Err(fail);
                }
            }
        }

        if opts.check_align_and_phdr {
            let phnum: usize = if e_phnum == PN_XNUM {
                let sh0 = shdrs.first().ok_or(fail)?;
                usize::try_from(sh0.info).map_err(|_| fail)?
            } else {
                usize::from(e_phnum)
            };
            if (shdrs.len() as u64).saturating_mul(phnum as u64) > MAX_SECTIONS_TIMES_SEGMENTS {
                return Err(fail);
            }
            if phnum > 0 {
                if e_phentsize != 56 {
                    return Err(fail);
                }
                let phoff = usize::try_from(e_phoff).map_err(|_| fail)?;
                let ph_bytes = phnum.checked_mul(56).ok_or(fail)?;
                let ph_end = phoff.checked_add(ph_bytes).ok_or(fail)?;
                if ph_end > data.len() {
                    return Err(fail);
                }
            }
        }

        Ok(Self {
            data,
            abiver,
            e_type,
            e_flags,
            shdrs,
            shstrndx,
        })
    }

    pub fn section_bytes(&self, idx: usize) -> Option<&'a [u8]> {
        self.shdrs.get(idx)?.section_bytes(self.data)
    }

    /// Section `idx`'s name table from its name on (empty when there is none).
    fn name_tail(&self, idx: usize) -> &'a [u8] {
        let Some(sh) = self.shdrs.get(idx) else {
            return &[];
        };
        let Some(strtab) = self.shstrndx.and_then(|i| self.section_bytes(i)) else {
            return &[];
        };
        usize::try_from(sh.name).ok().and_then(|s| strtab.get(s..)).unwrap_or(&[])
    }

    pub fn section_name_bytes(&self, idx: usize) -> &'a [u8] {
        let tail = self.name_tail(idx);
        let len = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        &tail[..len]
    }

    /// Section `idx`'s name when it is at most `max` bytes long, reading at most `max + 1` bytes of the
    /// table; None for a longer name.
    pub fn section_name_bytes_upto(&self, idx: usize, max: usize) -> Option<&'a [u8]> {
        let tail = self.name_tail(idx);
        let window = &tail[..tail.len().min(max.saturating_add(1))];
        match window.iter().position(|&b| b == 0) {
            Some(len) => Some(&tail[..len]),
            None if tail.len() <= max => Some(tail),
            None => None,
        }
    }
}

/// A string table whose names are compared with known strings. A comparison reads at most the
/// compared bytes and one more, and whether a name ends at all (what [`cstr_at`] needs) comes from the
/// table's last NUL, so no lookup scans a long name to its end.
pub struct Names<'a> {
    bytes: &'a [u8],
    last_nul: Option<usize>,
}

impl<'a> Names<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Names { bytes, last_nul: bytes.iter().rposition(|&b| b == 0) }
    }

    /// `cstr_at(bytes, off).is_some()`: a NUL follows `off`.
    pub fn ends(&self, off: u32) -> bool {
        usize::try_from(off).ok().zip(self.last_nul).is_some_and(|(start, nul)| start <= nul)
    }

    fn tail(&self, off: u32) -> &'a [u8] {
        usize::try_from(off).ok().and_then(|s| self.bytes.get(s..)).unwrap_or(&[])
    }

    /// `cstr_at(bytes, off) == Some(head ++ tail)`.
    pub fn is(&self, off: u32, head: &[u8], tail: &[u8]) -> bool {
        if head.contains(&0) || tail.contains(&0) {
            return false; // a name holds no NUL
        }
        let rest = self.tail(off);
        rest.strip_prefix(head)
            .and_then(|r| r.strip_prefix(tail))
            .is_some_and(|r| r.first() == Some(&0))
    }

    /// `cstr_at(bytes, off).is_some_and(|n| n.starts_with(prefix))` for a `prefix` with no NUL.
    pub fn starts_with(&self, off: u32, prefix: &[u8]) -> bool {
        self.ends(off) && self.tail(off).starts_with(prefix)
    }
}

pub fn cstr_at(buf: &[u8], off: u32) -> Option<&[u8]> {
    let start = usize::try_from(off).ok()?;
    let tail = buf.get(start..)?;
    let len = tail.iter().position(|&b| b == 0)?;
    Some(&tail[..len])
}
