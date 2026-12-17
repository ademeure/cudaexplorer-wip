// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Ports of two reads that CUDA Explorer makes through pyelftools (0.33) on a whole cubin:
//!
//! - `device_text` ports `_has_callable_device_text_py` in `sassforge/sassforge/materialize/extract.py`:
//!   is any section named `.text.*` of nonzero size.
//! - `line_inputs` ports the reads of `.nv_debug_line_sass`, `.nv_debug_ptx_txt` and the symbol
//!   names of `.rela.nv_debug_line_sass` that `sass-isa/tools/build_ptx_correlation_from_cubins.py`,
//!   `sass-isa/tools/corpus_disasm.py` and `sassforge/sassforge/project/viewer.py` each make
//!   (`_read_line_inputs_py`, with `_read_line_rela`).
//!
//! pyelftools reads a file lazily and seldom checks it, so where a file is malformed what it gives
//! or raises depends on its version and on what each step happens to read. These ports do not
//! guess at that. Their domain is the files on which every step of the original is a plain read:
//! an ELF64 little-endian EM_CUDA file whose section header table lies in the file with 64-byte
//! entries and a plain count, a section name table index inside it, every section of a type that
//! pyelftools builds without reading (NULL, PROGBITS, SYMTAB, STRTAB, RELA, NOTE, NOBITS, REL or the
//! processor range CUDA uses), none compressed, every SYMTAB linking a STRTAB with
//! 24-byte entries that divide it, REL and RELA with their entry sizes, and every name the reads
//! look up starting inside the file, ASCII (so that no pyelftools version decodes it otherwise) and
//! at most NAME_BYTES long (which bounds the scan of each name, not of the file; see NAME_BYTES).
//! Any other file is Outside, and the original answers it. Inside
//! the domain no step of the original raises, so a port gives a value and never Refused. A section
//! the domain admits has no body check of its own, so an SHT_CUDA_SHARED section whose size runs
//! past the file is read as the original reads it.

use crate::elf64::{
    Elf64View, ParseOpts, Shdr, SHF_COMPRESSED, SHT_NOBITS, SHT_NOTE, SHT_PROGBITS, SHT_REL,
    SHT_RELA, SHT_STRTAB, SHT_SYMTAB,
};
use crate::{put, put_count, u32_at, u64_at, Fail};

const ELFTOOLS_PARSE: ParseOpts = ParseOpts {
    fail: Fail::Outside,
    require_em_cuda: true,
    allow_extended_shnum: false,
    allow_extended_shentsize: false,
    require_shstrtab: true,
    require_nonzero_shstrndx: true,
    validate_shstrtab_bounds: false,
    check_align_and_phdr: false,
};

/// The longest name the ports read; a longer one is Outside, and the original answers it. It
/// bounds each name's scan to NAME_BYTES for the NUL and as much again for the ASCII
/// check, not the file's: View::new names every section once, so 65,535 sections can still cost
/// about 2 GiB of scanning, and line_inputs resolves each relocation's symbol name with no cache, so
/// a file of very many relocations naming one long symbol costs that much per relocation.
/// line_inputs' original reads the same names, more slowly, while device_text's original stops at
/// the first `.text.*` section. CUDA's longest mangled names are a few KiB.
const NAME_BYTES: usize = 16 << 10;

/// A file inside the domain, with its section headers.
struct View<'a> {
    file: &'a [u8],
    headers: Vec<Shdr>,
    /// sh_offset of the section name table, where pyelftools reads every name from
    names_at: u64,
    /// each section's name as a byte range of the file, resolved once while admitting the section
    names: Vec<(usize, usize)>,
}

impl<'a> View<'a> {
    fn new(file: &'a [u8]) -> Result<View<'a>, Fail> {
        let elf = Elf64View::parse(file, &ELFTOOLS_PARSE)?;
        let shstrndx = elf.shstrndx.ok_or(Fail::Outside)?;
        let names_at = elf.shdrs[shstrndx].offset;
        let headers = elf.shdrs;
        let mut view = View {
            file,
            headers,
            names_at,
            names: Vec::new(),
        };
        crate::reserve(&mut view.names, view.headers.len())?;
        for i in 0..view.headers.len() {
            let name = view.admit(&view.headers[i])?;
            view.names.push(name);
        }
        Ok(view)
    }

    /// The section's name range, or Outside unless pyelftools builds this section
    /// (ELFFile._make_section) without raising.
    fn admit(&self, h: &Shdr) -> Result<(usize, usize), Fail> {
        let plain = matches!(h.kind, 0 | SHT_PROGBITS | SHT_STRTAB | SHT_NOTE | SHT_NOBITS)
            || (0x7000_0000..=0x7fff_ffff).contains(&h.kind);
        let ok = h.flags & SHF_COMPRESSED == 0
            && match h.kind {
                SHT_SYMTAB => {
                    h.entsize == 24
                        && h.size % 24 == 0
                        && self.headers.get(h.link as usize).is_some_and(|s| s.kind == SHT_STRTAB)
                }
                SHT_RELA => h.entsize == 24,
                SHT_REL => h.entsize == 16,
                _ => plain,
            };
        if !ok {
            return Err(Fail::Outside);
        }
        // StringTableSection.get_string(sh_name) of the section name table
        self.cstr(self.names_at, h.name)
    }

    /// Section `i`'s name, as bytes.
    fn name(&self, i: usize) -> &'a [u8] {
        let (start, end) = self.names[i];
        let file: &'a [u8] = self.file;
        &file[start..end]
    }

    /// parse_cstring_from_stream at `base + at` as a byte range of the file: up to the next NUL,
    /// or empty when no NUL follows before the end of the file (pyelftools gives ""). Outside when
    /// it starts past the end of the file, when it is longer than NAME_BYTES, or when the name holds
    /// a byte past 0x7F: pyelftools versions decode such a name differently (0.33 as UTF-8 with
    /// errors='replace', others strictly or otherwise), so its answer is left to the original.
    /// CUDA's mangled names are ASCII.
    fn cstr(&self, base: u64, at: u32) -> Result<(usize, usize), Fail> {
        let pos = base.checked_add(at as u64).filter(|&p| p <= self.file.len() as u64).ok_or(Fail::Outside)? as usize;
        let window = &self.file[pos..self.file.len().min(pos + NAME_BYTES + 1)];
        let end = match window.iter().position(|&c| c == 0) {
            Some(n) => pos + n,
            None if pos + window.len() == self.file.len() => pos,
            None => return Err(Fail::Outside),
        };
        if !self.file[pos..end].is_ascii() {
            return Err(Fail::Outside);
        }
        Ok((pos, end))
    }

    /// The index of the last section named `want`, as ELFFile's name map keeps it.
    fn find(&self, want: &[u8]) -> Option<usize> {
        (0..self.headers.len()).filter(|&i| self.name(i) == want).last()
    }

    /// Section.data()'s byte range, or Outside unless it is a plain read inside the file.
    fn body(&self, i: usize) -> Result<(u64, u64), Fail> {
        let h = &self.headers[i];
        let end = h.offset.checked_add(h.size).filter(|&e| e <= self.file.len() as u64).ok_or(Fail::Outside)?;
        if h.kind == SHT_NOBITS {
            return Err(Fail::Outside); // pyelftools gives sh_size zero bytes
        }
        Ok((h.offset, end))
    }
}

/// One byte: 1 when a section named `.text.*` has a nonzero sh_size, else 0. View::new admits and
/// names every section first, which the original does not: it stops at the first such section, so
/// a later section can make the port Outside where the original has already answered, costing time
/// only.
pub fn device_text(file: &[u8]) -> Result<Vec<u8>, Fail> {
    let view = View::new(file)?;
    let any = (0..view.headers.len()).any(|i| view.name(i).starts_with(b".text.") && view.headers[i].size > 0);
    Ok(vec![any as u8])
}

/// `.nv_debug_line_sass`, `.nv_debug_ptx_txt` and, when both are present, the relocations of
/// `.rela.nv_debug_line_sass`, laid out as `u8 present` (bit 0 the line section, bit 1 the PTX
/// section), `u64 line_start, u64 line_end, u64 ptx_start, u64 ptx_end` (zero when absent), then
/// `u32 n, n * (u64 r_offset, u64 name_start, u64 name_end)`, little-endian, with ranges in the
/// file. n is 0 when either section or the relocation section is absent.
pub fn line_inputs(file: &[u8]) -> Result<Vec<u8>, Fail> {
    let view = View::new(file)?;
    let line = view.find(b".nv_debug_line_sass").map(|i| view.body(i)).transpose()?;
    let ptx = view.find(b".nv_debug_ptx_txt").map(|i| view.body(i)).transpose()?;
    let mut out = Vec::new();
    put(&mut out, &[line.is_some() as u8 | (ptx.is_some() as u8) << 1])?;
    for (a, b) in [line.unwrap_or((0, 0)), ptx.unwrap_or((0, 0))] {
        put(&mut out, &a.to_le_bytes())?;
        put(&mut out, &b.to_le_bytes())?;
    }
    let rela = match view.find(b".rela.nv_debug_line_sass") {
        Some(i) if line.is_some() && ptx.is_some() => i,
        _ => {
            put_count(&mut out, 0)?;
            return Ok(out);
        }
    };
    // _read_line_rela: symtab = elf.get_section(rela.sh_link); for each entry of
    // rela.iter_relocations(): out[r_offset] = symtab.get_symbol(r_info_sym).name
    let r = &view.headers[rela];
    let symtab = view.headers.get(r.link as usize).ok_or(Fail::Outside)?;
    if !(r.kind == SHT_RELA || r.kind == SHT_REL) || symtab.kind != SHT_SYMTAB {
        return Err(Fail::Outside); // no iter_relocations or no get_symbol
    }
    let strtab = &view.headers[symtab.link as usize];
    let (r_start, r_end) = view.body(rela)?;
    let (s_start, s_end) = view.body(r.link as usize)?;
    let entries = &file[r_start as usize..r_end as usize];
    let n = entries.len() / r.entsize as usize;
    put_count(&mut out, n)?;
    crate::reserve(&mut out, n * 24)?;
    for e in entries.chunks_exact(r.entsize as usize) {
        let sym = u64_at(e, 8).unwrap() >> 32;
        // get_symbol reads at sh_offset + n * 24 with no bound of its own
        if sym >= (s_end - s_start) / 24 {
            return Err(Fail::Outside);
        }
        let st_name = u32_at(file, (s_start + sym * 24) as usize).unwrap();
        let (name_start, name_end) = view.cstr(strtab.offset, st_name)?;
        put(&mut out, &e[..8])?;
        put(&mut out, &(name_start as u64).to_le_bytes())?;
        put(&mut out, &(name_end as u64).to_le_bytes())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf64::EM_CUDA;

    /// An EM_CUDA ELF64 whose sections are `secs` as (name, type, offset, size, link, entsize),
    /// after a name table built from the names at index 1, with `body` at offset 64.
    fn elf(secs: &[(&str, u32, u64, u64, u32, u64)], body: &[u8]) -> Vec<u8> {
        let mut names = b"\0".to_vec();
        let mut at = Vec::new();
        for (n, ..) in secs {
            at.push(names.len() as u32);
            names.extend_from_slice(n.as_bytes());
            names.push(0);
        }
        let mut f = vec![0u8; 64];
        f[..6].copy_from_slice(b"\x7fELF\x02\x01");
        f[18..20].copy_from_slice(&EM_CUDA.to_le_bytes());
        f.extend_from_slice(body);
        let names_at = f.len() as u64;
        f.extend_from_slice(&names);
        let shoff = f.len() as u64;
        f[0x28..0x30].copy_from_slice(&shoff.to_le_bytes());
        f[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        f[0x3c..0x3e].copy_from_slice(&(secs.len() as u16 + 2).to_le_bytes());
        f[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        f.extend_from_slice(&[0u8; 64]);
        let mut sh = |name: u32, kind: u32, off: u64, size: u64, link: u32, es: u64| {
            let mut h = [0u8; 64];
            h[..4].copy_from_slice(&name.to_le_bytes());
            h[4..8].copy_from_slice(&kind.to_le_bytes());
            h[24..32].copy_from_slice(&off.to_le_bytes());
            h[32..40].copy_from_slice(&size.to_le_bytes());
            h[40..44].copy_from_slice(&link.to_le_bytes());
            h[56..64].copy_from_slice(&es.to_le_bytes());
            f.extend_from_slice(&h);
        };
        sh(0, SHT_STRTAB, names_at, names.len() as u64, 0, 0);
        for (i, &(_, kind, off, size, link, es)) in secs.iter().enumerate() {
            sh(at[i], kind, off, size, link, es);
        }
        f
    }

    #[test]
    fn a_text_section_of_nonzero_size_is_device_text() {
        let f = elf(&[(".text.k", 1, 64, 0, 0, 0)], &[]);
        assert_eq!(device_text(&f), Ok(vec![0]));
        let f = elf(&[(".text.k", 1, 64, 16, 0, 0)], &[0; 16]);
        assert_eq!(device_text(&f), Ok(vec![1]));
    }

    #[test]
    fn a_shared_section_past_the_file_is_read_as_pyelftools_reads_it() {
        let f = elf(&[(".nv.shared.k", 0x7000_000a, 0, 1 << 20, 0, 0), (".text.k", 1, 64, 16, 0, 0)], &[0; 16]);
        assert_eq!(device_text(&f), Ok(vec![1]));
    }

    #[test]
    fn files_pyelftools_may_read_otherwise_are_outside() {
        let good = elf(&[(".text.k", 1, 64, 16, 0, 0)], &[0; 16]);
        let mut big_endian = good.clone();
        big_endian[5] = 2;
        let mut compressed = good.clone();
        let last = compressed.len() - 64;
        compressed[last + 8] = 0x00; // sh_flags low byte
        compressed[last + 9] = 0x08; // SHF_COMPRESSED
        let dynamic = elf(&[(".dynamic", 6, 64, 16, 0, 0)], &[0; 16]);
        let symtab_without_strtab = elf(&[(".symtab", 2, 64, 24, 0, 24)], &[0; 24]);
        for f in [&good[..40], &big_endian[..], &compressed[..], &dynamic[..], &symtab_without_strtab[..]] {
            assert_eq!(device_text(f), Err(Fail::Outside));
        }
    }

    #[test]
    fn line_inputs_reads_both_sections_and_the_relocation_names() {
        // body: line section (4 bytes) at 64, ptx at 68, strtab "\0k\0" at 72, symtab (2 symbols) at 80,
        // one RELA at 128 against symbol 1
        let mut body = b"LINEPTX\0\0k\0\0\0\0\0\0".to_vec();
        body.extend_from_slice(&[0u8; 24]);
        let mut sym = [0u8; 24];
        sym[..4].copy_from_slice(&1u32.to_le_bytes());
        body.extend_from_slice(&sym);
        body.extend_from_slice(&29u64.to_le_bytes());
        body.extend_from_slice(&((1u64 << 32) | 2).to_le_bytes());
        body.extend_from_slice(&0u64.to_le_bytes());
        let f = elf(
            &[
                (".nv_debug_line_sass", 1, 64, 4, 0, 0),
                (".nv_debug_ptx_txt", 1, 68, 4, 0, 0),
                (".strtab", 3, 72, 3, 0, 0),
                (".symtab", 2, 80, 48, 4, 24),
                (".rela.nv_debug_line_sass", 4, 128, 24, 5, 24),
            ],
            &body,
        );
        let out = line_inputs(&f).unwrap();
        assert_eq!(out[0], 3);
        assert_eq!((u64_at(&out, 1), u64_at(&out, 9)), (Some(64), Some(68)));
        assert_eq!((u64_at(&out, 17), u64_at(&out, 25)), (Some(68), Some(72)));
        assert_eq!(u32_at(&out, 33), Some(1));
        assert_eq!((u64_at(&out, 37), u64_at(&out, 45), u64_at(&out, 53)), (Some(29), Some(73), Some(74)));
    }

    #[test]
    fn a_name_longer_than_name_bytes_is_outside() {
        let at_bound = format!(".text.{}", "k".repeat(NAME_BYTES - 6));
        let f = elf(&[(at_bound.as_str(), 1, 64, 16, 0, 0)], &[0; 16]);
        assert_eq!(device_text(&f), Ok(vec![1]));
        let past = format!(".text.{}", "k".repeat(NAME_BYTES - 5));
        let f = elf(&[(past.as_str(), 1, 64, 16, 0, 0)], &[0; 16]);
        assert_eq!(device_text(&f), Err(Fail::Outside));
    }

    #[test]
    fn a_name_with_a_byte_past_0x7f_is_outside() {
        let f = elf(&[(".text.k", 1, 64, 16, 0, 0)], &[0; 16]);
        assert_eq!(device_text(&f), Ok(vec![1]));
        // valid UTF-8 (an e-acute) and invalid UTF-8 alike
        let f = elf(&[(".text.k\u{e9}", 1, 64, 16, 0, 0)], &[0; 16]);
        assert_eq!(device_text(&f), Err(Fail::Outside));
        let mut bad = f.clone();
        let at = bad.windows(8).position(|w| w == b".text.k\xc3").unwrap() + 7;
        bad[at] = 0xff;
        assert_eq!(device_text(&bad), Err(Fail::Outside));
    }
}
