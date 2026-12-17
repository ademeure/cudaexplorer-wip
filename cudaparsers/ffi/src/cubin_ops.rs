// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! In-memory ELF64 cubin edit and inspection ports for `rsi_core.cudaparsers_native`:
//!
//! - `patch_words`: same-size 16-byte instruction patching in `.text.<kernel>`
//! - `dump_cubin_mem`: section slices, kernel metadata, `.nv.info*` and `.nv.constant2.*`
//! - `set_regcount_mem`: in-memory `EIATTR_REGCOUNT` + `.text.*` `sh_info` updates
//! - `nvinfo_parse`: strict `.nv.info*` TLV record parsing
//! - `brx_imm`: `BRX`/`BRXU` indirect branch immediate decoding

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::elf64::{
    Elf64View, Names, ParseOpts, Shdr, ELFCLASS64, ELFDATA2LSB, EM_CUDA, EV_CURRENT,
    MAX_SECTION_AMPLIFICATION, MIN_SECTION_COPY_BUDGET, SHF_COMPRESSED, SHN_XINDEX, SHT_NOBITS, SHT_PROGBITS, SHT_SYMTAB,
};
use crate::{put, put_count, reserve, u16_at, u32_at, u64_at, Fail};

const EIATTR_REGCOUNT: u8 = 0x2f;
const SUSPENDED_SMS: &[u8] = &[75];
// This crate builds independently. The exporter fills the same list as the CLI.
const CUDA_ONLY_SMS: &[u8] = &[107];

fn cuda_only(sm: u32) -> bool {
    CUDA_ONLY_SMS.iter().any(|&n| u32::from(n) == sm)
}

fn editable_elf<'a>(cubin: &'a [u8], opts: &ParseOpts) -> Result<Elf64View<'a>, Fail> {
    let elf = Elf64View::parse(cubin, opts)?;
    if cuda_only(elf.sm_arch()) || noted_targets(&elf).into_iter().any(cuda_only) {
        return Err(Fail::Refused);
    }
    Ok(elf)
}

/// The targets the notes say the code was built for, read as cuda_parsers::suspended::target_sm reads
/// them, so a changed ELF header does not lift a CUDA-only target's limits: the SM ptxas was told to
/// build for in each `.note.nv.tkinfo` note, else the virtual SM `.note.nv.cuinfo` records. The
/// virtual SM differs for code built from older PTX, so it decides only when no tkinfo note names a target.
/// Every section of each name is read; a section that holds no bytes or runs past the image has no notes.
fn noted_targets(elf: &Elf64View) -> Vec<u32> {
    let sections = |name: &'static [u8]| {
        (0..elf.shdrs.len()).filter(move |&i| elf.section_name_bytes_upto(i, name.len()) == Some(name)).filter_map(|i| elf.section_bytes(i))
    };
    let built: Vec<u32> = sections(b".note.nv.tkinfo").flat_map(|s| nvidia_notes(s, 2000).filter_map(ptxas_target)).collect();
    if built.is_empty() {
        sections(b".note.nv.cuinfo").filter_map(note_sm).collect()
    } else {
        built
    }
}

/// The descriptions of NVIDIA's notes of type `kind` in a note section, in order. A note that does not
/// fit the section ends the walk.
fn nvidia_notes(section: &[u8], kind: usize) -> impl Iterator<Item = &[u8]> {
    let word = move |at: usize| -> Option<usize> { Some(u32::from_le_bytes(section.get(at..at.checked_add(4)?)?.try_into().ok()?) as usize) };
    let mut next = Some(0usize);
    std::iter::from_fn(move || loop {
        let at = next?;
        next = None;
        let (namesz, descsz) = (word(at)?, word(at.checked_add(4)?)?);
        let desc = at.checked_add(12)?.checked_add(namesz.checked_add(3)? / 4 * 4)?;
        let body = section.get(desc..desc.checked_add(descsz)?)?;
        next = desc.checked_add(descsz.checked_add(3)? / 4 * 4);
        if word(at + 8)? == kind && section.get(at + 12..at + 12 + namesz) == Some(b"NVIDIA Corp\0") {
            return Some(body);
        }
    })
}

/// The virtual SM a `.note.nv.cuinfo` section records (NVIDIA's note of type 1000, the SM a u16 at
/// byte 2 of its description). A CUDA-only SM in any note wins over the others.
fn note_sm(section: &[u8]) -> Option<u32> {
    let sms: Vec<u32> = nvidia_notes(section, 1000).filter_map(|d| Some(u32::from(u16::from_le_bytes(d.get(2..4)?.try_into().ok()?)))).collect();
    let first = sms.first().copied();
    sms.into_iter().find(|&sm| cuda_only(sm)).or(first)
}

/// The SM that a tkinfo description's options give ptxas, read as cuda_parsers::suspended::ptxas_target
/// reads it: six u32 fields, then NUL-terminated strings, the sixth field the options' offset into them.
/// The last `-arch` or `--gpu-name` option counts, and a value that is not `sm_` with two or three digits
/// and an optional `a` or `f` names no target.
fn ptxas_target(desc: &[u8]) -> Option<u32> {
    let at = u32::from_le_bytes(desc.get(20..24)?.try_into().ok()?) as usize;
    let options = desc.get(24..)?.get(at..)?;
    let options = &options[..options.iter().position(|&b| b == 0)?];
    let words: Vec<&[u8]> = options.split(|b| b" \t\n\r\x0b\x0c".contains(b)).filter(|w| !w.is_empty()).collect();
    let mut value: Option<&[u8]> = None;
    for (i, word) in words.iter().enumerate() {
        let (name, given) = match word.iter().position(|&b| b == b'=') {
            Some(eq) => (&word[..eq], Some(&word[eq + 1..])),
            None => (*word, None),
        };
        if name == b"-arch" || name == b"--gpu-name" {
            value = Some(given.or_else(|| words.get(i + 1).copied()).unwrap_or(b""));
        }
    }
    let sm = value?.strip_prefix(b"sm_")?;
    let digits = sm.strip_suffix(b"a").or_else(|| sm.strip_suffix(b"f")).unwrap_or(sm);
    if !(2..=3).contains(&digits.len()) || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

const BRX_OPCODE: u32 = 0x949;
const BRXU_OPCODE: u32 = 0x958;

const STRICT_PARSE: ParseOpts = ParseOpts {
    fail: Fail::Refused,
    require_em_cuda: false,
    allow_extended_shnum: true,
    allow_extended_shentsize: false,
    require_shstrtab: false,
    require_nonzero_shstrndx: false,
    validate_shstrtab_bounds: false,
    check_align_and_phdr: true,
};

const REGCOUNT_PARSE: ParseOpts = ParseOpts {
    fail: Fail::Refused,
    require_em_cuda: false,
    allow_extended_shnum: true,
    allow_extended_shentsize: true,
    require_shstrtab: true,
    require_nonzero_shstrndx: false,
    validate_shstrtab_bounds: true,
    check_align_and_phdr: false,
};

/// Compare `lossy_utf8(raw)` against `b".text." ++ kernel` without allocating.
fn is_kernel_text_section(raw: &[u8], kernel: &str) -> bool {
    let Some(rest) = raw.strip_prefix(b".text.") else {
        return false;
    };
    if rest == kernel.as_bytes() {
        return true;
    }
    if std::str::from_utf8(rest).is_ok() {
        return false;
    }
    let mut chunks = rest.utf8_chunks();
    let mut kpos = 0usize;
    let kb = kernel.as_bytes();
    while let Some(chunk) = chunks.next().map(|c| (c.valid(), c.invalid())) {
        let v = chunk.0.as_bytes();
        if kb.get(kpos..kpos.saturating_add(v.len())) != Some(v) {
            return false;
        }
        kpos += v.len();
        if !chunk.1.is_empty() {
            const REPL: &[u8] = "\u{FFFD}".as_bytes();
            if kb.get(kpos..kpos.saturating_add(REPL.len())) != Some(REPL) {
                return false;
            }
            kpos += REPL.len();
        }
    }
    kpos == kb.len()
}

/// Convert raw section name bytes to a borrowed UTF-8 `&str` or a fallibly-allocated lossy `Cow::Owned`.
fn try_lossy_cow<'a>(raw: &'a [u8], copied: &mut usize, budget: usize) -> Result<Cow<'a, str>, Fail> {
    if let Ok(s) = std::str::from_utf8(raw) {
        return Ok(Cow::Borrowed(s));
    }
    let mut out = String::new();
    for chunk in raw.utf8_chunks() {
        let add = chunk.valid().len() + if chunk.invalid().is_empty() { 0 } else { 3 };
        *copied = copied.saturating_add(add);
        if *copied > budget {
            return Err(Fail::Refused);
        }
        out.try_reserve(add).map_err(|_| Fail::OutOfMemory)?;
        out.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push('\u{FFFD}');
        }
    }
    Ok(Cow::Owned(out))
}

/// Same-size 16-byte instruction patching in `.text.<kernel>`.
/// `patches` is `N * 40` bytes: `(u64 addr, [u8; 16] expected, [u8; 16] replacement)`.
pub fn patch_words(cubin: &[u8], kernel: &[u8], patches: &[u8]) -> Result<Vec<u8>, Fail> {
    if patches.len() % 40 != 0 {
        return Err(Fail::BadArgs);
    }
    if patches.is_empty() {
        return Err(Fail::Refused);
    }
    if cubin.get(4..7) != Some(&[ELFCLASS64, ELFDATA2LSB, EV_CURRENT])
        || cubin.get(18..20) != Some(&EM_CUDA.to_le_bytes())
    {
        return Err(Fail::Refused);
    }
    let elf = editable_elf(cubin, &STRICT_PARSE)?;
    let kernel_str = std::str::from_utf8(kernel).map_err(|_| Fail::Refused)?;

    // A lossy decoding never shortens a name, so a name longer than ".text." plus the kernel cannot
    // match: each name is read only that far, not to a NUL a crafted table may put megabytes on.
    let longest = ".text.".len() + kernel_str.len();
    let mut matched: Option<usize> = None;
    for i in 0..elf.shdrs.len() {
        let Some(raw) = elf.section_name_bytes_upto(i, longest) else {
            continue;
        };
        if is_kernel_text_section(raw, kernel_str) {
            if matched.is_some() {
                return Err(Fail::Refused);
            }
            matched = Some(i);
        }
    }
    let sec_idx = matched.ok_or(Fail::Refused)?;
    let sh = &elf.shdrs[sec_idx];
    if sh.kind != SHT_PROGBITS || (sh.flags & SHF_COMPRESSED) != 0 {
        return Err(Fail::Refused);
    }
    let start = usize::try_from(sh.offset).map_err(|_| Fail::Refused)?;
    let suspended_sm = u8::try_from(elf.sm_arch())
        .ok()
        .is_some_and(|sm| SUSPENDED_SMS.contains(&sm));

    let n_patches = patches.len() / 40;
    let mut seen: HashSet<u64> = HashSet::new();
    seen.try_reserve(n_patches).map_err(|_| Fail::OutOfMemory)?;

    for p in patches.chunks_exact(40) {
        let addr = u64_at(p, 0).unwrap();
        if addr % 16 != 0 || addr.checked_add(16).is_none_or(|end| end > sh.size) {
            return Err(Fail::Refused);
        }
        if !seen.insert(addr) {
            return Err(Fail::Refused);
        }
        let off = start + addr as usize;
        let expected = &p[8..24];
        let replacement = &p[24..40];
        if &cubin[off..off + 16] != expected {
            return Err(Fail::Refused);
        }
        if suspended_sm {
            let old_hi = u64_at(expected, 8).unwrap() >> 41;
            let new_hi = u64_at(replacement, 8).unwrap() >> 41;
            if old_hi != new_hi {
                return Err(Fail::Refused);
            }
        }
    }

    let mut out = Vec::new();
    put(&mut out, cubin)?;
    for p in patches.chunks_exact(40) {
        let addr = u64_at(p, 0).unwrap();
        let off = start + addr as usize;
        out[off..off + 16].copy_from_slice(&p[24..40]);
    }
    Ok(out)
}

/// Strict `.nv.info*` TLV parser.
/// Wire format `CPNI` v1: `b"CPNI"`, `u32 version=1`, `u32 n_records`,
/// followed by `n_records` * `(u8 fmt, u8 attr, u16 len, [u8; len])`.
pub fn nvinfo_parse(info: &[u8]) -> Result<Vec<u8>, Fail> {
    let mut records: Vec<(u8, u8, &[u8])> = Vec::new();
    let mut pos = 0usize;
    while pos < info.len() {
        let hdr = info.get(pos..pos.saturating_add(4)).ok_or(Fail::Refused)?;
        let fmt = hdr[0];
        let attr = hdr[1];
        if !(1..=4).contains(&fmt) {
            return Err(Fail::Refused);
        }
        if fmt == 4 {
            let len = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
            let start = pos + 4;
            let end = start.checked_add(len).filter(|&e| e <= info.len()).ok_or(Fail::Refused)?;
            crate::push(&mut records, (fmt, attr, &info[start..end]))?;
            pos = end;
        } else {
            crate::push(&mut records, (fmt, attr, &hdr[2..4]))?;
            pos += 4;
        }
    }
    let mut out = Vec::new();
    put(&mut out, b"CPNI")?;
    put(&mut out, &1u32.to_le_bytes())?;
    put_count(&mut out, records.len())?;
    for (fmt, attr, payload) in records {
        put(&mut out, &[fmt, attr])?;
        let len = u16::try_from(payload.len()).map_err(|_| Fail::Refused)?;
        put(&mut out, &len.to_le_bytes())?;
        put(&mut out, payload)?;
    }
    Ok(out)
}

/// Decode `BRX`/`BRXU` indirect branch displacements for a slice of 16-byte words.
/// Wire format: `N * (u8 valid, i64 imm)` (9 bytes per word).
pub fn brx_imm(words: &[u8], sm: u32) -> Result<Vec<u8>, Fail> {
    if words.len() % 16 != 0 {
        return Err(Fail::BadArgs);
    }
    let n = words.len() / 16;
    let mut out = Vec::new();
    reserve(&mut out, n * 9)?;
    let layout = match sm {
        75 | 80 | 86 | 89 => Some(false),
        90 | 100 | 103 | 110 | 120 | 121 => Some(true),
        _ => None,
    };
    for w_bytes in words.chunks_exact(16) {
        let decoded = (|| -> Option<i64> {
            let new_layout = layout?;
            let w = u128::from_le_bytes(w_bytes.try_into().ok()?);
            match ((w & 0xfff) as u32, (w >> 91) & 1) {
                (BRX_OPCODE, 0) | (BRXU_OPCODE, 1) => {}
                _ => return None,
            }
            let high = (w >> 34) & ((1u128 << 48) - 1);
            let low = (w >> 16) & 0xff;
            let (field, bits) = if new_layout {
                (low | (high << 8), 56u32)
            } else if low != 0 {
                return None;
            } else {
                (high, 48u32)
            };
            let shift = 128 - bits;
            let disp = ((field << shift) as i128) >> shift;
            Some((disp * 4) as i64)
        })();
        match decoded {
            Some(v) => {
                put(&mut out, &[1u8])?;
                put(&mut out, &v.to_le_bytes())?;
            }
            None => {
                put(&mut out, &[0u8])?;
                put(&mut out, &0i64.to_le_bytes())?;
            }
        }
    }
    Ok(out)
}

/// In-memory `EIATTR_REGCOUNT` + `.text.<kernel>` `sh_info` regcount update, matching `reschedule.set_regcount_bytes`.
pub fn set_regcount_mem(cubin: &[u8], kernel: Option<&[u8]>, regcount: u32) -> Result<Vec<u8>, Fail> {
    if !(1..=255).contains(&regcount) {
        return Err(Fail::Refused);
    }
    let elf = editable_elf(cubin, &REGCOUNT_PARSE)?;
    let strtab = elf.shstrndx.and_then(|idx| elf.shdrs[idx].raw_slice(cubin)).unwrap_or(&[]);
    let shdrs = &elf.shdrs;
    // Names are compared in place against the few names wanted, so sections that all name one long
    // string cost no more than real ones.
    let names = Names::new(strtab);

    let mut text_info_offs: Vec<usize> = Vec::new();
    for s in shdrs.iter() {
        let is_text = match kernel {
            None => names.starts_with(s.name, b".text."),
            Some(want) => names.is(s.name, b".text.", want),
        };
        if is_text {
            crate::push(&mut text_info_offs, s.header_off + 44)?;
        }
    }
    if text_info_offs.is_empty() {
        return Err(Fail::Refused);
    }

    // In Python's order (reschedule._set_regcount_bytes_py): the section table and its names come from the
    // input, every sh_info is patched first, and only then are the symbol tables and the attribute records read,
    // from the patched bytes, each matching count written as soon as it is found. So a header or a count that
    // overlaps a record or a symbol table changes what is read next exactly as it does there.
    let mut out = Vec::new();
    put(&mut out, cubin)?;
    for &info_off in &text_info_offs {
        let info = u32_at(&out, info_off).unwrap();
        if info >> 24 != 0 {
            let patched = (info & 0x00ff_ffff) | (regcount << 24);
            out[info_off..info_off + 4].copy_from_slice(&patched.to_le_bytes());
        }
    }

    let mut n_non_merc = 0usize;
    // The kernel's symbol index in .symtab and in .nv.merc.symtab, found once each and found again only
    // after a count written into the bytes the lookup read changes them, as reading them afresh would see it.
    let mut sym_found: [Option<SymLookup>; 2] = [None, None];
    // REGCOUNT_PARSE leaves out STRICT_PARSE's section budget (it skips check_align_and_phdr, which real
    // regcount inputs may fail), so a crafted table can point many thousands of `.nv.info` sections at one
    // large body and make the record walk below read it again for each. A real cubin's `.nv.info` sections
    // and symbol tables do not overlap and are each found once, so the bytes walked and the symbol entries
    // looked up stay within about twice the file. Past STRICT_PARSE's budget, refuse.
    let budget = (cubin.len() as u64).saturating_mul(MAX_SECTION_AMPLIFICATION).max(MIN_SECTION_COPY_BUDGET);
    let mut work = 0u64;
    for s in shdrs.iter() {
        let is_global = names.is(s.name, b".nv.info", b"");
        let is_merc = names.is(s.name, b".nv.merc.nv.info", b"");
        let is_per_kernel = match kernel {
            None => names.starts_with(s.name, b".nv.info."),
            Some(want) => names.is(s.name, b".nv.info.", want),
        };
        if !(is_global || is_merc || is_per_kernel) {
            continue;
        }
        let symbol = if (is_global || is_merc) && kernel.is_some() {
            let table_name: &[u8] = if is_global { b".symtab" } else { b".nv.merc.symtab" };
            let slot = &mut sym_found[usize::from(is_merc)];
            if slot.is_none() {
                let found = kernel_sym_index_for_regcount(&out, shdrs, &names, table_name, kernel.unwrap())?;
                // A lookup reads the section headers, the symbol table and its string table.
                work = work
                    .saturating_add(shdrs.len() as u64)
                    .saturating_add(found.read[0].len() as u64)
                    .saturating_add(found.read[1].len() as u64);
                if work > budget {
                    return Err(Fail::Refused);
                }
                *slot = Some(found);
            }
            match slot.as_ref().unwrap().index {
                Some(idx) => Some(idx),
                None => {
                    if is_global {
                        return Err(Fail::Refused);
                    }
                    continue;
                }
            }
        } else {
            None
        };

        let off = usize::try_from(s.offset).map_err(|_| Fail::Refused)?;
        let size = usize::try_from(s.size).map_err(|_| Fail::Refused)?;
        let end = off.checked_add(size).ok_or(Fail::Refused)?;
        if end > out.len() {
            return Err(Fail::Refused);
        }
        work = work.saturating_add(size as u64);
        if work > budget {
            return Err(Fail::Refused);
        }
        let mut pos = off;
        while pos < end {
            if pos + 4 > end {
                return Err(Fail::Refused);
            }
            let fmt = out[pos];
            let attr = out[pos + 1];
            let val = u16_at(&out, pos + 2).unwrap() as usize;
            if !(1..=4).contains(&fmt) {
                return Err(Fail::Refused);
            }
            let payload = if fmt == 4 { val } else { 0 };
            if pos + 4 + payload > end {
                return Err(Fail::Refused);
            }
            if fmt == 4 && attr == EIATTR_REGCOUNT {
                if val != 8 {
                    return Err(Fail::Refused);
                }
                let rec_sym = u32_at(&out, pos + 4).unwrap();
                if symbol.is_none_or(|sym| rec_sym == sym) {
                    n_non_merc += usize::from(!is_merc);
                    let new = regcount.to_le_bytes();
                    // Writing the count already there changes nothing a lookup reads, so keep its answer.
                    if out[pos + 8..pos + 12] != new {
                        out[pos + 8..pos + 12].copy_from_slice(&new);
                        for slot in &mut sym_found {
                            if slot.as_ref().is_some_and(|f| f.read.iter().any(|r| r.start < pos + 12 && pos + 8 < r.end)) {
                                *slot = None;
                            }
                        }
                    }
                }
            }
            pos += 4 + payload;
        }
    }
    if n_non_merc == 0 {
        return Err(Fail::Refused);
    }
    Ok(out)
}

/// The kernel's index in one symbol table, and the byte ranges the lookup read to find it.
struct SymLookup {
    index: Option<u32>,
    read: [std::ops::Range<usize>; 2],
}

fn kernel_sym_index_for_regcount(
    data: &[u8],
    shdrs: &[Shdr],
    names: &Names<'_>,
    table_name: &[u8],
    kernel: &[u8],
) -> Result<SymLookup, Fail> {
    let Some(table) = shdrs.iter().find(|s| names.is(s.name, table_name, b"")) else {
        return Ok(SymLookup { index: None, read: [0..0, 0..0] });
    };
    let off = usize::try_from(table.offset).map_err(|_| Fail::Refused)?;
    let size = usize::try_from(table.size).map_err(|_| Fail::Refused)?;
    let stride = usize::try_from(table.entsize).map_err(|_| Fail::Refused)?;
    let end = off.checked_add(size).ok_or(Fail::Refused)?;
    if stride < 24 || size % stride != 0 || end > data.len() {
        return Err(Fail::Refused);
    }
    let strings = shdrs.get(table.link as usize).ok_or(Fail::Refused)?;
    let so = usize::try_from(strings.offset).map_err(|_| Fail::Refused)?;
    let sn = usize::try_from(strings.size).map_err(|_| Fail::Refused)?;
    let s_end = so.checked_add(sn).ok_or(Fail::Refused)?;
    if s_end > data.len() {
        return Err(Fail::Refused);
    }
    let sym_names = Names::new(&data[so..s_end]);
    let mut match_idx: Option<u32> = None;
    for (idx, pos) in (off..end).step_by(stride).enumerate() {
        let name_off = u32_at(data, pos).unwrap();
        if !sym_names.ends(name_off) {
            return Err(Fail::Refused); // a name with no NUL after it
        }
        if sym_names.is(name_off, kernel, b"") {
            if match_idx.is_some() {
                return Err(Fail::Refused);
            }
            match_idx = Some(u32::try_from(idx).map_err(|_| Fail::Refused)?);
        }
    }
    Ok(SymLookup { index: match_idx, read: [off..end, so..s_end] })
}

/// In-memory ELF64 cubin dump: `.text.*` offsets, kernel metadata, `.nv.info*`, `.nv.constant2.*`.
/// Non-CUDA or non-ELF64 inputs return `Outside` so fatbins/host binaries fall back to `cuda-edit dump`.
/// Wire format `CPDC` v1:
/// Header: `b"CPDC"`, `u32 version=1`, `u32 sm`, `u16 e_type`, `u8 has_global_info`, `u8 pad=0`,
/// `u64 global_info_off`, `u64 global_info_size`, `u32 n_kernels`.
/// Per kernel: `u32 name_len`, `name_bytes`, `u32 sym_index`, `u8 is_entry`, `u8 sh_info_regcount`,
/// `u8 has_info`, `u8 has_const2`, `i32 eiattr_regcount`,
/// `u64 text_off`, `u64 text_size`, `u64 info_off`, `u64 info_size`,
/// `u64 const2_off`, `u64 const2_size`, `u64 const2_align`.
pub fn dump_cubin_mem(cubin: &[u8]) -> Result<Vec<u8>, Fail> {
    if cubin.len() < 64
        || &cubin[..4] != b"\x7fELF"
        || cubin[4] != ELFCLASS64
        || cubin[5] != ELFDATA2LSB
        || u16_at(cubin, 18) != Some(EM_CUDA)
    {
        return Err(Fail::Outside);
    }
    let elf = Elf64View::parse(cubin, &STRICT_PARSE)?;

    // Names borrow the file's bytes; only a name that is not UTF-8 is copied. A crafted table can point
    // thousands of sections at one long name, so the copies may not add up to more than the file itself.
    let mut names: Vec<Cow<'_, str>> = Vec::new();
    reserve(&mut names, elf.shdrs.len())?;
    // Reading, checking and hashing a name costs its length, so sections all naming one long string cost
    // sections times its length. A real cubin stores every name in its string table, at most a few
    // sharing a suffix, so the names read stay far below 64 times the file; past that, refuse.
    let mut copied = 0usize;
    let mut name_bytes_read = 0usize;
    for i in 0..elf.shdrs.len() {
        let raw = elf.section_name_bytes(i);
        name_bytes_read = name_bytes_read.saturating_add(raw.len());
        if name_bytes_read > cubin.len().saturating_mul(64) {
            return Err(Fail::Refused);
        }
        names.push(try_lossy_cow(raw, &mut copied, cubin.len())?);
    }
    let mut first: HashMap<&str, usize> = HashMap::new();
    first.try_reserve(names.len()).map_err(|_| Fail::OutOfMemory)?;
    for (i, n) in names.iter().enumerate().rev() {
        first.insert(n.as_ref(), i);
    }

    // Reject SHN_XINDEX in the symbol table, found by type as Cubin::parse finds it (the first SHT_SYMTAB), so
    // a renamed one is checked too; it also answers is_entry.
    let symtab_bytes: &[u8] = match elf.shdrs.iter().position(|sh| sh.kind == SHT_SYMTAB) {
        Some(i) => {
            let b = elf.section_bytes(i).ok_or(Fail::Refused)?;
            if b.chunks_exact(24).any(|sym| u16_at(sym, 6).unwrap() == SHN_XINDEX) {
                return Err(Fail::Refused);
            }
            b
        }
        None => &[],
    };

    let mut regcounts: HashMap<u32, u32> = HashMap::new();
    let global_info = match first.get(".nv.info").copied() {
        Some(gi) => {
            let sh = &elf.shdrs[gi];
            if sh.kind == SHT_NOBITS || (sh.flags & SHF_COMPRESSED) != 0 {
                None
            } else if let Some(body) = elf.section_bytes(gi) {
                let mut pos = 0usize;
                while let Some(hdr) = body.get(pos..pos.saturating_add(4)) {
                    let fmt = hdr[0];
                    let attr = hdr[1];
                    if !(1..=4).contains(&fmt) {
                        break;
                    }
                    if fmt == 4 {
                        let len = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                        let start = pos + 4;
                        let Some(end) = start.checked_add(len).filter(|&e| e <= body.len()) else {
                            break;
                        };
                        if attr == EIATTR_REGCOUNT && len >= 8 {
                            let sym = u32_at(body, start).unwrap();
                            let val = u32_at(body, start + 4).unwrap();
                            regcounts.try_reserve(1).map_err(|_| Fail::OutOfMemory)?;
                            regcounts.insert(sym, val);
                        }
                        pos = end;
                    } else {
                        pos += 4;
                    }
                }
                Some((sh.offset, sh.size))
            } else {
                None
            }
        }
        None => None,
    };

    // Each kernel's name is written out. A real cubin stores each kernel's section name once, so the
    // names written cannot pass the file's size; sections sharing one long name could, so refuse that.
    let mut kernel_indices: Vec<usize> = Vec::new();
    let mut kernel_name_bytes = 0usize;
    for (i, n) in names.iter().enumerate() {
        if n.starts_with(".text.") {
            let sh = &elf.shdrs[i];
            if sh.kind == SHT_NOBITS || (sh.flags & SHF_COMPRESSED) != 0 {
                return Err(Fail::Outside);
            }
            kernel_name_bytes = kernel_name_bytes.saturating_add(n.len() - ".text.".len());
            if kernel_name_bytes > cubin.len() {
                return Err(Fail::Refused);
            }
            crate::push(&mut kernel_indices, i)?;
        }
    }

    let sm = elf.sm_arch();
    let mut out = Vec::new();
    put(&mut out, b"CPDC")?;
    put(&mut out, &1u32.to_le_bytes())?;
    put(&mut out, &sm.to_le_bytes())?;
    put(&mut out, &elf.e_type.to_le_bytes())?;
    if let Some((gi_off, gi_size)) = global_info {
        put(&mut out, &[1u8, 0u8])?;
        put(&mut out, &gi_off.to_le_bytes())?;
        put(&mut out, &gi_size.to_le_bytes())?;
    } else {
        put(&mut out, &[0u8, 0u8])?;
        put(&mut out, &0u64.to_le_bytes())?;
        put(&mut out, &0u64.to_le_bytes())?;
    }
    put_count(&mut out, kernel_indices.len())?;

    let mut sec_key = String::new();
    let find_prefixed = |scratch: &mut String, prefix: &str, kname: &str| -> Result<Option<usize>, Fail> {
        scratch.clear();
        let need = prefix.len().saturating_add(kname.len());
        scratch.try_reserve(need).map_err(|_| Fail::OutOfMemory)?;
        scratch.push_str(prefix);
        scratch.push_str(kname);
        Ok(first.get(scratch.as_str()).copied())
    };

    for i in kernel_indices {
        let kname = &names[i][".text.".len()..];
        let sh = &elf.shdrs[i];
        let sym_index = sh.info & 0x00ff_ffff;
        let is_entry = symtab_bytes
            .get((sym_index as usize).saturating_mul(24)..(sym_index as usize).saturating_mul(24).saturating_add(24))
            .is_some_and(|s| (s[5] & 0x10) != 0);
        let sh_info_regcount = (sh.info >> 24) as u8;
        let reg = regcounts.get(&sym_index).map(|&v| v as i32).unwrap_or(-1);

        let info_sec = find_prefixed(&mut sec_key, ".nv.info.", kname)?.and_then(|idx| {
            let s = &elf.shdrs[idx];
            if s.kind == SHT_NOBITS || (s.flags & SHF_COMPRESSED) != 0 {
                None
            } else {
                Some((s.offset, s.size))
            }
        });
        let const2_sec = find_prefixed(&mut sec_key, ".nv.constant2.", kname)?.and_then(|idx| {
            let s = &elf.shdrs[idx];
            if s.kind == SHT_NOBITS || (s.flags & SHF_COMPRESSED) != 0 {
                None
            } else {
                Some((s.offset, s.size, s.addralign))
            }
        });

        put_count(&mut out, kname.len())?;
        put(&mut out, kname.as_bytes())?;
        put(&mut out, &sym_index.to_le_bytes())?;
        put(&mut out, &[
            is_entry as u8,
            sh_info_regcount,
            info_sec.is_some() as u8,
            const2_sec.is_some() as u8,
        ])?;
        put(&mut out, &reg.to_le_bytes())?;
        put(&mut out, &sh.offset.to_le_bytes())?;
        put(&mut out, &sh.size.to_le_bytes())?;
        let (ioff, isize) = info_sec.unwrap_or((0, 0));
        put(&mut out, &ioff.to_le_bytes())?;
        put(&mut out, &isize.to_le_bytes())?;
        let (c2off, c2size, c2align) = const2_sec.unwrap_or((0, 0, 0));
        put(&mut out, &c2off.to_le_bytes())?;
        put(&mut out, &c2size.to_le_bytes())?;
        put(&mut out, &c2align.to_le_bytes())?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elf64::SHT_NULL;

    fn make_cubin(sm: u8, text: &[u8], info: &[u8], kernel_info: &[u8]) -> Vec<u8> {
        let mut names = b"\0.shstrtab\0.strtab\0.symtab\0.text.k\0.nv.info\0.nv.info.k\0".to_vec();
        let sh_strtab = 1u32;
        let sh_str = 11u32;
        let sh_sym = 19u32;
        let sh_text = 27u32;
        let sh_nvinfo = 35u32;
        let sh_knvinfo = 44u32;

        let strtab = b"\0k\0".to_vec();
        let mut symtab = vec![0u8; 48];
        symtab[24..28].copy_from_slice(&1u32.to_le_bytes()); // st_name = "k"
        symtab[28] = 0x12; // STB_GLOBAL | STT_FUNC
        symtab[29] = 0x10; // STO_CUDA_ENTRY
        symtab[30..32].copy_from_slice(&4u16.to_le_bytes()); // st_shndx = 4 (.text.k)
        symtab[40..48].copy_from_slice(&(text.len() as u64).to_le_bytes());

        let mut f = vec![0u8; 64];
        f[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', ELFCLASS64, ELFDATA2LSB, EV_CURRENT]);
        f[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        f[18..20].copy_from_slice(&EM_CUDA.to_le_bytes());
        f[0x30..0x34].copy_from_slice(&((sm as u32) << 8).to_le_bytes());
        f[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());

        let off_names = f.len() as u64;
        f.extend_from_slice(&names);
        let off_str = f.len() as u64;
        f.extend_from_slice(&strtab);
        let off_sym = f.len() as u64;
        f.extend_from_slice(&symtab);
        let off_text = f.len() as u64;
        f.extend_from_slice(text);
        let off_info = f.len() as u64;
        f.extend_from_slice(info);
        let off_kinfo = f.len() as u64;
        f.extend_from_slice(kernel_info);

        let shoff = f.len() as u64;
        f[0x28..0x30].copy_from_slice(&shoff.to_le_bytes());
        f[0x3c..0x3e].copy_from_slice(&7u16.to_le_bytes());
        f[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());

        let mut push_sh = |nm: u32, kind: u32, flags: u64, off: u64, size: u64, link: u32, info: u32, align: u64, es: u64| {
            let mut h = [0u8; 64];
            h[0..4].copy_from_slice(&nm.to_le_bytes());
            h[4..8].copy_from_slice(&kind.to_le_bytes());
            h[8..16].copy_from_slice(&flags.to_le_bytes());
            h[24..32].copy_from_slice(&off.to_le_bytes());
            h[32..40].copy_from_slice(&size.to_le_bytes());
            h[40..44].copy_from_slice(&link.to_le_bytes());
            h[44..48].copy_from_slice(&info.to_le_bytes());
            h[48..56].copy_from_slice(&align.to_le_bytes());
            h[56..64].copy_from_slice(&es.to_le_bytes());
            f.extend_from_slice(&h);
        };
        push_sh(0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0);
        push_sh(sh_strtab, 3, 0, off_names, names.len() as u64, 0, 0, 1, 0);
        push_sh(sh_str, 3, 0, off_str, strtab.len() as u64, 0, 0, 1, 0);
        push_sh(sh_sym, 2, 0, off_sym, symtab.len() as u64, 2, 1, 8, 24);
        push_sh(sh_text, SHT_PROGBITS, 6, off_text, text.len() as u64, 3, (16u32 << 24) | 1, 128, 0);
        push_sh(sh_nvinfo, 0x7000_0000, 0, off_info, info.len() as u64, 3, 0, 4, 0);
        push_sh(sh_knvinfo, 0x7000_0000, 0, off_kinfo, kernel_info.len() as u64, 3, 4, 4, 0);
        let _ = &mut names;
        f
    }

    fn regcount_attr(sym: u32, count: u32) -> Vec<u8> {
        let mut v = vec![4u8, EIATTR_REGCOUNT, 8, 0];
        v.extend_from_slice(&sym.to_le_bytes());
        v.extend_from_slice(&count.to_le_bytes());
        v
    }

    /// The FFI reads ELF headers as the originals' strict scan does (Elf::scan_headers_strict). Two
    /// crafted inputs main's port answered differently: 2000 sections all covering the same 4 KiB
    /// (8 MB of copies from a 132 KB file), which main copied and the originals refuse, and a header
    /// whose section-name index is SHN_XINDEX with no sections, which main refused and the originals
    /// read as a cubin with no kernels.
    #[test]
    fn strict_header_reads_match_the_originals_on_crafted_input() {
        let mut bomb = vec![0u8; 4096];
        bomb[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1]);
        bomb[18..20].copy_from_slice(&190u16.to_le_bytes()); // EM_CUDA
        bomb[0x28..0x30].copy_from_slice(&4096u64.to_le_bytes()); // e_shoff
        bomb[0x34..0x36].copy_from_slice(&64u16.to_le_bytes());
        bomb[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        bomb[0x3c..0x3e].copy_from_slice(&2000u16.to_le_bytes());
        for i in 0..2000 {
            let mut sh = [0u8; 64];
            if i > 0 {
                sh[4..8].copy_from_slice(&1u32.to_le_bytes()); // SHT_PROGBITS at offset 0
                sh[32..40].copy_from_slice(&4096u64.to_le_bytes());
            }
            bomb.extend_from_slice(&sh);
        }
        assert_eq!(dump_cubin_mem(&bomb), Err(Fail::Refused));

        let mut empty = vec![0u8; 64];
        empty[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1]);
        empty[18..20].copy_from_slice(&190u16.to_le_bytes());
        empty[0x34..0x36].copy_from_slice(&64u16.to_le_bytes());
        empty[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        empty[0x3e..0x40].copy_from_slice(&0xffffu16.to_le_bytes()); // e_shstrndx = SHN_XINDEX
        let dumped = dump_cubin_mem(&empty).unwrap();
        assert_eq!(&dumped[..4], b"CPDC");
        assert_eq!(u32_at(&dumped, 32), Some(0)); // no kernels
    }

    /// 200 empty `.text.` sections all named by one 4,000-byte string: main wrote the name 200 times,
    /// 800 KB of output from a 17 KB file, and the output grows as sections times name length. The
    /// names written may not pass the file's size, so this is refused; a real cubin stays far inside.
    #[test]
    fn names_written_and_read_are_bounded_by_the_file_size() {
        let mut names = b"\0.text.".to_vec();
        names.extend(std::iter::repeat_n(b'a', 4000));
        names.push(0);
        let n_text = 200usize;
        let shoff = 64 + names.len().next_multiple_of(8);
        let mut f = vec![0u8; shoff];
        f[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', ELFCLASS64, ELFDATA2LSB, EV_CURRENT]);
        f[18..20].copy_from_slice(&EM_CUDA.to_le_bytes());
        f[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
        f[0x34..0x36].copy_from_slice(&64u16.to_le_bytes());
        f[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        f[0x3c..0x3e].copy_from_slice(&((2 + n_text) as u16).to_le_bytes());
        f[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes()); // e_shstrndx
        f[64..64 + names.len()].copy_from_slice(&names);
        let mut sh = [0u8; 64];
        f.extend_from_slice(&sh); // SHT_NULL
        sh[4..8].copy_from_slice(&3u32.to_le_bytes()); // SHT_STRTAB, unnamed
        sh[24..32].copy_from_slice(&64u64.to_le_bytes());
        sh[32..40].copy_from_slice(&(names.len() as u64).to_le_bytes());
        f.extend_from_slice(&sh);
        let mut text = [0u8; 64];
        text[0..4].copy_from_slice(&1u32.to_le_bytes()); // sh_name: ".text.aaaa..."
        text[4..8].copy_from_slice(&SHT_PROGBITS.to_le_bytes()); // empty, at offset 0
        for _ in 0..n_text {
            f.extend_from_slice(&text);
        }
        assert!(n_text * 4000 > f.len());
        assert_eq!(dump_cubin_mem(&f), Err(Fail::Refused));

        // Sections that are not kernels cost their names' reading all the same: 1,000 sections naming one
        // 8,000-byte string read 8 MB of names from a 72 KB file, which main read in full (65,535 sections
        // and a 4 MB name take minutes). Past 64 times the file the dump refuses.
        let (n_plain, name_len) = (1000usize, 8000usize);
        let mut plain = f[..64].to_vec(); // the same ELF header; the name is no longer ".text."
        plain.push(0);
        plain.extend(std::iter::repeat_n(b'a', name_len));
        plain.push(0);
        let names_len = plain.len() - 64;
        plain.resize(plain.len().next_multiple_of(8), 0);
        let plain_shoff = plain.len() as u64;
        plain[0x28..0x30].copy_from_slice(&plain_shoff.to_le_bytes());
        plain[0x3c..0x3e].copy_from_slice(&((2 + n_plain) as u16).to_le_bytes());
        let mut sh = [0u8; 64];
        plain.extend_from_slice(&sh); // SHT_NULL
        sh[4..8].copy_from_slice(&3u32.to_le_bytes()); // SHT_STRTAB, unnamed
        sh[24..32].copy_from_slice(&64u64.to_le_bytes());
        sh[32..40].copy_from_slice(&(names_len as u64).to_le_bytes());
        plain.extend_from_slice(&sh);
        for _ in 0..n_plain {
            plain.extend_from_slice(&text); // sh_name 1: the 8,000-byte name
        }
        assert!(n_plain * name_len > 64 * plain.len());
        assert_eq!(dump_cubin_mem(&plain), Err(Fail::Refused));

        // With one such section the name is written once and the dump goes on as before.
        let mut one = f[..shoff + 3 * 64].to_vec();
        one[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes());
        let dumped = dump_cubin_mem(&one).unwrap();
        assert_eq!(u32_at(&dumped, 32), Some(1));
        assert_eq!(u32_at(&dumped, 36), Some(4000));
    }

    /// An sm_120 EM_CUDA ELF: section 0, `.shstrtab`, `named` sections of type `kind` naming
    /// `extra[i].0` (name offsets into `names`), then `n` SHT_NULL sections all named at offset 1.
    fn crafted(names: &[u8], extra: &[(u32, u32, u64, u64, u32, u64)], n: usize, tail: &[u8]) -> Vec<u8> {
        let shoff = (64 + names.len() + tail.len()).next_multiple_of(8);
        let mut f = vec![0u8; shoff];
        f[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', ELFCLASS64, ELFDATA2LSB, EV_CURRENT]);
        f[16..18].copy_from_slice(&2u16.to_le_bytes());
        f[18..20].copy_from_slice(&EM_CUDA.to_le_bytes());
        f[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
        f[0x30..0x34].copy_from_slice(&(120u32 << 8).to_le_bytes());
        f[0x34..0x36].copy_from_slice(&64u16.to_le_bytes());
        f[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        f[0x3c..0x3e].copy_from_slice(&((2 + extra.len() + n) as u16).to_le_bytes());
        f[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        f[64..64 + names.len()].copy_from_slice(names);
        f[64 + names.len()..64 + names.len() + tail.len()].copy_from_slice(tail);
        let header = |name: u32, kind: u32, off: u64, size: u64, link: u32, es: u64| {
            let mut sh = [0u8; 64];
            sh[0..4].copy_from_slice(&name.to_le_bytes());
            sh[4..8].copy_from_slice(&kind.to_le_bytes());
            sh[24..32].copy_from_slice(&off.to_le_bytes());
            sh[32..40].copy_from_slice(&size.to_le_bytes());
            sh[40..44].copy_from_slice(&link.to_le_bytes());
            sh[56..64].copy_from_slice(&es.to_le_bytes());
            sh
        };
        f.extend_from_slice(&[0u8; 64]);
        f.extend_from_slice(&header(0, 3, 64, names.len() as u64, 0, 0));
        for &(name, kind, off, size, link, es) in extra {
            f.extend_from_slice(&header(name, kind, off, size, link, es));
        }
        for _ in 0..n {
            f.extend_from_slice(&header(1, SHT_NULL, 0, 0, 0, 0));
        }
        f
    }

    /// `names` of "\0" then `len` bytes of 'a' then "\0", the string every crafted section names.
    fn one_long_name(len: usize) -> Vec<u8> {
        let mut names = vec![0u8];
        names.extend(std::iter::repeat_n(b'a', len));
        names.push(0);
        names
    }

    /// 8,000 sections all naming one 2 MiB string: patch_words scanned each name to its NUL (17 GB of
    /// reading) before finding no kernel. A name longer than ".text.k" cannot match, so it is read no
    /// further; the answer, no such kernel, is the same.
    #[test]
    fn patch_words_reads_names_only_as_far_as_a_match_could_go() {
        let f = crafted(&one_long_name(2 << 20), &[], 8000, &[]);
        let patch = [0u8; 40];
        let t = std::time::Instant::now();
        assert_eq!(patch_words(&f, b"k", &patch), Err(Fail::Refused));
        assert!(t.elapsed().as_secs_f64() < 1.0, "took {:?}", t.elapsed());
    }

    /// The same 8,000 sections for set_regcount_mem, which scanned every name to its NUL twice over.
    /// Names are now compared in place, and the answer, no `.text.k`, is the same.
    #[test]
    fn set_regcount_compares_names_in_place() {
        let f = crafted(&one_long_name(2 << 20), &[], 8000, &[]);
        let t = std::time::Instant::now();
        assert_eq!(set_regcount_mem(&f, Some(b"k"), 32), Err(Fail::Refused));
        assert!(t.elapsed().as_secs_f64() < 1.0, "took {:?}", t.elapsed());
    }

    /// 8,000 `.nv.info` sections and a 200,000-symbol `.symtab`: each `.nv.info` looked the kernel up
    /// in the whole table again (1.6e9 symbol reads). The index is now found once, and the answer is
    /// the same: no regcount record names it, so the edit is refused.
    #[test]
    fn set_regcount_finds_the_kernel_symbol_once() {
        let names = b"\0.shstrtab\0.text.k\0.nv.info\0.symtab\0.strtab\0";
        let strtab = b"\0k\0";
        let n_syms = 200_000usize;
        let mut tail = strtab.to_vec();
        tail.resize(8, 0);
        let sym_at = (64 + names.len() + tail.len()) as u64;
        let mut syms = vec![0u8; 24 * n_syms];
        syms[24 * (n_syms - 1)..24 * (n_syms - 1) + 4].copy_from_slice(&1u32.to_le_bytes()); // "k"
        tail.extend_from_slice(&syms);
        let str_at = 64 + names.len() as u64;
        // sections 2 .text.k, 3 .symtab (linked to 4), 4 .strtab, then 8,000 .nv.info
        let mut extra = vec![
            (11, SHT_PROGBITS, 0, 0, 0, 0),
            (28, SHT_SYMTAB, sym_at, 24 * n_syms as u64, 4, 24),
            (36, 3, str_at, strtab.len() as u64, 0, 0),
        ];
        extra.extend(std::iter::repeat_n((19, 0x7000_0000, 0, 0, 0, 0), 8000));
        let f = crafted(names, &extra, 0, &tail);
        let t = std::time::Instant::now();
        assert_eq!(set_regcount_mem(&f, Some(b"k"), 32), Err(Fail::Refused));
        assert!(t.elapsed().as_secs_f64() < 1.0, "took {:?}", t.elapsed());
    }

    /// An 8 MiB file whose 65,536 `.nv.info` headers (extended section numbering) all cover one 4 MiB body
    /// of 4-byte records `01 00 00 00`: the record walk read the body once per header, 6.9e10 steps over
    /// minutes, before finding no regcount record. Walking more than STRICT_PARSE's section budget now
    /// refuses, and the answer, refused, is the same.
    #[test]
    fn set_regcount_walks_records_within_the_section_budget() {
        let names = b"\0.shstrtab\0.text.k\0.nv.info\0";
        let (body_len, n_info) = (4usize << 20, 65_536usize);
        let body_at = (64 + names.len()).next_multiple_of(8);
        let shoff = body_at + body_len;
        let shnum = 3 + n_info;
        let mut f = vec![0u8; shoff];
        f[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', ELFCLASS64, ELFDATA2LSB, EV_CURRENT]);
        f[16..18].copy_from_slice(&2u16.to_le_bytes());
        f[18..20].copy_from_slice(&EM_CUDA.to_le_bytes());
        f[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
        f[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        // e_shnum 0: the count is section 0's sh_size
        f[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        f[64..64 + names.len()].copy_from_slice(names);
        for rec in f[body_at..].chunks_exact_mut(4) {
            rec[0] = 1;
        }
        let header = |name: u32, kind: u32, off: u64, size: u64| {
            let mut sh = [0u8; 64];
            sh[0..4].copy_from_slice(&name.to_le_bytes());
            sh[4..8].copy_from_slice(&kind.to_le_bytes());
            sh[24..32].copy_from_slice(&off.to_le_bytes());
            sh[32..40].copy_from_slice(&size.to_le_bytes());
            sh
        };
        f.extend_from_slice(&header(0, SHT_NULL, 0, shnum as u64));
        f.extend_from_slice(&header(1, 3, 64, names.len() as u64));
        f.extend_from_slice(&header(11, SHT_PROGBITS, 0, 0)); // .text.k, empty, sh_info 0
        for _ in 0..n_info {
            f.extend_from_slice(&header(19, 0x7000_0000, body_at as u64, body_len as u64));
        }
        assert!((n_info * body_len) as u64 > 1000 * f.len() as u64);
        let t = std::time::Instant::now();
        assert_eq!(set_regcount_mem(&f, None, 32), Err(Fail::Refused));
        assert!(t.elapsed().as_secs_f64() < 2.0, "took {:?}", t.elapsed());
    }

    /// 20,000 `.nv.info` sections that each hold one REGCOUNT record for the kernel, written over the
    /// `.symtab` of 200,000 symbols, with the count already 32: each write dropped the cached kernel index
    /// although it changed no byte, so every section looked the kernel up again (4e9 symbol reads).
    /// Only a write that changes bytes drops it now, and the output, the input unchanged, is the same.
    #[test]
    fn set_regcount_keeps_the_symbol_when_a_write_changes_nothing() {
        let names = b"\0.shstrtab\0.text.k\0.nv.info\0.symtab\0.strtab\0";
        let strtab = b"\0k\0";
        let n_syms = 200_000usize;
        let kernel_sym = (n_syms - 1) as u32;
        let mut tail = strtab.to_vec();
        tail.resize(8, 0);
        let sym_at = 64 + names.len() + tail.len();
        let mut syms = vec![0u8; 24 * n_syms];
        syms[24 * (n_syms - 1)..24 * (n_syms - 1) + 4].copy_from_slice(&1u32.to_le_bytes()); // "k"
        syms[12..24].copy_from_slice(&regcount_attr(kernel_sym, 32)); // over symbol 0's st_value and st_size
        tail.extend_from_slice(&syms);
        let str_at = 64 + names.len() as u64;
        // sections 2 .text.k, 3 .symtab (linked to 4), 4 .strtab, then 20,000 .nv.info on the record
        let mut extra = vec![
            (11, SHT_PROGBITS, 0, 0, 0, 0),
            (28, SHT_SYMTAB, sym_at as u64, 24 * n_syms as u64, 4, 24),
            (36, 3, str_at, strtab.len() as u64, 0, 0),
        ];
        extra.extend(std::iter::repeat_n((19, 0x7000_0000, sym_at as u64 + 12, 12, 0, 0), 20_000));
        let f = crafted(names, &extra, 0, &tail);
        let t = std::time::Instant::now();
        assert_eq!(set_regcount_mem(&f, Some(b"k"), 32), Ok(f.clone()));
        assert!(t.elapsed().as_secs_f64() < 2.0, "took {:?}", t.elapsed());
    }

    /// 4,000 `.nv.info` sections, each one REGCOUNT record placed inside the kernel's `.strtab`, whose
    /// 8 MiB tail holds no NUL. Each write changes the string table, so the next section looks the
    /// kernel up again, and each lookup scans that tail: 3.2e10 bytes before the answer. The work
    /// budget counted only the symbol table, not the string table each lookup reads; it counts both
    /// now and refuses after a few lookups.
    #[test]
    fn set_regcount_charges_the_string_table_each_lookup_reads() {
        let names = b"\0.shstrtab\0.text.k\0.nv.info\0.symtab\0.strtab\0";
        let (n_info, long) = (4000usize, 8usize << 20);
        let str_at = 64 + names.len();
        let mut strtab = b"\0k\0".to_vec();
        for _ in 0..n_info {
            strtab.extend_from_slice(&regcount_attr(1, 32));
        }
        strtab.resize(strtab.len() + long, b'x');
        let sym_at = (str_at + strtab.len()).next_multiple_of(8);
        let mut tail = strtab.clone();
        tail.resize(sym_at - str_at, 0);
        let mut syms = vec![0u8; 48];
        syms[24..28].copy_from_slice(&1u32.to_le_bytes()); // symbol 1 is "k"
        tail.extend_from_slice(&syms);
        // sections 2 .text.k, 3 .symtab (linked to 4), 4 .strtab, then the .nv.info sections
        let mut extra = vec![
            (11, SHT_PROGBITS, 0, 0, 0, 0),
            (28, SHT_SYMTAB, sym_at as u64, 48, 4, 24),
            (36, 3, str_at as u64, strtab.len() as u64, 0, 0),
        ];
        for i in 0..n_info {
            extra.push((19, 0x7000_0000, (str_at + 3 + 12 * i) as u64, 12, 0, 0));
        }
        let f = crafted(names, &extra, 0, &tail);
        let t = std::time::Instant::now();
        assert_eq!(set_regcount_mem(&f, Some(b"k"), 33), Err(Fail::Refused));
        assert!(t.elapsed().as_secs_f64() < 2.0, "took {:?}", t.elapsed());
    }

    #[test]
    fn the_cuinfo_note_is_found_past_other_notes() {
        let nvidia = |sm: u8| [&[12, 0, 0, 0, 8, 0, 0, 0, 0xe8, 3, 0, 0][..], b"NVIDIA Corp\0", &[2, 0, sm, 0, 0x87, 0, 0, 0]].concat();
        let other = [&[6, 0, 0, 0, 5, 0, 0, 0, 7, 0, 0, 0][..], b"other\0\0\0", &[1, 2, 3, 4, 5, 0, 0, 0]].concat();
        assert_eq!(note_sm(&nvidia(107)), Some(107));
        assert_eq!(note_sm(&[other.clone(), nvidia(107)].concat()), Some(107));
        assert_eq!(note_sm(&[nvidia(120), nvidia(107)].concat()), Some(107));
        assert_eq!(note_sm(&other), None);
        assert_eq!(note_sm(&nvidia(107)[..20]), None);
    }

    #[test]
    fn ptxas_target_decides_over_the_virtual_sm() {
        let note = |kind: u32, desc: &[u8]| {
            let mut out = [12u32, desc.len() as u32, kind].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
            out.extend_from_slice(b"NVIDIA Corp\0");
            out.extend_from_slice(desc);
            out.resize(out.len().next_multiple_of(4), 0);
            out
        };
        let cuinfo = |sm: u8| note(1000, &[2, 0, sm, 0, 0x87, 0, 0, 0]);
        // ptxas's layout: six u32 fields (the second the object name's offset, the sixth the options'), then strings
        let tkinfo_named = |options: &[u8], object: &[u8]| {
            let fields: Vec<u8> = [2u32, 8 + options.len() as u32, 1, 0, 0, 7].iter().flat_map(|w| w.to_le_bytes()).collect();
            note(2000, &[&fields[..], b"\0ptxas\0", options, b"\0", object, b"\0"].concat())
        };
        let tkinfo = |options: &[u8]| tkinfo_named(options, b"");
        // Section 2 .note.nv.cuinfo naming `virtual_sm`, then one .note.nv.tkinfo section per entry, with the
        // header saying sm_120.
        let names = b"\0.shstrtab\0.note.nv.cuinfo\0.note.nv.tkinfo\0";
        let image_with = |virtual_sm: u8, tks: &[Vec<u8>]| {
            let mut tail = cuinfo(virtual_sm);
            let mut extra = vec![(11, 7, 64 + names.len() as u64, tail.len() as u64, 0, 0)];
            for tk in tks {
                extra.push((27, 7, (64 + names.len() + tail.len()) as u64, tk.len() as u64, 0, 0));
                tail.extend_from_slice(tk);
            }
            crafted(names, &extra, 0, &tail)
        };
        let image = |tks: &[Vec<u8>]| image_with(107, tks);
        let targets = |f: &[u8]| noted_targets(&Elf64View::parse(f, &STRICT_PARSE).unwrap());
        // nvcc -gencode arch=compute_107,code=sm_120: real sm_120 code whose cuinfo says 107.
        let older_ptx = image(&[tkinfo(b"-v  -lineinfo  -arch sm_120 ")]);
        assert_eq!(targets(&older_ptx), vec![120]);
        assert!(editable_elf(&older_ptx, &STRICT_PARSE).is_ok());
        // ptxas built sm_107a code, then the header was relabelled: refused, whichever tkinfo section says so,
        // and whatever another string of the note says. cuinfo says 120 here, so only tkinfo can refuse.
        for relabelled in [
            image_with(120, &[tkinfo(b"-arch sm_107a")]),
            image_with(120, &[tkinfo(b"-arch sm_120"), tkinfo(b"-arch sm_107a")]),
            image_with(120, &[tkinfo_named(b"-arch sm_107a", b"object -arch sm_120")]),
        ] {
            assert!(matches!(editable_elf(&relabelled, &STRICT_PARSE), Err(Fail::Refused)));
        }
        assert!(editable_elf(&image_with(120, &[tkinfo(b"-xxx sm_107a")]), &STRICT_PARSE).is_ok());
        // Without a well-formed target in tkinfo, cuinfo decides.
        assert_eq!(targets(&image(&[tkinfo(b"-v -O3")])), vec![107]);
        assert_eq!(targets(&image(&[tkinfo(b"-arch sm_120foo")])), vec![107]);
        let nines = [&b"-arch sm_"[..], &[b'9'; 5000]].concat();
        for (options, sm) in [
            (&b"-arch=sm_107f"[..], Some(107)),
            (b"--gpu-name sm_107", Some(107)),
            (b"-arch\tsm_107a", Some(107)),
            (b"-v\x0b-arch sm_107a", Some(107)),
            (b"-arch sm_107a -arch sm_120a", Some(120)),
            (b"-archsm_107a", None),
            (b"x-arch sm_107a", None),
            (b"-arch==sm_120", None),
            (b"-arch sm_4294967296", None),
            (&nines, None),
        ] {
            assert_eq!(ptxas_target(&tkinfo(options)[24..]), sm);
        }
    }

    #[test]
    fn both_elf_abis_allow_inspection_but_only_supported_targets_allow_edits() {
        for sm in [89].iter().chain(CUDA_ONLY_SMS).copied() {
            for abi in [7, 8] {
                let mut c = make_cubin(sm, &[0; 16], &regcount_attr(1, 16), &[]);
                c[8] = abi;
                let flags = if abi == 7 { [sm, 89] } else { [89, sm] };
                c[0x30..0x32].copy_from_slice(&flags);
                assert_eq!(u32_at(&dump_cubin_mem(&c).unwrap(), 8), Some(u32::from(sm)));
                let mut patch = [0; 40];
                patch[24] = 1;
                let edits = [patch_words(&c, b"k", &patch), set_regcount_mem(&c, Some(b"k"), 32)];
                for edit in edits {
                    if CUDA_ONLY_SMS.contains(&sm) {
                        assert_eq!(edit, Err(Fail::Refused));
                    } else {
                        assert_ne!(edit.unwrap(), c);
                    }
                }
            }
        }
    }

    #[test]
    fn patch_regcount_dump_nvinfo_and_brx_contracts() {
        let mut text = vec![0u8; 32];
        text[0] = 0x18;
        text[16] = 0x18;
        let c = make_cubin(120, &text, &regcount_attr(1, 16), &[]);
        let mut rep = [0u8; 16];
        rep[0] = 0x22;
        let mut patch = Vec::new();
        patch.extend_from_slice(&16u64.to_le_bytes());
        patch.extend_from_slice(&text[16..32]);
        patch.extend_from_slice(&rep);
        let out = patch_words(&c, b"k", &patch).unwrap();
        assert_ne!(out, c);
        assert_eq!(out.len(), c.len());

        // sm_75 control bit flip refused
        let mut c75 = c.clone();
        c75[0x31] = 75;
        let mut ctrl_rep = [0u8; 16];
        ctrl_rep[0] = 0x18;
        ctrl_rep[15] = 0x10; // control bit
        let mut ctrl_patch = Vec::new();
        ctrl_patch.extend_from_slice(&0u64.to_le_bytes());
        ctrl_patch.extend_from_slice(&text[0..16]);
        ctrl_patch.extend_from_slice(&ctrl_rep);
        assert_eq!(patch_words(&c75, b"k", &ctrl_patch), Err(Fail::Refused));

        let c2 = make_cubin(120, &[0u8; 32], &regcount_attr(1, 16), &[1, 0x04, 0, 0]);
        let updated = set_regcount_mem(&c2, Some(b"k"), 32).unwrap();
        let dumped = dump_cubin_mem(&updated).unwrap();
        assert_eq!(&dumped[..4], b"CPDC");
        assert_eq!(u32_at(&dumped, 4), Some(1));
        assert_eq!(u32_at(&dumped, 8), Some(120));
        assert_eq!(u32_at(&dumped, 32), Some(1)); // 1 kernel
        let kname_len = u32_at(&dumped, 36).unwrap() as usize;
        assert_eq!(&dumped[40..40 + kname_len], b"k");
        let meta = 40 + kname_len;
        assert_eq!(dumped[meta + 5], 32); // sh_info_regcount
        assert_eq!(u32_at(&dumped, meta + 8), Some(32)); // eiattr_regcount

        let mut info = regcount_attr(1, 24);
        info.extend_from_slice(&[3, 0x05, 0x40, 0x00]); // HVAL
        let parsed = nvinfo_parse(&info).unwrap();
        assert_eq!(&parsed[..4], b"CPNI");
        assert_eq!(u32_at(&parsed, 8), Some(2));
        // truncated SVAL refused
        assert_eq!(nvinfo_parse(&[4, 0x2f, 8, 0, 1, 2]), Err(Fail::Refused));

        // BRX on sm_120 with disp = -0x20 (-32 bytes -> imm/4 = -8)
        let imm_field: u64 = ((-8i64) as u64) & ((1u64 << 56) - 1);
        let low = (imm_field & 0xff) as u128;
        let high = (imm_field >> 8) as u128;
        let w = (BRX_OPCODE as u128) | (low << 16) | (high << 34);
        let got = brx_imm(&w.to_le_bytes(), 120).unwrap();
        assert_eq!(got[0], 1);
        assert_eq!(u64_at(&got, 1).map(|v| v as i64), Some(-32));
        // On sm_80, low bits [16,24) non-zero -> None (valid=0)
        let got80 = brx_imm(&w.to_le_bytes(), 80).unwrap();
        assert_eq!(got80[0], 0);

        // e_shstrndx == 0 with shnum > 0 is accepted by REGCOUNT_PARSE (0-indexed shstrtab).
        let mut sh0_names = c2.clone();
        sh0_names[0x3e..0x40].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(
            Elf64View::parse(&sh0_names, &REGCOUNT_PARSE).map(|v| v.shstrndx),
            Ok(Some(0))
        );

        // STRICT_PARSE / dump_cubin_mem rejects overlapping-section amplification and bad phdr.
        let mut bad_phdr = c.clone();
        bad_phdr[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        bad_phdr[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes());
        bad_phdr[0x20..0x28].copy_from_slice(&(c.len() as u64).to_le_bytes());
        assert_eq!(dump_cubin_mem(&bad_phdr), Err(Fail::Refused));

        let mut bomb = vec![0u8; 64];
        bomb[..6].copy_from_slice(&[0x7f, b'E', b'L', b'F', ELFCLASS64, ELFDATA2LSB]);
        bomb[16..20].copy_from_slice(&[2, 0, 190, 0]);
        bomb[0x28..0x30].copy_from_slice(&64u64.to_le_bytes());
        bomb[0x34..0x36].copy_from_slice(&64u16.to_le_bytes());
        bomb[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        let n_sec = 513usize;
        bomb[0x3c..0x3e].copy_from_slice(&(n_sec as u16).to_le_bytes());
        let sec_size = (n_sec as u64 + 1) * 64;
        for i in 0..n_sec {
            let mut sh = [0u8; 64];
            if i > 0 {
                sh[4..8].copy_from_slice(&SHT_PROGBITS.to_le_bytes());
                sh[32..40].copy_from_slice(&sec_size.to_le_bytes());
            }
            bomb.extend_from_slice(&sh);
        }
        assert_eq!(dump_cubin_mem(&bomb), Err(Fail::Refused));
    }
}
