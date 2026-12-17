// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Suspended sm_75 refuses changed control bits 105–127, row counts,
//! or kernel membership; identical controls pass. This mirrors
//! rsi_core.edit_suspension.SUSPENDED_EDIT_ARCHS, reading the SM from the e_flags
//! byte at 0x30 for ELF ABI versions 1 to 7 (CUDA 12 and older), else at 0x31.
//! An L4 fuzz found wrong sm_89 conservative edits; the fp64 fix
//! lifted sm_89/sm_80 (L4/A100 0/300 wrong). sm_75 awaits T4 silicon.

use std::collections::BTreeMap;
use std::io;

use crate::elf::{ElfHeader, SectionHeader, SHT_NOBITS, SHT_NULL};

/// The exporter sets these targets for both Rust crates and rsi_core.distribution.
pub const CUDA_ONLY_SMS: &[u8] = &[107];

/// The refusal for a CUDA-only target, the same sentence as rsi_core.distribution.CUDA_ONLY_REASON.
pub const CUDA_ONLY_REASON: &str = "Vera Rubin (sm_107a) supports CUDA compilation and disassembly \
only, because it has not had enough hardware validation and is kept as an independent test of whether \
the inference and measurement approach developed on earlier architectures generalises.";

/// Parsing and extracting a cubin remain available. Check the actual input
/// architecture before any operation that rewrites code or launch metadata.
pub(crate) fn require_editable(sm: u32) -> Result<(), String> {
    if cuda_only(sm) {
        Err(CUDA_ONLY_REASON.to_string())
    } else {
        Ok(())
    }
}

fn cuda_only(sm: u32) -> bool {
    CUDA_ONLY_SMS.iter().any(|&n| u32::from(n) == sm)
}

/// The descriptions of NVIDIA's notes of type `kind` in a note section, in order. A note that does
/// not fit the section ends the walk.
fn nvidia_notes(section: &[u8], kind: usize) -> impl Iterator<Item = &[u8]> {
    let word = move |at: usize| -> Option<usize> {
        let bytes = section.get(at..at.checked_add(4)?)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?) as usize)
    };
    let mut next = Some(0usize);
    std::iter::from_fn(move || loop {
        let at = next?;
        next = None;
        let (namesz, descsz) = (word(at)?, word(at.checked_add(4)?)?);
        let desc = at
            .checked_add(12)?
            .checked_add(namesz.checked_add(3)? / 4 * 4)?;
        let body = section.get(desc..desc.checked_add(descsz)?)?;
        next = desc.checked_add(descsz.checked_add(3)? / 4 * 4);
        if word(at + 8)? == kind && section.get(at + 12..at + 12 + namesz) == Some(b"NVIDIA Corp\0")
        {
            return Some(body);
        }
    })
}

/// The virtual SM that a `.note.nv.cuinfo` section records: NVIDIA's note of type 1000, whose
/// description holds the SM as a u16 at byte 2. Every note in the section is read, and a CUDA-only
/// SM in any of them wins over the others.
pub fn cuinfo_sm(section: &[u8]) -> Option<u32> {
    let sms: Vec<u32> = nvidia_notes(section, 1000)
        .filter_map(|desc| {
            Some(u32::from(u16::from_le_bytes(
                desc.get(2..4)?.try_into().ok()?,
            )))
        })
        .collect();
    let first = sms.iter().copied().find(|&sm| sm != 0);
    sms.into_iter().find(|&sm| cuda_only(sm)).or(first)
}

/// The SMs that ptxas was told to build for, one per NVIDIA note of type 2000 in a
/// `.note.nv.tkinfo` section whose options name one ([`ptxas_target`]).
pub fn tkinfo_sms(section: &[u8]) -> Vec<u32> {
    nvidia_notes(section, 2000)
        .filter_map(ptxas_target)
        .collect()
}

/// The SM that a tkinfo description's options give ptxas, as rsi_core.edit_suspension.ptxas_target
/// reads it. The description is six u32 fields and then NUL-terminated strings; the sixth field is
/// the options string's offset into them. The last `-arch` or `--gpu-name` option counts
/// (`-arch sm_120a` or `-arch=sm_120a`), and a value that is not an SM as ptxas spells it
/// (`sm_` and two or three digits, then `a`, `f` or nothing) names no target.
pub fn ptxas_target(desc: &[u8]) -> Option<u32> {
    let at = u32::from_le_bytes(desc.get(20..24)?.try_into().ok()?) as usize;
    let options = desc.get(24..)?.get(at..)?;
    let options = &options[..options.iter().position(|&b| b == 0)?];
    let words: Vec<&[u8]> = options
        .split(|b| b" \t\n\r\x0b\x0c".contains(b))
        .filter(|word| !word.is_empty())
        .collect();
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
    let digits = sm
        .strip_suffix(b"a")
        .or_else(|| sm.strip_suffix(b"f"))
        .unwrap_or(sm);
    if !(2..=3).contains(&digits.len()) || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

/// `header_sm`, unless the notes say the code was built for a CUDA-only target. That target then
/// wins, so changing the ELF header does not lift its limits. `cuinfo` and `tkinfo` are the bodies
/// of every section of that name. The target is the SM ptxas was told to build for
/// (`.note.nv.tkinfo`); `.note.nv.cuinfo` records only the virtual (PTX) SM, which differs for code
/// built from older PTX, so it decides only when no tkinfo note names a target.
pub fn target_sm(header_sm: u32, cuinfo: &[&[u8]], tkinfo: &[&[u8]]) -> u32 {
    let built: Vec<u32> = tkinfo.iter().flat_map(|s| tkinfo_sms(s)).collect();
    let noted: Vec<u32> = if built.is_empty() {
        cuinfo.iter().filter_map(|s| cuinfo_sm(s)).collect()
    } else {
        built
    };
    noted
        .into_iter()
        .find(|&sm| cuda_only(sm))
        .unwrap_or(header_sm)
}

/// The bodies of an ELF64 image's sections named `name` (given with its NUL), read through the raw
/// section table. A section that holds no bytes (`SHT_NULL`, `SHT_NOBITS`) or runs past the image is
/// left out, as the parsed models leave them.
fn raw_sections<'a>(d: &'a [u8], name: &[u8]) -> Vec<&'a [u8]> {
    let Ok(eh) = ElfHeader::parse_at(d, 0) else {
        return Vec::new();
    };
    let (shoff, shentsize) = (eh.e_shoff as usize, eh.e_shentsize as usize);
    let sh = |i: usize| SectionHeader::parse(d, shoff.checked_add(i.checked_mul(shentsize)?)?).ok();
    let Some(names) = sh(eh.e_shstrndx as usize).map(|h| h.sh_offset as usize) else {
        return Vec::new();
    };
    (0..eh.e_shnum as usize)
        .filter_map(|i| {
            let h = sh(i)?;
            let start = names.checked_add(h.sh_name as usize)?;
            let no_bytes = h.sh_type == SHT_NULL || h.sh_type == SHT_NOBITS;
            if d.get(start..start.checked_add(name.len())?)? != name || no_bytes {
                return None;
            }
            let off = h.sh_offset as usize;
            d.get(off..off.checked_add(h.sh_size as usize)?)
        })
        .collect()
}

/// SMs whose schedule-changing edits are suspended.
pub const SUSPENDED_SMS: &[u8] = &[75];

/// The refusal reason for an image whose section table main's reader could not read.
const UNREAD: &str = "a kernel section does not read";

/// How many times its file's length all section names together may read; see [`text_sections`].
const NAME_BUDGET_FILE_LENGTHS: usize = 8;

/// The SM of an ELF64 cubin from `e_flags`, using `e_ident[EI_ABIVERSION]` (`1..=7` -> offset
/// `0x30`, else `0x31`), if non-zero. A CUDA-only target the notes record wins ([`target_sm`]).
pub fn cubin_sm(d: &[u8]) -> Option<u8> {
    if d.len() < 0x34 || &d[..4] != b"\x7fELF" || d[4] != 2 {
        return None;
    }
    let e_flags = u32::from_le_bytes(d[0x30..0x34].try_into().ok()?);
    let cuinfo = raw_sections(d, b".note.nv.cuinfo\0");
    let tkinfo = raw_sections(d, b".note.nv.tkinfo\0");
    let sm = target_sm(crate::elf::sm_from_e_flags(d[8], e_flags), &cuinfo, &tkinfo) as u8;
    (sm != 0).then_some(sm)
}

/// `.text.<name>` -> bytes of an ELF64 image; None when it does not read.
///
/// It reads the file and section headers through the crate's ELF records but not
/// `Elf::parse`, which copies every section body and refuses images this guard
/// must judge (a CUDA shared-memory section reaching past the file, an odd
/// alignment, a bad program header). Every section's name must read up to its NUL,
/// so a name past the file or with no terminator refuses the image instead of
/// reading as "" and dropping its section from the comparison. Only a `.text.`
/// body is read, and it is borrowed. The one stricter case than main's reader is
/// a section header cut short by the end of the file, which now refuses.
///
/// A name may run to the next NUL anywhere in the file, so crafted headers that all name one long
/// run of bytes would cost the section count times its length. The names together may read at
/// most [`NAME_BUDGET_FILE_LENGTHS`] times the file's length, and past that the image refuses,
/// naming the section and the byte its name starts at. The `.text.` bodies `check_cubin` compares
/// share the same budget. nvcc's names all sit in `.shstrtab`, which shares a name's bytes among at
/// most a few sections, and its bodies do not overlap, so real input stays far below the budget.
///
/// The error is the reason `check_cubin` gives: [`UNREAD`] for every case main's reader refused.
fn text_sections(d: &[u8]) -> Result<BTreeMap<String, &[u8]>, String> {
    let unread = || UNREAD.to_string();
    let eh = ElfHeader::parse_at(d, 0).map_err(|_| unread())?;
    let shoff = eh.e_shoff as usize;
    let shentsize = eh.e_shentsize as usize;
    let shnum = eh.e_shnum as usize;
    let shstrndx = eh.e_shstrndx as usize;
    if shentsize < SectionHeader::SIZE || shstrndx >= shnum {
        return Err(unread());
    }
    let sh = |i: usize| -> Option<SectionHeader> {
        let at = shoff.checked_add(i.checked_mul(shentsize)?)?;
        SectionHeader::parse(d, at).ok()
    };
    let names = sh(shstrndx).ok_or_else(unread)?.sh_offset as usize;
    let budget = d.len().saturating_mul(NAME_BUDGET_FILE_LENGTHS);
    let mut name_bytes_read = 0usize;
    let mut out = BTreeMap::new();
    for i in 0..shnum {
        let h = sh(i).ok_or_else(unread)?;
        let start = names.checked_add(h.sh_name as usize).ok_or_else(unread)?;
        let tail = d.get(start..).ok_or_else(unread)?;
        let window = &tail[..tail.len().min(budget.saturating_sub(name_bytes_read))];
        let Some(len) = window.iter().position(|&c| c == 0) else {
            if window.len() == tail.len() {
                return Err(unread()); // no NUL before the end of the file
            }
            return Err(format!(
                "section {i}'s name at byte {start:#x} runs past the {budget} bytes all names may \
                 read, {NAME_BUDGET_FILE_LENGTHS} times the file's length"
            ));
        };
        name_bytes_read += len + 1;
        let nm = String::from_utf8_lossy(&d[start..start + len]).into_owned();
        if nm.starts_with(".text.") {
            let body: &[u8] = if h.sh_type == SHT_NOBITS {
                &[]
            } else {
                let off = h.sh_offset as usize;
                off.checked_add(h.sh_size as usize)
                    .and_then(|end| d.get(off..end))
                    .ok_or_else(unread)?
            };
            // check_cubin compares each body, so the bodies share the budget: crafted headers that
            // all cover the whole file would otherwise cost the section count times its length.
            name_bytes_read = name_bytes_read.saturating_add(body.len());
            if name_bytes_read > budget {
                return Err(format!(
                    "section {i} ({nm}), with {} body bytes, takes the names and .text. bodies past the \
                     {budget} bytes they may read, {NAME_BUDGET_FILE_LENGTHS} times the file's length",
                    body.len()
                ));
            }
            out.insert(nm, body);
        }
    }
    Ok(out)
}

fn ctrl_fields(text: &[u8]) -> Vec<u64> {
    text.chunks_exact(16)
        .filter_map(|r| {
            let bytes = <[u8; 8]>::try_from(r.get(8..16)?).ok()?;
            Some(u64::from_le_bytes(bytes) >> 41)
        })
        .collect()
}

fn refusal(msg: String) -> io::Error {
    io::Error::other(msg)
}

/// Refuse `out` when it is a cubin of a suspended SM whose kernels' control
/// fields or row counts differ from `base` (the input it was made from).
pub fn check_cubin(base: &[u8], out: &[u8]) -> io::Result<()> {
    if !CUDA_ONLY_SMS.is_empty() && base != out {
        for sm in [cubin_sm(base), cubin_sm(out)].into_iter().flatten() {
            require_editable(u32::from(sm)).map_err(refusal)?;
        }
    }
    let sm = match cubin_sm(out) {
        Some(s) if SUSPENDED_SMS.contains(&s) => s,
        _ => return Ok(()),
    };
    let msg = format!(
        "sm_{sm} schedule edits are suspended (KI-327). Changes to control bits \
         or instruction count still need hardware validation on this architecture."
    );
    let (b, o) = match (text_sections(base), text_sections(out)) {
        (Ok(b), Ok(o)) => (b, o),
        (Err(why), _) | (_, Err(why)) => {
            return Err(refusal(format!("{msg} ({why}); nothing written")))
        }
    };
    for name in b.keys().chain(o.keys()) {
        let (bt, ot) = match (b.get(name), o.get(name)) {
            (Some(bt), Some(ot)) => (*bt, *ot),
            _ => {
                return Err(refusal(format!(
                    "{msg} (cuda-edit would add or remove {name}); nothing written"
                )))
            }
        };
        if bt == ot {
            continue;
        }
        let (bc, oc) = (ctrl_fields(bt), ctrl_fields(ot));
        if bc != oc {
            let n =
                bc.iter().zip(&oc).filter(|(x, y)| x != y).count() + bc.len().abs_diff(oc.len());
            return Err(refusal(format!(
                "{msg} (cuda-edit would change {n} control word(s) of {name}); nothing written"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(owner: &[u8], kind: u32, desc: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for word in [owner.len() as u32, desc.len() as u32, kind] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        for part in [owner, desc] {
            out.extend_from_slice(part);
            out.resize(out.len().next_multiple_of(4), 0);
        }
        out
    }

    /// An ELF64 image whose header names `header_sm` (ABI 8) and whose `.note.nv.cuinfo` holds `notes`.
    fn image(header_sm: u8, notes: &[u8]) -> Vec<u8> {
        image_with(header_sm, &[(b".note.nv.cuinfo", notes)])
    }

    /// An ELF64 image whose header names `header_sm` (ABI 8), with a `.shstrtab` and one note
    /// section (SHT_NOTE) per `(name, body)`.
    fn image_with(header_sm: u8, sections: &[(&[u8], &[u8])]) -> Vec<u8> {
        let mut names = b"\0.shstrtab\0".to_vec();
        let mut table = vec![(0u32, 0u32, 0u64, 0u64), (1, 3, 0, 0)];
        let mut body = Vec::new();
        for (name, notes) in sections {
            table.push((names.len() as u32, 7, body.len() as u64, notes.len() as u64));
            names.extend_from_slice(name);
            names.push(0);
            body.extend_from_slice(notes);
            body.resize(body.len().next_multiple_of(8), 0);
        }
        let start = 64 + names.len().next_multiple_of(8) as u64;
        table[1].3 = names.len() as u64;
        table[1].2 = 64;
        for entry in &mut table[2..] {
            entry.2 += start;
        }
        let shoff = start as usize + body.len();
        let mut d = vec![0u8; 64];
        d[..6].copy_from_slice(b"\x7fELF\x02\x01");
        d[8] = 8;
        d[0x31] = header_sm;
        d[0x28..0x30].copy_from_slice(&(shoff as u64).to_le_bytes());
        d[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        d[0x3c..0x3e].copy_from_slice(&(table.len() as u16).to_le_bytes());
        d[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        d.extend_from_slice(&names);
        d.resize(start as usize, 0);
        d.extend_from_slice(&body);
        for (name, kind, offset, size) in table {
            let mut sh = [0u8; 64];
            sh[..4].copy_from_slice(&name.to_le_bytes());
            sh[4..8].copy_from_slice(&kind.to_le_bytes());
            sh[24..32].copy_from_slice(&offset.to_le_bytes());
            sh[32..40].copy_from_slice(&size.to_le_bytes());
            d.extend_from_slice(&sh);
        }
        d
    }

    /// NVIDIA's tkinfo note for a ptxas run with `options`, laid out as ptxas writes it: six u32
    /// fields, the second the object name's offset and the sixth the options' offset into the
    /// strings that follow. The object name is `object`.
    fn tkinfo_named(options: &[u8], object: &[u8]) -> Vec<u8> {
        let strings = [&b"\0ptxas\0"[..], options, b"\0", object, b"\0"].concat();
        let object_at = 8 + options.len() as u32;
        let mut desc: Vec<u8> = [2u32, object_at, 1, 0, 0, 7]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        desc.extend_from_slice(&strings);
        note(b"NVIDIA Corp\0", 2000, &desc)
    }

    fn tkinfo(options: &[u8]) -> Vec<u8> {
        tkinfo_named(options, b"")
    }

    fn cuinfo(sm: u16) -> Vec<u8> {
        let desc: Vec<u8> = [2u16, sm, 0x87, 0]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        note(b"NVIDIA Corp\0", 1000, &desc)
    }

    #[test]
    fn a_cuda_only_note_outranks_a_changed_header() {
        assert_eq!(cubin_sm(&image(120, &cuinfo(120))), Some(120));
        assert_eq!(cubin_sm(&image(107, &cuinfo(107))), Some(107));
        // The header says sm_120, but the toolchain recorded sm_107: the edit gates see sm_107.
        assert_eq!(cubin_sm(&image(120, &cuinfo(107))), Some(107));
        // An unrelated note, or NVIDIA's own for another SM, before it does not hide it.
        for before in [
            note(b"other\0", 7, &[1, 2, 3, 4, 5]),
            cuinfo(120),
            cuinfo(0),
        ] {
            assert_eq!(
                cubin_sm(&image(120, &[before, cuinfo(107)].concat())),
                Some(107)
            );
        }
        // A note for a supported target, another owner's or another type's leaves the header alone.
        assert_eq!(cubin_sm(&image(120, &cuinfo(100))), Some(120));
        let desc = [2, 0, 107, 0, 0x87, 0, 0, 0];
        assert_eq!(
            cubin_sm(&image(120, &note(b"other\0", 1000, &desc))),
            Some(120)
        );
        assert_eq!(
            cubin_sm(&image(120, &note(b"NVIDIA Corp\0", 99, &desc))),
            Some(120)
        );
        assert_eq!(require_editable(107), Err(CUDA_ONLY_REASON.to_string()));
        assert!(require_editable(120).is_ok());
    }

    #[test]
    fn ptxas_target_decides_over_the_virtual_sm() {
        let with = |cuinfo_sm: u16, tkinfo_sections: &[Vec<u8>]| {
            let c = cuinfo(cuinfo_sm);
            let mut sections: Vec<(&[u8], &[u8])> = vec![(b".note.nv.cuinfo", &c)];
            sections.extend(
                tkinfo_sections
                    .iter()
                    .map(|t| (&b".note.nv.tkinfo"[..], &t[..])),
            );
            image_with(120, &sections)
        };
        let both = |cuinfo_sm: u16, options: &[u8]| cubin_sm(&with(cuinfo_sm, &[tkinfo(options)]));
        // nvcc -gencode arch=compute_107,code=sm_120: real sm_120 code whose cuinfo says 107.
        assert_eq!(both(107, b"-v  -lineinfo  -arch sm_120 "), Some(120));
        // Code ptxas built for sm_107a stays sm_107 whatever the header and cuinfo say.
        assert_eq!(both(107, b"-arch sm_107a"), Some(107));
        assert_eq!(both(120, b"-arch sm_107a"), Some(107));
        // Every tkinfo section counts, and only the options string is read.
        let two = [tkinfo(b"-arch sm_120"), tkinfo(b"-arch sm_107a")];
        assert_eq!(cubin_sm(&with(120, &two)), Some(107));
        let decoy = tkinfo_named(b"-arch sm_107a", b"object -arch sm_120");
        assert_eq!(cubin_sm(&with(120, &[decoy])), Some(107));
        // A tkinfo note with no target, a malformed one or another owner's leaves the decision to cuinfo.
        assert_eq!(both(107, b"-v -O3"), Some(107));
        assert_eq!(both(107, b"-arch sm_120foo"), Some(107));
        let other = note(b"other\0", 2000, &tkinfo(b"-arch sm_120")[24..]);
        assert_eq!(cubin_sm(&with(107, &[other])), Some(107));
        // A tkinfo section that holds no bytes (SHT_NULL, SHT_NOBITS) or runs past the image is not read.
        for (field, value) in [(4usize, 0u64), (4, 8), (32, u64::MAX)] {
            let mut d = with(107, &[tkinfo(b"-arch sm_120")]);
            let at =
                u64::from_le_bytes(d[0x28..0x30].try_into().unwrap()) as usize + 3 * 64 + field;
            let width = if field == 4 { 4 } else { 8 };
            d[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
            assert_eq!(cubin_sm(&d), Some(107));
        }
        let nines = [&b"-arch sm_"[..], &[b'9'; 5000]].concat();
        for (options, built) in [
            (&b"-arch=sm_107f"[..], vec![107]),
            (b"--gpu-name sm_107", vec![107]),
            (b"-arch\tsm_107a", vec![107]),
            (b"-v\x0b-arch sm_107a", vec![107]),
            (b"-arch sm_107a -arch sm_120a", vec![120]),
            (b"-v -O3", vec![]),
            (b"-archsm_107a", vec![]),
            (b"x-arch sm_107a", vec![]),
            (b"-arch==sm_120", vec![]),
            (b"-arch sm_4294967296", vec![]),
            (b"-arch sm_120 -arch", vec![]),
            (&nines, vec![]),
        ] {
            assert_eq!(tkinfo_sms(&tkinfo(options)), built);
        }
        let mut past_the_strings = tkinfo(b"-arch sm_107a");
        past_the_strings[24 + 20..24 + 24].copy_from_slice(&1000u32.to_le_bytes());
        assert_eq!(tkinfo_sms(&past_the_strings), Vec::<u32>::new());
    }
}
