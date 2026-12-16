// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Same-size instruction patches. Validate the entire batch before changing bytes.

use crate::elf::Elf;
use std::collections::HashSet;
use std::io::{Error, ErrorKind, Result};

/// Addresses are byte offsets within `.text.<kernel>`; words are numeric u128s.
#[derive(Clone, Copy, Debug)]
pub struct WordPatch {
    pub addr: u64,
    pub expected: u128,
    pub word: u128,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, message.into())
}

/// Parse one `address expected_word replacement_word` hexadecimal triple per
/// line. Blank lines are skipped; errors name the 1-based file line.
pub fn parse_words(text: &str) -> Result<Vec<WordPatch>> {
    let words: Vec<WordPatch> = text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| {
            let fields: Vec<_> = line.split_whitespace().collect();
            let bad = || {
                invalid(format!(
                    "patch line {}: expected three unsigned hex values (u64 u128 u128)",
                    i + 1
                ))
            };
            if fields.len() != 3
                || fields.iter().any(|s| {
                    let digits = s.strip_prefix("0x").unwrap_or(s);
                    digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_hexdigit())
                })
            {
                return Err(bad());
            }
            Ok(WordPatch {
                addr: u64::from_str_radix(fields[0].trim_start_matches("0x"), 16)
                    .map_err(|_| bad())?,
                expected: u128::from_str_radix(fields[1].trim_start_matches("0x"), 16)
                    .map_err(|_| bad())?,
                word: u128::from_str_radix(fields[2].trim_start_matches("0x"), 16)
                    .map_err(|_| bad())?,
            })
        })
        .collect::<Result<_>>()?;
    if words.is_empty() {
        return Err(invalid("the patch list has no lines"));
    }
    Ok(words)
}

/// Preserve the raw file image, including padding and trailing data. No ELF
/// reserialization, relocation, scheduling, or instruction encoding is performed.
pub fn patch_words(data: &mut [u8], kernel: &str, patches: &[WordPatch]) -> Result<()> {
    if patches.is_empty() {
        return Err(invalid("empty patch list"));
    }
    if data.get(4..7) != Some(&[2, 1, 1]) || data.get(18..20) != Some(&[190, 0]) {
        return Err(invalid("expected a little-endian ELF64 CUDA cubin"));
    }
    if let Some(sm) = crate::suspended::cubin_sm(data) {
        crate::suspended::require_editable(u32::from(sm)).map_err(invalid)?;
    }
    let scan = Elf::scan_headers_strict(data).map_err(|e| invalid(e.to_string()))?;
    let name = format!(".text.{kernel}");
    // Compare each section's name in place, reading at most `name.len() + 1` bytes of
    // `.shstrtab`, so a crafted table whose headers all name one long string costs the section
    // count, not the count times the string's length. A section with no readable name reads as
    // "", which never matches, and a kernel name holding a NUL matches no section either.
    let want = name.as_bytes();
    let strtab = scan
        .shstrndx
        .and_then(|i| scan.section_data(i).ok())
        .unwrap_or(&[]);
    let is_named = |i: usize| {
        !want.contains(&0)
            && usize::try_from(scan.shdrs[i].sh_name)
                .ok()
                .and_then(|s| strtab.get(s..))
                .is_some_and(|tail| {
                    tail.starts_with(want) && tail.get(want.len()).is_none_or(|&b| b == 0)
                })
    };
    let mut matches = (0..scan.shdrs.len()).filter(|&i| is_named(i));
    let index = matches
        .next()
        .ok_or_else(|| invalid(format!("no section {name}")))?;
    if matches.next().is_some() {
        return Err(invalid(format!("duplicate section {name}")));
    }
    let header = &scan.shdrs[index];
    if header.sh_type != 1 || header.sh_flags & 0x800 != 0 {
        return Err(invalid(format!("{name} is not uncompressed PROGBITS")));
    }
    let start =
        usize::try_from(header.sh_offset).map_err(|_| invalid("section offset overflow"))?;
    let mut seen = HashSet::with_capacity(patches.len());
    for patch in patches {
        if patch.addr % 16 != 0
            || patch
                .addr
                .checked_add(16)
                .is_none_or(|end| end > header.sh_size)
        {
            return Err(invalid(format!(
                "addr {:#x} out of range / unaligned for {name}",
                patch.addr
            )));
        }
        if !seen.insert(patch.addr) {
            return Err(invalid(format!("duplicate address {:#x}", patch.addr)));
        }
        // Elf::scan_headers checked the entire section's file range.
        let offset = start + patch.addr as usize;
        if data[offset..offset + 16] != patch.expected.to_le_bytes() {
            return Err(invalid(format!(
                "file bytes at {offset:#x} do not match the disassembled word"
            )));
        }
    }
    for patch in patches {
        let offset = start + patch.addr as usize;
        data[offset..offset + 16].copy_from_slice(&patch.word.to_le_bytes());
    }
    Ok(())
}
