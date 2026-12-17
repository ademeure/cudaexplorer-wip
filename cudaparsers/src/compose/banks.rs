// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Constant banks (`.nv.constant2.<kernel>`, `.nv.constant3`), section placement and jump-table
//! verification.

use std::io;

use crate::cubin::{Cubin, INSTR_BYTES};
use crate::elf::{self, Section, SectionHeader};
use crate::jumptable;
use crate::nvinfo::{self, attr, Entry};

use super::plan::Plan;
use super::spec::Report;
use super::{err, read_u32_le, BANK_BYTES, SHN_LORESERVE};

/// The sections [`create_banks`] appended, by index in the section table as it is until
/// [`place_banks`] moves them.
#[derive(Default)]
pub(super) struct Banks {
    pub(super) constant3: Option<usize>,
    pub(super) constant2: Option<usize>,
}

/// Append a non-allocated PROGBITS section at the end of the section table, so no existing
/// section index moves (e_flags bits 24..31 hold one of them), and return its index.
/// [`super::unpin_grown_sections`] gives it an offset of its own before relayout.
pub(super) fn append_section(cb: &mut Cubin, name: &str, data: Vec<u8>) -> io::Result<usize> {
    append_section_with(cb, name, 0, 0, 1, data)
}

/// [`append_section`] with the header fields a section needs: its flags, `sh_info` and alignment.
pub(super) fn append_section_with(
    cb: &mut Cubin,
    name: &str,
    sh_flags: u64,
    sh_info: u32,
    sh_addralign: u64,
    data: Vec<u8>,
) -> io::Result<usize> {
    // Compose writes section indices into the 16-bit `e_shstrndx` and `st_shndx` fields, so the table it
    // builds stays below the reserved indices (`compose` refuses a shell that is already there).
    if cb.elf.sections.len() + 1 >= usize::from(SHN_LORESERVE) {
        return Err(err(format!(
            "adding `{name}` would give the cubin {} sections; compose takes fewer than {SHN_LORESERVE:#x}",
            cb.elf.sections.len() + 1
        )));
    }
    let shstr = cb.elf.header.e_shstrndx as usize;
    let shstr_sec = cb
        .elf
        .sections
        .get(shstr)
        .ok_or_else(|| err(format!("invalid e_shstrndx {shstr}")))?;
    let sh_name = shstr_sec.data.len() as u32;
    let mut names = shstr_sec.data.clone();
    names.extend_from_slice(name.as_bytes());
    names.push(0);
    cb.set_section_data(shstr, names);
    cb.elf.sections.push(Section {
        header: SectionHeader {
            sh_name,
            sh_type: elf::SHT_PROGBITS,
            sh_flags,
            sh_addr: 0,
            sh_offset: 0,
            sh_size: data.len() as u64,
            sh_link: 0,
            sh_info,
            sh_addralign,
            sh_entsize: 0,
        },
        data,
        orig_size: 0,
    });
    Ok(cb.elf.sections.len() - 1)
}

/// Create the `.nv.constant3` and `.nv.constant2.<kernel>` that the spec fills and the shell
/// lacks, with the headers nvcc 13.5 writes for sm_100a: PROGBITS aligned to 4, `.nv.constant3`
/// SHF_ALLOC, and `.nv.constant2.<kernel>` SHF_ALLOC | SHF_INFO_LINK with `sh_info` naming the
/// kernel's text. A shell consumer kernel normally has neither, while the functions copied into
/// it bring jump tables and constant tables. nvcc writes no `.nv.info` record for either bank
/// (a kernel built with and without them differs there only in symbol indices), so the section
/// symbols [`super::symbols::plan_symbols`] adds and the load segment [`place_banks`] gives them
/// are all the rest. nvcc's empty `.rela.nv.constant2.<kernel>` is not created, because it holds
/// nothing.
pub(super) fn create_banks(work: &mut Cubin, plan: &Plan, report: &mut Report) -> io::Result<Banks> {
    let k = &plan.shell.k;
    let mut banks = Banks::default();
    let shell_c3 = plan.shell.cb.elf.find_section(".nv.constant3");
    if plan.spec.constant3.is_some() && shell_c3.is_none() {
        let flags = elf::SHF_ALLOC;
        banks.constant3 = Some(append_section_with(
            work,
            ".nv.constant3",
            flags,
            0,
            4,
            vec![],
        )?);
        report.sections_created.push(".nv.constant3".to_string());
    }
    if plan.spec.constant2.is_some() && k.const2_section.is_none() {
        let name = format!(".nv.constant2.{}", k.name);
        let flags = elf::SHF_ALLOC | elf::SHF_INFO_LINK;
        let text = k.text_section as u32;
        banks.constant2 = Some(append_section_with(work, &name, flags, text, 4, vec![])?);
        report.sections_created.push(name);
    }
    Ok(banks)
}

/// Move the created banks to where nvcc puts them, in front of the kernel's text with
/// `.nv.constant3` first (in front of the shell's `.nv.constant2.<kernel>` when only
/// `.nv.constant3` is new), and map them with a read-only PT_LOAD segment as nvcc does: the
/// shell's segment of the neighbouring bank when there is one, so the two banks share one segment
/// as nvcc's do, and else a new segment in front of the text's.
pub(super) fn place_banks(work: &mut Cubin, plan: &Plan, banks: &Banks) -> io::Result<()> {
    let created: Vec<usize> = [banks.constant3, banks.constant2]
        .into_iter()
        .flatten()
        .collect();
    if created.is_empty() {
        return Ok(());
    }
    let k = &plan.shell.k;
    let before = match (banks.constant3, k.const2_section) {
        (Some(_), Some(c2)) => c2,
        _ => k.text_section,
    };
    move_sections(work, &created, before)?;
    let placed: Vec<usize> = (before..before + created.len()).collect();

    // the shell's bank right before or right after the placed ones, and its segment
    let is_bank = |i: usize| {
        let name = work.elf.section_name(i);
        name == ".nv.constant3" || name == format!(".nv.constant2.{}", k.name)
    };
    let next = before + created.len();
    let neighbours: Vec<usize> = before
        .checked_sub(1)
        .into_iter()
        .chain(Some(next))
        .filter(|&i| i < work.elf.sections.len() && is_bank(i))
        .collect();
    let members = &mut work.elf.seg_members;
    let shared = members.iter().position(|m| {
        m.as_ref()
            .is_some_and(|m| m.iter().any(|i| neighbours.contains(i)))
    });
    if let Some(si) = shared {
        if let Some(m) = members[si].as_mut() {
            m.extend(&placed);
            return Ok(());
        }
    }
    // a new segment, in front of the text's
    let text = work
        .elf
        .find_section(&format!(".text.{}", k.name))
        .ok_or_else(|| err(format!("missing .text.{} section", k.name)))?;
    let members = &mut work.elf.seg_members;
    let text_segment = members
        .iter()
        .position(|m| m.as_ref().is_some_and(|m| m.contains(&text)))
        .ok_or_else(|| err("no load segment maps the kernel's text"))?;
    members.insert(text_segment, Some(placed));
    work.elf.segments.insert(
        text_segment,
        elf::Segment {
            p_type: elf::PT_LOAD,
            p_flags: 4, // PF_R
            p_offset: 0,
            p_vaddr: 0,
            p_paddr: 0,
            p_filesz: 0,
            p_memsz: 0,
            p_align: 8,
        },
    );
    Ok(())
}

/// Move the sections `moved` (in this order) to in front of section `before`, and renumber every
/// section index the cubin stores: `e_shstrndx`, each header's `sh_link`, the `sh_info` of a
/// relocation section or an SHF_INFO_LINK one, each `.symtab` symbol's `st_shndx`, and the
/// segments' member lists. e_flags bits 24..31 name a section too (`.note.nv.cuinfo`, which
/// nvcc puts in front of every kernel's text), so a move in front of it is refused, and so is
/// a non-empty `.nv.merc.symtab` (compose has emptied the Mercury sections by now).
fn move_sections(work: &mut Cubin, moved: &[usize], before: usize) -> io::Result<()> {
    let n = work.elf.sections.len();
    let flagged = (work.elf.header.e_flags >> 24) as usize;
    if flagged >= before {
        return Err(err(format!(
            "e_flags names section {flagged}, at or past where a created bank goes ({before})"
        )));
    }
    if let Some(m) = work.elf.find_section(".nv.merc.symtab") {
        if work.elf.sections[m].header.sh_size != 0 {
            return Err(err(
                ".nv.merc.symtab is not empty, so its section indices would go stale",
            ));
        }
    }
    let mut order: Vec<usize> = (0..before).filter(|i| !moved.contains(i)).collect();
    order.extend(moved);
    order.extend((before..n).filter(|i| !moved.contains(i)));
    let mut new_index = vec![0usize; n];
    for (new, &old) in order.iter().enumerate() {
        new_index[old] = new;
    }
    let to = |i: u32, what: &str| -> io::Result<u32> {
        new_index
            .get(i as usize)
            .map(|&j| j as u32)
            .ok_or_else(|| err(format!("{what} names section {i}, which does not exist")))
    };

    let old = std::mem::take(&mut work.elf.sections);
    work.elf.sections = order.iter().map(|&o| old[o].clone()).collect();
    for s in &mut work.elf.sections {
        let h = &mut s.header;
        if h.sh_link != 0 {
            h.sh_link = to(h.sh_link, "an sh_link")?;
        }
        let info_names_section = h.sh_type == elf::SHT_RELA
            || h.sh_type == elf::SHT_REL
            || h.sh_flags & elf::SHF_INFO_LINK != 0;
        if info_names_section && h.sh_info != 0 {
            h.sh_info = to(h.sh_info, "an sh_info")?;
        }
    }
    let shstrndx = work.elf.header.e_shstrndx as u32;
    work.elf.header.e_shstrndx = to(shstrndx, "e_shstrndx")? as u16;
    let mut symbols = work.elf.symbols();
    for s in &mut symbols {
        if s.st_shndx != 0 && s.st_shndx < SHN_LORESERVE {
            s.st_shndx = to(s.st_shndx as u32, "a symbol")? as u16;
        }
    }
    work.set_symbols(&symbols);
    for m in work.elf.seg_members.iter_mut().flatten() {
        for i in m.iter_mut() {
            *i = new_index
                .get(*i)
                .copied()
                .ok_or_else(|| err(format!("segment member names section {}, which does not exist", *i)))?;
        }
    }
    Ok(())
}

/// Write the composer's `.nv.constant2.<kernel>`, the shell's or the one [`create_banks`] made.
/// A relocated table is refused.
pub(super) fn write_constant2(
    work: &mut Cubin,
    plan: &Plan,
    info: &[Entry],
    bytes: Vec<u8>,
) -> io::Result<()> {
    let name = format!(".nv.constant2.{}", plan.shell.k.name);
    let c2 = work
        .elf
        .find_section(&name)
        .ok_or_else(|| err(format!("missing `{name}` section after create_banks")))?;
    if bytes.len() > BANK_BYTES || !bytes.len().is_multiple_of(4) {
        return Err(err(format!(
            "constant2 is {} bytes; a jump table holds whole words, at most {BANK_BYTES}",
            bytes.len()
        )));
    }
    if info.iter().any(|e| e.attr == attr::JUMPTABLE_RELOCS) {
        return Err(err(
            "the kernel carries EIATTR_JUMPTABLE_RELOCS: its table is relocated",
        ));
    }
    for (i, s) in work.elf.sections.iter().enumerate() {
        let h = &s.header;
        if (h.sh_type == elf::SHT_RELA || h.sh_type == elf::SHT_REL)
            && h.sh_info as usize == c2
            && h.sh_size != 0
        {
            return Err(err(format!(
                "{} relocates the jump table; compose does not write a relocated table",
                work.elf.section_name(i)
            )));
        }
    }
    work.set_section_data(c2, bytes);
    Ok(())
}

/// An `LDC Rd, c[bank][Ra+imm]` (LDC_0B82) of sm_100: `(Rd, bank, imm, plain)`, where `plain`
/// says it loads 32 bits (no .U8/.S16/.64) with the default addressing mode. Bit fields from
/// sass-isa's sm_100a schema: opcode 0xb82 in bits 0..12 with bit 91 clear, Rd 16..24, Ra 24..32,
/// imm 38..54 signed, bank 54..59, size 73..76 (4 is 32 bits), mode 78..80 (0 is the default).
/// nvdisasm reads the fixtures' `LDC R6, c[0x2][R5+0x10]` this way. None for another instruction.
fn ldc_operands(word: &[u8]) -> Option<(u8, u32, i32, bool)> {
    let w = u128::from_le_bytes(word.try_into().ok()?);
    let bits = |lo: u32, n: u32| ((w >> lo) & ((1u128 << n) - 1)) as u32;
    if bits(0, 12) != 0xb82 || bits(91, 1) != 0 {
        return None;
    }
    let imm = bits(38, 16) as u16 as i16 as i32;
    let plain = bits(73, 3) == 4 && bits(78, 2) == 0;
    Some((bits(16, 8) as u8, bits(54, 5), imm, plain))
}

/// Where the BRX at `at` reads its jump table: the byte offset of `.nv.constant2.<kernel>` the
/// nearest `LDC Rt, c[0x2][Ri+imm]` before it in its function's pieces (its piece, and those that
/// piece continues) reads at index 0 (`imm`), and that LDC's offset. This is how ptxas 13.5 lowers
/// every `switch` of the sm_100a fixtures and probe kernels (8 tables): `Ri` is the case index
/// times 4, the LDC is the last c[0x2] load before the BRX, and it loads the register the BRX
/// branches on (bits 24..32 of BRX_0949). Anything else refuses, because the table could be read
/// from anywhere.
fn jump_table_offset(plan: &Plan, at: usize, sm: u32) -> io::Result<(u32, usize)> {
    let text = &plan.text;
    let brx = text
        .get(at..at.saturating_add(16))
        .ok_or_else(|| err(format!("the indirect branch at {at:#x} is past the composed text")))?;
    let brxu = (brx[11] >> 3) & 1 == 1; // bit 91
    if sm != 100 || brxu {
        return Err(err(format!(
            "the indirect branch at {at:#x} is a BRXU or is built for sm_{sm}; compose has \
             measured how only an sm_100 BRX reads its jump table"
        )));
    }
    let reg = brx[3];
    let pieces = &plan.spec.pieces;
    let start = match pieces
        .iter()
        .position(|p| at >= p.at as usize && at < (p.at + p.len) as usize)
    {
        Some(i) => pieces[plan.head(i)?].at as usize,
        None => at,
    };
    let load = (start..at)
        .step_by(INSTR_BYTES as usize)
        .rev()
        .find_map(|r| {
            let word = text.get(r..r.saturating_add(16))?;
            match ldc_operands(word) {
                Some((rd, 2, imm, plain)) => Some((r, rd, imm, plain)),
                _ => None,
            }
        });
    match load {
        Some((r, rd, imm, true)) if rd == reg && imm >= 0 => Ok((imm as u32, r)),
        Some((r, rd, imm, plain)) => Err(err(format!(
            "the indirect branch at {at:#x} branches on R{reg}, but the c[0x2] load before it (at \
             {r:#x}) is LDC R{rd} at offset {imm:#x}{}; compose checks a table only where a plain \
             32-bit LDC of the branch's register reads it",
            if plain { "" } else { " with a size or addressing modifier" }
        ))),
        None => Err(err(format!(
            "the indirect branch at {at:#x} has no LDC from c[0x2] before it in its function's \
             pieces, so where it reads its jump table is unknown"
        ))),
    }
}

/// Every BRX of the composed text has a jump-table record, and every record's run is in
/// `.nv.constant2.<kernel>` where the branch reads it: the words `target - (branch + 16) - imm`,
/// with `imm` read from the composed branch, at the offset its LDC reads ([`jump_table_offset`]).
/// A run elsewhere in the bank is not enough: a copied LDC whose offset the composer did not move
/// would read another table.
pub(super) fn check_indirect_branches(work: &Cubin, plan: &Plan, info: &[Entry]) -> io::Result<()> {
    let sm = work.sm_arch();
    let text = &plan.text;
    let mut records = Vec::new();
    for e in info
        .iter()
        .filter(|e| e.attr == attr::INDIRECT_BRANCH_TARGETS)
    {
        records.extend(nvinfo::try_parse_indirect_branch_targets(&e.payload).map_err(err)?);
    }
    for at in (0..text.len()).step_by(INSTR_BYTES as usize) {
        let Some(word) = text.get(at..at + 16) else {
            break;
        };
        if jumptable::is_indirect_branch(word)
            && !records.iter().any(|b| b.branch_offset as usize == at)
        {
            return Err(err(format!(
                "the indirect branch at {at:#x} of the composed text has no \
                 EIATTR_INDIRECT_BRANCH_TARGETS record, so its jump table cannot be checked"
            )));
        }
    }
    if records.is_empty() {
        return Ok(());
    }
    let k = work
        .kernel(&plan.spec.kernel)
        .ok_or_else(|| err(format!("missing kernel `{}`", plan.spec.kernel)))?;
    let c2 = k.const2_section.ok_or_else(|| {
        err(format!(
            "the kernel has indirect branches but no .nv.constant2.{}",
            k.name
        ))
    })?;
    let table = &work.elf.sections[c2].data;
    for b in &records {
        let at = b.branch_offset as usize;
        let word = text.get(at..at.saturating_add(16)).ok_or_else(|| {
            err(format!(
                "the indirect branch record at {at:#x} is outside the composed text"
            ))
        })?;
        let imm = jumptable::brx_imm(word, sm).ok_or_else(|| {
            err(format!(
                "the indirect branch at {at:#x} is not a BRX/BRXU whose immediate decodes on \
                 sm_{sm}, so its jump table cannot be checked"
            ))
        })?;
        let words = jumptable::entries(b.branch_offset, &b.targets, imm).ok_or_else(|| {
            err(format!(
                "the indirect branch at {at:#x}: a target is outside the 32-bit table range"
            ))
        })?;
        let (offset, ldc) = jump_table_offset(plan, at, sm)?;
        let hex = |v: &[u32]| {
            let items: Vec<String> = v.iter().map(|w| format!("{w:#x}")).collect();
            items.join(" ")
        };
        let lo = offset as usize;
        let held = match lo
            .checked_add(4 * words.len())
            .and_then(|hi| table.get(lo..hi))
        {
            Some(b) => (0..b.len())
                .step_by(4)
                .map(|o| read_u32_le(b, o, "constant2"))
                .collect::<io::Result<Vec<u32>>>()?,
            None => Vec::new(),
        };
        if held != words {
            return Err(err(format!(
                "the indirect branch at {at:#x} (BRX imm {imm:#x}) needs the jump-table run {} at \
                 .nv.constant2.{} offset {offset:#x}, where the LDC at {ldc:#x} reads it, but the \
                 {:#x}-byte bank holds {} there",
                hex(&words),
                k.name,
                table.len(),
                if held.is_empty() {
                    "less than the run".to_string()
                } else {
                    hex(&held)
                }
            )));
        }
    }
    Ok(())
}
