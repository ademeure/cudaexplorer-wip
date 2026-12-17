// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Relocation validation for copied pieces and shell relocation rewriting.

use std::io;

use crate::dwarf_line;
use crate::elf::{self, Rel, Rela};

use super::err;
use super::plan::{Input, Plan};
use super::spec::Piece;
use super::symbols::Symbols;

/// Refuse a source whose copied range has relocations: the copy would need them, and nothing
/// here can apply them. That covers a relocation applied to the range and a pointer to code in it
/// (a non-debug relocation whose target lands there).
pub(super) fn check_source_relocations(src: &Input, p: &Piece, i: usize) -> io::Result<()> {
    let (lo, hi) = (p.offset as u64, p.offset as u64 + p.len as u64);
    for (ri, s) in src.cb.elf.sections.iter().enumerate() {
        let h = &s.header;
        let name = src.cb.elf.section_name(ri);
        let relocations = h.sh_type == elf::SHT_RELA || h.sh_type == elf::SHT_REL;
        if name.starts_with(".nv.merc.") || !relocations {
            continue;
        }
        let offsets: Vec<(u64, u32, i64)> = if h.sh_type == elf::SHT_RELA {
            src.cb
                .elf
                .relas(ri)
                .iter()
                .map(|r| (r.r_offset, r.r_sym, r.r_addend))
                .collect()
        } else {
            src.cb
                .elf
                .rels(ri)
                .iter()
                .map(|r| (r.r_offset, r.r_sym, 0))
                .collect()
        };
        let target = h.sh_info as usize;
        let tname = src.cb.elf.section_name(target);
        let debug = tname.starts_with(".debug") || tname.starts_with(".nv_debug");
        for (off, sym, addend) in offsets {
            if target == src.k.text_section && off >= lo && off < hi {
                return Err(err(format!(
                    "piece {i}: {name} relocates offset {off:#x} of {}, inside the copied range \
                     {lo:#x}..{hi:#x}",
                    src.what
                )));
            }
            let in_text = src
                .symbols
                .get(sym as usize)
                .filter(|s| s.st_shndx as usize == src.k.text_section)
                .map(|s| elf::rela_target(s.st_value, addend));
            if let Some(t) = in_text {
                if !debug && t >= lo as i64 && t < hi as i64 {
                    return Err(err(format!(
                        "piece {i}: {name} holds a pointer to offset {t:#x} of {}, inside the \
                         copied range {lo:#x}..{hi:#x}",
                        src.what
                    )));
                }
            }
        }
    }
    Ok(())
}

/// The shell's relocations that apply to its text follow their rows (and go with dropped rows),
/// and a relocation whose target is shell code (`S + A` with `S` in the text) is re-aimed at
/// where that code lands. The debug sections' relocations follow their own rewrites, and the
/// Mercury ones are emptied.
pub(super) fn move_shell_relocations(work: &mut Cubin, plan: &Plan, syms: &Symbols) -> io::Result<()> {
    let shell = &plan.shell;
    let text = shell.k.text_section;
    let old_len = shell.text().len() as i64;
    let new_len = plan.text.len() as i64;
    for ri in 0..shell.cb.elf.sections.len() {
        let h = &shell.cb.elf.sections[ri].header;
        let name = shell.cb.elf.section_name(ri);
        let target = h.sh_info as usize;
        let tname = shell.cb.elf.section_name(target);
        let is_rela = h.sh_type == elf::SHT_RELA;
        if (!is_rela && h.sh_type != elf::SHT_REL)
            || name.starts_with(".nv.merc.")
            || tname.starts_with(".debug")
            || tname.starts_with(".nv_debug")
        {
            continue;
        }
        let mut records: Vec<Rela> = if is_rela {
            shell.cb.elf.relas(ri)
        } else {
            shell
                .cb
                .elf
                .rels(ri)
                .into_iter()
                .map(|r| Rela {
                    r_offset: r.r_offset,
                    r_sym: r.r_sym,
                    r_type: r.r_type,
                    r_addend: 0,
                })
                .collect()
        };
        let mut kept = Vec::with_capacity(records.len());
        for mut r in records.drain(..) {
            if target == text {
                let off32 = u32::try_from(r.r_offset).ok();
                match off32.and_then(|o| plan.shell_map(o)) {
                    Some(n) => r.r_offset = n as u64,
                    None => continue, // its row was dropped
                }
            }
            let s = r.r_sym as usize;
            if syms.dropped.get(s) == Some(&true) {
                return Err(err(format!(
                    "{name} names `{}`, which compose drops (its code or bytes are gone)",
                    shell.names[s]
                )));
            }
            let old = shell.symbols.get(s).ok_or_else(|| {
                err(format!(
                    "{name} names symbol {s}, which is past {}'s symbol table",
                    shell.what
                ))
            })?;
            if is_rela && old.st_shndx as usize == text {
                let t = elf::rela_target(old.st_value, r.r_addend);
                if (0..=old_len).contains(&t) {
                    let nt = if t == old_len {
                        new_len
                    } else {
                        plan.shell_map(t as u32).ok_or_else(|| {
                            err(format!(
                                "{name} points at shell offset {t:#x}, which no shell piece keeps"
                            ))
                        })? as i64
                    };
                    let new_sym = syms.list.get(s).ok_or_else(|| {
                        err(format!("{name} names missing symbol {s}"))
                    })?;
                    r.r_addend = elf::rela_addend(nt, new_sym.st_value);
                }
            }
            kept.push(r);
        }
        let bytes = if is_rela {
            dwarf_line::write_relas(&kept)
        } else {
            let mut b = vec![0u8; kept.len() * Rel::SIZE];
            for (i, r) in kept.iter().enumerate() {
                Rel {
                    r_offset: r.r_offset,
                    r_sym: r.r_sym,
                    r_type: r.r_type,
                }
                .write(&mut b[i * Rel::SIZE..(i + 1) * Rel::SIZE]);
            }
            b
        };
        if bytes != shell.cb.elf.sections[ri].data {
            work.set_section_data(ri, bytes);
        }
    }
    Ok(())
}

use crate::cubin::Cubin;
