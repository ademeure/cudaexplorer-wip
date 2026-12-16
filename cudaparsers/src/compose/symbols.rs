// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Symbol table planning, Mercury section clearing and final symbol index renumbering.

use std::io;

use crate::cubin::Cubin;
use crate::dwarf_line;
use crate::elf::{self, Rel, Symbol};
use crate::nvinfo::{self, attr, Entry, Namespace};

use super::banks::Banks;
use super::info::keyed;
use super::plan::Plan;
use super::spec::Report;
use super::{err, read_u32_le, BANK_BYTES};

/// The composed symbol table while compose builds it: the shell's symbols changed in place, then
/// the new ones. Records keep naming symbols by their index in this list until
/// [`renumber_symbols`] takes the dropped ones out and closes the gaps.
pub(super) struct Symbols {
    pub(super) list: Vec<Symbol>,
    pub(super) names: Vec<String>,
    pub(super) dropped: Vec<bool>,
    /// The symbol each piece names (an index into `list`), if it names one.
    pub(super) of_piece: Vec<Option<usize>>,
    /// Shell symbols that a piece with a `source_symbol` re-points: their shell records go.
    pub(super) replaced: Vec<usize>,
}

pub(super) fn plan_symbols(
    plan: &Plan,
    work: &Cubin,
    banks: &Banks,
    c3_len: Option<usize>,
    report: &mut Report,
) -> io::Result<Symbols> {
    let shell = &plan.shell;
    let text = shell.k.text_section as u16;
    let mut syms = Symbols {
        list: shell.symbols.clone(),
        names: shell.names.clone(),
        dropped: vec![false; shell.symbols.len()],
        of_piece: vec![None; plan.spec.pieces.len()],
        replaced: Vec::new(),
    };
    let shell_sym = syms
        .list
        .get_mut(shell.k.sym_index)
        .ok_or_else(|| err(format!("missing shell kernel symbol {}", shell.k.sym_index)))?;
    shell_sym.st_size = plan.text.len() as u64;
    let in_text_function = |i: usize, s: &Symbol| {
        s.st_shndx == text && i != shell.k.sym_index && s.sym_type() != elf::STT_SECTION
    };

    // a piece that names a shell function re-points it; any other name is a new local function
    for (pi, p) in plan.spec.pieces.iter().enumerate() {
        let Some(name) = &p.symbol else { continue };
        let at = match shell.symbol_index(name) {
            Some(i) if in_text_function(i, &shell.symbols[i]) => {
                syms.list[i].st_value = p.at as u64;
                syms.list[i].st_size = plan.run_len(pi)? as u64;
                report.symbols_moved += 1;
                if p.source_symbol.is_some() {
                    syms.replaced.push(i);
                }
                i
            }
            Some(_) => {
                return Err(err(format!(
                    "piece {pi} names `{name}`, a shell symbol that is not one of the kernel's \
                     in-text functions"
                )))
            }
            None => {
                syms.list.push(Symbol {
                    st_name: 0,
                    st_info: Symbol::set_info(elf::STB_LOCAL, elf::STT_FUNC),
                    st_other: 0,
                    st_shndx: text,
                    st_value: p.at as u64,
                    st_size: plan.run_len(pi)? as u64,
                });
                syms.names.push(name.clone());
                syms.dropped.push(false);
                report.symbols_added.push(name.clone());
                syms.list.len() - 1
            }
        };
        syms.of_piece[pi] = Some(at);
    }

    // every other in-text shell symbol moves with the shell piece that holds its start, or is
    // dropped when no piece holds any of it
    for i in 0..shell.symbols.len() {
        let s = &shell.symbols[i];
        if !in_text_function(i, s) || syms.of_piece.contains(&Some(i)) {
            continue;
        }
        let lo = s.st_value;
        let hi = lo.checked_add(s.st_size).ok_or_else(|| {
            err(format!(
                "shell symbol {i} `{}` ({lo:#x}+{:#x}) overflows u64",
                shell.names[i], s.st_size
            ))
        })?;
        // a text offset is 32 bits wide; a wider one would be truncated onto another piece
        let lo32 = u32::try_from(lo).map_err(|_| {
            err(format!(
                "shell symbol {i} `{}` starts at {lo:#x}, past the 32-bit text offsets",
                shell.names[i]
            ))
        })?;
        match plan.shell_piece(lo32) {
            Some(p) if hi <= p.offset as u64 + p.len as u64 => {
                syms.list[i].st_value = (lo32 - p.offset + p.at) as u64;
                report.symbols_moved += 1;
            }
            Some(p) => {
                return Err(err(format!(
                    "shell symbol `{}` ({lo:#x}..{hi:#x}) runs past the end of the shell piece \
                     that holds its start ({:#x}..{:#x})",
                    shell.names[i],
                    p.offset,
                    p.offset + p.len
                )))
            }
            None if plan.shell_keeps_any(lo, hi.max(lo + 1)) => {
                return Err(err(format!(
                    "a shell piece keeps part of shell function `{}` ({lo:#x}..{hi:#x}) but not \
                     its start",
                    shell.names[i]
                )))
            }
            None => {
                syms.dropped[i] = true;
                report.symbols_dropped.push(shell.names[i].clone());
            }
        }
    }

    // a created bank gets its section symbol, named as nvcc names it
    let kernel = &shell.k.name;
    for (sec, name) in [
        (banks.constant3, ".nv.constant3".to_string()),
        (banks.constant2, format!(".nv.constant.optimizer.{kernel}")),
    ] {
        let Some(sec) = sec else { continue };
        syms.list.push(Symbol {
            st_name: 0,
            st_info: Symbol::set_info(elf::STB_LOCAL, elf::STT_SECTION),
            st_other: 0,
            st_shndx: sec as u16,
            st_value: 0,
            st_size: 0,
        });
        syms.names.push(name);
        syms.dropped.push(false);
    }

    // .nv.constant3's objects: named ones take the spec's place, others stay inside the new size
    if let Some(c3) = &plan.spec.constant3 {
        let len = c3_len.unwrap_or(0);
        let sec = work
            .elf
            .find_section(".nv.constant3")
            .ok_or_else(|| err("missing .nv.constant3 section after create_banks"))?;
        if len > BANK_BYTES || !len.is_multiple_of(4) {
            return Err(err(format!(
                "constant3 is {len} bytes; a constant bank holds whole words, at most {BANK_BYTES}"
            )));
        }
        let mut named = Vec::new();
        for cs in &c3.symbols {
            if cs.offset as u64 + cs.size as u64 > len as u64 {
                return Err(err(format!(
                    "constant3 symbol `{}` ({:#x}+{:#x}) is past the {len:#x}-byte bank",
                    cs.name, cs.offset, cs.size
                )));
            }
            if named.contains(&cs.name) {
                return Err(err(format!("constant3 names `{}` twice", cs.name)));
            }
            named.push(cs.name.clone());
            match syms.names.iter().position(|n| n == &cs.name) {
                Some(i) => {
                    let s = &mut syms.list[i];
                    if s.st_shndx as usize != sec || s.sym_type() != elf::STT_OBJECT {
                        return Err(err(format!(
                            "constant3 names `{}`, a symbol that is not an object in .nv.constant3",
                            cs.name
                        )));
                    }
                    s.st_value = cs.offset as u64;
                    s.st_size = cs.size as u64;
                }
                None => {
                    syms.list.push(Symbol {
                        st_name: 0,
                        st_info: Symbol::set_info(elf::STB_LOCAL, elf::STT_OBJECT),
                        st_other: 0,
                        st_shndx: sec as u16,
                        st_value: cs.offset as u64,
                        st_size: cs.size as u64,
                    });
                    syms.names.push(cs.name.clone());
                    syms.dropped.push(false);
                    report.symbols_added.push(cs.name.clone());
                }
            }
        }
        for i in 0..shell.symbols.len() {
            let s = &shell.symbols[i];
            if s.st_shndx as usize != sec
                || s.sym_type() != elf::STT_OBJECT
                || named.contains(&shell.names[i])
            {
                continue;
            }
            let end = s.st_value.checked_add(s.st_size).ok_or_else(|| {
                err(format!(
                    "shell symbol {i} `{}` ({:#x}+{:#x}) in .nv.constant3 overflows u64",
                    shell.names[i], s.st_value, s.st_size
                ))
            })?;
            if end > len as u64 {
                syms.dropped[i] = true;
                report.symbols_dropped.push(shell.names[i].clone());
            }
        }
    }
    Ok(syms)
}

/// Empty every Mercury section (`.nv.merc.*`, `.nv.capmerc.*`). They are a second encoding of the
/// shell's old code with offsets of their own, and the regular `.text` is what runs on the arch
/// the cubin is built for (EDITING.md section 6), so stale Mercury would only mislead a tool or a
/// future re-finalization. Emptying keeps every section index, which a drop would shift. Returns
/// how many held bytes.
pub(super) fn empty_mercury(work: &mut Cubin) -> usize {
    let mut n = 0;
    for i in 0..work.elf.sections.len() {
        let name = work.elf.section_name(i);
        if !(name.starts_with(".nv.merc.") || name.starts_with(".nv.capmerc.")) {
            continue;
        }
        if work.elf.sections[i].header.sh_size != 0 {
            n += 1;
            work.set_section_data(i, Vec::new());
        }
    }
    n
}

/// Take the dropped symbols out, append the new symbols' names to the string table, write the
/// table, and renumber every index a record holds: relocations, the text section's kernel symbol,
/// the global `.nv.info` keys (a record of a dropped symbol goes), PARAM_CBANK's and EXTERNS's
/// symbols, and `.nv.callgraph` (an edge naming a dropped symbol goes). `.symtab`'s `sh_info`
/// becomes one past the last local symbol, as nvcc writes it (nvcc puts locals after globals too,
/// so the new local symbols go at the end and no existing symbol moves unless one is dropped).
pub(super) fn renumber_symbols(
    work: &mut Cubin,
    plan: &Plan,
    syms: &mut Symbols,
    global: &mut Vec<Entry>,
    info: &mut [Entry],
) -> io::Result<()> {
    let st = work
        .elf
        .symtab_index()
        .ok_or_else(|| err("the shell has no .symtab"))?;
    let mut map: Vec<Option<u32>> = Vec::with_capacity(syms.list.len());
    let mut next = 0u32;
    for &d in &syms.dropped {
        map.push((!d).then(|| {
            next += 1;
            next - 1
        }));
    }
    let to = |i: u32, what: &str| -> io::Result<u32> {
        map.get(i as usize)
            .copied()
            .flatten()
            .ok_or_else(|| err(format!("{what} names symbol {i}, which compose drops")))
    };
    let info_sec = plan
        .shell
        .k
        .info_section
        .ok_or_else(|| err("the shell kernel has no .nv.info section"))?;
    for i in 0..work.elf.sections.len() {
        let h = work.elf.sections[i].header.clone();
        if h.sh_link as usize != st || i == st {
            continue;
        }
        let name = work.elf.section_name(i);
        if name.starts_with(".nv.merc.") || name.starts_with(".nv.capmerc.") {
            continue;
        }
        match h.sh_type {
            elf::SHT_RELA => {
                let mut relas = work.elf.relas(i);
                for r in &mut relas {
                    r.r_sym = to(r.r_sym, &name)?;
                }
                work.set_section_data(i, dwarf_line::write_relas(&relas));
            }
            elf::SHT_REL => {
                let mut rels = work.elf.rels(i);
                let mut b = vec![0u8; rels.len() * Rel::SIZE];
                for (j, r) in rels.iter_mut().enumerate() {
                    r.r_sym = to(r.r_sym, &name)?;
                    r.write(&mut b[j * Rel::SIZE..(j + 1) * Rel::SIZE]);
                }
                work.set_section_data(i, b);
            }
            elf::SHT_CUDA_INFO if name == ".nv.info" || i == info_sec => {} // written below
            elf::SHT_CUDA_CALLGRAPH => {
                let words = work.elf.sections[i]
                    .data
                    .chunks_exact(4)
                    .map(|c| read_u32_le(c, 0, &name))
                    .collect::<io::Result<Vec<u32>>>()?;
                if !words.len().is_multiple_of(2) {
                    return Err(err(format!("{name} is not whole (caller, callee) pairs")));
                }
                let mut out = Vec::new();
                for pair in words.chunks(2) {
                    // words from 0xfffffff0 up are nvcc's markers, not symbols
                    let m = |w: u32| match w {
                        0xffff_fff0.. => Some(w),
                        _ => map.get(w as usize).copied().flatten(),
                    };
                    let mapped: Option<Vec<u32>> = pair.iter().map(|&w| m(w)).collect();
                    if let Some(v) = mapped {
                        out.extend(v);
                    }
                }
                let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
                work.set_section_data(i, bytes);
            }
            _ if i == plan.shell.k.text_section => {
                let k = to(h.sh_info & 0x00ff_ffff, &name)?;
                let hh = &mut work.elf.sections[i].header;
                hh.sh_info = (hh.sh_info & 0xff00_0000) | k;
            }
            _ => {
                return Err(err(format!(
                    "{name} links to .symtab with section type {:#x}, which compose does not \
                     know how to renumber",
                    h.sh_type
                )))
            }
        }
    }
    let mut kept_global = Vec::with_capacity(global.len());
    for e in global.drain(..) {
        let v = e.u32_list();
        let (Some(&sym), Some(&val)) = (v.first(), v.get(1)) else {
            return Err(err("global .nv.info record is not two 32-bit words"));
        };
        if let Some(s) = map.get(sym as usize).copied().flatten() {
            kept_global.push(keyed(e.attr, s, val));
        }
    }
    *global = kept_global;
    for e in info.iter_mut() {
        if e.attr == attr::PARAM_CBANK || e.attr == attr::EXTERNS {
            let mut v = e.u32_list();
            let n = if e.attr == attr::PARAM_CBANK {
                1
            } else {
                v.len()
            };
            for w in v.iter_mut().take(n) {
                *w = to(*w, nvinfo::attr_name(Namespace::Info, e.attr))?;
            }
            e.set_u32_list(&v);
        }
    }

    // the table itself
    let strtab = work.elf.sections[st].header.sh_link as usize;
    let strtab_sec = work
        .elf
        .sections
        .get(strtab)
        .ok_or_else(|| err(format!(".symtab links to missing string table section {strtab}")))?;
    let mut strings = strtab_sec.data.clone();
    let shell_count = plan.shell.symbols.len();
    let mut list = Vec::new();
    for (i, s) in syms.list.iter().enumerate() {
        if syms.dropped[i] {
            continue;
        }
        let mut s = s.clone();
        if i >= shell_count {
            if syms.names[..i].contains(&syms.names[i]) {
                return Err(err(format!(
                    "two symbols would be named `{}`",
                    syms.names[i]
                )));
            }
            s.st_name = strings.len() as u32;
            strings.extend_from_slice(syms.names[i].as_bytes());
            strings.push(0);
        }
        list.push(s);
    }
    work.set_section_data(strtab, strings);
    work.set_symbols(&list);
    let last_local = list
        .iter()
        .rposition(|s| s.bind() == elf::STB_LOCAL)
        .unwrap_or(0);
    work.elf.sections[st].header.sh_info = last_local as u32 + 1;
    Ok(())
}
