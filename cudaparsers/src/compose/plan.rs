// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Loaded compose inputs, the piece layout plan, input checks and `.nv.compat` merging.

use std::io;

use crate::cubin::{Cubin, KernelInfo, INSTR_BYTES};
use crate::elf::{self, Symbol};
use crate::nvinfo::{self, EiFmt, Entry, Namespace};

use super::err;
use super::reloc::check_source_relocations;
use super::spec::{Piece, PieceFrom, Spec};

/// One input kernel: its cubin and what compose reads from it.
pub(super) struct Input {
    /// How errors name it: "the shell" or "`<path>` kernel `<name>`".
    pub(super) what: String,
    pub(super) bytes: Vec<u8>,
    pub(super) cb: Cubin,
    pub(super) k: KernelInfo,
    pub(super) symbols: Vec<Symbol>,
    pub(super) names: Vec<String>,
    /// `.nv.info.<kernel>`, parsed exactly.
    pub(super) info: Vec<Entry>,
    /// The global `.nv.info`, parsed exactly (empty when the cubin has none).
    pub(super) global: Vec<Entry>,
    /// The PTX text compose embeds for it, as NUL-ended records ([`super::line::ptx_records`]).
    pub(super) ptx: Option<Vec<u8>>,
}

impl Input {
    pub(super) fn load(bytes: Vec<u8>, kernel: &str, what: String) -> io::Result<Input> {
        let cb = Cubin::parse(&bytes).map_err(|e| err(format!("{what}: {e}")))?;
        if cb.elf.header.e_machine != elf::EM_CUDA {
            return Err(err(format!("{what} is not a CUDA cubin")));
        }
        cb.require_editable()?;
        if let Some(why) = cb.elf.header.legacy_abi_refusal() {
            return Err(err(format!("{what}: {why}")));
        }
        if cb.sm_arch() < 70 {
            return Err(err(format!(
                "{what} is sm_{}; compose needs 16-byte instructions (sm_70 or newer)",
                cb.sm_arch()
            )));
        }
        // -G debug info names code addresses and line-table offsets that no step here maintains
        if cb.elf.find_section(".debug_info").is_some() {
            return Err(err(format!(
                "{what} has .debug_info (a -G build); compose takes -lineinfo cubins only"
            )));
        }
        let k = cb
            .kernel(kernel)
            .ok_or_else(|| err(format!("{what} has no kernel `{kernel}`")))?;
        let isec = k
            .info_section
            .ok_or_else(|| err(format!("{what} has no .nv.info.{kernel}")))?;
        let info = exact_entries(&cb, isec, &what)?;
        let global = match cb.elf.find_section(".nv.info") {
            Some(g) => exact_entries(&cb, g, &what)?,
            None => Vec::new(),
        };
        let symbols = cb.elf.symbols();
        let names = symbols.iter().map(|s| cb.elf.symbol_name(s)).collect();
        Ok(Input {
            what,
            bytes,
            cb,
            k,
            symbols,
            names,
            info,
            global,
            ptx: None,
        })
    }

    pub(super) fn text(&self) -> &[u8] {
        &self.cb.elf.sections[self.k.text_section].data
    }

    pub(super) fn symbol_index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }
}

pub(super) fn exact_entries(cb: &Cubin, sec: usize, what: &str) -> io::Result<Vec<Entry>> {
    nvinfo::parse_exact(&cb.elf.sections[sec].data).map_err(|ok| {
        err(format!(
            "{what}: {} does not re-serialize to its own bytes (only the first {ok} do)",
            cb.elf.section_name(sec)
        ))
    })
}

/// Where a piece's rows came from in a form the steps use: the shell, a source input, or nothing.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Origin {
    Shell,
    New,
    Source(usize),
}

/// The pieces with their origins resolved, and the inputs they read.
pub(super) struct Plan<'s> {
    pub(super) spec: &'s Spec,
    pub(super) shell: Input,
    pub(super) sources: Vec<Input>,
    pub(super) origins: Vec<Origin>,
    pub(super) text: Vec<u8>,
}

impl Plan<'_> {
    pub(super) fn pieces(&self) -> impl Iterator<Item = (&Piece, Origin)> {
        self.spec.pieces.iter().zip(self.origins.iter().copied())
    }

    /// Where shell offset `o` lands in the composed text, if a shell piece keeps it.
    pub(super) fn shell_map(&self, o: u32) -> Option<u32> {
        self.shell_piece(o).map(|p| o - p.offset + p.at)
    }

    /// The shell piece that keeps shell offset `o`.
    pub(super) fn shell_piece(&self, o: u32) -> Option<&Piece> {
        self.pieces()
            .filter(|(_, g)| *g == Origin::Shell)
            .map(|(p, _)| p)
            .find(|p| o >= p.offset && o - p.offset < p.len)
    }

    /// The pieces of the function piece `head` starts: it and every piece that `continues` it, in
    /// order. A function the composer cuts with new rows (a walk's landings, SASS_COMPOSE.md
    /// section 11) is one run, so its symbol, records and call frame span all of it.
    pub(super) fn run(&self, head: usize) -> Vec<&Piece> {
        let pieces = &self.spec.pieces;
        let Some(first) = pieces.get(head) else {
            return Vec::new();
        };
        let mut out = vec![first];
        if !matches!(first.from, PieceFrom::Cubin { .. }) {
            return out;
        }
        for p in &pieces[head + 1..] {
            match &p.from {
                PieceFrom::New => {}
                _ if p.continues.is_some() && p.continues == first.symbol => out.push(p),
                _ => break,
            }
        }
        out
    }

    /// The piece that starts the run piece `i` is in: `i`, unless it continues one.
    pub(super) fn head(&self, i: usize) -> io::Result<usize> {
        let pieces = &self.spec.pieces;
        let piece = pieces
            .get(i)
            .ok_or_else(|| err(format!("missing piece {i}")))?;
        match piece.continues {
            None => Ok(i),
            Some(_) => (0..i)
                .rev()
                .find(|&h| {
                    matches!(pieces[h].from, PieceFrom::Cubin { .. })
                        && pieces[h].continues.is_none()
                })
                .ok_or_else(|| {
                    err(format!(
                        "piece {i} continues a function that has no starting piece"
                    ))
                }),
        }
    }

    /// The composed bytes the run that piece `head` starts covers, from its start.
    pub(super) fn run_len(&self, head: usize) -> io::Result<u32> {
        let first = self
            .spec
            .pieces
            .get(head)
            .ok_or_else(|| err(format!("missing piece {head}")))?;
        let run = self.run(head);
        let last = run.last().copied().unwrap_or(first);
        Ok(last.at + last.len - first.at)
    }

    /// Where source offset `o` of the run that piece `head` starts lands, if a piece holds it.
    pub(super) fn run_map(&self, head: usize, o: u32) -> Option<u32> {
        self.run(head).iter().find_map(|p| piece_map(p, o))
    }

    /// Whether any shell piece keeps a byte of shell offsets `[lo, hi)`.
    pub(super) fn shell_keeps_any(&self, lo: u64, hi: u64) -> bool {
        self.pieces().any(|(p, g)| {
            g == Origin::Shell && (p.offset as u64) < hi && lo < p.offset as u64 + p.len as u64
        })
    }
}

/// Where offset `o` of a piece's source lands, if the piece holds it.
fn piece_map(p: &Piece, o: u32) -> Option<u32> {
    (o >= p.offset && o - p.offset < p.len).then(|| o - p.offset + p.at)
}

/// The checks that need nothing but the inputs: the text, the pieces, the source kernels.
pub(super) fn check_inputs(plan: &Plan) -> io::Result<()> {
    let text_len = plan.text.len();
    if text_len == 0
        || !text_len.is_multiple_of(INSTR_BYTES as usize)
        || text_len > u32::MAX as usize
    {
        return Err(err(format!(
            "the text is {text_len} bytes; it must be a whole, non-zero number of 16-byte rows"
        )));
    }
    let shell_flags = plan.shell.cb.elf.header.e_flags;
    let mut end = 0u64;
    let mut names: Vec<&str> = Vec::new();
    let mut shell_rows: Vec<(u32, u32)> = Vec::new();
    for (i, (p, origin)) in plan.pieces().enumerate() {
        let what = format!("piece {i} (at {:#x})", p.at);
        for (key, v) in [("at", p.at), ("len", p.len), ("offset", p.offset)] {
            if v % INSTR_BYTES != 0 {
                return Err(err(format!(
                    "{what}: `{key}` {v:#x} is not a multiple of 16"
                )));
            }
        }
        if p.len == 0 {
            return Err(err(format!("{what} is empty")));
        }
        if (p.at as u64) < end {
            return Err(err(format!(
                "{what} starts before the previous piece ends ({end:#x}); pieces are sorted by \
                 `at` and do not overlap"
            )));
        }
        end = p.at as u64 + p.len as u64;
        if end > text_len as u64 {
            return Err(err(format!(
                "{what} ends at {end:#x}, past the {text_len:#x}-byte text"
            )));
        }
        if let Some(s) = &p.symbol {
            if names.contains(&s.as_str()) {
                return Err(err(format!("{what}: two pieces name the symbol `{s}`")));
            }
            names.push(s);
        }
        if let Some(name) = &p.continues {
            let before = plan.spec.pieces[..i]
                .iter()
                .rev()
                .find(|q| !matches!(q.from, PieceFrom::New));
            let carries = before.is_some_and(|q| {
                q.from == p.from
                    && q.offset + q.len == p.offset
                    && q.continues.as_ref().or(q.symbol.as_ref()) == Some(name)
            });
            if !carries || p.source_symbol.is_some() {
                return Err(err(format!(
                    "{what} continues `{name}`, but the copied piece before it is not that \
                     function's from the same kernel, ending where this one starts (and a \
                     continuation takes no `source_symbol`)"
                )));
            }
        }
        let source_len = match origin {
            Origin::Shell => {
                if p.source_symbol.is_some() {
                    return Err(err(format!(
                        "{what}: a shell piece takes no `source_symbol`"
                    )));
                }
                if shell_rows.iter().any(|&(o, l)| {
                    u64::from(p.offset) < u64::from(o) + u64::from(l)
                        && u64::from(o) < u64::from(p.offset) + u64::from(p.len)
                }) {
                    return Err(err(format!(
                        "{what} takes shell rows another shell piece takes; each shell row is \
                         kept at most once"
                    )));
                }
                shell_rows.push((p.offset, p.len));
                plan.shell.text().len()
            }
            Origin::New => {
                if p.source_symbol.is_some() {
                    return Err(err(format!("{what}: a new piece takes no `source_symbol`")));
                }
                continue;
            }
            Origin::Source(s) => {
                let src = &plan.sources[s];
                // bits 24..31 of e_flags hold the index of .note.nv.cuinfo (so they differ
                // between cubins with and without .debug_str); the rest is the arch and its variant
                if src.cb.elf.header.e_flags & 0x00ff_ffff != shell_flags & 0x00ff_ffff {
                    return Err(err(format!(
                        "{what}: {} is built for e_flags {:#x}, the shell for {:#x}",
                        src.what, src.cb.elf.header.e_flags, shell_flags
                    )));
                }
                src.text().len()
            }
        };
        if p.offset as u64 + p.len as u64 > source_len as u64 {
            return Err(err(format!(
                "{what}: offset {:#x} + len {:#x} is past its source's {source_len:#x}-byte text",
                p.offset, p.len
            )));
        }
    }
    match plan.pieces().next() {
        Some((p, Origin::Shell)) if p.at == 0 && p.offset == 0 => {}
        _ => {
            return Err(err(
                "the first piece must be the shell's rows at offset 0, placed at 0: the kernel \
                 enters at the shell's entry",
            ))
        }
    }
    for (i, (p, origin)) in plan.pieces().enumerate() {
        if let Origin::Source(s) = origin {
            check_source_relocations(&plan.sources[s], p, i)?;
        }
    }
    Ok(())
}

/// How a `.nv.compat` record is merged into the composed cubin's one `.nv.compat`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CompatRule {
    /// The largest value: a level of the ISA the code needs.
    Number,
    /// A (byte 0, byte 1) version: the value at least every other one in each byte.
    Version,
}

/// The `.nv.compat` attributes whose merge is measured: nvcc 13.5 builds one translation unit
/// holding two kernels for sm_100a with each of these at the larger of the two kernels' values
/// (a kernel with `EICOMPAT_ATTR_INST_TENSORMAP_V1` 1 and MERCURY_ISA_MAJOR_MINOR_VERSION_V2
/// [01, 01] beside one with 0 and [05, 01] gives 1 and [05, 01]). ISA_CLASS is 2 for code with
/// sm_100a-only instructions (setmaxnreg, tcgen05), else 1. Which byte of a version is the major
/// one is not measured, so a version is taken only when it is at least every other in both bytes.
/// Every other attribute must be the same in the shell and every source.
pub(super) fn compat_rule(a: u8) -> Option<CompatRule> {
    match a {
        0x02 | 0x03 => Some(CompatRule::Number), // ISA_CLASS, INST_TENSORMAP_V1
        0x07 | 0x0d => Some(CompatRule::Version), // MERCURY_ISA_MAJOR_MINOR_VERSION_V1, _V2
        _ => None,
    }
}

/// The composed `.nv.compat`: the shell's records, each raised to the most the shell and every
/// source need by [`compat_rule`], and the names of the records raised. `.nv.compat` is one per
/// cubin, so a record a source has must be in the shell's (in the same format), and a record
/// with no rule must be equal. None when the shell has no `.nv.compat` and no source has one.
pub(super) fn merge_compat(plan: &Plan) -> io::Result<Option<(Vec<Entry>, Vec<&'static str>)>> {
    let read = |input: &Input| -> io::Result<Option<Vec<Entry>>> {
        let Some(i) = input.cb.elf.find_section(".nv.compat") else {
            return Ok(None);
        };
        let entries = exact_entries(&input.cb, i, &input.what)?;
        for (k, e) in entries.iter().enumerate() {
            if entries[..k].iter().any(|x| x.attr == e.attr) {
                return Err(err(format!(
                    "{}'s .nv.compat has {} twice",
                    input.what,
                    nvinfo::attr_name(Namespace::Compat, e.attr)
                )));
            }
        }
        Ok(Some(entries))
    };
    let shell = read(&plan.shell)?;
    let mut merged = shell.clone().unwrap_or_default();
    let name = |a: u8| nvinfo::attr_name(Namespace::Compat, a);
    for src in &plan.sources {
        for e in read(src)?.unwrap_or_default() {
            let Some(have) = merged
                .iter_mut()
                .find(|s| s.attr == e.attr && s.fmt == e.fmt)
            else {
                return Err(err(format!(
                    "{} has .nv.compat record {} ({:#04x}) = {:02x?}, which the shell's .nv.compat \
                     lacks; one cubin has one .nv.compat",
                    src.what,
                    name(e.attr),
                    e.attr,
                    e.payload
                )));
            };
            if compat_rule(e.attr).is_some() && e.fmt == EiFmt::Sval {
                return Err(err(format!(
                    "{} has .nv.compat record {} as EIFMT_SVAL; compose merges it only as a \
                     16-bit value",
                    src.what,
                    name(e.attr)
                )));
            }
            if compat_rule(e.attr) == Some(CompatRule::Version)
                && (e.payload.len() < 2 || have.payload.len() < 2)
            {
                return Err(err(format!(
                    "{} has truncated .nv.compat version record {}",
                    src.what,
                    name(e.attr)
                )));
            }
            // a 16-bit value's payload is its two bytes (nvinfo::Entry)
            let at_least = |a: &Entry, b: &Entry| match compat_rule(e.attr) {
                Some(CompatRule::Number) => a.h_value() >= b.h_value(),
                Some(CompatRule::Version) => (0..2).all(|i| a.payload[i] >= b.payload[i]),
                None => a == b,
            };
            if at_least(have, &e) {
                continue;
            }
            if compat_rule(e.attr).is_none() || !at_least(&e, have) {
                let why = match compat_rule(e.attr) {
                    None => "it must be the same in every input",
                    _ => {
                        "neither is at least the other in both bytes, so which is the newer is \
                         unknown"
                    }
                };
                return Err(err(format!(
                    "{} has .nv.compat record {} ({:#04x}) = {:02x?}, the shell (with the sources \
                     before it) {:02x?}; {why}",
                    src.what,
                    name(e.attr),
                    e.attr,
                    e.payload,
                    have.payload
                )));
            }
            *have = e;
        }
    }
    let Some(shell) = shell else {
        return Ok(None);
    };
    let raised = shell
        .iter()
        .zip(&merged)
        .filter(|(a, b)| a != b)
        .map(|(a, _)| name(a.attr))
        .collect();
    Ok(Some((merged, raised)))
}
