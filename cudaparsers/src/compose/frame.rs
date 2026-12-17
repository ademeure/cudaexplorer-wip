// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! `.debug_frame` call frame information parsing, filtering and FDE stretching.

use std::collections::{hash_map, HashMap};
use std::io;

use crate::cubin::Cubin;
use crate::dwarf_line;
use crate::elf::{self, Rela};

use super::plan::{Input, Origin, Plan};
use super::spec::Report;
use super::symbols::Symbols;
use super::{err, read_u32_le, read_u64_le};

/// One record of a `.debug_frame` section.
pub(super) struct FrameRecord {
    pub(super) start: usize,
    pub(super) end: usize,
    /// The width of the record's id and CIE pointer: 8 in the 64-bit format nvcc writes, else 4.
    pub(super) word: usize,
    /// For an FDE, the offset of the CIE it names.
    pub(super) cie: Option<u64>,
}

impl FrameRecord {
    /// Where an FDE's initial location (8 bytes, relocated) sits; its address range follows.
    pub(super) fn loc_at(&self) -> usize {
        self.start + if self.word == 8 { 12 } else { 4 } + self.word
    }
}

pub(super) fn parse_frames(data: &[u8], what: &str) -> io::Result<Vec<FrameRecord>> {
    let bad = || {
        err(format!(
            "{what}: .debug_frame is truncated or uses an unknown form"
        ))
    };
    let mut out = Vec::new();
    let mut p = 0usize;
    while p < data.len() {
        let l32 = read_u32_le(data, p, what).map_err(|_| bad())?;
        let (len, hdr, word) = match l32 {
            0xffff_ffff => (
                read_u64_le(data, p + 4, what).map_err(|_| bad())?,
                12usize,
                8usize,
            ),
            0 | 0xffff_fff0.. => return Err(bad()),
            n => (n as u64, 4usize, 4usize),
        };
        let len_usize = usize::try_from(len).map_err(|_| bad())?;
        let end = p
            .checked_add(hdr)
            .and_then(|s| s.checked_add(len_usize))
            .filter(|&e| e <= data.len() && len_usize >= word)
            .ok_or_else(bad)?;
        let id = data.get(p + hdr..p + hdr + word).ok_or_else(bad)?;
        let is_cie = id.iter().all(|&b| b == 0xff);
        let rec = FrameRecord {
            start: p,
            end,
            word,
            cie: (!is_cie).then(|| {
                let mut v = [0u8; 8];
                v[..word].copy_from_slice(id);
                u64::from_le_bytes(v)
            }),
        };
        if rec.cie.is_some() && rec.loc_at().checked_add(16).is_none_or(|x| x > end) {
            return Err(bad());
        }
        out.push(rec);
        p = end;
    }
    Ok(out)
}

/// The `.debug_frame` of a cubin and its one RELA section, indexed for O(1) / O(log N) lookups.
struct Frames {
    data: Vec<u8>,
    records: Vec<FrameRecord>,
    relas: Vec<Rela>,
    rela_at: HashMap<usize, usize>,
    relas_by_rec: Vec<Vec<usize>>,
    cie_by_start: HashMap<u64, usize>,
}

fn record_owner(records: &[FrameRecord], off: u64) -> Option<usize> {
    let off = usize::try_from(off).ok()?;
    let idx = records.partition_point(|r| r.end <= off);
    (idx < records.len() && off >= records[idx].start && off < records[idx].end).then_some(idx)
}

impl Frames {
    fn build(data: Vec<u8>, records: Vec<FrameRecord>, relas: Vec<Rela>) -> Self {
        let mut rela_at = HashMap::with_capacity(relas.len());
        let mut relas_by_rec = vec![Vec::new(); records.len()];
        for (ri, x) in relas.iter().enumerate() {
            if let Ok(off) = usize::try_from(x.r_offset) {
                rela_at.entry(off).or_insert(ri);
            }
            if let Some(rec) = record_owner(&records, x.r_offset) {
                relas_by_rec[rec].push(ri);
            }
        }
        let mut cie_by_start = HashMap::new();
        for (i, r) in records.iter().enumerate() {
            if r.cie.is_none() {
                cie_by_start.insert(r.start as u64, i);
            }
        }
        Frames {
            data,
            records,
            relas,
            rela_at,
            relas_by_rec,
            cie_by_start,
        }
    }
}

fn frames_of(cb: &Cubin, what: &str) -> io::Result<Option<(usize, usize, Frames)>> {
    let Some(sec) = cb.elf.find_section(".debug_frame") else {
        return Ok(None);
    };
    let relas: Vec<usize> = (0..cb.elf.sections.len())
        .filter(|&ri| {
            let h = &cb.elf.sections[ri].header;
            h.sh_type == elf::SHT_RELA && h.sh_info as usize == sec
        })
        .collect();
    let [rela_sec] = relas[..] else {
        return Err(err(format!(
            "{what}: .debug_frame has {} RELA sections, not one",
            relas.len()
        )));
    };
    let data = cb.elf.sections[sec].data.clone();
    let records = parse_frames(&data, what)?;
    let relas = cb.elf.relas(rela_sec);
    Ok(Some((sec, rela_sec, Frames::build(data, records, relas))))
}

/// A record on its way out: its bytes, for an FDE the index of its CIE in the output list, and its
/// relocations as (offset in the record, relocation aimed at the composed text).
struct OutRecord {
    bytes: Vec<u8>,
    word: usize,
    cie: Option<usize>,
    relocs: Vec<(usize, Rela)>,
}

/// Keep the shell FDEs whose functions a shell piece keeps (moved), drop the others with their
/// functions, and copy each copied piece's FDEs from its source, with their CIEs (shared when
/// their bytes and relocations are the same). An FDE that only partly lands is refused.
pub(super) fn compose_frames(
    work: &mut Cubin,
    plan: &Plan,
    syms: &Symbols,
    report: &mut Report,
) -> io::Result<()> {
    let shell = &plan.shell;
    let Some((sec, rela_sec, frames)) = frames_of(&shell.cb, "the shell")? else {
        return Ok(());
    };
    let ks = shell.k.sym_index as u32;
    let range_of = |f: &Frames, r: &FrameRecord| -> io::Result<u64> {
        read_u64_le(&f.data, r.loc_at() + 8, ".debug_frame FDE range")
    };
    // (record index, relocation) for each relocation, and the text offset it aims at
    let target_of = |input: &Input, r: &Rela| -> Option<i64> {
        input
            .symbols
            .get(r.r_sym as usize)
            .filter(|s| s.st_shndx as usize == input.k.text_section)
            .map(|s| elf::rela_target(s.st_value, r.r_addend))
    };

    let mut out: Vec<OutRecord> = Vec::new();
    // which shell FDEs stay
    let mut keep = vec![false; frames.records.len()];
    for (i, r) in frames.records.iter().enumerate() {
        if r.cie.is_none() {
            continue;
        }
        let loc = frames
            .rela_at
            .get(&r.loc_at())
            .map(|&ri| &frames.relas[ri])
            .ok_or_else(|| {
                err(format!(
                    "the shell's FDE at {:#x} has no relocation for its start",
                    r.start
                ))
            })?;
        let t = target_of(shell, loc).ok_or_else(|| {
            err(format!(
                "the shell's FDE at {:#x} does not point into the kernel's text",
                r.start
            ))
        })?;
        let t_u64 = u64::try_from(t).map_err(|_| {
            err(format!("the shell's FDE start {t:#x} is negative"))
        })?;
        let t_u32 = u32::try_from(t_u64).map_err(|_| {
            err(format!("the shell's FDE start {t:#x} overflows u32"))
        })?;
        let fde_range = range_of(&frames, r)?;
        let hi = t_u64
            .checked_add(fde_range)
            .ok_or_else(|| err("the shell's FDE range overflows u64".to_string()))?;
        match plan.shell_piece(t_u32) {
            Some(p) if hi <= p.offset as u64 + p.len as u64 => {
                keep[i] = true;
                report.frames_kept += 1;
            }
            Some(_) => {
                return Err(err(format!(
                    "the shell's FDE {t:#x}..{hi:#x} runs past the end of its shell piece"
                )))
            }
            None if plan.shell_keeps_any(t_u64, hi.max(t_u64.saturating_add(1))) => {
                return Err(err(format!(
                    "a shell piece keeps part of the code of the shell's FDE {t:#x}..{hi:#x} but \
                     not its start"
                )))
            }
            None => report.frames_dropped += 1,
        }
    }
    for (i, r) in frames.records.iter().enumerate() {
        if let Some(c) = r.cie {
            if keep[i] {
                let ci = *frames.cie_by_start.get(&c).ok_or_else(|| {
                    err(format!("the shell's FDE at {:#x} names no CIE", r.start))
                })?;
                keep[ci] = true;
            }
        }
    }
    let mut out_index: HashMap<usize, usize> = HashMap::new();
    for i in (0..frames.records.len()).filter(|&i| keep[i]) {
        out_index.insert(i, out_index.len());
    }
    for (i, r) in frames.records.iter().enumerate() {
        if keep[i] {
            let cie = match r.cie {
                Some(c) => {
                    let ci = *frames.cie_by_start.get(&c).ok_or_else(|| {
                        err(format!("the shell's FDE at {:#x} names no CIE", r.start))
                    })?;
                    Some(*out_index.get(&ci).ok_or_else(|| {
                        err(format!("the shell's CIE at {c:#x} was not kept"))
                    })?)
                }
                None => None,
            };
            let bytes = frames
                .data
                .get(r.start..r.end)
                .ok_or_else(|| err(format!("the shell's frame record at {:#x} is truncated", r.start)))?
                .to_vec();
            out.push(OutRecord {
                bytes,
                word: r.word,
                cie,
                relocs: Vec::new(),
            });
        }
    }
    // the kept records' relocations, in the shell's own order: (output record, relocation)
    let mut order: Vec<(usize, usize)> = Vec::new();
    for x in &frames.relas {
        let Some(i) = record_owner(&frames.records, x.r_offset).filter(|&i| keep[i]) else {
            continue;
        };
        let mut nx = x.clone();
        if let Some(t) = target_of(shell, x) {
            let nt = u32::try_from(t)
                .ok()
                .and_then(|t| plan.shell_map(t))
                .ok_or_else(|| {
                    err(format!(
                        ".debug_frame points at shell offset {t:#x}, which no piece keeps"
                    ))
                })?;
            let sym = syms.list.get(x.r_sym as usize).ok_or_else(|| {
                err(format!(".debug_frame relocation names missing symbol {}", x.r_sym))
            })?;
            nx.r_addend = elf::rela_addend(i64::from(nt), sym.st_value);
        }
        let o = *out_index
            .get(&i)
            .ok_or_else(|| err(format!(".debug_frame record {i} missing from output")))?;
        order.push((o, out[o].relocs.len()));
        out[o]
            .relocs
            .push((x.r_offset as usize - frames.records[i].start, nx));
    }
    let shell_records = out.len();

    // each copied piece's FDEs, from its own cubin
    type CieKey = (Vec<u8>, Vec<(usize, u32, u32, i64)>);
    let mut cie_dedup: HashMap<CieKey, usize> = HashMap::new();
    for (idx, existing) in out.iter().enumerate() {
        if existing.cie.is_none() {
            let key: CieKey = (
                existing.bytes.clone(),
                existing
                    .relocs
                    .iter()
                    .map(|(o, r)| (*o, r.r_type, r.r_sym, r.r_addend))
                    .collect(),
            );
            cie_dedup.entry(key).or_insert(idx);
        }
    }
    let mut source_frames: HashMap<usize, Option<Frames>> = HashMap::new();
    for (pi, (p, origin)) in plan.pieces().enumerate() {
        let Origin::Source(s) = origin else { continue };
        if p.continues.is_some() {
            continue; // its function's FDE comes with the piece that starts the function
        }
        let src = &plan.sources[s];
        if let hash_map::Entry::Vacant(v) = source_frames.entry(s) {
            v.insert(frames_of(&src.cb, &src.what)?.map(|(_, _, f)| f));
        }
        let Some(f) = &source_frames[&s] else {
            continue;
        };
        let run = plan.run(pi);
        let last = run
            .last()
            .copied()
            .ok_or_else(|| err(format!("piece {pi}: empty piece run")))?;
        let (lo, hi) = (p.offset as i64, last.offset as i64 + last.len as i64);
        let map = |o: u64| u32::try_from(o).ok().and_then(|o| plan.run_map(pi, o)).map(u64::from);
        let aim = |x: &Rela| -> io::Result<Rela> {
            let t = target_of(src, x).ok_or_else(|| {
                err(format!(
                    "piece {pi}: a .debug_frame relocation of {} does not point into its text",
                    src.what
                ))
            })?;
            let nt = if t >= lo && t < hi {
                i64::from(
                    u32::try_from(t)
                        .ok()
                        .and_then(|t| plan.run_map(pi, t))
                        .ok_or_else(|| {
                            err(format!(
                                "piece {pi}: a .debug_frame relocation of {} points at {t:#x}, which no \
                                 piece maps",
                                src.what
                            ))
                        })?,
                )
            } else if t == 0 {
                0 // the kernel's start, which a CIE's return-address rule is relative to
            } else {
                return Err(err(format!(
                    "piece {pi}: a .debug_frame relocation of {} points at {t:#x}, outside the \
                     piece and not the kernel's start",
                    src.what
                )));
            };
            let sym = syms.list.get(ks as usize).ok_or_else(|| {
                err(format!("missing shell kernel symbol {ks}"))
            })?;
            let r_addend = elf::rela_addend(nt, sym.st_value);
            Ok(Rela {
                r_offset: x.r_offset,
                r_sym: ks,
                r_type: x.r_type,
                r_addend,
            })
        };
        let mut piece_cies: HashMap<usize, usize> = HashMap::new();
        for (i, r) in f.records.iter().enumerate() {
            let Some(c) = r.cie else { continue };
            let Some(&loc_ri) = f.rela_at.get(&r.loc_at()) else {
                continue;
            };
            let loc = &f.relas[loc_ri];
            let Some(t) = target_of(src, loc) else {
                continue;
            };
            if t < lo || t >= hi {
                continue;
            }
            let fde_range = range_of(f, r)?;
            let end_off = (t as u64)
                .checked_add(fde_range)
                .ok_or_else(|| err(format!("piece {pi}: {} FDE range overflows", src.what)))?;
            if end_off > hi as u64 {
                return Err(err(format!(
                    "piece {pi}: {}'s FDE at {t:#x} runs past the end {hi:#x} of the piece and \
                     those that continue it",
                    src.what
                )));
            }
            let ci = *f
                .cie_by_start
                .get(&c)
                .ok_or_else(|| err(format!("piece {pi}: an FDE of {} names no CIE", src.what)))?;
            let take = |ri: usize| -> io::Result<OutRecord> {
                let rr = &f.records[ri];
                let mut relocs = Vec::with_capacity(f.relas_by_rec[ri].len());
                for &rela_idx in &f.relas_by_rec[ri] {
                    let x = &f.relas[rela_idx];
                    relocs.push((x.r_offset as usize - rr.start, aim(x)?));
                }
                let bytes = f
                    .data
                    .get(rr.start..rr.end)
                    .ok_or_else(|| err(format!("piece {pi}: {} frame record truncated", src.what)))?
                    .to_vec();
                Ok(OutRecord {
                    bytes,
                    word: rr.word,
                    cie: None,
                    relocs,
                })
            };
            let cie_at = if let Some(&cached) = piece_cies.get(&ci) {
                cached
            } else {
                let cie = take(ci)?;
                let cie_key: CieKey = (
                    cie.bytes.clone(),
                    cie.relocs
                        .iter()
                        .map(|(o, rr)| (*o, rr.r_type, rr.r_sym, rr.r_addend))
                        .collect(),
                );
                let at = match cie_dedup.entry(cie_key) {
                    hash_map::Entry::Occupied(e) => *e.get(),
                    hash_map::Entry::Vacant(v) => {
                        let idx = out.len();
                        out.push(cie);
                        *v.insert(idx)
                    }
                };
                piece_cies.insert(ci, at);
                at
            };
            let mut fde = take(i)?;
            fde.cie = Some(cie_at);
            if run.len() > 1 {
                let align = code_align(&f.records[ci], &f.data, &src.what)?;
                fde.bytes = stretch_fde(r, &f.data, align, t as u64, &map, &src.what)?;
            }
            out.push(fde);
            report.frames_copied += 1;
        }
    }

    // lay the records out and point each FDE at its CIE's new offset
    let mut starts = Vec::with_capacity(out.len());
    let mut pos = 0usize;
    for r in &out {
        starts.push(pos);
        pos += r.bytes.len();
    }
    let mut data = Vec::with_capacity(pos);
    for r in &out {
        let mut bytes = r.bytes.clone();
        if let Some(c) = r.cie {
            let id_at = if r.word == 8 { 12 } else { 4 };
            let v = (starts[c] as u64).to_le_bytes();
            let slot = bytes
                .get_mut(id_at..id_at + r.word)
                .ok_or_else(|| err(".debug_frame FDE CIE pointer out of bounds"))?;
            slot.copy_from_slice(&v[..r.word]);
        }
        data.extend_from_slice(&bytes);
    }
    // the shell's relocations in their order, then each copy's
    let placed = |i: usize, (off, x): &(usize, Rela)| Rela {
        r_offset: (starts[i] + off) as u64,
        ..x.clone()
    };
    let mut relas: Vec<Rela> = order
        .iter()
        .map(|&(i, j)| placed(i, &out[i].relocs[j]))
        .collect();
    for (i, r) in out.iter().enumerate().skip(shell_records) {
        relas.extend(r.relocs.iter().map(|x| placed(i, x)));
    }
    work.set_section_data(sec, data);
    work.set_section_data(rela_sec, dwarf_line::write_relas(&relas));
    Ok(())
}

/// A CIE's code alignment factor: what each advance of its FDEs' locations counts in bytes.
fn code_align(cie: &FrameRecord, data: &[u8], what: &str) -> io::Result<u64> {
    let mut p = cie.start + if cie.word == 8 { 12 } else { 4 } + cie.word;
    let version = data.get(p).copied().unwrap_or(0);
    if p.checked_add(1).and_then(|q| data.get(q)) != Some(&0) {
        return Err(err(format!(
            "{what}: a .debug_frame CIE has an augmentation, which compose cannot read"
        )));
    }
    p += 2 + if version >= 4 { 2 } else { 0 };
    let align =
        dwarf_line::read_uleb(data, &mut p).map_err(|e| err(format!("{what}: .debug_frame: {e}")))?;
    if align == 0 {
        return Err(err(format!("{what}: .debug_frame CIE has code_align = 0")));
    }
    Ok(align)
}

/// An FDE's bytes for a function cut into a run of pieces (new rows between them): its address
/// range stretched over the run, and each location its call frame instructions advance to moved
/// as the row there moved (`map`: a source offset of the function -> its composed offset), so the
/// unwinder reads each row's rule where the row now is. An instruction compose does not know, or
/// an advance its operand cannot hold, refuses.
pub(super) fn stretch_fde(
    fde: &FrameRecord,
    data: &[u8],
    align: u64,
    start: u64,
    map: &dyn Fn(u64) -> Option<u64>,
    what: &str,
) -> io::Result<Vec<u8>> {
    let bad = |why: String| err(format!("{what}: the FDE of its function at {start:#x}: {why}"));
    if align == 0 {
        return Err(bad("CIE code_align is 0".into()));
    }
    let mut out = data
        .get(fde.start..fde.end)
        .ok_or_else(|| bad("the FDE record bounds are out of range".into()))?
        .to_vec();
    let at = fde
        .loc_at()
        .checked_sub(fde.start)
        .ok_or_else(|| bad("the FDE initial location precedes its record start".into()))?; // its initial location, then its address range
    let range = read_u64_le(&out, at + 8, what).map_err(|e| bad(e.to_string()))?;
    let range_end = start
        .checked_add(range)
        .ok_or_else(|| bad("the FDE address range overflows u64".into()))?;
    let last_row = start
        .checked_add(range.max(16) - 16)
        .ok_or_else(|| bad("the FDE tail offset overflows u64".into()))?;
    let moved = |o: u64| map(o).ok_or_else(|| bad(format!("{o:#x} is outside its pieces")));
    let first = moved(start)?;
    let end = moved(last_row)?
        .checked_add(16)
        .ok_or_else(|| bad("stretched FDE end overflows u64".into()))?;
    if end < first {
        return Err(bad("its stretched range underflows".into()));
    }
    let range_slot = out
        .get_mut(at + 8..at + 16)
        .ok_or_else(|| bad("the FDE range is truncated".into()))?;
    range_slot.copy_from_slice(&(end - first).to_le_bytes());
    let (mut loc, mut now, mut p) = (start, first, at + 16);
    while p < out.len() {
        let op = out[p];
        let width = match op {
            0x40..=0x7f => 0,
            0x02 => 1,
            0x03 => 2,
            0x04 => 4,
            _ => usize::MAX,
        };
        if width != usize::MAX {
            if p.checked_add(1 + width).is_none_or(|e| e > out.len()) {
                return Err(bad("an advance runs past the FDE".into()));
            }
            let field = &out[p + 1..p + 1 + width];
            let delta = match width {
                0 => (op & 0x3f) as u64,
                _ => field.iter().rev().fold(0u64, |v, &b| v << 8 | b as u64),
            };
            loc = delta
                .checked_mul(align)
                .and_then(|step| loc.checked_add(step))
                .ok_or_else(|| bad("call frame advance overflows u64".into()))?;
            let to = if loc >= range_end { end } else { moved(loc)? };
            if to < now {
                return Err(bad(format!("its advance to {loc:#x} moves backwards to {to:#x}")));
            }
            let d = (to - now) / align;
            let wide = width > 0 && d >> (8 * width) != 0;
            if (to - now) % align != 0 || (width == 0 && d > 0x3f) || wide {
                return Err(bad(format!("its advance to {loc:#x} cannot reach {to:#x}")));
            }
            match width {
                0 => out[p] = 0x40 | d as u8,
                _ => out[p + 1..p + 1 + width].copy_from_slice(&d.to_le_bytes()[..width]),
            }
            now = to;
            p += 1 + width;
            continue;
        }
        p = cfa_skip(&out, p)
            .map_err(|e| bad(e.to_string()))?
            .ok_or_else(|| {
                bad(format!("call frame instruction {op:#04x}, which compose cannot move"))
            })?;
        if p > out.len() {
            return Err(bad("an instruction runs past the FDE".into()));
        }
    }
    Ok(out)
}

/// Where the call frame instruction at `p` that is no advance ends, or None for one compose does
/// not know (DW_CFA_set_loc among them, whose address it would have to move).
fn cfa_skip(data: &[u8], p: usize) -> io::Result<Option<usize>> {
    let Some(&op) = data.get(p) else {
        return Ok(None);
    };
    let mut q = p + 1;
    let (ulebs, slebs, block) = match (op >> 6, op) {
        (2, _) => (1, 0, false),                                       // offset
        (3, _) | (0, 0x00) | (0, 0x0a) | (0, 0x0b) => (0, 0, false),   // restore, nop, states
        (0, 0x06) | (0, 0x07) | (0, 0x08) | (0, 0x0d) | (0, 0x0e) => (1, 0, false),
        (0, 0x05) | (0, 0x09) | (0, 0x0c) | (0, 0x14) => (2, 0, false),
        (0, 0x11) | (0, 0x12) | (0, 0x15) => (1, 1, false),
        (0, 0x13) => (0, 1, false),
        (0, 0x0f) => (0, 0, true),                                     // def_cfa_expression
        (0, 0x10) | (0, 0x16) => (1, 0, true),                         // (val_)expression
        _ => return Ok(None),
    };
    for _ in 0..ulebs {
        dwarf_line::read_uleb(data, &mut q)?;
    }
    for _ in 0..slebs {
        dwarf_line::read_sleb(data, &mut q)?;
    }
    if block {
        let raw_len = dwarf_line::read_uleb(data, &mut q)?;
        let len = usize::try_from(raw_len).map_err(|_| err("CFA block length overflows"))?;
        q = q
            .checked_add(len)
            .ok_or_else(|| err("CFA block length overflows"))?;
    }
    Ok(Some(q))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_code_align_is_rejected_without_div_zero() {
        let mut fde = vec![0u8; 32];
        fde[0..4].copy_from_slice(&28u32.to_le_bytes());
        fde[4..8].copy_from_slice(&0u32.to_le_bytes()); // FDE (not CIE)
        fde[16..24].copy_from_slice(&16u64.to_le_bytes());
        let rec = FrameRecord {
            start: 0,
            end: fde.len(),
            word: 4,
            cie: Some(0),
        };
        assert!(stretch_fde(&rec, &fde, 0, 0, &Some, "test").is_err());

        let mut cie = vec![0u8; 16];
        cie[0..4].copy_from_slice(&12u32.to_le_bytes());
        cie[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        cie[8] = 1; // version 1
        cie[9] = 0; // empty augmentation
        cie[10] = 0; // code_align = 0
        cie[11] = 0x7c; // data_align = -4
        cie[12] = 0; // return column
        let cie_rec = FrameRecord {
            start: 0,
            end: cie.len(),
            word: 4,
            cie: None,
        };
        assert!(code_align(&cie_rec, &cie, "test").is_err());
    }

    #[test]
    fn frames_index_handles_many_records_and_relocs_without_cubic_scan() {
        // the reported case (1): 10,000 FDE records sharing 1 CIE with one relocation per FDE must index in
        // milliseconds rather than O(N * R * N).
        let n = 10_000usize;
        let mut data = vec![0u8; 16 + 32 * n];
        // CIE at 0..16
        data[0..4].copy_from_slice(&12u32.to_le_bytes());
        data[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        data[8] = 1;
        let mut relas = Vec::with_capacity(n);
        for i in 0..n {
            let s = 16 + 32 * i;
            data[s..s + 4].copy_from_slice(&28u32.to_le_bytes());
            data[s + 4..s + 8].copy_from_slice(&0u32.to_le_bytes());
            data[s + 16..s + 24].copy_from_slice(&16u64.to_le_bytes());
            relas.push(Rela {
                r_offset: (s + 8) as u64,
                r_sym: 1,
                r_type: 2,
                r_addend: (i * 16) as i64,
            });
        }
        let records = parse_frames(&data, "bench").unwrap();
        let f = Frames::build(data, records, relas);
        assert_eq!(f.records.len(), n + 1);
        assert_eq!(f.cie_by_start.get(&0), Some(&0));
        assert_eq!(f.relas_by_rec[n].len(), 1);
        assert!(f.rela_at.contains_key(&f.records[n].loc_at()));
        // Shared CIE + matching relocation lookups work across 10k records.
        assert_eq!(record_owner(&f.records, f.records[n].loc_at() as u64), Some(n));
    }
}
