// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! `cuda-edit compose`: write a one-kernel cubin whose code a SASS composer laid out from several
//! separately compiled cubins (the `cuda-edit/compose@1` spec, EDITING.md section 6e).
//!
//! The composer decides the whole `.text.<kernel>` and says where each range of it, a piece, came
//! from: the shell kernel's own rows, rows of a kernel in another cubin, or new rows it generated.
//! This module takes the ELF and every piece of metadata from the right input and moves it to the
//! new offsets, in this order:
//!
//! 0. the constant banks the shell lacks, and the one `.nv.compat`, each record raised to the
//!    most any input needs by the table in `plan::compat_rule`;
//! 1. the symbols: the kernel's new size, the shell's in-text functions moved, re-pointed or
//!    dropped, a local function symbol for every named piece, and `.nv.constant3`'s objects;
//! 2. the global `.nv.info`: per-function records follow their functions, a copied function
//!    inherits its source function's records, and a new piece's function gets its `frame`;
//! 3. `.nv.info.<kernel>`: every offset-bearing record of every piece, moved, and the kernel-level
//!    attributes merged by the table in `info::merge_rule`;
//! 4. relocations into the shell's text;
//! 5. `.nv.constant2.<kernel>` and `.nv.constant3` as the composer built them (created, as nvcc
//!    writes them, when the shell has none), and the stack sizes;
//! 6. `.nv_debug_ptx_txt` with every source's PTX appended, then `.debug_line` and
//!    `.nv_debug_line_sass`, each piece's rows taken from its own cubin;
//! 7. `.debug_frame`, the call frame information of every kept or copied function;
//! 8. the Mercury sections, emptied, because they describe the shell's old code;
//! 9. symbol indices renumbered everywhere a record names one, then relayout and checks, among
//!    them that each jump table is in the bank where its branch's LDC reads it.
//!
//! Everything is built on a copy of the shell, so a refusal leaves nothing written.

mod banks;
mod frame;
mod info;
mod line;
mod plan;
mod reloc;
mod spec;
mod symbols;

use std::io;
use std::path::{Path, PathBuf};

use crate::cubin::Cubin;

pub use spec::{ConstSymbol, Constant3, NewLines, Piece, PieceFrom, Report, Spec, Stack};

/// The spec's `schema`.
pub const SCHEMA: &str = "cuda-edit/compose@1";

/// The largest constant bank a section may fill (`c[0x2]` and `c[0x3]` take a 16-bit offset).
const BANK_BYTES: usize = 0x1_0000;

/// Section indices from here up are reserved (SHN_ABS, SHN_COMMON, ...), never a section.
const SHN_LORESERVE: u16 = 0xff00;

fn err(m: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("compose: {m}"))
}

fn read_u32_le(data: &[u8], off: usize, what: &str) -> io::Result<u32> {
    let bytes: [u8; 4] = data
        .get(off..off.saturating_add(4))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| err(format!("{what}: truncated 32-bit word at offset {off:#x}")))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(data: &[u8], off: usize, what: &str) -> io::Result<u64> {
    let bytes: [u8; 8] = data
        .get(off..off.saturating_add(8))
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| err(format!("{what}: truncated 64-bit word at offset {off:#x}")))?;
    Ok(u64::from_le_bytes(bytes))
}

/// A composed cubin and what went into it.
pub struct Composed {
    pub bytes: Vec<u8>,
    pub report: Report,
}

/// Read every file the spec names and compose. Refuses, by name, whatever it cannot model.
pub fn compose(spec: &Spec) -> io::Result<Composed> {
    let read = |p: &Path, what: &str| {
        std::fs::read(p).map_err(|e| err(format!("reading {what} {}: {e}", p.display())))
    };
    let ptx_of = |path: &Path, input: &mut plan::Input| -> io::Result<()> {
        let given = spec.ptx.iter().find(|(c, _)| c == path).map(|(_, p)| p);
        input.ptx = line::ptx_records(&input.cb, &input.k, given, &input.what)?;
        Ok(())
    };
    let a_piece_reads = |c: &PathBuf| {
        spec.pieces
            .iter()
            .any(|p| matches!(&p.from, PieceFrom::Cubin { path, .. } if path == c))
    };
    if let Some((c, _)) = spec
        .ptx
        .iter()
        .find(|(c, _)| *c != spec.shell && !a_piece_reads(c))
    {
        return Err(err(format!(
            "`ptx` names {}, which is neither the shell nor a piece's cubin",
            c.display()
        )));
    }
    let mut shell = plan::Input::load(
        read(&spec.shell, "the shell")?,
        &spec.kernel,
        "the shell".into(),
    )?;
    ptx_of(&spec.shell, &mut shell)?;
    // Compose renumbers sections through the 16-bit `e_shstrndx` and `st_shndx` fields, so a shell that
    // needs the extended numbering is refused, never written with a renumbered sentinel.
    if shell.cb.elf.sections.len() >= usize::from(SHN_LORESERVE) {
        return Err(err(format!(
            "the shell has {} sections; compose takes fewer than {SHN_LORESERVE:#x}",
            shell.cb.elf.sections.len()
        )));
    }
    if shell.cb.kernels().len() != 1 {
        return Err(err(format!(
            "the shell holds {} kernels; compose writes a cubin of one kernel, so the shell must \
             hold only `{}`",
            shell.cb.kernels().len(),
            spec.kernel
        )));
    }
    if !shell.k.is_entry {
        return Err(err(format!(
            "the shell's `{}` is not a kernel entry",
            spec.kernel
        )));
    }
    let mut sources: Vec<plan::Input> = Vec::new();
    let mut origins = Vec::with_capacity(spec.pieces.len());
    for p in &spec.pieces {
        origins.push(match &p.from {
            PieceFrom::Shell => plan::Origin::Shell,
            PieceFrom::New => plan::Origin::New,
            PieceFrom::Cubin { path, kernel } => {
                let what = format!("`{}` kernel `{kernel}`", path.display());
                let at = match sources.iter().position(|s| s.what == what) {
                    Some(i) => i,
                    None => {
                        let mut src =
                            plan::Input::load(read(path, "a source cubin")?, kernel, what)?;
                        ptx_of(path, &mut src)?;
                        sources.push(src);
                        sources.len() - 1
                    }
                };
                plan::Origin::Source(at)
            }
        });
    }
    let text = read(&spec.text, "the text")?;
    let plan = plan::Plan {
        spec,
        shell,
        sources,
        origins,
        text,
    };
    plan::check_inputs(&plan)?;
    let constant2 = match &spec.constant2 {
        Some(p) => Some(read(p, "constant2")?),
        None => None,
    };
    let constant3 = match &spec.constant3 {
        Some(c) => Some(read(&c.path, "constant3")?),
        None => None,
    };
    compose_plan(&plan, constant2, constant3)
}

/// Compose from loaded, checked inputs.
fn compose_plan(
    plan: &plan::Plan,
    constant2: Option<Vec<u8>>,
    constant3: Option<Vec<u8>>,
) -> io::Result<Composed> {
    let shell = &plan.shell;
    let spec = plan.spec;
    let mut work = shell.cb.clone();
    let mut report = Report {
        kernel: spec.kernel.clone(),
        text_len: plan.text.len() as u32,
        pieces: spec.pieces.len(),
        ..Report::default()
    };

    // 0. the constant banks the spec fills and the shell lacks, at the end of the section table
    //    until step 9 puts them where nvcc does
    let banks = banks::create_banks(&mut work, plan, &mut report)?;

    // 0b. the one .nv.compat, covering every input
    if let Some((compat, raised)) = plan::merge_compat(plan)? {
        let i = work
            .elf
            .find_section(".nv.compat")
            .ok_or_else(|| err("missing .nv.compat section after merge_compat"))?;
        work.set_nvinfo_entries_for(i, &compat, &spec.kernel)?;
        report.compat_raised = raised;
    }

    // 1. the symbols, in the shell's index space, with new ones after the shell's
    let c3_len = constant3.as_ref().map(Vec::len);
    let mut syms = symbols::plan_symbols(plan, &work, &banks, c3_len, &mut report)?;

    // 2. the global .nv.info's per-function records and the stack
    let mut global = info::compose_global_info(plan, &syms, &mut report)?;

    // 3. .nv.info.<kernel>
    let mut info = info::compose_kernel_info(plan, &mut report)?;

    // 4. the text, and relocations into it and against its symbols
    work.set_section_data(shell.k.text_section, plan.text.clone());
    reloc::move_shell_relocations(&mut work, plan, &syms)?;

    // 5. the constant banks the composer built
    if let Some(bytes) = constant2 {
        report.constant2 = Some(bytes.len());
        banks::write_constant2(&mut work, plan, &info, bytes)?;
    }
    if let Some(bytes) = constant3 {
        report.constant3 = Some(bytes.len());
        let c3 = work
            .elf
            .find_section(".nv.constant3")
            .ok_or_else(|| err("missing .nv.constant3 section after create_banks"))?;
        work.set_section_data(c3, bytes);
    }

    // 6. the PTX text every copied row's PTX line points into, then the line tables (they may add
    //    names to .debug_str)
    let ptx_base = line::compose_ptx(&mut work, plan);
    let mut debug_str = line::DebugStr::of(&work, &plan.sources);
    for name in [".debug_line", ".nv_debug_line_sass"] {
        let rows = line::compose_line_section(
            &mut work,
            plan,
            name,
            ptx_base.as_deref(),
            &mut debug_str,
            &mut report,
        )?;
        if let Some(rows) = rows {
            report.line_rows.push((name.to_string(), rows));
        }
    }
    report.debug_str_added = debug_str.added;
    debug_str.write(&mut work)?;

    // 7. call frame information
    frame::compose_frames(&mut work, plan, &syms, &mut report)?;

    // 8. Mercury
    report.mercury_emptied = symbols::empty_mercury(&mut work);

    // 9. symbol indices, then the layout and the checks
    symbols::renumber_symbols(&mut work, plan, &mut syms, &mut global, &mut info)?;
    if let Some(g) = work.elf.find_section(".nv.info") {
        work.set_nvinfo_entries_for(g, &global, &spec.kernel)?;
    }
    let info_sec = shell
        .k
        .info_section
        .ok_or_else(|| err("shell kernel has no .nv.info section"))?;
    work.set_nvinfo_entries_for(info_sec, &info, &spec.kernel)?;
    unpin_grown_sections(&mut work, &shell.cb);
    banks::place_banks(&mut work, plan, &banks)?;
    work.relayout();

    banks::check_indirect_branches(&work, plan, &info)?;
    let introduced = work.introduced_diagnostics(&shell.bytes)?;
    if !introduced.is_empty() {
        return Err(err(format!(
            "the composed cubin failed validate(): {}",
            introduced.join("; ")
        )));
    }
    let k = work
        .kernel(&spec.kernel)
        .ok_or_else(|| err("the composed cubin lost its kernel"))?;
    report.regcount = k.regcount;
    let out = work
        .try_to_bytes()
        .map_err(|e| err(format!("the composed cubin cannot be serialized: {e}")))?;
    Cubin::parse(&out).map_err(|e| err(format!("the composed cubin does not parse back: {e}")))?;
    Ok(Composed { bytes: out, report })
}

/// `relayout` keeps sections that shared a file offset at one offset (Mercury's aliases of the
/// constant banks), and an empty section shares its neighbour's offset. So a section that grew
/// from empty, or is new, gets a placeholder offset of its own first; otherwise it would land on
/// the bytes of the section it was next to.
fn unpin_grown_sections(work: &mut Cubin, shell: &Cubin) {
    for (i, s) in work.elf.sections.iter_mut().enumerate() {
        let was_empty = shell
            .elf
            .sections
            .get(i)
            .is_none_or(|o| o.header.sh_size == 0);
        if was_empty && !s.header.is_nobits() && s.header.sh_size != 0 {
            s.header.sh_offset = u64::MAX - i as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::frame::{parse_frames, stretch_fde, FrameRecord};

    /// A 64-bit FDE of `range` bytes at 0 whose instructions are `ins`, and its record.
    fn fde(range: u64, ins: &[u8]) -> (Vec<u8>, FrameRecord) {
        let mut d = vec![0xff; 4];
        d.extend((8 + 8 + 8 + ins.len() as u64).to_le_bytes());
        d.extend([0u8; 8]); // its CIE's offset
        d.extend(0u64.to_le_bytes());
        d.extend(range.to_le_bytes());
        d.extend(ins);
        let end = d.len();
        let rec = FrameRecord {
            start: 0,
            end,
            word: 8,
            cie: Some(0),
        };
        (d, rec)
    }

    #[test]
    fn an_fde_cut_by_new_rows_moves_each_location_past_them() {
        // advance 0x20 bytes, define the CFA, advance 0x40 more, as nvcc writes them (code
        // alignment 4)
        let ins = [0x04, 0x08, 0, 0, 0, 0x0c, 0x01, 0x00, 0x04, 0x10, 0, 0, 0, 0x00];
        let (d, rec) = fde(0x80, &ins);
        let map = |o: u64| (o < 0x80).then_some(if o < 0x30 { o } else { o + 16 });
        let out = stretch_fde(&rec, &d, 4, 0, &map, "test").unwrap();
        let at = rec.loc_at();
        assert_eq!(out[at + 8..at + 16], 0x90u64.to_le_bytes(), "the range spans the new row");
        // the first location (0x20) stays; the second (0x60) is past the row, so 0x14 words on
        let want = [0x04, 0x08, 0, 0, 0, 0x0c, 0x01, 0x00, 0x04, 0x14, 0, 0, 0, 0x00];
        assert_eq!(out[at + 16..], want);
    }

    #[test]
    fn an_fde_compose_cannot_move_is_refused() {
        let map = |o: u64| (o < 0x400).then_some(if o < 0x10 { o } else { o + 0x400 });
        // DW_CFA_set_loc names an address, which would need moving
        let (d, rec) = fde(0x400, &[0x01, 0, 0, 0, 0, 0, 0, 0, 0]);
        let e = stretch_fde(&rec, &d, 4, 0, &map, "test").unwrap_err();
        assert!(e.to_string().contains("call frame instruction 0x01"), "{e}");
        // an advance_loc1 of 0x20 bytes cannot reach 0x420, 0x108 words on
        let (d, rec) = fde(0x400, &[0x02, 0x08]);
        let e = stretch_fde(&rec, &d, 4, 0, &map, "test").unwrap_err();
        assert!(e.to_string().contains("its advance to 0x20 cannot reach 0x420"), "{e}");
    }

    #[test]
    fn malformed_debug_frame_truncation_returns_err() {
        assert!(parse_frames(&[0x10, 0x00], "test").is_err());
        assert!(parse_frames(&[0xff, 0xff, 0xff, 0xff, 0x08, 0x00], "test").is_err());
        let (d, rec) = fde(0x40, &[0x04, 0x04, 0x00, 0x00, 0x00]);
        let truncated = FrameRecord {
            start: 0,
            end: rec.loc_at() + 8,
            word: 8,
            cie: Some(0),
        };
        let map = |o: u64| Some(o);
        assert!(stretch_fde(&truncated, &d, 4, 0, &map, "test").is_err());
    }
}
