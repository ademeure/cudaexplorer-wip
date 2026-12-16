// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! DWARF 2 and 3 .debug_line/.nv_debug_line_sass rewriting through cuda-edit/line-map@1 (CUDA 13.4
//! writes version 2 with opcode_base 10; 13.5 writes version 3 with opcode_base 13 and emits
//! DW_LNS_set_prologue_end, which is kept as a row flag and re-emitted where nvcc puts it).
//! Only the edited kernel sequence changes; preserve headers, other sequences and set_address relocations.
//! Rows follow provenance or synthesized file/line tags; end_sequence equals edited text length.
//! NVIDIA inline-call markers (0x90) hold two ULEBs: the 1-based index, within the sequence, of the
//! inlined-at (call-site) row, then the .debug_str offset of the inlined function's name. nvdisasm -gi
//! follows the index chain; ptxas always points strictly backwards. The rewrite renumbers the index and
//! refuses any marker that would not point strictly backwards, since a cycle melts nvdisasm -gi.
//! Mercury twins are mirrored when compatible, otherwise emptied with a note; vendor capmerc text differs.

use std::io;

use crate::cubin::{Cubin, INSTR_BYTES};
use crate::elf::{self, Rela};
use crate::json::{self, Value as Jv};

fn err(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

/// A named refusal: an inline marker whose inlined-at row would not precede it. nvdisasm -gi
/// follows that index, so a self or forward reference can close a cycle that it expands until
/// it runs out of memory (CUDA 13.4). It also reports a sequence whose inline groups, replayed
/// where the map enters them again, would pass the bound on composed rows (`compose_rows`), a
/// bound that only the markers cause, because without them no group is replayed. Callers that may
/// degrade (the CLI's `auto`) drop markers on this error and never probe the stream.
#[derive(Debug)]
pub struct InlineCtxRefused(pub String);

impl std::fmt::Display for InlineCtxRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "inline markers refused: {}", self.0)
    }
}

impl std::error::Error for InlineCtxRefused {}

fn inline_refusal(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, InlineCtxRefused(m.into()))
}

/// True when `e` is an [`InlineCtxRefused`] refusal.
pub fn is_inline_ctx_refusal(e: &io::Error) -> bool {
    e.get_ref()
        .is_some_and(|inner| inner.downcast_ref::<InlineCtxRefused>().is_some())
}

/// The two operands of a 0x90 marker: (1-based inlined-at row index, .debug_str offset).
pub fn inline_ctx_operands(bytes: &[u8]) -> io::Result<(u64, u64)> {
    let mut p = 0usize;
    let a = read_uleb(bytes, &mut p)?;
    let b = read_uleb(bytes, &mut p)?;
    if p != bytes.len() || (a, b) == (0, 0) {
        return Err(err(
            "inline_ctx must hold two ULEB128 operands, not both zero",
        ));
    }
    Ok((a, b))
}

/// Canonical operand bytes for a 0x90 marker.
pub fn inline_ctx_bytes(at_row: u64, name_str: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(4);
    write_uleb(&mut out, at_row);
    write_uleb(&mut out, name_str);
    out
}

//

pub(crate) fn read_uleb(data: &[u8], pos: &mut usize) -> io::Result<u64> {
    let start = *pos;
    let mut result: u64 = 0;
    let mut shift = 0u32;
    loop {
        let b = *data.get(*pos).ok_or_else(|| err("uleb128 runs past end"))?;
        *pos += 1;
        if shift == 63 && b > 1 {
            return Err(err(format!("the uleb128 at byte {start:#x} overflows u64")));
        }
        result |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

pub(crate) fn read_sleb(data: &[u8], pos: &mut usize) -> io::Result<i64> {
    let start = *pos;
    let mut result: i64 = 0;
    let mut shift = 0u32;
    loop {
        let b = *data.get(*pos).ok_or_else(|| err("sleb128 runs past end"))?;
        *pos += 1;
        if shift == 63 {
            if b != 0 && b != 0x7f {
                return Err(err(format!("the sleb128 at byte {start:#x} overflows i64")));
            }
            if b & 0x40 != 0 {
                result |= -1i64 << 63;
            }
            return Ok(result);
        }
        result |= ((b & 0x7f) as i64) << shift;
        shift += 7;
        if b & 0x80 == 0 {
            if b & 0x40 != 0 {
                result |= -1i64 << shift; // sign-extend
            }
            return Ok(result);
        }
    }
}

fn write_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            return;
        }
    }
}

fn write_sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7; // arithmetic shift
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            return;
        }
    }
}

fn read_cstr(data: &[u8], pos: &mut usize) -> io::Result<String> {
    let start = *pos;
    while *data.get(*pos).ok_or_else(|| err("string runs past end"))? != 0 {
        *pos += 1;
    }
    let s = String::from_utf8_lossy(&data[start..*pos]).into_owned();
    *pos += 1; // the NUL
    Ok(s)
}

//

/// One row of the decoded line table (one "matrix row" in DWARF terms).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineRow {
    /// Absolute address (the `DW_LNE_set_address` base plus PC advances).
    pub address: u64,
    /// File index into the unit's file table (1-based in DWARF 2 and 3).
    pub file: u64,
    pub line: i64,
    pub column: u64,
    pub is_stmt: bool,
    /// The 0x90 marker operand in effect: two canonical ULEBs, the 1-based sequence row index of the
    /// inlined-at row, then the .debug_str offset of the inlined function's name (not a line).
    /// All-zero clears to None.
    pub inline_ctx: Option<Vec<u8>>,
    /// DW_LNS_set_prologue_end preceded this row (DWARF 3 and later). cuda-gdb places a
    /// function's breakpoint at the first row that carries it.
    pub prologue_end: bool,
    /// True for the final row of a sequence. Its `address` is one past the
    /// last byte of code the sequence covers.
    pub end_sequence: bool,
}

/// One entry of a unit's file table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileEntry {
    pub name: String,
    pub dir: u64,
    pub mtime: u64,
    pub size: u64,
}

/// One decoded sequence (set_address ... end_sequence) of a unit.
#[derive(Clone, Debug)]
pub struct Sequence {
    /// Byte range of the sequence in the section (first opcode to one past
    /// the `DW_LNE_end_sequence`).
    pub start: usize,
    pub end: usize,
    /// Section-relative offset of the `DW_LNE_set_address` operand, when the
    /// sequence has exactly one. This is where the relocation points.
    pub set_addr_off: Option<usize>,
    /// The operand bytes, kept verbatim (usually 8 zero bytes + relocation).
    pub set_addr_bytes: Vec<u8>,
    /// Base address: the operand value. Row addresses are base + text offset.
    pub base: u64,
    /// Raw bytes of unknown extended opcodes seen before the first row.
    /// The encoder replays them right after set_address.
    pub preamble: Vec<u8>,
    pub rows: Vec<LineRow>,
    /// Reproducible sequences have one initial set_address, no later unknown opcodes,
    /// and no set_basic_block/define_file; inline marker state is reproducible.
    pub clean: bool,
    /// When not clean: each construct that prevents re-encoding, by name.
    pub unclean_why: Vec<String>,
}

/// One decoded unit (compile unit) of a line section.
#[derive(Clone, Debug)]
pub struct Unit {
    /// Byte range of the unit in the section.
    pub start: usize,
    pub end: usize,
    /// Where the line program begins (from the header_length field).
    pub program_start: usize,
    /// The header's DWARF version: 2 (CUDA 13.4) or 3 (CUDA 13.5).
    pub version: u16,
    pub min_inst: u64,
    pub default_is_stmt: bool,
    pub line_base: i64,
    pub line_range: u64,
    pub opcode_base: u64,
    pub std_lens: Vec<u8>,
    pub include_dirs: Vec<String>,
    pub files: Vec<FileEntry>,
    /// Section-relative offset of the file table's terminating 0 byte.
    /// New file entries are inserted here.
    pub file_term_off: usize,
    pub sequences: Vec<Sequence>,
}

impl Unit {
    /// True when standard opcode 10 is DW_LNS_set_prologue_end with no operands: a version 3+
    /// unit whose opcode_base covers it. A DWARF 2 unit has no such opcode.
    pub fn has_prologue_end(&self) -> bool {
        self.version >= 3 && self.opcode_base > 10 && self.std_lens.get(9) == Some(&0)
    }
}

/// Decode every unit of a `.debug_line`-shaped section.
pub fn parse_section(data: &[u8]) -> io::Result<Vec<Unit>> {
    let mut units = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let unit = parse_unit(data, pos)?;
        if unit.end <= pos {
            return Err(err("line unit does not advance"));
        }
        pos = unit.end;
        units.push(unit);
    }
    Ok(units)
}

fn parse_unit(data: &[u8], start: usize) -> io::Result<Unit> {
    let need = |n: usize, pos: usize| -> io::Result<()> {
        if pos.checked_add(n).is_none_or(|end| end > data.len()) {
            Err(err("line unit header runs past end"))
        } else {
            Ok(())
        }
    };
    need(4, start)?;
    let unit_length = u32::from_le_bytes([
        data[start],
        data[start + 1],
        data[start + 2],
        data[start + 3],
    ]);
    if unit_length == 0xffff_ffff {
        return Err(err("64-bit DWARF is not supported"));
    }
    let unit_len_usize =
        usize::try_from(unit_length).map_err(|_| err("line unit length overflow"))?;
    let end = start
        .checked_add(4)
        .and_then(|p| p.checked_add(unit_len_usize))
        .filter(|&e| e <= data.len())
        .ok_or_else(|| err("line unit length exceeds the section"))?;
    need(2 + 4 + 5, start + 4)?;
    let version = u16::from_le_bytes([data[start + 4], data[start + 5]]);
    // DWARF 3 keeps DWARF 2's header layout (version 4 adds maximum_operations_per_instruction,
    // version 5 rewrites the tables), so one header reader serves both.
    if version != 2 && version != 3 {
        return Err(err(format!(
            "line table is DWARF version {version}, not 2 or 3"
        )));
    }
    let header_length = u32::from_le_bytes([
        data[start + 6],
        data[start + 7],
        data[start + 8],
        data[start + 9],
    ]);
    let hdr_len_usize =
        usize::try_from(header_length).map_err(|_| err("line header length overflow"))?;
    let program_start = start
        .checked_add(10)
        .and_then(|p| p.checked_add(hdr_len_usize))
        .filter(|&p| p <= end)
        .ok_or_else(|| err("line program start exceeds the unit"))?;
    let mut pos = start + 10;
    let min_inst = data[pos] as u64;
    let default_is_stmt = data[pos + 1] != 0;
    let line_base = data[pos + 2] as i8 as i64;
    let line_range = data[pos + 3] as u64;
    let opcode_base = data[pos + 4] as u64;
    pos += 5;
    if min_inst == 0 || line_range == 0 || opcode_base == 0 {
        return Err(err("degenerate line unit header"));
    }
    need(opcode_base as usize - 1, pos)?;
    let std_lens = data[pos..pos + opcode_base as usize - 1].to_vec();
    pos += opcode_base as usize - 1;

    let mut include_dirs = Vec::new();
    loop {
        if pos >= end {
            return Err(err("directory table runs past the unit"));
        }
        if data[pos] == 0 {
            pos += 1;
            break;
        }
        include_dirs.push(read_cstr(data, &mut pos)?);
    }
    let mut files = Vec::new();
    loop {
        if pos >= end {
            return Err(err("file table runs past the unit"));
        }
        if data[pos] == 0 {
            break;
        }
        let name = read_cstr(data, &mut pos)?;
        let dir = read_uleb(data, &mut pos)?;
        let mtime = read_uleb(data, &mut pos)?;
        let size = read_uleb(data, &mut pos)?;
        files.push(FileEntry {
            name,
            dir,
            mtime,
            size,
        });
    }
    let file_term_off = pos;
    // pos + 1 (the terminator) up to program_start may hold padding bytes.
    if program_start < pos + 1 {
        return Err(err("line program overlaps the file table"));
    }

    let mut unit = Unit {
        start,
        end,
        program_start,
        version,
        min_inst,
        default_is_stmt,
        line_base,
        line_range,
        opcode_base,
        std_lens,
        include_dirs,
        files,
        file_term_off,
        sequences: Vec::new(),
    };
    unit.sequences = decode_program(&unit, data, program_start, end)?;
    Ok(unit)
}

/// Decode the opcode stream in `data[from..to]` under `unit`'s header.
/// Offsets stored in the sequences are absolute in `data`.
pub fn decode_program(
    unit: &Unit,
    data: &[u8],
    from: usize,
    to: usize,
) -> io::Result<Vec<Sequence>> {
    if from > to || to > data.len() {
        return Err(err("line program bounds are out of range"));
    }
    if unit.line_range == 0
        || unit.opcode_base == 0
        || unit.opcode_base > 256
        || (unit.opcode_base - 1) as usize > unit.std_lens.len()
    {
        return Err(err("degenerate line unit parameters"));
    }
    let data = &data[..to]; // absolute offsets stay valid; reads stop at the unit end
    let mut sequences = Vec::new();
    let mut pos = from;

    // Per-sequence decoder state.
    struct St {
        seq_start: usize,
        address: u64,
        file: u64,
        line: i64,
        column: u64,
        is_stmt: bool,
        rows: Vec<LineRow>,
        set_addr_off: Option<usize>,
        set_addr_bytes: Vec<u8>,
        base: u64,
        preamble: Vec<u8>,
        inline_ctx: Option<Vec<u8>>,
        prologue_end: bool, // set_prologue_end seen since the last row
        unclean: Vec<String>,
        touched: bool, // any meaningful opcode seen in this sequence
    }
    let fresh = |pos: usize| St {
        seq_start: pos,
        address: 0,
        file: 1,
        line: 1,
        column: 0,
        is_stmt: unit.default_is_stmt,
        rows: Vec::new(),
        set_addr_off: None,
        set_addr_bytes: Vec::new(),
        base: 0,
        preamble: Vec::new(),
        inline_ctx: None,
        prologue_end: false,
        unclean: Vec::new(),
        touched: false,
    };
    let mut st = fresh(pos);

    while pos < to {
        let op_start = pos;
        let op = data[pos];
        pos += 1;
        if op == 0 {
            // Extended opcode.
            let raw_len = read_uleb(data, &mut pos)?;
            let len = usize::try_from(raw_len)
                .map_err(|_| err("extended opcode length overflows platform usize"))?;
            let op_end = pos
                .checked_add(len)
                .filter(|&e| e <= to)
                .ok_or_else(|| err("extended opcode runs past the unit"))?;
            if len == 0 {
                // Zero-length padding op; nvcc emits these. No effect.
                continue;
            }
            let sub = data[pos];
            let operand = &data[pos + 1..op_end];
            match sub {
                0x01 => {
                    // end_sequence. Only the address and prologue_end mean
                    // anything on this row (nvcc 13.5 flags the end of a
                    // one-row kernel); normalize the rest so comparisons are stable.
                    st.rows.push(LineRow {
                        address: st.address,
                        file: 1,
                        line: 1,
                        column: 0,
                        is_stmt: unit.default_is_stmt,
                        inline_ctx: None,
                        prologue_end: std::mem::take(&mut st.prologue_end),
                        end_sequence: true,
                    });
                    pos += len;
                    sequences.push(Sequence {
                        start: st.seq_start,
                        end: pos,
                        set_addr_off: st.set_addr_off,
                        set_addr_bytes: std::mem::take(&mut st.set_addr_bytes),
                        base: st.base,
                        preamble: std::mem::take(&mut st.preamble),
                        rows: std::mem::take(&mut st.rows),
                        clean: st.unclean.is_empty(),
                        unclean_why: std::mem::take(&mut st.unclean),
                    });
                    st = fresh(pos);
                    continue;
                }
                0x02 => {
                    // set_address
                    let mut v: u64 = 0;
                    for (i, b) in operand.iter().enumerate() {
                        if i < 8 {
                            v |= (*b as u64) << (8 * i);
                        } else if *b != 0 {
                            return Err(err("set_address operand exceeds u64"));
                        }
                    }
                    st.address = v;
                    if st.set_addr_off.is_some() || !st.rows.is_empty() {
                        // A second set_address, or one after rows started:
                        // the encoder cannot reproduce this shape.
                        st.unclean.push(if st.set_addr_off.is_some() {
                            "a second DW_LNE_set_address in one sequence".to_string()
                        } else {
                            "DW_LNE_set_address after rows".to_string()
                        });
                    } else {
                        st.set_addr_off = Some(pos + 1);
                        st.set_addr_bytes = operand.to_vec();
                        st.base = v;
                    }
                    st.touched = true;
                }
                0x03 => {
                    // define_file mutates the file table mid-program.
                    st.unclean.push("DW_LNE_define_file".to_string());
                    st.touched = true;
                }
                0x90 => {
                    // 0x90 holds two ULEBs: the 1-based inlined-at row index within the sequence, then the
                    // .debug_str offset of the inlined function's name. (0, 0) clears the context, and a
                    // malformed operand makes the sequence unclean.
                    let mut p2 = 0usize;
                    let parsed = (|| {
                        let a = read_uleb(operand, &mut p2).ok()?;
                        let b = read_uleb(operand, &mut p2).ok()?;
                        if p2 == operand.len() {
                            Some((a, b))
                        } else {
                            None
                        }
                    })();
                    match parsed {
                        Some((0, 0)) => st.inline_ctx = None,
                        Some((a, b)) => st.inline_ctx = Some(inline_ctx_bytes(a, b)),
                        None => st
                            .unclean
                            .push("vendor opcode 0x90 with a malformed operand".to_string()),
                    }
                    st.touched = true;
                }
                _ => {
                    // Unknown (vendor) extended opcode.
                    if st.rows.is_empty() && st.set_addr_off.is_some() {
                        st.preamble.extend_from_slice(&data[op_start..pos + len]);
                    } else {
                        st.unclean.push(format!(
                            "vendor extended opcode {sub:#04x} {}",
                            if st.rows.is_empty() {
                                "before set_address"
                            } else {
                                "after rows"
                            }
                        ));
                    }
                    st.touched = true;
                }
            }
            pos += len;
        } else if (op as u64) < unit.opcode_base {
            st.touched = true;
            match op {
                0x01 => {
                    st.rows.push(LineRow {
                        address: st.address,
                        file: st.file,
                        line: st.line,
                        column: st.column,
                        is_stmt: st.is_stmt,
                        inline_ctx: st.inline_ctx.clone(),
                        prologue_end: std::mem::take(&mut st.prologue_end),
                        end_sequence: false,
                    });
                }
                0x02 => {
                    let d = read_uleb(data, &mut pos)?;
                    st.address = st.address.wrapping_add(d.wrapping_mul(unit.min_inst));
                }
                0x03 => {
                    let delta = read_sleb(data, &mut pos)?;
                    st.line = st.line.checked_add(delta).ok_or_else(|| {
                        err(format!("DW_LNS_advance_line ending at byte {pos:#x} overflows the line number"))
                    })?;
                }
                0x04 => {
                    st.file = read_uleb(data, &mut pos)?;
                }
                0x05 => {
                    st.column = read_uleb(data, &mut pos)?;
                }
                0x06 => {
                    st.is_stmt = !st.is_stmt;
                }
                0x07 => {
                    // basic_block: not modeled; the encoder would lose it.
                    st.unclean.push("DW_LNS_set_basic_block".to_string());
                }
                0x08 => {
                    let adj = 255u64.saturating_sub(unit.opcode_base);
                    st.address = st
                        .address
                        .wrapping_add((adj / unit.line_range).wrapping_mul(unit.min_inst));
                }
                0x09 => {
                    if pos.checked_add(2).is_none_or(|e| e > to) {
                        return Err(err("fixed_advance_pc runs past the unit"));
                    }
                    let d = u16::from_le_bytes([data[pos], data[pos + 1]]) as u64;
                    pos += 2;
                    st.address = st.address.wrapping_add(d);
                }
                0x0a if unit.has_prologue_end() => {
                    // set_prologue_end flags the next row; every row resets it.
                    st.prologue_end = true;
                }
                _ => {
                    // A standard opcode this model does not re-encode: DWARF 3's set_epilogue_begin
                    // (0x0b) and set_isa (0x0c), or anything a header declares past them.
                    // Skip its declared uleb operands; mark not clean.
                    let n = unit
                        .std_lens
                        .get((op - 1) as usize)
                        .copied()
                        .ok_or_else(|| err("standard opcode outside header table"))?
                        as usize;
                    for _ in 0..n {
                        read_uleb(data, &mut pos)?;
                    }
                    let name = match (op, unit.version >= 3) {
                        (0x0a, true) => " (DW_LNS_set_prologue_end with operands)",
                        (0x0b, true) => " (DW_LNS_set_epilogue_begin)",
                        (0x0c, true) => " (DW_LNS_set_isa)",
                        _ => "",
                    };
                    st.unclean.push(format!(
                        "standard opcode {op:#04x}{name} outside the modeled DWARF {} set",
                        unit.version
                    ));
                }
            }
        } else {
            // Special opcode: advance address and line, then append a row.
            st.touched = true;
            let adj = op as u64 - unit.opcode_base;
            st.address = st
                .address
                .wrapping_add((adj / unit.line_range).wrapping_mul(unit.min_inst));
            let line_step = unit
                .line_base
                .checked_add((adj % unit.line_range) as i64)
                .ok_or_else(|| err(format!("the special opcode at byte {op_start:#x} overflows its line step")))?;
            st.line = st.line.checked_add(line_step).ok_or_else(|| {
                err(format!("the special opcode at byte {op_start:#x} overflows the line number"))
            })?;
            st.rows.push(LineRow {
                address: st.address,
                file: st.file,
                line: st.line,
                column: st.column,
                is_stmt: st.is_stmt,
                inline_ctx: st.inline_ctx.clone(),
                prologue_end: std::mem::take(&mut st.prologue_end),
                end_sequence: false,
            });
        }
    }
    if st.touched {
        return Err(err("line program ends inside a sequence (no end_sequence)"));
    }
    Ok(sequences)
}

//

/// Preserve set_address operands/preamble; rows are address-ordered and only the last ends the sequence.
/// Inline markers are re-encoded canonically; one whose inlined-at row does not precede it is an
/// [`InlineCtxRefused`] refusal. DW_LNS_set_prologue_end goes where nvcc 13.5 puts it: first among
/// a row's opcodes, and after the final address advance for the end_sequence row. A unit without
/// that opcode refuses a prologue_end row.
/// Return bytes and the set_address operand position.
pub fn encode_sequence(
    unit: &Unit,
    set_addr_bytes: &[u8],
    preamble: &[u8],
    base: u64,
    rows: &[LineRow],
) -> io::Result<(Vec<u8>, usize)> {
    let Some((last, body)) = rows.split_last() else {
        return Err(err("cannot encode a sequence with no rows"));
    };
    if !last.end_sequence || body.iter().any(|r| r.end_sequence) {
        return Err(err("exactly the last row must be end_sequence"));
    }
    if unit.min_inst == 0 || unit.line_range == 0 {
        return Err(err(
            "invalid DWARF line header (min_inst or line_range is zero)",
        ));
    }
    let mut out = Vec::new();
    // set_address
    out.push(0x00);
    write_uleb(&mut out, 1 + set_addr_bytes.len() as u64);
    out.push(0x02);
    let operand_off = out.len();
    out.extend_from_slice(set_addr_bytes);
    out.extend_from_slice(preamble);

    let mut address = base;
    let mut file: u64 = 1;
    let mut line: i64 = 1;
    let mut column: u64 = 0;
    let mut is_stmt = unit.default_is_stmt;
    let mut inline_ctx: Option<Vec<u8>> = None;

    let advance = |to_addr: u64, address: &mut u64| -> io::Result<u64> {
        if to_addr < *address {
            return Err(err("rows are not sorted by address"));
        }
        let d = to_addr - *address;
        let steps = d / unit.min_inst;
        if !d.is_multiple_of(unit.min_inst) {
            return Err(err("address delta is not a multiple of min_inst"));
        }
        *address = to_addr;
        Ok(steps)
    };

    let prologue_end = |out: &mut Vec<u8>, i: usize, r: &LineRow| -> io::Result<()> {
        if !r.prologue_end {
            return Ok(());
        }
        if !unit.has_prologue_end() {
            return Err(err(format!(
                "row {} (address {:#x}) carries prologue_end, which a DWARF {} unit with \
                 opcode_base {} cannot encode",
                i + 1,
                r.address,
                unit.version,
                unit.opcode_base
            )));
        }
        out.push(0x0a);
        Ok(())
    };

    for (i, r) in body.iter().enumerate() {
        prologue_end(&mut out, i, r)?;
        // Every marker's inlined-at index must name an earlier row of this sequence (1-based, so
        // 1..=i for row i). nvdisasm -gi follows it, and a self or forward reference can loop.
        if let Some(bytes) = &r.inline_ctx {
            let (at, _) = inline_ctx_operands(bytes)?;
            if at == 0 || at > i as u64 {
                return Err(inline_refusal(format!(
                    "row {} (address {:#x}) names inlined-at row {at}, which does not precede it",
                    i + 1,
                    r.address
                )));
            }
        }
        // nvdisasm is position-sensitive: clear markers precede row opcodes; set markers follow address advance.
        let marker: Option<Vec<u8>> = match (&r.inline_ctx, &inline_ctx) {
            (a, b) if a == b => None,
            (Some(bytes), _) => {
                // Re-encode canonically rather than copying operand bytes.
                let (at, name) = inline_ctx_operands(bytes)?;
                Some(inline_ctx_bytes(at, name))
            }
            (None, _) => {
                out.extend_from_slice(&[0x00, 0x03, 0x90, 0x00, 0x00]);
                inline_ctx = None;
                None
            }
        };
        if r.file != file {
            out.push(0x04);
            write_uleb(&mut out, r.file);
            file = r.file;
        }
        if r.column != column {
            out.push(0x05);
            write_uleb(&mut out, r.column);
            column = r.column;
        }
        if r.is_stmt != is_stmt {
            out.push(0x06);
            is_stmt = r.is_stmt;
        }
        let op_units = advance(r.address, &mut address)?;
        let mut d_line = r
            .line
            .checked_sub(line)
            .ok_or_else(|| err(format!("the row at {:#x} has a line delta that overflows", r.address)))?;
        line = r.line;
        if let Some(bytes) = marker {
            // Advance first, then the marker, then the line delta and an
            // explicit copy — nvcc's own opcode shape for these rows.
            if op_units != 0 {
                out.push(0x02);
                write_uleb(&mut out, op_units);
            }
            out.push(0x00);
            write_uleb(&mut out, 1 + bytes.len() as u64);
            out.push(0x90);
            out.extend_from_slice(&bytes);
            if d_line != 0 {
                out.push(0x03);
                write_sleb(&mut out, d_line);
            }
            out.push(0x01); // copy
            inline_ctx = r.inline_ctx.clone();
            continue;
        }
        // Try one special opcode for the whole (line, address) step.
        let special = |dl: i64, du: u64| -> Option<u8> {
            let line_end = unit.line_base.checked_add(unit.line_range as i64)?;
            if dl < unit.line_base || dl >= line_end {
                return None;
            }
            let dl_off = dl.checked_sub(unit.line_base)?;
            // Checked math: a huge `du` makes the probe decline (fall back
            // to standard opcodes) instead of wrapping in release builds.
            let v = unit
                .line_range
                .checked_mul(du)?
                .checked_add(dl_off as u64)?
                .checked_add(unit.opcode_base)?;
            if v <= 255 {
                Some(v as u8)
            } else {
                None
            }
        };
        if let Some(op) = special(d_line, op_units) {
            out.push(op);
            continue;
        }
        if d_line != 0 {
            out.push(0x03);
            write_sleb(&mut out, d_line);
            d_line = 0;
        }
        if let Some(op) = special(d_line, op_units) {
            out.push(op);
        } else {
            if op_units != 0 {
                out.push(0x02);
                write_uleb(&mut out, op_units);
            }
            out.push(0x01); // copy
        }
    }

    let end_units = advance(last.address, &mut address)?;
    if end_units != 0 {
        out.push(0x02);
        write_uleb(&mut out, end_units);
    }
    prologue_end(&mut out, body.len(), last)?;
    out.extend_from_slice(&[0x00, 0x01, 0x01]); // end_sequence
    Ok((out, operand_off))
}

//

/// One instruction of the edited kernel, in the line-map contract.
#[derive(Clone, Debug)]
pub struct MapRow {
    /// The instruction's byte offset in the NEW text.
    pub new_addr: u64,
    /// Byte offset the instruction had in the ORIGINAL text, or `None` for a
    /// newly synthesized instruction.
    pub old_addr: Option<u64>,
    /// Source file for a synthesized instruction (required with
    /// `old_addr: null`; resolved against — or added to — the file table).
    pub file: Option<String>,
    /// Source line for a synthesized instruction (required with
    /// `old_addr: null`).
    pub line: Option<i64>,
}

/// The parsed `cuda-edit/line-map@1` document.
#[derive(Clone, Debug)]
pub struct LineMap {
    pub kernel: String,
    /// Length in bytes of the kernel's NEW `.text` — must match the cubin.
    pub text_len: u64,
    pub rows: Vec<MapRow>,
}

/// File tags are basenames in [A-Za-z0-9._-], matching kernelbox's _SRC_ATTR_VALUE_RE.
/// Reject NUL/path separators before writing DWARF C strings.
fn file_tag_bad_byte(s: &str) -> Option<u8> {
    s.bytes()
        .find(|b| !(b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')))
}

impl LineMap {
    /// Require cuda-edit/line-map@1, kernel, text_len and row new_addr.
    /// Rows without old_addr require file and line.
    pub fn parse_json(text: &str) -> io::Result<LineMap> {
        let Jv::Obj(fields) = json::parse(text, "line map JSON")? else {
            return Err(err("line map JSON: top level must be an object"));
        };
        match json::get(&fields, "schema") {
            Some(Jv::Str(s)) if s == "cuda-edit/line-map@1" => {}
            Some(Jv::Str(s)) => {
                return Err(err(format!(
                    "line map schema `{s}` is not `cuda-edit/line-map@1`"
                )))
            }
            _ => return Err(err("line map JSON: missing `schema`")),
        }
        let kernel = match json::get(&fields, "kernel") {
            Some(Jv::Str(s)) if !s.is_empty() => s.clone(),
            _ => return Err(err("line map JSON: missing `kernel`")),
        };
        let text_len = match json::get(&fields, "text_len") {
            Some(Jv::Num(n)) if *n >= 0 => *n as u64,
            _ => return Err(err("line map JSON: missing or negative `text_len`")),
        };
        let Some(Jv::Arr(raw_rows)) = json::get(&fields, "rows") else {
            return Err(err("line map JSON: missing `rows` array"));
        };
        let mut rows = Vec::with_capacity(raw_rows.len());
        for (i, rv) in raw_rows.iter().enumerate() {
            let Jv::Obj(rf) = rv else {
                return Err(err(format!("line map row {i}: must be an object")));
            };
            let new_addr = match json::get(rf, "new_addr") {
                Some(Jv::Num(n)) if *n >= 0 => *n as u64,
                _ => return Err(err(format!("line map row {i}: missing `new_addr`"))),
            };
            let old_addr = match json::get(rf, "old_addr") {
                Some(Jv::Num(n)) if *n >= 0 => Some(*n as u64),
                Some(Jv::Num(_)) => {
                    return Err(err(format!("line map row {i}: negative `old_addr`")))
                }
                Some(Jv::Null) | None => None,
                _ => return Err(err(format!("line map row {i}: bad `old_addr`"))),
            };
            let file = match json::get(rf, "file") {
                Some(Jv::Str(s)) if !s.is_empty() => {
                    if let Some(b) = file_tag_bad_byte(s) {
                        return Err(err(format!(
                            "line map row {i}: `file` byte {b:#04x} is outside \
                             [A-Za-z0-9._-]; a plain basename is required"
                        )));
                    }
                    Some(s.clone())
                }
                Some(Jv::Null) | None => None,
                _ => return Err(err(format!("line map row {i}: bad `file`"))),
            };
            let line = match json::get(rf, "line") {
                Some(Jv::Num(n)) if *n >= 1 => Some(*n),
                Some(Jv::Null) | None => None,
                Some(Jv::Num(_)) => {
                    return Err(err(format!("line map row {i}: `line` must be >= 1")))
                }
                _ => return Err(err(format!("line map row {i}: bad `line`"))),
            };
            if old_addr.is_none() && (file.is_none() || line.is_none()) {
                return Err(err(format!(
                    "line map row {i}: old_addr is null, so both `file` and `line` are required"
                )));
            }
            rows.push(MapRow {
                new_addr,
                old_addr,
                file,
                line,
            });
        }
        Ok(LineMap {
            kernel,
            text_len,
            rows,
        })
    }
}

//

/// What one section's rewrite produced.
#[derive(Clone, Debug)]
pub struct SectionReport {
    pub section: String,
    /// Rows written for the kernel's sequence (after merging equal
    /// neighbors), not counting `end_sequence`.
    pub rows_out: usize,
    /// Map rows whose attribution was copied from the old table.
    pub copied: usize,
    /// Map rows synthesized from `(file, line)` tags.
    pub synthesized: usize,
    /// Output rows that carry an inlined-call context (0x90 markers in the
    /// encoded table). Zero under `InlineMarkers::Drop`.
    pub markers_out: usize,
    /// The `end_sequence` text offset (== the new text length).
    pub end: u64,
    /// What the rewrite could not keep (a prologue_end whose row no instruction copies).
    pub notes: Vec<String>,
}

/// The full rewrite result. `notes` reports dropped or skipped twins;
/// the CLI prints them to stderr.
#[derive(Clone, Debug, Default)]
pub struct RewriteReport {
    pub sections: Vec<SectionReport>,
    pub notes: Vec<String>,
}

/// Keep reproduces inline attribution; Drop retains file/line but removes markers.
/// Drop is the CLI auto fallback for nvdisasm hangs on kept-marker streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InlineMarkers {
    Keep,
    Drop,
}

/// file_ins inserts d_file bytes; [seq_start, seq_end) gains d_seq bytes.
/// new_operand is the replacement set_address position in the new section.
struct Shift {
    file_ins: usize,
    d_file: i64,
    seq_start: usize,
    seq_end: usize,
    d_seq: i64,
    old_operand: Option<(usize, usize)>, // (offset, len) in the OLD data
    new_operand: usize,
}

impl Shift {
    fn map(&self, off: u64, what: &str) -> io::Result<u64> {
        let o = off as usize;
        if o < self.file_ins {
            return Ok(off);
        }
        if o < self.seq_start {
            return Ok((o as i64 + self.d_file) as u64);
        }
        if o < self.seq_end {
            if let Some((ooff, olen)) = self.old_operand {
                if o >= ooff && o < ooff + olen {
                    return Ok((self.new_operand + (o - ooff)) as u64);
                }
            }
            return Err(err(format!(
                "{what}: relocation at {off:#x} points into the rewritten sequence"
            )));
        }
        Ok((o as i64 + self.d_file + self.d_seq) as u64)
    }
}

pub(crate) fn encode_file_entry(f: &FileEntry) -> Vec<u8> {
    let mut out = Vec::with_capacity(f.name.len() + 4);
    out.extend_from_slice(f.name.as_bytes());
    out.push(0);
    write_uleb(&mut out, f.dir);
    write_uleb(&mut out, f.mtime);
    write_uleb(&mut out, f.size);
    out
}

/// Compose the new row list for one section from the map and the section's
/// own old rows. Returns (rows, copied, synthesized, files_to_add) and appends to `notes`
/// what it could not keep.
///
/// Under Keep, each copied marker's inlined-at index is renumbered to the output row that
/// carries its old inlined-at row (the latest emission before it). A missing one is emitted as a
/// companion at the current address just before its first use, the shape ptxas itself emits.
fn compose_rows(
    unit: &Unit,
    seq: &Sequence,
    map: &LineMap,
    section: &str,
    markers: InlineMarkers,
    notes: &mut Vec<String>,
) -> io::Result<(Vec<LineRow>, usize, usize, Vec<FileEntry>)> {
    // The old rows with their sequence index (what marker operands count), sorted by address.
    let mut old: Vec<(usize, &LineRow)> = seq
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.end_sequence)
        .collect();
    old.sort_by_key(|(_, r)| r.address);
    let old_end = seq
        .rows
        .iter()
        .find(|r| r.end_sequence)
        .ok_or_else(|| err(format!("{section}: sequence has no end_sequence")))?;

    let mut sorted: Vec<&MapRow> = map.rows.iter().collect();
    sorted.sort_by_key(|r| r.new_addr);
    for w in sorted.windows(2) {
        if w[0].new_addr == w[1].new_addr {
            return Err(err(format!(
                "line map: duplicate new_addr {:#x}",
                w[0].new_addr
            )));
        }
    }

    let mut files = unit.files.clone();
    let mut added: Vec<FileEntry> = Vec::new();
    let mut resolve_file = |name: &str| -> u64 {
        if let Some(i) = files.iter().position(|f| f.name == name) {
            return i as u64 + 1; // DWARF 2 and 3 file indices are 1-based
        }
        let e = FileEntry {
            name: name.to_string(),
            dir: 0,
            mtime: 0,
            size: 0,
        };
        files.push(e.clone());
        added.push(e);
        files.len() as u64
    };

    let row_cap = seq
        .rows
        .len()
        .saturating_add(sorted.len().saturating_mul(64))
        .max(1 << 16);
    let mut st = Composer {
        seq,
        section,
        row_cap,
        out: Vec::new(),
        out_src_ctx: Vec::new(),
        latest: std::collections::HashMap::new(),
        prologue_done: std::collections::HashSet::new(),
    };
    let mut copied = 0usize;
    let mut synthesized = 0usize;
    for m in &sorted {
        match m.old_addr {
            Some(o) => {
                let abs = seq
                    .base
                    .checked_add(o)
                    .ok_or_else(|| err("line map: old_addr overflows u64"))?;
                if abs >= old_end.address {
                    return Err(err(format!(
                        "line map: old_addr {o:#x} is at or past the old end_sequence ({:#x})",
                        old_end.address.saturating_sub(seq.base)
                    )));
                }
                let idx = old.partition_point(|(_, r)| r.address <= abs);
                if idx == 0 {
                    return Err(err(format!(
                        "line map: old_addr {o:#x} is before the first line-table row"
                    )));
                }
                let src = old[idx - 1].1;
                copied += 1;
                // Entering an inline region replays its ordered old group (the call-site row and
                // the marked rows at that address, as ptxas wrote them); other rows use
                // step-function attribution. Drop removes contexts and group replay.
                // Since renumbering, the replay is redundant in meaning: Composer::renumber would emit a
                // missing call-site row as a companion anyway, and the chains come out the same. It
                // stays because it keeps ptxas's row shape, which the byte-identity tests pin.
                let entering = markers == InlineMarkers::Keep
                    && src.inline_ctx.is_some()
                    && st.out_src_ctx.last().is_none_or(|p| *p != src.inline_ctx);
                let slice = if entering {
                    let mut j = idx - 1;
                    while j > 0 && old[j - 1].1.address == src.address {
                        j -= 1;
                    }
                    &old[j..idx]
                } else {
                    &old[idx - 1..idx]
                };
                let new_abs = seq
                    .base
                    .checked_add(m.new_addr)
                    .ok_or_else(|| err("line map: new_addr overflows u64"))?;
                let verbatim = slice.len() > 1;
                for &(k, src) in slice {
                    let row = LineRow {
                        address: new_abs,
                        inline_ctx: match markers {
                            InlineMarkers::Keep => src.inline_ctx.clone(),
                            InlineMarkers::Drop => None,
                        },
                        end_sequence: false,
                        ..src.clone()
                    };
                    st.push(Some(k), row, verbatim)?;
                }
            }
            None => {
                let file_name = m.file.as_deref().ok_or_else(|| {
                    err("line map: synthesized entry without old_addr requires file")
                })?;
                let line = m.line.ok_or_else(|| {
                    err("line map: synthesized entry without old_addr requires line")
                })?;
                let new_abs = seq
                    .base
                    .checked_add(m.new_addr)
                    .ok_or_else(|| err("line map: new_addr overflows u64"))?;
                let file = resolve_file(file_name);
                synthesized += 1;
                let row = LineRow {
                    address: new_abs,
                    file,
                    line,
                    column: 0,
                    is_stmt: unit.default_is_stmt,
                    // A synthesized instruction attributes to its (file,
                    // line) tag at top level, never inside an inlined call.
                    inline_ctx: None,
                    prologue_end: false,
                    end_sequence: false,
                };
                st.push(None, row, false)?;
            }
        }
    }
    // An old row's prologue_end survives on its first copy; a row no instruction copies loses it.
    let lost: Vec<u64> = seq
        .rows
        .iter()
        .enumerate()
        .filter(|(k, r)| r.prologue_end && !r.end_sequence && !st.prologue_done.contains(k))
        .map(|(_, r)| r.address.saturating_sub(seq.base))
        .collect();
    if !lost.is_empty() {
        notes.push(format!(
            "{section}: prologue_end dropped with its row (no instruction of old row at {}); \
             cuda-gdb's breakpoint after the prologue falls back to its line heuristics",
            lost.iter()
                .map(|a| format!("{a:#x}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let mut out = st.out;
    let end_abs = seq
        .base
        .checked_add(map.text_len)
        .ok_or_else(|| err("line map: text_len overflows u64"))?;
    out.push(LineRow {
        address: end_abs,
        file: 1,
        line: 1,
        column: 0,
        is_stmt: unit.default_is_stmt,
        inline_ctx: None,
        // nvcc 13.5 flags the end of a kernel whose body has no row of its own.
        prologue_end: old_end.prologue_end,
        end_sequence: true,
    });
    Ok((out, copied, synthesized, added))
}

/// compose_rows' output under construction, with what renumbering markers needs.
struct Composer<'s> {
    seq: &'s Sequence,
    section: &'s str,
    row_cap: usize,
    out: Vec<LineRow>,
    /// Per output row, the marker operand its old source row carried (before renumbering).
    out_src_ctx: Vec<Option<Vec<u8>>>,
    /// Old sequence row index -> the latest output row that carries it (or merged into).
    latest: std::collections::HashMap<usize, usize>,
    /// Old rows whose prologue_end flag an output row already carries. The flag names where the
    /// body starts, so only the first output row (lowest new address) copied from it keeps it.
    prologue_done: std::collections::HashSet<usize>,
}

impl Composer<'_> {
    fn ensure_room(&self, extra: usize) -> io::Result<()> {
        if self.out.len().saturating_add(extra) > self.row_cap {
            return Err(inline_refusal(format!(
                "{}: line-table sequence exceeds {} composed rows (inline group replay)",
                self.section, self.row_cap
            )));
        }
        Ok(())
    }

    /// Append one row (or merge it into an identical predecessor). `k` is its old sequence row
    /// index, None for a synthesized row; its marker still holds the OLD inlined-at index.
    fn push(&mut self, k: Option<usize>, mut row: LineRow, verbatim: bool) -> io::Result<()> {
        let src_ctx = row.inline_ctx.clone();
        if let (Some(k), Some(bytes)) = (k, &src_ctx) {
            row.inline_ctx = Some(self.renumber(k, bytes, row.address)?);
        }
        row.prologue_end = self.claim_prologue_end(k, row.prologue_end);
        // The line table is a step function, so a row that repeats the
        // previous attribution carries nothing. Merge it away, unless it
        // carries prologue_end, which names this row's own address.
        if let Some(p) = self.out.last() {
            if !verbatim
                && !row.prologue_end
                && p.file == row.file
                && p.line == row.line
                && p.column == row.column
                && p.is_stmt == row.is_stmt
                && p.inline_ctx == row.inline_ctx
            {
                if let Some(k) = k {
                    self.latest.insert(k, self.out.len() - 1);
                }
                return Ok(());
            }
        }
        self.ensure_room(1)?;
        if let Some(k) = k {
            self.latest.insert(k, self.out.len());
        }
        self.out.push(row);
        self.out_src_ctx.push(src_ctx);
        Ok(())
    }

    /// The new marker bytes for old row `k` whose old marker is `bytes`: its inlined-at index
    /// points at the latest output row carrying the old inlined-at row. A missing chain is emitted
    /// as companion rows at `address`, outermost first, ahead of the row that needs it.
    fn renumber(&mut self, k: usize, bytes: &[u8], address: u64) -> io::Result<Vec<u8>> {
        let (at, name) = inline_ctx_operands(bytes)?;
        let target = self.backward_target(k, at)?;
        // Walk outwards until a row already in the output (or a top-level row) ends the chain.
        let mut missing: Vec<usize> = Vec::new();
        let mut t = target;
        while !self.latest.contains_key(&t) {
            self.ensure_room(missing.len().saturating_add(1))?;
            missing.push(t);
            let Some(b) = &self.seq.rows[t].inline_ctx else {
                break;
            };
            let (a2, _) = inline_ctx_operands(b)?;
            t = self.backward_target(t, a2)?;
        }
        for &t in missing.iter().rev() {
            let src = &self.seq.rows[t];
            let mut companion = LineRow {
                address,
                prologue_end: self.claim_prologue_end(Some(t), src.prologue_end),
                end_sequence: false,
                ..src.clone()
            };
            if let Some(b) = &src.inline_ctx {
                let (a2, n2) = inline_ctx_operands(b)?;
                let t2 = self.backward_target(t, a2)?;
                companion.inline_ctx = Some(inline_ctx_bytes(self.latest[&t2] as u64 + 1, n2));
            }
            self.latest.insert(t, self.out.len());
            self.out.push(companion);
            self.out_src_ctx.push(src.inline_ctx.clone());
        }
        Ok(inline_ctx_bytes(self.latest[&target] as u64 + 1, name))
    }

    /// Whether an output row copied from old row `k` keeps the old row's prologue_end `flag`:
    /// only the first one does.
    fn claim_prologue_end(&mut self, k: Option<usize>, flag: bool) -> bool {
        match k {
            Some(k) if flag => self.prologue_done.insert(k),
            _ => false,
        }
    }

    /// The old 0-based row index that old row `k`'s inlined-at index `at` names; ptxas always
    /// points strictly backwards, and anything else cannot be renumbered.
    fn backward_target(&self, k: usize, at: u64) -> io::Result<usize> {
        if at == 0 || at > k as u64 {
            return Err(inline_refusal(format!(
                "{}: old row {} names inlined-at row {at}, which does not precede it",
                self.section,
                k + 1
            )));
        }
        Ok(at as usize - 1)
    }
}

/// Rela-shaped entries of any section (the merc twins use a vendor
/// `sh_type`, so `Elf::relas` does not read them).
fn raw_relas(data: &[u8]) -> io::Result<Vec<Rela>> {
    if !data.len().is_multiple_of(Rela::SIZE) {
        return Err(err("relocation section size is not a multiple of 24"));
    }
    (0..data.len() / Rela::SIZE)
        .map(|i| Rela::parse(data, i * Rela::SIZE).map_err(|e| err(format!("rela: {e}"))))
        .collect()
}

pub(crate) fn write_relas(relas: &[Rela]) -> Vec<u8> {
    let mut bytes = vec![0u8; relas.len() * Rela::SIZE];
    for (i, r) in relas.iter().enumerate() {
        r.write(&mut bytes[i * Rela::SIZE..(i + 1) * Rela::SIZE]);
    }
    bytes
}

/// Shift a complete relocation stream; callers retain their refusal/drop policy.
fn shift_relas(data: &[u8], shift: &Shift, section: &str) -> io::Result<(Vec<Rela>, bool)> {
    let mut relas = raw_relas(data)?;
    let mut dirty = false;
    for r in &mut relas {
        let offset = shift.map(r.r_offset, section)?;
        dirty |= offset != r.r_offset;
        r.r_offset = offset;
    }
    Ok((relas, dirty))
}

/// Splice the target sequence/file table and relocate offsets; return twin shift/report.
fn rewrite_section(
    cb: &mut Cubin,
    sec_idx: usize,
    rela_secs: &[usize],
    unit: &Unit,
    seq: &Sequence,
    map: &LineMap,
    markers: InlineMarkers,
) -> io::Result<(Shift, SectionReport)> {
    let section = cb.elf.section_name(sec_idx);
    if !seq.clean {
        return Err(err(format!(
            "{section}: the kernel's sequence uses opcodes this rewriter cannot re-encode ({})",
            seq.unclean_why.join("; ")
        )));
    }
    let mut notes = Vec::new();
    let (rows, copied, synthesized, added) =
        compose_rows(unit, seq, map, &section, markers, &mut notes)?;
    let (seq_bytes, operand_in_seq) =
        encode_sequence(unit, &seq.set_addr_bytes, &seq.preamble, seq.base, &rows)?;

    let mut fbytes = Vec::new();
    for f in &added {
        fbytes.extend_from_slice(&encode_file_entry(f));
    }

    let data = &cb.elf.sections[sec_idx].data;
    let ins = unit.file_term_off;
    let mut new_data = Vec::with_capacity(data.len() + fbytes.len() + seq_bytes.len());
    new_data.extend_from_slice(&data[..ins]);
    new_data.extend_from_slice(&fbytes);
    new_data.extend_from_slice(&data[ins..seq.start]);
    let new_seq_start = new_data.len();
    new_data.extend_from_slice(&seq_bytes);
    new_data.extend_from_slice(&data[seq.end..]);

    let d_file = fbytes.len() as i64;
    let d_seq = seq_bytes.len() as i64 - (seq.end - seq.start) as i64;

    // Patch unit_length and header_length.
    let read_u32_at = |off: usize| -> io::Result<u32> {
        let bytes = new_data
            .get(off..off + 4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
            .ok_or_else(|| err(format!("{section}: line header truncated at {off}")))?;
        Ok(u32::from_le_bytes(bytes))
    };
    let old_ul = read_u32_at(unit.start)?;
    let old_hl = read_u32_at(unit.start + 6)?;
    let new_ul: u32 = (old_ul as i64 + d_file + d_seq)
        .try_into()
        .map_err(|_| err(format!("{section}: unit length overflows u32")))?;
    new_data[unit.start..unit.start + 4].copy_from_slice(&u32::to_le_bytes(new_ul));
    let new_hl: u32 = (old_hl as i64 + d_file)
        .try_into()
        .map_err(|_| err(format!("{section}: header length overflows u32")))?;
    new_data[unit.start + 6..unit.start + 10].copy_from_slice(&u32::to_le_bytes(new_hl));

    let shift = Shift {
        file_ins: ins,
        d_file,
        seq_start: seq.start,
        seq_end: seq.end,
        d_seq,
        old_operand: seq.set_addr_off.map(|o| (o, seq.set_addr_bytes.len())),
        new_operand: new_seq_start + operand_in_seq,
    };

    cb.set_section_data(sec_idx, new_data);

    // Shift every relocation of this section.
    for &ri in rela_secs {
        let (relas, dirty) = shift_relas(&cb.elf.sections[ri].data, &shift, &section)?;
        if dirty {
            let bytes = write_relas(&relas);
            cb.set_section_data(ri, bytes);
        }
    }

    let report = SectionReport {
        section,
        rows_out: rows.len() - 1,
        copied,
        synthesized,
        markers_out: rows.iter().filter(|r| r.inline_ctx.is_some()).count(),
        end: map.text_len,
        notes,
    };
    Ok((shift, report))
}

/// Exactly one sequence must have a set_address relocation against this kernel's text symbol.
pub(crate) fn find_target<'u>(
    cb: &Cubin,
    units: &'u [Unit],
    rela_secs: &[usize],
    text_section: usize,
    section: &str,
) -> io::Result<(&'u Unit, &'u Sequence)> {
    let mut spans: Vec<(usize, usize, &Unit, &Sequence)> = Vec::new();
    for u in units {
        for s in &u.sequences {
            if let Some(off) = s.set_addr_off {
                spans.push((off, off + s.set_addr_bytes.len(), u, s));
            }
        }
    }
    if !spans.is_sorted_by_key(|e| e.0) {
        spans.sort_by_key(|e| e.0);
    }

    let symbols = cb.elf.symbols();
    let mut hit: Option<(&Unit, &Sequence)> = None;
    for &ri in rela_secs {
        for r in cb.elf.relas(ri) {
            let Some(sym) = symbols.get(r.r_sym as usize) else {
                continue;
            };
            if sym.st_shndx as usize != text_section {
                continue;
            }
            let Ok(r_off) = usize::try_from(r.r_offset) else {
                continue;
            };
            let idx = spans.partition_point(|e| e.0 <= r_off);
            if let Some(&(_, end, u, s)) = idx.checked_sub(1).and_then(|i| spans.get(i)) {
                if r_off < end {
                    if let Some((_, prev)) = hit {
                        if !std::ptr::eq(prev, s) {
                            return Err(err(format!(
                                "{section}: more than one sequence for the kernel"
                            )));
                        }
                    }
                    hit = Some((u, s));
                }
            }
        }
    }
    hit.ok_or_else(|| err(format!("{section}: no line-table sequence for the kernel")))
}

/// Sections holding relocations for `sec_idx`: standard `SHT_RELA` with
/// `sh_info == sec_idx`, plus vendor-typed `.nv.merc.rel*` twins.
pub(crate) fn rela_sections_for(cb: &Cubin, sec_idx: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for ri in 0..cb.elf.sections.len() {
        let h = &cb.elf.sections[ri].header;
        if h.sh_info as usize != sec_idx {
            continue;
        }
        let name = cb.elf.section_name(ri);
        if h.sh_type == elf::SHT_RELA || name.starts_with(".nv.merc.rel") {
            out.push(ri);
        }
    }
    out
}

/// Empty a merc twin (and its relocation sections) so no stale table ships.
fn drop_twin(cb: &mut Cubin, twin_idx: usize, notes: &mut Vec<String>, why: &str) {
    let name = cb.elf.section_name(twin_idx);
    for ri in rela_sections_for(cb, twin_idx) {
        cb.set_section_data(ri, Vec::new());
    }
    cb.set_section_data(twin_idx, Vec::new());
    notes.push(format!("dropped {name}: {why}"));
}

fn prim_file_table(unit: &Unit) -> (std::collections::HashMap<&str, u32>, Vec<u32>) {
    let mut name_ids = std::collections::HashMap::with_capacity(unit.files.len());
    let ids = unit
        .files
        .iter()
        .map(|f| {
            let next = name_ids.len() as u32;
            *name_ids.entry(f.name.as_str()).or_insert(next)
        })
        .collect();
    (name_ids, ids)
}

fn twin_file_ids(unit: &Unit, prim_name_ids: &std::collections::HashMap<&str, u32>) -> Vec<u32> {
    unit.files
        .iter()
        .map(|f| prim_name_ids.get(f.name.as_str()).copied().unwrap_or(u32::MAX))
        .collect()
}

fn rows_match_ids(
    twin_ids: &[u32],
    twin_seq: &Sequence,
    prim_ids: &[u32],
    prim_seq: &Sequence,
) -> bool {
    if twin_seq.rows.len() != prim_seq.rows.len() {
        return false;
    }
    let file_id = |ids: &[u32], idx: u64| -> Option<u32> {
        idx.checked_sub(1)
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| ids.get(i).copied())
    };
    twin_seq.rows.iter().zip(&prim_seq.rows).all(|(a, b)| {
        a.address.wrapping_sub(twin_seq.base) == b.address.wrapping_sub(prim_seq.base)
            && a.line == b.line
            && a.column == b.column
            && a.is_stmt == b.is_stmt
            && a.inline_ctx == b.inline_ctx
            && a.prologue_end == b.prologue_end
            && a.end_sequence == b.end_sequence
            && (a.end_sequence || file_id(twin_ids, a.file) == file_id(prim_ids, b.file))
    })
}

/// True when the twin's sequence carries the same rows as the primary's
/// target sequence (file compared by NAME, so different tables still match).
#[cfg(test)]
fn rows_match(
    twin_unit: &Unit,
    twin_seq: &Sequence,
    prim_unit: &Unit,
    prim_seq: &Sequence,
) -> bool {
    if twin_seq.rows.len() != prim_seq.rows.len() {
        return false;
    }
    let (prim_names, prim_ids) = prim_file_table(prim_unit);
    let twin_ids = twin_file_ids(twin_unit, &prim_names);
    rows_match_ids(&twin_ids, twin_seq, &prim_ids, prim_seq)
}

/// Rewrite line tables and compatible Mercury twins; incompatible twins are emptied with a note.
/// The map must match already-edited text. -G/debug_info cubins refuse to avoid stale debug data.
/// Failure leaves the original cubin unchanged.
pub fn apply_line_map(cb: &mut Cubin, map: &LineMap) -> io::Result<RewriteReport> {
    apply_line_map_with(cb, map, InlineMarkers::Keep)
}

/// `apply_line_map` with an explicit inlined-call marker policy.
pub fn apply_line_map_with(
    cb: &mut Cubin,
    map: &LineMap,
    markers: InlineMarkers,
) -> io::Result<RewriteReport> {
    cb.require_editable()?;
    cb.transaction(|work| apply_line_map_inner(work, map, markers))
}

fn apply_line_map_inner(
    cb: &mut Cubin,
    map: &LineMap,
    markers: InlineMarkers,
) -> io::Result<RewriteReport> {
    let k = cb
        .kernel(&map.kernel)
        .ok_or_else(|| err(format!("no such kernel: {}", map.kernel)))?;
    let text_len = cb.elf.sections[k.text_section].data.len() as u64;
    if map.text_len != text_len {
        return Err(err(format!(
            "line map text_len {:#x} disagrees with .text.{} ({text_len:#x})",
            map.text_len, map.kernel
        )));
    }
    for r in &map.rows {
        if r.new_addr % INSTR_BYTES as u64 != 0 || r.new_addr >= text_len.max(1) {
            return Err(err(format!(
                "line map: new_addr {:#x} is not a valid instruction offset",
                r.new_addr
            )));
        }
        if let Some(o) = r.old_addr {
            if o % INSTR_BYTES as u64 != 0 {
                return Err(err(format!(
                    "line map: old_addr {o:#x} is not 16-byte aligned"
                )));
            }
        }
        // parse_json enforces this too; re-check for maps built in code.
        if let Some(f) = &r.file {
            if f.is_empty() {
                return Err(err("line map: empty `file` tag"));
            }
            if let Some(b) = file_tag_bad_byte(f) {
                return Err(err(format!(
                    "line map: `file` tag {f:?} byte {b:#04x} is outside [A-Za-z0-9._-]"
                )));
            }
        }
    }

    // Full -G debug info references code addresses and `.debug_line` unit
    // offsets this rewrite does not maintain; it would go stale. Refuse.
    if cb.elf.find_section(".debug_info").is_some() {
        return Err(err(
            "cubin has .debug_info (a -G build); line-map supports -lineinfo cubins only",
        ));
    }

    let mut report = RewriteReport::default();
    if map.rows.is_empty() {
        report.notes.push(format!(
            "line map has no rows; kernel {} keeps no line attribution",
            map.kernel
        ));
    }
    // (primary section, its merc twin, primary is required)
    let plan = [
        (".debug_line", ".nv.merc.debug_line", true),
        (".nv_debug_line_sass", ".nv.merc.nv_debug_line_sass", false),
    ];
    for (prim_name, twin_name, required) in plan {
        let Some(sec_idx) = cb.elf.find_section(prim_name) else {
            if required {
                return Err(err(format!(
                    "no {prim_name} in the cubin; compile with -lineinfo"
                )));
            }
            // No primary means nothing to mirror: an orphan twin would
            // keep its pre-edit rows. Drop it, like a mismatched twin.
            if let Some(twin_idx) = cb.elf.find_section(twin_name) {
                let stale = !cb.elf.sections[twin_idx].data.is_empty()
                    || rela_sections_for(cb, twin_idx)
                        .iter()
                        .any(|&ri| !cb.elf.sections[ri].data.is_empty());
                if stale {
                    drop_twin(
                        cb,
                        twin_idx,
                        &mut report.notes,
                        &format!("no {prim_name} primary to mirror; it would go stale"),
                    );
                }
            }
            report
                .notes
                .push(format!("no {prim_name} section; skipped"));
            continue;
        };
        let orig_data = cb.elf.sections[sec_idx].data.clone();
        let units = parse_section(&orig_data).map_err(|e| err(format!("{prim_name}: {e}")))?;
        let rela_secs: Vec<usize> = rela_sections_for(cb, sec_idx)
            .into_iter()
            .filter(|&ri| cb.elf.sections[ri].header.sh_type == elf::SHT_RELA)
            .collect();
        let (unit, seq) = find_target(cb, &units, &rela_secs, k.text_section, prim_name)?;
        let prim_unit = unit.clone();
        let prim_seq = seq.clone();
        let (shift, sec_report) =
            rewrite_section(cb, sec_idx, &rela_secs, &prim_unit, &prim_seq, map, markers)?;
        let new_data = cb.elf.sections[sec_idx].data.clone();
        report.notes.extend(sec_report.notes.iter().cloned());
        report.sections.push(sec_report);

        // The merc twin, when present.
        let Some(twin_idx) = cb.elf.find_section(twin_name) else {
            continue;
        };
        let twin_data = cb.elf.sections[twin_idx].data.clone();
        if twin_data == orig_data {
            // Byte-identical twin: mirror the rewrite and shift its relas.
            cb.set_section_data(twin_idx, new_data.clone());
            let mut ok = true;
            for ri in rela_sections_for(cb, twin_idx) {
                match shift_relas(&cb.elf.sections[ri].data, &shift, twin_name) {
                    Ok((relas, _)) => cb.set_section_data(ri, write_relas(&relas)),
                    Err(_) => ok = false,
                }
                if !ok {
                    break;
                }
            }
            if ok {
                report
                    .notes
                    .push(format!("rewrote {twin_name} identically (byte twin)"));
            } else {
                drop_twin(
                    cb,
                    twin_idx,
                    &mut report.notes,
                    "twin relocations unreadable",
                );
            }
            continue;
        }
        // Not byte-identical: rewrite only when one clean sequence carries
        // the same rows as the primary's target; otherwise drop it.
        let twin_result = (|| -> io::Result<()> {
            let twin_units = parse_section(&twin_data)?;
            let (prim_names, prim_ids) = prim_file_table(&prim_unit);
            let mut matches: Vec<(&Unit, &Sequence)> = Vec::new();
            for u in &twin_units {
                let mut twin_ids: Option<Vec<u32>> = None;
                for s in &u.sequences {
                    if !s.clean || s.rows.len() != prim_seq.rows.len() {
                        continue;
                    }
                    let ids = twin_ids.get_or_insert_with(|| twin_file_ids(u, &prim_names));
                    if rows_match_ids(ids, s, &prim_ids, &prim_seq) {
                        matches.push((u, s));
                    }
                }
            }
            if matches.len() != 1 {
                return Err(err("no unique matching sequence"));
            }
            let twin_relas = rela_sections_for(cb, twin_idx);
            let u = matches[0].0.clone();
            let s = matches[0].1.clone();
            let (_, twin_report) =
                rewrite_section(cb, twin_idx, &twin_relas, &u, &s, map, markers)?;
            let _ = twin_report;
            Ok(())
        })();
        match twin_result {
            Ok(()) => report
                .notes
                .push(format!("rewrote {twin_name} (matching sequence)")),
            Err(e) => drop_twin(
                cb,
                twin_idx,
                &mut report.notes,
                &format!("does not mirror {prim_name} ({e}); it would go stale"),
            ),
        }
    }

    cb.relayout();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_match_and_compose_rows_guard_large_adversarial_inputs() {
        // the reported case (4): a 512 KiB file name on each of a million rows. Main's rows_match cloned the
        // name twice per row and compared the copies, about 1.5 TB of copying, minutes; comparing
        // file ids takes milliseconds.
        let huge_name = "a".repeat(512 * 1024);
        let mk_row = |addr: u64, ctx: Option<Vec<u8>>| LineRow {
            address: addr,
            file: 1,
            line: 1,
            column: 0,
            is_stmt: true,
            inline_ctx: ctx,
            prologue_end: false,
            end_sequence: false,
        };
        let n = 1_000_000usize;
        let u1 = Unit {
            start: 0,
            end: 0,
            program_start: 0,
            version: 2,
            min_inst: 1,
            default_is_stmt: true,
            line_base: -5,
            line_range: 14,
            opcode_base: 13,
            std_lens: Vec::new(),
            include_dirs: Vec::new(),
            files: vec![FileEntry {
                name: huge_name.clone(),
                dir: 0,
                mtime: 0,
                size: 0,
            }],
            file_term_off: 0,
            sequences: Vec::new(),
        };
        let mut u2 = u1.clone();
        u2.files[0].name = huge_name;
        let rows: Vec<LineRow> = (0..n).map(|i| mk_row(i as u64 * 16, None)).collect();
        let seq = Sequence {
            start: 0,
            end: 0,
            base: 0,
            set_addr_off: None,
            set_addr_bytes: Vec::new(),
            preamble: Vec::new(),
            rows,
            clean: true,
            unclean_why: Vec::new(),
        };
        let started = std::time::Instant::now();
        assert!(rows_match(&u1, &seq, &u2, &seq));
        let took = started.elapsed();
        assert!(took < std::time::Duration::from_secs(20), "{took:?}");

        // the reported case (6): inline group replay bomb (a group of 10,001 rows at one address, entered
        // again by each of the 100 even map rows, about a million rows without the cap) refuses
        // cleanly under the composed-row cap instead of running out of memory.
        let g = 10_000usize;
        let mut seq_rows = Vec::with_capacity(g + 3);
        seq_rows.push(mk_row(0, None));
        for _ in 0..g {
            seq_rows.push(mk_row(0, Some(inline_ctx_bytes(1, 0))));
        }
        seq_rows.push(mk_row(16, None));
        seq_rows.push(LineRow {
            address: 32,
            file: 1,
            line: 1,
            column: 0,
            is_stmt: true,
            inline_ctx: None,
            prologue_end: false,
            end_sequence: true,
        });
        let bomb_seq = Sequence {
            start: 0,
            end: 0,
            base: 0,
            set_addr_off: None,
            set_addr_bytes: Vec::new(),
            preamble: Vec::new(),
            rows: seq_rows,
            clean: true,
            unclean_why: Vec::new(),
        };
        let mut map_rows = Vec::with_capacity(200);
        for i in 0..200u64 {
            map_rows.push(MapRow {
                new_addr: i * 16,
                old_addr: Some(if i % 2 == 0 { 0 } else { 16 }),
                file: None,
                line: None,
            });
        }
        let map = LineMap {
            kernel: "k".into(),
            text_len: 200 * 16,
            rows: map_rows,
        };
        let mut notes = Vec::new();
        let err = compose_rows(&u1, &bomb_seq, &map, ".debug_line", InlineMarkers::Keep, &mut notes)
            .unwrap_err();
        assert!(is_inline_ctx_refusal(&err), "{err}");
        assert!(err.to_string().contains(".debug_line"), "{err}");
    }
}
