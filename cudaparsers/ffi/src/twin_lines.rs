// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! A port of `studio/kernelscope/src/lineinfo_split/twin_listing.py:_decode_line_units_py`, the strict
//! `.debug_line` decoder of the twin listing: every unit of a DWARF 2 or 3 line section, each sequence
//! bound to the relocation its one DW_LNE_set_address names. Wherever the original raises (its Refuse,
//! a ValueError or an IndexError) this port is Refused, and the bridge runs the original, so the caller
//! gets the original's exception and words. A value past an i64 is Outside.
//!
//! The result (little-endian): u32 unit count, then per unit a u32 directory count and each directory
//! as (u64 start, u64 end), a byte range of the section that the caller decodes as the original does;
//! a u32 file count and each file as (u64 start, u64 end, i64 directory index); a u32 sequence count
//! and each sequence as (u32 relocation record index, u32 row count, rows). A row is 51 bytes: i64
//! address, i64 file, i64 line, i64 column, u8 is_stmt, u8 has_ctx, i64 ctx a, i64 ctx b,
//! u8 end_sequence.

use std::collections::HashMap;

use crate::{push, put, put_count, reserve, Fail};

const R_CUDA_64: u32 = 2;
const STT_FUNC: u8 = 2;
const ROW: usize = 51;

/// One relocation of the section, as the caller packs it (24 bytes, little-endian): offset u64,
/// addend i64, type u32, then flags u8 (bit 0 an addend is present, bit 1 the symbol has a name,
/// bit 2 the symbol index is past the table), the symbol's type u8 and two pad bytes.
struct Reloc {
    rtype: u32,
    addend: Option<i64>,
    sym_type: u8,
    sym_named: bool,
    sym_missing: bool,
}

/// twin_listing._uleb: at most ten bytes, bounded by the section (not the unit).
fn uleb(d: &[u8], mut p: usize) -> Result<(u128, usize), Fail> {
    let (mut r, mut s) = (0u128, 0u32);
    loop {
        let c = *d.get(p).ok_or(Fail::Refused)?;
        p += 1;
        r |= ((c & 0x7f) as u128) << s;
        s += 7;
        if c & 0x80 == 0 {
            return Ok((r, p));
        }
        if s > 63 {
            return Err(Fail::Refused);
        }
    }
}

/// twin_listing._sleb.
fn sleb(d: &[u8], mut p: usize) -> Result<(i128, usize), Fail> {
    let (mut r, mut s) = (0u128, 0u32);
    loop {
        let c = *d.get(p).ok_or(Fail::Refused)?;
        p += 1;
        r |= ((c & 0x7f) as u128) << s;
        s += 7;
        if c & 0x80 == 0 {
            let v = r as i128;
            return Ok((if c & 0x40 != 0 { v - (1i128 << s) } else { v }, p));
        }
        if s > 63 {
            return Err(Fail::Refused);
        }
    }
}

/// bytes.index(b"\0", p) over the whole section (the original raises ValueError when there is none).
fn nul_at(d: &[u8], p: usize) -> Result<usize, Fail> {
    d[p..].iter().position(|&b| b == 0).map(|i| p + i).ok_or(Fail::Refused)
}

fn opcode_lengths(version: u16) -> Option<&'static [u8]> {
    match version {
        2 => Some(&[0, 1, 1, 1, 1, 0, 0, 0, 1]),
        3 => Some(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]),
        _ => None,
    }
}

fn parse_relocs(raw: &[u8]) -> Result<HashMap<u64, (usize, Reloc)>, Fail> {
    if raw.len() % 24 != 0 {
        return Err(Fail::BadArgs);
    }
    let mut out = HashMap::new();
    out.try_reserve(raw.len() / 24).map_err(|_| Fail::OutOfMemory)?;
    for (i, r) in raw.chunks_exact(24).enumerate() {
        let offset = u64::from_le_bytes(r[0..8].try_into().unwrap());
        let addend = i64::from_le_bytes(r[8..16].try_into().unwrap());
        let flags = r[20];
        let rel = Reloc {
            rtype: u32::from_le_bytes(r[16..20].try_into().unwrap()),
            addend: (flags & 1 != 0).then_some(addend),
            sym_type: r[21],
            sym_named: flags & 2 != 0,
            sym_missing: flags & 4 != 0,
        };
        if out.insert(offset, (i, rel)).is_some() {
            return Err(Fail::BadArgs); // the caller refuses two relocations at one offset first
        }
    }
    Ok(out)
}

/// A value of the result as an i64, or Outside.
fn small<T: TryInto<i64>>(v: T) -> Result<i64, Fail> {
    v.try_into().map_err(|_| Fail::Outside)
}

/// The registers of one sequence.
struct State {
    address: i128,
    file: u128,
    line: i128,
    column: u128,
    is_stmt: bool,
    ctx: Option<(u128, u128)>,
}

impl State {
    fn fresh(def_stmt: u8) -> State {
        State { address: 0, file: 1, line: 1, column: 0, is_stmt: def_stmt != 0, ctx: None }
    }

    /// Append this state as a row of the result.
    fn row(&self, out: &mut Vec<u8>, end_sequence: bool) -> Result<(), Fail> {
        let (a, b) = self.ctx.unwrap_or((0, 0));
        let mut row = [0u8; ROW];
        row[0..8].copy_from_slice(&small(self.address)?.to_le_bytes());
        row[8..16].copy_from_slice(&small(self.file)?.to_le_bytes());
        row[16..24].copy_from_slice(&small(self.line)?.to_le_bytes());
        row[24..32].copy_from_slice(&small(self.column)?.to_le_bytes());
        row[32] = self.is_stmt as u8;
        row[33] = self.ctx.is_some() as u8;
        row[34..42].copy_from_slice(&small(a)?.to_le_bytes());
        row[42..50].copy_from_slice(&small(b)?.to_le_bytes());
        row[50] = end_sequence as u8;
        put(out, &row)
    }
}

pub fn line_units(d: &[u8], relocs_raw: &[u8]) -> Result<Vec<u8>, Fail> {
    let relocs = parse_relocs(relocs_raw)?;
    let mut used = 0usize;
    let mut units: Vec<u8> = Vec::new();
    put(&mut units, &[0; 4])?; // the unit count, written at the end
    let mut n_units = 0usize;
    let mut pos = 0usize;
    while pos < d.len() {
        if pos.checked_add(15).is_none_or(|h_end| h_end > d.len()) {
            return Err(Fail::Refused);
        }
        let ulen = u32::from_le_bytes(d[pos..pos + 4].try_into().unwrap());
        let ver = u16::from_le_bytes(d[pos + 4..pos + 6].try_into().unwrap());
        let hlen = u32::from_le_bytes(d[pos + 6..pos + 10].try_into().unwrap());
        let ulen_usize = usize::try_from(ulen).map_err(|_| Fail::Refused)?;
        let hlen_usize = usize::try_from(hlen).map_err(|_| Fail::Refused)?;
        let end = pos
            .checked_add(4)
            .and_then(|p| p.checked_add(ulen_usize))
            .ok_or(Fail::Refused)?;
        if ulen >= 0xFFFF_FFF0 || end > d.len() {
            return Err(Fail::Refused);
        }
        let lengths = opcode_lengths(ver).ok_or(Fail::Refused)?;
        // prog may lie past the unit's end, as in the original: then the header check below
        // decides, and the unit has no program
        let prog = pos
            .checked_add(10)
            .and_then(|p| p.checked_add(hlen_usize))
            .ok_or(Fail::Refused)?;
        let (min_inst, def_stmt, line_base, line_range, opcode_base) =
            (d[pos + 10], d[pos + 11], d[pos + 12] as i8, d[pos + 13], d[pos + 14]);
        if min_inst == 0 || line_range == 0 || opcode_base as usize != lengths.len() + 1 {
            return Err(Fail::Refused);
        }
        let mut p = pos + 15;
        // The table must end inside the header and inside the data; a header_length past the data's
        // end does not make a cut-off table readable.
        if p.checked_add(lengths.len()).is_none_or(|e| e > prog || e > d.len()) || &d[p..p + lengths.len()] != lengths {
            return Err(Fail::Refused);
        }
        p += lengths.len();
        let mut dirs: Vec<(usize, usize)> = Vec::new();
        loop {
            if p >= end {
                return Err(Fail::Refused);
            }
            if d[p] == 0 {
                p += 1;
                break;
            }
            let q = nul_at(d, p)?;
            push(&mut dirs, (p, q))?;
            p = q + 1;
        }
        let mut files: Vec<(usize, usize, i64)> = Vec::new();
        loop {
            if p >= end {
                return Err(Fail::Refused);
            }
            if d[p] == 0 {
                p += 1;
                break;
            }
            let q = nul_at(d, p)?;
            let (di, p1) = uleb(d, q + 1)?;
            let (_mtime, p2) = uleb(d, p1)?;
            let (_size, p3) = uleb(d, p2)?;
            push(&mut files, (p, q, small(di)?))?;
            p = p3;
        }
        if p > prog || d[p.min(d.len())..prog.min(d.len())].iter().any(|&b| b != 0) {
            // nvcc pads the header with zero bytes up to header_length; anything else is unknown
            return Err(Fail::Refused);
        }

        // the unit's sequences, written as they end: a refusal anywhere discards all of it
        let mut seqs: Vec<u8> = Vec::new();
        let mut n_seqs = 0usize;
        p = prog;
        let lr = line_range as i128;
        let const_add = ((255 - opcode_base as i128) / lr) * min_inst as i128;
        let mut st = State::fresh(def_stmt);
        let mut rows: Vec<u8> = Vec::new();
        let mut n_rows = 0usize;
        let mut func: Option<usize> = None;
        let mut touched = false;
        while p < end {
            let op = d[p];
            p += 1;
            if op >= opcode_base {
                // special opcode: advance address and line, add a row
                let adj = (op - opcode_base) as i128;
                st.address += (adj / lr) * min_inst as i128;
                st.line += line_base as i128 + adj % lr;
                st.row(&mut rows, false)?;
                n_rows += 1;
                touched = true;
            } else if op == 0 {
                let (ln, q) = uleb(d, p)?;
                p = q;
                if ln == 0 || p as u128 + ln > end as u128 {
                    return Err(Fail::Refused);
                }
                let ln = ln as usize;
                let sub = d[p];
                if sub == 1 {
                    // end_sequence: no operands, after a set_address
                    let Some(reloc) = func.filter(|_| ln == 1) else {
                        return Err(Fail::Refused);
                    };
                    st.row(&mut rows, true)?;
                    n_rows += 1;
                    reserve(&mut seqs, 8 + rows.len())?;
                    put_count(&mut seqs, reloc)?;
                    put_count(&mut seqs, n_rows)?;
                    put(&mut seqs, &rows)?;
                    n_seqs += 1;
                    rows.clear();
                    n_rows = 0;
                    st = State::fresh(def_stmt);
                    func = None;
                    touched = false;
                    p += ln;
                    continue;
                }
                if sub == 2 {
                    // one set_address per sequence, before its rows, with 8 bytes
                    if func.is_some() || n_rows != 0 || ln != 9 {
                        return Err(Fail::Refused);
                    }
                    let Some((idx, r)) = relocs.get(&((p + 1) as u64)).filter(|(_, r)| r.rtype == R_CUDA_64)
                    else {
                        return Err(Fail::Refused);
                    };
                    used += 1;
                    if r.sym_missing {
                        return Err(Fail::Refused); // IndexError: the symbol index is past the table
                    }
                    let val = u64::from_le_bytes(d[p + 1..p + 9].try_into().unwrap());
                    let add: i128 = match r.addend {
                        None => val as i128,
                        Some(a) => a as i128,
                    };
                    if r.sym_type != STT_FUNC || !r.sym_named || (r.addend.is_some() && val != 0) || add != 0 {
                        return Err(Fail::Refused);
                    }
                    func = Some(*idx);
                    st.address = 0;
                } else if sub == 0x90 {
                    let (a, q) = uleb(d, p + 1)?;
                    let (b, q) = uleb(d, q)?;
                    if q != p + ln {
                        return Err(Fail::Refused);
                    }
                    st.ctx = if (a, b) == (0, 0) { None } else { Some((a, b)) };
                } else {
                    return Err(Fail::Refused);
                }
                touched = true;
                p += ln;
            } else {
                touched = true;
                match op {
                    1 => {
                        st.row(&mut rows, false)?;
                        n_rows += 1;
                    }
                    2 => {
                        let (v, q) = uleb(d, p)?;
                        p = q;
                        st.address += v as i128 * min_inst as i128;
                    }
                    3 => {
                        let (v, q) = sleb(d, p)?;
                        p = q;
                        st.line += v;
                    }
                    4 => (st.file, p) = uleb(d, p)?,
                    5 => (st.column, p) = uleb(d, p)?,
                    6 => st.is_stmt = !st.is_stmt,
                    8 => st.address += const_add,
                    9 => {
                        if p + 2 > end {
                            return Err(Fail::Refused);
                        }
                        st.address += (d[p] as u16 | (d[p + 1] as u16) << 8) as i128;
                        p += 2;
                    }
                    // DWARF 3 set_prologue_end: a flag on the next row, which -gi never prints
                    10 if opcode_base > 10 => {}
                    _ => return Err(Fail::Refused),
                }
            }
        }
        if touched {
            // the line program ends inside a sequence
            return Err(Fail::Refused);
        }
        put_count(&mut units, dirs.len())?;
        for (s, e) in &dirs {
            put(&mut units, &(*s as u64).to_le_bytes())?;
            put(&mut units, &(*e as u64).to_le_bytes())?;
        }
        put_count(&mut units, files.len())?;
        for (s, e, di) in &files {
            put(&mut units, &(*s as u64).to_le_bytes())?;
            put(&mut units, &(*e as u64).to_le_bytes())?;
            put(&mut units, &di.to_le_bytes())?;
        }
        put_count(&mut units, n_seqs)?;
        put(&mut units, &seqs)?;
        n_units += 1;
        pos = end;
    }
    if used != relocs.len() {
        // a .debug_line relocation outside set_address
        return Err(Fail::Refused);
    }
    let n = u32::try_from(n_units).map_err(|_| Fail::Outside)?;
    units[..4].copy_from_slice(&n.to_le_bytes());
    Ok(units)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::u32_at;

    fn unit_with(ver: u16, hlen_override: Option<u32>, line_range: u8, prog_extra: &[u8]) -> Vec<u8> {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&ver.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // hlen placeholder
        let lens = opcode_lengths(ver).unwrap();
        hdr.extend_from_slice(&[1, 1, 0xfb, line_range, (lens.len() + 1) as u8]);
        hdr.extend_from_slice(lens);
        hdr.extend_from_slice(b"/tmp\0\0"); // dirs
        hdr.extend_from_slice(b"a.cu\0\x01\x00\x00\0"); // files
        let hlen = hlen_override.unwrap_or((hdr.len() - 6) as u32);
        hdr[2..6].copy_from_slice(&hlen.to_le_bytes());
        let mut body = Vec::new();
        body.extend_from_slice(&hdr);
        body.extend_from_slice(prog_extra);
        let mut out = (body.len() as u32).to_le_bytes().to_vec();
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn empty_program_units_decode_and_malformed_headers_refuse() {
        let valid_v2 = unit_with(2, None, 14, &[]);
        let out = line_units(&valid_v2, &[]).unwrap();
        assert_eq!(u32_at(&out, 0), Some(1));

        let valid_v3 = unit_with(3, None, 14, &[]);
        let out3 = line_units(&valid_v3, &[]).unwrap();
        assert_eq!(u32_at(&out3, 0), Some(1));

        let truncated = &valid_v2[..10];
        assert_eq!(line_units(truncated, &[]), Err(Fail::Refused));

        // A header_length past the unit's end with only zeros after the file table: the
        // original (and main's port) decode the unit with no sequences, so this does too.
        let prog_past_end = unit_with(2, Some(u32::MAX), 14, &[]);
        assert_eq!(line_units(&prog_past_end, &[]), Ok(out));

        let zero_range = unit_with(2, None, 0, &[]);
        assert_eq!(line_units(&zero_range, &[]), Err(Fail::Refused));

        let ext_overflow = unit_with(2, None, 14, &[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]);
        assert_eq!(line_units(&ext_overflow, &[]), Err(Fail::Refused));
    }

    /// A section that stops three bytes into the opcode-length table while header_length points far
    /// past it. Main compared the cut-off table and refused; the bound on header_length alone let the
    /// table's slice run past the data and panic, which the C wrapper turned into -4.
    #[test]
    fn an_opcode_length_table_cut_off_by_the_data_refuses() {
        let lens = opcode_lengths(2).unwrap();
        let mut d = 14u32.to_le_bytes().to_vec(); // unit_length: to the end of the data
        d.extend_from_slice(&2u16.to_le_bytes());
        d.extend_from_slice(&0xffffu32.to_le_bytes()); // header_length, past the data
        d.extend_from_slice(&[1, 1, 0xfb, 14, (lens.len() + 1) as u8]);
        d.extend_from_slice(&lens[..3]);
        assert_eq!(d.len(), 18);
        assert_eq!(line_units(&d, &[]), Err(Fail::Refused));
    }
}
