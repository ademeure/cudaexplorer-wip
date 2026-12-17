// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! A port of the `.nv_debug_line_sass` decoders that `sass-isa/tools/build_ptx_correlation_from_cubins.py`
//! (`_line_rows_py`), `sass-isa/tools/corpus_disasm.py` (`_parse_line_program_py`) and
//! `sassforge/sassforge/project/viewer.py` (`_line_rows_py`) each carry.
//!
//! The originals read the first unit's header and then walk the rest of the section as one line
//! program, with Python's unbounded integers and no bounds checks of their own, so a malformed section
//! raises IndexError, struct.error or ZeroDivisionError there. This port is Refused wherever an
//! original raises, and the bridge then runs the original, whose exception the caller gets. A value
//! that leaves the range of the port's integers is Outside, and the original answers it.
//!
//! viewer.py's copy differs in one place: it reads standard opcodes 6 and 7 through
//! standard_opcode_lengths, where the other two skip them without operands (`viewer`).

use std::collections::HashMap;

use crate::{put, u16_at, u32_at, u64_at, Fail};

/// The bits of a ULEB128 at `p` (None when they do not fit 128 bits) and the position after it.
fn uleb(d: &[u8], mut p: usize) -> Result<(Option<u128>, usize), Fail> {
    let (mut v, mut s, mut fits) = (0u128, 0u32, true);
    loop {
        let b = *d.get(p).ok_or(Fail::Refused)?;
        p += 1;
        let bits = (b & 0x7f) as u128;
        if bits != 0 {
            if s >= 128 || (bits << s) >> s != bits {
                fits = false;
            } else {
                v |= bits << s;
            }
        }
        if b & 0x80 == 0 {
            return Ok((fits.then_some(v), p));
        }
        s = s.saturating_add(7);
    }
}

/// A SLEB128 at `p` (None when it does not fit an i128) and the position after it.
fn sleb(d: &[u8], mut p: usize) -> Result<(Option<i128>, usize), Fail> {
    let (mut v, mut s, mut fits) = (0u128, 0u32, true);
    loop {
        let b = *d.get(p).ok_or(Fail::Refused)?;
        p += 1;
        let bits = (b & 0x7f) as u128;
        if bits != 0 {
            if s >= 128 || (bits << s) >> s != bits {
                fits = false;
            } else {
                v |= bits << s;
            }
        }
        s = s.saturating_add(7);
        if b & 0x80 == 0 {
            let value = if !fits {
                None
            } else if b & 0x40 != 0 {
                // Python: v | -(1 << s), which is v - 2**s because v < 2**s
                (s < 127).then(|| v as i128 - (1i128 << s))
            } else {
                (v >> 127 == 0).then_some(v as i128)
            };
            return Ok((value, p));
        }
    }
}

/// `a + b`, or Outside when `b` is unknown or the sum leaves an i128.
fn add(a: i128, b: Option<i128>) -> Result<i128, Fail> {
    b.and_then(|b| a.checked_add(b)).ok_or(Fail::Outside)
}

fn times(v: Option<u128>, k: u8) -> Option<i128> {
    i128::try_from(v?).ok()?.checked_mul(k as i128)
}

/// One row as three little-endian i64s, or Outside when the address or the line leaves an i64.
fn emit(out: &mut Vec<u8>, addr: i128, line: i128, key: i64) -> Result<(), Fail> {
    let (Ok(a), Ok(l)) = (i64::try_from(addr), i64::try_from(line)) else {
        return Err(Fail::Outside);
    };
    let mut row = [0u8; 24];
    row[..8].copy_from_slice(&a.to_le_bytes());
    row[8..16].copy_from_slice(&l.to_le_bytes());
    row[16..].copy_from_slice(&key.to_le_bytes());
    put(out, &row)
}

/// `[(addr, line, key)]` as little-endian i64 triples, where key indexes `keys` (the relocation offset
/// whose symbol names the row's function) or is -1 for none.
pub fn line_rows(data: &[u8], keys: &[u8], viewer: bool) -> Result<Vec<u8>, Fail> {
    let mut key_of: HashMap<u64, i64> = HashMap::new();
    key_of.try_reserve(keys.len() / 8).map_err(|_| Fail::OutOfMemory)?;
    for (i, k) in keys.chunks_exact(8).enumerate() {
        key_of.entry(u64::from_le_bytes(k.try_into().unwrap())).or_insert(i as i64);
    }
    if data.len() < 15 {
        return Err(Fail::Refused);
    }
    let header_length = u32_at(data, 6).unwrap() as usize;
    let min_instr_len = data[10];
    let line_base = data[12] as i8 as i128;
    let line_range = data[13];
    let opcode_base = data[14];
    // Python: list(data[15:15 + opcode_base - 1])
    let std_end = (14 + opcode_base as usize).min(data.len());
    let std_op_lens: &[u8] = if std_end > 15 { &data[15..std_end] } else { &[] };

    let mut out: Vec<u8> = Vec::new();
    let (mut addr, mut line, mut func): (i128, i128, i64) = (0, 1, -1);
    let mut p = 10usize.saturating_add(header_length);
    while p < data.len() {
        let op = data[p];
        p += 1;
        if op == 0 {
            let (ext_len, q) = uleb(data, p)?;
            let ext_op = *data.get(q).ok_or(Fail::Refused)?;
            p = q + 1;
            if ext_op == 1 {
                (addr, line, func) = (0, 1, -1);
            } else if ext_op == 2 {
                addr = u64_at(data, p).ok_or(Fail::Refused)? as i128;
                if let Some(&k) = key_of.get(&(p as u64)) {
                    func = k;
                }
                p += 8;
            } else {
                // Python: p += ext_len - 1, where ext_len may be 0 and p is at least 2 here
                p = match ext_len {
                    Some(n) => (p as u128).saturating_add(n).saturating_sub(1).min(data.len() as u128) as usize,
                    None => data.len(),
                };
            }
        } else if op < opcode_base {
            match op {
                1 => emit(&mut out, addr, line, func)?,
                2 => {
                    let (v, q) = uleb(data, p)?;
                    p = q;
                    addr = add(addr, times(v, min_instr_len))?;
                }
                3 => {
                    let (v, q) = sleb(data, p)?;
                    p = q;
                    line = add(line, v)?;
                }
                4 | 5 => p = uleb(data, p)?.1,
                6 | 7 if !viewer => {}
                8 => {
                    if line_range == 0 {
                        return Err(Fail::Refused); // ZeroDivisionError
                    }
                    let step = ((255 - opcode_base) / line_range) as i128 * min_instr_len as i128;
                    addr = add(addr, Some(step))?;
                }
                9 => {
                    let v = u16_at(data, p).ok_or(Fail::Refused)?;
                    p += 2;
                    addr = add(addr, Some(v as i128))?;
                }
                _ => {
                    let n = *std_op_lens.get(op as usize - 1).ok_or(Fail::Refused)?;
                    for _ in 0..n {
                        p = uleb(data, p)?.1;
                    }
                }
            }
        } else {
            if line_range == 0 {
                return Err(Fail::Refused); // ZeroDivisionError
            }
            let adj = op - opcode_base;
            addr = add(addr, Some((adj / line_range) as i128 * min_instr_len as i128))?;
            line = add(line, Some(line_base + (adj % line_range) as i128))?;
            emit(&mut out, addr, line, func)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(data: &[u8], keys: &[u64], viewer: bool) -> Result<Vec<(i64, i64, i64)>, Fail> {
        let k: Vec<u8> = keys.iter().flat_map(|k| k.to_le_bytes()).collect();
        let out = line_rows(data, &k, viewer)?;
        Ok(out
            .chunks_exact(24)
            .map(|c| {
                let f = |i: usize| i64::from_le_bytes(c[i..i + 8].try_into().unwrap());
                (f(0), f(8), f(16))
            })
            .collect())
    }

    /// A DWARF 2 header (opcode_base 10, line_base -5, line_range 14, min_inst 1) and `prog`.
    fn section(prog: &[u8]) -> Vec<u8> {
        let mut d = vec![0u8; 4];
        d.extend_from_slice(&2u16.to_le_bytes());
        d.extend_from_slice(&16u32.to_le_bytes()); // header_length: 16 bytes up to the program
        d.extend_from_slice(&[1, 1, (-5i8) as u8, 14, 10]);
        d.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1]);
        d.extend_from_slice(&[0, 0]); // no directories, no files
        assert_eq!(d.len(), 10 + 16);
        d.extend_from_slice(prog);
        d
    }

    #[test]
    fn set_address_names_the_function_and_end_sequence_resets_it() {
        // special opcode 0x20: address += 22 / 14, line += -5 + 22 % 14
        let mut prog = vec![0, 9, 2];
        prog.extend_from_slice(&0u64.to_le_bytes());
        prog.extend_from_slice(&[0x20, 0, 1, 1, 0x20]);
        let off = (26 + 3) as u64;
        assert_eq!(rows(&section(&prog), &[off], false).unwrap(), vec![(1, 4, 0), (1, 4, -1)]);
    }

    #[test]
    fn opcode_6_takes_its_operands_only_in_the_viewer() {
        let mut d = section(&[6, 1]);
        d[15 + 5] = 1; // standard_opcode_lengths[5]: opcode 6 takes one operand
        assert_eq!(rows(&d, &[], false).unwrap(), vec![(0, 1, -1)]);
        assert_eq!(rows(&d, &[], true).unwrap(), vec![]);
    }

    #[test]
    fn a_zero_line_range_is_refused_at_the_first_special_opcode() {
        let mut d = section(&[0x20]);
        d[13] = 0;
        assert_eq!(rows(&d, &[], false).unwrap_err(), Fail::Refused);
    }

    #[test]
    fn a_huge_advance_is_outside_the_domain() {
        let mut prog = vec![2];
        prog.extend_from_slice(&[0xff; 9]);
        prog.extend_from_slice(&[0x7f, 1]);
        assert_eq!(rows(&section(&prog), &[], false).unwrap_err(), Fail::Outside);
    }
}
