// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! A port of the symbol and relocation tables that `_read_elf_py` in
//! `studio/kernelscope/src/lineinfo_split/twin_listing.py` reads.
//!
//! The bridge's caller (`_read_elf_native`) does the rest of that function in Python, as the original
//! does: it slices each section's bytes and builds the by-name map, refusing two sections of one name.
//! This port takes the file's bytes and the section table `_section_table` read, and gives the
//! symbols and the relocations, or Refused wherever the original raises: a count of SHT_SYMTAB
//! sections other than one, a string table index past the table, a symbol name with no NUL after it
//! in the string table, a relocation section that does not link to the symbol table or whose entries
//! do not divide it, two relocation sections for one target, and a relocation that names a symbol
//! past the table. It reads only the bytes those tables name, so its output grows with them and
//! never with a section count times the file, and a name is handed back as its byte
//! range, which the caller decodes as the original does.

use std::collections::HashSet;

use crate::elf64::{SHT_NOBITS, SHT_REL, SHT_RELA, SHT_SYMTAB};
use crate::{put, put_count, reserve, u32_at, u64_at, Fail};

/// One section header as the bridge packs it: type, link, info, a pad word, offset, size, entsize.
const RECORD: usize = 40;

struct Sec {
    kind: u32,
    link: u32,
    info: u32,
    offset: u64,
    size: u64,
    entsize: u64,
}

/// The section's bytes as the original slices them: `b[offset:offset + size]` with Python's
/// clamping, and none for SHT_NOBITS. Returns the slice and its offset in the file.
fn body<'a>(b: &'a [u8], s: &Sec) -> (&'a [u8], usize) {
    if s.kind == SHT_NOBITS {
        return (&[], 0);
    }
    let start = s.offset.min(b.len() as u64) as usize;
    let end = s.offset.saturating_add(s.size).min(b.len() as u64) as usize;
    (&b[start..end.max(start)], start)
}

/// Where the name at each offset in `offs` ends in `strtab` (its NUL), or None where no NUL follows,
/// as [`crate::elf64::cstr_at`] answers. Offsets are taken in order and each scan starts past the NUL
/// the last one found, so the table is read once however many symbols share one long name.
fn name_ends(strtab: &[u8], offs: &[u32]) -> Result<Vec<Option<usize>>, Fail> {
    let mut order: Vec<usize> = Vec::new();
    reserve(&mut order, offs.len())?;
    order.extend(0..offs.len());
    order.sort_unstable_by_key(|&i| offs[i]);
    let mut ends: Vec<Option<usize>> = Vec::new();
    reserve(&mut ends, offs.len())?;
    ends.resize(offs.len(), None);
    let mut nul: Option<usize> = None; // the first NUL at or after the last offset scanned
    let mut none_from = usize::MAX; // no NUL at or after this offset
    for i in order {
        let start = offs[i] as usize;
        if start >= none_from {
            continue;
        }
        if nul.is_none_or(|n| n < start) {
            match strtab.get(start..).and_then(|t| t.iter().position(|&b| b == 0)) {
                Some(p) => nul = Some(start + p),
                None => {
                    none_from = start;
                    continue;
                }
            }
        }
        ends[i] = nul;
    }
    Ok(ends)
}

/// The tables, laid out as
/// `u32 n_symbols, n_symbols * (u64 name_start, u64 name_end, u8 info, u8 other, u16 shndx,
/// u64 value, u64 size)`, then `u32 n_relocation_sections, each (u32 target, u8 rela, u32 n,
/// n * (u64 offset, u32 sym, u32 type, i64 addend))`, little-endian. A name's range is in the file.
pub fn twin_tables(b: &[u8], table: &[u8]) -> Result<Vec<u8>, Fail> {
    if table.len() % RECORD != 0 {
        return Err(Fail::BadArgs);
    }
    let mut secs: Vec<Sec> = Vec::new();
    reserve(&mut secs, table.len() / RECORD)?;
    for r in table.chunks_exact(RECORD) {
        secs.push(Sec {
            kind: u32_at(r, 0).unwrap(),
            link: u32_at(r, 4).unwrap(),
            info: u32_at(r, 8).unwrap(),
            offset: u64_at(r, 16).unwrap(),
            size: u64_at(r, 24).unwrap(),
            entsize: u64_at(r, 32).unwrap(),
        });
    }
    let mut symtabs = secs.iter().enumerate().filter(|(_, s)| s.kind == SHT_SYMTAB);
    let (st_index, st) = match (symtabs.next(), symtabs.next()) {
        (Some(one), None) => one,
        _ => return Err(Fail::Refused), // "N SHT_SYMTAB sections"
    };
    // strtab = sections[st.link].data: an IndexError past the table
    let (strtab, strtab_at) = body(b, secs.get(st.link as usize).ok_or(Fail::Refused)?);

    let mut out = Vec::new();
    // st.data[:st.size // 24 * 24], which struct.iter_unpack refuses unless it divides into 24s
    let (st_data, _) = body(b, st);
    let syms = &st_data[..st_data.len().min((st.size / 24 * 24) as usize)];
    if syms.len() % 24 != 0 {
        return Err(Fail::Refused);
    }
    let n_syms = syms.len() / 24;
    put_count(&mut out, n_syms)?;
    reserve(&mut out, n_syms * 36)?;
    let name_offs: Vec<u32> = syms.chunks_exact(24).map(|e| u32_at(e, 0).unwrap()).collect();
    let ends = name_ends(strtab, &name_offs)?;
    for (e, (&nm, end)) in syms.chunks_exact(24).zip(name_offs.iter().zip(ends)) {
        let end = end.ok_or(Fail::Refused)?; // cstr_at: no NUL after the name
        let start = strtab_at + nm as usize;
        put(&mut out, &(start as u64).to_le_bytes())?;
        put(&mut out, &((strtab_at + end) as u64).to_le_bytes())?;
        put(&mut out, &e[4..8])?; // st_info, st_other, st_shndx
        put(&mut out, &e[8..24])?; // st_value, st_size
    }

    let mut seen: HashSet<u32> = HashSet::new();
    let n_rel = secs.iter().filter(|s| s.kind == SHT_RELA || s.kind == SHT_REL).count();
    seen.try_reserve(n_rel).map_err(|_| Fail::OutOfMemory)?;
    put_count(&mut out, n_rel)?;
    for s in secs.iter().filter(|s| s.kind == SHT_RELA || s.kind == SHT_REL) {
        let rela = s.kind == SHT_RELA;
        let es: u64 = if rela { 24 } else { 16 };
        if s.link as usize != st_index || s.entsize != es || s.size % es != 0 {
            return Err(Fail::Refused); // "unexpected relocation section"
        }
        if !seen.insert(s.info) {
            return Err(Fail::Refused); // "two relocation sections for section N"
        }
        let (data, _) = body(b, s);
        if data.len() % es as usize != 0 {
            return Err(Fail::Refused); // struct.error
        }
        let n = data.len() / es as usize;
        put(&mut out, &s.info.to_le_bytes())?;
        put(&mut out, &[rela as u8])?;
        put_count(&mut out, n)?;
        reserve(&mut out, n * 24)?;
        for e in data.chunks_exact(es as usize) {
            let info = u64_at(e, 8).unwrap();
            if (info >> 32) as usize >= n_syms {
                return Err(Fail::Refused); // "names a symbol past the table"
            }
            put(&mut out, &e[..8])?;
            put(&mut out, &((info >> 32) as u32).to_le_bytes())?;
            put(&mut out, &(info as u32).to_le_bytes())?;
            put(&mut out, if rela { &e[16..24] } else { &[0u8; 8] })?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(kind: u32, link: u32, info: u32, offset: u64, size: u64, entsize: u64) -> Vec<u8> {
        let mut r = Vec::new();
        for w in [kind, link, info, 0] {
            r.extend_from_slice(&w.to_le_bytes());
        }
        for q in [offset, size, entsize] {
            r.extend_from_slice(&q.to_le_bytes());
        }
        r
    }

    /// A file of a string table "\0k\0" at 0, one symbol table of two symbols at 8, and `rel` at 56.
    fn file(rel: &[u8]) -> Vec<u8> {
        let mut b = b"\0k\0\0\0\0\0\0".to_vec();
        b.extend_from_slice(&[0u8; 24]);
        let mut sym = [0u8; 24];
        sym[..4].copy_from_slice(&1u32.to_le_bytes());
        sym[4] = 0x12;
        b.extend_from_slice(&sym);
        b.extend_from_slice(rel);
        b
    }

    fn rela(offset: u64, sym: u32, kind: u32, addend: i64) -> Vec<u8> {
        let mut e = offset.to_le_bytes().to_vec();
        e.extend_from_slice(&(((sym as u64) << 32) | kind as u64).to_le_bytes());
        e.extend_from_slice(&addend.to_le_bytes());
        e
    }

    fn table(rel_size: u64, rel_link: u32) -> Vec<u8> {
        [rec(3, 0, 0, 0, 3, 0), rec(2, 0, 0, 8, 48, 24), rec(4, rel_link, 7, 56, rel_size, 24)].concat()
    }

    #[test]
    fn symbols_and_relocations_come_back_with_name_ranges() {
        let b = file(&rela(16, 1, 2, -3));
        let out = twin_tables(&b, &table(24, 1)).unwrap();
        assert_eq!(u32_at(&out, 0), Some(2));
        // the second symbol's name is "k" at bytes 1..2
        assert_eq!((u64_at(&out, 4 + 36), u64_at(&out, 4 + 36 + 8)), (Some(1), Some(2)));
        // one relocation section: target 7, RELA, one entry
        let r = 4 + 72;
        assert_eq!((u32_at(&out, r), u32_at(&out, r + 4), out[r + 8], u32_at(&out, r + 9)), (Some(1), Some(7), 1, Some(1)));
        assert_eq!((u64_at(&out, r + 13), u32_at(&out, r + 21), u32_at(&out, r + 25)), (Some(16), Some(1), Some(2)));
        assert_eq!(u64_at(&out, r + 29).map(|v| v as i64), Some(-3));
    }

    #[test]
    fn each_refusal_of_the_original_is_refused() {
        let b = file(&rela(16, 2, 2, 0));
        assert_eq!(twin_tables(&b, &table(24, 1)), Err(Fail::Refused)); // a symbol past the table
        let b = file(&rela(16, 1, 2, 0));
        assert_eq!(twin_tables(&b, &table(24, 0)), Err(Fail::Refused)); // linked to the string table
        assert_eq!(twin_tables(&b, &table(20, 1)), Err(Fail::Refused)); // not a multiple of 24
        let two = [table(24, 1), rec(4, 1, 7, 56, 24, 24)].concat();
        assert_eq!(twin_tables(&b, &two), Err(Fail::Refused)); // two for one target
        let no_symtab = [rec(3, 0, 0, 0, 3, 0)].concat();
        assert_eq!(twin_tables(&b, &no_symtab), Err(Fail::Refused));
        let mut bad = b.clone();
        bad[8 + 24] = 3; // the second symbol's name starts at 3, where no NUL follows in "\0k\0"
        assert_eq!(twin_tables(&bad, &table(24, 1)), Err(Fail::Refused));
    }

    /// 8,000 symbols all named by one 2 MiB string. Each symbol's name used to be scanned to its NUL,
    /// 17 GB of reading; the table is now read once. Every symbol still gets the whole name's range.
    #[test]
    fn symbols_sharing_one_long_name_read_it_once() {
        let (n, len) = (8000usize, 2usize << 20);
        let mut b = vec![b'a'; len];
        b.push(0);
        while b.len() % 8 != 0 {
            b.push(0);
        }
        let sym_at = b.len() as u64;
        b.resize(b.len() + 24 * n, 0); // every symbol's name offset is 0
        let t = [rec(3, 0, 0, 0, len as u64 + 1, 0), rec(2, 0, 0, sym_at, 24 * n as u64, 24)].concat();
        let start = std::time::Instant::now();
        let out = twin_tables(&b, &t).unwrap();
        assert!(start.elapsed().as_secs_f64() < 1.0, "took {:?}", start.elapsed());
        assert_eq!(u32_at(&out, 0), Some(n as u32));
        for i in [0, n - 1] {
            assert_eq!((u64_at(&out, 4 + 36 * i), u64_at(&out, 12 + 36 * i)), (Some(0), Some(len as u64)));
        }
    }

    #[test]
    fn a_nobits_string_table_refuses_any_symbol() {
        let b = file(&[]);
        let t = [rec(8, 0, 0, 0, 3, 0), rec(2, 0, 0, 8, 48, 24)].concat();
        assert_eq!(twin_tables(&b, &t), Err(Fail::Refused));
    }
}
