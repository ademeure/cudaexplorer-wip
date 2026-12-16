// Copyright (c) 2026 Aroun Demeure
//! Native scanners for `nvdisasm -plr` and `-hex`, and bit-packed oracle comparison.

use crate::bits::{
    bitsets, count, put_text, refuse, utf8, write_outputs, Bits524, FxMap, FxSet, INDEX_ERROR,
    INDEX_UNFIT, N_UNITS, W524,
};

#[inline]
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_label_body_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'$' | b'.')
}

fn py_lines(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let mut lines = Vec::new();
    let (mut start, mut i) = (0usize, 0usize);
    while i < b.len() {
        let sep = match b[i] {
            b'\r' if b.get(i + 1) == Some(&b'\n') => 2,
            b'\n' | b'\r' | 0x0b | 0x0c | 0x1c | 0x1d | 0x1e => 1,
            0xc2 if b.get(i + 1) == Some(&0x85) => 2,
            0xe2 if b.get(i + 1) == Some(&0x80) && matches!(b.get(i + 2), Some(&0xa8) | Some(&0xa9)) => 3,
            _ => 0,
        };
        if sep == 0 {
            i += 1;
            continue;
        }
        lines.push(&text[start..i]);
        i += sep;
        start = i;
    }
    if start < b.len() {
        lines.push(&text[start..]);
    }
    lines
}

fn extract_text_marker(line: &str) -> Option<&str> {
    let mut from = 0usize;
    while let Some(rel) = line[from..].find(".text.") {
        let rest = &line[from + rel + 6..];
        let name = &rest[..rest.find(py_space).unwrap_or(rest.len())];
        if !name.is_empty() {
            return Some(name.trim_end_matches('-').trim_matches(py_space));
        }
        from += rel + 1;
    }
    None
}

fn match_insn_addr(line: &str, lower_only: bool) -> Result<Option<(u64, usize)>, &'static str> {
    let b = line.as_bytes();
    let hex = line.len() - line.trim_start_matches(py_space).len() + 2;
    if !b[hex - 2..].starts_with(b"/*") {
        return Ok(None);
    }
    let mut i = hex;
    while i < b.len()
        && (b[i].is_ascii_digit()
            || (b'a'..=b'f').contains(&b[i])
            || (!lower_only && (b'A'..=b'F').contains(&b[i])))
    {
        i += 1;
    }
    if i == hex || !b[i..].starts_with(b"*/") {
        return Ok(None);
    }
    match u64::from_str_radix(&line[hex..i], 16) {
        Ok(addr) => Ok(Some((addr, i + 2))),
        Err(_) => Err("bound: an instruction address past 64 bits"),
    }
}

fn match_label_def(line: &[u8]) -> Option<&[u8]> {
    if line.len() < 4 || line[0] != b'.' || line[1] != b'L' {
        return None;
    }
    let mut i = 2usize;
    while i < line.len() && is_label_body_byte(line[i]) {
        i += 1;
    }
    if i == 2 || i >= line.len() || line[i] != b':' {
        return None;
    }
    Some(&line[..i])
}

fn find_group_banner(line: &[u8]) -> Result<Option<Vec<&'static str>>, &'static str> {
    const GROUPS: [(&[u8], &str); 4] = [(b"GPR", "R"), (b"PRED", "P"), (b"UGPR", "UR"), (b"UPRED", "UP")];
    let word = |b: Option<&u8>| match b {
        None => Some(false),
        Some(&c) if c < 0x80 => Some(is_word_byte(c)),
        Some(_) => None,
    };
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < line.len() {
        if let Some(&(name, pfx)) = GROUPS.iter().find(|(name, _)| line[i..].starts_with(name)) {
            let end = i + name.len();
            let left = if i == 0 { None } else { line.get(i - 1) };
            match (word(left), word(line.get(end))) {
                (Some(true), _) | (_, Some(true)) => {}
                (Some(false), Some(false)) => {
                    out.push(pfx);
                    i = end;
                    continue;
                }
                _ => return Err("bound: a -plr group name beside a non-ASCII character"),
            }
        }
        i += 1;
    }
    Ok(if out.is_empty() { None } else { Some(out) })
}

fn resolve_labels(insn: &[u8], labels: &FxMap<Vec<u8>, u64>) -> Vec<u8> {
    if !insn.windows(2).any(|w| w == b"`(") {
        return insn.to_vec();
    }
    let mut out = Vec::with_capacity(insn.len());
    let mut i = 0usize;
    while i < insn.len() {
        if i + 4 < insn.len() && insn[i] == b'`' && insn[i + 1] == b'(' && insn[i + 2] == b'.' && insn[i + 3] == b'L' {
            let mut j = i + 4;
            while j < insn.len() && is_label_body_byte(insn[j]) {
                j += 1;
            }
            if j > i + 4 && j < insn.len() && insn[j] == b')' {
                let lbl = &insn[i + 2..j];
                if let Some(&addr) = labels.get(lbl) {
                    let s = format!("0x{:x}", addr);
                    out.extend_from_slice(s.as_bytes());
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(insn[i]);
        i += 1;
    }
    out
}

pub struct ParsedPlrFunc {
    pub name: String,
    pub regs: Vec<String>,
    pub insts: Vec<(u64, Vec<u8>)>,
    pub rows_order: Vec<u64>,
    pub rows_map: FxMap<u64, Vec<u64>>,
    pub label_defs: FxMap<Vec<u8>, u64>,
}

pub fn parse_plr_impl(text: &str) -> Result<Vec<ParsedPlrFunc>, &'static str> {
    let mut funcs: Vec<ParsedPlrFunc> = Vec::new();
    let mut func_map: FxMap<String, usize> = FxMap::default();
    let mut cur_idx: Option<usize> = None;
    let mut group_names: Option<Vec<&'static str>> = None;
    let mut cols: Option<Vec<(usize, String)>> = None;
    let mut reg_index: FxMap<String, usize> = FxMap::default();
    let mut pend_label: Option<Vec<u8>> = None;
    const DEFAULT_PFX: [&str; 4] = ["R", "P", "UR", "UP"];

    for line in py_lines(text) {
        if line.starts_with("//---") && line.contains(".text.") {
            group_names = None;
            cols = None;
            reg_index.clear();
            pend_label = None;
            cur_idx = extract_text_marker(line).map(|name| {
                *func_map.entry(name.to_string()).or_insert_with(|| {
                    funcs.push(ParsedPlrFunc {
                        name: name.to_string(),
                        regs: Vec::new(),
                        insts: Vec::new(),
                        rows_order: Vec::new(),
                        rows_map: FxMap::default(),
                        label_defs: FxMap::default(),
                    });
                    funcs.len() - 1
                })
            });
            continue;
        }
        let Some(fidx) = cur_idx else {
            continue;
        };
        let b = line.as_bytes();

        if let Some(lab) = match_label_def(b) {
            pend_label = Some(lab.to_vec());
            continue;
        }

        if let Some((addr, rest_start)) = match_insn_addr(line, false)? {
            let rest = &line[rest_start..];
            let insn = match rest.find(';') {
                Some(si) => &rest[..si],
                None => rest,
            }
            .trim_matches(py_space);
            let fn_entry = &mut funcs[fidx];
            fn_entry.insts.push((addr, insn.as_bytes().to_vec()));
            if let Some(lab) = pend_label.take() {
                fn_entry.label_defs.insert(lab, addr);
            }
        }

        let Some(bar) = line.find("// |") else {
            continue;
        };
        if !line.contains("/*") {
            if let Some(gnames) = find_group_banner(b)? {
                group_names = Some(gnames);
                continue;
            }
            if line[bar..].contains('#') && line.contains("# 0") {
                let first = if line.is_ascii() { bar } else { line[..bar].chars().count() } + 3;
                let mut new_cols = Vec::new();
                let mut g: isize = -1;
                let mut idx = 0usize;
                for (i, ch) in line.chars().enumerate().skip(first) {
                    if ch == '#' {
                        g += 1;
                        idx = 0;
                        continue;
                    }
                    if g < 0 {
                        continue;
                    }
                    if !ch.is_ascii() && ch.is_numeric() {
                        return Err("bound: a non-ASCII digit in a -plr column header");
                    }
                    if ch.is_ascii_digit() {
                        let gu = g as usize;
                        let pfx = match group_names {
                            Some(ref gn) if gu < gn.len() => gn[gu],
                            _ if gu < 4 => DEFAULT_PFX[gu],
                            _ => return Err(INDEX_ERROR),
                        };
                        new_cols.push((i, format!("{}{}", pfx, idx)));
                        idx += 1;
                    }
                }
                let fn_entry = &mut funcs[fidx];
                for (_off, name) in &new_cols {
                    if !reg_index.contains_key(name) {
                        reg_index.insert(name.clone(), fn_entry.regs.len());
                        fn_entry.regs.push(name.clone());
                    }
                }
                cols = Some(new_cols);
            }
            continue;
        }

        let Some(ref col_list) = cols else {
            continue;
        };
        if col_list.is_empty() {
            continue;
        }
        let Some((addr, _)) = match_insn_addr(line, true)? else {
            continue;
        };
        let chars: Option<Vec<char>> = if line.is_ascii() { None } else { Some(line.chars().collect()) };
        let mut packed = Vec::new();
        for (off, name) in col_list {
            let ch = match chars {
                None => b.get(*off).map(|&c| c as char),
                Some(ref cs) => cs.get(*off).copied(),
            };
            let code = match ch {
                Some(':') => 0u64,
                Some('v') => 1u64,
                Some('x') => 2u64,
                Some('^') => 3u64,
                _ => continue,
            };
            if let Some(&ri) = reg_index.get(name) {
                packed.push((ri as u64) * 4 + code);
            }
        }
        let fn_entry = &mut funcs[fidx];
        if !fn_entry.rows_map.contains_key(&addr) {
            fn_entry.rows_order.push(addr);
        }
        fn_entry.rows_map.insert(addr, packed);
    }

    for fn_entry in &mut funcs {
        if fn_entry.label_defs.is_empty() {
            continue;
        }
        for (_addr, insn) in &mut fn_entry.insts {
            *insn = resolve_labels(insn, &fn_entry.label_defs);
        }
    }

    Ok(funcs)
}

pub fn ffi_parse_plr(
    text_ptr: *const u8,
    text_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    let Some(text) = utf8(text_ptr, text_len) else {
        return unsafe { refuse(-1, "the text is no UTF-8", out_u64, out_u64_len, out_u8, out_u8_len) };
    };
    let funcs = match parse_plr_impl(text) {
        Ok(f) => f,
        Err(why) => {
            let code = if why == INDEX_ERROR { 2 } else { 1 };
            return unsafe { refuse(code, why, out_u64, out_u64_len, out_u8, out_u8_len) };
        }
    };

    let mut blob = Vec::with_capacity(text_len / 2);
    let mut chars = 0u64;
    let mut u64_out = Vec::new();
    u64_out.push(funcs.len() as u64);

    for fn_entry in &funcs {
        let (name_off, name_len) = put_text(&mut blob, &mut chars, fn_entry.name.as_bytes());
        u64_out.push(name_off);
        u64_out.push(name_len);
        u64_out.push(fn_entry.regs.len() as u64);
        u64_out.push(fn_entry.insts.len() as u64);
        u64_out.push(fn_entry.rows_order.len() as u64);

        for r in &fn_entry.regs {
            let (off, len) = put_text(&mut blob, &mut chars, r.as_bytes());
            u64_out.push(off);
            u64_out.push(len);
        }
        for (addr, insn) in &fn_entry.insts {
            let (off, len) = put_text(&mut blob, &mut chars, insn);
            u64_out.push(*addr);
            u64_out.push(off);
            u64_out.push(len);
        }
        let mut row_off = Vec::with_capacity(fn_entry.rows_order.len() + 1);
        let mut packed_flat = Vec::new();
        row_off.push(0u64);
        for &addr in &fn_entry.rows_order {
            u64_out.push(addr);
            if let Some(p) = fn_entry.rows_map.get(&addr) {
                packed_flat.extend_from_slice(p);
            }
            row_off.push(packed_flat.len() as u64);
        }
        u64_out.extend_from_slice(&row_off);
        u64_out.push(packed_flat.len() as u64);
        u64_out.extend_from_slice(&packed_flat);
    }

    unsafe {
        write_outputs(u64_out, blob, out_u64, out_u64_len, out_u8, out_u8_len);
    }
    0
}

fn find_first_hex_pair(line: &[u8]) -> Option<u64> {
    if line.len() < 24 {
        return None;
    }
    let mut i = 0usize;
    while i + 24 <= line.len() {
        if line[i..].starts_with(b"/* 0x") && line[i + 21..].starts_with(b" */") {
            let digits = &line[i + 5..i + 21];
            if digits.iter().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b)) {
                if let Ok(s) = std::str::from_utf8(digits) {
                    if let Ok(v) = u64::from_str_radix(s, 16) {
                        return Some(v);
                    }
                }
            }
        }
        i += 1;
    }
    None
}

pub struct ParsedHexFunc {
    pub name: String,
    pub entries: Vec<(u64, u64, u64)>,
    pub index: FxMap<u64, usize>,
}

pub fn parse_hex_impl(text: &str) -> Result<Vec<ParsedHexFunc>, &'static str> {
    let mut funcs: Vec<Option<ParsedHexFunc>> = Vec::new();
    let mut func_map: FxMap<String, usize> = FxMap::default();
    let mut dropped: FxSet<String> = FxSet::default();
    let mut cur_idx: Option<usize> = None;
    let mut pend: Option<(u64, u64)> = None;

    for line in py_lines(text) {
        if line.starts_with("//---") && line.contains(".text.") {
            pend = None;
            cur_idx = None;
            if let Some(name) = extract_text_marker(line) {
                if func_map.contains_key(name) || dropped.contains(name) {
                    if let Some(old_i) = func_map.remove(name) {
                        funcs[old_i] = None;
                    }
                    dropped.insert(name.to_string());
                    continue;
                }
                func_map.insert(name.to_string(), funcs.len());
                cur_idx = Some(funcs.len());
                funcs.push(Some(ParsedHexFunc {
                    name: name.to_string(),
                    entries: Vec::new(),
                    index: FxMap::default(),
                }));
            }
            continue;
        }
        let Some(fidx) = cur_idx else {
            continue;
        };
        let maddr = match_insn_addr(line, false)?;
        let hex_val = find_first_hex_pair(line.as_bytes());
        if let (Some((addr, _)), Some(lo)) = (maddr, hex_val) {
            pend = Some((addr, lo));
        } else if let (Some((addr, lo)), Some(hi)) = (pend, hex_val) {
            if let Some(ref mut fn_entry) = funcs[fidx] {
                if let Some(&pos) = fn_entry.index.get(&addr) {
                    fn_entry.entries[pos] = (addr, lo, hi);
                } else {
                    fn_entry.index.insert(addr, fn_entry.entries.len());
                    fn_entry.entries.push((addr, lo, hi));
                }
            }
            pend = None;
        }
    }

    Ok(funcs.into_iter().flatten().collect())
}

pub fn ffi_parse_hex(
    text_ptr: *const u8,
    text_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    let Some(text) = utf8(text_ptr, text_len) else {
        return unsafe { refuse(-1, "the text is no UTF-8", out_u64, out_u64_len, out_u8, out_u8_len) };
    };
    let funcs = match parse_hex_impl(text) {
        Ok(f) => f,
        Err(why) => return unsafe { refuse(1, why, out_u64, out_u64_len, out_u8, out_u8_len) },
    };
    let mut blob = Vec::new();
    let mut chars = 0u64;
    let mut u64_out = Vec::new();
    u64_out.push(funcs.len() as u64);
    for fn_entry in &funcs {
        let (name_off, name_len) = put_text(&mut blob, &mut chars, fn_entry.name.as_bytes());
        u64_out.push(name_off);
        u64_out.push(name_len);
        u64_out.push(fn_entry.entries.len() as u64);
        for &(addr, lo, hi) in &fn_entry.entries {
            u64_out.push(addr);
            u64_out.push(lo);
            u64_out.push(hi);
        }
    }
    unsafe {
        write_outputs(u64_out, blob, out_u64, out_u64_len, out_u8, out_u8_len);
    }
    0
}

pub fn ffi_compare_oracle(
    in_ptr: *const u64,
    in_len: usize,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    if in_len < 5 || in_ptr.is_null() {
        return unsafe { refuse(-1, "invalid input", out_u64, out_u64_len, out_u8, out_u8_len) };
    }
    let inp = unsafe { std::slice::from_raw_parts(in_ptr, in_len) };
    let (Some(n), Some(n_regs), Some(n_rows), Some(n_li), Some(n_lo)) = (
        count(inp[0], in_len),
        count(inp[1], in_len),
        count(inp[2], in_len),
        count(inp[3], in_len),
        count(inp[4], in_len),
    ) else {
        return unsafe { refuse(-1, "header counts past the input", out_u64, out_u64_len, out_u8, out_u8_len) };
    };
    if n_li > n || n_lo > n {
        return unsafe { refuse(-1, "liveness longer than the program", out_u64, out_u64_len, out_u8, out_u8_len) };
    }

    let reg_unit_pos = 5;
    let addrs_pos = reg_unit_pos + n_regs;
    let flags_pos = addrs_pos + n;
    let writes_pos = flags_pos + n;
    let li_pos = writes_pos + n * W524;
    let lo_pos = li_pos + n_li * W524;
    let row_addrs_pos = lo_pos + n_lo * W524;
    let row_off_pos = row_addrs_pos + n_rows;
    if in_len < row_off_pos + n_rows + 1 {
        return unsafe { refuse(-1, "truncated input", out_u64, out_u64_len, out_u8, out_u8_len) };
    }
    let row_off = &inp[row_off_pos..row_off_pos + n_rows + 1];
    let Some(total_packed) = count(row_off[n_rows], in_len) else {
        return unsafe { refuse(-1, "mark count past the input", out_u64, out_u64_len, out_u8, out_u8_len) };
    };
    let row_packed_pos = row_off_pos + n_rows + 1;
    if in_len != row_packed_pos + total_packed {
        return unsafe { refuse(-1, "length mismatch", out_u64, out_u64_len, out_u8, out_u8_len) };
    }

    let reg_unit_raw = &inp[reg_unit_pos..addrs_pos];
    let addrs = &inp[addrs_pos..flags_pos];
    let inst_flags = &inp[flags_pos..writes_pos];
    let row_addrs = &inp[row_addrs_pos..row_off_pos];
    let row_packed = &inp[row_packed_pos..row_packed_pos + total_packed];
    let (Some(writes), Some(live_in), Some(live_out)) = (
        bitsets(&inp[writes_pos..li_pos]),
        bitsets(&inp[li_pos..lo_pos]),
        bitsets(&inp[lo_pos..row_addrs_pos]),
    ) else {
        return unsafe { refuse(1, "bound: a bitset past 524 bits", out_u64, out_u64_len, out_u8, out_u8_len) };
    };

    let mut reg_unit = Vec::with_capacity(n_regs);
    let mut universe = Bits524::ZERO;
    for &ru in reg_unit_raw {
        let signed = ru as i64;
        if signed < 0 {
            reg_unit.push(-1i32);
        } else if (signed as usize) < N_UNITS {
            let u = signed as usize;
            reg_unit.push(u as i32);
            universe.set(u);
        } else {
            return unsafe { refuse(1, "bound: unit out of range", out_u64, out_u64_len, out_u8, out_u8_len) };
        }
    }

    let mut row_map: FxMap<u64, usize> = FxMap::with_capacity_and_hasher(n_rows, Default::default());
    for (r, &a) in row_addrs.iter().enumerate() {
        row_map.insert(a, r);
    }

    let mut our_live = 0u64;
    let mut oracle_live = 0u64;
    let mut points = 0u64;
    let mut exact_points = 0u64;
    let mut missing_addrs = Vec::new();
    let mut unders = Vec::new();
    let mut write_unders = Vec::new();
    let mut marks = [0u8; N_UNITS];
    let mut raised = false;
    let mut unfit = false;

    'rows: for i in 0..n {
        let addr = addrs[i];
        let Some(&r) = row_map.get(&addr) else {
            missing_addrs.push(addr);
            continue;
        };
        let p0 = row_off[r] as usize;
        let p1 = row_off[r + 1] as usize;
        if p0 > p1 || p1 > total_packed {
            return unsafe { refuse(-1, "bad row_off", out_u64, out_u64_len, out_u8, out_u8_len) };
        }
        let mut ob = Bits524::ZERO;
        let mut oa = Bits524::ZERO;
        let mut ow = Bits524::ZERO;
        for &p in &row_packed[p0..p1] {
            let ridx = (p >> 2) as usize;
            let mk = (p & 3) as u8;
            if ridx >= n_regs {
                raised = true;
                unfit = p == u64::MAX;
                break 'rows;
            }
            let u_i = reg_unit[ridx];
            if u_i < 0 {
                continue;
            }
            let u = u_i as usize;
            if mk != 3 {
                ob.set(u);
            }
            if mk == 0 {
                oa.set(u);
            }
            if mk >= 2 {
                ow.set(u);
            }
            marks[u] = mk;
        }
        if i >= n_li || i >= n_lo {
            raised = true;
            break;
        }
        let (li, lo) = (live_in[i], live_out[i]);

        let fl = inst_flags[i];
        if (fl & 2) != 0 {
            oa = Bits524::ZERO;
        }
        let wcov = if (fl & 1) != 0 { Bits524::ALL } else { writes[i] };

        ob.and_not(&li).for_each_set(|u| {
            unders.extend_from_slice(&[i as u64, u as u64, marks[u] as u64, 0]);
        });
        oa.and_not(&lo).for_each_set(|u| {
            unders.extend_from_slice(&[i as u64, u as u64, marks[u] as u64, 1]);
        });
        ow.and_not(&wcov).for_each_set(|u| {
            write_unders.extend_from_slice(&[i as u64, u as u64, marks[u] as u64]);
        });

        let li_u = li.and(&universe);
        let lo_u = lo.and(&universe);
        our_live += (li_u.popcount() + lo_u.popcount()) as u64;
        oracle_live += (ob.popcount() + oa.popcount()) as u64;
        points += 2;
        if li_u == ob {
            exact_points += 1;
        }
        if lo_u == oa {
            exact_points += 1;
        }
    }
    if raised {
        missing_addrs.clear();
    }

    let n_missing = missing_addrs.len();
    let mut out = Vec::with_capacity(7 + n_missing + unders.len() + write_unders.len());
    out.extend_from_slice(&[
        our_live,
        oracle_live,
        points,
        exact_points,
        n_missing as u64,
        (unders.len() / 4) as u64,
        (write_unders.len() / 3) as u64,
    ]);
    out.extend_from_slice(&missing_addrs);
    out.extend_from_slice(&unders);
    out.extend_from_slice(&write_unders);
    let msg = match (raised, unfit) {
        (false, _) => Vec::new(),
        (true, true) => INDEX_UNFIT.as_bytes().to_vec(),
        (true, false) => INDEX_ERROR.as_bytes().to_vec(),
    };
    unsafe {
        write_outputs(out, msg, out_u64, out_u64_len, out_u8, out_u8_len);
    }
    if raised {
        2
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{regflow_compare_oracle, regflow_free};

    #[test]
    fn test_parse_edge_cases_follow_python() {
        let f = parse_plr_impl("//--- .text.k\x1f ---\n").unwrap();
        assert_eq!(f[0].name, "k");
        let f = parse_plr_impl("//--- .text.k ---\n# 0 // | #\n/*0000*/ EXIT ; // |\n").unwrap();
        assert!(f[0].rows_order.is_empty());
        assert!(parse_plr_impl("//--- .text.k ---\n/*10000000000000000*/ EXIT ;\n").is_err());
        assert!(parse_hex_impl("//--- .text.k ---\n/*10000000000000000*/ EXIT ; /* 0x0000000000007918 */\n").is_err());
        let f = parse_plr_impl("//--- .text.k ---\n/*00000000000000000010*/ EXIT ;\n").unwrap();
        assert_eq!(f[0].insts[0].0, 0x10);
    }

    #[test]
    fn test_non_ascii_text_reads_as_python_reads_a_str() {
        let head = format!("{:<30}// | # 01\n", "");
        let txt = format!(
            "//--- .text.ké ---\x0b{}{:<30}// |   :v\u{2028}{:<30}// |   :\u{85}",
            head, "\u{a0}/*0000*/ CALL `(ké) ;", "/*0010*/ EXIT ;"
        );
        let f = parse_plr_impl(&txt).unwrap();
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].name, "ké");
        assert_eq!(f[0].regs, vec!["R0", "R1"]);
        assert_eq!(f[0].insts[0], (0, "CALL `(ké)".as_bytes().to_vec()));
        assert_eq!(f[0].rows_map[&0], vec![0, 4 + 1]);
        assert_eq!(f[0].rows_map[&0x10], vec![0]);
        let (mut blob, mut chars) = (Vec::new(), 0u64);
        assert_eq!(put_text(&mut blob, &mut chars, "ké".as_bytes()), (0, 2));
        assert_eq!(put_text(&mut blob, &mut chars, b"R0"), (2, 2));
        assert!(parse_plr_impl("//--- .text.k ---\n// | # 0\u{b2}\n").is_err());
        assert!(parse_plr_impl("//--- .text.k ---\n// | \u{e9}GPR\n").is_err());
        assert!(parse_plr_impl("//--- .text.k ---\n// | \u{e9} GPR\n").is_ok());
    }

    #[test]
    fn test_parse_plr_and_labels() {
        let txt = concat!(
            "//--------------------- .text.kern --------------------------\n",
            "                                                            // |  GPR   | PRED |\n",
            "                                                            // | # 012  | # 0  |\n",
            "        /*0000*/                   MOV R2, 0x1 ;            // |     ^  |      |\n",
            "        /*0010*/                   @P0 BRA `(.L_x_0) ;      // |     :  |   v  |\n",
            ".L_x_0:\n",
            "        /*0020*/                   EXIT ;                   // |        |      |\n",
        );
        let funcs = parse_plr_impl(txt).unwrap();
        assert_eq!(funcs.len(), 1);
        let f = &funcs[0];
        assert_eq!(f.name, "kern");
        assert_eq!(f.regs, vec!["R0", "R1", "R2", "P0"]);
        assert_eq!(f.insts[1].1, b"@P0 BRA 0x20");
        assert_eq!(f.rows_map.get(&0x00).unwrap(), &vec![2 * 4 + 3]);
        assert_eq!(f.rows_map.get(&0x10).unwrap(), &vec![2 * 4 + 0, 3 * 4 + 1]);
        assert!(f.rows_map.get(&0x20).unwrap().is_empty());
    }

    #[test]
    fn test_parse_hex_duplicate_drop() {
        let txt = concat!(
            "//--------------------- .text.f1 --------------------------\n",
            "        /*0000*/  LDG.E R0, [R2.64] ;  /* 0x0000000402007981 */\n",
            "                                       /* 0x000ea8000c1e9900 */\n",
            "//--------------------- .text.dup --------------------------\n",
            "        /*0000*/  NOP ;                /* 0x0000000000007918 */\n",
            "                                       /* 0x000fc00000000000 */\n",
            "//--------------------- .text.dup --------------------------\n",
            "        /*0000*/  NOP ;                /* 0x0000000000007918 */\n",
            "                                       /* 0x000fc00000000000 */\n",
        );
        let funcs = parse_hex_impl(txt).unwrap();
        assert_eq!(funcs.len(), 1);
        assert_eq!(funcs[0].name, "f1");
        assert_eq!(funcs[0].entries, vec![(0, 0x0000000402007981, 0x000ea8000c1e9900)]);
    }

    #[test]
    fn test_parse_plr_raises_where_python_does() {
        let r = parse_plr_impl("//--- .text.k ---\n// | # 0 # 0 # 0 # 0 # 0\n");
        assert!(matches!(r, Err(why) if why == INDEX_ERROR));
    }

    fn compare(
        units: &[u64],
        li: &[Bits524],
        lo: &[Bits524],
        writes: &[Bits524],
        rows: &[(u64, Vec<u64>)],
    ) -> (i32, Vec<u64>) {
        let n = writes.len();
        let mut inp = vec![n as u64, units.len() as u64, rows.len() as u64, li.len() as u64, lo.len() as u64];
        inp.extend_from_slice(units);
        inp.extend((0..n as u64).map(|i| 16 * i));
        inp.extend(std::iter::repeat(0).take(n));
        for x in writes.iter().chain(li).chain(lo) {
            inp.extend_from_slice(&x.0);
        }
        inp.extend(rows.iter().map(|(a, _)| *a));
        let mut off = 0u64;
        inp.push(0);
        for (_a, marks) in rows {
            off += marks.len() as u64;
            inp.push(off);
        }
        for (_a, marks) in rows {
            inp.extend_from_slice(marks);
        }
        let (mut out_p, mut out_n, mut msg_p, mut msg_n) =
            (std::ptr::null_mut(), 0usize, std::ptr::null_mut(), 0usize);
        let rc = regflow_compare_oracle(inp.as_ptr(), inp.len(), &mut out_p, &mut out_n, &mut msg_p, &mut msg_n);
        let out = if out_n > 0 {
            unsafe { std::slice::from_raw_parts(out_p, out_n) }.to_vec()
        } else {
            Vec::new()
        };
        regflow_free(out_p, out_n, msg_p, msg_n);
        (rc, out)
    }

    #[test]
    fn test_compare_oracle() {
        let mut li = [Bits524::ZERO; 2];
        let mut lo = [Bits524::ZERO; 2];
        let mut w = [Bits524::ZERO; 2];
        w[0].set(2);
        lo[0].set(2);
        li[1].set(2);
        let (rc, out) = compare(&[2, 4], &li, &lo, &w, &[(0, vec![3, 4]), (0x10, vec![1])]);
        assert_eq!(rc, 0);
        assert_eq!(out[..7], [2, 3, 4, 2, 0, 2, 0]);
    }

    #[test]
    fn test_compare_answers_what_python_added_before_it_raised() {
        let z = [Bits524::ZERO; 2];
        let (rc, out) = compare(&[2], &z, &z, &z, &[(0, vec![0]), (0x10, vec![4])]);
        assert_eq!(rc, 2);
        assert_eq!(out[..7], [0, 2, 2, 0, 0, 2, 0]);
        let w = [Bits524::ZERO; 1];
        let (rc, out) = compare(&[], &[], &[], &w, &[]);
        assert_eq!((rc, out[..7].to_vec()), (0, vec![0, 0, 0, 0, 1, 0, 0]));
        assert_eq!(out[7], 0);
        let (rc, out) = compare(&[], &[], &[], &w, &[(0, vec![])]);
        assert_eq!((rc, out), (2, vec![0; 7]));
    }
}
