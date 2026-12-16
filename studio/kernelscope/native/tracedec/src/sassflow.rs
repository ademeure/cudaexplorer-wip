// Copyright (c) 2026 Aroun Demeure
//! Native `-plr` parser, reaching-definitions, backward liveness, and flow JSON byte-size
//! routines for KernelScope `sassflow.py`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

// ---- Byte-slice -plr parser ----------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsPlrMark {
    pub col: u32,
    pub kind: u8,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsPlrTableHeader {
    pub func_off: u32,
    pub func_len: u32,
    pub regs_off: u32,
    pub regs_len: u32,
    pub rows_off: u32,
    pub rows_len: u32,
    pub marks_off: u32,
    pub marks_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsPlrErrorHeader {
    pub func_off: u32,
    pub func_len: u32,
    pub msg_off: u32,
    pub msg_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsPlrStrSpan {
    pub off: u32,
    pub len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsPlrSummary {
    pub status: u32,
    pub tables_ptr: *const KsPlrTableHeader,
    pub tables_len: usize,
    pub errors_ptr: *const KsPlrErrorHeader,
    pub errors_len: usize,
    pub regs_ptr: *const KsPlrStrSpan,
    pub regs_len: usize,
    pub addrs_ptr: *const u64,
    pub addrs_len: usize,
    pub counts_ptr: *const u32,
    pub row_mark_offs_ptr: *const u32,
    pub row_mark_offs_len: usize,
    pub marks_ptr: *const KsPlrMark,
    pub marks_len: usize,
    pub arena_ptr: *const u8,
    pub arena_len: usize,
}

pub struct PlrHandle {
    _tables: Vec<KsPlrTableHeader>,
    _errors: Vec<KsPlrErrorHeader>,
    _regs: Vec<KsPlrStrSpan>,
    _addrs: Vec<u64>,
    _counts: Vec<u32>,
    _row_mark_offs: Vec<u32>,
    _marks: Vec<KsPlrMark>,
    _arena: Vec<u8>,
    pub summary: KsPlrSummary,
}

impl PlrHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _tables: Vec::new(),
            _errors: Vec::new(),
            _regs: Vec::new(),
            _addrs: Vec::new(),
            _counts: Vec::new(),
            _row_mark_offs: Vec::new(),
            _marks: Vec::new(),
            _arena: Vec::new(),
            summary: KsPlrSummary {
                status,
                tables_ptr: core::ptr::null(),
                tables_len: 0,
                errors_ptr: core::ptr::null(),
                errors_len: 0,
                regs_ptr: core::ptr::null(),
                regs_len: 0,
                addrs_ptr: core::ptr::null(),
                addrs_len: 0,
                counts_ptr: core::ptr::null(),
                row_mark_offs_ptr: core::ptr::null(),
                row_mark_offs_len: 0,
                marks_ptr: core::ptr::null(),
                marks_len: 0,
                arena_ptr: core::ptr::null(),
                arena_len: 0,
            },
        }
    }
}

fn push_arena(arena: &mut Vec<u8>, bytes: &[u8]) -> (u32, u32) {
    let off = arena.len() as u32;
    arena.extend_from_slice(bytes);
    (off, bytes.len() as u32)
}

fn py_repr_str(s: &[u8]) -> String {
    let text = String::from_utf8_lossy(s);
    let has_sq = text.contains('\'');
    let has_dq = text.contains('"');
    let quote = if has_sq && !has_dq { '"' } else { '\'' };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (c as u32) == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn trim_ascii(b: &[u8]) -> &[u8] {
    let s = b.iter().position(|c| !c.is_ascii_whitespace()).unwrap_or(b.len());
    let e = b[s..].iter().rposition(|c| !c.is_ascii_whitespace()).map(|i| s + i + 1).unwrap_or(s);
    &b[s..e]
}

fn rtrim_ascii(b: &[u8]) -> &[u8] {
    let e = b.iter().rposition(|c| !c.is_ascii_whitespace()).map(|i| i + 1).unwrap_or(0);
    &b[..e]
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn parse_section_name(code: &[u8]) -> Option<&[u8]> {
    // code is already trimmed; must start with ".section" followed by whitespace
    let rest = code.strip_prefix(b".section")?;
    if rest.is_empty() || !rest[0].is_ascii_whitespace() {
        return None;
    }
    let after = trim_ascii(rest);
    if after.is_empty() {
        return None;
    }
    let end = after
        .iter()
        .position(|&c| c == b',' || c.is_ascii_whitespace())
        .unwrap_or(after.len());
    if end == 0 {
        None
    } else {
        Some(&after[..end])
    }
}

fn group_prefix(name: &[u8]) -> Option<&'static str> {
    match name {
        b"GPR" => Some("R"),
        b"PRED" => Some("P"),
        b"UGPR" => Some("UR"),
        b"UPRED" => Some("UP"),
        _ => None,
    }
}

struct ParsedHeader {
    regs: Vec<String>,
    columns: Vec<(usize, u32)>, // (byte position in table slice, reg index)
    bars: Vec<usize>,
    noncols: Vec<Vec<usize>>,   // per (a, b) cell, positions that are not register columns
    reach: usize,
}

fn collect_bars(row: &[u8]) -> Vec<usize> {
    row.iter().enumerate().filter_map(|(i, &b)| if b == b'|' { Some(i) } else { None }).collect()
}

fn parse_plr_header(name_row: &[u8], digit_rows: &[&[u8]]) -> Result<ParsedHeader, String> {
    let bars = collect_bars(name_row);
    if bars.len() < 2 {
        let prefix = &name_row[..name_row.len().min(80)];
        return Err(format!("mark-table name row has no group cells: {}", py_repr_str(prefix)));
    }
    for &dr in digit_rows {
        if collect_bars(dr) != bars {
            let p1 = &name_row[..name_row.len().min(60)];
            let p2 = &dr[..dr.len().min(60)];
            return Err(format!(
                "mark-table header rows misaligned: {} vs {}",
                py_repr_str(p1),
                py_repr_str(p2)
            ));
        }
    }
    let mut regs = Vec::new();
    let mut columns = Vec::new();
    let mut colset = HashSet::new();
    let mut digits_buf = Vec::with_capacity(digit_rows.len());
    for w in bars.windows(2) {
        let (a, b) = (w[0], w[1]);
        let name = trim_ascii(&name_row[a + 1..b]);
        if name.is_empty() {
            continue;
        }
        let prefix = match group_prefix(name) {
            Some(p) => p,
            None => return Err(format!("unknown register group {}", py_repr_str(name))),
        };
        for p in (a + 1)..b {
            digits_buf.clear();
            for &dr in digit_rows {
                let ch = if p < dr.len() { dr[p] } else { b' ' };
                if ch != b' ' {
                    digits_buf.push(ch);
                }
            }
            if !digits_buf.is_empty() && digits_buf.iter().all(|c| c.is_ascii_digit()) {
                let mut val: u32 = 0;
                for &d in &digits_buf {
                    val = val.saturating_mul(10).saturating_add((d - b'0') as u32);
                }
                let idx = regs.len() as u32;
                columns.push((p, idx));
                colset.insert(p);
                regs.push(format!("{prefix}{val}"));
            } else if digits_buf.is_empty() || digits_buf.as_slice() == b"#" {
                // count / blank column
            } else {
                return Err(format!(
                    "unparseable header column {} at {p}",
                    py_repr_str(&digits_buf)
                ));
            }
        }
    }
    if regs.is_empty() {
        return Err("mark-table header defines no register columns".to_string());
    }
    let mut noncols = Vec::with_capacity(bars.len().saturating_sub(1));
    for w in bars.windows(2) {
        let (a, b) = (w[0], w[1]);
        let nc: Vec<usize> = ((a + 1)..b).filter(|p| !colset.contains(p)).collect();
        noncols.push(nc);
    }
    let max_col = columns.iter().map(|&(p, _)| p).max().unwrap_or(0);
    let max_bar = *bars.last().unwrap_or(&0);
    let reach = max_col.max(max_bar);
    Ok(ParsedHeader { regs, columns, bars, noncols, reach })
}

fn parse_plr_row(
    table: &[u8],
    hdr: &ParsedHeader,
    marks_out: &mut Vec<KsPlrMark>,
) -> Result<(u32, u32), String> {
    let n_marks_before = marks_out.len();
    if table.len() > hdr.reach {
        let bar_cnt = table.iter().filter(|&&c| c == b'|').count();
        if bar_cnt != hdr.bars.len() || hdr.bars.iter().any(|&b| table[b] != b'|') {
            let pref = &table[..table.len().min(80)];
            return Err(format!("mark row misaligned with header: {}", py_repr_str(pref)));
        }
        for &(p, ci) in &hdr.columns {
            let c = table[p];
            if c == b' ' {
                continue;
            }
            if !matches!(c, b'^' | b'v' | b'x' | b':') {
                let pref = &table[..table.len().min(80)];
                return Err(format!(
                    "unknown mark {} at column {p} in {}",
                    py_repr_str(&[c]),
                    py_repr_str(pref)
                ));
            }
            marks_out.push(KsPlrMark { col: ci, kind: c, _pad: [0; 3] });
        }
    } else {
        if collect_bars(table) != hdr.bars {
            let pref = &table[..table.len().min(80)];
            return Err(format!("mark row misaligned with header: {}", py_repr_str(pref)));
        }
        for &(p, ci) in &hdr.columns {
            let c = if p < table.len() { table[p] } else { b' ' };
            if c == b' ' {
                continue;
            }
            if !matches!(c, b'^' | b'v' | b'x' | b':') {
                let pref = &table[..table.len().min(80)];
                return Err(format!(
                    "unknown mark {} at column {p} in {}",
                    py_repr_str(&[c]),
                    py_repr_str(pref)
                ));
            }
            marks_out.push(KsPlrMark { col: ci, kind: c, _pad: [0; 3] });
        }
    }

    let mut total: u32 = 0;
    let mut cell_buf = [0u8; 32];
    let mut overflow_buf = Vec::new();
    for nc in &hdr.noncols {
        let mut n = 0usize;
        overflow_buf.clear();
        for &p in nc {
            if p >= table.len() {
                break;
            }
            let c = table[p];
            if n < cell_buf.len() && overflow_buf.is_empty() {
                cell_buf[n] = c;
                n += 1;
            } else {
                if overflow_buf.is_empty() {
                    overflow_buf.extend_from_slice(&cell_buf[..n]);
                }
                overflow_buf.push(c);
            }
        }
        let slice = if overflow_buf.is_empty() { &cell_buf[..n] } else { &overflow_buf[..] };
        let resid = trim_ascii(slice);
        if !resid.is_empty() {
            if !resid.iter().all(|c| c.is_ascii_digit()) {
                let pref = &table[..table.len().min(80)];
                return Err(format!(
                    "unparseable count cell {} in {}",
                    py_repr_str(resid),
                    py_repr_str(pref)
                ));
            }
            let mut val: u32 = 0;
            for &d in resid {
                val = val.saturating_mul(10).saturating_add((d - b'0') as u32);
            }
            total = total.saturating_add(val);
        }
    }

    let n_marks = (marks_out.len() - n_marks_before) as u32;
    if total != n_marks {
        let pref = &table[..table.len().min(80)];
        return Err(format!(
            "count column {total} != {n_marks} marked columns in {}",
            py_repr_str(pref)
        ));
    }
    Ok((n_marks, total))
}

fn parse_hex_addr(s: &[u8]) -> Option<u64> {
    let t = trim_ascii(s);
    if t.is_empty() {
        return None;
    }
    let t = t.strip_prefix(b"0x").or_else(|| t.strip_prefix(b"0X")).unwrap_or(t);
    if t.is_empty() || !t.iter().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let st = core::str::from_utf8(t).ok()?;
    u64::from_str_radix(st, 16).ok()
}

pub fn parse_plr_bytes<'a>(text: &'a [u8]) -> PlrHandle {
    let mut tables: Vec<KsPlrTableHeader> = Vec::new();
    let mut errors: Vec<KsPlrErrorHeader> = Vec::new();
    let mut regs_spans: Vec<KsPlrStrSpan> = Vec::new();
    let mut addrs: Vec<u64> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    let mut row_mark_offs: Vec<u32> = Vec::new();
    let mut marks: Vec<KsPlrMark> = Vec::new();
    let mut arena: Vec<u8> = Vec::new();

    let mut cur_func: Option<&'a [u8]> = None;
    let mut header_rows: Option<Vec<&'a [u8]>> = None;
    let mut parsed_header: Option<ParsedHeader> = None;
    let mut failed = false;
    let mut errored_funcs: HashSet<&'a [u8]> = HashSet::new();

    // Per-section staging for rows/marks before committing on section finish
    let mut sec_addrs: Vec<u64> = Vec::new();
    let mut sec_counts: Vec<u32> = Vec::new();
    let mut sec_row_mark_offs: Vec<u32> = Vec::new();
    let mut sec_marks: Vec<KsPlrMark> = Vec::new();
    let mut sec_seen_addrs: HashSet<u64> = HashSet::new();

    fn finish_section<'a>(
        cur_func: Option<&'a [u8]>,
        failed: bool,
        parsed_header: &mut Option<ParsedHeader>,
        sec_addrs: &mut Vec<u64>,
        sec_counts: &mut Vec<u32>,
        sec_row_mark_offs: &mut Vec<u32>,
        sec_marks: &mut Vec<KsPlrMark>,
        sec_seen_addrs: &mut HashSet<u64>,
        tables: &mut Vec<KsPlrTableHeader>,
        errors: &mut Vec<KsPlrErrorHeader>,
        errored_funcs: &mut HashSet<&'a [u8]>,
        regs_spans: &mut Vec<KsPlrStrSpan>,
        addrs: &mut Vec<u64>,
        counts: &mut Vec<u32>,
        row_mark_offs: &mut Vec<u32>,
        marks: &mut Vec<KsPlrMark>,
        arena: &mut Vec<u8>,
    ) {
        if let Some(f) = cur_func {
            if !failed {
                if let Some(hdr) = parsed_header.take() {
                    let (func_off, func_len) = push_arena(arena, f);
                    let regs_off = regs_spans.len() as u32;
                    for r in &hdr.regs {
                        let (ro, rl) = push_arena(arena, r.as_bytes());
                        regs_spans.push(KsPlrStrSpan { off: ro, len: rl });
                    }
                    let regs_len = hdr.regs.len() as u32;
                    let rows_off = addrs.len() as u32;
                    let rows_len = sec_addrs.len() as u32;
                    addrs.extend_from_slice(sec_addrs);
                    counts.extend_from_slice(sec_counts);
                    let marks_off = marks.len() as u32;
                    let marks_len = sec_marks.len() as u32;
                    let rmo_base = row_mark_offs.len();
                    row_mark_offs.extend_from_slice(sec_row_mark_offs);
                    row_mark_offs.push(marks_len);
                    let _ = rmo_base;
                    marks.extend_from_slice(sec_marks);
                    tables.push(KsPlrTableHeader {
                        func_off,
                        func_len,
                        regs_off,
                        regs_len,
                        rows_off,
                        rows_len,
                        marks_off,
                        marks_len,
                    });
                } else if !errored_funcs.contains(f) {
                    let (fo, fl) = push_arena(arena, f);
                    let (mo, ml) = push_arena(arena, b"no -plr mark table found for section");
                    errors.push(KsPlrErrorHeader { func_off: fo, func_len: fl, msg_off: mo, msg_len: ml });
                    errored_funcs.insert(f);
                }
            }
        }
        sec_addrs.clear();
        sec_counts.clear();
        sec_row_mark_offs.clear();
        sec_marks.clear();
        sec_seen_addrs.clear();
        *parsed_header = None;
    }

    // Split lines matching Python's splitlines() for \n, \r\n, \r
    let mut i = 0usize;
    while i < text.len() {
        let start = i;
        while i < text.len() && text[i] != b'\n' && text[i] != b'\r' {
            i += 1;
        }
        let raw = &text[start..i];
        if i < text.len() {
            if text[i] == b'\r' && i + 1 < text.len() && text[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
        }

        let (code_raw, mut table_opt) = match find_bytes(raw, b"// ") {
            Some(p) => (&raw[..p], Some(rtrim_ascii(&raw[p + 3..]))),
            None => (raw, None),
        };
        let code = trim_ascii(code_raw);
        if let Some(t) = table_opt {
            if !t.starts_with(b"|") && !t.starts_with(b"+") {
                table_opt = None;
            }
        }

        if code.starts_with(b".section") {
            if let Some(name) = parse_section_name(code) {
                finish_section(
                    cur_func,
                    failed,
                    &mut parsed_header,
                    &mut sec_addrs,
                    &mut sec_counts,
                    &mut sec_row_mark_offs,
                    &mut sec_marks,
                    &mut sec_seen_addrs,
                    &mut tables,
                    &mut errors,
                    &mut errored_funcs,
                    &mut regs_spans,
                    &mut addrs,
                    &mut counts,
                    &mut row_mark_offs,
                    &mut marks,
                    &mut arena,
                );
                if let Some(fn_name) = name.strip_prefix(b".text.") {
                    cur_func = Some(fn_name);
                    header_rows = None;
                    failed = false;
                } else {
                    cur_func = None;
                }
                continue;
            }
        }

        let Some(f) = cur_func else { continue };
        if failed {
            continue;
        }
        let Some(table) = table_opt else { continue };

        if parsed_header.is_none() {
            if table.starts_with(b"+") {
                if header_rows.is_none() {
                    header_rows = Some(Vec::new());
                } else if let Some(ref hrs) = header_rows {
                    if !hrs.is_empty() {
                        match parse_plr_header(hrs[0], &hrs[1..]) {
                            Ok(hdr) => {
                                parsed_header = Some(hdr);
                            }
                            Err(msg) => {
                                let (fo, fl) = push_arena(&mut arena, f);
                                let (mo, ml) = push_arena(&mut arena, msg.as_bytes());
                                errors.push(KsPlrErrorHeader {
                                    func_off: fo,
                                    func_len: fl,
                                    msg_off: mo,
                                    msg_len: ml,
                                });
                                errored_funcs.insert(f);
                                failed = true;
                            }
                        }
                    }
                }
                continue;
            }
            if let Some(ref mut hrs) = header_rows {
                hrs.push(table);
            }
            continue;
        }

        if table.starts_with(b"+") {
            continue;
        }
        if let Some(after_open) = code.strip_prefix(b"/*") {
            if let Some(close_rel) = find_bytes(after_open, b"*/") {
                let addr_slice = &after_open[..close_rel];
                let Some(addr) = parse_hex_addr(addr_slice) else { continue };
                let after_close = trim_ascii(&after_open[close_rel + 2..]);
                if after_close.is_empty() {
                    continue;
                }
                let hdr = parsed_header.as_ref().unwrap();
                let mark_start = sec_marks.len() as u32;
                match parse_plr_row(table, hdr, &mut sec_marks) {
                    Ok((_n_marks, total)) => {
                        if !sec_seen_addrs.insert(addr) {
                            let msg = format!("duplicate -plr row for addr {addr:#x}");
                            let (fo, fl) = push_arena(&mut arena, f);
                            let (mo, ml) = push_arena(&mut arena, msg.as_bytes());
                            errors.push(KsPlrErrorHeader {
                                func_off: fo,
                                func_len: fl,
                                msg_off: mo,
                                msg_len: ml,
                            });
                            errored_funcs.insert(f);
                            failed = true;
                            sec_marks.truncate(mark_start as usize);
                        } else {
                            sec_addrs.push(addr);
                            sec_counts.push(total);
                            sec_row_mark_offs.push(mark_start);
                        }
                    }
                    Err(msg) => {
                        let (fo, fl) = push_arena(&mut arena, f);
                        let (mo, ml) = push_arena(&mut arena, msg.as_bytes());
                        errors.push(KsPlrErrorHeader {
                            func_off: fo,
                            func_len: fl,
                            msg_off: mo,
                            msg_len: ml,
                        });
                        errored_funcs.insert(f);
                        failed = true;
                        sec_marks.truncate(mark_start as usize);
                    }
                }
            }
        }
    }

    finish_section(
        cur_func,
        failed,
        &mut parsed_header,
        &mut sec_addrs,
        &mut sec_counts,
        &mut sec_row_mark_offs,
        &mut sec_marks,
        &mut sec_seen_addrs,
        &mut tables,
        &mut errors,
        &mut errored_funcs,
        &mut regs_spans,
        &mut addrs,
        &mut counts,
        &mut row_mark_offs,
        &mut marks,
        &mut arena,
    );

    let mut h = PlrHandle {
        _tables: tables,
        _errors: errors,
        _regs: regs_spans,
        _addrs: addrs,
        _counts: counts,
        _row_mark_offs: row_mark_offs,
        _marks: marks,
        _arena: arena,
        summary: KsPlrSummary {
            status: 0,
            tables_ptr: core::ptr::null(),
            tables_len: 0,
            errors_ptr: core::ptr::null(),
            errors_len: 0,
            regs_ptr: core::ptr::null(),
            regs_len: 0,
            addrs_ptr: core::ptr::null(),
            addrs_len: 0,
            counts_ptr: core::ptr::null(),
            row_mark_offs_ptr: core::ptr::null(),
            row_mark_offs_len: 0,
            marks_ptr: core::ptr::null(),
            marks_len: 0,
            arena_ptr: core::ptr::null(),
            arena_len: 0,
        },
    };
    h.summary.tables_ptr = h._tables.as_ptr();
    h.summary.tables_len = h._tables.len();
    h.summary.errors_ptr = h._errors.as_ptr();
    h.summary.errors_len = h._errors.len();
    h.summary.regs_ptr = h._regs.as_ptr();
    h.summary.regs_len = h._regs.len();
    h.summary.addrs_ptr = h._addrs.as_ptr();
    h.summary.addrs_len = h._addrs.len();
    h.summary.counts_ptr = h._counts.as_ptr();
    h.summary.row_mark_offs_ptr = h._row_mark_offs.as_ptr();
    h.summary.row_mark_offs_len = h._row_mark_offs.len();
    h.summary.marks_ptr = h._marks.as_ptr();
    h.summary.marks_len = h._marks.len();
    h.summary.arena_ptr = h._arena.as_ptr();
    h.summary.arena_len = h._arena.len();
    h
}

// ---- Reaching definitions + Backward liveness + Live intervals + JSON budget ---------------

/// Small bitset: stack `[u64; 8]` for <= 512 registers, heap fallback beyond 512.
#[derive(Clone, PartialEq, Eq)]
enum RegBits {
    Stack([u64; 8]),
    Heap(Vec<u64>),
}

impl RegBits {
    fn new(n_regs: usize) -> Self {
        if n_regs <= 512 {
            Self::Stack([0u64; 8])
        } else {
            Self::Heap(vec![0u64; (n_regs + 63) / 64])
        }
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Stack(a) => a,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Stack(a) => a,
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn set(&mut self, r: usize) {
        self.words_mut()[r >> 6] |= 1u64 << (r & 63);
    }

    #[inline]
    fn clear(&mut self, r: usize) {
        self.words_mut()[r >> 6] &= !(1u64 << (r & 63));
    }

    #[inline]
    fn contains(&self, r: usize) -> bool {
        (self.words()[r >> 6] >> (r & 63)) & 1 != 0
    }

    #[inline]
    fn union_with(&mut self, other: &Self) {
        for (a, &b) in self.words_mut().iter_mut().zip(other.words().iter()) {
            *a |= b;
        }
    }

    #[inline]
    fn assign_transfer(&mut self, out: &Self, kill: &Self, gen: &Self) {
        let dw = self.words_mut();
        let ow = out.words();
        let kw = kill.words();
        let gw = gen.words();
        for i in 0..dw.len() {
            dw[i] = (ow[i] & !kw[i]) | gw[i];
        }
    }

    #[inline]
    fn copy_from(&mut self, other: &Self) {
        self.words_mut().copy_from_slice(other.words());
    }

    #[inline]
    fn zero(&mut self) {
        self.words_mut().fill(0);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsRawDep {
    pub use_row: u32,
    pub def_row: u32,
    pub reg: u32,
    pub xcall: u8,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsNoDef {
    pub row: u32,
    pub reg: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsCnEx {
    pub row: u32,
    pub reg: u32,
    pub side: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsSuspEx {
    pub row: u32,
    pub reg: u32,
    pub read_row: u32,
    pub confirmed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsFlowSummary {
    pub status: u32, // 0 = ok, 1 = bad args, 2 = reaching-defs no fixpoint, 3 = liveness no fixpoint
    pub cn: u64,
    pub occ: u64,
    pub susp: u64,
    pub confirmed: u64,
    pub raw_deps_ptr: *const KsRawDep,
    pub raw_deps_len: usize,
    pub no_def_ptr: *const KsNoDef,
    pub no_def_len: usize,
    pub cn_ex_ptr: *const KsCnEx,
    pub cn_ex_len: usize,
    pub susp_ex_ptr: *const KsSuspEx,
    pub susp_ex_len: usize,
}

pub struct FlowHandle {
    _raw_deps: Vec<KsRawDep>,
    _no_def: Vec<KsNoDef>,
    _cn_ex: Vec<KsCnEx>,
    _susp_ex: Vec<KsSuspEx>,
    pub summary: KsFlowSummary,
}

impl FlowHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _raw_deps: Vec::new(),
            _no_def: Vec::new(),
            _cn_ex: Vec::new(),
            _susp_ex: Vec::new(),
            summary: KsFlowSummary {
                status,
                cn: 0,
                occ: 0,
                susp: 0,
                confirmed: 0,
                raw_deps_ptr: core::ptr::null(),
                raw_deps_len: 0,
                no_def_ptr: core::ptr::null(),
                no_def_len: 0,
                cn_ex_ptr: core::ptr::null(),
                cn_ex_len: 0,
                susp_ex_ptr: core::ptr::null(),
                susp_ex_len: 0,
            },
        }
    }
}

fn build_cfg_adj(nb: usize, edge_u: &[u32], edge_v: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut pred_cnt = vec![0u32; nb];
    let mut succ_cnt = vec![0u32; nb];
    for (&u, &v) in edge_u.iter().zip(edge_v.iter()) {
        if (u as usize) < nb && (v as usize) < nb {
            succ_cnt[u as usize] += 1;
            pred_cnt[v as usize] += 1;
        }
    }
    let mut pred_offs = vec![0u32; nb + 1];
    let mut succ_offs = vec![0u32; nb + 1];
    for b in 0..nb {
        pred_offs[b + 1] = pred_offs[b] + pred_cnt[b];
        succ_offs[b + 1] = succ_offs[b] + succ_cnt[b];
    }
    let mut preds = vec![0u32; pred_offs[nb] as usize];
    let mut succs = vec![0u32; succ_offs[nb] as usize];
    let mut p_cur = pred_offs[..nb].to_vec();
    let mut s_cur = succ_offs[..nb].to_vec();
    for (&u, &v) in edge_u.iter().zip(edge_v.iter()) {
        if (u as usize) < nb && (v as usize) < nb {
            preds[p_cur[v as usize] as usize] = u;
            p_cur[v as usize] += 1;
            succs[s_cur[u as usize] as usize] = v;
            s_cur[u as usize] += 1;
        }
    }
    (pred_offs, preds, succ_offs, succs)
}

pub fn compute_reaching_defs(
    n: usize,
    nb: usize,
    block_starts: &[u32],
    block_ends: &[u32],
    pred_offs: &[u32],
    preds: &[u32],
    succ_offs: &[u32],
    succs: &[u32],
    reads_off: &[u32],
    reads_reg: &[u32],
    writes_off: &[u32],
    writes_reg: &[u32],
    predicated: &[u8],
    is_call: &[u8],
) -> Result<(Vec<KsRawDep>, Vec<KsNoDef>), u32> {
    let mut by_reg: HashMap<u32, Vec<u32>> = HashMap::new();
    for i in 0..n {
        if is_call[i] == 0 {
            let ws = &writes_reg[writes_off[i] as usize..writes_off[i + 1] as usize];
            for &r in ws {
                by_reg.entry(r).or_default().push(i as u32);
            }
        }
    }
    let mut regs_sorted: Vec<u32> = by_reg.keys().copied().collect();
    regs_sorted.sort_unstable();

    let n_active_regs = regs_sorted.len();
    let mut reg_to_dense: HashMap<u32, usize> = HashMap::with_capacity(n_active_regs);
    let mut def_row: Vec<u32> = Vec::new();
    let mut reg_lo: Vec<usize> = Vec::with_capacity(n_active_regs);
    let mut reg_hi: Vec<usize> = Vec::with_capacity(n_active_regs);
    for (dense_r, &r) in regs_sorted.iter().enumerate() {
        reg_to_dense.insert(r, dense_r);
        let lo = def_row.len();
        reg_lo.push(lo);
        def_row.extend_from_slice(&by_reg[&r]);
        reg_hi.push(def_row.len());
    }
    let n_defs = def_row.len();

    // Map each write (row i, write slot idx) -> bit index
    let mut write_bits: Vec<u32> = vec![0; writes_reg.len()];
    {
        let mut cursor = reg_lo.clone();
        for i in 0..n {
            if is_call[i] == 0 {
                let s = writes_off[i] as usize;
                let e = writes_off[i + 1] as usize;
                for k in s..e {
                    let dr = reg_to_dense[&writes_reg[k]];
                    write_bits[k] = cursor[dr] as u32;
                    cursor[dr] += 1;
                }
            }
        }
    }

    // Per-block affine summaries:
    // a, e, f are per-active-register booleans; b_defs and h_defs are sparse def bit indices.
    struct BlockSummary {
        a: RegBits,
        e: RegBits,
        f: RegBits,
        b_defs: Vec<u32>,
        h_defs: Vec<u32>,
    }

    let words = (n_defs + 63) / 64;
    let mut summaries = Vec::with_capacity(nb);
    let mut tmp_b = vec![0u64; words];
    let mut tmp_h = vec![0u64; words];

    let clear_reg_bits = |bits: &mut [u64], lo: usize, hi: usize| {
        if lo >= hi {
            return;
        }
        let w0 = lo >> 6;
        let w1 = (hi - 1) >> 6;
        let m0 = !0u64 << (lo & 63);
        let m1 = !0u64 >> ((64 - (hi & 63)) & 63);
        if w0 == w1 {
            bits[w0] &= !(m0 & m1);
        } else {
            bits[w0] &= !m0;
            for w in (w0 + 1)..w1 {
                bits[w] = 0;
            }
            bits[w1] &= !m1;
        }
    };

    for b in 0..nb {
        let mut a = RegBits::new(n_active_regs);
        let mut e = RegBits::new(n_active_regs);
        let f = RegBits::new(n_active_regs);
        for dr in 0..n_active_regs {
            a.set(dr);
            e.set(dr);
        }
        let mut f_mut = f;
        // Track touched registers for fast extraction of sparse b_defs/h_defs
        let s_row = block_starts[b] as usize;
        let e_row = block_ends[b] as usize;
        let mut touched_words = Vec::new();
        for i in s_row..e_row {
            if is_call[i] != 0 {
                f_mut.union_with(&a);
                a.zero();
                for &w in &touched_words {
                    if tmp_b[w] != 0 {
                        tmp_h[w] |= tmp_b[w];
                        tmp_b[w] = 0;
                    }
                }
                continue;
            }
            let ws_s = writes_off[i] as usize;
            let ws_e = writes_off[i + 1] as usize;
            for k in ws_s..ws_e {
                let dr = reg_to_dense[&writes_reg[k]];
                let bit = write_bits[k] as usize;
                let w = bit >> 6;
                if predicated[i] == 0 {
                    a.clear(dr);
                    e.clear(dr);
                    f_mut.clear(dr);
                    clear_reg_bits(&mut tmp_b, reg_lo[dr], reg_hi[dr]);
                    clear_reg_bits(&mut tmp_h, reg_lo[dr], reg_hi[dr]);
                }
                if tmp_b[w] == 0 && tmp_h[w] == 0 {
                    touched_words.push(w);
                }
                tmp_b[w] |= 1u64 << (bit & 63);
            }
        }
        touched_words.sort_unstable();
        touched_words.dedup();
        let mut b_defs = Vec::new();
        let mut h_defs = Vec::new();
        for w in touched_words {
            let mut vb = tmp_b[w];
            tmp_b[w] = 0;
            while vb != 0 {
                let tz = vb.trailing_zeros() as usize;
                b_defs.push(((w << 6) + tz) as u32);
                vb &= vb - 1;
            }
            let mut vh = tmp_h[w];
            tmp_h[w] = 0;
            while vh != 0 {
                let tz = vh.trailing_zeros() as usize;
                h_defs.push(((w << 6) + tz) as u32);
                vh &= vh - 1;
            }
        }
        summaries.push(BlockSummary { a, e, f: f_mut, b_defs, h_defs });
    }

    // Build per-block full-width word masks a_words, e_words, f_words only if small, OR apply per-reg
    // Directly applying per active register slice [lo..hi) is fast and avoids storing nb * words masks!
    let mut in_p = vec![0u64; nb * words];
    let mut in_t = vec![0u64; nb * words];
    let mut out_p = vec![0u64; nb * words];
    let mut out_t = vec![0u64; nb * words];

    if words > 0 {
        let mut work: std::collections::VecDeque<usize> = (0..nb).collect();
        let mut in_work = vec![true; nb];
        let mut p_cur = vec![0u64; words];
        let mut t_cur = vec![0u64; words];
        let mut new_p = vec![0u64; words];
        let mut new_t = vec![0u64; words];
        let max_passes = nb * (2 * n + 4) + 1024;
        let mut passes = 0usize;

        while let Some(b) = work.pop_front() {
            passes += 1;
            if passes > max_passes {
                return Err(2);
            }
            in_work[b] = false;
            p_cur.fill(0);
            t_cur.fill(0);
            let ps = pred_offs[b] as usize;
            let pe = pred_offs[b + 1] as usize;
            for &q in &preds[ps..pe] {
                let q_off = (q as usize) * words;
                for w in 0..words {
                    p_cur[w] |= out_p[q_off + w];
                    t_cur[w] |= out_t[q_off + w];
                }
            }
            let b_off = b * words;
            in_p[b_off..b_off + words].copy_from_slice(&p_cur);
            in_t[b_off..b_off + words].copy_from_slice(&t_cur);

            let sm = &summaries[b];
            new_p.fill(0);
            new_t.fill(0);
            for dr in 0..n_active_regs {
                let lo = reg_lo[dr];
                let hi = reg_hi[dr];
                let keep_a = sm.a.contains(dr);
                let keep_e = sm.e.contains(dr);
                let move_f = sm.f.contains(dr);
                if !(keep_a || keep_e || move_f) {
                    continue;
                }
                let w0 = lo >> 6;
                let w1 = (hi - 1) >> 6;
                let m0 = !0u64 << (lo & 63);
                let m1 = !0u64 >> ((64 - (hi & 63)) & 63);
                for w in w0..=w1 {
                    let mut mask = !0u64;
                    if w == w0 {
                        mask &= m0;
                    }
                    if w == w1 {
                        mask &= m1;
                    }
                    if keep_a {
                        new_p[w] |= p_cur[w] & mask;
                    }
                    if keep_e {
                        new_t[w] |= t_cur[w] & mask;
                    }
                    if move_f {
                        new_t[w] |= p_cur[w] & mask;
                    }
                }
            }
            for &bit in &sm.b_defs {
                new_p[(bit as usize) >> 6] |= 1u64 << (bit & 63);
            }
            for &bit in &sm.h_defs {
                new_t[(bit as usize) >> 6] |= 1u64 << (bit & 63);
            }

            if new_p[..] != out_p[b_off..b_off + words] || new_t[..] != out_t[b_off..b_off + words] {
                out_p[b_off..b_off + words].copy_from_slice(&new_p);
                out_t[b_off..b_off + words].copy_from_slice(&new_t);
                let ss = succ_offs[b] as usize;
                let se = succ_offs[b + 1] as usize;
                for &sb in &succs[ss..se] {
                    let sbi = sb as usize;
                    if !in_work[sbi] {
                        work.push_back(sbi);
                        in_work[sbi] = true;
                    }
                }
            }
        }
    }

    let mut raw_deps: Vec<KsRawDep> = Vec::new();
    let mut no_def: Vec<KsNoDef> = Vec::new();
    let mut p_cur = vec![0u64; words];
    let mut t_cur = vec![0u64; words];

    let extract_bits = |bits: &[u64], lo: usize, hi: usize, out: &mut Vec<u32>| {
        out.clear();
        if lo >= hi {
            return;
        }
        let w0 = lo >> 6;
        let w1 = (hi - 1) >> 6;
        let m0 = !0u64 << (lo & 63);
        let m1 = !0u64 >> ((64 - (hi & 63)) & 63);
        for w in w0..=w1 {
            let mut v = bits[w];
            if w == w0 {
                v &= m0;
            }
            if w == w1 {
                v &= m1;
            }
            while v != 0 {
                let tz = v.trailing_zeros() as usize;
                let bit = (w << 6) + tz;
                out.push(def_row[bit]);
                v &= v - 1;
            }
        }
    };

    let mut defs_p = Vec::new();
    let mut defs_t = Vec::new();

    for b in 0..nb {
        let b_off = b * words;
        if words > 0 {
            p_cur.copy_from_slice(&in_p[b_off..b_off + words]);
            t_cur.copy_from_slice(&in_t[b_off..b_off + words]);
        }
        let s_row = block_starts[b] as usize;
        let e_row = block_ends[b] as usize;
        for i in s_row..e_row {
            let rs_s = reads_off[i] as usize;
            let rs_e = reads_off[i + 1] as usize;
            let row_start_len = raw_deps.len();
            for &r in &reads_reg[rs_s..rs_e] {
                let Some(&dr) = reg_to_dense.get(&r) else {
                    no_def.push(KsNoDef { row: i as u32, reg: r });
                    continue;
                };
                let lo = reg_lo[dr];
                let hi = reg_hi[dr];
                extract_bits(&p_cur, lo, hi, &mut defs_p);
                extract_bits(&t_cur, lo, hi, &mut defs_t);
                if defs_p.is_empty() && defs_t.is_empty() {
                    no_def.push(KsNoDef { row: i as u32, reg: r });
                    continue;
                }
                for &d in &defs_p {
                    raw_deps.push(KsRawDep { use_row: i as u32, def_row: d, reg: r, xcall: 0, _pad: [0; 3] });
                }
                for &d in &defs_t {
                    raw_deps.push(KsRawDep { use_row: i as u32, def_row: d, reg: r, xcall: 1, _pad: [0; 3] });
                }
            }
            // Deduplicate per-row (def_row, reg) merging xcall flags
            if raw_deps.len() > row_start_len + 1 {
                raw_deps[row_start_len..].sort_unstable_by(|a, b| {
                    (a.use_row, a.def_row, a.reg, a.xcall).cmp(&(b.use_row, b.def_row, b.reg, b.xcall))
                });
                let mut write_idx = row_start_len;
                for read_idx in (row_start_len + 1)..raw_deps.len() {
                    let cur = raw_deps[read_idx];
                    if cur.use_row == raw_deps[write_idx].use_row
                        && cur.def_row == raw_deps[write_idx].def_row
                        && cur.reg == raw_deps[write_idx].reg
                    {
                        raw_deps[write_idx].xcall |= cur.xcall;
                    } else {
                        write_idx += 1;
                        raw_deps[write_idx] = cur;
                    }
                }
                raw_deps.truncate(write_idx + 1);
            }

            if is_call[i] != 0 {
                for w in 0..words {
                    t_cur[w] |= p_cur[w];
                    p_cur[w] = 0;
                }
                continue;
            }
            let ws_s = writes_off[i] as usize;
            let ws_e = writes_off[i + 1] as usize;
            for k in ws_s..ws_e {
                let dr = reg_to_dense[&writes_reg[k]];
                let bit = write_bits[k] as usize;
                if predicated[i] != 0 {
                    p_cur[bit >> 6] |= 1u64 << (bit & 63);
                } else {
                    clear_reg_bits(&mut p_cur, reg_lo[dr], reg_hi[dr]);
                    clear_reg_bits(&mut t_cur, reg_lo[dr], reg_hi[dr]);
                    p_cur[bit >> 6] |= 1u64 << (bit & 63);
                }
            }
        }
    }

    // Blocks may not be sorted by row index in arbitrary synthetic CFGs, so sort final edges
    raw_deps.sort_unstable_by(|a, b| (a.use_row, a.def_row, a.reg).cmp(&(b.use_row, b.def_row, b.reg)));
    Ok((raw_deps, no_def))
}

pub fn compute_liveness_check(
    n: usize,
    nb: usize,
    n_regs: usize,
    block_starts: &[u32],
    block_ends: &[u32],
    block_of: &[u32],
    succ_offs: &[u32],
    succs: &[u32],
    reads_off: &[u32],
    reads_reg: &[u32],
    writes_off: &[u32],
    writes_reg: &[u32],
    predicated: &[u8],
    unmarked: &[u8],
    mark_row_off: &[u32],
    mark_reg: &[u32],
    mark_kind: &[u8], // 0: '^', 1: 'v', 2: 'x', 3: ':'
) -> Result<(u64, Vec<KsCnEx>, u64, u64, Vec<KsSuspEx>, u64), u32> {
    // Precompute affine block transfer (kill, gen): transfer(out) = (out & !kill) | gen
    let mut b_kill = vec![RegBits::new(n_regs); nb];
    let mut b_gen = vec![RegBits::new(n_regs); nb];
    for b in 0..nb {
        let s = block_starts[b] as usize;
        let e = block_ends[b] as usize;
        let kill = &mut b_kill[b];
        let gen = &mut b_gen[b];
        for i in (s..e).rev() {
            if predicated[i] == 0 {
                for &r in &writes_reg[writes_off[i] as usize..writes_off[i + 1] as usize] {
                    let ru = r as usize;
                    if ru < n_regs {
                        kill.set(ru);
                        gen.clear(ru);
                    }
                }
            }
            for &r in &reads_reg[reads_off[i] as usize..reads_off[i + 1] as usize] {
                let ru = r as usize;
                if ru < n_regs {
                    gen.set(ru);
                }
            }
        }
    }

    let mut live_in = vec![RegBits::new(n_regs); nb];
    let mut out = RegBits::new(n_regs);
    let mut new_in = RegBits::new(n_regs);
    let mut changed = true;
    let mut guard = 0usize;
    let max_guard = 2 * nb + 16;
    while changed {
        changed = false;
        guard += 1;
        if guard > max_guard {
            return Err(3);
        }
        for b in (0..nb).rev() {
            out.zero();
            let ss = succ_offs[b] as usize;
            let se = succ_offs[b + 1] as usize;
            for &sb in &succs[ss..se] {
                out.union_with(&live_in[sb as usize]);
            }
            new_in.assign_transfer(&out, &b_kill[b], &b_gen[b]);
            if new_in != live_in[b] {
                live_in[b].copy_from(&new_in);
                changed = true;
            }
        }
    }

    // Compute read_follows(i, r) = follows[i + 1].get(r) in O(total marks) using flat arrays
    // Instead of storing n+1 dicts, we compute follows[i + 1] on the fly during a backward sweep per row!
    // Wait: compare iterates blocks forward (0..nb) and rows backward within each block.
    // So we can precompute follows_val for each mark entry at row j in ONE backward pass over j = n-1..0!
    // Specifically: at row j, for each mark m_idx in mark_row_off[j]..mark_row_off[j+1]:
    // we record `read_follows` for `(j - 1, r)`! Wait: `read_follows(i, r)` only ever asks for `follows[i + 1].get(r)`.
    // Since `i` is either row `i` (side 0, where `r` is in `mark_of[i]`) or `i` (side 1, where `r` is in `mark_of[i+1]`),
    // storing `follows_next_for_mark[m_idx]` = `follows[j][r]` at each mark entry `m_idx` at row `j`,
    // AND storing `follows_for_row[i]`? No: for side 0 (`point_i = i`), `follows[i+1].get(r)` needs whether `r` is in `mark_of[i+1]`;
    // for side 1 (`point_i = i`), `r` IS in `mark_of[i+1]` so we look up `follows[i+1][r]` directly!
    // Even simpler: compute `follows_at_mark: Vec<i32>` (len = mark_reg.len(), -1 = None) AND
    // for each mark at row i, also store `follows_i_plus_1: Vec<i32>` (-1 if r not in mark_of[i+1] or None)!
    let mut follows_cur = vec![-1i32; n_regs];
    let mut follows_cur_gen = vec![u32::MAX; n_regs];
    let mut mark_follows_self = vec![-1i32; mark_reg.len()]; // follows[j][r] for mark at row j
    let mut mark_follows_next = vec![-1i32; mark_reg.len()]; // follows[j+1].get(r) for mark at row j

    for j in (0..n).rev() {
        let ms = mark_row_off[j] as usize;
        let me = mark_row_off[j + 1] as usize;
        // First read follows[j+1].get(r) for each mark at row j (where cur still holds row j+1's generation!)
        for m_idx in ms..me {
            let r = mark_reg[m_idx] as usize;
            if r < n_regs && follows_cur_gen[r] == (j as u32 + 1) {
                mark_follows_next[m_idx] = follows_cur[r];
            }
        }
        // Now update follows_cur to generation j
        for m_idx in ms..me {
            let r = mark_reg[m_idx] as usize;
            if r >= n_regs {
                continue;
            }
            let k = mark_kind[m_idx];
            let val = if k == 1 || k == 2 {
                // 'v' or 'x'
                j as i32
            } else if k == 0 && predicated[j] == 0 {
                // '^' unpredicated
                -1
            } else if follows_cur_gen[r] == (j as u32 + 1) {
                follows_cur[r]
            } else {
                -1
            };
            follows_cur[r] = val;
            follows_cur_gen[r] = j as u32;
            mark_follows_self[m_idx] = val;
        }
    }

    // Build CSR kills per register for reach_unkilled
    let mut kill_cnt = vec![0u32; n_regs];
    for k in 0..n {
        if predicated[k] == 0 {
            for &r in &writes_reg[writes_off[k] as usize..writes_off[k + 1] as usize] {
                if (r as usize) < n_regs {
                    kill_cnt[r as usize] += 1;
                }
            }
        }
    }
    let mut kill_offs = vec![0u32; n_regs + 1];
    for r in 0..n_regs {
        kill_offs[r + 1] = kill_offs[r] + kill_cnt[r];
    }
    let mut kills = vec![0u32; kill_offs[n_regs] as usize];
    let mut k_cur = kill_offs[..n_regs].to_vec();
    for k in 0..n {
        if predicated[k] == 0 {
            for &r in &writes_reg[writes_off[k] as usize..writes_off[k + 1] as usize] {
                let ru = r as usize;
                if ru < n_regs {
                    kills[k_cur[ru] as usize] = k as u32;
                    k_cur[ru] += 1;
                }
            }
        }
    }

    let mut beyond: HashMap<(u32, u32, u32), bool> = HashMap::new();
    let mut dfs_seen: Vec<u32> = vec![0; nb];
    let mut dfs_gen: u32 = 0;
    let mut dfs_work: Vec<u32> = Vec::new();

    let scan_block = |kr: &[u32], s: u32, e: u32, j: u32| -> (bool, bool) {
        let pos = kr.partition_point(|&x| x < s);
        let k = if pos < kr.len() { kr[pos] } else { n as u32 };
        if s <= j && j < e && j <= k {
            (true, false)
        } else {
            (false, k >= e)
        }
    };

    let mut reach_unkilled = |i: u32, r: u32, j: u32| -> bool {
        let kr = if (r as usize) < n_regs {
            &kills[kill_offs[r as usize] as usize..kill_offs[r as usize + 1] as usize]
        } else {
            &[][..]
        };
        let b0 = block_of[i as usize];
        let e0 = block_ends[b0 as usize];
        let (hit, alive) = scan_block(kr, i + 1, e0, j);
        if hit {
            return true;
        }
        if !alive {
            return false;
        }
        let key = (b0, r, j);
        if let Some(&got) = beyond.get(&key) {
            return got;
        }
        dfs_gen = dfs_gen.wrapping_add(1);
        if dfs_gen == 0 {
            dfs_seen.fill(0);
            dfs_gen = 1;
        }
        dfs_work.clear();
        let ss = succ_offs[b0 as usize] as usize;
        let se = succ_offs[b0 as usize + 1] as usize;
        dfs_work.extend_from_slice(&succs[ss..se]);
        let mut got = false;
        while let Some(b) = dfs_work.pop() {
            if dfs_seen[b as usize] == dfs_gen {
                continue;
            }
            dfs_seen[b as usize] = dfs_gen;
            let (bhit, balive) = scan_block(kr, block_starts[b as usize], block_ends[b as usize], j);
            if bhit {
                got = true;
                break;
            }
            if balive {
                let sbs = succ_offs[b as usize] as usize;
                let sbe = succ_offs[b as usize + 1] as usize;
                dfs_work.extend_from_slice(&succs[sbs..sbe]);
            }
        }
        beyond.insert(key, got);
        got
    };

    let mut cn: u64 = 0;
    let mut occ: u64 = 0;
    let mut susp: u64 = 0;
    let mut confirmed: u64 = 0;
    let mut cn_ex: Vec<KsCnEx> = Vec::new();
    let mut susp_ex: Vec<KsSuspEx> = Vec::new();

    let mut live = RegBits::new(n_regs);
    let mut live_after = RegBits::new(n_regs);
    let mut oracle = RegBits::new(n_regs);
    let mut oracle_next = RegBits::new(n_regs);

    // Scratch per-reg follows lookup for side 0/1 at row i
    let mut row_follows_next = vec![-1i32; n_regs];
    let mut row_follows_self_next = vec![-1i32; n_regs];

    for b in 0..nb {
        live.zero();
        let ss = succ_offs[b] as usize;
        let se = succ_offs[b + 1] as usize;
        for &sb in &succs[ss..se] {
            live.union_with(&live_in[sb as usize]);
        }
        let s = block_starts[b] as usize;
        let e = block_ends[b] as usize;
        for i in (s..e).rev() {
            live_after.copy_from(&live);
            if predicated[i] == 0 {
                for &r in &writes_reg[writes_off[i] as usize..writes_off[i + 1] as usize] {
                    if (r as usize) < n_regs {
                        live.clear(r as usize);
                    }
                }
            }
            for &r in &reads_reg[reads_off[i] as usize..reads_off[i + 1] as usize] {
                if (r as usize) < n_regs {
                    live.set(r as usize);
                }
            }
            if unmarked[i] != 0 {
                continue;
            }

            // Build oracle(i) and side-0 read_follows lookup
            oracle.zero();
            let ms = mark_row_off[i] as usize;
            let me = mark_row_off[i + 1] as usize;
            for m_idx in ms..me {
                let r = mark_reg[m_idx] as usize;
                if r < n_regs {
                    let k = mark_kind[m_idx];
                    if k != 0 || predicated[i] != 0 {
                        oracle.set(r);
                    }
                    row_follows_next[r] = mark_follows_next[m_idx];
                }
            }

            // Compare side 0: live vs oracle(i)
            let nw = live.words().len();
            for w in 0..nw {
                let mut diff_co = live.words()[w] & !oracle.words()[w];
                while diff_co != 0 {
                    let tz = diff_co.trailing_zeros() as usize;
                    let r = (w << 6) + tz;
                    if r < n_regs {
                        cn += 1;
                        if cn_ex.len() < 20 {
                            cn_ex.push(KsCnEx { row: i as u32, reg: r as u32, side: 0 });
                        }
                    }
                    diff_co &= diff_co - 1;
                }
                let mut diff_oc = oracle.words()[w] & !live.words()[w];
                while diff_oc != 0 {
                    let tz = diff_oc.trailing_zeros() as usize;
                    let r = (w << 6) + tz;
                    if r < n_regs {
                        let j = row_follows_next[r];
                        if j < 0 {
                            occ += 1;
                        } else {
                            susp += 1;
                            let conf = reach_unkilled(i as u32, r as u32, j as u32);
                            if conf {
                                confirmed += 1;
                            }
                            if susp_ex.len() < 20 || (conf && susp_ex.len() < 40) {
                                susp_ex.push(KsSuspEx {
                                    row: i as u32,
                                    reg: r as u32,
                                    read_row: j as u32,
                                    confirmed: if conf { 1 } else { 0 },
                                });
                            }
                        }
                    }
                    diff_oc &= diff_oc - 1;
                }
            }

            // Reset scratch for mark_of[i]
            for m_idx in ms..me {
                let r = mark_reg[m_idx] as usize;
                if r < n_regs {
                    row_follows_next[r] = -1;
                }
            }

            // Side 1: live_after vs oracle(i + 1)
            if i + 1 < e && unmarked[i + 1] == 0 {
                oracle_next.zero();
                let ms1 = mark_row_off[i + 1] as usize;
                let me1 = mark_row_off[i + 2] as usize;
                for m_idx in ms1..me1 {
                    let r = mark_reg[m_idx] as usize;
                    if r < n_regs {
                        let k = mark_kind[m_idx];
                        if k != 0 || predicated[i + 1] != 0 {
                            oracle_next.set(r);
                        }
                        row_follows_self_next[r] = mark_follows_self[m_idx];
                    }
                }
                for w in 0..nw {
                    let mut diff_co = live_after.words()[w] & !oracle_next.words()[w];
                    while diff_co != 0 {
                        let tz = diff_co.trailing_zeros() as usize;
                        let r = (w << 6) + tz;
                        if r < n_regs {
                            cn += 1;
                            if cn_ex.len() < 20 {
                                cn_ex.push(KsCnEx { row: i as u32, reg: r as u32, side: 1 });
                            }
                        }
                        diff_co &= diff_co - 1;
                    }
                    let mut diff_oc = oracle_next.words()[w] & !live_after.words()[w];
                    while diff_oc != 0 {
                        let tz = diff_oc.trailing_zeros() as usize;
                        let r = (w << 6) + tz;
                        if r < n_regs {
                            let j = row_follows_self_next[r];
                            if j < 0 {
                                occ += 1;
                            } else {
                                susp += 1;
                                let conf = reach_unkilled(i as u32, r as u32, j as u32);
                                if conf {
                                    confirmed += 1;
                                }
                                if susp_ex.len() < 20 || (conf && susp_ex.len() < 40) {
                                    susp_ex.push(KsSuspEx {
                                        row: i as u32,
                                        reg: r as u32,
                                        read_row: j as u32,
                                        confirmed: if conf { 1 } else { 0 },
                                    });
                                }
                            }
                        }
                        diff_oc &= diff_oc - 1;
                    }
                }
                for m_idx in ms1..me1 {
                    let r = mark_reg[m_idx] as usize;
                    if r < n_regs {
                        row_follows_self_next[r] = -1;
                    }
                }
            }
        }
    }

    Ok((cn, cn_ex, occ, susp, susp_ex, confirmed))
}

#[allow(clippy::too_many_arguments)]
pub fn compute_flow(
    n: usize,
    nb: usize,
    n_regs: usize,
    block_starts: &[u32],
    block_ends: &[u32],
    block_of: &[u32],
    edge_u: &[u32],
    edge_v: &[u32],
    reads_off: &[u32],
    reads_reg: &[u32],
    writes_off: &[u32],
    writes_reg: &[u32],
    predicated: &[u8],
    is_call: &[u8],
    unmarked: &[u8],
    mark_row_off: &[u32],
    mark_reg: &[u32],
    mark_kind: &[u8],
    do_reaching: bool,
    do_liveness: bool,
) -> FlowHandle {
    let (pred_offs, preds, succ_offs, succs) = build_cfg_adj(nb, edge_u, edge_v);

    let (raw_deps, no_def) = if do_reaching {
        match compute_reaching_defs(
            n,
            nb,
            block_starts,
            block_ends,
            &pred_offs,
            &preds,
            &succ_offs,
            &succs,
            reads_off,
            reads_reg,
            writes_off,
            writes_reg,
            predicated,
            is_call,
        ) {
            Ok(v) => v,
            Err(code) => return FlowHandle::from_err(code),
        }
    } else {
        (Vec::new(), Vec::new())
    };

    let (cn, cn_ex, occ, susp, susp_ex, confirmed) = if do_liveness {
        match compute_liveness_check(
            n,
            nb,
            n_regs,
            block_starts,
            block_ends,
            block_of,
            &succ_offs,
            &succs,
            reads_off,
            reads_reg,
            writes_off,
            writes_reg,
            predicated,
            unmarked,
            mark_row_off,
            mark_reg,
            mark_kind,
        ) {
            Ok(v) => v,
            Err(code) => return FlowHandle::from_err(code),
        }
    } else {
        (0, Vec::new(), 0, 0, Vec::new(), 0)
    };

    let mut h = FlowHandle {
        _raw_deps: raw_deps,
        _no_def: no_def,
        _cn_ex: cn_ex,
        _susp_ex: susp_ex,
        summary: KsFlowSummary {
            status: 0,
            cn,
            occ,
            susp,
            confirmed,
            raw_deps_ptr: core::ptr::null(),
            raw_deps_len: 0,
            no_def_ptr: core::ptr::null(),
            no_def_len: 0,
            cn_ex_ptr: core::ptr::null(),
            cn_ex_len: 0,
            susp_ex_ptr: core::ptr::null(),
            susp_ex_len: 0,
        },
    };
    h.summary.raw_deps_ptr = h._raw_deps.as_ptr();
    h.summary.raw_deps_len = h._raw_deps.len();
    h.summary.no_def_ptr = h._no_def.as_ptr();
    h.summary.no_def_len = h._no_def.len();
    h.summary.cn_ex_ptr = h._cn_ex.as_ptr();
    h.summary.cn_ex_len = h._cn_ex.len();
    h.summary.susp_ex_ptr = h._susp_ex.as_ptr();
    h.summary.susp_ex_len = h._susp_ex.len();
    h
}

#[inline]
fn u32_json_len(v: u32) -> usize {
    if v < 10 {
        1
    } else if v < 100 {
        2
    } else if v < 1000 {
        3
    } else if v < 10_000 {
        4
    } else if v < 100_000 {
        5
    } else if v < 1_000_000 {
        6
    } else if v < 10_000_000 {
        7
    } else if v < 100_000_000 {
        8
    } else if v < 1_000_000_000 {
        9
    } else {
        10
    }
}

/// Exact Python `json.dumps` byte lengths for the large `flow` arrays, avoiding a multi-MB
/// `json.dumps(flow)` allocation just to check `_BUDGET_PER_2000`.
pub fn flow_arrays_json_len(
    n: usize,
    n_regs: usize,
    reg_name_lens: &[u32],
    mark_row_off: &[u32],
    mark_reg: &[u32],
    mark_kind: &[u8],
    live_counts: &[u32],
    has_ic: &[u8],
    ctrl_vals: &[u32], // 6 * n: [stall, y, wb, rb, wait, reuse]
    raw_deps: &[KsRawDep],
    sb_deps: &[u32], // 3 * n_sb: [p, i, k]
) -> (usize, usize) {
    // 1. ctrl
    let ctrl_len = if n == 0 {
        2
    } else {
        let mut s = 2 + 2 * (n - 1);
        for i in 0..n {
            if has_ic[i] == 0 {
                s += 4; // "null"
            } else {
                let c = &ctrl_vals[i * 6..i * 6 + 6];
                s += 2 + 2 * 5
                    + u32_json_len(c[0])
                    + u32_json_len(c[1])
                    + u32_json_len(c[2])
                    + u32_json_len(c[3])
                    + u32_json_len(c[4])
                    + u32_json_len(c[5]);
            }
        }
        s
    };

    // 2. live_counts
    let lc_len = if n == 0 {
        2
    } else {
        let mut s = 2 + 2 * (n - 1);
        for &c in live_counts {
            s += u32_json_len(c);
        }
        s
    };

    // 3. rw: mark_kind in {0 (^), 1 (v), 2 (x)} sorted by ci ascending
    let rw_len = if n == 0 {
        2
    } else {
        let mut s = 2 + 2 * (n - 1);
        for i in 0..n {
            let ms = mark_row_off[i] as usize;
            let me = mark_row_off[i + 1] as usize;
            let mut cnt = 0usize;
            for k in ms..me {
                if mark_kind[k] <= 2 {
                    cnt += 1;
                    s += 4 + u32_json_len(mark_reg[k]) + 1; // [ci, code]
                }
            }
            s += 2 + if cnt > 1 { 2 * (cnt - 1) } else { 0 };
        }
        s
    };

    // 4. raw_deps & raw_deps_xcall
    let raw_len = if raw_deps.is_empty() {
        2
    } else {
        let mut s = 2 + 2 * (raw_deps.len() - 1);
        for d in raw_deps {
            s += 6 + u32_json_len(d.use_row) + u32_json_len(d.def_row) + u32_json_len(d.reg);
        }
        s
    };
    let n_xcall = raw_deps.iter().filter(|d| d.xcall != 0).count();
    let xcall_len = if n_xcall == 0 {
        2
    } else {
        let mut s = 2 + 2 * (n_xcall - 1);
        for (idx, d) in raw_deps.iter().enumerate() {
            if d.xcall != 0 {
                s += u32_json_len(idx as u32);
            }
        }
        s
    };

    // 5. sb_deps
    let n_sb = sb_deps.len() / 3;
    let sb_len = if n_sb == 0 {
        2
    } else {
        let mut s = 2 + 2 * (n_sb - 1);
        for c in sb_deps.chunks_exact(3) {
            s += 6 + u32_json_len(c[0]) + u32_json_len(c[1]) + u32_json_len(c[2]);
        }
        s
    };

    // 6. live: {"name": [[s, e], ...], ...}
    let mut last_row = vec![-2i32; n_regs];
    let mut run_start = vec![0u32; n_regs];
    let mut run_len_sum = vec![0usize; n_regs];
    let mut run_cnt = vec![0usize; n_regs];
    for i in 0..n {
        let ms = mark_row_off[i] as usize;
        let me = mark_row_off[i + 1] as usize;
        for k in ms..me {
            let ci = mark_reg[k] as usize;
            if ci >= n_regs {
                continue;
            }
            if last_row[ci] < 0 {
                run_start[ci] = i as u32;
                last_row[ci] = i as i32;
                run_cnt[ci] = 1;
            } else if last_row[ci] == (i as i32) - 1 {
                last_row[ci] = i as i32;
            } else {
                run_len_sum[ci] += 4 + u32_json_len(run_start[ci]) + u32_json_len(last_row[ci] as u32);
                run_start[ci] = i as u32;
                last_row[ci] = i as i32;
                run_cnt[ci] += 1;
            }
        }
    }
    let mut live_entries = 0usize;
    let mut live_inner = 0usize;
    for ci in 0..n_regs {
        if last_row[ci] >= 0 {
            run_len_sum[ci] += 4 + u32_json_len(run_start[ci]) + u32_json_len(last_row[ci] as u32);
            let cnt = run_cnt[ci];
            let val_len = 2 + run_len_sum[ci] + if cnt > 1 { 2 * (cnt - 1) } else { 0 };
            live_inner += 2 + (reg_name_lens[ci] as usize) + 2 + val_len;
            live_entries += 1;
        }
    }
    let live_len = if live_entries == 0 {
        2
    } else {
        2 + live_inner + 2 * (live_entries - 1)
    };

    let total_7 = ctrl_len + lc_len + rw_len + raw_len + xcall_len + sb_len + live_len;
    (total_7, live_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_plr_basic_and_errors() {
        let txt = "\
.section .text.foo, \"ax\", @progbits
// +----+-----+
// | GPR|     |
// |  01|     |
// +----+-----+
/*0000*/ MOV R0, 1; // |  ^ |   1 |
/*0010*/ ADD R1, R0, R0; // |  v^|   2 |
// +----+-----+
";
        let h = parse_plr_bytes(txt.as_bytes());
        assert_eq!(h._tables.len(), 1);
        assert_eq!(h._errors.len(), 0);
        assert_eq!(h._addrs, vec![0x0, 0x10]);
        assert_eq!(h._counts, vec![1, 2]);
        assert_eq!(h._marks.len(), 3);
    }

    #[test]
    fn flow_simple_reaching_and_liveness() {
        // 2 rows in 1 block: row 0 writes R0, row 1 reads R0
        let h = compute_flow(
            2,
            1,
            1,
            &[0],
            &[2],
            &[0, 0],
            &[],
            &[],
            &[0, 0, 1],
            &[0],
            &[0, 1, 1],
            &[0],
            &[0, 0],
            &[0, 0],
            &[0, 0],
            &[0, 1, 2],
            &[0, 0],
            &[0, 1],
            true,
            true,
        );
        assert_eq!(h.summary.status, 0);
        assert_eq!(h._raw_deps.len(), 1);
        assert_eq!(h._raw_deps[0].use_row, 1);
        assert_eq!(h._raw_deps[0].def_row, 0);
        assert_eq!(h.summary.confirmed, 0);
    }
}
