// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Ports of three nvdisasm listing readers in `studio/kernelscope/src/lineinfo_split/nvtools.py`:
//! `_parse_disasm_py`, `_note_labels_py` and `_derive_listing_py` (with `rsi_core.nvdisasm.plain_of_inline`).
//!
//! The originals work on Python str with Python's string methods and regular expressions. This port
//! answers only listings on which Rust's ASCII rules and Python's agree: ASCII text with no line break
//! or whitespace that only Python knows (\x0b, \x0c, \x1c to \x1f, a \r outside \r\n). A listing
//! outside that domain, a number past the port's integers, or a decimal number of more than 18 digits
//! (Python's int() refuses one longer than its digit limit, sys.get_int_max_str_digits) is Outside,
//! and the original answers it. nvdisasm prints none of these, so a real listing stays inside. Where
//! the original raises DisasmParseError the port is Refused, and the bridge runs the original.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::{push, put, put_count, Fail};

const NVINFO_ATTR_ROW: &str = "//----- nvinfo : ";

/// The longest decimal number the port reads: 18 digits always fit an i64, and Python's digit limit
/// is never below 640.
const MAX_DECIMAL_DIGITS: usize = 18;

/// The listing as &str, or Outside when it is outside the shared domain. A listing of 2 GiB or more
/// is outside it: a row index, a file, a chain and every count are at most the listing's length in
/// bytes, so below that each fits the i32 or u32 it is written as.
fn in_domain(text: &[u8]) -> Result<&str, Fail> {
    if text.len() > i32::MAX as usize {
        return Err(Fail::Outside);
    }
    for (i, &b) in text.iter().enumerate() {
        let bad = b >= 0x80
            || matches!(b, 0x0b | 0x0c | 0x1c..=0x1f)
            || (b == b'\r' && text.get(i + 1) != Some(&b'\n'));
        if bad {
            return Err(Fail::Outside);
        }
    }
    Ok(std::str::from_utf8(text).expect("ASCII is UTF-8"))
}

/// Insert `item` into `set`, or OutOfMemory.
fn insert<'a>(set: &mut HashSet<&'a str>, item: &'a str) -> Result<(), Fail> {
    set.try_reserve(1).map_err(|_| Fail::OutOfMemory)?;
    set.insert(item);
    Ok(())
}

/// A String with room for `n` bytes, or OutOfMemory.
fn string_with(n: usize) -> Result<String, Fail> {
    let mut s = String::new();
    s.try_reserve(n).map_err(|_| Fail::OutOfMemory)?;
    Ok(s)
}

/// str.splitlines() for an in-domain listing.
fn lines(text: &str) -> impl Iterator<Item = &str> {
    let body = text.strip_suffix('\n').unwrap_or(text);
    let mut it = body.split('\n').map(|ln| ln.strip_suffix('\r').unwrap_or(ln));
    let empty = text.is_empty();
    std::iter::from_fn(move || if empty { None } else { it.next() })
}

/// Python's whitespace among ASCII bytes (str.isspace and the `\s` of a str pattern).
fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1f)
}

fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_ascii() && is_space(c as u8))
}

/// str.split(None, 1) of a stripped line: its first word and the rest after the whitespace that ends it.
fn first_word(line: &str) -> Option<(&str, &str)> {
    if line.is_empty() {
        return None;
    }
    match line.find(|c: char| is_space(c as u8)) {
        Some(i) => Some((&line[..i], line[i..].trim_start_matches(|c: char| is_space(c as u8)))),
        None => Some((line, "")),
    }
}

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// `^([.$\w]+):$` on a stripped line: the label.
fn sass_label(line: &str) -> Option<&str> {
    let body = line.strip_suffix(':')?;
    (!body.is_empty() && body.bytes().all(|b| is_word(b) || b == b'.' || b == b'$')).then_some(body)
}

/// Every match of `\.L_[\w$]+` in `line`.
fn local_labels<'a>(line: &'a str, out: &mut HashSet<&'a str>) -> Result<(), Fail> {
    let b = line.as_bytes();
    let mut i = 0;
    while i + 3 <= b.len() {
        if &b[i..i + 3] == b".L_" {
            let mut j = i + 3;
            while j < b.len() && (is_word(b[j]) || b[j] == b'$') {
                j += 1;
            }
            if j > i + 3 {
                insert(out, &line[i..j])?;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    Ok(())
}

/// The hex digits of `0x[0-9a-fA-F]+` with `\s*` around it, or None when `s` is not that.
fn hex_0x(s: &str) -> Option<&str> {
    let digits = strip(s).strip_prefix("0x")?;
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_hexdigit())).then_some(digits)
}

/// The value of hex digits, or Outside past 64 bits. Python's digit limit does not apply to base 16.
fn hex_u64(digits: &str) -> Result<u64, Fail> {
    let d = digits.trim_start_matches('0');
    if d.len() > 16 {
        return Err(Fail::Outside);
    }
    Ok(if d.is_empty() { 0 } else { u64::from_str_radix(d, 16).unwrap() })
}

/// int(s, 16) for ASCII text: Err when Python raises, Ok(None) when the value is past an i64.
fn int16(s: &str) -> Result<Option<i64>, ()> {
    let mut t = strip(s).as_bytes();
    let neg = t.first() == Some(&b'-');
    if matches!(t.first(), Some(b'-' | b'+')) {
        t = &t[1..];
    }
    if t.len() >= 2 && t[0] == b'0' && (t[1] == b'x' || t[1] == b'X') {
        t = &t[2..];
        if t.first() == Some(&b'_') {
            t = &t[1..];
        }
    }
    if t.is_empty() {
        return Err(());
    }
    let (mut v, mut big, mut after_underscore) = (0u128, false, true);
    for &c in t {
        if c == b'_' {
            if after_underscore {
                return Err(());
            }
            after_underscore = true;
            continue;
        }
        let d = (c as char).to_digit(16).ok_or(())? as u128;
        after_underscore = false;
        if !big {
            v = v * 16 + d;
            big = v > 1 << 64;
        }
    }
    if after_underscore {
        return Err(());
    }
    if big {
        return Ok(None);
    }
    let v = if neg { -(v as i128) } else { v as i128 };
    Ok(i64::try_from(v).ok())
}

/// `line\s+(\d+)` searched in `after`: Err when absent, Ok(None) when the number has more than
/// MAX_DECIMAL_DIGITS digits, leading zeros included, as Python's digit limit counts them.
fn line_number(after: &str) -> Result<Option<i64>, ()> {
    let b = after.as_bytes();
    let mut i = 0;
    while let Some(k) = after[i..].find("line") {
        let mut j = i + k + 4;
        let ws = j;
        while j < b.len() && is_space(b[j]) {
            j += 1;
        }
        let digits = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > digits && digits > ws {
            return Ok((j - digits <= MAX_DECIMAL_DIGITS).then(|| after[digits..j].parse::<i64>().unwrap()));
        }
        i += k + 1;
    }
    Err(())
}

/// `_NVDISASM_ANNOT_RE.sub(" ", rest)` (`\(\*"[^"]*"\*\)`), then " ".join(rest.split()), in one pass:
/// an annotation reads as one space, and each run of spaces between two words becomes one.
fn clean_sass(rest: &str) -> Result<String, Fail> {
    let b = rest.as_bytes();
    // the result is never longer than `rest`, so this one reservation is all it grows
    let mut out = string_with(b.len())?;
    let mut gap = false;
    let mut i = 0;
    while i < b.len() {
        let (mut c, mut next) = (b[i], i + 1);
        if b[i..].starts_with(b"(*\"") {
            if let Some(q) = b[i + 3..].iter().position(|&c| c == b'"') {
                let close = i + 3 + q;
                if b[close..].starts_with(b"\"*)") {
                    (c, next) = (b' ', close + 3);
                }
            }
        }
        if is_space(c) {
            gap = true;
        } else {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            gap = false;
            out.push(c as char);
        }
        i = next;
    }
    Ok(out)
}

/// _note_labels_py over an in-domain listing (note_labels returns an empty set before it when the
/// listing has no nvinfo attribute row). `notes` is the newline-joined names of the note tables, a
/// dozen or so, and is searched as it is.
fn compute_note_labels<'a>(text: &'a str, notes: &[u8]) -> Result<HashSet<&'a str>, Fail> {
    let mut noted: HashSet<&str> = HashSet::new();
    let mut referred: HashSet<&str> = HashSet::new();
    if !text.contains(NVINFO_ATTR_ROW) {
        return Ok(noted);
    }
    let mut in_info = false;
    let mut targets = true;
    for raw in lines(text) {
        if raw.contains(".section") {
            // raw.split(None, 2): the first and the second word
            let mut words = raw.split(|c: char| is_space(c as u8)).filter(|w| !w.is_empty());
            if let (Some(".section"), Some(second)) = (words.next(), words.next()) {
                let name = second.split(',').next().unwrap_or("");
                in_info = name == ".nv.info" || name.starts_with(".nv.info.");
                targets = true;
                continue;
            }
        }
        if in_info && raw.contains(NVINFO_ATTR_ROW) {
            let attr = strip(raw.split_once(NVINFO_ATTR_ROW).unwrap().1);
            targets = attr.is_empty() || !notes.split(|&b| b == b'\n').any(|n| n == attr.as_bytes());
        } else if raw.contains(".L_") && sass_label(strip(raw)).is_none() {
            local_labels(raw, if targets { &mut referred } else { &mut noted })?;
        }
    }
    noted.retain(|l| !referred.contains(l));
    Ok(noted)
}

/// nvtools.note_labels: a u32 count, then each label as (u32 length, bytes), sorted.
pub fn note_labels(text: &[u8], notes: &[u8]) -> Result<Vec<u8>, Fail> {
    let text = in_domain(text)?;
    let found = compute_note_labels(text, notes)?;
    let mut labels: Vec<&str> = Vec::new();
    crate::reserve(&mut labels, found.len())?;
    labels.extend(found);
    labels.sort_unstable();
    let mut out = Vec::new();
    put_count(&mut out, labels.len())?;
    for l in &labels {
        put_count(&mut out, l.len())?;
        put(&mut out, l.as_bytes())?;
    }
    Ok(out)
}

struct Row<'a> {
    idx: i32,
    addr: i64,
    func: u32,
    file: i32,
    line: i64,
    chain: i32,
    ic: Option<(u64, u64)>,
    label: bool,
    text: Cow<'a, str>,
}

fn intern<'a>(ids: &mut HashMap<&'a str, u32>, names: &mut Vec<&'a str>, s: &'a str) -> Result<u32, Fail> {
    if let Some(&id) = ids.get(s) {
        return Ok(id);
    }
    ids.try_reserve(1).map_err(|_| Fail::OutOfMemory)?;
    let id = names.len() as u32;
    push(names, s)?;
    ids.insert(s, id);
    Ok(id)
}

/// _parse_disasm_py, Refused where it raises DisasmParseError. The result (`CPDA` v2, little-endian):
/// magic "CPDA", version u32, then u32 counts of files, functions, chains and rows; each file and
/// function name as (u32 length, bytes); each chain as (u32 depth, depth x (u32 file, i64 line));
/// each row as (i32 idx, i64 addr, u32 function, i32 file, i64 line, i32 chain, u8 flags,
/// [u64 ic_lo, u64 ic_hi when flags & 1], u32 text length, text), flags & 2 marking a label row.
/// A file, line or chain of -1 is None. Files are numbered in the order the listing first names
/// them. Each -gi block that commits an inline chain gets a chain of its own, as the original builds
/// one list per block.
pub fn parse_disasm(
    text: &[u8],
    include_labels: bool,
    encodings: bool,
    only: Option<&[u8]>,
    notes: &[u8],
) -> Result<Vec<u8>, Fail> {
    let text = in_domain(text)?;
    let notes = if include_labels { compute_note_labels(text, notes)? } else { HashSet::new() };

    let mut file_ids = HashMap::new();
    let mut files: Vec<&str> = Vec::new();
    let mut func_ids = HashMap::new();
    let mut funcs: Vec<&str> = Vec::new();
    let mut chains: Vec<Vec<(u32, i64)>> = Vec::new();
    let mut rows: Vec<Row> = Vec::new();

    let mut cur_func: Option<(&str, u32)> = None;
    let mut in_text = false;
    let (mut cur_file, mut cur_line, mut cur_chain): (i32, i64, i32) = (-1, -1, -1);
    let mut pend_chain: Vec<(u32, i64)> = Vec::new();
    let mut idx: i32 = 0;
    let mut pend_lo: Option<u64> = None;

    for raw in lines(text) {
        let line = strip(raw);
        if encodings && in_text {
            if let Some(lo) = pend_lo.take() {
                // anything but the high word: the high word is missing, degrade
                let hi = line.strip_prefix("/*").and_then(|s| s.strip_suffix("*/")).and_then(hex_0x);
                if let Some(hi) = hi {
                    rows.last_mut().unwrap().ic = Some((lo, hex_u64(hi)?));
                    continue;
                }
            }
        }
        if let Some((".section", seg)) = first_word(line) {
            let name = seg.split(',').next().unwrap_or("");
            match name.strip_prefix(".text.") {
                Some(f) if only.map_or(true, |o| o == f.as_bytes()) => {
                    cur_func = Some((f, intern(&mut func_ids, &mut funcs, f)?));
                    in_text = true;
                    idx = 0;
                }
                _ => in_text = false,
            }
            (cur_file, cur_line, cur_chain) = (-1, -1, -1);
            pend_chain.clear();
            continue;
        }
        if !in_text {
            continue;
        }
        if let Some(label) = sass_label(line) {
            if let (true, Some((f, fid))) = (include_labels, cur_func) {
                if !f.is_empty() && !notes.contains(label) && label != f && label.strip_prefix(".text.") != Some(f) {
                    push(&mut rows, Row {
                        idx: -1, addr: -1, func: fid, file: -1, line: -1, chain: -1,
                        ic: None, label: true, text: Cow::Borrowed(label),
                    })?;
                }
            }
            continue;
        }
        if line.starts_with("//## File") {
            // a malformed File directive refuses rather than leak stale attribution
            let q1 = line.find('"').ok_or(Fail::Refused)?;
            let q2 = q1 + 1 + line[q1 + 1..].find('"').ok_or(Fail::Refused)?;
            let file = intern(&mut file_ids, &mut files, &line[q1 + 1..q2])?;
            let after = &line[q2 + 1..];
            let mut this_line: Option<i64> = None;
            if after.contains("line") {
                // the first integer after "line"; no number fails closed
                let n = line_number(after).map_err(|()| Fail::Refused)?;
                this_line = Some(n.ok_or(Fail::Outside)?);
            }
            if line.contains(" inlined at ") {
                match this_line {
                    Some(n) => push(&mut pend_chain, (file, n))?,
                    None => pend_chain.clear(),
                }
                continue;
            }
            match (pend_chain.is_empty(), this_line) {
                (false, Some(n)) => {
                    push(&mut pend_chain, (file, n))?;
                    (cur_file, cur_line) = (pend_chain[0].0 as i32, pend_chain[0].1);
                    cur_chain = chains.len() as i32;
                    push(&mut chains, std::mem::take(&mut pend_chain))?;
                }
                _ => {
                    cur_chain = -1;
                    cur_file = file as i32;
                    if let Some(n) = this_line {
                        cur_line = n;
                    }
                    pend_chain.clear();
                }
            }
            continue;
        }
        if line.starts_with("/*") {
            // fail closed: a skipped row could be exactly the instruction that differs
            let end = line.find("*/").ok_or(Fail::Refused)?;
            let addr = int16(line.get(2..end).unwrap_or("")).map_err(|()| Fail::Refused)?;
            let mut rest = strip(&line[end + 2..]);
            if encodings {
                // strip "/* 0xLO */" first so the text matches non-hex mode
                if let Some(body) = rest.strip_suffix("*/") {
                    if let Some(start) = body.rfind("/*") {
                        if let Some(lo) = hex_0x(&body[start + 2..]) {
                            pend_lo = Some(hex_u64(lo)?);
                            rest = strip(&rest[..start]);
                        }
                    }
                }
            }
            if let Some(r) = rest.strip_suffix(';') {
                rest = strip(r);
            }
            let sass = clean_sass(rest)?;
            if sass.is_empty() {
                pend_lo = None;
                continue;
            }
            let addr = addr.ok_or(Fail::Outside)?;
            let (_, fid) = cur_func.expect("a .text section names its function");
            push(&mut rows, Row {
                idx, addr, func: fid, file: cur_file, line: cur_line, chain: cur_chain,
                ic: None, label: false, text: Cow::Owned(sass),
            })?;
            idx += 1;
        }
    }

    let mut out = Vec::new();
    put(&mut out, b"CPDA")?;
    put(&mut out, &2u32.to_le_bytes())?;
    for n in [files.len(), funcs.len(), chains.len(), rows.len()] {
        put_count(&mut out, n)?;
    }
    for s in files.iter().chain(funcs.iter()) {
        put_count(&mut out, s.len())?;
        put(&mut out, s.as_bytes())?;
    }
    for ch in &chains {
        put_count(&mut out, ch.len())?;
        for (file, line) in ch {
            put(&mut out, &file.to_le_bytes())?;
            put(&mut out, &line.to_le_bytes())?;
        }
    }
    for r in &rows {
        put(&mut out, &r.idx.to_le_bytes())?;
        put(&mut out, &r.addr.to_le_bytes())?;
        put(&mut out, &r.func.to_le_bytes())?;
        put(&mut out, &r.file.to_le_bytes())?;
        put(&mut out, &r.line.to_le_bytes())?;
        put(&mut out, &r.chain.to_le_bytes())?;
        put(&mut out, &[r.ic.is_some() as u8 | (r.label as u8) << 1])?;
        if let Some((lo, hi)) = r.ic {
            put(&mut out, &lo.to_le_bytes())?;
            put(&mut out, &hi.to_le_bytes())?;
        }
        put_count(&mut out, r.text.len())?;
        put(&mut out, r.text.as_bytes())?;
    }
    Ok(out)
}

/// `_HEX_COMMENT_ONLY_RE` (`^\s*/\*\s*0x[0-9a-fA-F]+\s*\*/\s*$`).
fn hex_comment_only(ln: &str) -> bool {
    strip(ln).strip_prefix("/*").and_then(|s| s.strip_suffix("*/")).and_then(hex_0x).is_some()
}

/// `_HEX_COMMENT_TAIL_RE.sub("", ln)` (`\s*/\*\s*0x[0-9a-fA-F]+\s*\*/$`): the comment can only start
/// at the last "/*", and the match takes the whitespace before it.
fn strip_hex_tail(ln: &str) -> &str {
    let Some(body) = ln.strip_suffix("*/") else {
        return ln;
    };
    match body.rfind("/*") {
        Some(start) if hex_0x(&body[start + 2..]).is_some() => {
            ln[..start].trim_end_matches(|c: char| is_space(c as u8))
        }
        _ => ln,
    }
}

/// One frame of `rsi_core.nvdisasm._INLINE_ROW_RE`: `"[^"\n]*", line \d+` at the start of `s`, and
/// its length.
fn frame(s: &str) -> Option<usize> {
    let rest = s.strip_prefix('"')?;
    let close = rest.find('"')?;
    let after = rest[close + 1..].strip_prefix(", line ")?;
    let digits = after.bytes().take_while(|b| b.is_ascii_digit()).count();
    (digits > 0).then_some(1 + close + 1 + ", line ".len() + digits)
}

/// `_INLINE_ROW_RE.fullmatch(ln)`: (the frame, the frame it is inlined at).
fn inline_row(ln: &str) -> Option<(&str, &str)> {
    let rest = ln.strip_prefix("\t//## File ")?;
    let n1 = frame(rest)?;
    let mid = rest[n1..].strip_prefix(" inlined at ")?;
    let n2 = frame(mid)?;
    (n2 == mid.len()).then_some((&rest[..n1], mid))
}

const LINE_ROW: &str = "\t//## File ";

/// _derive_listing_py from a `-gi -hex` listing. `want`: 1 `-gi` (strip the hex comments), 2 `-g -hex`
/// (plain_of_inline), 3 `-g` (both), 4 none (both, and drop the line-info rows). Where the original
/// returns None this is Outside, and the original answers.
pub fn derive_listing(text: &[u8], want: u32) -> Result<Vec<u8>, Fail> {
    if !(1..=4).contains(&want) {
        return Err(Fail::BadArgs);
    }
    let text = in_domain(text)?;
    let strip_hex = want != 2;
    let plain = want != 1 && text.contains(" inlined at ");
    let drop_line_rows = want == 4;

    let mut out: Vec<u8> = Vec::new();
    let mut first = true;
    let mut outer: Option<&str> = None;
    for raw in text.split('\n') {
        let mut ln = raw;
        if strip_hex && ln.contains("*/") {
            if hex_comment_only(ln) {
                continue;
            }
            ln = strip_hex_tail(ln);
        }
        // Some(frame): the row is an inline row, written as LINE_ROW + frame
        let mut inline_frame: Option<&str> = None;
        if plain {
            if let Some(want_outer) = outer {
                // the chain goes on, so this row must be that frame, inlined further or not
                if ln.strip_prefix(LINE_ROW) == Some(want_outer) {
                    outer = None;
                } else {
                    let (f1, f2) = inline_row(ln).ok_or(Fail::Outside)?;
                    if f1 != want_outer {
                        return Err(Fail::Outside);
                    }
                    outer = Some(f2);
                }
                continue;
            }
            if ln.contains(" inlined at ") {
                let (f1, f2) = inline_row(ln).ok_or(Fail::Outside)?;
                inline_frame = Some(f1);
                outer = Some(f2);
            }
        }
        if drop_line_rows {
            if inline_frame.is_some() || ln.starts_with(LINE_ROW) {
                continue;
            }
            if ln.contains("//##") {
                return Err(Fail::Outside);
            }
        }
        if !first {
            put(&mut out, b"\n")?;
        }
        first = false;
        match inline_frame {
            Some(f1) => {
                put(&mut out, LINE_ROW.as_bytes())?;
                put(&mut out, f1.as_bytes())?;
            }
            None => put(&mut out, ln.as_bytes())?,
        }
    }
    if outer.is_some() {
        return Err(Fail::Outside);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int16_follows_python() {
        assert_eq!(int16(" 0x10 "), Ok(Some(16)));
        assert_eq!(int16("0_010"), Ok(Some(16)));
        assert_eq!(int16("0x_1f"), Ok(Some(31)));
        assert_eq!(int16("-10"), Ok(Some(-16)));
        assert_eq!(int16("8000000000000000"), Ok(None));
        for bad in ["", "0x", "_1", "1_", "1__2", "- 1", "0x__1", "g"] {
            assert_eq!(int16(bad), Err(()), "{bad:?}");
        }
    }

    #[test]
    fn lines_follow_splitlines() {
        assert_eq!(lines("a\r\nb\n").collect::<Vec<_>>(), vec!["a", "b"]);
        assert_eq!(lines("").count(), 0);
        assert_eq!(lines("\n").collect::<Vec<_>>(), vec![""]);
    }

    #[test]
    fn hex_comments_need_a_lowercase_x() {
        assert_eq!(hex_0x(" 0x1f "), Some("1f"));
        assert_eq!(hex_0x("0X1f"), None);
        assert_eq!(strip_hex_tail("NOP ; /* 0X1 */"), "NOP ; /* 0X1 */");
        assert_eq!(strip_hex_tail("NOP ;  /* 0x1 */"), "NOP ;");
    }

    #[test]
    fn a_line_number_is_the_first_after_line() {
        assert_eq!(line_number(", lines x, line 12"), Ok(Some(12)));
        assert_eq!(line_number(", line x"), Err(()));
        assert_eq!(line_number(", line 99999999999999999999"), Ok(None));
    }

    #[test]
    fn a_decimal_past_18_digits_is_outside_even_with_leading_zeros() {
        assert_eq!(line_number(", line 000000000000000001"), Ok(Some(1)));
        assert_eq!(line_number(", line 0000000000000000001"), Ok(None));
    }

    #[test]
    fn clean_sass_reads_an_annotation_as_a_space_and_joins_words() {
        assert_eq!(clean_sass("  BRA `(.L_x_1) (*\"BRANCH_TARGETS .L_x_1\"*)  ").unwrap(), "BRA `(.L_x_1)");
        assert_eq!(clean_sass("A(*\"x\"*)B").unwrap(), "A B");
        assert_eq!(clean_sass("(*\"open ;").unwrap(), "(*\"open ;");
        assert_eq!(clean_sass(" \t ").unwrap(), "");
    }
}
