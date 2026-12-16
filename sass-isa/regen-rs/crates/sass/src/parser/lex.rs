// Copyright (c) 2026 Aroun Demeure. Portions: Copyright (c) 2024 Kuter Dinel and Copyright (c) 2019-2022 cloudcores (MIT), see the end of parser/mod.rs.
//! Single-pass recursive-descent lexer and operand parser for SM75–SM120a SASS.

use std::borrow::Cow;

use super::ast::LNode;

/// Byte cursor over one SASS line or operand slice.
pub(crate) struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

#[inline]
pub(crate) fn is_word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'?'
}

#[inline]
fn is_mod_start(c: u8) -> bool {
    c.is_ascii_alphabetic()
}

#[inline]
fn is_mod_cont(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(s: &'a str) -> Self {
        Self {
            b: s.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    pub(crate) fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }

    #[inline]
    pub(crate) fn rest_bytes(&self) -> &'a [u8] {
        &self.b[self.pos..]
    }

    #[inline]
    pub(crate) fn starts_with(&self, pat: &[u8]) -> bool {
        self.rest_bytes().starts_with(pat)
    }

    #[inline]
    pub(crate) fn at_end(&self) -> bool {
        self.pos >= self.b.len()
    }

    #[inline]
    pub(crate) fn advance(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.b.len());
    }

    /// Skip ASCII whitespace, `/* ... */`, and `(* ... *)` comments; stop at `//`.
    pub(crate) fn skip_ws(&mut self) {
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c.is_ascii_whitespace() {
                self.pos += 1;
                continue;
            }
            if c == b'/' && self.b.get(self.pos + 1) == Some(&b'/') {
                self.pos = self.b.len();
                break;
            }
            if c == b'/' && self.b.get(self.pos + 1) == Some(&b'*') {
                if let Some(end) = find_pair(&self.b[self.pos + 2..], b'*', b'/') {
                    self.pos += 2 + end + 2;
                    continue;
                }
                break;
            }
            if c == b'(' && self.b.get(self.pos + 1) == Some(&b'*') {
                if let Some(end) = find_pair(&self.b[self.pos + 2..], b'*', b')') {
                    self.pos += 2 + end + 2;
                    continue;
                }
                break;
            }
            break;
        }
    }

    pub(crate) fn eat(&mut self, ch: u8) -> bool {
        if self.peek() == Some(ch) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn read_word(&mut self) -> &'a str {
        let start = self.pos;
        while self.pos < self.b.len() && is_word(self.b[self.pos]) {
            self.pos += 1;
        }
        std::str::from_utf8(&self.b[start..self.pos]).unwrap_or("")
    }

    /// Look ahead for `-?0[xX][0-9a-fA-F]` (used by `ADDR_FUNCS` space-separated targets).
    pub(crate) fn looks_like_hex_imm(&self) -> bool {
        let mut r = self.rest_bytes();
        if r.first() == Some(&b'-') {
            r = &r[1..];
        }
        r.len() >= 3
            && r[0] == b'0'
            && (r[1] == b'x' || r[1] == b'X')
            && (r[2].is_ascii_hexdigit() || (r[2] == b'_' && r.get(3).is_some_and(u8::is_ascii_hexdigit)))
    }
}

/// The text's one space rule, applied before lexing: a whitespace run between two word
/// characters (`[A-Za-z0-9_?]`) becomes one space, and every other run is dropped. So
/// `+INF .H1`, `1.5 .H0_H0`, `- 0.5`, `c [0x0]`, `LDG .E` and `@ P0` read as their unspaced
/// forms, while `R2 0x10` keeps its space and `TWO WORDS` stays two words. A run next to a
/// comment character (`/ * ( )`) is kept as one space, so that joining never opens or closes
/// a comment (`/ *` must not become `/*`); the lexer skips it with the comment.
pub(crate) fn squeeze_spaces(s: &str) -> Cow<'_, str> {
    // Most operand and value-table tokens hold no whitespace at all, and are returned as they are.
    if !s.contains(char::is_whitespace) {
        return Cow::Borrowed(s);
    }
    let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii() && is_word(c as u8));
    let comment = |c: Option<char>| matches!(c, Some('/' | '*' | '(' | ')'));
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if !c.is_whitespace() {
            out.push(c);
            continue;
        }
        while chars.peek().is_some_and(|n| n.is_whitespace()) {
            chars.next();
        }
        let prev = out.chars().next_back();
        let next = chars.peek().copied();
        if (word(prev) && word(next)) || comment(prev) || comment(next) {
            out.push(' ');
        }
    }
    Cow::Owned(out)
}

#[inline]
fn find_pair(hay: &[u8], a: u8, b: u8) -> Option<usize> {
    if hay.len() < 2 {
        return None;
    }
    for i in 0..=hay.len() - 2 {
        if hay[i] == a && hay[i + 1] == b {
            return Some(i);
        }
    }
    None
}

/// Parse hex digits after `0x` with PEP 515 underscore rules (`0x_1_0` OK, `10_` / `1__0` invalid).
pub(crate) fn parse_hex_i128(h: &str, after_prefix: bool) -> Option<i128> {
    let b = h.as_bytes();
    if b.is_empty() {
        return None;
    }
    let mut val: u128 = 0;
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' {
            let prev_ok = if i == 0 {
                after_prefix
            } else {
                b[i - 1].is_ascii_hexdigit()
            };
            let next_ok = i + 1 < b.len() && b[i + 1].is_ascii_hexdigit();
            if !(prev_ok && next_ok) {
                return None;
            }
            continue;
        }
        let d = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => return None,
        };
        val = val.checked_mul(16)? | u128::from(d);
    }
    i128::try_from(val).ok()
}

fn i128_to_i64_bits(v: i128) -> Option<i64> {
    if let Ok(x) = i64::try_from(v) {
        Some(x)
    } else if let Ok(x) = u64::try_from(v) {
        Some(x as i64)
    } else {
        None
    }
}

/// Parse a bare decimal integer (`120`, `-8`) for integer-only contexts (`[R0+120]`, `c[0][...]`).
pub fn parse_dec_imm(s: &str) -> Option<LNode> {
    let (neg, d) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    if d.is_empty() || !d.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let v = d.parse::<i128>().ok()?;
    let v = if neg { -v } else { v };
    Some(LNode::IntImm {
        value: i128_to_i64_bits(v)?,
        mods: Vec::new(),
    })
}

fn parse_int_imm_str(s: &str) -> Option<LNode> {
    let (neg, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let h = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X"))?;
    let v = parse_hex_i128(h, true)?;
    let v = if neg { -v } else { v };
    Some(LNode::IntImm {
        value: i128_to_i64_bits(v)?,
        mods: Vec::new(),
    })
}

/// Consume optional `|`, `.mod` chain (`mod` = `[A-Za-z0-9_?]+`), and optional `|` after an atom.
fn parse_post_mods(cur: &mut Cursor<'_>, mods: &mut Vec<String>) {
    if matches!(cur.peek(), None | Some(b',') | Some(b';')) {
        return;
    }
    cur.skip_ws();
    if matches!(cur.peek(), None | Some(b',') | Some(b';')) {
        return;
    }
    let mut saw_bar = cur.eat(b'|');
    loop {
        let save = cur.pos;
        cur.skip_ws();
        if !cur.eat(b'.') {
            cur.pos = save;
            break;
        }
        cur.skip_ws();
        let tok = cur.read_word();
        if tok.is_empty() {
            cur.pos = save;
            break;
        }
        mods.push(tok.to_string());
    }
    if !saw_bar {
        let save = cur.pos;
        cur.skip_ws();
        saw_bar = cur.eat(b'|');
        if !saw_bar {
            cur.pos = save;
        }
    }
}

/// Match `.mod` chain starting at `b[j]` to `b.len()` where each mod starts with ASCII letter.
fn float_modiset_end(b: &[u8], mut j: usize) -> Option<usize> {
    while j < b.len() && b[j] == b'.' {
        let start = j + 1;
        if start >= b.len() || !is_mod_start(b[start]) {
            return None;
        }
        let mut e = start + 1;
        while e < b.len() && is_mod_cont(b[e]) {
            e += 1;
        }
        j = e;
    }
    Some(j)
}

#[inline]
fn at_operand_boundary(cur: &Cursor<'_>, idx: usize) -> bool {
    if idx >= cur.b.len() {
        return true;
    }
    let c = cur.b[idx];
    c.is_ascii_whitespace()
        || matches!(c, b',' | b';')
        || (c == b'/' && matches!(cur.b.get(idx + 1), Some(b'/') | Some(b'*')))
        || (c == b'(' && cur.b.get(idx + 1) == Some(&b'*'))
}

/// Try to scan a floating-point immediate (`1.5`, `-2`, `0.H0`, `1.e5.H1.B1`, `+INF`, `-QNAN`,
/// `+SNAN`, `-0f3f800000`) at the current cursor position.
fn try_parse_float(cur: &mut Cursor<'_>) -> Option<LNode> {
    let b = cur.b;
    let start = cur.pos;
    let rest = &b[start..];
    let first = *rest.first()?;
    if !(first.is_ascii_digit() || first == b'-' || first == b'+' || first == b'I') {
        return None;
    }

    // Extract candidate token up to boundary.
    let mut end = start;
    while end < b.len() && !at_operand_boundary(cur, end) {
        end += 1;
    }
    if end == start {
        return None;
    }
    let slice = &b[start..end];
    let s = std::str::from_utf8(slice).ok()?;

    // Helper: check if prefix length `plen` followed by valid `.mod` chain reaches `slice.len()`.
    let matches_with_mods = |plen: usize| -> bool {
        float_modiset_end(slice, plen) == Some(slice.len())
    };

    // 1. Named special floats: [+-]?INF, [+-](NAN|QNAN|SNAN) (sign required for NaN).
    for pre in ["+INF", "-INF", "INF"] {
        if s.starts_with(pre) && matches_with_mods(pre.len()) {
            cur.pos = end;
            return Some(LNode::FloatImm {
                text: s.to_string(),
            });
        }
    }
    for (pre, norm) in [
        ("+QNAN", "+NAN"),
        ("-QNAN", "-NAN"),
        ("+NAN", "+NAN"),
        ("-NAN", "-NAN"),
        ("+SNAN", "+SNAN"),
        ("-SNAN", "-SNAN"),
    ] {
        if s.starts_with(pre) && matches_with_mods(pre.len()) {
            cur.pos = end;
            let text = if pre != norm {
                format!("{norm}{}", &s[pre.len()..])
            } else {
                s.to_string()
            };
            return Some(LNode::FloatImm { text });
        }
    }

    // 2. Raw hex float: -?0[fF][0-9a-fA-F]+
    let u = s.strip_prefix('-').unwrap_or(s);
    if let Some(after_0f) = u.strip_prefix("0f").or_else(|| u.strip_prefix("0F")) {
        let hex_len = after_0f
            .bytes()
            .take_while(|c| c.is_ascii_hexdigit())
            .count();
        if hex_len > 0 {
            let plen = (s.len() - after_0f.len()) + hex_len;
            if matches_with_mods(plen) {
                cur.pos = end;
                return Some(LNode::FloatImm {
                    text: s.to_string(),
                });
            }
        }
    }

    // 3. Decimal float: -?\d+(\.\d*)?([eE][+-]?\d+)? (fraction & exponent yieldable to .mods).
    let mut j = 0usize;
    if slice.first() == Some(&b'-') {
        j += 1;
    }
    let d0 = j;
    while j < slice.len() && slice[j].is_ascii_digit() {
        j += 1;
    }
    if j == d0 {
        return None;
    }
    let int_end = j;
    // Reject hex integer literals (0x... / -0x...).
    if int_end < slice.len() && (slice[int_end] == b'x' || slice[int_end] == b'X') {
        return None;
    }
    let mut frac_end = int_end;
    if int_end < slice.len() && slice[int_end] == b'.' {
        let mut k = int_end + 1;
        while k < slice.len() && slice[k].is_ascii_digit() {
            k += 1;
        }
        frac_end = k;
    }

    // Try longest valid value first (frac+exp, frac, int+exp, int) so modifiers like `.H0`
    // or `.e` don't get eaten incorrectly while `1.e5.H1` keeps `1.e5`.
    for base in [frac_end, int_end] {
        if base < slice.len() && (slice[base] == b'e' || slice[base] == b'E') {
            let mut k = base + 1;
            if k < slice.len() && (slice[k] == b'+' || slice[k] == b'-') {
                k += 1;
            }
            let d1 = k;
            while k < slice.len() && slice[k].is_ascii_digit() {
                k += 1;
            }
            if k > d1 && matches_with_mods(k) {
                cur.pos = end;
                return Some(LNode::FloatImm {
                    text: s.to_string(),
                });
            }
        }
        if matches_with_mods(base) {
            cur.pos = end;
            return Some(LNode::FloatImm {
                text: s.to_string(),
            });
        }
    }

    None
}

/// Match `<RegType><Digits>` for indexed register files (the register types of nv_isa_solver's `p_IndexedPattern`).
fn match_indexed_reg(tok: &str) -> Option<(&'static str, &str)> {
    for rt in ["SBSET", "gsb", "SB", "SR", "UR", "UP", "B", "P", "R"] {
        if let Some(rest) = tok.strip_prefix(rt) {
            if !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()) {
                return Some((rt, rest));
            }
        }
    }
    None
}

/// Match constant-aliased register (`RZ`, `URZ`, `SRZ`, `PT`, `UPT`).
fn match_const_reg(tok: &str) -> Option<(&'static str, &'static str)> {
    match tok {
        "RZ" => Some(("R", "4294967295")),
        "URZ" => Some(("UR", "4294967295")),
        "SRZ" => Some(("SR", "4294967295")),
        "PT" => Some(("P", "7")),
        "UPT" => Some(("UP", "7")),
        _ => None,
    }
}

/// Match fail-closed `<kind>:0x<hex>` opaque raw decoder token.
fn try_parse_opaque_raw(word: &str, cur: &mut Cursor<'_>) -> Option<(String, String)> {
    if word.is_empty() || !(cur.starts_with(b":0x") || cur.starts_with(b":0X")) {
        return None;
    }
    cur.advance(3);
    let hstart = cur.pos;
    while cur.pos < cur.b.len() && cur.b[cur.pos].is_ascii_hexdigit() {
        cur.pos += 1;
    }
    if cur.pos == hstart {
        return None;
    }
    let hex = std::str::from_utf8(&cur.b[hstart..cur.pos]).ok()?;
    let val = u128::from_str_radix(hex, 16).ok()?;
    Some((word.to_string(), val.to_string()))
}

fn classify_reg_word(op: &str) -> Option<(String, String)> {
    if let Some((rt, id)) = match_const_reg(op) {
        return Some((rt.to_string(), id.to_string()));
    }
    if op.starts_with("???") {
        return Some(("SNF".to_string(), op.to_string()));
    }
    if let Some((rt, id)) = match_indexed_reg(op) {
        return Some((rt.to_string(), id.to_string()));
    }
    if let Some(rest) = op.strip_prefix("TEX_") {
        return Some(("TEX".to_string(), rest.to_string()));
    }
    if let Some(rest) = op.strip_prefix("SR_") {
        return Some(("SR".to_string(), rest.to_string()));
    }
    if let Some(rest) = op.strip_prefix("SM_") {
        return Some(("SM".to_string(), rest.to_string()));
    }
    if op == "Rpc" {
        return Some(("PC".to_string(), String::new()));
    }
    if op == "PR" {
        return Some(("P".to_string(), "R".to_string()));
    }
    if op == "UPR" {
        return Some(("UP".to_string(), "R".to_string()));
    }
    if matches!(op, "1D" | "2D" | "3D" | "4D") {
        return Some(("D".to_string(), op[..1].to_string()));
    }
    if op.len() >= 8
        && op.as_bytes()[..8]
            .iter()
            .all(|&c| matches!(c, b'P' | b'N' | b'Z' | b'p' | b'n' | b'z'))
    {
        return Some(("SWZ".to_string(), op.to_string()));
    }
    if matches!(op, "NAN" | "QNAN" | "SNAN") {
        return None;
    }
    if op.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
        && op
            .bytes()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'_')
    {
        return Some(("SNF".to_string(), op.to_string()));
    }
    None
}

fn parse_sigils(cur: &mut Cursor<'_>) -> Vec<String> {
    let mut pre = Vec::new();
    loop {
        cur.skip_ws();
        let tok = match cur.peek() {
            Some(b'!') => "cNOT",
            Some(b'-') => "cNEG",
            Some(b'|') => "cABS",
            Some(b'~') => "cINV",
            _ => break,
        };
        cur.advance(1);
        pre.push(tok.to_string());
    }
    pre
}

/// Parse `{d0,d1,...}` barrier-set mask into `SBSET<mask>`.
fn parse_sbset_cursor(cur: &mut Cursor<'_>, mods: Vec<String>) -> Option<LNode> {
    if !cur.eat(b'{') {
        return None;
    }
    let mut mask: u64 = 0;
    let mut cur_val: Option<u64> = None;
    loop {
        cur.skip_ws();
        match cur.peek()? {
            b'0'..=b'9' => {
                // A second number before a `,` or `}` (`{1 3}`) is refused, never merged.
                if cur_val.is_some() {
                    return None;
                }
                let mut v: u64 = 0;
                while let Some(c @ b'0'..=b'9') = cur.peek() {
                    cur.advance(1);
                    v = v.saturating_mul(10).saturating_add((c - b'0') as u64);
                }
                cur_val = Some(v);
            }
            b',' => {
                let v = cur_val.take()?;
                if v < 64 {
                    mask |= 1 << v;
                }
                cur.advance(1);
            }
            b'}' => {
                let v = cur_val.take()?;
                if v < 64 {
                    mask |= 1 << v;
                }
                cur.advance(1);
                break;
            }
            _ => return None,
        }
    }
    let mut all_mods = mods;
    parse_post_mods(cur, &mut all_mods);
    Some(LNode::Reg {
        reg_type: "SBSET".to_string(),
        ident: mask.to_string(),
        mods: all_mods,
        opaque_raw: false,
    })
}

/// Parse an indexed register token (address sub-term, `cx` bank, or `desc` bank).
fn parse_indexed_cursor(cur: &mut Cursor<'_>) -> Option<LNode> {
    let mut mods = parse_sigils(cur);
    cur.skip_ws();
    let word = cur.read_word();
    if word.is_empty() {
        return None;
    }
    parse_post_mods(cur, &mut mods);
    if word.starts_with("???") {
        return Some(LNode::Reg {
            reg_type: "SNF".to_string(),
            ident: word.to_string(),
            mods,
            opaque_raw: false,
        });
    }
    if let Some((rt, id)) = match_const_reg(word) {
        return Some(LNode::Reg {
            reg_type: rt.to_string(),
            ident: id.to_string(),
            mods,
            opaque_raw: false,
        });
    }
    let (rt, id) = match_indexed_reg(word)?;
    Some(LNode::Reg {
        reg_type: rt.to_string(),
        ident: id.to_string(),
        mods,
        opaque_raw: false,
    })
}

/// Parse `[term1 + term2 ...]` address expression.
fn parse_bracket_addr(cur: &mut Cursor<'_>, outer_mods: Vec<String>) -> Option<LNode> {
    if !cur.eat(b'[') {
        return None;
    }
    let mut subs = Vec::new();
    let mut expect_term = true;
    loop {
        cur.skip_ws();
        if cur.eat(b']') {
            break;
        }
        if !expect_term {
            if cur.eat(b'+') {
                expect_term = true;
                continue;
            }
            // Adjacent `-0x...` or `-<digits>` without `+` (e.g. `[R125-0x10]`).
            if cur.peek() == Some(b'-') {
                expect_term = true;
            } else {
                return None;
            }
        }
        cur.skip_ws();
        if cur.peek() == Some(b']') {
            continue;
        }
        if cur.eat(b'+') {
            continue;
        }
        // Inside brackets, `-0x...` and `-digits` form negative IntImm values directly.
        if cur.looks_like_hex_imm() {
            let neg = cur.eat(b'-');
            cur.advance(2); // 0x / 0X
            let hstart = cur.pos;
            while cur.pos < cur.b.len()
                && (cur.b[cur.pos].is_ascii_hexdigit() || cur.b[cur.pos] == b'_')
            {
                cur.pos += 1;
            }
            let h = std::str::from_utf8(&cur.b[hstart..cur.pos]).ok()?;
            let v = parse_hex_i128(h, true)?;
            let v = if neg { -v } else { v };
            subs.push(LNode::IntImm {
                value: i128_to_i64_bits(v)?,
                mods: Vec::new(),
            });
            expect_term = false;
            continue;
        }
        // Decimal integer inside brackets (e.g. `[R1+120]`, `c[0x0][992]`, `[R1+-8]`).
        let save = cur.pos;
        let neg = cur.eat(b'-');
        if cur.peek().is_some_and(|c| c.is_ascii_digit()) {
            let dstart = cur.pos;
            while cur.peek().is_some_and(|c| c.is_ascii_digit()) {
                cur.advance(1);
            }
            // Only treat as decimal immediate if followed by `+`, `-`, `]`, or whitespace.
            cur.skip_ws();
            if matches!(cur.peek(), Some(b'+') | Some(b'-') | Some(b']')) {
                let mut end = dstart;
                while end < cur.b.len() && cur.b[end].is_ascii_digit() {
                    end += 1;
                }
                let digits = std::str::from_utf8(&cur.b[dstart..end]).ok()?;
                let v = digits.parse::<i128>().ok()?;
                let v = if neg { -v } else { v };
                subs.push(LNode::IntImm {
                    value: i128_to_i64_bits(v)?,
                    mods: Vec::new(),
                });
                expect_term = false;
                continue;
            }
        }
        cur.pos = save;
        subs.push(parse_indexed_cursor(cur)?);
        expect_term = false;
    }
    let mut mods = outer_mods;
    parse_post_mods(cur, &mut mods);
    Some(LNode::Addr { subs, mods })
}

fn parse_const_mem(cur: &mut Cursor<'_>, cx: bool, pre_mods: Vec<String>) -> Option<LNode> {
    cur.skip_ws();
    if !cur.eat(b'[') {
        return None;
    }
    cur.skip_ws();
    let bank = if cx {
        parse_indexed_cursor(cur)?
    } else {
        // Hex or decimal integer bank index (`c[0x0][...]` or `c[0][...]`).
        let start = cur.pos;
        while cur.pos < cur.b.len() && cur.b[cur.pos] != b']' && !cur.b[cur.pos].is_ascii_whitespace()
        {
            cur.pos += 1;
        }
        let bstr = std::str::from_utf8(&cur.b[start..cur.pos]).ok()?;
        if bstr.starts_with("0x") || bstr.starts_with("0X") {
            parse_int_imm_str(bstr)?
        } else {
            parse_dec_imm(bstr)?
        }
    };
    cur.skip_ws();
    if !cur.eat(b']') {
        return None;
    }
    cur.skip_ws();
    let addr = parse_bracket_addr(cur, Vec::new())?;
    let mut mods = pre_mods;
    // Trailing post-mods after `c[..][..]` belong on ConstMem, not the inner Addr.
    let (addr, addr_mods) = match addr {
        LNode::Addr { subs, mods } => (LNode::Addr { subs, mods: Vec::new() }, mods),
        _ => return None,
    };
    mods.extend(addr_mods);
    Some(LNode::ConstMem {
        cx,
        bank: Box::new(bank),
        addr: Box::new(addr),
        mods,
    })
}

fn parse_desc(
    cur: &mut Cursor<'_>,
    g: bool,
    idesc: bool,
    pre_mods: Vec<String>,
) -> Option<LNode> {
    cur.skip_ws();
    if !cur.eat(b'[') {
        return None;
    }
    cur.skip_ws();
    let bank = parse_indexed_cursor(cur)?;
    match &bank {
        LNode::Reg { reg_type, mods, .. } if reg_type == "UR" && mods.is_empty() => {}
        _ => return None,
    }
    cur.skip_ws();
    if !cur.eat(b']') {
        return None;
    }
    cur.skip_ws();
    let mut mods = pre_mods;
    let addr = if cur.peek() == Some(b'[') {
        let a = parse_bracket_addr(cur, Vec::new())?;
        let (clean_addr, amods) = match a {
            LNode::Addr { subs, mods } => (LNode::Addr { subs, mods: Vec::new() }, mods),
            _ => unreachable!(),
        };
        mods.extend(amods);
        Some(Box::new(clean_addr))
    } else {
        parse_post_mods(cur, &mut mods);
        None
    };
    Some(LNode::Desc {
        g,
        idesc,
        bank: Box::new(bank),
        addr,
        mods,
    })
}

/// Parse one operand at the current cursor position.
pub(crate) fn parse_operand_cursor(cur: &mut Cursor<'_>) -> Option<LNode> {
    if !matches!(cur.peek(), Some(b'A'..=b'Z') | Some(b'0'..=b'9')) {
        cur.skip_ws();
    }
    let first = cur.peek()?;
    // Fast path for uppercase register / symbolic operands (excludes `INF`).
    if first.is_ascii_uppercase() && first != b'I' {
        let word = cur.read_word();
        if cur.starts_with(b":0x") || cur.starts_with(b":0X") {
            let (rt, raw_dec) = try_parse_opaque_raw(word, cur)?;
            let mut mods = Vec::new();
            parse_post_mods(cur, &mut mods);
            return Some(LNode::Reg {
                reg_type: rt,
                ident: raw_dec,
                mods,
                opaque_raw: true,
            });
        }
        let (rt, ident) = classify_reg_word(word)?;
        let mut mods = Vec::new();
        parse_post_mods(cur, &mut mods);
        return Some(LNode::Reg {
            reg_type: rt,
            ident,
            mods,
            opaque_raw: false,
        });
    }
    // Try float immediate before sigil splitting (`-0.5`, `-2`, `-0f...`, `+INF`, `-QNAN`, `+SNAN`).
    if let Some(fnode) = try_parse_float(cur) {
        return Some(fnode);
    }

    let pre_mods = parse_sigils(cur);
    cur.skip_ws();
    if cur.at_end() {
        return None;
    }

    // Brace barrier set `{0,1}` -> `SBSET3`.
    if cur.peek() == Some(b'{') {
        return parse_sbset_cursor(cur, pre_mods);
    }

    // Bracket address `[R2.64+0x10]`.
    if cur.peek() == Some(b'[') {
        return parse_bracket_addr(cur, pre_mods);
    }

    // Constant memory `c[...][...]` / `cx[...][...]`.
    if cur.starts_with(b"c[") {
        cur.advance(1);
        return parse_const_mem(cur, false, pre_mods);
    }
    if cur.starts_with(b"cx[") {
        cur.advance(2);
        return parse_const_mem(cur, true, pre_mods);
    }

    // Attribute memory `a[...]` (discards outer modifiers).
    if cur.starts_with(b"a[") {
        cur.advance(1);
        let addr = parse_bracket_addr(cur, Vec::new())?;
        let clean = match addr {
            LNode::Addr { subs, .. } => LNode::Addr {
                subs,
                mods: Vec::new(),
            },
            _ => unreachable!(),
        };
        return Some(LNode::Attr {
            addr: Box::new(clean),
        });
    }

    // Tensor memory `tmem[...]` (preserves trailing post-mods on inner Addr leaf).
    if cur.starts_with(b"tmem[") {
        cur.advance(4);
        let addr = parse_bracket_addr(cur, pre_mods)?;
        return Some(LNode::Tmem {
            addr: Box::new(addr),
        });
    }

    // Descriptors `desc[...]` / `gdesc[...]` / `idesc[...]`.
    if cur.starts_with(b"idesc[") {
        cur.advance(5);
        return parse_desc(cur, false, true, pre_mods);
    }
    if cur.starts_with(b"gdesc[") {
        cur.advance(5);
        return parse_desc(cur, true, false, pre_mods);
    }
    if cur.starts_with(b"desc[") {
        cur.advance(4);
        return parse_desc(cur, false, false, pre_mods);
    }

    // Hex integer immediate `0x...` / `0X...`.
    if cur.starts_with(b"0x") || cur.starts_with(b"0X") {
        cur.advance(2);
        let hstart = cur.pos;
        while cur.pos < cur.b.len()
            && (cur.b[cur.pos].is_ascii_hexdigit() || cur.b[cur.pos] == b'_')
        {
            cur.pos += 1;
        }
        let h = std::str::from_utf8(&cur.b[hstart..cur.pos]).ok()?;
        let v = parse_hex_i128(h, true)?;
        let value = i128_to_i64_bits(v)?;
        let mut mods = pre_mods;
        parse_post_mods(cur, &mut mods);
        return Some(LNode::IntImm { value, mods });
    }

    // Register, opaque raw `<kind>:0x<hex>`, or symbolic constant.
    let word = cur.read_word();
    if word.is_empty() {
        return None;
    }
    if cur.starts_with(b":0x") || cur.starts_with(b":0X") {
        let (rt, raw_dec) = try_parse_opaque_raw(word, cur)?;
        let mut mods = pre_mods;
        parse_post_mods(cur, &mut mods);
        return Some(LNode::Reg {
            reg_type: rt,
            ident: raw_dec,
            mods,
            opaque_raw: true,
        });
    }
    // Reject `descFoo` / `gdescFoo` malformed descriptors.
    if word.starts_with("desc") || word.starts_with("gdesc") || word.starts_with("idesc") {
        return None;
    }
    let (rt, ident) = classify_reg_word(word)?;
    let mut mods = pre_mods;
    parse_post_mods(cur, &mut mods);
    Some(LNode::Reg {
        reg_type: rt,
        ident,
        mods,
        opaque_raw: false,
    })
}

/// Parse a standalone operand string (used for schema `value_table` / `constant_text` lookups).
pub fn parse_operand(s: &str) -> Option<LNode> {
    let s = squeeze_spaces(s);
    let mut cur = Cursor::new(&s);
    let node = parse_operand_cursor(&mut cur)?;
    cur.skip_ws();
    if cur.at_end() {
        Some(node)
    } else {
        None
    }
}

/// Parse a standalone indexed register token (used for sub-operand `value_table` lookups).
pub fn parse_indexed_token(s: &str) -> Option<LNode> {
    let s = squeeze_spaces(s);
    let mut cur = Cursor::new(&s);
    cur.skip_ws();
    let node = parse_indexed_cursor(&mut cur)?;
    cur.skip_ws();
    if cur.at_end() {
        Some(node)
    } else {
        None
    }
}
