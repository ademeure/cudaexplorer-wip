// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! A minimal JSON reader and string escaper for `cuda-edit` documents (`cuda-edit/line-map@1`,
//! `cuda-edit/compose@1`) and CLI JSON outputs. The crate takes no dependencies, and input
//! documents need only objects, arrays, strings, integers, booleans and null, so a number with a
//! fraction or an exponent is refused, and so is an object that names one key twice. Every error
//! names the document (`what`, such as "line map JSON").

use std::fmt::Write;
use std::io;

/// Format `s` as a quoted JSON string, escaping control characters and quotes.
pub fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// One JSON value. Objects keep their fields in document order.
pub(crate) enum Value {
    Null,
    /// A boolean; no document reads its value yet.
    Bool,
    Num(i64),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

/// Parse a whole document: one value, then nothing but whitespace.
pub(crate) fn parse(text: &str, what: &'static str) -> io::Result<Value> {
    let mut p = Parser {
        b: text.as_bytes(),
        pos: 0,
        what,
    };
    let v = p.value(0)?;
    p.ws();
    if p.pos != p.b.len() {
        return Err(p.err("trailing bytes after the document"));
    }
    Ok(v)
}

/// The value of `key` in an object's fields, if it is there.
pub(crate) fn get<'v>(fields: &'v [(String, Value)], key: &str) -> Option<&'v Value> {
    fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
    what: &'static str,
}

impl Parser<'_> {
    fn err(&self, m: impl std::fmt::Display) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, format!("{}: {m}", self.what))
    }
    fn ws(&mut self) {
        while matches!(self.b.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }
    fn expect(&mut self, c: u8) -> io::Result<()> {
        self.ws();
        if self.b.get(self.pos) == Some(&c) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err(format!("expected `{}` at byte {}", c as char, self.pos)))
        }
    }
    /// Read the 4 hex digits of a `\u` escape.
    fn hex4(&mut self) -> io::Result<u32> {
        let h = self
            .b
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| self.err("bad \\u escape"))?;
        self.pos += 4;
        let t = std::str::from_utf8(h).map_err(|_| self.err("bad \\u escape"))?;
        u32::from_str_radix(t, 16).map_err(|_| self.err("bad \\u escape"))
    }
    fn value(&mut self, depth: u32) -> io::Result<Value> {
        if depth > 16 {
            return Err(self.err("nesting too deep"));
        }
        self.ws();
        match self.b.get(self.pos) {
            Some(b'{') => {
                self.pos += 1;
                let mut fields = Vec::new();
                self.ws();
                if self.b.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Ok(Value::Obj(fields));
                }
                loop {
                    self.ws();
                    let key = match self.value(depth + 1)? {
                        Value::Str(s) => s,
                        _ => return Err(self.err("object key must be a string")),
                    };
                    // a duplicate key would leave the reader to pick one of two values silently
                    if fields.iter().any(|(k, _)| *k == key) {
                        return Err(self.err(format!("duplicate key `{key}` in one object")));
                    }
                    self.expect(b':')?;
                    let v = self.value(depth + 1)?;
                    fields.push((key, v));
                    self.ws();
                    match self.b.get(self.pos) {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(Value::Obj(fields));
                        }
                        _ => return Err(self.err("expected `,` or `}`")),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                let mut items = Vec::new();
                self.ws();
                if self.b.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Ok(Value::Arr(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.ws();
                    match self.b.get(self.pos) {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(Value::Arr(items));
                        }
                        _ => return Err(self.err("expected `,` or `]`")),
                    }
                }
            }
            Some(b'"') => {
                self.pos += 1;
                let mut s = String::new();
                loop {
                    // Quote and backslash are ASCII, so a run of other bytes ends on a character
                    // boundary and can be copied whole.
                    let start = self.pos;
                    while matches!(self.b.get(self.pos), Some(c) if *c != b'"' && *c != b'\\') {
                        self.pos += 1;
                    }
                    if self.pos > start {
                        let piece = std::str::from_utf8(&self.b[start..self.pos])
                            .map_err(|_| self.err("invalid UTF-8 in string"))?;
                        s.push_str(piece);
                    }
                    let c = *self
                        .b
                        .get(self.pos)
                        .ok_or_else(|| self.err("unterminated string"))?;
                    self.pos += 1;
                    if c == b'"' {
                        return Ok(Value::Str(s));
                    }
                    // c is a backslash: decode one escape.
                    let e = *self.b.get(self.pos).ok_or_else(|| self.err("bad escape"))?;
                    self.pos += 1;
                    match e {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let ch = if (0xD800..0xDC00).contains(&hi) {
                                // High surrogate: a low surrogate must follow.
                                if self.b.get(self.pos..self.pos + 2) != Some(&b"\\u"[..]) {
                                    return Err(self.err("lone surrogate in \\u escape"));
                                }
                                self.pos += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(self.err("bad surrogate pair"));
                                }
                                let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                char::from_u32(cp).ok_or_else(|| self.err("bad surrogate pair"))?
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return Err(self.err("lone surrogate in \\u escape"));
                            } else {
                                // 4 hex digits outside the surrogate range
                                // always name a valid scalar.
                                char::from_u32(hi).unwrap_or('\u{fffd}')
                            };
                            s.push(ch);
                        }
                        _ => return Err(self.err("unknown escape")),
                    }
                }
            }
            Some(b't') if self.b[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(Value::Bool)
            }
            Some(b'f') if self.b[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(Value::Bool)
            }
            Some(b'n') if self.b[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(Value::Null)
            }
            Some(c) if *c == b'-' || c.is_ascii_digit() => {
                let start = self.pos;
                if self.b[self.pos] == b'-' {
                    self.pos += 1;
                }
                while matches!(self.b.get(self.pos), Some(d) if d.is_ascii_digit()) {
                    self.pos += 1;
                }
                if matches!(self.b.get(self.pos), Some(b'.' | b'e' | b'E')) {
                    return Err(self.err("only integers are accepted"));
                }
                let txt = std::str::from_utf8(&self.b[start..self.pos])
                    .map_err(|_| self.err("invalid ASCII byte in integer"))?;
                txt.parse::<i64>()
                    .map(Value::Num)
                    .map_err(|_| self.err("integer out of range"))
            }
            _ => Err(self.err(format!("unexpected byte at {}", self.pos))),
        }
    }
}
