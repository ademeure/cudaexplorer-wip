// Copyright (c) 2026 Aroun Demeure
//! Clean-room JSON parser, insertion-ordered Map, and CPython marshal v4 encoder.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub struct FxHasher(u64);

const FX_K: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let v = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(FX_K);
            i += 8;
        }
        while i < bytes.len() {
            h = (h.rotate_left(5) ^ (bytes[i] as u64)).wrapping_mul(FX_K);
            i += 1;
        }
        self.0 = h;
    }
}

pub type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub type FxMap<K, V> = HashMap<K, V, FxBuildHasher>;

#[derive(Clone, Debug, PartialEq)]
pub struct Map {
    pub entries: Vec<(String, Value)>,
    index: Option<FxMap<String, usize>>,
}

impl Default for Map {
    fn default() -> Self {
        Self::new()
    }
}

impl Map {
    #[inline]
    pub fn new() -> Self {
        Self { entries: Vec::new(), index: None }
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            index: if cap > 8 {
                Some(HashMap::with_capacity_and_hasher(cap, FxBuildHasher::default()))
            } else {
                None
            },
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<&Value> {
        if let Some(ref idx) = self.index {
            idx.get(key).map(|&i| &self.entries[i].1)
        } else {
            self.entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        }
    }

    #[inline]
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        if let Some(ref idx) = self.index {
            idx.get(key).copied().map(move |i| &mut self.entries[i].1)
        } else {
            self.entries.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
        }
    }

    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    pub fn insert(&mut self, key: String, val: Value) {
        if let Some(ref mut idx) = self.index {
            if let Some(&pos) = idx.get(&key) {
                self.entries[pos].1 = val;
                return;
            }
            let pos = self.entries.len();
            idx.insert(key.clone(), pos);
            self.entries.push((key, val));
            return;
        }
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == &key) {
            *existing = val;
            return;
        }
        self.entries.push((key, val));
        if self.entries.len() > 8 {
            let mut idx = HashMap::with_capacity_and_hasher(self.entries.len(), FxBuildHasher::default());
            for (i, (k, _)) in self.entries.iter().enumerate() {
                idx.insert(k.clone(), i);
            }
            self.index = Some(idx);
        }
    }

    pub fn remove(&mut self, key: &str) -> Option<Value> {
        let pos = if let Some(ref idx) = self.index {
            idx.get(key).copied()?
        } else {
            self.entries.iter().position(|(k, _)| k == key)?
        };
        let (_k, v) = self.entries.remove(pos);
        if let Some(ref mut idx) = self.index {
            idx.clear();
            for (i, (k, _)) in self.entries.iter().enumerate() {
                idx.insert(k.clone(), i);
            }
        }
        Some(v)
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, (String, Value)> {
        self.entries.iter()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Value>),
    Object(Map),
}

impl Value {
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }

    #[inline]
    pub fn as_num_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object(&self) -> Option<&Map> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object()?.get(key)
    }

    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    #[inline]
    pub fn truthy(&self) -> bool {
        match self {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::Array(a) => !a.is_empty(),
            Value::Object(m) => !m.is_empty(),
        }
    }
}

/// Python's `x or {}` before a `.get` or `.items()`: None for an unset or falsy value, the object for an object, and
/// Err for any other value, on which Python raises.
pub fn or_object(x: Option<&Value>) -> Result<Option<&Map>, ()> {
    match x {
        Some(v) if v.truthy() => v.as_object().map(Some).ok_or(()),
        _ => Ok(None),
    }
}

pub fn same_without_contracts(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x.to_bits() == y.to_bits() || (x == y),
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(u, v)| same_without_contracts(u, v))
        }
        (Value::Object(x), Value::Object(y)) => {
            let mut kx: Vec<(&str, &Value)> = x
                .iter()
                .filter(|(k, _)| k != "contract" && k != "_contract")
                .map(|(k, v)| (k.as_str(), v))
                .collect();
            let mut ky: Vec<(&str, &Value)> = y
                .iter()
                .filter(|(k, _)| k != "contract" && k != "_contract")
                .map(|(k, v)| (k.as_str(), v))
                .collect();
            if kx.len() != ky.len() {
                return false;
            }
            kx.sort_unstable_by(|u, v| u.0.cmp(v.0));
            ky.sort_unstable_by(|u, v| u.0.cmp(v.0));
            kx.iter().zip(ky.iter()).all(|((k1, v1), (k2, v2))| {
                k1 == k2 && same_without_contracts(v1, v2)
            })
        }
        _ => false,
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\t' | b'\n' | b'\r' => self.i += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }

    fn err(&self, msg: &str) -> String {
        format!("JSON parse error at byte {}: {}", self.i, msg)
    }

    fn parse_val(&mut self) -> Result<Value, String> {
        if self.depth >= 256 {
            return Err(self.err("recursion limit exceeded"));
        }
        let c = self.peek().ok_or_else(|| self.err("unexpected EOF"))?;
        match c {
            b'n' => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(Value::Null)
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            b't' => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(Value::Bool(true))
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            b'f' => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(Value::Bool(false))
                } else {
                    Err(self.err("invalid literal"))
                }
            }
            b'"' => self.parse_str().map(Value::Str),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(self.err("unexpected byte")),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() {
            return Err(self.err("truncated \\u escape"));
        }
        let mut v: u16 = 0;
        for j in 0..4 {
            let d = match self.b[self.i + j] {
                b'0'..=b'9' => self.b[self.i + j] - b'0',
                b'a'..=b'f' => self.b[self.i + j] - b'a' + 10,
                b'A'..=b'F' => self.b[self.i + j] - b'A' + 10,
                _ => return Err(self.err("invalid hex in \\u escape")),
            };
            v = (v << 4) | (d as u16);
        }
        self.i += 4;
        Ok(v)
    }

    fn parse_str(&mut self) -> Result<String, String> {
        debug_assert_eq!(self.b[self.i], b'"');
        self.i += 1;
        let start = self.i;
        // Fast scan when no escapes are present.
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let s = std::str::from_utf8(&self.b[start..self.i])
                    .map_err(|_| self.err("invalid UTF-8"))?;
                self.i += 1;
                return Ok(s.to_owned());
            }
            if c == b'\\' || c < 0x20 {
                break;
            }
            self.i += 1;
        }
        if self.i >= self.b.len() {
            return Err(self.err("unterminated string"));
        }
        let prefix = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| self.err("invalid UTF-8"))?;
        let mut out = String::with_capacity(prefix.len() + 16);
        out.push_str(prefix);
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                self.i += 1;
                return Ok(out);
            }
            if c < 0x20 {
                return Err(self.err("control char in string"));
            }
            if c == b'\\' {
                self.i += 1;
                if self.i >= self.b.len() {
                    return Err(self.err("unterminated escape"));
                }
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u) {
                            if self.i + 2 <= self.b.len() && &self.b[self.i..self.i + 2] == b"\\u" {
                                self.i += 2;
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(self.err("invalid low surrogate"));
                                }
                                let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                                out.push(char::from_u32(cp).ok_or_else(|| self.err("bad surrogate"))?);
                            } else {
                                return Err(self.err("unpaired high surrogate"));
                            }
                        } else if (0xDC00..=0xDFFF).contains(&u) {
                            return Err(self.err("unpaired low surrogate"));
                        } else {
                            out.push(char::from_u32(u as u32).ok_or_else(|| self.err("bad unicode"))?);
                        }
                    }
                    _ => return Err(self.err("invalid escape")),
                }
            } else {
                let s_start = self.i;
                while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' && self.b[self.i] >= 0x20 {
                    self.i += 1;
                }
                let seg = std::str::from_utf8(&self.b[s_start..self.i])
                    .map_err(|_| self.err("invalid UTF-8"))?;
                out.push_str(seg);
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_num(&mut self) -> Result<Value, String> {
        let start = self.i;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        if self.i >= self.b.len() {
            return Err(self.err("invalid number"));
        }
        if self.b[self.i] == b'0' {
            self.i += 1;
        } else if self.b[self.i].is_ascii_digit() {
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        } else {
            return Err(self.err("invalid number"));
        }
        let mut is_float = false;
        if self.i < self.b.len() && self.b[self.i] == b'.' {
            is_float = true;
            self.i += 1;
            if self.i >= self.b.len() || !self.b[self.i].is_ascii_digit() {
                return Err(self.err("invalid fraction"));
            }
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if self.i < self.b.len() && (self.b[self.i] == b'e' || self.b[self.i] == b'E') {
            is_float = true;
            self.i += 1;
            if self.i < self.b.len() && (self.b[self.i] == b'+' || self.b[self.i] == b'-') {
                self.i += 1;
            }
            if self.i >= self.b.len() || !self.b[self.i].is_ascii_digit() {
                return Err(self.err("invalid exponent"));
            }
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        if is_float {
            let f: f64 = s.parse().map_err(|_| self.err("invalid float"))?;
            Ok(Value::Float(f))
        } else {
            // Python keeps an integer of any size exact, and a float would answer differently, so libtiming
            // refuses the file and the call is answered in Python
            s.parse::<i64>()
                .map(Value::Int)
                .map_err(|_| self.err("an integer beyond 64 bits, which libtiming does not read"))
        }
    }

    fn parse_array(&mut self) -> Result<Value, String> {
        self.i += 1;
        self.depth += 1;
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            self.depth -= 1;
            return Ok(Value::Array(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(Value::Array(arr));
                }
                _ => return Err(self.err("expected ',' or ']'")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value, String> {
        self.i += 1;
        self.depth += 1;
        let mut map = Map::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            self.depth -= 1;
            return Ok(Value::Object(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(self.err("expected object key"));
            }
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':'"));
            }
            self.i += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(Value::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}'")),
            }
        }
    }
}

pub fn parse(bytes: &[u8]) -> Result<Value, String> {
    let mut p = Parser { b: bytes, i: 0, depth: 0 };
    let val = p.parse_val()?;
    p.skip_ws();
    if p.i != bytes.len() {
        return Err(p.err("trailing data"));
    }
    Ok(val)
}

/// CPython marshal v4 encoder with string interning (`FLAG_REF`).
pub struct MarshalWriter {
    pub buf: Vec<u8>,
    /// each string written with FLAG_REF and its reference number, or None for a writer that flags none (plain)
    refs: Option<FxMap<String, u32>>,
}

impl MarshalWriter {
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(1024),
            refs: Some(HashMap::with_capacity_and_hasher(64, FxBuildHasher::default())),
        }
    }

    /// A writer whose bytes neither take nor make a reference, so they read the same wherever they are copied into
    /// another writer's stream (contract.rs keeps such bytes for every arch). Its strings are still interned on load.
    pub fn plain() -> Self {
        Self {
            buf: Vec::with_capacity(1024),
            refs: None,
        }
    }

    #[inline]
    pub fn write_none(&mut self) {
        self.buf.push(b'N');
    }

    #[inline]
    pub fn write_bool(&mut self, b: bool) {
        self.buf.push(if b { b'T' } else { b'F' });
    }

    #[inline]
    pub fn write_int(&mut self, v: i64) {
        if v >= i32::MIN as i64 && v <= i32::MAX as i64 {
            self.buf.push(b'i');
            self.buf.extend_from_slice(&(v as i32).to_le_bytes());
        } else {
            // TYPE_LONG ('l'): i32 signed digit count, then 15-bit little-endian digits.
            self.buf.push(b'l');
            let neg = v < 0;
            let mut mag = v.unsigned_abs();
            let mut digits: [u16; 5] = [0; 5];
            let mut n = 0usize;
            while mag > 0 {
                digits[n] = (mag & 0x7fff) as u16;
                mag >>= 15;
                n += 1;
            }
            let cnt = if neg { -(n as i32) } else { n as i32 };
            self.buf.extend_from_slice(&cnt.to_le_bytes());
            for &d in &digits[..n] {
                self.buf.extend_from_slice(&d.to_le_bytes());
            }
        }
    }

    #[inline]
    pub fn write_float(&mut self, f: f64) {
        self.buf.push(b'g');
        self.buf.extend_from_slice(&f.to_le_bytes());
    }

    pub fn write_str(&mut self, s: &str) {
        let flag = match self.refs.as_mut() {
            Some(refs) => {
                if let Some(&id) = refs.get(s) {
                    self.buf.push(b'r');
                    self.buf.extend_from_slice(&id.to_le_bytes());
                    return;
                }
                let id = refs.len() as u32;
                refs.insert(s.to_owned(), id);
                0x80
            }
            None => 0,
        };
        let bytes = s.as_bytes();
        if s.is_ascii() && bytes.len() < 256 {
            self.buf.push(flag | b'Z');
            self.buf.push(bytes.len() as u8);
            self.buf.extend_from_slice(bytes);
        } else if s.is_ascii() {
            self.buf.push(flag | b'a');
            self.buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            self.buf.extend_from_slice(bytes);
        } else {
            self.buf.push(flag | b'u');
            self.buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            self.buf.extend_from_slice(bytes);
        }
    }

    pub fn write_value(&mut self, v: &Value) {
        match v {
            Value::Null => self.write_none(),
            Value::Bool(b) => self.write_bool(*b),
            Value::Int(i) => self.write_int(*i),
            Value::Float(f) => self.write_float(*f),
            Value::Str(s) => self.write_str(s),
            Value::Array(a) => {
                self.buf.push(b'[');
                self.buf.extend_from_slice(&(a.len() as u32).to_le_bytes());
                for item in a {
                    self.write_value(item);
                }
            }
            Value::Object(m) => {
                self.buf.push(b'{');
                for (k, val) in m.iter() {
                    self.write_str(k);
                    self.write_value(val);
                }
                self.buf.push(b'0');
            }
        }
    }
}
