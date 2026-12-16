//! The ISA viewer's native schema store (Python side: sass-isa/tools/viewerstore.py).
//!
//! Python keeps a JSON file's bytes and asks this library where each member of an object is, so it
//! parses one variant (or one PTX head) at a time with its own json module, and every value a
//! caller sees is the one `json.loads` of the whole file would give. At load the library checks the
//! whole file and refuses one that Python could read otherwise (`Parser`), which Python then loads
//! itself. The library also answers the scan the viewer runs over every variant, `/api/isa_search`
//! (viewerstore.isa_search_py). For the Encoding lab it reads a variant with its large value
//! tables left in the file (`slim_json`) and scans one such table for the values a query can use
//! (`table_json`), so Python makes no object per value of a table of 196,662 values. For a JSON
//! shape that Python treats in a way this port does not copy (a non-ASCII name, a float where an
//! int is read, a type Python would raise on), it refuses the variant, the table or the query and
//! Python answers it.
//!
//! It has no dependencies: its own JSON reader keeps each object's members in file order. Every
//! function reads a buffer Python owns and keeps nothing; Python frees each answer with
//! viewerstore_free. Python compares the embedded source with the checkout's lib.rs, so keep the
//! crate in this file.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Python's viewerstore.ABI must equal this.
pub const ABI: u32 = 3;
/// The sha256 of the Python this file ports (`python3 tools/viewerstore.py --write`).
pub const REF_SHA: &str = include_str!("../REF_SHA");
static SRC: &str = include_str!("lib.rs");
/// Arrays and objects nested deeper than this are refused (Python's json reads deeper ones, or
/// raises RecursionError), which also bounds the reader's recursion.
const MAX_DEPTH: usize = 64;
/// The most digits of an int that a load accepts: Python's int digit limit is off or at least
/// this (sys.set_int_max_str_digits refuses 1 to 639), so Python reads every int accepted.
const MAX_INT_DIGITS: usize = 640;
/// The one key of a large value table's stand-in in a slim variant (viewerstore.py TABLE_KEY).
const TABLE_KEY: &str = "<viewerstore.table>";

type Refusal = String;

// ---- JSON, as Python's json module reads it ---------------------------------------------------

/// A JSON value. An object keeps its members in file order.
enum Json<'a> {
    Null,
    Bool(bool),
    /// an int, None past 128 bits (Python reads any length; the scans refuse one)
    Int(Option<i128>),
    Float(f64),
    Str(Cow<'a, str>),
    Arr(Vec<Json<'a>>),
    Obj(Obj<'a>),
}

/// An object's members, in file order.
struct Obj<'a>(Vec<(Cow<'a, str>, Json<'a>)>);

impl<'a> Obj<'a> {
    /// The value of `key` (a checked file holds each key of an object once).
    fn get(&self, key: &str) -> Option<&Json<'a>> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

impl<'a> Json<'a> {
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&Obj<'a>> {
        match self {
            Json::Obj(o) => Some(o),
            _ => None,
        }
    }

    fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// The JSON text of an answer (ints, strings, bools, null, arrays and objects).
    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(Some(i)) => {
                let _ = write!(out, "{i}");
            }
            Json::Int(None) | Json::Float(_) => unreachable!("an answer holds no float or big int"),
            Json::Str(s) => write_str(s, out),
            Json::Arr(a) => {
                out.push('[');
                for (n, v) in a.iter().enumerate() {
                    if n > 0 {
                        out.push(',');
                    }
                    v.write(out);
                }
                out.push(']');
            }
            Json::Obj(o) => {
                out.push('{');
                for (n, (k, v)) in o.0.iter().enumerate() {
                    if n > 0 {
                        out.push(',');
                    }
                    write_str(k, out);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn text<'x>(s: impl Into<String>) -> Json<'x> {
    Json::Str(Cow::Owned(s.into()))
}

fn int<'x>(i: impl Into<i128>) -> Json<'x> {
    Json::Int(Some(i.into()))
}

fn answer_text(v: &Json) -> String {
    let mut out = String::new();
    v.write(&mut out);
    out
}

/// A reader of the JSON text b[i..end]. It reads what Python's json module reads, the same way:
/// `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?` numbers, an int without fraction or exponent;
/// strings without raw control characters and with the escapes `\" \\ \/ \b \f \n \r \t \uXXXX`;
/// whitespace ` \t\n\r`. It refuses what Python reads otherwise or this port does not: NaN and
/// Infinity, a lone surrogate, nesting past MAX_DEPTH. With `check` (the whole file, at load) it
/// also refuses bytes that are not UTF-8 (a BOM too), a key given twice in one object, an int of
/// more than MAX_INT_DIGITS digits and a float Python reads as infinity; without it (a span of a
/// file checked at load) it only finds where values start and end.
struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    end: usize,
    check: bool,
    depth: usize,
    /// with `check`, the keys of the object open at each depth (each list reused)
    keys: Vec<Vec<Cow<'a, str>>>,
}

impl<'a> Parser<'a> {
    fn new(b: &'a [u8], start: usize, end: usize, check: bool) -> Result<Self, Refusal> {
        let span = b.get(start..end).ok_or("span out of range")?;
        if check {
            std::str::from_utf8(span).map_err(|e| format!("not UTF-8 ({e})"))?;
        }
        Ok(Parser { b, i: start, end, check, depth: 0, keys: Vec::new() })
    }

    fn at(&self, j: usize) -> Option<u8> {
        if j < self.end {
            Some(self.b[j])
        } else {
            None
        }
    }

    fn peek(&self) -> Option<u8> {
        self.at(self.i)
    }

    fn refuse<T>(&self, what: &str) -> Result<T, Refusal> {
        Err(format!("{what} at byte {}", self.i))
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: u8) -> Result<(), Refusal> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            self.refuse(&format!("expected {:?}", c as char))
        }
    }

    /// Nothing but whitespace is left (json.loads reads one value).
    fn finish(&mut self) -> Result<(), Refusal> {
        self.ws();
        if self.i == self.end {
            Ok(())
        } else {
            self.refuse("data after the value")
        }
    }

    fn enter(&mut self) -> Result<(), Refusal> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return self.refuse(&format!("nesting deeper than {MAX_DEPTH}"));
        }
        Ok(())
    }

    /// Walks the object here: `each(self, key)` reads each member's value.
    fn object(&mut self, mut each: impl FnMut(&mut Self, Cow<'a, str>) -> Result<(), Refusal>)
              -> Result<(), Refusal> {
        self.eat(b'{')?;
        self.enter()?;
        let level = self.depth - 1;
        if self.check {
            if self.keys.len() <= level {
                self.keys.resize_with(level + 1, Vec::new);
            }
            self.keys[level].clear();
        }
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
        } else {
            loop {
                self.ws();
                let key = self.string()?;
                if self.check {
                    self.keys[level].push(key.clone());
                }
                self.ws();
                self.eat(b':')?;
                self.ws();
                each(self, key)?;
                self.ws();
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        break;
                    }
                    _ => return self.refuse("expected ',' or '}'"),
                }
            }
        }
        if self.check {
            let keys = &mut self.keys[level];
            keys.sort_unstable();
            if let Some(w) = keys.windows(2).find(|w| w[0] == w[1]) {
                return Err(format!("the key {:?} twice in one object, before byte {}", w[0], self.i));
            }
        }
        self.depth -= 1;
        Ok(())
    }

    /// Walks the array here: `each(self)` reads each item.
    fn array(&mut self, mut each: impl FnMut(&mut Self) -> Result<(), Refusal>)
             -> Result<(), Refusal> {
        self.eat(b'[')?;
        self.enter()?;
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
        } else {
            loop {
                self.ws();
                each(self)?;
                self.ws();
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b']') => {
                        self.i += 1;
                        break;
                    }
                    _ => return self.refuse("expected ',' or ']'"),
                }
            }
        }
        self.depth -= 1;
        Ok(())
    }

    /// Passes over the value here (checking it with `check`): its span.
    fn skip(&mut self) -> Result<(usize, usize), Refusal> {
        let start = self.i;
        match self.peek() {
            Some(b'{') => self.object(|p, _key| p.skip().map(|_| ()))?,
            Some(b'[') => self.array(|p| p.skip().map(|_| ()))?,
            Some(b'"') if self.check => {
                self.string()?;
            }
            Some(b'"') => self.skip_string()?,
            Some(b'-' | b'0'..=b'9') if self.check => {
                self.number()?;
            }
            Some(b'-' | b'0'..=b'9') => {
                // a number of a checked file, passed over without parsing it
                while matches!(self.peek(), Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            Some(b't') => self.literal(b"true")?,
            Some(b'f') => self.literal(b"false")?,
            Some(b'n') => self.literal(b"null")?,
            _ => return self.refuse("expected a JSON value"),
        }
        Ok((start, self.i))
    }

    /// Reads the value here.
    fn read(&mut self) -> Result<Json<'a>, Refusal> {
        Ok(match self.peek() {
            Some(b'{') => {
                let mut members = Vec::new();
                self.object(|p, key| {
                    members.push((key, p.read()?));
                    Ok(())
                })?;
                Json::Obj(Obj(members))
            }
            Some(b'[') => {
                let mut items = Vec::new();
                self.array(|p| {
                    items.push(p.read()?);
                    Ok(())
                })?;
                Json::Arr(items)
            }
            Some(b'"') => Json::Str(self.string()?),
            Some(b'-' | b'0'..=b'9') => self.number()?,
            Some(b't') => {
                self.literal(b"true")?;
                Json::Bool(true)
            }
            Some(b'f') => {
                self.literal(b"false")?;
                Json::Bool(false)
            }
            Some(b'n') => {
                self.literal(b"null")?;
                Json::Null
            }
            _ => return self.refuse("expected a JSON value"),
        })
    }

    fn literal(&mut self, word: &[u8]) -> Result<(), Refusal> {
        if self.b[self.i..self.end].starts_with(word) {
            self.i += word.len();
            Ok(())
        } else {
            self.refuse("expected a JSON value")
        }
    }

    fn digits(&mut self) {
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
    }

    fn number(&mut self) -> Result<Json<'a>, Refusal> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        let first = self.i;
        match self.peek() {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => self.digits(),
            _ => return self.refuse("expected a JSON value"), // -Infinity, or a lone '-'
        }
        let int_digits = self.i - first;
        let mut float = false;
        if self.peek() == Some(b'.') && self.at(self.i + 1).is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
            self.digits();
            float = true;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            let mut j = self.i + 1;
            if matches!(self.at(j), Some(b'+' | b'-')) {
                j += 1;
            }
            if self.at(j).is_some_and(|c| c.is_ascii_digit()) {
                self.i = j;
                self.digits();
                float = true;
            }
        }
        // ASCII by construction
        let literal = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        if float {
            let f: f64 = literal.parse().map_err(|_| format!("a bad number {literal:?}"))?;
            if self.check && !f.is_finite() {
                return self.refuse("a number Python reads as infinity");
            }
            Ok(Json::Float(f))
        } else {
            if self.check && int_digits > MAX_INT_DIGITS {
                return self.refuse(&format!("an int of more than {MAX_INT_DIGITS} digits"));
            }
            Ok(Json::Int(literal.parse::<i128>().ok()))
        }
    }

    fn utf8(&self, start: usize, end: usize) -> Result<&'a str, Refusal> {
        std::str::from_utf8(&self.b[start..end]).map_err(|_| format!("not UTF-8 at byte {start}"))
    }

    /// The string here, its escapes decoded.
    fn string(&mut self) -> Result<Cow<'a, str>, Refusal> {
        self.eat(b'"')?;
        let start = self.i;
        loop {
            match self.peek() {
                None => return self.refuse("an unterminated string"),
                Some(b'"') => {
                    let s = self.utf8(start, self.i)?;
                    self.i += 1;
                    return Ok(Cow::Borrowed(s));
                }
                Some(b'\\') => break,
                Some(c) if c < 0x20 => return self.refuse("a control character in a string"),
                Some(_) => self.i += 1,
            }
        }
        let mut out = String::from(self.utf8(start, self.i)?);
        loop {
            match self.peek() {
                None => return self.refuse("an unterminated string"),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(Cow::Owned(out));
                }
                Some(b'\\') => {
                    self.i += 1;
                    let c = match self.peek() {
                        Some(b'"') => '"',
                        Some(b'\\') => '\\',
                        Some(b'/') => '/',
                        Some(b'b') => '\u{8}',
                        Some(b'f') => '\u{c}',
                        Some(b'n') => '\n',
                        Some(b'r') => '\r',
                        Some(b't') => '\t',
                        Some(b'u') => {
                            self.i += 1;
                            let c = self.unicode()?;
                            out.push(c);
                            continue;
                        }
                        _ => return self.refuse("a bad escape"),
                    };
                    self.i += 1;
                    out.push(c);
                }
                Some(c) if c < 0x20 => return self.refuse("a control character in a string"),
                Some(_) => {
                    let run = self.i;
                    while matches!(self.peek(), Some(c) if c != b'"' && c != b'\\' && c >= 0x20) {
                        self.i += 1;
                    }
                    out.push_str(self.utf8(run, self.i)?);
                }
            }
        }
    }

    /// The character of the \uXXXX escape here (after its `u`), a surrogate pair read whole.
    fn unicode(&mut self) -> Result<char, Refusal> {
        let hi = self.hex4()?;
        if (0xDC00..0xE000).contains(&hi) {
            return self.refuse("a lone surrogate");
        }
        if (0xD800..0xDC00).contains(&hi) {
            if self.peek() == Some(b'\\') && self.at(self.i + 1) == Some(b'u') {
                self.i += 2;
                let lo = self.hex4()?;
                if (0xDC00..0xE000).contains(&lo) {
                    let c = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                    return char::from_u32(c).ok_or_else(|| "a bad surrogate pair".to_string());
                }
            }
            return self.refuse("a lone surrogate");
        }
        char::from_u32(hi).ok_or_else(|| "a bad \\u escape".to_string())
    }

    fn hex4(&mut self) -> Result<u32, Refusal> {
        let mut v = 0;
        for _ in 0..4 {
            let d = match self.peek() {
                Some(c @ b'0'..=b'9') => c - b'0',
                Some(c @ b'a'..=b'f') => c - b'a' + 10,
                Some(c @ b'A'..=b'F') => c - b'A' + 10,
                _ => return self.refuse("a bad \\u escape"),
            };
            v = v * 16 + d as u32;
            self.i += 1;
        }
        Ok(v)
    }

    /// Passes over the string here, in a span of a checked file.
    fn skip_string(&mut self) -> Result<(), Refusal> {
        self.eat(b'"')?;
        loop {
            // to the next quote or backslash in one search, not a byte at a time
            match self.b[self.i..self.end].iter().position(|&c| c == b'"' || c == b'\\') {
                None => return self.refuse("an unterminated string"),
                Some(n) if self.b[self.i + n] == b'"' => {
                    self.i += n + 1;
                    return Ok(());
                }
                Some(n) => self.i = (self.i + n + 2).min(self.end), // the escaped byte too
            }
        }
    }
}

/// The members of the JSON object at buf[start..end] (whitespace around it allowed), as (key,
/// value start, value end) in file order; with `check`, the whole of it checked (Parser).
fn members(buf: &[u8], start: usize, end: usize, check: bool)
           -> Result<Vec<(Cow<'_, str>, usize, usize)>, Refusal> {
    let mut p = Parser::new(buf, start, end, check)?;
    p.ws();
    if p.peek() != Some(b'{') {
        return p.refuse("not a JSON object");
    }
    let mut out = Vec::new();
    p.object(|p, key| {
        let (s, e) = p.skip()?;
        out.push((key, s, e));
        Ok(())
    })?;
    p.finish()?;
    Ok(out)
}

/// The span of the `key` member of the value at buf[s..e]: Some(None) without one, None when the
/// value is not an object.
fn field(buf: &[u8], s: usize, e: usize, key: &str) -> Result<Option<Option<(usize, usize)>>, Refusal> {
    let mut p = Parser::new(buf, s, e, false)?;
    if p.peek() != Some(b'{') {
        return Ok(None);
    }
    let mut found = None;
    p.object(|p, k| {
        let span = p.skip()?;
        if k == key {
            found = Some(span);
        }
        Ok(())
    })?;
    Ok(Some(found))
}

// ---- Python's view of a JSON value -----------------------------------------------------------

/// Python's bool() of a JSON value.
fn truthy(v: &Json) -> bool {
    match v {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Int(i) => *i != Some(0), // past 128 bits it is not 0
        Json::Float(f) => *f != 0.0,
        Json::Str(s) => !s.is_empty(),
        Json::Arr(a) => !a.is_empty(),
        Json::Obj(o) => !o.0.is_empty(),
    }
}

/// An int as Python's int() reads a JSON int; anything else refuses (int() of a float, a string
/// or a bool reads it otherwise, or raises).
fn py_int(v: &Json) -> Result<i128, Refusal> {
    match v {
        Json::Int(Some(i)) => Ok(*i),
        Json::Int(None) => Err("an int past 128 bits".into()),
        Json::Float(_) => Err("a float where an int is read".into()),
        _ => Err("a non-int where an int is read".into()),
    }
}

/// `x or []` iterated, each item a dict (Python calls .get on it).
fn dicts<'b, 'a>(v: Option<&'b Json<'a>>) -> Result<Vec<&'b Obj<'a>>, Refusal> {
    match v.filter(|x| truthy(x)) {
        None => Ok(Vec::new()),
        Some(Json::Arr(a)) => a
            .iter()
            .map(|x| x.as_obj().ok_or_else(|| Refusal::from("a list item is not an object")))
            .collect(),
        Some(_) => Err("a truthy non-list where a list is read".into()),
    }
}

/// `x or []` iterated, each item any value.
fn items<'b, 'a>(v: Option<&'b Json<'a>>) -> Result<&'b [Json<'a>], Refusal> {
    match v.filter(|x| truthy(x)) {
        None => Ok(&[]),
        Some(Json::Arr(a)) => Ok(a),
        Some(_) => Err("a truthy non-list where a list is read".into()),
    }
}

/// `str(x or "")` for a string or a falsy value; anything else refuses (Python's str() of it).
fn str_or_empty<'b>(v: Option<&'b Json>) -> Result<&'b str, Refusal> {
    match v.filter(|x| truthy(x)) {
        None => Ok(""),
        Some(Json::Str(s)) => Ok(s),
        Some(_) => Err("a truthy non-string where a string is read".into()),
    }
}

/// Text this port cases and splits as Python does: ASCII (str.upper and str.lower map some other
/// characters to ASCII ones) and without a newline (`$` in _SUPPRESSED_RE matches before one).
fn plain_text(s: &str) -> Result<&str, Refusal> {
    if s.is_ascii() && !s.contains('\n') {
        Ok(s)
    } else {
        Err("non-ASCII text or a newline".into())
    }
}

/// `hay.to_ascii_lowercase().contains(lower)` for an ASCII-lowercased `lower`, without the copy.
fn contains_lower(hay: &str, lower: &str) -> bool {
    let (h, n) = (hay.as_bytes(), lower.as_bytes());
    n.is_empty() || h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

// ---- a value's tokens (modcombo._value_tokens) ---------------------------------------------------

/// modcombo._suppressed: `^(?:INVALID\d*|UNKNOWN\d*|\?.*)$` on plain text, which is also what
/// modcombo.choice_is_clean's `^(?:INVALID\d*|UNKNOWN\d*|\?+.*)$` matches (both BAKED in
/// viewerstore.py).
fn suppressed(tok: &str) -> bool {
    if tok.starts_with('?') {
        return true;
    }
    ["INVALID", "UNKNOWN"].iter().any(|pre| {
        tok.strip_prefix(pre).is_some_and(|rest| rest.bytes().all(|b| b.is_ascii_digit()))
    })
}

/// The dotted parts of `name` that modcombo._value_tokens upper-cases into its tokens, in order,
/// a repeated part each time it stands.
fn token_parts(name: &str, faithful: bool, compound: bool, per_component: bool)
               -> Result<impl Iterator<Item = &str>, Refusal> {
    if !name.is_empty() {
        plain_text(name)?;
    }
    let none = name.is_empty() || (!faithful && suppressed(name));
    let whole = compound || !per_component;
    Ok(name.split('.').filter(move |part| {
        !none && !part.is_empty() && (whole || faithful || !suppressed(part))
    }))
}

// ---- the Encoding lab's large value tables (viewerstore.Table, modcombo.TableCarrier) ----------

/// Where the slim walk stands, for the one place a value table may be left in the file: the
/// `values` member of a modifier group at a path modcombo.carriers reads a group from, which are
/// the variant's `modifier_groups`, and an operand's or a sub-operand's `modifier_group`,
/// `extra_modifier_groups` and `flags`. Everything else is written whole (Place::Kept): the lab
/// keeps members such as a `when` as they are, whatever they hold, and a group named inside one
/// is no group of the variant's.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Variant,
    Operands,
    Operand,
    SubOperands,
    SubOperand,
    Groups,
    Group,
    Values,
    Kept,
}

impl Place {
    /// Where the member `key` of an object at `self` stands.
    fn member(self, key: &str) -> Place {
        match (self, key) {
            (Place::Variant, "modifier_groups") => Place::Groups,
            (Place::Variant, "operands") => Place::Operands,
            (Place::Operand, "sub_operands") => Place::SubOperands,
            (Place::Operand | Place::SubOperand, "modifier_group") => Place::Group,
            (Place::Operand | Place::SubOperand, "extra_modifier_groups" | "flags") => {
                Place::Groups
            }
            (Place::Group, "values") => Place::Values,
            _ => Place::Kept,
        }
    }

    /// Where an element of an array at `self` stands.
    fn element(self) -> Place {
        match self {
            Place::Operands => Place::Operand,
            Place::SubOperands => Place::SubOperand,
            Place::Groups => Place::Group,
            _ => Place::Kept,
        }
    }
}

/// Writes the value at `p` to `out` as it is in the file, except a group's `values` member
/// (Place::Values) that is an object of `min` members or more, each a string under a key that is
/// its int's own text (table_raw), which becomes {TABLE_KEY: [start, end, members]}.
fn slim_value<'a>(p: &mut Parser<'a>, place: Place, min: usize, out: &mut String)
                  -> Result<(), Refusal> {
    match p.peek() {
        Some(b'{') => {
            if place == Place::Values {
                let start = p.i;
                let (mut n, mut plain) = (0usize, true);
                p.object(|p, key| {
                    n += 1;
                    plain &= table_raw(&key).is_ok() && p.peek() == Some(b'"');
                    p.skip().map(|_| ())
                })?;
                if n >= min && plain {
                    let _ = write!(out, "{{\"{TABLE_KEY}\":[{start},{},{n}]}}", p.i);
                    return Ok(());
                }
                p.i = start; // a small table is written member by member, as any object
            }
            out.push('{');
            let mut first = true;
            p.object(|p, key| {
                if key == TABLE_KEY {
                    return Err("a member with the table stand-in's key".into());
                }
                if !first {
                    out.push(',');
                }
                first = false;
                write_str(&key, out);
                out.push(':');
                slim_value(p, place.member(&key), min, out)
            })?;
            out.push('}');
        }
        Some(b'[') => {
            out.push('[');
            let mut first = true;
            p.array(|p| {
                if !first {
                    out.push(',');
                }
                first = false;
                slim_value(p, place.element(), min, out)
            })?;
            out.push(']');
        }
        _ => {
            let (s, e) = p.skip()?;
            out.push_str(p.utf8(s, e)?);
        }
    }
    Ok(())
}

/// JSON: the variant at buf[s..e] with its large value tables left in the file (slim_value).
fn slim_json(buf: &[u8], s: usize, e: usize, min: usize) -> Result<String, Refusal> {
    let mut p = Parser::new(buf, s, e, false)?;
    p.ws();
    if p.peek() != Some(b'{') {
        return p.refuse("a variant that is not an object");
    }
    let mut out = String::new();
    slim_value(&mut p, Place::Variant, min, &mut out)?;
    Ok(out)
}

/// A value table's key as modcombo reads it, int(raw), when it is that int's own decimal text.
/// Python's int() also reads "07", " 7" and "+7", which may name one value twice: refused.
fn table_raw(key: &str) -> Result<i64, Refusal> {
    let digits = key.strip_prefix('-').unwrap_or(key);
    let own = !digits.is_empty()
        && digits.len() <= 18
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'))
        && key != "-0";
    if !own {
        return Err("a value key that is not its int's own decimal text".into());
    }
    key.parse::<i64>().map_err(|e| e.to_string())
}

/// `part.upper() == token` for an ASCII `part`.
fn upper_is(part: &str, token: &str) -> bool {
    part.len() == token.len()
        && part.bytes().zip(token.bytes()).all(|(p, t)| p.to_ascii_uppercase() == t)
}

/// `part.upper()`, without a copy when it is upper-case already.
fn upper(part: &str) -> Cow<'_, str> {
    if part.bytes().any(|b| b.is_ascii_lowercase()) {
        Cow::Owned(part.to_ascii_uppercase())
    } else {
        Cow::Borrowed(part)
    }
}

/// What a table scan is asked (viewerstore.Table.scan writes it).
struct TableAsk {
    faithful: bool,
    compound: bool,
    per_component: bool,
    /// tokens whose values are wanted, upper-cased by Python; at most 64
    want: Vec<String>,
    /// leave out a value that prints a reserved token (modcombo.choice_is_clean)
    clean_only: bool,
    /// values kept per subset of `want`, the fewest tokens then the lowest raw first
    top: usize,
    /// the field's bits, for the first value the table does not name
    width: u32,
    vocab: bool,
    naming: bool,
    printed: bool,
    get: Option<i64>,
}

impl TableAsk {
    fn read(ask: &[u8]) -> Result<Self, Refusal> {
        let mut p = Parser::new(ask, 0, ask.len(), true)?;
        p.ws();
        let o = match p.read()? {
            Json::Obj(o) => o,
            _ => return Err("a table request that is not an object".into()),
        };
        p.finish()?;
        let flag = |key: &str| o.get(key).is_some_and(truthy);
        let num = |key: &str| match o.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(v) => py_int(v).map(Some),
        };
        let mut want = Vec::new();
        for t in items(o.get("want"))? {
            want.push(t.as_str().ok_or("a wanted token that is not a string")?.to_string());
        }
        if want.len() > 64 {
            return Err("more than 64 wanted tokens".into());
        }
        let small = |v: Option<i128>, what: &str| {
            usize::try_from(v.unwrap_or(0)).map_err(|_| format!("a bad {what}"))
        };
        Ok(TableAsk {
            faithful: flag("faithful"),
            compound: flag("compound"),
            per_component: flag("per_component"),
            want,
            clean_only: flag("clean_only"),
            top: small(num("top")?, "top")?,
            width: small(num("width")?, "width")?.min(64) as u32,
            vocab: flag("vocab"),
            naming: flag("naming"),
            printed: flag("printed"),
            get: match num("get")? {
                None => None,
                Some(v) => Some(i64::try_from(v).map_err(|_| "a bad get".to_string())?),
            },
        })
    }
}

/// The values of a table that print one subset of the wanted tokens.
#[derive(Default)]
struct TableSubset<'a> {
    /// (tokens printed, raw, name) of the `top` first by (tokens printed, raw)
    top: Vec<(usize, i64, Cow<'a, str>)>,
    /// every token those values print (asked with `printed`)
    printed: BTreeSet<String>,
}

/// JSON: what the Encoding lab reads of the value table at buf[s..e], the `values` object of a
/// modifier group, without making a Python object per value (modcombo.TableCarrier reads the
/// answer; modcombo.Carrier is the same reading of a table held as choices):
/// {"n": values, "quiet": the raw that silences the group (the lowest with an empty name, else the
/// lowest that prints no token) or null, "unlisted": the lowest raw of the field that no value
/// names, or null, "subsets": [[wanted tokens printed, [[raw, name], ...], [every token those
/// values print] or null], ...], "best": the most wanted tokens one value prints, "names": the
/// distinct non-empty names (with `naming`), "naming": {"first": the first 24 distinct names that
/// print a wanted token, by raw, "total": how many, "sha": sha256 of them sorted, each as
/// `<length>:<name>`}, "vocab": [[token, its spelling in the lowest raw that prints it], ...] in
/// the order a walk of the values by raw first meets each token, "got": the name of the raw
/// `get`, or null}.
fn table_json(buf: &[u8], s: usize, e: usize, ask: &[u8]) -> Result<String, Refusal> {
    let ask = TableAsk::read(ask)?;
    let mut p = Parser::new(buf, s, e, false)?;
    p.ws();
    if p.peek() != Some(b'{') {
        return p.refuse("a value table that is not an object");
    }
    let mut n = 0usize;
    let (mut quiet_name, mut quiet_tokens): (Option<i64>, Option<i64>) = (None, None);
    let mut listed = vec![false; 1 << ask.width.min(16)];
    let mut subsets: HashMap<u64, TableSubset> = HashMap::new();
    let mut best = 0u32;
    let mut names: HashSet<Cow<str>> = HashSet::new();
    let mut naming: HashMap<Cow<str>, i64> = HashMap::new();
    let mut vocab: HashMap<String, (i64, usize, String)> = HashMap::new();
    let mut got: Option<Cow<str>> = None;
    let lower = |slot: &mut Option<i64>, raw: i64| {
        if slot.map_or(true, |old| raw < old) {
            *slot = Some(raw);
        }
    };
    p.object(|p, key| {
        let raw = table_raw(&key)?;
        if p.peek() != Some(b'"') {
            return Err("a value name that is not a string".into());
        }
        let name = p.string()?;
        n += 1;
        let (mut printed, mut mask, mut dirty) = (0usize, 0u64, false);
        for part in token_parts(&name, ask.faithful, ask.compound, ask.per_component)? {
            printed += 1;
            dirty |= suppressed(&upper(part));
            for (i, token) in ask.want.iter().enumerate() {
                if upper_is(part, token) {
                    mask |= 1 << i;
                }
            }
        }
        if name.is_empty() {
            lower(&mut quiet_name, raw);
        }
        if printed == 0 {
            lower(&mut quiet_tokens, raw);
        }
        if let Some(slot) = usize::try_from(raw).ok().and_then(|x| listed.get_mut(x)) {
            *slot = true;
        }
        if ask.get == Some(raw) {
            got = Some(name.clone());
        }
        if ask.naming && !name.is_empty() {
            names.insert(name.clone());
        }
        if ask.vocab {
            let parts = token_parts(&name, ask.faithful, ask.compound, ask.per_component)?;
            // suggest._position_alphabets: the name's last part that upper-cases to a token,
            // read once for a name that brings a new token
            let mut spelled: Option<HashMap<Cow<str>, &str>> = None;
            for (at, part) in parts.enumerate() {
                let token = upper(part);
                // the lowest raw that prints the token, and the token's first place in its name
                if vocab.get(token.as_ref()).is_some_and(|(old, _, _)| *old <= raw) {
                    continue;
                }
                let spelling = spelled
                    .get_or_insert_with(|| name.split('.').map(|x| (upper(x), x)).collect())
                    .get(token.as_ref())
                    .copied();
                vocab.insert(token.into_owned(), (raw, at, spelling.unwrap_or(part).to_string()));
            }
        }
        if mask == 0 || (ask.clean_only && dirty) {
            return Ok(());
        }
        best = best.max(mask.count_ones());
        if ask.naming && !name.is_empty() {
            let first = naming.entry(name.clone()).or_insert(raw);
            *first = (*first).min(raw);
        }
        let sub = subsets.entry(mask).or_default();
        if ask.printed {
            for part in token_parts(&name, ask.faithful, ask.compound, ask.per_component)? {
                let token = upper(part);
                if !sub.printed.contains(token.as_ref()) {
                    sub.printed.insert(token.into_owned());
                }
            }
        }
        sub.top.push((printed, raw, name));
        if sub.top.len() > ask.top {
            let worst = (0..sub.top.len()).max_by_key(|&i| (sub.top[i].0, sub.top[i].1)).unwrap();
            sub.top.swap_remove(worst);
        }
        Ok(())
    })?;
    p.finish()?;

    let tokens = |mask: u64| -> Vec<Json> {
        ask.want.iter().enumerate().filter(|(i, _)| mask >> i & 1 == 1)
            .map(|(_, t)| text(t.as_str())).collect()
    };
    let mut rows = Vec::new();
    for (mask, mut sub) in subsets {
        sub.top.sort_by_key(|(printed, raw, _)| (*printed, *raw));
        rows.push(Json::Arr(vec![
            Json::Arr(tokens(mask)),
            Json::Arr(sub.top.into_iter()
                      .map(|(_, raw, name)| Json::Arr(vec![int(raw), Json::Str(name)])).collect()),
            if ask.printed {
                Json::Arr(sub.printed.into_iter().map(text).collect())
            } else {
                Json::Null
            },
        ]));
    }
    let opt = |v: Option<i64>| v.map_or(Json::Null, int);
    let mut out = vec![
        (Cow::Borrowed("n"), int(n as u64)),
        (Cow::Borrowed("quiet"), opt(quiet_name.or(quiet_tokens))),
        (Cow::Borrowed("unlisted"), opt(listed.iter().position(|x| !x).map(|x| x as i64))),
        (Cow::Borrowed("subsets"), Json::Arr(rows)),
        (Cow::Borrowed("best"), int(best)),
        (Cow::Borrowed("got"), got.map_or(Json::Null, Json::Str)),
    ];
    if ask.naming {
        let mut by_raw: Vec<(i64, &str)> = naming.iter().map(|(k, raw)| (*raw, k.as_ref())).collect();
        by_raw.sort_unstable();
        let mut sorted: Vec<&str> = naming.keys().map(|k| k.as_ref()).collect();
        sorted.sort_unstable();
        let mut joined = String::new();
        for name in &sorted {
            let _ = write!(joined, "{}:{name}", name.len());
        }
        out.push((Cow::Borrowed("names"), int(names.len() as u64)));
        out.push((Cow::Borrowed("naming"), Json::Obj(Obj(vec![
            (Cow::Borrowed("first"),
             Json::Arr(by_raw.iter().take(24).map(|(_, name)| text(*name)).collect())),
            (Cow::Borrowed("total"), int(naming.len() as u64)),
            (Cow::Borrowed("sha"), text(sha256_hex(joined.as_bytes()))),
        ]))));
    }
    if ask.vocab {
        // in the order a walk of the values by raw first meets each token
        let mut words: Vec<((i64, usize), String, String)> =
            vocab.into_iter().map(|(t, (raw, at, sp))| ((raw, at), t, sp)).collect();
        words.sort_unstable();
        out.push((Cow::Borrowed("vocab"), Json::Arr(
            words.into_iter().map(|(_, t, sp)| Json::Arr(vec![text(t), text(sp)])).collect())));
    }
    Ok(answer_text(&Json::Obj(Obj(out))))
}

/// hashlib.sha256(data).hexdigest().
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            v = [t1.wrapping_add(s0.wrapping_add(maj)), v[0], v[1], v[2], v[3].wrapping_add(t1),
                 v[4], v[5], v[6]];
        }
        for (x, y) in h.iter_mut().zip(v) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

// ---- /api/isa_search (viewerstore.isa_search_py) ----------------------------------------------

#[derive(Default)]
struct SearchGroup {
    role: String,
    group_id: String,
    values: BTreeSet<String>,
    n_variants: u64,
    role_match: bool,
    ins_keys: Vec<(String, String)>,
    ik_seen: HashSet<String>,
    bits: BTreeSet<(i128, i128)>,
}

#[derive(Default)]
struct SearchMnemonic {
    name_match: bool,
    variant_count: u64,
    tokens: BTreeSet<String>,
    groups: Vec<SearchGroup>,
    group_at: HashMap<(String, String), usize>,
}

/// viewerstore.grp_bits(g).
fn grp_bits(g: &Obj) -> Result<Vec<(i128, i128)>, Refusal> {
    if let Some(Json::Arr(b)) = g.get("bits") {
        if !b.is_empty() {
            let mut out = Vec::new();
            for w in b {
                if let Json::Arr(w) = w {
                    if w.len() >= 2 {
                        out.push((py_int(&w[0])?, py_int(&w[1])?));
                    }
                }
            }
            return Ok(out);
        }
    }
    let start = g.get("start").filter(|v| !v.is_null());
    let len = g.get("len").filter(|v| !v.is_null());
    match (start, len) {
        (Some(s), Some(l)) => Ok(vec![(py_int(s)?, py_int(l)?)]),
        _ => Ok(Vec::new()),
    }
}

/// A group id as isa_search_py prints it: a string as is, None as "", an int in decimal.
fn group_id(v: Option<&Json>) -> Result<String, Refusal> {
    match v {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => Ok(plain_text(s)?.to_string()),
        Some(Json::Bool(b)) => Ok(if *b { "True" } else { "False" }.to_string()),
        Some(n @ (Json::Int(_) | Json::Float(_))) => Ok(py_int(n)?.to_string()),
        Some(_) => Err("a group id that is a list or an object".into()),
    }
}

/// What isa_search_py reads of one modifier group, read as the walk passes it: the group with only
/// its role, id, bits, start and len (group_id and grp_bits read them), the string values of its
/// `values` object that hold `ql`, and why Python must answer, when a value is not plain text or
/// the item is not an object. That refusal waits for search_variant, since Python reads no group
/// of a variant without a base_name. A schema's `values` objects are most of its bytes, so they
/// are never built as Json.
struct SearchGroupRead<'a> {
    group: Obj<'a>,
    matches: Vec<Cow<'a, str>>,
    refused: Option<Refusal>,
}

fn search_group<'a>(p: &mut Parser<'a>, ql: &str) -> Result<SearchGroupRead<'a>, Refusal> {
    let mut read = SearchGroupRead { group: Obj(Vec::new()), matches: Vec::new(), refused: None };
    if p.peek() != Some(b'{') {
        p.skip()?;
        read.refused = Some("a list item is not an object".into());
        return Ok(read);
    }
    p.object(|p, key| {
        let k: &str = &key;
        if matches!(k, "role" | "id" | "bits" | "start" | "len") {
            read.group.0.push((key, p.read()?));
        } else if k == "values" && p.peek() == Some(b'{') {
            p.object(|p, _value_key| {
                if p.peek() != Some(b'"') {
                    p.skip()?;
                    return Ok(());
                }
                let s = p.string()?;
                match plain_text(&s) {
                    Ok(t) if contains_lower(t, ql) => read.matches.push(s),
                    Ok(_) => {}
                    Err(why) => read.refused = read.refused.take().or(Some(why)),
                }
                Ok(())
            })?;
        } else {
            p.skip()?;
        }
        Ok(())
    })?;
    Ok(read)
}

/// One variant's part of isa_search_py: its matches added to `agg`, keyed by mnemonic. `v` holds
/// the variant's base_name and ins_key, and its modifier_groups when they are not a list; `groups`
/// are the groups of a list, as search_group read them.
fn search_variant(agg: &mut HashMap<String, SearchMnemonic>, ql: &str, vk: &str, v: &Obj,
                  groups: &[SearchGroupRead]) -> Result<(), Refusal> {
    let base = plain_text(str_or_empty(v.get("base_name"))?)?;
    if base.is_empty() {
        return Ok(());
    }
    let name_hit = contains_lower(base, ql);
    // modifier_groups that are not a list: none when falsy, a refusal when truthy
    dicts(v.get("modifier_groups"))?;
    // (role, group id, matching values, role hit, bits)
    let mut hits: Vec<(&str, String, Vec<&str>, bool, Vec<(i128, i128)>)> = Vec::new();
    for read in groups {
        if let Some(why) = &read.refused {
            return Err(why.clone());
        }
        let g = &read.group;
        let role = plain_text(str_or_empty(g.get("role"))?)?;
        let gid = group_id(g.get("id"))?;
        let role_hit = contains_lower(role, ql)
            || (!gid.is_empty() && contains_lower(&gid, ql));
        let mvals: Vec<&str> = read.matches.iter().map(|s| s.as_ref()).collect();
        if !mvals.is_empty() || role_hit {
            hits.push((role, gid, mvals, role_hit, grp_bits(g)?));
        }
    }
    if !(name_hit || !hits.is_empty()) {
        return Ok(());
    }
    let ik = match v.get("ins_key").filter(|x| truthy(x)) {
        None => vk.to_string(),
        Some(Json::Str(s)) => s.to_string(),
        Some(_) => return Err("an ins_key that is not a string".into()),
    };
    let a = agg.entry(base.to_string()).or_default();
    a.variant_count += 1;
    a.name_match |= name_hit;
    for (role, gid, mvals, role_hit, bits) in hits {
        let key = (role.to_string(), gid.clone());
        let i = match a.group_at.get(&key) {
            Some(&i) => i,
            None => {
                a.groups.push(SearchGroup { role: key.0.clone(), group_id: gid, ..Default::default() });
                a.group_at.insert(key, a.groups.len() - 1);
                a.groups.len() - 1
            }
        };
        let ge = &mut a.groups[i];
        ge.n_variants += 1;
        ge.bits.extend(bits);
        if ge.ik_seen.insert(ik.clone()) {
            ge.ins_keys.push((ik.clone(), vk.to_string()));
        }
        if role_hit {
            ge.role_match = true;
            if !role.is_empty() {
                a.tokens.insert(role.to_string());
            }
        }
        for val in mvals {
            ge.values.insert(val.to_string());
            for seg in val.replace(':', ".").split('.') {
                if contains_lower(seg, ql) {
                    a.tokens.insert(seg.to_string());
                }
            }
        }
    }
    Ok(())
}

/// The matching mnemonics of isa_search_py, sorted and not truncated, as JSON rows
/// [mnemonic, name_match, variant_count, tokens, [[role, group_id, values, values_total,
/// n_variants, role_match, [[ik, vk], ...], ins_keys_total, bits], ...]]. The variants are walked
/// once, each read for the three members isa_search_py reads (base_name, ins_key and
/// modifier_groups, a list of them read by search_group) and passed over for the rest.
fn isa_search_json(buf: &[u8], start: usize, end: usize, q: &str) -> Result<String, Refusal> {
    let ql = plain_text(q)?.to_ascii_lowercase();
    let mut agg: HashMap<String, SearchMnemonic> = HashMap::new();
    let mut p = Parser::new(buf, start, end, false)?;
    p.ws();
    if p.peek() != Some(b'{') {
        return p.refuse("not a JSON object");
    }
    p.object(|p, vk| {
        if p.peek() != Some(b'{') {
            return Err(format!("variant {vk:?}: a variant that is not an object"));
        }
        let (mut v, mut groups) = (Obj(Vec::new()), Vec::new());
        p.object(|p, key| {
            let k: &str = &key;
            if k == "modifier_groups" && p.peek() == Some(b'[') {
                p.array(|p| {
                    groups.push(search_group(p, &ql)?);
                    Ok(())
                })?;
            } else if matches!(k, "base_name" | "ins_key" | "modifier_groups") {
                v.0.push((key, p.read()?));
            } else {
                p.skip()?;
            }
            Ok(())
        }).map_err(|why| format!("variant {vk:?}: {why}"))?;
        search_variant(&mut agg, &ql, &vk, &v, &groups)
    })?;
    p.finish()?;
    // (sort key, row): not name_match, -len(tokens[:16]), mnemonic
    let mut out: Vec<((bool, i64, String), Json)> = Vec::new();
    for (base, mut a) in agg {
        a.groups.sort_by(|x, y| {
            (y.n_variants, &x.role, &x.group_id).cmp(&(x.n_variants, &y.role, &y.group_id))
        });
        let groups: Vec<Json> = a.groups.iter().map(|ge| {
            Json::Arr(vec![
                text(ge.role.clone()),
                text(ge.group_id.clone()),
                Json::Arr(ge.values.iter().take(80).map(|s| text(s.clone())).collect()),
                int(ge.values.len() as u64),
                int(ge.n_variants),
                Json::Bool(ge.role_match),
                Json::Arr(ge.ins_keys.iter().take(24)
                          .map(|(ik, vk)| Json::Arr(vec![text(ik.clone()), text(vk.clone())]))
                          .collect()),
                int(ge.ins_keys.len() as u64),
                Json::Arr(ge.bits.iter().take(16)
                          .map(|&(s, l)| Json::Arr(vec![int(s), int(l)])).collect()),
            ])
        }).collect();
        let tokens: Vec<Json> = a.tokens.iter().take(16).map(|t| text(t.clone())).collect();
        let key = (!a.name_match, -(tokens.len() as i64), base.clone());
        out.push((key, Json::Arr(vec![
            text(base), Json::Bool(a.name_match), int(a.variant_count), Json::Arr(tokens),
            Json::Arr(groups),
        ])));
    }
    out.sort_by(|x, y| x.0.cmp(&y.0));
    Ok(answer_text(&Json::Arr(out.into_iter().map(|(_, row)| row).collect())))
}

// ---- the C ABI ---------------------------------------------------------------------------------

/// A buffer this library allocated: Python copies it and frees it with viewerstore_free.
#[repr(C)]
pub struct Buf {
    ptr: *mut u8,
    len: usize,
}

unsafe fn put(out: *mut Buf, s: String) {
    let mut b = s.into_bytes().into_boxed_slice();
    let len = b.len();
    let ptr = b.as_mut_ptr();
    std::mem::forget(b);
    *out = Buf { ptr, len };
}

/// Runs `f` and writes its text to `out`: 0 an answer, 1 a refusal (its reason), 2 a panic.
unsafe fn answer<F: FnOnce() -> Result<String, Refusal>>(out: *mut Buf, f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(s)) => {
            put(out, s);
            0
        }
        Ok(Err(why)) => {
            put(out, why);
            1
        }
        Err(_) => {
            put(out, "panic in libviewerstore".to_string());
            2
        }
    }
}

unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if len == 0 { &[] } else { std::slice::from_raw_parts(ptr, len) }
}

#[no_mangle]
pub extern "C" fn viewerstore_abi() -> u32 {
    ABI
}

/// The 64 hex digits of REF_SHA into `out` (65 bytes, zeroed by Python).
#[no_mangle]
pub unsafe extern "C" fn viewerstore_ref_sha(out: *mut u8) {
    let s = REF_SHA.trim().as_bytes();
    std::ptr::copy_nonoverlapping(s.as_ptr(), out, s.len().min(64));
}

/// This file as built, which Python compares with the checkout's lib.rs.
#[no_mangle]
pub unsafe extern "C" fn viewerstore_src(len: *mut usize) -> *const u8 {
    *len = SRC.len();
    SRC.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn viewerstore_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

/// The members of the object at buf[start..end] as JSON [[key, value start, value end], ...],
/// the whole span checked when `check` is not 0 (a file at load).
#[no_mangle]
pub unsafe extern "C" fn viewerstore_members(buf: *const u8, len: usize, start: usize, end: usize,
                                             check: i32, out: *mut Buf) -> i32 {
    let buf = bytes(buf, len);
    answer(out, || {
        let rows = members(buf, start, end, check != 0)?
            .into_iter()
            .map(|(k, s, e)| Json::Arr(vec![Json::Str(k), int(s as u64), int(e as u64)]))
            .collect();
        Ok(answer_text(&Json::Arr(rows)))
    })
}

/// For each value span (`spans`: n pairs of start, end) of a checked file, the span of its `key`
/// member, as JSON [[start, end], null (no such member) or false (not an object), ...].
#[no_mangle]
pub unsafe extern "C" fn viewerstore_field(buf: *const u8, len: usize, spans: *const u64, n: usize,
                                           key: *const u8, key_len: usize, out: *mut Buf) -> i32 {
    let buf = bytes(buf, len);
    let spans: &[u64] = if n == 0 { &[] } else { std::slice::from_raw_parts(spans, 2 * n) };
    let key = bytes(key, key_len);
    answer(out, || {
        let key = std::str::from_utf8(key).map_err(|e| e.to_string())?;
        let mut got = Vec::with_capacity(n);
        for pair in spans.chunks_exact(2) {
            got.push(match field(buf, pair[0] as usize, pair[1] as usize, key)? {
                Some(Some((s, e))) => Json::Arr(vec![int(s as u64), int(e as u64)]),
                Some(None) => Json::Null,
                None => Json::Bool(false),
            });
        }
        Ok(answer_text(&Json::Arr(got)))
    })
}

/// isa_search_json over the variants object at buf[start..end] of a checked file.
#[no_mangle]
pub unsafe extern "C" fn viewerstore_isa_search(buf: *const u8, len: usize, start: usize, end: usize,
                                                q: *const u8, q_len: usize, out: *mut Buf) -> i32 {
    let buf = bytes(buf, len);
    let q = bytes(q, q_len);
    answer(out, || {
        let q = std::str::from_utf8(q).map_err(|e| e.to_string())?;
        isa_search_json(buf, start, end, q)
    })
}

/// slim_json of the variant at buf[start..end] of a checked file: a value table of `min` members
/// or more stays in the file.
#[no_mangle]
pub unsafe extern "C" fn viewerstore_slim(buf: *const u8, len: usize, start: usize, end: usize,
                                          min: usize, out: *mut Buf) -> i32 {
    let buf = bytes(buf, len);
    answer(out, || slim_json(buf, start, end, min))
}

/// table_json of the value table at buf[start..end] of a checked file, for the JSON request `ask`.
#[no_mangle]
pub unsafe extern "C" fn viewerstore_table(buf: *const u8, len: usize, start: usize, end: usize,
                                           ask: *const u8, ask_len: usize, out: *mut Buf) -> i32 {
    let buf = bytes(buf, len);
    let ask = bytes(ask, ask_len);
    answer(out, || table_json(buf, start, end, ask))
}
