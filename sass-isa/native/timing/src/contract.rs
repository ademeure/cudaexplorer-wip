// Copyright (c) 2026 Aroun Demeure
//! Clean-room pickle subset parser, MD5, and contract Floors/pair evaluator.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, Mutex, OnceLock};

use crate::json::{self, or_object, FxBuildHasher, FxMap, MarshalWriter, Value};
use crate::law::float_to_int;
use crate::roles::SALIENT;
use crate::store::{FileIdent, TimingStore, RACY_NS_DEFAULT};

const POSITIONS_SCHEMA: &str = "sass-isa/timing_contract_positions@3";
const STRONG_MIN_N: i64 = 30;
const CLASSES: &[&str] = &["raw", "war", "waw"];

// ---------------------------------------------------------------------------
// Clean-room MD5 (RFC 1321)
// ---------------------------------------------------------------------------

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

pub fn md5_hex(data: &[u8]) -> String {
    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 8) / 64 + 1) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_le_bytes());
    for chunk in padded.chunks_exact(64) {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = if i < 16 {
                ((b & c) | ((!b) & d), i)
            } else if i < 32 {
                ((d & b) | ((!d) & c), (5 * i + 1) % 16)
            } else if i < 48 {
                (b ^ c ^ d, (3 * i + 5) % 16)
            } else {
                (c ^ (b | (!d)), (7 * i) % 16)
            };
            let tmp = d;
            d = c;
            c = b;
            b = b.wrapping_add(a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g]).rotate_left(MD5_S[i]));
            a = tmp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = String::with_capacity(32);
    for w in [a0, b0, c0, d0] {
        for b in w.to_le_bytes() {
            out.push(char::from(b"0123456789abcdef"[(b >> 4) as usize]));
            out.push(char::from(b"0123456789abcdef"[(b & 0xf) as usize]));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Minimal clean-room Pickle v0-v5 parser (plain containers/scalars only)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Pkl {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    Tuple(Rc<Vec<Pkl>>),
    List(Rc<std::cell::RefCell<Vec<Pkl>>>),
    Dict(Rc<std::cell::RefCell<Vec<(Pkl, Pkl)>>>),
}

type PklDict = Rc<std::cell::RefCell<Vec<(Pkl, Pkl)>>>;

impl Pkl {
    fn as_str(&self) -> Option<&str> {
        match self {
            Pkl::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Python's truth value of the object.
    fn truthy(&self) -> bool {
        match self {
            Pkl::None => false,
            Pkl::Bool(b) => *b,
            Pkl::Int(i) => *i != 0,
            Pkl::Float(f) => *f != 0.0,
            Pkl::Str(s) => !s.is_empty(),
            Pkl::Tuple(t) => !t.is_empty(),
            Pkl::List(l) => !l.borrow().is_empty(),
            Pkl::Dict(d) => !d.borrow().is_empty(),
        }
    }
}

/// Whether Python can hash a pickled dict key: a list or a dict, or a tuple that holds one, raises when the pickle is
/// loaded.
fn pkl_hashable(k: &Pkl) -> bool {
    match k {
        Pkl::List(_) | Pkl::Dict(_) => false,
        Pkl::Tuple(t) => t.iter().all(pkl_hashable),
        _ => true,
    }
}

/// A pickled key in a form that is equal exactly where Python's keys are equal: 1, 1.0 and True are one key, as are
/// 0 and -0.0. A NaN, which Python matches by identity alone, refuses.
fn pkl_key(k: &Pkl) -> Result<String, String> {
    Ok(match k {
        Pkl::None => "N".to_owned(),
        Pkl::Bool(b) => format!("i{}", i64::from(*b)),
        Pkl::Int(i) => format!("i{i}"),
        Pkl::Float(f) if f.is_nan() => return Err("a NaN dict key, which libtiming does not read".to_owned()),
        Pkl::Float(f) => float_to_int(*f).map_or_else(|| format!("f{}", f.to_bits()), |i| format!("i{i}")),
        Pkl::Str(s) => format!("s{}:{s}", s.len()),
        Pkl::Tuple(t) => {
            let mut out = String::from("(");
            for x in t.iter() {
                out.push_str(&pkl_key(x)?);
                out.push(',');
            }
            out.push(')');
            out
        }
        Pkl::List(_) | Pkl::Dict(_) => return Err("an unhashable dict key, which libtiming does not read".to_owned()),
    })
}

/// A pickled dict's items as Python's dict holds them: a key set twice keeps its first place and its last value
///.
fn pkl_items(d: &[(Pkl, Pkl)]) -> Result<Vec<(&Pkl, &Pkl)>, String> {
    let mut at: HashMap<String, usize> = HashMap::with_capacity(d.len());
    let mut out: Vec<(&Pkl, &Pkl)> = Vec::with_capacity(d.len());
    for (k, v) in d {
        match at.entry(pkl_key(k)?) {
            Entry::Occupied(e) => out[*e.get()].1 = v,
            Entry::Vacant(e) => {
                e.insert(out.len());
                out.push((k, v));
            }
        }
    }
    Ok(out)
}

/// Python's `(d.get(key) or {})` before a .get or .items(), d a dict or None (read as {}): the dict it holds, None
/// for an unset or falsy value, and Err for any other, on which Python raises.
fn pkl_sub_dict(d: Option<&PklDict>, key: &str, what: &str) -> Result<Option<PklDict>, String> {
    let Some(d) = d else { return Ok(None) };
    match pkl_dict_get(&d.borrow(), key) {
        Some(Pkl::Dict(sub)) => Ok(Some(Rc::clone(sub))),
        Some(v) if v.truthy() => Err(format!("{what} is not a dict, which libtiming does not read")),
        _ => Ok(None),
    }
}

/// A floors table key's arch and the rest of it (Python's `k[0] == arch`, then k[1:]), or None for a key whose first
/// part is not a string, which no arch's name equals. A non-empty string key is None too, and sets `str_key`: its
/// k[0] is one character, which Python matches against an arch of one character, so FloorsTables::arch refuses such
/// an arch. Any other key refuses: the miner writes tuples, and Python raises on k[0] of a number or of an empty key.
fn key_arch<'a>(k: &'a Pkl, str_key: &mut bool) -> Result<Option<(&'a str, &'a [Pkl])>, String> {
    match k {
        Pkl::Tuple(t) if !t.is_empty() => Ok(t[0].as_str().map(|a| (a, &t[1..]))),
        Pkl::Str(s) if !s.is_empty() => {
            *str_key = true;
            Ok(None)
        }
        _ => Err("a floors table key that is not a tuple, which libtiming does not read".to_owned()),
    }
}

fn write_tuple_head(mw: &mut MarshalWriter, n: usize) {
    if n < 256 {
        mw.buf.push(b')');
        mw.buf.push(n as u8);
    } else {
        mw.buf.push(b'(');
        mw.buf.extend_from_slice(&(n as u32).to_le_bytes());
    }
}

/// A pickled value written to marshal as Python holds it (a bool, a float or a string too, where only an integer
/// was written before); a dict inside refuses.
fn write_pkl(mw: &mut MarshalWriter, v: &Pkl) -> Result<(), String> {
    write_pkl_at(mw, v, 0)
}

/// The miner's floors values are a few levels deep at most, so a value nested past PKL_DEPTH, a list that holds
/// itself among them, refuses rather than recursing until the stack overflows, which no catch_unwind survives.
const PKL_DEPTH: usize = 32;

fn write_pkl_at(mw: &mut MarshalWriter, v: &Pkl, depth: usize) -> Result<(), String> {
    if depth > PKL_DEPTH {
        return Err(format!("a floors value nested deeper than {PKL_DEPTH}, which libtiming does not read"));
    }
    match v {
        Pkl::None => mw.write_none(),
        Pkl::Bool(b) => mw.write_bool(*b),
        Pkl::Int(i) => mw.write_int(*i),
        Pkl::Float(f) => mw.write_float(*f),
        Pkl::Str(s) => mw.write_str(s),
        Pkl::Tuple(t) => {
            write_tuple_head(mw, t.len());
            for x in t.iter() {
                write_pkl_at(mw, x, depth + 1)?;
            }
        }
        Pkl::List(l) => {
            let l = l.borrow();
            mw.buf.push(b'[');
            mw.buf.extend_from_slice(&(l.len() as u32).to_le_bytes());
            for x in l.iter() {
                write_pkl_at(mw, x, depth + 1)?;
            }
        }
        Pkl::Dict(_) => return Err("a dict in a floors value, which libtiming does not read".to_owned()),
    }
    Ok(())
}

pub fn parse_pickle(data: &[u8]) -> Result<Pkl, String> {
    let mut i = 0usize;
    let mut stack: Vec<Pkl> = Vec::with_capacity(256);
    let mut marks: Vec<usize> = Vec::with_capacity(64);
    // keyed by index as Python's memo dict is: a slot never put is an error, as in Python, and an index far past the
    // others allocates nothing
    let mut memo: FxMap<usize, Pkl> = HashMap::with_capacity_and_hasher(4096, FxBuildHasher::default());

    let need = |i: usize, n: usize| -> Result<(), String> {
        if i + n > data.len() {
            Err(format!("pickle truncated at byte {i}"))
        } else {
            Ok(())
        }
    };

    while i < data.len() {
        let op = data[i];
        i += 1;
        match op {
            0x80 => {
                // PROTO: Python's pickle raises on a protocol past its highest, 5
                need(i, 1)?;
                if data[i] > 5 {
                    return Err(format!("unsupported pickle protocol {}", data[i]));
                }
                i += 1;
            }
            0x95 => {
                // FRAME
                need(i, 8)?;
                i += 8;
            }
            0x94 => {
                // MEMOIZE
                let top = stack.last().ok_or("MEMOIZE on empty stack")?.clone();
                memo.insert(memo.len(), top);
            }
            b'q' => {
                // BINPUT
                need(i, 1)?;
                let idx = data[i] as usize;
                i += 1;
                let top = stack.last().ok_or("BINPUT on empty stack")?.clone();
                memo.insert(idx, top);
            }
            b'r' => {
                // LONG_BINPUT
                need(i, 4)?;
                let idx = u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
                i += 4;
                let top = stack.last().ok_or("LONG_BINPUT on empty stack")?.clone();
                memo.insert(idx, top);
            }
            b'h' => {
                // BINGET
                need(i, 1)?;
                let idx = data[i] as usize;
                i += 1;
                let v = memo.get(&idx).ok_or_else(|| format!("bad BINGET {idx}"))?.clone();
                stack.push(v);
            }
            b'j' => {
                // LONG_BINGET
                need(i, 4)?;
                let idx = u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
                i += 4;
                let v = memo.get(&idx).ok_or_else(|| format!("bad LONG_BINGET {idx}"))?.clone();
                stack.push(v);
            }
            b'(' => marks.push(stack.len()),
            b'}' => stack.push(Pkl::Dict(Rc::new(std::cell::RefCell::new(Vec::new())))),
            b']' => stack.push(Pkl::List(Rc::new(std::cell::RefCell::new(Vec::new())))),
            b')' => stack.push(Pkl::Tuple(Rc::new(Vec::new()))),
            b's' => {
                // SETITEM
                if stack.len() < 3 {
                    return Err("SETITEM underflow".to_owned());
                }
                let v = stack.pop().unwrap();
                let k = stack.pop().unwrap();
                if !pkl_hashable(&k) {
                    return Err("SETITEM of an unhashable key, on which Python's pickle raises".to_owned());
                }
                match stack.last() {
                    Some(Pkl::Dict(d)) => d.borrow_mut().push((k, v)),
                    _ => return Err("SETITEM target not dict".to_owned()),
                }
            }
            b'u' => {
                // SETITEMS
                let m = marks.pop().ok_or("SETITEMS without mark")?;
                let items: Vec<Pkl> = stack.drain(m..).collect();
                if items.len() % 2 != 0 {
                    return Err("SETITEMS odd count".to_owned());
                }
                if !items.iter().step_by(2).all(pkl_hashable) {
                    return Err("SETITEMS of an unhashable key, on which Python's pickle raises".to_owned());
                }
                match stack.last() {
                    Some(Pkl::Dict(d)) => {
                        let mut dm = d.borrow_mut();
                        dm.reserve(items.len() / 2);
                        let mut it = items.into_iter();
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            dm.push((k, v));
                        }
                    }
                    _ => return Err("SETITEMS target not dict".to_owned()),
                }
            }
            b'a' => {
                // APPEND
                if stack.len() < 2 {
                    return Err("APPEND underflow".to_owned());
                }
                let v = stack.pop().unwrap();
                match stack.last() {
                    Some(Pkl::List(l)) => l.borrow_mut().push(v),
                    _ => return Err("APPEND target not list".to_owned()),
                }
            }
            b'e' => {
                // APPENDS
                let m = marks.pop().ok_or("APPENDS without mark")?;
                let items: Vec<Pkl> = stack.drain(m..).collect();
                match stack.last() {
                    Some(Pkl::List(l)) => l.borrow_mut().extend(items),
                    _ => return Err("APPENDS target not list".to_owned()),
                }
            }
            b't' => {
                // TUPLE
                let m = marks.pop().ok_or("TUPLE without mark")?;
                let items: Vec<Pkl> = stack.drain(m..).collect();
                stack.push(Pkl::Tuple(Rc::new(items)));
            }
            0x85 => {
                let a = stack.pop().ok_or("TUPLE1 underflow")?;
                stack.push(Pkl::Tuple(Rc::new(vec![a])));
            }
            0x86 => {
                if stack.len() < 2 {
                    return Err("TUPLE2 underflow".to_owned());
                }
                let b = stack.pop().unwrap();
                let a = stack.pop().unwrap();
                stack.push(Pkl::Tuple(Rc::new(vec![a, b])));
            }
            0x87 => {
                if stack.len() < 3 {
                    return Err("TUPLE3 underflow".to_owned());
                }
                let c = stack.pop().unwrap();
                let b = stack.pop().unwrap();
                let a = stack.pop().unwrap();
                stack.push(Pkl::Tuple(Rc::new(vec![a, b, c])));
            }
            0x8c => {
                // SHORT_BINUNICODE
                need(i, 1)?;
                let len = data[i] as usize;
                i += 1;
                need(i, len)?;
                let s = std::str::from_utf8(&data[i..i + len])
                    .map_err(|e| format!("bad utf8: {e}"))?;
                i += len;
                stack.push(Pkl::Str(Rc::from(s)));
            }
            b'X' => {
                // BINUNICODE
                need(i, 4)?;
                let len = u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
                i += 4;
                need(i, len)?;
                let s = std::str::from_utf8(&data[i..i + len])
                    .map_err(|e| format!("bad utf8: {e}"))?;
                i += len;
                stack.push(Pkl::Str(Rc::from(s)));
            }
            0x8d => {
                // BINUNICODE8
                need(i, 8)?;
                let len = u64::from_le_bytes(data[i..i + 8].try_into().unwrap()) as usize;
                i += 8;
                need(i, len)?;
                let s = std::str::from_utf8(&data[i..i + len])
                    .map_err(|e| format!("bad utf8: {e}"))?;
                i += len;
                stack.push(Pkl::Str(Rc::from(s)));
            }
            b'K' => {
                need(i, 1)?;
                let v = data[i] as i64;
                i += 1;
                stack.push(Pkl::Int(v));
            }
            b'M' => {
                need(i, 2)?;
                let v = u16::from_le_bytes(data[i..i + 2].try_into().unwrap()) as i64;
                i += 2;
                stack.push(Pkl::Int(v));
            }
            b'J' => {
                need(i, 4)?;
                let v = i32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as i64;
                i += 4;
                stack.push(Pkl::Int(v));
            }
            0x8a => {
                // LONG1
                need(i, 1)?;
                let len = data[i] as usize;
                i += 1;
                need(i, len)?;
                let v = decode_signed_le(&data[i..i + len])?;
                i += len;
                stack.push(Pkl::Int(v));
            }
            0x8b => {
                // LONG4
                need(i, 4)?;
                let len = i32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
                i += 4;
                need(i, len)?;
                let v = decode_signed_le(&data[i..i + len])?;
                i += len;
                stack.push(Pkl::Int(v));
            }
            b'G' => {
                need(i, 8)?;
                let f = f64::from_be_bytes(data[i..i + 8].try_into().unwrap());
                i += 8;
                stack.push(Pkl::Float(f));
            }
            b'N' => stack.push(Pkl::None),
            0x88 => stack.push(Pkl::Bool(true)),
            0x89 => stack.push(Pkl::Bool(false)),
            b'.' => {
                return stack.pop().ok_or_else(|| "STOP on empty stack".to_owned());
            }
            other => {
                return Err(format!("unsupported pickle opcode 0x{other:02x} at {i}"));
            }
        }
    }
    Err("pickle reached EOF without STOP".to_owned())
}

fn decode_signed_le(bytes: &[u8]) -> Result<i64, String> {
    if bytes.is_empty() {
        return Ok(0);
    }
    if bytes.len() > 8 {
        return Err("LONG int overflows i64".to_owned());
    }
    let sign = (bytes[bytes.len() - 1] & 0x80) != 0;
    let mut buf = [if sign { 0xffu8 } else { 0u8 }; 8];
    buf[..bytes.len()].copy_from_slice(bytes);
    Ok(i64::from_le_bytes(buf))
}

// ---------------------------------------------------------------------------
// opcode() and sig() matching contract.py
// ---------------------------------------------------------------------------

pub fn opcode(text: &str) -> String {
    let trimmed = text.trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let mut first = match parts.next() {
        Some(p) if !p.is_empty() => p,
        _ => return String::new(),
    };
    if first.starts_with('@') {
        let rest = parts.next().unwrap_or("").trim_start();
        first = match rest.split_whitespace().next() {
            Some(p) if !p.is_empty() => p,
            _ => return String::new(),
        };
    }
    first.replace(".reuse", "").trim_end_matches(';').to_owned()
}

pub fn sig(mnemonic: &str) -> String {
    let op = opcode(mnemonic);
    let mut parts = op.split('.');
    let root = parts.next().unwrap_or("");
    let mut out = String::from(root);
    for m in parts {
        if SALIENT.contains(&m) {
            out.push('.');
            out.push_str(m);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Floors builder + serializer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct RowAgg {
    val: i64,
    reads: i64,
    at_val: i64,
}

#[derive(Clone, Debug)]
struct PoolAgg {
    val: i64,
    reads: i64,
    at_val: i64,
    first_key: String,
    /// when the pool's key was first inserted: the pools are written in this order, which is the order of
    /// Python's dicts (insertion order), not the hash map's
    seq: usize,
}

/// A stored row as contract._base and _eff read it: a list of at least three cells, with an integer in every cell
/// the layout gives a number (0-3, and 8-11 of a clean row), as the miner writes them. Any other row refuses, since
/// Python keeps a None or a float there, or raises; the miner's None (the floor, cell 5) is never read.
fn row_cells<'a>(file_key: &str, v: &'a Value) -> Result<&'a [Value], String> {
    match v.as_array() {
        Some(a) if a.len() >= 3 && [0, 1, 2, 3, 8, 9, 10, 11].iter().all(|&i| a.get(i).map_or(true, |x| matches!(x, Value::Int(_)))) => Ok(a),
        _ => Err(format!(
            "contract_positions.json: {file_key} is not a row of integers where the miner writes them, which libtiming does not read"
        )),
    }
}

fn base_of_row(v: &[Value], clean: bool) -> RowAgg {
    let g = |i: usize| v.get(i).and_then(Value::as_i64).unwrap_or(0);
    if clean && v.len() >= 15 {
        let r9 = g(9);
        RowAgg {
            val: g(8),
            reads: if r9 != 0 { r9 } else { g(1) },
            at_val: g(10),
        }
    } else {
        RowAgg {
            val: g(0),
            reads: g(1),
            at_val: g(2),
        }
    }
}

fn eff_of_row(v: &[Value], pressed: bool, clean: bool) -> RowAgg {
    let g = |i: usize| v.get(i).and_then(Value::as_i64).unwrap_or(0);
    let b = base_of_row(v, clean);
    if !pressed || v.len() < 4 {
        return b;
    }
    let a = if clean && v.len() >= 15 { g(11) } else { g(3) };
    RowAgg {
        val: a,
        reads: b.reads,
        at_val: if a == b.val { b.at_val } else { 0 },
    }
}

struct AggMaps {
    pos_sig: FxMap<(String, String, String, String, String), PoolAgg>,
    pos_pair: FxMap<(String, String, String), PoolAgg>,
    pos_exact: FxMap<(String, String, String), PoolAgg>,
    pos_root: FxMap<(String, String, String), PoolAgg>,
    pos_prod: FxMap<(String, String), PoolAgg>,
}

/// Pools one row into its key's pool. Python's sums never overflow, so a sum past 64 bits refuses.
fn agg_update<K: Eq + std::hash::Hash>(
    map: &mut FxMap<K, PoolAgg>,
    key: K,
    v: RowAgg,
    full_k: &str,
) -> Result<(), String> {
    let overflow = || format!("contract: {full_k}'s pool sums reads beyond 64 bits, which libtiming does not read");
    if let Some(a) = map.get_mut(&key) {
        if v.val < a.val {
            a.val = v.val;
            a.at_val = v.at_val;
            a.first_key = full_k.to_owned();
        } else if v.val == a.val {
            a.at_val = a.at_val.checked_add(v.at_val).ok_or_else(overflow)?;
        }
        a.reads = a.reads.checked_add(v.reads).ok_or_else(overflow)?;
    } else {
        let seq = map.len();
        map.insert(
            key,
            PoolAgg {
                val: v.val,
                reads: v.reads,
                at_val: v.at_val,
                first_key: full_k.to_owned(),
                seq,
            },
        );
    }
    Ok(())
}

/// A pool map's entries in insertion order (PoolAgg.seq).
fn in_order<K>(map: &FxMap<K, PoolAgg>) -> Vec<(&K, &PoolAgg)> {
    let mut out: Vec<(&K, &PoolAgg)> = map.iter().collect();
    out.sort_unstable_by_key(|(_, a)| a.seq);
    out
}

fn aggregate(values: &[(String, RowAgg)]) -> Result<AggMaps, String> {
    let cap = values.len();
    let mut pos_sig = HashMap::with_capacity_and_hasher(cap, FxBuildHasher::default());
    let mut pos_pair = HashMap::with_capacity_and_hasher(cap / 2 + 1, FxBuildHasher::default());
    let mut pos_exact = HashMap::with_capacity_and_hasher(cap / 2 + 1, FxBuildHasher::default());
    let mut pos_root = HashMap::with_capacity_and_hasher(cap / 4 + 1, FxBuildHasher::default());
    let mut pos_prod = HashMap::with_capacity_and_hasher(cap / 8 + 1, FxBuildHasher::default());

    for (k, v) in values {
        // Python's `p, kd, c, pd, cr = k.split("|")` raises on another count of parts
        let parts: Vec<&str> = k.split('|').collect();
        let [p, kd, c, pd, cr] = parts[..] else {
            return Err(format!(
                "contract_positions.json: the key {k} has {} parts, not 5, which libtiming does not read",
                parts.len()
            ));
        };
        let sp_p = sig(p);
        let sp_c = sig(c);
        let c_root = c.split('.').next().unwrap_or("");
        agg_update(
            &mut pos_sig,
            (
                sp_p.clone(),
                kd.to_owned(),
                sp_c.clone(),
                pd.to_owned(),
                cr.to_owned(),
            ),
            *v,
            k,
        )?;
        agg_update(
            &mut pos_pair,
            (sp_p.clone(), kd.to_owned(), sp_c),
            *v,
            k,
        )?;
        agg_update(
            &mut pos_exact,
            (p.to_owned(), kd.to_owned(), c.to_owned()),
            *v,
            k,
        )?;
        agg_update(
            &mut pos_root,
            (sp_p.clone(), kd.to_owned(), c_root.to_owned()),
            *v,
            k,
        )?;
        agg_update(&mut pos_prod, (sp_p, kd.to_owned()), *v, k)?;
    }
    Ok(AggMaps {
        pos_sig,
        pos_pair,
        pos_exact,
        pos_root,
        pos_prod,
    })
}

fn write_row_agg(mw: &mut MarshalWriter, r: RowAgg) {
    mw.buf.push(b')');
    mw.buf.push(3);
    mw.write_int(r.val);
    mw.write_int(r.reads);
    mw.write_int(r.at_val);
}

fn write_pool_agg_list(mw: &mut MarshalWriter, a: &PoolAgg) {
    mw.buf.push(b'[');
    mw.buf.extend_from_slice(&4u32.to_le_bytes());
    mw.write_int(a.val);
    mw.write_int(a.reads);
    mw.write_int(a.at_val);
    mw.write_str(&a.first_key);
}

fn write_str_tuple(mw: &mut MarshalWriter, parts: &[&str]) {
    write_tuple_head(mw, parts.len());
    for s in parts {
        mw.write_str(s);
    }
}

fn write_agg_maps(mw: &mut MarshalWriter, rows: &[(String, RowAgg)], agg: &AggMaps) {
    mw.buf.push(b')');
    mw.buf.push(6);
    // [0] positions dict: str -> (v, r, at)
    mw.buf.push(b'{');
    for (k, r) in rows {
        mw.write_str(k);
        write_row_agg(mw, *r);
    }
    mw.buf.push(b'0');
    // [1] pos_sig
    mw.buf.push(b'{');
    for ((p, kd, c, pd, cr), a) in in_order(&agg.pos_sig) {
        write_str_tuple(mw, &[p, kd, c, pd, cr]);
        write_pool_agg_list(mw, a);
    }
    mw.buf.push(b'0');
    // [2] pos_pair
    mw.buf.push(b'{');
    for ((p, kd, c), a) in in_order(&agg.pos_pair) {
        write_str_tuple(mw, &[p, kd, c]);
        write_pool_agg_list(mw, a);
    }
    mw.buf.push(b'0');
    // [3] pos_exact
    mw.buf.push(b'{');
    for ((p, kd, c), a) in in_order(&agg.pos_exact) {
        write_str_tuple(mw, &[p, kd, c]);
        write_pool_agg_list(mw, a);
    }
    mw.buf.push(b'0');
    // [4] pos_root
    mw.buf.push(b'{');
    for ((p, kd, c), a) in in_order(&agg.pos_root) {
        write_str_tuple(mw, &[p, kd, c]);
        write_pool_agg_list(mw, a);
    }
    mw.buf.push(b'0');
    // [5] pos_prod
    mw.buf.push(b'{');
    for ((p, kd), a) in in_order(&agg.pos_prod) {
        write_str_tuple(mw, &[p, kd]);
        write_pool_agg_list(mw, a);
    }
    mw.buf.push(b'0');
}

/// The value a pickled dict holds for a string key: the last one set, as Python's dict keeps it.
fn pkl_dict_get<'a>(d: &'a [(Pkl, Pkl)], key: &str) -> Option<&'a Pkl> {
    d.iter()
        .rev()
        .find(|(k, _)| k.as_str() == Some(key))
        .map(|(_, v)| v)
}

/// What a Floors takes from the two floors pickles, for every arch at once: their md5s, the ident's min_val_n and
/// min_n, and each arch's mined and strict tables, all as marshal bytes from plain writers (MarshalWriter::plain), so
/// they read the same copied into any answer. Every arch reads the same two files, and the strict one (22 MB) takes
/// about a second to parse, so they are parsed once and the tables kept (floors_tables), where each arch parsed them
/// again before.
struct FloorsTables {
    full_md5: String,
    strict_md5: String,
    min_val_n: Vec<u8>,
    min_n: Vec<u8>,
    /// for each arch a key names: its mined tables for CLASSES, then its strict ones, or the error that writing one
    /// of its entries met, which is that arch's alone
    by_arch: FxMap<String, Result<Vec<Vec<u8>>, String>>,
    /// a non-empty string key was seen (key_arch)
    str_key: bool,
}

/// Writes one entry into its arch's table `slot`. A write that fails is that arch's error, and it writes no more.
fn put_entry(
    by_arch: &mut FxMap<String, Result<Vec<MarshalWriter>, String>>,
    arch: &str,
    slot: usize,
    write: impl FnOnce(&mut MarshalWriter) -> Result<(), String>,
) {
    if !by_arch.contains_key(arch) {
        by_arch.insert(arch.to_owned(), Ok((0..2 * CLASSES.len()).map(|_| MarshalWriter::plain()).collect()));
    }
    let Some(Ok(slots)) = by_arch.get_mut(arch) else { return };
    if let Err(e) = write(&mut slots[slot]) {
        by_arch.insert(arch.to_owned(), Err(e));
    }
}

fn write_items(mw: &mut MarshalWriter, items: &[Pkl]) -> Result<(), String> {
    write_tuple_head(mw, items.len());
    for x in items {
        write_pkl(mw, x)?;
    }
    Ok(())
}

impl FloorsTables {
    fn from_bytes(full_b: &[u8], strict_b: &[u8]) -> Result<Self, String> {
        let full_pkl = parse_pickle(full_b)?;
        let strict_pkl = parse_pickle(strict_b)?;
        let Pkl::Dict(full_d) = &full_pkl else {
            return Err("floors_full is not a dict".to_owned());
        };
        let Pkl::Dict(strict_d) = &strict_pkl else {
            return Err("floors_strict is not a dict".to_owned());
        };
        // strict.get(...): whatever the pickle holds, a bool or a float too
        let plain = |v: Option<&Pkl>| -> Result<Vec<u8>, String> {
            let mut mw = MarshalWriter::plain();
            write_pkl(&mut mw, v.unwrap_or(&Pkl::None))?;
            Ok(mw.buf)
        };
        let (min_val_n, min_n) = {
            let sd = strict_d.borrow();
            (plain(pkl_dict_get(&sd, "min_val_n"))?, plain(pkl_dict_get(&sd, "min_n"))?)
        };
        let mut by_arch: FxMap<String, Result<Vec<MarshalWriter>, String>> = HashMap::default();
        let mut str_key = false;

        // mined: {k[1:]: (v, nc.get(k)) for k, v in (full.get(c) or {}).items() if k[0] == arch}, every key and value
        // as the pickle holds it, a key set twice read as Python's dict keeps it
        let meta = pkl_sub_dict(Some(full_d), "_meta", "floors_full's _meta")?;
        let ns = pkl_sub_dict(meta.as_ref(), "n", "floors_full's _meta n")?;
        for (ci, &c) in CLASSES.iter().enumerate() {
            let nc = pkl_sub_dict(ns.as_ref(), c, "a class of floors_full's _meta n")?;
            let nc_items = nc.as_ref().map(|d| d.borrow());
            let mut n_of: FxMap<String, &Pkl> = HashMap::default();
            for (k, v) in nc_items.iter().flat_map(|d| d.iter()) {
                n_of.insert(pkl_key(k)?, v);
            }
            let Some(cd) = pkl_sub_dict(Some(full_d), c, "a class of floors_full")? else { continue };
            let cd = cd.borrow();
            for (k, v) in pkl_items(&cd)? {
                let Some((arch, rest)) = key_arch(k, &mut str_key)? else { continue };
                let n = n_of.get(&pkl_key(k)?).copied().unwrap_or(&Pkl::None);
                put_entry(&mut by_arch, arch, ci, |mw| {
                    write_items(mw, rest)?;
                    write_tuple_head(mw, 2);
                    write_pkl(mw, v)?;
                    write_pkl(mw, n)
                });
            }
        }

        // strict: {k[1:]: tuple(v) for k, v in ((strict.get("floors") or {}).get(c) or {}).items() if k[0] == arch}
        let sfloors = pkl_sub_dict(Some(strict_d), "floors", "floors_strict's floors")?;
        for (ci, &c) in CLASSES.iter().enumerate() {
            let Some(cd) = pkl_sub_dict(sfloors.as_ref(), c, "a class of floors_strict's floors")? else { continue };
            let cd = cd.borrow();
            for (k, v) in pkl_items(&cd)? {
                let Some((arch, rest)) = key_arch(k, &mut str_key)? else { continue };
                put_entry(&mut by_arch, arch, CLASSES.len() + ci, |mw| {
                    write_items(mw, rest)?;
                    // tuple(v) keeps every item; of a string or a dict it takes characters or keys, which is refused
                    match v {
                        Pkl::Tuple(t) => write_items(mw, t),
                        Pkl::List(l) => write_items(mw, &l.borrow()),
                        _ => Err("a strict floor that is neither a tuple nor a list, which libtiming does not read"
                            .to_owned()),
                    }
                });
            }
        }
        let by_arch = by_arch
            .into_iter()
            .map(|(a, w)| (a, w.map(|ws| ws.into_iter().map(|w| w.buf).collect())))
            .collect();
        Ok(Self {
            full_md5: md5_hex(full_b),
            strict_md5: md5_hex(strict_b),
            min_val_n,
            min_n,
            by_arch,
            str_key,
        })
    }

    /// The answer's "mined" and "strict" entries for `arch`, written into mw.
    fn write_arch(&self, mw: &mut MarshalWriter, arch: &str) -> Result<(), String> {
        if self.str_key && arch.chars().nth(1).is_none() {
            return Err("a floors table key that is not a tuple, which libtiming does not read".to_owned());
        }
        let tables = match self.by_arch.get(arch) {
            Some(Err(e)) => return Err(e.clone()),
            Some(Ok(t)) => Some(t),
            None => None,
        };
        for (si, section) in ["mined", "strict"].into_iter().enumerate() {
            mw.write_str(section);
            mw.buf.push(b'{');
            for (ci, &c) in CLASSES.iter().enumerate() {
                mw.write_str(c);
                mw.buf.push(b'{');
                if let Some(t) = tables {
                    mw.buf.extend_from_slice(&t[si * CLASSES.len() + ci]);
                }
                mw.buf.push(b'0');
            }
            mw.buf.push(b'0');
        }
        Ok(())
    }
}

type FloorsKey = (String, FileIdent, String, FileIdent);

/// The last pair of floors files' tables, under both paths and identities.
static FLOORS_TABLES: OnceLock<Mutex<Option<(FloorsKey, Arc<FloorsTables>)>>> = OnceLock::new();

/// The tables of the floors files pf and ps: the kept ones while both files have the identity they were read with,
/// else read and parsed now and kept only when both reads were held as the law's are (the file did not change during
/// the read, and last changed more than RACY_NS_DEFAULT before it), so a kept identity names the bytes parsed.
fn floors_tables(pf: &str, ps: &str) -> Result<Arc<FloorsTables>, String> {
    let cell = FLOORS_TABLES.get_or_init(|| Mutex::new(None));
    const POISONED: &str = "the floors tables' lock is poisoned";
    let ident = |p: &str| std::fs::metadata(p).map(|m| FileIdent::from_meta(&m)).map_err(|e| format!("{p}: {e}"));
    let now = (ident(pf)?, ident(ps)?);
    if let Some(((kpf, kfi, kps, ksi), tables)) = cell.lock().map_err(|_| POISONED.to_owned())?.as_ref() {
        if kpf == pf && kps == ps && (*kfi, *ksi) == now {
            return Ok(Arc::clone(tables));
        }
    }
    let read = |p: &str| TimingStore::read_checked(p).map_err(|e| format!("{p}: {e:?}"));
    let (fi, full_b, f_settled, f_start) = read(pf)?;
    let (si, strict_b, s_settled, s_start) = read(ps)?;
    let tables = Arc::new(FloorsTables::from_bytes(&full_b, &strict_b)?);
    let held = |i: FileIdent, settled: bool, start: i128| settled && start - i.ctime_ns >= RACY_NS_DEFAULT;
    if held(fi, f_settled, f_start) && held(si, s_settled, s_start) {
        let key = (pf.to_owned(), fi, ps.to_owned(), si);
        *cell.lock().map_err(|_| POISONED.to_owned())? = Some((key, Arc::clone(&tables)));
    }
    Ok(tables)
}

pub fn build_floors_marshal(
    arch: &str,
    pf_path: &str,
    ps_path: &str,
    pc_path: Option<&str>,
    pressed: bool,
    clean: bool,
    want_law_sha: Option<&str>,
    want_window_rule: Option<&str>,
) -> Result<Vec<u8>, String> {
    let tables = floors_tables(pf_path, ps_path)?;

    let mut pos_rows: Vec<(String, Vec<Value>)> = Vec::new();
    let mut pool_rows: Vec<(String, Vec<Value>)> = Vec::new();
    let mut ident_positions: Option<Value> = None;
    // the md5 of the position file's bytes whenever they were read, so Python can check that the files it keys
    // this answer under are the ones read here (contract.floors)
    let mut pos_md5: Option<String> = None;

    if let Some(pc) = pc_path.filter(|p| !p.is_empty() && std::path::Path::new(p).is_file()) {
        let pos_b = std::fs::read(pc).map_err(|e| format!("{pc}: {e}"))?;
        pos_md5 = Some(md5_hex(&pos_b));
        let cd = json::parse(&pos_b)?;
        // Python's (cd.get("archs") or {}).get(arch) and the like: a map that is set but not an object raises there,
        // and an arch's rows that are not an object (None reads as none) are refused, as are its pools'
        let refuse = |what: String| format!("contract_positions.json: {what} is not an object, which libtiming does not read");
        if !matches!(cd, Value::Object(_)) {
            return Err(refuse("the file".to_owned()));
        }
        let archs_m = or_object(cd.get("archs")).map_err(|_| refuse("archs".to_owned()))?;
        let cen_opt = match archs_m.and_then(|a| a.get(arch)) {
            None | Some(Value::Null) => None,
            Some(Value::Object(m)) => Some(m),
            Some(_) => return Err(refuse(format!("archs.{arch}"))),
        };
        let pools_m = or_object(cd.get("pools")).map_err(|_| refuse("pools".to_owned()))?;
        let pools_opt = or_object(pools_m.and_then(|p| p.get(arch))).map_err(|_| refuse(format!("pools.{arch}")))?;
        // the pools are read whether or not the arch has rows, as Python's Floors reads them
        for (k, v) in pools_opt.map_or(&[][..], |m| &m.entries[..]) {
            pool_rows.push((k.clone(), row_cells(&format!("pools.{arch}.{k}"), v)?.to_vec()));
        }
        if let Some(cen) = cen_opt {
            if !cen.is_empty() {
                if cd.get("schema").and_then(Value::as_str) != Some(POSITIONS_SCHEMA) {
                    return Err(format!(
                        "contract_positions.json is {:?}, not {POSITIONS_SCHEMA}: regenerate it (mine_contract_positions.py)",
                        cd.get("schema")
                    ));
                }
                if pressed {
                    if let Some(wl) = want_law_sha {
                        let got = cd
                            .get("_prov")
                            .and_then(|p| p.get(arch))
                            .and_then(|a| a.get("law_sha"))
                            .and_then(Value::as_str);
                        if got != Some(wl) {
                            return Err(format!(
                                "contract_positions.json's applied values for {arch} come from another law (law_sha {got:?}, law.json is {wl}): rerun mine_contract_positions.py (--from-dump) or set SASS_SCHED_CONTRACT_PRESSED=0"
                            ));
                        }
                    }
                }
                if clean {
                    if let Some(ww) = want_window_rule {
                        let got = cd
                            .get("_prov")
                            .and_then(|p| p.get(arch))
                            .and_then(|a| a.get("window_rule"))
                            .and_then(Value::as_str);
                        if got != Some(ww) {
                            return Err(format!(
                                "contract_positions.json's clean columns for {arch} were mined under window rule {got:?}, not {ww:?}: rerun mine_contract_positions.py over the pools, or set SASS_SCHED_CONTRACT_CLEAN=0"
                            ));
                        }
                    }
                }
            }
            for (k, v) in cen.iter() {
                pos_rows.push((k.clone(), row_cells(&format!("archs.{arch}.{k}"), v)?.to_vec()));
            }
            // dict(cd.get("_prov") or {}, ...): one that is set but not an object is built from pairs or raises
            let mut pm = or_object(cd.get("_prov"))
                .map_err(|_| refuse("_prov".to_owned()))?
                .cloned()
                .unwrap_or_default();
            let fname = std::path::Path::new(pc)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(pc)
                .to_owned();
            pm.insert("file".to_owned(), Value::Str(fname));
            pm.insert("md5".to_owned(), Value::Str(pos_md5.clone().unwrap_or_default()));
            pm.insert("pressed_rule".to_owned(), Value::Bool(pressed));
            pm.insert("clean_rule".to_owned(), Value::Bool(clean));
            ident_positions = Some(Value::Object(pm));
        }
    }

    let off_list: Vec<(String, RowAgg)> = pos_rows
        .iter()
        .map(|(k, v)| (k.clone(), base_of_row(v, clean)))
        .collect();
    let off_agg = aggregate(&off_list)?;
    let eff_list: Vec<(String, RowAgg)>;
    let mut eff_agg = if !pressed {
        eff_list = Vec::new();
        None
    } else {
        eff_list = pos_rows
            .iter()
            .map(|(k, v)| (k.clone(), eff_of_row(v, true, clean)))
            .collect();
        Some(aggregate(&eff_list)?)
    };

    if pressed && pos_rows.iter().any(|(_, v)| v.len() >= 4) {
        let mut need: HashSet<String> = HashSet::new();
        for (s, kd, c) in off_agg.pos_root.keys() {
            need.insert(format!("{s}|{kd}|{c}"));
        }
        for (s, kd) in off_agg.pos_prod.keys() {
            need.insert(format!("{s}|{kd}|*"));
        }
        let have: HashSet<&str> = pool_rows.iter().map(|(k, _)| k.as_str()).collect();
        let mut miss: Vec<String> = need
            .into_iter()
            .filter(|k| !have.contains(k.as_str()))
            .collect();
        if !miss.is_empty() {
            miss.sort();
            let preview = miss.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
            return Err(format!(
                "contract: {} guard pools have no row ({preview} ...): regenerate contract_positions.json",
                miss.len()
            ));
        }
        let allr_owned: AggMaps;
        let allr_agg = if !clean {
            &off_agg
        } else {
            let allr_list: Vec<(String, RowAgg)> = pos_rows
                .iter()
                .map(|(k, v)| (k.clone(), base_of_row(v, false)))
                .collect();
            allr_owned = aggregate(&allr_list)?;
            &allr_owned
        };
        let eff_ref = eff_agg.as_mut().unwrap();
        for (pk, v) in &pool_rows {
            // Python's `s_, kd, c = pk.split("|")` raises on another count of parts
            let parts: Vec<&str> = pk.split('|').collect();
            let [s_, kd, c] = parts[..] else {
                return Err(format!(
                    "contract_positions.json: the pool key {pk} has {} parts, not 3, which libtiming does not read",
                    parts.len()
                ));
            };
            let is_prod = c == "*";
            let (a_opt, al_opt) = if is_prod {
                let key = (s_.to_owned(), kd.to_owned());
                (off_agg.pos_prod.get(&key), allr_agg.pos_prod.get(&key))
            } else {
                let key = (s_.to_owned(), kd.to_owned(), c.to_owned());
                (off_agg.pos_root.get(&key), allr_agg.pos_root.get(&key))
            };
            let (Some(a), Some(al)) = (a_opt, al_opt) else {
                return Err(format!("contract: pool {pk} does not match the position rows"));
            };
            if base_of_row(v, clean).val != a.val || v.get(1).and_then(Value::as_i64) != Some(al.reads) {
                return Err(format!("contract: pool {pk} does not match the position rows"));
            }
            let e = eff_of_row(v, true, clean);
            // the key is already in the applied pools (the same rows made them), and Python's assignment keeps
            // its place, so the replacement keeps the entry's seq
            let replaced = |seq: usize| PoolAgg {
                val: e.val,
                reads: a.reads,
                at_val: e.at_val,
                first_key: a.first_key.clone(),
                seq,
            };
            if is_prod {
                let key = (s_.to_owned(), kd.to_owned());
                let seq = eff_ref.pos_prod.get(&key).map_or(eff_ref.pos_prod.len(), |x| x.seq);
                eff_ref.pos_prod.insert(key, replaced(seq));
            } else {
                let key = (s_.to_owned(), kd.to_owned(), c.to_owned());
                let seq = eff_ref.pos_root.get(&key).map_or(eff_ref.pos_root.len(), |x| x.seq);
                eff_ref.pos_root.insert(key, replaced(seq));
            }
        }
    }

    if pressed {
        let eff_ref = eff_agg.as_mut().unwrap();
        let mut top1: FxMap<(String, String, String, String, String), i64> = HashMap::default();
        let mut top2: FxMap<(String, String, String), i64> = HashMap::default();
        let mut top3: FxMap<(String, String, String), i64> = HashMap::default();
        let mut top4: FxMap<(String, String, String), i64> = HashMap::default();
        let mut top5: FxMap<(String, String), i64> = HashMap::default();
        for (k, v) in &eff_list {
            let mut sp = k.split('|');
            let p = sp.next().unwrap_or("");
            let kd = sp.next().unwrap_or("");
            let c = sp.next().unwrap_or("");
            let pd = sp.next().unwrap_or("");
            let cr = sp.next().unwrap_or("");
            let sp_p = sig(p);
            let sp_c = sig(c);
            let c_root = c.split('.').next().unwrap_or("");
            let k1 = (sp_p.clone(), kd.to_owned(), sp_c.clone(), pd.to_owned(), cr.to_owned());
            if v.val > *top1.get(&k1).unwrap_or(&-1) { top1.insert(k1, v.val); }
            let k2 = (sp_p.clone(), kd.to_owned(), sp_c);
            if v.val > *top2.get(&k2).unwrap_or(&-1) { top2.insert(k2, v.val); }
            let k3 = (p.to_owned(), kd.to_owned(), c.to_owned());
            if v.val > *top3.get(&k3).unwrap_or(&-1) { top3.insert(k3, v.val); }
            let k4 = (sp_p.clone(), kd.to_owned(), c_root.to_owned());
            if v.val > *top4.get(&k4).unwrap_or(&-1) { top4.insert(k4, v.val); }
            let k5 = (sp_p, kd.to_owned());
            if v.val > *top5.get(&k5).unwrap_or(&-1) { top5.insert(k5, v.val); }
        }
        for (key, a) in eff_ref.pos_sig.iter_mut() {
            let off_a = &off_agg.pos_sig[key];
            let bound = off_a.val.min(top1[key]);
            if a.val < bound {
                a.val = bound;
                a.at_val = if bound == off_a.val { off_a.at_val } else { 0 };
            }
        }
        for (key, a) in eff_ref.pos_pair.iter_mut() {
            let off_a = &off_agg.pos_pair[key];
            let bound = off_a.val.min(top2[key]);
            if a.val < bound {
                a.val = bound;
                a.at_val = if bound == off_a.val { off_a.at_val } else { 0 };
            }
        }
        for (key, a) in eff_ref.pos_exact.iter_mut() {
            let off_a = &off_agg.pos_exact[key];
            let bound = off_a.val.min(top3[key]);
            if a.val < bound {
                a.val = bound;
                a.at_val = if bound == off_a.val { off_a.at_val } else { 0 };
            }
        }
        for (key, a) in eff_ref.pos_root.iter_mut() {
            let off_a = &off_agg.pos_root[key];
            let bound = off_a.val.min(top4[key]);
            if a.val < bound {
                a.val = bound;
                a.at_val = if bound == off_a.val { off_a.at_val } else { 0 };
            }
        }
        for (key, a) in eff_ref.pos_prod.iter_mut() {
            let off_a = &off_agg.pos_prod[key];
            let bound = off_a.val.min(top5[key]);
            if a.val < bound {
                a.val = bound;
                a.at_val = if bound == off_a.val { off_a.at_val } else { 0 };
            }
        }
    }

    // Build ident dict
    let pf_name = std::path::Path::new(pf_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(pf_path)
        .to_owned();
    let ps_name = std::path::Path::new(ps_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(ps_path)
        .to_owned();

    let mut mw = MarshalWriter::new();
    // Top-level dict: {ident, rows, pool_rows, off, agg, mined, strict, pos_md5}
    mw.buf.push(b'{');

    // ident
    mw.write_str("ident");
    mw.buf.push(b'{');
    mw.write_str("floors_full");
    mw.buf.push(b'{');
    mw.write_str("name");
    mw.write_str(&pf_name);
    mw.write_str("md5");
    mw.write_str(&tables.full_md5);
    mw.buf.push(b'0');
    mw.write_str("floors_strict");
    mw.buf.push(b'{');
    mw.write_str("name");
    mw.write_str(&ps_name);
    mw.write_str("md5");
    mw.write_str(&tables.strict_md5);
    mw.buf.push(b'0');
    mw.write_str("min_val_n");
    mw.buf.extend_from_slice(&tables.min_val_n);
    mw.write_str("min_n");
    mw.buf.extend_from_slice(&tables.min_n);
    if let Some(ip) = ident_positions {
        mw.write_str("positions");
        mw.write_value(&ip);
    }
    mw.buf.push(b'0');

    // rows
    mw.write_str("rows");
    mw.buf.push(b'{');
    for (k, v) in &pos_rows {
        mw.write_str(k);
        if v.len() < 256 {
            mw.buf.push(b')');
            mw.buf.push(v.len() as u8);
        } else {
            mw.buf.push(b'(');
            mw.buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
        }
        for x in v {
            mw.write_value(x);
        }
    }
    mw.buf.push(b'0');

    // pool_rows
    mw.write_str("pool_rows");
    mw.buf.push(b'{');
    for (k, v) in &pool_rows {
        mw.write_str(k);
        if v.len() < 256 {
            mw.buf.push(b')');
            mw.buf.push(v.len() as u8);
        } else {
            mw.buf.push(b'(');
            mw.buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
        }
        for x in v {
            mw.write_value(x);
        }
    }
    mw.buf.push(b'0');

    // off
    mw.write_str("off");
    write_agg_maps(&mut mw, &off_list, &off_agg);

    // agg (None when not pressed, else 6-tuple)
    mw.write_str("agg");
    if let Some(ref ea) = eff_agg {
        write_agg_maps(&mut mw, &eff_list, ea);
    } else {
        mw.write_none();
    }

    tables.write_arch(&mut mw, arch)?;

    mw.write_str("pos_md5");
    match &pos_md5 {
        Some(m) => mw.write_str(m),
        None => mw.write_none(),
    }

    mw.buf.push(b'0'); // end top-level dict
    let _ = STRONG_MIN_N;
    Ok(mw.buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the pools are written in the order their keys first appear, as Python's dicts keep them, not in
    /// the hash map's order.
    #[test]
    fn pools_keep_their_first_insertion_order() {
        let names: Vec<String> = (0..40).map(|i| format!("OP{}|R|USE{}|0|0", 39 - i, i % 7)).collect();
        let rows: Vec<(String, RowAgg)> =
            names.iter().map(|k| (k.clone(), RowAgg { val: 1, reads: 1, at_val: 1 })).collect();
        let agg = aggregate(&rows).unwrap();
        let got: Vec<String> =
            in_order(&agg.pos_exact).into_iter().map(|((p, kd, c), _)| format!("{p}|{kd}|{c}")).collect();
        let want: Vec<String> = names.iter().map(|k| k.splitn(4, '|').take(3).collect::<Vec<_>>().join("|")).collect();
        assert_eq!(got, want);
    }

    /// a pickled dict is read as Python holds it (a key set twice keeps its first place and its last value,
    /// and 1, 1.0 and True are one key), a pickled value is written as it is, and the stored shapes that Python
    /// raises on or reads otherwise refuse.
    #[test]
    fn pickles_and_rows_are_read_as_python_holds_them() {
        let marshal = |v: &Pkl| -> Vec<u8> {
            let mut mw = MarshalWriter::new();
            write_pkl(&mut mw, v).unwrap();
            mw.buf
        };
        let s = |x: &str| Pkl::Str(Rc::from(x));
        let tuple = |xs: Vec<Pkl>| Pkl::Tuple(Rc::new(xs));

        // the review's pickle of {"min_val_n": 1, "min_val_n": 2}
        let Pkl::Dict(d) = parse_pickle(b"\x80\x04}\x8c\x09min_val_nK\x01s\x8c\x09min_val_nK\x02s.").unwrap() else {
            panic!("not a dict");
        };
        assert_eq!(marshal(pkl_dict_get(&d.borrow(), "min_val_n").unwrap()), marshal(&Pkl::Int(2)));
        assert!(parse_pickle(b"\x80\x04}]K\x01s.").is_err(), "a list key raises in Python's pickle");
        // a memo slot never put, and a protocol past 5, raise in Python's pickle too
        assert!(parse_pickle(b"\x80\x04}\x8c\x05min_nK\x07q\x05s\x8c\x09min_val_nh\x01s.").is_err());
        assert!(parse_pickle(b"\x80\xff}.").is_err());
        // a list that holds itself refuses instead of overflowing the stack
        let cyclic = Rc::new(std::cell::RefCell::new(Vec::new()));
        cyclic.borrow_mut().push(Pkl::List(Rc::clone(&cyclic)));
        assert!(write_pkl(&mut MarshalWriter::new(), &Pkl::List(cyclic)).is_err());

        let a = tuple(vec![s("sm_120a"), s("A")]);
        let b = tuple(vec![s("sm_120a"), s("B")]);
        let items = vec![
            (a.clone(), Pkl::Int(1)),
            (b.clone(), Pkl::Int(2)),
            (a.clone(), Pkl::Int(3)),
            (Pkl::Int(1), s("x")),
            (Pkl::Float(1.0), s("y")),
            (Pkl::Bool(true), s("z")),
        ];
        let got: Vec<(String, Vec<u8>)> =
            pkl_items(&items).unwrap().into_iter().map(|(k, v)| (pkl_key(k).unwrap(), marshal(v))).collect();
        let want = vec![
            (pkl_key(&a).unwrap(), marshal(&Pkl::Int(3))),
            (pkl_key(&b).unwrap(), marshal(&Pkl::Int(2))),
            ("i1".to_owned(), marshal(&s("z"))),
        ];
        assert_eq!(got, want);
        assert!(pkl_key(&Pkl::Float(f64::NAN)).is_err());

        // a strict floor keeps its float and a bool stays a bool, where only integers were written before
        let mut want = MarshalWriter::new();
        write_tuple_head(&mut want, 3);
        want.write_float(4.0);
        want.write_int(30);
        want.write_int(7);
        assert_eq!(marshal(&tuple(vec![Pkl::Float(4.0), Pkl::Int(30), Pkl::Int(7)])), want.buf);
        let mut want = MarshalWriter::new();
        want.write_bool(true);
        assert_eq!(marshal(&Pkl::Bool(true)), want.buf);
        assert!(write_pkl(&mut MarshalWriter::new(), &Pkl::Dict(Rc::default())).is_err());

        // a floors key names its arch and the rest, a string key is noted and skipped, one that is not a tuple
        // refuses, and so does a set _meta that is not a dict
        let mut str_key = false;
        assert_eq!(key_arch(&a, &mut str_key).unwrap().map(|(arch, rest)| (arch, rest.len())), Some(("sm_120a", 1)));
        assert!(!str_key);
        assert!(key_arch(&s("sm_120a"), &mut str_key).unwrap().is_none() && str_key);
        assert!(key_arch(&Pkl::Int(3), &mut str_key).is_err());
        let full: PklDict = Rc::new(std::cell::RefCell::new(vec![(s("_meta"), Pkl::Int(3)), (s("raw"), Pkl::Int(0))]));
        assert!(pkl_sub_dict(Some(&full), "_meta", "_meta").is_err());
        assert!(pkl_sub_dict(Some(&full), "raw", "raw").unwrap().is_none());

        // rows as the miner writes them are read; any other refuses, as does a pool past 64 bits or a bad key
        let row = |raw: &str| json::parse(raw.as_bytes()).unwrap();
        let miner = row(r#"[24, 3, 3, 24, "no_floor", null, 0, 3, 24, 0, 3, 24, "no_clean_read", 0, 3]"#);
        assert_eq!(row_cells("k", &miner).map(<[Value]>::len), Ok(15));
        for bad in [r#"[1, 2]"#, r#"[1, 2.0, 3]"#, r#"[1, null, 3]"#, r#"[1, 2, 3, 4, "b", null, 0, 0, 5.5]"#, r#"{"a": 1}"#] {
            assert!(row_cells("k", &row(bad)).is_err(), "{bad} should refuse");
        }
        let one = |reads: i64| RowAgg { val: 1, reads, at_val: 1 };
        assert!(aggregate(&[("A|R|B|0|0".to_owned(), one(i64::MAX)), ("A|R|B|0|0".to_owned(), one(1))]).is_err());
        assert!(aggregate(&[("A|R|B|0".to_owned(), one(1))]).is_err());
    }
}
