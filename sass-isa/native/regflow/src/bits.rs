// Copyright (c) 2026 Aroun Demeure
//! Core 524-unit register bitsets, dense-table bounds, hash maps, and FFI helpers.

use std::hash::{BuildHasherDefault, Hasher};

pub const R_N: usize = 255;
pub const UR_N: usize = 255;
pub const P_N: usize = 7;
pub const UP_N: usize = 7;
pub const CLASS_BASE: [usize; 4] = [0, R_N, R_N + UR_N, R_N + UR_N + P_N];
pub const CLASS_SIZE: [usize; 4] = [R_N, UR_N, P_N, UP_N];
pub const CLASS_NAMES: [&str; 4] = ["R", "UR", "P", "UP"];
pub const N_UNITS: usize = R_N + UR_N + P_N + UP_N; // 524
pub const R1_UNIT: usize = 1;
pub const W524: usize = 9;
pub const TOP_MASK: u64 = (1u64 << 12) - 1;

/// The most u64 words (8 GiB) one table of a call may take.
pub const MAX_DENSE_WORDS: usize = 1 << 30;
/// The most places a kernel's web liveness may change at, and max rows/webs/blocks in u32s.
pub const MAX_FLIPS: usize = 1 << 28;

pub const INDEX_ERROR: &str = "IndexError: list index out of range";
pub const INDEX_UNFIT: &str = "IndexError: cannot fit 'int' into an index-sized integer";

#[inline]
pub fn class_of(u: usize) -> usize {
    if u < CLASS_BASE[1] {
        0
    } else if u < CLASS_BASE[2] {
        1
    } else if u < CLASS_BASE[3] {
        2
    } else {
        3
    }
}

pub fn format_unit(u: usize) -> String {
    let c = class_of(u);
    format!("{}{}", CLASS_NAMES[c], u - CLASS_BASE[c])
}

#[inline]
pub fn count(v: u64, in_len: usize) -> Option<usize> {
    let c = usize::try_from(v).ok()?;
    if c > in_len {
        None
    } else {
        Some(c)
    }
}

#[inline]
pub fn dense(a: usize, b: usize) -> Option<usize> {
    a.checked_mul(b).filter(|&w| w <= MAX_DENSE_WORDS)
}

// ---------------------------------------------------------------------------
// FxHash (std-only)
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
pub struct Fx(u64);
const FX_K: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl Fx {
    #[inline]
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(FX_K);
    }
}

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for ch in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..ch.len()].copy_from_slice(ch);
            self.add(u64::from_le_bytes(b));
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.add(v as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.add(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }
}

pub type FxMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Fx>>;
pub type FxSet<K> = std::collections::HashSet<K, BuildHasherDefault<Fx>>;

// ---------------------------------------------------------------------------
// 524-bit fixed register bitset ([u64; 9])
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct Bits524(pub [u64; W524]);

impl Bits524 {
    pub const ZERO: Self = Self([0; W524]);
    pub const ALL: Self = Self([
        u64::MAX, u64::MAX, u64::MAX, u64::MAX,
        u64::MAX, u64::MAX, u64::MAX, u64::MAX,
        TOP_MASK,
    ]);

    #[inline]
    pub fn from_words(s: &[u64]) -> Option<Self> {
        if s.len() != W524 || (s[8] & !TOP_MASK) != 0 {
            return None;
        }
        Some(Self([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8]]))
    }

    #[inline]
    pub fn set(&mut self, u: usize) {
        if u < N_UNITS {
            self.0[u >> 6] |= 1u64 << (u & 63);
        }
    }

    #[inline]
    pub fn test(&self, u: usize) -> bool {
        u < N_UNITS && ((self.0[u >> 6] >> (u & 63)) & 1) != 0
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.0 == [0; W524]
    }

    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        for i in 0..W524 {
            if (self.0[i] & other.0[i]) != 0 {
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn and(&self, other: &Self) -> Self {
        let mut r = [0u64; W524];
        for i in 0..W524 {
            r[i] = self.0[i] & other.0[i];
        }
        Self(r)
    }

    #[inline]
    pub fn and_not(&self, other: &Self) -> Self {
        let mut r = [0u64; W524];
        for i in 0..W524 {
            r[i] = self.0[i] & !other.0[i];
        }
        Self(r)
    }

    #[inline]
    pub fn or(&self, other: &Self) -> Self {
        let mut r = [0u64; W524];
        for i in 0..W524 {
            r[i] = self.0[i] | other.0[i];
        }
        Self(r)
    }

    #[inline]
    pub fn or_assign(&mut self, other: &Self) {
        for i in 0..W524 {
            self.0[i] |= other.0[i];
        }
    }

    #[inline]
    pub fn popcount(&self) -> u32 {
        let mut c = 0u32;
        for w in self.0 {
            c += w.count_ones();
        }
        c
    }

    #[inline]
    pub fn first_set(&self) -> Option<usize> {
        for (wi, &w) in self.0.iter().enumerate() {
            if w != 0 {
                return Some((wi << 6) + w.trailing_zeros() as usize);
            }
        }
        None
    }

    #[inline]
    pub fn for_each_set(&self, mut f: impl FnMut(usize)) {
        for (wi, &w) in self.0.iter().enumerate() {
            let mut m = w;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                f((wi << 6) + b);
                m &= m - 1;
            }
        }
    }

    #[inline]
    pub fn shift_signed(&self, delta: isize) -> Self {
        if delta == 0 {
            return *self;
        }
        if delta > 0 {
            let d = delta as usize;
            if d >= N_UNITS {
                return Self::ZERO;
            }
            let ws = d >> 6;
            let bs = d & 63;
            let mut out = [0u64; W524];
            for i in ws..W524 {
                let lo = self.0[i - ws] << bs;
                let hi = if bs != 0 && i > ws {
                    self.0[i - ws - 1] >> (64 - bs)
                } else {
                    0
                };
                out[i] = lo | hi;
            }
            out[8] &= TOP_MASK;
            Self(out)
        } else {
            let d = (-delta) as usize;
            if d >= N_UNITS {
                return Self::ZERO;
            }
            let ws = d >> 6;
            let bs = d & 63;
            let mut out = [0u64; W524];
            for i in 0..(W524 - ws) {
                let lo = self.0[i + ws] >> bs;
                let hi = if bs != 0 && i + ws + 1 < W524 {
                    self.0[i + ws + 1] << (64 - bs)
                } else {
                    0
                };
                out[i] = lo | hi;
            }
            Self(out)
        }
    }
}

pub fn bitsets(words: &[u64]) -> Option<Vec<Bits524>> {
    words.chunks_exact(W524).map(Bits524::from_words).collect()
}

pub struct Rows<'a> {
    pub table: &'a [Bits524],
    pub index: &'a [u64],
}

impl std::ops::Index<usize> for Rows<'_> {
    type Output = Bits524;

    #[inline]
    fn index(&self, i: usize) -> &Bits524 {
        &self.table[self.index[i] as usize]
    }
}

pub struct Bits<'a>(pub &'a [u64]);

impl Bits<'_> {
    #[inline]
    pub fn for_each(&self, mut f: impl FnMut(usize)) {
        for (wi, &w) in self.0.iter().enumerate() {
            let mut m = w;
            while m != 0 {
                f((wi << 6) + m.trailing_zeros() as usize);
                m &= m - 1;
            }
        }
    }
}

#[derive(Default)]
pub struct Distinct {
    pub ids: FxMap<Bits524, u32>,
    pub words: Vec<u64>,
    pub table: Vec<Bits524>,
    pub last: Option<(Bits524, u32)>,
}

impl Distinct {
    pub fn id(&mut self, bits: Bits524) -> u32 {
        if let Some((prev, id)) = self.last {
            if prev == bits {
                return id;
            }
        }
        let next = self.ids.len() as u32;
        let id = *self.ids.entry(bits).or_insert(next);
        if id == next {
            self.words.extend_from_slice(&bits.0);
            self.table.push(bits);
        }
        self.last = Some((bits, id));
        id
    }
}

pub struct PerRow {
    pub at: Vec<usize>,
    pub items: Vec<usize>,
}

impl PerRow {
    pub fn new(n: usize, pairs: &[(usize, usize)]) -> Self {
        let mut at = vec![0usize; n + 1];
        for &(i, _) in pairs {
            at[i + 1] += 1;
        }
        for i in 0..n {
            at[i + 1] += at[i];
        }
        let mut fill = at.clone();
        let mut items = vec![0usize; pairs.len()];
        for &(i, x) in pairs {
            items[fill[i]] = x;
            fill[i] += 1;
        }
        PerRow { at, items }
    }

    #[inline]
    pub fn of(&self, i: usize) -> &[usize] {
        &self.items[self.at[i]..self.at[i + 1]]
    }
}

#[inline]
pub fn or_into(dst: &mut [u64], src: &[u64]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d |= *s;
    }
}

#[inline]
pub fn rows_in(rows: &[usize], s: usize, e: usize) -> &[usize] {
    &rows[rows.partition_point(|&i| i < s)..rows.partition_point(|&i| i < e)]
}

pub fn uf_find(parent: &mut [i32], x: usize) -> usize {
    let mut r = x;
    while parent[r] as usize != r {
        r = parent[r] as usize;
    }
    let mut cur = x;
    while cur != r {
        let nxt = parent[cur] as usize;
        parent[cur] = r as i32;
        cur = nxt;
    }
    r
}

pub fn uf_union(parent: &mut [i32], a: usize, b: usize) {
    let mut ra = uf_find(parent, a);
    let mut rb = uf_find(parent, b);
    if ra != rb {
        if rb < ra {
            std::mem::swap(&mut ra, &mut rb);
        }
        parent[rb] = ra as i32;
    }
}

pub fn read_edges(inp: &[u64], pos: usize, nb: usize) -> Result<(Vec<Vec<usize>>, usize), &'static str> {
    if inp.len() < pos + nb + 1 {
        return Err("truncated edge offsets");
    }
    let off = &inp[pos..pos + nb + 1];
    let data_pos = pos + nb + 1;
    let n_edges = count(off[nb], inp.len()).ok_or("edge count past the input")?;
    if inp.len() < data_pos + n_edges {
        return Err("truncated edges");
    }
    let mut out = Vec::with_capacity(nb);
    for b in 0..nb {
        let (e0, e1) = (off[b] as usize, off[b + 1] as usize);
        if e0 > e1 || e1 > n_edges {
            return Err("bad edge offsets");
        }
        let edges = &inp[data_pos + e0..data_pos + e1];
        if edges.iter().any(|&v| v as usize >= nb) {
            return Err("an edge to no block");
        }
        out.push(edges.iter().map(|&v| v as usize).collect());
    }
    Ok((out, data_pos + n_edges))
}

pub fn read_blocks(inp: &[u64], pos: usize, n: usize, nb: usize) -> Result<(Vec<(usize, usize)>, Vec<usize>), &'static str> {
    if inp.len() < pos + 3 * nb {
        return Err("truncated blocks");
    }
    let mut blocks = Vec::with_capacity(nb);
    let mut at = 0usize;
    for b in 0..nb {
        let (s, e) = (inp[pos + 2 * b] as usize, inp[pos + 2 * b + 1] as usize);
        if s != at || e < s || e > n {
            return Err("blocks that do not cover the rows in order");
        }
        blocks.push((s, e));
        at = e;
    }
    if at != n {
        return Err("blocks that do not cover the rows");
    }
    let mut rpo = Vec::with_capacity(nb);
    let mut rpo_seen = vec![false; nb];
    for &rv in &inp[pos + 2 * nb..pos + 3 * nb] {
        let b = rv as usize;
        if b >= nb || rpo_seen[b] {
            return Err("an RPO that is no order of the blocks");
        }
        rpo_seen[b] = true;
        rpo.push(b);
    }
    Ok((blocks, rpo))
}

// ---------------------------------------------------------------------------
// FFI output helpers
// ---------------------------------------------------------------------------

pub unsafe fn write_outputs(
    u64_vec: Vec<u64>,
    u8_vec: Vec<u8>,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) {
    if !out_u64.is_null() && !out_u64_len.is_null() {
        if u64_vec.is_empty() {
            *out_u64 = std::ptr::null_mut();
            *out_u64_len = 0;
        } else {
            let b = u64_vec.into_boxed_slice();
            *out_u64_len = b.len();
            *out_u64 = Box::into_raw(b) as *mut u64;
        }
    }
    if !out_u8.is_null() && !out_u8_len.is_null() {
        if u8_vec.is_empty() {
            *out_u8 = std::ptr::null_mut();
            *out_u8_len = 0;
        } else {
            let b = u8_vec.into_boxed_slice();
            *out_u8_len = b.len();
            *out_u8 = Box::into_raw(b) as *mut u8;
        }
    }
}

pub unsafe fn refuse(
    code: i32,
    msg: &str,
    out_u64: *mut *mut u64,
    out_u64_len: *mut usize,
    out_u8: *mut *mut u8,
    out_u8_len: *mut usize,
) -> i32 {
    write_outputs(Vec::new(), msg.as_bytes().to_vec(), out_u64, out_u64_len, out_u8, out_u8_len);
    code
}

pub fn utf8<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if len == 0 {
        return Some("");
    }
    if ptr.is_null() {
        return None;
    }
    std::str::from_utf8(unsafe { std::slice::from_raw_parts(ptr, len) }).ok()
}

pub fn put_text(blob: &mut Vec<u8>, chars: &mut u64, s: &[u8]) -> (u64, u64) {
    let n = s.iter().filter(|&&b| (b & 0xc0) != 0x80).count() as u64;
    let off = *chars;
    blob.extend_from_slice(s);
    *chars += n;
    (off, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bits524_top_mask_and_shift() {
        assert_eq!(Bits524::ALL.popcount() as usize, N_UNITS);
        assert!(Bits524::from_words(&[0, 0, 0, 0, 0, 0, 0, 0, 1u64 << 12]).is_none());
        let mut b = Bits524::ZERO;
        b.set(0);
        b.set(523);
        assert!(b.test(0) && b.test(523));
        assert_eq!(b.popcount(), 2);
        let mut c = Bits524::ZERO;
        c.set(62);
        c.set(63);
        let s = c.shift_signed(3);
        assert!(s.test(65) && s.test(66) && s.popcount() == 2);
        let s2 = s.shift_signed(-3);
        assert_eq!(s2, c);
    }
}
