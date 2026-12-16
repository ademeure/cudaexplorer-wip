// Copyright (c) 2026 Aroun Demeure
//! Single-pass ASCII register/reuse canonicalizer, `SequenceMatcher`-compatible + Patience/Myers
//! diff, and row alignment for KernelScope `serve/sassdiff_ops.py` and `pipeline_rows.py`.

use std::collections::HashMap;

#[inline]
fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_label_char(b: u8) -> bool {
    is_word(b) || b == b'$'
}

fn strip_reuse(src: &[u8], out: &mut Vec<u8>) {
    out.clear();
    let mut i = 0;
    while i < src.len() {
        if src[i..].starts_with(b".reuse") {
            let after = i + 6;
            if after == src.len() || !is_word(src[after]) {
                i = after;
                continue;
            }
        }
        out.push(src[i]);
        i += 1;
    }
}

fn has_reuse(src: &[u8]) -> bool {
    let mut i = 0;
    while i + 6 <= src.len() {
        if &src[i..i + 6] == b".reuse" {
            let after = i + 6;
            if after == src.len() || !is_word(src[after]) {
                return true;
            }
        }
        i += 1;
    }
    false
}

struct CanonState {
    ur: HashMap<Vec<u8>, u32>,
    up: HashMap<Vec<u8>, u32>,
    r: HashMap<Vec<u8>, u32>,
    p: HashMap<Vec<u8>, u32>,
    l: HashMap<Vec<u8>, u32>,
    reuse_buf: Vec<u8>,
    out_buf: Vec<u8>,
}

impl CanonState {
    fn new() -> Self {
        Self {
            ur: HashMap::new(),
            up: HashMap::new(),
            r: HashMap::new(),
            p: HashMap::new(),
            l: HashMap::new(),
            reuse_buf: Vec::with_capacity(128),
            out_buf: Vec::with_capacity(128),
        }
    }

    fn canon_line<'a>(&'a mut self, raw: &[u8]) -> &'a [u8] {
        let src: &[u8] = if has_reuse(raw) {
            strip_reuse(raw, &mut self.reuse_buf);
            // SAFETY: only reading reuse_buf while building out_buf
            unsafe { core::slice::from_raw_parts(self.reuse_buf.as_ptr(), self.reuse_buf.len()) }
        } else {
            raw
        };
        self.out_buf.clear();
        let mut i = 0usize;
        let len = src.len();
        while i < len {
            let at_wb = i == 0 || !is_word(src[i - 1]);
            if at_wb {
                // Architectural constants: URZ, UPT, RZ, PT
                let mut matched_arch = 0usize;
                for kw in [b"URZ".as_slice(), b"UPT", b"RZ", b"PT"] {
                    if src[i..].starts_with(kw) {
                        let end = i + kw.len();
                        if end == len || !is_word(src[end]) {
                            matched_arch = kw.len();
                            break;
                        }
                    }
                }
                if matched_arch > 0 {
                    self.out_buf.extend_from_slice(&src[i..i + matched_arch]);
                    i += matched_arch;
                    continue;
                }

                // Register tokens: UR\d+, UP\d+, R\d+, P\d+
                let reg_cls: Option<(&[u8], &str)> = if src[i..].starts_with(b"UR") {
                    Some((b"UR", "ur"))
                } else if src[i..].starts_with(b"UP") {
                    Some((b"UP", "up"))
                } else if src[i] == b'R' {
                    Some((b"R", "r"))
                } else if src[i] == b'P' {
                    Some((b"P", "p"))
                } else {
                    None
                };
                if let Some((pfx, lpfx)) = reg_cls {
                    let d_start = i + pfx.len();
                    let mut d_end = d_start;
                    while d_end < len && src[d_end].is_ascii_digit() {
                        d_end += 1;
                    }
                    if d_end > d_start && (d_end == len || !is_word(src[d_end])) {
                        let key = &src[d_start..d_end];
                        let map = match lpfx {
                            "ur" => &mut self.ur,
                            "up" => &mut self.up,
                            "r" => &mut self.r,
                            _ => &mut self.p,
                        };
                        let ord = if let Some(&v) = map.get(key) {
                            v
                        } else {
                            let v = map.len() as u32;
                            map.insert(key.to_vec(), v);
                            v
                        };
                        self.out_buf.extend_from_slice(lpfx.as_bytes());
                        push_u32_ascii(&mut self.out_buf, ord);
                        i = d_end;
                        continue;
                    }
                }
            }

            // Branch labels: `?\.L_[\w$]+`?
            let lab_start = if src[i] == b'`' && src[i + 1..].starts_with(b".L_") {
                Some(i + 1)
            } else if src[i..].starts_with(b".L_") {
                Some(i)
            } else {
                None
            };
            if let Some(ls) = lab_start {
                let mut le = ls + 3;
                while le < len && is_label_char(src[le]) {
                    le += 1;
                }
                if le > ls + 3 {
                    let key = &src[ls..le];
                    let ord = if let Some(&v) = self.l.get(key) {
                        v
                    } else {
                        let v = self.l.len() as u32;
                        self.l.insert(key.to_vec(), v);
                        v
                    };
                    self.out_buf.push(b'L');
                    push_u32_ascii(&mut self.out_buf, ord);
                    i = if le < len && src[le] == b'`' { le + 1 } else { le };
                    continue;
                }
            }

            self.out_buf.push(src[i]);
            i += 1;
        }
        &self.out_buf
    }
}

#[inline]
fn push_u32_ascii(out: &mut Vec<u8>, mut v: u32) {
    if v == 0 {
        out.push(b'0');
        return;
    }
    let mut tmp = [0u8; 10];
    let mut n = 0;
    while v > 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    for k in (0..n).rev() {
        out.push(tmp[k]);
    }
}

// ---- SequenceMatcher-compatible + fast megakernel LCS diff --------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchBlock {
    pub a: usize,
    pub b: usize,
    pub size: usize,
}

fn build_b2j(b: &[u32], autojunk: bool) -> (HashMap<u32, Vec<usize>>, Vec<bool>) {
    let n = b.len();
    let mut b2j: HashMap<u32, Vec<usize>> = HashMap::with_capacity(n.min(4096));
    for (i, &elt) in b.iter().enumerate() {
        b2j.entry(elt).or_default().push(i);
    }
    let mut is_popular = vec![false; n];
    if autojunk && n >= 200 {
        let ntest = n / 100 + 1;
        b2j.retain(|_, idxs| {
            if idxs.len() > ntest {
                for &idx in idxs.iter() {
                    is_popular[idx] = true;
                }
                false
            } else {
                true
            }
        });
    }
    (b2j, is_popular)
}

struct MatchScratch {
    j2len_a: Vec<u32>,
    j2gen_a: Vec<u32>,
    j2len_b: Vec<u32>,
    j2gen_b: Vec<u32>,
    gen: u32,
}

impl MatchScratch {
    fn new(b_len: usize) -> Self {
        Self {
            j2len_a: vec![0; b_len],
            j2gen_a: vec![0; b_len],
            j2len_b: vec![0; b_len],
            j2gen_b: vec![0; b_len],
            gen: 0,
        }
    }
}

fn find_longest_match(
    a: &[u32],
    b: &[u32],
    b2j: &HashMap<u32, Vec<usize>>,
    alo: usize,
    ahi: usize,
    blo: usize,
    bhi: usize,
    sc: &mut MatchScratch,
) -> MatchBlock {
    let mut besti = alo;
    let mut bestj = blo;
    let mut bestsize = 0usize;
    let mut use_a_as_prev = true;

    // The scratch is shared by every call of one matching_blocks, and the previous call's last row may sit in
    // either buffer with generation `sc.gen`. Skip one generation, which no row writes, so this call's first row
    // finds no previous row (difflib starts each search with an empty j2len). Restart the generations when this
    // call could run past u32::MAX.
    if sc.gen as u64 + (ahi - alo) as u64 + 2 > u32::MAX as u64 {
        sc.j2gen_a.fill(0);
        sc.j2gen_b.fill(0);
        sc.gen = 0;
    }
    sc.gen += 1;

    for i in alo..ahi {
        sc.gen += 1;
        let prev_gen = sc.gen - 1;
        let cur_gen = sc.gen;
        let (prev_len, prev_g, cur_len, cur_g) = if use_a_as_prev {
            (&sc.j2len_a, &sc.j2gen_a, &mut sc.j2len_b, &mut sc.j2gen_b)
        } else {
            (&sc.j2len_b, &sc.j2gen_b, &mut sc.j2len_a, &mut sc.j2gen_a)
        };
        if let Some(js) = b2j.get(&a[i]) {
            let start_pos = js.partition_point(|&j| j < blo);
            for &j in &js[start_pos..] {
                if j >= bhi {
                    break;
                }
                let prev_k = if j > blo && prev_g[j - 1] == prev_gen {
                    prev_len[j - 1]
                } else {
                    0
                };
                let k = prev_k + 1;
                cur_len[j] = k;
                cur_g[j] = cur_gen;
                if (k as usize) > bestsize {
                    bestsize = k as usize;
                    besti = i + 1 - bestsize;
                    bestj = j + 1 - bestsize;
                }
            }
        }
        use_a_as_prev = !use_a_as_prev;
    }

    // Extend past non-junk (e.g. popular items excluded by autojunk) matching Python difflib
    while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
        besti -= 1;
        bestj -= 1;
        bestsize += 1;
    }
    while besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize] {
        bestsize += 1;
    }
    MatchBlock { a: besti, b: bestj, size: bestsize }
}

/// Patience LCS anchors for huge megakernel ranges (> 20000) where Ratcliff chain scans would be slow.
fn patience_anchors(a: &[u32], b: &[u32], alo: usize, ahi: usize, blo: usize, bhi: usize) -> Vec<MatchBlock> {
    let mut ca: HashMap<u32, (u32, usize)> = HashMap::new();
    let mut cb: HashMap<u32, (u32, usize)> = HashMap::new();
    for i in alo..ahi {
        ca.entry(a[i]).and_modify(|e| e.0 += 1).or_insert((1, i));
    }
    for j in blo..bhi {
        cb.entry(b[j]).and_modify(|e| e.0 += 1).or_insert((1, j));
    }
    // Unique elements in both sides, in order of appearance in a
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in alo..ahi {
        let tok = a[i];
        if ca.get(&tok).map(|x| x.0) == Some(1) {
            if let Some(&(cnt, j)) = cb.get(&tok) {
                if cnt == 1 {
                    pairs.push((i, j));
                }
            }
        }
    }
    if pairs.is_empty() {
        return Vec::new();
    }
    // Patience sorting / LIS on j
    let mut piles_j: Vec<usize> = Vec::new();
    let mut piles_idx: Vec<usize> = Vec::new();
    let mut prev = vec![usize::MAX; pairs.len()];
    for (idx, &(_i, j)) in pairs.iter().enumerate() {
        let pos = piles_j.partition_point(|&pj| pj < j);
        if pos > 0 {
            prev[idx] = piles_idx[pos - 1];
        }
        if pos == piles_j.len() {
            piles_j.push(j);
            piles_idx.push(idx);
        } else {
            piles_j[pos] = j;
            piles_idx[pos] = idx;
        }
    }
    let mut anchors = Vec::new();
    let mut cur = *piles_idx.last().unwrap();
    while cur != usize::MAX {
        let (i, j) = pairs[cur];
        anchors.push((i, j));
        cur = prev[cur];
    }
    anchors.reverse();

    // Coalesce contiguous anchors into MatchBlocks
    let mut out = Vec::new();
    for (i, j) in anchors {
        if let Some(last) = out.last_mut() {
            let lb: &mut MatchBlock = last;
            if lb.a + lb.size == i && lb.b + lb.size == j {
                lb.size += 1;
                continue;
            }
        }
        out.push(MatchBlock { a: i, b: j, size: 1 });
    }
    out
}

pub fn matching_blocks(a: &[u32], b: &[u32], autojunk: bool) -> Vec<MatchBlock> {
    if a == b {
        return vec![MatchBlock { a: 0, b: 0, size: a.len() }];
    }
    let (b2j, _) = build_b2j(b, autojunk);
    let large_mode = a.len().max(b.len()) > 20_000;
    let mut sc = MatchScratch::new(b.len());
    let mut queue = vec![(0usize, a.len(), 0usize, b.len())];
    let mut matching: Vec<MatchBlock> = Vec::new();

    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        if alo >= ahi || blo >= bhi {
            continue;
        }
        if large_mode && (ahi - alo) > 4000 && (bhi - blo) > 4000 {
            let anchors = patience_anchors(a, b, alo, ahi, blo, bhi);
            if !anchors.is_empty() {
                let mut ca = alo;
                let mut cb = blo;
                for m in anchors {
                    if ca < m.a && cb < m.b {
                        queue.push((ca, m.a, cb, m.b));
                    }
                    matching.push(m);
                    ca = m.a + m.size;
                    cb = m.b + m.size;
                }
                if ca < ahi && cb < bhi {
                    queue.push((ca, ahi, cb, bhi));
                }
                continue;
            }
            // No line is unique to both sides (a long run of one repeated instruction, say), so a Ratcliff scan
            // here could take (ahi - alo) * (bhi - blo) steps inside one call nothing can cancel. Match the
            // common head and tail in linear time and leave the middle unmatched, which shows as one hunk.
            let mut head = 0;
            while alo + head < ahi && blo + head < bhi && a[alo + head] == b[blo + head] {
                head += 1;
            }
            let mut tail = 0;
            while alo + head + tail < ahi && blo + head + tail < bhi && a[ahi - 1 - tail] == b[bhi - 1 - tail] {
                tail += 1;
            }
            if head > 0 {
                matching.push(MatchBlock { a: alo, b: blo, size: head });
            }
            if tail > 0 {
                matching.push(MatchBlock { a: ahi - tail, b: bhi - tail, size: tail });
            }
            continue;
        }
        let m = find_longest_match(a, b, &b2j, alo, ahi, blo, bhi, &mut sc);
        if m.size > 0 {
            if alo < m.a && blo < m.b {
                queue.push((alo, m.a, blo, m.b));
            }
            matching.push(m);
            if m.a + m.size < ahi && m.b + m.size < bhi {
                queue.push((m.a + m.size, ahi, m.b + m.size, bhi));
            }
        }
    }

    matching.sort_unstable_by_key(|m| (m.a, m.b));
    let mut coalesced: Vec<MatchBlock> = Vec::with_capacity(matching.len());
    for m in matching {
        if let Some(last) = coalesced.last_mut() {
            if last.a + last.size == m.a && last.b + last.size == m.b {
                last.size += m.size;
                continue;
            }
        }
        coalesced.push(m);
    }
    coalesced
}

// ---- C ABI structures & wrappers -----------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsAlignPair {
    pub a_idx: u32,
    pub b_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsAlignSummary {
    pub status: u32,
    pub pairs_ptr: *const KsAlignPair,
    pub pairs_len: usize,
}

pub struct AlignHandle {
    _pairs: Vec<KsAlignPair>,
    pub summary: KsAlignSummary,
}

impl AlignHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _pairs: Vec::new(),
            summary: KsAlignSummary {
                status,
                pairs_ptr: core::ptr::null(),
                pairs_len: 0,
            },
        }
    }
}

pub fn align_rows_bytes(
    a_bytes: &[u8],
    a_offs: &[u32], // len = na + 1
    b_bytes: &[u8],
    b_offs: &[u32], // len = nb + 1
    autojunk: bool,
) -> AlignHandle {
    if a_offs.is_empty() || b_offs.is_empty() {
        return AlignHandle::from_err(1);
    }
    let na = a_offs.len() - 1;
    let nb = b_offs.len() - 1;
    let mut intern: HashMap<&[u8], u32> = HashMap::with_capacity(na.max(nb));
    let mut a_ids = Vec::with_capacity(na);
    let mut b_ids = Vec::with_capacity(nb);
    for i in 0..na {
        let s = &a_bytes[a_offs[i] as usize..a_offs[i + 1] as usize];
        let next_id = intern.len() as u32;
        let id = *intern.entry(s).or_insert(next_id);
        a_ids.push(id);
    }
    for i in 0..nb {
        let s = &b_bytes[b_offs[i] as usize..b_offs[i + 1] as usize];
        let next_id = intern.len() as u32;
        let id = *intern.entry(s).or_insert(next_id);
        b_ids.push(id);
    }

    let blocks = matching_blocks(&a_ids, &b_ids, autojunk);
    let total_pairs: usize = blocks.iter().map(|m| m.size).sum();
    let mut pairs = Vec::with_capacity(total_pairs);
    for m in blocks {
        for k in 0..m.size {
            pairs.push(KsAlignPair { a_idx: (m.a + k) as u32, b_idx: (m.b + k) as u32 });
        }
    }
    let mut h = AlignHandle {
        _pairs: pairs,
        summary: KsAlignSummary { status: 0, pairs_ptr: core::ptr::null(), pairs_len: 0 },
    };
    h.summary.pairs_ptr = h._pairs.as_ptr();
    h.summary.pairs_len = h._pairs.len();
    h
}

pub const OP_EQUAL: u8 = 0;
pub const OP_REPLACE: u8 = 1;
pub const OP_DELETE: u8 = 2;
pub const OP_INSERT: u8 = 3;

pub const LINE_SAME: u8 = 0;
pub const LINE_RENAMED: u8 = 1;
pub const LINE_ENC: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsDiffHunk {
    pub op: u8,
    pub truncated: u8,
    pub is_head_tail: u8, // 1 if equal hunk > 2*ctx+1 (split into head & tail), else 0
    pub _pad: u8,
    pub a0: u32,
    pub a1: u32,
    pub b0: u32,
    pub b1: u32,
    pub renamed: u32,
    pub encoding_only: u32,
    pub eq_off: u32, // start in eq_lines for lines (or head)
    pub eq_len: u32,
    pub tail_off: u32,
    pub tail_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsEqLine {
    pub a_idx: u32,
    pub b_idx: u32,
    pub kind: u8, // LINE_SAME, LINE_RENAMED, LINE_ENC
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsSassDiffSummary {
    pub status: u32,
    pub same: u64,
    pub renamed_only: u64,
    pub encoding_only: u64,
    pub changed: u64,
    pub added: u64,
    pub removed: u64,
    pub identical: u8,
    pub identical_modulo_regs: u8,
    pub _pad: [u8; 6],
    pub hunks_ptr: *const KsDiffHunk,
    pub hunks_len: usize,
    pub eq_lines_ptr: *const KsEqLine,
    pub eq_lines_len: usize,
}

pub struct SassDiffHandle {
    _hunks: Vec<KsDiffHunk>,
    _eq_lines: Vec<KsEqLine>,
    pub summary: KsSassDiffSummary,
}

impl SassDiffHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _hunks: Vec::new(),
            _eq_lines: Vec::new(),
            summary: KsSassDiffSummary {
                status,
                same: 0,
                renamed_only: 0,
                encoding_only: 0,
                changed: 0,
                added: 0,
                removed: 0,
                identical: 0,
                identical_modulo_regs: 0,
                _pad: [0; 6],
                hunks_ptr: core::ptr::null(),
                hunks_len: 0,
                eq_lines_ptr: core::ptr::null(),
                eq_lines_len: 0,
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sass_diff(
    a_bytes: &[u8],
    a_offs: &[u32],
    a_wlo: &[u64],
    a_whi: &[u64],
    a_has_w: &[u8],
    b_bytes: &[u8],
    b_offs: &[u32],
    b_wlo: &[u64],
    b_whi: &[u64],
    b_has_w: &[u8],
    equal_context: usize,
    max_hunk_lines: usize,
) -> SassDiffHandle {
    if a_offs.is_empty() || b_offs.is_empty() {
        return SassDiffHandle::from_err(1);
    }
    let na = a_offs.len() - 1;
    let nb = b_offs.len() - 1;
    if a_wlo.len() != na || a_whi.len() != na || a_has_w.len() != na
        || b_wlo.len() != nb || b_whi.len() != nb || b_has_w.len() != nb
    {
        return SassDiffHandle::from_err(1);
    }

    let mut intern: HashMap<Vec<u8>, u32> = HashMap::with_capacity(na.max(nb));
    let mut ca = CanonState::new();
    let mut a_ids = Vec::with_capacity(na);
    for i in 0..na {
        let raw = &a_bytes[a_offs[i] as usize..a_offs[i + 1] as usize];
        let c = ca.canon_line(raw);
        let id = if let Some(&v) = intern.get(c) {
            v
        } else {
            let v = intern.len() as u32;
            intern.insert(c.to_vec(), v);
            v
        };
        a_ids.push(id);
    }
    let mut cb = CanonState::new();
    let mut b_ids = Vec::with_capacity(nb);
    for i in 0..nb {
        let raw = &b_bytes[b_offs[i] as usize..b_offs[i + 1] as usize];
        let c = cb.canon_line(raw);
        let id = if let Some(&v) = intern.get(c) {
            v
        } else {
            let v = intern.len() as u32;
            intern.insert(c.to_vec(), v);
            v
        };
        b_ids.push(id);
    }

    let mut mblocks = matching_blocks(&a_ids, &b_ids, false);
    mblocks.push(MatchBlock { a: na, b: nb, size: 0 });

    let mut hunks: Vec<KsDiffHunk> = Vec::new();
    let mut eq_lines: Vec<KsEqLine> = Vec::new();
    let mut same: u64 = 0;
    let mut renamed_only: u64 = 0;
    let mut encoding_only: u64 = 0;
    let mut changed: u64 = 0;
    let mut added: u64 = 0;
    let mut removed: u64 = 0;
    let mut equal_all = true;
    let mut rb_a = Vec::with_capacity(128);
    let mut rb_b = Vec::with_capacity(128);

    let line_kind = |ai: usize, bi: usize, rb_a: &mut Vec<u8>, rb_b: &mut Vec<u8>| -> u8 {
        let ra = &a_bytes[a_offs[ai] as usize..a_offs[ai + 1] as usize];
        let rb = &b_bytes[b_offs[bi] as usize..b_offs[bi + 1] as usize];
        if ra == rb {
            if a_has_w[ai] != 0
                && b_has_w[bi] != 0
                && (a_wlo[ai] != b_wlo[bi] || a_whi[ai] != b_whi[bi])
            {
                LINE_ENC
            } else {
                LINE_SAME
            }
        } else {
            strip_reuse(ra, rb_a);
            strip_reuse(rb, rb_b);
            if rb_a == rb_b { LINE_ENC } else { LINE_RENAMED }
        }
    };

    let mut ia = 0usize;
    let mut ib = 0usize;
    for mb in mblocks {
        if ia < mb.a || ib < mb.b {
            equal_all = false;
            let op = if ia < mb.a && ib < mb.b {
                OP_REPLACE
            } else if ia < mb.a {
                OP_DELETE
            } else {
                OP_INSERT
            };
            let da = mb.a - ia;
            let db = mb.b - ib;
            let truncated = if da > max_hunk_lines || db > max_hunk_lines { 1 } else { 0 };
            hunks.push(KsDiffHunk {
                op,
                truncated,
                is_head_tail: 0,
                _pad: 0,
                a0: ia as u32,
                a1: (ia + da.min(max_hunk_lines)) as u32,
                b0: ib as u32,
                b1: (ib + db.min(max_hunk_lines)) as u32,
                renamed: 0,
                encoding_only: 0,
                eq_off: 0,
                eq_len: 0,
                tail_off: 0,
                tail_len: 0,
            });
            match op {
                OP_REPLACE => changed += da.max(db) as u64,
                OP_DELETE => removed += da as u64,
                OP_INSERT => added += db as u64,
                _ => {}
            }
        }
        if mb.size > 0 {
            let n_eq = mb.size;
            let mut h_ren: u32 = 0;
            let mut h_enc: u32 = 0;
            let is_ht = n_eq > 2 * equal_context + 1;
            let eq_off = eq_lines.len() as u32;
            let mut tail_off = 0u32;
            let mut eq_len = 0u32;
            let mut tail_len = 0u32;

            for k in 0..n_eq {
                let ai = mb.a + k;
                let bi = mb.b + k;
                let kind = line_kind(ai, bi, &mut rb_a, &mut rb_b);
                if kind == LINE_RENAMED {
                    h_ren += 1;
                } else if kind == LINE_ENC {
                    h_enc += 1;
                }
                if !is_ht {
                    eq_lines.push(KsEqLine { a_idx: ai as u32, b_idx: bi as u32, kind, _pad: [0; 3] });
                    eq_len += 1;
                } else if k < equal_context {
                    eq_lines.push(KsEqLine { a_idx: ai as u32, b_idx: bi as u32, kind, _pad: [0; 3] });
                    eq_len += 1;
                }
            }
            if is_ht {
                tail_off = eq_lines.len() as u32;
                for k in (n_eq - equal_context)..n_eq {
                    let ai = mb.a + k;
                    let bi = mb.b + k;
                    let kind = line_kind(ai, bi, &mut rb_a, &mut rb_b);
                    eq_lines.push(KsEqLine { a_idx: ai as u32, b_idx: bi as u32, kind, _pad: [0; 3] });
                    tail_len += 1;
                }
            }

            renamed_only += h_ren as u64;
            encoding_only += h_enc as u64;
            same += (n_eq as u64) - (h_ren as u64) - (h_enc as u64);

            hunks.push(KsDiffHunk {
                op: OP_EQUAL,
                truncated: 0,
                is_head_tail: if is_ht { 1 } else { 0 },
                _pad: 0,
                a0: mb.a as u32,
                a1: (mb.a + n_eq) as u32,
                b0: mb.b as u32,
                b1: (mb.b + n_eq) as u32,
                renamed: h_ren,
                encoding_only: h_enc,
                eq_off,
                eq_len,
                tail_off,
                tail_len,
            });
        }
        ia = mb.a + mb.size;
        ib = mb.b + mb.size;
    }

    let identical = equal_all && renamed_only == 0 && encoding_only == 0;
    let mut h = SassDiffHandle {
        _hunks: hunks,
        _eq_lines: eq_lines,
        summary: KsSassDiffSummary {
            status: 0,
            same,
            renamed_only,
            encoding_only,
            changed,
            added,
            removed,
            identical: if identical { 1 } else { 0 },
            identical_modulo_regs: if equal_all { 1 } else { 0 },
            _pad: [0; 6],
            hunks_ptr: core::ptr::null(),
            hunks_len: 0,
            eq_lines_ptr: core::ptr::null(),
            eq_lines_len: 0,
        },
    };
    h.summary.hunks_ptr = h._hunks.as_ptr();
    h.summary.hunks_len = h._hunks.len();
    h.summary.eq_lines_ptr = h._eq_lines.as_ptr();
    h.summary.eq_lines_len = h._eq_lines.len();
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalize_preserves_arch_constants_and_renames_regs() {
        let mut c = CanonState::new();
        assert_eq!(
            core::str::from_utf8(c.canon_line(b"FFMA R3, R4.reuse, RZ, UR12")).unwrap(),
            "FFMA r0, r1, RZ, ur0"
        );
        assert_eq!(
            core::str::from_utf8(c.canon_line(b"@P0 BRA `.L_x_0`")).unwrap(),
            "@p0 BRA L0"
        );
        assert_eq!(
            core::str::from_utf8(c.canon_line(b"MOV URZ, PT")).unwrap(),
            "MOV URZ, PT"
        );
    }

    #[test]
    fn align_rows_identical_and_edit() {
        let a = b"MOV R0, 1EXIT";
        let a_offs = [0, 9, 13];
        let b = b"MOV R0, 1NOPEXIT";
        let b_offs = [0, 9, 12, 16];
        let h = align_rows_bytes(a, &a_offs, b, &b_offs, true);
        assert_eq!(h._pairs.len(), 2);
        assert_eq!((h._pairs[0].a_idx, h._pairs[0].b_idx), (0, 0));
        assert_eq!((h._pairs[1].a_idx, h._pairs[1].b_idx), (1, 2));
    }
}
