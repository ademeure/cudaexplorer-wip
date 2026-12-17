// Copyright (c) 2026 Aroun Demeure
//! Native bank-port timing (`queue_region`, `prefetch_region`) and row-walk state machine
//! (`_walk_rows` / `_Reuse` / `_bank_load`) for KernelScope `bank_timing.py` and `bankmodel.py`.

use std::collections::{BTreeMap, HashMap};

// ---- Stack ring buffer for queue_region ---------------------------------------------------

struct Ring16 {
    buf: [i64; 16],
    head: usize,
    len: usize,
    heap: Vec<i64>,
    cap: usize,
}

impl Ring16 {
    fn new(cap: usize) -> Self {
        Self {
            buf: [0; 16],
            head: 0,
            len: 0,
            heap: if cap > 16 { vec![0; cap] } else { Vec::new() },
            cap,
        }
    }

    #[inline]
    fn push_cap(&mut self, v: i64) {
        if self.cap == 0 {
            return;
        }
        if self.cap <= 16 {
            if self.len < self.cap {
                let idx = (self.head + self.len) % self.cap;
                self.buf[idx] = v;
                self.len += 1;
            } else {
                self.buf[self.head] = v;
                self.head = (self.head + 1) % self.cap;
            }
        } else if self.len < self.cap {
            let idx = (self.head + self.len) % self.cap;
            self.heap[idx] = v;
            self.len += 1;
        } else {
            self.heap[self.head] = v;
            self.head = (self.head + 1) % self.cap;
        }
    }

    #[inline]
    fn get(&self, i: usize) -> i64 {
        if self.cap <= 16 {
            self.buf[(self.head + i) % self.cap]
        } else {
            self.heap[(self.head + i) % self.cap]
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsQueueSummary {
    pub status: u32,
    pub t_end: i64,
    pub unsettled: u64,
    pub waits_ptr: *const i64,
    pub waits_len: usize,
    pub costs_ptr: *const i64,
    pub costs_len: usize,
    pub edge_ptr: *const u32,
    pub edge_len: usize,
}

pub struct QueueHandle {
    _waits: Vec<i64>,
    _costs: Vec<i64>,
    _edge: Vec<u32>,
    pub summary: KsQueueSummary,
}

impl QueueHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _waits: Vec::new(),
            _costs: Vec::new(),
            _edge: Vec::new(),
            summary: KsQueueSummary {
                status,
                t_end: 0,
                unsettled: 0,
                waits_ptr: core::ptr::null(),
                waits_len: 0,
                costs_ptr: core::ptr::null(),
                costs_len: 0,
                edge_ptr: core::ptr::null(),
                edge_len: 0,
            },
        }
    }
}

pub fn queue_region(
    q: &[i64],
    gaps: &[i64],
    k: usize,
    nb: usize,
    blame: &[u8],
    unit: i64,
    walk_limit: usize,
    edge_lim: i64,
) -> QueueHandle {
    let n = gaps.len();
    if nb == 0 || q.len() != n * nb || blame.len() != n {
        return QueueHandle::from_err(1);
    }
    let want = blame.iter().any(|&b| b != 0);
    let mut issues = vec![0i64; n];
    let mut waits = vec![0i64; n];
    let mut ends = vec![0i64; n];
    let mut pfh = if want { vec![0i64; (n + 1) * nb] } else { Vec::new() };
    let mut pf_stack = [0i64; 16];
    let mut pf_heap = if nb > 16 { vec![0i64; nb] } else { Vec::new() };
    let pf: &mut [i64] = if nb <= 16 { &mut pf_stack[..nb] } else { &mut pf_heap[..nb] };

    let mut nxt: i64 = 0;
    for j in 0..n {
        let o = j * nb;
        if want {
            pfh[o..o + nb].copy_from_slice(pf);
        }
        let mut iss = nxt;
        if k > 0 && j >= k && ends[j - k] > iss {
            iss = ends[j - k];
        }
        let mut end = iss;
        for b in 0..nb {
            let r = q[o + b];
            if r != 0 {
                let mut s = pf[b];
                if s < iss {
                    s = iss;
                }
                s += r * unit;
                pf[b] = s;
                if s > end {
                    end = s;
                }
            }
        }
        issues[j] = iss;
        waits[j] = iss - nxt;
        ends[j] = end;
        nxt = iss + gaps[j];
    }
    let mut t_end = nxt;
    if k > 0 && n >= k && ends[n - k] > t_end {
        t_end = ends[n - k];
    }
    if want {
        pfh[n * nb..(n + 1) * nb].copy_from_slice(pf);
    }

    let mut costs = vec![0i64; n];
    let mut unsettled: u64 = 0;
    let mut edge_rows: Vec<u32> = Vec::new();
    let mut cpf_stack = [0i64; 16];
    let mut cpf_heap = if nb > 16 { vec![0i64; nb] } else { Vec::new() };
    let cpf: &mut [i64] = if nb <= 16 { &mut cpf_stack[..nb] } else { &mut cpf_heap[..nb] };

    for j in 0..n {
        if blame[j] == 0 {
            continue;
        }
        let mut o = j * nb;
        cpf.copy_from_slice(&pfh[o..o + nb]);
        let mut iss = issues[j];
        let mut cends = Ring16::new(k);
        let start_e = if k > 1 { j.saturating_sub(k - 1) } else { j };
        for &ev in &ends[start_e..j] {
            cends.push_cap(ev);
        }
        let mut m = j;
        let mut stuck = 0u64;
        let d: i64;
        loop {
            let mut end = iss;
            for b in 0..nb {
                let r = q[o + b];
                if r != 0 {
                    let mut s = cpf[b];
                    if s < iss {
                        s = iss;
                    }
                    s += if m > j { r * unit } else { unit };
                    cpf[b] = s;
                    if s > end {
                        end = s;
                    }
                }
            }
            cends.push_cap(end);
            let ri = issues[m];
            let next_o = (m + 1) * nb;
            let mut same = true;
            for b in 0..nb {
                let a = (cpf[b] - iss).max(0);
                let c = (pfh[next_o + b] - ri).max(0);
                if a != c {
                    same = false;
                    break;
                }
            }
            if same {
                let lo = m + 1 - cends.len;
                for x in 0..cends.len {
                    let a = (cends.get(x) - iss).max(0);
                    let c = (ends[lo + x] - ri).max(0);
                    if a != c {
                        same = false;
                        break;
                    }
                }
            }
            if same || m - j >= walk_limit {
                d = ri - iss;
                stuck = if same { 0 } else { 1 };
                break;
            }
            m += 1;
            iss += gaps[m - 1];
            if k > 0 && cends.len == k && cends.get(0) > iss {
                iss = cends.get(0);
            }
            if m == n {
                if edge_lim >= 0 && (j as i64) < edge_lim {
                    edge_rows.push(j as u32);
                }
                d = t_end - iss;
                break;
            }
            o = m * nb;
        }
        costs[j] = d.max(0);
        unsettled += stuck;
    }

    let mut h = QueueHandle {
        _waits: waits,
        _costs: costs,
        _edge: edge_rows,
        summary: KsQueueSummary {
            status: 0,
            t_end,
            unsettled,
            waits_ptr: core::ptr::null(),
            waits_len: 0,
            costs_ptr: core::ptr::null(),
            costs_len: 0,
            edge_ptr: core::ptr::null(),
            edge_len: 0,
        },
    };
    h.summary.waits_ptr = h._waits.as_ptr();
    h.summary.waits_len = h._waits.len();
    h.summary.costs_ptr = h._costs.as_ptr();
    h.summary.costs_len = h._costs.len();
    h.summary.edge_ptr = h._edge.as_ptr();
    h.summary.edge_len = h._edge.len();
    h
}

// ---- prefetch_region -----------------------------------------------------------------------

#[derive(Clone)]
struct BankBusy {
    items: Vec<i64>, // sorted ascending; typically 0..6 entries
}

impl BankBusy {
    #[inline]
    fn new() -> Self {
        Self { items: Vec::with_capacity(8) }
    }

    #[inline]
    fn prune_le(&mut self, lim: i64) {
        if !self.items.is_empty() && self.items[0] <= lim {
            let pos = self.items.partition_point(|&s| s <= lim);
            if pos > 0 {
                self.items.drain(..pos);
            }
        }
    }

    #[inline]
    fn conflicts(&self, c: i64, u: i64) -> bool {
        for &s in &self.items {
            let d = c - s;
            if d > -u && d < u {
                return true;
            }
        }
        false
    }

    #[inline]
    fn extend_sorted(&mut self, added: &[i64]) {
        if added.is_empty() {
            return;
        }
        self.items.extend_from_slice(added);
        self.items.sort_unstable();
    }
}

#[derive(Clone, PartialEq, Eq)]
struct P1Key {
    hash: u64,
    carry: i64,
    lens: Vec<u16>,
    vals: Vec<i64>,
}

fn make_p1_key(busy: &[BankBusy], t: i64, g: i64, carry: i64, early: i64, u: i64) -> P1Key {
    let lim = t + g + carry * u - (early + 1) * u;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325 ^ (carry as u64);
    let mut lens = Vec::with_capacity(busy.len());
    let mut vals = Vec::with_capacity(8);
    for bl in busy {
        let mut cnt: u16 = 0;
        for &s in &bl.items {
            if s > lim {
                let d = s - t;
                vals.push(d);
                cnt += 1;
                hash = hash.wrapping_mul(0x0100_0000_01b3) ^ (d as u64);
            }
        }
        lens.push(cnt);
        hash = hash.wrapping_mul(0x0100_0000_01b3) ^ (cnt as u64);
    }
    P1Key { hash, carry, lens, vals }
}

fn p1_try(
    t: i64,
    o: usize,
    r: &[i64],
    e: &[u8],
    lt: &[i64],
    busy: &[BankBusy],
    nb: usize,
    u: i64,
    early: i64,
    loff: i64,
    cap: bool,
    noe: bool,
    scratch: &mut [Vec<i64>],
) -> Option<(i64, Option<i64>, bool)> {
    let mut carry: i64 = 0;
    let mut max_start: Option<i64> = None;
    let mut any_early = false;
    for b in 0..nb {
        let bl = &busy[b];
        let take = &mut scratch[b];
        take.clear();
        let late = lt[o + b];
        if late != 0 {
            if late > 1 {
                return None;
            }
            let c = t + loff * u;
            if bl.conflicts(c, u) {
                return None;
            }
            take.push(c);
        }
        let mut k = r[o + b];
        if cap {
            k = if late != 0 { 0 } else { k.min(1) };
        }
        if k > 0 {
            let lo = if e[o + b] != 0 && !noe { -early } else { 0 };
            let mut hi = (lo + k - 1).max(1);
            if late != 0 && lo <= loff && loff <= hi && hi - lo < k {
                hi += 1;
            }
            if hi - 1 > carry {
                carry = hi - 1;
            }
            let mut c = t + lo * u;
            let end = t + hi * u;
            let mut need = k;
            while c <= end {
                if !take.contains(&c) && !bl.conflicts(c, u) {
                    take.push(c);
                    need -= 1;
                    if need == 0 {
                        break;
                    }
                }
                c += u;
            }
            if need != 0 {
                return None;
            }
        }
        for &s in take.iter() {
            max_start = Some(match max_start {
                Some(cur) => cur.max(s),
                None => s,
            });
            if s < t {
                any_early = true;
            }
        }
    }
    Some((carry, max_start, any_early))
}

fn p1_issue(
    tmin: i64,
    o: usize,
    r: &[i64],
    e: &[u8],
    lt: &[i64],
    busy: &mut [BankBusy],
    nb: usize,
    u: i64,
    early: i64,
    loff: i64,
    cap: bool,
    noe: bool,
    scratch: &mut [Vec<i64>],
) -> Option<(i64, i64, Option<i64>, bool)> {
    let lim = tmin - (early + 1) * u;
    for bl in busy.iter_mut() {
        bl.prune_le(lim);
    }
    for step in 0..64i64 {
        let t = tmin + step * u;
        if let Some((carry, max_start, any_early)) =
            p1_try(t, o, r, e, lt, busy, nb, u, early, loff, cap, noe, scratch)
        {
            for b in 0..nb {
                busy[b].extend_sorted(&scratch[b]);
            }
            return Some((t, carry, max_start, any_early));
        }
    }
    None
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsPrefetchCost {
    pub row: i64,
    pub val: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsPrefetchSummary {
    pub status: u32, // 0 = ok, 1 = bad args, 2 = no issue cycle in 64
    pub t_end: i64,
    pub unsettled: u64,
    pub waits_ptr: *const i64,
    pub waits_len: usize,
    pub costs_ptr: *const KsPrefetchCost,
    pub costs_len: usize,
    pub pf_out_ptr: *const KsPrefetchCost,
    pub pf_out_len: usize,
    pub edge_ptr: *const i64,
    pub edge_len: usize,
}

pub struct PrefetchHandle {
    _waits: Vec<i64>,
    _costs: Vec<KsPrefetchCost>,
    _pf_out: Vec<KsPrefetchCost>,
    _edge: Vec<i64>,
    pub summary: KsPrefetchSummary,
}

impl PrefetchHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _waits: Vec::new(),
            _costs: Vec::new(),
            _pf_out: Vec::new(),
            _edge: Vec::new(),
            summary: KsPrefetchSummary {
                status,
                t_end: 0,
                unsettled: 0,
                waits_ptr: core::ptr::null(),
                waits_len: 0,
                costs_ptr: core::ptr::null(),
                costs_len: 0,
                pf_out_ptr: core::ptr::null(),
                pf_out_len: 0,
                edge_ptr: core::ptr::null(),
                edge_len: 0,
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prefetch_region(
    r: &[i64],
    e: &[u8],
    lt: &[i64],
    g: &[i64],
    irow: &[i64],
    blame_item: &[u8],
    pf_item: &[u8],
    nb: usize,
    early: i64,
    loff: i64,
    unit: i64,
    walk_limit: usize,
    cap_all: bool,
    shortcut: bool,
    want_pf_out: bool,
    edge_lim: i64,
) -> PrefetchHandle {
    let m = g.len();
    if nb == 0 || r.len() != m * nb || e.len() != m * nb || lt.len() != m * nb
        || irow.len() != m || blame_item.len() != m || pf_item.len() != m
    {
        return PrefetchHandle::from_err(1);
    }

    let want = blame_item.iter().any(|&v| v != 0) || pf_item.iter().any(|&v| v != 0);
    let mut busy: Vec<BankBusy> = (0..nb).map(|_| BankBusy::new()).collect();
    let mut scratch: Vec<Vec<i64>> = (0..nb).map(|_| Vec::with_capacity(4)).collect();

    let mut issue = vec![0i64; m];
    let mut waits = vec![0i64; m];
    let mut keys: Vec<Option<P1Key>> = if want { vec![None; m] } else { Vec::new() };
    let mut pre = if want_pf_out { vec![false; m] } else { Vec::new() };
    let mut carries = if want { vec![0i64; m] } else { Vec::new() };
    let mut reach = if want { vec![0i64; m] } else { Vec::new() };

    struct Snap {
        x: usize,
        busy: Vec<BankBusy>,
        base: i64,
        c_prev: i64,
    }
    let mut snaps: Vec<Snap> = Vec::new();
    let mut nxt: i64 = 0;
    let mut c_prev: i64 = 0;

    for x in 0..m {
        let base = nxt;
        if want {
            let row = irow[x];
            if (blame_item[x] != 0 || pf_item[x] != 0) && (x == 0 || irow[x - 1] != row) {
                snaps.push(Snap { x, busy: busy.clone(), base, c_prev });
            }
        }
        let Some((t, carry, last, early_read)) = p1_issue(
            base + c_prev * unit,
            x * nb,
            r,
            e,
            lt,
            &mut busy,
            nb,
            unit,
            early,
            loff,
            cap_all,
            false,
            &mut scratch,
        ) else {
            return PrefetchHandle::from_err(2);
        };
        if want_pf_out {
            pre[x] = early_read;
        }
        issue[x] = t;
        waits[x] = t - base;
        nxt = t + g[x];
        c_prev = carry;
        if want {
            carries[x] = carry;
            reach[x] = last.unwrap_or(t);
            keys[x] = Some(make_p1_key(&busy, t, g[x], carry, early, unit));
        }
    }
    let t_end = nxt + c_prev * unit;

    let eu = (early + 1) * unit;
    let costs_nothing = |x: usize, y: usize| -> (bool, bool) {
        let mut top = reach[x..y].iter().copied().max().unwrap_or(i64::MIN);
        for z in x..m {
            if z >= y && issue[z] - waits[z] > top + eu {
                return (waits[z] == 0, false);
            }
            if waits[z] != 0 || (z < y && carries[z] != 0) {
                return (false, false);
            }
            if reach[z] > top {
                top = reach[z];
            }
        }
        (true, true)
    };

    let mut run_walk = |x: usize, y: usize, snap: &Snap, cap: bool| -> Option<(i64, u64, bool)> {
        let mut cb = snap.busy.clone();
        let mut base = snap.base;
        let mut cp = snap.c_prev;
        let mut z = x;
        loop {
            let (t, carry, _l, _p) = p1_issue(
                base + cp * unit,
                z * nb,
                r,
                e,
                lt,
                &mut cb,
                nb,
                unit,
                early,
                loff,
                cap && z < y,
                !cap && z < y,
                &mut scratch,
            )?;
            if z + 1 >= y {
                let k = make_p1_key(&cb, t, g[z], carry, early, unit);
                let rk = keys[z].as_ref().unwrap();
                if k.hash == rk.hash && k == *rk {
                    return Some((issue[z] - t, 0, false));
                }
                if z - (y - 1) >= walk_limit {
                    return Some((issue[z] - t, if cap { 1 } else { 0 }, false));
                }
            }
            z += 1;
            if z == m {
                return Some((t_end - (t + g[z - 1] + carry * unit), 0, true));
            }
            base = t + g[z - 1];
            cp = carry;
        }
    };

    let mut costs: Vec<KsPrefetchCost> = Vec::new();
    let mut pf_out: Vec<KsPrefetchCost> = Vec::new();
    let mut edge_rows: Vec<i64> = Vec::new();
    let mut unsettled: u64 = 0;

    for snap in &snaps {
        let x = snap.x;
        let row = irow[x];
        let mut y = x + 1;
        while y < m && irow[y] == row {
            y += 1;
        }
        if want_pf_out && pf_item[x] != 0 && pre[x..y].iter().any(|&b| b) {
            let Some((d, _s, _ae)) = run_walk(x, y, snap, false) else {
                return PrefetchHandle::from_err(2);
            };
            if d < 0 {
                pf_out.push(KsPrefetchCost { row, val: -d });
            }
        }
        if blame_item[x] == 0 {
            continue;
        }
        let (free, mut at_end) = if shortcut { costs_nothing(x, y) } else { (false, false) };
        let mut d: i64 = 0;
        let mut stuck: u64 = 0;
        if !free {
            let Some((wd, ws, wae)) = run_walk(x, y, snap, true) else {
                return PrefetchHandle::from_err(2);
            };
            d = wd;
            stuck = ws;
            at_end = wae;
        }
        if at_end && edge_lim >= 0 && row < edge_lim {
            edge_rows.push(row);
        }
        unsettled += stuck;
        costs.push(KsPrefetchCost { row, val: d.max(0) });
    }

    let mut h = PrefetchHandle {
        _waits: waits,
        _costs: costs,
        _pf_out: pf_out,
        _edge: edge_rows,
        summary: KsPrefetchSummary {
            status: 0,
            t_end,
            unsettled,
            waits_ptr: core::ptr::null(),
            waits_len: 0,
            costs_ptr: core::ptr::null(),
            costs_len: 0,
            pf_out_ptr: core::ptr::null(),
            pf_out_len: 0,
            edge_ptr: core::ptr::null(),
            edge_len: 0,
        },
    };
    h.summary.waits_ptr = h._waits.as_ptr();
    h.summary.waits_len = h._waits.len();
    h.summary.costs_ptr = h._costs.as_ptr();
    h.summary.costs_len = h._costs.len();
    h.summary.pf_out_ptr = h._pf_out.as_ptr();
    h.summary.pf_out_len = h._pf_out.len();
    h.summary.edge_ptr = h._edge.as_ptr();
    h.summary.edge_len = h._edge.len();
    h
}

// ---- _walk_rows state machine --------------------------------------------------------------

pub const K_NONE: u8 = 0;
pub const K_MODEL: u8 = 1;
pub const K_OUTSIDE: u8 = 2;
pub const K_UNKNOWN: u8 = 3;

pub const R_PRED: u32 = 1;
pub const R_ESTIMATE: u32 = 2;

pub const F_FLAG: u32 = 1;
pub const F_HIT: u32 = 2;
pub const F_HALF: u32 = 4;
pub const F_WIDE_UNKNOWN: u32 = 8;
pub const F_EITHER: u32 = 16;
pub const F_READ_ANYWAY: u32 = 32;
pub const F_POSITIONAL: u32 = 64;
pub const F_LATE: u32 = 128;
pub const F_SECOND: u32 = 256;
pub const NO_PORT: i32 = -1;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsWalkPortIn {
    pub port: u32,
    pub reg: u32,
    pub half: u8,
    pub flagged: u8,
    pub mark: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsWalkRowIn {
    pub has_ic: u8,
    pub kind: u8, // K_NONE, K_MODEL, K_OUTSIDE, K_UNKNOWN
    pub stall: u32,
    pub yld: u32,
    pub nib: u32,
    pub pred: u8,
    pub split: u8,
    pub unmeasured: u8,
    pub either: u8,
    pub ports_off: u32,
    pub ports_len: u32,
    pub unported_off: u32, // pairs of (reg, count) in unported_regs/unported_cnts
    pub unported_len: u32,
    pub late_off: u32,
    pub late_len: u32,
    pub reads_off: u32,
    pub reads_len: u32,
    pub writes_off: u32,
    pub writes_len: u32,
    pub reset: u8,
    pub reason_id: i32, // -1 or index into reason_strs (pre-seeded by Python for row_facts reasons)
    pub form_id: i32,   // index into form_strs for refuse_unnamed_hit message
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsHazardOut {
    pub is_maybe: u8, // 0 = stale, 1 = maybe
    pub row: u32,
    pub reg: u32,
    pub port: u32,
    pub set_at: i32,
    pub written_at: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsWalkRefuseReason {
    pub row: u32,
    pub reg: u32,
    pub port: u32,
    pub bank: u32,
    pub form_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsWalkSummary {
    pub status: u32,
    pub n: usize,
    pub nb: usize,
    pub counts: [u64; 4], // [modelled, outside, unknown, none]
    pub n_items: usize,
    pub kind_ptr: *const u8,
    pub why_ptr: *const i32,
    pub flags_ptr: *const u32,
    pub unm_ptr: *const u8,
    pub reads_ptr: *const i64,
    pub at_ptr: *const u32,
    pub ops_ptr: *const i32, // [reg, port, flags] * n_ops
    pub ops_len: usize,
    pub hset_ptr: *const i32,
    pub q1_ptr: *const i64,
    pub q0_ptr: *const i64,
    pub x1_ptr: *const i64,
    pub x0_ptr: *const i64,
    pub gt_ptr: *const i64,
    pub region_break_ptr: *const u8,
    pub hazards_ptr: *const KsHazardOut,
    pub hazards_len: usize,
    pub refuse_reasons_ptr: *const KsWalkRefuseReason,
    pub refuse_reasons_len: usize,
    pub held_at_ptr: *const u32,
    pub held_ptr: *const u32,
    pub held_len: usize,
    pub entries_ptr: *const i32, // [port, reg, row, stale] * n_entries
    pub entries_len: usize,
    // prefetch items
    pub item_row_ptr: *const u32,
    pub item_r1_ptr: *const i64,
    pub item_r0_ptr: *const i64,
    pub item_e1_ptr: *const u8,
    pub item_e0_ptr: *const u8,
    pub item_l1_ptr: *const i64,
    pub item_l0_ptr: *const i64,
    pub item_gap_ptr: *const i64,
    pub item_positioned_ptr: *const u8,
    pub item_positioned0_ptr: *const u8,
    pub item_ops1_off_ptr: *const u32, // len = n_items + 1
    pub item_ops1_ptr: *const i32,     // [reg, port, read] * ...
    pub item_ops1_len: usize,
    pub item_ops0_off_ptr: *const u32,
    pub item_ops0_ptr: *const i32,
    pub item_ops0_len: usize,
    // end-of-walk live rows for head_cut
    pub live_rows_ptr: *const u32,
    pub live_rows_len: usize,
}

pub struct WalkHandle {
    _kind: Vec<u8>,
    _why: Vec<i32>,
    _flags: Vec<u32>,
    _unm: Vec<u8>,
    _reads: Vec<i64>,
    _at: Vec<u32>,
    _ops: Vec<i32>,
    _hset: Vec<i32>,
    _q1: Vec<i64>,
    _q0: Vec<i64>,
    _x1: Vec<i64>,
    _x0: Vec<i64>,
    _gt: Vec<i64>,
    _region_break: Vec<u8>,
    _hazards: Vec<KsHazardOut>,
    _refuse_reasons: Vec<KsWalkRefuseReason>,
    _held_at: Vec<u32>,
    _held: Vec<u32>,
    _entries: Vec<i32>,
    _item_row: Vec<u32>,
    _item_r1: Vec<i64>,
    _item_r0: Vec<i64>,
    _item_e1: Vec<u8>,
    _item_e0: Vec<u8>,
    _item_l1: Vec<i64>,
    _item_l0: Vec<i64>,
    _item_gap: Vec<i64>,
    _item_positioned: Vec<u8>,
    _item_positioned0: Vec<u8>,
    _item_ops1_off: Vec<u32>,
    _item_ops1: Vec<i32>,
    _item_ops0_off: Vec<u32>,
    _item_ops0: Vec<i32>,
    _live_rows: Vec<u32>,
    pub summary: KsWalkSummary,
}

impl WalkHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _kind: Vec::new(),
            _why: Vec::new(),
            _flags: Vec::new(),
            _unm: Vec::new(),
            _reads: Vec::new(),
            _at: Vec::new(),
            _ops: Vec::new(),
            _hset: Vec::new(),
            _q1: Vec::new(),
            _q0: Vec::new(),
            _x1: Vec::new(),
            _x0: Vec::new(),
            _gt: Vec::new(),
            _region_break: Vec::new(),
            _hazards: Vec::new(),
            _refuse_reasons: Vec::new(),
            _held_at: Vec::new(),
            _held: Vec::new(),
            _entries: Vec::new(),
            _item_row: Vec::new(),
            _item_r1: Vec::new(),
            _item_r0: Vec::new(),
            _item_e1: Vec::new(),
            _item_e0: Vec::new(),
            _item_l1: Vec::new(),
            _item_l0: Vec::new(),
            _item_gap: Vec::new(),
            _item_positioned: Vec::new(),
            _item_positioned0: Vec::new(),
            _item_ops1_off: Vec::new(),
            _item_ops1: Vec::new(),
            _item_ops0_off: Vec::new(),
            _item_ops0: Vec::new(),
            _live_rows: Vec::new(),
            summary: KsWalkSummary {
                status,
                n: 0,
                nb: 0,
                counts: [0; 4],
                n_items: 0,
                kind_ptr: core::ptr::null(),
                why_ptr: core::ptr::null(),
                flags_ptr: core::ptr::null(),
                unm_ptr: core::ptr::null(),
                reads_ptr: core::ptr::null(),
                at_ptr: core::ptr::null(),
                ops_ptr: core::ptr::null(),
                ops_len: 0,
                hset_ptr: core::ptr::null(),
                q1_ptr: core::ptr::null(),
                q0_ptr: core::ptr::null(),
                x1_ptr: core::ptr::null(),
                x0_ptr: core::ptr::null(),
                gt_ptr: core::ptr::null(),
                region_break_ptr: core::ptr::null(),
                hazards_ptr: core::ptr::null(),
                hazards_len: 0,
                refuse_reasons_ptr: core::ptr::null(),
                refuse_reasons_len: 0,
                held_at_ptr: core::ptr::null(),
                held_ptr: core::ptr::null(),
                held_len: 0,
                entries_ptr: core::ptr::null(),
                entries_len: 0,
                item_row_ptr: core::ptr::null(),
                item_r1_ptr: core::ptr::null(),
                item_r0_ptr: core::ptr::null(),
                item_e1_ptr: core::ptr::null(),
                item_e0_ptr: core::ptr::null(),
                item_l1_ptr: core::ptr::null(),
                item_l0_ptr: core::ptr::null(),
                item_gap_ptr: core::ptr::null(),
                item_positioned_ptr: core::ptr::null(),
                item_positioned0_ptr: core::ptr::null(),
                item_ops1_off_ptr: core::ptr::null(),
                item_ops1_ptr: core::ptr::null(),
                item_ops1_len: 0,
                item_ops0_off_ptr: core::ptr::null(),
                item_ops0_ptr: core::ptr::null(),
                item_ops0_len: 0,
                live_rows_ptr: core::ptr::null(),
                live_rows_len: 0,
            },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Entry {
    reg: u32,
    row: i32,
    stale: i32,
}

#[allow(clippy::too_many_arguments)]
pub fn walk_rows(
    rows: &[KsWalkRowIn],
    ports_in: &[KsWalkPortIn],
    unported_regs: &[u32],
    unported_cnts: &[u32],
    late_regs: &[u32],
    reads_regs: &[u32],
    writes_regs: &[u32],
    nb: usize,
    unit: i64,
    early: i64,
    floor0: i64,
    floor1: i64,
    yield_clears: bool,
    yield_hits_read: bool,
    wide_reuse_each_half: bool,
    _bc_either: bool,
    clear_unflagged: bool,
    write_invalidates: bool,
    merge3: bool,
    late3: bool,
    prefetch: bool,
    hit_rows: bool,
) -> WalkHandle {
    if nb == 0 {
        return WalkHandle::from_err(1);
    }
    let n = rows.len();
    let mut kind = vec![K_NONE; n];
    let mut why = vec![-1i32; n];
    let mut flags = vec![0u32; n];
    let mut unm = vec![0u8; n];
    let mut reads = vec![0i64; 2 * nb * n];
    let mut at = vec![0u32; n + 1];
    let mut ops: Vec<i32> = Vec::with_capacity(n * 9);
    let mut hset: Vec<i32> = if hit_rows { Vec::with_capacity(n * 3) } else { Vec::new() };
    let mut q1 = if prefetch { Vec::new() } else { vec![0i64; nb * n] };
    let mut q0 = if prefetch { Vec::new() } else { vec![0i64; nb * n] };
    let mut x1 = vec![0i64; n];
    let mut x0 = vec![0i64; n];
    let mut gt = vec![0i64; n];
    let mut region_break = vec![0u8; n];
    let mut counts = [0u64; 4]; // [modelled, outside, unknown, none]
    let mut hazards: Vec<KsHazardOut> = Vec::new();
    let mut refuse_reasons: Vec<KsWalkRefuseReason> = Vec::new();

    let mut held_at = if hit_rows { vec![0u32; n + 1] } else { Vec::new() };
    let mut held: Vec<u32> = Vec::new();
    let mut entries: Vec<i32> = Vec::new();
    let mut eid_map: HashMap<(u32, Entry), u32> = HashMap::new();

    // Prefetch items
    let mut item_row: Vec<u32> = Vec::new();
    let mut item_r1: Vec<i64> = Vec::new();
    let mut item_r0: Vec<i64> = Vec::new();
    let mut item_e1: Vec<u8> = Vec::new();
    let mut item_e0: Vec<u8> = Vec::new();
    let mut item_l1: Vec<i64> = Vec::new();
    let mut item_l0: Vec<i64> = Vec::new();
    let mut item_gap: Vec<i64> = Vec::new();
    let mut item_positioned: Vec<u8> = Vec::new();
    let mut item_positioned0: Vec<u8> = Vec::new();
    let mut item_ops1_off: Vec<u32> = if prefetch { vec![0] } else { Vec::new() };
    let mut item_ops1: Vec<i32> = Vec::new();
    let mut item_ops0_off: Vec<u32> = if prefetch { vec![0] } else { Vec::new() };
    let mut item_ops0: Vec<i32> = Vec::new();

    // Reuse state: indexed by [port * nb + bank] for port in 0..4
    let mut must: Vec<Option<Entry>> = vec![None; 4 * nb];
    let mut may: Vec<BTreeMap<u32, Entry>> = vec![BTreeMap::new(); 4 * nb];

    let mut yield_row: Option<i32> = None;

    // Reusable per-row scratch
    let mut sorted_ports: Vec<KsWalkPortIn> = Vec::with_capacity(8);
    let mut s1: BTreeMap<u32, i64> = BTreeMap::new();
    let mut s0: BTreeMap<u32, i64> = BTreeMap::new();
    let mut addend1: Vec<u32> = Vec::with_capacity(4);
    let mut addend0: Vec<u32> = Vec::with_capacity(4);
    let mut hb: Vec<bool> = vec![false; nb];
    let mut unp_pairs: Vec<(u32, u32)> = Vec::with_capacity(4);
    let mut lts_sorted: Vec<u32> = Vec::with_capacity(4);

    let add_may_fn = |may: &mut [BTreeMap<u32, Entry>], idx: usize, e: Entry, keep: bool| {
        if !keep {
            may[idx].clear();
        }
        may[idx].insert(e.reg, e);
    };

    let cached_fn = |must: &[Option<Entry>], may: &[BTreeMap<u32, Entry>], key: usize, other: Option<usize>, reg: u32, i: i32| -> (Entry, Entry) {
        let stale = match must[key] {
            Some(old) if old.reg == reg => old.stale,
            _ => -1,
        };
        let m = Entry { reg, row: i, stale };
        if stale < 0 {
            for k_opt in [Some(key), other] {
                if let Some(kk) = k_opt {
                    if let Some(e) = may[kk].get(&reg) {
                        if e.stale >= 0 {
                            return (m, Entry { reg, row: i, stale: e.stale });
                        }
                    }
                }
            }
        }
        (m, m)
    };

    let bank_reads_fn = |slots: &BTreeMap<u32, i64>, nb: usize, merge3: bool, late3: bool, rd: &mut [i64], rep: &mut [bool], late: &mut [i64]| {
        rd.fill(0);
        rep.fill(false);
        late.fill(0);
        for (&reg, &k) in slots.iter() {
            let b = (reg as usize) % nb;
            if k > 1 {
                rep[b] = true;
            }
            if late3 && k >= 3 {
                late[b] += 1;
            } else {
                rd[b] += if merge3 && k >= 3 { 2 } else { 1 };
            }
        }
    };

    let mut r1_buf = vec![0i64; nb];
    let mut r0_buf = vec![0i64; nb];
    let mut rep1_buf = vec![false; nb];
    let mut rep0_buf = vec![false; nb];
    let mut l1_buf = vec![0i64; nb];
    let mut l0_buf = vec![0i64; nb];
    let mut lt_buf = vec![0i64; nb];
    let mut lt1_buf = vec![0i64; nb];
    let mut lt0_buf = vec![0i64; nb];
    let mut q1_row = vec![0i64; nb];
    let mut q0_row = vec![0i64; nb];
    let mut r21_buf = vec![0i64; nb];
    let mut e1_buf = vec![0u8; nb];
    let mut e0_buf = vec![0u8; nb];
    let mut zero_i64 = vec![0i64; nb];
    let mut zero_u8 = vec![0u8; nb];
    let _ = &mut zero_i64;
    let _ = &mut zero_u8;

    for i in 0..n {
        let r_in = &rows[i];
        at[i] = (ops.len() / 3) as u32;
        if let Some(yr) = yield_row {
            must.fill(None);
            if yr != -2 {
                for m in may.iter_mut() {
                    m.clear();
                }
            }
            yield_row = None;
        }
        if r_in.reset != 0 {
            must.fill(None);
            for m in may.iter_mut() {
                m.clear();
            }
            region_break[i] = 1;
        }
        if hit_rows {
            held_at[i] = held.len() as u32;
            // sorted by (port, bank) -> natural order p in 0..4, b in 0..nb!
            for p in 0..4u32 {
                for b in 0..nb {
                    if let Some(e) = must[(p as usize) * nb + b] {
                        let kid = *eid_map.entry((p, e)).or_insert_with(|| {
                            let id = (entries.len() / 4) as u32;
                            entries.extend_from_slice(&[p as i32, e.reg as i32, e.row, e.stale]);
                            id
                        });
                        held.push(kid);
                    }
                }
            }
        }
        if yield_clears && (r_in.has_ic == 0 || r_in.yld == 1) {
            yield_row = Some(if r_in.has_ic != 0 { i as i32 } else { -2 });
        }

        let mut row_kind = r_in.kind;
        let row_reason_id = r_in.reason_id;
        let mut row_refuse_idx: Option<i32> = None;

        unp_pairs.clear();
        if r_in.unported_len > 0 {
            let us = r_in.unported_off as usize;
            let ue = us + r_in.unported_len as usize;
            for k in us..ue {
                unp_pairs.push((unported_regs[k], unported_cnts[k]));
            }
            unp_pairs.sort_unstable();
        }

        if row_kind == K_MODEL && !unp_pairs.is_empty() {
            // refuse_unnamed_hit: iterate sorted unported regs
            'refuse: for &(reg, _cnt) in &unp_pairs {
                let b = (reg as usize) % nb;
                for q in 0..4usize {
                    let idx = q * nb + b;
                    let hit_must = matches!(must[idx], Some(e) if e.reg == reg);
                    let hit_may = may[idx].contains_key(&reg);
                    if hit_must || hit_may {
                        row_kind = K_UNKNOWN;
                        let tag_id = -(refuse_reasons.len() as i32) - 2;
                        refuse_reasons.push(KsWalkRefuseReason {
                            row: i as u32,
                            reg,
                            port: q as u32,
                            bank: b as u32,
                            form_id: r_in.form_id,
                        });
                        row_refuse_idx = Some(tag_id);
                        break 'refuse;
                    }
                }
            }
        }

        let r_reads = &reads_regs[r_in.reads_off as usize..(r_in.reads_off + r_in.reads_len) as usize];
        let r_writes = &writes_regs[r_in.writes_off as usize..(r_in.writes_off + r_in.writes_len) as usize];
        let r_ports = &ports_in[r_in.ports_off as usize..(r_in.ports_off + r_in.ports_len) as usize];

        let cnt_idx = match row_kind {
            K_MODEL => 0,
            K_OUTSIDE => 1,
            K_UNKNOWN => 2,
            _ => 3,
        };
        counts[cnt_idx] += 1;

        let apply_writes = |must: &mut [Option<Entry>], may: &mut [BTreeMap<u32, Entry>]| {
            if r_writes.is_empty() {
                return;
            }
            for slot in must.iter_mut() {
                if let Some(e) = *slot {
                    if r_in.pred == 0 && r_writes.contains(&e.reg) {
                        if write_invalidates {
                            *slot = None;
                        } else if e.stale < 0 {
                            *slot = Some(Entry { reg: e.reg, row: e.row, stale: i as i32 });
                        }
                    }
                }
            }
            for d in may.iter_mut() {
                if d.is_empty() {
                    continue;
                }
                for &wreg in r_writes {
                    if let Some(e) = d.get(&wreg).copied() {
                        if write_invalidates && r_in.pred == 0 {
                            d.remove(&wreg);
                        } else if !write_invalidates && e.stale < 0 {
                            d.insert(wreg, Entry { reg: e.reg, row: e.row, stale: i as i32 });
                        }
                    }
                }
            }
        };

        if row_kind == K_UNKNOWN {
            // apply_unknown
            for &reg in r_reads {
                let b = (reg as usize) % nb;
                for q in 0..4usize {
                    must[q * nb + b] = None;
                }
                if r_in.nib != 0 {
                    for q in 0..4usize {
                        let idx = q * nb + b;
                        let stale = may[idx].get(&reg).map(|e| e.stale).unwrap_or(-1);
                        add_may_fn(&mut may, idx, Entry { reg, row: i as i32, stale }, true);
                    }
                }
            }
            for q in 0..4usize {
                if ((r_in.nib >> q) & 1) != 0 {
                    for b in 0..nb {
                        must[q * nb + b] = None;
                    }
                }
            }
            apply_writes(&mut must, &mut may);
            kind[i] = K_UNKNOWN;
            why[i] = if let Some(tid) = row_refuse_idx {
                tid
            } else {
                row_reason_id
            };
            region_break[i] = 1;
            if i + 1 < n {
                region_break[i + 1] = 1;
            }
            continue;
        }

        let g = if r_in.stall >= 2 {
            (r_in.stall as i64) * unit
        } else if r_in.yld == 0 {
            floor1
        } else {
            floor0
        };
        gt[i] = g;
        if r_in.pred != 0 {
            flags[i] = R_PRED;
        }

        if row_kind != K_MODEL {
            if row_kind == K_OUTSIDE {
                kind[i] = K_OUTSIDE;
                why[i] = row_reason_id;
            }
            let o = 2 * nb * i;
            for &reg in r_reads {
                let b = (reg as usize) % nb;
                for q in 0..4usize {
                    must[q * nb + b] = None;
                }
                reads[o + b] += 1;
                reads[o + nb + b] += 1;
            }
            apply_writes(&mut must, &mut may);
            if prefetch {
                let pos_flag = if r_reads.is_empty() { 1 } else { 0 };
                item_row.push(i as u32);
                item_r1.extend_from_slice(&zero_i64);
                item_r0.extend_from_slice(&zero_i64);
                item_e1.extend_from_slice(&zero_u8);
                item_e0.extend_from_slice(&zero_u8);
                item_l1.extend_from_slice(&zero_i64);
                item_l0.extend_from_slice(&zero_i64);
                item_gap.push(g);
                item_positioned.push(pos_flag);
                item_positioned0.push(pos_flag);
                item_ops1_off.push(item_ops1.len() as u32);
                item_ops0_off.push(item_ops0.len() as u32);
            }
            continue;
        }

        // row_kind == K_MODEL
        let row_either = r_in.either != 0;
        let has_model_work = !r_reads.is_empty() || !r_ports.is_empty() || r_in.late_len > 0;
        if has_model_work {
            s1.clear();
            s0.clear();
            addend1.clear();
            addend0.clear();
            hb.fill(false);

            let hz_start = hazards.len();
            let yv = yield_hits_read && r_in.yld == 1;

            for pr in r_ports {
                let p = pr.port;
                let reg = pr.reg;
                let half = pr.half != 0;
                let mut fl = pr.mark
                    | (if pr.flagged != 0 { F_FLAG } else { 0 })
                    | (if half { F_HALF } else { 0 });
                let b = (reg as usize) % nb;
                let ports_pair: [u32; 2] = if row_either && (p == 1 || p == 2) { [p, 3 - p] } else { [p, p] };
                let n_p = if row_either && (p == 1 || p == 2) { 2 } else { 1 };

                let mut hit: Option<Entry> = None;
                let mut via = false;
                for &q in &ports_pair[..n_p] {
                    if let Some(e) = must[(q as usize) * nb + b] {
                        if e.reg == reg {
                            hit = Some(e);
                            via = q != p;
                            break;
                        }
                    }
                }
                if half && !wide_reuse_each_half {
                    fl |= F_WIDE_UNKNOWN;
                    hit = None;
                }
                let yr = if (pr.mark & F_SECOND) != 0 {
                    yv
                } else {
                    yv && r_in.split == 0
                };
                if hit.is_some() {
                    fl |= F_HIT
                        | (if via { F_EITHER } else { 0 })
                        | (if yr { F_READ_ANYWAY } else { 0 });
                }

                let mut hz_opt: Option<(u8, Entry)> = None;
                if let Some(he) = hit {
                    if he.stale >= 0 {
                        hz_opt = Some((0, he));
                    }
                }
                if hz_opt.is_none()
                    && !hazards[hz_start..].iter().any(|h| h.reg == reg && h.port == p)
                {
                    for &q in &ports_pair[..n_p] {
                        if let Some(e) = may[(q as usize) * nb + b].get(&reg) {
                            if e.stale >= 0 {
                                hz_opt = Some((1, *e));
                                break;
                            }
                        }
                    }
                }
                if let Some((is_maybe, he)) = hz_opt {
                    hazards.push(KsHazardOut {
                        is_maybe,
                        row: i as u32,
                        reg,
                        port: p,
                        set_at: he.row,
                        written_at: he.stale,
                    });
                }

                let served = hit.is_some() && !yr;
                if r_in.split != 0 && half {
                    addend0.push(reg);
                    if served {
                        hb[b] = true;
                    } else {
                        addend1.push(reg);
                    }
                } else if r_reads.contains(&reg) {
                    *s0.entry(reg).or_insert(0) += 1;
                    if served {
                        hb[b] = true;
                    } else {
                        *s1.entry(reg).or_insert(0) += 1;
                    }
                }
                ops.extend_from_slice(&[reg as i32, p as i32, fl as i32]);
                if hit_rows {
                    hset.push(hit.map(|e| e.row).unwrap_or(-1));
                }
            }

            if r_in.split != 0 {
                for pr in r_ports {
                    if (pr.port == 0 || pr.port == 1) && pr.half == 0 && r_reads.contains(&pr.reg) {
                        ops.extend_from_slice(&[pr.reg as i32, pr.port as i32, F_SECOND as i32]);
                        if hit_rows {
                            hset.push(-1);
                        }
                    }
                }
            }

            for &(reg, k) in &unp_pairs {
                *s0.entry(reg).or_insert(0) += k as i64;
                *s1.entry(reg).or_insert(0) += k as i64;
                for _ in 0..k {
                    ops.extend_from_slice(&[reg as i32, NO_PORT, 0]);
                    if hit_rows {
                        hset.push(-1);
                    }
                }
            }

            lt_buf.fill(0);
            lts_sorted.clear();
            if r_in.late_len > 0 {
                let ls = r_in.late_off as usize;
                let le = ls + r_in.late_len as usize;
                lts_sorted.extend_from_slice(&late_regs[ls..le]);
                lts_sorted.sort_unstable();
                for &reg in &lts_sorted {
                    lt_buf[(reg as usize) % nb] += 1;
                    ops.extend_from_slice(&[reg as i32, NO_PORT, F_LATE as i32]);
                    if hit_rows {
                        hset.push(-1);
                    }
                }
            }

            // _bank_load
            bank_reads_fn(&s1, nb, merge3, late3, &mut r1_buf, &mut rep1_buf, &mut l1_buf);
            bank_reads_fn(&s0, nb, merge3, late3, &mut r0_buf, &mut rep0_buf, &mut l0_buf);
            for &reg in &addend1 {
                r1_buf[(reg as usize) % nb] += 1;
            }
            for &reg in &addend0 {
                r0_buf[(reg as usize) % nb] += 1;
            }
            for b in 0..nb {
                lt1_buf[b] = lt_buf[b] + l1_buf[b];
                lt0_buf[b] = lt_buf[b] + l0_buf[b];
                if lt1_buf[b] > 1 {
                    r1_buf[b] += lt1_buf[b] - 1;
                    lt1_buf[b] = 1;
                }
                if lt0_buf[b] > 1 {
                    r0_buf[b] += lt0_buf[b] - 1;
                    lt0_buf[b] = 1;
                }
                q1_row[b] = r1_buf[b] + lt1_buf[b];
                q0_row[b] = r0_buf[b] + lt0_buf[b];
            }
            let o = 2 * nb * i;
            reads[o..o + nb].copy_from_slice(&q1_row);
            reads[o + nb..o + 2 * nb].copy_from_slice(&q0_row);
            let window = if r_in.split != 0 { 2 } else { 1 };
            x1[i] = (q1_row.iter().copied().max().unwrap_or(0) - window).max(0);
            x0[i] = (q0_row.iter().copied().max().unwrap_or(0) - window).max(0);

            if r_in.split != 0 {
                r21_buf.fill(0);
                for pr in r_ports {
                    if (pr.port == 0 || pr.port == 1) && pr.half == 0 && r_reads.contains(&pr.reg) {
                        r21_buf[(pr.reg as usize) % nb] += 1;
                    }
                }
                for b in 0..nb {
                    reads[o + b] = q1_row[b] + r21_buf[b];
                    reads[o + nb + b] = q0_row[b] + r21_buf[b];
                }
            }

            if !prefetch {
                q1[nb * i..nb * (i + 1)].copy_from_slice(&q1_row);
                q0[nb * i..nb * (i + 1)].copy_from_slice(&q0_row);
            } else {
                for b in 0..nb {
                    e1_buf[b] = if hb[b] || rep1_buf[b] { 0 } else { 1 };
                    e0_buf[b] = if rep0_buf[b] { 0 } else { 1 };
                }
                let g_item = if r_in.split != 0 { 2 * unit } else { g };
                item_row.push(i as u32);
                item_r1.extend_from_slice(&r1_buf);
                item_r0.extend_from_slice(&r0_buf);
                item_e1.extend_from_slice(&e1_buf);
                item_e0.extend_from_slice(&e0_buf);
                item_l1.extend_from_slice(&lt1_buf);
                item_l0.extend_from_slice(&lt0_buf);
                item_gap.push(g_item);

                let op_start = at[i] as usize;
                let op_end = ops.len() / 3;
                let mut first_ops_cnt = 0usize;
                let mut first_ops_ok = true;
                let mut f_regs = [0i32; 3];
                let ops1_start = item_ops1.len();
                for k in op_start..op_end {
                    let reg = ops[k * 3];
                    let port = ops[k * 3 + 1];
                    let fl = ops[k * 3 + 2] as u32;
                    if port == NO_PORT || (fl & F_SECOND) != 0 {
                        continue;
                    }
                    let rd_flag = if (fl & F_HIT) == 0 || (fl & F_READ_ANYWAY) != 0 { 1 } else { 0 };
                    item_ops1.extend_from_slice(&[reg, port, rd_flag]);
                    item_ops0.extend_from_slice(&[reg, port, 1]);
                    if port < 0 || port > 2 || first_ops_cnt >= 3 {
                        first_ops_ok = false;
                    } else {
                        f_regs[first_ops_cnt] = reg;
                    }
                    first_ops_cnt += 1;
                }
                item_ops1_off.push(item_ops1.len() as u32);
                item_ops0_off.push(item_ops0.len() as u32);
                let distinct_regs = match first_ops_cnt {
                    0 | 1 => true,
                    2 => f_regs[0] != f_regs[1],
                    3 => f_regs[0] != f_regs[1] && f_regs[0] != f_regs[2] && f_regs[1] != f_regs[2],
                    _ => false,
                };
                let _ = ops1_start;
                let clean = r_in.split == 0
                    && r_in.nib == 0
                    && unp_pairs.is_empty()
                    && r_in.late_len == 0
                    && r_in.yld == 0
                    && r_in.pred == 0
                    && first_ops_ok
                    && distinct_regs
                    && !r_ports.iter().any(|pr| pr.half != 0)
                    && !hb.iter().any(|&v| v)
                    && !rep1_buf.iter().any(|&v| v)
                    && !rep0_buf.iter().any(|&v| v)
                    && !lt1_buf.iter().any(|&v| v != 0)
                    && !lt0_buf.iter().any(|&v| v != 0);

                let n_items_now = item_row.len();
                let check_after_split = |reads_arr: &[i64], late_arr: &[i64], cur_q: &[i64]| -> bool {
                    let mut prev_isize = (n_items_now as isize) - 2;
                    let mut elapsed: i64 = 0;
                    while prev_isize >= 0 {
                        let prev = prev_isize as usize;
                        elapsed += item_gap[prev].min(unit);
                        let high = &reads_arr[nb * prev..nb * (prev + 1)];
                        let extra = &late_arr[nb * prev..nb * (prev + 1)];
                        if high.iter().any(|&v| v != 0) || extra.iter().any(|&v| v != 0) {
                            if prev > 0 && item_row[prev] == item_row[prev - 1] {
                                let rb_lo = (item_row[prev] as usize) + 1;
                                let rb_hi = i + 1;
                                let no_break = !region_break[rb_lo..rb_hi].iter().any(|&v| v != 0);
                                if no_break {
                                    for b in 0..nb {
                                        if cur_q[b] != 0
                                            && high[b] != 0
                                            && elapsed <= (early + high[b] - 1) * unit
                                        {
                                            return true;
                                        }
                                    }
                                }
                            }
                            return false;
                        }
                        if elapsed > (early + 1) * unit {
                            return false;
                        }
                        prev_isize -= 1;
                    }
                    false
                };

                let as1 = if clean { check_after_split(&item_r1, &item_l1, &q1_row) } else { false };
                let as0 = if clean { check_after_split(&item_r0, &item_l0, &q0_row) } else { false };
                item_positioned.push(if clean && !as1 { 1 } else { 0 });
                item_positioned0.push(if clean && !as0 { 1 } else { 0 });

                if r_in.split != 0 {
                    let g2 = if r_in.stall >= 1 {
                        ((r_in.stall as i64) * unit).max(g - 2 * unit)
                    } else {
                        g
                    };
                    item_row.push(i as u32);
                    item_r1.extend_from_slice(&r21_buf);
                    item_r0.extend_from_slice(&r21_buf);
                    item_e1.extend_from_slice(&zero_u8);
                    item_e0.extend_from_slice(&zero_u8);
                    item_l1.extend_from_slice(&zero_i64);
                    item_l0.extend_from_slice(&zero_i64);
                    item_gap.push(g2);
                    item_positioned.push(0);
                    item_positioned0.push(0);
                    for pr in r_ports {
                        if (pr.port == 0 || pr.port == 1) && pr.half == 0 && r_reads.contains(&pr.reg) {
                            let tri = [pr.reg as i32, pr.port as i32, 1];
                            item_ops1.extend_from_slice(&tri);
                            item_ops0.extend_from_slice(&tri);
                        }
                    }
                    item_ops1_off.push(item_ops1.len() as u32);
                    item_ops0_off.push(item_ops0.len() as u32);
                }
            }

            if r_in.split != 0 && r_in.nib != 0 {
                flags[i] |= R_ESTIMATE;
            }
            kind[i] = K_MODEL;
            unm[i] = r_in.unmeasured;
        } else if prefetch {
            item_row.push(i as u32);
            item_r1.extend_from_slice(&zero_i64);
            item_r0.extend_from_slice(&zero_i64);
            item_e1.extend_from_slice(&zero_u8);
            item_e0.extend_from_slice(&zero_u8);
            item_l1.extend_from_slice(&zero_i64);
            item_l0.extend_from_slice(&zero_i64);
            item_gap.push(g);
            item_positioned.push(1);
            item_positioned0.push(1);
            item_ops1_off.push(item_ops1.len() as u32);
            item_ops0_off.push(item_ops0.len() as u32);
        }

        // reuse.apply_reads
        sorted_ports.clear();
        sorted_ports.extend_from_slice(r_ports);
        sorted_ports.sort_unstable_by(|a, b| {
            (a.port, a.reg, a.half, a.flagged, a.mark).cmp(&(b.port, b.reg, b.half, b.flagged, b.mark))
        });
        for pr in &sorted_ports {
            let p = pr.port;
            let reg = pr.reg;
            let half = pr.half != 0;
            let flagged = pr.flagged != 0;
            let b = (reg as usize) % nb;
            let key = (p as usize) * nb + b;
            let other = if row_either && (p == 1 || p == 2) {
                Some(((3 - p) as usize) * nb + b)
            } else {
                None
            };
            if ((pr.mark & F_POSITIONAL) != 0 && flagged) || (half && !wide_reuse_each_half) {
                if flagged {
                    let (_, y_entry) = cached_fn(&must, &may, key, None, reg, i as i32);
                    add_may_fn(&mut may, key, y_entry, true);
                }
                must[key] = None;
                continue;
            }
            if let Some(ok) = other {
                must[ok] = None;
            }
            if flagged {
                let (m_entry, y_entry) = cached_fn(&must, &may, key, other, reg, i as i32);
                let keep_must = match must[key] {
                    Some(old) if old.reg == reg => true,
                    _ => r_in.pred == 0,
                };
                if keep_must {
                    must[key] = Some(m_entry);
                } else {
                    must[key] = None;
                }
                add_may_fn(&mut may, key, y_entry, r_in.pred != 0);
            } else if clear_unflagged {
                must[key] = None;
                if r_in.pred == 0 {
                    may[key].clear();
                }
            }
        }
        for &(reg, _k) in &unp_pairs {
            let b = (reg as usize) % nb;
            for q in 0..4usize {
                must[q * nb + b] = None;
            }
        }
        apply_writes(&mut must, &mut may);
    }

    at[n] = (ops.len() / 3) as u32;
    if hit_rows {
        held_at[n] = held.len() as u32;
    }

    let mut live_rows: Vec<u32> = Vec::new();
    for slot in &must {
        if let Some(e) = slot {
            live_rows.push(e.row as u32);
        }
    }
    for d in &may {
        for e in d.values() {
            live_rows.push(e.row as u32);
        }
    }

    let mut h = WalkHandle {
        _kind: kind,
        _why: why,
        _flags: flags,
        _unm: unm,
        _reads: reads,
        _at: at,
        _ops: ops,
        _hset: hset,
        _q1: q1,
        _q0: q0,
        _x1: x1,
        _x0: x0,
        _gt: gt,
        _region_break: region_break,
        _hazards: hazards,
        _refuse_reasons: refuse_reasons,
        _held_at: held_at,
        _held: held,
        _entries: entries,
        _item_row: item_row,
        _item_r1: item_r1,
        _item_r0: item_r0,
        _item_e1: item_e1,
        _item_e0: item_e0,
        _item_l1: item_l1,
        _item_l0: item_l0,
        _item_gap: item_gap,
        _item_positioned: item_positioned,
        _item_positioned0: item_positioned0,
        _item_ops1_off: item_ops1_off,
        _item_ops1: item_ops1,
        _item_ops0_off: item_ops0_off,
        _item_ops0: item_ops0,
        _live_rows: live_rows,
        summary: KsWalkSummary {
            status: 0,
            n,
            nb,
            counts,
            n_items: 0,
            kind_ptr: core::ptr::null(),
            why_ptr: core::ptr::null(),
            flags_ptr: core::ptr::null(),
            unm_ptr: core::ptr::null(),
            reads_ptr: core::ptr::null(),
            at_ptr: core::ptr::null(),
            ops_ptr: core::ptr::null(),
            ops_len: 0,
            hset_ptr: core::ptr::null(),
            q1_ptr: core::ptr::null(),
            q0_ptr: core::ptr::null(),
            x1_ptr: core::ptr::null(),
            x0_ptr: core::ptr::null(),
            gt_ptr: core::ptr::null(),
            region_break_ptr: core::ptr::null(),
            hazards_ptr: core::ptr::null(),
            hazards_len: 0,
            refuse_reasons_ptr: core::ptr::null(),
            refuse_reasons_len: 0,
            held_at_ptr: core::ptr::null(),
            held_ptr: core::ptr::null(),
            held_len: 0,
            entries_ptr: core::ptr::null(),
            entries_len: 0,
            item_row_ptr: core::ptr::null(),
            item_r1_ptr: core::ptr::null(),
            item_r0_ptr: core::ptr::null(),
            item_e1_ptr: core::ptr::null(),
            item_e0_ptr: core::ptr::null(),
            item_l1_ptr: core::ptr::null(),
            item_l0_ptr: core::ptr::null(),
            item_gap_ptr: core::ptr::null(),
            item_positioned_ptr: core::ptr::null(),
            item_positioned0_ptr: core::ptr::null(),
            item_ops1_off_ptr: core::ptr::null(),
            item_ops1_ptr: core::ptr::null(),
            item_ops1_len: 0,
            item_ops0_off_ptr: core::ptr::null(),
            item_ops0_ptr: core::ptr::null(),
            item_ops0_len: 0,
            live_rows_ptr: core::ptr::null(),
            live_rows_len: 0,
        },
    };
    h.summary.n_items = h._item_row.len();
    h.summary.kind_ptr = h._kind.as_ptr();
    h.summary.why_ptr = h._why.as_ptr();
    h.summary.flags_ptr = h._flags.as_ptr();
    h.summary.unm_ptr = h._unm.as_ptr();
    h.summary.reads_ptr = h._reads.as_ptr();
    h.summary.at_ptr = h._at.as_ptr();
    h.summary.ops_ptr = h._ops.as_ptr();
    h.summary.ops_len = h._ops.len();
    h.summary.hset_ptr = h._hset.as_ptr();
    h.summary.q1_ptr = h._q1.as_ptr();
    h.summary.q0_ptr = h._q0.as_ptr();
    h.summary.x1_ptr = h._x1.as_ptr();
    h.summary.x0_ptr = h._x0.as_ptr();
    h.summary.gt_ptr = h._gt.as_ptr();
    h.summary.region_break_ptr = h._region_break.as_ptr();
    h.summary.hazards_ptr = h._hazards.as_ptr();
    h.summary.hazards_len = h._hazards.len();
    h.summary.refuse_reasons_ptr = h._refuse_reasons.as_ptr();
    h.summary.refuse_reasons_len = h._refuse_reasons.len();
    h.summary.held_at_ptr = h._held_at.as_ptr();
    h.summary.held_ptr = h._held.as_ptr();
    h.summary.held_len = h._held.len();
    h.summary.entries_ptr = h._entries.as_ptr();
    h.summary.entries_len = h._entries.len();
    h.summary.item_row_ptr = h._item_row.as_ptr();
    h.summary.item_r1_ptr = h._item_r1.as_ptr();
    h.summary.item_r0_ptr = h._item_r0.as_ptr();
    h.summary.item_e1_ptr = h._item_e1.as_ptr();
    h.summary.item_e0_ptr = h._item_e0.as_ptr();
    h.summary.item_l1_ptr = h._item_l1.as_ptr();
    h.summary.item_l0_ptr = h._item_l0.as_ptr();
    h.summary.item_gap_ptr = h._item_gap.as_ptr();
    h.summary.item_positioned_ptr = h._item_positioned.as_ptr();
    h.summary.item_positioned0_ptr = h._item_positioned0.as_ptr();
    h.summary.item_ops1_off_ptr = h._item_ops1_off.as_ptr();
    h.summary.item_ops1_ptr = h._item_ops1.as_ptr();
    h.summary.item_ops1_len = h._item_ops1.len();
    h.summary.item_ops0_off_ptr = h._item_ops0_off.as_ptr();
    h.summary.item_ops0_ptr = h._item_ops0.as_ptr();
    h.summary.item_ops0_len = h._item_ops0.len();
    h.summary.live_rows_ptr = h._live_rows.as_ptr();
    h.summary.live_rows_len = h._live_rows.len();
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_region_basic() {
        let q = [2i64, 0, 1, 0];
        let gaps = [100i64, 100];
        let blame = [1u8, 0];
        let h = queue_region(&q, &gaps, 2, 2, &blame, 100, 256, -1);
        assert_eq!(h.summary.status, 0);
        assert_eq!(h._waits, vec![0, 0]);
        assert_eq!(h._costs, vec![0, 0]);
    }

    #[test]
    fn prefetch_region_basic() {
        let r = [2i64, 0, 1, 0];
        let e = [1u8, 1, 1, 1];
        let lt = [0i64; 4];
        let g = [100i64, 100];
        let irow = [0i64, 1];
        let blame = [1u8, 0];
        let pf = [0u8, 0];
        let h = prefetch_region(&r, &e, &lt, &g, &irow, &blame, &pf, 2, 1, 0, 100, 256, false, true, false, -1);
        assert_eq!(h.summary.status, 0);
        assert_eq!(h._waits, vec![0, 0]);
    }
}
