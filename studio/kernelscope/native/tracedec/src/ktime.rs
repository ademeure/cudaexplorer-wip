// Copyright (c) 2026 Aroun Demeure
//! Native sweep-line step curves, interval unions, O(N) medians, and warp selection
//! for KernelScope `ktime_activity.py` and `ktime_warps.py`.

use std::cmp::Ordering;
use std::collections::HashMap;

#[inline]
fn cmp_f64(a: f64, b: f64) -> Ordering {
    a.total_cmp(&b)
}

// ---- Step curve (population_curve / _step_curve) -------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsCurveSummary {
    pub status: u32,
    pub len: usize,
    pub peak: i64,
    pub end: f64,
    pub ts_ptr: *const f64,
    pub act_ptr: *const i64,
}

pub struct CurveHandle {
    _ts: Vec<f64>,
    _act: Vec<i64>,
    pub summary: KsCurveSummary,
}

impl CurveHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _ts: Vec::new(),
            _act: Vec::new(),
            summary: KsCurveSummary {
                status,
                len: 0,
                peak: 0,
                end: 0.0,
                ts_ptr: core::ptr::null(),
                act_ptr: core::ptr::null(),
            },
        }
    }
}

pub fn build_step_curve(t: &[f64], d: &[i8]) -> (Vec<f64>, Vec<i64>, i64, f64) {
    let n = t.len();
    if n == 0 {
        return (Vec::new(), Vec::new(), 0, 0.0);
    }
    let mut pairs: Vec<(f64, i8)> = t.iter().copied().zip(d.iter().copied()).collect();
    // sort_by is merge-sort (stable), preserving relative order on equal keys
    pairs.sort_by(|a, b| cmp_f64(a.0, b.0));

    let mut ts = Vec::with_capacity(n);
    let mut act = Vec::with_capacity(n);
    let mut cum: i64 = 0;
    let mut peak: i64 = 0;
    let mut i = 0;
    while i < n {
        let cur_t = pairs[i].0;
        cum += pairs[i].1 as i64;
        i += 1;
        while i < n && pairs[i].0 == cur_t {
            cum += pairs[i].1 as i64;
            i += 1;
        }
        ts.push(cur_t);
        act.push(cum);
        if cum > peak {
            peak = cum;
        }
    }
    let end = *ts.last().unwrap_or(&0.0);
    (ts, act, peak, end)
}

pub fn step_curve_handle(t: &[f64], d: &[i8]) -> CurveHandle {
    if t.len() != d.len() {
        return CurveHandle::from_err(1);
    }
    let (ts, act, peak, end) = build_step_curve(t, d);
    let len = ts.len();
    let mut h = CurveHandle {
        _ts: ts,
        _act: act,
        summary: KsCurveSummary {
            status: 0,
            len,
            peak,
            end,
            ts_ptr: core::ptr::null(),
            act_ptr: core::ptr::null(),
        },
    };
    h.summary.ts_ptr = h._ts.as_ptr();
    h.summary.act_ptr = h._act.as_ptr();
    h
}

// ---- Full sweep-line scan (_scope / activity_profile / stalls) -----------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsScanScopeMeta {
    pub scope_id: i64, // -1 = global, >= 0 = sm_idx
    pub warp_off: u32,
    pub warp_len: u32,
    pub warp_peak: i64,
    pub warp_end: f64,
    pub cta_off: u32,
    pub cta_len: u32,
    pub cta_peak: i64,
    pub cta_end: f64,
    pub start: f64,
    pub end: f64,
    pub n_warps: u64,
    pub n_ctas: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsScanStallMeta {
    pub scope_id: i64, // -1 = global, >= 0 = sm_idx
    pub typ_id: u32,
    pub off: u32,
    pub len: u32,
    pub peak: i64,
    pub end: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsScanSummary {
    pub status: u32,
    pub scopes_ptr: *const KsScanScopeMeta,
    pub scopes_len: usize,
    pub stalls_ptr: *const KsScanStallMeta,
    pub stalls_len: usize,
    pub ts_ptr: *const f64,
    pub ts_len: usize,
    pub act_ptr: *const i64,
    pub act_len: usize,
}

pub struct KtimeScanHandle {
    _scopes: Vec<KsScanScopeMeta>,
    _stalls: Vec<KsScanStallMeta>,
    _ts: Vec<f64>,
    _act: Vec<i64>,
    pub summary: KsScanSummary,
}

impl KtimeScanHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _scopes: Vec::new(),
            _stalls: Vec::new(),
            _ts: Vec::new(),
            _act: Vec::new(),
            summary: KsScanSummary {
                status,
                scopes_ptr: core::ptr::null(),
                scopes_len: 0,
                stalls_ptr: core::ptr::null(),
                stalls_len: 0,
                ts_ptr: core::ptr::null(),
                ts_len: 0,
                act_ptr: core::ptr::null(),
                act_len: 0,
            },
        }
    }
}

fn push_scope_curves(
    scope_id: i64,
    warp_indices: &[usize],
    w_t0: &[f64],
    w_t1: &[f64],
    w_cta: &[i64],
    ts_all: &mut Vec<f64>,
    act_all: &mut Vec<i64>,
) -> KsScanScopeMeta {
    let mut wt = Vec::with_capacity(warp_indices.len() * 2);
    let mut wd = Vec::with_capacity(warp_indices.len() * 2);
    let mut ctas: HashMap<i64, (f64, f64)> = HashMap::new();
    let mut start = f64::INFINITY;
    let mut end = 0.0f64;

    for &wi in warp_indices {
        let a = w_t0[wi];
        let b = w_t1[wi];
        wt.push(a);
        wd.push(1i8);
        wt.push(b);
        wd.push(-1i8);
        if a < start {
            start = a;
        }
        if b > end {
            end = b;
        }
        let cid = w_cta[wi];
        if cid >= 0 {
            ctas.entry(cid)
                .and_modify(|(lo, hi)| {
                    if a < *lo {
                        *lo = a;
                    }
                    if b > *hi {
                        *hi = b;
                    }
                })
                .or_insert((a, b));
        }
    }

    let (wts, wact, wpeak, wend) = build_step_curve(&wt, &wd);
    let warp_off = ts_all.len() as u32;
    let warp_len = wts.len() as u32;
    ts_all.extend_from_slice(&wts);
    act_all.extend_from_slice(&wact);

    let mut ct = Vec::with_capacity(ctas.len() * 2);
    let mut cd = Vec::with_capacity(ctas.len() * 2);
    for &(lo, hi) in ctas.values() {
        ct.push(lo);
        cd.push(1i8);
        ct.push(hi);
        cd.push(-1i8);
    }
    let (cts, cact, cpeak, cend) = build_step_curve(&ct, &cd);
    let cta_off = ts_all.len() as u32;
    let cta_len = cts.len() as u32;
    ts_all.extend_from_slice(&cts);
    act_all.extend_from_slice(&cact);

    KsScanScopeMeta {
        scope_id,
        warp_off,
        warp_len,
        warp_peak: wpeak,
        warp_end: wend,
        cta_off,
        cta_len,
        cta_peak: cpeak,
        cta_end: cend,
        start,
        end,
        n_warps: warp_indices.len() as u64,
        n_ctas: ctas.len() as u64,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ktime_scan(
    w_t0: &[f64],
    w_t1: &[f64],
    w_sm: &[i64],
    w_cta: &[i64],
    iv_warp: &[u32],
    iv_typ: &[u32],
    iv_a: &[f64],
    iv_b: &[f64],
    per_sm: bool,
    stall_per_sm: bool,
) -> KtimeScanHandle {
    let nw = w_t0.len();
    if w_t1.len() != nw || w_sm.len() != nw || w_cta.len() != nw {
        return KtimeScanHandle::from_err(1);
    }
    let ni = iv_warp.len();
    if iv_typ.len() != ni || iv_a.len() != ni || iv_b.len() != ni {
        return KtimeScanHandle::from_err(1);
    }

    let mut scopes = Vec::new();
    let mut stalls = Vec::new();
    let mut ts_all = Vec::new();
    let mut act_all = Vec::new();

    if nw > 0 {
        let all_idx: Vec<usize> = (0..nw).collect();
        scopes.push(push_scope_curves(-1, &all_idx, w_t0, w_t1, w_cta, &mut ts_all, &mut act_all));

        if per_sm {
            let mut by_sm: HashMap<i64, Vec<usize>> = HashMap::new();
            for i in 0..nw {
                if w_sm[i] >= 0 {
                    by_sm.entry(w_sm[i]).or_default().push(i);
                }
            }
            let mut sms: Vec<i64> = by_sm.keys().copied().collect();
            sms.sort_unstable();
            for sm in sms {
                scopes.push(push_scope_curves(
                    sm,
                    &by_sm[&sm],
                    w_t0,
                    w_t1,
                    w_cta,
                    &mut ts_all,
                    &mut act_all,
                ));
            }
        }
    }

    if ni > 0 {
        // Group intervals by (warp, typ), sort & merge overlapping/touching intervals per warp+typ
        let mut by_wt: HashMap<(u32, u32), Vec<(f64, f64)>> = HashMap::new();
        for k in 0..ni {
            by_wt.entry((iv_warp[k], iv_typ[k])).or_default().push((iv_a[k], iv_b[k]));
        }
        let mut global_ev: HashMap<u32, (Vec<f64>, Vec<i8>)> = HashMap::new();
        let mut sm_ev: HashMap<(i64, u32), (Vec<f64>, Vec<i8>)> = HashMap::new();

        // Process in deterministic (warp, typ) order
        let mut keys: Vec<(u32, u32)> = by_wt.keys().copied().collect();
        keys.sort_unstable();
        for (wi, typ) in keys {
            let mut ivs = by_wt.remove(&(wi, typ)).unwrap();
            ivs.sort_by(|x, y| cmp_f64(x.0, y.0));
            let sm = if (wi as usize) < nw { w_sm[wi as usize] } else { -1 };
            let ge = global_ev.entry(typ).or_insert_with(|| (Vec::new(), Vec::new()));
            let mut se_opt = if stall_per_sm && sm >= 0 {
                Some(sm_ev.entry((sm, typ)).or_insert_with(|| (Vec::new(), Vec::new())))
            } else {
                None
            };

            let mut cur: Option<(f64, f64)> = None;
            for (a, b) in ivs {
                match cur {
                    None => cur = Some((a, b)),
                    Some((lo, hi)) if a <= hi => {
                        if b > hi {
                            cur = Some((lo, b));
                        }
                    }
                    Some((lo, hi)) => {
                        ge.0.push(lo);
                        ge.1.push(1);
                        ge.0.push(hi);
                        ge.1.push(-1);
                        if let Some(ref mut se) = se_opt {
                            se.0.push(lo);
                            se.1.push(1);
                            se.0.push(hi);
                            se.1.push(-1);
                        }
                        cur = Some((a, b));
                    }
                }
            }
            if let Some((lo, hi)) = cur {
                ge.0.push(lo);
                ge.1.push(1);
                ge.0.push(hi);
                ge.1.push(-1);
                if let Some(ref mut se) = se_opt {
                    se.0.push(lo);
                    se.1.push(1);
                    se.0.push(hi);
                    se.1.push(-1);
                }
            }
        }

        let mut gtypes: Vec<u32> = global_ev.keys().copied().collect();
        gtypes.sort_unstable();
        for typ in gtypes {
            let (t, d) = &global_ev[&typ];
            let (ts, act, peak, end) = build_step_curve(t, d);
            let off = ts_all.len() as u32;
            let len = ts.len() as u32;
            ts_all.extend_from_slice(&ts);
            act_all.extend_from_slice(&act);
            stalls.push(KsScanStallMeta { scope_id: -1, typ_id: typ, off, len, peak, end });
        }

        let mut skeys: Vec<(i64, u32)> = sm_ev.keys().copied().collect();
        skeys.sort_unstable();
        for (sm, typ) in skeys {
            let (t, d) = &sm_ev[&(sm, typ)];
            let (ts, act, peak, end) = build_step_curve(t, d);
            let off = ts_all.len() as u32;
            let len = ts.len() as u32;
            ts_all.extend_from_slice(&ts);
            act_all.extend_from_slice(&act);
            stalls.push(KsScanStallMeta { scope_id: sm, typ_id: typ, off, len, peak, end });
        }
    }

    let mut h = KtimeScanHandle {
        _scopes: scopes,
        _stalls: stalls,
        _ts: ts_all,
        _act: act_all,
        summary: KsScanSummary {
            status: 0,
            scopes_ptr: core::ptr::null(),
            scopes_len: 0,
            stalls_ptr: core::ptr::null(),
            stalls_len: 0,
            ts_ptr: core::ptr::null(),
            ts_len: 0,
            act_ptr: core::ptr::null(),
            act_len: 0,
        },
    };
    h.summary.scopes_ptr = h._scopes.as_ptr();
    h.summary.scopes_len = h._scopes.len();
    h.summary.stalls_ptr = h._stalls.as_ptr();
    h.summary.stalls_len = h._stalls.len();
    h.summary.ts_ptr = h._ts.as_ptr();
    h.summary.ts_len = h._ts.len();
    h.summary.act_ptr = h._act.as_ptr();
    h.summary.act_len = h._act.len();
    h
}

// ---- O(N) median and warp selection (ktime_warps.py) ---------------------------------------

pub fn median_f64(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    let mut buf = vals.to_vec();
    let n = buf.len();
    let h = n >> 1;
    let (_, mid, _) = buf.select_nth_unstable_by(h, |a, b| cmp_f64(*a, *b));
    let hi = *mid;
    if n % 2 == 1 {
        Some(hi)
    } else {
        let lo = buf[..h].iter().copied().max_by(|a, b| cmp_f64(*a, *b)).unwrap();
        Some((lo + hi) * 0.5)
    }
}

// Selector kind codes
pub const SEL_SLOWEST: u32 = 0;
pub const SEL_FASTEST: u32 = 1;
pub const SEL_MEDIAN: u32 = 2;
pub const SEL_SAMPLE: u32 = 3;
pub const SEL_LATEST: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsWarpSelectReq {
    pub kind: u32,
    pub arg: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsWarpSelectSummary {
    pub status: u32, // 0 = ok, 1 = bad args, 2 = need t0 (sample), 3 = need end (latest)
    pub offs_ptr: *const u32, // per request, start offset into indices (len = n_reqs + 1)
    pub offs_len: usize,
    pub idx_ptr: *const u32,
    pub idx_len: usize,
}

pub struct WarpSelectHandle {
    _offs: Vec<u32>,
    _idx: Vec<u32>,
    pub summary: KsWarpSelectSummary,
}

impl WarpSelectHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _offs: Vec::new(),
            _idx: Vec::new(),
            summary: KsWarpSelectSummary {
                status,
                offs_ptr: core::ptr::null(),
                offs_len: 0,
                idx_ptr: core::ptr::null(),
                idx_len: 0,
            },
        }
    }
}

pub fn warp_select(
    cy: &[f64],
    has_cy: &[u8],
    t0: &[f64],
    has_t0: &[u8],
    end: &[f64],
    has_end: &[u8],
    reqs: &[KsWarpSelectReq],
) -> WarpSelectHandle {
    let n = cy.len();
    if has_cy.len() != n || t0.len() != n || has_t0.len() != n || end.len() != n || has_end.len() != n {
        return WarpSelectHandle::from_err(1);
    }

    let need_cy = reqs.iter().any(|r| matches!(r.kind, SEL_SLOWEST | SEL_FASTEST | SEL_MEDIAN));
    let need_t0 = reqs.iter().any(|r| r.kind == SEL_SAMPLE);
    let need_end = reqs.iter().any(|r| r.kind == SEL_LATEST);

    let mut cy_items: Vec<(f64, u32)> = if need_cy {
        (0..n).filter(|&i| has_cy[i] != 0).map(|i| (cy[i], i as u32)).collect()
    } else {
        Vec::new()
    };

    let t0_items: Vec<(f64, u32)> = if need_t0 {
        let mut v: Vec<(f64, u32)> = (0..n).filter(|&i| has_t0[i] != 0).map(|i| (t0[i], i as u32)).collect();
        v.sort_unstable_by(|a, b| cmp_f64(a.0, b.0).then_with(|| a.1.cmp(&b.1)));
        v
    } else {
        Vec::new()
    };

    let mut end_items: Vec<(f64, u32)> = if need_end {
        (0..n).filter(|&i| has_end[i] != 0).map(|i| (end[i], i as u32)).collect()
    } else {
        Vec::new()
    };

    let cmp_cy_asc = |a: &(f64, u32), b: &(f64, u32)| cmp_f64(a.0, b.0).then_with(|| a.1.cmp(&b.1));
    let cmp_end_desc = |a: &(f64, u32), b: &(f64, u32)| cmp_f64(b.0, a.0).then_with(|| a.1.cmp(&b.1));

    let mut offs = Vec::with_capacity(reqs.len() + 1);
    let mut out_idx = Vec::new();
    offs.push(0u32);

    for req in reqs {
        let arg = req.arg as usize;
        match req.kind {
            SEL_SLOWEST => {
                let m = cy_items.len();
                let k = arg.min(m);
                if k > 0 {
                    let start = m - k;
                    if start > 0 {
                        cy_items.select_nth_unstable_by(start, cmp_cy_asc);
                    }
                    let tail = &mut cy_items[start..];
                    tail.sort_unstable_by(cmp_cy_asc);
                    for &(_, idx) in tail.iter().rev() {
                        out_idx.push(idx);
                    }
                }
            }
            SEL_FASTEST => {
                let m = cy_items.len();
                let k = arg.min(m);
                if k > 0 {
                    if k < m {
                        cy_items.select_nth_unstable_by(k - 1, cmp_cy_asc);
                    }
                    let head = &mut cy_items[..k];
                    head.sort_unstable_by(cmp_cy_asc);
                    for &(_, idx) in head.iter().rev() {
                        out_idx.push(idx);
                    }
                }
            }
            SEL_MEDIAN => {
                let m = cy_items.len();
                if m > 0 && arg > 0 {
                    let c = (m - 1) / 2;
                    let half = (arg - 1) / 2;
                    let a = if m > arg {
                        c.saturating_sub(half).min(m - arg)
                    } else {
                        0
                    };
                    let b = (a + arg).min(m);
                    if a > 0 {
                        cy_items.select_nth_unstable_by(a, cmp_cy_asc);
                    }
                    let rest = &mut cy_items[a..];
                    let win_len = b - a;
                    if win_len < rest.len() {
                        rest.select_nth_unstable_by(win_len - 1, cmp_cy_asc);
                    }
                    let win = &mut rest[..win_len];
                    win.sort_unstable_by(cmp_cy_asc);
                    for &(_, idx) in win.iter().rev() {
                        out_idx.push(idx);
                    }
                }
            }
            SEL_SAMPLE => {
                if t0_items.is_empty() {
                    return WarpSelectHandle::from_err(2);
                }
                let lo_t = t0_items[0].0;
                let hi_t = t0_items[t0_items.len() - 1].0;
                let m = t0_items.len();
                let mut picked = Vec::with_capacity(arg);
                for k in 0..arg {
                    let frac = if arg > 1 { (k as f64) / ((arg - 1) as f64) } else { 0.5 };
                    let at = lo_t + (hi_t - lo_t) * frac;
                    let j = t0_items.partition_point(|&(t, _)| t < at).min(m - 1);
                    if !picked.contains(&j) {
                        picked.push(j);
                    }
                }
                for j in picked {
                    out_idx.push(t0_items[j].1);
                }
            }
            SEL_LATEST => {
                if end_items.is_empty() {
                    return WarpSelectHandle::from_err(3);
                }
                let m = end_items.len();
                let k = arg.min(m);
                if k > 0 {
                    if k < m {
                        end_items.select_nth_unstable_by(k - 1, cmp_end_desc);
                    }
                    let head = &mut end_items[..k];
                    head.sort_unstable_by(cmp_end_desc);
                    for &(_, idx) in head.iter() {
                        out_idx.push(idx);
                    }
                }
            }
            _ => return WarpSelectHandle::from_err(1),
        }
        offs.push(out_idx.len() as u32);
    }

    let mut h = WarpSelectHandle {
        _offs: offs,
        _idx: out_idx,
        summary: KsWarpSelectSummary {
            status: 0,
            offs_ptr: core::ptr::null(),
            offs_len: 0,
            idx_ptr: core::ptr::null(),
            idx_len: 0,
        },
    };
    h.summary.offs_ptr = h._offs.as_ptr();
    h.summary.offs_len = h._offs.len();
    h.summary.idx_ptr = h._idx.as_ptr();
    h.summary.idx_len = h._idx.len();
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_curve_merges_simultaneous() {
        let t = [1.0, 5.0, 1.0, 3.0];
        let d = [1i8, -1, 1, -1];
        let (ts, act, peak, end) = build_step_curve(&t, &d);
        assert_eq!(ts, vec![1.0, 3.0, 5.0]);
        assert_eq!(act, vec![2, 1, 0]);
        assert_eq!(peak, 2);
        assert_eq!(end, 5.0);
    }

    #[test]
    fn median_select_nth_exact() {
        assert_eq!(median_f64(&[10.0, 2.0, 4.0, 8.0]), Some(6.0));
        assert_eq!(median_f64(&[10.0, 2.0, 4.0]), Some(4.0));
        assert_eq!(median_f64(&[]), None);
    }

    #[test]
    fn warp_select_slowest_fastest_median() {
        let cy = [10.0, 50.0, 20.0, 40.0, 30.0];
        let has = [1u8; 5];
        let h = warp_select(
            &cy,
            &has,
            &cy,
            &has,
            &cy,
            &has,
            &[
                KsWarpSelectReq { kind: SEL_SLOWEST, arg: 2 },
                KsWarpSelectReq { kind: SEL_FASTEST, arg: 2 },
                KsWarpSelectReq { kind: SEL_MEDIAN, arg: 3 },
            ],
        );
        assert_eq!(h.summary.status, 0);
        // slowest 2: 50 (1), 40 (3)
        assert_eq!(&h._idx[0..2], &[1, 3]);
        // fastest 2 reversed: 20 (2), 10 (0)
        assert_eq!(&h._idx[2..4], &[2, 0]);
        // median 3 reversed: 40 (3), 30 (4), 20 (2)
        assert_eq!(&h._idx[4..7], &[3, 4, 2]);
    }
}
