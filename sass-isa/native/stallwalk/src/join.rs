use std::rc::Rc;
use crate::input::*;
use crate::state::*;
use crate::template::template_expand;
use crate::*;

/// One window list's part of _canon_snap: elapsed times, sorted, no route.
pub(crate) fn canon_wins(t0: i64, es: &[Win]) -> Vec<(i64, i64, i64, i32)> {
    let mut v: Vec<(i64, i64, i64, i32)> = es.iter().map(|e| (t0 - e.t, e.bar, e.cover, e.prod)).collect();
    v.sort_unstable();
    v
}

/// Two windows lists' canon_wins, compared without building them when the lists
/// are one object at one clock.
pub(crate) fn canon_wins_eq(ta: i64, a: &[Win], tb: i64, b: &[Win]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if ta == tb && std::ptr::eq(a, b) {
        return true;
    }
    canon_wins(ta, a) == canon_wins(tb, b)
}

/// ``canon_snap(a, regs) == canon_snap(b, regs)``, stopping at the first
/// difference (``regs``: the masked registers only; None: every one).
pub(crate) fn canon_snap_eq(a: &Snap, b: &Snap, regs: Option<&Vec<bool>>) -> bool {
    if a.ls != b.ls || (0..6).any(|x| a.t0 - a.lst[x] != b.t0 - b.lst[x]) {
        return false;
    }
    let n = a.lw.len();
    if b.lw.len() != n {
        return false;
    }
    for r in 0..n {
        if regs.map_or(false, |m| !m[r]) {
            continue;
        }
        let ok = match (&a.lw[r], &b.lw[r]) {
            (None, None) => true,
            (Some(x), Some(y)) => canon_wins_eq(a.t0, &x.w, b.t0, &y.w),
            _ => false,
        } && match (&a.lr[r], &b.lr[r]) {
            (None, None) => true,
            (Some(x), Some(y)) => canon_wins_eq(a.t0, &x.w, b.t0, &y.w),
            _ => false,
        } && match (&a.pr[r], &b.pr[r]) {
            (None, None) => true,
            (Some(x), Some(y)) => canon_wins_eq(a.t0, x, b.t0, y),
            _ => false,
        } && match (&a.sp[r], &b.sp[r]) {
            (None, None) => true,
            (Some(x), Some(y)) => x == y,
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

/// _snap_groups by sorted hops: the edges carrying each snapshot.
pub(crate) fn back_groups(back: &Back) -> HashMap<Vec<(i64, i64)>, SnapRef> {
    let mut groups: HashMap<u32, (SnapRef, Vec<(i64, i64)>)> = HashMap::default();
    for snaps in back.values() {
        for (snap, hop) in snaps {
            groups.entry(snap.id).or_insert_with(|| (snap.clone(), Vec::new())).1.push(*hop);
        }
    }
    groups
        .into_values()
        .map(|(snap, mut hops)| {
            hops.sort_unstable();
            (hops, snap)
        })
        .collect()
}

/// ``canon_back(a, regs) == canon_back(b, regs)`` without building either
/// (verify_schedule._back_equal): the passes' fixed-point test fails on every
/// pass but the last.
pub(crate) fn back_equal(a: &Back, b: &Back, regs: Option<&Vec<bool>>) -> bool {
    let (ga, gb) = (back_groups(a), back_groups(b));
    if ga.len() != gb.len() {
        return false;
    }
    for (hops, sa) in ga.iter() {
        match gb.get(hops) {
            None => return false,
            Some(sb) => {
                if !Rc::ptr_eq(sa, sb) && !canon_snap_eq(sa, sb, regs) {
                    return false;
                }
            }
        }
    }
    true
}

/// Two windows lists as join_state reads them from a backward-edge snapshot: in
/// order, every field, issue times as elapsed ones (repair_parts._snap_join_key).
pub(crate) fn join_wins_eq(ta: i64, a: &[Win], tb: i64, b: &[Win]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            ta - x.t == tb - y.t && x.bar == y.bar && x.cover == y.cover && x.prod == y.prod && x.route == y.route
        })
}

/// repair_parts._lst_after: the scoreboard set times after a loop head's
/// backward joins, from its clock and setters before them.
pub(crate) fn lst_after(entries: &[(SnapRef, (i64, i64))], c: &Ctl) -> [i64; 6] {
    let (t, ls0, lst0) = c;
    let mut lt = *lst0;
    for (snap, _hop) in entries {
        let sh = t - snap.t0;
        for b in 0..6 {
            if snap.ls[b] == ls0[b] && snap.lst[b] + sh > lt[b] {
                lt[b] = snap.lst[b] + sh;
            }
        }
    }
    lt
}

/// repair_parts._dirty_regs: the registers whose backward-edge joins differ
/// between two passes' inputs (a mask), or None when anything else differs and
/// the pass walks every register: the targets, the entries, the hops, or set
/// times the joins leave (``ctl``: the last pass's clock and setters at each
/// loop head). A list on one side only differs, empty or not.
pub(crate) fn dirty_regs(old: &Back, new: &Back, ctl: &HashMap<i64, Ctl>, nregs: usize) -> Option<Vec<bool>> {
    if old.len() != new.len() || !old.keys().all(|d| new.contains_key(d)) {
        return None;
    }
    let mut regs = vec![false; nregs];
    let mut any = false;
    let differ = |ta: i64, x: Option<&[Win]>, tb: i64, y: Option<&[Win]>| match (x, y) {
        (None, None) => false,
        (Some(x), Some(y)) => !join_wins_eq(ta, x, tb, y),
        _ => true,
    };
    for (d, a) in new.iter() {
        let b = &old[d];
        if a.len() != b.len() {
            return None;
        }
        let mut setters = false;
        for ((sa, ha), (sb, hb)) in a.iter().zip(b.iter()) {
            if ha != hb {
                return None;
            }
            if Rc::ptr_eq(sa, sb) {
                continue;
            }
            let (ta, tb) = (sa.t0, sb.t0);
            if sa.ls != sb.ls || (0..6).any(|x| ta - sa.lst[x] != tb - sb.lst[x]) {
                setters = true;
            }
            for r in 0..nregs {
                if regs[r] {
                    continue;
                }
                if differ(ta, sa.lw[r].as_ref().map(|s| &s.w[..]), tb, sb.lw[r].as_ref().map(|s| &s.w[..]))
                    || differ(ta, sa.lr[r].as_ref().map(|s| &s.w[..]), tb, sb.lr[r].as_ref().map(|s| &s.w[..]))
                    || differ(ta, sa.pr[r].as_deref().map(|v| &v[..]), tb, sb.pr[r].as_deref().map(|v| &v[..]))
                    || sa.sp[r] != sb.sp[r]
                {
                    regs[r] = true;
                    any = true;
                }
            }
        }
        if setters {
            match ctl.get(d) {
                Some(c) if lst_after(a, c) == lst_after(b, c) => {}
                _ => return None,
            }
        }
    }
    if any {
        Some(regs)
    } else {
        None
    }
}

/// Two snapshots alike in everything a later pass or scan reads of them,
/// windows in order with their routes, issue times elapsed (the register-only
/// pass check).
pub(crate) fn snap_strict_eq(a: &Snap, b: &Snap) -> bool {
    let n = a.lw.len();
    let wins = |x: Option<&[Win]>, y: Option<&[Win]>| match (x, y) {
        (None, None) => true,
        (Some(x), Some(y)) => join_wins_eq(a.t0, x, b.t0, y),
        _ => false,
    };
    a.ls == b.ls
        && (0..6).all(|x| a.t0 - a.lst[x] == b.t0 - b.lst[x])
        && b.lw.len() == n
        && (0..n).all(|r| {
            wins(a.lw[r].as_ref().map(|s| &s.w[..]), b.lw[r].as_ref().map(|s| &s.w[..]))
                && wins(a.lr[r].as_ref().map(|s| &s.w[..]), b.lr[r].as_ref().map(|s| &s.w[..]))
                && wins(a.pr[r].as_deref().map(|v| &v[..]), b.pr[r].as_deref().map(|v| &v[..]))
                && a.sp[r] == b.sp[r]
        })
}

/// Which entries of a pass's outputs share one snapshot (backward edges by
/// target, then the opaque and backward sources): each entry's snapshot as the
/// order it was first met in, since the two walks number snapshots apart.
pub(crate) fn sharing(back: &Back, opq: &[(i64, SnapRef)], bsrc: &[(i64, SnapRef)]) -> Vec<usize> {
    let mut seen: HashMap<*const Snap, usize> = HashMap::default();
    let mut ds: Vec<&i64> = back.keys().collect();
    ds.sort_unstable();
    let mut out = Vec::new();
    let mut label = |s: &SnapRef| {
        let n = seen.len();
        *seen.entry(Rc::as_ptr(s)).or_insert(n)
    };
    for d in ds {
        for (s, _hop) in &back[d] {
            out.push(label(s));
        }
    }
    for (_o, s) in opq.iter().chain(bsrc) {
        out.push(label(s));
    }
    out
}

/// Two (row, snapshot) lists alike, in order (snap_strict_eq).
pub(crate) fn srcs_strict_eq(a: &[(i64, SnapRef)], b: &[(i64, SnapRef)]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|((oa, sa), (ob, sb))| oa == ob && snap_strict_eq(sa, sb))
}

/// Two backward-edge maps alike: the same targets, and at each the same hops
/// in order, carrying snapshots alike (snap_strict_eq).
pub(crate) fn back_strict_eq(a: &Back, b: &Back) -> bool {
    a.len() == b.len()
        && a.iter().all(|(d, ea)| match b.get(d) {
            Some(eb) => {
                ea.len() == eb.len()
                    && ea.iter().zip(eb).all(|((sa, ha), (sb, hb))| ha == hb && snap_strict_eq(sa, sb))
            }
            None => false,
        })
}

pub(crate) struct Out {
    pub(crate) recs: Vec<Rec>,
    pub(crate) path: bool,
    pub(crate) routes: Vec<(u32, i32, i32)>,
    pub(crate) asked: u64,
    pub(crate) cb_ns: u128,
    pub(crate) bounds: Vec<(i64, i64, i64)>,
    pub(crate) plan: Vec<[i64;7]>,
}


pub(crate) fn run_verify(raw: &[i64], cb: Cb) -> Res<Out> {
    let expanded = template_expand(raw)?;
    let raw = expanded.as_deref().unwrap_or(raw);
    let inp = Input::parse(raw)?;
    let k = K::new(&inp)?;
    let mut w = new_walk(&k, new_shared(cb), false, k.stall, None);
    w.sh.floors.compile_probe = k.compile_probe;
    let mut back_in: HashMap<i64, Vec<(SnapRef, (i64, i64))>> = HashMap::default();
    let mut opq_last: Vec<(i64, SnapRef)> = Vec::new();
    let mut settled = false;
    for pass in 0..k.passes {
        w.pass = pass as i64;
        let (back_out, opq_at) = w.walk_pass(&back_in, None, None, None)?;
        opq_last = opq_at;
        if back_out.is_empty() || back_equal(&back_out, &back_in, None) {
            settled = true;
            break;
        }
        back_in = back_out;
    }
    let path = !settled;
    w.opaque(&opq_last)?;
    let asked = w.sh.floors.asked;
    let cb_ns = w.sh.floors.cb_ns;
    Ok(Out { recs: w.recs, path, routes: w.sh.routes.nodes, asked, cb_ns, bounds: w.sh.hb_log, plan: w.sh.floors.plan })
}

