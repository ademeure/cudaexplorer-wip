use std::rc::Rc;
use std::sync::atomic::AtomicU64;
use crate::input::*;
use crate::walk::Cand;
use crate::*;

/// A window: (issue time, barrier, covered so far, producer row, route). Its
/// sig key and record sig are its producer row's, so Python rebuilds them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Win {
    pub(crate) t: i64,
    pub(crate) bar: i64,
    pub(crate) cover: i64,
    pub(crate) prod: i32,
    pub(crate) route: u32,
}

/// A register's windows, with the identity of the Python tuple holding them
/// (join_state's ``cur is es``). ``ver`` 0 is the empty tuple.
#[derive(Clone)]
pub(crate) struct Slot {
    pub(crate) ver: u64,
    pub(crate) w: Rc<Vec<Win>>,
}

/// One snapshot_windows / edge_snapshot / edge_windows value; ``id`` is the
/// Python object's identity, by which the fixed point groups edges.
pub(crate) struct Snap {
    pub(crate) id: u32,
    pub(crate) t0: i64,
    pub(crate) lw: Vec<Option<Slot>>,
    pub(crate) lr: Vec<Option<Slot>>,
    pub(crate) pr: Vec<Option<Rc<Vec<Win>>>>,
    pub(crate) sp: Vec<Option<Rc<Vec<i32>>>>,
    pub(crate) ls: [i64; 6],
    pub(crate) lst: [i64; 6],
}

pub(crate) type SnapRef = Rc<Snap>;


#[derive(Default, Clone)]
pub(crate) struct Gm {
    pub(crate) pgen: HashMap<i64, i64>,
    pub(crate) born: HashMap<(i32, i64), (i64, i64)>,
    // reg -> {(guard, pred, pgen): {(producer, time)}}
    pub(crate) masks: HashMap<i64, HashMap<(i64, i64, i64), HashSet<(i32, i64)>>>,
    pub(crate) bypred: HashMap<i64, HashSet<i64>>,
}

impl Gm {
    pub(crate) fn reset(&mut self) {
        self.pgen.clear();
        self.born.clear();
        self.masks.clear();
        self.bypred.clear();
    }
    pub(crate) fn cut(&mut self) {
        self.born.clear();
        self.masks.clear();
        self.bypred.clear();
    }
    /// _rule: (guard id, pred reg id) when the same-guard rules may use row i's
    /// guard for register r.
    pub(crate) fn rule(k: &K, i: usize, r: i64) -> Option<(i64, i64)> {
        let g = k.guard[i];
        if g < 0 {
            return None;
        }
        let rk = k.reg_kind[r as usize];
        // A uniform register takes a uniform guard only.
        if (rk == 1 || rk == 3) && !k.fl(i, RF_GUNI) {
            return None;
        }
        Some((g, k.gpred[i]))
    }
    pub(crate) fn dead(&self, k: &K, i: usize, r: i64) -> HashSet<(i32, i64)> {
        let mut out = HashSet::default();
        let gi = match Gm::rule(k, i, r) {
            Some(g) if !k.fl(i, RF_XL) => g,
            _ => return out,
        };
        if let Some(ms) = self.masks.get(&r) {
            for (&(g, p, pg), ids) in ms {
                if g == gi.0 && *self.pgen.get(&p).unwrap_or(&0) == pg {
                    out.extend(ids.iter().copied());
                }
            }
        }
        out
    }
    pub(crate) fn preds(&mut self, k: &K, i: usize) {
        if k.fl(i, RF_NEVER) {
            return;
        }
        for &p in csr(k.pw_off, k.pw, i) {
            *self.pgen.entry(p).or_insert(0) += 1;
            if let Some(regs) = self.bypred.remove(&p) {
                for r in regs {
                    if let Some(ms) = self.masks.get_mut(&r) {
                        ms.retain(|key, _| key.1 != p);
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct Rec {
    pub(crate) kind: i64,
    pub(crate) c: i64,
    pub(crate) prod: i64,
    pub(crate) reg: i64,
    pub(crate) sp: i64,
    pub(crate) fl: i64,
    pub(crate) route: u32,
    pub(crate) key: i64,
    pub(crate) pass: i64,
}

/// What lives across the rounds of one repair call (and the passes of one
/// verify call): floor, reach and horizon memos, routes, identity counters.
pub(crate) struct Shared {
    pub(crate) floors: Floors,
    pub(crate) reach: Reach,
    pub(crate) routes: Routes,
    pub(crate) ver: u64,
    pub(crate) snap_id: u32,
    pub(crate) hb_memo: HashMap<i64, i64>,
    // Every bound computed, in order: (producer row, register, bound).
    pub(crate) hb_log: Vec<(i64, i64, i64)>,
    // What the walks did (STALLWALK_PROF): passes, rows walked, rows a resume skipped.
    pub(crate) passes_run: u64,
    pub(crate) reg_passes: u64,
    pub(crate) rows_walked: u64,
    pub(crate) rows_resumed: u64,
}

/// A repair-walk violation: repair_schedule's ``viol`` (producer, consumer,
/// deficit, kind, register, floor, route) and ``_vbrk``.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Viol {
    pub(crate) p: i64,
    pub(crate) c: i64,
    pub(crate) deficit: i64,
    pub(crate) kind: i64, // 0 RAW, 1 WAW, 2 WAR, 3 an issue floor (``key``)
    pub(crate) key: i64,
    pub(crate) reg: i64,
    pub(crate) floor: i64,
    pub(crate) route: u32,
    pub(crate) brk: bool,
}

/// A pass's state at the entry of a row (repair_schedule's checkpoints).
#[derive(Clone)]
pub(crate) struct PassState {
    pub(crate) row: usize,
    pub(crate) t: i64,
    pub(crate) prune_at: Option<i64>,
    pub(crate) lw: Vec<Option<Slot>>,
    pub(crate) lr: Vec<Option<Slot>>,
    pub(crate) pr: Vec<Option<Rc<Vec<Win>>>>,
    pub(crate) sup: Vec<Option<Rc<Vec<i32>>>>,
    pub(crate) ls: [i64; 6],
    pub(crate) lsq: [i64; 6],
    pub(crate) lsrq: [i64; 6],
    pub(crate) lst: [i64; 6],
    pub(crate) act_if: Vec<(i64, i64, i64)>,
    pub(crate) gm: Gm,
    pub(crate) pend: HashMap<i64, Vec<(SnapRef, (i64, i64))>>,
    pub(crate) back_out: HashMap<i64, Vec<(SnapRef, (i64, i64))>>,
    pub(crate) opq_at: Vec<(i64, SnapRef)>,
    pub(crate) bsrc_at: Vec<(i64, SnapRef)>,
    pub(crate) ctl_at: HashMap<i64, Ctl>,
}

/// The clock and the scoreboard setters at a loop head, before its backward
/// joins (repair_schedule's ``ctl_at``).
pub(crate) type Ctl = (i64, [i64; 6], [i64; 6]);

/// A register-only pass (repair_schedule's ``_rf``): the last pass walked
/// the same stalls with no violation, and this pass's backward joins differ from
/// its only in these registers' windows, so the pass walks them alone and takes
/// every other register's windows at a backward or opaque source from the last
/// pass's snapshot there.
pub(crate) struct RegPass {
    pub(crate) mask: Vec<bool>,
    pub(crate) psrc: HashMap<i64, SnapRef>,
}

/// repair_schedule's ``_REG_PASS_MAX``: above it a register-only pass costs a
/// full one.
pub(crate) const REG_PASS_MAX: usize = 48;

/// Register-only passes this process walked, and how many of them
/// STALLWALK_REGPASS_CHECK walked in full beside them (stallwalk_reg_passes).
pub(crate) static REG_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static REG_CHECKS: AtomicU64 = AtomicU64::new(0);

/// The fewest rows between two checkpoints of a repair walk's pass.
pub(crate) const CKPT_K: usize = 64;

pub(crate) type Back = HashMap<i64, Vec<(SnapRef, (i64, i64))>>;

pub(crate) struct Walk<'a, 'k> {
    pub(crate) k: &'k K<'a>,
    pub(crate) sh: Shared,
    pub(crate) repair: bool,
    pub(crate) stall: &'k [i64],
    pub(crate) skipped: Option<&'k HashSet<(i64, i64, u32)>>,
    pub(crate) viol: Option<Viol>,
    pub(crate) t: i64,
    pub(crate) lw: Vec<Option<Slot>>,
    pub(crate) lr: Vec<Option<Slot>>,
    pub(crate) pr: Vec<Option<Rc<Vec<Win>>>>,
    pub(crate) sup: Vec<Option<Rc<Vec<i32>>>>,
    pub(crate) ls: [i64; 6],
    pub(crate) lsq: [i64; 6],
    pub(crate) lsrq: [i64; 6],
    pub(crate) lst: [i64; 6],
    pub(crate) act_if: Vec<(i64, i64, i64)>, // (key, producer row, issue time) in dict order
    pub(crate) gm: Gm,
    pub(crate) recs: Vec<Rec>,
    pub(crate) pass: i64,
    pub(crate) i: usize,
    // the last pass's backward-edge sources' snapshots and loop-head setters
    pub(crate) bsrc_at: Vec<(i64, SnapRef)>,
    pub(crate) ctl_at: HashMap<i64, Ctl>,
}

pub(crate) const EMPTY: u64 = 0;


pub(crate) fn new_shared(cb: Cb) -> Shared {
    Shared {
        floors: Floors { cb, memo: HashMap::default(), asked: 0, cb_ns: 0, compile_probe: false, plan: Vec::new() },
        reach: Reach::new(),
        routes: Routes::new(),
        ver: 0,
        snap_id: 0,
        hb_memo: HashMap::default(),
        hb_log: Vec::new(),
        passes_run: 0,
        reg_passes: 0,
        rows_walked: 0,
        rows_resumed: 0,
    }
}

pub(crate) fn new_walk<'a, 'k>(
    k: &'k K<'a>,
    sh: Shared,
    repair: bool,
    stall: &'k [i64],
    skipped: Option<&'k HashSet<(i64, i64, u32)>>,
) -> Walk<'a, 'k> {
    Walk {
        k,
        sh,
        repair,
        stall,
        skipped,
        viol: None,
        t: 0,
        lw: vec![],
        lr: vec![],
        pr: vec![],
        sup: vec![],
        ls: [-1; 6],
        lsq: [-1; 6],
        lsrq: [-1; 6],
        lst: [0; 6],
        act_if: vec![],
        gm: Gm::default(),
        recs: vec![],
        pass: 0,
        i: 0,
        bsrc_at: vec![],
        ctl_at: HashMap::default(),
    }
}

// The first pass's checkpoints (valid for the stalls before their row).
pub struct Repair {
    pub(crate) raw: Vec<i64>,
    pub(crate) sh: Option<Shared>,
    pub(crate) skipped: HashSet<(i64, i64, u32)>,
    // The first pass's checkpoints (valid for the stalls before their row).
    pub(crate) ckpts: Vec<PassState>,
    // The last walk's opaque sources, kept while no violation and no stall moved.
    // Per snapshot id: its candidates and the first not yet skipped.
    pub(crate) kept: Option<Vec<(i64, SnapRef)>>,
    // Only stalls from the lowest raised row on can have moved.
    pub(crate) cands: HashMap<u32, (Rc<Vec<Cand>>, usize)>,
    pub(crate) last: Option<Viol>,
    pub(crate) preds: Vec<i64>,
    pub(crate) walks: u64,
    pub(crate) rows: u64,
}
