//! Native twin of the stall walks: `verify_kernel`'s path passes and opaque
//! scan (sass-isa/tools/stall/verify_schedule.py), ported line for line. It
//! never computes a floor: each one is asked of the live Python floor functions
//! through a callback, memoized per call. Python packs everything else into one
//! flat i64 array (stallwalk_native.pack). Design: docs/perf/NATIVE_WALKS.md.
//!
//! Anything the port does not model returns a negative code and Python runs its
//! own walk. Never a guess.
use std::hash::{BuildHasherDefault, Hasher};

/// FxHash (rustc's): fast, no dependency; the keys are ours, not hostile.
#[derive(Default, Clone, Copy)]
pub(crate) struct Fx(u64);
pub(crate) const FX_K: u64 = 0x51_7c_c1_b7_27_22_0a_95;
impl Fx {
    #[inline]
    pub(crate) fn add(&mut self, v: u64) {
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
        self.add(v as u64)
    }
    fn write_u32(&mut self, v: u32) {
        self.add(v as u64)
    }
    fn write_i32(&mut self, v: i32) {
        self.add(v as u32 as u64)
    }
    fn write_u64(&mut self, v: u64) {
        self.add(v)
    }
    fn write_i64(&mut self, v: i64) {
        self.add(v as u64)
    }
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64)
    }
}
pub(crate) type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Fx>>;
pub(crate) type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<Fx>>;

/// Bumped whenever the packed layout, the callback or the record format changes,
/// and when an export goes (10: `stallwalk_src_hash` replaces `stallwalk_src`).
pub const ABI: u32 = 10;
/// sha256 of the Python reference sources this port follows; written by
/// `python3 sass-isa/tools/stall/stallwalk_native.py --write`.
pub const REF_SHA: &str = include_str!("../REF_SHA");

pub(crate) const MAGIC: i64 = 0x5357_414c_4b56_0001;

// Section ids (stallwalk_native._SECTIONS, same order).
pub(crate) const S_SCALARS: usize = 0;
pub(crate) const S_STALL: usize = 1;
pub(crate) const S_WRTDB: usize = 2;
pub(crate) const S_READB: usize = 3;
pub(crate) const S_WATDB: usize = 4;
pub(crate) const S_FLAGS: usize = 5;
pub(crate) const S_GUARD: usize = 6;
pub(crate) const S_GPRED: usize = 7;
pub(crate) const S_EGRD: usize = 8;
pub(crate) const S_CQ: usize = 9;
pub(crate) const S_CQS: usize = 10;
pub(crate) const S_CRQ: usize = 11;
pub(crate) const S_CRQS: usize = 12;
pub(crate) const S_CRQR: usize = 13;
pub(crate) const S_CRQG: usize = 14;
pub(crate) const S_CWR: usize = 15;
pub(crate) const S_XRD: usize = 16;
pub(crate) const S_IFK: usize = 17;
pub(crate) const S_SBPID: usize = 18;
pub(crate) const S_READS_OFF: usize = 19;
pub(crate) const S_READS: usize = 20;
pub(crate) const S_R_RAWCID: usize = 21;
pub(crate) const S_R_SBCID: usize = 22;
pub(crate) const S_WRITES_OFF: usize = 23;
pub(crate) const S_WRITES: usize = 24;
pub(crate) const S_W_RAWPID: usize = 25;
pub(crate) const S_W_WAWPID: usize = 26;
pub(crate) const S_W_HBPID: usize = 27;
pub(crate) const S_W_WAWCID: usize = 28;
pub(crate) const S_W_WARCID: usize = 29;
pub(crate) const S_W_EWARCID: usize = 30;
pub(crate) const S_WREADS_OFF: usize = 31;
pub(crate) const S_WREADS: usize = 32;
pub(crate) const S_WR_WARPID: usize = 33;
pub(crate) const S_WR_EWARPID: usize = 34;
pub(crate) const S_PW_OFF: usize = 35;
pub(crate) const S_PW: usize = 36;
pub(crate) const S_REG_KIND: usize = 37;
pub(crate) const S_IF_FLOOR: usize = 38;
pub(crate) const S_IF_MAX: usize = 39;
pub(crate) const S_IF_BRK: usize = 40;
pub(crate) const S_ORD_ROW: usize = 41;
pub(crate) const S_ORD_FORMS_OFF: usize = 42;
pub(crate) const S_ORD_FORMS: usize = 43;
pub(crate) const S_FWD_OFF: usize = 44;
pub(crate) const S_FWD: usize = 45;
pub(crate) const S_FWD_FLT: usize = 46;
pub(crate) const S_BACK_OFF: usize = 47;
pub(crate) const S_BACK: usize = 48;
pub(crate) const S_BACK_FLT: usize = 49;
pub(crate) const S_FLT_TAG: usize = 50;
pub(crate) const S_FLT_OFF: usize = 51;
pub(crate) const S_FLT: usize = 52;
pub(crate) const S_JUMPS: usize = 53;
pub(crate) const S_JOPQ: usize = 54;
pub(crate) const S_OF_IDX: usize = 55;
pub(crate) const S_OF_CID: usize = 56;
pub(crate) const S_OF_CID2: usize = 57;
pub(crate) const S_OF_CQ: usize = 58;
pub(crate) const S_OF_ROWS_OFF: usize = 59;
pub(crate) const S_OF_ROWS: usize = 60;
pub(crate) const S_W_HBR_PID: usize = 61;
pub(crate) const S_W_HBW_PID: usize = 62;
pub(crate) const S_HB_OFF: usize = 63;
pub(crate) const S_HB: usize = 64;
pub(crate) const S_W_SBPID: usize = 65;
pub(crate) const S_W_SBWPID: usize = 66;
pub(crate) const S_FSIG_ID: usize = 67;
pub(crate) const S_RAW_MARKERS: usize = 68;
pub(crate) const S_ACTIVE_ROWS: usize = 69;
pub(crate) const N_SECTIONS: usize = 70;

pub(crate) const SC_N: usize = 0;
pub(crate) const SC_NREGS: usize = 1;
pub(crate) const SC_PASSES: usize = 2;
pub(crate) const SC_HZ: usize = 3; // < 0: no horizon
pub(crate) const SC_ALWAYS: usize = 4;
pub(crate) const SC_CHAIN: usize = 5;
#[allow(dead_code)]
pub(crate) const SC_NIFK: usize = 6;
pub(crate) const SC_XU: usize = 7;
pub(crate) const SC_NFLT: usize = 8;
pub(crate) const SC_XU_TRIES: usize = 9;

// Row flags (stallwalk_native.RF_*).
pub(crate) const RF_NOSB: i64 = 1;
pub(crate) const RF_SKIP: i64 = 2;
pub(crate) const RF_NEVER: i64 = 4;
pub(crate) const RF_XL: i64 = 8;
pub(crate) const RF_BRK: i64 = 16; // GuardMasks' brk: the root is an issue-floor break
pub(crate) const RF_RAWNB: i64 = 32;
pub(crate) const RF_EBIND: i64 = 64;
pub(crate) const RF_CWO: i64 = 128;
pub(crate) const RF_END: i64 = 256;
pub(crate) const RF_SRC: i64 = 512;
pub(crate) const RF_OPQ: i64 = 1024;
pub(crate) const RF_LAND: i64 = 2048;
pub(crate) const RF_GUNI: i64 = 4096; // the row's guard predicate is uniform (UP)
pub(crate) const RF_WAWNB: i64 = 16384; // a WAW-law producer (barriers.waw_law_producer)

// Floor kinds (the callback's ``kind``).
pub(crate) const K_RAW: i32 = 0;
pub(crate) const K_WAW: i32 = 1;
pub(crate) const K_WARW: i32 = 2; // a WAR of the walk (the latest reader; half unset)
pub(crate) const K_EWAR: i32 = 3;
pub(crate) const K_LAW: i32 = 4;
// 5: retired (ABI 3 asked Python's _hb for a bound)
pub(crate) const K_WARO: i32 = 6; // a WAR of the opaque scan (half 0)
pub(crate) const K_HBF_RAW: i32 = 7; // floor_bound's floor_of("raw", ...)
pub(crate) const K_HBF_WAW: i32 = 8; // floor_bound's floor_of("waw", ...)
pub(crate) const K_SBW: i32 = 9; // a scoreboarded WAW-law window (verify's _sbw_law)
pub(crate) const K_SATW: i32 = 10; // verify's _sat_waw_refuses for two rows off SAT_INTERLOCKED (0 / 1)

/// The callback's "no floor" (Python None).
pub const NONE: i64 = i64::MIN;
/// The callback raised or answered something other than None or a small int:
/// the call refuses.
pub const ERR: i64 = i64::MIN + 1;

// Record kinds (stallwalk_native.REC_KINDS).
pub(crate) const R_RAW: i64 = 0;
pub(crate) const R_WAW: i64 = 1;
pub(crate) const R_WAR: i64 = 2;
pub(crate) const R_BAR: i64 = 3;
#[allow(dead_code)]
pub(crate) const R_PATH: i64 = 4;

mod ffi;
mod input;
mod join;
mod repair;
mod state;
mod template;
mod walk;

pub use ffi::{
    stallwalk_abi, stallwalk_bounds, stallwalk_free, stallwalk_plan_filter, stallwalk_ref_sha,
    stallwalk_reg_passes, stallwalk_repair_bounds, stallwalk_repair_free, stallwalk_repair_new,
    stallwalk_repair_round, stallwalk_repair_rows, stallwalk_src_hash, stallwalk_verify,
};
pub use state::Repair;
pub use template::stallwalk_template_expand;

#[cfg(test)]
mod tests {
    //! back_equal against the canonical form it stands for (_canon_back), on
    //! random snapshots small enough to collide.
    use std::rc::Rc;
    use super::join::{back_equal, back_groups, canon_wins};
    use super::state::*;
    use super::*;

    #[derive(PartialEq, Eq)]
    struct Canon {
        lw: Vec<(usize, Vec<(i64, i64, i64, i32)>)>,
        lr: Vec<(usize, Vec<(i64, i64, i64, i32)>)>,
        pr: Vec<(usize, Vec<(i64, i64, i64, i32)>)>,
        sp: Vec<(usize, Vec<i32>)>,
        ls: [i64; 6],
        lst: [i64; 6],
    }

    fn canon_snap(s: &Snap, regs: Option<&Vec<bool>>) -> Canon {
        let mut c = Canon { lw: vec![], lr: vec![], pr: vec![], sp: vec![], ls: s.ls, lst: [0; 6] };
        for r in 0..s.lw.len() {
            if regs.map_or(false, |m| !m[r]) {
                continue;
            }
            if let Some(es) = &s.lw[r] {
                c.lw.push((r, canon_wins(s.t0, &es.w)));
            }
            if let Some(es) = &s.lr[r] {
                c.lr.push((r, canon_wins(s.t0, &es.w)));
            }
            if let Some(es) = &s.pr[r] {
                c.pr.push((r, canon_wins(s.t0, es)));
            }
            if let Some(v) = &s.sp[r] {
                c.sp.push((r, (**v).clone()));
            }
        }
        for b in 0..6 {
            c.lst[b] = s.t0 - s.lst[b];
        }
        c
    }

    fn canon_back(back: &Back, regs: Option<&Vec<bool>>) -> HashMap<Vec<(i64, i64)>, Canon> {
        back_groups(back).into_iter().map(|(hops, snap)| (hops, canon_snap(&snap, regs))).collect()
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u64) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }
    }

    fn wins(g: &mut Rng, t0: i64) -> Vec<Win> {
        (0..g.next(3))
            .map(|_| Win {
                t: t0 - g.next(3) as i64,
                bar: [7, 1][g.next(2) as usize],
                cover: g.next(2) as i64,
                prod: g.next(3) as i32,
                route: g.next(2) as u32,
            })
            .collect()
    }

    fn snap(g: &mut Rng, id: u32) -> Snap {
        let n = 3;
        let t0 = 10 + g.next(2) as i64;
        let mut s = Snap {
            id,
            t0,
            lw: vec![None; n],
            lr: vec![None; n],
            pr: vec![None; n],
            sp: vec![None; n],
            ls: [-1; 6],
            lst: [0; 6],
        };
        for r in 0..n {
            if g.next(2) == 1 {
                s.lw[r] = Some(Slot { ver: 1, w: Rc::new(wins(g, t0)) });
            }
            if g.next(2) == 1 {
                s.lr[r] = Some(Slot { ver: 1, w: Rc::new(wins(g, t0)) });
            }
            if g.next(3) == 1 {
                s.pr[r] = Some(Rc::new(wins(g, t0)));
            }
            if g.next(3) == 1 {
                s.sp[r] = Some(Rc::new(vec![g.next(2) as i32]));
            }
        }
        s.ls[0] = g.next(2) as i64 - 1;
        s.lst[0] = t0 - g.next(2) as i64;
        s
    }

    fn back(g: &mut Rng, ids: &mut u32) -> Back {
        let mut b: Back = HashMap::default();
        let mut last: Option<SnapRef> = None;
        for d in 0..2i64 {
            for k in 0..g.next(3) {
                // one snapshot can ride several edges (one group)
                let sn = match (&last, g.next(3)) {
                    (Some(s), 0) => s.clone(),
                    _ => {
                        *ids += 1;
                        Rc::new(snap(g, *ids))
                    }
                };
                last = Some(sn.clone());
                b.entry(d).or_default().push((sn, (100 + k as i64 + 10 * g.next(2) as i64, d)));
            }
        }
        b
    }

    #[test]
    fn back_equal_is_the_canonical_comparison() {
        let mut g = Rng(7);
        let mut ids = 0u32;
        let (mut same, mut differ) = (0, 0);
        for _ in 0..200_000 {
            let a = back(&mut g, &mut ids);
            let b = back(&mut g, &mut ids);
            for regs in [None, Some(vec![true, false, true]), Some(vec![false, true, false])] {
                let want = canon_back(&a, regs.as_ref()) == canon_back(&b, regs.as_ref());
                assert_eq!(back_equal(&a, &b, regs.as_ref()), want);
                assert!(back_equal(&a, &a, regs.as_ref()));
                if want {
                    same += 1;
                } else {
                    differ += 1;
                }
            }
        }
        // both answers were met often
        assert!(same > 1000 && differ > 1000, "{same} {differ}");
    }
}
