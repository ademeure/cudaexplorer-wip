//! Native twin of `verify_barriers._cfg_walk` (sass-isa/tools/stall/verify_barriers.py),
//! ported line for line: the BFS over (block, frozen state, return stack),
//! `_cfg_sim_block` with `retire`, `_cfg_unsb_push`, `_exit_uniform`,
//! `_shared_store_sync`, the freeze/thaw/widening join, the visit cap, the X3
//! records and emit's de-duplication. Python packs every fact the walk reads
//! into one flat i64 array of sections (`cfgwalk_native.pack`) and turns the
//! records into the same Hazard tuples in the same order; anything the packed
//! data cannot answer returns an error code and Python walks itself.
//! `CFGWALK_PROF=1` prints timings; docs/perf/NATIVE_WALKS.md has the design.
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::Rc;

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

/// Bumped whenever the packed layout or the record format changes
/// (3: CLASS_CHARGE is per block and class), and when an export goes
/// (4: `cfgwalk_src_hash` replaces `cfgwalk_src`).
pub const ABI: u32 = 4;
/// sha256 of the Python reference source this port follows
/// (`verify_barriers._native_ref_sha()`); written by
/// `python3 sass-isa/tools/stall/cfgwalk_native.py --write`.
pub const REF_SHA: &str = include_str!("../REF_SHA");

// Section ids (verify_barriers._NATIVE_SECTIONS).
pub(crate) const S_SCALARS: usize = 0;
pub(crate) const S_ROW_ROOT: usize = 1;
pub(crate) const S_ROW_GRP: usize = 2;
pub(crate) const S_ROW_WRTDB: usize = 3;
pub(crate) const S_ROW_READB: usize = 4;
pub(crate) const S_ROW_WATDB: usize = 5;
pub(crate) const S_ROW_STALL: usize = 6;
pub(crate) const S_ROW_GUARD: usize = 7;
pub(crate) const S_ROW_PW: usize = 8;
pub(crate) const S_ROW_FLAGS: usize = 9;
pub(crate) const S_ROW_OPTOK: usize = 10;
pub(crate) const S_ROW_LANE_A: usize = 11;
pub(crate) const S_ROW_LANE_B: usize = 12;
pub(crate) const S_ROW_DB_SB: usize = 13;
pub(crate) const S_ROW_DB_CNT: usize = 14;
pub(crate) const S_ROW_CALLT: usize = 15;
pub(crate) const S_ROW_SCOPE: usize = 16;
pub(crate) const S_READS_OFF: usize = 17;
pub(crate) const S_READS: usize = 18;
pub(crate) const S_WRITES_OFF: usize = 19;
pub(crate) const S_WRITES: usize = 20;
pub(crate) const S_RREGS_OFF: usize = 21;
pub(crate) const S_RREGS: usize = 22;
pub(crate) const S_XRD_OFF: usize = 23;
pub(crate) const S_XRD: usize = 24;
pub(crate) const S_DBBARE_OFF: usize = 25;
pub(crate) const S_DBBARE: usize = 26;
pub(crate) const S_JT_OFF: usize = 27;
pub(crate) const S_JT: usize = 28;
pub(crate) const S_SCOPE_ROWS_OFF: usize = 29;
pub(crate) const S_SCOPE_ROWS: usize = 30;
pub(crate) const S_SCOPE_READS_OFF: usize = 31;
pub(crate) const S_SCOPE_READS: usize = 32;
pub(crate) const S_SCOPE_EXITS: usize = 33;
pub(crate) const S_REG_FLAGS: usize = 34;
pub(crate) const S_REG_RCLS: usize = 35;
pub(crate) const S_REG_READERS: usize = 36;
pub(crate) const S_WRITERS_OFF: usize = 37;
pub(crate) const S_WRITERS: usize = 38;
pub(crate) const S_GUARD_NEG: usize = 39;
pub(crate) const S_GUARD_FLAGS: usize = 40;
pub(crate) const S_GUARD_PRED: usize = 41;
pub(crate) const S_ROOT_FLAGS: usize = 42;
pub(crate) const S_GRP_WQ: usize = 43;
pub(crate) const S_GRP_RQ: usize = 44;
pub(crate) const S_GRP_FLAGS: usize = 45;
pub(crate) const S_Q_FLAGS: usize = 46;
pub(crate) const S_WAR_FLOOR: usize = 47;
pub(crate) const S_WELIDE: usize = 48;
pub(crate) const S_STARTS: usize = 49;
pub(crate) const S_ENDS: usize = 50;
pub(crate) const S_BLOCK_OF: usize = 51;
pub(crate) const S_EDGES_OFF: usize = 52;
pub(crate) const S_EDGES: usize = 53;
pub(crate) const S_ENTRIES: usize = 54;
pub(crate) const S_CLASS_CHARGE: usize = 55;
pub(crate) const S_ROOT_NAME_OFF: usize = 56;
pub(crate) const S_REG_NAME_OFF: usize = 57;
pub(crate) const NSEC: usize = 58;
pub(crate) const MAGIC: i64 = 0x5642_4346_4757_4b31; // "VBCFGWK1"

// row flag bits
pub(crate) const RF_UNSB_RD: i64 = 1 << 0;
pub(crate) const RF_VL_W: i64 = 1 << 1;
pub(crate) const RF_GRCOV: i64 = 1 << 2;
pub(crate) const RF_XU_RC_READER: i64 = 1 << 3;
pub(crate) const RF_XU_RC_COVERER: i64 = 1 << 4;
pub(crate) const RF_CONVERT_HOLDS: i64 = 1 << 5;
pub(crate) const RF_EXIT: i64 = 1 << 6;
pub(crate) const RF_LANE: i64 = 1 << 7;
pub(crate) const RF_DB_COUNTED: i64 = 1 << 8;
pub(crate) const RF_DB_BARE: i64 = 1 << 9;
// _shared_store_sync: a plain BAR.SYNC that completes the STS holds (the packer asks
// bar_sync_completes_sts: a measured arch and gap)
pub(crate) const RF_SYNC_IMM: i64 = 1 << 10;
// a sync that only marks them: BAR.SYNC.DEFER_BLOCKING, or a plain BAR.SYNC elsewhere
pub(crate) const RF_SYNC_DEFER: i64 = 1 << 11;
pub(crate) const RF_RET: i64 = 1 << 12;
pub(crate) const RF_CALL: i64 = 1 << 13;
pub(crate) const RF_BREAK: i64 = 1 << 14;
pub(crate) const RF_BRXJMX: i64 = 1 << 15;
pub(crate) const RF_UNK_ROWS: i64 = 1 << 16;
pub(crate) const RF_UNK_RETS: i64 = 1 << 17;
pub(crate) const RF_UNK_UNPROVEN: i64 = 1 << 18;
pub(crate) const RF_UNK_BSYNC: i64 = 1 << 19;
pub(crate) const RF_UNK_CALLS: i64 = 1 << 20;
pub(crate) const RF_UNK_ABS_RETURNS: i64 = 1 << 21;
/// WAR_FLOOR_CROSS (BAKED): a read younger than this folds into the held summary
pub(crate) const WAR_FLOOR_MAX: i64 = 6;
pub(crate) const RF_HAS_RW: i64 = 1 << 22;
pub(crate) const RF_JT: i64 = 1 << 23;
pub(crate) const RF_SYNC_LDS: i64 = 1 << 24; // an unguarded LDS: may write a synced STS hold's registers
pub(crate) const RF_HELD_SYNCS: i64 = 1 << 25; // syncs_held_read: held_reader's SYNCS half
pub(crate) const RF_CALL_NORET: i64 = 1 << 26; // a CALL into code that reaches no RET: a jump

// reg flags
pub(crate) const GF_UNIFORM: i64 = 1;
pub(crate) const GF_UR_PREFIX: i64 = 2;
pub(crate) const GF_UNIFORM_DEST: i64 = 4;
// guard flags
pub(crate) const QF_NONEMPTY: i64 = 1;
pub(crate) const QF_NEVER_RUNS: i64 = 2;
pub(crate) const QF_MAY_SKIP: i64 = 4;
pub(crate) const QF_UP_PREFIX: i64 = 8;
// root flags
pub(crate) const OF_USETMAXREG: i64 = 1 << 0;
pub(crate) const OF_STS: i64 = 1 << 1;
pub(crate) const OF_DMMA: i64 = 1 << 2;
pub(crate) const OF_OWSB_XU: i64 = 1 << 3;
pub(crate) const OF_OWSB_GMEM_W: i64 = 1 << 4;
pub(crate) const OF_SYNCS: i64 = 1 << 5;
pub(crate) const OF_F64CW: i64 = 1 << 6;
pub(crate) const OF_FIXED_LAT: i64 = 1 << 7;
pub(crate) const OF_CA_ROOT_SAME: i64 = 1 << 8;
pub(crate) const OF_CA_WROOT: i64 = 1 << 9;
pub(crate) const OF_CA_RTOKEN: i64 = 1 << 10;
// grp flags
pub(crate) const PF_XU: i64 = 1;
pub(crate) const PF_DMMA: i64 = 2;
pub(crate) const PF_FLOORS_NA: i64 = 4;
// queue flags
pub(crate) const KF_COVER_W_OK: i64 = 1;
pub(crate) const KF_WAW_SAMEPIPE_OK: i64 = 2;
pub(crate) const KF_WAR_SAMEPIPE_OK: i64 = 4;
pub(crate) const KF_COVER_R_OK: i64 = 8;
pub(crate) const KF_CA_WQ: i64 = 16;

pub(crate) const W: u8 = 1; // kind "W"; "R" = 0 ("R" < "W" as strings)
pub(crate) const RET_LOST: i64 = -1; // _CFG_RET_LOST
pub(crate) const RET_NONE: i64 = -2; // a None return point (a CALL with no fall-through)
pub(crate) const NO_FLOOR: i64 = i64::MIN;

pub(crate) const RCLS: [&str; 5] = ["UR", "UP", "P", "B", "R"];


mod bfs;
mod ffi;
mod input;
mod sim;
mod state;

pub use bfs::run;
pub use ffi::{cfgwalk_abi, cfgwalk_free, cfgwalk_ref_sha, cfgwalk_run, cfgwalk_src_hash};
pub use input::Refusal;
pub use sim::Rec;

#[cfg(test)]
mod tests {
    use super::state::*;
    use super::*;

    fn ev(kind: u8, pos: u32, age: i64, regs: u32, seq: i64) -> Ev {
        let mut e = Ev::new(kind, 0, pos, 1, 2, regs, 0, seq);
        e.age = age;
        e
    }

    /// The freeze dedup keeps the LATEST of two equal sib-free events, and
    /// the order names the kept one (_cfg_freeze).
    #[test]
    fn freeze_keeps_the_latest_duplicate() {
        let ar = vec![ev(W, 3, 5, 1, 0), ev(W, 1, 5, 2, 1), ev(W, 3, 5, 1, 2)];
        let mut pend: [Vec<usize>; 7] = Default::default();
        pend[0] = vec![0, 1, 2];
        let st = freeze(&ar, &pend, 1, 0, 16);
        assert_eq!(st.lens[0], 2);
        assert_eq!(st.reps.iter().map(|r| r.pos).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!(st.order, vec![(0, 0), (0, 1)]);
    }

    /// The edge charge caps at the age cap; thaw rebuilds every field and
    /// ranks seq by the frozen order.
    #[test]
    fn freeze_caps_and_thaw_restores() {
        let mut ar = vec![ev(W, 4, 12, 1, 7), ev(0, 4, 3, 2, 5)];
        ar[0].sib = 1;
        ar[1].sib = 0;
        ar[1].cov = true;
        let mut pend: [Vec<usize>; 7] = Default::default();
        pend[2] = vec![0];
        pend[6] = vec![1];
        let st = freeze(&ar, &pend, 4, 10, 16);
        assert_eq!(st.reps[0].age, 16);
        assert_eq!(st.reps[1].age, 13);
        assert_eq!(st.reps[0].sib, Some((6, 0)));
        let mut out = Vec::new();
        let mut p2: [Vec<usize>; 7] = Default::default();
        let n = thaw(&st, &mut out, &mut p2);
        assert_eq!(n, 2);
        assert_eq!(p2[2].len() + p2[6].len(), 2);
        let w = &out[p2[2][0]];
        let r = &out[p2[6][0]];
        assert_eq!((w.seq, r.seq), (1, 0)); // seq 5 < 7
        assert_eq!(w.sib as usize, p2[6][0]);
        assert!(r.cov && r.b == 6);
    }

    /// The join orders by (pos, kind), equal keys first seen first, and
    /// re-adding a state changes nothing (_CfgJoinAcc).
    #[test]
    fn join_order_and_idempotence() {
        let rep = |pos: u32, regs: u32| Rep {
            kind: W,
            pos,
            age: 3,
            root: 1,
            grp: 2,
            regs,
            guard: 0,
            flags: 0,
            sib: None,
        };
        let s1 = State { h: 0, ever: 1, lens: [1, 0, 0, 0, 0, 0, 0], reps: vec![rep(3, 9)], order: vec![(0, 0)] }.seal();
        let s2 = State { h: 0, ever: 1, lens: [2, 0, 0, 0, 0, 0, 0], reps: vec![rep(3, 8), rep(1, 9)], order: vec![(0, 0), (0, 1)] }.seal();
        let mut acc = JoinAcc::new();
        assert!(acc.add(0, &s1));
        assert!(acc.add(1, &s2));
        assert!(!acc.add(1, &s2));
        let j = acc.state();
        assert_eq!(j.reps.iter().map(|r| (r.pos, r.regs)).collect::<Vec<_>>(), vec![(1, 9), (3, 9), (3, 8)]);
        assert!(j.reps.iter().all(|r| r.flags & FL_TAINT != 0));
    }
}
