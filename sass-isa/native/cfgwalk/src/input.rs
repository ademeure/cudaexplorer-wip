use crate::*;

/// Why a call refused (Python runs its own walk).
#[derive(Debug)]
pub struct Refusal(pub String);

pub(crate) struct Input<'a> {
    pub(crate) sec: Vec<&'a [i64]>,
    pub(crate) names: &'a [u8],
}

impl<'a> Input<'a> {
    pub(crate) fn parse(raw: &'a [i64], names: &'a [u8]) -> Result<Self, Refusal> {
        if raw.len() < 2 + 2 * NSEC || raw[0] != MAGIC || raw[1] as usize != NSEC {
            return Err(Refusal("bad header".into()));
        }
        let mut sec = Vec::with_capacity(NSEC);
        for k in 0..NSEC {
            let off = raw[2 + 2 * k] as usize;
            let len = raw[3 + 2 * k] as usize;
            if off + len > raw.len() {
                return Err(Refusal(format!("section {k} out of range")));
            }
            sec.push(&raw[off..off + len]);
        }
        Ok(Input { sec, names })
    }
}

/// A CSR list: `off` has n+1 entries into `data`.
#[derive(Clone, Copy)]
pub(crate) struct Csr<'a> {
    pub(crate) off: &'a [i64],
    pub(crate) data: &'a [i64],
}

impl<'a> Csr<'a> {
    pub(crate) fn get(&self, k: usize) -> &'a [i64] {
        &self.data[self.off[k] as usize..self.off[k + 1] as usize]
    }
}

pub(crate) struct Ctx<'a> {
    pub(crate) strict: bool,
    pub(crate) fp64_war: bool,
    pub(crate) xu_rw: bool,
    pub(crate) xu_bit: bool,
    pub(crate) dle: bool,
    pub(crate) uexit: bool,
    pub(crate) war_floors: bool,
    pub(crate) info: bool,
    pub(crate) age_cap: i64,
    pub(crate) join_after: i64,
    pub(crate) max_visits: i64,
    pub(crate) call_depth: i64,
    pub(crate) unsb_cap: usize,
    pub(crate) unsb_read_disjoint_keep: bool,
    pub(crate) xu_ent_exists: bool,
    pub(crate) xu_ent_readers_none: bool,
    pub(crate) unk_closed: bool,
    pub(crate) hidden_ur: bool,
    pub(crate) exits_any: bool,
    pub(crate) n_roots: usize,
    pub(crate) ovf: u32,
    pub(crate) ovfh: u32, // the summary that folded a held read (UNSB_OVERFLOW_HELD_ROOT)
    pub(crate) empty_guard: u32,
    pub(crate) cls_call: i64,
    pub(crate) cls_brft: i64,
    pub(crate) cls_jt: i64,
    pub(crate) cls_br: i64,
    pub(crate) cls_ft: i64,
    pub(crate) row_root: &'a [i64],
    pub(crate) row_grp: &'a [i64],
    pub(crate) row_wrtdb: &'a [i64],
    pub(crate) row_readb: &'a [i64],
    pub(crate) row_watdb: &'a [i64],
    pub(crate) row_stall: &'a [i64],
    pub(crate) row_guard: &'a [i64],
    pub(crate) row_pw: &'a [i64],
    pub(crate) row_flags: &'a [i64],
    pub(crate) row_optok: &'a [i64],
    pub(crate) row_lane_a: &'a [i64],
    pub(crate) row_lane_b: &'a [i64],
    pub(crate) row_db_sb: &'a [i64],
    pub(crate) row_db_cnt: &'a [i64],
    pub(crate) row_callt: &'a [i64],
    pub(crate) row_scope: &'a [i64],
    pub(crate) reads: Csr<'a>,
    pub(crate) writes: Csr<'a>,
    pub(crate) rregs: Csr<'a>,
    pub(crate) xrd: Csr<'a>,
    pub(crate) dbbare: Csr<'a>,
    pub(crate) jt: Csr<'a>,
    pub(crate) scope_rows: Vec<HashSet<i64>>,
    pub(crate) scope_reads: Vec<HashSet<i64>>,
    pub(crate) scope_exits: &'a [i64],
    pub(crate) reg_flags: &'a [i64],
    pub(crate) reg_rcls: &'a [i64],
    pub(crate) reg_readers: &'a [i64],
    pub(crate) writers: Csr<'a>,
    pub(crate) guard_neg: &'a [i64],
    pub(crate) guard_flags: &'a [i64],
    pub(crate) guard_pred: &'a [i64],
    pub(crate) root_flags: &'a [i64],
    pub(crate) grp_wq: &'a [i64],
    pub(crate) grp_rq: &'a [i64],
    pub(crate) grp_flags: &'a [i64],
    pub(crate) q_flags: &'a [i64],
    pub(crate) war_floor: &'a [i64],
    pub(crate) welide: HashMap<(i64, i64), i64>,
    pub(crate) starts: &'a [i64],
    pub(crate) ends: &'a [i64],
    pub(crate) block_of: &'a [i64],
    pub(crate) edges: Csr<'a>, // pairs (v, cls)
    pub(crate) entries: &'a [i64],
    /// the edge charge per block and class, block-major (the
    /// silicon bound past the block's branch row stall, packed by
    /// verify_barriers.cfg_edge_charge)
    pub(crate) class_charge: &'a [i64],
    pub(crate) n_classes: usize,
    pub(crate) root_name_off: &'a [i64],
    pub(crate) names: &'a [u8],
}

impl<'a> Ctx<'a> {
    pub(crate) fn new(inp: &Input<'a>) -> Result<Self, Refusal> {
        let s = inp.sec[S_SCALARS];
        if s.len() < 35 {
            return Err(Refusal("short scalars".into()));
        }
        if s[1] < 0 || s[33] < 0 || inp.sec[S_CLASS_CHARGE].len() != (s[1] as usize) * (s[33] as usize) {
            return Err(Refusal("class charge is not blocks x classes".into()));
        }
        let csr = |o: usize, d: usize| Csr { off: inp.sec[o], data: inp.sec[d] };
        let n_scopes = inp.sec[S_SCOPE_EXITS].len();
        let sr = csr(S_SCOPE_ROWS_OFF, S_SCOPE_ROWS);
        let sd = csr(S_SCOPE_READS_OFF, S_SCOPE_READS);
        let scope_rows = (0..n_scopes).map(|k| sr.get(k).iter().copied().collect()).collect();
        let scope_reads = (0..n_scopes).map(|k| sd.get(k).iter().copied().collect()).collect();
        let mut welide = HashMap::default();
        for t in inp.sec[S_WELIDE].chunks(3) {
            welide.insert((t[0], t[1]), t[2]);
        }
        Ok(Ctx {
            strict: s[2] != 0,
            fp64_war: s[3] != 0,
            xu_rw: s[4] != 0,
            xu_bit: s[5] != 0,
            dle: s[6] != 0,
            uexit: s[7] != 0,
            war_floors: s[8] != 0,
            info: s[9] != 0,
            age_cap: s[10],
            join_after: s[11],
            max_visits: s[12],
            call_depth: s[13],
            unsb_cap: s[14] as usize,
            unsb_read_disjoint_keep: s[15] != 0,
            xu_ent_exists: s[16] != 0,
            xu_ent_readers_none: s[17] != 0,
            unk_closed: s[18] != 0,
            hidden_ur: s[19] != 0,
            exits_any: s[20] != 0,
            n_roots: s[23] as usize,
            ovf: s[26] as u32,
            ovfh: s[34] as u32,
            empty_guard: s[27] as u32,
            cls_call: s[28],
            cls_brft: s[29],
            cls_jt: s[30],
            cls_br: s[31],
            cls_ft: s[32],
            row_root: inp.sec[S_ROW_ROOT],
            row_grp: inp.sec[S_ROW_GRP],
            row_wrtdb: inp.sec[S_ROW_WRTDB],
            row_readb: inp.sec[S_ROW_READB],
            row_watdb: inp.sec[S_ROW_WATDB],
            row_stall: inp.sec[S_ROW_STALL],
            row_guard: inp.sec[S_ROW_GUARD],
            row_pw: inp.sec[S_ROW_PW],
            row_flags: inp.sec[S_ROW_FLAGS],
            row_optok: inp.sec[S_ROW_OPTOK],
            row_lane_a: inp.sec[S_ROW_LANE_A],
            row_lane_b: inp.sec[S_ROW_LANE_B],
            row_db_sb: inp.sec[S_ROW_DB_SB],
            row_db_cnt: inp.sec[S_ROW_DB_CNT],
            row_callt: inp.sec[S_ROW_CALLT],
            row_scope: inp.sec[S_ROW_SCOPE],
            reads: csr(S_READS_OFF, S_READS),
            writes: csr(S_WRITES_OFF, S_WRITES),
            rregs: csr(S_RREGS_OFF, S_RREGS),
            xrd: csr(S_XRD_OFF, S_XRD),
            dbbare: csr(S_DBBARE_OFF, S_DBBARE),
            jt: csr(S_JT_OFF, S_JT),
            scope_rows,
            scope_reads,
            scope_exits: inp.sec[S_SCOPE_EXITS],
            reg_flags: inp.sec[S_REG_FLAGS],
            reg_rcls: inp.sec[S_REG_RCLS],
            reg_readers: inp.sec[S_REG_READERS],
            writers: csr(S_WRITERS_OFF, S_WRITERS),
            guard_neg: inp.sec[S_GUARD_NEG],
            guard_flags: inp.sec[S_GUARD_FLAGS],
            guard_pred: inp.sec[S_GUARD_PRED],
            root_flags: inp.sec[S_ROOT_FLAGS],
            grp_wq: inp.sec[S_GRP_WQ],
            grp_rq: inp.sec[S_GRP_RQ],
            grp_flags: inp.sec[S_GRP_FLAGS],
            q_flags: inp.sec[S_Q_FLAGS],
            war_floor: inp.sec[S_WAR_FLOOR],
            welide,
            starts: inp.sec[S_STARTS],
            ends: inp.sec[S_ENDS],
            block_of: inp.sec[S_BLOCK_OF],
            edges: csr(S_EDGES_OFF, S_EDGES),
            entries: inp.sec[S_ENTRIES],
            class_charge: inp.sec[S_CLASS_CHARGE],
            n_classes: s[33] as usize,
            root_name_off: inp.sec[S_ROOT_NAME_OFF],
            names: inp.names,
        })
    }

    pub(crate) fn rf(&self, i: usize, f: i64) -> bool {
        self.row_flags[i] & f != 0
    }
    pub(crate) fn root_f(&self, r: u32, f: i64) -> bool {
        self.root_flags[r as usize] & f != 0
    }
    pub(crate) fn guard_f(&self, g: u32, f: i64) -> bool {
        self.guard_flags[g as usize] & f != 0
    }
    pub(crate) fn reg_f(&self, x: u32, f: i64) -> bool {
        self.reg_flags[x as usize] & f != 0
    }
    pub(crate) fn wq(&self, grp: u32) -> i64 {
        self.grp_wq[grp as usize]
    }
    pub(crate) fn rq(&self, grp: u32) -> i64 {
        self.grp_rq[grp as usize]
    }
    pub(crate) fn q_f(&self, q: i64, f: i64) -> bool {
        self.q_flags[q as usize] & f != 0
    }
    pub(crate) fn grp_f(&self, g: u32, f: i64) -> bool {
        self.grp_flags[g as usize] & f != 0
    }
    pub(crate) fn root_name(&self, r: u32) -> &str {
        let a = self.root_name_off[r as usize] as usize;
        let b = self.root_name_off[r as usize + 1] as usize;
        std::str::from_utf8(&self.names[a..b]).unwrap_or("")
    }
    pub(crate) fn rcls(&self, x: u32) -> &'static str {
        RCLS[self.reg_rcls[x as usize] as usize]
    }
    /// gdj(a, b): both guarded, and one is the other's negation
    pub(crate) fn gdj(&self, a: u32, b: u32) -> bool {
        self.guard_f(a, QF_NONEMPTY)
            && self.guard_f(b, QF_NONEMPTY)
            && (self.guard_neg[b as usize] == a as i64 || self.guard_neg[a as usize] == b as i64)
    }
    pub(crate) fn any_uniform(&self, regs: &[u32]) -> bool {
        regs.iter().any(|&x| self.reg_f(x, GF_UNIFORM))
    }
    pub(crate) fn gdj_on(&self, a: u32, b: u32, regs: &[u32]) -> bool {
        if !self.gdj(a, b) {
            return false;
        }
        if self.any_uniform(regs) {
            return self.guard_f(a, QF_UP_PREFIX);
        }
        true
    }
    pub(crate) fn hit_reg(&self, a: u32, b: u32, regs: &[u32]) -> u32 {
        if self.gdj(a, b) && !self.gdj_on(a, b, regs) {
            return regs
                .iter()
                .copied()
                .find(|&x| self.reg_f(x, GF_UNIFORM))
                .unwrap_or(regs[0]);
        }
        regs[0]
    }
    pub(crate) fn lane_disjoint(&self, p: usize, q: usize) -> bool {
        if !self.rf(p, RF_LANE) || !self.rf(q, RF_LANE) {
            return false;
        }
        let (a1, b1) = (self.row_lane_a[p], self.row_lane_b[p]);
        let (a2, b2) = (self.row_lane_a[q], self.row_lane_b[q]);
        b1 < a2 || b2 < a1
    }
    pub(crate) fn f64cw(&self, root: u32, pos: usize) -> bool {
        self.root_f(root, OF_F64CW) && self.rf(pos, RF_CONVERT_HOLDS)
    }
    pub(crate) fn src_hold(&self, root: u32, pos: usize) -> bool {
        self.fp64_war && (self.root_f(root, OF_DMMA) || self.f64cw(root, pos))
    }
    /// either overflow summary (UNSB_OVERFLOW_ROOTS)
    pub(crate) fn is_ovf(&self, root: u32) -> bool {
        root == self.ovf || root == self.ovfh
    }
    /// held_reader: a reader with no measured read time (src_hold, the hold on a SYNCS
    /// root whose completion token ends it, or the overflow summary that folded one of those)
    pub(crate) fn held(&self, root: u32, pos: usize) -> bool {
        root == self.ovfh
            || self.src_hold(root, pos)
            || (self.root_f(root, OF_SYNCS) && self.rf(pos, RF_HELD_SYNCS))
    }
    pub(crate) fn owsb_hold(&self, grp: u32, root: u32, pos: usize) -> bool {
        self.fp64_war && (self.grp_f(grp, PF_DMMA) || self.f64cw(root, pos))
    }
    pub(crate) fn war_floor(&self, root: u32, other: u32) -> Result<i64, Refusal> {
        let v = self.war_floor[root as usize * self.n_roots + other as usize];
        if v == NO_FLOOR {
            return Err(Refusal(format!("no war_floor for ({root}, {other})")));
        }
        Ok(v)
    }
    pub(crate) fn war_elided(&self, reader_root: u32, ow_root: u32, sp: i64, hold: bool) -> bool {
        if self.welide.is_empty() || hold {
            return false;
        }
        match self.welide.get(&(reader_root as i64, ow_root as i64)) {
            Some(&d) => sp >= d,
            None => false,
        }
    }
}

