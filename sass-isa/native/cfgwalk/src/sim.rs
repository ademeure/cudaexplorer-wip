use crate::input::*;
use crate::state::*;
use crate::*;

pub struct Rec {
    pub(crate) rule: &'static str,
    pub(crate) kind: &'static str,
    pub(crate) i: i64,
    pub(crate) j: i64,
    pub(crate) reg: i64, // -1: ""
    pub(crate) bar: i64,
    pub(crate) sp: i64,
    pub(crate) haz: bool,
    pub(crate) note: String,
}

pub(crate) struct Out {
    pub(crate) recs: Vec<Rec>,
    pub(crate) seen: HashMap<(&'static str, &'static str, i64, i64, i64, i64), usize>,
    pub(crate) info: bool,
}

impl Out {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit(&mut self, rule: &'static str, kind: &'static str, i: i64, j: i64, reg: i64, bar: i64, sp: i64, blk: bool, note: String) {
        if !blk && !self.info {
            return;
        }
        let key = (rule, kind, i, j, reg, bar);
        if let Some(&k) = self.seen.get(&key) {
            // KNOWN_DEFECTS D114: a later path's HAZ replaces an INFO record
            if blk && !self.recs[k].haz {
                self.recs[k] = Rec { rule, kind, i, j, reg, bar, sp, haz: true, note };
            }
            return;
        }
        self.seen.insert(key, self.recs.len());
        self.recs.push(Rec { rule, kind, i, j, reg, bar, sp, haz: blk, note });
    }
}

pub(crate) struct Sim<'c, 'a> {
    pub(crate) c: &'c Ctx<'a>,
    pub(crate) regs: &'c mut Regs,
    pub(crate) out: &'c mut Out,
    pub(crate) ar: Vec<Ev>,
    pub(crate) pend: [Vec<usize>; 7],
    pub(crate) rd: Vec<bool>,
    pub(crate) wr: Vec<bool>,
    pub(crate) buf: Vec<u32>,
    // per block visit: `_cfg_retire`'s cover windows (key -> the seq the next retire
    // starts from), `_Touchable` (per register, the unused pending [read, write] events
    // naming it; `live_regs` the buckets to clear), `_sts_hold`'s lists, and the events
    // under the age cap
    pub(crate) marked: HashMap<(u8, i64, i64), i64>,
    pub(crate) live: [Vec<Vec<usize>>; 2],
    pub(crate) live_regs: Vec<(usize, usize)>,
    pub(crate) holds: [Vec<usize>; 3],
    pub(crate) young: Vec<usize>,
}

impl<'c, 'a> Sim<'c, 'a> {
    pub(crate) fn completes_after(&self, f: usize, e: usize) -> bool {
        let c = self.c;
        let (f, e) = (&self.ar[f], &self.ar[e]);
        if c.guard_f(f.guard, QF_NEVER_RUNS) {
            return false;
        }
        if e.kind == W {
            if f.kind != W {
                return false;
            }
            let wq = c.wq(e.grp);
            let fwq = c.wq(f.grp);
            if fwq == wq && c.q_f(wq, KF_CA_WQ) {
                return true;
            }
            if e.root == f.root && fwq == wq && c.root_f(e.root, OF_CA_ROOT_SAME) {
                return true;
            }
            return c.root_f(e.root, OF_CA_WROOT) && c.root_f(f.root, OF_CA_WROOT);
        }
        if c.root_f(e.root, OF_CA_RTOKEN) {
            return f.kind != W && f.root == e.root && !c.guard_f(f.guard, QF_NONEMPTY) && !c.guard_f(e.guard, QF_NONEMPTY);
        }
        false
    }

    pub(crate) fn counted_drain(&self, evs: &[usize], cnt: i64) -> Vec<bool> {
        if cnt <= 0 {
            return vec![true; evs.len()];
        }
        let mut out = Vec::with_capacity(evs.len());
        for k in 0..evs.len() {
            let mut n = 0i64;
            for j in k + 1..evs.len() {
                if !self.completes_after(evs[j], evs[k]) {
                    continue;
                }
                n += 1;
                if n >= cnt {
                    break;
                }
            }
            out.push(n >= cnt);
        }
        out
    }

    pub(crate) fn xu_reader(&self, x: usize) -> bool {
        let e = &self.ar[x];
        self.c.grp_f(e.grp, PF_XU) && !self.c.src_hold(e.root, e.pos as usize)
    }

    pub(crate) fn xu_rcovered(&self, x: usize) -> bool {
        let e = &self.ar[x];
        if self.c.is_ovf(e.root) && !(self.c.xu_ent_exists && self.c.xu_ent_readers_none) {
            return false;
        }
        self.xu_reader(x) && self.c.rf(e.pos as usize, RF_XU_RC_READER)
    }

    /// `_cfg_seq`: the seq an event sorts by in its pend list (a read queued just before
    /// its own write takes the write's).
    pub(crate) fn cfg_seq(&self, x: usize) -> i64 {
        let e = &self.ar[x];
        if e.kind != W && e.sib >= 0 && self.ar[e.sib as usize].b == e.b {
            self.ar[e.sib as usize].seq
        } else {
            e.seq
        }
    }

    /// `_cfg_unmarked`: the pending scoreboarded events older than `seq` in the window the
    /// cover `key` has not marked this visit.
    pub(crate) fn unmarked(&mut self, key: (u8, i64, i64), seq: i64) -> Vec<usize> {
        let lo = *self.marked.get(&key).unwrap_or(&-1);
        self.marked.insert(key, lo.max(seq - 1));
        let mut out = Vec::new();
        for b in 0..6 {
            let lst = &self.pend[b];
            let a = lst.partition_point(|&x| self.cfg_seq(x) < lo);
            let z = lst.partition_point(|&x| self.cfg_seq(x) < seq);
            if a < z {
                out.extend_from_slice(&lst[a..z]);
            }
        }
        out
    }

    /// `_Touchable.add`: an unused event under each register it names.
    pub(crate) fn live_add(&mut self, e: usize) {
        if self.ar[e].fu {
            return;
        }
        let k = (self.ar[e].kind == W) as usize;
        for &x in self.regs.get(self.ar[e].regs) {
            let bucket = &mut self.live[k][x as usize];
            if bucket.is_empty() {
                self.live_regs.push((k, x as usize));
            }
            bucket.push(e);
        }
    }

    /// `_Touchable.hits`: the unused events row `i` touches (a write event by any of its
    /// registers, a read event by a written one), in pend-list order; stale entries (used,
    /// narrowed off the register, retired) are pruned.
    pub(crate) fn hits(&mut self, i: usize) -> Vec<usize> {
        let c = self.c;
        let mut got: Vec<usize> = Vec::new();
        for (k, regs) in [(1usize, c.reads.get(i)), (1, c.writes.get(i)), (0, c.writes.get(i))] {
            for &x in regs {
                let mut bucket = std::mem::take(&mut self.live[k][x as usize]);
                bucket.retain(|&e| {
                    let ev = &self.ar[e];
                    !ev.gone && !ev.fu && self.regs.get(ev.regs).contains(&(x as u32))
                });
                got.extend_from_slice(&bucket);
                self.live[k][x as usize] = bucket;
            }
        }
        got.sort_unstable_by_key(|&e| (self.ar[e].b, self.cfg_seq(e), self.ar[e].kind == W));
        got.dedup();
        got
    }

    /// `_sts_hold`: file an STS read event by what a CTA sync can still change.
    pub(crate) fn sts_hold(&mut self, e: usize) {
        let ev = &self.ar[e];
        if ev.kind != W && self.c.root_f(ev.root, OF_STS) && !(ev.fu && ev.sync) {
            let k = if ev.fu { 1 } else if ev.sync { 2 } else { 0 };
            self.holds[k].push(e);
        }
    }

    pub(crate) fn retire(&mut self, ev: usize, full: bool, bit: bool, le: bool) {
        let c = self.c;
        self.ar[ev].gone = true;
        let counted = le && !full;
        if self.ar[ev].kind == W {
            let s = self.ar[ev].sib;
            if s >= 0 {
                let s = s as usize;
                self.ar[s].sibw = true;
                self.ar[s].sib = -1;
                self.ar[ev].sib = -1;
            }
            let pos = self.ar[ev].pos;
            if self.pend[6].iter().any(|&u| self.ar[u].kind != W && self.ar[u].pos == pos)
                && !self.pend[..6].iter().flatten().any(|&x| self.ar[x].kind == W && self.ar[x].pos == pos)
            {
                let ar = &self.ar;
                self.pend[6].retain(|&u| ar[u].kind == W || ar[u].pos != pos || c.is_ovf(ar[u].root));
            }
            let wq = c.wq(self.ar[ev].grp);
            let (taint, guard, seq) = (self.ar[ev].taint, self.ar[ev].guard, self.ar[ev].seq);
            if counted && !taint && !c.guard_f(guard, QF_NEVER_RUNS) {
                // completes_after reads ev's group and root only
                let key = (b'C', self.ar[ev].grp as i64, self.ar[ev].root as i64);
                for x in self.unmarked(key, seq) {
                    let e = &self.ar[x];
                    if x != ev && e.kind == W && !e.taint && !c.is_ovf(e.root) && e.seq < seq && self.completes_after(ev, x) {
                        self.ar[x].cov = true;
                    }
                }
                let keep: Vec<usize> = self.pend[6]
                    .iter()
                    .copied()
                    .filter(|&u| {
                        let e = &self.ar[u];
                        e.kind != W || e.seq > seq || e.taint || c.is_ovf(e.root) || !self.completes_after(ev, u)
                    })
                    .collect();
                self.pend[6] = keep;
            }
            if c.q_f(wq, KF_COVER_W_OK) && !taint && !counted && !(c.strict && c.guard_f(guard, QF_NEVER_RUNS)) {
                for x in self.unmarked((b'W', wq, 0), seq) {
                    if x != ev && self.ar[x].kind == W && self.ar[x].seq < seq && c.wq(self.ar[x].grp) == wq {
                        self.ar[x].cov = true;
                    }
                }
                let ar = &self.ar;
                self.pend[6].retain(|&u| ar[u].kind != W || ar[u].seq > seq || c.wq(ar[u].grp) != wq);
            }
            if c.strict
                && full
                && c.grp_f(self.ar[ev].grp, PF_XU)
                && !taint
                && (bit || !c.xu_bit || (le && c.dle))
                && !c.guard_f(guard, QF_NEVER_RUNS)
            {
                let cov_ok = c.xu_rw && c.rf(self.ar[ev].pos as usize, RF_XU_RC_COVERER);
                let mut covs = Vec::new();
                let mut xcus = Vec::new();
                let mut evs = self.unmarked((b'X', cov_ok as i64, 0), seq);
                evs.extend_from_slice(&self.pend[6]);
                for x in evs {
                    if self.ar[x].kind != W && self.ar[x].seq < seq && self.xu_reader(x) {
                        if cov_ok && self.xu_rcovered(x) {
                            covs.push(x);
                        } else {
                            xcus.push(x);
                        }
                    }
                }
                for x in covs {
                    self.ar[x].cov = true;
                }
                for x in xcus {
                    self.ar[x].xcu = true;
                }
                if cov_ok {
                    let keep: Vec<usize> = self.pend[6]
                        .iter()
                        .copied()
                        .filter(|&u| self.ar[u].kind == W || self.ar[u].seq > seq || !self.xu_rcovered(u))
                        .collect();
                    self.pend[6] = keep;
                }
            }
        } else if self.ar[ev].sib >= 0 {
            let s = self.ar[ev].sib as usize;
            self.ar[s].sib = -1;
            self.ar[ev].sib = -1;
        }
        let rq = c.rq(self.ar[ev].grp);
        let (taint, guard, seq, kind, pos) =
            (self.ar[ev].taint, self.ar[ev].guard, self.ar[ev].seq, self.ar[ev].kind, self.ar[ev].pos as usize);
        let g_only = c.strict && c.guard_f(guard, QF_NONEMPTY);
        if c.q_f(rq, KF_COVER_R_OK)
            && !taint
            && !counted
            && !(g_only
                && !(full && bit && kind != W && !c.guard_f(guard, QF_NEVER_RUNS) && c.rf(pos, RF_GRCOV)))
        {
            for x in self.unmarked((b'R', rq, g_only as i64), seq) {
                let e = &self.ar[x];
                if x != ev && e.kind != W && e.seq < seq && c.rq(e.grp) == rq && (!g_only || c.rf(e.pos as usize, RF_GRCOV)) {
                    self.ar[x].cov = true;
                }
            }
            let ar = &self.ar;
            self.pend[6].retain(|&u| {
                let e = &ar[u];
                e.kind == W || e.seq > seq || c.rq(e.grp) != rq || (g_only && !c.rf(e.pos as usize, RF_GRCOV))
            });
        }
    }

    pub(crate) fn unsb_push(&mut self, u: usize, by_wq: bool) -> Result<(), Refusal> {
        let c = self.c;
        let q = |g: u32| if by_wq { c.wq(g) } else { c.rq(g) };
        let (uk, ug) = (self.ar[u].kind, self.ar[u].grp);
        let ql: Vec<usize> = self.pend[6]
            .iter()
            .copied()
            .filter(|&x| self.ar[x].kind == uk && q(self.ar[x].grp) == q(ug))
            .collect();
        if ql.len() >= c.unsb_cap {
            let old0 = ql.iter().copied().find(|&x| !c.is_ovf(self.ar[x].root));
            let (summ, old) = if let Some(old) = old0 {
            // a held read, or one younger than every WAR floor, folds into the held summary
            // (D180)
            let (ok, oroot, opos, oage) = (self.ar[old].kind, self.ar[old].root, self.ar[old].pos as usize, self.ar[old].age);
            let want = if ok != W && (oage < WAR_FLOOR_MAX || c.held(oroot, opos)) { c.ovfh } else { c.ovf };
            let summ0 = ql.iter().copied().find(|&x| self.ar[x].root == want);
            let summ = match summ0 {
                None => {
                    let o = &self.ar[old];
                    let mut s = Ev::new(o.kind, 6, o.pos, want, o.grp, 0, c.empty_guard, o.seq);
                    s.age = o.age;
                    s.taint = true;
                    self.ar.push(s);
                    let s = self.ar.len() - 1;
                    let k = self
                        .pend[6]
                        .iter()
                        .position(|&x| x == old)
                        .ok_or_else(|| Refusal("bound: UNSB_CAP queue entry missing".into()))?;
                    self.pend[6][k] = s;
                    s
                }
                Some(s) => {
                    let k = self
                        .pend[6]
                        .iter()
                        .position(|&x| x == old)
                        .ok_or_else(|| Refusal("bound: UNSB_CAP queue entry missing".into()))?;
                    self.pend[6].remove(k);
                    s
                }
            };
            (summ, old)
            } else {
                // only summaries are queued (a widened join keeps distinct ones): the first
                // takes in the second, held if either is (Python raises below 2)
                if ql.len() < 2 {
                    return Err(Refusal("bound: UNSB_CAP leaves no event to fold".into()));
                }
                let (a, b) = (ql[0], ql[1]);
                if self.ar[b].root == c.ovfh {
                    self.ar[a].root = c.ovfh;
                }
                let k = self
                    .pend[6]
                    .iter()
                    .position(|&x| x == b)
                    .ok_or_else(|| Refusal("bound: UNSB_CAP summary entry missing".into()))?;
                self.pend[6].remove(k);
                (a, b)
            };
            let mut set: Vec<u32> = self.regs.get(self.ar[summ].regs).to_vec();
            set.extend_from_slice(self.regs.get(self.ar[old].regs));
            set.sort_unstable(); // register ids are numbered in name order
            set.dedup();
            let rid = self.regs.intern(set);
            let (op, oa, os) = (self.ar[old].pos, self.ar[old].age, self.ar[old].seq);
            let s = &mut self.ar[summ];
            s.regs = rid;
            s.pos = s.pos.max(op);
            s.age = s.age.min(oa);
            s.seq = s.seq.max(os);
        }
        self.pend[6].push(u);
        Ok(())
    }

    pub(crate) fn any_in(&self, regs: &[u32], set: &[bool]) -> bool {
        regs.iter().any(|&x| set[x as usize])
    }

    /// One block (`_cfg_sim_block`).  Returns the new `ever`, `nseq`.
    pub(crate) fn block(&mut self, mut ever: u32, mut nseq: i64, s: usize, e_end: usize) -> Result<(u32, i64), Refusal> {
        let c = self.c;
        self.marked.clear();
        for (k, x) in std::mem::take(&mut self.live_regs) {
            self.live[k][x].clear();
        }
        self.holds = Default::default();
        self.young.clear();
        for b in 0..7 {
            for k in 0..self.pend[b].len() {
                let e = self.pend[b][k];
                self.sts_hold(e);
                if b < 6 {
                    self.live_add(e);
                    if self.ar[e].age != c.age_cap {
                        self.young.push(e);
                    }
                }
            }
        }
        for i in s..e_end {
            let root = c.row_root[i] as u32;
            let grp = c.row_grp[i] as u32;
            let (w, r, wat) = (c.row_wrtdb[i], c.row_readb[i], c.row_watdb[i]);
            let g2 = c.row_guard[i] as u32;
            for &x in c.reads.get(i) {
                self.rd[x as usize] = true;
            }
            for &x in c.writes.get(i) {
                self.wr[x as usize] = true;
            }
            let res = self.row(i, root, grp, w, r, wat, g2, &mut ever, &mut nseq);
            for &x in c.reads.get(i) {
                self.rd[x as usize] = false;
            }
            for &x in c.writes.get(i) {
                self.wr[x as usize] = false;
            }
            res?;
        }
        Ok((ever, nseq))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn row(&mut self, i: usize, root: u32, grp: u32, w: i64, r: i64, wat: i64, g2: u32, ever: &mut u32, nseq: &mut i64) -> Result<(), Refusal> {
        let c = self.c;
        // waits apply before this word's own sets (S8)
        if wat != 0 {
            for b in 0..6 {
                if (wat >> b) & 1 == 0 {
                    continue;
                }
                let evs = std::mem::take(&mut self.pend[b]);
                let Some(&last_ev) = evs.last() else {
                    let kind = if (*ever >> b) & 1 != 0 { "wait-idle" } else { "wait-never-set" };
                    self.out.emit("X2", kind, i as i64, -1, -1, b as i64, 0, false, String::new());
                    continue;
                };
                let last = &self.ar[last_ev];
                if last.age < 2 && !c.root_f(last.root, OF_USETMAXREG) {
                    let note = c.root_name(last.root).to_string();
                    let (lp, la) = (last.pos as i64, last.age);
                    self.out.emit("S7", "fast-wait", i as i64, lp, -1, b as i64, la, true, note);
                }
                for ev in evs {
                    self.retire(ev, true, true, false);
                }
            }
        }
        if c.rf(i, RF_DB_COUNTED) {
            let sb = c.row_db_sb[i] as usize;
            let cnt = c.row_db_cnt[i];
            let evs = self.pend[sb].clone();
            if !evs.iter().any(|&e| self.ar[e].taint) {
                let done = self.counted_drain(&evs, cnt);
                self.pend[sb] = evs.iter().zip(&done).filter(|(_, &d)| !d).map(|(&e, _)| e).collect();
                for (&e, &d) in evs.iter().zip(&done) {
                    if d {
                        self.retire(e, cnt == 0, false, true);
                    }
                }
            }
        } else if c.rf(i, RF_DB_BARE) {
            for &sb in c.dbbare.get(i) {
                let evs = std::mem::take(&mut self.pend[sb as usize]);
                for e in evs {
                    self.retire(e, true, false, false);
                }
            }
        }

        if c.uexit && c.rf(i, RF_EXIT) {
            // _exit_uniform
            for b in 0..6 {
                for k in 0..self.pend[b].len() {
                    let x = self.pend[b][k];
                    let e = &self.ar[x];
                    if e.kind != W {
                        continue;
                    }
                    let ur: Vec<u32> = self.regs.get(e.regs).iter().copied().filter(|&y| c.reg_f(y, GF_UNIFORM_DEST)).collect();
                    if ur.is_empty() || (c.q_f(c.wq(e.grp), KF_COVER_W_OK) && e.cov) {
                        continue;
                    }
                    let note = format!("cls={},{} write in flight at EXIT", c.rcls(ur[0]), c.root_name(e.root));
                    let (ep, eb, ea) = (e.pos as i64, e.b as i64, e.age);
                    self.out.emit("S1", "exit-uniform", i as i64, ep, ur[0] as i64, eb, ea, true, note);
                }
            }
            for k in 0..self.pend[6].len() {
                let u = &self.ar[self.pend[6][k]];
                if u.kind != W {
                    continue;
                }
                let ur: Vec<u32> = self.regs.get(u.regs).iter().copied().filter(|&y| c.reg_f(y, GF_UNIFORM_DEST)).collect();
                if ur.is_empty() {
                    continue;
                }
                let note = format!(
                    "nosb,cls={},{} write in flight at EXIT{}",
                    c.rcls(ur[0]),
                    c.root_name(u.root),
                    if c.is_ovf(u.root) { ",unsb-overflow" } else { "" }
                );
                let (up, ua) = (u.pos as i64, u.age);
                self.out.emit("S1", "exit-uniform-nosb", i as i64, up, ur[0] as i64, -1, ua, true, note);
            }
        }

        let (immediate, deferred) = (c.rf(i, RF_SYNC_IMM), c.rf(i, RF_SYNC_DEFER));
        if immediate || deferred {
            // _shared_store_sync (BAR, unguarded): only the holds lists it can change
            let take: &[usize] = if immediate { &[0, 2] } else { &[0, 1] };
            let mut evs = Vec::new();
            for &k in take {
                evs.append(&mut self.holds[k]);
            }
            for x in evs {
                let e = &mut self.ar[x];
                if immediate {
                    e.fu = true;
                } else {
                    e.sync = true;
                }
                self.sts_hold(x);
            }
            let ar = &self.ar;
            self.pend[6].retain(|&u| !ar[u].fu);
        }

        // uses of still-pending scoreboarded events (S1 / S4)
        if c.rf(i, RF_HAS_RW) {
            let lds = c.rf(i, RF_SYNC_LDS);
            let mut regs = std::mem::take(&mut self.buf);
            for ev in self.hits(i) {
                let (fu, regs_id) = (self.ar[ev].fu, self.ar[ev].regs);
                if fu || regs_id == 0 {
                    continue;
                }
                {
                    // touched at all? (no copy for the common miss)
                    let rg = self.regs.get(regs_id);
                    let hit = if self.ar[ev].kind == W {
                        rg.iter().any(|&x| self.rd[x as usize] || self.wr[x as usize])
                    } else {
                        rg.iter().any(|&x| self.wr[x as usize])
                    };
                    if !hit {
                        continue;
                    }
                }
                regs.clear();
                regs.extend_from_slice(self.regs.get(regs_id));
                if self.ar[ev].kind == W {
                    let any_rd = self.any_in(&regs, &self.rd);
                    if !any_rd && !self.any_in(&regs, &self.wr) {
                        continue;
                    }
                    let raw = any_rd;
                    self.ar[ev].fu = true;
                    let wq = c.wq(self.ar[ev].grp);
                    if c.q_f(wq, KF_COVER_W_OK) && self.ar[ev].cov {
                        continue;
                    }
                    if !raw && c.wq(grp) == wq && c.q_f(wq, KF_WAW_SAMEPIPE_OK) && !c.root_f(root, OF_FIXED_LAT) {
                        if c.guard_f(g2, QF_NONEMPTY) {
                            self.ar[ev].fu = false;
                        } else {
                            let left: Vec<u32> = regs.iter().copied().filter(|&x| !self.wr[x as usize]).collect();
                            if !left.is_empty() {
                                self.ar[ev].regs = self.regs.intern(left);
                                self.ar[ev].fu = false;
                            }
                        }
                        continue;
                    }
                    let set = if raw { &self.rd } else { &self.wr };
                    let hits: Vec<u32> = regs.iter().copied().filter(|&x| set[x as usize]).collect();
                    let e = &self.ar[ev];
                    let dj = if e.prw { c.empty_guard } else { e.guard };
                    let reg = c.hit_reg(dj, g2, &hits);
                    let mut note = format!("cls={}", c.rcls(reg));
                    let mut lane = false;
                    if !raw && c.lane_disjoint(e.pos as usize, i) && !c.any_uniform(&hits) {
                        note.push_str(",lane-disjoint");
                        lane = true;
                    }
                    let blk = !c.gdj_on(dj, g2, &hits) && !lane;
                    let keeps = c.gdj_on(e.guard, g2, &hits) || lane;
                    let (ep, eb, ea) = (e.pos as i64, e.b as i64, e.age);
                    if keeps {
                        self.ar[ev].fu = false;
                    }
                    self.out.emit("S1", if raw { "raw" } else { "waw" }, i as i64, ep, reg as i64, eb, ea, blk, note);
                } else {
                    if lds && self.ar[ev].sync {
                        // _touch: the LDS's write lands after the store's read; with a write
                        // barrier the registers it writes leave the hold
                        if w != 7 {
                            let left: Vec<u32> = regs.iter().copied().filter(|&x| !self.wr[x as usize]).collect();
                            if left.is_empty() {
                                self.ar[ev].fu = true;
                            } else {
                                self.ar[ev].regs = self.regs.intern(left);
                            }
                        }
                        continue;
                    }
                    if !self.any_in(&regs, &self.wr) {
                        continue;
                    }
                    let e = &self.ar[ev];
                    let ewq = c.wq(e.grp);
                    if c.wq(grp) == ewq && c.q_f(ewq, KF_WAR_SAMEPIPE_OK) {
                        continue;
                    }
                    let held = c.held(e.root, e.pos as usize);
                    if c.war_elided(e.root, root, e.age, held) {
                        continue;
                    }
                    self.ar[ev].fu = true;
                    let e = &self.ar[ev];
                    if e.sibw {
                        continue;
                    }
                    if c.q_f(c.rq(e.grp), KF_COVER_R_OK) && e.cov {
                        continue;
                    }
                    if c.xu_rw && e.cov && self.xu_rcovered(ev) {
                        continue;
                    }
                    let e = &self.ar[ev];
                    let mut hits: Vec<u32> = regs.iter().copied().filter(|&x| self.wr[x as usize]).collect();
                    hits.sort_unstable();
                    hits.dedup();
                    let dj = if e.prw { c.empty_guard } else { e.guard };
                    let reg = c.hit_reg(dj, g2, &hits);
                    let sp = e.age;
                    let floor = c.war_floor(root, e.root)?;
                    let mut note = String::from(if sp < floor {
                        "sub-floor"
                    } else if held {
                        "held"
                    } else {
                        "floor-met"
                    });
                    if e.xcu {
                        note.push_str(",xucov-unproven");
                    }
                    let mut lane = false;
                    if c.lane_disjoint(e.pos as usize, i) && !c.any_uniform(&hits) {
                        note.push_str(",lane-disjoint");
                        lane = true;
                    }
                    if c.war_floors && sp >= floor && !c.grp_f(e.grp, PF_FLOORS_NA) {
                        continue;
                    }
                    let blk = !c.gdj_on(dj, g2, &hits) && !lane;
                    let keeps = c.gdj_on(e.guard, g2, &hits) || lane;
                    let (ep, eb) = (e.pos as i64, e.b as i64);
                    if keeps {
                        self.ar[ev].fu = false;
                    }
                    self.out.emit("S4", "war", i as i64, ep, reg as i64, eb, sp, blk, note);
                }
            }
            // unscoreboarded producers
            if !self.pend[6].is_empty() {
                let mut keep = Vec::with_capacity(self.pend[6].len());
                let p6 = std::mem::take(&mut self.pend[6]);
                for u in p6 {
                    regs.clear();
                    regs.extend_from_slice(self.regs.get(self.ar[u].regs));
                    // 0 none, 1 raw, 2 waw, 3 war
                    let hit = if self.ar[u].kind == W {
                        if self.any_in(&regs, &self.rd) {
                            1
                        } else if self.any_in(&regs, &self.wr) {
                            2
                        } else {
                            0
                        }
                    } else if self.any_in(&regs, &self.wr) {
                        3
                    } else {
                        0
                    };
                    if hit == 0 {
                        keep.push(u);
                        continue;
                    }
                    if hit == 3 && lds && self.ar[u].sync {
                        // _touch_unsb: with a write barrier, the registers the LDS writes
                        // leave the synced hold
                        if w != 7 {
                            let left: Vec<u32> = regs.iter().copied().filter(|&x| !self.wr[x as usize]).collect();
                            if left.is_empty() {
                                continue;
                            }
                            self.ar[u].regs = self.regs.intern(left);
                        }
                        keep.push(u);
                        continue;
                    }
                    let (ugrp, uroot, upos, ukind) = (self.ar[u].grp, self.ar[u].root, self.ar[u].pos as usize, self.ar[u].kind);
                    let uwq = c.wq(ugrp);
                    if hit == 2 && c.wq(grp) == uwq && c.q_f(uwq, KF_WAW_SAMEPIPE_OK) && !c.root_f(root, OF_FIXED_LAT) {
                        if c.guard_f(g2, QF_MAY_SKIP) {
                            keep.push(u);
                        } else {
                            let left: Vec<u32> = regs.iter().copied().filter(|&x| !self.wr[x as usize]).collect();
                            if !left.is_empty() {
                                self.ar[u].regs = self.regs.intern(left);
                                keep.push(u);
                            }
                        }
                        continue;
                    }
                    if hit == 3 && c.wq(grp) == uwq && c.q_f(uwq, KF_WAR_SAMEPIPE_OK) {
                        keep.push(u);
                        continue;
                    }
                    if hit == 3
                        && (c.grp_f(ugrp, PF_DMMA) || c.root_f(uroot, OF_OWSB_XU))
                        && c.root_f(root, OF_OWSB_GMEM_W)
                        && w != 7
                        && !c.owsb_hold(ugrp, uroot, upos)
                    {
                        keep.push(u);
                        continue;
                    }
                    let held = hit == 3 && c.held(uroot, upos);
                    if hit == 3 && c.war_elided(uroot, root, self.ar[u].age, held) {
                        keep.push(u);
                        continue;
                    }
                    let set = if hit == 1 { &self.rd } else { &self.wr };
                    let hits: Vec<u32> = regs.iter().copied().filter(|&x| set[x as usize]).collect();
                    let ue = &self.ar[u];
                    let dj = if ue.prw { c.empty_guard } else { ue.guard };
                    let reg = c.hit_reg(dj, g2, &hits);
                    let sp = ue.age;
                    let mut note = format!("nosb,cls={}", c.rcls(reg));
                    let mut lane = false;
                    if hit != 1 && !c.is_ovf(uroot) && c.lane_disjoint(upos, i) && !c.any_uniform(&hits) {
                        note.push_str(",lane-disjoint");
                        lane = true;
                    }
                    if c.is_ovf(uroot) {
                        note.push_str(",unsb-overflow");
                    }
                    let blk = !c.gdj_on(dj, g2, &hits) && !lane;
                    let uxcu = ue.xcu;
                    if hit == 3 {
                        let floor = c.war_floor(root, uroot)?;
                        note.push_str(if sp < floor {
                            ",sub-floor"
                        } else if held {
                            ",held"
                        } else {
                            ",floor-met"
                        });
                        if uxcu {
                            note.push_str(",xucov-unproven");
                        }
                        if !(c.war_floors && sp >= floor && !c.grp_f(ugrp, PF_FLOORS_NA)) {
                            self.out.emit("S4", "war-nosb", i as i64, upos as i64, reg as i64, -1, sp, blk, note.clone());
                        }
                    } else {
                        let kind = if hit == 1 { "raw-nosb" } else { "waw-nosb" };
                        self.out.emit("S1", kind, i as i64, upos as i64, reg as i64, -1, sp, blk, note.clone());
                    }
                    let lane_note = lane; // "lane-disjoint" in note
                    if ukind == W
                        && c.uexit
                        && regs.iter().any(|&x| c.reg_f(x, GF_UNIFORM_DEST))
                        && (c.gdj_on(dj, g2, &hits) || lane_note)
                    {
                        keep.push(u);
                        continue;
                    }
                    if ukind == W
                        && hit == 2
                        && c.guard_f(g2, QF_MAY_SKIP)
                        && c.root_f(root, OF_FIXED_LAT)
                        && c.wq(grp) == uwq
                        && c.q_f(uwq, KF_WAW_SAMEPIPE_OK)
                    {
                        keep.push(u);
                        continue;
                    }
                    let ukeeps = c.gdj_on(self.ar[u].guard, g2, &hits) || lane_note;
                    if ukind != W && ukeeps && (c.unsb_read_disjoint_keep || c.root_f(uroot, OF_SYNCS)) {
                        keep.push(u);
                        continue;
                    }
                    if c.is_ovf(uroot) {
                        let left: Vec<u32> = if ukind == W {
                            regs.iter().copied().filter(|&x| !self.rd[x as usize] && !self.wr[x as usize]).collect()
                        } else {
                            regs.iter().copied().filter(|&x| !self.wr[x as usize]).collect()
                        };
                        if !left.is_empty() {
                            self.ar[u].regs = self.regs.intern(left);
                            keep.push(u);
                        }
                    }
                }
                self.pend[6] = keep;
            }
            self.buf = regs;
        }

        // XU issue order (XU_ORDER_PAIRS)
        let xrd = c.xrd.get(i);
        if !xrd.is_empty() {
            let ar = &self.ar;
            self.pend[6].retain(|&u| {
                let e = &ar[u];
                e.kind == W || c.is_ovf(e.root) || !xrd.contains(&c.row_optok[e.pos as usize])
            });
        }

        // this word's own barrier sets (after waits, S8)
        let mut ev_w: Option<usize> = None;
        if w != 7 {
            let wb = w as usize;
            if let Some(&lv) = self.pend[wb].last() {
                let l = &self.ar[lv];
                let (lp, la) = (l.pos as i64, l.age);
                self.out.emit("X1", "reset-live", i as i64, lp, -1, w, la, false, c.root_name(root).to_string());
            }
            let wid = self.regs.intern(c.writes.get(i).iter().map(|&x| x as u32).collect());
            self.ar.push(Ev::new(W, w as u8, i as u32, root, grp, wid, g2, *nseq));
            *nseq += 1;
            let e = self.ar.len() - 1;
            self.pend[wb].push(e);
            self.live_add(e);
            self.young.push(e);
            ev_w = Some(e);
            *ever |= 1 << w;
        }
        if r != 7 {
            let rb = r as usize;
            if r != w {
                if let Some(&lv) = self.pend[rb].last() {
                    let l = &self.ar[lv];
                    let (lp, la) = (l.pos as i64, l.age);
                    self.out.emit("X1", "reset-live", i as i64, lp, -1, r, la, false, c.root_name(root).to_string());
                }
            }
            let rid = self.regs.intern(c.rregs.get(i).iter().map(|&x| x as u32).collect());
            self.ar.push(Ev::new(0, r as u8, i as u32, root, grp, rid, g2, *nseq));
            *nseq += 1;
            let er = self.ar.len() - 1;
            if let Some(ew) = ev_w {
                self.ar[er].sib = ew as i32;
                self.ar[ew].sib = er as i32;
            }
            // _push_read
            if r == w {
                let at = self.pend[rb].len() - 1;
                self.pend[rb].insert(at, er);
            } else {
                self.pend[rb].push(er);
            }
            self.live_add(er);
            self.young.push(er);
            self.sts_hold(er);
            *ever |= 1 << r;
        }
        if c.rf(i, RF_VL_W) && !c.writes.get(i).is_empty() && w == 7 {
            let wid = self.regs.intern(c.writes.get(i).iter().map(|&x| x as u32).collect());
            self.ar.push(Ev::new(W, 6, i as u32, root, grp, wid, g2, *nseq));
            *nseq += 1;
            let u = self.ar.len() - 1;
            self.unsb_push(u, true)?;
        }
        if c.rf(i, RF_UNSB_RD) && r == 7 {
            let rr = c.rregs.get(i);
            if !rr.is_empty() {
                let rid = self.regs.intern(rr.iter().map(|&x| x as u32).collect());
                self.ar.push(Ev::new(0, 6, i as u32, root, grp, rid, g2, *nseq));
                *nseq += 1;
                let u = self.ar.len() - 1;
                self.unsb_push(u, false)?;
                self.sts_hold(u);
            }
        }

        // D63: mark_rewritten
        let pw = c.row_pw[i];
        if pw != 0 {
            for b in 0..7 {
                for k in 0..self.pend[b].len() {
                    let x = self.pend[b][k];
                    let e = &mut self.ar[x];
                    if !e.prw && c.guard_f(e.guard, QF_NONEMPTY) {
                        let p = c.guard_pred[e.guard as usize];
                        if p >= 0 && (pw >> p) & 1 != 0 {
                            e.prw = true;
                        }
                    }
                }
            }
        }

        let st = c.row_stall[i];
        if st != 0 {
            // only the pending events under the age cap age (a negative stall lowers a
            // capped one too); a retired event leaves
            let cap = c.age_cap;
            if st < 0 {
                self.young = self.pend[..6].concat();
            }
            let mut young = std::mem::take(&mut self.young);
            young.retain(|&x| !self.ar[x].gone);
            for &x in young.iter().chain(self.pend[6].iter()) {
                let a = self.ar[x].age + st;
                self.ar[x].age = if a < cap { a } else { cap };
            }
            young.retain(|&x| self.ar[x].age != cap);
            self.young = young;
        }
        Ok(())
    }
}

