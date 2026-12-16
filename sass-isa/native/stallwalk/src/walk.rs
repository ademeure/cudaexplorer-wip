use std::rc::Rc;
use crate::input::*;
use crate::state::*;
use crate::*;

impl<'a, 'k> Walk<'a, 'k> {
    pub(crate) fn active_pair(&self, p: i64, c: i64) -> bool {
        self.repair || (self.k.active_rows[p as usize] != 0 && self.k.active_rows[c as usize] != 0)
    }

    pub(crate) fn needs_window(&self, p: i64, route: u32, c: i64, spacing: i64) -> bool {
        let focus = self.k.focus;
        if self.repair || focus < 0 { return true; }
        let mut start = p;
        let mut total = 0;
        for (s, d) in self.sh.routes.hops(route) {
            let end = s as i64 + 1;
            if start <= focus && focus < end { return true; }
            if self.k.check_spacing && start < end {
                total += self.stall[start as usize..end as usize].iter().sum::<i64>();
            }
            start = d as i64;
        }
        if start <= focus && focus < c { return true; }
        if self.k.check_spacing && start < c {
            total += self.stall[start as usize..c as usize].iter().sum::<i64>();
        }
        self.k.check_spacing && spacing != total
    }

    pub(crate) fn fresh(&mut self, w: Vec<Win>) -> Slot {
        if w.is_empty() {
            return Slot { ver: EMPTY, w: Rc::new(w) };
        }
        self.sh.ver += 1;
        Slot { ver: self.sh.ver, w: Rc::new(w) }
    }

    pub(crate) fn reenter(&mut self, p: i64, x: i64) -> Option<i64> {
        self.sh.reach.reenter(self.k, p, x)
    }
    pub(crate) fn runs(&mut self, p: i64, x: i64, c: i64) -> bool {
        match self.reenter(p, x) {
            None => true,
            Some(e) => e > c,
        }
    }
    pub(crate) fn until(&mut self, p: i64, w: i64) -> i64 {
        match self.reenter(p, w) {
            None => self.k.always,
            Some(e) => e,
        }
    }

    /// verify_kernel._covered: tab 0 = last_set_q, 1 = last_set_rq.
    pub(crate) fn covered(&mut self, mask: i64, p: i64, q: i64, tab: u8, ok_cwo: bool) -> bool {
        if q < 0 {
            return false;
        }
        let mut m = mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            if b >= 6 {
                // A wait mask names scoreboards 0..5 only.
                return false;
            }
            let x = self.ls[b];
            let tq = if tab == 0 { self.lsq[b] } else { self.lsrq[b] };
            if x > p
                && tq == q
                && self.t - self.lst[b] >= 2
                && (!ok_cwo || self.k.fl(x as usize, RF_CWO))
                && self.runs(p, x, self.i as i64)
            {
                return true;
            }
            m &= m - 1;
        }
        false
    }
    pub(crate) fn own_wb_waited(&self, mask: i64, p: i64, sp: i64) -> bool {
        let b = self.k.wrtdb[p as usize];
        b != 7 && sp >= 2 && (0..6).contains(&b) && self.ls[b as usize] == p && (mask >> b) & 1 == 1
    }
    pub(crate) fn rq_covered(&mut self, mask: i64, p: i64) -> bool {
        let pu = p as usize;
        self.covered(mask, p, self.k.crq[pu], 1, false)
            || (self.k.crqg[pu] >= 0 && self.covered(mask, p, self.k.crqg[pu], 1, false))
    }
    pub(crate) fn war_result_covered(&mut self, mask: i64, p: i64) -> bool {
        self.covered(mask, p, self.k.cwr[p as usize], 0, true)
    }
    pub(crate) fn war_same_queue(&self, p: i64, c: i64) -> bool {
        let q = self.k.cq[p as usize];
        q >= 0 && self.k.cq[c as usize] == q
    }
    pub(crate) fn war_covered(&mut self, mask: i64, e: &Win, c: i64, sp: i64) -> bool {
        let p = e.prod as i64;
        c < e.cover
            || self.rq_covered(mask, p)
            || self.own_wb_waited(mask, p, sp)
            || self.war_result_covered(mask, p)
            || self.war_same_queue(p, c)
    }
    /// verify_schedule.xu_ordered.
    pub(crate) fn xu_ordered(&mut self, p: i64, c: i64) -> bool {
        if !self.k.xu {
            return false;
        }
        let f = self.k.xrd[p as usize];
        if f < 0 {
            return false;
        }
        let ord = self.k.ord_row;
        let mut k = ord.partition_point(|&r| r < c) as i64 - 1;
        for _ in 0..self.k.xu_tries {
            if k < 0 || ord[k as usize] <= p {
                return false;
            }
            let x = ord[k as usize];
            let forms = csr(self.k.ord_forms_off, self.k.ord_forms, k as usize);
            if forms.contains(&f) && self.runs(p, x, c) {
                return true;
            }
            k -= 1;
        }
        false
    }

    /// floor_bound's ``bound(p, r)``, memoized by (pkey(p, r), r): the first
    /// producer asked computes it.
    pub(crate) fn hb(&mut self, p: i64, r: i64) -> Res<i64> {
        let k = self.k;
        let slot = k.wslot(p as usize, r)?;
        let pid = k.w_hbpid[slot];
        if let Some(v) = self.sh.hb_memo.get(&pid) {
            return Ok(*v);
        }
        let got = bound_of(k, &mut self.sh.floors, slot, p, r)?;
        self.sh.hb_memo.insert(pid, got);
        self.sh.hb_log.push((p, r, got));
        Ok(got)
    }

    pub(crate) fn rec(&mut self, kind: i64, c: i64, prod: i64, reg: i64, sp: i64, fl: i64, route: u32, key: i64) {
        self.recs.push(Rec { kind, c, prod, reg, sp, fl, route, key, pass: self.pass });
    }

    pub(crate) fn reset_pass(&mut self) {
        let nr = self.k.nregs;
        self.t = 0;
        self.lw = vec![None; nr];
        self.lr = vec![None; nr];
        self.pr = vec![None; nr];
        self.sup = vec![None; nr];
        self.ls = [-1; 6];
        self.lsq = [-1; 6];
        self.lsrq = [-1; 6];
        self.lst = [0; 6];
        self.act_if.clear();
        self.gm.reset();
    }

    /// verify_schedule.join_windows (P = producer, C = cover).
    pub(crate) fn join_windows(&mut self, cur: Option<&Vec<Win>>, add: &[Win], sh: i64, hop: (i64, i64), back: bool) -> Vec<Win> {
        let mut out: Vec<Win> = cur.map(|c| c.clone()).unwrap_or_default();
        for e in add {
            let vt = e.t + sh;
            let cv = if back { 0 } else { e.cover };
            let k = out.iter().position(|c| c.prod == e.prod);
            match k {
                Some(k) => {
                    let c = out[k];
                    let cc = c.cover;
                    if vt >= c.t {
                        let route = self.sh.routes.push(e.route, hop.0, hop.1);
                        out[k] = Win { t: vt, bar: c.bar, cover: cv.min(cc), prod: c.prod, route };
                    } else if cv < cc {
                        out[k] = Win { cover: cv, ..c };
                    }
                }
                None => {
                    let route = self.sh.routes.push(e.route, hop.0, hop.1);
                    out.push(Win { t: vt, bar: e.bar, cover: cv, prod: e.prod, route });
                }
            }
        }
        out
    }

    /// verify_schedule.join_state; ``regs``: of ``snap`` only these registers'
    /// windows (repair_parts._restrict_snap).
    pub(crate) fn join_state(&mut self, snap: &Snap, hop: (i64, i64), back: bool, regs: Option<&Vec<bool>>) -> Res<()> {
        let sh = self.t - snap.t0;
        let held = |r: usize| regs.map_or(true, |m| m[r]);
        for which in 0..2 {
            let src = if which == 0 { &snap.lw } else { &snap.lr };
            for r in 0..self.k.nregs {
                if !held(r) {
                    continue;
                }
                let es = match &src[r] {
                    // A never-run write's empty list joins nothing.
                    Some(es) if !es.w.is_empty() => es.clone(),
                    _ => continue,
                };
                let cur = if which == 0 { self.lw[r].clone() } else { self.lr[r].clone() };
                let new = match &cur {
                    Some(c) if c.ver == es.ver && sh >= 0 && !back => {
                        // The same windows on both sides: the edge's, sooner.
                        let mut w = Vec::with_capacity(es.w.len());
                        for e in es.w.iter() {
                            let route = self.sh.routes.push(e.route, hop.0, hop.1);
                            w.push(Win { t: e.t + sh, route, ..*e });
                        }
                        self.fresh(w)
                    }
                    _ => {
                        let w = self.join_windows(cur.as_ref().map(|c| &*c.w), &es.w, sh, hop, back);
                        self.fresh(w)
                    }
                };
                if which == 0 {
                    self.lw[r] = Some(new);
                } else {
                    self.lr[r] = Some(new);
                }
            }
        }
        for r in 0..self.k.nregs {
            let es = match &snap.pr[r] {
                Some(es) if held(r) => es.clone(),
                _ => continue,
            };
            let cur = self.pr[r].clone();
            let mut j = if es.is_empty() {
                cur.map(|c| (*c).clone()).unwrap_or_default()
            } else {
                self.join_windows(cur.as_deref(), &es, sh, hop, back)
            };
            if let Some(hz) = self.k.hz {
                let lim = self.t - hz;
                j.retain(|e| e.t > lim);
            }
            self.pr[r] = if j.is_empty() { None } else { Some(Rc::new(j)) };
        }
        for r in 0..self.k.nregs {
            if let Some(v) = &self.sup[r] {
                let other = if held(r) { snap.sp[r].as_ref() } else { None };
                let inter: Vec<i32> = match other {
                    Some(o) => v.iter().copied().filter(|x| o.binary_search(x).is_ok()).collect(),
                    None => Vec::new(),
                };
                self.sup[r] = if inter.is_empty() { None } else { Some(Rc::new(inter)) };
            }
        }
        for b in 0..6 {
            if snap.ls[b] == self.ls[b] && snap.lst[b] + sh > self.lst[b] {
                self.lst[b] = snap.lst[b] + sh;
            }
        }
        Ok(())
    }

    /// verify_schedule.prune_prior / readers_inside.
    pub(crate) fn readers_inside(&mut self, r: usize) -> Option<Rc<Vec<Win>>> {
        let es = self.pr[r].clone()?;
        let hz = match self.k.hz {
            None => return Some(es),
            Some(h) => h,
        };
        let lim = self.t - hz;
        if es.iter().all(|e| e.t > lim) {
            return Some(es);
        }
        let keep: Vec<Win> = es.iter().copied().filter(|e| e.t > lim).collect();
        if keep.is_empty() {
            self.pr[r] = None;
            Some(Rc::new(keep))
        } else {
            let k = Rc::new(keep);
            self.pr[r] = Some(k.clone());
            Some(k)
        }
    }

    /// verify_schedule.snapshot_windows.
    pub(crate) fn snapshot(&mut self) -> Snap {
        let mut pr = vec![None; self.k.nregs];
        match self.k.hz {
            None => pr.clone_from(&self.pr),
            Some(hz) => {
                let lim = self.t - hz;
                for r in 0..self.k.nregs {
                    if let Some(es) = &self.pr[r] {
                        let keep: Vec<Win> = es.iter().copied().filter(|e| e.t > lim).collect();
                        if !keep.is_empty() {
                            pr[r] = Some(Rc::new(keep));
                        }
                    }
                }
            }
        }
        self.sh.snap_id += 1;
        Snap {
            id: self.sh.snap_id,
            t0: self.t,
            lw: self.lw.clone(),
            lr: self.lr.clone(),
            pr,
            sp: self.sup.clone(),
            ls: self.ls,
            lst: self.lst,
        }
    }

    /// verify_schedule.edge_snapshot: the windows every edge from row s carries
    /// (all but s's own reads).
    pub(crate) fn edge_snapshot(&mut self, snap: Snap, s: usize) -> Snap {
        let reads = self.k.wreads(s);
        let mut lr: Option<Vec<Option<Slot>>> = None;
        for &r in reads {
            let r = r as usize;
            let cur = match &lr {
                Some(l) => l[r].clone(),
                None => snap.lr[r].clone(),
            };
            if let Some(es) = cur {
                if !es.w.is_empty() && es.w.iter().any(|e| e.prod as usize == s) {
                    let l = lr.get_or_insert_with(|| snap.lr.clone());
                    let w: Vec<Win> = es.w.iter().copied().filter(|e| e.prod as usize != s).collect();
                    l[r] = if w.is_empty() { None } else { Some(self.fresh(w)) };
                }
            }
        }
        match lr {
            None => snap,
            Some(l) => {
                self.sh.snap_id += 1;
                Snap { id: self.sh.snap_id, lr: l, ..snap }
            }
        }
    }

    /// verify_schedule.edge_windows (``cache``: this source's filtered snapshots by filter id).
    pub(crate) fn edge_windows(&mut self, snap: &SnapRef, flt: i64, cache: &mut HashMap<i64, Option<SnapRef>>) -> Option<SnapRef> {
        if flt < 0 {
            return Some(snap.clone());
        }
        if let Some(v) = cache.get(&flt) {
            return v.clone();
        }
        let tag = self.k.flt_tag[flt as usize];
        let keep = &self.k.flt_sets[flt as usize];
        let nr = self.k.nregs;
        let got = if tag == 2 {
            // "outer": earlier readers from outside the body only.
            let mut pr = vec![None; nr];
            let mut any = false;
            for r in 0..nr {
                if let Some(es) = &snap.pr[r] {
                    let w: Vec<Win> = es.iter().copied().filter(|e| !keep.contains(&(e.prod as i64))).collect();
                    if !w.is_empty() {
                        pr[r] = Some(Rc::new(w));
                        any = true;
                    }
                }
            }
            if any {
                self.sh.snap_id += 1;
                Some(Rc::new(Snap {
                    id: self.sh.snap_id,
                    t0: snap.t0,
                    lw: vec![None; nr],
                    lr: vec![None; nr],
                    pr,
                    sp: snap.sp.clone(),
                    ls: snap.ls,
                    lst: snap.lst,
                }))
            } else {
                None
            }
        } else if tag == 0 {
            // "regs": the named registers' windows (the same objects).
            let mut lw = vec![None; nr];
            let mut lr = vec![None; nr];
            let mut pr = vec![None; nr];
            let mut sp = vec![None; nr];
            for r in 0..nr {
                if keep.contains(&(r as i64)) {
                    lw[r] = snap.lw[r].clone();
                    lr[r] = snap.lr[r].clone();
                    pr[r] = snap.pr[r].clone();
                    sp[r] = snap.sp[r].clone();
                }
            }
            self.sh.snap_id += 1;
            Some(Rc::new(Snap { id: self.sh.snap_id, t0: snap.t0, lw, lr, pr, sp, ls: snap.ls, lst: snap.lst }))
        } else {
            // "rows": windows whose producer is a named row (new tuples).
            let mut lw = vec![None; nr];
            let mut lr = vec![None; nr];
            let mut pr = vec![None; nr];
            for r in 0..nr {
                for (src, dst) in [(&snap.lw, &mut lw), (&snap.lr, &mut lr)] {
                    if let Some(es) = &src[r] {
                        let w: Vec<Win> = es.w.iter().copied().filter(|e| keep.contains(&(e.prod as i64))).collect();
                        if !w.is_empty() {
                            self.sh.ver += 1;
                            dst[r] = Some(Slot { ver: self.sh.ver, w: Rc::new(w) });
                        }
                    }
                }
                if let Some(es) = &snap.pr[r] {
                    let w: Vec<Win> = es.iter().copied().filter(|e| keep.contains(&(e.prod as i64))).collect();
                    if !w.is_empty() {
                        pr[r] = Some(Rc::new(w));
                    }
                }
            }
            self.sh.snap_id += 1;
            Some(Rc::new(Snap { id: self.sh.snap_id, t0: snap.t0, lw, lr, pr, sp: snap.sp.clone(), ls: snap.ls, lst: snap.lst }))
        };
        cache.insert(flt, got.clone());
        got
    }

    /// verify_schedule.queue_read (P = producer, C = cover, B = barrier).
    pub(crate) fn queue_read(&mut self, r: usize, i: usize) {
        let ii = i as i32;
        // sup without row i.
        if let Some(s) = &self.sup[r] {
            if s.binary_search(&ii).is_ok() {
                let v: Vec<i32> = s.iter().copied().filter(|&x| x != ii).collect();
                self.sup[r] = if v.is_empty() { None } else { Some(Rc::new(v)) };
            }
        }
        let s = self.sup[r].clone();
        let lim = self.k.hz.map(|hz| self.t - hz);
        let mut out: Vec<Win> = match &self.pr[r] {
            Some(es) => es.iter().copied().filter(|e| e.prod != ii && lim.map_or(true, |l| e.t > l)).collect(),
            None => Vec::new(),
        };
        if let Some(lr) = &self.lr[r] {
            for old in lr.w.iter() {
                let op = old.prod as usize;
                if old.bar != 7
                    || old.prod == ii
                    || s.as_ref().map_or(false, |s| s.binary_search(&old.prod).is_ok())
                    || lim.map_or(false, |l| old.t <= l)
                    || !self.k.fl(op, RF_EBIND)
                    || self.k.egrd[op] == r as i64
                {
                    continue;
                }
                match out.iter().position(|e| e.prod == old.prod) {
                    Some(k) => {
                        let e = out[k];
                        let hi = if e.t >= old.t { e } else { *old };
                        out[k] = Win { cover: e.cover.min(old.cover), ..hi };
                    }
                    None => out.push(*old),
                }
            }
        }
        self.pr[r] = if out.is_empty() { None } else { Some(Rc::new(out)) };
    }

    /// GuardMasks.write: r's windows after row i writes it.
    pub(crate) fn gm_write(&mut self, i: usize, r: i64, new: Win) -> Res<Slot> {
        let k = self.k;
        let cur = self.lw[r as usize].clone();
        if k.fl(i, RF_NEVER) {
            // tuple(cur or ()): the same object, or the empty one.
            return Ok(match cur {
                Some(c) => c,
                None => Slot { ver: EMPTY, w: Rc::new(Vec::new()) },
            });
        }
        let skip = k.fl(i, RF_SKIP);
        // write_windows
        let out: Vec<Win> = match (&cur, skip) {
            (Some(c), true) if !c.w.is_empty() => {
                let mut v: Vec<Win> = c.w.iter().copied().filter(|e| e.prod != new.prod).collect();
                v.push(new);
                v
            }
            _ => vec![new],
        };
        if !skip {
            self.gm.masks.remove(&r);
            return Ok(self.fresh(out));
        }
        let mut keep: Vec<Win> = out[..out.len() - 1].to_vec();
        // Alive: a kept window some later floor may still bind.
        let mut kept = Vec::with_capacity(keep.len());
        for e in keep.drain(..) {
            let b = self.hb(e.prod as i64, r)?;
            if self.t - e.t < b {
                kept.push(e);
            }
        }
        keep = kept;
        let gi = Gm::rule(k, i, r);
        let (g, p) = match gi {
            None => {
                keep.push(new);
                return Ok(self.fresh(keep));
            }
            Some(x) => x,
        };
        let pg = *self.gm.pgen.get(&p).unwrap_or(&0);
        keep.retain(|e| self.gm.born.get(&(e.prod, e.t)) != Some(&(g, pg)));
        if let Some(ms) = self.gm.masks.get_mut(&r) {
            if !ms.is_empty() {
                let live: HashSet<(i32, i64)> = keep.iter().map(|e| (e.prod, e.t)).collect();
                ms.retain(|_, ids| {
                    ids.retain(|x| live.contains(x));
                    !ids.is_empty()
                });
            }
        }
        if !keep.is_empty() {
            let set = self.gm.masks.entry(r).or_default().entry((g, p, pg)).or_default();
            for e in &keep {
                set.insert((e.prod, e.t));
            }
            self.gm.bypred.entry(p).or_default().insert(r);
        }
        self.gm.born.insert((new.prod, new.t), (g, pg));
        keep.push(new);
        Ok(self.fresh(keep))
    }

    /// Whether (p, c, route) is in the repair walk's ``skipped``.
    pub(crate) fn skip(&self, p: i64, c: i64, route: u32) -> bool {
        match self.skipped {
            Some(s) => s.contains(&(p, c, route)),
            None => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn save(
        &self,
        row: usize,
        prune_at: Option<i64>,
        pend: &Back,
        back_out: &Back,
        opq_at: &[(i64, SnapRef)],
        bsrc_at: &[(i64, SnapRef)],
        ctl_at: &HashMap<i64, Ctl>,
    ) -> PassState {
        PassState {
            row,
            t: self.t,
            prune_at,
            lw: self.lw.clone(),
            lr: self.lr.clone(),
            pr: self.pr.clone(),
            sup: self.sup.clone(),
            ls: self.ls,
            lsq: self.lsq,
            lsrq: self.lsrq,
            lst: self.lst,
            act_if: self.act_if.clone(),
            gm: self.gm.clone(),
            pend: pend.clone(),
            back_out: back_out.clone(),
            opq_at: opq_at.to_vec(),
            bsrc_at: bsrc_at.to_vec(),
            ctl_at: ctl_at.clone(),
        }
    }

    /// One path pass: verify_kernel's, or repair_schedule's (``self.repair``),
    /// stopping at the first violation not in ``skipped``. ``resume`` starts at a
    /// checkpoint; ``ckpts`` collects the pass's checkpoints.
    /// Returns (back_out, opq_at).
    pub(crate) fn walk_pass(
        &mut self,
        back_in: &Back,
        resume: Option<PassState>,
        mut ckpts: Option<&mut Vec<PassState>>,
        rf: Option<&RegPass>,
    ) -> Res<(Back, Vec<(i64, SnapRef)>)> {
        let k = self.k;
        let mut pend: Back = HashMap::default();
        let mut back_out: Back = HashMap::default();
        let mut opq_at: Vec<(i64, SnapRef)> = Vec::new();
        let mut bsrc_at: Vec<(i64, SnapRef)> = Vec::new();
        let mut ctl_at: HashMap<i64, Ctl> = HashMap::default();
        let rmask = rf.map(|x| &x.mask);
        let keep = |r: i64| rmask.map_or(true, |m| m[r as usize]);
        let mut prune_at = k.hz;
        let mut k0 = 0usize;
        match resume {
            None => self.reset_pass(),
            Some(st) => {
                k0 = st.row;
                self.t = st.t;
                prune_at = st.prune_at;
                self.lw = st.lw;
                self.lr = st.lr;
                self.pr = st.pr;
                self.sup = st.sup;
                self.ls = st.ls;
                self.lsq = st.lsq;
                self.lsrq = st.lsrq;
                self.lst = st.lst;
                self.act_if = st.act_if;
                self.gm = st.gm;
                pend = st.pend;
                back_out = st.back_out;
                opq_at = st.opq_at;
                bsrc_at = st.bsrc_at;
                ctl_at = st.ctl_at;
            }
        }
        // at most ~512 checkpoints a pass: a long kernel keeps every pass's
        let every = CKPT_K.max(k.n / 512);
        self.sh.passes_run += 1;
        self.sh.rows_resumed += k0 as u64;
        if rf.is_some() {
            self.sh.reg_passes += 1;
        }
        for i in k0..k.n {
            self.sh.rows_walked += 1;
            if let Some(c) = ckpts.as_deref_mut() {
                if i > k0 && i % every == 0 {
                    c.push(self.save(i, prune_at, &pend, &back_out, &opq_at, &bsrc_at, &ctl_at));
                }
            }
            self.i = i;
            let ii = i as i64;
            // gm.enter
            if k.fl(i, RF_LAND) {
                self.gm.cut();
            }
            if let Some(v) = pend.remove(&ii) {
                for (snap, hop) in v {
                    self.join_state(&snap, hop, false, None)?;
                }
            }
            if let Some(v) = back_in.get(&ii) {
                if self.repair {
                    ctl_at.insert(ii, (self.t, self.ls, self.lst));
                }
                for (snap, hop) in v {
                    self.join_state(snap, *hop, true, rmask)?;
                }
            }
            if let Some(pa) = prune_at {
                if self.t >= pa {
                    for r in 0..k.nregs {
                        self.readers_inside(r);
                    }
                    prune_at = k.hz.map(|hz| self.t + hz.max(1));
                }
            }
            let stall = self.stall[i];
            let wrtdb = k.wrtdb[i];
            let readb = k.readb[i];
            let watdb = k.watdb[i];
            // issue floors
            if !self.act_if.is_empty() {
                let items = self.act_if.clone();
                for (key, pi, pt) in items {
                    let bf = k.if_floor[key as usize * k.n + i];
                    if bf != 0 && self.t - pt < bf {
                        if !self.repair {
                            self.rec(R_BAR, ii, pi, -1, self.t - pt, bf, 0, key);
                        } else if !self.skip(pi, ii, 0) {
                            self.viol = Some(Viol {
                                p: pi, c: ii, deficit: bf - (self.t - pt), kind: 3, key,
                                reg: -1, floor: bf, route: 0, brk: false,
                            });
                            return Ok((back_out, opq_at));
                        }
                    }
                    if self.t - pt >= k.if_max[key as usize] {
                        self.act_if.retain(|x| x.0 != key);
                    }
                }
            }
            let pk = k.ifk[i];
            if pk >= 0 {
                match self.act_if.iter_mut().find(|x| x.0 == pk) {
                    Some(x) => {
                        x.1 = ii;
                        x.2 = self.t;
                    }
                    None => self.act_if.push((pk, ii, self.t)),
                }
            }
            if !self.act_if.is_empty() && k.fl(i, RF_BRK) {
                let items = self.act_if.clone();
                for (key, pi, pt) in items {
                    // Verify pays the break (``brk``); repair the largest floor (``max``): IF_BRK.
                    let brk = k.if_brk[key as usize];
                    if self.t + stall - pt < brk {
                        if !self.repair {
                            self.rec(R_BAR, ii, pi, -1, self.t + stall - pt, brk, 0, key);
                        } else if !self.skip(pi, ii + 1, 0) {
                            self.viol = Some(Viol {
                                p: pi, c: ii + 1, deficit: brk - (self.t + stall - pt), kind: 3,
                                key, reg: -1, floor: brk, route: 0, brk: true,
                            });
                            return Ok((back_out, opq_at));
                        }
                    }
                    if !self.repair {
                        self.act_if.retain(|x| x.0 != key);
                    }
                }
                if self.repair {
                    self.act_if.clear();
                }
            }
            let never = k.fl(i, RF_NEVER);
            // RAW
            if !never {
                let a = k.reads_off[i] as usize;
                let b = k.reads_off[i + 1] as usize;
                for slot in a..b {
                    let r = k.reads[slot];
                    if !keep(r) {
                        continue;
                    }
                    let dd = self.gm.dead(k, i, r);
                    let lws = match &self.lw[r as usize] {
                        Some(s) => s.w.clone(),
                        None => continue,
                    };
                    for lw in lws.iter() {
                        let p = lw.prod as usize;
                        if (lw.bar != 7 && !k.fl(p, RF_RAWNB)) || (!dd.is_empty() && dd.contains(&(lw.prod, lw.t))) {
                            continue;
                        }
                        let sp = self.t - lw.t;
                        if (!self.active_pair(p as i64, ii) || !self.needs_window(p as i64, lw.route, ii, sp))
                            && !k.raw_markers.contains(&(p as i64, ii, r)) { continue; }
                        if lw.bar != 7 && !self.repair {
                            // A scoreboarded law producer's law (per register: the
                            // destination position).
                            let ps = k.wslot(p, r)?;
                            let fl = self.sh.floors.get(K_LAW, k.w_sbpid[ps], k.r_sbcid[slot], true, 0, p as i64, ii, r)?;
                            if let Some(fl) = fl {
                                if sp < fl {
                                    self.rec(R_RAW, ii, p as i64, r, sp, fl, lw.route, -1);
                                }
                            }
                            continue;
                        }
                        let clean = !(ii < lw.cover || self.covered(watdb, p as i64, k.cq[p], 0, false));
                        let pslot = k.wslot(p, r)?;
                        // Repair: a law window's pid carries the law flag.
                        let fl = self.sh.floors.get(K_RAW, k.w_rawpid[pslot], k.r_rawcid[slot], clean, 0, p as i64, ii, r)?;
                        if let Some(fl) = fl {
                            if sp < fl {
                                if self.repair {
                                    if !self.skip(p as i64, ii, lw.route) {
                                        self.viol = Some(Viol {
                                            p: p as i64, c: ii, deficit: fl - sp, kind: 0, key: -1,
                                            reg: r, floor: fl, route: lw.route, brk: false,
                                        });
                                        return Ok((back_out, opq_at));
                                    }
                                } else {
                                    let sat = lw.route == 0 && sp >= 15 * (ii - p as i64) && !self.sat_refuses_raw(p);
                                    if !sat {
                                        self.rec(R_RAW, ii, p as i64, r, sp, fl, lw.route, -1);
                                    }
                                }
                            }
                        }
                    }
                }
                // WAW / WAR / earlier readers.
                let a = k.writes_off[i] as usize;
                let b = k.writes_off[i + 1] as usize;
                for slot in a..b {
                    let r = k.writes[slot];
                    if !keep(r) {
                        continue;
                    }
                    let dd = self.gm.dead(k, i, r);
                    if let Some(s) = &self.lw[r as usize] {
                        let lws = s.w.clone();
                        for lw in lws.iter() {
                            let p = lw.prod as usize;
                            // A WAW-law producer's scoreboarded window too; others the
                            // unscoreboarded ones.
                            if (lw.bar != 7 && !k.fl(p, RF_WAWNB)) || (!dd.is_empty() && dd.contains(&(lw.prod, lw.t))) {
                                continue;
                            }
                            let sp = self.t - lw.t;
                            if !self.active_pair(p as i64, ii) || !self.needs_window(p as i64, lw.route, ii, sp) { continue; }
                            if lw.bar != 7 && !self.repair {
                                // verify_kernel: its law only (repair asks through the window's own floor).
                                let ps = k.wslot(p, r)?;
                                let fl = self.sh.floors.get(K_SBW, k.w_sbwpid[ps], k.w_wawcid[slot], true, 0, p as i64, ii, r)?;
                                if let Some(fl) = fl {
                                    if sp < fl {
                                        self.rec(R_WAW, ii, p as i64, r, sp, fl, lw.route, -1);
                                    }
                                }
                                continue;
                            }
                            let clean = !(ii < lw.cover || self.covered(watdb, p as i64, k.cq[p], 0, false));
                            let pslot = k.wslot(p, r)?;
                            let fl = self.sh.floors.get(K_WAW, k.w_wawpid[pslot], k.w_wawcid[slot], clean, 0, p as i64, ii, r)?;
                            if let Some(fl) = fl {
                                if sp < fl {
                                    if self.repair {
                                        if !self.skip(p as i64, ii, lw.route) {
                                            self.viol = Some(Viol {
                                                p: p as i64, c: ii, deficit: fl - sp, kind: 1, key: -1,
                                                reg: r, floor: fl, route: lw.route, brk: false,
                                            });
                                            return Ok((back_out, opq_at));
                                        }
                                    } else {
                                        let sat = lw.route == 0 && sp >= 15 * (ii - p as i64) && !self.sat_refuses_waw(p, i)?;
                                        if !sat {
                                            self.rec(R_WAW, ii, p as i64, r, sp, fl, lw.route, -1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(s) = &self.lr[r as usize] {
                        let lrs = s.w.clone();
                        for lr in lrs.iter() {
                            if lr.bar != 7 {
                                continue;
                            }
                            let p = lr.prod as usize;
                            let sp = self.t - lr.t;
                            if !self.active_pair(p as i64, ii) || !self.needs_window(p as i64, lr.route, ii, sp) { continue; }
                            let cov = self.war_covered(watdb, lr, ii, sp);
                            let clean = !(cov || self.xu_ordered(p as i64, ii));
                            let pslot = k.wrslot(p, r)?;
                            let wk = if self.repair { K_WARO } else { K_WARW };
                            let fl = self.sh.floors.get(wk, k.wr_warpid[pslot], k.w_warcid[slot], clean, 0, p as i64, ii, r)?;
                            if let Some(fl) = fl {
                                if sp < fl {
                                    if self.repair {
                                        if !self.skip(p as i64, ii, lr.route) {
                                            self.viol = Some(Viol {
                                                p: p as i64, c: ii, deficit: fl - sp, kind: 2, key: -1,
                                                reg: r, floor: fl, route: lr.route, brk: false,
                                            });
                                            return Ok((back_out, opq_at));
                                        }
                                    } else {
                                        // no saturation acceptance for WAR (spv-04)
                                        self.rec(R_WAR, ii, p as i64, r, sp, fl, lr.route, -1);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(es) = self.readers_inside(r as usize) {
                        // The earlier readers (verify's _war_prior).
                        for e in es.iter() {
                            let p = e.prod as usize;
                            let sp = self.t - e.t;
                            if !self.active_pair(p as i64, ii) || !self.needs_window(p as i64, e.route, ii, sp) { continue; }
                            let clean = !(self.war_covered(watdb, e, ii, sp) || self.xu_ordered(p as i64, ii));
                            let pslot = k.wrslot(p, r)?;
                            let fl = self.sh.floors.get(K_EWAR, k.wr_ewarpid[pslot], k.w_ewarcid[slot], clean, 0, p as i64, ii, r)?;
                            if let Some(fl) = fl {
                                if sp < fl {
                                    if self.repair {
                                        if !self.skip(p as i64, ii, e.route) {
                                            self.viol = Some(Viol {
                                                p: p as i64, c: ii, deficit: fl - sp, kind: 2, key: -1,
                                                reg: r, floor: fl, route: e.route, brk: false,
                                            });
                                            return Ok((back_out, opq_at));
                                        }
                                    } else {
                                        self.rec(R_WAR, ii, p as i64, r, sp, fl, e.route, -1);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !k.fl(i, RF_SKIP) {
                let a = k.writes_off[i] as usize;
                let b = k.writes_off[i + 1] as usize;
                for slot in a..b {
                    let r = k.writes[slot] as usize;
                    if !keep(r as i64) {
                        continue;
                    }
                    if let Some(pr) = self.pr[r].clone() {
                        if !pr.is_empty() {
                            let mut keep = Vec::new();
                            for e in pr.iter() {
                                if self.reenter(e.prod as i64, ii).is_some() {
                                    keep.push(*e);
                                }
                            }
                            self.pr[r] = if keep.is_empty() { None } else { Some(Rc::new(keep)) };
                        }
                    }
                    let mut sup: Vec<i32> = Vec::new();
                    if let Some(lr) = self.lr[r].clone() {
                        for e in lr.w.iter() {
                            if self.reenter(e.prod as i64, ii).is_none() {
                                sup.push(e.prod);
                            }
                        }
                    }
                    if !sup.is_empty() {
                        sup.sort_unstable();
                        sup.dedup();
                        self.sup[r] = Some(Rc::new(sup));
                    }
                }
            }
            if k.chain && watdb != 0 {
                self.wait_covers(watdb, ii)?;
            }
            if wrtdb != 7 && (0..6).contains(&wrtdb) {
                let b = wrtdb as usize;
                self.ls[b] = ii;
                self.lst[b] = self.t;
                self.lsq[b] = k.cqs[i];
                self.lsrq[b] = k.crqs[i];
            }
            if readb != 7 && (0..6).contains(&readb) {
                let b = readb as usize;
                self.ls[b] = ii;
                self.lst[b] = self.t;
                self.lsrq[b] = k.crqr[i];
                if readb != wrtdb {
                    self.lsq[b] = -1;
                }
            }
            // writes
            let a = k.writes_off[i] as usize;
            let b = k.writes_off[i + 1] as usize;
            for slot in a..b {
                let r = k.writes[slot];
                if !keep(r) {
                    continue;
                }
                let bar = if k.fl(i, RF_NOSB) { 7 } else { wrtdb };
                let new = Win { t: self.t, bar, cover: 0, prod: i as i32, route: 0 };
                let s = self.gm_write(i, r, new)?;
                self.lw[r as usize] = Some(s);
            }
            self.gm.preds(k, i);
            if k.fl(i, RF_BRK) {
                self.gm.cut();
            }
            if !never {
                let a = k.wreads_off[i] as usize;
                let b = k.wreads_off[i + 1] as usize;
                for slot in a..b {
                    let r = k.wreads[slot] as usize;
                    if !keep(r as i64) {
                        continue;
                    }
                    self.queue_read(r, i);
                    let s = self.fresh(vec![Win { t: self.t, bar: readb, cover: 0, prod: i as i32, route: 0 }]);
                    self.lr[r] = Some(s);
                }
            }
            self.t += stall;
            if k.fl(i, RF_SRC) {
                let snap0 = self.snapshot();
                let mut snap = Rc::new(self.edge_snapshot(snap0, i));
                let mut cache: HashMap<i64, Option<SnapRef>> = HashMap::default();
                let fa = k.fwd_off[i] as usize;
                let fb = k.fwd_off[i + 1] as usize;
                for e in fa..fb {
                    let d = k.fwd[e];
                    let w = self.edge_windows(&snap, k.fwd_flt[e], &mut cache);
                    match w {
                        Some(w) => pend.entry(d).or_default().push((w, (ii, d))),
                        None => return refuse("shape: a forward edge carries None"),
                    }
                }
                let ba = k.back_off[i] as usize;
                let bb = k.back_off[i + 1] as usize;
                if let Some(rp) = rf {
                    if ba < bb || k.fl(i, RF_OPQ) {
                        // the other registers' windows are the last pass's
                        let prev = match rp.psrc.get(&ii) {
                            Some(p) => p.clone(),
                            None => return refuse("shape: a register-only pass met a source the last pass did not"),
                        };
                        snap = Rc::new(self.merge_snap(&prev, &snap, &rp.mask)?);
                        cache = HashMap::default();
                    }
                }
                if self.repair && ba < bb {
                    bsrc_at.push((ii, snap.clone()));
                }
                for e in ba..bb {
                    let d = k.back[e];
                    if let Some(w) = self.edge_windows(&snap, k.back_flt[e], &mut cache) {
                        back_out.entry(d).or_default().push((w, (ii, d)));
                    }
                }
                if k.fl(i, RF_OPQ) {
                    opq_at.push((ii, snap));
                }
            }
            if k.fl(i, RF_END) {
                for r in 0..k.nregs {
                    self.lw[r] = None;
                    self.lr[r] = None;
                    self.pr[r] = None;
                    self.sup[r] = None;
                }
            }
        }
        self.bsrc_at = bsrc_at;
        self.ctl_at = ctl_at;
        Ok((back_out, opq_at))
    }

    /// repair_parts._merge_snap: ``prev`` with the masked registers' windows
    /// from ``part``. Both are one row under the same stalls, so a clock or
    /// setter mismatch is a bug, and the call refuses.
    pub(crate) fn merge_snap(&mut self, prev: &Snap, part: &Snap, mask: &[bool]) -> Res<Snap> {
        if prev.t0 != part.t0 || prev.ls != part.ls || prev.lst != part.lst {
            return refuse("shape: a register-only pass met a source whose clock or setters moved");
        }
        let (mut lw, mut lr, mut pr, mut sp) = (prev.lw.clone(), prev.lr.clone(), prev.pr.clone(), prev.sp.clone());
        for r in 0..mask.len() {
            if mask[r] {
                lw[r] = part.lw[r].clone();
                lr[r] = part.lr[r].clone();
                pr[r] = part.pr[r].clone();
                sp[r] = part.sp[r].clone();
            }
        }
        self.sh.snap_id += 1;
        Ok(Snap { id: self.sh.snap_id, t0: prev.t0, lw, lr, pr, sp, ls: prev.ls, lst: prev.lst })
    }

    pub(crate) fn sat_refuses_raw(&self, p: usize) -> bool {
        // _sat_refuses: the producer's root is not on SAT_INTERLOCKED.
        self.sh.floors.compile_probe || self.k.fl(p, RF_SATR)
    }
    /// _sat_waw_refuses: a producer off SAT_INTERLOCKED refuses a saturated WAW onto
    /// an interlocked writer (SAT_MMA_TRAIN holds none); onto any other, Python
    /// answers (a warp-MMA train, the MMA overwriters).
    pub(crate) fn sat_refuses_waw(&mut self, p: usize, c: usize) -> Res<bool> {
        if self.sh.floors.compile_probe { return Ok(true); }
        let k = self.k;
        if !k.fl(p, RF_SATR) {
            return Ok(false);
        }
        if !k.fl(c, RF_SATR) {
            return Ok(true);
        }
        match self.sh.floors.get(K_SATW, k.fsig_id[p], k.fsig_id[c], true, 0, p as i64, c as i64, 0)? {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => refuse("callback: _sat_waw_refuses answered no bool"),
        }
    }

    /// The intervening-wait covers of row i (verify_kernel, watdb != 0).
    pub(crate) fn wait_covers(&mut self, mask: i64, ii: i64) -> Res<()> {
        let k = self.k;
        // wait_keys
        let mut qw: Vec<i64> = Vec::new();
        let mut qr: Vec<i64> = Vec::new();
        let mut ps: Vec<i64> = Vec::new();
        let mut m = mask;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            if b >= 6 {
                return refuse("shape: a wait mask past scoreboard 5");
            }
            m &= m - 1;
            if self.ls[b] >= 0 {
                ps.push(self.ls[b]);
            }
            if self.t - self.lst[b] >= 2 {
                if self.lsq[b] >= 0 {
                    qw.push(self.lsq[b]);
                }
                if self.lsrq[b] >= 0 {
                    qr.push(self.lsrq[b]);
                }
            }
        }
        if !qw.is_empty() {
            for r in 0..k.nregs {
                let es = match &self.lw[r] {
                    Some(s) => s.w.clone(),
                    None => continue,
                };
                let mut new: Option<Vec<Win>> = None;
                for (j, e) in es.iter().enumerate() {
                    let p = e.prod as i64;
                    let cqp = k.cq[p as usize];
                    if e.cover == k.always || cqp < 0 || !qw.contains(&cqp) || !self.covered(mask, p, cqp, 0, false) {
                        continue;
                    }
                    let u = self.until(p, ii);
                    if u > e.cover {
                        let v = new.get_or_insert_with(|| (*es).clone());
                        v[j] = Win { cover: u, ..*e };
                    }
                }
                if let Some(v) = new {
                    self.lw[r] = Some(self.fresh(v));
                }
            }
        }
        for which in 0..2 {
            for r in 0..k.nregs {
                let es: Rc<Vec<Win>> = if which == 0 {
                    match &self.lr[r] {
                        Some(s) => s.w.clone(),
                        None => continue,
                    }
                } else {
                    match &self.pr[r] {
                        Some(s) => s.clone(),
                        None => continue,
                    }
                };
                let mut new: Option<Vec<Win>> = None;
                for (j, e) in es.iter().enumerate() {
                    let p = e.prod as i64;
                    let pu = p as usize;
                    if e.cover == k.always {
                        continue;
                    }
                    let named = (k.cq[pu] >= 0 && qw.contains(&k.cq[pu]))
                        || (k.crq[pu] >= 0 && qr.contains(&k.crq[pu]))
                        || (k.crqg[pu] >= 0 && qr.contains(&k.crqg[pu]))
                        || ps.contains(&p);
                    if !named {
                        continue;
                    }
                    if !(self.rq_covered(mask, p) || self.own_wb_waited(mask, p, self.t - e.t) || self.war_result_covered(mask, p)) {
                        continue;
                    }
                    let u = self.until(p, ii);
                    if u > e.cover {
                        let v = new.get_or_insert_with(|| (*es).clone());
                        v[j] = Win { cover: u, ..*e };
                    }
                }
                if let Some(v) = new {
                    if which == 0 {
                        self.lr[r] = Some(self.fresh(v));
                    } else {
                        self.pr[r] = Some(Rc::new(v));
                    }
                }
            }
        }
        Ok(())
    }

    /// Verify records retain the candidate order of the shared opaque scan.
    pub(crate) fn opaque(&mut self, opq_at: &[(i64, SnapRef)]) -> Res<()> {
        for (o, snap) in opq_at {
            for candidate in self.opaque_cands(*o, snap, false)? {
                let v = candidate.v;
                self.recs.push(Rec {
                    kind: v.kind, c: v.c, prod: v.p, reg: v.reg,
                    sp: candidate.sp, fl: v.floor, route: v.route,
                    key: v.key, pass: -1,
                });
            }
        }
        Ok(())
    }
}

pub(crate) const RF_SATR: i64 = 8192; // the row's root is not on SAT_INTERLOCKED: its saturated windows refuse


/// One opaque-scan candidate: its place (row, kind block, operand, window)
/// and its violation.

/// Both walks scan the same windows, forms and ordered candidates. Repair asks
/// full dependency floors; verification asks only the law for a scoreboarded
/// producer and gates same-queue WAR on chain mode. Skips are the repair
/// caller's job.
#[derive(Clone, Copy)]
pub(crate) struct Cand {
    pub(crate) c: i64,
    pub(crate) kb: i64,
    pub(crate) q: i64,
    pub(crate) w: i64,
    pub(crate) sp: i64,
    pub(crate) v: Viol,
}

impl<'a, 'k> Walk<'a, 'k> {
    // RAW: a law producer's scoreboarded window too; WAW: a
    // WAW-law producer's; the others the unscoreboarded ones.
    pub(crate) fn opaque_cands(&mut self, o: i64, snap: &Snap, repair: bool) -> Res<Vec<Cand>> {
        let k = self.k;
        let nr = k.nregs;
        let t0 = snap.t0;
        let mut out: Vec<Cand> = Vec::new();
        for kb in 0..4usize {
            for r in 0..nr {
                let src: Option<&Vec<Win>> = match kb {
                    0 | 1 => snap.lw[r].as_ref().map(|s| &*s.w),
                    2 => snap.lr[r].as_ref().map(|s| &*s.w),
                    _ => snap.pr[r].as_deref(),
                };
                let src = match src {
                    Some(s) => s,
                    None => continue,
                };
                // RAW: a law producer's scoreboarded window too;
                // WAW: a WAW-law producer's; the
                // others: the unscoreboarded ones
                let wins: Vec<Win> = src
                    .iter()
                    .copied()
                    .filter(|e| {
                        e.bar == 7
                            || (kb == 0 && k.fl(e.prod as usize, RF_RAWNB))
                            || (kb == 1 && k.fl(e.prod as usize, RF_WAWNB))
                    })
                    .collect();
                if wins.is_empty() {
                    continue;
                }
                let fi0 = k.of_idx[kb * nr + r] as usize;
                let fi1 = k.of_idx[kb * nr + r + 1] as usize;
                if fi0 == fi1 {
                    continue;
                }
                for (w, e) in wins.iter().enumerate() {
                    let sp = t0 - e.t;
                    let p = e.prod as usize;
                    for f in fi0..fi1 {
                        let rows = csr(k.of_rows_off, k.of_rows, f);
                        if rows.is_empty() {
                            continue;
                        }
                        if !repair && (!self.active_pair(p as i64, o) || !self.needs_window(p as i64, e.route, o + 1, sp))
                            && !(kb == 0 && rows.chunks_exact(2).any(|pair|
                                 k.raw_markers.contains(&(p as i64, pair[0], r as i64)))) {
                            continue;
                        }
                        let rep = rows[0];
                        let cqc = k.of_cq[f];
                        let clean = match kb {
                            0 | 1 => !(o < e.cover),
                            _ => !(o < e.cover || ((repair || k.chain) && k.cq[p] >= 0 && cqc == k.cq[p])),
                        };
                        let fl = if !repair && e.bar != 7 {
                            let ps = k.wslot(p, r as i64)?;
                            if kb == 0 {
                                self.sh.floors.get(K_LAW, k.w_sbpid[ps], k.of_cid2[f], true, 0, p as i64, rep, r as i64)?
                            } else {
                                self.sh.floors.get(K_SBW, k.w_sbwpid[ps], k.of_cid[f], true, 0, p as i64, rep, r as i64)?
                            }
                        } else {
                            match kb {
                                0 => {
                                    let ps = k.wslot(p, r as i64)?;
                                    self.sh.floors.get(K_RAW, k.w_rawpid[ps], k.of_cid[f], clean, 0, p as i64, rep, r as i64)?
                                }
                                1 => {
                                    let ps = k.wslot(p, r as i64)?;
                                    self.sh.floors.get(K_WAW, k.w_wawpid[ps], k.of_cid[f], clean, 0, p as i64, rep, r as i64)?
                                }
                                2 => {
                                    let ps = k.wrslot(p, r as i64)?;
                                    self.sh.floors.get(K_WARO, k.wr_warpid[ps], k.of_cid[f], clean, 0, p as i64, rep, r as i64)?
                                }
                                _ => {
                                    let ps = k.wrslot(p, r as i64)?;
                                    self.sh.floors.get(K_EWAR, k.wr_ewarpid[ps], k.of_cid[f], clean, 0, p as i64, rep, r as i64)?
                                }
                            }
                        };
                        let fl = match fl {
                            Some(v) => v,
                            None => continue,
                        };
                        if sp >= fl {
                            continue;
                        }
                        let kind = if kb == 3 { 2 } else { kb as i64 };
                        for pair in rows.chunks(2) {
                            let (c, q) = (pair[0], pair[1]);
                            let route = self.sh.routes.push(e.route, o, c);
                            out.push(Cand {
                                c,
                                kb: kb as i64,
                                q,
                                w: w as i64,
                                sp,
                                v: Viol {
                                    p: p as i64, c, deficit: fl - sp, kind, key: -1, reg: r as i64,
                                    floor: fl, route, brk: false,
                                },
                            });
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| (a.c, a.kb, a.q, a.w).cmp(&(b.c, b.kb, b.q, b.w)));
        Ok(out)
    }
}
