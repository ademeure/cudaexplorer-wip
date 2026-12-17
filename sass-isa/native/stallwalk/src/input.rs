use crate::*;

/// The floor callback: (kind, producer row, consumer row, register, clean,
/// chain, result slot). The slot is ERR before each call and the callback
/// writes it last, so a callback that did not complete (ctypes swallowed an
/// exception) leaves ERR and the call refuses.
pub(crate) type Cb = unsafe extern "C" fn(i32, i64, i64, i64, i32, i32, *mut i64);

pub(crate) struct Refusal(pub(crate) String);
pub(crate) type Res<T> = Result<T, Refusal>;

pub(crate) fn refuse<T>(why: &str) -> Res<T> {
    Err(Refusal(why.to_string()))
}

pub(crate) struct Input<'a> {
    pub(crate) sec: Vec<&'a [i64]>,
}

impl<'a> Input<'a> {
    pub(crate) fn parse(raw: &'a [i64]) -> Res<Input<'a>> {
        if raw.len() < 2 || raw[0] != MAGIC || raw[1] as usize != N_SECTIONS {
            return refuse("layout: bad magic or section count");
        }
        let head = 2 + 2 * N_SECTIONS;
        if raw.len() < head {
            return refuse("layout: short header");
        }
        let mut sec = Vec::with_capacity(N_SECTIONS);
        for k in 0..N_SECTIONS {
            let off = raw[2 + 2 * k];
            let len = raw[3 + 2 * k];
            if off < 0 || len < 0 || (off + len) as usize > raw.len() {
                return refuse("layout: section out of range");
            }
            sec.push(&raw[off as usize..(off + len) as usize]);
        }
        Ok(Input { sec })
    }
}


pub(crate) struct K<'a> {
    pub(crate) n: usize,
    pub(crate) nregs: usize,
    pub(crate) passes: usize,
    pub(crate) hz: Option<i64>,
    pub(crate) always: i64,
    pub(crate) unpruned: bool,
    pub(crate) compile_probe: bool,
    pub(crate) focus: i64,
    pub(crate) check_spacing: bool,
    pub(crate) raw_markers: HashSet<(i64, i64, i64)>,
    pub(crate) active_rows: &'a [i64],
    pub(crate) chain: bool,
    pub(crate) xu: bool,
    pub(crate) xu_tries: i64,
    pub(crate) stall: &'a [i64],
    pub(crate) wrtdb: &'a [i64],
    pub(crate) readb: &'a [i64],
    pub(crate) watdb: &'a [i64],
    pub(crate) flags: &'a [i64],
    pub(crate) guard: &'a [i64],
    pub(crate) gpred: &'a [i64],
    pub(crate) egrd: &'a [i64],
    pub(crate) cq: &'a [i64],
    pub(crate) cqs: &'a [i64],
    pub(crate) crq: &'a [i64],
    pub(crate) crqs: &'a [i64],
    pub(crate) crqr: &'a [i64],
    pub(crate) crqg: &'a [i64],
    pub(crate) cwr: &'a [i64],
    pub(crate) xrd: &'a [i64],
    pub(crate) ifk: &'a [i64],
    pub(crate) sbpid: &'a [i64],
    pub(crate) reads_off: &'a [i64],
    pub(crate) reads: &'a [i64],
    pub(crate) r_rawcid: &'a [i64],
    pub(crate) r_sbcid: &'a [i64],
    pub(crate) writes_off: &'a [i64],
    pub(crate) writes: &'a [i64],
    pub(crate) w_rawpid: &'a [i64],
    pub(crate) w_wawpid: &'a [i64],
    pub(crate) w_hbpid: &'a [i64],
    pub(crate) w_hbr_pid: &'a [i64],
    pub(crate) w_hbw_pid: &'a [i64],
    pub(crate) hb_off: &'a [i64],
    pub(crate) hb: &'a [i64],
    pub(crate) w_sbpid: &'a [i64],
    pub(crate) w_sbwpid: &'a [i64],
    pub(crate) fsig_id: &'a [i64],
    pub(crate) w_wawcid: &'a [i64],
    pub(crate) w_warcid: &'a [i64],
    pub(crate) w_ewarcid: &'a [i64],
    pub(crate) wreads_off: &'a [i64],
    pub(crate) wreads: &'a [i64],
    pub(crate) wr_warpid: &'a [i64],
    pub(crate) wr_ewarpid: &'a [i64],
    pub(crate) pw_off: &'a [i64],
    pub(crate) pw: &'a [i64],
    pub(crate) reg_kind: &'a [i64],
    pub(crate) if_floor: &'a [i64],
    pub(crate) if_max: &'a [i64],
    pub(crate) if_brk: &'a [i64],
    pub(crate) ord_row: &'a [i64],
    pub(crate) ord_forms_off: &'a [i64],
    pub(crate) ord_forms: &'a [i64],
    pub(crate) fwd_off: &'a [i64],
    pub(crate) fwd: &'a [i64],
    pub(crate) fwd_flt: &'a [i64],
    pub(crate) back_off: &'a [i64],
    pub(crate) back: &'a [i64],
    pub(crate) back_flt: &'a [i64],
    pub(crate) flt_tag: &'a [i64],
    pub(crate) jumps: Vec<(i64, i64)>,
    pub(crate) jopq: &'a [i64],
    pub(crate) of_idx: &'a [i64],
    pub(crate) of_cid: &'a [i64],
    pub(crate) of_cid2: &'a [i64],
    pub(crate) of_cq: &'a [i64],
    pub(crate) of_rows_off: &'a [i64],
    pub(crate) of_rows: &'a [i64],
    pub(crate) flt_sets: Vec<HashSet<i64>>,
    // the reach memo's points (Reach.jrows / Reach.pts)
    pub(crate) jrows: Vec<i64>,
    pub(crate) pts: Vec<i64>,
}

#[inline]
/// An offset section indexing ``len`` items: from 0, never down, to ``len``.
pub(crate) fn csr_ok(off: &[i64], len: usize) -> bool {
    !off.is_empty() && off[0] == 0 && off.windows(2).all(|w| w[0] <= w[1]) && off[off.len() - 1] as usize == len
}

pub(crate) fn csr<'a>(off: &'a [i64], data: &'a [i64], i: usize) -> &'a [i64] {
    &data[off[i] as usize..off[i + 1] as usize]
}

impl<'a> K<'a> {
    pub(crate) fn new(inp: &Input<'a>) -> Res<K<'a>> {
        let s = &inp.sec;
        let sc = s[S_SCALARS];
        if sc.len() < 13 {
            return refuse("layout: scalars");
        }
        if s[S_RAW_MARKERS].len() % 3 != 0 { return refuse("layout: RAW markers"); }
        let raw_markers = s[S_RAW_MARKERS].chunks_exact(3).map(|r| (r[0], r[1], r[2])).collect();
        let n = sc[SC_N] as usize;
        if sc[0] < 0 || sc[1] < 0 || sc[2] < 0 || sc[8] < 0
            || sc[11] < -1 || sc[11] >= n as i64
            || (sc.get(13).copied().unwrap_or(0) != 0 && sc[10] == 0) {
            return refuse("layout: focused or compiled options");
        }
        if s[S_ACTIVE_ROWS].len() != n { return refuse("layout: active source rows"); }
        let nregs = sc[SC_NREGS] as usize;
        let nflt = sc[SC_NFLT] as usize;
        let jr = s[S_JUMPS];
        let mut jumps = Vec::with_capacity(jr.len() / 2);
        for k in 0..jr.len() / 2 {
            jumps.push((jr[2 * k], jr[2 * k + 1]));
        }
        let flt_off = s[S_FLT_OFF];
        let flt = s[S_FLT];
        let mut flt_sets = Vec::with_capacity(nflt);
        for f in 0..nflt {
            flt_sets.push(csr(flt_off, flt, f).iter().copied().collect());
        }
        // Reach: jrows = sorted sources and opaque rows; pts = jrows + targets.
        let mut jrows: Vec<i64> = jumps.iter().map(|x| x.0).chain(s[S_JOPQ].iter().copied()).collect();
        jrows.sort_unstable();
        jrows.dedup();
        let mut pts: Vec<i64> = jrows.iter().copied().chain(jumps.iter().map(|x| x.1)).collect();
        pts.sort_unstable();
        pts.dedup();
        let k = K {
            n,
            nregs,
            passes: sc[SC_PASSES] as usize,
            hz: if sc[SC_HZ] < 0 { None } else { Some(sc[SC_HZ]) },
            always: sc[SC_ALWAYS],
            unpruned: sc[10] != 0,
            compile_probe: sc.get(13).copied().unwrap_or(0) != 0,
            focus: sc[11],
            check_spacing: sc[12] != 0,
            raw_markers,
            active_rows: s[S_ACTIVE_ROWS],
            chain: sc[SC_CHAIN] != 0,
            xu: sc[SC_XU] != 0,
            xu_tries: sc[SC_XU_TRIES],
            stall: s[S_STALL],
            wrtdb: s[S_WRTDB],
            readb: s[S_READB],
            watdb: s[S_WATDB],
            flags: s[S_FLAGS],
            guard: s[S_GUARD],
            gpred: s[S_GPRED],
            egrd: s[S_EGRD],
            cq: s[S_CQ],
            cqs: s[S_CQS],
            crq: s[S_CRQ],
            crqs: s[S_CRQS],
            crqr: s[S_CRQR],
            crqg: s[S_CRQG],
            cwr: s[S_CWR],
            xrd: s[S_XRD],
            ifk: s[S_IFK],
            sbpid: s[S_SBPID],
            reads_off: s[S_READS_OFF],
            reads: s[S_READS],
            r_rawcid: s[S_R_RAWCID],
            r_sbcid: s[S_R_SBCID],
            writes_off: s[S_WRITES_OFF],
            writes: s[S_WRITES],
            w_rawpid: s[S_W_RAWPID],
            w_wawpid: s[S_W_WAWPID],
            w_hbpid: s[S_W_HBPID],
            w_hbr_pid: s[S_W_HBR_PID],
            w_hbw_pid: s[S_W_HBW_PID],
            hb_off: s[S_HB_OFF],
            hb: s[S_HB],
            w_sbpid: s[S_W_SBPID],
            w_sbwpid: s[S_W_SBWPID],
            fsig_id: s[S_FSIG_ID],
            w_wawcid: s[S_W_WAWCID],
            w_warcid: s[S_W_WARCID],
            w_ewarcid: s[S_W_EWARCID],
            wreads_off: s[S_WREADS_OFF],
            wreads: s[S_WREADS],
            wr_warpid: s[S_WR_WARPID],
            wr_ewarpid: s[S_WR_EWARPID],
            pw_off: s[S_PW_OFF],
            pw: s[S_PW],
            reg_kind: s[S_REG_KIND],
            if_floor: s[S_IF_FLOOR],
            if_max: s[S_IF_MAX],
            if_brk: s[S_IF_BRK],
            ord_row: s[S_ORD_ROW],
            ord_forms_off: s[S_ORD_FORMS_OFF],
            ord_forms: s[S_ORD_FORMS],
            fwd_off: s[S_FWD_OFF],
            fwd: s[S_FWD],
            fwd_flt: s[S_FWD_FLT],
            back_off: s[S_BACK_OFF],
            back: s[S_BACK],
            back_flt: s[S_BACK_FLT],
            flt_tag: s[S_FLT_TAG],
            jumps,
            jopq: s[S_JOPQ],
            of_idx: s[S_OF_IDX],
            of_cid: s[S_OF_CID],
            of_cid2: s[S_OF_CID2],
            of_cq: s[S_OF_CQ],
            of_rows_off: s[S_OF_ROWS_OFF],
            of_rows: s[S_OF_ROWS],
            flt_sets,
            jrows,
            pts,
        };
        for v in [
            k.stall, k.wrtdb, k.readb, k.watdb, k.flags, k.guard, k.gpred, k.egrd, k.cq, k.cqs, k.crq, k.crqs,
            k.crqr, k.crqg, k.cwr, k.xrd, k.ifk, k.sbpid, k.fsig_id,
        ] {
            if v.len() != n {
                return refuse("layout: a row section is not n long");
            }
        }
        for v in [k.reads_off, k.writes_off, k.wreads_off, k.pw_off, k.fwd_off, k.back_off] {
            if v.len() != n + 1 {
                return refuse("layout: an offset section is not n + 1 long");
            }
        }
        // Every CSR offset section indexes its data exactly and every per-slot
        // section has one entry per slot (zeroed write offsets answered no slots).
        for (off, len) in [
            (k.reads_off, k.reads.len()),
            (k.writes_off, k.writes.len()),
            (k.wreads_off, k.wreads.len()),
            (k.pw_off, k.pw.len()),
            (k.fwd_off, k.fwd.len()),
            (k.back_off, k.back.len()),
            (k.ord_forms_off, k.ord_forms.len()),
            (k.of_rows_off, k.of_rows.len()),
        ] {
            if !csr_ok(off, len) {
                return refuse("layout: an offset section does not index its data");
            }
        }
        let (nr, nw, nwr) = (k.reads.len(), k.writes.len(), k.wreads.len());
        if k.r_rawcid.len() != nr
            || k.r_sbcid.len() != nr
            || [k.w_rawpid, k.w_wawpid, k.w_wawcid, k.w_warcid, k.w_ewarcid].iter().any(|v| v.len() != nw)
            || k.wr_warpid.len() != nwr
            || k.wr_ewarpid.len() != nwr
            || k.fwd_flt.len() != k.fwd.len()
            || k.back_flt.len() != k.back.len()
        {
            return refuse("layout: a per-slot section is not one per slot");
        }
        if k.reg_kind.len() != nregs || k.of_idx.len() != 4 * nregs + 1 {
            return refuse("layout: register sections");
        }
        // floor_bound's tables: per write slot its two producer ids, per register its
        // rows as (class, row, consumer id) triples.
        let nw = k.writes.len();
        if k.w_hbpid.len() != nw
            || k.w_hbr_pid.len() != nw
            || k.w_hbw_pid.len() != nw
            || k.w_sbpid.len() != nw
            || k.w_sbwpid.len() != nw
        {
            return refuse("layout: a write-slot section is not one per write");
        }
        if k.hb_off.len() != nregs + 1 || k.hb_off[0] != 0 || k.hb_off[nregs] as usize != k.hb.len() {
            return refuse("layout: floor_bound's register offsets");
        }
        for x in 0..nregs {
            let (a, b) = (k.hb_off[x], k.hb_off[x + 1]);
            if b < a || (b - a) % 3 != 0 {
                return refuse("layout: floor_bound's rows are not triples");
            }
        }
        for t in k.hb.chunks(3) {
            if !(t[0] == 0 || t[0] == 1) || t[1] < 0 || t[1] as usize >= n {
                return refuse("layout: a floor_bound row out of range");
            }
        }
        Ok(k)
    }

    #[inline]
    pub(crate) fn fl(&self, i: usize, f: i64) -> bool {
        self.flags[i] & f != 0
    }
    #[inline]
    pub(crate) fn wreads(&self, i: usize) -> &'a [i64] {
        csr(self.wreads_off, self.wreads, i)
    }
    /// The slot of register r among row p's writes (its first).
    pub(crate) fn wslot(&self, p: usize, r: i64) -> Res<usize> {
        let a = self.writes_off[p] as usize;
        let b = self.writes_off[p + 1] as usize;
        for k in a..b {
            if self.writes[k] == r {
                return Ok(k);
            }
        }
        refuse("shape: a window's producer does not write its register")
    }
    pub(crate) fn wrslot(&self, p: usize, r: i64) -> Res<usize> {
        let a = self.wreads_off[p] as usize;
        let b = self.wreads_off[p + 1] as usize;
        for k in a..b {
            if self.wreads[k] == r {
                return Ok(k);
            }
        }
        refuse("shape: a reader's window is not one of its reads")
    }
}

/// verify_schedule._reach (reenter_row's fixed point).
pub(crate) fn reach_fix(k: &K, p: i64, x: i64) -> (Option<i64>, bool) {
    let mut lo = p;
    let mut hi: Option<i64> = None;
    let mut grew = true;
    while grew {
        grew = false;
        for &(s, d) in &k.jumps {
            if lo <= s && s < x {
                if d < lo {
                    lo = d;
                    grew = true;
                } else if d > x && hi.is_none_or(|h| d < h) {
                    hi = Some(d);
                    grew = true;
                }
            } else if let Some(h) = hi {
                if s >= h {
                    if x < d && d < h {
                        hi = Some(d);
                        grew = true;
                    } else if d < lo {
                        lo = d;
                        grew = true;
                    }
                }
            }
        }
    }
    for &o in k.jopq {
        if (lo <= o && o < x) || hi.is_some_and(|h| o >= h) {
            return (None, true);
        }
    }
    (hi, false)
}

/// verify_schedule.Reach.__call__ plus verify_kernel's per-(p, x) memo.
pub(crate) struct Reach {
    pub(crate) memo: HashMap<(i64, usize, bool), (Option<i64>, bool)>,
    pub(crate) reent: HashMap<(i64, i64), Option<i64>>,
}

impl Reach {
    pub(crate) fn new() -> Reach {
        Reach { memo: HashMap::default(), reent: HashMap::default() }
    }
    pub(crate) fn reenter(&mut self, k: &K, p: i64, x: i64) -> Option<i64> {
        if let Some(v) = self.reent.get(&(p, x)) {
            return *v;
        }
        let v = self.call(k, p, x);
        self.reent.insert((p, x), v);
        v
    }
    pub(crate) fn call(&mut self, k: &K, p: i64, x: i64) -> Option<i64> {
        // reenter_row: no edges at all -> None.
        let jr = &k.jrows;
        let j = jr.partition_point(|&v| v < p);
        if j == jr.len() || jr[j] >= x {
            return None;
        }
        let pts = &k.pts;
        let xi = pts.partition_point(|&v| v < x);
        let key = (jr[j], xi, xi < pts.len() && pts[xi] == x);
        let got = match self.memo.get(&key) {
            Some(g) => *g,
            None => {
                let g = reach_fix(k, jr[j], x);
                self.memo.insert(key, g);
                g
            }
        };
        if got.1 {
            Some(x + 1)
        } else {
            got.0
        }
    }
}

pub(crate) struct Floors {
    pub(crate) cb: Cb,
    pub(crate) compile_probe: bool,
    pub(crate) plan: Vec<[i64;7]>,
    pub(crate) memo: HashMap<(i32, i64, i64, i8, i8), i64>,
    pub(crate) asked: u64,
    pub(crate) cb_ns: u128,
}

impl Floors {
    /// The floor of ``kind`` for (producer id, consumer id, clean, chain), asked of
    /// Python with representative rows on a miss.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get(&mut self, kind: i32, pid: i64, cid: i64, clean: bool, chain: i8, p: i64, c: i64, r: i64) -> Res<Option<i64>> {
        let key = (kind, pid, cid, clean as i8, chain);
        let v = match self.memo.get(&key) {
            Some(v) => *v,
            None => {
                self.asked += 1;
                let t0 = std::time::Instant::now();
                let mut slot: i64 = ERR;
                if self.compile_probe {
                    slot = (1i64 << 50) + self.plan.len() as i64;
                    self.plan.push([kind as i64,p,c,r,clean as i64,chain as i64,slot]);
                } else {
                    unsafe { (self.cb)(kind, p, c, r, clean as i32, chain as i32, &mut slot) };
                }
                let v = slot;
                self.cb_ns += t0.elapsed().as_nanos();
                if v == ERR {
                    return refuse("callback: a floor raised or is not a small int");
                }
                self.memo.insert(key, v);
                v
            }
        };
        Ok(if v == NONE { None } else { Some(v) })
    }
}

/// floor_bound's ``bound`` for producer row ``p`` (write slot ``slot``) and
/// register ``r``: the largest ``floor_of(cls, p, r, c, clean)`` over the rows
/// floor_bound keeps for ``r`` (RAW readers, then WAW writers), clean then
/// covered; None counts for nothing and the bound starts at 0.
pub(crate) fn bound_of(k: &K, floors: &mut Floors, slot: usize, p: i64, r: i64) -> Res<i64> {
    if k.unpruned { return Ok(k.always); }
    let ru = r as usize;
    if r < 0 || ru + 1 >= k.hb_off.len() {
        return refuse("shape: a bound's register is out of range");
    }
    let rows = &k.hb[k.hb_off[ru] as usize..k.hb_off[ru + 1] as usize];
    let (pr, pw) = (k.w_hbr_pid[slot], k.w_hbw_pid[slot]);
    let mut got = 0i64;
    for t in rows.chunks(3) {
        let (kind, pid) = if t[0] == 0 { (K_HBF_RAW, pr) } else { (K_HBF_WAW, pw) };
        for clean in [true, false] {
            if let Some(v) = floors.get(kind, pid, t[2], clean, 0, p, t[1], r)? {
                if v > got {
                    got = v;
                }
            }
        }
    }
    Ok(got)
}

/// Hash-consed routes: (parent route, (source, target)), so equal routes share
/// an id (``skipped`` compares them by value).
pub(crate) struct Routes {
    // (parent, source, target); 0 is None.
    pub(crate) nodes: Vec<(u32, i32, i32)>,
    pub(crate) ids: HashMap<(u32, i32, i32), u32>,
}

impl Routes {
    pub(crate) fn new() -> Routes {
        Routes { nodes: vec![(0, 0, 0)], ids: HashMap::default() }
    }
    pub(crate) fn push(&mut self, parent: u32, s: i64, d: i64) -> u32 {
        let key = (parent, s as i32, d as i32);
        if let Some(&id) = self.ids.get(&key) {
            return id;
        }
        self.nodes.push(key);
        let id = (self.nodes.len() - 1) as u32;
        self.ids.insert(key, id);
        id
    }
    /// The route's hops, from its first to its last.
    pub(crate) fn hops(&self, mut id: u32) -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        while id != 0 {
            let (p, s, d) = self.nodes[id as usize];
            out.push((s, d));
            id = p;
        }
        out.reverse();
        out
    }
}
