use crate::*;

#[derive(Clone)]
pub(crate) struct Ev {
    pub(crate) kind: u8,
    pub(crate) b: u8,
    pub(crate) pos: u32,
    pub(crate) age: i64,
    pub(crate) root: u32,
    pub(crate) grp: u32,
    pub(crate) regs: u32,
    pub(crate) guard: u32,
    pub(crate) fu: bool,
    pub(crate) cov: bool,
    pub(crate) sibw: bool,
    pub(crate) taint: bool,
    pub(crate) sync: bool,
    pub(crate) prw: bool,
    pub(crate) xcu: bool,
    pub(crate) sib: i32,
    pub(crate) seq: i64,
    pub(crate) gone: bool, // retired: the touch index drops it (never frozen)
}

impl Ev {
    pub(crate) fn new(kind: u8, b: u8, pos: u32, root: u32, grp: u32, regs: u32, guard: u32, seq: i64) -> Ev {
        Ev {
            kind,
            b,
            pos,
            age: 0,
            root,
            grp,
            regs,
            guard,
            fu: false,
            cov: false,
            sibw: false,
            taint: false,
            sync: false,
            prw: false,
            xcu: false,
            sib: -1,
            seq,
            gone: false,
        }
    }
}

/// One frozen event: the 14 fields (age capped) and its sib's coord.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct Rep {
    pub(crate) kind: u8,
    pub(crate) pos: u32,
    pub(crate) age: i64,
    pub(crate) root: u32,
    pub(crate) grp: u32,
    pub(crate) regs: u32,
    pub(crate) guard: u32,
    pub(crate) flags: u8, // fu cov sibw taint sync prw xcu
    pub(crate) sib: Option<(u8, u32)>,
}

pub(crate) const FL_FU: u8 = 1;
pub(crate) const FL_COV: u8 = 2;
pub(crate) const FL_SIBW: u8 = 4;
pub(crate) const FL_TAINT: u8 = 8;
pub(crate) const FL_SYNC: u8 = 16;
pub(crate) const FL_PRW: u8 = 32;
pub(crate) const FL_XCU: u8 = 64;

pub(crate) fn ev_flags(e: &Ev) -> u8 {
    (e.fu as u8) * FL_FU
        | (e.cov as u8) * FL_COV
        | (e.sibw as u8) * FL_SIBW
        | (e.taint as u8) * FL_TAINT
        | (e.sync as u8) * FL_SYNC
        | (e.prw as u8) * FL_PRW
        | (e.xcu as u8) * FL_XCU
}

/// A frozen state: (ever, the seven per-index rep lists, seq order), the
/// lists flattened; its Fx hash is computed once (`seal`).
#[derive(Clone)]
pub(crate) struct State {
    pub(crate) h: u64,
    pub(crate) ever: u32,
    pub(crate) lens: [u32; 7],
    pub(crate) reps: Vec<Rep>,
    pub(crate) order: Vec<(u8, u32)>,
}

impl PartialEq for State {
    fn eq(&self, o: &State) -> bool {
        self.h == o.h && self.ever == o.ever && self.lens == o.lens && self.reps == o.reps && self.order == o.order
    }
}
impl Eq for State {}
impl std::hash::Hash for State {
    fn hash<H: Hasher>(&self, st: &mut H) {
        st.write_u64(self.h)
    }
}

impl State {
    pub(crate) fn seal(mut self) -> State {
        use std::hash::Hash;
        let mut f = Fx::default();
        self.ever.hash(&mut f);
        self.lens.hash(&mut f);
        self.reps.hash(&mut f);
        self.order.hash(&mut f);
        self.h = f.finish();
        self
    }
    pub(crate) fn starts(&self) -> [usize; 8] {
        let mut s = [0usize; 8];
        for b in 0..7 {
            s[b + 1] = s[b] + self.lens[b] as usize;
        }
        s
    }
}

pub(crate) fn empty_state() -> State {
    State { h: 0, ever: 0, lens: [0; 7], reps: Vec::new(), order: Vec::new() }.seal()
}

/// Register tuples, interned (an event's regs; equal tuples, one id).
pub(crate) struct Regs {
    pub(crate) tab: Vec<Vec<u32>>,
    pub(crate) ids: HashMap<Vec<u32>, u32>,
}

impl Regs {
    pub(crate) fn new() -> Regs {
        let mut r = Regs { tab: Vec::new(), ids: HashMap::default() };
        r.intern(Vec::new());
        r
    }
    pub(crate) fn intern(&mut self, v: Vec<u32>) -> u32 {
        if let Some(&id) = self.ids.get(&v) {
            return id;
        }
        let id = self.tab.len() as u32;
        self.tab.push(v.clone());
        self.ids.insert(v, id);
        id
    }
    pub(crate) fn get(&self, id: u32) -> &[u32] {
        &self.tab[id as usize]
    }
}


pub(crate) fn freeze(ar: &[Ev], pend: &[Vec<usize>; 7], ever: u32, extra: i64, cap: i64) -> State {
    let mut lens = [0u32; 7];
    let mut reps: Vec<Rep> = Vec::new();
    let mut kept: Vec<usize> = Vec::new(); // arena index of each kept rep
    let mut hassib = false;
    let mut rs: Vec<Rep> = Vec::new();
    for b in 0..7 {
        let lst = &pend[b];
        if lst.is_empty() {
            continue;
        }
        rs.clear();
        rs.extend(lst.iter().map(|&x| {
            let e = &ar[x];
            let a = e.age + extra;
            Rep {
                kind: e.kind,
                pos: e.pos,
                age: if a < cap { a } else { cap },
                root: e.root,
                grp: e.grp,
                regs: e.regs,
                guard: e.guard,
                flags: ev_flags(e),
                sib: None,
            }
        }));
        let n = rs.len();
        let free = |ix: usize| ar[lst[ix]].sib < 0;
        if (0..n).any(|ix| !free(ix)) {
            hassib = true;
        }
        // a sib-free rep equal to a LATER sib-free one is dropped (the
        // latest occurrence is kept); a sib event is never dropped
        let dup: Vec<bool> = if n <= 16 {
            (0..n).map(|ix| free(ix) && (ix + 1..n).any(|jx| free(jx) && rs[jx] == rs[ix])).collect()
        } else {
            let mut last: HashMap<&Rep, usize> = HashMap::with_capacity_and_hasher(n, Default::default());
            for ix in 0..n {
                if free(ix) {
                    last.insert(&rs[ix], ix);
                }
            }
            (0..n).map(|ix| free(ix) && last[&rs[ix]] != ix).collect()
        };
        let before = reps.len();
        for ix in 0..n {
            if !dup[ix] {
                reps.push(rs[ix].clone());
                kept.push(lst[ix]);
            }
        }
        lens[b] = (reps.len() - before) as u32;
    }
    let mut starts = [0usize; 8];
    for b in 0..7 {
        starts[b + 1] = starts[b] + lens[b] as usize;
    }
    let mut seqs: Vec<(i64, (u8, u32))> = Vec::with_capacity(reps.len());
    for b in 0..7 {
        for k in starts[b]..starts[b + 1] {
            seqs.push((ar[kept[k]].seq, (b as u8, (k - starts[b]) as u32)));
        }
    }
    if hassib {
        let mut coord: HashMap<usize, (u8, u32)> = HashMap::default();
        for b in 0..7 {
            for k in starts[b]..starts[b + 1] {
                coord.insert(kept[k], (b as u8, (k - starts[b]) as u32));
            }
        }
        for k in 0..reps.len() {
            let s = ar[kept[k]].sib;
            if s >= 0 {
                reps[k].sib = Some(coord[&(s as usize)]);
            }
        }
    }
    // (seq, coord) pairs are distinct: an unstable sort gives the same order
    seqs.sort_unstable();
    State { h: 0, ever, lens, reps, order: seqs.into_iter().map(|(_, c)| c).collect() }.seal()
}

pub(crate) fn thaw(st: &State, ar: &mut Vec<Ev>, pend: &mut [Vec<usize>; 7]) -> i64 {
    ar.clear();
    let sts = st.starts();
    for b in 0..7 {
        pend[b].clear();
        for r in &st.reps[sts[b]..sts[b + 1]] {
            let mut e = Ev::new(r.kind, b as u8, r.pos, r.root, r.grp, r.regs, r.guard, 0);
            e.age = r.age;
            e.fu = r.flags & FL_FU != 0;
            e.cov = r.flags & FL_COV != 0;
            e.sibw = r.flags & FL_SIBW != 0;
            e.taint = r.flags & FL_TAINT != 0;
            e.sync = r.flags & FL_SYNC != 0;
            e.prw = r.flags & FL_PRW != 0;
            e.xcu = r.flags & FL_XCU != 0;
            ar.push(e);
            pend[b].push(ar.len() - 1);
        }
    }
    // the arena index of rep (b, ix) is sts[b] + ix
    for k in 0..st.reps.len() {
        if let Some((sb, si)) = st.reps[k].sib {
            ar[k].sib = (sts[sb as usize] + si as usize) as i32;
        }
    }
    for (rank, &(b, ix)) in st.order.iter().enumerate() {
        ar[sts[b as usize] + ix as usize].seq = rank as i64;
    }
    st.order.len() as i64
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct JKey {
    pub(crate) kind: u8,
    pub(crate) pos: u32,
    pub(crate) root: u32,
    pub(crate) grp: u32,
    pub(crate) regs: u32,
    pub(crate) guard: u32,
}

/// `_CfgJoinAcc`: the running widening join of the states added.
pub(crate) struct JoinAcc {
    pub(crate) ever: u32,
    pub(crate) maps: [HashMap<JKey, [i64; 7]>; 7], // age fu cov sibw sync prw xcu
    pub(crate) order: [Vec<JKey>; 7],
    pub(crate) added: HashSet<u32>, // state ids already folded in (folding one again changes nothing)
    pub(crate) out: Option<u32>,
}

impl JoinAcc {
    pub(crate) fn new() -> JoinAcc {
        JoinAcc {
            ever: 0,
            maps: Default::default(),
            order: Default::default(),
            added: HashSet::default(),
            out: None,
        }
    }

    pub(crate) fn add(&mut self, sid: u32, st: &State) -> bool {
        if !self.added.insert(sid) {
            return false;
        }
        let mut changed = false;
        let ever = self.ever | st.ever;
        if ever != self.ever {
            self.ever = ever;
            changed = true;
        }
        let sts = st.starts();
        for b in 0..7 {
            for rep in &st.reps[sts[b]..sts[b + 1]] {
                let key = JKey { kind: rep.kind, pos: rep.pos, root: rep.root, grp: rep.grp, regs: rep.regs, guard: rep.guard };
                let f = |m: u8| (rep.flags & m != 0) as i64;
                match self.maps[b].get_mut(&key) {
                    None => {
                        let order = &mut self.order[b];
                        let kk = (key.pos, key.kind);
                        let at = order.partition_point(|k| (k.pos, k.kind) <= kk);
                        order.insert(at, key.clone());
                        self.maps[b].insert(key, [rep.age, f(FL_FU), f(FL_COV), f(FL_SIBW), f(FL_SYNC), f(FL_PRW), f(FL_XCU)]);
                        changed = true;
                    }
                    Some(old) => {
                        let mut kc = false;
                        if rep.age < old[0] {
                            old[0] = rep.age;
                            kc = true;
                        }
                        for (slot, m) in [(1usize, FL_FU), (2, FL_COV), (3, FL_SIBW), (4, FL_SYNC), (6, FL_XCU)] {
                            if old[slot] != 0 && f(m) == 0 {
                                old[slot] = 0;
                                kc = true;
                            }
                        }
                        if old[5] == 0 && f(FL_PRW) != 0 {
                            old[5] = 1;
                            kc = true;
                        }
                        if kc {
                            changed = true;
                        }
                    }
                }
            }
        }
        if changed {
            self.out = None;
        }
        changed
    }

    pub(crate) fn state(&self) -> State {
        let mut lens = [0u32; 7];
        let mut reps: Vec<Rep> = Vec::new();
        let mut coords: Vec<(u32, u8, u8, (u8, u32))> = Vec::new();
        for b in 0..7 {
            lens[b] = self.order[b].len() as u32;
            for (ix, key) in self.order[b].iter().enumerate() {
                let v = &self.maps[b][key];
                let flags = (v[1] != 0) as u8 * FL_FU
                    | (v[2] != 0) as u8 * FL_COV
                    | (v[3] != 0) as u8 * FL_SIBW
                    | FL_TAINT
                    | (v[4] != 0) as u8 * FL_SYNC
                    | (v[5] != 0) as u8 * FL_PRW
                    | (v[6] != 0) as u8 * FL_XCU;
                reps.push(Rep {
                    kind: key.kind,
                    pos: key.pos,
                    age: v[0],
                    root: key.root,
                    grp: key.grp,
                    regs: key.regs,
                    guard: key.guard,
                    flags,
                    sib: None,
                });
                coords.push((key.pos, b as u8, key.kind, (b as u8, ix as u32)));
            }
        }
        coords.sort();
        State { h: 0, ever: self.ever, lens, reps, order: coords.into_iter().map(|c| c.3).collect() }.seal()
    }
}

pub(crate) struct Interner<T: std::hash::Hash + Eq> {
    pub(crate) tab: Vec<Rc<T>>,
    pub(crate) ids: HashMap<Rc<T>, u32>,
}

impl<T: std::hash::Hash + Eq> Interner<T> {
    pub(crate) fn new() -> Self {
        Interner { tab: Vec::new(), ids: HashMap::default() }
    }
    pub(crate) fn intern(&mut self, v: T) -> u32 {
        if let Some(&id) = self.ids.get(&v) {
            return id;
        }
        let rc = Rc::new(v);
        let id = self.tab.len() as u32;
        self.tab.push(rc.clone());
        self.ids.insert(rc, id);
        id
    }
    pub(crate) fn get(&self, id: u32) -> &T {
        &self.tab[id as usize]
    }
}

