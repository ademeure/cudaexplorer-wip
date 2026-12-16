//! The reference's `ReturnProof` (sass-isa/tools/stall/barrier_flow.py:582-944): does a callee's RET return below the
//! CALLs of that callee? The walks assume so, which holds only when every CALL bakes the RET's register with its
//! successor's address (`MOV Rn, <row after the CALL>` in the CALL's straight run), every path from the callee's entry
//! carries that register to the RET unwritten, and code enters the callee only through its CALLs. A RET the proof
//! fails lands anywhere (`cfg.unknown_transfers`' `unproven`, sass_sched/cfg.py:1034-1061).
//!
//! The return address moves as the reference moves it: through a `MOV Rd, Rs` or `IMAD.MOV Rd, RZ, RZ, Rs` copy
//! (`_COPY_RE`), and through a 32-bit stack slot at a literal offset from R1, which a caller may spill it to above its
//! CALL and a callee may store it to and load it back from (`local_access`, `_carriers`). A slot does not survive a
//! row that writes R1 or a CALL. The decoder hands both over as `TypedInst::carrier_move`.
//!
//! A row whose register writes no evidence attests (`RW_UNATTESTED`, `RW_RULE_GUESSED`) writes what the decoder's
//! guess names and every register it reads, as the reference reads such a row through its rules' guess.
//!
//! This port keeps every condition that makes the reference's proof fail, and leaves out one way the reference proves
//! a RET, so it proves no RET the reference does not: a nested CALL's writes include its callee's rows past a CALL
//! that never returns. That only makes a RET land that the reference may prove.
//!
//! The reference's walk also stops below a CALL whose callee never returns (`call_never_returns`), so a RET it
//! reaches only past one is never proven. The dataflow here walks past every CALL, which only drops what it holds,
//! and a RET is proven only when a path reaches it that passes no CALL whose callee may never return
//! (`reached_past_returning_calls`).
//!
//! The reference does not read the label of a BSSY that prints a predicate before its barrier (`BSSY !P1, B0, 0x60`,
//! `BSSY !PT, B0, 0x60`: `BSSY_RE` wants the B-register first), and the decoder resolves it. This proof keeps that
//! label only where it makes a proof fail: it starts a straight run, it ends a bake's walk up from a CALL, and it
//! counts as a landing, in a callee from outside too. No BSYNC or BREAK resumes at it, so a callee's region is the
//! reference's, and a callee that holds such a BSSY may return for all the proof knows (`may_return` is None), so
//! `definitely_never_returns` answers no (`label_unread`).

use ahash::AHashMap;
use sass_ir::{AccessKind, CarrierMove, CellId, FlowKind, Guard, InstFlags, TypedInst};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// The roots the proof tells apart (barrier_flow's `roots`, where a transfer that can never transfer reads as a NOP).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Root {
    Ret,
    Exit,
    Kill,
    /// `BPT.TRAP`
    Trap,
    Break,
    Bsync,
    EndCollective,
    /// `WARPSYNC.COLLECTIVE`
    Collective,
    Indirect,
    Branch,
    Call,
    Bssy,
    Other,
}

fn root_of(inst: &TypedInst) -> Root {
    if inst.guard.is_never() {
        return Root::Other;
    }
    let dead = inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
    match inst.flow {
        FlowKind::Ret if !dead => Root::Ret,
        FlowKind::Exit if !dead => Root::Exit,
        FlowKind::Trap if !dead && inst.mnemonic == "KILL" => Root::Kill,
        FlowKind::Trap if !dead && inst.mnemonic == "BPT" && inst.full_sig.contains(".TRAP") => Root::Trap,
        FlowKind::Sync => Root::Bsync,
        FlowKind::CollectiveEnd => Root::EndCollective,
        FlowKind::CollectiveStart if inst.full_sig.contains(".COLLECTIVE") => Root::Collective,
        FlowKind::IndirectBranch if !dead => Root::Indirect,
        FlowKind::Branch { .. } if !dead => Root::Branch,
        FlowKind::Call if !dead => Root::Call,
        FlowKind::SetSync => Root::Bssy,
        _ if inst.mnemonic == "BREAK" => Root::Break,
        _ => Root::Other,
    }
}

/// `rsi_core.sass_text.may_fall_through`: a guard or predicate operand that may be false, or a `.DIV`/`.CONV` branch.
fn may_fall_through(inst: &TypedInst) -> bool {
    inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE)
        || inst.flags.contains(InstFlags::BRANCH_CONDITIONAL)
        || inst.guard.may_skip()
        || matches!(inst.flow, FlowKind::Branch { conditional: true })
        || inst.uses().any(|a| !a.port.is_guard() && matches!(a.cell, CellId::Pred(_) | CellId::UPred(_)))
}

/// barrier_flow's `_falls_through` for one row: False for a BRA, JMP, indirect branch, EXIT, RET or KILL that always
/// transfers.
fn row_falls_through(inst: &TypedInst) -> bool {
    match root_of(inst) {
        Root::Branch | Root::Indirect | Root::Exit | Root::Ret | Root::Kill => may_fall_through(inst),
        _ => true,
    }
}

/// `_collective_regions`' `own` (barrier_flow.py:314-365): for each live ENDCOLLECTIVE row, the WARPSYNC.COLLECTIVE
/// rows W whose regions hold it, or None when none does. W holds E when W's walk may reach E and W < E < W's label.
/// The walk follows a row's fall-through and the row a branch, CALL or W names, and a BSYNC, RET, ENDCOLLECTIVE,
/// indirect branch or transfer that names no row reaches every row. E gets None when a W that may reach it has no
/// label, or, stricter than the reference, a label at or above itself. `target` gives the row a branch or W names, and
/// `call_target` the row a CALL enters.
pub(crate) fn collective_holders(
    insts: &[TypedInst],
    target: impl Fn(usize) -> Option<usize>,
    call_target: impl Fn(usize) -> Option<usize>,
) -> AHashMap<usize, Option<Vec<usize>>> {
    let n = insts.len();
    let roots: Vec<Root> = insts.iter().map(root_of).collect();
    let mut own: AHashMap<usize, Option<Vec<usize>>> =
        (0..n).filter(|&k| roots[k] == Root::EndCollective).map(|k| (k, None)).collect();
    if own.is_empty() {
        return own;
    }
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut anyw = vec![false; n];
    for k in 0..n {
        if k + 1 < n && row_falls_through(&insts[k]) {
            succ[k].push(k + 1);
        }
        let named = match roots[k] {
            Root::Indirect | Root::Bsync | Root::Ret | Root::EndCollective => None,
            Root::Branch | Root::Collective => Some(target(k)),
            Root::Call => Some(call_target(k)),
            _ => continue,
        };
        match named.flatten().filter(|&j| j < n) {
            Some(j) => succ[k].push(j),
            None => anyw[k] = true,
        }
    }
    // the rows a walk from `w` reaches, or None once it meets a row that reaches every row
    let reach = |w: usize| -> Option<Vec<bool>> {
        let mut seen = vec![false; n];
        let mut stack = vec![w];
        while let Some(q) = stack.pop() {
            if std::mem::replace(&mut seen[q], true) {
                continue;
            }
            if anyw[q] {
                return None;
            }
            stack.extend(succ[q].iter().copied());
        }
        Some(seen)
    };
    let regions: Vec<(usize, Option<usize>, Option<Vec<bool>>)> = (0..n)
        .filter(|&k| roots[k] == Root::Collective)
        .map(|w| (w, target(w).filter(|&l| l > w), reach(w)))
        .collect();
    for (&e, slot) in own.iter_mut() {
        let by: Vec<&(usize, Option<usize>, Option<Vec<bool>>)> =
            regions.iter().filter(|(_, _, rows)| rows.as_ref().map_or(true, |v| v[e])).collect();
        if by.iter().any(|(_, label, _)| label.is_none()) {
            continue;
        }
        let held: Vec<usize> =
            by.iter().filter(|(w, label, _)| *w < e && label.is_some_and(|l| e < l)).map(|(w, ..)| *w).collect();
        if !held.is_empty() {
            *slot = Some(held);
        }
    }
    own
}

/// A BSSY whose label the reference's proof does not read: `BSSY_RE` (barrier_flow.py:23) matches a BSSY only when
/// the barrier is its first operand, so `_prepare` gives one that prints a predicate first no target
/// (barrier_flow.py:622-625). That is `BSSY !P1, B0, 0x60`, and `BSSY !PT, B0, 0x60` as well, whose predicate is no
/// cell. The decoder flags such a row `BSSY_LABEL_UNREAD`, which the BSYNC pairing reads too.
fn label_unread(inst: &TypedInst) -> bool {
    inst.flow == FlowKind::SetSync && inst.flags.contains(InstFlags::BSSY_LABEL_UNREAD)
}

/// The register a RET returns through, as `_RET_RE` reads `RET.REL.NODEC R20 0x0`: None when it names none, or when
/// a predicate operand or a uniform register comes first, which that pattern does not match either.
pub(crate) fn ret_register(inst: &TypedInst) -> Option<u8> {
    let mut reg: Option<u8> = None;
    for a in inst.uses().filter(|a| !a.port.is_guard()) {
        match a.cell {
            CellId::Reg(r) => reg = Some(reg.map_or(r, |x| x.min(r))),
            CellId::UReg(_) | CellId::Pred(_) | CellId::UPred(_) => return None,
            _ => {}
        }
    }
    reg
}

/// cfg.py:1055-1061 (`_returns_from_first_pc`): a callee's `RET.REL` whose base is not the function's first pc returns
/// outside the baked rows, so it lands anywhere whatever the proof says. The word holds the base once, as the row's
/// address plus its offset, the way the decoder reads a relative transfer's literal. The reference reads texts, which
/// spell that one base as the pc (nvdisasm) or as the displacement from the RET (our decoder), so it accepts
/// `first in (lit, pc + lit)`. The second reading is not copied onto the word: it would take a base of minus the
/// RET's own pc for the first pc, which the reference lands on the assembler's `--sched`.
pub(crate) fn ret_rel_base_ok(insts: &[TypedInst], i: usize) -> bool {
    let inst = &insts[i];
    match inst.branch_target {
        Some(off) if inst.full_sig.contains(".REL") => inst.addr as i128 + off as i128 == insts[0].addr as i128,
        _ => true,
    }
}

/// A set of the vector registers R0..R254.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Regs([u64; 4]);

impl Regs {
    fn insert(&mut self, r: u8) {
        self.0[(r >> 6) as usize] |= 1u64 << (r & 63);
    }
    fn contains(&self, r: u8) -> bool {
        self.0[(r >> 6) as usize] & (1u64 << (r & 63)) != 0
    }
    fn union(self, o: Regs) -> Regs {
        Regs(std::array::from_fn(|k| self.0[k] | o.0[k]))
    }
}

/// What a carrier holds on every path: the return address every CALL baked, or a literal the callee MOVs itself.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Held {
    Ra,
    Lit(u64),
}

/// What may hold the return address: a vector register, or the 32-bit local-stack slot at R1 plus an offset
/// (`slot_name`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Carrier {
    Reg(u8),
    Slot(u32),
}

/// `_without_slots`: drop the slots an access of `width` bytes at R1 + `off` touches, every slot when `off` is None
/// (`slot_overlaps`).
fn drop_slots<V>(held: &mut BTreeMap<Carrier, V>, off: Option<u32>, width: u8) {
    held.retain(|c, _| match (*c, off) {
        (Carrier::Reg(_), _) => true,
        (Carrier::Slot(_), None) => false,
        (Carrier::Slot(s), Some(o)) => !((o as u64) < s as u64 + 4 && (s as u64) < o as u64 + width as u64),
    });
}

pub(crate) struct ReturnProof<'a> {
    insts: &'a [TypedInst],
    row_of_addr: &'a AHashMap<u64, u32>,
    roots: Vec<Root>,
    /// `may_fall_through` of each row.
    cond: Vec<bool>,
    /// The row each branch, collective, BSSY and CALL names, for the rows that may transfer.
    tgt_of: Vec<Option<usize>>,
    /// The rows a jump table's or a collective's landing enters from each row (`jumps`).
    jumps: Vec<(usize, Vec<usize>)>,
    /// A row lands anywhere (a register-target CALL): no callee is entered only by its CALLs.
    anywhere: bool,
    /// The first rows of straight runs (`starts`).
    starts: Vec<bool>,
    /// `(row, label)` of each BSSY in `tgt_of` whose label the reference reads (`label_unread` names the rest of them).
    bssy_tgts: Vec<(usize, usize)>,
    coll_rows: Vec<usize>,
    coll_tgts: Vec<(usize, usize)>,
    /// The CALL rows of each callee entry.
    callers: AHashMap<usize, Vec<usize>>,
    /// The CALL rows whose target `tgt_of` does not name (never running, or not resolved).
    unresolved_calls: usize,
    regions: AHashMap<usize, Option<Rc<Vec<bool>>>>,
    entered_by_calls_memo: AHashMap<usize, bool>,
    carriers_memo: AHashMap<usize, BTreeSet<Carrier>>,
    call_writes_memo: AHashMap<usize, Option<Regs>>,
    memo: AHashMap<(usize, usize), bool>,
}

impl<'a> ReturnProof<'a> {
    /// `tgt_of`: the row each live branch, collective, BSSY and resolved CALL names. `jumps`: each row's landings
    /// that no `tgt_of` names. `anywhere`: a row may land on any row.
    pub(crate) fn new(
        insts: &'a [TypedInst],
        row_of_addr: &'a AHashMap<u64, u32>,
        tgt_of: Vec<Option<usize>>,
        jumps: Vec<(usize, Vec<usize>)>,
        anywhere: bool,
    ) -> Self {
        let n = insts.len();
        let roots: Vec<Root> = insts.iter().map(root_of).collect();
        let cond: Vec<bool> = insts.iter().map(may_fall_through).collect();
        let mut proof = ReturnProof {
            insts,
            row_of_addr,
            roots,
            cond,
            tgt_of,
            jumps,
            anywhere,
            starts: vec![false; n],
            bssy_tgts: Vec::new(),
            coll_rows: Vec::new(),
            coll_tgts: Vec::new(),
            callers: AHashMap::new(),
            unresolved_calls: 0,
            regions: AHashMap::new(),
            entered_by_calls_memo: AHashMap::new(),
            carriers_memo: AHashMap::new(),
            call_writes_memo: AHashMap::new(),
            memo: AHashMap::new(),
        };
        if n > 0 {
            proof.starts[0] = true;
        }
        for q in 0..n {
            if let Some(g) = proof.tgt_of[q] {
                proof.starts[g] = true;
                match proof.roots[q] {
                    Root::Bssy if !label_unread(&insts[q]) => proof.bssy_tgts.push((q, g)),
                    Root::Collective => proof.coll_tgts.push((q, g)),
                    Root::Call => proof.callers.entry(g).or_default().push(q),
                    _ => {}
                }
            }
            if proof.roots[q] == Root::Collective {
                proof.coll_rows.push(q);
            }
            if proof.roots[q] == Root::Call && proof.tgt_of[q].is_none() {
                proof.unresolved_calls += 1;
            }
            if q + 1 < n && !proof.falls_through(q) {
                proof.starts[q + 1] = true;
            }
        }
        for (_, gs) in &proof.jumps {
            for &g in gs {
                proof.starts[g] = true;
            }
        }
        proof
    }

    /// barrier_flow's `_falls_through`: False for a BRA, JMP, indirect branch, EXIT, RET or KILL that always transfers.
    pub(crate) fn falls_through(&self, q: usize) -> bool {
        match self.roots[q] {
            Root::Branch | Root::Indirect | Root::Exit | Root::Ret | Root::Kill => self.cond[q],
            _ => true,
        }
    }

    /// The vector registers row `q` may write. The reference reads every row's writes with the rules' guess allowed
    /// (`classify_cached(t, allow_guess=True)` in `_prepare`), so a row no evidence attests (`RW_UNATTESTED`,
    /// `RW_RULE_GUESSED`) still writes what its guess names. The decoder's writes for such a row are that guess, and
    /// its register reads count as writes too, so a guess narrower than the reference's proves no RET the reference
    /// does not.
    fn writes(&self, q: usize) -> Regs {
        let inst = &self.insts[q];
        let guessed = inst.flags.intersects(InstFlags::RW_UNATTESTED | InstFlags::RW_RULE_GUESSED);
        let mut w = Regs::default();
        for a in &inst.accesses {
            if let CellId::Reg(r) = a.cell {
                if a.kind == AccessKind::Def || (guessed && !a.port.is_guard()) {
                    w.insert(r);
                }
            }
        }
        w
    }

    /// `_succ`, or `_region_succ` with `region`: the rows after row `q`, or None when a path leaves for a row no walk
    /// names. A BSYNC or BREAK resumes at the BSSY targets of the region's BSSYs, and an ENDCOLLECTIVE goes back to the
    /// region's collective rows or on to their labels; a CALL returns below itself, and a BSSY only arms.
    fn succ(&self, q: usize, region: Option<&[bool]>) -> Option<Vec<usize>> {
        let inside = |p: usize| region.is_none_or(|r| r[p]);
        let out: Vec<usize> = match self.roots[q] {
            Root::Ret | Root::Exit if !self.cond[q] => return Some(Vec::new()),
            Root::Ret | Root::Exit => vec![q + 1],
            Root::Break | Root::Bsync => std::iter::once(q + 1)
                .chain(self.bssy_tgts.iter().filter(|&&(p, _)| inside(p)).map(|&(_, g)| g))
                .collect(),
            Root::EndCollective => std::iter::once(q + 1)
                .chain(self.coll_rows.iter().copied().filter(|&p| inside(p)))
                .chain(self.coll_tgts.iter().filter(|&&(p, _)| inside(p)).map(|&(_, g)| g))
                .collect(),
            Root::Indirect => return None,
            Root::Branch if self.tgt_of[q].is_none() => return None,
            r => match self.tgt_of[q] {
                Some(g) if !matches!(r, Root::Bssy | Root::Call) => {
                    let mut v = vec![g];
                    if self.cond[q] || r == Root::Collective {
                        v.push(q + 1);
                    }
                    v
                }
                _ => vec![q + 1],
            },
        };
        let in_range = out.iter().all(|&x| x < self.insts.len());
        in_range.then_some(out)
    }

    /// `_region`: the rows a path from the callee entry `f` reaches until it returns, or None when a path leaves for a
    /// row no walk names. A CALL in it returns below itself.
    pub(crate) fn region(&mut self, f: usize) -> Option<Rc<Vec<bool>>> {
        if let Some(got) = self.regions.get(&f) {
            return got.clone();
        }
        let got = self.walk_region(f).map(Rc::new);
        self.regions.insert(f, got.clone());
        got
    }

    fn walk_region(&self, f: usize) -> Option<Vec<bool>> {
        let n = self.insts.len();
        let mut region = vec![false; n];
        let mut work = vec![f];
        loop {
            while let Some(q) = work.pop() {
                if q >= n {
                    return None;
                }
                if region[q] {
                    continue;
                }
                let nx = self.succ(q, Some(region.as_slice()))?;
                region[q] = true;
                work.extend(nx);
            }
            // a BSSY found later adds a resume target to a BSYNC found earlier
            for q in (0..n).filter(|&q| region[q]) {
                if let Some(nx) = self.succ(q, Some(region.as_slice())) {
                    work.extend(nx.into_iter().filter(|&x| x >= n || !region[x]));
                }
            }
            if work.is_empty() {
                return Some(region);
            }
        }
    }

    /// `_bake`: `(register, row)` of the `MOV Rn, <the row after c>` in the straight run above the CALL at row `c` that
    /// nothing writes Rn after.
    fn bake(&self, c: usize) -> Option<(u8, usize)> {
        if c + 1 >= self.insts.len() || self.starts[c] {
            return None;
        }
        let mut later = Regs::default();
        let mut q = c;
        while q > 0 {
            q -= 1;
            if self.tgt_of[q].is_some() || self.roots[q] == Root::Call || !self.falls_through(q) {
                return None;
            }
            let inst = &self.insts[q];
            if let (Guard::Always, Some((d, v))) = (inst.guard, inst.mov_literal) {
                if self.row_of_addr.get(&(v as u64)) == Some(&((c + 1) as u32)) && !later.contains(d) {
                    return Some((d, q));
                }
            }
            later = later.union(self.writes(q));
            if self.starts[q] {
                return None;
            }
        }
        None
    }

    /// `_carriers`: what holds the return address when the CALL at row `c` calls: its bake's register, and each stack
    /// slot it is spilled to between the bake and the CALL that nothing overwrites after.
    fn carriers(&mut self, c: usize) -> BTreeSet<Carrier> {
        if let Some(got) = self.carriers_memo.get(&c) {
            return got.clone();
        }
        let Some((reg, row)) = self.bake(c) else {
            self.carriers_memo.insert(c, BTreeSet::new());
            return BTreeSet::new();
        };
        let mut held = BTreeMap::from([(Carrier::Reg(reg), ())]);
        for q in row + 1..c {
            let w = self.writes(q);
            let inst = &self.insts[q];
            if let Some(CarrierMove::Local { store: true, off, width, reg: r }) = inst.carrier_move {
                drop_slots(&mut held, off, width);
                if let (Guard::Always, Some(o), 4, Some(r)) = (inst.guard, off, width, r) {
                    if held.contains_key(&Carrier::Reg(r)) {
                        held.insert(Carrier::Slot(o), ());
                    }
                }
            }
            if w.contains(1) {
                drop_slots(&mut held, None, 0);
            }
        }
        let out: BTreeSet<Carrier> = held.into_keys().collect();
        self.carriers_memo.insert(c, out.clone());
        out
    }

    /// `_call_writes`: the registers the CALL at row `c` may write before it returns, or None when they cannot be
    /// named.
    fn call_writes(&mut self, c: usize) -> Option<Regs> {
        let g = self.tgt_of[c]?;
        if let Some(&got) = self.call_writes_memo.get(&g) {
            return got;
        }
        let n = self.insts.len();
        let (mut seen, mut work, mut out) = (vec![false; n], vec![g], Regs::default());
        let got = loop {
            let Some(q) = work.pop() else { break Some(out) };
            if q >= n {
                break None;
            }
            if seen[q] {
                continue;
            }
            seen[q] = true;
            out = out.union(self.writes(q));
            if self.definitely_never_returns(q) {
                continue; // Python's _call_writes skips paths below call_never_returns (item 11)
            }
            if self.roots[q] == Root::Call {
                let Some(t) = self.tgt_of[q] else { break None };
                work.extend([t, q + 1]); // its callee, then its return
                continue;
            }
            let Some(nx) = self.succ(q, None) else { break None };
            work.extend(nx);
        };
        self.call_writes_memo.insert(g, got);
        got
    }

    /// `_entered_by_calls`: control enters the callee's rows `region` only through a CALL of its entry `f`: no
    /// branch, BSSY label or landing from outside lands in it, no CALL outside it returns into it, no row lands
    /// anywhere, and no row outside it that a path may reach falls into it.
    fn entered_by_calls(&mut self, f: usize, region: &[bool]) -> bool {
        if let Some(&ok) = self.entered_by_calls_memo.get(&f) {
            return ok;
        }
        let ok = self.compute_entered_by_calls(f, region);
        self.entered_by_calls_memo.insert(f, ok);
        ok
    }

    fn compute_entered_by_calls(&self, f: usize, region: &[bool]) -> bool {
        let n = self.insts.len();
        for (q, &g) in self.tgt_of.iter().enumerate() {
            if let Some(g) = g {
                if region[g] && !region[q] && !(self.roots[q] == Root::Call && g == f) {
                    return false;
                }
            }
        }
        if self.jumps.iter().any(|(q, gs)| !region[*q] && gs.iter().any(|&g| region[g])) {
            return false;
        }
        if self.anywhere || region[0] {
            return false;
        }
        let calls_out: Vec<bool> = (0..n).map(|k| k > 0 && self.roots[k - 1] == Root::Call && !region[k - 1]).collect();
        let mut landed = calls_out.clone();
        landed[0] = true;
        for &g in self.tgt_of.iter().flatten() {
            landed[g] = true;
        }
        for &g in self.jumps.iter().flat_map(|(_, gs)| gs) {
            landed[g] = true;
        }
        for s in (0..n).filter(|&s| region[s]) {
            if calls_out[s] {
                return false;
            }
            // Walking back from the row above, an unconditional terminator ends the chain; a landing row or row 0
            // falls into the region.
            let mut q = s;
            loop {
                if q == 0 {
                    return false;
                }
                q -= 1;
                if region[q] {
                    break;
                }
                let term = matches!(self.roots[q], Root::Exit | Root::Branch | Root::Ret | Root::Trap);
                if term && !self.cond[q] {
                    break;
                }
                if landed[q] {
                    return false;
                }
            }
        }
        true
    }

    /// `proven(f, i, callers)`: does the RET at row `i` of the callee entered at row `f` return below every CALL of it?
    pub(crate) fn proven(&mut self, f: usize, i: usize) -> bool {
        if let Some(&ok) = self.memo.get(&(f, i)) {
            return ok;
        }
        let ok = self.prove(f, i);
        self.memo.insert((f, i), ok);
        ok
    }

    /// `_proven`: a must-dataflow of the return address over the callee's region. A carrier holds `Ra` (what every
    /// CALL left holding the address) or a literal the callee MOVs itself. A copy or a stack slot passes the value
    /// on, and any other write drops it. The RET's register must hold `Ra`, or the row below every CALL.
    fn prove(&mut self, f: usize, i: usize) -> bool {
        let insts = self.insts;
        let Some(ret_reg) = ret_register(&insts[i]) else { return false };
        let callers = self.callers.get(&f).cloned().unwrap_or_default();
        let Some(region) = self.region(f) else { return false };
        let region = region.as_slice();
        if callers.is_empty() || !region[i] || !self.entered_by_calls(f, region) {
            return false;
        }
        // what every CALL leaves holding the address: one register, or a slot each spills it to
        let first = self.carriers(callers[0]);
        let common: BTreeSet<Carrier> =
            callers[1..].iter().fold(first, |held, &c| held.intersection(&self.carriers(c)).copied().collect());
        let mut state: AHashMap<usize, BTreeMap<Carrier, Held>> = AHashMap::new();
        state.insert(f, common.into_iter().map(|c| (c, Held::Ra)).collect());
        let mut work = vec![f];
        while let Some(q) = work.pop() {
            let mut cur = state[&q].clone();
            let inst = &insts[q];
            // `@!PT` writes nothing and stores nothing
            let never = inst.guard.is_never();
            let mut w = if never { Regs::default() } else { self.writes(q) };
            if self.roots[q] == Root::Call {
                match self.call_writes(q) {
                    Some(cw) => w = w.union(cw),
                    None => cur.clear(),
                }
            }
            let mut out: BTreeMap<Carrier, Held> =
                cur.iter().filter(|&(c, _)| !matches!(*c, Carrier::Reg(r) if w.contains(r))).map(|(&c, &v)| (c, v)).collect();
            let always = inst.guard == Guard::Always;
            match (inst.mov_literal, inst.carrier_move) {
                (Some((d, v)), _) if always => {
                    out.insert(Carrier::Reg(d), Held::Lit(v as u64));
                }
                (_, Some(CarrierMove::Copy { dst, src })) if always => {
                    if let Some(&v) = cur.get(&Carrier::Reg(src)) {
                        out.insert(Carrier::Reg(dst), v);
                    }
                }
                _ => {}
            }
            if let (false, Some(CarrierMove::Local { store, off, width, reg })) = (never, inst.carrier_move) {
                let slot = off.filter(|_| width == 4);
                if store {
                    drop_slots(&mut out, off, width);
                    if let (Some(s), Some(r), true) = (slot, reg, always) {
                        if let Some(&v) = cur.get(&Carrier::Reg(r)) {
                            out.insert(Carrier::Slot(s), v);
                        }
                    }
                } else if let (Some(s), Some(r), true) = (slot, reg, always) {
                    if let Some(&v) = cur.get(&Carrier::Slot(s)) {
                        out.insert(Carrier::Reg(r), v);
                    }
                }
            }
            if w.contains(1) || self.roots[q] == Root::Call {
                drop_slots(&mut out, None, 0); // the frame moves, or a nested callee spills
            }
            if q == i && !self.cond[i] {
                continue; // the address is needed here, and no path goes past an unguarded RET
            }
            let Some(nx) = self.succ(q, Some(region)) else { return false };
            for x in nx {
                match state.get_mut(&x) {
                    None => {
                        state.insert(x, out.clone());
                        work.push(x);
                    }
                    Some(prev) => {
                        let before = prev.len();
                        prev.retain(|r, v| out.get(r) == Some(&*v));
                        if prev.len() != before {
                            work.push(x);
                        }
                    }
                }
            }
        }
        if !self.reached_past_returning_calls(f, i, region) {
            return false;
        }
        match state.get(&i).and_then(|s| s.get(&Carrier::Reg(ret_reg))) {
            Some(Held::Ra) => true,
            Some(&Held::Lit(v)) => {
                callers.iter().all(|&c| self.row_of_addr.get(&v).is_some_and(|&row| row as usize == c + 1))
            }
            None => false,
        }
    }

    /// Whether a path from the callee entry `f` reaches row `i` past no CALL whose callee may never return. The
    /// reference's walk stops below each CALL `call_never_returns` names (barrier_flow.py:892-893), so it leaves no
    /// state at a RET it reaches only past one. This walk stops at more CALLs than that one does, never fewer, so it
    /// reaches no RET the reference's walk does not.
    fn reached_past_returning_calls(&mut self, f: usize, i: usize, region: &[bool]) -> bool {
        let mut seen = vec![false; self.insts.len()];
        let mut work = vec![f];
        while let Some(q) = work.pop() {
            if seen[q] {
                continue;
            }
            seen[q] = true;
            if q == i {
                return true;
            }
            if self.may_never_return(q) {
                continue;
            }
            match self.succ(q, Some(region)) {
                Some(nx) => work.extend(nx),
                None => return false,
            }
        }
        false
    }

    /// Whether row `c` is a CALL that `call_never_returns` may name (barrier_flow.py:777-789). The reference names
    /// only a CALL with no guard but `@PT`, whose callee two or more CALLs enter and whose callee's region is known
    /// and holds no row that leaves it (`may_return`, `_LEAVING_ROOTS`). So a guard that may be false, fewer than
    /// two CALLs that may name the callee, or a row that leaves the region answers no. Every CALL whose target is not
    /// resolved here counts as one that may name it, because the reference may resolve it, and a target or region
    /// not known here answers yes.
    pub(crate) fn may_never_return(&mut self, c: usize) -> bool {
        if self.roots[c] != Root::Call || self.insts[c].guard != Guard::Always {
            return false;
        }
        let Some(g) = self.tgt_of[c] else { return true };
        if self.callers.get(&g).map_or(0, Vec::len) + self.unresolved_calls < 2 {
            return false;
        }
        let Some(region) = self.region(g) else { return true };
        !region.iter().enumerate().any(|(q, &inside)| inside && self.leaves(q))
    }

    /// Soundly under-approximates Python's `call_never_returns` (`barrier_flow.py:777-789`): returns true ONLY when
    /// Python is guaranteed to classify row `c` as never-returning. Used inside `call_writes` to drop dead post-call
    /// writes without ever proving a `RET` that Python lands (item 11).
    pub(crate) fn definitely_never_returns(&mut self, c: usize) -> bool {
        if self.roots[c] != Root::Call || self.insts[c].guard != Guard::Always || self.cond[c] {
            return false;
        }
        let Some(g) = self.tgt_of[c] else { return false };
        if self.callers.get(&g).map_or(0, Vec::len) < 2 {
            return false;
        }
        let Some(region) = self.region(g) else { return false };
        !region.iter().enumerate().any(|(q, &inside)| {
            inside
                && (((self.roots[q] == Root::Collective || self.roots[q] == Root::Bssy)
                    && self.tgt_of[q].is_none())
                    || label_unread(&self.insts[q])
                    || self.may_leave_for_sure(q))
        })
    }

    /// Superset of Python's `_LEAVING_ROOTS` (`RET`, `PRET`, `RTT`, `LONGJMP`, `CALL*`, `JCAL*`, `__*`, `BSYNC`,
    /// `BREAK`, `ENDCOLLECTIVE`), so `definitely_never_returns` only returns true when `may_return` is False.
    fn may_leave_for_sure(&self, q: usize) -> bool {
        let m = self.insts[q].mnemonic.as_str();
        matches!(
            self.roots[q],
            Root::Ret | Root::Call | Root::Bsync | Root::Break | Root::EndCollective
        ) || m.starts_with("RET")
            || m.starts_with("PRET")
            || m.starts_with("RTT")
            || m.starts_with("LONGJMP")
            || m.starts_with("CALL")
            || m.starts_with("JCAL")
            || m.starts_with("__")
            || m.starts_with("BSYNC")
            || m.starts_with("BREAK")
            || m.starts_with("ENDCOLLECTIVE")
    }

    /// A row the reference's `_LEAVING_ROOTS` surely names: a RET or CALL that may transfer, or a BSYNC, BREAK or
    /// ENDCOLLECTIVE that may run.
    fn leaves(&self, q: usize) -> bool {
        let inst = &self.insts[q];
        let live = !inst.guard.is_never() && !inst.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE);
        match self.roots[q] {
            Root::Ret | Root::Call => true,
            Root::Bsync | Root::Break | Root::EndCollective => live,
            _ => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn definitely_never_returns_for_test(&mut self, c: usize) -> bool {
        self.definitely_never_returns(c)
    }

    #[cfg(test)]
    pub(crate) fn call_writes_for_test(&mut self, c: usize) -> Option<Vec<u8>> {
        self.call_writes(c)
            .map(|regs| (0u8..=254).filter(|&r| regs.contains(r)).collect())
    }
}

#[cfg(test)]
mod tests {
    use crate::build_cfg;
    use sass_ir::{
        Access, AccessFlags, AccessKind, CellId, CoverPipe, CtrlWord, FlowKind, Guard, InstFlags, LatencyClass,
        PipeClass, PortId, ReadCoverQueue, TypedInst,
    };

    /// Row `idx` at address `16 * idx`, with signature `sig`. `to` is the row its literal names.
    fn row(idx: u32, sig: &str, flow: FlowKind, to: Option<u32>, accesses: Vec<Access>) -> TypedInst {
        let ends_block = !matches!(flow, FlowKind::Fallthrough | FlowKind::SetSync);
        TypedInst {
            idx,
            addr: idx as u64 * 16,
            raw: idx as u128,
            variant_id: 0,
            variant_key: format!("{sig}_T"),
            mnemonic: sig.split('.').next().unwrap_or(sig).to_string(),
            full_sig: sig.to_string(),
            sig_key: sig.to_string(),
            pipe: PipeClass::Alu,
            latency_class: LatencyClass::Fixed,
            cover_pipe: CoverPipe::None,
            read_cover_queue: ReadCoverQueue::None,
            guard: Guard::Always,
            ctrl: CtrlWord::empty(),
            flow,
            branch_target: to.map(|t| (t as i64 - idx as i64) * 16),
            jump_abs_target: None,
            conv_bar: matches!(flow, FlowKind::SetSync | FlowKind::Sync).then_some(0),
            depbar_sb: None,
            depbar_threshold: None,
            depbar_set_mask: 0,
            warpgroup_depbar_threshold: None,
            syncs_init_addr: None,
            mbar_addr: None,
            ur_affine: None,
            mov_literal: None,
            carrier_move: None,
            flags: if ends_block { InstFlags::FLOW_BREAK } else { InstFlags::empty() },
            rendered_ops_mask: 0,
            accesses,
        }
    }

    fn operand(cell: CellId, kind: AccessKind) -> Access {
        let (op, word) = (0, 0);
        let port = if kind == AccessKind::Def { PortId::Dst { op, word } } else { PortId::Src { op, word } };
        Access { cell, port, kind, flags: AccessFlags::empty(), reuse_slot: None, reuse_flagged: false }
    }

    /// `MOV R<r>, <the address of row ret_row>`, as ptxas bakes a CALL's return address above the CALL.
    fn bake(idx: u32, r: u8, ret_row: u32) -> TypedInst {
        let writes = vec![operand(CellId::Reg(r), AccessKind::Def)];
        TypedInst { mov_literal: Some((r, ret_row * 16)), ..row(idx, "MOV", FlowKind::Fallthrough, None, writes) }
    }

    fn call(idx: u32, to: u32) -> TypedInst {
        row(idx, "CALL.REL", FlowKind::Call, Some(to), vec![])
    }

    fn exit(idx: u32) -> TypedInst {
        row(idx, "EXIT", FlowKind::Exit, None, vec![])
    }

    /// `RET.REL.NODEC R<r>`
    fn ret(idx: u32, r: u8) -> TypedInst {
        row(idx, "RET.REL.NODEC", FlowKind::Ret, None, vec![operand(CellId::Reg(r), AccessKind::Use)])
    }

    /// What a BSSY prints before its barrier: nothing (`BSSY B0, <label>`, whose predicate PT the text hides), a
    /// predicate register (`BSSY P1, B0, <label>`), or the constant predicate `!PT`, which is no cell
    /// (`BSSY !PT, B0, <label>`). The reference reads the label of the first form alone.
    #[derive(Clone, Copy, Debug)]
    enum Printed {
        Barrier,
        Predicate,
        NotPt,
    }

    /// A BSSY of B0 whose label is row `to`. The predicate is operand 0, and the decoder marks it rendered and flags
    /// the row `BSSY_LABEL_UNREAD` when the text prints it. The CFG code reads no negation of it, so `Predicate`
    /// stands for `P1` and `!P1` alike.
    fn bssy(idx: u32, to: u32, printed: Printed) -> TypedInst {
        let (operands, rendered) = match printed {
            Printed::Barrier => (vec![], 0b110),
            Printed::Predicate => (vec![operand(CellId::Pred(1), AccessKind::Use)], 0b111),
            Printed::NotPt => (vec![], 0b111),
        };
        let base = row(idx, "BSSY", FlowKind::SetSync, Some(to), operands);
        let flags = if rendered & 1 != 0 { base.flags | InstFlags::BSSY_LABEL_UNREAD } else { base.flags };
        TypedInst { rendered_ops_mask: rendered, flags, ..base }
    }

    fn landing(insts: &[TypedInst]) -> Vec<u32> {
        build_cfg(insts, None).landing_ret_pcs
    }

    /// Lane RS-RETPROOF-GB's measurement, on words the assembler made: the reference reads no label on
    /// `BSSY !P1, B0, <row 6>`, so its region of the callee at row 3 is rows 3 to 5, the BRA at row 6 lands in it from
    /// outside, and RET 5 lands anywhere. The port resumed the BSYNC at the label, took row 6 into the region and
    /// proved the RET. `BSSY !PT, B0, <row 6>` reads the same way (the review of the row's first form).
    /// 0: MOV R20, <row 2>;  1: CALL.REL -> 3;  2: EXIT;  3: BSSY [predicate,] B0 -> 6;  4: BSYNC B0;  5: RET R20;
    /// 6: BRA -> 5
    #[test]
    fn a_predicated_bssys_label_adds_no_row_to_a_callees_region() {
        let program = |printed| {
            let bsync = row(4, "BSYNC", FlowKind::Sync, None, vec![]);
            let bra = row(6, "BRA", FlowKind::Branch { conditional: false }, Some(5), vec![]);
            vec![bake(0, 20, 2), call(1, 3), exit(2), bssy(3, 6, printed), bsync, ret(5, 20), bra]
        };
        for printed in [Printed::Predicate, Printed::NotPt] {
            assert_eq!(landing(&program(printed)), vec![5], "{printed:?}: row 6 is outside the callee and enters it");
        }
        assert!(landing(&program(Printed::Barrier)).is_empty(), "a plain BSSY's label is read: row 6 is the callee's");
    }

    /// The same measurement's second program: a callee T (rows 12 and 13) that holds `BSSY !P1, B0, <row 13>` may
    /// return for all the reference knows (`may_return` is None), so the CALL at row 9 returns, row 10 below it
    /// writes R20, and F's `RET R20` at row 7 lands anywhere. The port read T as never returning, dropped row 10 from
    /// what G's CALL writes and proved RET 7.
    /// G's own RET 11 lands in every program here. With the plain BSSY the reference lands it too, because T never
    /// returns. With a predicate the reference proves it, and the port lands it only because its walk stops below
    /// more CALLs than the reference's (`may_never_return`), so that `11` pins the port's caution, not the reference.
    /// 0: MOV R20, <row 2>;  1: CALL.REL -> 5 (F);  2: MOV R23, <row 4>;  3: CALL.REL -> 12 (T);  4: EXIT;
    /// 5: MOV R21, <row 7>;  6: CALL.REL -> 8 (G);  7: RET R20;  8: MOV R22, <row 10>;  9: CALL.REL -> 12 (T);
    /// 10: a row that writes R20;  11: RET R21;  12: BSSY [predicate,] B0 -> 13;  13: EXIT
    #[test]
    fn a_callee_that_holds_a_predicated_bssy_may_return() {
        let program = |printed| {
            let r20 = vec![operand(CellId::Reg(20), AccessKind::Def)];
            let writes_r20 = row(10, "IADD3", FlowKind::Fallthrough, None, r20);
            vec![
                bake(0, 20, 2), call(1, 5), bake(2, 23, 4), call(3, 12), exit(4),
                bake(5, 21, 7), call(6, 8), ret(7, 20),
                bake(8, 22, 10), call(9, 12), writes_r20, ret(11, 21),
                bssy(12, 13, printed), exit(13),
            ]
        };
        for printed in [Printed::Predicate, Printed::NotPt] {
            assert_eq!(landing(&program(printed)), vec![7, 11], "{printed:?}: T may return, so G's CALL writes R20");
        }
        assert_eq!(landing(&program(Printed::Barrier)), vec![11], "T never returns, so nothing below its CALLs runs");
    }

    /// Lane RS-RETPROOF-GB's second measurement, on words the assembler made. A word holds a RET.REL's base once, as
    /// the row's address plus its offset, and the RET returns below its CALL only when that base is the function's
    /// first pc. The reference reads texts, which spell that one base two ways (the pc, or the displacement from the
    /// RET), and the port had copied the second reading onto the word, so it took a base of minus the RET's own pc for
    /// the first pc (pc 0 here, as on every path into the port). The reference lands that RET anywhere on the
    /// assembler's `--sched`.
    /// The other two wrong bases pin the port's caution, not the reference, which cannot tell a text's spelling: it
    /// takes a base of the RET's own pc for the first pc in a text that spells displacements (`0x0`), and a base of
    /// minus the RET's own pc in one that spells pcs.
    /// 0: MOV R20, <row 2>;  1: CALL.REL -> 3;  2: EXIT;  3: RET.REL.NODEC R20 <base>
    #[test]
    fn a_ret_rel_returns_only_from_a_base_that_is_the_first_pc() {
        let program = |base: i64| {
            let ret = TypedInst { branch_target: Some(base - 3 * 16), ..ret(3, 20) };
            vec![bake(0, 20, 2), call(1, 3), exit(2), ret]
        };
        assert!(landing(&program(0)).is_empty(), "the base ptxas encodes is the function's first pc");
        assert_eq!(landing(&program(3 * 16)), vec![3], "a base of the RET's own pc");
        assert_eq!(landing(&program(-3 * 16)), vec![3], "minus the RET's own pc is no pc of the function");
    }
}
