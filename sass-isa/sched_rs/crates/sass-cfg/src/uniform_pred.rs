//! Warp-uniform predicate (`UP0..UP6`) version and edge-polarity domain.

use crate::cfg::{Cfg, EdgeKind};
use sass_ir::{AccessKind, CellId, FlowKind, Guard, TypedInst};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Polarity {
    Unknown,
    True,
    False,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpVer {
    /// Bottom element: unvisited predecessor state before first edge reaches it.
    Unreached,
    /// Entry/unknown definition (top-level incoming parameter / pre-entry value).
    Unknown,
    /// Uniquely defined by instruction index `pc` on all reaching paths.
    Exact(u32),
    /// Conflicting definitions joined across CFG paths.
    Conflict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpFact {
    pub ver: UpVer,
    pub pol: Polarity,
}

impl UpFact {
    fn entry_unknown() -> Self {
        Self {
            ver: UpVer::Unknown,
            pol: Polarity::Unknown,
        }
    }

    fn conflict() -> Self {
        Self {
            ver: UpVer::Conflict,
            pol: Polarity::Unknown,
        }
    }
}

impl Default for UpFact {
    fn default() -> Self {
        Self {
            ver: UpVer::Unreached,
            pol: Polarity::Unknown,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpState {
    pub preds: [UpFact; 7],
}

impl Default for UpState {
    fn default() -> Self {
        Self {
            preds: [UpFact::default(); 7],
        }
    }
}

impl UpState {
    fn entry_unknown() -> Self {
        Self {
            preds: [UpFact::entry_unknown(); 7],
        }
    }

    fn all_conflict() -> Self {
        Self {
            preds: [UpFact::conflict(); 7],
        }
    }

    fn join_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for i in 0..7 {
            let a = self.preds[i];
            let b = other.preds[i];
            let (merged_ver, merged_pol) = match (a.ver, b.ver) {
                (UpVer::Unreached, _) => (b.ver, b.pol),
                (_, UpVer::Unreached) => (a.ver, a.pol),
                (UpVer::Exact(x), UpVer::Exact(y)) if x == y => (
                    UpVer::Exact(x),
                    if a.pol == b.pol { a.pol } else { Polarity::Unknown },
                ),
                (UpVer::Unknown, UpVer::Unknown) => (
                    UpVer::Unknown,
                    if a.pol == b.pol { a.pol } else { Polarity::Unknown },
                ),
                // (L1) Any join between Unknown and Exact(x) (or different Exact versions) loses uniqueness.
                _ => (UpVer::Conflict, Polarity::Unknown),
            };
            let nf = UpFact {
                ver: merged_ver,
                pol: merged_pol,
            };
            if nf != a {
                self.preds[i] = nf;
                changed = true;
            }
        }
        changed
    }
}

/// Precomputed per-PC uniform predicate version and polarity facts.
#[derive(Debug, Clone)]
pub struct UniformPredAnalysis {
    pub before_inst: Vec<UpState>,
}

impl UniformPredAnalysis {
    /// Compute fixed-point forward dataflow for `UP0..UP6` over `cfg`.
    pub fn analyze(insts: &[TypedInst], cfg: &Cfg) -> Self {
        let nb = cfg.blocks.len();
        let ni = insts.len();
        let mut in_states = vec![None::<UpState>; nb];
        let mut before_inst = vec![UpState::entry_unknown(); ni];

        if nb == 0 {
            return Self { before_inst };
        }
        for &entry_b in &cfg.entries {
            if let Some(slot) = in_states.get_mut(entry_b as usize) {
                *slot = Some(UpState::entry_unknown());
            }
        }
        if in_states.iter().all(Option::is_none) {
            in_states[0] = Some(UpState::entry_unknown());
        }

        let mut work = true;
        let mut rounds = 0usize;
        while work && rounds < 64 {
            work = false;
            rounds += 1;
            for &bi in &cfg.rpo {
                let bu = bi as usize;
                let Some(mut st) = in_states[bu].clone() else {
                    continue;
                };
                let blk = &cfg.blocks[bu];
                for pc in blk.start_pc..blk.end_pc {
                    let pcu = pc as usize;
                    before_inst[pcu] = st.clone();
                    let inst = &insts[pcu];
                    for acc in &inst.accesses {
                        if acc.kind == AccessKind::Def {
                            if let CellId::UPred(idx) = acc.cell {
                                let ui = idx as usize;
                                if ui < 7 {
                                    st.preds[ui] = UpFact {
                                        ver: UpVer::Exact(pc),
                                        pol: Polarity::Unknown,
                                    };
                                }
                            }
                        }
                    }
                }

                let last_inst = &insts[(blk.end_pc - 1) as usize];
                // a proven trap's fall-through too: the timing walk takes it, so a guard proven false from the other
                // paths alone would hide the rows below the trap from that walk's checks
                for (succ, kind) in cfg.timing_succs(bu) {
                    let mut edge_st = st.clone();
                    if matches!(last_inst.flow, FlowKind::Branch { .. }) {
                        if let Guard::Pred {
                            cell: CellId::UPred(u),
                            negated,
                            uniform: true,
                        } = last_inst.guard
                        {
                            let ui = u as usize;
                            if ui < 7 && edge_st.preds[ui].ver != UpVer::Conflict {
                                match kind {
                                    EdgeKind::BranchTaken => {
                                        edge_st.preds[ui].pol = if negated {
                                            Polarity::False
                                        } else {
                                            Polarity::True
                                        };
                                    }
                                    EdgeKind::Fallthrough => {
                                        edge_st.preds[ui].pol = if negated {
                                            Polarity::True
                                        } else {
                                            Polarity::False
                                        };
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    let su = succ as usize;
                    match &mut in_states[su] {
                        None => {
                            in_states[su] = Some(edge_st);
                            work = true;
                        }
                        Some(prev) => {
                            if prev.join_with(&edge_st) {
                                work = true;
                            }
                        }
                    }
                }
            }
        }

        if work {
            // Fail closed if fixed point hit the pass cap (L1).
            for slot in &mut in_states {
                *slot = Some(UpState::all_conflict());
            }
        }

        // Recompute exact before_inst cleanly on converged in_states.
        for &bi in &cfg.rpo {
            let bu = bi as usize;
            let mut st = in_states[bu].clone().unwrap_or_else(UpState::entry_unknown);
            let blk = &cfg.blocks[bu];
            for pc in blk.start_pc..blk.end_pc {
                let pcu = pc as usize;
                before_inst[pcu] = st.clone();
                for acc in &insts[pcu].accesses {
                    if acc.kind == AccessKind::Def {
                        if let CellId::UPred(idx) = acc.cell {
                            let ui = idx as usize;
                            if ui < 7 {
                                st.preds[ui] = UpFact {
                                    ver: UpVer::Exact(pc),
                                    pol: Polarity::Unknown,
                                };
                            }
                        }
                    }
                }
            }
        }

        Self { before_inst }
    }

    /// Version of a guard predicate `UPk` at `pc`, or `None` if not uniform or conflicting.
    #[inline]
    pub fn guard_up_version(&self, pc: u32, guard: Guard) -> Option<(u8, u32, bool)> {
        let Guard::Pred {
            cell: CellId::UPred(u),
            negated,
            uniform: true,
        } = guard
        else {
            return None;
        };
        let ui = u as usize;
        if ui >= 7 || (pc as usize) >= self.before_inst.len() {
            return None;
        }
        match self.before_inst[pc as usize].preds[ui].ver {
            UpVer::Exact(def_pc) => Some((u, def_pc, negated)),
            _ => None,
        }
    }

    /// True if `pc_b`'s uniform guard is provably false on every reaching path.
    #[inline]
    pub fn guard_always_false(&self, pc: u32, guard: Guard) -> bool {
        if guard.is_never() {
            return true;
        }
        let Guard::Pred {
            cell: CellId::UPred(u),
            negated,
            uniform: true,
        } = guard
        else {
            return false;
        };
        let ui = u as usize;
        if ui >= 7 || (pc as usize) >= self.before_inst.len() {
            return false;
        }
        match self.before_inst[pc as usize].preds[ui].pol {
            Polarity::False => !negated,
            Polarity::True => negated,
            Polarity::Unknown => false,
        }
    }

    /// True ONLY when `guard_a` at `pc_a` and `guard_b` at `pc_b` reference the same `UPk`
    /// with identical reaching definition version (`UpVer::Exact`) and opposite polarities.
    #[inline]
    pub fn are_mutually_exclusive(
        &self,
        _pc_a: u32,
        guard_a: Guard,
        ver_a: Option<(u8, u32, bool)>,
        pc_b: u32,
        guard_b: Guard,
    ) -> bool {
        if self.guard_always_false(pc_b, guard_b) {
            return true;
        }
        let Some((ua, da, na)) = ver_a.or_else(|| self.guard_up_version(_pc_a, guard_a)) else {
            return false;
        };
        let Some((ub, db, nb)) = self.guard_up_version(pc_b, guard_b) else {
            return false;
        };
        ua == ub && da == db && na != nb
    }
}
