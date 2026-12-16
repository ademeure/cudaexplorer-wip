//! Predicate guard-law, ruled/silicon guard floors, and branch-guard WAR logic.

use ahash::{AHashMap, AHashSet};
use sass_ir::{Arch, PipeClass, RegKind, TypedInst};
use sass_policy::TimingMode;

use crate::bundle::MinedBundle;
use crate::law::{norm_lop3, root_of};
use crate::silicon::{extract_raw_mods_sig_key, WriterPipeEntry};
use crate::{Cycles, DepKind, TimingDb};

/// Producers eligible for the verifier's `guard_law` walk (matching `guard_law.GUARD_LAW_PRODUCERS`).
pub(crate) const GUARD_LAW_PRODUCERS: &[&str] = &[
    "ISETP", "FSETP", "DSETP", "HSETP2", "PLOP3", "LOP3", "ELECT", "VOTE", "R2UR",
];

/// Consumers whose register-P input is a data operand rather than an implicit guard (matching `guard_law.GUARD_DATA_READERS`).
pub(crate) const GUARD_DATA_READERS: &[&str] = &[
    "ISETP", "SEL", "FSEL", "PLOP3", "LEA", "FSETP", "P2R", "IADD3", "DSETP", "R2P", "IADD",
    "IMAD", "LOP3", "HSETP2",
];

/// A uniform-predicate producer's needs `[guard read, BRA.U or other control read, data read]` (matching
/// `guard_law._UP_LAW`); every other UPn writer takes `UP_LAW_OTHER`.
const UP_LAW: &[(&str, [Cycles; 3])] = &[
    ("UISETP", [11, 9, 4]),
    ("ULOP3", [11, 9, 4]),
    ("UPLOP3", [11, 9, 4]),
    ("UFSETP", [11, 9, 4]),
    ("VOTEU", [5, 2, 1]),
];
const UP_LAW_OTHER: [Cycles; 3] = [11, 9, 4];

fn up_law(_arch: Arch, root: &str) -> [Cycles; 3] {
    UP_LAW.iter().find(|(r, _)| *r == root).map_or(UP_LAW_OTHER, |&(_, needs)| needs)
}

#[derive(Debug, Clone, Default)]
pub(crate) struct GuardReaderRec {
    pub readers: AHashSet<String>,
    pub sigs: AHashMap<String, Cycles>,
    pub writer_pipes: AHashMap<String, WriterPipeEntry>,
    pub pairs: AHashMap<String, Cycles>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct GuardLawSpec {
    pub guard: Cycles,
    pub guard64: Option<Cycles>,
    pub producers: Vec<String>,
    pub exclude: AHashSet<String>,
    pub has_readers: bool,
    pub readers: AHashSet<String>,
    pub pairs: AHashMap<String, Cycles>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct GuardSiliconEntry {
    pub cycles: Cycles,
    pub writers: AHashSet<String>,
    pub readers: AHashSet<String>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct BranchGuardWarCfg {
    pub present: bool,
    pub cycles: Option<Cycles>,
    pub roots: AHashSet<String>,
    pub sigs_exclude: AHashSet<String>,
    pub held: AHashSet<String>,
    pub has_pairs: bool,
    pub pairs: AHashMap<String, Cycles>,
    pub signed: AHashMap<String, Cycles>,
    pub writer_pipes: AHashMap<String, WriterPipeEntry>,
    pub raise_cap: Option<Cycles>,
    pub guard_readers: AHashMap<String, GuardReaderRec>,
    pub guard_law: Option<GuardLawSpec>,
    pub guard_ruled: AHashMap<String, Cycles>,
    pub guard_silicon: AHashMap<String, GuardSiliconEntry>,
}


/// Mirror `stall_laws.GUARD_LAW`.
pub(crate) fn builtin_guard_law(arch: Arch) -> Option<GuardLawSpec> {
    match arch {
        Arch::Sm120a => Some(GuardLawSpec {
            guard: 13,
            guard64: Some(14),
            producers: [
                "ISETP", "FSETP", "PLOP3", "IADD3", "IADD.64", "IMNMX.U32", "R2P", "LEA", "LOP3",
                "HSETP2", "IADD", "IMAD.WIDE", "IMAD.HI", "VOTE", "ELECT", "R2UR",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            exclude: AHashSet::new(),
            has_readers: false,
            readers: AHashSet::new(),
            pairs: AHashMap::new(),
        }),
        Arch::Sm100a => Some(GuardLawSpec {
            guard: 13,
            guard64: None,
            producers: [
                "ISETP", "FSETP", "PLOP3", "LOP3", "R2P", "ELECT", "VOTE", "HSETP2", "R2UR",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            exclude: ["FSETP.LE.AND", "FSETP.LTU.OR"]
                .into_iter()
                .map(String::from)
                .collect(),
            has_readers: false,
            readers: AHashSet::new(),
            pairs: AHashMap::new(),
        }),
        _ => None,
    }
}

pub(crate) fn role_matches(pat: &str, value: &str) -> bool {
    if pat == "*" || pat == value {
        return true;
    }
    if pat.contains('*') {
        if let (Some((pc, ph)), Some((vc, vh))) = (pat.split_once('h'), value.split_once('h')) {
            return pc.trim_end_matches('*')
                == vc.trim_end_matches(|c: char| c == '-' || c.is_ascii_digit())
                && ph == vh;
        }
        let parts: Vec<&str> = pat.split('*').collect();
        if parts.len() == 2 {
            return value.starts_with(parts[0])
                && value.ends_with(parts[1])
                && value.len() >= parts[0].len() + parts[1].len();
        }
    }
    false
}

impl TimingDb {
    pub(crate) fn guard_law_spec(&self) -> (Option<GuardLawSpec>, bool) {
        if let Some(b) = builtin_guard_law(self.arch) {
            (Some(b), false)
        } else if let Some(ref c) = self.branch_guard.guard_law {
            (Some(c.clone()), true)
        } else {
            (None, false)
        }
    }

    pub(crate) fn guard_law_floor(&self, pfs: &str, cfs: &str) -> (Option<Cycles>, bool) {
        let (Some(spec), is_census) = self.guard_law_spec() else {
            return (None, false);
        };
        if spec.exclude.contains(pfs)
            || !spec
                .producers
                .iter()
                .any(|p| pfs == p || pfs.starts_with(&format!("{p}.")))
        {
            return (None, is_census);
        }
        if spec.has_readers && !spec.readers.contains(root_of(cfs)) {
            return (None, is_census);
        }
        let mut parts = pfs.split('.');
        let root = parts.next().unwrap_or("");
        let mods: Vec<&str> = parts.collect();
        let wide = (root == "IADD" && mods.first().copied() == Some("64"))
            || (root == "ISETP"
                && mods.iter().any(|&m| matches!(m, "64" | "S64" | "U64")));
        let mut v = if wide { spec.guard64 } else { Some(spec.guard) };
        if let Some(val) = v {
            if let Some(&pv) = spec.pairs.get(&format!("{pfs}|{cfs}")) {
                v = Some(val.max(pv));
            }
        }
        (v, is_census)
    }

    /// Producer-only `guard_law_floor(arch, psig, csig=None)` matching `guard_law.py` (no census pairs).
    pub(crate) fn guard_law_floor_prod(&self, pfs: &str) -> (Option<Cycles>, bool) {
        let (Some(spec), is_census) = self.guard_law_spec() else {
            return (None, false);
        };
        if spec.exclude.contains(pfs)
            || !spec
                .producers
                .iter()
                .any(|p| pfs == p || pfs.starts_with(&format!("{p}.")))
        {
            return (None, is_census);
        }
        let mut parts = pfs.split('.');
        let root = parts.next().unwrap_or("");
        let mods: Vec<&str> = parts.collect();
        let wide = (root == "IADD" && mods.first().copied() == Some("64"))
            || (root == "ISETP"
                && mods.iter().any(|&m| matches!(m, "64" | "S64" | "U64")));
        let v = if wide { spec.guard64 } else { Some(spec.guard) };
        (v, is_census)
    }

    /// Predicate consumer families queued in the MIO pipe, matching `stall_laws._MIO_OPS`.
    pub(crate) const GUARD_MIO_ROOTS: &[&str] = &[
        "LD", "ST", "LDS", "STS", "LDG", "STG", "LDL", "STL", "LDSM", "STSM",
        "SHFL", "ATOM", "ATOMS", "ATOMG", "RED", "CCTL", "CCTLL", "LDGSTS",
        "LDGDEPBAR", "STAS",
    ];

    /// Guard spacing walk latency matching `guard_law.guard_spacing_records` + `stall_laws.guard_latency`, for a
    /// producer with no write barrier on `sm_80+`. A P read covers both explicit guard ports and non-data predicate
    /// consumers (e.g. `VOTE.ALL`); a UP read takes the uniform-predicate law. Every query mode raises its floor to
    /// this after any hardware lowering, because Python checks the guard law on its own, whatever the mode. Python
    /// counts the law's window in issue cycles (`analyze_deps.effective_issue_gap`), so the verifier asks for the
    /// floor without it (`GuardWalk::OwnClock`) and checks this on that clock.
    pub fn guard_walk_latency(
        &self,
        prod: &TypedInst,
        cons: &TypedInst,
        use_: &sass_ir::Access,
    ) -> Option<Cycles> {
        if self.arch == Arch::Sm75 || prod.ctrl.write_bar != 7 {
            return None;
        }
        match use_.cell.kind() {
            RegKind::P => self.pred_guard_walk_latency(prod, cons, use_),
            RegKind::UP => Self::upred_guard_walk_latency(self.arch, prod, cons, use_),
            _ => None,
        }
    }

    /// The second loop of `guard_law.guard_spacing_records`: a UPn read as a guard needs the
    /// producer's guard need, read by a BRA.U or any other operand of a control-flow-unit row its control need, and
    /// read as data its data need. A row that never runs reads nothing, and a producer that never runs writes nothing.
    fn upred_guard_walk_latency(
        arch: Arch,
        prod: &TypedInst,
        cons: &TypedInst,
        use_: &sass_ir::Access,
    ) -> Option<Cycles> {
        if prod.guard.is_never() || cons.guard.is_never() {
            return None;
        }
        let [guard_need, control_need, data_need] = up_law(arch, &prod.mnemonic);
        Some(if use_.port.is_guard() {
            guard_need
        } else if cons.mnemonic == "BRA" || cons.pipe == PipeClass::Cbu {
            control_need
        } else {
            data_need
        })
    }

    fn pred_guard_walk_latency(
        &self,
        prod: &TypedInst,
        cons: &TypedInst,
        use_: &sass_ir::Access,
    ) -> Option<Cycles> {
        if Self::GUARD_MIO_ROOTS.contains(&prod.mnemonic.as_str()) {
            return None;
        }
        let as_guard = use_.port.is_guard() || !GUARD_DATA_READERS.contains(&cons.mnemonic.as_str());
        if !as_guard {
            return None;
        }
        let (gl_prod, is_census) = self.guard_law_floor_prod(&prod.full_sig);
        if !GUARD_LAW_PRODUCERS.contains(&prod.mnemonic.as_str()) && gl_prod.is_none() {
            return None;
        }
        if prod.mnemonic == "DSETP" {
            Some(14)
        } else if !is_census && gl_prod.is_some() {
            gl_prod
        } else if prod.mnemonic == "ISETP"
            && self.arch == Arch::Sm120a
            && prod
                .full_sig
                .split('.')
                .skip(1)
                .any(|m| matches!(m, "64" | "S64" | "U64"))
        {
            Some(14)
        } else {
            Some(13)
        }
    }

    pub(crate) fn guard_ruled_floor(&self, pfs: &str, cfs: &str) -> Option<Cycles> {
        let mut parts = pfs.split('.');
        let root = parts.next().unwrap_or("");
        if parts.any(|m| matches!(m, "64" | "S64" | "U64")) {
            return None;
        }
        self.branch_guard
            .guard_ruled
            .get(&format!("{root}|{}", root_of(cfs)))
            .copied()
    }

    pub(crate) fn guard_silicon_floor(&self, psk: &str, csk: &str, pfs: &str, cfs: &str) -> Option<Cycles> {
        if pfs
            .split('.')
            .skip(1)
            .any(|m| matches!(m, "64" | "S64" | "U64"))
        {
            return None;
        }
        let (gl_spec, _) = self.guard_law_spec();
        if gl_spec.is_some_and(|s| s.exclude.contains(pfs)) {
            return None;
        }
        let entry = self
            .branch_guard
            .guard_silicon
            .get(&format!("{}|{}", norm_lop3(psk), norm_lop3(csk)))?;
        if !entry.writers.contains(pfs) || !entry.readers.contains(cfs) {
            return None;
        }
        Some(entry.cycles)
    }

    pub(crate) fn war_writer_class(&self, writer_sig: &str, family: Option<Cycles>, wp: &AHashMap<String, WriterPipeEntry>) -> Option<Cycles> {
        let acc = writer_sig
            .split('.')
            .skip(1)
            .any(|m| m == "OR" || m == "XOR");
        let cands = self.pipe_candidates(writer_sig);
        if cands.is_empty() {
            let entry = wp.get("_")?;
            let v = entry.cycles.or(family)?;
            return Some(if acc && entry.acc_cycles.is_some() && !entry.acc_joined {
                entry.acc_cycles.unwrap()
            } else {
                v
            });
        }
        let mut best: Option<Cycles> = None;
        for p in cands {
            let c = wp.get(&p);
            let mut v = c.and_then(|e| e.cycles).or(family)?;
            if acc {
                if let Some(ac) = c.and_then(|e| e.acc_cycles) {
                    if !c.is_some_and(|e| e.acc_joined) {
                        v = ac;
                    }
                }
            }
            best = Some(best.map_or(v, |b| b.max(v)));
        }
        best
    }

    pub(crate) fn branch_guard_war_floor(&self, rfs: &str, cfs: &str, guard: bool) -> Option<Cycles> {
        if !self.branch_guard.present {
            return None;
        }
        let rroot = root_of(rfs);
        if !self.branch_guard.roots.contains(rroot) {
            if !guard {
                return None;
            }
            let rsk_owned = extract_raw_mods_sig_key(rfs);
            let rsk = norm_lop3(&rsk_owned);
            let ps = self.pipe_candidates(rsk);
            if ps.len() != 1 {
                return None;
            }
            let rec = self.branch_guard.guard_readers.get(&ps[0])?;
            if !rec.readers.contains(rroot) {
                return None;
            }
            let own = *rec.sigs.get(rfs)?;
            let wc = self.war_writer_class(cfs, None, &rec.writer_pipes)?;
            let pv = rec.pairs.get(&format!("{rfs}|{cfs}")).copied().unwrap_or(0);
            return Some(wc.max(own).max(pv));
        }
        for bad in &self.branch_guard.sigs_exclude {
            if rfs == bad || rfs.starts_with(&format!("{bad}.")) {
                return None;
            }
        }
        let key = format!("{rfs}|{cfs}");
        if self.branch_guard.held.contains(&key) {
            return None;
        }
        let mut v = if self.branch_guard.has_pairs {
            let wc = self.war_writer_class(cfs, None, &self.branch_guard.writer_pipes)?;
            wc.max(self.branch_guard.pairs.get(&key).copied().unwrap_or(0))
        } else {
            self.war_writer_class(cfs, self.branch_guard.cycles, &self.branch_guard.writer_pipes)?
        };
        if let Some(&sv) = self.branch_guard.signed.get(&key) {
            v = v.max(sv);
        }
        Some(v)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn guard_bound(
        &self,
        bundle: &MinedBundle,
        mut v: Cycles,
        pfs: &str,
        kind: &str,
        kr: &str,
        cfs: &str,
        drole: &str,
        crole: &str,
        sm: Option<Cycles>,
        gl: Option<Cycles>,
    ) -> Cycles {
        if let Some(s) = sm {
            v = v.max(s);
        }
        if let Some(g) = gl {
            v = v.max(g);
        }
        if let Some(c) = self.pair_ceiling(DepKind::Raw, pfs, cfs, kind, TimingMode::Conservative) {
            v = v.max(c);
        }
        if let Some(f) = self.figure_raw(bundle, pfs, kr, cfs, drole, crole) {
            v = v.max(f);
        }
        v
    }

}
