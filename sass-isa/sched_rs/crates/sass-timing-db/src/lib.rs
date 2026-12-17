//! Three-layer monotone per-port timing database compiled from `law.json`,
//! `silicon_rules.json`, optional `contract_positions.json`, and optional Layer-2 `MinedBundle`.

pub mod bundle;
pub mod pred_floors;
mod floor_memo;

mod guard;
mod law;
mod query_dep;
mod query_raw;
mod silicon;

pub use floor_memo::{FloorMemo, Row};
use ahash::{AHashMap, AHashSet};
use bundle::{ContractPositions, MinedBundle};
use guard::{
    builtin_guard_law, BranchGuardWarCfg, GuardLawSpec, GuardReaderRec, GuardSiliconEntry,
};
use law::{parse_law_arch, LawArchData};
use sass_ir::{Arch, PipeClass, TypedInst};
use sass_policy::{PolicyConfig, TimingMode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use silicon::{
    parse_pos_section, parse_writer_pipes, validate_cycle_fields,
    ClassRule, DepRule, IssueFloorSpec, PosFloorEntry, RawProdEntry,
};
use std::fs;
use std::path::Path;
use thiserror::Error;

pub const ROLE_DEF: &str = "war: reader read role(s) of the register '+'-joined, '?-1h0' \
implicit; waw: '<producer dest unit>><overwriter dest unit>', \
'd-1h0' implicit (analyze_deps.war_role / waw_role)";

/// A cycle count: every number the tables, the contract positions and the mined bundle hold, and every floor the
/// database answers. A u16 holds 65,535, far past the largest real figure (775, a census pair figure on sm_103a),
/// where a u8 held those figures at 255 below Python's floor (T16).
pub type Cycles = u16;

#[inline]
pub fn checked_cycles(val: u64, context: &str) -> Result<Cycles, TimingError> {
    Cycles::try_from(val).map_err(|_| TimingError::OutOfRange {
        context: context.to_string(),
        value: val,
    })
}

thread_local! {
    /// The first number `parse_values` could not hold as Python reads it (past 65,535, or not a whole number), as
    /// the table writes it, for `from_values` to refuse.
    static REFUSED: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// The largest number `parse_values` has read through `cycles_of`, for `window_horizons`.
    static LARGEST: std::cell::Cell<Cycles> = const { std::cell::Cell::new(0) };
}

pub(crate) fn refuse(number: String) {
    REFUSED.with(|r| {
        r.borrow_mut().get_or_insert(number);
    });
}

/// A number from law.json or silicon_rules.json as the Cycles the tables hold it in. One past 65,535 would wrap
/// below Python's (65,536 reads as 0), so it is recorded and `from_values` refuses the tables.
pub(crate) fn held(u: u64) -> Cycles {
    if u > Cycles::MAX as u64 {
        refuse(u.to_string());
    }
    u as Cycles
}

/// A table number as `held` reads it, noted in LARGEST, so that the verifier keeps every window past it.
pub(crate) fn cycles_of(u: u64) -> Cycles {
    let c = held(u);
    LARGEST.with(|l| l.set(l.get().max(c)));
    c
}

/// A whole number from the tables, or None for a value that is not a number. A float or a negative number is
/// recorded for `from_values` to refuse, where a bare read would skip what Python reads (256.0 is 256 to it).
pub(crate) fn whole(v: &Value) -> Option<u64> {
    let u = v.as_u64();
    if u.is_none() && v.is_number() {
        refuse(v.to_string());
    }
    u
}

#[derive(Debug, Error)]
pub enum TimingError {
    #[error("I/O error reading timing file {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("MessagePack parse error in {path}: {detail}")]
    MsgPack { path: String, detail: String },
    #[error("timing bundle architecture mismatch: expected {expected}, found {found}")]
    ArchMismatch { expected: String, found: String },
    #[error("timing cycle value {value} is past 65535 in {context}")]
    OutOfRange { context: String, value: u64 },
    #[error("timing cycle value {number} is not a whole number in {context}")]
    NotWhole { context: String, number: String },
    #[error("timing bundle holds no table entries: {path}")]
    EmptyBundle { path: String },
}

/// Summary of which timing layers were loaded into `TimingDb` (Boundary V1).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedLayers {
    pub arch: String,
    pub law: bool,
    pub silicon_rules: bool,
    pub contract_positions: bool,
    pub mined_bundle: bool,
}

/// The rule a RAW floor names when the guard law (`TimingDb::guard_walk_latency`) set it.
pub const GUARD_WALK_RULE: &str = "law:guard_walk";

/// How a RAW answer treats the guard law (`TimingDb::guard_walk_latency`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuardWalk {
    /// The floor rises to the law.
    Raise,
    /// The caller checks the law on its own clock (the issue clock, as `guard_law.guard_spacing_records` counts it),
    /// so the floor leaves it out. With no mined bundle, a pair only the law answers then gets no refusal or estimate
    /// in its place.
    OwnClock,
    /// The reference's law never reaches the pair (its walk follows no unconditional BRX), so the floor leaves it
    /// out and the other tiers answer, refusal and estimates included, as for a pair the law does not name.
    Unreached,
}

/// Explicit query options mirroring policy flags (`use_estimates`, `pipe_extrapolation`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TimingQueryOpts {
    pub mode: TimingMode,
    pub use_estimates: bool,
    pub pipe_extrapolation: bool,
    pub fail_on_unknown_pair: bool,
    pub allow_role_fall: bool,
    pub dual_use: bool,
    pub ultraslow: bool,
    pub no_waw_law: bool,
    /// The WAW or WAR window closes a loop the reference's loop walk takes (stall_loops.loop_edges' `_dep`). That walk
    /// raises the pair's answer to its pooled mined floor, which the WAW law or the base bundle's bound lowers on the
    /// straight walks. It asks a data read with no role, and a guard read's WAR as a data read too (the register's
    /// kind without ".G").
    pub walked_loop: bool,
    /// Whether a RAW answer rises to the guard law, leaves it to the caller's own clock (apart from the encoded
    /// stalls the other floors count), or leaves it out where the reference's law never reaches.
    pub guard_walk: GuardWalk,
    /// Whether any barrier can cover the window (the reference's `cover_rules`). Only such a window can be one Rust
    /// holds clean where the reference keeps a cover, so only its clean answer is raised to the covered one
    /// (`FloorQuery::never_below_covered`). A window no barrier can cover is clean on both sides and takes the clean
    /// answer. True unless the caller knows the window's queues.
    pub coverable: bool,
}

impl TimingQueryOpts {
    pub fn from_mode(mode: TimingMode) -> Self {
        Self {
            mode,
            use_estimates: !matches!(mode, TimingMode::Exact | TimingMode::StrictFailClosed),
            pipe_extrapolation: true,
            fail_on_unknown_pair: matches!(mode, TimingMode::StrictFailClosed),
            allow_role_fall: true,
            dual_use: false,
            ultraslow: false,
            no_waw_law: false,
            walked_loop: false,
            guard_walk: GuardWalk::Raise,
            coverable: true,
        }
    }

    pub fn from_policy(policy: &PolicyConfig, allow_role_fall: bool, dual_use: bool) -> Self {
        Self::from_policy_with_mode(policy, policy.timing_mode, allow_role_fall, dual_use)
    }

    pub fn from_policy_with_mode(
        policy: &PolicyConfig,
        mode: TimingMode,
        allow_role_fall: bool,
        dual_use: bool,
    ) -> Self {
        let fail_on_unknown_pair =
            policy.fail_on_unknown_pair || matches!(mode, TimingMode::StrictFailClosed);
        Self {
            mode,
            use_estimates: policy.use_estimates
                && !fail_on_unknown_pair
                && !matches!(mode, TimingMode::Exact | TimingMode::StrictFailClosed),
            pipe_extrapolation: policy.pipe_extrapolation,
            fail_on_unknown_pair,
            allow_role_fall,
            dual_use,
            ultraslow: policy.preset == sass_policy::PolicyPreset::Ultraslow,
            no_waw_law: false,
            walked_loop: false,
            guard_walk: GuardWalk::Raise,
            coverable: true,
        }
    }
}

/// Origin tier that produced a timing floor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FloorProvenance {
    SiliconLaw,
    PerPortOverride,
    SiliconProdFloor,
    SiliconClassFloor,
    SiliconPositionFloor,
    ScoreboardLaw,
    MinedContract,
    PipeClassCeiling,
    ConservativeFallback,
    SiliconLoweredHardware,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FloorAnswer {
    pub cycles: Cycles,
    pub provenance: FloorProvenance,
    pub rule_id: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FloorQuery {
    Floor(FloorAnswer),
    None,
    UnknownRefused,
}

impl FloorQuery {
    #[inline]
    pub fn cycles(self) -> Option<Cycles> {
        match self {
            Self::Floor(a) => Some(a.cycles),
            Self::None | Self::UnknownRefused => None,
        }
    }

    /// A clean window's answer, raised to the same window's covered answer where that is higher. Rust can hold a
    /// window clean that the reference holds covered (a cover the reference keeps and Rust loses), and a clean window
    /// may take floors a covered one cannot (the estimate tiers, a role fall), so without this Rust could answer below
    /// the reference. The queries ask it only for a window a barrier can cover (`TimingQueryOpts::coverable`). A
    /// refusal stays a refusal.
    pub(crate) fn never_below_covered(self, covered: FloorQuery) -> FloorQuery {
        self.at_least(covered)
    }

    /// This answer, raised to `other`'s floor where that is higher. A refusal stays a refusal.
    pub(crate) fn at_least(self, other: FloorQuery) -> FloorQuery {
        match (self, other) {
            (Self::Floor(a), Self::Floor(o)) if o.cycles > a.cycles => other,
            (Self::None, Self::Floor(_)) => other,
            _ => self,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepKind {
    Raw,
    Waw,
    War,
}


#[derive(Debug, Clone)]
pub struct PerPortContract {
    pub raw: AHashMap<(String, String, String, String, bool), Cycles>,
    pub waw: AHashMap<(String, String, String, String, bool), Cycles>,
    pub war: AHashMap<(String, String, String, String, bool), Cycles>,
}

/// How many cycles the verifier keeps a fixed-latency def or read in its window: past every floor the database can
/// answer, as Python keeps a window up to the largest floor it can charge (verify_schedule.floor_bound), so that a
/// floor above 64 binds in full (V16).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowHorizons {
    /// Every cell's horizon.
    pub general: Cycles,
    /// The horizon of a predicate cell (P or UP): also past the census pair figures, which only a guard read of a
    /// predicate is charged (the guard law and the guard-reader WAR).
    pub predicate: Cycles,
}

/// The horizon every cell keeps at least, the verifier's original one: past every built-in floor (the
/// largest is 33).
const MIN_WINDOW: Cycles = 64;

/// Complete compiled timing database for a single architecture.
#[derive(Debug, Clone)]
pub struct TimingDb {
    pub arch: Arch,
    pub(crate) law: LawArchData,
    pub(crate) raw_pair_floors: AHashMap<String, Cycles>,
    pub(crate) raw_pair_fuzz: AHashMap<String, Cycles>,
    pub(crate) raw_pair_proxy: AHashSet<String>,
    pub(crate) raw_prod_floors: AHashMap<String, RawProdEntry>,
    pub(crate) raw_class_rules: Vec<ClassRule>,
    pub(crate) pos_floors: Vec<PosFloorEntry>,
    pub(crate) pos_family_floors: Vec<PosFloorEntry>,
    pub(crate) pipe_of: AHashMap<String, PipeClass>,
    pub(crate) pipe_of_raw: AHashMap<String, String>,
    pub(crate) pipe_sensitive: AHashSet<String>,
    pub(crate) fp64_inferred: AHashMap<String, Vec<String>>,
    pub(crate) pipe_classes_str: AHashMap<String, Cycles>,
    pub(crate) pipe_pair_floors: AHashMap<(PipeClass, PipeClass, String), Cycles>,
    pub(crate) pipe_cap: Cycles,
    pub(crate) war_rules_map: AHashMap<String, DepRule>,
    pub(crate) waw_rules_map: AHashMap<String, DepRule>,
    pub(crate) war_named_readers: AHashSet<String>,
    pub(crate) waw_lowered: AHashMap<String, Cycles>,
    pub(crate) war_lowered: AHashMap<String, Cycles>,
    pub(crate) war_elision: AHashMap<String, AHashMap<String, Cycles>>,
    pub(crate) pair_ceilings_raw_safe: AHashMap<String, Cycles>,
    pub(crate) pair_ceilings_waw_safe: AHashMap<String, Cycles>,
    pub(crate) pair_ceilings_war_safe: AHashMap<String, Cycles>,
    pub(crate) class_eq_members: AHashMap<String, (String, String)>,
    pub(crate) class_eq_conflicts: AHashMap<String, (Option<Cycles>, Option<Cycles>, Option<Cycles>)>,
    pub(crate) issue_floors: AHashMap<String, IssueFloorSpec>,
    pub(crate) branch_guard: BranchGuardWarCfg,
    pub(crate) sb_raw_floors: AHashMap<String, AHashMap<String, AHashMap<String, Cycles>>>,
    pub(crate) sat_interlocked_roots: AHashSet<String>,
    pub(crate) arch_max_law_by_root: AHashMap<String, Cycles>,
    pub(crate) arch_max_mma_prod_floor: Cycles,
    pub(crate) arch_max_dop_sb_floor: Cycles,
    pub(crate) law_class_floors: AHashMap<String, Cycles>,
    pub(crate) law_class_floors_held: AHashSet<String>,
    pub(crate) law_class_floors_campaign: AHashMap<String, Cycles>,
    pub(crate) law_class_floors_campaign_held: AHashSet<String>,
    pub(crate) law_read_figures: AHashMap<String, Cycles>,
    pub(crate) law_read_figures_campaign: AHashMap<String, Cycles>,
    /// The largest number the tables hold, census figures aside (`cycles_of`), for `window_horizons`.
    pub(crate) largest_table: Cycles,
    /// The largest census pair figure in branch_guard_war, for `window_horizons`.
    pub(crate) largest_census: Cycles,
    pub loaded_layers: LoadedLayers,
    pub contract: Option<PerPortContract>,
    pub contract_positions: Option<ContractPositions>,
    pub bundle: Option<MinedBundle>,
}

pub(crate) const P_FAST_CONS: &[&str] = &[
    "SEL", "FSEL", "PLOP3", "UPLOP3", "P2R", "IMAD", "IADD3", "LEA", "UIMAD",
    "UIADD3", "ULEA", "VSEL",
];

pub(crate) const U2V_PRODUCERS: &[&str] = &[
    "UIADD3", "ULEA", "ULOP3", "USHF", "USEL", "UISETP", "UPRMT", "UIMAD",
];

pub(crate) const UMIO_CONSUMERS: &[&str] = &["USTGR", "UREDGR"];
pub(crate) const DOP_RAW_PRODUCERS: &[&str] = &["DFMA", "DMUL", "DADD"];
pub(crate) const DOPS_C: &[&str] = &["DADD", "DMUL", "DFMA", "DSETP", "DSET", "DMNMX"];
pub(crate) const SB_FP64_CONSUMERS: &[&str] = &["DFMA", "DMUL", "DADD", "DSETP", "DMNMX", "DSET"];
pub(crate) const SB_CONV_CONSUMERS: &[&str] = &[
    "F2F", "F2I", "I2F", "F2FP", "I2FP", "FRND", "I2I", "F2IP", "I2IP",
];
pub(crate) const SB_PRED_SOURCES: &[&str] = &[
    "FSEL", "SEL", "USEL", "PLOP3", "P2R", "ISETP", "FSETP", "HSETP2", "UPLOP3",
];
/// `silicon_rules.WARP_MMA_ROOTS` (no BMMA): the overwriters `silicon_rules.waw_evidence` reads as MMAs.
pub(crate) const WARP_MMA_ROOTS: &[&str] = &["HMMA", "IMMA", "QMMA", "OMMA"];
/// `stall_rows.WARP_MMA_ROOTS`: the warp-MMA roots whose fixed result is a law wherever no interlock holds them
/// (`stall_rows.unheld_mma_roots`).
pub(crate) const LAW_MMA_ROOTS: &[&str] = &["HMMA", "IMMA", "QMMA", "BMMA", "OMMA"];
/// `silicon_rules.MMA_CLASS_ROOTS`: the roots a `raw_prod_floors` "MMA:" form-class row names.
pub(crate) const MMA_CLASS_ROOTS: &[&str] = &["HMMA", "IMMA", "QMMA", "BMMA"];
pub(crate) const CANONICAL_PRED_GUARD_READERS: &[&str] = &[
    "VOTE", "DSETP", "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "BREAK", "CALL", "RET", "KILL",
    "EXIT", "VOTEU", "LDGSTS",
];
pub(crate) const BANK_READ_CONSUMERS: &[&str] = &["R2P", "UR2UP"];
pub(crate) const DSTORES: &[&str] = &["ST", "STG", "STL", "STS", "REDG"];

#[inline]
pub(crate) fn is_valid_single_role(r: &str) -> bool {
    let mut bytes = r.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !matches!(first, b'A' | b'D' | b'P' | b'X') {
        return false;
    }
    let Some((a, b)) = r[1..].split_once('h') else {
        return false;
    };
    !a.is_empty() && !b.is_empty() && a.bytes().all(|c| c.is_ascii_digit()) && b.bytes().all(|c| c.is_ascii_digit())
}
pub(crate) const SENSITIVE_MODS: &[&str] = &["WIDE", "HI", "X", "64", "128", "S64", "U64", "F64"];
pub(crate) const WIDE_MODS: &[&str] = &["64", "U64", "S64"];
pub(crate) const EARLY_FIXED_PIPES: &[&str] = &[
    "pipe_alu",
    "pipe_fma",
    "pipe_fmaheavy",
    "pipe_uniform",
    "pipe_cbu",
];

/// A pair table's key part for `mnemonic`: its root and the `keep` modifiers, in order (`resolve.pair_key`).
pub(crate) fn pair_key(mnemonic: &str, keep: &[String]) -> String {
    let mut it = mnemonic.split('.');
    let root = it.next().unwrap_or(mnemonic);
    let mut parts = vec![root];
    for m in it {
        if keep.iter().any(|k| k.as_str() == m) {
            parts.push(m);
        }
    }
    parts.join(".")
}

pub(crate) fn lsu_reader_route(mnemonic: &str, slot: &str) -> Option<String> {
    let mut parts = mnemonic.split('.');
    let root = parts.next().unwrap_or("");
    let fam = match root {
        "LDG" | "LD" => "load",
        "STG" | "ST" => "store",
        "LDS" => "lds",
        "STS" => "sts",
        "LDC" => "ldc",
        "SHFL" => "shfl",
        "ATOMG" | "REDG" => "atom",
        "ATOMS" => "atoms",
        _ => return None,
    };
    let mods: Vec<&str> = parts.collect();
    // Two-operand ATOMS_1F8C (POPC, ARRIVE) collects its address in the early
    // stage (4 cycles on sm_120a silicon, matching LDS) rather than the 1-cycle
    // late stage of 3-operand ATOMS.EXCH, so never map it onto atoms.address.
    if mods.iter().any(|&m| {
        matches!(
            m,
            "256" | "F64" | "CAS" | "CAST" | "POPC" | "ARRIVE"
        )
    }) {
        return None;
    }
    if let Some(rest) = slot.strip_prefix("data|") {
        let width = if mods.contains(&"128") {
            4
        } else if mods.contains(&"64") {
            2
        } else {
            1
        };
        return Some(format!("{fam}.data_{rest}of{width}"));
    }
    Some(format!("{fam}.{slot}"))
}

pub(crate) fn cell_producer_class(law: &LawArchData, mnemonic: &str, strict: bool) -> Option<&'static str> {
    let mut parts = mnemonic.split('.');
    let root = parts.next().unwrap_or("");
    if root.is_empty() {
        return None;
    }
    let is_wide = parts.any(|m| matches!(m, "64" | "U64" | "S64" | "WIDE"));
    if is_wide {
        return match root {
            "IADD" => Some("wide_alu"),
            "IMAD" => Some("wide_fma"),
            _ => None,
        };
    }
    match root {
        "R2UR" => Some("r2ur"),
        "UMOV" => Some("umov"),
        _ if root.starts_with('U') => Some("uniform"),
        _ if (!strict || law.forward_measured)
            && (law.alu_roots.contains(root)
                || law.fma_roots.contains(root)
                || law.class_b_roots.contains(root))
            && law.lookup_fixed_override(mnemonic, None).is_none()
            && !matches!(
                root,
                "CS2R" | "MOV64IUR" | "FADD2" | "FFMA2" | "FMUL2" | "R2P" | "PLOP3" | "DADD"
                    | "DFMA" | "DMUL" | "DSETP"
            ) =>
        {
            Some("vector")
        }
        _ => None,
    }
}


/// The most a RET's return edge credits, below sm_120a's measured ret_rel of 39 (verify_barriers.py).
pub const CFG_RET_CAP: u8 = 10;


impl TimingDb {
    /// The cycles a RET's return edge adds to every event in flight, past the RET's own stall: the law's
    /// `control.ret_rel` less that stall, at most CFG_RET_CAP, and 0 where the law has no ret_rel
    /// (verify_barriers.cfg_edge_charge).
    pub fn ret_edge_credit(&self, ret_stall: u8) -> u8 {
        self.law.ret_rel.saturating_sub(ret_stall).min(CFG_RET_CAP)
    }

    /// The verifier's window horizons for these tables, the contract positions and the mined bundle as they are now.
    /// It is worked out when asked, because callers set `bundle` and `contract_positions` after loading; a verifier
    /// run asks once, and sass-sched once per schedule. The general horizon is one past the largest of their numbers,
    /// as pred_data64's `pred_data + 1` is the one floor above a table number, and the predicate one is also one past
    /// the largest census figure. Neither falls below MIN_WINDOW.
    pub fn window_horizons(&self) -> WindowHorizons {
        let largest = self
            .largest_table
            .max(self.bundle.as_ref().map_or(0, MinedBundle::largest))
            .max(self.contract_positions.as_ref().map_or(0, ContractPositions::largest));
        let general = largest.saturating_add(1).max(MIN_WINDOW);
        WindowHorizons { general, predicate: general.max(self.largest_census.saturating_add(1)) }
    }

    /// Load timing database from `law.json` and `silicon_rules.json` (fail-closed on bad paths).
    pub fn load(
        arch: Arch,
        law_path: Option<&Path>,
        silicon_rules_path: Option<&Path>,
    ) -> Result<Self, TimingError> {
        Self::load_with_extras(arch, law_path, silicon_rules_path, None, None)
    }

    /// Load timing database without a Layer-2 bundle, populating Law / SiliconRules / ContractPositions.
    fn load_base_tables(
        arch: Arch,
        law_path: Option<&Path>,
        silicon_rules_path: Option<&Path>,
        contract_positions_path: Option<&Path>,
    ) -> Result<Self, TimingError> {
        let mut loaded_law = false;
        let law_val = if let Some(lp) = law_path.filter(|p| !p.as_os_str().is_empty()) {
            let b = fs::read(lp).map_err(|e| TimingError::Io {
                path: lp.display().to_string(),
                source: e,
            })?;
            let v: Value = serde_json::from_slice(&b).map_err(|e| TimingError::Json {
                path: lp.display().to_string(),
                source: e,
            })?;
            loaded_law = true;
            v
        } else {
            Value::Null
        };

        let mut loaded_sr = false;
        let sr_val = if let Some(sp) = silicon_rules_path.filter(|p| !p.as_os_str().is_empty()) {
            let b = fs::read(sp).map_err(|e| TimingError::Io {
                path: sp.display().to_string(),
                source: e,
            })?;
            let v: Value = serde_json::from_slice(&b).map_err(|e| TimingError::Json {
                path: sp.display().to_string(),
                source: e,
            })?;
            loaded_sr = true;
            v
        } else {
            Value::Null
        };

        let mut db = Self::from_values(arch, &law_val, &sr_val)?;
        if let Some(lp) = law_path.filter(|p| !p.as_os_str().is_empty()) {
            let ident_p = lp.with_file_name("identical.json");
            if ident_p.is_file() {
                let b = fs::read(&ident_p).map_err(|e| TimingError::Io {
                    path: ident_p.display().to_string(),
                    source: e,
                })?;
                let ident_val: Value = serde_json::from_slice(&b).map_err(|e| TimingError::Json {
                    path: ident_p.display().to_string(),
                    source: e,
                })?;
                db.law.apply_identical_donor(arch, &law_val, &ident_val);
            }
        }
        let mut loaded_cp = false;
        if let Some(cp) = contract_positions_path.filter(|p| !p.as_os_str().is_empty()) {
            db.contract_positions = Some(ContractPositions::load(arch, cp)?);
            loaded_cp = true;
        }
        db.loaded_layers = LoadedLayers {
            arch: arch.as_str().to_string(),
            law: loaded_law,
            silicon_rules: loaded_sr,
            contract_positions: loaded_cp,
            mined_bundle: false,
        };
        Ok(db)
    }

    fn attach_bundle(
        mut self,
        arch: Arch,
        mut bundle: MinedBundle,
        bundle_dir: Option<&Path>,
        label: &str,
    ) -> Result<Self, TimingError> {
        bundle.validate_arch(arch)?;
        bundle.load_pred_floors(arch, bundle_dir)?;
        if !bundle.has_any_entries() {
            return Err(TimingError::EmptyBundle {
                path: label.to_string(),
            });
        }
        self.bundle = Some(bundle);
        self.loaded_layers.mined_bundle = true;
        Ok(self)
    }

    /// Load timing database with optional `contract_positions.json` and Layer-2 `MinedBundle`.
    /// Any explicitly provided path (`Some(p)`) MUST exist, parse cleanly, and match `arch` (T5, L5..L7).
    pub fn load_with_extras(
        arch: Arch,
        law_path: Option<&Path>,
        silicon_rules_path: Option<&Path>,
        contract_positions_path: Option<&Path>,
        bundle_path: Option<&Path>,
    ) -> Result<Self, TimingError> {
        let db = Self::load_base_tables(arch, law_path, silicon_rules_path, contract_positions_path)?;
        if let Some(bp) = bundle_path.filter(|p| !p.as_os_str().is_empty()) {
            let b = MinedBundle::load(bp)?;
            return db.attach_bundle(arch, b, bp.parent(), &bp.display().to_string());
        }
        Ok(db)
    }

    /// Load timing database from in-memory Layer-2 `MinedBundle` bytes (avoiding pathname reopens after verification).
    pub fn load_with_bundle_bytes(
        arch: Arch,
        law_path: Option<&Path>,
        silicon_rules_path: Option<&Path>,
        contract_positions_path: Option<&Path>,
        bundle_bytes: Option<&[u8]>,
        bundle_dir: Option<&Path>,
    ) -> Result<Self, TimingError> {
        let db = Self::load_base_tables(arch, law_path, silicon_rules_path, contract_positions_path)?;
        if let Some(bytes) = bundle_bytes.filter(|b| !b.is_empty()) {
            let b = MinedBundle::from_bytes(bytes, "<memory>")?;
            return db.attach_bundle(arch, b, bundle_dir, "<memory>");
        }
        Ok(db)
    }

    /// Construct from parsed JSON values (`load` reads them from files), refusing a number the tables cannot hold as
    /// Python reads it: one past 65,535, a float or a negative number.
    pub fn from_values(arch: Arch, law_val: &Value, sr_val: &Value) -> Result<Self, TimingError> {
        if let Some(arch_entry) = law_val.get("archs").and_then(|x| x.get(arch.as_str())) {
            validate_cycle_fields(arch_entry, "law.json")?;
        }
        validate_cycle_fields(sr_val, "silicon_rules.json")?;
        REFUSED.with(|r| r.borrow_mut().take());
        let db = Self::parse_values(arch, law_val, sr_val);
        let context = "a number law.json or silicon_rules.json gives as a cycle count".to_string();
        match REFUSED.with(|r| r.borrow_mut().take()) {
            None => Ok(db),
            Some(number) => Err(match number.parse() {
                Ok(value) => TimingError::OutOfRange { context, value },
                Err(_) => TimingError::NotWhole { context, number },
            }),
        }
    }

    /// The tables from parsed JSON values, each number read through `whole` and stored as Cycles through `cycles_of`.
    pub(crate) fn parse_values(arch: Arch, law_val: &Value, sr_val: &Value) -> Self {
        let arch_s = arch.as_str();
        LARGEST.with(|l| l.set(0));
        let law = parse_law_arch(arch, law_val);

        let mut raw_pair_floors = AHashMap::new();
        let mut raw_pair_fuzz = AHashMap::new();
        let mut raw_pair_proxy = AHashSet::new();
        if let Some(rf) = sr_val
            .get("raw_floors")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            for (k, v) in rf {
                if let Some(cy) = v.get("cycles").and_then(whole) {
                    raw_pair_floors.insert(k.clone(), cycles_of(cy));
                }
                if let Some(fz) = v.get("fuzz_cycles").and_then(whole) {
                    raw_pair_fuzz.insert(k.clone(), cycles_of(fz));
                }
                if v.get("proxy_consumer").and_then(|x| x.as_bool()).unwrap_or(false) {
                    raw_pair_proxy.insert(k.clone());
                }
            }
        }

        let mut raw_prod_floors = AHashMap::new();
        if let Some(rp) = sr_val
            .get("raw_prod_floors")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            for (k, v) in rp {
                let Some(vo) = v.as_object() else { continue };
                let cycles = vo.get("cycles").and_then(whole).map(cycles_of);
                let kinds = vo
                    .get("kinds")
                    .and_then(|x| x.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                let consumer_pipes: AHashSet<String> = vo
                    .get("consumer_pipes")
                    .and_then(|x| x.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                let mut consumer_pipe_cycles = AHashMap::new();
                if let Some(cp) = vo.get("consumer_pipe_cycles").and_then(|x| x.as_object()) {
                    for (pk, pv) in cp {
                        if let Some(cy) = whole(pv) {
                            consumer_pipe_cycles.insert(pk.clone(), cycles_of(cy));
                        }
                    }
                }
                if cycles.is_some() || !consumer_pipe_cycles.is_empty() {
                    raw_prod_floors.insert(
                        k.clone(),
                        RawProdEntry {
                            cycles,
                            kinds,
                            consumer_pipes,
                            consumer_pipe_cycles,
                        },
                    );
                }
            }
        }

        let mut raw_class_rules = Vec::new();
        if let Some(arr) = sr_val
            .get("raw_class_floors")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_array())
        {
            for item in arr {
                let Some(obj) = item.as_object() else { continue };
                let cy_opt = obj.get("cycles").and_then(whole).map(cycles_of);
                let mut consumer_pipe_strs = AHashMap::new();
                if let Some(cp_obj) = obj.get("consumer_pipes").and_then(|x| x.as_object()) {
                    for (pk, pv) in cp_obj {
                        if let Some(pcy) = whole(pv) {
                            consumer_pipe_strs.insert(pk.clone(), cycles_of(pcy));
                        }
                    }
                }
                if cy_opt.is_none() && consumer_pipe_strs.is_empty() {
                    continue;
                }
                let name = obj
                    .get("name")
                    .and_then(|x| x.as_str())
                    .unwrap_or("class_rule")
                    .to_string();
                let to_set = |key: &str| -> AHashSet<String> {
                    obj.get(key)
                        .and_then(|x| x.as_array())
                        .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                        .unwrap_or_default()
                };
                raw_class_rules.push(ClassRule {
                    _name: name,
                    producers: to_set("producers"),
                    consumers: to_set("consumers"),
                    consumer_pipe_strs,
                    kinds: to_set("kinds"),
                    cycles: cy_opt,
                });
            }
        }

        let pos_floors = parse_pos_section(sr_val, "position_floors", arch_s);
        let pos_family_floors = parse_pos_section(sr_val, "position_family_floors", arch_s);

        let mut pipe_of = AHashMap::new();
        let mut pipe_of_raw = AHashMap::new();
        let mut pipe_sensitive = AHashSet::new();
        let mut fp64_inferred: AHashMap<String, Vec<String>> = AHashMap::new();
        let mut pipe_classes_str = AHashMap::new();
        let mut pipe_pair_floors = AHashMap::new();
        let mut pipe_cap: Cycles = 16;
        if let Some(pcf) = sr_val
            .get("pipe_class_floors")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            if let Some(cap) = pcf.get("cap").and_then(whole) {
                pipe_cap = cycles_of(cap);
            }
            if let Some(po) = pcf.get("pipe_of").and_then(|x| x.as_object()) {
                for (r, p) in po {
                    if let Some(ps) = p.as_str() {
                        pipe_of.insert(r.clone(), PipeClass::parse(ps));
                        pipe_of_raw.insert(r.clone(), ps.to_string());
                    }
                }
            }
            if let Some(sens) = pcf.get("sensitive").and_then(|x| x.as_array()) {
                for s in sens {
                    if let Some(ss) = s.as_str() {
                        pipe_sensitive.insert(ss.to_string());
                    }
                }
            }
            if let Some(inf) = pcf.get("fp64_inferred").and_then(|x| x.as_object()) {
                for (k, v) in inf {
                    if let Some(arr) = v.as_array() {
                        fp64_inferred.insert(
                            k.clone(),
                            arr.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
                        );
                    }
                }
            }
            if let Some(cls) = pcf.get("classes").and_then(|x| x.as_object()) {
                for (k, v) in cls {
                    if let Some(cy) = v.get("cycles").and_then(whole).or_else(|| whole(v)) {
                        pipe_classes_str.insert(k.clone(), cycles_of(cy));
                        if let Some((pair, kind_tag)) = k.split_once('|') {
                            if let Some((p_pipe, c_pipe)) = pair.split_once('>') {
                                pipe_pair_floors.insert(
                                    (
                                        PipeClass::parse(p_pipe),
                                        PipeClass::parse(c_pipe),
                                        kind_tag.to_string(),
                                    ),
                                    cycles_of(cy),
                                );
                            }
                        }
                    }
                }
            }
            if let Some(fl) = pcf.get("floors").and_then(|x| x.as_object()) {
                for (k, v) in fl {
                    if let Some(cy) = whole(v) {
                        let pts: Vec<&str> = k.split('|').collect();
                        if pts.len() == 3 {
                            let ck = format!("{}>{}|{}", pts[0], pts[1], pts[2]);
                            pipe_classes_str.entry(ck).or_insert(cycles_of(cy));
                            pipe_pair_floors
                                .entry((
                                    PipeClass::parse(pts[0]),
                                    PipeClass::parse(pts[1]),
                                    pts[2].to_string(),
                                ))
                                .or_insert(cycles_of(cy));
                        }
                    }
                }
            }
        }

        let parse_dep_rules_map = |sec: &str| -> AHashMap<String, DepRule> {
            let mut m = AHashMap::new();
            if let Some(wf) = sr_val
                .get(sec)
                .and_then(|x| x.get(arch_s))
                .and_then(|x| x.as_object())
            {
                for (k, v) in wf {
                    if let Some(cy) = v.get("cycles").and_then(whole) {
                        let kinds = v
                            .get("kinds")
                            .and_then(|x| x.as_array())
                            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                            .unwrap_or_default();
                        m.insert(
                            k.clone(),
                            DepRule {
                                cycles: cycles_of(cy),
                                bind_covered: v
                                    .get("bind_covered")
                                    .and_then(|x| x.as_bool())
                                    .unwrap_or(false),
                                bind_scoreboarded: v
                                    .get("bind_scoreboarded")
                                    .and_then(|x| x.as_bool())
                                    .unwrap_or(false),
                                mma_overwriters: v
                                    .get("mma_overwriters")
                                    .and_then(|x| x.as_bool())
                                    .unwrap_or(false),
                                kinds,
                            },
                        );
                    }
                }
            }
            m
        };
        let war_rules_map = parse_dep_rules_map("war_floors");
        let waw_rules_map = parse_dep_rules_map("waw_floors");
        let war_named_readers: AHashSet<String> = war_rules_map
            .keys()
            .filter_map(|k| k.split_once('|').map(|(a, _)| a.to_string()))
            .collect();

        let mut war_elision = AHashMap::<String, AHashMap<String, Cycles>>::new();
        if let Some(we) = sr_val
            .get("war_elision")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            for (k, v) in we {
                if let (Some((reader, writer)), Some(cy)) =
                    (k.split_once('|'), v.get("cycles").and_then(whole))
                {
                    war_elision.entry(reader.to_owned()).or_default().insert(writer.to_owned(), cycles_of(cy));
                }
            }
        }

        let mut pair_ceilings_raw_safe = AHashMap::new();
        let mut pair_ceilings_waw_safe = AHashMap::new();
        let mut pair_ceilings_war_safe = AHashMap::new();
        if let Some(pc_arch) = sr_val
            .get("pair_ceilings")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            // Fill silicon, then safe (silicon wins over safe).
            for (cls_name, safe_t) in [
                ("raw", &mut pair_ceilings_raw_safe),
                ("waw", &mut pair_ceilings_waw_safe),
                ("war", &mut pair_ceilings_war_safe),
            ] {
                for mode_name in ["silicon", "safe"] {
                    if let Some(tbl) = pc_arch
                        .get(mode_name)
                        .and_then(|x| x.get(cls_name))
                        .and_then(|x| x.as_object())
                    {
                        for (k, v) in tbl {
                            if let Some(cy) = v.get("cycles").and_then(whole) {
                                safe_t.entry(k.clone()).or_insert(cycles_of(cy));
                            }
                        }
                    }
                }
            }
        }

        let mut class_eq_members = AHashMap::new();
        let mut class_eq_conflicts = AHashMap::new();
        if let Some(ce) = sr_val
            .get("class_equivalence")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            if let Some(mems) = ce.get("members").and_then(|x| x.as_object()) {
                for (sig, v) in mems {
                    if let Some(rep) = v.get("representative").and_then(|x| x.as_str()) {
                        let rep_f = v
                            .get("representative_full")
                            .and_then(|x| x.as_str())
                            .unwrap_or(rep);
                        class_eq_members.insert(sig.clone(), (rep.to_string(), rep_f.to_string()));
                    }
                }
            }
            if let Some(confs) = ce.get("conflicts").and_then(|x| x.as_object()) {
                for (sig, v) in confs {
                    if let Some(m) = v.get("measured").and_then(|x| x.as_object()) {
                        let raw_v = m.get("raw").and_then(whole).map(cycles_of);
                        let war_v = m.get("war").and_then(whole).map(cycles_of);
                        let waw_v = m.get("waw").and_then(whole).map(cycles_of);
                        class_eq_conflicts.insert(sig.clone(), (raw_v, war_v, waw_v));
                    }
                }
            }
        }

        let parse_lowered = |sec: &str| -> AHashMap<String, Cycles> {
            let mut m = AHashMap::new();
            if let Some(obj) = sr_val
                .get(sec)
                .and_then(|x| x.get(arch_s))
                .and_then(|x| x.as_object())
            {
                for (k, v) in obj {
                    if let Some(cy) = v.get("cycles").and_then(whole) {
                        m.insert(k.clone(), cycles_of(cy));
                    }
                }
            }
            m
        };
        let waw_lowered = parse_lowered("waw_lowered");
        let war_lowered = parse_lowered("war_lowered");

        let mut issue_floors = AHashMap::new();
        if let Some(if_obj) = sr_val
            .get("issue_floors")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            for (prod_k, spec) in if_obj {
                let Some(so) = spec.as_object() else { continue };
                let default_floor = cycles_of(so.get("default").and_then(whole).unwrap_or(0));
                let mut by_consumer = AHashMap::new();
                let mut max_f = default_floor;
                if let Some(fl) = so.get("floors").and_then(|x| x.as_object()) {
                    for (ck, cv) in fl {
                        if let Some(cy) = whole(cv) {
                            by_consumer.insert(ck.clone(), cycles_of(cy));
                            max_f = max_f.max(cycles_of(cy));
                        }
                    }
                }
                let to_set = |key: &str| -> AHashSet<String> {
                    so.get(key)
                        .and_then(|x| x.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                        .unwrap_or_default()
                };
                let exempt = to_set("exempt");
                let exempt_pipes = to_set("exempt_pipes");
                let brk_floor = so
                    .get("break")
                    .and_then(whole)
                    .map(|u| cycles_of(u).min(max_f))
                    .unwrap_or(max_f);
                issue_floors.insert(
                    prod_k.clone(),
                    IssueFloorSpec {
                        default_floor,
                        by_consumer,
                        exempt,
                        exempt_pipes,
                        brk_floor,
                        max_floor: max_f,
                    },
                );
            }
        }
        if issue_floors.is_empty() && sr_val != &Value::Null {
            issue_floors.insert(
                "BAR".to_string(),
                IssueFloorSpec {
                    default_floor: 6,
                    by_consumer: AHashMap::new(),
                    exempt: AHashSet::new(),
                    exempt_pipes: ["pipe_alu", "pipe_fma", "pipe_fmaheavy"]
                        .into_iter()
                        .map(String::from)
                        .collect(),
                    brk_floor: 6,
                    max_floor: 6,
                },
            );
        }
        // B200 sm_100a silicon (fuzz_710104: DEPBAR.LE stall=1 -> BAR.SYNC -> LDSM raced across warps),
        // sm_120a silicon (DEPBAR.LE stall<4 fails register & LDS reads at max occupancy), sm_103a
        // silicon, and 8-SM NVIDIA corpus census (6,490/6,490 DEPBAR/DEPBAR.LE at stall >= 4 across all
        // 8 SMs): enforce >= 4 cycles after DEPBAR before any non-NOP, non-DEPBAR row on every arch.
        if sr_val != &Value::Null {
            let _ = cycles_of(4);
            issue_floors
                .entry("DEPBAR".to_string())
                .or_insert_with(|| IssueFloorSpec {
                    default_floor: 4,
                    by_consumer: AHashMap::new(),
                    exempt: ["NOP".to_string()].into_iter().collect(),
                    exempt_pipes: AHashSet::new(),
                    brk_floor: 4,
                    max_floor: 4,
                });
            for (k, dep) in issue_floors.iter_mut() {
                if k == "DEPBAR" || k.starts_with("DEPBAR.") {
                    let prev_default = dep.default_floor;
                    let nop_was_exempt = dep.exempt.contains("NOP")
                        || (!dep.exempt_pipes.is_empty()
                            && pipe_of_raw
                                .get("NOP")
                                .is_some_and(|p| dep.exempt_pipes.contains(p)));
                    if prev_default < 4 {
                        dep.default_floor = 4;
                        if !dep.by_consumer.contains_key("NOP") {
                            if nop_was_exempt || prev_default == 0 {
                                dep.exempt.insert("NOP".to_string());
                            } else {
                                dep.by_consumer.insert("NOP".to_string(), prev_default);
                            }
                        }
                    }
                    dep.exempt
                        .retain(|e| e == "NOP" || e == "DEPBAR" || e.starts_with("DEPBAR."));
                    dep.exempt_pipes.clear();
                    dep.brk_floor = dep.brk_floor.max(4);
                    dep.max_floor = dep.max_floor.max(4);
                    for (ck, v) in dep.by_consumer.iter_mut() {
                        if ck != "NOP" {
                            *v = (*v).max(4);
                        }
                    }
                }
            }
        }

        let mut branch_guard = BranchGuardWarCfg::default();
        if let Some(bgw) = sr_val
            .get("branch_guard_war")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            branch_guard.present = true;
            branch_guard.cycles = bgw.get("cycles").and_then(whole).map(cycles_of);
            if let Some(arr) = bgw.get("roots").and_then(|x| x.as_array()) {
                for r in arr {
                    if let Some(s) = r.as_str() {
                        branch_guard.roots.insert(s.to_string());
                    }
                }
            }
            if let Some(arr) = bgw.get("sigs_exclude").and_then(|x| x.as_array()) {
                for r in arr {
                    if let Some(s) = r.as_str() {
                        branch_guard.sigs_exclude.insert(s.to_string());
                    }
                }
            }
            if let Some(h) = bgw.get("held").and_then(|x| x.as_object()) {
                for k in h.keys() {
                    branch_guard.held.insert(k.clone());
                }
            }
            if let Some(pairs) = bgw.get("pairs").and_then(|x| x.as_object()) {
                branch_guard.has_pairs = true;
                for (k, v) in pairs {
                    if let Some(cy) = whole(v) {
                        branch_guard.pairs.insert(k.clone(), cycles_of(cy));
                    }
                }
            }
            if let Some(sig) = bgw.get("signed").and_then(|x| x.as_object()) {
                for (k, v) in sig {
                    if let Some(mv) = v.get("min_value").and_then(whole) {
                        branch_guard.signed.insert(k.clone(), cycles_of(mv));
                    }
                }
            }
            branch_guard.writer_pipes = parse_writer_pipes(bgw.get("writer_pipes").and_then(|x| x.as_object()));
            branch_guard.raise_cap = bgw
                .get("raise_cap")
                .and_then(|x| x.get("cycles").or(Some(x)))
                .and_then(whole)
                .map(cycles_of);
            if let Some(gr) = bgw.get("guard_readers").and_then(|x| x.as_object()) {
                for (pipe_s, rec) in gr {
                    let Some(ro) = rec.as_object() else { continue };
                    let mut gr_rec = GuardReaderRec::default();
                    if let Some(arr) = ro.get("readers").and_then(|x| x.as_array()) {
                        for r in arr {
                            if let Some(s) = r.as_str() {
                                gr_rec.readers.insert(s.to_string());
                            }
                        }
                    }
                    if let Some(sigs_o) = ro.get("sigs").and_then(|x| x.as_object()) {
                        for (sk, sv) in sigs_o {
                            if let Some(cy) = sv.get("cycles").and_then(whole) {
                                gr_rec.sigs.insert(sk.clone(), cycles_of(cy));
                            }
                        }
                    }
                    gr_rec.writer_pipes =
                        parse_writer_pipes(ro.get("writer_pipes").and_then(|x| x.as_object()));
                    if let Some(pairs) = ro.get("pairs").and_then(|x| x.as_object()) {
                        for (pk, pv) in pairs {
                            if let Some(cy) = whole(pv) {
                                // A census figure (up to 775 on real tables) is kept out of LARGEST: it charges
                                // only a predicate guard read, whose cells `window_horizons` gives their own horizon.
                                gr_rec.pairs.insert(pk.clone(), held(cy));
                            }
                        }
                    }
                    branch_guard.guard_readers.insert(pipe_s.clone(), gr_rec);
                }
            }
            // an arch with a built-in guard law (guard_law_spec's first choice) never reads the table's, nor does Python
            let table_law = bgw.get("guard_law").filter(|_| builtin_guard_law(arch).is_none());
            if let Some(gl) = table_law.and_then(|x| x.as_object()) {
                let mut spec = GuardLawSpec::default();
                spec.guard = cycles_of(gl.get("guard").and_then(whole).unwrap_or(13));
                spec.guard64 = gl.get("guard64").and_then(whole).map(cycles_of);
                if let Some(arr) = gl.get("producers").and_then(|x| x.as_array()) {
                    for p in arr {
                        if let Some(s) = p.as_str() {
                            spec.producers.push(s.to_string());
                        }
                    }
                }
                if let Some(arr) = gl.get("exclude").and_then(|x| x.as_array()) {
                    for p in arr {
                        if let Some(s) = p.as_str() {
                            spec.exclude.insert(s.to_string());
                        }
                    }
                }
                if let Some(arr) = gl.get("readers").and_then(|x| x.as_array()) {
                    spec.has_readers = true;
                    for p in arr {
                        if let Some(s) = p.as_str() {
                            spec.readers.insert(s.to_string());
                        }
                    }
                }
                if let Some(pm) = gl.get("pairs").and_then(|x| x.as_object()) {
                    for (k, v) in pm {
                        if let Some(cy) = whole(v) {
                            // A census figure, kept out of LARGEST as a guard reader's is.
                            spec.pairs.insert(k.clone(), held(cy));
                        }
                    }
                }
                branch_guard.guard_law = Some(spec);
            }
            if let Some(gruled) = bgw.get("guard_ruled").and_then(|x| x.as_object()) {
                for (k, v) in gruled {
                    if let Some(cy) = v.get("cycles").and_then(whole) {
                        branch_guard.guard_ruled.insert(k.clone(), cycles_of(cy));
                    }
                }
            }
            if let Some(gsil) = bgw.get("guard_silicon").and_then(|x| x.as_object()) {
                for (k, v) in gsil {
                    let Some(cy) = v.get("cycles").and_then(whole) else {
                        continue;
                    };
                    let to_set = |key: &str| -> AHashSet<String> {
                        v.get(key)
                            .and_then(|x| x.as_array())
                            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                            .unwrap_or_default()
                    };
                    branch_guard.guard_silicon.insert(
                        k.clone(),
                        GuardSiliconEntry {
                            cycles: cycles_of(cy),
                            writers: to_set("writers"),
                            readers: to_set("readers"),
                        },
                    );
                }
            }
        }

        let mut sb_raw_floors: AHashMap<String, AHashMap<String, AHashMap<String, Cycles>>> =
            AHashMap::new();
        // Match `barrier_rules.sb_raw_table`: classified arches read only their own entry (no `"default"` fallback).
        if let Some(sb_obj) = sr_val
            .get("sb_raw_floors")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            for (pc, row) in sb_obj {
                // a "_" producer is a note no opcode names, as validate_sb_raw_floors skips it
                if pc.starts_with('_') || sb_raw_floors.contains_key(pc) {
                    continue;
                }
                let Some(ro) = row.as_object() else { continue };
                let mut class_map = AHashMap::new();
                for (cc, v) in ro {
                    if cc.starts_with('_') {
                        continue;
                    }
                    let mut pd_map = AHashMap::new();
                    if let Some(cy) = whole(v) {
                        pd_map.insert("*".to_string(), cycles_of(cy));
                    } else if let Some(mo) = v.as_object() {
                        for (pd, pv) in mo {
                            if let Some(cy) = whole(pv) {
                                pd_map.insert(pd.clone(), cycles_of(cy));
                            }
                        }
                    }
                    if !pd_map.is_empty() {
                        class_map.insert(cc.clone(), pd_map);
                    }
                }
                sb_raw_floors.insert(pc.clone(), class_map);
            }
        }

        // both layers of class floors and read figures belong to one specific timing law.
        let matching_law = sr_val
            .get("law_class_floors_meta")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.get("law_sha"))
            .and_then(Value::as_str)
            .is_some_and(|stamp| law::timing_digest(law_val).as_deref() == Some(stamp));
        // Still validate the range of every figure. A stale figure cannot widen a verifier window.
        let class_cycles = |n| {
            if matching_law {
                Some(cycles_of(n))
            } else {
                held(n);
                None
            }
        };
        let parse_law_class_sec = |sec: &str| -> (AHashMap<String, Cycles>, AHashSet<String>) {
            let mut fl = AHashMap::new();
            let mut held = AHashSet::new();
            if let Some(obj) = sr_val
                .get(sec)
                .and_then(|x| x.get(arch_s))
                .and_then(|x| x.as_object())
            {
                for (k, v) in obj {
                    let is_held = match v.get("held") {
                        Some(serde_json::Value::Bool(b)) => *b,
                        Some(serde_json::Value::String(s)) => !s.is_empty(),
                        Some(serde_json::Value::Number(n)) => {
                            n.as_u64().is_some_and(|x| x != 0)
                                || n.as_i64().is_some_and(|x| x != 0)
                                || n.as_f64().is_some_and(|x| x != 0.0)
                        }
                        Some(serde_json::Value::Array(a)) => !a.is_empty(),
                        Some(serde_json::Value::Object(o)) => !o.is_empty(),
                        Some(serde_json::Value::Null) | None => false,
                    };
                    if is_held {
                        if matching_law {
                            held.insert(k.clone());
                        }
                    } else if let Some(cy) = v.get("cycles").and_then(whole).and_then(class_cycles)
                    {
                        fl.insert(k.clone(), cy);
                    }
                }
            }
            (fl, held)
        };
        let (law_class_floors, law_class_floors_held) = parse_law_class_sec("law_class_floors");
        let (law_class_floors_campaign, law_class_floors_campaign_held) =
            parse_law_class_sec("law_class_floors_campaign");

        let parse_law_fig_sec = |sec: &str| -> AHashMap<String, Cycles> {
            let mut m = AHashMap::new();
            if let Some(obj) = sr_val
                .get(sec)
                .and_then(|x| x.get(arch_s))
                .and_then(|x| x.as_object())
            {
                for (k, v) in obj {
                    if let Some(cy) = whole(v).and_then(class_cycles) {
                        m.insert(k.clone(), cy);
                    }
                }
            }
            m
        };
        let law_read_figures = parse_law_fig_sec("law_read_figures");
        let law_read_figures_campaign = parse_law_fig_sec("law_read_figures_campaign");
        let mut arch_max_law_by_root: AHashMap<String, Cycles> = AHashMap::new();
        let mut arch_max_mma_prod_floor: Cycles = 0;
        let mut arch_max_dop_sb_floor: Cycles = 0;
        let bump_root = |map: &mut AHashMap<String, Cycles>, r: &str, v: Cycles| {
            if !r.is_empty() && v > 0 {
                map.entry(r.to_string()).and_modify(|e| *e = (*e).max(v)).or_insert(v);
            }
        };
        for sec in [
            "raw_floors",
            "position_floors",
            "position_family_floors",
            "raw_prod_floors",
            "waw_floors",
        ] {
            if let Some(obj) = sr_val
                .get(sec)
                .and_then(|x| x.get(arch_s))
                .and_then(|x| x.as_object())
            {
                for (k, v) in obj {
                    let Some(vo) = v.as_object() else { continue };
                    let Some(cy) = vo.get("cycles").and_then(whole) else {
                        continue;
                    };
                    let mut m = cycles_of(cy);
                    if let Some(cp) = vo.get("consumer_pipe_cycles").and_then(|x| x.as_object()) {
                        for pv in cp.values() {
                            if let Some(pcy) = whole(pv) {
                                m = m.max(cycles_of(pcy));
                            }
                        }
                    }
                    if sec == "raw_prod_floors" && k.starts_with("MMA:") {
                        arch_max_mma_prod_floor = arch_max_mma_prod_floor.max(m);
                    } else {
                        let k_root = k.split('|').next().unwrap_or("").split('.').next().unwrap_or("");
                        bump_root(&mut arch_max_law_by_root, k_root, m);
                    }
                }
            }
        }
        for (pc, class_map) in &sb_raw_floors {
            let row_m = class_map
                .values()
                .flat_map(|pd_map| pd_map.values().copied())
                .max()
                .unwrap_or(0);
            if pc == "DOP" {
                arch_max_dop_sb_floor = arch_max_dop_sb_floor.max(row_m);
            } else {
                bump_root(&mut arch_max_law_by_root, pc, row_m);
            }
        }
        if arch == Arch::Sm120a {
            for (r, v) in [("HMMA", 29), ("IMMA", 33), ("QMMA", 29)] {
                bump_root(&mut arch_max_law_by_root, r, v);
            }
        }

        let largest_table = LARGEST.with(|l| l.get());
        let largest_census = branch_guard
            .guard_readers
            .values()
            .flat_map(|g| g.pairs.values())
            .chain(branch_guard.guard_law.iter().flat_map(|g| g.pairs.values()))
            .copied()
            .max()
            .unwrap_or(0);

        Self {
            arch,
            law,
            raw_pair_floors,
            raw_pair_fuzz,
            raw_pair_proxy,
            raw_prod_floors,
            raw_class_rules,
            pos_floors,
            pos_family_floors,
            pipe_of,
            pipe_of_raw,
            pipe_sensitive,
            fp64_inferred,
            pipe_classes_str,
            pipe_pair_floors,
            pipe_cap,
            war_rules_map,
            waw_rules_map,
            war_named_readers,
            waw_lowered,
            war_lowered,
            war_elision,
            pair_ceilings_raw_safe,
            pair_ceilings_waw_safe,
            pair_ceilings_war_safe,
            class_eq_members,
            class_eq_conflicts,
            issue_floors,
            branch_guard,
            sb_raw_floors,
            sat_interlocked_roots: AHashSet::new(), // spv-04: empty allowlist
            arch_max_law_by_root,
            arch_max_mma_prod_floor,
            arch_max_dop_sb_floor,
            law_class_floors,
            law_class_floors_held,
            law_class_floors_campaign,
            law_class_floors_campaign_held,
            law_read_figures,
            law_read_figures_campaign,
            largest_table,
            largest_census,
            loaded_layers: LoadedLayers {
                arch: arch_s.to_string(),
                law: law_val != &Value::Null,
                silicon_rules: sr_val != &Value::Null,
                contract_positions: false,
                mined_bundle: false,
            },
            contract: None,
            contract_positions: None,
            bundle: None,
        }
    }

    /// Empty conservative DB useful for synthetic unit tests before loading JSON.
    pub fn synthetic(arch: Arch) -> Self {
        Self::parse_values(arch, &Value::Null, &Value::Null)
    }

    /// Binary `pred_floors` table and knobs loaded from `bundle` (or `base`), if present.
    pub fn pred_floors(
        &self,
    ) -> Option<(
        &std::sync::Arc<pred_floors::PredFloors>,
        pred_floors::PredFloorsKnobs,
    )> {
        let mut cur = self.bundle.as_ref();
        while let Some(b) = cur {
            if let Some(ref pf) = b.pred_floors {
                return Some((pf, b.pred_floors_knobs.unwrap_or_default()));
            }
            cur = b.base.as_deref();
        }
        None
    }

    /// Exact table lookup in `stall_laws.TRYALLOC_L`, or `None` when the mnemonic is absent.
    pub fn tryalloc_drain_floor_opt(mnemonic: &str) -> Option<Cycles> {
        match mnemonic {
            "ULDC" => Some(13),
            "IADD3" | "IMAD" | "LOP3" | "VIADD" | "VIMNMX" | "LEA" | "VIADDMNMX" => Some(15),
            "IADD" => Some(16),
            "SHF" | "PRMT" => Some(17),
            "S2UR" => Some(19),
            "UIADD3" | "UIMAD" | "USEL" | "ULEA" | "USHF" | "MOV" | "ULOP3" => Some(20),
            "SEL" | "ISETP" => Some(21),
            "LDC" | "UMOV" => Some(22),
            "R2UR" => Some(23),
            "UISETP" => Some(24),
            "LDG" => Some(26),
            _ => None,
        }
    }

    /// True for fixed-latency FP64 ops whose write barrier is a value no-op on `self.arch`
    /// (`barrier_rules.fp64_stall_only`).
    pub fn is_fp64_stall_only(&self, mnemonic: &str) -> bool {
        crate::law::is_fixed_fp64_arch(self.arch) && DOPS_C.contains(&mnemonic)
    }

    /// Latest cycle after issue by which `inst`'s result lands according to `law.json`
    /// (`tryalloc_drain.landing`: max of `raw_same`, `raw_cross`, `raw_far`, `raw_d0`, `raw_d1`
    /// value and contract integers), or `None` when unmeasured.
    pub fn query_tryalloc_landing(&self, inst: &TypedInst) -> Option<Cycles> {
        self.tryalloc_landing_impl(inst)
    }

    #[inline]
    pub(crate) fn raise(
        cur: Option<FloorAnswer>,
        val: Cycles,
        prov: FloorProvenance,
        rule: Option<&'static str>,
    ) -> Option<FloorAnswer> {
        match cur {
            Some(c) if c.cycles >= val => Some(c),
            _ => Some(FloorAnswer {
                cycles: val,
                provenance: prov,
                rule_id: rule,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::law::mma_form_class;
    use sass_ir::{
        Access, AccessFlags, AccessKind, CellId, CoverPipe, CtrlWord, FlowKind, Guard, InstFlags,
        LatencyClass, PipeClass, PortId, ReadCoverQueue, TypedInst,
    };
    use serde_json::json;

    fn mk_inst(mnemonic: &str, full_sig: &str, pipe: PipeClass, accesses: Vec<Access>) -> TypedInst {
        TypedInst {
            idx: 0,
            addr: 0,
            raw: 0,
            variant_id: 0,
            variant_key: full_sig.into(),
            mnemonic: mnemonic.into(),
            sig_key: full_sig.into(),
            full_sig: full_sig.into(),
            pipe,
            latency_class: LatencyClass::Fixed,
            cover_pipe: CoverPipe::None,
            read_cover_queue: ReadCoverQueue::None,
            ctrl: CtrlWord::default(),
            guard: Guard::Always,
            accesses,
            flow: FlowKind::Fallthrough,
            branch_target: None,
            jump_abs_target: None,
            conv_bar: None,
            flags: InstFlags::empty(),
            depbar_sb: None,
            depbar_threshold: None,
            depbar_set_mask: 0,
            warpgroup_depbar_threshold: None,
            syncs_init_addr: None,
            mbar_addr: None,
            ur_affine: None,
            mov_literal: None,
            carrier_move: None,
            rendered_ops_mask: 0,
        }
    }

    fn mk_reg_def() -> Access {
        Access {
            cell: CellId::Reg(0),
            port: PortId::Dst { op: 0, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        }
    }

    fn mk_reg_use() -> Access {
        Access {
            cell: CellId::Reg(0),
            port: PortId::Src { op: 0, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        }
    }

    fn mk_pred_def() -> Access {
        Access {
            cell: CellId::Pred(0),
            port: PortId::Dst { op: 0, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        }
    }

    fn mk_pred_use(guard: bool) -> Access {
        Access {
            cell: CellId::Pred(0),
            port: if guard { PortId::Guard } else { PortId::Src { op: 1, word: 0 } },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        }
    }

    // A number past 65,535 is refused with its value, and a float or a negative one as not whole. 256 and 300, which
    // a u8 could not hold, load as themselves (T16).
    #[test]
    fn a_refused_number_names_what_it_is() {
        let sr = |waw: Value| serde_json::json!({"class_equivalence": {"sm_100a": {"conflicts": {"IMMA": {"measured": {"waw": waw}}}}}});
        let refusal = |waw: Value| TimingDb::from_values(Arch::Sm100a, &Value::Null, &sr(waw)).err();
        assert!(matches!(refusal(serde_json::json!(65536)), Some(TimingError::OutOfRange { value: 65536, .. })));
        assert!(matches!(refusal(serde_json::json!(30.5)), Some(TimingError::NotWhole { .. })));
        assert!(matches!(refusal(serde_json::json!(-1)), Some(TimingError::NotWhole { .. })));
        assert!(refusal(serde_json::json!(30)).is_none());
        assert!(refusal(serde_json::json!(256)).is_none());
        assert!(refusal(serde_json::json!(300)).is_none());
    }

    // branch_guard_war's census pair figures run to 775 cycles on real tables, and they are kept whole: a u8 held
    // them at 255 below Python's floor (T16), and before SC1's R11 the loader wrapped them (347 read as 91).
    // sm_120a has a built-in guard law, so its table's is not read at all.
    #[test]
    fn a_census_pair_figure_past_255_is_kept_whole() {
        let tables = |arch: &str| serde_json::json!({"branch_guard_war": {arch: {
            "guard_readers": {"pipe_lsu": {"readers": ["LDS"], "sigs": {"LDS.128": {"cycles": 2}},
                                           "pairs": {"LDS.128|FSETP.GT.AND": 347}}},
            "guard_law": {"guard": 13, "producers": ["ISETP"], "pairs": {"ISETP.GT.AND|BRA": 408}}}}});
        let db = TimingDb::from_values(Arch::Sm103a, &Value::Null, &tables("sm_103a")).unwrap();
        assert_eq!(db.branch_guard.guard_readers["pipe_lsu"].pairs["LDS.128|FSETP.GT.AND"], 347);
        assert_eq!(db.branch_guard.guard_law.as_ref().unwrap().pairs["ISETP.GT.AND|BRA"], 408);
        let db = TimingDb::from_values(Arch::Sm120a, &Value::Null, &tables("sm_120a")).unwrap();
        assert!(db.branch_guard.guard_law.is_none());
    }

    // V16: the window horizons pass every floor the database holds: a raw_floors pair of 100, contract positions
    // of 120 and a bundle figure of 300 for every cell, and a census guard figure of 408 for the predicate cells.
    // With nothing past 63 every cell keeps 64, and 65,535 saturates rather than wrapping to 0.
    #[test]
    fn window_horizons_pass_every_floor_the_database_holds() {
        let sr = |raw: u64| {
            json!({"raw_floors": {"sm_103a": {"IADD3|FADD": {"cycles": raw}}},
                   "branch_guard_war": {"sm_103a": {"guard_law": {"guard": 13, "producers": ["LOP3"],
                                                                  "pairs": {"LOP3.LUT|LDG.E.EF.128": 408}}}}})
        };
        let h = |db: &TimingDb| {
            let w = db.window_horizons();
            (w.general, w.predicate)
        };
        let mut db = TimingDb::from_values(Arch::Sm103a, &Value::Null, &sr(100)).unwrap();
        assert_eq!(h(&db), (101, 409));
        db.contract_positions = Some(ContractPositions {
            exact_pos: [("IADD3|R|FADD".to_string(), 120)].into_iter().collect(),
            ..Default::default()
        });
        assert_eq!(h(&db), (121, 409));
        let bundle = |n: Cycles| MinedBundle {
            arch: "sm_103a".into(),
            full_raw: [("IADD3|R|FADD".to_string(), n)].into_iter().collect(),
            ..Default::default()
        };
        db.bundle = Some(bundle(300));
        assert_eq!(h(&db), (301, 409));
        db.bundle = Some(bundle(Cycles::MAX));
        assert_eq!(h(&db), (Cycles::MAX, Cycles::MAX));
        let small = TimingDb::from_values(Arch::Sm103a, &Value::Null, &json!({"raw_floors": {"sm_103a": {"IADD3|FADD": {"cycles": 20}}}})).unwrap();
        assert_eq!(h(&small), (64, 64));
    }

    // A pred_data of 65,535 is refused, as pred_data64 would answer one past it (L8).
    #[test]
    fn a_pred_data_at_the_largest_cycle_count_is_refused() {
        let law = |d: u64| json!({"archs": {"sm_120a": {"predicate": {"guard": 13, "data": d}}}});
        let refusal = |d: u64| TimingDb::from_values(Arch::Sm120a, &law(d), &Value::Null).err();
        assert!(matches!(refusal(65535), Some(TimingError::OutOfRange { value: 65535, .. })));
        assert!(refusal(65534).is_none());
    }

    /// Hardware mode takes a predicate data pair as measured only when its status is CONFIRMED or
    /// measured (hardware_timing._law_of). sm_120a marks data_pairs.IMAD.X inferred, and Rust lowered floors to it.
    #[test]
    fn an_inferred_predicate_pair_only_raises_in_hardware_mode() {
        use crate::law::HwLawAnswer;
        let law = json!({"archs": {"sm_120a": {"predicate": {
            "guard": 13, "data": 5, "measured_producers": ["IADD"],
            "data_pairs": {"IMAD.X": [5, 6], "SEL": [5, 6]},
            "_pairs_prov": {"status": "CONFIRMED"},
            "_item_status": {"data_pairs": {"IMAD.X": "inferred"}}}}}});
        let db = TimingDb::from_values(Arch::Sm120a, &law, &Value::Null).unwrap();
        let iadd = mk_inst("IADD", "IADD", PipeClass::Alu, vec![mk_pred_def()]);
        let imad_x = mk_inst("IMAD", "IMAD.X", PipeClass::Fma, vec![mk_pred_use(false)]);
        let sel = mk_inst("SEL", "SEL", PipeClass::Alu, vec![mk_pred_use(false)]);
        let (def, data) = (mk_pred_def(), mk_pred_use(false));
        assert_eq!(db.query_hardware_law_raw_guard(&iadd, &def, &imad_x, &data, None), Some(HwLawAnswer::RaiseOnly(5)));
        assert_eq!(db.query_hardware_law_raw_guard(&iadd, &def, &sel, &data, None), Some(HwLawAnswer::Measured(5)), "control");
    }

    /// A rule's units count as measured as `resolve` counts them. Its
    /// `units_status`, else its own `status`, decides, and an object `measured_forms` lists each form's evidence.
    /// An op whose units are inferred still has a domain, which raises, but no measured domain, which lowers.
    /// A loaded but empty contract-positions file samples no pair, as on main, because the bundle has no
    /// support counts.
    #[test]
    fn inferred_units_raise_but_never_lower_and_empty_contract_positions_sample_nothing() {
        let law = json!({"archs": {"sm_103a": {"pipe_map": {"rules": [
            {"forms": ["QFMA4"], "units": ["fma"], "status": "measured", "units_status": "inferred"},
            {"forms": ["QADD4"], "units": ["fma"], "status": "unknown"},
            {"forms": ["UIADD3", "UF*"], "units": ["uniform"], "status": "measured",
             "measured_forms": {"UIADD3": "CONFIRMED", "UFADD": "inferred", "_note": "UF* untimed"}},
            {"forms": ["UISETP"], "units": ["uniform"], "status": "measured",
             "measured_forms": {"_exact": 1, "UISETP.GE.AND": "measured"}},
            {"forms": ["VIADD"], "units": ["fma"], "status": "unknown"},
            {"forms": ["ULOP3"], "units": ["uniform"], "status": "measured", "measured_forms": []},
            {"forms": ["FFMA"], "units": ["fma"], "status": "measured", "measured_forms": ["FFMA"]}
        ]}}}});
        let db = TimingDb::from_values(Arch::Sm103a, &law, &Value::Null).unwrap();
        let measured = |sig: &str| db.law_units_measured_of(sig).is_some();
        assert!(measured("FFMA") && measured("UIADD3") && measured("UISETP.GE.AND"), "controls");
        // an `_exact` marker is read as Python reads it (1 is true), so a longer spelling is not the timed one
        for sig in ["QFMA4", "QADD4", "UFADD", "UFMUL", "UISETP.GT.AND", "UISETP.GE.AND.EX", "ULOP3", "VIADD"] {
            assert!(db.law_units_of(sig).is_some() && !measured(sig), "{sig} is inferred");
        }
        assert_eq!((db.domain_of("QFMA4"), db.domain_measured_of("QFMA4")), (2, 0));
        assert_eq!((db.domain_of("FFMA"), db.domain_measured_of("FFMA")), (2, 2));
        // a rule that names VIADD outranks its old default; a bare root under an `_exact` rule has no spelling
        assert_eq!((db.domain_of("VIADD"), db.domain_measured_of("VIADD")), (2, 0));
        assert_eq!((db.domain_of("UISETP"), db.domain_measured_of("UISETP")), (4, 0));

        let mut db = db;
        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def()]);
        let fadd = mk_inst("FADD", "FADD", PipeClass::Fma, vec![mk_reg_use()]);
        db.bundle = Some(MinedBundle {
            arch: "sm_103a".into(),
            strict_raw: [("FFMA|R|FADD".to_string(), 12)].into_iter().collect(),
            ..Default::default()
        });
        assert!(!db.pair_is_nvidia_sampled(&ffma, &fadd, "R", "R"), "no sampled sets loaded -> raise-only");
        db.bundle.as_mut().unwrap().strict_raw_sampled = Some(["FFMA|R|FADD".to_string()].into_iter().collect());
        assert!(db.pair_is_nvidia_sampled(&ffma, &fadd, "R", "R"), "control: no contract positions loaded");
        db.bundle.as_mut().unwrap().strict_raw_sampled = None;
        db.contract_positions = Some(ContractPositions::default());
        assert!(!db.pair_is_nvidia_sampled(&ffma, &fadd, "R", "R"));
    }

    /// IMAD.WIDE.U32's carry into IADD3.X takes its spelled key (5, measured) and IMAD.HI.U32's
    /// takes the root key IMAD|IADD3.X (5, inferred). Both keys were missed, so the read fell to pred_data 4,
    /// where silicon reads wrong.
    #[test]
    fn a_predicate_producer_pair_matches_by_spelling_and_root() {
        use crate::law::HwLawAnswer;
        let law = json!({"archs": {"sm_100a": {"predicate": {
            "guard": 13, "data": 4, "measured_producers": ["ISETP"],
            "data_producer_pairs": {"IMAD|IADD3.X": 5, "IMAD.WIDE.U32|IADD3.X": 5},
            "_item_status": {"data_producer_pairs": {"IMAD|IADD3.X": "inferred", "IMAD.WIDE.U32|IADD3.X": "measured"}}}}}});
        let db = TimingDb::from_values(Arch::Sm100a, &law, &Value::Null).unwrap();
        let mut wide = mk_inst("IMAD", "IMAD.WIDE.U32", PipeClass::Fma, vec![mk_pred_def()]);
        wide.sig_key = "IMAD.WIDE".into();
        let mut hi = mk_inst("IMAD", "IMAD.HI.U32", PipeClass::Fma, vec![mk_pred_def()]);
        hi.sig_key = "IMAD.HI".into();
        let iadd3_x = mk_inst("IADD3", "IADD3.X", PipeClass::Alu, vec![mk_pred_use(false)]);
        let (def, data) = (mk_pred_def(), mk_pred_use(false));
        assert_eq!(db.query_law_clamp_raw(&wide, &def, &iadd3_x, &data, false), Some(5));
        assert_eq!(db.query_law_clamp_raw(&hi, &def, &iadd3_x, &data, false), Some(5));
        assert_eq!(db.query_hardware_law_raw_guard(&wide, &def, &iadd3_x, &data, None), Some(HwLawAnswer::Measured(5)));
        assert_eq!(db.query_hardware_law_raw_guard(&hi, &def, &iadd3_x, &data, None), Some(HwLawAnswer::RaiseOnly(5)));
    }

    /// silicon_rules' pipe_of labels carry "pipe_", and two law routes compared them without it.
    /// FFMA into F2F (an XU reader that xu_consumers does not list) takes to_xu 4, as Python's raw_far does, and
    /// into an ADU reader raw_cross 5. Both answered nothing, so the law clamp never raised those reads.
    #[test]
    fn xu_and_adu_readers_are_found_by_their_prefixed_pipe() {
        let law = json!({"archs": {"sm_120a": {"domains": {"fma": ["FFMA"]},
            "forward": {"same": 4, "cross": 5, "to_xu": {"value": 4, "status": "CONFIRMED"},
                        "xu_producers": ["FFMA"], "xu_consumers": ["MUFU"]}}}});
        let sr = json!({"pipe_class_floors": {"sm_120a": {"pipe_of": {"FFMA": "pipe_fma", "F2F": "pipe_xu", "ISBERD": "pipe_adu"}}}});
        let db = TimingDb::from_values(Arch::Sm120a, &law, &sr).unwrap();
        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def()]);
        let f2f = mk_inst("F2F", "F2F.BF16.F32", PipeClass::Xu, vec![mk_reg_use()]);
        let isberd = mk_inst("ISBERD", "ISBERD", PipeClass::Adu, vec![mk_reg_use()]);
        let (def, src) = (mk_reg_def(), mk_reg_use());
        assert_eq!(db.query_law_clamp_raw(&ffma, &def, &f2f, &src, false), Some(4));
        assert_eq!(db.query_law_clamp_raw(&ffma, &def, &isberd, &src, false), Some(5));
    }

    #[test]
    fn commit4_timing_db_l4_to_l9_and_t1_to_t15() {
        let dir = std::env::temp_dir().join(format!("sass_tdb_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // T5 / Boundary V1: missing explicit path refuses.
        assert!(TimingDb::load_with_extras(
            Arch::Sm120a,
            Some(&dir.join("missing.json")),
            None,
            None,
            None
        )
        .is_err());

        // L5 + L6: BOM UTF-8 JSON bundle loads and mismatched arch refuses.
        let bom_bundle_p = dir.join("bom_sm100a.stim");
        let bom_json = b"\xef\xbb\xbf  {\"arch\":\"sm_100a\",\"full_raw\":{\"FFMA|R|FADD\":5}}";
        std::fs::write(&bom_bundle_p, bom_json).unwrap();
        assert!(matches!(
            TimingDb::load_with_extras(Arch::Sm120a, None, None, None, Some(&bom_bundle_p)),
            Err(TimingError::ArchMismatch { .. })
        ));
        let ok_b = MinedBundle::load(&bom_bundle_p).unwrap();
        assert_eq!(ok_b.full_raw.get("FFMA|R|FADD").copied(), Some(5));

        // L7: a cycle value past 65,535 in a floor table refuses with OutOfRange instead of truncating, and 300 loads
        // as itself (T16).
        let overflow_sr = dir.join("overflow_sr.json");
        std::fs::write(
            &overflow_sr,
            r#"{"raw_floors":{"sm_120a":{"IADD3|R|IADD3":{"cycles":65536}}}}"#,
        )
        .unwrap();
        assert!(matches!(
            TimingDb::load_with_extras(Arch::Sm120a, None, Some(&overflow_sr), None, None),
            Err(TimingError::OutOfRange { value: 65536, .. })
        ));
        std::fs::write(&overflow_sr, r#"{"raw_floors":{"sm_120a":{"IADD3|R|IADD3":{"cycles":300}}}}"#).unwrap();
        let db300 = TimingDb::load_with_extras(Arch::Sm120a, None, Some(&overflow_sr), None, None).unwrap();
        assert_eq!(db300.raw_pair_floors.get("IADD3|R|IADD3").copied(), Some(300));
        let _ = std::fs::remove_dir_all(&dir);

        // L9: mma_form_class does not overflow on extreme tile digits.
        assert_eq!(
            mma_form_class("HMMA.999999999999999999999.F32.F16").as_deref(),
            Some("MMA:?")
        );

        // L4: apply_base_bound keeps mined answer when base is None (figure > m cannot lower None).
        assert_eq!(
            TimingDb::apply_base_bound(Some((6, FloorProvenance::SiliconLaw, "bundle")), None, Some(2)),
            Some((6, FloorProvenance::SiliconLaw, "bundle"))
        );

        // Construct synthetic sm_120a TimingDb covering T1..T4, T7..T10, T13..T15, L8.
        let law_v = json!({
            "schema": "sass-isa/timing_law@1",
            "archs": {
                "sm_120a": {
                    "domains": {
                        "fma": ["FFMA", "FADD"],
                        "alu": ["I2F", "ISETP"]
                    },
                    "forward": {
                        "same": 4,
                        "cross": 5,
                        "class_b_bound": 6,
                        "wide_bound": 6,
                        "_prov": {"status": "inferred"}
                    },
                    "predicate": {
                        "guard": 13,
                        "data": 255,
                        "guard_readers": [],
                        "measured_producers": []
                    },
                    "upredicate": {"guard": 10, "bra": 8, "data": 4, "chain": 6, "measured_producers": []}
                }
            }
        });
        let sr_v = json!({
            "pipe_class_floors": {
                "sm_120a": {
                    "pipe_of": {"FFMA": "pipe_fma", "FADD": "pipe_fma", "I2F.S64": "pipe_fp64"},
                    "sensitive": [],
                    "cap": 8,
                    "pairs": {"pipe_fma|pipe_fp64|R": 5}
                }
            },
            "sb_raw_floors": {
                "sm_120a": {
                    "DOP": {
                        "conv": {"*": 11},
                        "conv_barrier_free": {"*": 13},
                        "alu": {"*": 9}
                    }
                }
            },
            "class_equivalence": {
                "sm_120a": {
                    "members": {"ALT_FFMA": {"representative": "FFMA", "representative_full": "FFMA"}},
                    "conflicts": {"BAD_OP": {"measured": {"raw": 7}}}
                }
            },
            "law_class_floors_meta": {
                "sm_120a": {"law_sha": law::timing_digest(&law_v).unwrap()}
            },
            "law_class_floors": {
                "sm_120a": {
                    "wide_bound|6|pipe_fma>I2F.S64|R|d0h0|D0h0|consumer|I2F": {"cycles": 4, "held": false},
                    "raw_cross|5|pipe_fma>pipe_alu|R|d0h0|D0h0": {"cycles": 3, "held": true}
                }
            },
            "law_read_figures": {
                "sm_120a": {
                    "FFMA|I2F.S64|R|d0h0|D0h0": 4
                }
            }
        });
        let mut db = TimingDb::from_values(Arch::Sm120a, &law_v, &sr_v).unwrap();

        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def()]);
        let alt_ffma = mk_inst("ALT_FFMA", "ALT_FFMA", PipeClass::Fma, vec![mk_reg_def()]);
        let i2f_s64 = mk_inst("I2F", "I2F.S64", PipeClass::Fp64, vec![mk_reg_use()]);
        let fadd = mk_inst("FADD", "FADD", PipeClass::Fma, vec![mk_reg_def(), mk_reg_use()]);
        let dadd = mk_inst("DADD", "DADD", PipeClass::Fp64, vec![mk_reg_def()]);
        let f2i = mk_inst("F2I", "F2I", PipeClass::Fp64, vec![mk_reg_use()]);
        let isetp = mk_inst("ISETP", "ISETP", PipeClass::Alu, vec![mk_pred_def()]);
        let iadd3_64 = mk_inst("IADD3", "IADD3.64", PipeClass::Alu, vec![mk_pred_def()]);
        let sel = mk_inst("SEL", "SEL", PipeClass::Alu, vec![mk_pred_use(true), mk_pred_use(false)]);
        let reg_def = mk_reg_def();
        let reg_use = mk_reg_use();
        let pred_def = mk_pred_def();
        let pred_data_use = mk_pred_use(false);
        let pred_guard_use = mk_pred_use(true);

        // T3: DOP->conv sb_raw_floors (11, barrier-free 13). T4 (the D-op into DMMA law) is tested end to end
        // in sass-sched: in the fixed chain, and raising a scoreboard answer in verify.
        assert_eq!(db.query_sb_raw(&dadd, &reg_def, &f2i, &reg_use).map(|a| a.cycles), Some(11));
        assert_eq!(db.query_sb_raw_check("DADD", "R", "R", "F2I", "d0h0", true), Some(13));

        // L8 + T7: pred_data == 255 with a wide producer answers 256, as Python does; forward._prov.status != measured prevents lowering.
        let mut b = MinedBundle {
            arch: "sm_120a".into(),
            ..Default::default()
        };
        b.full_raw.insert("FFMA|R|FADD".into(), 6);
        b.strict_waw.insert("FFMA|FADD".into(), 8);
        b.reference_raw.insert("FADD|R|FADD|0".into(), 9);
        b.strict_war.insert("SEL|ISETP".into(), 7);
        b.war_role_falls_def = Some(ROLE_DEF.into());
        b.war_role_falls.insert("SEL|A1h0|P|ISETP".into(), [7, 2, 10, 10]); // T2: n_obs < 30 rejected!
        db.bundle = Some(b);

        // T7: forward is inferred, so Hardware mode does NOT lower FFMA->FADD 6 -> 4!
        assert_eq!(
            db.query_raw(&ffma, &reg_def, &fadd, &reg_use, true, TimingMode::Hardware).cycles(),
            Some(6)
        );
        // L8: pred_data + 1 answers 256 for a pred_data of 255, where the u8 tables held it at 255.
        assert_eq!(
            db.query_law_clamp_raw(&iadd3_64, &pred_def, &sel, &pred_data_use, true),
            Some(256)
        );

        // T1: wide_bound=6 is clamped down to pooled class+figure 4 for FFMA->I2F.S64.
        assert_eq!(db.query_law_clamp_raw(&ffma, &reg_def, &i2f_s64, &reg_use, false), Some(4));

        // an unbound table or a table from another law cannot lower the six-cycle answer.
        for meta in [
            json!({}),
            json!({"law_sha": "0000000000000000"}),
            json!({"law_sha": 42}),
            json!({"law_sha": "none"}),
            Value::Null,
        ] {
            let mut stale = sr_v.clone();
            stale["law_class_floors_meta"]["sm_120a"] = meta.clone();
            let db = TimingDb::from_values(Arch::Sm120a, &law_v, &stale).unwrap();
            assert_eq!(
                db.query_law_clamp_raw(&ffma, &reg_def, &i2f_s64, &reg_use, false),
                Some(6),
                "metadata {meta}"
            );
        }

        // T2: n_obs < 30 does NOT take role fall (stays strict 7).
        assert_eq!(
            db.query_war(&sel, &pred_data_use, &isetp, &pred_def, true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(7)
        );

        // T13: reference fallback (9). Fixed-latency WAW law lowers strict_waw 8 -> 1 once forward is measured
        // and both forms are permitted by `waw_law_own_forms`.
        assert_eq!(
            db.query_raw(&fadd, &reg_def, &fadd, &reg_use, true, TimingMode::NvidiaMimicry).cycles(),
            Some(9)
        );
        assert_eq!(
            db.query_waw(&ffma, &reg_def, &fadd, &reg_def, true, TimingMode::NvidiaMimicry).cycles(),
            Some(8)
        );
        let mut db_meas = db.clone();
        db_meas.law.forward_measured = true;
        assert_eq!(
            db_meas
                .query_waw(&ffma, &reg_def, &fadd, &reg_def, true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(1)
        );
        if let Some(ref mut bm) = db_meas.bundle {
            bm.waw_law_own_forms = Some(["IADD3".to_string()].into_iter().collect());
        }
        assert_eq!(
            db_meas
                .query_waw(&ffma, &reg_def, &fadd, &reg_def, true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(8)
        );
        let strict = TimingQueryOpts::from_mode(TimingMode::StrictFailClosed);
        assert!(matches!(
            db.query_raw_with_opts(&ffma, &reg_def, &i2f_s64, &reg_use, true, strict),
            FloorQuery::UnknownRefused
        ));

        // T9 + T8: dual-use hardware predicate takes max of guard (13) and data.
        let mut db_p = db.clone();
        db_p.law.pred_guard = 13;
        db_p.law.pred_data = 4;
        assert_eq!(
            db_p.query_law_clamp_raw(&isetp, &pred_def, &sel, &pred_guard_use, true),
            Some(13)
        );
        // T10: class equivalence never enters when pair lacks evidence (returns None in Exact mode).
        assert_eq!(
            db.query_raw(&alt_ffma, &reg_def, &fadd, &reg_use, true, TimingMode::Exact).cycles(),
            None
        );
    }

    #[test]
    fn the_waw_law_keeps_a_mined_floor_for_a_form_no_pipe_rule_names() {
        // The forward numbers and the domain lists of sm_89's entry in timing/law.json: 4 and 5 confirmed on its
        // silicon, and lists that name FADD and LEA, which none of sm_89's pipe rules names. The two rules here are
        // not sm_89's: they make FMUL and IADD3 stand for forms that a measured rule names.
        let law = json!({"archs": {"sm_89": {
            "forward": {"same": 4, "cross": 5, "_prov": {"status": "CONFIRMED"}},
            "domains": {"alu": ["IADD3", "LEA", "LOP3", "SHF", "MOV"], "fma": ["FADD", "FFMA", "FMUL", "IMAD"]},
            "pipe_map": {"rules": [
                {"forms": ["FMUL"], "units": ["fma"], "status": "measured"},
                {"forms": ["IADD3"], "units": ["alu"], "status": "measured"}
            ]}
        }}});
        let mut db = TimingDb::from_values(Arch::Sm89, &law, &json!({})).unwrap();
        let mut bundle = MinedBundle { arch: "sm_89".into(), ..Default::default() };
        // NVIDIA's closest overwrites of each pair, as the mined tables hold them
        bundle.full_waw.insert("FADD|LEA".into(), 7);
        bundle.full_waw.insert("FMUL|IADD3".into(), 7);
        bundle.waw_law_own_forms = Some(["FADD", "FMUL", "IADD3", "LEA"].into_iter().map(String::from).collect());
        db.bundle = Some(bundle);
        let fadd = mk_inst("FADD", "FADD", PipeClass::Fma, vec![mk_reg_def(), mk_reg_use()]);
        let fmul = mk_inst("FMUL", "FMUL", PipeClass::Fma, vec![mk_reg_def(), mk_reg_use()]);
        let lea = mk_inst("LEA", "LEA", PipeClass::Alu, vec![mk_reg_def(), mk_pred_def()]);
        let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![mk_reg_def()]);
        let waw = |first: &TypedInst, second: &TypedInst| {
            db.query_waw(first, &mk_reg_def(), second, &mk_reg_def(), true, TimingMode::NvidiaMimicry).cycles()
        };
        // `FADD R12, R12, R13`, an FMUL, then `LEA R12, P0, R14, ...` (the sm_89 corpus's kernel 4214): Python's
        // waw_law_latency answers neither form there, so the mined 7 stands. The law's 2 lowered it.
        assert_eq!(waw(&fadd, &lea), Some(7));
        // Between two forms that measured rules name the law lowers as before: cross 5 - same 4 + 1.
        assert_eq!(waw(&fmul, &iadd3), Some(2));
    }

    #[test]
    fn p5808_regressions_guard_clamp_census_and_hw_cap() {
        // 4A + 4B + 4C:
        // - sm_89 predicate guard 12 is NOT forced up to 13 when `guard_law < 13`.
        // - SHF.R.S32.HI -> BRX non-fixed Cbu consumer R branch gets LAW_CLAMP `wide_bound = 5`.
        // - a `raw_floors` row holds over Hardware's `pred_guard = 13` whether its `"records"` are empty (census-only)
        //   or omitted, as hardware_timing.silicon_floor reads raw_evidence's cycles whatever its records.
        let law_89 = json!({
            "archs": {
                "sm_89": {
                    "domains": {"alu": ["LOP3", "ISETP", "SHF"]},
                    "forward": {"same": 4, "cross": 5, "class_b_bound": 6, "wide_bound": 5, "xu_producers": ["SHF"]},
                    "predicate": {"guard": 12, "data": 4, "guard_readers": ["BRA", "BRX"], "measured_producers": ["LOP3", "ISETP"]},
                    "upredicate": {"guard": 10, "bra": 8, "data": 4, "chain": 6, "measured_producers": []}
                }
            }
        });
        let sr_89 = json!({
            "raw_floors": {
                "sm_89": {
                    "ISETP|P|MOV": {"cycles": 4, "records": []},
                    "ISETP|P|ADD": {"cycles": 4}
                }
            },
            "branch_guard_war": {
                "sm_89": {
                    "guard_law": {"guard": 12, "producers": ["LOP3"], "readers": ["BRA"]}
                }
            }
        });
        let mut db89 = TimingDb::from_values(Arch::Sm89, &law_89, &sr_89).unwrap();

        let mut lop3 = mk_inst("LOP3", "LOP3.LUT", PipeClass::Alu, vec![mk_pred_def()]);
        lop3.ctrl.write_bar = 7;
        let bra = mk_inst("BRA", "BRA", PipeClass::Cbu, vec![mk_pred_use(true)]);
        assert_eq!(
            db89.query_raw(&lop3, &mk_pred_def(), &bra, &mk_pred_use(true), true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(13),
            "4A: sm_89 guard walk returns literal 13 regardless of law.pred_guard=12"
        );
        let mut bm_89 = crate::bundle::MinedBundle::default();
        bm_89.arch = "sm_89".into();
        bm_89.full_raw.insert("LOP3|P|BRA".into(), 15);
        db89.bundle = Some(bm_89);
        assert_eq!(
            db89.query_raw(&lop3, &mk_pred_def(), &bra, &mk_pred_use(true), true, TimingMode::Hardware)
                .cycles(),
            Some(13),
            "4A: sm_89 Hardware mode lowers bundle=15 to guard walk 13"
        );
        let law_75 = json!({"archs": {"sm_75": {"predicate": {"guard": 12}}}});
        let mut db75 = TimingDb::from_values(Arch::Sm75, &law_75, &sr_89).unwrap();
        assert_eq!(
            db75.query_raw(&lop3, &mk_pred_def(), &bra, &mk_pred_use(true), true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(12),
            "4A: sm_75 stays excluded from guard walk and keeps guard=12"
        );
        let _ = &mut db75;

        let mut isetp_120_law = law_89["archs"]["sm_89"].clone();
        isetp_120_law["predicate"]["guard"] = json!(13);
        let law_p = json!({"archs": {"sm_120a": isetp_120_law}});
        let sr_p = json!({
            "raw_floors": {
                "sm_120a": {
                    "ISETP|MUFU.RCP|P": {"cycles": 15, "records": []},
                    "ISETP|IADD3|P": {"cycles": 15}
                }
            }
        });
        let mut db_p = TimingDb::from_values(Arch::Sm120a, &law_p, &sr_p).unwrap();

        let shf = mk_inst("SHF", "SHF.R.S32.HI", PipeClass::Xu, vec![mk_reg_def()]);
        let brx = mk_inst("BRX", "BRX", PipeClass::Cbu, vec![mk_reg_use()]);
        assert_eq!(
            db_p.query_law_clamp_raw(&shf, &mk_reg_def(), &brx, &mk_reg_use(), true),
            Some(5),
            "4B: SHF.R.S32.HI -> BRX Cbu R must get wide_bound=5 via LAW_CLAMP"
        );

        let mut bm_120 = crate::bundle::MinedBundle::default();
        bm_120.arch = "sm_120a".into();
        bm_120.full_raw.insert("ISETP|P|MUFU.RCP".into(), 15);
        bm_120.full_raw.insert("ISETP|P|IADD3".into(), 15);
        db_p.bundle = Some(bm_120);
        let mut cp_120 = ContractPositions::default();
        cp_120.sampled_keys.insert("ISETP|P.G|MUFU".into());
        cp_120.sampled_keys.insert("ISETP|P.G|IADD3".into());
        db_p.contract_positions = Some(cp_120);

        let isetp = mk_inst("ISETP", "ISETP", PipeClass::Alu, vec![mk_pred_def()]);
        let mufu = mk_inst("MUFU", "MUFU.RCP", PipeClass::Xu, vec![mk_pred_use(true)]);
        let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![mk_pred_use(true)]);
        assert_eq!(
            db_p.query_raw(&isetp, &mk_pred_def(), &mufu, &mk_pred_use(true), true, TimingMode::Hardware)
                .cycles(),
            Some(15),
            "4C: a census-only raw_floors row (records=[]) holds over Hardware's pred_guard=13"
        );
        assert_eq!(
            db_p.query_raw(&isetp, &mk_pred_def(), &iadd3, &mk_pred_use(true), true, TimingMode::Hardware)
                .cycles(),
            Some(15),
            "4C: silicon-backed raw_floors (records not empty) must not lower below 15 in Hardware"
        );

        // 4D: Estimate-tier WAR & WAW caps preserve bundle estimates across all modes (matching Python).
        let mut db_bw = TimingDb::from_values(Arch::Sm120a, &law_p, &json!({})).unwrap();
        let mut bm = crate::bundle::MinedBundle::default();
        bm.arch = "sm_120a".into();
        bm.cap_war.insert("SHF".into(), 19);
        bm.cap_waw.insert("IADD".into(), 22);
        db_bw.bundle = Some(bm);
        let imad = mk_inst("IMAD", "IMAD.HI", PipeClass::Fma, vec![mk_reg_def()]);
        let iadd64 = mk_inst("IADD", "IADD.64", PipeClass::Alu, vec![mk_reg_def()]);
        let i2f_u64 = mk_inst("I2F", "I2F.U64", PipeClass::Xu, vec![mk_reg_def()]);

        for mode in [TimingMode::Conservative, TimingMode::NvidiaMimicry, TimingMode::Hardware] {
            assert_eq!(
                db_bw.query_war(&shf, &mk_reg_use(), &imad, &mk_reg_def(), true, mode).cycles(),
                Some(19),
                "4D: {mode:?} must keep cap_war=19"
            );
            assert_eq!(
                db_bw.query_waw(&iadd64, &mk_reg_def(), &i2f_u64, &mk_reg_def(), true, mode).cycles(),
                Some(22),
                "4D: {mode:?} must keep cap_waw=22"
            );
        }
    }

    #[test]
    fn systemic_gt15_bounds_and_guard_fixes_across_arches() {
        let law_100 = json!({
            "archs": {
                "sm_100a": {
                    "domains": {"alu": ["LOP3", "ISETP", "IADD", "IADD3"], "fma": ["FMUL"], "uniform": ["UIADD3", "UISETP"]},
                    "forward": {"same": 4, "cross": 5, "class_b_bound": 6, "wide_bound": 6, "_prov": {"status": "CONFIRMED"}},
                    "predicate": {"guard": 13, "guard64": 14, "data": 4, "measured_producers": ["ISETP"]},
                    "upredicate": {"guard": 10, "bra": 8, "data": 4, "chain": 6, "measured_producers": []}
                }
            }
        });
        let sr_100 = json!({
            "raw_floors": {
                "sm_100a": {
                    "FSETP|DFMA|P": {"cycles": 39, "records": []},
                    "LOP3|MUFU|P": {"cycles": 27, "records": []},
                    "R2P|SHF.HI|P": {"cycles": 26, "records": []},
                    "ISETP|STL.64|P": {"cycles": 23, "records": []},
                    "ISETP|I2FP.F32|P": {"cycles": 22, "records": []},
                    "HMMA.16816.F16|HMMA.16816.F16": {"cycles": 22}
                }
            },
            "branch_guard_war": {
                "sm_100a": {
                    "writer_pipes": {"pipe_alu": {"cycles": 5}},
                    "roots": ["ISETP", "FSETP"]
                }
            }
        });
        let mut db = TimingDb::from_values(Arch::Sm100a, &law_100, &sr_100).unwrap();
        let mut bm = crate::bundle::MinedBundle::default();
        bm.arch = "sm_100a".into();
        // Mined / strict rows (> 15) MUST stay preserved.
        bm.full_raw.insert("FMUL|R|F2I.S64.TRUNC".into(), 33);
        bm.full_war.insert("FMUL|F2I.S64.TRUNC".into(), 33);
        // Estimate-tier cap rows (> 15) are bound by physical_*_bound.
        bm.cap_raw.insert("FFMA|R".into(), 33);
        bm.cap_war.insert("FFMA".into(), 33);
        bm.classmax_waw.insert("IADD".into(), 22);
        bm.cap_waw.insert("IADD".into(), 22);
        bm.full_raw.insert("LOP3|P|VOTE.ALL".into(), 16);
        bm.cap_raw.insert("LOP3|P.D".into(), 16);
        bm.cap_raw.insert("ISETP|P.D".into(), 16);
        bm.full_war.insert("LD.E|IADD3".into(), 25);
        bm.cap_war.insert("LD".into(), 25);
        // <= 15 mimicry floor must stay untouched!
        bm.full_raw.insert("FMUL|R|F2I".into(), 14);
        bm.full_raw.insert("MOV64IUR|UR|UMOV".into(), 16);
        db.bundle = Some(bm);

        let fmul = mk_inst("FMUL", "FMUL", PipeClass::Fma, vec![mk_reg_def()]);
        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def()]);
        let mut f2i_trunc = mk_inst("F2I", "F2I.S64.TRUNC", PipeClass::Xu, vec![mk_reg_use(), mk_reg_def()]);
        f2i_trunc.latency_class = LatencyClass::Scoreboard;
        let mut f2i_est = mk_inst("F2I", "F2I.S64.RD", PipeClass::Xu, vec![mk_reg_use(), mk_reg_def()]);
        f2i_est.latency_class = LatencyClass::Scoreboard;
        let f2i_14 = mk_inst("F2I", "F2I", PipeClass::Xu, vec![mk_reg_use()]);
        let iadd64 = mk_inst("IADD", "IADD.64", PipeClass::Alu, vec![mk_reg_def()]);
        let mut i2f_f64 = mk_inst("I2F", "I2F.F64.S64", PipeClass::Xu, vec![mk_reg_def()]);
        i2f_f64.latency_class = LatencyClass::Scoreboard;
        let lop3 = mk_inst("LOP3", "LOP3.LUT", PipeClass::Alu, vec![mk_pred_def()]);
        let isetp64 = mk_inst("ISETP", "ISETP.S64", PipeClass::Alu, vec![mk_pred_def()]);
        let vote = mk_inst("VOTE", "VOTE.ALL", PipeClass::Alu, vec![mk_pred_use(false)]);
        let mut ld_e = mk_inst("LD", "LD.E", PipeClass::Lsu, vec![mk_pred_use(true)]);
        ld_e.latency_class = LatencyClass::Scoreboard;
        let mut ld_est = mk_inst("LD", "LD", PipeClass::Lsu, vec![mk_pred_use(true)]);
        ld_est.latency_class = LatencyClass::Scoreboard;
        let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![mk_pred_def()]);
        let fsetp = mk_inst("FSETP", "FSETP", PipeClass::Alu, vec![mk_pred_def()]);
        let dfma = mk_inst("DFMA", "DFMA", PipeClass::Fp64, vec![mk_pred_use(true)]);
        let mufu = mk_inst("MUFU", "MUFU", PipeClass::Xu, vec![mk_pred_use(true)]);
        let hmma = mk_inst("HMMA", "HMMA.16816.F16", PipeClass::Tensor, vec![mk_reg_def(), mk_reg_use()]);

        // 1. Mined AND estimate cap > 15 stay preserved (no physical_raw/war/waw lowering).
        assert_eq!(db.query_raw(&fmul, &mk_reg_def(), &f2i_trunc, &mk_reg_use(), true, TimingMode::Conservative).cycles(), Some(33));
        assert_eq!(db.query_raw(&fmul, &mk_reg_def(), &f2i_trunc, &mk_reg_use(), true, TimingMode::NvidiaMimicry).cycles(), Some(33));
        assert_eq!(db.query_raw(&fmul, &mk_reg_def(), &f2i_trunc, &mk_reg_use(), true, TimingMode::Hardware).cycles(), Some(33));
        assert_eq!(db.query_war(&fmul, &mk_reg_use(), &f2i_trunc, &mk_reg_def(), true, TimingMode::NvidiaMimicry).cycles(), Some(33));
        assert_eq!(db.query_raw(&ffma, &mk_reg_def(), &f2i_est, &mk_reg_use(), true, TimingMode::NvidiaMimicry).cycles(), Some(33));
        assert_eq!(db.query_raw(&ffma, &mk_reg_def(), &f2i_est, &mk_reg_use(), true, TimingMode::Hardware).cycles(), Some(33));
        assert_eq!(db.query_war(&ffma, &mk_reg_use(), &f2i_est, &mk_reg_def(), true, TimingMode::NvidiaMimicry).cycles(), Some(33));
        assert_eq!(db.query_war(&ffma, &mk_reg_use(), &f2i_est, &mk_reg_def(), true, TimingMode::Hardware).cycles(), Some(33));
        assert_eq!(db.query_raw(&fmul, &mk_reg_def(), &f2i_14, &mk_reg_use(), true, TimingMode::NvidiaMimicry).cycles(), Some(14));

        // 2. IADD.64 -> I2F.F64.S64 (cap/classmax WAW = 22) stays 22.
        assert_eq!(db.query_waw(&iadd64, &mk_reg_def(), &i2f_f64, &mk_reg_def(), true, TimingMode::NvidiaMimicry).cycles(), Some(22));
        assert_eq!(db.query_waw(&iadd64, &mk_reg_def(), &i2f_f64, &mk_reg_def(), true, TimingMode::Hardware).cycles(), Some(22));

        // 3. LOP3 -> VOTE.ALL = 16 stays 16, and unsampled cap_raw = 16 stays 16.
        assert_eq!(db.query_raw(&lop3, &mk_pred_def(), &vote, &mk_pred_use(false), true, TimingMode::NvidiaMimicry).cycles(), Some(16));
        assert_eq!(db.query_raw(&isetp64, &mk_pred_def(), &vote, &mk_pred_use(false), true, TimingMode::Hardware).cycles(), Some(16));

        // 4. Mined LD.E -> IADD3 = 25 AND cap LD -> IADD3 = 25 stay 25.
        assert_eq!(db.query_war(&ld_e, &mk_pred_use(true), &iadd3, &mk_pred_def(), true, TimingMode::NvidiaMimicry).cycles(), Some(25));
        assert_eq!(db.query_war(&ld_est, &mk_pred_use(true), &iadd3, &mk_pred_def(), true, TimingMode::NvidiaMimicry).cycles(), Some(25));
        assert_eq!(db.query_war(&ld_est, &mk_pred_use(true), &iadd3, &mk_pred_def(), true, TimingMode::Hardware).cycles(), Some(25));

        // 5. Census-only raw_floors (records=[]) > 15 stay intact, as do genuine MMA (22) & MOV64IUR (16)!
        assert_eq!(db.query_raw(&fsetp, &mk_pred_def(), &dfma, &mk_pred_use(true), true, TimingMode::NvidiaMimicry).cycles(), Some(39));
        assert_eq!(db.query_raw(&lop3, &mk_pred_def(), &mufu, &mk_pred_use(true), true, TimingMode::Hardware).cycles(), Some(27));
        assert_eq!(db.query_raw(&hmma, &mk_reg_def(), &hmma, &mk_reg_use(), true, TimingMode::NvidiaMimicry).cycles(), Some(22));
        let ureg_def = Access { cell: CellId::UReg(0), ..mk_reg_def() };
        let ureg_use = Access { cell: CellId::UReg(0), ..mk_reg_use() };
        let mov64iur = mk_inst("MOV64IUR", "MOV64IUR", PipeClass::Alu, vec![ureg_def]);
        let umov = mk_inst("UMOV", "UMOV", PipeClass::Udp, vec![ureg_use]);
        assert_eq!(db.query_raw(&mov64iur, &ureg_def, &umov, &ureg_use, true, TimingMode::NvidiaMimicry).cycles(), Some(16));
    }

    /// A uniform guard read by a consumer the law does not list took the data law (4 where the
    /// guard law says 10), in the scheduler and the verifier alike. Python sends every guard read to the guard value.
    #[test]
    fn a_uniform_guard_read_never_takes_the_data_law() {
        let law = json!({"archs": {"sm_100a": {"upredicate": {"guard": 10, "bra": 8, "data": 4,
            "measured_producers": ["UISETP"], "consumers": {"guard": ["UIADD3"], "data": ["USEL"], "bra": ["BRA"]}}}}});
        let mut db = TimingDb::from_values(Arch::Sm100a, &law, &json!({})).unwrap();
        let mut bm = MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bm.full_raw.insert("UISETP.NE.AND|UP|USEL".into(), 4);
        db.bundle = Some(bm);
        let up_def = Access { cell: CellId::UPred(0), ..mk_pred_def() };
        let up_guard = Access { cell: CellId::UPred(0), ..mk_pred_use(true) };
        let uisetp = mk_inst("UISETP", "UISETP.NE.AND", PipeClass::Udp, vec![up_def]);
        let usel = mk_inst("USEL", "USEL", PipeClass::Udp, vec![up_guard]);
        for mode in [TimingMode::Hardware, TimingMode::NvidiaMimicry] {
            assert_eq!(db.query_raw(&uisetp, &up_def, &usel, &up_guard, true, mode).cycles(), Some(10), "{mode:?}");
        }
    }

    /// guard_law._UP_LAW, which Python checks on its own in every mode: a UPn write with no barrier
    /// needs 11 cycles before a guard read, 9 before a BRA.U or other control-flow-unit read and 4 before a data
    /// read (VOTEU 5, 2 and 1). The hardware law's guard value, 10, accepted
    /// onnxruntime's UISETP UP0 -> @UP0 UIADD3 at 10 on sm_120a/hardware, where Python asks 11.
    #[test]
    fn issue_6095_uniform_predicate_guard_law() {
        let up_def = Access { cell: CellId::UPred(0), ..mk_pred_def() };
        let up_guard = Access { cell: CellId::UPred(0), ..mk_pred_use(true) };
        let up_data = Access { cell: CellId::UPred(0), ..mk_pred_use(false) };
        let writer = |root: &str, sig: &str, write_bar: u8| {
            let mut i = mk_inst(root, sig, PipeClass::Udp, vec![up_def]);
            i.ctrl.write_bar = write_bar;
            i
        };
        let guarded = mk_inst("UIADD3", "UIADD3", PipeClass::Udp, vec![up_guard]);
        let bra_u = mk_inst("BRA", "BRA.U", PipeClass::Cbu, vec![up_data]);
        let usel = mk_inst("USEL", "USEL", PipeClass::Udp, vec![up_data]);
        let needs = |db: &TimingDb, root: &str| {
            let w = writer(root, root, 7);
            [&guarded, &bra_u, &usel].map(|c| db.guard_walk_latency(&w, c, &c.accesses[0]))
        };
        let db120 = TimingDb::from_values(Arch::Sm120a, &Value::Null, &json!({})).unwrap();
        assert_eq!(needs(&db120, "UISETP"), [Some(11), Some(9), Some(4)]);
        assert_eq!(needs(&db120, "UR2UP"), [Some(11), Some(9), Some(4)], "any other UPn writer");
        assert_eq!(needs(&db120, "VOTEU"), [Some(5), Some(2), Some(1)]);
        // A producer that sets a write barrier, a producer that never runs, and sm_75 take no guard law.
        assert_eq!(db120.guard_walk_latency(&writer("UISETP", "UISETP", 0), &guarded, &up_guard), None);
        let mut never = writer("UISETP", "UISETP", 7);
        never.guard = Guard::Never;
        assert_eq!(db120.guard_walk_latency(&never, &guarded, &up_guard), None);
        let db75 = TimingDb::from_values(Arch::Sm75, &Value::Null, &json!({})).unwrap();
        assert_eq!(db75.guard_walk_latency(&writer("UISETP", "UISETP", 7), &guarded, &up_guard), None);

        // The query of a_uniform_guard_read_never_takes_the_data_law: 10 with a write barrier, and the guard law's 11
        // without one, after the hardware lowering too.
        let law = json!({"archs": {"sm_100a": {"upredicate": {"guard": 10, "bra": 8, "data": 4,
            "measured_producers": ["UISETP"], "consumers": {"guard": ["UIADD3"], "data": ["USEL"], "bra": ["BRA"]}}}}});
        let mut db = TimingDb::from_values(Arch::Sm100a, &law, &json!({})).unwrap();
        let mut bm = MinedBundle { arch: "sm_100a".into(), ..Default::default() };
        bm.full_raw.insert("UISETP.NE.AND|UP|USEL".into(), 4);
        db.bundle = Some(bm);
        let usel_guarded = mk_inst("USEL", "USEL", PipeClass::Udp, vec![up_guard]);
        for mode in [TimingMode::Hardware, TimingMode::NvidiaMimicry] {
            let barriered = writer("UISETP", "UISETP.NE.AND", 0);
            let free = writer("UISETP", "UISETP.NE.AND", 7);
            assert_eq!(db.query_raw(&barriered, &up_def, &usel_guarded, &up_guard, true, mode).cycles(), Some(10), "{mode:?}");
            assert_eq!(db.query_raw(&free, &up_def, &usel_guarded, &up_guard, true, mode).cycles(), Some(11), "{mode:?}");
        }
    }

    /// The shipped sm_100a row `IMMA.*|*` (16 cycles, bind_scoreboarded, mma_overwriters) was lost
    /// when the overwriter is itself an MMA, so a scoreboarded IMMA overwritten by an IMMA had no WAW law.
    #[test]
    fn an_mma_overwriter_takes_the_scoreboarded_wildcard_waw_law() {
        let sr = json!({"waw_floors": {"sm_100a": {"IMMA.*|*": {"cycles": 16, "bind_scoreboarded": true, "mma_overwriters": true}}}});
        let db = TimingDb::from_values(Arch::Sm100a, &Value::Null, &sr).unwrap();
        let imma = mk_inst("IMMA", "IMMA.16832.S8.S8", PipeClass::Tensor, vec![mk_reg_def()]);
        let mov = mk_inst("MOV", "MOV", PipeClass::Alu, vec![mk_reg_def()]);
        assert_eq!(db.query_sb_waw(&imma, &mov).map(|a| a.cycles), Some(16), "control");
        assert_eq!(db.query_sb_waw(&imma, &imma).map(|a| a.cycles), Some(16));
    }

    #[test]
    fn atoms_popc_and_arrive_do_not_inherit_exch_cell() {
        assert_eq!(
            lsu_reader_route("ATOMS.EXCH", "address").as_deref(),
            Some("atoms.address")
        );
        assert_eq!(lsu_reader_route("ATOMS.POPC.INC.32", "address"), None);
        assert_eq!(lsu_reader_route("ATOMS.ARRIVE.64", "address"), None);

        let law_v = json!({
            "archs": {
                "sm_120a": {
                    "forward": {
                        "_prov": {"status": "CONFIRMED"},
                        "same": {"value": 4, "status": "CONFIRMED"},
                        "cross": {"value": 5, "status": "CONFIRMED"},
                        "lsu_pairs": {
                            "IADD3|ATOMS|address": {"value": 1, "status": "measured"},
                            "IADD3|STS|address": {"value": 1, "status": "measured"},
                            "IADD3|STG|address": {"value": 1, "status": "measured"},
                            "IADD3|LDG|address": {"value": 2, "status": "CONFIRMED"},
                            "IADD3|SHFL|lane": {"value": 1, "status": "measured"}
                        }
                    },
                    "domains": {
                        "alu": ["IADD3", "LOP3"],
                        "fma": ["IMAD"],
                        "fmaheavy": [],
                        "class_b": [],
                        "uniform": ["UIADD3"]
                    },
                    "units": {
                        "alu": {"raw_same": {"value": 4, "status": "CONFIRMED"}, "raw_cross": {"value": 5, "status": "CONFIRMED"}},
                        "fma": {"raw_same": {"value": 4, "status": "CONFIRMED"}, "raw_cross": {"value": 5, "status": "CONFIRMED"}},
                        "fmaheavy": {"raw_same": {"value": 4, "status": "CONFIRMED"}, "raw_cross": {"value": 5, "status": "CONFIRMED"}},
                        "uniform": {"raw_to_alu": 10}
                    }
                }
            }
        });
        let db = TimingDb::from_values(Arch::Sm120a, &law_v, &json!({})).unwrap();
        let addr_lo = Access {
            cell: CellId::Reg(0),
            port: PortId::Addr { op: 1, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::ADDRESS,
            reuse_slot: None,
            reuse_flagged: false,
        };
        let addr_hi = Access {
            cell: CellId::Reg(1),
            port: PortId::Addr { op: 1, word: 1 },
            kind: AccessKind::Use,
            flags: AccessFlags::ADDRESS,
            reuse_slot: None,
            reuse_flagged: false,
        };
        let data_use = Access {
            cell: CellId::Reg(2),
            port: PortId::Src { op: 2, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let shfl_data = Access {
            cell: CellId::Reg(2),
            port: PortId::Src { op: 0, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let shfl_lane = Access {
            cell: CellId::Reg(0),
            port: PortId::Src { op: 1, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let lop3 = mk_inst("LOP3", "LOP3.LUT", PipeClass::Alu, vec![mk_reg_def()]);
        let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![mk_reg_def()]);

        let atoms_exch_reg = mk_inst("ATOMS", "ATOMS.EXCH", PipeClass::Lsu, vec![addr_lo, data_use]);
        let atoms_exch_rz = mk_inst("ATOMS", "ATOMS.EXCH", PipeClass::Lsu, vec![addr_lo]);
        let atoms_popc = mk_inst("ATOMS", "ATOMS.POPC.INC.32", PipeClass::Lsu, vec![addr_lo, data_use]);
        let atoms_arrive = mk_inst("ATOMS", "ATOMS.ARRIVE.64", PipeClass::Lsu, vec![addr_lo, data_use]);
        let sts_reg = mk_inst("STS", "STS", PipeClass::Lsu, vec![addr_lo, data_use]);
        let sts_rz = mk_inst("STS", "STS", PipeClass::Lsu, vec![addr_lo]);
        let stg_64_reg = mk_inst("STG", "STG.E", PipeClass::Lsu, vec![addr_lo, addr_hi, data_use]);
        let stg_64_rz = mk_inst("STG", "STG.E", PipeClass::Lsu, vec![addr_lo, addr_hi]);
        let stg_u32_reg = mk_inst("STG", "STG.E", PipeClass::Lsu, vec![addr_lo, data_use]);
        let ldg_64 = mk_inst("LDG", "LDG.E", PipeClass::Lsu, vec![addr_lo, addr_hi]);
        let ldg_u32 = mk_inst("LDG", "LDG.E", PipeClass::Lsu, vec![addr_lo]);
        let shfl_reg = mk_inst("SHFL", "SHFL.IDX", PipeClass::Lsu, vec![shfl_data, shfl_lane]);
        let shfl_rz = mk_inst("SHFL", "SHFL.IDX", PipeClass::Lsu, vec![shfl_lane]);

        assert_eq!(
            db.query_hardware_law_detail(&lop3, &mk_reg_def(), &atoms_exch_reg, &addr_lo, None, false)
                .map(|(c, _, _)| c),
            Some(1),
            "3-operand ATOMS.EXCH with live data reg keeps atoms.address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&lop3, &mk_reg_def(), &atoms_exch_rz, &addr_lo, None, false),
            None,
            "ATOMS.EXCH with RZ data must not use atoms.address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&lop3, &mk_reg_def(), &atoms_popc, &addr_lo, None, false),
            None,
            "LOP3 -> ATOMS.POPC.INC.32 must not inherit atoms.address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &atoms_popc, &addr_lo, None, false),
            None,
            "IADD3 -> ATOMS.POPC.INC.32 must not fall back to IADD3|ATOMS|address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &atoms_arrive, &addr_lo, None, false),
            None,
            "IADD3 -> ATOMS.ARRIVE.64 must not inherit IADD3|ATOMS|address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &sts_reg, &addr_lo, None, false)
                .map(|(c, _, _)| c),
            Some(1),
            "STS [R], R with live data reg keeps sts.address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &sts_rz, &addr_lo, None, false),
            None,
            "STS [R], RZ must not use sts.address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &stg_64_reg, &addr_lo, None, false)
                .map(|(c, _, _)| c),
            Some(1),
            "STG.E [R.64], R with live 64-bit addr + data keeps store.address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &stg_64_rz, &addr_lo, None, false),
            None,
            "STG.E [R.64], RZ must not use store.address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &stg_u32_reg, &addr_lo, None, false),
            None,
            "STG.E [R.U32+UR], R without 64-bit addr must not use store.address = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &ldg_64, &addr_lo, None, false)
                .map(|(c, _, _)| c),
            Some(2),
            "LDG.E [R.64] keeps load.address = 2"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &ldg_u32, &addr_lo, None, false),
            None,
            "LDG.E [R.U32+UR] without 64-bit addr must not use load.address = 2"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &shfl_reg, &shfl_lane, None, false)
                .map(|(c, _, _)| c),
            Some(1),
            "SHFL lane with live data reg keeps shfl.lane = 1"
        );
        assert_eq!(
            db.query_hardware_law_detail(&iadd3, &mk_reg_def(), &shfl_rz, &shfl_lane, None, false),
            None,
            "SHFL lane with RZ data must not use shfl.lane = 1"
        );
    }

    #[test]
    fn exact_preset_masks_estimates_in_exact_and_enables_in_conservative_verify() {
        let pol = PolicyConfig::from_preset(sass_policy::PolicyPreset::Exact);
        assert!(pol.use_estimates);
        assert_eq!(pol.verify_timing_mode, Some(TimingMode::Conservative));
        assert!(
            !TimingQueryOpts::from_policy(&pol, true, false).use_estimates,
            "synthesis under TimingMode::Exact must mask use_estimates to false"
        );
        assert!(
            TimingQueryOpts::from_policy_with_mode(&pol, pol.verify_timing_mode.unwrap(), true, false)
                .use_estimates,
            "Conservative verify under Exact preset must keep use_estimates enabled"
        );
    }

    #[test]
    fn issue_6074_physical_bounds_only_lower_estimate_tiers_and_respect_contracts() {
        // 1. sm_120a FSETP -> @P DFMA with census raw_floors = 39 keeps 39 in Mimicry & Hardware.
        let law_120 = json!({
            "archs": {
                "sm_120a": {
                    "domains": {"fma": ["FFMA", "FADD"]},
                    "forward": {"same": 4, "cross": 5, "class_b_bound": 6, "_prov": {"status": "CONFIRMED"}},
                    "predicate": {"guard": 13, "guard64": 14, "data": 4, "measured_producers": ["ISETP"]},
                    "upredicate": {"guard": 10, "bra": 8, "data": 4, "chain": 6, "measured_producers": []}
                }
            }
        });
        let sr_120 = json!({
            "raw_floors": {
                "sm_120a": {
                    "FSETP|DFMA|P": {"cycles": 39, "records": []}
                }
            }
        });
        let mut db = TimingDb::from_values(Arch::Sm120a, &law_120, &sr_120).unwrap();
        let mut bm = crate::bundle::MinedBundle::default();
        bm.arch = "sm_120a".into();
        bm.cap_raw.insert("FFMA|R".into(), 20);
        bm.full_raw.insert("FMUL|R|FADD".into(), 20);
        bm.full_war.insert("FFMA|FADD".into(), 25);
        bm.full_waw.insert("FMUL|FADD".into(), 22);
        bm.cap_war.insert("IADD3".into(), 25);
        bm.cap_waw.insert("IADD3".into(), 22);
        db.bundle = Some(bm);

        let fsetp = mk_inst("FSETP", "FSETP", PipeClass::Alu, vec![mk_pred_def()]);
        let dfma = mk_inst("DFMA", "DFMA", PipeClass::Fp64, vec![mk_pred_use(true)]);
        for mode in [TimingMode::NvidiaMimicry, TimingMode::Hardware] {
            assert_eq!(
                db.query_raw(&fsetp, &mk_pred_def(), &dfma, &mk_pred_use(true), true, mode).cycles(),
                Some(39)
            );
        }

        // 2. Active contract_positions strong pool = 18 bounds FFMA|R -> FADD to 18, while uncontracted FMUL|R -> FADD keeps 20.
        let mut cp = ContractPositions::default();
        cp.strong_pools.insert("FFMA|R|FADD".into(), 18);
        cp.strong_pools.insert("FMUL|R|FADD".into(), 18);
        db.contract_positions = Some(cp);
        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def()]);
        let fmul = mk_inst("FMUL", "FMUL", PipeClass::Fma, vec![mk_reg_def()]);
        let fadd = mk_inst("FADD", "FADD", PipeClass::Fma, vec![mk_reg_use(), mk_reg_def()]);
        assert_eq!(
            db.query_raw(&ffma, &mk_reg_def(), &fadd, &mk_reg_use(), true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(20)
        );
        assert_eq!(
            db.query_raw(&fmul, &mk_reg_def(), &fadd, &mk_reg_use(), true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(20)
        );

        // 3. Mined and estimate WAR/WAW both preserve bundle floors across Mimicry and Hardware.
        let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![mk_reg_def(), mk_reg_use()]);
        assert_eq!(
            db.query_war(&ffma, &mk_reg_use(), &fadd, &mk_reg_def(), true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(25)
        );
        assert_eq!(
            db.query_waw(&fmul, &mk_reg_def(), &fadd, &mk_reg_def(), true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(22)
        );
        assert_eq!(
            db.query_war(&iadd3, &mk_reg_use(), &fadd, &mk_reg_def(), true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(25)
        );
        assert_eq!(
            db.query_waw(&iadd3, &mk_reg_def(), &fadd, &mk_reg_def(), true, TimingMode::Hardware)
                .cycles(),
            Some(22)
        );
    }

    #[test]
    fn issue_6071_item11_pair_is_nvidia_sampled_with_empty_contract_positions() {
        let law_hw = json!({"archs": {"sm_100a": {
            "domains": {"fma": ["FFMA", "FADD", "FMUL"]},
            "forward": {"same": 8, "cross": 8, "_prov": {"status": "CONFIRMED"}}
        }}});
        let mut db = TimingDb::from_values(Arch::Sm100a, &law_hw, &json!({})).unwrap();
        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def()]);
        let fmul = mk_inst("FMUL", "FMUL", PipeClass::Fma, vec![mk_reg_def()]);
        let fadd = mk_inst("FADD", "FADD", PipeClass::Fma, vec![mk_reg_use()]);
        db.contract_positions = Some(ContractPositions::default());

        // .base sampled sets never bleed into pair_is_nvidia_sampled when active layer has n=0,
        // while .base numerical floor still bounds the active layer!
        let mut base = crate::bundle::MinedBundle {
            arch: "sm_100a".into(),
            strict_raw: [("FFMA|R|FADD".into(), 12), ("FMUL|R|FADD".into(), 12)].into_iter().collect(),
            strict_raw_sampled: Some(["FFMA|R|FADD".into()].into_iter().collect()),
            full_raw_sampled: Some(["FMUL|P|FADD".into()].into_iter().collect()),
            ..Default::default()
        };
        base.full_raw.insert("FFMA|R|FADD".into(), 12);
        db.bundle = Some(crate::bundle::MinedBundle {
            arch: "sm_100a".into(),
            strict_raw: [("FFMA|R|FADD".into(), 12)].into_iter().collect(),
            strict_raw_sampled: Some(AHashSet::new()),
            full_raw_sampled: Some(AHashSet::new()),
            base: Some(Box::new(base)),
            ..Default::default()
        });
        assert!(!db.pair_is_nvidia_sampled(&ffma, &fadd, "R", "R"), ".base must not bleed sampled");
        assert!(!db.pair_is_nvidia_sampled(&fmul, &fadd, "R", "R"));
        assert!(!db.pair_is_nvidia_sampled(&fmul, &fadd, "P", "P.G"));
        assert_eq!(
            db.query_raw(&ffma, &mk_reg_def(), &fadd, &mk_reg_use(), true, TimingMode::Hardware).cycles(),
            Some(12),
            "unsampled active layer keeps 12 in Hardware even when .base sampled"
        );

        // Active layer sampled lowers cleanly while .base=8 bounds active 12 -> 8.
        db.bundle.as_mut().unwrap().strict_raw_sampled = Some(["FFMA|R|FADD".into()].into_iter().collect());
        assert!(db.pair_is_nvidia_sampled(&ffma, &fadd, "R", "R"));
        assert_eq!(
            db.query_raw(&ffma, &mk_reg_def(), &fadd, &mk_reg_use(), true, TimingMode::Hardware).cycles(),
            Some(8)
        );

        // Legacy bundle without sampled sets + empty ContractPositions must still fail closed.
        db.bundle = Some(crate::bundle::MinedBundle {
            arch: "sm_100a".into(),
            strict_raw: [("FFMA|R|FADD".into(), 12)].into_iter().collect(),
            ..Default::default()
        });
        assert!(!db.pair_is_nvidia_sampled(&ffma, &fadd, "R", "R"));
    }

    /// The top layer knows the pair only by a calibrated estimate of 3, which a clean window may take, and the base
    /// layer holds it strict at 7 with no figure. A covered window takes no estimate, so it answers the base's 7, and a
    /// clean one would answer 3 (`apply_base_bound_tier`). Rust can hold clean a window the reference holds covered, so
    /// a clean answer is raised to the covered one.
    #[test]
    fn a_clean_window_is_never_answered_below_the_same_window_covered() {
        let mut db = TimingDb::from_values(Arch::Sm100a, &json!({}), &json!({})).unwrap();
        let reader = mk_inst("XRD", "XRD", PipeClass::Alu, vec![mk_reg_use()]);
        let writer = mk_inst("XWR", "XWR", PipeClass::Alu, vec![mk_reg_def()]);
        let base = crate::bundle::MinedBundle {
            arch: "sm_100a".into(),
            strict_war: [("XRD|XWR".into(), 7)].into_iter().collect(),
            ..Default::default()
        };
        db.bundle = Some(crate::bundle::MinedBundle {
            arch: "sm_100a".into(),
            calib_war: [("XRD|XWR".into(), 3)].into_iter().collect(),
            base: Some(Box::new(base)),
            ..Default::default()
        });
        let war = |clean: bool| db.query_war(&reader, &mk_reg_use(), &writer, &mk_reg_def(), clean, TimingMode::Conservative).cycles();
        assert_eq!(war(false), Some(7), "control: a covered window takes the base's strict 7");
        assert_eq!(war(true), Some(7));
    }

    #[test]
    fn issue_6071_item13_guard_walk_non_guard_readers_and_census_in_exact_ultraslow() {
        let sr = json!({
            "branch_guard_war": {
                "sm_103a": {
                    "guard_law": {
                        "guard": 13,
                        "producers": ["ISETP", "LOP3"],
                        "pairs": {"LOP3.LUT|LDG.E.EF.128": 408}
                    }
                }
            }
        });
        let mut db = TimingDb::from_values(Arch::Sm103a, &json!({}), &sr).unwrap();
        let mut bm = crate::bundle::MinedBundle::default();
        bm.arch = "sm_103a".into();
        bm.strict_raw.insert("ISETP.GT.AND|P.D|VOTE.ALL".into(), 4);
        bm.strict_raw.insert("ISETP.GT.AND|P.D|SEL".into(), 4);
        bm.strict_raw.insert("LOP3.LUT|P.G|LDG.E.EF.128".into(), 15);
        bm.full_raw.insert("LOP3|P|LDG.E".into(), 4);
        db.bundle = Some(bm);

        let mut isetp = mk_inst("ISETP", "ISETP.GT.AND", PipeClass::Alu, vec![mk_pred_def()]);
        isetp.ctrl.write_bar = 7;
        let vote = mk_inst("VOTE", "VOTE.ALL", PipeClass::Alu, vec![mk_pred_use(false)]);
        let sel = mk_inst("SEL", "SEL", PipeClass::Alu, vec![mk_pred_use(false)]);
        let mut lop3 = mk_inst("LOP3", "LOP3.LUT", PipeClass::Alu, vec![mk_pred_def()]);
        lop3.ctrl.write_bar = 7;
        let mut ldg128 = mk_inst("LDG", "LDG.E.EF.128", PipeClass::Lsu, vec![mk_pred_use(true)]);
        ldg128.sig_key = "LDG.E".into();

        // Non-data P consumer VOTE.ALL raises 4 -> 13 across every mode; data reader SEL keeps 4.
        for mode in [
            TimingMode::Conservative,
            TimingMode::Exact,
            TimingMode::NvidiaMimicry,
            TimingMode::Hardware,
        ] {
            assert_eq!(
                db.query_raw(&isetp, &mk_pred_def(), &vote, &mk_pred_use(false), true, mode).cycles(),
                Some(13),
                "{mode:?}"
            );
            assert_eq!(
                db.query_raw(&isetp, &mk_pred_def(), &sel, &mk_pred_use(false), true, mode).cycles(),
                Some(4),
                "{mode:?}"
            );
        }
        let mut ultra = TimingQueryOpts::from_mode(TimingMode::NvidiaMimicry);
        ultra.ultraslow = true;
        assert_eq!(
            db.query_raw_with_opts(&isetp, &mk_pred_def(), &vote, &mk_pred_use(false), true, ultra)
                .cycles(),
            Some(13)
        );

        // sm_103a census pair 408 must NOT raise strict 15 in Exact or Ultraslow; pooled 4 still raises to 13.
        for opts in [
            TimingQueryOpts::from_mode(TimingMode::Exact),
            ultra,
            TimingQueryOpts::from_mode(TimingMode::Conservative),
        ] {
            assert_eq!(
                db.query_raw_with_opts(&lop3, &mk_pred_def(), &ldg128, &mk_pred_use(true), true, opts)
                    .cycles(),
                Some(15)
            );
        }
        let mut ldg = mk_inst("LDG", "LDG.E", PipeClass::Lsu, vec![mk_pred_use(true)]);
        ldg.sig_key = "LDG.E".into();
        for opts in [TimingQueryOpts::from_mode(TimingMode::Exact), ultra] {
            assert_eq!(
                db.query_raw_with_opts(&lop3, &mk_pred_def(), &ldg, &mk_pred_use(true), true, opts)
                    .cycles(),
                Some(13)
            );
        }
    }

    #[test]
    fn issue_6071_item14_depbar_le_clamped_to_4_in_issue_floors() {
        let sr = json!({
            "issue_floors": {
                "sm_120a": {
                    "DEPBAR.LE": {"default": 0, "floors": {"LDS": 2}, "exempt": []}
                }
            }
        });
        let db = TimingDb::from_values(Arch::Sm120a, &json!({}), &sr).unwrap();
        let depbar_le = mk_inst("DEPBAR", "DEPBAR.LE", PipeClass::Lsu, vec![]);
        let lds = mk_inst("LDS", "LDS", PipeClass::Lsu, vec![]);
        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![]);
        let nop = mk_inst("NOP", "NOP", PipeClass::Unknown, vec![]);
        assert_eq!(db.query_issue_floor(&depbar_le, &lds, false).map(|x| x.0), Some(4));
        assert_eq!(db.query_issue_floor(&depbar_le, &ffma, false).map(|x| x.0), Some(4));
        assert_eq!(db.query_issue_floor(&depbar_le, &nop, false), None);
        assert_eq!(db.issue_floor_spec_max(&depbar_le), Some(4));
    }

    #[test]
    fn timing_digest_matches_python_and_keeps_the_order_of_the_law() {
        // resolve.timing_digest(resolve.law_from_bytes(...)) on the same ordered JSON.
        let mut law = json!({"schema": "sass-isa/timing_law@1", "_sha": "bogus", "archs": {
            "sm_120a": {"b": [{"contract": {"name": "q"}, "_sha": "nested", "_contract": 8},
                              "Δ", 1.0, 1e-5, 1e-4, 1e16], "a": false}
        }});
        let expected = Some("a0641b4382051bfa");
        assert_eq!(law::timing_digest(&law).as_deref(), expected);
        law["_sha"] = json!("new file");
        law["archs"]["sm_120a"]["b"][0] = json!({"_sha": "nested"});
        assert_eq!(law::timing_digest(&law).as_deref(), expected);
        let b = law["archs"]["sm_120a"]["b"].clone();
        law["archs"]["sm_120a"] = json!({"a": false, "b": b});
        assert_ne!(law::timing_digest(&law).as_deref(), expected);
        law["archs"]["sm_120a"] = json!({"b": b, "a": false});
        law["archs"]["sm_120a"]["b"][0]["_sha"] = json!("changed");
        assert_ne!(law::timing_digest(&law).as_deref(), expected);
        assert!(law::timing_digest(&json!({"archs": {}})).is_none());
    }

    #[test]
    fn changing_the_law_discards_both_layers_of_floors_figures_and_holds() {
        let mut law = json!({"schema": "sass-isa/timing_law@1", "archs": {"sm_120a": {}}});
        let mut sr = json!({
            "law_class_floors_meta": {"sm_120a": {"law_sha": law::timing_digest(&law).unwrap()}}
        });
        for layer in ["", "_campaign"] {
            sr[format!("law_class_floors{layer}")] = json!({"sm_120a": {
                "pair": {"cycles": 800}, "held": {"cycles": 2, "held": true}
            }});
            sr[format!("law_read_figures{layer}")] = json!({"sm_120a": {"read": 900}});
        }
        let load = |law: &Value| TimingDb::from_values(Arch::Sm120a, law, &sr).unwrap();
        let db = load(&law);
        assert_eq!(db.law_class_floors["pair"], 800);
        assert_eq!(db.law_class_floors_campaign["pair"], 800);
        assert!(db.law_class_floors_held.contains("held"));
        assert!(db.law_class_floors_campaign_held.contains("held"));
        assert_eq!(db.law_read_figures["read"], 900);
        assert_eq!(db.law_read_figures_campaign["read"], 900);
        assert_eq!(db.largest_table, 900);
        law["archs"]["sm_120a"]["forward"] = json!({"same": 4});
        for other in [&law, &Value::Null] {
            let db = load(other);
            assert!(db.law_class_floors.is_empty() && db.law_class_floors_campaign.is_empty());
            assert!(
                db.law_class_floors_held.is_empty() && db.law_class_floors_campaign_held.is_empty()
            );
            assert!(db.law_read_figures.is_empty() && db.law_read_figures_campaign.is_empty());
            assert!(db.largest_table < 800);
        }
    }

    fn load_real_timing(arch: Arch, with_sr: bool) -> TimingDb {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let law_p = manifest.join("../../../timing/law.json");
        let sr_p = manifest.join("../../../tools/stall/silicon_rules.json");
        TimingDb::load(arch, Some(&law_p), with_sr.then_some(sr_p.as_path())).unwrap()
    }

    // sm_103a's `raw_floors` row ISETP|MUFU|P (14 cycles, `"records": []`) is census-only: NVIDIA's minimum kept for
    // want of evidence below it. `hardware_timing.silicon_floor` counts it, so Hardware's observed floor for an
    // ISETP -> @P MUFU guard read is 14, not the guard law's 13 (sm_103a hardware 966).
    #[test]
    fn census_only_raw_floor_is_a_hardware_silicon_floor() {
        let db103 = load_real_timing(Arch::Sm103a, true);
        let isetp = mk_inst("ISETP", "ISETP", PipeClass::Alu, vec![mk_pred_def()]);
        let mut mufu = mk_inst("MUFU", "MUFU", PipeClass::Xu, vec![mk_pred_use(true)]);
        mufu.full_sig = "MUFU.RCP".into();
        let floor = db103.silicon_measured_raw_floor(&isetp, &mk_pred_def(), &mufu, &mk_pred_use(true));
        assert!(floor.is_some_and(|c| c >= 14), "ISETP -> @P MUFU silicon floor got {floor:?}");
    }

    // sm_100a's law has no `forward.to_xu`, so `resolve._ready_fixed` reads an xu reader by the forwarding class: FSEL
    // (alu) -> MUFU (domain "none") is raw_cross 5, an inferred bound the law clamp admits in every non-exact mode.
    // NVIDIA's class floor of 4 lowers it only for a read with its own clean window (MUFU.RCP has one, MUFU.LG2 none),
    // and Hardware never lowers by it (sm_100a hardware 10978).
    #[test]
    fn law_clamp_reads_an_xu_reader_by_the_forwarding_class_without_to_xu() {
        let db100 = load_real_timing(Arch::Sm100a, true);
        let fsel = mk_inst("FSEL", "FSEL", PipeClass::Alu, vec![mk_reg_def()]);
        let lg2 = mk_inst("MUFU", "MUFU.LG2", PipeClass::Xu, vec![mk_reg_use()]);
        let rcp = mk_inst("MUFU", "MUFU.RCP", PipeClass::Xu, vec![mk_reg_use()]);
        assert_eq!(db100.query_law_clamp_raw(&fsel, &mk_reg_def(), &lg2, &mk_reg_use(), false), Some(5));
        assert_eq!(db100.query_law_clamp_raw(&fsel, &mk_reg_def(), &rcp, &mk_reg_use(), false), Some(4));
        assert_eq!(db100.query_hardware_law_raw_guard(&fsel, &mk_reg_def(), &lg2, &mk_reg_use(), None), None);
    }

    // `LEA R24, R28, R32, 0x2`, then `IMAD.WIDE R26, R24, R36, R24`: R24 is read as D0 and D2, and sm_120a's
    // `LEA|IMAD.WIDE|h0` half pair confirms D0h0 at 4 and D2h0 at 5. `resolve.pair_readiness_of` takes the largest
    // role value with the weakest role status, so the read is a measured 5, not a raise-only one.
    #[test]
    fn two_measured_read_roles_that_differ_stay_measured() {
        use crate::law::HwLawAnswer;
        let db120 = load_real_timing(Arch::Sm120a, true);
        let reg = |r: u8, port: PortId, kind: AccessKind| Access {
            cell: CellId::Reg(r),
            port,
            kind,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let r24_def = reg(24, PortId::Dst { op: 0, word: 0 }, AccessKind::Def);
        let lea = mk_inst("LEA", "LEA", PipeClass::Alu, vec![r24_def]);
        let r24_as_d0 = reg(24, PortId::Src { op: 0, word: 0 }, AccessKind::Use);
        let imad_wide = mk_inst(
            "IMAD",
            "IMAD.WIDE",
            PipeClass::Fma,
            vec![
                reg(26, PortId::Dst { op: 0, word: 0 }, AccessKind::Def),
                reg(27, PortId::Dst { op: 0, word: 1 }, AccessKind::Def),
                r24_as_d0,
                reg(36, PortId::Src { op: 1, word: 0 }, AccessKind::Use),
                reg(24, PortId::Src { op: 2, word: 0 }, AccessKind::Use),
                reg(25, PortId::Src { op: 2, word: 1 }, AccessKind::Use),
            ],
        );
        assert_eq!(
            db120.query_hardware_law_raw_guard(&lea, &r24_def, &imad_wide, &r24_as_d0, None),
            Some(HwLawAnswer::Measured(5))
        );
    }

    #[test]
    fn issue_6071_item15_raw_bound_forms_and_hfma2_to_ffma_on_sm90a() {
        use crate::law::HwLawAnswer;
        let db100 = load_real_timing(Arch::Sm100a, true);
        let qfma4 = mk_inst("QFMA4", "QFMA4", PipeClass::Fma, vec![mk_reg_use()]);
        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def(), mk_reg_use()]);
        for op in ["FADD2", "FFMA2", "FMUL2"] {
            let prod = mk_inst(op, op, PipeClass::Fma, vec![mk_reg_def()]);
            let cons = if op == "FADD2" { &qfma4 } else { &ffma };
            assert_eq!(
                db100.query_hardware_law_raw_guard(&prod, &mk_reg_def(), cons, &mk_reg_use(), None),
                Some(HwLawAnswer::RaiseOnly(4)),
                "{op} must be RaiseOnly(4)"
            );
        }
        assert_eq!(
            db100.query_hardware_law_raw_guard(&ffma, &mk_reg_def(), &qfma4, &mk_reg_use(), None),
            Some(HwLawAnswer::Measured(4))
        );

        let db90_no_sr = load_real_timing(Arch::Sm90a, false);
        let hfma2 = mk_inst("HFMA2", "HFMA2", PipeClass::Fma, vec![mk_reg_def()]);
        let ffma90 = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_use()]);
        assert_eq!(db90_no_sr.domain_measured_of("HFMA2"), 0);
        assert!(db90_no_sr.is_raw_bound_form("HFMA2"));
        let standalone = db90_no_sr
            .query_raw(&hfma2, &mk_reg_def(), &ffma90, &mk_reg_use(), true, TimingMode::NvidiaMimicry)
            .cycles();
        assert!(standalone.is_some_and(|c| c >= 5), "HFMA2 -> FFMA got {standalone:?}");

        let db90 = load_real_timing(Arch::Sm90a, true);
        assert_eq!(
            db90.query_raw(&hfma2, &mk_reg_def(), &ffma90, &mk_reg_use(), true, TimingMode::NvidiaMimicry)
                .cycles(),
            Some(5)
        );
    }

    #[test]
    fn issue_6071_item16_inferred_domains_full_sig_xu_viadd_ur_waw_umov64_ulea_dsetp() {
        use crate::law::HwLawAnswer;
        // Bullet 1: no-bundle sm_100a QFMA4 -> IADD3 with raw_floors = 2 raises to 5; without floor gives 8.
        let sr1 = json!({"raw_floors": {"sm_100a": {"QFMA4|IADD3": {"cycles": 2}}}});
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let law_v: serde_json::Value = serde_json::from_slice(
            &std::fs::read(manifest.join("../../../timing/law.json")).unwrap(),
        )
        .unwrap();
        let db1_floor = TimingDb::from_values(Arch::Sm100a, &law_v, &sr1).unwrap();
        let db1_empty = TimingDb::from_values(Arch::Sm100a, &law_v, &Value::Null).unwrap();
        let qfma4 = mk_inst("QFMA4", "QFMA4", PipeClass::Fma, vec![mk_reg_def()]);
        let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![mk_reg_use()]);
        assert_eq!(
            db1_floor
                .query_raw(&qfma4, &mk_reg_def(), &iadd3, &mk_reg_use(), true, TimingMode::Conservative)
                .cycles(),
            Some(5)
        );
        assert_eq!(
            db1_empty
                .query_raw(&qfma4, &mk_reg_def(), &iadd3, &mk_reg_use(), true, TimingMode::Conservative)
                .cycles(),
            Some(8)
        );

        // Bullet 2 + Bullet 4: full-sig domain lookups + VIADD not poisoned or fabricated as ALU.
        let law_24 = json!({"archs": {"sm_103a": {
            "fixed_overrides": {"values": {"VIADD.SAT": {"lat": 3, "latx": 5}}},
            "pipe_map": {"rules": [
                {"forms": ["FADD"], "units": ["fma"], "status": "measured", "measured_forms": ["FADD.RZ"]},
                {"forms": ["UISETP"], "units": ["uniform"], "status": "measured", "measured_forms": {"_exact": true, "UISETP.GE.AND": "measured"}},
                {"forms": ["VIADD"], "units": ["fma"], "status": "unknown"}
            ]}
        }}});
        let db24 = TimingDb::from_values(Arch::Sm103a, &law_24, &Value::Null).unwrap();
        assert_eq!(db24.domain_measured_of("FADD.RZ"), 2);
        assert_eq!(db24.domain_measured_of("FADD"), 0);
        assert_eq!(db24.domain_measured_of("UISETP.GE.AND"), 4);
        assert_eq!(db24.domain_measured_of("UISETP.GT.AND"), 0);
        assert_eq!((db24.domain_of("VIADD"), db24.domain_measured_of("VIADD")), (2, 0));
        let db_empty_100 = TimingDb::from_values(Arch::Sm100a, &json!({}), &Value::Null).unwrap();
        assert_eq!(db_empty_100.domain_measured_of("VIADD"), 0);

        // Bullet 3: XU shortcut when pd == 0 must be RaiseOnly, not Measured.
        let law_3 = json!({"archs": {"sm_120a": {
            "forward": {"same": 4, "cross": 5, "to_xu": {"value": 4, "status": "CONFIRMED"},
                        "xu_producers": ["MYOP"], "xu_consumers": ["MUFU"]}
        }}});
        let db3 = TimingDb::from_values(Arch::Sm120a, &law_3, &Value::Null).unwrap();
        let myop = mk_inst("MYOP", "MYOP", PipeClass::Alu, vec![mk_reg_def()]);
        let mufu = mk_inst("MUFU", "MUFU", PipeClass::Xu, vec![mk_reg_use()]);
        assert_eq!(
            db3.query_hardware_law_raw_guard(&myop, &mk_reg_def(), &mufu, &mk_reg_use(), None),
            Some(HwLawAnswer::RaiseOnly(4))
        );

        // Bullet 5: UR WAW with inferred UIADD3 must NOT lower full_waw = 12 to 1.
        let law_5 = json!({"archs": {"sm_100a": {
            "units": {"uniform": {
                "to_uniform": {"value": 4, "status": "CONFIRMED"},
                "to_vector": {"value": 6, "status": "CONFIRMED"},
                "to_far": {"value": 8, "status": "CONFIRMED"}
            }},
            "pipe_map": {"rules": [{"forms": ["UIADD3"], "units": ["uniform"], "units_status": "inferred"}]}
        }}});
        let mut db5 = TimingDb::from_values(Arch::Sm100a, &law_5, &Value::Null).unwrap();
        db5.bundle = Some(crate::bundle::MinedBundle {
            arch: "sm_100a".into(),
            full_waw: [("UIADD3|UIADD3".into(), 12)].into_iter().collect(),
            ..Default::default()
        });
        let ureg = Access { cell: CellId::UReg(0), ..mk_reg_def() };
        let uiadd3 = mk_inst("UIADD3", "UIADD3", PipeClass::Udp, vec![ureg]);
        assert_eq!(
            db5.query_waw(&uiadd3, &ureg, &uiadd3, &ureg, true, TimingMode::Hardware).cycles(),
            Some(12)
        );

        // Bullet 6: UMOV.64 most-specific fixed override.
        let law_6 = json!({"archs": {"sm_100a": {
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {
                "UMOV": {"lat": 1, "latx": 1},
                "UMOV.64": {"lat": 2, "latx": 3}
            }},
            "domains": {"alu": ["IADD3"], "uniform": ["UIADD3"]}
        }}});
        let db6 = TimingDb::from_values(Arch::Sm100a, &law_6, &Value::Null).unwrap();
        let udef = Access { cell: CellId::UReg(0), ..mk_reg_def() };
        let uuse = Access { cell: CellId::UReg(0), ..mk_reg_use() };
        let umov = mk_inst("UMOV", "UMOV", PipeClass::Udp, vec![udef]);
        let umov64 = mk_inst("UMOV", "UMOV.64", PipeClass::Udp, vec![udef]);
        let uiadd3_r = mk_inst("UIADD3", "UIADD3", PipeClass::Udp, vec![uuse]);
        let iadd3_u = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![uuse]);
        assert_eq!(db6.query_hardware_law_raw_guard(&umov64, &udef, &uiadd3_r, &uuse, None), Some(HwLawAnswer::Measured(2)));
        assert_eq!(db6.query_hardware_law_raw_guard(&umov64, &udef, &iadd3_u, &uuse, None), Some(HwLawAnswer::Measured(3)));
        assert_eq!(db6.query_hardware_law_detail(&umov, &udef, &uiadd3_r, &uuse, None, false), Some((1, true, "pair:umov")));
        assert_eq!(db6.query_hardware_law_detail(&umov, &udef, &iadd3_u, &uuse, None, false), Some((1, true, "raw_cross")));

        // Item 19 comment: real law.json ULEA vs ULEA.HI, and DSETP off standalone ALU pred route.
        let db120 = load_real_timing(Arch::Sm120a, false);
        let ulea = mk_inst("ULEA", "ULEA", PipeClass::Udp, vec![udef]);
        let ulea_hi = mk_inst("ULEA", "ULEA.HI", PipeClass::Udp, vec![udef]);
        assert_eq!(db120.query_hardware_law_raw_guard(&ulea, &udef, &iadd3_u, &uuse, None), Some(HwLawAnswer::Measured(6)));
        assert_eq!(db120.query_hardware_law_raw_guard(&ulea_hi, &udef, &iadd3_u, &uuse, None), Some(HwLawAnswer::RaiseOnly(6)));
        let dsetp = mk_inst("DSETP", "DSETP.LT.AND", PipeClass::Fp64, vec![mk_pred_def()]);
        let sel = mk_inst("SEL", "SEL", PipeClass::Alu, vec![mk_pred_use(false)]);
        let dsetp_rule = match db120.query_raw(&dsetp, &mk_pred_def(), &sel, &mk_pred_use(false), true, TimingMode::Conservative) {
            FloorQuery::Floor(a) => a.rule_id,
            _ => None,
        };
        assert_ne!(dsetp_rule, Some("law.predicate.data"));
    }

    #[test]
    fn issue_6071_item17_uniform_far_route_and_umov_sm103a() {
        use crate::law::HwLawAnswer;
        let udef = Access { cell: CellId::UReg(0), ..mk_reg_def() };
        let uuse = Access { cell: CellId::UReg(0), ..mk_reg_use() };

        // sm_120a UFFMA -> MUFU.EX2 / DMUL = Measured(8) & lowers 9 -> 8; LDSM / ULEA = RaiseOnly(8).
        let mut db120 = load_real_timing(Arch::Sm120a, false);
        let mut bm = crate::bundle::MinedBundle::default();
        bm.arch = "sm_120a".into();
        bm.full_raw.insert("UFFMA|UR|MUFU.EX2".into(), 9);
        bm.full_raw.insert("UFFMA|UR|LDSM".into(), 9);
        bm.full_raw.insert("ULEA|UR|MUFU.EX2".into(), 9);
        bm.full_raw_sampled = Some(["UFFMA|UR|MUFU.EX2".into(), "UFFMA|UR|LDSM".into(), "ULEA|UR|MUFU.EX2".into()].into_iter().collect());
        bm.strict_raw_sampled = Some(AHashSet::new());
        db120.bundle = Some(bm);

        let uffma = mk_inst("UFFMA", "UFFMA", PipeClass::Udp, vec![udef]);
        let ulea = mk_inst("ULEA", "ULEA", PipeClass::Udp, vec![udef]);
        let mufu = mk_inst("MUFU", "MUFU.EX2", PipeClass::Xu, vec![uuse]);
        let dmul = mk_inst("DMUL", "DMUL", PipeClass::Fp64, vec![uuse]);
        let ldsm = mk_inst("LDSM", "LDSM", PipeClass::Lsu, vec![uuse]);
        assert_eq!(db120.query_hardware_law_raw_guard(&uffma, &udef, &mufu, &uuse, None), Some(HwLawAnswer::Measured(8)));
        assert_eq!(db120.query_hardware_law_raw_guard(&uffma, &udef, &dmul, &uuse, None), Some(HwLawAnswer::Measured(8)));
        assert_eq!(db120.query_hardware_law_raw_guard(&uffma, &udef, &ldsm, &uuse, None), Some(HwLawAnswer::RaiseOnly(8)));
        assert_eq!(db120.query_hardware_law_raw_guard(&ulea, &udef, &mufu, &uuse, None), Some(HwLawAnswer::RaiseOnly(8)));
        assert_eq!(db120.query_raw(&uffma, &udef, &mufu, &uuse, true, TimingMode::Hardware).cycles(), Some(8));
        assert_eq!(db120.query_raw(&uffma, &udef, &ldsm, &uuse, true, TimingMode::Hardware).cycles(), Some(9));
        assert_eq!(db120.query_raw(&ulea, &udef, &mufu, &uuse, true, TimingMode::Hardware).cycles(), Some(9));

        // sm_100a UIADD3 -> STG = Measured(8) while UIMAD.WIDE.U32 -> STG = RaiseOnly(8).
        let db100 = load_real_timing(Arch::Sm100a, false);
        let uiadd3 = mk_inst("UIADD3", "UIADD3", PipeClass::Udp, vec![udef]);
        let uimad_w = mk_inst("UIMAD", "UIMAD.WIDE.U32", PipeClass::Udp, vec![udef]);
        let stg = mk_inst("STG", "STG", PipeClass::Lsu, vec![uuse]);
        assert_eq!(db100.query_hardware_law_raw_guard(&uiadd3, &udef, &stg, &uuse, None), Some(HwLawAnswer::Measured(8)));
        assert_eq!(db100.query_hardware_law_raw_guard(&uimad_w, &udef, &stg, &uuse, None), Some(HwLawAnswer::RaiseOnly(8)));

        // sm_103a UMOV -> LDSM and UMOV -> STG = RaiseOnly(5) (never Measured).
        let db103 = load_real_timing(Arch::Sm103a, false);
        let umov = mk_inst("UMOV", "UMOV", PipeClass::Udp, vec![udef]);
        assert_eq!(db103.query_hardware_law_raw_guard(&umov, &udef, &ldsm, &uuse, None), Some(HwLawAnswer::RaiseOnly(5)));
        assert_eq!(db103.query_hardware_law_raw_guard(&umov, &udef, &stg, &uuse, None), Some(HwLawAnswer::RaiseOnly(5)));
    }

    #[test]
    fn a_ur_result_with_its_own_fixed_override_never_takes_the_uniform_class_values() {
        // sm_120a law.json fixed_overrides VOTEU {dest UR, lat 1, latx 1, latf unknown}: as resolve._ready_fixed
        // reads it, the UR result reaches a uniform reader in 1 and a vector reader in 1, and a far reader (FLO on
        // XU) has no law answer, because nothing measured stands in. The uniform class values (4 into uniform,
        // 8 into far) were measured on other producers and once made NVIDIA's own VOTEU.ANY -> FLO.U32 spacing of
        // 2 read as a hazard.
        let db = load_real_timing(Arch::Sm120a, false);
        let udef = Access { cell: CellId::UReg(0), ..mk_reg_def() };
        let uuse = Access { cell: CellId::UReg(0), ..mk_reg_use() };
        let voteu = mk_inst("VOTEU", "VOTEU.ANY", PipeClass::Udp, vec![udef]);
        let uflo = mk_inst("UFLO", "UFLO.U32", PipeClass::Udp, vec![uuse]);
        let upopc = mk_inst("UPOPC", "UPOPC", PipeClass::Udp, vec![uuse]);
        let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![uuse]);
        let flo = mk_inst("FLO", "FLO.U32", PipeClass::Xu, vec![uuse]);
        // The answers stay unmeasured, so they never lower a floor: the entry is restricted to a UR destination, and
        // `has_fixed_override` asks with none, as it does for R2UR and UMOV.
        let law = |cons: &TypedInst| db.query_hardware_law_detail(&voteu, &udef, cons, &uuse, None, false);
        assert_eq!(law(&uflo), Some((1, false, "pair:fixed_override")));
        assert_eq!(law(&upopc), Some((1, false, "pair:fixed_override")));
        assert_eq!(law(&iadd3), Some((1, false, "raw_cross")));
        assert_eq!(law(&flo), None);
    }

    #[test]
    fn issue_6071_item6c_tryalloc_landing_reads_contract_wrappers() {
        let db120 = load_real_timing(Arch::Sm120a, false);
        let omma = mk_inst(
            "OMMA",
            "OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X",
            PipeClass::Tensor,
            vec![],
        );
        assert_eq!(db120.query_tryalloc_landing(&omma), Some(32));
    }

    #[test]
    fn commit3_area3_timing_fixes() {
        use crate::law::HwLawAnswer;

        // Item 12: apply_base_bound_tier provenance tie (cap 20 tying base mined 20 + figure 20).
        {
            let mut db = TimingDb::from_values(Arch::Sm120a, &json!({}), &json!({})).unwrap();
            let base = MinedBundle {
                arch: "sm_120a".into(),
                strict_raw: [("FFMA|R|FADD".into(), 20)].into_iter().collect(),
                ..Default::default()
            };
            let mut top = MinedBundle {
                arch: "sm_120a".into(),
                base: Some(Box::new(base)),
                ..Default::default()
            };
            top.cap_raw.insert("FFMA|R".into(), 20);
            top.figures_raw.insert("FFMA|R|FADD".into(), 20);
            db.bundle = Some(top);
            let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def()]);
            let fadd = mk_inst("FADD", "FADD", PipeClass::Fma, vec![mk_reg_use()]);
            let ans = db.query_raw(&ffma, &mk_reg_def(), &fadd, &mk_reg_use(), true, TimingMode::NvidiaMimicry);
            assert!(
                matches!(ans, FloorQuery::Floor(a) if a.cycles == 20 && a.provenance == FloorProvenance::MinedContract),
                "expected 20 MinedContract, got {ans:?}"
            );
        }

        // Class-B: barrier-free Scoreboard DSETP -> 14 in Exact;
        // unbundled sm_103a LOP3.LUT -> @P0 LDG in Exact/Ultraslow -> 13; Class-B -> Class-B -> class_b_bound.
        {
            let db_clean = TimingDb::from_values(Arch::Sm100a, &json!({}), &json!({})).unwrap();
            let mut dsetp_sb = mk_inst("DSETP", "DSETP.LT.AND", PipeClass::Fp64, vec![mk_pred_def()]);
            dsetp_sb.latency_class = LatencyClass::Scoreboard;
            dsetp_sb.ctrl = CtrlWord { write_bar: 7, ..CtrlWord::empty() };
            let bra = mk_inst("BRA", "BRA", PipeClass::Cbu, vec![mk_pred_use(true)]);
            let vote = mk_inst("VOTE", "VOTE.ALL", PipeClass::Alu, vec![mk_pred_use(false)]);
            let sel = mk_inst("SEL", "SEL", PipeClass::Alu, vec![mk_pred_use(false)]);
            assert_eq!(
                db_clean.query_raw(&dsetp_sb, &mk_pred_def(), &bra, &mk_pred_use(true), true, TimingMode::Exact).cycles(),
                Some(14)
            );
            assert_eq!(
                db_clean.query_raw(&dsetp_sb, &mk_pred_def(), &vote, &mk_pred_use(false), true, TimingMode::Exact).cycles(),
                Some(14)
            );
            let mut dsetp_bar = dsetp_sb.clone();
            dsetp_bar.ctrl = CtrlWord { write_bar: 0, ..CtrlWord::empty() };
            assert_eq!(
                db_clean.query_raw(&dsetp_bar, &mk_pred_def(), &bra, &mk_pred_use(true), true, TimingMode::Exact).cycles(),
                None
            );
            assert_eq!(
                db_clean.query_raw(&dsetp_sb, &mk_pred_def(), &sel, &mk_pred_use(false), true, TimingMode::Exact).cycles(),
                None
            );

            let sr103 = json!({"branch_guard_war": {"sm_103a": {"guard_law": {
                "guard": 13, "producers": ["LOP3"], "pairs": {"LOP3.LUT|LDG.E.EF.128": 408}
            }}}});
            let db103 = TimingDb::from_values(Arch::Sm103a, &json!({}), &sr103).unwrap();
            let lop3 = mk_inst("LOP3", "LOP3.LUT", PipeClass::Alu, vec![mk_pred_def()]);
            let ldg = mk_inst("LDG", "LDG.E.EF.128", PipeClass::Lsu, vec![mk_pred_use(true)]);
            assert_eq!(
                db103.query_raw(&lop3, &mk_pred_def(), &ldg, &mk_pred_use(true), true, TimingMode::Exact).cycles(),
                Some(13)
            );
            assert_eq!(
                db103.query_raw_with_opts(
                    &lop3,
                    &mk_pred_def(),
                    &ldg,
                    &mk_pred_use(true),
                    true,
                    TimingQueryOpts {
                        ultraslow: true,
                        ..TimingQueryOpts::from_mode(TimingMode::Conservative)
                    },
                ).cycles(),
                Some(13)
            );

            // Class-B -> Class-B must return class_b_bound (5), both in law.forward_domain and law.inferred_domain_raise.
            let law_cb_bare = json!({"archs": {"sm_100a": {
                "domains": {"fma": ["FFMA"], "class_b": ["FSETP", "DADD"]},
                "forward": {"same": 4, "cross": 5, "class_b_bound": 5, "_prov": {"status": "CONFIRMED"}},
                "pipe_map": {"rules": [
                    {"forms": ["FSETP", "DADD"], "units": ["fma"], "status": "CONFIRMED"},
                    {"forms": ["FFMA"], "units": ["fma"], "status": "CONFIRMED"}
                ]}
            }}});
            let law_cb_inf = json!({"archs": {"sm_100a": {
                "domains": {"fma": ["FFMA"], "class_b": ["FSETP", "DADD"]},
                "forward": {"same": 4, "cross": 5, "class_b_bound": 5, "_prov": {"status": "inferred"}},
                "pipe_map": {"rules": [
                    {"forms": ["FSETP", "DADD"], "units": ["fma"], "status": "inferred"},
                    {"forms": ["FFMA"], "units": ["fma"], "status": "inferred"}
                ]}
            }}});
            let sr_cb = json!({"raw_floors": {"sm_100a": {"DADD|FSETP": {"cycles": 2}}}});
            let db_cb = TimingDb::from_values(Arch::Sm100a, &law_cb_inf, &sr_cb).unwrap();
            let dadd = mk_inst("DADD", "DADD", PipeClass::Fp64, vec![mk_reg_def()]);
            let fsetp = mk_inst("FSETP", "FSETP", PipeClass::Fma, vec![mk_reg_use()]);
            let db_cb_bare = TimingDb::from_values(Arch::Sm100a, &law_cb_bare, &json!({})).unwrap();
            assert_eq!(
                db_cb_bare.query_raw(&dadd, &mk_reg_def(), &fsetp, &mk_reg_use(), true, TimingMode::Conservative).cycles(),
                Some(5),
                "law.forward_domain Class-B -> Class-B must return class_b_bound=5"
            );
            assert_eq!(
                db_cb.query_raw(&dadd, &mk_reg_def(), &fsetp, &mk_reg_use(), true, TimingMode::NvidiaMimicry).cycles(),
                Some(5),
                "law.inferred_domain_raise Class-B -> Class-B must raise 2 -> class_b_bound=5"
            );
        }

        // by_consumer beats exempt/exempt_pipes + DEPBAR.* clamp clears exempt/exempt_pipes.
        {
            let sr_if = json!({
                "pipes": {"sm_120a": {"IADD3": "pipe_alu", "LOP3": "pipe_alu", "LDS": "pipe_lsu", "STG": "pipe_lsu"}},
                "issue_floors": {"sm_120a": {
                    "DEPBAR.LE": {"default": 0, "floors": {"NOP": 6}},
                    "DEPBAR.LT": {"default": 0, "floors": {"LDS": 2}, "exempt": ["LDS"], "exempt_pipes": ["pipe_lsu"]},
                    "BAR": {"default": 0, "floors": {"IADD3": 2}, "exempt_pipes": ["pipe_alu"]}
                }}
            });
            let db_if = TimingDb::from_values(Arch::Sm120a, &json!({}), &sr_if).unwrap();
            let dep_le = mk_inst("DEPBAR", "DEPBAR.LE", PipeClass::Cbu, vec![]);
            let dep_lt = mk_inst("DEPBAR", "DEPBAR.LT", PipeClass::Cbu, vec![]);
            let bar = mk_inst("BAR", "BAR", PipeClass::Cbu, vec![]);
            let nop = mk_inst("NOP", "NOP", PipeClass::Cbu, vec![]);
            let lds = mk_inst("LDS", "LDS", PipeClass::Lsu, vec![]);
            let stg = mk_inst("STG", "STG", PipeClass::Lsu, vec![]);
            let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![]);
            let lop3 = mk_inst("LOP3", "LOP3", PipeClass::Alu, vec![]);
            assert_eq!(db_if.query_issue_floor(&dep_le, &nop, false), Some((6, 6)));
            assert_eq!(db_if.query_issue_floor(&dep_le, &lds, false), Some((4, 6)));
            assert_eq!(db_if.query_issue_floor(&dep_lt, &lds, false), Some((4, 4)));
            assert_eq!(db_if.query_issue_floor(&dep_lt, &stg, false), Some((4, 4)));
            assert_eq!(db_if.query_issue_floor(&dep_lt, &nop, false), None);
            assert_eq!(db_if.query_issue_floor(&bar, &iadd3, false), Some((2, 2)));
            assert_eq!(db_if.query_issue_floor(&bar, &lop3, false), None);
        }

        // Item 15: sm_90a HFMA2 -> FFMA with raw_floors=2 raises to 5 (not 4), while FFMA -> FFMA stays 4.
        {
            let law_p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../timing/law.json");
            let law_val: Value = serde_json::from_str(&std::fs::read_to_string(law_p).unwrap()).unwrap();
            let sr_val = json!({"raw_floors": {"sm_90a": {"HFMA2|FFMA": {"cycles": 2}, "FFMA|FFMA": {"cycles": 2}}}});
            let db90 = TimingDb::from_values(Arch::Sm90a, &law_val, &sr_val).unwrap();
            let hfma2 = mk_inst("HFMA2", "HFMA2", PipeClass::Fma, vec![mk_reg_def()]);
            let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def(), mk_reg_use()]);
            assert_eq!(db90.query_raw(&hfma2, &mk_reg_def(), &ffma, &mk_reg_use(), true, TimingMode::NvidiaMimicry).cycles(), Some(5));
            assert_eq!(db90.query_raw(&ffma, &mk_reg_def(), &ffma, &mk_reg_use(), true, TimingMode::NvidiaMimicry).cycles(), Some(4));
        }

        // UMOV.64 / R2UR.64 never inherit bare UMOV/R2UR fields.
        {
            let law_16 = json!({"archs": {"sm_100a": {
                "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {
                    "UMOV": {"lat": 1, "latx": 1, "latf": 2},
                    "UMOV.64": {"lat": 2},
                    "R2UR": {"lat": 8, "latx": 9},
                    "R2UR.64": {"latx": 9}
                }},
                "domains": {"alu": ["IADD3"], "uniform": ["UIADD3"]}
            }}});
            let mut db16 = TimingDb::from_values(Arch::Sm100a, &law_16, &json!({})).unwrap();
            let mut bm16 = MinedBundle { arch: "sm_100a".into(), ..Default::default() };
            bm16.strict_raw.insert("UMOV.64|UR|IADD3".into(), 12);
            bm16.strict_raw_sampled = Some(["UMOV.64|UR|IADD3".into()].into_iter().collect());
            db16.bundle = Some(bm16);
            let udef = Access { cell: CellId::UReg(0), ..mk_reg_def() };
            let uuse = Access { cell: CellId::UReg(0), ..mk_reg_use() };
            let umov64 = mk_inst("UMOV", "UMOV.64", PipeClass::Udp, vec![udef]);
            let r2ur64 = mk_inst("R2UR", "R2UR.64", PipeClass::Udp, vec![udef]);
            let uiadd3 = mk_inst("UIADD3", "UIADD3", PipeClass::Udp, vec![uuse]);
            let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![uuse]);
            let stg = mk_inst("STG", "STG", PipeClass::Lsu, vec![uuse]);
            assert_eq!(db16.query_hardware_law_raw_guard(&umov64, &udef, &uiadd3, &uuse, None), Some(HwLawAnswer::Measured(2)));
            assert_eq!(db16.query_hardware_law_raw_guard(&umov64, &udef, &iadd3, &uuse, None), None);
            assert_eq!(db16.query_hardware_law_raw_guard(&umov64, &udef, &stg, &uuse, None), None);
            assert_eq!(db16.query_raw(&umov64, &udef, &iadd3, &uuse, true, TimingMode::Hardware).cycles(), Some(12));
            assert_eq!(db16.query_hardware_law_raw_guard(&r2ur64, &udef, &uiadd3, &uuse, None), None);
        }

        // far_producers: ["U*"] does not match UIADD3 (RaiseOnly(8)), literal "UIADD3" -> Measured(8).
        {
            let law_fn = |fp: &str| json!({"archs": {"sm_120a": {
                "domains": {"uniform": ["UIADD3"], "xu": ["MUFU"]},
                "units": {"uniform": {
                    "_prov": {"status": "CONFIRMED"},
                    "far_producers": [fp],
                    "far_consumers": ["MUFU"],
                    "to_far": {"value": 8, "status": "CONFIRMED"}
                }}
            }}});
            let udef = Access { cell: CellId::UReg(0), ..mk_reg_def() };
            let uuse = Access { cell: CellId::UReg(0), ..mk_reg_use() };
            let uiadd3 = mk_inst("UIADD3", "UIADD3", PipeClass::Udp, vec![udef]);
            let mufu = mk_inst("MUFU", "MUFU", PipeClass::Xu, vec![uuse]);
            let mut bm = MinedBundle { arch: "sm_120a".into(), ..Default::default() };
            bm.full_raw.insert("UIADD3|UR|MUFU".into(), 9);
            bm.full_raw_sampled = Some(["UIADD3|UR|MUFU".into()].into_iter().collect());

            let mut db_star = TimingDb::from_values(Arch::Sm120a, &law_fn("U*"), &json!({})).unwrap();
            db_star.bundle = Some(bm.clone());
            assert_eq!(db_star.query_hardware_law_raw_guard(&uiadd3, &udef, &mufu, &uuse, None), Some(HwLawAnswer::RaiseOnly(8)));
            assert_eq!(db_star.query_raw(&uiadd3, &udef, &mufu, &uuse, true, TimingMode::Hardware).cycles(), Some(9));

            let mut db_lit = TimingDb::from_values(Arch::Sm120a, &law_fn("UIADD3"), &json!({})).unwrap();
            db_lit.bundle = Some(bm);
            assert_eq!(db_lit.query_hardware_law_raw_guard(&uiadd3, &udef, &mufu, &uuse, None), Some(HwLawAnswer::Measured(8)));
            assert_eq!(db_lit.query_raw(&uiadd3, &udef, &mufu, &uuse, true, TimingMode::Hardware).cycles(), Some(8));
        }

        // Orphan _contract forms / empty status / missing d_lo / first dtype in is_f16_d.
        {
            for forms_val in [
                json!({}),
                json!({"IMMA.16832.S8.S8": {"status": "CONFIRMED"}}),
                json!({"IMMA.16832.S8.S8": {"status": "", "d_lo": 5, "d_hi": 5}}),
            ] {
                let law_f3 = json!({"archs": {"sm_120a": {"units": {"tensor": {
                    "imma_lo": 24, "imma_hi": 28, "f16_d": 18,
                    "forms": {"value": forms_val},
                    "_contract": {
                        "forms.value.IMMA.16832.S8.S8.d_lo": {"value": 5},
                        "forms.value.IMMA.16832.S8.S8.d_hi": {"value": 5}
                    }
                }}}}});
                let db_f3 = TimingDb::from_values(Arch::Sm120a, &law_f3, &json!({})).unwrap();
                let imma = mk_inst("IMMA", "IMMA.16832.S8.S8", PipeClass::Tensor, vec![]);
                assert_eq!(db_f3.query_tryalloc_landing(&imma), Some(28));
            }
            let law_f3b = json!({"archs": {"sm_120a": {"units": {"tensor": {
                "d_lo": 24, "d_hi": 28, "f16_d": 18
            }}}}});
            let db_f3b = TimingDb::from_values(Arch::Sm120a, &law_f3b, &json!({})).unwrap();
            let hmma_f32_f16 = mk_inst("HMMA", "HMMA.16816.F32.F16", PipeClass::Tensor, vec![]);
            assert_eq!(db_f3b.query_tryalloc_landing(&hmma_f32_f16), Some(28), "first dtype F32 must not select f16_d=18");
        }
    }

    #[test]
    fn issue_6095_fixed_override_raw_route_and_standalone_raw_bound_domain() {
        // 1. sm_120a law-only (no silicon_rules): fixed_overrides route + per-port pair priority.
        let db120 = load_real_timing(Arch::Sm120a, false);
        let rdef0 = Access {
            port: sass_ir::PortId::Dst { op: 0, word: 0 },
            ..mk_reg_def()
        };
        let rdef1 = Access {
            cell: CellId::Reg(1),
            port: sass_ir::PortId::Dst { op: 0, word: 1 },
            ..mk_reg_def()
        };
        let ruse0 = Access {
            port: sass_ir::PortId::Src { op: 0, word: 0 },
            ..mk_reg_use()
        };
        let ruse1 = Access {
            cell: CellId::Reg(1),
            port: sass_ir::PortId::Src { op: 0, word: 1 },
            ..mk_reg_use()
        };

        let cs2r32 = mk_inst("CS2R", "CS2R.32", PipeClass::Alu, vec![rdef0]);
        let mov64iur = mk_inst("MOV64IUR", "MOV64IUR", PipeClass::Alu, vec![rdef0, rdef1]);
        let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![ruse0]);
        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![ruse0]);
        let iadd64 = mk_inst("IADD", "IADD.64", PipeClass::Alu, vec![ruse0, ruse1]);
        let stg_addr = Access {
            flags: sass_ir::AccessFlags::ADDRESS,
            ..mk_reg_use()
        };
        let stg = mk_inst("STG", "STG", PipeClass::Lsu, vec![stg_addr]);

        assert_eq!(
            db120.query_raw(&cs2r32, &rdef0, &iadd3, &ruse0, true, TimingMode::Exact).cycles(),
            Some(5)
        );
        assert_eq!(
            db120
                .query_raw(&cs2r32, &rdef0, &iadd3, &ruse0, true, TimingMode::Conservative)
                .cycles(),
            Some(5)
        );
        assert_eq!(
            db120.query_raw(&cs2r32, &rdef0, &ffma, &ruse0, true, TimingMode::Exact).cycles(),
            Some(5)
        );
        assert_eq!(
            db120.query_raw(&cs2r32, &rdef0, &stg, &stg_addr, true, TimingMode::Exact).cycles(),
            Some(5)
        );
        // Conservative: the unmeasured route into a reader off the fixed units only raises the estimate tier's 8,
        // as an earlier version did.
        assert_eq!(
            db120
                .query_raw(&cs2r32, &rdef0, &stg, &stg_addr, true, TimingMode::Conservative)
                .cycles(),
            Some(8)
        );
        let ldg64 = mk_inst("LDG", "LDG.E.64", PipeClass::Lsu, vec![stg_addr]);
        assert_eq!(
            db120.query_raw(&cs2r32, &rdef0, &ldg64, &stg_addr, true, TimingMode::Exact).cycles(),
            Some(6)
        );
        assert_eq!(
            db120
                .query_raw(&cs2r32, &rdef0, &ldg64, &stg_addr, true, TimingMode::Conservative)
                .cycles(),
            Some(8)
        );

        // MOV64IUR -> IADD.64 D0h1 has per-port half_pairs 5, while D0h0 and -> IADD3 get 6.
        assert_eq!(
            db120.query_raw(&mov64iur, &rdef1, &iadd64, &ruse1, true, TimingMode::Exact).cycles(),
            Some(5)
        );
        assert_eq!(
            db120
                .query_raw(&mov64iur, &rdef1, &iadd64, &ruse1, true, TimingMode::Conservative)
                .cycles(),
            Some(5)
        );
        assert_eq!(
            db120.query_raw(&mov64iur, &rdef0, &iadd64, &ruse0, true, TimingMode::Exact).cycles(),
            Some(6)
        );
        assert_eq!(
            db120.query_raw(&mov64iur, &rdef0, &iadd3, &ruse0, true, TimingMode::Exact).cycles(),
            Some(6)
        );

        // 2. sm_100a law-only: CS2R has lat=6, no latx -> IADD3 gets 6, FFMA gets None/8 (never 6).
        let db100 = load_real_timing(Arch::Sm100a, false);
        let cs2r = mk_inst("CS2R", "CS2R", PipeClass::Alu, vec![rdef0]);
        assert_eq!(
            db100.query_raw(&cs2r, &rdef0, &iadd3, &ruse0, true, TimingMode::Exact).cycles(),
            Some(6)
        );
        assert_eq!(
            db100.query_raw(&cs2r, &rdef0, &ffma, &ruse0, true, TimingMode::Exact).cycles(),
            None
        );
        assert_eq!(
            db100
                .query_raw(&cs2r, &rdef0, &ffma, &ruse0, true, TimingMode::Conservative)
                .cycles(),
            Some(8)
        );
        assert_eq!(
            db100.query_raw(&cs2r32, &rdef0, &iadd3, &ruse0, true, TimingMode::Exact).cycles(),
            None
        );
        assert_eq!(
            db100
                .query_raw(&cs2r32, &rdef0, &iadd3, &ruse0, true, TimingMode::Conservative)
                .cycles(),
            Some(8)
        );

        // 3. Specificity before destination filtering: FOO.BAR (dest=UR) must not fall back to FOO for dest=R.
        let law_dest = json!({"archs": {"sm_120a": {"fixed_overrides": {"values": {
            "FOO": {"lat": 4, "latx": 4},
            "FOO.BAR": {"dest": "UR", "lat": 2, "latx": 2}
        }}}}});
        let db_dest = TimingDb::from_values(Arch::Sm120a, &law_dest, &json!({})).unwrap();
        assert!(db_dest.law.lookup_fixed_override("FOO.BAR", Some(sass_ir::RegKind::R)).is_none());
        let ur_fo = db_dest.law.lookup_fixed_override("FOO.BAR", Some(sass_ir::RegKind::UR)).unwrap();
        assert_eq!(ur_fo.lat.map(|(v, _)| v), Some(2));
        assert_eq!(
            db_dest.law.lookup_fixed_override("FOO.BAZ", Some(sass_ir::RegKind::R)).and_then(|f| f.lat).map(|(v, _)| v),
            Some(4)
        );

        // 4. sm_90a standalone raw-bound spellings keep root forwarding domain without relaxing domain_measured_of.
        let db90 = load_real_timing(Arch::Sm90a, false);
        assert_eq!(db90.domain_measured_of("HFMA2"), 0);
        assert_eq!(db90.domain_measured_of("IMAD.WIDE"), 0);
        assert_eq!(db90.standalone_raw_domain_of("IMAD.WIDE"), 2);
        let imad_wide = mk_inst("IMAD", "IMAD.WIDE", PipeClass::Fma, vec![rdef0, rdef1]);
        let imad_hi = mk_inst("IMAD", "IMAD.HI", PipeClass::Fma, vec![rdef0]);
        assert_eq!(
            db90.query_raw(&imad_wide, &rdef0, &iadd3, &ruse0, true, TimingMode::Exact).cycles(),
            Some(5)
        );
        assert_eq!(
            db90.query_raw(&imad_wide, &rdef0, &iadd3, &ruse0, false, TimingMode::Conservative).cycles(),
            Some(5)
        );
        // a wide or high-half producer takes the larger spacing even within one domain (`resolve.py::_ready_fixed`)
        assert_eq!(
            db90.query_raw(&imad_wide, &rdef0, &ffma, &ruse0, true, TimingMode::Exact).cycles(),
            Some(5)
        );
        assert_eq!(
            db90.query_raw(&imad_wide, &rdef0, &ffma, &ruse0, true, TimingMode::Conservative).cycles(),
            Some(5)
        );
        assert_eq!(
            db90.query_raw(&imad_hi, &rdef0, &ffma, &ruse0, true, TimingMode::Exact).cycles(),
            Some(5)
        );
        assert_eq!(
            db90.query_raw(&imad_hi, &rdef0, &ffma, &ruse0, true, TimingMode::Conservative).cycles(),
            Some(5)
        );
    }

    #[test]
    fn issue_6095_commit2_timing_db_fixes() {
        use crate::law::HwLawAnswer;
        use crate::FloorProvenance;
        use sass_policy::TimingMode;

        // Wait — check real-schema helper paths & builders already in this test module:
        let rdef0 = Access {
            port: sass_ir::PortId::Dst { op: 0, word: 0 },
            ..mk_reg_def()
        };
        let pdef0 = Access {
            port: sass_ir::PortId::Dst { op: 0, word: 0 },
            ..mk_pred_def()
        };
        let pdef1 = Access {
            port: sass_ir::PortId::Dst { op: 1, word: 0 },
            ..mk_pred_def()
        };
        let rdef1_after_p = Access {
            cell: CellId::Reg(1),
            port: sass_ir::PortId::Dst { op: 1, word: 0 },
            ..mk_reg_def()
        };
        let ruse0 = Access {
            port: sass_ir::PortId::Src { op: 0, word: 0 },
            ..mk_reg_use()
        };
        let raddr0 = Access {
            port: sass_ir::PortId::Addr { op: 0, word: 0 },
            flags: sass_ir::AccessFlags::ADDRESS,
            ..mk_reg_use()
        };

        // 1. Census / 17b: 0-count exact_pos without sampled_keys must not mark pair_is_nvidia_sampled true.
        let mut db103 = load_real_timing(Arch::Sm103a, true);
        let ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![rdef0]);
        let fadd = mk_inst("FADD", "FADD", PipeClass::Fma, vec![ruse0]);
        let mut cp0 = ContractPositions::default();
        cp0.exact_pos.insert("FFMA|R|FADD|d0h0|D0h0".into(), 12);
        db103.contract_positions = Some(cp0);
        assert!(!db103.pair_is_nvidia_sampled(&ffma, &fadd, "R", "R"));
        db103.contract_positions.as_mut().unwrap().sampled_keys.insert("FFMA|R|FADD|d0h0|D0h0".into());
        assert!(db103.pair_is_nvidia_sampled(&ffma, &fadd, "R", "R"));

        // 2. Item 18: DEPBAR default=2 preserves NOP:2 and consumer lookup uses mnemonic root.
        let sr_if = json!({
            "pipe_class_floors": {"sm_120a": {"pipe_of": {"LDS": "pipe_lsu", "NOP": "pipe_alu"}}},
            "issue_floors": {"sm_120a": {
                "DEPBAR": {"default": 2, "floors": {}, "exempt": []},
                "FOO": {"default": 1, "floors": {"LDS": 7}}
            }}
        });
        let db_if = TimingDb::from_values(Arch::Sm120a, &Value::Null, &sr_if).unwrap();
        let dep = mk_inst("DEPBAR", "DEPBAR.LE", PipeClass::Cbu, vec![]);
        let foo = mk_inst("FOO", "FOO.X", PipeClass::Alu, vec![]);
        let nop = mk_inst("NOP", "NOP", PipeClass::Unknown, vec![]);
        let lds128 = mk_inst("LDS", "LDS.128", PipeClass::Lsu, vec![]);
        assert_eq!(db_if.query_issue_floor(&dep, &nop, false), Some((2, 4)));
        assert_eq!(db_if.query_issue_floor(&dep, &lds128, false), Some((4, 4)));
        assert_eq!(db_if.query_issue_floor(&foo, &lds128, false), Some((7, 7)));

        // 3. Item 19: sm_89 fixed LOP3.LUT with write_bar=0 skips guard_walk (keeps 12); write_bar=7 raises to 13.
        let law_89 = json!({"archs": {"sm_89": {"predicate": {"guard": 12}}}});
        let sr_89 = json!({"branch_guard_war": {"sm_89": {"guard_law": {"guard": 12, "producers": ["LOP3"], "readers": ["BRA"]}}}});
        let db89 = TimingDb::from_values(Arch::Sm89, &law_89, &sr_89).unwrap();
        let mut lop3_wb0 = mk_inst("LOP3", "LOP3.LUT", PipeClass::Alu, vec![pdef0]);
        lop3_wb0.ctrl.write_bar = 0;
        let mut lop3_wb7 = lop3_wb0.clone();
        lop3_wb7.ctrl.write_bar = 7;
        let bra_guard = mk_inst("BRA", "BRA", PipeClass::Cbu, vec![mk_pred_use(true)]);
        assert_eq!(
            db89.guard_walk_latency(&lop3_wb0, &bra_guard, &bra_guard.accesses[0]),
            None
        );
        assert_eq!(
            db89.query_raw(&lop3_wb0, &pdef0, &bra_guard, &bra_guard.accesses[0], true, TimingMode::Conservative).cycles(),
            Some(12)
        );
        assert_eq!(
            db89.guard_walk_latency(&lop3_wb7, &bra_guard, &bra_guard.accesses[0]),
            Some(13)
        );

        // 4. Item 20: apply_base_bound_tier tie provenance obeys f <= b.cycles.
        let mv_tie = crate::query_raw::BoundFloor {
            cycles: 20,
            prov: FloorProvenance::PipeClassCeiling,
            rule: "cap",
            tier: "cap",
        };
        let b_low = crate::query_raw::BoundFloor {
            cycles: 20,
            prov: FloorProvenance::PipeClassCeiling,
            rule: "sil",
            tier: "sil",
        };
        let kept_pipe = TimingDb::apply_base_bound_tier(Some(mv_tie), Some(b_low), Some(30)).unwrap();
        assert_eq!(kept_pipe.prov, FloorProvenance::PipeClassCeiling);
        let b_hi = crate::query_raw::BoundFloor { cycles: 25, ..b_low };
        let promoted = TimingDb::apply_base_bound_tier(Some(mv_tie), Some(b_hi), Some(20)).unwrap();
        assert_eq!(promoted.prov, FloorProvenance::MinedContract);

        // 5. Item 23: lookup_fixed_override resolves equal-specificity ties before checking dest.
        let law_tie = json!({"archs": {"sm_120a": {"fixed_overrides": {"values": {
            "FOO.A": {"dest": "UR", "lat": 2, "latx": 2},
            "FOO.B": {"lat": 6, "latx": 6}
        }}}}});
        let db_tie = TimingDb::from_values(Arch::Sm120a, &law_tie, &json!({})).unwrap();
        assert!(db_tie.law.lookup_fixed_override("FOO.A.B", Some(sass_ir::RegKind::R)).is_none());
        assert_eq!(
            db_tie.law.lookup_fixed_override("FOO.A.B", Some(sass_ir::RegKind::UR)).and_then(|f| f.lat).map(|(v, _)| v),
            Some(2)
        );
        // An entry with one unknown field is not a known unknown, so it does not win the tie: FOO.A, first in file
        // order, answers its R result with 8, as `resolve._scan_kv` does.
        let law_tie_ku = json!({"archs": {"sm_120a": {"fixed_overrides": {"values": {
            "FOO.A": {"dest": "R", "lat": 8, "latx": 8},
            "FOO.B": {"dest": "UR", "lat": {"status": "unknown"}, "latx": 2}
        }}}}});
        let db_tie_ku = TimingDb::from_values(Arch::Sm120a, &law_tie_ku, &json!({})).unwrap();
        assert_eq!(
            db_tie_ku.law.lookup_fixed_override("FOO.A.B", Some(sass_ir::RegKind::R)).and_then(|f| f.lat).map(|(v, _)| v),
            Some(8)
        );
        // Two unrestricted spellings that disagree: `_scan_kv` takes the first whole, so its measured latx 8 stands,
        // not an inferred 9 merged from the second.
        let law_tie_same = json!({"archs": {"sm_120a": {"fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {
            "FOO.A": {"lat": 8, "latx": 8},
            "FOO.B": {"lat": {"status": "unknown"}, "latx": 9}
        }}}}});
        let db_tie_same = TimingDb::from_values(Arch::Sm120a, &law_tie_same, &json!({})).unwrap();
        assert_eq!(
            db_tie_same.law.lookup_fixed_override("FOO.A.B", Some(sass_ir::RegKind::R)).and_then(|f| f.latx),
            Some((8, true))
        );

        // 6. Item 24 & 25 & 26 & 27 & 28 on real sm_120a law/sr:
        let db120 = load_real_timing(Arch::Sm120a, true);
        let cs2r32 = mk_inst("CS2R", "CS2R.32", PipeClass::Alu, vec![rdef0]);
        let sel = mk_inst("SEL", "SEL", PipeClass::Alu, vec![ruse0]);
        let mufu = mk_inst("MUFU", "MUFU.RCP", PipeClass::Xu, vec![ruse0]);
        assert_eq!(db120.query_raw(&cs2r32, &rdef0, &sel, &ruse0, true, TimingMode::Exact).cycles(), Some(5));
        // Exact keeps the route's inferred 5 with pipe extrapolation off, as Python's exact Scheduler raises its
        // prediction to every law answer (LAW_BASE), which no pipe-extrapolation setting turns off.
        let mut exact_no_pipe = TimingQueryOpts::from_mode(TimingMode::Exact);
        exact_no_pipe.pipe_extrapolation = false;
        assert_eq!(db120.query_raw_with_opts(&cs2r32, &rdef0, &mufu, &ruse0, true, exact_no_pipe).cycles(), Some(5));
        // Conservative runs the estimate tier for the unknown pair, and the route's 5 only raises its 8.
        assert_eq!(db120.query_raw(&cs2r32, &rdef0, &mufu, &ruse0, true, TimingMode::Conservative).cycles(), Some(8));

        let db100 = load_real_timing(Arch::Sm100a, true);
        let dadd = mk_inst("DADD", "DADD", PipeClass::Fp64, vec![rdef0]);
        let sts128 = mk_inst("STS", "STS.128", PipeClass::Lsu, vec![raddr0]);
        assert_eq!(db100.query_raw(&dadd, &rdef0, &sts128, &raddr0, true, TimingMode::Exact).cycles(), Some(8));
        assert_eq!(db100.query_raw(&dadd, &rdef0, &sts128, &raddr0, true, TimingMode::Conservative).cycles(), Some(8));
        let shfl = mk_inst("SHFL", "SHFL.BFLY", PipeClass::Cbu, vec![ruse0]);
        assert_eq!(db120.query_raw(&cs2r32, &rdef0, &shfl, &ruse0, true, TimingMode::Exact).cycles(), Some(5));
        assert_eq!(db120.query_hardware_law_raw_guard(&cs2r32, &rdef0, &shfl, &ruse0, None), None);

        // P-first, R-second producer uses first dest kind (P), matching resolve._dest_kind.
        let p_first_r_second = mk_inst("FOO", "FOO", PipeClass::Alu, vec![pdef0, rdef1_after_p]);
        let law_pfirst = json!({"archs": {"sm_120a": {"fixed_overrides": {"values": {
            "FOO": {"dest": "R", "lat": 2, "latx": 2}
        }}}}});
        let db_pfirst = TimingDb::from_values(Arch::Sm120a, &law_pfirst, &json!({})).unwrap();
        assert!(db_pfirst.fixed_override_raw_route(&p_first_r_second, &rdef1_after_p, &sel, &ruse0).is_none());

        // Item 27: MOV64IUR -> SHF.R.U32 (d0h0->D0h0) hits half_pairs RaiseOnly(6), CS2R.32 -> IMAD lowers 9->5.
        let rdef1 = Access { cell: CellId::Reg(1), port: sass_ir::PortId::Dst { op: 0, word: 1 }, ..mk_reg_def() };
        let mov64iur = mk_inst("MOV64IUR", "MOV64IUR", PipeClass::Alu, vec![rdef0, rdef1]);
        let shf = mk_inst("SHF", "SHF.R.U32.HI", PipeClass::Alu, vec![ruse0]);
        assert_eq!(
            db120.query_hardware_law_raw_guard(&mov64iur, &rdef0, &shf, &ruse0, None),
            Some(HwLawAnswer::RaiseOnly(6))
        );
        let imad = mk_inst("IMAD", "IMAD", PipeClass::Fma, vec![ruse0]);
        let mut db120_hw = db120.clone();
        db120_hw.bundle = Some(MinedBundle {
            arch: "sm_120a".into(),
            strict_raw: [("CS2R.32|R|IMAD".into(), 9)].into_iter().collect(),
            strict_raw_sampled: Some(["CS2R.32|R|IMAD".into()].into_iter().collect()),
            ..Default::default()
        });
        assert_eq!(
            db120_hw.query_raw(&cs2r32, &rdef0, &imad, &ruse0, true, TimingMode::Hardware).cycles(),
            Some(5)
        );
        // A reader no pipe rule names is not on fixed units by its forwarding domain alone, since Python's on_fixed
        // reads the consumer's resolved units only: the override's route into it is raise-only in Hardware.
        let law_no_units = json!({"schema": "sass-isa/timing_law@1", "archs": {"sm_120a": {
            "domains": {"alu": ["FOO", "BAR"]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {"FOO": {"lat": 5, "latx": 5}}}
        }}});
        let db_no_units = TimingDb::from_values(Arch::Sm120a, &law_no_units, &json!({})).unwrap();
        let foo_ovr = mk_inst("FOO", "FOO", PipeClass::Alu, vec![rdef0]);
        let bar_reader = mk_inst("BAR", "BAR", PipeClass::Alu, vec![ruse0]);
        assert_eq!(
            db_no_units.query_hardware_law_raw_guard(&foo_ovr, &rdef0, &bar_reader, &ruse0, None),
            Some(HwLawAnswer::RaiseOnly(5))
        );
        // The law clamp keeps that route whole, as an earlier version did: Python's pipe catalog may put the reader on fixed
        // units, and Python then keeps the measured 5 rather than the class floor's 3.
        let sr_clamp_dom = json!({
            "law_class_floors_meta": {"sm_120a": {"law_sha": law::timing_digest(&law_no_units).unwrap()}},
            "law_class_floors": {"sm_120a": {"raw_same|5|FOO>BAR|R|d0h0|D0h0": {"cycles": 3}}},
            "law_read_figures": {"sm_120a": {"FOO|BAR|R|d0h0|D0h0": 3}}
        });
        let db_clamp_dom = TimingDb::from_values(Arch::Sm120a, &law_no_units, &sr_clamp_dom).unwrap();
        assert_eq!(db_clamp_dom.query_law_clamp_raw(&foo_ovr, &rdef0, &bar_reader, &ruse0, false), Some(5));
        // A fixed_overrides section with no `_prov.status` is "unknown" in Python (`resolve.field`), so Hardware
        // never lowers by its route, even into a reader its pipe rule puts on fixed units.
        let law_no_prov = json!({"archs": {"sm_120a": {
            "pipe_map": {"rules": [{"forms": ["BAR"], "units": ["alu"], "status": "measured"}]},
            "fixed_overrides": {"values": {"FOO": {"lat": 3, "latx": 3}}}
        }}});
        let db_no_prov = TimingDb::from_values(Arch::Sm120a, &law_no_prov, &json!({})).unwrap();
        assert_eq!(
            db_no_prov.query_hardware_law_raw_guard(&foo_ovr, &rdef0, &bar_reader, &ruse0, None),
            Some(HwLawAnswer::RaiseOnly(3))
        );
        // A read of word 2 finds its half pair under `h2`, as `resolve._pair_candidates` keys it, so the inferred 9
        // holds Hardware rather than the override's measured 3.
        let law_h2 = json!({"archs": {"sm_120a": {
            "forward": {"half_pairs": {"FOO|BAR|h2": {"value": 9, "status": "inferred", "roles": ["D0h2"]}}},
            "pipe_map": {"rules": [{"forms": ["BAR"], "units": ["alu"], "status": "measured"}]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {"FOO": {"lat": 3, "latx": 3}}}
        }}});
        let db_h2 = TimingDb::from_values(Arch::Sm120a, &law_h2, &json!({})).unwrap();
        let ruse_w2 = Access {
            port: sass_ir::PortId::Src { op: 0, word: 2 },
            ..mk_reg_use()
        };
        let bar_w2 = mk_inst("BAR", "BAR", PipeClass::Alu, vec![ruse_w2]);
        assert_eq!(
            db_h2.query_hardware_law_raw_guard(&foo_ovr, &rdef0, &bar_w2, &ruse_w2, None),
            Some(HwLawAnswer::RaiseOnly(9))
        );
        // A half pair with no `roles` list holds at no read role in `resolve._pair_candidates`, so a measured h2 of 3
        // does not lower Hardware below the override's measured 9.
        let law_h2_no_roles = json!({"archs": {"sm_120a": {
            "forward": {"half_pairs": {"FOO|BAR|h2": {"value": 3, "status": "measured"}}},
            "pipe_map": {"rules": [{"forms": ["FOO", "BAR"], "units": ["alu"], "status": "measured"}]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {"FOO": {"lat": 9, "latx": 9}}}
        }}});
        let db_h2_no_roles = TimingDb::from_values(Arch::Sm120a, &law_h2_no_roles, &json!({})).unwrap();
        assert_eq!(
            db_h2_no_roles.query_hardware_law_raw_guard(&foo_ovr, &rdef0, &bar_w2, &ruse_w2, None),
            Some(HwLawAnswer::Measured(9))
        );
        // A half pair's key parts keep only the modifiers the table's `_key` names, so FOO.64 reads the pair keyed
        // FOO|BAR|h0, whose measured 9 holds Hardware rather than the override's measured 3.
        let law_half_key = json!({"archs": {"sm_120a": {
            "forward": {"half_pairs": {
                "_key": {"producer_mods": ["HI"], "consumer_mods": ["HI"], "wide_mods": ["64"]},
                "FOO|BAR|h0": {"value": 9, "status": "measured", "roles": ["D0h0"]}
            }},
            "pipe_map": {"rules": [{"forms": ["FOO", "BAR"], "units": ["alu"], "status": "measured"}]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {"FOO": {"lat": 3, "latx": 3}}}
        }}});
        let db_half_key = TimingDb::from_values(Arch::Sm120a, &law_half_key, &json!({})).unwrap();
        let foo64 = mk_inst("FOO", "FOO.64", PipeClass::Alu, vec![rdef0]);
        assert_eq!(
            db_half_key.query_hardware_law_raw_guard(&foo64, &rdef0, &bar_reader, &ruse0, None),
            Some(HwLawAnswer::Measured(9))
        );
        // An override for R results alone is raise-only in Hardware: the decoder drops a printed first destination
        // PT, which makes `resolve._dest_kind` reject the override, so this producer may be
        // one Python refuses.
        let law_dest_r = json!({"archs": {"sm_120a": {
            "pipe_map": {"rules": [{"forms": ["BAR"], "units": ["alu"], "status": "measured"}]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {"FOO": {"dest": "R", "lat": 3, "latx": 3}}}
        }}});
        let db_dest_r = TimingDb::from_values(Arch::Sm120a, &law_dest_r, &json!({})).unwrap();
        assert_eq!(
            db_dest_r.query_hardware_law_raw_guard(&foo_ovr, &rdef0, &bar_reader, &ruse0, None),
            Some(HwLawAnswer::RaiseOnly(3))
        );
        // The same holds on the R2UR and UMOV uniform routes: a producer printing `PT, R1, UR2` keeps R1 and UR2
        // after decoding, so its first destination is R in Rust and P in Python, which rejects the R-only override.
        // Its UR result read by a uniform reader is raise-only in Hardware.
        let law_ur_dest_r = json!({"archs": {"sm_120a": {
            "pipe_map": {"rules": [{"forms": ["UIADD3"], "units": ["uniform"], "status": "measured"}]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {
                "R2UR": {"dest": "R", "lat": 3, "latx": 3},
                "UMOV": {"dest": "R", "lat": 3, "latx": 3}
            }}
        }}});
        let db_ur_dest_r = TimingDb::from_values(Arch::Sm120a, &law_ur_dest_r, &json!({})).unwrap();
        let urdef_op2 = Access { cell: CellId::UReg(2), port: sass_ir::PortId::Dst { op: 2, word: 0 }, ..mk_reg_def() };
        let uruse = Access { cell: CellId::UReg(2), ..mk_reg_use() };
        let uiadd3_ur = mk_inst("UIADD3", "UIADD3", PipeClass::Udp, vec![uruse]);
        for root in ["R2UR", "UMOV"] {
            let r_then_ur = mk_inst(root, root, PipeClass::Udp, vec![rdef1_after_p, urdef_op2]);
            assert_eq!(
                db_ur_dest_r.query_hardware_law_raw_guard(&r_then_ur, &urdef_op2, &uiadd3_ur, &uruse, None),
                Some(HwLawAnswer::RaiseOnly(3)),
                "{root}"
            );
        }
        // A producer no pipe rule names takes its units from Python's pipe catalog, which may put it in the reader's
        // ALU domain, where Python reads the same-domain 9. Rust sees no domain and reads the cross-domain 3, so the
        // route is raise-only in Hardware even into a reader its rule puts on the ALU.
        let law_prod_catalog = json!({"archs": {"sm_120a": {
            "pipe_map": {"rules": [{"forms": ["BAR"], "units": ["alu"], "status": "measured"}]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {"FOO": {"lat": 9, "latx": 3}}}
        }}});
        let db_prod_catalog = TimingDb::from_values(Arch::Sm120a, &law_prod_catalog, &json!({})).unwrap();
        assert_eq!(
            db_prod_catalog.query_hardware_law_raw_guard(&foo_ovr, &rdef0, &bar_reader, &ruse0, None),
            Some(HwLawAnswer::RaiseOnly(3))
        );
        // An override with a measured far route answers a reader off the fixed units with its latf, as
        // `resolve._ready_fixed` does, not with the near route's 5.
        let law_far = json!({"archs": {"sm_120a": {
            "units": {"uniform": {"far_consumers": ["MUFU"], "far_producers": ["FOO"]}},
            "pipe_map": {"rules": [{"forms": ["MUFU"], "units": ["xu"], "status": "measured"}]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {"FOO": {"lat": 5, "latx": 5, "latf": 9}}}
        }}});
        let db_far = TimingDb::from_values(Arch::Sm120a, &law_far, &json!({})).unwrap();
        assert_eq!(db_far.query_raw(&foo_ovr, &rdef0, &mufu, &ruse0, true, TimingMode::Conservative).cycles(), Some(9));
        assert_eq!(db_far.query_law_clamp_raw(&foo_ovr, &rdef0, &mufu, &ruse0, false), Some(9));
        // A measured far route below the estimate only raises it, as Python's law clamp raises the estimate tier's 8
        // with it: with no near route and nothing else known, standalone Conservative keeps 8.
        let law_far_only = json!({"archs": {"sm_120a": {
            "units": {"uniform": {"far_consumers": ["MUFU"], "far_producers": ["FOO"]}},
            "pipe_map": {"rules": [{"forms": ["MUFU"], "units": ["xu"], "status": "measured"}]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {"FOO": {"latf": 5}}}
        }}});
        let db_far_only = TimingDb::from_values(Arch::Sm120a, &law_far_only, &json!({})).unwrap();
        assert_eq!(db_far_only.query_raw(&foo_ovr, &rdef0, &mufu, &ruse0, true, TimingMode::Conservative).cycles(), Some(8));
        // A reader its pipe rule puts on the xu unit takes the far route alone, as `_ready_fixed` does, so the law
        // clamp keeps the far 5, which no class names, rather than clamping the near route's 9 by the raw_cross class
        // to 3.
        let law_far_near = json!({"schema": "sass-isa/timing_law@1", "archs": {"sm_120a": {
            "pipe_map": {"rules": [{"forms": ["MUFU"], "units": ["xu"], "status": "measured"}]},
            "fixed_overrides": {"_prov": {"status": "CONFIRMED"}, "values": {"FOO": {
                "latx": {"value": 9, "status": "inferred"}, "latf": {"value": 5, "status": "inferred"}
            }}}
        }}});
        let sr_cross_class = json!({
            "law_class_floors_meta": {"sm_120a": {"law_sha": law::timing_digest(&law_far_near).unwrap()}},
            "law_class_floors": {"sm_120a": {"raw_cross|9|FOO>MUFU.RCP|R|d0h0|D0h0": {"cycles": 3}}},
            "law_read_figures": {"sm_120a": {"FOO|MUFU.RCP|R|d0h0|D0h0": 3}}
        });
        let db_far_near = TimingDb::from_values(Arch::Sm120a, &law_far_near, &sr_cross_class).unwrap();
        assert_eq!(db_far_near.query_law_clamp_raw(&foo_ovr, &rdef0, &mufu, &ruse0, false), Some(5));

        // Item 28: sm_120a law-only Exact IMAD.HI.U32 -> IMAD (d0h0->D0h0) keeps confirmed 4.
        let db120_law = load_real_timing(Arch::Sm120a, false);
        let imad_hi_u32 = mk_inst("IMAD", "IMAD.HI.U32", PipeClass::Fma, vec![rdef0]);
        assert_eq!(
            db120_law.query_raw(&imad_hi_u32, &rdef0, &imad, &ruse0, true, TimingMode::Exact).cycles(),
            Some(4)
        );
        let _ = pdef1;
    }

    #[test]
    fn issue_6095_src_roles_lsu_fallback_empty_pipe_map_units_and_bare_by_role() {
        let mk_r_def = |r: u8, op: u8| Access {
            cell: CellId::Reg(r),
            port: PortId::Dst { op, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let mk_r_use = |r: u8, op: u8, word: u8| Access {
            cell: CellId::Reg(r),
            port: PortId::Src { op, word },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let mk_ur_def = |r: u8| Access {
            cell: CellId::UReg(r),
            port: PortId::Dst { op: 0, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let mk_ur_desc = |r: u8, op: u8, word: u8| Access {
            cell: CellId::UReg(r),
            port: PortId::Desc { op, word },
            kind: AccessKind::Use,
            flags: AccessFlags::DESCRIPTOR,
            reuse_slot: None,
            reuse_flagged: false,
        };

        // 1) SHF.R.S32.HI -> IMAD.WIDE R2, R2, UR10, R2 (reading R3 via D0h1 + D2h1): only D2h1 is in
        // half_pairs, so pair_readiness misses D0h1 and LAW_CLAMP keeps wide_producer = 5. With distinct
        // R20 (D2h1 only), half_pairs answers 3.
        let db103 = load_real_timing(Arch::Sm103a, false);
        let shf_hi = mk_inst("SHF", "SHF.R.S32.HI", PipeClass::Alu, vec![mk_r_def(3, 0)]);
        let imad_aliased = mk_inst(
            "IMAD",
            "IMAD.WIDE",
            PipeClass::FmaHeavy,
            vec![
                mk_r_def(2, 0),
                mk_r_use(2, 0, 0),
                Access {
                    cell: CellId::UReg(10),
                    port: PortId::Src { op: 1, word: 0 },
                    kind: AccessKind::Use,
                    flags: AccessFlags::empty(),
                    reuse_slot: None,
                    reuse_flagged: false,
                },
                mk_r_use(2, 2, 0),
                mk_r_use(3, 2, 1),
            ],
        );
        assert_eq!(
            db103.query_law_clamp_raw(&shf_hi, &mk_r_def(3, 0), &imad_aliased, &mk_r_use(3, 2, 1), false),
            Some(5)
        );
        let imad_distinct = mk_inst(
            "IMAD",
            "IMAD.WIDE",
            PipeClass::FmaHeavy,
            vec![
                mk_r_def(20, 0),
                mk_r_use(20, 0, 0),
                Access {
                    cell: CellId::UReg(10),
                    port: PortId::Src { op: 1, word: 0 },
                    kind: AccessKind::Use,
                    flags: AccessFlags::empty(),
                    reuse_slot: None,
                    reuse_flagged: false,
                },
                mk_r_use(2, 2, 0),
                mk_r_use(3, 2, 1),
            ],
        );
        assert_eq!(
            db103.query_law_clamp_raw(&shf_hi, &mk_r_def(3, 0), &imad_distinct, &mk_r_use(3, 2, 1), false),
            Some(3)
        );

        // 2) IMAD.MOV.U32 -> SHFL.BFLY P1, R2, R9, R2, R29: R2 is demoted from d_op=1 so R9 is slot 1 (lane),
        // not slot 0 (data); Hardware must not lower IMAD|SHFL|data = 4.
        let db100 = load_real_timing(Arch::Sm100a, false);
        let imad_mov = mk_inst("IMAD", "IMAD.MOV.U32", PipeClass::Fma, vec![mk_r_def(9, 0)]);
        let shfl_p1 = mk_inst(
            "SHFL",
            "SHFL.BFLY",
            PipeClass::Lsu,
            vec![
                mk_pred_def(),
                mk_r_def(2, 1),
                mk_r_use(9, 0, 0),
                mk_r_use(2, 1, 0),
                mk_r_use(29, 2, 0),
            ],
        );
        assert_eq!(
            db100.query_hardware_law_raw_guard(&imad_mov, &mk_r_def(9, 0), &shfl_p1, &mk_r_use(9, 0, 0), None),
            None
        );

        // 3) sm_120a LEA.HI -> LOP3.LUT P0, R126, R126, 0x3, RZ, 0xc0, !PT: R126 gets [D0h0, D1h0];
        // D1h0 misses half_pairs so LAW_CLAMP keeps wide_producer = 5.
        let db120 = load_real_timing(Arch::Sm120a, false);
        let lea_hi = mk_inst("LEA", "LEA.HI", PipeClass::Alu, vec![mk_r_def(126, 0)]);
        let lop3_rw = mk_inst(
            "LOP3",
            "LOP3.LUT",
            PipeClass::Alu,
            vec![mk_pred_def(), mk_r_def(126, 1), mk_r_use(126, 0, 0)],
        );
        assert_eq!(
            db120.query_law_clamp_raw(&lea_hi, &mk_r_def(126, 0), &lop3_rw, &mk_r_use(126, 0, 0), false),
            Some(5)
        );

        // 4) sm_100a VOTE.ANY -> STS.128 [R13+UR8], R8 reading R11 at data|u3 under LAW_CLAMP gets raw_cross = 5 (not None).
        let vote_any = mk_inst("VOTE", "VOTE.ANY", PipeClass::Alu, vec![mk_r_def(11, 0)]);
        let sts_128 = mk_inst(
            "STS",
            "STS.128",
            PipeClass::Lsu,
            vec![mk_r_use(8, 1, 0), mk_r_use(11, 1, 3)],
        );
        assert_eq!(
            db100.query_law_clamp_raw(&vote_any, &mk_r_def(11, 0), &sts_128, &mk_r_use(11, 1, 3), false),
            Some(5)
        );

        // 5) UMOV -> UTCHMMA takes raw_far = 5 on sm_103a (units: ["tensor"]), while empty pipe_map units: []
        // (`UTCHMMA` on sm_100a and `UTCBAR` on sm_103a) stays empty rather than falling back to PipeClass.
        let umov = mk_inst("UMOV", "UMOV", PipeClass::Udp, vec![mk_ur_def(31)]);
        let utchmma = mk_inst("UTCHMMA", "UTCHMMA", PipeClass::Tensor, vec![mk_ur_desc(31, 0, 1)]);
        let utcbar = mk_inst("UTCBAR", "UTCBAR", PipeClass::Tensor, vec![mk_ur_desc(31, 0, 1)]);
        assert_eq!(
            db103.query_law_clamp_raw(&umov, &mk_ur_def(31), &utchmma, &mk_ur_desc(31, 0, 1), false),
            Some(5)
        );
        assert_eq!(
            db100.query_law_clamp_raw(&umov, &mk_ur_def(31), &utchmma, &mk_ur_desc(31, 0, 1), false),
            None
        );
        assert_eq!(
            db103.query_law_clamp_raw(&umov, &mk_ur_def(31), &utcbar, &mk_ur_desc(31, 0, 1), false),
            None
        );

        // 6) Bare numeric by_role entries must be ignored.
        let law_bare = json!({"archs": {"sm_120a": {
            "domains": {"alu": ["IADD3"]},
            "forward": {
                "same": 4,
                "cross": 5,
                "half_pairs": {
                    "IADD3|IADD3|h0": {
                        "value": 4,
                        "status": "measured",
                        "roles": ["D0h0", "D1h0"],
                        "by_role": {"D0h0": 99, "D1h0": {"value": 6, "status": "CONFIRMED"}}
                    }
                }
            }
        }}});
        let db_bare = TimingDb::from_values(Arch::Sm120a, &law_bare, &json!({})).unwrap();
        let iadd = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![mk_r_def(1, 0), mk_r_use(1, 0, 0), mk_r_use(1, 1, 0)]);
        assert_eq!(
            db_bare.query_law_clamp_raw(&iadd, &mk_r_def(1, 0), &iadd, &mk_r_use(1, 0, 0), false),
            Some(6),
            "bare numeric by_role[D0h0]=99 must be ignored, while object D1h0=6 applies: max(4, 6)=6"
        );
    }

    #[test]
    fn issue_6095_string_held_class_floors_and_non_fixed_r_fallback() {
        let mk_r_def = |r: u8, op: u8| Access {
            cell: CellId::Reg(r),
            port: PortId::Dst { op, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let mk_r_use = |r: u8, op: u8, word: u8| Access {
            cell: CellId::Reg(r),
            port: PortId::Src { op, word },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let mk_ur_def = |r: u8| Access {
            cell: CellId::UReg(r),
            port: PortId::Dst { op: 0, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let mk_ur_addr = |r: u8, op: u8, word: u8| Access {
            cell: CellId::UReg(r),
            port: PortId::Addr { op, word },
            kind: AccessKind::Use,
            flags: AccessFlags::ADDRESS,
            reuse_slot: None,
            reuse_flagged: false,
        };
        let mk_ur_desc = |r: u8, op: u8, word: u8| Access {
            cell: CellId::UReg(r),
            port: PortId::Desc { op, word },
            kind: AccessKind::Use,
            flags: AccessFlags::DESCRIPTOR,
            reuse_slot: None,
            reuse_flagged: false,
        };
        // 1) String-valued `"held": "no silicon check on this arch"` in law_class_floors
        // prevents clamping UMOV -> UTMALDG.4D below raw_far = 5 even when law_read_figures has 2/4,
        // whereas empty-string `""` is unheld and still clamps.
        let law_umov = json!({"schema": "sass-isa/timing_law@1", "archs": {"sm_103a": {
            "domains": {"alu": ["IADD3"]},
            "units": {"uniform": {"far_consumers": ["UTMALDG"], "far_producers": ["UMOV"]}},
            "pipe_map": {"rules": [
                {"forms": ["UMOV"], "units": ["uniform"], "status": "measured"},
                {"forms": ["UTMALDG"], "units": ["tma"], "status": "measured"}
            ]},
            "fixed_overrides": {
                "_prov": {"status": "CONFIRMED"},
                "values": {"UMOV": {"lat": 3, "latx": 4, "latf": {"value": 5, "status": "inferred"}}}
            },
            "forward": {"same": 4, "cross": 5}
        }}});
        let sr_held = json!({
            "law_class_floors_meta": {"sm_103a": {"law_sha": law::timing_digest(&law_umov).unwrap()}},
            "law_class_floors": {"sm_103a": {
                "raw_far|5|UMOV>UTMALDG.4D|UR|d0h0|A0h5": {
                    "cycles": 2,
                    "held": "no silicon check on this arch"
                },
                "raw_far|5|UMOV>UTMALDG.4D|UR|d0h0|A0h2": {
                    "cycles": 2,
                    "held": ""
                }
            }},
            "law_read_figures": {"sm_103a": {
                "UMOV|UTMALDG.4D|UR|d0h0|A0h5": 4,
                "UMOV|UTMALDG.4D|UR|d0h0|A0h2": 3
            }}
        });
        let db_held = TimingDb::from_values(Arch::Sm103a, &law_umov, &sr_held).unwrap();
        let umov53 = mk_inst("UMOV", "UMOV", PipeClass::Udp, vec![mk_ur_def(53)]);
        let utmaldg = mk_inst(
            "UTMALDG",
            "UTMALDG.4D",
            PipeClass::Lsu,
            vec![mk_ur_addr(48, 0, 0), mk_ur_addr(53, 0, 5), mk_ur_addr(68, 1, 0)],
        );
        assert_eq!(
            db_held.query_law_clamp_raw(&umov53, &mk_ur_def(53), &utmaldg, &mk_ur_addr(53, 0, 5), false),
            Some(5),
            "string-valued held entry must leave raw_far=5 unclamped"
        );
        let umov50 = mk_inst("UMOV", "UMOV", PipeClass::Udp, vec![mk_ur_def(50)]);
        assert_eq!(
            db_held.query_law_clamp_raw(&umov50, &mk_ur_def(50), &utmaldg, &mk_ur_addr(50, 0, 2), false),
            Some(3),
            "empty-string held entry is unheld and clamps 5 -> max(2, 3)=3"
        );

        // 2) Real-timing parity checks on sm_100a & sm_103a:
        // - UMOV -> UTMALDG / UTCHMMA.2CTA keep raw_far=5 despite string-held class floors
        // - non-fixed R consumers (STTM.x8, STTM.16dp256bit.x2, STAS.64) take LAW_CLAMP fallback
        let db100 = load_real_timing(Arch::Sm100a, true);
        let db103 = load_real_timing(Arch::Sm103a, true);
        let utmaldg100 = mk_inst(
            "UTMALDG",
            "UTMALDG.4D.MULTICAST.2CTA",
            PipeClass::Lsu,
            vec![mk_ur_addr(8, 0, 0), mk_ur_addr(10, 0, 2)],
        );
        assert_eq!(
            db100.query_law_clamp_raw(&umov53, &mk_ur_def(53), &utmaldg100, &mk_ur_addr(10, 0, 2), false),
            Some(5)
        );
        let utchmma2 = mk_inst("UTCHMMA", "UTCHMMA.2CTA", PipeClass::Tensor, vec![mk_ur_desc(21, 1, 1)]);
        assert_eq!(
            db100.query_law_clamp_raw(&umov53, &mk_ur_def(53), &utchmma2, &mk_ur_desc(21, 1, 1), false),
            None
        );
        assert_eq!(
            db103.query_law_clamp_raw(&umov53, &mk_ur_def(53), &utchmma2, &mk_ur_desc(21, 1, 1), false),
            Some(5)
        );
        assert_eq!(
            db103.query_law_clamp_raw(&umov53, &mk_ur_def(53), &utmaldg, &mk_ur_addr(53, 0, 5), false),
            Some(5)
        );

        let shf = mk_inst("SHF", "SHF.L.U32", PipeClass::Alu, vec![mk_r_def(19, 0)]);
        let sttm8 = mk_inst("STTM", "STTM.x8", PipeClass::Tensor, vec![mk_r_use(19, 1, 7)]);
        assert_eq!(
            db100.query_law_clamp_raw(&shf, &mk_r_def(19, 0), &sttm8, &mk_r_use(19, 1, 7), false),
            Some(5)
        );

        let fmul2 = mk_inst("FMUL2", "FMUL2", PipeClass::Fma, vec![mk_r_def(26, 0)]);
        let sttm_16dp = mk_inst("STTM", "STTM.16dp256bit.x2", PipeClass::Tensor, vec![mk_r_use(26, 1, 6)]);
        assert_eq!(
            db103.query_law_clamp_raw(&fmul2, &mk_r_def(26, 0), &sttm_16dp, &mk_r_use(26, 1, 6), false),
            Some(5)
        );

        let imad_mov = mk_inst("IMAD", "IMAD.MOV.U32", PipeClass::Fma, vec![mk_r_def(4, 0)]);
        let stas64 = mk_inst("STAS", "STAS.64", PipeClass::Lsu, vec![mk_r_use(4, 1, 0)]);
        assert_eq!(
            db103.query_law_clamp_raw(&imad_mov, &mk_r_def(4, 0), &stas64, &mk_r_use(4, 1, 0), false),
            Some(6)
        );
    }

    #[test]
    fn issue_6338_item16_bmma_is_excluded_from_hardware_law_like_other_warp_mmas() {
        let law = json!({"archs": {"sm_80": {
            "units": {"fma": {"raw_same": 4, "raw_cross": 5}},
            "forward": {"same": 4, "cross": 5},
            "predicate": {"guard": 13, "data": 4},
            "upredicate": {"guard": 13},
            "domains": {"fma": ["FFMA", "BMMA"]}
        }}});
        let db = TimingDb::from_values(Arch::Sm80, &law, &Value::Null).unwrap();
        let mut ffma = mk_inst("FFMA", "FFMA", PipeClass::Fma, vec![mk_reg_def()]);
        ffma.latency_class = LatencyClass::Fixed;
        let mut bmma = mk_inst("BMMA", "BMMA.168256.AND.POPC", PipeClass::Tensor, vec![mk_reg_def(), mk_reg_use()]);
        bmma.latency_class = LatencyClass::Fixed;
        let (def, use_) = (mk_reg_def(), mk_reg_use());
        assert_eq!(
            db.query_hardware_law_detail(&ffma, &def, &bmma, &use_, None, false),
            None
        );
        assert_eq!(
            db.query_hardware_law_detail(&bmma, &def, &ffma, &use_, None, false),
            None
        );
    }

    // Issue 6465: floors_full_v28 holds ULDC.64 -> LDG.64 at 2, a fall an A100 confirmed only for one read at two
    // operand positions. A spelling under that pooled key with no figure of its own (LDG.E.64.CONSTANT) keeps the
    // base answer of 4 here, at every position, while an unrelated pooled key still takes its row's 2.
    #[test]
    fn issue_6465_a_hardware_falls_pooled_key_keeps_the_base_answer() {
        let row = |n: Cycles, csk: &str| MinedBundle {
            arch: "sm_80".into(),
            full_raw: [(format!("ULDC.64|UR|{csk}"), n)].into_iter().collect(),
            ..Default::default()
        };
        let ur_def = Access {
            cell: CellId::UReg(4),
            port: PortId::Dst { op: 0, word: 0 },
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let ur_use = Access {
            cell: CellId::UReg(4),
            port: PortId::Src { op: 1, word: 0 },
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let uldc = mk_inst("ULDC", "ULDC.64", PipeClass::Udp, vec![ur_def]);
        let answer = |csk: &str, cfs: &str| {
            let mut db = TimingDb::from_values(Arch::Sm80, &json!({}), &json!({})).unwrap();
            db.bundle = Some(MinedBundle { base: Some(Box::new(row(4, csk))), ..row(2, csk) });
            let mut ldg = mk_inst("LDG", cfs, PipeClass::Lsu, vec![ur_use]);
            ldg.sig_key = csk.into();
            db.query_raw(&uldc, &ur_def, &ldg, &ur_use, true, TimingMode::NvidiaMimicry).cycles()
        };
        assert_eq!(answer("LDG.64", "LDG.E.64.CONSTANT"), Some(4), "held to the base answer, never the row's 2");
        assert_eq!(answer("LDG.128", "LDG.E.128.CONSTANT"), Some(2), "an unrelated key keeps its row's fall");
    }

    // Issue 6465: tables floor_classes never lowered (FLOORS_STRICT's A/B lever, such as floors_strict_v10) carry no
    // base, and a base may lack the pair, so there is no base answer to hold a read to while v28's full row
    // ULDC.64 -> LDG.64 holds the fall at 2, and a base's own pooled row may hold the fall too. Every spelling under
    // that pooled key then keeps the floor the key had before the fall, 4, at the descriptor and offset positions
    // alike, as floor_queries._hold does; an unrelated pooled key keeps its row's 2.
    #[test]
    fn issue_6465_a_hardware_falls_pooled_key_keeps_its_floor_before_the_fall_whatever_the_base_answers() {
        let row = |n: Cycles, csk: &str| MinedBundle {
            arch: "sm_80".into(),
            full_raw: [(format!("ULDC.64|UR|{csk}"), n)].into_iter().collect(),
            ..Default::default()
        };
        let access = |port: PortId, kind: AccessKind| Access {
            cell: CellId::UReg(4),
            port,
            kind,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        };
        let ur_def = access(PortId::Dst { op: 0, word: 0 }, AccessKind::Def);
        let uldc = mk_inst("ULDC", "ULDC.64", PipeClass::Udp, vec![ur_def]);
        let positions = [
            access(PortId::Desc { op: 0, word: 0 }, AccessKind::Use),
            access(PortId::Desc { op: 0, word: 1 }, AccessKind::Use),
            access(PortId::Addr { op: 0, word: 0 }, AccessKind::Use),
        ];
        // `clean` false keeps the base's estimate tiers out, so a base without the pair gives no answer
        let answer = |base: Option<MinedBundle>, csk: &str, cfs: &str, ur_use: Access, clean: bool| {
            let mut db = TimingDb::from_values(Arch::Sm80, &json!({}), &json!({})).unwrap();
            db.bundle = Some(MinedBundle { base: base.map(Box::new), ..row(2, csk) });
            let mut ldg = mk_inst("LDG", cfs, PipeClass::Lsu, vec![ur_use]);
            ldg.sig_key = csk.into();
            db.query_raw(&uldc, &ur_def, &ldg, &ur_use, clean, TimingMode::NvidiaMimicry).cycles()
        };
        for ur_use in positions {
            let at = ur_use.role_tag();
            for cfs in ["LDG.E.64", "LDG.E.64.SYS", "LDG.E.64.CONSTANT"] {
                for clean in [true, false] {
                    assert_eq!(answer(None, "LDG.64", cfs, ur_use, clean), Some(4), "{cfs} at {at} with no base");
                }
                assert_eq!(answer(Some(row(4, "LDG.32")), "LDG.64", cfs, ur_use, false), Some(4),
                           "{cfs} at {at} with a base that lacks the pair");
                assert_eq!(answer(Some(row(2, "LDG.64")), "LDG.64", cfs, ur_use, true), Some(4),
                           "{cfs} at {at} with a base whose pooled row fell too");
            }
            assert_eq!(answer(None, "LDG.128", "LDG.E.128", ur_use, true), Some(2), "an unrelated key keeps its row's fall");
        }
    }

    /// Python paces no row in front of a NOP. NOP is one of its roots whose stalls are conventions
    /// (stall_laws.CTRLISH), so kernel_predict applies neither the mined issue pair nor the mined self interval when
    /// the next row is one, and floor_queries.issue_pacing answers None. The tables of sm_103a and sm_120a hold such
    /// entries, mined from the delay chains of ptxas 13.3 (DADD|NOP 15, NOP 6), and the mimicry seed applied both:
    /// on sm_120a's kernels 957 and 5964 that put Rust's schedule 2,261 cycles above Python's.
    #[test]
    fn the_mimicry_seed_paces_no_row_in_front_of_a_nop() {
        let mut db = TimingDb::from_values(Arch::Sm120a, &Value::Null, &Value::Null).unwrap();
        let mut bm = MinedBundle { arch: "sm_120a".into(), ..Default::default() };
        bm.mimicry_issue_pair.insert("DADD|NOP".into(), 15);
        bm.mimicry_issue_pair.insert("DADD|DMUL".into(), 9);
        bm.mimicry_self_interval.insert("NOP".into(), 6);
        bm.mimicry_self_interval.insert("DADD".into(), 3);
        db.bundle = Some(bm);
        let dadd = mk_inst("DADD", "DADD", PipeClass::Fp64, vec![]);
        let dmul = mk_inst("DMUL", "DMUL", PipeClass::Fp64, vec![]);
        let nop = mk_inst("NOP", "NOP", PipeClass::Unknown, vec![]);
        assert_eq!(db.query_mimicry_seed_stall(&dadd, Some(&nop)), Some(1), "a row in front of a NOP");
        assert_eq!(db.query_mimicry_seed_stall(&nop, Some(&nop)), Some(1), "a NOP in front of a NOP");
        // in front of any other row both entries still pace, and a NOP in front of one takes its base
        assert_eq!(db.query_mimicry_seed_stall(&dadd, Some(&dmul)), Some(9));
        assert_eq!(db.query_mimicry_seed_stall(&dadd, Some(&dadd)), Some(3));
        assert_eq!(db.query_mimicry_seed_stall(&nop, Some(&dadd)), Some(1));
    }

    /// Python does not take a NOP's base from the tables: one outside the kernel's trailing run starts at 1
    /// (kernel_laws.slot_base). sm_90a's tables say 0 after a NOP, and the seed took that 0 for a NOP in front of
    /// any other row, and for a NOP in front of a NOP once the self interval (1 there) no longer applied.
    #[test]
    fn a_nop_row_never_seeds_below_one() {
        let mut db = TimingDb::from_values(Arch::Sm90a, &Value::Null, &Value::Null).unwrap();
        let mut bm = MinedBundle { arch: "sm_90a".into(), ..Default::default() };
        bm.mimicry_min_after.insert("NOP".into(), 0);
        bm.mimicry_min_after_root.insert("NOP".into(), 0);
        bm.mimicry_self_interval.insert("NOP".into(), 1);
        db.bundle = Some(bm);
        let nop = mk_inst("NOP", "NOP", PipeClass::Unknown, vec![]);
        let iadd3 = mk_inst("IADD3", "IADD3", PipeClass::Alu, vec![]);
        assert_eq!(db.query_mimicry_seed_stall(&nop, Some(&nop)), Some(1), "a NOP in front of a NOP");
        assert_eq!(db.query_mimicry_seed_stall(&nop, Some(&iadd3)), Some(1), "a NOP in front of another row");
        assert_eq!(db.query_mimicry_seed_stall(&nop, None), Some(1), "a NOP that ends its block");
    }
}
