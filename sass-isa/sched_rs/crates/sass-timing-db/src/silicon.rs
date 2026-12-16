//! Silicon rules (`silicon_rules.json`) parsing and pipe/class/position/dep floor lookups.

use ahash::{AHashMap, AHashSet};
use sass_ir::{AccessFlags, Arch, InstFlags, LatencyClass, PipeClass, RegKind, TypedInst};
use serde_json::Value;
use sass_policy::TimingMode;

use crate::bundle::MinedBundle;
use crate::guard::role_matches;
use crate::law::{is_early_pipe_name, is_fixed_fp64_arch, later_register, mma_form_class, norm_lop3, root_of};
use crate::{
    checked_cycles, cycles_of, whole, Cycles, DepKind, TimingDb, TimingError,
    DOP_RAW_PRODUCERS, LAW_MMA_ROOTS, MMA_CLASS_ROOTS, SB_CONV_CONSUMERS, SB_FP64_CONSUMERS, SB_PRED_SOURCES,
    SENSITIVE_MODS, WARP_MMA_ROOTS, WIDE_MODS,
};

#[derive(Debug, Clone)]
pub(crate) struct ClassRule {
    pub _name: String,
    pub producers: AHashSet<String>,
    pub consumers: AHashSet<String>,
    pub consumer_pipe_strs: AHashMap<String, Cycles>,
    pub kinds: AHashSet<String>,
    pub cycles: Option<Cycles>,
}

#[derive(Debug, Clone)]
pub(crate) struct RawProdEntry {
    pub cycles: Option<Cycles>,
    pub kinds: AHashSet<String>,
    pub consumer_pipes: AHashSet<String>,
    pub consumer_pipe_cycles: AHashMap<String, Cycles>,
}

#[derive(Debug, Clone)]
pub(crate) struct IssueFloorSpec {
    pub default_floor: Cycles,
    pub by_consumer: AHashMap<String, Cycles>,
    pub exempt: AHashSet<String>,
    pub exempt_pipes: AHashSet<String>,
    pub brk_floor: Cycles,
    pub max_floor: Cycles,
}

#[derive(Debug, Clone)]
pub(crate) struct DepRule {
    pub cycles: Cycles,
    pub bind_covered: bool,
    pub bind_scoreboarded: bool,
    pub mma_overwriters: bool,
    pub kinds: AHashSet<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct PosFloorEntry {
    pub pfs: String,
    pub cfs: String,
    pub kind: String,
    pub drole: String,
    pub crole: String,
    pub cycles: Cycles,
    pub silicon: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct WriterPipeEntry {
    pub cycles: Option<Cycles>,
    pub acc_cycles: Option<Cycles>,
    pub acc_joined: bool,
}

pub(crate) fn parse_writer_pipes(obj: Option<&serde_json::Map<String, Value>>) -> AHashMap<String, WriterPipeEntry> {
    let mut out = AHashMap::new();
    let Some(wp) = obj else {
        return out;
    };
    for (pipe_name, rec) in wp {
        let Some(ro) = rec.as_object() else { continue };
        let cycles = ro.get("cycles").and_then(whole).map(cycles_of);
        let acc = ro.get("accumulate").and_then(|x| x.as_object());
        let acc_cycles = acc
            .and_then(|a| a.get("cycles"))
            .and_then(whole)
            .map(cycles_of);
        let acc_joined = acc
            .and_then(|a| a.get("joined"))
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        out.insert(
            pipe_name.clone(),
            WriterPipeEntry {
                cycles,
                acc_cycles,
                acc_joined,
            },
        );
    }
    out
}

pub(crate) fn parse_pos_section(sr_val: &Value, sec: &str, arch_s: &str) -> Vec<PosFloorEntry> {
    let mut out = Vec::new();
    if let Some(pf) = sr_val.get(sec).and_then(|x| x.get(arch_s)).and_then(|x| x.as_object()) {
        for (k, v) in pf {
            let Some(cy) = v.get("cycles").and_then(whole) else {
                continue;
            };
            let parts: Vec<&str> = k.split('|').collect();
            if parts.len() == 5 {
                out.push(PosFloorEntry {
                    pfs: parts[0].to_string(),
                    cfs: parts[1].to_string(),
                    kind: parts[2].to_string(),
                    drole: parts[3].to_string(),
                    crole: parts[4].to_string(),
                    cycles: cycles_of(cy),
                    silicon: v
                        .get("silicon")
                        .is_some_and(|x| !x.is_null() && x.as_bool() != Some(false)),
                });
            }
        }
    }
    out
}

pub(crate) fn extract_raw_mods_sig_key(sig: &str) -> String {
    let mut parts = sig.split('.');
    let root = parts.next().unwrap_or(sig);
    let mut keep = Vec::new();
    for m in parts {
        if matches!(
            m,
            "WIDE"
                | "HI"
                | "X"
                | "64"
                | "128"
                | "F64"
                | "S64"
                | "U64"
                | "F16"
                | "BF16"
                | "F32"
                | "E8M0"
                | "E4M3"
                | "E5M2"
                | "S8"
                | "U8"
                | "MMA"
                | "E8"
        ) {
            keep.push(m);
        }
    }
    if keep.is_empty() {
        root.to_string()
    } else {
        format!("{root}.{}", keep.join("."))
    }
}

pub(crate) fn validate_cycle_fields(val: &Value, ctx: &str) -> Result<(), TimingError> {
    const CYCLE_KEYS: &[&str] = &[
        "cycles",
        "fuzz_cycles",
        "same",
        "cross",
        "guard",
        "guard64",
        "data",
        "data64",
        "lat",
        "latx",
        "latf",
        "default",
        "break",
        "min_value",
        "pipe_cap",
        "value",
    ];
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "samples"
                        | "n"
                        | "n_obs"
                        | "n_kernels"
                        | "at_min"
                        | "wrong_words_at_x"
                        | "release"
                        | "load_level"
                        | "store_level"
                        | "l2"
                        | "dram"
                        | "meta"
                        | "_meta"
                ) || k.starts_with('_')
                {
                    continue;
                }
                if k == "sb_raw_floors" {
                    validate_sb_raw_floors(v, &format!("{ctx}.{k}"))?;
                } else if CYCLE_KEYS.contains(&k.as_str()) {
                    if let Some(u) = v.as_u64() {
                        checked_cycles(u, &format!("{ctx}.{k}"))?;
                    } else if let Some(vo) = v.as_object() {
                        if let Some(u) = vo.get("value").and_then(|x| x.as_u64()) {
                            checked_cycles(u, &format!("{ctx}.{k}.value"))?;
                        }
                    }
                } else if v.is_object() || v.is_array() {
                    validate_cycle_fields(v, &format!("{ctx}.{k}"))?;
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                if item.is_object() || item.is_array() {
                    validate_cycle_fields(item, ctx)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// The scoreboard RAW laws, `sb_raw_floors.<arch>.<producer>.<class>`, each a cycle count or a map of destination
/// positions to cycle counts. Every number in a law is an integer that fits Cycles, as Python's _sb_law_value takes
/// the highest of them all, a float or a negative one included, which the loader would skip. Keys with a leading
/// `_` above a law are notes the loader skips.
pub(crate) fn validate_sb_raw_floors(val: &Value, ctx: &str) -> Result<(), TimingError> {
    fn entries(v: &Value) -> impl Iterator<Item = (&String, &Value)> {
        v.as_object().into_iter().flatten().filter(|(k, _)| !k.starts_with('_'))
    }
    for (arch, producers) in entries(val) {
        for (producer, classes) in entries(producers) {
            for (class, law) in entries(classes) {
                let ctx = format!("{ctx}.{arch}.{producer}.{class}");
                let numbers: Vec<&Value> = match law {
                    Value::Object(positions) => positions.values().collect(),
                    one => vec![one],
                };
                for n in numbers.into_iter().filter(|n| n.is_number()) {
                    checked_cycles(n.as_u64().unwrap_or(u64::MAX), &ctx)?;
                }
            }
        }
    }
    Ok(())
}

/// `barrier_rules.S4_UNSB_ROOTS`: the loads and lane exchanges that collect their sources after issue, the bulk
/// prefetches, the stores and reductions (`STORE_R`), the atomics (`ATOMICS`) and the XU roots (`S4_XU_ROOTS`).
const S4_UNSB_ROOTS: &[&str] = &[
    "LDG", "LD", "LDL", "LDGMC", "LDS", "LDSM", "SHFL", "LDTM", "MATCH", "REDUX", "MOVM", "SULD", "UBLKPF", "UBLKL2CCTL",
    "STG", "STS", "STL", "ST", "STSM", "STTM", "RED", "REDG", "LDGSTS", "USTGR", "UREDGR", "SUST", "SURED", "SUATOM",
    "REDAS", "UMEMSETS", "ATOM", "ATOMG", "ATOMS", "ATOMCAS", "MUFU", "I2F", "F2I", "F2F", "FRND", "FLO", "POPC", "BREV",
    "FCHK",
];

/// Whether the barrier check's S4 rule holds the R sources of `root` until a wait on `arch`: Python's
/// `barrier_rules.arch_rule_sets(arch)[3]`, which is `S4_UNSB_ROOTS`, plus DMMA and IMMA on the arches where NVIDIA
/// holds their sources with a read barrier (`DMMA_SB_ARCHES`, `IMMA_SB_ARCHES`), and the fp64 D-ops where they read
/// late (`fp64_war_arch`, every arch but the fixed-latency fp64 ones).
fn is_s4_source_hold_root(arch: Arch, root: &str) -> bool {
    match root {
        "DMMA" => matches!(arch, Arch::Sm80 | Arch::Sm89 | Arch::Sm90a | Arch::Sm100a | Arch::Sm103a | Arch::Sm120a),
        "IMMA" => matches!(arch, Arch::Sm100a | Arch::Sm103a),
        "DADD" | "DMUL" | "DFMA" | "DSETP" | "DSET" | "DMNMX" => !is_fixed_fp64_arch(arch),
        _ => S4_UNSB_ROOTS.contains(&root),
    }
}

/// `barrier_rules.VL_W_ROOTS`: the roots whose write barrier the barrier check demands a wait on before a later access,
/// before `arch_rule_sets`' arch gates.
const VL_W_ROOTS: &[&str] = &[
    "LDG", "LD", "LDL", "LDC", "LDCU", "LDGMC", "S2R", "S2UR", "ATOM", "ATOMG", "ATOMS", "ATOMCAS", "REDUX", "MATCH",
    "FCHK", "MUFU", "I2F", "F2I", "F2F", "SHFL", "LDS", "LDSM", "LDTM", "POPC", "FLO", "CCTL", "QSPC", "B2R", "BREV",
    "TEX", "TLD", "TLD4", "TMML", "TXD", "TXQ", "IMMA", "MOVM", "FRND", "HMMA", "R2UR", "HSET2", "SYNCS", "CLMAD", "SULD",
    "SUATOM",
];

/// Whether the barrier check demands a wait on `root`'s write barrier on `arch`: Python's
/// `barrier_rules.arch_rule_sets(arch)[1]` (`vl_w`), which is `VL_W_ROOTS` with DMMA on every arch but sm_75
/// (`DMMA_S1_ARCHES`), the in-order fp64 D-ops where fp64 is not fixed-latency,
/// IMMA only on `IMMA_S1_ARCHES`, HMMA and HSET2 only on sm_75 (`HMMA_DEMAND_ARCHES`, `HFP16_S1_ARCHES`), and R2UR only
/// on `R2UR_S1_ARCHES`.
fn is_vl_w_root(arch: Arch, root: &str) -> bool {
    match root {
        "DMMA" => arch != Arch::Sm75,
        "DADD" | "DMUL" | "DFMA" | "DSETP" => !is_fixed_fp64_arch(arch),
        "IMMA" => matches!(arch, Arch::Sm75 | Arch::Sm100a | Arch::Sm103a),
        "HMMA" | "HSET2" => arch == Arch::Sm75,
        "R2UR" => matches!(arch, Arch::Sm75 | Arch::Sm80 | Arch::Sm89),
        _ => VL_W_ROOTS.contains(&root),
    }
}

/// `sass_sched.barrier_rules`' `ALWAYS_W`, `VAR_W` and `ARCH_W`: the roots the barrier generator gives a write barrier,
/// before the arch gates of `w_gated_out`.
const GENERATOR_W_ROOTS: &[&str] = &[
    "LDG", "LD", "LDL", "LDCU", "LDGMC", "S2R", "S2UR", "LDGDEPBAR", "QSPC", "MATCH", "B2R", "BREV", "FCHK", "REDUX",
    "POPC", "FLO", "TEX", "TLD", "TLD4", "TMML", "TXD", "TXQ", "R2UR", "HSET2", "HSETP2", "HFMA2", "HMUL2", "HADD2",
    "SULD", "SUATOM", "MUFU", "I2F", "F2I", "F2F", "SHFL", "LDS", "LDSM", "LDTM", "MOVM", "FRND", "IMMA", "HMMA", "CLMAD",
    "DADD", "DMUL", "DFMA", "DSETP", "DSET", "DMNMX", "DMMA",
];

/// Whether the barrier generator gives the row spelled `fs` a write barrier on `arch`, so its result lands at a time no
/// stall can count on (`stall_floors._scoreboarded_writer`): a `GENERATOR_W_ROOTS` root, less the fp64 D-ops where
/// fp64 is fixed-latency, HMMA off `HMMA_S1_ARCHES`, IMMA on `IMMA_FIXED_ARCHES`, R2UR off `R2UR_S1_ARCHES`, and the
/// packed fp16 roots except sm_75's forms without `.F32`.
fn is_generator_scoreboarded(arch: Arch, fs: &str) -> bool {
    let root = root_of(fs);
    if !GENERATOR_W_ROOTS.contains(&root) {
        return false;
    }
    match root {
        "DADD" | "DMUL" | "DFMA" | "DSETP" | "DSET" | "DMNMX" => !is_fixed_fp64_arch(arch),
        "HMMA" => matches!(arch, Arch::Sm75 | Arch::Sm80),
        "IMMA" => arch != Arch::Sm120a,
        "R2UR" => matches!(arch, Arch::Sm75 | Arch::Sm80 | Arch::Sm89),
        "HSET2" | "HSETP2" | "HFMA2" | "HMUL2" | "HADD2" => is_hfp16_late(arch, fs),
        _ => true,
    }
}

/// Whether Rust's decoder runs `inst` with a write barrier: its result lands at a time no stall can count on.
fn is_scoreboarded(inst: &TypedInst) -> bool {
    matches!(inst.latency_class, LatencyClass::Scoreboard | LatencyClass::AsyncScoreboard)
}

/// Whether the row spelled `fs` is one of sm_75's packed fp16 rows that complete in order behind HMMA, so that they
/// neither read at dispatch nor write at a known time (`stall_floors._hfp16_late`): a `HFP16_S1_ROOTS` root without
/// `.F32`.
fn is_hfp16_late(arch: Arch, fs: &str) -> bool {
    arch == Arch::Sm75
        && matches!(root_of(fs), "HSET2" | "HSETP2" | "HFMA2" | "HMUL2" | "HADD2")
        && !fs.split('.').skip(1).any(|m| m == "F32")
}

impl TimingDb {
    pub(crate) fn pipe_str_of(&self, sig: &str) -> Option<String> {
        let sig_n = norm_lop3(sig);
        if let Some(p) = self.pipe_of_raw.get(sig_n) {
            return Some(p.clone());
        }
        let sk = extract_raw_mods_sig_key(sig_n);
        if let Some(p) = self.pipe_of_raw.get(&sk) {
            return Some(p.clone());
        }
        self.pipe_of_raw.get(root_of(sig_n)).cloned()
    }

    pub(crate) fn fp64_inferred_key(&self, sig: &str) -> Option<String> {
        if self.fp64_inferred.is_empty() {
            return None;
        }
        let parts: Vec<&str> = sig.split('.').collect();
        let mut hit_po = None;
        for n in (1..=parts.len()).rev() {
            let c = parts[..n].join(".");
            if self.fp64_inferred.contains_key(&c) {
                return Some(c);
            }
            if self.pipe_of_raw.contains_key(&c) {
                hit_po = Some(c);
                break;
            }
        }
        let root = parts[0];
        if hit_po.as_deref() != Some(sig)
            && parts.iter().skip(1).any(|&m| matches!(m, "F64" | "U64" | "S64"))
            && self.fp64_inferred.keys().any(|x| root_of(x) == root)
        {
            return Some(sig.to_string());
        }
        None
    }

    pub(crate) fn fp64_candidates(&self, sig: &str) -> Vec<String> {
        let Some(k) = self.fp64_inferred_key(sig) else {
            return Vec::new();
        };
        if let Some(v) = self.fp64_inferred.get(&k) {
            return v.clone();
        }
        let r = root_of(&k);
        let mut s = AHashSet::new();
        let mut out = Vec::new();
        for (xk, cs) in &self.fp64_inferred {
            if root_of(xk) == r {
                for c in cs {
                    if s.insert(c.clone()) {
                        out.push(c.clone());
                    }
                }
            }
        }
        out.sort();
        out
    }

    pub(crate) fn pipe_candidates(&self, sig: &str) -> Vec<String> {
        let sig_n = norm_lop3(sig);
        let Some(label) = self.pipe_str_of(sig_n) else {
            return Vec::new();
        };
        let inf = self.fp64_candidates(sig_n);
        if !inf.is_empty() {
            return inf;
        }
        let root_l = self
            .pipe_of_raw
            .get(root_of(sig_n))
            .cloned()
            .unwrap_or_else(|| label.clone());
        if root_l == label {
            vec![label]
        } else {
            let mut v = vec![label, root_l];
            v.sort();
            v.dedup();
            v
        }
    }

    /// True if an earlier fixed reader executes on a dispatch-read pipe (`EARLY_FIXED_PIPES`),
    /// so non-latest WAR overwrites need no fallback 8-cycle cap (`stall_floors.earlier_reader_rows`).
    pub fn is_early_fixed_reader(&self, inst: &TypedInst) -> bool {
        if let Some(p) = self.pipe_str_of(&inst.sig_key) {
            return is_early_pipe_name(&p);
        }
        // Fallback by structural `PipeClass` when pipe_class_floors isn't loaded.
        matches!(
            inst.pipe,
            PipeClass::Alu | PipeClass::Fma | PipeClass::FmaHeavy | PipeClass::Int | PipeClass::Udp | PipeClass::Cbu
        ) && !inst.accesses.iter().any(|a| {
            a.kind == sass_ir::AccessKind::Use && a.flags.contains(AccessFlags::ASYNC_READ)
        })
    }

    /// True if `war_floors` names this reader explicitly (`pipe_str` check override).
    pub fn war_reader_named(&self, reader: &TypedInst) -> bool {
        let sk = norm_lop3(&reader.sig_key);
        let r = root_of(sk);
        self.war_named_readers.contains(sk)
            || self.war_named_readers.contains(&format!("{r}.*"))
    }

    /// Mirror `stall_floors.write_held(arch, writer, barrier)`: the write of the row spelled `pfs` is ordered against a
    /// later access without a stall floor's help. With `with_barrier`, it is when the barrier check demands a wait on
    /// the root's write barrier (`vl_w`). Otherwise the row must be on an early pipe, not one of sm_75's late fp16
    /// rows, and given no write barrier by the generator. The reference goes by the spelling alone, and Rust also asks
    /// the decoder's latency class of the row, so it never holds a write where either side would not. With no row (a
    /// class-equivalence representative) the spelling answers alone, as in the reference.
    pub(crate) fn write_held(&self, pfs: &str, inst: Option<&TypedInst>, with_barrier: bool) -> bool {
        if with_barrier && is_vl_w_root(self.arch, root_of(pfs)) && inst.map_or(true, is_scoreboarded) {
            return true;
        }
        let early = self.pipe_str_of(pfs).is_some_and(|p| is_early_pipe_name(&p));
        early
            && !is_hfp16_late(self.arch, pfs)
            && !is_generator_scoreboarded(self.arch, pfs)
            && !inst.is_some_and(is_scoreboarded)
    }

    /// Mirror `stall_floors.war_read_held(arch, reader, ("R",))` for `dep_class` admission: the reader reads its
    /// operands at dispatch (an early pipe, unless it is one of sm_75's late fp16 rows), or its root is one whose R
    /// sources the barrier check's S4 rule holds until a wait. The reference asks only the R kind, because the
    /// overwriting load writes R, so a source of another kind, such as a UR address offset read at dispatch, does not
    /// stop the class. The reference goes by the root, and Rust marks each late read ASYNC_READ, so an S4 root's R
    /// reads must carry that mark too, and Rust takes the class only where both sides would. With no row (a
    /// class-equivalence representative) the root answers alone, as in the reference.
    pub(crate) fn war_read_held(&self, rfs: &str, reader: Option<&TypedInst>) -> bool {
        let early = self.pipe_str_of(rfs).is_some_and(|p| is_early_pipe_name(&p));
        if early && !is_hfp16_late(self.arch, rfs) {
            return true;
        }
        is_s4_source_hold_root(self.arch, root_of(rfs))
            && reader.map_or(true, |i| {
                i.uses().all(|u| {
                    u.port.is_guard() || u.cell.kind() != RegKind::R || u.flags.contains(AccessFlags::ASYNC_READ)
                })
            })
    }

    /// Hardware WAR elision distance table (`silicon_rules.war_elision`).
    pub fn query_war_elision(&self, reader: &TypedInst, writer: &TypedInst) -> Option<Cycles> {
        let writers = self.war_elision.get(&reader.mnemonic)?;
        // On throttled FP64 architectures a wide conversion can still hold its source
        // past the class distance (verify_barriers.src_hold, law P). Only the reader matters.
        if reader.cover_pipe.is_wide_xu() && !is_fixed_fp64_arch(self.arch) {
            return None;
        }
        writers.get(&writer.mnemonic).copied()
    }

    pub(crate) fn effective_pipe(&self, inst: &TypedInst) -> PipeClass {
        self.pipe_of
            .get(&inst.mnemonic)
            .or_else(|| self.pipe_of.get(&inst.full_sig))
            .copied()
            .unwrap_or(inst.pipe)
    }

    pub(crate) fn class_blind(&self, sig: &str) -> bool {
        let s = norm_lop3(sig);
        self.pipe_sensitive.contains(s)
            || s.split('.').skip(1).any(|m| SENSITIVE_MODS.contains(&m))
    }

    pub(crate) fn class_cycles(&self, pp: &str, cp: &str, kr: &str, crole: &str) -> Option<Cycles> {
        if (kr == "R" || kr == "UR") && cp == "pipe_lsu" {
            let ctx = crole.chars().next();
            if matches!(ctx, Some('A' | 'D')) {
                let k = format!("{pp}>{cp}|{kr}.{}", ctx.unwrap());
                if let Some(&v) = self.pipe_classes_str.get(&k) {
                    return Some(v);
                }
            }
        }
        self.pipe_classes_str.get(&format!("{pp}>{cp}|{kr}")).copied()
    }

    pub(crate) fn pipe_class_value(&self, psk: &str, csk: &str, kr: &str, crole: &str, every: bool) -> Option<Cycles> {
        let pps = self.pipe_candidates(psk);
        let cps = self.pipe_candidates(csk);
        let mut best: Option<Cycles> = None;
        for pp in &pps {
            for cp in &cps {
                match self.class_cycles(pp, cp, kr, crole) {
                    None if every => return None,
                    None => continue,
                    Some(w) => best = Some(best.map_or(w, |b| b.max(w))),
                }
            }
        }
        best
    }

    pub(crate) fn pipe_class_floor(
        &self,
        psk: &str,
        csk: &str,
        kr: &str,
        drole: &str,
        crole: &str,
    ) -> Option<Cycles> {
        let pn = norm_lop3(psk);
        let cn = norm_lop3(csk);
        if self.pipe_sensitive.contains(pn) || self.pipe_sensitive.contains(cn) {
            return None;
        }
        let blind = self.class_blind(pn) || self.class_blind(cn) || later_register(drole);
        let mut wide: Option<Cycles> = None;
        if blind {
            let any_64 = pn.split('.').skip(1).any(|m| WIDE_MODS.contains(&m))
                || cn.split('.').skip(1).any(|m| WIDE_MODS.contains(&m));
            let other_sens = pn
                .split('.')
                .skip(1)
                .chain(cn.split('.').skip(1))
                .any(|m| SENSITIVE_MODS.contains(&m) && !WIDE_MODS.contains(&m));
            if any_64 && !other_sens {
                wide = self.law.wide_bound;
            }
            let rk_base = kr.split('.').next().unwrap_or(kr);
            let pos_sil = self.position_proven(pn, cn, rk_base, drole, crole);
            if wide.is_none() && !pos_sil {
                return None;
            }
        }
        let v = self.pipe_class_value(pn, cn, kr, crole, true)?;
        Some(wide.map_or(v, |w| v.max(w)))
    }

    pub(crate) fn pipe_class_raise(&self, psk: &str, csk: &str, kr: &str, crole: &str) -> Option<Cycles> {
        let pn = norm_lop3(psk);
        let cn = norm_lop3(csk);
        if self.pipe_sensitive.contains(pn) || self.pipe_sensitive.contains(cn) {
            return None;
        }
        let cv = self.pipe_class_value(pn, cn, kr, crole, false);
        let any_64 = pn.split('.').skip(1).any(|m| WIDE_MODS.contains(&m))
            || cn.split('.').skip(1).any(|m| WIDE_MODS.contains(&m));
        let other_sens = pn
            .split('.')
            .skip(1)
            .chain(cn.split('.').skip(1))
            .any(|m| SENSITIVE_MODS.contains(&m) && !WIDE_MODS.contains(&m));
        let wb = if any_64 && !other_sens {
            self.law.wide_bound
        } else {
            None
        };
        match (cv, wb) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    pub(crate) fn proven_position_bound(
        &self,
        pp: &str,
        cp: &str,
        psk: &str,
        csk: &str,
        kr: &str,
        drole: &str,
        crole: &str,
    ) -> Option<Cycles> {
        let mut best: Option<Cycles> = None;
        for pf in &self.pos_floors {
            if !pf.silicon || pf.kind != kr || pf.drole == "*" || pf.crole == "*" {
                continue;
            }
            if !role_matches(&pf.drole, drole) || !role_matches(&pf.crole, crole) {
                continue;
            }
            let by_c = pf.cfs == csk
                && self.pipe_of_raw.get(root_of(&pf.pfs)).map(String::as_str) == Some(pp);
            let by_p = pf.pfs == psk
                && self.pipe_of_raw.get(root_of(&pf.cfs)).map(String::as_str) == Some(cp);
            if by_c || by_p {
                best = Some(best.map_or(pf.cycles, |b| b.max(pf.cycles)));
            }
        }
        best
    }

    pub(crate) fn pipe_class_bound(
        &self,
        psk: &str,
        csk: &str,
        kr: &str,
        drole: &str,
        crole: &str,
    ) -> Option<Cycles> {
        let pn = norm_lop3(psk);
        let cn = norm_lop3(csk);
        let pps = self.pipe_candidates(pn);
        let cps = self.pipe_candidates(cn);
        let mut best: Option<Cycles> = None;
        let has_crossings = matches!(self.arch, Arch::Sm100a | Arch::Sm103a) && kr == "R";
        if has_crossings {
            for pp in &pps {
                for cp in &cps {
                    let is_bound_cross = matches!(
                        (pp.as_str(), cp.as_str()),
                        ("pipe_alu", "pipe_fma")
                            | ("pipe_alu", "pipe_fmaheavy")
                            | ("pipe_fma", "pipe_alu")
                            | ("pipe_fmaheavy", "pipe_alu")
                    );
                    if !is_bound_cross {
                        continue;
                    }
                    if let Some(mut v) = self.class_cycles(pp, cp, kr, crole) {
                        if let Some(pv) = self.proven_position_bound(pp, cp, pn, cn, kr, drole, crole) {
                            if pv < v {
                                v = pv;
                            }
                        }
                        best = Some(best.map_or(v, |b| b.max(v)));
                    }
                }
            }
        }
        if self.fp64_inferred_key(pn).is_some() || self.fp64_inferred_key(cn).is_some() {
            for pp in &pps {
                for cp in &cps {
                    if let Some(v) = self.class_cycles(pp, cp, kr, crole) {
                        best = Some(best.map_or(v, |b| b.max(v)));
                    }
                }
            }
        }
        best
    }

    pub(crate) fn pipe_pooled(&self, bundle: &MinedBundle, psk: &str, pfs: &str, csk: &str, kr: &str, prod_inst: Option<&TypedInst>) -> bool {
        if bundle.pipe_pooled.is_empty() || !self.write_held(pfs, prod_inst, false) {
            return false;
        }
        let pn = norm_lop3(psk);
        let cn = norm_lop3(csk);
        let pps = self.pipe_candidates(pn);
        let cps = self.pipe_candidates(cn);
        if pps.is_empty() || cps.is_empty() {
            return false;
        }
        let kb = kr.split('.').next().unwrap_or(kr);
        let proot = root_of(pn);
        for pp in &pps {
            for cp in &cps {
                if !bundle.pipe_pooled.contains(&format!("{proot}|{pp}|{cp}|{kb}")) {
                    return false;
                }
            }
        }
        true
    }

    pub(crate) fn pair_ceiling(&self, cls: DepKind, pfs: &str, cfs: &str, kind: &str, mode: TimingMode) -> Option<Cycles> {
        let key = match cls {
            DepKind::Raw => format!("{pfs}|{cfs}|{kind}"),
            DepKind::Waw | DepKind::War => format!("{pfs}|{cfs}"),
        };
        let tbl = match (cls, mode) {
            (DepKind::Raw, _) => &self.pair_ceilings_raw_safe,
            (DepKind::Waw, _) => &self.pair_ceilings_waw_safe,
            (DepKind::War, _) => &self.pair_ceilings_war_safe,
        };
        tbl.get(&key).copied()
    }

    pub(crate) fn position_proven(&self, psk: &str, csk: &str, kind: &str, drole: &str, crole: &str) -> bool {
        let pn = norm_lop3(psk);
        let cn = norm_lop3(csk);
        let mut any_hit = false;
        for pf in &self.pos_floors {
            if pf.pfs == pn
                && pf.cfs == cn
                && pf.kind == kind
                && role_matches(&pf.drole, drole)
                && role_matches(&pf.crole, crole)
            {
                any_hit = true;
                if !pf.silicon {
                    return false;
                }
            }
        }
        any_hit
    }

    pub(crate) fn position_floor(
        &self,
        psk: &str,
        csk: &str,
        kind: &str,
        drole: Option<&str>,
        crole: Option<&str>,
    ) -> Option<Cycles> {
        let pn = norm_lop3(psk);
        let cn = norm_lop3(csk);
        let mut pair_recs = Vec::new();
        for pf in &self.pos_floors {
            if pf.pfs == pn && pf.cfs == cn && pf.kind == kind {
                pair_recs.push(pf);
            }
        }
        let (Some(dr), Some(cr)) = (drole, crole) else {
            return pair_recs.iter().map(|r| r.cycles).max();
        };
        let family_ok = cr == "*" || cr.starts_with('D') || cr.starts_with('?');
        let fam_max = if family_ok {
            self.pos_family_floors
                .iter()
                .filter(|f| {
                    f.pfs == pn && f.kind == kind && role_matches(&f.drole, dr) && role_matches(&f.crole, cr)
                })
                .map(|f| f.cycles)
                .max()
        } else {
            None
        };
        if pair_recs.is_empty() {
            return fam_max;
        }
        let hit_max = pair_recs
            .iter()
            .filter(|r| role_matches(&r.drole, dr) && role_matches(&r.crole, cr))
            .map(|r| r.cycles)
            .max();
        if let Some(hm) = hit_max {
            return Some(hm);
        }
        let pair_max = pair_recs.iter().map(|r| r.cycles).max();
        match (pair_max, fam_max) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// (the pair's `raw_floors` row raised by its class floor, the row's fuzz floor, whether the row's consumer is a
    /// proxy). The row counts whatever its `records` say: a census-only row (`"records": []`) is a floor too.
    pub(crate) fn raw_pair_floor(&self, psk: &str, csk: &str, kind: &str) -> (Option<Cycles>, Option<Cycles>, bool) {
        let pn = norm_lop3(psk);
        let cn = norm_lop3(csk);
        let k = if kind == "R" {
            format!("{pn}|{cn}")
        } else {
            format!("{pn}|{cn}|{kind}")
        };
        let pair_v = self.raw_pair_floors.get(&k).copied();
        let fuzz_v = self.raw_pair_fuzz.get(&k).copied();
        let proxy = self.raw_pair_proxy.contains(&k);
        let cls_v = self.class_raw_floor(pn, cn, kind);
        let base = match (pair_v, cls_v) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        (base, fuzz_v, proxy)
    }

    pub(crate) fn class_raw_floor(&self, psk: &str, csk: &str, kind: &str) -> Option<Cycles> {
        let pr = root_of(psk);
        let cr = root_of(csk);
        let mut best: Option<Cycles> = None;
        for rule in &self.raw_class_rules {
            if !rule.kinds.contains(kind) || !rule.producers.contains(pr) {
                continue;
            }
            let v = if !rule.consumers.is_empty() {
                if rule.consumers.contains(cr) {
                    rule.cycles
                } else {
                    None
                }
            } else {
                let cp_name = self.pipe_str_of(csk);
                let mut mv = cp_name
                    .as_deref()
                    .and_then(|p| rule.consumer_pipe_strs.get(p).copied());
                for c in self.fp64_candidates(csk) {
                    if let Some(&w) = rule.consumer_pipe_strs.get(&c) {
                        mv = Some(mv.map_or(w, |prev| prev.max(w)));
                    }
                }
                mv
            };
            if let Some(val) = v {
                best = Some(best.map_or(val, |b| b.max(val)));
            }
        }
        best
    }

    pub(crate) fn raw_prod_floor(&self, pfs: &str, kind: &str, csk: &str) -> Option<Cycles> {
        let mut rows: Vec<&RawProdEntry> = Vec::new();
        if let Some(r) = self.raw_prod_floors.get(pfs) {
            rows.push(r);
        }
        if let Some(mc) = mma_form_class(pfs) {
            if let Some(r) = self
                .raw_prod_floors
                .get(&mc)
                .or_else(|| self.raw_prod_floors.get("MMA:?"))
            {
                rows.push(r);
            }
        }
        let mut best: Option<Cycles> = None;
        for e in rows {
            if !e.kinds.is_empty() && !e.kinds.contains(kind) {
                continue;
            }
            if !e.consumer_pipes.is_empty() {
                if let Some(cp) = self.pipe_str_of(csk) {
                    let any_fp64 = self.fp64_candidates(csk).iter().any(|c| e.consumer_pipes.contains(c));
                    if !e.consumer_pipes.contains(&cp) && !any_fp64 {
                        continue;
                    }
                }
            }
            // T18: match `silicon_rules._prod_value`: `consumer_pipe_cycles` overrides `cycles` for known
            // single-pipe non-ambiguous consumers, while unknown/FP64-ambiguous consumers take the row max.
            let v = if e.consumer_pipe_cycles.is_empty() {
                e.cycles
            } else {
                let candidates = self.pipe_candidates(csk);
                let is_ambig_fp64 = self.fp64_inferred.contains_key(csk);
                if candidates.len() != 1 || is_ambig_fp64 {
                    e.cycles
                        .into_iter()
                        .chain(e.consumer_pipe_cycles.values().copied())
                        .max()
                } else {
                    e.consumer_pipe_cycles.get(&candidates[0]).copied().or(e.cycles)
                }
            };
            if let Some(val) = v {
                best = Some(best.map_or(val, |b| b.max(val)));
            }
        }
        best
    }

    pub(crate) fn dep_row(&self, cls: DepKind, first: &str, writer: &str, kind: &str, wild: bool) -> Option<&DepRule> {
        let tbl = match cls {
            DepKind::War => &self.war_rules_map,
            DepKind::Waw => &self.waw_rules_map,
            DepKind::Raw => return None,
        };
        let fn_ = norm_lop3(first);
        let wn_ = norm_lop3(writer);
        let fr = root_of(fn_);
        let mut keys = vec![format!("{fn_}|{wn_}"), format!("{fr}.*|{wn_}")];
        if wild {
            keys.push(format!("{fn_}|*"));
            keys.push(format!("{fr}.*|*"));
        }
        for k in keys {
            if let Some(e) = tbl.get(&k) {
                if e.kinds.is_empty() || e.kinds.contains(kind) {
                    return Some(e);
                }
            }
        }
        None
    }

    pub(crate) fn dep_law(&self, cls: DepKind, first: &str, writer: &str, kind: &str, covered: bool) -> Option<Cycles> {
        let e = if cls == DepKind::Waw && WARP_MMA_ROOTS.contains(&root_of(writer)) {
            let direct = self.dep_row(cls, first, writer, kind, false);
            if direct.is_some() {
                direct
            } else {
                let w = self.dep_row(cls, first, writer, kind, true);
                w.filter(|r| r.mma_overwriters)
            }
        } else {
            self.dep_row(cls, first, writer, kind, true)
        }?;
        if covered && !e.bind_covered {
            return None;
        }
        Some(e.cycles)
    }

    /// The scoreboard law of a barrier-free producer's fixed RAW chain, as floor_queries' raw chain asks it: the
    /// D-op and DSETP laws name no destination, so a row of positions gives its highest (dop_raw_floor,
    /// dsetp_pred_floor), and the IMMA law names the destination and takes its barrier-free values whatever the
    /// window (imma_raw_floor).
    pub(crate) fn chain_sb_raw(&self, pfs: &str, kind: &str, kr: &str, cfs: &str, drole: &str) -> Option<Cycles> {
        if root_of(pfs) == "IMMA" {
            self.query_sb_raw_check(pfs, kind, kr, cfs, drole, true)
        } else {
            self.query_sb_raw_check(pfs, kind, kr, cfs, "", false)
        }
    }

    /// Parity with `stall_laws.sb_raw_law` + `barrier_rules.sb_consumer_class` (T3).
    pub(crate) fn query_sb_raw_check(
        &self,
        pfs: &str,
        kind: &str,
        kr: &str,
        cfs: &str,
        drole: &str,
        barrier_free: bool,
    ) -> Option<Cycles> {
        let proot = root_of(pfs);
        let croot = root_of(cfs);
        let pc = if proot == "DSETP" && kind == "P" {
            "DSETP"
        } else if DOP_RAW_PRODUCERS.contains(&proot) && kind == "R" {
            "DOP"
        } else if proot == "IMMA" && kind == "R" {
            "IMMA"
        } else {
            return None;
        };
        let table = self.sb_raw_floors.get(pc)?;
        let cpipe = self.pipe_str_of(cfs);
        let cc: Option<&'static str> = if pc == "IMMA" {
            Some(if croot == "IMMA" { "imma" } else { "other" })
        } else if pc == "DSETP" && kr == "P.G" {
            Some("guard")
        } else if SB_FP64_CONSUMERS.contains(&croot) {
            Some("fp64")
        } else if pc == "DSETP" && SB_PRED_SOURCES.contains(&croot) {
            Some("pred")
        } else if matches!(
            cpipe.as_deref(),
            Some("pipe_alu" | "pipe_fma" | "pipe_fmaheavy")
        ) {
            Some("alu")
        } else if pc == "DOP" && SB_CONV_CONSUMERS.contains(&croot) {
            Some("conv")
        } else if pc == "DOP" && cpipe.as_deref() == Some("pipe_xu") {
            Some("xu")
        } else {
            None
        };

        // stall_laws._sb_law_value: the destination's own value, else the row's highest. A plain number is
        // parsed as {"*": n}, whose highest is n.
        let val_of =
            |m: &AHashMap<String, Cycles>| -> Option<Cycles> { m.get(drole).copied().or_else(|| m.values().copied().max()) };
        let row_max = table
            .iter()
            .filter(|(k, _)| !k.ends_with("_barrier_free"))
            .filter_map(|(_, m)| val_of(m))
            .max();
        let mut v = cc
            .and_then(|c| table.get(c))
            .and_then(val_of)
            .or(row_max)?;
        if barrier_free {
            if let Some(c) = cc {
                let bfk = format!("{c}_barrier_free");
                if let Some(bf_val) = table.get(&bfk).and_then(val_of) {
                    v = v.max(bf_val);
                }
            } else {
                // Unknown consumer class: row max including `_barrier_free` entries.
                let bf_max = table
                    .iter()
                    .filter(|(k, _)| k.ends_with("_barrier_free"))
                    .filter_map(|(_, m)| val_of(m))
                    .max();
                if let Some(bm) = bf_max {
                    v = v.max(bm);
                }
            }
        }
        Some(v)
    }

    /// Max tracking horizon for `prod` if it has any issue-floor rule (`L19`).
    pub fn issue_floor_spec_max(&self, prod: &TypedInst) -> Option<Cycles> {
        let spec = self
            .issue_floors
            .get(&prod.full_sig)
            .or_else(|| self.issue_floors.get(&prod.sig_key))
            .or_else(|| self.issue_floors.get(&prod.mnemonic))?;
        let horizon = spec.max_floor.max(spec.brk_floor).max(spec.default_floor);
        let max_consumer = spec.by_consumer.values().copied().max().unwrap_or(0);
        let effective = horizon.max(max_consumer);
        if effective == 0 {
            None
        } else {
            Some(effective)
        }
    }

    /// Producer issue-floor cadence (`BAR`, `MUFU*`, `D97` flow breaks).
    pub fn query_issue_floor(
        &self,
        prod: &TypedInst,
        cons: &TypedInst,
        flow_break: bool,
    ) -> Option<(Cycles, Cycles)> {
        let spec = self
            .issue_floors
            .get(&prod.full_sig)
            .or_else(|| self.issue_floors.get(&prod.sig_key))
            .or_else(|| self.issue_floors.get(&prod.mnemonic))?;
        let req = if flow_break {
            spec.brk_floor
        } else if let Some(&v) = spec.by_consumer.get(&cons.mnemonic) {
            v
        } else if spec.exempt.contains(&cons.mnemonic)
            || (!spec.exempt_pipes.is_empty()
                && self
                    .pipe_str_of(&cons.mnemonic)
                    .is_some_and(|cp| spec.exempt_pipes.contains(&cp)))
        {
            0
        } else {
            spec.default_floor
        };
        if req == 0 {
            None
        } else {
            Some((req, spec.max_floor))
        }
    }

    /// True if producer's hardware interlock makes saturated stalling safe (spv-04: currently empty).
    #[inline]
    pub fn sat_interlocked(&self, prod: &TypedInst, _cons: &TypedInst) -> bool {
        self.sat_interlocked_roots.contains(&prod.mnemonic)
    }

    /// True when `root` is a warp-MMA root with no evidenced interlock (`stall_rows.unheld_mma_roots`).
    #[inline]
    pub(crate) fn is_unheld_mma_root(&self, root: &str) -> bool {
        LAW_MMA_ROOTS.contains(&root) && !self.sat_interlocked_roots.contains(root)
    }

    /// Largest law cycles across any law table on `self.arch` for `root`, else 0 (`law_windows._arch_max_law`).
    pub fn arch_max_law(&self, root: &str) -> Cycles {
        let mut m = self.arch_max_law_by_root.get(root).copied().unwrap_or(0);
        if MMA_CLASS_ROOTS.contains(&root) {
            m = m.max(self.arch_max_mma_prod_floor);
        }
        if DOP_RAW_PRODUCERS.contains(&root) {
            m = m.max(self.arch_max_dop_sb_floor);
        }
        m
    }

    /// True if `inst` opens a RAW/WAW law window (`law_windows.law_producer_rows`).
    pub fn is_law_window_producer(&self, inst: &TypedInst) -> bool {
        inst.flags.contains(InstFlags::SB_RAW_LAW)
            || inst.flags.contains(InstFlags::SB_WAW_LAW)
            || self.is_unheld_mma_root(&inst.mnemonic)
            || (self.arch == Arch::Sm120a && matches!(inst.mnemonic.as_str(), "HMMA" | "IMMA" | "QMMA"))
    }

    /// Largest law an open window from `prod` may carry over any register it writes and any consumer class, or None
    /// (`law_windows._law_bound`).
    pub fn opaque_law_bound(&self, prod: &TypedInst) -> Option<Cycles> {
        let root = prod.mnemonic.as_str();
        let sb_raw = prod.flags.contains(InstFlags::SB_RAW_LAW);
        let sb_waw = prod.flags.contains(InstFlags::SB_WAW_LAW);
        let sat = self.is_unheld_mma_root(root);
        let mut best: Cycles = 0;

        for def in prod.defs() {
            let rk = def.cell.kind();
            if !matches!(rk, RegKind::R | RegKind::UR | RegKind::P | RegKind::UP) {
                continue;
            }
            let kd = rk.as_str();
            let drole = def.role_tag();
            if sb_raw {
                let p_kinds = [format!("{kd}.G"), format!("{kd}.D")];
                let krs: &[&str] = if matches!(rk, RegKind::P | RegKind::UP) {
                    &[p_kinds[0].as_str(), p_kinds[1].as_str()]
                } else {
                    &[kd]
                };
                for cs in ["", prod.full_sig.as_str()] {
                    for &kr in krs {
                        for bf in [false, true] {
                            if let Some(v) =
                                self.query_sb_raw_check(&prod.full_sig, kd, kr, cs, &drole, bf)
                            {
                                best = best.max(v);
                            }
                        }
                    }
                }
            }
            if sat {
                for cs in ["IADD3", "STS.64", "MOV", prod.sig_key.as_str()] {
                    if let (Some(v), _, _) = self.raw_pair_floor(&prod.sig_key, cs, kd) {
                        best = best.max(v);
                    }
                    if let Some(v) = self.raw_prod_floor(&prod.full_sig, kd, cs) {
                        best = best.max(v);
                    }
                    if let Some(v) = self.dep_law(DepKind::Waw, &prod.sig_key, cs, kd, false) {
                        best = best.max(v);
                    }
                }
            }
            if sb_waw {
                if let Some(v) = self
                    .dep_row(DepKind::Waw, &prod.sig_key, "MOV", kd, true)
                    .filter(|e| e.bind_scoreboarded)
                    .map(|e| e.cycles)
                {
                    best = best.max(v);
                }
            }
            if self.arch == Arch::Sm120a && rk == RegKind::R {
                if let Some(v) = Self::mma_acc_contract(&prod.full_sig) {
                    best = best.max(v);
                }
            }
        }

        best = best.max(self.arch_max_law(root));
        (best > 0).then_some(best)
    }
}
