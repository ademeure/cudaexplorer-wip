//! Timing-law (`law.json`) parsing and hardware-law query evaluation.

use ahash::{AHashMap, AHashSet};
use sass_ir::{AccessFlags, Arch, InstFlags, LatencyClass, PipeClass, PortId, RegKind, TypedInst};
use serde_json::Value;

use crate::guard::role_matches;
use crate::{
    cell_producer_class, cycles_of, lsu_reader_route, pair_key, refuse, whole,
    Cycles, DepKind, TimingDb, BANK_READ_CONSUMERS, CANONICAL_PRED_GUARD_READERS, DOPS_C,
    DSTORES, EARLY_FIXED_PIPES, LAW_MMA_ROOTS, U2V_PRODUCERS,
    WIDE_MODS,
};

/// The rule `fixed_override_raw_route` names when a reader's units come from Python's pipe catalog alone, so
/// either of an override's routes may be Python's: the larger of the two, a bound that no law class floor lowers
/// (Python's classes are keyed by one route's value) and that never lowers Hardware or answers alone.
const FIXED_ROUTE_BOUND: &str = "fixed_route_bound";

#[derive(Debug, Clone)]
pub(crate) struct LawPairEntry {
    pub value: Cycles,
    pub measured: bool,
    pub has_roles: bool,
    pub roles: AHashSet<String>,
    pub by_role: AHashMap<String, (Cycles, bool)>,
    pub pdest: AHashSet<String>,
    pub prod_spellings: Vec<String>,
    pub cons_spellings: Vec<String>,
}

/// A pair table's `_key` as `resolve._pair_candidates` reads it: the modifiers its producer and consumer key parts
/// keep, and the producer modifiers that key a half pair by the producer's result word. A table with no `_key`
/// keeps none.
#[derive(Debug, Clone, Default)]
pub(crate) struct PairKeyMods {
    pub producer: Vec<String>,
    pub consumer: Vec<String>,
    pub wide: Vec<String>,
}

fn parse_pair_key(table: Option<&Value>) -> PairKeyMods {
    let key = table.and_then(|t| t.get("_key"));
    let mods = |name: &str| -> Vec<String> {
        key.and_then(|k| k.get(name))
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect())
            .unwrap_or_default()
    };
    PairKeyMods {
        producer: mods("producer_mods"),
        consumer: mods("consumer_mods"),
        wide: mods("wide_mods"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HwLawAnswer {
    /// Silicon CONFIRMED/measured value: may lower (when pair is mined, >= sil_min) or raise.
    Measured(Cycles),
    /// Inferred bound (class_b_bound / wide_bound / unprobed spelling or to_umov): may ONLY raise.
    RaiseOnly(Cycles),
}

#[derive(Debug, Clone)]
pub(crate) struct LawPipeRule {
    pub forms: Vec<String>,
    pub units: Vec<String>,
    /// Python's `resolve` counts the units a measured pipe only when their status is CONFIRMED or measured: the
    /// rule's `units_status`, else its own `status`, else the `pipe_map` section's `_prov` status.
    pub units_measured: bool,
    /// `measured_forms`: None when the rule has none, else each listed form and whether its evidence is
    /// measured (every form of a plain list is). `resolve._forms_cap` caps an unlisted form's units to a bound.
    pub measured_forms: Option<Vec<(String, bool)>>,
    /// `measured_forms._exact`: only the exact spellings listed were timed.
    pub measured_forms_exact: bool,
    /// `raw_bound_forms`: spellings whose class latency is a raise-only bound (never lowers).
    pub raw_bound_forms: Vec<String>,
}

fn is_measured_status(s: Option<&str>) -> bool {
    matches!(s, Some("CONFIRMED" | "measured"))
}

fn json_truthy(x: &Value) -> bool {
    match x {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Null => false,
    }
}

/// Form cap specification matching `resolve._forms_cap` (list, object with `_exact`, or object).
#[derive(Debug, Clone, Default)]
pub(crate) struct FormsCapSpec {
    pub exact: bool,
    pub forms: Vec<(String, bool)>,
}

impl FormsCapSpec {
    pub fn is_measured(&self, full_sig: &str) -> bool {
        if self.exact {
            return self.forms.iter().any(|(f, m)| f == full_sig && *m);
        }
        let mut parts = full_sig.split('.');
        let root = parts.next().unwrap_or(full_sig);
        let mods: Vec<&str> = parts.collect();
        let hits: Vec<&(String, bool)> = self
            .forms
            .iter()
            .filter(|(f, _)| law_form_match(f, root, &mods))
            .collect();
        let specificity = |f: &str| (!f.ends_with('*'), f.split('.').count());
        let Some(top) = hits.iter().map(|(f, _)| specificity(f)).max() else {
            return false;
        };
        hits.iter().filter(|(f, _)| specificity(f) == top).all(|(_, m)| *m)
    }
}

fn parse_forms_cap(v: &Value) -> Option<FormsCapSpec> {
    match v {
        Value::Array(arr) => Some(FormsCapSpec {
            exact: false,
            forms: arr
                .iter()
                .filter_map(|x| x.as_str().map(|s| (s.to_string(), true)))
                .collect(),
        }),
        Value::Object(obj) => {
            let exact = obj.get("_exact").is_some_and(json_truthy);
            let forms = obj
                .iter()
                .filter(|(k, _)| !k.starts_with('_'))
                .map(|(k, st)| (k.clone(), is_measured_status(st.as_str())))
                .collect();
            Some(FormsCapSpec { exact, forms })
        }
        _ => None,
    }
}

const NO_DEST_ROOTS: &[&str] = &[
    "WARPSYNC", "BRX", "BRXU", "JMX", "JMP", "RET", "CALL", "BAR", "BRA", "EXIT", "KILL", "BREAK",
    "BSYNC", "BSSY", "NANOSLEEP", "YIELD", "ST", "STG", "STS", "STL", "RED", "REDG", "CCTL",
    "MEMBAR", "DEPBAR", "NOP",
];

fn implicit_reg_base(cell: sass_ir::CellId) -> Option<(bool, u8)> {
    match cell {
        sass_ir::CellId::Reg(n) => Some((false, n)),
        sass_ir::CellId::UReg(n) => Some((true, n)),
        _ => None,
    }
}

/// Compute all Python-faithful source roles `(ctx, slot, off)` for `use_` on `cons`,
/// mirroring `timing/resolve.py::_roles` and `src_roles`.
fn python_src_roles_for_use(cons: &TypedInst, use_: &sass_ir::Access) -> Vec<(char, u8, u8)> {
    let fallback = || -> Vec<(char, u8, u8)> {
        let (ctx, op, word) = match use_.port {
            PortId::Src { op, word } => ('D', op, word),
            PortId::Addr { op, word } => ('A', op, word),
            PortId::Desc { op, word } => ('X', op, word),
            PortId::Guard => ('G', 0, 0),
            PortId::Dst { op, word } => ('d', op, word),
            PortId::Implicit(word) => ('?', 0, word),
            PortId::PredMask { .. } => ('?', 0, 0),
        };
        vec![(ctx, op, word)]
    };
    if use_.port.is_guard() {
        return vec![('G', 0, 0)];
    }
    let root = cons.mnemonic.as_str();
    let mut dst_w0: Vec<(u8, sass_ir::CellId)> = Vec::new();
    let readwrite_root = matches!(
        root,
        "TEX" | "TLD" | "TLD4" | "TMML" | "TXD" | "TXQ"
            | "SYNCS" | "USYNCS"
            | "HGMMA" | "QGMMA" | "IGMMA" | "BGMMA"
    );
    if !NO_DEST_ROOTS.contains(&root) && !readwrite_root {
        for d in cons.defs() {
            if let PortId::Dst { op, word: 0 } = d.port {
                if !dst_w0.iter().any(|&(o, _)| o == op) {
                    dst_w0.push((op, d.cell));
                }
            }
        }
        dst_w0.sort_by_key(|&(op, _)| op);
    }
    let first_demoted = dst_w0.iter().find_map(|&(op, cell)| {
        (op >= 1 && cons.uses().any(|u| !u.port.is_guard() && u.cell == cell)).then_some(op)
    });
    let mut named_srcs: Vec<(char, u8, sass_ir::CellId)> = Vec::new();
    let shift = if let Some(k0) = first_demoted {
        let max_d = dst_w0.last().map_or(k0, |&(op, _)| op);
        for &(op, cell) in &dst_w0 {
            if op >= k0 {
                named_srcs.push(('D', op - k0, cell));
            }
        }
        max_d.saturating_sub(k0).saturating_add(1)
    } else {
        0
    };
    for u in cons.uses() {
        if u.port.is_guard() {
            continue;
        }
        let entry = match u.port {
            PortId::Src { op, word: 0 } => Some(('D', op.saturating_add(shift), u.cell)),
            PortId::Addr { op, word: 0 } => Some(('A', op.saturating_add(shift), u.cell)),
            PortId::Desc { op, word: 0 } => Some(('X', op.saturating_add(shift), u.cell)),
            _ => None,
        };
        if let Some(e) = entry {
            if !named_srcs.contains(&e) {
                named_srcs.push(e);
            }
        }
    }

    let exact: Vec<(char, u8, u8)> = named_srcs
        .iter()
        .filter(|&&(_, _, c)| c == use_.cell)
        .map(|&(ctx, slot, _)| (ctx, slot, 0))
        .collect();
    if !exact.is_empty() {
        return exact;
    }
    if let Some((want_u, reg_num)) = implicit_reg_base(use_.cell) {
        let best_base = named_srcs
            .iter()
            .filter_map(|&(_, _, c)| {
                let (is_u, base_num) = implicit_reg_base(c)?;
                if is_u == want_u && reg_num > base_num && reg_num - base_num <= 7 {
                    Some((reg_num - base_num, c))
                } else {
                    None
                }
            })
            .min_by_key(|&(d, _)| d);
        if let Some((off, base_cell)) = best_base {
            return named_srcs
                .iter()
                .filter(|&&(_, _, c)| c == base_cell)
                .map(|&(ctx, slot, _)| (ctx, slot, off))
                .collect();
        }
    }
    fallback()
}

#[derive(Debug, Clone)]
pub(crate) struct FixedOverrideEntry {
    pub key: String,
    pub lat: Option<(Cycles, bool)>,
    pub latx: Option<(Cycles, bool)>,
    pub latf: Option<(Cycles, bool)>,
    /// The entry names `latf`, even as an unknown. `resolve` then routes a far read through `raw_far`, which
    /// answers nothing without a value, where an entry with no `latf` lets the far read take `latx`.
    pub latf_present: bool,
    /// The entry itself is a known unknown (a `status` of "unknown" and no `value`), which
    /// `resolve._scan_kv` picks over the other spellings of equal specificity.
    pub known_unknown: bool,
    pub dest: Option<String>,
    pub raw_max: Option<Cycles>,
    pub steered: bool,
}

/// `resolve._forms_cap` as a yes or no: are `root.mods`'s units measured under a rule's `measured_forms`?
fn forms_measured(rule: &LawPipeRule, root: &str, mods: &[&str]) -> bool {
    let Some(forms) = rule.measured_forms.as_ref() else {
        return true;
    };
    if rule.measured_forms_exact {
        let spelled = std::iter::once(root).chain(mods.iter().copied()).collect::<Vec<_>>().join(".");
        return forms.iter().any(|(f, m)| *f == spelled && *m);
    }
    let hits: Vec<&(String, bool)> = forms.iter().filter(|(f, _)| law_form_match(f, root, mods)).collect();
    let specificity = |f: &str| (!f.ends_with('*'), f.split('.').count());
    let Some(top) = hits.iter().map(|(f, _)| specificity(f)).max() else {
        return false; // an unlisted form, or an empty list: none measured
    };
    // equally specific entries: the weaker evidence holds
    hits.iter().filter(|(f, _)| specificity(f) == top).all(|(_, m)| *m)
}

#[derive(Debug, Clone, Default)]
pub(crate) struct LawTensorLanding {
    pub present: bool,
    pub d_lo: Option<Cycles>,
    pub d_hi: Option<Cycles>,
    pub imma_lo: Option<Cycles>,
    pub imma_hi: Option<Cycles>,
    pub f16_d: Option<Cycles>,
    pub measured_forms: Vec<String>,
    /// Exact spelling -> `(d_lo_override, d_hi_override)` when `status` is set on the form row.
    pub forms: AHashMap<String, (Option<Cycles>, Option<Cycles>)>,
}

#[derive(Debug, Clone)]
pub(crate) struct LawArchData {
    pub has_law_entry: bool,
    pub value1_at_y1: bool,
    pub same_domain: Cycles,
    pub cross_domain: Cycles,
    pub forward_measured: bool,
    pub class_b_bound: Cycles,
    pub wide_bound: Option<Cycles>,
    pub to_xu_val: Option<Cycles>,
    pub to_dmma_val: Option<Cycles>,
    pub xu_consumers: AHashSet<String>,
    pub xu_producers: AHashSet<String>,
    pub lsu_pairs: AHashMap<String, LawPairEntry>,
    pub half_pairs: AHashMap<String, LawPairEntry>,
    pub half_pair_key: PairKeyMods,
    pub class_b_pairs: AHashMap<String, LawPairEntry>,
    pub alu_roots: AHashSet<String>,
    pub fma_roots: AHashSet<String>,
    pub class_b_roots: AHashSet<String>,
    pub lsu_cells: AHashMap<(String, String), Cycles>,
    pub fixed_override_roots: AHashSet<String>,
    pub fixed_override_refused: AHashSet<String>,
    pub steered_class_b_supported: bool,
    pub pred_guard: Cycles,
    pub pred_guard64: Option<Cycles>,
    pub pred_data: Cycles,
    pub pred_data64: Option<Cycles>,
    pub pred_guard_readers: AHashSet<String>,
    pub pred_measured_prods: AHashSet<String>,
    /// `predicate.data_pairs`: consumer form -> (after a 32-bit producer, after a 64-bit one, its status admits it).
    pub pred_data_pairs: AHashMap<String, (Option<Cycles>, Option<Cycles>, bool)>,
    /// `predicate.data_producer_pairs`: "producer|consumer" -> (cycles, its status admits it).
    pub pred_data_prod_pairs: AHashMap<String, (Cycles, bool)>,
    pub upred_guard: Cycles,
    pub upred_bra: Cycles,
    pub upred_data: Cycles,
    pub upred_chain: Cycles,
    pub upred_voteu_data: Option<Cycles>,
    pub upred_voteu_bra: Option<Cycles>,
    pub upred_voteu_guard: Option<Cycles>,
    pub upred_voteu_chain: Option<Cycles>,
    pub upred_measured_prods: AHashSet<String>,
    pub upred_data_cons: AHashSet<String>,
    pub upred_guard_cons: AHashSet<String>,
    pub upred_chain_cons: AHashSet<String>,
    pub r2ur_lat: Cycles,
    pub uniform_to_u: Option<Cycles>,
    pub uniform_to_v: Option<Cycles>,
    pub uniform_to_u_entry: Option<(Cycles, bool)>,
    pub uniform_to_v_entry: Option<(Cycles, bool)>,
    pub uniform_to_f_entry: Option<(Cycles, bool)>,
    pub uniform_to_u_measured: Option<Cycles>,
    pub uniform_to_v_measured: Option<Cycles>,
    pub uniform_to_f_measured: Option<Cycles>,
    pub uniform_far_consumers: AHashSet<String>,
    pub uniform_far_producers: Vec<String>,
    pub uniform_raw_prods_u: Option<FormsCapSpec>,
    pub uniform_raw_prods_v: Option<FormsCapSpec>,
    pub uniform_raw_prods_f: Option<FormsCapSpec>,
    pub fixed_overrides: Vec<FixedOverrideEntry>,
    pub fixed_override_waw: AHashMap<String, (Option<Cycles>, Option<Cycles>, Option<Cycles>, bool)>,
    pub fixed_override_raw_max: AHashMap<String, Cycles>,
    pub pipe_map_rules: Vec<LawPipeRule>,
    pub donor_pipe_map_rules: Vec<LawPipeRule>,
    pub donor_unchanged: AHashSet<String>,
    pub donor_shared_forms: AHashMap<String, AHashSet<String>>,
    pub donor_diverged_units: AHashSet<String>,
    pub tensor: LawTensorLanding,
    pub to_umov_val: Option<Cycles>,
    pub to_umov_prods: AHashSet<String>,
    pub to_umov_cons: AHashSet<String>,
    pub to_umov_timed_words: AHashMap<String, Vec<u8>>,
    pub tryalloc_uniform_contract: Option<Cycles>,
    pub tryalloc_to_xu_contract: Option<Cycles>,
    pub tryalloc_forward_contract: Option<Cycles>,
    pub imad_wide_extra: Cycles,
    /// The law's `control.ret_rel`: the cycles from a RET's issue until the caller's next row runs, 0 where
    /// the law has no value.
    pub ret_rel: u8,
}

impl Default for LawArchData {
    fn default() -> Self {
        Self {
            has_law_entry: false,
            value1_at_y1: false,
            same_domain: 4,
            cross_domain: 5,
            forward_measured: false,
            class_b_bound: 5,
            wide_bound: None,
            to_xu_val: None,
            to_dmma_val: None,
            xu_consumers: AHashSet::new(),
            xu_producers: AHashSet::new(),
            lsu_pairs: AHashMap::new(),
            half_pairs: AHashMap::new(),
            half_pair_key: PairKeyMods::default(),
            class_b_pairs: AHashMap::new(),
            alu_roots: AHashSet::new(),
            fma_roots: AHashSet::new(),
            class_b_roots: AHashSet::new(),
            lsu_cells: AHashMap::new(),
            fixed_override_roots: AHashSet::new(),
            fixed_override_refused: AHashSet::new(),
            steered_class_b_supported: false,
            pred_guard: 13,
            pred_guard64: None,
            pred_data: 4,
            pred_data64: None,
            pred_guard_readers: AHashSet::new(),
            pred_measured_prods: AHashSet::new(),
            pred_data_pairs: AHashMap::new(),
            pred_data_prod_pairs: AHashMap::new(),
            upred_guard: 10,
            upred_bra: 8,
            upred_data: 4,
            upred_chain: 4,
            upred_voteu_data: None,
            upred_voteu_bra: None,
            upred_voteu_guard: None,
            upred_voteu_chain: None,
            upred_measured_prods: AHashSet::new(),
            upred_data_cons: AHashSet::new(),
            upred_guard_cons: AHashSet::new(),
            upred_chain_cons: AHashSet::new(),
            r2ur_lat: 8,
            uniform_to_u: None,
            uniform_to_v: None,
            uniform_to_u_entry: None,
            uniform_to_v_entry: None,
            uniform_to_f_entry: None,
            uniform_to_u_measured: None,
            uniform_to_v_measured: None,
            uniform_to_f_measured: None,
            uniform_far_consumers: AHashSet::new(),
            uniform_far_producers: Vec::new(),
            uniform_raw_prods_u: None,
            uniform_raw_prods_v: None,
            uniform_raw_prods_f: None,
            fixed_overrides: Vec::new(),
            fixed_override_waw: AHashMap::new(),
            fixed_override_raw_max: AHashMap::new(),
            pipe_map_rules: Vec::new(),
            donor_pipe_map_rules: Vec::new(),
            donor_unchanged: AHashSet::new(),
            donor_shared_forms: AHashMap::new(),
            donor_diverged_units: AHashSet::new(),
            tensor: LawTensorLanding::default(),
            to_umov_val: None,
            to_umov_prods: AHashSet::new(),
            to_umov_cons: AHashSet::new(),
            to_umov_timed_words: AHashMap::new(),
            tryalloc_uniform_contract: None,
            tryalloc_to_xu_contract: None,
            tryalloc_forward_contract: None,
            imad_wide_extra: 2,
            ret_rel: 0,
        }
    }
}


#[inline]
pub(crate) fn norm_lop3(s: &str) -> &str {
    if s == "LOP3.LUT" {
        "LOP3"
    } else {
        s
    }
}

#[inline]
pub(crate) fn root_of(s: &str) -> &str {
    s.split('.').next().unwrap_or(s)
}

#[inline]
pub(crate) fn is_early_pipe_name(p: &str) -> bool {
    EARLY_FIXED_PIPES.contains(&p)
}

#[inline]
pub(crate) fn is_fixed_fp64_arch(arch: Arch) -> bool {
    matches!(arch, Arch::Sm90a | Arch::Sm100a)
}

#[inline]
pub(crate) fn later_register(drole: &str) -> bool {
    if let Some((_, h)) = drole.rsplit_once('h') {
        if let Ok(n) = h.parse::<u32>() {
            return n > 0;
        }
    }
    false
}

/// Mirror `silicon_rules.mma_form_class` (`MMA:m<M>k<B>` / `MMA:?`).
pub(crate) fn mma_form_class(pfs: &str) -> Option<String> {
    let mut parts = pfs.split('.');
    let root = parts.next()?;
    if !matches!(root, "HMMA" | "IMMA" | "QMMA" | "BMMA") {
        return None;
    }
    let mods: Vec<&str> = parts.collect();
    let allowed: &[&str] = match root {
        "HMMA" => &["SP", "F32", "F16", "BF16", "TF32"],
        "IMMA" => &["SP", "SAT", "S8", "U8", "S4", "U4"],
        "QMMA" => &["SP", "REGOFFSET", "F32", "F16", "E4M3", "E5M2"],
        "BMMA" => &["AND", "XOR", "POPC"],
        _ => return None,
    };
    let mut shape_opt: Option<&str> = None;
    for &m in &mods {
        if !m.is_empty() && m.chars().all(|c| c.is_ascii_digit()) {
            if shape_opt.is_some() {
                return Some("MMA:?".to_string());
            }
            shape_opt = Some(m);
        } else if !allowed.contains(&m) {
            return Some("MMA:?".to_string());
        }
    }
    let shape = match shape_opt {
        Some(s) => s,
        None => return Some("MMA:?".to_string()),
    };
    let (m_dim, k_orig) = if let Some(rest) = shape.strip_prefix("168") {
        if rest.is_empty() {
            return Some("MMA:?".to_string());
        }
        let Ok(k) = rest.parse::<u32>() else {
            return Some("MMA:?".to_string());
        };
        (16u32, k)
    } else if let Some(rest) = shape.strip_prefix("88") {
        if rest.is_empty() {
            return Some("MMA:?".to_string());
        }
        let Ok(k) = rest.parse::<u32>() else {
            return Some("MMA:?".to_string());
        };
        (8u32, k)
    } else {
        return Some("MMA:?".to_string());
    };
    let bits: u32 = match root {
        "HMMA" => {
            if mods.contains(&"TF32") {
                32
            } else {
                16
            }
        }
        "BMMA" => 1,
        _ => {
            let mut bmax = None;
            for &m in &mods {
                let b = match m {
                    "S8" | "U8" | "E4M3" | "E5M2" => Some(8u32),
                    "S4" | "U4" => Some(4u32),
                    _ => None,
                };
                if let Some(bv) = b {
                    bmax = Some(bmax.map_or(bv, |prev: u32| prev.max(bv)));
                }
            }
            match bmax {
                Some(b) => b,
                None => return Some("MMA:?".to_string()),
            }
        }
    };
    let k_eff = if mods.contains(&"SP") { k_orig / 2 } else { k_orig };
    let k_bits = k_eff.checked_mul(bits)?;
    Some(format!("MMA:m{}k{}", m_dim, k_bits / 8))
}


pub(crate) fn parse_measured_law_val(v: &Value) -> Option<Cycles> {
    if let Some(u) = whole(v) {
        return Some(cycles_of(u));
    }
    let st = v.get("status").and_then(|x| x.as_str()).unwrap_or("");
    if matches!(st, "CONFIRMED" | "measured") {
        return v.get("value").and_then(whole).map(cycles_of);
    }
    None
}

pub(crate) fn parse_pair_table(obj: Option<&serde_json::Map<String, Value>>) -> AHashMap<String, LawPairEntry> {
    let mut m = AHashMap::new();
    let Some(map) = obj else { return m };
    for (k, v) in map {
        if k.starts_with('_') {
            continue;
        }
        if let Some(u) = whole(v) {
            m.insert(
                k.clone(),
                LawPairEntry {
                    value: cycles_of(u),
                    measured: true,
                    has_roles: false,
                    roles: AHashSet::new(),
                    by_role: AHashMap::new(),
                    pdest: AHashSet::new(),
                    prod_spellings: Vec::new(),
                    cons_spellings: Vec::new(),
                },
            );
            continue;
        }
        let Some(vo) = v.as_object() else { continue };
        let Some(val) = vo.get("value").and_then(whole) else {
            continue;
        };
        let measured = matches!(
            vo.get("status").and_then(|x| x.as_str()).unwrap_or(""),
            "CONFIRMED" | "measured"
        );
        let mut roles = AHashSet::new();
        let mut has_roles = false;
        if let Some(arr) = vo.get("roles").and_then(|x| x.as_array()) {
            has_roles = true;
            for r in arr {
                if let Some(s) = r.as_str() {
                    roles.insert(s.to_string());
                }
            }
        }
        let mut by_role = AHashMap::new();
        if let Some(br) = vo.get("by_role").and_then(|x| x.as_object()) {
            for (rk, rv) in br {
                if let Some(rval) = rv.get("value").and_then(whole) {
                    let rmeas = rv
                        .get("status")
                        .and_then(|x| x.as_str())
                        .map_or(measured, |s| matches!(s, "CONFIRMED" | "measured"));
                    by_role.insert(rk.clone(), (cycles_of(rval), rmeas));
                }
            }
        }
        let mut pdest = AHashSet::new();
        if let Some(arr) = vo.get("pdest").and_then(|x| x.as_array()) {
            for d in arr {
                if let Some(s) = d.as_str() {
                    pdest.insert(s.to_string());
                }
            }
        }
        let mut prod_spellings = Vec::new();
        let mut cons_spellings = Vec::new();
        if let Some(sp) = vo.get("spellings").and_then(|x| x.as_object()) {
            if let Some(arr) = sp.get("producer").and_then(|x| x.as_array()) {
                for s in arr {
                    if let Some(st) = s.as_str() {
                        prod_spellings.push(st.to_string());
                    }
                }
            }
            if let Some(arr) = sp.get("consumer").and_then(|x| x.as_array()) {
                for s in arr {
                    if let Some(st) = s.as_str() {
                        cons_spellings.push(st.to_string());
                    }
                }
            }
        }
        m.insert(
            k.clone(),
            LawPairEntry {
                value: cycles_of(val),
                measured,
                has_roles,
                roles,
                by_role,
                pdest,
                prod_spellings,
                cons_spellings,
            },
        );
    }
    m
}

pub(crate) const HARMLESS_MODS: &[&str] = &[
    "E", "LUT", "FTZ", "RN", "RZ", "RM", "RP", "SAT", "NTZ", "AND", "OR", "XOR", "EX",
    "GT", "GE", "LT", "LE", "EQ", "NE", "GTU", "GEU", "LTU", "LEU", "EQU", "NEU",
    "NUM", "NAN", "U32", "S32", "U16", "S16",
];

pub(crate) fn spelled_matches(full_sig: &str, measured: &[String]) -> bool {
    if measured.is_empty() {
        return true;
    }
    let mut parts = full_sig.split('.');
    let root = parts.next().unwrap_or(full_sig);
    let mine: AHashSet<&str> = parts.filter(|m| !HARMLESS_MODS.contains(m)).collect();
    measured.iter().any(|cand| {
        let mut cp = cand.split('.');
        let croot = cp.next().unwrap_or(cand);
        if croot != root {
            return false;
        }
        let cm: AHashSet<&str> = cp.filter(|m| !HARMLESS_MODS.contains(m)).collect();
        cm == mine
    })
}

pub(crate) fn eval_pair_entry(
    entry: &LawPairEntry,
    prod_full_sig: &str,
    cons_full_sig: &str,
    drole: &str,
    crole: Option<&str>,
    check_pdest: bool,
) -> Option<(Cycles, bool)> {
    // `resolve._pair_candidates` reads a half or class-B pair (a read role given) only at a role its `roles` list
    // names, so an entry with no list holds nowhere. A caller that gives no role (the load/store tables) keeps the
    // older rule here: an entry with a `roles` list does not hold for it.
    let role_ok = match crole {
        Some(cr) => entry.roles.contains(cr),
        None => !entry.has_roles,
    };
    if !role_ok {
        return None;
    }
    if check_pdest && !entry.pdest.is_empty() && !entry.pdest.contains(drole) {
        return None;
    }
    let (mut v, mut meas) = (entry.value, entry.measured);
    if let Some(cr) = crole {
        if let Some(&(rv, rm)) = entry.by_role.get(cr) {
            v = rv;
            meas = rm;
        }
    }
    if !spelled_matches(prod_full_sig, &entry.prod_spellings)
        || !spelled_matches(cons_full_sig, &entry.cons_spellings)
    {
        meas = false;
    }
    Some((v, meas))
}

/// `resolve.producer_pairs` + `_best_form_of`: the `predicate.data_producer_pairs` entry for a read. A key names its
/// producer by spelling (that spelling alone) or by root (every form), and its consumer by a form whose modifiers
/// appear in the consumer's spelling in order. The most specific consumer form wins, and for one form a spelling's
/// entry wins over its root's.
pub(crate) fn pred_producer_pair(
    pairs: &AHashMap<String, (Cycles, bool)>,
    prod_sig: &str,
    cons_sig: &str,
) -> Option<(Cycles, bool)> {
    let proot = root_of(prod_sig);
    let mut cparts = cons_sig.split('.');
    let croot = cparts.next().unwrap_or(cons_sig);
    let cmods: Vec<&str> = cparts.collect();
    let mut best: Option<(usize, bool, &str, (Cycles, bool))> = None;
    for (k, &ans) in pairs {
        let Some((kp, kc)) = k.split_once('|') else { continue };
        let spelled = kp == prod_sig;
        if !spelled && kp != proot {
            continue;
        }
        let mut fparts = kc.split('.');
        let mut rest = cmods.iter();
        if fparts.next() != Some(croot) || !fparts.all(|w| rest.any(|m| *m == w)) {
            continue;
        }
        let rank = (kc.split('.').count(), spelled, k.as_str());
        if best.is_none_or(|(n, s, bk, _)| rank > (n, s, bk)) {
            best = Some((rank.0, rank.1, rank.2, ans));
        }
    }
    best.map(|(_, _, _, ans)| ans)
}

pub(crate) fn die_family(sil: Option<&str>) -> Option<String> {
    let mut rest = sil?;
    while let Some(open) = rest.find('(') {
        let after = &rest[open + 1..];
        let close = after.find(')');
        let inside = close.map_or(after, |c| &after[..c]);
        let bytes = inside.as_bytes();
        let mut n_alpha = 0usize;
        while n_alpha < bytes.len() && bytes[n_alpha].is_ascii_uppercase() {
            n_alpha += 1;
        }
        if n_alpha > 0 && n_alpha < bytes.len() && bytes[n_alpha].is_ascii_digit() {
            return Some(inside[..n_alpha].to_string());
        }
        rest = &rest[open + 1..];
    }
    None
}

pub(crate) fn parse_law_val_with_prov(v: &Value, default_meas: bool) -> Option<Cycles> {
    parse_law_val_and_meas(v, default_meas).and_then(|(cy, meas)| meas.then_some(cy))
}

/// Parse a `law.json` scalar or `{value, status}` object into `(cycles, is_confirmed_or_measured)`.
pub(crate) fn parse_law_val_and_meas(v: &Value, default_meas: bool) -> Option<(Cycles, bool)> {
    if let Some(u) = whole(v) {
        return Some((cycles_of(u), default_meas));
    }
    let obj = v.as_object()?;
    let meas = obj
        .get("status")
        .and_then(|x| x.as_str())
        .map_or(default_meas, |st| matches!(st, "CONFIRMED" | "measured"));
    let cy = obj.get("value").and_then(whole).map(cycles_of)?;
    Some((cy, meas))
}

#[inline]
pub(crate) fn parse_any_int_or_contract(v: &Value) -> Option<Cycles> {
    if let Some(u) = whole(v) {
        return Some(cycles_of(u));
    }
    let obj = v.as_object()?;
    let a = obj.get("value").and_then(whole).map(cycles_of);
    let b = obj
        .get("contract")
        .and_then(|c| whole(c).or_else(|| c.get("value").and_then(whole)))
        .map(cycles_of);
    a.into_iter().chain(b).max()
}

fn section_contract_val(sec: &serde_json::Map<String, Value>, key: &str) -> Option<Cycles> {
    let cv = sec.get("_contract")?.as_object()?.get(key)?;
    whole(cv)
        .or_else(|| cv.get("value").and_then(whole))
        .map(cycles_of)
}

fn in_order_mods(want: &[&str], mods: &[&str]) -> bool {
    let mut it = mods.iter().copied();
    want.iter().all(|w| it.any(|m| m == *w))
}

pub(crate) fn law_form_match(form: &str, root: &str, mods: &[&str]) -> bool {
    if let Some(prefix) = form.strip_suffix('*') {
        return root.starts_with(prefix);
    }
    let mut parts = form.split('.');
    let Some(froot) = parts.next() else {
        return false;
    };
    let rest: Vec<&str> = parts.collect();
    froot == root && in_order_mods(&rest, mods)
}

/// Exact root + in-order modifier match without `*` prefix expansion (mirrors `resolve._is_form_of`).
pub(crate) fn law_is_form_of(form: &str, root: &str, mods: &[&str]) -> bool {
    let mut parts = form.split('.');
    let Some(froot) = parts.next() else {
        return false;
    };
    let rest: Vec<&str> = parts.collect();
    froot == root && in_order_mods(&rest, mods)
}

/// Mirror resolve.timing_digest. The law's lookup order matters, and rewriting NVIDIA's contracts
/// leaves the timing law unchanged. Only the top-level _sha belongs to the file reader.
pub(super) fn timing_digest(law: &Value) -> Option<String> {
    use serde::Serialize;
    use serde_json::ser::{CompactFormatter, Formatter, Serializer};
    use std::io::{self, Write};

    if law.get("schema")? != "sass-isa/timing_law@1" || !law.get("archs")?.is_object() {
        return None;
    }
    fn without_contracts(value: &mut Value, top: bool) {
        match value {
            Value::Object(fields) => fields.retain(|key, child| {
                if (top && key == "_sha") || key == "contract" || key == "_contract" {
                    return false;
                }
                without_contracts(child, false);
                true
            }),
            Value::Array(items) => {
                for child in items {
                    without_contracts(child, false);
                }
            }
            _ => {}
        }
    }

    // Python's compact JSON uses scientific notation outside this range, with a signed
    // exponent of at least two digits. Some law provenance records contain floats.
    struct LawFormatter;
    impl Formatter for LawFormatter {
        fn write_f64<W: ?Sized + Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
            if value == 0.0 || (1e-4..1e16).contains(&value.abs()) {
                return CompactFormatter.write_f64(writer, value);
            }
            let exp = format!("{value:e}");
            let (digits, power) = exp.split_once('e').ok_or(io::ErrorKind::InvalidData)?;
            let power = power
                .parse::<i32>()
                .map_err(|_| io::ErrorKind::InvalidData)?;
            write!(writer, "{digits}e{power:+03}")
        }
    }

    let mut body = law.clone();
    without_contracts(&mut body, true);
    let mut bytes = Vec::new();
    body.serialize(&mut Serializer::with_formatter(&mut bytes, LawFormatter))
        .ok()?;
    let sha = crate::pred_floors::sha256(&bytes);
    Some(format!(
        "{:016x}",
        u64::from_be_bytes(sha[..8].try_into().ok()?)
    ))
}

pub(crate) fn parse_law_arch(arch: Arch, law_root: &Value) -> LawArchData {
    let mut out = LawArchData::default();
    let Some(archs) = law_root.get("archs").and_then(|x| x.as_object()) else {
        return out;
    };
    let arch_key = if archs.contains_key(arch.as_str()) {
        arch.as_str()
    } else {
        return out;
    };
    let Some(entry) = archs.get(arch_key).and_then(|x| x.as_object()) else {
        return out;
    };
    out.has_law_entry = true;
    out.value1_at_y1 = entry
        .get("issue")
        .and_then(|x| x.get("value1_at_y1"))
        .and_then(|x| x.as_object())
        .is_some_and(|y1| {
            y1.get("value").and_then(|v| v.as_bool()) == Some(true)
                && y1
                    .get("status")
                    .and_then(|s| s.as_str())
                    .is_some_and(|st| matches!(st, "CONFIRMED" | "measured"))
        });
    // A positive number, else 0, as verify_barriers.cfg_edge_bounds reads it.
    let ret_rel = entry.get("control").and_then(|c| c.get("ret_rel")).and_then(|r| r.get("value"));
    out.ret_rel = ret_rel.and_then(|v| v.as_f64()).filter(|v| *v > 0.0).map_or(0, |v| v.min(255.0) as u8);
    if let Some(fwd) = entry.get("forward").and_then(|x| x.as_object()) {
        let prov_measured = fwd
            .get("_prov")
            .and_then(|x| x.get("status"))
            .and_then(|x| x.as_str())
            .is_some_and(|st| matches!(st, "CONFIRMED" | "measured"));
        let parse_fwd_dim = |v: &Value, def_val: Cycles| -> (Cycles, bool) {
            if let Some(u) = whole(v) {
                (cycles_of(u), prov_measured)
            } else if let Some(obj) = v.as_object() {
                let val = obj
                    .get("value")
                    .and_then(whole)
                    .map(cycles_of)
                    .unwrap_or(def_val);
                let meas = obj
                    .get("status")
                    .and_then(|x| x.as_str())
                    .map_or(prov_measured, |st| matches!(st, "CONFIRMED" | "measured"));
                (val, meas)
            } else {
                (def_val, false)
            }
        };
        let (same_v, same_m) = fwd.get("same").map_or((4, false), |v| parse_fwd_dim(v, 4));
        let (cross_v, cross_m) = fwd.get("cross").map_or((5, false), |v| parse_fwd_dim(v, 5));
        out.same_domain = same_v;
        out.cross_domain = cross_v;
        out.forward_measured = same_m && cross_m;
        if let Some(cb) = fwd
            .get("class_b_bound")
            .and_then(|x| x.get("value").or(Some(x)))
            .and_then(whole)
        {
            out.class_b_bound = cycles_of(cb);
        } else {
            out.class_b_bound = out.cross_domain;
        }
        out.wide_bound = fwd
            .get("wide_bound")
            .and_then(|x| x.get("value").or(Some(x)))
            .and_then(whole)
            .map(cycles_of);
        out.to_xu_val = fwd.get("to_xu").and_then(parse_measured_law_val);
        out.to_dmma_val = fwd
            .get("to_dmma")
            .and_then(|x| x.get("value").or(Some(x)))
            .and_then(whole)
            .map(cycles_of);
        for (target, key) in [
            (&mut out.xu_consumers, "xu_consumers"),
            (&mut out.xu_producers, "xu_producers"),
        ] {
            if let Some(arr) = fwd.get(key).and_then(|x| x.as_array()) {
                for r in arr {
                    if let Some(s) = r.as_str() {
                        target.insert(s.to_string());
                    }
                }
            }
        }
        out.lsu_pairs = parse_pair_table(fwd.get("lsu_pairs").and_then(|x| x.as_object()));
        out.half_pairs = parse_pair_table(fwd.get("half_pairs").and_then(|x| x.as_object()));
        out.half_pair_key = parse_pair_key(fwd.get("half_pairs"));
        out.class_b_pairs = parse_pair_table(fwd.get("class_b_pairs").and_then(|x| x.as_object()));
        out.tryalloc_forward_contract = ["same", "cross"]
            .into_iter()
            .filter_map(|k| section_contract_val(fwd, k))
            .max();
    }
    if let Some(dom) = entry.get("domains").and_then(|x| x.as_object()) {
        for (target, key) in [
            (&mut out.alu_roots, "alu"),
            (&mut out.fma_roots, "fma"),
            (&mut out.class_b_roots, "class_b"),
        ] {
            if let Some(arr) = dom.get(key).and_then(|x| x.as_array()) {
                for r in arr {
                    if let Some(s) = r.as_str() {
                        target.insert(s.to_string());
                    }
                }
            }
        }
    }
    if let Some(pred) = entry.get("predicate").and_then(|x| x.as_object()) {
        if let Some(g) = pred.get("guard").and_then(whole) {
            out.pred_guard = cycles_of(g);
        }
        out.pred_guard64 = pred.get("guard64").and_then(whole).map(cycles_of);
        if let Some(d) = pred
            .get("data")
            .and_then(|x| x.get("value").or(Some(x)))
            .and_then(whole)
        {
            // A wide producer with no data64 answers pred_data + 1, as Python does, so the largest Cycles is refused
            // here rather than answered below Python's.
            if d == Cycles::MAX as u64 {
                refuse(d.to_string());
            }
            out.pred_data = cycles_of(d);
        }
        out.pred_data64 = pred.get("data64").and_then(whole).map(cycles_of);
        if let Some(arr) = pred.get("guard_readers").and_then(|x| x.as_array()) {
            for r in arr {
                if let Some(s) = r.as_str() {
                    out.pred_guard_readers.insert(s.to_string());
                }
            }
        }
        if let Some(arr) = pred.get("measured_producers").and_then(|x| x.as_array()) {
            for p in arr {
                if let Some(s) = p.as_str() {
                    out.pred_measured_prods.insert(s.to_string());
                }
            }
        }
        // resolve._ready_pred: a pair's status is the weaker of `_pairs_prov.status` and its `_item_status`, and
        // hardware mode admits CONFIRMED or measured only. A missing status has no opinion, as in Python.
        let admitted = |st: Option<&Value>| st.and_then(|x| x.as_str()).is_none_or(|s| matches!(s, "CONFIRMED" | "measured"));
        let pairs_ok = admitted(pred.get("_pairs_prov").and_then(|x| x.get("status")));
        let item_ok = |table: &str, k: &str| {
            pairs_ok && admitted(pred.get("_item_status").and_then(|x| x.get(table)).and_then(|x| x.get(k)))
        };
        if let Some(dp) = pred.get("data_pairs").and_then(|x| x.as_object()) {
            for (k, v) in dp {
                if let Some(arr) = v.as_array() {
                    let lo = arr.first().and_then(whole).map(cycles_of);
                    let hi = arr.get(1).and_then(whole).map(cycles_of);
                    out.pred_data_pairs.insert(k.clone(), (lo, hi, item_ok("data_pairs", k.as_str())));
                }
            }
        }
        if let Some(dpp) = pred.get("data_producer_pairs").and_then(|x| x.as_object()) {
            for (k, v) in dpp {
                if let Some(u) = whole(v) {
                    out.pred_data_prod_pairs.insert(k.clone(), (cycles_of(u), item_ok("data_producer_pairs", k.as_str())));
                }
            }
        }
    }
    if let Some(up) = entry.get("upredicate").and_then(|x| x.as_object()) {
        if let Some(b) = up.get("bra").and_then(whole) {
            out.upred_bra = cycles_of(b);
        }
        if let Some(g) = up.get("guard").and_then(whole) {
            out.upred_guard = cycles_of(g);
        }
        if let Some(d) = up.get("data").and_then(whole) {
            out.upred_data = cycles_of(d);
        }
        if let Some(c) = up.get("chain").and_then(whole) {
            out.upred_chain = cycles_of(c);
        } else {
            out.upred_chain = out.upred_data;
        }
        if let Some(vu) = up.get("voteu").and_then(|x| x.as_object()) {
            out.upred_voteu_data = vu.get("data").and_then(whole).map(cycles_of);
            out.upred_voteu_bra = vu.get("bra").and_then(whole).map(cycles_of);
            out.upred_voteu_guard = vu.get("guard").and_then(whole).map(cycles_of);
            out.upred_voteu_chain = vu.get("chain").and_then(whole).map(cycles_of);
        }
        if let Some(arr) = up.get("measured_producers").and_then(|x| x.as_array()) {
            for p in arr {
                if let Some(s) = p.as_str() {
                    out.upred_measured_prods.insert(s.to_string());
                }
            }
        }
        if let Some(cons) = up.get("consumers").and_then(|x| x.as_object()) {
            for (target, key) in [
                (&mut out.upred_data_cons, "data"),
                (&mut out.upred_guard_cons, "guard"),
                (&mut out.upred_chain_cons, "chain"),
            ] {
                if let Some(arr) = cons.get(key).and_then(|x| x.as_array()) {
                    for c in arr {
                        if let Some(s) = c.as_str() {
                            target.insert(s.to_string());
                        }
                    }
                }
            }
        }
    }
    if let Some(uu) = entry
        .get("units")
        .and_then(|x| x.get("uniform"))
        .and_then(|x| x.as_object())
    {
        let uu_prov_meas = uu
            .get("_prov")
            .and_then(|x| x.get("status"))
            .and_then(|x| x.as_str())
            .is_some_and(|st| matches!(st, "CONFIRMED" | "measured"));
        out.uniform_to_u_entry = uu
            .get("to_uniform")
            .and_then(|v| parse_law_val_and_meas(v, uu_prov_meas));
        out.uniform_to_v_entry = uu
            .get("to_vector")
            .and_then(|v| parse_law_val_and_meas(v, uu_prov_meas));
        out.uniform_to_f_entry = uu
            .get("to_far")
            .and_then(|v| parse_law_val_and_meas(v, uu_prov_meas));
        out.uniform_to_u = out.uniform_to_u_entry.map(|(v, _)| v);
        out.uniform_to_v = uu.get("to_vector").and_then(parse_measured_law_val);
        out.uniform_to_u_measured = out.uniform_to_u_entry.and_then(|(v, m)| m.then_some(v));
        out.uniform_to_v_measured = out.uniform_to_v_entry.and_then(|(v, m)| m.then_some(v));
        out.uniform_to_f_measured = out.uniform_to_f_entry.and_then(|(v, m)| m.then_some(v));
        out.tryalloc_uniform_contract = ["to_uniform", "to_vector", "to_far"]
            .into_iter()
            .filter_map(|k| section_contract_val(uu, k))
            .max();
        if let Some(arr) = uu.get("far_consumers").and_then(|x| x.as_array()) {
            for c in arr {
                if let Some(s) = c.as_str() {
                    out.uniform_far_consumers.insert(s.to_string());
                }
            }
        }
        if let Some(arr) = uu.get("far_producers").and_then(|x| x.as_array()) {
            for p in arr {
                if let Some(s) = p.as_str() {
                    out.uniform_far_producers.push(s.to_string());
                }
            }
        }
        if let Some(rp) = uu.get("raw_producers").and_then(|x| x.as_object()) {
            for (target, key) in [
                (&mut out.uniform_raw_prods_u, "to_uniform"),
                (&mut out.uniform_raw_prods_v, "to_vector"),
                (&mut out.uniform_raw_prods_f, "to_far"),
            ] {
                if let Some(sub) = rp.get(key) {
                    *target = parse_forms_cap(sub);
                }
            }
        }
        if let Some(tu) = uu.get("to_umov").and_then(|x| x.as_object()) {
            out.to_umov_val = tu.get("value").and_then(whole).map(cycles_of);
            if let Some(arr) = tu.get("consumers").and_then(|x| x.as_array()) {
                for c in arr {
                    if let Some(s) = c.as_str() {
                        out.to_umov_cons.insert(s.to_string());
                    }
                }
            }
            if let Some(pm) = tu.get("producers").and_then(|x| x.as_object()) {
                for (pk, pv) in pm {
                    if pk.starts_with('_') {
                        continue;
                    }
                    if pv
                        .as_str()
                        .is_some_and(|st| matches!(st, "CONFIRMED" | "measured"))
                    {
                        out.to_umov_prods.insert(pk.clone());
                    }
                }
            } else if let Some(arr) = tu.get("producers").and_then(|x| x.as_array()) {
                for p in arr {
                    if let Some(s) = p.as_str() {
                        out.to_umov_prods.insert(s.to_string());
                    }
                }
            }
            if let Some(tw) = tu.get("timed_words").and_then(|x| x.as_object()) {
                for (pk, pv) in tw {
                    if let Some(arr) = pv.as_array() {
                        // Destination word indices, not cycle counts: one past 255 names no word, so it matches
                        // none, as in Python.
                        let words: Vec<u8> =
                            arr.iter().filter_map(whole).filter_map(|u| u8::try_from(u).ok()).collect();
                        out.to_umov_timed_words.insert(pk.clone(), words);
                    }
                }
            }
        }
    }
    if let Some(ux) = entry
        .get("units")
        .and_then(|x| x.get("xu"))
        .and_then(|x| x.as_object())
    {
        out.tryalloc_to_xu_contract = section_contract_val(ux, "fixed_to_xu");
    }
    if let Some(t) = entry
        .get("units")
        .and_then(|x| x.get("tensor"))
        .and_then(|x| x.as_object())
    {
        let attach_contract = |val: Option<Cycles>, key: &str| {
            val.map(|v| section_contract_val(t, key).map_or(v, |c| v.max(c)))
        };
        out.tensor.present = true;
        out.tensor.d_lo = attach_contract(
            t.get("d_lo").and_then(parse_any_int_or_contract),
            "d_lo",
        );
        out.tensor.d_hi = attach_contract(
            t.get("d_hi").and_then(parse_any_int_or_contract),
            "d_hi",
        );
        out.tensor.imma_lo = attach_contract(
            t.get("imma_lo").and_then(parse_any_int_or_contract),
            "imma_lo",
        );
        out.tensor.imma_hi = attach_contract(
            t.get("imma_hi").and_then(parse_any_int_or_contract),
            "imma_hi",
        );
        out.tensor.f16_d = attach_contract(
            t.get("f16_d").and_then(parse_any_int_or_contract),
            "f16_d",
        );
        if let Some(arr) = t.get("measured_forms").and_then(|x| x.as_array()) {
            for f in arr {
                if let Some(s) = f.as_str() {
                    out.tensor.measured_forms.push(s.to_string());
                }
            }
        }
        if let Some(rows) = t
            .get("forms")
            .and_then(|x| x.get("value"))
            .and_then(|x| x.as_object())
        {
            for (fk, fv) in rows {
                let Some(row) = fv.as_object() else {
                    continue;
                };
                if row.get("status").and_then(|x| x.as_str()).is_none_or(str::is_empty) {
                    continue;
                }
                let lo = attach_contract(
                    row.get("d_lo").and_then(parse_any_int_or_contract),
                    &format!("forms.value.{fk}.d_lo"),
                );
                let hi = attach_contract(
                    row.get("d_hi").and_then(parse_any_int_or_contract),
                    &format!("forms.value.{fk}.d_hi"),
                );
                out.tensor.forms.insert(fk.clone(), (lo, hi));
            }
        }
    }
    if let Some(fo_root) = entry.get("fixed_overrides").and_then(|x| x.as_object()) {
        // A plain number takes the section's `_prov.status`, and a missing one is "unknown", as
        // `resolve.field` writes it, so it is never measured.
        let fo_prov_meas = fo_root
            .get("_prov")
            .and_then(|x| x.get("status"))
            .and_then(|x| x.as_str())
            .is_some_and(|st| matches!(st, "CONFIRMED" | "measured"));
        if let Some(fo) = fo_root.get("values").and_then(|x| x.as_object()) {
            for (k, kv) in fo {
                if k.starts_with('_') {
                    continue;
                }
                let r = root_of(k);
                out.fixed_override_roots.insert(r.to_string());
                if let Some(kobj) = kv.as_object() {
                    let raw_max = ["lat", "latx", "latf"]
                        .into_iter()
                        .filter_map(|fld| {
                            kobj.get(fld).and_then(parse_any_int_or_contract).map(|v| {
                                section_contract_val(fo_root, &format!("values.{k}.{fld}"))
                                    .map_or(v, |c| v.max(c))
                            })
                        })
                        .max();
                    if let Some(rm) = raw_max {
                        out.fixed_override_raw_max.insert(k.clone(), rm);
                    }
                    let field = |name: &str| kobj.get(name).and_then(|v| parse_law_val_and_meas(v, fo_prov_meas));
                    let known_unknown = !kobj.contains_key("value")
                        && kobj.get("status").and_then(|s| s.as_str()) == Some("unknown");
                    let dest = kobj
                        .get("dest")
                        .and_then(|x| x.as_str())
                        .map(String::from);
                    let steered = out.class_b_roots.contains(r);
                    out.fixed_overrides.push(FixedOverrideEntry {
                        key: k.clone(),
                        lat: field("lat"),
                        latx: field("latx"),
                        latf: field("latf"),
                        // resolve.py reads `ov.get("latf") is not None`, so a JSON null names no far value.
                        latf_present: kobj.get("latf").is_some_and(|v| !v.is_null()),
                        known_unknown,
                        dest,
                        raw_max,
                        steered,
                    });
                    if r == "VOTEU" {
                        continue;
                    }
                    let s = kobj
                        .get("lat")
                        .and_then(|v| parse_law_val_with_prov(v, fo_prov_meas));
                    let x = kobj
                        .get("latx")
                        .and_then(|v| parse_law_val_with_prov(v, fo_prov_meas));
                    let f = kobj
                        .get("latf")
                        .and_then(|v| parse_law_val_with_prov(v, fo_prov_meas));
                    out.fixed_override_waw.insert(k.clone(), (s, x, f, steered));
                }
            }
            if let Some((v, _)) = fo
                .get("R2UR")
                .and_then(|x| x.get("lat"))
                .and_then(|v| parse_law_val_and_meas(v, fo_prov_meas))
            {
                out.r2ur_lat = v;
            }
        }
    }
    // Mirror `stall_laws._waw_law_overrides`: a root overridden on another arch of the same
    // die family is refused on this arch unless this arch also overrides it.
    let my_fam = die_family(entry.get("silicon").and_then(|x| x.as_str()));
    for (other_a, other_v) in archs {
        if other_a == arch_key {
            continue;
        }
        let other_fam = die_family(other_v.get("silicon").and_then(|x| x.as_str()));
        if let (Some(mf), Some(of)) = (&my_fam, &other_fam) {
            if mf != of {
                continue;
            }
        }
        if let Some(ofo) = other_v
            .get("fixed_overrides")
            .and_then(|x| x.get("values"))
            .and_then(|x| x.as_object())
        {
            for k in ofo.keys() {
                if !k.starts_with('_') {
                    let r = root_of(k);
                    if !out.fixed_override_roots.contains(r) {
                        out.fixed_override_refused.insert(r.to_string());
                    }
                }
            }
        }
    }
    {
        let mut cells: AHashMap<(String, String), Cycles> = AHashMap::new();
        for (k, e) in &out.lsu_pairs {
            if !e.measured {
                continue;
            }
            let mut it = k.splitn(3, '|');
            let (Some(pk), Some(ck), Some(sl)) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            let Some(pclass) = cell_producer_class(&out, pk, false) else {
                continue;
            };
            let Some(route) = lsu_reader_route(ck, sl) else {
                continue;
            };
            let cell_k = (pclass.to_string(), route);
            cells
                .entry(cell_k)
                .and_modify(|cur| *cur = (*cur).max(e.value))
                .or_insert(e.value);
        }
        out.lsu_cells = cells;
    }
    out.steered_class_b_supported = !out.class_b_roots.is_empty();
    let pipe_map = entry.get("pipe_map");
    if let Some(rules) = pipe_map.and_then(|x| x.get("rules")).and_then(|x| x.as_array()) {
        for r in rules {
            if let Some(se) = r
                .get("stall_extra")
                .and_then(|x| x.get("IMAD.WIDE"))
                .and_then(|x| x.get("value").or(Some(x)))
                .and_then(whole)
            {
                out.imad_wide_extra = cycles_of(se);
            }
        }
    }
    out.pipe_map_rules = parse_pipe_map_rules(entry);
    out
}

fn parse_pipe_map_rules(entry: &serde_json::Map<String, Value>) -> Vec<LawPipeRule> {
    let mut out = Vec::new();
    let pipe_map = entry.get("pipe_map");
    let pipe_map_status = pipe_map
        .and_then(|x| x.get("_prov"))
        .and_then(|x| x.get("status"))
        .and_then(|x| x.as_str());
    if let Some(rules) = pipe_map.and_then(|x| x.get("rules")).and_then(|x| x.as_array()) {
        for r in rules {
            let forms: Vec<String> = r
                .get("forms")
                .and_then(|x| x.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let strings = |key: &str| -> Vec<String> {
                r.get(key)
                    .and_then(|x| x.as_array())
                    .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default()
            };
            let units = strings("units");
            let raw_bound_forms = strings("raw_bound_forms");
            let status_of = |key: &str| r.get(key).and_then(|x| x.as_str());
            let units_measured =
                is_measured_status(status_of("units_status").or(status_of("status")).or(pipe_map_status));
            let mf = r.get("measured_forms");
            // Python's truth test: any marker but false, 0, "" or null
            let measured_forms_exact = mf.and_then(|x| x.get("_exact")).is_some_and(json_truthy);
            let measured_forms: Option<Vec<(String, bool)>> = match mf {
                Some(Value::Array(arr)) => {
                    Some(arr.iter().filter_map(|v| v.as_str()).map(|f| (f.to_string(), true)).collect())
                }
                Some(Value::Object(obj)) => Some(
                    obj.iter()
                        .filter(|(f, _)| !f.starts_with('_'))
                        .map(|(f, st)| (f.clone(), is_measured_status(st.as_str())))
                        .collect(),
                ),
                _ => None,
            };
            if !forms.is_empty() {
                out.push(LawPipeRule {
                    forms,
                    units,
                    units_measured,
                    measured_forms,
                    measured_forms_exact,
                    raw_bound_forms,
                });
            }
        }
    }
    out
}

impl LawArchData {
    /// Inherit non-diverged donor `pipe_map` rules from `identical.json` for unchanged / shared forms
    /// (`resolve._merge_identical`).
    pub(crate) fn apply_identical_donor(&mut self, arch: Arch, law_val: &Value, ident_val: &Value) {
        let Some(arch_ident) = ident_val.get("archs").and_then(|x| x.get(arch.as_str())) else {
            return;
        };
        let Some(donor) = arch_ident.get("donor").and_then(|x| x.as_str()) else {
            return;
        };
        if donor == arch.as_str() {
            return;
        }
        let Some(donor_entry) = law_val
            .get("archs")
            .and_then(|x| x.get(donor))
            .and_then(|x| x.as_object())
        else {
            return;
        };
        self.donor_pipe_map_rules = parse_pipe_map_rules(donor_entry);
        if let Some(arr) = arch_ident.get("unchanged").and_then(|x| x.as_array()) {
            for r in arr {
                if let Some(s) = r.as_str() {
                    self.donor_unchanged.insert(s.to_string());
                }
            }
        }
        if let Some(sf) = arch_ident.get("shared_forms").and_then(|x| x.as_object()) {
            for (rt, v) in sf {
                if let Some(arr) = v.as_array() {
                    let set: AHashSet<String> = arr.iter().filter_map(|x| x.as_str().map(String::from)).collect();
                    self.donor_shared_forms.insert(rt.clone(), set);
                }
            }
        }
        if let Some(div) = arch_ident
            .get("diverged_units")
            .and_then(|x| x.get("units"))
            .and_then(|x| x.as_array())
        {
            for u in div {
                if let Some(s) = u.as_str() {
                    self.donor_diverged_units.insert(s.to_string());
                }
            }
        }
    }
}

#[inline]
fn domain_from_units(units: &[String]) -> u8 {
    if units.iter().any(|u| u == "alu") {
        1
    } else if units.iter().any(|u| matches!(u.as_str(), "fma" | "fmaheavy")) {
        2
    } else if units.iter().any(|u| u == "uniform") {
        4
    } else {
        0
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FixedOverrideResolved {
    pub lat: Option<(Cycles, bool)>,
    pub latx: Option<(Cycles, bool)>,
    pub latf: Option<(Cycles, bool)>,
    pub latf_present: bool,
    pub raw_max: Option<Cycles>,
    pub steered: bool,
}

impl FixedOverrideEntry {
    fn as_resolved(&self) -> FixedOverrideResolved {
        FixedOverrideResolved {
            lat: self.lat,
            latx: self.latx,
            latf: self.latf,
            latf_present: self.latf_present,
            raw_max: self.raw_max,
            steered: self.steered,
        }
    }
}

impl LawArchData {
    pub(crate) fn lookup_fixed_override(
        &self,
        full_sig: &str,
        dest_kind: Option<RegKind>,
    ) -> Option<FixedOverrideResolved> {
        let mut parts = full_sig.split('.');
        let root = parts.next().unwrap_or(full_sig);
        let mods: Vec<&str> = parts.collect();
        let mut best_spec = 0usize;
        let mut hits: Vec<&FixedOverrideEntry> = Vec::new();
        for entry in &self.fixed_overrides {
            let mut kp = entry.key.split('.');
            let Some(kroot) = kp.next() else { continue };
            let kmods: Vec<&str> = kp.collect();
            if kroot == root && in_order_mods(&kmods, &mods) {
                let spec = 1 + kmods.len();
                if spec > best_spec {
                    best_spec = spec;
                    hits.clear();
                    hits.push(entry);
                } else if spec == best_spec {
                    hits.push(entry);
                }
            }
        }
        if hits.is_empty() {
            return None;
        }
        // Resolve ties across equal-specificity spellings first, then enforce destination
        // restriction on the winning override without falling back to another spelling (item 23).
        // As in `resolve._scan_kv`, spellings that agree are one answer; otherwise only an entry that is
        // itself a known unknown wins, and else the first spelling in file order wins whole. An override
        // entry names its values in fields, so it is not the all-numbers tie that `_scan_kv` answers with
        // the larger value.
        let agree = hits.iter().all(|h| {
            h.lat == hits[0].lat
                && h.latx == hits[0].latx
                && h.latf == hits[0].latf
                && h.latf_present == hits[0].latf_present
                && h.raw_max == hits[0].raw_max
                && h.dest == hits[0].dest
        });
        let winner = if agree {
            hits[0]
        } else {
            hits.iter().copied().find(|h| h.known_unknown).unwrap_or(hits[0])
        };
        if winner.dest.as_deref().is_none_or(|d| dest_kind.is_some_and(|k| k.as_str() == d)) {
            Some(winner.as_resolved())
        } else {
            None
        }
    }
}

impl TimingDb {
    /// Units assigned to `full_sig` by `law.json` `pipe_map.rules` (`resolve.rule_for`).
    pub(crate) fn law_units_of(&self, full_sig: &str) -> Option<&[String]> {
        self.law_units_and_measured(full_sig).map(|(units, _)| units)
    }

    /// `law_units_of`, only where Python's `resolve` counts the units measured (`LawPipeRule::units_measured`
    /// and `forms_measured`). Every route that lowers a floor by a unit reads this one.
    pub(crate) fn law_units_measured_of(&self, full_sig: &str) -> Option<&[String]> {
        self.law_units_and_measured(full_sig).and_then(|(units, m)| m.then_some(units))
    }

    fn law_units_and_measured(&self, full_sig: &str) -> Option<(&[String], bool)> {
        let mut parts = full_sig.split('.');
        let root = parts.next().unwrap_or("");
        let mods: Vec<&str> = parts.collect();
        let own = self.pipe_rule_of(root, &mods);
        if let Some(rule) = own.filter(|r| !r.units.is_empty()) {
            return Some((&rule.units, rule.units_measured && forms_measured(rule, root, &mods)));
        }
        if !self.law.donor_pipe_map_rules.is_empty() {
            let is_unchanged = self.law.donor_unchanged.contains(root)
                || self.law.donor_shared_forms.get(root).is_some_and(|forms| {
                    let mut sorted_mods = mods.clone();
                    sorted_mods.sort_unstable();
                    forms.contains(&sorted_mods.join("."))
                });
            if is_unchanged {
                if let Some(dr) = self
                    .law
                    .donor_pipe_map_rules
                    .iter()
                    .find(|rule| rule.forms.iter().any(|f| law_form_match(f, root, &mods)))
                    .filter(|r| {
                        !r.units.is_empty()
                            && r.units.iter().all(|u| !self.law.donor_diverged_units.contains(u))
                    })
                {
                    return Some((&dr.units, false));
                }
            }
        }
        own.map(|rule| (&rule.units[..], false))
    }

    /// True if `full_sig` is listed in its `pipe_map` rule's `raw_bound_forms`.
    pub(crate) fn is_raw_bound_form(&self, full_sig: &str) -> bool {
        let mut parts = full_sig.split('.');
        let root = parts.next().unwrap_or("");
        let mods: Vec<&str> = parts.collect();
        let Some(rule) = self.pipe_rule_of(root, &mods) else {
            return false;
        };
        rule.raw_bound_forms.iter().any(|f| law_form_match(f, root, &mods))
    }

    /// True if `full_sig`'s winning entry in `fixed_overrides.values` names no destination kind (a winner
    /// restricted to one kind gives false, since no destination is passed).
    pub(crate) fn has_fixed_override(&self, full_sig: &str) -> bool {
        self.law.lookup_fixed_override(full_sig, None).is_some()
    }

    /// True if Python's `far` predicate marks `(prod, cons)` as a measured uniform far read.
    pub(crate) fn uniform_far_measured(&self, prod: &TypedInst, cons: &TypedInst) -> bool {
        let c_ok = self.law.uniform_far_consumers.contains(cons.mnemonic.as_str());
        let mut parts = prod.full_sig.split('.');
        let proot = parts.next().unwrap_or("");
        let pmods: Vec<&str> = parts.collect();
        let p_ok = self.law.uniform_far_producers.is_empty()
            || self
                .law
                .uniform_far_producers
                .iter()
                .any(|f| law_is_form_of(f, proot, &pmods));
        c_ok && p_ok
    }

    /// The first `pipe_map` rule that names `root.mods` (`resolve.rule_for`).
    fn pipe_rule_of(&self, root: &str, mods: &[&str]) -> Option<&LawPipeRule> {
        self.law.pipe_map_rules.iter().find(|rule| rule.forms.iter().any(|f| law_form_match(f, root, mods)))
    }

    /// The domain Python's `resolve` walks an op on, from its rule's units whatever their status
    /// (`_units_of`). Route choice and raises read it; where a domain itself lowers a floor, the caller reads
    /// `domain_measured_of` (the uniform routes take the producer's status instead, so they read neither).
    pub(crate) fn domain_of(&self, full_sig: &str) -> u8 {
        self.domain_by(full_sig, false)
    }

    /// `domain_of`, but 0 where the units are not measured or the spelling is in `raw_bound_forms`.
    /// Every place a domain itself lowers a floor reads this one.
    pub(crate) fn domain_measured_of(&self, full_sig: &str) -> u8 {
        self.domain_by(full_sig, true)
    }

    fn domain_by(&self, full_sig: &str, measured_only: bool) -> u8 {
        let mut parts = full_sig.split('.');
        let root = parts.next().unwrap_or(full_sig);
        let mods: Vec<&str> = parts.collect();
        if self.law.class_b_roots.contains(root) {
            return 3;
        }
        if self.has_fixed_override(full_sig) {
            // A fixed override sets the form's latency, not its forwarding domain: skip the pipe rule's units, but
            // keep the root's ALU or FMA domain, as main does, so the WAW crossing, the consumer's class raise
            // and the R-bank law still see it.
            return if self.law.alu_roots.contains(root) {
                1
            } else if self.law.fma_roots.contains(root) {
                2
            } else {
                0
            };
        }
        if let Some(rule) = self.pipe_rule_of(root, &mods) {
            if measured_only
                && (!rule.units_measured
                    || !forms_measured(rule, root, &mods)
                    || rule.raw_bound_forms.iter().any(|f| law_form_match(f, root, &mods)))
            {
                return 0;
            }
            return domain_from_units(&rule.units);
        }
        if self.law.alu_roots.contains(root) {
            1
        } else if self.law.fma_roots.contains(root) {
            2
        } else {
            0
        }
    }

    /// Forwarding domain as `resolve.py::_read_domain` classifies it for route matching (`alu=1`,
    /// `fma|class_b=2`, `uniform=4`, `none=0`).
    pub(crate) fn read_domain_of(&self, full_sig: &str) -> u8 {
        let root = root_of(full_sig);
        let unit = self.law_units_of(full_sig).and_then(|u| u.first()).map(String::as_str);
        if unit == Some("uniform") {
            return 4;
        }
        if self.law.class_b_roots.contains(root) || self.law.fma_roots.contains(root) {
            return 2;
        }
        if self.law.alu_roots.contains(root) || unit == Some("alu") {
            return 1;
        }
        if matches!(unit, Some("fma" | "fmaheavy")) {
            2
        } else {
            0
        }
    }

    /// Domain lookup for the standalone RAW branch: checks `class_b_roots`, `alu_roots`, and
    /// `fma_roots` before `domain_measured_of`, so raw-bound spellings on measured roots (such as
    /// `sm_90a` `IMAD.WIDE` and `IMAD.HI`) keep their root forwarding domain without relaxing
    /// `domain_measured_of` elsewhere.
    pub(crate) fn standalone_raw_domain_of(&self, full_sig: &str) -> u8 {
        let root = root_of(full_sig);
        if self.law.class_b_roots.contains(root) {
            return 3;
        }
        if self.law.alu_roots.contains(root) {
            return 1;
        }
        if self.law.fma_roots.contains(root) {
            return 2;
        }
        self.domain_measured_of(full_sig)
    }

    /// True when `cons`'s pipe rule puts it on fixed units (`alu`, `fma`, `fmaheavy`, or `uniform`):
    /// `resolve.py::_ready_fixed`'s `on_fixed`, which reads the consumer's resolved units alone. A form no
    /// pipe rule names takes its units from the arch's pipe catalog there, which this library does not
    /// load, so Hardware never lowers by a route into it (`query_hardware_law_detail`), which keeps the floor.
    pub(crate) fn cons_units_fixed(&self, cons: &TypedInst) -> bool {
        self.law_units_of(&cons.full_sig).is_some_and(|u| {
            u.iter().any(|s| matches!(s.as_str(), "alu" | "fma" | "fmaheavy" | "uniform"))
        })
    }

    /// True when the fixed-override route answers `cons` as a reader on fixed units, and pipe
    /// extrapolation leaves it alone: `cons_units_fixed`, or a forwarding domain for a form no pipe rule
    /// names. The route's answer is measured by this flag, so the law clamp keeps it whole for a reader
    /// Python's pipe catalog may put on fixed units; Hardware lowers by it only where `cons_units_fixed` holds.
    pub(crate) fn cons_on_fixed(&self, cons: &TypedInst) -> bool {
        self.cons_units_fixed(cons)
            || (self.law_units_of(&cons.full_sig).is_none()
                && self.read_domain_of(&cons.full_sig) != 0)
    }

    /// Register kind of the instruction's primary destination (`op=0, word=0`, matching `resolve._dest_kind`).
    pub(crate) fn first_dest_kind(inst: &TypedInst) -> Option<RegKind> {
        inst.defs()
            .filter_map(|d| match d.port {
                PortId::Dst { op, word } => Some(((op, word), d.cell.kind())),
                _ => None,
            })
            .min_by_key(|&(k, _)| k)
            .map(|(_, rk)| rk)
    }

    /// Forwarding-route latency for an R-destination producer with a `fixed_overrides` entry,
    /// mirroring `resolve.py::_ready_fixed`: the near route (`raw_same` or `raw_cross`) for a reader
    /// on fixed units, the far route (`latf`) for a reader off them, and for a reader whose units no
    /// pipe rule names the larger of the two as `FIXED_ROUTE_BOUND`.
    pub(crate) fn fixed_override_raw_route(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
    ) -> Option<(Cycles, bool, &'static str)> {
        if use_.cell.kind() != RegKind::R {
            return None;
        }
        let fo = self.law.lookup_fixed_override(
            &prod.full_sig,
            Self::first_dest_kind(prod).or(Some(def.cell.kind())),
        )?;
        let prod_wide_hi = prod.full_sig.split('.').any(|m| matches!(m, "WIDE" | "HI"));
        let cons_wide_hi = cons.full_sig.split('.').any(|m| matches!(m, "WIDE" | "HI"));
        let prod_64 = prod
            .full_sig
            .split('.')
            .any(|m| matches!(m, "64" | "S64" | "U64"));
        let cons_64 = cons
            .full_sig
            .split('.')
            .any(|m| matches!(m, "64" | "S64" | "U64"));
        let class_b = self.law.class_b_roots.contains(prod.mnemonic.as_str())
            || self.law.class_b_roots.contains(cons.mnemonic.as_str());
        // The bounds `_ready_fixed` puts on either route of an R read. The far route always names the
        // wide bound when it applies, the near route only when it was measured or the bound is not below it.
        let bound = |mut v: Cycles, mut meas: bool, mut rule: &'static str, far: bool| {
            if prod_wide_hi {
                v = v
                    .max(fo.lat.map_or(0, |(x, _)| x))
                    .max(fo.latx.map_or(0, |(x, _)| x));
                meas = false;
                rule = "wide_producer";
            }
            if class_b {
                v = v.max(self.law.class_b_bound);
                meas = false;
                rule = "class_b_bound";
            }
            if prod_64 || cons_64 {
                if let Some(wb) = self.law.wide_bound {
                    if far || !meas || wb >= v {
                        rule = "wide_bound";
                    }
                    meas = false;
                    v = v.max(wb);
                }
            }
            (v, meas, rule)
        };
        let dp = self.read_domain_of(&prod.full_sig);
        let dc = self.read_domain_of(&cons.full_sig);
        let same = dp == dc && dp != 0;
        let near = (if same { fo.lat } else { fo.latx }).map(|(v, m)| {
            let meas = m && self.cons_on_fixed(cons) && !cons_wide_hi;
            bound(v, meas, if same { "raw_same" } else { "raw_cross" }, false)
        });
        let far = fo
            .latf
            .map(|(v, m)| bound(v, m && self.uniform_far_measured(prod, cons), "raw_far", true));
        // `_ready_fixed` reads a reader on the fixed units by the near route alone, and any other reader by the far
        // route alone where the override has one, each with its own flag. A reader's pipe rule names its units.
        // Python takes the units of a reader no rule names from its pipe catalog, which this library does not load,
        // so either route may be Python's there: the answer is then the larger, as a bound no class floor lowers,
        // since a class floor keyed by one route's value says nothing of the other route's answer.
        if self.law_units_of(&cons.full_sig).is_some_and(|u| !u.is_empty()) {
            if self.cons_units_fixed(cons) {
                near
            } else {
                far.or(near)
            }
        } else {
            match far {
                Some(f) => Some((near.map_or(f.0, |n| n.0.max(f.0)), false, FIXED_ROUTE_BOUND)),
                None => near,
            }
        }
    }

    /// Resolves per-port pairs first and then `fixed_override` route latency for standalone RAW.
    pub(crate) fn standalone_fixed_override_raw(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
    ) -> Option<(Cycles, bool, &'static str)> {
        self.law
            .lookup_fixed_override(&prod.full_sig, Self::first_dest_kind(prod).or(Some(def.cell.kind())))?;
        self.query_hardware_law_detail(prod, def, cons, use_, Some(use_.port.is_guard()), true)
    }

    pub(crate) fn fixed_fp64_law(&self, pfs: &str, kr: &str, cfs: &str, cls: DepKind) -> Option<Cycles> {
        let proot = root_of(pfs);
        if !matches!(proot, "DADD" | "DMUL" | "DFMA" | "DSETP") || !is_fixed_fp64_arch(self.arch) {
            return None;
        }
        if cls != DepKind::Raw {
            return Some(8);
        }
        let croot = root_of(cfs);
        if proot == "DSETP" {
            let p14 = matches!(croot, "BRA" | "BRX" | "BRXU" | "JMP" | "JMX" | "VOTE" | "VOTEU" | "EXIT" | "BREAK");
            return Some(if kr.ends_with(".G") || p14 { 14 } else { 6 });
        }
        Some(if DSTORES.contains(&croot) { 7 } else { 8 })
    }

    pub(crate) fn bank_read_floor(&self, proot: &str, kind: &str, croot: &str, kr: &str) -> Option<(Cycles, bool)> {
        if !matches!(kind, "P" | "UP") || !BANK_READ_CONSUMERS.contains(&croot) || kr.ends_with(".G") {
            return None;
        }
        let measured = if self.arch == Arch::Sm103a {
            match proot {
                "R2P" => Some(5),
                "ISETP" | "FSETP" | "PLOP3" | "LOP3" | "IADD3" | "LEA" | "HSETP2" | "VOTE"
                | "UISETP" | "UR2UP" => Some(4),
                _ => None,
            }
        } else {
            None
        };
        Some(match measured {
            Some(v) => (v, true),
            None => (5, false),
        })
    }

    pub(crate) fn ur_class_min(&self, psk: &str, csk: &str) -> Option<(Cycles, &'static str)> {
        if !matches!(self.arch, Arch::Sm100a | Arch::Sm103a) {
            return None;
        }
        let proot = root_of(psk);
        let croot = root_of(csk);
        let mut v: Option<Cycles> = None;
        let is_tc = croot.starts_with("UTC")
            || croot.starts_with("UTMA")
            || matches!(croot, "UGETNEXTWORKID" | "LDTM" | "STTM");
        let is_ualu = matches!(
            proot,
            "UIADD3" | "ULEA" | "ULOP3" | "UIMAD" | "UPRMT" | "USHF" | "USEL"
        );
        if is_ualu {
            if is_tc {
                v = Some(if proot == "ULOP3" && croot == "UTCATOMSWS" {
                    12
                } else {
                    9
                });
            } else if croot == "SYNCS" {
                v = Some(if proot == "USHF" { 12 } else { 9 });
            } else if croot == "STS"
                && self.arch == Arch::Sm103a
                && matches!(proot, "ULEA" | "UIMAD")
            {
                v = Some(9);
            }
        } else if proot == "UMOV" && is_tc {
            v = Some(if croot == "UTCATOMSWS" {
                9
            } else if croot == "LDTM" {
                5
            } else {
                2
            });
        }
        if is_ualu {
            if let Some(cp) = self.pipe_str_of(csk) {
                if !matches!(
                    cp.as_str(),
                    "pipe_alu" | "pipe_fma" | "pipe_fmaheavy" | "pipe_uniform"
                ) {
                    let far = if cp == "pipe_cbu" { 10 } else { 9 };
                    if v.is_none_or(|x| x < far) {
                        return Some((far, "urfar"));
                    }
                }
            }
        }
        v.map(|val| (val, "urtc"))
    }

    pub(crate) fn mma_acc_contract(pfs: &str) -> Option<Cycles> {
        match pfs {
            "HMMA.16816.F16"
            | "HMMA.16816.F32"
            | "HMMA.16816.F32.BF16"
            | "HMMA.1684.F32.TF32"
            | "HMMA.1688.F16"
            | "QMMA.16832.F32.E4M3.E4M3"
            | "QMMA.16832.F32.E4M3.E5M2"
            | "QMMA.16832.F32.E5M2.E4M3" => Some(29),
            "IMMA.16832.S8.S8" => Some(27),
            "IMMA.16832.S8.S8.SAT" => Some(33),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn has_hardware_law(&self) -> bool {
        matches!(self.arch, Arch::Sm100a | Arch::Sm103a | Arch::Sm120a)
    }

    pub(crate) fn apply_class_eq_conflict(
        &self,
        is_waw: bool,
        pn: &str,
        cn: &str,
        mut v: Cycles,
    ) -> (Cycles, bool) {
        let mut raised = false;
        for sig in [pn, cn] {
            if let Some(mems) = self.class_eq_conflicts.get(sig) {
                let cv = if is_waw { mems.2 } else { mems.1 };
                if let Some(conf) = cv {
                    if conf > v {
                        v = conf;
                        raised = true;
                    }
                }
            }
        }
        (v, raised)
    }

    /// Fixed-latency WAW law (D156, `stall_laws.waw_law`, the reported case T15). `lowers`: the answer may lower a floor, so an
    /// op whose domain rests on inferred units gets none; a caller that only raises with it passes false.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fixed_waw_law_floor(
        &self,
        first_inst: Option<&TypedInst>,
        second_inst: Option<&TypedInst>,
        pfs: &str,
        cfs: &str,
        bank: &str,
        half: u8,
        lowers: bool,
    ) -> Option<Cycles> {
        if !matches!(bank, "R" | "UR") || half > 1 {
            return None;
        }
        let p_inst = first_inst?;
        let c_inst = second_inst?;
        if p_inst.latency_class != LatencyClass::Fixed || c_inst.latency_class != LatencyClass::Fixed {
            return None;
        }
        let proot = root_of(pfs);
        let croot = root_of(cfs);
        if proot.contains("MMA") || croot.contains("MMA") {
            return None;
        }
        let has_wide = |fs: &str| {
            fs.split('.')
                .skip(1)
                .any(|m| matches!(m, "64" | "U64" | "S64" | "WIDE"))
        };
        if has_wide(pfs)
            || has_wide(cfs)
            || (proot == "IMAD" && pfs.split('.').skip(1).any(|m| m == "HI"))
            || (croot == "IMAD" && cfs.split('.').skip(1).any(|m| m == "HI"))
        {
            return None;
        }
        if let Some(ref b) = self.bundle {
            if let Some(ref own) = b.waw_law_own_forms {
                if !own.contains(pfs) || !own.contains(cfs) {
                    return None;
                }
            }
        } else if matches!(self.arch, Arch::Sm89 | Arch::Sm90a) {
            return None;
        }
        if self.law.fixed_override_refused.contains(proot)
            || self.law.fixed_override_refused.contains(croot)
        {
            return None;
        }
        let multi_allowed = self.arch == Arch::Sm103a && pfs == "FADD2";
        let np = p_inst.defs().filter(|d| d.cell.kind().as_str() == bank).count();
        let nc = c_inst.defs().filter(|d| d.cell.kind().as_str() == bank).count();
        if nc != 1 || np == 0 || ((np != 1 || half == 1) && !multi_allowed) {
            return None;
        }

        let op_lat = |fs: &str, root: &str, as_prod: bool| -> Option<(Option<Cycles>, Option<Cycles>, Option<Cycles>, u8)> {
            if root == "VOTEU" {
                return None;
            }
            let dest_kind = Some(match bank {
                "UR" => RegKind::UR,
                "P" => RegKind::P,
                "UP" => RegKind::UP,
                _ => RegKind::R,
            });
            if let Some(ov) = self.law.lookup_fixed_override(fs, dest_kind) {
                let s_opt = ov.lat.and_then(|(v, m)| m.then_some(v));
                let x_opt = ov.latx.and_then(|(v, m)| m.then_some(v));
                let f_opt = ov.latf.and_then(|(v, m)| m.then_some(v));
                s_opt?;
                let steered = ov.steered
                    || (self.arch == Arch::Sm120a && matches!(root, "CS2R" | "MOV64IUR"));
                let dom = if bank == "UR" {
                    1
                } else if steered {
                    3
                } else if matches!(root, "DADD" | "DMUL" | "DFMA") {
                    4
                } else {
                    self.domain_of(fs).max(1)
                };
                if steered && self.law.forward_measured {
                    let cb = self.law.class_b_bound;
                    let idle = self.law.same_domain;
                    if as_prod {
                        return Some((
                            s_opt.map(|v| v.max(cb)),
                            x_opt.map(|v| v.max(cb)),
                            f_opt.map(|v| v.max(cb)),
                            dom,
                        ));
                    } else {
                        return Some((
                            s_opt.map(|v| v.min(idle)),
                            x_opt.map(|v| v.min(idle)),
                            f_opt.map(|v| v.min(idle)),
                            dom,
                        ));
                    }
                }
                return Some((s_opt, x_opt, f_opt, dom));
            }
            if bank == "UR" && root.starts_with('U') {
                if !self.law.pipe_map_rules.is_empty() {
                    if lowers {
                        if self.law_units_measured_of(fs).is_none() || self.is_raw_bound_form(fs) {
                            return None;
                        }
                    } else if !self
                        .law_units_of(fs)
                        .is_some_and(|u| u.iter().any(|s| s == "uniform"))
                    {
                        return None;
                    }
                }
                if lowers {
                    let s = self
                        .law
                        .uniform_to_u_measured
                        .filter(|_| self.law.uniform_raw_prods_u.as_ref().is_none_or(|m| m.is_measured(fs)))?;
                    let x = self
                        .law
                        .uniform_to_v_measured
                        .filter(|_| self.law.uniform_raw_prods_v.as_ref().is_none_or(|m| m.is_measured(fs)));
                    let f = self
                        .law
                        .uniform_to_f_measured
                        .filter(|_| self.law.uniform_raw_prods_f.as_ref().is_none_or(|m| m.is_measured(fs)));
                    return Some((Some(s), x, f, 1));
                } else {
                    let s = self.law.uniform_to_u?;
                    let x = self.law.uniform_to_v_entry.map(|(v, _)| v);
                    let f = self.law.uniform_to_f_entry.map(|(v, _)| v);
                    return Some((Some(s), x, f, 1));
                }
            }
            if bank == "R" {
                // The law never lowers by a form that no pipe rule names. Python's `resolve` takes such a form's
                // unit from the arch's pipe catalog, which this library does not load, and holds its class value
                // only as well as that unit's status, so `waw_law_latency` may answer nothing for it. The law's
                // `domains` lists say which class a root forwards in, not that its unit is measured: sm_89's name
                // FADD and LEA, its rules name neither, and the law lowered NVIDIA's mined FADD -> LEA floor of 7 to
                // 2 there. A law with no pipe map keeps the lists, as the uniform branch above does.
                if lowers && !self.law.pipe_map_rules.is_empty() {
                    let mods: Vec<&str> = fs.split('.').skip(1).collect();
                    if self.pipe_rule_of(root, &mods).is_none() {
                        return None;
                    }
                }
                let dom = if lowers { self.domain_measured_of(fs) } else { self.domain_of(fs) };
                if dom == 0 || dom >= 4 || !self.law.forward_measured {
                    return None;
                }
                let same = self.law.same_domain;
                let cross = self.law.cross_domain;
                let steered = dom == 3 && self.law.steered_class_b_supported;
                if steered {
                    let cb = self.law.class_b_bound;
                    if as_prod {
                        return Some((Some(same.max(cb)), Some(cross.max(cb)), None, 3));
                    } else {
                        return Some((Some(same), Some(cross.min(same)), None, 3));
                    }
                }
                return Some((Some(same), Some(cross), None, dom));
            }
            None
        };
        let (ps, px, pf, pdom) = op_lat(pfs, proot, true)?;
        let (cs, cx, cf, cdom) = op_lat(cfs, croot, false)?;
        let mut need = 1i32;
        for (pv, cv) in [(ps, cs), (px, cx), (pf, cf)] {
            match (pv, cv) {
                (Some(p), Some(c)) => need = need.max(p as i32 - c as i32 + 1),
                _ if bank == "UR" => return None,
                _ => {}
            }
        }
        if bank == "R" && (pdom != cdom || pdom == 3 || cdom == 3) {
            if let (Some(p), Some(c)) = (px, cs) {
                need = need.max(p as i32 - c as i32 + 1);
            }
            if let (Some(p), Some(c)) = (ps, cx) {
                need = need.max(p as i32 - c as i32 + 1);
            }
        }
        Some(need.clamp(1, Cycles::MAX as i32) as Cycles)
    }


    /// Detailed hardware timing law RAW lookup returning `(cycles, is_measured, law_rule)`.
    /// Mirrors `hardware_timing.py` for both Hardware lowering (`allow_raise_only_mma=false`)
    /// and `LAW_CLAMP` (`allow_raise_only_mma=true`, plus `guard_override` for `dual_use`).
    pub(crate) fn query_hardware_law_detail(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
        guard_override: Option<bool>,
        allow_raise_only_mma: bool,
    ) -> Option<(Cycles, bool, &'static str)> {
        if !self.has_hardware_law() || !self.law.has_law_entry {
            return None;
        }
        if prod.latency_class != LatencyClass::Fixed {
            return None;
        }
        let proot = prod.mnemonic.as_str();
        let croot = cons.mnemonic.as_str();
        if LAW_MMA_ROOTS.contains(&proot)
            || matches!(
                proot,
                "DMMA" | "HGMMA" | "QGMMA" | "BGMMA" | "IGMMA"
            )
        {
            return None;
        }
        if croot == "DMMA" && allow_raise_only_mma {
            if let Some(v) = self.law.to_dmma_val {
                return Some((v, false, "pair:to_dmma"));
            }
            return None;
        }
        if LAW_MMA_ROOTS.contains(&croot)
            || matches!(
                croot,
                "DMMA" | "HGMMA" | "QGMMA" | "BGMMA" | "IGMMA"
            )
        {
            return None;
        }
        let rk = use_.cell.kind();
        let use_is_guard = guard_override.unwrap_or_else(|| use_.port.is_guard());
        let prod_wide_hi = prod
            .full_sig
            .split('.')
            .any(|m| matches!(m, "WIDE" | "HI"));
        let cons_wide_hi = cons
            .full_sig
            .split('.')
            .any(|m| matches!(m, "WIDE" | "HI"));
        let prod_64 = prod
            .full_sig
            .split('.')
            .any(|m| matches!(m, "64" | "S64" | "U64"));
        let cons_64 = cons
            .full_sig
            .split('.')
            .any(|m| matches!(m, "64" | "S64" | "U64"));
        let prod_wide = prod_wide_hi || prod_64 || prod.full_sig.split('.').any(|m| m == "F64");
        let cons_wide = cons_wide_hi || cons_64 || cons.full_sig.split('.').any(|m| m == "F64");
        let psk = norm_lop3(&prod.sig_key);
        let csk = norm_lop3(&cons.sig_key);

        let lsu_pkey = {
            let mut mods_keep = Vec::new();
            for m in prod.full_sig.split('.').skip(1) {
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
                        | "IADD"
                ) {
                    mods_keep.push(m);
                }
            }
            if mods_keep.is_empty() {
                proot.to_string()
            } else {
                format!("{proot}.{}", mods_keep.join("."))
            }
        };
        let lsu_pkey_norm = norm_lop3(&lsu_pkey);

        let lsu_ckey = {
            let mut mods_keep = Vec::new();
            for m in cons.full_sig.split('.').skip(1) {
                if matches!(
                    m,
                    "64" | "S64"
                        | "U64"
                        | "128"
                        | "U8"
                        | "S8"
                        | "U16"
                        | "S16"
                        | "256"
                        | "F64"
                        | "CAS"
                        | "CAST"
                        | "POPC"
                        | "ARRIVE"
                ) {
                    mods_keep.push(m);
                }
            }
            if mods_keep.is_empty() {
                croot.to_string()
            } else {
                format!("{croot}.{}", mods_keep.join("."))
            }
        };

        // `resolve._pair_candidates` builds a half pair's key parts with the modifiers the table's `_key` names.
        let half_key = &self.law.half_pair_key;
        let half_pkey = pair_key(&prod.full_sig, &half_key.producer);
        let half_ckey = pair_key(&cons.full_sig, &half_key.consumer);

        let off_p = match def.port {
            PortId::Dst { word, .. } => word,
            _ => 0,
        };
        // It keys a half pair by the word it reads, `h{off}`, whatever the word: the producer's result word when
        // the producer's key part keeps one of the `_key`'s wide modifiers or the read is the result's second word,
        // else the reader's word.
        let prod_is_64_wide =
            half_pkey.split('.').skip(1).any(|m| half_key.wide.iter().any(|w| w.as_str() == m)) || off_p == 1;

        let drole = def.role_tag();

        let combine_cands = |a: Option<(Cycles, bool, &'static str)>,
                             b: Option<(Cycles, bool, &'static str)>|
         -> Option<(Cycles, bool, &'static str)> {
            match (a, b) {
                (Some((va, ma, ra)), Some((vb, mb, rb))) => {
                    let vmax = va.max(vb);
                    let meas = va == vb && ma && mb;
                    let rule = if vb > va { rb } else { ra };
                    Some((vmax, meas, rule))
                }
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            }
        };

        let is_cs2r_64 = proot == "CS2R"
            && prod.full_sig != "CS2R.32"
            && prod
                .defs()
                .filter(|d| {
                    matches!(
                        d.cell,
                        sass_ir::CellId::Reg(_) | sass_ir::CellId::UReg(_)
                    )
                })
                .count()
                > 1;
        let wide_applies = prod_64
            || cons_64
            || prod.full_sig.split('.').any(|m| m == "F64")
            || cons.full_sig.split('.').any(|m| m == "F64")
            || proot == "MOV64IUR"
            || is_cs2r_64;

        let find_half_cand = |want_crole: &str, role_off_c: u8| -> Option<(Cycles, bool, &'static str)> {
            let role_h_off = if prod_is_64_wide { off_p } else { role_off_c };
            self.law
                .half_pairs
                .get(&format!("{half_pkey}|{half_ckey}|h{role_h_off}"))
                .and_then(|e| {
                    eval_pair_entry(
                        e,
                        &prod.full_sig,
                        &cons.full_sig,
                        &drole,
                        Some(want_crole),
                        false,
                    )
                })
                .map(|(v, m)| (v, m, "pair:half_pairs"))
        };

        let find_lsu_cell = |slot: &str| -> Option<Cycles> {
            let pclass = cell_producer_class(&self.law, &prod.full_sig, true)?;
            if let Some(rt) = lsu_reader_route(&cons.full_sig, slot) {
                if let Some(&v) = self.law.lsu_cells.get(&(pclass.to_string(), rt)) {
                    return Some(v);
                }
            }
            if slot == "address_ur_hi" {
                if let Some(rt) = lsu_reader_route(&cons.full_sig, "address") {
                    if let Some(&v) = self.law.lsu_cells.get(&(pclass.to_string(), rt)) {
                        return Some(v);
                    }
                }
            }
            None
        };

        // Hardware never lowers by an override restricted to one destination kind: `resolve._dest_kind` reads the
        // printed first destination, and the decoder drops a printed PT, so a later result can match an override
        // Python rejects. The law clamp and the standalone query keep the override's own flag.
        let override_keeps_measured = || allow_raise_only_mma || self.has_fixed_override(&prod.full_sig);

        let pd_r = self.domain_of(&prod.full_sig);
        let cd_raw_r = self.domain_of(&cons.full_sig);
        let ready_fixed_cross_fallback = || -> Option<(Cycles, bool, &'static str)> {
            if pd_r == 0 || pd_r >= 4 {
                return None;
            }
            let mut v = self.law.cross_domain;
            let mut rule = "raw_cross";
            if prod_wide_hi {
                v = v.max(self.law.same_domain).max(self.law.cross_domain);
                rule = "wide_producer";
            }
            if pd_r == 3 || cd_raw_r == 3 {
                v = v.max(self.law.class_b_bound);
                rule = "class_b_bound";
            }
            if wide_applies {
                if let Some(wb) = self.law.wide_bound {
                    if wb >= v {
                        rule = "wide_bound";
                    }
                    v = v.max(wb);
                }
            }
            Some((v, false, rule))
        };

        match rk {
            RegKind::R => {
                if proot == "R2UR" && croot.starts_with('U') {
                    return self
                        .law
                        .lookup_fixed_override(&prod.full_sig, Self::first_dest_kind(prod).or(Some(def.cell.kind())))
                        .and_then(|fo| fo.lat)
                        .map(|(v, m)| (v, m && override_keeps_measured(), "pair:r2ur"));
                }

                let roles = python_src_roles_for_use(cons, use_);
                let has_desc = cons.accesses.iter().any(|a| a.flags.contains(AccessFlags::DESCRIPTOR));
                let has_demoted_dst = roles.iter().any(|&(ctx, slot, _)| {
                    ctx == 'D' && slot == 0 && !matches!(use_.port, PortId::Src { op: 0, .. })
                });

                enum RoleEval {
                    Hit((Cycles, bool, &'static str)),
                    Miss,
                    HwBlocked,
                }

                let eval_pair_role = |r_ctx: char, r_slot: u8, r_off_c: u8| -> RoleEval {
                    let eff_slot = if matches!(
                        croot,
                        "ST" | "STG" | "STS" | "STL" | "REDG" | "ATOM" | "ATOMG" | "ATOMS"
                    ) && has_desc
                        && r_ctx == 'D'
                        && r_slot == 2
                    {
                        1
                    } else {
                        r_slot
                    };
                    let role_tag = format!("{r_ctx}{eff_slot}h{r_off_c}");
                    let half_cand = find_half_cand(&role_tag, r_off_c);

                    if r_ctx == 'A' {
                        let slot = if r_off_c > 0 { "address_hi" } else { "address" };
                        // On Blackwell, lsu_pairs/lsu_cells address values below Beat-0
                        // latency (4 on sm_120a, 5 on sm_100a/sm_103a) hold only when the
                        // collector first spends a beat on a live non-RZ vector data
                        // register (stores/atomics) and on the high word of a 64-bit
                        // vector address (LD/LDG/ST/STG). When those registers are RZ or
                        // absent (e.g. STS [R], RZ, STG [R.64], RZ, ATOMS.POPC,
                        // ATOMS [R], RZ, or 32-bit [R.U32+UR] global ops), Hardware mode
                        // refuses to lower below the NVIDIA floor.
                        if !allow_raise_only_mma && slot == "address" {
                            let is_store_or_atom = matches!(
                                croot,
                                "ST" | "STG" | "STS" | "STL" | "RED" | "REDG" | "ATOM" | "ATOMG" | "ATOMS"
                            );
                            let is_global_mem = matches!(croot, "LD" | "LDG" | "ST" | "STG");
                            let has_live_vec_data = cons.accesses.iter().any(|a| {
                                a.kind == sass_ir::AccessKind::Use
                                    && !a.flags.contains(AccessFlags::ADDRESS)
                                    && !a.flags.contains(AccessFlags::DESCRIPTOR)
                                    && !a.port.is_guard()
                                    && matches!(a.cell, sass_ir::CellId::Reg(_))
                            });
                            let has_64_r_addr = cons.accesses.iter().any(|a| {
                                a.kind == sass_ir::AccessKind::Use
                                    && a.flags.contains(AccessFlags::ADDRESS)
                                    && matches!(a.cell, sass_ir::CellId::Reg(_))
                                    && matches!(a.port, PortId::Addr { word, .. } if word > 0)
                            });
                            if (is_store_or_atom && !has_live_vec_data)
                                || (is_global_mem && !has_64_r_addr)
                            {
                                return RoleEval::HwBlocked;
                            }
                        }
                        if let Some(cv) = find_lsu_cell(slot) {
                            if let Some((hv, hm, hr)) = half_cand {
                                if hv > cv {
                                    return RoleEval::Hit((hv, hm, hr));
                                }
                            }
                            return RoleEval::Hit((cv, true, "cell:lsu"));
                        }
                        let lsu_cand = self
                            .law
                            .lsu_pairs
                            .get(&format!("{lsu_pkey_norm}|{lsu_ckey}|{slot}"))
                            .or_else(|| {
                                (lsu_ckey == croot && lsu_pkey_norm == proot)
                                    .then(|| self.law.lsu_pairs.get(&format!("{proot}|{croot}|{slot}")))
                                    .flatten()
                            })
                            .and_then(|e| {
                                eval_pair_entry(e, &prod.full_sig, &cons.full_sig, &drole, None, false)
                            })
                            .map(|(v, m)| (v, m, "pair:lsu_pairs"));
                        match combine_cands(half_cand, lsu_cand) {
                            Some(ans) => RoleEval::Hit(ans),
                            None => RoleEval::Miss,
                        }
                    } else if croot == "SHFL" {
                        let slot = if r_ctx == 'D' && r_off_c == 0 {
                            match eff_slot {
                                0 => Some("data"),
                                1 => Some("lane"),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if !allow_raise_only_mma && slot == Some("lane") {
                            let has_live_shfl_data = has_demoted_dst
                                || cons.accesses.iter().any(|a| {
                                    a.kind == sass_ir::AccessKind::Use
                                        && matches!(a.cell, sass_ir::CellId::Reg(_))
                                        && matches!(a.port, PortId::Src { op: 0, .. })
                                });
                            if !has_live_shfl_data {
                                return RoleEval::HwBlocked;
                            }
                        }
                        if let Some(cv) = slot.and_then(find_lsu_cell) {
                            if let Some((hv, hm, hr)) = half_cand {
                                if hv > cv {
                                    return RoleEval::Hit((hv, hm, hr));
                                }
                            }
                            return RoleEval::Hit((cv, true, "cell:lsu"));
                        }
                        let lsu_cand = slot
                            .and_then(|sl| {
                                self.law
                                    .lsu_pairs
                                    .get(&format!("{lsu_pkey_norm}|SHFL|{sl}"))
                                    .or_else(|| {
                                        (lsu_pkey_norm == proot)
                                            .then(|| self.law.lsu_pairs.get(&format!("{proot}|SHFL|{sl}")))
                                            .flatten()
                                    })
                            })
                            .and_then(|e| {
                                eval_pair_entry(e, &prod.full_sig, &cons.full_sig, &drole, None, false)
                            })
                            .map(|(v, m)| (v, m, "pair:lsu_pairs"));
                        match combine_cands(half_cand, lsu_cand) {
                            Some(ans) => RoleEval::Hit(ans),
                            None => RoleEval::Miss,
                        }
                    } else if matches!(
                        croot,
                        "ST" | "STG" | "STS" | "STL" | "REDG" | "ATOM" | "ATOMG" | "ATOMS"
                    ) {
                        let data_slot = match r_off_c {
                            0 => Some("data"),
                            1 => Some("data|u1"),
                            2 => Some("data|u2"),
                            3 => Some("data|u3"),
                            _ => None,
                        };
                        if let Some(cv) = data_slot.and_then(find_lsu_cell) {
                            if let Some((hv, hm, hr)) = half_cand {
                                if hv > cv {
                                    return RoleEval::Hit((hv, hm, hr));
                                }
                            }
                            return RoleEval::Hit((cv, true, "cell:lsu"));
                        }
                        let lsu_cand = data_slot.and_then(|sl| {
                            self.law
                                .lsu_pairs
                                .get(&format!("{lsu_pkey_norm}|{lsu_ckey}|{sl}"))
                                .or_else(|| {
                                    (lsu_ckey == croot && lsu_pkey_norm == proot)
                                        .then(|| self.law.lsu_pairs.get(&format!("{proot}|{croot}|{sl}")))
                                        .flatten()
                                })
                                .and_then(|e| {
                                    eval_pair_entry(e, &prod.full_sig, &cons.full_sig, &drole, None, false)
                                })
                                .map(|(v, m)| (v, m, "pair:lsu_pairs"))
                        });
                        match combine_cands(half_cand, lsu_cand) {
                            Some(ans) => RoleEval::Hit(ans),
                            None => RoleEval::Miss,
                        }
                    } else {
                        let cb_cand = if cons_64 {
                            [
                                format!("{psk}|{csk}"),
                                format!("{lsu_pkey_norm}|{csk}"),
                                format!("{lsu_pkey_norm}|{lsu_ckey}"),
                                format!("{psk}|{lsu_ckey}"),
                            ]
                            .into_iter()
                            .find_map(|ck| self.law.class_b_pairs.get(&ck))
                        } else {
                            [
                                format!("{psk}|{csk}"),
                                format!("{lsu_pkey_norm}|{csk}"),
                                format!("{lsu_pkey_norm}|{croot}"),
                                format!("{psk}|{croot}"),
                            ]
                            .into_iter()
                            .find_map(|ck| self.law.class_b_pairs.get(&ck))
                        }
                        .and_then(|e| {
                            eval_pair_entry(
                                e,
                                &prod.full_sig,
                                &cons.full_sig,
                                &drole,
                                Some(&role_tag),
                                true,
                            )
                        })
                        .map(|(v, m)| (v, m, "pair:class_b_pairs"));
                        match combine_cands(half_cand, cb_cand) {
                            Some(ans) => RoleEval::Hit(ans),
                            None => RoleEval::Miss,
                        }
                    }
                };

                // `pair_readiness_of` requires every consumer read role of this register to have a pair table
                // answer; if any role misses, the pair tier answers None and `_ready_fixed` decides. Across roles it
                // takes the largest value with the rule of the first role that gave it, measured only when every
                // role is (`weakest`), so two measured roles that differ stay measured.
                let mut pair_best: Option<(Cycles, bool, &'static str)> = None;
                let mut all_hit = !roles.is_empty();
                let mut hw_blocked = false;
                for &(r_ctx, r_slot, r_off_c) in &roles {
                    match eval_pair_role(r_ctx, r_slot, r_off_c) {
                        RoleEval::Hit((v, m, r)) => {
                            pair_best = Some(match pair_best {
                                Some((bv, bm, _br)) if v > bv => (v, bm && m, r),
                                Some((bv, bm, br)) => (bv, bm && m, br),
                                None => (v, m, r),
                            });
                        }
                        RoleEval::HwBlocked => {
                            all_hit = false;
                            hw_blocked = true;
                            break;
                        }
                        RoleEval::Miss => {
                            all_hit = false;
                            break;
                        }
                    }
                }
                if all_hit {
                    if let Some(ans) = pair_best {
                        return Some(ans);
                    }
                }
                if hw_blocked {
                    return None;
                }
                if use_.flags.contains(AccessFlags::ADDRESS)
                    || croot == "SHFL"
                    || matches!(
                        croot,
                        "ST" | "STG" | "STS" | "STL" | "REDG" | "ATOM" | "ATOMG" | "ATOMS"
                    )
                {
                    if allow_raise_only_mma {
                        return self
                            .fixed_override_raw_route(prod, def, cons, use_)
                            .or_else(ready_fixed_cross_fallback);
                    } else if croot != "SHFL" && (prod_64 || cons_64) && pd_r != 0 {
                        return self.law.wide_bound.map(|wb| (wb, false, "wide_bound"));
                    } else {
                        return None;
                    }
                }
                {
                    if (allow_raise_only_mma || self.cons_on_fixed(cons))
                        && self
                            .law
                            .lookup_fixed_override(
                                &prod.full_sig,
                                Self::first_dest_kind(prod).or(Some(def.cell.kind())),
                            )
                            .is_some()
                    {
                        // Hardware lowers by the route only for a reader its pipe rule puts on fixed units and a
                        // producer whose pipe rule names its units. Python's `on_fixed` and `_read_domain` read the
                        // resolved units, which a form no rule names takes from the pipe catalog this library does not
                        // load, so where either has no rule Rust may read the cross-domain route where Python reads the
                        // same-domain one, or the reverse. It lowers only by an override that names no destination
                        // kind: `resolve._dest_kind` reads the printed first destination, and the decoder drops a
                        // printed PT, so a later R result can match an override Python rejects. The law clamp keeps
                        // the route's own flag.
                        let keep_measured = allow_raise_only_mma
                            || (self.cons_units_fixed(cons)
                                && self.law_units_of(&prod.full_sig).is_some_and(|u| !u.is_empty())
                                && self.has_fixed_override(&prod.full_sig));
                        return self
                            .fixed_override_raw_route(prod, def, cons, use_)
                            .map(|(v, meas, rule)| (v, meas && keep_measured, rule));
                    }
                    let pd = pd_r;
                    let cd_raw = cd_raw_r;
                    if !prod_wide
                        && !cons_wide
                        && pd != 3
                        && cd_raw != 3
                        && self.law.xu_producers.contains(proot)
                        && self.law.xu_consumers.contains(croot)
                    {
                        // resolve caps a far read's class value by the producer's pipe status too
                        let meas = pd != 0
                            && self.domain_measured_of(&prod.full_sig) == pd
                            && !self.is_raw_bound_form(&prod.full_sig);
                        return self.law.to_xu_val.map(|v| (v, meas, "pair:to_xu"));
                    }
                    let cons_pipe = self.pipe_str_of(&cons.full_sig);
                    let cons_is_xu = self.law.xu_consumers.contains(croot)
                        || cons_pipe.as_deref() == Some("pipe_xu");
                    if cons_is_xu && pd != 0 && pd < 4 {
                        if let Some(base_v) = self.law.to_xu_val {
                            let cd = cd_raw;
                            let mut v = base_v;
                            let mut meas = self.law.xu_producers.contains(proot)
                                && self.law.xu_consumers.contains(croot)
                                && self.domain_measured_of(&prod.full_sig) == pd
                                && !self.is_raw_bound_form(&prod.full_sig);
                            let mut rule = "raw_far";
                            if prod_wide_hi {
                                v = v.max(self.law.same_domain).max(self.law.cross_domain);
                                meas = false;
                                rule = "wide_producer";
                            }
                            if pd == 3 || cd == 3 {
                                v = v.max(self.law.class_b_bound);
                                meas = false;
                                rule = "class_b_bound";
                            }
                            if wide_applies {
                                if let Some(wb) = self.law.wide_bound {
                                    v = v.max(wb);
                                    meas = false;
                                    rule = "wide_bound";
                                }
                            }
                            return Some((v, meas, rule));
                        }
                    }
                    let cd = if croot == "R2UR" { 1 } else { cd_raw };
                    if croot == "RET" && pd != 0 {
                        let mut v = if pd == 3 {
                            self.law.cross_domain.max(self.law.class_b_bound)
                        } else {
                            self.law.cross_domain
                        };
                        if prod_64 {
                            if let Some(wb) = self.law.wide_bound {
                                v = v.max(wb);
                            }
                        }
                        return Some((v, false, "raw_cross"));
                    }
                    if pd != 0
                        && pd < 4
                        && (cd != 0
                            || matches!(cons_pipe.as_deref(), Some("pipe_adu" | "pipe_xu"))
                            || matches!(croot, "REDUX" | "MATCH" | "POPC" | "I2F" | "F2I"))
                        && !DOPS_C.contains(&croot)
                        && !matches!(
                            croot,
                            "MUFU"
                                | "BRA"
                                | "CALL"
                                | "EXIT"
                                | "BSSY"
                                | "BSYNC"
                                | "LD"
                                | "LDG"
                                | "LDS"
                                | "LDL"
                                | "LDC"
                                | "LDCU"
                                | "ST"
                                | "STG"
                                | "STS"
                                | "STL"
                                | "SHFL"
                                | "ATOM"
                                | "ATOMG"
                                | "ATOMS"
                                | "RED"
                                | "REDG"
                        )
                    {
                        let (mut v, mut meas, mut rule) = if pd == cd {
                            (self.law.same_domain, self.law.forward_measured, "raw_same")
                        } else {
                            (
                                self.law.cross_domain,
                                self.law.forward_measured && cd != 0 && cd < 4,
                                "raw_cross",
                            )
                        };
                        // a producer whose domain rests on inferred units gives the class value as a bound only;
                        // resolve.py caps it by the producer's pipe status alone (the consumer only picks the route)
                        if cons_wide_hi
                            || self.domain_measured_of(&prod.full_sig) != pd
                            || self.is_raw_bound_form(&prod.full_sig)
                        {
                            meas = false;
                        }
                        if prod_wide_hi {
                            v = v.max(self.law.same_domain).max(self.law.cross_domain);
                            meas = false;
                            rule = "wide_producer";
                        }
                        if pd == 3 || cd == 3 {
                            v = v.max(self.law.class_b_bound);
                            meas = false;
                            rule = "class_b_bound";
                        }
                        if wide_applies {
                            if let Some(wb) = self.law.wide_bound {
                                if !meas || wb >= v {
                                    rule = "wide_bound";
                                    meas = false;
                                }
                                v = v.max(wb);
                            }
                        }
                        Some((v, meas, rule))
                    } else if allow_raise_only_mma
                        && pd != 0
                        && pd < 4
                        && !DOPS_C.contains(&croot)
                        && matches!(
                            croot,
                            "BRX"
                                | "BRXU"
                                | "JMX"
                                | "JMXU"
                                | "CALL"
                                | "WARPSYNC"
                                | "BAR"
                                | "BSSY"
                                | "BSYNC"
                                | "NANOSLEEP"
                                | "BPT"
                                | "KILL"
                        )
                    {
                        let mut v = self.law.cross_domain;
                        let mut rule = "raw_cross";
                        if prod_wide_hi {
                            v = v.max(self.law.same_domain).max(self.law.cross_domain);
                            rule = "wide_producer";
                        }
                        if pd == 3 {
                            v = v.max(self.law.class_b_bound);
                            rule = "class_b_bound";
                        }
                        if wide_applies {
                            if let Some(wb) = self.law.wide_bound {
                                if wb >= v {
                                    rule = "wide_bound";
                                }
                                v = v.max(wb);
                            }
                        }
                        Some((v, false, rule))
                    } else if allow_raise_only_mma
                        && pd != 0
                        && pd < 4
                        && self.law.to_xu_val.is_none()
                        && (cons_is_xu
                            || self.law_units_of(&cons.full_sig).is_some_and(|u| u.iter().any(|s| s.as_str() == "xu")))
                    {
                        // An xu reader where the law has no `forward.to_xu` (sm_100a): resolve gives the producer no
                        // far route, so `_ready_fixed` reads it by the forwarding class, raw_same where `_read_domain`
                        // puts both rows in one domain and raw_cross otherwise (an xu reader's domain is "none"),
                        // raised by the wide-producer, class-B and 64-bit bounds. The reader is off fixed units, so
                        // the answer is an inferred bound (consumer_unmeasured) that only the law clamp admits: FSEL ->
                        // MUFU.LG2 holds at sm_100a's raw_cross 5, as NVIDIA's class floor of 4 needs a clean window
                        // of the read itself.
                        let rp = self.read_domain_of(&prod.full_sig);
                        let same = rp != 0 && rp == self.read_domain_of(&cons.full_sig);
                        let (mut v, mut rule) = if same {
                            (self.law.same_domain, "raw_same")
                        } else {
                            (self.law.cross_domain, "raw_cross")
                        };
                        if prod_wide_hi {
                            v = v.max(self.law.same_domain).max(self.law.cross_domain);
                            rule = "wide_producer";
                        }
                        if self.law.class_b_roots.contains(proot) || self.law.class_b_roots.contains(croot) {
                            v = v.max(self.law.class_b_bound);
                            rule = "class_b_bound";
                        }
                        if wide_applies {
                            if let Some(wb) = self.law.wide_bound {
                                v = v.max(wb);
                                rule = "wide_bound";
                            }
                        }
                        Some((v, false, rule))
                    } else if allow_raise_only_mma && pd != 0 && pd < 4 && !DOPS_C.contains(&croot) {
                        ready_fixed_cross_fallback()
                    } else {
                        None
                    }
                }
            }
            RegKind::P => {
                if prod.latency_class != sass_ir::LatencyClass::Fixed || proot == "DSETP" {
                    return None;
                }
                let is_guard_read = use_is_guard
                    || self.law.pred_guard_readers.contains(croot)
                    || CANONICAL_PRED_GUARD_READERS.contains(&croot);
                // T7: empty pred_measured_prods must NOT treat predicate reads as Measured.
                let raw_bound_prod = self.is_raw_bound_form(&prod.full_sig);
                let prod_ok = !raw_bound_prod
                    && !self.law.pred_measured_prods.is_empty()
                    && (self.law.pred_measured_prods.contains(proot)
                        || self.law.pred_measured_prods.contains(psk));
                if use_is_guard {
                    let v = if prod_64 {
                        self.law.pred_guard64.unwrap_or(self.law.pred_guard)
                    } else {
                        self.law.pred_guard
                    };
                    Some((v, prod_ok, "pred_guard"))
                } else if is_guard_read {
                    let v = if prod_64 {
                        self.law.pred_guard64.unwrap_or(self.law.pred_guard)
                    } else {
                        self.law.pred_guard
                    };
                    let gr_meas = prod_ok && self.law.pred_guard_readers.contains(croot);
                    Some((v, gr_meas, "guard_read"))
                } else {
                    // resolve._ready_pred: a 64-bit producer takes no producer pair.
                    let prod_pair = if prod_64 {
                        None
                    } else {
                        pred_producer_pair(&self.law.pred_data_prod_pairs, &prod.full_sig, &cons.full_sig)
                    };
                    if let Some((v, item_meas)) = prod_pair {
                        Some((v, !raw_bound_prod && item_meas, "pred_data_producer_pair"))
                    } else if let Some(&(lo, hi, item_meas)) = self
                        .law
                        .pred_data_pairs
                        .get(csk)
                        .or_else(|| self.law.pred_data_pairs.get(croot))
                    {
                        let v_opt = if prod_64 {
                            hi.or(self.law.pred_data64).or(lo)
                        } else {
                            lo
                        };
                        v_opt.map(|v| (v, prod_ok && item_meas, "pred_data"))
                    } else {
                        // L8: the loader refuses a pred_data of Cycles::MAX, so pred_data + 1 never saturates.
                        let v = if prod_64 {
                            self.law.pred_data64.unwrap_or(self.law.pred_data.saturating_add(1))
                        } else {
                            self.law.pred_data
                        };
                        Some((v, false, "pred_data"))
                    }
                }
            }
            RegKind::UP => {
                if !self.law.upred_measured_prods.contains(proot) {
                    None
                } else if proot == "VOTEU" {
                    let v_opt = if croot == "BRA" && use_is_guard {
                        self.law.upred_voteu_bra
                    } else if use_is_guard {
                        self.law.upred_voteu_guard
                    } else if self.law.upred_chain_cons.contains(croot) {
                        self.law.upred_voteu_chain
                    } else if self.law.upred_data_cons.contains(croot) {
                        self.law.upred_voteu_data
                    } else {
                        None
                    };
                    v_opt.map(|v| (v, true, "upred_voteu"))
                } else if croot == "BRA" && use_is_guard {
                    Some((self.law.upred_bra, true, "upred_bra"))
                } else if use_is_guard {
                    // every guard read takes the guard law (Python's _ready_upred), measured only for a listed consumer
                    Some((self.law.upred_guard, self.law.upred_guard_cons.contains(croot), "upred_guard"))
                } else if self.law.upred_chain_cons.contains(croot) {
                    Some((self.law.upred_chain, true, "upred_chain"))
                } else if self.law.upred_data_cons.contains(croot) {
                    Some((self.law.upred_data, true, "upred_data"))
                } else {
                    None
                }
            }
            RegKind::UR => {
                if use_.flags.contains(AccessFlags::ADDRESS) {
                    let slot = if matches!(use_.port, PortId::Addr { word, .. } if word > 0) {
                        "address_ur_hi"
                    } else {
                        "address"
                    };
                    if let Some(cv) = find_lsu_cell(slot) {
                        return Some((cv, true, "cell:lsu"));
                    }
                    if proot == "R2UR" {
                        if let Some(ans) = self
                            .law
                            .lsu_pairs
                            .get(&format!("{lsu_pkey_norm}|{lsu_ckey}|address"))
                            .or_else(|| {
                                (lsu_ckey == croot && lsu_pkey_norm == proot)
                                    .then(|| self.law.lsu_pairs.get(&format!("{proot}|{croot}|address")))
                                    .flatten()
                            })
                            .and_then(|e| {
                                eval_pair_entry(
                                    e,
                                    &prod.full_sig,
                                    &cons.full_sig,
                                    &drole,
                                    None,
                                    false,
                                )
                            })
                            .map(|(v, m)| (v, m, "pair:lsu_pairs"))
                        {
                            return Some(ans);
                        }
                    }
                }
                let cons_units = self.law_units_of(&cons.full_sig);
                let prod_units = self.law_units_of(&prod.full_sig);
                let has_pipe_map = !self.law.pipe_map_rules.is_empty();
                let cons_is_uniform = if has_pipe_map {
                    cons_units.is_some_and(|u| u.iter().any(|s| s == "uniform"))
                } else {
                    self.pipe_str_of(&cons.full_sig).as_deref() == Some("pipe_uniform")
                        || matches!(
                            croot,
                            "UMOV"
                                | "UIADD3"
                                | "UIADD"
                                | "UIMAD"
                                | "ULOP3"
                                | "USHF"
                                | "ULEA"
                                | "USEL"
                                | "UPLOP3"
                                | "UISETP"
                                | "UFLO"
                                | "UPOPC"
                                | "UBREV"
                                | "UIMNMX"
                                | "UPRMT"
                                | "USGXT"
                                | "UBMSK"
                                | "UVIADD"
                                | "UVIMNMX"
                        )
                };
                let cons_on_fixed = if has_pipe_map {
                    cons_units.is_some_and(|u| {
                        u.iter()
                            .any(|s| matches!(s.as_str(), "alu" | "fma" | "fmaheavy" | "uniform"))
                    })
                } else {
                    cons_is_uniform || matches!(self.domain_of(&cons.full_sig), 1..=3)
                };
                let prod_is_uniform = if has_pipe_map {
                    prod_units.is_some_and(|u| u.iter().any(|s| s == "uniform"))
                } else {
                    U2V_PRODUCERS.contains(&proot)
                        || self.pipe_str_of(&prod.full_sig).as_deref() == Some("pipe_uniform")
                };
                let raw_bound_prod = self.is_raw_bound_form(&prod.full_sig);
                // A uniform route's answer is measured only for a producer its `raw_producers` list names, with
                // measured units: the producer's evidence decides, as in resolve's `_ready_fixed`, and the
                // consumer's units only pick the route. A consumer term would mark the answer unmeasured, and the
                // LAW_CLAMP path clamps an unmeasured answer by the class floor, which can lower it (UIADD3 into
                // UVIADD on sm_103a).
                let uniform_measured = |prods: &Option<FormsCapSpec>| {
                    prods.as_ref().is_none_or(|s| s.is_measured(&prod.full_sig))
                        && (!has_pipe_map || self.law_units_measured_of(&prod.full_sig).is_some())
                        && !raw_bound_prod
                };
                let cons_has_unit = if let Some(u) = cons_units {
                    !u.is_empty()
                } else {
                    self.pipe_str_of(&cons.full_sig).is_some()
                        || !matches!(cons.pipe, sass_ir::PipeClass::Unknown | sass_ir::PipeClass::Fe)
                };
                // A UR result with a `fixed_overrides` entry of its own (R2UR, UMOV, VOTEU's UR result) is read by
                // that entry alone, as `resolve` builds `raw_same`, `raw_cross` and `raw_far` from it and never falls
                // through to the uniform class values (4 into uniform, 6 into vector, 8 into far readers), which were
                // measured on other producers. R2UR has no class route, so without an entry it has no answer.
                let fo = self
                    .law
                    .lookup_fixed_override(&prod.full_sig, Self::first_dest_kind(prod).or(Some(def.cell.kind())));
                if proot == "R2UR" && fo.is_none() {
                    return None;
                }
                if let Some(fo) = fo {
                    let kept = override_keeps_measured();
                    let lat = fo.lat.map(|(v, m)| (v, m && kept));
                    let latx = fo.latx.map(|(v, m)| (v, m && kept));
                    let latf = fo.latf.map(|(v, m)| (v, m && kept));
                    let same_tag = match proot {
                        "R2UR" => "pair:r2ur",
                        "UMOV" => "pair:umov",
                        _ => "pair:fixed_override",
                    };
                    if cons_is_uniform {
                        return lat.map(|(v, m)| (v, m, same_tag));
                    } else if cons_on_fixed {
                        // Python's raw_cross reads the entry's latx alone, so with none there is no answer: the
                        // same-domain latency must not stand in, measured, for a cross-domain read.
                        return latx.map(|(v, m)| (v, m, "raw_cross"));
                    } else if fo.latf_present {
                        // `resolve._ready_fixed`'s far route: the entry's latf, and nothing where the law leaves it
                        // unknown (VOTEU's far read), so NVIDIA's own spacing decides the floor there.
                        return match latf {
                            Some((v, m)) if cons_has_unit || self.law.uniform_far_consumers.contains(croot) => {
                                Some((v, m && self.uniform_far_measured(prod, cons), "raw_far"))
                            }
                            _ => None,
                        };
                    } else {
                        return latx.map(|(v, _)| (v, false, "raw_cross"));
                    }
                }
                if croot == "UMOV" {
                    if let Some(v) = self.law.to_umov_val {
                        let word = match def.port {
                            PortId::Dst { word, .. } => word,
                            _ => 0,
                        };
                        let cons_ok = self.law.to_umov_cons.contains(&cons.full_sig);
                        let prod_ok = self.law.to_umov_prods.contains(&prod.full_sig);
                        let word_ok = self
                            .law
                            .to_umov_timed_words
                            .get(&prod.full_sig)
                            .is_none_or(|ws| ws.contains(&word));
                        return Some((v, cons_ok && prod_ok && word_ok, "pair:to_umov"));
                    }
                }
                if cons_is_uniform && (prod_is_uniform || proot.starts_with('U')) {
                    self.law
                        .uniform_to_u_entry
                        .map(|(v, m)| (v, m && uniform_measured(&self.law.uniform_raw_prods_u), "uniform_u2u"))
                } else if prod_is_uniform || U2V_PRODUCERS.contains(&proot) {
                    if cons_is_uniform {
                        self.law
                            .uniform_to_u_entry
                            .map(|(v, m)| (v, m && uniform_measured(&self.law.uniform_raw_prods_u), "uniform_u2u"))
                    } else if cons_on_fixed {
                        // `cons_on_fixed` already chose this route; a fixed-override consumer (MOV64IUR on sm_120a)
                        // has domain 0 yet takes the producer's CONFIRMED value, as `_ready_fixed` gives it
                        self.law
                            .uniform_to_v_entry
                            .map(|(v, m)| (v, m && uniform_measured(&self.law.uniform_raw_prods_v), "uniform_u2v"))
                    } else if cons_has_unit || self.law.uniform_far_consumers.contains(croot) {
                        self.law.uniform_to_f_entry.map(|(v, m)| {
                            let meas = m
                                && uniform_measured(&self.law.uniform_raw_prods_f)
                                && self.uniform_far_measured(prod, cons);
                            (v, meas, "uniform_far")
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            RegKind::B | RegKind::Virtual => None,
        }
    }

    /// Largest silicon-measured RAW floor for this pair (`hardware_timing.silicon_floor`).
    /// Combines `raw_floors`, `raw_class_floors`, `raw_prod_floors`, and silicon-backed `position_floors`
    /// (`pf.silicon == true`), omitting census-only position rows, fuzz floors, and `contract_positions`.
    /// A `raw_floors` row counts whatever its `records` say, as `silicon_floor` reads `raw_evidence`'s cycles: a
    /// census-only row (`"records": []`) is a floor the maintainer kept for want of evidence below it (sm_103a's ISETP ->
    /// MUFU P at 14 over the guard law's 13). Python leaves such a row out only for an HMMA source register
    /// the law timed, which Hardware never lowers here (`query_hardware_law_detail` answers no warp MMA reader).
    pub(crate) fn silicon_measured_raw_floor(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
    ) -> Option<Cycles> {
        let pn = norm_lop3(&prod.sig_key);
        let cn = norm_lop3(&cons.sig_key);
        let kind = use_.cell.kind().as_str();
        let drole = def.role_tag();
        let crole = use_.role_tag();
        let pair_v = self.raw_pair_floor(pn, cn, kind).0;
        let prod_v = self.raw_prod_floor(&prod.full_sig, kind, cn);
        let pos_sil_v = self
            .pos_floors
            .iter()
            .filter(|pf| {
                pf.silicon
                    && pf.pfs == pn
                    && pf.cfs == cn
                    && pf.kind == kind
                    && role_matches(&pf.drole, &drole)
                    && role_matches(&pf.crole, &crole)
            })
            .map(|pf| pf.cycles)
            .max();
        let conf_v = [pn, cn]
            .into_iter()
            .filter_map(|sig| self.class_eq_conflicts.get(sig).and_then(|c| c.0))
            .max();
        [pair_v, prod_v, pos_sil_v, conf_v].into_iter().flatten().max()
    }

    /// Confirmed/measured hardware timing law RAW floor on Blackwell, clamping to `max(2)`
    /// and refusing answers `> 15` (`hardware_timing._hold`).
    pub(crate) fn query_hardware_law_raw_guard(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
        guard_override: Option<bool>,
    ) -> Option<HwLawAnswer> {
        let (v, meas, _rule) =
            self.query_hardware_law_detail(prod, def, cons, use_, guard_override, false)?;
        let hw_low = if self.law.value1_at_y1 { 1 } else { 2 };
        let cy = v.max(hw_low);
        if cy > 15 {
            return None;
        }
        Some(if meas {
            HwLawAnswer::Measured(cy)
        } else {
            HwLawAnswer::RaiseOnly(cy)
        })
    }

    /// Single end of a law-class key (`silicon_rules._law_end`).
    pub(crate) fn law_end(&self, fs: &str, sk: &str) -> String {
        let pipes = self.pipe_candidates(fs);
        if pipes.len() == 1 && !self.class_blind(sk) {
            pipes.into_iter().next().unwrap()
        } else {
            fs.to_string()
        }
    }

    /// Key spelling in `law_class_floors` (`silicon_rules.law_class_key`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn law_class_key(
        &self,
        rule: &str,
        value: Cycles,
        pfs: &str,
        psk: &str,
        cfs: &str,
        csk: &str,
        kr: &str,
        prole: &str,
        crole: Option<&str>,
    ) -> String {
        let pe = self.law_end(pfs, psk);
        let ce = self.law_end(cfs, csk);
        let mut parts: Vec<String> = vec![
            rule.to_string(),
            value.to_string(),
            format!("{pe}>{ce}"),
            kr.to_string(),
            prole.to_string(),
        ];
        if let Some(cr) = crole {
            parts.push(cr.to_string());
        }
        if matches!(rule, "wide_bound" | "wide_producer") {
            let pw = pfs.split('.').skip(1).any(|m| WIDE_MODS.contains(&m));
            let cw = cfs.split('.').skip(1).any(|m| WIDE_MODS.contains(&m));
            let proot = root_of(pfs);
            let croot = root_of(cfs);
            if cw && !pw {
                parts.push("consumer".to_string());
                parts.push(croot.to_string());
            } else if pw && !cw {
                parts.push("producer".to_string());
                parts.push(proot.to_string());
            } else {
                parts.push(if pw { "both" } else { "hi" }.to_string());
                parts.push(proot.to_string());
                parts.push(croot.to_string());
            }
        }
        parts.join("|")
    }

    /// Clamp an inferred timing-law answer to NVIDIA's pooled class floor where its class has
    /// clean windows (`silicon_rules.LAW_CLASS_LAYERS` + `law_read_figures`, T1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clamp_inferred_by_class_floor(
        &self,
        raw_v: Cycles,
        rule: &str,
        prod: &TypedInst,
        cons: &TypedInst,
        kr: &str,
        drole: &str,
        crole: &str,
    ) -> Cycles {
        let psk = norm_lop3(&prod.sig_key);
        let csk = norm_lop3(&cons.sig_key);
        let eff_crole: String = if cons.mnemonic == "IADD3" && crole == "D1h0" && cons.uses().all(|u| !matches!(u.port, PortId::Src { op: 0, .. })) {
            "D0h0".to_string()
        } else {
            crole.to_string()
        };
        let mut v = raw_v;
        for is_campaign in [false, true] {
            let (floors, held, figs) = if is_campaign {
                (
                    &self.law_class_floors_campaign,
                    &self.law_class_floors_campaign_held,
                    &self.law_read_figures_campaign,
                )
            } else {
                (
                    &self.law_class_floors,
                    &self.law_class_floors_held,
                    &self.law_read_figures,
                )
            };
            if floors.is_empty() {
                continue;
            }
            let fine = self.law_class_key(
                rule,
                raw_v,
                &prod.full_sig,
                psk,
                &cons.full_sig,
                csk,
                kr,
                drole,
                Some(&eff_crole),
            );
            let class_c = if held.contains(&fine) {
                None
            } else if let Some(&c) = floors.get(&fine) {
                Some(c)
            } else {
                let coarse = self.law_class_key(
                    rule,
                    raw_v,
                    &prod.full_sig,
                    psk,
                    &cons.full_sig,
                    csk,
                    kr,
                    drole,
                    None,
                );
                if held.contains(&coarse) {
                    None
                } else {
                    floors.get(&coarse).copied()
                }
            };
            let Some(c) = class_c else {
                continue;
            };
            let fig_k = format!("{}|{}|{kr}|{drole}|{eff_crole}", prod.full_sig, cons.full_sig);
            let fig = figs.get(&fig_k).copied().or_else(|| {
                if is_campaign {
                    None
                } else {
                    let prefix = format!("{}|{}|{kr}|", prod.full_sig, cons.full_sig);
                    figs.iter()
                        .filter(|(k, _)| k.starts_with(&prefix))
                        .map(|(_, &fv)| fv)
                        .max()
                }
            });
            if let Some(f) = fig {
                v = v.min(c.max(f));
            }
        }
        v
    }

    pub(crate) fn contract_sig(full_sig: &str) -> String {
        const SALIENT: &[&str] = &[
            "128", "64", "BF16", "E4M3", "E5M2", "E8", "E8M0", "F16", "F32", "F64", "HI", "MMA",
            "S64", "S8", "U64", "U8", "WIDE", "X",
        ];
        let mut parts = full_sig.split('.');
        let root = parts.next().unwrap_or(full_sig);
        let mut out = root.to_string();
        for m in parts {
            if SALIENT.contains(&m) {
                out.push('.');
                out.push_str(m);
            }
        }
        out
    }

    /// True if NVIDIA's own corpus/contract contains samples for this `(prod, cons)` read (`T8`).
    pub(crate) fn pair_is_nvidia_sampled(
        &self,
        prod: &TypedInst,
        cons: &TypedInst,
        kind: &str,
        kr: &str,
    ) -> bool {
        // A loaded but empty contract-positions file samples nothing, as on main. The bundle below keeps no
        // support counts, so a row NVIDIA never sampled (n = 0) or a form timed only as a bound would pass
        // as sampled there, and Hardware would lower on sm_100a and sm_103a where Python keeps the floor.
        if let Some(cp) = self.contract_positions.as_ref().filter(|cp| !cp.is_empty()) {
            let pcs = Self::contract_sig(&prod.full_sig);
            let ccs = Self::contract_sig(&cons.full_sig);
            let exact_prefix = format!("{}|{kr}|{}|", prod.full_sig, cons.full_sig);
            let pool_root = format!("{pcs}|{kr}|{}", cons.mnemonic);
            let pool_sig = format!("{pcs}|{kr}|{ccs}");
            return cp.sampled_keys.iter().any(|k| k.starts_with(&exact_prefix))
                || cp.sampled_keys.contains(&pool_root)
                || cp.sampled_keys.contains(&pool_sig);
        }
        let psk = norm_lop3(&prod.sig_key);
        let csk = norm_lop3(&cons.sig_key);
        let full_k = format!("{}|{}|{}", psk, kind, csk);
        let strict_k = format!("{}|{kr}|{}", prod.full_sig, cons.full_sig);
        let allow_pooled_mined = !kr.contains('.');
        let Some(cur) = self.bundle.as_ref() else {
            return false;
        };
        if cur.strict_raw_sampled.is_some() || cur.full_raw_sampled.is_some() {
            return cur
                .strict_raw_sampled
                .as_ref()
                .is_some_and(|s| s.contains(&strict_k))
                || (allow_pooled_mined
                    && cur
                        .full_raw_sampled
                        .as_ref()
                        .is_some_and(|s| s.contains(&full_k)));
        }
        false
    }

    /// `LAW_CLAMP` floor-raiser across `law_class_floors` + `law_read_figures` (`T1`, `T9`).
    pub(crate) fn query_law_clamp_raw(
        &self,
        prod: &TypedInst,
        def: &sass_ir::Access,
        cons: &TypedInst,
        use_: &sass_ir::Access,
        dual_use: bool,
    ) -> Option<Cycles> {
        let rk = use_.cell.kind();
        let drole = def.role_tag();
        let crole = use_.role_tag();
        let eval_one = |is_g: bool| -> Option<Cycles> {
            let kr_g = match (rk, is_g) {
                (RegKind::P, true) => "P.G",
                (RegKind::P, false) => "P.D",
                (RegKind::UP, true) => "UP.G",
                (RegKind::UP, false) => "UP.D",
                (RegKind::UR, _) => "UR",
                _ => "R",
            };
            let (raw_v, meas, rule) =
                self.query_hardware_law_detail(prod, def, cons, use_, Some(is_g), true)?;
            let clamped = if meas || rule == FIXED_ROUTE_BOUND {
                raw_v
            } else {
                self.clamp_inferred_by_class_floor(raw_v, rule, prod, cons, kr_g, &drole, &crole)
            };
            Some(clamped)
        };
        if dual_use && matches!(rk, RegKind::P | RegKind::UP) {
            match (eval_one(false), eval_one(true)) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            }
        } else {
            eval_one(use_.port.is_guard())
        }
    }

    /// Layer-1 coarse conservative ctx floor of `inst` (`T6`). The bridge keys the table by the full opcode,
    /// as Python's lift does (`ISETP.GE.AND`), so that is read first. A table keyed by the bare root still answers.
    pub fn query_conservative_ctx_floor(&self, inst: &TypedInst) -> Option<Cycles> {
        let (full_sig, root): (&str, &str) = (&inst.full_sig, &inst.mnemonic);
        let floors = &self.bundle.as_ref()?.ctx_floors_coarse;
        floors.get(full_sig).or_else(|| floors.get(root)).copied()
    }

    /// Mimicry stage-2 seed stall matching `floor_queries.base_gap` + pairwise issue/pipe cadence, with two rules
    /// of Python's predictor around a NOP: a NOP row never starts below 1, and a row in front of a NOP takes no
    /// cadence. The predictor's other rules for a NOP row (kernel_laws.slot_base) are not here.
    pub fn query_mimicry_seed_stall(&self, cur: &TypedInst, next_in_bb: Option<&TypedInst>) -> Option<u8> {
        if cur.mnemonic == "BRA" && cur.branch_target == Some(0) {
            return Some(0);
        }
        let b = self.bundle.as_ref()?;
        let has_any_mimicry = !b.mimicry_fixed_stall.is_empty()
            || !b.mimicry_min_after.is_empty()
            || !b.mimicry_min_after_root.is_empty()
            || !b.mimicry_self_interval.is_empty()
            || !b.mimicry_issue_pair.is_empty()
            || !b.mimicry_pipe_interval.is_empty();
        if !has_any_mimicry {
            return None;
        }
        let mut gap: u8 = b
            .mimicry_fixed_stall
            .get(&cur.mnemonic)
            .copied()
            .or_else(|| b.mimicry_min_after.get(&cur.sig_key).copied())
            .or_else(|| b.mimicry_min_after_root.get(&cur.mnemonic).copied())
            .or_else(|| (cur.mnemonic == "ENDCOLLECTIVE").then_some(5))
            .unwrap_or(1);
        // Python does not take a NOP's base from the tables (base_gap): one outside the kernel's trailing run
        // starts at 1 (kernel_laws.slot_base), and sm_90a's tables say 0 after a NOP. A table value above 1 stays.
        // The caller seeds a NOP that entry 0 does not reach with 0 and does not ask here.
        if cur.mnemonic == "NOP" {
            gap = gap.max(1);
        }

        if let Some(nxt) = next_in_bb {
            // Python paces no row in front of a NOP. NOP is one of its roots whose stalls are conventions
            // (stall_laws.CTRLISH), so kernel_predict applies no issue pair and no self interval when the next row
            // is one, and floor_queries.issue_pacing answers None. The tables hold such entries all the same: on
            // sm_103a and sm_120a DADD|NOP and its like at 15 and a NOP self interval of 5 or 6, mined from the
            // delay chains of ptxas 13.3, and UTMACMDFLUSH|NOP at 2 on sm_90a, sm_100a and sm_103a.
            let before_nop = nxt.mnemonic == "NOP";
            if !before_nop && !cur.guard.is_never() && !nxt.guard.is_never() {
                let ip_key = format!("{}|{}", cur.mnemonic, nxt.mnemonic);
                if let Some(&v) = b.mimicry_issue_pair.get(&ip_key) {
                    gap = gap.max(v);
                }
            }
            let skip_pacing = before_nop
                || cur.guard.is_never()
                || nxt.guard.is_never()
                || cur.pipe == PipeClass::Tex
                || matches!(
                    cur.mnemonic.as_str(),
                    "ENDCOLLECTIVE"
                        | "MEMBAR"
                        | "CCTL"
                        | "CCTLT"
                        | "CCTLL"
                        | "ERRBAR"
                        | "BAR"
                        | "DEPBAR"
                        | "FENCE"
                )
                || nxt.flags.contains(InstFlags::FLOW_BREAK);
            if !skip_pacing {
                let ip_key = format!("{}|{}", cur.mnemonic, nxt.mnemonic);
                let mut ip_val = b.mimicry_issue_pair.get(&ip_key).copied();
                if ip_val.map_or(true, |v| v < 2) {
                    let is_dp2_prod = |m: &str| {
                        matches!(
                            m,
                            "IMAD"
                                | "FFMA2"
                                | "FADD2"
                                | "FMUL2"
                                | "HADD2"
                                | "HMUL2"
                                | "HFMA2"
                                | "VIADD"
                                | "IDP"
                        )
                    };
                    let dp2_prod = is_dp2_prod(&cur.mnemonic);
                    let dp2_cons = is_dp2_prod(&nxt.mnemonic)
                        || matches!(nxt.mnemonic.as_str(), "FFMA" | "FADD" | "FMUL")
                        || (self.arch == Arch::Sm120a && nxt.mnemonic == "FHFMA");
                    let int_half = |m: &str| {
                        matches!(
                            m,
                            "MOV" | "IADD3" | "LOP3" | "PRMT" | "LEA" | "SHF" | "ISETP" | "FSETP"
                                | "SEL" | "IMNMX" | "IABS" | "FLO" | "POPC" | "SGXT" | "BREV"
                                | "CS2R" | "FSEL" | "FMNMX" | "FMNMX3" | "HMNMX2" | "VIADDMNMX" | "VIMNMX"
                        )
                    };
                    let int_core_120 = |m: &str| {
                        matches!(m, "IADD3" | "LOP3" | "LEA" | "SHF" | "PRMT" | "SGXT" | "IABS")
                    };
                    let half = match self.arch {
                        Arch::Sm100a | Arch::Sm103a => {
                            (dp2_prod && dp2_cons) || (int_half(&cur.mnemonic) && int_half(&nxt.mnemonic))
                        }
                        Arch::Sm120a => {
                            (dp2_prod && dp2_cons)
                                || (int_core_120(&cur.mnemonic) && int_core_120(&nxt.mnemonic))
                        }
                        Arch::Sm90a => {
                            let int90 = |m: &str| int_half(m) && !matches!(m, "FLO" | "POPC" | "BREV");
                            int90(&cur.mnemonic) && int90(&nxt.mnemonic)
                        }
                        _ => false,
                    };
                    if half {
                        ip_val = Some(2);
                    }
                }
                if let Some(v) = ip_val {
                    gap = gap.max(v);
                }
                if cur.mnemonic == nxt.mnemonic {
                    if let Some(&v) = b.mimicry_self_interval.get(&cur.mnemonic) {
                        gap = gap.max(v);
                    }
                    if (cur.full_sig.contains(".128") || cur.sig_key.ends_with(".128"))
                        && cur.pipe == PipeClass::Lsu
                        && !matches!(cur.mnemonic.as_str(), "LDG" | "LD")
                    {
                        gap = gap.max(4);
                    }
                }
                if let (Some(p1), Some(p2)) = (
                    self.pipe_str_of(&cur.sig_key),
                    self.pipe_str_of(&nxt.sig_key),
                ) {
                    if p1 == p2 {
                        if let Some(&v) = b.mimicry_pipe_interval.get(&p1) {
                            gap = gap.max(v);
                        }
                    }
                }
            }
        }
        Some(gap.min(15))
    }

    pub(crate) fn tryalloc_landing_impl(&self, inst: &TypedInst) -> Option<Cycles> {
        let root = inst.mnemonic.as_str();
        if LAW_MMA_ROOTS.contains(&root) {
            let t = &self.law.tensor;
            if !t.present {
                return None;
            }
            if !t.measured_forms.is_empty() {
                let mut parts = inst.full_sig.split('.');
                let r = parts.next().unwrap_or("");
                let mods: Vec<&str> = parts.collect();
                if !t.measured_forms.iter().any(|f| law_form_match(f, r, &mods)) {
                    return None;
                }
            }
            let is_f16_d = inst
                .full_sig
                .split('.')
                .skip(1)
                .find(|&m| matches!(m, "F16" | "F32" | "S32" | "BF16" | "F64"))
                == Some("F16");
            let (mut d0, mut d1) = if is_f16_d && t.f16_d.is_some() {
                (t.f16_d, t.f16_d)
            } else if root == "IMMA" {
                (t.imma_lo, t.imma_hi)
            } else {
                (t.d_lo, t.d_hi)
            };
            if let Some(&(r0, r1)) = t.forms.get(&inst.full_sig) {
                if r0.is_some() {
                    d0 = r0;
                }
                if r1.is_some() {
                    d1 = r1;
                }
            }
            return d0.into_iter().chain(d1).max();
        }
        let dest_kind = inst.defs().next().map(|d| d.cell.kind());
        if let Some(v) = self
            .law
            .lookup_fixed_override(&inst.full_sig, dest_kind)
            .and_then(|e| e.raw_max)
        {
            return Some(v);
        }
        let units = self.law_units_of(&inst.full_sig);
        if units.is_some_and(|u| u.iter().any(|s| s == "uniform")) {
            return [
                self.law.uniform_to_u_entry.map(|(v, _)| v),
                self.law.uniform_to_v_entry.map(|(v, _)| v),
                self.law.uniform_to_f_entry.map(|(v, _)| v),
                self.law.tryalloc_uniform_contract,
            ]
            .into_iter()
            .flatten()
            .max();
        }
        let dom = self.domain_of(&inst.full_sig);
        if matches!(dom, 1..=3) {
            let mut best = self
                .law
                .same_domain
                .max(self.law.cross_domain)
                .max(self.law.tryalloc_forward_contract.unwrap_or(0));
            if dom == 3 {
                best = best.max(self.law.class_b_bound);
            }
            if let Some(xu) = self.law.to_xu_val.max(self.law.tryalloc_to_xu_contract) {
                best = best.max(xu);
            }
            return Some(best);
        }
        if units.is_some_and(|u| u.iter().any(|s| s == "xu")) {
            return [self.law.to_xu_val, self.law.tryalloc_to_xu_contract]
                .into_iter()
                .flatten()
                .max();
        }
        None
    }

}
