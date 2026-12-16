//! Serializable Layer-2 mined floor bundle (`.stim`) and repo-local `contract_positions.json` loader.

use ahash::{AHashMap, AHashSet};
use sass_ir::Arch;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use crate::pred_floors::{PredFloors, PredFloorsKnobs};
use crate::{Cycles, TimingError};

/// Compact per-architecture mined floor tables mirroring `PairFloors` (`full`, `strict`,
/// `filled`, `calib`, `dep_class`, `prod_lat`, `pipe_pooled`, `war_role_falls`, `rootmax`,
/// `classmax`, `cap`, and `figures`).
#[derive(Debug, Clone, Default, Serialize)]
pub struct MinedBundle {
    pub arch: String,
    #[serde(default)]
    pub full_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub full_waw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub full_war: AHashMap<String, Cycles>,
    #[serde(default)]
    pub strict_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub strict_waw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub strict_war: AHashMap<String, Cycles>,
    #[serde(default)]
    pub filled_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub filled_waw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub filled_war: AHashMap<String, Cycles>,
    #[serde(default)]
    pub rootmax_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub rootmax_waw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub rootmax_war: AHashMap<String, Cycles>,
    #[serde(default)]
    pub classmax_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub classmax_waw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub classmax_war: AHashMap<String, Cycles>,
    #[serde(default)]
    pub cap_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub cap_waw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub cap_war: AHashMap<String, Cycles>,
    #[serde(default)]
    pub classcap_full_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub calib_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub calib_waw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub calib_war: AHashMap<String, Cycles>,
    #[serde(default)]
    pub dep_class: AHashMap<String, Cycles>,
    #[serde(default)]
    pub prod_lat: AHashMap<String, Cycles>,
    #[serde(default)]
    pub prod_lat_root: AHashMap<String, Cycles>,
    #[serde(default)]
    pub pipe_pooled: AHashSet<String>,
    /// Keyed `"{pfs}|{role}|{bank}|{cfs}" -> [expected_strict_floor, role_floor, n_obs, n_at_floor]`.
    #[serde(default)]
    pub war_role_falls: AHashMap<String, [u32; 4]>,
    #[serde(default)]
    pub war_role_falls_def: Option<String>,
    #[serde(default)]
    pub reference_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub reference_waw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub reference_war: AHashMap<String, Cycles>,
    #[serde(default)]
    pub ctx_floors_coarse: AHashMap<String, Cycles>,
    #[serde(default)]
    pub bundle_mode: Option<String>,
    /// Stage-2 mimicry seeding tables mirrored from `predict_stall.py` / `floor_queries.py`.
    #[serde(default)]
    pub mimicry_fixed_stall: AHashMap<String, u8>,
    #[serde(default)]
    pub mimicry_min_after: AHashMap<String, u8>,
    #[serde(default)]
    pub mimicry_min_after_root: AHashMap<String, u8>,
    #[serde(default)]
    pub mimicry_self_interval: AHashMap<String, u8>,
    #[serde(default)]
    pub mimicry_issue_pair: AHashMap<String, u8>,
    #[serde(default)]
    pub mimicry_pipe_interval: AHashMap<String, u8>,
    #[serde(default)]
    pub figures_raw: AHashMap<String, Cycles>,
    #[serde(default)]
    pub figures_raw_pos: AHashMap<String, Cycles>,
    #[serde(default)]
    pub figures_raw_pos_max: AHashMap<String, Cycles>,
    #[serde(default)]
    pub figures_war: AHashMap<String, Cycles>,
    #[serde(default)]
    pub figures_waw: AHashMap<String, Cycles>,
    /// The spellings between which the fixed-latency WAW law may lower, as the bridge sends them.
    #[serde(default)]
    pub waw_law_own_forms: Option<AHashSet<String>>,
    #[serde(default)]
    pub base: Option<Box<MinedBundle>>,
    /// Optional binary `pred_floors` (`PFBIN001`) sidecar path for Conservative Layer-1 lift.
    #[serde(default)]
    pub pred_floors_path: Option<String>,
    /// Conservative lift knobs matching Python `stall_knobs` when `pred_floors_path` is provided.
    #[serde(default)]
    pub pred_floors_knobs: Option<PredFloorsKnobs>,
    #[serde(skip)]
    pub pred_floors: Option<Arc<PredFloors>>,
    /// Keys from `full.raw` with `n_obs > 0` exported for `pair_is_nvidia_sampled` when contract positions are empty.
    #[serde(default)]
    pub full_raw_sampled: Option<AHashSet<String>>,
    /// Keys from `strict.raw` with `n_obs > 0` exported for `pair_is_nvidia_sampled` when contract positions are empty.
    #[serde(default)]
    pub strict_raw_sampled: Option<AHashSet<String>>,
    /// SHA-256 hex digest of `pred_floors_path` (`PFBIN002`), verified before loading.
    #[serde(default)]
    pub pred_floors_sha256: Option<String>,
    /// The roots the reference's read-write model has an analytic rule for (`sass_rw_rules.RULES`), as the bridge
    /// sends them. A form no annotation attests is a guess there only when its root has no rule. Only the
    /// named JSON form carries it; a positional `.stim` leaves it `None`, and a `None` is not written, so the
    /// positional layout keeps its length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rw_rule_roots: Option<AHashSet<String>>,
    /// The `opc|shape|ntoks|posset` forms of `rw_rule_roots` that the reference's synth or learned tier answers
    /// before the rule runs, as the bridge sends them (`sched_rs_bridge._rw_rule_forms`). A form a rule does not
    /// cover is a guess only when none of these answers it. Like `rw_rule_roots`, only the named JSON form
    /// carries it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rw_rule_forms: Option<AHashSet<String>>,
    /// Per variant key, the `opc|shape|ntoks|posset` forms the reference's read-write oracle (`rw_synth.json.gz`'s
    /// `vk_keys`) probed for that variant and its synth tier answers: a key, and the positions of the register tokens
    /// its spec serves (`sass_rw.classify`), as the bridge sends them. Like `rw_rule_roots`, only the named
    /// JSON form carries it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rw_synth_opcodes: Option<AHashMap<String, AHashSet<String>>>,
}

/// Helper matching `MinedBundle`'s canonical field set for named MessagePack and JSON map decoding.
#[derive(Deserialize)]
#[serde(default)]
#[derive(Default)]
struct MinedBundleNamed {
    arch: String,
    full_raw: AHashMap<String, Cycles>,
    full_waw: AHashMap<String, Cycles>,
    full_war: AHashMap<String, Cycles>,
    strict_raw: AHashMap<String, Cycles>,
    strict_waw: AHashMap<String, Cycles>,
    strict_war: AHashMap<String, Cycles>,
    filled_raw: AHashMap<String, Cycles>,
    filled_waw: AHashMap<String, Cycles>,
    filled_war: AHashMap<String, Cycles>,
    rootmax_raw: AHashMap<String, Cycles>,
    rootmax_waw: AHashMap<String, Cycles>,
    rootmax_war: AHashMap<String, Cycles>,
    classmax_raw: AHashMap<String, Cycles>,
    classmax_waw: AHashMap<String, Cycles>,
    classmax_war: AHashMap<String, Cycles>,
    cap_raw: AHashMap<String, Cycles>,
    cap_waw: AHashMap<String, Cycles>,
    cap_war: AHashMap<String, Cycles>,
    classcap_full_raw: AHashMap<String, Cycles>,
    calib_raw: AHashMap<String, Cycles>,
    calib_waw: AHashMap<String, Cycles>,
    calib_war: AHashMap<String, Cycles>,
    dep_class: AHashMap<String, Cycles>,
    prod_lat: AHashMap<String, Cycles>,
    prod_lat_root: AHashMap<String, Cycles>,
    pipe_pooled: AHashSet<String>,
    war_role_falls: AHashMap<String, [u32; 4]>,
    war_role_falls_def: Option<String>,
    reference_raw: AHashMap<String, Cycles>,
    reference_waw: AHashMap<String, Cycles>,
    reference_war: AHashMap<String, Cycles>,
    ctx_floors_coarse: AHashMap<String, Cycles>,
    bundle_mode: Option<String>,
    mimicry_fixed_stall: AHashMap<String, u8>,
    mimicry_min_after: AHashMap<String, u8>,
    mimicry_min_after_root: AHashMap<String, u8>,
    mimicry_self_interval: AHashMap<String, u8>,
    mimicry_issue_pair: AHashMap<String, u8>,
    mimicry_pipe_interval: AHashMap<String, u8>,
    figures_raw: AHashMap<String, Cycles>,
    figures_raw_pos: AHashMap<String, Cycles>,
    figures_raw_pos_max: AHashMap<String, Cycles>,
    figures_war: AHashMap<String, Cycles>,
    figures_waw: AHashMap<String, Cycles>,
    waw_law_own_forms: Option<AHashSet<String>>,
    base: Option<Box<MinedBundle>>,
    pred_floors_path: Option<String>,
    pred_floors_knobs: Option<PredFloorsKnobs>,
    #[serde(skip)]
    pred_floors: Option<Arc<PredFloors>>,
    full_raw_sampled: Option<AHashSet<String>>,
    strict_raw_sampled: Option<AHashSet<String>>,
    pred_floors_sha256: Option<String>,
    rw_rule_roots: Option<AHashSet<String>>,
    rw_rule_forms: Option<AHashSet<String>>,
    rw_synth_opcodes: Option<AHashMap<String, AHashSet<String>>>,
}

impl From<MinedBundleNamed> for MinedBundle {
    fn from(n: MinedBundleNamed) -> Self {
        Self {
            arch: n.arch,
            full_raw: n.full_raw,
            full_waw: n.full_waw,
            full_war: n.full_war,
            strict_raw: n.strict_raw,
            strict_waw: n.strict_waw,
            strict_war: n.strict_war,
            filled_raw: n.filled_raw,
            filled_waw: n.filled_waw,
            filled_war: n.filled_war,
            rootmax_raw: n.rootmax_raw,
            rootmax_waw: n.rootmax_waw,
            rootmax_war: n.rootmax_war,
            classmax_raw: n.classmax_raw,
            classmax_waw: n.classmax_waw,
            classmax_war: n.classmax_war,
            cap_raw: n.cap_raw,
            cap_waw: n.cap_waw,
            cap_war: n.cap_war,
            classcap_full_raw: n.classcap_full_raw,
            calib_raw: n.calib_raw,
            calib_waw: n.calib_waw,
            calib_war: n.calib_war,
            dep_class: n.dep_class,
            prod_lat: n.prod_lat,
            prod_lat_root: n.prod_lat_root,
            pipe_pooled: n.pipe_pooled,
            war_role_falls: n.war_role_falls,
            war_role_falls_def: n.war_role_falls_def,
            reference_raw: n.reference_raw,
            reference_waw: n.reference_waw,
            reference_war: n.reference_war,
            ctx_floors_coarse: n.ctx_floors_coarse,
            bundle_mode: n.bundle_mode,
            mimicry_fixed_stall: n.mimicry_fixed_stall,
            mimicry_min_after: n.mimicry_min_after,
            mimicry_min_after_root: n.mimicry_min_after_root,
            mimicry_self_interval: n.mimicry_self_interval,
            mimicry_issue_pair: n.mimicry_issue_pair,
            mimicry_pipe_interval: n.mimicry_pipe_interval,
            figures_raw: n.figures_raw,
            figures_raw_pos: n.figures_raw_pos,
            figures_raw_pos_max: n.figures_raw_pos_max,
            figures_war: n.figures_war,
            figures_waw: n.figures_waw,
            waw_law_own_forms: n.waw_law_own_forms,
            base: n.base,
            pred_floors_path: n.pred_floors_path,
            pred_floors_knobs: n.pred_floors_knobs,
            pred_floors: n.pred_floors,
            full_raw_sampled: n.full_raw_sampled,
            strict_raw_sampled: n.strict_raw_sampled,
            pred_floors_sha256: n.pred_floors_sha256,
            rw_rule_roots: n.rw_rule_roots,
            rw_rule_forms: n.rw_rule_forms,
            rw_synth_opcodes: n.rw_synth_opcodes,
        }
    }
}

enum TailSlot {
    Null,
    Str(String),
    Knobs(PredFloorsKnobs),
    StrSet(AHashSet<String>),
    Bundle(Box<MinedBundle>),
}

enum FirstTailSeqElem {
    Int(u64),
    Str(String),
}

impl<'de> Deserialize<'de> for FirstTailSeqElem {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Vis;
        impl<'de> serde::de::Visitor<'de> for Vis {
            type Value = FirstTailSeqElem;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("u32 or string at start of MinedBundle tail sequence")
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(FirstTailSeqElem::Int(v))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                u64::try_from(v)
                    .map(FirstTailSeqElem::Int)
                    .map_err(|_| E::custom("negative integer in MinedBundle tail"))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(FirstTailSeqElem::Str(v.to_string()))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(FirstTailSeqElem::Str(v))
            }
        }
        deserializer.deserialize_any(Vis)
    }
}

enum SecondTailSeqElem {
    Str(String),
    Map(AHashMap<String, Cycles>),
}

impl<'de> Deserialize<'de> for SecondTailSeqElem {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Vis;
        impl<'de> serde::de::Visitor<'de> for Vis {
            type Value = SecondTailSeqElem;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("string or map at index 1 of MinedBundle tail sequence")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(SecondTailSeqElem::Str(v.to_string()))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(SecondTailSeqElem::Str(v))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                let m = AHashMap::<String, Cycles>::deserialize(
                    serde::de::value::MapAccessDeserializer::new(map),
                )?;
                Ok(SecondTailSeqElem::Map(m))
            }
        }
        deserializer.deserialize_any(Vis)
    }
}

impl<'de> Deserialize<'de> for TailSlot {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Vis;
        impl<'de> serde::de::Visitor<'de> for Vis {
            type Value = TailSlot;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("valid MinedBundle tail slot (null, str, knobs, set, or nested bundle)")
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(TailSlot::Null)
            }
            fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(TailSlot::Null)
            }
            fn visit_some<D2: serde::Deserializer<'de>>(
                self,
                deserializer: D2,
            ) -> Result<Self::Value, D2::Error> {
                TailSlot::deserialize(deserializer)
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(TailSlot::Str(v.to_string()))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(TailSlot::Str(v))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                let val = Value::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                if val.as_object().is_some_and(|o| o.contains_key("arch")) {
                    let b: MinedBundle =
                        serde_json::from_value(val).map_err(serde::de::Error::custom)?;
                    Ok(TailSlot::Bundle(Box::new(b)))
                } else {
                    let k: PredFloorsKnobs =
                        serde_json::from_value(val).map_err(serde::de::Error::custom)?;
                    Ok(TailSlot::Knobs(k))
                }
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let Some(first) = seq.next_element::<FirstTailSeqElem>()? else {
                    return Ok(TailSlot::StrSet(AHashSet::new()));
                };
                match first {
                    FirstTailSeqElem::Int(minsup_u64) => {
                        let floor_minsup = u32::try_from(minsup_u64)
                            .map_err(|_| serde::de::Error::custom("floor_minsup out of range"))?;
                        let lift_margin = seq
                            .next_element::<u8>()?
                            .ok_or_else(|| serde::de::Error::invalid_length(1, &"5 knobs fields"))?;
                        let skip_dom_eps = seq
                            .next_element::<bool>()?
                            .ok_or_else(|| serde::de::Error::invalid_length(2, &"5 knobs fields"))?;
                        let lift_dom_milli = seq
                            .next_element::<u16>()?
                            .ok_or_else(|| serde::de::Error::invalid_length(3, &"5 knobs fields"))?;
                        let winq = seq
                            .next_element::<bool>()?
                            .ok_or_else(|| serde::de::Error::invalid_length(4, &"5 knobs fields"))?;
                        if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                            return Err(serde::de::Error::custom("unexpected extra element in PredFloorsKnobs"));
                        }
                        Ok(TailSlot::Knobs(PredFloorsKnobs {
                            floor_minsup,
                            lift_margin,
                            skip_dom_eps,
                            lift_dom_milli,
                            winq,
                        }))
                    }
                    FirstTailSeqElem::Str(s0) => {
                        let Some(second) = seq.next_element::<SecondTailSeqElem>()? else {
                            let mut set = AHashSet::new();
                            set.insert(s0);
                            return Ok(TailSlot::StrSet(set));
                        };
                        match second {
                            SecondTailSeqElem::Str(s1) => {
                                let mut set = AHashSet::new();
                                set.insert(s0);
                                set.insert(s1);
                                while let Some(s) = seq.next_element::<String>()? {
                                    set.insert(s);
                                }
                                Ok(TailSlot::StrSet(set))
                            }
                            SecondTailSeqElem::Map(full_raw) => {
                                let bundle = deserialize_seq_after_two(s0, full_raw, seq)?;
                                Ok(TailSlot::Bundle(Box::new(bundle)))
                            }
                        }
                    }
                }
            }
        }
        deserializer.deserialize_any(Vis)
    }
}

fn opt_str_slot<E: serde::de::Error>(s: TailSlot, ctx: &str) -> Result<Option<String>, E> {
    match s {
        TailSlot::Null => Ok(None),
        TailSlot::Str(v) => Ok(Some(v)),
        _ => Err(E::custom(format!("expected null or string for {ctx}"))),
    }
}

fn opt_knobs_slot<E: serde::de::Error>(s: TailSlot, ctx: &str) -> Result<Option<PredFloorsKnobs>, E> {
    match s {
        TailSlot::Null => Ok(None),
        TailSlot::Knobs(k) => Ok(Some(k)),
        _ => Err(E::custom(format!("expected null or PredFloorsKnobs for {ctx}"))),
    }
}

fn opt_bundle_slot<E: serde::de::Error>(s: TailSlot, ctx: &str) -> Result<Option<Box<MinedBundle>>, E> {
    match s {
        TailSlot::Null => Ok(None),
        TailSlot::Bundle(b) => Ok(Some(b)),
        _ => Err(E::custom(format!("expected null or MinedBundle for {ctx}"))),
    }
}

fn opt_set_slot<E: serde::de::Error>(s: TailSlot, ctx: &str) -> Result<Option<AHashSet<String>>, E> {
    match s {
        TailSlot::Null => Ok(None),
        TailSlot::StrSet(v) => Ok(Some(v)),
        _ => Err(E::custom(format!("expected null or string set for {ctx}"))),
    }
}

fn deserialize_seq_after_two<'de, A: serde::de::SeqAccess<'de>>(
    arch: String,
    full_raw: AHashMap<String, Cycles>,
    mut seq: A,
) -> Result<MinedBundle, A::Error> {
    let mut ended = false;
    macro_rules! opt {
        () => {{
            if ended {
                Default::default()
            } else {
                match seq.next_element()? {
                    Some(val) => val,
                    None => {
                        ended = true;
                        Default::default()
                    }
                }
            }
        }};
    }
    let full_waw = opt!();
    let full_war = opt!();
    let strict_raw = opt!();
    let strict_waw = opt!();
    let strict_war = opt!();
    let filled_raw = opt!();
    let filled_waw = opt!();
    let filled_war = opt!();
    let rootmax_raw = opt!();
    let rootmax_waw = opt!();
    let rootmax_war = opt!();
    let classmax_raw = opt!();
    let classmax_waw = opt!();
    let classmax_war = opt!();
    let cap_raw = opt!();
    let cap_waw = opt!();
    let cap_war = opt!();
    let classcap_full_raw = opt!();
    let calib_raw = opt!();
    let calib_waw = opt!();
    let calib_war = opt!();
    let dep_class = opt!();
    let prod_lat = opt!();
    let prod_lat_root = opt!();
    let pipe_pooled = opt!();
    let war_role_falls = opt!();
    let war_role_falls_def = opt!();
    let reference_raw = opt!();
    let reference_waw = opt!();
    let reference_war = opt!();
    let ctx_floors_coarse = opt!();
    let bundle_mode = opt!();
    let mimicry_fixed_stall = opt!();
    let mimicry_min_after = opt!();
    let mimicry_min_after_root = opt!();
    let mimicry_self_interval = opt!();
    let mimicry_issue_pair = opt!();
    let mimicry_pipe_interval = opt!();
    let figures_raw = opt!();
    let figures_raw_pos = opt!();
    let figures_raw_pos_max = opt!();
    let figures_war = opt!();
    let figures_waw = opt!();
    let waw_law_own_forms = opt!();

    let mut tail = Vec::with_capacity(6);
    if !ended {
        while tail.len() < 6 {
            let Some(slot) = seq.next_element::<TailSlot>()? else {
                break;
            };
            tail.push(slot);
        }
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
    }

    let mut base = None;
    let mut pred_floors_path = None;
    let mut pred_floors_knobs = None;
    let mut full_raw_sampled = None;
    let mut strict_raw_sampled = None;
    let mut pred_floors_sha256 = None;

    let mut it = tail.into_iter();
    match it.len() {
        0 => {}
        1 => {
            base = opt_bundle_slot(it.next().unwrap(), "base")?;
        }
        2 => {
            let (t0, t1) = (it.next().unwrap(), it.next().unwrap());
            match (t0, t1) {
                (TailSlot::Str(p), s1) => {
                    pred_floors_path = Some(p);
                    base = opt_bundle_slot(s1, "Layout B base")?;
                }
                (TailSlot::Knobs(k), s1) => {
                    pred_floors_knobs = Some(k);
                    base = opt_bundle_slot(s1, "Layout B base")?;
                }
                (s0, TailSlot::Str(p)) => {
                    base = opt_bundle_slot(s0, "Layout C base")?;
                    pred_floors_path = Some(p);
                }
                (TailSlot::Null, TailSlot::Null) => {}
                (s0, s1) => {
                    base = opt_bundle_slot(s0, "base")?;
                    pred_floors_path = opt_str_slot(s1, "pred_floors_path")?;
                }
            }
        }
        3 => {
            let (t0, t1, t2) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
            let is_layout_b = matches!(t0, TailSlot::Str(_))
                || matches!(t1, TailSlot::Knobs(_))
                || matches!(t2, TailSlot::Bundle(_));
            if is_layout_b {
                pred_floors_path = opt_str_slot(t0, "Layout B pred_floors_path")?;
                pred_floors_knobs = opt_knobs_slot(t1, "Layout B pred_floors_knobs")?;
                base = opt_bundle_slot(t2, "Layout B base")?;
            } else {
                base = opt_bundle_slot(t0, "Layout C base")?;
                pred_floors_path = opt_str_slot(t1, "Layout C pred_floors_path")?;
                pred_floors_knobs = opt_knobs_slot(t2, "Layout C pred_floors_knobs")?;
            }
        }
        4..=6 => {
            base = opt_bundle_slot(it.next().unwrap(), "Layout C base")?;
            pred_floors_path = opt_str_slot(it.next().unwrap(), "Layout C pred_floors_path")?;
            pred_floors_knobs = opt_knobs_slot(it.next().unwrap(), "Layout C pred_floors_knobs")?;
            if let Some(s3) = it.next() {
                full_raw_sampled = opt_set_slot(s3, "full_raw_sampled")?;
            }
            if let Some(s4) = it.next() {
                strict_raw_sampled = opt_set_slot(s4, "strict_raw_sampled")?;
            }
            if let Some(s5) = it.next() {
                pred_floors_sha256 = opt_str_slot(s5, "pred_floors_sha256")?;
            }
        }
        _ => unreachable!(),
    }

    Ok(MinedBundle {
        arch,
        full_raw,
        full_waw,
        full_war,
        strict_raw,
        strict_waw,
        strict_war,
        filled_raw,
        filled_waw,
        filled_war,
        rootmax_raw,
        rootmax_waw,
        rootmax_war,
        classmax_raw,
        classmax_waw,
        classmax_war,
        cap_raw,
        cap_waw,
        cap_war,
        classcap_full_raw,
        calib_raw,
        calib_waw,
        calib_war,
        dep_class,
        prod_lat,
        prod_lat_root,
        pipe_pooled,
        war_role_falls,
        war_role_falls_def,
        reference_raw,
        reference_waw,
        reference_war,
        ctx_floors_coarse,
        bundle_mode,
        mimicry_fixed_stall,
        mimicry_min_after,
        mimicry_min_after_root,
        mimicry_self_interval,
        mimicry_issue_pair,
        mimicry_pipe_interval,
        figures_raw,
        figures_raw_pos,
        figures_raw_pos_max,
        figures_war,
        figures_waw,
        waw_law_own_forms,
        base,
        pred_floors_path,
        pred_floors_knobs,
        pred_floors: None,
        full_raw_sampled,
        strict_raw_sampled,
        pred_floors_sha256,
        rw_rule_roots: None,
        rw_rule_forms: None,
        rw_synth_opcodes: None,
    })
}

impl<'de> Deserialize<'de> for MinedBundle {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BundleVisitor;
        impl<'de> serde::de::Visitor<'de> for BundleVisitor {
            type Value = MinedBundle;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("MinedBundle map or positional MessagePack sequence")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                let named = MinedBundleNamed::deserialize(
                    serde::de::value::MapAccessDeserializer::new(map),
                )?;
                Ok(named.into())
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let arch: String = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &"arch"))?;
                let Some(full_raw) = seq.next_element::<AHashMap<String, Cycles>>()? else {
                    return Ok(MinedBundle {
                        arch,
                        ..Default::default()
                    });
                };
                deserialize_seq_after_two(arch, full_raw, seq)
            }
        }
        deserializer.deserialize_any(BundleVisitor)
    }
}

fn open_regular_nofollow_io(path: &Path) -> std::io::Result<fs::File> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
        const O_NOFOLLOW: i32 = 0o400000;
        #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
        const O_NOFOLLOW: i32 = 0o100000;
        #[cfg(target_os = "macos")]
        const O_NOFOLLOW: i32 = 0x0100;
        #[cfg(not(any(
            all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64", target_arch = "arm")),
            target_os = "macos"
        )))]
        const O_NOFOLLOW: i32 = 0;
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW)
            .open(path)?
    };
    #[cfg(not(unix))]
    let file = {
        let meta = fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "bundle path must name a regular non-symlink file",
            ));
        }
        fs::File::open(path)?
    };
    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "path must name a regular non-symlink file",
        ));
    }
    Ok(file)
}

fn open_regular_nofollow(path: &Path) -> Result<fs::File, String> {
    open_regular_nofollow_io(path).map_err(|e| e.to_string())
}

impl MinedBundle {
    /// Returns true if this bundle or any parent `base` holds at least one Layer-2 pair-floor, figure, or fall entry.
    pub fn has_any_entries(&self) -> bool {
        let cycle_maps = [
            &self.full_raw, &self.full_waw, &self.full_war, &self.strict_raw, &self.strict_waw, &self.strict_war,
            &self.filled_raw, &self.filled_waw, &self.filled_war, &self.rootmax_raw, &self.rootmax_waw,
            &self.rootmax_war, &self.classmax_raw, &self.classmax_waw, &self.classmax_war, &self.cap_raw,
            &self.cap_waw, &self.cap_war, &self.classcap_full_raw, &self.calib_raw, &self.calib_waw,
            &self.calib_war, &self.dep_class, &self.prod_lat, &self.prod_lat_root, &self.reference_raw,
            &self.reference_waw, &self.reference_war, &self.figures_raw, &self.figures_raw_pos,
            &self.figures_raw_pos_max, &self.figures_war, &self.figures_waw,
        ];
        if cycle_maps.iter().any(|m| !m.is_empty()) || !self.war_role_falls.is_empty() {
            return true;
        }
        self.base.as_ref().is_some_and(|b| b.has_any_entries())
    }

    /// Load binary `pred_floors` (`PFBIN002`) from `pred_floors_path` if set, resolving relative paths
    /// against `bundle_dir` and validating `expected_arch` and optional `pred_floors_sha256`.
    pub fn load_pred_floors(
        &mut self,
        expected_arch: Arch,
        bundle_dir: Option<&Path>,
    ) -> Result<(), TimingError> {
        // A digest names one sidecar; without a path on its own layer it would check nothing while the layer
        // underneath supplies other floors.
        if self.pred_floors_path.is_none() && self.pred_floors_sha256.is_some() {
            return Err(TimingError::MsgPack {
                path: "pred_floors_sha256".to_string(),
                detail: "a layer names a pred_floors_sha256 but no pred_floors_path".to_string(),
            });
        }
        if let Some(ref p) = self.pred_floors_path {
            let raw = Path::new(p);
            let mut comps = raw.components();
            let is_single_normal = matches!(
                (comps.next(), comps.next()),
                (Some(std::path::Component::Normal(_)), None)
            );
            if !is_single_normal {
                return Err(TimingError::MsgPack {
                    path: p.clone(),
                    detail: "pred_floors_path must be a single relative filename".to_string(),
                });
            }
            let dir = match bundle_dir {
                Some(d) if d.as_os_str().is_empty() => Path::new("."),
                Some(d) => d,
                None => {
                    return Err(TimingError::MsgPack {
                        path: p.clone(),
                        detail: "pred_floors_path requires a bundle directory".to_string(),
                    });
                }
            };
            let dir_canon = dir.canonicalize().map_err(|detail| TimingError::MsgPack {
                path: dir.display().to_string(),
                detail: detail.to_string(),
            })?;
            let resolved_canon = dir_canon.join(raw);
            let file = open_regular_nofollow(&resolved_canon).map_err(|detail| TimingError::MsgPack {
                path: resolved_canon.display().to_string(),
                detail,
            })?;
            let loaded = PredFloors::load_verified_file(
                file,
                &resolved_canon,
                expected_arch,
                self.pred_floors_sha256.as_deref(),
            )
            .map_err(|detail| TimingError::MsgPack {
                path: resolved_canon.display().to_string(),
                detail,
            })?;
            self.pred_floors = Some(Arc::new(loaded));
        }
        if let Some(ref mut base) = self.base {
            base.load_pred_floors(expected_arch, bundle_dir)?;
        }
        Ok(())
    }
    /// Parse from MessagePack (`.stim`) or JSON bytes, handling UTF-8 BOM and leading whitespace (L6).
    pub fn from_bytes(bytes: &[u8], label: &str) -> Result<Self, TimingError> {
        let no_bom = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
        let trimmed = no_bom
            .iter()
            .position(|b| !b.is_ascii_whitespace())
            .map_or(&no_bom[no_bom.len()..], |idx| &no_bom[idx..]);
        let bundle: Self = if trimmed.first() == Some(&b'{') {
            serde_json::from_slice(no_bom).map_err(|e| TimingError::Json {
                path: label.to_string(),
                source: e,
            })?
        } else {
            rmp_serde::from_slice(bytes).map_err(|e| TimingError::MsgPack {
                path: label.to_string(),
                detail: e.to_string(),
            })?
        };
        if !bundle.has_any_entries() {
            return Err(TimingError::EmptyBundle {
                path: label.to_string(),
            });
        }
        Ok(bundle)
    }

    /// Load from MessagePack (`.stim`) or JSON file via `open_regular_nofollow_io`.
    pub fn load(path: &Path) -> Result<Self, TimingError> {
        use std::io::Read;
        let label = path.display().to_string();
        let mut file = open_regular_nofollow_io(path).map_err(|source| TimingError::Io {
            path: label.clone(),
            source,
        })?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(|source| TimingError::Io {
            path: label.clone(),
            source,
        })?;
        Self::from_bytes(&bytes, &label)
    }

    /// Validate that this bundle and any `base` layer match `expected` architecture (L5).
    pub fn validate_arch(&self, expected: Arch) -> Result<(), TimingError> {
        let parsed = Arch::parse(&self.arch).map_err(|_| TimingError::ArchMismatch {
            expected: expected.as_str().to_string(),
            found: self.arch.clone(),
        })?;
        if parsed != expected {
            return Err(TimingError::ArchMismatch {
                expected: expected.as_str().to_string(),
                found: self.arch.clone(),
            });
        }
        if let Some(ref base) = self.base {
            base.validate_arch(expected)?;
        }
        Ok(())
    }

    /// The largest cycle count this bundle and its `base` hold, for `TimingDb::window_horizons`. A role fall's
    /// expected strict floor and role floor count too, as the WAR tier can answer the role floor. A map added to
    /// the bundle must be added here (the coverage test in this module fails otherwise).
    pub fn largest(&self) -> Cycles {
        let maps = [
            &self.full_raw, &self.full_waw, &self.full_war, &self.strict_raw, &self.strict_waw, &self.strict_war,
            &self.filled_raw, &self.filled_waw, &self.filled_war, &self.rootmax_raw, &self.rootmax_waw,
            &self.rootmax_war, &self.classmax_raw, &self.classmax_waw, &self.classmax_war, &self.cap_raw,
            &self.cap_waw, &self.cap_war, &self.classcap_full_raw, &self.calib_raw, &self.calib_waw,
            &self.calib_war, &self.dep_class, &self.prod_lat, &self.prod_lat_root, &self.reference_raw,
            &self.reference_waw, &self.reference_war, &self.ctx_floors_coarse, &self.figures_raw,
            &self.figures_raw_pos, &self.figures_raw_pos_max, &self.figures_war, &self.figures_waw,
        ];
        let in_maps = maps.iter().flat_map(|m| m.values()).copied().max().unwrap_or(0);
        let in_role_falls = self
            .war_role_falls
            .values()
            .map(|f| Cycles::try_from(f[0].max(f[1])).unwrap_or(Cycles::MAX))
            .max()
            .unwrap_or(0);
        let in_base = self.base.as_ref().map_or(0, |b| b.largest());
        in_maps.max(in_role_falls).max(in_base)
    }
}

/// Strong clean-window floors parsed from repo-local `sass-isa/timing/contract_positions.json`.
#[derive(Debug, Clone, Default)]
pub struct ContractPositions {
    pub exact_pos: AHashMap<String, Cycles>,
    pub pooled: AHashMap<String, Cycles>,
    pub strong_pools: AHashMap<String, Cycles>,
    pub sampled_keys: AHashSet<String>,
}

const STRONG_MIN_N: u64 = 30;

impl ContractPositions {
    pub fn load(arch: Arch, path: &Path) -> Result<Self, TimingError> {
        let bytes = fs::read(path).map_err(|e| TimingError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        let val: Value = serde_json::from_slice(&bytes).map_err(|e| TimingError::Json {
            path: path.display().to_string(),
            source: e,
        })?;
        let mut out = Self::default();
        let arch_s = arch.as_str();
        if let Some(obj) = val
            .get("archs")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            for (k, v) in obj {
                if let Some(arr) = v.as_array() {
                    if let Some(cy) = arr.first().and_then(|x| x.as_u64()) {
                        out.exact_pos
                            .insert(k.clone(), crate::checked_cycles(cy, "contract_positions.archs")?);
                    }
                    if arr.get(1).and_then(|x| x.as_u64()).unwrap_or(0) > 0 {
                        out.sampled_keys.insert(k.clone());
                    }
                }
            }
        }
        if let Some(obj) = val
            .get("pools")
            .and_then(|x| x.get(arch_s))
            .and_then(|x| x.as_object())
        {
            for (k, v) in obj {
                if let Some(arr) = v.as_array() {
                    if let Some(cy) = arr.first().and_then(|x| x.as_u64()) {
                        let cy_c = crate::checked_cycles(cy, "contract_positions.pools")?;
                        out.pooled.insert(k.clone(), cy_c);
                        let reads = arr.get(1).and_then(|x| x.as_u64()).unwrap_or(0);
                        if reads > 0 {
                            out.sampled_keys.insert(k.clone());
                        }
                        if reads >= STRONG_MIN_N {
                            out.strong_pools.insert(k.clone(), cy_c);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Return true when no exact, pooled, strong-pool, or sampled contract entries exist for this architecture.
    pub fn is_empty(&self) -> bool {
        self.exact_pos.is_empty()
            && self.pooled.is_empty()
            && self.strong_pools.is_empty()
            && self.sampled_keys.is_empty()
    }

    /// The largest cycle count the contract positions hold, for `TimingDb::window_horizons`.
    pub fn largest(&self) -> Cycles {
        self.exact_pos
            .values()
            .chain(self.pooled.values())
            .chain(self.strong_pools.values())
            .copied()
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TimingDb;

    // Every map of cycle counts in the bundle counts in `largest`, or the verifier could drop a window before a floor
    // that map answers (V16). Each empty map of a default bundle gets one entry of 300: either it is not a map of
    // cycle counts and does not parse, or `largest` sees the 300. A 300 in the base bundle alone counts too.
    #[test]
    fn largest_sees_every_map_of_cycle_counts() {
        let empty = serde_json::to_value(MinedBundle::default()).unwrap();
        let keys: Vec<String> = empty
            .as_object()
            .unwrap()
            .iter()
            .filter(|(_, v)| v.as_object().is_some_and(|o| o.is_empty()))
            .map(|(k, _)| k.clone())
            .collect();
        assert!(keys.len() >= 34, "{keys:?}");
        for key in keys {
            let mut v = empty.clone();
            v[key.as_str()] = serde_json::json!({"k": 300});
            if let Ok(b) = serde_json::from_value::<MinedBundle>(v) {
                assert_eq!(b.largest(), 300, "{key}");
            }
        }
        let based: MinedBundle =
            serde_json::from_value(serde_json::json!({"arch": "sm_103a", "base": {"arch": "sm_103a", "full_raw": {"k": 300}}}))
                .unwrap();
        assert_eq!(based.largest(), 300);
        let mut falls = MinedBundle::default();
        falls.war_role_falls.insert("k".into(), [300, 2, 40, 40]);
        assert_eq!(falls.largest(), 300);
    }

    // A MessagePack bundle (`.stim`) carries a cycle count past 255 as itself (T16).
    #[test]
    fn a_messagepack_bundle_holds_300() {
        let mut b = MinedBundle { arch: "sm_103a".into(), ..Default::default() };
        b.full_raw.insert("IADD3|R|FADD".into(), 300);
        let path = std::env::temp_dir().join(format!("sass_tdb_stim_300_{}.stim", std::process::id()));
        std::fs::write(&path, rmp_serde::to_vec_named(&b).unwrap()).unwrap();
        let loaded = MinedBundle::load(&path);
        std::fs::remove_file(&path).unwrap();
        let loaded = loaded.unwrap();
        assert_eq!(loaded.full_raw.get("IADD3|R|FADD").copied(), Some(300));
        assert_eq!(loaded.largest(), 300);
    }

    #[test]
    fn positional_messagepack_keeps_base_position_and_handles_trailing_fields() {
        #[derive(serde::Serialize, Default)]
        struct LegacyBundle {
            arch: String,
            full_raw: AHashMap<String, Cycles>,
            full_waw: AHashMap<String, Cycles>,
            full_war: AHashMap<String, Cycles>,
            strict_raw: AHashMap<String, Cycles>,
            strict_waw: AHashMap<String, Cycles>,
            strict_war: AHashMap<String, Cycles>,
            filled_raw: AHashMap<String, Cycles>,
            filled_waw: AHashMap<String, Cycles>,
            filled_war: AHashMap<String, Cycles>,
            rootmax_raw: AHashMap<String, Cycles>,
            rootmax_waw: AHashMap<String, Cycles>,
            rootmax_war: AHashMap<String, Cycles>,
            classmax_raw: AHashMap<String, Cycles>,
            classmax_waw: AHashMap<String, Cycles>,
            classmax_war: AHashMap<String, Cycles>,
            cap_raw: AHashMap<String, Cycles>,
            cap_waw: AHashMap<String, Cycles>,
            cap_war: AHashMap<String, Cycles>,
            classcap_full_raw: AHashMap<String, Cycles>,
            calib_raw: AHashMap<String, Cycles>,
            calib_waw: AHashMap<String, Cycles>,
            calib_war: AHashMap<String, Cycles>,
            dep_class: AHashMap<String, Cycles>,
            prod_lat: AHashMap<String, Cycles>,
            prod_lat_root: AHashMap<String, Cycles>,
            pipe_pooled: AHashSet<String>,
            war_role_falls: AHashMap<String, [u32; 4]>,
            war_role_falls_def: Option<String>,
            reference_raw: AHashMap<String, Cycles>,
            reference_waw: AHashMap<String, Cycles>,
            reference_war: AHashMap<String, Cycles>,
            ctx_floors_coarse: AHashMap<String, Cycles>,
            bundle_mode: Option<String>,
            mimicry_fixed_stall: AHashMap<String, u8>,
            mimicry_min_after: AHashMap<String, u8>,
            mimicry_min_after_root: AHashMap<String, u8>,
            mimicry_self_interval: AHashMap<String, u8>,
            mimicry_issue_pair: AHashMap<String, u8>,
            mimicry_pipe_interval: AHashMap<String, u8>,
            figures_raw: AHashMap<String, Cycles>,
            figures_raw_pos: AHashMap<String, Cycles>,
            figures_raw_pos_max: AHashMap<String, Cycles>,
            figures_war: AHashMap<String, Cycles>,
            figures_waw: AHashMap<String, Cycles>,
            waw_law_own_forms: Option<AHashSet<String>>,
            base: Option<Box<LegacyBundle>>,
        }

        let legacy = LegacyBundle {
            arch: "sm_100a".into(),
            full_raw: [("FFMA|R|FADD".into(), 12)].into_iter().collect(),
            base: Some(Box::new(LegacyBundle {
                arch: "sm_100a".into(),
                full_raw: [("IADD3|R|IADD3".into(), 5)].into_iter().collect(),
                ..Default::default()
            })),
            ..Default::default()
        };
        let path = std::env::temp_dir().join(format!("sass_tdb_legacy_pos_{}.stim", std::process::id()));
        std::fs::write(&path, rmp_serde::to_vec(&legacy).unwrap()).unwrap();
        let decoded = MinedBundle::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(decoded.full_raw.get("FFMA|R|FADD").copied(), Some(12));
        assert_eq!(decoded.base.as_ref().and_then(|b| b.full_raw.get("IADD3|R|IADD3").copied()), Some(5));
        assert!(decoded.pred_floors_path.is_none());
        assert!(decoded.full_raw_sampled.is_none());

        // Round-trip a new MinedBundle with None before Some in positional MessagePack.
        let mut modern = MinedBundle {
            arch: "sm_100a".into(),
            base: Some(Box::new(MinedBundle {
                arch: "sm_100a".into(),
                strict_raw: [("FFMA|R|FADD".into(), 10)].into_iter().collect(),
                ..Default::default()
            })),
            pred_floors_path: None,
            pred_floors_knobs: Some(PredFloorsKnobs::default()),
            full_raw_sampled: Some(["FFMA|R|FADD".into()].into_iter().collect()),
            ..Default::default()
        };
        modern.full_raw.insert("FFMA|R|FADD".into(), 10);
        let vec_bytes = rmp_serde::to_vec(&modern).unwrap();
        let round: MinedBundle = rmp_serde::from_slice(&vec_bytes).unwrap();
        assert_eq!(round.base.as_ref().and_then(|b| b.strict_raw.get("FFMA|R|FADD").copied()), Some(10));
        assert!(round.pred_floors_path.is_none());
        assert!(round.pred_floors_knobs.is_some());
        assert!(round.full_raw_sampled.as_ref().is_some_and(|s| s.contains("FFMA|R|FADD")));

        // Backwards-compatible decoding of older Layout B bundles with
        // skip_serializing_if on pred_floors_path & pred_floors_knobs before base.
        #[derive(serde::Serialize, Default)]
        struct LayoutBPrefix {
            arch: String,
            full_raw: AHashMap<String, Cycles>,
            full_waw: AHashMap<String, Cycles>,
            full_war: AHashMap<String, Cycles>,
            strict_raw: AHashMap<String, Cycles>,
            strict_waw: AHashMap<String, Cycles>,
            strict_war: AHashMap<String, Cycles>,
            filled_raw: AHashMap<String, Cycles>,
            filled_waw: AHashMap<String, Cycles>,
            filled_war: AHashMap<String, Cycles>,
            rootmax_raw: AHashMap<String, Cycles>,
            rootmax_waw: AHashMap<String, Cycles>,
            rootmax_war: AHashMap<String, Cycles>,
            classmax_raw: AHashMap<String, Cycles>,
            classmax_waw: AHashMap<String, Cycles>,
            classmax_war: AHashMap<String, Cycles>,
            cap_raw: AHashMap<String, Cycles>,
            cap_waw: AHashMap<String, Cycles>,
            cap_war: AHashMap<String, Cycles>,
            classcap_full_raw: AHashMap<String, Cycles>,
            calib_raw: AHashMap<String, Cycles>,
            calib_waw: AHashMap<String, Cycles>,
            calib_war: AHashMap<String, Cycles>,
            dep_class: AHashMap<String, Cycles>,
            prod_lat: AHashMap<String, Cycles>,
            prod_lat_root: AHashMap<String, Cycles>,
            pipe_pooled: AHashSet<String>,
            war_role_falls: AHashMap<String, [u32; 4]>,
            war_role_falls_def: Option<String>,
            reference_raw: AHashMap<String, Cycles>,
            reference_waw: AHashMap<String, Cycles>,
            reference_war: AHashMap<String, Cycles>,
            ctx_floors_coarse: AHashMap<String, Cycles>,
            bundle_mode: Option<String>,
            mimicry_fixed_stall: AHashMap<String, u8>,
            mimicry_min_after: AHashMap<String, u8>,
            mimicry_min_after_root: AHashMap<String, u8>,
            mimicry_self_interval: AHashMap<String, u8>,
            mimicry_issue_pair: AHashMap<String, u8>,
            mimicry_pipe_interval: AHashMap<String, u8>,
            figures_raw: AHashMap<String, Cycles>,
            figures_raw_pos: AHashMap<String, Cycles>,
            figures_raw_pos_max: AHashMap<String, Cycles>,
            figures_war: AHashMap<String, Cycles>,
            figures_waw: AHashMap<String, Cycles>,
            waw_law_own_forms: Option<AHashSet<String>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pred_floors_path: Option<String>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pred_floors_knobs: Option<PredFloorsKnobs>,
            base: Option<Box<LayoutBPrefix>>,
        }
        let mk_b = |path: Option<&str>, knobs: Option<PredFloorsKnobs>, base: Option<Box<LayoutBPrefix>>| LayoutBPrefix {
            arch: "sm_100a".into(),
            full_raw: [("FFMA|R|FADD".into(), 9)].into_iter().collect(),
            pred_floors_path: path.map(str::to_string),
            pred_floors_knobs: knobs,
            base,
            ..Default::default()
        };
        let b_inner = Box::new(mk_b(Some("base.pfbin"), None, None));
        for (label, case, exp_p, exp_k, exp_b) in [
            ("3-elem all Some", mk_b(Some("top.pfbin"), Some(PredFloorsKnobs::default()), Some(b_inner)), Some("top.pfbin"), true, true),
            ("3-elem None base", mk_b(Some("top.pfbin"), Some(PredFloorsKnobs::default()), None), Some("top.pfbin"), true, false),
            ("2-elem path+base", mk_b(Some("top.pfbin"), None, Some(Box::new(mk_b(None, None, None)))), Some("top.pfbin"), false, true),
            ("2-elem knobs+base", mk_b(None, Some(PredFloorsKnobs::default()), Some(Box::new(mk_b(None, None, None)))), None, true, true),
            ("1-elem base only", mk_b(None, None, Some(Box::new(mk_b(None, None, None)))), None, false, true),
        ] {
            let enc = rmp_serde::to_vec(&case).unwrap();
            let dec: MinedBundle = rmp_serde::from_slice(&enc).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(dec.pred_floors_path.as_deref(), exp_p, "{label}");
            assert_eq!(dec.pred_floors_knobs.is_some(), exp_k, "{label}");
            assert_eq!(dec.base.is_some(), exp_b, "{label}");
        }
        // Truncated 3-elem Layout C [None, Some(path), Some(knobs)] is unambiguous from Layout B.
        let layout_c3 = MinedBundle {
            arch: "sm_100a".into(),
            full_raw: [("IADD3|R|IADD3".into(), 4)].into_iter().collect(),
            pred_floors_path: Some("c.pfbin".into()),
            pred_floors_knobs: Some(PredFloorsKnobs::default()),
            ..Default::default()
        };
        let c3_dec: MinedBundle = rmp_serde::from_slice(&rmp_serde::to_vec(&layout_c3).unwrap()).unwrap();
        assert_eq!(c3_dec.pred_floors_path.as_deref(), Some("c.pfbin"));
        assert!(c3_dec.pred_floors_knobs.is_some());
        assert!(c3_dec.base.is_none());
        // Malformed 2-slot tail (e.g. [Str, Str]) fails closed.
        let mut raw_bad = rmp_serde::to_vec(&legacy).unwrap();
        // `legacy` has 47 elements (MsgPack fixarray/array16 `0xdc, 0x00, 0x2f` + 46 prefix + nil base).
        // Bump length to 48 (`0x30`) and append a trailing Str `"extra"` to form [null, "extra"]? No: replace nil base + append.
        // Simpler: use LayoutBPrefix with pred_floors_path="a", base=None (47 elements: 46 prefix + "a"), bump array len 47->48 and append `"b"`.
        let mut bad_src = rmp_serde::to_vec(&mk_b(Some("a"), None, None)).unwrap();
        assert_eq!(&bad_src[0..3], &[0xdc, 0x00, 0x30]);
        assert_eq!(bad_src.pop(), Some(0xc0)); // replace nil base with a second trailing Str ("b")
        bad_src.extend_from_slice(&rmp_serde::to_vec("b").unwrap());
        assert!(rmp_serde::from_slice::<MinedBundle>(&bad_src).is_err());
        let _ = &mut raw_bad;
    }

    #[test]
    fn empty_bundle_refuses_and_populated_base_or_relative_sidecar_loads() {
        let dir = std::env::temp_dir().join(format!("sass_tdb_item23_25_{}", std::process::id()));
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();

        // Item 23: empty JSON (`{"arch":"sm_100a"}`) and empty `.stim` both refuse with EmptyBundle.
        let empty_js = dir.join("empty.json");
        std::fs::write(&empty_js, br#"{"arch":"sm_100a"}"#).unwrap();
        assert!(matches!(
            MinedBundle::load(&empty_js),
            Err(TimingError::EmptyBundle { .. })
        ));
        let empty_stim = dir.join("empty.stim");
        let eb = MinedBundle {
            arch: "sm_100a".into(),
            ..Default::default()
        };
        std::fs::write(&empty_stim, rmp_serde::to_vec(&eb).unwrap()).unwrap();
        assert!(matches!(
            MinedBundle::load(&empty_stim),
            Err(TimingError::EmptyBundle { .. })
        ));
        assert!(matches!(
            TimingDb::load_with_extras(Arch::Sm100a, None, None, None, Some(&empty_js)),
            Err(TimingError::EmptyBundle { .. })
        ));

        // Item 23: non-Layer-2 fields alone (empty.pfbin sidecar, ctx_floors_coarse, mimicry_*, *_sampled) refuse EmptyBundle.
        let (empty_pf_bytes, _) = crate::pred_floors::test_encode_minimal_pfbin002("sm_100a");
        std::fs::write(dir.join("empty.pfbin"), &empty_pf_bytes).unwrap();
        for (name, body) in [
            ("only_pfbin.json", r#"{"arch":"sm_100a","pred_floors_path":"empty.pfbin"}"#),
            ("only_ctx.json", r#"{"arch":"sm_100a","ctx_floors_coarse":{"FFMA":3}}"#),
            ("only_mimicry.json", r#"{"arch":"sm_100a","mimicry_fixed_stall":{"EXIT":5}}"#),
            ("only_sampled.json", r#"{"arch":"sm_100a","full_raw_sampled":["FFMA|R|FADD"]}"#),
        ] {
            let p = dir.join(name);
            std::fs::write(&p, body).unwrap();
            assert!(
                matches!(MinedBundle::load(&p), Err(TimingError::EmptyBundle { .. })),
                "{name} must refuse with EmptyBundle"
            );
            assert!(
                matches!(
                    TimingDb::load_with_extras(Arch::Sm100a, None, None, None, Some(&p)),
                    Err(TimingError::EmptyBundle { .. })
                ),
                "TimingDb::load_with_extras({name}) must refuse with EmptyBundle"
            );
        }

        // Item 23: empty top with populated base succeeds.
        let with_base = dir.join("with_base.json");
        std::fs::write(
            &with_base,
            br#"{"arch":"sm_100a","base":{"arch":"sm_100a","full_raw":{"IADD3|R|IADD3":4}}}"#,
        )
        .unwrap();
        assert!(MinedBundle::load(&with_base).is_ok());

        // Item 25: relative pred_floors_path + pred_floors_sha256 resolves against bundle_dir regardless of CWD.
        let (pf_bytes, pf_hex) = crate::pred_floors::test_encode_minimal_pfbin002("sm_100a");
        std::fs::write(sub.join("sidecar.pfbin"), &pf_bytes).unwrap();
        let sidecar_bundle = sub.join("b.json");
        std::fs::write(
            &sidecar_bundle,
            serde_json::json!({
                "arch": "sm_100a",
                "full_raw": {"IADD3|R|IADD3": 4},
                "pred_floors_path": "sidecar.pfbin",
                "pred_floors_sha256": pf_hex,
            })
            .to_string(),
        )
        .unwrap();
        let db = TimingDb::load_with_extras(Arch::Sm100a, None, None, None, Some(&sidecar_bundle)).unwrap();
        assert!(db.pred_floors().is_some(), "relative sidecar must load against bundle_dir");

        // Mismatched pred_floors_sha256 must fail closed.
        let bad_hex = format!(
            "{}{}",
            if pf_hex.starts_with('0') { '1' } else { '0' },
            &pf_hex[1..]
        );
        std::fs::write(
            &sidecar_bundle,
            serde_json::json!({
                "arch": "sm_100a",
                "full_raw": {"IADD3|R|IADD3": 4},
                "pred_floors_path": "sidecar.pfbin",
                "pred_floors_sha256": bad_hex,
            })
            .to_string(),
        )
        .unwrap();
        assert!(TimingDb::load_with_extras(Arch::Sm100a, None, None, None, Some(&sidecar_bundle)).is_err());

        // item 21: pipe_pooled-only bundles (top-level or in base) refuse with EmptyBundle.
        for (name, body) in [
            ("only_pipe_pooled.json", br#"{"arch":"sm_100a","pipe_pooled":["IADD3|pipe_alu|pipe_fma|R"]}"#.as_slice()),
            ("base_only_pipe_pooled.json", br#"{"arch":"sm_100a","base":{"arch":"sm_100a","pipe_pooled":["IADD3|pipe_alu|pipe_fma|R"]}}"#.as_slice()),
        ] {
            let p = dir.join(name);
            std::fs::write(&p, body).unwrap();
            assert!(
                matches!(MinedBundle::load(&p), Err(TimingError::EmptyBundle { .. })),
                "{name} must refuse with EmptyBundle"
            );
        }

        // item 22: short positional .stim prefixes and >52 trailing elements load cleanly.
        let short2 = dir.join("short2.stim");
        std::fs::write(&short2, rmp_serde::to_vec(&("sm_100a", std::collections::BTreeMap::from([("IADD3|R|IADD3", 4u16)]))).unwrap()).unwrap();
        let b_short2 = MinedBundle::load(&short2).unwrap();
        assert_eq!(b_short2.full_raw.get("IADD3|R|IADD3"), Some(&4));

        let mut eb54 = MinedBundle {
            arch: "sm_100a".into(),
            ..Default::default()
        };
        eb54.full_raw.insert("IADD3|R|IADD3".into(), 5);
        let mut buf54 = rmp_serde::to_vec(&eb54).unwrap();
        assert_eq!(&buf54[..3], &[0xdc, 0x00, 52]);
        buf54[2] = 54;
        buf54.extend_from_slice(&[0xc0, 0xc0]);
        let long54 = dir.join("long54.stim");
        std::fs::write(&long54, buf54).unwrap();
        let b_long54 = MinedBundle::load(&long54).unwrap();
        assert_eq!(b_long54.full_raw.get("IADD3|R|IADD3"), Some(&5));

        // Sidecar path confinement: absolute, parent-relative, subdirectory, and symlink paths must fail closed
        // (both at the top layer and inside a nested base layer).
        let outer = std::env::temp_dir().join(format!("sass_pf_outer_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&outer);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::create_dir_all(&outer).unwrap();
        std::fs::write(dir.join("sub/sidecar.pfbin"), &pf_bytes).unwrap();
        std::fs::write(outer.join("outer.pfbin"), &pf_bytes).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("sidecar.pfbin"), dir.join("link.pfbin")).unwrap();

        let bad_cases: Vec<(&str, serde_json::Value)> = vec![
            ("abs", serde_json::json!({"arch": "sm_100a", "full_raw": {"IADD3|R|IADD3": 4}, "pred_floors_path": dir.join("sidecar.pfbin").to_string_lossy().to_string()})),
            ("parent", serde_json::json!({"arch": "sm_100a", "full_raw": {"IADD3|R|IADD3": 4}, "pred_floors_path": format!("../{}/outer.pfbin", outer.file_name().unwrap().to_string_lossy())})),
            ("subdir", serde_json::json!({"arch": "sm_100a", "full_raw": {"IADD3|R|IADD3": 4}, "pred_floors_path": "sub/sidecar.pfbin"})),
            #[cfg(unix)]
            ("symlink", serde_json::json!({"arch": "sm_100a", "full_raw": {"IADD3|R|IADD3": 4}, "pred_floors_path": "link.pfbin"})),
            ("nested_parent", serde_json::json!({
                "arch": "sm_100a",
                "full_raw": {"IADD3|R|IADD3": 4},
                "base": {"arch": "sm_100a", "full_raw": {"IADD3|R|IADD3": 4}, "pred_floors_path": "../escape.pfbin"},
            })),
        ];
        for (label, doc) in bad_cases {
            let bp = dir.join(format!("bad_{label}.json"));
            std::fs::write(&bp, doc.to_string()).unwrap();
            assert!(
                TimingDb::load_with_extras(Arch::Sm100a, None, None, None, Some(&bp)).is_err(),
                "{label} pred_floors_path must fail closed"
            );
        }

        // TimingDb::load_with_bundle_bytes loads in-memory JSON + sidecar without pathname reopen,
        // and MinedBundle::load refuses symlinks via open_regular_nofollow_io.
        let valid_bytes = serde_json::json!({
            "arch": "sm_100a",
            "full_raw": {"IADD3|R|IADD3": 4},
            "pred_floors_path": "sidecar.pfbin",
            "pred_floors_sha256": pf_hex,
        })
        .to_string();
        let db_mem = TimingDb::load_with_bundle_bytes(
            Arch::Sm100a,
            None,
            None,
            None,
            Some(valid_bytes.as_bytes()),
            Some(&sub),
        )
        .unwrap();
        assert!(db_mem.pred_floors().is_some(), "bundle bytes must load sidecar against bundle_dir");
        #[cfg(unix)]
        {
            std::fs::write(sub.join("real_bundle.json"), &valid_bytes).unwrap();
            std::os::unix::fs::symlink(sub.join("real_bundle.json"), sub.join("sym_bundle.json")).unwrap();
            assert!(
                matches!(MinedBundle::load(&sub.join("sym_bundle.json")), Err(TimingError::Io { .. })),
                "MinedBundle::load must reject symlink bundle paths"
            );
        }

        let _ = std::fs::remove_dir_all(&outer);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
