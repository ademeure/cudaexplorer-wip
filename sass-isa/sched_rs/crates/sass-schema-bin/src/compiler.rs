//! Schema JSON compiler and content-addressed binary `.sisa` cache.

use crate::ctl_legality::CompiledControlLegality;
use crate::when::{compile_when, parse_windows, CompiledCond};
use ahash::{AHashMap, AHashSet};
use sass_ir::{Arch, CellId, FlowKind, PipeClass};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};
use thiserror::Error;

const SISA_MAGIC: &[u8; 8] = b"SISA0011";
const SEMANTICS_JSON: &str = include_str!("../semantics.json");
/// What a cached image's bytes depend on besides the schema files: this crate's and the IR's sources, and
/// the manifests and lock that pick the serializers and their features (serde_json's preserve_order sets
/// the variant order). They are hashed into the digest, so a build that changes any of them never reads an
/// image an older build wrote.
const BUILD_SOURCES: [&str; 9] = [
    include_str!("compiler.rs"),
    include_str!("ctl_legality.rs"),
    include_str!("decoder.rs"),
    include_str!("lib.rs"),
    include_str!("when.rs"),
    include_str!("../../sass-ir/src/lib.rs"),
    include_str!("../Cargo.toml"),
    include_str!("../../../Cargo.toml"),
    include_str!("../../../Cargo.lock"),
];

#[derive(Debug, Error)]
pub enum SchemaError {
    #[error("I/O error reading schema file {path}: {source}")]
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
    #[error("invalid schema structure: {0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RwRole {
    Write,
    Read,
    ReadWrite,
    None,
}

impl RwRole {
    fn parse(s: &str) -> Self {
        match s {
            "W" => Self::Write,
            "R" => Self::Read,
            "RW" => Self::ReadWrite,
            _ => Self::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RwSlot {
    pub role: RwRole,
    pub width: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CompiledRwVariant {
    pub operands: Vec<RwSlot>,
    pub states: AHashMap<String, Vec<RwSlot>>,
    /// True when no corpus row backs the variant's `operands` (its annotation's `source` is `synth`, or it counts
    /// no row), so only the forms `states` names have an attested read-write set here. With no `states`, the forms
    /// the oracle probed are attested too, which the scheduler learns from its bundle (`rw_synth_opcodes`).
    pub operands_unattested: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DqCond {
    Equals { windows: Vec<(u8, u8)>, val: u128 },
    NotEquals { windows: Vec<(u8, u8)>, val: u128 },
    Nonzero { windows: Vec<(u8, u8)> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RwClause {
    pub windows: Vec<(u8, u8)>,
    pub values: Vec<u128>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredSpec {
    pub start: u8,
    pub len: u8,
    pub uniform: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledModGroup {
    pub id: Option<String>,
    pub multiemit: bool,
    pub compound: bool,
    pub faithful: bool,
    pub windows: Vec<(u8, u8)>,
    pub values: Vec<(u64, String)>,
    pub value_attach: Vec<(u64, String)>,
    pub attach_slot: Option<String>,
    pub emit_when: Option<Vec<CompiledCond>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledFlag {
    pub name: String,
    pub bit: u8,
    pub when_bit_set: Option<u8>,
    pub when_bit_clear: Option<u8>,
    pub emit_when: Option<Vec<CompiledCond>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledCondMod {
    pub token: String,
    pub when: Vec<CompiledCond>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledSubOp {
    pub kind: String,
    pub role: Option<String>,
    pub windows: Vec<(u8, u8)>,
    pub value_offset: i64,
    pub emit_when: Option<Vec<CompiledCond>>,
    pub emit_bit_clear: Option<u8>,
    pub emit_bit_set: Option<u8>,
    pub is_64_const: bool,
    pub mod_group: Option<CompiledModGroup>,
    pub imm_signed: Option<bool>,
    #[serde(default)]
    pub signed_short: bool,
    #[serde(default = "default_imm_scale")]
    pub imm_scale: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmitMode {
    Always,
    Never,
    NonSentinel,
    NonZero,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledBranchTarget {
    pub windows: Vec<(u8, u8)>,
    pub scale: i64,
    pub offset: i64,
    pub offset_when: Option<Vec<CompiledCond>>,
    pub imm_signed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValueTableEntry {
    Cell { cell: CellId, negated_pred: bool },
    ZeroReg,
    PredConst { negated: bool },
    Invalid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledOperand {
    pub index: u8,
    pub kind: String,
    pub constant_text: Option<String>,
    pub windows: Vec<(u8, u8)>,
    pub value_offset: i64,
    pub emit_mode: EmitMode,
    pub emit_when: Option<Vec<CompiledCond>>,
    pub emit_force_when: Option<Vec<CompiledCond>>,
    pub reuse_bit: Option<u8>,
    pub desc_mode_bit: Option<(u8, u8)>,
    pub desc_mode_when: Option<Vec<CompiledCond>>,
    pub sub_operands: Vec<CompiledSubOp>,
    pub branch_target: Option<CompiledBranchTarget>,
    pub imm_signed: Option<bool>,
    #[serde(default)]
    pub imm_signed_bit: Option<(u8, u8)>,
    #[serde(default = "default_imm_scale")]
    pub imm_scale: i64,
    #[serde(default)]
    pub value_table: Vec<(u16, ValueTableEntry)>,
    #[serde(default)]
    pub mod_group: Option<CompiledModGroup>,
    /// Bit index of the `cNOT` flag on `P`/`UP` operands (`!PT`, `!UPT`, etc.).
    #[serde(default)]
    pub cnot_bit: Option<u8>,
    /// Every flag the operand may print (`cNEG` for `-R4`, `cINV` for `~R4`, `cABS`, `cNOT`), each with the bit that
    /// sets it and the bit its meaning depends on.
    #[serde(default)]
    pub op_flags: Vec<CompiledFlag>,
    /// For a BMOV operand, the sorted keys of its table whose printed token is not one plain word, each with whether
    /// it begins with a word character (`printed_nonword_keys`); empty for every other operand.
    #[serde(default)]
    pub nonword_keys: Vec<(u16, bool)>,
    /// For a CONST operand, the names its table prints that the compiled table does not keep, sorted by key: special
    /// values such as `gsb0`, `MEXITED` or `PPPPPPPP`, never a `???N` placeholder (`printed_const_names`). The rule
    /// mirror reads `gsb0` here.
    #[serde(default)]
    pub const_names: Vec<(u16, String)>,
}

const fn default_imm_scale() -> i64 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledVariant {
    pub id: u32,
    pub variant_key: String,
    pub base_name: String,
    pub opcode_start: u8,
    pub opcode_len: u8,
    pub opcode_value: u64,
    pub opcode_parts: Vec<(u8, u8, u64)>,
    pub opcode_parts_specificity: i64,
    pub dq_clauses: Vec<DqCond>,
    pub route_when: Vec<RwClause>,
    pub reserved_bits: Vec<(u8, u8, u64)>,
    pub predicate: Option<PredSpec>,
    pub constant_modifiers: Vec<String>,
    pub modifier_groups: Vec<CompiledModGroup>,
    pub modifier_order: Option<Vec<String>>,
    pub flags: Vec<CompiledFlag>,
    pub conditional_modifiers: Vec<CompiledCondMod>,
    pub reuse_gate_bit: Option<u8>,
    pub operands: Vec<CompiledOperand>,
    pub branch_target: Option<CompiledBranchTarget>,
    pub rw: CompiledRwVariant,
    pub base_pipe: PipeClass,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpcodeBucket {
    pub start: u8,
    pub len: u8,
    pub map: AHashMap<u64, Vec<u32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredBankOpSpec {
    pub kind: String,
    pub write_pred: bool,
    pub read_pred: bool,
    pub whole_bank: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledSemantics {
    pub scoreboard_producers: AHashSet<String>,
    pub fp64_scoreboard_producers: AHashSet<String>,
    pub hfp16_scoreboard_producers: AHashSet<String>,
    pub async_scoreboard_producers: AHashSet<String>,
    pub store_async_read_roots: AHashSet<String>,
    pub war_async_read_roots: AHashSet<String>,
    pub barrier_only_roots: AHashSet<String>,
    pub sb_raw_law_producers: AHashSet<String>,
    pub sb_waw_law_producers: AHashSet<String>,
    pub issue_floor_breaks: AHashSet<String>,
    pub wide_imad_roots: AHashSet<String>,
    pub wide_imad_mods: AHashSet<String>,
    pub pred_bank_ops: AHashMap<String, PredBankOpSpec>,
    pub memory_addr_ops: AHashSet<String>,
    pub flow_map: AHashMap<String, FlowKind>,
    pub mma_roots: AHashSet<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledSchema {
    pub arch: Arch,
    pub digest_hex: String,
    pub variants: Vec<CompiledVariant>,
    pub buckets: Vec<OpcodeBucket>,
    pub mod_order_by_mnemonic: AHashMap<String, Vec<String>>,
    pub root_pipes: AHashMap<String, PipeClass>,
    pub control_legality: Option<CompiledControlLegality>,
    pub semantics: CompiledSemantics,
}

impl CompiledSchema {
    /// Construct a legal `PT`-predicated `NOP` base word (`stall=1, yield=0, wb=7, rb=7`)
    /// from the schema's canonical `NOP` variant.
    pub fn nop_word(&self) -> Option<u128> {
        let v = self
            .variants
            .iter()
            .find(|v| v.base_name == "NOP" && v.operands.is_empty())
            .or_else(|| self.variants.iter().find(|v| v.base_name == "NOP"))?;
        let mut w = 0u128;
        w |= (v.opcode_value as u128) << v.opcode_start;
        for &(st, _ln, val) in &v.opcode_parts {
            w |= (val as u128) << st;
        }
        for &(st, _ln, val) in &v.reserved_bits {
            w |= (val as u128) << st;
        }
        if let Some(ref p) = v.predicate {
            w |= 7u128 << p.start; // PT
        }
        Some(sass_ir::CtrlWord::empty().pack_into_u128(w, false))
    }
}

#[derive(Deserialize)]
struct RawSemantics {
    scoreboard_producers: Vec<String>,
    fp64_scoreboard_producers: Vec<String>,
    hfp16_scoreboard_producers: Vec<String>,
    async_scoreboard_producers: Vec<String>,
    store_async_read_roots: Vec<String>,
    war_async_read_roots: Vec<String>,
    barrier_only_roots: Vec<String>,
    sb_raw_law_producers: Vec<String>,
    sb_waw_law_producers: Vec<String>,
    issue_floor_breaks: Vec<String>,
    wide_imad_roots: Vec<String>,
    wide_imad_mods: Vec<String>,
    pred_bank_ops: BTreeMap<String, PredBankOpSpec>,
    memory_addr_ops: Vec<String>,
    flow_map: BTreeMap<String, String>,
    mma_roots: Vec<String>,
}

fn compile_semantics() -> Result<CompiledSemantics, SchemaError> {
    let raw: RawSemantics =
        serde_json::from_str(SEMANTICS_JSON).map_err(|e| SchemaError::Json {
            path: "embedded semantics.json".into(),
            source: e,
        })?;
    let mut flow_map = AHashMap::new();
    for (k, v) in raw.flow_map {
        let fk = match v.as_str() {
            "branch" => FlowKind::Branch { conditional: true },
            "indirect_branch" => FlowKind::IndirectBranch,
            "call" => FlowKind::Call,
            "ret" => FlowKind::Ret,
            "exit" => FlowKind::Exit,
            "set_sync" => FlowKind::SetSync,
            "sync" => FlowKind::Sync,
            "collective_start" => FlowKind::CollectiveStart,
            "collective_end" => FlowKind::CollectiveEnd,
            "barrier" => FlowKind::Barrier,
            "trap" => FlowKind::Trap,
            _ => FlowKind::Fallthrough,
        };
        flow_map.insert(k, fk);
    }
    Ok(CompiledSemantics {
        scoreboard_producers: raw.scoreboard_producers.into_iter().collect(),
        fp64_scoreboard_producers: raw.fp64_scoreboard_producers.into_iter().collect(),
        hfp16_scoreboard_producers: raw.hfp16_scoreboard_producers.into_iter().collect(),
        async_scoreboard_producers: raw.async_scoreboard_producers.into_iter().collect(),
        store_async_read_roots: raw.store_async_read_roots.into_iter().collect(),
        war_async_read_roots: raw.war_async_read_roots.into_iter().collect(),
        barrier_only_roots: raw.barrier_only_roots.into_iter().collect(),
        sb_raw_law_producers: raw.sb_raw_law_producers.into_iter().collect(),
        sb_waw_law_producers: raw.sb_waw_law_producers.into_iter().collect(),
        issue_floor_breaks: raw.issue_floor_breaks.into_iter().collect(),
        wide_imad_roots: raw.wide_imad_roots.into_iter().collect(),
        wide_imad_mods: raw.wide_imad_mods.into_iter().collect(),
        pred_bank_ops: raw.pred_bank_ops.into_iter().collect(),
        memory_addr_ops: raw.memory_addr_ops.into_iter().collect(),
        flow_map,
        mma_roots: raw.mma_roots.into_iter().collect(),
    })
}

fn read_bytes(path: &Path) -> Result<Vec<u8>, SchemaError> {
    fs::read(path).map_err(|e| SchemaError::Io {
        path: path.display().to_string(),
        source: e,
    })
}

fn parse_bt(v: &Value, default_bits: &[(u8, u8)]) -> Option<CompiledBranchTarget> {
    let bt = v.as_object()?;
    let scale = bt.get("scale").and_then(|x| x.as_i64()).unwrap_or(1);
    let offset = bt.get("offset").and_then(|x| x.as_i64()).unwrap_or(0);
    let offset_when = bt.get("offset_when").map(|w| compile_when(w, None));
    let windows = bt
        .get("bits")
        .map(parse_windows)
        .filter(|w| !w.is_empty())
        .unwrap_or_else(|| default_bits.to_vec());
    let imm_signed = bt
        .get("imm_signed")
        .and_then(|x| x.as_bool())
        .unwrap_or(true);
    Some(CompiledBranchTarget {
        windows,
        scale,
        offset,
        offset_when,
        imm_signed,
    })
}

fn compile_mod_group(g: &Value, raw_ops: &[Value]) -> CompiledModGroup {
    let windows = if let Some(b) = g.get("bits") {
        parse_windows(b)
    } else {
        let st = g.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
        let ln = g.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
        vec![(st, ln)]
    };
    let mut values = Vec::new();
    if let Some(vm) = g.get("values").and_then(|x| x.as_object()) {
        for (k, sv) in vm {
            if let (Ok(u), Some(s)) = (k.parse::<u64>(), sv.as_str()) {
                values.push((u, s.to_string()));
            }
        }
    }
    let mut value_attach = Vec::new();
    if let Some(va) = g.get("value_attach").and_then(|x| x.as_object()) {
        for (k, sv) in va {
            if let (Ok(u), Some(s)) = (k.parse::<u64>(), sv.as_str()) {
                value_attach.push((u, s.to_string()));
            }
        }
    }
    let attach_slot = g
        .get("attach")
        .and_then(|a| a.get("slot"))
        .and_then(|x| x.as_str())
        .map(String::from);
    let multiemit = g
        .get("multiemit")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let id = match g.get("id").and_then(|x| x.as_str()) {
        Some(s) => Some(s.to_string()),
        None if multiemit => g.get("id").map(|x| x.to_string()),
        None => None,
    };
    CompiledModGroup {
        id,
        multiemit,
        compound: g.get("compound").and_then(|x| x.as_bool()).unwrap_or(false),
        faithful: g.get("faithful").and_then(|x| x.as_bool()).unwrap_or(false),
        windows,
        values,
        value_attach,
        attach_slot,
        emit_when: g.get("emit_when").map(|w| compile_when(w, Some(raw_ops))),
    }
}

fn compile_operand(op: &Value, all_ops: &[Value], default_index: u8) -> CompiledOperand {
    let index = op
        .get("index")
        .and_then(|x| x.as_u64())
        .map(|u| u as u8)
        .unwrap_or(default_index);
    let kind = op
        .get("kind")
        .and_then(|x| x.as_str())
        .unwrap_or("?")
        .to_string();
    let constant_text = op
        .get("constant_text")
        .and_then(|x| x.as_str())
        .map(String::from);
    let windows = op.get("bits").map(parse_windows).unwrap_or_default();
    let value_offset = op.get("value_offset").and_then(|x| x.as_i64()).unwrap_or(0);
    let emit_mode = match op.get("emit").and_then(|x| x.as_str()) {
        Some("never") => EmitMode::Never,
        Some("nonsentinel") => EmitMode::NonSentinel,
        Some("nonzero") => EmitMode::NonZero,
        _ => EmitMode::Always,
    };
    let emit_when = op.get("emit_when").map(|w| compile_when(w, Some(all_ops)));
    let emit_force_when = op
        .get("emit_force_when")
        .map(|w| compile_when(w, Some(all_ops)));
    let reuse_bit = op.get("reuse_bit").and_then(|x| x.as_u64()).map(|u| u as u8);
    let desc_mode_bit = op.get("desc_mode_bit").and_then(|v| {
        let bit = v.get("bit")?.as_u64()? as u8;
        let dv = v.get("desc_value").and_then(|x| x.as_u64()).unwrap_or(1) as u8;
        Some((bit, dv))
    });
    let desc_mode_when = op
        .get("desc_mode_when")
        .map(|w| compile_when(w, Some(all_ops)));
    let sub_operands = op
        .get("sub_operands")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .map(|sub| CompiledSubOp {
                    kind: sub
                        .get("kind")
                        .and_then(|x| x.as_str())
                        .unwrap_or("?")
                        .to_string(),
                    role: sub.get("role").and_then(|x| x.as_str()).map(String::from),
                    windows: sub.get("bits").map(parse_windows).unwrap_or_default(),
                    value_offset: sub.get("value_offset").and_then(|x| x.as_i64()).unwrap_or(0),
                    emit_when: sub.get("emit_when").map(|w| compile_when(w, Some(all_ops))),
                    emit_bit_clear: sub
                        .get("emit_bit_clear")
                        .and_then(|x| x.as_u64())
                        .map(|u| u as u8),
                    emit_bit_set: sub
                        .get("emit_bit_set")
                        .and_then(|x| x.as_u64())
                        .map(|u| u as u8),
                    is_64_const: sub
                        .get("constant_post")
                        .and_then(|x| x.as_array())
                        .is_some_and(|a| a.iter().any(|item| item.as_str() == Some("64"))),
                    mod_group: sub
                        .get("modifier_group")
                        .filter(|g| g.is_object())
                        .map(|g| compile_mod_group(g, all_ops)),
                    imm_signed: sub.get("imm_signed").and_then(|x| x.as_bool()),
                    signed_short: sub
                        .get("signed_short")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(false),
                    imm_scale: sub.get("imm_scale").and_then(|x| x.as_i64()).unwrap_or(1),
                })
                .collect()
        })
        .unwrap_or_default();
    let branch_target = op.get("branch_target").and_then(|bt| parse_bt(bt, &windows));
    let imm_signed = op.get("imm_signed").and_then(|x| x.as_bool());
    let imm_signed_bit = op.get("imm_signed_bit").and_then(|v| {
        let b = v.get("bit").and_then(|x| x.as_u64())?;
        let sv = v.get("signed_value").and_then(|x| x.as_u64()).unwrap_or(1);
        Some((b as u8, sv as u8))
    });
    let imm_scale = op.get("imm_scale").and_then(|x| x.as_i64()).unwrap_or(1);
    let mut empty_string_cells = 0usize;
    let mut value_table: Vec<(u16, ValueTableEntry)> =
        if matches!(kind.as_str(), "R" | "UR" | "P" | "UP" | "B" | "CONST") {
            op.get("value_table")
                .and_then(|vt| vt.as_object())
                .map(|obj| {
                    obj.iter()
                        .filter_map(|(k, v)| {
                            let key = k.parse::<u16>().ok()?;
                            let s = v.as_str()?;
                            let trimmed = s.trim();
                            if trimmed.is_empty() {
                                empty_string_cells += 1;
                                return Some((key, ValueTableEntry::ZeroReg));
                            }
                            if trimmed
                                .strip_prefix("???")
                                .is_some_and(|r| !r.is_empty() && r.chars().all(|c| c.is_ascii_digit()))
                            {
                                return None;
                            }
                            if let Some(parsed) = parse_value_table_cell(trimmed) {
                                return Some((key, parsed));
                            }
                            if matches!(kind.as_str(), "R" | "UR" | "P" | "UP" | "B")
                                || is_suspicious_const_cell_token(trimmed)
                            {
                                Some((key, ValueTableEntry::Invalid))
                            } else {
                                None
                            }
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
    // An empty string names the zero register only beside other cells (the shipped `{"0":"","1":"P0"}`). A table
    // holding nothing else compiles empty, as it did before empty strings were kept, so the decoder reads a raw value
    // it omits numerically, which is the register the engine prints, rather than dropping it as a zero register
    // (item 33).
    if value_table.len() == empty_string_cells {
        value_table.clear();
    }
    if kind == "CONST"
        && !value_table.iter().any(|&(_, e)| {
            matches!(
                e,
                ValueTableEntry::Cell { .. }
                    | ValueTableEntry::PredConst { .. }
                    | ValueTableEntry::Invalid
            )
        })
    {
        value_table.clear();
    }
    value_table.sort_unstable_by_key(|&(k, _)| k);
    let const_names = if kind == "CONST" {
        printed_const_names(op, &value_table)
    } else {
        Vec::new()
    };
    let mod_group = op
        .get("modifier_group")
        .filter(|g| g.is_object())
        .map(|g| compile_mod_group(g, all_ops));
    let cnot_bit = op
        .get("flags")
        .and_then(|x| x.as_array())
        .and_then(|arr| {
            arr.iter().find_map(|f| {
                (f.get("name").and_then(|n| n.as_str()) == Some("cNOT"))
                    .then(|| f.get("bit").and_then(|b| b.as_u64()).map(|u| u as u8))
                    .flatten()
            })
        });
    CompiledOperand {
        index,
        kind,
        constant_text,
        windows,
        value_offset,
        emit_mode,
        emit_when,
        emit_force_when,
        reuse_bit,
        desc_mode_bit,
        desc_mode_when,
        sub_operands,
        branch_target,
        imm_signed,
        imm_signed_bit,
        imm_scale,
        value_table,
        mod_group,
        cnot_bit,
        op_flags: compile_flags(op.get("flags")),
        nonword_keys: Vec::new(),
        const_names,
    }
}

/// The names a CONST operand's table prints that its compiled table `kept` does not hold (`gsb0`, `MEXITED`,
/// `PPPPPPPP`), sorted by key. A `???N` placeholder names nothing. The reference's rules read these tokens from the
/// text, so the decoder's rule mirror reads them here.
fn printed_const_names(op: &Value, kept: &[(u16, ValueTableEntry)]) -> Vec<(u16, String)> {
    let Some(table) = op.get("value_table").and_then(|vt| vt.as_object()) else {
        return Vec::new();
    };
    let mut names: Vec<(u16, String)> = table
        .iter()
        .filter_map(|(k, v)| {
            let key = k.parse::<u16>().ok()?;
            let name = v.as_str()?.trim();
            let placeholder = name.strip_prefix("???").is_some_and(|r| r.chars().all(|c| c.is_ascii_digit()));
            let is_kept = kept.binary_search_by_key(&key, |&(k, _)| k).is_ok();
            (!name.is_empty() && !placeholder && !is_kept).then(|| (key, name.to_string()))
        })
        .collect();
    names.sort_unstable();
    names
}

/// The keys of a BMOV operand's table whose printed token is not one plain word (`THREAD_STATE_ENUM.0`,
/// `TRAP_RETURN_PC.LO`, `???63`), each with whether the token still begins with a word character. A key the table
/// never lists counts as beginning with none, failing closed: nvdisasm and the engine print such a key in shapes
/// (`???N`, `CONST:0x3f`) the reference's text rule may not parse. The decoder reads these keys to follow that rule
/// (`barrier_flow._BMOV_RE`), which re-arms differently when it cannot parse a row.
fn printed_nonword_keys(op: &Value, windows: &[(u8, u8)]) -> Vec<(u16, bool)> {
    let width: u32 = windows.iter().map(|&(_, len)| len as u32).sum();
    let Some(table) = op.get("value_table").and_then(|vt| vt.as_object()) else {
        return Vec::new();
    };
    if table.is_empty() || width == 0 || width > 8 {
        return Vec::new();
    }
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    (0..1u16 << width)
        .filter_map(|key| match table.get(&key.to_string()).and_then(|v| v.as_str()).map(str::trim) {
            Some(text) if text.chars().all(is_word) => None,
            Some(text) => Some((key, text.starts_with(is_word))),
            None => Some((key, false)),
        })
        .collect()
}

/// The flags of a variant or of one operand (the schema's `flags` list), less those marked `ignored`.
fn compile_flags(flags: Option<&Value>) -> Vec<CompiledFlag> {
    let mut out = Vec::new();
    for f in flags.and_then(|x| x.as_array()).into_iter().flatten() {
        if f.get("status").and_then(|x| x.as_str()) == Some("ignored") {
            continue;
        }
        if let Some(name) = f.get("name").and_then(|x| x.as_str()) {
            let bit_of = |key: &str| f.get(key).and_then(|x| x.as_u64()).map(|u| u as u8);
            out.push(CompiledFlag {
                name: name.to_string(),
                bit: bit_of("bit").unwrap_or(0),
                when_bit_set: bit_of("when_bit_set"),
                when_bit_clear: bit_of("when_bit_clear"),
                emit_when: f.get("emit_when").map(|w| compile_when(w, None)),
            });
        }
    }
    out
}

fn is_suspicious_const_cell_token(raw: &str) -> bool {
    let t = raw.trim();
    if t.starts_with('!') {
        return true;
    }
    for prefix in ["UP", "UR", "P", "R", "B"] {
        if let Some(rest) = t.strip_prefix(prefix) {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

fn parse_value_table_cell(raw: &str) -> Option<ValueTableEntry> {
    let trimmed = raw.trim();
    let (s, neg_prefix) = match trimmed.strip_prefix('!') {
        Some(rest) => (rest.trim_start(), true),
        None => (trimmed, false),
    };
    if matches!(s, "PT" | "UPT") {
        return Some(ValueTableEntry::PredConst { negated: neg_prefix });
    }
    if matches!(s, "RZ" | "URZ") {
        return (!neg_prefix).then_some(ValueTableEntry::ZeroReg);
    }
    if let Some(rest) = s.strip_prefix("UP") {
        let idx = rest.parse::<u8>().ok()?;
        let cell = CellId::upred(idx)?;
        return Some(ValueTableEntry::Cell {
            cell,
            negated_pred: neg_prefix,
        });
    }
    if let Some(rest) = s.strip_prefix("UR") {
        if neg_prefix {
            return None;
        }
        let idx = rest.parse::<u8>().ok()?;
        let cell = CellId::ureg(idx)?;
        return Some(ValueTableEntry::Cell {
            cell,
            negated_pred: false,
        });
    }
    if let Some(rest) = s.strip_prefix('P') {
        let idx = rest.parse::<u8>().ok()?;
        let cell = CellId::pred(idx)?;
        return Some(ValueTableEntry::Cell {
            cell,
            negated_pred: neg_prefix,
        });
    }
    if let Some(rest) = s.strip_prefix('R') {
        if neg_prefix {
            return None;
        }
        let idx = rest.parse::<u8>().ok()?;
        let cell = CellId::reg(idx)?;
        return Some(ValueTableEntry::Cell {
            cell,
            negated_pred: false,
        });
    }
    if let Some(rest) = s.strip_prefix('B') {
        if neg_prefix {
            return None;
        }
        let idx = rest.parse::<u8>().ok()?;
        let cell = CellId::bar(idx)?;
        return Some(ValueTableEntry::Cell {
            cell,
            negated_pred: false,
        });
    }
    None
}

fn compile_rw_variant(rw_val: Option<&Value>) -> CompiledRwVariant {
    let mut out = CompiledRwVariant::default();
    let Some(obj) = rw_val.and_then(|x| x.as_object()) else {
        return out;
    };
    // `rw_annotate.py` aggregates `operands` over the corpus rows routed to the variant and fills a variant no row
    // reached from rw_synth's oracle, marking it `"source": "synth"`; that oracle attests the forms it probed, which
    // `states` lists, except where every probed form has one shape and `states` is left out (`rw_synth_opcodes` in
    // the scheduler's bundle names them then). A variant with no row at all (`n_rows` 0) attests nothing.
    let synth_only = obj.get("source").and_then(|x| x.as_str()) == Some("synth");
    let no_rows = obj.get("n_rows").and_then(|x| x.as_u64()) == Some(0);
    out.operands_unattested = synth_only || no_rows;
    if let Some(ops) = obj.get("operands").and_then(|x| x.as_array()) {
        for op in ops {
            let role = op
                .get("role")
                .and_then(|x| x.as_str())
                .map(RwRole::parse)
                .unwrap_or(RwRole::None);
            let width = op
                .get("width")
                .and_then(|x| x.as_u64())
                .unwrap_or(if role == RwRole::None { 0 } else { 1 }) as u8;
            out.operands.push(RwSlot { role, width });
        }
    }
    if let Some(states) = obj.get("states").and_then(|x| x.as_object()) {
        for (sig, arr) in states {
            let Some(items) = arr.as_array() else { continue };
            let mut row = Vec::with_capacity(items.len());
            for item in items {
                if let Some(pair) = item.as_array().filter(|p| p.len() >= 2) {
                    let role = pair[0].as_str().map(RwRole::parse).unwrap_or(RwRole::None);
                    let width = pair[1].as_u64().unwrap_or(0) as u8;
                    row.push(RwSlot { role, width });
                } else {
                    row.push(RwSlot {
                        role: RwRole::None,
                        width: 0,
                    });
                }
            }
            out.states.insert(sig.clone(), row);
        }
    }
    out
}

/// Resolve the default runtime `.sisa` cache directory (`$XDG_CACHE_HOME/kernelgod/sass_sched_rs`, else
/// `$HOME/.cache/kernelgod/sass_sched_rs`). A relative or empty variable is ignored, as the XDG spec asks,
/// so the cache never lands under the current directory (a checkout, say); with neither, nothing is cached.
pub fn default_cache_dir() -> Option<PathBuf> {
    let absolute = |name: &str| std::env::var_os(name).map(PathBuf::from).filter(|p| p.is_absolute());
    absolute("XDG_CACHE_HOME")
        .or_else(|| absolute("HOME").map(|h| h.join(".cache")))
        .map(|base| base.join("kernelgod").join("sass_sched_rs"))
}

/// Compile or cache-load `CompiledSchema` from `<schema_dir>`. Never mutates `schema_dir`.
pub fn load_or_compile_schema(
    arch: Arch,
    schema_dir: &Path,
    cache_dir: Option<&Path>,
) -> Result<CompiledSchema, SchemaError> {
    let schema_path = schema_dir.join("schema.json");
    let rw_path = schema_dir.join("rw_annotations.json");
    let pipes_path = schema_dir.join("pipes.json");

    let schema_bytes = read_bytes(&schema_path)?;
    let rw_bytes = read_bytes(&rw_path)?;
    let pipes_bytes = read_bytes(&pipes_path)?;

    // Each part is hashed with its length, so no two different inputs share a digest.
    let mut hasher = blake3::Hasher::new();
    hasher.update(SISA_MAGIC);
    let mut hash_part = |part: &[u8]| {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    };
    for source in BUILD_SOURCES {
        hash_part(source.as_bytes());
    }
    hash_part(SEMANTICS_JSON.as_bytes());
    hash_part(arch.as_str().as_bytes());
    hash_part(&schema_bytes);
    hash_part(&rw_bytes);
    hash_part(&pipes_bytes);
    let digest_hex = hasher.finalize().to_hex().to_string();
    let short_hex = &digest_hex[..16];

    let resolved_cache = cache_dir.map(PathBuf::from).or_else(default_cache_dir);
    if let Some(ref dir) = resolved_cache {
        let image = dir.join(cache_image_name(arch, short_hex));
        if let Some(cs) = read_cache_image(&image, arch, &digest_hex) {
            // A hit trims too, so a folder that only ever sees hits is still brought down to the cap.
            prune_cache(dir, &image, SystemTime::now());
            return Ok(cs);
        }
    }

    let cs = compile_from_bytes(
        arch,
        digest_hex.clone(),
        &schema_bytes,
        &rw_bytes,
        &pipes_bytes,
        &schema_path,
        &rw_path,
        &pipes_path,
    )?;

    if let Some(ref dir) = resolved_cache {
        let _ = write_cache_atomic(dir, arch, short_hex, &cs);
        // The trim runs even when the write failed, because a full disk is one reason a write fails.
        prune_cache(dir, &dir.join(cache_image_name(arch, short_hex)), SystemTime::now());
    }

    Ok(cs)
}

/// The name of the cached image of one compile: `<arch>-<first 16 hex digits of its digest>.sisa`.
fn cache_image_name(arch: Arch, short_hex: &str) -> String {
    format!("{}-{}.sisa", arch.as_str(), short_hex)
}

/// Read a cached image, or `None` when it is missing, unreadable or not this exact compile. A good image's
/// modification time is set to now, so the trim in `prune_cache` keeps the images used most recently. A touch
/// that fails, on another user's file say, changes nothing else.
fn read_cache_image(path: &Path, arch: Arch, digest_hex: &str) -> Option<CompiledSchema> {
    let mut file = fs::File::open(path).ok()?;
    // As fs::read does, a size too large to allocate is a failed read, and so a miss, never an abort.
    let mut raw = Vec::new();
    raw.try_reserve_exact(file.metadata().map(|m| m.len() as usize).unwrap_or(0)).ok()?;
    file.read_to_end(&mut raw).ok()?;
    if raw.len() <= 8 || &raw[..8] != SISA_MAGIC {
        return None;
    }
    let cs = rmp_serde::from_slice::<CompiledSchema>(&raw[8..]).ok()?;
    if cs.digest_hex != digest_hex || cs.arch != arch {
        return None;
    }
    let _ = file.set_modified(SystemTime::now());
    Some(cs)
}

/// How many images of each arch the cache keeps. One image per arch must fit for each tree that runs the
/// scheduler on one box at the same time, and eight bounds the folder at about 8 arches × 8 images × 40e6 B, or
/// 2.6e9 B. A smaller cap would still be correct, but trees running together would evict each other's images.
const CACHE_IMAGES_PER_ARCH: usize = 8;

/// A writer's temporary file older than this is taken to belong to a writer that died before its rename. A writer
/// that has only stalled for that long loses its own cache write, and its caller still gets the compiled schema.
const CACHE_TEMPORARY_MAX_AGE: Duration = Duration::from_secs(3600);

/// The kinds of file that `write_cache_atomic` names. The trim never touches a file of any other name.
#[derive(Debug, PartialEq)]
enum CacheName {
    /// `<arch>-<16 hex>.sisa`
    Image(Arch),
    /// `.tmp-<arch>-<16 hex>-<pid>-<n>.sisa`
    Temporary,
}

fn parse_cache_name(name: &str) -> Option<CacheName> {
    let (temporary, rest) = match name.strip_prefix(".tmp-") {
        Some(rest) => (true, rest),
        None => (false, name),
    };
    let rest = rest.strip_suffix(".sisa")?;
    let (arch, rest) = Arch::all()
        .into_iter()
        .find_map(|a| Some((a, rest.strip_prefix(a.as_str())?.strip_prefix('-')?)))?;
    let hex16 = |s: &str| s.len() == 16 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    // Only the spellings `write_cache_atomic` prints: a u32 process id and a u64 count, with no sign or leading zero.
    let pid = |s: &str| s.parse::<u32>().is_ok_and(|n| n.to_string() == s);
    let count = |s: &str| s.parse::<u64>().is_ok_and(|n| n.to_string() == s);
    let mut parts = rest.split('-');
    if !parts.next().is_some_and(hex16) {
        return None;
    }
    if temporary {
        let pid_and_count = parts.next().is_some_and(pid) && parts.next().is_some_and(count);
        (pid_and_count && parts.next().is_none()).then_some(CacheName::Temporary)
    } else {
        parts.next().is_none().then_some(CacheName::Image(arch))
    }
}

/// Trim the cache folder, so that it can't grow without bound. For each arch it keeps the
/// `CACHE_IMAGES_PER_ARCH` newest images and removes the rest, except `keep`, the image its caller just read or
/// wrote. A hit sets an image's modification time, so the newest images are the ones used most recently. The trim
/// also removes a writer's temporary file older than `CACHE_TEMPORARY_MAX_AGE`. It touches only regular files
/// whose names `parse_cache_name` knows, and never a link, a folder or a file of any other name.
///
/// Every error is ignored, because removing an image is always safe. Its name covers every input, so a missing
/// image costs one recompile and never a wrong answer, and a reader that already opened it keeps reading it. Two
/// processes may trim at once without a lock: each removes only images that had at least `CACHE_IMAGES_PER_ARCH`
/// newer ones in its own listing, and removing a file that is already gone just fails. Just before it removes a
/// file, the trim checks that the name still holds the regular file it listed, with the same modification time,
/// so an image a hit touched or a writer renamed in since the listing stays. Only the instant between that check
/// and the removal is left, and losing that race costs one recompile. A writer stalled for longer than
/// `CACHE_TEMPORARY_MAX_AGE` loses its temporary file, so its rename fails and that one image is not cached.
fn prune_cache(dir: &Path, keep: &Path, now: SystemTime) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut images: BTreeMap<Arch, Vec<(SystemTime, PathBuf)>> = BTreeMap::new();
    for entry in entries.flatten() {
        let Some(kind) = entry.file_name().to_str().and_then(parse_cache_name) else {
            continue;
        };
        // A directory entry's metadata never follows a link, so a link with a cache name is not a file here.
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let Ok(modified) = meta.modified() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        match kind {
            CacheName::Image(arch) => images.entry(arch).or_default().push((modified, entry.path())),
            CacheName::Temporary => {
                if now.duration_since(modified).is_ok_and(|age| age > CACHE_TEMPORARY_MAX_AGE) {
                    remove_if_unchanged(&entry.path(), modified);
                }
            }
        }
    }
    for mut list in images.into_values() {
        // Newest first, and equal times by name, so the order of the listing never decides.
        list.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (modified, path) in list.into_iter().skip(CACHE_IMAGES_PER_ARCH) {
            if path != keep {
                remove_if_unchanged(&path, modified);
            }
        }
    }
}

/// Remove `path` only while it is still a regular file with the modification time the trim listed.
fn remove_if_unchanged(path: &Path, listed: SystemTime) {
    let unchanged = fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && m.modified().is_ok_and(|t| t == listed));
    if unchanged {
        let _ = fs::remove_file(path);
    }
}

fn write_cache_atomic(
    dir: &Path,
    arch: Arch,
    short_hex: &str,
    cs: &CompiledSchema,
) -> std::io::Result<()> {
    // Each writer gets its own new temporary file (process id and a per-process count, opened with
    // create_new, so never a file or link that is already there), and only a whole file is renamed in.
    static WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    fs::create_dir_all(dir)?;
    let target = dir.join(cache_image_name(arch, short_hex));
    let n = WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!(
        ".tmp-{}-{}-{}-{}.sisa",
        arch.as_str(),
        short_hex,
        std::process::id(),
        n
    ));
    let payload = rmp_serde::to_vec(cs).map_err(std::io::Error::other)?;
    // A failed create_new leaves nothing of this writer's to remove; any later failure removes its file.
    let mut f = fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let written = (|| {
        f.write_all(SISA_MAGIC)?;
        f.write_all(&payload)?;
        f.sync_all()?;
        fs::rename(&tmp, &target)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written
}

#[allow(clippy::too_many_arguments)]
fn compile_from_bytes(
    arch: Arch,
    digest_hex: String,
    schema_bytes: &[u8],
    rw_bytes: &[u8],
    pipes_bytes: &[u8],
    schema_path: &Path,
    rw_path: &Path,
    pipes_path: &Path,
) -> Result<CompiledSchema, SchemaError> {
    let schema: Value = serde_json::from_slice(schema_bytes).map_err(|e| SchemaError::Json {
        path: schema_path.display().to_string(),
        source: e,
    })?;
    let rw_json: Value = serde_json::from_slice(rw_bytes).map_err(|e| SchemaError::Json {
        path: rw_path.display().to_string(),
        source: e,
    })?;
    let pipes_json: Value = serde_json::from_slice(pipes_bytes).map_err(|e| SchemaError::Json {
        path: pipes_path.display().to_string(),
        source: e,
    })?;

    let semantics = compile_semantics()?;
    let control_legality =
        CompiledControlLegality::from_schema(&schema).map_err(SchemaError::Invalid)?;

    let mut root_pipes = AHashMap::new();
    if let Some(po) = pipes_json.as_object() {
        for (k, v) in po {
            if k == "_meta" {
                continue;
            }
            let pstr = v
                .get("scheduling_pipe")
                .and_then(|x| x.as_str())
                .or_else(|| v.get("pipe").and_then(|x| x.as_str()))
                .unwrap_or("pipe_unknown");
            root_pipes.insert(k.clone(), PipeClass::parse(pstr));
        }
    }

    let mut mod_order_by_mnemonic = AHashMap::new();
    if let Some(mo) = schema.get("_modifier_order").and_then(|x| x.as_object()) {
        for (k, v) in mo {
            if let Some(arr) = v.as_array() {
                mod_order_by_mnemonic.insert(
                    k.clone(),
                    arr.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect(),
                );
            }
        }
    }

    let rw_variants = rw_json
        .get("variants")
        .and_then(|x| x.as_object())
        .or_else(|| rw_json.as_object());

    let variants_obj = schema
        .get("variants")
        .and_then(|x| x.as_object())
        .ok_or_else(|| SchemaError::Invalid("schema missing variants object".into()))?;

    let mut variants = Vec::with_capacity(variants_obj.len());
    let mut bucket_map: AHashMap<(u8, u8), AHashMap<u64, Vec<u32>>> = AHashMap::new();

    for (idx, (vk, v)) in variants_obj.iter().enumerate() {
        let Some(op) = v.get("opcode") else {
            continue;
        };
        let opcode_start = op.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
        let opcode_len = op.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
        let Some(opcode_value) = op.get("value").and_then(|x| x.as_u64()) else {
            continue;
        };

        let base_name = v
            .get("base_name")
            .and_then(|x| x.as_str())
            .unwrap_or(vk.split('_').next().unwrap_or(vk.as_str()))
            .to_string();

        let mut opcode_parts = Vec::new();
        let mut opcode_parts_specificity = 0i64;
        if let Some(parts) = v.get("opcode_parts").and_then(|x| x.as_array()) {
            for p in parts {
                if let Some(val) = p.get("value").and_then(|x| x.as_u64()) {
                    let st = p.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
                    let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
                    opcode_parts.push((st, ln, val));
                    opcode_parts_specificity += ln as i64;
                }
            }
        }

        let mut dq_clauses = Vec::new();
        if let Some(dqs) = v.get("routing_disqualify").and_then(|x| x.as_array()) {
            for c in dqs {
                if let Some(obj) = c.as_object() {
                    let Some(fld) = obj.get("field") else { continue };
                    let windows = parse_windows(fld);
                    if windows.is_empty() {
                        continue;
                    }
                    if let Some(eq) = obj.get("equals").and_then(|x| x.as_u64()) {
                        dq_clauses.push(DqCond::Equals {
                            windows,
                            val: eq as u128,
                        });
                    } else if let Some(ne) = obj.get("not_equals").and_then(|x| x.as_u64()) {
                        dq_clauses.push(DqCond::NotEquals {
                            windows,
                            val: ne as u128,
                        });
                    } else {
                        dq_clauses.push(DqCond::Nonzero { windows });
                    }
                } else {
                    let windows = parse_windows(c);
                    if !windows.is_empty() {
                        dq_clauses.push(DqCond::Nonzero { windows });
                    }
                }
            }
        }

        let mut route_when = Vec::new();
        if let Some(rws) = v.get("route_when").and_then(|x| x.as_array()) {
            for c in rws {
                let Some(obj) = c.as_object() else { continue };
                let Some(fld) = obj.get("field") else { continue };
                let windows = parse_windows(fld);
                if windows.is_empty() {
                    continue;
                }
                if let Some(vi) = obj.get("value_in").and_then(|x| x.as_array()) {
                    let values: Vec<u128> =
                        vi.iter().filter_map(|x| x.as_u64().map(|u| u as u128)).collect();
                    route_when.push(RwClause { windows, values });
                }
            }
        }

        let mut reserved_bits = Vec::new();
        if let Some(rbs) = v.get("reserved_bits").and_then(|x| x.as_array()) {
            for rb in rbs {
                let st = rb.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
                let ln = rb.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
                let val = rb.get("value").and_then(|x| x.as_u64()).unwrap_or(0);
                reserved_bits.push((st, ln, val));
            }
        }

        let predicate = v.get("predicate").map(|p| {
            let st = p.get("start").and_then(|x| x.as_u64()).unwrap_or(12) as u8;
            let ln = p.get("len").and_then(|x| x.as_u64()).unwrap_or(4) as u8;
            let kind = p.get("kind").and_then(|x| x.as_str());
            let uniform = match kind {
                Some("UP") => true,
                Some("P") => false,
                _ => base_name.starts_with('U'),
            };
            PredSpec {
                start: st,
                len: ln,
                uniform,
            }
        });

        let constant_modifiers = v
            .get("constant_modifiers")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        let empty_ops: Vec<Value> = Vec::new();
        let raw_ops = v
            .get("operands")
            .and_then(|x| x.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&empty_ops);

        let mut modifier_groups = Vec::new();
        if let Some(mgs) = v.get("modifier_groups").and_then(|x| x.as_array()) {
            for g in mgs {
                modifier_groups.push(compile_mod_group(g, raw_ops));
            }
        }

        let modifier_order = v.get("modifier_order").and_then(|x| x.as_array()).map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        });

        let flags = compile_flags(v.get("flags"));

        let mut conditional_modifiers = Vec::new();
        if let Some(cms) = v.get("conditional_modifiers").and_then(|x| x.as_array()) {
            for cm in cms {
                if let Some(tok) = cm.get("token").and_then(|x| x.as_str()) {
                    let when = cm
                        .get("when")
                        .map(|w| compile_when(w, Some(raw_ops)))
                        .unwrap_or_default();
                    conditional_modifiers.push(CompiledCondMod {
                        token: tok.to_string(),
                        when,
                    });
                }
            }
        }

        let mut operands: Vec<CompiledOperand> = raw_ops
            .iter()
            .enumerate()
            .map(|(i, op)| compile_operand(op, raw_ops, i as u8))
            .collect();
        // Only a BMOV's text decides what the BSYNC pairing re-arms, so only its tables carry their printed shapes.
        if base_name == "BMOV" {
            for (compiled, raw) in operands.iter_mut().zip(raw_ops) {
                compiled.nonword_keys = printed_nonword_keys(raw, &compiled.windows);
            }
        }
        let branch_target = v
            .get("branch_target")
            .and_then(|bt| parse_bt(bt, &[]));
        let reuse_gate_bit = v
            .get("reuse_gate_bit")
            .and_then(|x| x.as_u64())
            .map(|u| u as u8);
        let rw = compile_rw_variant(rw_variants.and_then(|m| m.get(vk)));
        let base_pipe = root_pipes
            .get(&base_name)
            .copied()
            .unwrap_or(PipeClass::Unknown);

        let vid = variants.len() as u32;
        bucket_map
            .entry((opcode_start, opcode_len))
            .or_default()
            .entry(opcode_value)
            .or_default()
            .push(vid);

        variants.push(CompiledVariant {
            id: vid,
            variant_key: vk.clone(),
            base_name,
            opcode_start,
            opcode_len,
            opcode_value,
            opcode_parts,
            opcode_parts_specificity,
            dq_clauses,
            route_when,
            reserved_bits,
            predicate,
            constant_modifiers,
            modifier_groups,
            modifier_order,
            flags,
            conditional_modifiers,
            reuse_gate_bit,
            operands,
            branch_target,
            rw,
            base_pipe,
        });
        let _ = idx;
    }

    let buckets = bucket_map
        .into_iter()
        .map(|((start, len), map)| OpcodeBucket { start, len, map })
        .collect();

    Ok(CompiledSchema {
        arch,
        digest_hex,
        variants,
        buckets,
        mod_order_by_mnemonic,
        root_pipes,
        control_legality,
        semantics,
    })
}

#[cfg(test)]
mod tests {
    use super::{compile_operand, parse_value_table_cell, ValueTableEntry};
    use sass_ir::CellId;
    use serde_json::json;

    #[test]
    fn value_table_preserves_pred_const_and_rejects_out_of_range_regs() {
        assert_eq!(
            parse_value_table_cell("PT"),
            Some(ValueTableEntry::PredConst { negated: false })
        );
        assert_eq!(
            parse_value_table_cell("!PT"),
            Some(ValueTableEntry::PredConst { negated: true })
        );
        assert_eq!(
            parse_value_table_cell("RZ"),
            Some(ValueTableEntry::ZeroReg)
        );
        assert_eq!(
            parse_value_table_cell("!P0"),
            Some(ValueTableEntry::Cell {
                cell: CellId::Pred(0),
                negated_pred: true,
            })
        );
        // Out-of-range predicate / uniform predicate registers must return None rather than masking into PT.
        assert_eq!(parse_value_table_cell("!P8"), None);
        assert_eq!(parse_value_table_cell("!UP8"), None);
        assert_eq!(parse_value_table_cell("P7"), None);
        assert_eq!(parse_value_table_cell("UP7"), None);

        let op = json!({
            "name": "Pg",
            "kind": "CONST",
            "bits": [[87, 1]],
            "value_table": {"0": "PT", "1": "!PT"}
        });
        let compiled = compile_operand(&op, &[op.clone()], 0);
        assert_eq!(
            compiled.value_table.iter().find(|&&(k, _)| k == 0).map(|&(_, v)| v),
            Some(ValueTableEntry::PredConst { negated: false })
        );
        assert_eq!(
            compiled.value_table.iter().find(|&&(k, _)| k == 1).map(|&(_, v)| v),
            Some(ValueTableEntry::PredConst { negated: true })
        );

        // item 33: register value_tables map invalid tokens to ValueTableEntry::Invalid while keeping
        // empty "" -> ZeroReg and "???<digits>" skipped; CONST flags suspicious cell-like tokens.
        let r_op = json!({
            "name": "Ra",
            "kind": "R",
            "bits": [[16, 8]],
            "value_table": {"0": "", "1": "???1", "2": "!R5", "3": "BOGUS", "255": "RZ"}
        });
        let r_vt = compile_operand(&r_op, &[r_op.clone()], 0).value_table;
        assert_eq!(r_vt.iter().find(|&&(k, _)| k == 0).map(|&(_, v)| v), Some(ValueTableEntry::ZeroReg));
        assert_eq!(r_vt.iter().find(|&&(k, _)| k == 1), None);
        assert_eq!(r_vt.iter().find(|&&(k, _)| k == 2).map(|&(_, v)| v), Some(ValueTableEntry::Invalid));
        assert_eq!(r_vt.iter().find(|&&(k, _)| k == 3).map(|&(_, v)| v), Some(ValueTableEntry::Invalid));
        assert_eq!(r_vt.iter().find(|&&(k, _)| k == 255).map(|&(_, v)| v), Some(ValueTableEntry::ZeroReg));
        // A table holding nothing but empty strings and "???<digits>" compiles empty, so the decoder reads a raw value
        // it omits, such as 5, numerically as R5 rather than dropping the access as a zero register.
        let r_empty_op = json!({
            "name": "Ra",
            "kind": "R",
            "bits": [[16, 8]],
            "value_table": {"0": "", "1": "???1"}
        });
        let r_empty_vt = compile_operand(&r_empty_op, &[r_empty_op.clone()], 0).value_table;
        assert!(r_empty_vt.is_empty(), "an empty-string-only table must compile empty: {r_empty_vt:?}");

        let c_op = json!({
            "name": "Mode",
            "kind": "CONST",
            "bits": [[87, 3]],
            "value_table": {"0": "1D", "1": "!P8"}
        });
        let c_vt = compile_operand(&c_op, &[c_op.clone()], 0).value_table;
        assert_eq!(c_vt.iter().find(|&&(k, _)| k == 1).map(|&(_, v)| v), Some(ValueTableEntry::Invalid));
        assert_eq!(c_vt.iter().find(|&&(k, _)| k == 0), None);
    }

    /// the trim keeps the eight newest images of each arch and the image its caller just read or wrote,
    /// removes a writer's temporary file older than an hour, and leaves every other name, every link and every
    /// folder alone.
    #[test]
    fn the_cache_trim_removes_only_old_images_and_dead_temporary_files() {
        use super::{prune_cache, remove_if_unchanged};
        use std::fs;
        use std::path::{Path, PathBuf};
        use std::time::{Duration, SystemTime};

        let dir = std::env::temp_dir().join(format!("sass_schema_bin_trim_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let now = SystemTime::now();
        let file = |name: &str, age_s: u64| -> PathBuf {
            let path = dir.join(name);
            fs::File::create(&path).unwrap().set_modified(now - Duration::from_secs(age_s)).unwrap();
            path
        };
        let hex = |i: u64| format!("{i:016x}");
        // Ten sm_90a images a minute apart, image 0 the newest. Image 9, the oldest, plays the one just written.
        let sm90: Vec<PathBuf> = (0..10).map(|i| file(&format!("sm_90a-{}.sisa", hex(i)), 60 * (i + 1))).collect();
        // Three month-old sm_100a images, under the cap.
        let sm100: Vec<PathBuf> = (0..3).map(|i| file(&format!("sm_100a-{}.sisa", hex(i)), 86_400 * 30)).collect();
        let dead = file(&format!(".tmp-sm_90a-{}-4242-0.sisa", hex(1)), 7_200);
        let live = file(&format!(".tmp-sm_90a-{}-4242-1.sisa", hex(1)), 10);
        // Month-old names the cache never writes.
        let others: Vec<PathBuf> = [
            "notes.txt",
            "sm_90a-0123.sisa",
            "sm_90a-0123456789ABCDEF.sisa",
            "sm_90a-0123456789abcdef-1.sisa",
            "sm_90a-0123456789abcdef.sisa.bak",
            "sm_99-0123456789abcdef.sisa",
            "sm_90a0123456789abcdef.sisa",
            ".tmp-sm_90a-0123456789abcdef.sisa",
            ".tmp-sm_90a-0123456789abcdef-1-x.sisa",
            ".tmp-sm_90a-0123456789abcdef-01-0.sisa",
            ".tmp-sm_90a-0123456789abcdef-+1-0.sisa",
            ".tmp-sm_90a-0123456789abcdef-4294967296-0.sisa",
            ".tmp-sm_90a-0123456789abcdef-1-18446744073709551616.sisa",
        ]
        .into_iter()
        .map(|name| file(name, 86_400 * 30))
        .collect();
        // A link and a folder with images' names. Their own times are now, so if either were counted it would
        // push sm_90a image 7 or 6 out of the newest eight; if the link were followed to its month-old target,
        // it would be removed itself.
        let target = file("target.bin", 86_400 * 30);
        let link = dir.join(format!("sm_90a-{}.sisa", "a".repeat(16)));
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let folder = dir.join(format!("sm_90a-{}.sisa", "b".repeat(16)));
        fs::create_dir(&folder).unwrap();

        prune_cache(&dir, &sm90[9], now);

        let there = |p: &Path| p.symlink_metadata().is_ok();
        for (i, path) in sm90.iter().enumerate() {
            assert_eq!(there(path), i != 8, "sm_90a image {i}: only image 8 goes");
        }
        assert!(sm100.iter().all(|p| there(p)), "an arch under the cap keeps every image");
        assert!(!there(&dead), "a temporary file older than an hour goes");
        assert!(there(&live), "a temporary file younger than an hour stays");
        for path in &others {
            assert!(there(path), "{} is not a cache name", path.display());
        }
        assert!(there(&link) && there(&target) && there(&folder), "links, their targets and folders stay");

        // Just before a removal, the trim checks the name again: a file whose time changed since its listing
        // stays, and so does a link. The link is offered with its target's time, so a check that followed it
        // would find a regular file with the listed time and remove the link.
        let image = &sm90[0];
        let listed = image.metadata().unwrap().modified().unwrap();
        remove_if_unchanged(image, listed - Duration::from_secs(1));
        assert!(there(image), "an image touched since the listing stays");
        remove_if_unchanged(&link, target.metadata().unwrap().modified().unwrap());
        assert!(there(&link) && there(&target), "a link stays, even offered with its target's time");
        remove_if_unchanged(image, listed);
        assert!(!there(image), "an image unchanged since the listing goes");
        fs::remove_dir_all(&dir).unwrap();
    }
}
