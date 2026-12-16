//! Direct `u128 -> TypedInst` variant router, modifier builder, and port-typed IR extractor.

use crate::compiler::{
    CompiledFlag, CompiledModGroup, CompiledOperand, CompiledSchema, CompiledSubOp, CompiledVariant, DqCond,
    EmitMode, RwRole, RwSlot,
};
use crate::ctl_legality::{check_basic_invariants, ControlViolation};
use crate::when::{apply_value_offset, bit_field, conds_hold, field_value, sign_extend, width_mask};
use ahash::AHashMap;
use sass_ir::{
    Access, AccessFlags, AccessKind, Arch, CarrierMove, CellId, CoverPipe, CtrlWord, FlowKind, Guard, InstFlags,
    LatencyClass, MbarAddr, PortId, ReadCoverQueue, TypedInst, VToken,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DecodeError {
    #[error("unrouted instruction word at pc={idx} (addr=0x{addr:x}): 0x{raw:032x}")]
    UnroutedWord { idx: u32, addr: u64, raw: u128 },
    #[error("control legality violation at pc={idx} ({variant_key}): {violation:?}")]
    IllegalControlWord {
        idx: u32,
        variant_key: String,
        violation: ControlViolation,
    },
    #[error("{addrs} addresses given for {words} instruction words")]
    AddressCount { words: usize, addrs: usize },
    #[error("invalid value_table cell at pc={idx} ({variant_key}) op={operand} raw={raw_v}")]
    InvalidValueTableCell {
        idx: u32,
        variant_key: String,
        operand: u8,
        raw_v: u16,
    },
}

#[inline]
fn is_suppressed_mod(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    if let Some(rest) = name.strip_prefix("INVALID") {
        return rest.chars().all(|c| c.is_ascii_digit());
    }
    if let Some(rest) = name.strip_prefix("UNKNOWN") {
        return rest.chars().all(|c| c.is_ascii_digit());
    }
    name.starts_with('?')
}

fn route_variant<'a>(schema: &'a CompiledSchema, ic: u128) -> Option<&'a CompiledVariant> {
    let mut best: Option<&CompiledVariant> = None;
    let mut best_key: (i64, i64, i64, i64) = (i64::MIN, i64::MIN, 0, i64::MIN);

    for bucket in &schema.buckets {
        let code = bit_field(ic, bucket.start as u32, bucket.len as u32) as u64;
        let Some(cands) = bucket.map.get(&code) else {
            continue;
        };
        for &vid in cands {
            let v = &schema.variants[vid as usize];
            let mut op_match = true;
            for &(st, ln, val) in &v.opcode_parts {
                if bit_field(ic, st as u32, ln as u32) != (val as u128) {
                    op_match = false;
                    break;
                }
            }
            if !op_match {
                continue;
            }
            let mut dq_fired = false;
            for dq in &v.dq_clauses {
                let holds = match dq {
                    DqCond::Equals { windows, val } => field_value(windows, ic).0 == *val,
                    DqCond::NotEquals { windows, val } => field_value(windows, ic).0 != *val,
                    DqCond::Nonzero { windows } => field_value(windows, ic).0 != 0,
                };
                if holds {
                    dq_fired = true;
                    break;
                }
            }
            if dq_fired {
                continue;
            }
            let mut rw_ok = true;
            for rw in &v.route_when {
                let val = field_value(&rw.windows, ic).0;
                if !rw.values.contains(&val) {
                    rw_ok = false;
                    break;
                }
            }
            if !rw_ok {
                continue;
            }
            let mut violations = 0i64;
            for &(st, ln, val) in &v.reserved_bits {
                if bit_field(ic, st as u32, ln as u32) != (val as u128) {
                    violations += 1;
                }
            }
            let key = (-violations, v.opcode_parts_specificity, 0, -(v.id as i64));
            if key > best_key {
                best_key = key;
                best = Some(v);
            }
        }
    }
    best
}

/// Whether a variant's or an operand's flag prints in `ic`: its bit is set, and the bits and conditions its meaning
/// depends on hold.
fn flag_prints(f: &CompiledFlag, ic: u128) -> bool {
    bit_field(ic, f.bit as u32, 1) != 0
        && !f.when_bit_set.is_some_and(|b| bit_field(ic, b as u32, 1) == 0)
        && !f.when_bit_clear.is_some_and(|b| bit_field(ic, b as u32, 1) != 0)
        && !f.emit_when.as_ref().is_some_and(|w| !conds_hold(w, ic))
}

fn collect_mods(schema: &CompiledSchema, v: &CompiledVariant, ic: u128) -> Vec<String> {
    #[derive(Clone)]
    enum ModSrc {
        Const,
        Group(Option<String>, usize),
        Flag,
        Cond(usize, usize),
    }

    let mut raw_entries: Vec<(String, ModSrc)> = Vec::new();
    for c in &v.constant_modifiers {
        raw_entries.push((c.clone(), ModSrc::Const));
    }
    let mut cond_tokens: Vec<String> = Vec::new();
    let mut cond_entries: Vec<(String, ModSrc)> = Vec::new();
    for (ci, cm) in v.conditional_modifiers.iter().enumerate() {
        if conds_hold(&cm.when, ic) {
            for (pos, sub) in cm.token.split('.').enumerate() {
                if !sub.is_empty() && !is_suppressed_mod(sub) {
                    let tok = sub.to_string();
                    cond_tokens.push(tok.clone());
                    cond_entries.push((tok, ModSrc::Cond(ci, pos)));
                }
            }
        }
    }
    if !cond_tokens.is_empty() {
        raw_entries.retain(|(t, _)| !cond_tokens.contains(t));
    }
    for g in &v.modifier_groups {
        if let Some(ref ew) = g.emit_when {
            if !conds_hold(ew, ic) {
                continue;
            }
        }
        let val = field_value(&g.windows, ic).0 as u64;
        let Some((_, name)) = g.values.iter().find(|(k, _)| *k == val) else {
            continue;
        };
        if name.is_empty() || (!g.faithful && is_suppressed_mod(name)) {
            continue;
        }
        let attached = g.value_attach.iter().any(|(k, _)| *k == val) || g.attach_slot.is_some();
        if attached {
            continue;
        }
        if g.compound {
            raw_entries.push((name.clone(), ModSrc::Group(g.id.clone(), 0)));
        } else {
            for (pos, part) in name.split('.').enumerate() {
                if !part.is_empty() && (g.faithful || !is_suppressed_mod(part)) {
                    raw_entries.push((part.to_string(), ModSrc::Group(g.id.clone(), pos)));
                }
            }
        }
    }
    for f in &v.flags {
        if !flag_prints(f, ic) {
            continue;
        }
        if !cond_tokens.contains(&f.name) {
            raw_entries.push((f.name.clone(), ModSrc::Flag));
        }
    }
    raw_entries.extend(cond_entries);

    // Multi-emit dedup matching `regen-rs/crates/core/src/decoder.rs:583-636`.
    let mut group_distinct: AHashMap<String, ahash::AHashSet<(String, usize)>> = AHashMap::new();
    let mut cond_positions: AHashMap<String, AHashMap<usize, ahash::AHashSet<usize>>> = AHashMap::new();
    for (tok, src) in &raw_entries {
        match src {
            ModSrc::Group(Some(gid), pos) => {
                group_distinct
                    .entry(tok.clone())
                    .or_default()
                    .insert((gid.clone(), *pos));
            }
            ModSrc::Cond(ci, pos) => {
                cond_positions
                    .entry(tok.clone())
                    .or_default()
                    .entry(*ci)
                    .or_default()
                    .insert(*pos);
            }
            ModSrc::Const | ModSrc::Group(None, _) | ModSrc::Flag => {}
        }
    }
    let mut multi_max: AHashMap<String, usize> = AHashMap::new();
    for (t, s) in &group_distinct {
        if s.len() >= 2 {
            multi_max.insert(t.clone(), s.len());
        }
    }
    for (t, by_ci) in &cond_positions {
        let m = by_ci.values().map(|p| p.len()).max().unwrap_or(0);
        if m >= 2 {
            let cur = multi_max.get(t).copied().unwrap_or(0);
            multi_max.insert(t.clone(), cur.max(m));
        }
    }
    let mut seen_count: AHashMap<String, usize> = AHashMap::new();
    let mut raw_tokens: Vec<String> = Vec::with_capacity(raw_entries.len());
    for (tok, _) in raw_entries {
        if tok.is_empty() {
            continue;
        }
        let cap = multi_max.get(tok.as_str()).copied().unwrap_or(1);
        let cur = seen_count.get(&tok).copied().unwrap_or(0);
        if cur >= cap {
            continue;
        }
        seen_count.insert(tok.clone(), cur + 1);
        raw_tokens.push(tok);
    }

    let order_opt = v
        .modifier_order
        .as_deref()
        .or_else(|| schema.mod_order_by_mnemonic.get(&v.base_name).map(Vec::as_slice));
    if let Some(order) = order_opt {
        if !order.is_empty() {
            let mut rank: AHashMap<&str, usize> = AHashMap::with_capacity(order.len());
            for (i, t) in order.iter().enumerate() {
                rank.insert(t.as_str(), i);
            }
            let mut keyed: Vec<(usize, usize, String)> = raw_tokens
                .into_iter()
                .enumerate()
                .map(|(i, t)| {
                    let r = rank.get(t.as_str()).copied().unwrap_or(order.len());
                    (r, i, t)
                })
                .collect();
            keyed.sort_by_key(|x| (x.0, x.1));
            return keyed.into_iter().map(|x| x.2).collect();
        }
    }
    raw_tokens
}

fn operand_renders_compiled(op: &CompiledOperand, ic: u128) -> bool {
    if let Some(ref fw) = op.emit_force_when {
        if conds_hold(fw, ic) {
            return true;
        }
    }
    if op.emit_mode == EmitMode::Never {
        return false;
    }
    if let Some(ref ew) = op.emit_when {
        return conds_hold(ew, ic);
    }
    if op.constant_text.is_some() {
        return true;
    }
    match op.emit_mode {
        EmitMode::NonSentinel if !op.windows.is_empty() => {
            let (v, len) = field_value(&op.windows, ic);
            v != width_mask(len)
        }
        EmitMode::NonZero if !op.windows.is_empty() => {
            let (v, _) = field_value(&op.windows, ic);
            v != 0
        }
        _ => true,
    }
}

fn reuse_slot_of(op: &CompiledOperand, v: &CompiledVariant, ic: u128) -> (Option<u8>, bool) {
    let Some(rb) = op.reuse_bit else {
        return (None, false);
    };
    if !(122..=125).contains(&rb) {
        return (None, false);
    }
    let slot = rb - 122;
    let gate_ok = v
        .reuse_gate_bit
        .is_none_or(|gb| bit_field(ic, gb as u32, 1) != 0);
    let flagged = gate_ok && bit_field(ic, rb as u32, 1) != 0;
    (Some(slot), flagged)
}

fn push_cell_span(
    out: &mut Vec<Access>,
    kind_str: &str,
    base_reg: u8,
    sentinel: u8,
    width: u8,
    port_fn: impl Fn(u8) -> PortId,
    ak: AccessKind,
    flags: AccessFlags,
    reuse_slot: Option<u8>,
    reuse_flagged: bool,
) {
    let w = width.max(1);
    for off in 0..w {
        let Some(r_idx) = base_reg.checked_add(off) else {
            break;
        };
        let cell = if kind_str == "UR" && r_idx >= sentinel {
            // Respect encoding width sentinel (`URZ=63` on 6-bit UR windows, `URZ=255` on 8-bit Blackwell UR windows).
            None
        } else {
            match kind_str {
                "R" => CellId::reg(r_idx),
                "UR" => CellId::ureg(r_idx),
                "P" => CellId::pred(r_idx),
                "UP" => CellId::upred(r_idx),
                "B" => CellId::bar(r_idx),
                _ => None,
            }
        };
        if let Some(cell) = cell {
            let mut f = flags;
            if w > 1 && off == 0 {
                f |= AccessFlags::WIDE_LO;
            } else if w > 1 && off == 1 {
                f |= AccessFlags::WIDE_HI;
            }
            out.push(Access {
                cell,
                port: port_fn(off),
                kind: ak,
                flags: f,
                // Attach reuse slot metadata to every unit of a multiword operand so pinned reuse checks
                // catch bits on high halves too, while synthesis rejects wide operands cleanly.
                reuse_slot,
                reuse_flagged,
            });
        } else if off == 0 {
            // Sentinel base register (e.g. RZ / URZ) must not spill onto adjacent indices.
            break;
        }
    }
}

/// Adds the +1 neighbour of every R and UR an instruction reads or writes, as Python does for a row whose operand set
/// it does not fully know. Python marks every texture-family row `unknown`, whatever tier answers it
/// (`sass_rw._UNKNOWN_STICKY_ROOTS`), and `analyze_deps.refine_metas` widens each register of an unknown row to its
/// +1 neighbour (`_pair_extend`) before the stall predictor, the barrier generator and `verify_barriers` read it. A
/// neighbour goes through the next word of the operand it widens, and only one step: the neighbour of a neighbour
/// is not added.
fn widen_to_pair_neighbours(accesses: &mut Vec<Access>) {
    for i in 0..accesses.len() {
        let a = accesses[i];
        let next = match a.cell {
            CellId::Reg(r) => r.checked_add(1).and_then(CellId::reg),
            CellId::UReg(r) => r.checked_add(1).and_then(CellId::ureg),
            _ => None,
        };
        let Some(cell) = next else { continue };
        if accesses.iter().any(|b| b.cell == cell && b.kind == a.kind) {
            continue;
        }
        let port = match a.port {
            PortId::Dst { op, word } => PortId::Dst { op, word: word.saturating_add(1) },
            PortId::Src { op, word } => PortId::Src { op, word: word.saturating_add(1) },
            PortId::Addr { op, word } => PortId::Addr { op, word: word.saturating_add(1) },
            PortId::Desc { op, word } => PortId::Desc { op, word: word.saturating_add(1) },
            other => other,
        };
        accesses.push(Access {
            cell,
            port,
            kind: a.kind,
            flags: a.flags.difference(AccessFlags::WIDE_LO | AccessFlags::WIDE_HI),
            reuse_slot: None,
            reuse_flagged: false,
        });
    }
}

/// True when `sub` prints in `ic`: none of its emit bits or conditions rules it out.
fn sub_operand_emits(sub: &CompiledSubOp, ic: u128) -> bool {
    !(sub.emit_bit_clear.is_some_and(|b| bit_field(ic, b as u32, 1) != 0)
        || sub.emit_bit_set.is_some_and(|b| bit_field(ic, b as u32, 1) == 0)
        || sub.emit_when.as_ref().is_some_and(|ew| !conds_hold(ew, ic)))
}

/// The base uniform register of the descriptor pair an sm_80/86/87/89 global-memory word reads through a field
/// nvdisasm never prints (`analyze_deps.hidden_desc_reads`, the one table Python reads): `LDG` and `LD` hold it at
/// bits [32, 38), the stores, atomics, reductions and `LDGSTS` at [64, 70). A compare-and-swap holds its swap
/// register there and reads none, and so do the forms whose every schema variant has no uniform register at the
/// field (`_DESC_FIELDLESS_FORMS`, keyed by the opcode at [0, 12) and bit 91, the same set on sm_80 and sm_89; sm_86
/// words decode as sm_80 here, where Python's table has no entry and reads the field, a difference only on those
/// forms). `URZ` reads none, and `UR62` reads itself alone, its partner being `URZ`, which `push_cell_span` gives.
fn hidden_desc_base(arch: Arch, root: &str, ic: u128) -> Option<u8> {
    const NO_FIELD_OPCODES: [u16; 2] = [0x38B, 0x3A9];
    const FIELDLESS_FORMS: [(u16, u8); 9] = [
        (0x381, 0),
        (0x385, 0),
        (0x386, 0),
        (0x38A, 0),
        (0x38B, 0),
        (0x3A8, 0),
        (0x3A9, 0),
        (0x980, 0),
        (0x98E, 0),
    ];
    if !matches!(arch, Arch::Sm80 | Arch::Sm89) {
        return None;
    }
    let field_lsb = match root {
        "LDG" | "LD" => 32,
        "STG" | "ST" | "ATOM" | "ATOMG" | "RED" | "REDG" | "LDGSTS" => 64,
        _ => return None,
    };
    let opcode = (ic & 0xFFF) as u16;
    let bit91 = ((ic >> 91) & 1) as u8;
    if NO_FIELD_OPCODES.contains(&opcode) || FIELDLESS_FORMS.contains(&(opcode, bit91)) {
        return None;
    }
    let ur = ((ic >> field_lsb) & 0x3F) as u8;
    (ur < 63).then_some(ur)
}

fn eval_sub_mod_is_64(mg: &CompiledModGroup, ic: u128) -> bool {
    if let Some(ref ew) = mg.emit_when {
        if !conds_hold(ew, ic) {
            return false;
        }
    }
    let (v, _) = field_value(&mg.windows, ic);
    let val = v as u64;
    mg.values
        .iter()
        .any(|(k, s)| *k == val && s == "64")
}

#[inline]
fn hex_starts_with_2_or_4(mag: u128) -> bool {
    if mag == 0 {
        return false;
    }
    let top = (mag >> ((127 - mag.leading_zeros()) & !3)) & 0xF;
    top == 2 || top == 4
}

#[inline]
fn imm_hex_starts_with_2_or_4(
    raw_v: u128,
    len: u32,
    signed_opt: Option<bool>,
    imm_scale: i64,
    is_sub: bool,
) -> bool {
    if len == 0 {
        return false;
    }
    if imm_scale != 1 {
        let do_sign = signed_opt.unwrap_or(if is_sub { true } else { len >= 16 });
        let mag = if do_sign && len < 128 {
            sign_extend(raw_v, len)
                .saturating_mul(imm_scale as i128)
                .unsigned_abs()
        } else {
            raw_v.saturating_mul(imm_scale.unsigned_abs() as u128)
        };
        return hex_starts_with_2_or_4(mag);
    }
    let do_sign = match signed_opt {
        Some(true) => true,
        Some(false) => false,
        None => len >= 16,
    };
    let mag = if do_sign && len < 128 && ((raw_v >> (len - 1)) & 1) != 0 {
        (1u128 << len) - raw_v
    } else {
        raw_v
    };
    hex_starts_with_2_or_4(mag)
}

fn eval_op_mod_contains(mg: &CompiledModGroup, ic: u128, needle: &str) -> bool {
    if let Some(ref ew) = mg.emit_when {
        if !conds_hold(ew, ic) {
            return false;
        }
    }
    let (v, _) = field_value(&mg.windows, ic);
    let val = v as u64;
    mg.values
        .iter()
        .any(|(k, s)| *k == val && s.contains(needle))
}

fn lookup_value_table(
    vt: &[(u16, crate::compiler::ValueTableEntry)],
    raw_v: u16,
) -> Option<crate::compiler::ValueTableEntry> {
    vt.binary_search_by_key(&raw_v, |&(k, _)| k)
        .ok()
        .map(|idx| vt[idx].1)
}

/// The special name a CONST operand prints for `raw_v` (`gsb0`, `MEXITED`), if its table names one.
fn const_name(op: &CompiledOperand, raw_v: u16) -> Option<&str> {
    op.const_names
        .binary_search_by_key(&raw_v, |(k, _)| *k)
        .ok()
        .map(|i| op.const_names[i].1.as_str())
}

/// What a BMOV re-arms in the BSYNC pairing.
enum BmovRearm {
    Nothing,
    One(u8),
    Every,
}

/// The convergence barriers a BMOV re-arms, by the reference's text rule (`barrier_flow._barrier_defs`). The
/// reference parses `BMOV[.mods] D, S` only when D is one plain word and S begins with one (`_BMOV_RE`). It then
/// re-arms D when D is a barrier (`BMOV Bn, Rs` loads Bn), and S too under .CLEAR (`BMOV.CLEAR Rd, Bn` clears Bn).
/// Any other text, such as `BMOV.32 THREAD_STATE_ENUM.0, B0` or `BMOV.32 R0, ???63`, re-arms every barrier it names,
/// or every barrier when it names none, failing closed. Two different barriers read as every barrier,
/// because `conv_bar` holds one, which is stricter than the reference and never looser.
fn bmov_rearm(v: &CompiledVariant, ic: u128, op_rendered: &[bool], clear: bool) -> BmovRearm {
    // Each printed operand: the barrier it names, whether it prints as one plain word, and whether it begins with one.
    let tokens: Vec<(Option<u8>, bool, bool)> = v
        .operands
        .iter()
        .zip(op_rendered)
        .filter(|&(_, &rendered)| rendered)
        .map(|(op, _)| {
            let (raw, len) = field_value(&op.windows, ic);
            let key = raw as u16;
            let bar = if op.value_table.is_empty() {
                let idx = apply_value_offset(raw, len, op.value_offset) as u8;
                (op.kind == "B" && CellId::bar(idx).is_some()).then_some(idx)
            } else {
                match lookup_value_table(&op.value_table, key) {
                    Some(crate::compiler::ValueTableEntry::Cell { cell: CellId::Bar(b), .. }) => Some(b),
                    _ => None,
                }
            };
            match op.nonword_keys.binary_search_by_key(&key, |&(k, _)| k) {
                Ok(i) => (bar, false, op.nonword_keys[i].1),
                Err(_) => (bar, true, true),
            }
        })
        .collect();
    let parsed = tokens.len() >= 2 && tokens[0].1 && tokens[1].2;
    let mut bars: Vec<u8> = if parsed {
        let src = if clear { tokens[1].0 } else { None };
        tokens[0].0.into_iter().chain(src).collect()
    } else {
        tokens.iter().filter_map(|t| t.0).collect()
    };
    bars.dedup();
    match bars.as_slice() {
        [] if parsed => BmovRearm::Nothing,
        [bar] => BmovRearm::One(*bar),
        _ => BmovRearm::Every,
    }
}

fn cell_kind_str(cell: CellId) -> &'static str {
    match cell {
        CellId::Reg(_) => "R",
        CellId::UReg(_) => "UR",
        CellId::Pred(_) => "P",
        CellId::UPred(_) => "UP",
        CellId::Bar(_) => "B",
        CellId::Virtual(_) => "V",
    }
}

fn cell_index(cell: CellId) -> u8 {
    match cell {
        CellId::Reg(i)
        | CellId::UReg(i)
        | CellId::Pred(i)
        | CellId::UPred(i)
        | CellId::Bar(i) => i,
        CellId::Virtual(_) => 0,
    }
}

fn classify_xu_widths(root: &str, mods: &[String]) -> (bool, bool) {
    const INT_WIDE: &[&str] = &["S64", "U64"];
    const FLT_WIDE: &[&str] = &["F64"];
    const FMT_INT: &[&str] = &["S8", "S16", "S32", "S64", "U8", "U16", "U32", "U64"];
    const FMT_FLT: &[&str] = &["F16", "F32", "F64", "BF16", "TF32"];
    let mut ints: Vec<&str> = Vec::new();
    let mut flts: Vec<&str> = Vec::new();
    for m in mods {
        for tok in m.split('.') {
            if FMT_INT.contains(&tok) {
                ints.push(tok);
            }
            if FMT_FLT.contains(&tok) {
                flts.push(tok);
            }
        }
    }
    if matches!(root, "I2F" | "I2FP") {
        let d64 = flts.first().is_some_and(|m| FLT_WIDE.contains(m));
        let s64 = ints.last().is_some_and(|m| INT_WIDE.contains(m));
        return (d64, s64);
    }
    if matches!(root, "F2I" | "F2IP") {
        let d64 = ints.first().is_some_and(|m| INT_WIDE.contains(m));
        let s64 = flts.last().is_some_and(|m| FLT_WIDE.contains(m));
        return (d64, s64);
    }
    if root == "F2F" {
        let d64 = flts.first().is_some_and(|m| FLT_WIDE.contains(m));
        let s64 = flts.last().is_some_and(|m| FLT_WIDE.contains(m));
        return (d64, s64);
    }
    let wide = flts.iter().any(|m| FLT_WIDE.contains(m)) || ints.iter().any(|m| INT_WIDE.contains(m));
    (wide, wide)
}

fn classify_cover_pipe(arch: Arch, root: &str, mods: &[String]) -> CoverPipe {
    match root {
        "LDS" => CoverPipe::Lds,
        "LDSM" => CoverPipe::Ldsm,
        "SHFL" => CoverPipe::Shfl,
        "LDTM" => CoverPipe::Ldtm,
        "S2UR" => CoverPipe::S2ur,
        "MUFU" | "I2F" | "F2I" | "F2F" | "FRND" => {
            let (dst64, src64) = classify_xu_widths(root, mods);
            CoverPipe::Xu { dst64, src64 }
        }
        "DADD" | "DMUL" | "DFMA" | "DSETP"
            if matches!(arch, Arch::Sm75 | Arch::Sm80 | Arch::Sm89 | Arch::Sm103a | Arch::Sm120a) =>
        {
            CoverPipe::Fp64
        }
        "HMMA" if arch == Arch::Sm75 => CoverPipe::Hmma,
        _ => CoverPipe::None,
    }
}

/// Per-(arch, form) narrow-XU read-cover eligibility (`barrier_rules.py:890-906` `XU_RCOVER`).
fn xu_rcover_roles(arch: Arch, root: &str, full_sig: &str, cover_pipe: CoverPipe) -> (bool, bool) {
    let is_narrow_xu = matches!(
        cover_pipe,
        CoverPipe::Xu {
            dst64: false,
            src64: false
        }
    ) || matches!(root, "POPC" | "FLO" | "BREV");
    if !is_narrow_xu {
        return (false, false);
    }
    match arch {
        Arch::Sm103a | Arch::Sm120a => (true, true),
        Arch::Sm100a => {
            let reader = matches!(
                full_sig,
                "F2F.BF16.F32"
                    | "F2I.TRUNC.NTZ"
                    | "I2F"
                    | "MUFU.EX2"
                    | "MUFU.RCP"
                    | "MUFU.SIN"
                    | "MUFU.TANH"
                    | "POPC"
                    | "I2F.U16.RZ"
                    | "I2F.U16"
                    | "I2F.S16"
                    | "I2F.RP"
                    | "I2F.U32.RP"
                    | "F2I.FTZ.TRUNC.NTZ"
                    | "F2I.FTZ.U32.TRUNC.NTZ"
            );
            let coverer = matches!(
                full_sig,
                "MUFU.EX2"
                    | "F2F.BF16.F32"
                    | "MUFU.RCP"
                    | "POPC"
                    | "F2I.FTZ.U32.TRUNC.NTZ"
                    | "I2F.U32.RP"
                    | "F2I.FTZ.TRUNC.NTZ"
                    | "F2I.TRUNC.NTZ"
            );
            (reader, coverer)
        }
        Arch::Sm90a => {
            let reader = matches!(
                full_sig,
                "F2F.BF16.F32"
                    | "F2I.TRUNC.NTZ"
                    | "I2F"
                    | "MUFU.EX2"
                    | "MUFU.RCP"
                    | "MUFU.SIN"
                    | "MUFU.TANH"
                    | "POPC"
            );
            let coverer = matches!(full_sig, "MUFU.EX2" | "F2F.BF16.F32");
            (reader, coverer)
        }
        Arch::Sm75 | Arch::Sm80 | Arch::Sm89 => (false, false),
    }
}

fn classify_read_cover_queue(
    root: &str,
    cover_pipe: CoverPipe,
    arch: Arch,
    xu_reader: bool,
    xu_coverer: bool,
) -> ReadCoverQueue {
    // Matches `barrier_rules.py` `RQ` + `COVER_R_OK` + `FP64_RCOVER_ARCHES` + per-arch `XU_RCOVER`.
    if matches!(
        root,
        "LDG" | "LD" | "ATOMG" | "ATOM" | "ATOMCAS" | "RED" | "REDG" | "LDGMC" | "CCTL"
            | "STG" | "ST" | "LDS" | "LDSM" | "ATOMS" | "SHFL"
            | "STS" | "STSM" | "STAS" | "LDL" | "STL" | "LDGSTS"
    ) {
        ReadCoverQueue::Mioq
    } else if matches!(root, "LDTM" | "STTM") {
        ReadCoverQueue::Tmemq
    } else if cover_pipe == CoverPipe::Fp64 && arch == Arch::Sm103a {
        ReadCoverQueue::Fp64
    } else if xu_reader || xu_coverer {
        ReadCoverQueue::NarrowXu
    } else {
        ReadCoverQueue::None
    }
}

fn is_ur_war_root(root: &str, mods: &[String]) -> bool {
    matches!(
        root,
        "USTGR" | "UREDGR" | "UMEMSETS"
            | "SULD" | "SUST" | "SURED" | "SUATOM" | "REDAS"
            | "UTMALDG" | "UTMASTG" | "UTMACCTL" | "UTMACMDFLUSH" | "UTMAREDG"
            | "UBLKCP" | "UBLKRED" | "STAS" | "UTCHMMA" | "UTCQMMA" | "UTCOMMA"
            | "UTCIMMA" | "UTCBAR" | "UTCCP" | "UGETNEXTWORKID" | "UBLKPF" | "UBLKL2CCTL"
    ) || (matches!(root, "SYNCS" | "USYNCS") && mods.iter().any(|m| m == "EXCH"))
}

fn is_syncs_read_held(root: &str, mods: &[String]) -> bool {
    matches!(root, "SYNCS" | "USYNCS") && mods.iter().any(|m| m == "PHASECHK" || m == "CCTL")
}

/// Compute `sig_key` compatible with `floor_queries` and `analyze_deps.SALIENT_MODS`.
fn compute_sig_key(base_name: &str, mods: &[String]) -> String {
    let mut keep = Vec::new();
    for m in mods {
        for tok in m.split('.') {
            if matches!(
                tok,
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
                keep.push(tok);
            }
        }
    }
    if keep.is_empty() {
        base_name.to_string()
    } else {
        format!("{}.{}", base_name, keep.join("."))
    }
}

/// Warpgroup MMA (`HGMMA`/`QGMMA`/`IGMMA`/`BGMMA`) `(dw, aw)` register widths matching `sass_rw_rules._gmma`.
fn gmma_widths(root: &str, mods: &[String]) -> Option<(u8, u8)> {
    if !matches!(root, "HGMMA" | "QGMMA" | "IGMMA" | "BGMMA") {
        return None;
    }
    let has_tok = |tok: &str| mods.iter().any(|m| m.split('.').any(|t| t == tok));
    let shp: Option<(u32, u32, u32)> = mods.iter().find_map(|m| {
        let (a, rest) = m.split_once('x')?;
        let (b, c) = rest.split_once('x')?;
        Some((a.parse().ok()?, b.parse().ok()?, c.parse().ok()?))
    });
    let (m_, n_, k_) = shp.unwrap_or((64, 128, 16));
    let acc_b: u32 = if has_tok("F16") && !has_tok("F32") { 2 } else { 4 };
    let a_bits: u32 = if has_tok("E4M3") || has_tok("E5M2") || has_tok("S8") || has_tok("U8") {
        8
    } else if has_tok("TF32") {
        32
    } else if has_tok("AND") || has_tok("XOR") || has_tok("POPC") {
        1
    } else {
        16
    };
    let dw = ((m_ * n_ * acc_b) / 512).max(1) as u8;
    let aw = ((m_ * (k_ * a_bits).max(256)) / 4096).max(1) as u8;
    Some((dw, aw))
}

/// The width, in registers, of a memory instruction's data operands, as Python's `sass_rw_rules.mem_width` gives it:
/// four for `128`, three for `96`, two for a 64-bit type, and for a packed vector `<type>x<N>` (`F32x2`, `F16x2`,
/// `E4M3x16`) its N elements' bits rounded up to whole registers, an unknown element type counting 32 bits. `256` is
/// four too, and `LDCU.TEXUNPACK` and `LDCU.64.TEXUNPACK` double their size (`_ldcu`). Any other root's data
/// operands are one register wide.
fn mem_data_width(root: &str, mods: &[String]) -> u8 {
    let has_tok = |tok: &str| mods.iter().any(|m| m.split('.').any(|t| t == tok));
    if root == "LDCU" {
        let mut toks: Vec<&str> = mods.iter().flat_map(|m| m.split('.')).filter(|t| !t.is_empty()).collect();
        toks.sort_unstable();
        match toks.as_slice() {
            ["TEXUNPACK"] => return 2,
            ["64", "TEXUNPACK"] => return 4,
            _ => {}
        }
    }
    let memory_root = matches!(
        root,
        "LDG" | "LD" | "LDS" | "LDL" | "LDC" | "LDCU" | "ULDC" | "LDGMC" | "STG" | "ST" | "STS" | "STL" | "RED" | "REDG"
            | "REDAS" | "ATOM" | "ATOMG" | "ATOMS" | "ATOMCAS"
    );
    if !memory_root {
        return 1;
    }
    if has_tok("256") || has_tok("128") {
        return 4;
    }
    if has_tok("96") {
        return 3;
    }
    if has_tok("64") || has_tok("F64") || has_tok("S64") || has_tok("U64") {
        return 2;
    }
    // The first packed-vector token, `([A-Z][A-Z0-9]*)x(\d+)` as Python matches it.
    let vector_bits = mods.iter().flat_map(|m| m.split('.')).find_map(|tok| {
        let (elem, count) = tok.split_once('x')?;
        let elem_ok = elem.starts_with(|c: char| c.is_ascii_uppercase())
            && elem.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
        if !elem_ok || count.is_empty() || !count.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let elem_bits: u32 = match elem {
            "F16" | "BF16" => 16,
            "E4M3" | "E5M2" => 8,
            _ => 32,
        };
        Some(elem_bits.saturating_mul(count.parse::<u32>().ok()?))
    });
    vector_bits.map_or(1, |bits| bits.div_ceil(32).clamp(1, u8::MAX as u32) as u8)
}

/// Dense matrix-multiply operand widths `[D, A, B, C, meta]` matching `sass_rw_rules._densemma`.
fn dense_mma_widths(root: &str, mods: &[String]) -> Option<[u8; 5]> {
    if !matches!(root, "HMMA" | "IMMA" | "DMMA" | "QMMA" | "OMMA" | "BMMA") {
        return None;
    }
    let has_tok = |tok: &str| mods.iter().any(|m| m.split('.').any(|t| t == tok));
    let shp: Option<(u32, u32, u32)> = mods.iter().find_map(|m| {
        if let Some((a, rest)) = m.split_once('x') {
            if let Some((b, c)) = rest.split_once('x') {
                if let (Ok(mm), Ok(nn), Ok(kk)) = (a.parse(), b.parse(), c.parse()) {
                    return Some((mm, nn, kk));
                }
            }
        }
        match m.as_str() {
            "16816" => Some((16, 8, 16)),
            "16832" => Some((16, 8, 32)),
            "16864" => Some((16, 8, 64)),
            "1688" => Some((16, 8, 8)),
            "1684" => Some((16, 8, 4)),
            "8816" => Some((8, 8, 16)),
            "8832" => Some((8, 8, 32)),
            "884" => Some((8, 8, 4)),
            "8864" => Some((8, 8, 64)),
            "168256" => Some((16, 8, 256)),
            _ => None,
        }
    });
    let (acc_bits, mut in_bits) =
        if (root == "DMMA" && shp.is_some()) || has_tok("F64") || has_tok("8x8x4") {
            (64u32, 64u32)
        } else {
            let ab = if has_tok("F16") && !has_tok("F32") {
                16u32
            } else {
                32u32
            };
            // QMMA keeps every A and B element in an 8-bit container, whatever its type (`sass_rw_rules._qmma`).
            let ib = if root == "QMMA" || has_tok("E4M3") || has_tok("E5M2") || has_tok("S8") || has_tok("U8") || has_tok("BF8") {
                8u32
            } else if has_tok("S4") || has_tok("U4") || has_tok("E2M1") {
                4u32
            } else if has_tok("POPC") || has_tok("AND") || has_tok("XOR") {
                1u32
            } else if has_tok("TF32") {
                32u32
            } else {
                16u32
            };
            (ab, ib)
        };
    let has_sp = has_tok("SP");
    if root == "HMMA"
        && in_bits == 16
        && (shp == Some((16, 8, 4)) || (has_sp && shp == Some((16, 8, 8))))
    {
        in_bits = 32;
    }
    let (dw, aw, bw) = match shp {
        None => {
            let w = if acc_bits < 64 { 4u8 } else { 8u8 };
            (w, w, w)
        }
        Some((m_, n_, k_)) => {
            let dw0 = ((m_ * n_ * acc_bits) / 1024).max(1) as u8;
            let mut aw0 = ((m_ * k_ * in_bits) / 1024).max(1) as u8;
            let mut bw0 = ((k_ * n_ * in_bits) / 1024).max(1) as u8;
            if has_sp {
                aw0 = (aw0 / 2).max(1);
            }
            let mut dw = dw0;
            if root == "HMMA" && shp == Some((8, 8, 4)) {
                dw = dw.max(2);
                aw0 = 2;
                bw0 = 2;
            }
            if root == "IMMA" && has_sp && in_bits == 4 && k_ == 32 {
                bw0 = bw0.max(((k_ * n_ * 8) / 1024) as u8);
            }
            (dw, aw0, bw0)
        }
    };
    let meta = if has_sp {
        if has_tok("SF") { 2 } else { 1 }
    } else {
        1
    };
    Some([dw, aw, bw, dw, meta])
}

/// Decode a single 128-bit instruction word using `schema`.
pub fn decode_inst(
    schema: &CompiledSchema,
    idx: u32,
    addr: u64,
    ic: u128,
    check_control_legality: bool,
) -> Result<TypedInst, DecodeError> {
    let v = route_variant(schema, ic).ok_or(DecodeError::UnroutedWord { idx, addr, raw: ic })?;
    let mods = collect_mods(schema, v, ic);
    let full_sig = if mods.is_empty() {
        v.base_name.clone()
    } else {
        format!("{}.{}", v.base_name, mods.join("."))
    };
    let sig_key = compute_sig_key(&v.base_name, &mods);

    let mut rendered_ops_mask = 0u32;
    let mut printed_reuse_mask = 0u8;
    let mut declares_any_reuse = false;
    let mut op_rendered = Vec::with_capacity(v.operands.len());

    for (pos, op) in v.operands.iter().enumerate() {
        let r = operand_renders_compiled(op, ic);
        op_rendered.push(r);
        if r && pos < 32 {
            rendered_ops_mask |= 1u32 << pos;
        }
        if op.reuse_bit.is_some() {
            declares_any_reuse = true;
            if r {
                if let Some(rb) = op.reuse_bit {
                    if (122..=125).contains(&rb) {
                        printed_reuse_mask |= 1u8 << (rb - 122);
                    }
                }
            }
        }
    }

    if check_control_legality {
        let viol = if let Some(ref ctl) = schema.control_legality {
            ctl.check(
                &v.variant_key,
                ic,
                printed_reuse_mask,
                declares_any_reuse,
                rendered_ops_mask,
            )
        } else {
            check_basic_invariants(
                &v.variant_key,
                CtrlWord::from_u128(ic),
                v.base_name == "DEPBAR",
            )
        };
        if let Some(viol) = viol {
            return Err(DecodeError::IllegalControlWord {
                idx,
                variant_key: v.variant_key.clone(),
                violation: viol,
            });
        }
    }

    let mut flags = InstFlags::empty();
    let ctrl = CtrlWord::from_u128(ic);
    if declares_any_reuse {
        flags |= InstFlags::HAS_EXPLICIT_REUSE;
    }

    // 1. Execution guard predicate.
    let guard = if let Some(ref p) = v.predicate {
        let raw_p = bit_field(ic, p.start as u32, p.len as u32) as u8;
        let idx_p = raw_p & 0x7;
        let neg = (raw_p & 0x8) != 0;
        if idx_p == 7 {
            if neg {
                Guard::Never
            } else {
                Guard::Always
            }
        } else {
            let cell = if p.uniform {
                CellId::UPred(idx_p)
            } else {
                CellId::Pred(idx_p)
            };
            Guard::Pred {
                cell,
                negated: neg,
                uniform: p.uniform,
            }
        }
    } else {
        Guard::Always
    };

    let mut accesses: Vec<Access> = Vec::with_capacity(8);
    if let Guard::Pred { cell, .. } = guard {
        accesses.push(Access {
            cell,
            port: PortId::Guard,
            kind: AccessKind::Use,
            flags: AccessFlags::GUARD_READ,
            reuse_slot: None,
            reuse_flagged: false,
        });
    }

    // 2. Operand RW state table lookup (`full_sig` -> `sig_key` -> `<sig>.X` -> default `v.rw.operands`).
    let full_sig_x = format!("{full_sig}.X");
    let sig_key_x = format!("{sig_key}.X");
    let state_slots = v
        .rw
        .states
        .get(&full_sig)
        .or_else(|| v.rw.states.get(&sig_key))
        .or_else(|| v.rw.states.get(&full_sig_x))
        .or_else(|| v.rw.states.get(&sig_key_x))
        .or_else(|| v.rw.states.get(&v.base_name));
    if state_slots.is_none() && v.rw.operands_unattested {
        flags |= InstFlags::RW_UNATTESTED;
    }
    let rw_slots: &[RwSlot] = state_slots.map(Vec::as_slice).unwrap_or(&v.rw.operands);

    let sem = &schema.semantics;
    let root = v.base_name.as_str();
    let arch = schema.arch;
    let is_mem_op = sem.memory_addr_ops.contains(root);
    let is_async_sb = sem.async_scoreboard_producers.contains(root);
    let is_barrier_only = sem.barrier_only_roots.contains(root);
    let is_arch_sb = match root {
        "R2UR" => matches!(arch, Arch::Sm75 | Arch::Sm80 | Arch::Sm89),
        // sass-verify's `may_have_result_queue` relies on sm_80 HMMA being scoreboarded here, because the reference
        // gives it a result queue (HMMA_S1_ARCHES) while `classify_cover_pipe` gives it no cover pipe.
        "HMMA" => matches!(arch, Arch::Sm75 | Arch::Sm80),
        "IMMA" => matches!(arch, Arch::Sm75 | Arch::Sm100a | Arch::Sm103a),
        _ if sem.hfp16_scoreboard_producers.contains(root) => {
            arch == Arch::Sm75 && !mods.iter().any(|m| m.split('.').any(|t| t == "F32"))
        }
        "LDC" | "UTCATOMSWS" => true,
        // `USETMAXREG.TRY_ALLOC` writes `UP` via a next-instruction S7-exempt scoreboard (`barrier_rules.py:563`).
        "USETMAXREG" => mods.iter().any(|m| m == "TRY_ALLOC"),
        _ if sem.fp64_scoreboard_producers.contains(root)
            && matches!(arch, Arch::Sm75 | Arch::Sm80 | Arch::Sm89 | Arch::Sm103a | Arch::Sm120a) =>
        {
            true
        }
        _ => sem.scoreboard_producers.contains(root),
    };
    let mut is_sb = is_async_sb || is_arch_sb;
    let cover_pipe = classify_cover_pipe(arch, root, &mods);
    let (xu_reader, xu_coverer) = xu_rcover_roles(arch, root, &full_sig, cover_pipe);
    if xu_reader {
        flags |= InstFlags::XU_RCOVER_READER;
    }
    if xu_coverer {
        flags |= InstFlags::XU_RCOVER_COVERER;
    }
    let read_cover_queue = classify_read_cover_queue(root, cover_pipe, arch, xu_reader, xu_coverer);
    let has_e_mod = mods.iter().any(|m| m.split('.').any(|tok| tok == "E"));

    let is_wgmma_root = matches!(root, "HGMMA" | "QGMMA" | "IGMMA" | "BGMMA" | "WGMMA");
    let is_r_async_reader = (is_async_sb && !is_wgmma_root)
        || sem.store_async_read_roots.contains(root)
        || sem.war_async_read_roots.contains(root)
        || (root == "IMMA" && matches!(arch, Arch::Sm100a | Arch::Sm103a))
        || (sem.fp64_scoreboard_producers.contains(root)
            && matches!(arch, Arch::Sm75 | Arch::Sm80 | Arch::Sm89 | Arch::Sm103a | Arch::Sm120a))
        || is_syncs_read_held(root, &mods);
    let is_ur_async_reader = is_ur_war_root(root, &mods);

    let has_mod_tok = |tok: &str| mods.iter().any(|m| m.split('.').any(|t| t == tok));
    let is_imad_family = matches!(root, "IMAD" | "UIMAD") || sem.wide_imad_roots.contains(&v.base_name);
    let is_wide_imad = is_imad_family && has_mod_tok("WIDE");
    let is_hi_imad = is_imad_family && has_mod_tok("HI");
    let imad_rc_op_i = if is_imad_family {
        v.operands
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, o)| !matches!(o.kind.as_str(), "P" | "UP"))
            .nth(2)
            .map(|(idx, _)| idx)
    } else {
        None
    };
    let is_64_alu_data = (matches!(
        root,
        "IADD"
            | "IADD3"
            | "UIADD"
            | "UIADD3"
            | "MOV"
            | "UMOV"
            | "SEL"
            | "USEL"
            | "IMNMX"
            | "UIMNMX"
            | "LOP3"
            | "ULOP3"
    ) && (has_mod_tok("64") || has_mod_tok("S64") || has_mod_tok("U64")))
        || (matches!(root, "ISETP" | "UISETP")
            && (has_mod_tok("64") || has_mod_tok("S64") || has_mod_tok("U64")));
    // Every register operand of these is a pair (`sass_rw_rules._dbl`, `_setp`), also one whose annotation is "none".
    let is_fp64_alu = matches!(
        root,
        "DADD" | "DMUL" | "DFMA" | "DMNMX" | "DSET" | "DSETP" | "FADD64" | "FFMA64" | "FMUL64"
    );
    // MATCH compares register pairs under these types and writes one register (`sass_rw_rules._match`).
    let is_match_64 = root == "MATCH" && (has_mod_tok("64") || has_mod_tok("S64") || has_mod_tok("U64"));
    let is_indirect_64_tgt = matches!(root, "RET" | "CALL" | "JMP" | "BRX" | "BRXU" | "JMX");
    let is_paired_f32 = matches!(root, "FFMA2" | "FADD2" | "FMUL2");
    let gmma_w = gmma_widths(root, &mods);
    let mma_widths = dense_mma_widths(root, &mods);
    let load256_widths: Option<(u8, u8)> = if matches!(root, "LDG" | "LD" | "LDS" | "LDL")
        && has_mod_tok("256")
    {
        let mask_op = (op_rendered.get(3).copied() == Some(true))
            .then(|| v.operands.get(3))
            .flatten()
            .filter(|o| o.kind == "I" && !o.windows.is_empty());
        if let Some(mo) = mask_op {
            let mask = field_value(&mo.windows, ic).0 as u8;
            Some((
                ((mask >> 4) & 0xF).count_ones().max(1) as u8,
                (mask & 0xF).count_ones().max(1) as u8,
            ))
        } else {
            Some((4, 4))
        }
    } else {
        None
    };
    let mem_data_w = mem_data_width(root, &mods);

    if sem.sb_raw_law_producers.contains(&v.base_name) {
        flags |= InstFlags::SB_RAW_LAW;
    }
    if sem.sb_waw_law_producers.contains(&v.base_name) {
        flags |= InstFlags::SB_WAW_LAW;
    }
    if sem.issue_floor_breaks.contains(&v.base_name) {
        flags |= InstFlags::FLOW_BREAK;
    }
    if v.base_name == "DEPBAR" {
        flags |= InstFlags::IS_DEPBAR;
    } else if v.base_name == "USETMAXREG" && mods.iter().any(|m| m == "TRY_ALLOC") {
        flags |= InstFlags::IS_TRY_ALLOC;
        accesses.push(Access {
            cell: CellId::Virtual(VToken::RegAlloc),
            port: PortId::Implicit(0),
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        });
    } else if v.base_name == "LDGSTS" {
        flags |= InstFlags::IS_LDGSTS;
    } else if v.base_name == "STS" {
        flags |= InstFlags::IS_STS;
    } else if v.base_name == "LDS" {
        flags |= InstFlags::IS_LDS;
    } else if matches!(v.base_name.as_str(), "SYNCS" | "USYNCS") {
        flags |= InstFlags::IS_SYNCS;
    } else if v.base_name == "NOP" {
        flags |= InstFlags::IS_NOP;
    }

    let mut conv_bar: Option<u8> = None;
    let mut branch_target: Option<i64> = v
        .branch_target
        .as_ref()
        .map(|bt| extract_branch_offset(bt, ic));
    let mut jump_abs_target: Option<u64> = None;

    let mut dst_ord = 0u8;
    let mut src_ord = 0u8;
    let mut mma_bare_ord = 0u8;
    let mut load256_dst_ord = 0u8;
    let mut addr_base_is_rz = false;
    let mut dst_is_rz = false;
    // The global address is the first bracketed address operand, an LDGSTS's second (name_hidden_desc's
    // `_global_address`); `hidden_desc_op` is its source ordinal when it is a 64-bit register pair naming no
    // uniform register, the only address whose word reads a hidden descriptor pair.
    let global_addr_ord: u8 = if root == "LDGSTS" { 1 } else { 0 };
    let mut mem_addr_ord = 0u8;
    let mut hidden_desc_op: Option<u8> = None;
    let has_any_desc_op = v.operands.iter().enumerate().any(|(oi, o)| {
        op_rendered[oi]
            && (o.desc_mode_when.as_ref().is_some_and(|c| conds_hold(c, ic))
                || o.desc_mode_bit
                    .is_some_and(|(bit, dv)| bit_field(ic, bit as u32, 1) as u8 == dv)
                || o.kind.starts_with("desc[")
                || o.kind.starts_with("gdesc[")
                || o.kind.starts_with("idesc["))
    });
    let gmma_has_gdesc = v
        .operands
        .iter()
        .enumerate()
        .any(|(oi, o)| op_rendered[oi] && o.kind.starts_with("gdesc["));
    let mut gmma_after_gdesc = false;
    let mut gmma_c_seen = false;
    let gmma_last_bare_reg_op = if gmma_w.is_some() && has_mod_tok("SP") {
        v.operands
            .iter()
            .enumerate()
            .skip(1)
            .rfind(|&(oi, o)| op_rendered[oi] && o.kind == "R" && !o.windows.is_empty())
            .map(|(oi, _)| oi)
    } else {
        None
    };

    let is_tex_family = matches!(
        v.base_name.as_str(),
        "TEX" | "TLD" | "TLD4" | "TMML" | "TXD" | "TXQ"
    );
    let tex_r_count = if is_tex_family {
        v.operands
            .iter()
            .enumerate()
            .filter(|&(oi, o)| op_rendered[oi] && o.kind == "R" && !o.windows.is_empty())
            .count()
    } else {
        0
    };
    let tex_override = (3..=4).contains(&tex_r_count);
    let mut tex_r_ord: u8 = 0;

    let utma_extra: Option<u8> = match root {
        "UTMALDG" => Some(2),
        "UTMASTG" | "UTMAREDG" | "UTMACCTL" => Some(1),
        "UTMAPF" | "UTMAL2CCTL" => Some(0),
        _ => None,
    };
    let utma_dims: u8 = if utma_extra.is_some() {
        mods.iter()
            .find_map(|m| {
                m.strip_suffix('D')
                    .filter(|p| p.len() == 1 && p.bytes().all(|b| b.is_ascii_digit()))
                    .and_then(|p| p.parse::<u8>().ok())
            })
            .unwrap_or(1)
    } else {
        1
    };
    let utma_ncoord = utma_dims
        + if has_mod_tok("GATHER4") || (has_mod_tok("SCATTER4") && utma_dims == 2) {
            3
        } else {
            0
        };
    let utma_addr_w = (if has_mod_tok("TENSOR_GADDR") { 4u8 } else { 2 })
        + if has_mod_tok("COUNTED") { 2 } else { 0 };
    let mut utma_bare_w: u8 = if has_mod_tok("MULTICAST32")
        && (has_mod_tok("IM2COL") || has_mod_tok("W") || has_mod_tok("W128"))
    {
        2
    } else {
        1
    };
    if mods.iter().any(|m| m.starts_with("TENSOR_STRIDE")) {
        utma_bare_w = utma_bare_w.max(utma_dims);
    }
    let mut utma_first_bracket = true;
    let is_ublkcp = root == "UBLKCP";
    let is_ublkpf = matches!(root, "UBLKPF" | "UBLKL2CCTL");
    let is_ublkred = root == "UBLKRED";
    let ublk_counted = has_mod_tok("COUNTED");
    let ublkcp_gs = is_ublkcp && mods.len() >= 2 && mods[0] == "G" && mods[1] == "S";
    let ublkcp_mcast32 = is_ublkcp && has_mod_tok("MULTICAST32");
    let mut ublk_bracket_idx: u8 = 0;
    let mut ublk_size_seen = false;
    let mut ldsm_dst_ord = 0u8;
    let sttm_data_w: Option<(usize, u8)> = if matches!(root, "STTM" | "STSM") {
        let mut base = 1u32;
        let mut x = 1u32;
        for tok in mods.iter().flat_map(|m| m.split('.')) {
            if let Some(rest) = tok.strip_prefix('x') {
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(xv) = rest.parse::<u32>() {
                        x = xv;
                        continue;
                    }
                }
            }
            if let Some(mid) = tok.strip_prefix("16dp").and_then(|s| s.strip_suffix("bit")) {
                if !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(bits) = mid.parse::<u32>() {
                        base = (bits / 64).max(1);
                        continue;
                    }
                }
            }
            if matches!(tok, "1" | "2" | "4") {
                if let Ok(bv) = tok.parse::<u32>() {
                    base = bv;
                }
            }
        }
        let w = base.saturating_mul(x).clamp(1, u8::MAX as u32) as u8;
        v.operands
            .iter()
            .enumerate()
            .rev()
            .find(|&(oi, _)| op_rendered[oi])
            .filter(|&(_, o)| o.kind == "R")
            .map(|(oi, _)| (oi, w))
    } else {
        None
    };
    let ldsm_cfg: Option<(u8, bool)> = if matches!(root, "LDTM" | "LDSM") {
        let mut w = 1u32;
        for tok in mods.iter().flat_map(|m| m.split('.')) {
            if matches!(tok, "1" | "2" | "4") {
                if let Ok(bv) = tok.parse::<u32>() {
                    w = bv;
                }
            } else if let Some(rest) = tok.strip_prefix('x') {
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(xv) = rest.parse::<u32>() {
                        w = xv;
                    }
                }
            }
        }
        let first_two_bare_r = v
            .operands
            .iter()
            .enumerate()
            .filter(|&(oi, _)| op_rendered[oi])
            .take(2)
            .filter(|(_, o)| o.kind == "R")
            .count()
            == 2;
        let is_stat = has_mod_tok("STAT") && first_two_bare_r;
        if !is_stat {
            if mods.iter().flat_map(|m| m.split('.')).any(|t| t.starts_with("U4x16P64TO8")) {
                w = w.max(2);
            } else if has_mod_tok("MT1616") {
                w = w.saturating_mul(2);
            }
        }
        Some((w.clamp(1, u8::MAX as u32) as u8, is_stat))
    } else {
        None
    };
    let utcmma_bare_ur_w: Option<u8> = if matches!(root, "UTCHMMA" | "UTCIMMA" | "UTCQMMA" | "UTCOMMA") {
        Some(if has_mod_tok("2CTA") {
            8
        } else if has_mod_tok("WS") {
            2
        } else {
            4
        })
    } else {
        None
    };
    // tcgen05 MMA (`sass_rw_rules._utcmma_scaled`): the block-scaled forms' trailing `tmem[URn]`, the last printed
    // operand that names a register, reads the pair URn, URn+1 (`UTCOMMA.4X ..., idesc[UR13], tmem[UR42], UPT`).
    let utcmma_pair_op = if matches!(root, "UTCHMMA" | "UTCIMMA" | "UTCQMMA" | "UTCOMMA") {
        v.operands
            .iter()
            .enumerate()
            .rev()
            .find(|&(oi, o)| {
                op_rendered[oi]
                    && (matches!(o.kind.as_str(), "R" | "UR")
                        || o.sub_operands
                            .iter()
                            .any(|s| matches!(s.kind.as_str(), "R" | "UR") && sub_operand_emits(s, ic)))
            })
            .filter(|(_, o)| o.kind.starts_with("tmem["))
            .map(|(oi, _)| oi)
    } else {
        None
    };
    let mut has_cond_op_always_false = false;
    // An annotation-free SYNCS or USYNCS operand takes its role from Python's text rules (`syncs_fallback_roles`).
    let syncs_info = matches!(v.base_name.as_str(), "SYNCS" | "USYNCS").then(|| {
        let family = mods.first().and_then(|m| m.split('.').next()).unwrap_or("");
        syncs_fallback_roles(
            &v.operands,
            &op_rendered,
            ic,
            v.base_name == "USYNCS",
            family,
            has_mod_tok("PRIMARY"),
        )
    });
    // Python's rule tier answers a rule root's row whatever its variant's corpus rows, so a form the rule does not
    // cover is a guess in an attested variant too (sm_120a's `QSPC.E.S P0, RZ, [R24.64+UR6+0x18]`).
    if syncs_info.as_ref().is_some_and(|&(_, g)| g)
        || rule_root_guessed(v.base_name.as_str(), &mods, &v.operands, &op_rendered, ic)
    {
        flags |= InstFlags::RW_RULE_GUESSED;
    }
    let syncs_roles = syncs_info.map(|(roles, _)| roles);

    // 3. Extract register cells and typed ports from each operand using schema + rw_annotations + semantics.
    for (op_i, op) in v.operands.iter().enumerate() {
        let rendered = op_rendered[op_i];
        let mut slot = rw_slots.get(op_i).copied().unwrap_or(RwSlot {
            role: infer_fallback_role(op_i, &v.operands, &v.base_name, syncs_roles.as_deref()),
            width: if op.constant_text.is_some() { 0 } else { 1 },
        });
        // Never allow incomplete `rw_annotations` (`role == "none"`) to drop a live register operand.
        if slot.role == RwRole::None
            && op.constant_text.is_none()
            && matches!(op.kind.as_str(), "R" | "UR" | "P" | "UP")
            && !op.windows.is_empty()
        {
            slot.role = infer_fallback_role(op_i, &v.operands, &v.base_name, syncs_roles.as_deref());
        }
        if tex_override && rendered && !op.windows.is_empty() {
            match op.kind.as_str() {
                "R" => {
                    slot = if tex_r_ord < 2 {
                        RwSlot {
                            role: RwRole::ReadWrite,
                            width: 2,
                        }
                    } else {
                        RwSlot {
                            role: RwRole::Read,
                            width: 4,
                        }
                    };
                    tex_r_ord = tex_r_ord.saturating_add(1);
                }
                "UR" => {
                    slot = RwSlot {
                        role: RwRole::Read,
                        width: 2,
                    };
                }
                "P" => {
                    slot = RwSlot {
                        role: RwRole::ReadWrite,
                        width: 1,
                    };
                }
                _ => {}
            }
        }
        let width = slot.width.max(1);

        if let Some(ref bt) = op.branch_target {
            if rendered && (root != "WARPSYNC" || has_mod_tok("COLLECTIVE")) {
                branch_target = Some(extract_branch_offset(bt, ic));
            }
        }
        if rendered && root == "JMP" && op.kind == "I" && !op.windows.is_empty() && op.imm_signed == Some(false) {
            let (raw_v, _len) = field_value(&op.windows, ic);
            jump_abs_target = Some((raw_v as u64).saturating_mul(op.imm_scale.max(1) as u64));
        }
        if rendered && root == "CALL" && matches!(op.kind.as_str(), "R" | "UR") {
            flags |= InstFlags::CALL_HAS_REG_TARGET;
        }

        if !rendered {
            // Note: sentinel dests like `PT` / `RZ` do not render if elided or are zero sinks.
            continue;
        }
        if op
            .constant_text
            .as_deref()
            .is_some_and(|s| s.contains("x2") || s.contains("x4"))
            || op
                .mod_group
                .as_ref()
                .is_some_and(|mg| eval_op_mod_contains(mg, ic, "x2") || eval_op_mod_contains(mg, ic, "x4"))
            // A branch target prints as its absolute address, never the raw displacement, and that address is
            // checked once the target is known (below), as Python's text sees it.
            || (matches!(op.kind.as_str(), "I" | "II" | "a[I]" | "tmem[I]" | "[I]")
                && op.branch_target.is_none()
                && !op.windows.is_empty()
                && {
                    let (rv_raw, rl) = field_value(&op.windows, ic);
                    let rv = apply_value_offset(rv_raw, rl, op.value_offset);
                    let eff_signed = op
                        .imm_signed_bit
                        .map(|(b, sv)| (bit_field(ic, b as u32, 1) as u8) == sv)
                        .or(op.imm_signed);
                    imm_hex_starts_with_2_or_4(rv, rl, eff_signed, op.imm_scale, false)
                })
        {
            flags |= InstFlags::TEXT_HAS_X2_X4;
        }

        // Sub-operands composite: memory address `[R2 + 0x10]`, `desc[UR4][R2.64]`, `a[...]`, `tmem[...]`, etc.
        // Only explicit `Write` yields a Def; `ReadWrite` stays `Use` to match Python `sass_rw`.
        if !op.sub_operands.is_empty() {
            let op_in_desc_mode = if let Some(ref conds) = op.desc_mode_when {
                conds_hold(conds, ic)
            } else if let Some((bit, dv)) = op.desc_mode_bit {
                bit_field(ic, bit as u32, 1) as u8 == dv
            } else {
                op.kind.starts_with("desc[")
                    || op.kind.starts_with("gdesc[")
                    || op.kind.starts_with("idesc[")
            };
            let is_mem_wrapper = is_mem_op
                || op.kind.starts_with('[')
                || op.kind.starts_with("a[")
                || op.kind.starts_with("tmem[")
                || op.kind.starts_with("desc[")
                || op.kind.starts_with("gdesc[")
                || op.kind.starts_with("idesc[")
                || op.kind == "RURI"
                || op.kind == "RI";
            let ak = if slot.role == RwRole::Write {
                AccessKind::Def
            } else {
                AccessKind::Use
            };
            if op.kind.starts_with("gdesc[") {
                gmma_after_gdesc = true;
            }
            let cur_src = src_ord;
            if ak == AccessKind::Use {
                src_ord = src_ord.saturating_add(1);
            }
            let mut sub_src_word = 0u8;
            let has_64_r_addr = op.sub_operands.iter().any(|sub| {
                sub_operand_emits(sub, ic)
                    && sub.kind == "R"
                    && (sub.is_64_const
                        || op.kind.contains(".64")
                        || sub
                            .mod_group
                            .as_ref()
                            .is_some_and(|mg| eval_sub_mod_is_64(mg, ic)))
            });
            if is_mem_wrapper {
                // An `ur_addr` offset prints only where it is read (`[R2.64+UR4]` names the field's register). A
                // non-descriptor `ur_bank` emits whether or not it prints, so that form keeps the pair: one
                // register more than Python's text reads, the sound direction.
                let names_ur_offset = op.sub_operands.iter().any(|sub| {
                    sub.kind == "UR" && sub.role.as_deref() == Some("ur_addr") && sub_operand_emits(sub, ic)
                });
                if mem_addr_ord == global_addr_ord && has_64_r_addr && !op_in_desc_mode && !names_ur_offset {
                    hidden_desc_op = Some(cur_src);
                }
                mem_addr_ord = mem_addr_ord.saturating_add(1);
            }
            for sub in &op.sub_operands {
                if !sub_operand_emits(sub, ic) {
                    continue;
                }
                if sub
                    .mod_group
                    .as_ref()
                    .is_some_and(|mg| eval_op_mod_contains(mg, ic, "x2") || eval_op_mod_contains(mg, ic, "x4"))
                    || (matches!(sub.kind.as_str(), "I" | "II") && !sub.windows.is_empty() && {
                        let (rv_raw, rl) = field_value(&sub.windows, ic);
                        let rv = apply_value_offset(rv_raw, rl, sub.value_offset);
                        let sub_signed = if sub.kind == "I" && sub.signed_short {
                            Some(true)
                        } else {
                            sub.imm_signed
                        };
                        imm_hex_starts_with_2_or_4(rv, rl, sub_signed, sub.imm_scale, true)
                    })
                {
                    flags |= InstFlags::TEXT_HAS_X2_X4;
                }
                if !matches!(sub.kind.as_str(), "R" | "UR" | "P" | "UP") {
                    continue;
                }
                let (raw_v, len) = field_value(&sub.windows, ic);
                let val = apply_value_offset(raw_v, len, sub.value_offset) as u8;
                let sentinel = width_mask(len) as u8;
                if sub.kind == "R" && val == sentinel && op_i == 1 {
                    addr_base_is_rz = true;
                }
                let is_desc = sub.role.as_deref() == Some("r_desc")
                    || (sub.kind == "UR"
                        && op_in_desc_mode
                        && sub.role.as_deref() == Some("ur_bank"));
                let global_e_r = is_mem_wrapper
                    && has_e_mod
                    && !is_desc
                    && !(root == "LDGSTS" && op_i == 0)
                    && sub.role.as_deref() != Some("r_off");
                let sub_is_64 = sub.kind == "R"
                    && (sub.is_64_const
                        || op.kind.contains(".64")
                        || global_e_r
                        || sub
                            .mod_group
                            .as_ref()
                            .is_some_and(|mg| eval_sub_mod_is_64(mg, ic)));
                // A global address's UR offset is a pair under `.E` or beside a `.64` base (`sass_rw_rules._gaddr_w`).
                let ur_addr_64 = sub.kind == "UR"
                    && is_mem_wrapper
                    && (has_e_mod || has_64_r_addr)
                    && !(root == "LDGSTS" && op_i == 0)
                    && (sub.role.as_deref() == Some("ur_addr")
                        || (!op_in_desc_mode && sub.role.as_deref() == Some("ur_bank")));
                let sub_width = if (is_ublkcp || is_ublkred) && sub.kind == "UR" {
                    if is_desc {
                        2
                    } else if ublk_bracket_idx == 0 {
                        if ublk_counted { 4 } else { 2 }
                    } else if ublkcp_gs || is_ublkred {
                        1
                    } else {
                        2
                    }
                } else if is_ublkpf && sub.kind == "UR" {
                    2
                } else if let Some(extra) = utma_extra.filter(|_| sub.kind == "UR") {
                    if is_desc {
                        2
                    } else if op.kind == "UR" || op.kind.starts_with('[') {
                        if utma_first_bracket {
                            utma_ncoord.saturating_add(extra)
                        } else {
                            utma_addr_w
                        }
                    } else {
                        utma_bare_w
                    }
                } else if root == "LDGSTS" && op_i == 0 && sub.kind == "UR" {
                    if has_any_desc_op { 3 } else { 2 }
                } else if gmma_w.is_some() && op.kind.starts_with("gdesc[") && sub.kind == "UR" {
                    // A warpgroup MMA's gdesc[URn] holds the A and B descriptor pairs, URn to URn+3
                    // (`sass_rw_rules._gmma`).
                    4
                } else if is_desc
                    || sub_is_64
                    || ur_addr_64
                    // A constant load's plain `[URn]` address (`sass_rw_rules._ldcu`), whose kind is often URI.
                    || (matches!(root, "LDCU" | "ULDC")
                        && sub.kind == "UR"
                        && (op.kind.starts_with('[') || op.kind == "URI"))
                    // An indexed constant bank's handle, `cx[URn]`, on every root (`sass_rw_rules.regs_in`).
                    || (op.kind.starts_with("cx[")
                        && op.sub_operands.iter().find(|s| s.kind == "UR").is_some_and(|handle| std::ptr::eq(handle, sub)))
                    || (utcmma_pair_op == Some(op_i) && sub.kind == "UR")
                    || ((op.kind.starts_with("gdesc[") || op.kind.starts_with("desc[")) && sub.kind == "UR")
                {
                    2
                } else {
                    1
                };
                let mut af = AccessFlags::empty();
                let is_async_cell = (sub.kind == "R" && is_r_async_reader)
                    || (sub.kind == "UR" && is_ur_async_reader);
                if is_mem_wrapper {
                    af |= if is_desc {
                        AccessFlags::DESCRIPTOR
                    } else {
                        AccessFlags::ADDRESS
                    };
                }
                if ak == AccessKind::Use && is_async_cell {
                    af |= AccessFlags::ASYNC_READ;
                }
                if ak == AccessKind::Def && is_sb {
                    af |= AccessFlags::SCOREBOARD_COVERABLE;
                    if is_async_sb {
                        af |= AccessFlags::ASYNC_WRITE;
                    }
                }
                push_cell_span(
                    &mut accesses,
                    &sub.kind,
                    val,
                    sentinel,
                    sub_width,
                    |w| {
                        if ak == AccessKind::Def {
                            PortId::Dst {
                                op: op_i as u8,
                                word: sub_src_word + w,
                            }
                        } else if is_desc {
                            PortId::Desc {
                                op: cur_src,
                                word: w,
                            }
                        } else if is_mem_wrapper {
                            PortId::Addr {
                                op: cur_src,
                                word: w,
                            }
                        } else {
                            PortId::Src {
                                op: cur_src,
                                word: sub_src_word + w,
                            }
                        }
                    },
                    ak,
                    af,
                    None,
                    false,
                );
                sub_src_word = sub_src_word.saturating_add(sub_width);
            }
            if utma_extra.is_some() && (op.kind == "UR" || op.kind.starts_with('[')) {
                utma_first_bracket = false;
            }
            if (is_ublkcp || is_ublkpf || is_ublkred) && !op_in_desc_mode && (op.kind == "UR" || op.kind.starts_with('[')) {
                ublk_bracket_idx = ublk_bracket_idx.saturating_add(1);
            }
            continue;
        }

        if (!matches!(op.kind.as_str(), "R" | "UR" | "P" | "UP" | "B") && op.value_table.is_empty())
            || op.windows.is_empty()
        {
            if slot.role != RwRole::Write && (src_ord > 0 || !matches!(op.kind.as_str(), "P" | "UP")) {
                src_ord = src_ord.saturating_add(1);
            }
            continue;
        }

        let (raw_v, len) = field_value(&op.windows, ic);
        let cnot_set = op.cnot_bit.is_some_and(|b| bit_field(ic, b as u32, 1) != 0);
        if !op.value_table.is_empty() {
            // A register table holding an `Invalid` entry is malformed, so a key it omits proves no zero register
            // either: the miss is refused as the `Invalid` entry is, rather than dropping the access (item 33).
            let vt_entry = lookup_value_table(&op.value_table, raw_v as u16).or_else(|| {
                (matches!(op.kind.as_str(), "R" | "UR" | "P" | "UP" | "B")
                    && op
                        .value_table
                        .iter()
                        .any(|&(_, e)| matches!(e, crate::compiler::ValueTableEntry::Invalid)))
                .then_some(crate::compiler::ValueTableEntry::Invalid)
            });
            match vt_entry {
                Some(crate::compiler::ValueTableEntry::Cell { cell, .. }) => {
                    let eff_kind = cell_kind_str(cell);
                    let eff_reg_idx = cell_index(cell);
                    if eff_kind == "B" {
                        if matches!(v.base_name.as_str(), "BSSY" | "BSYNC" | "BREAK") {
                            conv_bar = Some(eff_reg_idx);
                        } else {
                            if matches!(slot.role, RwRole::Read | RwRole::ReadWrite) {
                                let s_idx = src_ord;
                                src_ord = src_ord.saturating_add(1);
                                accesses.push(Access {
                                    cell,
                                    port: PortId::Src { op: s_idx, word: 0 },
                                    kind: AccessKind::Use,
                                    flags: AccessFlags::empty(),
                                    reuse_slot: None,
                                    reuse_flagged: false,
                                });
                            }
                            if matches!(slot.role, RwRole::Write | RwRole::ReadWrite) {
                                let d_idx = dst_ord;
                                dst_ord = dst_ord.saturating_add(1);
                                accesses.push(Access {
                                    cell,
                                    port: PortId::Dst { op: d_idx, word: 0 },
                                    kind: AccessKind::Def,
                                    flags: AccessFlags::empty(),
                                    reuse_slot: None,
                                    reuse_flagged: false,
                                });
                            }
                        }
                        continue;
                    }
                    // Fall through with explicit cell kind & index by binding via vt_hit below.
                }
                Some(crate::compiler::ValueTableEntry::PredConst { negated }) => {
                    if slot.role != RwRole::Write && (negated ^ cnot_set) {
                        has_cond_op_always_false = true;
                    }
                    if slot.role != RwRole::Write
                        && (src_ord > 0 || !matches!(op.kind.as_str(), "P" | "UP"))
                    {
                        src_ord = src_ord.saturating_add(1);
                    }
                    continue;
                }
                Some(crate::compiler::ValueTableEntry::ZeroReg) | None => {
                    // Zero reg or unmapped default key (`RZ`, `URZ`, or omitted `PT=0`): never sets COND_OP_ALWAYS_FALSE.
                    if slot.role != RwRole::Write
                        && (src_ord > 0 || !matches!(op.kind.as_str(), "P" | "UP"))
                    {
                        src_ord = src_ord.saturating_add(1);
                    }
                    continue;
                }
                Some(crate::compiler::ValueTableEntry::Invalid) => {
                    return Err(DecodeError::InvalidValueTableCell {
                        idx,
                        variant_key: v.variant_key.clone(),
                        operand: op_i as u8,
                        raw_v: raw_v as u16,
                    });
                }
            }
        }
        let vt_hit = (!op.value_table.is_empty())
            .then(|| lookup_value_table(&op.value_table, raw_v as u16))
            .flatten();
        let val = apply_value_offset(raw_v, len, op.value_offset) as u8;
        let sentinel = width_mask(len) as u8;
        let is_4bit_pred = matches!(op.kind.as_str(), "P" | "UP") && len == 4;
        let (eff_kind, eff_reg_idx): (&str, u8) = match vt_hit {
            Some(crate::compiler::ValueTableEntry::Cell { cell, .. }) => {
                (cell_kind_str(cell), cell_index(cell))
            }
            _ => (op.kind.as_str(), if is_4bit_pred { val & 0x7 } else { val }),
        };
        let packed_neg = vt_hit.is_none() && is_4bit_pred && op.cnot_bit.is_none() && (val & 0x8) != 0;
        if matches!(eff_kind, "P" | "UP")
            && eff_reg_idx == 7
            && slot.role != RwRole::Write
            && (cnot_set || packed_neg)
        {
            has_cond_op_always_false = true;
        }
        if eff_kind == "B" {
            if let Some(cell) = CellId::bar(eff_reg_idx) {
                if matches!(v.base_name.as_str(), "BSSY" | "BSYNC" | "BREAK") {
                    conv_bar = Some(eff_reg_idx);
                } else {
                    if matches!(slot.role, RwRole::Read | RwRole::ReadWrite) {
                        let s_idx = src_ord;
                        src_ord = src_ord.saturating_add(1);
                        accesses.push(Access {
                            cell,
                            port: PortId::Src { op: s_idx, word: 0 },
                            kind: AccessKind::Use,
                            flags: AccessFlags::empty(),
                            reuse_slot: None,
                            reuse_flagged: false,
                        });
                    }
                    if matches!(slot.role, RwRole::Write | RwRole::ReadWrite) {
                        let d_idx = dst_ord;
                        dst_ord = dst_ord.saturating_add(1);
                        accesses.push(Access {
                            cell,
                            port: PortId::Dst { op: d_idx, word: 0 },
                            kind: AccessKind::Def,
                            flags: AccessFlags::empty(),
                            reuse_slot: None,
                            reuse_flagged: false,
                        });
                    }
                }
            }
            continue;
        }

        if op_i == 0 && eff_kind == "R" && val == sentinel {
            dst_is_rz = true;
        }

        // Special operand width resolution (`IMAD.WIDE`/`.HI`, `.64`, `MMA`, `GMMA`, `FFMA2`, `LDG.256`/`128`/`64`, `RET`/`CALL`/`JMP`).
        let mma_ord_here = if mma_widths.is_some() && eff_kind == "R" {
            let o = mma_bare_ord;
            mma_bare_ord = mma_bare_ord.saturating_add(1);
            Some(o as usize)
        } else {
            None
        };
        let (rslot, rflagged) = reuse_slot_of(op, v, ic);
        let ublk_top_w = if is_ublkcp && eff_kind == "UR" && !ublk_size_seen {
            ublk_size_seen = true;
            Some(if ublkcp_mcast32 { 2u8 } else { 1u8 })
        } else {
            None
        };
        let op_has_f32x2 = is_paired_f32
            && op
                .mod_group
                .as_ref()
                .is_some_and(|mg| eval_op_mod_contains(mg, ic, "F32x2"));

        let mut emit_dir = |ak: AccessKind,
                        d_idx: u8,
                        s_idx: u8,
                        accesses: &mut Vec<Access>| {
            let mut af = AccessFlags::empty();
            if matches!(eff_kind, "P" | "UP") && ak == AccessKind::Use {
                af |= AccessFlags::PRED_DATA;
                let pred_neg = match vt_hit {
                    Some(crate::compiler::ValueTableEntry::Cell { negated_pred, .. }) => {
                        negated_pred ^ cnot_set
                    }
                    _ => cnot_set || packed_neg,
                };
                if pred_neg {
                    af |= AccessFlags::PRED_NEGATED;
                }
            }
            let is_async_cell = (eff_kind == "R" && is_r_async_reader)
                || (eff_kind == "UR" && is_ur_async_reader);
            if ak == AccessKind::Use && is_async_cell {
                af |= AccessFlags::ASYNC_READ;
            }
            let is_gmma_acc_c = gmma_w.is_some()
                && eff_kind == "R"
                && ak == AccessKind::Use
                && ((gmma_has_gdesc && gmma_after_gdesc && !gmma_c_seen)
                    || (!gmma_has_gdesc
                        && !gmma_c_seen
                        && accesses.iter().any(|a| {
                            a.kind == AccessKind::Def && a.cell == CellId::Reg(eff_reg_idx)
                        })));
            if ak == AccessKind::Use
                && eff_kind == "R"
                && op_i >= 1
                && gmma_w.is_some()
                && !is_gmma_acc_c
            {
                af |= AccessFlags::WGMMA_ASYNC_READ;
            }
            if ak == AccessKind::Def && is_sb {
                af |= AccessFlags::SCOREBOARD_COVERABLE;
                if is_async_sb {
                    af |= AccessFlags::ASYNC_WRITE;
                }
            }
            let is_reg_op = matches!(eff_kind, "R" | "UR");
            let effective_w = if is_reg_op && is_wide_imad {
                if (ak == AccessKind::Def && op_i == 0)
                    || (ak == AccessKind::Use && Some(op_i) == imad_rc_op_i)
                {
                    2
                } else {
                    1
                }
            } else if is_reg_op && is_hi_imad {
                if ak == AccessKind::Use && Some(op_i) == imad_rc_op_i {
                    2
                } else {
                    1
                }
            } else if is_reg_op && is_paired_f32 {
                if ak == AccessKind::Def || op_has_f32x2 {
                    width.max(2)
                } else {
                    1
                }
            } else if is_reg_op && (is_64_alu_data || is_fp64_alu || (is_match_64 && ak == AccessKind::Use)) {
                width.max(2)
            } else if is_reg_op && is_indirect_64_tgt && ak == AccessKind::Use {
                width.max(2)
            } else if let Some((dw, aw)) = gmma_w.filter(|_| eff_kind == "R") {
                if ak == AccessKind::Def {
                    dw
                } else if is_gmma_acc_c {
                    gmma_c_seen = true;
                    dw
                } else if gmma_last_bare_reg_op == Some(op_i) {
                    1
                } else {
                    aw
                }
            } else if let (Some(mw), Some(mo)) = (mma_widths, mma_ord_here) {
                if slot.width <= 1 {
                    width.max(mw.get(mo).copied().unwrap_or(1))
                } else {
                    width
                }
            } else if let Some((dw0, dw1)) = load256_widths {
                if is_reg_op && ak == AccessKind::Def {
                    let ord = load256_dst_ord;
                    load256_dst_ord = load256_dst_ord.saturating_add(1);
                    if ord == 0 { dw0 } else if ord == 1 { dw1 } else { 4 }
                } else {
                    width
                }
            } else if let Some(uw) = ublk_top_w {
                uw
            } else if utma_extra.is_some() && eff_kind == "UR" {
                utma_bare_w
            } else if let Some(uw) = utcmma_bare_ur_w.filter(|_| eff_kind == "UR") {
                width.max(uw)
            } else if let Some((soi, sw)) = sttm_data_w.filter(|_| eff_kind == "R" && ak == AccessKind::Use) {
                if op_i == soi { width.max(sw) } else { width }
            } else if let Some((lw, is_stat)) = ldsm_cfg.filter(|_| eff_kind == "R" && ak == AccessKind::Def) {
                let ord = ldsm_dst_ord;
                ldsm_dst_ord = ldsm_dst_ord.saturating_add(1);
                if is_stat {
                    if ord == 1 { width.max(lw) } else { width }
                } else if ord == 0 {
                    width.max(lw)
                } else {
                    width
                }
            } else if is_reg_op && matches!(root, "SYNCS" | "USYNCS") {
                if ak == AccessKind::Def && has_mod_tok("TRANS64") {
                    width.max(2)
                } else if has_mod_tok("64")
                    || has_mod_tok("F64")
                    || has_mod_tok("U64")
                    || has_mod_tok("S64")
                {
                    width.max(2)
                } else {
                    width
                }
            } else if is_reg_op && mem_data_w > 1 {
                width.max(mem_data_w)
            } else {
                width
            };
            push_cell_span(
                accesses,
                eff_kind,
                eff_reg_idx,
                sentinel,
                effective_w,
                |w| {
                    if ak == AccessKind::Def {
                        PortId::Dst { op: d_idx, word: w }
                    } else {
                        PortId::Src { op: s_idx, word: w }
                    }
                },
                ak,
                af,
                if ak == AccessKind::Use { rslot } else { None },
                ak == AccessKind::Use && rflagged,
            );
        };

        match slot.role {
            RwRole::Write => {
                let d_idx = dst_ord;
                dst_ord = dst_ord.saturating_add(1);
                emit_dir(AccessKind::Def, d_idx, 0, &mut accesses);
            }
            RwRole::Read => {
                let s_idx = src_ord;
                src_ord = src_ord.saturating_add(1);
                emit_dir(AccessKind::Use, 0, s_idx, &mut accesses);
            }
            RwRole::ReadWrite => {
                let d_idx = dst_ord;
                dst_ord = dst_ord.saturating_add(1);
                let s_idx = src_ord;
                src_ord = src_ord.saturating_add(1);
                emit_dir(AccessKind::Use, 0, s_idx, &mut accesses);
                emit_dir(AccessKind::Def, d_idx, 0, &mut accesses);
            }
            RwRole::None => {
                // Only `constant_text` or sentinel placeholders map to None; if an instruction with
                // `P2R`/`R2P`/`UP2UR`/`UR2UP` reaches here, its bank reads/writes are handled next.
            }
        }
    }

    // 4. Predicate-file instructions (`P2R`, `R2P`, `UP2UR`, `UR2UP`) + whole-bank read.
    if let Some(pbank) = sem.pred_bank_ops.get(&v.base_name) {
        let mask_imm = v
            .operands
            .iter()
            .find(|op| op.kind == "I" && !op.windows.is_empty())
            .map(|op| field_value(&op.windows, ic).0 as u8);
        let bit_mask = mask_imm.unwrap_or(0x7F) & 0x7F;
        let is_up = pbank.kind == "UP";
        if pbank.whole_bank {
            // R2P/UR2UP: reads whole bank P0..P6 at issue (excluded from WAR via WHOLE_BANK_READ).
            // `.B0..B3` selects the byte in Rs, not in PR (`analyze_deps.py`).
            for bit in 0..7u8 {
                let cell = if is_up {
                    CellId::UPred(bit)
                } else {
                    CellId::Pred(bit)
                };
                accesses.push(Access {
                    cell,
                    port: PortId::Implicit(58),
                    kind: AccessKind::Use,
                    flags: AccessFlags::WHOLE_BANK_READ | AccessFlags::PRED_DATA,
                    reuse_slot: None,
                    reuse_flagged: false,
                });
            }
        }
        for bit in 0..7u8 {
            if (bit_mask >> bit) & 1 != 0 {
                let cell = if is_up {
                    CellId::UPred(bit)
                } else {
                    CellId::Pred(bit)
                };
                if pbank.read_pred && !pbank.whole_bank {
                    accesses.push(Access {
                        cell,
                        port: PortId::PredMask { bit },
                        kind: AccessKind::Use,
                        flags: AccessFlags::PRED_DATA,
                        reuse_slot: None,
                        reuse_flagged: false,
                    });
                }
                if pbank.write_pred {
                    accesses.push(Access {
                        cell,
                        port: PortId::PredMask { bit },
                        kind: AccessKind::Def,
                        flags: AccessFlags::empty(),
                        reuse_slot: None,
                        reuse_flagged: false,
                    });
                }
            }
        }
    }

    // 5. MMA virtual accumulator token if applicable (`HGMMA`/`QGMMA`/`IGMMA`/`BGMMA`/`UTCHMMA`).
    // Warpgroup MMA (`HGMMA`/`QGMMA`/`IGMMA`/`BGMMA`) is ordered via `WARPGROUP.DEPBAR`, not SB0..SB5 `read_bar`.
    if sem.mma_roots.contains(&v.base_name) && is_async_sb {
        let is_tcgen05 = matches!(
            v.base_name.as_str(),
            "UTCHMMA" | "UTCQMMA" | "UTCIMMA" | "UTCOMMA" | "UTCMMA"
        );
        let acc_tok = if is_tcgen05 {
            CellId::Virtual(VToken::Tmem)
        } else {
            CellId::Virtual(VToken::WgmmaAcc)
        };
        accesses.push(Access {
            cell: acc_tok,
            port: PortId::Implicit(1),
            kind: AccessKind::Def,
            flags: AccessFlags::ASYNC_WRITE | AccessFlags::SCOREBOARD_COVERABLE,
            reuse_slot: None,
            reuse_flagged: false,
        });
        accesses.push(Access {
            cell: acc_tok,
            port: PortId::Implicit(1),
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        });
    } else if v.base_name == "LDTM" {
        accesses.push(Access {
            cell: CellId::Virtual(VToken::Tmem),
            port: PortId::Implicit(1),
            kind: AccessKind::Use,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        });
    } else if v.base_name == "STTM" {
        accesses.push(Access {
            cell: CellId::Virtual(VToken::Tmem),
            port: PortId::Implicit(1),
            kind: AccessKind::Def,
            flags: AccessFlags::empty(),
            reuse_slot: None,
            reuse_flagged: false,
        });
    }

    // 6. `DEPBAR.LE SBk, N` + bare `DEPBAR {mask}` + `WARPGROUP` payload decoding.
    let (mut depbar_sb, mut depbar_threshold, mut depbar_set_mask) = (None, None, 0u8);
    if v.base_name == "DEPBAR" {
        // A `.LE` keeps its list for the token index's combined-form pass (`_le_conflict`), but one whose SB
        // field is 6 or 7 drops it below, so it never passes for a bare DEPBAR that drains the list.
        if let Some(op2) = v.operands.get(2) {
            if op_rendered.get(2).copied().unwrap_or(false)
                && op2.kind == "CONST"
                && !op2.windows.is_empty()
            {
                depbar_set_mask = (field_value(&op2.windows, ic).0 as u8) & 0x3F;
            }
        }
        if has_mod_tok("LE") {
            // op[0] is SBk ([44,3]); op[1] is immediate threshold (`I`) or register threshold (`UR`, e.g. DEPBAR_1D1A).
            if v.operands.len() >= 2
                && op_rendered.first().copied().unwrap_or(false)
                && op_rendered.get(1).copied().unwrap_or(false)
                && !v.operands[0].windows.is_empty()
                && !v.operands[1].windows.is_empty()
            {
                let sb = field_value(&v.operands[0].windows, ic).0 as u8;
                if sb < 6 {
                    depbar_sb = Some(sb);
                    if v.operands[1].kind == "I" {
                        depbar_threshold = Some(field_value(&v.operands[1].windows, ic).0 as u8);
                    }
                }
            }
            if depbar_sb.is_none() {
                depbar_set_mask = 0;
            }
        }
    }

    let mut warpgroup_depbar_threshold = None;
    if v.base_name == "WARPGROUP" {
        if has_mod_tok("WAIT") {
            flags |= InstFlags::IS_WARPGROUP_WAIT;
            warpgroup_depbar_threshold = Some(0);
        } else if has_mod_tok("DEPBAR") && has_mod_tok("LE") {
            flags |= InstFlags::IS_WARPGROUP_WAIT;
            let th = if v.operands.len() >= 2
                && op_rendered.get(1).copied().unwrap_or(false)
                && !v.operands[1].windows.is_empty()
            {
                field_value(&v.operands[1].windows, ic).0 as u8
            } else {
                0
            };
            warpgroup_depbar_threshold = Some(th);
        }
    }

    if v.base_name == "LDS" && dst_is_rz && addr_base_is_rz {
        flags |= InstFlags::IS_LDS_RZ_RZ;
    }

    if root == "LDC"
        && accesses.iter().any(|a| {
            a.kind == AccessKind::Use
                && !a.port.is_guard()
                && matches!(a.cell, CellId::Reg(_) | CellId::UReg(_))
        })
    {
        is_sb = true;
        for acc in &mut accesses {
            if acc.kind == AccessKind::Use && !acc.port.is_guard() && matches!(acc.cell, CellId::Reg(_)) {
                acc.flags |= AccessFlags::ASYNC_READ;
            }
        }
    }
    // Policy-named variable/async ops (`sass_sched/barrier_rules.py:565-600`):
    // - `BMOV` with GPR/UReg destination writes asynchronously via `write_bar`; R->B reads asynchronously via `read_bar`
    // - `BAR.SYNC Rn` reads `Rn` asynchronously via `read_bar`
    // - `UTCATOMSWS` non-`FIND_AND_SET` release reads its operand asynchronously via `read_bar`
    if root == "BMOV" {
        let has_reg_dest = accesses
            .iter()
            .any(|a| a.kind == AccessKind::Def && matches!(a.cell, CellId::Reg(_) | CellId::UReg(_)));
        if has_reg_dest {
            is_sb = true;
        } else {
            for acc in &mut accesses {
                if acc.kind == AccessKind::Use
                    && !acc.port.is_guard()
                    && matches!(acc.cell, CellId::Reg(_))
                {
                    acc.flags |= AccessFlags::ASYNC_READ;
                }
            }
        }
    } else if root == "BAR" {
        for acc in &mut accesses {
            if acc.kind == AccessKind::Use
                && !acc.port.is_guard()
                && matches!(acc.cell, CellId::Reg(_))
            {
                acc.flags |= AccessFlags::ASYNC_READ;
            }
        }
    } else if root == "UTCATOMSWS" && !has_mod_tok("FIND_AND_SET") {
        for acc in &mut accesses {
            if acc.kind == AccessKind::Use
                && !acc.port.is_guard()
                && matches!(acc.cell, CellId::Reg(_) | CellId::UReg(_))
            {
                acc.flags |= AccessFlags::ASYNC_READ;
            }
        }
    }
    const S5_ROOTS: [&str; 14] = [
        "UTMALDG",
        "UTMASTG",
        "UTMACCTL",
        "UTMACMDFLUSH",
        "UTMAREDG",
        "UBLKCP",
        "UBLKRED",
        "STAS",
        "UTCHMMA",
        "UTCQMMA",
        "UTCOMMA",
        "UTCIMMA",
        "UTCBAR",
        "UTCCP",
    ];
    let has_any_dest = accesses.iter().any(|a| a.kind == AccessKind::Def);
    if S5_ROOTS.contains(&root) || (matches!(root, "SYNCS" | "USYNCS") && has_mod_tok("EXCH")) {
        flags |= InstFlags::S5_READB_REQUIRED;
    }
    if matches!(root, "HGMMA" | "QGMMA" | "IGMMA" | "BGMMA") && bit_field(ic, 84, 3) == 0 {
        flags |= InstFlags::WGMMA_COMMITS_GROUP;
    }

    let mut mbar_addr = None;
    if v.base_name == "UTCBAR" {
        mbar_addr = v.operands.iter().enumerate().find_map(|(oi, op)| {
            if !op_rendered.get(oi).copied().unwrap_or(false) {
                return None;
            }
            if let Some(sub) = op.sub_operands.iter().find(|s| s.role.as_deref() == Some("ur_addr") && !s.windows.is_empty()) {
                let (raw_v, len) = field_value(&sub.windows, ic);
                let val = apply_value_offset(raw_v, len, sub.value_offset) as u8;
                let sentinel = width_mask(len) as u8;
                return Some(MbarAddr { r: None, ur: (val < sentinel).then_some(val), imm: 0 });
            }
            if op.kind == "UR" && !op.windows.is_empty() {
                let (raw_v, len) = field_value(&op.windows, ic);
                let val = apply_value_offset(raw_v, len, op.value_offset) as u8;
                let sentinel = width_mask(len) as u8;
                return Some(MbarAddr { r: None, ur: (val < sentinel).then_some(val), imm: 0 });
            }
            None
        });
    } else if matches!(root, "SYNCS" | "USYNCS") && has_mod_tok("PHASECHK") {
        mbar_addr = v.operands.iter().enumerate().find_map(|(oi, op)| {
            if !op_rendered.get(oi).copied().unwrap_or(false)
                || !matches!(op.kind.as_str(), "RURI" | "URI" | "RI")
            {
                return None;
            }
            let mut r_opt = None;
            let mut ur_opt = None;
            let mut imm = 0i32;
            let mut saw = false;
            for sub in &op.sub_operands {
                if sub.windows.is_empty() {
                    continue;
                }
                match sub.role.as_deref() {
                    Some("r_addr") => {
                        let (raw_v, len) = field_value(&sub.windows, ic);
                        let val = apply_value_offset(raw_v, len, sub.value_offset) as u8;
                        let sentinel = width_mask(len) as u8;
                        r_opt = (val < sentinel).then_some(val);
                        saw = true;
                    }
                    Some("ur_addr") => {
                        let (raw_v, len) = field_value(&sub.windows, ic);
                        let val = apply_value_offset(raw_v, len, sub.value_offset) as u8;
                        let sentinel = width_mask(len) as u8;
                        ur_opt = (val < sentinel).then_some(val);
                        saw = true;
                    }
                    Some("imm") => {
                        let (raw_v, len) = field_value(&sub.windows, ic);
                        imm = if sub.imm_signed == Some(true) {
                            sign_extend(raw_v, len) as i32
                        } else {
                            raw_v as i32
                        };
                    }
                    _ => {}
                }
            }
            saw.then_some(MbarAddr { r: r_opt, ur: ur_opt, imm })
        });
    }

    let mut ur_affine = None;
    if v.base_name == "UMOV"
        && v.operands.len() >= 2
        && op_rendered.first().copied().unwrap_or(false)
        && op_rendered.get(1).copied().unwrap_or(false)
        && v.operands[0].kind == "UR"
        && v.operands[1].kind == "UR"
        && !v.operands[0].windows.is_empty()
        && !v.operands[1].windows.is_empty()
    {
        let (d_raw, d_len) = field_value(&v.operands[0].windows, ic);
        let d_val = apply_value_offset(d_raw, d_len, v.operands[0].value_offset) as u8;
        let d_sent = width_mask(d_len) as u8;
        let (s_raw, s_len) = field_value(&v.operands[1].windows, ic);
        let s_val = apply_value_offset(s_raw, s_len, v.operands[1].value_offset) as u8;
        let s_sent = width_mask(s_len) as u8;
        if d_val < d_sent && s_val < s_sent {
            ur_affine = Some((d_val, s_val, 0));
        }
    } else if v.base_name == "UIADD3"
        && !has_mod_tok("X")
        && bit_field(ic, 72, 1) == 0
        && bit_field(ic, 75, 1) == 0
        && v.operands.len() >= 6
        && op_rendered.first().copied().unwrap_or(false)
        && v.operands[0].kind == "UR"
        && v.operands[3].kind == "UR"
        && v.operands[4].kind == "I"
        && v.operands[5].kind == "UR"
        && !v.operands[0].windows.is_empty()
        && !v.operands[3].windows.is_empty()
        && !v.operands[4].windows.is_empty()
        && !v.operands[5].windows.is_empty()
    {
        let (d_raw, d_len) = field_value(&v.operands[0].windows, ic);
        let d_val = apply_value_offset(d_raw, d_len, v.operands[0].value_offset) as u8;
        let d_sent = width_mask(d_len) as u8;
        let (a_raw, a_len) = field_value(&v.operands[3].windows, ic);
        let a_val = apply_value_offset(a_raw, a_len, v.operands[3].value_offset) as u8;
        let a_sent = width_mask(a_len) as u8;
        let (i_raw, i_len) = field_value(&v.operands[4].windows, ic);
        let imm = if v.operands[4].imm_signed == Some(true) {
            sign_extend(i_raw, i_len) as i32
        } else {
            i_raw as i32
        };
        let (c_raw, c_len) = field_value(&v.operands[5].windows, ic);
        let c_val = apply_value_offset(c_raw, c_len, v.operands[5].value_offset) as u8;
        let c_sent = width_mask(c_len) as u8;
        if d_val < d_sent {
            if a_val < a_sent && c_val == c_sent {
                ur_affine = Some((d_val, a_val, imm));
            } else if a_val == a_sent && c_val < c_sent {
                ur_affine = Some((d_val, c_val, imm));
            }
        }
    }

    // `MOV Rd, imm` printing exactly those two operands, as `barrier_flow._MOVLIT_RE` reads a CALL's baked return
    // address. An immediate that prints negative (a signed field with its top bit set) is no `0x...` literal there.
    let mut mov_literal = None;
    if v.base_name == "MOV"
        && op_rendered.iter().filter(|&&r| r).count() == 2
        && op_rendered.first().copied().unwrap_or(false)
        && op_rendered.get(1).copied().unwrap_or(false)
        && v.operands[0].kind == "R"
        && v.operands[1].kind == "I"
        && !v.operands[0].windows.is_empty()
        && !v.operands[1].windows.is_empty()
        && v.operands[1].imm_scale == 1
    {
        let (d_raw, d_len) = field_value(&v.operands[0].windows, ic);
        let d_val = apply_value_offset(d_raw, d_len, v.operands[0].value_offset);
        let (i_raw, i_len) = field_value(&v.operands[1].windows, ic);
        let imm = apply_value_offset(i_raw, i_len, v.operands[1].value_offset);
        let signed = v.operands[1]
            .imm_signed_bit
            .map(|(b, sv)| (bit_field(ic, b as u32, 1) as u8) == sv)
            .or(v.operands[1].imm_signed)
            .unwrap_or(i_len >= 16);
        let negative = signed && i_len > 0 && (imm >> (i_len - 1)) & 1 != 0;
        if d_val < width_mask(d_len) && i_len <= 32 && !negative {
            mov_literal = Some((d_val as u8, imm as u32));
        }
    }
    let carrier_move = carrier_move_of(v, &op_rendered, &mods, &accesses, ic);
    if zeroes_a_register(v, &full_sig, &op_rendered, &accesses, ic) {
        flags |= InstFlags::IMAD_MOV_ZERO;
    }

    // sm_80/86/87/89: a 64-bit global address naming no uniform register reads the descriptor pair its word holds and
    // nvdisasm never prints, which regflow.program.name_hidden_desc spells `desc[URk]` for Python's scheduler. A word
    // that prints a descriptor reads it above, and a register already read is not read twice.
    if let (Some(op), Some(base)) = (hidden_desc_op, hidden_desc_base(arch, root, ic)) {
        if !has_any_desc_op {
            let mut hidden = Vec::with_capacity(2);
            push_cell_span(
                &mut hidden,
                "UR",
                base,
                63,
                2,
                |w| PortId::Desc { op, word: w },
                AccessKind::Use,
                AccessFlags::DESCRIPTOR,
                None,
                false,
            );
            for acc in hidden {
                if !accesses.iter().any(|a| a.kind == AccessKind::Use && a.cell == acc.cell) {
                    accesses.push(acc);
                }
            }
        }
    }

    let mut syncs_init_addr = None;
    if root == "LDGDEPBAR"
        || (root == "FENCE"
            && has_mod_tok("VIEW")
            && has_mod_tok("ASYNC")
            && (has_mod_tok("S") || has_mod_tok("T")))
    {
        flags |= InstFlags::S6_TOKEN_PRODUCER;
    } else if matches!(root, "SYNCS" | "USYNCS") && !has_any_dest {
        // Dest-less SYNCS (e.g. EXCH/CCTL/BAR) is a barrier/token op, not a register producer.
        is_sb = false;
        if has_mod_tok("EXCH") || has_mod_tok("CCTL") {
            flags |= InstFlags::S6_TOKEN_PRODUCER | InstFlags::DESTLESS_SYNCS_TOKEN;
        }
        if has_mod_tok("EXCH") {
            syncs_init_addr = v.operands.iter().enumerate().find_map(|(oi, op)| {
                if !op_rendered.get(oi).copied().unwrap_or(false) || op.kind != "URI" {
                    return None;
                }
                let mut ur_opt = None;
                let mut saw_ur = false;
                let mut imm = 0i32;
                for sub in &op.sub_operands {
                    if sub.role.as_deref() == Some("ur_addr") && !sub.windows.is_empty() {
                        let (raw_v, len) = field_value(&sub.windows, ic);
                        let val = apply_value_offset(raw_v, len, sub.value_offset) as u8;
                        let sentinel = width_mask(len) as u8;
                        ur_opt = (val < sentinel).then_some(val);
                        saw_ur = true;
                    } else if sub.role.as_deref() == Some("imm") && !sub.windows.is_empty() {
                        let (raw_v, len) = field_value(&sub.windows, ic);
                        imm = if sub.imm_signed == Some(true) {
                            sign_extend(raw_v, len) as i32
                        } else {
                            raw_v as i32
                        };
                    }
                }
                saw_ur.then_some((ur_opt, imm))
            });
        }
    }

    if is_tex_family {
        widen_to_pair_neighbours(&mut accesses);
    }

    if is_sb {
        for acc in &mut accesses {
            if acc.kind == AccessKind::Def {
                acc.flags |= AccessFlags::SCOREBOARD_COVERABLE;
            }
        }
    }

    let latency_class = if is_async_sb {
        LatencyClass::AsyncScoreboard
    } else if is_sb {
        LatencyClass::Scoreboard
    } else if is_barrier_only || (matches!(root, "SYNCS" | "USYNCS") && !has_any_dest) {
        LatencyClass::BarrierOnly
    } else {
        LatencyClass::Fixed
    };

    if accesses
        .iter()
        .any(|a| a.kind == AccessKind::Def && matches!(a.cell, CellId::UPred(_)))
    {
        flags |= InstFlags::WRITES_UNIFORM_PRED;
    }

    let mut flow = sem
        .flow_map
        .get(&v.base_name)
        .copied()
        .unwrap_or(FlowKind::Fallthrough);
    // Only a transfer's condition operand decides whether it transfers (Python's `never_transfers` reads it for
    // BRA, JMP, BRX, JMX, CALL and RET; EXIT and KILL fall through). BSSY, BSYNC, WARPSYNC and ENDCOLLECTIVE
    // keep their flow under `!PT`, so an unpaired or unresolved one is still refused.
    let transfer = matches!(
        flow,
        FlowKind::Branch { .. } | FlowKind::IndirectBranch | FlowKind::Call | FlowKind::Ret | FlowKind::Exit | FlowKind::Trap
    );
    // No R/W annotation gives a BMOV's barrier operand a role, so the barriers it re-arms are no access the timing
    // walks read: `conv_bar` and the flag carry them to the BSYNC pairing alone (sass-cfg's `bmov_clobbered_bars`).
    if v.base_name == "BMOV" {
        match bmov_rearm(v, ic, &op_rendered, has_mod_tok("CLEAR")) {
            BmovRearm::Nothing => {}
            BmovRearm::One(bar) => conv_bar = Some(bar),
            BmovRearm::Every => flags |= InstFlags::BMOV_REARMS_EVERY_BAR,
        }
    }
    // The reference reads a BSSY's label only from `BSSY Bn, 0x..` (barrier_flow.py `BSSY_RE`), so a BSSY that
    // prints its predicate operand before the barrier (`BSSY !P1, B0, 0x..`; a plain `PT` is not printed), or
    // anything else, pairs with nothing there, the fail-closed reading KNOWN_DEFECTS documents. The schemas give the
    // barrier operand kind CONST (sm_100a's BSSY_0945: P, CONST, I), so a first printed operand of another kind flags.
    if v.base_name == "BSSY" {
        let first_printed = v.operands.iter().zip(&op_rendered).find(|&(_, &r)| r).map(|(op, _)| op.kind.as_str());
        if !matches!(first_printed, Some("CONST" | "B")) {
            flags |= InstFlags::BSSY_LABEL_UNREAD;
        }
    }
    // The printed target is in the text even when the branch never transfers (`BRA !PT, 0x40`), so read it before
    // a never-taken transfer drops it below.
    if let Some(off) = branch_target {
        let tgt = (addr as i128) + (off as i128);
        if tgt >= 0 && hex_starts_with_2_or_4(tgt as u128) {
            flags |= InstFlags::TEXT_HAS_X2_X4;
        }
    }
    if let Some(jabs) = jump_abs_target {
        if hex_starts_with_2_or_4(jabs as u128) {
            flags |= InstFlags::TEXT_HAS_X2_X4;
        }
    }
    if has_cond_op_always_false && transfer {
        flags |= InstFlags::COND_OP_ALWAYS_FALSE;
        flow = FlowKind::Fallthrough;
        branch_target = None;
        jump_abs_target = None;
        conv_bar = None;
        flags.remove(InstFlags::CALL_HAS_REG_TARGET);
    }
    let has_pred_cond = accesses.iter().any(|a| {
        a.kind == AccessKind::Use && matches!(a.cell, CellId::Pred(_) | CellId::UPred(_))
    });
    let branch_cond = !matches!(guard, Guard::Always)
        || has_pred_cond
        || has_mod_tok("DIV")
        || has_mod_tok("CONV");
    if matches!(flow, FlowKind::Branch { .. } | FlowKind::IndirectBranch) && branch_cond {
        flags |= InstFlags::BRANCH_CONDITIONAL;
    }
    if matches!(flow, FlowKind::Branch { .. }) {
        flow = FlowKind::Branch {
            conditional: branch_cond,
        };
    }

    Ok(TypedInst {
        idx,
        addr,
        raw: ic,
        variant_id: v.id,
        variant_key: v.variant_key.clone(),
        mnemonic: v.base_name.clone(),
        full_sig,
        sig_key,
        pipe: v.base_pipe,
        latency_class,
        cover_pipe,
        read_cover_queue,
        guard,
        ctrl,
        flow,
        branch_target,
        jump_abs_target,
        conv_bar,
        depbar_sb,
        depbar_threshold,
        depbar_set_mask,
        warpgroup_depbar_threshold,
        syncs_init_addr,
        mbar_addr,
        ur_affine,
        mov_literal,
        carrier_move,
        flags,
        rendered_ops_mask,
        accesses,
    })
}

/// A real register operand's number, or None for its sentinel (`RZ`) or an operand with no field.
fn register_value(op: &CompiledOperand, ic: u128) -> Option<u8> {
    if op.kind != "R" || op.windows.is_empty() {
        return None;
    }
    let (raw, len) = field_value(&op.windows, ic);
    let val = apply_value_offset(raw, len, op.value_offset);
    (val < width_mask(len)).then_some(val as u8)
}

/// `IMAD.MOV.U32 Rd, RZ, RZ, 0x0` printed exactly, as `barrier_flow._ZERO_RE` reads the zero of a return pc's high
/// half in a helper that only traps (sass-cfg's trap-helper rule).
fn zeroes_a_register(v: &CompiledVariant, full_sig: &str, op_rendered: &[bool], accesses: &[Access], ic: u128) -> bool {
    if full_sig != "IMAD.MOV.U32" {
        return false;
    }
    let printed: Vec<&CompiledOperand> =
        v.operands.iter().zip(op_rendered).filter(|&(_, &r)| r).map(|(op, _)| op).collect();
    let reuse = accesses.iter().any(|a| a.reuse_flagged) || printed.iter().any(|op| reuse_slot_of(op, v, ic).1);
    let plain = !reuse && !printed.iter().any(|op| op.op_flags.iter().any(|f| flag_prints(f, ic)));
    let is_rz = |op: &CompiledOperand| op.kind == "R" && !op.windows.is_empty() && register_value(op, ic).is_none();
    if printed.len() != 4 || !plain || register_value(printed[0], ic).is_none() || !is_rz(printed[1]) || !is_rz(printed[2]) {
        return false;
    }
    let imm = printed[3];
    if imm.kind != "I" || imm.windows.is_empty() || imm.imm_scale != 1 {
        return false;
    }
    let (raw, len) = field_value(&imm.windows, ic);
    apply_value_offset(raw, len, imm.value_offset) == 0
}

/// The register copy or local-stack access a row makes, as the reference's `ReturnProof` reads its text
/// (`barrier_flow._COPY_RE` and `local_access`):
/// - `MOV Rd, Rs`, printing exactly those two operands, and `IMAD.MOV Rd, RZ, RZ, Rs`, printing exactly those four,
///   copy Rs to Rd when Rd and Rs are real registers and no operand prints a flag (`-Rs`, `~Rs`) or `.reuse`
///   (`RZ.reuse` included).
/// - `STL [R1+off], Rs` and `LDL Rd, [R1+off]` move `width` bytes (`64` 8, `128` 16, `U8`/`S8` 1, `U16`/`S16` 2, else
///   4) at the non-negative offset `off`. Another address (`[R1+URn+off]`, a negative offset, a base other than R1)
///   has no offset, and a row printing `.reuse` is one the reference's pattern does not read: any offset, 16 bytes,
///   no register.
fn carrier_move_of(
    v: &CompiledVariant,
    op_rendered: &[bool],
    mods: &[String],
    accesses: &[Access],
    ic: u128,
) -> Option<CarrierMove> {
    let printed: Vec<&CompiledOperand> =
        v.operands.iter().zip(op_rendered).filter(|&(_, &r)| r).map(|(op, _)| op).collect();
    // a `.reuse` on RZ prints too, though RZ makes no access to carry the flag
    let reuse = accesses.iter().any(|a| a.reuse_flagged) || printed.iter().any(|op| reuse_slot_of(op, v, ic).1);
    // `-R4`, `~R4` or `|R4|` is no copy, and neither is a printed `.reuse`
    let plain = !reuse && !printed.iter().any(|op| op.op_flags.iter().any(|f| flag_prints(f, ic)));
    let is_rz = |op: &CompiledOperand| op.kind == "R" && !op.windows.is_empty() && register_value(op, ic).is_none();
    let has_mod = |tok: &str| mods.iter().any(|m| m.split('.').any(|t| t == tok));
    match v.base_name.as_str() {
        "MOV" => {
            if printed.len() != 2 || !plain {
                return None;
            }
            let (dst, src) = (register_value(printed[0], ic)?, register_value(printed[1], ic)?);
            Some(CarrierMove::Copy { dst, src })
        }
        "IMAD" if has_mod("MOV") => {
            if printed.len() != 4 || !plain || !is_rz(printed[1]) || !is_rz(printed[2]) {
                return None;
            }
            let (dst, src) = (register_value(printed[0], ic)?, register_value(printed[3], ic)?);
            Some(CarrierMove::Copy { dst, src })
        }
        "STL" | "LDL" => {
            let store = v.base_name == "STL";
            if reuse {
                return Some(CarrierMove::Local { store, off: None, width: 16, reg: None });
            }
            let mut width = 4u8;
            for tok in mods.iter().flat_map(|m| m.split('.')) {
                width = match tok {
                    "64" => 8,
                    "128" => 16,
                    "U8" | "S8" => 1,
                    "U16" | "S16" => 2,
                    _ => width,
                };
            }
            let reg = printed.iter().find(|op| op.kind == "R").and_then(|op| register_value(op, ic));
            let off = printed.iter().find(|op| op.kind == "RI").and_then(|op| {
                let mut base = None;
                let mut imm: i64 = 0;
                for sub in op.sub_operands.iter().filter(|s| !s.windows.is_empty() && sub_operand_emits(s, ic)) {
                    let (raw, len) = field_value(&sub.windows, ic);
                    match sub.role.as_deref() {
                        Some("r_addr") => base = Some(apply_value_offset(raw, len, sub.value_offset)),
                        Some("imm") if sub.imm_scale == 1 => {
                            imm = if sub.imm_signed == Some(true) { sign_extend(raw, len) as i64 } else { raw as i64 };
                        }
                        _ => return None,
                    }
                }
                (base == Some(1) && (0..=u32::MAX as i64).contains(&imm)).then_some(imm as u32)
            });
            Some(CarrierMove::Local { store, off, width, reg })
        }
        _ => None,
    }
}

/// The fallback roles of an annotation-free SYNCS or USYNCS, and whether `_usyncs` fell into `_unknown_default`,
/// from Python's text rules (`sass_rw_rules._syncs` and `_usyncs`). Each printed operand is classed by what it
/// prints: `p` a predicate, `r` a register, `m` a bracketed address, `c` a constant bank (`c[..]` / `cx[..]`), and `?`
/// anything else.
fn syncs_fallback_roles(
    operands: &[CompiledOperand],
    rendered: &[bool],
    ic: u128,
    is_usyncs: bool,
    family: &str,
    is_primary: bool,
) -> (Vec<RwRole>, bool) {
    use crate::compiler::ValueTableEntry;
    let class = |op: &CompiledOperand| -> u8 {
        let hit = if op.windows.is_empty() {
            None
        } else {
            lookup_value_table(&op.value_table, field_value(&op.windows, ic).0 as u16)
        };
        let printed_kind = match hit {
            Some(ValueTableEntry::Cell { cell, .. }) => cell_kind_str(cell),
            Some(ValueTableEntry::PredConst { .. }) => "P",
            // `RZ` or `URZ` in a register table; in a predicate table, the empty string, which is neither.
            Some(ValueTableEntry::ZeroReg) if matches!(op.kind.as_str(), "P" | "UP") => "",
            Some(ValueTableEntry::ZeroReg) if op.kind == "CONST" => "UR",
            Some(ValueTableEntry::Invalid) => "",
            _ => op.kind.as_str(),
        };
        if printed_kind.starts_with("c[")
            || printed_kind.starts_with("cx[")
            || op.constant_text
                .as_deref()
                .is_some_and(|t| t.starts_with("c[") || t.starts_with("cx["))
        {
            return b'c';
        }
        match printed_kind {
            "P" | "UP" => b'p',
            "R" | "UR" => b'r',
            "RURI" | "URI" | "RI" => b'm',
            k if k.starts_with('[') => b'm',
            _ => b'?',
        }
    };
    let printed: Vec<(usize, u8)> = operands
        .iter()
        .enumerate()
        .filter(|&(i, _)| rendered.get(i) == Some(&true))
        .map(|(i, op)| (i, class(op)))
        .collect();
    let mut roles = vec![RwRole::Read; operands.len()];
    if is_usyncs {
        let attested: &[&str] = match family {
            "EXCH" => &["rmr"],
            "CAS" => &["rmrr"],
            "LD" => &["rm"],
            "CCTL" => &["m"],
            "ARRIVE" => &["rmr", "mrr"],
            "PHASECHK" => &["pmr", "ppcmr"],
            _ => &[],
        };
        let shape: String = printed.iter().map(|&(_, c)| c as char).collect();
        if !attested.contains(&shape.as_str()) {
            for &(i, _) in printed.iter().take_while(|&&(_, c)| matches!(c, b'p' | b'r')) {
                roles[i] = RwRole::ReadWrite;
            }
            return (roles, true);
        }
    }
    let npred = if is_primary { 2 } else { 1 };
    let lead_preds = printed.iter().take(npred).take_while(|&&(_, c)| c == b'p').count();
    for &(i, _) in &printed[..lead_preds] {
        roles[i] = RwRole::Write;
    }
    if let Some(&(i, b'r')) = printed.get(lead_preds) {
        roles[i] = RwRole::Write;
    }
    (roles, false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpTokClass {
    RealR,
    ZeroR,
    RealUr,
    ZeroUr,
    RealP { neg: bool },
    ConstP { neg: bool },
    RealUp { neg: bool },
    ConstUp { neg: bool },
    Bar,
    Imm,
    Gsb0,
    UrBrkNoImmValid,
    RBrkSimpleValid,
    UrBrkOptImmValid,
    Other,
}

fn classify_op_token(root: &str, op: &CompiledOperand, ic: u128) -> OpTokClass {
    use crate::compiler::ValueTableEntry;
    if !op.sub_operands.is_empty() {
        let has_ur = op
            .sub_operands
            .iter()
            .any(|s| s.role.as_deref() == Some("ur_addr") && sub_operand_emits(s, ic));
        let has_r = op
            .sub_operands
            .iter()
            .any(|s| s.role.as_deref() == Some("r_addr") && sub_operand_emits(s, ic));
        let has_imm = op
            .sub_operands
            .iter()
            .any(|s| s.role.as_deref() == Some("imm") && sub_operand_emits(s, ic));
        let is_64 = op.kind.contains(".64")
            || op.sub_operands.iter().any(|s| {
                sub_operand_emits(s, ic)
                    && (s.is_64_const || s.mod_group.as_ref().is_some_and(|mg| eval_sub_mod_is_64(mg, ic)))
            });
        // `UGETNEXTWORKID` has two 8-bit `UR` sub-operands (`255` = `???255` Invalid), valid when neither is sentinel.
        let ur_valid = op
            .sub_operands
            .iter()
            .filter(|s| s.role.as_deref() == Some("ur_addr") && sub_operand_emits(s, ic))
            .all(|s| {
                let (rv, len) = field_value(&s.windows, ic);
                let val = apply_value_offset(rv, len, s.value_offset) as u8;
                let sentinel = width_mask(len) as u8;
                // Only `255` in an 8-bit UR table prints `???255`; `63` prints `URZ`.
                !(len == 8 && val == sentinel && op.kind == "UR")
            });
        if op.kind == "UR" && has_ur && !has_r && !has_imm {
            return if ur_valid {
                OpTokClass::UrBrkNoImmValid
            } else {
                OpTokClass::Other
            };
        }
        if op.kind == "RI" && has_r && !has_ur && !is_64 {
            return OpTokClass::RBrkSimpleValid;
        }
        if matches!(op.kind.as_str(), "URI" | "UR") && has_ur && !has_r {
            return if ur_valid {
                OpTokClass::UrBrkOptImmValid
            } else {
                OpTokClass::Other
            };
        }
        return OpTokClass::Other;
    }

    let cnot = op.cnot_bit.is_some_and(|b| bit_field(ic, b as u32, 1) != 0);
    // The reference's WARPGROUP rule reads the printed `gsb0`, which a CONST table holding no register keeps only as
    // a name (sm_90a WARPGROUP_09C5's `{"0":"gsb0","1":"???1",...}`).
    if op.kind == "CONST"
        && !op.windows.is_empty()
        && const_name(op, field_value(&op.windows, ic).0 as u16) == Some("gsb0")
    {
        return OpTokClass::Gsb0;
    }
    if !op.windows.is_empty() && !op.value_table.is_empty() {
        let raw_v = field_value(&op.windows, ic).0 as u16;
        match lookup_value_table(&op.value_table, raw_v) {
            Some(ValueTableEntry::Cell { cell, negated_pred }) => {
                return match cell {
                    CellId::Reg(_) => OpTokClass::RealR,
                    CellId::UReg(_) => OpTokClass::RealUr,
                    CellId::Pred(_) => OpTokClass::RealP { neg: negated_pred ^ cnot },
                    CellId::UPred(_) => OpTokClass::RealUp { neg: negated_pred ^ cnot },
                    CellId::Bar(_) => OpTokClass::Bar,
                    CellId::Virtual(_) => OpTokClass::Other,
                };
            }
            Some(ValueTableEntry::PredConst { negated }) => {
                let neg = negated ^ cnot;
                return if op.kind == "UP" {
                    OpTokClass::ConstUp { neg }
                } else {
                    OpTokClass::ConstP { neg }
                };
            }
            Some(ValueTableEntry::ZeroReg) => {
                return if op.kind == "UR" {
                    OpTokClass::ZeroUr
                } else if op.kind == "R" {
                    OpTokClass::ZeroR
                } else if root == "USYNCS" {
                    OpTokClass::ZeroUr
                } else {
                    OpTokClass::Other
                };
            }
            Some(ValueTableEntry::Invalid) => return OpTokClass::Other,
            None => {
                if root == "WARPGROUP" && op.kind == "CONST" && raw_v == 0 {
                    return OpTokClass::Gsb0;
                }
            }
        }
    }

    if let Some(ref ct) = op.constant_text {
        let (neg, body) = match ct.strip_prefix('!') {
            Some(b) => (true, b),
            None => (false, ct.as_str()),
        };
        if body == "PT" {
            return OpTokClass::ConstP { neg: neg ^ cnot };
        }
        if body == "UPT" {
            return OpTokClass::ConstUp { neg: neg ^ cnot };
        }
        if body == "URZ" {
            return OpTokClass::ZeroUr;
        }
        if body == "RZ" {
            return OpTokClass::ZeroR;
        }
        if body == "gsb0" {
            return OpTokClass::Gsb0;
        }
        return OpTokClass::Other;
    }

    if op.windows.is_empty() {
        return OpTokClass::Other;
    }
    let (raw_v, len) = field_value(&op.windows, ic);
    let val = apply_value_offset(raw_v, len, op.value_offset) as u8;
    let sentinel = width_mask(len) as u8;
    let is_4bit_pred = matches!(op.kind.as_str(), "P" | "UP") && len == 4;
    let packed_neg = is_4bit_pred && op.cnot_bit.is_none() && (val & 0x8) != 0;
    let reg_idx = if is_4bit_pred { val & 0x7 } else { val };
    match op.kind.as_str() {
        "R" => {
            if val == sentinel {
                OpTokClass::ZeroR
            } else {
                OpTokClass::RealR
            }
        }
        "UR" => {
            if val == sentinel || CellId::ureg(val).is_none() {
                if val == sentinel {
                    OpTokClass::ZeroUr
                } else {
                    OpTokClass::Other
                }
            } else {
                OpTokClass::RealUr
            }
        }
        "P" => {
            let neg = cnot || packed_neg;
            if reg_idx == 7 {
                OpTokClass::ConstP { neg }
            } else {
                OpTokClass::RealP { neg }
            }
        }
        "UP" => {
            let neg = cnot || packed_neg;
            if reg_idx == 7 {
                OpTokClass::ConstUp { neg }
            } else {
                OpTokClass::RealUp { neg }
            }
        }
        "I" | "II" | "FI" | "F" => OpTokClass::Imm,
        _ => OpTokClass::Other,
    }
}

/// True when an instruction of one of the 11 fail-closed analytic rule roots in `sass_rw_rules.py` misses every
/// attested form in its rule and falls through to `_unknown_default`, whatever corpus rows its variant has.
fn rule_root_guessed(
    root: &str,
    mods: &[String],
    operands: &[CompiledOperand],
    rendered: &[bool],
    ic: u128,
) -> bool {
    let mod_toks: Vec<&str> = mods.iter().flat_map(|m| m.split('.')).filter(|m| !m.is_empty()).collect();
    let toks: Vec<OpTokClass> = operands
        .iter()
        .enumerate()
        .filter(|&(i, _)| rendered.get(i) == Some(&true))
        .map(|(_, op)| classify_op_token(root, op, ic))
        .collect();
    match root {
        "ELECT" => {
            !(mod_toks.is_empty()
                && toks.len() == 3
                && toks[0] == OpTokClass::RealP { neg: false }
                && matches!(toks[1], OpTokClass::RealUr | OpTokClass::ZeroUr)
                && toks[2] == OpTokClass::ConstP { neg: false })
        }
        "USETMAXREG" => {
            !((toks.len() == 1 && toks[0] == OpTokClass::Imm)
                || (toks.len() == 2 && toks[0] == OpTokClass::RealUp { neg: false } && toks[1] == OpTokClass::Imm))
        }
        "UGETNEXTWORKID" => {
            !(mod_toks.iter().all(|&m| matches!(m, "BROADCAST" | "SELFCAST"))
                && toks.len() == 2
                && toks[0] == OpTokClass::UrBrkNoImmValid
                && toks[1] == OpTokClass::UrBrkNoImmValid)
        }
        "LEPC" => {
            !(mod_toks.is_empty()
                && toks.len() == 2
                && matches!(toks[0], OpTokClass::RealR | OpTokClass::ZeroR)
                && toks[1] == OpTokClass::Imm)
        }
        "QSPC" => {
            !(toks.len() == 3
                && matches!(mod_toks.as_slice(), ["E"] | ["E", "S" | "D" | "G" | "L"])
                && toks[0] == OpTokClass::RealP { neg: false }
                && toks[1] == OpTokClass::ZeroR
                && toks[2] == OpTokClass::RBrkSimpleValid)
        }
        "B2R" => {
            !(mod_toks == ["RESULT"]
                && ((toks.len() == 2 && toks[0] == OpTokClass::ZeroR && toks[1] == OpTokClass::RealP { neg: false })
                    || (toks.len() == 1 && matches!(toks[0], OpTokClass::RealR | OpTokClass::ZeroR))))
        }
        "WARPGROUP" => {
            !((mod_toks == ["ARRIVE"] && toks.is_empty())
                || (mod_toks == ["DEPBAR", "LE"]
                    && toks.len() == 2
                    && toks[0] == OpTokClass::Gsb0
                    && toks[1] == OpTokClass::Imm))
        }
        "BMOV" => {
            !(toks.len() == 2
                && mod_toks.contains(&"32")
                && mod_toks.iter().all(|&m| matches!(m, "32" | "CLEAR"))
                && ((toks[0] == OpTokClass::Bar && matches!(toks[1], OpTokClass::RealR | OpTokClass::ZeroR))
                    || (matches!(toks[0], OpTokClass::RealR | OpTokClass::ZeroR) && toks[1] == OpTokClass::Bar)))
        }
        "BSYNC" => {
            !(mod_toks.iter().all(|&m| matches!(m, "RECONVERGENT" | "RELIABLE"))
                && (1..=2).contains(&toks.len())
                && *toks.last().unwrap() == OpTokClass::Bar
                && (toks.len() == 1 || matches!(toks[0], OpTokClass::RealP { .. } | OpTokClass::ConstP { .. })))
        }
        "UVIRTCOUNT" => {
            !(toks.len() == 1 && matches!(toks[0], OpTokClass::Imm | OpTokClass::RealUr | OpTokClass::ZeroUr))
        }
        "USTGR" => {
            const USTGR_MODS: &[&str] = &[
                "E", "NA", "EFL2", "ELL2", "U8", "S8", "U16", "S16", "64", "STRONG", "MMIO", "GPU", "SYS",
            ];
            !(toks.len() == 2
                && mod_toks.contains(&"E")
                && mod_toks.iter().all(|m| USTGR_MODS.contains(m))
                && toks[0] == OpTokClass::UrBrkOptImmValid
                && matches!(toks[1], OpTokClass::RealUr | OpTokClass::ZeroUr))
        }
        _ => false,
    }
}

fn eval_op_mod_has_scalar_f32(mg: &CompiledModGroup, ic: u128) -> bool {
    if let Some(ref ew) = mg.emit_when {
        if !conds_hold(ew, ic) {
            return false;
        }
    }
    let val = field_value(&mg.windows, ic).0 as u64;
    mg.values
        .iter()
        .any(|(k, s)| *k == val && (s == "F32" || s.split('.').any(|t| t == "F32")))
}

/// Whether a rendered operand of the instruction is a bare CONST field whose compiled table names nothing for its
/// value. The compiler keeps only register cells of such a table, so a named special value (`PPPPPPPP`) and a `???`
/// placeholder look alike. A rule root can use a tier's form only when the operand is known.
pub fn has_bare_const_operand(schema: &CompiledSchema, inst: &TypedInst) -> bool {
    let Some(v) = schema.variants.get(inst.variant_id as usize) else {
        return false;
    };
    let ic = inst.raw;
    v.operands.iter().any(|op| {
        operand_renders_compiled(op, ic)
            && op.kind == "CONST"
            && op.sub_operands.is_empty()
            && op.constant_text.is_none()
            && (op.windows.is_empty()
                || lookup_value_table(&op.value_table, field_value(&op.windows, ic).0 as u16).is_none())
    })
}

/// The form the reference's synth tier answers for a decoded instruction, `opc|shape|ntoks|posset`: the
/// `sass_rw.rw_key(opc, ops, len(operand_reg_tokens(ops)))` key and the positions of its real
/// register tokens, `op.sub` in order and comma-joined, which `sass_rw.classify` looks the key's spec up by. `op` counts
/// the rendered operands and `sub` the register tokens (`sass_rw_rules.REG_RE`, RZ and PT included) before this one
/// in its operand. None when a token cannot be placed: a register sub-operand renders but has no field, or an operand
/// prints both real and zero registers. A bare CONST operand gets `O`, as the reference's `operand_shape`
/// gives a named special value (`PPPPPPPP`, `SR_*`); where the schema does not name the value the text may differ,
/// which `has_bare_const_operand` tells.
pub fn rw_synth_form_for_inst(schema: &CompiledSchema, inst: &TypedInst) -> Option<String> {
    use crate::compiler::ValueTableEntry;
    let v = schema.variants.get(inst.variant_id as usize)?;
    let ic = inst.raw;
    let paired_f32 = matches!(v.base_name.as_str(), "FFMA2" | "FADD2" | "FMUL2");
    let mut shape = String::with_capacity(v.operands.len());
    let mut ntoks = 0usize;
    let mut posset: Vec<String> = Vec::new();
    let mut op_i = 0usize;

    for op in &v.operands {
        if !operand_renders_compiled(op, ic) {
            continue;
        }
        let i = op_i;
        op_i += 1;
        let has_addr_sub = op
            .sub_operands
            .iter()
            .any(|s| matches!(s.role.as_deref(), Some("r_addr" | "ur_addr")));
        let mut ch = if op.kind.starts_with("desc[") || op.kind.starts_with("gdesc[") {
            'D'
        } else if op.kind.starts_with("tmem[") || op.kind.starts_with("idesc[") {
            'T'
        } else if op.kind.starts_with('[')
            || matches!(op.kind.as_str(), "RI" | "RUR" | "RURI" | "URI")
            || (has_addr_sub && !op.kind.starts_with("a["))
        {
            'M'
        } else if !op.value_table.is_empty() && !op.windows.is_empty() {
            let raw_v = field_value(&op.windows, ic).0 as u16;
            match lookup_value_table(&op.value_table, raw_v) {
                Some(ValueTableEntry::Cell { cell, .. }) => match cell_kind_str(cell) {
                    "P" => 'P',
                    "UP" => 'V',
                    "UR" => 'U',
                    "R" => 'R',
                    _ => 'O',
                },
                Some(ValueTableEntry::PredConst { .. }) => {
                    if op.kind == "UP" { 'V' } else { 'P' }
                }
                Some(ValueTableEntry::ZeroReg) => match op.kind.as_str() {
                    "UR" => 'U',
                    "R" => 'R',
                    "CONST" if v.base_name == "USYNCS" => 'U',
                    _ => 'R',
                },
                Some(ValueTableEntry::Invalid) => 'O',
                None => match op.kind.as_str() {
                    "UP" => 'V',
                    "P" => 'P',
                    "UR" => 'U',
                    "R" => 'R',
                    "I" | "II" | "FI" | "F" => 'I',
                    _ => 'O',
                },
            }
        } else if let Some(ref ct) = op.constant_text {
            let body = ct.strip_prefix('!').unwrap_or(ct.as_str());
            if body == "PT" || (body.starts_with('P') && body[1..].bytes().all(|b| b.is_ascii_digit()) && body.len() > 1) {
                'P'
            } else if body == "UPT" || (body.starts_with("UP") && body[2..].bytes().all(|b| b.is_ascii_digit()) && body.len() > 2) {
                'V'
            } else if body == "URZ" || (body.starts_with("UR") && body[2..].bytes().all(|b| b.is_ascii_digit()) && body.len() > 2) {
                'U'
            } else if body == "RZ" || (body.starts_with('R') && body[1..].bytes().all(|b| b.is_ascii_digit()) && body.len() > 1) {
                'R'
            } else {
                'O'
            }
        } else {
            match op.kind.as_str() {
                "UP" => 'V',
                "P" => 'P',
                "UR" => 'U',
                "R" => 'R',
                "I" | "II" | "FI" | "F" => 'I',
                _ => 'O',
            }
        };
        if paired_f32
            && matches!(ch, 'R' | 'U')
            && op.mod_group.as_ref().is_some_and(|mg| eval_op_mod_has_scalar_f32(mg, ic))
        {
            ch = ch.to_ascii_lowercase();
        }
        shape.push(ch);

        if !op.sub_operands.is_empty() {
            // Each register sub-operand that renders prints one token, RZ and PT included. The sub-operands are not
            // listed in text order (`desc[UR4][R2.64]` lists R2 first), so a token's place is sure when every token
            // of the operand is real or none is, or in an address, which prints its register before its uniform
            // register (`[RZ.U32+UR4]` puts UR4 at `.1`). A 64-bit zero base prints `???255.64`, no token at
            // all, so it places nothing either. Any other mix places no token and the form is not answered.
            let (mut emitted, mut real_subs) = (0usize, 0usize);
            let mut addr_real: [Option<bool>; 2] = [None, None]; // r_addr, then ur_addr: whether each prints real
            let mut addr_only = ch == 'M';
            for sub in &op.sub_operands {
                if !sub_operand_emits(sub, ic) || !matches!(sub.kind.as_str(), "R" | "UR" | "P" | "UP") {
                    continue;
                }
                if sub.windows.is_empty() {
                    return None;
                }
                emitted += 1;
                let (raw_v, len) = field_value(&sub.windows, ic);
                let val = apply_value_offset(raw_v, len, sub.value_offset) as u8;
                let sentinel = width_mask(len) as u8;
                let idx = if matches!(sub.kind.as_str(), "P" | "UP") && len == 4 {
                    val & 0x7
                } else {
                    val
                };
                let real = match sub.kind.as_str() {
                    "R" => val != sentinel && CellId::reg(idx).is_some(),
                    "UR" => val != sentinel && CellId::ureg(idx).is_some(),
                    "P" => CellId::pred(idx).is_some(),
                    "UP" => CellId::upred(idx).is_some(),
                    _ => false,
                };
                if real {
                    ntoks += 1;
                    real_subs += 1;
                }
                let slot = match sub.role.as_deref() {
                    Some("r_addr") => 0,
                    Some("ur_addr") => 1,
                    _ => 2,
                };
                let zero_64_base = slot == 0
                    && !real
                    && (sub.is_64_const
                        || op.kind.contains(".64")
                        || sub.mod_group.as_ref().is_some_and(|mg| eval_sub_mod_is_64(mg, ic)));
                if slot == 2 || addr_real[slot].is_some() || zero_64_base {
                    addr_only = false;
                } else {
                    addr_real[slot] = Some(real);
                }
            }
            if real_subs == 0 || real_subs == emitted {
                posset.extend((0..real_subs).map(|j| format!("{i}.{j}")));
            } else if addr_only {
                let printed = addr_real.iter().flatten();
                posset.extend(printed.enumerate().filter(|(_, real)| **real).map(|(j, _)| format!("{i}.{j}")));
            } else {
                return None;
            }
        } else if !op.windows.is_empty()
            && (!op.value_table.is_empty() || matches!(op.kind.as_str(), "R" | "UR" | "P" | "UP"))
        {
            let (raw_v, len) = field_value(&op.windows, ic);
            if !op.value_table.is_empty() {
                let real = matches!(
                    lookup_value_table(&op.value_table, raw_v as u16),
                    Some(ValueTableEntry::Cell {
                        cell: CellId::Reg(_) | CellId::UReg(_) | CellId::Pred(_) | CellId::UPred(_),
                        ..
                    })
                );
                if real {
                    ntoks += 1;
                    posset.push(format!("{i}.0"));
                }
            } else {
                let val = apply_value_offset(raw_v, len, op.value_offset) as u8;
                let sentinel = width_mask(len) as u8;
                let idx = if matches!(op.kind.as_str(), "P" | "UP") && len == 4 {
                    val & 0x7
                } else {
                    val
                };
                let real = match op.kind.as_str() {
                    "R" => val != sentinel && CellId::reg(idx).is_some(),
                    "UR" => val != sentinel && CellId::ureg(idx).is_some(),
                    "P" => CellId::pred(idx).is_some(),
                    "UP" => CellId::upred(idx).is_some(),
                    _ => false,
                };
                if real {
                    ntoks += 1;
                    posset.push(format!("{i}.0"));
                }
            }
        } else if let Some(ref ct) = op.constant_text {
            let body = ct.strip_prefix('!').unwrap_or(ct.as_str());
            let real = (body.starts_with("UP") && body.len() > 2 && body[2..].bytes().all(|b| b.is_ascii_digit()))
                || (body.starts_with('P') && body.len() > 1 && body[1..].bytes().all(|b| b.is_ascii_digit()))
                || (body.starts_with("UR") && body.len() > 2 && body[2..].bytes().all(|b| b.is_ascii_digit()))
                || (body.starts_with('R') && body.len() > 1 && body[1..].bytes().all(|b| b.is_ascii_digit()));
            if real {
                ntoks += 1;
                posset.push(format!("{i}.0"));
            }
        }
    }

    // Tokens are pushed in operand order and, within one, in sub order, which is the reference's sorted order.
    Some(format!("{}|{}|{}|{}", inst.full_sig, shape, ntoks, posset.join(",")))
}

fn infer_fallback_role(
    op_i: usize,
    operands: &[CompiledOperand],
    base_name: &str,
    syncs_roles: Option<&[RwRole]>,
) -> RwRole {
    let op = &operands[op_i];
    let kind = op.kind.as_str();
    if matches!(kind, "I" | "II" | "FI" | "F" | "CONST") {
        return RwRole::None;
    }
    if matches!(
        base_name,
        "ST" | "STG"
            | "STL"
            | "STS"
            | "STSM"
            | "STT"
            | "STTM"
            | "STAS"
            | "USTGR"
            | "RED"
            | "REDG"
            | "REDAS"
            | "UREDGR"
            | "BRA"
            | "BRX"
            | "BRXU"
            | "JMP"
            | "JMX"
            | "JMXU"
            | "CALL"
            | "EXIT"
            | "RET"
            | "BAR"
            | "BARRIER"
            | "DEPBAR"
            | "BSYNC"
            | "BSSY"
            | "BREAK"
            | "WARPSYNC"
            | "KILL"
            | "BPT"
            | "ERRBAR"
            | "CGAERRBAR"
            | "MEMBAR"
            | "FENCE"
            | "LDGDEPBAR"
            | "CCTL"
            | "CCTLL"
            | "CCTLT"
            | "PREFETCH"
            | "YIELD"
            | "NANOSLEEP"
            | "ENDCOLLECTIVE"
            | "SETCTAID"
            | "SETLMEMBASE"
            | "ACQBULK"
            | "LDGSTS"
            | "UTMALDG"
            | "UTMAPF"
            | "UTMAL2CCTL"
            | "UTMASTG"
            | "UTMACCTL"
            | "UTMACMDFLUSH"
            | "UTMAREDG"
            | "UBLKCP"
            | "UBLKRED"
            | "UBLKPF"
            | "UBLKL2CCTL"
            | "SUST"
            | "SURED"
            | "UMEMSETS"
            | "UTCBAR"
            | "UTCCP"
            | "UTCHMMA"
            | "UTCQMMA"
            | "UTCOMMA"
            | "UTCIMMA"
    ) {
        return RwRole::Read;
    }
    if let Some(roles) = syncs_roles {
        return roles.get(op_i).copied().unwrap_or(RwRole::Read);
    }
    // A predicate after the first destination that the rules read and write: `_std` reads it and `_fmnmx`,
    // `_hmnmx2` (both of IS_A's) and the synth tables write it (FLO, UFLO), and IPA's guess does both.
    if matches!(kind, "P" | "UP")
        && (op_i == 1 && matches!(base_name, "FLO" | "UFLO" | "FMNMX" | "HMNMX2" | "IPA")
            || op_i == 2 && base_name == "HMNMX2")
    {
        return RwRole::ReadWrite;
    }
    if op_i == 0
        || op.windows.as_slice() == [(16, 8)]
        || (kind == "UR" && op.windows.as_slice() == [(16, 6)])
        // A predicate right after the first destination is a carry-out or compare result, which Python's text rules
        // write (`sass_rw_rules._imad` for IMAD and UIMAD alike, `_iadd3`, the SETPs, `_plop3`).
        || (op_i == 1
            && matches!(kind, "P" | "UP")
            && matches!(
                base_name,
                "ISETP"
                    | "UISETP"
                    | "FSETP"
                    | "DSETP"
                    | "HSETP2"
                    | "IADD"
                    | "IADD3"
                    | "VOTE"
                    | "VOTEU"
                    | "IMAD"
                    | "UIMAD"
                    | "LEA"
                    | "VIADD"
                    | "UIADD3"
                    | "ULEA"
                    | "USHF"
                    | "B2R"
                    | "PLOP3"
                    | "UPLOP3"
                    | "VABSDIFF"
                    | "VABSDIFF4"
            ))
        || (op_i == 2
            && matches!(kind, "P" | "UP")
            && matches!(
                base_name,
                "IADD3" | "UIADD3" | "IADD" | "UIADD" | "IMAD" | "UIMAD" | "LEA" | "ULEA"
            ))
    {
        RwRole::Write
    } else {
        RwRole::Read
    }
}

fn extract_branch_offset(bt: &crate::compiler::CompiledBranchTarget, ic: u128) -> i64 {
    let (raw, len) = field_value(&bt.windows, ic);
    let signed_v = if bt.imm_signed {
        sign_extend(raw, len) as i64
    } else {
        raw as i64
    };
    let bias = match bt.offset_when {
        Some(ref w) if !conds_hold(w, ic) => 0,
        _ => bt.offset,
    };
    signed_v.saturating_mul(bt.scale).saturating_add(bias)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{load_or_compile_schema, EmitMode, RwRole, ValueTableEntry};
    use sass_ir::Arch;
    use std::path::Path;

    #[test]
    fn issue_6071_item7_packed_4bit_and_value_table_negated_pt_on_transfer() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../schemas/sm_100a");
        let mut schema = load_or_compile_schema(Arch::Sm100a, &dir, None).unwrap();
        let sample_text = std::fs::read_to_string(dir.join("samples.json")).unwrap();
        let val: serde_json::Value = serde_json::from_str(&sample_text).unwrap();
        let hex = val["BRA_0947"]["examples"][0]["ic_hex"].as_str().unwrap();
        let base_word = u128::from_str_radix(hex.strip_prefix("0x").unwrap_or(hex), 16).unwrap();

        let vid = schema
            .variants
            .iter()
            .position(|v| v.variant_key == "BRA_0947")
            .unwrap();
        {
            let var = &mut schema.variants[vid];
            var.predicate = None;
            let op = &mut var.operands[0];
            op.kind = "UP".to_string();
            op.cnot_bit = None;
            op.emit_mode = EmitMode::Always;
            op.emit_when = None;
            op.emit_force_when = None;
            op.value_offset = 0;
            op.windows = vec![(87, 4)];
            op.value_table = vec![
                (7, ValueTableEntry::Cell { cell: CellId::UPred(0), negated_pred: false }),
                (8, ValueTableEntry::PredConst { negated: true }),
            ];
            if let Some(slot) = var.rw.operands.get_mut(0) {
                slot.role = RwRole::Read;
            }
            for st_slots in var.rw.states.values_mut() {
                if let Some(slot) = st_slots.get_mut(0) {
                    slot.role = RwRole::Read;
                }
            }
        }

        let cleared = base_word & !(0xFu128 << 87);
        // 1) Value-table `!UPT` (key 8) on transfer must set COND_OP_ALWAYS_FALSE + Fallthrough.
        let vt_false = decode_inst(&schema, 0, 0, cleared | (0x8u128 << 87), false).unwrap();
        assert!(vt_false.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE));
        assert_eq!(vt_false.flow, FlowKind::Fallthrough);
        let vt_true = decode_inst(&schema, 0, 0, cleared | (0x7u128 << 87), false).unwrap();
        assert!(!vt_true.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE));
        assert!(matches!(vt_true.flow, FlowKind::Branch { .. }));

        // 2) Packed 4-bit `P` without `cnot_bit`: 0xF (`!PT`) sets COND_OP_ALWAYS_FALSE, 0x7 (`PT`) does not.
        {
            let op = &mut schema.variants[vid].operands[0];
            op.kind = "P".to_string();
            op.value_table.clear();
        }
        let packed_false = decode_inst(&schema, 0, 0, cleared | (0xFu128 << 87), false).unwrap();
        assert!(packed_false.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE));
        assert_eq!(packed_false.flow, FlowKind::Fallthrough);
        let packed_true = decode_inst(&schema, 0, 0, cleared | (0x7u128 << 87), false).unwrap();
        assert!(!packed_true.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE));
        assert!(matches!(packed_true.flow, FlowKind::Branch { .. }));

        // 3) Write role on 0xF must NOT set COND_OP_ALWAYS_FALSE.
        if let Some(slot) = schema.variants[vid].rw.operands.get_mut(0) {
            slot.role = RwRole::Write;
        }
        for st_slots in schema.variants[vid].rw.states.values_mut() {
            if let Some(slot) = st_slots.get_mut(0) {
                slot.role = RwRole::Write;
            }
        }
        let write_upt = decode_inst(&schema, 0, 0, cleared | (0xFu128 << 87), false).unwrap();
        assert!(!write_upt.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE));
    }

    #[test]
    fn checked_decode_without_legality_table_and_x2_x4_imm_edge_cases() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let sample_path = root.join("schemas/sm_100a/samples.json");
        let sample_text = std::fs::read_to_string(&sample_path).unwrap();
        let val: serde_json::Value = serde_json::from_str(&sample_text).unwrap();
        let mut schema =
            crate::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None)
                .unwrap();

        // 1) imm_signed_bit on real sm_100a sample (e.g. I2F_0906 where bit=74, signed_value=1
        // controls whether 0xE000_0000 is signed -0x2000_0000).
        let (vid, op_idx, base_i2f) = schema
            .variants
            .iter()
            .enumerate()
            .find_map(|(vi, v)| {
                let oi = v.operands.iter().position(|o| {
                    o.imm_signed_bit.is_some()
                        && o.windows.first().is_some_and(|&(_, l)| l >= 32)
                        && o.branch_target.is_none()
                        && o.emit_when.is_none()
                })?;
                let hex = val
                    .get(&v.variant_key)
                    .and_then(|e| e["examples"][0]["ic_hex"].as_str())?;
                let w = u128::from_str_radix(hex.strip_prefix("0x").unwrap_or(hex), 16).ok()?;
                Some((vi, oi, w))
            })
            .expect("expected a real sm_100a sample variant with 32-bit imm_signed_bit");
        {
            let op = &schema.variants[vid].operands[op_idx];
            let (b, sv) = op.imm_signed_bit.unwrap();
            let &(s, l) = op.windows.first().unwrap();
            let mut w = base_i2f;
            for &(ws, wl) in &op.windows {
                w &= !(((1u128 << wl) - 1) << ws);
            }
            let _ = l;
            w |= 0xE000_0000u128 << s;
            let w_signed = if sv == 1 { w | (1u128 << b) } else { w & !(1u128 << b) };
            let w_unsigned = if sv == 1 { w & !(1u128 << b) } else { w | (1u128 << b) };
            let d_signed = decode_inst(&schema, 0, 0, w_signed, false).unwrap();
            assert_eq!(d_signed.variant_key, schema.variants[vid].variant_key);
            assert!(
                d_signed.flags.contains(InstFlags::TEXT_HAS_X2_X4),
                "signed 0xE0000000 (-0x20000000) must set TEXT_HAS_X2_X4"
            );
            let d_unsigned = decode_inst(&schema, 0, 0, w_unsigned, false).unwrap();
            assert_eq!(d_unsigned.variant_key, schema.variants[vid].variant_key);
            assert!(
                !d_unsigned.flags.contains(InstFlags::TEXT_HAS_X2_X4),
                "unsigned 0xE0000000 must not set TEXT_HAS_X2_X4"
            );
        }

        // 2) Top-level `[I]`/`a[I]` with value_offset and checked decode with control_legality == None.
        let iadd_hex = val["IADD3_0810"]["examples"][0]["ic_hex"].as_str().unwrap();
        let iadd_w = u128::from_str_radix(iadd_hex.strip_prefix("0x").unwrap_or(iadd_hex), 16).unwrap();
        let iadd_vid = schema
            .variants
            .iter()
            .position(|v| v.variant_key == "IADD3_0810")
            .unwrap();
        {
            let op = &mut schema.variants[iadd_vid].operands[4];
            op.kind = "a[I]".into();
            op.value_offset = 1;
        }
        // Clear bits [32..64] to 0x1F -> value_offset +1 = 0x20 -> starts with 2!
        let w_off = (iadd_w & !(0xFFFF_FFFFu128 << 32)) | (0x1Fu128 << 32);
        let d_off = decode_inst(&schema, 0, 0, w_off, false).unwrap();
        assert!(d_off.flags.contains(InstFlags::TEXT_HAS_X2_X4));

        // 3) control_legality = None still enforces check_basic_invariants when check_control_legality=true.
        schema.control_legality = None;
        for bad_c in [
            CtrlWord { stall: 12, yield_bit: true, ..CtrlWord::empty() },
            CtrlWord { stall: 0, yield_bit: true, ..CtrlWord::empty() },
            CtrlWord { stall: 4, yield_bit: false, reuse_mask: 1, ..CtrlWord::empty() },
            CtrlWord { stall: 4, write_bar: 6, ..CtrlWord::empty() },
            CtrlWord { stall: 4, read_bar: 6, ..CtrlWord::empty() },
        ] {
            let bad_w = bad_c.pack_into_u128(iadd_w, false);
            assert!(
                decode_inst(&schema, 0, 0, bad_w, true).is_err(),
                "expected IllegalControlWord without table for {bad_c:?}"
            );
        }
    }

    #[test]
    fn commit5_area5_decoder_item1_and_item7() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));

        // CALL.REL predicate operand is Read (never Write); !PT sets COND_OP_ALWAYS_FALSE + Fallthrough,
        // while P0 emits AccessKind::Use on P0 and keeps FlowKind::Call.
        let schema100 = crate::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None).unwrap();
        let val100: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("schemas/sm_100a/samples.json")).unwrap(),
        )
        .unwrap();

        let call_key = val100
            .as_object()
            .unwrap()
            .keys()
            .find(|k| k.starts_with("CALL_"))
            .unwrap()
            .clone();
        let call_hex = val100[&call_key]["examples"][0]["ic_hex"].as_str().unwrap();
        let call_w = u128::from_str_radix(call_hex.strip_prefix("0x").unwrap_or(call_hex), 16).unwrap();
        let call_v = schema100.variants.iter().find(|v| v.variant_key == call_key).unwrap();
        let p_bits = &call_v.operands[0].windows;
        let &(ps, pl) = &p_bits[0];
        let p_mask = ((1u128 << pl) - 1) << ps;
        let cnot_b = call_v.operands[0].cnot_bit.unwrap_or(90);
        let w_call_false = (call_w & !p_mask) | (7u128 << ps) | (1u128 << cnot_b);
        let d_call_false = decode_inst(&schema100, 0, 0, w_call_false, false).unwrap();
        assert!(d_call_false.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE));
        assert_eq!(d_call_false.flow, FlowKind::Fallthrough);

        let w_call_p0 = (call_w & !p_mask & !(1u128 << cnot_b)) | (0u128 << ps);
        let d_call_p0 = decode_inst(&schema100, 0, 0, w_call_p0, false).unwrap();
        assert!(!d_call_p0.flags.contains(InstFlags::COND_OP_ALWAYS_FALSE));
        assert_eq!(d_call_p0.flow, FlowKind::Call);
        assert!(d_call_p0.uses().any(|u| u.cell == CellId::Pred(0)), "CALL P0 must emit Use(P0)");
        assert!(!d_call_p0.defs().any(|d| d.cell == CellId::Pred(0)), "CALL P0 must not emit Def(P0)");

        // Item 1a: STTM emits Def(VToken::Tmem), UTCBAR & SYNCS.PHASECHK populate mbar_addr.
        if let Some(sttm_key) = val100.as_object().unwrap().keys().find(|k| k.starts_with("STTM_")) {
            let sttm_hex = val100[sttm_key]["examples"][0]["ic_hex"].as_str().unwrap();
            let sttm_w = u128::from_str_radix(sttm_hex.strip_prefix("0x").unwrap_or(sttm_hex), 16).unwrap();
            let d_sttm = decode_inst(&schema100, 0, 0, sttm_w, false).unwrap();
            assert!(d_sttm.defs().any(|d| d.cell == CellId::Virtual(VToken::Tmem)));
        }
        let utcb_hex = val100["UTCBAR_13E9"]["examples"][0]["ic_hex"].as_str().unwrap();
        let utcb_w = u128::from_str_radix(utcb_hex.strip_prefix("0x").unwrap_or(utcb_hex), 16).unwrap();
        let d_utcb = decode_inst(&schema100, 0, 0, utcb_w, false).unwrap();
        assert!(d_utcb.mbar_addr.is_some(), "UTCBAR must populate mbar_addr");

        // Item 1b & 1c: sm_90a HGMMA.SP sparse metadata gets WGMMA_ASYNC_READ and gsb0 sets WGMMA_COMMITS_GROUP.
        let schema90 = crate::load_or_compile_schema(Arch::Sm90a, &root.join("schemas/sm_90a"), None).unwrap();
        let d_hgmma_sp = decode_inst(&schema90, 0, 0, 0x000fe20008000e1809e09800101879f0u128, false).unwrap();
        assert!(
            d_hgmma_sp.uses().any(|u| u.cell == CellId::Reg(152) && u.flags.contains(AccessFlags::WGMMA_ASYNC_READ)),
            "sparse metadata R152 must carry WGMMA_ASYNC_READ"
        );
        assert!(
            !d_hgmma_sp.uses().any(|u| u.cell == CellId::Reg(24) && u.flags.contains(AccessFlags::WGMMA_ASYNC_READ)),
            "accumulator C (R24) must not carry WGMMA_ASYNC_READ"
        );
        assert!(d_hgmma_sp.flags.contains(InstFlags::WGMMA_COMMITS_GROUP));
        let d_nocommit = decode_inst(&schema90, 0, 0, 0x000fe20008000e1809e09800101879f0u128 | (7u128 << 84), false).unwrap();
        assert!(!d_nocommit.flags.contains(InstFlags::WGMMA_COMMITS_GROUP));
    }

    /// S4 war, sm_100a nvidia_mimicry 11721 (UR31): a block-scaled tcgen05 MMA's trailing `tmem[URn]` reads URn
    /// and URn+1 (`sass_rw_rules._utcmma_scaled`), so a write of URn+1 before that read releases is a WAR. Before, the
    /// decoder read URn alone. A `tmem[]` that is not the last register operand still reads one UR.
    #[test]
    fn issue_6095_utcmma_trailing_tmem_reads_a_ur_pair() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let schema = crate::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None).unwrap();
        // The words come from `sass assemble` on the sm_100a table; the key is the variant each must route to.
        let ur_reads = |word: u128, key: &str| -> Vec<u8> {
            let d = decode_inst(&schema, 0, 0, word, false).unwrap();
            assert_eq!(d.variant_key, key, "{}", d.full_sig);
            let mut urs: Vec<u8> = d
                .uses()
                .filter_map(|u| match u.cell {
                    CellId::UReg(r) => Some(r),
                    _ => None,
                })
                .collect();
            urs.sort_unstable();
            urs.dedup();
            urs
        };
        // UTCOMMA.4X gdesc[UR8], gdesc[UR6], tmem[UR34], tmem[UR12], idesc[UR13], tmem[UR42], UPT
        let o = ur_reads(0x000fc2000b800022802a0c06080075ea, "UTCHMMA_15EA_OLR_63v1");
        assert!(o.contains(&42) && o.contains(&43), "the trailing tmem[UR42] reads UR42 and UR43: {o:?}");
        assert!(o.contains(&34) && !o.contains(&35), "tmem[UR34], not the last, reads UR34 alone: {o:?}");
        // UTCQMMA.2CTA gdesc[UR16], gdesc[UR14], tmem[UR12], tmem[UR8], idesc[UR9], tmem[UR10], UP0
        let q = ur_reads(0x000fc2000820030c000a080e10007dea, "UTCQMMA_1DEA");
        assert!(q.contains(&10) && q.contains(&11), "the trailing tmem[UR10] reads UR10 and UR11: {q:?}");
        // Control, a form that ends in idesc[]: UTCHMMA tmem[UR26], gdesc[UR8], tmem[UR6], tmem[UR24], idesc[UR25], UP0
        let h = ur_reads(0x000fc2000800000600ff18081a0079ea, "UTCHMMA_19EA");
        assert!(h.contains(&26) && !h.contains(&27), "the leading tmem[UR26] reads UR26 alone: {h:?}");
    }

    #[test]
    fn issue_6095_commit3_decoder_legality_and_invalid_value_table_fixes() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));

        // 2. Item 31e: sm_100a BRA.U with negated predicate operand (!UP0) emits AccessFlags::PRED_NEGATED.
        let schema100 = crate::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None).unwrap();
        let val100: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("schemas/sm_100a/samples.json")).unwrap(),
        )
        .unwrap();
        let bra_hex = val100["BRA_0947"]["examples"][0]["ic_hex"].as_str().unwrap();
        let bra_w = u128::from_str_radix(bra_hex.strip_prefix("0x").unwrap_or(bra_hex), 16).unwrap();
        let mut s_mut = schema100.clone();
        let vid = s_mut.variants.iter().position(|v| v.variant_key == "BRA_0947").unwrap();
        {
            let var = &mut s_mut.variants[vid];
            var.predicate = None;
            let op = &mut var.operands[0];
            op.kind = "UP".into();
            op.cnot_bit = None;
            op.emit_mode = EmitMode::Always;
            op.emit_when = None;
            op.emit_force_when = None;
            op.value_offset = 0;
            op.windows = vec![(87, 4)];
            op.value_table = vec![(7, ValueTableEntry::Cell { cell: CellId::UPred(0), negated_pred: true })];
            if let Some(slot) = var.rw.operands.get_mut(0) {
                slot.role = RwRole::Read;
            }
            for st_slots in var.rw.states.values_mut() {
                if let Some(slot) = st_slots.get_mut(0) {
                    slot.role = RwRole::Read;
                }
            }
        }
        let d_bra_neg = decode_inst(&s_mut, 0, 0, (bra_w & !(0xFu128 << 87)) | (7u128 << 87), false).unwrap();
        assert!(
            d_bra_neg.uses().any(|u| u.cell == CellId::UPred(0) && u.flags.contains(AccessFlags::PRED_NEGATED)),
            "negated predicate operand must set PRED_NEGATED: {:?}",
            d_bra_neg.accesses
        );

        // 3. Item 32: DEPBAR check_basic_invariants allows yield=1 with stall 1..=11 & rm==0, refuses rm&7!=0 with yield=1 or stall=0.
        assert!(crate::ctl_legality::check_basic_invariants(
            "DEPBAR_LE",
            CtrlWord { stall: 4, yield_bit: true, reuse_mask: 0, ..CtrlWord::empty() },
            true
        )
        .is_none());
        assert!(crate::ctl_legality::check_basic_invariants(
            "DEPBAR_LE",
            CtrlWord { stall: 4, yield_bit: true, reuse_mask: 5, ..CtrlWord::empty() },
            true
        )
        .is_some());
        assert!(crate::ctl_legality::check_basic_invariants(
            "DEPBAR_LE",
            CtrlWord { stall: 0, yield_bit: false, reuse_mask: 5, ..CtrlWord::empty() },
            true
        )
        .is_some());

        // 4. Item 33: ValueTableEntry::Invalid returns Err(DecodeError::InvalidValueTableCell).
        {
            let op = &mut s_mut.variants[vid].operands[0];
            op.kind = "R".into();
            op.value_table = vec![(7, ValueTableEntry::Invalid)];
        }
        let err = decode_inst(&s_mut, 0, 0, (bra_w & !(0xFu128 << 87)) | (7u128 << 87), false).unwrap_err();
        assert!(
            matches!(err, DecodeError::InvalidValueTableCell { raw_v: 7, .. }),
            "expected InvalidValueTableCell, got {err:?}"
        );
        // A raw value that a table holding `Invalid` omits is refused too, rather than dropped as a zero register.
        s_mut.variants[vid].operands[0].value_table = vec![(0, ValueTableEntry::Invalid)];
        let miss_err = decode_inst(&s_mut, 0, 0, (bra_w & !(0xFu128 << 87)) | (7u128 << 87), false).unwrap_err();
        assert!(
            matches!(miss_err, DecodeError::InvalidValueTableCell { raw_v: 7, .. }),
            "a miss in a table holding Invalid must refuse, got {miss_err:?}"
        );
    }

    /// sb-raw (sm_90a/conservative 6324): `ATOMG.E.ADD.F32x2... PT, R6, desc[UR4][R2.64], R6` reads and writes
    /// the pair R6 and R7, as Python's mem_width gives a packed vector its elements' registers, so an LDG of R7 still
    /// in flight is a RAW. Rust gave the row one register.
    #[test]
    fn issue_6095_memory_data_width_follows_python_mem_width() {
        let mods = |s: &str| s.split('.').map(str::to_string).collect::<Vec<String>>();
        assert_eq!(mem_data_width("ATOMG", &mods("E.ADD.F32x2.FTZ.RN.STRONG.GPU")), 2);
        assert_eq!(mem_data_width("RED", &mods("E.ADD.F32x4.FTZ.RN.STRONG.GPU")), 4);
        assert_eq!(mem_data_width("ATOMG", &mods("E.ADD.F16x2.RN.STRONG.GPU")), 1);
        assert_eq!(mem_data_width("REDG", &mods("E.ADD.BF16x2.RN.STRONG.GPU")), 1);
        assert_eq!(mem_data_width("STG", &mods("E.E4M3x16")), 4);
        assert_eq!(mem_data_width("LDS", &mods("U.96")), 3);
        assert_eq!(mem_data_width("LDG", &mods("E.64")), 2);
        assert_eq!(mem_data_width("ATOM", &mods("E.ADD.F64.RN")), 2);
        assert_eq!(mem_data_width("STG", &mods("E.128")), 4);
        assert_eq!(mem_data_width("LDG", &mods("E.STRONG.GPU")), 1);
        // A dotted modifier group is read token by token, and a root outside the memory family stays one wide.
        assert_eq!(mem_data_width("ATOMG", &["E.ADD.F32x2".to_string()]), 2);
        assert_eq!(mem_data_width("FADD2", &mods("F32x2")), 1);
        assert_eq!(mem_data_width("LDCU", &mods("64.TEXUNPACK")), 4);
    }

    /// sb-war, sb-waw and fixed-latency war records on texture rows (sm_89 906, sm_120a 1242, sm_100a 10406):
    /// Python widens every register of a texture row to its +1 neighbour (analyze_deps.refine_metas), so
    /// `TLD.LZ RZ, R4, R0, UR4` also writes R6 and a pending store read of R6 is a WAR. Rust now adds the same cells.
    #[test]
    fn issue_6095_texture_rows_widen_to_their_pair_neighbours() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let schema100 = crate::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None).unwrap();
        // `TEX.LL R4, R10, R4, R20, UR4, 2D`: Python's _tex writes R4, R5, R10 and R11 and reads them with R4..R7,
        // R20..R23, UR4 and UR5; the widening adds the writes R6 and R12 and the reads R8, R12, R24 and UR6.
        // The word is that text assembled with `sass assemble` on the sm_100a table.
        let word = 0x000fc200089e0f0428ff0414040a7f60u128;
        let tex = decode_inst(&schema100, 0, 0, word, false).unwrap();
        assert_eq!(tex.mnemonic, "TEX");
        assert_eq!(tex.variant_key, "TEX_1F60");
        let cells = |kind: AccessKind| {
            let mut v: Vec<CellId> = tex
                .accesses
                .iter()
                .filter(|a| a.kind == kind && matches!(a.cell, CellId::Reg(_) | CellId::UReg(_)))
                .map(|a| a.cell)
                .collect();
            v.sort();
            v.dedup();
            v
        };
        let regs = |rs: &[u8], urs: &[u8]| {
            let mut v: Vec<CellId> = rs.iter().map(|&r| CellId::Reg(r)).chain(urs.iter().map(|&r| CellId::UReg(r))).collect();
            v.sort();
            v
        };
        assert_eq!(cells(AccessKind::Def), regs(&[4, 5, 6, 10, 11, 12], &[]), "{:?}", tex.accesses);
        assert_eq!(
            cells(AccessKind::Use),
            regs(&[4, 5, 6, 7, 8, 10, 11, 12, 20, 21, 22, 23, 24], &[4, 5, 6]),
            "{:?}",
            tex.accesses
        );
        // A widened write is scoreboard-covered like the row's own writes.
        assert!(tex.defs().all(|d| d.flags.contains(AccessFlags::SCOREBOARD_COVERABLE)), "{:?}", tex.accesses);

        // The neighbour takes the next word of its operand and no reuse slot, never reaches RZ, and is one step only.
        let acc = |cell: CellId, port: PortId, kind: AccessKind, flags: AccessFlags| Access {
            cell,
            port,
            kind,
            flags,
            reuse_slot: Some(1),
            reuse_flagged: true,
        };
        let mut accs = vec![
            acc(CellId::Reg(254), PortId::Src { op: 2, word: 0 }, AccessKind::Use, AccessFlags::empty()),
            acc(CellId::Reg(3), PortId::Dst { op: 0, word: 1 }, AccessKind::Def, AccessFlags::WIDE_HI),
        ];
        widen_to_pair_neighbours(&mut accs);
        assert_eq!(accs.len(), 3, "{accs:?}");
        assert_eq!(
            accs[2],
            Access {
                cell: CellId::Reg(4),
                port: PortId::Dst { op: 0, word: 2 },
                kind: AccessKind::Def,
                flags: AccessFlags::empty(),
                reuse_slot: None,
                reuse_flagged: false,
            }
        );
    }

    /// `hidden_desc_base` against analyze_deps.hidden_desc_reads, rule by rule: where each root holds the field, the
    /// compare-and-swap and fieldless forms, `URZ` and `UR62`, and the roots and arches with no hidden descriptor.
    #[test]
    fn issue_6095_hidden_desc_base_follows_pythons_table() {
        // opcode at [0, 12), the load field at [32, 38), the store field at [64, 70), bit 91
        let word = |opcode: u128, bit91: u128, lo_field: u128, hi_field: u128| {
            opcode | (lo_field << 32) | (hi_field << 64) | (bit91 << 91)
        };
        assert_eq!(hidden_desc_base(Arch::Sm80, "LDG", word(0x981, 1, 4, 9)), Some(4));
        assert_eq!(hidden_desc_base(Arch::Sm89, "LD", word(0x980, 1, 6, 9)), Some(6));
        assert_eq!(hidden_desc_base(Arch::Sm80, "STG", word(0x986, 1, 4, 8)), Some(8));
        assert_eq!(hidden_desc_base(Arch::Sm89, "LDGSTS", word(0xFAE, 1, 4, 10)), Some(10));
        assert_eq!(hidden_desc_base(Arch::Sm80, "REDG", word(0x98E, 1, 4, 12)), Some(12));
        // a compare-and-swap holds its swap register in the field, in either bit-91 form
        assert_eq!(hidden_desc_base(Arch::Sm80, "ATOMG", word(0x3A9, 1, 0, 4)), None);
        assert_eq!(hidden_desc_base(Arch::Sm89, "ATOM", word(0x38B, 1, 0, 4)), None);
        // a fieldless form reads none at bit 91 = 0, and the same opcode reads its field at bit 91 = 1
        assert_eq!(hidden_desc_base(Arch::Sm80, "LDG", word(0x381, 0, 4, 0)), None);
        assert_eq!(hidden_desc_base(Arch::Sm80, "LDG", word(0x381, 1, 4, 0)), Some(4));
        assert_eq!(hidden_desc_base(Arch::Sm89, "LD", word(0x980, 0, 4, 0)), None);
        assert_eq!(hidden_desc_base(Arch::Sm80, "RED", word(0x98E, 0, 0, 4)), None);
        // URZ reads none; UR62 is a base whose partner, URZ, push_cell_span drops
        assert_eq!(hidden_desc_base(Arch::Sm80, "LDG", word(0x981, 1, 63, 0)), None);
        assert_eq!(hidden_desc_base(Arch::Sm80, "LDG", word(0x981, 1, 62, 0)), Some(62));
        let mut ur62 = Vec::new();
        push_cell_span(&mut ur62, "UR", 62, 63, 2, |w| PortId::Desc { op: 0, word: w }, AccessKind::Use, AccessFlags::DESCRIPTOR, None, false);
        assert_eq!(ur62.iter().map(|a| a.cell).collect::<Vec<_>>(), vec![CellId::UReg(62)]);
        // other roots and other arches read no hidden pair
        assert_eq!(hidden_desc_base(Arch::Sm80, "LDS", word(0x984, 1, 4, 4)), None);
        assert_eq!(hidden_desc_base(Arch::Sm75, "LDG", word(0x981, 1, 4, 4)), None);
        assert_eq!(hidden_desc_base(Arch::Sm90a, "LDG", word(0x981, 1, 4, 4)), None);
    }

    /// The real words `ST.E [R2.64], R4` (sm_80) and `LD.E R0, [R2.64]` (sm_89) print no descriptor, but their fields
    /// name UR4, so each reads UR4 and UR5 once, on the descriptor port, as nvdisasm -plr and Python's scheduler
    /// (through regflow.program.name_hidden_desc) read them.
    #[test]
    fn issue_6095_sm80_sm89_global_words_read_the_hidden_descriptor_pair() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../schemas");
        let s80 = load_or_compile_schema(Arch::Sm80, &root.join("sm_80"), None).unwrap();
        let s89 = load_or_compile_schema(Arch::Sm89, &root.join("sm_89"), None).unwrap();
        let st_e_r2_64: u128 = 0x1fe2_000c_1019_0400_0000_0402_007985;
        let ld_e_r2_64: u128 = 0xea80_00c1_0190_0000_0000_4020_07980;
        for (schema, ic, name) in [(&s80, st_e_r2_64, "sm_80 ST.E [R2.64], R4"), (&s89, ld_e_r2_64, "sm_89 LD.E R0, [R2.64]")] {
            let inst = decode_inst(schema, 0, 0, ic, false).unwrap();
            for (ur, half) in [(4u8, 0u8), (5, 1)] {
                let reads: Vec<_> = inst.uses().filter(|a| a.cell == CellId::UReg(ur)).collect();
                assert_eq!(reads.len(), 1, "{name} must read UR{ur} once: {:?}", inst.accesses);
                assert!(
                    matches!(reads[0].port, PortId::Desc { word, .. } if word == half)
                        && reads[0].flags.contains(AccessFlags::DESCRIPTOR),
                    "{name} must read UR{ur} as descriptor word {half}: {:?}",
                    inst.accesses
                );
            }
            assert!(
                !inst.uses().any(|a| matches!(a.cell, CellId::UReg(u) if u != 4 && u != 5)),
                "{name} reads no other uniform register: {:?}",
                inst.accesses
            );
            assert!(
                inst.uses().any(|a| a.cell == CellId::Reg(2)) && inst.uses().any(|a| a.cell == CellId::Reg(3)),
                "{name} still reads its address pair: {:?}",
                inst.accesses
            );
        }
    }

    /// Corpus words whose reads or writes the decoder once missed. A missed cell is a dependency that neither the
    /// scheduler nor the verifier sees. nvdisasm -plr and Python's scheduler name these same cells.
    #[test]
    fn corpus_words_read_and_write_every_register_they_name() {
        let schemas = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../schemas");
        let cases: [(Arch, &str, u128, &str, &[&str], &[&str]); 13] = [
            (
                Arch::Sm90a,
                "sm_90a",
                0x00000000080000030000050402010623,
                "@P0 FFMA R1, R2, R3, cx[UR4][0x14]",
                &["P0", "R2", "R3", "UR4", "UR5"],
                &["R1"],
            ),
            (Arch::Sm100a, "sm_100a", 0x00000000000000000000000000007300, "FLO.U32 R0, P0, R0", &["P0", "R0"], &["P0", "R0"]),
            (Arch::Sm120a, "sm_120a", 0x001e24000f81000000000000040479ac, "LDCU.U8.TEXUNPACK UR4, [UR4], !UPT", &["UR4", "UR5"], &["UR4"]),
            (
                Arch::Sm90a,
                "sm_90a",
                0x0023d8000a80140500000608040073bb,
                "UBLKRED.G.S.AND [UR8], [UR4], UR5, desc[UR6]",
                &["UR4", "UR5", "UR6", "UR7", "UR8", "UR9"],
                &[],
            ),
            (Arch::Sm90a, "sm_90a", 0x000000000f80080000000000040478b8, "ULDC UR4, [UR4], !UPT", &["UR4", "UR5"], &["UR4"]),
            (
                Arch::Sm103a,
                "sm_103a",
                0x000000000c1eeb0480000008020879a3,
                "ATOMG.E.ADD.BF16x8.RN.STRONG.GPU PT, R8, desc[UR4][R2.64], R8",
                &["R10", "R11", "R2", "R3", "R8", "R9", "UR4", "UR5"],
                &["R10", "R11", "R8", "R9"],
            ),
            (
                Arch::Sm120a,
                "sm_120a",
                0x000000000028ec0c00000008040c727a,
                "QMMA.16832.F32.E2M1.E2M1 R12, R4, R8, R12",
                &["R12", "R13", "R14", "R15", "R4", "R5", "R6", "R7", "R8", "R9"],
                &["R12", "R13", "R14", "R15"],
            ),
            (Arch::Sm89, "sm_89", 0x00000000000e820000000000040273a1, "MATCH.ANY.U64 R2, R4", &["R4", "R5"], &["R2"]),
            (
                Arch::Sm100a,
                "sm_100a",
                0x000000000800040400000006050073bb,
                "UBLKRED.G.S.ADD [UR6], [UR5], UR4",
                &["UR4", "UR5", "UR6", "UR7"],
                &[],
            ),
            (
                Arch::Sm100a,
                "sm_100a",
                0x000000000831440400000008050073bb,
                "UBLKRED.G.S.ADD.COUNTED.BF16.RN.STRONG.SYS [UR8], [UR5], UR4",
                &["UR10", "UR11", "UR4", "UR5", "UR8", "UR9"],
                &[],
            ),
            (
                Arch::Sm75,
                "sm_75",
                0x000000000c1e6d000000000404087981,
                "LDG.E.128.CONSTANT.SYS R8, [R4.64+UR4]",
                &["R4", "R5", "UR4", "UR5"],
                &["R10", "R11", "R8", "R9"],
            ),
            (
                Arch::Sm75,
                "sm_75",
                0x000000000000010a00007c00060c762b,
                "DFMA R12, -R6, R10, c[0x0][0x1f0]",
                &["R10", "R11", "R6", "R7"],
                &["R12", "R13"],
            ),
            (
                Arch::Sm75,
                "sm_75",
                0x000000000494f0d00000000000c8781c,
                "PLOP3.LUT P2, P1, !P1, PT, !P5, 0x80, 0xc8",
                &["P1", "P5"],
                &["P1", "P2"],
            ),
        ];
        let mut wrong = Vec::new();
        for (arch, dir, ic, text, reads, writes) in cases {
            let schema = load_or_compile_schema(arch, &schemas.join(dir), None).unwrap();
            let inst = decode_inst(&schema, 0, 0, ic, false).unwrap();
            let cells = |kind: AccessKind| -> Vec<String> {
                let mut names: Vec<String> = inst
                    .accesses
                    .iter()
                    .filter(|a| a.kind == kind)
                    .filter_map(|a| match a.cell {
                        CellId::Reg(n) => Some(format!("R{n}")),
                        CellId::UReg(n) => Some(format!("UR{n}")),
                        CellId::Pred(n) => Some(format!("P{n}")),
                        CellId::UPred(n) => Some(format!("UP{n}")),
                        _ => None,
                    })
                    .collect();
                names.sort();
                names.dedup();
                names
            };
            let got = (cells(AccessKind::Use), cells(AccessKind::Def));
            if got.0 != reads || got.1 != writes {
                wrong.push(format!("{dir} `{text}` reads {:?} and writes {:?}, not {reads:?} and {writes:?}", got.0, got.1));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    // sm_100a's UIMAD_12A5 has no rw annotation, so its roles come from `infer_fallback_role`. Its carry-out UP0 is a
    // result, as `sass_rw_rules._imad` writes it for IMAD and UIMAD alike: read as a source, it hid the carry chain
    // UIMAD.WIDE.U32 -> UIADD3.X from the guard and RAW checks (sm_103a hardware 207, sm_100a hardware 3392).
    #[test]
    fn uimad_writes_its_carry_out_predicate() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../schemas/sm_100a");
        let schema = load_or_compile_schema(Arch::Sm100a, &dir, None).unwrap();
        // UIMAD.WIDE.U32 UR6, UP0, UR8, UR13, UR4 (samples.json, UIMAD_12A5)
        let inst = decode_inst(&schema, 0, 0, 0x000fc4000f8000040000000d080672a5u128, false).unwrap();
        assert!(inst.defs().any(|a| a.cell == CellId::UPred(0)), "UP0 must be written: {:?}", inst.accesses);
        assert!(!inst.uses().any(|a| a.cell == CellId::UPred(0)), "UP0 must not be read: {:?}", inst.accesses);
        assert!(inst.defs().any(|a| a.cell == CellId::UReg(6)) && inst.defs().any(|a| a.cell == CellId::UReg(7)));
        assert!(inst.uses().any(|a| a.cell == CellId::UReg(4)) && inst.uses().any(|a| a.cell == CellId::UReg(5)));
    }

    // A warpgroup MMA's gdesc[URn] reads URn to URn+3, the A and B descriptor pairs, as `sass_rw_rules._gmma` reads
    // it. Reading only the first pair hid a write of URn+2 right before or after the MMA from the RAW and WAR checks
    // (sm_90a conservative_edits 1892 and 2438, nvidia_mimicry 12350).
    #[test]
    fn gmma_gdesc_reads_four_uniform_registers() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../schemas/sm_90a");
        let schema = load_or_compile_schema(Arch::Sm90a, &dir, None).unwrap();
        let inst = decode_inst(&schema, 0, 0, 0x000fe20008000e1809e09800101879f0u128, false).unwrap();
        let mut desc: Vec<(u8, u8)> = inst
            .uses()
            .filter_map(|a| match (a.cell, a.port) {
                (CellId::UReg(u), PortId::Desc { word, .. } | PortId::Addr { word, .. }) => Some((u, word)),
                _ => None,
            })
            .collect();
        desc.sort_unstable();
        assert_eq!(desc.len(), 4, "gdesc must read four URs: {:?}", inst.accesses);
        let base = desc[0].0;
        assert_eq!(desc, (0..4).map(|w| (base + w, w)).collect::<Vec<_>>(), "{:?}", inst.accesses);
    }

    #[test]
    fn issue_6095_unannotated_utma_loads_and_prefetches_read_every_operand() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../schemas");
        for (arch, dir) in [(Arch::Sm100a, "sm_100a")] {
            let mut schema = load_or_compile_schema(arch, &root.join(dir), None).unwrap();
            for var in schema.variants.iter_mut().filter(|v| matches!(v.base_name.as_str(), "UTMALDG" | "UTMAPF")) {
                var.rw.operands.clear();
                var.rw.states.clear();
            }
            let samples: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(root.join(dir).join("samples.json")).unwrap()).unwrap();
            let mut checked = 0;
            for (key, entry) in samples.as_object().unwrap() {
                if !(key.starts_with("UTMALDG_") || key.starts_with("UTMAPF_")) {
                    continue;
                }
                for example in entry["examples"].as_array().unwrap() {
                    let text = example["disasm"].as_str().unwrap();
                    let hex = example["ic_hex"].as_str().unwrap();
                    let ic = u128::from_str_radix(hex.strip_prefix("0x").unwrap_or(hex), 16).unwrap();
                    let inst = decode_inst(&schema, 0, 0, ic, false).unwrap();
                    assert!(
                        !inst.defs().any(|d| matches!(d.cell, CellId::Reg(_) | CellId::UReg(_))),
                        "{dir} `{text}` writes no register: {:?}",
                        inst.accesses
                    );
                    let first_bracket = text
                        .split('[')
                        .nth(1)
                        .and_then(|s| s.strip_prefix("UR"))
                        .and_then(|s| s.split(']').next())
                        .and_then(|n| n.parse::<u8>().ok())
                        .unwrap();
                    assert!(
                        inst.uses().any(|u| u.cell == CellId::UReg(first_bracket) && !u.port.is_guard()),
                        "{dir} `{text}` reads UR{first_bracket}: {:?}",
                        inst.accesses
                    );
                    checked += 1;
                }
            }
            assert!(checked >= 4, "{dir} has UTMA load or prefetch samples");
        }
    }

    #[test]
    fn sttm_ldtm_ldsm_and_utcmma_widths_match_python_rw_rules() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../schemas");
        // Fixed words from `sass assemble`, the same on both tables, each with the rule it must reach, so every rule
        // is checked whatever the regenerated samples hold. The samples are checked after them, on their own counts.
        let fixed: &[(&str, &str, u128)] = &[
            ("LDSM", "LDSM.16.M88.4 R4, [R2]", 0x000fc20000000200000000000204783b),
            ("LDSM", "LDSM.16.M88.2 R4, [R2+UR4]", 0x000fc20008000100000000040204783b),
            ("STSM", "STSM.16.M88.4 [R2], R4", 0x000fc200000002000000000402007844),
            ("STTM", "STTM.x4 tmem[UR4], R8", 0x000fc2000814000400000008000079ed),
            ("STTM", "STTM.16dp256bit.x2 tmem[UR4+0x10], R8", 0x000fc200080a000400001008000079ed),
            ("LDTM", "LDTM.x8 R8, tmem[UR4]", 0x000fc200081c000000000004000879ee),
            ("LDTM", "LDTM.16dp256bit.x2 R8, tmem[UR4]", 0x000fc200080a000000000004000879ee),
            ("UTC*MMA", "UTCHMMA gdesc[UR4], gdesc[UR6], tmem[UR12], tmem[UR8], idesc[UR9], UR16, UP0", 0x000fc2000800000c00100806040075ea),
            ("UTC*MMA", "UTCHMMA.2CTA gdesc[UR4], gdesc[UR6], tmem[UR12], tmem[UR8], idesc[UR9], UR16, UP0", 0x000fc2000820000c00100806040075ea),
            ("UTC*MMA", "UTCHMMA.WS gdesc[UR4], gdesc[UR6], tmem[UR12], tmem[UR8], idesc[UR9], UR16, UP0", 0x000fc2000808000c00100806040075ea),
        ];
        // Only sm_103a has the LDTM.STAT form.
        let fixed_sm103a: &[(&str, &str, u128)] =
            &[("LDTM", "LDTM.STAT.16dp32bit_t0_t15.x2.MAX.S32.NAN R4, R8, tmem[UR6]", 0x000fc2000888001100000006040875ee)];
        // The kinds each table's tracked samples must still reach. Neither table's samples hold an STTM with an `.xN`
        // count any more, and sm_100a's hold no such LDTM either, so those kinds rely on the fixed words alone.
        let sm100a_sample_kinds: &[&str] = &["LDSM", "STSM", "UTC*MMA"];
        let sm103a_sample_kinds: &[&str] = &["LDSM", "STSM", "LDTM", "UTC*MMA"];
        for (arch, dir, extra, sample_kinds) in [
            (Arch::Sm100a, "sm_100a", &[][..], sm100a_sample_kinds),
            (Arch::Sm103a, "sm_103a", fixed_sm103a, sm103a_sample_kinds),
        ] {
            let schema = load_or_compile_schema(arch, &root.join(dir), None).unwrap();
            // Checks one word against its rule and returns the kind it checked, or None if no rule applies.
            let check = |text: &str, ic: u128| -> Option<&'static str> {
                let inst = decode_inst(&schema, 0, 0, ic, false).unwrap();
                let mnem = inst.full_sig.as_str();
                if mnem.starts_with("LDSM.") {
                    let r_defs: Vec<_> = inst.defs().filter(|a| matches!(a.cell, CellId::Reg(_))).collect();
                    let want = if mnem.split('.').any(|t| t == "4") {
                        4
                    } else if mnem.split('.').any(|t| t == "2") {
                        2
                    } else {
                        1
                    };
                    assert_eq!(r_defs.len(), want, "{dir} `{text}` LDSM must write {want} Rs: {:?}", inst.accesses);
                    Some("LDSM")
                } else if mnem.starts_with("STSM.") {
                    let r_data: Vec<_> = inst
                        .uses()
                        .filter(|a| matches!(a.cell, CellId::Reg(_)) && !matches!(a.port, PortId::Addr { .. }))
                        .collect();
                    let want = if mnem.split('.').any(|t| t == "4") {
                        4
                    } else if mnem.split('.').any(|t| t == "2") {
                        2
                    } else {
                        1
                    };
                    assert_eq!(r_data.len(), want, "{dir} `{text}` STSM must read {want} data Rs: {:?}", inst.accesses);
                    Some("STSM")
                } else if mnem.starts_with("STTM.") {
                    let r_uses: Vec<_> = inst.uses().filter(|a| matches!(a.cell, CellId::Reg(_))).collect();
                    let x_n = mnem
                        .split('.')
                        .find_map(|t| t.strip_prefix('x').and_then(|d| d.parse::<usize>().ok()));
                    if let Some(n) = x_n {
                        let want = if mnem.contains(".16dp256bit.") { n * 4 } else { n };
                        assert_eq!(r_uses.len(), want, "{dir} `{text}` STTM must read {want} Rs: {:?}", inst.accesses);
                        Some("STTM")
                    } else {
                        None
                    }
                } else if mnem.starts_with("LDTM.") {
                    let r_defs: Vec<_> = inst.defs().filter(|a| matches!(a.cell, CellId::Reg(_))).collect();
                    let x_n = mnem
                        .split('.')
                        .find_map(|t| t.strip_prefix('x').and_then(|d| d.parse::<usize>().ok()));
                    if let Some(n) = x_n {
                        let base = if mnem.contains(".16dp256bit.") { 4 } else { 1 };
                        let want = n * base + usize::from(mnem.contains(".STAT."));
                        assert_eq!(r_defs.len(), want, "{dir} `{text}` LDTM must write {want} Rs: {:?}", inst.accesses);
                        Some("LDTM")
                    } else {
                        None
                    }
                } else if matches!(inst.mnemonic.as_str(), "UTCHMMA" | "UTCQMMA" | "UTCIMMA" | "UTCOMMA") {
                    // Bare UR (PortId::Src) must have width 8 on .2CTA, 2 on .WS, 4 otherwise (item 15).
                    let src_urs: Vec<_> = inst
                        .uses()
                        .filter(|a| matches!(a.cell, CellId::UReg(_)) && matches!(a.port, PortId::Src { .. }))
                        .collect();
                    if !src_urs.is_empty() {
                        let want = if mnem.split('.').any(|t| t == "2CTA") {
                            8
                        } else if mnem.split('.').any(|t| t == "WS") {
                            2
                        } else {
                            4
                        };
                        assert_eq!(src_urs.len(), want, "{dir} `{text}` bare UR width: {:?}", inst.accesses);
                        Some("UTC*MMA")
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            for &(kind, text, ic) in fixed.iter().chain(extra) {
                assert_eq!(check(text, ic), Some(kind), "{dir} fixed word `{text}` must reach the {kind} rule");
            }
            let samples: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(root.join(dir).join("samples.json")).unwrap()).unwrap();
            let mut sample_counts = std::collections::BTreeMap::<&str, usize>::new();
            for (key, entry) in samples.as_object().unwrap() {
                if !(key.starts_with("STTM_")
                    || key.starts_with("STSM_")
                    || key.starts_with("LDTM_")
                    || key.starts_with("LDSM_")
                    || key.starts_with("UTCHMMA_")
                    || key.starts_with("UTCQMMA_")
                    || key.starts_with("UTCIMMA_")
                    || key.starts_with("UTCOMMA_"))
                {
                    continue;
                }
                for example in entry["examples"].as_array().unwrap() {
                    let text = example["disasm"].as_str().unwrap();
                    let hex = example["ic_hex"].as_str().unwrap();
                    let ic = u128::from_str_radix(hex.strip_prefix("0x").unwrap_or(hex), 16).unwrap();
                    if let Some(kind) = check(text, ic) {
                        *sample_counts.entry(kind).or_default() += 1;
                    }
                }
            }
            for kind in sample_kinds {
                assert!(sample_counts.contains_key(kind), "{dir} must check {kind} samples: {sample_counts:?}");
            }
        }
    }

    /// sm_90a WARPGROUP_09C5's `gsb0` is a name in a table holding no register, which the compiled table drops, so
    /// the rule mirror read the token as another and marked `WARPGROUP.DEPBAR.LE gsb0, imm` a guess the reference's
    /// `_warpgroup` covers (kernels 2926, 3065 and 3149).
    #[test]
    fn warpgroup_depbar_gsb0_is_covered_by_its_rule() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let s90 = crate::load_or_compile_schema(Arch::Sm90a, &root.join("schemas/sm_90a"), None).unwrap();
        // WARPGROUP.DEPBAR.LE gsb0, 0x0 and gsb0, 0x1, as kernels 2926 and 3149 hold them
        for word in [0x000fe4000001000000008000000079c5u128, 0x000fe4000001010000008000000079c5] {
            let d = decode_inst(&s90, 0, 0, word, false).unwrap();
            assert_eq!(d.variant_key, "WARPGROUP_09C5");
            assert!(!d.flags.contains(InstFlags::RW_RULE_GUESSED), "{} is covered by its rule", d.full_sig);
        }
    }

    /// A 64-bit zero address base prints `???255.64`, which holds no register token, so the
    /// reference puts the uniform register at `.0`. Rust gives no form rather than the learned form of the RZ.U32
    /// text, which excused a guess Python refuses.
    #[test]
    fn a_64_bit_zero_address_base_places_no_token() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let s100 = crate::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None).unwrap();
        // QSPC.E.G P0, RZ, [???255.64+UR4]: the word of QSPC.E.G P0, RZ, [RZ.U32+UR4] with bit 90 set
        let d = decode_inst(&s100, 0, 0, 0x000000000c00010000000004ffff79aau128, false).unwrap();
        assert_eq!(rw_synth_form_for_inst(&s100, &d), None, "{}", d.full_sig);
    }

    /// A bare CONST operand's named special value keeps its `O`, as the reference shapes it,
    /// so the synth-only variant FSWZADD_0822 (`FSWZADD R1, R2, R3, PPPPPPPP`) keeps the form the oracle probed.
    #[test]
    fn a_bare_const_special_value_keeps_its_form() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let s100 = crate::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None).unwrap();
        let samples = std::fs::read_to_string(root.join("schemas/sm_100a/samples.json")).unwrap();
        let at = samples.find("\"FSWZADD_0822").expect("FSWZADD_0822 sample");
        let hex = samples[at..].split("\"ic_hex\"").nth(1).and_then(|s| s.split('"').nth(1)).expect("ic_hex");
        let word = u128::from_str_radix(hex.trim_start_matches("0x"), 16).unwrap();
        let d = decode_inst(&s100, 0, 0, word, false).unwrap();
        let form = rw_synth_form_for_inst(&s100, &d).expect("FSWZADD's form");
        assert!(form.contains("|RRRO|3|0.0,1.0,2.0"), "{form}");
    }

    #[test]
    fn rw_key_and_fail_closed_rule_roots_and_usyncs_shapes() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        // 1) Paired-FP32 scalar vs vector rw_synth_form_for_inst + standard RW key on sm_100a.
        let s100 = crate::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None).unwrap();
        let form = |ic: u128| rw_synth_form_for_inst(&s100, &decode_inst(&s100, 0, 0, ic, false).unwrap());
        // FADD2 R10, R10.F32x2.HI_LO, R6.F32x2.HI_LO
        assert_eq!(form(0x000fc20000000000000000060a0a724b).as_deref(), Some("FADD2|RRR|3|0.0,1.0,2.0"));
        // FADD2 R4, R4.F32x2.HI_LO, UR10.F32 (plus NP/wait bits ok)
        assert_eq!(form(0x000fc400082000000000000a04047e4b).as_deref(), Some("FADD2|RRu|3|0.0,1.0,2.0"));
        // FFMA2 R14, R14.F32x2.HI_LO, UR4.F32, R0.F32
        assert_eq!(form(0x000fc40009200000000000040e0e7c49).as_deref(), Some("FFMA2|RRur|4|0.0,1.0,2.0,3.0"));
        // UGETNEXTWORKID.BROADCAST [UR4], [UR5]
        assert_eq!(form(0x0001ec000800010000000000040073ca).as_deref(), Some("UGETNEXTWORKID.BROADCAST|MM|2|0.0,1.0"));
        // The posset skips RZ and PT but counts them in place (F3), from samples.json's disassembly.
        let posset = |ic: u128| form(ic).map(|f| f.rsplit_once('|').unwrap().1.to_string());
        // IADD3 R43, P0, PT, R59, R56, RZ and IADD3.X R123, PT, PT, RZ, R123, RZ, P1, !PT
        assert_eq!(posset(0x000fc20007f1e0ff000000383b2b7210).as_deref(), Some("0.0,1.0,3.0,4.0"));
        assert_eq!(posset(0x000fc20000ffe4ff0000007bff7b7210).as_deref(), Some("0.0,4.0,6.0"));
        // ARRIVES.LDGSTSBAR.64.ARVCNT [UR4], whose RZ base does not print, and LDS.U16 R23, [R12]
        assert_eq!(posset(0x000fe20008001a0400000000ff0079b0).as_deref(), Some("0.0"));
        assert_eq!(posset(0x0000220000000400000000000c177984).as_deref(), Some("0.0,1.0"));
        // ATOMG.E.ADD.F64.RN.STRONG.GPU PT, RZ, desc[UR10][R68.64+0x7c00], R42: both address registers are real.
        let atomg = 0x000324000c1eff0a807c002a44ff79a3u128;
        assert_eq!(posset(atomg).as_deref(), Some("2.0,2.1,3.0"));
        // With RZ for R68 the address prints a real and a zero register, and the schema lists R before UR although
        // the text prints UR first, so the token's place is unsure and no form is given.
        assert_eq!(form(atomg | (0xffu128 << 24)), None);
        // A plain address prints its register before its uniform register, so with RZ for the register the uniform
        // one is `.1`: QSPC.E.G P0, RZ, [RZ.U32+UR4], whose learned key Python answers.
        assert_eq!(posset(0x000000000800010000000004ffff79aa).as_deref(), Some("0.0,2.1"));
        // 2) Normal rule-root forms are NOT marked RW_RULE_GUESSED, even if unattested; invalid forms ARE.
        let mut s100_unatt = s100.clone();
        for v in &mut s100_unatt.variants {
            if matches!(
                v.base_name.as_str(),
                "BSYNC" | "LEPC" | "ELECT" | "BMOV" | "B2R" | "QSPC" | "UGETNEXTWORKID" | "USETMAXREG" | "UVIRTCOUNT"
            ) {
                v.rw.states.clear();
                v.rw.operands_unattested = true;
            }
        }
        let ok_cases = [
            0x000fd800038002000000000000007941u128, // BSYNC.RECONVERGENT B0
            0x000fce0000000000000000001014794eu128, // LEPC R20, 0x20
            0x000fc40003800000000000000006782fu128, // ELECT P0, UR6, PT
            0x000e2a00001000000000000000007355u128, // BMOV.32.CLEAR R0, B0
            0x0001ea00000000000000000600007356u128, // BMOV.32 B0, R6
            0x000e2200000040000000000000ff731cu128, // B2R.RESULT RZ, P0
            0x000e2400000005000000080004ff73aau128, // QSPC.E.S P0, RZ, [R4+0x8]
            0x0001ec000800010000000000040073cau128, // UGETNEXTWORKID.BROADCAST [UR4], [UR5]
            0x000e0000080e050000000028000079c8u128, // USETMAXREG.DEALLOC.CTAPOOL 0x28
            0x000fe20000000000000000800000084cu128, // UVIRTCOUNT.DEALLOC.SMPOOL 0x80
        ];
        for ic in ok_cases {
            let d = decode_inst(&s100_unatt, 0, 0, ic, false).unwrap();
            assert!(!d.flags.contains(InstFlags::RW_RULE_GUESSED), "{} must not be marked guessed", d.full_sig);
        }
        let guessed_cases = [
            0x0000000000000000000000000000034eu128, // @P0 LEPC R0
            0x0000000008000000000000000000082fu128, // @P0 ELECT P0, UR0, UR0
            0x000fc000000000000000000000000956u128, // @P0 BMOV.32 B0, 0x0
            0x000e64000800050000000014ffff79aau128, // QSPC.E.S P0, RZ, [RZ.U32+UR20]
        ];
        for ic in guessed_cases {
            let d = decode_inst(&s100_unatt, 0, 0, ic, false).unwrap();
            assert!(d.flags.contains(InstFlags::RW_RULE_GUESSED), "{} must be marked RW_RULE_GUESSED", d.full_sig);
        }

    }

    /// A fail-closed rule root's form that its rule does not cover is a guess even when other forms of its variant
    /// are attested, as Python's rule tier refuses it whatever the variant's rows: sm_120a's QSPC_19AA has corpus
    /// rows, but `_qspc` reads only `[Rn(+imm)]`, so `QSPC.E.S P0, RZ, [R24.64+UR6+0x18]` raises GuessedRWError.
    #[test]
    fn a_rule_roots_uncovered_form_is_guessed_in_an_attested_variant() {
        let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."));
        let s120 = crate::load_or_compile_schema(Arch::Sm120a, &root.join("schemas/sm_120a"), None).unwrap();
        let s100 = crate::load_or_compile_schema(Arch::Sm100a, &root.join("schemas/sm_100a"), None).unwrap();
        for ic in [
            0x000000000c0005000000180618ff79aau128, // QSPC.E.S P0, RZ, [R24.64+UR6+0x18]
            0x000000000c0003000000180618ff79aau128, // QSPC.E.L P0, RZ, [R24.64+UR6+0x18]
        ] {
            let d = decode_inst(&s120, 0, 0, ic, false).unwrap();
            assert!(!d.flags.contains(InstFlags::RW_UNATTESTED), "{}: its variant has corpus rows", d.full_sig);
            assert!(d.flags.contains(InstFlags::RW_RULE_GUESSED), "{} must be marked RW_RULE_GUESSED", d.full_sig);
        }
        // CUDA 13.5's __isGlobal and __isLocal in the trace probe use just the base pair.
        for ic in [
            0x008e6200000001000000000002ff73aau128, // QSPC.E.G P0, RZ, [R2]
            0x000e2600000603000000000002ff73aau128, // QSPC.E.L P3, RZ, [R2]
        ] {
            let d = decode_inst(&s120, 0, 0, ic, false).unwrap();
            assert!(!d.flags.contains(InstFlags::RW_RULE_GUESSED), "{}", d.full_sig);
        }
        // The form the rule covers stays attested: QSPC.E.S P0, RZ, [R4+0x8]
        let d = decode_inst(&s100, 0, 0, 0x000e2400000005000000080004ff73aau128, false).unwrap();
        assert!(!d.flags.contains(InstFlags::RW_RULE_GUESSED), "{} must not be marked guessed", d.full_sig);
    }

    /// The reference's ReturnProof reads a CALL's baked return address from `MOV Rn, 0x...`
    /// printing exactly two operands (`barrier_flow._MOVLIT_RE`). The decoder carries that literal; a MOV that prints
    /// its lane mask, or moves a register, carries none.
    #[test]
    fn issue_6095_mov_literal_is_a_two_operand_mov_of_an_immediate() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../schemas/sm_100a");
        let schema = load_or_compile_schema(Arch::Sm100a, &dir, None).unwrap();
        // The words come from `sass assemble` on the sm_100a table; the key is the variant each must route to.
        let decoded = |word: u128, key: &str| {
            let d = decode_inst(&schema, 0, 0, word, false).unwrap();
            assert_eq!(d.variant_key, key, "{}", d.full_sig);
            d
        };
        // `MOV R20, 0x2a0`
        let d = decoded(0x000fc20000000f00000002a000147802, "MOV_0802");
        assert_eq!(d.mov_literal, Some((20, 0x2a0)), "{}", d.full_sig);
        // `@P0 MOV R0, 0x0, 0x0` prints its lane mask, and `MOV R9, UR5` moves a register.
        assert_eq!(decoded(0x000fc200000000000000000000000802, "MOV_0802").mov_literal, None);
        assert_eq!(decoded(0x000fc20008000f000000000500097c02, "MOV_1C02").mov_literal, None);
    }

    /// The fix rows' parity: the reference's ReturnProof moves a return address through a `MOV Rd, Rs` copy
    /// and through a stack slot at R1 plus a literal (`barrier_flow._COPY_RE`, `local_access`), so the decoder carries
    /// both as `carrier_move`, read as those patterns read the text.
    #[test]
    fn issue_6095_carrier_move_reads_copies_and_local_slots_as_the_reference_does() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../schemas/sm_100a");
        let schema = load_or_compile_schema(Arch::Sm100a, &dir, None).unwrap();
        // The words come from `sass assemble` on the sm_100a table; the key is the variant each must route to.
        let word = |w: u128, key: &str| {
            let d = decode_inst(&schema, 0, 0, w, false).unwrap();
            assert_eq!(d.variant_key, key, "{}", d.full_sig);
            w
        };
        let moved = |w: u128| decode_inst(&schema, 0, 0, w, false).unwrap().carrier_move;
        let local = |store, off, width, reg| Some(CarrierMove::Local { store, off, width, reg });

        // `MOV R91, R0` copies; `@P0 MOV R0, R0, 0x0` prints a third operand, and `MOV R0, 0x0` moves no register.
        assert_eq!(moved(word(0x000fc20000000f0000000000005b7202, "MOV_0202")), Some(CarrierMove::Copy { dst: 91, src: 0 }));
        assert_eq!(moved(word(0x000fc200000000000000000000000202, "MOV_0202")), None);
        assert_eq!(moved(word(0x000fc20000000f000000000000007802, "MOV_0802")), None);
        // `IMAD.MOV.U32 R90, RZ, RZ, R4` copies (kernel 8803's callee returns through such a copy of its address);
        // with its cNEG bit set it prints `-R4` and does not, and `IMAD R18, R16, R9, R11` is no copy.
        let imad_mov = word(0x000fc200078e0004000000ffff5a7224, "IMAD_0224");
        assert_eq!(moved(imad_mov), Some(CarrierMove::Copy { dst: 90, src: 4 }));
        let negated = decode_inst(&schema, 0, 0, imad_mov | (1u128 << 75), false).unwrap();
        assert!(negated.full_sig.contains("MOV"), "{}", negated.full_sig);
        assert_eq!(negated.carrier_move, None, "{}", negated.full_sig);
        // `IMAD.MOV.U32 R90, RZ.reuse, RZ.reuse, R4` does not match the pattern either, though RZ makes no access
        // that could carry the flag.
        let v = route_variant(&schema, imad_mov).unwrap();
        let gate = v.reuse_gate_bit.map_or(0, |g| 1u128 << g);
        let rz_bits: u128 = v
            .operands
            .iter()
            .filter(|op| op.kind == "R" && !op.windows.is_empty() && register_value(op, imad_mov).is_none())
            .filter_map(|op| op.reuse_bit)
            .fold(0, |m, b| m | (1u128 << b));
        assert_ne!(rz_bits, 0, "IMAD.MOV's RZ sources have reuse bits");
        let rz_reused = decode_inst(&schema, 0, 0, imad_mov | gate | rz_bits, false).unwrap();
        assert!(rz_reused.full_sig.contains("MOV"), "{}", rz_reused.full_sig);
        assert!(!rz_reused.accesses.iter().any(|a| a.reuse_flagged), "{:?}", rz_reused.accesses);
        assert_eq!(rz_reused.carrier_move, None, "{}", rz_reused.full_sig);
        assert_eq!(moved(word(0x000fc200078e020b0000000910127224, "IMAD_0224")), None);
        // `STL.64 [R1+0x8], R38` and `STL [R1], R9`.
        assert_eq!(moved(word(0x000fc20000100a000000082601007387, "STL_0387")), local(true, Some(8), 8, Some(38)));
        assert_eq!(moved(word(0x000fc200001008000000000901007387, "STL_0387")), local(true, Some(0), 4, Some(9)));
        // `STL.U16 [UR11+0x1e], R24`: an address that is not R1 plus a literal has no offset.
        assert_eq!(moved(word(0x000fc2000810040b00001e18ff007987, "STL_1987")), local(true, None, 2, Some(24)));
        // `LDL.U16 R20, [R10+0x6]`, then with its base set to R1, and then with the offset -0x8.
        let ldl = word(0x000fc20000100400000006000a147983, "LDL_0983");
        assert_eq!(moved(ldl), local(false, None, 2, Some(20)));
        let ldl_r1 = (ldl & !(0xffu128 << 24)) | (1u128 << 24);
        assert_eq!(moved(ldl_r1), local(false, Some(6), 2, Some(20)));
        let ldl_neg = (ldl_r1 & !(0xff_ffffu128 << 40)) | (0xff_fff8u128 << 40);
        assert_eq!(moved(ldl_neg), local(false, None, 2, Some(20)));
    }
}
