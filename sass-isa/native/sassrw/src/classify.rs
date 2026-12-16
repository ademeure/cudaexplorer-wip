//! Native SASS operand R/W classifier matching `sass_rw.py` and `sass_rw_rules.py`.

use crate::format::SrwStore;
use crate::parse::{
    form_key, has_cx_handle_before, is_pred_tok, is_reg_tok, operand_reg_tokens, operand_shape,
    parse_inst, posset_str, rw_key, find_reg_matches, text_in_domain, OperandRegTok, RegId,
    RegKind, RegMatch, MAX_REG_NUM,
};
use rustc_hash::FxHashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Tier {
    None = 0,
    Synth = 1,
    Learned = 2,
    Rule = 3,
    Guess = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ClassifyStatus {
    Ok = 0,
    NeedLearned = 1,
}

#[derive(Clone, Debug)]
pub struct RwResult {
    pub status: ClassifyStatus,
    pub reads: FxHashSet<RegId>,
    pub writes: FxHashSet<RegId>,
    pub unknown: bool,
    pub barrier: bool,
    pub guessed: bool,
    pub tier: Tier,
    pub misaligned_key: Option<String>,
}

impl RwResult {
    fn new() -> Self {
        Self {
            status: ClassifyStatus::Ok,
            reads: FxHashSet::default(),
            writes: FxHashSet::default(),
            unknown: false,
            barrier: false,
            guessed: false,
            tier: Tier::None,
            misaligned_key: None,
        }
    }

    /// Python answers this row: the bridge reads status 1 and calls `_classify_py`.
    fn handed() -> Self {
        let mut rw = Self::new();
        rw.status = ClassifyStatus::NeedLearned;
        rw
    }
}

/// The widest MMA oracle width the port takes from the image. A register base is at most
/// `MAX_REG_NUM` (parse::text_in_domain), so base + width stays within the u16 register
/// numbers; a wider entry hands the row to Python.
pub const MAX_IMAGE_WIDTH: u16 = (u16::MAX as u32 - MAX_REG_NUM) as u16;

/// Adds `width` units from `num` to `set`. Every caller's width is proven to keep the span
/// inside the u16 numbers (parse::MAX_REG_NUM says how), so the checked add never drops one.
#[inline]
fn add_reg_span(set: &mut FxHashSet<RegId>, kind: RegKind, num: Option<u16>, width: u16) {
    let Some(base) = num else {
        return;
    };
    debug_assert!(u32::from(base) + u32::from(width) <= 1 << 16, "a span past R65535");
    for i in 0..width {
        if let Some(n) = base.checked_add(i) {
            set.insert(RegId::new(kind, n));
        }
    }
}

fn regs_in_into(tok: &str, width: u16, ur_width: u16, out: &mut FxHashSet<RegId>) {
    let ur_w = if tok.starts_with("desc[") || tok.starts_with("gdesc[") {
        ur_width.max(2)
    } else {
        ur_width
    };
    let mut matches: Vec<RegMatch> = Vec::new();
    find_reg_matches(tok, &mut matches);
    for m in matches {
        let w = match m.kind {
            RegKind::R => {
                if m.dot64 {
                    2
                } else {
                    width
                }
            }
            RegKind::UR => {
                let mut w = if m.dot64 { 2 } else { ur_w };
                if has_cx_handle_before(tok, m.start) {
                    w = w.max(2);
                }
                w
            }
            RegKind::P | RegKind::UP => 1,
        };
        add_reg_span(out, m.kind, m.num, w);
    }
}

#[inline]
fn is_synth_overlay(root: &str) -> bool {
    matches!(root, "P2R" | "R2P" | "UP2UR" | "UR2UP" | "TLD4")
}

#[inline]
fn synth_skipped(root: &str, mods: &[&str]) -> bool {
    matches!(
        root,
        "CS2UR" | "B2R" | "LDGSTS" | "HGMMA" | "QGMMA" | "IGMMA" | "BGMMA"
    ) || (root == "UTCATOMSWS" && (mods.contains(&"AND") || mods.contains(&"OR")))
}

#[inline]
fn is_learned_skip(root: &str) -> bool {
    matches!(
        root,
        "HGMMA"
            | "QGMMA"
            | "IGMMA"
            | "BGMMA"
            | "CS2UR"
            | "B2R"
            | "HMMA"
            | "IMMA"
            | "DMMA"
            | "QMMA"
            | "OMMA"
            | "BMMA"
            | "FFMA2"
            | "FADD2"
            | "FMUL2"
            | "F2FP"
            | "SHFL"
            | "UTCQMMA"
            | "UTCOMMA"
            | "UTCATOMSWS"
            | "SYNCS"
            | "UTCHMMA"
            | "UTCIMMA"
            | "UTCCP"
            | "UTCBAR"
            | "ARRIVES"
            | "REDUX"
            | "DADD"
            | "DMUL"
            | "DFMA"
            | "DMNMX"
            | "DSET"
            | "DSETP"
            | "LDG"
            | "STG"
            | "LD"
            | "ST"
            | "ATOM"
            | "LDGSTS"
            | "ATOMG"
            | "ATOMCAS"
            | "RED"
            | "REDG"
            | "LDGMC"
            | "UBLKCP"
            | "UBLKPF"
            | "UBLKRED"
            | "UTMALDG"
            | "UTMASTG"
            | "UTMAREDG"
            | "UTMAPF"
            | "UTMACCTL"
            | "STTM"
            | "STSM"
            | "LDSM"
            | "TEX"
            | "TLD"
            | "TLD4"
            | "TMML"
            | "TXD"
            | "TXQ"
    )
}

#[inline]
fn is_unknown_sticky_root(root: &str) -> bool {
    matches!(root, "TEX" | "TLD" | "TLD4" | "TMML" | "TXD" | "TXQ")
}

#[inline]
fn is_cbank_index_root(root: &str) -> bool {
    matches!(root, "LDCU" | "ULDC" | "CCTL")
}

/// Match `r"^[-~!|]*c\[[^\]]*\]\[\s*UR\d+"`.
fn matches_cbank_index_re(op: &str) -> bool {
    let t = op.trim_start_matches(|c| matches!(c, '-' | '~' | '!' | '|'));
    let Some(rest) = t.strip_prefix("c[") else {
        return false;
    };
    let Some(close) = rest.find(']') else {
        return false;
    };
    let after = &rest[close + 1..];
    let Some(inner) = after.strip_prefix('[') else {
        return false;
    };
    let inner = inner.trim_start();
    let Some(digits) = inner.strip_prefix("UR") else {
        return false;
    };
    digits.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
}

#[inline]
fn is_mma_reg_root(root: &str) -> bool {
    matches!(root, "HMMA" | "IMMA" | "DMMA" | "QMMA" | "OMMA" | "BMMA")
}

#[inline]
fn is_mma_shape_root(root: &str) -> bool {
    matches!(
        root,
        "HGMMA" | "QGMMA" | "IGMMA" | "BGMMA" | "UTCHMMA" | "UTCIMMA" | "UTCQMMA" | "UTCOMMA"
    )
}

fn unknown_default(ops: &[String], rw: &mut RwResult) {
    rw.unknown = true;
    rw.guessed = true;
    let mut i = 0;
    while i < ops.len() && (is_reg_tok(&ops[i]) || is_pred_tok(&ops[i])) {
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        regs_in_into(&ops[i], 1, 1, &mut rw.reads);
        i += 1;
    }
    for op in &ops[i..] {
        regs_in_into(op, 1, 1, &mut rw.reads);
    }
}

fn vec_elem_bits(ty: &str) -> Option<u32> {
    match ty {
        "F32" => Some(32),
        "F16" | "BF16" => Some(16),
        "E4M3" | "E5M2" => Some(8),
        _ => None,
    }
}

fn parse_vec_mod(m: &str) -> Option<(&str, u32)> {
    let xpos = m.find('x')?;
    let head = &m[..xpos];
    let tail = &m[xpos + 1..];
    if head.is_empty() || tail.is_empty() {
        return None;
    }
    let hb = head.as_bytes();
    if !hb[0].is_ascii_uppercase()
        || !hb[1..].iter().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
    {
        return None;
    }
    if !tail.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let count: u32 = tail.parse().ok()?;
    Some((head, count))
}

fn mem_width(mods: &[&str]) -> u16 {
    if mods.contains(&"128") {
        return 4;
    }
    if mods.contains(&"96") {
        return 3;
    }
    if mods.iter().any(|&m| matches!(m, "64" | "F64" | "S64" | "U64")) {
        return 2;
    }
    for &m in mods {
        if let Some((ty, n)) = parse_vec_mod(m) {
            let elem = vec_elem_bits(ty).unwrap_or(32);
            let bits = elem.saturating_mul(n);
            return ((bits.saturating_add(31)) / 32).max(1) as u16;
        }
    }
    1
}

/// Python's `int(s, 0)` on in-domain (ASCII) text: None where Python raises ValueError.
/// It takes one optional sign, a `0x`, `0o` or `0b` prefix with one optional underscore after
/// it, single underscores between digits, and no leading zero on a nonzero decimal. A value
/// above 2^40 saturates there, which leaves every range check a caller makes unchanged.
fn parse_int_base0(s: &str) -> Option<i64> {
    const CAP: u64 = 1 << 40;
    let s = s.trim();
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let b = rest.as_bytes();
    let prefix_radix = if b.len() >= 2 && b[0] == b'0' {
        match b[1] {
            b'x' | b'X' => Some(16),
            b'o' | b'O' => Some(8),
            b'b' | b'B' => Some(2),
            _ => None,
        }
    } else {
        None
    };
    let (radix, mut digits) = match prefix_radix {
        Some(r) => (r, &b[2..]),
        None => (10u32, b),
    };
    if prefix_radix.is_some() {
        if let Some(after) = digits.strip_prefix(b"_") {
            digits = after;
        }
    }
    if digits.is_empty() {
        return None;
    }
    let mut value: u64 = 0;
    // True at the start, so a leading underscore is refused, as Python does.
    let mut last_was_underscore = true;
    for &c in digits {
        if c == b'_' {
            if last_was_underscore {
                return None;
            }
            last_was_underscore = true;
            continue;
        }
        let d = (c as char).to_digit(radix)?;
        value = (value * u64::from(radix) + u64::from(d)).min(CAP);
        last_was_underscore = false;
    }
    if last_was_underscore {
        return None;
    }
    // A decimal that starts with 0 must be all zeros ("00" and "0_0" are 0, "01" raises).
    if prefix_radix.is_none() && digits[0] == b'0' && value != 0 {
        return None;
    }
    let value = value as i64;
    Some(if neg { -value } else { value })
}

fn load256_mask(mods: &[&str], ops: &[String]) -> Option<u8> {
    if !mods.contains(&"256")
        || ops.len() != 4
        || !ops[..2].iter().all(|op| is_reg_tok(op))
        || !(ops[2].starts_with('[') || ops[2].starts_with("desc["))
    {
        return None;
    }
    let mask = parse_int_base0(&ops[3])?;
    if (0..=255).contains(&mask) {
        Some(mask as u8)
    } else {
        None
    }
}

#[inline]
fn gaddr_w(op: &str, mods: &[&str]) -> u16 {
    if mods.contains(&"E") || op.contains(".64") {
        2
    } else {
        1
    }
}

fn rule_std(
    ops: &[String],
    rw: &mut RwResult,
    dest_w: u16,
    src_w: u16,
    n_dests: usize,
    lead_pred_dests: usize,
    ur_src_w: u16,
) {
    let mut i = 0usize;
    for _ in 0..lead_pred_dests {
        if i < ops.len() && is_pred_tok(&ops[i]) {
            regs_in_into(&ops[i], 1, 1, &mut rw.writes);
            i += 1;
        }
    }
    for _ in 0..n_dests {
        if i < ops.len() {
            regs_in_into(&ops[i], dest_w, dest_w, &mut rw.writes);
            i += 1;
        }
    }
    for op in &ops[i..] {
        regs_in_into(op, src_w, ur_src_w, &mut rw.reads);
    }
}

fn rule_load(mods: &[&str], ops: &[String], rw: &mut RwResult, gaddr: bool, uaddr64: bool) {
    let w = mem_width(mods);
    let mut i = 0usize;
    if ops.len() >= 2 && is_pred_tok(&ops[0]) && is_reg_tok(&ops[1]) {
        regs_in_into(&ops[0], 1, 1, &mut rw.writes);
        regs_in_into(&ops[1], w, w, &mut rw.writes);
        i = 2;
    } else if mods.contains(&"256") {
        let mask = if gaddr { load256_mask(mods, ops) } else { None };
        let (w0, w1) = match mask {
            None => (4, 4),
            Some(m) => (
                ((m >> 4).count_ones() as u16).max(1),
                ((m & 15).count_ones() as u16).max(1),
            ),
        };
        while i < ops.len()
            && !ops[i].starts_with('[')
            && !ops[i].starts_with("desc[")
            && is_reg_tok(&ops[i])
        {
            let dw = if i == 0 {
                w0
            } else if i == 1 {
                w1
            } else {
                4
            };
            regs_in_into(&ops[i], dw, dw, &mut rw.writes);
            i += 1;
        }
    } else if !ops.is_empty() {
        regs_in_into(&ops[0], w, w, &mut rw.writes);
        i = 1;
    }
    let mut saw_bracket = false;
    for op in &ops[i..] {
        if op.starts_with("desc[") {
            regs_in_into(op, 1, 2, &mut rw.reads);
            saw_bracket = true;
        } else if op.starts_with('[') {
            let aw = if gaddr { gaddr_w(op, mods) } else { 1 };
            let urw = if uaddr64 { 2 } else { aw };
            regs_in_into(op, aw, urw, &mut rw.reads);
            saw_bracket = true;
        } else {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
    if saw_bracket {
        if let Some(last) = ops.last() {
            if is_pred_tok(last) {
                regs_in_into(last, 1, 1, &mut rw.writes);
            }
        }
    }
}

fn rule_ldcu(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    rule_load(mods, ops, rw, false, true);
    let is_texunpack = (mods.len() == 1 && mods[0] == "TEXUNPACK")
        || (mods.len() == 2
            && ((mods[0] == "64" && mods[1] == "TEXUNPACK")
                || (mods[0] == "TEXUNPACK" && mods[1] == "64")));
    if is_texunpack && !ops.is_empty() && is_reg_tok(&ops[0]) {
        let w = 2 * mem_width(mods);
        regs_in_into(&ops[0], w, w, &mut rw.writes);
    }
}

fn rule_store(mods: &[&str], ops: &[String], rw: &mut RwResult, gaddr: bool) {
    let w = mem_width(mods);
    if ops.is_empty() {
        return;
    }
    if mods.contains(&"256") {
        for op in ops {
            if op.starts_with("desc[") {
                regs_in_into(op, 1, 2, &mut rw.reads);
            } else if op.starts_with('[') {
                let aw = if gaddr { gaddr_w(op, mods) } else { 1 };
                regs_in_into(op, aw, aw, &mut rw.reads);
            } else {
                regs_in_into(op, 4, 4, &mut rw.reads);
            }
        }
        return;
    }
    for op in &ops[..ops.len() - 1] {
        if op.starts_with("desc[") {
            regs_in_into(op, 1, 2, &mut rw.reads);
        } else if op.starts_with('[') {
            let aw = if gaddr { gaddr_w(op, mods) } else { 1 };
            regs_in_into(op, aw, aw, &mut rw.reads);
        } else {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
    if let Some(last) = ops.last() {
        regs_in_into(last, w, w, &mut rw.reads);
    }
}

fn rule_ldgsts(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    if ops.is_empty() {
        return;
    }
    let has_desc = ops.iter().any(|o| o.starts_with("desc["));
    let mut nbr = 0usize;
    for op in ops {
        if op.starts_with("desc[") {
            regs_in_into(op, 1, 2, &mut rw.reads);
        } else if op.starts_with('[') {
            nbr += 1;
            let uw = if nbr == 2 { gaddr_w(op, mods) } else { 1 };
            let urw = if nbr == 1 {
                if has_desc {
                    3
                } else {
                    2
                }
            } else {
                uw
            };
            regs_in_into(op, uw, urw, &mut rw.reads);
        } else {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
}

fn rule_ublkcp(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let counted = mods.contains(&"COUNTED");
    let mut nbr = 0usize;
    let mut nsize = 0usize;
    for op in ops {
        if op.starts_with('[') {
            nbr += 1;
            let w = if nbr == 1 {
                if counted {
                    4
                } else {
                    2
                }
            } else if mods.len() >= 2 && mods[0] == "G" && mods[1] == "S" {
                1
            } else {
                2
            };
            regs_in_into(op, w, w, &mut rw.reads);
        } else if op.starts_with("UR") && nsize == 0 {
            nsize += 1;
            regs_in_into(op, 1, 1, &mut rw.reads);
        } else {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
}

fn fullmatch_reg_zt(s: &str, prefix: &[u8]) -> bool {
    let Some(rest) = s.as_bytes().strip_prefix(prefix) else {
        return false;
    };
    rest == b"Z" || (!rest.is_empty() && rest.iter().all(|c| c.is_ascii_digit()))
}

fn fullmatch_reg_digits_only(s: &str, prefix: &[u8]) -> bool {
    let Some(rest) = s.as_bytes().strip_prefix(prefix) else {
        return false;
    };
    !rest.is_empty() && rest.iter().all(|c| c.is_ascii_digit())
}

fn fullmatch_hex_imm(s: &str) -> bool {
    let Some(rest) = s.as_bytes().strip_prefix(b"0x") else {
        return false;
    };
    !rest.is_empty() && rest.iter().all(|c| c.is_ascii_hexdigit())
}

fn fullmatch_reg_bracket_opt_off(s: &str, open_prefix: &[u8]) -> bool {
    let b = s.as_bytes();
    if !b.starts_with(open_prefix) || !b.ends_with(b"]") {
        return false;
    }
    let inner = &s[open_prefix.len()..s.len() - 1];
    if let Some(ppos) = inner.find('+') {
        let reg_part = &inner[..ppos];
        let off_part = &inner[ppos + 1..];
        let reg_ok = reg_part == "Z"
            || (!reg_part.is_empty() && reg_part.bytes().all(|c| c.is_ascii_digit()));
        let off_rest = off_part.strip_prefix('-').unwrap_or(off_part);
        reg_ok && fullmatch_hex_imm(off_rest)
    } else {
        inner == "Z" || (!inner.is_empty() && inner.bytes().all(|c| c.is_ascii_digit()))
    }
}

fn fullmatch_ur_bracket_opt_off(s: &str) -> bool {
    fullmatch_reg_bracket_opt_off(s, b"[UR")
}

fn fullmatch_r_bracket_opt_off(s: &str) -> bool {
    fullmatch_reg_bracket_opt_off(s, b"[R")
}

fn fullmatch_desc_ur(s: &str) -> bool {
    let Some(inner) = s.strip_prefix("desc[UR").and_then(|r| r.strip_suffix(']')) else {
        return false;
    };
    inner == "Z" || (!inner.is_empty() && inner.bytes().all(|c| c.is_ascii_digit()))
}

fn rule_ublkpf(mods: &[&str], ops: &[String], rw: &mut RwResult, want_mod: &str) {
    if !(mods == [want_mod]
        && (ops.len() == 2 || ops.len() == 3)
        && fullmatch_ur_bracket_opt_off(&ops[0])
        && fullmatch_reg_zt(&ops[1], b"UR")
        && (ops.len() == 2 || fullmatch_desc_ur(&ops[2])))
    {
        unknown_default(ops, rw);
        return;
    }
    regs_in_into(&ops[0], 1, 2, &mut rw.reads);
    regs_in_into(&ops[1], 1, 1, &mut rw.reads);
    if ops.len() == 3 {
        regs_in_into(&ops[2], 1, 2, &mut rw.reads);
    }
}

/// sass_rw_rules._ublkred: UBLKRED [dst], [src], URsize[, desc[URd]]. The first address is a pair,
/// or four registers under .COUNTED; the second address and the size are one register each; the
/// descriptor is a pair. It writes no register, and any other shape takes the unknown default.
fn rule_ublkred(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    if !((ops.len() == 3 || ops.len() == 4)
        && fullmatch_ur_bracket_opt_off(&ops[0])
        && fullmatch_ur_bracket_opt_off(&ops[1])
        && fullmatch_reg_zt(&ops[2], b"UR")
        && (ops.len() == 3 || fullmatch_desc_ur(&ops[3])))
    {
        unknown_default(ops, rw);
        return;
    }
    let first = if mods.contains(&"COUNTED") { 4 } else { 2 };
    regs_in_into(&ops[0], 1, first, &mut rw.reads);
    regs_in_into(&ops[1], 1, 1, &mut rw.reads);
    regs_in_into(&ops[2], 1, 1, &mut rw.reads);
    if ops.len() == 4 {
        regs_in_into(&ops[3], 1, 2, &mut rw.reads);
    }
}

fn rule_frnd(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let w = if mods.contains(&"F64") { 2 } else { 1 };
    if !ops.is_empty() {
        regs_in_into(&ops[0], w, w, &mut rw.writes);
        for op in &ops[1..] {
            regs_in_into(op, w, w, &mut rw.reads);
        }
    }
}

fn rule_usel(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let w = if mods.contains(&"64") { 2 } else { 1 };
    if !ops.is_empty() {
        regs_in_into(&ops[0], 1, w, &mut rw.writes);
        for op in &ops[1..] {
            regs_in_into(op, 1, w, &mut rw.reads);
        }
    }
}

fn rule_atom(mods: &[&str], ops: &[String], rw: &mut RwResult, gaddr: bool, cas_run: bool) {
    let mut w = mem_width(mods);
    if mods.iter().any(|&m| matches!(m, "F64" | "U64" | "S64" | "64")) {
        w = w.max(2);
    }
    let dw = if mods.contains(&"TRANS64") { w.max(2) } else { w };
    let mut i = 0usize;
    let npred = 1;
    while i < npred && i < ops.len() && is_pred_tok(&ops[i]) {
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        i += 1;
    }
    if i < ops.len() && !ops[i].starts_with('[') && is_reg_tok(&ops[i]) {
        regs_in_into(&ops[i], dw, dw, &mut rw.writes);
        i += 1;
    }
    let mut cas = cas_run && mods.contains(&"CAS");
    for op in &ops[i..] {
        if op.starts_with("desc[") {
            regs_in_into(op, 1, 2, &mut rw.reads);
        } else if op.starts_with('[') {
            let aw = if gaddr { gaddr_w(op, mods) } else { 1 };
            regs_in_into(op, aw, aw, &mut rw.reads);
        } else if cas {
            regs_in_into(op, 2 * w, 2 * w, &mut rw.reads);
            cas = false;
        } else {
            regs_in_into(op, w, w, &mut rw.reads);
        }
    }
}

fn rule_red(mods: &[&str], ops: &[String], rw: &mut RwResult, gaddr: bool) {
    let mut w = mem_width(mods);
    if mods.iter().any(|&m| matches!(m, "F64" | "U64" | "S64")) {
        w = w.max(2);
    }
    for op in ops {
        if op.starts_with("desc[") {
            regs_in_into(op, 1, 2, &mut rw.reads);
        } else if op.starts_with('[') {
            let aw = if gaddr { gaddr_w(op, mods) } else { 1 };
            regs_in_into(op, aw, aw, &mut rw.reads);
        } else {
            regs_in_into(op, w, w, &mut rw.reads);
        }
    }
}

fn rule_imad(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let wide = mods.contains(&"WIDE");
    let hi = mods.contains(&"HI");
    let dw = if wide { 2 } else { 1 };
    let mut i = 0usize;
    if !ops.is_empty() {
        regs_in_into(&ops[0], dw, dw, &mut rw.writes);
        i = 1;
    }
    while i < ops.len() && is_pred_tok(&ops[i]) {
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        i += 1;
    }
    let srcs = &ops[i..];
    for (j, op) in srcs.iter().enumerate() {
        let is_last_reg = j + 1 == srcs.len() || srcs[j + 1..].iter().all(|t| is_pred_tok(t));
        if is_pred_tok(op) {
            regs_in_into(op, 1, 1, &mut rw.reads);
        } else if (wide || hi) && is_reg_tok(op) && is_last_reg {
            regs_in_into(op, 2, 2, &mut rw.reads);
        } else {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
}

fn rule_alu64(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let w = if mods.iter().any(|&m| matches!(m, "S64" | "U64" | "64" | "F64")) {
        2
    } else {
        1
    };
    let mut n_reg = 0usize;
    for op in ops {
        if is_pred_tok(op) {
            if n_reg <= 1 {
                regs_in_into(op, 1, 1, &mut rw.writes);
            } else {
                regs_in_into(op, 1, 1, &mut rw.reads);
            }
        } else if is_reg_tok(op) {
            if n_reg == 0 {
                regs_in_into(op, w, w, &mut rw.writes);
            } else {
                regs_in_into(op, w, w, &mut rw.reads);
            }
            n_reg += 1;
        } else {
            regs_in_into(op, w, w, &mut rw.reads);
            n_reg = n_reg.max(2);
        }
    }
}

fn rule_iadd3(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let w = if mods.contains(&"64") { 2 } else { 1 };
    let mut i = 0usize;
    if !ops.is_empty() {
        regs_in_into(&ops[0], w, w, &mut rw.writes);
        i = 1;
    }
    while i < ops.len() && is_pred_tok(&ops[i]) {
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        i += 1;
    }
    for op in &ops[i..] {
        regs_in_into(op, w, w, &mut rw.reads);
    }
}

fn rule_ffma2(ops: &[String], rw: &mut RwResult) {
    if !ops.is_empty() {
        regs_in_into(&ops[0], 2, 2, &mut rw.writes);
        for op in &ops[1..] {
            let w = if op.contains(".F32x2") { 2 } else { 1 };
            regs_in_into(op, w, w, &mut rw.reads);
        }
    }
}

/// `_pred_mask`: the last hex operand, else 0x7f. Callers read bits 0 to 6 only, and the
/// last two hex digits hold them, so a literal of any width gives Python's bits.
fn pred_mask(ops: &[String]) -> u32 {
    for tok in ops.iter().rev() {
        if fullmatch_hex_imm(tok) {
            let digits = &tok[2..];
            let low = &digits[digits.len().saturating_sub(2)..];
            return u32::from_str_radix(low, 16).unwrap_or(0);
        }
    }
    0x7F
}

fn rule_r2p(ops: &[String], rw: &mut RwResult) {
    let mask = pred_mask(ops);
    for i in 0..7u16 {
        if (mask & (1 << i)) != 0 {
            rw.writes.insert(RegId::new(RegKind::P, i));
        }
    }
    for op in ops {
        regs_in_into(op, 1, 1, &mut rw.reads);
    }
}

fn rule_p2r(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    if !ops.is_empty() {
        regs_in_into(&ops[0], 1, 1, &mut rw.writes);
        for op in &ops[1..] {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
    if !mods.iter().any(|&b| matches!(b, "B1" | "B2" | "B3")) {
        let mask = pred_mask(ops);
        for i in 0..7u16 {
            if (mask & (1 << i)) != 0 {
                rw.reads.insert(RegId::new(RegKind::P, i));
            }
        }
    }
}

fn mma_shape(mods: &[&str]) -> Option<(u32, u32, u32)> {
    for &md in mods {
        if let Some((m, n, k)) = parse_3d_shape(md) {
            return Some((m, n, k));
        }
        let concat = match md {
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
        };
        if concat.is_some() {
            return concat;
        }
    }
    None
}

fn parse_3d_shape(md: &str) -> Option<(u32, u32, u32)> {
    let mut parts = md.split('x');
    let a = parts.next()?;
    let b = parts.next()?;
    let c = parts.next()?;
    if parts.next().is_some()
        || a.is_empty()
        || b.is_empty()
        || c.is_empty()
        || !a.bytes().all(|x| x.is_ascii_digit())
        || !b.bytes().all(|x| x.is_ascii_digit())
        || !c.bytes().all(|x| x.is_ascii_digit())
    {
        return None;
    }
    Some((a.parse().ok()?, b.parse().ok()?, c.parse().ok()?))
}

/// `_mma_oracle_floor`: raises each register operand to the synth tier's width. A width above
/// `MAX_IMAGE_WIDTH` sets status 1 instead, and the caller hands the row to Python.
fn mma_oracle_floor(store: Option<&SrwStore>, opc: &str, ops: &[String], rw: &mut RwResult) {
    let Some(st) = store else {
        return;
    };
    if st.specs_count() == 0 {
        return;
    }
    let shape = operand_shape(ops);
    let root = opc.split('.').next().unwrap_or("");
    let is_reg = is_mma_reg_root(root);
    let shape_no_v = if is_reg {
        String::new()
    } else {
        shape.replace('V', "")
    };
    let Some(fl) = st.mma_oracle_widths(is_reg, opc, &shape_no_v) else {
        return;
    };
    if fl.is_empty() {
        return;
    }
    if fl.iter().any(|&(_, ow, or)| ow > MAX_IMAGE_WIDTH || or > MAX_IMAGE_WIDTH) {
        rw.status = ClassifyStatus::NeedLearned;
        return;
    }
    let mut k = 0u8;
    for (op, ch) in ops.iter().zip(shape.bytes()) {
        if ch != b'R' && ch != b'U' {
            continue;
        }
        if let Some(&(_, ow, or)) = fl.iter().find(|&&(ord, _, _)| ord == k) {
            if ow > 0 && k == 0 {
                regs_in_into(op, ow, ow, &mut rw.writes);
            }
            if or > 0 {
                regs_in_into(op, or, or, &mut rw.reads);
            }
        }
        k = k.saturating_add(1);
    }
}

/// `_densemma` without its `_mma_oracle_floor` call, which `apply_rule` makes after it. The
/// rule only adds to the sets, so the order does not change the answer.
fn rule_densemma(
    root: &str,
    mods: &[&str],
    ops: &[String],
    rw: &mut RwResult,
    in_bits_override: Option<u32>,
) {
    let shp = mma_shape(mods);
    let (acc_bits, mut in_bits) =
        if (root == "DMMA" && shp.is_some()) || mods.contains(&"F64") || mods.contains(&"8x8x4") {
            (64u32, 64u32)
        } else {
            let ab = if mods.contains(&"F16") && !mods.contains(&"F32") {
                16
            } else {
                32
            };
            let ib = if mods
                .iter()
                .any(|&m| matches!(m, "E4M3" | "E5M2" | "S8" | "U8" | "BF8"))
            {
                8
            } else if mods.iter().any(|&m| matches!(m, "S4" | "U4" | "E2M1")) {
                4
            } else if mods.iter().any(|&m| matches!(m, "POPC" | "AND" | "XOR")) {
                1
            } else if mods.contains(&"TF32") {
                32
            } else {
                16
            };
            (ab, ib)
        };
    if let Some(ov) = in_bits_override {
        in_bits = ov;
    }
    if root == "HMMA"
        && in_bits == 16
        && (shp == Some((16, 8, 4)) || (mods.contains(&"SP") && shp == Some((16, 8, 8))))
    {
        in_bits = 32;
    }
    let (dw, aw, bw) = match shp {
        None => {
            let d = if acc_bits < 64 { 4 } else { 8 };
            (d, d, d)
        }
        Some((m, n, k)) => {
            let d = (m * n * acc_bits / 1024).max(1);
            let mut a = (m * k * in_bits / 1024).max(1);
            let mut b = (k * n * in_bits / 1024).max(1);
            if mods.contains(&"SP") {
                a = (a / 2).max(1);
            }
            if root == "HMMA" && (m, n, k) == (8, 8, 4) {
                (d.max(2), 2, 2)
            } else {
                if root == "IMMA" && mods.contains(&"SP") && in_bits == 4 && k == 32 {
                    b = b.max((k * n * 8 / 1024).max(1));
                }
                (d, a, b)
            }
        }
    };
    let bare: Vec<&String> = ops
        .iter()
        .filter(|op| {
            is_reg_tok(op)
                && !op.starts_with("desc")
                && !op.starts_with("gdesc")
                && !op.starts_with("idesc")
                && !op.starts_with('[')
                && !op.starts_with("tmem")
        })
        .collect();
    let mut widths = Vec::with_capacity(5);
    widths.extend_from_slice(&[dw as u16, aw as u16, bw as u16, dw as u16]);
    if mods.contains(&"SP") {
        widths.push(if mods.contains(&"SF") { 2 } else { 1 });
    }
    if let Some(first) = bare.first() {
        regs_in_into(first, widths[0], 1, &mut rw.writes);
        for (idx, op) in bare[1..].iter().enumerate() {
            let w = widths.get(idx + 1).copied().unwrap_or(1);
            regs_in_into(op, w, 1, &mut rw.reads);
        }
    }
    for op in ops {
        if is_pred_tok(op)
            || op.starts_with("desc")
            || op.starts_with("gdesc")
            || op.starts_with("idesc")
        {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
}

fn rule_gmma(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let mut m_ = None;
    let mut n_ = 128u32;
    let mut k_ = 16u32;
    let mut acc_b = 4u32;
    let mut a_bits = 16u32;
    for &md in mods {
        if let Some((m, n, k)) = parse_3d_shape(md) {
            m_ = Some(m);
            n_ = n;
            k_ = k;
        } else if md == "F16" {
            acc_b = 2;
        } else if matches!(md, "E4M3" | "E5M2" | "S8" | "U8") {
            a_bits = 8;
        } else if md == "TF32" {
            a_bits = 32;
        } else if matches!(md, "AND" | "XOR" | "POPC") {
            a_bits = 1;
        }
    }
    let m_val = m_.unwrap_or(64);
    let dw = (m_val * n_ * acc_b / 512).max(1) as u16;
    let aw = (m_val * (k_ * a_bits).max(256) / 4096).max(1) as u16;
    if !ops.is_empty() {
        regs_in_into(&ops[0], dw, 1, &mut rw.writes);
    }
    let has_desc = ops.iter().any(|op| op.starts_with("gdesc"));
    // _gmma_last_bare: the last bare register after operand 0. A loop, not a slice, so an
    // instruction with no operands (`HGMMA`) answers as Python's `ops[1:]` does.
    let mut last_bare_idx = None;
    for (idx, op) in ops.iter().enumerate().skip(1) {
        if is_reg_tok(op) && !op.starts_with("gdesc") && !op.starts_with("desc") {
            last_bare_idx = Some(idx);
        }
    }
    let sp = mods.contains(&"SP");
    let mut after_desc = false;
    let mut c_seen = false;
    for (idx, op) in ops.iter().enumerate().skip(1) {
        if is_reg_tok(op) && !op.starts_with("gdesc") && !op.starts_with("desc") {
            // Python's `toks[0] in rw.writes`: the operand's first register, at width 1, is one
            // D wrote. Only a GMMA with no descriptor asks it.
            let first_in_writes = !has_desc && {
                let mut ms = Vec::new();
                find_reg_matches(op, &mut ms);
                ms.into_iter()
                    .find_map(|m| m.num.map(|n| RegId::new(m.kind, n)))
                    .is_some_and(|r| rw.writes.contains(&r))
            };
            if has_desc && !after_desc {
                regs_in_into(op, aw, 1, &mut rw.reads);
            } else if (after_desc && !c_seen) || first_in_writes {
                c_seen = true;
                regs_in_into(op, dw, 1, &mut rw.reads);
            } else if sp && last_bare_idx == Some(idx) {
                regs_in_into(op, 1, 1, &mut rw.reads);
            } else {
                regs_in_into(op, aw, 1, &mut rw.reads);
            }
        } else if op.starts_with("gdesc") {
            after_desc = true;
            regs_in_into(op, 1, 4, &mut rw.reads);
        } else {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
}

fn rule_utma(mods: &[&str], ops: &[String], rw: &mut RwResult, extra: u16) {
    let mut dims = 1u16;
    for &m in mods {
        if m.len() == 2 && m.as_bytes()[0].is_ascii_digit() && m.as_bytes()[1] == b'D' {
            dims = (m.as_bytes()[0] - b'0') as u16;
        }
    }
    let mut ncoord = dims;
    if mods.contains(&"GATHER4") || (mods.contains(&"SCATTER4") && dims == 2) {
        ncoord += 3;
    }
    let addr_w = if mods.contains(&"TENSOR_GADDR") { 4 } else { 2 };
    let bare_w = 1;
    let mut first_mem = true;
    for op in ops {
        if op.starts_with('[') && first_mem {
            regs_in_into(op, 1, ncoord + extra, &mut rw.reads);
            first_mem = false;
        } else if op.starts_with('[') {
            regs_in_into(op, 1, addr_w, &mut rw.reads);
        } else if op.contains("desc") {
            regs_in_into(op, 1, 2, &mut rw.reads);
        } else {
            regs_in_into(op, 1, bare_w, &mut rw.reads);
        }
    }
}

fn rule_setp(mods: &[&str], ops: &[String], rw: &mut RwResult, mut w: u16, mut urw: u16) {
    if mods.contains(&"U64") || mods.contains(&"S64") {
        w = w.max(2);
        urw = urw.max(2);
    }
    let mut i = 0usize;
    while i < ops.len() && is_pred_tok(&ops[i]) && i < 2 {
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        i += 1;
    }
    for op in &ops[i..] {
        regs_in_into(op, w, urw, &mut rw.reads);
    }
}

fn rule_lop3(ops: &[String], rw: &mut RwResult) {
    let mut i = 0usize;
    if !ops.is_empty() && is_pred_tok(&ops[0]) {
        regs_in_into(&ops[0], 1, 1, &mut rw.writes);
        i = 1;
    }
    if i < ops.len() {
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        i += 1;
    }
    for op in &ops[i..] {
        regs_in_into(op, 1, 1, &mut rw.reads);
    }
}

fn rule_plop3(ops: &[String], rw: &mut RwResult) {
    for op in ops.iter().take(2) {
        regs_in_into(op, 1, 1, &mut rw.writes);
    }
    if ops.len() > 2 {
        for op in &ops[2..] {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
}

fn rule_lea(ops: &[String], rw: &mut RwResult) {
    let mut i = 0usize;
    if !ops.is_empty() {
        regs_in_into(&ops[0], 1, 1, &mut rw.writes);
        i = 1;
    }
    if i < ops.len() && is_pred_tok(&ops[i]) {
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        i += 1;
    }
    for op in &ops[i..] {
        regs_in_into(op, 1, 1, &mut rw.reads);
    }
}

fn rule_shfl(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let sw = if mods.iter().any(|&m| matches!(m, "U64" | "S64" | "64")) {
        2
    } else {
        1
    };
    let mut i = 0usize;
    if !ops.is_empty() && is_pred_tok(&ops[0]) {
        regs_in_into(&ops[0], 1, 1, &mut rw.writes);
        i = 1;
    }
    if i < ops.len() {
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        i += 1;
    }
    for op in &ops[i..] {
        regs_in_into(op, sw, sw, &mut rw.reads);
    }
}

fn rule_match(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let sw = if mods.iter().any(|&m| matches!(m, "U64" | "S64" | "64")) {
        2
    } else {
        1
    };
    let i = if !ops.is_empty() && fullmatch_reg_digits_only(&ops[0], b"P") {
        1
    } else {
        0
    };
    if ops.len() - i == 2 && ops[i..].iter().all(|op| fullmatch_reg_zt(op, b"R")) {
        if i != 0 {
            regs_in_into(&ops[0], 1, 1, &mut rw.writes);
        }
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        regs_in_into(&ops[i + 1], sw, sw, &mut rw.reads);
    } else {
        unknown_default(ops, rw);
    }
}

fn rule_vote(ops: &[String], rw: &mut RwResult) {
    let mut i = 0usize;
    if !ops.is_empty() && is_reg_tok(&ops[0]) {
        regs_in_into(&ops[0], 1, 1, &mut rw.writes);
        i = 1;
    }
    if i < ops.len() && is_pred_tok(&ops[i]) {
        regs_in_into(&ops[i], 1, 1, &mut rw.writes);
        i += 1;
    }
    for op in &ops[i..] {
        regs_in_into(op, 1, 1, &mut rw.reads);
    }
}

fn rule_dbl(ops: &[String], rw: &mut RwResult) {
    if !ops.is_empty() {
        regs_in_into(&ops[0], 2, 2, &mut rw.writes);
        for op in &ops[1..] {
            regs_in_into(op, 2, 2, &mut rw.reads);
        }
    }
}

#[inline]
fn is_cvt_float(t: &str) -> bool {
    matches!(t, "F64" | "F32" | "F16" | "BF16")
}

#[inline]
fn is_cvt_int(t: &str) -> bool {
    matches!(t, "U64" | "S64" | "U32" | "S32" | "U16" | "S16" | "U8" | "S8")
}

fn rule_cvt_mixed(mods: &[&str], ops: &[String], rw: &mut RwResult, float_is_dst: bool) {
    let ft = mods.iter().copied().find(|&t| is_cvt_float(t)).unwrap_or("F32");
    let it = mods.iter().copied().find(|&t| is_cvt_int(t)).unwrap_or("S32");
    let wf = if ft.ends_with("64") { 2 } else { 1 };
    let wi = if it.ends_with("64") { 2 } else { 1 };
    let (w_dst, w_src) = if float_is_dst { (wf, wi) } else { (wi, wf) };
    if !ops.is_empty() {
        regs_in_into(&ops[0], w_dst, w_dst, &mut rw.writes);
        for op in &ops[1..] {
            regs_in_into(op, w_src, w_src, &mut rw.reads);
        }
    }
}

fn rule_cvt(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let mut types = mods.iter().copied().filter(|&t| is_cvt_float(t) || is_cvt_int(t));
    let t0 = types.next();
    let t1 = types.next();
    let w_dst = if t0.is_some_and(|t| t.ends_with("64")) {
        2
    } else {
        1
    };
    let w_src = if t1.is_some_and(|t| t.ends_with("64")) {
        2
    } else {
        1
    };
    if !ops.is_empty() {
        regs_in_into(&ops[0], w_dst, 1, &mut rw.writes);
        for op in &ops[1..] {
            regs_in_into(op, w_src, 1, &mut rw.reads);
        }
    }
}

fn rule_mov(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let w = if mods.contains(&"64") { 2 } else { 1 };
    if !ops.is_empty() {
        regs_in_into(&ops[0], w, w, &mut rw.writes);
        for op in &ops[1..] {
            regs_in_into(op, w, w, &mut rw.reads);
        }
    }
}

fn fullmatch_tex_dim(s: &str) -> bool {
    let s = s.strip_prefix("ARRAY_").unwrap_or(s);
    matches!(s, "1D" | "2D" | "3D" | "CUBE")
}

fn fullmatch_tex_hdr(s: &str) -> bool {
    let rest = if let Some(r) = s.strip_prefix("TEX_HEADER_") {
        r
    } else if let Some(r) = s.strip_prefix("SAMPLER_HEADER_") {
        r
    } else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn rule_tex(ops: &[String], rw: &mut RwResult) {
    rw.unknown = true;
    let mut i = 0usize;
    let mut pred = None;
    // P(\d+|T): PT as well as a numbered predicate.
    if !ops.is_empty() && (ops[0] == "PT" || fullmatch_reg_digits_only(&ops[0], b"P")) {
        pred = Some(&ops[0]);
        i = 1;
    }
    let d0 = i;
    while i < ops.len() && fullmatch_reg_zt(&ops[i], b"R") {
        i += 1;
    }
    let nregs = i - d0;
    let tail_ok = ops[i..].iter().all(|op| {
        fullmatch_reg_zt(op, b"UR")
            || fullmatch_hex_imm(op)
            || fullmatch_tex_dim(op)
            || fullmatch_tex_hdr(op)
    });
    if !(3..=4).contains(&nregs) || !tail_ok {
        unknown_default(ops, rw);
        return;
    }
    if let Some(p) = pred {
        regs_in_into(p, 1, 1, &mut rw.writes);
        regs_in_into(p, 1, 1, &mut rw.reads);
    }
    for op in &ops[d0..d0 + 2] {
        regs_in_into(op, 2, 1, &mut rw.writes);
        regs_in_into(op, 2, 1, &mut rw.reads);
    }
    for op in &ops[d0 + 2..i] {
        regs_in_into(op, 4, 1, &mut rw.reads);
    }
    for op in &ops[i..] {
        regs_in_into(op, 1, 2, &mut rw.reads);
    }
}

fn rule_ldsm(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let mut w = 1u16;
    for &m in mods {
        if matches!(m, "1" | "2" | "4") {
            w = m.parse().unwrap_or(1);
        } else if let Some(rest) = m.strip_prefix('x') {
            if !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()) {
                w = rest.parse().unwrap_or(1);
            }
        }
    }
    if mods.contains(&"STAT") && ops.len() >= 2 && is_reg_tok(&ops[0]) && is_reg_tok(&ops[1]) {
        regs_in_into(&ops[0], 1, 1, &mut rw.writes);
        regs_in_into(&ops[1], w, 1, &mut rw.writes);
        for op in &ops[2..] {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
        return;
    }
    if mods.iter().any(|m| m.starts_with("U4x16P64TO8")) {
        w = w.max(2);
    } else if mods.contains(&"MT1616") {
        w *= 2;
    }
    if !ops.is_empty() {
        regs_in_into(&ops[0], w, 1, &mut rw.writes);
        for op in &ops[1..] {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
}

fn rule_sttm(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let mut base = 1u16;
    let mut x = 1u16;
    for &m in mods {
        if let Some(rest) = m.strip_prefix('x') {
            if !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()) {
                x = rest.parse().unwrap_or(1);
                continue;
            }
        }
        if let Some(inner) = m.strip_prefix("16dp").and_then(|r| r.strip_suffix("bit")) {
            if !inner.is_empty() && inner.bytes().all(|c| c.is_ascii_digit()) {
                let bits: u16 = inner.parse().unwrap_or(64);
                base = (bits / 64).max(1);
                continue;
            }
        }
        if matches!(m, "1" | "2" | "4") {
            base = m.parse().unwrap_or(1);
        }
    }
    if ops.is_empty() {
        return;
    }
    for op in &ops[..ops.len() - 1] {
        regs_in_into(op, 1, 1, &mut rw.reads);
    }
    if let Some(last) = ops.last() {
        regs_in_into(last, base * x, 1, &mut rw.reads);
    }
}

fn rule_cs2r(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let w = if mods.is_empty() || mods.contains(&"64") {
        2
    } else {
        1
    };
    if !ops.is_empty() {
        regs_in_into(&ops[0], w, 1, &mut rw.writes);
    }
}

fn rule_cs2ur(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let w = if mods.is_empty() || mods.contains(&"64") {
        2
    } else {
        1
    };
    if !ops.is_empty() {
        regs_in_into(&ops[0], w, w, &mut rw.writes);
    }
}

fn rule_rpcmov(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let w = if mods.contains(&"64") { 2 } else { 1 };
    let rest = if !ops.is_empty() && !ops[0].starts_with("Rpc") {
        regs_in_into(&ops[0], 1, 1, &mut rw.writes);
        regs_in_into(&ops[0], 1, 1, &mut rw.reads);
        &ops[1..]
    } else {
        ops
    };
    for op in rest {
        regs_in_into(op, w, w, &mut rw.reads);
    }
}

fn rule_cctl(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    for (i, op) in ops.iter().enumerate() {
        if i == 0 && is_pred_tok(op) {
            regs_in_into(op, 1, 1, &mut rw.writes);
        } else if op.starts_with('[') {
            let aw = gaddr_w(op, mods);
            regs_in_into(op, aw, aw, &mut rw.reads);
        } else {
            regs_in_into(op, 1, 1, &mut rw.reads);
        }
    }
}

fn rule_sel(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let w = if mods.contains(&"64") { 2 } else { 1 };
    if !ops.is_empty() {
        regs_in_into(&ops[0], w, w, &mut rw.writes);
        for op in &ops[1..] {
            if is_pred_tok(op) {
                regs_in_into(op, 1, 1, &mut rw.reads);
            } else {
                regs_in_into(op, w, w, &mut rw.reads);
            }
        }
    }
}

fn rule_utcmma_scaled(ops: &[String], rw: &mut RwResult) {
    let mut matches = Vec::new();
    for op in ops {
        find_reg_matches(op, &mut matches);
        let ok = if op.contains('[') || op.contains('{') {
            (op.starts_with("gdesc[")
                || op.starts_with("desc[")
                || op.starts_with("tmem[")
                || op.starts_with("idesc["))
                && matches.iter().all(|m| m.kind == RegKind::UR)
        } else {
            is_pred_tok(op) || matches.is_empty()
        };
        if !ok {
            unknown_default(ops, rw);
            return;
        }
    }
    let mut last_real: isize = ops.len() as isize - 1;
    while last_real >= 0 {
        let op = &ops[last_real as usize];
        find_reg_matches(op, &mut matches);
        if is_pred_tok(op) || matches.is_empty() {
            last_real -= 1;
        } else {
            break;
        }
    }
    for (i, op) in ops.iter().enumerate() {
        let uw = if i as isize == last_real && op.starts_with("tmem[") {
            2
        } else {
            1
        };
        regs_in_into(op, 1, uw, &mut rw.reads);
    }
}

fn rule_utc_addr(ops: &[String], rw: &mut RwResult, bare_ur_ok: bool) {
    let mut matches = Vec::new();
    for op in ops {
        find_reg_matches(op, &mut matches);
        let ok = if op.contains('[') || op.contains('{') {
            (op.starts_with('[')
                || op.starts_with("tmem[")
                || op.starts_with("gdesc[")
                || op.starts_with("desc["))
                && matches.iter().all(|m| m.kind == RegKind::UR)
        } else if is_reg_tok(op) {
            bare_ur_ok && matches.iter().all(|m| m.kind == RegKind::UR)
        } else {
            matches.is_empty()
        };
        if !ok {
            unknown_default(ops, rw);
            return;
        }
    }
    for op in ops {
        regs_in_into(op, 1, 1, &mut rw.reads);
    }
}

fn rule_utcatomsws(mods: &[&str], ops: &[String], rw: &mut RwResult) {
    let mut i = 0usize;
    if mods.contains(&"FIND_AND_SET") {
        while i < ops.len() && is_pred_tok(&ops[i]) {
            regs_in_into(&ops[i], 1, 1, &mut rw.writes);
            i += 1;
        }
        if i < ops.len() && is_reg_tok(&ops[i]) {
            regs_in_into(&ops[i], 1, 1, &mut rw.writes);
            i += 1;
        }
    } else if (mods.contains(&"AND") || mods.contains(&"OR"))
        && !ops.is_empty()
        && is_reg_tok(&ops[0])
    {
        let urw = if mods.contains(&"2CTA") { 2 } else { 1 };
        regs_in_into(&ops[0], 1, urw, &mut rw.writes);
        for op in &ops[1..] {
            regs_in_into(op, 1, urw, &mut rw.reads);
        }
        return;
    }
    for op in &ops[i..] {
        regs_in_into(op, 1, 1, &mut rw.reads);
    }
}

/// The `[-~]?` of the `_VA_*_RE` patterns: at most one leading `-` or `~`.
#[inline]
fn strip_va_sign(s: &str) -> &str {
    s.strip_prefix(['-', '~']).unwrap_or(s)
}

/// `_VA_P_RE = !?U?P(\d+|T)`: at most one leading `!`, where `is_pred_tok` strips any number.
fn fullmatch_va_pred(s: &str) -> bool {
    let t = s.strip_prefix('!').unwrap_or(s);
    let Some(rest) = t.strip_prefix("UP").or_else(|| t.strip_prefix('P')) else {
        return false;
    };
    rest == "T" || (!rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()))
}

fn fullmatch_va_reg(s: &str, prefix: &[u8]) -> bool {
    let s = strip_va_sign(s);
    let s = s.strip_prefix('|').unwrap_or(s);
    let Some(rest) = s.as_bytes().strip_prefix(prefix) else {
        return false;
    };
    let after_num = if rest.starts_with(b"Z") {
        &rest[1..]
    } else if !rest.is_empty() && rest[0].is_ascii_digit() {
        let mut j = 1;
        while j < rest.len() && rest[j].is_ascii_digit() {
            j += 1;
        }
        &rest[j..]
    } else {
        return false;
    };
    let after_bar = after_num.strip_prefix(b"|").unwrap_or(after_num);
    if after_bar.is_empty() {
        return true;
    }
    let Ok(tail) = std::str::from_utf8(after_bar) else {
        return false;
    };
    let mut rest = tail;
    while !rest.is_empty() {
        let Some(after_dot) = rest.strip_prefix('.') else {
            return false;
        };
        let next_dot = after_dot.find('.').unwrap_or(after_dot.len());
        let seg = &after_dot[..next_dot];
        if seg.is_empty()
            || !seg
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        {
            return false;
        }
        rest = &after_dot[next_dot..];
    }
    true
}

fn fullmatch_va_imm(s: &str) -> bool {
    let s = s.strip_prefix(['-', '+']).unwrap_or(s);
    if fullmatch_hex_imm(s) || matches!(s, "INF" | "QNAN" | "NAN") {
        return true;
    }
    let b = s.as_bytes();
    if b.is_empty() || !b[0].is_ascii_digit() {
        return false;
    }
    let mut i = 1;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
            i += 1;
        }
        if i >= b.len() || !b[i].is_ascii_digit() {
            return false;
        }
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    i == b.len()
}

fn fullmatch_va_cbank(s: &str) -> bool {
    let s = strip_va_sign(s);
    let s = s.strip_prefix('|').unwrap_or(s);
    let s = s.strip_suffix('|').unwrap_or(s);
    let Some(rest) = s.strip_prefix("c[") else {
        return false;
    };
    let Some(mid) = rest.find("][") else {
        return false;
    };
    let bank = &rest[..mid];
    let after = &rest[mid + 2..];
    let Some(off) = after.strip_suffix(']') else {
        return false;
    };
    fullmatch_hex_imm(bank) && fullmatch_hex_imm(off)
}

fn fullmatch_va_cbank_ridx(s: &str) -> bool {
    let s = strip_va_sign(s);
    let s = s.strip_prefix('|').unwrap_or(s);
    let s = s.strip_suffix('|').unwrap_or(s);
    let Some(rest) = s.strip_prefix("c[") else {
        return false;
    };
    let Some(mid) = rest.find("][") else {
        return false;
    };
    let bank = &rest[..mid];
    let after = &rest[mid + 2..];
    let Some(inner) = after.strip_suffix(']') else {
        return false;
    };
    if !fullmatch_hex_imm(bank) {
        return false;
    }
    let Some(inner) = inner.strip_prefix('R') else {
        return false;
    };
    if let Some(pos) = inner.find(['+', '-']) {
        let r = &inner[..pos];
        let o = &inner[pos + 1..];
        (r == "Z" || (!r.is_empty() && r.bytes().all(|c| c.is_ascii_digit())))
            && fullmatch_hex_imm(o)
    } else {
        inner == "Z" || (!inner.is_empty() && inner.bytes().all(|c| c.is_ascii_digit()))
    }
}

fn fullmatch_va_cbank_ux(s: &str) -> bool {
    let s = strip_va_sign(s);
    let s = s.strip_prefix('|').unwrap_or(s);
    let s = s.strip_suffix('|').unwrap_or(s);
    let Some(rest) = s.strip_prefix("cx[") else {
        return false;
    };
    let Some(mid) = rest.find("][") else {
        return false;
    };
    let ur = &rest[..mid];
    let after = &rest[mid + 2..];
    let Some(off) = after.strip_suffix(']') else {
        return false;
    };
    fullmatch_reg_zt(ur, b"UR") && fullmatch_hex_imm(off)
}

fn va_src_ok(op: &str, uniform: bool) -> bool {
    if fullmatch_va_imm(op) || fullmatch_va_cbank(op) {
        return true;
    }
    if !uniform && (fullmatch_va_cbank_ridx(op) || fullmatch_va_cbank_ux(op)) {
        return true;
    }
    if fullmatch_va_reg(op, b"UR") {
        return true;
    }
    !uniform && fullmatch_va_reg(op, b"R")
}

fn rule_vec_alu(
    mods: &[&str],
    ops: &[String],
    rw: &mut RwResult,
    nsrc_min: usize,
    nsrc_max: usize,
    uniform: bool,
    pdest: bool,
    ptail: bool,
    mods_ok: Option<&[&str]>,
) {
    let dest_ok = if !ops.is_empty() {
        let ok_re = if uniform {
            fullmatch_va_reg(&ops[0], b"UR")
        } else {
            fullmatch_va_reg(&ops[0], b"R")
        };
        ok_re && !ops[0].starts_with(['-', '~', '|'])
    } else {
        false
    };
    if !dest_ok || mods_ok.is_some_and(|ok| !mods.iter().all(|m| ok.contains(m))) {
        unknown_default(ops, rw);
        return;
    }
    let mut i = 1usize;
    let mut pd: Option<&String> = None;
    if pdest && i < ops.len() && fullmatch_reg_digits_only(&ops[i], b"P") {
        pd = Some(&ops[i]);
        i += 1;
    }
    let mut srcs = &ops[i..];
    let mut pt: Option<&String> = None;
    if ptail && !srcs.is_empty() {
        let last = &srcs[srcs.len() - 1];
        if fullmatch_va_pred(last) {
            pt = Some(last);
            srcs = &srcs[..srcs.len() - 1];
        }
    }
    if !(nsrc_min..=nsrc_max).contains(&srcs.len())
        || !srcs.iter().all(|op| va_src_ok(op, uniform))
    {
        unknown_default(ops, rw);
        return;
    }
    regs_in_into(&ops[0], 1, 1, &mut rw.writes);
    if let Some(p) = pd {
        regs_in_into(p, 1, 1, &mut rw.writes);
    }
    for op in srcs {
        let urw = if fullmatch_va_cbank_ux(op) { 2 } else { 1 };
        regs_in_into(op, 1, urw, &mut rw.reads);
    }
    if let Some(p) = pt {
        regs_in_into(p.trim_start_matches('!'), 1, 1, &mut rw.reads);
    }
}

/// One entry of `sass_rw_rules.RULES`: it adds an instruction's reads and writes to `rw`,
/// given its modifiers and operands.
type Rule = fn(&[&str], &[String], &mut RwResult);

/// `sass_rw_rules.RULES.get(root)`: the rule of `root`, or None when Python has none. It is
/// the one list of the rule roots, which both `apply_rule` and `has_rule` read.
fn rule_for(root: &str) -> Option<Rule> {
    let rule: Rule = match root {
        "LDG" | "LD" | "LDG_64" | "LDGDEPBAR" | "LDGMC" => {
            |mods, ops, rw| rule_load(mods, ops, rw, true, false)
        }
        "LDL" | "LDS" | "LDSLK" | "LDLU" | "LDC" => {
            |mods, ops, rw| rule_load(mods, ops, rw, false, false)
        }
        "LDCU" | "ULDC" => rule_ldcu,
        "STG" | "ST" => |mods, ops, rw| rule_store(mods, ops, rw, true),
        "STL" | "STS" | "STSCUL" | "STAS" | "CPASYNC" => {
            |mods, ops, rw| rule_store(mods, ops, rw, false)
        }
        "LDGSTS" => rule_ldgsts,
        "ATOM" | "ATOMG" | "ATOMCAS" => |mods, ops, rw| rule_atom(mods, ops, rw, true, false),
        "ATOMS" => |mods, ops, rw| rule_atom(mods, ops, rw, false, false),
        "SYNCS" => |mods, ops, rw| rule_atom(mods, ops, rw, false, true),
        "RED" | "REDG" => |mods, ops, rw| rule_red(mods, ops, rw, true),
        "LDSM" | "LDSMU" | "LDTM" => rule_ldsm,
        "STSM" | "STTM" => rule_sttm,
        "FFMA2" | "FADD2" | "FMUL2" => |_, ops, rw| rule_ffma2(ops, rw),
        "MOV32I" | "FSEL" | "FMNMX3" | "FADD" | "FMUL" | "FFMA" | "MUFU" | "RRO" | "FCHK"
        | "HADD2" | "HMUL2" | "HFMA2" | "SGXT" | "SHF" | "SHL" | "SHR" | "FLO" | "POPC"
        | "BREV" | "PRMT" | "XMAD" | "BFE" | "BFI" | "ISCADD" | "LDGSTSBAR" | "USGXT"
        | "USHF" | "USHL" | "USHR" | "UFLO" | "UPOPC" | "UBREV" | "UPRMT" | "I2I" | "I2IP"
        | "F2FP" | "TANH" | "RELU" | "VHMNMX" | "IDP" | "QMUL4" | "UFSEL" | "UFADD"
        | "UFMUL" | "UFFMA" | "FHFMA" | "HSET2" | "MOVM" | "S2R" | "S2UR" | "UR2UP"
        | "UP2UR" => |_, ops, rw| rule_std(ops, rw, 1, 1, 1, 0, 1),
        "FMNMX" => |_, ops, rw| {
            rule_std(ops, rw, 1, 1, 1, 0, 1);
            if ops.len() > 1 && is_pred_tok(&ops[1]) {
                regs_in_into(&ops[1], 1, 1, &mut rw.writes);
            }
        },
        "HMNMX2" => |mods, ops, rw| {
            rule_std(ops, rw, 1, 1, 1, 0, 1);
            if mods.contains(&"IS_A") {
                for tok in ops.iter().skip(1).take(2) {
                    if is_pred_tok(tok) {
                        regs_in_into(tok, 1, 1, &mut rw.writes);
                    }
                }
            }
        },
        "IMNMX" | "IMNMX3" | "VIMNMX3" | "UIMNMX" | "VIMNMX" | "UVIMNMX" | "VIADDMNMX"
        | "IADD" | "IMUL" | "IABS" | "UIABS" => rule_alu64,
        "FADD64" | "FFMA64" | "FMUL64" | "DADD" | "DMUL" | "DFMA" | "DMNMX" | "DSET" => {
            |_, ops, rw| rule_dbl(ops, rw)
        }
        "F2I" | "UF2I" => |mods, ops, rw| rule_cvt_mixed(mods, ops, rw, false),
        "I2F" | "I2FP" | "UI2F" | "UI2FP" => |mods, ops, rw| rule_cvt_mixed(mods, ops, rw, true),
        "F2F" | "CVT" => rule_cvt,
        "IMAD" | "UIMAD" => rule_imad,
        "IADD3" | "UIADD3" | "VIADD" | "VIADD3" | "IADD3X" => rule_iadd3,
        "LEA" | "ULEA" | "VILEA" => |_, ops, rw| rule_lea(ops, rw),
        "LOP3" | "ULOP3" | "VILOP3" => |_, ops, rw| rule_lop3(ops, rw),
        "PLOP3" | "UPLOP3" => |_, ops, rw| rule_plop3(ops, rw),
        "ISETP" | "FSETP" | "HSETP2" | "UISETP" | "UFSETP" | "VISETP" => {
            |mods, ops, rw| rule_setp(mods, ops, rw, 1, 1)
        }
        "DSETP" => |mods, ops, rw| rule_setp(mods, ops, rw, 2, 2),
        "SHFL" => rule_shfl,
        "VOTE" | "VOTEU" => |_, ops, rw| rule_vote(ops, rw),
        "MATCH" => rule_match,
        "R2UR" => |_, ops, rw| rule_std(ops, rw, 1, 1, 1, 1, 1),
        "CS2UR" => rule_cs2ur,
        "MOV" | "UMOV" => rule_mov,
        "SEL" => rule_sel,
        "CS2R" => rule_cs2r,
        "R2P" => |_, ops, rw| rule_r2p(ops, rw),
        "P2R" => rule_p2r,
        "BRA" | "JMP" | "KILL" | "NANOSLEEP" | "YIELD" | "WARPSYNC" | "BAR" | "DEPBAR"
        | "MEMBAR" | "ERRBAR" | "CCTLL" | "CCTLT" | "EXIT" | "BPT" | "TRAP" | "PMTRIG"
        | "BSSY" | "BREAK" | "NOP" | "UCGABAR_ARV" | "UCGABAR_WAIT" | "ACQBULK"
        | "ENDCOLLECTIVE" | "FENCE" | "CGAERRBAR" | "ACQSHMINIT" | "PREEXIT"
        | "UTMACMDFLUSH" => |_, ops, rw| {
            for op in ops {
                regs_in_into(op, 1, 1, &mut rw.reads);
            }
        },
        "BRX" | "BRXU" | "JMX" => |_, ops, rw| {
            for op in ops {
                regs_in_into(op, 2, 2, &mut rw.reads);
            }
        },
        "RPCMOV" => rule_rpcmov,
        "CCTL" => rule_cctl,
        "CALL" | "RET" => |_, ops, rw| {
            rw.barrier = true;
            for op in ops {
                regs_in_into(op, 2, 1, &mut rw.reads);
            }
        },
        "UTMALDG" => |mods, ops, rw| rule_utma(mods, ops, rw, 2),
        "UTMASTG" | "UTMAREDG" | "UTMACCTL" => |mods, ops, rw| rule_utma(mods, ops, rw, 1),
        "UTMAPF" => |mods, ops, rw| rule_utma(mods, ops, rw, 0),
        "UBLKCP" => rule_ublkcp,
        "UBLKPF" => |mods, ops, rw| rule_ublkpf(mods, ops, rw, "L2"),
        "UBLKRED" => rule_ublkred,
        "FRND" => rule_frnd,
        "USEL" => rule_usel,
        "TEX" | "TLD" | "TLD4" | "TMML" | "TXD" | "TXQ" => |_, ops, rw| rule_tex(ops, rw),
        "UTCHMMA" | "UTCIMMA" | "UTCQMMA" | "UTCOMMA" => |_, ops, rw| rule_utcmma_scaled(ops, rw),
        "UTCCP" | "ARRIVES" => |_, ops, rw| rule_utc_addr(ops, rw, false),
        "UTCBAR" => |_, ops, rw| rule_utc_addr(ops, rw, true),
        "REDUX" | "CREDUX" => |_, ops, rw| {
            if ops.len() == 2
                && fullmatch_reg_zt(&ops[0], b"UR")
                && fullmatch_reg_zt(&ops[1], b"R")
            {
                regs_in_into(&ops[0], 1, 1, &mut rw.writes);
                regs_in_into(&ops[1], 1, 1, &mut rw.reads);
            } else {
                unknown_default(ops, rw);
            }
        },
        "UTCATOMSWS" => rule_utcatomsws,
        "HGMMA" | "QGMMA" | "IGMMA" | "BGMMA" => rule_gmma,
        // _densemma's root decides some widths, so each MMA root has its own entry.
        "HMMA" => |mods, ops, rw| rule_densemma("HMMA", mods, ops, rw, None),
        "IMMA" => |mods, ops, rw| rule_densemma("IMMA", mods, ops, rw, None),
        "DMMA" => |mods, ops, rw| rule_densemma("DMMA", mods, ops, rw, None),
        "OMMA" => |mods, ops, rw| rule_densemma("OMMA", mods, ops, rw, None),
        "BMMA" => |mods, ops, rw| rule_densemma("BMMA", mods, ops, rw, None),
        "QMMA" => |mods, ops, rw| rule_densemma("QMMA", mods, ops, rw, Some(8)),
        "ELECT" => |mods, ops, rw| {
            if ops.len() == 3
                && mods.is_empty()
                && fullmatch_reg_digits_only(&ops[0], b"P")
                && fullmatch_reg_zt(&ops[1], b"UR")
                && ops[2] == "PT"
            {
                regs_in_into(&ops[0], 1, 1, &mut rw.writes);
                regs_in_into(&ops[1], 1, 1, &mut rw.writes);
            } else {
                unknown_default(ops, rw);
            }
        },
        "USETMAXREG" => |_, ops, rw| {
            if ops.len() == 1 && fullmatch_hex_imm(&ops[0]) {
                // ok
            } else if ops.len() == 2
                && fullmatch_reg_digits_only(&ops[0], b"UP")
                && fullmatch_hex_imm(&ops[1])
            {
                regs_in_into(&ops[0], 1, 1, &mut rw.writes);
            } else {
                unknown_default(ops, rw);
            }
        },
        "UGETNEXTWORKID" => |mods, ops, rw| {
            if mods.iter().all(|&m| matches!(m, "BROADCAST" | "SELFCAST"))
                && ops.len() == 2
                && ops.iter().all(|op| {
                    let Some(inner) = op.strip_prefix("[UR").and_then(|r| r.strip_suffix(']')) else {
                        return false;
                    };
                    inner == "Z" || (!inner.is_empty() && inner.bytes().all(|c| c.is_ascii_digit()))
                })
            {
                for op in ops {
                    regs_in_into(op, 1, 1, &mut rw.reads);
                }
            } else {
                unknown_default(ops, rw);
            }
        },
        "LEPC" => |mods, ops, rw| {
            if ops.len() == 2
                && mods.is_empty()
                && fullmatch_reg_zt(&ops[0], b"R")
                && fullmatch_hex_imm(&ops[1])
            {
                regs_in_into(&ops[0], 2, 1, &mut rw.writes);
            } else {
                unknown_default(ops, rw);
            }
        },
        "QSPC" => |mods, ops, rw| {
            if ops.len() == 3
                && matches!(mods, ["E"] | ["E", "S" | "D" | "G" | "L"])
                && fullmatch_reg_digits_only(&ops[0], b"P")
                && ops[1] == "RZ"
                && fullmatch_r_bracket_opt_off(&ops[2])
            {
                regs_in_into(&ops[0], 1, 1, &mut rw.writes);
                regs_in_into(&ops[2], 2, 1, &mut rw.reads);
            } else {
                unknown_default(ops, rw);
            }
        },
        "B2R" => |mods, ops, rw| {
            if ops.len() == 2
                && mods == ["RESULT"]
                && ops[0] == "RZ"
                && fullmatch_reg_digits_only(&ops[1], b"P")
            {
                regs_in_into(&ops[1], 1, 1, &mut rw.writes);
            } else if ops.len() == 1 && mods == ["RESULT"] && fullmatch_reg_zt(&ops[0], b"R") {
                regs_in_into(&ops[0], 1, 1, &mut rw.writes);
            } else {
                unknown_default(ops, rw);
            }
        },
        "WARPGROUP" => |mods, ops, rw| {
            if (mods == ["ARRIVE"] && ops.is_empty())
                || (mods == ["DEPBAR", "LE"]
                    && ops.len() == 2
                    && ops[0] == "gsb0"
                    && fullmatch_hex_imm(&ops[1]))
            {
                // ok
            } else {
                unknown_default(ops, rw);
            }
        },
        "BMOV" => |mods, ops, rw| {
            if ops.len() == 2
                && mods.contains(&"32")
                && mods.iter().all(|&m| matches!(m, "32" | "CLEAR"))
            {
                if fullmatch_reg_digits_only(&ops[0], b"B") && fullmatch_reg_zt(&ops[1], b"R") {
                    regs_in_into(&ops[1], 1, 1, &mut rw.reads);
                    return;
                }
                if fullmatch_reg_zt(&ops[0], b"R") && fullmatch_reg_digits_only(&ops[1], b"B") {
                    regs_in_into(&ops[0], 1, 1, &mut rw.writes);
                    return;
                }
            }
            unknown_default(ops, rw);
        },
        "BSYNC" => |mods, ops, rw| {
            if mods.iter().all(|&m| matches!(m, "RECONVERGENT" | "RELIABLE"))
                && (1..=2).contains(&ops.len())
                && fullmatch_reg_digits_only(&ops[ops.len() - 1], b"B")
                && (ops.len() == 1 || {
                    let t = ops[0].strip_prefix('!').unwrap_or(&ops[0]);
                    t == "PT" || fullmatch_reg_digits_only(t, b"P")
                })
            {
                if ops.len() == 2 {
                    regs_in_into(ops[0].trim_start_matches('!'), 1, 1, &mut rw.reads);
                }
            } else {
                unknown_default(ops, rw);
            }
        },
        "FSET" => |mods, ops, rw| rule_vec_alu(mods, ops, rw, 2, 2, false, false, true, None),
        "VISET" | "FHADD" | "BMSK" => {
            |mods, ops, rw| rule_vec_alu(mods, ops, rw, 2, 2, false, false, false, None)
        }
        "UBMSK" | "UVIADD" => {
            |mods, ops, rw| rule_vec_alu(mods, ops, rw, 2, 2, true, false, false, None)
        }
        "UF2FP" => |mods, ops, rw| rule_vec_alu(mods, ops, rw, 1, 3, true, false, false, None),
        "UI2IP" => |mods, ops, rw| rule_vec_alu(mods, ops, rw, 3, 3, true, false, false, None),
        "UFRND" => |mods, ops, rw| rule_vec_alu(
            mods,
            ops,
            rw,
            1,
            1,
            true,
            false,
            false,
            Some(&["FTZ", "F16", "BF16", "FLOOR", "CEIL", "TRUNC"]),
        ),
        "UF2IP" => |mods, ops, rw| rule_vec_alu(
            mods,
            ops,
            rw,
            3,
            3,
            true,
            false,
            false,
            Some(&[
                "U8", "S8", "F32", "TRUNC", "NTZ", "RELU", "INVALID1", "INVALID2", "INVALID3",
            ]),
        ),
        "UFSET" => |mods, ops, rw| rule_vec_alu(
            mods,
            ops,
            rw,
            2,
            2,
            true,
            false,
            true,
            Some(&[
                "BF", "F", "LT", "EQ", "LE", "GT", "NE", "GE", "NUM", "NAN", "LTU", "EQU", "LEU",
                "GTU", "NEU", "GEU", "T", "FTZ", "AND", "OR", "XOR", "INVALID3",
            ]),
        ),
        "F2IP" => |mods, ops, rw| rule_vec_alu(mods, ops, rw, 3, 3, false, false, false, None),
        "VABSDIFF" | "VABSDIFF4" => {
            |mods, ops, rw| rule_vec_alu(mods, ops, rw, 3, 3, false, true, false, None)
        }
        "UVIRTCOUNT" => |_, ops, rw| {
            if ops.len() == 1 && (fullmatch_va_imm(&ops[0]) || fullmatch_reg_zt(&ops[0], b"UR")) {
                regs_in_into(&ops[0], 1, 1, &mut rw.reads);
            } else {
                unknown_default(ops, rw);
            }
        },
        "USTGR" => |mods, ops, rw| {
            let mods_ok = mods.contains(&"E")
                && mods.iter().all(|&m| {
                    matches!(
                        m,
                        "E" | "NA"
                            | "EFL2"
                            | "ELL2"
                            | "U8"
                            | "S8"
                            | "U16"
                            | "S16"
                            | "64"
                            | "STRONG"
                            | "MMIO"
                            | "GPU"
                            | "SYS"
                    )
                });
            if ops.len() == 2
                && mods_ok
                && fullmatch_ur_bracket_opt_off(&ops[0])
                && fullmatch_reg_zt(&ops[1], b"UR")
            {
                regs_in_into(&ops[0], 1, 2, &mut rw.reads);
                regs_in_into(&ops[1], 1, mem_width(mods), &mut rw.reads);
            } else {
                unknown_default(ops, rw);
            }
        },
        _ => return None,
    };
    Some(rule)
}

/// Runs the rule of `root` on the instruction, and returns false when Python has none. A
/// register MMA's rule (`_densemma`) ends with `_mma_oracle_floor`, which reads the image, so
/// it runs here after the rule, and it may set status 1.
fn apply_rule(
    store: Option<&SrwStore>,
    opc: &str,
    root: &str,
    mods: &[&str],
    ops: &[String],
    rw: &mut RwResult,
) -> bool {
    let Some(rule) = rule_for(root) else {
        return false;
    };
    rule(mods, ops, rw);
    if is_mma_reg_root(root) {
        mma_oracle_floor(store, opc, ops, rw);
    }
    true
}

/// `root in RULES`.
#[inline]
fn has_rule(root: &str) -> bool {
    rule_for(root).is_some()
}

fn apply_source_forms(
    store: Option<&SrwStore>,
    rw: &mut RwResult,
    root: &str,
    ops: &[String],
    guard: Option<RegId>,
    toks_opt: Option<&[OperandRegTok]>,
) {
    let Some(st) = store else {
        return;
    };
    if st.forms_count() == 0 || rw.writes.is_empty() {
        return;
    }
    let owned_toks;
    let toks = match toks_opt {
        Some(t) => t,
        None => {
            owned_toks = operand_reg_tokens(ops);
            &owned_toks
        }
    };
    let fk = form_key(root, ops, toks);
    let Some(pos) = st.lookup_source_form(&fk) else {
        return;
    };
    if pos.is_empty() {
        return;
    }
    for t in toks {
        if !pos.iter().any(|p| p.op == t.op_idx && p.sub == t.sub_idx) {
            continue;
        }
        let one = t.kind.is_pred();
        let mut val = t.base;
        loop {
            let reg = RegId::new(t.kind, val);
            if !rw.writes.contains(&reg) {
                break;
            }
            let blocked_by_other = toks.iter().any(|o| {
                (o.op_idx, o.sub_idx) != (t.op_idx, t.sub_idx)
                    && o.kind == t.kind
                    && if one { o.base == val } else { o.base <= val }
            });
            if blocked_by_other {
                break;
            }
            if rw.reads.contains(&reg) && guard != Some(reg) {
                rw.writes.remove(&reg);
            }
            if one {
                break;
            }
            let Some(next) = val.checked_add(1) else {
                break;
            };
            val = next;
        }
    }
}

pub fn classify_inst(
    store: Option<&SrwStore>,
    text: &str,
    prefer_rule: bool,
    has_learned: bool,
    apply_forms: bool,
) -> RwResult {
    let mut rw = RwResult::new();
    let parsed = parse_inst(text);
    // Text outside the domain the port is proven on goes to Python (parse::text_in_domain).
    if !text_in_domain(text, &parsed) {
        rw.status = ClassifyStatus::NeedLearned;
        return rw;
    }
    if let Some(g) = parsed.guard {
        rw.reads.insert(g);
    }
    if parsed.opc.is_empty() {
        rw.tier = Tier::None;
        return rw;
    }
    let root = parsed.root;
    let mods = &parsed.mods;
    let ops = &parsed.ops;

    if matches!(root, "LDG" | "LD" | "LDG_64" | "LDGDEPBAR" | "LDGMC")
        && load256_mask(mods, ops).is_some()
    {
        rule_load(mods, ops, &mut rw, true, false);
        rw.tier = Tier::Rule;
        if apply_forms {
            apply_source_forms(store, &mut rw, root, ops, parsed.guard, None);
        }
        return rw;
    }

    let has_synth = store.is_some_and(|s| s.specs_count() > 0);
    let synth_overlay = has_synth && is_synth_overlay(root);
    if synth_overlay {
        let _ = apply_rule(store, parsed.opc, root, mods, ops, &mut rw);
    }

    let can_synth = has_synth && !(prefer_rule && synth_skipped(root, mods));
    let can_learned = has_learned && !is_learned_skip(root);
    let has_barriers = store.is_some_and(|s| s.barriers_count() > 0);

    if can_synth || can_learned || has_barriers {
        let all_toks = operand_reg_tokens(ops);
        let key = rw_key(parsed.opc, ops, all_toks.len());
        if let Some(st) = store {
            if st.contains_barrier(&key) {
                rw.barrier = true;
            }
        }
        let mut spec_entries = None;
        if can_synth {
            if let Some(st) = store {
                let ps = posset_str(&all_toks);
                spec_entries = st.lookup_spec_posset(&key, &ps);
            }
        }
        if spec_entries.is_none() && can_learned {
            rw.status = ClassifyStatus::NeedLearned;
            return rw;
        }
        if let Some(mut entries) = spec_entries {
            let root_in_rules = has_rule(root);
            let mut aligned = true;
            if root_in_rules {
                // Exact set equality: every entry matches a tok, and every tok has an entry.
                if !entries
                    .iter()
                    .all(|e| all_toks.iter().any(|t| t.op_idx == e.op && t.sub_idx == e.sub))
                    || !all_toks
                        .iter()
                        .all(|t| entries.iter().any(|e| e.op == t.op_idx && e.sub == t.sub_idx))
                {
                    aligned = false;
                }
            } else if !entries
                .iter()
                .all(|e| all_toks.iter().any(|t| t.op_idx == e.op && t.sub_idx == e.sub))
            {
                rw.misaligned_key = Some(key);
                unknown_default(ops, &mut rw);
                rw.tier = Tier::Guess;
                return rw;
            }

            if !aligned {
                entries.clear();
            } else {
                let mut covered = Vec::with_capacity(entries.len());
                for e in &entries {
                    let Some(t) = all_toks
                        .iter()
                        .find(|t| t.op_idx == e.op && t.sub_idx == e.sub)
                    else {
                        continue;
                    };
                    if e.w_w == 0 && e.w_r == 0 {
                        // Python counts LEARNED_MISALIGNED once per zero-width entry, and the
                        // bridge counts one per call, so Python answers such a row.
                        return RwResult::handed();
                    }
                    covered.push((e.op, e.sub));
                    let cap: u16 = if t.kind.is_pred() { 1 } else { 256 };
                    let mut w_w = e.w_w;
                    let mut w_r = e.w_r;
                    if t.dot64 && matches!(t.kind, RegKind::R | RegKind::UR) {
                        if w_w > 0 {
                            w_w = w_w.max(2);
                        }
                        if w_r > 0 {
                            w_r = w_r.max(2);
                        }
                    }
                    if is_cbank_index_root(root)
                        && t.kind == RegKind::UR
                        && e.sub == 0
                        && matches_cbank_index_re(&ops[e.op as usize])
                    {
                        w_r = w_r.min(1);
                    }
                    if w_w > 0 {
                        add_reg_span(&mut rw.writes, t.kind, Some(t.base), w_w.min(cap));
                    }
                    if w_r > 0 {
                        add_reg_span(&mut rw.reads, t.kind, Some(t.base), w_r.min(cap));
                    }
                }
                let mut uncov_ops = Vec::new();
                for t in &all_toks {
                    if !covered.contains(&(t.op_idx, t.sub_idx)) {
                        uncov_ops.push(t.op_idx as usize);
                    }
                }
                if !uncov_ops.is_empty() {
                    rw.unknown = true;
                    rw.guessed = true;
                    let mut lead = 0usize;
                    while lead < ops.len() && (is_reg_tok(&ops[lead]) || is_pred_tok(&ops[lead])) {
                        lead += 1;
                    }
                    uncov_ops.sort_unstable();
                    uncov_ops.dedup();
                    for op_i in uncov_ops {
                        let mut units = FxHashSet::default();
                        regs_in_into(&ops[op_i], 1, 1, &mut units);
                        for u in &units {
                            rw.reads.insert(*u);
                        }
                        if op_i < lead {
                            for u in units {
                                rw.writes.insert(u);
                            }
                        }
                    }
                }
                if matches!(root, "CALL" | "RET") {
                    rw.barrier = true;
                }
                if is_mma_reg_root(root) || is_mma_shape_root(root) {
                    mma_oracle_floor(store, parsed.opc, ops, &mut rw);
                    if rw.status == ClassifyStatus::NeedLearned {
                        return RwResult::handed();
                    }
                }
                if is_unknown_sticky_root(root) {
                    rw.unknown = true;
                }
                if rw.guessed {
                    rw.tier = Tier::Guess;
                    return rw;
                }
                rw.tier = Tier::Synth;
                if apply_forms {
                    apply_source_forms(store, &mut rw, root, ops, parsed.guard, Some(&all_toks));
                }
                return rw;
            }
        }
    }

    if !apply_rule(store, parsed.opc, root, mods, ops, &mut rw) {
        unknown_default(ops, &mut rw);
        rw.tier = Tier::Guess;
        return rw;
    }
    if rw.status == ClassifyStatus::NeedLearned {
        // An MMA oracle width the port cannot take (mma_oracle_floor).
        return RwResult::handed();
    }
    if rw.guessed {
        rw.tier = Tier::Guess;
        return rw;
    }
    rw.tier = Tier::Rule;
    if apply_forms {
        apply_source_forms(store, &mut rw, root, ops, parsed.guard, None);
    }
    rw
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(set: &FxHashSet<RegId>) -> Vec<String> {
        let mut v: Vec<String> = set
            .iter()
            .map(|r| format!("{}{}", r.kind().as_str(), r.num()))
            .collect();
        v.sort();
        v
    }

    fn rule_answer(text: &str) -> RwResult {
        let rw = classify_inst(None, text, true, false, true);
        assert_eq!(rw.status, ClassifyStatus::Ok, "{text}");
        rw
    }

    #[test]
    fn the_gate_hands_out_of_domain_text_to_python() {
        for text in [
            "IADD3 R01, R2, R3, RZ",
            "MOV R4096, R1",
            "MOV R65536, R1",
            "@P70000 MOV R1, R2",
            "IADD3\u{1c}R1, R2, R3, RZ",
            "MOV R1, R\u{ff13}",
            "LDSM.16.MT88.x1000 R4, [R2]",
            "LDTM.16dp1024bit.x2 R4, tmem[UR4]",
            "ZZ|X R1, R2",
        ] {
            let rw = classify_inst(None, text, true, false, true);
            assert_eq!(rw.status, ClassifyStatus::NeedLearned, "{text}");
        }
        assert_eq!(names(&rule_answer("MOV R4095, R1").writes), ["R4095"]);
        // A modifier with no lowercase letter is only compared whole, so its digits are free.
        assert_eq!(names(&rule_answer("LDSM.MT1616 R4, [R2]").writes), ["R4", "R5"]);
        assert_eq!(rule_answer("LDSM.16.M816.2 R4, [R2]").tier, Tier::Rule);
        // A `|` outside the opcode is an absolute value, which the keys never hold.
        assert_eq!(rule_answer("FADD R0, |R1|, R2").tier, Tier::Rule);
    }

    #[test]
    fn a_text_past_max_text_len_goes_to_python() {
        // Under `sys.set_int_max_str_digits(640)`, Python's `int(mask, 0)` raises on this
        // 641-zero mask and main uses the widths for an absent mask, where the port read the
        // mask as zero and answered (status Ok) before the length limit.
        let head = "LDG.E.256 R4, R8, [R2.64], ";
        let long = format!("{head}{}", "0".repeat(641));
        let rw = classify_inst(None, &long, true, false, true);
        assert_eq!(rw.status, ClassifyStatus::NeedLearned);
        // A text of exactly MAX_TEXT_LEN bytes is still answered.
        let at = format!("{head}{}", "0".repeat(crate::parse::MAX_TEXT_LEN - head.len()));
        assert_eq!(at.len(), crate::parse::MAX_TEXT_LEN);
        rule_answer(&at);
    }

    #[test]
    fn has_rule_and_apply_rule_read_one_list() {
        for root in ["LDG", "HMMA", "QMMA", "USTGR", "BMOV", "IADD3"] {
            assert!(has_rule(root), "{root}");
        }
        for root in ["ZZ", "RULELESS_X", "", "ldg"] {
            assert!(!has_rule(root), "{root}");
            assert!(!apply_rule(None, root, root, &[], &[], &mut RwResult::new()), "{root}");
        }
    }

    #[test]
    fn the_rules_give_pythons_answers() {
        let rw = rule_answer("HGMMA");
        assert_eq!(rw.tier, Tier::Rule);
        assert!(rw.reads.is_empty() && rw.writes.is_empty());

        let rw = rule_answer("TEX.SCR.LL PT, R4, R6, R8, UR4, 2D, 0x3");
        assert_eq!(rw.tier, Tier::Rule);
        assert_eq!(names(&rw.writes), ["R4", "R5", "R6", "R7"]);
        assert_eq!(
            names(&rw.reads),
            ["R10", "R11", "R4", "R5", "R6", "R7", "R8", "R9", "UR4", "UR5"]
        );

        let rw = rule_answer("R2P PR, R4, 0x100000000");
        assert!(rw.writes.is_empty());
        assert_eq!(names(&rw.reads), ["R4"]);

        let rw = rule_answer("LDG.E.256 R4, R8, [R2.64], 0x3_1");
        assert_eq!(names(&rw.writes), ["R4", "R5", "R8"]);
        let rw = rule_answer("LDG.E.256 R4, R8, [R2.64], --5");
        assert_eq!(names(&rw.writes), ["R10", "R11", "R4", "R5", "R6", "R7", "R8", "R9"]);

        assert_eq!(rule_answer("BMSK R0, --R1, R2").tier, Tier::Guess);
        assert_eq!(rule_answer("FSET R0, R1, R2, !!P0").tier, Tier::Guess);
        assert_eq!(rule_answer("FSET R0, R1, R2, !P0").tier, Tier::Rule);
    }

    #[test]
    fn int_base0_follows_python() {
        assert_eq!(parse_int_base0("0x3_1"), Some(0x31));
        assert_eq!(parse_int_base0("0x_31"), Some(0x31));
        assert_eq!(parse_int_base0("1_0"), Some(10));
        assert_eq!(parse_int_base0("00"), Some(0));
        assert_eq!(parse_int_base0("-0"), Some(0));
        assert_eq!(parse_int_base0("0b101"), Some(5));
        for bad in ["--5", "+-5", "0x-5", "01", "0_1", "1__0", "_1", "1_", "0x", "0x__1", ""] {
            assert_eq!(parse_int_base0(bad), None, "{bad}");
        }
    }
}
