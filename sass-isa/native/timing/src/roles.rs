// Copyright (c) 2026 Aroun Demeure
//! Baked resolver constants, operand role classifier, and SASS text scanners.

use std::collections::{HashMap, HashSet};

use crate::json::Value;

pub const UNITS: &[&str] = &[
    "fmaheavy", "fma", "alu", "uniform", "xu", "fp64", "tensor", "lsu", "adu", "cbu", "tex",
    "misc", "control",
];

pub const PAIR_TABLES: &[&str] = &["lsu_pairs", "half_pairs", "class_b_pairs"];
pub const RATE_FIELDS: &[&str] = &[
    "units", "pipe", "mode", "busy", "cadence", "slots", "peak", "stall_extra", "steer",
];
pub const RATE_META: &[&str] = &[
    "rule", "rule_index", "subpipe", "steered_class_b", "holds_unit", "timing_units",
    "timing_holds",
];
pub const LATENCY_FIELDS: &[&str] = &[
    "raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc", "pred_data", "pred_guard",
    "release", "read_release", "bar_release",
];
pub const OWN_EXACT_FIELDS: &[&str] = &[
    "raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc", "pred_data", "pred_guard",
];
pub const SALIENT: &[&str] = &[
    "WIDE", "HI", "X", "64", "128", "F64", "S64", "U64", "F16", "BF16", "F32", "E8M0", "E4M3",
    "E5M2", "S8", "U8", "MMA", "E8",
];
pub const LEVELS: &[&str] = &["L1", "L2", "DRAM"];

#[inline]
pub fn pipe_unit(s: &str) -> Option<&'static str> {
    match s {
        "pipe_fmaheavy" => Some("fmaheavy"),
        "pipe_fma" => Some("fma"),
        "pipe_alu" => Some("alu"),
        "pipe_uniform" => Some("uniform"),
        "pipe_xu" => Some("xu"),
        "pipe_fp64" => Some("fp64"),
        "pipe_tensor" => Some("tensor"),
        "pipe_lsu" => Some("lsu"),
        "pipe_adu" => Some("adu"),
        "pipe_cbu" => Some("cbu"),
        "pipe_tex" => Some("tex"),
        "pipe_misc" => Some("misc"),
        "pipe_control" => Some("control"),
        _ => None,
    }
}

#[inline]
pub fn is_no_pipe_unit(u: &str) -> bool {
    u == "control"
}

#[inline]
pub fn is_fixed_unit(u: &str) -> bool {
    matches!(u, "fmaheavy" | "fma" | "alu" | "uniform")
}

#[inline]
pub fn is_fixed_read_unit(u: &str) -> bool {
    matches!(u, "alu" | "fma" | "fmaheavy" | "uniform")
}

#[inline]
pub fn is_mma_root(r: &str) -> bool {
    matches!(r, "HMMA" | "IMMA" | "QMMA" | "OMMA" | "BMMA")
}

#[inline]
pub fn is_pred_root(r: &str) -> bool {
    matches!(r, "ISETP" | "FSETP" | "HSETP2" | "PLOP3" | "R2P")
}

#[inline]
pub fn is_upred_root(r: &str) -> bool {
    matches!(r, "UISETP" | "UFSETP" | "UPLOP3" | "UR2UP" | "VOTEU")
}

#[inline]
pub fn is_wide_mod(m: &str) -> bool {
    matches!(m, "64" | "U64" | "S64")
}

#[inline]
pub fn is_convert_root(r: &str) -> bool {
    matches!(
        r,
        "F2F" | "F2I" | "I2F" | "FRND" | "I2I" | "F2IP" | "I2FP" | "F2FP"
    )
}

#[inline]
pub fn is_type_mod(m: &str) -> bool {
    matches!(
        m,
        "F16"
            | "BF16"
            | "F32"
            | "F64"
            | "TF32"
            | "E4M3"
            | "E5M2"
            | "E2M1"
            | "E3M2"
            | "E2M3"
            | "UE8M0"
            | "S8"
            | "U8"
            | "S16"
            | "U16"
            | "S32"
            | "U32"
            | "S64"
            | "U64"
    )
}

#[inline]
pub fn is_atomic_root(r: &str) -> bool {
    matches!(r, "ATOM" | "ATOMG" | "ATOMS" | "RED" | "REDG" | "REDS")
}

#[inline]
pub fn is_atomic_op(m: &str) -> bool {
    matches!(
        m,
        "ADD"
            | "EXCH"
            | "MIN"
            | "MAX"
            | "AND"
            | "OR"
            | "XOR"
            | "INC"
            | "DEC"
            | "CAS"
            | "CAST"
            | "SAFEADD"
            | "POPC"
            | "ARRIVE"
    )
}

#[inline]
pub fn is_atomic_type(m: &str) -> bool {
    is_type_mod(m) || matches!(m, "F16x2" | "BF16x2" | "F16X2" | "BF16X2")
}

#[inline]
pub fn is_policy_mod(m: &str) -> bool {
    matches!(
        m,
        "STRONG"
            | "GPU"
            | "SYS"
            | "NA"
            | "EL"
            | "EF"
            | "EU"
            | "LU"
            | "MMIO"
            | "BYPASS"
            | "ZFILL"
            | "CONSTANT"
            | "LTC64B"
            | "LTC128B"
            | "LTC256B"
            | "PRIVATE"
    )
}

#[inline]
pub fn is_sig_mod(m: &str) -> bool {
    matches!(
        m,
        "256" | "ENL2" | "CAS" | "CAST" | "SPIN" | "64" | "128" | "F64" | "U64" | "S64"
    )
}

#[inline]
pub fn is_measured_status(s: &str) -> bool {
    matches!(s, "CONFIRMED" | "measured")
}

#[inline]
pub fn st_rank(s: Option<&str>) -> i32 {
    match s {
        Some("CONFIRMED") => 3,
        Some("measured") => 2,
        Some("inferred") => 1,
        _ => 0,
    }
}

#[inline]
pub fn adopt_rank(s: Option<&str>) -> i32 {
    match s {
        Some("CONFIRMED") => 6,
        Some("measured") => 5,
        Some("inferred") => 4,
        Some("inherited") => 3,
        Some("assumed") => 2,
        Some("nvidia") => 1,
        _ => 0,
    }
}

#[inline]
pub fn is_spacing_field(k: &str) -> bool {
    matches!(
        k,
        "raw_same"
            | "raw_cross"
            | "raw_far"
            | "raw_d0"
            | "raw_d1"
            | "raw_acc"
            | "pred_data"
            | "pred_guard"
    )
}

#[inline]
pub fn is_harmless_mod(m: &str) -> bool {
    matches!(
        m,
        "E" | "LUT"
            | "FTZ"
            | "RN"
            | "RZ"
            | "RM"
            | "RP"
            | "SAT"
            | "NTZ"
            | "AND"
            | "OR"
            | "XOR"
            | "EX"
            | "GT"
            | "GE"
            | "LT"
            | "LE"
            | "EQ"
            | "NE"
            | "GTU"
            | "GEU"
            | "LTU"
            | "LEU"
            | "EQU"
            | "NEU"
            | "NUM"
            | "NAN"
            | "U32"
            | "S32"
            | "U16"
            | "S16"
    )
}

#[inline]
pub fn is_no_dest_root(r: &str) -> bool {
    matches!(
        r,
        "WARPSYNC"
            | "BRX"
            | "BRXU"
            | "JMX"
            | "JMP"
            | "RET"
            | "CALL"
            | "BAR"
            | "BRA"
            | "EXIT"
            | "KILL"
            | "BREAK"
            | "BSYNC"
            | "BSSY"
            | "NANOSLEEP"
            | "YIELD"
            | "ST"
            | "STG"
            | "STS"
            | "STL"
            | "RED"
            | "REDG"
            | "CCTL"
            | "MEMBAR"
            | "DEPBAR"
            | "NOP"
    )
}

#[inline]
pub fn is_carry_root(r: &str) -> bool {
    matches!(
        r,
        "IADD3" | "IADD" | "LEA" | "IMAD" | "UIADD3" | "ULEA" | "UIMAD" | "VOTE" | "VOTEU"
    )
}

#[inline]
pub fn is_placeholder(r: &str) -> bool {
    matches!(r, "RZ" | "URZ" | "PT" | "UPT")
}

#[inline]
pub fn is_load_root(r: &str) -> bool {
    matches!(r, "LDG" | "LD")
}

#[inline]
pub fn is_own_exact_form(arch: &str, mnemonic: &str) -> bool {
    let e0558 = matches!(
        mnemonic,
        "FADD"
            | "FFMA"
            | "FMUL"
            | "HFMA2"
            | "IADD3"
            | "IMAD"
            | "LEA"
            | "LOP3.LUT"
            | "MOV"
            | "SHF.R.U32.HI"
    );
    match arch {
        "sm_89" => e0558,
        "sm_90a" => e0558 || matches!(mnemonic, "DADD" | "DMUL" | "DFMA"),
        _ => true,
    }
}

pub fn has_own_exact_forms(arch: &str) -> bool {
    matches!(arch, "sm_89" | "sm_90a")
}

pub fn own_exact_rate_forms(arch: &str, cls: &str) -> Option<&'static [&'static str]> {
    if arch == "sm_90a" && cls == "fp64" {
        Some(&[
            "DADD",
            "DADD.RM",
            "DADD.RP",
            "DADD.RZ",
            "DMUL",
            "DMUL.RM",
            "DMUL.RP",
            "DMUL.RZ",
            "DFMA",
            "DFMA.RM",
            "DFMA.RP",
            "DFMA.RZ",
            "DSETP.MIN.AND",
        ])
    } else {
        None
    }
}

#[inline]
pub fn load_width(mnemonic: &str) -> i64 {
    let mut mods = mnemonic.split('.');
    mods.next();
    let mut w = 4i64;
    let mut rank = 99usize;
    for m in mods {
        let (r, val) = match m {
            "256" => (0, 32),
            "128" => (1, 16),
            "64" => (2, 8),
            "U16" => (3, 2),
            "S16" => (4, 2),
            "U8" => (5, 1),
            "S8" => (6, 1),
            _ => continue,
        };
        if r < rank {
            rank = r;
            w = val;
        }
    }
    w
}

#[inline]
pub fn load_lines0(mnemonic: &str) -> i64 {
    let bytes = 32 * load_width(mnemonic);
    let lines = (bytes + 127) / 128;
    lines.max(1)
}

#[inline]
pub fn reg_kind(reg: &str) -> &'static str {
    if reg.starts_with("UP") {
        "UP"
    } else if reg.starts_with("UR") {
        "UR"
    } else if reg.starts_with('P') {
        "P"
    } else {
        "R"
    }
}

#[inline]
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[inline]
fn prev_is_word(s: &str, byte_idx: usize) -> bool {
    s[..byte_idx].chars().next_back().map_or(false, is_word_char)
}

#[inline]
fn next_is_word(s: &str, byte_idx: usize) -> bool {
    s[byte_idx..].chars().next().map_or(false, is_word_char)
}

#[inline]
pub fn has_cbank_src(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'c' && bytes[i + 1] == b'[' && !prev_is_word(s, i) {
            return true;
        }
        i += 1;
    }
    false
}

pub fn has_ur_src(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b',' {
            let mut j = i + 1;
            while let Some(ch) = s[j..].chars().next() {
                if ch.is_whitespace() {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            if j < bytes.len() && bytes[j] == b'-' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'|' {
                j += 1;
            }
            if s[j..].starts_with("UR") {
                let mut k = j + 2;
                let mut has_digit = false;
                while let Some(ch) = s[k..].chars().next() {
                    if ch.is_ascii_digit() {
                        has_digit = true;
                        k += 1;
                    } else {
                        break;
                    }
                }
                if has_digit && !next_is_word(s, k) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

pub fn has_rz_or_ur_src(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b',' {
            let mut j = i + 1;
            while let Some(ch) = s[j..].chars().next() {
                if ch.is_whitespace() {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            if j < bytes.len() && bytes[j] == b'-' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'|' {
                j += 1;
            }
            if s[j..].starts_with("RZ") && !next_is_word(s, j + 2) {
                return true;
            }
            if s[j..].starts_with("URZ") && !next_is_word(s, j + 3) {
                return true;
            }
            if s[j..].starts_with("UR") {
                let mut k = j + 2;
                let mut has_digit = false;
                while k < bytes.len() && bytes[k].is_ascii_digit() {
                    has_digit = true;
                    k += 1;
                }
                if has_digit && !next_is_word(s, k) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

pub fn has_imm_src_after_comma(s: &str) -> bool {
    // Matches r",\s*-?\|?(?:0x[0-9a-fA-F]+|\d[0-9.]*(?:e[+-]?\d+)?)\b"
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b',' {
            let mut j = i + 1;
            while let Some(ch) = s[j..].chars().next() {
                if ch.is_whitespace() {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            if j < bytes.len() && bytes[j] == b'-' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'|' {
                j += 1;
            }
            if let Some(end) = match_unsigned_num_prefix(&s[j..]) {
                if !next_is_word(s, j + end) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn match_unsigned_num_prefix(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.starts_with(b"0x") && bytes.len() > 2 && bytes[2].is_ascii_hexdigit() {
        let mut k = 3;
        while k < bytes.len() && bytes[k].is_ascii_hexdigit() {
            k += 1;
        }
        return Some(k);
    }
    if bytes.first().map_or(false, |b| b.is_ascii_digit()) {
        let mut k = 1;
        while k < bytes.len() && (bytes[k].is_ascii_digit() || bytes[k] == b'.') {
            k += 1;
        }
        if k < bytes.len() && bytes[k] == b'e' {
            let mut e = k + 1;
            if e < bytes.len() && (bytes[e] == b'+' || bytes[e] == b'-') {
                e += 1;
            }
            if e < bytes.len() && bytes[e].is_ascii_digit() {
                while e < bytes.len() && bytes[e].is_ascii_digit() {
                    e += 1;
                }
                k = e;
            }
        }
        return Some(k);
    }
    None
}

fn match_signed_num_prefix(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let neg = if bytes.first() == Some(&b'-') { 1 } else { 0 };
    if bytes.get(neg..).map_or(false, |r| r.starts_with(b"0x"))
        && bytes.len() > neg + 2
        && bytes[neg + 2].is_ascii_hexdigit()
    {
        let mut k = neg + 3;
        while k < bytes.len() && bytes[k].is_ascii_hexdigit() {
            k += 1;
        }
        return Some(k);
    }
    if bytes.get(neg).map_or(false, |b| b.is_ascii_digit() || *b == b'.') {
        let mut k = neg + 1;
        while k < bytes.len() && (bytes[k].is_ascii_digit() || bytes[k] == b'.') {
            k += 1;
        }
        if k < bytes.len() && bytes[k] == b'e' {
            let mut e = k + 1;
            if e < bytes.len() && (bytes[e] == b'+' || bytes[e] == b'-') {
                e += 1;
            }
            if e < bytes.len() && bytes[e].is_ascii_digit() {
                while e < bytes.len() && bytes[e].is_ascii_digit() {
                    e += 1;
                }
                k = e;
            }
        }
        return Some(k);
    }
    None
}

pub fn has_bubble_src(s: &str) -> bool {
    // Matches r",\s*(?:-?\|?)?(?:RZ|UR\d+|URZ|-?0x[0-9a-fA-F]+|-?[0-9.]+(?:e[+-]?\d+)?)\b"
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b',' {
            let mut j = i + 1;
            while let Some(ch) = s[j..].chars().next() {
                if ch.is_whitespace() {
                    j += ch.len_utf8();
                } else {
                    break;
                }
            }
            if j < bytes.len() && bytes[j] == b'-' {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'|' {
                j += 1;
            }
            if s[j..].starts_with("RZ") && !next_is_word(s, j + 2) {
                return true;
            }
            if s[j..].starts_with("URZ") && !next_is_word(s, j + 3) {
                return true;
            }
            if s[j..].starts_with("UR") {
                let mut k = j + 2;
                let mut has_digit = false;
                while k < bytes.len() && bytes[k].is_ascii_digit() {
                    has_digit = true;
                    k += 1;
                }
                if has_digit && !next_is_word(s, k) {
                    return true;
                }
            }
            if let Some(end) = match_signed_num_prefix(&s[j..]) {
                if !next_is_word(s, j + end) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn fullmatch_bubble_c_op(s: &str) -> bool {
    // r"-?\|?(?:RZ|UR\d+|URZ|-?0x[0-9a-fA-F]+|-?[0-9.]+(?:e[+-]?\d+)?)\|?"
    let mut j = 0;
    let bytes = s.as_bytes();
    if j < bytes.len() && bytes[j] == b'-' {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'|' {
        j += 1;
    }
    let rest = &s[j..];
    let core_len = if rest.starts_with("URZ") {
        3
    } else if rest.starts_with("RZ") {
        2
    } else if rest.starts_with("UR") && rest.len() > 2 && rest.as_bytes()[2].is_ascii_digit() {
        let mut k = 3;
        while k < rest.len() && rest.as_bytes()[k].is_ascii_digit() {
            k += 1;
        }
        k
    } else if let Some(k) = match_signed_num_prefix(rest) {
        k
    } else {
        return false;
    };
    let tail = &rest[core_len..];
    tail.is_empty() || tail == "|"
}

pub fn bubble(rule: &Value, text: Option<&str>) -> Option<bool> {
    if !rule.get("bubble").map_or(false, Value::truthy) {
        return Some(false);
    }
    let bo = rule.get("bubble_operand").and_then(Value::as_str);
    let text = match text {
        Some(t) if !t.is_empty() => t,
        _ => return if bo == Some("imm") { None } else { Some(false) },
    };
    let body = text.split(';').next().unwrap_or("");
    if bo == Some("imm") {
        if has_cbank_src(body) || has_rz_or_ur_src(body) {
            return None;
        }
        return Some(has_imm_src_after_comma(body));
    }
    if bo.unwrap_or("any") == "c" {
        let ops: Vec<&str> = body.split(',').map(str::trim).collect();
        if ops.len() >= 4 && has_cbank_src(ops[ops.len() - 1]) {
            return None;
        }
        return Some(ops.len() >= 4 && fullmatch_bubble_c_op(ops[ops.len() - 1]));
    }
    if has_cbank_src(body) {
        return None;
    }
    Some(has_bubble_src(text))
}

fn fullmatch_r_digits(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 2 && bytes[0] == b'R' && bytes[1..].iter().all(|b| b.is_ascii_digit())
}

fn fullmatch_ur_digits(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 3 && bytes[0] == b'U' && bytes[1] == b'R' && bytes[2..].iter().all(|b| b.is_ascii_digit())
}

fn fullmatch_fp64_imm(s: &str) -> bool {
    // r"[+-]?(?:0x[0-9a-fA-F]+|\d[0-9.]*(?:e[+-]?\d+)?|INF|QNAN|NAN)"
    let s = s.strip_prefix(['+', '-']).unwrap_or(s);
    if matches!(s, "INF" | "QNAN" | "NAN") {
        return true;
    }
    match match_unsigned_num_prefix(s) {
        Some(k) => k == s.len(),
        None => false,
    }
}

pub fn fp64_bubble_kinds(text: &str) -> Option<Vec<(&'static str, char)>> {
    let body = text.split(';').next().unwrap_or("");
    if has_cbank_src(body) {
        return None;
    }
    let mut out = Vec::new();
    let ops = body.split(',').map(str::trim).skip(1);
    for (pos, raw_o) in ['A', 'B', 'C'].into_iter().zip(ops) {
        let o = raw_o.strip_suffix(".reuse").unwrap_or(raw_o);
        let o = o.trim_start_matches('-').trim_matches('|');
        if fullmatch_r_digits(o) {
            continue;
        }
        if o == "RZ" {
            out.push(("rz", pos));
        } else if o == "URZ" || fullmatch_ur_digits(o) {
            out.push(("ur", pos));
        } else if fullmatch_fp64_imm(o) {
            out.push(("imm", pos));
        } else {
            return None;
        }
    }
    Some(out)
}

fn fullmatch_go_reg(s: &str) -> bool {
    let s = s.strip_prefix('-').unwrap_or(s);
    let s = s.strip_prefix('|').unwrap_or(s);
    let s = s.strip_suffix(".reuse").unwrap_or(s);
    let s = s.strip_suffix('|').unwrap_or(s);
    fullmatch_r_digits(s)
}

fn parse_hex_run(s: &str) -> Option<&str> {
    let s = s.strip_prefix("0x")?;
    let n = s.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
    if n == 0 { None } else { Some(&s[n..]) }
}

fn fullmatch_go_imm(s: &str) -> bool {
    let s = s.trim_start();
    if s.is_empty() {
        return true;
    }
    let Some(s) = s.strip_prefix('+') else {
        return false;
    };
    let s = s.trim_start();
    let s = s.strip_prefix('-').unwrap_or(s);
    parse_hex_run(s).map_or(false, |rest| rest.is_empty())
}

pub fn guard_off_sources_timed(root: &str, text: &str, ent: &Value) -> bool {
    let body = text.split(';').next().unwrap_or("");
    let ops: Vec<&str> = body.split(',').map(str::trim).skip(1).collect();
    if ops.is_empty() {
        return false;
    }
    if root == "S2R" {
        return ent
            .get("srs")
            .and_then(Value::as_array)
            .map_or(false, |arr| arr.iter().any(|x| x.as_str() == Some(ops[0])));
    }
    match root {
        "LDG" => {
            if ops.len() != 1 {
                return false;
            }
            let Some(rest) = ops[0].strip_prefix("desc[UR") else {
                return false;
            };
            let n = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if n == 0 {
                return false;
            }
            let Some(rest) = rest[n..].strip_prefix("][R") else {
                return false;
            };
            let n = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if n == 0 {
                return false;
            }
            let rest = &rest[n..];
            let rest = rest.strip_prefix(".reuse").unwrap_or(rest);
            let Some(rest) = rest.strip_prefix(".64") else {
                return false;
            };
            let Some(inner) = rest.strip_suffix(']') else {
                return false;
            };
            fullmatch_go_imm(inner)
        }
        "LDS" => {
            if ops.len() != 1 {
                return false;
            }
            let Some(rest) = ops[0].strip_prefix("[R") else {
                return false;
            };
            let n = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if n == 0 {
                return false;
            }
            let rest = &rest[n..];
            let rest = rest.strip_prefix(".reuse").unwrap_or(rest);
            let Some(inner) = rest.strip_suffix(']') else {
                return false;
            };
            fullmatch_go_imm(inner)
        }
        "LDC" => {
            if ops.len() != 1 {
                return false;
            }
            let Some(rest) = ops[0].strip_prefix("c[") else {
                return false;
            };
            let Some(rest) = parse_hex_run(rest) else {
                return false;
            };
            let Some(rest) = rest.strip_prefix("][") else {
                return false;
            };
            let Some(rest) = parse_hex_run(rest) else {
                return false;
            };
            rest == "]"
        }
        _ => ops.iter().all(|o| fullmatch_go_reg(o)),
    }
}

fn strip_guard_prefix(s: &str) -> &str {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'@') {
        return s;
    }
    let mut j = 1;
    if j < bytes.len() && bytes[j] == b'!' {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'U' {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'P' {
        j += 1;
    } else {
        return s;
    }
    if j < bytes.len() && bytes[j] == b'T' {
        j += 1;
    } else {
        let mut has_d = false;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            has_d = true;
            j += 1;
        }
        if !has_d {
            return s;
        }
    }
    let mut ws = 0usize;
    for ch in s[j..].chars() {
        if ch.is_whitespace() {
            ws += ch.len_utf8();
        } else {
            break;
        }
    }
    if ws == 0 {
        return s;
    }
    &s[j + ws..]
}

pub fn dest_kind(text: Option<&str>) -> Option<&'static str> {
    let text = text?;
    let body = text.split(';').next().unwrap_or("");
    let trimmed = body.trim_start();
    // r"^\s*@!?U?P\w+\s+"
    let after_guard = if let Some(rest) = trimmed.strip_prefix('@') {
        let rest = rest.strip_prefix('!').unwrap_or(rest);
        let rest = rest.strip_prefix('U').unwrap_or(rest);
        if let Some(rest) = rest.strip_prefix('P') {
            let mut k = 0;
            while let Some(ch) = rest[k..].chars().next() {
                if is_word_char(ch) {
                    k += ch.len_utf8();
                } else {
                    break;
                }
            }
            if k > 0 {
                let mut ws = 0;
                while let Some(ch) = rest[k + ws..].chars().next() {
                    if ch.is_whitespace() {
                        ws += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                if ws > 0 { &rest[k + ws..] } else { trimmed }
            } else {
                trimmed
            }
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    let after_guard = after_guard.trim();
    let mut it = after_guard.splitn(2, char::is_whitespace);
    let _op = it.next()?;
    let rest = it.next()?.trim_start();
    if rest.is_empty() {
        return None;
    }
    let d = rest.split(',').next().unwrap_or("").trim();
    if d.starts_with("UR") || d.starts_with("UP") || d.starts_with('R') || d.starts_with('P') {
        Some(reg_kind(d))
    } else {
        None
    }
}

pub fn erase_reg_numbers(text: &str) -> String {
    // r"(?<![\w.])(UR|UP|R|P)\d+\b" -> \1 + "0"
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let pfx_len = if bytes[i..].starts_with(b"UR") || bytes[i..].starts_with(b"UP") {
            2
        } else if bytes[i] == b'R' || bytes[i] == b'P' {
            1
        } else {
            0
        };
        if pfx_len > 0 {
            let prev_ok = text[..i]
                .chars()
                .next_back()
                .map_or(true, |c| !is_word_char(c) && c != '.');
            if prev_ok {
                let mut j = i + pfx_len;
                let mut has_digit = false;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    has_digit = true;
                    j += 1;
                }
                if has_digit && !next_is_word(text, j) {
                    out.push_str(&text[last..i]);
                    out.push_str(&text[i..i + pfx_len]);
                    out.push('0');
                    last = j;
                    i = j;
                    continue;
                }
            }
        }
        i += text[i..].chars().next().map_or(1, char::len_utf8);
    }
    out.push_str(&text[last..]);
    out
}

pub fn split_ops(s: &str) -> Vec<String> {
    if !s.contains(['[', ']', '{', '}', '(', ')']) {
        let mut out: Vec<String> = s.split(',').map(|x| x.trim().to_owned()).collect();
        if out.last().map_or(false, |x| x.is_empty()) {
            out.pop();
        }
        return out;
    }
    let mut out = Vec::new();
    let mut depth: i32 = 0;
    let mut cur = String::new();
    for ch in s.chars() {
        match ch {
            '[' | '{' | '(' => depth += 1,
            ']' | '}' | ')' => depth -= 1,
            _ => {}
        }
        if ch == ',' && depth == 0 {
            out.push(cur.trim().to_owned());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let last = cur.trim();
    if !last.is_empty() {
        out.push(last.to_owned());
    }
    out
}

fn find_opregs(op: &str) -> Vec<(usize, String, &'static str)> {
    // \b(UR|UP|R|P)(\d+|Z|T)\b
    let bytes = op.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let pfx = if bytes[i..].starts_with(b"UR") {
            Some(("UR", 2))
        } else if bytes[i..].starts_with(b"UP") {
            Some(("UP", 2))
        } else if bytes[i] == b'R' {
            Some(("R", 1))
        } else if bytes[i] == b'P' {
            Some(("P", 1))
        } else {
            None
        };
        if let Some((pfx_s, pfx_len)) = pfx {
            if !prev_is_word(op, i) {
                let j0 = i + pfx_len;
                let mut j = j0;
                if j < bytes.len() && (bytes[j] == b'Z' || bytes[j] == b'T') {
                    j += 1;
                } else {
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                }
                if j > j0 && !next_is_word(op, j) {
                    out.push((i, op[i..j].to_owned(), pfx_s));
                    i = j;
                    continue;
                }
            }
        }
        i += op[i..].chars().next().map_or(1, char::len_utf8);
    }
    out
}

pub fn op_tokens(op: &str) -> Vec<(String, &'static str)> {
    let regs = find_opregs(op);
    if !op.contains('[') {
        return regs
            .into_iter()
            .map(|(_, reg, pfx)| {
                let ctx = if pfx == "P" || pfx == "UP" { "P" } else { "D" };
                (reg, ctx)
            })
            .collect();
    }
    let mut spans: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut depth = 0usize;
    let mut start: Option<usize> = None;
    for (i, ch) in op.char_indices() {
        if ch == '[' {
            if depth == 0 {
                start = Some(i);
            }
            depth += 1;
        } else if ch == ']' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                if let Some(s) = start.take() {
                    let ctx = if op[..s].ends_with("desc") || op[..s].ends_with("gdesc") {
                        "X"
                    } else {
                        "A"
                    };
                    spans.push((s, i, ctx));
                }
            }
        }
    }
    regs.into_iter()
        .map(|(pos, reg, pfx)| {
            let ctx = spans
                .iter()
                .find(|&&(s, e, _)| s < pos && pos < e)
                .map(|&(_, _, c)| c)
                .unwrap_or_else(|| if pfx == "P" || pfx == "UP" { "P" } else { "D" });
            (reg, ctx)
        })
        .collect()
}

pub fn has_r_opnd(op: &str) -> bool {
    // r"(?<![\w])R(?:\d+|Z)\b"
    let bytes = op.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'R' && !prev_is_word(op, i) {
            let j0 = i + 1;
            let mut j = j0;
            if j < bytes.len() && bytes[j] == b'Z' {
                j += 1;
            } else {
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
            }
            if j > j0 && !next_is_word(op, j) {
                return true;
            }
        }
        i += op[i..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

pub fn has_r_num_word(op: &str) -> bool {
    // r"\bR\d+"
    let bytes = op.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'R' && !prev_is_word(op, i) {
            if i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                return true;
            }
        }
        i += op[i..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

pub fn find_r_num_in_op(op: &str) -> Option<i64> {
    // r"(?<![\w])R(\d+)\b"
    let bytes = op.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'R' && !prev_is_word(op, i) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && !next_is_word(op, j) {
                if let Ok(n) = op[i + 1..j].parse::<i64>() {
                    return Some(n);
                }
            }
        }
        i += op[i..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

#[derive(Clone, Debug)]
pub struct ParsedRoles {
    pub mnemonic: String,
    pub dests: HashMap<String, (usize, usize)>,
    pub srcs: HashMap<String, Vec<(&'static str, usize, usize)>>,
    pub sops: Vec<String>,
}

fn split_once_ws(s: &str) -> (&str, Option<&str>) {
    let mut start_ws = None;
    for (i, ch) in s.char_indices() {
        if ch.is_whitespace() {
            start_ws = Some(i);
            break;
        }
    }
    let Some(ws_i) = start_ws else {
        return (s, None);
    };
    let head = &s[..ws_i];
    for (i, ch) in s[ws_i..].char_indices() {
        if !ch.is_whitespace() {
            return (head, Some(&s[ws_i + i..]));
        }
    }
    (head, None)
}

pub fn operand_roles(text: &str, wr: &HashSet<String>, rd: &HashSet<String>) -> ParsedRoles {
    let s = text.trim().trim_end_matches(';').trim();
    let s = strip_guard_prefix(s);
    let (mn, rest) = split_once_ws(s);
    let mn = mn.to_owned();
    let root = mn.split('.').next().unwrap_or("");
    let ops = match rest {
        Some(r) if !r.is_empty() => split_ops(&r.replace(".reuse", "")),
        _ => Vec::new(),
    };
    let toks: Vec<Vec<(String, &'static str)>> = ops.iter().map(|o| op_tokens(o)).collect();
    let mut nd = 0usize;
    let mut last_kind: Option<&'static str> = None;
    let mut real_dest = false;
    let mut r_dest = false;
    if !is_no_dest_root(root) {
        let is_256_ldg = (root == "LDG" || root == "LD")
            && mn.split('.').skip(1).any(|m| m == "256");
        for (k, tk) in toks.iter().enumerate() {
            if tk.is_empty() || tk.iter().any(|(_, c)| *c == "A" || *c == "X") {
                break;
            }
            let real: Vec<&str> = tk
                .iter()
                .map(|(r, _)| r.as_str())
                .filter(|r| !is_placeholder(r))
                .collect();
            let is_dest = if k == 0 {
                !(!real.is_empty() && real.iter().all(|r| rd.contains(*r) && !wr.contains(*r)))
            } else if !real.is_empty() {
                let known: Vec<&str> = real
                    .iter()
                    .copied()
                    .filter(|r| wr.contains(*r) || rd.contains(*r))
                    .collect();
                if !known.is_empty() {
                    real.iter().all(|r| wr.contains(*r) && !rd.contains(*r))
                } else if matches!(reg_kind(real[0]), "P" | "UP") {
                    (matches!(last_kind, Some("R" | "UR")) && is_carry_root(root))
                        || (k == 2
                            && matches!(last_kind, Some("P" | "UP"))
                            && matches!(root, "IADD3" | "UIADD3"))
                        || (k == 1
                            && (root.contains("SETP") || matches!(root, "PLOP3" | "UPLOP3")))
                } else if k == 1 && r_dest && is_256_ldg {
                    true
                } else {
                    !real_dest
                        || (!r_dest
                            && !root.contains("SETP")
                            && !matches!(root, "PLOP3" | "UPLOP3" | "FCHK"))
                }
            } else {
                let tok = ops[k].trim();
                tok == "PT" || (tok == "RZ" && matches!(last_kind, Some("P" | "UP")))
            };
            if !is_dest {
                break;
            }
            nd = k + 1;
            last_kind = Some(reg_kind(&tk[0].0));
            let op_trimmed_rz = ops[k].trim() == "RZ";
            real_dest = real_dest || !real.is_empty() || op_trimmed_rz;
            r_dest = r_dest
                || real.iter().any(|r| matches!(reg_kind(r), "R" | "UR"))
                || op_trimmed_rz;
        }
    }
    let mut dests: HashMap<String, (usize, usize)> = HashMap::new();
    let mut srcs: HashMap<String, Vec<(&'static str, usize, usize)>> = HashMap::new();
    for (k, tk) in toks.iter().take(nd).enumerate() {
        for (r, _) in tk {
            if !is_placeholder(r) {
                dests.entry(r.clone()).or_insert((k, 0));
            }
        }
    }
    for (k, tk) in toks.iter().enumerate().skip(nd) {
        for (r, c) in tk {
            if !is_placeholder(r) {
                let entry = srcs.entry(r.clone()).or_default();
                let item = (*c, k - nd, 0);
                if !entry.contains(&item) {
                    entry.push(item);
                }
            }
        }
    }
    let sops = ops.into_iter().skip(nd).collect();
    ParsedRoles { mnemonic: mn, dests, srcs, sops }
}

fn parse_gpr_reg(reg: &str) -> Option<(&'static str, i64)> {
    if let Some(rest) = reg.strip_prefix("UR") {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return rest.parse::<i64>().ok().map(|n| ("UR", n));
        }
    } else if let Some(rest) = reg.strip_prefix('R') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return rest.parse::<i64>().ok().map(|n| ("R", n));
        }
    }
    None
}

fn implicit<'a, V>(named: &'a HashMap<String, V>, reg: &str) -> (Option<&'a str>, usize) {
    let Some((pfx, n)) = parse_gpr_reg(reg) else {
        return (None, 0);
    };
    let mut best: Option<(&'a str, usize)> = None;
    for r0 in named.keys() {
        if let Some((p0, n0)) = parse_gpr_reg(r0) {
            if p0 == pfx {
                let d = n - n0;
                if d > 0 && d <= 7 {
                    let du = d as usize;
                    if best.map_or(true, |(_, bd)| du < bd) {
                        best = Some((r0.as_str(), du));
                    }
                }
            }
        }
    }
    best.map_or((None, 0), |(r, d)| (Some(r), d))
}

pub fn dest_offset(roles: &ParsedRoles, reg: &str, writes_empty: bool) -> Option<usize> {
    if roles.dests.contains_key(reg) {
        return Some(0);
    }
    let (base, off) = implicit(&roles.dests, reg);
    let base = base?;
    if writes_empty && reg_kind(reg) == "UR" {
        let mods: Vec<&str> = roles.mnemonic.split('.').skip(1).collect();
        let width = if mods.contains(&"128") {
            4
        } else if mods
            .iter()
            .any(|m| matches!(*m, "64" | "U64" | "S64" | "WIDE"))
        {
            2
        } else {
            1
        };
        if off >= width {
            return None;
        }
    }
    let _ = base;
    Some(off)
}

pub fn src_roles(roles: &ParsedRoles, reg: &str) -> Vec<(&'static str, usize, usize)> {
    if let Some(v) = roles.srcs.get(reg) {
        return v.clone();
    }
    let (base, off) = implicit(&roles.srcs, reg);
    if let Some(b) = base {
        roles.srcs[b].iter().map(|&(c, s, _)| (c, s, off)).collect()
    } else {
        Vec::new()
    }
}

pub fn lsu_slot(
    ctx: &str,
    slot: usize,
    off_c: usize,
    kind: &str,
    ur_with_r: bool,
    croot: &str,
) -> Option<String> {
    if ctx == "A" && off_c == 0 && (kind != "UR" || ur_with_r) {
        return Some("address".to_owned());
    }
    if ctx == "A" && off_c == 1 && kind == "R" {
        return Some("address_hi".to_owned());
    }
    if ctx == "A" && off_c == 1 && kind == "UR" && ur_with_r {
        return Some("address_ur_hi".to_owned());
    }
    if ctx == "D" && croot == "SHFL" {
        return if off_c == 0 {
            match slot {
                0 => Some("data".to_owned()),
                1 => Some("lane".to_owned()),
                _ => None,
            }
        } else {
            None
        };
    }
    if ctx == "D" && slot == 1 {
        return Some(if off_c > 0 {
            format!("data|u{off_c}")
        } else {
            "data".to_owned()
        });
    }
    None
}

#[inline]
pub fn mma_d_type(mnemonic: &str) -> Option<&str> {
    mnemonic
        .split('.')
        .skip(1)
        .find(|m| matches!(*m, "F16" | "F32" | "S32" | "BF16" | "F64"))
}

pub fn mma_regs(mnemonic: &str, widths_map: Option<&HashMap<String, [usize; 3]>>) -> Option<[usize; 3]> {
    if let Some(wm) = widths_map {
        if let Some(&w) = wm.get(mnemonic) {
            return Some(w);
        }
    }
    let mut p = mnemonic.split('.');
    let root = p.next()?;
    if !is_mma_root(root) {
        return None;
    }
    let mods: Vec<&str> = p.collect();
    let shape = mods
        .iter()
        .copied()
        .find(|m| m.len() > 3 && m.starts_with("168") && m.bytes().all(|b| b.is_ascii_digit()))?;
    let k: usize = shape[3..].parse().ok()?;
    let ab = match root {
        "HMMA" => {
            if mods.contains(&"TF32") {
                32
            } else {
                16
            }
        }
        "IMMA" => {
            if mods.iter().any(|m| matches!(*m, "S4" | "U4")) {
                4
            } else {
                8
            }
        }
        "QMMA" => 8,
        "OMMA" => 4,
        "BMMA" => 1,
        _ => return None,
    };
    let cb = if mma_d_type(mnemonic) == Some("F16") { 16 } else { 32 };
    let ka = if mods.contains(&"SP") { k / 2 } else { k };
    let a = 16 * ka * ab;
    let b = 8 * k * ab;
    let c = 16 * 8 * cb;
    if a == 0 || b == 0 || c == 0 {
        return None;
    }
    Some([(a + 1023) / 1024, (b + 1023) / 1024, (c + 1023) / 1024])
}

pub fn mma_alias_slots(
    ri: Option<&Value>,
    widths_map: Option<&HashMap<String, [usize; 3]>>,
    cm: &str,
    reg: &str,
    sops: &[String],
    seen: (usize, usize),
) -> Vec<(usize, usize)> {
    let Some(ri) = ri else { return Vec::new() };
    if ri.get("form_match").and_then(Value::as_str) != Some("exact") {
        return Vec::new();
    }
    let Some(rest) = reg.strip_prefix('R') else {
        return Vec::new();
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return Vec::new();
    }
    let Ok(n) = rest.parse::<i64>() else {
        return Vec::new();
    };
    let Some(widths) = mma_regs(cm, widths_map) else {
        return Vec::new();
    };
    let bases: Vec<Option<i64>> = sops
        .iter()
        .filter(|o| has_r_opnd(o))
        .map(|o| find_r_num_in_op(o))
        .collect();
    let mut out = Vec::new();
    for (slot, &b_opt) in bases.iter().take(3).enumerate() {
        if let Some(b) = b_opt {
            let w = widths[slot] as i64;
            if b <= n && n < b + w {
                let pair = (slot, (n - b) as usize);
                if pair != seen {
                    out.push(pair);
                }
            }
        }
    }
    out
}
