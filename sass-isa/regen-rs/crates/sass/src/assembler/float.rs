//! Float-immediate helpers over the shared FI codec (`regen_core::parse_float`),
//! so encoder and decoder agree.

use crate::parser::{LInst, LNode};
use regen_core::parse_float;

use super::windows::mask_of;

/// Order-preserving dedup.
pub fn uniq(vals: Vec<u128>) -> Vec<u128> {
    let mut out: Vec<u128> = Vec::with_capacity(vals.len());
    for v in vals {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// Hex digit count of a strict `(-?)0[fF][0-9a-fA-F]+` literal (no `_`, no spaces).
fn fi_literal_hexdigits(s: &str) -> Option<u32> {
    let t = s.strip_prefix('-').unwrap_or(s);
    let rest = t
        .strip_prefix("0f")
        .or_else(|| t.strip_prefix("0F"))?;
    if rest.is_empty() || !rest.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    Some(rest.len() as u32)
}

/// Candidate raw values for float text `s` in a `width`-bit field; the
/// decode-verify gate picks.
pub fn float_candidates(s: &str, width: u32) -> Vec<u128> {
    let s = s.trim();
    if let Some(ndigits) = fi_literal_hexdigits(s) {
        // A raw field-bits literal (0f.. / -0f..).
        let hexlen = 4 * ndigits;
        let mut out = Vec::new();
        // Only a literal of the field's width. The mask^1 sentinel is kept here, so
        // `0ffffffffe` survives.
        if hexlen == width {
            out.push(parse_float(s, width, "", false, false));
        }
        // A 64-hex literal also addresses a 32-bit field's high word.
        if hexlen == 64 && width == 32 {
            out.push(parse_float(s, 64, "", false, false) >> 32);
        }
        return uniq(out);
    }
    let out: Vec<u128> = match width {
        // fp32, FP64-high
        32 => vec![
            parse_float(s, 32, "", false, false),
            parse_float(s, 32, "", true, false),
        ],
        // fp16, bf16
        16 => vec![
            parse_float(s, 16, "", false, false),
            parse_float(s, 16, "", false, true),
        ],
        64 => vec![parse_float(s, 64, "", false, false)],
        _ => return Vec::new(),
    };
    // Drop the codec's mask^1 sentinel (unparseable). Literals wider than 32 hex
    // digits also collapse to it via u128 overflow, but FI widths are at most 64
    // bits and such literals never assemble.
    let sentinel = mask_of(width) ^ 1;
    uniq(out.into_iter().filter(|&v| v != sentinel).collect())
}

/// Whether Python `int(s, 16)` accepts `s`: optional whitespace, sign, `0x`
/// (with an optional `_` after it), and `_` only between digits (PEP 515).
fn py_int16_parses(s: &str) -> bool {
    let t = s.trim();
    let b = t.as_bytes();
    let mut i = 0usize;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    if i + 1 < b.len() && b[i] == b'0' && (b[i + 1] == b'x' || b[i + 1] == b'X') {
        i += 2;
        if i < b.len() && b[i] == b'_' {
            i += 1; // int("0x_1", 16) is valid
        }
    }
    if i >= b.len() || !b[i].is_ascii_hexdigit() {
        return false;
    }
    let mut prev_digit = false;
    while i < b.len() {
        if b[i].is_ascii_hexdigit() {
            prev_digit = true;
        } else if b[i] == b'_' {
            // Must sit between digits.
            if !prev_digit || i + 1 >= b.len() || !b[i + 1].is_ascii_hexdigit() {
                return false;
            }
            prev_digit = false;
        } else {
            return false;
        }
        i += 1;
    }
    true
}

/// Field width of a lossless `0f<hex>` / `-0f<hex>` token, 4 bits per character
/// after `0f`, underscores included (`0f3f80_0000` -> 36). None for a friendly token.
pub fn fi_hex_width(t: &str) -> Option<u32> {
    let s: String = t
        .trim()
        .trim_start_matches('-')
        .to_ascii_lowercase();
    if s.starts_with("0f") && s.len() > 2 {
        if !py_int16_parses(&s[2..]) {
            return None;
        }
        return Some(4 * (s.len() as u32 - 2));
    }
    None
}

/// The instruction carries a lossless `0f<hex>` FI; the verify gate then decodes
/// losslessly.
pub fn has_lossless_fi(inst: &LInst) -> bool {
    for op in &inst.ops {
        let mut leaves = Vec::new();
        op.leaves(&mut leaves);
        for lf in leaves {
            if let LNode::FloatImm { text } = lf {
                if fi_hex_width(text).is_some() {
                    return true;
                }
            }
        }
    }
    false
}

/// Python `float(str)` acceptance: whitespace, PEP 515 underscores,
/// `inf`/`infinity`/`nan` in any case with a sign, `1.`, `.5`, exponents.
/// `f64::from_str` covers all but the underscores.
pub fn py_float(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let b = t.as_bytes();
    let mut clean = String::with_capacity(t.len());
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' {
            let prev_d = i > 0 && b[i - 1].is_ascii_digit();
            let next_d = i + 1 < b.len() && b[i + 1].is_ascii_digit();
            if !(prev_d && next_d) {
                return None;
            }
        } else {
            clean.push(c as char);
        }
    }
    clean.parse::<f64>().ok()
}

/// Split semantic suffixes off a verbatim FloatImm token without mistaking
/// decimal points or exponents for modifiers; each suffix still needs a writer.
pub fn split_modifiers(text: &str) -> (&str, Vec<String>) {
    let mut head = text.trim();
    let mut modifiers = Vec::new();
    while py_float(head).is_none() {
        match head.rsplit_once('.') {
            Some((h, t)) if !h.is_empty()
                && t.bytes().next().is_some_and(|c| c.is_ascii_alphabetic())
                && t.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') => {
                    modifiers.push(t.to_owned());
                    head = h;
                }
            _ => break,
        }
    }
    modifiers.reverse();
    (head, modifiers)
}

/// Float-token equality. `bf16` is the decoder's reading of the word
/// (`regen_core::decoder::is_bf16`), so a friendly token beside a 16-bit
/// `0f<hex>` literal parses in the same format the decoder renders.
pub fn float_eq(a: &str, b: &str, bf16: bool) -> bool {
    let a = a.trim();
    let b = b.trim();
    if a == b {
        return true;
    }
    // `0f<hex>` is exact: compare bits. Lossless decode still renders plain FP32 as
    // a friendly token (`0f3f800000` decodes to `1`), so compare values at the
    // literal's width through the shared codec.
    let wa = fi_hex_width(a);
    let wb = fi_hex_width(b);
    if wa.is_some() || wb.is_some() {
        return match (wa, wb) {
            (Some(wa), Some(wb)) => {
                parse_float(a, wa, "", false, false) == parse_float(b, wb, "", false, false)
            }
            (Some(w), None) | (None, Some(w)) => {
                parse_float(a, w, "", false, bf16) == parse_float(b, w, "", false, bf16)
            }
            (None, None) => unreachable!(),
        };
    }
    let fa = py_float(&a.replace("INF", "inf").replace("NAN", "nan"));
    let fb = py_float(&b.replace("INF", "inf").replace("NAN", "nan"));
    match (fa, fb) {
        (Some(fa), Some(fb)) => {
            if fa.is_nan() && fb.is_nan() {
                true
            } else {
                fa == fb
            }
        }
        // Unparseable: `a == b`, already false.
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fi_hex_width_mirrors_python_int16() {
        assert_eq!(fi_hex_width("0f3f800000"), Some(32));
        assert_eq!(fi_hex_width("-0fff80"), Some(16));
        // The length includes the underscore.
        assert_eq!(fi_hex_width("0f3f80_0000"), Some(36));
        assert_eq!(fi_hex_width("0f1_0"), Some(12));
        assert_eq!(fi_hex_width("0f_10"), None); // underscore not between digits
        assert_eq!(fi_hex_width("0f1__0"), None);
        assert_eq!(fi_hex_width("0f1_"), None);
        assert_eq!(fi_hex_width("0f"), None); // len(s) > 2 fails
        assert_eq!(fi_hex_width("0fzz"), None);
        assert_eq!(fi_hex_width("1.5"), None);
    }

    #[test]
    fn py_float_mirrors_python() {
        assert_eq!(py_float("1."), Some(1.0));
        assert_eq!(py_float(".5"), Some(0.5));
        assert_eq!(py_float("5"), Some(5.0));
        assert_eq!(py_float("1_0.5"), Some(10.5));
        assert_eq!(py_float("_10"), None);
        assert_eq!(py_float("1_.5"), None);
        assert_eq!(py_float("-inf"), Some(f64::NEG_INFINITY));
        assert_eq!(py_float("Infinity"), Some(f64::INFINITY));
        assert!(py_float("nan").unwrap().is_nan());
        assert_eq!(py_float("0x5"), None);
        assert_eq!(py_float(""), None);
    }

    #[test]
    fn float_eq_modes() {
        assert!(float_eq("1.5", "1.5", false));
        assert!(float_eq("1", "1.0", false));
        assert!(float_eq("+INF", "INF", false));
        // NAN parses; two NaNs compare equal whatever the sign.
        assert!(float_eq("+NAN", "-NAN", false));
        // QNAN does not parse, so only a == b.
        assert!(float_eq("+QNAN", "+QNAN", false));
        assert!(!float_eq("+QNAN", "-QNAN", false));
        // Lossless vs lossless: bits.
        assert!(float_eq("0f3f800000", "0f3f800000", false));
        assert!(!float_eq("0fff80", "0ffe00", true)); // distinct NaN payloads
        // Lossless vs friendly: value at the literal's width.
        assert!(float_eq("0f3f800000", "1", false));
        assert!(float_eq("1", "0f3f800000", true)); // bf16 only reaches 16 bits
        assert!(float_eq("0f3fc00000", "1.5", false));
        assert!(!float_eq("0f3f800000", "1.5", false));
        // At 16 bits the friendly token parses in the word's format (#3062).
        assert!(float_eq("0f3c00", "1", false));
        assert!(!float_eq("0f3f80", "1", false));
        assert!(float_eq("0f3f80", "1", true));
        assert!(float_eq("1", "0f3f80", true));
        assert!(!float_eq("0f3c00", "1", true));
    }

    #[test]
    fn candidates_sentinel_semantics() {
        // The friendly branch drops the sentinel,
        assert!(float_candidates("garbage", 32).is_empty());
        // the literal branch keeps it.
        assert_eq!(float_candidates("0ffffffffe", 32), vec![0xfffffffe]);
        // A width mismatch gives nothing.
        assert!(float_candidates("0fff80", 32).is_empty());
        // A 64-hex literal addresses a 32-bit field's high word.
        assert_eq!(
            float_candidates("0f3ff0000000000000", 32),
            vec![0x3ff00000]
        );
        // Unsupported width.
        assert!(float_candidates("1.5", 12).is_empty());
    }
}
