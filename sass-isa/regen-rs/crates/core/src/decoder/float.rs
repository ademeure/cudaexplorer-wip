//! Float-immediate rendering and its inverse, plus the lossless-FI mode.

use super::*;

/// An active modifier value contains `64H`. Public so the roundtrip NaN mask
/// agrees with the decoder on FP64-high-word fields.
pub fn is_double_hi(v: &Value, ic: u128) -> bool {
    if let Some(groups) = v.get("modifier_groups").and_then(|x| x.as_array()) {
        for g in groups {
            let val = group_value(g, ic);
            let key = val.to_string();
            if let Some(name) = g
                .get("values")
                .and_then(|m| m.get(&key))
                .and_then(|x| x.as_str())
            {
                if name.contains("64H") {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether a 16-bit float immediate reads as bf16, decided over every active
/// token of the variant together (flags, conditional modifiers and group
/// values), so the answer does not depend on how a schema splits its tokens. A
/// dot part `BF16_V2` anywhere decides bf16. Otherwise a dot part `BF16` or
/// `BF16x2` anywhere does, unless a dot part `F16` or `F16x2` is active too:
/// nvdisasm 13.5 reads `F2I.S8.BF16` and `FRND.BF16` as bf16, but
/// `HMUL2.BF16x2.BF16x2.F16x2`, `HMUL2.F16x2.F16x2.BF16x2` and `UF2F.BF16.F16`
/// as f16. When modifier groups name both scalar formats, as a conversion's
/// destination and source do, the later one is the source and decides:
/// `F2F.F16.BF16` reads bf16. Public for the roundtrip NaN mask.
pub fn is_bf16(v: &Value, ic: u128) -> bool {
    let (mut bf16, mut f16) = (false, false);
    // Scalar formats named by group values, and the later of the two.
    let (mut group_bf16, mut group_f16, mut group_last_bf16) = (false, false, false);
    // One pass over a token's dot parts; true when it names BF16_V2.
    let mut sees_v2 = |tok: &str, group: bool| {
        for part in tok.split('.') {
            match part {
                "BF16_V2" => return true,
                "BF16" | "BF16x2" => bf16 = true,
                "F16" | "F16x2" => f16 = true,
                _ => {}
            }
            if group && (part == "BF16" || part == "F16") {
                group_last_bf16 = part == "BF16";
                group_bf16 |= group_last_bf16;
                group_f16 |= !group_last_bf16;
            }
        }
        false
    };
    let list = |key: &str| v.get(key).and_then(|x| x.as_array()).map_or(&[][..], |a| a.as_slice());
    // Every format token above contains "F16", which skips the activation test
    // for the other flags and conditional modifiers.
    for f in list("flags") {
        let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("");
        let bit = f.get("bit").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        if name.contains("F16")
            && f.get("status").and_then(|x| x.as_str()) != Some("ignored")
            && bit_field(ic, bit, 1) != 0
            && flag_when_holds(f, ic)
            && sees_v2(name, false)
        {
            return true;
        }
    }
    // HFMA2: {"token":"BF16_V2","when":[{"bit":85,"bit_equals":1}]}. An omitted
    // `when` renders unconditionally.
    for c in list("conditional_modifiers") {
        let tok = c.get("token").and_then(|x| x.as_str()).unwrap_or("");
        if tok.contains("F16")
            && c.get("when").map_or(true, |w| conditional_holds(v, ic, w))
            && sees_v2(tok, false)
        {
            return true;
        }
    }
    // A group value (HADD2 bit 85; missing it printed -3.5 for -128). The
    // canonical activation gate honours emit_when and sentinel suppression.
    for g in list("modifier_groups") {
        if let Some((tok, _, _)) = active_group_token(g, ic) {
            if sees_v2(tok, true) {
                return true;
            }
        }
    }
    if group_bf16 && group_f16 {
        return group_last_bf16;
    }
    bf16 && !f16
}

/// A 32-bit FI field holding the high word of an FP64 (DADD, DMUL, DFMA, DSETP,
/// MUFU.RCP64H/RSQ64H). Shared by render, parse and the lossless gate.
pub(super) fn is_double_hi_field(length: u32, force_double_hi: bool, base_name: &str) -> bool {
    length == 32 && (force_double_hi || base_name.starts_with('D'))
}

/// Render an FP value as nvdisasm does (FP16, BF16, FP32, FP64-high): "0",
/// "-0.0", +/-QNAN/SNAN/INF, integers below 1e9, else 20/21 significant digits,
/// scientific below 1e-4 or from 1e9.
pub(super) fn render_float(
    v: u128,
    length: u32,
    base_name: &str,
    force_double_hi: bool,
    bf16: bool,
) -> String {
    if v == 0 {
        return "0".to_string();
    }
    // Negative zero: only the sign bit set.
    if matches!(length, 16 | 32 | 64) && v == (1u128 << (length - 1)) {
        return "-0.0".to_string();
    }

    let treat_as_double_hi = is_double_hi_field(length, force_double_hi, base_name);

    let f: f64 = if treat_as_double_hi {
        // High 32 bits of an FP64; the low word is zero.
        let bits: u64 = ((v as u64) & 0xFFFF_FFFF) << 32;
        f64::from_bits(bits)
    } else if length == 32 {
        let bits: u32 = (v as u64 & 0xFFFF_FFFF) as u32;
        f32::from_bits(bits) as f64
    } else if length == 64 {
        let bits: u64 = v as u64;
        f64::from_bits(bits)
    } else if length == 16 && bf16 {
        let bits: u32 = ((v as u64 & 0xFFFF) as u32) << 16;
        f32::from_bits(bits) as f64
    } else if length == 16 {
        // FP16 -> FP32 by hand: 1 sign, 5 exponent, 10 mantissa.
        let h = v as u32 & 0xFFFF;
        let sign = (h >> 15) & 1;
        let exp = (h >> 10) & 0x1F;
        let mant = h & 0x3FF;
        let f32_bits: u32 = if exp == 0 {
            if mant == 0 {
                sign << 31
            } else {
                // Subnormal — normalise.
                let mut m = mant;
                let mut e: i32 = 1;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x3FF;
                let new_exp = ((e - 15 + 127) as u32) & 0xFF;
                (sign << 31) | (new_exp << 23) | (m << 13)
            }
        } else if exp == 31 {
            // Inf or NaN — preserve sign and propagate as infinity/NaN.
            (sign << 31) | (0xFF << 23) | (mant << 13)
        } else {
            let new_exp = ((exp as i32) - 15 + 127) as u32;
            (sign << 31) | (new_exp << 23) | (mant << 13)
        };
        f32::from_bits(f32_bits) as f64
    } else {
        return format!("0x{:x}", v);
    };

    if f == 0.0 && !f.is_sign_negative() {
        return "0".to_string();
    }
    if f.is_nan() {
        // The quiet bit is the mantissa MSB of the original encoding (an f32->f64 cast
        // can quiet it). nvdisasm prints SNAN with a trailing space.
        let quiet = match length {
            64 => (v >> 51) & 1,
            32 if treat_as_double_hi => (v >> 19) & 1, // FP64-high word: f64 bit 51 = high-word bit 19
            32 => (v >> 22) & 1,
            16 if bf16 => (v >> 6) & 1,
            16 => (v >> 9) & 1,
            _ => 1,
        };
        let sign = if f.is_sign_negative() { "-" } else { "+" };
        return if quiet == 1 {
            format!("{sign}QNAN")
        } else {
            format!("{sign}SNAN ")
        };
    }
    if f.is_infinite() {
        return if f > 0.0 {
            "+INF".to_string()
        } else {
            "-INF".to_string()
        };
    }

    let abs_f = f.abs();
    // FP32 and FP64-half both switch to scientific at 1e9 for integer values.
    let upper_sci: f64 = 1e9;

    // Integer fast-path: exact int representation if |f| < 1e9 AND f is
    // integer-valued.
    if abs_f < upper_sci && f.fract() == 0.0 && f.is_finite() {
        // The f64 -> i128 cast is safe within 1e9.
        return format!("{}", f as i128);
    }

    let use_sci = abs_f < 1e-4 || abs_f >= upper_sci;

    // 21 significant digits for positive-exponent scientific, else 20.
    let sig_digits: usize = if use_sci && abs_f >= 1.0 { 21 } else { 20 };

    if use_sci {
        format_scientific(f, sig_digits)
    } else {
        format_decimal(f, sig_digits)
    }
}

/// A finite non-integer f64 at 20/21 significant digits: padded for positive
/// exponents, trailing zeros stripped for negative ones.
pub(super) fn format_scientific(f: f64, sig_digits: usize) -> String {
    // Rust's e-format rounds half to even, which the parity test relies on.
    let neg = f < 0.0;
    let absf = f.abs();
    // Pre-compute mantissa+exponent in a high-precision way using Rust
    // formatter. Format with `e` and `(sig_digits - 1)` fractional digits.
    let formatted = format!("{:.*e}", sig_digits - 1, absf);
    // formatted looks like "1.000000000000000000000e9" or "9.99e-7"
    let (mant, exp_str) = formatted.split_once('e').unwrap_or((&formatted, "0"));
    let mut new_exp: i32 = exp_str.parse().unwrap_or(0);

    // Split mantissa into int and frac.
    let (mut int_part, mut frac) = match mant.split_once('.') {
        Some((a, b)) => (a.to_string(), b.to_string()),
        None => (mant.to_string(), String::new()),
    };

    // Rust can produce "10.0e+0" on round-up: shift the decimal.
    if int_part.len() > 1 {
        // shift the decimal: "10" -> "1.0" with exp+=1
        let extra = int_part.len() as i32 - 1;
        // Move the extra digits into frac.
        let int_first = int_part.chars().next().unwrap().to_string();
        let int_rest: String = int_part.chars().skip(1).collect();
        frac = int_rest + &frac;
        int_part = int_first;
        new_exp += extra;
    }

    // Trim or pad frac to (sig_digits - 1) digits.
    let target_frac_initial = sig_digits - 1;
    if frac.len() > target_frac_initial {
        frac.truncate(target_frac_initial);
    } else {
        while frac.len() < target_frac_initial {
            frac.push('0');
        }
    }

    // exp >= 0: pad to 20 fraction digits; exp < 0: strip trailing zeros.
    let final_frac = if new_exp >= 0 {
        let target_frac = 20;
        let mut frac = frac;
        if frac.len() < target_frac {
            frac.push_str(&"0".repeat(target_frac - frac.len()));
        } else if frac.len() > target_frac {
            frac.truncate(target_frac);
        }
        frac
    } else {
        let stripped = frac.trim_end_matches('0').to_string();
        stripped
    };

    let mantissa = if final_frac.is_empty() {
        int_part
    } else {
        format!("{}.{}", int_part, final_frac)
    };
    let exp_render = if new_exp < 0 {
        format!("-{:02}", new_exp.unsigned_abs())
    } else {
        format!("+{:02}", new_exp)
    };
    let sign_str = if neg { "-" } else { "" };
    format!("{}{}e{}", sign_str, mantissa, exp_render)
}

/// A 20-significant-digit decimal without trailing zeros or point.
pub(super) fn format_decimal(f: f64, sig_digits: usize) -> String {
    let neg = f < 0.0;
    let absf = f.abs();
    // Determine the exponent so we can compute frac-digit count.
    if absf == 0.0 {
        return if neg {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let exp = absf.log10().floor() as i32;
    // sig_digits significant figures means we want sig_digits-1 digits
    // after the leading digit. If exp >= 0, frac digits = sig_digits-1-exp.
    // If exp < 0 (number < 1), frac digits = sig_digits-1-exp = more digits.
    let frac_digits = (sig_digits as i32 - 1 - exp).max(0) as usize;
    let formatted = format!("{:.*}", frac_digits, absf);
    // Strip trailing zeros and a trailing decimal point.
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    let body = if trimmed.is_empty() { "0" } else { trimmed };
    if neg {
        format!("-{}", body)
    } else {
        body.to_string()
    }
}

/// Lossless float-immediate rendering for this thread; returns the previous
/// value. Off by default, so output matches nvdisasm.
pub fn set_lossless_fi(on: bool) -> bool {
    LOSSLESS_FI.with(|c| c.replace(on))
}

/// This thread's lossless-FI setting (see [`field_anchor_override`]).
#[must_use]
pub fn lossless_fi() -> bool {
    LOSSLESS_FI.with(|c| c.get())
}

/// RAII guard: `let _g = LosslessFiGuard::new();` renders FI losslessly until drop.
pub struct LosslessFiGuard(bool);

impl LosslessFiGuard {
    pub fn new() -> Self {
        Self(set_lossless_fi(true))
    }
}

impl Default for LosslessFiGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for LosslessFiGuard {
    fn drop(&mut self) {
        set_lossless_fi(self.0);
    }
}

/// f64 -> IEEE binary16 bits, round to nearest even; over-wide finite values
/// saturate to +/-Inf.
pub(super) fn f64_to_f16_bits(x: f64) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 48) as u16) & 0x8000; // f64 sign (bit 63) -> f16 sign (bit 15)
    let exp = ((b >> 52) & 0x7ff) as i32; // biased f64 exponent
    let mant = b & 0x000f_ffff_ffff_ffff; // 52-bit mantissa
    if exp == 0x7ff {
        return sign | if mant != 0 { 0x7e00 } else { 0x7c00 }; // NaN / Inf
    }
    let e = exp - 1023; // unbiased
    if e > 15 {
        return sign | 0x7c00; // overflow -> Inf
    }
    if e < -25 {
        return sign; // far underflow -> +/-0
    }
    if e >= -14 {
        // Normal half: biased exponent in [1, 30], top 10 mantissa bits (RNE).
        let e16 = (e + 15) as u16;
        let mant10 = (mant >> 42) as u16;
        let rem = mant & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        let mut out = (e16 << 10) | mant10;
        if rem > half || (rem == half && (out & 1) == 1) {
            out += 1; // round up; a carry into the exponent (0x7bff->0x7c00=Inf) is correct
        }
        sign | out
    } else {
        // Subnormal half: e in [-25, -15]; stored mantissa = round(value * 2^24).
        let full = (1u64 << 52) | mant; // 53-bit significand (implicit leading 1)
        let sh = (28 - e) as u32; // 43..=53 bits to drop
        let mant_sub = (full >> sh) as u16;
        let rem = full & ((1u64 << sh) - 1);
        let half = 1u64 << (sh - 1);
        let mut out = mant_sub;
        if rem > half || (rem == half && (mant_sub & 1) == 1) {
            out += 1; // may carry to 0x400 (smallest normal) — correct
        }
        sign | out
    }
}

/// Inverse of `render_float`: a float-immediate token -> its `length`-bit field.
/// `0f<hex>` is the literal field (the lossless form); friendly tokens decode to
/// their canonical pattern, FP16 through `f64_to_f16_bits`.
pub fn parse_float(
    token: &str,
    length: u32,
    base_name: &str,
    force_double_hi: bool,
    bf16: bool,
) -> u128 {
    if length == 0 {
        return 0;
    }
    let mask: u128 = width_mask(length);
    let t = token.trim();
    let tl = t.to_ascii_lowercase();
    // `0f<hex>` holds the sign bit; `-0f<hex>` sets it. `0x<hex>` is an integer
    // immediate to the assembler, so it is refused here. Bad hex gives a sentinel
    // no real value equals.
    let neg_hex = tl.starts_with("-0f");
    if neg_hex || tl.starts_with("0f") {
        let h = if neg_hex { &tl[3..] } else { &tl[2..] };
        return match u128::from_str_radix(h, 16) {
            Ok(x) => {
                let bits = x & mask;
                if neg_hex {
                    bits | (1u128 << (length - 1).min(127))
                } else {
                    bits
                }
            }
            Err(_) => mask ^ 1,
        };
    }
    let treat_as_double_hi = is_double_hi_field(length, force_double_hi, base_name);
    let up = t.trim_end().to_ascii_uppercase();
    let sign: u128 = if up.starts_with('-') { 1 } else { 0 };
    let core = up.trim_start_matches(|c| c == '+' || c == '-');
    // QNAN/SNAN/INF all have an all-ones exponent; mantissa is the only variable.
    let special = |qbit: bool, signaling: bool| -> u128 {
        let (sbit, eshift, ebits, msb): (u32, u32, u128, u128) =
            if length == 64 || treat_as_double_hi {
                (63, 52, 0x7FF, 1 << 51)
            } else if length == 16 && bf16 {
                (15, 7, 0xFF, 1 << 6)
            } else if length == 16 {
                (15, 10, 0x1F, 1 << 9)
            } else {
                (31, 23, 0xFF, 1 << 22)
            };
        // Signaling payload: the lowest mantissa bit that survives the field. For an
        // FP64-high field the `>> 32` drops the low word, so it sits at bit 32 (a `1`
        // would collapse SNAN to +INF).
        let snan_payload: u128 = if treat_as_double_hi { 1 << 32 } else { 1 };
        let man: u128 = if qbit {
            msb
        } else if signaling {
            snan_payload
        } else {
            0
        };
        let val = (sign << sbit) | (ebits << eshift) | man;
        if treat_as_double_hi {
            (val >> 32) & 0xFFFF_FFFF
        } else {
            val & mask
        }
    };
    match core {
        "QNAN" | "NAN" => return special(true, false),
        "SNAN" => return special(false, true),
        "INF" | "INFINITY" => return special(false, false),
        _ => {}
    }
    if t == "-0.0" {
        return (1u128 << (length - 1).min(127)) & mask;
    }
    if t == "0" {
        return 0;
    }
    let f: f64 = match t.parse() {
        Ok(x) => x,
        Err(_) => return mask ^ 1, // unparseable -> guaranteed mismatch -> hex fallback
    };
    if treat_as_double_hi {
        return ((f.to_bits() >> 32) as u128) & 0xFFFF_FFFF;
    }
    match length {
        32 => (f as f32).to_bits() as u128,
        64 => f.to_bits() as u128,
        16 if bf16 => (((f as f32).to_bits() >> 16) as u128) & 0xFFFF,
        16 => f64_to_f16_bits(f) as u128, // IEEE binary16 RNE (mirrors Python struct '<e')
        _ => t
            .parse::<i128>()
            .map(|x| (x as u128) & mask)
            .unwrap_or(mask ^ 1),
    }
}
