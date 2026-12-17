// Copyright (c) 2026 Aroun Demeure
//! Fast shortest-roundtrip `f32`/`f16`/`bf16` and `u32`/`i32`/`hex` lane formatter
//! matching Python `sasstrace/page.py` (`word_value`, `_f32_text`, `_f16_text`, `_bf16_text`).

use std::fmt::{self, Write as _};

pub const FMT_HEX: u32 = 0;
pub const FMT_U32: u32 = 1;
pub const FMT_I32: u32 = 2;
pub const FMT_F32: u32 = 3;
pub const FMT_F16X2: u32 = 4;
pub const FMT_BF16X2: u32 = 5;

struct StackBuf {
    buf: [u8; 64],
    len: usize,
}

impl StackBuf {
    #[inline]
    fn new() -> Self {
        Self { buf: [0u8; 64], len: 0 }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn push_byte(&mut self, b: u8) {
        if self.len < self.buf.len() {
            self.buf[self.len] = b;
            self.len += 1;
        }
    }

    #[inline]
    fn push_bytes(&mut self, s: &[u8]) {
        let avail = self.buf.len() - self.len;
        let n = s.len().min(avail);
        self.buf[self.len..self.len + n].copy_from_slice(&s[..n]);
        self.len += n;
    }

    #[inline]
    fn as_str(&self) -> &str {
        unsafe { core::str::from_utf8_unchecked(&self.buf[..self.len]) }
    }
}

impl fmt::Write for StackBuf {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_bytes(s.as_bytes());
        Ok(())
    }
}

/// Format `v` (`|v|` finite) matching Python's `f"{v:.{p}g}"`.
fn format_py_g(v: f64, p: usize, raw_sci: &mut StackBuf, out: &mut StackBuf) {
    out.clear();
    if v.is_sign_negative() {
        out.push_byte(b'-');
    }
    raw_sci.clear();
    let _ = write!(raw_sci, "{:.*e}", p - 1, v.abs());
    let s = &raw_sci.buf[..raw_sci.len];
    let e_pos = s.iter().position(|&c| c == b'e').unwrap();
    let mant = &s[..e_pos];
    let exp_str = unsafe { core::str::from_utf8_unchecked(&s[e_pos + 1..]) };
    let exp: i32 = exp_str.parse().unwrap_or(0);

    // Collect significant digits (without '.')
    let mut digits = [0u8; 32];
    let mut nd = 0usize;
    for &c in mant {
        if c != b'.' && nd < digits.len() {
            digits[nd] = c;
            nd += 1;
        }
    }
    while nd > 1 && digits[nd - 1] == b'0' {
        nd -= 1;
    }
    let sig = &digits[..nd];

    if -4 <= exp && (exp as isize) < (p as isize) {
        if exp < 0 {
            out.push_bytes(b"0.");
            for _ in 0..((-exp - 1) as usize) {
                out.push_byte(b'0');
            }
            out.push_bytes(sig);
        } else {
            let int_digits = (exp as usize) + 1;
            if sig.len() <= int_digits {
                out.push_bytes(sig);
                for _ in 0..(int_digits - sig.len()) {
                    out.push_byte(b'0');
                }
            } else {
                out.push_bytes(&sig[..int_digits]);
                out.push_byte(b'.');
                out.push_bytes(&sig[int_digits..]);
            }
        }
    } else {
        out.push_byte(sig[0]);
        if sig.len() > 1 {
            out.push_byte(b'.');
            out.push_bytes(&sig[1..]);
        }
        out.push_byte(b'e');
        if exp < 0 {
            out.push_byte(b'-');
            let ae = (-exp) as u32;
            let _ = write!(out, "{ae:02}");
        } else {
            out.push_byte(b'+');
            let ae = exp as u32;
            let _ = write!(out, "{ae:02}");
        }
    }
}

#[inline]
fn f16_to_f64(h: u16) -> f64 {
    let sign = ((h >> 15) & 1) as u64;
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x3FF) as u64;
    if exp == 0x1F {
        if frac == 0 {
            if sign != 0 { f64::NEG_INFINITY } else { f64::INFINITY }
        } else {
            f64::NAN
        }
    } else if exp == 0 {
        if frac == 0 {
            f64::from_bits(sign << 63)
        } else {
            // Subnormal: frac * 2^-24
            let bits = ((sign << 63) | ((1023 - 24) << 52)) as u64;
            let _ = bits;
            let val = (frac as f64) * f64::from_bits((1023u64 - 24) << 52);
            if sign != 0 { -val } else { val }
        }
    } else {
        // Normal: (1024 + frac) * 2^(exp - 25) = ((exp - 15 + 1023) << 52) | (frac << 42)
        let f64_exp = ((exp - 15 + 1023) as u64) << 52;
        f64::from_bits((sign << 63) | f64_exp | (frac << 42))
    }
}

/// Convert `f64` to IEEE-754 `f16` bits (round-half-to-even), returning `None` on finite overflow
/// (`|x| >= 65520.0`, matching Python's `struct.pack("<e", x)` `OverflowError`).
#[inline]
fn f64_to_f16_bits(x: f64) -> Option<u16> {
    let bits = x.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if exp == 0x7FF {
        return if frac == 0 {
            Some(sign | 0x7C00)
        } else {
            Some(sign | 0x7E00)
        };
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return None;
    }
    if unbiased == 15 {
        // Overflow boundary in round-to-nearest-even: 65520.0 = 1.11111111111_2 * 2^15
        // frac top 11 bits all 1 (>= 0xFFE << 41) rounds up to 2^16 -> overflow
        if frac >= (0xFFEu64 << 40) {
            return None;
        }
    }
    if exp == 0 && frac == 0 {
        return Some(sign);
    }
    if unbiased < -25 {
        return Some(sign);
    }
    if unbiased < -14 {
        // Subnormal f16: shift = -14 - unbiased (1..=11)
        let sig = (1u64 << 52) | frac;
        let shift = (-14 - unbiased + 42) as u32; // 43..=53
        let mant = (sig >> shift) as u16;
        let rem_mask = (1u64 << shift) - 1;
        let half = 1u64 << (shift - 1);
        let rem = sig & rem_mask;
        let rounded = if rem > half || (rem == half && (mant & 1) != 0) {
            mant + 1
        } else {
            mant
        };
        return Some(sign | rounded);
    }
    // Normal f16
    let h_exp = (unbiased + 15) as u16;
    let mant = (frac >> 42) as u16;
    let rem = frac & ((1u64 << 42) - 1);
    let half = 1u64 << 41;
    let mut rounded = mant;
    if rem > half || (rem == half && (mant & 1) != 0) {
        rounded += 1;
    }
    let mut out_exp = h_exp;
    if rounded >= 1024 {
        rounded = 0;
        out_exp += 1;
        if out_exp >= 0x1F {
            return None;
        }
    }
    Some(sign | (out_exp << 10) | rounded)
}

/// Convert `f64` to `f32` bits matching Python `struct.pack("<f", x)` (raises on finite overflow).
#[inline]
fn f64_to_f32_bits(x: f64) -> Option<u32> {
    if x.is_finite() {
        let f = x as f32;
        if !f.is_finite() {
            return None;
        }
        Some(f.to_bits())
    } else if x.is_nan() {
        Some(0x7FC0_0000)
    } else if x.is_sign_negative() {
        Some(0xFF80_0000)
    } else {
        Some(0x7F80_0000)
    }
}

#[inline]
fn bf16_of_f64(x: f64) -> Option<u16> {
    let u = f64_to_f32_bits(x)?;
    Some(((u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) >> 16) as u16)
}

fn shortest_f32(w: u32, raw_sci: &mut StackBuf, out: &mut StackBuf) {
    let f = f32::from_bits(w);
    let v = f as f64;
    if v.is_nan() {
        out.clear();
        out.push_bytes(b"NaN");
        return;
    }
    if v.is_infinite() {
        out.clear();
        out.push_bytes(if v > 0.0 { b"Infinity" } else { b"-Infinity" });
        return;
    }
    raw_sci.clear();
    let _ = write!(raw_sci, "{:e}", f.abs());
    let s = &raw_sci.buf[..raw_sci.len];
    let e_pos = s.iter().position(|&c| c == b'e').unwrap_or(s.len());
    let sig_digits = s[..e_pos].iter().filter(|&&c| c != b'.').count();
    let start_p = sig_digits.saturating_sub(1).clamp(1, 17);
    for p in start_p..=17 {
        format_py_g(v, p, raw_sci, out);
        if let Ok(parsed) = out.as_str().parse::<f64>() {
            if f64_to_f32_bits(parsed) == Some(w) {
                return;
            }
        }
    }
    out.clear();
    let _ = write!(out, "{v}");
}

fn shortest_f16(h: u16, raw_sci: &mut StackBuf, out: &mut StackBuf) {
    let v = f16_to_f64(h);
    if v.is_nan() {
        out.clear();
        out.push_bytes(b"NaN");
        return;
    }
    if v.is_infinite() {
        out.clear();
        out.push_bytes(if v > 0.0 { b"Infinity" } else { b"-Infinity" });
        return;
    }
    for p in 1..=17 {
        format_py_g(v, p, raw_sci, out);
        if let Ok(parsed) = out.as_str().parse::<f64>() {
            if f64_to_f16_bits(parsed) == Some(h) {
                return;
            }
        }
    }
    out.clear();
    let _ = write!(out, "{v}");
}

fn shortest_bf16(h: u16, raw_sci: &mut StackBuf, out: &mut StackBuf) {
    let v = f32::from_bits((h as u32) << 16) as f64;
    if v.is_nan() {
        out.clear();
        out.push_bytes(b"NaN");
        return;
    }
    if v.is_infinite() {
        out.clear();
        out.push_bytes(if v > 0.0 { b"Infinity" } else { b"-Infinity" });
        return;
    }
    for p in 1..=17 {
        format_py_g(v, p, raw_sci, out);
        if let Ok(parsed) = out.as_str().parse::<f64>() {
            if bf16_of_f64(parsed) == Some(h) {
                return;
            }
        }
    }
    out.clear();
    let _ = write!(out, "{v}");
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct KsFmtSummary {
    pub status: u32,
    pub offs_ptr: *const u32, // len = n_words + 1 (or 2*n_words + 1 for f16x2/bf16x2!)
    pub offs_len: usize,
    pub data_ptr: *const u8,
    pub data_len: usize,
}

pub struct FmtHandle {
    _offs: Vec<u32>,
    _data: Vec<u8>,
    pub summary: KsFmtSummary,
}

impl FmtHandle {
    pub fn from_err(status: u32) -> Self {
        Self {
            _offs: Vec::new(),
            _data: Vec::new(),
            summary: KsFmtSummary {
                status,
                offs_ptr: core::ptr::null(),
                offs_len: 0,
                data_ptr: core::ptr::null(),
                data_len: 0,
            },
        }
    }
}

pub fn format_lanes(words: &[u32], fmt: u32) -> FmtHandle {
    let is_pair = matches!(fmt, FMT_F16X2 | FMT_BF16X2);
    let cap_offs = if is_pair { words.len() * 2 + 1 } else { words.len() + 1 };
    let mut offs = Vec::with_capacity(cap_offs);
    let mut data = Vec::with_capacity(words.len() * 12);
    offs.push(0u32);

    let mut raw_sci = StackBuf::new();
    let mut out = StackBuf::new();

    for &w in words {
        match fmt {
            FMT_HEX => {
                let _ = write!(&mut data, "0x{w:08x}");
                offs.push(data.len() as u32);
            }
            FMT_U32 => {
                let _ = write!(&mut data, "{w}");
                offs.push(data.len() as u32);
            }
            FMT_I32 => {
                let v = w as i32;
                let _ = write!(&mut data, "{v}");
                offs.push(data.len() as u32);
            }
            FMT_F32 => {
                shortest_f32(w, &mut raw_sci, &mut out);
                data.extend_from_slice(&out.buf[..out.len]);
                offs.push(data.len() as u32);
            }
            FMT_F16X2 => {
                shortest_f16((w & 0xFFFF) as u16, &mut raw_sci, &mut out);
                data.extend_from_slice(&out.buf[..out.len]);
                offs.push(data.len() as u32);
                shortest_f16((w >> 16) as u16, &mut raw_sci, &mut out);
                data.extend_from_slice(&out.buf[..out.len]);
                offs.push(data.len() as u32);
            }
            FMT_BF16X2 => {
                shortest_bf16((w & 0xFFFF) as u16, &mut raw_sci, &mut out);
                data.extend_from_slice(&out.buf[..out.len]);
                offs.push(data.len() as u32);
                shortest_bf16((w >> 16) as u16, &mut raw_sci, &mut out);
                data.extend_from_slice(&out.buf[..out.len]);
                offs.push(data.len() as u32);
            }
            _ => return FmtHandle::from_err(1),
        }
    }

    let mut h = FmtHandle {
        _offs: offs,
        _data: data,
        summary: KsFmtSummary {
            status: 0,
            offs_ptr: core::ptr::null(),
            offs_len: 0,
            data_ptr: core::ptr::null(),
            data_len: 0,
        },
    };
    h.summary.offs_ptr = h._offs.as_ptr();
    h.summary.offs_len = h._offs.len();
    h.summary.data_ptr = h._data.as_ptr();
    h.summary.data_len = h._data.len();
    h
}

// Helper for std::io::Write on Vec<u8> via write!
trait VecWrite {
    fn write_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result;
}

impl VecWrite for Vec<u8> {
    fn write_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result {
        struct Adaptor<'a>(&'a mut Vec<u8>);
        impl fmt::Write for Adaptor<'_> {
            fn write_str(&mut self, s: &str) -> fmt::Result {
                self.0.extend_from_slice(s.as_bytes());
                Ok(())
            }
        }
        fmt::write(&mut Adaptor(self), args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_edge_cases() {
        let words = [
            0x0000_0000u32, // 0
            0x8000_0000u32, // -0
            0x3f80_0000u32, // 1
            0xbf80_0000u32, // -1
            0x7f80_0000u32, // Infinity
            0xff80_0000u32, // -Infinity
            0x7fc0_0000u32, // NaN
            0x0000_0001u32, // smallest f32 subnormal
            0x3f00_0000u32, // 0.5
        ];
        let h = format_lanes(&words, FMT_F32);
        let strs: Vec<&str> = (0..words.len())
            .map(|i| core::str::from_utf8(&h._data[h._offs[i] as usize..h._offs[i + 1] as usize]).unwrap())
            .collect();
        assert_eq!(strs[0], "0");
        assert_eq!(strs[1], "-0");
        assert_eq!(strs[2], "1");
        assert_eq!(strs[3], "-1");
        assert_eq!(strs[4], "Infinity");
        assert_eq!(strs[5], "-Infinity");
        assert_eq!(strs[6], "NaN");
        assert_eq!(strs[8], "0.5");
    }

    #[test]
    fn f16_overflow_boundary() {
        assert_eq!(f64_to_f16_bits(65504.0), Some(0x7BFF));
        assert_eq!(f64_to_f16_bits(65519.0), Some(0x7BFF));
        assert_eq!(f64_to_f16_bits(65520.0), None);
        assert_eq!(f64_to_f16_bits(-65520.0), None);
    }

    #[test]
    fn bf16_subnormals_roundtrip() {
        let words = [0x0001_0001u32, 0x0002_0002u32];
        let h = format_lanes(&words, FMT_BF16X2);
        let lo0 = core::str::from_utf8(&h._data[h._offs[0] as usize..h._offs[1] as usize]).unwrap();
        let lo1 = core::str::from_utf8(&h._data[h._offs[2] as usize..h._offs[3] as usize]).unwrap();
        assert_eq!(lo0, "9e-41");
        assert_eq!(lo1, "2e-40");
    }
}
