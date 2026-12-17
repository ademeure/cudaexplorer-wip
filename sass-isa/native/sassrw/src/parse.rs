//! Fast SASS instruction parser matching `sass_rw_rules.py` and `sass_rw.py`.

use std::borrow::Cow;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RegKind {
    R = 0,
    UR = 1,
    P = 2,
    UP = 3,
}

impl RegKind {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            RegKind::R => "R",
            RegKind::UR => "UR",
            RegKind::P => "P",
            RegKind::UP => "UP",
        }
    }

    #[inline]
    pub fn is_pred(self) -> bool {
        matches!(self, RegKind::P | RegKind::UP)
    }

    #[inline]
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(RegKind::R),
            1 => Some(RegKind::UR),
            2 => Some(RegKind::P),
            3 => Some(RegKind::UP),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RegId(pub u32);

impl RegId {
    #[inline]
    pub fn new(kind: RegKind, num: u16) -> Self {
        Self(((kind as u32) << 24) | (num as u32))
    }

    #[inline]
    pub fn kind(self) -> RegKind {
        match (self.0 >> 24) as u8 {
            0 => RegKind::R,
            1 => RegKind::UR,
            2 => RegKind::P,
            _ => RegKind::UP,
        }
    }

    #[inline]
    pub fn num(self) -> u16 {
        (self.0 & 0xFFFF) as u16
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokCtx {
    Bare = 0,
    Mem = 1,
    Desc = 2,
    Tmem = 3,
}

#[derive(Clone, Copy, Debug)]
pub struct RegMatch {
    pub start: usize,
    pub end: usize,
    pub kind: RegKind,
    pub num: Option<u16>, // None for Z or T
    pub is_zt: bool,
    pub dot64: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct OperandRegTok {
    pub op_idx: u8,
    pub sub_idx: u8,
    pub kind: RegKind,
    pub base: u16,
    pub dot64: bool,
    pub ctx: TokCtx,
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Find all matches of `REG_RE = \b(UR|UP|R|P)(\d+|Z|T)\b(\.64)?` in `tok`.
pub fn find_reg_matches(tok: &str, out: &mut Vec<RegMatch>) {
    out.clear();
    let b = tok.as_bytes();
    let len = b.len();
    let mut i = 0usize;
    while i < len {
        // Word boundary before prefix.
        if i > 0 && is_word_byte(b[i - 1]) {
            i += 1;
            continue;
        }
        let (kind, klen) = if b[i..].starts_with(b"UR") {
            (RegKind::UR, 2)
        } else if b[i..].starts_with(b"UP") {
            (RegKind::UP, 2)
        } else if b[i] == b'R' {
            (RegKind::R, 1)
        } else if b[i] == b'P' {
            (RegKind::P, 1)
        } else {
            i += 1;
            continue;
        };

        let num_start = i + klen;
        if num_start >= len {
            i += 1;
            continue;
        }

        let (num_end, num, is_zt) = if b[num_start] == b'Z' || b[num_start] == b'T' {
            (num_start + 1, None, true)
        } else if b[num_start].is_ascii_digit() {
            let mut j = num_start + 1;
            while j < len && b[j].is_ascii_digit() {
                j += 1;
            }
            let val = parse_u16_bytes(&b[num_start..j]);
            (j, val, false)
        } else {
            i += 1;
            continue;
        };

        // Word boundary after (\d+|Z|T).
        if num_end < len && is_word_byte(b[num_end]) {
            i += 1;
            continue;
        }
        // If digits overflowed u16 (impossible for valid regs, e.g. 9999999), skip safely.
        if !is_zt && num.is_none() {
            i = num_end;
            continue;
        }

        let (end, dot64) = if b[num_end..].starts_with(b".64") {
            (num_end + 3, true)
        } else {
            (num_end, false)
        };

        out.push(RegMatch {
            start: i,
            end,
            kind,
            num,
            is_zt,
            dot64,
        });
        i = end;
    }
}

#[inline]
pub fn parse_u16_bytes(b: &[u8]) -> Option<u16> {
    let mut acc: u32 = 0;
    if b.is_empty() {
        return None;
    }
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((c - b'0') as u32)?;
        if acc > u16::MAX as u32 {
            return None;
        }
    }
    Some(acc as u16)
}

pub fn fullmatch_reg_id(s: &str) -> Option<RegId> {
    let b = s.as_bytes();
    let (kind, klen) = if b.starts_with(b"UR") {
        (RegKind::UR, 2)
    } else if b.starts_with(b"UP") {
        (RegKind::UP, 2)
    } else if b.starts_with(b"R") {
        (RegKind::R, 1)
    } else if b.starts_with(b"P") {
        (RegKind::P, 1)
    } else {
        return None;
    };
    let rest = &b[klen..];
    if rest.is_empty() {
        return None;
    }
    let num = parse_u16_bytes(rest)?;
    Some(RegId::new(kind, num))
}

/// Match `^@(!?)(U?P)(\d+|T)\s+` on trimmed `text`.
/// Returns `(guard_reg, rest_start_byte_offset)`.
pub fn match_guard(text: &str) -> Option<(Option<RegId>, usize)> {
    let b = text.as_bytes();
    if !b.starts_with(b"@") {
        return None;
    }
    let mut i = 1;
    if i < b.len() && b[i] == b'!' {
        i += 1;
    }
    let kind = if b.get(i..i + 2) == Some(b"UP") {
        i += 2;
        RegKind::UP
    } else if b.get(i) == Some(&b'P') {
        i += 1;
        RegKind::P
    } else {
        return None;
    };
    if i >= b.len() {
        return None;
    }
    let guard_reg = if b[i] == b'T' {
        i += 1;
        None
    } else if b[i].is_ascii_digit() {
        let s = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let num = parse_u16_bytes(&b[s..i])?;
        Some(RegId::new(kind, num))
    } else {
        return None;
    };
    // Require `\s+` (at least one whitespace char).
    let rest = text.get(i..)?;
    let mut ws_bytes = 0usize;
    for ch in rest.chars() {
        if ch.is_whitespace() {
            ws_bytes += ch.len_utf8();
        } else {
            break;
        }
    }
    if ws_bytes == 0 {
        return None;
    }
    Some((guard_reg, i + ws_bytes))
}

/// The largest register number the port takes. Every width a rule computes is at most
/// 16,384 units (see `MAX_MOD_NUM`), a synth entry's width is capped at 256, and an MMA
/// oracle width from the image is at most `classify::MAX_IMAGE_WIDTH`, so a base of at most
/// 4095 keeps every unit inside the u16 register numbers, and no unit is dropped or wrapped.
pub const MAX_REG_NUM: u32 = 4095;
/// The most operands, and the most register tokens in one operand, the port takes. Token
/// positions are u8, and real rows hold far fewer.
pub const MAX_OPERANDS: usize = 64;
/// The largest number inside a modifier the rules read a number from (`x16`, `16dp256bit`,
/// `64x256x16`, `F32x4`). With it, the widest width a rule computes from a modifier is
/// 512 * 512 * 64 / 1024 = 16,384 units, which fits every integer type the rules use.
pub const MAX_MOD_NUM: u32 = 512;
/// The longest text the port takes, in bytes. Python's `int` refuses a decimal of more digits
/// than `sys.get_int_max_str_digits()`, whose smallest allowed value is 640, so a text of at
/// most 600 bytes can hold no number Python refuses and the port reads.
pub const MAX_TEXT_LEN: usize = 600;

/// The domain the port is proven on. `classify_inst` and `compute_operand_roles` hand every
/// text outside it to Python (status 1), so the port never answers what it was not written for:
///
/// - The text is at most `MAX_TEXT_LEN` bytes. With `sys.set_int_max_str_digits(640)`, the
///   mask of `"LDG.E.256 R4, R8, [R2.64], " + "0" * 641` makes Python's `int(mask, 0)` raise,
///   so Python uses the widths for an absent mask, where the port read the mask as zero.
/// - Every byte is printable ASCII, a tab, a line feed or a carriage return. Python's `\b`,
///   `\d`, `\s`, `str.strip` and `int` read Unicode, and its `\s` also takes 0x0b, 0x0c and
///   0x1c to 0x1f, where the port's ASCII tests differ.
/// - Every register token `REG_RE` finds, in the whole text (so the guard too) and in each
///   operand after `.reuse` is removed, is spelled without a leading zero and numbers at most
///   `MAX_REG_NUM`. Python's roles keep the text's spelling (`R01`), where the port's
///   register ids normalize it, and the port's u16 numbers cannot hold R65536.
/// - There are at most `MAX_OPERANDS` operands, and at most `MAX_OPERANDS` register tokens
///   in one operand.
/// - Every digit run inside a modifier that holds a lowercase letter has at most three digits
///   and is at most `MAX_MOD_NUM` (see `mod_in_domain`).
/// - The opcode holds no `|`. Python's keys join the opcode, the shape and the counts with
///   `|`, and `form_key` takes the shape back with `split("|")[1]`, so a `|` in the opcode
///   gives Python another source-form key than the port's. The other separators in the keys
///   (`,` and `.` in a posset) only ever join numbers, and the shape is letters alone.
pub fn text_in_domain(text: &str, p: &ParsedInst) -> bool {
    if text.len() > MAX_TEXT_LEN {
        return false;
    }
    let bytes_ok = text
        .bytes()
        .all(|c| (0x20..=0x7e).contains(&c) || c == b'\t' || c == b'\n' || c == b'\r');
    if !bytes_ok || p.ops.len() > MAX_OPERANDS || p.opc.contains('|') {
        return false;
    }
    if count_reg_tokens_in_domain(p.trimmed).is_none() {
        return false;
    }
    for op in &p.ops {
        match count_reg_tokens_in_domain(op) {
            Some(n) if n <= MAX_OPERANDS => {}
            _ => return false,
        }
    }
    p.mods.iter().all(|m| mod_in_domain(m))
}

/// Whether a register id passed in from Python (the roles' `rw_reads` and `rw_writes`) is
/// one the port's ids hold: a known kind and no bits between the u16 number and the kind.
/// The roles only compare these ids, so any u16 number is safe (an in-domain text reads
/// R4096 and above through widths). The bridge must refuse a number of 2^24 or more itself,
/// because it lands in the kind bits and reads as another register here.
pub fn reg_id_in_domain(r: RegId) -> bool {
    (r.0 >> 24) <= 3 && (r.0 & 0x00FF_0000) == 0
}

/// Counts the register tokens `REG_RE` finds in `s` (RZ and PT included), or returns None
/// when one of them is spelled with a leading zero or numbers above `MAX_REG_NUM`. It visits
/// every position `REG_RE` could start a match at, so it sees exactly the tokens
/// `find_reg_matches` returns for in-domain text.
fn count_reg_tokens_in_domain(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        let at_boundary = i == 0 || !is_word_byte(b[i - 1]);
        let klen = if !at_boundary {
            0
        } else if b[i..].starts_with(b"UR") || b[i..].starts_with(b"UP") {
            2
        } else if b[i] == b'R' || b[i] == b'P' {
            1
        } else {
            0
        };
        if klen == 0 {
            i += 1;
            continue;
        }
        let start = i + klen;
        let mut end = start;
        while end < b.len() && b[end].is_ascii_digit() {
            end += 1;
        }
        let is_zt = end == start && start < b.len() && (b[start] == b'Z' || b[start] == b'T');
        if is_zt {
            end = start + 1;
        }
        if end > start && (end == b.len() || !is_word_byte(b[end])) {
            count += 1;
            if !is_zt {
                let digits = &b[start..end];
                if digits.len() > 4 || (digits.len() > 1 && digits[0] == b'0') {
                    return None;
                }
                let mut value = 0u32;
                for &c in digits {
                    value = value * 10 + u32::from(c - b'0');
                }
                if value > MAX_REG_NUM {
                    return None;
                }
            }
        }
        i += 1;
    }
    Some(count)
}

/// Whether the port reads a modifier's numbers exactly. The rules, Python's and the port's,
/// read a number only out of a modifier that holds a lowercase letter (`F32x4`, `x16`,
/// `64x256x16` and `16dp256bit`, through `_VEC_MOD_RE`, `x(\d+)`, `GMMA_SHAPE_RE` and
/// `16dp(\d+)bit`), or out of a whole modifier (`128`, `1`, `16816`, and the one digit of
/// `2D`). So only a modifier with a lowercase letter has its digit runs limited, to at most
/// three digits and at most `MAX_MOD_NUM`, where a longer run would overflow the port's
/// integers but not Python's. Every other modifier (`MT1616`, `M816`, `N3210`,
/// `VALIDCHK_80000000`) is only ever compared whole, so its digits may be any length.
fn mod_in_domain(m: &str) -> bool {
    let b = m.as_bytes();
    if !b.iter().any(|c| c.is_ascii_lowercase()) {
        return true;
    }
    let mut i = 0usize;
    while i < b.len() {
        if !b[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        let mut value = 0u32;
        while i < b.len() && b[i].is_ascii_digit() {
            if i - start >= 3 {
                return false;
            }
            value = value * 10 + u32::from(b[i] - b'0');
            i += 1;
        }
        if value > MAX_MOD_NUM {
            return false;
        }
    }
    true
}

#[inline]
pub fn tok_ctx(op: &str) -> TokCtx {
    if op.starts_with("desc[") || op.starts_with("gdesc[") {
        TokCtx::Desc
    } else if op.starts_with("tmem[") || op.starts_with("idesc[") {
        TokCtx::Tmem
    } else if op.starts_with('[') {
        TokCtx::Mem
    } else {
        TokCtx::Bare
    }
}

pub fn split_operands(s: &str) -> Vec<String> {
    if s.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut depth: i32 = 0;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '[' | '{' | '(' => depth += 1,
            ']' | '}' | ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..idx].trim().to_string());
                start = idx + 1;
            }
            _ => {}
        }
    }
    let last = s[start..].trim();
    if !last.is_empty() {
        out.push(last.to_string());
    }
    out
}

pub struct ParsedInst<'a> {
    pub trimmed: &'a str,
    pub guard_end: usize,
    pub guard: Option<RegId>,
    pub opc: &'a str,
    pub root: &'a str,
    pub mods: Vec<&'a str>,
    pub ops: Vec<String>,
}

pub fn parse_inst(text: &str) -> ParsedInst<'_> {
    let trimmed = text.trim().trim_end_matches(';').trim();
    let (guard, guard_end, after_guard) = match match_guard(trimmed) {
        Some((g, end)) => (g, end, &trimmed[end..]),
        None => (None, 0, trimmed),
    };
    if after_guard.is_empty() {
        return ParsedInst {
            trimmed,
            guard_end,
            guard,
            opc: "",
            root: "",
            mods: Vec::new(),
            ops: Vec::new(),
        };
    }
    // OPC_SPLIT_RE = \s+, maxsplit=1
    let mut opc_end = after_guard.len();
    let mut rest_start = after_guard.len();
    for (idx, ch) in after_guard.char_indices() {
        if ch.is_whitespace() {
            opc_end = idx;
            let mut r = idx + ch.len_utf8();
            for ch2 in after_guard[r..].chars() {
                if ch2.is_whitespace() {
                    r += ch2.len_utf8();
                } else {
                    break;
                }
            }
            rest_start = r;
            break;
        }
    }
    let opc = &after_guard[..opc_end];
    let rest_raw = &after_guard[rest_start..];
    let ops = if rest_raw.is_empty() {
        Vec::new()
    } else if rest_raw.contains(".reuse") {
        let cleaned: Cow<'_, str> = Cow::Owned(rest_raw.replace(".reuse", ""));
        split_operands(&cleaned)
    } else {
        split_operands(rest_raw)
    };
    let mut pieces = opc.split('.');
    let root = pieces.next().unwrap_or("");
    let mods: Vec<&str> = pieces.collect();
    ParsedInst {
        trimmed,
        guard_end,
        guard,
        opc,
        root,
        mods,
        ops,
    }
}

#[inline]
pub fn is_pred_tok(tok: &str) -> bool {
    let t = tok.trim_start_matches('!');
    let b = t.as_bytes();
    let rest = if b.starts_with(b"UP") {
        &b[2..]
    } else if b.starts_with(b"P") {
        &b[1..]
    } else {
        return false;
    };
    rest == b"T" || (!rest.is_empty() && rest.iter().all(|c| c.is_ascii_digit()))
}

#[inline]
pub fn is_reg_tok(tok: &str) -> bool {
    let t = tok
        .trim_start_matches(|c| matches!(c, '!' | '-' | '~' | '|'))
        .trim_end_matches('|');
    let head = t.split('.').next().unwrap_or("");
    let b = head.as_bytes();
    let rest = if b.starts_with(b"UR") {
        &b[2..]
    } else if b.starts_with(b"R") {
        &b[1..]
    } else {
        return false;
    };
    rest == b"Z" || (!rest.is_empty() && rest.iter().all(|c| c.is_ascii_digit()))
}

/// Check `r"\bcx\s*\[\s*$"` on `tok[..pos]`.
#[inline]
pub fn has_cx_handle_before(tok: &str, pos: usize) -> bool {
    let b = &tok.as_bytes()[..pos];
    let mut i = b.len();
    while i > 0 && b[i - 1].is_ascii_whitespace() {
        i -= 1;
    }
    if i == 0 || b[i - 1] != b'[' {
        return false;
    }
    i -= 1;
    while i > 0 && b[i - 1].is_ascii_whitespace() {
        i -= 1;
    }
    if i < 2 || &b[i - 2..i] != b"cx" {
        return false;
    }
    i == 2 || !is_word_byte(b[i - 3])
}

#[inline]
fn starts_with_pred_word(t: &str) -> Option<char> {
    let b = t.as_bytes();
    let (ch, klen) = if b.starts_with(b"UP") {
        ('V', 2)
    } else if b.starts_with(b"P") {
        ('P', 1)
    } else {
        return None;
    };
    let rest = &b[klen..];
    let end = if rest.starts_with(b"T") {
        1
    } else if !rest.is_empty() && rest[0].is_ascii_digit() {
        let mut j = 1;
        while j < rest.len() && rest[j].is_ascii_digit() {
            j += 1;
        }
        j
    } else {
        return None;
    };
    if end < rest.len() && is_word_byte(rest[end]) {
        return None;
    }
    Some(ch)
}

#[inline]
fn starts_with_reg_word(t: &str, prefix: &[u8]) -> bool {
    let b = t.as_bytes();
    if !b.starts_with(prefix) {
        return false;
    }
    let rest = &b[prefix.len()..];
    let end = if rest.starts_with(b"Z") {
        1
    } else if !rest.is_empty() && rest[0].is_ascii_digit() {
        let mut j = 1;
        while j < rest.len() && rest[j].is_ascii_digit() {
            j += 1;
        }
        j
    } else {
        return false;
    };
    end == rest.len() || !is_word_byte(rest[end])
}

#[inline]
fn starts_with_imm_shape(t: &str) -> bool {
    let b = t.as_bytes();
    if b.is_empty() {
        return false;
    }
    if b[0].is_ascii_digit() {
        return true;
    }
    if b[0] == b'-' && b.get(1).is_some_and(|c| c.is_ascii_digit()) {
        return true;
    }
    b.starts_with(b"0x") || b.starts_with(b"INF") || b.starts_with(b"QNAN")
}

pub fn operand_shape(ops: &[String]) -> String {
    let mut out = String::with_capacity(ops.len());
    for op in ops {
        let t = op.trim_start_matches(|c| matches!(c, '!' | '-' | '~' | '|'));
        match tok_ctx(op) {
            TokCtx::Desc => out.push('D'),
            TokCtx::Tmem => out.push('T'),
            TokCtx::Mem => out.push('M'),
            TokCtx::Bare => {
                if let Some(pch) = starts_with_pred_word(t) {
                    out.push(pch);
                } else if starts_with_reg_word(t, b"UR") {
                    out.push('U');
                } else if starts_with_reg_word(t, b"R") {
                    out.push('R');
                } else if starts_with_imm_shape(t) {
                    out.push('I');
                } else {
                    out.push('O');
                }
            }
        }
    }
    out
}

#[inline]
pub fn is_paired_f32(root: &str) -> bool {
    matches!(root, "FFMA2" | "FADD2" | "FMUL2")
}

/// Match `r"\.F32(?!x)"`.
#[inline]
pub fn has_f32_scalar(op: &str) -> bool {
    let b = op.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = op[pos..].find(".F32") {
        let after = pos + rel + 4;
        if b.get(after) != Some(&b'x') {
            return true;
        }
        pos = after;
    }
    false
}

pub fn rw_shape_for_opc(opc: &str, ops: &[String]) -> String {
    let shape = operand_shape(ops);
    let root = opc.split('.').next().unwrap_or("");
    if !is_paired_f32(root) {
        return shape;
    }
    let mut adjusted = String::with_capacity(shape.len());
    for (ch, op) in shape.chars().zip(ops.iter()) {
        if (ch == 'R' || ch == 'U') && has_f32_scalar(op) {
            adjusted.push(ch.to_ascii_lowercase());
        } else {
            adjusted.push(ch);
        }
    }
    adjusted
}

pub fn rw_key(opc: &str, ops: &[String], ntoks: usize) -> String {
    let shape = rw_shape_for_opc(opc, ops);
    format!("{opc}|{shape}|{ntoks}")
}

pub fn operand_reg_tokens(ops: &[String]) -> Vec<OperandRegTok> {
    let mut toks = Vec::new();
    let mut matches = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let ctx = tok_ctx(op);
        find_reg_matches(op, &mut matches);
        for (j, m) in matches.iter().enumerate() {
            if let Some(base) = m.num {
                toks.push(OperandRegTok {
                    op_idx: i as u8,
                    sub_idx: j as u8,
                    kind: m.kind,
                    base,
                    dot64: m.dot64,
                    ctx,
                });
            }
        }
    }
    toks
}

pub fn posset_str(toks: &[OperandRegTok]) -> String {
    let mut out = String::new();
    for (idx, t) in toks.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        use std::fmt::Write;
        let _ = write!(out, "{}.{}", t.op_idx, t.sub_idx);
    }
    out
}

pub fn form_key(root: &str, ops: &[String], toks: &[OperandRegTok]) -> String {
    let shape = rw_shape_for_opc(root, ops);
    let ps = posset_str(toks);
    format!("{root}|{shape}|{}|{ps}", toks.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_guard_and_ops() {
        let p = parse_inst("@!P0 LDG.E.64 R2.reuse, desc[UR4][R8.64+0x10] ;");
        assert_eq!(p.guard, Some(RegId::new(RegKind::P, 0)));
        assert_eq!(p.opc, "LDG.E.64");
        assert_eq!(p.root, "LDG");
        assert_eq!(p.mods, vec!["E", "64"]);
        assert_eq!(p.ops, vec!["R2", "desc[UR4][R8.64+0x10]"]);
        assert_eq!(operand_shape(&p.ops), "RD");
        let toks = operand_reg_tokens(&p.ops);
        assert_eq!(toks.len(), 3);
        assert_eq!(posset_str(&toks), "0.0,1.0,1.1");
    }

    #[test]
    fn paired_f32_rw_key() {
        let p = parse_inst("FFMA2 R4, R2.F32, R6.F32x2.HI_LO, R8.F32");
        let toks = operand_reg_tokens(&p.ops);
        assert_eq!(rw_key(p.opc, &p.ops, toks.len()), "FFMA2|RrRr|4");
    }
}
