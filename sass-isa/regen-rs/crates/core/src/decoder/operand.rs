//! Operand rendering: kind tokens, sub-operands, composites and bundles.

use super::*;

/// Render an immediate as `-0x<abs>` when sign-extended with the high bit set,
/// else `0x<v>`. `signed`: `Some` is the schema's word; `None` sign-extends only
/// at `length >= 16`. That default misses short signed offsets such as
/// `LDL R7, [R34+-0x20]` (14-bit 0x3fe0), so a learner that knows must set
/// `imm_signed`.
pub(super) fn render_imm(v: u128, length: u32, signed: Option<bool>) -> String {
    let do_sign = match signed {
        Some(true) => true,
        Some(false) => false,
        None => length >= 16,
    };
    if do_sign && length > 0 && length < 128 {
        let hi_bit = (v >> (length - 1)) & 1;
        if hi_bit != 0 {
            let modulus: u128 = 1u128 << length;
            let s: u128 = modulus - v;
            return format!("-0x{:x}", s);
        }
    }
    format!("0x{:x}", v)
}

/// Two's-complement value of a field; `None` above 128 bits.
pub(super) fn signed_field_value(v: u128, length: u32) -> Option<i128> {
    match length {
        0 => Some(0),
        1..=127 => {
            if (v >> (length - 1)) & 1 == 0 {
                Some(v as i128)
            } else {
                Some((v as i128) - (1i128 << length))
            }
        }
        128 => Some(v as i128),
        _ => None,
    }
}

/// The kind-token renderer (R, UR, P, UP, B, I, II, FI, F); public for `opstr`.
pub fn render_base(
    kind: &str,
    v: u128,
    length: u32,
    base_name: &str,
    imm_signed: Option<bool>,
    force_double_hi: bool,
    bf16: bool,
) -> String {
    let sentinel: u128 = width_mask(length);
    match kind {
        "R" => {
            if v == sentinel {
                "RZ".to_string()
            } else {
                format!("R{}", v)
            }
        }
        "UR" => {
            if v == sentinel {
                "URZ".to_string()
            } else {
                format!("UR{}", v)
            }
        }
        // A 4-bit P/UP field packs negation as bit 3: 8..15 render !P0..!PT.
        "P" | "UP" => {
            let pre = if kind == "UP" { "UP" } else { "P" };
            if length == 4 {
                let neg = if v & 0x8 != 0 { "!" } else { "" };
                let p = v & 0x7;
                if p == 7 {
                    format!("{}{}T", neg, pre)
                } else {
                    format!("{}{}{}", neg, pre, p)
                }
            } else if v == sentinel {
                format!("{}T", pre)
            } else {
                format!("{}{}", pre, v)
            }
        }
        "B" => format!("B{}", v),
        "I" | "II" => render_imm(v, length, imm_signed),
        "FI" => {
            let s = render_float(v, length, base_name, force_double_hi, bf16);
            // Lossless mode keeps a friendly token only for a plain 32-bit FP32 value that
            // re-parses exactly; everything else uses `0f<hex>`, because the assembler's
            // float parser is FP32-only.
            if LOSSLESS_FI.with(|c| c.get())
                && (length != 32
                    || is_double_hi_field(length, force_double_hi, base_name)
                    || s.contains("NAN"))
            {
                format!(
                    "0f{:0width$x}",
                    v & sentinel,
                    width = (length.min(128).div_ceil(4)) as usize
                )
            } else {
                s
            }
        }
        "F" => format!("{}", v),
        _ => format!("{}:0x{:x}", kind, v),
    }
}

/// One sub-operand token of a composite (`R2`, `0x380`); public for `opstr`.
pub fn render_sub(sub: &Value, ic: u128, base_name: &str) -> String {
    let bits_arr = sub.get("bits").and_then(|x| x.as_array());
    // Multi-window sub fields are LSB-first concatenations (STTM_tmem[URI]'s
    // `[[40,24],[72,8]]`); `length` becomes the total width for sign and scale.
    let (mut v, length) = match bits_arr {
        Some(arr) if !arr.is_empty() => field_value(arr, ic),
        _ => (0u128, 0u32),
    };
    let offset = sub
        .get("value_offset")
        .and_then(|x| x.as_i64())
        .unwrap_or(0);
    v = apply_value_offset(v, length, offset);
    let kind = sub.get("kind").and_then(|x| x.as_str()).unwrap_or("?");

    // `value_table` overrides the rendered token after the offset.
    // `value_table_when` gates the whole table: an address base's all-ones value is
    // RZ under a 32-bit size selector but has no name (`???255`) under the 64-bit
    // one. With no variant context an op_index clause fails closed.
    let vt_token: Option<&str> = sub
        .get("value_table")
        .and_then(|x| x.as_object())
        .filter(|_| {
            sub.get("value_table_when")
                .map_or(true, |w| conditional_holds(&Value::Null, ic, w))
        })
        .and_then(|vt| vt.get(&v.to_string()))
        .and_then(|x| x.as_str());

    let imm_scale = sub.get("imm_scale").and_then(|x| x.as_i64()).unwrap_or(1);
    let mut signed_opt: Option<bool> = sub.get("imm_signed").and_then(|x| x.as_bool());
    // SM100a LDS spells the two's-complement minimum as positive hex (raw 0x800000
    // renders 0x800000, 0xfffff4 renders -0xc). Explicit so the assembler can
    // invert it.
    if sub
        .get("imm_signed_min_unsigned")
        .and_then(|x| x.as_bool())
        .unwrap_or(false)
        && sub
            .get("imm_signed_min_unsigned_when")
            .map_or(true, |when| conditional_holds(&Value::Null, ic, when))
        && length > 0
        && length < 128
        && v == (1u128 << (length - 1))
    {
        signed_opt = Some(false);
    }
    // The imm_scale and signed_short branches keep "default signed".
    let signed = signed_opt.unwrap_or(true);

    let mut out = if let Some(sym) = vt_token {
        // The table replaces only the numeric render; decorations still apply.
        sym.to_string()
    } else if kind == "I" && imm_scale != 1 {
        // Sign-extend within original `length`, then scale.
        let sv = if signed {
            signed_field_value(v, length)
        } else {
            i128::try_from(v).ok()
        };
        match sv.and_then(|sv| sv.checked_mul(imm_scale as i128)) {
            Some(scaled) if scaled < 0 => format!("-0x{:x}", scaled.unsigned_abs()),
            Some(scaled) => format!("0x{:x}", scaled),
            None => render_base(kind, v, length, base_name, signed_opt, false, false),
        }
    } else if kind == "I"
        && sub
            .get("signed_short")
            .and_then(|x| x.as_bool())
            .unwrap_or(false)
        && signed_field_value(v, length).is_some_and(|s| s < 0)
    {
        let s = signed_field_value(v, length).expect("checked above");
        format!("-0x{:x}", s.unsigned_abs())
    } else {
        render_base(kind, v, length, base_name, signed_opt, false, false)
    };

    // Address-register size selector, printed on the register: `[R4.X4+0xb00]`.
    if let Some(mg) = sub.get("modifier_group") {
        // The same activation path as every other group: LDS address-scale bits are
        // silent when the address register is RZ.
        if let Some((tok, _, _)) = active_group_token(mg, ic) {
            out.push('.');
            out.push_str(tok.trim_end_matches('.'));
        }
    }

    if let Some(post) = sub.get("constant_post").and_then(|x| x.as_array()) {
        for tok in post {
            if let Some(s) = tok.as_str() {
                out.push('.');
                out.push_str(s);
            }
        }
    }
    out
}

pub(super) fn composite_template(kind: &str) -> Option<(&'static str, &'static [&'static str])> {
    match kind {
        "c[I][I]" | "c[I][II]" => Some(("c[{0}][{1}]", &["bank", "addr"])),
        "cx[UR][I]" => Some(("cx[{0}][{1}]", &["bank", "addr"])),
        _ => None,
    }
}

/// Does `render_composite` have a grammar for `kind`? Others render nothing, so
/// Gen-1 checks before stating a kind. Keep in lockstep with its tail.
pub fn composite_kind_renders(kind: &str) -> bool {
    composite_template(kind).is_some()
        || BANK_WRAPPERS
            .iter()
            .any(|(pat, _, c_form)| kind.starts_with(pat) && (!c_form || kind.ends_with(']')))
        || kind.starts_with("tmem[")
        || kind.starts_with("a[")
        || (kind.starts_with('[') && kind.ends_with(']'))
        || is_bundle_kind(kind)
}

pub(super) fn composite_group_separator(o: &Value, ic: u128) -> &str {
    // Oracle-learned separator cases; the static separator is the fallback.
    if let Some(cases) = o.get("group_separator_cases").and_then(|x| x.as_array()) {
        for case in cases {
            let Some(when) = case.get("when") else {
                continue;
            };
            if conditional_holds(&Value::Null, ic, when) {
                return case.get("separator").and_then(|x| x.as_str()).unwrap_or("");
            }
        }
    }
    o.get("group_separator")
        .and_then(|x| x.as_str())
        .unwrap_or("")
}

/// The bank-wrapper grammars, `(kind pattern, prefix, c-form)`. Other kinds get
/// no wrapper, so Gen-1 consults this instead of inventing kind strings.
pub const BANK_WRAPPERS: [(&str, &str, bool); 5] = [
    ("desc[UR]", "desc", false),
    ("gdesc[UR]", "gdesc", false),
    ("idesc[UR]", "idesc", false),
    ("c[I][", "c", true),
    ("cx[UR][", "cx", true),
];

/// The R base an `RUR`/`RURI` address operand keeps in its own field when no
/// sub-operand owns it, as `R<n>`. nvdisasm prints any non-RZ base
/// (sm_75 `ATOMG_P_R_RURI_R`: `[R0.U32+UR4+0x8]`), and printing it lets every
/// round-trip gate see a base no text wrote. The size suffix the schema does not
/// name is rendered as the group's raw value (`R0.???0`), so the text cannot be
/// assembled back as a different word. RZ prints nothing, as before.
pub(super) fn hidden_r_base(o: &Value, subs: &[Value], ic: u128) -> Option<String> {
    let kind = o.get("kind").and_then(|x| x.as_str()).unwrap_or("");
    if !kind.starts_with("RUR") {
        return None;
    }
    let own = o.get("bits").and_then(|x| x.as_array())?;
    let covers = |bits: &[Value], b: u32| {
        bits.iter().any(|w| {
            let a = w.as_array();
            let st = a.and_then(|a| a.first()).and_then(|x| x.as_u64());
            let ln = a.and_then(|a| a.get(1)).and_then(|x| x.as_u64());
            matches!((st, ln), (Some(s), Some(l)) if (s as u32) <= b && b < (s + l) as u32)
        })
    };
    // A sub-operand holding any own bit renders the base itself.
    for s in subs {
        if s.get("role").and_then(|x| x.as_str()) == Some("r_addr") {
            return None;
        }
        let sb = s.get("bits").and_then(|x| x.as_array()).map(|a| a.as_slice()).unwrap_or(&[]);
        for w in own {
            let a = w.as_array()?;
            let st = a.first()?.as_u64()? as u32;
            let ln = a.get(1)?.as_u64()? as u32;
            if (st..st + ln).any(|b| covers(sb, b)) {
                return None;
            }
        }
    }
    let (v, len) = field_value(own, ic);
    if len == 0 || len > 16 || v == width_mask(len) {
        return None;
    }
    match o.get("modifier_group").filter(|g| g.is_object()) {
        Some(g) => Some(format!("R{}.???{}", v, group_value(g, ic))),
        None => Some(format!("R{}", v)),
    }
}

pub(super) fn render_composite(o: &Value, ic: u128, base_name: &str) -> Option<String> {
    let subs = o.get("sub_operands").and_then(|x| x.as_array())?;
    if subs.is_empty() {
        return None;
    }
    // Exact structural dedup; same-role entries with different windows are
    // mode-selected alternatives and stay.
    let mut deduped: Vec<&Value> = Vec::new();
    for s in subs {
        if !deduped.iter().any(|d| *d == s) {
            deduped.push(s);
        }
    }

    // Filter by emit_bit_set / emit_bit_clear.
    let mut filtered: Vec<&Value> = Vec::new();
    for s in deduped {
        // Field-only clauses with no variant context: an op_index clause fails closed.
        if let Some(when) = s.get("emit_when") {
            if !conditional_holds(&Value::Null, ic, when) {
                continue;
            }
        }
        if let Some(b) = s.get("emit_bit_set").and_then(|x| x.as_u64()) {
            if bit_field(ic, b as u32, 1) == 0 {
                continue;
            }
        }
        if let Some(b) = s.get("emit_bit_clear").and_then(|x| x.as_u64()) {
            if bit_field(ic, b as u32, 1) != 0 {
                continue;
            }
        }
        filtered.push(s);
    }

    let kind = o.get("kind").and_then(|x| x.as_str()).unwrap_or("");
    let rendered: Vec<String> = filtered
        .iter()
        .map(|s| render_sub(s, ic, base_name))
        .collect();
    let roles: Vec<Option<&str>> = filtered
        .iter()
        .map(|s| s.get("role").and_then(|x| x.as_str()))
        .collect();

    if let Some((tpl, expected_roles)) = composite_template(kind) {
        let role_set: std::collections::BTreeSet<&str> = roles.iter().filter_map(|r| *r).collect();
        let exp_set: std::collections::BTreeSet<&str> = expected_roles.iter().copied().collect();
        let all_present = expected_roles.iter().all(|r| role_set.contains(r));
        if all_present && role_set == exp_set {
            let mut by_role: BTreeMap<&str, &str> = BTreeMap::new();
            for (i, r) in roles.iter().enumerate() {
                if let Some(role) = r {
                    by_role.insert(role, rendered[i].as_str());
                }
            }
            // Format `tpl` by replacing `{0}`, `{1}`, ... with by_role[expected_roles[i]].
            let mut out = tpl.to_string();
            for (i, role) in expected_roles.iter().enumerate() {
                let placeholder = format!("{{{}}}", i);
                let val = by_role.get(role).copied().unwrap_or("?");
                out = out.replace(&placeholder, val);
            }
            let separator = composite_group_separator(o, ic);
            if !separator.is_empty() {
                out = out.replace("][", &format!("]{}[", separator));
            }
            return Some(out);
        }
    }

    // Fallback path.
    let mut keep_reg_sentinels = kind == "RURI" || kind == "RUR";
    let mut elide_roles: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    let erq = o.get("elide_reg_sentinels");
    if let Some(b) = erq.and_then(|x| x.as_bool()) {
        if b {
            keep_reg_sentinels = false;
        }
    } else if let Some(arr) = erq.and_then(|x| x.as_array()) {
        for r in arr {
            if let Some(s) = r.as_str() {
                elide_roles.insert(s);
            }
        }
    }
    if o.get("keep_reg_sentinels").and_then(|x| x.as_bool()) == Some(true) {
        keep_reg_sentinels = true;
    }

    // A mode bit selects `desc[UR][R]` or the direct `[R+UR+imm]` form, where the
    // UR becomes an in-bracket `ur_addr`.
    let force_direct = o.get("direct_address").and_then(|x| x.as_bool()) == Some(true)
        || o.get("desc_mode_when")
            .map(|when| !conditional_holds(&Value::Null, ic, when))
            .or_else(|| {
                o.get("desc_mode_bit").and_then(|m| {
                    let b = m.get("bit")?.as_u64()? as u32;
                    let dv = m.get("desc_value").and_then(|x| x.as_u64()).unwrap_or(1);
                    Some(bit_field(ic, b, 1) != dv as u128)
                })
            })
            .unwrap_or(false);

    let mut bank: Option<&str> = None;
    let mut by_role: BTreeMap<&str, &str> = BTreeMap::new();
    let mut last_by_role: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, r) in roles.iter().enumerate() {
        match *r {
            Some("ur_bank") | Some("bank") => bank = Some(rendered[i].as_str()),
            Some(role) => {
                // Later roles overwrite earlier ones.
                by_role.insert(role, rendered[i].as_str());
                last_by_role.insert(role, i);
            }
            None => {}
        }
    }

    let mut addr_pairs: Vec<&str> = Vec::new();
    if force_direct {
        // direct form: [r_addr + ur_addr + imm]; the desc bank becomes the in-bracket UR offset
        for role in ["r_addr", "ur_addr", "imm"] {
            let tok = if role == "ur_addr" {
                // Whether the bank doubles as the in-bracket UR is per operand (sm_80 LDG
                // renders `[R+URn]`, `desc[URn][R]` or nothing on three planes).
                // `direct_bank_as_ur`: absent = always, `false` = never, `true` = always, an
                // array = the oracle's condition.
                by_role.get("ur_addr").copied().or_else(|| {
                    match o.get("direct_bank_as_ur") {
                        None => bank,
                        Some(Value::Bool(b)) => {
                            if *b {
                                bank
                            } else {
                                None
                            }
                        }
                        // Field-only clauses need no variant context; passing
                        // Null makes an accidental operand-index clause fail
                        // closed, exactly as `desc_mode_when` does above.
                        Some(when @ Value::Array(_)) => {
                            if conditional_holds(&Value::Null, ic, when) {
                                bank
                            } else {
                                None
                            }
                        }
                        Some(_) => bank,
                    }
                })
            } else {
                by_role.get(role).copied()
            };
            if let Some(t) = tok {
                // Measured exception (LDG_1981 renders `[R2.64+URZ]`): the schema spells it.
                if role == "ur_addr"
                    && t == "URZ"
                    && o.get("direct_ur_sentinel_renders").and_then(|x| x.as_bool()) != Some(true)
                {
                    continue;
                }
                if role == "r_addr" && t == "RZ" {
                    continue;
                }
                if role == "imm" && t == "0x0" {
                    continue;
                }
                addr_pairs.push(t);
            }
        }
    } else if keep_reg_sentinels {
        for role in ["r_addr", "ur_addr", "imm"] {
            let tok = match by_role.get(role) {
                Some(t) => *t,
                None => continue,
            };
            if role == "imm" && tok == "0x0" {
                continue;
            }
            if elide_roles.contains(role) {
                if role == "r_addr" && tok == "RZ" {
                    continue;
                }
                if role == "ur_addr" && tok == "URZ" {
                    continue;
                }
            }
            addr_pairs.push(tok);
        }
        // Append other roles (e.g. plain `addr`) in original order.
        for (i, r) in roles.iter().enumerate() {
            match *r {
                Some("ur_bank") | Some("bank") | Some("r_addr") | Some("ur_addr") | Some("imm") => {
                    continue
                }
                Some(role) if last_by_role.get(role) == Some(&i) => {
                    addr_pairs.push(rendered[i].as_str())
                }
                Some(_) => continue,
                None => {}
            }
        }
    } else {
        for (i, r) in roles.iter().enumerate() {
            let role = match *r {
                Some(s) => s,
                None => continue,
            };
            // Overlapping alternatives for one role: the later entry wins, as in the role map.
            if last_by_role.get(role) != Some(&i) {
                continue;
            }
            if role == "ur_bank" || role == "bank" {
                continue;
            }
            let tok = rendered[i].as_str();
            if role == "ur_addr" && tok == "URZ" {
                continue;
            }
            if role == "r_addr" && tok == "RZ" {
                continue;
            }
            if role == "imm" && tok == "0x0" {
                continue;
            }
            addr_pairs.push(tok);
        }
        // No empty bracket: fall back to the preferred role.
        if addr_pairs.is_empty() {
            let prefer_imm = kind.starts_with("cx[UR]");
            let preferred: [&str; 3] = if prefer_imm {
                ["imm", "r_addr", "ur_addr"]
            } else {
                ["r_addr", "ur_addr", "imm"]
            };
            for role in preferred {
                if let Some(tok) = by_role.get(role) {
                    addr_pairs.push(*tok);
                    break;
                }
            }
        }
    }
    let hidden_base = hidden_r_base(o, subs, ic);
    if let Some(b) = hidden_base.as_deref() {
        addr_pairs.insert(0, b);
    }

    let body = addr_pairs.join("+");

    if force_direct {
        return Some(format!("[{}]", body));
    }
    // `pfx[bank]` / `pfx[bank][body]`; c-forms also need a closing bracket and
    // honour `group_separator_cases`.
    for (pat, pfx, c_form) in BANK_WRAPPERS {
        if !kind.starts_with(pat) || (c_form && !kind.ends_with(']')) {
            continue;
        }
        let mut out = if body.is_empty() {
            format!("{}[{}]", pfx, bank.unwrap_or("?"))
        } else {
            format!("{}[{}][{}]", pfx, bank.unwrap_or("?"), body)
        };
        if c_form {
            let separator = composite_group_separator(o, ic);
            if !separator.is_empty() {
                out = out.replace("][", &format!("]{}[", separator));
            }
        }
        return Some(out);
    }
    if kind.starts_with("tmem[") {
        return Some(format!("tmem[{}]", body));
    }
    if kind.starts_with("a[") {
        return Some(format!("a[{}]", body));
    }
    if kind.starts_with('[') && kind.ends_with(']') {
        return Some(format!("[{}]", body));
    }
    // Bundle kinds without brackets (RUR, RURI, RI, URI, …).
    if is_bundle_kind(kind) {
        return Some(format!("[{}]", body));
    }
    None
}

/// `^(R|UR|SN\w+)?(R|UR|I){1,}$`: bracket-less bundle kinds. Public: the
/// learners' composite parsers use the same grammar.
pub fn is_bundle_kind(kind: &str) -> bool {
    if kind.is_empty() {
        return false;
    }
    // Try empty prefix first (most common case for bare kinds like "R", "RUR").
    if consume_segments(kind) {
        return true;
    }
    // Try prefix "R"
    if let Some(rest) = kind.strip_prefix('R') {
        if consume_segments(rest) {
            return true;
        }
    }
    // Try prefix "UR"
    if let Some(rest) = kind.strip_prefix("UR") {
        if consume_segments(rest) {
            return true;
        }
    }
    // `\w+` backtracks: try every split ("SNFUR" = "F" + "UR").
    if let Some(rest) = kind.strip_prefix("SN") {
        let bs = rest.as_bytes();
        let mut maxi = 0usize;
        while maxi < bs.len() && (bs[maxi].is_ascii_alphanumeric() || bs[maxi] == b'_') {
            maxi += 1;
        }
        for i in 1..=maxi {
            if consume_segments(&rest[i..]) {
                return true;
            }
        }
    }
    false
}

pub(super) fn consume_segments(mut s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    while !s.is_empty() {
        if let Some(rest) = s.strip_prefix("UR") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix('R') {
            s = rest;
        } else if let Some(rest) = s.strip_prefix('I') {
            s = rest;
        } else {
            return false;
        }
    }
    true
}

/// Inner kind of a wrapper kind (`[R]`, `a[R]`). Public: the assembler inverts
/// this render path (`tmem[UR]` with no subs), so both share the table.
pub fn bundle_inner_kind(kind: &str) -> Option<&str> {
    if kind.is_empty() {
        return None;
    }
    if kind.starts_with('[') && kind.ends_with(']') {
        let inside = &kind[1..kind.len() - 1];
        if matches!(inside, "R" | "UR" | "I" | "UP" | "P") {
            return Some(inside);
        }
    }
    for prefix in ["a", "tmem"] {
        let opener = format!("{}[", prefix);
        if kind.starts_with(&opener) && kind.ends_with(']') {
            let inside = &kind[opener.len()..kind.len() - 1];
            if matches!(inside, "R" | "UR" | "I") {
                return Some(inside);
            }
        }
    }
    None
}

/// Single-operand render for the serve `opstr` op: f64hi and bf16 derive from the
/// optional variant as the full decode derives them.
pub fn operand_str_ctx(o: &Value, variant: Option<&Value>, ic: u128, base_name: &str) -> String {
    let f64hi = variant.map_or(false, |v| {
        is_double_hi(v, ic)
            || o.get("fi_double_hi_when")
                .map_or(false, |w| conditional_holds(v, ic, w))
    });
    let bf16 = variant.map_or(false, |v| is_bf16(v, ic));
    operand_str(o, ic, base_name, f64hi, bf16)
}

pub(super) fn operand_str(o: &Value, ic: u128, base_name: &str, f64hi: bool, bf16: bool) -> String {
    if let Some(c) = render_composite(o, ic, base_name) {
        return c;
    }
    let bits_all = match o.get("bits").and_then(|x| x.as_array()) {
        Some(a) if !a.is_empty() => a,
        _ => {
            return o
                .get("kind")
                .and_then(|x| x.as_str())
                .unwrap_or("?")
                .to_string();
        }
    };
    let kind = o.get("kind").and_then(|x| x.as_str()).unwrap_or("?");
    let first = bits_all.first().and_then(|x| x.as_array());
    let (start, mut length) = match first {
        Some(p) => {
            let s = p.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            let l = p.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            (s, l)
        }
        None => (0u32, 0u32),
    };
    let mut v = bit_field(ic, start, length);
    if bits_all.len() > 1 {
        // FI keeps only the primary 32-bit segment.
        if kind != "FI" {
            let (full, consumed) = field_value(bits_all, ic);
            v = full;
            length = consumed;
        }
    }
    let mut imm_signed: Option<bool> = o.get("imm_signed").and_then(|x| x.as_bool());
    // `imm_signed_bit {bit, signed_value}`: I2F prints unsigned in `.U*` modes and
    // signed in the elided `.S*` modes.
    if let Some(sb) = o.get("imm_signed_bit").and_then(|x| x.as_object()) {
        if let Some(b) = sb.get("bit").and_then(|x| x.as_u64()) {
            let sv = sb.get("signed_value").and_then(|x| x.as_u64()).unwrap_or(1);
            imm_signed = Some(bit_field(ic, b as u32, 1) as u64 == sv);
        }
    }
    if o
        .get("imm_signed_min_unsigned")
        .and_then(|x| x.as_bool())
        .unwrap_or(false)
        && o
            .get("imm_signed_min_unsigned_when")
            .map_or(true, |when| conditional_holds(&Value::Null, ic, when))
        && length > 0
        && length < 128
        && v == (1u128 << (length - 1))
    {
        imm_signed = Some(false);
    }

    // One window feeding two operands in lockstep (SYNCS_13B2 `.64`: `UR n`,
    // `UR n+2`); same rules as `render_sub`. Applied before `value_table`. The
    // parse direction has no counterpart.
    if let Some(off) = o.get("value_offset").and_then(|x| x.as_i64()) {
        v = apply_value_offset(v, length, off);
    }

    // `value_table_when` gates the table as on a sub-operand (sm_100a AST_0322).
    if let Some(vt) = o
        .get("value_table")
        .and_then(|x| x.as_object())
        .filter(|_| {
            o.get("value_table_when")
                .map_or(true, |w| conditional_holds(&Value::Null, ic, w))
        })
    {
        let key = v.to_string();
        if let Some(sym) = vt.get(&key).and_then(|x| x.as_str()) {
            return sym.to_string();
        }
    }

    if let Some(bt) = o.get("branch_target") {
        let scale = bt.get("scale").and_then(|x| x.as_i64()).unwrap_or(1) as i128;
        // `branch_target_offset` owns the conditional bias so the assembler can invert
        // it through `branch_target_biases`.
        let offset = branch_target_offset(bt, ic);
        // A displacement is signed. An operand that says `imm_signed: false` is an
        // unsigned target: nvdisasm 13.5 prints CALL.ABS with the field's top bit
        // set as 0x1fffffffffffff8, not -0x8, on every arch from sm_89 to sm_120a.
        // Its arithmetic is in u128, so a field of any width keeps its scale and
        // offset. A target outside u128 or a negative scale, which no schema has,
        // prints the raw field on purpose rather than a wrapped or saturated target.
        if imm_signed == Some(false) {
            let target = u128::try_from(scale)
                .ok()
                .and_then(|s| v.checked_mul(s))
                .and_then(|t| t.checked_add_signed(offset));
            return format!("0x{:x}", target.unwrap_or(v));
        }
        let signed_v = match signed_field_value(v, length) {
            Some(value) => value,
            None => return format!("0x{:x}", v),
        };
        let target = signed_v.saturating_mul(scale).saturating_add(offset);
        return if target >= 0 {
            format!("0x{:x}", target)
        } else {
            format!("-0x{:x}", target.unsigned_abs())
        };
    }

    let imm_scale = o.get("imm_scale").and_then(|x| x.as_i64()).unwrap_or(1);
    // Scale by `imm_scale`. Default signedness follows render_imm unless the
    // schema decides (RPCMOV.64 is unsigned). `None`: render unscaled.
    let scaled = |k: &str| -> Option<String> {
        if imm_scale == 1 || k != "I" {
            return None;
        }
        let do_sign = imm_signed.unwrap_or(length >= 16);
        let raw = if do_sign {
            signed_field_value(v, length)
        } else {
            i128::try_from(v).ok()
        };
        raw.and_then(|x| x.checked_mul(imm_scale as i128))
            .map(|x| if x < 0 {
                format!("-0x{:x}", x.unsigned_abs())
            } else {
                format!("0x{:x}", x)
            })
    };

    if let Some(inner) = bundle_inner_kind(kind) {
        // A bundled immediate scales like a bare one (IPA `a[I]`: nvdisasm `a[0x3fc]`
        // for field 0xff). No shipped schema sets it yet.
        let inner_render = scaled(inner).unwrap_or_else(|| {
            render_base(inner, v, length, base_name, imm_signed, f64hi, bf16)
        });
        if kind.starts_with("a[") {
            return format!("a[{}]", inner_render);
        }
        if kind.starts_with("tmem[") {
            return format!("tmem[{}]", inner_render);
        }
        return format!("[{}]", inner_render);
    }
    if let Some(s) = scaled(kind) {
        return s;
    }
    render_base(kind, v, length, base_name, imm_signed, f64hi, bf16)
}

/// A uniform-register token (`UR12`, `URZ`), whose suffix nests inside abs bars.
pub(super) fn is_uniform_reg(base: &str) -> bool {
    base == "URZ"
        || (base.len() > 2
            && base.starts_with("UR")
            && base.as_bytes()[2..].iter().all(u8::is_ascii_digit))
}

/// A sentinel operand with structural decorations always prints: nvdisasm
/// elides a bare `RZ`/`PT`, but `|RZ|.H0_H0`, `RZ.reuse` and `RZ.SIGN` render.
/// Glyph flags alone do not count (`!UPT` still elides). Gates only the value
/// elisions; an `emit_when` clause is authoritative.
pub fn operand_decorated(o: &Value, v: &Value, ic: u128) -> bool {
    if let Some(flags) = o.get("flags").and_then(|x| x.as_array()) {
        for f in flags {
            let bit = f.get("bit").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            if bit_field(ic, bit, 1) == 0 || !flag_when_holds(f, ic) {
                continue;
            }
            if let Some(name) = f.get("name").and_then(|x| x.as_str()) {
                if pre_modifier_wrap(name).is_none() {
                    return true;
                }
            }
        }
    }
    if o.get("constant_post")
        .and_then(|x| x.as_array())
        .map_or(false, |a| !a.is_empty())
    {
        return true;
    }
    let extras = o
        .get("extra_modifier_groups")
        .and_then(|x| x.as_array())
        .map(|a| a.as_slice())
        .unwrap_or(&[]);
    for g in o.get("modifier_group").into_iter().chain(extras) {
        if active_group_token(g, ic).is_some() {
            return true;
        }
    }
    if reuse_active(o, v, ic) {
        return true;
    }
    false
}

/// Append `post` (`.tok.tok`) after the register matching `sub_role` inside a
/// bracketed operand.
pub(super) fn inject_sub_postmod(base: &str, sub_role: &str, post: &str) -> String {
    let uniform = match sub_role {
        "r_addr" => false,
        "ur_addr" => true,
        _ => {
            let mut s = base.to_string();
            s.push_str(post);
            return s;
        }
    };
    let bytes = base.as_bytes();
    let n = bytes.len();
    let mut out = String::new();
    let mut i = 0usize;
    while i < n {
        if bytes[i] != b'[' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        // Find matching close.
        let mut end = i + 1;
        let mut depth = 1;
        while end < n && depth > 0 {
            match bytes[end] {
                b'[' => depth += 1,
                b']' => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                break;
            }
            end += 1;
        }
        if end >= n {
            // unmatched
            out.push_str(&base[i..]);
            return out;
        }
        let inner = &base[i + 1..end];
        if let Some(m_end) = find_register(inner, uniform) {
            // Inject after the first matching register.
            let after = &inner[m_end..];
            let mut insert = post.to_string();
            // Skip tokens already at the head of `after`.
            for tok in post
                .trim_start_matches('.')
                .split('.')
                .filter(|t| !t.is_empty())
            {
                let p1 = format!(".{}", tok);
                let p2 = format!("{}.", tok);
                if after.starts_with(&p1) || after.starts_with(&p2) {
                    insert = insert.replacen(&p1, "", 1);
                }
            }
            let new_inner = format!("{}{}{}", &inner[..m_end], insert, after);
            out.push('[');
            out.push_str(&new_inner);
            out.push(']');
            out.push_str(&base[end + 1..]);
            return out;
        }
        out.push_str(&base[i..end + 1]);
        i = end + 1;
    }
    // No matching register: append at the end.
    out.push_str(post);
    out
}

/// Byte index just past the first `R\d+`/`RZ` (or `UR\d+`/`URZ`) in `inner`.
pub(super) fn find_register(inner: &str, uniform: bool) -> Option<usize> {
    let bytes = inner.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        // Word boundary check: i==0 or prev char is non-word.
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_boundary {
            // Try to match prefix.
            let (prefix_ok, prefix_len) = if uniform {
                if i + 1 < n && bytes[i] == b'U' && bytes[i + 1] == b'R' {
                    (true, 2)
                } else {
                    (false, 0)
                }
            } else {
                // 'R' at a word boundary followed by a digit or 'Z'.
                if bytes[i] == b'R' {
                    (true, 1)
                } else {
                    (false, 0)
                }
            };
            if prefix_ok {
                // Try to consume \d+ or 'Z'.
                let after = i + prefix_len;
                if after < n && bytes[after] == b'Z' {
                    let next = after + 1;
                    if next == n || !is_word_byte(bytes[next]) {
                        return Some(next);
                    }
                }
                if after < n && bytes[after].is_ascii_digit() {
                    let mut j = after;
                    while j < n && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j == n || !is_word_byte(bytes[j]) {
                        return Some(j);
                    }
                }
            }
        }
        i += 1;
    }
    None
}

pub(crate) fn is_word_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}
