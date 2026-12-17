//! The structural-flag law: classify the oracle render delta of a flag-bit or
//! discriminator toggle over the whole line (guard, mnemonic root, ordered head
//! tokens, operands). Token lists alone let sm_120a MOV bit80 (`.64`) pass as a
//! plain flag: every probe sat at the lane-mask sentinel, where the mask operand
//! is hidden on both sides, while the real effect also drops that operand.
//!
//! Routing:
//! 1. [`RenderDelta::TokenOnly`]: pure token add/remove, a plain flag only when
//!    the moved tokens are the candidate's own name ([`is_token_only_for`]);
//! 2. [`RenderDelta::SpanOnly`]: value moves inside existing operands, same
//!    shape and postmods; a width/value modifier once attributed ([`certifies_flag`]);
//! 3. [`RenderDelta::OperandSuppression`]: exactly one operand appears or
//!    vanishes; the operand becomes conditional (`emit_when`, written by Gen-3);
//! 4. [`RenderDelta::ShapeChange`]: any other shape delta, a variant split;
//! 5. [`RenderDelta::Ambiguous`]: a `.postmod` run moved inside an operand;
//!    callers abstain.
//!
//! Whether a suppression is case 3 or 4 is the caller's knowledge: case 3 needs
//! an existing sentinel-hidden operand; an undeclared appearing operand (IMAD
//! `.X`'s carry-in) is a split.
//!
//! A variant-level flag renders as a head token ([`is_token_only_for`]); an
//! operand-owned flag (`cNEG`, `cABS`, `cNOT`, `cINV`, span widths) renders as a
//! sigil or postmod inside its operand ([`sole_moved_operand`]). [`certify_flag`]
//! demands the exact declared effect in the declared plane: head-only checking
//! left 818 of 1028 sm_120a flags unexplained, and accepting any movement on the
//! owner lets a `cABS` certify a `cNEG`.
//!
//! [`op_skeleton_parts`] splits an operand into a core skeleton, where every
//! numeric literal folds to `#` (`0xabcd` must not leak letters), and its postmod
//! runs, kept so `[R2]` vs `[R2.64]` is Ambiguous rather than a value move.

/// One line, decomposed into the law's four planes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredLine {
    /// Guard predicate WITH polarity, without `@` (`""` = none).
    pub predicate: String,
    /// Mnemonic root (before the first `.`).
    pub root: String,
    /// Ordered head dot-tokens (multiplicity preserved).
    pub tokens: Vec<String>,
    /// Raw operands, split on depth-0 `,` and ` `.
    pub ops: Vec<String>,
}

/// The law's delta classification (routing in the module docs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderDelta {
    /// Rendered text identical on both sides.
    NoChange,
    /// Only the ordered head-token multiset changed; survivors keep their order.
    TokenOnly {
        added: Vec<String>,
        removed: Vec<String>,
    },
    /// Same operand count, cores and postmods; values moved inside operands.
    SpanOnly,
    /// Exactly one operand is one-sided and the rest are identical (head tokens may
    /// differ: the bit usually adds its token too).
    OperandSuppression {
        /// Index of the one-sided operand in the LONGER side's list.
        op_index: usize,
        /// The operand is visible on the mutated line (suppressed on base).
        appears_on_mutated: bool,
    },
    /// Same cores, but a `.postmod` run moved: abstain.
    Ambiguous,
    /// Anything else: predicate or root change, reorder, kind change, ...
    ShapeChange,
}

/// Parse a rendered line into its planes; `None` for empty or garbage lines.
pub fn parse_structured(line: &str) -> Option<StructuredLine> {
    let s = line.trim().trim_end_matches(';').trim_end();
    if s.is_empty() {
        return None;
    }
    let (predicate, rest) = match s.strip_prefix('@') {
        Some(r) => match r.split_once(' ') {
            Some((p, tail)) => (p.to_string(), tail.trim_start()),
            None => (r.to_string(), ""),
        },
        None => (String::new(), s),
    };
    let (head, tail) = match rest.find(' ') {
        Some(i) => (&rest[..i], &rest[i + 1..]),
        None => (rest, ""),
    };
    let mut segs = head.split('.');
    let root = segs.next().unwrap_or("").to_string();
    if root.is_empty() || !root.chars().next().unwrap().is_ascii_alphabetic() {
        return None;
    }
    Some(StructuredLine {
        predicate,
        root,
        tokens: segs.map(|t| t.to_string()).collect(),
        ops: split_ops(tail),
    })
}

/// Bracket-aware split on depth-0 `,` and ` ` (`RET.REL R2 0x10` has no comma).
fn split_ops(tail: &str) -> Vec<String> {
    let b = tail.as_bytes();
    let mut out = Vec::new();
    let mut depth: i32 = 0;
    let mut start = 0usize;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'[' | b'(' | b'{' => depth += 1,
            b']' | b')' | b'}' => depth = (depth - 1).max(0),
            b',' | b' ' if depth == 0 => {
                let piece = tail[start..i].trim();
                if !piece.is_empty() {
                    out.push(piece.to_string());
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let piece = tail[start..].trim();
    if !piece.is_empty() {
        out.push(piece.to_string());
    }
    out
}

/// Ordered-multiset diff `(added, removed)`; after deleting the diff tokens the
/// survivors must match in order, so a pure reorder is `None`.
fn token_diff(base: &[String], mutated: &[String]) -> Option<(Vec<String>, Vec<String>)> {
    // Signed counts in first-seen order.
    let mut counts: Vec<(&str, i64)> = Vec::new();
    for t in mutated {
        match counts.iter_mut().find(|(k, _)| *k == t.as_str()) {
            Some((_, c)) => *c += 1,
            None => counts.push((t.as_str(), 1)),
        }
    }
    for t in base {
        match counts.iter_mut().find(|(k, _)| *k == t.as_str()) {
            Some((_, c)) => *c -= 1,
            None => counts.push((t.as_str(), -1)),
        }
    }
    let mut added: Vec<String> = Vec::new();
    let mut removed: Vec<String> = Vec::new();
    for (t, c) in &counts {
        for _ in 0..c.abs() {
            if *c > 0 {
                added.push(t.to_string());
            } else if *c < 0 {
                removed.push(t.to_string());
            }
        }
    }
    // Survivor sequences must match in order.
    let survivors = |seq: &[String], drop: &[String]| -> Vec<String> {
        let mut budget: Vec<(String, i64)> = Vec::new();
        for t in drop {
            match budget.iter_mut().find(|(k, _)| k == t) {
                Some((_, c)) => *c += 1,
                None => budget.push((t.clone(), 1)),
            }
        }
        let mut out = Vec::new();
        for t in seq {
            if let Some((_, c)) = budget.iter_mut().find(|(k, c)| k == t && *c > 0) {
                *c -= 1;
                continue;
            }
            out.push(t.clone());
        }
        out
    };
    if survivors(base, &removed) != survivors(mutated, &added) {
        return None;
    }
    Some((added, removed))
}

/// Head-token diff of two lines, `None` if unparseable or merely reordered.
/// [`RenderDelta::OperandSuppression`] does not constrain head tokens, so
/// callers check the candidate's own token with this.
pub fn head_token_delta(base: &str, mutated: &str) -> Option<(Vec<String>, Vec<String>)> {
    let (b, m) = (parse_structured(base)?, parse_structured(mutated)?);
    token_diff(&b.tokens, &m.tokens)
}

/// Dot-pieces of a declared name (`"64."` -> `["64"]`, `"E.128"` -> `["E", "128"]`).
pub fn token_pieces(name: &str) -> Vec<String> {
    name.split('.')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

/// The diff moved exactly all pieces of `name`, on one side, and nothing else.
pub fn token_delta_is_exactly(added: &[String], removed: &[String], name: &str) -> bool {
    let want = token_pieces(name);
    if want.is_empty() {
        return false;
    }
    fn sorted(v: &[String]) -> Vec<&str> {
        let mut x: Vec<&str> = v.iter().map(|s| s.as_str()).collect();
        x.sort_unstable();
        x
    }
    let w = sorted(&want);
    (removed.is_empty() && sorted(added) == w) || (added.is_empty() && sorted(removed) == w)
}

/// Law case 1 with identity: TokenOnly and the moved tokens are exactly `name`.
pub fn is_token_only_for(d: &RenderDelta, name: &str) -> bool {
    match d {
        RenderDelta::TokenOnly { added, removed } => token_delta_is_exactly(added, removed, name),
        _ => false,
    }
}

/// Indices of differing operands between lines of equal operand count, else `None`.
pub fn moved_operand_indices(base: &str, mutated: &str) -> Option<Vec<usize>> {
    let (b, m) = (parse_structured(base)?, parse_structured(mutated)?);
    if b.ops.len() != m.ops.len() {
        return None;
    }
    Some(
        b.ops
            .iter()
            .zip(&m.ops)
            .enumerate()
            .filter(|(_, (x, y))| x != y)
            .map(|(i, _)| i)
            .collect(),
    )
}

/// The one operand a pure operand-plane delta moved (head and count unchanged),
/// else `None`. A declared index only matches when both lists share an index
/// space, which a conditionally emitted operand breaks; [`certify_flag`] abstains then.
pub fn sole_moved_operand(base: &str, mutated: &str) -> Option<usize> {
    let (b, m) = (parse_structured(base)?, parse_structured(mutated)?);
    if b.tokens != m.tokens || b.predicate != m.predicate || b.root != m.root {
        return None;
    }
    if b.ops.len() != m.ops.len() {
        return None;
    }
    let mut moved = None;
    for (i, (x, y)) in b.ops.iter().zip(&m.ops).enumerate() {
        if x == y {
            continue;
        }
        if moved.is_some() {
            return None;
        }
        moved = Some(i);
    }
    moved
}

/// Exact-effect verdict; only `CertifiedExact` is affirmative evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlagCertification {
    /// The delta is exactly this flag's declared effect and nothing else.
    CertifiedExact,
    /// No rendered change: neutral.
    NeutralNoChange,
    /// Anything else, including unparseable lines: never evidence.
    AbstainOrRefute,
}

/// One side is the other with one more leading `sig`.
fn prefix_sigil_delta_exact(a: &str, b: &str, sig: char) -> bool {
    a.strip_prefix(sig).is_some_and(|r| r == b) || b.strip_prefix(sig).is_some_and(|r| r == a)
}

/// Identical leading `-`/`!`/`~` runs, then one remainder is `|other|`.
fn abs_delta_exact(a: &str, b: &str) -> bool {
    fn split(s: &str) -> (&str, &str) {
        let core = s.trim_start_matches(['-', '!', '~']);
        (&s[..s.len() - core.len()], core)
    }
    let (pa, ca) = split(a);
    let (pb, cb) = split(b);
    let wraps = |long: &str, short: &str| -> bool {
        long.len() == short.len() + 2
            && long.starts_with('|')
            && long.ends_with('|')
            && &long[1..long.len() - 1] == short
    };
    pa == pb && (wraps(ca, cb) || wraps(cb, ca))
}

/// One side is the other with `.name` inserted as a real postmod run (`1.5`
/// minus `.5` is a value move and must not certify a "5" flag).
fn postmod_delta_exact(a: &str, b: &str, name: &str) -> bool {
    let pieces = token_pieces(name);
    if pieces.is_empty() {
        return false;
    }
    let needle = format!(".{}", pieces.join("."));
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if long.len() != short.len() + needle.len() {
        return false;
    }
    let (lb, sb, nb) = (long.as_bytes(), short.as_bytes(), needle.as_bytes());
    let surgically_equal = (0..=short.len()).any(|at| {
        &lb[at..at + nb.len()] == nb && lb[..at] == sb[..at] && lb[at + nb.len()..] == sb[at..]
    });
    if !surgically_equal {
        return false;
    }
    let (sl, ss) = (op_skeleton_parts(long), op_skeleton_parts(short));
    if sl.core != ss.core {
        return false;
    }
    let mut rest = sl.postmods.clone();
    for p in &pieces {
        match rest.iter().position(|x| x == p) {
            Some(i) => {
                rest.remove(i);
            }
            None => return false,
        }
    }
    rest == ss.postmods
}

/// Is the delta of one operand exactly flag `name`'s effect: the `-`/`!`/`~`
/// sigil for `cNEG`/`cNOT`/`cINV`, `|…|` for `cABS`, else the `.name` postmod.
fn operand_delta_is_exactly(a: &str, b: &str, name: &str) -> bool {
    match name {
        "cNEG" => prefix_sigil_delta_exact(a, b, '-'),
        "cNOT" => prefix_sigil_delta_exact(a, b, '!'),
        "cINV" => prefix_sigil_delta_exact(a, b, '~'),
        "cABS" => abs_delta_exact(a, b),
        _ => postmod_delta_exact(a, b, name),
    }
}

/// The exact-effect law. A variant-level flag (`owner_op == None`) certifies
/// only by a pure move of its own head token; an operand-owned flag
/// (`Some(i)`) only when the head did not move, exactly operand `i` moved, and
/// its delta is the declared effect ([`operand_delta_is_exactly`]). Anything
/// looser lets a `cABS` or value change certify a `cNEG`, and an uncertain owner
/// index abstains.
pub fn certify_flag(
    base: &str,
    mutated: &str,
    name: &str,
    owner_op: Option<usize>,
) -> FlagCertification {
    use FlagCertification::*;
    let (Some(b), Some(m)) = (parse_structured(base), parse_structured(mutated)) else {
        return AbstainOrRefute;
    };
    if b == m {
        return NeutralNoChange;
    }
    if b.predicate != m.predicate || b.root != m.root {
        return AbstainOrRefute;
    }
    match owner_op {
        None => {
            if b.ops != m.ops {
                return AbstainOrRefute;
            }
            match token_diff(&b.tokens, &m.tokens) {
                Some((added, removed)) if token_delta_is_exactly(&added, &removed, name) => {
                    CertifiedExact
                }
                _ => AbstainOrRefute,
            }
        }
        Some(oi) => {
            if b.tokens != m.tokens || b.ops.len() != m.ops.len() || oi >= b.ops.len() {
                return AbstainOrRefute;
            }
            for (i, (x, y)) in b.ops.iter().zip(&m.ops).enumerate() {
                if i != oi && x != y {
                    return AbstainOrRefute;
                }
            }
            if operand_delta_is_exactly(&b.ops[oi], &m.ops[oi], name) {
                CertifiedExact
            } else {
                AbstainOrRefute
            }
        }
    }
}

/// [`certify_flag`] as "not refuted": `CertifiedExact` or `NeutralNoChange`.
/// Callers needing affirmative evidence check `CertifiedExact` themselves.
pub fn certifies_flag(base: &str, mutated: &str, name: &str, owner_op: Option<usize>) -> bool {
    certify_flag(base, mutated, name, owner_op) != FlagCertification::AbstainOrRefute
}

/// Strip the leading sigil run (`!`, `~`, `|`, and a negating `-`) and a
/// trailing abs bar.
fn strip_sigils(t: &str) -> &str {
    let mut s = t;
    loop {
        let Some(c) = s.chars().next() else { break };
        match c {
            '!' | '~' | '|' => s = &s[1..],
            '-' if !is_numeric_literal(&s[1..]) => s = &s[1..],
            _ => break,
        }
    }
    s.strip_suffix('|').unwrap_or(s)
}

fn is_numeric_literal(s: &str) -> bool {
    let t = s.strip_prefix('+').unwrap_or(s);
    let mut chars = t.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_digit())
}

/// Length of the numeric literal at `b[i]` (`[+-]?0x<hex>+` or a decimal/float),
/// so every numeric spelling collapses to one class.
fn numeric_literal_len(b: &[u8], i: usize) -> Option<usize> {
    let mut j = i;
    if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
        j += 1;
    }
    // Hexadecimal.
    if j + 1 < b.len() && b[j] == b'0' && (b[j + 1] | 0x20) == b'x' {
        let mut k = j + 2;
        while k < b.len() && (b[k] as char).is_ascii_hexdigit() {
            k += 1;
        }
        return (k > j + 2).then_some(k - i);
    }
    // Decimal / float.
    let digits_start = j;
    let mut k = j;
    while k < b.len() && b[k].is_ascii_digit() {
        k += 1;
    }
    if k == digits_start {
        return None;
    }
    if k < b.len() && b[k] == b'.' {
        let mut f = k + 1;
        while f < b.len() && b[f].is_ascii_digit() {
            f += 1;
        }
        if f > k + 1 {
            k = f;
        }
    }
    if k < b.len() && (b[k] | 0x20) == b'e' {
        let mut e = k + 1;
        if e < b.len() && (b[e] == b'+' || b[e] == b'-') {
            e += 1;
        }
        let exp_start = e;
        while e < b.len() && b[e].is_ascii_digit() {
            e += 1;
        }
        if e > exp_start {
            k = e;
        }
    }
    Some(k - i)
}

/// One operand in its two comparison planes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpSkeleton {
    /// Content-independent skeleton: registers fold to their class (`R4`/`RZ` ->
    /// `R`), literals to `#`, punctuation stays.
    pub core: String,
    /// The `.postmod` runs in order (`[R2.64]` -> `["64"]`), kept out of `core`.
    pub postmods: Vec<String>,
}

/// Decompose an operand. Equal core and postmods: a value/sigil move (case 2);
/// equal core, different postmods: case 5.
pub fn op_skeleton_parts(t: &str) -> OpSkeleton {
    let core_str = strip_sigils(t);
    let b = core_str.as_bytes();
    let mut core = String::new();
    let mut postmods: Vec<String> = Vec::new();
    let mut word = String::new();
    let mut i = 0usize;
    let flush = |w: &mut String, out: &mut String| {
        if !w.is_empty() {
            out.push_str(&fold_word(w));
            w.clear();
        }
    };
    while i < b.len() {
        // A literal only starts a piece; digits inside a word belong to it (`R2`, `SB0`).
        if word.is_empty() {
            if let Some(n) = numeric_literal_len(b, i) {
                core.push('#');
                i += n;
                continue;
            }
        }
        let c = b[i] as char;
        if c.is_ascii_alphanumeric() || c == '_' {
            word.push(c);
            i += 1;
            continue;
        }
        if c == '.' {
            // `.word` postmod run: recorded, not erased.
            flush(&mut word, &mut core);
            i += 1;
            let s = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            postmods.push(core_str[s..i].to_string());
            continue;
        }
        flush(&mut word, &mut core);
        core.push(c);
        i += 1;
    }
    flush(&mut word, &mut core);
    OpSkeleton { core, postmods }
}

/// Fold a word to its class: registers lose index and sentinel spelling (`RZ`
/// -> `R`, `PT` -> `P`, `SB0` -> `SB`); other identifiers fold each digit run to
/// `#` (`E4M3` and `E5M2` -> `E#M#`).
fn fold_word(w: &str) -> String {
    let digits_or = |rest: &str, sentinel: &str| -> bool {
        rest == sentinel || (!rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()))
    };
    if let Some(rest) = w.strip_prefix("UR") {
        if digits_or(rest, "Z") {
            return "UR".into();
        }
    }
    if let Some(rest) = w.strip_prefix("UP") {
        if digits_or(rest, "T") {
            return "UP".into();
        }
    }
    if let Some(rest) = w.strip_prefix("SB") {
        if digits_or(rest, "") {
            return "SB".into();
        }
    }
    if let Some(rest) = w.strip_prefix('R') {
        if digits_or(rest, "Z") {
            return "R".into();
        }
    }
    if let Some(rest) = w.strip_prefix('P') {
        if digits_or(rest, "T") {
            return "P".into();
        }
    }
    if let Some(rest) = w.strip_prefix('B') {
        if digits_or(rest, "") {
            return "B".into();
        }
    }
    if w.bytes().all(|c| c.is_ascii_digit()) {
        return "#".into();
    }
    let mut out = String::new();
    let mut in_digits = false;
    for c in w.chars() {
        if c.is_ascii_digit() {
            if !in_digits {
                out.push('#');
                in_digits = true;
            }
        } else {
            in_digits = false;
            out.push(c);
        }
    }
    out
}

/// Classify the delta between `base` and `mutated`.
pub fn classify_render_delta(base: &str, mutated: &str) -> RenderDelta {
    let (Some(b), Some(m)) = (parse_structured(base), parse_structured(mutated)) else {
        return RenderDelta::ShapeChange;
    };
    classify_structured(&b, &m)
}

/// [`classify_render_delta`] over parsed lines.
pub fn classify_structured(b: &StructuredLine, m: &StructuredLine) -> RenderDelta {
    // Predicate and root are never legal flag effects.
    if b.predicate != m.predicate || b.root != m.root {
        return RenderDelta::ShapeChange;
    }
    if b.ops == m.ops {
        if b.tokens == m.tokens {
            return RenderDelta::NoChange;
        }
        return match token_diff(&b.tokens, &m.tokens) {
            Some((added, removed)) => RenderDelta::TokenOnly { added, removed },
            None => RenderDelta::ShapeChange,
        };
    }
    if b.ops.len() == m.ops.len() {
        // Equal cores and postmods: a value/sigil move; a postmod move abstains.
        let mut postmod_moved = false;
        for (a, c) in b.ops.iter().zip(&m.ops) {
            if a == c {
                continue;
            }
            let (sa, sc) = (op_skeleton_parts(a), op_skeleton_parts(c));
            if sa.core != sc.core {
                return RenderDelta::ShapeChange;
            }
            if sa.postmods != sc.postmods {
                postmod_moved = true;
            }
        }
        return if postmod_moved {
            RenderDelta::Ambiguous
        } else {
            RenderDelta::SpanOnly
        };
    }
    // Count differs: exactly one one-sided operand, the rest identical in order.
    let (longer, shorter, appears_on_mutated) = if m.ops.len() > b.ops.len() {
        (&m.ops, &b.ops, true)
    } else {
        (&b.ops, &m.ops, false)
    };
    if longer.len() - shorter.len() != 1 {
        return RenderDelta::ShapeChange;
    }
    let mut dropped: Option<usize> = None;
    let (mut i, mut j) = (0usize, 0usize);
    while i < longer.len() {
        if j < shorter.len() && longer[i] == shorter[j] {
            i += 1;
            j += 1;
            continue;
        }
        if dropped.is_some() {
            return RenderDelta::ShapeChange;
        }
        dropped = Some(i);
        i += 1;
    }
    if j != shorter.len() {
        return RenderDelta::ShapeChange;
    }
    match dropped {
        Some(op_index) => RenderDelta::OperandSuppression {
            op_index,
            appears_on_mutated,
        },
        // Defensive: the lengths differ, so this is unreachable.
        None => RenderDelta::ShapeChange,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cls(a: &str, b: &str) -> RenderDelta {
        classify_render_delta(a, b)
    }

    #[test]
    fn the_sm120a_mov_case_is_suppression_not_token_only() {
        // bit80 (.64) at a non-sentinel mask: +64 and the mask imm vanishes.
        let d = cls("MOV R0, R2, 0xe", "MOV.64 R0, R2");
        assert_eq!(
            d,
            RenderDelta::OperandSuppression {
                op_index: 2,
                appears_on_mutated: false
            }
        );
        // The operand appears on the mutated side.
        let d = cls("MOV.64 R0, R2", "MOV R0, R2, 0xe");
        assert_eq!(
            d,
            RenderDelta::OperandSuppression {
                op_index: 2,
                appears_on_mutated: true
            }
        );
        // At the sentinel the same toggle is vacuously TokenOnly.
        assert_eq!(
            cls("MOV R0, R2", "MOV.64 R0, R2"),
            RenderDelta::TokenOnly {
                added: vec!["64".into()],
                removed: vec![]
            }
        );
        // The head movement is the declared name, so the caller may attribute it.
        let (a, r) = head_token_delta("MOV R0, R2, 0xe", "MOV.64 R0, R2").unwrap();
        assert!(token_delta_is_exactly(&a, &r, "64"));
        assert!(!token_delta_is_exactly(&a, &r, "128"));
    }

    #[test]
    fn imad_x_reveal_is_suppression_shape_textually() {
        // The same pattern; the caller's context routes it to a variant split.
        let d = cls("IMAD R0, R2, R4, R6", "IMAD.X R0, R2, R4, R6, P0");
        assert_eq!(
            d,
            RenderDelta::OperandSuppression {
                op_index: 4,
                appears_on_mutated: true
            }
        );
    }

    #[test]
    fn token_only_and_order() {
        assert_eq!(
            cls("FADD R0, R2, R4", "FADD.FTZ R0, R2, R4"),
            RenderDelta::TokenOnly {
                added: vec!["FTZ".into()],
                removed: vec![]
            }
        );
        // Multiplicity counts.
        assert_eq!(
            cls("QMUL4.E4M3x4 R0, R2", "QMUL4.E4M3x4.E4M3x4 R0, R2"),
            RenderDelta::TokenOnly {
                added: vec!["E4M3x4".into()],
                removed: vec![]
            }
        );
        // swap add/remove
        assert_eq!(
            cls("LDG.E.STRONG R0, [R2]", "LDG.E.WEAK R0, [R2]"),
            RenderDelta::TokenOnly {
                added: vec!["WEAK".into()],
                removed: vec!["STRONG".into()]
            }
        );
        // A pure reorder is not TokenOnly.
        assert_eq!(
            cls("LDG.E.128 R0, [R2]", "LDG.128.E R0, [R2]"),
            RenderDelta::ShapeChange
        );
        assert_eq!(cls("NOP", "NOP"), RenderDelta::NoChange);
    }

    /// TokenOnly certifies only the candidate whose own name moved.
    #[test]
    fn token_only_must_match_the_declared_name() {
        let d = cls("FADD R0, R2, R4", "FADD.FTZ R0, R2, R4");
        assert!(is_token_only_for(&d, "FTZ"));
        assert!(is_token_only_for(&d, "FTZ.")); // trailing-dot spelling
        // An unrelated candidate is not confirmed.
        assert!(!is_token_only_for(&d, "SAT"));
        assert!(!is_token_only_for(&d, ""));
        // Two tokens moved: neither name alone explains it.
        let d = cls("LDG R0, [R2]", "LDG.E.STRONG R0, [R2]");
        assert!(!is_token_only_for(&d, "E"));
        assert!(!is_token_only_for(&d, "STRONG"));
        assert!(is_token_only_for(&d, "E.STRONG"));
        // Removal counts (inverted-polarity flags).
        let d = cls("LDG.E R0, [R2]", "LDG R0, [R2]");
        assert!(is_token_only_for(&d, "E"));
        // Non-TokenOnly deltas never certify anything.
        assert!(!is_token_only_for(
            &cls("MOV R0, R2, 0xe", "MOV.64 R0, R2"),
            "64"
        ));
    }

    #[test]
    fn span_only_covers_values_and_sigils() {
        // Register value move.
        assert_eq!(cls("DADD R0, R2, R4", "DADD R0, R2, R6"), RenderDelta::SpanOnly);
        // Sentinel spelling folds into the class.
        assert_eq!(cls("DADD R0, R2, R4", "DADD R0, R2, RZ"), RenderDelta::SpanOnly);
        // Sigil toggle.
        assert_eq!(cls("DADD R0, R2, R4", "DADD R0, R2, -R4"), RenderDelta::SpanOnly);
        // A kind change is no span.
        assert_eq!(cls("DADD R0, R2, R4", "DADD R0, R2, 0x1"), RenderDelta::ShapeChange);
    }

    /// Erasing postmods would call a `.64` span spelling `SpanOnly`; it must abstain.
    #[test]
    fn postmod_moves_are_ambiguous_not_span_only() {
        assert_eq!(
            cls("LDG.E R4, [R2]", "LDG.E R4, [R2.64]"),
            RenderDelta::Ambiguous
        );
        assert_eq!(
            cls("LDG.E R4, [R2.64]", "LDG.E R4, [R2.128]"),
            RenderDelta::Ambiguous
        );
        // A co-moving value keeps it Ambiguous; a real kind change is ShapeChange.
        assert_eq!(
            cls("LDG.E R4, [R2.64]", "LDG.E R4, [R6]"),
            RenderDelta::Ambiguous
        );
        assert_eq!(
            cls("LDG.E R4, [R2.64]", "LDG.E R4, [0x10]"),
            RenderDelta::ShapeChange
        );
        // Identical postmods stay a pure value move.
        assert_eq!(
            cls("LDG.E R4, [R2.64]", "LDG.E R4, [R6.64]"),
            RenderDelta::SpanOnly
        );
    }

    /// Every numeric spelling shares one skeleton (stripping only ASCII digits
    /// gives `0x1234` -> "x" but `0xabcd` -> "xabcd").
    #[test]
    fn numeric_skeletons_are_content_independent() {
        let literals = [
            "0x0", "0x1", "0xf", "0xe", "0x10", "0x1234", "0xabcd", "0xdeadbeef", "0xABCDEF",
            "0x7f800000", "1", "42", "1.5", "2.0", "0.0", "1.5e+10", "-1.5", "-0x1", "+0x2a",
        ];
        let want = op_skeleton_parts(literals[0]);
        for l in &literals {
            let got = op_skeleton_parts(l);
            assert_eq!(
                got, want,
                "skeleton of {l:?} = {got:?} must equal that of {:?} = {want:?}",
                literals[0]
            );
        }
        // So every pair is a plain value move.
        for a in &literals {
            for b in &literals {
                let line_a = format!("FADD R0, R2, {a}");
                let line_b = format!("FADD R0, R2, {b}");
                let d = cls(&line_a, &line_b);
                let want = if a == b {
                    RenderDelta::NoChange
                } else {
                    RenderDelta::SpanOnly
                };
                assert_eq!(d, want, "{line_a:?} vs {line_b:?}");
            }
        }
        // Also inside brackets and const banks.
        assert_eq!(
            cls("LDC R0, c[0x0][0x8]", "LDC R0, c[0x0][0xabc]"),
            RenderDelta::SpanOnly
        );
        // Digit runs inside identifiers fold too.
        assert_eq!(op_skeleton_parts("E4M3").core, op_skeleton_parts("E5M2").core);
    }

    #[test]
    fn shape_change_cases() {
        // Predicate moves are never flag effects.
        assert_eq!(
            cls("@P0 TADD R0, R0", "@P2 TADD R0, R0"),
            RenderDelta::ShapeChange
        );
        // Root change.
        assert_eq!(cls("DADD R0, R2, R4", "DMUL R0, R2, R4"), RenderDelta::ShapeChange);
        // Two one-sided operands.
        assert_eq!(
            cls("IMAD R0, R2, R4, R6", "IMAD.X R0, R2, R4, R6, P0, P1"),
            RenderDelta::ShapeChange
        );
        // A one-sided operand plus a value move elsewhere.
        assert_eq!(
            cls("MOV R0, R2, 0xe", "MOV.64 R0, R4"),
            RenderDelta::ShapeChange
        );
    }

    #[test]
    fn structured_parse_planes() {
        let p = parse_structured("@!P3 LDG.E.128.STRONG.GPU R4, [R2.64] ;").unwrap();
        assert_eq!(p.predicate, "!P3");
        assert_eq!(p.root, "LDG");
        assert_eq!(p.tokens, vec!["E", "128", "STRONG", "GPU"]);
        assert_eq!(p.ops, vec!["R4", "[R2.64]"]);
        // Space-separated branch operands.
        let p = parse_structured("RET.REL.NODEC R2 0x10").unwrap();
        assert_eq!(p.ops, vec!["R2", "0x10"]);
        assert!(parse_structured("   ;").is_none());
    }

    /// An operand-owned flag certifies in the operand plane, only on its own operand.
    #[test]
    fn operand_owned_flags_certify_in_the_operand_plane() {
        // cNEG on operand 1.
        let (b, m) = ("FADD R10, R10, 0x1", "FADD R10, -R10, 0x1");
        assert_eq!(classify_render_delta(b, m), RenderDelta::SpanOnly);
        assert!(certifies_flag(b, m, "cNEG", Some(1)));
        // Not attributable to another operand,
        assert!(!certifies_flag(b, m, "cNEG", Some(2)));
        assert!(!certifies_flag(b, m, "cNEG", Some(0)));
        // nor to a head-token flag.
        assert!(!certifies_flag(b, m, "cNEG", None));
        // cABS, operand 2.
        let (b, m) = ("FFMA R20, R29, R0, 1.0", "FFMA R20, R29, |R0|, 1.0");
        assert!(certifies_flag(b, m, "cABS", Some(2)));
        assert!(!certifies_flag(b, m, "cABS", Some(1)));
        // cNOT on a trailing predicate.
        let (b, m) = ("SEL R4, RZ, 0x1, P0", "SEL R4, RZ, 0x1, !P0");
        assert!(certifies_flag(b, m, "cNOT", Some(3)));
        // A head token moving too breaks the attribution.
        let (b, m) = ("FADD R10, R10, 0x1", "FADD.FTZ R10, -R10, 0x1");
        assert!(!certifies_flag(b, m, "cNEG", Some(1)));
        // Two moving operands are not one flag.
        let (b, m) = ("FFMA R20, R29, R0, 1.0", "FFMA R20, -R29, -R0, 1.0");
        assert!(!certifies_flag(b, m, "cNEG", Some(1)));
        // Variant-level flags certify on their own token.
        let (b, m) = ("FADD R0, R2, R4", "FADD.FTZ R0, R2, R4");
        assert!(certifies_flag(b, m, "FTZ", None));
        assert!(!certifies_flag(b, m, "SAT", None));
        // Suppression never certifies a plain flag.
        assert!(!certifies_flag(
            "MOV R0, R2, 0xe",
            "MOV.64 R0, R2",
            "64",
            None
        ));
        assert!(!certifies_flag(
            "MOV R0, R2, 0xe",
            "MOV.64 R0, R2",
            "64",
            Some(1)
        ));
        // NoChange never refutes.
        assert!(certifies_flag("NOP", "NOP", "whatever", None));
    }

    /// Certification needs the exact declared effect, not any owner movement.
    #[test]
    fn certification_requires_the_exact_declared_effect() {
        use FlagCertification::*;
        // cABS must not certify cNEG, and vice versa.
        let (b, m) = ("FADD R10, R10, 0x1", "FADD R10, |R10|, 0x1");
        assert!(!certifies_flag(b, m, "cNEG", Some(1)));
        assert!(certifies_flag(b, m, "cABS", Some(1)));
        let (b, m) = ("FADD R10, R10, 0x1", "FADD R10, -R10, 0x1");
        assert!(!certifies_flag(b, m, "cABS", Some(1)));
        // A value move on the owner is no evidence.
        let (b, m) = ("FADD R10, R10, 0x1", "FADD R10, R12, 0x1");
        assert!(!certifies_flag(b, m, "cNEG", Some(1)));
        assert!(!certifies_flag(b, m, "cABS", Some(1)));
        // A postmod flag certifies on exactly its postmod,
        let (b, m) = ("LDG.E R4, [R2]", "LDG.E R4, [R2.64]");
        assert_eq!(certify_flag(b, m, "64", Some(1)), CertifiedExact);
        // not on another postmod, owner or respelling.
        assert_eq!(certify_flag(b, m, "128", Some(1)), AbstainOrRefute);
        assert_eq!(certify_flag(b, m, "64", Some(0)), AbstainOrRefute);
        assert!(!certifies_flag(
            "LDG.E R4, [R2.64]",
            "LDG.E R4, [R2.128]",
            "64",
            Some(1)
        ));
        // cABS toggling under an existing cNEG.
        let (b, m) = ("FFMA R0, R2, -R4, R6", "FFMA R0, R2, -|R4|, R6");
        assert!(certifies_flag(b, m, "cABS", Some(2)));
        assert!(!certifies_flag(b, m, "cNEG", Some(2)));
        // cNEG on a float immediate.
        assert!(certifies_flag(
            "FADD R0, R2, 1.5",
            "FADD R0, R2, -1.5",
            "cNEG",
            Some(2)
        ));
        // `1.5` minus `.5` is a value; a "5" flag abstains.
        assert!(!certifies_flag("FADD R0, R2, 1", "FADD R0, R2, 1.5", "5", Some(2)));
        // cINV.
        assert!(certifies_flag("LOP3 R0, R2, R4", "LOP3 R0, R2, ~R4", "cINV", Some(2)));
        // Identity is neutral, not affirmative.
        assert_eq!(certify_flag("NOP", "NOP", "whatever", None), NeutralNoChange);
        assert_eq!(
            certify_flag("FADD R0, R2, R4", "FADD.FTZ R0, R2, R4", "FTZ", None),
            CertifiedExact
        );
    }

    #[test]
    fn sole_moved_operand_is_the_operand_plane_analogue_of_token_only() {
        // One operand, no token movement.
        assert_eq!(
            sole_moved_operand("FADD R10, R10, 0x1", "FADD R10, -R10, 0x1"),
            Some(1)
        );
        // Two moving operands are not one effect,
        assert_eq!(
            sole_moved_operand("FFMA R0, R2, R4, R6", "FFMA R0, -R2, -R4, R6"),
            None
        );
        // nor one that drags a head token along (BRA `???0` -> `U` with a PC-relative target),
        assert_eq!(
            sole_moved_operand("BRA.???0 P3, UP0, 0x10c0", "BRA.U P3, UP0, 0x10d0"),
            None
        );
        // nor a predicate move or a changed count.
        assert_eq!(sole_moved_operand("@P0 X R0", "@P2 X R0"), None);
        assert_eq!(sole_moved_operand("MOV R0, R2, 0xe", "MOV R0, R2"), None);
        // Nothing moved.
        assert_eq!(sole_moved_operand("FADD R0, R2", "FADD R0, R2"), None);
    }

    #[test]
    fn moved_operand_indices_reports_the_moving_slots() {
        assert_eq!(
            moved_operand_indices("FFMA R20, R29, R0, 1.0", "FFMA R20, -R29, R0, 2.0"),
            Some(vec![1, 3])
        );
        assert_eq!(
            moved_operand_indices("FADD R0, R2", "FADD R0, R2"),
            Some(vec![])
        );
        // Different counts are not comparable.
        assert_eq!(moved_operand_indices("MOV R0, R2, 0xe", "MOV R0, R2"), None);
    }

    #[test]
    fn skeleton_planes_are_separated() {
        let s = op_skeleton_parts("[R2.64]");
        assert_eq!(s.core, "[R]");
        assert_eq!(s.postmods, vec!["64".to_string()]);
        let s = op_skeleton_parts("c[0x0][0x8]");
        assert_eq!(s.core, "c[#][#]");
        assert!(s.postmods.is_empty());
        let s = op_skeleton_parts("-R4.reuse");
        assert_eq!(s.core, "R");
        assert_eq!(s.postmods, vec!["reuse".to_string()]);
        // `1.5` is one literal, not `1` + postmod `5`.
        let s = op_skeleton_parts("1.5");
        assert_eq!(s.core, "#");
        assert!(s.postmods.is_empty());
    }
}
