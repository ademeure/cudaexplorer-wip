//! Utilities over the parser's `LInst`/`LNode` tree: predicate normalisation,
//! atoms, token multisets and the structural and strict equality gates.

use serde_json::Value;
use std::borrow::Cow;

use crate::parser::{LInst, LNode, TokenBag};
use regen_core::decoder::{is_bf16, operand_renders};

use super::encode::{compatible, imm_raw};
use super::float::{float_eq, split_modifiers};
use super::windows::{mask_of, wins, wlen, wread};

#[cfg(test)]
mod tests;

/// `^@(!?)(U?P)(\d+)$` — returns (negated, is_up, number) on a full match.
pub fn match_pred(p: &str) -> Option<(bool, bool, u64)> {
    let rest = p.strip_prefix('@')?;
    let (neg, rest) = match rest.strip_prefix('!') {
        Some(r) => (true, r),
        None => (false, rest),
    };
    let (up, rest) = match rest.strip_prefix('U') {
        Some(r) => (true, r),
        None => (false, rest),
    };
    let rest = rest.strip_prefix('P')?;
    if rest.is_empty() || !rest.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let num: u64 = rest.parse().ok()?;
    Some((neg, up, num))
}

/// '@P7' (PT, unnegated) is the same as no predicate.
pub fn norm_pred(pred: &Option<String>) -> Option<String> {
    let p = match pred {
        Some(p) if !p.is_empty() => p.trim(),
        _ => return None,
    };
    if let Some((neg, _up, num)) = match_pred(p) {
        if !neg && num == 7 {
            return None;
        }
    }
    Some(p.to_string())
}

/// Flatten a parsed operand into leaf atoms, in textual order: the Reg,
/// IntIMM and FloatIMM leaves.
pub fn atoms<'a>(op: &'a LNode) -> Vec<&'a LNode> {
    let mut out = Vec::new();
    op.leaves(&mut out);
    out
}

/// Modifiers of any node; descriptor wrappers keep nvdisasm's `.A_KEEP`/`.A_REUSE`.
pub fn node_mods(n: &LNode) -> Cow<'_, [String]> {
    static EMPTY: [String; 0] = [];
    match n {
        LNode::Reg { mods, .. } | LNode::IntImm { mods, .. }
        | LNode::Addr { mods, .. } | LNode::ConstMem { mods, .. }
        | LNode::Desc { mods, .. } => Cow::Borrowed(mods),
        LNode::FloatImm { text } => Cow::Owned(split_modifiers(text).1),
        LNode::Tmem { .. } | LNode::Attr { .. } => Cow::Borrowed(&EMPTY),
    }
}

/// One level of sub-operands: ConstMem = [bank, addr], Desc = [bank] (+addr),
/// Tmem/Attr = [addr].
pub fn node_subs<'a>(n: &'a LNode) -> Vec<&'a LNode> {
    match n {
        LNode::Reg { .. } | LNode::IntImm { .. } | LNode::FloatImm { .. } => Vec::new(),
        LNode::Addr { subs, .. } => subs.iter().collect(),
        LNode::ConstMem { bank, addr, .. } => vec![bank.as_ref(), addr.as_ref()],
        LNode::Desc { bank, addr, .. } => {
            let mut v: Vec<&LNode> = vec![bank.as_ref()];
            if let Some(a) = addr {
                v.push(a.as_ref());
            }
            v
        }
        LNode::Tmem { addr } => vec![addr.as_ref()],
        LNode::Attr { addr } => vec![addr.as_ref()],
    }
}

/// Node type name, as used in the `unsupported atom` reason.
pub fn node_kind_name(n: &LNode) -> &'static str {
    n.kind_name()
}

/// `idesc` is a different type from `desc`/`gdesc`, which share one and differ
/// on the `g` flag (`struct_eq` checks it).
fn same_type(a: &LNode, b: &LNode) -> bool {
    a.kind() == b.kind()
}

/// Multiset of every dotted modifier token; dtype tokens count twice on purpose
/// (the full chain plus `dtype_modifiers`).
pub fn all_tokens(inst: &LInst) -> TokenBag {
    let mut c = TokenBag::from_items(&inst.mods);
    c.update(&inst.dtype_modifiers());
    fn rec(c: &mut TokenBag, n: &LNode) {
        c.update(&node_mods(n));
        for s in node_subs(n) {
            rec(c, s);
        }
    }
    for op in &inst.ops {
        rec(&mut c, op);
    }
    c
}

struct UnsignedImmCtx<'a> {
    ic: u128,
    variant: &'a Value,
}

fn explicit_unsigned_immediate(field: &Value) -> bool {
    matches!(
        field.get("kind").and_then(|value| value.as_str()),
        Some("I") | Some("II")
    ) && field.get("imm_signed").and_then(|value| value.as_bool()) == Some(false)
        // Conditional signedness is not unconditionally unsigned.
        && field.get("imm_signed_bit").is_none()
        && !wins(field).is_empty()
}

fn has_explicit_unsigned_immediate(variant: &Value) -> bool {
    variant
        .get("operands")
        .and_then(|value| value.as_array())
        .is_some_and(|fields| fields.iter().any(explicit_unsigned_immediate))
}

/// Bind each top-level operand to the schema slot the encoder consumed,
/// mirroring `try_variant`'s scan including `emit:never` holes. A global list of
/// unsigned fields would let an unsigned field authorize a signed operand.
fn operand_fields<'a>(variant: &'a Value, inst: &LInst) -> Vec<Option<&'a Value>> {
    let mut out = vec![None; inst.ops.len()];
    let mut ti = 0usize;
    if let Some(fields) = variant.get("operands").and_then(|value| value.as_array()) {
        for field in fields {
            if field.get("emit").and_then(|value| value.as_str()) == Some("never")
                && field.get("emit_force_when").is_none()
            {
                continue;
            }
            if ti < inst.ops.len() && compatible(field, &inst.ops[ti]) {
                out[ti] = Some(field);
                ti += 1;
            }
        }
    }
    out
}

fn mods_without_cneg(mods: &[String]) -> TokenBag {
    TokenBag::from_items(
        &mods
            .iter()
            .filter(|token| token.as_str() != "cNEG")
            .cloned()
            .collect::<Vec<_>>(),
    )
}

/// The two spellings of one raw value in an explicitly unsigned immediate field
/// (`0xffff` vs `-0x1` in 16 bits). The parser stores `-0x1` as 1 + `cNEG`, and a
/// full-width u64 can be a negative i64, so `cNEG` (not the sign) tells them apart.
fn unsigned_imm_alias(
    a: &LNode,
    b: &LNode,
    field: Option<&Value>,
    ctx: &UnsignedImmCtx<'_>,
) -> bool {
    let Some(field) = field.filter(|field| explicit_unsigned_immediate(field)) else {
        return false;
    };
    let (va, ma, vb, mb) = match (a, b) {
        (
            LNode::IntImm {
                value: va,
                mods: ma,
            },
            LNode::IntImm {
                value: vb,
                mods: mb,
            },
        ) => (*va, ma, *vb, mb),
        _ => return false,
    };
    let na = ma.iter().any(|token| token == "cNEG");
    let nb = mb.iter().any(|token| token == "cNEG");
    if na == nb {
        return false;
    }
    let (unsigned_value, signed_value) = if na {
        (vb as u64 as u128, va.wrapping_neg())
    } else {
        (va as u64 as u128, vb.wrapping_neg())
    };
    if signed_value >= 0 {
        return false;
    }

    let field_wins = wins(field);
    let width = wlen(&field_wins);
    if width == 0 || width > 64 || unsigned_value > mask_of(width) {
        return false;
    }
    let signed_min = -(1i128 << (width - 1));
    if (signed_value as i128) < signed_min {
        return false;
    }
    let actual = wread(ctx.ic, &field_wins);
    // `ctx.ic` is the final word, so a conditional `branch_target` bias is decidable.
    imm_raw(if na { vb } else { va }, field, width, ctx.ic) == Some(actual)
        && imm_raw(signed_value, field, width, ctx.ic) == Some(actual)
}

fn struct_eq_impl(
    a: &LNode,
    b: &LNode,
    strict: bool,
    unsigned: Option<&UnsignedImmCtx<'_>>,
    field: Option<&Value>,
    bf16: bool,
) -> bool {
    // One-way decimal alias: a request's bare decimal parses as FloatImm, the decode
    // of an integer slot is IntImm; equal iff the text is the same integer and no
    // mods. Never the mirror: `0x10` for a float slot means the bit pattern.
    if let (LNode::IntImm { value: va, mods: ma }, LNode::FloatImm { text: tb }) = (a, b) {
        if let Some(LNode::IntImm { value: vb, .. }) = crate::parser::parse_dec_imm(tb.trim()) {
            // The decode spells a negative as cNEG + magnitude; any other mod refuses.
            if !ma.iter().all(|m| m == "cNEG") {
                return false;
            }
            let ea = if ma.iter().any(|m| m == "cNEG") {
                va.wrapping_neg()
            } else {
                *va
            };
            return ea == vb;
        }
    }
    if !same_type(a, b) {
        return false;
    }
    if strict {
        let exact_mods =
            TokenBag::from_items(&node_mods(a)) == TokenBag::from_items(&node_mods(b));
        let alias_mods = matches!((a, b), (LNode::IntImm { .. }, LNode::IntImm { .. }))
            && unsigned.is_some_and(|ctx| unsigned_imm_alias(a, b, field, ctx))
            && mods_without_cneg(&node_mods(a)) == mods_without_cneg(&node_mods(b));
        if !exact_mods && !alias_mods {
            return false;
        }
    }
    match (a, b) {
        (
            LNode::Reg {
                reg_type: ra,
                ident: ia,
                opaque_raw: raw_a,
                ..
            },
            LNode::Reg {
                reg_type: rb,
                ident: ib,
                opaque_raw: raw_b,
                ..
            },
        ) => ra == rb && ia == ib && raw_a == raw_b,
        (
            LNode::IntImm {
                value: va,
                mods: ma,
            },
            LNode::IntImm {
                value: vb,
                mods: mb,
            },
        ) => {
            let exact = if strict {
                let na = (ma.iter().any(|m| m == "cNEG"), va);
                let nb = (mb.iter().any(|m| m == "cNEG"), vb);
                na == nb
            } else {
                va == vb
            };
            exact || unsigned.is_some_and(|ctx| unsigned_imm_alias(a, b, field, ctx))
        }
        (LNode::FloatImm { text: ta }, LNode::FloatImm { text: tb }) =>
            float_eq(split_modifiers(ta).0, split_modifiers(tb).0, bf16),
        _ => {
            let sa = node_subs(a);
            let sb = node_subs(b);
            if sa.len() != sb.len() {
                return false;
            }
            // desc/gdesc only; idesc has no `g`.
            if let (
                LNode::Desc {
                    g: ga,
                    idesc: false,
                    ..
                },
                LNode::Desc {
                    g: gb,
                    idesc: false,
                    ..
                },
            ) = (a, b)
            {
                if ga != gb {
                    return false;
                }
            }
            if let (LNode::ConstMem { cx: ca, .. }, LNode::ConstMem { cx: cb, .. }) = (a, b) {
                if ca != cb {
                    return false;
                }
            }
            // Nested schemas bind leaves by kind (with optional redirects), so this
            // relaxation stays limited to exactly bound top-level immediates.
            sa.iter()
                .zip(sb.iter())
                .all(|(x, y)| struct_eq_impl(x, y, strict, unsigned, None, bf16))
        }
    }
}

/// Operand-tree equality: non-strict ignores modifiers (repair fixes those),
/// strict compares them as multisets per node.
pub fn struct_eq(a: &LNode, b: &LNode, strict: bool) -> bool {
    struct_eq_impl(a, b, strict, None, None, false)
}

fn all_tokens_except_cneg(inst: &LInst) -> TokenBag {
    let mut tokens = all_tokens(inst);
    let count = tokens.get("cNEG");
    if count != 0 {
        tokens.add("cNEG", -count);
    }
    tokens
}

/// The head tokens `ambig` names, in chain order (`ambig` is sorted, so this is
/// O(chain); see `repair::ambiguous_head_tokens`).
fn ambiguous_chain<'a>(inst: &'a LInst, ambig: &[String]) -> Vec<&'a str> {
    inst.mods
        .iter()
        .filter(|m| ambig.binary_search_by(|p| p.as_str().cmp(m.as_str())).is_ok())
        .map(|m| m.as_str())
        .collect()
}

fn inst_eq_impl(
    a: &LInst,
    b: &LInst,
    strict: bool,
    unsigned: Option<&UnsignedImmCtx<'_>>,
    ambig: &[String],
    bf16: bool,
) -> bool {
    if a.base_name != b.base_name {
        return false;
    }
    if norm_pred(&a.predicate) != norm_pred(&b.predicate) {
        return false;
    }
    if a.ops.len() != b.ops.len() {
        return false;
    }
    let fields = unsigned.map(|ctx| operand_fields(ctx.variant, b));
    if !a
        .ops
        .iter()
        .zip(b.ops.iter())
        .enumerate()
        .all(|(i, (x, y))| {
            struct_eq_impl(
                x,
                y,
                strict,
                unsigned,
                fields
                    .as_ref()
                    .and_then(|fields| fields.get(i))
                    .copied()
                    .flatten(),
                bf16,
            )
        })
    {
        return false;
    }
    if strict {
        // Position-dependent dtype slots are ordered; other head tokens are a set.
        if a.dtype_modifiers() != b.dtype_modifiers() {
            return false;
        }
        // Tokens beyond the dtype registry can be positional too (shared vocabularies,
        // compound tables with both orders), so their relative order is compared.
        if !ambig.is_empty() && ambiguous_chain(a, ambig) != ambiguous_chain(b, ambig) {
            return false;
        }
        if unsigned.is_some() {
            if all_tokens_except_cneg(a) != all_tokens_except_cneg(b) {
                return false;
            }
        } else if all_tokens(a) != all_tokens(b) {
            // A cNEG-only difference is reachable only through the decimal alias; a Reg
            // pair like `-R4` vs `R4` already refused at the node level.
            if all_tokens_except_cneg(a) != all_tokens_except_cneg(b) {
                return false;
            }
        }
    }
    true
}

pub fn inst_eq(a: &LInst, b: &LInst, strict: bool) -> bool {
    inst_eq_impl(a, b, strict, None, &[], false)
}

/// Indices of `decoded` to drop so `input` is what is left, in order. Greedy and
/// shape-only; the caller re-checks strictly, so a misstep can only lose an
/// acceptance. `None` when `input` is not a subsequence.
pub fn align_elided(decoded: &[LNode], input: &[LNode]) -> Option<Vec<usize>> {
    let mut dropped = Vec::new();
    let mut i = 0usize;
    for (d, dn) in decoded.iter().enumerate() {
        if i < input.len() && struct_eq(dn, &input[i], false) {
            i += 1;
        } else {
            dropped.push(d);
        }
    }
    if i == input.len() {
        Some(dropped)
    } else {
        None
    }
}

/// An operand's register file (`R`, `UR`, `P`, ...), whatever prefix or suffix;
/// `None` for an immediate or composite.
fn reg_file(n: &LNode) -> Option<&str> {
    match n {
        LNode::Reg { reg_type, .. } => Some(reg_type),
        _ => None,
    }
}

/// A null register as parsed (`RZ`/`URZ`/`SRZ` -> 2^32-1, `PT`/`UPT` -> 7).
fn is_null_reg(n: &LNode) -> bool {
    match n {
        LNode::Reg { reg_type, ident, .. } => match reg_type.as_str() {
            "R" | "UR" | "SR" => ident == "4294967295",
            "P" | "UP" => ident == "7",
            _ => false,
        },
        _ => false,
    }
}

/// Written with `!` (a predicate; the parser keeps a cNOT mod).
fn negated(n: &LNode) -> bool {
    matches!(n, LNode::Reg { mods, .. } if mods.iter().any(|m| m == "cNOT"))
}

/// The slot can write `!`, i.e. has a `cNOT` flag.
fn takes_not(o: &Value) -> bool {
    o.get("flags").and_then(|f| f.as_array()).is_some_and(|fs| {
        fs.iter().any(|f| f.get("name").and_then(|n| n.as_str()) == Some("cNOT"))
    })
}

/// May the request have left out the decoded operands at `drop`? Each must be
/// a plain null register (`RZ`, `URZ`, `SRZ`, `PT`, `UPT`) no request operand
/// could have meant.
///
/// Plain and null: an unbound slot at its sentinel can also render a `???255`
/// placeholder (sm_103a `TLD.LZ`), and `STS RZ` once dropped the `[RZ]` address
/// the written RZ had become.
///
/// Unclaimed: the encoder binds each text operand to the earliest slot that
/// accepts it, so an omitted operand is unclaimed only where the request has no
/// operand left, its next one is of another file, or is a negated predicate
/// `bang_frees` lets pass. Otherwise `UIADD3.X UR59, UP0, !UPT` assembled with
/// UR59 moved to source A.
///
/// Negated: no destination takes `!`, so `VOTE.ANY R7, !P0` reads
/// `VOTE.ANY R7, PT, !P0`. It passes a null only when `bang_frees(file)` (no
/// rendering unbound slot of that file takes `!`; else `PLOP3.LUT P0, P2, !P1,
/// PT` put `!P1` in source B) and the request did not write that same null just
/// before (else `PLOP3.LUT P0, PT, !P1, PT` misplaced the PT).
///
/// Only `!`: with `-`, `~`, `|..|` freeing too, 163 of 669 census spellings
/// differed from the compiler word (`IMAD.X Rd, ~Rc, Pn` read with `URZ`); with
/// `!` alone all 210 matched.
pub fn elision_unclaimed(
    decoded: &[LNode],
    input: &[LNode],
    drop: &[usize],
    bang_frees: &dyn Fn(&str) -> bool,
) -> bool {
    let mut drop = drop.iter().copied().peekable();
    let mut next = 0usize; // the request operand the encoder binds next
    for (d, dn) in decoded.iter().enumerate() {
        if drop.next_if_eq(&d).is_none() {
            next += 1;
            continue;
        }
        let LNode::Reg { reg_type, mods, .. } = dn else {
            return false;
        };
        if !mods.is_empty() || !is_null_reg(dn) {
            return false;
        }
        let Some(n) = input.get(next) else {
            continue; // the request is exhausted
        };
        if reg_file(n) != Some(reg_type.as_str()) {
            continue;
        }
        let freed = negated(n)
            && bang_frees(reg_type)
            && !next
                .checked_sub(1)
                .and_then(|p| input.get(p))
                .is_some_and(|w| struct_eq(w, dn, false));
        if !freed {
            return false;
        }
    }
    true
}

/// Is the decode equal to the request once the operands the request omitted are
/// dropped? Hand-written SASS elides operands left at their sentinel (`IADD3 R4,
/// R2, R3, RZ` for `IADD3 R4, PT, PT, R2, R3, RZ`); corpora only hold the full
/// spelling, so refusing it went unseen while ten arches failed on it.
///
/// Generic and fail-closed:
///  1. `unbound` are the emitting slots that consumed no text;
///  2. each is a plain field at its all-ones sentinel in the final word (an
///     immediate defaults to 0, so an omitted immediate is never invented);
///  3. the missing operands are exactly those (`align_elided`);
///  4. each is a null no request operand could have meant (`elision_unclaimed`),
///     checked at the strict level only, which every acceptance passes;
///  5. with them dropped the decode equals the request at the caller's strictness.
///
/// The bytes and the returned `sass` stay the canonical full instruction.
pub fn elided_eq(
    v: &Value,
    unbound: &[usize],
    ic: u128,
    dinst: &LInst,
    inst: &LInst,
    strict: bool,
    ambig: &[String],
) -> bool {
    if unbound.is_empty() || dinst.ops.len() <= inst.ops.len() {
        return false;
    }
    let ops = match v.get("operands").and_then(|x| x.as_array()) {
        Some(a) => a,
        None => return false,
    };
    for &j in unbound {
        let o = match ops.get(j) {
            Some(o) => o,
            None => return false,
        };
        if o.get("sub_operands").is_some() {
            return false; // composite: elision is a sub-operand question
        }
        let w = wins(o);
        if w.is_empty() || wread(ic, &w) != mask_of(wlen(&w)) {
            return false;
        }
    }
    // A slot that does not render cannot be the null left out.
    let bang_frees = |file: &str| {
        !unbound.iter().any(|&j| {
            ops.get(j).is_some_and(|o| {
                o.get("kind").and_then(|k| k.as_str()) == Some(file)
                    && takes_not(o)
                    && operand_renders(v, ic, o)
            })
        })
    };
    match align_elided(&dinst.ops, &inst.ops) {
        // `<=`: an `emit: nonsentinel` slot at its sentinel is unbound but not rendered
        // (sm_75 ISETP has one); every dropped operand is still an unbound slot.
        Some(drop)
            if !drop.is_empty()
                && drop.len() <= unbound.len()
                && (!strict || elision_unclaimed(&dinst.ops, &inst.ops, &drop, &bang_frees)) =>
        {
            inst_eq_at_ic(&without_ops(dinst, &drop), inst, strict, v, ic, ambig)
        }
        _ => false,
    }
}

/// The null uniform-register addend: a `UR` sub-operand at its all-ones
/// sentinel (`URZ` -> `UR4294967295`). `URZ` adds zero, so a bracket
/// omitting it names the same address.
fn null_addend(n: &LNode) -> bool {
    const Z_IDENT: &str = "4294967295"; // URZ -> UR{2^32-1}
    matches!(n, LNode::Reg { reg_type, ident, mods, opaque_raw }
        if reg_type == "UR" && ident == Z_IDENT && mods.is_empty() && !opaque_raw)
}

/// The decoded bracket without the null addends the request omitted
/// (`[R2.64+URZ]` for `[R2.64]`). Greedy like `align_elided`; the caller
/// re-checks under full equality.
fn strip_addr(d: &LNode, want: &LNode) -> Option<LNode> {
    let (LNode::Addr { subs: ds, mods: dm }, LNode::Addr { subs: ws, .. }) = (d, want) else {
        return None;
    };
    if ds.len() <= ws.len() {
        return None;
    }
    let mut kept: Vec<LNode> = Vec::with_capacity(ds.len());
    let mut wi = 0usize;
    for s in ds {
        if wi < ws.len() && struct_eq(s, &ws[wi], false) {
            kept.push(s.clone());
            wi += 1;
        } else if !null_addend(s) {
            return None;
        }
    }
    if wi != ws.len() {
        return None;
    }
    Some(LNode::Addr {
        subs: kept,
        mods: dm.clone(),
    })
}

/// The decode with in-bracket null-addend elisions undone against the request;
/// whole-operand elisions pass through for `elided_eq`. `None` when nothing was
/// stripped or an unmatched operand is not strippable.
pub fn strip_null_sub_atoms(dinst: &LInst, inst: &LInst) -> Option<LInst> {
    let mut out = dinst.clone();
    out.ops = Vec::with_capacity(dinst.ops.len());
    let mut i = 0usize;
    let mut stripped_any = false;
    for d in &dinst.ops {
        if i < inst.ops.len() {
            if struct_eq(d, &inst.ops[i], false) {
                out.ops.push(d.clone());
                i += 1;
                continue;
            }
            if let Some(nd) = strip_addr(d, &inst.ops[i]) {
                out.ops.push(nd);
                stripped_any = true;
                i += 1;
                continue;
            }
        }
        // A whole-operand elision candidate: `elided_eq` still adjudicates it.
        out.ops.push(d.clone());
    }
    if !stripped_any || i != inst.ops.len() {
        return None;
    }
    Some(out)
}

/// Sub-operand elision: the request equals the decode once omitted bracket null
/// addends are dropped (`SYNCS.ARRIVE.TRANS64 RZ, [R2], R5` for `[R2+URZ]`).
/// Composes with `elided_eq`; callers run it after the elision pass, so text
/// that already assembles cannot change.
pub fn sub_elided(
    v: &Value,
    unbound: &[usize],
    ic: u128,
    dinst: &LInst,
    inst: &LInst,
    strict: bool,
    ambig: &[String],
) -> bool {
    let stripped = match strip_null_sub_atoms(dinst, inst) {
        Some(s) => s,
        None => return false,
    };
    if stripped.ops.len() == inst.ops.len() {
        inst_eq_at_ic(&stripped, inst, strict, v, ic, ambig)
    } else {
        elided_eq(v, unbound, ic, &stripped, inst, strict, ambig)
    }
}

/// `inst` without the operands at `drop` (ascending indices).
pub fn without_ops(inst: &LInst, drop: &[usize]) -> LInst {
    let mut out = inst.clone();
    out.ops = inst
        .ops
        .iter()
        .enumerate()
        .filter(|(i, _)| !drop.contains(i))
        .map(|(_, n)| n.clone())
        .collect();
    out
}

/// Canonical-decode equality, except that signed/unsigned spellings alias
/// through an explicit `imm_signed:false` field when both invert to its value in
/// `ic`, and a friendly 16-bit float beside a `0f<hex>` literal reads bf16 when
/// the decoder reads `ic` so. Otherwise [`inst_eq`].
pub fn inst_eq_at_ic(
    a: &LInst,
    b: &LInst,
    strict: bool,
    variant: &Value,
    ic: u128,
    ambig: &[String],
) -> bool {
    let bf16 = is_bf16(variant, ic);
    if !has_explicit_unsigned_immediate(variant) {
        return inst_eq_impl(a, b, strict, None, ambig, bf16);
    }
    inst_eq_impl(a, b, strict, Some(&UnsignedImmCtx { ic, variant }), ambig, bf16)
}

