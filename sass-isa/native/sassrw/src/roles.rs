//! Native operand role mapper matching `sass_rw_roles.py`.

use crate::classify::{classify_inst, ClassifyStatus, RwResult, Tier};
use crate::format::SrwStore;
use crate::parse::{
    find_reg_matches, parse_inst, reg_id_in_domain, text_in_domain, RegId, RegKind, RegMatch,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeSet;

const ROLE_UNIT_MAX: u16 = 7;
const SPAN_ALL: u16 = 1 << 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RoleCtx {
    G = 0,
    A = 1,
    X = 2,
    P = 3,
    D = 4,
    Unknown = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestRole {
    pub dest_idx: i32,
    pub offset: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SrcRole {
    pub ctx: RoleCtx,
    pub slot: i32,
    pub offset: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RolesStatus {
    Ok = 0,
    NeedLearned = 1,
    Guessed = 2,
}

#[derive(Debug)]
pub struct RolesResult {
    pub status: RolesStatus,
    pub guessed_opc: String,
    pub dests: Vec<(RegId, DestRole)>,
    pub srcs: Vec<(RegId, SrcRole)>,
    pub all_srcs: Vec<(RegId, Vec<SrcRole>)>,
}

#[derive(Clone, Copy)]
struct OpToken {
    kind: RegKind,
    num: Option<u16>,
    dot64: bool,
    ctx: RoleCtx,
}

fn bracket_spans(op: &str) -> Vec<(usize, usize, RoleCtx)> {
    let mut spans = Vec::new();
    let mut depth = 0i32;
    let mut start: Option<usize> = None;
    for (i, ch) in op.char_indices() {
        if ch == '[' {
            if depth == 0 {
                start = Some(i);
            }
            depth += 1;
        } else if ch == ']' {
            depth -= 1;
            if depth == 0 {
                if let Some(s) = start {
                    let head = &op[..s];
                    let ctx = if head.ends_with("desc") || head.ends_with("gdesc") {
                        RoleCtx::X
                    } else {
                        RoleCtx::A
                    };
                    spans.push((s, i, ctx));
                    start = None;
                }
            }
        }
    }
    spans
}

fn operand_tokens(op: &str) -> Vec<OpToken> {
    let spans = bracket_spans(op);
    let mut matches: Vec<RegMatch> = Vec::new();
    find_reg_matches(op, &mut matches);
    let mut out = Vec::with_capacity(matches.len());
    for m in matches {
        let mut ctx = None;
        for &(s, e, c) in &spans {
            if s < m.start && m.start < e {
                ctx = Some(c);
                break;
            }
        }
        let c = ctx.unwrap_or_else(|| {
            if m.kind.is_pred() {
                RoleCtx::P
            } else {
                RoleCtx::D
            }
        });
        out.push(OpToken {
            kind: m.kind,
            num: m.num,
            dot64: m.dot64,
            ctx: c,
        });
    }
    out
}

fn free_block_step(
    ops: &[String],
    kind: RegKind,
    reads: &FxHashSet<RegId>,
    size: u16,
    step: u16,
) -> Option<u16> {
    let mut taken: Vec<u16> = Vec::new();
    let mut matches = Vec::new();
    for op in ops {
        find_reg_matches(op, &mut matches);
        for m in &matches {
            if m.kind == kind {
                if let Some(n) = m.num {
                    taken.push(n);
                }
            }
        }
    }
    for &r in reads {
        if r.kind() == kind {
            taken.push(r.num());
        }
    }
    let top: u16 = if kind == RegKind::R { 254 } else { 62 };
    let max_c = top.checked_sub(size)?.saturating_add(1);
    let mut c = 0u16;
    while c <= max_c {
        let hi = c + size;
        if !taken.iter().any(|&u| u >= c && u < hi) {
            return Some(c);
        }
        c = c.saturating_add(step);
    }
    None
}

fn operand_read_span(
    store: Option<&SrwStore>,
    trimmed: &str,
    guard_end: usize,
    opc: &str,
    ops: &[String],
    k: usize,
    j: usize,
    reads: &FxHashSet<RegId>,
    prefer_rule: bool,
    has_learned: bool,
    apply_forms: bool,
) -> Result<Option<u16>, ()> {
    let mut matches = Vec::new();
    find_reg_matches(&ops[k], &mut matches);
    let Some(m) = matches.get(j).copied() else {
        return Ok(None);
    };
    let kind = m.kind;
    let sizes: &[u16] = match kind {
        RegKind::R => &[136, 72, 16],
        RegKind::UR => &[24, 16, 12],
        _ => &[],
    };
    let mut picked = None;
    for &size in sizes {
        let fresh = free_block_step(ops, kind, reads, size, 8).or_else(|| {
            if kind == RegKind::UR && size < 16 {
                free_block_step(ops, kind, reads, size, 4)
            } else {
                None
            }
        });
        if let Some(fresh) = fresh {
            picked = Some((size, fresh));
            break;
        }
    }
    let Some((size, fresh)) = picked else {
        return Ok(None);
    };
    let op = &ops[k];
    let mut new_op = String::with_capacity(op.len() + 8);
    new_op.push_str(&op[..m.start]);
    new_op.push_str(kind.as_str());
    use std::fmt::Write;
    let _ = write!(new_op, "{fresh}");
    if m.dot64 {
        new_op.push_str(".64");
    }
    new_op.push_str(&op[m.end..]);

    let mut probe = String::with_capacity(trimmed.len() + 16);
    if guard_end > 0 {
        probe.push_str(&trimmed[..guard_end]);
    }
    probe.push_str(opc);
    probe.push(' ');
    for (idx, item) in ops.iter().enumerate() {
        if idx > 0 {
            probe.push_str(", ");
        }
        if idx == k {
            probe.push_str(&new_op);
        } else {
            probe.push_str(item);
        }
    }
    probe.push_str(" ;");

    let rw = classify_inst(store, &probe, prefer_rule, has_learned, apply_forms);
    // A misaligned spec is counted in LEARNED_MISALIGNED by Python's probe, so Python answers
    // the whole call, as it answers a classify that meets one.
    if rw.status == ClassifyStatus::NeedLearned || rw.misaligned_key.is_some() {
        return Err(());
    }
    if rw.tier == Tier::Guess {
        return Ok(None);
    }
    if !rw.reads.contains(&RegId::new(kind, fresh)) {
        return Ok(Some(0));
    }
    let mut w = 1u16;
    while w < size && rw.reads.contains(&RegId::new(kind, fresh + w)) {
        w += 1;
    }
    Ok(Some(if w >= size { SPAN_ALL } else { w }))
}

/// The dests, the sources and all sources come back sorted by register id, where Python's
/// dicts are in insertion order; the keys and values are equal, and no caller iterates them.
pub fn compute_operand_roles(
    store: Option<&SrwStore>,
    text: &str,
    rw_override: Option<(&FxHashSet<RegId>, &FxHashSet<RegId>)>,
    prefer_rule: bool,
    allow_guess: bool,
    has_learned: bool,
    apply_forms: bool,
    want_all_srcs: bool,
) -> RolesResult {
    let parsed = parse_inst(text);
    // Text outside the domain the port is proven on, or a passed-in register its ids cannot
    // hold, goes to Python (parse::text_in_domain, parse::reg_id_in_domain).
    let override_ok = match rw_override {
        Some((r, w)) => r.iter().chain(w.iter()).all(|&id| reg_id_in_domain(id)),
        None => true,
    };
    if !override_ok || !text_in_domain(text, &parsed) {
        return RolesResult {
            status: RolesStatus::NeedLearned,
            guessed_opc: String::new(),
            dests: Vec::new(),
            srcs: Vec::new(),
            all_srcs: Vec::new(),
        };
    }
    let owned_rw: Option<RwResult>;
    let (reads, writes): (&FxHashSet<RegId>, &FxHashSet<RegId>) = match rw_override {
        Some((r, w)) => (r, w),
        None => {
            let r = classify_inst(store, text, prefer_rule, has_learned, apply_forms);
            // A misaligned spec goes to Python, which counts it (LEARNED_MISALIGNED).
            if r.status == ClassifyStatus::NeedLearned || r.misaligned_key.is_some() {
                return RolesResult {
                    status: RolesStatus::NeedLearned,
                    guessed_opc: String::new(),
                    dests: Vec::new(),
                    srcs: Vec::new(),
                    all_srcs: Vec::new(),
                };
            }
            if r.tier == Tier::Guess && !allow_guess {
                return RolesResult {
                    status: RolesStatus::Guessed,
                    guessed_opc: parsed.opc.to_string(),
                    dests: Vec::new(),
                    srcs: Vec::new(),
                    all_srcs: Vec::new(),
                };
            }
            owned_rw = Some(r);
            match &owned_rw {
                Some(v) => (&v.reads, &v.writes),
                None => unreachable!(),
            }
        }
    };

    let mut dests_map: FxHashMap<RegId, DestRole> = FxHashMap::default();
    let mut srcs_map: FxHashMap<RegId, SrcRole> = FxHashMap::default();
    let mut every: FxHashMap<RegId, Vec<SrcRole>> = FxHashMap::default();

    if let Some(g) = parsed.guard {
        let gr = SrcRole {
            ctx: RoleCtx::G,
            slot: -1,
            offset: 0,
        };
        srcs_map.insert(g, gr);
        every.entry(g).or_insert_with(|| vec![gr]);
    }

    let optoks: Vec<Vec<OpToken>> = parsed.ops.iter().map(|op| operand_tokens(op)).collect();

    let mut nd = 0usize;
    let mut last_kind: Option<RegKind> = None;
    for (k, toks) in optoks.iter().enumerate() {
        if toks.is_empty()
            || toks
                .iter()
                .any(|t| matches!(t.ctx, RoleCtx::A | RoleCtx::X))
        {
            break;
        }
        let has_real = toks.iter().any(|t| t.num.is_some());
        let is_dest = if k == 0 {
            if has_real
                && toks
                    .iter()
                    .filter_map(|t| t.num.map(|n| RegId::new(t.kind, n)))
                    .any(|r| !writes.contains(&r))
            {
                false
            } else {
                true
            }
        } else if has_real {
            toks.iter()
                .filter_map(|t| t.num.map(|n| RegId::new(t.kind, n)))
                .all(|r| writes.contains(&r) && !reads.contains(&r))
        } else {
            let tok = &parsed.ops[k];
            tok == "PT"
                || (tok == "RZ" && matches!(last_kind, Some(RegKind::P | RegKind::UP)))
        };
        if !is_dest {
            break;
        }
        nd = k + 1;
        last_kind = Some(toks[0].kind);
        for t in toks {
            if let Some(n) = t.num {
                let r = RegId::new(t.kind, n);
                dests_map.entry(r).or_insert(DestRole {
                    dest_idx: k as i32,
                    offset: 0,
                });
            }
        }
    }

    for k in nd..optoks.len() {
        let slot = (k - nd) as i32;
        for t in &optoks[k] {
            if let Some(n) = t.num {
                let r = RegId::new(t.kind, n);
                let role = SrcRole {
                    ctx: t.ctx,
                    slot,
                    offset: 0,
                };
                srcs_map.entry(r).or_insert(role);
                let vec = every.entry(r).or_default();
                if !vec.contains(&role) {
                    vec.push(role);
                }
            }
        }
    }

    // Attach implicit writes
    let textual_dests: Vec<(RegId, DestRole)> = dests_map.iter().map(|(&r, &v)| (r, v)).collect();
    for &r in writes {
        if dests_map.contains_key(&r) {
            continue;
        }
        let kd = r.kind();
        let num = r.num();
        let mut best: Option<(u16, DestRole)> = None;
        for &(r0, v0) in &textual_dests {
            if r0.kind() != kd {
                continue;
            }
            let n0 = r0.num();
            if n0 < num && num - n0 <= ROLE_UNIT_MAX && best.is_none_or(|(bn, _)| n0 > bn) {
                best = Some((n0, v0));
            }
        }
        let role = match best {
            Some((n0, v0)) => DestRole {
                dest_idx: v0.dest_idx,
                offset: num - n0,
            },
            None => DestRole {
                dest_idx: -1,
                offset: 0,
            },
        };
        dests_map.insert(r, role);
    }

    // Attach implicit reads
    let textual_srcs: Vec<(RegId, SrcRole)> = srcs_map.iter().map(|(&r, &v)| (r, v)).collect();
    for &r in reads {
        if srcs_map.contains_key(&r) {
            continue;
        }
        let kd = r.kind();
        let num = r.num();
        let mut best: Option<(u16, SrcRole)> = None;
        for &(r0, v0) in &textual_srcs {
            if r0.kind() != kd {
                continue;
            }
            let n0 = r0.num();
            if n0 < num && num - n0 <= ROLE_UNIT_MAX && best.is_none_or(|(bn, _)| n0 > bn) {
                best = Some((n0, v0));
            }
        }
        let role = match best {
            Some((n0, v0)) => SrcRole {
                ctx: v0.ctx,
                slot: v0.slot,
                offset: num - n0,
            },
            None => SrcRole {
                ctx: RoleCtx::Unknown,
                slot: -1,
                offset: 0,
            },
        };
        srcs_map.insert(r, role);
    }

    let mut all_srcs_vec = Vec::new();
    if want_all_srcs {
        struct SrcTok {
            kind: RegKind,
            base: u16,
            ctx: RoleCtx,
            slot: i32,
            dot64: bool,
            k: usize,
            j: usize,
        }
        let mut toks = Vec::new();
        for k in nd..parsed.ops.len() {
            for (j, t) in optoks[k].iter().enumerate() {
                if let Some(base) = t.num {
                    if matches!(t.kind, RegKind::R | RegKind::UR) {
                        toks.push(SrcTok {
                            kind: t.kind,
                            base,
                            ctx: t.ctx,
                            slot: (k - nd) as i32,
                            dot64: t.dot64,
                            k,
                            j,
                        });
                    }
                }
            }
        }
        let mut out_map = every;
        let mut spans: FxHashMap<(usize, usize), Option<u16>> = FxHashMap::default();
        let sorted_reads: BTreeSet<RegId> = reads
            .iter()
            .copied()
            .filter(|r| matches!(r.kind(), RegKind::R | RegKind::UR))
            .collect();
        for r in sorted_reads {
            let kind = r.kind();
            let num = r.num();
            for st in &toks {
                if st.kind != kind || num <= st.base {
                    continue;
                }
                let off = num - st.base;
                let reach = if st.dot64 {
                    off == 1
                } else if !reads.contains(&RegId::new(kind, st.base + 1)) {
                    false
                } else {
                    let w_opt = if let Some(&cached) = spans.get(&(st.k, st.j)) {
                        cached
                    } else {
                        let res = operand_read_span(
                            store,
                            parsed.trimmed,
                            parsed.guard_end,
                            parsed.opc,
                            &parsed.ops,
                            st.k,
                            st.j,
                            reads,
                            prefer_rule,
                            has_learned,
                            apply_forms,
                        );
                        match res {
                            Ok(v) => {
                                spans.insert((st.k, st.j), v);
                                v
                            }
                            Err(()) => {
                                return RolesResult {
                                    status: RolesStatus::NeedLearned,
                                    guessed_opc: String::new(),
                                    dests: Vec::new(),
                                    srcs: Vec::new(),
                                    all_srcs: Vec::new(),
                                };
                            }
                        }
                    };
                    match w_opt {
                        None => true,
                        Some(w) => off < w,
                    }
                };
                if reach {
                    let p = SrcRole {
                        ctx: st.ctx,
                        slot: st.slot,
                        offset: off,
                    };
                    let vec = out_map.entry(r).or_default();
                    if !vec.contains(&p) {
                        vec.push(p);
                    }
                }
            }
        }
        for (&r, &first) in &srcs_map {
            out_map.entry(r).or_insert_with(|| vec![first]);
        }
        all_srcs_vec = out_map.into_iter().collect();
        all_srcs_vec.sort_unstable_by_key(|(r, _)| *r);
    }

    let mut dests: Vec<(RegId, DestRole)> = dests_map.into_iter().collect();
    dests.sort_unstable_by_key(|(r, _)| *r);
    let mut srcs: Vec<(RegId, SrcRole)> = srcs_map.into_iter().collect();
    srcs.sort_unstable_by_key(|(r, _)| *r);

    RolesResult {
        status: RolesStatus::Ok,
        guessed_opc: String::new(),
        dests,
        srcs,
        all_srcs: all_srcs_vec,
    }
}
