//! PASS 6: the shared-window joint solve and its scan cache.

use super::*;

/// The candidate words of one PASS 6 family scan: (variant, family, word bits
/// outside the window, lossless mode, `order`). A candidate replaces every window
/// bit, so the outside bits fix every candidate's decode (36k decodes per
/// iteration on sm_90a F2FP before this).
pub(super) type JwWord = (usize, usize, u128, bool, usize);

/// A scan: its words plus the sub-elide mode and unbound slots.
pub(super) type JwKey = (JwWord, bool, Vec<usize>);

/// Per-candidate verdicts of a `JwWord`.
pub(super) const JW_UNSEEN: u8 = 0;

pub(super) const JW_FAIL: u8 = 1;

pub(super) const JW_TOKENS_PASS: u8 = 2;

/// Progress of one PASS 6 scan. A candidate skipped by the per-word filters
/// stays unjudged for a later ask, so every ask returns what an uncached scan
/// would: the first candidate passing filters and verdict.
#[derive(Default)]
pub(super) struct JwScan {
    pub(super) pos: usize,
    /// Visited candidates not known to fail: `(index, accepted)`.
    pub(super) live: Vec<(usize, bool)>,
}

/// PASS 6 candidate codes of one window family, canonical minimum first.
pub(super) fn jw_candidates(v: &Value, inst: &LInst, groups: &[&Value]) -> Vec<u128> {
    let mut cands: Vec<u128> = Vec::new();
    for g in groups {
        let Some(vals) = g.get("values").and_then(|x| x.as_object()) else {
            continue;
        };
        let head_group = v.get("modifier_groups").and_then(|x| x.as_array())
            .is_some_and(|gs| gs.iter().any(|h| std::ptr::eq(h, *g)));
        for (vs, tv) in vals {
            let Some(t) = tv.as_str() else { continue };
            // A faithful always-active head table cannot emit a token missing from the request.
            if head_group && g.get("faithful").and_then(|x| x.as_bool()) == Some(true)
                && g.get("emit_when").is_none()
                && t.split('.').filter(|p| !p.is_empty()).any(|p| !inst.mods.iter().any(|m| m == p)) {
                continue;
            }
            // The missing token may belong to a smaller operand table inside this window.
            if let Ok(code) = vs.parse::<i128>() {
                cands.push(code as u128);
            }
        }
    }
    cands.sort_unstable();
    cands.dedup();
    cands
}

/// Head groups PASS 6 may read to reject a word without decoding it, or `None`
/// when the head render is not provably parsed back token for token: a head
/// group's value parts land in the parsed head when the base name and every
/// head token are `[A-Za-z0-9_?.]`, and the part is not a reserved constant
/// (`jw_part_checkable`).
pub(super) fn jw_head_groups(v: &Value) -> Option<Vec<usize>> {
    let word = |t: &str, extra: &[u8]| {
        t.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || extra.contains(&c))
    };
    let head_tok = |t: &str| word(t, b"?.") && !t.contains("?PM");
    let base = v.get("base_name").and_then(|x| x.as_str())?;
    if base.is_empty() || !word(base, b"") {
        return None;
    }
    let strs = |key: &str, field: Option<&str>| -> bool {
        v.get(key).and_then(|x| x.as_array()).map_or(true, |a| {
            a.iter().all(|e| {
                let s = match field {
                    Some(f) => e.get(f),
                    None => Some(e),
                };
                s.map_or(true, |s| s.as_str().map_or(true, head_tok))
            })
        })
    };
    if !strs("constant_modifiers", None) || !strs("flags", Some("name"))
        || !strs("conditional_modifiers", Some("token"))
    {
        return None;
    }
    let groups = v.get("modifier_groups").and_then(|x| x.as_array())?;
    for g in groups {
        if let Some(vals) = g.get("values").and_then(|x| x.as_object()) {
            if !vals.values().all(|t| t.as_str().map_or(true, head_tok)) {
                return None;
            }
        }
    }
    Some(
        groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.get("value_attach").is_none() && g.get("attach").is_none())
            .map(|(i, _)| i)
            .collect(),
    )
}

/// Non-empty, not `cNEG` (the strict compare forgives it), not a reserved constant.
pub(super) fn jw_part_checkable(p: &str) -> bool {
    !p.is_empty() && p != "cNEG" && !p.contains("RZ") && !p.contains("PT") && !p.contains("QNAN")
}

/// The decoder's private `group_value` over pre-read windows; pinned to
/// `active_group_token` by `group_read_matches_active_group_token`.
pub(super) enum GroupRead {
    Bits(Vec<(u32, u32)>),
    Window(u32, u32),
}

impl GroupRead {
    pub(super) fn of(g: &Value) -> Self {
        if let Some(bits) = g.get("bits").and_then(|v| v.as_array()) {
            return GroupRead::Bits(
                bits.iter()
                    .filter_map(|w| w.as_array())
                    .map(|arr| {
                        (
                            arr.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                            arr.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                        )
                    })
                    .collect(),
            );
        }
        GroupRead::Window(
            g.get("start").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            g.get("len").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        )
    }

    pub(super) fn read(&self, ic: u128) -> u128 {
        fn bit_field(ic: u128, start: u32, length: u32) -> u128 {
            if length == 0 || start >= 128 {
                return 0;
            }
            let mask = if length >= 128 { u128::MAX } else { (1u128 << length) - 1 };
            (ic >> start) & mask
        }
        match self {
            GroupRead::Bits(ws) => {
                let mut v: u128 = 0;
                let mut consumed: u32 = 0;
                for &(st, ln) in ws {
                    if consumed < 128 {
                        v |= bit_field(ic, st, ln) << consumed;
                    }
                    consumed = consumed.saturating_add(ln);
                }
                v
            }
            GroupRead::Window(st, ln) => bit_field(ic, *st, *ln),
        }
    }
}

/// A faithful head group, indexed by code -> distinct-name id (only codes whose
/// key is `c.to_string()` and whose value is a string).
pub(super) struct JwHead {
    pub(super) gi: usize,
    pub(super) read: GroupRead,
    /// `active_group_token` must still confirm (its gate reads other bits).
    pub(super) gated: bool,
    pub(super) ids: ahash::AHashMap<u128, u32>,
    pub(super) names: Vec<String>,
}

pub(super) fn jw_head_index(v: &Value) -> Option<Vec<JwHead>> {
    let ix = jw_head_groups(v)?;
    let groups = v.get("modifier_groups").and_then(|x| x.as_array())?;
    let mut out = Vec::new();
    for (gi, g) in ix.iter().filter_map(|&i| groups.get(i).map(|g| (i, g))) {
        if g.get("faithful").and_then(|x| x.as_bool()) != Some(true) {
            continue;
        }
        let Some(vals) = g.get("values").and_then(|x| x.as_object()) else {
            continue;
        };
        let mut ids = ahash::AHashMap::with_capacity(vals.len());
        let mut names: Vec<String> = Vec::new();
        let mut name_id: ahash::AHashMap<&str, u32> = ahash::AHashMap::new();
        for (vs, tv) in vals {
            let (Some(name), Some(c)) = (tv.as_str(), canonical_code(vs)) else {
                continue;
            };
            let id = *name_id.entry(name).or_insert_with(|| {
                names.push(name.to_string());
                (names.len() - 1) as u32
            });
            ids.insert(c, id);
        }
        out.push(JwHead { gi, read: GroupRead::of(g), gated: g.get("emit_when").is_some(), ids, names });
    }
    Some(out)
}

/// Per head, per name: does it carry a checkable part the request lacks?
pub(super) fn jw_head_refusals(heads: &[JwHead], inst: &LInst) -> Vec<Vec<bool>> {
    heads
        .iter()
        .map(|h| {
            h.names
                .iter()
                .map(|name| {
                    name.split('.')
                        .any(|p| jw_part_checkable(p) && !inst.mods.iter().any(|m| m == p))
                })
                .collect()
        })
        .collect()
}

/// True when a faithful head group renders a part the request's head lacks.
/// Every acceptance predicate demands equal head-token counts except for
/// `cNEG`, so PASS 6 would refuse the word.
pub(super) fn jw_head_rejects(nic: u128, heads: &[(&Value, &JwHead, &Vec<bool>)]) -> bool {
    heads.iter().any(|(g, h, refuses)| {
        h.ids
            .get(&h.read.read(nic))
            .is_some_and(|&id| refuses[id as usize])
            && (!h.gated || active_group_token(g, nic).is_some())
    })
}

/// PASS 6 token half: the decode renders exactly the wanted tokens.
pub(super) fn jw_tokens_match(entry: &MemoDec, ctx: &RepairCtx<'_>, want: &TokenBag) -> bool {
    let Some((_, dtoks)) = &entry.parsed else {
        return false;
    };
    let got = dtoks.sub(&ctx.ct);
    let missing2 = want.sub(&got);
    let extra2 = got.sub(want);
    !(missing2.iter().any(|(_, c)| c > 0) || extra2.iter().any(|(_, c)| c > 0))
}

/// PASS 6 structural half: the strict compare, plain or with elided slots.
#[allow(clippy::too_many_arguments)]
pub(super) fn jw_structure_match(
    entry: &MemoDec,
    nic: u128,
    v: &Value,
    inst: &LInst,
    ctx: &RepairCtx<'_>,
    unbound: &[usize],
    sub_elide: bool,
) -> bool {
    let Some((dinst, _)) = &entry.parsed else {
        return false;
    };
    inst_eq_at_ic(dinst, inst, true, v, nic, &ctx.ambiguous_head)
        || elided_eq(v, unbound, nic, dinst, inst, true, &ctx.ambiguous_head)
        || (sub_elide && sub_elided(v, unbound, nic, dinst, inst, true, &ctx.ambiguous_head))
}

/// Debug check of `jw_head_rejects`: the full verdict refuses it too.
#[allow(clippy::too_many_arguments)]
pub(super) fn jw_refusal_holds(
    nic: u128,
    v: &Value,
    inst: &LInst,
    ctx: &RepairCtx<'_>,
    want: &TokenBag,
    unbound: &[usize],
    sub_elide: bool,
    lossless: bool,
    order: Option<&Value>,
) -> bool {
    let e = DecodeMemo::compute(v, nic, lossless, order);
    let ok = !(jw_tokens_match(&e, ctx, want)
        && jw_structure_match(&e, nic, v, inst, ctx, unbound, sub_elide));
    if !ok {
        eprintln!("PASS 6 head check refused an accepted word {nic:032x}: {}", e.dec);
    }
    ok
}

/// PASS 6: the shared-window joint solve. When a head joint group and an
/// operand group share one window (the target `F2FP_023E`), each writer clobbers
/// the other and the loop ping-pongs until the cap. Every value of every table
/// on the window is a candidate (minus faithful head values naming a token the
/// request lacks); accept the smallest code whose decode passes the loop's own
/// acceptance predicate. The minimum rebuilds all 11,425 failing the target rows
/// byte-equal. Armed only in the strictly-last pass.
#[allow(clippy::too_many_arguments)]
pub(super) fn joint_window_accept(
    ic: u128,
    v: &Value,
    inst: &LInst,
    ctx: &RepairCtx<'_>,
    order: Option<&Value>,
    want: &TokenBag,
    want_flag_mask: u128,
    unbound: &[usize],
    sub_elide: bool,
    lossless: bool,
    memo: &mut DecodeMemo,
) -> Option<u128> {
    // Uncapped: a prefix cap falsely refuses solvable texts. Bounded by the family
    // tables, one decode per code per outside word, on refused texts only.
    let vkey = v as *const Value as usize;
    let okey = order.map_or(0, |o| o as *const Value as usize);
    let stats = super::super::stats::on();
    let head_index: &[JwHead] =
        ctx.jw_heads.get_or_init(|| jw_head_index(v)).as_deref().unwrap_or(&[]);
    let refusals = memo
        .jw_heads
        .entry(vkey)
        .or_insert_with(|| std::rc::Rc::new(jw_head_refusals(head_index, inst)))
        .clone();
    let groups = v.get("modifier_groups").and_then(|x| x.as_array());
    let heads: Vec<(&Value, &JwHead, &Vec<bool>)> = head_index
        .iter()
        .zip(refusals.iter())
        .filter_map(|(h, r)| groups.and_then(|gs| gs.get(h.gi)).map(|g| (g, h, r)))
        .collect();
    let heads = heads.as_slice();
    for (fi, (wins, groups)) in ctx.jfam.iter().enumerate() {
        let cands = memo
            .jw_cands
            .entry((vkey, fi))
            .or_insert_with(|| {
                std::rc::Rc::new(
                    jw_candidates(v, inst, groups)
                        .into_iter()
                        .map(|k| (k, wwrite(0, wins, k)))
                        .collect(),
                )
            })
            .clone();
        // `wwrite(ic, wins, k) == outside | wwrite(0, wins, k)`.
        let outside = wwrite(ic, wins, 0);
        let word: JwWord = (vkey, fi, outside, lossless, okey);
        let key: JwKey = (word, sub_elide, unbound.to_vec());
        let skip = |nic: u128| nic == ic || (nic ^ ic) & ctx.hard_pin_mask != 0;
        if stats {
            super::super::stats::JW_ASKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let cached = memo.jw_scans.contains_key(&key)
            || (memo.jw_scans.len() < DecodeMemo::JW_CAP
                && (memo.jw_words.contains_key(&word)
                    || memo.jw_slots + cands.len() <= DecodeMemo::JW_SLOTS));
        if !cached {
            // Scan cache full: the plain walk, same answer.
            for (n, &(_, placed)) in cands.iter().enumerate() {
                if n % super::super::budget::EVERY == 0 && super::super::budget::expired() {
                    return None;
                }
                let nic = outside | placed | want_flag_mask;
                if skip(nic) {
                    continue;
                }
                if jw_head_rejects(nic, heads) {
                    debug_assert!(jw_refusal_holds(nic, v, inst, ctx, want, unbound, sub_elide, lossless, order));
                    continue;
                }
                let entry = memo.decode(v, nic, lossless, order);
                if jw_tokens_match(&entry, ctx, want)
                    && jw_structure_match(&entry, nic, v, inst, ctx, unbound, sub_elide)
                {
                    return Some(nic);
                }
            }
            continue;
        }
        let DecodeMemo { map, jw_words, jw_slots, jw_scans, .. } = &mut *memo;
        let toks = jw_words.entry(word).or_insert_with(|| {
            *jw_slots += cands.len();
            if stats {
                super::super::stats::JW_WORDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            vec![JW_UNSEEN; cands.len()]
        });
        let st = jw_scans.entry(key).or_default();
        // Token-half failures are not memoized: 36k of them would evict the decode
        // memo the repair loop relies on.
        let mut judge = |i: usize, nic: u128| -> bool {
            if toks[i] == JW_FAIL {
                return false;
            }
            if toks[i] == JW_UNSEEN && jw_head_rejects(nic, heads) {
                debug_assert!(jw_refusal_holds(nic, v, inst, ctx, want, unbound, sub_elide, lossless, order));
                if stats {
                    super::super::stats::JW_HEAD_REJECTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                toks[i] = JW_FAIL;
                return false;
            }
            let mk = DecodeMemo::key(v, nic, lossless, order);
            let entry = match map.get(&mk) {
                Some(e) => e.clone(),
                None => {
                    if stats {
                        super::super::stats::JW_DECODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    let e = std::rc::Rc::new(DecodeMemo::compute(v, nic, lossless, order));
                    if !jw_tokens_match(&e, ctx, want) {
                        toks[i] = JW_FAIL;
                        return false;
                    }
                    if map.len() < DecodeMemo::CAP {
                        map.insert(mk, e.clone());
                    }
                    e
                }
            };
            if toks[i] == JW_UNSEEN {
                if !jw_tokens_match(&entry, ctx, want) {
                    toks[i] = JW_FAIL;
                    return false;
                }
                toks[i] = JW_TOKENS_PASS;
            }
            jw_structure_match(&entry, nic, v, inst, ctx, unbound, sub_elide)
        };
        let mut j = 0;
        while j < st.live.len() {
            let (i, accepted) = st.live[j];
            let nic = outside | cands[i].1 | want_flag_mask;
            if skip(nic) {
                j += 1;
                continue;
            }
            if accepted {
                return Some(nic);
            }
            if judge(i, nic) {
                st.live[j].1 = true;
                return Some(nic);
            }
            st.live.remove(j);
        }
        while st.pos < cands.len() {
            // The visited state stays consistent: this candidate was not taken.
            if st.pos % super::super::budget::EVERY == 0 && super::super::budget::expired() {
                return None;
            }
            let i = st.pos;
            st.pos += 1;
            let nic = outside | cands[i].1 | want_flag_mask;
            if skip(nic) {
                st.live.push((i, false));
                continue;
            }
            if judge(i, nic) {
                st.live.push((i, true));
                return Some(nic);
            }
        }
    }
    None
}
