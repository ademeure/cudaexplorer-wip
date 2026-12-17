// Copyright (c) 2026 Aroun Demeure
//! Pair readiness, raw_ready (full dict and zero-alloc fast path), guard/predicate/upredicate,
//! and warp-MMA input readiness.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::json::{Map, MarshalWriter, Value};
use crate::law::{
    PreloadedDocs, contract_fields, field_val, form_match, forms_cap, guard_read_cached, law_refusal, num_cmp,
    num_of, producer_pairs, producer_status, prov_of, resolve_cached, resolve_with_docs, scan_kv,
    upred_result_from_e, weaker_status,
};
use crate::roles::{
    erase_reg_numbers, has_r_num_word, has_r_opnd, is_fixed_read_unit, is_fixed_unit,
    is_harmless_mod, is_measured_status, is_mma_root, is_upred_root, is_wide_mod, lsu_slot,
    mma_alias_slots, mma_regs, reg_kind, st_rank, PAIR_TABLES, SALIENT,
};
use crate::store::{
    CachedRawReady, LawDoc, RACY_NS_DEFAULT, RwWidthsDoc, StoreError, TimingStore, make_raw_key,
};

#[inline]
fn resolve_doc_or_cached(
    store: &mut TimingStore,
    docs: Option<&PreloadedDocs>,
    law_path: &str,
    base: &str,
    arch: &str,
    mnemonic: &str,
    text: Option<&str>,
) -> Result<(Arc<Value>, Arc<Vec<u8>>, Option<String>), StoreError> {
    if let Some(d) = docs {
        resolve_with_docs(store, d, mnemonic, text)
    } else {
        resolve_cached(store, law_path, base, arch, mnemonic, text, RACY_NS_DEFAULT)
    }
}

// Keep RACY_NS_DEFAULT single-sourced from store.rs.
#[inline]
pub fn pair_key(mnemonic: &str, keep: &[&str]) -> String {
    let mut parts = mnemonic.split('.');
    let root = parts.next().unwrap_or("");
    if keep.is_empty() {
        return root.to_owned();
    }
    let ks: HashSet<&str> = keep.iter().copied().collect();
    let mut out = String::from(root);
    for m in parts {
        if ks.contains(m) {
            out.push('.');
            out.push_str(m);
        }
    }
    out
}

fn spelled(mn: &str, measured: &[&str], extra: &[&str]) -> bool {
    if measured.is_empty() {
        return true;
    }
    let mut parts = mn.split('.');
    let root = parts.next().unwrap_or("");
    let mine: HashSet<&str> = parts
        .filter(|m| !is_harmless_mod(m) && !extra.contains(m))
        .collect();
    measured.iter().any(|&m| {
        let mut mp = m.split('.');
        if mp.next() != Some(root) {
            return false;
        }
        let their: HashSet<&str> = mp
            .filter(|x| !is_harmless_mod(x) && !extra.contains(x))
            .collect();
        their == mine
    })
}

fn is_form_of(form: &str, root: &str, mods: &[&str]) -> bool {
    form_match(form, root, mods)
}

#[inline]
fn fval(f: Option<&Value>) -> Option<i64> {
    match f?.get("value")? {
        Value::Int(i) => Some(*i),
        _ => None,
    }
}

#[inline]
fn units_of(r: &Value) -> Vec<String> {
    if let Some(tu) = r.get("timing_units").and_then(Value::as_array) {
        return tu
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
    }
    if let Some(u) = r
        .get("units")
        .and_then(|v| v.get("value"))
        .and_then(Value::as_array)
    {
        return u
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
    }
    Vec::new()
}

fn read_domain(e: &Value, root: &str, unit: Option<&str>) -> &'static str {
    if unit == Some("uniform") {
        return "uniform";
    }
    let dm = e.get("domains");
    let in_list = |k: &str| -> bool {
        dm.and_then(|d| d.get(k))
            .and_then(Value::as_array)
            .map_or(false, |a| a.iter().any(|x| x.as_str() == Some(root)))
    };
    if in_list("class_b") || in_list("fma") {
        return "fma";
    }
    if in_list("alu") || unit == Some("alu") {
        return "alu";
    }
    if matches!(unit, Some("fma" | "fmaheavy")) {
        "fma"
    } else {
        "none"
    }
}

fn ready_field(
    value: Option<i64>,
    status: Option<&str>,
    rule: &str,
    reason: Option<&str>,
    prov: Option<&Map>,
    route_unmeasured: bool,
) -> Option<Value> {
    let v = value?;
    if v < 0 {
        return None;
    }
    let mut p = prov.cloned().unwrap_or_else(Map::new);
    p.insert(
        "status".to_owned(),
        Value::Str(status.unwrap_or("unknown").to_owned()),
    );
    let mut out = field_val(Value::Int(v), "cy", &p);
    if let Value::Object(ref mut om) = out {
        om.insert("rule".to_owned(), Value::Str(rule.to_owned()));
        om.insert(
            "reason".to_owned(),
            reason
                .map(|r| Value::Str(r.to_owned()))
                .unwrap_or(Value::Null),
        );
        om.insert(
            "route_unmeasured".to_owned(),
            Value::Bool(route_unmeasured),
        );
    }
    Some(out)
}

#[derive(Clone)]
struct PairCand<'a> {
    val: f64,
    raw_val: &'a Value,
    raw_owned: Option<Value>,
    status: String,
    table: String,
    key: String,
    entry: &'a Value,
}

impl<'a> PairCand<'a> {
    fn raw_value(&self) -> Value {
        self.raw_owned
            .as_ref()
            .unwrap_or(self.raw_val)
            .clone()
    }
}

fn pair_candidates<'a>(
    fw: &'a Value,
    pm: &str,
    cm: &str,
    croot: &str,
    kind: &str,
    off_p: usize,
    role: (&str, usize, usize),
    ur_with_r: bool,
) -> Vec<PairCand<'a>> {
    let (ctx, slot, off_c) = role;
    let mut out = Vec::new();
    for &name in PAIR_TABLES {
        let Some(tb) = fw.get(name).filter(|v| matches!(v, Value::Object(_))) else {
            continue;
        };
        let kd = tb.get("_key");
        let pmods: Vec<&str> = kd
            .and_then(|k| k.get("producer_mods"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let cmods: Vec<&str> = kd
            .and_then(|k| k.get("consumer_mods"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let p_key = pair_key(pm, &pmods);
        let c_key = pair_key(cm, &cmods);
        let mut ur_hi = false;
        let (key_opt, rs_opt): (Option<String>, Option<String>) = if name == "lsu_pairs" {
            let mut sl = lsu_slot(ctx, slot, off_c, kind, ur_with_r, croot);
            if sl.as_deref() == Some("address_ur_hi") {
                let probe = format!("{p_key}|{c_key}|address_ur_hi");
                if !matches!(tb.get(&probe), Some(Value::Object(_))) {
                    sl = Some("address".to_owned());
                    ur_hi = true;
                }
            }
            (sl.map(|s| format!("{p_key}|{c_key}|{s}")), None)
        } else {
            if kind != "R" {
                continue;
            }
            let key = if name == "half_pairs" {
                let wmods: Vec<&str> = kd
                    .and_then(|k| k.get("wide_mods"))
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let wide_p = off_p == 1
                    || p_key.split('.').skip(1).any(|m| wmods.contains(&m));
                format!(
                    "{p_key}|{c_key}|h{}",
                    if wide_p { off_p } else { off_c }
                )
            } else {
                format!("{p_key}|{c_key}")
            };
            (Some(key), Some(format!("{ctx}{slot}h{off_c}")))
        };
        let Some(key) = key_opt else { continue };
        let Some(e) = tb.get(&key).filter(|v| matches!(v, Value::Object(_))) else {
            continue;
        };
        let Some(ev) = e.get("value").filter(|v| matches!(v, Value::Int(_) | Value::Float(_))) else {
            continue;
        };
        if let Some(ref rs) = rs_opt {
            let has_role = e
                .get("roles")
                .and_then(Value::as_array)
                .map_or(false, |a| a.iter().any(|x| x.as_str() == Some(rs.as_str())));
            if !has_role {
                continue;
            }
        }
        if name == "class_b_pairs" {
            if let Some(pd) = e.get("pdest").and_then(Value::as_array) {
                if !pd.is_empty() {
                    let want = format!("d0h{off_p}");
                    if !pd.iter().any(|x| x.as_str() == Some(&want)) {
                        continue;
                    }
                }
            }
        }
        let tb_prov_st = prov_of(Some(tb), None)
            .get("status")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut raw_val = ev;
        let mut val_f = ev.as_num_f64().unwrap_or(0.0);
        let mut st = e
            .get("status")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or(tb_prov_st)
            .unwrap_or_else(|| "unknown".to_owned());
        if let Some(ref rs) = rs_opt {
            if let Some(br) = e
                .get("by_role")
                .and_then(|b| b.get(rs))
                .and_then(Value::as_object)
            {
                if let Some(bv) = br
                    .get("value")
                    .filter(|v| matches!(v, Value::Int(_) | Value::Float(_)))
                {
                    raw_val = bv;
                    val_f = bv.as_num_f64().unwrap_or(val_f);
                    if let Some(bst) = br.get("status").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        st = bst.to_owned();
                    }
                }
            }
        }
        let sp = e.get("spellings");
        let p_sp: Vec<&str> = sp
            .and_then(|s| s.get("producer"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let c_sp: Vec<&str> = sp
            .and_then(|s| s.get("consumer"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if !spelled(pm, &p_sp, &[]) || !spelled(cm, &c_sp, &[]) || ur_hi {
            st = "inferred".to_owned();
        }
        out.push(PairCand {
            val: val_f,
            raw_val,
            raw_owned: None,
            status: st,
            table: name.to_owned(),
            key,
            entry: e,
        });
    }
    out
}

fn dmma_candidate<'a>(
    fw: &'a Value,
    pm: &str,
    cm: &str,
    kind: &str,
    role: (&str, usize, usize),
) -> Option<PairCand<'a>> {
    let dm = fw.get("to_dmma").filter(|v| matches!(v, Value::Object(_)))?;
    let (ctx, slot, off) = role;
    if cm.split('.').next() != Some("DMMA") || kind != "R" || ctx != "D" || slot > 2 {
        return None;
    }
    let src_key = format!("{}{}", ["A", "B", "C"][slot], off);
    let v = dm
        .get("per_source")
        .and_then(|ps| ps.get(&src_key))
        .filter(|x| matches!(x, Value::Int(_) | Value::Float(_)))?;
    let mut parts = pm.split('.');
    let pr = parts.next().unwrap_or("");
    let pmods: Vec<&str> = parts.collect();
    let p_sal = pair_key(pm, SALIENT);
    let ok = dm
        .get("producers")
        .and_then(Value::as_array)
        .map_or(false, |arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|f| form_match(f, pr, &pmods) && pair_key(f, SALIENT) == p_sal)
        });
    if !ok {
        return None;
    }
    Some(PairCand {
        val: v.as_num_f64()?,
        raw_val: v,
        raw_owned: None,
        status: dm
            .get("status")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown")
            .to_owned(),
        table: "to_dmma".to_owned(),
        key: src_key,
        entry: dm,
    })
}

fn umov_candidate<'a>(
    e: &'a Value,
    pm: &str,
    cm: &str,
    kind: &str,
    off_p: Option<usize>,
    prod_r: &Value,
) -> Option<PairCand<'a>> {
    let un = e.get("units").and_then(|u| u.get("uniform"));
    let tu = un?.get("to_umov").filter(|v| matches!(v, Value::Object(_)))?;
    let tu_v = tu.get("value").and_then(Value::as_i64)?;
    if kind != "UR" {
        return None;
    }
    let mut cp = cm.split('.');
    let croot = cp.next().unwrap_or("");
    let cmods: Vec<&str> = cp.collect();
    let mut pp = pm.split('.');
    let proot = pp.next().unwrap_or("");
    let pmods: Vec<&str> = pp.collect();
    let cons: Vec<&str> = tu
        .get("consumers")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let hit: Vec<&str> = cons
        .iter()
        .copied()
        .filter(|c| form_match(c, croot, &cmods))
        .collect();
    if hit.is_empty() {
        return None;
    }
    let fo = e
        .get("fixed_overrides")
        .and_then(|f| f.get("values"))
        .and_then(Value::as_object);
    if is_upred_root(proot) || scan_kv(fo, pm).1.is_some() {
        return None;
    }
    if !prod_r.get("fixed").map_or(false, Value::truthy)
        || prod_r
            .get("pipe")
            .and_then(|p| p.get("value"))
            .and_then(Value::as_str)
            != Some("uniform")
    {
        return None;
    }
    let mut st = prov_of(un, Some(tu))
        .get("status")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown")
        .to_owned();
    let (cap, form) = forms_cap(tu.get("producers"), proot, &pmods);
    if let Some(ref c) = cap {
        st = weaker_status(Some(&st), Some(c))
            .unwrap_or("unknown")
            .to_owned();
    }
    if let Some(ref fm) = form {
        if let Some(words) = tu
            .get("timed_words")
            .and_then(|tw| tw.get(fm))
            .and_then(Value::as_array)
        {
            let has_off = off_p.map_or(false, |op| {
                words.iter().any(|w| w.as_i64() == Some(op as i64))
            });
            if !has_off {
                st = "inferred".to_owned();
            }
        }
    }
    if !spelled(cm, &cons, &[]) {
        st = "inferred".to_owned();
    }
    let mut v = tu_v;
    if let Some(rs) = fval(prod_r.get("raw_same")) {
        if rs > v {
            v = rs;
            st = "inferred".to_owned();
        }
    }
    let best_hit = hit.into_iter().max_by_key(|s| s.len()).unwrap();
    Some(PairCand {
        val: v as f64,
        raw_val: &Value::Null,
        raw_owned: Some(Value::Int(v)),
        status: st,
        table: "to_umov".to_owned(),
        key: best_hit.to_owned(),
        entry: tu,
    })
}

fn vector_result(
    store: &mut TimingStore,
    docs: Option<&PreloadedDocs>,
    law_path: &str,
    base: &str,
    arch: &str,
    e: &Value,
    pm: &str,
) -> Result<bool, StoreError> {
    let mut parts = pm.split('.');
    let root = parts.next().unwrap_or("");
    let mods: Vec<&str> = parts.collect();
    if is_mma_root(root)
        || root == "DMMA"
        || mods
            .iter()
            .any(|m| is_wide_mod(m) || matches!(*m, "WIDE" | "HI"))
    {
        return Ok(false);
    }
    let (p_r, _, _) = resolve_doc_or_cached(store, docs, law_path, base, arch, pm, None)?;
    let units = units_of(&p_r);
    if !p_r.get("fixed").map_or(false, Value::truthy)
        || units.is_empty()
        || !units
            .iter()
            .all(|u| matches!(u.as_str(), "alu" | "fma" | "fmaheavy"))
    {
        return Ok(false);
    }
    let fw = e.get("forward");
    for (k, law_k) in [("raw_same", "same"), ("raw_cross", "cross")] {
        let f = p_r.get(k);
        let want_v = fw.and_then(|x| x.get(law_k));
        let want = match want_v {
            Some(Value::Object(_)) => fval(want_v),
            Some(Value::Int(i)) => Some(*i),
            _ => None,
        };
        let fst = f.and_then(|x| x.get("status")).and_then(Value::as_str);
        if !fst.map_or(false, is_measured_status) || fval(f).is_none() || fval(f) != want {
            return Ok(false);
        }
    }
    Ok(true)
}

fn mma_in_candidate<'a>(
    store: &mut TimingStore,
    docs: Option<&PreloadedDocs>,
    law_path: &str,
    base: &str,
    arch: &str,
    e: &'a Value,
    pm: &str,
    cm: &str,
    kind: &str,
    role: (&str, usize, usize),
) -> Result<Option<PairCand<'a>>, StoreError> {
    let Some(ri) = e
        .get("units")
        .and_then(|u| u.get("tensor"))
        .and_then(|t| t.get("raw_in"))
        .filter(|v| matches!(v, Value::Object(_)))
    else {
        return Ok(None);
    };
    let (ctx, slot, off) = role;
    let cp: Vec<&str> = cm.split('.').collect();
    if !is_mma_root(cp[0]) || kind != "R" || ctx != "D" {
        return Ok(None);
    }
    let pp: Vec<&str> = pm.split('.').collect();
    if is_mma_root(pp[0]) || pp[0] == "DMMA" {
        return Ok(None);
    }
    let (prod_r, _, _) = resolve_doc_or_cached(store, docs, law_path, base, arch, pm, None)?;
    let unit = prod_r
        .get("pipe")
        .and_then(|p| p.get("value"))
        .and_then(Value::as_str);
    if !unit.map_or(false, is_fixed_unit) || unit == Some("uniform") {
        return Ok(None);
    }
    let mut rn = if slot <= 2 {
        Some(format!("{}{}", ["A", "B", "C"][slot], off))
    } else {
        None
    };
    let mut key_opt: Option<String> = match slot {
        0 => Some(if off == 0 { "A0" } else { "A_rest" }.to_owned()),
        1 => Some(if off == 3 { "B3" } else { "B" }.to_owned()),
        2 => Some(if off == 0 { "C0" } else { "C_rest" }.to_owned()),
        _ => None,
    };
    let sf = cp[1..].contains(&"SF");
    let sp = cp[1..].contains(&"SP");
    if key_opt.is_none() && slot == 3 {
        key_opt = if sf && sp {
            Some(if off == 1 { "SA" } else { "E" }.to_owned())
        } else if sp {
            Some("E".to_owned())
        } else if sf {
            Some("SA".to_owned())
        } else {
            None
        };
    }
    if key_opt.is_none() && slot == 4 && sf {
        key_opt = Some("SB".to_owned());
    }
    if let Some(ref k) = key_opt {
        if matches!(k.as_str(), "E" | "SA" | "SB") {
            rn = Some(format!("{k}0"));
        }
    }
    if let Some(ref rns) = rn {
        if matches!(ri.get(rns), Some(Value::Object(_))) {
            key_opt = Some(rns.clone());
        }
    }
    let e_opt = key_opt.as_deref().and_then(|k| ri.get(k)).filter(|v| matches!(v, Value::Object(_)));
    let ev_opt = e_opt.and_then(|ev| ev.get("value")).filter(|v| matches!(v, Value::Int(_) | Value::Float(_)));
    if e_opt.is_none() || ev_opt.is_none() {
        if let Some(rv_val @ Value::Int(rv)) = ri.get("value") {
            return Ok(Some(PairCand {
                val: *rv as f64,
                raw_val: rv_val,
                raw_owned: None,
                status: "inferred".to_owned(),
                table: "raw_in".to_owned(),
                key: "value".to_owned(),
                entry: ri,
            }));
        }
        return Ok(None);
    }
    let key = key_opt.unwrap();
    let ent = e_opt.unwrap();
    let regs = ri.get("registers").and_then(Value::as_object);
    let timed: Vec<&str> = rn
        .as_deref()
        .and_then(|r| regs.and_then(|rm| rm.get(r)))
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let exact_fm = ri.get("form_match").and_then(Value::as_str) == Some("exact");
    let untimed = if exact_fm {
        !timed.contains(&cm)
    } else {
        !timed
            .iter()
            .any(|f| form_match(f, cp[0], &cp[1..]) && f.split('.').count() >= 2)
    };
    let is_wide_p = pp[1..]
        .iter()
        .any(|m| is_wide_mod(m) || matches!(*m, "WIDE" | "HI"));
    if regs.map_or(false, |rm| !rm.is_empty()) && untimed {
        let k0 = key.chars().next().unwrap();
        let mut grp_vals: Vec<i64> = Vec::new();
        if let Some(ri_m) = ri.as_object() {
            for (g, gv) in ri_m.iter() {
                if matches!(gv, Value::Object(_)) && g.starts_with(k0) {
                    let tail = &g[1..];
                    let ok = tail.is_empty()
                        || tail.as_bytes()[0].is_ascii_digit()
                        || tail == "_rest";
                    if ok {
                        grp_vals.push(gv.get("value").and_then(Value::as_i64).unwrap_or(0));
                    }
                }
            }
        }
        let mut v = if grp_vals.is_empty() {
            ent.get("value").and_then(Value::as_i64).unwrap_or(0)
        } else {
            grp_vals.into_iter().max().unwrap()
        };
        if is_wide_p {
            v = v.max(ri.get("value").and_then(Value::as_i64).unwrap_or(0));
        }
        let rc = fval(prod_r.get("raw_cross")).unwrap_or(0);
        v = v.max(rc);
        return Ok(Some(PairCand {
            val: v as f64,
            raw_val: &Value::Null,
            raw_owned: Some(Value::Int(v)),
            status: "inferred".to_owned(),
            table: "raw_in".to_owned(),
            key,
            entry: ent,
        }));
    }
    let mut prods: Vec<&str> = producers_or(Some(ent), ri)?
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if let Some(pbf) = ent
        .get("producers_by_form")
        .and_then(Value::as_object)
        .and_then(|m| m.get(cm))
        .and_then(Value::as_array)
    {
        prods = pbf.iter().filter_map(Value::as_str).collect();
    }
    let p_sal = pair_key(pm, SALIENT);
    let ok = prods
        .iter()
        .any(|f| form_match(f, pp[0], &pp[1..]) && pair_key(f, SALIENT) == p_sal);
    let ent_val = ev_opt.unwrap();
    if ok {
        return Ok(Some(PairCand {
            val: ent_val.as_num_f64().unwrap_or(0.0),
            raw_val: ent_val,
            raw_owned: None,
            status: ent
                .get("status")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("unknown")
                .to_owned(),
            table: "raw_in".to_owned(),
            key,
            entry: ent,
        }));
    }
    if ri.get("producer_class").and_then(Value::as_str) == Some("vector")
        && vector_result(store, docs, law_path, base, arch, e, pm)?
    {
        let st = if ent
            .get("status")
            .and_then(Value::as_str)
            .map_or(false, is_measured_status)
        {
            "measured"
        } else {
            "inferred"
        };
        return Ok(Some(PairCand {
            val: ent_val.as_num_f64().unwrap_or(0.0),
            raw_val: ent_val,
            raw_owned: None,
            status: st.to_owned(),
            table: "raw_in".to_owned(),
            key,
            entry: ent,
        }));
    }
    let rc = fval(prod_r.get("raw_cross")).unwrap_or(0);
    let mut v = ent_val.as_i64().unwrap_or(0).max(rc);
    if is_wide_p {
        v = v.max(ri.get("value").and_then(Value::as_i64).unwrap_or(0));
    }
    Ok(Some(PairCand {
        val: v as f64,
        raw_val: &Value::Null,
        raw_owned: Some(Value::Int(v)),
        status: "inferred".to_owned(),
        table: "raw_in".to_owned(),
        key,
        entry: ent,
    }))
}

/// Python's `own.get("producers") or table.get("producers") or ()`: an entry's own list unless it is unset, null or
/// empty, else the table's. One that is set but not a list of names refuses, since Python takes a string's
/// characters, and raises on a name that is not a string when it matches forms against it.
fn producers_or<'a>(own: Option<&'a Value>, table: &'a Value) -> Result<Option<&'a [Value]>, StoreError> {
    let set = |v: Option<&'a Value>| v.filter(|p| p.truthy());
    match set(own.and_then(|e| e.get("producers"))).or_else(|| set(table.get("producers"))) {
        None => Ok(None),
        Some(p) => p
            .as_array()
            .filter(|a| a.iter().all(|x| x.as_str().is_some()))
            .map(|a| Some(&a[..]))
            .ok_or_else(|| law_refusal("a producers that is not a list of names")),
    }
}

pub fn mma_in_cached(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    mnemonic: &str,
) -> Result<(Value, Option<String>), StoreError> {
    let (_, law_doc, _) = store.load_law(law_path, RACY_NS_DEFAULT)?;
    let empty_e = Value::Object(Map::new());
    let e = law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(arch))
        .unwrap_or(&empty_e);
    let Some(ri) = e
        .get("units")
        .and_then(|u| u.get("tensor"))
        .and_then(|t| t.get("raw_in"))
        .filter(|v| matches!(v, Value::Object(_)))
    else {
        return Ok((Value::Object(Map::new()), None));
    };
    let (_, rw_doc, _) = store.load_rw_widths(arch, base)?;
    let widths_map = rw_doc.as_ref().map(|d| &d.widths);
    let Some(regs) = mma_regs(mnemonic, widths_map) else {
        return Ok((Value::Object(Map::new()), None));
    };
    let mods: Vec<&str> = mnemonic.split('.').skip(1).collect();
    let sp = mods.contains(&"SP");
    let sf = mods.contains(&"SF");
    let mut pos: Vec<(String, (usize, usize))> = Vec::new();
    for i in 0..regs[0] {
        pos.push((format!("A{i}"), (0, i)));
    }
    for i in 0..regs[1] {
        pos.push((format!("B{i}"), (1, i)));
    }
    for i in 0..regs[2] {
        pos.push((format!("C{i}"), (2, i)));
    }
    if sp {
        pos.push(("E0".to_owned(), (3, 0)));
    }
    if sf {
        if sp {
            pos.push(("SA0".to_owned(), (3, 1)));
            pos.push(("SB0".to_owned(), (4, 0)));
        } else {
            pos.push(("SA0".to_owned(), (3, 0)));
            pos.push(("SB0".to_owned(), (4, 0)));
        }
    }
    let mut base_prov = Map::with_capacity(3);
    for k in ["status", "note", "source"] {
        if let Some(v) = ri.get(k) {
            if !v.is_null() {
                base_prov.insert(k.to_owned(), v.clone());
            }
        }
    }
    // (ri.get("producers") or ["IADD3"])[0]: a set list is never empty, and a first that is not a name refuses
    let prod = match producers_or(None, ri)? {
        None => "IADD3",
        Some(a) => a[0].as_str().ok_or_else(|| law_refusal("a raw_in producers whose first is not a name"))?,
    };
    let (_, _, donor) = resolve_cached(store, law_path, base, arch, prod, None, RACY_NS_DEFAULT)?;
    let mut positions = Map::with_capacity(pos.len());
    for (name, (slot, off)) in pos {
        let Some(c) = mma_in_candidate(
            store,
            None,
            law_path,
            base,
            arch,
            &e,
            prod,
            mnemonic,
            "R",
            ("D", slot, off),
        )?
        else {
            continue;
        };
        let p = if c.key != "value" {
            let mut em = c.entry.as_object().cloned().unwrap_or_else(Map::new);
            em.insert("status".to_owned(), Value::Str(c.status.clone()));
            num_of(&Value::Object(em), &base_prov)?.1
        } else {
            let mut bp = base_prov.clone();
            bp.insert("status".to_owned(), Value::Str(c.status.clone()));
            bp
        };
        let mut f = field_val(c.raw_value(), "cy", &p);
        let own = if c.key != "value" { Some(c.entry) } else { None };
        let f_prods = producers_or(own, ri)?.map(<[Value]>::to_vec).unwrap_or_default();
        let cf = contract_fields(&e, Some(&["units", "tensor", "raw_in", &c.key]));
        if let Value::Object(ref mut fm) = f {
            fm.insert("key".to_owned(), Value::Str(c.key));
            fm.insert("producers".to_owned(), Value::Array(f_prods));
            for (ck, cv) in cf.entries {
                fm.insert(ck, cv);
            }
        }
        positions.insert(name, f);
    }
    let mut out = Map::with_capacity(3);
    out.insert("positions".to_owned(), Value::Object(positions));
    out.insert(
        "producers".to_owned(),
        Value::Array(
            ri.get("producers")
                .and_then(Value::as_array)
                .map(|a| a.to_vec())
                .unwrap_or_default(),
        ),
    );
    out.insert(
        "note".to_owned(),
        Value::Str(
            "Issue distance, in cycles, from a fixed-latency write by one of each source's producers to this MMA reading it (units.tensor.raw_in). Another fixed-latency producer takes the larger of the value and its own cross-domain latency (inferred); a 64-bit / WIDE one also the table's largest value; a variable-latency producer waits on its barrier instead."
                .to_owned(),
        ),
    );
    Ok((Value::Object(out), donor))
}

fn pair_law_path<'a>(tname: &'a str, key: &'a str) -> Option<Vec<&'a str>> {
    match tname {
        "lsu_pairs" => Some(vec!["forward", "lsu_pairs", key]),
        "half_pairs" => Some(vec!["forward", "half_pairs", key]),
        "class_b_pairs" => Some(vec!["forward", "class_b_pairs", key]),
        "to_dmma" => Some(vec!["forward", "to_dmma", "per_source", key]),
        "raw_in" => Some(vec!["units", "tensor", "raw_in", key]),
        "to_umov" => Some(vec!["units", "uniform", "to_umov"]),
        _ => None,
    }
}

/// The largest of several positions' contracts, as resolve.py's _max_contract: the first of equal ones, which
/// Python's max() keeps. Two contracts libtiming does not order as Python does (one not a number) refuse.
fn max_contract(cs: &[Map]) -> Result<Map, StoreError> {
    fn contract(c: &Map) -> Option<&Value> {
        c.get("contract").filter(|v| !v.is_null())
    }
    let mut best: Option<&Map> = None;
    for c in cs.iter().filter(|c| !c.is_empty()) {
        let Some(v) = contract(c) else { continue };
        let larger = match best.and_then(contract) {
            None => true,
            Some(b) => num_cmp(v, b).ok_or_else(|| law_refusal("a contract value that is not a number"))? == Ordering::Greater,
        };
        if larger {
            best = Some(c);
        }
    }
    Ok(best.or_else(|| cs.iter().find(|c| !c.is_empty())).cloned().unwrap_or_else(Map::new))
}

#[derive(Clone)]
pub struct RoleItem {
    pub ctx: &'static str,
    pub slot: usize,
    pub off: usize,
    pub ur_with_r: bool,
    pub rslot: usize,
    pub aliases: Vec<(usize, usize)>,
}

fn build_forms_with_law(
    law_doc: &LawDoc,
    rw_doc: Option<&RwWidthsDoc>,
    arch: &str,
    prod_text: &str,
    cons_text: &str,
    reg: &str,
    prod_writes: &HashSet<String>,
    prod_reads: &HashSet<String>,
    cons_writes: &HashSet<String>,
    cons_reads: &HashSet<String>,
) -> (
    String,
    Option<usize>,
    usize,
    String,
    Vec<RoleItem>,
    Option<String>,
) {
    let p_roles = crate::roles::operand_roles(prod_text, prod_writes, prod_reads);
    let c_roles = crate::roles::operand_roles(cons_text, cons_writes, cons_reads);
    let off_p = crate::roles::dest_offset(&p_roles, reg, prod_writes.is_empty());
    let nd = p_roles.dests.len();
    let cmn = c_roles.mnemonic.clone();
    let mut roles_out = Vec::new();

    if !cmn.is_empty() {
        let ri = law_doc
            .root
            .get("archs")
            .and_then(|a| a.get(arch))
            .and_then(|e| e.get("units"))
            .and_then(|u| u.get("tensor"))
            .and_then(|t| t.get("raw_in"));
        let widths_map = rw_doc.map(|d| &d.widths);
        for (ctx, slot, off) in crate::roles::src_roles(&c_roles, reg) {
            if ctx == "G" {
                continue;
            }
            let op_ = c_roles.sops.get(slot).map(String::as_str).unwrap_or("");
            let rslot = c_roles
                .sops
                .iter()
                .take(slot)
                .filter(|o| has_r_opnd(o))
                .count();
            let ur_with_r = has_r_num_word(op_);
            let aliases = mma_alias_slots(
                ri,
                widths_map,
                &cmn,
                reg,
                &c_roles.sops,
                (rslot, off),
            );
            roles_out.push(RoleItem {
                ctx,
                slot,
                off,
                ur_with_r,
                rslot,
                aliases,
            });
        }
    }

    (p_roles.mnemonic, off_p, nd, cmn, roles_out, None)
}

pub fn build_forms(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    prod_text: &str,
    cons_text: &str,
    reg: &str,
    prod_writes: &HashSet<String>,
    prod_reads: &HashSet<String>,
    cons_writes: &HashSet<String>,
    cons_reads: &HashSet<String>,
) -> Result<
    (
        String,
        Option<usize>,
        usize,
        String,
        Vec<RoleItem>,
        Option<String>,
    ),
    StoreError,
> {
    let (_, law_doc, _) = store.load_law(law_path, RACY_NS_DEFAULT)?;
    let ri_exact = law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(arch))
        .and_then(|e| e.get("units"))
        .and_then(|u| u.get("tensor"))
        .and_then(|t| t.get("raw_in"))
        .and_then(|r| r.get("form_match"))
        .and_then(Value::as_str)
        == Some("exact");
    let rw_doc = if ri_exact {
        store.load_rw_widths(arch, base)?.1
    } else {
        None
    };
    Ok(build_forms_with_law(
        &law_doc,
        rw_doc.as_deref(),
        arch,
        prod_text,
        cons_text,
        reg,
        prod_writes,
        prod_reads,
        cons_writes,
        cons_reads,
    ))
}

pub fn pair_readiness_inner(
    store: &mut TimingStore,
    docs: Option<&PreloadedDocs>,
    law_path: &str,
    base: &str,
    arch: &str,
    e: &Value,
    pm: &str,
    prod_r: &Value,
    off_p: Option<usize>,
    cm: &str,
    roles: &[RoleItem],
    kind: &str,
) -> Result<Option<Value>, StoreError> {
    let fw = e.get("forward");
    let has_any_pair_tab = fw.map_or(false, |f| {
        PAIR_TABLES
            .iter()
            .chain(std::iter::once(&"to_dmma"))
            .any(|&t| matches!(f.get(t), Some(Value::Object(_))))
    }) || matches!(
        e.get("units")
            .and_then(|u| u.get("uniform"))
            .and_then(|un| un.get("to_umov")),
        Some(Value::Object(_))
    );
    if !has_any_pair_tab {
        return Ok(None);
    }
    let Some(off_p) = off_p else { return Ok(None) };
    if roles.is_empty() {
        return Ok(None);
    }
    let croot = cm.split('.').next().unwrap_or("");
    let empty_fw = Value::Object(Map::new());
    let fw_ref = fw.unwrap_or(&empty_fw);
    let mut best: Option<PairCand> = None;
    let mut weakest: Option<String> = None;
    let mut keys: Vec<String> = Vec::with_capacity(roles.len());
    let mut cons: Vec<Map> = Vec::with_capacity(roles.len());

    for r in roles {
        let mut cands = pair_candidates(
            fw_ref,
            pm,
            cm,
            croot,
            kind,
            off_p,
            (r.ctx, r.slot, r.off),
            r.ur_with_r,
        );
        if let Some(dc) = dmma_candidate(fw_ref, pm, cm, kind, (r.ctx, r.slot, r.off)) {
            cands.push(dc);
        }
        if let Some(uc) = umov_candidate(e, pm, cm, kind, Some(off_p), prod_r) {
            cands.push(uc);
        }
        if let Some(mc) = mma_in_candidate(
            store,
            docs,
            law_path,
            base,
            arch,
            e,
            pm,
            cm,
            kind,
            (r.ctx, r.rslot, r.off),
        )? {
            cands.push(mc);
            for &alias in &r.aliases {
                if let Some(ac) = mma_in_candidate(
                    store,
                    docs,
                    law_path,
                    base,
                    arch,
                    e,
                    pm,
                    cm,
                    kind,
                    ("D", alias.0, alias.1),
                )? {
                    cands.push(ac);
                }
            }
        }
        if cands.is_empty() {
            return Ok(None);
        }
        // an f64 holds every integer up to 2**53 exactly, so below it these comparisons are Python's; a value past it
        // refuses, since two such integers can round alike
        if cands.iter().any(|c| {
            matches!(c.raw_owned.as_ref().unwrap_or(c.raw_val), Value::Int(i) if i.unsigned_abs() > 1 << 53)
        }) {
            return Err(law_refusal("a readiness value past 2**53"));
        }
        let max_v = cands
            .iter()
            .map(|c| c.val)
            .max_by(|a, b| a.total_cmp(b))
            .unwrap();
        // Python's set of the values: 0 and -0.0 are one value (adding 0.0 turns -0.0 into 0.0)
        let distinct_vals = cands
            .iter()
            .map(|c| (c.val + 0.0).to_bits())
            .collect::<HashSet<_>>()
            .len();
        let mut top = cands
            .into_iter()
            .filter(|c| c.val == max_v)
            .min_by_key(|c| st_rank(Some(&c.status)))
            .unwrap();
        if distinct_vals > 1 {
            top.status = "inferred".to_owned();
        }
        keys.push(format!("{}:{}", top.table, top.key));
        let cp_vec = pair_law_path(&top.table, &top.key);
        cons.push(contract_fields(e, cp_vec.as_deref()));
        if weakest
            .as_deref()
            .map_or(true, |w| st_rank(Some(&top.status)) < st_rank(Some(w)))
        {
            weakest = Some(top.status.clone());
        }
        if best.as_ref().map_or(true, |b| max_v > b.val) {
            best = Some(top);
        }
    }

    let best = best.unwrap();
    let weakest_str = weakest.unwrap_or_else(|| "unknown".to_owned());
    let tb_opt = fw_ref
        .get(&best.table)
        .filter(|v| v.truthy())
        .or_else(|| {
            if best.table == "raw_in" {
                e.get("units")
                    .and_then(|u| u.get("tensor"))
                    .and_then(|t| t.get("raw_in"))
                    .filter(|v| v.truthy())
            } else if best.table == "to_umov" {
                e.get("units")
                    .and_then(|u| u.get("uniform"))
                    .filter(|v| v.truthy())
            } else {
                None
            }
        });
    let mut e_copy = best.entry.as_object().cloned().unwrap_or_else(Map::new);
    e_copy.insert("status".to_owned(), Value::Str(weakest_str.clone()));
    let tb_prov = prov_of(tb_opt, None);
    let (_, p) = num_of(&Value::Object(e_copy), &tb_prov)?;
    let mut out = field_val(best.raw_value(), "cy", &p);
    keys.sort_unstable();
    keys.dedup();
    let role_strs: Vec<Value> = roles
        .iter()
        .map(|r| Value::Str(format!("{}{}h{}", r.ctx, r.slot, r.off)))
        .collect();
    let e_orig_st = best.entry.get("status").and_then(Value::as_str);
    let mc = max_contract(&cons)?;
    if let Value::Object(ref mut om) = out {
        om.insert("table".to_owned(), Value::Str(best.table));
        om.insert("key".to_owned(), Value::Str(best.key));
        om.insert(
            "keys".to_owned(),
            Value::Array(keys.into_iter().map(Value::Str).collect()),
        );
        om.insert("roles".to_owned(), Value::Array(role_strs));
        if st_rank(Some(&weakest_str)) < st_rank(e_orig_st) {
            om.insert(
                "bound_why".to_owned(),
                Value::Str("a bound here: another spelling, or tables that disagree".to_owned()),
            );
        }
        for (ck, cv) in mc.entries {
            om.insert(ck, cv);
        }
    }
    Ok(Some(out))
}

pub fn pair_readiness_cached(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    prod_text: &str,
    cons_text: &str,
    reg: &str,
    prod_writes: &HashSet<String>,
    prod_reads: &HashSet<String>,
    cons_writes: &HashSet<String>,
    cons_reads: &HashSet<String>,
) -> Result<(Option<Value>, Option<String>, Option<String>), StoreError> {
    let docs = PreloadedDocs::load(store, law_path, base, arch)?;
    let (pm, off_p, _nd, cm, roles, _) = build_forms_with_law(
        &docs.law_doc,
        docs.rw_doc.as_deref(),
        arch,
        prod_text,
        cons_text,
        reg,
        prod_writes,
        prod_reads,
        cons_writes,
        cons_reads,
    );
    let empty_e = Value::Object(Map::new());
    let e = docs
        .law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(arch))
        .unwrap_or(&empty_e);
    if pm.is_empty() || cm.is_empty() || off_p.is_none() || roles.is_empty() {
        return Ok((None, None, None));
    }
    let erased_p = erase_reg_numbers(prod_text);
    let (prod_r, _, pdonor) = resolve_with_docs(store, &docs, &pm, Some(&erased_p))?;
    let kind = reg_kind(reg);
    let res = pair_readiness_inner(
        store,
        Some(&docs),
        law_path,
        base,
        arch,
        e,
        &pm,
        &prod_r,
        off_p,
        &cm,
        &roles,
        kind,
    )?;
    Ok((res, pdonor, None))
}

fn raw_ready_inner(
    store: &mut TimingStore,
    docs: Option<&PreloadedDocs>,
    law_path: &str,
    base: &str,
    arch: &str,
    prod_text: &str,
    cons_text: &str,
    reg: &str,
    guard: bool,
    prod_writes: &HashSet<String>,
    prod_reads: &HashSet<String>,
    cons_writes: &HashSet<String>,
    cons_reads: &HashSet<String>,
) -> Result<(Option<Value>, Option<String>, Option<String>), StoreError> {
    if reg.is_empty() {
        return Ok((None, None, None));
    }
    let (law_doc, (pmn, off_opt, ndests, cmn, roles, _)) = if let Some(d) = docs {
        (
            Arc::clone(&d.law_doc),
            build_forms_with_law(
                &d.law_doc,
                d.rw_doc.as_deref(),
                arch,
                prod_text,
                cons_text,
                reg,
                prod_writes,
                prod_reads,
                cons_writes,
                cons_reads,
            ),
        )
    } else {
        let (_, ld, _) = store.load_law(law_path, RACY_NS_DEFAULT)?;
        let bf = build_forms(
            store,
            law_path,
            base,
            arch,
            prod_text,
            cons_text,
            reg,
            prod_writes,
            prod_reads,
            cons_writes,
            cons_reads,
        )?;
        (ld, bf)
    };
    let Some(e) = law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(arch))
        .filter(|v| v.truthy())
    else {
        return Ok((None, None, None));
    };
    if pmn.is_empty() || cmn.is_empty() {
        return Ok((None, None, None));
    }
    let erased_p = erase_reg_numbers(prod_text);
    let (prod_r, _, pdonor) =
        resolve_doc_or_cached(store, docs, law_path, base, arch, &pmn, Some(&erased_p))?;
    if !prod_r.get("fixed").map_or(false, Value::truthy) {
        return Ok((None, pdonor, None));
    }
    let kind = reg_kind(reg);
    let p_parts: Vec<&str> = pmn.split('.').collect();
    let proot = p_parts[0];
    let pmods = &p_parts[1..];
    let c_parts: Vec<&str> = cmn.split('.').collect();
    let croot = c_parts[0];
    let cmods = &c_parts[1..];

    if kind == "UP" {
        return Ok((
            ready_upred(e, &pmn, croot, cmods, guard)?,
            pdonor,
            None,
        ));
    }
    if kind == "P" {
        let r = ready_pred(
            store, law_path, base, arch, e, &pmn, &cmn, proot, pmods, croot, cmods, guard,
        )?;
        return Ok((r, pdonor, None));
    }
    if is_mma_root(proot) {
        let Some(off) = off_opt else {
            return Ok((None, pdonor, None));
        };
        let width = if ndests <= 1 { 4 } else { ndests };
        let name_ = if off >= (width / 2).max(1) {
            "raw_d1"
        } else {
            "raw_d0"
        };
        let f = prod_r.get(name_);
        let fm = f.and_then(Value::as_object);
        return Ok((
            ready_field(
                fval(f),
                fm.and_then(|m| m.get("status")).and_then(Value::as_str),
                name_,
                None,
                fm,
                false,
            ),
            pdonor,
            None,
        ));
    }
    if !guard && !roles.is_empty() && off_opt.is_some() {
        if let Ok(Some(pr)) = pair_readiness_inner(
            store, docs, law_path, base, arch, e, &pmn, &prod_r, off_opt, &cmn, &roles, kind,
        ) {
            if let Some(pv) = fval(Some(&pr)) {
                let pm_ = pr.as_object();
                let st = pm_.and_then(|m| m.get("status")).and_then(Value::as_str);
                let tbl = pm_
                    .and_then(|m| m.get("table"))
                    .and_then(Value::as_str)
                    .unwrap_or("None");
                let key = pm_
                    .and_then(|m| m.get("key"))
                    .and_then(Value::as_str)
                    .unwrap_or("None");
                return Ok((
                    ready_field(
                        Some(pv),
                        st,
                        &format!("pair:{tbl}:{key}"),
                        if st == Some("inferred") {
                            Some("pair_inferred")
                        } else {
                            None
                        },
                        pm_,
                        false,
                    ),
                    pdonor,
                    None,
                ));
            }
        }
    }

    let erased_c = erase_reg_numbers(cons_text);
    let (cons_r, _, cdonor) =
        resolve_doc_or_cached(store, docs, law_path, base, arch, &cmn, Some(&erased_c))?;
    let r = ready_fixed(
        e, &prod_r, proot, pmods, &cons_r, croot, cmods, kind, guard,
    );
    Ok((r, pdonor, cdonor))
}

pub fn raw_ready_cached(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    prod_text: &str,
    cons_text: &str,
    reg: &str,
    guard: bool,
    prod_writes: &HashSet<String>,
    prod_reads: &HashSet<String>,
    cons_writes: &HashSet<String>,
    cons_reads: &HashSet<String>,
) -> Result<(Option<Value>, Option<String>, Option<String>), StoreError> {
    raw_ready_inner(
        store,
        None,
        law_path,
        base,
        arch,
        prod_text,
        cons_text,
        reg,
        guard,
        prod_writes,
        prod_reads,
        cons_writes,
        cons_reads,
    )
}

fn ready_fixed(
    e: &Value,
    prod_r: &Value,
    proot: &str,
    pmods: &[&str],
    cons_r: &Value,
    croot: &str,
    cmods: &[&str],
    kind: &str,
    guard: bool,
) -> Option<Value> {
    let cu_vec = units_of(cons_r);
    let cu: HashSet<&str> = cu_vec.iter().map(String::as_str).collect();
    let far = prod_r.get("far").and_then(Value::as_object);
    let on_fixed = cu.iter().any(|u| is_fixed_read_unit(u));
    let far_unit = far.map_or(false, |fm| {
        if fm.is_empty() {
            return false;
        }
        let when = fm.get("when").and_then(Value::as_str);
        (when == Some("xu") && cu.contains("xu")) || (when == Some("variable") && !on_fixed)
    });
    let fw = e.get("forward");
    let cb_bound = match fw.and_then(|f| f.get("class_b_bound")) {
        Some(v @ Value::Object(_)) => fval(Some(v)),
        Some(Value::Int(i)) => Some(*i),
        _ => None,
    };
    let wide_bound = match fw.and_then(|f| f.get("wide_bound")) {
        Some(v @ Value::Object(_)) => fval(Some(v)),
        Some(Value::Int(i)) => Some(*i),
        _ => None,
    };
    let class_b: HashSet<&str> = e
        .get("domains")
        .and_then(|d| d.get("class_b"))
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let lat = fval(prod_r.get("raw_same"));
    let latx = fval(prod_r.get("raw_cross"));
    let wide = pmods.iter().any(|m| is_wide_mod(m));
    let p_wh = pmods.iter().any(|m| matches!(*m, "WIDE" | "HI"));
    let c_wh = cmods.iter().any(|m| matches!(*m, "WIDE" | "HI"));
    let c_wide = cmods.iter().any(|m| is_wide_mod(m));

    if far_unit {
        let far_m = far.unwrap();
        let f = prod_r.get("raw_far");
        let mut v = fval(f)?;
        let meas: Vec<&str> = far_m
            .get("measured")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let in_meas = meas.contains(&croot);
        if cu.is_empty() && !in_meas {
            return None;
        }
        let prods: Vec<&str> = far_m
            .get("producers")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let p_ok = prods.is_empty() || prods.iter().any(|x| is_form_of(x, proot, pmods));
        let mut rule = "raw_far";
        let mut reason: Option<&str> = if in_meas && p_ok {
            None
        } else if !in_meas {
            Some("far_consumer_unmeasured")
        } else {
            Some("far_producer_unmeasured")
        };
        if kind == "R" {
            if p_wh {
                v = v
                    .max(lat.filter(|&x| x != 0).unwrap_or(-1))
                    .max(latx.filter(|&x| x != 0).unwrap_or(-1));
                rule = "wide_producer";
                reason = Some("wide_producer");
            }
            if (class_b.contains(proot) || class_b.contains(croot)) && cb_bound.is_some() {
                v = v.max(cb_bound.unwrap());
                rule = "class_b_bound";
                reason = Some("class_b_bound");
            }
            if (wide || c_wide) && wide_bound.is_some() {
                v = v.max(wide_bound.unwrap());
                rule = "wide_bound";
                reason = Some("wide_bound");
            }
        }
        let fm = f.and_then(Value::as_object);
        let st = if reason.is_none() {
            fm.and_then(|m| m.get("status")).and_then(Value::as_str)
        } else {
            Some("inferred")
        };
        return ready_field(Some(v), st, rule, reason, fm, !in_meas);
    }

    let p_units = units_of(prod_r);
    let pu = p_units.first().map(String::as_str);
    let same = if kind == "UR" {
        let u_pick = if cu_vec.len() == 1 {
            Some(cu_vec[0].as_str())
        } else if cu.contains("uniform") {
            Some("uniform")
        } else {
            cu.iter().copied().min()
        };
        read_domain(e, croot, u_pick) == "uniform"
    } else {
        let dp = read_domain(e, proot, pu);
        let dc = read_domain(e, croot, cu_vec.first().map(String::as_str));
        dp == dc && dp != "none"
    };
    let name_ = if same { "raw_same" } else { "raw_cross" };
    let f = prod_r.get(name_);
    let mut v = fval(f)?;
    let mut rule = name_;
    let route_unmeasured = !on_fixed || (guard && kind == "UR");
    let mut reason: Option<&str> = if route_unmeasured {
        Some("consumer_unmeasured")
    } else {
        None
    };
    if kind == "R" {
        if c_wh {
            reason = Some("wide_consumer");
        }
        if p_wh {
            v = v
                .max(lat.filter(|&x| x != 0).unwrap_or(-1))
                .max(latx.filter(|&x| x != 0).unwrap_or(-1));
            rule = "wide_producer";
            reason = Some("wide_producer");
        }
        if (class_b.contains(proot) || class_b.contains(croot)) && cb_bound.is_some() {
            v = v.max(cb_bound.unwrap());
            rule = "class_b_bound";
            reason = Some("class_b_bound");
        }
        if (wide || c_wide) && wide_bound.is_some() {
            let wb = wide_bound.unwrap();
            if reason.is_none() || wb >= v {
                rule = "wide_bound";
                reason = Some("wide_bound");
            }
            v = v.max(wb);
        }
    }
    let fm = f.and_then(Value::as_object);
    let st = if reason.is_none() {
        fm.and_then(|m| m.get("status")).and_then(Value::as_str)
    } else {
        Some("inferred")
    };
    ready_field(Some(v), st, rule, reason, fm, route_unmeasured)
}

fn best_form_of<'a>(
    table: Option<&'a Map>,
    root: &str,
    mods: &[&str],
) -> (Option<&'a str>, Option<&'a Value>) {
    let Some(table) = table else {
        return (None, None);
    };
    let mut best: isize = -1;
    let mut bk: Option<&str> = None;
    let mut bv: Option<&Value> = None;
    for (k, x) in table.iter() {
        if !k.starts_with('_') && is_form_of(k, root, mods) {
            let n = k.split('.').count() as isize;
            if n > best {
                best = n;
                bk = Some(k.as_str());
                bv = Some(x);
            }
        }
    }
    (bk, bv)
}

fn best_form_of_map<'a>(
    table: &'a HashMap<String, Value>,
    root: &str,
    mods: &[&str],
) -> (Option<&'a str>, Option<&'a Value>) {
    let mut best: isize = -1;
    let mut bk: Option<&str> = None;
    let mut bv: Option<&Value> = None;
    for (k, x) in table.iter() {
        if !k.starts_with('_') && is_form_of(k, root, mods) {
            let n = k.split('.').count() as isize;
            if n > best {
                best = n;
                bk = Some(k.as_str());
                bv = Some(x);
            }
        }
    }
    (bk, bv)
}

fn ready_pred(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    e: &Value,
    pmn: &str,
    cmn: &str,
    proot: &str,
    pmods: &[&str],
    croot: &str,
    cmods: &[&str],
    guard: bool,
) -> Result<Option<Value>, StoreError> {
    let Some(pr) = e.get("predicate").filter(|v| v.truthy()) else {
        return Ok(None);
    };
    let wide = pmods.iter().any(|m| is_wide_mod(m));
    let gr_ok = pr
        .get("guard_readers")
        .and_then(Value::as_array)
        .map_or(false, |a| a.iter().any(|x| x.as_str() == Some(croot)));
    let as_guard = guard || gr_ok;
    if as_guard && !guard {
        let (g_opt, _) = guard_read_cached(store, law_path, base, arch, cmn, pmn)?;
        let gm = g_opt.as_ref().and_then(Value::as_object);
        let rsn = gm.and_then(|m| m.get("reason")).and_then(Value::as_str);
        return Ok(ready_field(
            fval(g_opt.as_ref()),
            gm.and_then(|m| m.get("status")).and_then(Value::as_str),
            "guard_read",
            rsn,
            gm,
            rsn == Some("guard_reader_unmeasured"),
        ));
    }
    let sec_st = pr
        .get("_prov")
        .and_then(|p| p.get("status"))
        .and_then(Value::as_str);
    let key = format!(
        "{}{}",
        if as_guard { "guard" } else { "data" },
        if wide { "64" } else { "" }
    );
    let x = pr.get(&key);
    let mut v = match x {
        Some(Value::Object(m)) => m.get("value").and_then(Value::as_i64),
        Some(Value::Int(i)) => Some(*i),
        _ => None,
    };
    let mut st = x
        .and_then(|xv| xv.get("status"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or(sec_st)
        .map(str::to_owned);
    let Some(mut val_i) = v else {
        return Ok(None);
    };
    let _ = &mut v;
    let mut rule = if as_guard { "pred_guard" } else { "pred_data" };
    let mut reason: Option<&str> = None;
    if !as_guard {
        let ist = pr.get("_item_status");
        let pst = pr
            .get("_pairs_prov")
            .and_then(|p| p.get("status"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or(st.as_deref());
        let (mine, keys) = if wide {
            (HashMap::new(), HashMap::new())
        } else {
            producer_pairs(pr, pmn)
        };
        let (pk_opt, pp_opt) = best_form_of_map(&mine, croot, cmods);
        let (ck_opt, cp_opt) = best_form_of(
            pr.get("data_pairs").and_then(Value::as_object),
            croot,
            cmods,
        );
        if let (Some(pk), Some(pp_v)) = (pk_opt, pp_opt) {
            if let Some(pvi) = pp_v.as_i64() {
                val_i = pvi;
                let item_st = ist
                    .and_then(|m| m.get("data_producer_pairs"))
                    .and_then(|m| m.get(&keys[pk]))
                    .and_then(Value::as_str);
                st = weaker_status(pst, item_st).map(str::to_owned);
                rule = "pred_data_producer_pair";
            }
        } else if let (Some(ck), Some(cp_v)) = (ck_opt, cp_opt) {
            if let Some(arr) = cp_v.as_array() {
                let idx = if wide { 1 } else { 0 };
                if let Some(cvi) = arr.get(idx).and_then(Value::as_i64) {
                    val_i = cvi;
                    let item_st = ist
                        .and_then(|m| m.get("data_pairs"))
                        .and_then(|m| m.get(ck))
                        .and_then(Value::as_str);
                    st = weaker_status(pst, item_st).map(str::to_owned);
                    rule = "pred_data_pair";
                }
            }
        } else {
            st = Some("inferred".to_owned());
            reason = Some("pred_data_pairs");
        }
    }
    let ps = if rule == "pred_data_producer_pair" {
        None
    } else {
        producer_status(pr, proot, pmods)
    };
    if ps.as_deref() == Some("inferred") {
        st = Some("inferred".to_owned());
        if reason.is_none() {
            reason = Some("pred_producer_unmeasured");
        }
    } else if ps.is_some() && reason.is_none() {
        st = weaker_status(st.as_deref(), ps.as_deref()).map(str::to_owned);
    }
    let mut prov = prov_of(Some(pr), None);
    if matches!(rule, "pred_data_pair" | "pred_data_producer_pair") {
        if let Some(tp) = pr.get("_pairs_prov").and_then(Value::as_object) {
            if let Some(tsrc) = tp.get("source").filter(|s| s.truthy()) {
                prov.insert("source".to_owned(), tsrc.clone());
            }
            if let Some(tn) = tp
                .get("note")
                .filter(|n| n.truthy())
                .or_else(|| pr.get("_pairs_note").filter(|n| n.truthy()))
            {
                prov.insert("note".to_owned(), tn.clone());
            }
        }
    }
    Ok(ready_field(
        Some(val_i),
        st.as_deref(),
        rule,
        reason,
        Some(&prov),
        false,
    ))
}

fn ready_upred(
    e: &Value,
    pmn: &str,
    croot: &str,
    cmods: &[&str],
    guard: bool,
) -> Result<Option<Value>, StoreError> {
    let Some(up) = e.get("upredicate").filter(|v| matches!(v, Value::Object(_))) else {
        return Ok(None);
    };
    let q = upred_result_from_e(e, pmn)?;
    let route = if guard {
        "guard"
    } else {
        match croot {
            "BRA" => "bra",
            "UISETP" | "UPLOP3" => "chain",
            _ => "data",
        }
    };
    let f = q.get(route);
    let fm = f.and_then(Value::as_object);
    let v = fval(f);
    let mut st = fm
        .and_then(|m| m.get("status"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut reason: Option<&str> = None;
    let cons = up
        .get("consumers")
        .and_then(|c| c.get(route))
        .and_then(Value::as_array);
    let unmeasured = cons.map_or(false, |arr| {
        !arr.is_empty()
            && !arr
                .iter()
                .filter_map(Value::as_str)
                .any(|c| is_form_of(c, croot, cmods))
    });
    if unmeasured {
        st = Some("inferred".to_owned());
        reason = Some("upred_consumer_unmeasured");
    } else if st.as_deref() == Some("inferred") {
        reason = Some("upred_producer_unmeasured");
    }
    Ok(ready_field(
        v,
        st.as_deref(),
        &format!("upred_{route}"),
        reason,
        fm,
        unmeasured,
    ))
}

pub fn raw_ready_packed_memo(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    prod_text: &str,
    cons_text: &str,
    reg: &str,
    guard: bool,
    prod_writes: &HashSet<String>,
    prod_reads: &HashSet<String>,
    cons_writes: &HashSet<String>,
    cons_reads: &HashSet<String>,
) -> Result<(Option<Vec<u8>>, Option<String>, Option<String>), StoreError> {
    let memo_ok = prod_writes.is_empty()
        && prod_reads.is_empty()
        && cons_writes.is_empty()
        && cons_reads.is_empty();
    if memo_ok {
        let docs = PreloadedDocs::load(store, law_path, base, arch)?;
        let parts = docs.fast_parts();
        let rkey = make_raw_key(base, arch, guard, prod_text, cons_text, reg);
        if docs.all_held {
            if let Some(hit) = store.get_raw_memo(&rkey, &parts) {
                let bytes = hit.marshal_bytes.as_ref().map(|mb| mb.as_ref().clone());
                return Ok((bytes, hit.pdonor.clone(), hit.cdonor.clone()));
            }
        }
        let (ans, pdonor, cdonor) = raw_ready_inner(
            store,
            Some(&docs),
            law_path,
            base,
            arch,
            prod_text,
            cons_text,
            reg,
            guard,
            prod_writes,
            prod_reads,
            cons_writes,
            cons_reads,
        )?;
        let bytes = ans.as_ref().map(|v| {
            let mut mw = MarshalWriter::new();
            mw.write_value(v);
            mw.buf
        });
        if docs.all_held {
            store.put_raw_memo(
                rkey,
                parts,
                CachedRawReady {
                    marshal_bytes: bytes.as_ref().map(|b| Arc::new(b.clone())),
                    pdonor: pdonor.clone(),
                    cdonor: cdonor.clone(),
                },
            );
        }
        return Ok((bytes, pdonor, cdonor));
    }
    let (ans, pdonor, cdonor) = raw_ready_inner(
        store,
        None,
        law_path,
        base,
        arch,
        prod_text,
        cons_text,
        reg,
        guard,
        prod_writes,
        prod_reads,
        cons_writes,
        cons_reads,
    )?;
    let bytes = ans.as_ref().map(|v| {
        let mut mw = MarshalWriter::new();
        mw.write_value(v);
        mw.buf
    });
    Ok((bytes, pdonor, cdonor))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the largest contract is the first of equal ones, as Python's max() keeps it, and integers compare
    /// exactly; an entry's producers stand unless unset, null or empty, and a set that is not a list refuses.
    #[test]
    fn contracts_and_producers_are_read_as_python_reads_them() {
        let v = |raw: &str| crate::json::parse(raw.as_bytes()).unwrap();
        let m = |raw: &str| v(raw).as_object().unwrap().clone();
        fn at(cs: &[Map]) -> Option<String> {
            max_contract(cs).unwrap().get("at").and_then(Value::as_str).map(str::to_owned)
        }
        assert_eq!(at(&[m(r#"{"contract": 7, "at": "first"}"#), m(r#"{"contract": 7.0, "at": "second"}"#)]).as_deref(), Some("first"));
        assert_eq!(
            at(&[m(r#"{"contract": 9007199254740993, "at": "larger"}"#), m(r#"{"contract": 9007199254740992, "at": "f64 tie"}"#)]).as_deref(),
            Some("larger")
        );
        assert_eq!(at(&[m(r#"{"contract": null, "at": "unknown"}"#), m(r#"{"at": "none"}"#)]).as_deref(), Some("unknown"));
        assert!(max_contract(&[m(r#"{"contract": 1}"#), m(r#"{"contract": "2"}"#)]).is_err());

        let table = v(r#"{"producers": ["HMMA"]}"#);
        let first = |own: &Value| producers_or(Some(own), &table).unwrap().map(|a| a[0].as_str().unwrap().to_owned());
        assert_eq!(first(&v(r#"{"producers": []}"#)).as_deref(), Some("HMMA"));
        assert_eq!(first(&v(r#"{"producers": null}"#)).as_deref(), Some("HMMA"));
        assert_eq!(first(&v(r#"{"producers": ["IMMA"]}"#)).as_deref(), Some("IMMA"));
        assert!(producers_or(Some(&v(r#"{"producers": "IMMA"}"#)), &table).is_err());
        assert!(producers_or(Some(&v(r#"{"producers": [0]}"#)), &table).is_err());
        assert!(producers_or(None, &v(r#"{"producers": {"HMMA": "measured"}}"#)).is_err());
        assert!(producers_or(None, &v("{}")).unwrap().is_none());
    }
}
