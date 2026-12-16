// Copyright (c) 2026 Aroun Demeure
//! Timing law resolution: pipe-map matching, catalog fallback, identical-arch merging,
//! provenance/contract construction, and global load level/busy evaluation.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::json::{same_without_contracts, Map, MarshalWriter, Value};
use crate::roles::{
    adopt_rank, bubble, dest_kind, fp64_bubble_kinds, guard_off_sources_timed,
    has_own_exact_forms, has_ur_src, is_atomic_op, is_atomic_root, is_atomic_type,
    is_convert_root, is_fixed_unit, is_load_root, is_measured_status, is_mma_root,
    is_no_pipe_unit, is_own_exact_form, is_policy_mod, is_pred_root, is_sig_mod,
    is_spacing_field, is_type_mod, is_upred_root, is_wide_mod, load_lines0, load_width,
    mma_d_type, own_exact_rate_forms, pipe_unit, st_rank, LATENCY_FIELDS, LEVELS,
    OWN_EXACT_FIELDS, RATE_FIELDS, RATE_META,
};
use crate::store::{
    CachedAnswer, CatalogDoc, FastMemoKeyParts, FileIdent, IdenticalDoc, IdenticalEntry, LawDoc, RACY_NS_DEFAULT,
    RwWidthsDoc, StoreError, TimingStore, make_resolve_key,
};

pub const CONTRACT_SECTIONS: &[&[&str]] = &[
    &["units", "tensor"],
    &["units", "uniform"],
    &["units", "xu"],
    &["forward"],
    &["predicate"],
    &["upredicate"],
    &["fixed_overrides"],
    &["issue"],
];

#[inline]
pub fn in_order(want: &[&str], mods: &[&str]) -> bool {
    let mut j = 0;
    for &w in want {
        while j < mods.len() && mods[j] != w {
            j += 1;
        }
        if j >= mods.len() {
            return false;
        }
        j += 1;
    }
    true
}

#[inline]
pub fn form_match(form: &str, root: &str, mods: &[&str]) -> bool {
    if let Some(pfx) = form.strip_suffix('*') {
        return root.starts_with(pfx);
    }
    let mut fp = form.split('.');
    if fp.next() != Some(root) {
        return false;
    }
    let want: Vec<&str> = fp.collect();
    in_order(&want, mods)
}

pub fn rule_for<'a>(arch_entry: Option<&'a Value>, mnemonic: &str) -> (i64, Option<&'a Value>) {
    let Some(rules) = arch_entry
        .and_then(|e| e.get("pipe_map"))
        .and_then(|pm| pm.get("rules"))
        .and_then(Value::as_array)
    else {
        return (-1, None);
    };
    let mut parts = mnemonic.split('.');
    let root = parts.next().unwrap_or("");
    let mods: Vec<&str> = parts.collect();
    for (k, r) in rules.iter().enumerate() {
        if let Some(forms) = r.get("forms").and_then(Value::as_array) {
            if forms
                .iter()
                .filter_map(Value::as_str)
                .any(|f| form_match(f, root, &mods))
            {
                return (k as i64, Some(r));
            }
        }
    }
    (-1, None)
}

fn types_of<'a>(mods: &[&'a str]) -> Vec<&'a str> {
    mods.iter().copied().filter(|m| is_type_mod(m)).collect()
}

fn atom_sig<'a>(mods: &[&'a str]) -> Vec<&'a str> {
    let mut v: Vec<&str> = mods
        .iter()
        .copied()
        .filter(|m| is_atomic_op(m) || is_atomic_type(m))
        .collect();
    v.sort_unstable();
    v
}

/// A table value's number as Python's _scan_kv reads it: the value itself, or a field object's "value", where a
/// bool is a number too (isinstance(True, int)).
fn scan_num(v: &Value) -> Option<&Value> {
    let x = match v {
        Value::Object(m) => m.get("value")?,
        _ => v,
    };
    matches!(x, Value::Int(_) | Value::Float(_) | Value::Bool(_)).then_some(x)
}

/// Python's order of two numbers: an integer exactly, never rounded to a float first, and a bool as 0 or 1. None
/// when either is not a number, or for a NaN, which a JSON file never holds.
pub fn num_cmp(a: &Value, b: &Value) -> Option<Ordering> {
    let int = |v: &Value| match v {
        Value::Int(i) => Some(*i),
        Value::Bool(b) => Some(i64::from(*b)),
        _ => None,
    };
    match (a, b) {
        (Value::Float(x), Value::Float(y)) => x.partial_cmp(y),
        (Value::Float(x), _) => int_float_cmp(int(b)?, *x).map(Ordering::reverse),
        (_, Value::Float(y)) => int_float_cmp(int(a)?, *y),
        _ => Some(int(a)?.cmp(&int(b)?)),
    }
}

/// An integer against a float, exactly as Python compares them.
fn int_float_cmp(i: i64, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if f >= 9223372036854775808.0 {
        return Some(Ordering::Less);
    }
    if f < -9223372036854775808.0 {
        return Some(Ordering::Greater);
    }
    let t = f.trunc();
    Some(i.cmp(&(t as i64)).then(0.0f64.partial_cmp(&(f - t))?))
}

/// The integer Python's int() makes of an integral float, or None for a float that is not integral or whose integer
/// is beyond 64 bits, which libtiming does not hold.
/// Python's round(x, 4): the four-place decimal nearest x's exact binary value, ties to even, as Rust's
/// fixed-precision formatting rounds it. Scaling by 10000 and rounding rounds twice: 4 / 16000 is a hair above
/// 0.00025 and scales to exactly 2.5, which goes to even, 0.0002 where Python gives 0.0003 (#6069).
fn py_round4(x: f64) -> f64 {
    format!("{x:.4}").parse().unwrap_or(x)
}

pub fn float_to_int(f: f64) -> Option<i64> {
    (f.fract() == 0.0 && (-9223372036854775808.0..9223372036854775808.0).contains(&f)).then(|| f as i64)
}

/// The refusal of a law value libtiming does not work out as Python does, so the call is answered in Python.
pub fn law_refusal(what: &str) -> StoreError {
    StoreError::Law(format!("law.json: {what}, which libtiming does not read"))
}

pub fn scan_kv(table: Option<&Map>, mnemonic: &str) -> (Option<String>, Option<Value>) {
    let Some(table) = table else {
        return (None, None);
    };
    let parts: Vec<&str> = mnemonic.split('.').collect();
    let root = parts[0];
    let p_mods = &parts[1..];
    let conv = is_convert_root(root);
    let atom = is_atomic_root(root);
    let p_types = if conv { types_of(p_mods) } else { Vec::new() };
    let p_asig = if atom { atom_sig(p_mods) } else { Vec::new() };

    let mut best: isize = -1;
    let mut hits: Vec<(&str, &Value)> = Vec::new();
    for (k, v) in table.iter() {
        if k.starts_with('_') {
            continue;
        }
        let kp: Vec<&str> = k.split('.').collect();
        if kp[0] != root {
            continue;
        }
        let km = &kp[1..];
        if conv && types_of(km) != p_types {
            continue;
        }
        if atom && km.iter().any(|m| is_atomic_op(m)) && atom_sig(km) != p_asig {
            continue;
        }
        if in_order(km, p_mods) {
            let len = kp.len() as isize;
            if len > best {
                best = len;
                hits.clear();
                hits.push((k.as_str(), v));
            } else if len == best {
                hits.push((k.as_str(), v));
            }
        }
    }
    if hits.is_empty() {
        return (None, None);
    }
    if hits.len() == 1
        || hits
            .iter()
            .skip(1)
            .all(|(_, v)| same_without_contracts(v, hits[0].1))
    {
        return (Some(hits[0].0.to_owned()), Some(hits[0].1.clone()));
    }
    for &(k, v) in &hits {
        if let Value::Object(m) = v {
            if !m.contains_key("value") && m.get("status").and_then(Value::as_str) == Some("unknown")
            {
                return (Some(k.to_owned()), Some(v.clone()));
            }
        }
    }
    let vals: Vec<(&Value, &str)> = hits.iter().filter_map(|&(k, v)| Some((scan_num(v)?, k))).collect();
    if vals.len() == hits.len() {
        // Python's max((number, key)): the larger number, compared exactly (two integers past 2**53 that one f64
        // holds differ), then the larger key
        let mut best_idx = 0usize;
        for i in 1..vals.len() {
            let ord = num_cmp(vals[i].0, vals[best_idx].0).unwrap_or(Ordering::Equal);
            if ord == Ordering::Greater || (ord == Ordering::Equal && vals[i].1 > vals[best_idx].1) {
                best_idx = i;
            }
        }
        let top_val = vals[best_idx].0.clone();
        let tk = vals[best_idx].1.to_owned();
        let keys_joined: Vec<&str> = vals.iter().map(|(_, k)| *k).collect();
        let mut m = Map::new();
        m.insert("value".to_owned(), top_val);
        m.insert("status".to_owned(), Value::Str("inferred".to_owned()));
        m.insert(
            "note".to_owned(),
            Value::Str(format!(
                "keys {} match equally: the larger is drawn (no cell timed this form)",
                keys_joined.join(" / ")
            )),
        );
        return (Some(tk), Some(Value::Object(m)));
    }
    (Some(hits[0].0.to_owned()), Some(hits[0].1.clone()))
}

fn strip_policy_mods(x: &str) -> String {
    x.split('.')
        .filter(|p| !is_policy_mod(p))
        .collect::<Vec<_>>()
        .join(".")
}

pub fn scan_pol(table: Option<&Map>, mnemonic: &str) -> (Option<String>, Option<Value>) {
    let (k, v) = scan_kv(table, mnemonic);
    if k.is_some() || table.map_or(true, Map::is_empty) {
        return (k, v);
    }
    let table = table.unwrap();
    let mut back_keys: Vec<String> = Vec::new();
    let mut back_map: HashMap<String, Vec<String>> = HashMap::new();
    for (k_, _) in table.iter() {
        if !k_.starts_with('_') {
            let s = strip_policy_mods(k_);
            if !back_map.contains_key(&s) {
                back_keys.push(s.clone());
            }
            back_map.entry(s).or_default().push(k_.clone());
        }
    }
    let mut dummy = Map::with_capacity(back_keys.len());
    for s in &back_keys {
        dummy.insert(s.clone(), Value::Str(s.clone()));
    }
    let stripped_mn = strip_policy_mods(mnemonic);
    let (k2, _) = scan_kv(Some(&dummy), &stripped_mn);
    let Some(k2) = k2 else {
        return (None, None);
    };
    let ks = &back_map[&k2];
    if ks.len() == 1 {
        return (Some(ks[0].clone()), table.get(&ks[0]).cloned());
    }
    let mut syn_table = Map::with_capacity(ks.len());
    let mut syn_mn = k2.clone();
    for (i, k_) in ks.iter().enumerate() {
        syn_table.insert(format!("{k2}.{i}"), table.get(k_).cloned().unwrap_or(Value::Null));
        syn_mn.push('.');
        syn_mn.push_str(&i.to_string());
    }
    let (tk, mut tv) = scan_kv(Some(&syn_table), &syn_mn);
    if let Some(Value::Object(ref mut m)) = tv {
        if m.get("note")
            .and_then(Value::as_str)
            .map_or(false, |s| s.contains("match equally"))
        {
            m.insert(
                "note".to_owned(),
                Value::Str(format!(
                    "keys {} match equally: the larger is drawn (no cell timed this form)",
                    ks.join(" / ")
                )),
            );
        }
    }
    let out_k = tk.and_then(|t| {
        t.rsplit_once('.')
            .and_then(|(_, idx_s)| idx_s.parse::<usize>().ok())
            .and_then(|idx| ks.get(idx).cloned())
    });
    (out_k, tv)
}

pub fn forms_cap(forms: Option<&Value>, root: &str, mods: &[&str]) -> (Option<String>, Option<String>) {
    let Some(forms) = forms else {
        return (None, None);
    };
    let names: Vec<(&str, Option<&str>)> = match forms {
        Value::Object(m) => m
            .iter()
            .filter(|(f, _)| !f.starts_with('_'))
            .map(|(f, v)| (f.as_str(), v.as_str()))
            .collect(),
        Value::Array(a) => a
            .iter()
            .filter_map(Value::as_str)
            .filter(|f| !f.starts_with('_'))
            .map(|f| (f, None))
            .collect(),
        _ => return (None, None),
    };
    if let Value::Object(m) = forms {
        if m.get("_exact").map_or(false, Value::truthy) {
            let mut mn = String::from(root);
            for mod_s in mods {
                mn.push('.');
                mn.push_str(mod_s);
            }
            if let Some((_, st)) = names.iter().find(|(f, _)| *f == mn) {
                return (st.map(str::to_owned), Some(mn));
            }
            return (Some("inferred".to_owned()), None);
        }
    }
    let hit: Vec<(&str, Option<&str>)> = names
        .into_iter()
        .filter(|(f, _)| form_match(f, root, mods))
        .collect();
    if hit.is_empty() {
        return (Some("inferred".to_owned()), None);
    }
    let rank_of = |x: &str| -> (bool, usize) { (!x.ends_with('*'), x.split('.').count()) };
    let top = hit.iter().map(|(x, _)| rank_of(x)).max().unwrap();
    let best: Vec<(&str, Option<&str>)> = hit
        .into_iter()
        .filter(|(x, _)| rank_of(x) == top)
        .collect();
    if !matches!(forms, Value::Object(_)) {
        return (None, Some(best[0].0.to_owned()));
    }
    let &(f, st) = best
        .iter()
        .min_by_key(|(_, st)| st_rank(*st))
        .unwrap();
    (st.map(str::to_owned), Some(f.to_owned()))
}

pub fn capped(mut prov: Map, cap: Option<&str>, note: &str) -> Map {
    if let Some(c) = cap {
        let cur = prov.get("status").and_then(Value::as_str);
        if st_rank(Some(cur.unwrap_or(""))) > st_rank(Some(c)) {
            prov.insert("status".to_owned(), Value::Str(c.to_owned()));
            prov.insert("note".to_owned(), Value::Str(note.to_owned()));
        }
    }
    prov
}

pub fn sig_missing(key: Option<&str>, mnemonic: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let km: HashSet<&str> = key
        .unwrap_or("")
        .split('.')
        .skip(1)
        .collect();
    for m in mnemonic.split('.').skip(1) {
        if is_sig_mod(m) && !km.contains(m) {
            out.insert(m.to_owned());
        }
    }
    out
}

pub fn policy_prov(key: Option<&str>, mnemonic: &str, prov: Map, what: &str) -> Map {
    let Some(key) = key else { return prov };
    let mm: HashSet<&str> = mnemonic.split('.').skip(1).collect();
    let km: HashSet<&str> = key.split('.').skip(1).collect();
    let mut miss: Vec<String> = Vec::new();
    let has_dot = mnemonic.contains('.');
    if !has_dot {
        for &m in &mm {
            if !km.contains(m) && is_policy_mod(m) {
                miss.push(m.to_owned());
            }
        }
    } else {
        for &m in &mm {
            if !km.contains(m) && is_policy_mod(m) {
                miss.push(m.to_owned());
            }
        }
        for &k in &km {
            if !mm.contains(k) && is_policy_mod(k) {
                miss.push(k.to_owned());
            }
        }
    }
    for sm in sig_missing(Some(key), mnemonic) {
        if !miss.contains(&sm) {
            miss.push(sm);
        }
    }
    if miss.is_empty() {
        return prov;
    }
    let st = prov.get("status").and_then(Value::as_str);
    if matches!(st, None | Some("unknown") | Some("inferred")) {
        return prov;
    }
    miss.sort();
    let mut out = prov;
    out.insert("status".to_owned(), Value::Str("inferred".to_owned()));
    out.insert(
        "note".to_owned(),
        Value::Str(format!(
            "{what} timed for {key}, not with {}: its value is drawn",
            miss.join(".")
        )),
    );
    out
}

pub fn prov_of(sec: Option<&Value>, own: Option<&Value>) -> Map {
    let mut p = sec
        .and_then(|s| s.get("_prov"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_else(Map::new);
    if let Some(own) = own {
        for k in ["status", "note"] {
            if let Some(v) = own.get(k) {
                if !v.is_null() {
                    p.insert(k.to_owned(), v.clone());
                }
            }
        }
        if let Some(src) = own.get("source") {
            if src.truthy() {
                if let Value::Object(_) = src {
                    p.insert("source".to_owned(), src.clone());
                } else {
                    let mut base = p
                        .get("source")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_else(Map::new);
                    base.insert("record".to_owned(), src.clone());
                    p.insert("source".to_owned(), Value::Object(base));
                }
            }
        }
    }
    p
}

pub fn num_of(x: &Value, prov: &Map) -> Result<(Value, Map), StoreError> {
    if let Value::Object(m) = x {
        let mut p = prov.clone();
        for k in ["status", "note", "from", "rule"] {
            if let Some(v) = m.get(k) {
                if !v.is_null() {
                    p.insert(k.to_owned(), v.clone());
                }
            }
        }
        if let Some(src) = m.get("source") {
            if src.truthy() {
                // Python's dict(prov's source or {}, **source) raises on a source, or a set base, that is not an
                // object
                let base = p.get("source").filter(|b| b.truthy());
                let (Some(sm), None | Some(Value::Object(_))) = (src.as_object(), base) else {
                    return Err(law_refusal("a field's source, or its section's, that is not an object"));
                };
                let mut merged = base.and_then(Value::as_object).cloned().unwrap_or_else(Map::new);
                for (sk, sv) in sm.iter() {
                    merged.insert(sk.clone(), sv.clone());
                }
                p.insert("source".to_owned(), Value::Object(merged));
            }
        }
        let val = m.get("value").cloned().unwrap_or(Value::Null);
        if val.is_null() {
            p.insert("known".to_owned(), Value::Bool(true));
        }
        return Ok((val, p));
    }
    Ok((x.clone(), prov.clone()))
}

pub fn field_val(value: Value, unit: &str, prov: &Map) -> Value {
    let neg_num = match &value {
        Value::Int(i) => *i < 0,
        Value::Float(f) => *f < 0.0,
        _ => false,
    };
    if value.is_null() || neg_num {
        let mut out = Map::with_capacity(4);
        out.insert("status".to_owned(), Value::Str("unknown".to_owned()));
        out.insert("unit".to_owned(), Value::Str(unit.to_owned()));
        if prov.get("known").map_or(false, Value::truthy) {
            out.insert("known".to_owned(), Value::Bool(true));
            if let Some(n) = prov.get("note") {
                if n.truthy() {
                    out.insert("note".to_owned(), n.clone());
                }
            }
        }
        return Value::Object(out);
    }
    let st = prov
        .get("status")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let mut out = Map::with_capacity(8);
    out.insert("value".to_owned(), value);
    out.insert("unit".to_owned(), Value::Str(unit.to_owned()));
    out.insert("status".to_owned(), Value::Str(st.to_owned()));
    for k in ["source", "note", "from", "rule", "pipe_provenance"] {
        if let Some(v) = prov.get(k) {
            if !v.is_null() {
                out.insert(k.to_owned(), v.clone());
            }
        }
    }
    Value::Object(out)
}

pub fn unknown_field(unit: Option<&str>) -> Value {
    let mut out = Map::with_capacity(2);
    out.insert("status".to_owned(), Value::Str("unknown".to_owned()));
    if let Some(u) = unit {
        out.insert("unit".to_owned(), Value::Str(u.to_owned()));
    }
    Value::Object(out)
}

pub fn contract_of<'a>(e: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut cur: Option<&Value> = Some(e);
    for &k in path {
        cur = match cur {
            Some(Value::Object(m)) => m.get(k),
            Some(Value::Array(a)) => {
                if !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()) {
                    k.parse::<usize>().ok().and_then(|idx| a.get(idx))
                } else {
                    None
                }
            }
            _ => None,
        };
        if cur.is_none() {
            break;
        }
    }
    if let Some(c) = cur.and_then(|o| o.get("contract")) {
        if matches!(c, Value::Object(_)) {
            return Some(c);
        }
    }
    for &sec in CONTRACT_SECTIONS {
        if path.len() >= sec.len() && &path[..sec.len()] == sec {
            let mut m = Some(e);
            for &sk in sec {
                m = m.and_then(|o| o.get(sk));
            }
            let rest = path[sec.len()..].join(".");
            if let Some(c) = m
                .and_then(|o| o.get("_contract"))
                .and_then(|cm| cm.get(&rest))
            {
                if matches!(c, Value::Object(_)) {
                    return Some(c);
                }
            }
            return None;
        }
    }
    None
}

pub fn contract_fields(e: &Value, path: Option<&[&str]>) -> Map {
    if !matches!(e.get("_contract"), Some(Value::Object(_))) {
        return Map::new();
    }
    let mut out = Map::with_capacity(2);
    let Some(path) = path else {
        out.insert("contract".to_owned(), Value::Null);
        let mut src = Map::with_capacity(1);
        src.insert(
            "reason".to_owned(),
            Value::Str("not a law spacing (no contract)".to_owned()),
        );
        out.insert("contract_source".to_owned(), Value::Object(src));
        return out;
    };
    let law_path = path.join(".");
    let Some(c) = contract_of(e, path) else {
        out.insert("contract".to_owned(), Value::Null);
        let mut src = Map::with_capacity(2);
        src.insert("law".to_owned(), Value::Str(law_path));
        src.insert(
            "reason".to_owned(),
            Value::Str("the law holds no contract for this item".to_owned()),
        );
        out.insert("contract_source".to_owned(), Value::Object(src));
        return out;
    };
    let mut src = Map::with_capacity(6);
    src.insert("law".to_owned(), Value::Str(law_path));
    src.insert(
        "tier".to_owned(),
        c.get("source").cloned().unwrap_or(Value::Null),
    );
    if let Some(cm) = c.as_object() {
        for (k, v) in cm.iter() {
            if k != "value" && k != "source" && !v.is_null() {
                src.insert(k.clone(), v.clone());
            }
        }
    }
    out.insert(
        "contract".to_owned(),
        c.get("value").cloned().unwrap_or(Value::Null),
    );
    out.insert("contract_source".to_owned(), Value::Object(src));
    out
}

fn merge_contract_fields(field_obj: &mut Value, cf: Map) {
    if cf.is_empty() {
        return;
    }
    if let Value::Object(ref mut m) = field_obj {
        for (k, v) in cf.entries {
            m.insert(k, v);
        }
    }
}

pub fn catalog_entry(cat: Option<&CatalogDoc>, mnemonic: &str) -> Option<Value> {
    let cat = cat?;
    if let Some(v) = cat.get_direct(mnemonic) {
        return Some(v.clone());
    }
    let mut parts = mnemonic.split('.');
    let root = parts.next().unwrap_or("");
    let mods: Vec<&str> = parts.collect();
    let indices = cat.by_root.get(root)?;
    let mut best: Option<(usize, bool)> = None;
    let mut best_idx: Option<usize> = None;
    let mut have: HashMap<&str, usize> = HashMap::new();
    for &m in &mods {
        *have.entry(m).or_insert(0) += 1;
    }
    for &idx in indices {
        let k = &cat.entries[idx].0;
        let mut kp_iter = k.split('.');
        let k_root = kp_iter.next().unwrap_or("");
        if k_root != root {
            continue;
        }
        let k_mods: Vec<&str> = kp_iter.collect();
        let mut need: HashMap<&str, usize> = HashMap::new();
        let mut ok = true;
        for &km in &k_mods {
            let cnt = need.entry(km).or_insert(0);
            *cnt += 1;
            if *cnt > have.get(km).copied().unwrap_or(0) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let rank = (1 + k_mods.len(), in_order(&k_mods, &mods));
        if best.map_or(true, |b| rank > b) {
            best = Some(rank);
            best_idx = Some(idx);
        }
    }
    let ent = best_idx.map(|i| cat.entries[i].1.clone())?;
    let sup = ent.get("superset").and_then(Value::as_object).cloned();
    if let Some(sup) = sup {
        let mut m = match ent {
            Value::Object(om) => om,
            _ => return None,
        };
        for (dst, src_k) in [
            ("pipe", "pipe"),
            ("pipe_raw", "pipe_raw"),
            ("pipe_label", "pipe_label"),
            ("status", "status"),
            ("pipe_evidence", "pipe_evidence"),
        ] {
            m.insert(
                dst.to_owned(),
                sup.get(src_k).cloned().unwrap_or(Value::Null),
            );
        }
        let mut pp = m
            .get("pipe_provenance")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_else(Map::new);
        pp.insert("basis".to_owned(), Value::Str("undecided".to_owned()));
        pp.insert("assumed".to_owned(), Value::Bool(true));
        pp.insert(
            "text".to_owned(),
            sup.get("note").cloned().unwrap_or(Value::Null),
        );
        m.insert("pipe_provenance".to_owned(), Value::Object(pp));
        for k_ in [
            "pipe_corrected",
            "law_label",
            "superset",
            "pipe_port",
            "subpipe",
            "subpipe_detail",
            "subpipe_source",
        ] {
            m.remove(k_);
        }
        return Some(Value::Object(m));
    }
    Some(ent)
}

fn catalog_prov(ent: &Value, arch: &str, what: &str) -> Map {
    let st = ent
        .get("status")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let ev_key = format!("{what}_evidence");
    let ev = ent
        .get(&ev_key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("none");
    let detail = ent
        .get("evidence_detail")
        .and_then(Value::as_str)
        .unwrap_or("");
    let seed = what == "peak" && detail.contains("seed hypothesis");
    let status = if st.starts_with("inherited") {
        "inherited"
    } else if !st.starts_with("measured") {
        "unknown"
    } else if (ev == "measured" || ev == "confirmed") && !seed {
        "measured"
    } else if ev == "bound" {
        "inferred"
    } else if what == "pipe" && ev == "none" {
        "inferred"
    } else {
        "unknown"
    };
    let mut src = Map::with_capacity(2);
    src.insert(
        "record".to_owned(),
        Value::Str(format!("schemas/{arch}/pipes.json (status {st}, {what}_evidence {ev})")),
    );
    src.insert(
        "method".to_owned(),
        if detail.is_empty() {
            Value::Null
        } else {
            Value::Str(detail.to_owned())
        },
    );
    let mut out = Map::with_capacity(3);
    out.insert("status".to_owned(), Value::Str(status.to_owned()));
    out.insert("source".to_owned(), Value::Object(src));
    out.insert("note".to_owned(), Value::Str(format!("the pipe catalog: {st}")));
    out
}

#[inline]
fn unit_family(u: Option<&str>) -> Option<&str> {
    match u {
        Some("fma" | "fmaheavy" | "fmalite") => Some("fma"),
        other => other,
    }
}

pub fn pipe_label_field(ent: Option<&Value>, arch: &str) -> Value {
    let Some(ent) = ent else {
        return unknown_field(None);
    };
    let Some(pipe_label) = ent.get("pipe_label").and_then(Value::as_str) else {
        return unknown_field(None);
    };
    let pv = ent.get("pipe_provenance").and_then(Value::as_object);
    let basis = pv.and_then(|m| m.get("basis")).and_then(Value::as_str);
    let confirmed = pv
        .and_then(|m| m.get("confirmed"))
        .map_or(false, Value::truthy);
    let status = if confirmed && matches!(basis, Some("identical" | "inherited" | "undecided")) {
        "inherited"
    } else if pv.map_or(false, |m| {
        !m.is_empty() && !m.get("assumed").map_or(true, Value::truthy)
    }) {
        "measured"
    } else if matches!(basis, Some("inherited" | "undecided")) {
        basis.unwrap()
    } else if basis == Some("identical") {
        "inherited"
    } else {
        "assumed"
    };
    let pipe_raw_val = ent.get("pipe");
    let pipe_str = pipe_raw_val.and_then(Value::as_str).unwrap_or("");
    let pipe_short = pipe_str.strip_prefix("pipe_").unwrap_or(pipe_str);
    let pipe_repr = match pipe_raw_val {
        Some(Value::Str(s)) => s.clone(),
        Some(Value::Null) | None => "None".to_owned(),
        Some(other) => format!("{other:?}"),
    };
    let subpipe_repr = match ent.get("subpipe") {
        Some(Value::Str(s)) => s.clone(),
        Some(Value::Null) | None => "None".to_owned(),
        Some(other) => format!("{other:?}"),
    };
    let mut src = Map::with_capacity(1);
    src.insert(
        "record".to_owned(),
        Value::Str(format!(
            "schemas/{arch}/pipes.json (pipe {pipe_repr}, subpipe {subpipe_repr})"
        )),
    );
    let mut out = Map::with_capacity(10);
    out.insert("value".to_owned(), Value::Str(pipe_label.to_owned()));
    out.insert("unit".to_owned(), Value::Str("label".to_owned()));
    out.insert("status".to_owned(), Value::Str(status.to_owned()));
    out.insert("shown".to_owned(), Value::Str(pipe_label.to_owned()));
    out.insert("pipe".to_owned(), Value::Str(pipe_short.to_owned()));
    out.insert("source".to_owned(), Value::Object(src));
    if let Some(pv_map) = pv {
        if let Some(txt) = pv_map.get("text") {
            if txt.truthy() {
                out.insert("note".to_owned(), txt.clone());
            }
        }
        if !pv_map.is_empty() {
            out.insert("pipe_provenance".to_owned(), Value::Object(pv_map.clone()));
        }
    }
    for k in ["subpipe", "subpipe_detail", "subpipe_source"] {
        if let Some(v) = ent.get(k) {
            if v.truthy() {
                out.insert(k.to_owned(), v.clone());
            }
        }
    }
    if let Some(Value::Str(port)) = ent.get("pipe_port") {
        if !port.is_empty() {
            out.insert("port".to_owned(), Value::Str(port.clone()));
        }
    }
    Value::Object(out)
}

#[inline]
pub fn weaker_status(a: Option<&str>, b: Option<&str>) -> Option<&'static str> {
    fn intern(s: &str) -> &'static str {
        match s {
            "CONFIRMED" => "CONFIRMED",
            "measured" => "measured",
            "inferred" => "inferred",
            "inherited" => "inherited",
            "assumed" => "assumed",
            "nvidia" => "nvidia",
            _ => "unknown",
        }
    }
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(intern(x)),
        (Some(x), Some(y)) => {
            if st_rank(Some(x)) <= st_rank(Some(y)) {
                Some(intern(x))
            } else {
                Some(intern(y))
            }
        }
    }
}

fn weaker_status_owned(a: Option<&str>, b: Option<&str>) -> Option<String> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x.to_owned()),
        (Some(x), Some(y)) => {
            if st_rank(Some(x)) <= st_rank(Some(y)) {
                Some(x.to_owned())
            } else {
                Some(y.to_owned())
            }
        }
    }
}

fn fp64_bubble(
    br: &Value,
    root: &str,
    text: Option<&str>,
) -> (Option<Value>, Option<String>, Option<String>) {
    let Some(text) = text.filter(|t| !t.is_empty()) else {
        return (None, None, None);
    };
    let Some(kinds) = fp64_bubble_kinds(text) else {
        return (
            None,
            Some("inferred".to_owned()),
            Some(format!(
                "{root} with a constant-bank or unrecognised source: not timed; the register form's value"
            )),
        );
    };
    if kinds.is_empty() {
        return (None, None, None);
    }
    let timed = br
        .get("operands")
        .and_then(|o| o.get(root))
        .and_then(Value::as_object);
    let what = kinds
        .iter()
        .map(|(k, pos)| format!("{k} in {pos}"))
        .collect::<Vec<_>>()
        .join(" and ");
    let base_val = br.get("value").and_then(|v| v.get(root)).cloned();
    if kinds.len() == 1 {
        let (kd, pos) = kinds[0];
        let pos_s = pos.to_string();
        let matched = timed
            .and_then(|tm| tm.get(kd))
            .and_then(Value::as_array)
            .map_or(false, |arr| arr.iter().any(|x| x.as_str() == Some(&pos_s)));
        if matched {
            return (base_val, None, None);
        }
        let timed_desc = timed
            .map(|tm| {
                tm.iter()
                    .map(|(k, v)| {
                        let ps = v
                            .as_array()
                            .map(|a| {
                                a.iter()
                                    .filter_map(Value::as_str)
                                    .collect::<Vec<_>>()
                                    .join("/")
                            })
                            .unwrap_or_default();
                        format!("{k} in {ps}")
                    })
                    .collect::<Vec<_>>()
                    .join("; ")
            })
            .unwrap_or_default();
        return (
            base_val,
            Some("inferred".to_owned()),
            Some(format!(
                "{root} with {what}: not timed (timed: {timed_desc}); the value of the timed positions"
            )),
        );
    }
    let two = br.get("two").and_then(|t| t.get(root)).cloned();
    if kinds.len() == 2 {
        if let Some(two_val) = two.filter(|v| !v.is_null()) {
            let mut t2: Vec<(&str, char)> = br
                .get("two_operands")
                .and_then(|t| t.get(root))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| {
                            let a = x.as_array()?;
                            let k = a.first()?.as_str()?;
                            let p = a.get(1)?.as_str()?.chars().next()?;
                            Some((k, p))
                        })
                        .collect()
                })
                .unwrap_or_default();
            t2.sort_unstable();
            let mut skinds = kinds.clone();
            skinds.sort_unstable();
            if skinds == t2 {
                return (Some(two_val), None, None);
            }
            let t2_desc = t2
                .iter()
                .map(|(k, p)| format!("{k} in {p}"))
                .collect::<Vec<_>>()
                .join(" and ");
            return (
                Some(two_val),
                Some("inferred".to_owned()),
                Some(format!(
                    "{root} with {what}: not timed (timed: {t2_desc}); the timed two-source value"
                )),
            );
        }
    }
    (
        base_val,
        Some("inferred".to_owned()),
        Some(format!(
            "{root} with {what}: not timed; the one-source value, an upper bound (each source not fetched frees the barrier earlier)"
        )),
    )
}

fn guard_off(
    e: &Value,
    mnemonic: &str,
    units: Option<&[Value]>,
    text: Option<&str>,
) -> ((Value, Map), (Value, Map)) {
    let mut none = Map::with_capacity(2);
    none.insert("status".to_owned(), Value::Str("unknown".to_owned()));
    none.insert(
        "note".to_owned(),
        Value::Str("no guard-off release was measured for this form".to_owned()),
    );
    let units_obj = e.get("units");
    for u_val in units.unwrap_or(&[]) {
        let Some(u) = u_val.as_str() else { continue };
        let ud = units_obj.and_then(|uo| uo.get(u));
        let Some(go) = ud.and_then(|d| d.get("guard_off")) else {
            continue;
        };
        let Some(go_val) = go.get("value").and_then(Value::as_object) else {
            continue;
        };
        let Some(ent) = go_val.get(mnemonic) else {
            continue;
        };
        if !matches!(ent, Value::Object(_)) {
            continue;
        }
        let root = mnemonic.split('.').next().unwrap_or("");
        if let Some(t) = text.filter(|s| !s.is_empty()) {
            if !guard_off_sources_timed(root, t, ent) {
                let mut n_ = none.clone();
                let desc = if let Some(srs) = ent.get("srs").and_then(Value::as_array) {
                    if !srs.is_empty() {
                        let joined = srs
                            .iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join(" / ");
                        format!("special register {joined}")
                    } else {
                        "register operands, a register address".to_owned()
                    }
                } else {
                    "register operands, a register address".to_owned()
                };
                n_.insert(
                    "note".to_owned(),
                    Value::Str(format!(
                        "the guard-off release was timed with other sources ({desc}): not this form's"
                    )),
                );
                return ((Value::Null, n_.clone()), (Value::Null, n_));
            }
        }
        let mut p_ = prov_of(ud, Some(go));
        if let Some(st) = ent.get("status").and_then(Value::as_str) {
            if !st.is_empty() {
                p_.insert("status".to_owned(), Value::Str(st.to_owned()));
            }
        }
        let w = ent.get("write").cloned().unwrap_or(Value::Null);
        let wp = if matches!(w, Value::Int(_) | Value::Float(_)) {
            p_.clone()
        } else {
            none.clone()
        };
        let r = ent.get("read").cloned().unwrap_or(Value::Null);
        let rp = if matches!(r, Value::Int(_) | Value::Float(_)) {
            p_
        } else {
            none
        };
        return ((w, wp), (r, rp));
    }
    ((Value::Null, none.clone()), (Value::Null, none))
}

pub fn producer_pairs(pr: &Value, mnemonic: &str) -> (HashMap<String, Value>, HashMap<String, String>) {
    let root = mnemonic.split('.').next().unwrap_or("");
    let mut vals: HashMap<String, Value> = HashMap::new();
    let mut keys: HashMap<String, String> = HashMap::new();
    if let Some(dpp) = pr.get("data_producer_pairs").and_then(Value::as_object) {
        for (k, y) in dpp.iter() {
            let (kp, kc) = match k.split_once('|') {
                Some((a, b)) => (a, b),
                None => (k.as_str(), ""),
            };
            let existing_prod = keys
                .get(kc)
                .map(|ek| ek.split_once('|').map_or(ek.as_str(), |(a, _)| a));
            if kp == mnemonic || (kp == root && existing_prod != Some(mnemonic)) {
                vals.insert(kc.to_owned(), y.clone());
                keys.insert(kc.to_owned(), k.clone());
            }
        }
    }
    (vals, keys)
}

pub fn producer_status(pr: &Value, root: &str, mods: &[&str]) -> Option<String> {
    let mp = pr.get("measured_producers").and_then(Value::as_array)?;
    if mp.is_empty() {
        return None;
    }
    let hit: Vec<&str> = mp
        .iter()
        .filter_map(Value::as_str)
        .filter(|f| form_match(f, root, mods))
        .collect();
    if hit.is_empty() {
        return Some("inferred".to_owned());
    }
    let ist = pr
        .get("_item_status")
        .and_then(|x| x.get("measured_producers"))
        .and_then(Value::as_object);
    let mut sts: Vec<&str> = Vec::new();
    if let Some(ist) = ist {
        for &f in &hit {
            if let Some(st) = ist.get(f).and_then(Value::as_str) {
                sts.push(st);
            }
        }
    }
    if !sts.is_empty() && sts.len() == hit.len() {
        let best = sts.into_iter().min_by_key(|x| st_rank(Some(x))).unwrap();
        return Some(best.to_owned());
    }
    None
}

pub fn upred_result_from_e(e: &Value, mnemonic: &str) -> Result<Map, StoreError> {
    let mut out = Map::with_capacity(4);
    let empty_prov = Map::new();
    let Some(up) = e.get("upredicate").and_then(Value::as_object) else {
        for k in ["data", "chain", "bra", "guard"] {
            out.insert(k.to_owned(), field_val(Value::Null, "cy", &empty_prov));
        }
        return Ok(out);
    };
    let up_val = Value::Object(up.clone());
    let pp = prov_of(Some(&up_val), None);
    let mut parts = mnemonic.split('.');
    let root = parts.next().unwrap_or("");
    let mods: Vec<&str> = parts.collect();
    let voteu_obj = if root == "VOTEU" {
        up.get("voteu").and_then(Value::as_object)
    } else {
        None
    };
    let src = voteu_obj.unwrap_or(up);
    // unset, falsy or a list of names: the law's load refuses any other shape (store.rs law_shape_problem)
    let mp: Vec<&str> = up
        .get("measured_producers")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let bound = !mp.is_empty() && !mp.iter().any(|f| form_match(f, root, &mods));
    for k in ["data", "chain", "bra", "guard"] {
        // an explicit null is a read the row does not name, as Python's src.get(k) is None says
        let x_opt = src.get(k).filter(|x| !x.is_null());
        let (v, mut p) = if x_opt.is_none() && voteu_obj.is_some() {
            let x = up.get(k);
            let (v, mut p) = match x {
                Some(xv) => num_of(xv, &pp)?,
                None => (Value::Null, pp.clone()),
            };
            p.insert("status".to_owned(), Value::Str("inferred".to_owned()));
            p.insert(
                "note".to_owned(),
                Value::Str(
                    "VOTEU was not measured for this read: the section's value (UISETP) is drawn"
                        .to_owned(),
                ),
            );
            (v, p)
        } else {
            match x_opt {
                Some(xv) => num_of(xv, &pp)?,
                None => (Value::Null, pp.clone()),
            }
        };
        if bound && !v.is_null() {
            p.insert("status".to_owned(), Value::Str("inferred".to_owned()));
            p.insert(
                "note".to_owned(),
                Value::Str(format!("measured with {} producers", mp.join(" / "))),
            );
        }
        let mut fld = field_val(v, "cy", &p);
        let own = voteu_obj.is_some() && x_opt.is_some();
        let cpath: &[&str] = if own {
            &["upredicate", "voteu", k]
        } else {
            &["upredicate", k]
        };
        merge_contract_fields(&mut fld, contract_fields(e, Some(cpath)));
        out.insert(k.to_owned(), fld);
    }
    Ok(out)
}

pub fn identical_for<'a>(
    idn_doc: Option<&'a IdenticalDoc>,
    law_doc: &LawDoc,
    arch: &str,
    mnemonic: &str,
) -> Option<IdenticalEntry> {
    let e = idn_doc?.archs.get(arch)?;
    if e.donor == arch {
        return None;
    }
    let mut parts = mnemonic.split('.');
    let rt = parts.next().unwrap_or("");
    let mut mods: Vec<&str> = parts.collect();
    let mut out = e.clone();
    if !e.unchanged.contains(rt) {
        mods.sort_unstable();
        let key = mods.join(".");
        let sf = e.shared_forms.get(rt)?;
        if !sf.contains(&key) {
            return None;
        }
        out.provenance = format!("identical to {}, form unchanged", e.donor);
    }
    if law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(&out.donor))
        .is_some()
    {
        Some(out)
    } else {
        None
    }
}

fn has_field(f: Option<&Value>) -> bool {
    let Some(m) = f.and_then(Value::as_object) else {
        return false;
    };
    !m.get("value").map_or(true, Value::is_null)
        && m.get("status").and_then(Value::as_str) != Some("unknown")
}

fn donor_own(f: Option<&Value>) -> bool {
    has_field(f)
        && f.and_then(|v| v.get("status"))
            .and_then(Value::as_str)
            != Some("inherited")
}

fn adopt_field(d: &Value, idn: &IdenticalEntry) -> Value {
    let Some(dm) = d.as_object() else {
        return d.clone();
    };
    let st = dm.get("status").and_then(Value::as_str);
    let mut out = Map::with_capacity(dm.len() + 3);
    for (k, v) in dm.iter() {
        if !matches!(k.as_str(), "contract" | "contract_source" | "known") {
            out.insert(k.clone(), v.clone());
        }
    }
    let new_st = if matches!(
        st,
        Some("CONFIRMED" | "measured" | "inferred" | "inherited")
    ) {
        "inherited".to_owned()
    } else {
        st.unwrap_or("unknown").to_owned()
    };
    out.insert("status".to_owned(), Value::Str(new_st));
    out.insert(
        "from".to_owned(),
        Value::Array(vec![Value::Str(idn.donor.clone())]),
    );
    out.insert("rule".to_owned(), Value::Str(idn.provenance.clone()));
    let st_repr = st.unwrap_or("None");
    let note_s = if let Some(dn) = dm.get("note").and_then(Value::as_str).filter(|s| !s.is_empty())
    {
        format!("{}: {}'s value ({} there). {}", idn.provenance, idn.donor, st_repr, dn)
    } else {
        format!("{}: {}'s value ({} there)", idn.provenance, idn.donor, st_repr)
    };
    out.insert("note".to_owned(), Value::Str(note_s));
    if let Some(pp) = dm.get("pipe_provenance").and_then(Value::as_object) {
        let mut np = pp.clone();
        np.insert("basis".to_owned(), Value::Str("identical".to_owned()));
        np.insert("from_arch".to_owned(), Value::Str(idn.donor.clone()));
        np.insert("assumed".to_owned(), Value::Bool(true));
        let pp_txt = match pp.get("text") {
            Some(Value::Str(s)) => s.clone(),
            Some(Value::Null) | None => "None".to_owned(),
            Some(o) => format!("{o:?}"),
        };
        np.insert(
            "text".to_owned(),
            Value::Str(format!("{}; there: {}", idn.provenance, pp_txt)),
        );
        out.insert("pipe_provenance".to_owned(), Value::Object(np));
    }
    Value::Object(out)
}

pub fn diverged(own: &Value, donor: &Value, idn: &IdenticalEntry) -> bool {
    if idn.diverged.is_empty() {
        return false;
    }
    for x in [own, donor] {
        if let Some(p) = x.get("pipe").and_then(|v| v.get("value")).and_then(Value::as_str) {
            if idn.diverged.contains(p) {
                return true;
            }
        }
        if let Some(u) = x
            .get("units")
            .and_then(|v| v.get("value"))
            .and_then(Value::as_array)
        {
            if u.iter()
                .filter_map(Value::as_str)
                .any(|s| idn.diverged.contains(s))
            {
                return true;
            }
        }
    }
    false
}

pub fn same_model(merged: &Value, own: &Value, donor: &Value) -> bool {
    let mp = merged.get("pipe").and_then(|v| v.get("value"));
    let dp = donor.get("pipe").and_then(|v| v.get("value"));
    let ofx = own.get("fixed").map_or(false, Value::truthy);
    let dfx = donor.get("fixed").map_or(false, Value::truthy);
    mp == dp && ofx == dfx
}

pub fn take_latencies(
    out: &mut Map,
    own: &Value,
    donor: &Value,
    idn: &IdenticalEntry,
    names: &[&str],
) -> Vec<String> {
    let mut taken = Vec::new();
    for &f in names {
        let o = own.get(f);
        let d = donor.get(f);
        if !donor_own(d) {
            continue;
        }
        let d = d.unwrap();
        if has_field(o) {
            let o = o.unwrap();
            let o_st = o.get("status").and_then(Value::as_str);
            if !o_st.map_or(false, is_measured_status) && o.get("value") == d.get("value") {
                let adopted = adopt_field(d, idn);
                let a_st = adopted.get("status").and_then(Value::as_str);
                if adopt_rank(a_st) > adopt_rank(o_st) {
                    out.insert(f.to_owned(), adopted);
                    taken.push(f.to_owned());
                }
            }
            continue;
        }
        out.insert(f.to_owned(), adopt_field(d, idn));
        taken.push(f.to_owned());
    }
    taken
}

fn copies_an_assumed_pipe(own: &Value, donor: &Value) -> bool {
    let op = own.get("pipe");
    let dp = donor.get("pipe");
    if own.get("rule").map_or(false, |v| !v.is_null())
        || op.and_then(|v| v.get("status")).and_then(Value::as_str) != Some("inherited")
        || RATE_FIELDS.iter().any(|&f| {
            own.get(f)
                .and_then(|v| v.get("status"))
                .and_then(Value::as_str)
                .map_or(false, is_measured_status)
        })
    {
        return false;
    }
    let shown = dp.and_then(|v| v.get("status")).and_then(Value::as_str) == Some("assumed")
        && op.and_then(|v| v.get("value")) == dp.and_then(|v| v.get("value"));
    let timing = own.get("timing_holds") == Some(&Value::Bool(true))
        && donor.get("timing_holds") == Some(&Value::Bool(false))
        && own.get("timing_units") == donor.get("timing_units");
    shown || timing
}

fn merge_identical(own: Value, donor: &Value, idn: &IdenticalEntry) -> Value {
    let mut out = match own.clone() {
        Value::Object(m) => m,
        _ => return own,
    };
    let mut taken: Vec<String> = Vec::new();
    if diverged(&own, donor, idn) {
        let mut idn_obj = Map::with_capacity(4);
        idn_obj.insert("arch".to_owned(), Value::Str(idn.donor.clone()));
        idn_obj.insert("provenance".to_owned(), Value::Str(idn.provenance.clone()));
        idn_obj.insert("fields".to_owned(), Value::Array(Vec::new()));
        idn_obj.insert("diverged".to_owned(), Value::Bool(true));
        out.insert("identical".to_owned(), Value::Object(idn_obj));
        return Value::Object(out);
    }
    let governs = RATE_FIELDS.iter().any(|&f| {
        own.get(f)
            .and_then(|v| v.get("status"))
            .and_then(Value::as_str)
            .map_or(false, is_measured_status)
    }) || (own.get("rule").map_or(false, |v| !v.is_null()) && has_field(own.get("pipe")));
    if !governs && donor_own(donor.get("pipe")) {
        let opipe = own.get("pipe").and_then(|v| v.get("value"));
        let dpipe = donor.get("pipe").and_then(|v| v.get("value"));
        let whole = has_field(own.get("pipe")) && opipe != dpipe;
        for &f in RATE_FIELDS {
            let d = donor.get(f);
            if donor_own(d) {
                out.insert(f.to_owned(), adopt_field(d.unwrap(), idn));
                taken.push(f.to_owned());
            } else if whole || own.get(f).is_none() {
                if let Some(dv) = d {
                    out.insert(f.to_owned(), dv.clone());
                } else {
                    out.remove(f);
                }
            }
        }
        for &k in RATE_META {
            if let Some(dv) = donor.get(k) {
                out.insert(k.to_owned(), dv.clone());
            } else {
                out.remove(k);
            }
        }
        if out.get("rule_index").map_or(false, |v| !v.is_null()) {
            out.insert("rule_arch".to_owned(), Value::Str(idn.donor.clone()));
        }
    } else if governs
        && own.get("rule").map_or(true, Value::is_null)
        && has_field(own.get("pipe"))
        && donor_own(donor.get("pipe"))
        && own.get("pipe").and_then(|v| v.get("value"))
            == donor.get("pipe").and_then(|v| v.get("value"))
        && own.get("units").and_then(|v| v.get("value"))
            == donor.get("units").and_then(|v| v.get("value"))
    {
        for f in ["busy", "cadence", "peak"] {
            let d = donor.get(f);
            if !has_field(own.get(f))
                && donor_own(d)
                && d.and_then(|v| v.get("status"))
                    .and_then(Value::as_str)
                    .map_or(false, is_measured_status)
            {
                out.insert(f.to_owned(), adopt_field(d.unwrap(), idn));
                taken.push(f.to_owned());
            }
        }
    }
    let out_val_tmp = Value::Object(out.clone());
    if same_model(&out_val_tmp, &own, donor) {
        let xu_div = idn.diverged.contains("xu");
        let names: Vec<&str> = LATENCY_FIELDS
            .iter()
            .copied()
            .filter(|&f| !(f == "raw_far" && xu_div))
            .collect();
        taken.extend(take_latencies(&mut out, &own, donor, idn, &names));
    }
    if taken.iter().any(|s| s == "raw_far") && !out.get("far").map_or(false, Value::truthy) {
        if let Some(dfar) = donor.get("far") {
            out.insert("far".to_owned(), dfar.clone());
        }
    }
    let opl = own.get("pipe_label");
    let dpl = donor.get("pipe_label");
    if matches!(
        opl.and_then(|v| v.get("status")).and_then(Value::as_str),
        Some("inherited" | "assumed")
    ) && dpl.and_then(|v| v.get("status")).and_then(Value::as_str) == Some("measured")
        && dpl.and_then(|v| v.get("shown")) != opl.and_then(|v| v.get("shown"))
    {
        if let Value::Object(mut pl) = adopt_field(dpl.unwrap(), idn) {
            pl.insert(
                "unit".to_owned(),
                dpl.unwrap().get("unit").cloned().unwrap_or(Value::Null),
            );
            pl.insert(
                "shown".to_owned(),
                dpl.unwrap().get("shown").cloned().unwrap_or(Value::Null),
            );
            if let Some(la) = opl.and_then(|v| v.get("law_agrees")) {
                pl.insert("law_agrees".to_owned(), la.clone());
            }
            pl.remove("law_overrides");
            out.insert("pipe_label".to_owned(), Value::Object(pl));
            taken.push("pipe_label".to_owned());
        }
    }
    let mut idn_obj = Map::with_capacity(3);
    idn_obj.insert("arch".to_owned(), Value::Str(idn.donor.clone()));
    idn_obj.insert("provenance".to_owned(), Value::Str(idn.provenance.clone()));
    idn_obj.insert(
        "fields".to_owned(),
        Value::Array(taken.into_iter().map(Value::Str).collect()),
    );
    out.insert("identical".to_owned(), Value::Object(idn_obj));
    Value::Object(out)
}

pub fn resolve_own(
    law_doc: &LawDoc,
    cat: Option<&CatalogDoc>,
    arch: &str,
    mnemonic: &str,
    text: Option<&str>,
    assume_pipe: bool,
) -> Result<Value, StoreError> {
    let empty_e = Value::Object(Map::new());
    let e = law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(arch))
        .unwrap_or(&empty_e);
    let parts: Vec<&str> = mnemonic.split('.').collect();
    let root_ = parts[0];
    let mods = &parts[1..];
    let mut out = Map::with_capacity(28);
    out.insert(
        "calibration".to_owned(),
        e.get("calibration")
            .cloned()
            .unwrap_or_else(|| Value::Str("uncalibrated".to_owned())),
    );
    out.insert("rule".to_owned(), Value::Null);
    out.insert("fixed".to_owned(), Value::Bool(false));

    let (k_idx, r_opt) = rule_for(Some(e), mnemonic);
    let cent = catalog_entry(cat, mnemonic);
    let pm = e.get("pipe_map");
    let mut class_unit_override: Option<Option<String>> = None;

    if let Some(r) = r_opt {
        let pv = prov_of(pm, Some(r));
        let mut units: Vec<Value> = r
            .get("units")
            .and_then(Value::as_array)
            .map(|a| a.to_vec())
            .unwrap_or_default();
        if root_ == "S2R" {
            if let Some(t) = text {
                if let Some(srs) = r.get("adu_srs").and_then(Value::as_array) {
                    if srs
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|s| t.contains(s))
                    {
                        units = vec![Value::Str("adu".to_owned())];
                    }
                }
            }
        }
        let mut cad: Option<Value> = r.get("cadence").cloned().filter(|v| !v.is_null());
        let bub = bubble(r, text);
        if bub == Some(true) {
            cad = r.get("bubble").cloned();
        } else if bub.is_none() {
            cad = None;
        }
        let scope = r
            .get("scope")
            .and_then(Value::as_str)
            .unwrap_or("SMSP");
        // r.get("mode", "one"): an explicit null, or any other value, is the mode the rule names, not "one"
        let mode = r.get("mode").cloned().unwrap_or_else(|| Value::Str("one".to_owned()));
        let one = mode.as_str() == Some("one");
        let mut per = if scope == "SM" {
            "cy/op/SM"
        } else {
            "cy/op/SMSP"
        };
        // Python divides a cadence, and the peak by it: one that is set but not a number raises there, and a bool
        // is 0 or 1 (#6069)
        if cad.as_ref().map_or(false, |c| c.truthy() && !matches!(c, Value::Int(_) | Value::Float(_))) {
            return Err(law_refusal("a pipe-map rule's cadence that is not a number"));
        }
        let mut eff: Option<Value> = match &cad {
            Some(c) if c.truthy() => Some(if one && !units.is_empty() {
                let n = units.len() as f64;
                Value::Float(match c {
                    // Python divides the integer exactly, then rounds once; an f64 holds it exactly up to 2**53
                    Value::Int(i) if i.unsigned_abs() <= 1 << 53 => *i as f64 / n,
                    Value::Float(f) => f / n,
                    _ => return Err(law_refusal("a pipe-map rule's cadence beyond 2**53")),
                })
            } else {
                c.clone()
            }),
            _ => None,
        };
        // an integral float becomes an int (eff.is_integer()), whichever way eff was taken; past 64 bits it refuses,
        // where a cast would saturate
        if let Some(Value::Float(q)) = eff {
            if q.fract() == 0.0 {
                let i = float_to_int(q).ok_or_else(|| law_refusal("a pipe-map rule's cadence beyond 64 bits"))?;
                eff = Some(Value::Int(i));
            }
        }
        let mut share = eff.clone();
        let (wk, wc_opt) = if let Some(wc_tab) = r.get("warp_cadence").and_then(Value::as_object) {
            scan_pol(Some(wc_tab), mnemonic)
        } else {
            (None, None)
        };
        let mut pc = pv.clone();
        let mut wp = pv.clone();
        let wc = if let Some(Value::Object(_)) = &wc_opt {
            let (wv, nwp) = num_of(wc_opt.as_ref().unwrap(), &pv)?;
            wp = nwp;
            Some(wv)
        } else {
            wc_opt
        };
        if let Some(ref wcv) = wc {
            // Python takes a true as the integer 1 here, a cadence of True that libtiming does not carry
            if matches!(wcv, Value::Bool(true)) && bub.is_some() {
                return Err(law_refusal("a warp_cadence of true"));
            }
            if let Some(wf) = wcv.as_num_f64() {
                if wf > 0.0 && bub.is_some() {
                    cad = Some(wcv.clone());
                    eff = Some(wcv.clone());
                    per = "cy/op (one warp)";
                    pc = policy_prov(wk.as_deref(), mnemonic, wp, "the one-warp interval was");
                    let mut miss = sig_missing(wk.as_deref(), mnemonic);
                    miss.remove("64");
                    miss.remove("128");
                    if !miss.is_empty() {
                        cad = None;
                        eff = None;
                        share = None;
                    }
                }
            }
        }
        let mut pu = pv.clone();
        let mut pv_mut = pv.clone();
        if let Some(us) = r.get("units_status").and_then(Value::as_str) {
            if !us.is_empty() {
                pu.insert("status".to_owned(), Value::Str(us.to_owned()));
                if let Some(un_note) = r.get("units_note").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    pu.insert("note".to_owned(), Value::Str(un_note.to_owned()));
                } else if let Some(pvn) = pv.get("note") {
                    pu.insert("note".to_owned(), pvn.clone());
                }
            }
        }
        let mf = r.get("measured_forms");
        // Python falls back to measured_forms when rate_forms is None, an explicit null too
        let rf = r.get("rate_forms").filter(|v| !v.is_null()).or(mf);
        for (key_, forms_opt) in [("measured_forms", mf), ("rate_forms", rf)] {
            let (cap_opt, hit_opt) = forms_cap(forms_opt, root_, mods);
            let Some(cap_) = cap_opt else { continue };
            let what_ = if key_ == "measured_forms" { "pipe" } else { "rate" };
            let cls_name = r.get("class").and_then(Value::as_str).unwrap_or("None");
            let note_ = if let Some(hit_) = hit_opt {
                let fn_ = r
                    .get("forms_note")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("rule note");
                format!("the {cls_name} rule's {what_} for {hit_} rests on {cap_} evidence ({fn_})")
            } else {
                let rforms = r
                    .get("forms")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join(" / ")
                    })
                    .unwrap_or_default();
                let fkeys = match forms_opt {
                    Some(Value::Object(m)) => m
                        .iter()
                        .map(|(k, _)| k.as_str())
                        .collect::<Vec<_>>()
                        .join(" / "),
                    Some(Value::Array(a)) => a
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" / "),
                    _ => String::new(),
                };
                format!(
                    "the {cls_name} rule ({rforms}) was measured with {fkeys}: its {what_} is drawn for this form"
                )
            };
            if key_ == "measured_forms" {
                pu = capped(pu, Some(&cap_), &note_);
                pv_mut = capped(pv_mut, Some(&cap_), &note_);
            } else {
                pc = capped(pc, Some(&cap_), &note_);
            }
        }
        if let Some(cls_s) = r.get("class").and_then(Value::as_str) {
            if let Some(ownr_) = own_exact_rate_forms(arch, cls_s) {
                if !ownr_.contains(&mnemonic) {
                    let mut sorted = ownr_.to_vec();
                    sorted.sort_unstable();
                    pc = capped(
                        pc,
                        Some("inferred"),
                        &format!(
                            "the {cls_s} rule's rate is measured on {}, not on {mnemonic}",
                            sorted.join(" / ")
                        ),
                    );
                }
            }
        }
        out.insert("rule".to_owned(), r.get("class").cloned().unwrap_or(Value::Null));
        out.insert("rule_index".to_owned(), Value::Int(k_idx));
        let first_unit = units.first().cloned().unwrap_or(Value::Null);
        out.insert("units".to_owned(), field_val(Value::Array(units), "units", &pu));
        out.insert("pipe".to_owned(), field_val(first_unit, "unit", &pu));
        out.insert("mode".to_owned(), field_val(mode, "mode", &pu));
        let busy_v = match cad {
            Some(c) if c.truthy() => c,
            _ => Value::Null,
        };
        out.insert("busy".to_owned(), field_val(busy_v, per, &pc));
        out.insert(
            "cadence".to_owned(),
            field_val(eff.unwrap_or(Value::Null), per, &pc),
        );
        out.insert(
            "slots".to_owned(),
            field_val(
                r.get("slots").cloned().unwrap_or(Value::Int(1)),
                "slots",
                &pv_mut,
            ),
        );
        out.insert(
            "subpipe".to_owned(),
            r.get("subpipe").cloned().unwrap_or(Value::Null),
        );
        out.insert(
            "steered_class_b".to_owned(),
            Value::Bool(r.get("steered_class_b").map_or(false, Value::truthy)),
        );
        out.insert(
            "holds_unit".to_owned(),
            r.get("holds").cloned().unwrap_or(Value::Bool(true)),
        );
        if let Some(sh) = share {
            if let Some(sh_f) = sh.as_num_f64() {
                if sh_f != 0.0 {
                    let mut dp = pc.clone();
                    dp.insert("status".to_owned(), Value::Str("inferred".to_owned()));
                    dp.insert(
                        "from".to_owned(),
                        Value::Array(vec![Value::Str("cadence".to_owned())]),
                    );
                    dp.insert(
                        "rule".to_owned(),
                        Value::Str(
                            "peak = 4 SMSPs x one op per cadence (1 / cadence for a per-SM unit); the aggregate across SMSPs is not itself measured".to_owned(),
                        ),
                    );
                    let num = if scope == "SM" { 1.0 } else { 4.0 };
                    let peak = py_round4(num / sh_f);
                    out.insert("peak".to_owned(), field_val(Value::Float(peak), "inst/SM/cy", &dp));
                }
            }
        }
        let ulen = out
            .get("units")
            .and_then(|u| u.get("value"))
            .and_then(Value::as_array)
            .map_or(0, |a| a.len());
        if let Some(st_val @ Value::Object(_)) = r.get("steer") {
            if one && ulen > 1 {
                let (sv, mut sp) = num_of(st_val, &pv_mut)?;
                if let Some(mf_) = st_val.get("measured_forms").and_then(Value::as_array) {
                    let in_mf = mf_.iter().any(|x| x.as_str() == Some(root_));
                    let sp_st = sp.get("status").and_then(Value::as_str);
                    if !in_mf && sp_st.map_or(false, is_measured_status) {
                        sp.insert("status".to_owned(), Value::Str("inferred".to_owned()));
                        sp.insert(
                            "from".to_owned(),
                            Value::Array(vec![Value::Str("steer".to_owned())]),
                        );
                        let cls_s = r.get("class").and_then(Value::as_str).unwrap_or("None");
                        let joined = mf_
                            .iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join(" / ");
                        sp.insert(
                            "rule".to_owned(),
                            Value::Str(format!("the {cls_s} rule's order, measured with {joined}")),
                        );
                    }
                }
                out.insert("steer".to_owned(), field_val(sv, "units", &sp));
            }
        }
        if let Some(se_tab) = r.get("stall_extra").and_then(Value::as_object) {
            if let (_, Some(se)) = scan_kv(Some(se_tab), mnemonic) {
                let (sv, sp) = num_of(&se, &pv_mut)?;
                out.insert("stall_extra".to_owned(), field_val(sv, "cy", &sp));
            }
        }
    } else if let Some(ref c_ent) = cent {
        let mut pp = catalog_prov(c_ent, arch, "pipe");
        let kp = catalog_prov(c_ent, arch, "peak");
        let pipe_str = c_ent.get("pipe").and_then(Value::as_str).unwrap_or("");
        let u = pipe_unit(pipe_str);
        if pp.get("status").and_then(Value::as_str) == Some("unknown")
            && !pipe_str.is_empty()
            && c_ent
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("")
                .starts_with("measured")
        {
            pp.insert("status".to_owned(), Value::Str("unknown".to_owned()));
        }
        let cprov = c_ent.get("pipe_provenance").and_then(Value::as_object);
        let mut timing_obj: Option<(Vec<Value>, bool, Option<String>)> = None;
        if u.map_or(false, is_no_pipe_unit) && c_ent.as_object().map_or(false, |m| m.contains_key("scheduling_pipe")) {
            let tu = c_ent
                .get("scheduling_pipe")
                .and_then(Value::as_str)
                .and_then(pipe_unit);
            let tst = pp.get("status").and_then(Value::as_str).unwrap_or("unknown");
            let t_assumed = tu.is_some() && (tst == "unknown" || assume_pipe);
            let t_shown = if matches!(tst, "measured" | "inherited" | "inferred") || t_assumed {
                tu
            } else {
                None
            };
            let tu_vec = match t_shown {
                Some(s) => vec![Value::Str(s.to_owned())],
                None => Vec::new(),
            };
            let cu = if t_assumed {
                None
            } else {
                t_shown.map(str::to_owned)
            };
            timing_obj = Some((tu_vec, !t_assumed, cu));
        }
        if u.map_or(false, is_no_pipe_unit) {
            if let Some(basis) = cprov.and_then(|m| m.get("basis")).and_then(Value::as_str) {
                if matches!(basis, "no-issue" | "inherited") {
                    pp.insert(
                        "status".to_owned(),
                        Value::Str(
                            if basis == "no-issue" {
                                "measured"
                            } else {
                                "inherited"
                            }
                            .to_owned(),
                        ),
                    );
                    if let Some(txt) = cprov.and_then(|m| m.get("text")) {
                        if txt.truthy() {
                            pp.insert("note".to_owned(), txt.clone());
                        }
                    }
                }
            }
        }
        let pp_st = pp
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let assumed = u.is_some()
            && (pp_st == "unknown" || (assume_pipe && !u.map_or(false, is_no_pipe_unit)));
        if assumed {
            pp.insert("status".to_owned(), Value::Str("assumed".to_owned()));
            let st_s = match c_ent.get("status") {
                Some(Value::Str(s)) => s.clone(),
                Some(Value::Null) | None => "None".to_owned(),
                Some(o) => format!("{o:?}"),
            };
            let pe_s = match c_ent.get("pipe_evidence") {
                Some(Value::Str(s)) => s.clone(),
                Some(Value::Null) | None => "None".to_owned(),
                Some(o) => format!("{o:?}"),
            };
            let mut note = format!(
                "the pipe catalog's assignment (status {st_s}, pipe_evidence {pe_s}): not verified on this arch"
            );
            if assume_pipe {
                note.push_str(", nor where it was copied from");
            }
            pp.insert("note".to_owned(), Value::Str(note));
        }
        let peak_v = c_ent.get("peak_inst_per_sm_cy");
        let kp_st = kp.get("status").and_then(Value::as_str).unwrap_or("unknown");
        let mut cad: Option<i64> = None;
        if !assumed
            && matches!(kp_st, "measured" | "inferred")
            && u.is_some()
            && !u.map_or(false, is_no_pipe_unit)
        {
            if let Some(pk) = peak_v.and_then(Value::as_num_f64) {
                if pk > 0.0 {
                    let num = if u == Some("fp64") { 1.0 } else { 4.0 };
                    // max(1, int(round(x))): an integer past 64 bits refuses, where a cast would saturate
                    let c = float_to_int((num / pk).round_ties_even()).ok_or_else(|| {
                        StoreError::Json(format!(
                            "pipes.json: {arch}'s peak gives a cadence beyond 64 bits, which libtiming does not read"
                        ))
                    })?;
                    cad = Some(c.max(1));
                }
            }
        }
        let per = if u == Some("fp64") {
            "cy/op/SM"
        } else {
            "cy/op/SMSP"
        };
        if let Some(cp_m) = cprov {
            pp.insert("pipe_provenance".to_owned(), Value::Object(cp_m.clone()));
        }
        let final_pp_st = pp.get("status").and_then(Value::as_str).unwrap_or("unknown");
        let shown = if matches!(
            final_pp_st,
            "measured" | "inherited" | "inferred" | "assumed"
        ) {
            u
        } else {
            None
        };
        out.insert(
            "units".to_owned(),
            field_val(
                shown
                    .map(|s| Value::Array(vec![Value::Str(s.to_owned())]))
                    .unwrap_or(Value::Null),
                "units",
                &pp,
            ),
        );
        out.insert(
            "pipe".to_owned(),
            field_val(
                shown.map(|s| Value::Str(s.to_owned())).unwrap_or(Value::Null),
                "unit",
                &pp,
            ),
        );
        out.insert(
            "mode".to_owned(),
            field_val(
                if shown.is_some() {
                    Value::Str("one".to_owned())
                } else {
                    Value::Null
                },
                "mode",
                &pp,
            ),
        );
        let cad_val = cad.map(Value::Int).unwrap_or(Value::Null);
        out.insert("busy".to_owned(), field_val(cad_val.clone(), per, &kp));
        out.insert("cadence".to_owned(), field_val(cad_val, per, &kp));
        out.insert(
            "slots".to_owned(),
            field_val(
                if shown.is_some() {
                    Value::Int(1)
                } else {
                    Value::Null
                },
                "slots",
                &pp,
            ),
        );
        if assumed || u.map_or(false, is_no_pipe_unit) {
            out.insert("holds_unit".to_owned(), Value::Bool(false));
        }
        if let Some((tu_vec, th, cu)) = timing_obj {
            out.insert("timing_units".to_owned(), Value::Array(tu_vec));
            out.insert("timing_holds".to_owned(), Value::Bool(th));
            class_unit_override = Some(cu);
        }
        out.insert(
            "peak".to_owned(),
            field_val(
                if cad.is_some() {
                    peak_v.cloned().unwrap_or(Value::Null)
                } else {
                    Value::Null
                },
                "inst/SM/cy",
                &kp,
            ),
        );
    } else {
        for k in ["units", "pipe", "mode", "busy", "cadence", "slots"] {
            out.insert(k.to_owned(), unknown_field(None));
        }
    }
    if !out.contains_key("peak") {
        out.insert("peak".to_owned(), unknown_field(None));
    }

    let mut pl_ = pipe_label_field(cent.as_ref(), arch);
    let lu_: Vec<String> = if r_opt.is_some() {
        out.get("units")
            .and_then(|u| u.get("value"))
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    if !lu_.is_empty() && !pl_.get("value").map_or(true, Value::is_null) {
        let fam_: HashSet<&str> = lu_
            .iter()
            .filter_map(|u| unit_family(Some(u.as_str())))
            .collect();
        let pl_pipe_fam = unit_family(pl_.get("pipe").and_then(Value::as_str));
        let pl_port_fam = unit_family(pl_.get("port").and_then(Value::as_str));
        let agrees = pl_pipe_fam.map_or(false, |f| fam_.contains(f))
            || pl_port_fam.map_or(false, |f| fam_.contains(f));
        let lp_st = out
            .get("pipe")
            .and_then(|v| v.get("status"))
            .and_then(Value::as_str);
        let lp_val = out.get("pipe").and_then(|v| v.get("value")).cloned();
        let pl_st = pl_.get("status").and_then(Value::as_str).map(str::to_owned);
        if let Value::Object(ref mut plm) = pl_ {
            plm.insert("law_agrees".to_owned(), Value::Bool(agrees));
            if !agrees
                && matches!(lp_st, Some("CONFIRMED" | "measured"))
                && lp_val.as_ref().map_or(false, Value::truthy)
                && pl_st.as_deref() != Some("measured")
            {
                plm.insert("law_overrides".to_owned(), Value::Bool(true));
                plm.insert("shown".to_owned(), lp_val.unwrap());
            }
        }
    }
    out.insert("pipe_label".to_owned(), pl_);

    let units_law = e.get("units");
    let mut unit0: Option<String> = if out
        .get("pipe")
        .and_then(|v| v.get("status"))
        .and_then(Value::as_str)
        != Some("assumed")
    {
        out.get("pipe")
            .and_then(|v| v.get("value"))
            .and_then(Value::as_str)
            .map(str::to_owned)
    } else {
        None
    };
    if let Some(cu) = class_unit_override {
        unit0 = cu;
    }

    let fo = e.get("fixed_overrides");
    let rel = e.get("release");
    let mut ov = scan_kv(
        fo.and_then(|x| x.get("values")).and_then(Value::as_object),
        mnemonic,
    )
    .1;
    if let Some(ref ov_v) = ov {
        if let Some(want_dest) = ov_v.get("dest").and_then(Value::as_str) {
            if !want_dest.is_empty() && dest_kind(text) != Some(want_dest) {
                ov = None;
            }
        }
    }
    let (vk, v_opt) = scan_pol(
        rel.and_then(|x| x.get("values")).and_then(Value::as_object),
        mnemonic,
    );
    let (rk, rr_opt) = scan_pol(
        rel.and_then(|x| x.get("read_values"))
            .and_then(Value::as_object),
        mnemonic,
    );

    let known_pair = |note: String| -> (Value, Map) {
        let mut p = Map::with_capacity(3);
        p.insert("status".to_owned(), Value::Str("unknown".to_owned()));
        p.insert("known".to_owned(), Value::Bool(true));
        p.insert("note".to_owned(), Value::Str(note));
        (Value::Null, p)
    };

    let empty = Map::new();
    let mut f_map: [(&str, (Value, Map)); 10] = [
        ("raw_same", (Value::Null, empty.clone())),
        ("raw_cross", (Value::Null, empty.clone())),
        ("raw_far", (Value::Null, empty.clone())),
        ("raw_d0", (Value::Null, empty.clone())),
        ("raw_d1", (Value::Null, empty.clone())),
        ("raw_acc", (Value::Null, empty.clone())),
        ("pred_data", (Value::Null, empty.clone())),
        ("pred_guard", (Value::Null, empty.clone())),
        ("release", (Value::Null, empty.clone())),
        ("read_release", (Value::Null, empty)),
    ];
    let idx_of = |name: &str| -> usize {
        match name {
            "raw_same" => 0,
            "raw_cross" => 1,
            "raw_far" => 2,
            "raw_d0" => 3,
            "raw_d1" => 4,
            "raw_acc" => 5,
            "pred_data" => 6,
            "pred_guard" => 7,
            "release" => 8,
            "read_release" => 9,
            _ => unreachable!(),
        }
    };
    let mut cp_map: HashMap<&'static str, Vec<String>> = HashMap::new();
    out.insert("far".to_owned(), Value::Null);
    let mut cls_keys: Vec<&'static str> = Vec::new();

    if let Some(ref ov_v) = ov {
        let p0 = prov_of(fo, None);
        f_map[0].1 = ov_v
            .get("lat")
            .map(|x| num_of(x, &p0)).transpose()?
            .unwrap_or_else(|| (Value::Null, p0.clone()));
        f_map[1].1 = ov_v
            .get("latx")
            .map(|x| num_of(x, &p0)).transpose()?
            .unwrap_or_else(|| (Value::Null, p0.clone()));
        if let Some(ok_) = scan_kv(
            fo.and_then(|x| x.get("values")).and_then(Value::as_object),
            mnemonic,
        )
        .0
        {
            cp_map.insert(
                "raw_same",
                vec![
                    "fixed_overrides".to_owned(),
                    "values".to_owned(),
                    ok_.clone(),
                    "lat".to_owned(),
                ],
            );
            cp_map.insert(
                "raw_cross",
                vec![
                    "fixed_overrides".to_owned(),
                    "values".to_owned(),
                    ok_.clone(),
                    "latx".to_owned(),
                ],
            );
            cp_map.insert(
                "raw_far",
                vec![
                    "fixed_overrides".to_owned(),
                    "values".to_owned(),
                    ok_,
                    "latf".to_owned(),
                ],
            );
        }
        if let Some(latf) = ov_v.get("latf") {
            if !latf.is_null() {
                f_map[2].1 = num_of(latf, &p0)?;
                let un_ = units_law.and_then(|u| u.get("uniform"));
                let mut far_m = Map::with_capacity(3);
                far_m.insert("when".to_owned(), Value::Str("variable".to_owned()));
                far_m.insert(
                    "measured".to_owned(),
                    Value::Array(
                        un_.and_then(|u| u.get("far_consumers"))
                            .and_then(Value::as_array)
                            .map(|a| a.to_vec())
                            .unwrap_or_default(),
                    ),
                );
                far_m.insert(
                    "producers".to_owned(),
                    Value::Array(
                        un_.and_then(|u| u.get("far_producers"))
                            .and_then(Value::as_array)
                            .map(|a| a.to_vec())
                            .unwrap_or_default(),
                    ),
                );
                out.insert("far".to_owned(), Value::Object(far_m));
            }
        }
        out.insert("fixed".to_owned(), Value::Bool(true));
    } else if v_opt.is_some() || rr_opt.is_some() {
        let p0 = prov_of(rel, None);
        for (name_, k_opt, x0_opt) in [
            ("release", vk.as_deref(), v_opt.as_ref()),
            ("read_release", rk.as_deref(), rr_opt.as_ref()),
        ] {
            let Some(x0) = x0_opt else { continue };
            let mut miss = sig_missing(k_opt, mnemonic);
            miss.remove("64");
            miss.remove("128");
            if !miss.is_empty() {
                let mut ms: Vec<String> = miss.into_iter().collect();
                ms.sort();
                f_map[idx_of(name_)].1 = known_pair(format!(
                    "not timed: {} was, not with {}",
                    k_opt.unwrap_or("None"),
                    ms.join(".")
                ));
                continue;
            }
            let (x_, p_) = num_of(x0, &p0)?;
            let what = format!("the {} was", name_.replace('_', " "));
            f_map[idx_of(name_)].1 = (x_, policy_prov(k_opt, mnemonic, p_, &what));
        }
        let br_opt = units_law
            .and_then(|u| u.get("fp64"))
            .and_then(|f| f.get("bubble_release"));
        if let Some(br_) = br_opt.filter(|b| matches!(b, Value::Object(_))) {
            if br_.get("value").and_then(|v| v.get(root_)).is_some()
                && !f_map[8].1 .0.is_null()
            {
                let (bv_, bst_, bnote_) = fp64_bubble(br_, root_, text);
                let had_bv = bv_.is_some();
                if let Some(bv) = bv_ {
                    let (_, p_) = num_of(br_, &prov_of(units_law.and_then(|u| u.get("fp64")), None))?;
                    let mut np = p_;
                    let merged_st = weaker_status_owned(
                        f_map[8].1 .1.get("status").and_then(Value::as_str),
                        np.get("status").and_then(Value::as_str),
                    );
                    if let Some(ms) = merged_st {
                        np.insert("status".to_owned(), Value::Str(ms));
                    }
                    f_map[8].1 = (bv, np);
                }
                if let Some(ref bst) = bst_ {
                    let cur_st = f_map[8].1 .1.get("status").and_then(Value::as_str);
                    if let Some(ms) = weaker_status_owned(cur_st, Some(bst.as_str())) {
                        f_map[8].1 .1.insert("status".to_owned(), Value::Str(ms));
                    }
                    if let Some(bn) = bnote_ {
                        f_map[8].1 .1.insert("note".to_owned(), Value::Str(bn));
                    } else {
                        f_map[8].1 .1.insert("note".to_owned(), Value::Null);
                    }
                }
                if (had_bv || bst_.is_some()) && !f_map[9].1 .0.is_null() {
                    let cur_st = f_map[9].1 .1.get("status").and_then(Value::as_str);
                    if let Some(ms) = weaker_status_owned(cur_st, Some("inferred")) {
                        f_map[9].1 .1.insert("status".to_owned(), Value::Str(ms));
                    }
                    f_map[9].1 .1.insert(
                        "note".to_owned(),
                        Value::Str(format!(
                            "{root_}'s read release was timed with register sources; with this source list it is not timed: the register form's value, an upper bound"
                        )),
                    );
                }
            }
        }
    } else if is_mma_root(root_)
        && units_law.and_then(|u| u.get("tensor")).map_or(false, Value::truthy)
        && !{
            let t = units_law.unwrap().get("tensor").unwrap();
            if let Some(mf) = t.get("measured_forms").and_then(Value::as_array) {
                mf.iter()
                    .filter_map(Value::as_str)
                    .any(|f| form_match(f, root_, mods))
            } else {
                form_match(root_, root_, mods)
            }
        }
    {
        let kp = known_pair("this MMA form's result timing is not measured (units.tensor.measured_forms)".to_owned());
        f_map[3].1 = kp.clone();
        f_map[4].1 = kp.clone();
        f_map[0].1 = kp.clone();
        f_map[1].1 = kp;
    } else if is_mma_root(root_)
        && units_law.and_then(|u| u.get("tensor")).map_or(false, Value::truthy)
    {
        let t = units_law.unwrap().get("tensor").unwrap();
        let p0 = prov_of(Some(t), None);
        if mma_d_type(mnemonic) == Some("F16") && t.get("f16_d").map_or(false, Value::truthy) {
            let f16d = num_of(t.get("f16_d").unwrap(), &p0)?;
            f_map[3].1 = f16d.clone();
            f_map[4].1 = f16d;
            cp_map.insert("raw_d0", vec!["units".into(), "tensor".into(), "f16_d".into()]);
            cp_map.insert("raw_d1", vec!["units".into(), "tensor".into(), "f16_d".into()]);
            if let Some(af16) = t.get("acc_f16") {
                if !af16.is_null() {
                    f_map[5].1 = num_of(af16, &p0)?;
                    cp_map.insert("raw_acc", vec!["units".into(), "tensor".into(), "acc_f16".into()]);
                }
            }
        } else if root_ == "IMMA" {
            f_map[3].1 = t
                .get("imma_lo")
                .map(|x| num_of(x, &p0)).transpose()?
                .unwrap_or_else(|| (Value::Null, p0.clone()));
            f_map[4].1 = t
                .get("imma_hi")
                .map(|x| num_of(x, &p0)).transpose()?
                .unwrap_or_else(|| (Value::Null, p0.clone()));
            cp_map.insert("raw_d0", vec!["units".into(), "tensor".into(), "imma_lo".into()]);
            cp_map.insert("raw_d1", vec!["units".into(), "tensor".into(), "imma_hi".into()]);
            if let Some(acc) = t.get("acc") {
                if !acc.is_null() {
                    f_map[5].1 = num_of(acc, &p0)?;
                    cp_map.insert("raw_acc", vec!["units".into(), "tensor".into(), "acc".into()]);
                }
            }
        } else {
            f_map[3].1 = t
                .get("d_lo")
                .map(|x| num_of(x, &p0)).transpose()?
                .unwrap_or_else(|| (Value::Null, p0.clone()));
            f_map[4].1 = t
                .get("d_hi")
                .map(|x| num_of(x, &p0)).transpose()?
                .unwrap_or_else(|| (Value::Null, p0.clone()));
            cp_map.insert("raw_d0", vec!["units".into(), "tensor".into(), "d_lo".into()]);
            cp_map.insert("raw_d1", vec!["units".into(), "tensor".into(), "d_hi".into()]);
            if let Some(acc) = t.get("acc") {
                if !acc.is_null() {
                    f_map[5].1 = num_of(acc, &p0)?;
                    cp_map.insert("raw_acc", vec!["units".into(), "tensor".into(), "acc".into()]);
                }
            }
        }
        let rows = t
            .get("forms")
            .and_then(Value::as_object)
            .and_then(|fm| fm.get("value"))
            .and_then(Value::as_object);
        if let Some(row) = rows.and_then(|rm| rm.get(mnemonic)).and_then(Value::as_object) {
            if let Some(rst) = row.get("status").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                for (name_, k_) in [("raw_d0", "d_lo"), ("raw_d1", "d_hi")] {
                    let idx = idx_of(name_);
                    let (mut v_, mut p_) = f_map[idx].1.clone();
                    if let Some(rv @ (Value::Int(_) | Value::Float(_))) = row.get(k_) {
                        v_ = rv.clone();
                        cp_map.insert(
                            name_,
                            vec![
                                "units".into(),
                                "tensor".into(),
                                "forms".into(),
                                "value".into(),
                                mnemonic.into(),
                                k_.into(),
                            ],
                        );
                    }
                    if !v_.is_null() {
                        let new_st = weaker_status_owned(Some(rst), p_.get("status").and_then(Value::as_str))
                            .unwrap_or_else(|| rst.to_owned());
                        p_.insert("status".to_owned(), Value::Str(new_st));
                        f_map[idx].1 = (v_, p_);
                    }
                }
                if let Some(rv @ (Value::Int(_) | Value::Float(_))) = row.get("acc") {
                    cp_map.insert(
                        "raw_acc",
                        vec![
                            "units".into(),
                            "tensor".into(),
                            "forms".into(),
                            "value".into(),
                            mnemonic.into(),
                            "acc".into(),
                        ],
                    );
                    let a_st = if !f_map[5].1 .0.is_null() {
                        f_map[5].1 .1.get("status").and_then(Value::as_str)
                    } else {
                        None
                    };
                    let mut p_ = if !f_map[5].1 .1.is_empty() {
                        f_map[5].1 .1.clone()
                    } else {
                        p0.clone()
                    };
                    let new_st = if let Some(ast) = a_st {
                        weaker_status_owned(Some(rst), Some(ast)).unwrap_or_else(|| rst.to_owned())
                    } else {
                        rst.to_owned()
                    };
                    p_.insert("status".to_owned(), Value::Str(new_st));
                    f_map[5].1 = (rv.clone(), p_);
                }
            }
        }
        let kp = known_pair("a warp MMA: its result lands by row-half, raw_d0 / raw_d1".to_owned());
        f_map[0].1 = kp.clone();
        f_map[1].1 = kp;
        out.insert("fixed".to_owned(), Value::Bool(!f_map[3].1 .0.is_null()));
    } else if unit0.as_deref().map_or(false, is_fixed_unit)
        && unit0.as_deref() != Some("uniform")
        && e.get("forward").map_or(false, Value::truthy)
    {
        let f = e.get("forward").unwrap();
        let p0 = prov_of(Some(f), None);
        f_map[0].1 = f
            .get("same")
            .map(|x| num_of(x, &p0)).transpose()?
            .unwrap_or_else(|| (Value::Null, p0.clone()));
        f_map[1].1 = f
            .get("cross")
            .map(|x| num_of(x, &p0)).transpose()?
            .unwrap_or_else(|| (Value::Null, p0.clone()));
        cp_map.insert("raw_same", vec!["forward".into(), "same".into()]);
        cp_map.insert("raw_cross", vec!["forward".into(), "cross".into()]);
        if let Some(txu) = f.get("to_xu") {
            if !txu.is_null() {
                f_map[2].1 = num_of(txu, &p0)?;
                cp_map.insert("raw_far", vec!["forward".into(), "to_xu".into()]);
                let mut far_m = Map::with_capacity(3);
                far_m.insert("when".to_owned(), Value::Str("xu".to_owned()));
                far_m.insert(
                    "measured".to_owned(),
                    Value::Array(
                        f.get("xu_consumers")
                            .and_then(Value::as_array)
                            .map(|a| a.to_vec())
                            .unwrap_or_default(),
                    ),
                );
                far_m.insert(
                    "producers".to_owned(),
                    Value::Array(
                        f.get("xu_producers")
                            .and_then(Value::as_array)
                            .map(|a| a.to_vec())
                            .unwrap_or_default(),
                    ),
                );
                out.insert("far".to_owned(), Value::Object(far_m));
            }
        }
        cls_keys.extend(["raw_same", "raw_cross", "raw_far", "pred_data", "pred_guard"]);
        if is_pred_root(root_) {
            let empty_pr = Value::Object(Map::new());
            let pr = e.get("predicate").filter(|v| v.truthy()).unwrap_or(&empty_pr);
            let pp = prov_of(Some(pr), None);
            let wide = mods.iter().any(|m| is_wide_mod(m));
            let dk = if wide { "data64" } else { "data" };
            let gk = if wide { "guard64" } else { "guard" };
            f_map[6].1 = pr
                .get(dk)
                .map(|x| num_of(x, &pp)).transpose()?
                .unwrap_or_else(|| (Value::Null, pp.clone()));
            f_map[7].1 = pr
                .get(gk)
                .map(|x| num_of(x, &pp)).transpose()?
                .unwrap_or_else(|| (Value::Null, pp.clone()));
            cp_map.insert("pred_data", vec!["predicate".into(), dk.into()]);
            cp_map.insert("pred_guard", vec!["predicate".into(), gk.into()]);
            if let Some(ps_) = producer_status(pr, root_, mods) {
                f_map[6].1 .1.insert("status".to_owned(), Value::Str(ps_.clone()));
                f_map[7].1 .1.insert("status".to_owned(), Value::Str(ps_));
            }
            if let Some(pn) = pr.get("_pairs_note").filter(|v| v.truthy()) {
                if !f_map[6].1 .0.is_null() {
                    f_map[6].1 .1.insert("note".to_owned(), pn.clone());
                }
            }
            let kp = known_pair("a predicate result: pred_data / pred_guard".to_owned());
            f_map[0].1 = kp.clone();
            f_map[1].1 = kp;
            f_map[2].1 = (Value::Null, Map::new());
            out.insert("far".to_owned(), Value::Null);
        }
        out.insert("fixed".to_owned(), Value::Bool(true));
    } else if unit0.as_deref() == Some("uniform")
        && !matches!(
            units_law
                .and_then(|u| u.get("uniform"))
                .and_then(|un| un.get("_prov"))
                .and_then(|p| p.get("status"))
                .and_then(Value::as_str),
            None | Some("unknown")
        )
    {
        let un = units_law.unwrap().get("uniform").unwrap();
        let p0 = prov_of(Some(un), None);
        f_map[0].1 = un
            .get("to_uniform")
            .map(|x| num_of(x, &p0)).transpose()?
            .unwrap_or_else(|| (Value::Null, p0.clone()));
        f_map[1].1 = un
            .get("to_vector")
            .map(|x| num_of(x, &p0)).transpose()?
            .unwrap_or_else(|| (Value::Null, p0.clone()));
        cp_map.insert("raw_same", vec!["units".into(), "uniform".into(), "to_uniform".into()]);
        cp_map.insert("raw_cross", vec!["units".into(), "uniform".into(), "to_vector".into()]);
        if let Some(tfa) = un.get("to_far") {
            if !tfa.is_null() {
                f_map[2].1 = num_of(tfa, &p0)?;
                cp_map.insert("raw_far", vec!["units".into(), "uniform".into(), "to_far".into()]);
                let mut far_m = Map::with_capacity(3);
                far_m.insert("when".to_owned(), Value::Str("variable".to_owned()));
                far_m.insert(
                    "measured".to_owned(),
                    Value::Array(
                        un.get("far_consumers")
                            .and_then(Value::as_array)
                            .map(|a| a.to_vec())
                            .unwrap_or_default(),
                    ),
                );
                far_m.insert(
                    "producers".to_owned(),
                    Value::Array(
                        un.get("far_producers")
                            .and_then(Value::as_array)
                            .map(|a| a.to_vec())
                            .unwrap_or_default(),
                    ),
                );
                out.insert("far".to_owned(), Value::Object(far_m));
            }
        }
        let rp = un.get("raw_producers");
        for (name_, q_) in [
            ("raw_same", "to_uniform"),
            ("raw_cross", "to_vector"),
            ("raw_far", "to_far"),
        ] {
            let prods = rp.and_then(|r| r.get(q_));
            let (cap_opt, hit_opt) = forms_cap(prods, root_, mods);
            let idx = idx_of(name_);
            let Some(cap_) = cap_opt else { continue };
            if f_map[idx].1 .0.is_null() {
                continue;
            }
            let note_ = if let Some(hit_) = hit_opt {
                let rpn = rp
                    .and_then(|r| r.get("_note"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("its own rounds");
                format!("{q_} after {hit_}: {cap_} ({rpn})")
            } else {
                let pjoined = match prods {
                    Some(Value::Object(m)) => m
                        .iter()
                        .map(|(k, _)| k.as_str())
                        .collect::<Vec<_>>()
                        .join(" / "),
                    Some(Value::Array(a)) => a
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" / "),
                    _ => String::new(),
                };
                format!("{q_} was measured with {pjoined} producers")
            };
            let pv = f_map[idx].1 .1.clone();
            f_map[idx].1 .1 = capped(pv, Some(&cap_), &note_);
        }
        cls_keys.extend(["raw_same", "raw_cross", "raw_far"]);
        if is_upred_root(root_) {
            let kp = known_pair("a uniform-predicate result: not measured".to_owned());
            f_map[0].1 = kp.clone();
            f_map[1].1 = kp.clone();
            f_map[6].1 = kp.clone();
            f_map[7].1 = kp;
            f_map[2].1 = (Value::Null, Map::new());
            out.insert("far".to_owned(), Value::Null);
            if matches!(e.get("upredicate"), Some(Value::Object(_))) && root_ != "VOTEU" {
                let q = upred_result_from_e(e, mnemonic)?;
                for (k_, name_) in [("data", "pred_data"), ("guard", "pred_guard")] {
                    if let Some(qf) = q.get(k_).and_then(Value::as_object) {
                        if let Some(qv) = qf.get("value") {
                            if !qv.is_null() {
                                let mut pm_ = Map::with_capacity(qf.len());
                                for (pk, pv) in qf.iter() {
                                    if !matches!(
                                        pk.as_str(),
                                        "value" | "unit" | "contract" | "contract_source"
                                    ) {
                                        pm_.insert(pk.clone(), pv.clone());
                                    }
                                }
                                f_map[idx_of(name_)].1 = (qv.clone(), pm_);
                                cp_map.insert(name_, vec!["upredicate".into(), k_.into()]);
                            }
                        }
                    }
                }
            }
        }
        out.insert("fixed".to_owned(), Value::Bool(true));
    } else if unit0.as_deref() == Some("xu")
        && units_law
            .and_then(|u| u.get("xu"))
            .and_then(|x| x.get("release"))
            .map_or(false, Value::truthy)
        && r_opt
            .and_then(|r| r.get("unit_release"))
            .and_then(Value::as_bool)
            .unwrap_or(true)
    {
        let xu = units_law.unwrap().get("xu").unwrap();
        let p0 = prov_of(Some(xu), None);
        f_map[8].1 = xu
            .get("release")
            .map(|x| num_of(x, &p0)).transpose()?
            .unwrap_or_else(|| (Value::Null, p0.clone()));
        f_map[9].1 = xu
            .get("read_release")
            .map(|x| num_of(x, &p0)).transpose()?
            .unwrap_or_else(|| (Value::Null, p0.clone()));
        cls_keys.extend(["release", "read_release"]);
        if let Some(us @ Value::Object(_)) = xu.get("ur_source") {
            if let Some(t) = text.filter(|s| !s.is_empty()) {
                let head = t.split(';').next().unwrap_or("");
                if has_ur_src(head) {
                    let matched = us
                        .get("forms")
                        .and_then(Value::as_array)
                        .map_or(false, |arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .any(|f| form_match(f, root_, mods))
                        });
                    if matched {
                        let (v_, p_) = num_of(us, &p0)?;
                        f_map[8].1 = (
                            v_.get("release").cloned().unwrap_or(Value::Null),
                            p_.clone(),
                        );
                        f_map[9].1 = (v_.get("read_release").cloned().unwrap_or(Value::Null), p_);
                    }
                }
            }
        }
    }

    if !cls_keys.is_empty() {
        let pst = out
            .get("pipe")
            .and_then(|v| v.get("status"))
            .and_then(Value::as_str);
        let mut cap = if matches!(pst, Some("CONFIRMED" | "measured")) {
            pst.unwrap().to_owned()
        } else {
            "inferred".to_owned()
        };
        let u0_repr = unit0.as_deref().unwrap_or("None");
        let pst_repr = pst.filter(|s| !s.is_empty()).unwrap_or("unknown");
        let via = if r_opt.is_none() {
            "the pipe catalog"
        } else {
            "its pipe-map rule"
        };
        let mut why_ = format!(
            "the {u0_repr} unit here is {pst_repr} ({via}): the unit's class value is drawn for this form"
        );
        if let Some(rb_) = r_opt
            .and_then(|r| r.get("raw_bound_forms"))
            .and_then(Value::as_array)
        {
            if rb_
                .iter()
                .filter_map(Value::as_str)
                .any(|f| form_match(f, root_, mods))
            {
                cap = "inferred".to_owned();
                why_ = r_opt
                    .and_then(|r| r.get("raw_bound_note"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("the class value is a bound for this form")
                    .to_owned();
            }
        }
        let mut seen_ck = HashSet::new();
        for k_ in cls_keys {
            if !seen_ck.insert(k_) {
                continue;
            }
            let idx = idx_of(k_);
            if !f_map[idx].1 .0.is_null() {
                let pv_st = f_map[idx].1 .1.get("status").and_then(Value::as_str);
                if st_rank(pv_st) > st_rank(Some(&cap)) {
                    f_map[idx].1 .1.insert("status".to_owned(), Value::Str(cap.clone()));
                    f_map[idx].1 .1.insert("note".to_owned(), Value::Str(why_.clone()));
                }
            }
        }
    }

    if let Some(far_m) = out.get("far").and_then(Value::as_object) {
        if let Some(prods) = far_m.get("producers").and_then(Value::as_array) {
            if !prods.is_empty() && !f_map[2].1 .0.is_null() {
                let matched = prods
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|f| form_match(f, root_, mods));
                if !matched {
                    let joined = prods
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" / ");
                    f_map[2]
                        .1
                         .1
                        .insert("status".to_owned(), Value::Str("inferred".to_owned()));
                    f_map[2].1 .1.insert(
                        "note".to_owned(),
                        Value::Str(format!("measured with {joined} producers")),
                    );
                }
            }
        }
    }

    let mut bar_release: Option<(Value, Map)> = None;
    if out.get("fixed").map_or(false, Value::truthy) {
        if let (_, Some(fv)) = scan_kv(
            rel.and_then(|x| x.get("fixed_values"))
                .and_then(Value::as_object),
            mnemonic,
        ) {
            let mut p_ = prov_of(rel, None);
            if let Some(fn_) = rel.and_then(|x| x.get("_fixed_note")).filter(|v| v.truthy()) {
                p_.insert("note".to_owned(), fn_.clone());
            }
            bar_release = Some(num_of(&fv, &p_)?);
        }
    }

    if has_own_exact_forms(arch) && !is_own_exact_form(arch, mnemonic) {
        for &k_ in OWN_EXACT_FIELDS {
            let idx = idx_of(k_);
            if !f_map[idx].1 .0.is_null() {
                let st = f_map[idx].1 .1.get("status").and_then(Value::as_str);
                if st.map_or(false, is_measured_status) {
                    f_map[idx]
                        .1
                         .1
                        .insert("status".to_owned(), Value::Str("inferred".to_owned()));
                    f_map[idx].1 .1.insert(
                        "note".to_owned(),
                        Value::Str(format!(
                            "drawn from a measured spelling; {mnemonic} itself is not timed on {arch} (OWN_EXACT_FORMS)"
                        )),
                    );
                }
            }
        }
    }

    for (key, (val, pv)) in f_map {
        let mut fld = field_val(val.clone(), "cy", &pv);
        if is_spacing_field(key) && !val.is_null() {
            if let Some(cpath) = cp_map.get(key) {
                let refs: Vec<&str> = cpath.iter().map(String::as_str).collect();
                merge_contract_fields(&mut fld, contract_fields(e, Some(&refs)));
            }
        }
        out.insert(key.to_owned(), fld);
    }
    if let Some((val, pv)) = bar_release {
        out.insert("bar_release".to_owned(), field_val(val, "cy", &pv));
    } else {
        out.insert("bar_release".to_owned(), unknown_field(Some("cy")));
    }

    let uv_ = out
        .get("units")
        .and_then(|v| v.get("value"))
        .and_then(Value::as_array)
        .map(|a| a.to_vec());
    let ((wv, wp), (rv, rp)) = guard_off(e, mnemonic, uv_.as_deref(), text);
    out.insert("off_release".to_owned(), field_val(wv, "cy", &wp));
    out.insert("off_read_release".to_owned(), field_val(rv, "cy", &rp));
    Ok(Value::Object(out))
}

pub fn resolve_cached(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    mnemonic: &str,
    text: Option<&str>,
    racy_ns: i128,
) -> Result<(Arc<Value>, Arc<Vec<u8>>, Option<String>), StoreError> {
    store.last_resolve_idents = None;
    let (law_ident, law_doc, law_held) = store.load_law(law_path, racy_ns)?;
    let (cat_ident, cat_doc, cat_held) = store.load_catalog(arch, base)?;
    let (idn_ident, idn_doc, idn_held) = store.load_identical(base)?;
    let idn_entry = identical_for(idn_doc.as_deref(), &law_doc, arch, mnemonic);
    let (donor_cat_ident, donor_cat_doc, donor_cat_held) = if let Some(ref ie) = idn_entry {
        store.load_catalog(&ie.donor, base)?
    } else {
        (None, None, true)
    };
    let donor_name = idn_entry.as_ref().map(|ie| ie.donor.clone());
    let mkey = make_resolve_key(arch, mnemonic, text, base);

    let all_held = law_held && cat_held && idn_held && donor_cat_held;
    // what this answer is read from, for Python's memo to key it under (lib.rs write_idents); a file read
    // while it changed proves nothing about its bytes, so then there is nothing to key under
    store.last_resolve_idents = all_held.then_some([Some(law_ident), cat_ident, idn_ident, donor_cat_ident]);
    if all_held {
        if let Some(hit) = store.get_resolve_memo(
            &mkey,
            law_path,
            law_ident,
            cat_ident,
            idn_ident,
            donor_cat_ident,
        ) {
            return Ok((
                Arc::clone(&hit.val),
                Arc::clone(&hit.marshal_bytes),
                hit.donor.clone(),
            ));
        }
    }

    let mut out = resolve_own(
        &law_doc,
        cat_doc.as_deref(),
        arch,
        mnemonic,
        text,
        false,
    )?;
    if let Some(ref ie) = idn_entry {
        let donor = resolve_own(
            &law_doc,
            donor_cat_doc.as_deref(),
            &ie.donor,
            mnemonic,
            text,
            false,
        )?;
        if copies_an_assumed_pipe(&out, &donor) {
            out = resolve_own(&law_doc, cat_doc.as_deref(), arch, mnemonic, text, true)?;
        }
        out = merge_identical(out, &donor, ie);
    }

    let mut mw = MarshalWriter::new();
    mw.write_value(&out);
    let arc_val = Arc::new(out);
    let arc_bytes = Arc::new(mw.buf);
    if all_held {
        store.put_resolve_memo(
            mkey,
            law_path.to_owned(),
            law_ident,
            cat_ident,
            idn_ident,
            donor_cat_ident,
            crate::store::CachedResolve {
                val: Arc::clone(&arc_val),
                marshal_bytes: Arc::clone(&arc_bytes),
                donor: donor_name.clone(),
            },
        );
    }
    Ok((arc_val, arc_bytes, donor_name))
}

/// The marshal bytes of one pred_result, upred_result or guard_read answer (None for a None answer) and the donor
/// it read: the store's kept answer when every file that answer was computed from still has the identity it had
/// then, else `compute`'s, kept when every file it read was held. Without it each call worked its answer out again,
/// which made libtiming slower than Python on repeated calls. A hit answers what a fresh computation would,
/// since the answer depends only on those files.
pub fn answer_memo(
    store: &mut TimingStore,
    key: String,
    compute: impl FnOnce(&mut TimingStore) -> Result<(Option<Value>, Option<String>), StoreError>,
) -> Result<(Option<Vec<u8>>, Option<String>), StoreError> {
    // an answer worked out inside another one (none is today) notes its files for that one too
    if let Some(hit) = store.get_answer(&key) {
        let out = (hit.marshal_bytes.as_ref().map(|b| b.to_vec()), hit.donor.clone());
        let inner = store.reads.is_some().then(|| hit.reads.clone()).unwrap_or_default();
        for (p, ident) in &inner {
            store.note_read(p, *ident, true);
        }
        return Ok(out);
    }
    let outer = store.reads.replace(Vec::new());
    let got = compute(store);
    let reads = std::mem::replace(&mut store.reads, outer).unwrap_or_default();
    for (p, ident, held) in &reads {
        store.note_read(p, *ident, *held);
    }
    let (ans, donor) = got?;
    let bytes = ans.map(|v| {
        let mut mw = MarshalWriter::new();
        mw.write_value(&v);
        mw.buf
    });
    if reads.iter().all(|r| r.2) {
        store.put_answer(
            key,
            CachedAnswer {
                reads: reads.into_iter().map(|(p, ident, _)| (p, ident)).collect(),
                marshal_bytes: bytes.clone().map(Arc::new),
                donor: donor.clone(),
            },
        );
    }
    Ok((bytes, donor))
}

pub struct PreloadedDocs {
    pub law_path: String,
    pub base: String,
    pub arch: String,
    pub law_ident: FileIdent,
    pub law_doc: Arc<LawDoc>,
    pub cat_ident: Option<FileIdent>,
    pub cat_doc: Option<Arc<CatalogDoc>>,
    pub idn_ident: Option<FileIdent>,
    pub idn_doc: Option<Arc<IdenticalDoc>>,
    pub donor_cat_ident: Option<FileIdent>,
    pub donor_cat_doc: Option<Arc<CatalogDoc>>,
    pub rw_ident: Option<FileIdent>,
    pub rw_doc: Option<Arc<RwWidthsDoc>>,
    pub resolve_held: bool,
    pub all_held: bool,
}

impl PreloadedDocs {
    pub fn load(
        store: &mut TimingStore,
        law_path: &str,
        base: &str,
        arch: &str,
    ) -> Result<Self, StoreError> {
        let (law_ident, law_doc, law_held) = store.load_law(law_path, RACY_NS_DEFAULT)?;
        let (cat_ident, cat_doc, cat_held) = store.load_catalog(arch, base)?;
        let (idn_ident, idn_doc, idn_held) = store.load_identical(base)?;
        let donor_name = idn_doc
            .as_ref()
            .and_then(|d| d.archs.get(arch))
            .filter(|e| e.donor != arch)
            .filter(|e| {
                law_doc
                    .root
                    .get("archs")
                    .and_then(|a| a.get(&e.donor))
                    .is_some()
            })
            .map(|e| e.donor.clone());
        let (donor_cat_ident, donor_cat_doc, donor_cat_held) = if let Some(ref dn) = donor_name {
            store.load_catalog(dn, base)?
        } else {
            (None, None, true)
        };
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
        let (rw_ident, rw_doc, rw_held) = if ri_exact {
            store.load_rw_widths(arch, base)?
        } else {
            (None, None, true)
        };
        let resolve_held = law_held && cat_held && idn_held && donor_cat_held;
        let all_held = resolve_held && rw_held;
        Ok(Self {
            law_path: law_path.to_owned(),
            base: base.to_owned(),
            arch: arch.to_owned(),
            law_ident,
            law_doc,
            cat_ident,
            cat_doc,
            idn_ident,
            idn_doc,
            donor_cat_ident,
            donor_cat_doc,
            rw_ident,
            rw_doc,
            resolve_held,
            all_held,
        })
    }

    pub fn fast_parts(&self) -> FastMemoKeyParts {
        FastMemoKeyParts {
            law_path: self.law_path.clone(),
            law_ident: self.law_ident,
            cat_ident: self.cat_ident,
            idn_ident: self.idn_ident,
            rw_ident: self.rw_ident,
            donor_cat_ident: self.donor_cat_ident,
        }
    }
}

pub fn resolve_with_docs(
    store: &mut TimingStore,
    docs: &PreloadedDocs,
    mnemonic: &str,
    text: Option<&str>,
) -> Result<(Arc<Value>, Arc<Vec<u8>>, Option<String>), StoreError> {
    let idn_entry = identical_for(
        docs.idn_doc.as_deref(),
        &docs.law_doc,
        &docs.arch,
        mnemonic,
    );
    let donor_cat_ident = if idn_entry.is_some() {
        docs.donor_cat_ident
    } else {
        None
    };
    let donor_name = idn_entry.as_ref().map(|ie| ie.donor.clone());
    let mkey = make_resolve_key(&docs.arch, mnemonic, text, &docs.base);

    if docs.resolve_held {
        if let Some(hit) = store.get_resolve_memo(
            &mkey,
            &docs.law_path,
            docs.law_ident,
            docs.cat_ident,
            docs.idn_ident,
            donor_cat_ident,
        ) {
            return Ok((
                Arc::clone(&hit.val),
                Arc::clone(&hit.marshal_bytes),
                hit.donor.clone(),
            ));
        }
    }

    let mut out = resolve_own(
        &docs.law_doc,
        docs.cat_doc.as_deref(),
        &docs.arch,
        mnemonic,
        text,
        false,
    )?;
    if let Some(ref ie) = idn_entry {
        let donor = resolve_own(
            &docs.law_doc,
            docs.donor_cat_doc.as_deref(),
            &ie.donor,
            mnemonic,
            text,
            false,
        )?;
        if copies_an_assumed_pipe(&out, &donor) {
            out = resolve_own(
                &docs.law_doc,
                docs.cat_doc.as_deref(),
                &docs.arch,
                mnemonic,
                text,
                true,
            )?;
        }
        out = merge_identical(out, &donor, ie);
    }

    let mut mw = MarshalWriter::new();
    mw.write_value(&out);
    let arc_val = Arc::new(out);
    let arc_bytes = Arc::new(mw.buf);
    if docs.resolve_held {
        store.put_resolve_memo(
            mkey,
            docs.law_path.clone(),
            docs.law_ident,
            docs.cat_ident,
            docs.idn_ident,
            donor_cat_ident,
            crate::store::CachedResolve {
                val: Arc::clone(&arc_val),
                marshal_bytes: Arc::clone(&arc_bytes),
                donor: donor_name.clone(),
            },
        );
    }
    Ok((arc_val, arc_bytes, donor_name))
}

pub fn pred_result_cached(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    mnemonic: &str,
) -> Result<(Value, Option<String>), StoreError> {
    let (_, law_doc, _) = store.load_law(law_path, RACY_NS_DEFAULT)?;
    let (_, idn_doc, _) = store.load_identical(base)?;
    let idn_entry = identical_for(idn_doc.as_deref(), &law_doc, arch, mnemonic);
    let mut out = pred_result_own(store, law_path, base, &law_doc, arch, mnemonic)?;
    if let Some(ref ie) = idn_entry {
        let (own_r, _, _) = resolve_cached(store, law_path, base, arch, mnemonic, None, RACY_NS_DEFAULT)?;
        let (_, donor_cat, _) = store.load_catalog(&ie.donor, base)?;
        let donor_r = resolve_own(&law_doc, donor_cat.as_deref(), &ie.donor, mnemonic, None, false)?;
        if same_model(&own_r, &own_r, &donor_r) && !diverged(&own_r, &donor_r, ie) {
            let dp = pred_result_own(store, law_path, base, &law_doc, &ie.donor, mnemonic)?;
            if let Value::Object(ref mut om) = out {
                let snap = Value::Object(om.clone());
                take_latencies(om, &snap, &dp, ie, &["pred_data", "pred_guard"]);
            }
        }
    }
    Ok((out, idn_entry.map(|ie| ie.donor)))
}

fn pred_result_own(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    law_doc: &LawDoc,
    arch: &str,
    mnemonic: &str,
) -> Result<Value, StoreError> {
    let empty_e = Value::Object(Map::new());
    let e = law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(arch))
        .unwrap_or(&empty_e);
    let empty_pr = Value::Object(Map::new());
    let pr = e.get("predicate").filter(|v| v.truthy()).unwrap_or(&empty_pr);
    let pp = prov_of(Some(pr), None);
    let mut parts = mnemonic.split('.');
    let root = parts.next().unwrap_or("");
    let mods: Vec<&str> = parts.collect();
    let wide = mods.iter().any(|m| is_wide_mod(m));
    let ps_ = producer_status(pr, root, &mods);
    let (res_r, _, _) = resolve_cached(store, law_path, base, arch, mnemonic, None, RACY_NS_DEFAULT)?;
    let pst = res_r
        .get("pipe")
        .and_then(|v| v.get("status"))
        .and_then(Value::as_str);
    let cap = if matches!(pst, Some("CONFIRMED" | "measured")) {
        pst.unwrap()
    } else {
        "inferred"
    };
    let pst_repr = pst.filter(|s| !s.is_empty()).unwrap_or("unknown");
    let cap_note = format!(
        "the form's pipe here is {pst_repr}: the predicate law's value is drawn for it"
    );
    let mut out = Map::with_capacity(2);
    for (key, name) in [("data", "pred_data"), ("guard", "pred_guard")] {
        let fk = if wide {
            format!("{key}64")
        } else {
            key.to_owned()
        };
        let (v, mut p) = pr
            .get(&fk)
            .map(|x| num_of(x, &pp)).transpose()?
            .unwrap_or_else(|| (Value::Null, pp.clone()));
        if key == "data" {
            if let Some(pn) = pr.get("_pairs_note").filter(|x| x.truthy()) {
                if !v.is_null() {
                    p.insert("note".to_owned(), pn.clone());
                }
            }
        }
        if let Some(ref ps) = ps_ {
            if !v.is_null() {
                p.insert("status".to_owned(), Value::Str(ps.clone()));
            }
        }
        if !v.is_null() {
            p = capped(p, Some(cap), &cap_note);
        }
        let mut fld = field_val(v, "cy", &p);
        merge_contract_fields(
            &mut fld,
            contract_fields(e, Some(&["predicate", fk.as_str()])),
        );
        out.insert(name.to_owned(), fld);
    }
    Ok(Value::Object(out))
}

pub fn guard_read_cached(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    consumer: &str,
    producer: &str,
) -> Result<(Option<Value>, Option<String>), StoreError> {
    let (_, law_doc, _) = store.load_law(law_path, RACY_NS_DEFAULT)?;
    let empty_e = Value::Object(Map::new());
    let e = law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(arch))
        .unwrap_or(&empty_e);
    let empty_pr = Value::Object(Map::new());
    let pr = e.get("predicate").filter(|v| v.truthy()).unwrap_or(&empty_pr);
    let cp: Vec<&str> = consumer.split('.').collect();
    let pp_vec: Vec<&str> = producer.split('.').collect();
    let gr_ok = pr
        .get("guard_readers")
        .and_then(Value::as_array)
        .map_or(false, |a| a.iter().any(|x| x.as_str() == Some(cp[0])));
    if !pr.truthy() || !gr_ok || pp_vec[0].starts_with('U') {
        return Ok((None, None));
    }
    let (prod_r, _, donor) = resolve_cached(store, law_path, base, arch, producer, None, RACY_NS_DEFAULT)?;
    if !prod_r.get("fixed").map_or(false, Value::truthy) {
        return Ok((None, donor));
    }
    let wide = pp_vec[1..].iter().any(|m| is_wide_mod(m));
    let gk = if wide { "guard64" } else { "guard" };
    let (v, p) = pr
        .get(gk)
        .map(|x| num_of(x, &prov_of(Some(pr), None)))
        .transpose()?
        .unwrap_or_else(|| (Value::Null, prov_of(Some(pr), None)));
    let mut st = p.get("status").and_then(Value::as_str).map(str::to_owned);
    let gs = pr
        .get("_item_status")
        .and_then(|x| x.get("guard_readers"))
        .and_then(|x| x.get(cp[0]))
        .and_then(Value::as_str);
    let gs_w = if wide && gs.is_some() {
        weaker_status_owned(gs, Some("measured"))
    } else {
        gs.map(str::to_owned)
    };
    st = weaker_status_owned(st.as_deref(), gs_w.as_deref());
    let mut reason: Option<&'static str> = None;
    if let Some(gm) = pr
        .get("guard_reader_measured")
        .and_then(|x| x.get(cp[0]))
        .filter(|x| x.truthy())
    {
        let ps = gm.get("producers");
        let matched = match ps {
            Some(Value::Object(m)) => m.iter().any(|(f, cons_arr)| {
                let f_wide = f.split('.').skip(1).any(is_wide_mod);
                let c_ok = cons_arr
                    .as_array()
                    .map_or(false, |a| a.iter().any(|x| x.as_str() == Some(consumer)));
                form_match(f, pp_vec[0], &pp_vec[1..]) && (!wide || f_wide) && c_ok
            }),
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).any(|f| {
                let f_wide = f.split('.').skip(1).any(is_wide_mod);
                form_match(f, pp_vec[0], &pp_vec[1..]) && (!wide || f_wide)
            }),
            _ => false,
        };
        if !matched {
            st = Some("inferred".to_owned());
            reason = Some("guard_reader_unmeasured");
        }
    }
    if st.as_deref() == Some("inferred") && reason.is_none() {
        reason = Some("pred_data_pairs");
    }
    let ps_ = producer_status(pr, pp_vec[0], &pp_vec[1..]);
    let v_nonneg = v.as_num_f64().map_or(false, |x| x >= 0.0);
    if ps_.as_deref() == Some("inferred") && v_nonneg {
        st = Some("inferred".to_owned());
        reason = Some("pred_producer_unmeasured");
    } else if ps_.is_some() && reason.is_none() {
        st = weaker_status_owned(st.as_deref(), ps_.as_deref());
    }
    let mut fp = p;
    fp.insert(
        "status".to_owned(),
        Value::Str(st.unwrap_or_else(|| "unknown".to_owned())),
    );
    let mut out = field_val(v, "cy", &fp);
    if let Some(rsn) = reason {
        if let Value::Object(ref mut om) = out {
            om.insert("reason".to_owned(), Value::Str(rsn.to_owned()));
        }
    }
    merge_contract_fields(&mut out, contract_fields(e, Some(&["predicate", gk])));
    Ok((Some(out), donor))
}

pub fn load_bypasses_l1_e(e: &Value, mnemonic: &str) -> Option<bool> {
    let sec = e.get("load_level").filter(|v| v.truthy())?;
    let mut parts = mnemonic.split('.');
    let root = parts.next().unwrap_or("");
    if !is_load_root(root) {
        return None;
    }
    let mods: Vec<&str> = parts.collect();
    let forms = sec
        .get("l1_bypass")
        .and_then(|x| x.get("forms"))
        .and_then(Value::as_array);
    Some(
        forms.map_or(false, |arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .any(|f| form_match(f, "LDG", &mods))
        }),
    )
}

fn interp(points: Option<&[Value]>, x: f64) -> Option<f64> {
    let mut pts: Vec<(f64, f64)> = points?
        .iter()
        .filter_map(|p| {
            let a = p.as_array()?;
            Some((a.first()?.as_num_f64()?, a.get(1)?.as_num_f64()?))
        })
        .collect();
    if pts.is_empty() {
        return None;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    if x <= pts[0].0 {
        return Some(pts[0].1);
    }
    for w in pts.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if x <= x1 {
            return Some(y0 + (y1 - y0) * (x - x0) / (x1 - x0));
        }
    }
    Some(pts[pts.len() - 1].1)
}

/// int(round(value + per * lines)) as Python works it out: in integers when both are integers, else in floats, where
/// an integer product is exact before it becomes a float. A result past 64 bits, which a cast would saturate, a value
/// that is not a number (Python reads a bool as 0 or 1 and raises on the rest), and a float with no integer refuse
///.
fn lines_value(value: &Value, per: &Value, lines: i64) -> Result<i64, StoreError> {
    let refuse = || law_refusal("a load_level release and per-line latency that give no 64-bit integer");
    match (value, per) {
        (Value::Int(v), Value::Int(p)) => p.checked_mul(lines).and_then(|s| s.checked_add(*v)).ok_or_else(refuse),
        (Value::Int(_) | Value::Float(_), Value::Int(_) | Value::Float(_)) => {
            let step = match per {
                Value::Int(p) => p.checked_mul(lines).ok_or_else(refuse)? as f64,
                _ => per.as_num_f64().ok_or_else(refuse)? * lines as f64,
            };
            let v = value.as_num_f64().ok_or_else(refuse)?;
            float_to_int((v + step).round_ties_even()).ok_or_else(refuse)
        }
        _ => Err(refuse()),
    }
}

pub fn load_level_cached(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    mnemonic: &str,
    level: &str,
    lines: Option<i64>,
) -> Result<(Value, Option<String>), StoreError> {
    let (_, law_doc, _) = store.load_law(law_path, RACY_NS_DEFAULT)?;
    let empty_e = Value::Object(Map::new());
    let e = law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(arch))
        .unwrap_or(&empty_e);
    let sec = e.get("load_level").filter(|v| v.truthy());
    let mut parts = mnemonic.split('.');
    let root = parts.next().unwrap_or("");
    let mods: Vec<&str> = parts.collect();
    if sec.is_none() || !is_load_root(root) || !LEVELS.contains(&level) {
        return Ok((unknown_field(Some("cy")), None));
    }
    let sec = sec.unwrap();
    let mut served = level;
    let mut reason: Option<&str> = None;
    if level == "L1" && load_bypasses_l1_e(e, mnemonic) == Some(true) {
        served = "L2";
        reason = Some("l1_bypass");
    }
    let lines0 = load_lines0(mnemonic);
    let mut donor_out = None;
    let mut out = if served == "L1" {
        let (r, _, d) = resolve_cached(store, law_path, base, arch, mnemonic, None, RACY_NS_DEFAULT)?;
        donor_out = d;
        r.get("release")
            .cloned()
            .unwrap_or_else(|| unknown_field(None))
    } else {
        let suffix = &mnemonic[root.len()..];
        let full_ldg = format!("LDG{suffix}");
        let wmods: Vec<&str> = mods
            .iter()
            .copied()
            .filter(|m| matches!(*m, "64" | "128" | "256" | "U16" | "S16" | "U8" | "S8"))
            .collect();
        let has_pol = mods.iter().any(|m| is_policy_mod(m));
        let key = if !wmods.is_empty() && has_pol {
            format!("LDG.{}", wmods.join("."))
        } else {
            full_ldg.clone()
        };
        let (k, v_opt) = scan_pol(sec.get(served).and_then(Value::as_object), &key);
        let Some(v) = v_opt else {
            let mut u = match unknown_field(Some("cy")) {
                Value::Object(m) => m,
                _ => unreachable!(),
            };
            u.insert("level".to_owned(), Value::Str(served.to_owned()));
            return Ok((Value::Object(u), None));
        };
        let (x, p) = num_of(&v, &prov_of(Some(sec), None))?;
        let mut p = policy_prov(k.as_deref(), &full_ldg, p, &format!("the {served} release was"));
        if root != "LDG" && !matches!(p.get("status").and_then(Value::as_str), None | Some("unknown"))
        {
            let st = weaker_status_owned(p.get("status").and_then(Value::as_str), Some("inferred"))
                .unwrap_or_else(|| "inferred".to_owned());
            p.insert("status".to_owned(), Value::Str(st));
            p.insert(
                "note".to_owned(),
                Value::Str(format!(
                    "a generic LD reads LDG's {served} row ({}); no cell timed LD there",
                    k.as_deref().unwrap_or("None")
                )),
            );
        }
        field_val(x, "cy", &p)
    };

    let n = match lines {
        Some(l) => l.max(1),
        None => lines0,
    };
    if n > lines0 {
        // Python goes on for any value that is not None, and works out value + per * lines below
        if let Some(ov) = out.get("value").filter(|v| !v.is_null()).cloned() {
            let lp = sec
                .get("lines")
                .and_then(|l| l.get("latency_per_line"))
                .and_then(|l| l.get(served));
            let (per_opt, pp) = match lp {
                Some(lpv) if !lpv.is_null() => num_of(lpv, &prov_of(Some(sec), None))?,
                _ => (Value::Null, Map::new()),
            };
            if !per_opt.is_null() {
                let new_v = lines_value(&ov, &per_opt, n - lines0)?;
                let st = weaker_status_owned(
                    out.get("status").and_then(Value::as_str),
                    pp.get("status").and_then(Value::as_str),
                )
                .or_else(|| out.get("status").and_then(Value::as_str).map(str::to_owned));
                if let Value::Object(ref mut om) = out {
                    om.insert("value".to_owned(), Value::Int(new_v));
                    om.insert(
                        "status".to_owned(),
                        st.map(Value::Str).unwrap_or(Value::Null),
                    );
                }
            } else {
                let mut u = match unknown_field(Some("cy")) {
                    Value::Object(m) => m,
                    _ => unreachable!(),
                };
                u.insert(
                    "note".to_owned(),
                    Value::Str(format!("the per-line latency at {served} is not measured")),
                );
                out = Value::Object(u);
            }
        }
    }
    if let Value::Object(ref mut om) = out {
        om.insert("level".to_owned(), Value::Str(served.to_owned()));
        om.insert("lines".to_owned(), Value::Int(n));
        if let Some(rsn) = reason {
            om.insert("reason".to_owned(), Value::Str(rsn.to_owned()));
        }
    }
    Ok((out, donor_out))
}

pub fn load_busy_cached(
    store: &mut TimingStore,
    law_path: &str,
    base: &str,
    arch: &str,
    mnemonic: &str,
    level: &str,
    lines: Option<i64>,
) -> Result<(Value, Option<String>), StoreError> {
    let (_, law_doc, _) = store.load_law(law_path, RACY_NS_DEFAULT)?;
    let empty_e = Value::Object(Map::new());
    let e = law_doc
        .root
        .get("archs")
        .and_then(|a| a.get(arch))
        .unwrap_or(&empty_e);
    let sec = e.get("load_level").filter(|v| v.truthy());
    let root = mnemonic.split('.').next().unwrap_or("");
    let (res_r, _, donor) = resolve_cached(store, law_path, base, arch, mnemonic, None, RACY_NS_DEFAULT)?;
    let base_busy = res_r
        .get("busy")
        .cloned()
        .unwrap_or_else(|| unknown_field(None));
    if sec.is_none()
        || !is_load_root(root)
        || !LEVELS.contains(&level)
        || base_busy.get("value").map_or(true, Value::is_null)
    {
        return Ok((base_busy, donor));
    }
    let sec = sec.unwrap();
    let lines0 = load_lines0(mnemonic);
    let n = match lines {
        Some(l) => l.max(1),
        None => lines0,
    };
    let mut use_level = level;
    if level == "L1" && (n <= lines0 || load_bypasses_l1_e(e, mnemonic) == Some(true)) {
        if load_bypasses_l1_e(e, mnemonic) != Some(true) {
            return Ok((base_busy, donor));
        }
        use_level = "L2";
    }
    let busy_tab = sec.get("lines").and_then(|l| l.get("busy"));
    let mut bt = busy_tab
        .and_then(|b| b.get(use_level))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_else(Map::new);
    if let Some(from_k) = bt.get("from").and_then(Value::as_str).map(str::to_owned) {
        if !from_k.is_empty() {
            let mut merged = busy_tab
                .and_then(|b| b.get(&from_k))
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_else(Map::new);
            merged.insert(
                "status".to_owned(),
                bt.get("status").cloned().unwrap_or(Value::Null),
            );
            merged.insert(
                "note".to_owned(),
                bt.get("note").cloned().unwrap_or(Value::Null),
            );
            bt = merged;
        }
    }
    let points = bt.get("points").and_then(Value::as_array);
    let Some(y) = interp(points, n as f64) else {
        let mut u = match unknown_field(Some("cy")) {
            Value::Object(m) => m,
            _ => unreachable!(),
        };
        u.insert(
            "note".to_owned(),
            Value::Str(format!("the LSU occupancy at {use_level} is not measured")),
        );
        return Ok((Value::Object(u), donor));
    };
    let bt_val = Value::Object(bt.clone());
    let p = prov_of(Some(sec), Some(&bt_val));
    let mut st = p.get("status").and_then(Value::as_str).map(str::to_owned);
    // n in {int(a) for a, _b in points}: an integer exactly, a float truncated, neither saturated
    let exact_n = points.map_or(false, |arr| {
        arr.iter().any(|pt| match pt.as_array().and_then(|a| a.first()) {
            Some(Value::Int(a)) => *a == n,
            Some(Value::Float(a)) => float_to_int(a.trunc()) == Some(n),
            _ => false,
        })
    });
    let has_pol = mnemonic.split('.').skip(1).any(is_policy_mod);
    if !exact_n || load_width(mnemonic) != 4 || root != "LDG" || (use_level != "L1" && has_pol) {
        st = weaker_status_owned(st.as_deref(), Some("inferred"));
    }
    let mut fp = p;
    fp.insert(
        "status".to_owned(),
        st.map(Value::Str).unwrap_or(Value::Null),
    );
    let base_f = base_busy.get("value").and_then(Value::as_num_f64).unwrap_or(0.0);
    let max_v = base_f.max(y);
    // int(round(...)): an integer past 64 bits refuses, where a cast would saturate
    let value = float_to_int(max_v.round_ties_even())
        .ok_or_else(|| law_refusal("a load_level occupancy beyond 64 bits"))?;
    let mut out = field_val(Value::Float(max_v), "cy", &fp);
    if let Value::Object(ref mut om) = out {
        om.insert("value".to_owned(), Value::Int(value));
        om.insert("lines".to_owned(), Value::Int(n));
    }
    Ok((out, donor))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marshal(v: &Value) -> Vec<u8> {
        let mut mw = crate::json::MarshalWriter::new();
        mw.write_value(v);
        mw.buf
    }

    /// FFMA resolved under a law whose pipe map holds one rule.
    fn resolve(rule: &str) -> Result<Value, StoreError> {
        let raw = format!(r#"{{"archs": {{"sm_x": {{"pipe_map": {{"rules": [{rule}]}}}}}}}}"#);
        let law = LawDoc { root: crate::json::parse(raw.as_bytes()).unwrap() };
        resolve_own(&law, None, "sm_x", "FFMA", None, false)
    }

    /// law values are read as Python reads them (integers compared exactly, a bool as a number, an explicit
    /// null as the value it is), and a value Python works out past 64 bits or reads in a shape libtiming does not
    /// hold refuses, where libtiming used to round, saturate or read it otherwise.
    #[test]
    fn law_values_are_read_as_python_reads_them() {
        // two integers one f64 holds alike: the larger wins, exactly, not the larger key
        let table = crate::json::parse(br#"{"FOO.A": 9007199254740993, "FOO.B": 9007199254740992}"#).unwrap();
        let (k, v) = scan_kv(table.as_object(), "FOO.A.B");
        assert_eq!(k.as_deref(), Some("FOO.A"));
        assert_eq!(v.and_then(|v| v.get("value").and_then(Value::as_i64)), Some(9007199254740993));
        assert_eq!(num_cmp(&Value::Int(i64::MAX), &Value::Float(9223372036854775807.0)), Some(Ordering::Less));
        assert_eq!(num_cmp(&Value::Bool(true), &Value::Float(0.5)), Some(Ordering::Greater));
        assert_eq!(num_cmp(&Value::Int(-2), &Value::Float(-2.5)), Some(Ordering::Greater));
        assert_eq!(float_to_int(9223372036854775808.0), None);
        assert_eq!(float_to_int(-9223372036854775808.0), Some(i64::MIN));

        // a source Python cannot merge into a dict refuses
        let x = crate::json::parse(br#"{"value": 3, "source": {"gpu": "g"}}"#).unwrap();
        assert_eq!(num_of(&x, &Map::new()).unwrap().0, Value::Int(3));
        let mut lab = Map::new();
        lab.insert("source".to_owned(), Value::Str("lab".to_owned()));
        assert!(num_of(&x, &lab).is_err());
        assert!(num_of(&crate::json::parse(br#"{"value": 3, "source": "lab"}"#).unwrap(), &Map::new()).is_err());

        // int(round(value + per * lines)): exact in integers, half to even in floats, refused past 64 bits
        assert_eq!(lines_value(&Value::Int(10), &Value::Int(3), 2).ok(), Some(16));
        assert_eq!(lines_value(&Value::Int(10), &Value::Float(2.25), 2).ok(), Some(14));
        assert_eq!(lines_value(&Value::Int(10), &Value::Int(i64::MAX), 2).ok(), None);

        // rate_forms null reads as unset, and mode null is the rule's mode, not "one"
        let base = r#""forms": ["FFMA"], "units": ["fma", "alu"], "cadence": 4, "measured_forms": ["FFMA"]"#;
        let plain = resolve(&format!("{{{base}}}")).unwrap();
        assert_eq!(marshal(&resolve(&format!(r#"{{{base}, "rate_forms": null}}"#)).unwrap()), marshal(&plain));
        let mode_value = |r: &Value| r.get("mode").and_then(|m| m.get("value")).cloned();
        assert_eq!(mode_value(&plain), Some(Value::Str("one".to_owned())));
        assert_eq!(mode_value(&resolve(&format!(r#"{{{base}, "mode": null}}"#)).unwrap()), None);

        // a cadence Python divides past 2**53, or one that is not a number, refuses
        assert!(resolve(r#"{"forms": ["FFMA"], "units": ["fma", "alu"], "cadence": 9223372036854775807}"#).is_err());
        assert!(resolve(r#"{"forms": ["FFMA"], "units": ["fma"], "cadence": true}"#).is_err());
    }
}
