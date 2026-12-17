// Copyright (c) 2026 Aroun Demeure
//! Stat-checked, racy-mtime-guarded file store for law.json, pipes.json, identical.json, and rw_annotations.json.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json::{self, or_object, FxBuildHasher, FxMap, Value};
use crate::roles::is_mma_root;

pub const SCHEMA: &str = "sass-isa/timing_law@1";
pub const IDENTICAL_SCHEMA: &str = "sass-isa/timing-identical@1";
pub const CACHE_MAX: usize = 8;
pub const RACY_NS_DEFAULT: i128 = 100_000_000;
const RESOLVE_CACHE_MAX: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileIdent {
    pub mtime_ns: i128,
    pub size: u64,
    pub ino: u64,
    pub ctime_ns: i128,
}

impl FileIdent {
    pub fn from_meta(m: &std::fs::Metadata) -> Self {
        Self {
            mtime_ns: (m.mtime() as i128) * 1_000_000_000 + (m.mtime_nsec() as i128),
            size: m.size(),
            ino: m.ino(),
            ctime_ns: (m.ctime() as i128) * 1_000_000_000 + (m.ctime_nsec() as i128),
        }
    }
}

#[inline]
fn now_ns() -> i128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as i128)
        .unwrap_or(0)
}

#[derive(Debug)]
pub enum StoreError {
    NotFound(String),
    Io(String),
    Law(String),
    Json(String),
}

#[derive(Clone, Debug)]
pub struct LawDoc {
    pub root: Value,
}

/// A list of names, or None for any other value (where Python would take a string's characters, or raise).
fn str_list(v: &Value) -> Option<Vec<String>> {
    v.as_array()?.iter().map(|x| x.as_str().map(str::to_owned)).collect()
}

/// What is wrong with `key: x` in a law entry, for the shapes Python reads otherwise or raises on: a _prov, or a
/// _prov's source, that is set but not an object (dict() builds one from pairs or raises), a status that is not a
/// string (field() passes it on, where libtiming reads unknown), and a measured_producers that is set but not a list
/// of names (Python iterates a string's characters), or under _item_status not a map to statuses.
fn law_shape_problem(key: &str, x: &Value, under_item_status: bool) -> Option<&'static str> {
    let set_not_object = |v: &Value| v.truthy() && !matches!(v, Value::Object(_));
    let is_str = |v: &Value| matches!(v, Value::Str(_));
    match key {
        "_prov" if set_not_object(x) || x.get("source").map_or(false, set_not_object) => {
            Some("a _prov, or a _prov's source, that is not an object")
        }
        "status" | "units_status" if !matches!(x, Value::Str(_) | Value::Null) => Some("a status that is not a string"),
        "measured_producers" if x.truthy() => {
            let ok = if under_item_status {
                x.as_object().map_or(false, |m| m.iter().all(|(_, s)| is_str(s)))
            } else {
                x.as_array().map_or(false, |a| a.iter().all(is_str))
            };
            (!ok).then_some("a measured_producers that is not a list of names")
        }
        _ => None,
    }
}

/// What is wrong with an arch entry's pipe_map, for the shapes resolve.py's rule_for reads otherwise or raises on:
/// a pipe_map or its rules set but of another kind (Python calls .get on the one and iterates the other), a rule
/// that is not an object (.get raises on it), and a rule's forms set but not a list of names (Python iterates a
/// string's characters, and "*" matches every form).
fn pipe_map_problem(e: &Value) -> Option<&'static str> {
    let Some(pm) = e.get("pipe_map").filter(|v| v.truthy()) else { return None };
    if !matches!(pm, Value::Object(_)) {
        return Some("a pipe_map that is not an object");
    }
    let Some(rules) = pm.get("rules").filter(|v| v.truthy()) else { return None };
    let Some(rules) = rules.as_array() else { return Some("pipe_map rules that are not a list") };
    for r in rules {
        if !matches!(r, Value::Object(_)) {
            return Some("a pipe_map rule that is not an object");
        }
        if let Some(forms) = r.get("forms").filter(|v| v.truthy()) {
            if !forms.as_array().map_or(false, |a| a.iter().all(|f| matches!(f, Value::Str(_)))) {
                return Some("a pipe_map rule's forms that are not a list of names");
            }
        }
    }
    None
}

/// Refuses a law whose arch entry is set but not an object (Python's E.get raises on it), whose pipe_map has a
/// shape pipe_map_problem names, or which holds, at any depth of an entry, a shape law_shape_problem names, so the
/// call is answered in Python.
fn check_law_shapes(path: &str, archs: &json::Map) -> Result<(), StoreError> {
    fn walk(v: &Value, under_item_status: bool) -> Result<(), &'static str> {
        match v {
            Value::Array(a) => a.iter().try_for_each(|x| walk(x, false)),
            Value::Object(m) => m.iter().try_for_each(|(k, x)| match law_shape_problem(k, x, under_item_status) {
                Some(why) => Err(why),
                None => walk(x, k.as_str() == "_item_status"),
            }),
            _ => Ok(()),
        }
    }
    for (arch, e) in archs.iter() {
        let checked = if or_object(Some(e)).is_err() {
            Err("an entry that is not an object")
        } else {
            pipe_map_problem(e).map_or_else(|| walk(e, false), Err)
        };
        checked.map_err(|why| StoreError::Law(format!("{path}: {why} (archs.{arch}), which libtiming does not read")))?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct CatalogDoc {
    pub entries: Vec<(String, Value)>,
    pub direct: FxMap<String, usize>,
    pub by_root: FxMap<String, Vec<usize>>,
}

impl CatalogDoc {
    fn from_value(val: Value) -> Result<Self, StoreError> {
        let obj = match val {
            Value::Object(m) => m,
            _ => return Err(StoreError::Json("pipes.json must be a JSON object".to_owned())),
        };
        let mut entries: Vec<(String, Value)> = Vec::with_capacity(obj.len() * 2);
        let mut direct: FxMap<String, usize> =
            HashMap::with_capacity_and_hasher(obj.len() * 2, FxBuildHasher::default());

        for (k, v) in obj.entries {
            if !matches!(v, Value::Object(_)) {
                continue;
            }
            // Python iterates whatever variants holds (a string's characters, or raises on a number), so only a
            // list of names is read here
            let variants: Vec<String> = match v.get("variants") {
                Some(x) if x.truthy() => str_list(x).ok_or_else(|| {
                    StoreError::Json(format!(
                        "pipes.json: {k}'s variants is not a list of names, which libtiming does not read"
                    ))
                })?,
                _ => Vec::new(),
            };
            if let Some(&pos) = direct.get(&k) {
                entries[pos].1 = v.clone();
            } else {
                let pos = entries.len();
                direct.insert(k.clone(), pos);
                entries.push((k, v.clone()));
            }
            for var in variants {
                if !direct.contains_key(&var) {
                    let pos = entries.len();
                    direct.insert(var.clone(), pos);
                    entries.push((var, v.clone()));
                }
            }
        }
        let mut by_root: FxMap<String, Vec<usize>> =
            HashMap::with_capacity_and_hasher(entries.len() / 2 + 16, FxBuildHasher::default());
        for (idx, (k, _)) in entries.iter().enumerate() {
            let root = k.split('.').next().unwrap_or("");
            by_root.entry(root.to_owned()).or_default().push(idx);
        }
        Ok(Self { entries, direct, by_root })
    }

    #[inline]
    pub fn get_direct(&self, key: &str) -> Option<&Value> {
        self.direct.get(key).map(|&i| &self.entries[i].1)
    }
}

#[derive(Clone, Debug)]
pub struct IdenticalEntry {
    pub donor: String,
    pub provenance: String,
    pub unchanged: HashSet<String>,
    pub shared_forms: FxMap<String, HashSet<String>>,
    pub diverged: HashSet<String>,
}

#[derive(Clone, Debug)]
pub struct IdenticalDoc {
    pub archs: FxMap<String, IdenticalEntry>,
}

impl IdenticalDoc {
    /// The donor table, read as resolve.py's identical() reads it. A shape that Python raises on or reads otherwise
    /// (an entry without a string donor and provenance, where Python's e["donor"] raises; a set of names that is
    /// not a list of names, whose characters Python would take; a map that is set but not an object) refuses, so
    /// the call is answered in Python.
    fn from_value(val: Value, path: &str) -> Result<Self, StoreError> {
        let schema = val.get("schema").and_then(Value::as_str);
        if schema != Some(IDENTICAL_SCHEMA) {
            return Err(StoreError::Law(format!(
                "{path}: schema {schema:?}, not {IDENTICAL_SCHEMA}"
            )));
        }
        let refuse = |why: String| StoreError::Law(format!("{path}: {why}, which libtiming does not read"));
        // Python's `x or ()`: an unset or falsy value reads as no names, any other must be a list of names
        let names = |x: Option<&Value>, what: &str| -> Result<HashSet<String>, StoreError> {
            match x {
                Some(v) if v.truthy() => match str_list(v) {
                    Some(l) => Ok(l.into_iter().collect()),
                    None => Err(refuse(format!("{what} is not a list of names"))),
                },
                _ => Ok(HashSet::new()),
            }
        };
        let not_object = |what: String| refuse(format!("{what} is not an object"));
        let mut archs = HashMap::with_capacity_and_hasher(8, FxBuildHasher::default());
        if let Some(m) = or_object(val.get("archs")).map_err(|_| not_object("archs".to_owned()))? {
            for (arch, e) in m.iter() {
                let text = |key: &str| {
                    e.get(key)
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .ok_or_else(|| refuse(format!("{arch} has no {key} name")))
                };
                let donor = text("donor")?;
                let provenance = text("provenance")?;
                let unchanged = names(e.get("unchanged"), &format!("{arch}'s unchanged"))?;
                let mut shared_forms = HashMap::with_capacity_and_hasher(16, FxBuildHasher::default());
                if let Some(sf) = or_object(e.get("shared_forms")).map_err(|_| not_object(format!("{arch}'s shared_forms")))? {
                    for (k, arr_v) in sf.iter() {
                        // frozenset(v) of every value: one that is not a list raises or is read otherwise
                        let set: HashSet<String> = str_list(arr_v)
                            .ok_or_else(|| refuse(format!("{arch}'s shared_forms {k} is not a list of names")))?
                            .into_iter()
                            .collect();
                        shared_forms.insert(k.clone(), set);
                    }
                }
                let du = or_object(e.get("diverged_units")).map_err(|_| not_object(format!("{arch}'s diverged_units")))?;
                let diverged = names(du.and_then(|d| d.get("units")), &format!("{arch}'s diverged units"))?;
                archs.insert(
                    arch.clone(),
                    IdenticalEntry {
                        donor,
                        provenance,
                        unchanged,
                        shared_forms,
                        diverged,
                    },
                );
            }
        }
        Ok(Self { archs })
    }
}

#[derive(Clone, Debug)]
pub struct RwWidthsDoc {
    pub widths: HashMap<String, [usize; 3]>,
}

impl RwWidthsDoc {
    /// The warp MMAs' source widths, read as resolve.py's _schema_mma_widths reads them. A shape that Python
    /// reads otherwise or raises on (a file that is not an object, a nested states string that is not JSON, a
    /// states or operand list of another type, an "R" operand without a non-negative integer width) refuses,
    /// so the call is answered in Python.
    fn from_value(val: Value) -> Result<Self, StoreError> {
        let refuse = |why: String| StoreError::Json(format!("rw_annotations.json: {why}, which libtiming does not read"));
        let Some(obj) = val.as_object() else {
            return Err(refuse("the file is not an object".to_owned()));
        };
        let mut widths = HashMap::new();
        for (var, v) in obj.iter() {
            let root = var.split('_').next().unwrap_or("");
            if !is_mma_root(root) || !matches!(v, Value::Object(_)) {
                continue;
            }
            let parsed;
            let st = match v.get("states") {
                Some(Value::Str(s)) => {
                    parsed = json::parse(s.as_bytes()).map_err(|e| refuse(format!("{var}'s states is not JSON ({e})")))?;
                    &parsed
                }
                Some(other) => other,
                None => continue,
            };
            if !st.truthy() {
                continue;
            }
            let Some(st_obj) = st.as_object() else {
                return Err(refuse(format!("{var}'s states is not an object")));
            };
            for (form, ops_v) in st_obj.iter() {
                if !ops_v.truthy() {
                    continue;
                }
                let Some(ops) = ops_v.as_array() else {
                    return Err(refuse(format!("{var}'s {form} is not a list")));
                };
                let mut rs = Vec::with_capacity(3);
                for o in ops {
                    let Some(arr) = o.as_array() else { continue };
                    if arr.first().and_then(Value::as_str) != Some("R") {
                        continue;
                    }
                    match arr.get(1) {
                        Some(Value::Int(w)) if *w >= 0 => rs.push(*w as usize),
                        _ => return Err(refuse(format!("{var}'s {form} has an R operand without a width"))),
                    }
                }
                if rs.len() >= 3 {
                    widths.insert(form.clone(), [rs[0], rs[1], rs[2]]);
                }
            }
        }
        Ok(Self { widths })
    }
}

struct CachedFile<T> {
    ident: FileIdent,
    data: Arc<T>,
}

#[derive(Clone)]
pub struct CachedResolve {
    pub val: Arc<Value>,
    pub marshal_bytes: Arc<Vec<u8>>,
    pub donor: Option<String>,
}

/// One raw_ready answer the store keeps: its marshal bytes (None for a None answer) and the donors it read.
#[derive(Clone, Debug)]
pub struct CachedRawReady {
    pub marshal_bytes: Option<Arc<Vec<u8>>>,
    pub pdonor: Option<String>,
    pub cdonor: Option<String>,
}

/// One answer of pred_result, upred_result or guard_read that the store keeps (law.rs answer_memo): its marshal
/// bytes (None for a None answer), the donor it read, and every file it was computed from with the identity that
/// file had then (None for a file that was not there).
pub struct CachedAnswer {
    pub reads: Vec<(String, Option<FileIdent>)>,
    pub marshal_bytes: Option<Arc<Vec<u8>>>,
    pub donor: Option<String>,
}

/// A file's identity now: Some(None) when it is not there, and None when it cannot be stat'ed, which matches no
/// kept identity.
fn ident_now(path: &str) -> Option<Option<FileIdent>> {
    match std::fs::metadata(path) {
        Ok(m) => Some(Some(FileIdent::from_meta(&m))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(None),
        Err(_) => None,
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct FastMemoKeyParts {
    pub law_path: String,
    pub law_ident: FileIdent,
    pub cat_ident: Option<FileIdent>,
    pub idn_ident: Option<FileIdent>,
    pub rw_ident: Option<FileIdent>,
    pub donor_cat_ident: Option<FileIdent>,
}

pub struct TimingStore {
    laws: Vec<(String, CachedFile<LawDoc>)>,
    cats: FxMap<String, CachedFile<CatalogDoc>>,
    idns: FxMap<String, CachedFile<IdenticalDoc>>,
    rws: FxMap<String, CachedFile<RwWidthsDoc>>,
    resolve_memo: FxMap<String, (ResolveMemoKeyParts, CachedResolve)>,
    resolve_order: std::collections::VecDeque<String>,
    raw_memo: FxMap<String, (FastMemoKeyParts, CachedRawReady)>,
    raw_order: std::collections::VecDeque<String>,
    answer_memo: FxMap<String, CachedAnswer>,
    answer_order: std::collections::VecDeque<String>,
    /// While law.rs answer_memo computes an answer: each file a load_* call read, with the identity it read and
    /// whether that read was held (settled, and for the law also older than the racy window); None otherwise.
    pub reads: Option<Vec<(String, Option<FileIdent>, bool)>>,
    /// The identities of the law, the arch's catalog, identical.json and the donor's catalog that the last
    /// resolve_cached answered from, or None when one of them was not settled. timing_resolve_packed reports them
    /// under the same lock hold (lib.rs write_idents).
    pub last_resolve_idents: Option<[Option<FileIdent>; 4]>,
}

#[derive(PartialEq, Eq)]
struct ResolveMemoKeyParts {
    law_path: String,
    law_ident: FileIdent,
    cat_ident: Option<FileIdent>,
    idn_ident: Option<FileIdent>,
    donor_cat_ident: Option<FileIdent>,
}

impl TimingStore {
    fn new() -> Self {
        Self {
            laws: Vec::with_capacity(CACHE_MAX),
            cats: HashMap::with_capacity_and_hasher(16, FxBuildHasher::default()),
            idns: HashMap::with_capacity_and_hasher(4, FxBuildHasher::default()),
            rws: HashMap::with_capacity_and_hasher(16, FxBuildHasher::default()),
            resolve_memo: HashMap::with_capacity_and_hasher(1024, FxBuildHasher::default()),
            resolve_order: std::collections::VecDeque::with_capacity(RESOLVE_CACHE_MAX),
            raw_memo: HashMap::with_capacity_and_hasher(1024, FxBuildHasher::default()),
            raw_order: std::collections::VecDeque::with_capacity(RESOLVE_CACHE_MAX),
            answer_memo: HashMap::with_capacity_and_hasher(1024, FxBuildHasher::default()),
            answer_order: std::collections::VecDeque::with_capacity(RESOLVE_CACHE_MAX),
            reads: None,
            last_resolve_idents: None,
        }
    }

    /// Records one file read for the answer being computed, if one is (law.rs answer_memo). A file read twice
    /// with two identities changed during the computation, so the answer is not held.
    pub fn note_read(&mut self, path: &str, ident: Option<FileIdent>, held: bool) {
        let Some(reads) = self.reads.as_mut() else { return };
        match reads.iter_mut().find(|r| r.0 == path) {
            Some(r) => r.2 = r.2 && held && r.1 == ident,
            None => reads.push((path.to_owned(), ident, held)),
        }
    }

    /// The bytes of path read whole, with the identity they were read under, whether the file kept that identity
    /// through the read (settled), and when the read began (for the racy window).
    pub(crate) fn read_checked(path: &str) -> Result<(FileIdent, Vec<u8>, bool, i128), StoreError> {
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::NotFound(path.to_owned()));
            }
            Err(e) => return Err(StoreError::Io(format!("{path}: {e}"))),
        };
        let ident = FileIdent::from_meta(&meta);
        let start = now_ns();
        let mut f = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::NotFound(path.to_owned()));
            }
            Err(e) => return Err(StoreError::Io(format!("{path}: {e}"))),
        };
        let mut raw = Vec::with_capacity(meta.size() as usize);
        f.read_to_end(&mut raw)
            .map_err(|e| StoreError::Io(format!("{path}: {e}")))?;
        let fident = f
            .metadata()
            .map(|m| FileIdent::from_meta(&m))
            .map_err(|e| StoreError::Io(format!("{path}: {e}")))?;
        let post = std::fs::metadata(path)
            .map(|m| FileIdent::from_meta(&m))
            .ok();
        let settled = post == Some(ident) && fident == ident && (raw.len() as u64) == ident.size;
        Ok((ident, raw, settled, start))
    }

    pub fn load_law(&mut self, path: &str, racy_ns: i128) -> Result<(FileIdent, Arc<LawDoc>, bool), StoreError> {
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::NotFound(path.to_owned()));
            }
            Err(e) => return Err(StoreError::Io(format!("{path}: {e}"))),
        };
        let ident = FileIdent::from_meta(&meta);
        if let Some(pos) = self.laws.iter().position(|(p, c)| p == path && c.ident == ident) {
            let entry = self.laws.remove(pos);
            let doc = Arc::clone(&entry.1.data);
            self.laws.push(entry);
            self.note_read(path, Some(ident), true);
            return Ok((ident, doc, true));
        }
        let (fident, raw, settled, start) = Self::read_checked(path)?;
        let val = json::parse(&raw).map_err(|e| StoreError::Law(format!("{path} is not JSON: {e}")))?;
        let schema_ok = val.get("schema").and_then(Value::as_str) == Some(SCHEMA);
        let archs_ok = matches!(val.get("archs"), Some(Value::Object(_)));
        if !schema_ok || !archs_ok {
            return Err(StoreError::Law(format!("{path} is not a {SCHEMA} file")));
        }
        if let Some(archs) = val.get("archs").and_then(Value::as_object) {
            check_law_shapes(path, archs)?;
        }
        let doc = Arc::new(LawDoc { root: val });
        let held = settled && fident == ident && (start - fident.ctime_ns) >= racy_ns;
        if held {
            if let Some(pos) = self.laws.iter().position(|(p, _)| p == path) {
                self.laws.remove(pos);
            }
            self.laws.push((
                path.to_owned(),
                CachedFile {
                    ident,
                    data: Arc::clone(&doc),
                },
            ));
            while self.laws.len() > CACHE_MAX {
                self.laws.remove(0);
            }
        }
        self.note_read(path, Some(fident), held);
        Ok((fident, doc, held))
    }

    pub fn load_catalog(
        &mut self,
        arch: &str,
        base: &str,
    ) -> Result<(Option<FileIdent>, Option<Arc<CatalogDoc>>, bool), StoreError> {
        let path = format!("{}/schemas/{}/pipes.json", base.trim_end_matches('/'), arch);
        let got = self.load_catalog_at(path.clone())?;
        self.note_read(&path, got.0, got.2);
        Ok(got)
    }

    fn load_catalog_at(
        &mut self,
        path: String,
    ) -> Result<(Option<FileIdent>, Option<Arc<CatalogDoc>>, bool), StoreError> {
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.cats.remove(&path);
                return Ok((None, None, true));
            }
            Err(e) => return Err(StoreError::Io(format!("{path}: {e}"))),
        };
        let ident = FileIdent::from_meta(&meta);
        if let Some(hit) = self.cats.get(&path) {
            if hit.ident == ident {
                return Ok((Some(ident), Some(Arc::clone(&hit.data)), true));
            }
        }
        let (fident, raw, settled, _) = match Self::read_checked(&path) {
            Ok(x) => x,
            Err(StoreError::NotFound(_)) => {
                self.cats.remove(&path);
                return Ok((None, None, true));
            }
            Err(e) => return Err(e),
        };
        let val = json::parse(&raw).map_err(|e| StoreError::Json(format!("{path}: {e}")))?;
        let doc = Arc::new(CatalogDoc::from_value(val)?);
        // kept under the identity of the bytes read (fident), which differs from the first stat's when the file
        // changed between the two, so a parse is never held under another file's identity
        if settled {
            self.cats.insert(
                path,
                CachedFile {
                    ident: fident,
                    data: Arc::clone(&doc),
                },
            );
        } else {
            self.cats.remove(&path);
        }
        Ok((Some(fident), Some(doc), settled))
    }

    pub fn load_identical(
        &mut self,
        base: &str,
    ) -> Result<(Option<FileIdent>, Option<Arc<IdenticalDoc>>, bool), StoreError> {
        let path = format!("{}/timing/identical.json", base.trim_end_matches('/'));
        let got = self.load_identical_at(path.clone())?;
        self.note_read(&path, got.0, got.2);
        Ok(got)
    }

    fn load_identical_at(
        &mut self,
        path: String,
    ) -> Result<(Option<FileIdent>, Option<Arc<IdenticalDoc>>, bool), StoreError> {
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.idns.remove(&path);
                return Ok((None, None, true));
            }
            Err(e) => return Err(StoreError::Io(format!("{path}: {e}"))),
        };
        let ident = FileIdent::from_meta(&meta);
        if let Some(hit) = self.idns.get(&path) {
            if hit.ident == ident {
                return Ok((Some(ident), Some(Arc::clone(&hit.data)), true));
            }
        }
        let (fident, raw, settled, _) = match Self::read_checked(&path) {
            Ok(x) => x,
            Err(StoreError::NotFound(_)) => {
                self.idns.remove(&path);
                return Ok((None, None, true));
            }
            Err(e) => return Err(e),
        };
        let val = json::parse(&raw).map_err(|e| StoreError::Law(format!("{path}: {e}")))?;
        let doc = Arc::new(IdenticalDoc::from_value(val, &path)?);
        if settled {
            self.idns.insert(
                path,
                CachedFile {
                    ident: fident,
                    data: Arc::clone(&doc),
                },
            );
        } else {
            self.idns.remove(&path);
        }
        Ok((Some(fident), Some(doc), settled))
    }

    pub fn load_rw_widths(
        &mut self,
        arch: &str,
        base: &str,
    ) -> Result<(Option<FileIdent>, Option<Arc<RwWidthsDoc>>, bool), StoreError> {
        let path = format!("{}/schemas/{}/rw_annotations.json", base.trim_end_matches('/'), arch);
        let got = self.load_rw_widths_at(path.clone())?;
        self.note_read(&path, got.0, got.2);
        Ok(got)
    }

    fn load_rw_widths_at(
        &mut self,
        path: String,
    ) -> Result<(Option<FileIdent>, Option<Arc<RwWidthsDoc>>, bool), StoreError> {
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.rws.remove(&path);
                return Ok((None, None, true));
            }
            Err(_) => return Ok((None, None, false)),
        };
        let ident = FileIdent::from_meta(&meta);
        if let Some(hit) = self.rws.get(&path) {
            if hit.ident == ident {
                return Ok((Some(ident), Some(Arc::clone(&hit.data)), true));
            }
        }
        // a file that was there when stat ran but cannot be read now raises in Python (open), so it refuses here
        let (fident, raw, settled, _) = Self::read_checked(&path)?;
        let val = json::parse(&raw).map_err(|e| StoreError::Json(format!("{path}: {e}")))?;
        let doc = Arc::new(RwWidthsDoc::from_value(val)?);
        if settled {
            self.rws.insert(
                path,
                CachedFile {
                    ident: fident,
                    data: Arc::clone(&doc),
                },
            );
        } else {
            self.rws.remove(&path);
        }
        Ok((Some(fident), Some(doc), settled))
    }

    pub fn forget(&mut self, path: &str) {
        self.laws.retain(|(p, _)| p != path);
        self.resolve_memo.clear();
        self.resolve_order.clear();
        self.raw_memo.clear();
        self.raw_order.clear();
        self.answer_memo.clear();
        self.answer_order.clear();
    }

    /// The answer kept under key, if every file it was computed from still has the identity it had then.
    pub fn get_answer(&self, key: &str) -> Option<&CachedAnswer> {
        let hit = self.answer_memo.get(key)?;
        hit.reads.iter().all(|(p, ident)| ident_now(p) == Some(*ident)).then_some(hit)
    }

    pub fn put_answer(&mut self, key: String, val: CachedAnswer) {
        if !self.answer_memo.contains_key(&key) {
            if self.answer_order.len() >= RESOLVE_CACHE_MAX {
                if let Some(old) = self.answer_order.pop_front() {
                    self.answer_memo.remove(&old);
                }
            }
            self.answer_order.push_back(key.clone());
        }
        self.answer_memo.insert(key, val);
    }

    pub fn get_raw_memo(
        &self,
        key: &str,
        parts: &FastMemoKeyParts,
    ) -> Option<&CachedRawReady> {
        let (p, res) = self.raw_memo.get(key)?;
        if p == parts { Some(res) } else { None }
    }

    pub fn put_raw_memo(
        &mut self,
        key: String,
        parts: FastMemoKeyParts,
        val: CachedRawReady,
    ) {
        if !self.raw_memo.contains_key(&key) {
            if self.raw_order.len() >= RESOLVE_CACHE_MAX {
                if let Some(old) = self.raw_order.pop_front() {
                    self.raw_memo.remove(&old);
                }
            }
            self.raw_order.push_back(key.clone());
        }
        self.raw_memo.insert(key, (parts, val));
    }

    pub fn get_resolve_memo(
        &self,
        composite_key: &str,
        law_path: &str,
        law_ident: FileIdent,
        cat_ident: Option<FileIdent>,
        idn_ident: Option<FileIdent>,
        donor_cat_ident: Option<FileIdent>,
    ) -> Option<&CachedResolve> {
        let (parts, res) = self.resolve_memo.get(composite_key)?;
        if parts.law_path == law_path
            && parts.law_ident == law_ident
            && parts.cat_ident == cat_ident
            && parts.idn_ident == idn_ident
            && parts.donor_cat_ident == donor_cat_ident
        {
            Some(res)
        } else {
            None
        }
    }

    pub fn put_resolve_memo(
        &mut self,
        composite_key: String,
        law_path: String,
        law_ident: FileIdent,
        cat_ident: Option<FileIdent>,
        idn_ident: Option<FileIdent>,
        donor_cat_ident: Option<FileIdent>,
        val: CachedResolve,
    ) {
        if !self.resolve_memo.contains_key(&composite_key) {
            if self.resolve_order.len() >= RESOLVE_CACHE_MAX {
                if let Some(old) = self.resolve_order.pop_front() {
                    self.resolve_memo.remove(&old);
                }
            }
            self.resolve_order.push_back(composite_key.clone());
        }
        self.resolve_memo.insert(
            composite_key,
            (
                ResolveMemoKeyParts {
                    law_path,
                    law_ident,
                    cat_ident,
                    idn_ident,
                    donor_cat_ident,
                },
                val,
            ),
        );
    }
}

pub fn make_resolve_key(arch: &str, mnemonic: &str, text: Option<&str>, base: &str) -> String {
    match text {
        Some(t) => format!("{base}\x00{arch}\x00{mnemonic}\x001{t}"),
        None => format!("{base}\x00{arch}\x00{mnemonic}\x000"),
    }
}

/// An answer_memo key: the family's letter, then each part with its length, so no two calls share a key.
pub fn make_answer_key(family: char, parts: &[&str]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(parts.iter().map(|p| p.len() + 8).sum::<usize>() + 1);
    s.push(family);
    for p in parts {
        let _ = write!(s, "{}:{};", p.len(), p);
    }
    s
}

pub fn make_raw_key(
    base: &str,
    arch: &str,
    guard: bool,
    prod_text: &str,
    cons_text: &str,
    reg: &str,
) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(
        base.len() + arch.len() + prod_text.len() + cons_text.len() + reg.len() + 24,
    );
    let _ = write!(
        s,
        "{}:{};{}:{};{};{}:{};{}:{};{}:{}",
        base.len(),
        base,
        arch.len(),
        arch,
        u8::from(guard),
        prod_text.len(),
        prod_text,
        cons_text.len(),
        cons_text,
        reg.len(),
        reg
    );
    s
}

static STORE: OnceLock<Mutex<TimingStore>> = OnceLock::new();

pub fn global_store() -> &'static Mutex<TimingStore> {
    STORE.get_or_init(|| Mutex::new(TimingStore::new()))
}

pub fn ensure_parent_dir_exists_check(path: &str) -> bool {
    Path::new(path).exists()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn widths(raw: &str) -> Result<HashMap<String, [usize; 3]>, StoreError> {
        RwWidthsDoc::from_value(json::parse(raw.as_bytes()).unwrap()).map(|d| d.widths)
    }

    /// rw_annotations.json read as resolve.py's _schema_mma_widths reads it, and every shape that Python
    /// reads otherwise or raises on refuses, where libtiming used to skip it and answer without the widths.
    #[test]
    fn rw_widths_read_the_clean_shape_and_refuse_the_rest() {
        let clean = r#"{"HMMA_X": {"states": "{\"HMMA.16816.F32\": [[\"R\", 4], [\"P\", 1], [\"R\", 2], [\"R\", 4]]}"}}"#;
        assert_eq!(widths(clean).unwrap().get("HMMA.16816.F32"), Some(&[4, 2, 4]));
        // not an MMA, an empty states and an empty operand list are read as Python reads them: nothing
        assert!(widths(r#"{"IADD3_X": {"states": "not json"}, "HMMA_Y": {"states": {}}, "HMMA_Z": {"states": {"F": []}}}"#)
            .unwrap()
            .is_empty());
        for bad in [
            r#"[]"#,
            r#"{"HMMA_X": {"states": "not json"}}"#,
            r#"{"HMMA_X": {"states": [1]}}"#,
            r#"{"HMMA_X": {"states": {"F": 3}}}"#,
            r#"{"HMMA_X": {"states": {"F": [["R"]]}}}"#,
            r#"{"HMMA_X": {"states": {"F": [["R", -1]]}}}"#,
            r#"{"HMMA_X": {"states": {"F": [["R", 2.0]]}}}"#,
        ] {
            assert!(widths(bad).is_err(), "{bad} should refuse");
        }
    }

    /// law.json, pipes.json and identical.json shapes that Python reads otherwise or raises on refuse, so the
    /// call is answered in Python, while the shapes the shipped files hold are read.
    #[test]
    fn shapes_python_reads_otherwise_refuse() {
        let law = |entry: &str| {
            let archs = json::parse(format!(r#"{{"sm_x": {entry}}}"#).as_bytes()).unwrap();
            check_law_shapes("law.json", archs.as_object().unwrap())
        };
        for good in [
            r#"{"_prov": {"status": "measured", "source": {"gpu": "g"}}, "alu": {"status": null}}"#,
            r#"{"upredicate": {"measured_producers": ["ISETP"], "_item_status": {"measured_producers": {"ISETP": "measured"}}}}"#,
        ] {
            assert!(law(good).is_ok(), "{good} should read");
        }
        for bad in [
            r#"1"#,
            r#"{"_prov": [["status", "measured"]]}"#,
            r#"{"alu": {"_prov": {"source": "lab"}}}"#,
            r#"{"alu": {"status": true}}"#,
            r#"{"alu": [{"units_status": 3}]}"#,
            r#"{"upredicate": {"measured_producers": "ISETP"}}"#,
            r#"{"upredicate": {"_item_status": {"measured_producers": ["ISETP"]}}}"#,
        ] {
            assert!(law(bad).is_err(), "{bad} should refuse");
        }

        let cat = |raw: &str| CatalogDoc::from_value(json::parse(raw.as_bytes()).unwrap());
        let doc = cat(r#"{"IADD3": {"variants": ["IADD3.X"]}, "MOV": {"variants": null}}"#).unwrap();
        assert!(doc.get_direct("IADD3.X").is_some() && doc.get_direct("MOV").is_some());
        assert!(cat(r#"{"IADD3": {"variants": "IADD3.X"}}"#).is_err());

        let idn = |entry: &str| {
            let raw = format!(r#"{{"schema": "{IDENTICAL_SCHEMA}", "archs": {{"sm_y": {entry}}}}}"#);
            IdenticalDoc::from_value(json::parse(raw.as_bytes()).unwrap(), "identical.json")
        };
        let doc = idn(r#"{"donor": "sm_x", "provenance": "p", "unchanged": ["IADD3"], "shared_forms": {"HMMA": ["HMMA.16816"]}, "diverged_units": {"units": ["fp64"]}}"#).unwrap();
        let e = &doc.archs["sm_y"];
        assert_eq!((e.donor.as_str(), e.unchanged.len(), e.shared_forms["HMMA"].len(), e.diverged.len()), ("sm_x", 1, 1, 1));
        for bad in [
            r#"{"donor": "sm_x"}"#,
            r#"{"donor": "sm_x", "provenance": "p", "unchanged": "IADD3"}"#,
            r#"{"donor": "sm_x", "provenance": "p", "shared_forms": {"HMMA": "HMMA.16816"}}"#,
            r#"{"donor": "sm_x", "provenance": "p", "diverged_units": ["fp64"]}"#,
        ] {
            assert!(idn(bad).is_err(), "{bad} should refuse");
        }
    }
}
