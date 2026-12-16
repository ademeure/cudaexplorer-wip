// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! The `cuda-edit/compose@1` spec parser and the `compose@1` JSON report.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use crate::cubin::INSTR_BYTES;
use crate::json::{self, json_string, Value};

use super::{err, SCHEMA};

/// A parsed `cuda-edit/compose@1` document.
#[derive(Clone, Debug)]
pub struct Spec {
    /// The shell cubin, whose one kernel becomes the composed kernel.
    pub shell: PathBuf,
    /// The shell kernel's name.
    pub kernel: String,
    /// The whole new `.text.<kernel>`, 16-byte rows.
    pub text: PathBuf,
    /// Ranges of the new text and where they came from, sorted by `at`, not overlapping.
    pub pieces: Vec<Piece>,
    /// The whole new `.nv.constant2.<kernel>` (the jump tables).
    pub constant2: Option<PathBuf>,
    /// The whole new `.nv.constant3` and its object symbols.
    pub constant3: Option<Constant3>,
    /// The kernel's stack records in the global `.nv.info`.
    pub stack: Option<Stack>,
    /// nvcc's own PTX of an input cubin, by the cubin's path: the composed `.nv_debug_ptx_txt`
    /// holds it in place of the copy ptxas embedded, which drops the `.loc` lines
    /// (see [`super::line::ptx_records`]).
    pub ptx: Vec<(PathBuf, PathBuf)>,
}

/// Where a piece's rows came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PieceFrom {
    /// The shell kernel's own rows at `offset`.
    Shell,
    /// Rows the composer generated, with no metadata.
    New,
    /// Rows of `kernel` in another cubin, at `offset`.
    Cubin { path: PathBuf, kernel: String },
}

/// One range of the composed text: `len` bytes at `at`.
#[derive(Clone, Debug)]
pub struct Piece {
    pub at: u32,
    pub len: u32,
    pub from: PieceFrom,
    /// The rows' offset in their source kernel's text (0 for a new piece).
    pub offset: u32,
    /// The local function symbol that covers the piece (required for a copied piece that does not
    /// `continue` one).
    pub symbol: Option<String>,
    /// The function a copied piece continues: the symbol of the nearest copied piece before it,
    /// whose source rows it carries on from, past new rows the composer put between them. That
    /// symbol then covers the whole run of pieces (see [`super::plan::Plan::run`]).
    pub continues: Option<String>,
    /// The source function whose per-function records the piece's symbol inherits.
    pub source_symbol: Option<String>,
    /// A new piece's own stack frame in bytes, the amount it moves R1 down: its symbol's
    /// EIATTR_FRAME_SIZE.
    pub frame: Option<u32>,
    /// A new piece's line info: the file its rows were generated from, and each row's line in it
    /// (0 for none), so its rows map to a source like copied ones.
    pub lines: Option<NewLines>,
}

/// The source lines of a new piece's rows, one per 16-byte row.
#[derive(Clone, Debug)]
pub struct NewLines {
    pub file: PathBuf,
    pub rows: Vec<u32>,
}

/// `.nv.constant3`'s new bytes and the object symbols in it.
#[derive(Clone, Debug)]
pub struct Constant3 {
    pub path: PathBuf,
    pub symbols: Vec<ConstSymbol>,
}

/// One object symbol of `.nv.constant3`.
#[derive(Clone, Debug)]
pub struct ConstSymbol {
    pub name: String,
    pub offset: u32,
    pub size: u32,
}

/// The kernel's stack records; a field left out keeps the shell's record.
#[derive(Clone, Debug, Default)]
pub struct Stack {
    pub frame: Option<u32>,
    pub min: Option<u32>,
    pub max: Option<u32>,
}

impl Spec {
    /// Parse a spec. A relative path is read against `base` (the spec's directory). Every key the
    /// schema does not name is refused, so a misspelled key fails instead of being ignored.
    pub fn parse_json(text: &str, base: &Path) -> io::Result<Spec> {
        let doc = json::parse(text, "compose spec JSON")?;
        let top = fields(&doc, "the spec")?;
        only_keys(
            top,
            &[
                "schema",
                "shell",
                "kernel",
                "text",
                "pieces",
                "constant2",
                "constant3",
                "stack",
                "ptx",
            ],
            "the spec",
        )?;
        let schema = string(top, "schema", "the spec")?;
        if schema != SCHEMA {
            return Err(err(format!(
                "the spec's schema `{schema}` is not `{SCHEMA}`"
            )));
        }
        let Some(Value::Arr(raw_pieces)) = json::get(top, "pieces") else {
            return Err(err("the spec has no `pieces` array"));
        };
        let mut pieces = Vec::with_capacity(raw_pieces.len());
        for (i, v) in raw_pieces.iter().enumerate() {
            pieces.push(parse_piece(v, i, base)?);
        }
        let constant3 = match json::get(top, "constant3") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let f = fields(v, "`constant3`")?;
                only_keys(f, &["path", "symbols"], "`constant3`")?;
                let mut symbols = Vec::new();
                match json::get(f, "symbols") {
                    None | Some(Value::Null) => {}
                    Some(Value::Arr(list)) => {
                        for (i, s) in list.iter().enumerate() {
                            let what = format!("`constant3` symbol {i}");
                            let sf = fields(s, &what)?;
                            only_keys(sf, &["name", "offset", "size"], &what)?;
                            symbols.push(ConstSymbol {
                                name: string(sf, "name", &what)?,
                                offset: number(sf, "offset", &what)?,
                                size: number(sf, "size", &what)?,
                            });
                        }
                    }
                    Some(_) => return Err(err("`constant3.symbols` must be an array")),
                }
                Some(Constant3 {
                    path: path(f, "path", base, "`constant3`")?,
                    symbols,
                })
            }
        };
        let stack = match json::get(top, "stack") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let f = fields(v, "`stack`")?;
                only_keys(f, &["frame", "min", "max"], "`stack`")?;
                Some(Stack {
                    frame: opt_number(f, "frame", "`stack`")?,
                    min: opt_number(f, "min", "`stack`")?,
                    max: opt_number(f, "max", "`stack`")?,
                })
            }
        };
        let mut ptx = Vec::new();
        match json::get(top, "ptx") {
            None | Some(Value::Null) => {}
            Some(Value::Obj(map)) => {
                for (cubin, _) in map {
                    let c = PathBuf::from(cubin);
                    ptx.push((
                        if c.is_absolute() { c } else { base.join(c) },
                        path(map, cubin, base, "`ptx`")?,
                    ));
                }
            }
            Some(_) => return Err(err("`ptx` must be an object of cubin path -> PTX path")),
        }
        Ok(Spec {
            ptx,
            shell: path(top, "shell", base, "the spec")?,
            kernel: string(top, "kernel", "the spec")?,
            text: path(top, "text", base, "the spec")?,
            pieces,
            constant2: match json::get(top, "constant2") {
                None | Some(Value::Null) => None,
                Some(_) => Some(path(top, "constant2", base, "the spec")?),
            },
            constant3,
            stack,
        })
    }
}

fn parse_piece(v: &Value, i: usize, base: &Path) -> io::Result<Piece> {
    let what = format!("piece {i}");
    let f = fields(v, &what)?;
    let from = match json::get(f, "from") {
        Some(Value::Str(s)) if s == "shell" => PieceFrom::Shell,
        Some(Value::Str(s)) if s == "new" => PieceFrom::New,
        Some(Value::Obj(src)) => {
            let w = format!("{what} `from`");
            only_keys(src, &["cubin", "kernel"], &w)?;
            PieceFrom::Cubin {
                path: path(src, "cubin", base, &w)?,
                kernel: string(src, "kernel", &w)?,
            }
        }
        _ => {
            return Err(err(format!(
                "{what}: `from` must be \"shell\", \"new\" or {{\"cubin\": ..., \"kernel\": ...}}"
            )))
        }
    };
    let allowed: &[&str] = match from {
        PieceFrom::Shell => &["at", "len", "from", "offset"],
        PieceFrom::New => &["at", "len", "from", "symbol", "frame", "lines"],
        PieceFrom::Cubin { .. } => &[
            "at",
            "len",
            "from",
            "offset",
            "symbol",
            "source_symbol",
            "continues",
        ],
    };
    only_keys(f, allowed, &what)?;
    let symbol = opt_string(f, "symbol", &what)?;
    let continues = opt_string(f, "continues", &what)?;
    if matches!(from, PieceFrom::Cubin { .. }) && symbol.is_none() == continues.is_none() {
        return Err(err(format!(
            "{what}: a piece copied from another cubin needs a `symbol` (its local function \
             symbol) or `continues` (the function it carries on), not both"
        )));
    }
    let frame = opt_number(f, "frame", &what)?;
    if frame.is_some() && symbol.is_none() {
        return Err(err(format!(
            "{what}: a `frame` is the frame of the piece's function, so it needs a `symbol`"
        )));
    }
    let len = number(f, "len", &what)?;
    let lines = match json::get(f, "lines") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let w = format!("{what} `lines`");
            let lf = fields(v, &w)?;
            only_keys(lf, &["file", "rows"], &w)?;
            let Some(Value::Arr(raw)) = json::get(lf, "rows") else {
                return Err(err(format!("{w} has no `rows` array")));
            };
            let rows = raw
                .iter()
                .map(|r| match r {
                    Value::Num(n) if (0..=u32::MAX as i64).contains(n) => Ok(*n as u32),
                    _ => Err(err(format!("{w}: each row's line is a whole number"))),
                })
                .collect::<io::Result<Vec<u32>>>()?;
            if rows.len() as u64 * INSTR_BYTES as u64 != len as u64 {
                return Err(err(format!(
                    "{w} names {} rows' lines, but the piece holds {} rows",
                    rows.len(),
                    len / INSTR_BYTES
                )));
            }
            Some(NewLines {
                file: path(lf, "file", base, &w)?,
                rows,
            })
        }
    };
    Ok(Piece {
        at: number(f, "at", &what)?,
        len,
        lines,
        offset: match from {
            PieceFrom::New => 0,
            _ => number(f, "offset", &what)?,
        },
        symbol,
        continues,
        source_symbol: opt_string(f, "source_symbol", &what)?,
        frame,
        from,
    })
}

fn fields<'v>(v: &'v Value, what: &str) -> io::Result<&'v [(String, Value)]> {
    match v {
        Value::Obj(f) => Ok(f),
        _ => Err(err(format!("{what} must be an object"))),
    }
}

fn only_keys(f: &[(String, Value)], allowed: &[&str], what: &str) -> io::Result<()> {
    match f.iter().find(|(k, _)| !allowed.contains(&k.as_str())) {
        Some((k, _)) => Err(err(format!("{what} has an unknown key `{k}`"))),
        None => Ok(()),
    }
}

fn string(f: &[(String, Value)], key: &str, what: &str) -> io::Result<String> {
    opt_string(f, key, what)?.ok_or_else(|| err(format!("{what} has no `{key}`")))
}

fn opt_string(f: &[(String, Value)], key: &str, what: &str) -> io::Result<Option<String>> {
    match json::get(f, key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Str(s)) if !s.is_empty() && !s.contains('\0') => Ok(Some(s.clone())),
        Some(_) => Err(err(format!("{what}: `{key}` must be a non-empty string"))),
    }
}

fn number(f: &[(String, Value)], key: &str, what: &str) -> io::Result<u32> {
    opt_number(f, key, what)?.ok_or_else(|| err(format!("{what} has no `{key}`")))
}

fn opt_number(f: &[(String, Value)], key: &str, what: &str) -> io::Result<Option<u32>> {
    match json::get(f, key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Num(n)) if (0..=u32::MAX as i64).contains(n) => Ok(Some(*n as u32)),
        Some(_) => Err(err(format!(
            "{what}: `{key}` must be a whole number from 0 to 2^32-1"
        ))),
    }
}

fn path(f: &[(String, Value)], key: &str, base: &Path, what: &str) -> io::Result<PathBuf> {
    let p = PathBuf::from(string(f, key, what)?);
    Ok(if p.is_absolute() { p } else { base.join(p) })
}

/// What a compose wrote: cuda-edit prints it as the `compose@1` line.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub kernel: String,
    pub text_len: u32,
    pub pieces: usize,
    /// Offset-bearing `.nv.info.<kernel>` records written, per attribute name.
    pub records: BTreeMap<&'static str, usize>,
    /// Local function symbols created for pieces.
    pub symbols_added: Vec<String>,
    /// Shell symbols that moved or now describe a piece.
    pub symbols_moved: usize,
    /// Shell symbols dropped with their code or their bytes.
    pub symbols_dropped: Vec<String>,
    /// Rows written per line section, not counting the end of the sequence.
    pub line_rows: Vec<(String, usize)>,
    pub line_files_added: usize,
    pub debug_str_added: usize,
    /// `.debug_frame` FDEs kept from the shell, dropped with their functions, copied from sources.
    pub frames_kept: usize,
    pub frames_dropped: usize,
    pub frames_copied: usize,
    pub constant2: Option<usize>,
    pub constant3: Option<usize>,
    /// The constant banks compose created because the shell had none.
    pub sections_created: Vec<String>,
    pub frame_size: Option<u32>,
    pub min_stack_size: Option<u32>,
    pub max_stack_size: Option<u32>,
    /// The kernel's EIATTR_REGCOUNT (the shell's) and the largest of the source kernels'.
    pub regcount: Option<u32>,
    pub source_regcount: Option<u32>,
    /// The static shared memory the kernel declares (the shell's) and the most a source declares.
    pub shared: u64,
    pub source_shared: u64,
    pub mercury_emptied: usize,
    /// The shell's `.nv.compat` records raised to a source's value ([`super::plan::compat_rule`]).
    pub compat_raised: Vec<&'static str>,
}

impl Report {
    pub fn to_json(&self) -> String {
        let opt = |v: Option<u32>| v.map_or("null".to_string(), |v| v.to_string());
        let optz = |v: Option<usize>| v.map_or("null".to_string(), |v| v.to_string());
        let names = |v: &[String]| {
            let items: Vec<String> = v.iter().map(|s| json_string(s)).collect();
            format!("[{}]", items.join(", "))
        };
        let records: Vec<String> = self
            .records
            .iter()
            .map(|(k, v)| format!("{}: {v}", json_string(k)))
            .collect();
        let lines: Vec<String> = self
            .line_rows
            .iter()
            .map(|(k, v)| format!("{}: {v}", json_string(k)))
            .collect();
        format!(
            "compose@1 {{\"kernel\": {}, \"text_len\": {}, \"pieces\": {}, \"records\": {{{}}}, \
\"symbols\": {{\"added\": {}, \"moved\": {}, \"dropped\": {}}}, \"line_rows\": {{{}}}, \
\"line_files_added\": {}, \"debug_str_added\": {}, \
\"frames\": {{\"kept\": {}, \"dropped\": {}, \"copied\": {}}}, \
\"constant2\": {}, \"constant3\": {}, \"sections_created\": {}, \
\"stack\": {{\"frame\": {}, \"min\": {}, \"max\": {}}}, \
\"regcount\": {{\"kernel\": {}, \"sources\": {}}}, \
\"shared\": {{\"kernel\": {}, \"sources\": {}}}, \"mercury_emptied\": {}, \"compat_raised\": {}}}",
            json_string(&self.kernel),
            self.text_len,
            self.pieces,
            records.join(", "),
            names(&self.symbols_added),
            self.symbols_moved,
            names(&self.symbols_dropped),
            lines.join(", "),
            self.line_files_added,
            self.debug_str_added,
            self.frames_kept,
            self.frames_dropped,
            self.frames_copied,
            optz(self.constant2),
            optz(self.constant3),
            names(&self.sections_created),
            opt(self.frame_size),
            opt(self.min_stack_size),
            opt(self.max_stack_size),
            opt(self.regcount),
            opt(self.source_regcount),
            self.shared,
            self.source_shared,
            self.mercury_emptied,
            names(&self.compat_raised.iter().map(|s| s.to_string()).collect::<Vec<_>>()),
        )
    }
}
