// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Line tables (`.debug_line`, `.nv_debug_line_sass`), `.debug_str` and `.nv_debug_ptx_txt`.

use std::collections::{hash_map, BTreeMap, HashMap};
use std::io;
use std::path::{Path, PathBuf};

use crate::cubin::{Cubin, KernelInfo, INSTR_BYTES};
use crate::dwarf_line::{self, FileEntry, LineRow, Sequence, Unit};
use crate::elf;

use super::banks::append_section;
use super::plan::{Input, Origin, Plan};
use super::spec::Report;
use super::{err, read_u32_le};

/// The composed `.debug_str`: the shell's bytes, then the names copied rows bring.
///
/// A name's offset comes from an index of the table's strings, built on the first lookup. It holds
/// each NUL-terminated string of the shell's table as a span of `data`, 16 bytes a string, sorted
/// once by the strings' bytes read backwards, so the strings one name ends sit together. Building
/// it takes n log n comparisons of n strings, each reading the tail two strings share; a lookup
/// takes two binary searches, whose comparisons read at most the name and one byte more, and then
/// one step for each string the name ends, which reads its span and not its bytes. A string is
/// stepped over once for each name that ends it, so all lookups together take no more steps than
/// the table has bytes. The few strings a composer appends go in a map of their own, keyed by
/// their bytes reversed.
///
/// The names are read and copied under one byte budget ([`DebugStr::spend`]). A marker of a real
/// table names one of its strings, so the names one source brings are together no longer than its
/// table. A table can also be written so that its markers name every tail of one long string,
/// which is half the square of its length in name bytes, or the same long names in many copies of
/// one string, and the budget refuses both by name before the copies are made. It counts name
/// bytes, and not the few dozen bytes of bookkeeping each distinct name also takes.
pub(super) struct DebugStr {
    section: Option<usize>,
    data: Vec<u8>,
    /// Each name looked up so far, with its offset. An answer never changes, because a name is
    /// appended after every offset given before it.
    memo: HashMap<Vec<u8>, u64>,
    /// Each NUL-terminated string of `data` when the index was built, as (start, offset of its
    /// terminator), in the order of [`sorted_strings`].
    strings: Option<Vec<(usize, usize)>>,
    /// Each string that a NUL appended after the index was built ends, reversed, with the offset
    /// of that NUL.
    appended: BTreeMap<Vec<u8>, u64>,
    pub(super) added: usize,
    /// The bytes of the `.debug_str` tables the composition read: the shell's and each source's.
    read: usize,
    /// The name bytes counted so far, which are those copied into `memo`, `data` and `appended`
    /// and those of each name asked for again, and the most they may be.
    spent: usize,
    budget: usize,
}

/// What the names of one composition may make [`DebugStr`] read and copy: `BUDGET_BASE` bytes,
/// and `BUDGET_PER_BYTE` more for each byte of the `.debug_str` tables it read. A name costs its
/// length when the table holds it or it was asked for before, and three times its length and a
/// byte when it is appended, with the table's last bytes too when no NUL ends them, because they
/// join the name's string. So the names of real tables cost at most three bytes for each byte of
/// their tables, and the budget is more than twice that.
const BUDGET_BASE: usize = 1 << 16;
const BUDGET_PER_BYTE: usize = 8;

impl DebugStr {
    /// The composed table of the shell `cb`, which starts as the shell's own, for names that the
    /// rows copied from `sources` bring.
    pub(super) fn of(cb: &Cubin, sources: &[Input]) -> DebugStr {
        fn table(cb: &Cubin) -> Option<&Vec<u8>> {
            let section = cb.elf.find_section(".debug_str")?;
            Some(&cb.elf.sections[section].data)
        }
        let data = table(cb).cloned().unwrap_or_default();
        let read = sources
            .iter()
            .filter_map(|s| table(&s.cb))
            .fold(data.len(), |sum, t| sum.saturating_add(t.len()));
        DebugStr::over(cb.elf.find_section(".debug_str"), data, read)
    }

    /// The composed table that starts as `data`, in a composition that read `read` bytes of
    /// `.debug_str` tables.
    fn over(section: Option<usize>, data: Vec<u8>, read: usize) -> DebugStr {
        DebugStr {
            section,
            data,
            memo: HashMap::new(),
            strings: None,
            appended: BTreeMap::new(),
            added: 0,
            read,
            spent: 0,
            budget: BUDGET_BASE.saturating_add(read.saturating_mul(BUDGET_PER_BYTE)),
        }
    }

    /// Count `bytes` that a name is about to make this table copy, or made it read again, or
    /// refuse the composition when its names would then have made it read and copy more than the
    /// budget. A caller counts before it copies, so the copies never pass the budget, and the
    /// bytes read pass it by one name at most.
    fn spend(&mut self, bytes: usize) -> io::Result<()> {
        let spent = self.spent.saturating_add(bytes);
        if spent > self.budget {
            return Err(err(format!(
                ".debug_str: the names of the copied rows' inlined-call markers would make the \
                 composed table read and copy more than {} bytes, {BUDGET_BASE} and \
                 {BUDGET_PER_BYTE} for each of the {} bytes of the .debug_str tables of the shell \
                 and the sources; a marker of a real table names one of its strings, and these \
                 name so many tails of long strings, or the same long names so many times, that \
                 their bytes grow with the square of the table",
                self.budget, self.read
            )));
        }
        self.spent = spent;
        Ok(())
    }

    /// The offset of `name` (no NUL) in the composed table, appending it when it is not there. It
    /// is the first place where `name` and a NUL occur, which may be the tail of a longer string, as
    /// a scan of the table finds it; the index answers without scanning the table for each name.
    /// Every call counts its name against the budget ([`DebugStr::spend`]), a name asked for
    /// again too, because it is read and hashed again.
    fn intern(&mut self, name: &[u8]) -> io::Result<u64> {
        debug_assert!(!name.contains(&0), "a .debug_str name holds no NUL");
        if let Some(at) = self.memo.get(name).copied() {
            self.spend(name.len())?; // read and hashed again
            return Ok(at);
        }
        let data = &self.data;
        let strings = self.strings.get_or_insert_with(|| sorted_strings(data));
        // The first place `name` occurs ends the string with the first terminator among those
        // that `name` ends; an empty name ends every string. In the order of the bytes read
        // backwards, those strings come together from the first one not below `name`, and a second
        // search finds how many they are, so the walk over them reads no string's bytes.
        let from = strings.partition_point(|&(start, end)| {
            data[start..end].iter().rev().lt(name.iter().rev())
        });
        let count =
            strings[from..].partition_point(|&(start, end)| data[start..end].ends_with(name));
        let in_table = strings[from..from + count].iter().map(|&(_, end)| end as u64);
        let reversed: Vec<u8> = name.iter().rev().copied().collect();
        let upper = prefix_end(&reversed);
        let in_appended = match upper {
            Some(upper) => self.appended.range(reversed..upper),
            None => self.appended.range(reversed..),
        };
        let first_end = in_table.chain(in_appended.map(|(_, &end)| end)).min();
        let at = match first_end {
            Some(end) => {
                self.spend(name.len())?; // the memo's copy
                end - name.len() as u64
            }
            None => {
                // `name` and a NUL go at the end. A table whose last bytes have no NUL joins them
                // to the name, so the string this NUL ends is those bytes and then the name.
                let at = self.data.len();
                let start = self.data.iter().rposition(|&b| b == 0).map_or(0, |i| i + 1);
                // the memo's copy, the table's bytes with their NUL, and `appended`'s key
                let key = (at - start).saturating_add(name.len());
                self.spend(name.len().saturating_mul(2).saturating_add(1).saturating_add(key))?;
                self.data.extend_from_slice(name);
                let end = self.data.len();
                self.data.push(0);
                let reversed: Vec<u8> = self.data[start..end].iter().rev().copied().collect();
                self.appended.insert(reversed, end as u64);
                self.added += 1;
                at as u64
            }
        };
        self.memo.insert(name.to_vec(), at);
        Ok(at)
    }

    /// Write the table back, creating `.debug_str` (not allocated, so no segment maps it) at the
    /// end of the section table when the shell had none.
    pub(super) fn write(self, cb: &mut Cubin) -> io::Result<()> {
        if self.added == 0 {
            return Ok(());
        }
        match self.section {
            Some(i) => cb.set_section_data(i, self.data),
            None => {
                append_section(cb, ".debug_str", self.data)?;
            }
        }
        Ok(())
    }
}

/// Each NUL-terminated string of `data`, as (start, offset of its terminator), sorted by the
/// string's bytes read backwards, so the strings that end with one name sit together. Bytes after
/// the last NUL end no string yet, and equal strings keep a span each. The spans are counted first
/// and sorted in place, so the index takes 16 bytes a string and nothing more.
fn sorted_strings(data: &[u8]) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(data.iter().filter(|&&b| b == 0).count());
    let mut start = 0;
    for (end, _) in data.iter().enumerate().filter(|&(_, &b)| b == 0) {
        spans.push((start, end));
        start = end + 1;
    }
    spans.sort_unstable_by(|&(s1, e1), &(s2, e2)| {
        data[s1..e1].iter().rev().cmp(data[s2..e2].iter().rev())
    });
    spans
}

/// The least key above every key that starts with `prefix`: `prefix` without its trailing 0xFF
/// bytes, with its last byte raised by one. None when no byte is left (an empty prefix, or all
/// 0xFF), where every key from `prefix` on starts with it.
fn prefix_end(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut end = prefix.to_vec();
    while let Some(last) = end.pop() {
        if last < 0xFF {
            end.push(last + 1);
            return Some(end);
        }
    }
    None
}

/// One input's line section, decoded, with the sequence of its kernel.
struct Lines {
    unit: Unit,
    seq: Sequence,
}

impl Lines {
    /// Each row's address relative to the sequence base. The decoder wraps addresses, so a crafted
    /// base near u64::MAX or an advance below the base is refused here rather than read as a huge
    /// offset.
    fn offsets(&self, section: &str) -> io::Result<Vec<u64>> {
        let base = self.seq.base;
        let rel = |(k, r): (usize, &LineRow)| {
            r.address.checked_sub(base).ok_or_else(|| {
                err(format!(
                    "{section}: row {} at {:#x} minus the sequence base {base:#x} overflows u64",
                    k + 1,
                    r.address
                ))
            })
        };
        self.seq.rows.iter().enumerate().map(rel).collect()
    }
}

fn kernel_lines(
    cb: &Cubin,
    k: &KernelInfo,
    section: &str,
    what: &str,
) -> io::Result<Option<Lines>> {
    let Some(sec) = cb.elf.find_section(section) else {
        return Ok(None);
    };
    let units = dwarf_line::parse_section(&cb.elf.sections[sec].data)
        .map_err(|e| err(format!("{what}: {section}: {e}")))?;
    let relas: Vec<usize> = dwarf_line::rela_sections_for(cb, sec)
        .into_iter()
        .filter(|&ri| cb.elf.sections[ri].header.sh_type == elf::SHT_RELA)
        .collect();
    let (unit, seq) = dwarf_line::find_target(cb, &units, &relas, k.text_section, section)
        .map_err(|e| err(format!("{what}: {e}")))?;
    if !seq.clean {
        return Err(err(format!(
            "{what}: {section}: the kernel's sequence uses opcodes compose cannot carry ({})",
            seq.unclean_why.join("; ")
        )));
    }
    Ok(Some(Lines {
        unit: unit.clone(),
        seq: seq.clone(),
    }))
}

/// The rows of `lines` that describe `len` bytes at `offset`, as they land at `at`: the row in
/// effect at `offset` when no row starts there (its prologue flag cleared, since its function does
/// not start here), then every row inside the range, in sequence order. Each inlined-call marker's
/// row index is renumbered to its inlined-at row's copy here; an inlined-at row before the range
/// is copied in first, with its own chain, at the address of the row that needs it, which is how
/// `cuda-edit line-map` and ptxas itself shape such a group. Addresses come back relative to the
/// sequence base and inline indices count within these rows.
fn piece_rows(
    lines: &Lines,
    offset: u32,
    len: u32,
    at: u32,
    section: &str,
) -> io::Result<Vec<LineRow>> {
    let seq = &lines.seq;
    let offsets = lines.offsets(section)?;
    let rel = |k: usize| offsets[k];
    let (lo, hi) = (offset as u64, offset as u64 + len as u64);
    let body: Vec<usize> = (0..seq.rows.len())
        .filter(|&k| !seq.rows[k].end_sequence && rel(k) >= lo && rel(k) < hi)
        .collect();
    let mut take = Vec::new();
    if body.first().is_none_or(|&k| rel(k) != lo) {
        take.extend(
            (0..seq.rows.len())
                .rev()
                .find(|&k| !seq.rows[k].end_sequence && rel(k) < lo),
        );
    }
    take.extend(body);
    let mut rows = Rows {
        seq,
        section,
        out: Vec::new(),
        copy_of: HashMap::new(),
        scratch: Vec::new(),
    };
    for (i, &k) in take.iter().enumerate() {
        let addr = rel(k).max(lo) - lo + at as u64;
        rows.copy(k, addr, i == 0 && rel(k) < lo)?;
    }
    Ok(rows.out)
}

/// The most rows the pieces of one composed kernel may copy from the line sequences they read,
/// which hold `rows_read` rows together: 65,536 rows, and 64 more for each row read. A piece copies
/// its rows and, before them, each row of an inlined-at chain they need that the piece has not
/// copied, so one piece copies at most twice the rows of its sequence, but P one-instruction pieces
/// at the end of a chain of G rows copy P x G rows. ptxas's chains are a few rows deep and a
/// composer copies each range of a source about once, so a real kernel copies each row it reads a
/// few times at most. Line-map bounds its own replay differently (`compose_rows` in dwarf_line.rs):
/// by the larger of 65,536 and its sequence's rows plus 64 for each row of the map, so it counts
/// map rows, where compose counts the rows of the sequences its pieces read.
fn copied_rows_cap(rows_read: usize) -> usize {
    (1usize << 16).saturating_add(rows_read.saturating_mul(64))
}

/// [`piece_rows`]' output under construction.
struct Rows<'s> {
    seq: &'s Sequence,
    section: &'s str,
    out: Vec<LineRow>,
    /// Sequence row index -> the index of its latest copy in `out`.
    copy_of: HashMap<usize, usize>,
    scratch: Vec<(usize, Option<(usize, u64)>)>,
}

impl Rows<'_> {
    /// Copy row `k` to `addr`, its inlined-at chain first where `out` lacks it. A row that is not
    /// its function's own (`borrowed`: the state at the range start, or a chain member) drops its
    /// prologue flag. Uses a reusable scratch stack so deep chains never overflow and ordinary rows
    /// do not allocate.
    fn copy(&mut self, k: usize, addr: u64, borrowed: bool) -> io::Result<()> {
        if self.seq.rows[k].inline_ctx.is_none() {
            let mut row = self.seq.rows[k].clone();
            row.address = addr;
            row.end_sequence = false;
            row.prologue_end &= !borrowed;
            self.copy_of.insert(k, self.out.len());
            self.out.push(row);
            return Ok(());
        }
        self.scratch.clear();
        let mut cur = k;
        loop {
            if let Some(bytes) = &self.seq.rows[cur].inline_ctx {
                let (at_row, name) = dwarf_line::inline_ctx_operands(bytes)?;
                // ptxas points an inlined-at index strictly backwards; anything else could loop
                if at_row == 0 || at_row as usize > cur {
                    return Err(err(format!(
                        "{}: row {} names inlined-at row {at_row}, which does not precede it",
                        self.section,
                        cur + 1
                    )));
                }
                let target = at_row as usize - 1;
                self.scratch.push((cur, Some((target, name))));
                if !self.copy_of.contains_key(&target) {
                    cur = target;
                    continue;
                }
            } else {
                self.scratch.push((cur, None));
            }
            break;
        }
        for i in (0..self.scratch.len()).rev() {
            let (idx, ctx) = self.scratch[i];
            let brw = borrowed || idx != k;
            let mut row = self.seq.rows[idx].clone();
            row.address = addr;
            row.end_sequence = false;
            row.prologue_end &= !brw;
            if let Some((target, name)) = ctx {
                let at_copy = self.copy_of[&target] as u64 + 1;
                row.inline_ctx = Some(dwarf_line::inline_ctx_bytes(at_copy, name));
            }
            self.copy_of.insert(idx, self.out.len());
            self.out.push(row);
        }
        Ok(())
    }
}

/// The composed table's directories and files: the shell's, then those copied rows bring.
struct FileTable {
    dirs: Vec<String>,
    files: Vec<FileEntry>,
    new_dirs: Vec<String>,
    new_files: Vec<FileEntry>,
}

impl FileTable {
    /// The composed index of file `f` (1-based) of `unit`, merged by full path (its directory's
    /// name and its own); a new one is appended, as is a new directory.
    fn merge(&mut self, unit: &Unit, f: u64, what: &str) -> io::Result<u64> {
        let e = f
            .checked_sub(1)
            .and_then(|i| unit.files.get(i as usize))
            .ok_or_else(|| {
                err(format!(
                    "{what}: a line row names file {f}, which its table lacks"
                ))
            })?;
        let dir = dir_name(&unit.include_dirs, e.dir);
        Ok(self.find_or_add(&e.name, dir, e.mtime, e.size))
    }

    /// The composed index of the file at `path`, a new piece's source, appended when the table
    /// lacks it.
    fn add(&mut self, path: &Path) -> u64 {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
        let dir = path.parent().map(|d| d.to_string_lossy().into_owned());
        self.find_or_add(&name.unwrap_or_default(), dir.unwrap_or_default(), 0, 0)
    }

    /// The composed index of file `name` in directory `dir`, appended (with its directory) when
    /// new.
    fn find_or_add(&mut self, name: &str, dir: String, mtime: u64, size: u64) -> u64 {
        if let Some(i) = self
            .files
            .iter()
            .position(|m| m.name == name && dir_name(&self.dirs, m.dir) == dir)
        {
            return i as u64 + 1;
        }
        let d = if dir.is_empty() {
            0
        } else {
            match self.dirs.iter().position(|x| x == &dir) {
                Some(i) => i as u64 + 1,
                None => {
                    self.dirs.push(dir.clone());
                    self.new_dirs.push(dir);
                    self.dirs.len() as u64
                }
            }
        };
        let entry = FileEntry {
            name: name.to_string(),
            dir: d,
            mtime,
            size,
        };
        self.files.push(entry.clone());
        self.new_files.push(entry);
        self.files.len() as u64
    }
}

/// The name of directory `d` (1-based) of a line table's `dirs`; empty for 0, the compile's own.
fn dir_name(dirs: &[String], d: u64) -> String {
    d.checked_sub(1)
        .and_then(|i| dirs.get(i as usize))
        .cloned()
        .unwrap_or_default()
}

/// The PTX text compose embeds for an input cubin, as NUL-ended records (one per PTX line):
/// `given`, nvcc's own `.ptx` of the cubin, when the spec names one, else the cubin's
/// `.nv_debug_ptx_txt`; None when it has neither. ptxas embeds a copy without its directives and
/// comments (the `.loc` and `.file` lines that place a PTX line in its source among them), each
/// such line left empty and every other line without its indent, so nvcc's text takes its place
/// line for line. `.nv_debug_line_sass` numbers its lines, so a text that does not line up with
/// the embedded copy is refused: one with other code on a line where the copy has code, or code on
/// a line the copy left empty or leaves out at its end. So is a text whose `.loc` lines place the
/// kernel's rows elsewhere than its `.debug_line` does ([`check_locs`]). The Python twin of the
/// line-up rule is `ptx_lines_align` in KernelScope's `import_artifact.py`.
pub(super) fn ptx_records(
    cb: &Cubin,
    k: &KernelInfo,
    given: Option<&PathBuf>,
    what: &str,
) -> io::Result<Option<Vec<u8>>> {
    let embedded = cb
        .elf
        .find_section(".nv_debug_ptx_txt")
        .map(|i| &cb.elf.sections[i].data)
        .filter(|d| d.ends_with(&[0]));
    let Some(path) = given else {
        return Ok(embedded.cloned());
    };
    let text = std::fs::read_to_string(path)
        .map_err(|e| err(format!("reading the PTX of {what}, {}: {e}", path.display())))?;
    let lines: Vec<&str> = text.strip_suffix('\n').unwrap_or(&text).split('\n').collect();
    let Some(embedded) = embedded else {
        return Err(err(format!(
            "{what} has no .nv_debug_ptx_txt, so {} has no PTX line numbering to take",
            path.display()
        )));
    };
    let records: Vec<&[u8]> = embedded[..embedded.len() - 1].split(|&c| c == 0).collect();
    // where the copy has code, the same code; where ptxas left the line empty, a directive, a
    // comment or nothing, never code (it drops the empty lines at the end, so a line past the
    // copy's last is an empty one)
    let lines_up = |r: &[u8], l: &str| {
        let (r, l) = (ptx_code(&String::from_utf8_lossy(r)), ptx_code(l));
        if r.is_empty() {
            l.is_empty() || l.starts_with('.') && !l.contains(';')
        } else {
            r == l
        }
    };
    let differs = (0..records.len().max(lines.len())).find(|&i| {
        let r = records.get(i).copied().unwrap_or_default();
        !lines_up(r, lines.get(i).copied().unwrap_or_default())
    });
    if let Some(i) = differs {
        return Err(err(format!(
            "{} is not the PTX {what} was built from: it has {} lines, the cubin's embedded \
             copy {}, and line {} differs",
            path.display(),
            lines.len(),
            records.len(),
            i + 1
        )));
    }
    check_locs(cb, k, &lines, what, path)?;
    let mut out = Vec::with_capacity(text.len() + 1);
    for l in lines {
        out.extend_from_slice(l.as_bytes());
        out.push(0);
    }
    Ok(Some(out))
}

/// A PTX line's code, as both nvcc's text and ptxas's copy spell it: no comment, single spaces.
fn ptx_code(s: &str) -> String {
    let code = s.split("//").next().unwrap_or("");
    code.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Refuse nvcc's PTX `lines` of kernel `k` when its `.file` and `.loc` lines place a row elsewhere
/// than the cubin's `.debug_line` does. ptxas numbers the files of `.debug_line` as the text's
/// `.file` lines do, so each of them must be the text's file of its number, and at each row's PTX
/// line (its `.nv_debug_line_sass` row) the `.loc` in effect must name the line of the row's
/// `.debug_line` row. A row's own file is not compared, because ptxas sometimes gives a row the
/// file of another frame on the same line (103 of the 198,928 instructions of a composed kernel's 59 nvcc
/// inputs). ptxas places two kinds of row by itself, which are not compared either: a row on a `{`
/// line and a row under a `.loc` at line 0. A cubin without both tables has nothing to compare.
fn check_locs(
    cb: &Cubin,
    k: &KernelInfo,
    lines: &[&str],
    what: &str,
    path: &Path,
) -> io::Result<()> {
    let (Some(src), Some(ptx)) = (
        kernel_lines(cb, k, ".debug_line", what)?,
        kernel_lines(cb, k, ".nv_debug_line_sass", what)?,
    ) else {
        return Ok(());
    };
    // the text's files by number, and the line of the .loc in effect at each of its lines (-1
    // where unreadable)
    let mut files: HashMap<i64, &str> = HashMap::new();
    let mut loc: Option<i64> = None;
    let mut loc_at = Vec::with_capacity(lines.len());
    let num = |w: &mut std::str::SplitWhitespace| {
        w.next()
            .and_then(|n| n.trim_end_matches(',').parse().ok())
            .unwrap_or(-1)
    };
    for l in lines {
        let mut w = l.split_whitespace();
        match w.next() {
            Some(".file") => {
                let n = num(&mut w);
                files.extend(l.split('"').nth(1).map(|name| (n, name)));
            }
            Some(".loc") => {
                num(&mut w); // the file
                loc = Some(num(&mut w));
            }
            _ => {}
        }
        loc_at.push(loc);
    }
    for (i, e) in src.unit.files.iter().enumerate() {
        let dir = dir_name(&src.unit.include_dirs, e.dir);
        let want = if dir.is_empty() || e.name.starts_with('/') {
            e.name.clone()
        } else {
            format!("{dir}/{}", e.name)
        };
        let named = files.get(&(i as i64 + 1)).copied();
        if named != Some(want.as_str()) {
            return Err(err(format!(
                "{} does not name {what}'s source files as its .debug_line does: its file {} is \
                 {}, but .debug_line's is {want}",
                path.display(),
                i + 1,
                named.unwrap_or("missing")
            )));
        }
    }
    // each table's rows by address; the row in effect at an address is the last one at or before it
    fn by_address<'l>(l: &'l Lines, section: &str) -> io::Result<Vec<(u64, &'l LineRow)>> {
        let rows = l.offsets(section)?.into_iter().zip(&l.seq.rows);
        Ok(rows.filter(|(_, r)| !r.end_sequence).collect())
    }
    fn in_effect<'a>(rows: &[(u64, &'a LineRow)], a: u64) -> Option<&'a LineRow> {
        let i = rows.partition_point(|r| r.0 <= a).checked_sub(1)?;
        Some(rows[i].1)
    }
    let src_rows = by_address(&src, ".debug_line")?;
    let ptx_rows = by_address(&ptx, ".nv_debug_line_sass")?;
    let mut starts: Vec<u64> = src_rows.iter().chain(&ptx_rows).map(|r| r.0).collect();
    starts.sort_unstable();
    starts.dedup();
    for a in starts {
        let (Some(s), Some(p)) = (in_effect(&src_rows, a), in_effect(&ptx_rows, a)) else {
            continue;
        };
        // The .loc in effect at the row's PTX line must name the row's .debug_line line. ptxas
        // gives a row on a "{" line, or one under a line-0 .loc, a line of its own, so those two
        // are skipped (measured on 64 real inputs). A row with no .loc in effect, or with no PTX
        // line, is refused.
        let n = (p.line as usize).checked_sub(1);
        let at = match n.map(|n| (lines.get(n), loc_at.get(n).copied().flatten())) {
            Some((Some(t), _)) if ptx_code(t) == "{" => continue,
            Some((_, Some(0))) => continue,
            Some((_, at)) => at,
            None => None,
        };
        if at != Some(s.line) {
            return Err(err(format!(
                "{} does not place {what}'s rows as its .debug_line does: the row at {a:#x} is \
                 on PTX line {}, where the .loc in effect names line {}, but .debug_line names \
                 line {}",
                path.display(),
                p.line,
                at.map_or("none".to_string(), |l| l.to_string()),
                s.line
            )));
        }
    }
    Ok(())
}

/// Append to the shell's `.nv_debug_ptx_txt` (one NUL-ended record per PTX line, the numbering
/// `.nv_debug_line_sass` and `nvdisasm -gp` use) each source cubin's PTX that it does not hold yet,
/// so a copied row's PTX line can point into the composed text. Returns, per source, how many PTX
/// lines come before its copy (None for a source without PTX), or None when the shell has no PTX
/// text to extend.
pub(super) fn compose_ptx(work: &mut Cubin, plan: &Plan) -> Option<Vec<Option<i64>>> {
    let sec = work.elf.find_section(".nv_debug_ptx_txt")?;
    let shell = plan.shell.ptx.clone()?;
    let lines = |t: &[u8]| t.iter().filter(|&&c| c == 0).count() as i64;
    let mut texts = vec![(lines(&shell), shell)];
    let mut base = Vec::with_capacity(plan.sources.len());
    for src in &plan.sources {
        base.push(src.ptx.clone().map(|t| {
            let mut at = 0;
            for (n, have) in &texts {
                if *have == t {
                    return at;
                }
                at += n;
            }
            texts.push((lines(&t), t));
            at
        }));
    }
    let all: Vec<u8> = texts.into_iter().flat_map(|(_, t)| t).collect();
    work.set_section_data(sec, all);
    Some(base)
}

/// Rewrite the kernel's sequence of the shell's `section`: the shell pieces' rows, moved; for a
/// copied piece, its rows from its own cubin, in `.debug_line` with files merged and inlined-call
/// names re-pointed into the composed `.debug_str`, and in `.nv_debug_line_sass` with each PTX line
/// moved by `ptx_base` (from [`compose_ptx`]) into the composed PTX text; and a row at line 0 where
/// new rows, padding or copied rows with no PTX text begin, so no attribution runs on into them.
/// Returns the rows written, or None without the section.
pub(super) fn compose_line_section(
    work: &mut Cubin,
    plan: &Plan,
    section: &str,
    ptx_base: Option<&[Option<i64>]>,
    debug_str: &mut DebugStr,
    report: &mut Report,
) -> io::Result<Option<usize>> {
    let shell = &plan.shell;
    let Some(lines) = kernel_lines(&shell.cb, &shell.k, section, "the shell")? else {
        refuse_lost_lines(plan, section)?;
        return Ok(None);
    };
    // a copied row's PTX line, moved into the composed text, in the shell's one PTX file
    let ptx_file = {
        let mut files = lines.seq.rows.iter().filter(|r| !r.end_sequence).map(|r| r.file);
        let first = files.next();
        first.filter(|f| files.all(|g| g == *f))
    };
    let moved_ptx = |s: usize| -> Option<(i64, u64)> {
        if section != ".nv_debug_line_sass" {
            return None;
        }
        Some((ptx_base?[s]?, ptx_file?))
    };
    let copies = |s: usize| section == ".debug_line" || moved_ptx(s).is_some();
    let mut table = FileTable {
        dirs: lines.unit.include_dirs.clone(),
        files: lines.unit.files.clone(),
        new_dirs: Vec::new(),
        new_files: Vec::new(),
    };
    let mut source_lines: HashMap<usize, Option<Lines>> = HashMap::new();
    let mut source_str_cache: HashMap<usize, HashMap<u64, u64>> = HashMap::new();
    // the rows of the sequences read so far, the shell's first, and the rows the pieces copied
    // from them, which [`copied_rows_cap`] bounds
    let mut rows_read = lines.seq.rows.len();
    let mut copied = 0usize;
    let mut rows: Vec<LineRow> = Vec::new();
    let unattributed = |rows: &mut Vec<LineRow>, addr: u32| {
        if let Some(last) = rows.last() {
            if last.line != 0 || last.inline_ctx.is_some() {
                let file = last.file;
                rows.push(LineRow {
                    address: addr as u64,
                    file,
                    line: 0,
                    column: 0,
                    is_stmt: lines.unit.default_is_stmt,
                    inline_ctx: None,
                    prologue_end: false,
                    end_sequence: false,
                });
            }
        }
    };
    let mut cursor = 0u32;
    for (i, (p, origin)) in plan.pieces().enumerate() {
        if p.at > cursor {
            unattributed(&mut rows, cursor);
        }
        cursor = p.at + p.len;
        // a new piece's own lines, in the file it was generated from (it has no PTX)
        if let (Origin::New, Some(new), ".debug_line") = (origin, &p.lines, section) {
            let file = table.add(&new.file);
            let mut last = None;
            for (k, &line) in new.rows.iter().enumerate() {
                let addr = p.at + k as u32 * INSTR_BYTES;
                if line == 0 {
                    unattributed(&mut rows, addr);
                } else if last != Some(line) {
                    rows.push(LineRow {
                        address: addr as u64,
                        file,
                        line: line as i64,
                        column: 0,
                        is_stmt: lines.unit.default_is_stmt,
                        inline_ctx: None,
                        prologue_end: false,
                        end_sequence: false,
                    });
                }
                last = Some(line);
            }
            continue;
        }
        let (input, lines_of): (&Input, Option<&Lines>) = match origin {
            Origin::Shell => (shell, Some(&lines)),
            Origin::Source(s) if copies(s) => {
                let src = &plan.sources[s];
                if let hash_map::Entry::Vacant(v) = source_lines.entry(s) {
                    let source = kernel_lines(&src.cb, &src.k, section, &src.what)?;
                    rows_read += source.as_ref().map_or(0, |l| l.seq.rows.len());
                    v.insert(source);
                }
                (src, source_lines[&s].as_ref())
            }
            _ => (shell, None),
        };
        let Some(lines_of) = lines_of else {
            unattributed(&mut rows, p.at);
            continue;
        };
        let what = format!("piece {i}");
        let base = rows.len() as u64;
        let src_str = match origin {
            Origin::Source(_) => input
                .cb
                .elf
                .find_section(".debug_str")
                .map(|i| input.cb.elf.sections[i].data.as_slice()),
            _ => None,
        };
        let mut cached_names = if let Origin::Source(s) = origin {
            Some(source_str_cache.entry(s).or_default())
        } else {
            None
        };
        let piece = piece_rows(lines_of, p.offset, p.len, p.at, section)?;
        copied += piece.len();
        let cap = copied_rows_cap(rows_read);
        if copied > cap {
            return Err(err(format!(
                "{what}: the composed kernel `{}` would copy more than {cap} rows into its \
                 {section}, 65,536 and 64 for each row of the sequences its pieces read; each \
                 piece copies again the inlined-at chain its rows need, so many pieces into a long \
                 chain multiply it",
                plan.spec.kernel
            )));
        }
        for mut r in piece {
            if let Some(bytes) = &r.inline_ctx {
                let (at_row, name) = dwarf_line::inline_ctx_operands(bytes)?;
                let name = match src_str {
                    None if origin == Origin::Shell => name,
                    None => {
                        return Err(err(format!(
                            "{what}: a copied row has an inlined-call marker, but {} has no \
                             .debug_str",
                            input.what
                        )))
                    }
                    Some(strs) => {
                        if let Some(&mapped) = cached_names.as_ref().and_then(|m| m.get(&name)) {
                            mapped
                        } else {
                            let start = name as usize;
                            let end = strs
                                .get(start..)
                                .and_then(|s| s.iter().position(|&c| c == 0))
                                .ok_or_else(|| {
                                    err(format!(
                                        "{what}: an inlined-call marker names .debug_str offset \
                                         {name:#x}, past {}'s table",
                                        input.what
                                    ))
                                })?;
                            let interned = debug_str.intern(&strs[start..start + end])?;
                            if let Some(m) = cached_names.as_deref_mut() {
                                m.insert(name, interned);
                            }
                            interned
                        }
                    }
                };
                r.inline_ctx = Some(dwarf_line::inline_ctx_bytes(at_row + base, name));
            }
            if let Origin::Source(s) = origin {
                match moved_ptx(s) {
                    Some((base, file)) => {
                        r.file = file;
                        if r.line != 0 {
                            r.line += base;
                        }
                    }
                    None => r.file = table.merge(&lines_of.unit, r.file, &what)?,
                }
            }
            rows.push(r);
        }
    }
    if (cursor as usize) < plan.text.len() {
        unattributed(&mut rows, cursor);
    }
    let written = rows.len();
    rows.push(LineRow {
        address: plan.text.len() as u64,
        file: 1,
        line: 1,
        column: 0,
        is_stmt: lines.unit.default_is_stmt,
        inline_ctx: None,
        prologue_end: false,
        end_sequence: true,
    });
    let base = lines.seq.base;
    for r in &mut rows {
        let at = r.address;
        r.address = at.checked_add(base).ok_or_else(|| {
            err(format!(
                "the shell's {section}: row address {at:#x} plus the sequence base {base:#x} \
                 overflows u64"
            ))
        })?;
    }
    let (seq_bytes, operand_in_seq) = dwarf_line::encode_sequence(
        &lines.unit,
        &lines.seq.set_addr_bytes,
        &lines.seq.preamble,
        lines.seq.base,
        &rows,
    )
    .map_err(|e| err(format!("the shell's {section}: {e}")))?;
    let markers = rows.iter().any(|r| r.inline_ctx.is_some());
    splice_line_section(
        work,
        section,
        &lines,
        &table,
        markers,
        &seq_bytes,
        operand_in_seq,
    )?;
    report.line_files_added += table.new_files.len();
    Ok(Some(written))
}

/// A shell without `section` has nowhere to put line rows, so refuse a piece whose source cubin
/// attributes any row of its copied range to a line: the copy would silently lose it. A
/// composition where no input has line rows there is fine.
fn refuse_lost_lines(plan: &Plan, section: &str) -> io::Result<()> {
    for (i, (p, origin)) in plan.pieces().enumerate() {
        let lined = p.lines.as_ref().is_some_and(|l| l.rows.iter().any(|&n| n != 0));
        if section == ".debug_line" && lined {
            return Err(err(format!(
                "piece {i} has lines, but the shell has no {section}, so they would be lost; build \
                 the shell with -lineinfo"
            )));
        }
        let Origin::Source(s) = origin else { continue };
        let src = &plan.sources[s];
        let Some(lines) = kernel_lines(&src.cb, &src.k, section, &src.what)? else {
            continue;
        };
        let rows = piece_rows(&lines, p.offset, p.len, p.at, section)?;
        if rows.iter().any(|r| r.line != 0) {
            return Err(err(format!(
                "piece {i}: {} has {section} rows for its copied range, but the shell has no \
                 {section}, so they would be lost; build the shell with -lineinfo",
                src.what
            )));
        }
    }
    Ok(())
}

/// The zero bytes nvcc writes after the file table of a unit whose rows carry inlined-call markers
/// (0x90), and only then: every `.debug_line` of the CUDA 13.4 and 13.5 fixtures and probe kernels
/// has these 4 bytes exactly when it has markers. `nvdisasm -gi` needs them: without them it
/// prints "Unable to parse DWARF line number information" and no line at all.
const INLINE_HEADER_PAD: usize = 4;

/// Put the new sequence and the grown directory and file tables into the section, patch the unit's
/// lengths, and move the section's relocations with the bytes they apply to. When the composed
/// rows carry inlined-call markers and the shell's unit did not ([`INLINE_HEADER_PAD`]), the
/// header gains nvcc's padding after the file table.
fn splice_line_section(
    work: &mut Cubin,
    section: &str,
    lines: &Lines,
    table: &FileTable,
    markers: bool,
    seq_bytes: &[u8],
    operand_in_seq: usize,
) -> io::Result<()> {
    let sec = work
        .elf
        .find_section(section)
        .ok_or_else(|| err(format!("missing `{section}` section")))?;
    let data = work.elf.sections[sec].data.clone();
    let (unit, seq) = (&lines.unit, &lines.seq);
    // the directory table ends with a 0 byte after the standard opcode lengths and the names
    let mut dir_end = unit.start + 15 + (unit.opcode_base.saturating_sub(1) as usize);
    for _ in &unit.include_dirs {
        let nul = data
            .get(dir_end..)
            .and_then(|rest| rest.iter().position(|&c| c == 0))
            .ok_or_else(|| err(format!("unterminated include_dirs in `{section}`")))?;
        dir_end += nul + 1;
    }
    let file_end = unit.file_term_off;
    if dir_end > file_end || file_end >= seq.start || seq.start > seq.end || seq.end > data.len() {
        return Err(err(format!("{section}: malformed line unit offsets")));
    }
    let mut dir_bytes = Vec::new();
    for d in &table.new_dirs {
        dir_bytes.extend_from_slice(d.as_bytes());
        dir_bytes.push(0);
    }
    let mut file_bytes = Vec::new();
    for f in &table.new_files {
        file_bytes.extend_from_slice(&dwarf_line::encode_file_entry(f));
    }
    let has_pad = unit.program_start > file_end + 1;
    let pad = if markers && !has_pad {
        INLINE_HEADER_PAD
    } else {
        0
    };
    let grown = dir_bytes.len() + file_bytes.len() + pad + seq_bytes.len();
    let mut out = Vec::with_capacity(data.len() + grown);
    out.extend_from_slice(&data[..dir_end]);
    out.extend_from_slice(&dir_bytes);
    out.extend_from_slice(&data[dir_end..file_end]);
    out.extend_from_slice(&file_bytes);
    out.extend_from_slice(&data[file_end..file_end + 1]); // the file table's terminator
    out.extend(std::iter::repeat_n(0u8, pad));
    out.extend_from_slice(&data[file_end + 1..seq.start]);
    let new_seq_start = out.len();
    out.extend_from_slice(seq_bytes);
    out.extend_from_slice(&data[seq.end..]);
    let d_header = (dir_bytes.len() + file_bytes.len() + pad) as i64;
    let d_seq = seq_bytes.len() as i64 - (seq.end - seq.start) as i64;
    let patch = |out: &mut Vec<u8>, at: usize, by: i64| -> io::Result<()> {
        let cur = read_u32_le(out, at, section)?;
        let v = cur as i64 + by;
        let v: u32 = v
            .try_into()
            .map_err(|_| err(format!("{section}: a unit length overflows")))?;
        let slot = out
            .get_mut(at..at + 4)
            .ok_or_else(|| err(format!("{section}: unit length offset {at:#x} out of range")))?;
        slot.copy_from_slice(&v.to_le_bytes());
        Ok(())
    };
    patch(&mut out, unit.start, d_header + d_seq)?;
    patch(&mut out, unit.start + 6, d_header)?;
    work.set_section_data(sec, out);

    let operand = seq.set_addr_off.map(|o| (o, seq.set_addr_bytes.len()));
    let shift = |off: u64| -> io::Result<u64> {
        let o = off as usize;
        Ok(if o < dir_end {
            off
        } else if o < file_end {
            off + dir_bytes.len() as u64
        } else if o < seq.start {
            (o as i64 + d_header) as u64
        } else if o < seq.end {
            match operand {
                Some((ooff, olen)) if o >= ooff && o < ooff + olen => {
                    (new_seq_start + operand_in_seq + (o - ooff)) as u64
                }
                _ => {
                    return Err(err(format!(
                        "{section}: a relocation at {off:#x} points inside the kernel's sequence"
                    )))
                }
            }
        } else {
            (o as i64 + d_header + d_seq) as u64
        })
    };
    for ri in dwarf_line::rela_sections_for(work, sec) {
        if work.elf.sections[ri].header.sh_type != elf::SHT_RELA {
            continue;
        }
        let mut relas = work.elf.relas(ri);
        for r in &mut relas {
            r.r_offset = shift(r.r_offset)?;
        }
        work.set_section_data(ri, dwarf_line::write_relas(&relas));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_inline_chain_copies_without_stack_overflow_and_interns_fast() {
        // the reported case (2): 100,000 chained inlined-at markers would overflow the stack under recursion.
        let depth = 100_000usize;
        let mut seq_rows = Vec::with_capacity(depth);
        for k in 0..depth {
            seq_rows.push(LineRow {
                address: 0x100,
                file: 1,
                line: 10,
                column: 0,
                is_stmt: true,
                inline_ctx: (k > 0).then(|| dwarf_line::inline_ctx_bytes(k as u64, 0)),
                prologue_end: false,
                end_sequence: false,
            });
        }
        let seq = Sequence {
            start: 0,
            end: 0,
            base: 0x100,
            set_addr_off: None,
            set_addr_bytes: Vec::new(),
            preamble: Vec::new(),
            rows: seq_rows,
            clean: true,
            unclean_why: Vec::new(),
        };
        let mut rows = Rows {
            seq: &seq,
            section: ".debug_line",
            out: Vec::new(),
            copy_of: HashMap::new(),
            scratch: Vec::new(),
        };
        rows.copy(depth - 1, 0x200, false).unwrap();
        assert_eq!(rows.out.len(), depth);

        // the reported case (3): DebugStr::intern lookup is index-based across large tables and keeps suffix reuse.
        let mut small = debug_str(b"foobar\0");
        assert_eq!(small.intern(b"bar").unwrap(), 3);
        assert_eq!(small.added, 0);

        let mut data = Vec::with_capacity(1 << 20);
        for i in 0..20_000u32 {
            data.extend_from_slice(format!("fn_{i}").as_bytes());
            data.push(0);
        }
        let mut ds = debug_str(&data);
        let existing_off = ds.intern(b"fn_19999").unwrap();
        assert!(existing_off > 0 && ds.added == 0);
        let off = ds.intern(b"fresh_fn").unwrap();
        assert_eq!(ds.intern(b"fresh_fn").unwrap(), off);
        assert_eq!(ds.added, 1);
    }

    /// A composed `.debug_str` over `bytes`, as [`DebugStr::of`] makes one of a shell with that
    /// table and no source.
    fn debug_str(bytes: &[u8]) -> DebugStr {
        DebugStr::over(Some(0), bytes.to_vec(), bytes.len())
    }

    /// Main's `DebugStr::intern`, kept as the oracle: the first place `name` and a NUL occur in
    /// `data`, else `name` and a NUL appended.
    fn intern_by_scan(data: &mut Vec<u8>, added: &mut usize, name: &[u8]) -> u64 {
        let mut needle = name.to_vec();
        needle.push(0);
        if let Some(p) = data
            .windows(needle.len())
            .position(|w| w == needle.as_slice())
        {
            return p as u64;
        }
        let at = data.len();
        data.extend_from_slice(&needle);
        *added += 1;
        at as u64
    }

    /// P1 of the row-2 review: a map of whole strings answered 5 for "max" here, where a scan finds
    /// the tail of "fmax" at 1, and past 64 KiB it appended a name a longer string already ends.
    #[test]
    fn intern_reuses_the_first_string_the_name_ends() {
        let mut t = debug_str(b"fmax\0max\0");
        assert_eq!(t.intern(b"max").unwrap(), 1);
        assert_eq!(t.added, 0);

        let mut big = b"foobar\0".to_vec();
        while big.len() < (70 << 10) {
            big.extend_from_slice(b"padding\0");
        }
        let mut t = debug_str(&big);
        assert_eq!(t.intern(b"bar").unwrap(), 3);
        assert_eq!(t.added, 0);
        assert_eq!(t.data, big);
    }

    /// A table whose last bytes have no NUL: the first name appended ends them, so later names can
    /// match across the join, as the scan finds them.
    #[test]
    fn intern_past_an_unterminated_tail_matches_across_the_join() {
        let mut t = debug_str(b"ab\0xy");
        assert_eq!(t.intern(b"cd").unwrap(), 5);
        assert_eq!(t.data, b"ab\0xycd\0");
        assert_eq!(t.intern(b"ycd").unwrap(), 4);
        assert_eq!(t.intern(b"xycd").unwrap(), 3);
        assert_eq!(t.intern(b"b").unwrap(), 1);
        assert_eq!(t.intern(b"cd").unwrap(), 5);
        assert_eq!(t.intern(b"y").unwrap(), 8); // "y" and a NUL occur nowhere yet
        assert_eq!(t.data, b"ab\0xycd\0y\0");
        assert_eq!(t.added, 2);
        let mut t = debug_str(b"ab");
        assert_eq!(t.intern(b"").unwrap(), 2);
        assert_eq!(t.intern(b"b").unwrap(), 1);
        assert_eq!(t.added, 1);
    }

    /// The index against main's scan on 3,000 seeded tables of the bytes a, b and NUL, so names
    /// often end other strings and two tables in three end without a NUL, each with up to 30
    /// lookups of names of up to four bytes, the empty name among them.
    #[test]
    fn intern_answers_as_mains_scan_on_random_tables() {
        let mut seed = 0x2026_1210_u64;
        let mut next = move |n: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        for _ in 0..3000 {
            let table: Vec<u8> = (0..next(40)).map(|_| b"ab\0"[next(3) as usize]).collect();
            let (mut want, mut want_added) = (table.clone(), 0);
            let mut t = debug_str(&table);
            for _ in 0..next(31) {
                let name: Vec<u8> = (0..next(5)).map(|_| b"ab"[next(2) as usize]).collect();
                let expected = intern_by_scan(&mut want, &mut want_added, &name);
                assert_eq!(t.intern(&name).unwrap(), expected, "table {table:?}, name {name:?}");
            }
            assert_eq!(t.data, want, "table {table:?}");
            assert_eq!(t.added, want_added, "table {table:?}");
        }
    }

    /// 300,000 names of 12 bytes, a table of 3.9 MB, each looked up once. Main's scan read the
    /// table up to each name, 300,000 times 1.95 MB on average: about 6 x 10^11 window compares,
    /// many minutes. The index takes about a second.
    #[test]
    fn intern_scans_no_table_per_name() {
        let n = 300_000u32;
        let mut table = Vec::with_capacity(n as usize * 13);
        for i in 0..n {
            table.extend_from_slice(format!("name_{i:07}\0").as_bytes());
        }
        let mut t = debug_str(&table);
        let started = std::time::Instant::now();
        for i in 0..n {
            let name = format!("name_{i:07}");
            assert_eq!(t.intern(name.as_bytes()).unwrap(), u64::from(i) * 13);
        }
        let took = started.elapsed();
        assert_eq!(t.added, 0);
        assert!(took < std::time::Duration::from_secs(20), "{took:?}");
    }
}
