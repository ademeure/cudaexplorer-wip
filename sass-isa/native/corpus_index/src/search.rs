//! Parallel regex search over a resident [`PackedIndex`], in three rayon passes:
//! a dictionary pass (one bit per unique text; a multi-line "blob prefilter"
//! over the joined dictionary proposes a superset of candidates, see
//! `prefilter_pattern`, and the user's regex confirms each), an ID pass
//! (matches per kernel), and a page pass (sort, filter, paginate, then read
//! examples for the shown rows). `search_reference` keeps the old
//! single-threaded algorithm for differential tests.

use crate::{Dictionary, Manifest, Match, PackedIndex, SearchResult, MAX_EXAMPLES,
            MAX_EXAMPLE_CONTEXT};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Ceiling on kernel metadata read at startup (100x the largest member's).
const MAX_KERNEL_META_BYTES: u64 = 4 << 30;

/// Dictionary entries per task: small for work stealing, large enough to
/// amortize regex setup.
const ENTRIES_PER_TASK: usize = 16 * 1024;
/// Kernels per parallel task in the ID pass.
const KERNELS_PER_TASK: usize = 512;
/// Ceiling on `offset + limit`.
const MAX_PAGE_ROWS: usize = 2_000_000;

/// One bit per dictionary entry (or per kernel, for metadata flags).
#[derive(Clone, Debug, Default)]
pub struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    pub fn zeroed(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
            len,
        }
    }

    pub fn filled(len: usize) -> Self {
        let mut set = Self::zeroed(len);
        set.words.iter_mut().for_each(|word| *word = u64::MAX);
        set
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn get(&self, index: u32) -> bool {
        let index = index as usize;
        index < self.len && self.words[index >> 6] >> (index & 63) & 1 != 0
    }

    #[inline]
    pub fn set(&mut self, index: usize) {
        self.words[index >> 6] |= 1 << (index & 63);
    }

    pub fn count(&self) -> usize {
        self.words.iter().map(|word| word.count_ones() as usize).sum()
    }
}

#[inline]
fn set_in(words: &mut [u64], offset: usize, index: usize) {
    let index = index - offset;
    words[index >> 6] |= 1 << (index & 63);
}

/// Compile one user pattern exactly as the viewer means it.
pub fn compile(pattern: &str, ignore_case: bool) -> Result<Regex> {
    RegexBuilder::new(pattern)
        .case_insensitive(ignore_case)
        .build()
        .context("invalid regex")
}

/// The multi-line twin for scanning the `\n`-joined blob, when safe. A match
/// inside entry E sits at the same bytes in the blob, and every outward-looking
/// construct behaves the same or looser there: `(?m)` `^`/`$` match at every
/// entry boundary, `\n` is a non-word byte for `\b`, `.` never crosses it, and a
/// `[^,]` span crossing entries makes every touched entry a candidate. `\A`,
/// `\z`, `\Z`, inline `(?…)` groups and literal newlines are refused and take
/// the per-entry path.
pub fn prefilter_pattern(pattern: &str) -> Option<String> {
    const REFUSED: [&str; 7] = ["\\A", "\\z", "\\Z", "(?", "\\n", "\\r", "\\x0"];
    if REFUSED.iter().any(|token| pattern.contains(token))
        || pattern.contains('\n')
        || pattern.contains('\r')
    {
        return None;
    }
    Some(format!("(?m:{pattern})"))
}

/// Build the per-entry match mask for one compiled pattern.
pub fn build_mask(dictionary: &Dictionary, pattern: &str, ignore_case: bool) -> Result<BitSet> {
    let regex = compile(pattern, ignore_case)?;
    let prefilter = prefilter_pattern(pattern)
        .and_then(|blob_pattern| compile(&blob_pattern, ignore_case).ok());
    Ok(mask_with(dictionary, &regex, prefilter.as_ref()))
}

/// Mask builder shared by the fast path and the differential test.
pub fn mask_with(dictionary: &Dictionary, regex: &Regex, prefilter: Option<&Regex>) -> BitSet {
    let entries = dictionary.len();
    // A pattern matching the empty string would match at every blob byte: per-entry
    // path.
    let prefilter = prefilter.filter(|_| !regex.is_match(""));
    let mut mask = BitSet::zeroed(entries);
    let words_per_task = ENTRIES_PER_TASK / 64;
    mask.words
        .par_chunks_mut(words_per_task)
        .enumerate()
        .for_each(|(task, words)| {
            let first = task * words_per_task * 64;
            let last = (first + words.len() * 64).min(entries);
            if first >= last {
                return;
            }
            match prefilter {
                Some(prefilter) => {
                    blob_pass(dictionary, regex, prefilter, first, last, words);
                }
                None => {
                    for entry in first..last {
                        if regex.is_match(dictionary.text(entry as u32)) {
                            set_in(words, first, entry);
                        }
                    }
                }
            }
        });
    mask
}

/// Scan one entry range through the joined blob, then confirm each candidate.
fn blob_pass(
    dictionary: &Dictionary,
    regex: &Regex,
    prefilter: &Regex,
    first: usize,
    last: usize,
    words: &mut [u64],
) {
    let base = dictionary.start(first);
    let text = dictionary.slice(first, last);
    // Entries already decided in this task; each is tested once.
    let mut decided = first;
    let mut cursor = first;
    for found in prefilter.find_iter(text) {
        let start = base + found.start();
        let stop = base + found.end();
        while dictionary.start(cursor + 1) <= start {
            cursor += 1;
        }
        let mut end_entry = cursor;
        let last_byte = if stop > start { stop - 1 } else { start };
        while dictionary.start(end_entry + 1) <= last_byte {
            end_entry += 1;
        }
        for entry in cursor.max(decided)..=end_entry.min(last - 1) {
            if regex.is_match(dictionary.text(entry as u32)) {
                set_in(words, first, entry);
            }
        }
        decided = end_entry + 1;
        cursor = end_entry;
        if decided >= last {
            break;
        }
    }
}

/// Per-kernel match counts, in kernel-id order.
pub fn count_matches(index: &PackedIndex, mask_a: &BitSet, mask_b: Option<&BitSet>) -> Vec<(u32, u64)> {
    let kernels = index.manifest.kernels as usize;
    let tasks = kernels.div_ceil(KERNELS_PER_TASK);
    let parts: Vec<Vec<(u32, u64)>> = (0..tasks)
        .into_par_iter()
        .map(|task| {
            let first = task * KERNELS_PER_TASK;
            let last = (first + KERNELS_PER_TASK).min(kernels);
            let mut found = Vec::new();
            for kid in first..last {
                let count = kernel_count(index, kid, mask_a, mask_b);
                if count != 0 {
                    found.push((kid as u32, count));
                }
            }
            found
        })
        .collect();
    parts.concat()
}

#[inline]
fn kernel_count(index: &PackedIndex, kid: usize, mask_a: &BitSet, mask_b: Option<&BitSet>) -> u64 {
    let ids = index.kernel_ids(kid);
    match mask_b {
        Some(mask_b) => ids
            .windows(2)
            .filter(|pair| mask_a.get(pair[0]) && mask_b.get(pair[1]))
            .count() as u64,
        None => ids.iter().filter(|id| mask_a.get(**id)).count() as u64,
    }
}

/// Example lines (or A→B pairs) for one kernel, capped at `examples`.
fn kernel_examples(
    index: &PackedIndex,
    kid: u32,
    mask_a: &BitSet,
    mask_b: Option<&BitSet>,
    examples: usize,
    context: usize,
    count: u64,
) -> Match {
    let ids = index.kernel_ids(kid as usize);
    let mut found = Vec::new();
    let mut found_addrs = Vec::new();
    let mut ctx = Vec::new();
    let mut pairs = Vec::new();
    if examples != 0 {
        match mask_b {
            Some(mask_b) => {
                for (row, adjacent) in ids.windows(2).enumerate() {
                    if mask_a.get(adjacent[0]) && mask_b.get(adjacent[1]) {
                        pairs.push((
                            row as u64 * 16,
                            index.dictionary_text(adjacent[0]).to_owned(),
                            (row as u64 + 1) * 16,
                            index.dictionary_text(adjacent[1]).to_owned(),
                        ));
                        if pairs.len() == examples {
                            break;
                        }
                    }
                }
            }
            None => {
                let mut anchors = Vec::new();
                for (row, id) in ids.iter().enumerate() {
                    if mask_a.get(*id) {
                        found.push(index.dictionary_text(*id).to_owned());
                        found_addrs.push(row as u64 * 16);
                        anchors.push(row);
                        if found.len() == examples {
                            break;
                        }
                    }
                }
                if context != 0 && !anchors.is_empty() {
                    // Merged ±context windows: anchors ascend, so each window starts after the
                    // previous one and no row repeats.
                    let mut next_row = 0usize;
                    for anchor in anchors {
                        let start = anchor.saturating_sub(context).max(next_row);
                        let end = (anchor + context).min(ids.len().saturating_sub(1));
                        for row in start..=end {
                            ctx.push((
                                row as u64 * 16,
                                index.dictionary_text(ids[row]).to_owned(),
                                mask_a.get(ids[row]),
                            ));
                        }
                        next_row = end + 1;
                    }
                }
            }
        }
    }
    Match {
        id: kid,
        count,
        examples: found,
        example_addrs: found_addrs,
        example_ctx: ctx,
        pairs,
    }
}

/// Wall time per search phase in ms for the benchmark CLI: `mask`, `count`,
/// `page_total` (one `search_page`), and `reference_mask` (the slow old pass,
/// only when asked).
pub fn phase_timings(
    index: &PackedIndex,
    query: &str,
    ignore_case: bool,
    examples: usize,
    limit: usize,
    reference: bool,
) -> Result<Vec<(&'static str, f64, u64)>> {
    use std::time::Instant;
    let mut phases = Vec::new();
    let start = Instant::now();
    let mask = build_mask(&index.dictionary, query, ignore_case)?;
    phases.push((
        "mask",
        start.elapsed().as_secs_f64() * 1e3,
        mask.count() as u64,
    ));
    let start = Instant::now();
    let matches = count_matches(index, &mask, None);
    phases.push((
        "count",
        start.elapsed().as_secs_f64() * 1e3,
        matches.len() as u64,
    ));
    let kernels = index.manifest.kernels as usize;
    let meta = KernelMeta {
        arch_names: vec![String::new()],
        arch_of: vec![0; kernels],
        has_ptx: BitSet::zeroed(kernels),
        has_src: BitSet::zeroed(kernels),
    };
    let query = PageQuery {
        query,
        ignore_case,
        examples,
        limit,
        ..PageQuery::default()
    };
    let start = Instant::now();
    let page = index.search_page(&meta, &query)?;
    phases.push((
        "page_total",
        start.elapsed().as_secs_f64() * 1e3,
        page.page.len() as u64,
    ));
    if reference {
        let regex = compile(query.query, ignore_case)?;
        let start = Instant::now();
        let slow = mask_with(&index.dictionary, &regex, None);
        phases.push((
            "reference_mask",
            start.elapsed().as_secs_f64() * 1e3,
            slow.count() as u64,
        ));
    }
    Ok(phases)
}

/// PTX / source filter, mirroring the viewer's `with|without|either`.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Filter {
    With,
    Without,
    #[default]
    Either,
}

impl Filter {
    #[inline]
    fn allows(self, has: bool) -> bool {
        match self {
            Filter::With => has,
            Filter::Without => !has,
            Filter::Either => true,
        }
    }
}

/// One search page: totals over every match, plus the rows to render.
#[derive(Debug, Serialize)]
pub struct SearchPage {
    pub instructions: u64,
    pub total_kernels: u64,
    pub total_matches: u64,
    pub arch_tally: BTreeMap<String, u64>,
    pub page: Vec<Match>,
}

/// Everything one `search_page` request carries.
#[derive(Debug, Default)]
pub struct PageQuery<'a> {
    pub query: &'a str,
    pub query_b: Option<&'a str>,
    pub ignore_case: bool,
    pub examples: usize,
    /// Neighbour rows around each single-search example (0 = none), as merged
    /// windows in `example_ctx`.
    pub context: usize,
    pub limit: usize,
    pub offset: usize,
    /// Empty means "every architecture".
    pub arch: &'a str,
    pub ptx: Filter,
    pub src: Filter,
    /// Kernels the viewer's source-twin join marks as carrying PTX and source;
    /// read only when a filter is active.
    pub joined: &'a [u32],
    /// Allowed kernels (a resolved cubin-name filter); empty = all. Applied before
    /// totals, so counts stay exact.
    pub keep: &'a [u32],
}

/// Per-kernel metadata the viewer filters on, read from `kernels.jsonl`.
#[derive(Debug, Default)]
pub struct KernelMeta {
    arch_names: Vec<String>,
    arch_of: Vec<u16>,
    has_ptx: BitSet,
    has_src: BitSet,
}

/// One `kernels.jsonl` line, read as loosely as the viewer (`"p_off" in rec`,
/// `bool(rec.get("has_srcmap"))`), so value types cannot change the answer.
#[derive(Deserialize)]
struct MetaRecord {
    id: u32,
    #[serde(default)]
    arch: Option<String>,
    #[serde(default)]
    p_off: Option<serde_json::Value>,
    #[serde(default)]
    has_srcmap: Option<serde_json::Value>,
}

/// Python truthiness for the one flag the viewer reads that way.
fn truthy(value: Option<&serde_json::Value>) -> bool {
    match value {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(flag)) => *flag,
        Some(serde_json::Value::Number(number)) => number.as_f64() != Some(0.0),
        Some(serde_json::Value::String(text)) => !text.is_empty(),
        Some(serde_json::Value::Array(items)) => !items.is_empty(),
        Some(serde_json::Value::Object(fields)) => !fields.is_empty(),
    }
}

impl KernelMeta {
    /// Read the `kernels.jsonl` beside the index; it must hash to the manifest's
    /// `kernels_sha256`.
    pub fn open(index: &Path, manifest: &Manifest) -> Result<Self> {
        let path = index
            .parent()
            .context("index has no parent directory")?
            .join("kernels.jsonl");
        let bytes = fs::metadata(&path)?.len();
        if bytes > MAX_KERNEL_META_BYTES {
            bail!("kernels.jsonl is larger than {MAX_KERNEL_META_BYTES} bytes");
        }
        let text = fs::read_to_string(&path)?;
        if crate::hash_hex(text.as_bytes()) != manifest.kernels_sha256 {
            bail!("kernels.jsonl does not match the packed index");
        }
        let (meta, refused) = Self::parse(&text, manifest.kernels as usize);
        if refused != 0 {
            // Never filter on partial metadata; the caller's own filtering is exact.
            bail!("kernels.jsonl has {refused} unreadable record(s)");
        }
        Ok(meta)
    }

    /// Parse `kernels.jsonl` into arch ids and PTX/source flags, plus the count of
    /// unreadable non-empty lines (a filtering caller must refuse non-zero).
    pub fn parse(text: &str, kernels: usize) -> (Self, usize) {
        let read: Vec<Option<MetaRecord>> = text
            .par_lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str::<MetaRecord>(line).ok())
            .collect();
        let refused = read.iter().filter(|record| record.is_none()).count();
        let records: Vec<MetaRecord> = read.into_iter().flatten().collect();
        let mut meta = Self {
            arch_names: vec![String::new()],
            arch_of: vec![0; kernels],
            has_ptx: BitSet::zeroed(kernels),
            has_src: BitSet::zeroed(kernels),
        };
        for record in &records {
            let kid = record.id as usize;
            if kid >= kernels {
                continue;
            }
            let arch = record.arch.as_deref().unwrap_or_default();
            if !arch.is_empty() {
                let id = match meta.arch_id(arch) {
                    Some(id) => id,
                    None => {
                        meta.arch_names.push(arch.to_owned());
                        (meta.arch_names.len() - 1) as u16
                    }
                };
                meta.arch_of[kid] = id;
            }
            if record.p_off.is_some() {
                meta.has_ptx.set(kid);
            }
            if truthy(record.has_srcmap.as_ref()) {
                meta.has_src.set(kid);
            }
        }
        (meta, refused)
    }

    fn arch_id(&self, arch: &str) -> Option<u16> {
        self.arch_names
            .iter()
            .position(|name| name == arch)
            .map(|index| index as u16)
    }

    #[cfg(test)]
    fn arch_name(&self, kid: u32) -> &str {
        self.arch_names
            .get(*self.arch_of.get(kid as usize).unwrap_or(&0) as usize)
            .map(String::as_str)
            .unwrap_or_default()
    }
}

impl PackedIndex {
    /// Rank, filter, and paginate in one pass — the viewer's search page.
    pub fn search_page(&self, meta: &KernelMeta, query: &PageQuery<'_>) -> Result<SearchPage> {
        if query.examples > MAX_EXAMPLES {
            bail!("examples exceeds format limit of {MAX_EXAMPLES}");
        }
        if query.context > MAX_EXAMPLE_CONTEXT {
            bail!("context exceeds limit of {MAX_EXAMPLE_CONTEXT}");
        }
        let take = query
            .offset
            .checked_add(query.limit)
            .filter(|rows| *rows <= MAX_PAGE_ROWS)
            .context("requested page is too large")?;
        let mask_a = build_mask(&self.dictionary, query.query, query.ignore_case)?;
        let mask_b = query
            .query_b
            .map(|pattern| build_mask(&self.dictionary, pattern, query.ignore_case))
            .transpose()?;
        let mut matches = count_matches(self, &mask_a, mask_b.as_ref());

        // Metadata filters, as the viewer applies them per match.
        let filtered = query.ptx != Filter::Either || query.src != Filter::Either;
        let joined = if filtered && !query.joined.is_empty() {
            let mut set = BitSet::zeroed(self.manifest.kernels as usize);
            for kid in query.joined {
                if (*kid as usize) < set.len() {
                    set.set(*kid as usize);
                }
            }
            Some(set)
        } else {
            None
        };
        let arch_id = if query.arch.is_empty() {
            None
        } else {
            match meta.arch_id(query.arch) {
                Some(id) => Some(id),
                // No kernel carries this arch: nothing can match.
                None => {
                    return Ok(SearchPage {
                        instructions: self.manifest.instructions,
                        total_kernels: 0,
                        total_matches: 0,
                        arch_tally: BTreeMap::new(),
                        page: Vec::new(),
                    })
                }
            }
        };
        let keep = if query.keep.is_empty() {
            None
        } else {
            let mut set = BitSet::zeroed(self.manifest.kernels as usize);
            for kid in query.keep {
                if (*kid as usize) < set.len() {
                    set.set(*kid as usize);
                }
            }
            Some(set)
        };
        if arch_id.is_some() || filtered || keep.is_some() {
            matches.retain(|(kid, _)| {
                let index = *kid as usize;
                if let Some(set) = keep.as_ref() {
                    if !set.get(*kid) {
                        return false;
                    }
                }
                if let Some(arch) = arch_id {
                    if meta.arch_of.get(index).copied().unwrap_or(0) != arch {
                        return false;
                    }
                }
                if !filtered {
                    return true;
                }
                let twin = joined.as_ref().is_some_and(|set| set.get(*kid));
                query.ptx.allows(meta.has_ptx.get(*kid) || twin)
                    && query.src.allows(meta.has_src.get(*kid) || twin)
            });
        }

        let total_kernels = matches.len() as u64;
        let total_matches = matches.iter().map(|(_, count)| *count).sum();
        // Tally by interned arch id: one string per arch, not per match.
        let arches = meta.arch_names.len();
        let mut by_arch = vec![0_u64; arches];
        for (kid, _) in &matches {
            let arch = meta.arch_of.get(*kid as usize).copied().unwrap_or(0) as usize;
            by_arch[arch.min(arches - 1)] += 1;
        }
        let arch_tally: BTreeMap<String, u64> = by_arch
            .iter()
            .enumerate()
            .filter(|(_, count)| **count != 0)
            .map(|(arch, count)| (meta.arch_names[arch].clone(), *count))
            .collect();

        // Rank by (-count, id) and keep only the rows the caller can show.
        let rank = |left: &(u32, u64), right: &(u32, u64)| {
            right.1.cmp(&left.1).then(left.0.cmp(&right.0))
        };
        if matches.len() > take {
            matches.select_nth_unstable_by(take, rank);
            matches.truncate(take);
        }
        matches.sort_unstable_by(rank);
        let page = matches
            .par_iter()
            .map(|(kid, count)| {
                kernel_examples(
                    self,
                    *kid,
                    &mask_a,
                    mask_b.as_ref(),
                    query.examples,
                    query.context,
                    *count,
                )
            })
            .collect();
        Ok(SearchPage {
            instructions: self.manifest.instructions,
            total_kernels,
            total_matches,
            arch_tally,
            page,
        })
    }

    /// Every matching kernel with its examples (the original `search` op).
    pub fn search_all(
        &self,
        query: &str,
        query_b: Option<&str>,
        ignore_case: bool,
        examples: usize,
    ) -> Result<SearchResult> {
        if examples > MAX_EXAMPLES {
            bail!("examples exceeds format limit of {MAX_EXAMPLES}");
        }
        let mask_a = build_mask(&self.dictionary, query, ignore_case)?;
        let mask_b = query_b
            .map(|pattern| build_mask(&self.dictionary, pattern, ignore_case))
            .transpose()?;
        let counts = count_matches(self, &mask_a, mask_b.as_ref());
        let matches = counts
            .par_iter()
            .map(|(kid, count)| {
                kernel_examples(self, *kid, &mask_a, mask_b.as_ref(), examples, 0, *count)
            })
            .collect();
        Ok(SearchResult {
            instructions: self.manifest.instructions,
            matches,
        })
    }

    /// The original single-threaded algorithm, kept for differential tests.
    pub fn search_reference(
        &self,
        query: &str,
        query_b: Option<&str>,
        ignore_case: bool,
        examples: usize,
    ) -> Result<SearchResult> {
        if examples > MAX_EXAMPLES {
            bail!("examples exceeds format limit of {MAX_EXAMPLES}");
        }
        let a = compile(query, ignore_case)?;
        let b = query_b.map(|p| compile(p, ignore_case)).transpose()?;
        let entries = self.dictionary.len();
        let mask_a = (0..entries)
            .map(|entry| a.is_match(self.dictionary.text(entry as u32)))
            .collect::<Vec<_>>();
        let mask_b = b.map(|b| {
            (0..entries)
                .map(|entry| b.is_match(self.dictionary.text(entry as u32)))
                .collect::<Vec<_>>()
        });
        let mut matches = Vec::new();
        for kid in 0..self.manifest.kernels {
            let ids = self.kernel_ids(kid as usize);
            let mut count = 0_u64;
            let mut found = Vec::new();
            let mut found_addrs = Vec::new();
            let mut pairs = Vec::new();
            if let Some(mask_b) = &mask_b {
                for (row, adjacent) in ids.windows(2).enumerate() {
                    if mask_a[adjacent[0] as usize] && mask_b[adjacent[1] as usize] {
                        count += 1;
                        if pairs.len() < examples {
                            pairs.push((
                                row as u64 * 16,
                                self.dictionary_text(adjacent[0]).to_owned(),
                                (row as u64 + 1) * 16,
                                self.dictionary_text(adjacent[1]).to_owned(),
                            ));
                        }
                    }
                }
            } else {
                for (row, id) in ids.iter().enumerate() {
                    if mask_a[*id as usize] {
                        count += 1;
                        if found.len() < examples {
                            found.push(self.dictionary_text(*id).to_owned());
                            found_addrs.push(row as u64 * 16);
                        }
                    }
                }
            }
            if count != 0 {
                matches.push(Match {
                    id: kid,
                    count,
                    examples: found,
                    example_addrs: found_addrs,
                    example_ctx: Vec::new(),
                    pairs,
                });
            }
        }
        Ok(SearchResult {
            instructions: self.manifest.instructions,
            matches,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dictionary(entries: &[&str]) -> Dictionary {
        Dictionary::from_texts(entries)
    }

    /// Every pattern shape the viewer can send, run both ways.
    pub(crate) const BATTERY: [&str; 34] = [
        "HMMA",
        "hmma",
        "LDG.E.128",
        "^IMAD",
        "^IMAD.WIDE",
        "EXIT$",
        "R0,$",
        "FFMA.*R0,",
        "[^,]+, R0,",
        "[^,]*R2",
        r"\bR0\b",
        r"\bNOP\b",
        "MOV|EXIT",
        "^(MOV|IMAD)",
        "(LDG|STG).E",
        "S2R.*SR_TID",
        "DEPBAR",
        "R[0-9]+",
        "R[0-9]{2,}",
        "^.$",
        "^..$",
        ".*",
        "^$",
        "^MOV.*R1$",
        "[A-Z]+\\.[A-Z0-9]+",
        "PT ;",
        ", *R[0-9]",
        "IMAD.*IMAD",
        "^[^ ]+ ",
        "0x[0-9a-f]+",
        "\\.E\\.",
        "(?i)hmma",
        "\\AMOV",
        "EXIT\\z",
    ];

    #[test]
    fn blob_prefilter_agrees_with_per_entry_matching() {
        let entries = [
            "BRA `(.L_x_0) ;",
            "DEPBAR.LE SB0, 0x1 ;",
            "EXIT ;",
            "FFMA R0, R2, R3, R0 ;",
            "HMMA.16816.F32 R8, R16, R24, R8 ;",
            "IMAD.WIDE R2, R0, R5, c[0x0][0x168] ;",
            "LDG.E.128 R8, [R2.64] ;",
            "MOV R1, c[0x0][0x28] ;",
            "NOP ;",
            "S2R R0, SR_TID.X ;",
            "STG.E [R2.64], R8 ;",
            "@!P0 BRA `(.L_x_1) ;",
        ];
        let dictionary = dictionary(&entries);
        let mut compared = 0;
        let mut matched = 0;
        for pattern in BATTERY {
            for ignore_case in [false, true] {
                let regex = compile(pattern, ignore_case).unwrap();
                let want: Vec<bool> = entries.iter().map(|text| regex.is_match(text)).collect();
                let fast = build_mask(&dictionary, pattern, ignore_case).unwrap();
                let got: Vec<bool> = (0..entries.len()).map(|id| fast.get(id as u32)).collect();
                assert_eq!(got, want, "pattern {pattern:?} nocase={ignore_case}");
                compared += 1;
                matched += want.iter().filter(|hit| **hit).count();
            }
        }
        // The comparison counts only if it ran and selected entries.
        assert!(compared > 0 && matched > 0, "nothing was compared");
        assert_eq!(compared, BATTERY.len() * 2);
        assert!(matched > BATTERY.len(), "battery matched too little: {matched}");
    }

    #[test]
    fn prefilter_refuses_haystack_anchors_and_inline_groups() {
        assert!(prefilter_pattern("\\AMOV").is_none());
        assert!(prefilter_pattern("MOV\\z").is_none());
        assert!(prefilter_pattern("MOV\\Z").is_none());
        assert!(prefilter_pattern("(?i)mov").is_none());
        assert!(prefilter_pattern("(?:MOV|NOP)").is_none());
        assert!(prefilter_pattern("MOV\\nNOP").is_none());
        assert!(prefilter_pattern("^MOV.*R1$").is_some());
    }

    #[test]
    fn empty_matching_pattern_marks_every_entry() {
        let dictionary = dictionary(&["MOV", "NOP", "EXIT"]);
        let mask = build_mask(&dictionary, "R?", false).unwrap();
        assert_eq!((0..3).filter(|id| mask.get(*id)).count(), 3);
    }

    #[test]
    fn mask_spans_many_tasks() {
        // More entries than one task, to exercise chunk boundaries.
        let entries: Vec<String> = (0..ENTRIES_PER_TASK * 2 + 7)
            .map(|n| format!("IMAD R{n}, R{n}, R2, R3 ;"))
            .collect();
        let texts: Vec<&str> = entries.iter().map(String::as_str).collect();
        let dictionary = Dictionary::from_texts(&texts);
        for pattern in ["R7,", "^IMAD", "[^,]+, R2", "R1[0-9]{3},"] {
            let regex = compile(pattern, false).unwrap();
            let want: Vec<bool> = texts.iter().map(|text| regex.is_match(text)).collect();
            let mask = build_mask(&dictionary, pattern, false).unwrap();
            let got: Vec<bool> = (0..texts.len()).map(|id| mask.get(id as u32)).collect();
            assert_eq!(got, want, "pattern {pattern:?}");
        }
    }

    /// Differential test over real members (`CORPUS_INDEX_TEST_MEMBERS=a:b`): the
    /// parallel path must match the old one exactly.
    #[test]
    fn fast_search_agrees_with_the_reference_on_real_members() {
        let members = match std::env::var("CORPUS_INDEX_TEST_MEMBERS") {
            Ok(value) if !value.trim().is_empty() => value,
            _ => {
                eprintln!(
                    "CORPUS-INDEX-TEST-SKIP: set CORPUS_INDEX_TEST_MEMBERS=<dir>[:<dir>] \
                     to run the real-corpus differential search test"
                );
                return;
            }
        };
        let mut compared = 0_usize;
        let mut rows_compared = 0_usize;
        let mut pages_compared = 0_usize;
        let mut members_seen = 0_usize;
        for member in members.split(':').filter(|part| !part.is_empty()) {
            let path = crate::index_path(Path::new(member));
            let index = PackedIndex::open(&path).expect("open member");
            // Metadata ships with the index; without it every page comparison would skip.
            let meta = KernelMeta::open(&path, &index.manifest).expect("kernel metadata");
            members_seen += 1;
            for pattern in BATTERY {
                for ignore_case in [false, true] {
                    let want = index
                        .search_reference(pattern, None, ignore_case, 3)
                        .expect("reference search");
                    let got = index
                        .search_all(pattern, None, ignore_case, 3)
                        .expect("fast search");
                    assert_eq!(
                        got.matches.len(),
                        want.matches.len(),
                        "{member} {pattern:?} nocase={ignore_case}: kernel count"
                    );
                    for (fast, reference) in got.matches.iter().zip(&want.matches) {
                        assert_eq!(
                            (fast.id, fast.count, &fast.examples, &fast.example_addrs),
                            (
                                reference.id,
                                reference.count,
                                &reference.examples,
                                &reference.example_addrs
                            ),
                            "{member} {pattern:?} nocase={ignore_case}"
                        );
                    }
                    compared += 1;
                    rows_compared += got.matches.len();
                    pages_compared += check_page(&index, &meta, pattern, ignore_case, &want, member);
                }
            }
            // Proximity (A then B) over a few pairs.
            for (a, b) in [("^IMAD", "^IMAD"), ("LDG", "STG"), ("MOV", "EXIT")] {
                let want = index.search_reference(a, Some(b), false, 3).unwrap();
                let got = index.search_all(a, Some(b), false, 3).unwrap();
                assert_eq!(got.matches.len(), want.matches.len(), "{member} {a}->{b}");
                for (fast, reference) in got.matches.iter().zip(&want.matches) {
                    assert_eq!(
                        (fast.id, fast.count, &fast.pairs),
                        (reference.id, reference.count, &reference.pairs),
                        "{member} {a}->{b}"
                    );
                }
                compared += 1;
                rows_compared += got.matches.len();
            }
        }
        // The comparisons must have run and matched.
        assert!(members_seen > 0, "no member directory was read");
        let (pages, rows) = (pages_compared, rows_compared);
        assert!(compared > 0 && pages > 0 && rows > 1000,
                "differential test saw too little: {rows} rows, {pages} pages");
        assert_eq!(compared, members_seen * (BATTERY.len() * 2 + 3));
    }

    /// `search_page` must equal filter+sort+paginate over the reference; returns
    /// the pages compared.
    fn check_page(
        index: &PackedIndex,
        meta: &KernelMeta,
        pattern: &str,
        ignore_case: bool,
        reference: &SearchResult,
        member: &str,
    ) -> usize {
        let mut pages = 0;
        for (offset, limit, ptx, src) in [
            (0, 25, Filter::Either, Filter::Either),
            (10, 5, Filter::Either, Filter::Either),
            (0, 25, Filter::With, Filter::Either),
            (0, 25, Filter::Either, Filter::Without),
        ] {
            let mut rows: Vec<&Match> = reference
                .matches
                .iter()
                .filter(|row| {
                    ptx.allows(meta.has_ptx.get(row.id)) && src.allows(meta.has_src.get(row.id))
                })
                .collect();
            rows.sort_by(|left, right| right.count.cmp(&left.count).then(left.id.cmp(&right.id)));
            let mut tally: BTreeMap<String, u64> = BTreeMap::new();
            for row in &rows {
                *tally.entry(meta.arch_name(row.id).to_owned()).or_insert(0) += 1;
            }
            let page = index
                .search_page(
                    meta,
                    &PageQuery {
                        query: pattern,
                        ignore_case,
                        examples: 3,
                        limit: offset + limit,
                        offset: 0,
                        ptx,
                        src,
                        ..PageQuery::default()
                    },
                )
                .expect("search page");
            let label = format!("{member} {pattern:?} nocase={ignore_case} ptx={ptx:?}");
            assert_eq!(page.total_kernels, rows.len() as u64, "{label}: kernels");
            assert_eq!(
                page.total_matches,
                rows.iter().map(|row| row.count).sum::<u64>(),
                "{label}: matches"
            );
            assert_eq!(page.arch_tally, tally, "{label}: tally");
            let want = &rows[..rows.len().min(offset + limit)];
            assert_eq!(page.page.len(), want.len(), "{label}: page length");
            for (got, expected) in page.page.iter().zip(want) {
                assert_eq!(
                    (got.id, got.count, &got.examples, &got.example_addrs),
                    (
                        expected.id,
                        expected.count,
                        &expected.examples,
                        &expected.example_addrs
                    ),
                    "{label}: row"
                );
            }
            pages += 1;
        }
        // The keep filter gates totals, tally and page like a pre-filter.
        let keep: Vec<u32> = reference
            .matches
            .iter()
            .enumerate()
            .filter(|(row, _)| row % 2 == 0)
            .map(|(_, m)| m.id)
            .collect();
        if !keep.is_empty() {
            let mut rows: Vec<&Match> = reference
                .matches
                .iter()
                .filter(|row| keep.contains(&row.id))
                .collect();
            rows.sort_by(|left, right| right.count.cmp(&left.count).then(left.id.cmp(&right.id)));
            let page = index
                .search_page(
                    meta,
                    &PageQuery {
                        query: pattern,
                        ignore_case,
                        examples: 3,
                        limit: 25,
                        keep: &keep,
                        ..PageQuery::default()
                    },
                )
                .expect("keep-filtered search page");
            let label = format!("{member} {pattern:?} nocase={ignore_case} keep");
            assert_eq!(page.total_kernels, rows.len() as u64, "{label}: kernels");
            assert_eq!(
                page.total_matches,
                rows.iter().map(|row| row.count).sum::<u64>(),
                "{label}: matches"
            );
            let want = &rows[..rows.len().min(25)];
            assert_eq!(page.page.len(), want.len(), "{label}: page length");
            for (got, expected) in page.page.iter().zip(want) {
                assert_eq!((got.id, got.count), (expected.id, expected.count), "{label}: row");
            }
            pages += 1;
        }
        pages
    }

    #[test]
    fn filters_gate_matches() {
        assert!(Filter::Either.allows(true) && Filter::Either.allows(false));
        assert!(Filter::With.allows(true) && !Filter::With.allows(false));
        assert!(!Filter::Without.allows(true) && Filter::Without.allows(false));
    }

    #[test]
    fn kernel_meta_reads_arch_and_flags() {
        let text = concat!(
            "{\"id\":0,\"arch\":\"sm_89\",\"p_off\":0,\"p_len\":4}\n",
            "{\"id\":1,\"arch\":\"sm_90a\",\"has_srcmap\":true}\n",
            "not json\n",
            "{\"id\":2}\n"
        );
        let (meta, refused) = KernelMeta::parse(text, 4);
        assert_eq!(refused, 1, "the unreadable line must be counted");
        assert_eq!(meta.arch_name(0), "sm_89");
        assert_eq!(meta.arch_name(1), "sm_90a");
        assert_eq!(meta.arch_name(2), "");
        assert_eq!(meta.arch_name(3), "");
        assert!(meta.has_ptx.get(0) && !meta.has_ptx.get(1));
        assert!(meta.has_src.get(1) && !meta.has_src.get(0));
        assert_eq!(meta.arch_id("sm_90a"), Some(2));
        assert_eq!(meta.arch_id("sm_75"), None);
    }
}
